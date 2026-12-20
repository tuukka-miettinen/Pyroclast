// Pyroclast GPU kernels for NemoChonk on RDNA 3 and RDNA 4 (wave32).
//
// Decode kernels (d_*) run one token, FP32 throughout, and are queued whole tokens ahead of the GPU.
// Prefill kernels (p_*) run many tokens with f16 activations on the WMMA matrix units, FP32 sums.
// Attention (a_*), top-k (t_*) and sampling (s_*) kernels are shared.
#include "prelude.h"

enum {
    H = 3072, STREAMS = 3,
    HEADS = 24, DK = 128, DV = 64, HH = 3,                 // GDP
    GQ = 0, GK = 3072, GV = 12288, GCONV = 16896,          // offsets in the fused GDP projection
    GGATE = 16896, GALPHA = 18432, GBETA = 18456, GDIM = 18528,
    AH = 16, AD = 256, ID = 128, IH = 4,                   // DSA: attention heads/dim, indexer dim/heads
    AQ = 0, AK = 4096, AV = 4352, AIK = 4608, AIW = 4736, ADIM = 4740,
    TOPN = 2048,
    EXPERTS = 512, KX = 10, L = 768, I = 4096,             // MoE
};
#define CLAMP 16.0f
#define ROUTED_SCALE 3.16f

// One expert slot: [W1 nibbles][W1 scales][W2 nibbles][W2 scales]. W2 lies column by column, see cpu.rs.
#define W_NIB (4096u * 768u / 2u)
#define W_SCL (4096u * 768u / 32u)
#define SLOT_BYTES (2u * (W_NIB + W_SCL))

DEV f32 silu(f32 x) { return x / (1.0f + __ocml_exp_f32(-x)); }
DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + __ocml_exp_f32(-x)); }
DEV f32 softplus(f32 x) { return x <= 20.0f ? __ocml_log1p_f32(__ocml_exp_f32(x)) : x; }
DEV f32 rsqrt(f32 x) { return 1.0f / __builtin_sqrtf(x); }
DEV f32 act(f32 x) {                                       // clamped squared ReLU
    if (!(x > 0.0f)) return 0.0f;
    const f32 c = CLAMP * __ocml_tanh_f32(x * (1.0f / CLAMP));
    return c * c;
}

// ================================================================ weight formats
enum { Q8, MX4, F16P, BF16P, MX4C };                       // MX4C: MXFP4 by columns, the second matrix of an expert

// MXFP4 block: 16 bytes, byte j = element j (low nibble) and element j + 16 (high nibble).
// 2*|value| as f16 has a zero low byte for all 8 codes, so one v_perm looks up four weights.
DEV u32 mx_hi(u32 codes, u32 signs) {
    return __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) | (signs & 0x80808080u);
}
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
DEV f16x2 pair_lo(u32 h) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, h, 0x010C000Cu)); }
DEV f16x2 pair_hi(u32 h) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, h, 0x030C020Cu)); }
DEV f32 e8m0(u8 e) { return as_f32((u32)e << 23); }        // 2^(e-127); e = 0 reads as 0

// ================================================================ decode GEMV
// LPR lanes work on one row, BPL blocks of 32 weights per lane, NW waves share a row, RW row-steps per wave.
// Each wave keeps its x values in registers for all its rows; the only traffic is the weights.
template <int FMT, int LPR, int BPL, int RW, int NW, bool ACT, class Store>
DEV void gemv(const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    constexpr int PER = 32 / LPR, K = LPR * BPL * 32 * NW;
    constexpr int BB = FMT == Q8 ? 32 : 16;                // bytes per block
    const int lane = tid() & 31, wave = NW > 1 ? tid() >> 5 : 0, sub = lane & (LPR - 1);
    const int blk0 = (wave * LPR + sub) * BPL;
    f32 xr[BPL * 32];
#pragma unroll
    for (int i = 0; i < BPL * 8; ++i) {
        const f32x4 v = ((const f32x4*)(x + blk0 * 32))[i];
        xr[i * 4] = v.x; xr[i * 4 + 1] = v.y; xr[i * 4 + 2] = v.z; xr[i * 4 + 3] = v.w;
    }
    // Not unrolled: each row is then one burst of loads. Unrolled, the scheduler mixes rows and waits after every other
    // load, which cost 40% of the bandwidth.
    LDS f32 part[NW][RW * PER];
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const int row = (group * RW + r) * PER + lane / LPR;
        const u32x4* wp = (const u32x4*)(w + (i64)row * (K / 32 * BB) + blk0 * BB);
        u32x4 wv[BPL * BB / 16];
        f32 sc[BPL];
#pragma unroll
        for (int i = 0; i < BPL * BB / 16; ++i) wv[i] = wp[i];
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            if constexpr (FMT == Q8) sc[b] = (f32)((const f16*)s)[(i64)row * (K / 32) + blk0 + b];
            else sc[b] = 0.5f * e8m0(s[(i64)row * (K / 32) + blk0 + b]);
        }
        f32 acc = 0;
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            f32 d = 0;
            const f32* xb = xr + b * 32;
            if constexpr (FMT == Q8) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 q = wv[b * 2 + i / 4][i % 4];
                    d += (f32)(i32)(i8)(q) * xb[i * 4];
                    d += (f32)(i32)(i8)(q >> 8) * xb[i * 4 + 1];
                    d += (f32)(i32)(i8)(q >> 16) * xb[i * 4 + 2];
                    d += (f32)((i32)q >> 24) * xb[i * 4 + 3];
                }
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 q = wv[b][i];
                    const u32 lo = mx_hi(q, q << 4), hi = mx_hi(q >> 4, q);
                    const f16x2 a = pair_lo(lo), c = pair_hi(lo), e = pair_lo(hi), f = pair_hi(hi);
                    d += (f32)a.x * xb[i * 4] + (f32)a.y * xb[i * 4 + 1];
                    d += (f32)c.x * xb[i * 4 + 2] + (f32)c.y * xb[i * 4 + 3];
                    d += (f32)e.x * xb[16 + i * 4] + (f32)e.y * xb[17 + i * 4];
                    d += (f32)f.x * xb[18 + i * 4] + (f32)f.y * xb[19 + i * 4];
                }
            }
            acc += d * sc[b];
        }
        acc = lane_sum<LPR>(acc);
        if constexpr (NW > 1) { if (sub == 0) part[wave][r * PER + lane / LPR] = acc; }
        else if (sub == 0 && row < rows) store(row, ACT ? act(acc) : acc);
    }
    if constexpr (NW > 1) {
        barrier();
        if (wave != 0 || sub != 0) return;
#pragma unroll 1
        for (int r = 0; r < RW; ++r) {
            const int row = (group * RW + r) * PER + lane / LPR;
            f32 t = 0;
            for (int v = 0; v < NW; ++v) t += part[v][r * PER + lane / LPR];
            if (row < rows) store(row, ACT ? act(t) : t);
        }
    }
}

// The same for T tokens that share one read of the weights. Up to six inputs fit in registers: with more tokens the
// group goes over its rows twice, four at a time, and the weights come from the cache the second time.
// Every T uses the same shape and the same order of additions, so a token's result does not depend on its neighbours.
// 32 weights per lane, LPR lanes x NW waves per row, RW row-steps per group.
template <int FMT, int T, int LPR, int RW, int NW, bool ACT, class Store>
DEV void gemvt(const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW;
    LDS f32 part[NW][RW * PER][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
    constexpr int B = T <= 6 ? T : 4; // tokens past T are computed from token T - 1 and dropped
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
    f32 xr[B][32];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = ((const f32x4*)(x + (t0 + t < T ? t0 + t : T - 1) * K + blk * 32))[i];
            xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
#pragma unroll 1
    for (int r = 0; r < RW; ++r) {
        const int row = (group * RW + r) * PER + lane / LPR;
        const i64 at = (i64)row * (K / 32) + blk;
        f32 acc[B];
        if constexpr (FMT == Q8) {
            const u32x4* wp = (const u32x4*)(w + at * 32);
            const u32x4 w0 = wp[0], w1 = wp[1];
            const f32 sc = (f32)((const f16*)s)[at];
#pragma unroll
            for (int t = 0; t < B; ++t) acc[t] = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 q = i < 4 ? w0[i & 3] : w1[i & 3];
                const f32 q0 = (f32)(i32)(i8)q, q1 = (f32)(i32)(i8)(q >> 8), q2 = (f32)(i32)(i8)(q >> 16), q3 = (f32)((i32)q >> 24);
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const f32* xb = xr[t] + i * 4;
                    acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
                }
            }
#pragma unroll
            for (int t = 0; t < B; ++t) acc[t] *= sc;
        } else {                                           // router gate: f16 high parts, then f16 low parts * 2^12
            const f16x8* hp = (const f16x8*)(w + at * 64);
            const f16x8* lp = (const f16x8*)(w + (at + (i64)rows * (K / 32)) * 64);
            f16x8 u[4], v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { u[i] = hp[i]; v[i] = lp[i]; }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                f32 hi = 0, lo = 0;
#pragma unroll
                for (int i = 0; i < 32; ++i) { hi += (f32)u[i >> 3][i & 7] * xr[t][i]; lo += (f32)v[i >> 3][i & 7] * xr[t][i]; }
                acc[t] = hi + lo * (1.0f / 4096.0f);
            }
        }
#pragma unroll
        for (int t = 0; t < B; ++t) { const f32 v = lane_sum<LPR>(acc[t]); if (sub == 0 && t0 + t < T) part[wave][r * PER + lane / LPR][t0 + t] = v; }
    }
    }
    barrier();
#pragma unroll
    for (int j = l; j < RW * PER * T; j += NW * 32) {
        const int t = j % T, q = j / T, row = group * RW * PER + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (row < rows) store(t, row, ACT ? act(v) : v);
    }
}

#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8)
struct GemvArgs { const u8* w; const u8* s; const f32* x; f32* y; i32 rows; };   // x [T][columns], y [T][rows]
#define GEMV(name, T, LPR, RW, NW, ACT)                                                                          \
    KERNEL WG(NW * 32) void name##_t##T(GemvArgs a) {                                                            \
        gemvt<Q8, T, LPR, RW, NW, ACT>(a.w, a.s, a.x, gid(), a.rows, [&](int t, int r, f32 v) { a.y[(i64)t * a.rows + r] = v; }); \
    }
#define GEMVS(T)                                                                                                 \
    GEMV(d_gemv_768, T, 8, 4, 3, false)                    /* 16 rows per group */                               \
    GEMV(d_gemv_1536, T, 16, 4, 3, false)                  /* 8 rows per group */                                \
    GEMV(d_gemv_3072, T, 32, 4, 3, false)                  /* 4 rows per group, as the rest */                   \
    GEMV(d_gemv_3072_act, T, 32, 4, 3, true)                                                                     \
    GEMV(d_gemv_4096, T, 32, 4, 4, false)                                                                        \
    GEMV(d_gemv_6144, T, 32, 4, 6, false)                                                                        \
    GEMV(d_gemv_12288, T, 32, 4, 12, false)
PER_T(GEMVS)

// ================================================================ wide residual
// Optionally adds an update to the three streams, then produces one or two normalized reads of them.
template <class F> struct WideArgs {
    f32* st; const F* u1; const F* u2; const f32* n1; F* o1; const f32* n2; F* o2;
    f32 wr[3], rt[3], r1[3], r2[3]; f32 eps;
};
template <class F> DEV void wide(const WideArgs<F>& a) {
    LDS f32 sums[8][2];
    const int l = tid(), t = gid(), wave = l >> 5;
    f32* st = a.st + (i64)t * STREAMS * H;
    f32 m1[12], m2[12], s1 = 0, s2 = 0;
    // All loads first, stores last: the compiler cannot know that the buffers do not overlap, and with stores in between
    // every load waits for the one before it.
    f32 x[12], y[12], z[12], u[12], n1[12], n2[12];
#pragma unroll
    for (int i = 0; i < 12; ++i) { const int h = l + i * 256; x[i] = st[h]; y[i] = st[H + h]; z[i] = st[2 * H + h]; }
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 12; ++i) u[i] = (f32)a.u1[(i64)t * H + l + i * 256];
        if (a.u2)
#pragma unroll
            for (int i = 0; i < 12; ++i) u[i] += (f32)a.u2[(i64)t * H + l + i * 256];
    }
    if (a.o1)
#pragma unroll
        for (int i = 0; i < 12; ++i) n1[i] = a.n1[l + i * 256];
    if (a.o2)
#pragma unroll
        for (int i = 0; i < 12; ++i) n2[i] = a.n2[l + i * 256];
    if (a.u1) {
#pragma unroll
        for (int i = 0; i < 12; ++i) {
            x[i] = x[i] * a.rt[0] + a.wr[0] * u[i];
            y[i] = y[i] * a.rt[1] + a.wr[1] * u[i];
            z[i] = z[i] * a.rt[2] + a.wr[2] * u[i];
        }
#pragma unroll
        for (int i = 0; i < 12; ++i) { const int h = l + i * 256; st[h] = x[i]; st[H + h] = y[i]; st[2 * H + h] = z[i]; }
    }
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        m1[i] = x[i] * a.r1[0] + y[i] * a.r1[1] + z[i] * a.r1[2];
        m2[i] = x[i] * a.r2[0] + y[i] * a.r2[1] + z[i] * a.r2[2];
        s1 += m1[i] * m1[i];
        s2 += m2[i] * m2[i];
    }
    if (!a.o1) return;
    s1 = lane_sum<32>(s1);
    s2 = lane_sum<32>(s2);
    if ((l & 31) == 0) { sums[wave][0] = s1; sums[wave][1] = s2; }
    barrier();
    s1 = s2 = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s1 += sums[i][0]; s2 += sums[i][1]; }
    s1 = rsqrt(s1 / H + a.eps);
    s2 = rsqrt(s2 / H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        a.o1[(i64)t * H + h] = (F)(m1[i] * s1 * n1[i]);
        if (a.o2) a.o2[(i64)t * H + h] = (F)(m2[i] * s2 * n2[i]);
    }
}
KERNEL WG(256) void d_wide(WideArgs<f32> a) { wide(a); }
KERNEL WG(256) void p_wide(WideArgs<f16> a) { wide(a); }

// Token embedding straight from the page-locked Q8_0 table in host memory (34-byte blocks: f16 scale, 32 x i8).
// ids[t] is the token; decode passes the GPU-side token the sampler just wrote.
struct EmbedArgs { const u8* table; const u32* ids; f32* st; };
KERNEL WG(96) void d_embed(EmbedArgs a) {
    const int t = gid(), b = tid();
    const u8* blk = a.table + ((u64)a.ids[t] * 96 + b) * 34;
    const f32 sc = (f32) * (const f16*)blk;
    f32* st = a.st + (i64)t * STREAMS * H + b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u16 q = ((const u16*)(blk + 2))[i];
        const f32 v0 = (f32)(i32)(i8)q * sc, v1 = (f32)(i32)(i8)(q >> 8) * sc;
        st[i * 2] = st[H + i * 2] = st[2 * H + i * 2] = v0;
        st[i * 2 + 1] = st[H + i * 2 + 1] = st[2 * H + i * 2 + 1] = v1;
    }
}

// ================================================================ router
// Gate (FP32 split into f16 hi + f16 lo * 2^12, exact to ~23 bits) and latent down-projection in one launch.
struct RouterArgs { const f16* gate; const u8* dw; const u8* ds; const f32* x; f32* logits; f32* lat; };
template <int T> DEV void router(const RouterArgs& a) {
    const int g = gid();
    if (g < 128) gemvt<F16P, T, 32, 4, 3, false>((const u8*)a.gate, 0, a.x, g, EXPERTS, [&](int t, int r, f32 v) { a.logits[t * EXPERTS + r] = v; });
    else gemvt<Q8, T, 32, 4, 3, false>(a.dw, a.ds, a.x, g - 128, L, [&](int t, int r, f32 v) { a.lat[t * L + r] = v; });
}
#define ROUTER(T) KERNEL WG(96) void d_router_t##T(RouterArgs a) { router<T>(a); }
PER_T(ROUTER)

// Top-10 of 512 by sigmoid(logit) + bias; ties go to the lower id. One wave, 16 experts per lane.
DEV void topk10(const f32* logits, const f32* bias, u32* ids, f32* wts) {
    const int lane = tid() & 31;
    f32 key[16], sc[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + j * 32;
        sc[j] = sigmoid(logits[e]);
        key[j] = sc[j] + bias[e];
    }
    f32 sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bk = key[0], bs = sc[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < 16; ++j)
            if (key[j] > bk) { bk = key[j]; bs = sc[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi, u32 os) {
            const f32 o = as_f32(ok);
            if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; bs = as_f32(os); }
        };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi), xmask<1>(as_u32(bs)));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi), xmask<2>(as_u32(bs)));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi), xmask<4>(as_u32(bs)));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi), xmask<8>(as_u32(bs)));
        merge(swap16(as_u32(bk)), swap16(bi), swap16(as_u32(bs)));
        ids[k] = bi;
        wts[k] = bs;
        sum += bs;
        if ((bi & 31) == (u32)lane) key[bi >> 5] = -__builtin_inff();
    }
    const f32 inv = ROUTED_SCALE / sum;
#pragma unroll
    for (int k = 0; k < KX; ++k) wts[k] *= inv;
}

// What the GPU tells the CPU about one MoE layer of one token (coherent host memory).
struct Mail { volatile u32 seq; u32 n_cold; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 lat[L]; };
// The same decision for the expert kernels (device memory).
struct Route { u32 n_cold; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };

// Picks the experts, looks each one up in the on-GPU residency table, and mails the CPU its share.
// One group per token; the mails of one layer lie 4096 bytes apart.
struct RouteArgs { const f32* logits; const f32* bias; const f32* lat; const i32* table; Route* route; u8* mail; u32 seq, batch; };
KERNEL WG(32) void d_route(RouteArgs a) {
    const int lane = tid(), t = gid();
    const f32* lat = a.lat + t * L;
    Mail* mail = (Mail*)(a.mail + t * 4096);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX];
    topk10(a.logits + t * EXPERTS, a.bias, ids, wts);
    u32 cold = 0;
    i32 slots[KX];
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = a.table[ids[k]]; cold += slots[k] < 0; }
    if (cold) {
        f32 v[L / 32];
#pragma unroll
        for (int i = 0; i < L / 32; ++i) v[i] = lat[lane + i * 32];
#pragma unroll
        for (int i = 0; i < L / 32; ++i) mail->lat[lane + i * 32] = v[i];
    }
    if (lane < KX) {
        u32 id = 0; f32 wt = 0; i32 sl = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == lane) { id = ids[k]; wt = wts[k]; sl = slots[k]; }
        route->ids[lane] = mail->ids[lane] = id;
        route->wts[lane] = mail->wts[lane] = wt;
        route->slots[lane] = mail->slots[lane] = sl;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}

// In-stream update of the residency table, so every token sees one consistent table.
struct TableArgs { i32* table; u32 n; u32 pad; u32 idx[32]; i32 val[32]; };
KERNEL WG(32) void d_table(TableArgs a) {
    const u32 i = tid();
    if (i < a.n) a.table[a.idx[i]] = a.val[i];
}

// ================================================================ MoE FFN, decode
// First layers of the shared expert and of every resident routed expert, side by side in one launch.
struct FfnArgs {
    const u8* sw; const u8* ss; const f32* sx; f32* sy;    // shared expert
    const u8* arena; const Route* route; const f32* ex; f32* ey;
};
// Experts of token t: route[t], input ex + t * columns, output ey[t][expert][rows]. Every wave of a group has its own rows.
template <int T> DEV void ffn1(const FfnArgs& a) {
    const int g = gid();
    if (g < 1024) {
        gemvt<Q8, T, 32, 4, 3, true>(a.sw, a.ss, a.sx, g, I, [&](int t, int r, f32 v) { a.sy[t * I + r] = v; });
        return;
    }
    const int unit = (g - 1024) * 3 + (tid() >> 5), e = unit / 64, t = e / KX, k = e % KX;
    if (t >= T) return;
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 16, 1, true>(p, p + W_NIB, a.ex + t * L, unit % 64, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
}
// Rows q * 128 .. + 128 of an expert's second layer, from the columns whose input is not zero: usually one in six. Each of the
// four waves takes a quarter of the columns. Waiting for memory is what takes long here, so 32 columns are fetched at a time,
// without a branch in between: the list ends with columns times zero.
DEV void columns(const u8* w, const f32* x, int q, f32* y) {
    constexpr int PART = I / 4;
    LDS f32 val[4][PART + 32]; LDS u32 col[4][PART + 32]; LDS f32 part[4][32][4];
    const int lane = tid() & 31, wave = tid() >> 5;
    const u8* wq = w + q * (I * 64);
    const u8* sq = w + W_NIB + q * (I / 32 * 128);
    int n = 0;
#pragma unroll 1
    for (int i = 0; i < PART; i += 16 * 32) {
        f32 v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = x[wave * PART + i + j * 32 + lane];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 m = __builtin_amdgcn_ballot_w32(v[j] != 0.0f);
            const int at = n + __builtin_amdgcn_mbcnt_lo(m, 0);
            if (v[j] != 0.0f) { val[wave][at] = v[j]; col[wave][at] = wave * PART + i + j * 32 + lane; }
            n += __builtin_popcount(m);
        }
    }
    val[wave][n + lane] = 0; col[wave][n + lane] = 0;
    f32 a[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int i = 0; i < n; i += 32) {
        const u32 cv = col[wave][i + lane], xv = as_u32(0.5f * val[wave][i + lane]);
        u32 b[32], s[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const u32 c = __builtin_amdgcn_readlane(cv, j);
            b[j] = *(const u16*)(wq + c * 64 + (u64)(u32)(lane * 2));
            s[j] = *(const u32*)(sq + (c >> 5) * 128 + (u64)(u32)(lane * 4));
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const f32 v = as_f32(__builtin_amdgcn_readlane(xv, j));
            const u32 d = (b[j] & 0x0F0Fu) | ((b[j] & 0xF0F0u) << 12), h = mx_hi(d, d << 4);
            const f16x2 p0 = pair_lo(h), p1 = pair_hi(h);
            a[0] += (f32)p0.x * (v * e8m0((u8)s[j])); a[1] += (f32)p0.y * (v * e8m0((u8)(s[j] >> 8)));
            a[2] += (f32)p1.x * (v * e8m0((u8)(s[j] >> 16))); a[3] += (f32)p1.y * (v * e8m0((u8)(s[j] >> 24)));
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) part[wave][lane][j] = a[j];
    barrier();
    if (wave != 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = (part[0][lane][j] + part[1][lane][j]) + (part[2][lane][j] + part[3][lane][j]);
    f32* o = y + q * 128 + lane * 2;
    o[0] = a[0]; o[1] = a[1]; o[64] = a[2]; o[65] = a[3];
}
template <int T> DEV void ffn2(const FfnArgs& a) {
    const int g = gid(), e = g / 6, t = e / KX, k = e % KX;
    if (t >= T) {                                          // the experts come first: their waves take longest
        gemvt<Q8, T, 32, 4, 4, false>(a.sw, a.ss, a.sx, g - T * KX * 6, H, [&](int t, int r, f32 v) { a.sy[t * H + r] = v; });
        return;
    }
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
    columns(a.arena + (u64)slot * SLOT_BYTES + W_NIB + W_SCL, a.ex + e * I, g % 6, a.ey + e * L);
}
#define FFN(T)                                                  \
    KERNEL WG(96) void d_ffn1_t##T(FfnArgs a) { ffn1<T>(a); }   \
    KERNEL WG(128) void d_ffn2_t##T(FfnArgs a) { ffn2<T>(a); }
PER_T(FFN)

// Sums the experts in rank order (no atomics: the same result every run). If some were cold, waits here, on the GPU,
// for the CPU's sum; nothing else in the pipeline ever waits for the host.
struct MergeArgs { const Route* route; const f32* part; const volatile u32* flag; const f32* cpu; const f32* norm; f32* out; u32 seq; f32 eps; };
KERNEL WG(256) void d_merge(MergeArgs a) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5, t = gid();
    const Route* route = a.route + t;
    const f32* part = a.part + t * KX * L;
    const bool cold = route->n_cold != 0 && a.flag;       // the draft head has no flag: it goes on without its cold experts
    if (cold) {
        if (l == 0) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
        barrier();
    }
    f32 v[3], s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = cold ? a.cpu[t * L + r] : 0.0f;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (route->slots[k] >= 0) x += route->wts[k] * part[k * L + r];
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = v[i] * s * a.norm[l + i * 256];
}

// ================================================================ GDP (gated delta product), decode
// One workgroup per head does the whole block: conv + SiLU, three Householder-style delta updates of the 64 x 128
// state, the read-out and the gated norm. T tokens run one after another with the state in registers. The state after
// every token goes to its own ring entry, so dropping tokens (a stop, a wrong guess) costs nothing.
#define RING 9
struct GdpArgs {
    const f32* x; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm; f32* out;
    u8* st[RING]; u64 c_off, s_off; i32 ring, T; f32 eps;
};
KERNEL WG(256) void d_gdp(GdpArgs a) {
    LDS f32 c[704];                                        // q 128 | k 3 x 128 | v 3 x 64
    LDS f32 o[DV];
    const int h = gid(), l = tid(), wave = l >> 5, lane = l & 31;
    int chan[3]; f32 s0[3], s1[3], s2[3], w[3][4];
    const f32* conv_in = (const f32*)(a.st[a.ring] + a.c_off);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = l + j * 256;
        if (i >= 704) break;
        int ch;
        if (i < 128) ch = GQ + h * DK + i;
        else if (i < 512) ch = GK + (((i - 128) >> 7) * HEADS + h) * DK + ((i - 128) & 127);
        else ch = GV + (((i - 512) >> 6) * HEADS + h) * DV + ((i - 512) & 63);
        chan[j] = ch;
        const f32* p = conv_in + ch * 3;
        s0[j] = p[0]; s1[j] = p[1]; s2[j] = p[2];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[j][q] = a.conv[ch * 4 + q];
    }
    const i64 base = ((i64)h * DV + wave * 8) * DK + lane * 4;
    f32x4 s[8];
    const f32* ssm_in = (const f32*)(a.st[a.ring] + a.s_off);
#pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = *(const f32x4*)(ssm_in + base + r * DK);
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f32* xt = a.x + (i64)t * GDIM;
        u8* next = a.st[(a.ring + 1 + t) % RING];
        f32* conv_out = (f32*)(next + a.c_off);
        f32* ssm_out = (f32*)(next + a.s_off);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = l + j * 256;
            if (i >= 704) break;
            const f32 x = xt[chan[j]];
            c[i] = silu(s0[j] * w[j][0] + s1[j] * w[j][1] + s2[j] * w[j][2] + x * w[j][3]);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = x;
            f32* d = conv_out + chan[j] * 3;
            d[0] = s0[j]; d[1] = s1[j]; d[2] = x;
        }
        barrier();
        const f32 decay = __ocml_exp_f32(a.a_neg[h] * softplus(xt[GALPHA + h] + a.dt_bias[h]));
#pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay;
#pragma unroll
        for (int u = 0; u < HH; ++u) {
            const f32* kp = c + 128 + u * 128 + lane * 4;
            f32x4 k = {kp[0], kp[1], kp[2], kp[3]};
            k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
            const f32 beta = sigmoid(xt[GBETA + u * HEADS + h]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * ((c[512 + u * 64 + wave * 8 + r] - mem) * beta);
            }
        }
        const f32* qp = c + lane * 4;
        f32x4 q = {qp[0], qp[1], qp[2], qp[3]};
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const f32 y = lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
            if (lane == 0) o[wave * 8 + r] = y;
            *(f32x4*)(ssm_out + base + r * DK) = s[r];
        }
        barrier();
        if (wave == 0) {
            const int d0 = h * DV + lane * 2;
            const f32 g0 = o[lane * 2] * silu(xt[GGATE + d0]), g1 = o[lane * 2 + 1] * silu(xt[GGATE + d0 + 1]);
            const f32 n = rsqrt(lane_sum<32>(g0 * g0 + g1 * g1) / DV + a.eps);
            f32* out = a.out + (i64)t * HEADS * DV;
            out[d0] = g0 * n * a.norm[d0];
            out[d0 + 1] = g1 * n * a.norm[d0 + 1];
        }
    }
}

// ================================================================ prefill GEMM on the WMMA units
// Each wave computes P*16 tokens x Q*16 weight rows in registers; TW x NW waves share one staged tile of KS columns in LDS.
// The matrix unit does 70 T mult-adds/s, fetching operands from LDS is what limits it: big register tiles reuse each fetch.
// How operands and results lie in the lanes differs between RDNA 3 and RDNA 4: see `mmul` in prelude.h.
// Indexed [8 columns][row], so that the lanes of a wave read adjacent 16-byte pieces: no LDS bank conflicts.
template <int T, int N, int KS> struct Tile { f16x8 x[KS / 8][T]; f16x8 w[KS / 8][N]; };
template <int P, int Q> struct Acc { f32x8 c[P][Q]; };

// `len`: columns to multiply, if not all K.
template <int FMT, int TW, int NW, int P, int Q, int KS, class XRow>
DEV void gemm(Tile<TW * P * 16, NW * Q * 16, KS>& m, const u8* w, const u8* s, int K, int row0, int rows, int cnt, XRow xrow, Acc<P, Q>& acc, int len = 0) {
    constexpr int NT = TW * NW * 32, TT = TW * P * 16, NN = NW * Q * 16;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < (len ? len : K); k0 += KS) {
#pragma unroll
        for (int q = l; q < TT * (KS / 8); q += NT) {
            const int t = q / (KS / 8), off = (q % (KS / 8)) * 8;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (t < cnt) {
                if constexpr (FMT == BF16P) v = xrow(t, k0 + off);
                else v = *(const f16x8*)(xrow(t) + k0 + off);
            }
            m.x[off / 8][t] = v;
        }
        if constexpr (FMT == Q8) {
#pragma unroll
            for (int q = l; q < NN * (KS / 16); q += NT) {
                const int r = q / (KS / 16), off = (q % (KS / 16)) * 16, row = row0 + r;
                f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
                if (row < rows) {
                    const u32x4 v = *(const u32x4*)(w + (i64)row * K + k0 + off);
                    const f32 sc = (f32)((const f16*)s)[((i64)row * K + k0 + off) >> 5];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        lo[i] = (f16)((f32)(i32)(i8)(v[i >> 2] >> ((i & 3) * 8)) * sc);
                        hi[i] = (f16)((f32)(i32)(i8)(v[2 + (i >> 2)] >> ((i & 3) * 8)) * sc);
                    }
                }
                m.w[off / 8][r] = lo;
                m.w[off / 8 + 1][r] = hi;
            }
        } else if constexpr (FMT == MX4) {
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + r;
                const i64 b = ((i64)row * K + k0 + off) >> 5;
                const u32x4 v = ((const u32x4*)w)[b];
                const f16 sc = (f16)(0.5f * e8m0(s[b]));
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 lo = mx_hi(v[i], v[i] << 4), hi = mx_hi(v[i] >> 4, v[i]);
                    const f16x2 p0 = pair_lo(lo) * sc, p1 = pair_hi(lo) * sc, p2 = pair_lo(hi) * sc, p3 = pair_hi(hi) * sc;
                    const int o = (i & 1) * 4;
                    f16x8& d = e[i >> 1];
                    f16x8& g = e[2 + (i >> 1)];
                    d[o] = p0.x; d[o + 1] = p0.y; d[o + 2] = p1.x; d[o + 3] = p1.y;
                    g[o] = p2.x; g[o + 1] = p2.y; g[o + 2] = p3.x; g[o + 3] = p3.y;
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
        } else if constexpr (FMT == MX4C) {                // a lane turns 8 columns x 16 rows; whole tiles of 128 rows only
#pragma unroll
            for (int q = l; q < NN / 16 * (KS / 8); q += NT) {
                const int cg = q % (KS / 8), bg = q / (KS / 8), piece = row0 / 128 + (bg >> 3), at = (bg & 7) * 8, c0 = k0 + cg * 8;
                const u32x4 sv = *(const u32x4*)(s + (i64)piece * (K / 32 * 128) + (c0 >> 5) * 128 + at * 2);
                u32x2 v[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) v[c] = *(const u32x2*)(w + (i64)piece * (K * 64) + (c0 + c) * 64 + at);
                f16x8 e[16];
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const u32 lo = mx_hi(v[c][h], v[c][h] << 4), hi = mx_hi(v[c][h] >> 4, v[c][h]);
                        const f16x2 p0 = pair_lo(lo), p1 = pair_hi(lo), p2 = pair_lo(hi), p3 = pair_hi(hi);
                        e[h * 4][c] = p0.x; e[h * 4 + 1][c] = p0.y; e[h * 4 + 2][c] = p1.x; e[h * 4 + 3][c] = p1.y;
                        e[8 + h * 4][c] = p2.x; e[9 + h * 4][c] = p2.y; e[10 + h * 4][c] = p3.x; e[11 + h * 4][c] = p3.y;
                    }
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const f16 sc = (f16)(0.5f * e8m0((u8)(sv[(i & 7) >> 1] >> ((i & 1) * 8 + (i >> 3) * 16))));
                    m.w[cg][(bg >> 3) * 128 + at + (i & 7) + (i >> 3) * 64] = e[i] * sc;
                }
            }
        } else {
#pragma unroll
            for (int q = l; q < NN * (KS / 8); q += NT) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8, row = row0 + r;
                f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows) v = *(const f16x8*)((const f16*)w + (i64)row * K + k0 + off);
                m.w[off / 8][r] = v;
            }
        }
        barrier();
#pragma unroll
        for (int st = 0; st < KS / 16; ++st) {
            Operand fa[P], fb[Q];
#if RDNA4
            const int half = (l >> 4) & 1;                 // a lane needs only its 8 of the 16 columns
#pragma unroll
            for (int j = 0; j < P; ++j) fa[j] = m.x[st * 2 + half][t0 + j * 16 + n];
#pragma unroll
            for (int i = 0; i < Q; ++i) fb[i] = m.w[st * 2 + half][n0 + i * 16 + n];
#else
#pragma unroll
            for (int j = 0; j < P; ++j) {
                fa[j].lo = m.x[st * 2][t0 + j * 16 + n];
                fa[j].hi = m.x[st * 2 + 1][t0 + j * 16 + n];
            }
#pragma unroll
            for (int i = 0; i < Q; ++i) {
                fb[i].lo = m.w[st * 2][n0 + i * 16 + n];
                fb[i].hi = m.w[st * 2 + 1][n0 + i * 16 + n];
            }
#endif
#pragma unroll
            for (int j = 0; j < P; ++j)
#pragma unroll
                for (int i = 0; i < Q; ++i) {
                    if constexpr (FMT == BF16P) acc.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa[j]), __builtin_bit_cast(OperandB, fb[i]), acc.c[j][i]);
                    else acc.c[j][i] = mmul(fa[j], fb[i], acc.c[j][i]);
                }
        }
        barrier();
    }
}
// Calls store(token in tile, weight row in tile, value) for every result of this lane.
template <int TW, int P, int Q, class Store> DEV void gemm_out(const Acc<P, Q>& acc, Store store) {
    const int l = tid(), wave = l >> 5, n = l & 31;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token(t0 + j * 16, n, q), n0 + i * 16 + (n & 15), acc.c[j][i][q]);
}

struct GemmArgs { const u8* w; const u8* s; const f16* x; f16* y; i32 T, K, N; };
template <int FMT, bool ACT, int TW, int NW, int P, int Q, int KS> DEV void dense_gemm(const GemmArgs& a) {
    LDS Tile<TW * P * 16, NW * Q * 16, KS> m;
    const int t0 = gid() * TW * P * 16, r0 = gidy() * NW * Q * 16;
    Acc<P, Q> c;
    gemm<FMT, TW, NW, P, Q, KS>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    gemm_out<TW, P, Q>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.N + r0 + r] = (f16)(ACT ? act(v) : v);
    });
}
// 128 tokens x 128 rows per group; shape picked by measurement
KERNEL WG(128) void p_gemm(GemmArgs a) { dense_gemm<Q8, false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act(GemmArgs a) { dense_gemm<Q8, true, 2, 2, 4, 4, 32>(a); }

struct GateArgs { const f16* gate; const f16* x; f32* y; i32 T; };
KERNEL WG(128) void p_gate(GateArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gid() * 128, r0 = gidy() * 128;
    auto xr = [&](int t) { return a.x + (i64)(t0 + t) * H; };
    Acc<4, 4> hi, lo;
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)a.gate, 0, H, r0, EXPERTS, a.T - t0, xr, hi);
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)(a.gate + EXPERTS * H), 0, H, r0, EXPERTS, a.T - t0, xr, lo);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) hi.c[j][i] += lo.c[j][i] * (1.0f / 4096.0f);
    gemm_out<2>(hi, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * EXPERTS + r0 + r] = v; });
}

struct PRouteArgs { const f32* logits; const f32* bias; u32* ids; f32* wts; };
KERNEL WG(32) void p_route(PRouteArgs a) {
    const int t = gid(), lane = tid();
    u32 ids[KX]; f32 wts[KX];
    topk10(a.logits + (i64)t * EXPERTS, a.bias, ids, wts);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < KX; ++k) { a.ids[t * KX + k] = ids[k]; a.wts[t * KX + k] = wts[k]; }
}

// Routed experts in prefill: up to 64 tokens of one expert per group. task = token * 10 + rank.
struct Group { const u8* expert; u32 off; u32 cnt; };
struct ExpertArgs { const Group* groups; const u32* tasks; const f16* lat; f16* inter; f32* part; };
KERNEL WG(128) void p_expert1(ExpertArgs a) {
    LDS Tile<64, 256, 32> m;
    const Group g = a.groups[gid()];
    const int r0 = gidy() * 256;
    Acc<4, 4> c;
    gemm<MX4, 1, 4, 4, 4, 32>(m, g.expert, g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
KERNEL WG(128) void p_expert2(ExpertArgs a) {
    LDS Tile<64, 256, 64> m;
    const Group g = a.groups[gid()];
    const int r0 = gidy() * 256;
    const u8* w = g.expert + W_NIB + W_SCL;
    Acc<4, 4> c;
    gemm<MX4C, 1, 4, 4, 4, 64>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}

// on_gpu[task] = 1 where `part` holds a GPU result; the CPU's experts are already summed per token in `cpu`.
struct PMergeArgs { const f32* wts; const u8* on_gpu; const f32* part; const f32* cpu; const f32* norm; f16* out; f32 eps; };
KERNEL WG(256) void p_merge(PMergeArgs a) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5;
    const i64 t = gid();
    f32 v[3], s = 0;
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = a.cpu ? a.cpu[t * L + r] : 0.0f;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (a.on_gpu[t * KX + k]) x += a.wts[t * KX + k] * a.part[(t * KX + k) * L + r];
        v[i] = x;
        s += x * x;
    }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[wave] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / L + a.eps);
#pragma unroll
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = (f16)(v[i] * s * a.norm[l + i * 256]);
}

// ================================================================ GDP, prefill
struct PGdpArgs {
    const f16* x; f16* c; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm;
    const f32* conv_in; f32* conv_out; const f32* ssm_in; f32* ssm_out; f16* o; i32 T; f32 eps;
};
// Causal 4-tap convolution + SiLU, all tokens in parallel; the last token's group writes the new conv state.
KERNEL WG(256) void p_conv(PGdpArgs a) {
    const int ch = gid() * 256 + tid(), t = gidy();
    const f32* w = a.conv + ch * 4;
    auto at = [&](int i) { return i >= 0 ? (f32)a.x[(i64)i * GDIM + ch] : a.conv_in[ch * 3 + 3 + i]; };
    const f32 x3 = at(t), x2 = at(t - 1), x1 = at(t - 2), x0 = at(t - 3);
    a.c[(i64)t * GCONV + ch] = (f16)silu(x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3]);
    if (t == a.T - 1) { f32* d = a.conv_out + ch * 3; d[0] = x1; d[1] = x2; d[2] = x3; }
}
// The recurrence itself: one wave owns 4 of a head's 64 state rows and walks the tokens in order.
KERNEL WG(32) void p_gdp(PGdpArgs a) {
    const int h = gid(), v0 = gidy() * 4, lane = tid();
    const i64 base = ((i64)h * DV + v0) * DK + lane * 4;
    f32x4 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = *(const f32x4*)(a.ssm_in + base + r * DK);
    const f32 an = a.a_neg[h], db = a.dt_bias[h];
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f16* x = a.x + (i64)t * GDIM;
        const f16* c = a.c + (i64)t * GCONV;
        const f32 decay = __ocml_exp_f32(an * softplus((f32)x[GALPHA + h] + db));
#pragma unroll
        for (int r = 0; r < 4; ++r) s[r] *= decay;
#pragma unroll
        for (int u = 0; u < HH; ++u) {
            const f16x4 kr = *(const f16x4*)(c + GK + (u * HEADS + h) * DK + lane * 4);
            const f16x4 vr = *(const f16x4*)(c + GV + (u * HEADS + h) * DV + v0);
            f32x4 k = {(f32)kr.x, (f32)kr.y, (f32)kr.z, (f32)kr.w};
            k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
            const f32 beta = sigmoid((f32)x[GBETA + u * HEADS + h]);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * (((f32)vr[r] - mem) * beta);
            }
        }
        const f16x4 qr = *(const f16x4*)(c + GQ + h * DK + lane * 4);
        f32x4 q = {(f32)qr.x, (f32)qr.y, (f32)qr.z, (f32)qr.w};
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f;
        f16x4 y;
#pragma unroll
        for (int r = 0; r < 4; ++r) y[r] = (f16)lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
        if (lane == 0) *(f16x4*)(a.o + ((i64)t * HEADS + h) * DV + v0) = y;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) *(f32x4*)(a.ssm_out + base + r * DK) = s[r];
}
// Gated per-head norm, in place on o.
KERNEL WG(32) void p_gdp_norm(PGdpArgs a) {
    const int h = gid(), t = gidy(), lane = tid(), d0 = h * DV + lane * 2;
    const f16* x = a.x + (i64)t * GDIM + GGATE + d0;
    f16* o = a.o + (i64)t * HEADS * DV + d0;
    const f32 g0 = (f32)o[0] * silu((f32)x[0]), g1 = (f32)o[1] * silu((f32)x[1]);
    const f32 n = rsqrt(lane_sum<32>(g0 * g0 + g1 * g1) / DV + a.eps);
    o[0] = (f16)(g0 * n * a.norm[d0]);
    o[1] = (f16)(g1 * n * a.norm[d0 + 1]);
}

// ================================================================ DSA attention
// KV lives at the top end of the expert arena in blocks of 4096 positions growing downwards; each block holds, for
// each of the 8 attention layers, K (256 x f16), V (256 x f16) and the indexer key (128 x f16) per position.
#define KV_POS 4096u
#define KV_LAYER (KV_POS * (2u * 2u * AD + 2u * ID))
#define KV_BLOCK (8ull * KV_LAYER)
DEV f16* kv_block(u8* end, int layer, u32 pos) { return (f16*)(end - ((pos / KV_POS) + 1) * KV_BLOCK + (u64)layer * KV_LAYER); }
DEV f16* kv_k(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + (pos % KV_POS) * AD; }
DEV f16* kv_v(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * AD + (pos % KV_POS) * AD; }
DEV f16* kv_i(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * 2 * AD + (pos % KV_POS) * ID; }

struct AttnArgs {
    const void* x;                                         // fused projection, or the block input for a_idxq
    u8* kv; f32* q; f32* iw; const f32* nw; const f32* nb; void* y;
    f32* score; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;             // pos = position of the first token of this batch
};
DEV int keys_of(const AttnArgs& a, int t) { const int n = a.pos + t + 1; return n < TOPN ? n : TOPN; }

// Splits the fused projection: scaled queries out, K / V / layer-normed indexer key into the cache.
template <class F> DEV void attn_prep(const AttnArgs& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
#pragma unroll
    for (int i = 0; i < 16; ++i) a.q[(i64)t * AH * AD + l + i * 256] = (f32)x[AQ + l + i * 256] * (1.0f / 16.0f);
    kv_k(a.kv, a.layer, pos)[l] = (f16)x[AK + l];
    kv_v(a.kv, a.layer, pos)[l] = (f16)x[AV + l];
    if (l < IH) a.iw[t * IH + l] = (f32)x[AIW + l] * 0.044194173824159216f; // 1/sqrt(4 * 128)
    const f32 v = l < ID ? (f32)x[AIK + l] : 0.0f;
    const f32 s = lane_sum<32>(v), q = lane_sum<32>(v * v);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    if (l >= ID) return;
    const f32 mean = (sums[0][0] + sums[1][0] + sums[2][0] + sums[3][0]) / ID;
    const f32 var = (sums[0][1] + sums[1][1] + sums[2][1] + sums[3][1]) / ID - mean * mean;
    kv_i(a.kv, a.layer, pos)[l] = (f16)((v - mean) * rsqrt((var > 0 ? var : 0) + a.eps) * a.nw[l] + a.nb[l]);
}
KERNEL WG(256) void d_attn_prep(AttnArgs a) { attn_prep<f32>(a); }
KERNEL WG(256) void p_attn_prep(AttnArgs a) { attn_prep<f16>(a); }

// LayerNorm of the block input for the indexer query.
template <class F> DEV void idx_norm(const AttnArgs& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const F* x = (const F*)a.x + (i64)t * H;
    f32 s = 0, q = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) { const f32 v = (f32)x[l + i * 256]; s += v; q += v * v; }
    s = lane_sum<32>(s); q = lane_sum<32>(q);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    s = q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { s += sums[i][0]; q += sums[i][1]; }
    const f32 mean = s / H, var = q / H - mean * mean, inv = rsqrt((var > 0 ? var : 0) + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        ((F*)a.y)[(i64)t * H + h] = (F)(((f32)x[h] - mean) * inv * a.nw[h] + a.nb[h]);
    }
}
KERNEL WG(256) void d_idx_norm(AttnArgs a) { idx_norm<f32>(a); }
KERNEL WG(256) void p_idx_norm(AttnArgs a) { idx_norm<f16>(a); }

// Indexer score of 128 keys for one token: sum over 4 heads of weight * max(0, q . k). x = indexer queries [T][512].
template <class F> DEV void idx_score(const AttnArgs& a) {
    const int t = gidy(), lane = tid(), sub = lane & 7, n = a.pos + t + 1;
    const int j0 = gid() * 128;
    if (j0 >= n) return;
    const F* qp = (const F*)a.x + (i64)t * IH * ID;
    f32 q[IH][16], w[IH];
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        w[h] = a.iw[t * IH + h];
#pragma unroll
        for (int i = 0; i < 16; ++i) q[h][i] = (f32)qp[h * ID + sub * 16 + i];
    }
    const f16* base = kv_i(a.kv, a.layer, j0);             // 128 keys never cross a 4096 block
#pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        const int j = r * 4 + (lane >> 3);
        const f16x8* kp = (const f16x8*)(base + j * ID + sub * 16);
        const f16x8 k0 = kp[0], k1 = kp[1];
        f32 tot = 0;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += q[h][i] * (f32)k0[i] + q[h][8 + i] * (f32)k1[i];
            d = lane_sum<8>(d);
            tot += w[h] * (d > 0 ? d : 0);
        }
        if (sub == 0 && j0 + j < n) a.score[(i64)t * a.stride + j0 + j] = tot;
    }
}
// Decode: T consecutive tokens share one read of the keys.
template <int T> DEV void idx_scores(const AttnArgs& a) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * 128;
    constexpr int B = T <= 6 ? T : 4; // as in gemvt
#pragma unroll 1
    for (int t0 = 0; t0 < T; t0 += B) {
    f32 q[B][IH][8], w[B][IH];
#pragma unroll
    for (int t = 0; t < B; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            const int tt = t0 + t < T ? t0 + t : T - 1;
            w[t][h] = a.iw[tt * IH + h];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[t][h][i] = ((const f32*)a.x)[(tt * IH + h) * ID + sub * 8 + i];
        }
    const f16* base = kv_i(a.kv, a.layer, j0);             // 128 keys never cross a 4096 block
#pragma unroll 4
    for (int r = 0; r < 64; ++r) {
        const int j = r * 2 + (lane >> 4);
        const f16x8 k = *(const f16x8*)(base + j * ID + sub * 8);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            f32 tot = 0;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32 d = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += q[t][h][i] * (f32)k[i];
                d = lane_sum<16>(d);
                tot += w[t][h] * (d > 0 ? d : 0);
            }
            if (sub == 0 && t0 + t < T && j0 + j <= a.pos + t0 + t) a.score[(i64)(t0 + t) * a.stride + j0 + j] = tot;
        }
    }
    }
}
#define IDX(T) KERNEL WG(32) void d_idx_score_t##T(AttnArgs a) { idx_scores<T>(a); }
PER_T(IDX)
KERNEL WG(32) void p_idx_score(AttnArgs a) { idx_score<f16>(a); }

// q . k for `chunk` keys and all 16 heads. list == null: every position so far.
KERNEL WG(32) void a_dot(AttnArgs a) {
    const int t = gidy(), lane = tid(), n = keys_of(a, t), i0 = gid() * a.chunk;
    if (i0 >= n) return;
    f32 q[AH][8];
#pragma unroll
    for (int h = 0; h < AH; ++h) {
        const f32x4* p = (const f32x4*)(a.q + ((i64)t * AH + h) * AD + lane * 8);
        const f32x4 u = p[0], v = p[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[h][i] = u[i]; q[h][4 + i] = v[i]; }
    }
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 k = *(const f16x8*)(kv_k(a.kv, a.layer, p) + lane * 8);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (f32)k[j];
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * TOPN + i] = mine;
    }
}
// Softmax of one head's row, in place.
KERNEL WG(256) void a_soft(AttnArgs a) {
    LDS f32 r[8];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    f32* p = a.dots + ((i64)t * AH + h) * TOPN;
    f32 v[8], m = -3.4e38f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int j = l + i * 256; v[i] = j < n ? p[j] : -3.4e38f; m = v[i] > m ? v[i] : m; }
    auto mx = [&](u32 o) { const f32 f = as_f32(o); m = f > m ? f : m; };
    mx(xmask<1>(as_u32(m))); mx(xmask<2>(as_u32(m))); mx(xmask<4>(as_u32(m))); mx(xmask<8>(as_u32(m))); mx(swap16(as_u32(m)));
    if ((l & 31) == 0) r[l >> 5] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = r[i] > m ? r[i] : m;
    barrier();
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = l + i * 256 < n ? __ocml_exp_f32(v[i] - m) : 0.0f; s += v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += r[i];
    s = 1.0f / s;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (l + i * 256 < n) p[l + i * 256] = v[i] * s;
}
// Weighted sum of `chunk` values for all 16 heads into part[t][chunk][head][256].
KERNEL WG(32) void a_val(AttnArgs a) {
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 v = *(const f16x8*)(kv_v(a.kv, a.layer, p) + lane * 8);
        const f32x4 v0 = {(f32)v[0], (f32)v[1], (f32)v[2], (f32)v[3]}, v1 = {(f32)v[4], (f32)v[5], (f32)v[6], (f32)v[7]};
#pragma unroll
        for (int h = 0; h < AH; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
template <class F> DEV void attn_sum(const AttnArgs& a) {
    const int t = gidy(), d = gid() * 256 + tid(), n = keys_of(a, t);
    const int chunks = (TOPN + a.chunk - 1) / a.chunk, used = (n + a.chunk - 1) / a.chunk;
    f32 s = 0;
    for (int c = 0; c < used; ++c) s += a.part[((i64)t * chunks + c) * AH * AD + d];
    ((F*)a.y)[(i64)t * AH * AD + d] = (F)s;
}
KERNEL WG(256) void d_attn_sum(AttnArgs a) { attn_sum<f32>(a); }
KERNEL WG(256) void p_attn_sum(AttnArgs a) { attn_sum<f16>(a); }

// ================================================================ exact top-2048 of up to 1M floats
// Radix select in three digit passes (11 + 11 + 10 bits), then an order-preserving emit: the list comes out sorted by
// index, with ties at the threshold going to the lower index, so it is the same every run.
// Row t has n0 + t * inc values. A row with at most 2048 values emits 0..n-1.
struct TopArgs { const f32* v; u32* hist; u32* meta; u32* cnt; i32* out; i32 stride, n0, inc, level; };
#define TB 8192                                            // values per workgroup
DEV u32 okey(f32 f) { const u32 u = as_u32(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
DEV int lshift(int level) { return level == 0 ? 21 : level == 1 ? 10 : 0; }

KERNEL WG(256) void t_hist(TopArgs a) {
    LDS u32 hb[2048];
    const int t = gidy(), l = tid(), n = a.n0 + t * a.inc;
    const int j0 = gid() * TB;
    if (n <= TOPN || j0 >= n) return;
    for (int i = l; i < 2048; i += 256) hb[i] = 0;
    barrier();
    const int sh = lshift(a.level);
    const u32 mask = a.level == 0 ? 0u : ~0u << lshift(a.level - 1), pre = a.level == 0 ? 0u : a.meta[t * 4];
    const u32 dm = a.level == 2 ? 1023 : 2047;
    const f32* v = a.v + (i64)t * a.stride + j0;
#pragma unroll 4
    for (int i = l; i < TB; i += 256) {
        if (j0 + i >= n) break;
        const u32 k = okey(v[i]);
        if ((k & mask) == pre) __atomic_fetch_add(&hb[(k >> sh) & dm], 1u, __ATOMIC_RELAXED);
    }
    barrier();
    u32* g = a.hist + (i64)t * 2048;
    for (int i = l; i < 2048; i += 256) if (hb[i]) __atomic_fetch_add(&g[i], hb[i], __ATOMIC_RELAXED);
}
// Finds the digit that holds the 2048th largest value; clears the histogram for the next pass. meta = {prefix, remaining}
KERNEL WG(32) void t_pick(TopArgs a) {
    LDS u32 grp[32];
    LDS u32 sel[2];
    LDS u32 bins[64];
    const int t = gidy(), l = tid();
    if (a.n0 + t * a.inc <= TOPN) return;
    u32* g = a.hist + (i64)t * 2048;
    u32 b[64], s = 0;                                      // lane l owns bins 2047 - 64 l downwards
#pragma unroll
    for (int i = 0; i < 64; ++i) { b[i] = g[2047 - l * 64 - i]; s += b[i]; }
#pragma unroll
    for (int i = 0; i < 64; ++i) g[2047 - l * 64 - i] = 0;
    grp[l] = s;
    barrier();
    if (l == 0) {
        u32 rem = a.level == 0 ? TOPN : a.meta[t * 4 + 1];
        int i = 0;
        while (i < 31 && grp[i] < rem) rem -= grp[i++];
        sel[0] = i; sel[1] = rem;
    }
    barrier();
    if (l == (int)sel[0])
#pragma unroll
        for (int i = 0; i < 64; ++i) bins[i] = b[i];
    barrier();
    if (l == 0) {
        u32 rem = sel[1];
        int i = 0;
        while (i < 63 && bins[i] < rem) rem -= bins[i++];
        const u32 digit = 2047 - sel[0] * 64 - i;
        a.meta[t * 4] = (a.level == 0 ? 0u : a.meta[t * 4]) | digit << lshift(a.level);
        a.meta[t * 4 + 1] = rem;                           // after the last pass: how many ties to keep
    }
}
KERNEL WG(256) void t_count(TopArgs a) {
    LDS u32 r[8][2];
    const int t = gidy(), l = tid(), n = a.n0 + t * a.inc, j0 = gid() * TB;
    if (n <= TOPN || j0 >= n) return;
    const u32 th = a.meta[t * 4];
    const f32* v = a.v + (i64)t * a.stride + j0;
    u32 gt = 0, eq = 0;
#pragma unroll 4
    for (int i = l; i < TB; i += 256) {
        if (j0 + i >= n) break;
        const u32 k = okey(v[i]);
        gt += k > th; eq += k == th;
    }
    gt += xmask<1>(gt); gt += xmask<2>(gt); gt += xmask<4>(gt); gt += xmask<8>(gt); gt += swap16(gt);
    eq += xmask<1>(eq); eq += xmask<2>(eq); eq += xmask<4>(eq); eq += xmask<8>(eq); eq += swap16(eq);
    if ((l & 31) == 0) { r[l >> 5][0] = gt; r[l >> 5][1] = eq; }
    barrier();
    if (l == 0) {
        gt = eq = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { gt += r[i][0]; eq += r[i][1]; }
        a.cnt[((i64)t * 128 + gid()) * 2] = gt;
        a.cnt[((i64)t * 128 + gid()) * 2 + 1] = eq;
    }
}
KERNEL WG(256) void t_emit(TopArgs a) {
    LDS u32 c[256][2];
    const int t = gidy(), l = tid(), n = a.n0 + t * a.inc, g = gid(), j0 = g * TB;
    i32* out = a.out + (i64)t * TOPN;
    if (n <= TOPN) {
        if (g == 0) for (int i = l; i < n; i += 256) out[i] = i;
        return;
    }
    if (j0 >= n) return;
    const u32 th = a.meta[t * 4], ties = a.meta[t * 4 + 1];
    const f32* v = a.v + (i64)t * a.stride + j0 + l * (TB / 256);   // contiguous run per thread: keeps index order
    u32 gm = 0, em = 0;
#pragma unroll 8
    for (int i = 0; i < TB / 256; ++i) {
        if (j0 + l * (TB / 256) + i >= n) break;
        const u32 k = okey(v[i]);
        gm |= (u32)(k > th) << i; em |= (u32)(k == th) << i;
    }
    c[l][0] = __builtin_popcount(gm);
    c[l][1] = __builtin_popcount(em);
    barrier();
    u32 gt = 0, eq = 0;
    if (gm | em) {
        const u32* cnt = a.cnt + (i64)t * 256;
        for (int i = 0; i < g; ++i) { gt += cnt[i * 2]; eq += cnt[i * 2 + 1]; }
        for (int i = 0; i < l; ++i) { gt += c[i][0]; eq += c[i][1]; }
    }
    for (u32 m = gm | em; m; m &= m - 1) {
        const int i = __builtin_ctz(m);
        const u32 at = gt + (eq < ties ? eq : ties);
        if (gm >> i & 1) { out[at] = j0 + l * (TB / 256) + i; ++gt; }
        else { if (eq < ties) out[at] = j0 + l * (TB / 256) + i; ++eq; }
    }
}

// ================================================================ sampling
struct Out { volatile u32 seq; u32 token; u32 overflow; f32 max_logit; };
struct SampleArgs {
    const f32* logits; f32* red; const i32* list; u32* token; Out* out;
    u32 seq; i32 mode, top_k; f32 inv_temp, top_p, min_p, u;
};
#define VOCAB 262144
// Repetition penalties, before anything is drawn. Each entry: token (top bit: also divide by `rep`), amount to subtract.
struct AdjustArgs { f32* logits; const u32* list; i32 n; f32 rep; };
KERNEL WG(64) void s_adjust(AdjustArgs a) {
    const int i = gid() * 64 + tid();
    if (i >= a.n) return;
    const u32 e = a.list[i * 2];
    f32* l = a.logits + (e & 0x7FFFFFFFu);
    f32 v = *l;
    if (e >> 31) v = v > 0 ? v / a.rep : v * a.rep;
    *l = v - as_f32(a.list[i * 2 + 1]);
}
KERNEL WG(256) void s_max(SampleArgs a) {                  // 64 groups of 4096: red[g] = {max, argmax}
    LDS f32 r[8]; LDS u32 ri[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f; u32 mi = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const u32 j = g * 4096 + i * 256 + l; const f32 v = a.logits[j]; if (v > m) { m = v; mi = j; } }
    auto mg = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > m || (f == m && oi < mi)) { m = f; mi = oi; } };
    mg(xmask<1>(as_u32(m)), xmask<1>(mi)); mg(xmask<2>(as_u32(m)), xmask<2>(mi)); mg(xmask<4>(as_u32(m)), xmask<4>(mi));
    mg(xmask<8>(as_u32(m)), xmask<8>(mi)); mg(swap16(as_u32(m)), swap16(mi));
    if ((l & 31) == 0) { r[l >> 5] = m; ri[l >> 5] = mi; }
    barrier();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[i] > m || (r[i] == m && ri[i] < mi)) { m = r[i]; mi = ri[i]; }
        a.red[g * 4] = m;
        ((u32*)a.red)[g * 4 + 1] = mi;
    }
}
DEV u32 rnd(u32 x, u32 y, u32 z) {                         // pcg3d hash
    x = x * 1664525u + 1013904223u; y = y * 1664525u + 1013904223u; z = z * 1664525u + 1013904223u;
    x += y * z; y += z * x; z += x * y;
    x ^= x >> 16; y ^= y >> 16; z ^= z >> 16;
    x += y * z; y += z * x; z += x * y;
    return x;
}
// Full-vocabulary sampling (no top-k, top-p = 1) by the Gumbel-max trick: exact, no sort. red[64 + g] = {key, token}
KERNEL WG(256) void s_gum(SampleArgs a) {
    LDS f32 r[8]; LDS u32 ri[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f;
    for (int i = 0; i < 64; ++i) m = a.red[i * 4] > m ? a.red[i * 4] : m;
    f32 b = -3.4e38f; u32 bi = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u32 j = g * 4096 + i * 256 + l;
        const f32 z = (a.logits[j] - m) * a.inv_temp;
        const f32 w = ((f32)rnd(j, 0x9E3779B9u, as_u32(a.u)) + 0.5f) * 2.3283062e-10f;
        const f32 k = z - __ocml_log_f32(-__ocml_log1p_f32(w < 0.99999994f ? -w : -0.99999994f));
        if (__ocml_exp_f32(z) >= a.min_p && k > b) { b = k; bi = j; }
    }
    auto mg = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > b || (f == b && oi < bi)) { b = f; bi = oi; } };
    mg(xmask<1>(as_u32(b)), xmask<1>(bi)); mg(xmask<2>(as_u32(b)), xmask<2>(bi)); mg(xmask<4>(as_u32(b)), xmask<4>(bi));
    mg(xmask<8>(as_u32(b)), xmask<8>(bi)); mg(swap16(as_u32(b)), swap16(bi));
    if ((l & 31) == 0) { r[l >> 5] = b; ri[l >> 5] = bi; }
    barrier();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[i] > b) { b = r[i]; bi = ri[i]; }
        a.red[(64 + g) * 4] = b;
        ((u32*)a.red)[(64 + g) * 4 + 1] = bi;
    }
}
KERNEL WG(256) void s_sum(SampleArgs a) {                  // red[g].z = sum of exp((logit - max) / T)
    LDS f32 r[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f;
    for (int i = 0; i < 64; ++i) m = a.red[i * 4] > m ? a.red[i * 4] : m;
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) s += __ocml_exp_f32((a.logits[g * 4096 + i * 256 + l] - m) * a.inv_temp);
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    if (l == 0) { s = 0; for (int i = 0; i < 8; ++i) s += r[i]; a.red[g * 4 + 2] = s; }
}
// Sorts the 2048 best logits, applies top-k / top-p / min-p and draws with the host-supplied uniform number u.
// If the nucleus is larger than 2048 tokens it says so (overflow) and the host redraws from the full logits.
KERNEL WG(256) void s_pick(SampleArgs a) {
    LDS f32 v[TOPN]; LDS u32 id[TOPN];
    const int l = tid();
    u32 tok = 0, over = 0;
    f32 m = -3.4e38f, z = 0;
    if (l == 0) for (int i = 0; i < 64; ++i) {
        if (a.red[i * 4] > m) { m = a.red[i * 4]; tok = ((const u32*)a.red)[i * 4 + 1]; }
        z += a.red[i * 4 + 2];
    }
    if (a.mode == 2 && l == 0) {
        f32 b = -3.4e38f;
        for (int i = 64; i < 128; ++i) if (a.red[i * 4] > b) { b = a.red[i * 4]; tok = ((const u32*)a.red)[i * 4 + 1]; }
    }
    if (a.mode == 0) {                                     // 0 = sorted nucleus, 1 = greedy, 2 = full vocabulary
#pragma unroll
        for (int i = 0; i < 8; ++i) { const u32 j = a.list[l + i * 256]; id[l + i * 256] = j; v[l + i * 256] = a.logits[j]; }
        barrier();
        for (int k = 2; k <= TOPN; k <<= 1)                // bitonic, descending; equal logits: lower id first
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int q = l; q < TOPN / 2; q += 256) {
                    const int x = (q & ~(j - 1)) * 2 + (q & (j - 1));
                    const int y = j == k >> 1 ? x ^ (k - 1) : x + j;
                    const f32 p = v[x], r = v[y];
                    const u32 pi = id[x], ri = id[y];
                    if (r > p || (r == p && ri < pi)) { v[x] = r; v[y] = p; id[x] = ri; id[y] = pi; }
                }
                barrier();
            }
        if (l == 0) {
            const int lim = a.top_k > 0 && a.top_k < TOPN ? a.top_k : TOPN;
            f32 cum = 0;
            int n = 0;
            bool cut = a.top_k > 0 && a.top_k <= TOPN;
            while (n < lim) {
                const f32 p = __ocml_exp_f32((v[n] - m) * a.inv_temp);
                if (p < a.min_p) { cut = true; break; }
                cum += p; ++n;
                if (cum >= a.top_p * z) { cut = true; break; }
            }
            over = !cut;
            f32 r = a.u * cum;
            int i = 0;
            for (; i < n - 1; ++i) { r -= __ocml_exp_f32((v[i] - m) * a.inv_temp); if (r < 0) break; }
            tok = id[i];
        }
    }
    if (l == 0) {
        *a.token = tok;
        a.out->token = tok; a.out->overflow = over; a.out->max_logit = m;
        __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
        host_store(&a.out->seq, a.seq);
    }
}
// Puts a host-chosen token where the next step reads it.
struct TokenArgs { u32* token; u32 v; };
KERNEL WG(1) void d_token(TokenArgs a) { *a.token = a.v; }

// Plain copy, n bytes (a multiple of 4096), e.g. page-locked host memory -> VRAM inside the main stream.
struct CopyArgs { void* dst; const void* src; };
KERNEL WG(256) void d_copy(CopyArgs a) {
    const u64 i = (u64)gid() * 256 + tid();
    ((u32x4*)a.dst)[i] = ((const u32x4*)a.src)[i];
}
struct FlagArgs { u32* flag; u32 v; };
KERNEL WG(1) void d_flag(FlagArgs a) {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.flag, a.v);
}
// ================================================================ draft head
// One plain residual stream: adds up to two updates to it, then one or two normalized reads.
struct NormArgs { f32* x; const f32* u1; const f32* u2; const f32* n1; f32* o1; const f32* n2; f32* o2; i32 xs, os; f32 eps; };
KERNEL WG(256) void m_norm(NormArgs a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    f32* x = a.x + (i64)t * a.xs;
    f32 v[12], s = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        v[i] = x[h];
        if (a.u1) v[i] += a.u1[(i64)t * H + h];
        if (a.u2) v[i] += a.u2[(i64)t * H + h];
        s += v[i] * v[i];
    }
    if (a.u1)
#pragma unroll
        for (int i = 0; i < 12; ++i) x[l + i * 256] = v[i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / (f32)H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) {
        const int h = l + i * 256;
        a.o1[(i64)t * a.os + h] = v[i] * s * a.n1[h];
        if (a.o2) a.o2[(i64)t * a.os + h] = v[i] * s * a.n2[h];
    }
}
// Softmax sums of the n groups s_max looked at, for the probability of a guess.
struct GuessArgs { const f32* logits; f32* red; u32* token; u32* host; i32 n; };
KERNEL WG(256) void m_sum(GuessArgs a) {
    LDS f32 r[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f, z = 0;
    for (int i = 0; i < a.n; ++i) m = a.red[i * 4] > m ? a.red[i * 4] : m;
#pragma unroll
    for (int i = 0; i < 16; ++i) z += __ocml_exp_f32(a.logits[g * 4096 + i * 256 + l] - m);
    z = lane_sum<32>(z);
    if ((l & 31) == 0) r[l >> 5] = z;
    barrier();
    if (l == 0) {
        z = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) z += r[i];
        a.red[g * 4 + 2] = z;
    }
}
// The best token: to the next draft step, and with its probability to the host.
KERNEL WG(1) void m_pick(GuessArgs a) {
    f32 m = -3.4e38f, z = 0; u32 tok = 0;
    for (int i = 0; i < a.n; ++i) { z += a.red[i * 4 + 2]; if (a.red[i * 4] > m) { m = a.red[i * 4]; tok = ((const u32*)a.red)[i * 4 + 1]; } }
    *a.token = tok;
    a.host[1] = as_u32(1.0f / z);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.host, tok);
}

// For `pyroclast probe`: one MXFP4 expert layer per launch.
KERNEL WG(32) void x_mx1(GemvArgs a) { gemv<MX4, 8, 3, 16, 1, true>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
KERNEL WG(32) void x_mx2(GemvArgs a) { gemv<MX4, 32, 4, 4, 1, false>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
KERNEL WG(128) void x_mx2c(GemvArgs a) { columns(a.w, a.x, gid(), a.y); }

// ================================================================ picture reader
// Patches are tokens here; all of them see each other. The reader amplifies rounding errors a lot (with bf16 values between the
// layers single patches end up somewhere else entirely), so everything stays in f32, and what enters the matrix units is split
// into two numbers, the rounded one and what the rounding left over.
DEV u16 to_bf16(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }
struct VNormArgs { const f32* x; const f32* w; f32* y; i32 n; f32 eps; };
KERNEL WG(256) void v_norm(VNormArgs a) {
    LDS f32 sums[8];
    const int l = tid();
    const i64 o = (i64)gid() * a.n;
    f32 s = 0;
    for (int i = l; i < a.n; i += 256) s += a.x[o + i] * a.x[o + i];
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    const f32 r = rsqrt(s / a.n + a.eps);
    for (int i = l; i < a.n; i += 256) a.y[o + i] = a.x[o + i] * r * a.w[i];
}
template <int P, int Q> DEV void plus(Acc<P, Q>& a, const Acc<P, Q>& b) {
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) a.c[j][i] += b.c[j][i];
}
struct VGemmArgs { const u16* w; const f32* x; f32* add; f32* y; i32 T, K, N, gelu; };
KERNEL WG(128) void v_gemm(VGemmArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gid() * 128, r0 = gidy() * 128;
    Acc<4, 4> c, rest;
    auto part = [&](int t, int k, bool left) {
        const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + t) * a.K + k);
        typedef u16 u16x8 __attribute__((ext_vector_type(8)));
        u16x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const u16 h = to_bf16(v[i]); o[i] = left ? to_bf16(v[i] - as_f32((u32)h << 16)) : h; }
        return __builtin_bit_cast(f16x8, o);
    };
    gemm<BF16P, 2, 2, 4, 4, 32>(m, (const u8*)a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t, int k) { return part(t, k, false); }, c);
    gemm<BF16P, 2, 2, 4, 4, 32>(m, (const u8*)a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t, int k) { return part(t, k, true); }, rest);
    plus(c, rest);
    gemm_out<2>(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= a.N) return;
        const i64 i = (i64)(t0 + t) * a.N + r0 + r;
        if (a.gelu) v *= 0.5f * __ocml_erfc_f32(v * -0.70710678118654752f);
        if (a.add) a.add[i] += v; else a.y[i] = v;
    });
}
// Splits into 16 heads of 128. Queries and keys [head][patch][128] are turned by their place (row: first half, column: second
// half); values lie the other way round, [head][128][patch]. What the rounding to f16 left over follows behind each of them.
struct VSplitArgs { const f32* x; const f32* rot; f16* y; i32 n, np, gw, v; };
KERNEL WG(256) void v_split(VSplitArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * 2048;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int p = j * 256 + l, h = p >> 6, i = p & 63;
        const f32 u = x[p * 2], v = x[p * 2 + 1];
        if (a.v) {
            f16* y = a.y + (i64)(h * 128 + i * 2) * a.np + t;
            const i64 left = (i64)a.np * 2048;
            y[0] = (f16)u; y[left] = (f16)(u - (f32)(f16)u);
            y[a.np] = (f16)v; y[a.np + left] = (f16)(v - (f32)(f16)v);
        } else {
            const f32* r = a.rot + (i < 32 ? t / a.gw : t % a.gw) * 128 + i * 2;
            f16* y = a.y + ((i64)h * a.n + t) * 128 + i * 2;
            const i64 left = (i64)a.n * 2048;
            const f32 c = u * r[0] - v * r[1], s = u * r[1] + v * r[0];
            y[0] = (f16)c; y[left] = (f16)(c - (f32)(f16)c);
            y[1] = (f16)s; y[left + 1] = (f16)(s - (f32)(f16)s);
        }
    }
}
// Up to 256 patches look at all `n`: scores s[head][query][np], weights p, sums of weights z, partial results part.
struct VLookArgs { const f16* q; const f16* k; const f16* v; f32* s; f16* p; f32* z; f32* part; f32* o; i32 n, np, q0, cnt, parts; };
// (a + a') * (b + b') without a' * b', which is below what f32 resolves

KERNEL WG(128) void v_dot(VLookArgs a) {
    LDS Tile<128, 128, 32> m;
    const int h = gid() >> 1, t0 = (gid() & 1) * 128, r0 = gidy() * 128;
    Acc<4, 4> c, rest;
    const f16* q = a.q + ((i64)h * a.n + a.q0) * 128;
    const f16* k = a.k + (i64)h * a.n * 128;
    const i64 left = (i64)a.n * 2048;
    auto xr = [&](int t) { return q + (i64)(t0 + t) * 128; };
    auto xl = [&](int t) { return q + left + (i64)(t0 + t) * 128; };
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)k, 0, 128, r0, a.n, a.cnt - t0, xr, c);
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)(k + left), 0, 128, r0, a.n, a.cnt - t0, xr, rest);
    plus(c, rest);
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)k, 0, 128, r0, a.n, a.cnt - t0, xl, rest);
    plus(c, rest);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t0 + t < a.cnt && r0 + r < a.n) a.s[(i64)(h * 256 + t0 + t) * a.np + r0 + r] = v * 0.08838834764831845f; });
}
KERNEL WG(256) void v_soft(VLookArgs a) {
    LDS f32 r[8];
    const int l = tid(), row = gidy() * 256 + gid();
    const f32* s = a.s + (i64)row * a.np;
    f16* p = a.p + (i64)row * a.np;
    f32 m = -3.4e38f;
    for (int i = l; i < a.n; i += 256) m = s[i] > m ? s[i] : m;
    auto mg = [&](u32 o) { const f32 f = as_f32(o); m = f > m ? f : m; };
    mg(xmask<1>(as_u32(m))); mg(xmask<2>(as_u32(m))); mg(xmask<4>(as_u32(m))); mg(xmask<8>(as_u32(m))); mg(swap16(as_u32(m)));
    if ((l & 31) == 0) r[l >> 5] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = r[i] > m ? r[i] : m;
    barrier();
    f32 z = 0;
    for (int i = l; i < a.np; i += 256) {                  // relative to the best one: as exact as f16 can be
        const f32 e = i < a.n ? __ocml_exp_f32(s[i] - m) : 0.0f;
        z += e;
        p[i] = (f16)e;
        p[i + (i64)4096 * a.np] = (f16)(e - (f32)(f16)e);
    }
    z = lane_sum<32>(z);
    if ((l & 31) == 0) r[l >> 5] = z;
    barrier();
    if (l == 0) { z = 0; for (int i = 0; i < 8; ++i) z += r[i]; a.z[row] = 1.0f / z; }
}
KERNEL WG(128) void v_val(VLookArgs a) {
    LDS Tile<128, 128, 32> m;
    const int h = gid() >> 1, t0 = (gid() & 1) * 128, k0 = gidy() * 1024, len = a.np - k0 < 1024 ? a.np - k0 : 1024;
    Acc<4, 4> c, rest;
    const f16* p = a.p + (i64)(h * 256 + t0) * a.np + k0;
    const f16* v = a.v + (i64)h * 128 * a.np + k0;
    auto xr = [&](int t) { return p + (i64)t * a.np; };
    auto xl = [&](int t) { return p + (i64)(4096 + t) * a.np; };
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)v, 0, a.np, 0, 128, a.cnt - t0, xr, c, len);
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)(v + (i64)2048 * a.np), 0, a.np, 0, 128, a.cnt - t0, xr, rest, len);
    plus(c, rest);
    gemm<F16P, 2, 2, 4, 4, 32>(m, (const u8*)v, 0, a.np, 0, 128, a.cnt - t0, xl, rest, len);
    plus(c, rest);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t0 + t < a.cnt) a.part[((i64)(h * 256 + t0 + t) * a.parts + gidy()) * 128 + r] = v; });
}
KERNEL WG(128) void v_sum(VLookArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    f32 v = 0;
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * 256 + t) * a.parts + i) * 128 + l];
    a.o[(i64)(a.q0 + t) * 2048 + h * 128 + l] = v * a.z[h * 256 + t];
}
struct VGateArgs { const f32* a; const f32* b; f32* y; };
KERNEL WG(256) void v_gate(VGateArgs a) { const i64 i = (i64)gid() * 256 + tid(); a.y[i] = silu(a.a[i]) * a.b[i]; }
// 2 x 2 patches side by side: [cell][channel][row][column]
struct VFoldArgs { const f32* x; f32* y; i32 gw; };
KERNEL WG(256) void v_fold(VFoldArgs a) {
    const int m = gid(), w = a.gw / 2, l = tid();
    const i64 at = (i64)(m / w * 2) * a.gw + m % w * 2;
#pragma unroll
    for (int c = l; c < 2048; c += 256)
#pragma unroll
        for (int i = 0; i < 4; ++i) a.y[((i64)m * 2048 + c) * 4 + i] = a.x[(at + (i >> 1) * a.gw + (i & 1)) * 2048 + c];
}
// What was seen takes the place of token embeddings.
struct VPutArgs { const f32* x; f32* st; };
KERNEL WG(256) void v_put(VPutArgs a) {
    const int t = gid();
#pragma unroll
    for (int i = tid(); i < H; i += 256) {
        const f32 v = a.x[(i64)t * H + i];
        f32* st = a.st + (i64)t * 3 * H + i;
        st[0] = st[H] = st[2 * H] = v;
    }
}
