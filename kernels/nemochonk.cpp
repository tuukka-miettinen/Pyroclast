// Pyroclast GPU kernels for NemoChonk on RDNA 2, 3 and 4 (wave32).
//
// Decode kernels (d_*) run one token, FP32 throughout, and are queued whole tokens ahead of the GPU.
// Prefill kernels (p_*) run many tokens with f16 activations on the WMMA matrix units, FP32 sums.
// Attention (a_*) kernels are shared by both; top-k (t_*) and sampling (s_*) are in sample.h, for every model.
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

// One expert slot: [W1 nibbles][W1 scales][W2 nibbles][W2 scales]. W2 lies column by column, see nemochonk/experts.rs.
#define W_NIB (4096u * 768u / 2u)
#define W_SCL (4096u * 768u / 32u)
#define SLOT_BYTES (2u * (W_NIB + W_SCL))

#include "gemv.h"
#ifdef IQ
#include "iqn.h"
#endif
#include "gemm.h"
#if defined(__gfx1100__) && !RDNA4 && !RDNA2
#define NEMO_TOP_CACHE 32
#endif
#include "sample.h"
#undef NEMO_TOP_CACHE
#include "tiles.h"
// A dense matrix times T vectors: Q8_0, or in the build for files with other formats (-DANY) whatever its parts are in.
#ifdef ANY
#include "anyn.h"
#define DENSE(T, LPR, RW, NW, ACT, w, s, x, group, rows, ...) gemvt_any<T, LPR, RW, NW, ACT>(w, s, x, group, rows, __VA_ARGS__)
#else
#define DENSE(T, LPR, RW, NW, ACT, w, s, x, group, rows, ...) gemvt<Q8, T, LPR, RW, NW, ACT>(w, s, x, group, rows, __VA_ARGS__)
#endif
// One of those that files with experts in i-quants (-DIQ) have in few bits too. The others are Q8_0 there.
#ifdef IQ
#define DENSE_FEW(T, LPR, RW, NW, ACT, w, s, x, group, rows, ...) gemvt_iq<T, LPR, RW, NW, ACT>(w, s, x, group, rows, __VA_ARGS__)
#else
#define DENSE_FEW DENSE
#endif

#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6) M(7) M(8)
struct GemvArgs { const u8* w; const u8* s; const f32* x; f32* y; i32 rows; };   // x [T][columns], y [T][rows]
#define GEMV(name, T, LPR, RW, NW, ACT, MUL)                                                                     \
    KERNEL WG(NW * 32) void name##_t##T(GemvArgs a) {                                                            \
        MUL(T, LPR, RW, NW, ACT, a.w, a.s, a.x, gid(), a.rows, [&](int t, int r, f32 v) { a.y[(i64)t * a.rows + r] = v; }); \
    }
#define GEMVS(T)                                                                                                 \
    GEMV(d_gemv_768, T, 8, 4, 3, false, DENSE)                    /* 16 rows per group */                               \
    GEMV(d_gemv_1536, T, 16, 4, 3, false, DENSE_FEW)                  /* 8 rows per group */                                \
    GEMV(d_gemv_3072, T, 32, 4, 3, false, DENSE_FEW)                  /* 4 rows per group, as the rest */                   \
    GEMV(d_gemv_3072_act, T, 32, 4, 3, true, DENSE)                                                                     \
    GEMV(d_gemv_4096, T, 32, 4, 4, false, DENSE)                                                                        \
    GEMV(d_gemv_6144, T, 32, 4, 6, false, DENSE)                                                                        \
    GEMV(d_gemv_12288, T, 32, 4, 12, false, DENSE)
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
#ifdef ANY
    const AnyWord w = any_word(a.table, a.ids[t], b, 262144, H);
    f32* to = a.st + (i64)t * STREAMS * H + b * 32;
#pragma unroll
    for (int i = 0; i < 32; ++i) to[i] = to[H + i] = to[2 * H + i] = w.v[i];
    return;
#endif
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
    // The F16P gate spills with six rows on gfx1100. Preserve the reduction
    // order within each row and let two groups of three reuse the cache.
    if constexpr (T == 6) {
        if (g < 128) {
#pragma unroll 1
            for (int t0 = 0; t0 < T; t0 += 3) {
                gemvt<F16P, 3, 32, 4, 3, false>((const u8*)a.gate, 0, a.x + t0 * H, g, EXPERTS, [&](int t, int r, f32 v) { a.logits[(t0+t) * EXPERTS + r] = v; });
                barrier(); // every wave has consumed the shared partial sums before reuse
            }
            return;
        }
    }
    if (g < 128) gemvt<F16P, T, 32, 4, 3, false>((const u8*)a.gate, 0, a.x, g, EXPERTS, [&](int t, int r, f32 v) { a.logits[t * EXPERTS + r] = v; });
    else DENSE(T, 32, 4, 3, false, a.dw, a.ds, a.x, g - 128, L, [&](int t, int r, f32 v) { a.lat[t * L + r] = v; });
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

// ================================================================ MoE FFN, decode
// First layers of the shared expert and of every resident routed expert, side by side in one launch.
#ifdef ANY
#include "anyx.h"
#endif
struct FfnArgs {
    const u8* sw; const u8* ss; const f32* sx; f32* sy;    // shared expert
    const u8* arena; const Route* route; const f32* ex; f32* ey;
};
// Experts of token t: route[t], input ex + t * columns, output ey[t][expert][rows]. Every wave of a group has its own rows.
template <int T> DEV void ffn1(const FfnArgs& a) {
    const int g = gid();
    if (g < 1024) {
        DENSE_FEW(T, 32, 4, 3, true, a.sw, a.ss, a.sx, g, I, [&](int t, int r, f32 v) { a.sy[t * I + r] = v; });
        return;
    }
    const int unit = (g - 1024) * 3 + (tid() >> 5), e = unit / 64, t = e / KX, k = e % KX;
    if (t >= T) return;
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
#if defined(ANY) || defined(IQ)
    x_rows(x_slot(a.arena, slot), x_kind(a.arena) & 63, a.ex + t * L, unit % 64, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#else
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 16, 1, true>(p, p + W_NIB, a.ex + t * L, unit % 64, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#endif
}
// Four waves take a quarter of the columns each. Compact only the
// nonzero inputs. Smaller tiles leave more workgroups resident for
// wider batches. Keep the four accumulators live and the same column
// order across tiles. Only the work buffers and memory requests shrink.
template<int BLOCK = 1024> DEV void columns(const u8* w, const f32* x, int q, f32* y) {
    constexpr int PART = I / 4;
    constexpr int GATHER = BLOCK < 512 ? 8 : 16, FETCH = BLOCK == PART ? 32 : 16;
    LDS f32 val[4][BLOCK + 32]; LDS u32 col[4][BLOCK + 32]; LDS f32 part[4][32][4];
    const int lane = tid() & 31, wave = tid() >> 5;
    const u8* wq = w + q * (I * 64);
    const u8* sq = w + W_NIB + q * (I / 32 * 128);
    f32 a[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int base = 0; base < PART; base += BLOCK) {
        int n = 0;
#pragma unroll 1
        for (int i = 0; i < BLOCK; i += GATHER * 32) {
            f32 v[GATHER];
#pragma unroll
            for (int j = 0; j < GATHER; ++j) v[j] = x[wave * PART + base + i + j * 32 + lane];
#pragma unroll
            for (int j = 0; j < GATHER; ++j) {
                const u32 m = __builtin_amdgcn_ballot_w32(v[j] != 0.0f);
                const int at = n + __builtin_amdgcn_mbcnt_lo(m, 0);
                if (v[j] != 0.0f) { val[wave][at] = v[j]; col[wave][at] = wave * PART + base + i + j * 32 + lane; }
                n += __builtin_popcount(m);
            }
        }
        val[wave][n + lane] = 0; col[wave][n + lane] = 0;
#pragma unroll 1
        for (int i = 0; i < n; i += FETCH) {
            const u32 cv = col[wave][i + (lane % FETCH)], xv = as_u32(0.5f * val[wave][i + (lane % FETCH)]);
            u32 b[FETCH], s[FETCH];
#pragma unroll
            for (int j = 0; j < FETCH; ++j) {
                const u32 c = __builtin_amdgcn_readlane(cv, j);
                b[j] = *(const u16*)(wq + c * 64 + (u64)(u32)(lane * 2));
                s[j] = *(const u32*)(sq + (c >> 5) * 128 + (u64)(u32)(lane * 4));
            }
#pragma unroll
            for (int j = 0; j < FETCH; ++j) {
                const f32 v = as_f32(__builtin_amdgcn_readlane(xv, j));
                const u32 d = (b[j] & 0x0F0Fu) | ((b[j] & 0xF0F0u) << 12), h = mx_hi(d, d << 4);
                const f16x2 p0 = pair_lo(h), p1 = pair_hi(h);
                a[0] += (f32)p0.x * (v * e8m0((u8)s[j])); a[1] += (f32)p0.y * (v * e8m0((u8)(s[j] >> 8)));
                a[2] += (f32)p1.x * (v * e8m0((u8)(s[j] >> 16))); a[3] += (f32)p1.y * (v * e8m0((u8)(s[j] >> 24)));
            }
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
#ifdef IQ
    if (!x_mx(x_kind(a.arena) >> 6)) {                     // whole rows, 16 per group
        const int g = gid(), e = g / X_SECOND, t = e / KX, k = e % KX;
        if (t >= T) { DENSE_FEW(T, 32, 4, 4, false, a.sw, a.ss, a.sx, g - T * KX * X_SECOND, H, [&](int t, int r, f32 v) { a.sy[t * H + r] = v; }); return; }
        const i32 slot = a.route[t].slots[k];
        if (slot < 0) return;
        x_whole(x_slot(a.arena, slot) + x_size(x_kind(a.arena) & 63), x_kind(a.arena) >> 6, a.ex + e * I, g % X_SECOND, [&](int r, f32 v) { a.ey[e * L + r] = v; });
        return;
    }
#endif
    const int g = gid(), e = g / 6, t = e / KX, k = e % KX;
    if (t >= T) {                                          // the experts come first: their waves take longest
        DENSE_FEW(T, 32, 4, 4, false, a.sw, a.ss, a.sx, g - T * KX * 6, H, [&](int t, int r, f32 v) { a.sy[t * H + r] = v; });
        return;
    }
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
#ifdef ANY
    x_columns(x_slot(a.arena, slot) + x_size(x_kind(a.arena) & 63), x_kind(a.arena) >> 6, a.ex + e * I, g % 6, a.ey + e * L);
#elif defined(IQ)
    columns(x_slot(a.arena, slot) + x_size(x_kind(a.arena) & 63), a.ex + e * I, g % 6, a.ey + e * L);
#else
#if defined(__gfx1100__) && !RDNA4 && !RDNA2
    // Keep the 16-column fetch even for one token. A 32-column fetch
    // spills scalar registers with the Mainframe compiler.
    constexpr int tile = T >= 6 ? 256 : 512;
#else
    constexpr int tile = T >= 6 ? 256 : T >= 2 ? 512 : 1024;
#endif
    columns<tile>(a.arena + (u64)slot * SLOT_BYTES + W_NIB + W_SCL, a.ex + e * I, g % 6, a.ey + e * L);
#endif
}
#define FFN(T)                                                  \
    KERNEL WG(96) void d_ffn1_t##T(FfnArgs a) { ffn1<T>(a); }   \
    KERNEL WG(128) void d_ffn2_t##T(FfnArgs a) { ffn2<T>(a); }
PER_T(FFN)

// Sums the experts in rank order (no atomics: the same result every run). If some were cold, waits here, on the GPU,
// for the CPU's sum; nothing else in the pipeline ever waits for the host.
struct MergeArgs { const Route* route; const f32* part; const volatile u32* flag; const f32* cpu; const f32* norm; f32* out; u32 seq; f32 eps; };
// `stop` (in VRAM, or 0) gets `seq` as soon as the CPU's sum is there, for the groups that read ahead meanwhile.
DEV void merge(const MergeArgs& a, u32* stop) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5, t = gid();
    const Route* route = a.route + t;
    const f32* part = a.part + t * KX * L;
    const bool cold = route->n_cold != 0 && a.flag;       // the draft head has no flag: it goes on without its cold experts
    if (cold) {
        if (l == 0) {
            while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
            if (stop) __atomic_store_n(stop, a.seq, __ATOMIC_RELAXED);
        }
        barrier();
    }
    // Everything is loaded at once, also what an expert outside VRAM left from before, and then added only where it counts:
    // a branch around each load would make each wait for the one before.
    f32 v[3] = {0, 0, 0}, s = 0, w[KX], q[KX][3], nm[3];
    bool on[KX];
    if (cold)
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] = a.cpu[t * L + l + i * 256];
#pragma unroll
    for (int k = 0; k < KX; ++k) { on[k] = route->slots[k] >= 0; w[k] = route->wts[k]; }
#pragma unroll
    for (int k = 0; k < KX; ++k)
#pragma unroll
        for (int i = 0; i < 3; ++i) q[k][i] = part[k * L + l + i * 256];
#pragma unroll
    for (int i = 0; i < 3; ++i) nm[i] = a.norm[l + i * 256];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        f32 x = v[i];
#pragma unroll
        for (int k = 0; k < KX; ++k) { const f32 y = x + w[k] * q[k][i]; x = on[k] ? y : x; }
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
    for (int i = 0; i < 3; ++i) a.out[t * L + l + i * 256] = v[i] * s * nm[i];
}
KERNEL WG(256) void d_merge(MergeArgs a) { merge(a, 0); }

// The same, and while it waits for the CPU, `groups` more groups read the weights of the next block's first projection (w, s: `rows` rows),
// from the first row on. What they get done comes out of the Infinity Cache afterwards instead of VRAM. Nothing uses what they read. They
// end with the matrix, or one round after `stop` says that the CPU's sum is there; if no token waits, at once.
struct MergeAheadArgs { MergeArgs m; const u8* w; const u8* s; u32* stop; i32 rows; u32 batch, groups, pad; };
DEV void read_ahead(const MergeAheadArgs& a, int g) {
    constexpr int ROWS = 16, LINE = 64, W = ROWS * H, S = ROWS * H / 32 * 2;   // a round: bytes of weights, bytes of scales
    static_assert(W == 3 * 256 * LINE && S <= 256 * LINE);
    const int l = tid();
    bool any = false;
    for (u32 t = 0; t < a.batch; ++t) any |= a.m.route[t].n_cold != 0;
    if (!any) return;
#pragma unroll 1
    for (int c = g; c < a.rows / ROWS; c += a.groups) {
        // one word per line is enough. No volatile loads: on RDNA 3 they carry the bit that keeps a line out of the Infinity Cache
        const u8* w = a.w + (i64)c * W + l * LINE;
        u32 x = 0;
#pragma unroll
        for (int i = 0; i < 3; ++i) x ^= *(const u32*)(w + i * 256 * LINE);
        if (l < S / LINE) x ^= *(const u32*)(a.s + (i64)c * S + l * LINE);
        const u32 now = __atomic_load_n(a.stop, __ATOMIC_RELAXED);
        __asm__ volatile("" :: "v"(x));                    // else the compiler drops loads that nobody uses
        if ((i32)(now - a.m.seq) >= 0) return;
    }
}
KERNEL WG(256) void d_merge_ahead(MergeAheadArgs a) {
    if (gid() < a.batch) merge(a.m, a.stop); else read_ahead(a, gid() - a.batch);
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
#define GDP_NAME gdp(const GdpArgs& a)
#define GDP_HEAD gid()
#define GDP_FROM a.st[a.ring]
#define GDP_TO(t) a.st[(a.ring + 1 + t) % RING]
#include "gdp.h"
#define GDP_NAME gdp_span(const GdpArgs& a, int head, int start, int count, const u8* prior)
#define GDP_HEAD head
#define GDP_FROM prior
#define GDP_TO(t) a.st[(a.ring + 1 + t) % RING]
#define GDP_START start
#define GDP_END (start + count)
#include "gdp.h"
KERNEL WG(256) void d_gdp(GdpArgs a) { gdp(a); }
// A pass for several chats: the rows first[c] to first[c + 1] - 1 belong to chat c. `from`: a chat's state before its first row; `to`:
// where the state after each row goes. 24 groups per chat. The maths is the same, and so are the bits.
#define MOST_ROWS 8                                        // VT in graph.rs
struct Chats { i32 first[MOST_ROWS + 1], chats; u8* from[MOST_ROWS]; u8* to[MOST_ROWS]; };
struct GdpChatsArgs { GdpArgs g; Chats c; };
#define GDP_NAME gdp_of(const GdpArgs& a, const Chats& all, int who)
#define GDP_HEAD (gid() % HEADS)
#define GDP_FROM all.from[who]
#define GDP_TO(t) all.to[all.first[who] + t]
#include "gdp.h"
DEV void gdp_chats(const GdpArgs& g, const Chats& c) {
    const int who = gid() / HEADS, r0 = c.first[who];
    GdpArgs a = g;
    a.x += (i64)r0 * GDIM; a.out += (i64)r0 * HEADS * DV; a.T = c.first[who + 1] - r0;
    gdp_of(a, c, who);
}
KERNEL WG(256) void c_gdp(GdpChatsArgs a) { gdp_chats(a.g, a.c); }

// 128 tokens x 128 rows per group; shape picked by measurement
#ifdef ANY
KERNEL WG(128) void p_gemm(GemmArgs a) { dense_any<false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act(GemmArgs a) { dense_any<true, 2, 2, 4, 4, 32>(a); }
#elif defined(IQ)
KERNEL WG(256) void p_gemm(GemmArgs a) { dense_iq<false>(a); }
KERNEL WG(256) void p_gemm_act(GemmArgs a) { dense_iq<true>(a); }
// 128 tokens x 128 rows per group. On gfx1100 use eight waves,
// each computing 32 tokens x 64 rows. Fetch the next 64 columns into
// registers while the matrix units read this strip from shared memory.
// XOR the row with the strip index on both write and read to spread
// accesses over the banks. The products and their order match dense_gemm.
#elif defined(__gfx1100__) && !RDNA4 && !RDNA2
template <bool ACT> DEV void prefill_q8(const GemmArgs& a) {
    constexpr int TW = 4, P = 2, Q = 4, NT = 256, KS = 64;
    LDS Tile<128, 128, KS> m;
    const int first = (a.rows ? gidy() : gid()) * 128, row0 = (a.rows ? gid() : gidy()) * 128;
    const int cnt = a.T - first, K = a.K;
    const int l = tid(), wave = l >> 5, n = l & 15;
    const int t0 = (wave % TW) * P * 16, n0 = (wave / TW) * Q * 16;
    Acc<P, Q> acc;
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) acc.c[j][i] = (f32x8){0,0,0,0,0,0,0,0};
    // Each thread reads four vectors of eight inputs and two of sixteen weights.
    f16x8 xv[4];
    u32x4 ws[2];
    f16 scs[2];
    auto fetch = [&](int k) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = l + i * NT, t = q / 8, off = (q % 8) * 8;
            xv[i] = t < cnt ? *(const f16x8*)(a.x + (i64)(first + t) * K + k + off) : (f16x8){0,0,0,0,0,0,0,0};
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = l + i * NT, row = row0 + q / 4, off = (q % 4) * 16;
            const int at = row * K + k + off;
            ws[i] = row < a.N ? *(const u32x4*)(a.w + at) : (u32x4){0,0,0,0};
            scs[i] = row < a.N ? ((const f16*)a.s)[at >> 5] : (f16)0;
        }
    };
    fetch(0);
#pragma unroll 1
    for (int k = 0; k < K; k += KS) {
#pragma unroll
        for (int z = 0; z < 4; ++z) {
            const int q = l + z * NT;
            m.x[q % 8][q / 8 ^ (q % 8)] = xv[z];
        }
#pragma unroll
        for (int z = 0; z < 2; ++z) {
            const int idx = l + z * NT, strip = (idx % 4) * 2, row = idx / 4 ^ strip;
            const u32x4 v = ws[z];
            const f16 sc = scs[z];
            f16x8 lo, hi;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 b = v[i] ^ 0x80808080u;
                const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                f16x8& d = i < 2 ? lo : hi;
                const int o = (i & 1) * 4;
                d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
            }
            m.w[strip][row] = lo;
            m.w[strip + 1][row] = hi;
        }
        barrier();
        if (k + KS < K) fetch(k + KS);
        __asm__ volatile("" ::: "memory"); // keep these loads ahead of the matrix work
        if (t0 < cnt)
#pragma unroll
        for (int z = 0; z < KS / 16; ++z) {
            Operand fa[P], fb[Q];
#pragma unroll
            for (int j = 0; j < P; ++j) {
                const int t = t0 + j * 16 + n;
                fa[j].lo = m.x[z * 2][t ^ (z * 2)];
                fa[j].hi = m.x[z * 2 + 1][t ^ (z * 2 + 1)];
            }
#pragma unroll
            for (int i = 0; i < Q; ++i) {
                const int row = (n0 + i * 16 + n) ^ (z * 2);
                fb[i].lo = m.w[z * 2][row];
                fb[i].hi = m.w[z * 2 + 1][row];
            }
#pragma unroll
            for (int j = 0; j < P; ++j)
#pragma unroll
                for (int i = 0; i < Q; ++i) acc.c[j][i] = mmul(fa[j], fb[i], acc.c[j][i]);
        }
        barrier();
    }
    gemm_out<TW>(acc, [&](int t, int r, f32 v) {
        if (t < cnt && row0 + r < a.N) a.y[(i64)(first + t) * a.N + row0 + r] = (f16)(ACT ? act(v) : v);
    });
}
KERNEL WG(256) void p_gemm(GemmArgs a) { prefill_q8<false>(a); }
KERNEL WG(256) void p_gemm_act(GemmArgs a) { prefill_q8<true>(a); }
// Keep the portable pair for tiles-test.
KERNEL WG(128) void p_gemm_ref(GemmArgs a) { dense_gemm<Q8, false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act_ref(GemmArgs a) { dense_gemm<Q8, true, 2, 2, 4, 4, 32>(a); }
#else
KERNEL WG(128) void p_gemm(GemmArgs a) { dense_gemm<Q8, false, 2, 2, 4, 4, 32>(a); }
KERNEL WG(128) void p_gemm_act(GemmArgs a) { dense_gemm<Q8, true, 2, 2, 4, 4, 32>(a); }
#endif

struct GateArgs { const f16* gate; const f16* x; f32* y; i32 T; };
// Eight waves with 4 x 2 blocks each: two sums of 4 x 4 would not fit into a wave's registers, and what the compiler then keeps in memory
// made this take four times as long.
KERNEL WG(256) void p_gate(GateArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gidy() * 128, r0 = gid() * 128;
    auto xr = [&](int t) { return a.x + (i64)(t0 + t) * H; };
    Acc<4, 2> hi, lo;
    gemm<F16P, 2, 4, 4, 2, 32>(m, (const u8*)a.gate, 0, H, r0, EXPERTS, a.T - t0, xr, hi);
    gemm<F16P, 2, 4, 4, 2, 32>(m, (const u8*)(a.gate + EXPERTS * H), 0, H, r0, EXPERTS, a.T - t0, xr, lo);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i) hi.c[j][i] += lo.c[j][i] * (1.0f / 4096.0f);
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
struct ExpertArgs {
    const Group* groups; const u32* tasks; const f16* lat; f16* inter; f32* part;
#if defined(ANY) || defined(IQ)
    i32 kind;                                              // see anyx.h, iqn.h
#endif
};
KERNEL WG(128) void p_expert1(ExpertArgs a) {
    LDS Tile<64, 256, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#if defined(ANY) || defined(IQ)
    x_expert1<1>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#else
    gemm<MX4, 1, 4, 4, 4, 32>(m, g.expert, g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#endif
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
KERNEL WG(128) void p_expert2(ExpertArgs a) {
#if defined(__gfx1100__) && !RDNA4 && !defined(ANY) && !defined(IQ)
    // A narrower column tile halves LDS use and the number of weights unpacked per lane.
    constexpr int KS = 32;
#else
    constexpr int KS = 64;
#endif
    LDS Tile<64, 256, KS> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#if defined(ANY) || defined(IQ)
    x_expert2<1>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#else
    const u8* w = g.expert + W_NIB + W_SCL;
    gemm<MX4C, 1, 4, 4, 4, KS>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#endif
    gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}

// On gfx1100 the same group of eight waves handles both sparse and
// full routes. A typical short tool reply assigns only a few tokens to
// each expert. Use one, two or four token tiles without changing the
// order of any dot product. The dispatch is uniform across the group.
#if defined(__gfx1100__) && !RDNA4 && !RDNA2 && !defined(ANY) && !defined(IQ)
union ExpertTiles {
    Tile<16, 256, 64> small;
    Tile<32, 256, 64> medium;
    Tile<64, 256, 64> full;
};
template <bool FIRST, int P>
DEV void expert_tile(Tile<P * 16, 256, 64>& m, const ExpertArgs& a, const Group& g) {
    const int r0 = gid() * 256;
    Acc<P, 2> c;
    if constexpr (FIRST) {
        const u8* w = g.expert;
        gemm<MX4, 1, 8, P, 2, 64, true>(m, w, w + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
        gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
    } else {
        const u8* w = g.expert + W_NIB + W_SCL;
        gemm<MX4C, 1, 8, P, 2, 64, true>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
        gemm_out<1>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
    }
}
template <bool FIRST> DEV void expert_wide(const ExpertArgs& a) {
    LDS ExpertTiles m;
    const Group g = a.groups[gidy()];
    if (g.cnt <= 16) expert_tile<FIRST, 1>(m.small, a, g);
    else if (g.cnt <= 32) expert_tile<FIRST, 2>(m.medium, a, g);
    else expert_tile<FIRST, 4>(m.full, a, g);
}
KERNEL WG(256) void p_expert1_wide(ExpertArgs a) { expert_wide<true>(a); }
KERNEL WG(256) void p_expert2_wide(ExpertArgs a) { expert_wide<false>(a); }
#else
// The other chips use the wide kernels for long prompts only.
constexpr int WIDE_TW = 2, WIDE_NW = 4, WIDE_Q = 4, WIDE_KS = 64;
KERNEL WG(256) void p_expert1_wide(ExpertArgs a) {
    LDS Tile<WIDE_TW * 64, 256, 32> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#if defined(ANY) || defined(IQ)
    x_expert1<2>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#else
    gemm<MX4, 2, 4, 4, 4, 32>(m, g.expert, g.expert + W_NIB, L, r0, I, g.cnt, [&](int t) { return a.lat + (i64)(a.tasks[g.off + t] / KX) * L; }, c);
#endif
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * I + r0 + r] = (f16)act(v); });
}
KERNEL WG(256) void p_expert2_wide(ExpertArgs a) {
    LDS Tile<WIDE_TW * 64, 256, WIDE_KS> m;
    const Group g = a.groups[gidy()];
    const int r0 = gid() * 256;
    Acc<4, 4> c;
#if defined(ANY) || defined(IQ)
    x_expert2<2>(m, g.expert, a.kind, r0, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#else
    const u8* w = g.expert + W_NIB + W_SCL;
    gemm<MX4C, 2, 4, 4, 4, 64>(m, w, w + W_NIB, I, r0, L, g.cnt, [&](int t) { return a.inter + (i64)(g.off + t) * I; }, c);
#endif
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * L + r0 + r] = v; });
}
#endif

// on_gpu[task] = 1 where `part` holds a GPU result; the CPU's experts are already summed per token in `cpu`.
struct PMergeArgs { const f32* wts; const u8* on_gpu; const f32* part; const f32* cpu; const f32* norm; f16* out; f32 eps; };
KERNEL WG(256) void p_merge(PMergeArgs a) {
    LDS f32 sums[8];
    const int l = tid(), wave = l >> 5;
    const i64 t = gid();
    f32 v[3] = {0, 0, 0}, s = 0;
    // Only a token that the CPU did something for has a row to fetch over PCIe; that of any other would be zeros.
    bool all = true;
#pragma unroll
    for (int k = 0; k < KX; ++k) all &= a.on_gpu[t * KX + k] != 0;
    if (a.cpu && !all) {
#pragma unroll
        for (int i = 0; i < 3; ++i) v[i] = a.cpu[t * L + l + i * 256];
    }
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int r = l + i * 256;
        f32 x = v[i];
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
    const f32* conv_in; f32* conv_out; const f32* ssm_in; f32* ssm_out; f16* o; i32 T; f32 eps; f16* prep;
};
// Causal 4-tap convolution + SiLU, all tokens in parallel, CONV_T in a group: a token needs the three before it, which are then
// fetched once and not four times. The last token's group writes the new conv state.
#define CONV_T 8
KERNEL WG(256) void p_conv(PGdpArgs a) {
    const int ch = gid() * 256 + tid(), t0 = gidy() * CONV_T;
    f32 w[4], x[CONV_T + 3];                               // x[i]: token t0 - 3 + i
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = a.conv[ch * 4 + i];
#pragma unroll
    for (int i = 0; i < 3; ++i) x[i] = t0 > 0 ? (f32)a.x[(i64)(t0 - 3 + i) * GDIM + ch] : a.conv_in[ch * 3 + i];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) x[3 + i] = (f32)a.x[(i64)(t0 + i < a.T ? t0 + i : a.T - 1) * GDIM + ch];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) {
        const int t = t0 + i;
        const f32 x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        if (t < a.T) a.c[(i64)t * GCONV + ch] = (f16)silu(x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3]);
        if (t == a.T - 1) { f32* d = a.conv_out + ch * 3; d[0] = x1; d[1] = x2; d[2] = x3; }
    }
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
// ---------------------------------------------------------------- the same on the matrix units, 16 tokens (48 updates) at a time
// Update m = 3 * token + u. With g the sum of the log decays from the block's start, S the state before the block (value x key), k and
// q normalized:  A[m][i] = beta_m e^(g_m - g_i) k_m.k_i  (i < m),   P[t][i] = e^(g_t - g_i) q_t.k_i  (i <= 3t + 2),
//   T = (1 + A)^-1 diag(beta),  Y = v - e^g (S k),  updates D = T Y,  outputs = e^g (S q) + (P T) Y,  S' = e^g15 S + (e^(g15 - g) D)^T k
// which is the update by update recurrence written out; as in qwen4.cpp (p_gdn_blocks, p_gdn_scan), where the choices are explained.
// T and P T of all blocks come from p_gdp_blocks: per head in f16 the tiles [T (0,0) (1,0) (1,1) (2,0) (2,1) (2,2), P T 0 1 2][hi, lo]
// [row][column], then in f32 e^g / |k| of the 48 updates, e^g / |q| of the 16 tokens, e^g15. Powers of two keep both halves of
// a number inside f16: state and Y times GS (room up to 1023; the largest seen is 23), T / |k| times GT, P T times GP.
#define GS 64.0f
#define GT 32.0f
#define GP 256.0f
#define GB_HEAD 4768                                       // f16 per head and block; the engine knows this number too
#define GB (HEADS * GB_HEAD)
#define GB_S 4608
KERNEL WG(64) void p_gdp_blocks(PGdpArgs a) {
    LDS f32 A[48][48], P[16][48], nks[48], nqs[16], ga[16], be[48], g[16];
    const int h = gid(), ch = gidy(), l = tid(), n = l & 31, w = l >> 5, r = n & 15, t0 = ch * 16;
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };         // past the end: beta = 0, decay 1, any finite numbers
    f16* out = (f16*)a.prep + (i64)ch * GB + h * GB_HEAD;
    const f16* kr[3];
#pragma unroll
    for (int p = 0; p < 3; ++p) { const int m = p * 16 + r; kr[p] = a.c + (i64)token(t0 + m / 3) * GCONV + GK + (m % 3 * HEADS + h) * DK + fa_col(n, 0); }
    const f16* qr = a.c + (i64)token(t0 + r) * GCONV + GQ + h * DK + fa_col(n, 0);
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    // wave 0: k k tiles (0,0) (1,0) (1,1), q k tiles 0 and 1; wave 1: k k tiles (2,0) (2,1) (2,2), q k tile 2
    f32x8 x0 = zero, x1 = zero, x2 = zero, y0 = zero, y1 = zero;
    f32 n0 = 0, n1 = 0, nq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const Operand k0 = *(const Operand*)(kr[0] + j * 16), k1 = *(const Operand*)(kr[1] + j * 16), qo = *(const Operand*)(qr + j * 16);
        if (w == 0) {
            x0 = mmul(k0, k0, x0); x1 = mmul(k1, k0, x1); x2 = mmul(k1, k1, x2);
            y0 = mmul(qo, k0, y0); y1 = mmul(qo, k1, y1);
#pragma unroll
            for (int e = 0; e < FA_OP; ++e) { n0 += (f32)k0[e] * (f32)k0[e]; n1 += (f32)k1[e] * (f32)k1[e]; }
        } else {
            const Operand k2 = *(const Operand*)(kr[2] + j * 16);
            x0 = mmul(k2, k0, x0); x1 = mmul(k2, k1, x1); x2 = mmul(k2, k2, x2);
            y0 = mmul(qo, k2, y0);
#pragma unroll
            for (int e = 0; e < FA_OP; ++e) { n0 += (f32)k2[e] * (f32)k2[e]; nq += (f32)qo[e] * (f32)qo[e]; }
        }
    }
#if RDNA4
    n0 += as_f32(swap16(as_u32(n0))); n1 += as_f32(swap16(as_u32(n1))); nq += as_f32(swap16(as_u32(nq)));
#endif
    if (n < 16) {
        nks[(w == 0 ? 0 : 32) + r] = rsqrt(n0 + 1e-6f);
        if (w == 0) nks[16 + r] = rsqrt(n1 + 1e-6f);
        else {
            nqs[r] = rsqrt(nq + 1e-6f) * 0.08838834764831845f;         // 1/sqrt(128)
            const f16* x = a.x + (i64)token(t0 + r) * GDIM;
            ga[r] = t0 + r < a.T ? a.a_neg[h] * softplus((f32)x[GALPHA + h] + a.dt_bias[h]) : 0.0f;
        }
    }
    if (l < 48) be[l] = t0 + l / 3 < a.T ? sigmoid((f32)(a.x + (i64)token(t0 + l / 3) * GDIM)[GBETA + l % 3 * HEADS + h]) : 0.0f;
    barrier();
    if (l < 16) {
        f32 sum = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) if (i <= l) sum += ga[i];
        g[l] = sum;
    }
    barrier();
    // tile (p, q) of A and tile q of P from the products: component i is row fa_row(n, i), the lane is column r
    auto put_a = [&](int p, int q, f32x8 x) {
        const int i = q * 16 + r;
        const f32 ni = nks[i];
        const f32 gc = g[i / 3];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = p * 16 + fa_row(n, e);
            const f32 gm = g[m / 3];
            A[m][i] = i < m ? be[m] * __ocml_exp_f32(gm - gc) * ni * nks[m] * x[e] : 0.0f;
        }
    };
    auto put_p = [&](int q, f32x8 x) {
        const int i = q * 16 + r;
        const f32 ni = nks[i];
        const f32 gc = g[i / 3];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t = fa_row(n, e);
            const f32 gt = g[t];
            P[t][i] = i <= 3 * t + 2 ? __ocml_exp_f32(gt - gc) * ni * nqs[t] * x[e] : 0.0f;
        }
    };
    if (w == 0) { put_a(0, 0, x0); put_a(1, 0, x1); put_a(1, 1, x2); put_p(0, y0); put_p(1, y1); }
    else { put_a(2, 0, x0); put_a(2, 1, x1); put_a(2, 2, x2); put_p(2, y0); }
    barrier();
    f32* s = (f32*)(out + GB_S);
    if (l < 48) {                                          // thread l: column l of T and of P T
        const int q = l >> 4, c = l & 15;
        f32 x[48];
#pragma unroll
        for (int m = 0; m < 48; ++m) {
            f32 v = m == l ? be[l] : 0.0f;
#pragma unroll
            for (int i = 0; i < m; ++i) v -= A[m][i] * x[i];           // x[i] is 0 above the diagonal
            x[m] = v;
            const f32 y = v * __ocml_exp_f32(g[15] - g[m / 3]) * (nks[m] * GT);
            const int p = m >> 4;
            if (q <= p) {
                f16* o = out + (p * (p + 1) / 2 + q) * 512 + (m & 15) * 16 + c;
                const f16 hi = (f16)y;
                o[0] = hi; o[256] = (f16)(y - (f32)hi);
            }
        }
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            f32 y = 0;
#pragma unroll
            for (int i = 0; i < 3 * t + 3; ++i) y += P[t][i] * x[i];
            y *= GP;
            f16* o = out + (6 + q) * 512 + t * 16 + c;
            const f16 hi = (f16)y;
            o[0] = hi; o[256] = (f16)(y - (f32)hi);
        }
        s[l] = __ocml_exp_f32(g[l / 3]) * nks[l];
    } else {
        s[l] = __ocml_exp_f32(g[l - 48]) * nqs[l - 48] * GP;
        if (l == 48) s[64] = __ocml_exp_f32(g[15]);
    }
}
// One group: 16 rows (values) of a head's state; each of its 4 waves holds 32 of the 128 columns (keys). The waves add up their shares of
// S k and S q through LDS, three of them work out D and the outputs, then every wave updates its columns. Rows of a.o up to the
// next multiple of 16 tokens are written.
KERNEL WG(128) void p_gdp_scan(PGdpArgs a) {
    LDS f32 ex[4][4][32][8];                               // [wave][S k of updates 0-15, 16-31, 32-47, S q][lane][component]
    LDS f16 kt[4][2][3][256];                              // [wave][16 of its columns][16 updates][key column][update]
    LDS f16 vs[3][256];                                    // [16 updates][update][row]
    LDS f16 ds[3][2][256];                                 // [16 updates][hi, lo][row][update]
    const int h = gid(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, row = gidy() * 16 + r, blocks = (a.T + 15) / 16;
    const bool first = RDNA4 || n < 16;                    // RDNA 3: both halves of a wave hold the same operands, the first one writes
    const i64 base = ((i64)h * DV + row) * DK + w * 32;
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 s[2];                                            // the state times GS
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) s[j][i] = a.ssm_in[base + j * 16 + fa_row(n, i)] * GS;
    Operand k[3][2], q[2], v[3];
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
    auto fetch = [&](int ch) {
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            const int m = p * 16 + r, u = m % 3 * HEADS + h;
            const f16* c = a.c + (i64)token(ch * 16 + m / 3) * GCONV + fa_col(n, 0);
#pragma unroll
            for (int j = 0; j < 2; ++j) k[p][j] = *(const Operand*)(c + GK + u * DK + w * 32 + j * 16);
            if (w == p) v[p] = *(const Operand*)(c + GV + u * DV + gidy() * 16);
        }
        const f16* c = a.c + (i64)token(ch * 16 + r) * GCONV + GQ + h * DK + w * 32 + fa_col(n, 0);
#pragma unroll
        for (int j = 0; j < 2; ++j) q[j] = *(const Operand*)(c + j * 16);
    };
    fetch(0);
#pragma unroll 1
    for (int ch = 0; ch < blocks; ++ch) {
        const f16* b = (const f16*)a.prep + (i64)ch * GB + h * GB_HEAD;
        const f32* sc = (const f32*)(b + GB_S);
        const f16* mp = b + r * 16 + fa_col(n, 0);
        auto tile = [&](int i, int lo) { return *(const Operand*)(mp + i * 512 + lo * 256); };
        const f32 decay = sc[64];
        // S k and S q over this wave's columns; keys and values for later
        f32x8 x[3] = {zero, zero, zero}, y = zero;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            Operand hi, lo;
            halves(s[j], hi, lo);
#pragma unroll
            for (int p = 0; p < 3; ++p) x[p] += mmul(k[p][j], hi, mmul(k[p][j], lo, zero));
            y += mmul(q[j], hi, mmul(q[j], lo, zero));
#pragma unroll
            for (int p = 0; p < 3; ++p)
#pragma unroll
                for (int e = 0; e < 8; ++e) kt[w][j][p][fa_row(n, e) * 16 + r] = fa_own(k[p][j], e);
        }
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            *(f32x8*)ex[w][p][n] = x[p];
            if (w == p && first) *(Operand*)(vs[p] + r * 16 + fa_col(n, 0)) = v[p];
        }
        *(f32x8*)ex[w][3][n] = y;
        barrier();
        auto shares = [&](int p) { return ((*(const f32x8*)ex[0][p][n] + *(const f32x8*)ex[1][p][n]) + *(const f32x8*)ex[2][p][n]) + *(const f32x8*)ex[3][p][n]; };
        if (w < 3) {
            Operand yh[3], yl[3];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                if (w == 0 && p == 2) break;
                f32x8 t = shares(p);
#pragma unroll
                for (int i = 0; i < 8; ++i) { const int m = fa_row(n, i); t[i] = (f32)vs[p][m * 16 + r] * GS - t[i] * sc[p * 16 + m]; }
                halves(t, yh[p], yl[p]);
            }
            // tile `at` times Y's tile p, small parts first
            auto add = [&](int at, int p, f32x8 d) { return mmul(tile(at, 0), yh[p], mmul(tile(at, 0), yl[p], mmul(tile(at, 1), yh[p], d))); };
            auto keep = [&](int p, f32x8 d) {
                Operand hi, lo;
                d *= 1.0f / GT;
                halves(d, hi, lo);
                if (first) { *(Operand*)(ds[p][0] + r * 16 + fa_col(n, 0)) = hi; *(Operand*)(ds[p][1] + r * 16 + fa_col(n, 0)) = lo; }
            };
            if (w == 0) { keep(0, add(0, 0, zero)); keep(1, add(2, 1, add(1, 0, zero))); }
            else if (w == 1) keep(2, add(5, 2, add(4, 1, add(3, 0, zero))));
            else {
                f32x8 o = shares(3);
#pragma unroll
                for (int i = 0; i < 8; ++i) o[i] *= sc[48 + fa_row(n, i)];
                o = add(8, 2, add(7, 1, add(6, 0, o)));
#pragma unroll
                for (int i = 0; i < 8; ++i) a.o[(i64)(ch * 16 + fa_row(n, i)) * (HEADS * DV) + h * DV + row] = (f16)(o[i] * (1.0f / (GS * GP)));
            }
        }
        fetch(ch + 1 < blocks ? ch + 1 : ch);              // their wait overlaps the rest of this block
        barrier();
        Operand dh[3], dl[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) { dh[p] = *(const Operand*)(ds[p][0] + r * 16 + fa_col(n, 0)); dl[p] = *(const Operand*)(ds[p][1] + r * 16 + fa_col(n, 0)); }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            f32x8 u = zero;
#pragma unroll
            for (int p = 0; p < 3; ++p) { const Operand c = *(const Operand*)(kt[w][j][p] + r * 16 + fa_col(n, 0)); u = mmul(c, dh[p], mmul(c, dl[p], u)); }
#pragma unroll
            for (int i = 0; i < 8; ++i) s[j][i] = __builtin_fmaf(s[j][i], decay, u[i]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.ssm_out[base + j * 16 + fa_row(n, i)] = s[j][i] * (1.0f / GS);
}
// The recurrence in f64, rounded once: only for measuring how far the fast kernels are from it (PYROCLAST_PROMPT=exact); slow.
// One wave: one row of a head's state. The state is handed on as f32.
KERNEL WG(32) void p_gdp_exact(PGdpArgs a) {
    const int h = gid(), row = gidy(), l = tid();
    const i64 base = ((i64)h * DV + row) * DK + l * 4;
    auto sum = [&](const double* v) {
        LDS double all[32];
        all[l] = v[0] + v[1] + v[2] + v[3];
        barrier();
        double s = 0;
        for (int i = 0; i < 32; ++i) s += all[i];
        barrier();
        return s;
    };
    auto unit = [&](const f16* p, double by, double* v) {
        double q[4];
        for (int i = 0; i < 4; ++i) { v[i] = (double)(f32)p[l * 4 + i]; q[i] = v[i] * v[i]; }
        const double n = by / __builtin_sqrt(sum(q) + 1e-6);
        for (int i = 0; i < 4; ++i) v[i] *= n;
    };
    double s[4], v[4], m[4];
    for (int i = 0; i < 4; ++i) s[i] = a.ssm_in[base + i];
    for (int t = 0; t < a.T; ++t) {
        const f16* x = a.x + (i64)t * GDIM;
        const f16* c = a.c + (i64)t * GCONV;
        const double z = (double)(f32)x[GALPHA + h] + (double)a.dt_bias[h];
        // ln(1 + e^z) through its slope at the f32 value: exact enough without a log in f64
        const f32 y0 = softplus((f32)z);
        const double ey = __ocml_exp_f64((double)y0), sp = (double)y0 + (1.0 + __ocml_exp_f64(z) - ey) / ey;
        const double decay = __ocml_exp_f64((double)a.a_neg[h] * sp);
        for (int i = 0; i < 4; ++i) s[i] *= decay;
        for (int u = 0; u < HH; ++u) {
            unit(c + GK + (u * HEADS + h) * DK, 1.0, v);
            const double beta = 1.0 / (1.0 + __ocml_exp_f64(-(double)(f32)x[GBETA + u * HEADS + h]));
            for (int i = 0; i < 4; ++i) m[i] = s[i] * v[i];
            const double d = ((double)(f32)c[GV + (u * HEADS + h) * DV + row] - sum(m)) * beta;
            for (int i = 0; i < 4; ++i) s[i] += v[i] * d;
        }
        unit(c + GQ + h * DK, 0.08838834764831844055, v);
        for (int i = 0; i < 4; ++i) m[i] = s[i] * v[i];
        const double o = sum(m);
        if (l == 0) a.o[((i64)t * HEADS + h) * DV + row] = (f16)o;
    }
    for (int i = 0; i < 4; ++i) a.ssm_out[base + i] = (f32)s[i];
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
DEV f16* kv_block(u8* end, int layer, u32 pos) {
    // Aligned end pointers keep the contiguous and draft paths direct.
    // A tagged descriptor maps logical blocks to physical page starts.
    const u32 page = pos / KV_POS;
    u8* base = (u64)end & 1 ? ((u8* const*)(end - 1))[page] : end - (page + 1ull) * KV_BLOCK;
    return (f16*)(base + (u64)layer * KV_LAYER);
}
DEV f16* kv_k(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + (pos % KV_POS) * AD; }
DEV f16* kv_v(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * AD + (pos % KV_POS) * AD; }
DEV f16* kv_i(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * 2 * AD + (pos % KV_POS) * ID; }

struct AttnArgs {
    const void* x;                                         // fused projection, or the block input for a_idxq
    u8* kv; f32* q; f32* iw; const f32* nw; const f32* nb; void* y;
    f32* score; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;             // pos = position of the first token of this batch
};
DEV f16* idx_at(const AttnArgs& a, u32 pos) { return kv_i(a.kv, a.layer, pos); }
DEV int keys_of(const AttnArgs& a, int t) { const int n = a.pos + t + 1; return n < TOPN ? n : TOPN; }
// The same for the rows of several chats. A row that sees no more than TOPN positions has no list.
struct AttnChatsArgs { AttnArgs a; u8* kv[MOST_ROWS]; i32 pos[MOST_ROWS]; };
DEV AttnArgs of_row(const AttnChatsArgs& c, int t) {
    AttnArgs a = c.a;
    a.kv = c.kv[t]; a.pos = c.pos[t] - t;
    if (c.pos[t] < TOPN) a.list = nullptr;
    return a;
}

// Splits the fused projection: scaled queries out, K / V / layer-normed indexer key into the cache.
template <bool tiles, class F> DEV void prepare_queries(f32* q, const F* x, int t, int l) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const i64 off = (i64)t * AH * AD + l + i * 256;
        // The matrix path needs the original projection. Keep its exact bits
        // and scale each result once instead of scaling and undoing it.
        if constexpr (tiles) ((f16*)q)[off] = x[AQ + l + i * 256];
        else q[off] = (f32)x[AQ + l + i * 256] * (1.0f / 16.0f);
    }
}
template <class F, bool tiles = false> DEV void attn_prep(const AttnArgs& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
    prepare_queries<tiles>(a.q, x, t, l);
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
KERNEL WG(256) void c_attn_prep(AttnChatsArgs a) { attn_prep<f32>(of_row(a, gid())); }

// The experts are chosen before the block's mixer runs, and their first layers need nothing from it. So they go into those of
// its launches that would leave most of the GPU idle: GDP (24 groups) and the attention's preparation (one per token).
// Groups from `first` on, every wave with 64 rows of its own.
template <int T> DEV void beside(const FfnArgs& a, int first) {
    const int unit = (gid() - first) * 8 + (tid() >> 5), e = unit / 64, t = e / KX, k = e % KX;
    if (t >= T) return;
    const i32 slot = a.route[t].slots[k];
    if (slot < 0) return;
#if defined(ANY) || defined(IQ)
    x_rows(x_slot(a.arena, slot), x_kind(a.arena) & 63, a.ex + t * L, unit % 64, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#else
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 16, 1, true>(p, p + W_NIB, a.ex + t * L, unit % 64, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#endif
}
struct GdpBesideArgs { GdpArgs g; FfnArgs f; };
struct PrepBesideArgs { AttnArgs a; FfnArgs f; };
struct GdpBesideChatsArgs { GdpArgs g; FfnArgs f; Chats c; };
struct PrepBesideChatsArgs { AttnChatsArgs a; FfnArgs f; };
#define BESIDE(T)                                                                                                       \
    KERNEL WG(256) void d_gdp_beside_t##T(GdpBesideArgs a) { if (gid() < HEADS) gdp(a.g); else beside<T>(a.f, HEADS); }  \
    KERNEL WG(256) void d_prep_beside_t##T(PrepBesideArgs a) { if (gid() < T) attn_prep<f32>(a.a); else beside<T>(a.f, T); }
PER_T(BESIDE)
#define BESIDE_CHATS(T)                                                                                                 \
    KERNEL WG(256) void c_gdp_beside_t##T(GdpBesideChatsArgs a) { const int n = a.c.chats * HEADS; if (gid() < n) gdp_chats(a.g, a.c); else beside<T>(a.f, n); }  \
    KERNEL WG(256) void c_prep_beside_t##T(PrepBesideChatsArgs a) { if (gid() < T) attn_prep<f32>(of_row(a.a, gid())); else beside<T>(a.f, T); }
PER_T(BESIDE_CHATS)
KERNEL WG(256) void p_attn_prep(AttnArgs a) { attn_prep<f16>(a); }
KERNEL WG(256) void p_prep_tiles(AttnArgs a) { attn_prep<f16, true>(a); }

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
template <class F, class A> DEV void idx_score(const A& a) {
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
    const f16* base = idx_at(a, j0);                       // 128 keys never cross a 4096 block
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
template <int T, int TILE = 128, class A> DEV void idx_scores(const A& a) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * TILE;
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
    const f16* base = idx_at(a, j0);                       // TILE divides a KV page
#pragma unroll 4
    for (int r = 0; r < TILE/2; ++r) {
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
// Match index_grid(). On the XTX, shorter tiles expose enough waves to
// cover memory latency without changing the order of the dot products.
#if defined(__gfx1100__) && !RDNA4 && !RDNA2
#define IDX(T) KERNEL WG(32) void d_idx_score_t##T(AttnArgs a) { idx_scores<T, T == 1 ? 4 : 16>(a); }
#else
#define IDX(T) KERNEL WG(32) void d_idx_score_t##T(AttnArgs a) { idx_scores<T>(a); }
#endif
PER_T(IDX)
KERNEL WG(32) void p_idx_score(AttnArgs a) { idx_score<f16>(a); }

// q . k for `chunk` keys and all 16 heads. list == null: every position so far.
DEV void a_dot_row(const AttnArgs& a) {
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
#pragma unroll 4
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
KERNEL WG(32) void a_dot(AttnArgs a) { a_dot_row(a); }
// The two for prompts on the matrix units. Queries and keys are f16 as they come out of the projections, so every product is exact.
// Scores of 16 keys for up to 128 tokens. x = indexer queries [T][4][128].
#define SEARCH_KERNEL(N, NAME, ARGS) KERNEL WG(N) void NAME(ARGS a)
#define ATTN_ARGS AttnArgs
#include "idxtiles.h"
#undef ATTN_ARGS
#undef SEARCH_KERNEL
// a_dot: 16 heads times 16 keys at a time.
template <class Args, class Key> DEV void dot_tiles(const Args& a, int all, Key key) {
    const int t = gidy(), n = tid(), r = n & 15, i0 = gid() * a.chunk, i1 = i0 + a.chunk < all ? i0 + a.chunk : all;
    if (i0 >= all) return;
    const f16* qp = (const f16*)a.q + ((i64)t * AH + r) * AD + fa_col(n, 0);
    // Keeping half the tiles across iterations fits the gfx1100 register
    // file. The other half come directly from the unscaled projection.
    Operand q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) q[j] = *(const Operand*)(qp + j * 16);
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const int at = i + r < all ? i + r : i;
        const f16* k = key(a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at) + fa_col(n, 0);
        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 d = zero, d2 = zero;
#pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
#pragma unroll
            for (int j = j0; j < j0 + 4; j += 2) {
                const Operand a0 = j < 8 ? q[j] : *(const Operand*)(qp + j * 16);
                const Operand a1 = j < 8 ? q[j + 1] : *(const Operand*)(qp + j * 16 + 16);
                d += mmul(a0, *(const Operand*)(k + j * 16), zero);
                d2 += mmul(a1, *(const Operand*)(k + j * 16 + 16), zero);
            }
            __asm__ volatile("" ::: "memory");             // keep only a few keys in flight
        }
        // Keep all lanes active for the final matrix product, including on partial tiles.
        // Each row has TOPN entries, chunks are 64 keys, and a_soft ignores the padding.
#pragma unroll
        for (int e = 0; e < 8; ++e) out[fa_row(n, e) * TOPN + i + r] = (d[e] + d2[e]) * (1.0f / 16.0f);
    }
}
KERNEL WG(32) void p_dot_tiles(AttnArgs a) {
    dot_tiles(a, keys_of(a, gidy()), [&](u32 pos) { return kv_k(a.kv, a.layer, pos); });
}
// Softmax of one head's row, in place.
DEV void a_soft_row(const AttnArgs& a) {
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
KERNEL WG(256) void a_soft(AttnArgs a) { a_soft_row(a); }
// Weighted sum of `chunk` values for all 16 heads into part[t][chunk][head][256].
DEV void a_val_row(const AttnArgs& a) {
    // Two waves split the heads on the XTX. Each head still visits its
    // values in order and writes the same partial sum as before.
#if defined(__gfx1100__) && !RDNA4 && !RDNA2
    constexpr int waves = 2;
#else
    constexpr int waves = 1;
#endif
    constexpr int heads = AH / waves;
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid() / waves, i0 = g * a.chunk;
    const int first = gid() % waves * heads;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[heads][2];
#pragma unroll
    for (int h = 0; h < heads; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + ((i64)t * AH + first) * TOPN;
#pragma unroll 8
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 v = *(const f16x8*)(kv_v(a.kv, a.layer, p) + lane * 8);
        const f32x4 v0 = {(f32)v[0], (f32)v[1], (f32)v[2], (f32)v[3]}, v1 = {(f32)v[4], (f32)v[5], (f32)v[6], (f32)v[7]};
#pragma unroll
        for (int h = 0; h < heads; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + (((i64)t * chunks + g) * AH + first) * AD;
#pragma unroll
    for (int h = 0; h < heads; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
KERNEL WG(32) void a_val(AttnArgs a) { a_val_row(a); }
#include "search.h"
// The upstream --slots path uses a single wave per group even on gfx1100.
#define ATTN_KERNEL(N, NAME) KERNEL WG(N) void c_##NAME(AttnChatsArgs all) { const AttnArgs a = of_row(all, gidy());
#include "attend.h"
#undef ATTN_KERNEL
template <class F> DEV void attn_sum(const AttnArgs& a) {
    const int t = gidy(), d = gid() * 256 + tid(), n = keys_of(a, t);
    const int chunks = (TOPN + a.chunk - 1) / a.chunk, used = (n + a.chunk - 1) / a.chunk;
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < used; ++c) s += a.part[((i64)t * chunks + c) * AH * AD + d];
    ((F*)a.y)[(i64)t * AH * AD + d] = (F)s;
}
KERNEL WG(256) void d_attn_sum(AttnArgs a) { attn_sum<f32>(a); }
KERNEL WG(256) void c_attn_sum(AttnChatsArgs a) { attn_sum<f32>(of_row(a, gidy())); }
KERNEL WG(256) void p_attn_sum(AttnArgs a) { attn_sum<f16>(a); }

// The same for the attention of a prompt. One group per head and token.
// Row offsets address the shared scratch only. Positions, key ranges
// and recurrent inputs come from each sequence's private state.
// For wide batches, visit the same weight tile across all experts
// before advancing. Agents routed to the same expert can reuse lines in
// cache. Each output row still has the same eight lanes and reduction.
DEV void packed_beside(const FfnArgs& a, int first, int n) {
    if (n < 4) { beside<8>(a, first); return; }
    const int block = gid() - first, e = block % (n * KX), t = e / KX;
    const int unit = (block / (n * KX)) * 8 + (tid() >> 5);
    const i32 slot = a.route[t].slots[e % KX];
    if (slot < 0) return;
#if defined(ANY) || defined(IQ)
    x_rows(x_slot(a.arena, slot), x_kind(a.arena) & 63, a.ex + t * L, unit, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#else
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
    gemv<MX4, 8, 3, 8, 1, true>(p, p + W_NIB, a.ex + t * L, unit, I, [&](int r, f32 v) { a.ey[e * I + r] = v; });
#endif
}
struct GdpPack {
    GdpArgs g; FfnArgs f;
    const u8* prior[8]; i32 start[8], len[8]; i32 count;
};
KERNEL WG(256) void d_pack_gdp(GdpPack a) {
    const int first = a.count * HEADS, j = gid() / HEADS;
    if (gid() < first) gdp_span(a.g, gid() % HEADS, a.start[j], a.len[j], a.prior[j]);
    else packed_beside(a.f, first, a.g.T);
}
struct AttnPack { AttnArgs a; u8* kv[8]; i32 pos[8]; };
struct PrepPack { AttnPack p; FfnArgs f; };
DEV AttnArgs own_attn(const AttnPack& p, int t) {
    AttnArgs a = p.a;
    a.pos = p.pos[t] - t;
    a.kv = p.kv[t];
    if (p.pos[t] < TOPN) a.list = nullptr;
    return a;
}
KERNEL WG(256) void d_pack_prep(PrepPack a) {
    if (gid() < a.p.a.T) attn_prep<f32>(own_attn(a.p, gid()));
    else packed_beside(a.f, a.p.a.T, a.p.a.T);
}
KERNEL WG(32) void d_pack_dot(AttnPack p) { a_dot_row(own_attn(p, gidy())); }
KERNEL WG(256) void d_pack_soft(AttnPack p) { a_soft_row(own_attn(p, gidy())); }
KERNEL WG(32) void d_pack_val(AttnPack p) { a_val_row(own_attn(p, gidy())); }
KERNEL WG(256) void d_pack_sum(AttnPack p) { attn_sum<f32>(own_attn(p, gidy())); }
KERNEL WG(256) void d_pack_best(AttnPack p) {
    const int t = gid();
    if (p.pos[t] >= TOPN) top_row<TOPN>(p.a.score + (i64)t * p.a.stride, p.a.list + (i64)t * TOPN, p.pos[t]+1);
}
// The same top-2048 selection, with a different context length in each row.
struct PackedTop { TopArgs a; int pos[8]; };
DEV TopArgs top_args(const PackedTop& p) {
    auto a = p.a;
    a.n0 = p.pos[gidy()]+1;
    a.inc = 0;
    return a;
}
KERNEL WG(256) void d_pack_hist(PackedTop p) { t_hist_<TOPN,1>(top_args(p)); }
KERNEL WG(32) void d_pack_pick(PackedTop p) { t_pick_<TOPN,1>(top_args(p)); }
KERNEL WG(256) void d_pack_count(PackedTop p) { t_count_<TOPN,1>(top_args(p)); }
KERNEL WG(256) void d_pack_emit(PackedTop p) { t_emit_<TOPN,1>(top_args(p)); }

// Shorter tiles expose enough independent work on the 7900 XTX
// even when all agents have only a few thousand keys.
KERNEL WG(32) void d_pack_score(AttnPack p) {
    const int row = gidy(), pos = p.pos[row];
    if (pos < TOPN || (int)gid()*32 > pos) return;
    auto a = p.a;
    a.kv = p.kv[row];
    a.pos = pos;
    a.x = (const f32*)a.x + row*IH*ID;
    a.iw += row*IH;
    a.score += row*a.stride;
    idx_scores<1,32>(a);
}

KERNEL WG(256) void p_attn_exact(AttnArgs a) {
    LDS double w[TOPN];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * TOPN : nullptr;
    for (int i = l; i < n; i += 256) {
        const f16* k = kv_k(a.kv, a.layer, list ? (u32)list[i] : (u32)i);
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)k[j];
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)kv_v(a.kv, a.layer, list ? (u32)list[i] : (u32)i)[l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s);
}

// ================================================================ streamed DSA attention
// Separate streamed argument layout and kernels: existing kernels above stay untouched. The indexer keys stay in a VRAM stack;
// K and V of each 4096-position block live in the resident window ring or the page-locked host spill.
#define KV_IDX_LAYER (KV_POS * ID * 2u)
#define KV_IDX_BLOCK (8ull * KV_IDX_LAYER)
#define KV_KV_LAYER (KV_POS * 2u * AD * 2u)
#define KV_KV_BLOCK (8ull * KV_KV_LAYER)
struct AttnArgsS {
    const void* x;
    u8* kv; f32* q; f32* iw; const f32* nw; const f32* nb; void* y;
    f32* score; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;
    u8* win_base; u8* spill; u32 win_mask; u32 first; u8* stage;
};
struct PrepBesideArgsS { AttnArgsS a; FfnArgs f; };
DEV u8* skv_spot(const AttnArgsS& a, int layer, u32 blk) {
    if (blk >= a.first) return a.win_base + (u64)(blk & a.win_mask) * KV_KV_BLOCK + (u64)layer * KV_KV_LAYER;
    if (a.stage) return a.stage + (u64)blk * KV_KV_LAYER;
    return a.spill + (u64)blk * KV_KV_BLOCK + (u64)layer * KV_KV_LAYER;
}
DEV f16* skv_k(const AttnArgsS& a, int layer, u32 pos) { return (f16*)skv_spot(a, layer, pos / KV_POS) + (pos % KV_POS) * AD; }
DEV f16* skv_v(const AttnArgsS& a, int layer, u32 pos) { return (f16*)skv_spot(a, layer, pos / KV_POS) + KV_POS * AD + (pos % KV_POS) * AD; }
DEV f16* skv_i(const AttnArgsS& a, int layer, u32 pos) {
    u8* base = a.win_base - (u64)(pos / KV_POS + 1) * KV_IDX_BLOCK + (u64)layer * KV_IDX_LAYER;
    return (f16*)base + (pos % KV_POS) * ID;
}
DEV int keys_of_s(const AttnArgsS& a, int t) { const int n = a.pos + t + 1; return n < TOPN ? n : TOPN; }

template <class F, bool tiles = false> DEV void attn_prep_s(const AttnArgsS& a) {
    LDS f32 sums[8][2];
    const int t = gid(), l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
    prepare_queries<tiles>(a.q, x, t, l);
    skv_k(a, a.layer, pos)[l] = (f16)x[AK + l];
    skv_v(a, a.layer, pos)[l] = (f16)x[AV + l];
    if (l < IH) a.iw[t * IH + l] = (f32)x[AIW + l] * 0.044194173824159216f;
    const f32 v = l < ID ? (f32)x[AIK + l] : 0.0f;
    const f32 s = lane_sum<32>(v), q = lane_sum<32>(v * v);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    if (l >= ID) return;
    const f32 mean = (sums[0][0] + sums[1][0] + sums[2][0] + sums[3][0]) / ID;
    const f32 var = (sums[0][1] + sums[1][1] + sums[2][1] + sums[3][1]) / ID - mean * mean;
    skv_i(a, a.layer, pos)[l] = (f16)((v - mean) * rsqrt((var > 0 ? var : 0) + a.eps) * a.nw[l] + a.nb[l]);
}
KERNEL WG(256) void d_attn_prep_s(AttnArgsS a) { attn_prep_s<f32>(a); }
KERNEL WG(256) void p_attn_prep_s(AttnArgsS a) { attn_prep_s<f16>(a); }
KERNEL WG(256) void p_prep_tiles_s(AttnArgsS a) { attn_prep_s<f16, true>(a); }
#define BESIDE_S(T) KERNEL WG(256) void d_prep_beside_s_t##T(PrepBesideArgsS a) { if (gid() < T) attn_prep_s<f32>(a.a); else beside<T>(a.f, T); }
PER_T(BESIDE_S)

template <class F> DEV void idx_score_s(const AttnArgsS& a) {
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
    const f16* base = skv_i(a, a.layer, j0);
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
template <int T> DEV void idx_scores_s(const AttnArgsS& a) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * 128;
    constexpr int B = T <= 6 ? T : 4;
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
    const f16* base = skv_i(a, a.layer, j0);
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
#define IDX_S(T) KERNEL WG(32) void d_idx_score_s_t##T(AttnArgsS a) { idx_scores_s<T>(a); }
PER_T(IDX_S)
KERNEL WG(32) void p_idx_score_s(AttnArgsS a) { idx_score_s<f16>(a); }

KERNEL WG(32) void p_idx_tiles_s(AttnArgsS a) {
    const int n = tid(), r = n & 15, j0 = gid() * 16;
    if (j0 >= a.pos + a.T) return;
    const f16* base = skv_i(a, a.layer, j0) + r * ID + fa_col(n, 0);
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    Operand k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(base + j * 16);
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
#pragma unroll 1
    for (int t1 = 0; t1 < a.T; t1 += 16) {
        const f16* qp = (const f16*)a.x + (i64)token(t1 + r) * IH * ID + fa_col(n, 0);
        f32x8 tot = zero;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32x8 d = zero;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += mmul(*(const Operand*)(qp + h * ID + j * 16), k[j], zero);
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[i] += a.iw[token(t1 + fa_row(n, i)) * IH + h] * (d[i] > 0 ? d[i] : 0);
            __asm__ volatile("" ::: "memory");
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int t = t1 + fa_row(n, i); if (t < a.T && j0 + r <= a.pos + t) a.score[(i64)t * a.stride + j0 + r] = tot[i]; }
    }
}

KERNEL WG(32) void a_dot_s(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), i0 = gid() * a.chunk;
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
        const f16x8 k = *(const f16x8*)(skv_k(a, a.layer, p) + lane * 8);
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
KERNEL WG(32) void p_dot_tiles_s(AttnArgsS a) {
    dot_tiles(a, keys_of_s(a, gidy()), [&](u32 pos) { return skv_k(a, a.layer, pos); });
}
KERNEL WG(32) void a_val_s(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), g = gid(), i0 = g * a.chunk;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 v = *(const f16x8*)(skv_v(a, a.layer, p) + lane * 8);
        const f32x4 v0 = {(f32)v[0], (f32)v[1], (f32)v[2], (f32)v[3]}, v1 = {(f32)v[4], (f32)v[5], (f32)v[6], (f32)v[7]};
#pragma unroll
        for (int h = 0; h < AH; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
KERNEL WG(256) void p_attn_exact_s(AttnArgsS a) {
    LDS double w[TOPN];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of_s(a, t);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * TOPN : nullptr;
    for (int i = l; i < n; i += 256) {
        const f16* k = skv_k(a, a.layer, list ? (u32)list[i] : (u32)i);
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)k[j];
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)skv_v(a, a.layer, list ? (u32)list[i] : (u32)i)[l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s);
}

#include "kvless.h"

// ================================================================ draft head
// Gather the last hidden row of each MTP request after updating its KV.
// A projection batch can include histories of different lengths.
struct Gather {
    const f32* q; const f32* x; const f32* router;
    f32* qo; f32* xo; f32* ro; i32 rows[8];
};
KERNEL WG(256) void m_gather(Gather a) {
    const int t = gid(), r = a.rows[t];
    for (int j = tid(); j < AH * AD; j += 256) a.qo[t*AH*AD+j] = a.q[r*AH*AD+j];
    for (int j = tid(); j < H; j += 256) {
        a.xo[t*H+j] = a.x[r*H+j];
        a.ro[t*H+j] = a.router[r*H+j];
    }
}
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
// For the many pairs of a prompt: one normalized read, rounded to f16 for the matrix units.
struct PNormArgs { const void* x; const f32* w; f16* y; i32 xs, ys; f32 eps; };
template <class F> DEV void norm_many(const PNormArgs& a) {
    LDS f32 sums[8];
    const int l = tid(), t = gid();
    const F* x = (const F*)a.x + (i64)t * a.xs;
    f32 v[12], s = 0;
#pragma unroll
    for (int i = 0; i < 12; ++i) { v[i] = (f32)x[l + i * 256]; s += v[i] * v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s / (f32)H + a.eps);
#pragma unroll
    for (int i = 0; i < 12; ++i) a.y[(i64)t * a.ys + l + i * 256] = (f16)(v[i] * s * a.w[l + i * 256]);
}
KERNEL WG(256) void m_norm_many(PNormArgs a) { norm_many<f32>(a); }
KERNEL WG(256) void m_norm_half(PNormArgs a) { norm_many<f16>(a); }
// The draft head's look at the first rows of the output head, in 4 bits (see `few` in model.rs): the model checks every guess anyway.
KERNEL WG(32) void d_few(GemvArgs a) { gemv<MX4, 32, 3, 4, 1, false>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
// The same, and behind those rows the ones of rare words that the chats have shown, straight from the output head in 8 bits: group rows / 4 + i
// writes the score of word ids[i] to y[rows + i]. The host may exchange a word at any time. Each entry always is a row of the head, so that
// costs a guess at worst.
struct FewOwnArgs { const u8* w; const u8* s; const f32* x; f32* y; const u8* head; const u8* scales; const u32* ids; i32 rows, all; };
KERNEL WG(32) void d_few_own(FewOwnArgs a) {
    const int g = gid(), own = g - a.rows / 4;
    if (own < 0) { gemv<MX4, 32, 3, 4, 1, false>(a.w, a.s, a.x, g, a.rows, [&](int r, f32 v) { a.y[r] = v; }); return; }
    const int id = (int)__builtin_amdgcn_readfirstlane(((const volatile u32*)a.ids)[own]); // one word for all lanes
    gemv<Q8, 32, 3, 1, 1, false>(a.head, a.scales, a.x, id, a.all, [&](int, f32 v) { a.y[a.rows + own] = v; });
}
// m_pick for those scores: from row `few` on, a row stands for the word ids[row - few]. Read once, so that GPU and host get the same one.
struct PickOwnArgs { GuessArgs g; const u32* ids; i32 few; };
KERNEL WG(1) void m_pick_own(PickOwnArgs a) {
    f32 m = -3.4e38f, z = 0; u32 tok = 0;
    for (int i = 0; i < a.g.n; ++i) { z += a.g.red[i * 4 + 2]; if (a.g.red[i * 4] > m) { m = a.g.red[i * 4]; tok = ((const u32*)a.g.red)[i * 4 + 1]; } }
    if (tok >= (u32)a.few) tok = host_load(a.ids + (tok - (u32)a.few));
    *a.g.token = tok;
    a.g.host[1] = as_u32(1.0f / z);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.g.host, tok);
}
// Softmax sums of the n groups s_max looked at, for the probability of a guess.
// For `pyroclast probe`: one MXFP4 expert layer per launch.
KERNEL WG(32) void x_mx1(GemvArgs a) { gemv<MX4, 8, 3, 16, 1, true>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
KERNEL WG(32) void x_mx2(GemvArgs a) { gemv<MX4, 32, 4, 4, 1, false>(a.w, a.s, a.x, gid(), a.rows, [&](int r, f32 v) { a.y[r] = v; }); }
KERNEL WG(128) void x_mx2c(GemvArgs a) { columns(a.w, a.x, gid(), a.y); }

// ================================================================ picture reader
// Patches are tokens here; all of them see each other. The reader amplifies rounding errors a lot (with bf16 values between the
// layers single patches end up somewhere else entirely), so everything stays in f32, and what enters the matrix units is split
// into two numbers, the rounded one and what the rounding left over.
#include "eyes.h"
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

#include "nemo_dflash.h"
