// NemoChonk's attention on keys and values with fewer bits (--kv int8, k6v4, q4_0). Included by nemochonk.cpp; kvq.h has the formats.
// A position's key, and its value, is one vector of 256 elements, turned by a Hadamard matrix of that size before it is rounded: divided
// by 16 it changes no product. Values lie like keys here, a position's after another, since the chosen positions are anywhere in the chat.
// The indexer's keys stay f16: they decide which positions are looked at.
// One set of kernels for a context that lies in VRAM as a whole and for one with old blocks in RAM: AttnArgsL says where blocks are.
#pragma once
#define HD AD
#define KEYH 1
#include "kvq.h"
#undef HD
#undef KEYH

struct AttnArgsL : AttnArgs {
    u8* win; u8* spill; u8* stage; u8* idx; i64 win_step;  // block b of keys and values: win + (b & win_mask) win_step, from block `first` on
    u32 win_mask, first, block, of_layer, idx_step, idx_layer;
};
struct SiftArgsL : SiftArgs { u8* idx; u32 idx_step, idx_layer; };
template <class A> DEV f16* less_i(const A& a, u32 pos) { return (f16*)(a.idx - (u64)(pos / KV_POS + 1) * a.idx_step + (u64)a.layer * a.idx_layer) + (pos % KV_POS) * ID; }
DEV f16* idx_at(const AttnArgsL& a, u32 pos) { return less_i(a, pos); }   // for the kernels of the search
DEV f16* idx_at(const SiftArgsL& a, u32 pos) { return less_i(a, pos); }
DEV u8* less_block(const AttnArgsL& a, u32 b) {
    if (b >= a.first) return a.win + (i64)(b & a.win_mask) * a.win_step + (u64)a.layer * a.of_layer;
    if (a.stage) return a.stage + (u64)b * a.of_layer;
    return a.spill + (u64)b * a.block + (u64)a.layer * a.of_layer;
}
template <int KV> DEV u8* less_k(const AttnArgsL& a, u32 pos) { return less_block(a, pos / KV_POS) + (u64)(pos % KV_POS) * KQ_REC<K_BITS<KV>>; }
template <int KV> DEV u8* less_v(const AttnArgsL& a, u32 pos) { return less_block(a, pos / KV_POS) + (u64)KV_POS * KQ_REC<K_BITS<KV>> + (u64)(pos % KV_POS) * KQ_REC<V_BITS<KV>>; }

// ---------------------------------------------------------------- 256 elements times the Hadamard matrix, one per thread
DEV f32 turn_wave(f32 x) {                                 // within the wave
    const int n = tid() & 31;
    const auto step = [&](f32 other, int bit) { x = other + (n & bit ? -x : x); };
    step(as_f32(xmask<1>(as_u32(x))), 1); step(as_f32(xmask<2>(as_u32(x))), 2); step(as_f32(xmask<4>(as_u32(x))), 4);
    step(as_f32(xmask<8>(as_u32(x))), 8); step(as_f32(swap16(as_u32(x))), 16);
    return x;
}
DEV f32 turn_rest(const f32* lds) {                        // across the waves, whose numbers are in `lds`
    const int n = tid() & 31, w = tid() >> 5;
    f32 s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) { const f32 v = lds[j * 32 + n]; s += __builtin_popcount(w & j) & 1 ? -v : v; }
    return s;
}

template <class F, int KV> DEV void attn_prep_l(const AttnArgsL& a) {
    LDS f32 sums[8][2];
    LDS f32 half[AH][AD];
    const int t = gid(), l = tid();
    const u32 pos = a.pos + t;
    const F* x = (const F*)a.x + (i64)t * ADIM;
#pragma unroll
    for (int i = 0; i < AH; ++i) half[i][l] = turn_wave((f32)x[AQ + l + i * AD]);
    barrier();
#pragma unroll
    for (int i = 0; i < AH; ++i) a.q[(i64)t * AH * AD + l + i * AD] = turn_rest(half[i]) * (1.0f / 256.0f);
    barrier();
    half[0][l] = turn_wave((f32)x[AK + l]);
    half[1][l] = turn_wave((f32)x[AV + l]);
    barrier();
    constexpr int KB = K_BITS<KV>, VB = V_BITS<KV>;
    const f32 key = turn_rest(half[0]) * (1.0f / 16.0f), val = turn_rest(half[1]) * (1.0f / 16.0f);
    kq_put_key<KB>(less_k<KV>(a, pos), l, kq_code<KB>(key));
    kq_put_key<VB>(less_v<KV>(a, pos), l, kq_code<VB>(val));
    if (l < IH) a.iw[t * IH + l] = (f32)x[AIW + l] * 0.044194173824159216f;
    const f32 v = l < ID ? (f32)x[AIK + l] : 0.0f;
    const f32 s = lane_sum<32>(v), q = lane_sum<32>(v * v);
    if ((l & 31) == 0) { sums[l >> 5][0] = s; sums[l >> 5][1] = q; }
    barrier();
    if (l >= ID) return;
    const f32 mean = (sums[0][0] + sums[1][0] + sums[2][0] + sums[3][0]) / ID;
    const f32 var = (sums[0][1] + sums[1][1] + sums[2][1] + sums[3][1]) / ID - mean * mean;
    less_i(a, pos)[l] = (f16)((v - mean) * rsqrt((var > 0 ? var : 0) + a.eps) * a.nw[l] + a.nb[l]);
}
// The experts of a pass on the graphics card, which the f16 KV's d_prep_beside takes along.
#define BESIDE_ALONE(T) KERNEL WG(256) void d_beside_t##T(FfnArgs f) { beside<T>(f, 0); }
PER_T(BESIDE_ALONE)

// ---------------------------------------------------------------- reading
// Elements 8 lane to 8 lane + 7 of a vector.
template <int B> DEV void kq_eight(const u8* rec, f32 (&x)[8]) {
    const int lane = tid() & 31, half = lane & 1;
    const u32* p = (const u32*)(rec + (lane >> 1) * 2 * B);
    const f32 d = (f32)((const f16*)(rec + KQ_CODES<B>))[lane >> 2];
    u32 c[2];
    if constexpr (B == 8) { c[0] = p[2 * half]; c[1] = p[2 * half + 1]; }
    else {
        const u32 low = p[half];
        c[0] = low & 0x0F0F0F0Fu; c[1] = low >> 4 & 0x0F0F0F0Fu;
        if constexpr (B == 6) { const u32 up = half ? p[2] >> 4 : p[2]; c[0] |= up << 4 & 0x30303030u; c[1] |= up << 2 & 0x30303030u; }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = ((f32)(c[i >> 2] >> (8 * (i & 3)) & 255u) - (f32)KQ_BIAS<B>) * d;
}
template <int B> DEV f32 kq_one(const u8* rec, int e) {
    const u8* p = rec + (e >> 4) * 2 * B;
    const int n = e & 15;
    u32 c;
    if constexpr (B == 8) c = p[n];
    else {
        c = p[(n >> 3) * 4 + (n & 3)] >> (n & 4) & 15u;
        if constexpr (B == 6) c |= (p[8 + (n & 3)] >> (2 * (n >> 2)) & 3u) << 4;
    }
    return (f32)((int)c - KQ_BIAS<B>) * (f32)((const f16*)(rec + KQ_CODES<B>))[e >> 5];
}

// ---------------------------------------------------------------- a_dot, p_dot_tiles, a_val, the sums, and the reference in f64
template <int KV> DEV void dot_l(const AttnArgsL& a) {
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
        f32 k[8];
        kq_eight<K_BITS<KV>>(less_k<KV>(a, a.list ? (u32)a.list[(i64)t * TOPN + i] : (u32)i), k);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * k[j];
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * TOPN + i] = mine;
    }
}
template <int KV> DEV void dot_tiles_l(const AttnArgsL& a) {
    constexpr int B = K_BITS<KV>;
    const int t = gidy(), n = tid(), r = n & 15, half = fa_col(n, 0) >> 3, all = keys_of(a, t), i0 = gid() * a.chunk, i1 = i0 + a.chunk < all ? i0 + a.chunk : all;
    if (i0 >= all) return;
    const f32* qp = a.q + ((i64)t * AH + r) * AD + fa_col(n, 0);
    Operand q[16];
#pragma unroll
    for (int j = 0; j < 16; ++j)
#pragma unroll
        for (int e = 0; e < FA_OP; ++e) q[j][e] = (f16)(qp[j * 16 + e] * 16.0f);   // rounded: turned queries are no f16
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const int at = i + r < all ? i + r : i;
        const u8* rec = less_k<KV>(a, a.list ? (u32)a.list[(i64)t * TOPN + at] : (u32)at);
        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 d = zero, d2 = zero;
#pragma unroll
        for (int j0 = 0; j0 < 16; j0 += 4) {
#pragma unroll
            for (int j = j0; j < j0 + 4; j += 2) {
                u32 w0[KQ_WORDS<B>], w1[KQ_WORDS<B>];
                kq_fetch<B>(rec, j, half, w0);
                kq_fetch<B>(rec, j + 1, half, w1);
                const f16 s = kq_scale<B>(rec, j);         // two operands share it
                d += mmul(q[j], kq_operand<B>(w0, half, s), zero);
                d2 += mmul(q[j + 1], kq_operand<B>(w1, half, s), zero);
            }
            __asm__ volatile("" ::: "memory");
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) out[fa_row(n, e) * TOPN + i + r] = (d[e] + d2[e]) * (1.0f / 16.0f);
    }
}
template <int KV> DEV void val_l(const AttnArgsL& a) {
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        f32 v[8];
        kq_eight<V_BITS<KV>>(less_v<KV>(a, a.list ? (u32)a.list[(i64)t * TOPN + i] : (u32)i), v);
        const f32x4 v0 = {v[0], v[1], v[2], v[3]}, v1 = {v[4], v[5], v[6], v[7]};
#pragma unroll
        for (int h = 0; h < AH; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
template <class F> DEV void attn_sum_back(const AttnArgs& a) {
    LDS f32 half[AD];
    const int t = gidy(), l = tid(), d = gid() * 256 + l, n = keys_of(a, t);
    const int chunks = (TOPN + a.chunk - 1) / a.chunk, used = (n + a.chunk - 1) / a.chunk;
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < used; ++c) s += a.part[((i64)t * chunks + c) * AH * AD + d];
    half[l] = turn_wave(s);
    barrier();
    ((F*)a.y)[(i64)t * AH * AD + d] = (F)(turn_rest(half) * (1.0f / 16.0f));
}
KERNEL WG(256) void d_attn_sum_back(AttnArgs a) { attn_sum_back<f32>(a); }
KERNEL WG(256) void p_attn_sum_back(AttnArgs a) { attn_sum_back<f16>(a); }
template <int KV> DEV void exact_l(const AttnArgsL& a) {
    LDS double w[TOPN];
    LDS double red[256];
    LDS f32 half[AD];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * TOPN : nullptr;
    for (int i = l; i < n; i += 256) {
        const u8* k = less_k<KV>(a, list ? (u32)list[i] : (u32)i);
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)kq_one<K_BITS<KV>>(k, j);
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
    for (int i = 0; i < n; ++i) o += w[i] * (double)kq_one<V_BITS<KV>>(less_v<KV>(a, list ? (u32)list[i] : (u32)i), l);
    half[l] = turn_wave((f32)(o / s));
    barrier();
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(turn_rest(half) * (1.0f / 16.0f));
}
#define LESS_KERNELS(NAME, KV)                                                                   \
    KERNEL WG(256) void d_attn_prep_##NAME(AttnArgsL a) { attn_prep_l<f32, KV>(a); }             \
    KERNEL WG(256) void p_attn_prep_##NAME(AttnArgsL a) { attn_prep_l<f16, KV>(a); }             \
    KERNEL WG(32) void a_dot_##NAME(AttnArgsL a) { dot_l<KV>(a); }                               \
    KERNEL WG(32) void a_val_##NAME(AttnArgsL a) { val_l<KV>(a); }                               \
    KERNEL WG(32) void p_dot_tiles_##NAME(AttnArgsL a) { dot_tiles_l<KV>(a); }                   \
    KERNEL WG(256) void p_attn_exact_##NAME(AttnArgsL a) { exact_l<KV>(a); }
LESS_KERNELS(i8, KV_I8)
LESS_KERNELS(k6, KV_K6V4)
LESS_KERNELS(q4, KV_Q4)

// ---------------------------------------------------------------- the search: the f16 KV's, with the blocks' sizes from the arguments
#define IDX_L(T) KERNEL WG(32) void d_idx_score_l_t##T(AttnArgsL a) { idx_scores<T>(a); }
PER_T(IDX_L)
KERNEL WG(32) void p_idx_score_l(AttnArgsL a) { idx_score<f16>(a); }
#define SEARCH_KERNEL(N, NAME, ARGS) KERNEL WG(N) void NAME##_l(ARGS a)
#define ATTN_ARGS AttnArgsL
#include "idxtiles.h"
#undef ATTN_ARGS
#define SIFT_ARGS SiftArgsL
#include "sift.h"
#undef SIFT_ARGS
#undef SEARCH_KERNEL
