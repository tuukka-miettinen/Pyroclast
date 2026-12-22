// Muse Glimmer's picture reader: 50 layers of width 1536 that turn every 28 x 28 pixels into the input of one token. Included by
// muse.cpp. Most layers look at squares of 32 x 32 patches only, every fourth and the last at the whole picture; to the kernels a square
// is a small picture of its own. As in the other readers everything stays in f32 between the layers.
#pragma once
#define EYES_BIAS
#define VQ_ARG                                              // how many patches look in one batch is told at each launch
#define VQ a.most
#define VK 96
#define VSCALE 0.10206207261596575f                        // 1 / sqrt(96)
#include "eyes.h"
#define VD 1536
// As v_gemm of eyes.h: inputs in f32, split in two bf16 numbers each. Both halves meet the weights in one go, which are then fetched
// once instead of twice; fetching is what takes the time here.
KERNEL WG(128) void v_mul(VGemmArgs a) {
    LDS f16x8 x[2][4][128], w[4][128];                     // [half][8 columns][patch], [8 columns][row]
    const int t0 = gid() * 128, r0 = gidy() * 128, l = tid(), wave = l >> 5, n = l & 15, tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    typedef u16 u16x8 __attribute__((ext_vector_type(8)));
    Acc<4, 4> c;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) c.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < a.K; k0 += 32) {
#pragma unroll
        for (int q = l; q < 512; q += 128) {
            const int t = q >> 2, part = q & 3;
            u16x8 hi = {0, 0, 0, 0, 0, 0, 0, 0}, lo = hi;
            if (t0 + t < a.T) {
                const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + t) * a.K + k0 + part * 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) { hi[i] = to_bf16(v[i]); lo[i] = to_bf16(v[i] - as_f32((u32)hi[i] << 16)); }
            }
            x[0][part][t] = __builtin_bit_cast(f16x8, hi);
            x[1][part][t] = __builtin_bit_cast(f16x8, lo);
        }
#pragma unroll
        for (int q = l; q < 512; q += 128) {
            const int r = q >> 2, part = q & 3;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (r0 + r < a.N) v = *(const f16x8*)((const f16*)a.w + (i64)(r0 + r) * a.K + k0 + part * 8);
            w[part][r] = v;
        }
        barrier();
        if (t0 + tw < a.T)
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                auto get = [&](const f16x8 (&m)[4][128], int row) {
#if RDNA4
                    return m[st * 2 + ((l >> 4) & 1)][row];
#else
                    Operand o; o.lo = m[st * 2][row]; o.hi = m[st * 2 + 1][row]; return o;
#endif
                };
                Operand fb[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) fb[i] = get(w, rw + i * 16 + n);
#pragma unroll
                for (int half = 1; half >= 0; --half)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const Operand fa = get(x[half], tw + j * 16 + n);
#pragma unroll
                        for (int i = 0; i < 4; ++i) c.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb[i]), c.c[j][i]);
                    }
            }
        barrier();
    }
    gemm_out<2>(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= a.N) return;
        const i64 i = (i64)(t0 + t) * a.N + r0 + r;
        v += a.bias[r0 + r];
        if (a.add) a.add[i] += v; else a.y[i] = v;
    });
}
// v_mul for the INT4 picture reader: BF16, Q8_0 or Q4_1 weights as they lie in the file; `ystride` and `ycol` place q, k and v.
struct VQArgs { const u8* w; const f32* x; f32* add; f32* y; const f32* bias; i32 T, K, N, fmt, ystride, ycol; };
KERNEL WG(128) void v_mul_q(VQArgs a) {
    LDS f16x8 x[2][4][128], w[4][128];
    const int t0 = gid() * 128, r0 = gidy() * 128, l = tid(), wave = l >> 5, n = l & 15, tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    typedef u16 u16x8 __attribute__((ext_vector_type(8)));
    Acc<4, 4> c;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) c.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < a.K; k0 += 32) {
#pragma unroll
        for (int q = l; q < 512; q += 128) {
            const int t = q >> 2, part = q & 3;
            u16x8 hi = {0, 0, 0, 0, 0, 0, 0, 0}, lo = hi;
            if (t0 + t < a.T) {
                const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + t) * a.K + k0 + part * 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) { hi[i] = to_bf16(v[i]); lo[i] = to_bf16(v[i] - as_f32((u32)hi[i] << 16)); }
            }
            x[0][part][t] = __builtin_bit_cast(f16x8, hi);
            x[1][part][t] = __builtin_bit_cast(f16x8, lo);
        }
#pragma unroll
        for (int q = l; q < 512; q += 128) {
            const int r = q >> 2, part = q & 3;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (r0 + r < a.N) {
                const int row = r0 + r;
                if (a.fmt == 0) {
                    v = *(const f16x8*)((const f16*)a.w + (i64)row * a.K + k0 + part * 8);
                } else if (a.fmt == 1) {
                    const u8* b = a.w + ((i64)row * (a.K >> 5) + (k0 >> 5)) * 34;
                    const f16 sc = *(const f16*)b;
                    const i8* qs = (const i8*)(b + 2) + part * 8;
                    u16x8 bf;
#pragma unroll
                    for (int i = 0; i < 8; ++i) bf[i] = to_bf16((f32)qs[i] * (f32)sc);
                    v = __builtin_bit_cast(f16x8, bf);
                } else {
                    const u8* b = a.w + ((i64)row * (a.K >> 5) + (k0 >> 5)) * 20;
                    const f16 d = *(const f16*)b, m = *(const f16*)(b + 2);
                    const u8* qs = b + 4;
                    u16x8 bf;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int j = part * 8 + i;
                        const u8 byte = qs[j & 15];
                        const u32 q4 = j < 16 ? (byte & 15) : (byte >> 4);
                        bf[i] = to_bf16((f32)d * (f32)q4 + (f32)m);
                    }
                    v = __builtin_bit_cast(f16x8, bf);
                }
            }
            w[part][r] = v;
        }
        barrier();
        if (t0 + tw < a.T)
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                auto get = [&](const f16x8 (&m)[4][128], int row) {
#if RDNA4
                    return m[st * 2 + ((l >> 4) & 1)][row];
#else
                    Operand o; o.lo = m[st * 2][row]; o.hi = m[st * 2 + 1][row]; return o;
#endif
                };
                Operand fb[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) fb[i] = get(w, rw + i * 16 + n);
#pragma unroll
                for (int half = 1; half >= 0; --half)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const Operand fa = get(x[half], tw + j * 16 + n);
#pragma unroll
                        for (int i = 0; i < 4; ++i) c.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb[i]), c.c[j][i]);
                    }
            }
        barrier();
    }
    gemm_out<2>(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= a.N) return;
        v += a.bias[r0 + r];
        const i64 i = (i64)(t0 + t) * a.ystride + a.ycol + r0 + r;
        if (a.add) a.add[i] += v; else a.y[i] = v;
    });
}
struct VNormArgs { const f32* x; const f32* w; f32* y; i32 n; f32 eps; };  // w = factors, then what is added
KERNEL WG(128) void v_norm(VNormArgs a) {
    LDS f32 sums[4];
    const int l = tid();
    const i64 o = (i64)gid() * VD;
    f32 v[VD / 128];
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) v[i] = a.x[o + i * 128 + l];
    auto all = [&](f32 s) {
        s = lane_sum<32>(s);
        if ((l & 31) == 0) sums[l >> 5] = s;
        barrier();
        s = sums[0] + sums[1] + sums[2] + sums[3];
        barrier();
        return s;
    };
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) s += v[i];
    const f32 mean = all(s) / VD;
    s = 0;
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) { v[i] -= mean; s += v[i] * v[i]; }
    const f32 r = rsqrt(all(s) / VD + a.eps);
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) a.y[o + i * 128 + l] = v[i] * r * a.w[i * 128 + l] + a.w[VD + i * 128 + l];
}
// x = [patch][queries | keys | values] from patch t0 on. Each goes to its square, as eyes.h wants it: queries and keys to [head][patch][96],
// turned by column (the first half of a head) and row, pair by pair; values to [head][96][patch]. What the rounding to f16 left over follows
// behind each of them.
struct VPlace { i32 at, n, np, i; };                       // where its square begins, how many patches it has, the same filled up, which one this is
struct VSplitArgs { const f32* x; const f32* rot; const VPlace* place; f16* q; f16* k; f16* v; i32 t0, gw; };
KERNEL WG(256) void v_split(VSplitArgs a) {
    const int t = a.t0 + gid(), l = tid();
    const f32* x = a.x + (i64)gid() * 3 * VD;
    const VPlace c = a.place[t];
    const i64 at = (i64)c.at * 32 * VK, left = (i64)c.n * 16 * VK, leftv = (i64)c.np * 16 * VK;
#pragma unroll
    for (int j = 0; j < VD / 256; ++j) {
        const int p = j * 256 + l, h = p / VK, i = p % VK;
        const f32* r = a.rot + ((i < VK / 2 ? t % a.gw : t / a.gw) * (VK / 4) + i % (VK / 2) / 2) * 2;
        const f32 s = i & 1 ? r[1] : -r[1], q = x[p] * r[0] + x[p ^ 1] * s, k = x[VD + p] * r[0] + x[VD + (p ^ 1)] * s, v = x[2 * VD + p];
        const i64 o = at + ((i64)h * c.n + c.i) * VK + i, ov = at + (i64)(h * VK + i) * c.np + c.i;
        a.q[o] = (f16)q; a.q[o + left] = (f16)(q - (f32)(f16)q);
        a.k[o] = (f16)k; a.k[o + left] = (f16)(k - (f32)(f16)k);
        a.v[ov] = (f16)v; a.v[ov + leftv] = (f16)(v - (f32)(f16)v);
    }
}
// `order`: which patch each of the batch is.
struct VSumArgs { const f32* part; const f32* z; f32* o; const u32* order; i32 parts, most; };
KERNEL WG(128) void v_sum(VSumArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    if (l >= VK) return;
    f32 v = 0;
#pragma unroll 4
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * VQ + t) * a.parts + i) * 128 + l];
    a.o[(i64)a.order[t] * VD + h * VK + l] = v * a.z[h * VQ + t];
}
// GELU in place, exact.
struct VActArgs { f32* x; };
KERNEL WG(256) void v_act(VActArgs a) {
    f32* x = a.x + (i64)gid() * 1024 + tid() * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= 0.5f * __ocml_erfc_f32(x[i] * -0.70710678118654752f);
}
// 2 x 2 patches become one, number by number: the first of all four, the second of all four ...
struct VFoldArgs { const f32* x; f32* y; i32 gw; };
KERNEL WG(128) void v_fold(VFoldArgs a) {
    const int m = gid(), w = a.gw / 2, l = tid();
    const i64 at = (i64)(m / w * 2) * a.gw + m % w * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < VD / 128; ++c) a.y[((i64)m * VD + c * 128 + l) * 4 + i] = a.x[(at + (i >> 1) * a.gw + (i & 1)) * VD + c * 128 + l];
}
// What was seen takes the place of token embeddings, and is normed like them.
struct VPutArgs { const f32* x; f32* h; };
KERNEL WG(256) void v_put(VPutArgs a) {
    LDS f32 r[8];
    const int l = tid();
    const i64 o = (i64)gid() * WIDE + l * 32;
    const f32 k = rsqrt(mean_square(r, [&](int i) { return a.x[o + i]; }) + 1e-5f);
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.h[o + i] = a.x[o + i] * k;
}
