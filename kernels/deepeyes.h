// DeepSeek's picture reader: 32 layers of width 1024 in which all patches of a picture see each other; 3 x 3 of them, 42 x 42 pixels,
// become the input of one token. Included by deepseek.cpp. As in the other readers everything stays in f32 between the layers.
#pragma once
#define EYES_BIAS
#define VQ 256                                             // patches that look in one batch
#define VK 64                                              // a head's numbers
#define VSCALE 0.125f                                      // 1 / sqrt(64)
#include "eyes.h"
#include "eyesmul.h"
#define VD 1024
#define VF 2816
struct VNormArgs { const f32* x; const f32* w; f32* y; f32 eps; i32 pad; };
KERNEL WG(256) void v_norm(VNormArgs a) {
    LDS f32 sums[8];
    const int l = tid();
    const i64 o = (i64)gid() * VD;
    f32 v[VD / 256], s = 0;
#pragma unroll
    for (int i = 0; i < VD / 256; ++i) { v[i] = a.x[o + i * 256 + l]; s += v[i] * v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    const f32 r = rsqrt(s / VD + a.eps);
#pragma unroll
    for (int i = 0; i < VD / 256; ++i) a.y[o + i * 256 + l] = v[i] * r * a.w[i * 256 + l];
}
// x = [patch][queries | keys | values]. Queries and keys go to [head][patch][64], turned by their place: number i with number i + 32, the
// first 16 pairs by the row, the others by the column; values to [head][64][patch]. What the rounding to f16 left over follows behind
// each of them.
struct VSplitArgs { const f32* x; const f32* rot; f16* q; f16* k; f16* v; i32 n, np, gw, pad; };
KERNEL WG(256) void v_split(VSplitArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * 3 * VD;
    const i64 left = (i64)a.n * 16 * VK, leftv = (i64)a.np * 16 * VK;
#pragma unroll
    for (int j = 0; j < VD / 256; ++j) {
        const int p = j * 256 + l, h = p / VK, i = p % VK;
        const f32* r = a.rot + (((i & 16) ? t % a.gw : t / a.gw) * 16 + (i & 15)) * 2;
        const f32 s = i & 32 ? r[1] : -r[1], q = x[p] * r[0] + x[p ^ 32] * s, k = x[VD + p] * r[0] + x[VD + (p ^ 32)] * s, v = x[2 * VD + p];
        const i64 o = ((i64)h * a.n + t) * VK + i, ov = (i64)p * a.np + t;
        a.q[o] = (f16)q; a.q[o + left] = (f16)(q - (f32)(f16)q);
        a.k[o] = (f16)k; a.k[o + left] = (f16)(k - (f32)(f16)k);
        a.v[ov] = (f16)v; a.v[ov + leftv] = (f16)(v - (f32)(f16)v);
    }
}
KERNEL WG(128) void v_sum(VLookArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    if (l >= VK) return;
    f32 v = 0;
#pragma unroll 4
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * VQ + t) * a.parts + i) * 128 + l];
    a.o[(i64)(a.q0 + t) * VD + h * VK + l] = v * a.z[h * VQ + t];
}
// x = [patch][gate | up]
struct VGateArgs { const f32* x; f32* y; };
KERNEL WG(256) void v_gate(VGateArgs a) {
    const i64 t = gid();
#pragma unroll
    for (int i = tid(); i < VF; i += 256) a.y[t * VF + i] = silu(a.x[t * 2 * VF + i]) * a.x[t * 2 * VF + VF + i];
}
// GELU in place, exact.
struct VActArgs { f32* x; };
KERNEL WG(256) void v_act(VActArgs a) {
    f32* x = a.x + (i64)gid() * 1024 + tid() * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= 0.5f * __ocml_erfc_f32(x[i] * -0.70710678118654752f);
}
// 3 x 3 patches become one, number by number: the first of all nine, row by row, the second of all nine ... Beyond the picture lie zeros.
struct VFoldArgs { const f32* x; f32* y; i32 gw, gh; };
KERNEL WG(128) void v_fold(VFoldArgs a) {
    const int m = gid(), w = (a.gw + 2) / 3, l = tid(), x0 = m % w * 3, y0 = m / w * 3;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int x = x0 + i % 3, y = y0 + i / 3;
        const bool in = x < a.gw && y < a.gh;
#pragma unroll
        for (int c = 0; c < VD / 128; ++c) a.y[((i64)m * VD + c * 128 + l) * 9 + i] = in ? a.x[((i64)y * a.gw + x) * VD + c * 128 + l] : 0.0f;
    }
}
