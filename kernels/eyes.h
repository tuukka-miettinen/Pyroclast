// What the picture readers of both models share: products in f32 on the matrix units, and attention of all patches to all.
#pragma once
#include "gemm.h"

#ifndef VQ
#define VQ 256                                             // patches that look in one batch
#define VK 128                                             // room for a head's numbers
#define VSCALE 0.08838834764831845f
#endif

DEV u16 to_bf16(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }
template <int P, int Q> DEV void plus(Acc<P, Q>& a, const Acc<P, Q>& b) {
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
        for (int i = 0; i < Q; ++i) a.c[j][i] += b.c[j][i];
}
struct VGemmArgs {
    const u16* w; const f32* x; f32* add; f32* y; i32 T, K, N, gelu;
#ifdef EYES_BIAS
    const f32* bias;
#endif
};
// Eight waves with 4 x 2 blocks each, here and below: two or three sums of 4 x 4 would not fit into a wave's registers.
KERNEL WG(256) void v_gemm(VGemmArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gid() * 128, r0 = gidy() * 128;
    Acc<4, 2> c, rest;
    auto part = [&](int t, int k, bool left) {
        const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + t) * a.K + k);
        typedef u16 u16x8 __attribute__((ext_vector_type(8)));
        u16x8 o;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const u16 h = to_bf16(v[i]); o[i] = left ? to_bf16(v[i] - as_f32((u32)h << 16)) : h; }
        return __builtin_bit_cast(f16x8, o);
    };
    gemm<BF16P, 2, 4, 4, 2, 32>(m, (const u8*)a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t, int k) { return part(t, k, false); }, c);
    gemm<BF16P, 2, 4, 4, 2, 32>(m, (const u8*)a.w, 0, a.K, r0, a.N, a.T - t0, [&](int t, int k) { return part(t, k, true); }, rest);
    plus(c, rest);
    gemm_out<2>(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= a.N) return;
        const i64 i = (i64)(t0 + t) * a.N + r0 + r;
#ifdef EYES_BIAS
        v += a.bias[r0 + r];
#else
        if (a.gelu) v *= 0.5f * __ocml_erfc_f32(v * -0.70710678118654752f);
#endif
        if (a.add) a.add[i] += v; else a.y[i] = v;
    });
}
// Up to VQ patches look at all `n`: scores s[head][query][np], weights p, sums of weights z, partial results part.
struct VLookArgs { const f16* q; const f16* k; const f16* v; f32* s; f16* p; f32* z; f32* part; f32* o; i32 n, np, q0, cnt, parts;
#ifdef VQ_ARG
    i32 most;
#endif
};
// (a + a') * (b + b') without a' * b', which is below what f32 resolves

KERNEL WG(256) void v_dot(VLookArgs a) {
    // On Mainframe, staging 32 columns of a Muse head at once spills
    // registers. Keep the same six 16-column products in the same order.
#if VK == 96 && defined(__linux__) && defined(__gfx1100__) && !RDNA2 && !RDNA4
    constexpr int KS = 16;
#else
    constexpr int KS = 32;
#endif
    LDS Tile<128, 128, KS> m;
    const int h = gid() / (VQ / 128), t0 = gid() % (VQ / 128) * 128, r0 = gidy() * 128;
    Acc<4, 2> c, rest;
    const f16* q = a.q + ((i64)h * a.n + a.q0) * VK;
    const f16* k = a.k + (i64)h * a.n * VK;
    const i64 left = (i64)a.n * 16 * VK;
    auto xr = [&](int t) { return q + (i64)(t0 + t) * VK; };
    auto xl = [&](int t) { return q + left + (i64)(t0 + t) * VK; };
    gemm<F16P, 2, 4, 4, 2, KS>(m, (const u8*)k, 0, VK, r0, a.n, a.cnt - t0, xr, c);
    gemm<F16P, 2, 4, 4, 2, KS>(m, (const u8*)(k + left), 0, VK, r0, a.n, a.cnt - t0, xr, rest);
    plus(c, rest);
    gemm<F16P, 2, 4, 4, 2, KS>(m, (const u8*)k, 0, VK, r0, a.n, a.cnt - t0, xl, rest);
    plus(c, rest);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t0 + t < a.cnt && r0 + r < a.n) a.s[(i64)(h * VQ + t0 + t) * a.np + r0 + r] = v * VSCALE; });
}
KERNEL WG(256) void v_soft(VLookArgs a) {
    LDS f32 r[8];
    const int l = tid(), row = gidy() * VQ + gid();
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
        p[i + (i64)16 * VQ * a.np] = (f16)(e - (f32)(f16)e);
    }
    z = lane_sum<32>(z);
    if ((l & 31) == 0) r[l >> 5] = z;
    barrier();
    if (l == 0) { z = 0; for (int i = 0; i < 8; ++i) z += r[i]; a.z[row] = 1.0f / z; }
}
KERNEL WG(256) void v_val(VLookArgs a) {
    LDS Tile<128, 128, 32> m;
    const int h = gid() / (VQ / 128), t0 = gid() % (VQ / 128) * 128, k0 = gidy() * 1024, len = a.np - k0 < 1024 ? a.np - k0 : 1024;
    Acc<4, 2> c, rest;
    const f16* p = a.p + (i64)(h * VQ + t0) * a.np + k0;
    const f16* v = a.v + (i64)h * VK * a.np + k0;
    auto xr = [&](int t) { return p + (i64)t * a.np; };
    auto xl = [&](int t) { return p + (i64)(16 * VQ + t) * a.np; };
    gemm<F16P, 2, 4, 4, 2, 32>(m, (const u8*)v, 0, a.np, 0, VK, a.cnt - t0, xr, c, len);
    gemm<F16P, 2, 4, 4, 2, 32>(m, (const u8*)(v + (i64)16 * VK * a.np), 0, a.np, 0, VK, a.cnt - t0, xr, rest, len);
    plus(c, rest);
    gemm<F16P, 2, 4, 4, 2, 32>(m, (const u8*)v, 0, a.np, 0, VK, a.cnt - t0, xl, rest, len);
    plus(c, rest);
    gemm_out<2>(c, [&](int t, int r, f32 v) { if (t0 + t < a.cnt) a.part[((i64)(h * VQ + t0 + t) * a.parts + gidy()) * 128 + r] = v; });
}
