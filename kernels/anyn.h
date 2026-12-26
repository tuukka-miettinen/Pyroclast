// NemoChonk's matrices in files that have them in other formats than Q8_0 (src/nemochonk/model.rs, `any_mat`). Several tensors of a file
// are one matrix here, and each may have a format of its own: where the Q8_0 kernels get a matrix' scales, these get a list of its parts.
// The formats and how a part lies are any.h's, rows one after the other; only Q8_0 lies as for the Q8_0 kernels, 32 bytes per block and all
// scales behind the weights, with their arithmetic. Nothing is rounded but by the matrix units' f16, as always.
//
// Most matrices are of one part. It is described by the launch: a list in VRAM would be one more thing to wait for before the first weight.
#pragma once
#include "any.h"

struct AnyPart { const u8* w; i32 from, rows, f, pad; };   // rows from .. from + rows of the matrix, in format f
struct AnyParts { AnyPart p[6]; i32 n, pad; };
DEV int any_which(const AnyParts& a, int row) {
    int i = 0;
#pragma unroll 1
    while (i + 1 < a.n && row >= a.p[i + 1].from) ++i;
    return i;
}

// `w` and `s` of a launch: with bit 63 of s, w is the only part's address and s its rows (from bit 8 on) and format. Else s is the list.
DEV bool any_one(const u8* s) { return (i64)s < 0; }
DEV AnyPart any_part(const u8* w, const u8* s) { return {w, 0, (i32)((u64)s >> 8 & 0xFFFFFF), (i32)((u64)s & 255), 0}; }

// As `gemvt` in gemv.h. All rows of a group are of one part: parts begin at multiples of four rows, and only matrices with 3072
// columns, four rows per group, have more than one.
template <int T, int LPR, int RW, int NW, bool ACT, class Store>
DEV void gemvt_any(const u8* w, const u8* s, const f32* x, int group, int rows, Store store) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW;
    LDS f32 part[NW][RW * PER][T];
    const int l = tid(), lane = l & 31, wave = l >> 5, sub = lane & (LPR - 1), blk = wave * LPR + sub;
    const int first = group * RW * PER;
    AnyPart m = any_part(w, s);
    if (!any_one(s)) { const AnyParts& all = *(const AnyParts*)s; m = all.p[any_which(all, first)]; }
    if (first >= m.from + m.rows) return;                  // rows that only keep the layout
    const i64 n = (i64)m.rows * K;
    constexpr int B = T <= 5 ? T : 4;                      // tokens past T are computed from token T - 1 and dropped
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
        any_pick<true>(m.f, [&](auto F_) {
            constexpr int F = decltype(F_)::f;
            f32 xs[B][2];                                  // the inputs' sums, once the first weights are on their way: a sum waits for the inputs
#pragma unroll 1
            for (int r = 0; r < RW; ++r) {
                const int q = r * PER + lane / LPR;
                const i64 row = first - m.from + q, at = row * (K / 32) + blk;
                f32 acc[B];
                if constexpr (F == A_Q80) {
                    const u32x4* wp = (const u32x4*)(m.w + at * 32);
                    const u32x4 w0 = wp[0], w1 = wp[1];
                    const f32 sc = (f32)((const f16*)(m.w + n))[at];
#pragma unroll
                    for (int t = 0; t < B; ++t) acc[t] = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const u32 v = i < 4 ? w0[i & 3] : w1[i & 3];
                        const f32 q0 = (f32)(i32)(i8)v, q1 = (f32)(i32)(i8)(v >> 8), q2 = (f32)(i32)(i8)(v >> 16), q3 = (f32)((i32)v >> 24);
#pragma unroll
                        for (int t = 0; t < B; ++t) {
                            const f32* xb = xr[t] + i * 4;
                            acc[t] += q0 * xb[0]; acc[t] += q1 * xb[1]; acc[t] += q2 * xb[2]; acc[t] += q3 * xb[3];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < B; ++t) acc[t] *= sc;
                } else if constexpr (any_wide(F)) {
                    const u32x4* wp = (const u32x4*)m.w + at * 4;
                    u32x4 u[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) u[i] = wp[i];
#pragma unroll
                    for (int t = 0; t < B; ++t) {
                        acc[t] = 0;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            const u32 v = u[i >> 2][i & 3];
                            const f16x2 h = __builtin_bit_cast(f16x2, v);
                            acc[t] += (F == A_F16 ? (f32)h.x : as_f32(v << 16)) * xr[t][i * 2];
                            acc[t] += (F == A_F16 ? (f32)h.y : as_f32(v & 0xFFFF0000u)) * xr[t][i * 2 + 1];
                        }
                    }
                } else {
                    const u8* sc = m.w + n / 2; const u8* sup = sc + n / 16; const u8* ext = sup + n / 64;
                    const u32x4 low = ((const u32x4*)m.w)[at], up = any_ext<F>(ext + at * any_extra(F));
                    const KScale k = any_ks<F>(((const u16*)sc)[at], ((const f16x2*)sup)[row * (K / 256) + (blk >> 3)]);
                    if (r == 0)
#pragma unroll
                        for (int t = 0; t < B; ++t)
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                xs[t][h] = 0;
#pragma unroll
                                for (int i = 0; i < 16; ++i) xs[t][h] += xr[t][h * 16 + i];
                            }
                    f32 d[B][2];
#pragma unroll
                    for (int t = 0; t < B; ++t) d[t][0] = d[t][1] = 0;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const u32 c = any_q<F>(low, up, i);
                        const f32 q0 = any_num<F>(c, 0), q1 = any_num<F>(c, 1), q2 = any_num<F>(c, 2), q3 = any_num<F>(c, 3);
#pragma unroll
                        for (int t = 0; t < B; ++t) {
                            const f32* xb = xr[t] + i * 4;
                            f32& o = d[t][i >> 2];
                            o += q0 * xb[0]; o += q1 * xb[1]; o += q2 * xb[2]; o += q3 * xb[3];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < B; ++t) acc[t] = any_sum<F>(d[t], xs[t], k);
                }
#pragma unroll
                for (int t = 0; t < B; ++t) { const f32 v = lane_sum<LPR>(acc[t]); if (sub == 0 && t0 + t < T) part[wave][q][t0 + t] = v; }
            }
        });
    }
    barrier();
#pragma unroll
    for (int j = l; j < RW * PER * T; j += NW * 32) {
        const int t = j % T, q = j / T, row = first + q;
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        if (row < rows) store(t, row, ACT ? act(v) : v);
    }
}

// As `dense_gemm` in gemm.h. A tile may have rows of several parts.
struct AnyTile { const AnyParts* all; int a, b; AnyPart one; };
template <bool ACT, int TW, int NW, int P, int Q, int KS, class Args> DEV void dense_any(const Args& a) {
    LDS Tile<TW * P * 16, NW * Q * 16, KS> m;
    const int t0 = (a.rows ? gidy() : gid()) * TW * P * 16, r0 = (a.rows ? gid() : gidy()) * NW * Q * 16;
    AnyTile at;
    at.all = (const AnyParts*)a.s;
    at.a = at.b = 0;
    at.one = any_part(a.w, a.s);
    if (!any_one(a.s)) {
        at.a = any_which(*at.all, r0);
        at.b = any_which(*at.all, r0 + NW * Q * 16 - 1);
        at.one = at.all->p[at.a];
    }
    Acc<P, Q> c;
    gemm<ANYP, TW, NW, P, Q, KS>(m, 0, 0, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c, 0, at);
    gemm_out<TW, P, Q>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.N + r0 + r] = (f16)(ACT ? act(v) : v);
    });
}
