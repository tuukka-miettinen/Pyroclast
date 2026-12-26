// NemoChonk's experts in files that have them in any of the common formats or, layer by layer, in MXFP4 (src/nemochonk/any.rs). Both
// matrices of an expert have a format of their own; the two are the lower 12 bits of the arena's address, first | second << 6. A slot's
// number counts pages of 4096 bytes.
//
// The first matrix lies in the tiles of any.h's experts, 256 rows x 64 columns. The second lies column by column, because five of six
// columns meet a zero and are never read: in pieces of 128 rows, where lane i of a wave has the rows 2i, 2i + 1, 2i + 64, 2i + 65.
//   low bits     64 bytes per column, byte r = row r (low nibble) and row r + 64 (high)
//   scales       256 bytes per 32 columns, four at a time as the lanes have them: 128 f16; or 128 bytes and 128 more, for the second 16
//                columns or (Q4_K, Q5_K) for what is taken off
//   f16          per 256 columns 128 to scale the scales, then 128 for what is taken off
//   upper bits   per column 16 bytes (a nibble per lane), 32 (a byte per lane: the fifth bits, then the sixth) or 64 (as the low bits)
// In MXFP4 both lie as in files with nothing else.
#pragma once
#include "anyn.h"

enum { A_MX4 = 39 };
#define X_N ((i64)I * L)
DEV i64 x_size(int f) { return f == A_MX4 ? (i64)(W_NIB + W_SCL) : any_size(f, X_N); }
DEV int x_kind(const u8* arena) { return (int)((u64)arena & 4095); }
DEV const u8* x_slot(const u8* arena, i32 slot) { return (const u8*)((u64)arena & ~4095ull) + (u64)(u32)slot * 4096; }
template <class Run> DEV void x_pick(int f, Run run) { if (f == A_MX4) run(AnyF<A_MX4>{}); else any_pick(f, run); }

// 64 rows of a first matrix by one wave.
template <int F> DEV void x_tiles(const u8* w, const f32* x, int r0, f32 (&acc)[4]) {
    const int l = tid() & 31, sub = l & 1, row = l >> 1, tile = (r0 >> 8) * 256 * L + (r0 & 255) * 64;
    const u8* s = w + X_N / 2; const u8* sp = s + X_N / 16; const u8* ext = sp + X_N / 64;
    f16x2 sup[4];
#pragma unroll 1
    for (int st = 0; st < L / 64; ++st) {
        if ((st & 3) == 0)
#pragma unroll
            for (int r = 0; r < 4; ++r) sup[r] = ((const f16x2*)sp)[(r0 + r * 16 + row) * (L / 256) + (st >> 2)];
        const int at = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4], up[4]; u32 sc[4]; f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) { v[r] = ((const u32x4*)w)[at + r * 32]; sc[r] = ((const u16*)s)[at + r * 32]; up[r] = any_ext<F>(ext + (i64)(at + r * 32) * any_extra(F)); }
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        f32 xs[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
        any_add<F, 0, 4>(v, up, sc, sup, xv, xs, acc);
    }
}
template <class Store> DEV void x_rows(const u8* w, int f, const f32* x, int unit, Store store) {
    if (f == A_MX4) { gemv<MX4, 8, 3, 16, 1, true>(w, w + W_NIB, x, unit, I, store); return; }
    const int l = tid() & 31;
    f32 acc[4] = {0, 0, 0, 0};
    any_pick(f, [&](auto F) { x_tiles<decltype(F)::f>(w, x, unit * 64, acc); });
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if ((l & 1) == 0) store(unit * 64 + r * 16 + (l >> 1), act(v)); }
}

// Four bits to a byte each.
DEV u32 x_spread(u32 n) { return (n * 0x00204081u) & 0x01010101u; }
DEV constexpr bool x_half(int f) { return f == A_Q80 || f == A_Q40 || f == A_Q50; }                   // an f16 per row and 32 columns
DEV constexpr bool x_by16(int f) { return f == A_Q6K || f == A_Q3K || f == A_Q2K; }                   // a scale for every 16 columns
DEV constexpr bool x_less(int f) { return f == A_Q4K || f == A_Q5K || f == A_Q2K; }                   // something is taken off
DEV constexpr int x_extra(int f) { return any_extra(f) * 4; }                                         // bytes of upper bits per column
template <int F> DEV f32 x_scale(u32 b) { return F == A_Q6K || F == A_Q3K || F == A_IQ4XS ? (f32)(i32)(i8)b : F == A_Q2K ? (f32)(b & 15) : (f32)(b & 255); }

// d[g], without a table in memory: g is only known when the kernel runs.
DEV f16x2 x_of(const f16x2 (&d)[4][2], int g, int h) { f16x2 p = d[0][h]; p = g == 1 ? d[1][h] : p; p = g == 2 ? d[2][h] : p; return g == 3 ? d[3][h] : p; }
struct XLists { f32 val[4][I / 4 + 32]; u32 col[4][I / 4 + 32]; f32 part[4][32][4]; f32 sum[4][32][2]; };
// The columns of a wave's list, `n` of them.
template <int F> DEV void x_second(XLists& m, const u8* w, int q, int n, f32 (&a)[4]) {
    constexpr bool MX = F == A_MX4, HALF = x_half(F), LESS = x_less(F);
    constexpr int E = MX ? 0 : x_extra(F);
    const int lane = tid() & 31, wave = tid() >> 5;
    const u8* low = w + q * (I * 64);
    const u8* sc = w + X_N / 2 + q * (I / 32 * (MX ? 128 : 256));
    const u8* sup = w + X_N / 2 + X_N / 16 + (q * (I / 256) + wave * (I / 1024)) * 512 + lane * 8;
    const u8* ext = w + X_N / 2 + X_N / 16 + X_N / 64 + (i64)q * (I * E);
    f16x2 d[4][2], o[4][2];                                // [256 columns][rows 2i, 2i + 1; and 64 more]
    if constexpr (!MX && !HALF)
#pragma unroll
        for (int g = 0; g < 4; ++g)
#pragma unroll
            for (int h = 0; h < 2; ++h) { d[g][h] = ((const f16x2*)(sup + g * 512))[h]; if constexpr (LESS) o[g][h] = ((const f16x2*)(sup + g * 512 + 256))[h]; }
    constexpr int HALVES = F == A_Q2K ? 2 : 1;
    u32 off[32 * HALVES];                                  // what is taken off, asked for together with the first weights
    if constexpr (LESS)
#pragma unroll
        for (int j = 0; j < 32 * HALVES; ++j) off[j] = *(const u32*)(sc + (wave * 32 + j / HALVES) * 256 + (F == A_Q2K ? j % 2 * 128 : 128) + (u64)(u32)(lane * 4));
#pragma unroll 1
    for (int i = 0; i < n; i += 32) {
        const u32 cv = m.col[wave][i + lane], xv = as_u32(MX ? 0.5f * m.val[wave][i + lane] : m.val[wave][i + lane]);
        u32 b[32], s[32], s2[32], e[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const u32 c = __builtin_amdgcn_readlane(cv, j);
            b[j] = *(const u16*)(low + c * 64 + (u64)(u32)(lane * 2));
            if constexpr (MX) s[j] = *(const u32*)(sc + (c >> 5) * 128 + (u64)(u32)(lane * 4));
            else if constexpr (HALF) { const u32x2 v = *(const u32x2*)(sc + (c >> 5) * 256 + (u64)(u32)(lane * 8)); s[j] = v.x; s2[j] = v.y; }
            else s[j] = *(const u32*)(sc + (c >> 5) * 256 + (x_by16(F) ? (c >> 4 & 1) * 128 : 0) + (u64)(u32)(lane * 4));
            if constexpr (E == 16) e[j] = ext[c * 16 + (u64)(u32)(lane >> 1)];
            else if constexpr (E == 32) e[j] = ext[c * 32 + (u64)(u32)lane];
            else if constexpr (E == 64) e[j] = *(const u16*)(ext + c * 64 + (u64)(u32)(lane * 2));
        }
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const f32 v = as_f32(__builtin_amdgcn_readlane(xv, j));
            u32 k = (b[j] & 0x0F0Fu) | ((b[j] & 0xF0F0u) << 12);
            if constexpr (MX) {
                const u32 h = mx_hi(k, k << 4);
                const f16x2 p0 = pair_lo(h), p1 = pair_hi(h);
                a[0] += (f32)p0.x * (v * e8m0((u8)s[j])); a[1] += (f32)p0.y * (v * e8m0((u8)(s[j] >> 8)));
                a[2] += (f32)p1.x * (v * e8m0((u8)(s[j] >> 16))); a[3] += (f32)p1.y * (v * e8m0((u8)(s[j] >> 24)));
            } else {
                if constexpr (E == 16) k |= x_spread(e[j] >> (lane & 1) * 4 & 15u) << 4;
                else if constexpr (E == 32) k |= x_spread(e[j] & 15u) << 4 | x_spread(e[j] >> 4) << 5;
                else if constexpr (E == 64) k |= ((e[j] & 0x0F0Fu) | ((e[j] & 0xF0F0u) << 12)) << 4;
                if constexpr (F == A_IQ4XS) k = any_steps(k);
                const int g = __builtin_amdgcn_readlane(cv, j) >> 8 & 3;
                f16x2 of[2];
                if constexpr (!HALF) { of[0] = x_of(d, g, 0); of[1] = x_of(d, g, 1); }
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const u32 byte = k >> r * 8;
                    f32 t;
                    if constexpr (F == A_Q80 || F == A_IQ4XS) t = (f32)(i32)(i8)byte;
                    else if constexpr (F == A_IQ3S) t = __builtin_fmaf(2.0f, (f32)(byte & 255u), -15.0f);
                    else if constexpr (LESS) t = (f32)(byte & 255u);
                    else t = (f32)(byte & 255u) - (F == A_Q6K ? 32.0f : F == A_Q3K ? 4.0f : F == A_Q50 ? 16.0f : 8.0f);
                    f32 z;
                    if constexpr (HALF) { const f16x2 p = __builtin_bit_cast(f16x2, r < 2 ? s[j] : s2[j]); z = v * (f32)(r & 1 ? p.y : p.x); }
                    else { const f16x2 p = of[r >> 1]; z = v * x_scale<F>(s[j] >> r * 8) * (f32)(r & 1 ? p.y : p.x); }
                    a[r] = __builtin_fmaf(t, z, a[r]);
                }
            }
        }
    }
    if constexpr (LESS) {
#pragma unroll
        for (int j = 0; j < 32 * HALVES; ++j) {
            const int b1 = j / HALVES;
            const f32 x = F == A_Q2K ? m.sum[wave][b1][j % 2] : m.sum[wave][b1][0] + m.sum[wave][b1][1];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const u32 c = off[j] >> r * 8 & 255u;
                const f16x2 p = o[b1 >> 3][r >> 1];
                a[r] = __builtin_fmaf(-x * (f32)(F == A_Q2K ? c >> 4 : c), (f32)(r & 1 ? p.y : p.x), a[r]);
            }
        }
    }
}
// As `columns` in nemochonk.cpp: rows q * 128 .. + 128, from the columns whose input is not zero.
DEV void x_columns(const u8* w, int f, const f32* x, int q, f32* y) {
    constexpr int PART = I / 4;
    LDS XLists m;
    const int lane = tid() & 31, wave = tid() >> 5;
    const bool less = f == A_Q4K || f == A_Q5K || f == A_Q2K;
    int n = 0;
#pragma unroll 1
    for (int i = 0; i < PART; i += 16 * 32) {
        f32 v[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = x[wave * PART + i + j * 32 + lane];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const u32 on = __builtin_amdgcn_ballot_w32(v[j] != 0.0f);
            const int at = n + __builtin_amdgcn_mbcnt_lo(on, 0);
            if (v[j] != 0.0f) { m.val[wave][at] = v[j]; m.col[wave][at] = wave * PART + i + j * 32 + lane; }
            n += __builtin_popcount(on);
        }
        if (less)
#pragma unroll
            for (int j = 0; j < 16; ++j) { const f32 s = lane_sum<16>(v[j]); if ((lane & 15) == 0) m.sum[wave][i / 32 + j][lane >> 4] = s; }
    }
    m.val[wave][n + lane] = 0; m.col[wave][n + lane] = wave * PART;
    f32 a[4] = {0, 0, 0, 0};
    x_pick(f, [&](auto F) { x_second<decltype(F)::f>(m, w, q, n, a); });
#pragma unroll
    for (int j = 0; j < 4; ++j) m.part[wave][lane][j] = a[j];
    barrier();
    if (wave != 0) return;
#pragma unroll
    for (int j = 0; j < 4; ++j) a[j] = (m.part[0][lane][j] + m.part[1][lane][j]) + (m.part[2][lane][j] + m.part[3][lane][j]);
    f32* o = y + q * 128 + lane * 2;
    o[0] = a[0]; o[1] = a[1]; o[64] = a[2]; o[65] = a[3];
}

// ================================================================ prompts
// A tile of a second matrix for `gemm`: a lane turns 8 columns x 16 rows, as for MX4C; whole tiles of 128 rows only.
struct XCols {
    int f;
    template <int NT, int NN, int KS, class M> __attribute__((device, always_inline)) void fill(M& m, const u8* w, int k0, int row0) const {
        any_pick(f, [&](auto F_) {
            constexpr int F = decltype(F_)::f, E = x_extra(F);
            constexpr bool HALF = x_half(F);
#pragma unroll
            for (int q = tid(); q < NN / 16 * (KS / 8); q += NT) {
                const int cg = q % (KS / 8), bg = q / (KS / 8), piece = row0 / 128 + (bg >> 3), at = (bg & 7) * 8, c0 = k0 + cg * 8;
                const u8* low = w + (i64)piece * (I * 64) + c0 * 64 + at;
                const u8* sc = w + X_N / 2 + (piece * (I / 32) + (c0 >> 5)) * 256;
                const u8* sup = w + X_N / 2 + X_N / 16 + (piece * (I / 256) + (c0 >> 8)) * 512 + at * 4;
                const u8* ext = w + X_N / 2 + X_N / 16 + X_N / 64 + (i64)piece * (I * E) + c0 * E + (E == 16 ? at / 4 : E == 32 ? at / 2 : at);
                u32x2 v[8], u[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    v[c] = *(const u32x2*)(low + c * 64);
                    if constexpr (E == 16) u[c] = {*(const u16*)(ext + c * 16), 0};
                    else if constexpr (E == 32) u[c] = {*(const u32*)(ext + c * 32), 0};
                    else if constexpr (E == 64) u[c] = *(const u32x2*)(ext + c * 64);
                }
                // a weight is q * a[n] + o[n], n = 4 (row / 2) + row % 2, and 2 more for the rows + 64
                f32 a[16], o[16];
                if constexpr (HALF) {
                    const u32x4 s0 = ((const u32x4*)(sc + at * 4))[0], s1 = ((const u32x4*)(sc + at * 4))[1];
#pragma unroll
                    for (int n = 0; n < 16; ++n) { const u32 t = (n < 8 ? s0 : s1)[n >> 1 & 3] >> (n & 1) * 16; a[n] = (f32)__builtin_bit_cast(f16, (u16)t); o[n] = -(F == A_Q80 ? 128.0f : F == A_Q50 ? 16.0f : 8.0f) * a[n]; }
                } else {
                    const u32x4 s = *(const u32x4*)(sc + (x_by16(F) ? (c0 >> 4 & 1) * 128 : 0) + at * 2);
                    u32x4 less = s;
                    if constexpr (F == A_Q4K || F == A_Q5K) less = *(const u32x4*)(sc + 128 + at * 2);
                    const u32x4 d0 = ((const u32x4*)sup)[0], d1 = ((const u32x4*)sup)[1];
                    u32x4 e0 = d0, e1 = d1;
                    if constexpr (x_less(F)) { e0 = ((const u32x4*)(sup + 256))[0]; e1 = ((const u32x4*)(sup + 256))[1]; }
#pragma unroll
                    for (int n = 0; n < 16; ++n) {
                        const f32 d = (f32)__builtin_bit_cast(f16, (u16)((n < 8 ? d0 : d1)[n >> 1 & 3] >> (n & 1) * 16));
                        const f32 z = d * x_scale<F>(s[n >> 2] >> (n & 3) * 8);
                        a[n] = F == A_IQ3S ? 2.0f * z : z;
                        if constexpr (x_less(F)) {
                            const u32 c = less[n >> 2] >> (n & 3) * 8 & 255u;
                            o[n] = -(f32)__builtin_bit_cast(f16, (u16)((n < 8 ? e0 : e1)[n >> 1 & 3] >> (n & 1) * 16)) * (f32)(F == A_Q2K ? c >> 4 : c);
                        } else o[n] = -(F == A_Q6K ? 32.0f : F == A_Q3K ? 4.0f : F == A_IQ3S ? 15.0f : 128.0f) * z;
                    }
                }
                f16x8 e[16];
#pragma unroll
                for (int c = 0; c < 8; ++c)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        u32 lo = v[c][h] & 0x0F0F0F0Fu, hi = v[c][h] >> 4 & 0x0F0F0F0Fu;
                        if constexpr (E == 16 || E == 32) { // bits 0, 1, 4, 5 of t are the rows' own, 2, 3, 6, 7 those 64 further on
                            const u32 all = u[c].x >> h * (E / 2), t = E == 16 ? all : (all & 15u) | (all >> 4 & 0xF0u);
                            auto four = [](u32 t) { return (t & 1u) | (t & 2u) << 7 | (t & 16u) << 12 | (t & 32u) << 19; };
                            lo |= four(t) << 4; hi |= four(t >> 2) << 4;
                            if constexpr (E == 32) { const u32 t2 = (all >> 4 & 15u) | (all >> 8 & 0xF0u); lo |= four(t2) << 5; hi |= four(t2 >> 2) << 5; }
                        }
                        if constexpr (E == 64) { lo = (lo | (u[c][h] & 0x0F0F0F0Fu) << 4) ^ 0x80808080u; hi = (hi | (u[c][h] & 0xF0F0F0F0u)) ^ 0x80808080u; }
                        if constexpr (F == A_IQ4XS) { lo = any_steps(lo) ^ 0x80808080u; hi = any_steps(hi) ^ 0x80808080u; }
#pragma unroll
                        for (int y = 0; y < 4; ++y) {
                            const int n = h * 8 + (y >> 1) * 4 + (y & 1);
                            e[h * 4 + y][c] = (f16)__builtin_fmaf((f32)(lo >> y * 8 & 255u), a[n], o[n]);
                            e[8 + h * 4 + y][c] = (f16)__builtin_fmaf((f32)(hi >> y * 8 & 255u), a[n + 2], o[n + 2]);
                        }
                    }
#pragma unroll
                for (int i = 0; i < 16; ++i) m.w[cg][(bg >> 3) * 128 + at + (i & 7) + (i >> 3) * 64] = e[i];
            }
        });
    }
};
// The two halves of an expert for a prompt: TW * 64 tokens x 256 rows.
template <int TW, class M, class XRow> DEV void x_expert1(M& m, const u8* expert, int kind, int r0, int cnt, XRow xrow, Acc<4, 4>& c) {
    if ((kind & 63) == A_MX4) gemm<MX4, TW, 4, 4, 4, 32>(m, expert, expert + W_NIB, L, r0, I, cnt, xrow, c);
    else gemm<ANYT, TW, 4, 4, 4, 32>(m, 0, 0, L, r0, I, cnt, xrow, c, 0, AnyRows<false, true>{{expert, kind & 63}, {expert, kind & 63}, I, L, r0});
}
template <int TW, class M, class XRow> DEV void x_expert2(M& m, const u8* expert, int kind, int r0, int cnt, XRow xrow, Acc<4, 4>& c) {
    const u8* w = expert + x_size(kind & 63);
    if (kind >> 6 == A_MX4) gemm<MX4C, TW, 4, 4, 4, 64>(m, w, w + W_NIB, I, r0, L, cnt, xrow, c);
    else gemm<ANYC, TW, 4, 4, 4, 64>(m, w, 0, I, r0, L, cnt, xrow, c, 0, XCols{kind >> 6});
}
