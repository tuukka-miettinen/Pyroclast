// Matrix times matrix on the matrix units, for prompts.
#pragma once
#include "gemv.h"
#ifdef RAW
#include "raw.h"
#endif
#ifdef ANY
#include "any.h"
#endif

// ================================================================ prefill GEMM on the WMMA units
// Each wave computes P*16 tokens x Q*16 weight rows in registers; TW x NW waves share one staged tile of KS columns in LDS.
// The matrix unit does 70 T mult-adds/s, fetching operands from LDS is what limits it: big register tiles reuse each fetch.
// How operands and results lie in the lanes differs between RDNA 3 and RDNA 4: see `mmul` in prelude.h, also for RDNA 2.
// Indexed [8 columns][row], so that the lanes of a wave read adjacent 16-byte pieces: no LDS bank conflicts.
template <int T, int N, int KS> struct Tile { f16x8 x[KS / 8][T]; f16x8 w[KS / 8][N]; };
template <int P, int Q> struct Acc { f32x8 c[P][Q]; };

// Two of four bytes as f16: a byte b below the high byte 0x64 is the number 1024 + b. Exact, two weights at a time.
DEV f16x2 i8_pair(u32 b, u32 which) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, which)) - (f16)1152; }
// `len`: columns to multiply, if not all K. `at_row`: which row, counted from row0, is number r of the tile (formats that lie row by row).
struct SameRow { __attribute__((device, always_inline)) int operator()(int r) const { return r; } };
template <int FMT, int TW, int NW, int P, int Q, int KS, bool MX_TILE = false, class XRow, class RowAt = SameRow>
DEV void gemm(Tile<TW * P * 16, NW * Q * 16, KS>& m, const u8* w, const u8* s, int K, int row0, int rows, int cnt, XRow xrow, Acc<P, Q>& acc, int len = 0, RowAt at_row = {}) {
    constexpr int NT = TW * NW * 32, TT = TW * P * 16, NN = NW * Q * 16;
    // The gfx1100 expert kernels spread adjacent loads across LDS banks.
    // Both sides use the same permutation. Packed weights stay unchanged.
    static_assert(!MX_TILE || ((FMT == MX4 || FMT == MX4C) && KS == 64 && NN == 256 && !RDNA4));
    auto input_row = [](int stripe, int t) { return MX_TILE ? t ^ stripe : t; };
    auto weight_row = [](int stripe, int r) {
        if constexpr (!MX_TILE) return r;
        if constexpr (FMT == MX4) return r ^ (stripe & 4);
        return r ^ ((r >> 3) & 3);
    };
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
            m.x[off / 8][input_row(off / 8, t)] = v;
        }
        if constexpr (FMT == Q8 || FMT == Q8T) {
#pragma unroll
            for (int q = l; q < NN * (KS / 16); q += NT) {
                const int r = q / (KS / 16), off = (q % (KS / 16)) * 16, row = row0 + r;
                f16x8 lo = {0, 0, 0, 0, 0, 0, 0, 0}, hi = lo;
                if (row < rows) {
                    // Q8T: all that one step needs lies in one piece. Fetched from many rows instead, it took twice as long.
                    const i64 at = FMT == Q8T ? (i64)row0 * K + (i64)k0 * NN + r * KS + off : (i64)row * K + k0 + off;
                    const u32x4 v = *(const u32x4*)(w + at);
                    const f16 sc = ((const f16*)s)[at >> 5];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const u32 b = v[i] ^ 0x80808080u;  // weight + 128
                        const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                        f16x8& d = i < 2 ? lo : hi;
                        const int o = (i & 1) * 4;
                        d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
                    }
                }
                m.w[off / 8][r] = lo;
                m.w[off / 8 + 1][r] = hi;
            }
        } else if constexpr (FMT == K4T || FMT == K5T || FMT == K6T || FMT == I3T || FMT == I4T || FMT == K8T || FMT == K40T || FMT == K51T) { // whole tiles, laid out as for Q8T; s: the upper bits, if they lie apart
            constexpr int BITS = FMT == K4T ? 4 : FMT == K5T ? 5 : FMT == K6T ? 6 : FMT == I3T ? 3 : FMT == K8T ? 8 : FMT == K40T ? 40 : FMT == K51T ? 51 : 14;
            KParts p = kq_parts(w, (i64)rows * K);
            if (s) p.ext = (const u32*)s;
            if constexpr (BITS == 51) p = q51_parts(w, (i64)rows * K);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
                const u32x4 v = ((const u32x4*)p.low)[b];
                KScale k;
                if constexpr (BITS == 51) k = kq_scale<BITS>(p.sc[b], (f16x2){((const f16*)p.sup)[b], 0});
                else k = kq_scale<BITS>(p.sc[b], ((const f16x2*)p.sup)[(i64)(row0 + r) * (K / 256) + ((k0 + off) >> 8)]);
                u32 e0 = 0, e1 = 0;
                if constexpr (BITS == 5 || BITS == 51) e0 = p.ext[b];
                if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b]; e0 = e.x; e1 = e.y; }
                u32x4 up = {0, 0, 0, 0};
                if constexpr (BITS == 8) up = ((const u32x4*)p.ext)[b];
                // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight, rounded to f16 once
                const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        u32 c = kq_codes<BITS>(v[i], BITS == 8 ? up[i] : e0, e1, i, h);
                        if constexpr (BITS == 8) c ^= 0x80808080u;     // weight + 128
                        const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                        const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                        f16x8& d = e[h * 2 + (i >> 1)];
                        const int at = (i & 1) * 4;
                        d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                    }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
        } else if constexpr (FMT == KR4 || FMT == KR5 || FMT == K6 || FMT == XR4) { // rows one after the other, in a K format or IQ4_XS
            constexpr int BITS = FMT == KR5 ? 5 : FMT == K6 ? 6 : FMT == XR4 ? 14 : 4;
            const KParts p = kq_parts(w, (i64)rows * K);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + at_row(r);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows) {
                    const i64 b = ((i64)row * K + k0 + off) >> 5;
                    const u32x4 v = ((const u32x4*)p.low)[b];
                    const f16x2 sup = ((const f16x2*)p.sup)[b >> 3];
                    const KScale k = kq_scale<BITS>(p.sc[b], sup);
                    u32 e0 = 0, e1 = 0;
                    if constexpr (BITS == 5) e0 = p.ext[b];
                    if constexpr (BITS == 6) { const u32x2 x = ((const u32x2*)p.ext)[b]; e0 = x.x; e1 = x.y; }
                    // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight, rounded to f16 once
                    const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const u32 c = kq_codes<BITS>(v[i], e0, e1, i, h);
                            const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                            const f32 a = h ? k.a1 : k.a0, o = h ? c1 : c0;
                            f16x8& d = e[h * 2 + (i >> 1)];
                            const int at = (i & 1) * 4;
                            d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                        }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#ifdef IQ
        } else if constexpr (FMT == IQ8T || FMT == IQ4T || FMT == IQ4XT) { // whole tiles, laid out as for Q8T: see iq_bytes
            constexpr int FORM = FMT == IQ8T ? 0 : FMT == IQ4T ? 1 : 2;
            const IqParts p = iq_parts(w, (i64)rows * K);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
                const u32 meta = p.meta[b];
                const IqBlock g = iq_bytes<FORM>(p.idx[b], p.sgn[b], meta);
                const f32 unit = p.unit[(i64)(row0 + r) * (K / 256) + ((k0 + off) >> 8)];
                const f32 a0 = unit * iq_scale(meta, 0), a1 = unit * iq_scale(meta, 1);
                f16x8 e[4];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                    const u32 c = g.w[j] ^ 0x80808080u;
                    const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
                    const f32 a = j < 4 ? a0 : a1, o = -1152.0f * a;
                    f16x8& d = e[j >> 1];
                    const int at = (j & 1) * 4;
                    d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#endif
#ifdef RAW
        } else if constexpr (FMT == RAW0 || FMT == RAW1 || FMT == RAW2) { // as in the file, row after row: see raw.h
            constexpr int FORM = FMT - RAW0;
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + at_row(r), c = (k0 + off) >> 5;
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows) {
                    const Raw g = raw_block<FORM>(w + ((i64)row * (K / 256) + (c >> 3)) * raw_bytes(FORM), c & 7);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        // the byte weight + 128 below 0x64 is the f16 number 1152 + weight; one multiply-add then gives the weight, rounded to f16 once
                        const u32 b = g.g.w[j] ^ 0x80808080u;
                        const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, b, 0x04030402u));
                        const f32 a = g.s[j >> 2], o = -1152.0f * a;
                        f16x8& d = e[j >> 1];
                        const int at = (j & 1) * 4;
                        d[at] = (f16)((f32)x.x * a + o); d[at + 1] = (f16)((f32)x.y * a + o); d[at + 2] = (f16)((f32)y.x * a + o); d[at + 3] = (f16)((f32)y.y * a + o);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#endif
#ifdef ANY
        } else if constexpr (FMT == ANYT) {                // `at_row`: an AnyRows of any.h. A wave's rows are all of one matrix
            any_pick<RowAt::wide>(__builtin_amdgcn_readfirstlane(at_row.f(l / (KS / 32))), [&](auto F) {
#pragma unroll
                for (int q = l; q < NN * (KS / 32); q += NT) {
                    const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                    f16x8 e[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                    at_row.template fill<decltype(F)::f>(r, k0 + off, e);
#pragma unroll
                    for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
                }
            });
        } else if constexpr (FMT == ANYC) {                // `at_row`: an XCols of anyx.h, for matrices that lie column by column
            at_row.template fill<NT, NN, KS>(m, w, k0, row0);
        } else if constexpr (FMT == ANYP) {                // `at_row`: an AnyTile of anyn.h, whose rows may be of several matrices
#pragma unroll 1
            for (int i = at_row.a; i <= at_row.b; ++i) {
                const auto part = i == at_row.a ? at_row.one : at_row.all->p[i];
                const AnyRows<false, false> of{{part.w, part.f}, {part.w, part.f}, part.rows, K, row0 - part.from};
                any_pick<true>(part.f, [&](auto F) {
#pragma unroll
                    for (int q = l; q < NN * (KS / 32); q += NT) {
                        const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + r;
                        if (row < part.from || row >= part.from + part.rows) continue;
                        f16x8 e[4];
                        if constexpr (decltype(F)::f == A_Q80) { // as for Q8
                            const i64 at = (i64)(row - part.from) * K + k0 + off;
                            const u32x4* v = (const u32x4*)(part.w + at);
                            const f16 sc = ((const f16*)(part.w + (i64)part.rows * K))[at >> 5];
#pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const u32 b = v[i >> 2][i & 3] ^ 0x80808080u;
                                const f16x2 p = i8_pair(b, 0x04010400u) * sc, q = i8_pair(b, 0x04030402u) * sc;
                                f16x8& d = e[i >> 1];
                                const int o = (i & 1) * 4;
                                d[o] = p.x; d[o + 1] = p.y; d[o + 2] = q.x; d[o + 3] = q.y;
                            }
                        } else
                        of.template fill<decltype(F)::f>(r, k0 + off, e);
#pragma unroll
                        for (int j = 0; j < 4; ++j) m.w[off / 8 + j][r] = e[j];
                    }
                });
            }
#endif
#ifdef MIXED
        } else if constexpr (FMT >= MIXED) {               // any of formats.h, row after row; w: the whole matrix of `rows` rows
            constexpr int F = FMT - MIXED;
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32, row = row0 + at_row(r);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) e[i] = (f16x8){0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows) {
                    const i64 b = ((i64)row * K + k0 + off) >> 5;
                    MixRaw x;
                    mix_load<F, false>(x, w, (i64)rows * K, b, b >> 3, 0, 0);
                    const MixScale c = mix_scale<F>(x);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {          // one multiply-add gives the weight, rounded to f16 once
                        f16x2 v[4];
                        mix_eight<F, false>(x, c.signs, j >> 1, j & 1, v, FarBook<F>());
                        const f32 a = c.a[j >> 1], o = -c.c[j >> 1];
#pragma unroll
                        for (int i = 0; i < 4; ++i) { e[j][i * 2] = (f16)((f32)v[i].x * a + o); e[j][i * 2 + 1] = (f16)((f32)v[i].y * a + o); }
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][r] = e[i];
            }
#endif
        } else if constexpr (FMT == BFW) {                 // bf16 weights, times 16: f16 then holds all but the tiniest exactly
#pragma unroll
            for (int q = l; q < NN * (KS / 8); q += NT) {
                const int r = q / (KS / 8), off = (q % (KS / 8)) * 8, row = row0 + at_row(r);
                f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
                if (row < rows) {
                    const u32x4 b = *(const u32x4*)((const u16*)w + (i64)row * K + k0 + off);
#pragma unroll
                    for (int i = 0; i < 4; ++i) { const u32 x = b[i]; v[i * 2] = (f16)(as_f32(x << 16) * 16.0f); v[i * 2 + 1] = (f16)(as_f32(x & 0xFFFF0000u) * 16.0f); }
                }
                m.w[off / 8][r] = v;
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
                for (int i = 0; i < 4; ++i) m.w[off / 8 + i][weight_row(off / 8 + i, r)] = e[i];
            }
        } else if constexpr (FMT == MX4C && (KS == 32 || MX_TILE)) {
            // Eight rows per lane. Sixteen adjacent lanes read the 64 consecutive bytes
            // of one packed column, each byte holding two rows 64 positions apart.
            static_assert(NN % 128 == 0);
#pragma unroll
            for (int q = l; q < NN / 8 * (KS / 8); q += NT) {
                const int cg = (q / 16) % (KS / 8), block = q / (16 * (KS / 8));
                const int piece = row0 / 128 + block;
                const int at = (q % 16) * 4, c0 = k0 + cg * 8;
                const u32x2 sv = *(const u32x2*)(s + (i64)piece * (K / 32 * 128) + (c0 >> 5) * 128 + at * 2);
                f16x8 e[8];
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const u32 v = *(const u32*)(w + (i64)piece * (K * 64) + (c0 + c) * 64 + at);
                    const u32 lo = mx_hi(v, v << 4), hi = mx_hi(v >> 4, v);
                    const f16x2 p0 = pair_lo(lo), p1 = pair_hi(lo), p2 = pair_lo(hi), p3 = pair_hi(hi);
                    e[0][c] = p0.x; e[1][c] = p0.y; e[2][c] = p1.x; e[3][c] = p1.y;
                    e[4][c] = p2.x; e[5][c] = p2.y; e[6][c] = p3.x; e[7][c] = p3.y;
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const f16 sc = (f16)(0.5f * e8m0((u8)(sv[(i & 3) >> 1] >> ((i & 1) * 8 + (i >> 2) * 16))));
                    const int r = block * 128 + at + (i & 3) + (i >> 2) * 64;
                    m.w[cg][weight_row(cg, r)] = e[i] * sc;
                }
            }
        } else if constexpr (FMT == NV4T) {                // whole tiles, laid out as for Q8T; weights times scales are exact in f16
            const u16* scp = (const u16*)(w + (i64)rows * K / 2);
#pragma unroll
            for (int q = l; q < NN * (KS / 32); q += NT) {
                const int r = q / (KS / 32), off = (q % (KS / 32)) * 32;
                const i64 b = ((i64)row0 * K + (i64)k0 * NN + r * KS + off) >> 5;
                const u32x4 v = ((const u32x4*)w)[b];
                const u32 s2 = scp[b];
                const f16 s0 = (f16)ue4m3(s2 & 255), s1 = (f16)ue4m3(s2 >> 8);
                f16x8 e[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const u32 lo = mx_hi(v[i], v[i] << 4), hi = mx_hi(v[i] >> 4, v[i]);
                    const f16x2 p0 = pair_lo(lo) * s0, p1 = pair_hi(lo) * s0, p2 = pair_lo(hi) * s1, p3 = pair_hi(hi) * s1;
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
        if (t0 < cnt)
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
                fa[j].lo = m.x[st * 2][input_row(st * 2, t0 + j * 16 + n)];
                fa[j].hi = m.x[st * 2 + 1][input_row(st * 2 + 1, t0 + j * 16 + n)];
            }
#pragma unroll
            for (int i = 0; i < Q; ++i) {
                fb[i].lo = m.w[st * 2][weight_row(st * 2, n0 + i * 16 + n)];
                fb[i].hi = m.w[st * 2 + 1][weight_row(st * 2 + 1, n0 + i * 16 + n)];
            }
#endif
#if RDNA2
#pragma unroll
            for (int j = 0; j < P; ++j) mmuls<FMT == BF16P, Q>(__builtin_bit_cast(Row16, fa[j]), (const Row16 (&)[Q])fb, acc.c[j]);
#else
#pragma unroll
            for (int j = 0; j < P; ++j)
#pragma unroll
                for (int i = 0; i < Q; ++i) {
                    if constexpr (FMT == BF16P) acc.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa[j]), __builtin_bit_cast(OperandB, fb[i]), acc.c[j][i]);
                    else acc.c[j][i] = mmul(fa[j], fb[i], acc.c[j][i]);
                }
#endif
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

// The groups that run side by side should share what they read: neighbours go along the tokens, or with `rows` along the weight rows
// (`rows_first` in hip.rs). The numbers are the same either way.
struct GemmArgs { const u8* w; const u8* s; const f16* x; f16* y; i32 T, K, N, rows; };
template <int FMT, bool ACT, int TW, int NW, int P, int Q, int KS> DEV void dense_gemm(const GemmArgs& a) {
    LDS Tile<TW * P * 16, NW * Q * 16, KS> m;
    const int t0 = (a.rows ? gidy() : gid()) * TW * P * 16, r0 = (a.rows ? gid() : gidy()) * NW * Q * 16;
    Acc<P, Q> c;
    gemm<FMT, TW, NW, P, Q, KS>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    gemm_out<TW, P, Q>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.N + r0 + r] = (f16)(ACT ? act(v) : v);
    });
}
