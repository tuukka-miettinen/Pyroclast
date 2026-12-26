// Matrices in any of the common formats, for files that fit none of the other kernel sets (src/qwen4/any.rs): a kernel looks up when it
// runs which format its matrix has. That works because all of them lie alike (src/qwen4/kq.rs): the low 4 bits of 32 weights, two bytes
// that scale them, two f16 per 256 weights of a row, the upper bits. In every format a weight is a * q - c with q a byte.
//
// The format is looked up once, before a loop (`any_pick`), and the loop is compiled for each format, with the arithmetic of the kernels
// that know only a few formats. Looked up for every block instead, the branches between the loads cost 5 to 14% of a writing step.
#pragma once

// The formats by their numbers in GGUF files. The last ones are only for words and tables.
enum { A_Q40 = 2, A_Q50 = 6, A_Q80 = 8, A_Q2K = 10, A_Q3K = 11, A_Q4K = 12, A_Q5K = 13, A_Q6K = 14, A_IQ3S = 21, A_IQ4XS = 23, A_F16 = 1, A_Q41 = 3, A_Q51 = 7, A_IQ4NL = 20, A_BF16 = 30 };
DEV int any_more(int f) { return f == A_Q5K || f == A_Q50 ? 4 : f == A_Q6K ? 8 : f == A_Q80 ? 16 : 0; } // bytes of upper bits per 32 weights
DEV i64 any_size(int f, i64 n) { return f == A_F16 || f == A_BF16 ? n * 2 : n / 2 + n / 16 + n / 64 + n / 32 * any_more(f); }
// A block of 32 weights: where its parts are, and the format.
struct AnyAt { const u32x4* low; const u16* sc; const f16x2* sup; const u8* ext; int f; };
// Block `b` of a matrix of n weights at w. `s`: which 256 weights of the matrix, row by row, it is part of.
DEV AnyAt any_at(const u8* w, int f, i64 n, i64 b, i64 s) {
    const u8* sc = w + n / 2; const u8* sup = sc + n / 16; const u8* ext = sup + n / 64;
    return {(const u32x4*)w + b, (const u16*)sc + b, (const f16x2*)sup + s, ext + b * any_more(f), f};
}
DEV u32x4 any_upper(const u8* p, int f) {
    switch (any_more(f)) {
        case 4: return {*(const u32*)p, 0, 0, 0};
        case 8: { const u32x2 v = *(const u32x2*)p; return {v.x, v.y, 0, 0}; }
        case 16: return *(const u32x4*)p;
        default: return {0, 0, 0, 0};
    }
}
// IQ4_XS and IQ4_NL: 4 bits pick one of 16 numbers.
DEV u32 any_steps(u32 q) {
    const u32 c = q & 0x07070707u, top = q >> 3 & 0x01010101u, m = (top << 8) - top;
    return ((__builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, c) & m) | (__builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, c) & ~m)) ^ 0x80808080u;
}
// v of the 32 weights: word i has weights 4i .. 4i + 3.
struct AnyV { u32 w[8]; };
DEV AnyV any_v(int f, u32x4 low, u32x4 e) {
    AnyV r;
    u32 q[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) { q[i] = low[i] & 0x0F0F0F0Fu; q[4 + i] = low[i] >> 4 & 0x0F0F0F0Fu; }
    u32 less = 0; // what is taken off all of them; at most 128 is left when the sign bit is turned, so nothing is carried
    switch (f) {
        case A_Q80:
#pragma unroll
            for (int i = 0; i < 4; ++i) { q[i] |= (e[i] & 0x0F0F0F0Fu) << 4; q[4 + i] |= e[i] & 0xF0F0F0F0u; }
            break;
        case A_Q5K: case A_Q50:
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] |= (e.x >> i & 0x01010101u) << 4;
            if (f == A_Q50) less = 16;
            break;
        case A_Q6K:
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] |= (e.x >> i & 0x01010101u) << 4 | (e.y >> i & 0x01010101u) << 5;
            less = 32;
            break;
        case A_IQ4XS: case A_IQ4NL:
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = any_steps(q[i]);
            break;
        case A_IQ3S:
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] <<= 1;
            less = 15;
            break;
        case A_Q40: less = 8; break;
        case A_Q3K: less = 4; break;
        default: break; // Q4_K, Q2_K
    }
    const u32 add = less ? (128u - less) * 0x01010101u : 0u, turn = less ? 0x80808080u : 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) r.w[i] = (q[i] + add) ^ turn;
    return r;
}
DEV KScale any_scale(int f, u32 sc, f16x2 d) {
    const f32 x = (f32)d.x, y = (f32)d.y;
    KScale k;
    k.c0 = k.c1 = 0.0f;
    switch (f) {
        case A_Q4K: case A_Q5K: k.a0 = k.a1 = x * (f32)(sc & 255); k.c0 = k.c1 = y * (f32)(sc >> 8 & 255); break;
        case A_Q6K: case A_Q3K: k.a0 = x * (f32)(i32)(i8)sc; k.a1 = x * (f32)(i32)(i8)(sc >> 8); break;
        case A_Q2K: k.a0 = x * (f32)(sc & 15); k.c0 = y * (f32)(sc >> 4 & 15); k.a1 = x * (f32)(sc >> 8 & 15); k.c1 = y * (f32)(sc >> 12 & 15); break;
        case A_IQ3S: k.a0 = k.a1 = x * (f32)(sc & 255); break;
        case A_IQ4XS: k.a0 = k.a1 = x * (f32)(i32)(i8)sc; break;
        default: k.a0 = k.a1 = (f32)__builtin_bit_cast(f16, (u16)sc);
    }
    return k;
}
// ================================================================ code for one format
template <int F> struct AnyF { static constexpr int f = F; };
#define ANY_ONE(F) case F: run(AnyF<F>{}); break;
// Calls run(AnyF<f>) for a matrix' format f: the ten of any.rs, and with WIDE the two with 16 bits per number.
template <bool WIDE = false, class Run> DEV void any_pick(int f, Run run) {
    if constexpr (WIDE) {
        if (f == A_F16) { run(AnyF<A_F16>{}); return; }
        if (f == A_BF16) { run(AnyF<A_BF16>{}); return; }
    }
    switch (f) {
        ANY_ONE(A_Q40) ANY_ONE(A_Q50) ANY_ONE(A_Q80) ANY_ONE(A_Q2K) ANY_ONE(A_Q3K) ANY_ONE(A_Q5K) ANY_ONE(A_Q6K) ANY_ONE(A_IQ3S) ANY_ONE(A_IQ4XS)
        default: run(AnyF<A_Q4K>{});
    }
}
// Which BITS of `kq_codes` give q.
DEV constexpr int any_bits(int f) { return f == A_Q5K || f == A_Q50 ? 5 : f == A_Q6K ? 6 : f == A_Q80 ? 8 : f == A_IQ4XS ? 14 : 4; }
DEV constexpr int any_extra(int f) { return f == A_Q5K || f == A_Q50 ? 4 : f == A_Q6K ? 8 : f == A_Q80 ? 16 : 0; } // any_more as a constant
// Word i of the 32 weights' q, weights 4i .. 4i + 3. With Q8_0 a byte is the weight itself, signed.
template <int F> DEV u32 any_q(const u32x4& low, const u32x4& up, int i) { return kq_codes<any_bits(F)>(low[i & 3], F == A_Q80 ? up[i & 3] : up.x, up.y, i & 3, i > 3); }
DEV constexpr bool any_wide(int f) { return f == A_F16 || f == A_BF16; }
template <int F> DEV u32x4 any_ext(const u8* p) {
    if constexpr (any_extra(F) == 4) return {*(const u32*)p, 0, 0, 0};
    else if constexpr (any_extra(F) == 8) { const u32x2 v = *(const u32x2*)p; return {v.x, v.y, 0, 0}; }
    else if constexpr (any_extra(F) == 16) return *(const u32x4*)p;
    else return {0, 0, 0, 0};
}
template <int F> DEV KScale any_ks(u32 sc, f16x2 d) {
    KScale k;
    if constexpr (F == A_Q3K) { k.a0 = (f32)d.x * (f32)(i32)(i8)sc; k.a1 = (f32)d.x * (f32)(i32)(i8)(sc >> 8); k.c0 = 4.0f * k.a0; k.c1 = 4.0f * k.a1; }
    else if constexpr (F == A_Q2K) { const f32 x = (f32)d.x, y = (f32)d.y; k.a0 = x * (f32)(sc & 15); k.c0 = y * (f32)(sc >> 4 & 15); k.a1 = x * (f32)(sc >> 8 & 15); k.c1 = y * (f32)(sc >> 12 & 15); }
    else if constexpr (F == A_Q50) { k.a0 = k.a1 = (f32)__builtin_bit_cast(f16, (u16)sc); k.c0 = k.c1 = 16.0f * k.a0; }
    else return kq_scale<F == A_Q40 ? 40 : F == A_IQ3S ? 3 : any_bits(F)>(sc, d);
    return k;
}
// d: a block's two halves of q times x; xs: the sums of the x. The multiply-adds are written out: left to the compiler, which product is
// rounded on its own depends on how many tokens a kernel has, and a guessed token must get the bits it would get alone.
template <int F> DEV f32 any_sum(const f32 (&d)[2], const f32 (&xs)[2], const KScale& k) {
    if constexpr (F == A_Q80) return (d[0] + d[1]) * k.a0;
    else if constexpr (F == A_Q6K || F == A_Q3K) { constexpr f32 less = F == A_Q6K ? 32.0f : 4.0f; return __builtin_fmaf(__builtin_fmaf(-less, xs[0], d[0]), k.a0, __builtin_fmaf(-less, xs[1], d[1]) * k.a1); }
    else if constexpr (F == A_Q2K) return __builtin_fmaf(d[0], k.a0, d[1] * k.a1) - __builtin_fmaf(xs[0], k.c0, xs[1] * k.c1);
    else return __builtin_fmaf(d[0] + d[1], k.a0, -((xs[0] + xs[1]) * k.c0));
}
template <int F> DEV f32 any_num(u32 q, int byte) { return F == A_Q80 ? (f32)(i32)(i8)(q >> byte * 8) : (f32)(q >> byte * 8 & 255); }

// ================================================================ the matrix units' operands
// 32 weights as f16, each rounded once.
template <int F> DEV void any_fill(const u32x4& low, const u32x4& up, u32 sc, f16x2 sup, f16x8 (&e)[4]) {
    const KScale k = any_ks<F>(sc, sup);
    // the byte q below 0x64 is the f16 number 1024 + q; one multiply-add then gives the weight
    const f32 c0 = -(k.c0 + 1024.0f * k.a0), c1 = -(k.c1 + 1024.0f * k.a1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        u32 c = any_q<F>(low, up, j);
        if constexpr (F == A_Q80) c ^= 0x80808080u;        // weight + 128
        const f16x2 x = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)), y = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u));
        const f32 a = j < 4 ? k.a0 : k.a1, o = j < 4 ? c0 : c1;
        f16x8& d = e[j >> 1];
        const int i = (j & 1) * 4;
        d[i] = (f16)((f32)x.x * a + o); d[i + 1] = (f16)((f32)x.y * a + o); d[i + 2] = (f16)((f32)y.x * a + o); d[i + 3] = (f16)((f32)y.y * a + o);
    }
}
struct AnyM { const u8* w; int f; };
// Which rows a tile of `gemm` takes: rows r0 + r of the matrix a, which has `rows` rows of K columns. With TWO every 64 rows of the tile
// are 32 of a's and the same 32 of b's. TILES: the matrices lie in the experts' tiles, else row after row.
template <bool TWO, bool TILES> struct AnyRows {
    static constexpr bool wide = !TILES;                   // an expert that comes and goes never has 16 bits
    AnyM a, b; i64 rows; int K, r0;
    __attribute__((device, always_inline)) int f(int r) const { return TWO && (r >> 5 & 1) ? b.f : a.f; } // the same for all of a wave
    template <int F> __attribute__((device, always_inline)) void fill(int r, int c, f16x8 (&e)[4]) const {
        const i64 row = r0 + (TWO ? (r >> 6) * 32 + (r & 31) : r), n = rows * K;
        if (!TILES && row >= rows) return;
        const u8* w = TWO && (r >> 5 & 1) ? b.w : a.w;
        const i64 at = (TILES ? (row >> 8) * 256 * K + (c >> 6) * 256 * 64 + (row & 255) * 64 + (c & 63) : row * K + c) >> 5;
        if constexpr (any_wide(F)) {
            const u32x4* p = (const u32x4*)w + at * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const u32x4 v = p[j];
                if constexpr (F == A_F16) e[j] = __builtin_bit_cast(f16x8, v);
                else
#pragma unroll
                    for (int i = 0; i < 4; ++i) { e[j][i * 2] = (f16)as_f32(v[i] << 16); e[j][i * 2 + 1] = (f16)as_f32(v[i] & 0xFFFF0000u); }
            }
            return;
        } else {
        const u8* sc = w + n / 2; const u8* sup = sc + n / 16; const u8* ext = sup + n / 64;
        const u32x4 low = ((const u32x4*)w)[at];
        const u32 s = ((const u16*)sc)[at];
        const f16x2 d = ((const f16x2*)sup)[row * (K / 256) + (c >> 8)];
        any_fill<F>(low, any_ext<F>(ext + at * any_extra(F)), s, d, e);
        }
    }
};

// ================================================================ matrix times vector for the experts
// Tiles of 256 rows x 64 columns: 64 rows, one token. A wave reads whole pieces of its tiles, NW waves share the K columns. ROWS blocks
// of 16 rows from row r0 on: all of a's, or with TWO the first half a's and the others the same rows of b. Both have N weights.
template <int F, int R0, int C, i64 N> DEV void any_more_of(const u8* w, int at, u32x4 (&up)[4], u32 (&sc)[4]) {
    const u8* s = w + N / 2; const u8* ext = s + N / 16 + N / 64;
#pragma unroll
    for (int r = 0; r < C; ++r) { sc[R0 + r] = ((const u16*)s)[at + r * 32]; up[R0 + r] = any_ext<F>(ext + (i64)(at + r * 32) * any_extra(F)); }
}
template <int F, int R0, int C> DEV void any_add(const u32x4 (&v)[4], const u32x4 (&up)[4], const u32 (&sc)[4], const f16x2 (&sup)[4], const f32x4 (&xv)[8], const f32 (&xs)[2], f32 (&acc)[4]) {
#pragma unroll
    for (int r = R0; r < R0 + C; ++r) {
        f32 d[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const u32 q = any_q<F>(v[r], up[r], i);
            f32& s = d[i >> 2];
            s += any_num<F>(q, 0) * xv[i].x; s += any_num<F>(q, 1) * xv[i].y; s += any_num<F>(q, 2) * xv[i].z; s += any_num<F>(q, 3) * xv[i].w;
        }
        acc[r] += any_sum<F>(d, xs, any_ks<F>(sc[r], sup[r]));
    }
}
template <int FA, int FB, int K, int NW, i64 N, int ROWS, bool TWO> DEV void tile_rows(const u8* a, const u8* b, const f32* x, int r0, int first, f32 (&part)[NW][64]) {
    constexpr int STEPS = K / 64 / NW, PER = TWO ? ROWS / 2 : ROWS;
    static_assert(STEPS * 64 <= 256);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f16x2 sup[4]; f32 acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < ROWS; ++r) sup[r] = ((const f16x2*)((r < PER ? a : b) + N / 2 + N / 16))[(r0 + r % PER * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int at = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4], up[4]; u32 sc[4]; f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) v[r] = ((const u32x4*)(r < PER ? a : b))[at + r % PER * 32];
        any_more_of<FA, 0, PER, N>(a, at, up, sc);
        if constexpr (TWO) any_more_of<FB, PER, PER, N>(b, at, up, sc);
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        f32 xs[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
        any_add<FA, 0, PER>(v, up, sc, sup, xv, xs, acc);
        if constexpr (TWO) any_add<FB, PER, PER>(v, up, sc, sup, xv, xs, acc);
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][(first + r) * 16 + row] = v; }
}
// Gate and up of one format are read side by side, and so are the pairs below, which are all that a hundred files had. Any other pair:
// one after the other, with the same results.
#define ANY_PAIRS(M) M(A_Q6K, A_Q80) M(A_Q4K, A_Q6K) M(A_Q5K, A_Q80) M(A_Q4K, A_Q5K) M(A_IQ4XS, A_Q5K)
#define ANY_TWO(A, B) case A | B << 5: tile_rows<A, B, K, NW, N, 4, true>(a.w, b.w, x, r0, 0, part); break;
// Then fin(sum) with the results sum(row).
template <int K, int NW, i64 N, bool TWO, class Fin> DEV void tile_any(AnyM a, AnyM b, const f32* x, int r0, Fin fin) {
    LDS f32 part[NW][64];
    if constexpr (!TWO) any_pick(a.f, [&](auto F) { tile_rows<decltype(F)::f, decltype(F)::f, K, NW, N, 4, false>(a.w, a.w, x, r0, 0, part); });
    else if (a.f == b.f) any_pick(a.f, [&](auto F) { tile_rows<decltype(F)::f, decltype(F)::f, K, NW, N, 4, true>(a.w, b.w, x, r0, 0, part); });
    else switch (a.f | b.f << 5) {
        ANY_PAIRS(ANY_TWO)
        default:
#pragma unroll 1
            for (int i = 0; i < 2; ++i) any_pick(i ? b.f : a.f, [&](auto F) { tile_rows<decltype(F)::f, decltype(F)::f, K, NW, N, 2, false>(i ? b.w : a.w, 0, x, r0, i * 2, part); });
    }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}

// As `mulv` in mulv.h, for matrices of `rows` rows that lie one after the other: rows from r0 on of a, or with TWO in the first half of
// the steps rows of a and in the second the same rows of b.
template <int T, int LPR, int NW, int RW, bool TWO, class Fin> DEV void mulv_any(const f32* x, int stride, AnyM a, AnyM b, i64 rows, i64 r0, Fin fin) {
    constexpr int PER = 32 / LPR, K = LPR * 32 * NW, HALF = TWO ? RW / 2 : RW;
    LDS f32 part[NW][RW * PER][T];
    const int l = tid(), lane = l & 31, wave = NW > 1 ? l >> 5 : 0, sub = lane & (LPR - 1), blk = wave * LPR + sub;
    f32 xr[T][32], xs[T][2];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = ((const f32x4*)(x + (i64)t * stride + blk * 32))[i];
            xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            xs[t][h] = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) xs[t][h] += xr[t][h * 16 + i];
        }
    const i64 n = rows * K;
#pragma unroll 1
    for (int p = 0; p < (TWO ? 2 : 1); ++p) {
        const u8* w = p ? b.w : a.w;
        any_pick<true>(p ? b.f : a.f, [&](auto F_) {
            constexpr int F = decltype(F_)::f;
#pragma unroll 1
            for (int r = 0; r < HALF; ++r) {
                const int q = r * PER + lane / LPR;
                const i64 row = r0 + q, at = row * (K / 32) + blk;
                if constexpr (any_wide(F)) {
                    const u32x4* wp = (const u32x4*)w + at * 4;
                    u32x4 u[4]; f32 acc[T];
#pragma unroll
                    for (int i = 0; i < 4; ++i) u[i] = wp[i];
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        acc[t] = 0;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            const u32 v = u[i >> 2][i & 3];
                            const f16x2 h = __builtin_bit_cast(f16x2, v);
                            acc[t] += (F == A_F16 ? (f32)h.x : as_f32(v << 16)) * xr[t][i * 2]; acc[t] += (F == A_F16 ? (f32)h.y : as_f32(v & 0xFFFF0000u)) * xr[t][i * 2 + 1];
                        }
                    }
#pragma unroll
                    for (int t = 0; t < T; ++t) { const f32 v = lane_sum<LPR>(acc[t]); if (sub == 0) part[wave][p * HALF * PER + q][t] = v; }
                } else {
                const u8* sc = w + n / 2; const u8* sup = sc + n / 16; const u8* ext = sup + n / 64;
                const u32x4 low = ((const u32x4*)w)[at], up = any_ext<F>(ext + at * any_extra(F));
                const KScale k = any_ks<F>(((const u16*)sc)[at], ((const f16x2*)sup)[row * (K / 256) + (blk >> 3)]);
                f32 d[T][2];
#pragma unroll
                for (int t = 0; t < T; ++t) d[t][0] = d[t][1] = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const u32 c = any_q<F>(low, up, i);
                    const f32 q0 = any_num<F>(c, 0), q1 = any_num<F>(c, 1), q2 = any_num<F>(c, 2), q3 = any_num<F>(c, 3);
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        const f32* xb = xr[t] + i * 4;
                        f32& s = d[t][i >> 2];
                        s += q0 * xb[0]; s += q1 * xb[1]; s += q2 * xb[2]; s += q3 * xb[3];
                    }
                }
#pragma unroll
                for (int t = 0; t < T; ++t) { const f32 v = lane_sum<LPR>(any_sum<F>(d[t], xs[t], k)); if (sub == 0) part[wave][p * HALF * PER + q][t] = v; }
                }
            }
        });
    }
    barrier();
    fin([&](int q, int t) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][q][t];
        return v;
    });
}

// ================================================================ words and tables: the format is looked up for every block
// Block b of row r of a matrix with `rows` rows of K columns, one after the other.
DEV AnyAt any_row(const u8* w, int f, i64 rows, i64 K, i64 r, int b) { return any_at(w, f, rows * K, r * (K / 32) + b, r * (K / 256) + (b >> 3)); }

// Block b of a word, 2048 numbers each. The table lies like a matrix, or as in the file if that has 16 bits per number. It begins on a
// page; the format is in the lower bits of its address.
struct AnyWord { f32 v[32]; };
DEV AnyWord any_word(const u8* table, u32 id, int b, i64 words, i64 K) {
    const int f = (int)((u64)table & 4095);
    const u8* w = table - f;
    AnyWord r;
    if (f == A_BF16 || f == A_F16) {
        const u32x4* p = (const u32x4*)(w + ((i64)id * K + b * 32) * 2);
        u32x4 u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = p[i];
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const u32 two = u[i >> 2][i & 3];
            const f16x2 h = __builtin_bit_cast(f16x2, two);
            r.v[i * 2] = f == A_F16 ? (f32)h.x : as_f32(two << 16);
            r.v[i * 2 + 1] = f == A_F16 ? (f32)h.y : as_f32(two & 0xFFFF0000u);
        }
        return r;
    }
    const AnyAt at = any_row(w, f, words, K, id, b);
    const AnyV v = any_v(f, *at.low, any_upper(at.ext, f));
    const KScale k = any_scale(f, *at.sc, *at.sup);
#pragma unroll
    for (int i = 0; i < 32; ++i) r.v[i] = (i < 16 ? k.a0 : k.a1) * (f32)(i32)(i8)(v.w[i >> 2] >> (i & 3) * 8) - (i < 16 ? k.c0 : k.c1);
    return r;
}

// Four numbers from number i on (a multiple of 4) of a row of an n-gram table as it is in the file.
DEV f32x4 any_table(const u8* row, int f, int i) {
    f32x4 r;
    if (f == A_BF16 || f == A_F16) {
        const u16* p = (const u16*)row + i;
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = f == A_F16 ? (f32)__builtin_bit_cast(f16, p[j]) : as_f32((u32)p[j] << 16);
        return r;
    }
    const int size = f == A_Q80 ? 34 : f == A_Q41 ? 20 : f == A_Q50 ? 22 : f == A_Q51 ? 24 : 18, b = i & 31;
    const u8* blk = row + (i >> 5) * size;
    const u16* half = (const u16*)blk;
    const f32 d = (f32)__builtin_bit_cast(f16, half[0]);
    if (f == A_Q80) {
#pragma unroll
        for (int j = 0; j < 4; ++j) r[j] = (f32)(i32)(i8)blk[2 + b + j] * d;
        return r;
    }
    // 4 bits each: byte j has numbers j and j + 16. Before them a second f16, or the fifth bits, or both
    const bool add = f == A_Q41 || f == A_Q51, five = f == A_Q50 || f == A_Q51;
    const u16* low = half + (size - 16) / 2 + ((b & 15) >> 1);
    const u32 q = ((u32)low[0] | (u32)low[1] << 16) >> (b >> 4) * 4 & 0x0F0F0F0Fu;
    const f32 m = add ? (f32)__builtin_bit_cast(f16, half[1]) : 0.0f;
    const u32 high = five ? (u32)half[add ? 2 : 1] | (u32)half[add ? 3 : 2] << 16 : 0u;
    const u32 steps = f == A_IQ4NL ? any_steps(q) : 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const i32 v = (i32)(q >> j * 8 & 255) + (i32)((high >> (b + j) & 1) << 4);
        r[j] = f == A_IQ4NL ? (f32)(i32)(i8)(steps >> j * 8) * d : add ? (f32)v * d + m : (f32)(v - (five ? 16 : 8)) * d;
    }
    return r;
}
