// Weight formats and matrix times vector, for decode.
#pragma once
#include "prelude.h"

DEV f32 silu(f32 x) { return x / (1.0f + __ocml_exp_f32(-x)); }
DEV f32 sigmoid(f32 x) { return 1.0f / (1.0f + __ocml_exp_f32(-x)); }
DEV f32 softplus(f32 x) { return x <= 20.0f ? __ocml_log1p_f32(__ocml_exp_f32(x)) : x; }
DEV f32 rsqrt(f32 x) { return 1.0f / __builtin_sqrtf(x); }
#ifdef CLAMP
DEV f32 act(f32 x) {                                       // clamped squared ReLU
    if (!(x > 0.0f)) return 0.0f;
    const f32 c = CLAMP * __ocml_tanh_f32(x * (1.0f / CLAMP));
    return c * c;
}
#else
DEV f32 act(f32 x) { return x; }
#endif

// ================================================================ weight formats
enum { Q8, MX4, F16P, BF16P, Q8T, MX4C, K6, K4T, K5T, K6T, NV4T, I3T, I4T, KR4, KR5, XR4, IQ8T, IQ4T, IQ4XT, K8T, K40T, BFW, RAW0, RAW1, RAW2, K51T, ANYT, ANYP, ANYC }; // Q8T: Q8 stored in the tiles that `gemm` reads, see there; MX4C: MXFP4 by columns, NemoChonk's second expert matrix; K*, XR4, NV4T, IQ*: see below

// The K formats of 4-bit files, 4 to 6 bits per weight (see src/qwen4/kq.rs): the low four bits of 32 weights in 16 bytes, byte j
// holding weights j and j + 16; two bytes per 32 weights to scale them; two f16 per 256 weights of a row; the upper bits.
// Word i of the low bits has weights 4i .. 4i + 3 (`second`: 16 more); a byte of the result is one weight's whole number q.
// Two formats of 3-bit files lie the same way, without upper bits: BITS 3 (IQ3_S: q = (v + 15) / 2 of the odd numbers v from -15 to 15)
// and BITS 14 (IQ4_XS: 4 bits pick one of 16 numbers; q is that number + 128).
// So do two formats of files with mixed experts, whose two bytes per 32 weights are one f16: BITS 8 (Q8_0: a signed byte, its upper four
// bits apart like the lower ones; e0 is word i of them) and BITS 40 (Q4_0: q - 8).
template <int BITS> DEV u32 kq_codes(u32 low, u32 e0, u32 e1, int i, bool second) {
    u32 q = (second ? low >> 4 : low) & 0x0F0F0F0Fu;
    if constexpr (BITS == 14) {
        const u32 c = q & 0x07070707u, top = q >> 3 & 0x01010101u, m = (top << 8) - top;
        return (__builtin_amdgcn_perm(0xF1D9C5B5u, 0xA6998D81u, c) & m) | (__builtin_amdgcn_perm(0x766A5D4Fu, 0x3F2D1801u, c) & ~m);
    }
    if constexpr (BITS == 8) q |= ((second ? e0 >> 4 : e0) & 0x0F0F0F0Fu) << 4;
    if constexpr (BITS == 5 || BITS == 6 || BITS == 51) q |= (e0 >> (second ? 4 + i : i) & 0x01010101u) << 4;
    if constexpr (BITS == 6) q |= (e1 >> (second ? 4 + i : i) & 0x01010101u) << 5;
    return q;
}
// weight = a * q - c, for the first and for the second 16 of a block.
struct KScale { f32 a0, a1, c0, c1; };
template <int BITS, class Two> DEV KScale kq_scale(u32 sc, Two d) {
    KScale k;
    if constexpr (BITS == 6) { k.a0 = (f32)d.x * (f32)(i32)(i8)sc; k.a1 = (f32)d.x * (f32)(i32)(i8)(sc >> 8); k.c0 = 32.0f * k.a0; k.c1 = 32.0f * k.a1; }
    else if constexpr (BITS == 3) { const f32 a = (f32)d.x * (f32)(sc & 255); k.a0 = k.a1 = 2.0f * a; k.c0 = k.c1 = 15.0f * a; }
    else if constexpr (BITS == 8 || BITS == 40) { k.a0 = k.a1 = (f32)__builtin_bit_cast(f16, (u16)sc); k.c0 = k.c1 = (BITS == 8 ? 128.0f : 8.0f) * k.a0; }
    else if constexpr (BITS == 51) { k.a0 = k.a1 = (f32)__builtin_bit_cast(f16, (u16)sc); k.c0 = k.c1 = -(f32)d.x; }
    else if constexpr (BITS == 14) { k.a0 = k.a1 = (f32)d.x * (f32)(i32)(i8)sc; k.c0 = k.c1 = 128.0f * k.a0; }
    else { k.a0 = k.a1 = (f32)d.x * (f32)(sc & 255); k.c0 = k.c1 = (f32)d.y * (f32)(sc >> 8 & 255); }
    return k;
}
// The parts of a matrix of n weights.
struct KParts { const u8* low; const u16* sc; const u8* sup; const u32* ext; };
DEV KParts kq_parts(const u8* w, i64 n) { return {w, (const u16*)(w + n / 2), w + n / 2 + n / 16, (const u32*)(w + n / 2 + n / 16 + n / 64)}; }
// BITS 51 (Q5_1): 5 bits as in Q5_K, but every 32 weights have an f16 to scale them and, in `sup`, an f16 to add.
DEV KParts q51_parts(const u8* w, i64 n) { return {w, (const u16*)(w + n / 2), w + n / 2 + n / 16, (const u32*)(w + n / 2 + n / 8)}; }
// KR4, KR5: Q4_K and Q5_K with their rows one after the other, as K6 is for the output head. XR4: IQ4_XS the same way (BITS 14).

// MXFP4 block: 16 bytes, byte j = element j (low nibble) and element j + 16 (high nibble).
// 2*|value| as f16 has a zero low byte for all 8 codes, so one v_perm looks up four weights.
DEV u32 mx_hi(u32 codes, u32 signs) {
    return __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, codes & 0x07070707u) | (signs & 0x80808080u);
}
typedef f16 f16x2 __attribute__((ext_vector_type(2)));
DEV f16x2 pair_lo(u32 h) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, h, 0x010C000Cu)); }
DEV f16x2 pair_hi(u32 h) { return __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0u, h, 0x030C020Cu)); }
DEV f32 e8m0(u8 e) { return as_f32((u32)e << 23); }        // 2^(e-127); e = 0 reads as 0
// NVFP4 (see src/qwen4/nv.rs), in tiles: blocks like MXFP4's, but each half of a block has its own scale, two bytes per block
// behind all the weights. Half of such a scale: 4 bits of exponent, 3 of mantissa.
DEV f32 ue4m3(u32 c) { return c < 8 ? (f32)c * (1.0f / 1024.0f) : as_f32((c << 20) + 0x3B800000u); }
#ifdef IQ
// The i-quants of files with 2 to 3 bits per weight (see src/qwen4/iq.rs), in tiles. 32 weights are 8 bytes of indices, 4 bytes of
// signs and 2 bytes with their scales; 256 weights of a row share one f32. An index picks the sizes of 8 weights (FORM 0: four
// u16) or of 4 (FORM 1 and 2: eight bytes, their ninth bits behind the scales) from a codebook: grids.h, which build.rs writes
// from src/qwen4/grids.rs, has 2 or 3 bits per weight there, and the few sizes there are come from a register.
#include "grids.h"
// Four numbers of 2 bits, or two of 3 bits, to a byte each. Shifts and ors: a product would carry from one copy into the next.
DEV u32 iq_two(u32 e) { return (e | e << 6 | e << 12 | e << 18) & 0x03030303u; }
DEV u32 iq_three(u32 e) { return (e | e << 5) & 0x0707u; }
// The 32 weights of a block as bytes with their signs: word j has weights 4j .. 4j + 3.
struct IqBlock { u32 w[8]; };
template <int FORM> DEV IqBlock iq_bytes(u32x2 idx, u32 sgn, u32 meta) {
    IqBlock r;
    if constexpr (FORM == 0) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            u32 i = idx[g >> 1] >> (g & 1) * 16 & 0xFFFFu;
            // IQ1_M's codebook follows the others: three sizes, -1, 0 and 1, plus an eighth or (the indices after it) minus an eighth
            const bool one = i >= GRID2_ONE, minus = i >= GRID2_ONE + 2048u;
            if (minus) i -= 2048u;
            const u32 e = GRID2[i];
            const u32 sizes = minus ? 0x0007FFF7u : one ? 0x000901F9u : 0x3C2B1908u;
            r.w[g * 2] = __builtin_amdgcn_perm(0u, sizes, iq_two(e & 255u));
            r.w[g * 2 + 1] = __builtin_amdgcn_perm(0u, sizes, iq_two(e >> 8));
        }
    } else {
        constexpr u32 base = FORM == 2 ? GRID3_X : 0u;
        constexpr u32 hi = FORM == 2 ? 0x3E342C24u : 0x0F0D0B09u, lo = FORM == 2 ? 0x1C140C04u : 0x07050301u;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const u32 e = GRID3[base + (idx[j >> 2] >> (j & 3) * 8 & 255u) + (meta >> (8 + j) & 1u) * 256u];
            r.w[j] = __builtin_amdgcn_perm(hi, lo, iq_three(e & 63u) | iq_three(e >> 6) << 16);
        }
    }
    // minus where the bit of the sign is set. No size is 0, so nothing is carried from byte to byte
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const u32 one = ((sgn >> j * 4 & 15u) * 0x00204081u) & 0x01010101u;
        r.w[j] = (r.w[j] ^ one * 255u) + one;
    }
    return r;
}
// What the first and the second 16 weights of a block are multiplied by, besides their f32.
DEV f32 iq_scale(u32 meta, int half) { return (f32)(2 * (meta >> half * 4 & 15u) + 1); }
// The parts of a matrix of n weights.
struct IqParts { const u32x2* idx; const u32* sgn; const u16* meta; const f32* unit; };
DEV IqParts iq_parts(const u8* w, i64 n) { return {(const u32x2*)w, (const u32*)(w + n / 4), (const u16*)(w + n / 4 + n / 8), (const f32*)(w + n / 4 + n / 8 + n / 16)}; }
#endif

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
