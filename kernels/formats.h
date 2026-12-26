// Matrices in the formats of files in which every matrix may have another one (GSQ-RCO and other "dynamic" files of 2 to 6 bits per weight):
// how a block of 32 weights lies in memory, and its weights. For Muse Glimmer (mix.h, in tiles) and NemoChonk (row after row).
// A matrix lies in the tiles of the other formats: blocks of 32 weights, 128 rows side by side. It has up to four parts, each whole
// and in the same order: A and B with the weights, C with the scales of a block, and S with the f16 (or two) that 256 weights of a row
// share, 128 rows side by side too. What the parts hold:
//   nibbles     16 bytes, byte j with weights j and j + 16
//   bit pairs    8 bytes, byte b of word k with weights 16k + b, 16k + 4 + b, 16k + 8 + b, 16k + 12 + b
//   single bits  4 bytes, bit o of byte b with weight 4o + b
//   signs        4 bytes, set where a weight is negative: bit 15 - k for weight 2k, bit 31 - k for weight 2k + 1, so that a shift by k
//                brings the signs of a pair of f16 to their places. Of formats that make the number of negative weights among 8 even,
//                the eighth sign can be told from the others: its place (bits 28, 24, 20, 16) holds four bits of something else
#pragma once
#include "grids.h"
#include "grids16.h"

// The formats by their numbers in GGUF files. F_IQ1 is IQ1_M, which IQ1_S is turned into.
enum { F_Q8 = 8, F_Q2K = 10, F_Q3K = 11, F_Q4K = 12, F_Q5K = 13, F_Q6K = 14, F_IQ2XXS = 16, F_IQ2XS = 17, F_IQ3XXS = 18, F_IQ3S = 21, F_IQ2S = 22, F_IQ4XS = 23, F_IQ1 = 29, F_Q20 = 42 };
// Bytes of A, B and C per 32 weights, and of S per 256.
template <int F> constexpr int MIX_A = F == F_Q8 ? 32 : F == F_Q4K || F == F_Q5K || F == F_Q6K || F == F_IQ4XS ? 16 : F == F_IQ1 ? 4 : 8;
template <int F> constexpr int MIX_B = F == F_Q6K ? 8 : F == F_Q5K || F == F_Q3K || F == F_IQ3XXS || F == F_IQ3S ? 4 : F == F_IQ1 ? 2 : 0;
template <int F> constexpr int MIX_C = F == F_IQ2XXS || F == F_IQ3XXS ? 0 : F == F_IQ4XS || F == F_IQ2XS || F == F_IQ1 ? 1 : 2;
template <int F> constexpr int MIX_S = F == F_Q8 || F == F_Q20 ? 0 : F == F_Q2K || F == F_Q4K || F == F_Q5K ? 4 : 2;
// Has the second half of a block a scale of its own? Is something taken off every weight?
template <int F> constexpr bool MIX_TWO = F == F_Q2K || F == F_Q3K || F == F_Q6K || F == F_IQ2XS || F == F_IQ2S || F == F_IQ1;
template <int F> constexpr bool MIX_LOW = F == F_Q2K || F == F_Q4K || F == F_Q5K;

struct FormatMat { const u8* w; i32 rows, fmt; };             // rows in memory, a multiple of 128

// Addresses: what all lanes of a wave share goes into the scalar base, a lane adds 32 bits of its own. The memory instructions take both,
// so that a step costs no vector instruction for addresses.
template <class T> DEV T mix_at(const u8* base, u32 lane) { return *(const T*)(base + (u64)lane); }
DEV int same(int v) { return (int)__builtin_amdgcn_readfirstlane((u32)v); }   // for the compiler: the same in the whole wave
// A block as it lies in memory. `b`: number of the wave's first block in the tiles, `sup`: that of its 256 weights, `n`: weights of the
// matrix; a lane's row is `r` further.
struct MixRaw { u32 a[8], b[2], c, s; };
// HALF: only the weights 16 h + 8 half .. + 7 are wanted; of formats with whole bytes for them no others are fetched then.
template <int F, bool HALF> DEV void mix_load(MixRaw& o, const u8* w, i64 n, i64 b, i64 sup, u32 r, int half) {
    constexpr int A = MIX_A<F>, B = MIX_B<F>, C = MIX_C<F>, S = MIX_S<F>;
    n >>= 5;
    const u8 *pa = w + b * A, *pb = w + n * A + b * B, *pc = w + n * (A + B) + b * C, *ps = w + n * (A + B + C) + sup * S;
    if constexpr (HALF && A >= 16) { const u32x2 v = mix_at<u32x2>(pa, r * A + half * 8); o.a[0] = v.x; o.a[1] = v.y; }
    if constexpr (HALF && A == 32) { const u32x2 v = mix_at<u32x2>(pa + 16, r * A + half * 8); o.a[2] = v.x; o.a[3] = v.y; }
    if constexpr (!HALF && A >= 16) { const u32x4 v = mix_at<u32x4>(pa, r * A); o.a[0] = v.x; o.a[1] = v.y; o.a[2] = v.z; o.a[3] = v.w; }
    if constexpr (!HALF && A == 32) { const u32x4 v = mix_at<u32x4>(pa + 16, r * A); o.a[4] = v.x; o.a[5] = v.y; o.a[6] = v.z; o.a[7] = v.w; }
    if constexpr (A == 8) { const u32x2 v = mix_at<u32x2>(pa, r * A); o.a[0] = v.x; o.a[1] = v.y; }
    if constexpr (A == 4) o.a[0] = mix_at<u32>(pa, r * A);
    if constexpr (B == 8) { const u32x2 v = mix_at<u32x2>(pb, r * B); o.b[0] = v.x; o.b[1] = v.y; }
    if constexpr (B == 4) o.b[0] = mix_at<u32>(pb, r * B);
    if constexpr (B == 2) o.b[0] = mix_at<u16>(pb, r * B);
    if constexpr (C == 2) o.c = mix_at<u16>(pc, r * C);
    if constexpr (C == 1) o.c = mix_at<u8>(pc, r * C);
    if constexpr (S == 4) o.s = mix_at<u32>(ps, r * S);
    if constexpr (S == 2) o.s = mix_at<u16>(ps, r * S);
}

// weight = a * number - c, for each 16 of the block.
struct MixScale { f32 a[2], c[2]; u32 signs; };
DEV u32 less(u32 q, u32 by) { return ((q | 0x80808080u) - by * 0x01010101u) ^ 0x80808080u; }   // four numbers below 128, less `by`
DEV u32 spare_bits(u32 s) { return ((s >> 16 & 0x1111u) * 0x1248u) >> 12 & 15u; }               // bits 16, 20, 24, 28 side by side
DEV u32 all_signs(u32 s) { s &= 0xEEEEFFFFu; u32 x = s ^ s >> 16; x ^= x >> 2; x ^= x >> 1; return s | (x & 0x1111u) << 16; }
DEV u32 mix_two(u32 e) { return (e | e << 6 | e << 12 | e << 18) & 0x03030303u; }
DEV f32 half_of(u32 v) { return (f32)__builtin_bit_cast(f16, (u16)v); }
template <int F> DEV MixScale mix_scale(const MixRaw& r) {
    MixScale o;
    const f32 d = MIX_S<F> ? half_of(r.s) : half_of(r.c), u = 0.125f * d;
    auto scales = [&](f32 a0, f32 a1) { o.a[0] = a0; o.a[1] = a1; };
    auto odd = [&](u32 s) { return (f32)(2u * s + 1u); };
    o.c[0] = o.c[1] = 0; o.signs = 0;
    if constexpr (F == F_Q8 || F == F_Q20) scales(d, d);
    if constexpr (F == F_IQ4XS) { const f32 a = d * (f32)(i32)(i8)r.c; scales(a, a); }
    if constexpr (F == F_Q6K || F == F_Q3K) scales(d * (f32)(i32)(i8)r.c, d * (f32)(i32)(i8)(r.c >> 8));
    if constexpr (F == F_Q4K || F == F_Q5K) { const f32 a = d * (f32)(r.c & 255u); scales(a, a); o.c[0] = o.c[1] = half_of(r.s >> 16) * (f32)(r.c >> 8) - (F == F_Q4K ? 8.0f : 16.0f) * a; }
    if constexpr (F == F_Q2K) {
        const f32 low = half_of(r.s >> 16);
        scales(d * (f32)(r.c & 15u), d * (f32)(r.c >> 8 & 15u));
        o.c[0] = low * (f32)(r.c >> 4 & 15u); o.c[1] = low * (f32)(r.c >> 12);
    }
    if constexpr (F == F_IQ1) scales(u * odd(r.c & 7u), u * odd(r.c >> 3));
    if constexpr (F == F_IQ3S) { const f32 a = d * odd(r.c >> 8); scales(a, a); o.signs = r.b[0]; }
    if constexpr (F == F_IQ3XXS) { const f32 a = 0.25f * d * odd(spare_bits(r.b[0])); scales(a, a); o.signs = all_signs(r.b[0]); }
    if constexpr (F == F_IQ2XXS) { const f32 a = u * odd(spare_bits(r.a[1])); scales(a, a); o.signs = all_signs(r.a[1]); }
    if constexpr (F == F_IQ2XS) { scales(u * odd(r.c & 15u), u * odd(r.c >> 4)); o.signs = all_signs(r.a[1]); }
    if constexpr (F == F_IQ2S) { scales(u * odd(r.c >> 8 & 15u), u * odd(r.c >> 12)); o.signs = r.a[1]; }
    return o;
}
// Weights 16 h + 8 half .. + 7 of a block as whole numbers in f16, two by two. HALF: see `mix_load`.
// `books`: where the codebooks lie, that of the format alone (see `Book`) or all of them.
template <int F> constexpr u32 BOOK_AT = F == F_IQ3XXS ? GRID3_X * 8 : F == F_IQ2XS ? 256 * 16 : F == F_IQ2S ? 768 * 16 : F == F_IQ1 ? GRID2_ONE * 2 : 0;   // bytes
template <int F> constexpr u32 BOOK_SIZE = F == F_IQ3S || F == F_IQ2XXS || F == F_IQ1 ? 4096 : F == F_IQ3XXS ? 2048 : F == F_IQ2XS ? 8192 : F == F_IQ2S ? 16384 : 0;
template <int F> DEV const u8* all_books() { return F == F_IQ1 ? (const u8*)GRID2 : F == F_IQ3S || F == F_IQ3XXS ? (const u8*)MIX3 : (const u8*)MIX2; }
template <int F, bool HALF, class Books> DEV void mix_eight(const MixRaw& r, u32 signs, int h, int half, f16x2* w, const Books& books) {
    auto bytes = [&](int i, u32 q) {                       // four signed bytes: a byte below 0x64 is the f16 number 1024 + it
        const u32 c = q ^ 0x80808080u;
        w[i * 2] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04010400u)) - (f16)1152;
        w[i * 2 + 1] = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)) - (f16)1152;
    };
    if constexpr (F == F_Q8) {
#pragma unroll
        for (int i = 0; i < 2; ++i) bytes(i, r.a[HALF ? h * 2 + i : h * 4 + half * 2 + i]);
    } else if constexpr (F == F_Q4K || F == F_Q5K || F == F_Q6K || F == F_IQ4XS || F == F_Q2K || F == F_Q3K || F == F_Q20) {
        const u32 b0 = r.b[0] >> half * 2, b1 = r.b[1] >> half * 2, two = r.a[h] >> half * 4;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = h * 4 + i;                       // and 2 more in the second half: that shift is done above
            u32 q = F == F_Q2K || F == F_Q3K || F == F_Q20 ? two >> i * 2 & 0x03030303u : r.a[HALF ? i : half * 2 + i] >> h * 4 & 0x0F0F0F0Fu;
            if constexpr (F == F_IQ4XS) {
                const u32 k = q & 0x07070707u, top = q >> 3 & 0x01010101u, m = (top << 8) - top;
                q = (__builtin_amdgcn_perm(0x71594535u, 0x26190D01u, k) & m) | (__builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, k) & ~m);
            }
            if constexpr (F == F_Q4K) q = less(q, 8);
            if constexpr (F == F_Q5K) q = less(q | (b0 >> j & 0x01010101u) << 4, 16);
            if constexpr (F == F_Q6K) q = less(q | (b0 >> j & 0x01010101u) << 4 | (b1 >> j & 0x01010101u) << 5, 32);
            if constexpr (F == F_Q3K) q = less(q | (b0 >> j & 0x01010101u) << 2, 4);
            if constexpr (F == F_Q20) q = less(q, 1);
            bytes(i, q);
        }
    } else if constexpr (F == F_IQ1) {                     // -1, 0 or 1, times 8, plus or minus 1
        const u32 g = r.b[0] >> half * 4 >> h * 8, e = books.template at<u16>(((r.a[0] >> half * 8 >> h * 16 & 255u) + (g & 7u) * 256u) * 2), sizes = g & 8u ? 0x0007FFF7u : 0x000901F9u;
        bytes(0, __builtin_amdgcn_perm(0u, sizes, mix_two(e & 255u)));
        bytes(1, __builtin_amdgcn_perm(0u, sizes, mix_two(e >> 8)));
    } else {
        u32 sizes[4];
        if constexpr (F == F_IQ3XXS || F == F_IQ3S) {
            const u32 a = r.a[h] >> half * 16, more = r.c >> half * 2;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                u32 at = i ? a >> 5 & 0x7F8u : a << 3 & 0x7F8u;                                // 8 bytes for each 4 weights
                if constexpr (F == F_IQ3S) at |= (more >> (h * 4 + i) & 1u) << 11;
                const u32x2 e = books.template at<u32x2>(at);
                sizes[i * 2] = e.x; sizes[i * 2 + 1] = e.y;
            }
        } else {
            u32 at = r.a[0] >> half * 8 >> h * 16 & 255u;
            if constexpr (F == F_IQ2XS) at += (r.a[1] << half * 4 >> (28 - h * 8) & 1u) * 256u;
            if constexpr (F == F_IQ2S) at += (r.c >> half * 2 >> h * 4 & 3u) * 256u;
            const u32x4 e = books.template at<u32x4>(at * 16);
            sizes[0] = e.x; sizes[1] = e.y; sizes[2] = e.z; sizes[3] = e.w;
        }
        const u32 mine = signs << half * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = __builtin_bit_cast(f16x2, sizes[k] | (mine << (h * 8 + k) & 0x80008000u));
    }
}
template <int F> struct FarBook { template <class T> __attribute__((device, always_inline)) T at(u32 i) const { return mix_at<T>(all_books<F>() + BOOK_AT<F>, i); } };
template <int F> struct Mix { static constexpr int FMT = F; };
template <class Do> DEV void with_format(int fmt, Do f) {
    switch (fmt) {
        case F_Q8: f(Mix<F_Q8>()); break;
        case F_Q2K: f(Mix<F_Q2K>()); break;
        case F_Q3K: f(Mix<F_Q3K>()); break;
        case F_Q4K: f(Mix<F_Q4K>()); break;
        case F_Q5K: f(Mix<F_Q5K>()); break;
        case F_Q6K: f(Mix<F_Q6K>()); break;
        case F_IQ2XXS: f(Mix<F_IQ2XXS>()); break;
        case F_IQ2XS: f(Mix<F_IQ2XS>()); break;
        case F_IQ3XXS: f(Mix<F_IQ3XXS>()); break;
        case F_IQ3S: f(Mix<F_IQ3S>()); break;
        case F_IQ2S: f(Mix<F_IQ2S>()); break;
        case F_IQ4XS: f(Mix<F_IQ4XS>()); break;
        case F_IQ1: f(Mix<F_IQ1>()); break;
        case F_Q20: f(Mix<F_Q20>()); break;
        default: break;
    }
}

