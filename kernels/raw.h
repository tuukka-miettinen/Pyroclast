// Weights in 1.75 to 2.3 bits as llama.cpp's files have them (IQ1_M, IQ2_XXS, IQ2_XS), read as they are: blocks of 256 weights that begin at
// any even address. FORM 0: IQ1_M (56 bytes), 1: IQ2_XXS (66), 2: IQ2_XS (74). Only whole words at their own addresses are read.
#pragma once
#include "gemv.h"

DEV constexpr int raw_bytes(int form) { return form == 0 ? 56 : form == 1 ? 66 : 74; }
template <int N> DEV void raw_words(const u8* p, u32 (&w)[N]) {
    const u64 at = (u64)p;
    const u32* q = (const u32*)(at & ~3ull);
    u32 v[N + 1];
#pragma unroll
    for (int i = 0; i <= N; ++i) v[i] = q[i];
#pragma unroll
    for (int i = 0; i < N; ++i) {
#if RDNA2
        // Clang 21 crashes lowering alignbyte on gfx1030–1032. These blocks start on even bytes.
        w[i] = (at & 2u) ? (v[i] >> 16) | (v[i + 1] << 16) : v[i];
#else
        w[i] = __builtin_amdgcn_alignbyte(v[i + 1], v[i], (u32)at & 3u);
#endif
    }
}
DEV u32 even_sign(u32 s) { return s | (__builtin_popcount(s) & 1u) << 7; }   // the eighth sign makes the number of negative weights even
// Weights 32c .. 32c + 31 of the block at p as signed bytes, and what the first and the second 16 are multiplied by.
struct Raw { IqBlock g; f32 s[2]; };
template <int FORM> DEV Raw raw_block(const u8* p, int c) {
    Raw r;
    u32x2 idx; u32 sgn = 0;
    if constexpr (FORM == 1) {
        u32 w[2];
        const f32 d = (f32) * (const f16*)p * 0.125f;
        raw_words(p + 2 + c * 8, w);
        idx.x = (w[0] & 255u) | (w[0] << 8 & 0xFF0000u);
        idx.y = (w[0] >> 16 & 255u) | (w[0] >> 8 & 0xFF0000u);
#pragma unroll
        for (int i = 0; i < 4; ++i) sgn |= even_sign(w[1] >> i * 7 & 127u) << i * 8;
        r.s[0] = r.s[1] = d * (f32)(2u * (w[1] >> 28) + 1u);
    } else if constexpr (FORM == 2) {
        u32 w[2];
        const f32 d = (f32) * (const f16*)p * 0.125f;
        const u32 s = p[66 + c];
        raw_words(p + 2 + c * 8, w);
        idx.x = (w[0] & 0x01FF01FFu) + 0x01000100u;
        idx.y = (w[1] & 0x01FF01FFu) + 0x01000100u;
#pragma unroll
        for (int i = 0; i < 4; ++i) sgn |= even_sign(w[i >> 1] >> ((i & 1) * 16 + 9) & 127u) << i * 8;
        r.s[0] = d * (f32)(2u * (s & 15u) + 1u);
        r.s[1] = d * (f32)(2u * (s >> 4) + 1u);
    } else {
        // the whole block begins at a multiple of 8 of its matrix, and so do its parts
        const u32 lo = *(const u32*)(p + c * 4), hi = *(const u16*)(p + 32 + c * 2);
        const u32x2 v = *(const u32x2*)(p + 48);
        const u32 u = (v.x >> 12 & 0xFu) | (v.x >> 24 & 0xF0u) | (v.y >> 4 & 0xF00u) | (v.y >> 16 & 0xF000u);
        const u32 s = (c >> 1 & 1 ? (c >> 2 ? v.y : v.x) >> 16 : (c >> 2 ? v.y : v.x)) >> (c & 1) * 6;
        const f32 d = (f32)__builtin_bit_cast(f16, (u16)u) * 0.125f;
        idx.x = ((lo & 255u) | (lo << 8 & 0xFF0000u) | (hi & 15u) << 8 | (hi >> 4 & 15u) << 24) + GRID2_ONE * 0x10001u;
        idx.y = ((lo >> 16 & 255u) | (lo >> 8 & 0xFF0000u) | (hi >> 8 & 15u) << 8 | (hi >> 12 & 15u) << 24) + GRID2_ONE * 0x10001u;
        r.s[0] = d * (f32)(2u * (s & 7u) + 1u);
        r.s[1] = d * (f32)(2u * (s >> 3 & 7u) + 1u);
    }
    r.g = iq_bytes<0>(idx, sgn, 0);
    return r;
}
