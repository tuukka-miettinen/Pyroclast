// Working on 16 x 16 tiles of FP32 data with the matrix units: who holds what, and FP32 numbers as two f16.
#pragma once
#include "prelude.h"

// Lane layout of the matrix units (prelude.h): operand lane n holds row n % 16, columns fa_col(n, j); result lane n,
// component i is [row fa_row(n, i)][column n % 16].
#if RDNA4
#define FA_OP 8
DEV int fa_col(int n, int j) { return 8 * (n >> 4) + j; }
DEV int fa_row(int n, int i) { return 8 * (n >> 4) + i; }
#else
#define FA_OP 16
DEV int fa_col(int n, int j) { return j; }
DEV int fa_row(int n, int i) { return 2 * i + (n >> 4); }
#endif
// Element fa_row(n, i) of an operand lane n holds. A shift: indexing by the lane's half becomes 15 comparisons per element.
DEV f16 fa_own(Operand v, int i) {
#if RDNA4
    return v[i];
#else
    struct W { u32 w[8]; };
    return __builtin_bit_cast(f16, (u16)(__builtin_bit_cast(W, v).w[i] >> (tid() & 16)));
#endif
}
DEV f32 two_pow(int e) { return as_f32((u32)(e + 127) << 23); }   // e in -126..127
// Result order -> operand order: lane n holds [row fa_row(n, i)][column n % 16] and gets row n % 16 of the transposed matrix.
DEV Operand turned(f16x8 v) {
#if RDNA4
    return v;
#else
    const u32x4 o = __builtin_bit_cast(u32x4, v);
    const bool up = (tid() & 16) != 0;
    const u32 even = up ? 0x01000504u : 0x05040100u, odd = up ? 0x03020706u : 0x07060302u;   // low halves of both, high halves of both
    u32 w[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) { const u32 p = swap16(o[i]); w[2 * i] = __builtin_amdgcn_perm(p, o[i], even); w[2 * i + 1] = __builtin_amdgcn_perm(p, o[i], odd); }
    return __builtin_bit_cast(Operand, w);
#endif
}
DEV void halves(f32x8 v, Operand& hi, Operand& lo) {
    f16x8 a, b;
#pragma unroll
    for (int i = 0; i < 8; ++i) { a[i] = (f16)v[i]; b[i] = (f16)(v[i] - (f32)a[i]); }
    hi = turned(a); lo = turned(b);
}
