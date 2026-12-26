// Keys and values with fewer bits, for the layers of Muse that see the whole chat (--kv int8, k6v4, q4_0; src/muse/kvq.rs has the same
// in Rust, and the tests). Not exact: what the f16 KV would hold is rounded once more.
//   Before they are rounded, the 128 elements of a head are turned by a Hadamard matrix, which spreads a large one over all. Queries are
//   turned like keys, which leaves their products as they are; the result is turned back once, after the sum over the values.
//   32 elements share a scale d, an f16 with so few leading bits that every q d is exactly an f16. Decode and prompts, with and without
//   blocks in RAM, thus work on the same numbers, and the matrix units get them as they do the f16 KV's.
// A code is q + bias, `B` bits. One head of a key: 16 elements after another in 2 B bytes, then its 4 scales.
//   8 bits: a byte each. 4 bits: two u32, byte j of the first with elements j and j + 4 (upper half), of the second with 8 + j and 12 + j.
//   6 bits: the lower four bits like that, then a u32 with the upper two: byte j has those of elements j, 4 + j, 8 + j, 12 + j.
// One head of the values of four positions: 8 bits [element][position], 4 bits [8 elements][byte j][position], then [scale][position].
#pragma once
enum { KV_F16 = 0, KV_I8 = 1, KV_K6V4 = 2, KV_Q4 = 3 };
template <int KV> constexpr int K_BITS = KV == KV_I8 ? 8 : KV == KV_K6V4 ? 6 : 4;
template <int KV> constexpr int V_BITS = KV == KV_I8 ? 8 : 4;
template <int B> constexpr int KQ_CODES = HD * B / 8;      // bytes of a head's codes
template <int B> constexpr int KQ_REC = KQ_CODES<B> + HD / 32 * 2;
template <int B> constexpr int KQ_BIAS = 1 << (B - 1);

// ---------------------------------------------------------------- reading
template <int KV> DEV const u8* qk_rec(const void* k, u32 slot, int head) { return (const u8*)k + ((u64)slot * KEYH + head) * KQ_REC<K_BITS<KV>>; }
template <int KV> DEV const u8* qv_rec(const void* v, u32 slot, int head) { return (const u8*)v + ((u64)(slot >> 2) * KEYH + head) * (4 * KQ_REC<V_BITS<KV>>); }
// Under the high byte 0x64 a byte b is the f16 1024 + b: two moves of bytes and a subtraction give four whole numbers.
DEV u32x2 kq_wide(u32 c) { return (u32x2){__builtin_amdgcn_perm(0x64646464u, c, 0x04010400u), __builtin_amdgcn_perm(0x64646464u, c, 0x04030402u)}; }
#if RDNA4
template <int B> constexpr int KQ_WORDS = B == 4 ? 1 : 2;  // that a lane reads for its columns of an operand
#else
template <int B> constexpr int KQ_WORDS = B / 2;
#endif
template <int B> DEV void kq_fetch(const u8* rec, int seg, int half, u32* w) {
    const u32* p = (const u32*)(rec + seg * 2 * B);
#if RDNA4
    if constexpr (B == 8) { w[0] = p[2 * half]; w[1] = p[2 * half + 1]; }
    else { w[0] = p[half]; if constexpr (B == 6) w[1] = p[2]; }
#else
#pragma unroll
    for (int i = 0; i < B / 2; ++i) w[i] = p[i];
#endif
}
template <int B> DEV f16 kq_scale(const u8* rec, int seg) { return ((const f16*)(rec + KQ_CODES<B>))[seg >> 1]; }
template <int B> DEV Operand kq_operand(const u32* w, int half, f16 d) {
    constexpr u32 LOW = 0x0F0F0F0Fu, TOP = 0x30303030u;
    u32 c[FA_OP / 4];
#if RDNA4
    if constexpr (B == 8) { c[0] = w[0]; c[1] = w[1]; }
    else {
        c[0] = w[0] & LOW; c[1] = w[0] >> 4 & LOW;
        if constexpr (B == 6) { const u32 up = half ? w[1] >> 4 : w[1]; c[0] |= up << 4 & TOP; c[1] |= up << 2 & TOP; }
    }
#else
    if constexpr (B == 8) { c[0] = w[0]; c[1] = w[1]; c[2] = w[2]; c[3] = w[3]; }
    else {
        c[0] = w[0] & LOW; c[1] = w[0] >> 4 & LOW; c[2] = w[1] & LOW; c[3] = w[1] >> 4 & LOW;
        if constexpr (B == 6) { c[0] |= w[2] << 4 & TOP; c[1] |= w[2] << 2 & TOP; c[2] |= w[2] & TOP; c[3] |= w[2] >> 2 & TOP; }
    }
#endif
    u32x2 h[FA_OP / 4];
#pragma unroll
    for (int i = 0; i < FA_OP / 4; ++i) h[i] = kq_wide(c[i]);
    return (__builtin_bit_cast(Operand, h) - (f16)(1024 + KQ_BIAS<B>)) * d;
}
// Element e of one head of a group's values, at its four positions: the word it is in, and what it stands for.
template <int B> DEV u32 kq_vword(const u8* rec, int e) {
    if constexpr (B == 8) return ((const u32*)rec)[e];
    else return ((const u32*)rec)[(e >> 3) * 4 + (e & 3)];
}
template <int B> DEV f16x4 kq_vscales(const u8* rec, int e) { return ((const f16x4*)(rec + 4 * KQ_CODES<B>))[e >> 5]; }
template <int B> DEV f16x4 kq_four(u32 w, int e, f16x4 d) {
    if constexpr (B == 4) w = w >> (e & 4) & 0x0F0F0F0Fu;
    return (__builtin_bit_cast(f16x4, kq_wide(w)) - (f16)(1024 + KQ_BIAS<B>)) * d;
}
template <int KV> DEV f16x4 kq_values(const u8* rec, int e) { constexpr int B = V_BITS<KV>; return kq_four<B>(kq_vword<B>(rec, e), e, kq_vscales<B>(rec, e)); }

// ---------------------------------------------------------------- writing
// x: one of a head's 128 elements, one per thread, times the Hadamard matrix. In whole steps of +-1: the caller divides.
DEV f32 hadamard(f32 x, f32* lds) {
    const int l = tid(), n = l & 31, w = l >> 5;
    const auto step = [&](f32 other, int bit) { x = other + (n & bit ? -x : x); };
    step(as_f32(xmask<1>(as_u32(x))), 1); step(as_f32(xmask<2>(as_u32(x))), 2); step(as_f32(xmask<4>(as_u32(x))), 4);
    step(as_f32(xmask<8>(as_u32(x))), 8); step(as_f32(swap16(as_u32(x))), 16);
    barrier();
    lds[l] = x;
    barrier();
    const f32 a = lds[n], b = lds[32 + n], c = lds[64 + n], d = lds[96 + n];
    const f32 e = w & 1 ? a - b : a + b, f = w & 1 ? c - d : c + d;
    return w & 2 ? e - f : e + f;
}
DEV f32 wave_max(f32 v) {
    v = __builtin_fmaxf(v, as_f32(xmask<1>(as_u32(v)))); v = __builtin_fmaxf(v, as_f32(xmask<2>(as_u32(v)))); v = __builtin_fmaxf(v, as_f32(xmask<4>(as_u32(v))));
    v = __builtin_fmaxf(v, as_f32(xmask<8>(as_u32(v))));
    return __builtin_fmaxf(v, as_f32(swap16(as_u32(v))));
}
// The code of x, one of a wave's 32 elements, and their scale: of several, the one with the smallest sum of squared errors.
// The scale has 12 - B leading bits (8 at most): q d is an f16 then.
struct KqCode { u32 code; f16 scale; };
template <int B> DEV KqCode kq_code(f32 x) {
    constexpr int MOST = KQ_BIAS<B> - 1, DROP = 24 - (B == 8 ? 4 : B == 6 ? 6 : 8), TRIES = B == 8 ? 1 : B == 6 ? 6 : 12;
    x = x > 55000.0f ? 55000.0f : x < -55000.0f ? -55000.0f : x;
    const f32 top = wave_max(__builtin_fabsf(x)) / (f32)MOST;
    f32 best = 3.4e38f, scale = 0;
    int code = 0;
#pragma unroll 1
    for (int i = 0; i < TRIES; ++i) {
        const f32 want = top * (1.0f - 0.05f * (f32)i);
        const f32 d = (f32)(f16)as_f32((as_u32(want) + (1u << (DROP - 1))) & ~((1u << DROP) - 1u));
        int q = d > 0.0f ? (int)__builtin_rintf(x / d) : 0;
        q = q < -MOST - (B == 4) ? -MOST - (B == 4) : q > MOST ? MOST : q;
        const f32 off = x - (f32)q * d, err = lane_sum<32>(off * off);
        if (err < best) { best = err; scale = d; code = q; }
    }
    return {(u32)(code + KQ_BIAS<B>), (f16)scale};
}
template <int B> DEV void kq_put_key(u8* rec, int e, KqCode c) {
    const int seg = e >> 4, n = e & 15;
    if constexpr (B == 8) rec[e] = (u8)c.code;
    else {
        const u32 low = c.code & 15u, two = low | xmask<4>(low) << 4;
        if (!(n & 4)) rec[seg * 2 * B + (n >> 3) * 4 + (n & 3)] = (u8)two;
        if constexpr (B == 6) {
            u32 up = c.code >> 4 << (2 * (n >> 2));
            up |= xmask<4>(up); up |= xmask<8>(up);
            if (n < 4) rec[seg * 12 + 8 + n] = (u8)up;
        }
    }
    if ((e & 31) == 0) ((f16*)(rec + KQ_CODES<B>))[e >> 5] = c.scale;
}
template <int B> DEV void kq_put_value(u8* rec, int e, int p, KqCode c) {
    if constexpr (B == 8) rec[e * 4 + p] = (u8)c.code;
    else {
        const u32 two = c.code | xmask<4>(c.code) << 4;
        if (!(e & 4)) rec[((e >> 3) * 4 + (e & 3)) * 4 + p] = (u8)two;
    }
    if ((e & 31) == 0) ((f16*)(rec + 4 * KQ_CODES<B>))[(e >> 5) * 4 + p] = c.scale;
}
