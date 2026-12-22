// The DFlash 2 draft model of Muse Glimmer: guesses the next 15 tokens at once. Included by muse.cpp, whose parts it uses.
//
// It looks at what the big model had in mind at five of its blocks (`tap` of m_turn): f_prep keeps keys and values made from that
// for the last tokens. A block of 16 tokens, the last real one and 15 blanks, then goes through five layers, sees those keys and all
// of itself, and gives 16 candidates for every place (f_top, f_pick) and how well each follows each of the place before (f_score).
// Nothing here can change the text, only how often a guess is right.
#pragma once

#define BLOCK 16
#define DKEYS 8                                            // heads of keys and values, each for 4 heads of queries
#define CONVS (WIDE / 16)                                  // groups of 16 columns that share a factor
#define PICKS 16

KERNEL WG(128) void f_mul(MulArgs a) { mul_all<Z4T, InQ8>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(512) void f_mul_wide(MulArgs a) { mul_all<Z4T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(512) void f_ffn(MulArgs a) { ffn<Z4T>(a); }
KERNEL WG(128) void f_mul_k4(MulArgs a) { mul_all<K4T, InQ8>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(512) void f_mul_wide_k4(MulArgs a) { mul_all<K4T, InDown>(a, [&](int t, int r, f32 v) { a.y[(i64)(gidy() * 16 + t) * a.stride + r] = v * a.scale; }); }
KERNEL WG(512) void f_ffn_k4(MulArgs a) { ffn<K4T>(a); }
// The big model's head without its bend.
KERNEL WG(256) void f_head(MulArgs a) { mul_all<Q8T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = v * a.scale; }); }
KERNEL WG(256) void f_head_k4(MulArgs a) { mul_all<K4T, InHead>(a, [&](int t, int r, f32 v) { a.y[(i64)t * VOCAB_ROW + r] = v * a.scale; }); }
// BF16 matrices of the draft model: a convolution projection or the selector's hidden gate. One wave of 16 rows over 16 tokens.
struct Bf16Args { const u16* w; const f16* x; f32* y; i32 T, K, N, stride; f32 scale; };
DEV u16 bf16_round(f32 v) { const u32 u = as_u32(v); return (u + 0x7FFFu + ((u >> 16) & 1)) >> 16; }
KERNEL WG(128) void f_mul_bf16(Bf16Args a) {
    LDS f16x8 x[4][2][4][16], w[4][4][16];
    LDS f32 red[4][32][8];
    const int l = tid(), wave = l >> 5, ln = l & 31, nb = l & 15, r0 = gid() * 16;
    typedef u16 u16x8 __attribute__((ext_vector_type(8)));
    Acc<1, 1> c;
    c.c[0][0] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    const int S = a.K >> 5, per = (S + 3) >> 2;
#pragma unroll 1
    for (int i = 0; i < per; ++i) {
        const int s = wave * per + i, k0 = s * 32;
        const bool on = s < S;
#pragma unroll
        for (int q = ln; q < 64; q += 32) {
            const int t = q >> 2, part = q & 3;
            u16x8 hi = {0, 0, 0, 0, 0, 0, 0, 0}, lo = hi;
            if (on && t < a.T) {
                const f16x8 v = *(const f16x8*)(a.x + (i64)t * a.K + k0 + part * 8);
#pragma unroll
                for (int j = 0; j < 8; ++j) { const f32 f = (f32)v[j]; hi[j] = bf16_round(f); lo[j] = bf16_round(f - as_f32((u32)hi[j] << 16)); }
            }
            x[wave][0][part][t] = __builtin_bit_cast(f16x8, hi);
            x[wave][1][part][t] = __builtin_bit_cast(f16x8, lo);
        }
#pragma unroll
        for (int q = ln; q < 64; q += 32) {
            const int r = q >> 2, part = q & 3;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (on && r0 + r < a.N) v = *(const f16x8*)((const f16*)a.w + (i64)(r0 + r) * a.K + k0 + part * 8);
            w[wave][part][r] = v;
        }
        barrier();
        if (on) {
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                auto get = [&](const f16x8 (&m)[4][16], int row) {
#if RDNA4
                    return m[st * 2 + ((ln >> 4) & 1)][row];
#else
                    Operand o; o.lo = m[st * 2][row]; o.hi = m[st * 2 + 1][row]; return o;
#endif
                };
                const Operand fb = get(w[wave], nb);
#pragma unroll
                for (int half = 1; half >= 0; --half) {
                    const Operand fa = get(x[wave][half], nb);
                    c.c[0][0] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb), c.c[0][0]);
                }
            }
        }
        barrier();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) red[wave][ln][i] = c.c[0][0][i];
    barrier();
    if (wave == 0)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const f32 v = red[0][ln][q] + red[1][ln][q] + red[2][ln][q] + red[3][ln][q];
            const int t = mm_token(0, ln, q);
            if (t < a.T && r0 + (ln & 15) < a.N) a.y[(i64)t * a.stride + r0 + (ln & 15)] = v * a.scale;
        }
}

// Every token mixed with the one before it: o[t] = (dyn[t][0] + base[0]) x[t] + (dyn[t][1] + base[1]) x[t - 1], by columns.
// dyn: [token][side][tap][CONVS], base: [side][tap][WIDE].
struct ConvArgs { const f16* x; const f32* dyn; const f32* base; f16* o; };
KERNEL WG(256) void f_conv(ConvArgs a) {
    const int t = gid(), l = tid();
    if (l >= LANES) return;
    const f32* dyn = a.dyn + (i64)t * 4 * CONVS + l * 2;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const int at = l * 32 + i;
        f32 v = (dyn[i >> 4] + a.base[at]) * (f32)a.x[(i64)t * WIDE + at];
        if (t > 0) v += (dyn[CONVS + (i >> 4)] + a.base[WIDE + at]) * (f32)a.x[(i64)(t - 1) * WIDE + at];
        a.o[(i64)t * WIDE + at] = (f16)v;
    }
}
// h += y mixed in the same way (the other side); x = norm(h) * wx. y may be in parts, see mul16.
struct MixArgs { const f32* y; const f32* dyn; const f32* base; f32* h; const f32* wx; f16* x; i32 parts; };
KERNEL WG(256) void f_turn(MixArgs a) {
    LDS f32 r[8];
    const int t = gid(), l = tid();
    const f32* dyn = a.dyn + ((i64)t * 4 + 2) * CONVS + l * 2;
    f32 h[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) h[i] = 0;
    if (l < LANES) {
        f32 y[2][32];
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int i = 0; i < 32; ++i) y[b][i] = 0;
#pragma unroll 1
        for (int p = 0; p < a.parts; ++p)
#pragma unroll
            for (int b = 0; b < 2; ++b)
                if (t >= b)
#pragma unroll
                    for (int i = 0; i < 32; ++i) y[b][i] += a.y[((i64)p * 16 + t - b) * WIDE + l * 32 + i];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const int at = l * 32 + i;
            h[i] = a.h[(i64)t * WIDE + at] + (dyn[i >> 4] + a.base[2 * WIDE + at]) * y[0][i] + (dyn[CONVS + (i >> 4)] + a.base[3 * WIDE + at]) * y[1][i];
            a.h[(i64)t * WIDE + at] = h[i];
        }
    }
    const f32 k = rsqrt(mean_square(r, [&](int i) { return h[i]; }) + 1e-5f);
    if (l < LANES)
#pragma unroll
        for (int i = 0; i < 32; ++i) a.x[(i64)t * WIDE + l * 32 + i] = (f16)(h[i] * k * a.wx[l * 32 + i]);
}

// y: [token][stride], `heads` heads of queries (32, or 0: tokens that are only remembered), then keys, then values. The ring is laid
// out as for a_prep. Pairs (i, i + 64) are turned.
struct LookArgs { const f32* y; const f32* wq; const f32* wk; const double* turns; f16* k; f16* v; f16* q; f32* part; f32* dots; f16* x; i32 pos, from, ring, stride, heads, tree; u8 depth[16]; };
KERNEL WG(128) void f_prep(LookArgs a) {
    LDS f32 r[4], v[HD];
    const int g = gid(), t = gidy(), d = tid(), key = g - a.heads, pos = a.pos + (a.tree ? a.depth[t] : t), slot = (a.pos + t) % a.ring;
    const f32* y = a.y + (i64)t * a.stride;
    const f32 x = y[g * HD + d];
    const f32 s = lane_sum<32>(x * x);
    if ((d & 31) == 0) r[d >> 5] = s;
    barrier();
    const f32 k = rsqrt((r[0] + r[1] + r[2] + r[3]) * (1.0f / HD) + 1e-5f);
    f32 o = x * k * (key < 0 ? a.wq : a.wk)[d];
    v[d] = o;
    barrier();
    const double turn = (double)pos * a.turns[d & 63];
    const f32 angle = (f32)(turn - __builtin_floor(turn)) * 6.283185307179586f;
    const f32 sn = __ocml_sin_f32(angle), cs = __ocml_cos_f32(angle);
    o = d >= 64 ? v[d - 64] * sn + o * cs : o * cs - v[d + 64] * sn;
    if (key < 0) { a.q[((i64)t * HEADS + g) * HD + d] = (f16)o; return; }
    a.k[((i64)slot * DKEYS + key) * HD + d] = (f16)o;
    a.v[(((i64)(slot >> 2) * DKEYS + key) * HD + d) * 4 + (slot & 3)] = (f16)y[(g + DKEYS) * HD + d];
}

// The whole block looks at positions `from` (a multiple of 16) .. pos + BLOCK. One workgroup per key head and eighth of the keys,
// one wave per head of queries, with the block's 16 queries as one operand. Softmax on the fly as in a_flash.
#define DSPLIT 8
KERNEL WG(128) void f_attn(LookArgs a) {
    const int kh = gid() % DKEYS, sp = gid() / DKEYS, l = tid(), n = l & 31, r = n & 15, half = n >> 4, head = kh * 4 + (l >> 5);
    const int end = a.pos + BLOCK, span = ((end - a.from + DSPLIT - 1) / DSPLIT + 15) & ~15, k0 = a.from + sp * span, nk = end < k0 + span ? end : k0 + span;
    Operand qo[HD / 16];
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) qo[s] = *(const Operand*)(a.q + ((i64)r * HEADS + head) * HD + s * 16 + fa_col(n, 0));
    f32x8 acc[HD / 16];
    const f32x8 none = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < HD / 16; ++s) acc[s] = none;
    f32 m = -3.4e38f, sum = 0;
#pragma unroll 1
    for (int i0 = k0; i0 < nk; i0 += 16) {
        const int s0 = i0 % a.ring, kp = i0 + r < nk ? s0 + r : s0;   // `ring` is a multiple of 16
        const f16* kr = a.k + ((i64)kp * DKEYS + kh) * HD + fa_col(n, 0);
        f32x8 sc = none;
#pragma unroll
        for (int s = 0; s < HD / 16; ++s) sc = mmul(*(const Operand*)(kr + s * 16), qo[s], sc);
        f32 mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] = i0 + fa_row(n, i) < nk ? sc[i] * 0.08838834764831845f : -3.4e38f; mx = __builtin_fmaxf(mx, sc[i]); }
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx), alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16x8 pv;
#pragma unroll
        for (int i = 0; i < 8; ++i) { const f32 p = __ocml_exp_f32(sc[i] - mn); ps += p; pv[i] = (f16)(p * 16384.0f); }
        sum = sum * alpha + ps + as_f32(swap16(as_u32(ps)));
        m = mn;
        const Operand po = turned(pv);
        f32 al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {                      // of the query in result place i
#if RDNA4
            const f32 u = lane_f32(alpha, i), w = lane_f32(alpha, 8 + i);
#else
            const f32 u = lane_f32(alpha, 2 * i), w = lane_f32(alpha, 2 * i + 1);
#endif
            al[i] = half ? w : u;
        }
#pragma unroll
        for (int s = 0; s < HD / 16; ++s) {
            f16x4 v4[FA_OP / 4];
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
                const int c = fa_col(n, q4 * 4), valid = nk - (i0 + c);
                v4[q4] = *(const f16x4*)(a.v + (((i64)((valid > 0 ? s0 + c : s0) >> 2) * DKEYS + kh) * HD + s * 16 + r) * 4);
#pragma unroll
                for (int k = 0; k < 4; ++k) if (k >= valid) v4[q4][k] = (f16)0;
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[s][i] *= al[i];
            acc[s] = mmul(po, __builtin_bit_cast(Operand, v4), acc[s]);
        }
    }
    const i64 at = ((i64)sp * HEADS + head) * BLOCK;
    if (half == 0) { a.dots[(at + r) * 2] = m; a.dots[(at + r) * 2 + 1] = sum; }
#pragma unroll
    for (int s = 0; s < HD / 16; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.part[(at + fa_row(n, i)) * HD + s * 16 + r] = acc[s][i];
}
KERNEL WG(128) void f_join(LookArgs a) {
    const int h = gid(), t = gidy(), d = tid();
    f32 mx = -3.4e38f, sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < DSPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[((s * HEADS + h) * BLOCK + t) * 2]);
#pragma unroll
    for (int s = 0; s < DSPLIT; ++s) {
        const i64 at = (s * HEADS + h) * BLOCK + t;
        const f32 w = __ocml_exp_f32(a.dots[at * 2] - mx);
        sum += w * a.dots[at * 2 + 1];
        o += w * a.part[at * HD + d];
    }
    a.x[((i64)t * HEADS + h) * HD + d] = (f16)(o * (1.0f / 16384.0f) / sum);
}

// ================================================================ the candidates
// A score and its token as one number: higher scores first, of equal ones the lower token.
DEV u64 key_of(f32 v, u32 id) { const u32 u = as_u32(v); return (u64)(u ^ ((u32)((i32)u >> 31) | 0x80000000u)) << 32 | (u32)~id; }
DEV f32 key_score(u64 k) { const u32 u = (u32)(k >> 32); return as_f32(u & 0x80000000u ? u ^ 0x80000000u : ~u); }
DEV u64 max_of(u64 a, u32 hi, u32 lo) { const u64 b = (u64)hi << 32 | lo; return a > b ? a : b; }
template <int M> DEV u64 max_with(u64 k) { return max_of(k, xmask<M>((u32)(k >> 32)), xmask<M>((u32)k)); }
// The 16 highest of what the 256 lanes hold, one after the other: store(place, key), called by all lanes.
template <int N, class F> DEV void best16(u64 (&r)[2][8], const u64 (&k)[N], F store) {
    u64 last = ~0ull;
#pragma unroll 1
    for (int j = 0; j < PICKS; ++j) {
        u64 m = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) if (k[i] < last && k[i] > m) m = k[i];
        m = max_with<8>(max_with<4>(max_with<2>(max_with<1>(m))));
        m = max_of(m, swap16((u32)(m >> 32)), swap16((u32)m));
        if ((tid() & 31) == 0) r[j & 1][tid() >> 5] = m;
        barrier();
        m = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[j & 1][i] > m) m = r[j & 1][i];
        store(j, m);
        last = m;
    }
}
// Place t of the block is launch row t - 1. seg: [place][SEGS][16]; cand, unary: [place][16]; gate: [place][256].
// prev, next: 256 numbers of 4 bits per token, blocks of 32 as [token][8] x 16 bytes, then all their scales. In RAM.
// host_*: [place][16] and [place][16 of the place before][16].
#define SEGS ((VOCAB + 8191) / 8192)
struct PickArgs { const f32* logits; u64* seg; u32* cand; f32* unary; const f32* gate; const u8* prev; const u8* next; const u32* ids; u32* host_ids; f32* host_scores; };
KERNEL WG(256) void f_top(PickArgs a) {
    LDS u64 r[2][8];
    const int g = gid(), t = gidy() + 1, l = tid();
    const f32* v = a.logits + (i64)t * VOCAB_ROW;
    u64 k[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) { const int id = g * 8192 + i * 256 + l; k[i] = id < VOCAB ? key_of(v[id], id) : 0; }
    best16(r, k, [&](int j, u64 m) { if (l == 0) a.seg[(t * SEGS + g) * PICKS + j] = m; });
}
KERNEL WG(256) void f_pick(PickArgs a) {
    LDS u64 r[2][8];
    const int t = gid() + 1, l = tid();
    u64 k[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) k[i] = i * 256 + l < SEGS * PICKS ? a.seg[t * SEGS * PICKS + i * 256 + l] : 0;
    best16(r, k, [&](int j, u64 m) { if (l == 0) { a.cand[t * PICKS + j] = ~(u32)m; a.unary[t * PICKS + j] = key_score(m); } });
}
KERNEL WG(256) void f_score(PickArgs a) {
    LDS f32 m[2 * PICKS][256];
    const int t = gid() + 1, l = tid(), row = l >> 3, b = l & 7, i = l >> 4, j = l & 15;
    // 32 tokens' rows, one block of 32 numbers per lane: the candidates here, then those one place before
    const bool before = row >= PICKS;
    const u32 id = !before ? a.cand[t * PICKS + row] : t == 1 ? a.ids[0] : a.cand[(t - 1) * PICKS + row - PICKS];
    const u8* w = before ? a.prev : a.next;
    const i64 at = (i64)id * 8 + b;
    const u32x4 q = ((const u32x4*)w)[at];
    const f32 sc = (f32)((const f16*)(w + (i64)VOCAB * 128))[at];
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const f32 v = (f32)((i32)(q[(c & 15) >> 2] >> ((c & 3) * 8 + (c >> 4) * 4) & 15) - 8) * sc;
        m[row][b * 32 + c] = before ? v * a.gate[(i64)t * 256 + b * 32 + c] : v;
    }
    barrier();
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < 256; ++c) s += m[j][c] * m[PICKS + i][c];
    a.host_scores[t * 256 + l] = s + a.unary[t * PICKS + j];
    if (l < PICKS) a.host_ids[t * PICKS + l] = a.cand[t * PICKS + l];
}
// f_score with the two selector tables of the INT4 draft model: 256 BF16 numbers per token, block of 32 per lane.
KERNEL WG(256) void f_score_bf16(PickArgs a) {
    LDS f32 m[2 * PICKS][256];
    const int t = gid() + 1, l = tid(), row = l >> 3, b = l & 7, i = l >> 4, j = l & 15;
    const bool before = row >= PICKS;
    const u32 id = !before ? a.cand[t * PICKS + row] : t == 1 ? a.ids[0] : a.cand[(t - 1) * PICKS + row - PICKS];
    const u16* w = (const u16*)(before ? a.prev : a.next);
    const u16* wp = w + (i64)id * 256 + b * 32;
#pragma unroll
    for (int c = 0; c < 32; ++c) {
        const f32 v = as_f32((u32)wp[c] << 16);
        m[row][b * 32 + c] = before ? v * a.gate[(i64)t * 256 + b * 32 + c] : v;
    }
    barrier();
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < 256; ++c) s += m[j][c] * m[PICKS + i][c];
    a.host_scores[t * 256 + l] = s + a.unary[t * PICKS + j];
    if (l < PICKS) a.host_ids[t * PICKS + l] = a.cand[t * PICKS + l];
}
