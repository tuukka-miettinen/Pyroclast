// The search of a prompt's attention for its 2048 best positions, deep in a long chat: the same lists as p_idx_tiles + t_row.
//
// 1. p_sift_few scores every `step`-th position.
// 2. p_sift_floor takes the 2048th best of those. At least 2048 positions are as good or better, so whatever scores lower cannot be
//    among the best 2048 of all: a proven limit, not a guess.
// 3. p_sift scores all positions and keeps those that reach the limit, in order, in the part of the row that belongs to their
//    segment. Every segment has room for all its positions, so nothing can overflow.
// 4. p_sift_best picks the best 2048 among the kept ones, by the rules of top_row (equal values: the lower position first).
#pragma once
#define SEG 512                                            // positions per segment
#define SEGS 2048                                          // segments per row: 1M positions
// Where the i-th kept score of a segment lies in its row. Every segment starts 256 bytes further on: if all were filled from their
// beginning, a few memory channels would get all the work.
DEV u32 place(u32 seg, u32 i) { return seg * SEG + ((seg * 192 + i) & (SEG - 1)); }
struct SiftArgs { const f16* x; u8* kv; const f32* iw; f32* v; u16* at; u16* cnt; u32* th; f32* few; i32* out; i32 layer, pos, T, stride, step, nf; };

// Scores all tokens times the 16 positions whose indexer keys start at `base`, `apart` numbers from one to the next, with the
// products and sums of p_idx_tiles. take(t1, tot): component i of `tot` belongs to token t1 + fa_row(lane, i).
template <class Take> DEV void sift(const SiftArgs& a, const f16* base, int apart, bool live, Take take) {
    const int n = tid() & 31, r = n & 15;
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
    Operand k[8];
    if (live) {
        const f16* kp = base + r * apart + fa_col(n, 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(kp + j * 16);
    }
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
#pragma unroll 1
    for (int t1 = 0; t1 < a.T; t1 += 16) {
        f32x8 tot = zero;
        if (live) {
            const f16* qp = (const f16*)a.x + (i64)token(t1 + r) * IH * ID + fa_col(n, 0);
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32x8 d = zero;
#pragma unroll
                for (int j = 0; j < 8; ++j) d += mmul(*(const Operand*)(qp + h * ID + j * 16), k[j], zero);
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[i] += a.iw[token(t1 + fa_row(n, i)) * IH + h] * (d[i] > 0 ? d[i] : 0);
                __asm__ volatile("" ::: "memory");         // one head's queries at a time: registers
            }
        }
        take(t1, tot);
    }
}
// 16 of the chosen positions. Only positions before the first token of the batch: all its tokens see them.
KERNEL WG(32) void p_sift_few(SiftArgs a) {
    const int n = tid(), r = n & 15, g = gid() * 16;
    if (g >= a.nf) return;
    sift(a, kv_i(a.kv, a.layer, g * a.step), a.step * ID, true, [&](int t1, f32x8 tot) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int t = t1 + fa_row(n, i); if (t < a.T) a.few[(i64)t * a.nf + g + r] = tot[i]; }
    });
}
// Half an operand per lane: lanes 0-15 hold columns 0-7 of their row, lanes 16-31 columns 8-15. It takes half the reads and half the
// registers; RDNA 4 wants just that, RDNA 3 gets the other half from the other lanes.
DEV Operand widen(f16x8 v) {
#if FA_OP == 8
    return v;
#else
    const u32x4 a = __builtin_bit_cast(u32x4, v);
    const u32x4 b = {swap16(a.x), swap16(a.y), swap16(a.z), swap16(a.w)};
    const bool up = (tid() & 16) != 0;
    const u32x4 l = {up ? b.x : a.x, up ? b.y : a.y, up ? b.z : a.z, up ? b.w : a.w}, h = {up ? a.x : b.x, up ? a.y : b.y, up ? a.z : b.z, up ? a.w : b.w};
    f16x16 r;
    r.lo = __builtin_bit_cast(f16x8, l);
    r.hi = __builtin_bit_cast(f16x8, h);
    return r;
#endif
}
// One segment for 64 tokens. Each wave keeps the queries of 8 tokens in registers and reads the keys past them; the 8 waves of a
// group read the same keys at about the same time, from the first-level cache. An operand row is one head of one token, 4 tokens per
// tile, in such an order that every lane gets all heads of its 2 tokens. Groups that start one after another work on the same segment
// for other tokens: its keys are still in the second-level cache then. The products and the order of all sums are those of p_idx_tiles.
KERNEL WG(256) void p_sift(SiftArgs a) {
    const int l = tid(), n = l & 31, r = n & 15, hi = n >> 4, t0 = gid() * 64 + (l >> 5) * 8, seg = gidy(), j0 = seg * SEG;
    if (t0 >= a.T || j0 >= a.pos + a.T) return;
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
    Operand q[2][8];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
#if FA_OP == 8
        const int up = r >> 3, slot = r & 7;               // the inverse of fa_row: component `slot` of the half `up` is row r
#else
        const int up = r & 1, slot = r >> 1;
#endif
        const f16* qp = a.x + ((i64)token(t0 + p * 4 + up * 2 + (slot >> 2)) * IH + (slot & 3)) * ID + fa_col(n, 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) q[p][j] = *(const Operand*)(qp + j * 16);
    }
    // this lane sums up the heads of 4 tokens: of each tile, tokens 0 and 1 in the lower half of the wave, 2 and 3 in the upper
    u32 th[4], cnt[4]; f32x4 w[4];
    auto mine = [&](int c) { return t0 + (c >> 1) * 4 + hi * 2 + (c & 1); };
#pragma unroll
    for (int c = 0; c < 4; ++c) { const int t = mine(c); th[c] = a.th[token(t)]; w[c] = *(const f32x4*)(a.iw + token(t) * IH); cnt[c] = 0; }
    const f16* base = kv_i(a.kv, a.layer, j0) + r * ID + hi * 8;           // a segment never crosses a 4096 block
    const int left = (a.pos + a.T - j0 + 15) / 16, tiles = left < SEG / 16 ? left : SEG / 16;
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k = 0; k < tiles; ++k) {
        f32x8 d[2] = {zero, zero};
        f16x8 ks[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) ks[j] = *(const f16x8*)(base + k * 16 * ID + j * 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const Operand key = widen(ks[j]);
            d[0] += mmul(q[0][j], key, zero);
            d[1] += mmul(q[1][j], key, zero);
            __asm__ volatile("" : "+v"(d[1]));             // one after the other: the compiler would widen all first and run out of registers
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const f32x8& s = d[c >> 1];
            f32 tot = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { const f32 h = s[(c & 1) * 4 + i]; tot += w[c][i] * (h > 0 ? h : 0); }
            const int t = mine(c);
            const bool ok = t < a.T && j0 + k * 16 + r <= a.pos + t && okey(tot) >= th[c];
            const u32 all = __builtin_amdgcn_ballot_w32(ok);
            if (all) {
                const u32 its = hi ? all >> 16 : all & 0xFFFFu;
                if (ok) {
                    const i64 to = (i64)t * a.stride + place(seg, cnt[c] + __builtin_popcount(its & ((1u << r) - 1)));
                    a.v[to] = tot;
                    a.at[to] = (u16)(k * 16 + r);
                }
                cnt[c] += __builtin_popcount(its);
            }
        }
    }
    if (r == 0)
#pragma unroll
        for (int c = 0; c < 4; ++c) { const int t = mine(c); if (t < a.T) a.cnt[(i64)t * SEGS + seg] = (u16)cnt[c]; }
}

// The radix search of top_row for the Nth largest value. each(f) hands f this lane's share of the row, 16 at a time: f(keys, how many, where).
// After it, pre = that value's key and rem = how many of those equal to it belong to the best N.
// With fewer LEVELS than 3, pre is that key with its last bits 0: not above it.
template <int N, int LEVELS, class Each> DEV void nth(Each each, u32& pre, u32& rem) {
    LDS u32 hb[2048];
    LDS u32 sel[2];
    const int l = tid();
    pre = 0; rem = N;
#pragma unroll 1
    for (int level = 0; level < LEVELS; ++level) {
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        barrier();
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047, at = pre;
        each([&](const u32 (&k)[16], int c, const u32 (&)[16]) {
#pragma unroll
            for (int j = 0; j < 16; ++j) if (j < c && (k[j] & mask) == at) __atomic_fetch_add(&hb[(k[j] >> sh) & dm], 1u, __ATOMIC_RELAXED);
        });
        barrier();
        if (l < 32) {                                      // the 64 bins, from the top, that hold the Nth largest value
            u32 s = 0;
#pragma unroll
            for (int i = 0; i < 64; ++i) s += hb[2047 - l * 64 - i];
            u32 all = s;
            const u32 p = before(all);
            if (p < rem && p + s >= rem) { sel[0] = l; sel[1] = rem - p; }
        }
        barrier();
        const u32 first = 2047 - sel[0] * 64, r = sel[1];
        barrier();
        if (l < 32) {                                      // the bin
            const u32 b0 = hb[first - 2 * l], b1 = hb[first - 2 * l - 1];
            u32 all = b0 + b1;
            const u32 p = before(all);
            if (p < r && p + b0 >= r) { sel[0] = first - 2 * l; sel[1] = r - p; }
            else if (p + b0 < r && p + b0 + b1 >= r) { sel[0] = first - 2 * l - 1; sel[1] = r - p - b0; }
        }
        barrier();
        pre |= sel[0] << sh; rem = sel[1];
        barrier();
    }
}
KERNEL WG(256) void p_sift_floor(SiftArgs a) {
    const int t = gid(), l = tid(), n = a.nf, run = ((n + 255) / 256 + 15) & ~15, i0 = l * run, i1 = i0 + run < n ? i0 + run : n;
    const f32* v = a.few + (i64)t * n;
    u32 pre, rem;
    nth<2048, 2>([&](auto f) {
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            u32 k[16], w[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) { w[j] = i + j < n ? i + j : n - 1; k[j] = okey(v[w[j]]); }
            f(k, i1 - i, w);
        }
    }, pre, rem);
    if (l == 0) a.th[t] = pre;
}
KERNEL WG(256) void p_sift_best(SiftArgs a) {
    LDS u32 sums[SEGS + 1];                                // values kept before each segment
    LDS u32 c[8][2];
    const int t = gid(), l = tid(), segs = (a.pos + t + SEG) / SEG, own = (segs + 255) / 256;
    const f32* v = a.v + (i64)t * a.stride;
    const u16* at = a.at + (i64)t * a.stride;
    const u16* cnt = a.cnt + (i64)t * SEGS;
    i32* out = a.out + (i64)t * 2048;
    u32 mine[8], s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { mine[i] = s; if (i < own && l * own + i < segs) s += cnt[l * own + i]; }
    u32 wave = s;
    u32 low = before(wave);
    if ((l & 31) == 0) c[l >> 5][0] = wave;
    barrier();
    u32 n = 0;
#pragma unroll
    for (int w = 0; w < 8; ++w) { if (w < l >> 5) low += c[w][0]; n += c[w][0]; }
#pragma unroll
    for (int i = 0; i < 8; ++i) if (i < own && l * own + i < segs) sums[l * own + i] = low + mine[i];
    if (l == 0) sums[segs] = n;
    barrier();
    const u32 run = ((n + 255) / 256 + 15) & ~15u, i0 = l * run, i1 = i0 + run < n ? i0 + run : n;
    int first = 0;                                         // the segment that holds value i0
    if (i0 < n) for (int b = SEGS / 2; b; b >>= 1) if (first + b < segs && sums[first + b] <= i0) first += b;
    auto each = [&](auto f) {
        int sg = first;
        u32 b = sums[sg], e = sums[sg + 1];
#pragma unroll 1
        for (u32 i = i0; i < i1; i += 16) {
            u32 k[16], w[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const u32 q = i + j < n ? i + j : n - 1;
                while (q >= e) { ++sg; b = e; e = sums[sg + 1]; }
                w[j] = place(sg, q - b);
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) k[j] = okey(v[w[j]]);
            f(k, (int)(i1 - i), w);
        }
    };
    u32 pre, rem;
    nth<2048, 3>(each, pre, rem);
    u32 gt = 0, eq = 0;
    each([&](const u32 (&k)[16], int m, const u32 (&)[16]) {
#pragma unroll
        for (int j = 0; j < 16; ++j) if (j < m) { gt += k[j] > pre; eq += k[j] == pre; }
    });
    u32 gw = gt, ew = eq;
    u32 g = before(gw), e = before(ew);
    if ((l & 31) == 0) { c[l >> 5][0] = gw; c[l >> 5][1] = ew; }
    barrier();
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < l >> 5) { g += c[w][0]; e += c[w][1]; }
    if (gt | eq) each([&](const u32 (&k)[16], int m, const u32 (&w)[16]) {
#pragma unroll
        for (int j = 0; j < 16; ++j) if (j < m) {
            const bool more = k[j] > pre, same = k[j] == pre;
            const u32 to = g + (e < rem ? e : rem);
            if ((more || (same && e < rem)) && to < 2048) out[to] = (i32)(w[j] / SEG * SEG + at[w[j]]);
            g += more; e += same;
        }
    });
}
