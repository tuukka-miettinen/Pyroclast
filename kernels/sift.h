// Included for the f16 keys and values and, by kvless.h, for those with fewer bits: idx_at says where the indexer's keys are.
// 16 of the chosen positions. Only positions before the first token of the batch: all its tokens see them.
SEARCH_KERNEL(32, p_sift_few, SIFT_ARGS) {
    const int n = tid(), r = n & 15, g = gid() * 16;
    if (g >= a.nf) return;
    sift(a, idx_at(a, g * a.step), a.step * ID, true, [&](int t1, f32x8 tot) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int t = t1 + fa_row(n, i); if (t < a.T) a.few[(i64)t * a.nf + g + r] = tot[i]; }
    });
}
// One segment for 64 tokens. Each wave keeps the queries of 8 tokens in registers and reads the keys past them; the 8 waves of a
// group read the same keys at about the same time, from the first-level cache. An operand row is one head of one token, 4 tokens per
// tile, in such an order that every lane gets all heads of its 2 tokens. Groups that start one after another work on the same segment
// for other tokens: its keys are still in the second-level cache then. The products and the order of all sums are those of p_idx_tiles.
SEARCH_KERNEL(256, p_sift, SIFT_ARGS) {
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
    const f16* base = idx_at(a, j0) + r * ID + hi * 8;           // a segment never crosses a 4096 block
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
