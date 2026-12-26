// The same attention with old blocks in RAM (--kv-spill): while writing, and for prompts.
// Included by muse.cpp once per kind of keys and values (KIND, see kvq.h): KERNEL_OF opens the kernel. As a function that all kinds share,
// the f16 kernels would compile to other instructions than they always had.
KERNEL_OF(64, a_flash_s, AttnArgsS) {
    constexpr int KV = KIND;
    constexpr int FA_W = 2;
    constexpr int FA_S = HD / FA_W / 16;
    LDS f32 ex[2][FA_W][32][8];
    const int g = gid() & 3, sp = gid() >> 2, t = gidy(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const bool tree = a.tree.on;
    const u64 way = tree ? a.tree.way[t] : 0;
    const int pos = a.pos + (tree ? a.tree.depth[t] : t), lo = pos + 1 > a.window ? pos + 1 - a.window : 0, base = lo & ~15, all = pos + 1 - base;
    const int span = ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = base + sp * span, nk = pos + 1 < k0 + span ? pos + 1 : k0 + span;
    const int d0 = w * (HD / FA_W);
    const i64 at = ((i64)t * FA_SPLIT + sp) * HEADS + g * 8;
    const f32* q = a.q + ((i64)t * HEADS + g * 8 + (r & 7)) * HD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));
#endif
    ex[0][w][n][0] = big;                                  // one exponent for the whole head: its waves' sums are added as they are
    barrier();
#pragma unroll
    for (int v = 0; v < FA_W; ++v) big = __builtin_fmaxf(big, ex[0][v][n][0]);
    barrier();
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e) * 0.08838834764831845f;   // 1 / sqrt(HD)
    Operand qo[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const f32 v = q[s * 16 + fa_col(n, j)] * up;
            const f16 hi = (f16)v;
            qo[s][j] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
    f32x8 acc[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s) acc[s] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f32 m = -3.4e38f, sum = 0;
    auto kpos = [&](int i0) -> u32 {
        const int i = i0 + r;
        if (tree && i > a.pos && i < nk) return (u32)(a.pos + (int)(way >> ((i - a.pos) * 4) & 15));
        return (u32)(i < nk ? i : i0);
    };
    auto vpos = [&](int i0, int first) -> u32 { return (u32)(i0 + first < nk ? i0 + first : i0); };
    u32 kp = 0, gp[FA_OP / 4];
#pragma unroll
    for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = 0;
    if (k0 < nk) { kp = kpos(k0);
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = vpos(k0, fa_col(n, q4 * 4));
    }
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        Operand ko[FA_S];
        if constexpr (KV == KV_F16) {
            const f16* kr = streamed_k(a, kp, g >> 1) + d0 + fa_col(n, 0);
#pragma unroll
            for (int s = 0; s < FA_S; ++s) ko[s] = *(const Operand*)(kr + s * 16);
        } else keys_of<KV, FA_S>(streamed_rec<KV>(a, kp, g >> 1, false), d0, half, ko);
        const f16* vg[FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) if constexpr (KV == KV_F16) vg[q4] = streamed_v(a, gp[q4], g >> 1, d0 + r); else vg[q4] = (const f16*)streamed_rec<KV>(a, gp[q4], g >> 1, true);
        const int next0 = i0 + 16 < nk ? i0 + 16 : i0;
        kp = kpos(next0);
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) gp[q4] = vpos(next0, fa_col(n, q4 * 4));
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul(ko[s], qo[s], sc);
        f16x4 v4[FA_S][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) if constexpr (KV == KV_F16) v4[s2][q4] = *(const f16x4*)(vg[q4] + s2 * 16 * 4); else v4[s2][q4] = kq_values<KV>((const u8*)vg[q4], d0 + r + s2 * 16);
        if (tree && i0 + 16 > a.pos + 1)                   // values of this pass, one by one
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int i = i0 + fa_col(n, q4 * 4) + k;
                    if (i <= a.pos || i >= nk) continue;
                    const u32 z = (u32)(a.pos + (int)(way >> ((i - a.pos) * 4) & 15)) & ((u32)a.ring - 1);
                    const f16* one = a.v + (((i64)(z >> 2) * KEYH + (g >> 1)) * HD + d0 + r) * 4 + (z & 3);
#pragma unroll
                    for (int s2 = 0; s2 < FA_S; ++s2) if constexpr (KV == KV_F16) v4[s2][q4][k] = one[s2 * 16 * 4]; else v4[s2][q4][k] = kq_values<KV>(qv_rec<KV>(a.v, z, g >> 1), d0 + r + s2 * 16)[z & 3];
                }
        f32* mine = ex[st & 1][w][n];
#pragma unroll
        for (int i = 0; i < 8; ++i) mine[i] = sc[i];
        barrier();
        f32 s[8], mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 h = ex[st & 1][0][n][i];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][n][i];
            s[i] = whole_score(h + as_f32(xmask<8>(as_u32(h))), down);
        }
        const bool tail = i0 + 16 > nk;
        if (tail || i0 < lo)
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk || i0 + fa_row(n, i) < lo) s[i] = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = chance(m - mn);
        f32 ps = 0;
        f16 pv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = chance(s[i] - mn);
            ps += p;
            const f32 v = p * 16384.0f;
            const f16 hi = (f16)v;
            pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = __builtin_fmaf(sum, alpha, ps);
        m = mn;
        Operand po;
#if RDNA4
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = pv[j];
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f16 o = __builtin_bit_cast(f16, (u16)swap16(__builtin_bit_cast(u16, pv[i])));
            po[2 * i] = half ? o : pv[i];
            po[2 * i + 1] = half ? pv[i] : o;
        }
#endif
        f32 al[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) al[h] = lane_f32(alpha, h);
        bool same = true;
#pragma unroll
        for (int h = 0; h < 8; ++h) same = same && al[h] == 1.0f;
        if (!same)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if RDNA4
                    acc[s2][i] *= al[i];
#else
                    acc[s2][i] *= half ? al[(2 * i + 1) & 7] : al[(2 * i) & 7];
#endif
                }
        if (tail)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2)
#pragma unroll
                for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
                    const int valid = nk - (i0 + fa_col(n, q4 * 4));
#pragma unroll
                    for (int k = 0; k < 4; ++k) if (k >= valid) v4[s2][q4][k] = (f16)0;
                }
#pragma unroll
        for (int s2 = 0; s2 < FA_S; ++s2) acc[s2] = mmul(po, __builtin_bit_cast(Operand, v4[s2]), acc[s2]);
    }
    if (w == 0 && n < 8) { a.dots[(at + n) * 2] = m; a.dots[(at + n) * 2 + 1] = sum; }
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if RDNA4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 o = acc[s2][i] + as_f32(swap16(as_u32(acc[s2][i])));
            if (half == 0) a.part[(at + i) * HD + d] = o;
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) a.part[(at + 2 * i + half) * HD + d] = acc[s2][i] + acc[s2][i + 4];
#endif
    }
}

KERNEL_OF(32 * PA, p_attn_s, AttnArgsS) {
    constexpr int KV = KIND;
    LDS f32x8 ex[PA][PA][32];                              // [token][wave][lane]
    LDS Operand chances[PA][32];
    alignas(16) LDS f32 fades[PA][2][4];                   // [token][odd heads]; no vectors: their parts come from different lanes
    const int g = gid() & 3, sp = gid() >> 2, t0 = gidy() * PA, l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const int end = a.pos + (t0 + PA < a.T ? t0 + PA : a.T);  // past the last token's position
    auto low = [&](int p) { return p + 1 > a.window ? p + 1 - a.window : 0; };
    const int base = low(a.pos + t0) & ~15, span = ((end - base + PA_SPLIT - 1) / PA_SPLIT + 15) & ~15, k0 = base + sp * span, nk = end < k0 + span ? end : k0 + span;
    const int mine = a.pos + t0 + w, lo = low(mine), top = t0 + w < a.T ? mine : -1;  // the keys token w may see: lo .. top
    const int d0 = w * (HD / PA);
    f32 down[PA], big[PA];
    Operand qo[PA][PA_S];
    auto query = [&](int m) { return a.q + ((i64)(t0 + m < a.T ? t0 + m : t0) * HEADS + g * 8 + (r & 7)) * HD + d0; };
#pragma unroll
    for (int m = 0; m < PA; ++m) {
        const f32* q = query(m);
        big[m] = 0;
#pragma unroll
        for (int s = 0; s < PA_S; ++s)
#pragma unroll
            for (int j = 0; j < FA_OP; ++j) big[m] = __builtin_fmaxf(big[m], __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
        big[m] = __builtin_fmaxf(big[m], as_f32(swap16(as_u32(big[m]))));
#endif
        ex[0][w][n][m] = big[m];                           // one exponent for the whole head: its waves' sums are added as they are
    }
    barrier();
#pragma unroll
    for (int m = 0; m < PA; ++m)
#pragma unroll
        for (int v = 0; v < PA; ++v) big[m] = __builtin_fmaxf(big[m], ex[0][v][n][m]);
    barrier();
#pragma unroll
    for (int m = 0; m < PA; ++m) {
        const f32* q = query(m);
        const int ex2 = (int)((as_u32(big[m]) >> 23) & 255) - 126;
        int e = big[m] > 0 ? 15 - ex2 : 0;
        e = e < -100 ? -100 : e > 100 ? 100 : e;
        const f32 up = two_pow(e);
        down[m] = two_pow(-e) * 0.08838834764831845f;      // 1 / sqrt(HD)
#pragma unroll
        for (int s = 0; s < PA_S; ++s)
#pragma unroll
            for (int j = 0; j < FA_OP; ++j) {
                const f32 v = q[s * 16 + fa_col(n, j)] * up;
                const f16 hi = (f16)v;
                qo[m][s][j] = r < 8 ? hi : (f16)(v - (f32)hi);
            }
    }
    f32x8 acc[PA][PA_S];
#pragma unroll
    for (int m = 0; m < PA; ++m)
#pragma unroll
        for (int s = 0; s < PA_S; ++s) acc[m][s] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
    f32 m = -3.4e38f, sum = 0;                             // of token w's heads
    const int seen = t0 + PA < a.T ? PA : a.T - t0;        // tokens there are
    auto run = [&]<bool SPILLED>(int from, int to) {
#pragma unroll 1
    for (int i0 = from; i0 < to; i0 += 16) {
        u32 slot0;
        const f16* kb;
        const f16* vb;
        if constexpr (SPILLED) {
            slot0 = (u32)i0 % M_KV_POS;
            const u64 off = (u64)((u32)i0 / M_KV_POS) * (KV == KV_F16 ? M_KV_BLOCK_BYTES : LESS_BLOCK<KV>);
            kb = (const f16*)(a.old + off);
            vb = (const f16*)(a.old + off + (KV == KV_F16 ? M_KV_K_BYTES : LESS_K_BYTES<KV>));
        } else {
            slot0 = (u32)i0 & ((u32)a.ring - 1);
            kb = a.k;
            vb = a.v;
        }
        const u32 kp = i0 + r < nk ? slot0 + r : slot0;
        Operand ko[PA_S];
        if constexpr (KV == KV_F16) {
            const f16* kr = kb + ((u64)kp * KEYH + (g >> 1)) * HD + d0 + fa_col(n, 0);
#pragma unroll
            for (int s = 0; s < PA_S; ++s) ko[s] = *(const Operand*)(kr + s * 16);
        } else keys_of<KV, PA_S>(qk_rec<KV>(kb, kp, g >> 1), d0, half, ko);
#pragma unroll
        for (int t = 0; t < PA; ++t) if (t < seen) {
            f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int s = 0; s < PA_S; ++s) sc = mmul(ko[s], qo[t][s], sc);
            ex[t][w][n] = sc;
        }
        // the values: under way while the chances are worked out
        f16x4 v4[PA_S][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
            const int first = fa_col(n, q4 * 4), valid = nk - i0 - first;
            const u32 slot = valid > 0 ? slot0 + first : slot0;
            const f16* vg = KV == KV_F16 ? vb + (((u64)(slot >> 2) * KEYH + (g >> 1)) * HD + d0 + r) * 4 : (const f16*)qv_rec<KV>(vb, slot, g >> 1);
#pragma unroll
            for (int s = 0; s < PA_S; ++s) {
                if constexpr (KV == KV_F16) v4[s][q4] = *(const f16x4*)(vg + s * 16 * 4); else v4[s][q4] = kq_values<KV>((const u8*)vg, d0 + r + s * 16);
                if (valid < 4)
#pragma unroll
                    for (int k = 0; k < 4; ++k) if (k >= valid) v4[s][q4][k] = (f16)0;
            }
        }
        barrier();
        if (w < seen) {
            f32x8 s = ex[w][0][n];
#pragma unroll
            for (int v = 1; v < PA; ++v) s += ex[w][v][n];
#pragma unroll
            for (int i = 0; i < 8; ++i) s[i] = whole_score(s[i] + as_f32(xmask<8>(as_u32(s[i]))), down[w]);  // the two parts of the query
            if (i0 < lo || i0 + 15 > top)
#pragma unroll
                for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) < lo || i0 + fa_row(n, i) > top) s[i] = -__builtin_inff();  // no chance, even if there is no other
            f32 mx = -3.4e38f;
#pragma unroll
            for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
            mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
            const f32 mn = __builtin_fmaxf(m, mx), alpha = chance(m - mn);
            f32 ps = 0;
            f16 pv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32 p = chance(s[i] - mn);
                ps += p;
                const f32 v = p * 16384.0f;
                const f16 hi = (f16)v;
                pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
            }
            ps = ps + as_f32(swap16(as_u32(ps)));
            sum = __builtin_fmaf(sum, alpha, ps);
            m = mn;
            if (n < 8) fades[w][n & 1][n >> 1] = alpha;
            Operand to;
#if RDNA4
#pragma unroll
            for (int j = 0; j < 8; ++j) to[j] = pv[j];
            chances[w][n] = to;
#else
#pragma unroll
            for (int i = 0; i < 8; i += 2) {               // lanes 0 .. 15 write; the columns of the others lie between theirs
                const u32 own = __builtin_bit_cast(u32, (f16x2){pv[i], pv[i + 1]}), its = swap16(own);
                const f16x2 x = __builtin_bit_cast(f16x2, own), y = __builtin_bit_cast(f16x2, its);
                to[2 * i] = x.x; to[2 * i + 1] = y.x; to[2 * i + 2] = x.y; to[2 * i + 3] = y.y;
            }
            if (!half) chances[w][r] = to;
#endif
        }
        barrier();
#pragma unroll
        for (int t = 0; t < PA; ++t) if (t < seen) {
#if RDNA4
            const f32x4 e = *(const f32x4*)fades[t][0], o = *(const f32x4*)fades[t][1];
            if (e.x != 1 || e.y != 1 || e.z != 1 || e.w != 1 || o.x != 1 || o.y != 1 || o.z != 1 || o.w != 1)
#pragma unroll
                for (int s = 0; s < PA_S; ++s) acc[t][s] *= (f32x8){e.x, o.x, e.y, o.y, e.z, o.z, e.w, o.w};
            const Operand po = chances[t][n];
#else
            const f32x4 f = *(const f32x4*)fades[t][half];                // component i of a result is head (2 i + half) % 8
            if (f.x != 1 || f.y != 1 || f.z != 1 || f.w != 1)
#pragma unroll
                for (int s = 0; s < PA_S; ++s) acc[t][s] *= (f32x8){f.x, f.y, f.z, f.w, f.x, f.y, f.z, f.w};
            const Operand po = chances[t][r];
#endif
#pragma unroll
            for (int s = 0; s < PA_S; ++s) acc[t][s] = mmul(po, __builtin_bit_cast(Operand, v4[s]), acc[t][s]);
        }
    }
    };
    const int cut = a.first_pos < (u32)nk ? (int)a.first_pos : nk;
    if (k0 < cut) run.template operator()<true>(k0, cut);
    const int win0 = a.first_pos > (u32)k0 ? (int)a.first_pos : k0;
    if (win0 < nk) run.template operator()<false>(win0, nk);
    auto at = [&](int t) { return ((i64)(t0 + t) * PA_SPLIT + sp) * HEADS + g * 8; };
    if (n < 8 && t0 + w < a.T) { a.dots[(at(w) + n) * 2] = m; a.dots[(at(w) + n) * 2 + 1] = sum; }
#pragma unroll
    for (int t = 0; t < PA; ++t) if (t0 + t < a.T)
#pragma unroll
        for (int s = 0; s < PA_S; ++s) {
            const int d = d0 + s * 16 + r;
#if RDNA4
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32 o = acc[t][s][i] + as_f32(swap16(as_u32(acc[t][s][i])));
                if (half == 0) a.part[(at(t) + i) * HD + d] = o;
            }
#else
#pragma unroll
            for (int i = 0; i < 4; ++i) a.part[(at(t) + 2 * i + half) * HD + d] = acc[t][s][i] + acc[t][s][i + 4];
#endif
        }
}
