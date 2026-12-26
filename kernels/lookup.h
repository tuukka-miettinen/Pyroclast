// Kernels of an attention in decode. Included twice by qwen4.cpp, for the rows of one chat and for those of several (--slots), so that the
// kernels for one chat stay what they are. LOOKUP(threads, prefix, name, row): the kernel's head, which leaves an AttnArgs called a.

// b_hist to b_emit and a_list in one group per token, for up to 32,768 blocks. The same choice in the same order.
LOOKUP(256, d_, choose, gid())
    LDS u32 hb[2048];
    LDS u32 w[8][2];
    LDS u32 sel[2];
    const int t = gid(), l = tid(), wave = l >> 5, len = a.pos + t + 1, n = len / 4;
    i32* out = a.list + (i64)t * KEYS;
    i32* blocks = (i32*)a.blocks + (i64)t * TOPB;
    if (n <= TOPB) {
        for (int j = l; j < len; j += 256) out[j] = j;
        for (int j = l; j < n; j += 256) blocks[j] = j;
        return;
    }
    const f32* v = a.score + (i64)t * a.stride;
    u32 th = 0, rem = TOPB;                                // the digits found so far, and how many are still to come from here on
#pragma unroll 1
    for (int level = 0; level < 3; ++level) {
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047;
#pragma unroll
        for (int i = 0; i < 8; ++i) hb[i * 256 + l] = 0;
        barrier();
#pragma unroll 1
        for (int i = l; i < n; i += 2048) {                // eight loads on their way at a time
            f32 f[8];
#pragma unroll
            for (int q = 0; q < 8; ++q) { const int j = i + q * 256; f[q] = v[j < n ? j : 0]; }
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const u32 k = okey(f[q]);
                if (i + q * 256 < n && (k & mask) == th) __atomic_fetch_add(&hb[(k >> sh) & dm], 1u, __ATOMIC_RELAXED);
            }
        }
        barrier();
        u32 b[8], own = 0;                                 // lane l owns bins 2047 - 8 l downwards
#pragma unroll
        for (int i = 0; i < 8; ++i) { b[i] = hb[2047 - l * 8 - i]; own += b[i]; }
        u32 sum = own, pre = before(sum);
        if ((l & 31) == 0) w[wave][0] = sum;
        barrier();
#pragma unroll
        for (int i = 0; i < 7; ++i) { const u32 x = w[i][0]; pre += i < wave ? x : 0; }
        if (pre < rem && pre + own >= rem) {
            u32 r = rem - pre;
            int i = 0;
            while (i < 7 && b[i] < r) r -= b[i++];
            sel[0] = 2047 - l * 8 - i; sel[1] = r;
        }
        barrier();
        th |= sel[0] << sh; rem = sel[1];
        barrier();
    }
    // Now `th` is the smallest key taken and `rem` how many of its ties. A run of blocks per lane keeps the order.
    const int run = (n + 255) / 256;
    u32 gm[4] = {0, 0, 0, 0}, em[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int i = 0; i < run; i += 8) {
        f32 f[8];
#pragma unroll
        for (int q = 0; q < 8; ++q) { const int j = l * run + i + q; f[q] = v[i + q < run && j < n ? j : 0]; }
        u32 g = 0, e = 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const bool in = i + q < run && l * run + i + q < n;
            const u32 k = okey(f[q]);
            g |= (u32)(in && k > th) << q; e |= (u32)(in && k == th) << q;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) if (q == i >> 5) { gm[q] |= g << (i & 31); em[q] |= e << (i & 31); }
    }
    u32 gs = 0, es = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) { gs += __builtin_popcount(gm[i]); es += __builtin_popcount(em[i]); }
    u32 gt = before(gs), eq = before(es);
    if ((l & 31) == 0) { w[wave][0] = gs; w[wave][1] = es; }
    barrier();
#pragma unroll
    for (int i = 0; i < 7; ++i) { const u32 x = w[i][0], y = w[i][1]; gt += i < wave ? x : 0; eq += i < wave ? y : 0; }
#pragma unroll
    for (int q = 0; q < 4; ++q)
        for (u32 m = gm[q] | em[q]; m; m &= m - 1) {
            const int i = __builtin_ctz(m), j = l * run + q * 32 + i;
            const bool above = gm[q] >> i & 1;
            const u32 at = gt + (eq < rem ? eq : rem);
            if (above || eq < rem) {
                blocks[at] = j;
#pragma unroll
                for (int c = 0; c < 4; ++c) out[at * 4 + c] = j * 4 + c;
            }
            if (above) ++gt; else ++eq;
        }
    if (l < len % 4) out[TOPB * 4 + l] = n * 4 + l;
}
// Softmax of one head's row, in place.
LOOKUP(256, a_, soft, gidy())
    LDS f32 r[8];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    f32* p = a.dots + ((i64)t * AH + h) * KEYS;
    f32 v[9], m = -3.4e38f;
#pragma unroll
    for (int i = 0; i < 9; ++i) { const int j = l + i * 256; v[i] = j < n ? p[j] : -3.4e38f; m = v[i] > m ? v[i] : m; }
    auto mx = [&](u32 o) { const f32 f = as_f32(o); m = f > m ? f : m; };
    mx(xmask<1>(as_u32(m))); mx(xmask<2>(as_u32(m))); mx(xmask<4>(as_u32(m))); mx(xmask<8>(as_u32(m))); mx(swap16(as_u32(m)));
    if ((l & 31) == 0) r[l >> 5] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = r[i] > m ? r[i] : m;
    barrier();
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 9; ++i) { v[i] = l + i * 256 < n ? __ocml_exp_f32(v[i] - m) : 0.0f; s += v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += r[i];
    s = 1.0f / s;
#pragma unroll
    for (int i = 0; i < 9; ++i) if (l + i * 256 < n) p[l + i * 256] = v[i] * s;
}
// Weighted sum of `chunk` values for all 16 heads into part[t][chunk][head][256].
LOOKUP(32, a_, val, gidy())
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = KEYS / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * KEYS;
    // A group of four positions at a time (i0 is a multiple of 4), then key by key in the same order as one at a time.
    for (int i = i0; i < i1; i += 4) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;  // the first of four consecutive positions
        const f16* vp = kv_v4(a.kv, a.layer, p) + lane * 8 * 4;
        f16x4 va[8], vb[8];                                // elements lane * 8 + j of both heads, four positions each
#pragma unroll
        for (int j = 0; j < 8; ++j) { va[j] = *(const f16x4*)(vp + j * 4); vb[j] = *(const f16x4*)(vp + (AD + j) * 4); }
        const int m = i1 - i < 4 ? i1 - i : 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= m) break;
#pragma unroll
            for (int h = 0; h < AH; ++h) {
                const f32 w = dots[h * KEYS + i + k];
                const f16x4* v = h < AH / 2 ? va : vb;
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[h][0][j] += (f32)v[j][k] * w; acc[h][1][j] += (f32)v[4 + j][k] * w; }
            }
        }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
