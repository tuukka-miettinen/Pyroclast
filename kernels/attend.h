// The attention itself. Included twice by nemochonk.cpp, for one chat and for several (--slots), so that the kernels for one chat stay
// what they are. ATTN_KERNEL opens a kernel; `a` is what the group's row works on.
// q . k for `chunk` keys and all 16 heads. list == null: every position so far.
ATTN_KERNEL(32, dot)
    const int t = gidy(), lane = tid(), n = keys_of(a, t), i0 = gid() * a.chunk;
    if (i0 >= n) return;
    f32 q[AH][8];
#pragma unroll
    for (int h = 0; h < AH; ++h) {
        const f32x4* p = (const f32x4*)(a.q + ((i64)t * AH + h) * AD + lane * 8);
        const f32x4 u = p[0], v = p[1];
#pragma unroll
        for (int i = 0; i < 4; ++i) { q[h][i] = u[i]; q[h][4 + i] = v[i]; }
    }
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    f32* out = a.dots + (i64)t * AH * TOPN;
#pragma unroll 4
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 k = *(const f16x8*)(kv_k(a.kv, a.layer, p) + lane * 8);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (f32)k[j];
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * TOPN + i] = mine;
    }
}
// Softmax of one head's row, in place.
ATTN_KERNEL(256, soft)
    LDS f32 r[8];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t);
    f32* p = a.dots + ((i64)t * AH + h) * TOPN;
    f32 v[8], m = -3.4e38f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int j = l + i * 256; v[i] = j < n ? p[j] : -3.4e38f; m = v[i] > m ? v[i] : m; }
    auto mx = [&](u32 o) { const f32 f = as_f32(o); m = f > m ? f : m; };
    mx(xmask<1>(as_u32(m))); mx(xmask<2>(as_u32(m))); mx(xmask<4>(as_u32(m))); mx(xmask<8>(as_u32(m))); mx(swap16(as_u32(m)));
    if ((l & 31) == 0) r[l >> 5] = m;
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = r[i] > m ? r[i] : m;
    barrier();
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { v[i] = l + i * 256 < n ? __ocml_exp_f32(v[i] - m) : 0.0f; s += v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += r[i];
    s = 1.0f / s;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (l + i * 256 < n) p[l + i * 256] = v[i] * s;
}
// Weighted sum of `chunk` values for all 16 heads into part[t][chunk][head][256].
ATTN_KERNEL(32, val)
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    const int chunks = (TOPN + a.chunk - 1) / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * TOPN;
#pragma unroll 8
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * TOPN + i] : i;
        const f16x8 v = *(const f16x8*)(kv_v(a.kv, a.layer, p) + lane * 8);
        const f32x4 v0 = {(f32)v[0], (f32)v[1], (f32)v[2], (f32)v[3]}, v1 = {(f32)v[4], (f32)v[5], (f32)v[6], (f32)v[7]};
#pragma unroll
        for (int h = 0; h < AH; ++h) { const f32 w = dots[h * TOPN + i]; acc[h][0] += v0 * w; acc[h][1] += v1 * w; }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
