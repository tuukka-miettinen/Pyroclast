// Included for the f16 keys and values and, by kvless.h, for those with fewer bits: idx_at says where the indexer's keys are.
SEARCH_KERNEL(32, p_idx_tiles, ATTN_ARGS) {
    const int n = tid(), r = n & 15, j0 = gid() * 16;
    if (j0 >= a.pos + a.T) return;
    const f16* base = idx_at(a, j0) + r * ID + fa_col(n, 0);   // 16 keys never cross a 4096 block
    const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};           // a matrix unit rounds its sum 8 times: the long sums stay outside
    Operand k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = *(const Operand*)(base + j * 16);
    auto token = [&](int t) { return t < a.T ? t : a.T - 1; };
#pragma unroll 1
    for (int t1 = 0; t1 < a.T; t1 += 16) {
        const f16* qp = (const f16*)a.x + (i64)token(t1 + r) * IH * ID + fa_col(n, 0);
        f32x8 tot = zero;
#pragma unroll
        for (int h = 0; h < IH; ++h) {
            f32x8 d = zero;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += mmul(*(const Operand*)(qp + h * ID + j * 16), k[j], zero);
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[i] += a.iw[token(t1 + fa_row(n, i)) * IH + h] * (d[i] > 0 ? d[i] : 0);
            __asm__ volatile("" ::: "memory");             // one head's queries at a time: registers
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) { const int t = t1 + fa_row(n, i); if (t < a.T && j0 + r <= a.pos + t) a.score[(i64)t * a.stride + j0 + r] = tot[i]; }
    }
}
