// v_mul for picture readers whose matrices add something (EYES_BIAS): Muse's and DeepSeek's. Included after eyes.h.
#pragma once
// As v_gemm of eyes.h: inputs in f32, split in two bf16 numbers each. Both halves meet the weights in one go, which are then fetched
// once instead of twice; fetching is what takes the time here.
KERNEL WG(128) void v_mul(VGemmArgs a) {
    LDS f16x8 x[2][4][128], w[4][128];                     // [half][8 columns][patch], [8 columns][row]
    const int t0 = gid() * 128, r0 = gidy() * 128, l = tid(), wave = l >> 5, n = l & 15, tw = (wave & 1) * 64, rw = (wave >> 1) * 64;
    typedef u16 u16x8 __attribute__((ext_vector_type(8)));
    Acc<4, 4> c;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) c.c[j][i] = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
    for (int k0 = 0; k0 < a.K; k0 += 32) {
#pragma unroll
        for (int q = l; q < 512; q += 128) {
            const int t = q >> 2, part = q & 3;
            u16x8 hi = {0, 0, 0, 0, 0, 0, 0, 0}, lo = hi;
            if (t0 + t < a.T) {
                const f32x8 v = *(const f32x8*)(a.x + (i64)(t0 + t) * a.K + k0 + part * 8);
#pragma unroll
                for (int i = 0; i < 8; ++i) { hi[i] = to_bf16(v[i]); lo[i] = to_bf16(v[i] - as_f32((u32)hi[i] << 16)); }
            }
            x[0][part][t] = __builtin_bit_cast(f16x8, hi);
            x[1][part][t] = __builtin_bit_cast(f16x8, lo);
        }
#pragma unroll
        for (int q = l; q < 512; q += 128) {
            const int r = q >> 2, part = q & 3;
            f16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
            if (r0 + r < a.N) v = *(const f16x8*)((const f16*)a.w + (i64)(r0 + r) * a.K + k0 + part * 8);
            w[part][r] = v;
        }
        barrier();
        if (t0 + tw < a.T)
#pragma unroll
            for (int st = 0; st < 2; ++st) {
                auto get = [&](const f16x8 (&m)[4][128], int row) {
#if RDNA4
                    return m[st * 2 + ((l >> 4) & 1)][row];
#else
                    Operand o; o.lo = m[st * 2][row]; o.hi = m[st * 2 + 1][row]; return o;
#endif
                };
                Operand fb[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) fb[i] = get(w, rw + i * 16 + n);
#pragma unroll
                for (int half = 1; half >= 0; --half)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const Operand fa = get(x[half], tw + j * 16 + n);
#pragma unroll
                        for (int i = 0; i < 4; ++i) c.c[j][i] = mmul_b(__builtin_bit_cast(OperandB, fa), __builtin_bit_cast(OperandB, fb[i]), c.c[j][i]);
                    }
            }
        barrier();
    }
    gemm_out<2>(c, [&](int t, int r, f32 v) {
        if (t0 + t >= a.T || r0 + r >= a.N) return;
        const i64 i = (i64)(t0 + t) * a.N + r0 + r;
        v += a.bias[r0 + r];
        if (a.add) a.add[i] += v; else a.y[i] = v;
    });
}
