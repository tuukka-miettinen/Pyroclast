// The recurrence of one head over the tokens of a pass. Single chats, packed spans and --slots share the loop so that
// the kernels for one chat stay what they are.
// GDP_NAME: the function; GDP_HEAD: the head; GDP_FROM: the state before the first token; GDP_TO(t): where the state after token t goes.
#ifndef GDP_START
#define GDP_START 0
#define GDP_END a.T
#endif
DEV void GDP_NAME {
    LDS f32 c[704];                                        // q 128 | k 3 x 128 | v 3 x 64
    LDS f32 o[DV];
    const int h = GDP_HEAD, l = tid(), wave = l >> 5, lane = l & 31;
    int chan[3]; f32 s0[3], s1[3], s2[3], w[3][4];
    const f32* conv_in = (const f32*)(GDP_FROM + a.c_off);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int i = l + j * 256;
        if (i >= 704) break;
        int ch;
        if (i < 128) ch = GQ + h * DK + i;
        else if (i < 512) ch = GK + (((i - 128) >> 7) * HEADS + h) * DK + ((i - 128) & 127);
        else ch = GV + (((i - 512) >> 6) * HEADS + h) * DV + ((i - 512) & 63);
        chan[j] = ch;
        const f32* p = conv_in + ch * 3;
        s0[j] = p[0]; s1[j] = p[1]; s2[j] = p[2];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[j][q] = a.conv[ch * 4 + q];
    }
    const i64 base = ((i64)h * DV + wave * 8) * DK + lane * 4;
    f32x4 s[8];
    const f32* ssm_in = (const f32*)(GDP_FROM + a.s_off);
#pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = *(const f32x4*)(ssm_in + base + r * DK);
#pragma unroll 1
    for (int t = GDP_START; t < GDP_END; ++t) {
        const f32* xt = a.x + (i64)t * GDIM;
        u8* next = GDP_TO(t);
        f32* conv_out = (f32*)(next + a.c_off);
        f32* ssm_out = (f32*)(next + a.s_off);
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int i = l + j * 256;
            if (i >= 704) break;
            const f32 x = xt[chan[j]];
            c[i] = silu(s0[j] * w[j][0] + s1[j] * w[j][1] + s2[j] * w[j][2] + x * w[j][3]);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = x;
            f32* d = conv_out + chan[j] * 3;
            d[0] = s0[j]; d[1] = s1[j]; d[2] = x;
        }
        barrier();
        const f32 decay = __ocml_exp_f32(a.a_neg[h] * softplus(xt[GALPHA + h] + a.dt_bias[h]));
#pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay;
#pragma unroll
        for (int u = 0; u < HH; ++u) {
            const f32* kp = c + 128 + u * 128 + lane * 4;
            f32x4 k = {kp[0], kp[1], kp[2], kp[3]};
            k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
            const f32 beta = sigmoid(xt[GBETA + u * HEADS + h]);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * ((c[512 + u * 64 + wave * 8 + r] - mem) * beta);
            }
        }
        const f32* qp = c + lane * 4;
        f32x4 q = {qp[0], qp[1], qp[2], qp[3]};
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const f32 y = lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
            if (lane == 0) o[wave * 8 + r] = y;
            *(f32x4*)(ssm_out + base + r * DK) = s[r];
        }
        barrier();
        if (wave == 0) {
            const int d0 = h * DV + lane * 2;
            const f32 g0 = o[lane * 2] * silu(xt[GGATE + d0]), g1 = o[lane * 2 + 1] * silu(xt[GGATE + d0 + 1]);
            const f32 n = rsqrt(lane_sum<32>(g0 * g0 + g1 * g1) / DV + a.eps);
            f32* out = a.out + (i64)t * HEADS * DV;
            out[d0] = g0 * n * a.norm[d0];
            out[d0 + 1] = g1 * n * a.norm[d0 + 1];
        }
    }
}
#undef GDP_START
#undef GDP_END
#undef GDP_NAME
#undef GDP_HEAD
#undef GDP_FROM
#undef GDP_TO
