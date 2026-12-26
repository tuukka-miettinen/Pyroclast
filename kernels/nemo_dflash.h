// TensorFold's NemoChonk DFlash2 linear block drafter. All target layers,
// verification, penalties and sampling remain in the main graph.
struct FlashArgs {
    const float *x;
    const u16 *w;
    float *y;
    const float *aux;
    int rows, width, cols, offset;
};
struct FlashRange {
    float *history;
    int start, old, n, fresh;
};
struct FlashGroup { FlashArgs a; FlashRange lanes[8]; };
DEV float flash_weight(u16 v) { return as_f32((u32)v << 16); }

// Each confirmed position contributes five normalized post-block readouts.
// Keep extra rows for unconfirmed tokens in a speculative pass.
KERNEL WG(256) void flash_tap(FlashArgs a) {
    const int t = gid();
    float *out = a.y + ((a.offset + t) % 72 * 5 + a.cols) * H;
    for (int j = tid(); j < H; j += 256) {
        const int i = t * H + j;
        out[j] = a.width == 2 ? (float)((const f16*)a.x)[i] : a.x[i];
    }
}

// Round once per element with the original BF16 nearest-even conversion.
// Pack a zero-padded 16 x 16 tile so every wave reads adjacent words.
KERNEL WG(256) void flash_pack(FlashArgs a) {
    // Consecutive launches may append to the final, partial tile.
    const int col = gid()*16 + tid()%16;
    const int t = (int)(gidy()*16 + tid()/16) - a.cols%16;
    if (t < 0) return;
    const int row = a.offset >= 0 ? (a.offset + t) % 72 : t;
    const u32 u = t < a.rows ? as_u32(a.x[row * a.width + col]) : 0;
    ((u16*)a.y)[((a.cols/16+gidy())*a.width/16 + gid())*256 + tid()] = (u16)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Each slot retains only the unrotated keys and values of confirmed
// target positions. Restore the overlap and record the fresh projections
// before applying the current window's rotary positions.
KERNEL WG(256) void flash_history(FlashGroup g) {
    const auto &a = g.a;
    const auto &q = g.lanes[gidy()];
    const int t = gid();
    if (t >= q.n + 16) return;
    float *history = q.history + (a.offset*64 + (q.start+t)%64)*1024;
    // Projection batch = draft blocks followed by new context only.
    const int source = t < q.n ? a.width+q.fresh+t-q.old : gidy()*16+t-q.n;
    const float *src = t < q.old ? history : a.x + source*1024;
    float *dst = a.y + (gidy()*80+t)*1024;
#pragma unroll
    for (int i = tid(); i < 1024; i += 256) {
        const float v = src[i];
        dst[i] = v;
        if (t >= q.old && t < q.n) history[i] = v;
    }
}

// Four waves reduce the K dimension in the same order at every
// batch size. Reuse the weights across M consecutive row tiles.
template<int M> DEV void flash_tiles(FlashArgs a) {
    LDS float partial[M][4][8][32];
    const int wave = tid()/32, lane = tid()%32, col = 16*gidy() + lane%16;
    const int off = (lane%16)*16 + (RDNA4 ? (lane/16)*8 : 0);
    const u16* x = (const u16*)a.x + gid()*M*16*a.width + off;
    const u16* w = a.w + gidy()*16*a.width + off;
    f32x8 acc[M] = {};
#pragma unroll (M == 1 ? 8 : 4)
    for (int k = wave * 16; k < a.width; k += 64) {
        const OperandB weight = *(const OperandB*)(w + k * 16);
#pragma unroll
        for (int j=0; j<M; ++j) {
            const OperandB v = *(const OperandB*)(x + k * 16 + j*16*a.width);
            acc[j] = mmul_b(v, weight, acc[j]);
        }
    }
#pragma unroll
    for (int j=0; j<M; ++j) {
#pragma unroll
        for (int i = 0; i < 8; ++i) partial[j][wave][i][lane] = acc[j][i];
    }
    barrier();
    if (wave < M) {
#pragma unroll
        for (int i=0; i<8; ++i) {
            const int r = mm_token(16*(gid()*M + wave), lane, i);
            if (r < a.rows) a.y[r*a.cols+col] =
                (partial[wave][0][i][lane] + partial[wave][1][i][lane]) +
                (partial[wave][2][i][lane] + partial[wave][3][i][lane]);
        }
    }
}
KERNEL WG(128) void flash_linear(FlashArgs a) { flash_tiles<1>(a); }
KERNEL WG(128) void flash_rows2(FlashArgs a) { flash_tiles<2>(a); }
KERNEL WG(128) void flash_rows4(FlashArgs a) { flash_tiles<4>(a); }

KERNEL WG(256) void flash_norm(FlashArgs a) {
    LDS float sums[8];
    const int t = gid(), l = tid();
    float ss = 0;
    for (int j = l; j < H; j += 256) {
        float v = a.x[t * H + j];
        ss += v * v;
    }
    ss = lane_sum<32>(ss);
    if (!(l & 31)) sums[l / 32] = ss;
    barrier();
    ss = 0;
    for (int i = 0; i < 8; ++i) ss += sums[i];
    const float scale = rsqrt(ss / H + 1e-6f);
    for (int j = l; j < H; j += 256) a.y[t * H + j] = a.x[t * H + j] * scale * flash_weight(a.w[j]);
}

// One dynamic correction per group of 16 channels, four causal taps on
// each side of attention and of the feed-forward layer.
KERNEL WG(256) void flash_conv(FlashArgs a) {
    const int t = gid(), side = a.offset;
    for (int j = tid(); j < H; j += 256) {
        float v = 0;
        for (int d = 0; d < 4 && d <= t % 16; ++d) {
            const int k = side * 4 + d;
            v += (flash_weight(a.w[k * H + j]) + a.aux[(t * 8 + k) * (H / 16) + j / 16]) * a.x[(t - d) * H + j];
        }
        if (side) a.y[t * H + j] += v;
        else a.y[t * H + j] = v;
    }
}
KERNEL WG(256) void flash_act(FlashArgs a) {
    const int i = gid() * 256 + tid();
    a.y[i] = silu(a.x[i]) * a.aux[i];
}

extern "C" __attribute__((device)) float __ocml_cos_f32(float);
extern "C" __attribute__((device)) float __ocml_sin_f32(float);
KERNEL WG(32) void flash_heads(FlashGroup g) {
    const auto &a = g.a;
    const int n = g.lanes[gidy()].n;
    const bool query = a.width == 24;
    if (!query && (int)gid() >= (n+16)*8) return;
    const int offset = query ? n : 0;
    const int i = (gidy()*(query ? 16*24 : 80*8) + gid())*128, l = tid();
    float ss = 0, v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = a.x[i + 32*j + l]; ss += v[j]*v[j]; }
    const float scale = rsqrt(lane_sum<32>(ss) / 128 + 1e-6f);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= scale * flash_weight(a.w[32*j + l]);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int col = 32*j + l;
        const float angle = a.cols ? (offset + (int)gid() / a.width) * __ocml_exp_f32(-0.1439115683f * col) : 0.f;
        const float c = __ocml_cos_f32(angle), s = __ocml_sin_f32(angle);
        a.y[i + col] = c*v[j] - s*v[j+2];
        a.y[i + col + 64] = s*v[j] + c*v[j+2];
    }
}

// Each query sees the recent target rows and the entire 16-token draft block.
KERNEL WG(32) void flash_attention(FlashGroup g) {
    const auto &a = g.a;
    const int h = gid() % 24, l = tid(), rows = g.lanes[gidy()].n + 16;
    const int base = (gidy()*16*24 + gid())*128;
    const float *q = a.x + base;
    const int at = gidy()*80*1024 + h/3*128;
    const float *key = (const float*)a.w + at;
    const float *value = a.aux + at;
    float sum[4] = {}, z = 0, top = -3.4e38f;
    for (int t = 0; t < rows; ++t) {
        float dot = 0;
#pragma unroll
        for (int d = 0; d < 4; ++d) dot += q[l+32*d] * key[t*1024+l+32*d];
        dot = lane_sum<32>(dot) * 0.08838834765f;
        const float next = dot > top ? dot : top;
        const float old = __ocml_exp_f32(top - next), add = __ocml_exp_f32(dot - next);
        top = next;
        z = z * old + add;
#pragma unroll
        for (int d = 0; d < 4; ++d) sum[d] = sum[d]*old + add*value[t*1024+l+32*d];
    }
#pragma unroll
    for (int d = 0; d < 4; ++d) a.y[base+l+32*d] = sum[d]/z;
}
KERNEL WG(256) void flash_embed(FlashArgs a) {
    const u32 token = gid() == 0 ? a.offset : 999;
    for (int j = tid(); j < H; j += 256) {
        const u8 *block = (const u8*)a.w + ((u64)token * 96 + j/32) * 34;
        a.y[gid()*H+j] = (float)*(const f16*)block * (float)(i8)block[2+j%32];
    }
}
