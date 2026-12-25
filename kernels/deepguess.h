// DeepSeek's guesser ("DSpark"): three layers of its own that guess five tokens at once, from what the model's last three layers got to see.
// Included by deepseek.cpp. The guesses are checked by the model, so nothing here has to be exact: the large bf16 matrices are kept in 8 bits.
#pragma once
static constexpr int GT = 5, GX = 3, GE = 128;             // tokens of a block; experts per token and per layer
static constexpr int VOCAB = 129280, RANK = 256;
#define GSLOT ((i64)H * XM / 32 * 17 * 3)                  // an expert: gate, up, down in MXFP4, 16 bytes per block, then all their scales

// The mean of the four streams, one of three for each token: y [token][3][H].
struct TapArgs { const f32* st; f32* y; i32 at, pad; };
KERNEL WG(256) void g_tap(TapArgs a) {
    const i64 t = gid();
    const f32* st = a.st + t * WIDE;
    f32* y = a.y + (t * 3 + a.at) * H;
#pragma unroll
    for (int i = tid(); i < H; i += 256) y[i] = 0.25f * ((st[i] + st[H + i]) + (st[2 * H + i] + st[3 * H + i]));
}
// All three together become one row.
#define MAINS(T) KERNEL WG(480) void g_main_t##T(MulArgs a) { part_mul<Q8, T, 3 * H, 32, 15, 4>(Part{a.w, a.n, 0}, gid(), a.x, a.y, a.stride); }
PER_T(MAINS)
struct GNormArgs { const f32* x; const f32* w; f32* y; };
KERNEL WG(256) void g_norm(GNormArgs a) {
    LDS f32 sums[8];
    const int l = tid();
    const i64 o = (i64)gid() * H;
    f32 v[PARTS], s = 0;
#pragma unroll
    for (int i = 0; i < PARTS; ++i) { v[i] = a.x[o + i * 256 + l]; s += v[i] * v[i]; }
    s = lane_sum<32>(s);
    if ((l & 31) == 0) sums[l >> 5] = s;
    barrier();
    s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s += sums[i];
    s = rsqrt(s * (1.0f / H) + EPS);
#pragma unroll
    for (int i = 0; i < PARTS; ++i) a.y[o + i * 256 + l] = v[i] * s * a.w[i * 256 + l];
}
// ---------------------------------------------------------------- a layer: as the model's own, for the five tokens of a block
KERNEL WG(160) void g_qb(MulArgs a) { part_mul<Q8, GT, QR, 8, 5, 4>(Part{a.w, a.n, 0}, gid(), a.x, a.y, a.stride); }
KERNEL WG(128) void g_outa(MulArgs a) {
    const i64 r0 = (i64)gid() * 4;
    mulv<Q8, GT, 32, 4, 4>(a.x + (r0 >> 10) * 4096, HEADS * HD, [&](int q) { return part_row<Q8, 4096>(a.w, a.n, r0 + q); }, [&](auto sum) {
        const int j = tid();
        if (j < 4 * GT) a.y[(i64)(j % GT) * a.stride + r0 + j / GT] = sum(j / GT, j % GT);
    });
}
KERNEL WG(256) void g_outb(MulArgs a) { part_mul<Q8, GT, 8192, 32, 8, 4>(Part{a.w, a.n, 0}, gid(), a.x, a.y, a.stride); }
// Every token of the block looks at the 128 positions before the block, from n0 on, and at the whole block.
KERNEL WG(128) void g_attn(AttnArgs a) { attn<f32, GT>(a); }
KERNEL WG(160) void g_gates(GateArgs a) {
    const int g = gid();
    if (g < GE / 4) { part_mul<BF16P, GT, H, 32, 5, 4>(Part{a.gate, GE, 0}, g, a.x, a.logits, GE); return; }
    const i64 r0 = (i64)(g - GE / 4) * 2;
    mulv<Q8, GT, 32, 5, 4>(a.x, H, [&](int q) { return part_row<Q8, H>(a.w, 2 * XM, (q & 1 ? XM : 0) + r0 + (q >> 1)); }, [&](auto sum) {
        const int j = tid();
        if (j < 2 * GT) a.mid[(i64)(j % GT) * XM + r0 + j / GT] = meet(sum(j / GT * 2, j % GT), sum(j / GT * 2 + 1, j % GT));
    });
}
struct GRoute { u32 ids[GX]; f32 wts[GX]; i32 slots[GX]; };
struct GRouteArgs { const f32* logits; const f32* bias; const i32* table; GRoute* route; u32* told; };  // told: which ones were chosen, for the CPU
KERNEL WG(32) void g_route(GRouteArgs a) {
    const int t = gid();
    u32 ids[GX]; f32 wts[GX];
    choose_of<GE, GX>(a.logits + t * GE, a.bias, ids, wts);
    if (tid() == 0)
#pragma unroll
        for (int k = 0; k < GX; ++k) { a.route[t].ids[k] = ids[k]; a.route[t].wts[k] = wts[k]; a.route[t].slots[k] = a.table[ids[k]]; a.told[t * GX + k] = ids[k]; }
}
// Experts that are not in VRAM are left out: the guess becomes a little worse.
struct GFfnArgs { const u8* arena; const GRoute* route; const f32* x; f32* y; const u8* w; const f32* mid; f32* u; };
DEV const u8* g_expert(const GFfnArgs& a, int e) { const i32 s = a.route[e / GX].slots[e % GX]; return s < 0 ? (const u8*)0 : a.arena + s * GSLOT; }
// y [token * 3 + rank][gate | up]
KERNEL WG(32) void g_ffn1(GFfnArgs a) {
    const int g = gid(), e = g / (2 * XM / 4);
    const u8* p = g_expert(a, e);
    if (!p) return;
    f32* y = a.y + (i64)e * 2 * XM;
    gemv<MX4, 32, 5, 4, 1, false>(p, p + GSLOT / 17 * 16, a.x + (i64)(e / GX) * H, g % (2 * XM / 4), 2 * XM, [&](int r, f32 v) { y[r] = v; });
}
KERNEL WG(256) void g_meet(GFfnArgs a) {                    // x -> y [token * 3 + rank][XM]
    const i64 e = gid();
#pragma unroll
    for (int i = tid(); i < XM; i += 256) a.y[e * XM + i] = meet(a.x[e * 2 * XM + i], a.x[e * 2 * XM + XM + i]);
}
KERNEL WG(288) void g_ffn2(GFfnArgs a) {
    int g = gid();
    if (g < H / 16) { part_mul<Q8, GT, XM, 8, 9, 4>(Part{a.w, H, 0}, g, a.mid, a.u, H); return; }
    g -= H / 16;
    const int e = g / (H / 16);
    const u8* p = g_expert(a, e);
    if (!p) return;
    f32* y = a.y + (i64)e * H;
    gemv<MX4, 8, 1, 4, 9, false>(p + GSLOT / 51 * 32, p + GSLOT / 17 * 16 + GSLOT / 51 * 2, a.x + (i64)e * XM, g % (H / 16), H, [&](int r, f32 v) { y[r] = v; });
}
KERNEL WG(256) void g_merge(GFfnArgs a) {                   // x: the experts' results; added to u
    const int t = gid(), l = tid();
    const GRoute r = a.route[t];
#pragma unroll
    for (int i = l; i < H; i += 256) {
        f32 v = a.u[(i64)t * H + i];
#pragma unroll
        for (int k = 0; k < GX; ++k) if (r.slots[k] >= 0) v += r.wts[k] * a.x[((i64)t * GX + k) * H + i];
        a.u[(i64)t * H + i] = v;
    }
}
// ---------------------------------------------------------------- the guesses, one after the other: the model's own head, plus what usually follows a token
// `w1`: a row of 256 bf16 numbers per token, in RAM; `w2`: 8 bits, what they add to the scores. Leaves each group's best score, where it is,
// and the sum for the softmax. g_best draws together, says how sure the guesser is (x: the token's state before the last norm) and passes the token on.
// The model's own draw adds a random number to every score and takes the highest (s_gum). With `inv_temp` > 0 the guesser adds the very same
// ones, those of `u`: what looks alike to both is then drawn alike. A guess still only counts if it is the model's own draw.
struct MarkovArgs { const f32* logits; const u8* w2; const u16* w1; const f32* conf; const f32* x; u32* token; f32* part; u32* host; f32 inv_temp, u; };
#define MROWS 1024
DEV f32 luck(u32 token, f32 u) {                           // what s_gum adds for this token
    const f32 w = ((f32)rnd(token, 0x9E3779B9u, as_u32(u)) + 0.5f) * 2.3283062e-10f;
    return -__ocml_log_f32(-__ocml_log1p_f32(w < 0.99999994f ? -w : -0.99999994f));
}
KERNEL WG(256) void g_markov(MarkovArgs a) {
    LDS f32 e[RANK], best[8], sums[8];
    LDS u32 where[8];
    const int l = tid();
    e[l] = as_f32((u32)a.w1[(i64)a.token[0] * RANK + l] << 16);
    barrier();
    f32 v[MROWS / 256];
#pragma unroll 1
    for (int r = 0; r < MROWS / 256; ++r) {
        const i64 row = (i64)gid() * MROWS + r * 256 + l;
        if (row >= VOCAB) { v[r] = -__builtin_inff(); continue; }
        f32 all = a.logits[row];
#pragma unroll 1
        for (int b = 0; b < RANK / 32; ++b) {
            const u32x4* p = (const u32x4*)(a.w2 + row * RANK + b * 32);
            const u32x4 w0 = p[0], w1 = p[1];
            const f32 sc = (f32)((const f16*)(a.w2 + (i64)VOCAB * RANK))[row * (RANK / 32) + b];
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 q = i < 4 ? w0[i & 3] : w1[i & 3];
                const f32* x = e + b * 32 + i * 4;
                d += (f32)(i32)(i8)q * x[0]; d += (f32)(i32)(i8)(q >> 8) * x[1]; d += (f32)(i32)(i8)(q >> 16) * x[2]; d += (f32)((i32)q >> 24) * x[3];
            }
            all += d * sc;
        }
        v[r] = all;
    }
    f32 top = v[0];                                        // the best score, for the sum
#pragma unroll
    for (int r = 1; r < MROWS / 256; ++r) top = v[r] > top ? v[r] : top;
    top = other_max<1>(top); top = other_max<2>(top); top = other_max<4>(top); top = other_max<8>(top);
    { const f32 o = as_f32(swap16(as_u32(top))); top = o > top ? o : top; }
    if ((l & 31) == 0) sums[l >> 5] = top;
    f32 key[MROWS / 256];
#pragma unroll
    for (int r = 0; r < MROWS / 256; ++r) key[r] = a.inv_temp > 0 ? v[r] * a.inv_temp + luck(gid() * MROWS + r * 256 + l, a.u) : v[r];
    f32 m = key[0];
    u32 at = gid() * MROWS + l;
#pragma unroll
    for (int r = 1; r < MROWS / 256; ++r) if (key[r] > m) { m = key[r]; at = gid() * MROWS + r * 256 + l; }
    auto merge = [&](u32 om, u32 oa) { const f32 o = as_f32(om); if (o > m || (o == m && oa < at)) { m = o; at = oa; } };
    merge(xmask<1>(as_u32(m)), xmask<1>(at)); merge(xmask<2>(as_u32(m)), xmask<2>(at)); merge(xmask<4>(as_u32(m)), xmask<4>(at));
    merge(xmask<8>(as_u32(m)), xmask<8>(at)); merge(swap16(as_u32(m)), swap16(at));
    if ((l & 31) == 0) { best[l >> 5] = m; where[l >> 5] = at; }
    barrier();
#pragma unroll
    for (int i = 0; i < 8; ++i) { if (best[i] > m || (best[i] == m && where[i] < at)) { m = best[i]; at = where[i]; } top = sums[i] > top ? sums[i] : top; }
    f32 z = 0;
#pragma unroll
    for (int r = 0; r < MROWS / 256; ++r) z += __ocml_exp_f32(v[r] - top);
    z = lane_sum<32>(z);
    barrier();
    if ((l & 31) == 0) sums[l >> 5] = z;
    barrier();
    if (l == 0) {
        z = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) z += sums[i];
        f32* p = a.part + gid() * 4;
        p[0] = top; p[1] = as_f32(at); p[2] = z; p[3] = m;
    }
}
KERNEL WG(256) void g_best(MarkovArgs a) {
    LDS f32 conf[8];
    const int l = tid();
    f32 c = a.conf[H + l] * as_f32((u32)a.w1[(i64)a.token[0] * RANK + l] << 16);
#pragma unroll
    for (int i = 0; i < PARTS; ++i) c += a.conf[i * 256 + l] * a.x[i * 256 + l];
    c = lane_sum<32>(c);
    if ((l & 31) == 0) conf[l >> 5] = c;
    barrier();
    if (l != 0) return;
    c = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) c += conf[i];
    const int n = (VOCAB + MROWS - 1) / MROWS;
    f32 m = a.part[0], k = a.part[3], z = 0;
    u32 at = as_u32(a.part[1]);
#pragma unroll 1
    for (int g = 1; g < n; ++g) { m = a.part[g * 4] > m ? a.part[g * 4] : m; if (a.part[g * 4 + 3] > k) { k = a.part[g * 4 + 3]; at = as_u32(a.part[g * 4 + 1]); } }
#pragma unroll 1
    for (int g = 0; g < n; ++g) z += a.part[g * 4 + 2] * __ocml_exp_f32(a.part[g * 4] - m);
    a.token[1] = at;
    a.host[1] = as_u32(1.0f / z);
    a.host[2] = as_u32(c);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.host, at);
}
