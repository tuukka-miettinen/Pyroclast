// Pyroclast GPU kernels for Qwen4 35B-A3B on RDNA 2, 3 and 4 (wave32).
//
// Decode kernels (d_*) run 1 to 6 tokens, FP32 throughout, and are queued whole tokens ahead of the GPU.
// Prompt kernels (p_*) run many tokens with f16 activations on the matrix units, FP32 sums.
//
// The weights the file stores as bf16 are f16 here, multiplied by one power of two per matrix (`scale` takes it back out):
// the same values, in a format that both the vector and the matrix units take as it is.
#include "gemm.h"
#include "sample.h"
#include "tiles.h"
#include "mulv.h"

// The sizes of the two models: Qwen3.8-Flash-Next (NEXT, build.rs compiles this file for it once more) and Qwen4 35B-A3B.
#ifdef NEXT
static constexpr int H = 2560, LOW = 320, HV = 48, AH = 24, EXPERTS = 512, KX = 10, XM = 640, ATTNS = 12;
#else
static constexpr int H = 2048, LOW = 256, HV = 32, AH = 16, EXPERTS = 256, KX = 8, XM = 512, ATTNS = 10;
#endif
static constexpr int STREAMS = 4, WIDE = STREAMS * H;
// How a matrix with H columns is shared out (see mulv): lanes per row, waves, threads of a group, row steps for n rows per group.
#ifdef NEXT
#define HL 16
#define HN 5
#else
#define HL 32
#define HN 2
#endif
#define HG (HN * 32)
#define HR(n) ((n) * HL / 32)
static constexpr int GH = H / 8, GW = GH / 32;             // threads and waves of a group that goes over the whole width, 8 values per thread
static constexpr int HK = 16, D = 128;                     // linear attention: HV value heads, key heads, their width
static constexpr int GCONV = (2 * HK + HV) * D, GZ = GCONV, GBETA = GZ + HV * D, GALPHA = GBETA + HV, GDIM = GALPHA + HV; // its projection: q 2048 | k 2048 | v | gate | beta | alpha
static constexpr int AK = 2, AD = 256, IH = 4, ID = 128;   // attention: AH query heads, key heads, width; indexer
static constexpr int PK = AH * 2 * AD, PV = PK + AK * AD, PIQ = PV + AK * AD, PIK = PIQ + IH * ID, ADIM = PIK + ID; // its projection: AH x (query 256 | gate 256) | k | v | indexer query | indexer key
static constexpr int TOPB = 512, KEYS = 2304;              // blocks of 4 positions a token attends to; room for their positions and the open block
#define RING 7
TOP(b, 512, 4)

// Rows come in groups, so that what belongs together is computed by the same wave (model.rs lays the weights out like this):
// four streams of a mixing gate by 16, an expert's gate and up by 32.
DEV int mix_row(int s, int h) { return (h >> 4) * 64 + s * 16 + (h & 15); }
DEV int pair_row(int up, int r) { return (r >> 5) * 64 + up * 32 + (r & 31); }

// One expert slot: gate and up [1024][2048] i8, their scales, down [2048][512] i8, its scales. Both matrices lie in tiles of
// 256 rows x 64 columns, the pieces the matrix units take at a time.
#define X1 (2u * XM * H)
#define X1S (X1 / 16u)
#define X2 (1u * H * XM)
#define X2S (X2 / 16u)
#ifdef IQ
// Files whose experts are i-quants of 2 to 3 bits (GSQ-RCO; build.rs compiles this file a fourth time): gate and up, then down, both
// as iq_bytes in gemv.h reads them, whatever the file's formats were. `kind` says how their indices are to be read: kind % 3 for
// gate and up, kind / 3 for down. The shared experts are 8 bits, their scales right behind the weights.
DEV constexpr u32 iq_size(u32 n) { return n / 4 + n / 8 + n / 16 + n / 64; }
#define IQ_DOWN iq_size(X1)
#define SLOT_BYTES (iq_size(X1) + iq_size(X2))
static constexpr int SHARED = Q8;
DEV const u8* shared_scales(const u8* w, i64 rows, i64 k) { return w + rows * k; }
#elif defined(K4)
// 4-bit files (build.rs compiles this file twice): down first, then gate and up, in the same tiles but in the K formats: gate and
// up 4 bits or (kind & 1) 5, down 5 bits or (kind & 2) 6. The shared experts are 8 bits, their scales right behind the weights.
DEV constexpr u32 kq_size(u32 bits, u32 n) { return n / 2 + n / 16 + n / 64 + n / 8 * (bits - 4); }
#ifdef NEXT
// Qwen3.8-Flash-Next: gate and up in 4 bits or (kind & 1) 5, down as Q5_1 or (kind & 2) Q8_0, both without what kq_size counts for
// 256 weights: 640 is no multiple of it. The layers' experts differ in size: a slot is the number of the page its expert begins on.
#define Q8_MORE (X2 / 2 + X2 / 16)                           // where Q8_0's upper bits begin
#define UP_AT(kind) ((kind) & 2 ? Q8_MORE + X2 / 2 : X2 / 2 + X2 / 8 + X2 / 8)
#define SLOT_BYTES 4096u
#elif defined(KM)
// Files with mixed experts (compiled once more): in a slot every expert lies in 4 bits, down first. The upper bits of Q6_K and Q8_0 lie
// apart and always stay in VRAM, those of a layer behind its shared expert's second matrix: for each expert gate and up's, then down's.
// So one slot fits all, though the layers differ much. See kq.rs, also for the kinds.
#define UP_AT(kind) kq_size(4, X2)
#define SLOT_BYTES (kq_size(4, X1) + kq_size(4, X2))
DEV constexpr int km_up(int kind) { return kind < 9 ? 4 : kind < 11 ? 6 : kind == 11 ? 8 : 40; }
DEV constexpr int km_down(int kind) { return kind == 8 || kind == 10 ? 6 : kind < 10 ? 4 : kind == 11 ? 8 : 40; }
DEV constexpr u32 km_more(int bits, u32 n) { return bits == 6 ? n / 4 : bits == 8 ? n / 2 : 0; }
// The upper bits of expert `id`: of its gate and up, and of its down.
struct More { const u8* up; const u8* down; };
DEV More more_of(const u8* sh, int kind, u32 id) {
    const u32 u = km_more(km_up(kind), X1), d = km_more(km_down(kind), X2);
    const u8* p = sh + X2 + X2S + id * (u + d);
    return {p, p + u};
}
#elif defined(K3)
// 3-bit files (compiled once more): the same places, all in 4 bits. Gate and up are IQ3_S (kind 4), IQ4_XS (5) or Q4_K (6), down is Q4_K.
#define UP_AT(kind) kq_size(4, X2)
#define SLOT_BYTES (kq_size(4, X1) + kq_size(4, X2))
#else
#define UP_AT(kind) ((kind) & 2 ? kq_size(6, X2) : kq_size(5, X2))
#define SLOT_BYTES (kq_size(5, X1) + kq_size(6, X2))
#endif
static constexpr int SHARED = Q8;
DEV const u8* shared_scales(const u8* w, i64 rows, i64 k) { return w + rows * k; }
#elif defined(NV4)
// Files with NVFP4 experts (build.rs compiles this file a third time): gate and up, 4 bits per weight and two scales per 32 of
// them, down the same way, then three FP32 factors: of gate, of up and of down. The shared experts are 8 bits as above.
DEV constexpr u32 nv_size(u32 n) { return n / 2 + n / 16; }
#define NV_DOWN nv_size(X1)
#define NV_FACTORS (nv_size(X1) + nv_size(X2))
#define SLOT_BYTES (NV_FACTORS + 256u)
static constexpr int SHARED = Q8;
DEV const u8* shared_scales(const u8* w, i64 rows, i64 k) { return w + rows * k; }
#else
#define SLOT_BYTES (X1 + X1S + X2 + X2S)
static constexpr int SHARED = F16P;
DEV const u8* shared_scales(const u8*, i64, i64) { return 0; }
#endif

DEV Row shared_row(const u8* w, i64 rows, i64 k, i64 r) { return SHARED == Q8 ? Row{w + r * k, w + rows * k + r * (k / 16)} : Row{w + r * k * 2, 0}; }

// 64 rows from `r0` on of an expert's matrix, one token. A wave reads whole pieces of its tiles, 16 rows x 64 columns = 1 KiB at a
// time, and NW waves share the K columns. Then fin(sum) with the results sum(row).
template <int K, int NW, class Fin> DEV void tilev(const u8* w, const u8* s, const f32* x, int r0, Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    LDS f32 part[NW][64];
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f32 acc[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const u32x4* wp = (const u32x4*)(w + tile + st * 256 * 64 + row * 64 + sub * 32);
        const f16* sp = (const f16*)s + (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4][2]; f32 sc[4]; f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) { v[r][0] = wp[r * 64]; v[r][1] = wp[r * 64 + 1]; }
#pragma unroll
        for (int r = 0; r < 4; ++r) sc[r] = (f32)sp[r * 32];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 q = v[r][i >> 2][i & 3];
                d += (f32)(i32)(i8)q * xv[i].x; d += (f32)(i32)(i8)(q >> 8) * xv[i].y; d += (f32)(i32)(i8)(q >> 16) * xv[i].z; d += (f32)((i32)q >> 24) * xv[i].w;
            }
            acc[r] += d * sc[r];
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][r * 16 + row] = v; }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}

// The same for a matrix of N weights in a K format.
template <int BITS, int K, int NW, i64 N, class Fin> DEV void tilek(const u8* w, const f32* x, int r0, Fin fin, const u8* ext = 0) { // ext: the upper bits, if they lie apart
    constexpr int STEPS = K / 64 / NW;
    static_assert(STEPS * 64 <= 256);
    LDS f32 part[NW][64];
    KParts p = kq_parts(w, N);
    if (ext) p.ext = (const u32*)ext;
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    if constexpr (BITS == 51) p = q51_parts(w, N);
    f16x2 sup[4]; f32 acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < 4; ++r) sup[r] = ((const f16x2*)p.sup)[(r0 + r * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4]; u32 sc[4], e0[4], e1[4]; f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = ((const u32x4*)p.low)[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sc[r] = p.sc[b + r * 32];
            if constexpr (BITS == 5 || BITS == 51) e0[r] = p.ext[b + r * 32];
            if constexpr (BITS == 51) sup[r].x = ((const f16*)p.sup)[b + r * 32];
            if constexpr (BITS == 6) { const u32x2 e = ((const u32x2*)p.ext)[b + r * 32]; e0[r] = e.x; e1[r] = e.y; }
        }
        u32x4 up[4];
        if constexpr (BITS == 8)
#pragma unroll
            for (int r = 0; r < 4; ++r) up[r] = ((const u32x4*)p.ext)[b + r * 32];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
        f32 xs[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) xs[i >> 2] += (xv[i].x + xv[i].y) + (xv[i].z + xv[i].w);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            f32 d[2] = {0, 0};
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if constexpr (BITS == 8) {
                        const u32 q = kq_codes<BITS>(v[r][i], up[r][i], 0, i, h);
                        const f32x4 y = xv[h * 4 + i];
                        d[h] += (f32)(i32)(i8)q * y.x; d[h] += (f32)(i32)(i8)(q >> 8) * y.y; d[h] += (f32)(i32)(i8)(q >> 16) * y.z; d[h] += (f32)((i32)q >> 24) * y.w;
                        continue;
                    }
                    const u32 q = kq_codes<BITS>(v[r][i], e0[r], e1[r], i, h);
                    const f32x4 y = xv[h * 4 + i];
                    d[h] += (f32)(q & 255) * y.x; d[h] += (f32)(q >> 8 & 255) * y.y; d[h] += (f32)(q >> 16 & 255) * y.z; d[h] += (f32)(q >> 24) * y.w;
                }
            const KScale k = kq_scale<BITS>(sc[r], sup[r]);
            if constexpr (BITS == 8) acc[r] += (d[0] + d[1]) * k.a0;
            else if constexpr (BITS == 6) acc[r] += (d[0] - 32.0f * xs[0]) * k.a0 + (d[1] - 32.0f * xs[1]) * k.a1;
            else acc[r] += (d[0] + d[1]) * k.a0 - (xs[0] + xs[1]) * k.c0;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][r * 16 + row] = v; }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}

// The same for a matrix of N weights in NVFP4.
template <int K, int NW, i64 N, class Fin> DEV void tilen(const u8* w, const f32* x, int r0, Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    LDS f32 part[NW][64];
    const u16* scales = (const u16*)(w + N / 2);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f32 acc[4] = {0, 0, 0, 0};
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x4 v[4]; u32 sc[4]; f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = ((const u32x4*)w)[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) sc[r] = scales[b + r * 32];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            f32 d[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const u32 q = v[r][i];
                const u32 lo = mx_hi(q, q << 4), hi = mx_hi(q >> 4, q);
                const f16x2 a = pair_lo(lo), c = pair_hi(lo), e = pair_lo(hi), f = pair_hi(hi);
                const f32x4 y = xv[i], z = xv[4 + i];
                d[0] += (f32)a.x * y.x; d[0] += (f32)a.y * y.y; d[0] += (f32)c.x * y.z; d[0] += (f32)c.y * y.w;
                d[1] += (f32)e.x * z.x; d[1] += (f32)e.y * z.y; d[1] += (f32)f.x * z.z; d[1] += (f32)f.y * z.w;
            }
            acc[r] += d[0] * ue4m3(sc[r] & 255) + d[1] * ue4m3(sc[r] >> 8);
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][r * 16 + row] = v; }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}

#ifdef IQ
// The same for a matrix of N weights in i-quants, see iq_bytes.
template <int FORM, int K, int NW, i64 N, class Fin> DEV void tileq(const u8* w, const f32* x, int r0, Fin fin) {
    constexpr int STEPS = K / 64 / NW;
    static_assert(STEPS * 64 <= 256);
    LDS f32 part[NW][64];
    const IqParts p = iq_parts(w, N);
    const int l = tid(), wave = l >> 5, sub = l & 1, row = (l & 31) >> 1;
    const int tile = (r0 >> 8) * 256 * K + (r0 & 255) * 64;
    f32 unit[4], acc[4] = {0, 0, 0, 0};
#pragma unroll
    for (int r = 0; r < 4; ++r) unit[r] = p.unit[(r0 + r * 16 + row) * (K / 256) + (wave * STEPS * 64 >> 8)];
#pragma unroll 1
    for (int st = wave * STEPS; st < (wave + 1) * STEPS; ++st) {
        const int b = (tile + st * 256 * 64) / 32 + row * 2 + sub;
        const f32x4* xp = (const f32x4*)(x + st * 64 + sub * 32);
        u32x2 v[4]; u32 sg[4], me[4]; f32x4 xv[8];
#pragma unroll
        for (int r = 0; r < 4; ++r) v[r] = p.idx[b + r * 32];
#pragma unroll
        for (int r = 0; r < 4; ++r) { sg[r] = p.sgn[b + r * 32]; me[r] = p.meta[b + r * 32]; }
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xp[i];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const IqBlock g = iq_bytes<FORM>(v[r], sg[r], me[r]);
            f32 d[2] = {0, 0};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const u32 q = g.w[j];
                const f32x4 y = xv[j];
                d[j >> 2] += (f32)(i32)(i8)q * y.x; d[j >> 2] += (f32)(i32)(i8)(q >> 8) * y.y; d[j >> 2] += (f32)(i32)(i8)(q >> 16) * y.z; d[j >> 2] += (f32)((i32)q >> 24) * y.w;
            }
            acc[r] += (d[0] * iq_scale(me[r], 0) + d[1] * iq_scale(me[r], 1)) * unit[r];
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) { const f32 v = lane_sum<2>(acc[r]); if (sub == 0) part[wave][r * 16 + row] = v; }
    barrier();
    fin([&](int r) {
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < NW; ++i) v += part[i][r];
        return v;
    });
}
#endif

#define PER_T(M) M(1) M(2) M(3) M(4) M(5) M(6)
struct MulArgs { const u8* w; const u8* s; const f32* x; f32* y; i32 rows; f32 scale; };
template <int FMT, int T, int NW, int RN, int LPR = 32> DEV void mul(const MulArgs& a) { // RN rows per group
    constexpr int K = NW * LPR * 32;
    const i64 r0 = (i64)gid() * RN;
    mulv<FMT, T, LPR, NW, RN * LPR / 32>(a.x, K, [&](int q) { return FMT == Q8 ? Row{a.w + (r0 + q) * K, a.s + (r0 + q) * (K / 16)} : Row{a.w + (r0 + q) * K * 2, 0}; }, [&](auto sum) {
#pragma unroll
        for (int j = tid(); j < RN * T; j += NW * 32) a.y[(i64)(j % T) * a.rows + r0 + j / T] = sum(j / T, j % T) * a.scale;
    });
}
// d_low: the 8192 normalized values of the four streams to 256 numbers, activated. d_mul_*: plain products.
struct LowArgs { const u8* w; const u8* s; const f32* x; f32* y; };
template <int T> DEV void low(const LowArgs& a) {
    const i64 r0 = (i64)gid() * 2;
    mulv<Q8, T, 32, WIDE / 1024, 2>(a.x, WIDE, [&](int q) { return Row{a.w + (r0 + q) * WIDE, a.s + (r0 + q) * (WIDE / 16)}; }, [&](auto sum) {
        const int j = tid();
        if (j < 2 * T) a.y[(j % T) * LOW + r0 + j / T] = silu(sum(j / T, j % T) * 0.25f);
    });
}
// The same for a squeeze that the file has as bf16.
template <int T> DEV void lowh(const MulArgs& a) {
    const i64 r0 = (i64)gid() * 2;
    mulv<F16P, T, 32, WIDE / 1024, 2>(a.x, WIDE, [&](int q) { return Row{a.w + (r0 + q) * WIDE * 2, 0}; }, [&](auto sum) {
        const int j = tid();
        if (j < 2 * T) a.y[(j % T) * LOW + r0 + j / T] = silu(sum(j / T, j % T) * a.scale * 0.25f);
    });
}
// Linear attention's projection: 12288 rows f16, then 64 rows of 8 bits.
struct LinArgs { const u8* w; const u8* bw; const u8* bs; const f32* x; f32* y; f32 scale; };
template <int T> DEV void lin(const LinArgs& a) {
    const int g = gid(), l = tid();
    if (g < GBETA / 4) mulv<F16P, T, HL, HN, HR(4)>(a.x, H, [&](int q) { return Row{a.w + (i64)(g * 4 + q) * H * 2, 0}; }, [&](auto sum) { if (l < 4 * T) a.y[(i64)(l % T) * GDIM + g * 4 + l / T] = sum(l / T, l % T) * a.scale; });
    else mulv<Q8, T, HL, HN, HR(4)>(a.x, H, [&](int q) { const int r = (g - GBETA / 4) * 4 + q; return Row{a.bw + r * H, a.bs + r * (H / 16)}; }, [&](auto sum) { if (l < 4 * T) a.y[(i64)(l % T) * GDIM + g * 4 + l / T] = sum(l / T, l % T); });
}
// Attention's projection in 4-bit files: queries, keys and values 8 bits, then the indexer's rows f16.
template <int T> DEV void proj(const LinArgs& a) {
    const int g = gid(), l = tid();
    if (g < PIQ / 4) mulv<Q8, T, HL, HN, HR(4)>(a.x, H, [&](int q) { const i64 r = g * 4 + q; return Row{a.bw + r * H, a.bs + r * (H / 16)}; }, [&](auto sum) { if (l < 4 * T) a.y[(i64)(l % T) * ADIM + g * 4 + l / T] = sum(l / T, l % T); });
    else mulv<F16P, T, HL, HN, HR(4)>(a.x, H, [&](int q) { return Row{a.w + (i64)((g - PIQ / 4) * 4 + q) * H * 2, 0}; }, [&](auto sum) { if (l < 4 * T) a.y[(i64)(l % T) * ADIM + g * 4 + l / T] = sum(l / T, l % T) * a.scale; });
}
// The output head in 6 bits: a.w = all of its 248320 rows.
template <int T> DEV void head6(const MulArgs& a) {
    const i64 r0 = (i64)gid() * 4;
    const KParts p = kq_parts(a.w, 248320ll * H);
    mulv<K6, T, HL, HN, HR(4)>(a.x, H, [&](int q) { const i64 r = r0 + q; return Row{p.low + r * (H / 2), (const u8*)p.sc + r * (H / 16), p.sup + r * (H / 64), (const u8*)p.ext + r * (H / 4)}; }, [&](auto sum) {
        const int l = tid();
        if (l < 4 * T) a.y[(i64)(l % T) * a.rows + r0 + l / T] = sum(l / T, l % T);
    });
}
template <int T, int NW> DEV void mulk_any(const MulKArgs& a) {
    switch (a.fmt) {
        case 4: mulk<KR4, T, NW>(a); break;
        case 5: mulk<KR5, T, NW>(a); break;
        case 6: mulk<K6, T, NW>(a); break;
        default: mulk<XR4, T, NW>(a);
    }
}
// d_mul_2048, d_mul_4096: for H columns, and for the outputs of both kinds of attention, all heads side by side.
#define ON (HV * D / 1024)
static_assert(ON * 1024 == HV * D && HV * D == AH * AD);
#define MULS(T)                                                                               \
    KERNEL WG(64) void d_mulk_2048_t##T(MulKArgs a) { mulk_any<T, 2>(a); }                     \
    KERNEL WG(128) void d_mulk_4096_t##T(MulKArgs a) { mulk_any<T, 4>(a); }                    \
    KERNEL WG(HG) void d_mul_2048_t##T(MulArgs a) { mul<F16P, T, HN, 4, HL>(a); }              \
    KERNEL WG(ON * 32) void d_mul_4096_t##T(MulArgs a) { mul<F16P, T, ON, 4>(a); }             \
    KERNEL WG(HG) void d_head_t##T(MulArgs a) { mul<Q8, T, HN, 4, HL>(a); }                    \
    KERNEL WG(ON * 32) void d_mulq_4096_t##T(MulArgs a) { mul<Q8, T, ON, 4>(a); }              \
    KERNEL WG(GH) void d_low_t##T(LowArgs a) { low<T>(a); }                                   \
    KERNEL WG(GH) void d_lowh_t##T(MulArgs a) { lowh<T>(a); }                                 \
    KERNEL WG(HG) void d_lin_t##T(LinArgs a) { lin<T>(a); }                                    \
    KERNEL WG(HG) void d_proj_t##T(LinArgs a) { proj<T>(a); }                                  \
    KERNEL WG(HG) void d_head6_t##T(MulArgs a) { head6<T>(a); }
PER_T(MULS)
#ifdef NEXT
#define MULJ(T) KERNEL WG(160) void d_mulq_5120_t##T(MulArgs a) { mul<Q8, T, 5, 4>(a); }   // the draft head's input: two times H
PER_T(MULJ)
#endif

// The second half of a mixer: the 256 numbers open a gate for every value of every stream; the mean of the gated streams goes on.
struct MixArgs { const u8* w; const u8* s; const f32* lo; const f32* xn; f32* y; f32 scale; };
// One value of the 2048 per group: a wave reads its four rows at once and before anything else, for they are what it waits for longest.
template <int FMT, int T> DEV void mix(const MixArgs& a) {
    const int h = gid(), lane = tid(), sub = lane & 7, st = lane >> 3, row = mix_row(st, h);
    u32x4 q[2]; f16x8 u[4]; f32 sc = 0, xr[T][32], xv[T], acc[T];
    if constexpr (FMT == Q8) {
        const u32x4* wp = (const u32x4*)(a.w + (i64)row * LOW + sub * 32);
        q[0] = wp[0]; q[1] = wp[1];
        sc = (f32)((const f16*)a.s)[row * (LOW / 32) + sub];
    } else {
        const f16x8* wp = (const f16x8*)((const f16*)a.w + (i64)row * LOW + sub * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) u[i] = wp[i];
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = 0; xv[t] = a.xn[(i64)t * WIDE + st * H + h];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32x4 v = ((const f32x4*)(a.lo + t * LOW + sub * 32))[i];
            xr[t][i * 4] = v.x; xr[t][i * 4 + 1] = v.y; xr[t][i * 4 + 2] = v.z; xr[t][i * 4 + 3] = v.w;
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const f32 w = FMT == Q8 ? (f32)(i32)(i8)(q[i >> 4][i >> 2 & 3] >> ((i & 3) * 8)) : (f32)u[i >> 3][i & 7];
#pragma unroll
        for (int t = 0; t < T; ++t) acc[t] += w * xr[t][i];
    }
#ifdef NEXT
    // values 256 .. 319: eight per lane, four lanes to a scale
    static_assert(LOW == 320);
    f32 more[T], unit;
    {
        const int at = 256 + sub * 8;
        const u32x2 q8 = FMT == Q8 ? *(const u32x2*)(a.w + (i64)row * LOW + at) : (u32x2){0, 0};
        const f16x8 u8s = FMT == Q8 ? (f16x8){0, 0, 0, 0, 0, 0, 0, 0} : *(const f16x8*)((const f16*)a.w + (i64)row * LOW + at);
        unit = FMT == Q8 ? (f32)((const f16*)a.s)[row * (LOW / 32) + 8 + (sub >> 2)] : 1.0f;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const f32x4 v0 = *(const f32x4*)(a.lo + t * LOW + at), v1 = *(const f32x4*)(a.lo + t * LOW + at + 4);
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) d += (FMT == Q8 ? (f32)(i32)(i8)(q8[i >> 2] >> ((i & 3) * 8)) : (f32)u8s[i]) * (i < 4 ? v0[i & 3] : v1[i & 3]);
            more[t] = d;
        }
    }
#endif
#pragma unroll
    for (int t = 0; t < T; ++t) {
        if constexpr (FMT == Q8) acc[t] *= sc;
#ifdef NEXT
        acc[t] = __builtin_fmaf(more[t], unit, acc[t]); // written out: of two products the compiler would choose which one to round, not always the same
#endif
        const f32 v = sigmoid(lane_sum<8>(acc[t]) * a.scale) * xv[t];
        const f32 m = lane_sum<32>(sub == 0 ? v : 0.0f);
        if (lane == 0) a.y[t * H + h] = m * 0.25f;
    }
}
#define MIX(T)                                                             \
    KERNEL WG(32) void d_mix_t##T(MixArgs a) { mix<F16P, T>(a); }          \
    KERNEL WG(32) void d_mix_head_t##T(MixArgs a) { mix<Q8, T>(a); }
PER_T(MIX)

// ================================================================ the four residual streams
// Adds an update (times one factor per stream) to the streams, then normalizes each for the next mixer and works out the
// factors of the update after that. One group per token.
struct EnterArgs {
    f32* st; const void* u; const f32* inj; const f32* norm; const f32* winj; void* xn; f32* inj2; f32 eps; i32 pad;
    const struct Route* route; const f32* part; const volatile u32* flag; const f32* cpu; u32 seq;  // decode's experts
    const f32* wts; const u8* on_gpu; const f32* x; const f32* gate;                                // a prompt's experts
};
template <class F, class U> DEV void enter(const EnterArgs& a, U u) {
    LDS f32 sums[GW][4];
    const int l = tid(), wave = l >> 5;
    const i64 t = gid();
    f32* st = a.st + t * WIDE;
    f32 x[STREAMS][8], r[STREAMS], n[STREAMS][8];
#pragma unroll
    for (int s = 0; s < STREAMS; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) { x[s][i] = st[s * H + i * GH + l]; n[s][i] = a.norm ? a.norm[s * H + i * GH + l] : 0.0f; }
    f32 w[4][STREAMS][8];                                  // read here, not where they are used: that would be one more wait for VRAM
    if (a.winj)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int s = 0; s < STREAMS; ++s)
#pragma unroll
                for (int i = 0; i < 8; ++i) w[j][s][i] = a.winj[j * WIDE + s * H + i * GH + l];
    if (a.inj) {
        f32 v[8];
        u(v);
#pragma unroll
        for (int s = 0; s < STREAMS; ++s) {
            const f32 k = a.inj[t * 4 + s];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[s][i] += v[i] * k;
        }
#pragma unroll
        for (int s = 0; s < STREAMS; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) st[s * H + i * GH + l] = x[s][i];
    }
    if (!a.norm) return;
#pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        f32 q = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) q += x[s][i] * x[s][i];
        q = lane_sum<32>(q);
        if ((l & 31) == 0) sums[wave][s] = q;
    }
    barrier();
#pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        f32 q = 0;
#pragma unroll
        for (int i = 0; i < GW; ++i) q += sums[i][s];
        r[s] = rsqrt(q / (f32)H + a.eps);
    }
#pragma unroll
    for (int s = 0; s < STREAMS; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) { x[s][i] *= r[s] * n[s][i]; ((F*)a.xn)[t * WIDE + s * H + i * GH + l] = (F)x[s][i]; }
    if (!a.winj) return;
    barrier();
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        f32 q = 0;
#pragma unroll
        for (int s = 0; s < STREAMS; ++s)
#pragma unroll
            for (int i = 0; i < 8; ++i) q += x[s][i] * w[j][s][i];
        q = lane_sum<32>(q);
        if ((l & 31) == 0) sums[wave][j] = q;
    }
    barrier();
    if (l < 4) {
        f32 q = 0;
#pragma unroll
        for (int i = 0; i < GW; ++i) q += sums[i][l];
        a.inj2[t * 4 + l] = 2.0f * sigmoid(q * 0.25f);
    }
}
template <class F> DEV void enter_plain(const EnterArgs& a) {
    enter<F>(a, [&](f32* v) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = (f32)((const F*)a.u)[(i64)gid() * H + i * GH + tid()];
    });
}
KERNEL WG(GH) void d_enter(EnterArgs a) { enter_plain<f32>(a); }
KERNEL WG(GH) void p_enter(EnterArgs a) { enter_plain<f16>(a); }

// What the GPU tells the CPU about one MoE layer of one token (coherent host memory).
struct Mail { volatile u32 seq; u32 n_cold; u32 batch; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; f32 x[H]; };
struct Route { u32 n_cold; u32 ids[KX]; f32 wts[KX]; i32 slots[KX]; };

// The same with the experts as the update: the shared one (u, already weighted), those in VRAM, and the CPU's sum, for which the
// GPU waits here. Nothing else in the pipeline ever waits for the host.
KERNEL WG(GH) void d_enter_moe(EnterArgs a) {
    const int l = tid(), t = gid();
    const Route* route = a.route + t;
    const bool cold = route->n_cold != 0 && a.flag;
    if (cold) {
        if (l == 0) while ((i32)(host_load(a.flag) - a.seq) < 0) __builtin_amdgcn_s_sleep(1);
        barrier();
    }
    const f32* part = a.part + (i64)t * KX * H;
    enter<f32>(a, [&](f32* v) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
        if (cold) {                                        // all eight on their way over PCIe at once
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = a.cpu[t * H + i * GH + l];
        }
        // Everything is loaded, also what an expert outside VRAM left from before, and then added only where it counts:
        // a branch around each load would make each wait for the one before.
        bool on[KX]; f32 w[KX], q[KX][8], u[8];
#pragma unroll
        for (int k = 0; k < KX; ++k) { on[k] = route->slots[k] >= 0; w[k] = route->wts[k]; }
#pragma unroll
        for (int k = 0; k < KX; ++k)
#pragma unroll
            for (int i = 0; i < 8; ++i) q[k][i] = part[k * H + i * GH + l];
#pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = ((const f32*)a.u)[t * H + i * GH + l];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 x = v[i];
#pragma unroll
            for (int k = 0; k < KX; ++k) { const f32 y = x + w[k] * q[k][i]; x = on[k] ? y : x; }
            v[i] = x + u[i];
        }
    });
}
// x = the experts' input (f16), gate = the shared expert's own gate row.
KERNEL WG(GH) void p_enter_moe(EnterArgs a) {
    LDS f32 sums[GW];
    const int l = tid();
    const i64 t = gid();
    f32 g = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) g += (f32)((const f16*)a.x)[t * H + i * GH + l] * a.gate[i * GH + l];
    g = lane_sum<32>(g);
    if ((l & 31) == 0) sums[l >> 5] = g;
    barrier();
    g = 0;
#pragma unroll
    for (int i = 0; i < GW; ++i) g += sums[i];
    g = sigmoid(g);
    enter<f16>(a, [&](f32* v) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.0f;
        // Only a token that the CPU did something for has a row to fetch over PCIe; that of any other would be zeros.
        bool all = true;
#pragma unroll
        for (int k = 0; k < KX; ++k) all &= a.on_gpu[t * KX + k] != 0;
        if (a.cpu && !all) {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = a.cpu[t * H + i * GH + l];
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i * GH + l;
            f32 x = v[i];
#pragma unroll
            for (int k = 0; k < KX; ++k) if (a.on_gpu[t * KX + k]) x += a.wts[t * KX + k] * a.part[(t * KX + k) * H + h];
            v[i] = x + g * (f32)((const f16*)a.u)[t * H + h];
        }
    });
}

#if defined(K4) || defined(IQ)
// Tables in 4-bit files are IQ4_NL: 18 bytes per 32 values, an f16 scale and 4 bits each, which pick one of 16 whole numbers.
// (In files with experts in i-quants only the n-gram table: their words are bf16, 2048 numbers each.)
#define ROW32 18
DEV f32 nl(u32 c) { c &= 15; return (f32)(i32)(i8)((c < 8 ? 0xF6EADDCFBFAD9881ull : 0x7159453526190D01ull) >> ((c & 7) * 8)); }
DEV void two_values(const u8* blk, int i, f32 sc, f32& a, f32& b) { // values i and i + 1 of a block, i even
    const u32 c = (u32)((const u16*)(blk + 2))[(i & 15) >> 1] >> (i >> 4) * 4;
    a = nl(c) * sc; b = nl(c >> 8) * sc;
}
#else
#define ROW32 34
#endif
// The words: as the tables, but Q8_0 in files with mixed experts.
#if defined(KM) || defined(NEXT)
#define WORD32 34
#else
#define WORD32 ROW32
#endif
#ifdef NV4
// The n-gram table of such files is FP8 (E4M3): a byte per value, times one factor for the whole table.
DEV f32 fp8(u32 b) { const u32 a = b & 127; const f32 v = a < 8 ? (f32)a * (1.0f / 512.0f) : as_f32((a << 20) + 0x3C000000u); return b & 128 ? -v : v; }
#endif
// Token embedding straight from the page-locked Q8_0 table in host memory (34-byte blocks: f16 scale, 32 x i8), the same for
// all four streams. ids[t] is the token; decode passes the GPU-side token the sampler just wrote. `past` keeps all tokens.
struct EmbedArgs { const u8* table; const u32* ids; f32* st; u32* past; };
KERNEL WG(H / 32) void d_embed(EmbedArgs a) {
    const int t = gid(), b = tid();
    const u32 id = a.ids[t];
    if (b == 0) a.past[t] = id;
#ifdef IQ
    const u32* blk = (const u32*)(a.table + ((u64)id * (H / 32) + b) * 64);
#else
    const u8* blk = a.table + ((u64)id * (H / 32) + b) * WORD32;
    const f32 sc = (f32) * (const f16*)blk;
#endif
    f32* st = a.st + (i64)t * WIDE + b * 32;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
#ifdef IQ
        const f32 v0 = as_f32(blk[i] << 16), v1 = as_f32(blk[i] & 0xFFFF0000u);   // a bf16 number is the upper half of an f32
#elif defined(K4) && !defined(KM) && !defined(NEXT)
        f32 v0, v1;
        two_values(blk, i * 2, sc, v0, v1);
#else
        const u16 q = ((const u16*)(blk + 2))[i];
        const f32 v0 = (f32)(i32)(i8)q * sc, v1 = (f32)(i32)(i8)(q >> 8) * sc;
#endif
#pragma unroll
        for (int s = 0; s < STREAMS; ++s) { st[s * H + i * 2] = v0; st[s * H + i * 2 + 1] = v1; }
    }
}

// ================================================================ n-gram embeddings (block 1)
// The last two and the last three tokens are hashed into 16 rows of 128 values each. The 20 GiB table stays in RAM; the GPU
// fetches just these rows. An end-of-text token cuts off what came before it.
#define EOT 248044u
#ifdef NEXT
#define PLE_SIZES {20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171}
#define PLE_FROM {0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275}
#else
#define PLE_SIZES {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339}
#define PLE_FROM {0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747}
#endif
#define PLE_W (H / 16)                                       // values per row; four per thread
struct PleRowArgs { const u8* table; const u32* past; void* y; i32 pos; f32 scale; };   // past = the token at position 0; scale: of an FP8 table
// HERE: the CPU has looked the rows up already, and `table` has just them: 16 for each token, one after another (src/rows.rs).
template <class F, bool HERE = false> DEV void ple_row(const PleRowArgs& a) {
    static const __attribute__((device)) u32 size[16] = PLE_SIZES;
    static const __attribute__((device)) u32 from[16] = PLE_FROM;
    const int g = gid(), t = gidy(), lane = tid(), p = a.pos + t;
    u64 row;
    if constexpr (HERE) row = (u64)t * 16 + g;
    else {
        const u32 t0 = a.past[p], t1 = p >= 1 ? a.past[p - 1] : EOT, t2 = t1 != EOT && p >= 2 ? a.past[p - 2] : EOT;
        u64 m = (u64)t0 * 23703573157769ull ^ (u64)t1 * 20109073645365ull;
        if (g >= 8) m ^= (u64)t2 * 8052911324071ull;
        row = m % size[g] + from[g];
    }
#ifdef NV4
    F* y = (F*)a.y + (i64)t * H + g * PLE_W + lane * 4;
    const u32 q = *(const u32*)(a.table + row * 128 + lane * 4);
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (F)(fp8(q >> i * 8) * a.scale);
#else
    const u8* blk = a.table + (row * (PLE_W / 32) + (lane >> 3)) * ROW32;
    const f32 sc = (f32) * (const f16*)blk;
    F* y = (F*)a.y + (i64)t * H + g * PLE_W + lane * 4;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#if defined(K4) || defined(IQ)
        f32 v0, v1;
        two_values(blk, (lane & 7) * 4 + i * 2, sc, v0, v1);
        y[i * 2] = (F)v0; y[i * 2 + 1] = (F)v1;
#else
        const u16 q = ((const u16*)(blk + 2))[(lane & 7) * 2 + i];
        y[i * 2] = (F)((f32)(i32)(i8)q * sc);
        y[i * 2 + 1] = (F)((f32)(i32)(i8)(q >> 8) * sc);
#endif
    }
#endif
}
KERNEL WG(PLE_W / 4) void d_ple_rows(PleRowArgs a) { ple_row<f32>(a); }
KERNEL WG(PLE_W / 4) void p_ple_rows(PleRowArgs a) { ple_row<f16>(a); }
KERNEL WG(PLE_W / 4) void d_ple_here(PleRowArgs a) { ple_row<f32, true>(a); }
KERNEL WG(PLE_W / 4) void p_ple_here(PleRowArgs a) { ple_row<f16, true>(a); }

struct PleArgs { f32* st; const void* kv; const f32* nk; const f32* nq; const f32* nc; const f32* conv; f32* n; const f32* from; f32* to; i32 T, off; f32 eps; };
template <int WAVES = GW> DEV f32 group_sum(f32 v, f32* sums) { // over a group of GH, or of so many waves
    v = lane_sum<32>(v);
    if ((tid() & 31) == 0) sums[tid() >> 5] = v;
    barrier();
    v = 0;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) v += sums[i];
    barrier();
    return v;
}
// One stream of one token: how well key and residual agree opens a gate for the value. Returns the gated value and, for the
// convolution, its normalized form. kv = [T][key 8192 | value 2048].
template <class F> DEV void ple_gate(const PleArgs& a, i64 t, int s, const f32* x, f32* gv, f32* nv, f32* sums) {
    const F* kv = (const F*)a.kv + t * (WIDE + H);
    const int l = tid();
    f32 k[8], q = 0, p = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { k[i] = (f32)kv[s * H + i * GH + l]; q += k[i] * k[i]; p += x[i] * x[i]; }
    q = rsqrt(group_sum(q, sums) / (f32)H + a.eps);
    p = rsqrt(group_sum(p, sums) / (f32)H + a.eps);
    f32 d = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) d += (k[i] * q * a.nk[s * H + i * GH + l]) * (x[i] * p * a.nq[s * H + i * GH + l]);
    d = group_sum(d, sums) * (H == 2048 ? 0.022097086912079608f : 0.019764235376052372f); // 1/sqrt(H)
    const f32 m = d < 0 ? -d : d, r = __builtin_sqrtf(m > 1e-6f ? m : 1e-6f), g = sigmoid(d > 0 ? r : d < 0 ? -r : 0.0f);
    q = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { gv[i] = (f32)kv[WIDE + i * GH + l] * g; q += gv[i] * gv[i]; }
    q = rsqrt(group_sum(q, sums) / (f32)H + a.eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) nv[i] = gv[i] * q * a.nc[s * H + i * GH + l];
}
// Decode. One group per stream; the tokens one after another. The convolution looks 3, 6 and 9 tokens back.
struct PleStepArgs { PleArgs p; u8* st[RING]; u64 off; i32 ring; };
KERNEL WG(GH) void d_ple(PleStepArgs b) {
    LDS f32 sums[GW];
    const PleArgs& a = b.p;
    const int s = gid(), l = tid();
    f32 h[9][8], w[4][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = s * H + i * GH + l;
#pragma unroll
        for (int k = 0; k < 9; ++k) h[k][i] = ((const f32*)(b.st[b.ring] + b.off))[k * WIDE + c];
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k][i] = a.conv[c * 4 + k];
    }
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        f32* st = a.st + (i64)t * WIDE + s * H + l;
        f32* to = (f32*)(b.st[(b.ring + 1 + t) % RING] + b.off) + s * H + l;
        f32 x[8], gv[8], nv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = st[i * GH];
        ple_gate<f32>(a, t, s, x, gv, nv, sums);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            st[i * GH] = x[i] + gv[i] + silu(h[0][i] * w[0][i] + h[3][i] * w[1][i] + h[6][i] * w[2][i] + nv[i] * w[3][i]);
#pragma unroll
            for (int k = 0; k < 8; ++k) h[k][i] = h[k + 1][i];
            h[8][i] = nv[i];
#pragma unroll
            for (int k = 0; k < 9; ++k) to[k * WIDE + i * GH] = h[k][i];
        }
    }
}
// A prompt, two steps: gates for all tokens (the residual plus the gated value into st, the normalized one into n), then the
// convolution. The last token's group keeps the nine tokens before the next one.
KERNEL WG(GH) void p_ple(PleArgs a) {
    LDS f32 sums[GW];
    const int s = gid(), l = tid();
    const i64 t = gidy();
    f32* st = a.st + t * WIDE + s * H + l;
    f32 x[8], gv[8], nv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] = st[i * GH];
    ple_gate<f16>(a, t, s, x, gv, nv, sums);
#pragma unroll
    for (int i = 0; i < 8; ++i) { st[i * GH] = x[i] + gv[i]; a.n[t * WIDE + s * H + i * GH + l] = nv[i]; }
}
KERNEL WG(GH) void p_ple_conv(PleArgs a) {
    const int c = gid() * GH + tid(), t = gidy();
    const f32* w = a.conv + c * 4;
    auto at = [&](int i) { return i >= 0 ? a.n[(i64)i * WIDE + c] : a.from[(9 + i) * WIDE + c]; };
    a.st[(i64)t * WIDE + c] += silu(at(t - 9) * w[0] + at(t - 6) * w[1] + at(t - 3) * w[2] + at(t) * w[3]);
    if (t == a.T - 1)
#pragma unroll
        for (int k = 0; k < 9; ++k) a.to[k * WIDE + c] = at(a.T - 9 + k);
}

// ================================================================ linear attention, decode
// One group per value head: convolution, decay, one delta update of the 128 x 128 state (value x key), read-out, norm, gate.
// The state after every token goes to its own ring entry, so dropping tokens costs nothing.
struct GdnArgs {
    const f32* x; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm; f32* out;
    u8* st[RING]; u64 c_off, s_off; i32 ring, T; f32 eps;
};
KERNEL WG(256) void d_gdn(GdnArgs a) {
    LDS f32 c[384];                                        // q | k | v, 128 each
    LDS f32 o[128];
    const int h = gid(), hk = h % HK, l = tid(), wave = l >> 5, lane = l & 31;
    int chan[2]; f32 s0[2], s1[2], s2[2], w[2][4];
    const f32* conv_in = (const f32*)(a.st[a.ring] + a.c_off);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int i = l + j * 256;
        if (i >= 384) break;
        const int ch = i < 128 ? hk * D + i : i < 256 ? 2048 + hk * D + i - 128 : 4096 + h * D + i - 256;
        chan[j] = ch;
        const f32* p = conv_in + ch * 3;
        s0[j] = p[0]; s1[j] = p[1]; s2[j] = p[2];
#pragma unroll
        for (int q = 0; q < 4; ++q) w[j][q] = a.conv[ch * 4 + q];
    }
    const i64 base = ((i64)h * D + wave * 16) * D + lane * 4;
    f32x4 s[16];
    const f32* ssm_in = (const f32*)(a.st[a.ring] + a.s_off);
#pragma unroll
    for (int r = 0; r < 16; ++r) s[r] = *(const f32x4*)(ssm_in + base + r * D);
#pragma unroll 1
    for (int t = 0; t < a.T; ++t) {
        const f32* xt = a.x + (i64)t * GDIM;
        u8* next = a.st[(a.ring + 1 + t) % RING];
        f32* conv_out = (f32*)(next + a.c_off);
        f32* ssm_out = (f32*)(next + a.s_off);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int i = l + j * 256;
            if (i >= 384) break;
            const f32 x = xt[chan[j]];
            c[i] = silu(s0[j] * w[j][0] + s1[j] * w[j][1] + s2[j] * w[j][2] + x * w[j][3]);
            s0[j] = s1[j]; s1[j] = s2[j]; s2[j] = x;
            f32* d = conv_out + chan[j] * 3;               // two value heads share a key head and write the same values
            d[0] = s0[j]; d[1] = s1[j]; d[2] = x;
        }
        barrier();
        const f32 decay = __ocml_exp_f32(a.a_neg[h] * softplus(xt[GALPHA + h] + a.dt_bias[h])), beta = sigmoid(xt[GBETA + h]);
        f32x4 k = *(const f32x4 __attribute__((shared))*)(c + 128 + lane * 4), q = *(const f32x4 __attribute__((shared))*)(c + lane * 4);
        k *= rsqrt(lane_sum<32>(k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w) + 1e-6f);
        q *= rsqrt(lane_sum<32>(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w) + 1e-6f) * 0.08838834764831845f; // 1/sqrt(128)
#pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= decay;
            const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
            s[r] += k * ((c[256 + wave * 16 + r] - mem) * beta);
            const f32 y = lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
            if (lane == 0) o[wave * 16 + r] = y;
            *(f32x4*)(ssm_out + base + r * D) = s[r];
        }
        barrier();
        if (wave == 0) {
            f32 y[4], n = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) { y[i] = o[lane * 4 + i]; n += y[i] * y[i]; }
            n = rsqrt(lane_sum<32>(n) / (f32)D + a.eps);
#pragma unroll
            for (int i = 0; i < 4; ++i) a.out[(i64)t * HV * D + h * D + lane * 4 + i] = y[i] * n * a.norm[lane * 4 + i] * sigmoid(xt[GZ + h * D + lane * 4 + i]);
        }
        barrier();
    }
}

// ================================================================ linear attention, prompts
struct PGdnArgs {
    const f16* x; f16* c; const f32* conv; const f32* a_neg; const f32* dt_bias; const f32* norm;
    const f32* conv_in; f32* conv_out; const f32* ssm_in; f32* ssm_out; f16* o; f32* prep; i32 T; f32 eps;
};
// Per token, what every row of the state needs: normalized q and k of the 16 key heads, decay and beta of the 32 value heads.
#define PREP (4096 + 2 * HV)                               // floats per token: q 2048 | k 2048 | decay | beta
// One wave per key head and kind, the same arithmetic as the decode kernel; the groups from 32 on do decay and beta.
KERNEL WG(32) void p_gdn_prep(PGdnArgs a) {
    const int g = gid(), t = gidy(), lane = tid();
    f32* p = a.prep + (i64)t * PREP;
    if (HV > 32 ? g >= 32 : g == 32) {
        const int h = HV > 32 ? (g - 32) * 32 + lane : lane;
        if (HV > 32 && h >= HV) return;
        const f16* x = a.x + (i64)t * GDIM;
        p[4096 + h] = __ocml_exp_f32(a.a_neg[h] * softplus((f32)x[GALPHA + h] + a.dt_bias[h]));
        p[4096 + HV + h] = sigmoid((f32)x[GBETA + h]);
        return;
    }
    const f16x4 r = *(const f16x4*)(a.c + (i64)t * GCONV + g * D + lane * 4);  // q heads 0-15, then k heads
    f32x4 v = {(f32)r.x, (f32)r.y, (f32)r.z, (f32)r.w};
    v *= rsqrt(lane_sum<32>(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) + 1e-6f) * (g < HK ? 0.08838834764831845f : 1.0f);
    *(f32x4*)(p + g * D + lane * 4) = v;
}
// Causal 4-tap convolution + SiLU, all tokens in parallel, CONV_T in a group: a token needs the three before it, which are then
// fetched once and not four times. The last token's group writes the new conv state.
#define CONV_T 8
KERNEL WG(256) void p_conv(PGdnArgs a) {
    const int ch = gid() * 256 + tid(), t0 = gidy() * CONV_T;
    f32 w[4], x[CONV_T + 3];                               // x[i]: token t0 - 3 + i
#pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = a.conv[ch * 4 + i];
#pragma unroll
    for (int i = 0; i < 3; ++i) x[i] = t0 > 0 ? (f32)a.x[(i64)(t0 - 3 + i) * GDIM + ch] : a.conv_in[ch * 3 + i];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) x[3 + i] = (f32)a.x[(i64)(t0 + i < a.T ? t0 + i : a.T - 1) * GDIM + ch];
#pragma unroll
    for (int i = 0; i < CONV_T; ++i) {
        const int t = t0 + i;
        const f32 x0 = x[i], x1 = x[i + 1], x2 = x[i + 2], x3 = x[i + 3];
        if (t < a.T) a.c[(i64)t * GCONV + ch] = (f16)silu(x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3]);
        if (t == a.T - 1) { f32* d = a.conv_out + ch * 3; d[0] = x1; d[1] = x2; d[2] = x3; }
    }
}
// The recurrence itself: one wave owns 4 of a head's 128 state rows and walks the tokens in order. q, k, decay and beta
// come ready from p_gdn_prep (the same numbers this kernel used to work out itself, in every one of its 32 waves per head).
KERNEL WG(32) void p_gdn(PGdnArgs a) {
    const int h = gid(), hk = h % HK, v0 = gidy() * 4, lane = tid();
    const i64 base = ((i64)h * D + v0) * D + lane * 4;
    f32x4 s[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) s[r] = *(const f32x4*)(a.ssm_in + base + r * D);
    constexpr int B = 8;                                   // tokens whose inputs are fetched together: one wait instead of eight
#pragma unroll 1
    for (int t0 = 0; t0 < a.T; t0 += B) {
        f32x4 qs[B], ks[B];
        f16x4 vs[B];
        f32 dc[B], bt[B];
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const int t = t0 + i < a.T ? t0 + i : a.T - 1;
            const f32* p = a.prep + (i64)t * PREP;
            qs[i] = *(const f32x4*)(p + hk * D + lane * 4); ks[i] = *(const f32x4*)(p + 2048 + hk * D + lane * 4);
            vs[i] = *(const f16x4*)(a.c + (i64)t * GCONV + 4096 + h * D + v0);
            dc[i] = p[4096 + h]; bt[i] = p[4096 + HV + h];
        }
#pragma unroll
        for (int i = 0; i < B; ++i) {
            const int t = t0 + i;
            if (t >= a.T) break;
            const f32x4 k = ks[i], q = qs[i];
            const f16x4 vr = vs[i];
            const f32 decay = dc[i], beta = bt[i];
            f16x4 y;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                s[r] *= decay;
                const f32 mem = lane_sum<32>(s[r].x * k.x + s[r].y * k.y + s[r].z * k.z + s[r].w * k.w);
                s[r] += k * (((f32)vr[r] - mem) * beta);
                y[r] = (f16)lane_sum<32>(s[r].x * q.x + s[r].y * q.y + s[r].z * q.z + s[r].w * q.w);
            }
            if (lane == 0) *(f16x4*)(a.o + ((i64)t * HV + h) * D + v0) = y;
        }
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) *(f32x4*)(a.ssm_out + base + r * D) = s[r];
}
// ---------------------------------------------------------------- the same on the matrix units, 16 tokens at a time
// With g_t the sum of the log decays from the block's start to t, S the state before the block (value x key), k and q normalized:
//   A[t][i] = beta_t e^(g_t - g_i) k_t.k_i  (i < t),   P[t][i] = e^(g_t - g_i) q_t.k_i  (i <= t),   T = (1 + A)^-1 diag(beta)
//   Y = v - e^g (S k),   updates D = T Y,   outputs = e^g (S q) + (P T) Y,   S' = e^g15 S + (e^(g15 - g) D)^T k
// which is the token by token recurrence written out. T and P T do not depend on the state: p_gdn_blocks works them out for all
// blocks at once; p_gdn_scan walks the blocks. Nothing is cut to f16: k and q go into the products as they are (their norms are
// put into T, P T and e^g), and FP32 operands are two f16 each, x and the rest x - hi. Tokens past the end: decay 1, beta 0.
// A block in the prep buffer, in f16: k [head][t][c], q [head][t][c], k [head][c][t], v [head][r][t],
// [head][T hi, T lo, PT hi, PT lo][t][i], then as f32 [head][64]: {e^g / |k|, e^g / |q|} of the 16 tokens, e^g15.
// Real states are small (half of them below 0.001) and f16 has few digits there, so everything split in two is scaled by a power
// of two: state and Y by GS (room up to 511; the largest seen is 3), T / |k| by GT (1 / |k| is at most 1000), P T by GP (below 0.1).
#define GS 128.0f
#define GT 32.0f
#define GP 256.0f
#define GB_K 0
#define GB_Q 32768
#define GB_KT 65536
#define GB_V 98304
#define GB_M (GB_V + HV * 2048)
#define GB_S (GB_M + HV * 1024)
#define GB (GB_S + HV * 128)                               // f16 per block of 16 tokens; the engine knows this number too
KERNEL WG(32) void p_gdn_blocks(PGdnArgs a) {
    LDS f32 A[16][16], P[16][16], nks[16], nqs[16], ga[16], be[16];
    const int h = gid(), hk = h % HK, ch = gidy(), n = tid(), r = n & 15, t0 = ch * 16, t = t0 + r;
    const bool ok = t < a.T;
    const f16* src = a.c + (i64)(ok ? t : t0) * GCONV;
    f16* out = (f16*)a.prep + (i64)ch * GB;
    Operand ko[8], qo[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        ko[j] = *(const Operand*)(src + 2048 + hk * D + j * 16 + fa_col(n, 0));
        qo[j] = *(const Operand*)(src + hk * D + j * 16 + fa_col(n, 0));
        if (!ok) { ko[j] = (Operand)(f16)0; qo[j] = (Operand)(f16)0; }
    }
    f32x8 kk = {0, 0, 0, 0, 0, 0, 0, 0}, qk = kk;
    f32 nk = 0, nq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        kk = mmul(ko[j], ko[j], kk);
        qk = mmul(qo[j], ko[j], qk);
#pragma unroll
        for (int e = 0; e < FA_OP; ++e) { nk += (f32)ko[j][e] * (f32)ko[j][e]; nq += (f32)qo[j][e] * (f32)qo[j][e]; }
    }
#if RDNA4
    nk += as_f32(swap16(as_u32(nk))); nq += as_f32(swap16(as_u32(nq)));
#endif
    nk = rsqrt(nk + 1e-6f); nq = rsqrt(nq + 1e-6f) * 0.08838834764831845f;   // 1/sqrt(128)
    if (n < 16) {
        const f16* x = a.x + (i64)(ok ? t : t0) * GDIM;
        nks[r] = nk; nqs[r] = nq;
        ga[r] = ok ? a.a_neg[h] * softplus((f32)x[GALPHA + h] + a.dt_bias[h]) : 0.0f;
        be[r] = ok ? sigmoid((f32)x[GBETA + h]) : 0.0f;
    }
    barrier();
    f32 g[16], sum = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) { sum += ga[i]; g[i] = sum; }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int tt = fa_row(n, i);
        const f32 e = r <= tt ? __ocml_exp_f32(g[tt] - g[r]) * nks[r] : 0.0f;
        A[tt][r] = r < tt ? be[tt] * e * nks[tt] * kk[i] : 0.0f;
        P[tt][r] = e * nqs[tt] * qk[i];
    }
    barrier();
    if (n < 16) {                                          // lane r: column r of T and of P T
        f32 x[16];
        f16* m = out + GB_M + h * 1024 + r;
#pragma unroll
        for (int tt = 0; tt < 16; ++tt) {
            f32 v = tt == r ? be[r] : 0.0f, y = 0;
#pragma unroll
            for (int i = 0; i < tt; ++i) v -= A[tt][i] * x[i];     // x[i] is 0 above the diagonal
            x[tt] = v;
#pragma unroll
            for (int i = 0; i <= tt; ++i) y += P[tt][i] * x[i];
            const f32 w = v * __ocml_exp_f32(g[15] - g[tt]) * (nks[tt] * GT);
            y *= GP;
            const f16 wh = (f16)w, yh = (f16)y;
            m[tt * 16] = wh; m[256 + tt * 16] = (f16)(w - (f32)wh);
            m[512 + tt * 16] = yh; m[768 + tt * 16] = (f16)(y - (f32)yh);
        }
        f32* s = (f32*)(out + GB_S) + h * 64;
        const f32 e = __ocml_exp_f32(g[r]);
        s[r * 2] = e * nk; s[r * 2 + 1] = e * nq * GP;
        if (r == 0) s[32] = __ocml_exp_f32(g[15]);
    }
    // operands in the order the scan reads them (RDNA 3: both halves of the wave hold the same, the first one writes)
    if (h < HK) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (RDNA4 || n < 16) {
                *(Operand*)(out + GB_K + hk * 2048 + r * D + j * 16 + fa_col(n, 0)) = ko[j];
                *(Operand*)(out + GB_Q + hk * 2048 + r * D + j * 16 + fa_col(n, 0)) = qo[j];
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) out[GB_KT + hk * 2048 + (j * 16 + fa_row(n, e)) * 16 + r] = fa_own(ko[j], e);
        }
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) {                         // v: the two halves of the wave take turns
        const int row = j * 8 + (n >> 4) * 4;
        const f16x4 v = *(const f16x4*)(src + 4096 + h * D + row);
#pragma unroll
        for (int e = 0; e < 4; ++e) out[GB_V + h * 2048 + (row + e) * 16 + r] = ok ? v[e] : (f16)0;
    }
}
// One wave: 16 rows (values) of a head's state, all 128 columns (keys). Registers are tight (the state alone takes 64 of 256):
// k and q are fetched AHEAD tiles before their turn, the rest once the first tiles are done with. Rows of a.o up to the next
// multiple of 16 tokens are written.
KERNEL WG(32) void p_gdn_scan(PGdnArgs a) {
    const int h = gid(), hk = h % HK, n = tid(), r = n & 15, row = gidy() * 16 + r, blocks = (a.T + 15) / 16;
    const i64 base = ((i64)h * D + row) * D;
    constexpr int AHEAD = 3;
    f32x8 s[8];                                            // the state times GS
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) s[j][i] = a.ssm_in[base + j * 16 + fa_row(n, i)] * GS;
    const f16* b = (const f16*)a.prep;
    f16* o = a.o + (i64)h * D + row;
    const int kat = hk * 2048 + r * D + fa_col(n, 0);
    Operand k[8], q[8];
    auto fetch = [&](const f16* b, int j) { k[j] = *(const Operand*)(b + GB_K + kat + j * 16); q[j] = *(const Operand*)(b + GB_Q + kat + j * 16); };
#pragma unroll
    for (int j = 0; j < AHEAD; ++j) fetch(b, j);
#pragma unroll 1
    for (int ch = 0; ch < blocks; ++ch) {
        const f32x8 zero = {0, 0, 0, 0, 0, 0, 0, 0};
        f32x8 x = zero, x2 = zero, xl = zero, y = zero;
        Operand kt[8], th, tl, ph, pl, v;
        f32 sx[8], sy[8];
        const f32* sc = (const f32*)(b + GB_S) + h * 64;
        const f16* mp = b + GB_M + h * 1024 + r * 16 + fa_col(n, 0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {                      // S k and S q
            if (j + AHEAD < 8) fetch(b, j + AHEAD);
            if (j == 5) { th = *(const Operand*)mp; tl = *(const Operand*)(mp + 256); v = *(const Operand*)(b + GB_V + h * 2048 + row * 16 + fa_col(n, 0)); }
            if (j == 6) { ph = *(const Operand*)(mp + 512); pl = *(const Operand*)(mp + 768); }
            if (j == 7)
#pragma unroll
                for (int i = 0; i < 8; ++i) { const u32x2 p = *(const u32x2*)(sc + fa_row(n, i) * 2); sx[i] = as_f32(p.x); sy[i] = as_f32(p.y); }
            __asm__ volatile("" ::: "memory");             // keeps the fetches where they are
            Operand hi, lo;
            halves(s[j], hi, lo);
            // A matrix unit rounds its sum 8 times on the way. Several short sums, small values apart: less of that in the result.
            if (j & 1) x2 = mmul(k[j], hi, x2); else x = mmul(k[j], hi, x);
            y = mmul(q[j], hi, y);
            xl = mmul(k[j], lo, xl);
            y = mmul(q[j], lo, y);
        }
        const f32 decay = sc[32];
#pragma unroll
        for (int j = 0; j < 8; ++j) kt[j] = *(const Operand*)(b + GB_KT + hk * 2048 + (j * 16 + r) * 16 + fa_col(n, 0));
        __asm__ volatile("" ::: "memory");
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            x[i] = (f32)fa_own(v, i) * GS - (x[i] + x2[i] + xl[i]) * sx[i];
            y[i] = y[i] * sy[i];
        }
        Operand hi, lo;
        halves(x, hi, lo);
        f32x8 d = mmul(tl, hi, zero);
        y = mmul(pl, hi, y);
        d = mmul(th, lo, d);
        y = mmul(ph, lo, y);
        d = mmul(th, hi, d);
        y = mmul(ph, hi, y);
#pragma unroll
        for (int i = 0; i < 8; ++i) o[(i64)(ch * 16 + fa_row(n, i)) * (HV * D)] = (f16)(y[i] * (1.0f / (GS * GP)));
        d *= 1.0f / GT;
        halves(d, hi, lo);
        if (ch + 1 < blocks) b += GB;                      // after the last block: fetches nobody uses
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const f32x8 u = mmul(kt[j], hi, mmul(kt[j], lo, zero));   // not added to the state inside the matrix unit: 16 roundings instead of one
#pragma unroll
            for (int i = 0; i < 8; ++i) s[j][i] = __builtin_fmaf(s[j][i], decay, u[i]);
            if (j >= 8 - AHEAD) { fetch(b, j - (8 - AHEAD)); __asm__ volatile("" ::: "memory"); }
        }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) a.ssm_out[base + j * 16 + fa_row(n, i)] = s[j][i] * (1.0f / GS);
}
// Norm per head and gate, in place on o.
KERNEL WG(32) void p_gdn_norm(PGdnArgs a) {
    const int h = gid(), t = gidy(), lane = tid(), d0 = h * D + lane * 4;
    const f16x4 z = *(const f16x4*)(a.x + (i64)t * GDIM + GZ + d0);
    f16x4* o = (f16x4*)(a.o + (i64)t * HV * D + d0);
    const f16x4 v = *o;
    const f32 y[4] = {(f32)v.x, (f32)v.y, (f32)v.z, (f32)v.w};
    const f32 n = rsqrt(lane_sum<32>(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]) / (f32)D + a.eps);
    f16x4 r;
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = (f16)(y[i] * n * a.norm[lane * 4 + i] * sigmoid((f32)z[i]));
    *o = r;
}

// ================================================================ MoE, decode
// The router, the shared expert's first half and its own gate side by side.
struct FfnAArgs { const u8* router; const u8* sh; const f32* gate; const f32* x; f32* logits; f32* sy; f32* sg; f32 rscale, sscale; };
template <int T> DEV void ffn_a(const FfnAArgs& a) {
    const int g = gid(), l = tid();
    if (g < EXPERTS / 4) mulv<F16P, T, HL, HN, HR(4)>(a.x, H, [&](int q) { return Row{a.router + (i64)(g * 4 + q) * H * 2, 0}; }, [&](auto sum) { if (l < 4 * T) a.logits[(l % T) * EXPERTS + g * 4 + l / T] = sum(l / T, l % T) * a.rscale; });
    else if (g < EXPERTS / 4 + XM / 4) {
        const int r0 = (g - EXPERTS / 4) * 4;
        mulv<SHARED, T, HL, HN, HR(8)>(a.x, H, [&](int q) { return shared_row(a.sh, 2 * XM, H, pair_row(q >> 2, r0 + (q & 3))); }, [&](auto sum) {
            if (l < 4 * T) { const int r = l / T, t = l % T; a.sy[t * XM + r0 + r] = silu(sum(r, t) * a.sscale) * (sum(4 + r, t) * a.sscale); }
        });
    } else {
        LDS f32 part[HN];
        const int t = g - (EXPERTS / 4 + XM / 4);
        f32 v = 0;
#pragma unroll
        for (int i = 0; i < H / HG; ++i) v += a.x[t * H + l * (H / HG) + i] * a.gate[l * (H / HG) + i];
        v = lane_sum<32>(v);
        if ((l & 31) == 0) part[l >> 5] = v;
        barrier();
#ifdef NEXT
        if (l == 0) a.sg[t] = sigmoid(part[0] + part[1] + part[2] + part[3] + part[4]);
#else
        if (l == 0) a.sg[t] = sigmoid(part[0] + part[1]);
#endif
    }
}
// Top 8 of 256; ties go to the lower id. Their softmax is the softmax over all experts with the rest left out. One wave.
DEV void topk8(const f32* logits, u32* ids, f32* wts) {
    const int lane = tid() & 31;
    f32 key[EXPERTS / 32];
#pragma unroll
    for (int j = 0; j < EXPERTS / 32; ++j) key[j] = logits[lane + j * 32];
    f32 top = 0, sum = 0;
#pragma unroll 1
    for (int k = 0; k < KX; ++k) {
        f32 bk = key[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < EXPERTS / 32; ++j) if (key[j] > bk) { bk = key[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi) { const f32 o = as_f32(ok); if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; } };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi));
        merge(swap16(as_u32(bk)), swap16(bi));
        if (k == 0) top = bk;
        ids[k] = bi;
        wts[k] = __ocml_exp_f32(bk - top);
        sum += wts[k];
        if ((bi & 31) == (u32)lane) key[bi >> 5] = -__builtin_inff();
    }
    const f32 inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < KX; ++k) wts[k] *= inv;
}
// Picks the experts, looks each one up in the on-GPU residency table, and mails the CPU its share.
// One group per token; the mails of one layer lie 16384 bytes apart.
struct RouteArgs { const f32* logits; const f32* x; const i32* table; Route* route; u8* mail; u32 seq, batch; };
KERNEL WG(32) void d_route(RouteArgs a) {
    const int lane = tid(), t = gid();
    const f32* x = a.x + t * H;
    Mail* mail = (Mail*)(a.mail + t * 16384);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX];
    topk8(a.logits + t * EXPERTS, ids, wts);
    u32 cold = 0;
    i32 slots[KX];
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = a.table[ids[k]]; cold += slots[k] < 0; }
    if (cold)
#pragma unroll 1
        for (int b = 0; b < H / 512; ++b) {
            f32x4 v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = ((const f32x4*)(x + b * 512 + lane * 16))[i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mail->x[b * 512 + lane * 16 + i * 4 + j] = v[i][j];
        }
    if (lane < KX) {
        u32 id = 0; f32 wt = 0; i32 sl = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == lane) { id = ids[k]; wt = wts[k]; sl = slots[k]; }
        route->ids[lane] = mail->ids[lane] = id;
        route->wts[lane] = mail->wts[lane] = wt;
        route->slots[lane] = mail->slots[lane] = sl;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}
// The same where the GPU takes some of a token's experts outside VRAM itself and reads them from page-locked RAM while the CPU works on the
// others. The table has -2 - place for an expert at that place there, -1 for one the GPU cannot read. It takes the likeliest first,
// as long as it is done with one more before the CPU would be done without it. Every token for itself: GPU and CPU round differently,
// and a token's result must not depend on which others are in the pass.
#define FROM_RAM (1 << 30)
struct RouteShareArgs : RouteArgs { f32 cpu, gpu, begin; };
KERNEL WG(32) void d_route_share(RouteShareArgs a) {
    const int lane = tid(), t = gid();
    const f32* x = a.x + t * H;
    Mail* mail = (Mail*)(a.mail + t * 16384);
    Route* route = a.route + t;
    u32 ids[KX]; f32 wts[KX];
    topk8(a.logits + t * EXPERTS, ids, wts);
    u32 cold = 0;
    i32 slots[KX];
#pragma unroll
    for (int k = 0; k < KX; ++k) { slots[k] = a.table[ids[k]]; cold += slots[k] < 0; }
    u32 can = 0, take = 0;
#pragma unroll
    for (int k = 0; k < KX; ++k) can += slots[k] < -1;
#pragma unroll
    for (int k = 0; k < KX; ++k) if (take < can && a.begin + a.gpu * (f32)(take + 1) <= a.cpu * (f32)(cold - take)) ++take;
    cold -= take;
#pragma unroll
    for (int k = 0; k < KX; ++k) if (take && slots[k] < -1) { slots[k] = FROM_RAM | (-2 - slots[k]); --take; }
    if (cold)
#pragma unroll 1
        for (int b = 0; b < H / 512; ++b) {
            f32x4 v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = ((const f32x4*)(x + b * 512 + lane * 16))[i];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mail->x[b * 512 + lane * 16 + i * 4 + j] = v[i][j];
        }
    if (lane < KX) {
        u32 id = 0; f32 wt = 0; i32 sl = 0;
#pragma unroll
        for (int k = 0; k < KX; ++k) if (k == lane) { id = ids[k]; wt = wts[k]; sl = slots[k]; }
        route->ids[lane] = mail->ids[lane] = id;
        route->wts[lane] = mail->wts[lane] = wt;
        route->slots[lane] = mail->slots[lane] = sl;
    }
    if (lane == 0) { route->n_cold = cold; mail->n_cold = cold; mail->batch = a.batch; }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&mail->seq, a.seq);
}
// A guess at the experts of the next layer, whose router has seen this layer's input: the best ten, and how far each lies above the line
// between the last that is taken and the first that is not, in standard deviations. Only for what is read early: nothing is calculated with it, and it must not
// decide who calculates, because the running average depends on what came before and GPU and CPU round differently.
#define LOOK 10
#define HINT 12288
struct Hint { volatile u32 seq; u32 ids[LOOK]; f32 above[LOOK]; };
static_assert(sizeof(Mail) <= HINT && HINT + sizeof(Hint) <= 16384);
// `logits`: this layer's, `was`: what the guess before took them for, `bias`: the usual difference, a running average. `now` and `next` are
// the same for the layer to come.
struct LookArgs { const f32* logits; const f32* was; f32* bias; const f32* now; const f32* next; u8* mail; u32 seq; f32 rate; };
KERNEL WG(32) void d_look(LookArgs a) {
    constexpr int N = EXPERTS / 32;
    const int lane = tid(), t = gid();
    const f32* now = a.now + t * EXPERTS;
    Hint* hint = (Hint*)(a.mail + t * 16384 + HINT);
    f32 key[N], sum = 0, sq = 0, best[LOOK + 1];
    u32 ids[LOOK + 1];
#pragma unroll
    for (int j = 0; j < N; ++j) { key[j] = now[lane + j * 32] + a.next[lane + j * 32]; sum += key[j]; sq += key[j] * key[j]; }
    if (t == 0 && a.was)
#pragma unroll
        for (int j = 0; j < N; ++j) { const int e = lane + j * 32; a.bias[e] += a.rate * (a.logits[e] - a.was[e] - a.bias[e]); }
    const f32 mean = lane_sum<32>(sum) / EXPERTS, var = lane_sum<32>(sq) / EXPERTS - mean * mean;
#pragma unroll 1
    for (int k = 0; k <= LOOK; ++k) {
        f32 bk = key[0];
        u32 bi = lane;
#pragma unroll
        for (int j = 1; j < N; ++j) if (key[j] > bk) { bk = key[j]; bi = lane + j * 32; }
        auto merge = [&](u32 ok, u32 oi) { const f32 o = as_f32(ok); if (o > bk || (o == bk && oi < bi)) { bk = o; bi = oi; } };
        merge(xmask<1>(as_u32(bk)), xmask<1>(bi));
        merge(xmask<2>(as_u32(bk)), xmask<2>(bi));
        merge(xmask<4>(as_u32(bk)), xmask<4>(bi));
        merge(xmask<8>(as_u32(bk)), xmask<8>(bi));
        merge(swap16(as_u32(bk)), swap16(bi));
        ids[k] = bi; best[k] = bk;
#pragma unroll
        for (int j = 0; j < N; ++j) if (bi == (u32)(lane + j * 32)) key[j] = -__builtin_inff();
    }
    const f32 line = (best[KX - 1] + best[KX]) * 0.5f, per = 1.0f / __builtin_sqrtf(var + 1e-20f);
    if (lane < LOOK) {
        u32 id = 0; f32 b = 0;
#pragma unroll
        for (int k = 0; k < LOOK; ++k) if (k == lane) { id = ids[k]; b = best[k]; }
        hint->ids[lane] = id;
        hint->above[lane] = (b - line) * per;
    }
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    barrier();
    if (lane == 0) host_store(&hint->seq, a.seq);
}
// The resident experts' first halves: expert e = token * 8 + rank, input x[token], output ey[e].
struct FfnArgs { const u8* arena; const Route* route; const f32* x; f32* ey; const u8* sh; const f32* sy; const f32* sg; f32* us; f32* part; f32 scale; i32 kind; };
// The same with the RAM that has the experts the GPU takes over from the CPU.
struct FfnBothArgs : FfnArgs { const u8* ram; };
// Where an expert's weights are: in its slot in VRAM, or at its place in RAM.
DEV const u8* weights(const FfnBothArgs& a, i32 slot) { return slot & FROM_RAM ? a.ram + (u64)(slot & ~FROM_RAM) * SLOT_BYTES : a.arena + (u64)slot * SLOT_BYTES; }
#define WEIGHTS(p, more) const u8* p; if constexpr (sizeof(a) == sizeof(FfnArgs)) p = a.arena + (u64)slot * SLOT_BYTES more; else p = weights(a, slot) more
// An expert's groups: 64 rows each.
#ifdef NEXT
#define FF1_E(g) ((int)((u32)(g) / 20u))
#define FF1_Q(g) ((int)((u32)(g) % 20u))
#define FF2_E(g) ((int)((u32)(g) / 40u))
#define FF2_Q(g) ((int)((u32)(g) % 40u))
#define FF2_FIRST 1                                          // the first 40 groups are the shared expert's
#else
#define FF1_E(g) ((g) >> 4)
#define FF1_Q(g) ((g) & 15)
#define FF2_E(g) (((g) - 32) >> 5)
#define FF2_Q(g) ((g) & 31)
#define FF2_FIRST 0
#endif
KERNEL WG(GH) void d_ffn1(FfnArgs a) {
    const int g = gid(), l = tid(), e = FF1_E(g), q = FF1_Q(g), t = e / KX;
    const i32 slot = a.route[t].slots[e % KX];
    if (slot < 0) return;
    const u8* p = a.arena + (u64)slot * SLOT_BYTES;
#ifdef IQ
    const auto out = [&](auto sum) { if (l < 32) a.ey[e * XM + q * 32 + l] = silu(sum(l)) * sum(32 + l); };
    switch (a.kind % 3) {
        case 0: tileq<0, H, H / 256, X1>(p, a.x + t * H, q * 64, out); break;
        case 1: tileq<1, H, H / 256, X1>(p, a.x + t * H, q * 64, out); break;
        default: tileq<2, H, H / 256, X1>(p, a.x + t * H, q * 64, out);
    }
#elif defined(NV4)
    const f32* f = (const f32*)(p + NV_FACTORS);
    const f32 fg = f[0], fu = f[1];
    tilen<H, H / 256, X1>(p, a.x + t * H, q * 64, [&](auto sum) { if (l < 32) a.ey[e * XM + q * 32 + l] = silu(sum(l) * fg) * (sum(32 + l) * fu); });
#else
    const auto out = [&](auto sum) { if (l < 32) a.ey[e * XM + q * 32 + l] = silu(sum(l)) * sum(32 + l); };
#ifdef KM
    const u8* up = more_of(a.sh, a.kind, a.route[t].ids[e % KX]).up;
    switch (km_up(a.kind)) {
        case 4: tilek<4, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out); break;
        case 6: tilek<6, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out, up); break;
        case 8: tilek<8, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out, up); break;
        default: tilek<40, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    }
#elif defined(K3)
    if (a.kind == 4) tilek<3, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    else if (a.kind == 5) tilek<14, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    else tilek<4, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
#elif defined(K4)
    if (a.kind & 1) tilek<5, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    else tilek<4, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
#else
    tilev<H, H / 256>(p, p + X1, a.x + t * H, q * 64, out);
#endif
#endif
}
KERNEL WG(GH) void d_ffn1_both(FfnBothArgs a) {
    const int g = gid(), l = tid(), e = FF1_E(g), q = FF1_Q(g), t = e / KX;
    const i32 slot = a.route[t].slots[e % KX];
    if (slot < 0) return;
    const u8* p = weights(a, slot);
#ifdef IQ
    const auto out = [&](auto sum) { if (l < 32) a.ey[e * XM + q * 32 + l] = silu(sum(l)) * sum(32 + l); };
    switch (a.kind % 3) {
        case 0: tileq<0, H, H / 256, X1>(p, a.x + t * H, q * 64, out); break;
        case 1: tileq<1, H, H / 256, X1>(p, a.x + t * H, q * 64, out); break;
        default: tileq<2, H, H / 256, X1>(p, a.x + t * H, q * 64, out);
    }
#elif defined(NV4)
    const f32* f = (const f32*)(p + NV_FACTORS);
    const f32 fg = f[0], fu = f[1];
    tilen<H, H / 256, X1>(p, a.x + t * H, q * 64, [&](auto sum) { if (l < 32) a.ey[e * XM + q * 32 + l] = silu(sum(l) * fg) * (sum(32 + l) * fu); });
#else
    const auto out = [&](auto sum) { if (l < 32) a.ey[e * XM + q * 32 + l] = silu(sum(l)) * sum(32 + l); };
#ifdef KM
    const u8* up = more_of(a.sh, a.kind, a.route[t].ids[e % KX]).up;
    switch (km_up(a.kind)) {
        case 4: tilek<4, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out); break;
        case 6: tilek<6, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out, up); break;
        case 8: tilek<8, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out, up); break;
        default: tilek<40, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    }
#elif defined(K3)
    if (a.kind == 4) tilek<3, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    else if (a.kind == 5) tilek<14, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    else tilek<4, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
#elif defined(K4)
    if (a.kind & 1) tilek<5, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
    else tilek<4, H, H / 256, X1>(p + UP_AT(a.kind), a.x + t * H, q * 64, out);
#else
    tilev<H, H / 256>(p, p + X1, a.x + t * H, q * 64, out);
#endif
#endif
}
// The second halves, the shared expert's included.
template <int T, class Args> DEV void ffn2(const Args& a) {
    const int g = gid(), l = tid();
    if (g < H / 64) {
        mulv<SHARED, T, 4, XM / 128, 8>(a.sy, XM, [&](int q) { return shared_row(a.sh, H, XM, g * 64 + q); }, [&](auto sum) {
#pragma unroll
            for (int j = l; j < 64 * T; j += XM / 4) a.us[(j % T) * H + g * 64 + j / T] = sum(j / T, j % T) * a.scale * a.sg[j % T];
        });
        return;
    }
    const int e = FF2_E(g) - FF2_FIRST, q = FF2_Q(g);
    const i32 slot = a.route[e / KX].slots[e % KX];
    if (slot < 0) return;
#ifdef IQ
    WEIGHTS(p, + IQ_DOWN);
    const auto out = [&](auto sum) { if (l < 64) a.part[(i64)e * H + q * 64 + l] = sum(l); };
    switch (a.kind / 3) {
        case 0: tileq<0, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out); break;
        case 1: tileq<1, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out); break;
        default: tileq<2, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out);
    }
#elif defined(NV4)
    WEIGHTS(nv, );
    const f32 fd = ((const f32*)(nv + NV_FACTORS))[2];
    tilen<XM, XM / 128, X2>(nv + NV_DOWN, a.ey + e * XM, q * 64, [&](auto sum) { if (l < 64) a.part[(i64)e * H + q * 64 + l] = sum(l) * fd; });
#else
    const auto out = [&](auto sum) { if (l < 64) a.part[(i64)e * H + q * 64 + l] = sum(l); };
#ifdef KM
    WEIGHTS(p, );
    const u8* more = more_of(a.sh, a.kind, a.route[e / KX].ids[e % KX]).down;
    switch (km_down(a.kind)) {
        case 4: tilek<4, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out); break;
        case 6: tilek<6, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out, more); break;
        case 8: tilek<8, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out, more); break;
        default: tilek<40, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out);
    }
#elif defined(K3)
    WEIGHTS(p, );
    tilek<4, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out);
#elif defined(K4)
    WEIGHTS(p, );
#ifdef NEXT
    if (a.kind & 2) tilek<8, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out, p + Q8_MORE);
    else tilek<51, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out);
    return;
#endif
    if (a.kind & 2) tilek<6, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out);
    else tilek<5, XM, XM / 128, X2>(p, a.ey + e * XM, q * 64, out);
#else
    WEIGHTS(p, + X1 + X1S);
    tilev<XM, XM / 128>(p, p + X2, a.ey + e * XM, q * 64, out);
#endif
#endif
}
#define FFN(T)                                                     \
    KERNEL WG(HG) void d_ffn_a_t##T(FfnAArgs a) { ffn_a<T>(a); }   \
    KERNEL WG(XM / 4) void d_ffn2_t##T(FfnArgs a) { ffn2<T>(a); } \
    KERNEL WG(XM / 4) void d_ffn2_both_t##T(FfnBothArgs a) { ffn2<T>(a); }
PER_T(FFN)

// ================================================================ prompts: matrix times matrix
struct PMulArgs { const u8* w; const u8* s; const f16* x; f16* y; i32 T, K, N, stride; f32 scale; i32 rows; }; // rows: see GemmArgs
template <int FMT> DEV void pmul(const PMulArgs& a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    Acc<4, 4> c;
    gemm<FMT, 2, 2, 4, 4, 32>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = (f16)(v * a.scale);
    });
}
KERNEL WG(128) void p_mul_q8(PMulArgs a) { pmul<Q8>(a); }
// The same for a matrix in a K format or IQ4_XS, see d_mulk.
struct PMulKArgs { const u8* w; const f16* x; f16* y; i32 T, K, N, stride, fmt, rows; }; // rows: see GemmArgs
KERNEL WG(128) void p_mul_k(PMulKArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = (a.rows ? gidy() : gid()) * 128, r0 = (a.rows ? gid() : gidy()) * 128;
    Acc<4, 4> c;
    const auto x = [&](int t) { return a.x + (i64)(t0 + t) * a.K; };
    switch (a.fmt) {
        case 4: gemm<KR4, 2, 2, 4, 4, 32>(m, a.w, 0, a.K, r0, a.N, a.T - t0, x, c); break;
        case 5: gemm<KR5, 2, 2, 4, 4, 32>(m, a.w, 0, a.K, r0, a.N, a.T - t0, x, c); break;
        case 6: gemm<K6, 2, 2, 4, 4, 32>(m, a.w, 0, a.K, r0, a.N, a.T - t0, x, c); break;
        default: gemm<XR4, 2, 2, 4, 4, 32>(m, a.w, 0, a.K, r0, a.N, a.T - t0, x, c);
    }
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) {
        if (t0 + t < a.T && r0 + r < a.N) a.y[(i64)(t0 + t) * a.stride + r0 + r] = (f16)v;
    });
}
// The squeeze of a mixer: few rows, very long ones. Small tiles, so that all compute units get work.
KERNEL WG(256) void p_low(PMulArgs a) {
    LDS Tile<128, 64, 64> m;
    const int t0 = gid() * 128, r0 = gidy() * 64;
    Acc<2, 2> c;
    gemm<Q8, 4, 2, 2, 2, 64>(m, a.w, a.s, a.K, r0, a.N, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * a.K; }, c);
    gemm_out<4, 2, 2>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * LOW + r0 + r] = (f16)silu(v * 0.25f); });
}
// The same in two steps: a group multiplies all rows with an eighth of the columns, so that every input is fetched once and not
// once per 64 rows; then the eighths are added. y: [token][eighth][row], FP32.
#define LOW_SPLIT 8
struct PLowArgs { const u8* w; const u8* s; const f16* x; f32* part; f16* y; i32 T; f32 scale; };
KERNEL WG(LOW) void p_low1(PLowArgs a) {
    LDS Tile<128, LOW, 64> m;
    const int t0 = gid() * 128, e = gidy(), k0 = e * (WIDE / LOW_SPLIT);
    Acc<4, 4> c;
    gemm<Q8, 2, LOW / 64, 4, 4, 64>(m, a.w + k0, a.s + k0 / 16, WIDE, 0, LOW, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * WIDE + k0; }, c, WIDE / LOW_SPLIT);
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.part[((i64)(t0 + t) * LOW_SPLIT + e) * LOW + r] = v; });
}
// The same for a squeeze that the file has as bf16; its factor is a power of two, so it may go in before the eighths are added.
KERNEL WG(LOW) void p_lowh1(PLowArgs a) {
    LDS Tile<128, LOW, 64> m;
    const int t0 = gid() * 128, e = gidy(), k0 = e * (WIDE / LOW_SPLIT);
    Acc<4, 4> c;
    gemm<F16P, 2, LOW / 64, 4, 4, 64>(m, a.w + k0 * 2, 0, WIDE, 0, LOW, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * WIDE + k0; }, c, WIDE / LOW_SPLIT);
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.part[((i64)(t0 + t) * LOW_SPLIT + e) * LOW + r] = v * a.scale; });
}
KERNEL WG(LOW) void p_low2(PLowArgs a) {
    const int t = gid(), r = tid();
    f32 v[LOW_SPLIT];
#pragma unroll
    for (int e = 0; e < LOW_SPLIT; ++e) v[e] = a.part[((i64)t * LOW_SPLIT + e) * LOW + r];
#pragma unroll
    for (int d = LOW_SPLIT / 2; d; d >>= 1)
#pragma unroll
        for (int e = 0; e < d; ++e) v[e] += v[e + d];
    a.y[(i64)t * LOW + r] = (f16)silu(v[0] * 0.25f);
}
KERNEL WG(128) void p_mul(PMulArgs a) { pmul<F16P>(a); }

// The second half of a mixer. A wave holds the four streams of the same 16 values.
struct PMixArgs { const u8* w; const f16* lo; const f16* xn; f16* y; i32 T; f32 scale; const u8* s; };
template <int FMT> DEV void pmix(const PMixArgs& a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gid() * 128, g = gidy(), l = tid(), wave = l >> 5, n = l & 31;
    Acc<4, 4> c;
    gemm<FMT, 2, 2, 4, 4, 32>(m, a.w, a.s, LOW, g * 128, WIDE, a.T - t0, [&](int t) { return a.lo + (i64)(t0 + t) * LOW; }, c);
    const int h = (g * 2 + (wave >> 1)) * 16 + (n & 15);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const i64 t = t0 + mm_token((wave & 1) * 64 + j * 16, n, q);
            if (t >= a.T) continue;
            f32 v = 0;
#pragma unroll
            for (int s = 0; s < STREAMS; ++s) v += (f32)a.xn[t * WIDE + s * H + h] * sigmoid(c.c[j][s][q] * a.scale);
            a.y[t * H + h] = (f16)(v * 0.25f);
        }
}
KERNEL WG(128) void p_mix(PMixArgs a) { pmix<F16P>(a); }
KERNEL WG(128) void p_mix_q8(PMixArgs a) { pmix<Q8>(a); }
struct PRouterArgs { const u8* w; const f16* x; f32* y; i32 T; f32 scale; };
KERNEL WG(128) void p_router(PRouterArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gidy() * 128, r0 = gid() * 128;
    Acc<4, 4> c;
    gemm<F16P, 2, 2, 4, 4, 32>(m, a.w, 0, H, r0, EXPERTS, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * H; }, c);
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * EXPERTS + r0 + r] = v * a.scale; });
}
struct PRouteArgs { const f32* logits; u32* ids; f32* wts; };
KERNEL WG(32) void p_route(PRouteArgs a) {
    const int t = gid(), lane = tid();
    u32 ids[KX]; f32 wts[KX];
    topk8(a.logits + (i64)t * EXPERTS, ids, wts);
    if (lane == 0)
#pragma unroll
        for (int k = 0; k < KX; ++k) { a.ids[t * KX + k] = ids[k]; a.wts[t * KX + k] = wts[k]; }
}
// silu(gate) * up of the results of a wave, whose four row blocks are gate, gate, up, up. store(token in tile, row, value).
template <int TW, class Store> DEV void pair_out(const Acc<4, 4>& c, f32 scale, Store store) {
    const int l = tid(), wave = l >> 5, n = l & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token((wave % TW) * 64 + j * 16, n, q), (wave / TW) * 32 + i * 16 + (n & 15), silu(c.c[j][i][q] * scale) * (c.c[j][i + 2][q] * scale));
}
// The same with a factor each for gate and up.
template <int TW, class Store> DEV void pair_out2(const Acc<4, 4>& c, f32 fg, f32 fu, Store store) {
    const int l = tid(), wave = l >> 5, n = l & 31;
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int q = 0; q < 8; ++q) store(mm_token((wave % TW) * 64 + j * 16, n, q), (wave / TW) * 32 + i * 16 + (n & 15), silu(c.c[j][i][q] * fg) * (c.c[j][i + 2][q] * fu));
}
// The shared expert's first half: y [T][512].
struct PSharedArgs { const u8* w; const f16* x; f16* y; i32 T; f32 scale; };
KERNEL WG(128) void p_shared1(PSharedArgs a) {
    LDS Tile<128, 128, 32> m;
    const int t0 = gidy() * 128, g = gid();
    Acc<4, 4> c;
    gemm<SHARED, 2, 2, 4, 4, 32>(m, a.w, shared_scales(a.w, 2 * XM, H), H, g * 128, 2 * XM, a.T - t0, [&](int t) { return a.x + (i64)(t0 + t) * H; }, c);
    pair_out<2>(c, a.scale, [&](int t, int r, f32 v) { if (t0 + t < a.T) a.y[(i64)(t0 + t) * XM + g * 64 + r] = (f16)v; });
}
// Routed experts: up to 128 tokens of one expert per group. task = token * 8 + rank.
struct Group { const u8* expert; u32 off; u32 cnt; };
#ifdef KM
// With the shared expert's second matrix, behind which the upper bits lie. A group's `cnt` has the expert's number in its upper half.
struct ExpertArgs { const Group* groups; const u32* tasks; const f16* x; f16* inter; f32* part; i32 kind; const u8* sh; };
DEV Group group_of(const ExpertArgs& a, u32& id) { Group g = a.groups[gidy()]; id = g.cnt >> 16; g.cnt &= 0xFFFFu; return g; }
#else
struct ExpertArgs { const Group* groups; const u32* tasks; const f16* x; f16* inter; f32* part; i32 kind; };
#endif
KERNEL WG(256) void p_expert1(ExpertArgs a) {
    LDS Tile<128, 256, 64> m;
#ifdef KM
    u32 id;
    const Group g = group_of(a, id);
#else
    const Group g = a.groups[gidy()];
#endif
    const int y = gid();
    Acc<4, 4> c;
    LDS u32 token[128];                                     // looked up once, not again for every piece of the rows
    if (tid() < g.cnt) token[tid()] = a.tasks[g.off + tid()] / KX;
    barrier();
    const auto x = [&](int t) { return a.x + (i64)token[t] * H; };
#ifdef IQ
    switch (a.kind % 3) {
        case 0: gemm<IQ8T, 2, 4, 4, 4, 64>(m, g.expert, 0, H, y * 256, 2 * XM, g.cnt, x, c); break;
        case 1: gemm<IQ4T, 2, 4, 4, 4, 64>(m, g.expert, 0, H, y * 256, 2 * XM, g.cnt, x, c); break;
        default: gemm<IQ4XT, 2, 4, 4, 4, 64>(m, g.expert, 0, H, y * 256, 2 * XM, g.cnt, x, c);
    }
    pair_out<2>(c, 1.0f, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * XM + y * 128 + r] = (f16)v; });
#elif defined(NV4)
    gemm<NV4T, 2, 4, 4, 4, 64>(m, g.expert, 0, H, y * 256, 2 * XM, g.cnt, x, c);
    const f32* f = (const f32*)(g.expert + NV_FACTORS);
    pair_out2<2>(c, f[0], f[1], [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * XM + y * 128 + r] = (f16)v; });
#else
#ifdef KM
    const u8* up = more_of(a.sh, a.kind, id).up;
    switch (km_up(a.kind)) {
        case 4: gemm<K4T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c); break;
        case 6: gemm<K6T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), up, H, y * 256, 2 * XM, g.cnt, x, c); break;
        case 8: gemm<K8T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), up, H, y * 256, 2 * XM, g.cnt, x, c); break;
        default: gemm<K40T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c);
    }
#elif defined(K3)
    if (a.kind == 4) gemm<I3T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c);
    else if (a.kind == 5) gemm<I4T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c);
    else gemm<K4T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c);
#elif defined(K4)
    if (a.kind & 1) gemm<K5T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c);
    else gemm<K4T, 2, 4, 4, 4, 64>(m, g.expert + UP_AT(a.kind), 0, H, y * 256, 2 * XM, g.cnt, x, c);
#else
    gemm<Q8T, 2, 4, 4, 4, 64>(m, g.expert, g.expert + X1, H, y * 256, 2 * XM, g.cnt, x, c);
#endif
    pair_out<2>(c, 1.0f, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.inter[(i64)(g.off + t) * XM + y * 128 + r] = (f16)v; });
#endif
}
KERNEL WG(256) void p_expert2(ExpertArgs a) {
    LDS Tile<128, 256, 64> m;
#ifdef KM
    u32 id;
    const Group g = group_of(a, id);
#else
    const Group g = a.groups[gidy()];
#endif
    const int r0 = gid() * 256;
    Acc<4, 4> c;
    const auto x = [&](int t) { return a.inter + (i64)(g.off + t) * XM; };
#ifdef IQ
    switch (a.kind / 3) {
        case 0: gemm<IQ8T, 2, 4, 4, 4, 64>(m, g.expert + IQ_DOWN, 0, XM, r0, H, g.cnt, x, c); break;
        case 1: gemm<IQ4T, 2, 4, 4, 4, 64>(m, g.expert + IQ_DOWN, 0, XM, r0, H, g.cnt, x, c); break;
        default: gemm<IQ4XT, 2, 4, 4, 4, 64>(m, g.expert + IQ_DOWN, 0, XM, r0, H, g.cnt, x, c);
    }
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * H + r0 + r] = v; });
#elif defined(NV4)
    gemm<NV4T, 2, 4, 4, 4, 64>(m, g.expert + NV_DOWN, 0, XM, r0, H, g.cnt, x, c);
    const f32 fd = ((const f32*)(g.expert + NV_FACTORS))[2];
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * H + r0 + r] = v * fd; });
#else
#ifdef KM
    const u8* more = more_of(a.sh, a.kind, id).down;
    switch (km_down(a.kind)) {
        case 4: gemm<K4T, 2, 4, 4, 4, 64>(m, g.expert, 0, XM, r0, H, g.cnt, x, c); break;
        case 6: gemm<K6T, 2, 4, 4, 4, 64>(m, g.expert, more, XM, r0, H, g.cnt, x, c); break;
        case 8: gemm<K8T, 2, 4, 4, 4, 64>(m, g.expert, more, XM, r0, H, g.cnt, x, c); break;
        default: gemm<K40T, 2, 4, 4, 4, 64>(m, g.expert, 0, XM, r0, H, g.cnt, x, c);
    }
#elif defined(K3)
    gemm<K4T, 2, 4, 4, 4, 64>(m, g.expert, 0, XM, r0, H, g.cnt, x, c);
#elif defined(K4)
#ifdef NEXT
    if (a.kind & 2) gemm<K8T, 2, 4, 4, 4, 64>(m, g.expert, g.expert + Q8_MORE, XM, r0, H, g.cnt, x, c);
    else gemm<K51T, 2, 4, 4, 4, 64>(m, g.expert, 0, XM, r0, H, g.cnt, x, c);
#else
    if (a.kind & 2) gemm<K6T, 2, 4, 4, 4, 64>(m, g.expert, 0, XM, r0, H, g.cnt, x, c);
    else gemm<K5T, 2, 4, 4, 4, 64>(m, g.expert, 0, XM, r0, H, g.cnt, x, c);
#endif
#else
    const u8* w = g.expert + X1 + X1S;
    gemm<Q8T, 2, 4, 4, 4, 64>(m, w, w + X2, XM, r0, H, g.cnt, x, c);
#endif
    gemm_out<2, 4, 4>(c, [&](int t, int r, f32 v) { if (t < (int)g.cnt) a.part[(i64)a.tasks[g.off + t] * H + r0 + r] = v; });
#endif
}

// ================================================================ attention
// KV lies at the top end of the expert arena in blocks of 4096 positions growing downwards; each block holds, for each of the
// 10 attention layers: keys and values (2 heads x 256 x f16 each) and the raw indexer key (128 x f16) per position, and the
// finished indexer key per four positions.
#define KV_POS 4096u
#define KV_LAYER (KV_POS * 2u * (2u * AK * AD + ID + ID / 4u))
#define KV_BLOCK ((u64)ATTNS * KV_LAYER)
DEV f16* kv_block(u8* end, int layer, u32 pos) { return (f16*)(end - ((pos / KV_POS) + 1) * KV_BLOCK + (u64)layer * KV_LAYER); }
DEV f16* kv_k(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + (pos % KV_POS) * (AK * AD); }
// Values in groups of four positions, element by element: the four values of one element are one 8-byte read, which the
// matrix units want (they sum over positions). Groups never cross a block, and a token's keys come in whole groups.
DEV f16* kv_v4(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * AK * AD + (pos % KV_POS / 4) * (4 * AK * AD); }
DEV f16& kv_v(u8* end, int layer, u32 pos, int c) { return kv_v4(end, layer, pos)[c * 4 + (pos & 3)]; }
DEV f16* kv_r(u8* end, int layer, u32 pos) { return kv_block(end, layer, pos) + KV_POS * 2 * AK * AD + (pos % KV_POS) * ID; }
DEV f16* kv_b(u8* end, int layer, u32 blk) { return kv_block(end, layer, blk * 4) + KV_POS * (2 * AK * AD + ID) + (blk % (KV_POS / 4)) * ID; }

// --kv int8, --kv nvfp4, --kv q4_0: keys and values at 8.25 or 4.5 bits per element instead of 16, so that more context fits; the
// indexer's keys stay as they are. Not exact: what the f16 KV would hold is rounded once more (src/qwen4/kvq.rs has the same in
// Rust, and the tests).
//   int8:  64 elements share a scale d, an f16; an element is q d, q = -127 .. 127 (the rule of Strata's int8 KV).
//   NVFP4: 16 elements share a scale of 4 + 3 bits (`ue4m3`); an element is 0, 1, 2, 3, 4, 6, 8 or 12 times it, with a sign.
//   Q4_0:  32 elements share a scale d, an f16 of no more than 8 leading bits; an element is (q - 8) d, q = 0 .. 15.
// Decode and prompts read the same numbers. At 4 bits every element is exactly an f16, which all kernels get in the same way.
// At 8 bits it is q d itself, which FP32 holds exactly: no kernel rounds it, and the matrix units get q, not q d (see p_int8).
// 4 bits: eight elements lie in four bytes, byte j holding elements j and j + 4 (upper half). One head of a key: 128 bytes of
// elements, then 16 of scales. One head of the values of four positions: [8 elements][byte j][position], then [scale][position]:
// a position owns whole bytes, and the four values of an element are still one read.
// 8 bits: a byte per element, q + 128. One head of a key: 256 bytes, then its 4 scales; of the values of four positions:
// [element][position], then [scale][position].
enum { KF16, KNV4, KQ4, KI8 };
#define KVS(M) M(, KF16) M(_n, KNV4) M(_q, KQ4)            // kernels that f16 and 4 bits share a template for; 8 bits have their own
template <int KV> constexpr int KQ_EL = KV == KI8 ? AD : AD / 2;                        // bytes of the elements of one head of a key
template <int KV> constexpr int KQ_HEAD = KQ_EL<KV> + (KV == KI8 ? 8 : 16);             // and with its scales
template <int KV> constexpr u32 KQ_LAYER = KV_POS * (2u * AK * KQ_HEAD<KV> + 2u * ID + ID / 2u);
template <int KV> DEV u8* kq_block(u8* end, int layer, u32 pos) { return end - ((pos / KV_POS) + 1) * ((u64)ATTNS * KQ_LAYER<KV>) + (u64)layer * KQ_LAYER<KV>; }
template <int KV> DEV u8* kq_k(u8* end, int layer, u32 pos) { return kq_block<KV>(end, layer, pos) + (pos % KV_POS) * (AK * KQ_HEAD<KV>); }
template <int KV> DEV u8* kq_v4(u8* end, int layer, u32 pos) { return kq_block<KV>(end, layer, pos) + KV_POS * AK * KQ_HEAD<KV> + (pos % KV_POS / 4) * (4 * AK * KQ_HEAD<KV>); }
// The indexer's keys, wherever the kind of KV leaves them.
template <int KV> DEV f16* kv_raw(u8* end, int layer, u32 pos) {
    if constexpr (KV == KF16) return kv_r(end, layer, pos);
    else return (f16*)(kq_block<KV>(end, layer, pos) + KV_POS * 2 * AK * KQ_HEAD<KV>) + (pos % KV_POS) * ID;
}
template <int KV> DEV f16* kv_blk(u8* end, int layer, u32 blk) {
    if constexpr (KV == KF16) return kv_b(end, layer, blk);
    else return (f16*)(kq_block<KV>(end, layer, blk * 4) + KV_POS * (2 * AK * KQ_HEAD<KV> + 2 * ID)) + (blk % (KV_POS / 4)) * ID;
}
// Reading. Four elements from the lower (or upper) halves of w's bytes, before scaling: the f16 of all their values have a
// zero low byte, so a look-up of bytes gives them (as `mx_hi` does for MXFP4, whose values NVFP4 shares).
DEV u32 q4_hi(u32 q) {
    const u32 pos = __builtin_amdgcn_perm(0x47464544u, 0x42403C00u, q & 0x07070707u);   // q - 8 = 0 .. 7
    const u32 neg = __builtin_amdgcn_perm(0xBCC0C2C4u, 0xC5C6C7C8u, q & 0x07070707u);   // q - 8 = -8 .. -1
    const u32 m = (q >> 3 & 0x01010101u) * 255u;
    return (pos & m) | (neg & ~m);
}
template <int KV> DEV f16x4 four(u32 w, bool upper) {
    const u32 h = KV == KNV4 ? (upper ? mx_hi(w >> 4, w) : mx_hi(w, w << 4)) : q4_hi(upper ? w >> 4 : w);
    return __builtin_bit_cast(f16x4, (u32x2){__builtin_amdgcn_perm(0u, h, 0x010C000Cu), __builtin_amdgcn_perm(0u, h, 0x030C020Cu)});
}
template <int KV> constexpr int K4_SHARE = KV == KNV4 ? 4 : 5;                          // 2^this elements share a scale
// A head's scale number b, and those of a group's four positions.
template <int KV> DEV f16 scale_of(const u8* scales, int b) {
    if constexpr (KV == KNV4) return (f16)ue4m3(scales[b]);
    else return ((const f16*)scales)[b];
}
// NVFP4's four at once, without arithmetic on floats: a code c from 8 on is the f16 with the bits (c << 7) + 0x1C00, and the
// seven smaller ones (c / 1024) come from a table. Codes are below 128 here.
DEV f16x4 ue4m3x4(u32 c) {
    const u32 n = ((((c & 0x78787878u) + 0x7F7F7F7Fu) & 0x80808080u) >> 7) * 255u;             // 0xFF where the code is 8 or more
    const u32 hi = ((((c >> 1) & 0x3F3F3F3Fu) + 0x1C1C1C1Cu) & n) | (__builtin_amdgcn_perm(0x1F1E1D1Cu, 0x1A181400u, c & 0x07070707u) & ~n);
    const u32 lo = ((c & 0x01010101u) << 7) & n;
    return __builtin_bit_cast(f16x4, (u32x2){__builtin_amdgcn_perm(hi, lo, 0x05010400u), __builtin_amdgcn_perm(hi, lo, 0x07030602u)});
}
template <int KV> DEV f16x4 scales_of(const u8* scales, int b) {
    if constexpr (KV == KNV4) return ue4m3x4(((const u32*)scales)[b]);
    else return ((const f16x4*)scales)[b];
}
// Elements 8u .. 8u + 7 of one head of a key.
template <int KV> DEV f16x8 eight(const u8* head, int u) {
    const u32 w = ((const u32*)head)[u];
    const f16 s = scale_of<KV>(head + AD / 2, u * 8 >> K4_SHARE<KV>);
    return __builtin_shufflevector(four<KV>(w, false) * s, four<KV>(w, true) * s, 0, 1, 2, 3, 4, 5, 6, 7);
}
// Element e of one head of a group's values, at its four positions; and elements 8u .. 8u + 7.
template <int KV> DEV f16x4 val4(const u8* head, int e) {
    return four<KV>(((const u32*)head)[(e >> 3) * 4 + (e & 3)], (e & 4) != 0) * scales_of<KV>(head + 2 * AD, e >> K4_SHARE<KV>);
}
template <int KV> DEV void vals8(const u8* head, int u, f16x4* v) {
    const u32x4 w = ((const u32x4*)head)[u];
    const f16x4 s = scales_of<KV>(head + 2 * AD, u * 8 >> K4_SHARE<KV>);
#pragma unroll
    for (int j = 0; j < 4; ++j) { v[j] = four<KV>(w[j], false) * s; v[4 + j] = four<KV>(w[j], true) * s; }
}
// Writing. The largest over each 16 or 32 lanes: of whole numbers, which sizes of floats are.
template <int N> DEV u32 lane_max(u32 v) {
    const auto mx = [&](u32 o) { v = o > v ? o : v; };
    mx(xmask<1>(v)); mx(xmask<2>(v)); mx(xmask<4>(v)); mx(xmask<8>(v));
    if constexpr (N == 32) mx(swap16(v));
    return v;
}
// The code of the scale nearest to s; `ue4m3` reads it as half of that.
DEV u32 to_ue4m3(f32 s) {
    if (!(s > 0.0f)) return 0;
    if (s >= 448.0f) return 0x7E;
    if (s < 0.015625f) { const int m = (int)__builtin_rintf(s * 512.0f); return m < 1 ? 1 : m > 8 ? 8 : m; }
    const u32 b = as_u32(s);
    int e = (int)(b >> 23) - 120, m = (int)__builtin_rintf((f32)(b & 0x7FFFFFu) * (1.0f / 1048576.0f));
    if (m == 8) { m = 0; ++e; }
    const u32 c = (u32)e << 3 | (u32)m;
    return c >= 0x7F ? 0x7E : c;
}
// x is one of a head's 256 elements, one per thread. byte: this thread's element and the one four further on (for the
// threads of the first four of eight); scale: that of its 16 or 32 elements, as it is stored.
struct Code4 { u32 byte, scale; };
template <int KV> DEV Code4 code4(f32 x) {
    if constexpr (KV == KNV4) {
        // llama.cpp's and Ember's rule: the largest element becomes 6 times the scale (12 times its half)
        const f32 ax = __builtin_fabsf(x);
        const u32 c = to_ue4m3(as_f32(lane_max<16>(as_u32(ax))) / 6.0f);
        const f32 d = ue4m3(c);
        const f32 r = d > 0.0f ? ax / d : 0.0f;
        u32 m = r < 0.5f ? 0 : r < 1.5f ? 1 : r < 2.5f ? 2 : r < 3.5f ? 3 : r < 5.0f ? 4 : r < 7.0f ? 5 : r < 10.0f ? 6 : 7;
        if (x < 0.0f && m) m |= 8;
        return {m | xmask<4>(m) << 4, c};
    } else {
        // llama.cpp's rule: the element of the largest size becomes -8 d (of two as large, the negative one)
        const u32 b = as_u32(x), top = lane_max<32>(b << 1 | b >> 31);
        f32 d = as_f32(top >> 1 | top << 31) * -0.125f;
        d = as_f32((as_u32(d) + 0x8000u) & 0xFFFF0000u);   // 8 leading bits: every (q - 8) d is an f16
        const f16 dh = (f16)(__builtin_fabsf(d) > 8160.0f ? __builtin_copysignf(8160.0f, d) : d);
        d = (f32)dh;
        int q = d != 0.0f ? (int)(x / d + 8.5f) : 8;
        q = q < 0 ? 0 : q > 15 ? 15 : q;
        return {(u32)q | xmask<4>((u32)q) << 4, (u32)__builtin_bit_cast(u16, dh)};
    }
}
// --kv int8. x is one of a head's 256 elements, one per thread; a and b are the largest sizes in its wave and in the other wave
// of its 64 elements (as whole numbers, which sizes of floats are). The rule of Strata's int8 KV: the scale is the f16 nearest
// to a 127th of the largest size, and the element the nearest whole number of such scales (of two as near, the even one).
// byte: that number + 128.
DEV Code4 code8(f32 x, u32 a, u32 b) {
    const f16 dh = (f16)(as_f32(a > b ? a : b) / 127.0f);
    const f32 d = (f32)dh;
    int q = 0;
    if (d > 0.0f) { q = (int)__builtin_rintf(x / d); q = q < -127 ? -127 : q > 127 ? 127 : q; }
    return {(u32)(q + 128), (u32)__builtin_bit_cast(u16, dh)};
}

struct AttnArgs {
    const void* x;                                         // the fused projection
    u8* kv; f32* q; f32* iq; const f32* nq; const f32* nk; const f32* niq; const f32* nik; const f32* rot; void* y;
    f32* score; const i32* blocks; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;             // pos = position of the first token of this batch
    // Pictures: tokens before `placed` turn by place[position], those after by their position less `shift`.
    i32 placed, shift; const u32x2* place;
};
// How far a token's keys and queries turn: x = in time; the rows and columns of a picture's token on top of that: y = row << 16 | column.
DEV u32x2 place_of(const AttnArgs& a, int p) {
    if (p < a.placed) return a.place[p];
    return (u32x2){(u32)(p - a.shift), 0};
}
// A token looks at everything up to 512 finished blocks; with more, at the 512 best ones and the open block.
DEV int keys_of(const AttnArgs& a, int t) { const int n = a.pos + t + 1; return n / 4 <= TOPB ? n : TOPB * 4 + n % 4; }

// cos and sin of position * 1e7^(-i/32): the product of two exact rotations, for the position's lower 10 bits and the rest.
DEV void turn(const f32* rot, u32 pos, int i, f32& c, f32& s) {
    const f32* a = rot + ((pos & 1023) * 32 + i) * 2;
    const f32* b = rot + ((1024 + (pos >> 10)) * 32 + i) * 2;
    c = a[0] * b[0] - a[1] * b[1];
    s = a[0] * b[1] + a[1] * b[0];
}
// Normalizes the vector whose elements the first N threads hold, weights it, and turns its first 64 elements by the position.
template <int N> DEV f32 ready(f32 v, const f32* norm, const f32* rot, u32x2 pos, f32 eps, f32* sums, f32* first) {
    const int l = tid();
    const f32 r = rsqrt(group_sum<8>(l < N ? v * v : 0.0f, sums) / (f32)N + eps);
    v = l < N ? v * r * norm[l] : 0.0f;
    if (l < 64) first[l] = v;
    barrier();
    if (l < 64) {
        f32 c, s;
        // the frequencies go to time, rows and columns in turn
        const int i = l & 31, axis = i % 3;
        turn(rot, pos.x + (axis == 0 ? 0 : axis == 1 ? pos.y >> 16 : pos.y & 0xFFFF), i, c, s);
        const f32 a = first[l & 31], b = first[32 + (l & 31)];
        v = l < 32 ? a * c - b * s : a * s + b * c;
    }
    return v;
}
// 23 groups per token: 16 query heads, 2 heads of keys and values, 4 indexer query heads, the indexer key.
template <class F, int KV> DEV void attn_prep(const AttnArgs& a) {
    LDS f32 sums[8];
    LDS f32 first[64];
    const int g = gid(), t = gidy(), l = tid();
    const u32 pos = a.pos + t;
    const u32x2 at = place_of(a, pos);
    const F* x = (const F*)a.x + (i64)t * ADIM;
    if (g < AH) {
        const f32 v = ready<AD>((f32)x[g * 512 + l], a.nq, a.rot, at, a.eps, sums, first);
        a.q[((i64)t * AH + g) * AD + l] = v * (1.0f / 16.0f);
    } else if (g < AH + 2) {
        const int h = g - AH;
        const f32 v = ready<AD>((f32)x[PK + h * AD + l], a.nk, a.rot, at, a.eps, sums, first);
        if constexpr (KV == KF16) {
            kv_k(a.kv, a.layer, pos)[h * AD + l] = (f16)v;
            kv_v(a.kv, a.layer, pos, h * AD + l) = (f16)x[PV + h * AD + l];
        } else if constexpr (KV == KI8) {
            LDS u32 tops[2][8];                            // the largest key and the largest value of each wave
            const f32 xk = (f32)(f16)v, xv = (f32)(f16)x[PV + h * AD + l];
            const u32 tk = lane_max<32>(as_u32(__builtin_fabsf(xk))), tv = lane_max<32>(as_u32(__builtin_fabsf(xv)));
            const int w = l >> 5;
            if ((l & 31) == 0) { tops[0][w] = tk; tops[1][w] = tv; }
            barrier();
            const Code4 ck = code8(xk, tops[0][w], tops[0][w ^ 1]), cv = code8(xv, tops[1][w], tops[1][w ^ 1]);
            u8* k = kq_k<KV>(a.kv, a.layer, pos) + h * KQ_HEAD<KV>;
            u8* v4 = kq_v4<KV>(a.kv, a.layer, pos) + h * (4 * KQ_HEAD<KV>);
            const int p4 = pos & 3;
            k[l] = (u8)ck.byte; v4[l * 4 + p4] = (u8)cv.byte;
            if ((l & 63) == 0) { ((u16*)(k + AD))[l >> 6] = (u16)ck.scale; ((u16*)(v4 + 4 * AD))[(l >> 6) * 4 + p4] = (u16)cv.scale; }
        } else {
            const Code4 ck = code4<KV>((f32)(f16)v), cv = code4<KV>((f32)(f16)x[PV + h * AD + l]);
            u8* k = kq_k<KV>(a.kv, a.layer, pos) + h * KQ_HEAD<KV>;
            u8* v4 = kq_v4<KV>(a.kv, a.layer, pos) + h * (4 * KQ_HEAD<KV>);
            const int j = (l >> 3) * 4 + (l & 3), p4 = pos & 3;
            if ((l & 4) == 0) { k[j] = (u8)ck.byte; v4[j * 4 + p4] = (u8)cv.byte; }
            if constexpr (KV == KNV4) {
                if ((l & 15) == 0) { k[AD / 2 + (l >> 4)] = (u8)ck.scale; v4[2 * AD + (l >> 4) * 4 + p4] = (u8)cv.scale; }
            } else if ((l & 31) == 0) { ((u16*)(k + AD / 2))[l >> 5] = (u16)ck.scale; ((u16*)(v4 + 2 * AD))[(l >> 5) * 4 + p4] = (u16)cv.scale; }
        }
    } else if (g < AH + 6) {
        const int h = g - (AH + 2);
        const f32 v = ready<ID>(l < ID ? (f32)x[PIQ + h * ID + l] : 0.0f, a.niq, a.rot, at, a.eps, sums, first);
        if (l < ID) a.iq[((i64)t * IH + h) * ID + l] = v * 0.08838834764831845f; // 1/sqrt(128)
    } else {
        if (l < ID) kv_raw<KV>(a.kv, a.layer, pos)[l] = (f16)x[PIK + l];
        if ((pos & 3) != 3) return;
        // the block is complete: the mean of its four keys, as f16 whether they come from this pass or from the cache
        f32 v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (l < ID) { const int back = 3 - j; v += back <= t ? (f32)(f16)x[PIK + l - (i64)back * ADIM] : (f32)kv_raw<KV>(a.kv, a.layer, pos - back)[l]; }
        v = ready<ID>(v * 0.25f, a.nik, a.rot, place_of(a, pos - 3), a.eps, sums, first);
        if (l < ID) kv_blk<KV>(a.kv, a.layer, pos >> 2)[l] = (f16)v;
    }
}
#define KPREP(S, KV)                                                             \
    KERNEL WG(256) void d_attn_prep##S(AttnArgs a) { attn_prep<f32, KV>(a); }    \
    KERNEL WG(256) void p_attn_prep##S(AttnArgs a) { attn_prep<f16, KV>(a); }
KVS(KPREP)
KPREP(_i, KI8)

// Score of B blocks: the sum over 4 heads of max(0, q . k). T consecutive tokens share one read of the keys.
template <int T, int B, int KV> DEV void idx_scores(const AttnArgs& a, int tf) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * B;
    if (j0 >= (a.pos + tf + T) / 4) return;
    f32 q[T][IH][8];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) q[t][h][i] = a.iq[((tf + t) * IH + h) * ID + sub * 8 + i];
    const f16* base = kv_blk<KV>(a.kv, a.layer, j0);       // B keys never cross a KV block
#pragma unroll 4
    for (int r = 0; r < B / 2; ++r) {
        const int j = r * 2 + (lane >> 4);
        const f16x8 k = *(const f16x8*)(base + j * ID + sub * 8);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            f32 tot = 0;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32 d = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += q[t][h][i] * (f32)k[i];
                d = lane_sum<16>(d);
                tot += d > 0 ? d : 0;
            }
            if (sub == 0 && j0 + j < (a.pos + tf + t + 1) / 4) a.score[(i64)(tf + t) * a.stride + j0 + j] = tot;
        }
    }
}
#define IDX(T) KERNEL WG(32) void d_idx_score_t##T(AttnArgs a) { idx_scores<T, 16, KF16>(a, 0); }
PER_T(IDX)
KERNEL WG(32) void p_idx_score(AttnArgs a) { idx_scores<1, 128, KF16>(a, gidy()); }
// The same where keys and values take 4 bits (both such kinds leave the indexer's keys in the same place), and where they take 8.
#define IDX4(T) KERNEL WG(32) void d_idx_score4_t##T(AttnArgs a) { idx_scores<T, 16, KNV4>(a, 0); }
PER_T(IDX4)
KERNEL WG(32) void p_idx_score4(AttnArgs a) { idx_scores<1, 128, KNV4>(a, gidy()); }
#define IDX8(T) KERNEL WG(32) void d_idx_score8_t##T(AttnArgs a) { idx_scores<T, 16, KI8>(a, 0); }
PER_T(IDX8)
KERNEL WG(32) void p_idx_score8(AttnArgs a) { idx_scores<1, 128, KI8>(a, gidy()); }

// The positions of the chosen blocks, then those of the open one.
KERNEL WG(256) void a_list(AttnArgs a) {
    const int t = gid(), l = tid(), n = a.pos + t + 1, nb = n / 4;
    i32* out = a.list + (i64)t * KEYS;
#pragma unroll
    for (int j = l; j < KEYS; j += 256) {
        if (nb <= TOPB) { if (j < n) out[j] = j; }
        else if (j < TOPB * 4) out[j] = a.blocks[(i64)t * TOPB + j / 4] * 4 + (j & 3);
        else if (j < TOPB * 4 + n % 4) out[j] = nb * 4 + j - TOPB * 4;
    }
}

// Decode: b_hist to b_emit and a_list in one group per token, for up to 32,768 blocks. The same choice in the same order.
KERNEL WG(256) void d_choose(AttnArgs a) {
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

// q . k for `chunk` keys and all 16 heads; heads 0-7 use the first key head, 8-15 the second. list == null: every position so far.
template <int KV> DEV void dot(const AttnArgs& a) {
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
    f32* out = a.dots + (i64)t * AH * KEYS;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        f16x8 k0, k1;
        if constexpr (KV == KF16) {
            const f16* kp = kv_k(a.kv, a.layer, p) + lane * 8;
            k0 = *(const f16x8*)kp; k1 = *(const f16x8*)(kp + AD);
        } else {
            const u8* kp = kq_k<KV>(a.kv, a.layer, p);
            k0 = eight<KV>(kp, lane); k1 = eight<KV>(kp + KQ_HEAD<KV>, lane);
        }
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (f32)(h < AH / 2 ? k0[j] : k1[j]);
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * KEYS + i] = mine;
    }
}
#define DOT(S, KV) KERNEL WG(32) void a_dot##S(AttnArgs a) { dot<KV>(a); }
KVS(DOT)
// Softmax of one head's row, in place.
KERNEL WG(256) void a_soft(AttnArgs a) {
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
KERNEL WG(32) void a_val(AttnArgs a) {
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
// The same for 4-bit keys and values (a_val itself is left as it was: the f16 code must not change with them).
template <int KV> DEV void val4k(const AttnArgs& a) {
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = KEYS / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * KEYS;
    for (int i = i0; i < i1; i += 4) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        const u8* vp = kq_v4<KV>(a.kv, a.layer, p);
        f16x4 va[8], vb[8];
        vals8<KV>(vp, lane, va); vals8<KV>(vp + 4 * KQ_HEAD<KV>, lane, vb);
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
KERNEL WG(32) void a_val_n(AttnArgs a) { val4k<KNV4>(a); }
KERNEL WG(32) void a_val_q(AttnArgs a) { val4k<KQ4>(a); }
template <class F> DEV void attn_sum(const AttnArgs& a) {
    const int t = gidy(), h = gid(), i = tid(), d = h * AD + i, n = keys_of(a, t);
    const int chunks = KEYS / a.chunk, used = (n + a.chunk - 1) / a.chunk;
    f32 s = 0;
#pragma unroll 8
    for (int c = 0; c < used; ++c) s += a.part[((i64)t * chunks + c) * AH * AD + d];
    ((F*)a.y)[(i64)t * AH * AD + d] = (F)(s * sigmoid((f32)((const F*)a.x)[(i64)t * ADIM + h * 512 + 256 + i]));
}
KERNEL WG(256) void d_attn_sum(AttnArgs a) { attn_sum<f32>(a); }
KERNEL WG(256) void p_attn_sum(AttnArgs a) { attn_sum<f16>(a); }

// ---------------------------------------------------------------- attention of a prompt on the matrix units
// One workgroup per token, key head (its 8 query heads) and eighth of the keys, 16 keys at a time, softmax on the fly;
// p_flash_sum joins the eighths. FA_SPLIT parts: enough workgroups to hide the waits for keys and values. FP32 operands made of
// two f16 each: rows 0-7 of a matrix hold the f16 part of 8 heads, rows 8-15 the rest (x - hi, rounded), so the sum of a
// row pair keeps 22 of f32's 24 bits; queries are scaled by a power of two into f16's range first, weights by 2^14, so that
// small elements do not fall into f16's subnormals. Products of f16 are exact in the FP32 sums.
// FA_W waves split the 256 elements: each multiplies its share of queries and keys, the shares of every score are added
// through LDS (in the same order in every wave, so all get the same score), and each wave sums its share of the values.
// Lane layout of the matrix units (prelude.h): operand lane n holds row n % 16, columns fa_col(n, j); result lane n,
// component i is [row fa_row(n, i)][column n % 16].
DEV f32 lane_f32(f32 v, int lane) { return as_f32(__builtin_amdgcn_readlane(as_u32(v), lane)); }
// A workgroup takes eight query heads that share a key head. With 12 heads to a key head (Flash-Next) every second group has
// four of its own; its other four rows repeat them and are not written.
#ifdef NEXT
#define FA_PART (gid() >> 2)
#define FA_KEY ((int)(gid() >> 1) & 1)
#define FA_FIRST (g * 12 + (int)(gid() & 1) * 8)
#define FA_OWN ((gid() & 1) ? 4 : 8)
#else
#define FA_PART (gid() >> 1)
#define FA_KEY (gid() & 1)
#define FA_FIRST g * 8
#define FA_OWN 8
#endif
#define FA_SPLIT 8
#define FA_W 4                                                     // waves per workgroup
#define FA_S (AD / FA_W / 16)                                      // their steps of 16 elements
template <int KV> DEV Operand operand(const u8* head, int u) {        // the elements of a key from 8u on that an operand holds
#if RDNA4
    return eight<KV>(head, u);
#else
    return __builtin_shufflevector(eight<KV>(head, u), eight<KV>(head, u + 1), 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#endif
}
template <bool LIST, int KV> DEV void flash(const AttnArgs& a) {
    LDS f32 ex[2][FA_W][32][8];                                    // [step & 1][wave][lane][component]: shares of the scores
    const int g = FA_KEY, sp = FA_PART, t = gidy(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const int all = keys_of(a, t), span = ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = sp * span;
    const int nk = all < k0 + span ? all : k0 + span, d0 = w * (AD / FA_W);   // keys k0 .. nk - 1
    const i64 at = ((i64)t * FA_SPLIT + sp) * AH + FA_FIRST;         // this part's first head in a.part and a.dots
    const i32* list = a.list + (i64)t * KEYS;                     // LIST: the chosen positions, else 0 .. all - 1
    // Queries: this lane's row r is head g * 8 + r % 8, its f16 part (r < 8) or the rest.
    const f32* q = a.q + ((i64)t * AH + FA_FIRST + (r & (FA_OWN - 1))) * AD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));                 // the other half of the columns
#endif
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;        // big = f * 2^ex2, f in [0.5, 1)
    int e = big > 0 ? 15 - ex2 : 0;                                // big * 2^e < 2^15
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e);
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
    f32 m = -3.4e38f, sum = 0;                                     // running maximum and sum of this lane's head
    // The positions of a step: key row r is key i0 + r; value group q4 starts at key i0 + fa_col(n, 4 q4). Past the end:
    // the step's first key (always one of ours), whose score is dropped and whose values are taken as 0.
    auto where = [&](int i0, u32& kp, u32 (&gp)[FA_OP / 4]) {
        const int ki = i0 + r < nk ? i0 + r : i0;
        kp = LIST ? (u32)list[ki] : (u32)ki;
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) { const int gi = i0 + fa_col(n, q4 * 4) < nk ? i0 + fa_col(n, q4 * 4) : i0; gp[q4] = LIST ? (u32)list[gi] : (u32)gi; }
    };
    u32 kp, gp[FA_OP / 4];
    if (k0 < nk) where(k0, kp, gp);
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        // this step's keys; its values once the keys are multiplied (registers), their wait overlapping the softmax
        Operand ko[FA_S];
        [[maybe_unused]] const f16* vg[FA_OP / 4];
        [[maybe_unused]] const u8* vh[FA_OP / 4];                  // 4 bits: this head of each group
        if constexpr (KV == KF16) {
            const f16* kr = kv_k(a.kv, a.layer, kp) + g * AD + d0 + fa_col(n, 0);
#pragma unroll
            for (int s = 0; s < FA_S; ++s) ko[s] = *(const Operand*)(kr + s * 16);
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) vg[q4] = kv_v4(a.kv, a.layer, gp[q4]) + (g * AD + d0 + r) * 4;
        } else {
            const u8* kr = kq_k<KV>(a.kv, a.layer, kp) + g * KQ_HEAD<KV>;
#pragma unroll
            for (int s = 0; s < FA_S; ++s) ko[s] = operand<KV>(kr, (d0 + s * 16 + fa_col(n, 0)) >> 3);
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) vh[q4] = kq_v4<KV>(a.kv, a.layer, gp[q4]) + g * (4 * KQ_HEAD<KV>);
        }
        where(i0 + 16 < nk ? i0 + 16 : i0, kp, gp);              // the positions of the next step (after the last: unused)
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul(ko[s], qo[s], sc);   // [key][row]
        f16x4 v4[FA_S][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) {
                if constexpr (KV == KF16) v4[s2][q4] = *(const f16x4*)(vg[q4] + s2 * 16 * 4);
                else v4[s2][q4] = val4<KV>(vh[q4], d0 + s2 * 16 + r);
            }
        // this lane's column is row r: undo its head's scale, then all shares added in wave order
        f32* mine = ex[st & 1][w][n];
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] *= down; mine[i] = sc[i]; }
        barrier();
        f32 s[8], mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 h = ex[st & 1][0][n][i];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][n][i];
            s[i] = h + as_f32(xmask<8>(as_u32(h)));                // f16 part + rest: rows r and r ^ 8
        }
        const bool tail = i0 + 16 > nk;                            // the same in all lanes: only a part's last step
        if (tail)
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk) s[i] = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));                // the other 8 keys
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16 pv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = __ocml_exp_f32(s[i] - mn);               // a dropped key: exp(-3.4e38) = 0
            ps += p;
            const f32 v = p * 16384.0f;
            const f16 hi = (f16)v;
            pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = sum * alpha + ps;
        m = mn;
        // weights as matrix rows (row r, columns = keys)
        Operand po;
#if RDNA4
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = pv[j];               // fa_col(n, j) == fa_row(n, j)
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f16 o = __builtin_bit_cast(f16, (u16)swap16(__builtin_bit_cast(u16, pv[i])));
            po[2 * i] = half ? o : pv[i];                          // key 2i lies in the first half of the wave
            po[2 * i + 1] = half ? pv[i] : o;
        }
#endif
        // earlier sums to the new maximum
        f32 al[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) al[h] = lane_f32(alpha, h);    // lane h holds head h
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
        // values: value matrix row d is element d0 + s * 16 + d, columns = keys; keys past the end (also those past the
        // token in its open group) are 0, never multiplied: they may be anything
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
        for (int s2 = 0; s2 < FA_S; ++s2) {
            const Operand vo = __builtin_bit_cast(Operand, v4[s2]);      // the groups side by side: keys in column order
            acc[s2] = mmul(po, vo, acc[s2]);                       // [row][element]
        }
    }
    // this part: f16 part + rest of each head's row (still times 2^14), and the head's maximum and sum; an empty part
    // (k0 >= all) leaves zeros and a maximum that weighs nothing
    if (w == 0 && n < FA_OWN) { a.dots[(at + n) * 2] = m; a.dots[(at + n) * 2 + 1] = sum; }   // lane n holds head n
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if RDNA4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 o = acc[s2][i] + as_f32(swap16(as_u32(acc[s2][i])));   // half 0 holds rows 0-7, half 1 rows 8-15
            if (half == 0 && i < FA_OWN) a.part[(at + i) * AD + d] = o;
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) if (2 * i < FA_OWN) a.part[(at + 2 * i + half) * AD + d] = acc[s2][i] + acc[s2][i + 4];   // rows 2i + half, 2i + 8 + half
#endif
    }
}
#define FLASH(S, KV)                                                                                                           \
    KERNEL WG(32 * FA_W) void p_flash##S(AttnArgs a) { flash<false, KV>(a); }       /* every position so far */                    \
    KERNEL WG(32 * FA_W) void p_flash_list##S(AttnArgs a) { flash<true, KV>(a); }   /* the positions in a.list */
KVS(FLASH)
// The parts of p_flash: weighed by their maxima, divided by the sum, times the gate. One workgroup per head and token.
KERNEL WG(256) void p_flash_sum(AttnArgs a) {
    const int h = gid(), t = gidy(), d = tid();
    const i64 at = (i64)t * FA_SPLIT * AH + h;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < FA_SPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[(at + s * AH) * 2]);
    f32 sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < FA_SPLIT; ++s) {
        const f32 w = __ocml_exp_f32(a.dots[(at + s * AH) * 2] - mx);
        sum += w * a.dots[(at + s * AH) * 2 + 1];
        o += w * a.part[(at + s * AH) * AD + d];
    }
    const f16* x = (const f16*)a.x + (i64)t * ADIM;
    ((f16*)a.y)[((i64)t * AH + h) * AD + d] = (f16)(o * (1.0f / 16384.0f) / sum * sigmoid((f32)x[h * 512 + 256 + d]));
}
// ---------------------------------------------------------------- the blocks of a prompt's tokens, faster and the same
// p_idx_score, b_hist to b_emit and a_list score every block in FP32 and sort all scores: with a long chat behind them that is
// a quarter of a prompt's time. Here the matrix units score all blocks with queries rounded to f16 (p_find), and only the blocks
// that could be among the best 512 are scored again, with the arithmetic of p_idx_score, and sorted (p_among). The choice is
// the same, to the last tie, because the rounding is bounded: a finished key is N x with |x| = sqrt(128), N its weights, then
// turned in pairs, so |q . k| <= B = sqrt(128) |N' q|, N' being the larger weight of a pair, and queries that are off by 2^-11 of every element
// move q . k by at most 2^-11 B. A score is stored as 16 bits of the sum of its heads' B, in which that is 32 steps. If 512
// blocks have at least s steps, the 512th best exact score is no less than s - 32, and nothing below s - 64 can reach it.
// FIND_NEAR adds what the FP32 sums and the cut to whole steps may be off.
#define FIND_B 128                                                 // blocks per group
#define FIND_NEAR 72
#define FIND_MOST 2048                                             // blocks scored again; with more, p_rest scores all
template <int KV> DEV void find(const AttnArgs& a) {
    const int t0 = gid() * 4, j0 = gidy() * FIND_B, n = tid(), r = n & 15, half = n >> 4, t = t0 + (r >> 2);
    if (t0 >= a.T || j0 >= (a.pos + a.T) / 4) return;
    // row r of the queries: token t0 + r / 4, head r % 4
    const f32* q = a.iq + ((i64)(t < a.T ? t : a.T - 1) * IH + (r & 3)) * ID;
    f32 big = 0, ss = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const int d = s * 16 + fa_col(n, j);
            const f32 w0 = __builtin_fabsf(a.nik[d]), w1 = __builtin_fabsf(a.nik[d < 64 ? d ^ 32 : d]), v = q[d], wv = v * __builtin_fmaxf(w0, w1);
            big = __builtin_fmaxf(big, __builtin_fabsf(v)); ss += wv * wv;
        }
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big)))); ss += as_f32(swap16(as_u32(ss)));
#endif
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;        // as in `flash`: big * 2^e < 2^15
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e);
    const f32 bound = lane_sum<4>(__builtin_sqrtf(ss)) * (11.3137085f * 1.002f), steps = bound > 0 ? 65535.0f / bound : 0.0f;
    Operand qo[8];
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) qo[s][j] = (f16)(q[s * 16 + fa_col(n, j)] * up);
    const f16* base = kv_blk<KV>(a.kv, a.layer, j0) + r * ID + fa_col(n, 0);   // FIND_B keys never cross a KV block
    u16* out = (u16*)(a.score + (i64)t * a.stride) + j0;
#pragma unroll 1
    for (int i0 = 0; i0 < FIND_B; i0 += 16) {
        Operand ko[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) ko[s] = *(const Operand*)(base + i0 * ID + s * 16);
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < 8; ++s) sc = mmul(ko[s], qo[s], sc);   // [key][row]
        u32 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 x = lane_sum<4>(__builtin_fmaxf(sc[i], 0.0f) * down) * steps;
            v[i] = x < 65535.0f ? (u32)x : 65535u;
        }
        // the four lanes of a token hold the same: each stores its part
        const int c = r & 3;
        const u32 x = c == 0 ? v[0] : c == 1 ? v[2] : c == 2 ? v[4] : v[6], y = c == 0 ? v[1] : c == 1 ? v[3] : c == 2 ? v[5] : v[7];
#if RDNA4
        if (t < a.T) *(u32*)(out + i0 + half * 8 + c * 2) = x | y << 16;
#else
        const u32 x1 = swap16(x), y1 = swap16(y);
        if (half == 0 && t < a.T) { u32* o = (u32*)(out + i0 + c * 4); o[0] = x | x1 << 16; o[1] = y | y1 << 16; }
#endif
    }
}
// The exact score of p_idx_score: 16 lanes, the eight elements of each in q; every lane gets it.
DEV f32 again(const f32 (&q)[IH][8], const f16* key) {
    const f16x8 k = *(const f16x8*)(key + (tid() & 15) * 8);
    f32 tot = 0;
#pragma unroll
    for (int h = 0; h < IH; ++h) {
        f32 d = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) d += q[h][i] * (f32)k[i];
        d = lane_sum<16>(d);
        tot += d > 0 ? d : 0;
    }
    return tot;
}
DEV void find_query(const AttnArgs& a, int t, f32 (&q)[IH][8]) {
#pragma unroll
    for (int h = 0; h < IH; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[h][i] = a.iq[((i64)t * IH + h) * ID + (tid() & 15) * 8 + i];
}
// The sum over the lower threads of a group of 256; `sum` becomes that of all.
DEV u32 before_all(u32& sum, u32* w) {
    const int l = tid(), wave = l >> 5;
    u32 pre = before(sum);
    if ((l & 31) == 0) w[wave] = sum;
    barrier();
    u32 all = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const u32 x = w[i]; pre += i < wave ? x : 0; all += x; }
    barrier();
    sum = all;
    return pre;
}
// The bin that holds the rem-th largest value, found by one lane; {bin, how many of it}. Lane l owns bins 2047 - 8 l downwards.
DEV void find_bin(const u32* hb, u32* w, u32* sel, u32 rem) {
    const int l = tid();
    u32 b[8], own = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) { b[i] = hb[2047 - l * 8 - i]; own += b[i]; }
    u32 all = own;
    const u32 pre = before_all(all, w);
    if (pre < rem && pre + own >= rem) {
        u32 r = rem - pre;
        int i = 0;
        while (i < 7 && b[i] < r) r -= b[i++];
        sel[0] = 2047 - l * 8 - i; sel[1] = r;
    }
    barrier();
}
typedef u32 u32x8 __attribute__((ext_vector_type(8)));
template <int KV> DEV void among(const AttnArgs& a) {
    LDS u32 hb[2048];
    LDS u32 w[8];
    LDS u32 sel[2];
    LDS i32 cand[FIND_MOST];
    LDS f32 sc[FIND_MOST];
    const int t = gid(), l = tid(), len = a.pos + t + 1, n = len / 4;
    i32* out = a.list + (i64)t * KEYS;
    i32* blocks = (i32*)a.blocks + (i64)t * TOPB;
    if (n <= TOPB) {
        for (int j = l; j < len; j += 256) out[j] = j;
        for (int j = l; j < n; j += 256) blocks[j] = j;
        return;
    }
    const u16* v = (const u16*)(a.score + (i64)t * a.stride);
    const int run = ((n + 255) / 256 + 15) & ~15, i0 = l * run, i1 = i0 + run < n ? i0 + run : n;   // a thread's blocks: a run, so the order stays
#pragma unroll
    for (int i = l; i < 2048; i += 256) hb[i] = 0;
    barrier();
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const u32x8 x = *(const u32x8*)(v + i);
#pragma unroll
        for (int j = 0; j < 16; ++j) if (i + j < i1) __atomic_fetch_add(&hb[(x[j >> 1] >> (j & 1) * 16 & 0xFFFF) >> 5], 1u, __ATOMIC_RELAXED);
    }
    barrier();
    find_bin(hb, w, sel, TOPB);
    const int from = (int)sel[0] * 32 - FIND_NEAR;
    u32 mine = 0;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const u32x8 x = *(const u32x8*)(v + i);
#pragma unroll
        for (int j = 0; j < 16; ++j) mine += i + j < i1 && (int)(x[j >> 1] >> (j & 1) * 16 & 0xFFFF) >= from;
    }
    u32 m = mine;
    u32 at = before_all(m, w);
    if (l == 0 && a.chunk == -1) ((u32*)a.dots)[t] = m;            // search-test wants to know
    if (m > FIND_MOST) { if (l == 0) blocks[0] = -1; return; }     // for p_rest
    if (mine)
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            const u32x8 x = *(const u32x8*)(v + i);
#pragma unroll
            for (int j = 0; j < 16; ++j) if (i + j < i1 && (int)(x[j >> 1] >> (j & 1) * 16 & 0xFFFF) >= from) cand[at++] = i + j;
        }
    barrier();
    f32 q[IH][8];
    find_query(a, t, q);
#pragma unroll 1
    for (int c = l >> 4; c < (int)m; c += 16) {
        const f32 s = again(q, kv_blk<KV>(a.kv, a.layer, cand[c]));
        if ((l & 15) == 0) sc[c] = s;
    }
    barrier();
    // the 512 best of them, as in d_choose
    u32 th = 0, rem = TOPB;
#pragma unroll 1
    for (int level = 0; level < 3; ++level) {
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047;
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        barrier();
#pragma unroll
        for (int i = l; i < FIND_MOST; i += 256) if (i < (int)m) {
            const u32 k = okey(sc[i]);
            if ((k & mask) == th) __atomic_fetch_add(&hb[(k >> sh) & dm], 1u, __ATOMIC_RELAXED);
        }
        barrier();
        find_bin(hb, w, sel, rem);
        th |= sel[0] << sh; rem = sel[1];
        barrier();
    }
    u32 gm = 0, em = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (l * 8 + i < (int)m) { const u32 k = okey(sc[l * 8 + i]); gm |= (u32)(k > th) << i; em |= (u32)(k == th) << i; }
    u32 gs = __builtin_popcount(gm), es = __builtin_popcount(em);
    u32 gt = before_all(gs, w), eq = before_all(es, w);
    for (u32 x = gm | em; x; x &= x - 1) {
        const int i = __builtin_ctz(x);
        const bool above = gm >> i & 1;
        if (above || eq < rem) {
            const u32 to = gt + (eq < rem ? eq : rem);
            const int j = cand[l * 8 + i];
            blocks[to] = j;
#pragma unroll
            for (int c = 0; c < 4; ++c) out[to * 4 + c] = j * 4 + c;
        }
        if (above) ++gt; else ++eq;
    }
    if (l < len % 4) out[TOPB * 4 + l] = n * 4 + l;
}
// Tokens with too many blocks near the 512th (many equal scores): all blocks scored exactly, then sorted.
template <int KV> DEV void rest(const AttnArgs& a) {
    const int t = gid(), l = tid(), len = a.pos + t + 1, n = len / 4;
    i32* blocks = (i32*)a.blocks + (i64)t * TOPB;
    if (blocks[0] != -1) return;
    f32 q[IH][8];
    find_query(a, t, q);
    f32* v = a.score + (i64)t * a.stride;
#pragma unroll 1
    for (int c = l >> 4; c < n; c += 16) {
        const f32 s = again(q, kv_blk<KV>(a.kv, a.layer, c));
        if ((l & 15) == 0) v[c] = s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    top_row<TOPB>(v, blocks, n);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    i32* out = a.list + (i64)t * KEYS;
#pragma unroll
    for (int j = l; j < TOPB * 4; j += 256) out[j] = blocks[j / 4] * 4 + (j & 3);
    if (l < len % 4) out[TOPB * 4 + l] = n * 4 + l;
}
#define FIND(S, KV)                                                                          \
    KERNEL WG(32) void p_find##S(AttnArgs a) { find<KV>(a); }     /* groups: 4 tokens, 128 blocks */ \
    KERNEL WG(256) void p_among##S(AttnArgs a) { among<KV>(a); }  /* one group per token */  \
    KERNEL WG(256) void p_rest##S(AttnArgs a) { rest<KV>(a); }
FIND(, KF16)
FIND(4, KNV4)
FIND(8, KI8)

// The exact attention of a prompt, in f64, rounded once to f16: only for measuring how far the fast kernels are from it on
// the model's own data (PYROCLAST_PROMPT_ATTN=exact). One workgroup per head and token; slow.
KERNEL WG(256) void p_attn_exact(AttnArgs a) {
    LDS double w[KEYS];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t), g = h / (AH / 2);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * KEYS : nullptr;
    for (int i = l; i < n; i += 256) {
        const f16* k = kv_k(a.kv, a.layer, list ? (u32)list[i] : (u32)i) + g * AD;
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)k[j];
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();                                                     // also: every weight written
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)kv_v(a.kv, a.layer, list ? (u32)list[i] : (u32)i, g * AD + l);
    const double gate = (double)(f32)((const f16*)a.x)[(i64)t * ADIM + h * 512 + 256 + l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s / (1.0 + __ocml_exp_f64(-gate)));
}
// The same for 4-bit keys and values (p_attn_exact itself is left as it was).
template <int KV> DEV void attn_exact(const AttnArgs& a) {
    LDS double w[KEYS];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t), g = h / (AH / 2);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * KEYS : nullptr;
    for (int i = l; i < n; i += 256) {
        const u8* k = kq_k<KV>(a.kv, a.layer, list ? (u32)list[i] : (u32)i) + g * KQ_HEAD<KV>;
        double d = 0;
        for (int u = 0; u < AD / 8; ++u) {
            const f16x8 e = eight<KV>(k, u);
            for (int j = 0; j < 8; ++j) d += (double)q[u * 8 + j] * (double)(f32)e[j];
        }
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) {
        const u32 p = list ? (u32)list[i] : (u32)i;
        o += w[i] * (double)(f32)val4<KV>(kq_v4<KV>(a.kv, a.layer, p) + g * (4 * KQ_HEAD<KV>), l)[p & 3];
    }
    const double gate = (double)(f32)((const f16*)a.x)[(i64)t * ADIM + h * 512 + 256 + l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s / (1.0 + __ocml_exp_f64(-gate)));
}
KERNEL WG(256) void p_attn_exact_n(AttnArgs a) { attn_exact<KNV4>(a); }
KERNEL WG(256) void p_attn_exact_q(AttnArgs a) { attn_exact<KQ4>(a); }
// ================================================================ attention on keys and values in bytes (--kv int8)
// An element is (byte - 128) times the scale of its 64: a product that FP32 holds exactly. The FP32 kernels work it out in one
// step; the matrix units never do: they multiply the whole numbers, which are exactly f16, and the scales follow in FP32.
DEV f32 i8_f32(u32 w, int j, f32 s, f32 o) { return __builtin_fmaf((f32)((w >> (8 * j)) & 255u), s, o); }   // o = -128 s
// Elements 8u .. 8u + 7 of one head of a key; and of one head of a group's values, at its four positions.
DEV void i8_eight(const u8* head, int u, f32* k) {
    const u32x2 w = ((const u32x2*)head)[u];
    const f32 s = (f32)((const f16*)(head + AD))[u >> 3], o = -128.0f * s;
#pragma unroll
    for (int j = 0; j < 4; ++j) { k[j] = i8_f32(w.x, j, s, o); k[4 + j] = i8_f32(w.y, j, s, o); }
}
DEV void i8_vals8(const u8* head, int u, f32x4* v) {
    const u32x4 w0 = ((const u32x4*)head)[u * 2], w1 = ((const u32x4*)head)[u * 2 + 1];
    const f16x4 sh = ((const f16x4*)(head + 4 * AD))[u >> 3];
    f32x4 s, o;
#pragma unroll
    for (int k = 0; k < 4; ++k) { s[k] = (f32)sh[k]; o[k] = -128.0f * s[k]; }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) { v[j][k] = i8_f32(w0[j], k, s[k], o[k]); v[4 + j][k] = i8_f32(w1[j], k, s[k], o[k]); }
}
// a_dot, a_val and p_attn_exact for bytes: the same sums in the same order.
KERNEL WG(32) void a_dot_i(AttnArgs a) {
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
    f32* out = a.dots + (i64)t * AH * KEYS;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        const u8* kp = kq_k<KI8>(a.kv, a.layer, p);
        f32 k0[8], k1[8];
        i8_eight(kp, lane, k0); i8_eight(kp + KQ_HEAD<KI8>, lane, k1);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (h < AH / 2 ? k0[j] : k1[j]);
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * KEYS + i] = mine;
    }
}
KERNEL WG(32) void a_val_i(AttnArgs a) {
    const int t = gidy(), lane = tid(), n = keys_of(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = KEYS / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * KEYS;
    for (int i = i0; i < i1; i += 4) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;  // the first of four consecutive positions
        const u8* vp = kq_v4<KI8>(a.kv, a.layer, p);
        f32x4 va[8], vb[8];                                // elements lane * 8 + j of both heads, four positions each
        i8_vals8(vp, lane, va); i8_vals8(vp + 4 * KQ_HEAD<KI8>, lane, vb);
        const int m = i1 - i < 4 ? i1 - i : 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= m) break;
#pragma unroll
            for (int h = 0; h < AH; ++h) {
                const f32 w = dots[h * KEYS + i + k];
                const f32x4* v = h < AH / 2 ? va : vb;
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[h][0][j] += v[j][k] * w; acc[h][1][j] += v[4 + j][k] * w; }
            }
        }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}
DEV double i8_f64(u32 byte, f16 s) { return (double)((f32)((i32)byte - 128) * (f32)s); }
KERNEL WG(256) void p_attn_exact_i(AttnArgs a) {
    LDS double w[KEYS];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of(a, t), g = h / (AH / 2);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * KEYS : nullptr;
    for (int i = l; i < n; i += 256) {
        const u8* k = kq_k<KI8>(a.kv, a.layer, list ? (u32)list[i] : (u32)i) + g * KQ_HEAD<KI8>;
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * i8_f64(k[j], ((const f16*)(k + AD))[j >> 6]);
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) {
        const u32 p = list ? (u32)list[i] : (u32)i;
        const u8* v = kq_v4<KI8>(a.kv, a.layer, p) + g * (4 * KQ_HEAD<KI8>);
        o += w[i] * i8_f64(v[l * 4 + (p & 3)], ((const f16*)(v + 4 * AD))[(l >> 6) * 4 + (p & 3)]);
    }
    const double gate = (double)(f32)((const f16*)a.x)[(i64)t * ADIM + h * 512 + 256 + l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s / (1.0 + __ocml_exp_f64(-gate)));
}

// ---------------------------------------------------------------- the same on the matrix units
// p_flash's plan (its parts, its softmax on the fly, a kernel that joins the parts), built for bytes. A wave's 64 elements
// are the 64 that share a scale, so a scale is one number per wave and key:
//   operands: the whole numbers behind the bytes. Under the high byte 0x64 a byte b is the f16 1024 + b, and b is q + 128, so
//             one move of bytes and one subtraction give two elements; nothing is rounded before the FP32 sums.
//   scores:   queries x keys, the other way round than p_flash: a lane holds the sums of its own key for eight rows and
//             multiplies them by that key's scale, with no word from other lanes. They change places on their way through
//             LDS, where the waves' shares meet anyway.
//   values:   a key's scale goes into its weight before that is split in two f16. Weights times scales stay below 2^14
//             by a power of two that follows the largest scale met so far; the sums move with it (rarely: scales are alike).
// Queries and weights are two f16 each, as in p_flash: the sums keep 22 of f32's 24 bits. Scores are kept as powers of two:
// a weight is 2^(score x scale - maximum), fused, in two instructions.
typedef u32 u32x8 __attribute__((ext_vector_type(8)));
struct Bytes { u32 w[FA_OP / 4]; };                                // the FA_OP elements of an operand
DEV Operand i8_operand(Bytes b) {
    u32x2 h[FA_OP / 4];
#pragma unroll
    for (int j = 0; j < FA_OP / 4; ++j) h[j] = (u32x2){__builtin_amdgcn_perm(0x64646464u, b.w[j], 0x04010400u), __builtin_amdgcn_perm(0x64646464u, b.w[j], 0x04030402u)};
    return __builtin_bit_cast(Operand, h) - (f16)1152;
}
// 2^x in one instruction. Below 2^-126 it gives 0 where exp2f takes four more instructions to give the tiny number: as a weight
// next to one of 1, or as what is left of sums that began 126 powers of two below the largest score, it changes nothing.
DEV f32 two_to(f32 x) { return __builtin_amdgcn_exp2f(x); }
// Where a lane's eight keys lie in a row of 16 sums in LDS: together, in the order of its components.
#if RDNA4
DEV int fa_slot(int key) { return key; }
#else
DEV int fa_slot(int key) { return (key & 1) * 8 + (key >> 1); }
#endif
template <bool LIST> DEV void flash8(const AttnArgs& a) {
    LDS f32 ex[2][FA_W][16][16];                                   // [step & 1][wave][row][fa_slot(key)]: shares of the scores
    const int g = FA_KEY, sp = FA_PART, t = gidy(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const int all = keys_of(a, t), span = ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = sp * span;
    const int nk = all < k0 + span ? all : k0 + span, d0 = w * (AD / FA_W);   // keys k0 .. nk - 1
    const i64 at = ((i64)t * FA_SPLIT + sp) * AH + FA_FIRST;         // this part's first head in a.part and a.dots
    const i32* list = a.list + (i64)t * KEYS;                     // LIST: the chosen positions, else 0 .. all - 1
    // Queries: this lane's row r is head g * 8 + r % 8, its f16 part (r < 8) or the rest.
    const f32* q = a.q + ((i64)t * AH + FA_FIRST + (r & (FA_OWN - 1))) * AD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));                 // the other half of the columns
#endif
    // one power of two for the whole head, not one per wave: the waves' shares of a score are added before it is undone.
    // (Through the half of ex that the first step leaves alone.)
    ex[1][w][half][r] = big;
    barrier();
#pragma unroll
    for (int v = 0; v < FA_W; ++v) big = __builtin_fmaxf(big, ex[1][v][half][r]);
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;        // big = f * 2^ex2, f in [0.5, 1)
    int e = big > 0 ? 15 - ex2 : 0;                                // big * 2^e < 2^15
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e) * 1.44269504088896341f;   // back, and to powers of two: 2^x is one instruction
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
    f32 m = -3.4e38f, sum = 0;                                     // running maximum (as a power of two) and sum of this lane's head
    f32 top = 0;                                                   // the largest scale of a value so far (the same in the whole wave)
    int ev = 0;                                                    // acc holds weights x scales x 2^ev x values
    // The positions of a step: key row r is key i0 + r; value group q4 starts at key i0 + fa_col(n, 4 q4). Past the end:
    // one of ours (the last key, the step's first group), whose score becomes -infinity and whose scale is taken as 0.
    auto where = [&](int i0, u32& kp, u32 (&gp)[FA_OP / 4]) {
        const u32 ki = (u32)(i0 + r) < (u32)(nk - 1) ? (u32)(i0 + r) : (u32)(nk - 1);   // past the end: the last key
        kp = LIST ? *(const u32*)((const u8*)list + ki * 4u) : ki;
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) { const int gi = i0 + fa_col(n, q4 * 4) < nk ? i0 + fa_col(n, q4 * 4) : i0; gp[q4] = LIST ? (u32)list[gi] : (u32)gi; }
    };
    u32 kp, gp[FA_OP / 4];
    if (k0 < nk) where(k0, kp, gp);
    // A key's bytes for this wave: the layer's place in the last block of positions, less whole blocks, plus what fits in 32 bits.
    const u8* last = kq_block<KI8>(a.kv, a.layer, 0);
    const u32 kat = (u32)(g * KQ_HEAD<KI8> + d0 + fa_col(n, 0)), sat = (u32)(g * KQ_HEAD<KI8> + AD + 2 * w);
#if !RDNA4
    // Which bytes of two registers make a pair of f16: a lane's own weights (f16 part, rest) and its twin's in the other half as
    // the two keys of its row; of a group's four scales, the two of this half's keys.
    const u32 pick = r < 8 ? (half ? 0x01000504u : 0x05040100u) : (half ? 0x03020706u : 0x07060302u);
    const u32 pick2 = half ? 0x07060302u : 0x05040100u;
#endif
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        // this step's key of this lane: its bytes in this wave's 64 elements, and their scale
        const u8* kblock = last - (u64)(kp / KV_POS) * ((u64)ATTNS * KQ_LAYER<KI8>);
        const u32 kin = (kp % KV_POS) * (u32)(AK * KQ_HEAD<KI8>);
        const u8* kr = kblock + (kin + kat);
        Bytes kb[FA_S];
#pragma unroll
        for (int s = 0; s < FA_S; ++s) kb[s] = *(const Bytes*)(kr + s * 16);
        const f32 ks = (f32)*(const f16*)(kblock + (kin + sat));
        const u8* vh[FA_OP / 4];                                   // this head of each group of values
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) vh[q4] = kq_v4<KI8>(a.kv, a.layer, gp[q4]) + g * (4 * KQ_HEAD<KI8>);
        where(i0 + 16 < nk ? i0 + 16 : i0, kp, gp);              // the positions of the next step (after the last: unused)
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul(qo[s], i8_operand(kb[s]), sc);   // [row fa_row(n, i)][this lane's key]
        // the values, asked for now: their wait overlaps the softmax. Element d0 + s2 * 16 + r at the four positions of a group
        Bytes vb[FA_S];
        f16x4 vd[FA_OP / 4];                                       // the groups' scales for this wave's elements
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) vb[s2].w[q4] = ((const u32*)vh[q4])[d0 + s2 * 16 + r];
            vd[q4] = ((const f16x4*)(vh[q4] + 4 * AD))[w];
        }
        // every share times its key's scale, to where the lane of its row looks for it; a key past the end: -infinity (its
        // share is a number, the first key's). Then all shares added in wave order
        const bool ours = i0 + r < nk;
        const f32 kso = ours ? ks : 0.0f, off = ours ? 0.0f : -__builtin_inff();
#pragma unroll
        for (int i = 0; i < 8; ++i) ex[st & 1][w][fa_row(n, i)][fa_slot(r)] = __builtin_fmaf(sc[i], kso, off);
        barrier();
        f32 s[8], mx = -__builtin_inff();
#pragma unroll
        for (int i = 0; i < 8; ++i) {                              // key fa_row(n, i)
            f32 h = ex[st & 1][0][r][half * 8 + i];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][r][half * 8 + i];
            s[i] = h + as_f32(xmask<8>(as_u32(h)));                // f16 part + rest (rows r and r ^ 8), still times the head's scale
        }
        const bool tail = i0 + 16 > nk;                            // the same in all lanes: only a part's last step
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx)))) * down;         // the other 8 keys; the head's scale undone
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = two_to(m - mn);
        // the scales of the values of this lane's eight keys; keys past the end (also those past the token in its open group)
        // count as 0, whatever lies there
        f32 vs[8], vm = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if RDNA4
            vs[i] = (f32)vd[i >> 2][i & 3];
#else
            if (i & 1) continue;                                   // keys 2i + half and 2i + 2 + half: one group
            const u32x2 d = __builtin_bit_cast(u32x2, vd[i >> 1]);
            const f16x2 two = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(d.y, d.x, pick2));
            vs[i] = (f32)two.x; vs[i + 1] = (f32)two.y;
#endif
        }
        if (tail) {
            __asm__ volatile("");                                  // a branch, taken once per part: not eight choices in every step
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk) vs[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) vm = __builtin_fmaxf(vm, vs[i]);
        vm = __builtin_fmaxf(vm, as_f32(swap16(as_u32(vm))));                // all 16 keys: the same in every lane
        int e2 = ev;
        if (vm > top) { top = vm; e2 = 140 - (int)(as_u32(vm) >> 23); }      // top * 2^e2 in [2^13, 2^14)
        const f32 pw = two_pow(e2);
        f32 ps = 0;
#if RDNA4
        f16 pv[8];
#else
        u32x8 pairs;
#endif
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = two_to(__builtin_fmaf(s[i], down, -mn));   // a key past the end: 2^-infinity = 0
            ps += p;
            const f32 v = p * (vs[i] * pw);
            const f16 hi = (f16)v, lo = (f16)(v - (f32)hi);
#if RDNA4
            pv[i] = r < 8 ? hi : lo;
#else
            const u32 mine = __builtin_bit_cast(u32, (f16x2){hi, lo});
            pairs[i] = __builtin_amdgcn_perm(swap16(mine), mine, pick);   // keys 2i and 2i + 1: this half's and the other's
#endif
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = sum * alpha + ps;
        m = mn;
        // weights as matrix rows (row r, columns = keys)
#if RDNA4
        Operand po;
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = pv[j];               // fa_col(n, j) == fa_row(n, j)
#else
        const Operand po = __builtin_bit_cast(Operand, pairs);     // key 2i lies in the first half of the wave
#endif
        // earlier sums to the new maximum and the new power of two
        if (e2 != ev || __builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0) {
            f32 al[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) al[h] = lane_f32(alpha, h);    // lane h holds head h
            const f32 mv = two_pow(e2 - ev);
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if RDNA4
                    acc[s2][i] *= al[i] * mv;
#else
                    acc[s2][i] *= (half ? al[(2 * i + 1) & 7] : al[(2 * i) & 7]) * mv;
#endif
                }
        }
        ev = e2;
        // values: matrix row d is element d0 + s * 16 + d, columns = keys, the groups side by side
#pragma unroll
        for (int s2 = 0; s2 < FA_S; ++s2) acc[s2] = mmul(po, i8_operand(vb[s2]), acc[s2]);   // [row][element]
    }
    // this part: f16 part + rest of each head's row, times 2^14 as in p_flash, and the head's maximum and sum; an
    // empty part (k0 >= all) leaves zeros and a maximum that weighs nothing
    if (w == 0 && n < FA_OWN) { a.dots[(at + n) * 2] = m; a.dots[(at + n) * 2 + 1] = sum; }   // lane n holds head n
    const f32 back = two_pow(14 - ev);
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if RDNA4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 o = (acc[s2][i] + as_f32(swap16(as_u32(acc[s2][i])))) * back;   // half 0 holds rows 0-7, half 1 rows 8-15
            if (half == 0 && i < FA_OWN) a.part[(at + i) * AD + d] = o;
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) if (2 * i < FA_OWN) a.part[(at + 2 * i + half) * AD + d] = (acc[s2][i] + acc[s2][i + 4]) * back;   // rows 2i + half, 2i + 8 + half
#endif
    }
}
KERNEL WG(32 * FA_W) void p_int8(AttnArgs a) { flash8<false>(a); }       // every position so far
KERNEL WG(32 * FA_W) void p_int8_list(AttnArgs a) { flash8<true>(a); }   // the positions in a.list
// The parts of p_int8, as p_flash_sum joins those of p_flash: their maxima are powers of two here.
KERNEL WG(256) void p_int8_sum(AttnArgs a) {
    const int h = gid(), t = gidy(), d = tid();
    const i64 at = (i64)t * FA_SPLIT * AH + h;
    f32 mx = -3.4e38f;
#pragma unroll
    for (int s = 0; s < FA_SPLIT; ++s) mx = __builtin_fmaxf(mx, a.dots[(at + s * AH) * 2]);
    f32 sum = 0, o = 0;
#pragma unroll
    for (int s = 0; s < FA_SPLIT; ++s) {
        const f32 w = two_to(a.dots[(at + s * AH) * 2] - mx);
        sum += w * a.dots[(at + s * AH) * 2 + 1];
        o += w * a.part[(at + s * AH) * AD + d];
    }
    const f16* x = (const f16*)a.x + (i64)t * ADIM;
    ((f16*)a.y)[((i64)t * AH + h) * AD + d] = (f16)(o * (1.0f / 16384.0f) / sum * sigmoid((f32)x[h * 512 + 256 + d]));
}
// ================================================================ separate streamed attention kernels
// Streamed argument layout and kernels for the window ring and host spill. Existing kernels and AttnArgs above stay untouched.
#define KV_IDX_LAYER (KV_POS * ID / 4u * 2u)
#define KV_IDX_BLOCK ((u64)ATTNS * KV_IDX_LAYER)
struct AttnArgsS {
    const void* x;
    u8* kv; f32* q; f32* iq; const f32* nq; const f32* nk; const f32* niq; const f32* nik; const f32* rot; void* y;
    f32* score; const i32* blocks; i32* list; f32* dots; f32* part;
    i32 layer, pos, T, chunk, stride; f32 eps;
    i32 placed, shift; const u32x2* place;
    u8* win_base; u8* spill; u32 win_mask; u32 first; u8* stage;
};
template <int KV> constexpr u64 SKV_LAYER = KV == KF16
    ? (u64)KV_POS * 2u * (2u * AK * AD + ID)
    : (u64)KV_POS * (2u * AK * KQ_HEAD<KV> + 2u * ID);
template <int KV> constexpr u64 SKV_BLOCK = (u64)ATTNS * SKV_LAYER<KV>;
// Bytes of keys and values of a layer in a block, without the raw indexer keys that staging does not carry.
template <int KV> constexpr u64 SKV_STAGE = KV == KF16 ? (u64)KV_POS * (2u * AK * AD) * 2u : (u64)KV_POS * 2u * AK * KQ_HEAD<KV>;
template <int KV> DEV u8* skv_layer(const AttnArgsS& a, int layer, u32 blk) {
    if (blk >= a.first) return a.win_base + (u64)(blk & a.win_mask) * SKV_BLOCK<KV> + (u64)layer * SKV_LAYER<KV>;
    if (a.stage) return a.stage + (u64)blk * SKV_STAGE<KV>;
    return a.spill + (u64)blk * SKV_BLOCK<KV> + (u64)layer * SKV_LAYER<KV>;
}
template <int KV> DEV f16* skv_k(const AttnArgsS& a, int layer, u32 pos) {
    return (f16*)(skv_layer<KV>(a, layer, pos / KV_POS) + (pos % KV_POS) * (AK * AD) * 2u);
}
template <int KV> DEV f16* skv_v4(const AttnArgsS& a, int layer, u32 pos) {
    return (f16*)(skv_layer<KV>(a, layer, pos / KV_POS) + KV_POS * AK * AD * 2u) + (pos % KV_POS / 4) * (4 * AK * AD);
}
template <int KV> DEV f16& skv_v(const AttnArgsS& a, int layer, u32 pos, int c) { return skv_v4<KV>(a, layer, pos)[c * 4 + (pos & 3)]; }
template <int KV> DEV u8* skv_kq_k(const AttnArgsS& a, int layer, u32 pos) {
    return skv_layer<KV>(a, layer, pos / KV_POS) + (pos % KV_POS) * (AK * KQ_HEAD<KV>);
}
template <int KV> DEV u8* skv_kq_v4(const AttnArgsS& a, int layer, u32 pos) {
    return skv_layer<KV>(a, layer, pos / KV_POS) + KV_POS * AK * KQ_HEAD<KV> + (pos % KV_POS / 4) * (4 * AK * KQ_HEAD<KV>);
}
template <int KV> DEV f16* skv_raw(const AttnArgsS& a, int layer, u32 pos) {
    if constexpr (KV == KF16) return (f16*)(skv_layer<KV>(a, layer, pos / KV_POS) + KV_POS * 2u * AK * AD * 2u) + (pos % KV_POS) * ID;
    else return (f16*)(skv_layer<KV>(a, layer, pos / KV_POS) + KV_POS * 2u * AK * KQ_HEAD<KV>) + (pos % KV_POS) * ID;
}
DEV u8* skv_iblock(const AttnArgsS& a, int layer, u32 blk) {
    return a.win_base - (u64)(blk / (KV_POS / 4) + 1) * KV_IDX_BLOCK + (u64)layer * KV_IDX_LAYER;
}
DEV f16* skv_blk(const AttnArgsS& a, int layer, u32 blk) { return (f16*)skv_iblock(a, layer, blk) + (blk % (KV_POS / 4)) * ID; }
DEV u32x2 place_of_s(const AttnArgsS& a, int p) {
    if (p < a.placed) return a.place[p];
    return (u32x2){(u32)(p - a.shift), 0};
}
DEV int keys_of_s(const AttnArgsS& a, int t) { const int n = a.pos + t + 1; return n / 4 <= TOPB ? n : TOPB * 4 + n % 4; }

template <class F, int KV> DEV void attn_prep_s(const AttnArgsS& a) {
    LDS f32 sums[8];
    LDS f32 first[64];
    const int g = gid(), t = gidy(), l = tid();
    const u32 pos = a.pos + t;
    const u32x2 at = place_of_s(a, pos);
    const F* x = (const F*)a.x + (i64)t * ADIM;
    if (g < AH) {
        const f32 v = ready<AD>((f32)x[g * 512 + l], a.nq, a.rot, at, a.eps, sums, first);
        a.q[((i64)t * AH + g) * AD + l] = v * (1.0f / 16.0f);
    } else if (g < AH + 2) {
        const int h = g - AH;
        const f32 v = ready<AD>((f32)x[PK + h * AD + l], a.nk, a.rot, at, a.eps, sums, first);
        if constexpr (KV == KF16) {
            skv_k<KV>(a, a.layer, pos)[h * AD + l] = (f16)v;
            skv_v<KV>(a, a.layer, pos, h * AD + l) = (f16)x[PV + h * AD + l];
        } else if constexpr (KV == KI8) {
            LDS u32 tops[2][8];
            const f32 xk = (f32)(f16)v, xv = (f32)(f16)x[PV + h * AD + l];
            const u32 tk = lane_max<32>(as_u32(__builtin_fabsf(xk))), tv = lane_max<32>(as_u32(__builtin_fabsf(xv)));
            const int w = l >> 5;
            if ((l & 31) == 0) { tops[0][w] = tk; tops[1][w] = tv; }
            barrier();
            const Code4 ck = code8(xk, tops[0][w], tops[0][w ^ 1]), cv = code8(xv, tops[1][w], tops[1][w ^ 1]);
            u8* k = skv_kq_k<KV>(a, a.layer, pos) + h * KQ_HEAD<KV>;
            u8* v4 = skv_kq_v4<KV>(a, a.layer, pos) + h * (4 * KQ_HEAD<KV>);
            const int p4 = pos & 3;
            k[l] = (u8)ck.byte; v4[l * 4 + p4] = (u8)cv.byte;
            if ((l & 63) == 0) { ((u16*)(k + AD))[l >> 6] = (u16)ck.scale; ((u16*)(v4 + 4 * AD))[(l >> 6) * 4 + p4] = (u16)cv.scale; }
        } else {
            const Code4 ck = code4<KV>((f32)(f16)v), cv = code4<KV>((f32)(f16)x[PV + h * AD + l]);
            u8* k = skv_kq_k<KV>(a, a.layer, pos) + h * KQ_HEAD<KV>;
            u8* v4 = skv_kq_v4<KV>(a, a.layer, pos) + h * (4 * KQ_HEAD<KV>);
            const int j = (l >> 3) * 4 + (l & 3), p4 = pos & 3;
            if ((l & 4) == 0) { k[j] = (u8)ck.byte; v4[j * 4 + p4] = (u8)cv.byte; }
            if constexpr (KV == KNV4) {
                if ((l & 15) == 0) { k[AD / 2 + (l >> 4)] = (u8)ck.scale; v4[2 * AD + (l >> 4) * 4 + p4] = (u8)cv.scale; }
            } else if ((l & 31) == 0) { ((u16*)(k + AD / 2))[l >> 5] = (u16)ck.scale; ((u16*)(v4 + 2 * AD))[(l >> 5) * 4 + p4] = (u16)cv.scale; }
        }
    } else if (g < AH + 6) {
        const int h = g - (AH + 2);
        const f32 v = ready<ID>(l < ID ? (f32)x[PIQ + h * ID + l] : 0.0f, a.niq, a.rot, at, a.eps, sums, first);
        if (l < ID) a.iq[((i64)t * IH + h) * ID + l] = v * 0.08838834764831845f;
    } else {
        if (l < ID) skv_raw<KV>(a, a.layer, pos)[l] = (f16)x[PIK + l];
        if ((pos & 3) != 3) return;
        f32 v = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) if (l < ID) { const int back = 3 - j; v += back <= t ? (f32)(f16)x[PIK + l - (i64)back * ADIM] : (f32)skv_raw<KV>(a, a.layer, pos - back)[l]; }
        v = ready<ID>(v * 0.25f, a.nik, a.rot, place_of_s(a, pos - 3), a.eps, sums, first);
        if (l < ID) skv_blk(a, a.layer, pos >> 2)[l] = (f16)v;
    }
}
#define KPREP_S(S, KV)                                                               \
    KERNEL WG(256) void d_attn_prep_s##S(AttnArgsS a) { attn_prep_s<f32, KV>(a); }    \
    KERNEL WG(256) void p_attn_prep_s##S(AttnArgsS a) { attn_prep_s<f16, KV>(a); }
KPREP_S(, KF16)
KPREP_S(n, KNV4)
KPREP_S(q, KQ4)
KPREP_S(i, KI8)

template <int T, int B> DEV void idx_scores_s(const AttnArgsS& a, int tf) {
    const int lane = tid(), sub = lane & 15, j0 = gid() * B;
    if (j0 >= (a.pos + tf + T) / 4) return;
    f32 q[T][IH][8];
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int h = 0; h < IH; ++h)
#pragma unroll
            for (int i = 0; i < 8; ++i) q[t][h][i] = a.iq[((tf + t) * IH + h) * ID + sub * 8 + i];
    const f16* base = skv_blk(a, a.layer, j0);
#pragma unroll 4
    for (int r = 0; r < B / 2; ++r) {
        const int j = r * 2 + (lane >> 4);
        const f16x8 k = *(const f16x8*)(base + j * ID + sub * 8);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            f32 tot = 0;
#pragma unroll
            for (int h = 0; h < IH; ++h) {
                f32 d = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) d += q[t][h][i] * (f32)k[i];
                d = lane_sum<16>(d);
                tot += d > 0 ? d : 0;
            }
            if (sub == 0 && j0 + j < (a.pos + tf + t + 1) / 4) a.score[(i64)(tf + t) * a.stride + j0 + j] = tot;
        }
    }
}
#define IDX_S(T) KERNEL WG(32) void d_idx_score_s_t##T(AttnArgsS a) { idx_scores_s<T, 16>(a, 0); }
PER_T(IDX_S)
KERNEL WG(32) void p_idx_score_s(AttnArgsS a) { idx_scores_s<1, 128>(a, gidy()); }

// The streamed twins of p_find, p_among and p_rest: the finished indexer keys live in the VRAM stack.
DEV void find_query_s(const AttnArgsS& a, int t, f32 (&q)[IH][8]) {
#pragma unroll
    for (int h = 0; h < IH; ++h)
#pragma unroll
        for (int i = 0; i < 8; ++i) q[h][i] = a.iq[((i64)t * IH + h) * ID + (tid() & 15) * 8 + i];
}
DEV void find_s(const AttnArgsS& a) {
    const int t0 = gid() * 4, j0 = gidy() * FIND_B, n = tid(), r = n & 15, half = n >> 4, t = t0 + (r >> 2);
    if (t0 >= a.T || j0 >= (a.pos + a.T) / 4) return;
    const f32* q = a.iq + ((i64)(t < a.T ? t : a.T - 1) * IH + (r & 3)) * ID;
    f32 big = 0, ss = 0;
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const int d = s * 16 + fa_col(n, j);
            const f32 w0 = __builtin_fabsf(a.nik[d]), w1 = __builtin_fabsf(a.nik[d < 64 ? d ^ 32 : d]), v = q[d], wv = v * __builtin_fmaxf(w0, w1);
            big = __builtin_fmaxf(big, __builtin_fabsf(v)); ss += wv * wv;
        }
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big)))); ss += as_f32(swap16(as_u32(ss)));
#endif
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e);
    const f32 bound = lane_sum<4>(__builtin_sqrtf(ss)) * (11.3137085f * 1.002f), steps = bound > 0 ? 65535.0f / bound : 0.0f;
    Operand qo[8];
#pragma unroll
    for (int s = 0; s < 8; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) qo[s][j] = (f16)(q[s * 16 + fa_col(n, j)] * up);
    const f16* base = skv_blk(a, a.layer, j0) + r * ID + fa_col(n, 0);
    u16* out = (u16*)(a.score + (i64)t * a.stride) + j0;
#pragma unroll 1
    for (int i0 = 0; i0 < FIND_B; i0 += 16) {
        Operand ko[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) ko[s] = *(const Operand*)(base + i0 * ID + s * 16);
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < 8; ++s) sc = mmul(ko[s], qo[s], sc);
        u32 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 x = lane_sum<4>(__builtin_fmaxf(sc[i], 0.0f) * down) * steps;
            v[i] = x < 65535.0f ? (u32)x : 65535u;
        }
        const int c = r & 3;
        const u32 x = c == 0 ? v[0] : c == 1 ? v[2] : c == 2 ? v[4] : v[6], y = c == 0 ? v[1] : c == 1 ? v[3] : c == 2 ? v[5] : v[7];
#if RDNA4
        if (t < a.T) *(u32*)(out + i0 + half * 8 + c * 2) = x | y << 16;
#else
        const u32 x1 = swap16(x), y1 = swap16(y);
        if (half == 0 && t < a.T) { u32* o = (u32*)(out + i0 + c * 4); o[0] = x | x1 << 16; o[1] = y | y1 << 16; }
#endif
    }
}
DEV void among_s(const AttnArgsS& a) {
    LDS u32 hb[2048];
    LDS u32 w[8];
    LDS u32 sel[2];
    LDS i32 cand[FIND_MOST];
    LDS f32 sc[FIND_MOST];
    const int t = gid(), l = tid(), len = a.pos + t + 1, n = len / 4;
    i32* out = a.list + (i64)t * KEYS;
    i32* blocks = (i32*)a.blocks + (i64)t * TOPB;
    if (n <= TOPB) {
        for (int j = l; j < len; j += 256) out[j] = j;
        for (int j = l; j < n; j += 256) blocks[j] = j;
        return;
    }
    const u16* v = (const u16*)(a.score + (i64)t * a.stride);
    const int run = ((n + 255) / 256 + 15) & ~15, i0 = l * run, i1 = i0 + run < n ? i0 + run : n;
#pragma unroll
    for (int i = l; i < 2048; i += 256) hb[i] = 0;
    barrier();
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const u32x8 x = *(const u32x8*)(v + i);
#pragma unroll
        for (int j = 0; j < 16; ++j) if (i + j < i1) __atomic_fetch_add(&hb[(x[j >> 1] >> (j & 1) * 16 & 0xFFFF) >> 5], 1u, __ATOMIC_RELAXED);
    }
    barrier();
    find_bin(hb, w, sel, TOPB);
    const int from = (int)sel[0] * 32 - FIND_NEAR;
    u32 mine = 0;
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        const u32x8 x = *(const u32x8*)(v + i);
#pragma unroll
        for (int j = 0; j < 16; ++j) mine += i + j < i1 && (int)(x[j >> 1] >> (j & 1) * 16 & 0xFFFF) >= from;
    }
    u32 m = mine;
    u32 at = before_all(m, w);
    if (l == 0 && a.chunk == -1) ((u32*)a.dots)[t] = m;
    if (m > FIND_MOST) { if (l == 0) blocks[0] = -1; return; }
    if (mine)
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            const u32x8 x = *(const u32x8*)(v + i);
#pragma unroll
            for (int j = 0; j < 16; ++j) if (i + j < i1 && (int)(x[j >> 1] >> (j & 1) * 16 & 0xFFFF) >= from) cand[at++] = i + j;
        }
    barrier();
    f32 q[IH][8];
    find_query_s(a, t, q);
#pragma unroll 1
    for (int c = l >> 4; c < (int)m; c += 16) {
        const f32 s = again(q, skv_blk(a, a.layer, cand[c]));
        if ((l & 15) == 0) sc[c] = s;
    }
    barrier();
    u32 th = 0, rem = TOPB;
#pragma unroll 1
    for (int level = 0; level < 3; ++level) {
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047;
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        barrier();
#pragma unroll
        for (int i = l; i < FIND_MOST; i += 256) if (i < (int)m) {
            const u32 k = okey(sc[i]);
            if ((k & mask) == th) __atomic_fetch_add(&hb[(k >> sh) & dm], 1u, __ATOMIC_RELAXED);
        }
        barrier();
        find_bin(hb, w, sel, rem);
        th |= sel[0] << sh; rem = sel[1];
        barrier();
    }
    u32 gm = 0, em = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) if (l * 8 + i < (int)m) { const u32 k = okey(sc[l * 8 + i]); gm |= (u32)(k > th) << i; em |= (u32)(k == th) << i; }
    u32 gs = __builtin_popcount(gm), es = __builtin_popcount(em);
    u32 gt = before_all(gs, w), eq = before_all(es, w);
    for (u32 x = gm | em; x; x &= x - 1) {
        const int i = __builtin_ctz(x);
        const bool above = gm >> i & 1;
        if (above || eq < rem) {
            const u32 to = gt + (eq < rem ? eq : rem);
            const int j = cand[l * 8 + i];
            blocks[to] = j;
#pragma unroll
            for (int c = 0; c < 4; ++c) out[to * 4 + c] = j * 4 + c;
        }
        if (above) ++gt; else ++eq;
    }
    if (l < len % 4) out[TOPB * 4 + l] = n * 4 + l;
}
DEV void rest_s(const AttnArgsS& a) {
    const int t = gid(), l = tid(), len = a.pos + t + 1, n = len / 4;
    i32* blocks = (i32*)a.blocks + (i64)t * TOPB;
    if (blocks[0] != -1) return;
    f32 q[IH][8];
    find_query_s(a, t, q);
    f32* v = a.score + (i64)t * a.stride;
#pragma unroll 1
    for (int c = l >> 4; c < n; c += 16) {
        const f32 s = again(q, skv_blk(a, a.layer, c));
        if ((l & 15) == 0) v[c] = s;
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    top_row<TOPB>(v, blocks, n);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
    i32* out = a.list + (i64)t * KEYS;
#pragma unroll
    for (int j = l; j < TOPB * 4; j += 256) out[j] = blocks[j / 4] * 4 + (j & 3);
    if (l < len % 4) out[TOPB * 4 + l] = n * 4 + l;
}
KERNEL WG(32) void p_find_s(AttnArgsS a) { find_s(a); }
KERNEL WG(256) void p_among_s(AttnArgsS a) { among_s(a); }
KERNEL WG(256) void p_rest_s(AttnArgsS a) { rest_s(a); }

template <int KV> DEV void dot_s(const AttnArgsS& a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), i0 = gid() * a.chunk;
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
    f32* out = a.dots + (i64)t * AH * KEYS;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        f16x8 k0, k1;
        if constexpr (KV == KF16) {
            const f16* kp = skv_k<KV>(a, a.layer, p) + lane * 8;
            k0 = *(const f16x8*)kp; k1 = *(const f16x8*)(kp + AD);
        } else {
            const u8* kp = skv_kq_k<KV>(a, a.layer, p);
            k0 = eight<KV>(kp, lane); k1 = eight<KV>(kp + KQ_HEAD<KV>, lane);
        }
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (f32)(h < AH / 2 ? k0[j] : k1[j]);
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * KEYS + i] = mine;
    }
}
#define DOT_S(S, KV) KERNEL WG(32) void a_dot_s##S(AttnArgsS a) { dot_s<KV>(a); }
DOT_S(, KF16)
DOT_S(n, KNV4)
DOT_S(q, KQ4)
KERNEL WG(32) void a_dot_si(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), i0 = gid() * a.chunk;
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
    f32* out = a.dots + (i64)t * AH * KEYS;
#pragma unroll 2
    for (int i = i0; i < i1; ++i) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        const u8* kp = skv_kq_k<KI8>(a, a.layer, p);
        f32 k0[8], k1[8];
        i8_eight(kp, lane, k0); i8_eight(kp + KQ_HEAD<KI8>, lane, k1);
        f32 mine = 0;
#pragma unroll
        for (int h = 0; h < AH; ++h) {
            f32 d = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += q[h][j] * (h < AH / 2 ? k0[j] : k1[j]);
            d = lane_sum<32>(d);
            if (lane == h) mine = d;
        }
        if (lane < AH) out[lane * KEYS + i] = mine;
    }
}

KERNEL WG(32) void a_val_s(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = KEYS / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * KEYS;
    for (int i = i0; i < i1; i += 4) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        const f16* vp = skv_v4<KF16>(a, a.layer, p) + lane * 8 * 4;
        f16x4 va[8], vb[8];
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
template <int KV> DEV void val4k_s(const AttnArgsS& a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = KEYS / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * KEYS;
    for (int i = i0; i < i1; i += 4) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        const u8* vp = skv_kq_v4<KV>(a, a.layer, p);
        f16x4 va[8], vb[8];
        vals8<KV>(vp, lane, va); vals8<KV>(vp + 4 * KQ_HEAD<KV>, lane, vb);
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
KERNEL WG(32) void a_val_sn(AttnArgsS a) { val4k_s<KNV4>(a); }
KERNEL WG(32) void a_val_sq(AttnArgsS a) { val4k_s<KQ4>(a); }
KERNEL WG(32) void a_val_si(AttnArgsS a) {
    const int t = gidy(), lane = tid(), n = keys_of_s(a, t), g = gid(), i0 = g * a.chunk;
    if (i0 >= n) return;
    const int chunks = KEYS / a.chunk;
    f32x4 acc[AH][2];
#pragma unroll
    for (int h = 0; h < AH; ++h) acc[h][0] = acc[h][1] = (f32x4){0, 0, 0, 0};
    const int i1 = i0 + a.chunk < n ? i0 + a.chunk : n;
    const f32* dots = a.dots + (i64)t * AH * KEYS;
    for (int i = i0; i < i1; i += 4) {
        const u32 p = a.list ? a.list[(i64)t * KEYS + i] : i;
        const u8* vp = skv_kq_v4<KI8>(a, a.layer, p);
        f32x4 va[8], vb[8];
        i8_vals8(vp, lane, va); i8_vals8(vp + 4 * KQ_HEAD<KI8>, lane, vb);
        const int m = i1 - i < 4 ? i1 - i : 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k >= m) break;
#pragma unroll
            for (int h = 0; h < AH; ++h) {
                const f32 w = dots[h * KEYS + i + k];
                const f32x4* v = h < AH / 2 ? va : vb;
#pragma unroll
                for (int j = 0; j < 4; ++j) { acc[h][0][j] += v[j][k] * w; acc[h][1][j] += v[4 + j][k] * w; }
            }
        }
    }
    f32* out = a.part + ((i64)t * chunks + g) * AH * AD;
#pragma unroll
    for (int h = 0; h < AH; ++h) { f32x4* o = (f32x4*)(out + h * AD + lane * 8); o[0] = acc[h][0]; o[1] = acc[h][1]; }
}

template <bool LIST, int KV> DEV void flash_s(const AttnArgsS& a) {
    LDS f32 ex[2][FA_W][32][8];
    const int g = FA_KEY, sp = FA_PART, t = gidy(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const int all = keys_of_s(a, t), span = ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = sp * span;
    const int nk = all < k0 + span ? all : k0 + span, d0 = w * (AD / FA_W);
    const i64 at = ((i64)t * FA_SPLIT + sp) * AH + FA_FIRST;
    const i32* list = a.list + (i64)t * KEYS;
    const f32* q = a.q + ((i64)t * AH + FA_FIRST + (r & (FA_OWN - 1))) * AD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));
#endif
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e);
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
    auto where = [&](int i0, u32& kp, u32 (&gp)[FA_OP / 4]) {
        const int ki = i0 + r < nk ? i0 + r : i0;
        kp = LIST ? (u32)list[ki] : (u32)ki;
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) { const int gi = i0 + fa_col(n, q4 * 4) < nk ? i0 + fa_col(n, q4 * 4) : i0; gp[q4] = LIST ? (u32)list[gi] : (u32)gi; }
    };
    u32 kp, gp[FA_OP / 4];
    if (k0 < nk) where(k0, kp, gp);
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        Operand ko[FA_S];
        [[maybe_unused]] const f16* vg[FA_OP / 4];
        [[maybe_unused]] const u8* vh[FA_OP / 4];
        if constexpr (KV == KF16) {
            const f16* kr = skv_k<KV>(a, a.layer, kp) + g * AD + d0 + fa_col(n, 0);
#pragma unroll
            for (int s = 0; s < FA_S; ++s) ko[s] = *(const Operand*)(kr + s * 16);
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) vg[q4] = skv_v4<KV>(a, a.layer, gp[q4]) + (g * AD + d0 + r) * 4;
        } else {
            const u8* kr = skv_kq_k<KV>(a, a.layer, kp) + g * KQ_HEAD<KV>;
#pragma unroll
            for (int s = 0; s < FA_S; ++s) ko[s] = operand<KV>(kr, (d0 + s * 16 + fa_col(n, 0)) >> 3);
#pragma unroll
            for (int q4 = 0; q4 < FA_OP / 4; ++q4) vh[q4] = skv_kq_v4<KV>(a, a.layer, gp[q4]) + g * (4 * KQ_HEAD<KV>);
        }
        where(i0 + 16 < nk ? i0 + 16 : i0, kp, gp);
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul(ko[s], qo[s], sc);
        f16x4 v4[FA_S][FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4)
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) {
                if constexpr (KV == KF16) v4[s2][q4] = *(const f16x4*)(vg[q4] + s2 * 16 * 4);
                else v4[s2][q4] = val4<KV>(vh[q4], d0 + s2 * 16 + r);
            }
        f32* mine = ex[st & 1][w][n];
#pragma unroll
        for (int i = 0; i < 8; ++i) { sc[i] *= down; mine[i] = sc[i]; }
        barrier();
        f32 s[8], mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 h = ex[st & 1][0][n][i];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][n][i];
            s[i] = h + as_f32(xmask<8>(as_u32(h)));
        }
        const bool tail = i0 + 16 > nk;
        if (tail)
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk) s[i] = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx))));
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = __ocml_exp_f32(m - mn);
        f32 ps = 0;
        f16 pv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = __ocml_exp_f32(s[i] - mn);
            ps += p;
            const f32 v = p * 16384.0f;
            const f16 hi = (f16)v;
            pv[i] = r < 8 ? hi : (f16)(v - (f32)hi);
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = sum * alpha + ps;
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
        for (int s2 = 0; s2 < FA_S; ++s2) {
            const Operand vo = __builtin_bit_cast(Operand, v4[s2]);
            acc[s2] = mmul(po, vo, acc[s2]);
        }
    }
    if (w == 0 && n < FA_OWN) { a.dots[(at + n) * 2] = m; a.dots[(at + n) * 2 + 1] = sum; }
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if RDNA4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 o = acc[s2][i] + as_f32(swap16(as_u32(acc[s2][i])));
            if (half == 0 && i < FA_OWN) a.part[(at + i) * AD + d] = o;
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) if (2 * i < FA_OWN) a.part[(at + 2 * i + half) * AD + d] = acc[s2][i] + acc[s2][i + 4];
#endif
    }
}
#define FLASH_S(S, KV)                                                                                                           \
    KERNEL WG(32 * FA_W) void p_flash_s##S(AttnArgsS a) { flash_s<false, KV>(a); }                                                    \
    KERNEL WG(32 * FA_W) void p_flash_list_s##S(AttnArgsS a) { flash_s<true, KV>(a); }
FLASH_S(, KF16)
FLASH_S(n, KNV4)
FLASH_S(q, KQ4)

template <int KV> DEV void attn_exact_s(const AttnArgsS& a) {
    LDS double w[KEYS];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of_s(a, t), g = h / (AH / 2);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * KEYS : nullptr;
    for (int i = l; i < n; i += 256) {
        const u8* k = skv_kq_k<KV>(a, a.layer, list ? (u32)list[i] : (u32)i) + g * KQ_HEAD<KV>;
        double d = 0;
        for (int u = 0; u < AD / 8; ++u) {
            const f16x8 e = eight<KV>(k, u);
            for (int j = 0; j < 8; ++j) d += (double)q[u * 8 + j] * (double)(f32)e[j];
        }
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) {
        const u32 p = list ? (u32)list[i] : (u32)i;
        o += w[i] * (double)(f32)val4<KV>(skv_kq_v4<KV>(a, a.layer, p) + g * (4 * KQ_HEAD<KV>), l)[p & 3];
    }
    const double gate = (double)(f32)((const f16*)a.x)[(i64)t * ADIM + h * 512 + 256 + l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s / (1.0 + __ocml_exp_f64(-gate)));
}
KERNEL WG(256) void p_attn_exact_sn(AttnArgsS a) { attn_exact_s<KNV4>(a); }
KERNEL WG(256) void p_attn_exact_sq(AttnArgsS a) { attn_exact_s<KQ4>(a); }
KERNEL WG(256) void p_attn_exact_s(AttnArgsS a) {
    LDS double w[KEYS];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of_s(a, t), g = h / (AH / 2);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * KEYS : nullptr;
    for (int i = l; i < n; i += 256) {
        const f16* k = skv_k<KF16>(a, a.layer, list ? (u32)list[i] : (u32)i) + g * AD;
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * (double)(f32)k[j];
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) o += w[i] * (double)(f32)skv_v<KF16>(a, a.layer, list ? (u32)list[i] : (u32)i, g * AD + l);
    const double gate = (double)(f32)((const f16*)a.x)[(i64)t * ADIM + h * 512 + 256 + l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s / (1.0 + __ocml_exp_f64(-gate)));
}
KERNEL WG(256) void p_attn_exact_si(AttnArgsS a) {
    LDS double w[KEYS];
    LDS double red[256];
    const int h = gid(), t = gidy(), l = tid(), n = keys_of_s(a, t), g = h / (AH / 2);
    const f32* q = a.q + ((i64)t * AH + h) * AD;
    const i32* list = a.list ? a.list + (i64)t * KEYS : nullptr;
    for (int i = l; i < n; i += 256) {
        const u8* k = skv_kq_k<KI8>(a, a.layer, list ? (u32)list[i] : (u32)i) + g * KQ_HEAD<KI8>;
        double d = 0;
        for (int j = 0; j < AD; ++j) d += (double)q[j] * i8_f64(k[j], ((const f16*)(k + AD))[j >> 6]);
        w[i] = d;
    }
    double m = -1e300;
    for (int i = l; i < n; i += 256) m = w[i] > m ? w[i] : m;
    red[l] = m;
    barrier();
    m = -1e300;
    for (int i = 0; i < 256; ++i) m = red[i] > m ? red[i] : m;
    barrier();
    double s = 0;
    for (int i = l; i < n; i += 256) { w[i] = __ocml_exp_f64(w[i] - m); s += w[i]; }
    red[l] = s;
    barrier();
    s = 0;
    for (int i = 0; i < 256; ++i) s += red[i];
    double o = 0;
    for (int i = 0; i < n; ++i) {
        const u32 p = list ? (u32)list[i] : (u32)i;
        const u8* v = skv_kq_v4<KI8>(a, a.layer, p) + g * (4 * KQ_HEAD<KI8>);
        o += w[i] * i8_f64(v[l * 4 + (p & 3)], ((const f16*)(v + 4 * AD))[(l >> 6) * 4 + (p & 3)]);
    }
    const double gate = (double)(f32)((const f16*)a.x)[(i64)t * ADIM + h * 512 + 256 + l];
    ((f16*)a.y)[((i64)t * AH + h) * AD + l] = (f16)(o / s / (1.0 + __ocml_exp_f64(-gate)));
}

template <bool LIST> DEV void flash8_s(const AttnArgsS& a) {
    LDS f32 ex[2][FA_W][16][16];
    const int g = FA_KEY, sp = FA_PART, t = gidy(), l = tid(), w = l >> 5, n = l & 31, r = n & 15, half = n >> 4;
    const int all = keys_of_s(a, t), span = ((all + FA_SPLIT - 1) / FA_SPLIT + 15) & ~15, k0 = sp * span;
    const int nk = all < k0 + span ? all : k0 + span, d0 = w * (AD / FA_W);
    const i64 at = ((i64)t * FA_SPLIT + sp) * AH + FA_FIRST;
    const i32* list = a.list + (i64)t * KEYS;
    const f32* q = a.q + ((i64)t * AH + FA_FIRST + (r & (FA_OWN - 1))) * AD + d0;
    f32 big = 0;
#pragma unroll
    for (int s = 0; s < FA_S; ++s)
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) big = __builtin_fmaxf(big, __builtin_fabsf(q[s * 16 + fa_col(n, j)]));
#if RDNA4
    big = __builtin_fmaxf(big, as_f32(swap16(as_u32(big))));
#endif
    ex[1][w][half][r] = big;
    barrier();
#pragma unroll
    for (int v = 0; v < FA_W; ++v) big = __builtin_fmaxf(big, ex[1][v][half][r]);
    const int ex2 = (int)((as_u32(big) >> 23) & 255) - 126;
    int e = big > 0 ? 15 - ex2 : 0;
    e = e < -100 ? -100 : e > 100 ? 100 : e;
    const f32 up = two_pow(e), down = two_pow(-e) * 1.44269504088896341f;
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
    f32 top = 0;
    int ev = 0;
    auto where = [&](int i0, u32& kp, u32 (&gp)[FA_OP / 4]) {
        const u32 ki = (u32)(i0 + r) < (u32)(nk - 1) ? (u32)(i0 + r) : (u32)(nk - 1);
        kp = LIST ? *(const u32*)((const u8*)list + ki * 4u) : ki;
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) { const int gi = i0 + fa_col(n, q4 * 4) < nk ? i0 + fa_col(n, q4 * 4) : i0; gp[q4] = LIST ? (u32)list[gi] : (u32)gi; }
    };
    u32 kp, gp[FA_OP / 4];
    if (k0 < nk) where(k0, kp, gp);
    const u32 kat = (u32)(g * KQ_HEAD<KI8> + d0 + fa_col(n, 0)), sat = (u32)(g * KQ_HEAD<KI8> + AD + 2 * w);
#if !RDNA4
    const u32 pick = r < 8 ? (half ? 0x01000504u : 0x05040100u) : (half ? 0x03020706u : 0x07060302u);
    const u32 pick2 = half ? 0x07060302u : 0x05040100u;
#endif
    for (int i0 = k0, st = 0; i0 < nk; i0 += 16, ++st) {
        const u8* kblock = skv_layer<KI8>(a, a.layer, kp / KV_POS);
        const u32 kin = (kp % KV_POS) * (u32)(AK * KQ_HEAD<KI8>);
        const u8* kr = kblock + (kin + kat);
        Bytes kb[FA_S];
#pragma unroll
        for (int s = 0; s < FA_S; ++s) kb[s] = *(const Bytes*)(kr + s * 16);
        const f32 ks = (f32)*(const f16*)(kblock + (kin + sat));
        const u8* vh[FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) vh[q4] = skv_kq_v4<KI8>(a, a.layer, gp[q4]) + g * (4 * KQ_HEAD<KI8>);
        where(i0 + 16 < nk ? i0 + 16 : i0, kp, gp);
        f32x8 sc = (f32x8){0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int s = 0; s < FA_S; ++s) sc = mmul(qo[s], i8_operand(kb[s]), sc);
        Bytes vb[FA_S];
        f16x4 vd[FA_OP / 4];
#pragma unroll
        for (int q4 = 0; q4 < FA_OP / 4; ++q4) {
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) vb[s2].w[q4] = ((const u32*)vh[q4])[d0 + s2 * 16 + r];
            vd[q4] = ((const f16x4*)(vh[q4] + 4 * AD))[w];
        }
        const bool ours = i0 + r < nk;
        const f32 kso = ours ? ks : 0.0f, off = ours ? 0.0f : -__builtin_inff();
#pragma unroll
        for (int i = 0; i < 8; ++i) ex[st & 1][w][fa_row(n, i)][fa_slot(r)] = __builtin_fmaf(sc[i], kso, off);
        barrier();
        f32 s[8], mx = -__builtin_inff();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            f32 h = ex[st & 1][0][r][half * 8 + i];
#pragma unroll
            for (int v = 1; v < FA_W; ++v) h += ex[st & 1][v][r][half * 8 + i];
            s[i] = h + as_f32(xmask<8>(as_u32(h)));
        }
        const bool tail = i0 + 16 > nk;
#pragma unroll
        for (int i = 0; i < 8; ++i) mx = __builtin_fmaxf(mx, s[i]);
        mx = __builtin_fmaxf(mx, as_f32(swap16(as_u32(mx)))) * down;
        const f32 mn = __builtin_fmaxf(m, mx);
        const f32 alpha = two_to(m - mn);
        f32 vs[8], vm = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if RDNA4
            vs[i] = (f32)vd[i >> 2][i & 3];
#else
            if (i & 1) continue;
            const u32x2 d = __builtin_bit_cast(u32x2, vd[i >> 1]);
            const f16x2 two = __builtin_bit_cast(f16x2, __builtin_amdgcn_perm(d.y, d.x, pick2));
            vs[i] = (f32)two.x; vs[i + 1] = (f32)two.y;
#endif
        }
        if (tail) {
            __asm__ volatile("");
#pragma unroll
            for (int i = 0; i < 8; ++i) if (i0 + fa_row(n, i) >= nk) vs[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) vm = __builtin_fmaxf(vm, vs[i]);
        vm = __builtin_fmaxf(vm, as_f32(swap16(as_u32(vm))));
        int e2 = ev;
        if (vm > top) { top = vm; e2 = 140 - (int)(as_u32(vm) >> 23); }
        const f32 pw = two_pow(e2);
        f32 ps = 0;
#if RDNA4
        f16 pv[8];
#else
        u32x8 pairs;
#endif
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 p = two_to(__builtin_fmaf(s[i], down, -mn));
            ps += p;
            const f32 v = p * (vs[i] * pw);
            const f16 hi = (f16)v, lo = (f16)(v - (f32)hi);
#if RDNA4
            pv[i] = r < 8 ? hi : lo;
#else
            const u32 mine = __builtin_bit_cast(u32, (f16x2){hi, lo});
            pairs[i] = __builtin_amdgcn_perm(swap16(mine), mine, pick);
#endif
        }
        ps = ps + as_f32(swap16(as_u32(ps)));
        sum = sum * alpha + ps;
        m = mn;
#if RDNA4
        Operand po;
#pragma unroll
        for (int j = 0; j < 8; ++j) po[j] = pv[j];
#else
        const Operand po = __builtin_bit_cast(Operand, pairs);
#endif
        if (e2 != ev || __builtin_amdgcn_ballot_w32(alpha != 1.0f) != 0) {
            f32 al[8];
#pragma unroll
            for (int h = 0; h < 8; ++h) al[h] = lane_f32(alpha, h);
            const f32 mv = two_pow(e2 - ev);
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if RDNA4
                    acc[s2][i] *= al[i] * mv;
#else
                    acc[s2][i] *= (half ? al[(2 * i + 1) & 7] : al[(2 * i) & 7]) * mv;
#endif
                }
        }
        ev = e2;
#pragma unroll
        for (int s2 = 0; s2 < FA_S; ++s2) acc[s2] = mmul(po, i8_operand(vb[s2]), acc[s2]);
    }
    if (w == 0 && n < FA_OWN) { a.dots[(at + n) * 2] = m; a.dots[(at + n) * 2 + 1] = sum; }
    const f32 back = two_pow(14 - ev);
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if RDNA4
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const f32 o = (acc[s2][i] + as_f32(swap16(as_u32(acc[s2][i])))) * back;
            if (half == 0 && i < FA_OWN) a.part[(at + i) * AD + d] = o;
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) if (2 * i < FA_OWN) a.part[(at + 2 * i + half) * AD + d] = (acc[s2][i] + acc[s2][i + 4]) * back;
#endif
    }
}
KERNEL WG(32 * FA_W) void p_int8_s(AttnArgsS a) { flash8_s<false>(a); }
KERNEL WG(32 * FA_W) void p_int8_list_s(AttnArgsS a) { flash8_s<true>(a); }

// ================================================================ draft head
// Its input: for every stream, the embedding of a token next to the model's own residual stream for the token before it, both
// normalized. y [pair * 4 + stream][4096]. One group per pair.
struct JoinArgs { const u8* table; const u32* ids; const f32* h; const f32* ne; const f32* nh; void* y; f32 eps; };
template <class F> DEV void join(const JoinArgs& a) {
    LDS f32 sums[GW];
    const int l = tid();
    const i64 t = gid();
    F* y = (F*)a.y + t * STREAMS * 2 * H + l * 8;
#ifdef IQ
    const u32* blk = (const u32*)(a.table + (u64)a.ids[t] * (H * 2)) + l * 4;
#else
    const u8* blk = a.table + ((u64)a.ids[t] * (H / 32) + (l >> 2)) * WORD32;
    const f32 sc = (f32) * (const f16*)blk;
#endif
    f32 v[8], q = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#ifdef IQ
        v[i * 2] = as_f32(blk[i] << 16); v[i * 2 + 1] = as_f32(blk[i] & 0xFFFF0000u);
#elif defined(K4) && !defined(KM) && !defined(NEXT)
        two_values(blk, (l & 3) * 8 + i * 2, sc, v[i * 2], v[i * 2 + 1]);
#else
        const u16 b = ((const u16*)(blk + 2))[(l & 3) * 4 + i];
        v[i * 2] = (f32)(i32)(i8)b * sc; v[i * 2 + 1] = (f32)(i32)(i8)(b >> 8) * sc;
#endif
        q += v[i * 2] * v[i * 2] + v[i * 2 + 1] * v[i * 2 + 1];
    }
    q = rsqrt(group_sum(q, sums) / (f32)H + a.eps);
#pragma unroll
    for (int s = 0; s < STREAMS; ++s)
#pragma unroll
        for (int i = 0; i < 8; ++i) y[s * 2 * H + i] = (F)(v[i] * q * a.ne[l * 8 + i]);
#pragma unroll
    for (int s = 0; s < STREAMS; ++s) {
        const f32* h = a.h + t * WIDE + s * H + l * 8;
        q = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { v[i] = h[i]; q += v[i] * v[i]; }
        q = rsqrt(group_sum(q, sums) / (f32)H + a.eps);
#pragma unroll
        for (int i = 0; i < 8; ++i) y[(s * 2 + 1) * H + i] = (F)(v[i] * q * a.nh[s * H + l * 8 + i]);
    }
}
KERNEL WG(GH) void m_join(JoinArgs a) { join<f32>(a); }
KERNEL WG(GH) void m_join_many(JoinArgs a) { join<f16>(a); }
struct CastArgs { const f16* x; f32* y; };
KERNEL WG(GH) void m_cast(CastArgs a) {
    const i64 o = (i64)gid() * H + tid();
#pragma unroll
    for (int i = 0; i < 8; ++i) a.y[o + i * GH] = (f32)a.x[o + i * GH];
}
// Queries, keys and values of its attention. It looks back on the last 2048 pairs, kept in a ring; pos counts all pairs.
#define SEEN 2048u
template <class F> DEV void draft_prep(const AttnArgs& a, int g) {
    LDS f32 sums[8];
    LDS f32 first[64];
    const int t = gidy(), l = tid();
    const u32 pos = a.pos + t;
    const u32x2 at = {pos, 0};
    const F* x = (const F*)a.x + (i64)t * ADIM;
    if (g < AH) {
        a.q[((i64)t * AH + g) * AD + l] = ready<AD>((f32)x[g * 512 + l], a.nq, a.rot, at, a.eps, sums, first) * (1.0f / 16.0f);
    } else {
        const int h = g - AH;
        const f32 v = ready<AD>((f32)x[PK + h * AD + l], a.nk, a.rot, at, a.eps, sums, first);
        kv_k(a.kv, 0, pos % SEEN)[h * AD + l] = (f16)v;
        kv_v(a.kv, 0, pos % SEEN, h * AD + l) = (f16)x[PV + h * AD + l];
    }
}
KERNEL WG(256) void m_prep(AttnArgs a) { draft_prep<f32>(a, gid()); }
KERNEL WG(256) void m_prep_many(AttnArgs a) { draft_prep<f16>(a, gid() + AH); }  // keys and values only

// Measuring only (PYROCLAST_STAMPS): the GPU's constant 100 MHz clock into page-locked RAM.

// ================================================================ picture reader
// 27 layers of width 1152; patches are tokens here and all of them see each other. As in NemoChonk's reader everything stays in f32.
#define EYES_BIAS
#include "eyes.h"
#define VD 1152
#define VHD 72                                             // per head; eyes.h works on 128, the rest are zeros
struct VNormArgs { const f32* x; const f32* w; f32* y; i32 n; f32 eps; };  // w = factors, then what is added
KERNEL WG(128) void v_norm(VNormArgs a) {
    LDS f32 sums[4];
    const int l = tid();
    const i64 o = (i64)gid() * VD;
    f32 v[VD / 128];
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) v[i] = a.x[o + i * 128 + l];
    auto all = [&](f32 s) {
        s = lane_sum<32>(s);
        if ((l & 31) == 0) sums[l >> 5] = s;
        barrier();
        s = sums[0] + sums[1] + sums[2] + sums[3];
        barrier();
        return s;
    };
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) s += v[i];
    const f32 mean = all(s) / VD;
    s = 0;
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) { v[i] -= mean; s += v[i] * v[i]; }
    const f32 r = rsqrt(all(s) / VD + a.eps);
#pragma unroll
    for (int i = 0; i < VD / 128; ++i) a.y[o + i * 128 + l] = v[i] * r * a.w[i * 128 + l] + a.w[VD + i * 128 + l];
}
// x = [patch][queries | keys | values]. Queries and keys go to [head][patch][128], turned by their row (first half of the
// frequencies) and column; values to [head][128][patch]. What the rounding to f16 left over follows behind each of them.
struct VSplitArgs { const f32* x; const f32* rot; f16* q; f16* k; f16* v; i32 n, np, gw; };
KERNEL WG(256) void v_split(VSplitArgs a) {
    const int t = gid(), l = tid();
    const f32* x = a.x + (i64)t * 3 * VD;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int p = j * 256 + l, h = p >> 7, i = p & 127, o = h * VHD + i;
        const bool in = i < VHD;
        f32 q = 0, k = 0;
        if (in) {
            const int f = i % 36, mate = h * VHD + (i + 36) % VHD;
            const f32* r = a.rot + ((f < 18 ? t / a.gw : t % a.gw) * 18 + f % 18) * 2;
            const f32 s = i < 36 ? -r[1] : r[1];
            q = (x[o] * r[0] + x[mate] * s) * (4.0f / 3.0f); // eyes.h divides by sqrt(128); it has to be sqrt(72)
            k = x[VD + o] * r[0] + x[VD + mate] * s;
            const f32 v = x[2 * VD + o];
            f16* y = a.v + (i64)(h * 128 + i) * a.np + t;
            y[0] = (f16)v; y[(i64)a.np * 2048] = (f16)(v - (f32)(f16)v);
        }
        const i64 at = ((i64)h * a.n + t) * 128 + i, left = (i64)a.n * 2048;
        a.q[at] = (f16)q; a.q[at + left] = (f16)(q - (f32)(f16)q);
        a.k[at] = (f16)k; a.k[at + left] = (f16)(k - (f32)(f16)k);
    }
}
KERNEL WG(128) void v_sum(VLookArgs a) {
    const int h = gidy(), t = gid(), l = tid();
    if (l >= VHD) return;
    f32 v = 0;
#pragma unroll 4
    for (int i = 0; i < a.parts; ++i) v += a.part[((i64)(h * 256 + t) * a.parts + i) * 128 + l];
    a.o[(i64)(a.q0 + t) * VD + h * VHD + l] = v * a.z[h * 256 + t];
}
// GELU in place: as the layers have it (with tanh), and exact as the last step has it.
struct VActArgs { f32* x; i32 exact; };
KERNEL WG(256) void v_act(VActArgs a) {
    f32* x = a.x + (i64)gid() * 1024 + tid() * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const f32 v = x[i];
        x[i] = v * (a.exact ? 0.5f * __ocml_erfc_f32(v * -0.70710678118654752f) : 0.5f + 0.5f * __ocml_tanh_f32(0.79788456080286536f * v * (1.0f + 0.044715f * v * v)));
    }
}
// 2 x 2 patches one after the other
struct VFoldArgs { const f32* x; f32* y; i32 gw; };
KERNEL WG(128) void v_fold(VFoldArgs a) {
    const int m = gid(), w = a.gw / 2, l = tid();
    const i64 at = (i64)(m / w * 2) * a.gw + m % w * 2;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int c = 0; c < VD / 128; ++c) a.y[((i64)m * 4 + i) * VD + c * 128 + l] = a.x[(at + (i >> 1) * a.gw + (i & 1)) * VD + c * 128 + l];
}
// What was seen takes the place of token embeddings, in all four streams.
struct VPutArgs { const f32* x; f32* st; };
KERNEL WG(GH) void v_put(VPutArgs a) {
    const int t = gid(), l = tid();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const f32 v = a.x[(i64)t * H + i * GH + l];
#pragma unroll
        for (int s = 0; s < STREAMS; ++s) a.st[(i64)t * WIDE + s * H + i * GH + l] = v;
    }
}

// ================================================================ n-gram tables from a separate file (--ple): Q8_0 and BF16
// The rows of ple_row in the formats that are not the build's own. HERE as there.
template <bool HERE> DEV u64 ple_which(const PleRowArgs& a) {
    static const __attribute__((device)) u32 size[16] = PLE_SIZES;
    static const __attribute__((device)) u32 from[16] = PLE_FROM;
    const int g = gid(), t = gidy(), p = a.pos + t;
    if constexpr (HERE) return (u64)t * 16 + g;
    const u32 t0 = a.past[p], t1 = p >= 1 ? a.past[p - 1] : EOT, t2 = t1 != EOT && p >= 2 ? a.past[p - 2] : EOT;
    u64 m = (u64)t0 * 23703573157769ull ^ (u64)t1 * 20109073645365ull;
    if (g >= 8) m ^= (u64)t2 * 8052911324071ull;
    return m % size[g] + from[g];
}
template <class F, bool HERE = false> DEV void ple_row_q8(const PleRowArgs& a) {
    const int lane = tid();
    const u8* blk = a.table + (ple_which<HERE>(a) * (PLE_W / 32) + (lane >> 3)) * 34;
    const f32 sc = (f32)*(const f16*)blk;
    F* y = (F*)a.y + (i64)gidy() * H + gid() * PLE_W + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (F)((f32)(i32)(i8)blk[2 + (lane & 7) * 4 + i] * sc);
}
template <class F, bool HERE = false> DEV void ple_row_bf16(const PleRowArgs& a) {
    const int lane = tid();
    const u16* src = (const u16*)(a.table + ple_which<HERE>(a) * (PLE_W * 2));
    F* y = (F*)a.y + (i64)gidy() * H + gid() * PLE_W + lane * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) y[i] = (F)as_f32((u32)src[lane * 4 + i] << 16);
}
KERNEL WG(PLE_W / 4) void d_ple_rows_q8(PleRowArgs a) { ple_row_q8<f32>(a); }
KERNEL WG(PLE_W / 4) void p_ple_rows_q8(PleRowArgs a) { ple_row_q8<f16>(a); }
KERNEL WG(PLE_W / 4) void d_ple_here_q8(PleRowArgs a) { ple_row_q8<f32, true>(a); }
KERNEL WG(PLE_W / 4) void p_ple_here_q8(PleRowArgs a) { ple_row_q8<f16, true>(a); }
KERNEL WG(PLE_W / 4) void d_ple_rows_bf16(PleRowArgs a) { ple_row_bf16<f32>(a); }
KERNEL WG(PLE_W / 4) void p_ple_rows_bf16(PleRowArgs a) { ple_row_bf16<f16>(a); }
KERNEL WG(PLE_W / 4) void d_ple_here_bf16(PleRowArgs a) { ple_row_bf16<f32, true>(a); }
KERNEL WG(PLE_W / 4) void p_ple_here_bf16(PleRowArgs a) { ple_row_bf16<f16, true>(a); }
