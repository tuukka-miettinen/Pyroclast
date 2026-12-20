// Hardware probes behind `pyroclast probe`: the facts the engine's design rests on, measured on this machine.
#include "prelude.h"

// Writes 1 to out[i]: the smallest useful launch, for submission-cost timing.
KERNEL void p_touch(u32* out, u32 v) {
    if (tid() == 0) out[gid()] = v;
}

// One matrix product (wave32). a/b are indexed [lane * 16 + component], c [lane * 8 + component], so a one-hot input shows the layout.
KERNEL void p_wmma(const f16* a, const f16* b, f32* c) {
    const u32 l = tid();
    Operand fa, fb;
    for (int i = 0; i < (int)(sizeof(Operand) / 2); ++i) { fa[i] = a[l * 16 + i]; fb[i] = b[l * 16 + i]; }
    f32x8 z = {0, 0, 0, 0, 0, 0, 0, 0};
    f32x8 r = mmul(fa, fb, z);
    for (int i = 0; i < 8; ++i) c[l * 8 + i] = r[i];
}

// Q8 GEMV, one wave per RW rows, the wave's x values held in registers. LPR lanes per row, BPL 32-weight blocks per lane.
template <int LPR, int BPL, int RW>
DEV void gemv_q8(const u8* w, const f16* s, const f32* x, f32* y, int K) {
    const int lane = tid() & 31;
    const int sub = lane & (LPR - 1);
    const int row0 = gid() * RW * (32 / LPR) + lane / LPR;
    f32 xr[BPL * 32];
    for (int b = 0; b < BPL; ++b) {
        const f32x4* xp = (const f32x4*)(x + (sub * BPL + b) * 32);
        for (int i = 0; i < 8; ++i) { f32x4 v = xp[i]; for (int j = 0; j < 4; ++j) xr[b * 32 + i * 4 + j] = v[j]; }
    }
    for (int r = 0; r < RW; ++r) {
        const int row = row0 + r * (32 / LPR);
        const u32x4* wp = (const u32x4*)(w + (i64)row * K + sub * BPL * 32);
        const f16* sp = s + (i64)row * (K / 32) + sub * BPL;
        u32x4 wv[BPL * 2];
        f32 sc[BPL];
#pragma unroll
        for (int i = 0; i < BPL * 2; ++i) wv[i] = wp[i];
#pragma unroll
        for (int b = 0; b < BPL; ++b) sc[b] = (f32)sp[b];
        f32 acc = 0;
#pragma unroll
        for (int b = 0; b < BPL; ++b) {
            f32 d = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const u32 q = wv[b * 2 + i / 4][i % 4];
                d += (f32)(i32)(i8)(q) * xr[b * 32 + i * 4 + 0];
                d += (f32)(i32)(i8)(q >> 8) * xr[b * 32 + i * 4 + 1];
                d += (f32)(i32)(i8)(q >> 16) * xr[b * 32 + i * 4 + 2];
                d += (f32)((i32)q >> 24) * xr[b * 32 + i * 4 + 3];
            }
            acc += d * sc[b];
        }
        acc = lane_sum<LPR>(acc);
        if (sub == 0) y[row] = acc;
    }
}
KERNEL WG(32) void p_gemv_rw4(const u8* w, const f16* s, const f32* x, f32* y, int K) { gemv_q8<32, 3, 4>(w, s, x, y, K); }
KERNEL WG(32) void p_gemv_rw8(const u8* w, const f16* s, const f32* x, f32* y, int K) { gemv_q8<32, 3, 8>(w, s, x, y, K); }
KERNEL WG(32) void p_gemv_rw16(const u8* w, const f16* s, const f32* x, f32* y, int K) { gemv_q8<32, 3, 16>(w, s, x, y, K); }

// Ping: tell the host (flag a), then wait for its answer (flag b) without leaving the GPU queue.
KERNEL void p_ping(volatile u32* a, const volatile u32* b, u32 seq) {
    if (tid() == 0) {
        host_store(a, seq);
        while ((i32)(host_load(b) - seq) < 0) __builtin_amdgcn_s_sleep(1);
    }
}
