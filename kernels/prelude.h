// Pyroclast GPU prelude: the few HIP keywords and RDNA 2 / 3 / 4 builtins the kernels use, without the HIP headers.
#pragma once

// build.rs compiles every kernel once per chip. RDNA4 chooses between the two kinds of matrix units, see `mmul`.
// AS_RDNA4 (cargo feature `as-rdna4`) is for tests: RDNA 3 chips run the RDNA 4 code, with `mmul` acted out.
#if defined(__GFX12__) || defined(AS_RDNA4)
#define RDNA4 1
#else
#define RDNA4 0
#endif
// RDNA 2 has no matrix units: ordinary instructions do their work, in the data order of RDNA 3. AS_RDNA2 (cargo feature `as-rdna2`)
// is for tests: RDNA 3 chips run that code.
#if defined(__GFX10__) || defined(AS_RDNA2)
#define RDNA2 1
#else
#define RDNA2 0
#endif

#define KERNEL extern "C" __attribute__((global))
#define DEV static __attribute__((device)) __attribute__((always_inline)) inline
#define LDS __attribute__((shared))
#define WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))

typedef unsigned char u8;
typedef signed char i8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef int i32;
typedef unsigned long long u64;
typedef long long i64;
typedef _Float16 f16;
typedef float f32;

typedef u32 u32x2 __attribute__((ext_vector_type(2)));
typedef u32 u32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x4 __attribute__((ext_vector_type(4)));
typedef f32 f32x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x4 __attribute__((ext_vector_type(4)));
typedef f16 f16x8 __attribute__((ext_vector_type(8)));
typedef f16 f16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x16 __attribute__((ext_vector_type(16)));
typedef __bf16 bf16x8 __attribute__((ext_vector_type(8)));

extern "C" __attribute__((device)) float __ocml_tanh_f32(float);
extern "C" __attribute__((device)) float __ocml_log1p_f32(float);
extern "C" __attribute__((device)) float __ocml_exp_f32(float);
extern "C" __attribute__((device)) double __ocml_exp_f64(double);
extern "C" __attribute__((device)) float __ocml_log_f32(float);
extern "C" __attribute__((device)) float __ocml_erfc_f32(float);

DEV u32 tid() { return __builtin_amdgcn_workitem_id_x(); }                 // thread in the workgroup
DEV u32 gid() { return __builtin_amdgcn_workgroup_id_x(); }
DEV u32 gidy() { return __builtin_amdgcn_workgroup_id_y(); }
// Orders local (LDS) memory only: every barrier here hands LDS data from one wave to another. A fence over global memory
// as well would flush the first-level cache twice per barrier.
DEV void barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

DEV u32 as_u32(f32 x) { return __builtin_bit_cast(u32, x); }
DEV f32 as_f32(u32 x) { return __builtin_bit_cast(f32, x); }

// ---- cross-lane moves in one wave32 (DPP, no memory) ----
template <int MASK> DEV u32 xmask(u32 v) {                                  // lane ^ MASK, MASK in 1..15
    return __builtin_amdgcn_update_dpp(v, v, 0x160 + MASK, 0xF, 0xF, true);
}
DEV u32 swap16(u32 v) {                                                     // lane ^ 16
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, true, false);
}
// Sum over each group of N consecutive lanes (N = 1, 2, 4, 8, 16, 32); every lane gets the result.
template <int N> DEV f32 lane_sum(f32 v) {
    if constexpr (N >= 2) v += as_f32(xmask<1>(as_u32(v)));
    if constexpr (N >= 4) v += as_f32(xmask<2>(as_u32(v)));
    if constexpr (N >= 8) v += as_f32(xmask<4>(as_u32(v)));
    if constexpr (N >= 16) v += as_f32(xmask<8>(as_u32(v)));
    if constexpr (N >= 32) v += as_f32(swap16(as_u32(v)));
    return v;
}

// ---- host-visible (coherent) memory ----
DEV u32 host_load(const volatile u32* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
DEV void host_store(volatile u32* p, u32 v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }

// ---- matrix units: 16 x 16 results from 16 columns, FP32 sums ----
// RDNA 3: operand lane n holds all 16 columns of row n % 16 (both halves of the wave hold the same); result lane n,
//         component i is [token 2i + n / 16][weight row n % 16].
// RDNA 4: operand lane n holds columns 8 * (n / 16) .. + 8 of row n % 16: half the registers and half the reads from LDS;
//         result lane n, component i is [token 8 * (n / 16) + i][weight row n % 16].
// `pyroclast probe` checks this on the card; on RDNA 4 the engine also does so at every start.
#if RDNA4
typedef f16x8 Operand;
typedef bf16x8 OperandB;
DEV int mm_token(int first, int n, int i) { return first + 8 * (n >> 4) + i; }
#if defined(__GFX12__)
DEV f32x8 mmul(f16x8 t, f16x8 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t, w, c); }
DEV f32x8 mmul_b(bf16x8 t, bf16x8 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(t, w, c); }
#else
// The same arithmetic on an RDNA 3 matrix unit: operands and sums are brought into its order and the result back.
DEV f16x16 whole(f16x8 v) {
    const u32x4 a = __builtin_bit_cast(u32x4, v);
    const u32x4 b = {swap16(a.x), swap16(a.y), swap16(a.z), swap16(a.w)};
    const bool up = (tid() & 16) != 0;
    f16x16 r;
    r.lo = __builtin_bit_cast(f16x8, up ? b : a);
    r.hi = __builtin_bit_cast(f16x8, up ? a : b);
    return r;
}
DEV f32x8 to3(f32x8 c) {
    const int up = (tid() >> 4) & 1;
    f32 t[16]; f32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const f32 o = as_f32(swap16(as_u32(c[i]))); t[i] = up ? o : c[i]; t[8 + i] = up ? c[i] : o; }
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = up ? t[2 * i + 1] : t[2 * i];
    return r;
}
DEV f32x8 from3(f32x8 c) {
    const int up = (tid() >> 4) & 1;
    f32 t[16]; f32x8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const f32 o = as_f32(swap16(as_u32(c[i]))); t[2 * i] = up ? o : c[i]; t[2 * i + 1] = up ? c[i] : o; }
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = up ? t[8 + i] : t[i];
    return r;
}
// Not inlined: 16 of them in one loop would keep the compiler busy for many minutes.
#define APART static __attribute__((device)) __attribute__((noinline))
APART f32x8 mmul(f16x8 t, f16x8 w, f32x8 c) { return from3(__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(whole(t), whole(w), to3(c))); }
APART f32x8 mmul_b(bf16x8 t, bf16x8 w, f32x8 c) {
    return from3(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(bf16x16, whole(__builtin_bit_cast(f16x8, t))), __builtin_bit_cast(bf16x16, whole(__builtin_bit_cast(f16x8, w))), to3(c)));
}
#endif
#else
typedef f16x16 Operand;
typedef bf16x16 OperandB;
DEV int mm_token(int first, int n, int i) { return first + 2 * i + (n >> 4); }
#if RDNA2
// The products of 16 token rows with Q operands of weight rows, 16 columns. A lane computes tokens 2i + n / 16, so it needs their
// rows: lane 2i of each half hands its row to all lanes of its half, once for all Q. Products of f16 are exact in the FP32 sums.
typedef f16 f16x2s __attribute__((ext_vector_type(2)));
struct Row16 { u32 w[8]; };
template <bool BF> DEV f32 dot2(u32 a, u32 b, f32 c) {
    if constexpr (BF) return c + as_f32(a << 16) * as_f32(b << 16) + as_f32(a & 0xFFFF0000u) * as_f32(b & 0xFFFF0000u);
    else return __builtin_amdgcn_fdot2(__builtin_bit_cast(f16x2s, a), __builtin_bit_cast(f16x2s, b), c, false);
}
template <bool BF, int Q> DEV void mmuls(Row16 t, const Row16 (&w)[Q], f32x8 (&c)[Q]) {
    const bool up = (tid() & 16) != 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) { const u32 o = xmask<1>(t.w[k]); t.w[k] = up ? o : t.w[k]; }   // upper half: lane 2i holds row 2i + 1
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const u32 from = 0x11111111u * (u32)(2 * i);
        u32 row[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) row[k] = __builtin_amdgcn_permlane16(t.w[k], t.w[k], from, from, true, false);
#pragma unroll
        for (int q = 0; q < Q; ++q)
#pragma unroll
            for (int k = 0; k < 8; ++k) c[q][i] = dot2<BF>(row[k], w[q].w[k], c[q][i]);
    }
}
// Not inlined: attention multiplies dozens of times per kernel.
template <bool BF> static __attribute__((device)) __attribute__((noinline)) f32x8 mmul1(Row16 t, Row16 w, f32x8 c) {
    const Row16 ws[1] = {w}; f32x8 cs[1] = {c};
    mmuls<BF, 1>(t, ws, cs);
    return cs[0];
}
DEV f32x8 mmul(f16x16 t, f16x16 w, f32x8 c) { return mmul1<false>(__builtin_bit_cast(Row16, t), __builtin_bit_cast(Row16, w), c); }
DEV f32x8 mmul_b(bf16x16 t, bf16x16 w, f32x8 c) { return mmul1<true>(__builtin_bit_cast(Row16, t), __builtin_bit_cast(Row16, w), c); }
#else
DEV f32x8 mmul(f16x16 t, f16x16 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(t, w, c); }
DEV f32x8 mmul_b(bf16x16 t, bf16x16 w, f32x8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(t, w, c); }
#endif
#endif
