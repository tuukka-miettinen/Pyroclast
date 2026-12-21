//! AVX2 implementations of the 16-lane operations used by the original CPU kernels.
//! Keep both halves separate until reduction, so FP32 accumulation order is unchanged.
use std::arch::x86_64::*;

pub type F32x16 = [__m256; 2];
type I32x16 = [__m256i; 2];

macro_rules! binary {
    ($name:ident, $op:ident) => {
        #[inline(always)]
        pub unsafe fn $name(a: F32x16, b: F32x16) -> F32x16 { [$op(a[0], b[0]), $op(a[1], b[1])] }
    };
}
binary!(v_add_ps, _mm256_add_ps);
binary!(v_sub_ps, _mm256_sub_ps);
binary!(v_mul_ps, _mm256_mul_ps);
binary!(v_div_ps, _mm256_div_ps);
binary!(v_min_ps, _mm256_min_ps);
binary!(v_max_ps, _mm256_max_ps);

#[inline(always)]
pub unsafe fn v_setzero_ps() -> F32x16 { [_mm256_setzero_ps(); 2] }
#[inline(always)]
pub unsafe fn v_set1_ps(x: f32) -> F32x16 { [_mm256_set1_ps(x); 2] }
#[inline(always)]
pub unsafe fn v_loadu_ps(p: *const f32) -> F32x16 { [_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8))] }
#[inline(always)]
pub unsafe fn v_load_ps(p: *const f32) -> F32x16 { [_mm256_load_ps(p), _mm256_load_ps(p.add(8))] }
#[inline(always)]
pub unsafe fn v_storeu_ps(p: *mut f32, a: F32x16) { _mm256_storeu_ps(p, a[0]); _mm256_storeu_ps(p.add(8), a[1]); }
#[inline(always)]
pub unsafe fn v_store_ps(p: *mut f32, a: F32x16) { _mm256_store_ps(p, a[0]); _mm256_store_ps(p.add(8), a[1]); }
#[inline(always)]
pub unsafe fn v_fmadd_ps(a: F32x16, b: F32x16, c: F32x16) -> F32x16 {
    [_mm256_fmadd_ps(a[0], b[0], c[0]), _mm256_fmadd_ps(a[1], b[1], c[1])]
}
#[inline(always)]
pub unsafe fn v_fnmadd_ps(a: F32x16, b: F32x16, c: F32x16) -> F32x16 {
    [_mm256_fnmadd_ps(a[0], b[0], c[0]), _mm256_fnmadd_ps(a[1], b[1], c[1])]
}
#[inline(always)]
pub unsafe fn v_fmsub_ps(a: F32x16, b: F32x16, c: F32x16) -> F32x16 {
    [_mm256_fmsub_ps(a[0], b[0], c[0]), _mm256_fmsub_ps(a[1], b[1], c[1])]
}
#[inline(always)]
pub unsafe fn v_roundscale_ps<const MODE: i32>(a: F32x16) -> F32x16 {
    // The kernels only request nearest-even integer rounding (no exponent scaling).
    assert!(MODE == 0);
    [_mm256_round_ps::<0>(a[0]), _mm256_round_ps::<0>(a[1])]
}
#[inline(always)]
pub unsafe fn v_scalef_ps(a: F32x16, n: F32x16) -> F32x16 {
    // Both activations scale values near one by an integral exponent. Apply
    // the smaller factor first, so subnormal results round only at the end.
    std::array::from_fn(|i| {
        let e = _mm256_min_ps(_mm256_max_ps(n[i], _mm256_set1_ps(-252.0)), _mm256_set1_ps(254.0));
        let e1 = _mm256_min_ps(_mm256_max_ps(e, _mm256_set1_ps(-126.0)), _mm256_set1_ps(127.0));
        let pow2 = |v| _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvttps_epi32(v), _mm256_set1_epi32(127))));
        _mm256_mul_ps(_mm256_mul_ps(a[i], pow2(_mm256_sub_ps(e, e1))), pow2(e1))
    })
}
#[inline(always)]
pub unsafe fn v_cmp_ps_mask<const MODE: i32>(a: F32x16, b: F32x16) -> F32x16 {
    [_mm256_cmp_ps::<MODE>(a[0], b[0]), _mm256_cmp_ps::<MODE>(a[1], b[1])]
}
#[inline(always)]
pub unsafe fn v_maskz_mul_ps(mask: F32x16, a: F32x16, b: F32x16) -> F32x16 {
    [_mm256_and_ps(mask[0], _mm256_mul_ps(a[0], b[0])), _mm256_and_ps(mask[1], _mm256_mul_ps(a[1], b[1]))]
}
#[inline(always)]
pub unsafe fn v_cvtepu8_epi32(a: __m128i) -> I32x16 {
    [_mm256_cvtepu8_epi32(a), _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(a))]
}
#[inline(always)]
pub unsafe fn v_signed_bytes_ps(a: __m128i) -> F32x16 {
    [_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(a)), _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(a)))]
}
#[inline(always)]
pub unsafe fn v_unsigned_bytes_ps(a: __m128i) -> F32x16 {
    let v = v_cvtepu8_epi32(a);
    [_mm256_cvtepi32_ps(v[0]), _mm256_cvtepi32_ps(v[1])]
}
#[inline(always)]
pub unsafe fn v_srli_epi32<const N: i32>(a: I32x16) -> I32x16 { [_mm256_srli_epi32::<N>(a[0]), _mm256_srli_epi32::<N>(a[1])] }
#[inline(always)]
pub unsafe fn v_permutexvar_ps(index: I32x16, lut: F32x16) -> F32x16 {
    std::array::from_fn(|i| {
        let low = _mm256_permutevar8x32_ps(lut[0], index[i]);
        let high = _mm256_permutevar8x32_ps(lut[1], index[i]);
        _mm256_blendv_ps(low, high, _mm256_castsi256_ps(_mm256_slli_epi32::<28>(index[i])))
    })
}
#[inline(always)]
pub unsafe fn v_cvtph_ps(a: __m256i) -> F32x16 {
    [_mm256_cvtph_ps(_mm256_castsi256_si128(a)), _mm256_cvtph_ps(_mm256_extracti128_si256::<1>(a))]
}
#[inline(always)]
pub unsafe fn v_reduce_add_ps(a: F32x16) -> f32 {
    // Same tree as Rust's AVX-512 reduction: low+high at each width.
    let b = _mm256_add_ps(a[0], a[1]);
    let c = _mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps::<1>(b));
    let d = _mm_add_ps(c, _mm_movehl_ps(c, c));
    _mm_cvtss_f32(_mm_add_ss(d, _mm_shuffle_ps::<0x55>(d, d)))
}
