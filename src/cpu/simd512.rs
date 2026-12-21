//! Native AVX-512 equivalents of the operations used by Qwen4's shared CPU kernels.
use std::arch::x86_64::*;
pub type F32x16 = __m512;

pub use std::arch::x86_64::{
    _mm512_add_ps as v_add_ps, _mm512_sub_ps as v_sub_ps,
    _mm512_mul_ps as v_mul_ps, _mm512_div_ps as v_div_ps,
    _mm512_min_ps as v_min_ps, _mm512_max_ps as v_max_ps,
    _mm512_setzero_ps as v_setzero_ps, _mm512_set1_ps as v_set1_ps,
    _mm512_loadu_ps as v_loadu_ps, _mm512_load_ps as v_load_ps,
    _mm512_storeu_ps as v_storeu_ps, _mm512_store_ps as v_store_ps,
    _mm512_fmadd_ps as v_fmadd_ps, _mm512_fnmadd_ps as v_fnmadd_ps,
    _mm512_fmsub_ps as v_fmsub_ps, _mm512_roundscale_ps as v_roundscale_ps,
    _mm512_scalef_ps as v_scalef_ps, _mm512_reduce_add_ps as v_reduce_add_ps,
    _mm512_cvtph_ps as v_cvtph_ps,
};

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn v_signed_bytes_ps(a: __m128i) -> F32x16 {
    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(a))
}
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn v_unsigned_bytes_ps(a: __m128i) -> F32x16 {
    _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(a))
}
