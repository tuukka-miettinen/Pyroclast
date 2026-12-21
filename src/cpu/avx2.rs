use super::simd16::*;
use std::arch::x86_64::_mm256_loadu_si256;

pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { v_storeu_ps(dst.add(i), v_cvtph_ps(_mm256_loadu_si256(src.add(i) as _))); }
}
/// y += a * x
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let a = v_set1_ps(a);
    for i in (0..n).step_by(16) { v_storeu_ps(y.add(i), v_fmadd_ps(a, v_loadu_ps(x.add(i)), v_loadu_ps(y.add(i)))); }
}
