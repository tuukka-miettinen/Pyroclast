use super::*;

#[test]
fn avx2_half_conversion_all_bit_patterns() {
    let h: Vec<_> = (0..=u16::MAX).collect();
    let mut out = vec![0.0; h.len()];
    unsafe { avx2::half_to_f32(h.as_ptr(), out.as_mut_ptr(), h.len()); }
    for (&h, &got) in h.iter().zip(&out) {
        let want = crate::gguf::f16_to_f32(h);
        assert!(got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()), "{h:04x}");
    }
}
#[test]
fn avx2_axpy_fused_and_reduction_order() {
    let x: Vec<_> = (0..32).map(|i| (i as f32 - 17.0) / 13.0).collect();
    let mut y: Vec<_> = (0..32).map(|i| i as f32 / 7.0).collect();
    let want: Vec<_> = x.iter().zip(&y).map(|(&x, &y)| 1.234567f32.mul_add(x, y)).collect();
    unsafe { avx2::axpy(1.234567, x.as_ptr(), y.as_mut_ptr(), x.len()); }
    assert_eq!(y, want);
    let mut lanes = [0.0; 16];
    lanes.copy_from_slice(&x[..16]);
    for width in [8, 4, 2, 1] { for i in 0..width { lanes[i] += lanes[i + width]; } }
    let sum = unsafe { simd16::v_reduce_add_ps(simd16::v_loadu_ps(x.as_ptr())) };
    assert_eq!(sum.to_bits(), lanes[0].to_bits());
}
