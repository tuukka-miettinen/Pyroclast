use super::*;

fn weights() -> Vec<u8> {
    let mut e = vec![0u8; SLOT];
    let mut seed = 0x6d2b79f5u32;
    for (a, n) in [(0, W_NIB), (W_NIB + W_SCL, W_NIB)] {
        for b in &mut e[a..a + n] { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; *b = seed as u8; }
        for (i, b) in e[a + n..a + n + W_SCL].iter_mut().enumerate() { *b = 120 + (i % 7) as u8; }
    }
    e
}
fn weight(e: &[u8], row: usize, k: usize, col: usize) -> f64 {
    let block = row * (k / 32) + col / 32;
    let nib = e[block * 16 + col % 16];
    let q = if col % 32 < 16 { nib & 15 } else { nib >> 4 };
    LUT[q as usize] as f64 * f32::from_bits((e[e.len() / 17 * 16 + block] as u32) << 23) as f64
}
fn matrix(e: &[u8], rows: usize, k: usize, x: &[f32]) -> Vec<f32> {
    // Independent scalar f64 reference for dequantization and dot products.
    let mut out = vec![0.0; rows];
    for r in 0..rows {
        let mut sum = 0.0;
        for c in 0..k { sum += weight(e, r, k, c) * x[c] as f64; }
        out[r] = sum as f32;
    }
    out
}
fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len());
    for (i, (&a, &b)) in a.iter().zip(b).enumerate() {
        assert!(a.is_finite() && b.is_finite() && (a-b).abs() <= tol * (1.0 + b.abs()), "element {i}: {a} versus {b}");
    }
}
#[test]
fn avx2_expert_matches_scalar_reference() {
    let e = weights();
    let packed = packed_weights(&e);
    let lat: Vec<f32> = (0..L).map(|i| ((i * 13 % 101) as f32 - 50.0) / 97.0).collect();
    let mut mid = vec![0.0; I];
    unsafe { avx2::layer1(e.as_ptr(), lat.as_ptr(), 0, I, mid.as_mut_ptr()); }
    let mut want = matrix(&e[..W_NIB + W_SCL], I, L, &lat);
    for v in &mut want { *v = if *v > 0.0 { (16.0 * (*v as f64 / 16.0).tanh()).powi(2) as f32 } else { 0.0 }; }
    close(&mid, &want, 3e-5);
    let mut got = vec![0.0; L];
    unsafe { for q in 0..PIECES { avx2::layer2(packed.as_ptr(), mid.as_ptr(), q, got.as_mut_ptr()); } }
    close(&got, &matrix(&e[W_NIB + W_SCL..], L, I, &mid), 2e-4);
}
#[test]
fn avx2_batched_expert_matches_single_token_paths() {
    let e = weights();
    let packed = packed_weights(&e);
    let xs: Vec<Vec<f32>> = (0..5).map(|t| (0..L).map(|i| ((i * 13 + t * 7) % 101) as f32 / 101.0 - 0.5).collect()).collect();
    let lat: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
    let mut out = vec![vec![0.0; L]; xs.len()];
    let ptrs: Vec<_> = out.iter_mut().map(|x| x.as_mut_ptr()).collect();
    unsafe { avx2::expert(packed.as_ptr(), &lat, &ptrs, &mut vec![]); }
    for t in 0..xs.len() {
        let (mut mid, mut single) = (vec![0.0; I], vec![0.0; L]);
        unsafe {
            avx2::layer1(e.as_ptr(), xs[t].as_ptr(), 0, I, mid.as_mut_ptr());
            for q in 0..PIECES { avx2::layer2(packed.as_ptr(), mid.as_ptr(), q, single.as_mut_ptr()); }
        }
        close(&out[t], &single, 2e-4);
    }
}
#[test]
fn avx2_activation_extremes() {
    let mut xs = [-10000.0, -100.0, -1.0, -0.0, 0.0, 1e-8, 0.001, 0.1, 1.0, 8.0, 16.0, 100.0, 700.0, 900.0, 10000.0, 1000000.0];
    let want: Vec<_> = xs.iter().map(|&x| if x > 0.0 { (16.0 * (x as f64 / 16.0).tanh()).powi(2) as f32 } else { 0.0 }).collect();
    unsafe { avx2::act(xs.as_mut_ptr(), xs.len()); }
    close(&xs, &want, 3e-6);
}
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

    #[test] fn second_layer_by_columns() {
        let mut x = 12345u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let src: Vec<u8> = (0..W_SCL * 17).map(|i| if i % 17 == 0 { 110 + (rnd() % 12) as u8 } else { rnd() as u8 }).collect();
        let mut e = vec![0u8; SLOT];
        let p = e.as_mut_ptr();
        unsafe { pack2(src.as_ptr(), p.add(W_NIB + W_SCL)) };
        let inter: Vec<f32> = (0..I).map(|_| if rnd() % 6 == 0 { (rnd() % 1000) as f32 / 100.0 } else { 0.0 }).collect();
        let mut out = vec![0f32; L];
        for q in 0..PIECES { unsafe { layer2(p, inter.as_ptr(), q, out.as_mut_ptr()) }; }
        for r in 0..L {
            let want: f64 = (0..I).map(|c| { let b = &src[(r * 128 + c / 32) * 17..]; let v = b[1 + c % 16] >> (c % 32 / 16 * 4) & 15; LUT[v as usize] as f64 * f32::from_bits((b[0] as u32) << 23) as f64 * inter[c] as f64 }).sum();
            assert!((out[r] as f64 - want).abs() < 1e-4 * want.abs().max(0.1), "row {r}: {} instead of {want}", out[r]);
        }
    }


fn packed_weights(e: &[u8]) -> Vec<u8> {
    let mut p = e.to_vec();
    let w = &e[W_NIB + W_SCL..];
    let mut raw = vec![0u8; W_NIB + W_SCL];
    for b in 0..W_SCL { raw[b*17] = w[W_NIB+b]; raw[b*17+1..b*17+17].copy_from_slice(&w[b*16..b*16+16]); }
    unsafe { pack2(raw.as_ptr(),p.as_mut_ptr().add(W_NIB+W_SCL)); }
    p
}
