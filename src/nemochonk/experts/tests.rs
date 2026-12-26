use super::*;

unsafe fn avx2_layer1(e: *const u8, lat: *const f32, start: usize, end: usize, mid: *mut f32) {
    avx2::gemv::<24>(e, e.add(W_NIB), lat, start, end, mid);
    avx2::act(mid.add(start), end - start);
}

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
    unsafe { avx2_layer1(e.as_ptr(), lat.as_ptr(), 0, I, mid.as_mut_ptr()); }
    let mut want = matrix(&e[..W_NIB + W_SCL], I, L, &lat);
    for v in &mut want { *v = if *v > 0.0 { (16.0 * (*v as f64 / 16.0).tanh()).powi(2) as f32 } else { 0.0 }; }
    close(&mid, &want, 3e-5);
    let mut got = vec![0.0; L];
    unsafe { for q in 0..PIECES { avx2::layer2(packed.as_ptr(), mid.as_ptr(), q, got.as_mut_ptr()); } }
    close(&got, &matrix(&e[W_NIB + W_SCL..], L, I, &mid), 2e-4);
}
#[test]
fn sparse_column_boundaries() {
    let e = weights();
    // AVX-512 reads a complete, aligned cache line of scales at a time.
    let mut storage = vec![0u8; SLOT + 63];
    let start = storage.as_ptr().align_offset(64);
    let packed = &mut storage[start..start + SLOT];
    packed.copy_from_slice(&packed_weights(&e));
    for mode in 0..4 {
        let x: Vec<_> = (0..I).map(|i| match mode {
            0 => -0.0,
            1 if [0, 7, 8, 31, 32, 63, 64, I - 1].contains(&i) => 0.5,
            2 if (i / 32) % 3 == 0 => 1.0,
            3 => 0.25,
            _ => 0.0,
        }).collect();
        let mut got = vec![f32::NAN; L];
        unsafe { for q in 0..PIECES { avx2::layer2(packed.as_ptr(), x.as_ptr(), q, got.as_mut_ptr()); } }
        // Binary fractions in this fixture are exact even after summation.
        assert_eq!(got, matrix(&e[W_NIB + W_SCL..], L, I, &x));
        if wide() {
            let mut other = vec![f32::NAN; L];
            unsafe { for q in 0..PIECES { avx512::layer2(packed.as_ptr(), x.as_ptr(), q, other.as_mut_ptr()); } }
            assert_eq!(other, got);
        }
    }
}
#[test]
fn avx2_batched_expert_matches_single_token_paths() {
    let e = weights();
    let packed = packed_weights(&e);
    let xs: Vec<Vec<f32>> = (0..5).map(|t| (0..L).map(|i| ((i * 13 + t * 7) % 101) as f32 / 101.0 - 0.5).collect()).collect();
    let lat: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
    let mut out = vec![vec![0.0; L]; xs.len()];
    let ptrs: Vec<_> = out.iter_mut().map(|x| x.as_mut_ptr()).collect();
    unsafe {
        let mut mid = vec![0.0; I * xs.len()];
        let mids: Vec<_> = mid.chunks_exact_mut(I).map(|row| row.as_mut_ptr()).collect();
        let base = packed.as_ptr();
        avx2::gemm::<24>(base, base.add(W_NIB), &lat, I, &mids);
        for (&m, &y) in mids.iter().zip(&ptrs) {
            avx2::act(m, I);
            for q in 0..PIECES { avx2::layer2(base, m, q, y); }
        }
    }
    for t in 0..xs.len() {
        let (mut mid, mut single) = (vec![0.0; I], vec![0.0; L]);
        unsafe {
            avx2_layer1(e.as_ptr(), xs[t].as_ptr(), 0, I, mid.as_mut_ptr());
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
fn packed_weights(e: &[u8]) -> Vec<u8> {
    let mut p = e.to_vec();
    let w = &e[W_NIB + W_SCL..];
    let mut raw = vec![0u8; W_NIB + W_SCL];
    for b in 0..W_SCL { raw[b*17] = w[W_NIB+b]; raw[b*17+1..b*17+17].copy_from_slice(&w[b*16..b*16+16]); }
    unsafe { pack2(raw.as_ptr(), p.as_mut_ptr().add(W_NIB+W_SCL), 0..PIECES); }
    p
}
