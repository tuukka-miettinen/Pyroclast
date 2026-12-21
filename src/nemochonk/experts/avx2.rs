// Two AVX2 vectors preserve the upstream 16-lane arithmetic and reduction order.
use super::{I, LUT, W_NIB, W_SCL, ROWS, PIECES};
use std::arch::x86_64::*;
use crate::cpu::simd16::*;

/// (16 tanh(x / 16))^2 for x > 0, else 0.
#[inline(always)]
unsafe fn act16(x: F32x16) -> F32x16 {
    let s = v_set1_ps;
    let t = v_mul_ps(x, s(-0.125)); // -2 (x / 16)
    let n = v_roundscale_ps::<0>(v_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = v_fnmadd_ps(n, s(-2.121_944_4e-4), v_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = v_fmadd_ps(p, r, s(c)); }
    p = v_mul_ps(p, r); // e^r - 1
    let k = v_scalef_ps(s(1.0), n);
    let em1 = v_fmadd_ps(p, k, v_sub_ps(k, s(1.0))); // e^t - 1
    let th = v_div_ps(em1, v_add_ps(em1, s(2.0))); // -tanh(x / 16)
    let y = v_mul_ps(th, s(16.0));
    v_maskz_mul_ps(v_cmp_ps_mask::<_CMP_GT_OQ>(x, v_setzero_ps()), y, y)
}
pub unsafe fn act(y: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { v_storeu_ps(y.add(i), act16(v_loadu_ps(y.add(i)))); }
}

#[inline(always)]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.add(b) as _));
        _mm256_storeu_ps(out.add(b), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)));
    }
}

// MXFP4 is sign-magnitude. Permute the eight magnitudes and apply bit 3 as the sign.
#[inline(always)]
unsafe fn mx4(index: [__m256i; 2], magnitudes: __m256) -> F32x16 {
    std::array::from_fn(|i| {
        let mag = _mm256_permutevar8x32_ps(magnitudes, index[i]);
        let sign = _mm256_and_ps(_mm256_castsi256_ps(_mm256_slli_epi32::<28>(index[i])), _mm256_set1_ps(-0.0));
        _mm256_xor_ps(mag, sign)
    })
}

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline(always)]
unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let lut = _mm256_loadu_ps(LUT.as_ptr());
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [v_setzero_ps(); 4];
        for b in (0..KB).step_by(4) {
            for j in 0..4 {
                let q = v_cvtepu8_epi32(_mm_loadu_si128(p.add((b + j) * 16) as _));
                let lo = mx4(q, lut); // uses the low 4 bits
                let hi = mx4(v_srli_epi32::<4>(q), lut);
                let xp = x.add((b + j) * 32);
                let d = v_fmadd_ps(hi, v_loadu_ps(xp.add(16)), v_mul_ps(lo, v_loadu_ps(xp)));
                a[j] = v_fmadd_ps(d, v_set1_ps(*sc.get_unchecked(b + j)), a[j]);
            }
        }
        *y.add(r) = v_reduce_add_ps(v_add_ps(v_add_ps(a[0], a[1]), v_add_ps(a[2], a[3])));
    }
}
/// Rows r0..r1 of the first layer of one expert, activation included.
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    gemv::<24>(e, e.add(W_NIB), lat, r0, r1, inter);
    act(inter.add(r0), r1 - r0);
}
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    const _: () = assert!(I <= u16::MAX as usize);
    let mut list = [0u16; I];
    let mut n = 0;
    // Keep the exact scalar order, including NaNs, but test eight columns at once.
    for c in (0..I).step_by(8) {
        let v = _mm256_loadu_ps(inter.add(c));
        let mut mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(v, _mm256_setzero_ps())) as u32;
        while mask != 0 {
            list[n] = (c + mask.trailing_zeros() as usize) as u16;
            n += 1;
            mask &= mask - 1;
        }
    }
    let lut = _mm256_loadu_ps(LUT.as_ptr());
    let mut acc = [[v_setzero_ps(); 8]; 4];
    let mut i = 0;
    while i < n {
        let b = list[i] as usize / 32;
        let mut a = [v_setzero_ps(); 8];
        while i < n && list[i] as usize / 32 == b {
            let c = list[i] as usize;
            if i + 32 < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + 32] as usize * 64) as _); }
            let x = v_set1_ps(*inter.add(c));
            for j in 0..4 {
                let v = v_cvtepu8_epi32(_mm_loadu_si128(w.add(c * 64 + j * 16) as _));
                a[j] = v_fmadd_ps(mx4(v, lut), x, a[j]);
                a[j+4] = v_fmadd_ps(mx4(v_srli_epi32::<4>(v), lut), x, a[j+4]);
            }
            i += 1;
        }
        // Each group of four bytes holds two low rows and the matching rows 64 higher.
        let order = _mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15);
        for j in 0..8 {
            let bytes = _mm_shuffle_epi8(_mm_loadu_si128(s.add(b * ROWS + j * 16) as _), order);
            let scale = v_cvtepu8_epi32(bytes);
            for h in 0..2 {
                let sc = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(scale[h]));
                let k = j / 2 + h * 4;
                acc[b & 3][k][j % 2] = _mm256_fmadd_ps(a[k][j % 2], sc, acc[b & 3][k][j % 2]);
            }
        }
    }
    for j in 0..8 { v_storeu_ps(out.add(q*ROWS+j*16), v_add_ps(v_add_ps(acc[0][j],acc[1][j]),v_add_ps(acc[2][j],acc[3][j]))); }
}

/// Y[t][r] = W[r] . X[t] for several tokens: each weight row is decoded once into L1.
#[inline(always)]
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let lut = _mm256_loadu_ps(LUT.as_ptr());
    #[repr(align(64))]
    struct Row([f32; 4096]);
    let mut row = Row([0.0; 4096]);
    let rp = row.0.as_mut_ptr();
    let mut sc = [0f32; 128];
    let k = KB * 32;
    for r in 0..rows {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        for b in 0..KB {
            let l = _mm256_mul_ps(lut, _mm256_set1_ps(*sc.get_unchecked(b)));
            let q = v_cvtepu8_epi32(_mm_loadu_si128(p.add(b * 16) as _));
            v_store_ps(rp.add(b * 32), mx4(q, l));
            v_store_ps(rp.add(b * 32 + 16), mx4(v_srli_epi32::<4>(q), l));
        }
        let mut t = 0;
        while t < x.len() {
            let m = (x.len() - t).min(4);
            let mut a = [[v_setzero_ps(); 4]; 4];
            for c in (0..k).step_by(64) {
                let v = [v_load_ps(rp.add(c)), v_load_ps(rp.add(c + 16)), v_load_ps(rp.add(c + 32)), v_load_ps(rp.add(c + 48))];
                for j in 0..m {
                    let xp = (*x.get_unchecked(t + j)).add(c);
                    for q in 0..4 { a[j][q] = v_fmadd_ps(v[q], v_loadu_ps(xp.add(q * 16)), a[j][q]); }
                }
            }
            for j in 0..m {
                let v = v_add_ps(v_add_ps(a[j][0], a[j][1]), v_add_ps(a[j][2], a[j][3]));
                *(*y.get_unchecked(t + j)).add(r) = v_reduce_add_ps(v);
            }
            t += m;
        }
    }
}
/// One whole expert for many tokens. `lat[t]` and `out[t]` are 768 floats each.
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    gemm::<24>(e, e.add(W_NIB), lat, I, &mid);
    for m in &mid { act(*m, I); }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
}

#[test]
fn mx4_matches_both_nibbles_including_signed_zero() {
    unsafe {
        let lut = _mm256_loadu_ps(LUT.as_ptr());
        for base in (0..256).step_by(16) {
            let bytes: [u8; 16] = std::array::from_fn(|i| (base + i) as u8);
            let q = v_cvtepu8_epi32(_mm_loadu_si128(bytes.as_ptr() as _));
            for (shift, index) in [(0, q), (4, v_srli_epi32::<4>(q))] {
                let mut got = [0f32; 16];
                v_storeu_ps(got.as_mut_ptr(), mx4(index, lut));
                for (i, &v) in got.iter().enumerate() {
                    let nibble = (bytes[i] as usize >> shift) & 15;
                    assert_eq!(v.to_bits(), LUT[nibble].to_bits());
                }
            }
        }
    }
}
