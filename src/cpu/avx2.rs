// Two AVX2 vectors preserve the upstream 16-lane arithmetic and reduction order.
use super::{I, LUT, W_NIB, W_SCL, ROWS, PIECES};
use std::arch::x86_64::*;
use super::simd16::*;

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

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline(always)]
unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let lut = v_loadu_ps(LUT.as_ptr());
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [v_setzero_ps(); 4];
        for b in (0..KB).step_by(4) {
            for j in 0..4 {
                let q = v_cvtepu8_epi32(_mm_loadu_si128(p.add((b + j) * 16) as _));
                let lo = v_permutexvar_ps(q, lut); // uses the low 4 bits
                let hi = v_permutexvar_ps(v_srli_epi32::<4>(q), lut);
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
    let mut list = [0usize; I];
    let mut n = 0;
    for c in 0..I { if *inter.add(c) != 0.0 { list[n] = c; n += 1; } }
    let lut = v_loadu_ps(LUT.as_ptr());
    let mut acc = [[v_setzero_ps(); 8]; 4];
    let mut i = 0;
    while i < n {
        let b = list[i] / 32;
        let mut a = [v_setzero_ps(); 8];
        while i < n && list[i] / 32 == b {
            let c = list[i];
            if i + 32 < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + 32] * 64) as _); }
            let x = v_set1_ps(*inter.add(c));
            for j in 0..4 {
                let v = v_cvtepu8_epi32(_mm_loadu_si128(w.add(c * 64 + j * 16) as _));
                a[j] = v_fmadd_ps(v_permutexvar_ps(v, lut), x, a[j]);
                a[j+4] = v_fmadd_ps(v_permutexvar_ps(v_srli_epi32::<4>(v), lut), x, a[j+4]);
            }
            i += 1;
        }
        let mut scales = [0f32; ROWS];
        for r in 0..ROWS {
            let ix = (r % 64 / 2) * 4 + r % 2 + (r / 64) * 2;
            scales[r] = f32::from_bits((*s.add(b * ROWS + ix) as u32) << 23);
        }
        for j in 0..8 { acc[b & 3][j] = v_fmadd_ps(a[j], v_loadu_ps(scales.as_ptr().add(j*16)), acc[b & 3][j]); }
    }
    for j in 0..8 { v_storeu_ps(out.add(q*ROWS+j*16), v_add_ps(v_add_ps(acc[0][j],acc[1][j]),v_add_ps(acc[2][j],acc[3][j]))); }
}

/// Y[t][r] = W[r] . X[t] for several tokens: each weight row is decoded once into L1.
#[inline(always)]
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let lut = v_loadu_ps(LUT.as_ptr());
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
            let l = v_mul_ps(lut, v_set1_ps(*sc.get_unchecked(b)));
            let q = v_cvtepu8_epi32(_mm_loadu_si128(p.add(b * 16) as _));
            v_store_ps(rp.add(b * 32), v_permutexvar_ps(q, l));
            v_store_ps(rp.add(b * 32 + 16), v_permutexvar_ps(v_srli_epi32::<4>(q), l));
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

pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { v_storeu_ps(dst.add(i), v_cvtph_ps(_mm256_loadu_si256(src.add(i) as _))); }
}
/// y += a * x
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let a = v_set1_ps(a);
    for i in (0..n).step_by(16) { v_storeu_ps(y.add(i), v_fmadd_ps(a, v_loadu_ps(x.add(i)), v_loadu_ps(y.add(i)))); }
}
