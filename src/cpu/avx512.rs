use super::{I, LUT, W_NIB, W_SCL, ROWS, PIECES};
use std::arch::x86_64::*;

/// (16 tanh(x / 16))^2 for x > 0, else 0.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
unsafe fn act16(x: __m512) -> __m512 {
    let s = _mm512_set1_ps;
    let t = _mm512_mul_ps(x, s(-0.125)); // -2 (x / 16)
    let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, s(-2.121_944_4e-4), _mm512_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = _mm512_fmadd_ps(p, r, s(c)); }
    p = _mm512_mul_ps(p, r); // e^r - 1
    let k = _mm512_scalef_ps(s(1.0), n);
    let em1 = _mm512_fmadd_ps(p, k, _mm512_sub_ps(k, s(1.0))); // e^t - 1
    let th = _mm512_div_ps(em1, _mm512_add_ps(em1, s(2.0))); // -tanh(x / 16)
    let y = _mm512_mul_ps(th, s(16.0));
    _mm512_maskz_mul_ps(_mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, _mm512_setzero_ps()), y, y)
}
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn act(y: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), act16(_mm512_loadu_ps(y.add(i)))); }
}

#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.add(b) as _));
        _mm256_storeu_ps(out.add(b), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)));
    }
}

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [_mm512_setzero_ps(); 4];
        for b in (0..KB).step_by(4) {
            for j in 0..4 {
                let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add((b + j) * 16) as _));
                let lo = _mm512_permutexvar_ps(q, lut); // uses the low 4 bits
                let hi = _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q), lut);
                let xp = x.add((b + j) * 32);
                let d = _mm512_fmadd_ps(hi, _mm512_loadu_ps(xp.add(16)), _mm512_mul_ps(lo, _mm512_loadu_ps(xp)));
                a[j] = _mm512_fmadd_ps(d, _mm512_set1_ps(*sc.get_unchecked(b + j)), a[j]);
            }
        }
        *y.add(r) = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3])));
    }
}
/// Rows r0..r1 of the first layer of one expert, activation included.
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    gemv::<24>(e, e.add(W_NIB), lat, r0, r1, inter);
    act(inter.add(r0), r1 - r0);
}
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    let mut list = [0i32; I + 16];
    let mut n = 0;
    let mut c = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for i in (0..I).step_by(16) {
        let k = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(_mm512_loadu_ps(inter.add(i)), _mm512_setzero_ps());
        _mm512_storeu_si512(list.as_mut_ptr().add(n) as _, _mm512_maskz_compress_epi32(k, c));
        n += k.count_ones() as usize;
        c = _mm512_add_epi32(c, _mm512_set1_epi32(16));
    }
    const AHEAD: usize = 40; // columns
    for &c in &list[..n.min(AHEAD)] { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); }
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    let mut acc = [[_mm512_setzero_ps(); 8]; 4];
    let mut i = 0;
    while i < n {
        let b = list[i] as usize / 32;
        let mut a = [_mm512_setzero_ps(); 8];
        while i < n && list[i] as usize / 32 == b {
            let c = list[i] as usize;
            if i + AHEAD < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + AHEAD] as usize * 64) as _); }
            let (p, x) = (w.add(c * 64), _mm512_set1_ps(*inter.add(c)));
            for j in 0..4 {
                let v = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(j * 16) as _));
                a[j] = _mm512_fmadd_ps(_mm512_permutexvar_ps(v, lut), x, a[j]); // uses the low 4 bits
                a[4 + j] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(v), lut), x, a[4 + j]);
            }
            i += 1;
        }
        let to = &mut acc[b & 3];
        for h in 0..2 {
            let v = _mm512_loadu_si512(s.add(b * ROWS + h * 64) as _);
            for (k, v) in [_mm512_cvtepi32_epi16(v), _mm512_cvtepi32_epi16(_mm512_srli_epi32::<16>(v))].into_iter().enumerate() {
                for (l, v) in [_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v)].into_iter().enumerate() {
                    let scale = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_cvtepu8_epi32(v)));
                    let j = k * 4 + h * 2 + l;
                    to[j] = _mm512_fmadd_ps(a[j], scale, to[j]);
                }
            }
        }
    }
    for j in 0..8 {
        _mm512_storeu_ps(out.add(q * ROWS + j * 16), _mm512_add_ps(_mm512_add_ps(acc[0][j], acc[1][j]), _mm512_add_ps(acc[2][j], acc[3][j])));
    }
}
/// Y[t][r] = W[r] . X[t] for several tokens: each weight row is decoded once into L1.
#[inline]
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let lut = _mm512_loadu_ps(LUT.as_ptr());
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
            let l = _mm512_mul_ps(lut, _mm512_set1_ps(*sc.get_unchecked(b)));
            let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(b * 16) as _));
            _mm512_store_ps(rp.add(b * 32), _mm512_permutexvar_ps(q, l));
            _mm512_store_ps(rp.add(b * 32 + 16), _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q), l));
        }
        let mut t = 0;
        while t < x.len() {
            let m = (x.len() - t).min(4);
            let mut a = [[_mm512_setzero_ps(); 4]; 4];
            for c in (0..k).step_by(64) {
                let v = [_mm512_load_ps(rp.add(c)), _mm512_load_ps(rp.add(c + 16)), _mm512_load_ps(rp.add(c + 32)), _mm512_load_ps(rp.add(c + 48))];
                for j in 0..m {
                    let xp = (*x.get_unchecked(t + j)).add(c);
                    for q in 0..4 { a[j][q] = _mm512_fmadd_ps(v[q], _mm512_loadu_ps(xp.add(q * 16)), a[j][q]); }
                }
            }
            for j in 0..m {
                let v = _mm512_add_ps(_mm512_add_ps(a[j][0], a[j][1]), _mm512_add_ps(a[j][2], a[j][3]));
                *(*y.get_unchecked(t + j)).add(r) = _mm512_reduce_add_ps(v);
            }
            t += m;
        }
    }
}
/// One whole expert for many tokens. `lat[t]` and `out[t]` are 768 floats each.
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    gemm::<24>(e, e.add(W_NIB), lat, I, &mid);
    for m in &mid { act(*m, I); }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
}

#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(_mm256_loadu_si256(src.add(i) as _))); }
}
/// y += a * x
#[target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl")]
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    let a = _mm512_set1_ps(a);
    for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(a, _mm512_loadu_ps(x.add(i)), _mm512_loadu_ps(y.add(i)))); }
}
