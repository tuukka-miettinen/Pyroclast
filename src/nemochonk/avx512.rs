// The experts' maths with AVX-512. avx2.rs does the same sums in the same order: change both together.
use super::experts::{I, L, LUT, ROWS, W_NIB, W_SCL};
use std::arch::x86_64::*;

/// (16 tanh(x / 16))^2 for x > 0, else 0.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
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
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn act(y: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), act16(_mm512_loadu_ps(y.add(i)))); }
}


#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) {
        let e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(s.add(b) as _));
        _mm256_storeu_ps(out.add(b), _mm256_castsi256_ps(_mm256_slli_epi32::<23>(e)));
    }
}

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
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

/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    let mut list = [0i32; I + 16];
    // As on AVX2, record the end of each scale block during compaction.
    const { assert!(I <= u16::MAX as usize && I % 32 == 0) };
    let mut ends = [0u16; I / 32];
    let mut n = 0;
    let mut c = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    for i in (0..I).step_by(16) {
        let k = _mm512_cmp_ps_mask::<_CMP_NEQ_UQ>(_mm512_loadu_ps(inter.add(i)), _mm512_setzero_ps());
        _mm512_storeu_si512(list.as_mut_ptr().add(n) as _, _mm512_maskz_compress_epi32(k, c));
        n += k.count_ones() as usize;
        if i % 32 == 16 { ends[i / 32] = n as u16; }
        c = _mm512_add_epi32(c, _mm512_set1_epi32(16));
    }
    const AHEAD: usize = 40; // columns
    for &c in &list[..n.min(AHEAD)] { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); }
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    let mut acc = [[_mm512_setzero_ps(); 8]; 4];
    let mut i = 0;
    for (b, &end) in ends.iter().enumerate() {
        if i == end as usize { continue; }
        let mut a = [_mm512_setzero_ps(); 8];
        while i < end as usize {
            let c = list[i] as usize;
            if i + AHEAD < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[i + AHEAD] as usize * 64) as _); }
            let (p, x) = (w.add(c * 64), _mm512_set1_ps(*inter.add(c)));
            for j in 0..4 {
                let v = _mm512_cvtepu8_epi32(_mm_load_si128(p.add(j * 16) as _));
                a[j] = _mm512_fmadd_ps(_mm512_permutexvar_ps(v, lut), x, a[j]); // uses the low 4 bits
                a[4 + j] = _mm512_fmadd_ps(_mm512_permutexvar_ps(_mm512_srli_epi32::<4>(v), lut), x, a[4 + j]);
            }
            i += 1;
        }
        let to = &mut acc[b & 3];
        for h in 0..2 {
            let v = _mm512_load_si512(s.add(b * ROWS + h * 64) as _);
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

/// The products of four rows with T tokens. Every product is the sum of 64 running sums; they take turns by sixteen, so that all fit
/// into registers and every number fetched is used several times.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn dots<const T: usize>(w: *const f32, x: &[*const f32], r: usize, y: &[*mut f32]) {
    let mut part = [[[_mm512_setzero_ps(); T]; 4]; 4];
    for (q, part) in part.iter_mut().enumerate() {
        let mut a = [[_mm512_setzero_ps(); T]; 4];
        for c in (q * 16..L).step_by(64) {
            let v: [__m512; 4] = std::array::from_fn(|i| _mm512_load_ps(w.add(i * L + c)));
            for t in 0..T {
                let u = _mm512_loadu_ps(x.get_unchecked(t).add(c));
                for i in 0..4 { a[i][t] = _mm512_fmadd_ps(v[i], u, a[i][t]); }
            }
        }
        *part = a;
    }
    for i in 0..4 { for t in 0..T { *y.get_unchecked(t).add(r + i) = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(part[0][i][t], part[1][i][t]), _mm512_add_ps(part[2][i][t], part[3][i][t]))); } }
}
/// Y[t][r] = W[r] . X[t] for several tokens: four weight rows at a time are decoded once into L1. `rows` is a multiple of four.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    const { assert!(KB * 32 == L) };
    let lut = _mm512_loadu_ps(LUT.as_ptr());
    #[repr(align(64))]
    struct Rows([f32; 4 * L]);
    let mut buf = Rows([0.0; 4 * L]);
    let rp = buf.0.as_mut_ptr();
    let mut sc = [0f32; 128];
    for r in (0..rows).step_by(4) {
        for i in 0..4 {
            let p = w.add((r + i) * KB * 16);
            scales(s.add((r + i) * KB), KB, sc.as_mut_ptr());
            for b in 0..KB {
                let l = _mm512_mul_ps(lut, _mm512_set1_ps(*sc.get_unchecked(b)));
                let q = _mm512_cvtepu8_epi32(_mm_loadu_si128(p.add(b * 16) as _));
                _mm512_store_ps(rp.add(i * L + b * 32), _mm512_permutexvar_ps(q, l));
                _mm512_store_ps(rp.add(i * L + b * 32 + 16), _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(q), l));
            }
        }
        for (x, y) in x.chunks(4).zip(y.chunks(4)) { match x.len() { 4 => dots::<4>(rp, x, r, y), 3 => dots::<3>(rp, x, r, y), 2 => dots::<2>(rp, x, r, y), _ => dots::<1>(rp, x, r, y) } }
    }
}
