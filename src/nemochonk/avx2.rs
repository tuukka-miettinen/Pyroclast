// The experts' maths with AVX2, for processors without AVX-512. It does the same sums in the same order as avx512.rs, eight numbers
// at a time instead of sixteen, so the results are the same to the last bit: change both together.
use super::experts::{I, L, ROWS, W_NIB, W_SCL};
use crate::cpu::{add2, sum16};
use std::arch::x86_64::*;

/// (16 tanh(x / 16))^2 for x > 0, else 0.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn act8(x: __m256) -> __m256 {
    let s = |v: f32| _mm256_set1_ps(v);
    // -2 (x / 16). Below -87 e^t - 1 is -1 anyway, and above 0 the result is not used.
    let t = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(x, s(-0.125)), s(-87.0)), _mm256_setzero_ps());
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, s(-2.121_944_4e-4), _mm256_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0] { p = _mm256_fmadd_ps(p, r, s(c)); }
    p = _mm256_mul_ps(p, r); // e^r - 1
    let k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)))); // 2^n
    let em1 = _mm256_fmadd_ps(p, k, _mm256_sub_ps(k, s(1.0))); // e^t - 1
    let th = _mm256_div_ps(em1, _mm256_add_ps(em1, s(2.0))); // -tanh(x / 16)
    let y = _mm256_mul_ps(th, s(16.0));
    _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(x, _mm256_setzero_ps()), _mm256_mul_ps(y, y))
}
#[target_feature(enable = "avx2,fma")]
pub unsafe fn act(y: *mut f32, n: usize) {
    for i in (0..n).step_by(8) { _mm256_storeu_ps(y.add(i), act8(_mm256_loadu_ps(y.add(i)))); }
}

/// The doubled MXFP4 constants (0, 1, 2, 3, 4, 6, 8, 12 and their
/// negatives) have an all-zero low byte in binary16. Look up the high
/// bytes, low nibbles first. Both zeros stay +0 as in the integer table.
/// Only the lookup constants use this encoding. Scales and sums stay FP32.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn codes(p: *const u8) -> __m256i {
    let lut = _mm_setr_epi8(0, 60, 64, 66, 68, 70, 72, 74, 0, -68, -64, -62, -60, -58, -56, -54);
    let v = _mm_loadu_si128(p as _);
    let mask = _mm_set1_epi8(15);
    let lo = _mm_shuffle_epi8(lut, _mm_and_si128(v, mask));
    let hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16::<4>(v), mask));
    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
}
/// Expand eight constants to their exact FP32 values.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn eight<const K: usize>(q: __m256i) -> __m256 {
    let h = if K < 2 { _mm256_castsi256_si128(q) } else { _mm256_extracti128_si256::<1>(q) };
    let zero = _mm_setzero_si128();
    _mm256_cvtph_ps(if K & 1 == 1 { _mm_unpackhi_epi8(zero, h) } else { _mm_unpacklo_epi8(zero, h) })
}
/// Half of the scales that `n` exponents stand for.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn scales(s: *const u8, n: usize, out: *mut f32) {
    for b in (0..n).step_by(8) { _mm256_storeu_ps(out.add(b), half(_mm_loadl_epi64(s.add(b) as _))); }
}
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn half(e: __m128i) -> __m256 { _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_cvtepu8_epi32(e))), _mm256_set1_ps(0.5)) }

/// y[r] = W[r] . x for rows r0..r1 of an MXFP4 matrix with KB blocks of 32 columns. FP32 accumulation.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv<const KB: usize>(w: *const u8, s: *const u8, x: *const f32, r0: usize, r1: usize, y: *mut f32) {
    let mut sc = [0f32; 128];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [[_mm256_setzero_ps(); 2]; 4];
        for b in (0..KB).step_by(4) {
            for j in 0..4 {
                let q = codes(p.add((b + j) * 16));
                let xp = x.add((b + j) * 32);
                let f = _mm256_broadcast_ss(sc.get_unchecked(b + j));
                let d = _mm256_fmadd_ps(eight::<2>(q), _mm256_loadu_ps(xp.add(16)), _mm256_mul_ps(eight::<0>(q), _mm256_loadu_ps(xp)));
                let e = _mm256_fmadd_ps(eight::<3>(q), _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(eight::<1>(q), _mm256_loadu_ps(xp.add(8))));
                a[j] = [_mm256_fmadd_ps(d, f, a[j][0]), _mm256_fmadd_ps(e, f, a[j][1])];
            }
        }
        *y.add(r) = sum16(add2(add2(a[0], a[1]), add2(a[2], a[3])));
    }
}

/// Decode several tokens routed to the same expert. Decode each block
/// once, then apply it to every input. Unlike the prefill GEMM, these
/// products follow the exact pairwise accumulation order of gemv.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemv_group<const T: usize>(w: *const u8, x: &[*const f32], r0: usize, r1: usize, y: &[*mut f32]) {
    const KB: usize = L / 32;
    debug_assert!(x.len() == T && y.len() == T);
    let s = w.add(W_NIB);
    let mut sc = [0f32; KB];
    for r in r0..r1 {
        let p = w.add(r * KB * 16);
        scales(s.add(r * KB), KB, sc.as_mut_ptr());
        let mut a = [[[_mm256_setzero_ps(); 2]; 4]; T];
        // Consume one accumulator pair per token at a time. Four pairs
        // per token simultaneously would not fit in the AVX2 registers.
        for j in 0..4 {
            for b in (j..KB).step_by(4) {
                let q = codes(p.add(b * 16));
                let (v0, v1, v2, v3) = (eight::<0>(q), eight::<1>(q), eight::<2>(q), eight::<3>(q));
                let f = _mm256_broadcast_ss(sc.get_unchecked(b));
                for t in 0..T {
                    let xp = x.get_unchecked(t).add(b * 32);
                    let d = _mm256_fmadd_ps(v2, _mm256_loadu_ps(xp.add(16)), _mm256_mul_ps(v0, _mm256_loadu_ps(xp)));
                    let e = _mm256_fmadd_ps(v3, _mm256_loadu_ps(xp.add(24)), _mm256_mul_ps(v1, _mm256_loadu_ps(xp.add(8))));
                    a[t][j] = [_mm256_fmadd_ps(d, f, a[t][j][0]), _mm256_fmadd_ps(e, f, a[t][j][1])];
                }
            }
        }
        for t in 0..T {
            let v = a[t];
            *y.get_unchecked(t).add(r) = sum16(add2(add2(v[0], v[1]), add2(v[2], v[3])));
        }
    }
}

/// For every pattern of eight: which of them are set, one after the other.
static PICK: [[u8; 8]; 256] = {
    let mut t = [[0u8; 8]; 256];
    let mut m = 0;
    while m < 256 {
        let (mut i, mut n) = (0, 0);
        while i < 8 { if m >> i & 1 == 1 { t[m][n] = i as u8; n += 1; } i += 1; }
        m += 1;
    }
    t
};
/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W_NIB + W_SCL + q * I * 64);
    let s = e.add(2 * W_NIB + W_SCL + q * I / 32 * ROWS);
    // Every appended index is written before the prefix is read.
    // Avoid zeroing 16 KiB for each piece of the same sparse vector.
    let mut tmp = std::mem::MaybeUninit::<[i32; I + 8]>::uninit();
    let list = tmp.as_mut_ptr().cast::<i32>();
    // Record the end of each scale block while compacting. This avoids
    // rediscovering the block of every nonzero column in the hot loop.
    const { assert!(I <= u16::MAX as usize && I % 32 == 0) };
    let mut ends = [0u16; I / 32];
    let mut n = 0;
    for i in (0..I).step_by(8) {
        let k = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NEQ_UQ>(_mm256_loadu_ps(inter.add(i)), _mm256_setzero_ps())) as usize;
        let at = _mm256_cvtepu8_epi32(_mm_loadl_epi64(PICK[k].as_ptr() as _));
        _mm256_storeu_si256(list.add(n) as _, _mm256_add_epi32(at, _mm256_set1_epi32(i as i32)));
        n += k.count_ones() as usize;
        if i % 32 == 24 { ends[i / 32] = n as u16; }
    }
    let list = std::slice::from_raw_parts(list, n);
    const AHEAD: usize = 24; // columns
    for &c in &list[..n.min(AHEAD)] { _mm_prefetch::<_MM_HINT_T0>(w.add(c as usize * 64) as _); }
    // the bytes of eight rows' scales as pack2 leaves them -> rows 16 j .. + 16, then rows 16 j + 64 .. + 16
    let sort = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15));
    let mut acc = [[[_mm256_setzero_ps(); 2]; 8]; 4];
    let mut i = 0;
    for (b, &end) in ends.iter().enumerate() {
        let first = i;
        i = end as usize;
        if first == i { continue; }
        for k in first..i {
            if k + AHEAD < n { _mm_prefetch::<_MM_HINT_T0>(w.add(list[k + AHEAD] as usize * 64) as _); }
        }
        let to = &mut acc[b & 3];
        // 32 of the 128 rows at a time: their sums stay in registers
        for j in 0..4 {
            let mut a = [_mm256_setzero_ps(); 4];
            for &c in list.get_unchecked(first..i) {
                let q = codes(w.add(c as usize * 64 + j * 16));
                let x = _mm256_broadcast_ss(&*inter.add(c as usize));
                a = [_mm256_fmadd_ps(eight::<0>(q), x, a[0]), _mm256_fmadd_ps(eight::<1>(q), x, a[1]), _mm256_fmadd_ps(eight::<2>(q), x, a[2]), _mm256_fmadd_ps(eight::<3>(q), x, a[3])];
            }
            let v = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(_mm256_loadu_si256(s.add(b * ROWS + j * 32) as _), sort));
            let (v, u) = (_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            to[j] = [_mm256_fmadd_ps(a[0], half(v), to[j][0]), _mm256_fmadd_ps(a[1], half(_mm_unpackhi_epi64(v, v)), to[j][1])];
            to[4 + j] = [_mm256_fmadd_ps(a[2], half(u), to[4 + j][0]), _mm256_fmadd_ps(a[3], half(_mm_unpackhi_epi64(u, u)), to[4 + j][1])];
        }
    }
    for j in 0..8 {
        let v = add2(add2(acc[0][j], acc[1][j]), add2(acc[2][j], acc[3][j]));
        _mm256_storeu_ps(out.add(q * ROWS + j * 16), v[0]);
        _mm256_storeu_ps(out.add(q * ROWS + j * 16 + 8), v[1]);
    }
}

/// The products of R rows with T tokens, `k` columns. Every product is the sum of 64 running sums, as in avx512.rs; they take turns by
/// sixteen, so that three rows and two tokens fit into the 16 registers and every number fetched is used two or three times.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn dots<const R: usize, const T: usize>(w: *const f32, x: &[*const f32], k: usize, r: usize, y: &[*mut f32]) {
    let mut part = [[[[_mm256_setzero_ps(); 2]; T]; R]; 4];
    for (q, part) in part.iter_mut().enumerate() {
        let mut a = [[[_mm256_setzero_ps(); 2]; T]; R];
        for c in (q * 16..k).step_by(64) {
            for h in 0..2 {
                let v: [__m256; R] = std::array::from_fn(|i| _mm256_load_ps(w.add(i * L + c + h * 8)));
                for t in 0..T {
                    let u = _mm256_loadu_ps(x.get_unchecked(t).add(c + h * 8));
                    for i in 0..R { a[i][t][h] = _mm256_fmadd_ps(v[i], u, a[i][t][h]); }
                }
            }
        }
        *part = a;
    }
    for i in 0..R { for t in 0..T { *y.get_unchecked(t).add(r + i) = sum16(add2(add2(part[0][i][t], part[1][i][t]), add2(part[2][i][t], part[3][i][t]))); } }
}
/// Y[t][r] = W[r] . X[t] for several tokens: three weight rows at a time are decoded once into L1.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    const { assert!(KB * 32 == L) };
    #[repr(align(64))]
    struct Rows([f32; 3 * L]);
    let mut buf = Rows([0.0; 3 * L]);
    let rp = buf.0.as_mut_ptr();
    let mut sc = [0f32; 128];
    let mut r = 0;
    while r < rows {
        let nr = if r + 3 <= rows { 3 } else { 1 };
        for i in 0..nr {
            let p = w.add((r + i) * KB * 16);
            scales(s.add((r + i) * KB), KB, sc.as_mut_ptr());
            for b in 0..KB {
                let (q, f, to) = (codes(p.add(b * 16)), _mm256_broadcast_ss(sc.get_unchecked(b)), rp.add(i * L + b * 32));
                _mm256_store_ps(to, _mm256_mul_ps(eight::<0>(q), f));
                _mm256_store_ps(to.add(8), _mm256_mul_ps(eight::<1>(q), f));
                _mm256_store_ps(to.add(16), _mm256_mul_ps(eight::<2>(q), f));
                _mm256_store_ps(to.add(24), _mm256_mul_ps(eight::<3>(q), f));
            }
        }
        let mut t = 0;
        while t < x.len() {
            let nt = (x.len() - t).min(2);
            let (x, y) = (&x[t..], &y[t..]);
            match (nr, nt) { (3, 2) => dots::<3, 2>(rp, x, L, r, y), (3, _) => dots::<3, 1>(rp, x, L, r, y), (_, 2) => dots::<1, 2>(rp, x, L, r, y), _ => dots::<1, 1>(rp, x, L, r, y) }
            t += nt;
        }
        r += nr;
    }
}

#[test]
fn mx4_matches_both_nibbles() {
    for base in (0..256).step_by(16) {
        let bytes: [u8; 16] = std::array::from_fn(|i| (base + i) as u8);
        let got: [f32; 32] = unsafe {
            let q = codes(bytes.as_ptr());
            std::mem::transmute([eight::<0>(q), eight::<1>(q), eight::<2>(q), eight::<3>(q)])
        };
        for (i, &v) in got.iter().enumerate() {
            let code = (bytes[i % 16] >> (4 * (i / 16))) & 15;
            let expected = if code == 8 { 0.0 } else { 2.0 * super::experts::LUT[code as usize] };
            assert_eq!(v.to_bits(), expected.to_bits());
        }
    }
}
