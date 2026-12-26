// The experts' maths with AVX-512. avx2.rs does the same sums in the same order: change both together.
use super::experts::{place, TILE};
use super::iq;
use super::kq::{by16, less, scales_of, Matrix, Scales, FOUR};
use super::nv::UE;
use crate::gguf::{IQ4_XS, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0};
use std::arch::x86_64::*;

/// x / (1 + e^-x)
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn silu16(x: __m512) -> __m512 {
    let s = _mm512_set1_ps;
    let t = _mm512_max_ps(_mm512_min_ps(_mm512_sub_ps(_mm512_setzero_ps(), x), s(88.0)), s(-100.0));
    let n = _mm512_roundscale_ps::<0>(_mm512_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm512_fnmadd_ps(n, s(-2.121_944_4e-4), _mm512_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { p = _mm512_fmadd_ps(p, r, s(c)); }
    _mm512_div_ps(x, _mm512_add_ps(_mm512_scalef_ps(p, n), s(1.0)))
}
/// out = silu(g) * u for `n` values, a multiple of 16.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn glu(g: *const f32, u: *const f32, out: *mut f32, n: usize) {
    for i in (0..n).step_by(16) { _mm512_storeu_ps(out.add(i), _mm512_mul_ps(silu16(_mm512_loadu_ps(g.add(i))), _mm512_loadu_ps(u.add(i)))); }
}
/// Two blocks of 16 weights, not yet scaled.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn block(p: *const i8) -> (__m512, __m512) {
    let w = |p: *const i8| _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(p as _)));
    (w(p), w(p.add(16)))
}
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn scales(s: *const u16, n: usize, out: *mut f32) { for i in (0..n).step_by(16) { _mm512_storeu_ps(out.add(i), _mm512_cvtph_ps(_mm256_loadu_si256(s.add(i) as _))); } }

/// 32 rows from row `q` on, times x. Step by step through the tiles, so that memory is read in pieces of 2 KiB.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn rows32<const KB: usize>(w: *const u8, s: *const u8, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let mut a = [_mm512_setzero_ps(); 32];
    let mut sc = [0f32; 64];
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        let p = w.add(at * 32) as *const i8;
        if c + 2 < KB { for l in 0..32 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
        scales((s as *const u16).add(at), 64, sc.as_mut_ptr());
        let xp = x.add(c * 32);
        let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
        for r in 0..32 {
            let (l0, h0) = block(p.add(r * 64));
            let (l1, h1) = block(p.add(r * 64 + 32));
            let d = _mm512_fmadd_ps(h0, v[1], _mm512_mul_ps(l0, v[0]));
            let e = _mm512_fmadd_ps(h1, v[3], _mm512_mul_ps(l1, v[2]));
            a[r] = _mm512_fmadd_ps(e, _mm512_set1_ps(*sc.get_unchecked(r * 2 + 1)), _mm512_fmadd_ps(d, _mm512_set1_ps(*sc.get_unchecked(r * 2)), a[r]));
        }
    }
    for r in 0..32 { out[r] = _mm512_reduce_add_ps(a[r]); }
}

/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    #[repr(align(64))]
    struct Piece([f32; 16 * 64]);
    let mut piece = Piece([0.0; 16 * 64]);
    let pp = piece.0.as_mut_ptr();
    let mut sc = [0f32; 32];
    for q in (0..rows).step_by(16) {
        let mut a = [[_mm512_setzero_ps(); 16]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            let p = w.add(at * 32) as *const i8;
            if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
            scales((s as *const u16).add(at), 32, sc.as_mut_ptr());
            for b in 0..32 {
                let f = _mm512_set1_ps(*sc.get_unchecked(b));
                let (lo, hi) = block(p.add(b * 32));
                _mm512_store_ps(pp.add(b * 32), _mm512_mul_ps(lo, f));
                _mm512_store_ps(pp.add(b * 32 + 16), _mm512_mul_ps(hi, f));
            }
            for (t, xt) in x.iter().enumerate() {
                let xp = xt.add(c * 32);
                let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
                let at = a.get_unchecked_mut(t);
                for r in 0..16 {
                    let rp = pp.add(r * 64);
                    let d = _mm512_fmadd_ps(_mm512_load_ps(rp.add(16)), v[1], _mm512_mul_ps(_mm512_load_ps(rp), v[0]));
                    let e = _mm512_fmadd_ps(_mm512_load_ps(rp.add(48)), v[3], _mm512_mul_ps(_mm512_load_ps(rp.add(32)), v[2]));
                    at[r] = _mm512_add_ps(at[r], _mm512_add_ps(d, e));
                }
            }
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..16 { *yt.add(q + r) = _mm512_reduce_add_ps(a[t][r]); } }
    }
}

// ---------------------------------------------------------------- 4 to 6 bits, see kq.rs
/// The sums of x over every 16 columns.
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn sums(x: *const f32, out: &mut [f32]) { for (i, s) in out.iter_mut().enumerate() { *s = _mm512_reduce_add_ps(_mm512_loadu_ps(x.add(i * 16))); } }
/// q of 32 weights as two vectors of f32.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn k_block<const TY: u32>(low: *const u8, ext: *const u32, k: usize) -> (__m512, __m512) {
    let v = _mm_loadu_si128(low.add(k * 16) as _);
    if !matches!(TY, Q8_0 | Q5_K | Q5_1 | Q5_0 | Q6_K) { // no upper bits: the look-up uses the lower four
        let (t, v) = (_mm512_loadu_ps(FOUR[(TY == IQ4_XS) as usize].as_ptr()), _mm512_cvtepu8_epi32(v));
        return (_mm512_permutexvar_ps(v, t), _mm512_permutexvar_ps(_mm512_srli_epi32::<4>(v), t));
    }
    let f = _mm_set1_epi8(15);
    let mut q = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16::<4>(v), f), _mm_and_si128(v, f));
    let upper = |p: *const u32| _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(p.read_unaligned() as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi8(1));
    if TY == Q8_0 { // signed: the upper 4 bits lie like the lower ones
        let u = _mm_loadu_si128((ext as *const u8).add(k * 16) as _);
        let f = _mm_set1_epi8(-16);
        let q = _mm256_or_si256(q, _mm256_set_m128i(_mm_and_si128(u, f), _mm_and_si128(_mm_slli_epi16::<4>(u), f)));
        return (_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q))), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256::<1>(q))));
    }
    if TY == Q5_K || TY == Q5_1 || TY == Q5_0 { q = _mm256_or_si256(q, _mm256_slli_epi16::<4>(upper(ext.add(k)))); }
    if TY == Q6_K { q = _mm256_or_si256(q, _mm256_or_si256(_mm256_slli_epi16::<4>(upper(ext.add(k * 2))), _mm256_slli_epi16::<5>(upper(ext.add(k * 2 + 1))))); }
    (_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_castsi256_si128(q))), _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm256_extracti128_si256::<1>(q))))
}
/// 32 rows from row `q` on, times x. `sums`: the sums of x over every 16 columns.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn k_rows32<const TY: u32, const KB: usize>(m: Matrix<TY>, q: usize, x: *const f32, sums: &[f32], out: &mut [f32; 32]) {
    let mut a = [_mm512_setzero_ps(); 32];
    let mut off = [0f32; 32];
    let mut s = Scales::new();
    let ext = m.ext;
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(m.m.add((at + TILE * 2) * 16 + l * 64) as _); } }
        scales_of(&m, q, c, KB, at, 32, &mut s);
        let xp = x.add(c * 32);
        let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
        let t = &sums[c * 2..c * 2 + 4];
        for r in 0..32 {
            let (i, j) = (r * 2, r * 2 + 1);
            let (l0, h0) = k_block::<TY>(m.m, ext, at + i);
            let (l1, h1) = k_block::<TY>(m.m, ext, at + j);
            if by16(TY) {
                a[r] = _mm512_fmadd_ps(_mm512_mul_ps(l0, v[0]), _mm512_set1_ps(s.a[i]), a[r]);
                a[r] = _mm512_fmadd_ps(_mm512_mul_ps(h0, v[1]), _mm512_set1_ps(s.b[i]), a[r]);
                a[r] = _mm512_fmadd_ps(_mm512_mul_ps(l1, v[2]), _mm512_set1_ps(s.a[j]), a[r]);
                a[r] = _mm512_fmadd_ps(_mm512_mul_ps(h1, v[3]), _mm512_set1_ps(s.b[j]), a[r]);
            } else {
                let d = _mm512_fmadd_ps(h0, v[1], _mm512_mul_ps(l0, v[0]));
                let e = _mm512_fmadd_ps(h1, v[3], _mm512_mul_ps(l1, v[2]));
                a[r] = _mm512_fmadd_ps(e, _mm512_set1_ps(s.a[j]), _mm512_fmadd_ps(d, _mm512_set1_ps(s.a[i]), a[r]));
            }
        }
        less::<TY>(&s, t, &mut off);
    }
    for r in 0..32 { out[r] = _mm512_reduce_add_ps(a[r]) - off[r]; }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn k_gemm<const TY: u32, const KB: usize>(m: Matrix<TY>, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    #[repr(align(64))]
    struct Piece([f32; 16 * 64]);
    let mut piece = Piece([0.0; 16 * 64]);
    let pp = piece.0.as_mut_ptr();
    let mut s = Scales::new();
    let ext = m.ext;
    for q in (0..rows).step_by(16) {
        let mut a = [[_mm512_setzero_ps(); 16]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { for l in 0..8 { _mm_prefetch::<_MM_HINT_T0>(m.m.add((at + TILE * 2) * 16 + l * 64) as _); } }
            scales_of(&m, q, c, KB, at, 16, &mut s);
            for b in 0..32 {
                let (lo, hi) = k_block::<TY>(m.m, ext, at + b);
                _mm512_store_ps(pp.add(b * 32), _mm512_fmsub_ps(lo, _mm512_set1_ps(s.a[b]), _mm512_set1_ps(s.la[b])));
                _mm512_store_ps(pp.add(b * 32 + 16), _mm512_fmsub_ps(hi, _mm512_set1_ps(s.b[b]), _mm512_set1_ps(s.lb[b])));
            }
            for (t, xt) in x.iter().enumerate() {
                let xp = xt.add(c * 32);
                let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
                let at = a.get_unchecked_mut(t);
                for r in 0..16 {
                    let rp = pp.add(r * 64);
                    let d = _mm512_fmadd_ps(_mm512_load_ps(rp.add(16)), v[1], _mm512_mul_ps(_mm512_load_ps(rp), v[0]));
                    let e = _mm512_fmadd_ps(_mm512_load_ps(rp.add(48)), v[3], _mm512_mul_ps(_mm512_load_ps(rp.add(32)), v[2]));
                    at[r] = _mm512_add_ps(at[r], _mm512_add_ps(d, e));
                }
            }
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..16 { *yt.add(q + r) = _mm512_reduce_add_ps(a[t][r]); } }
    }
}

// ---------------------------------------------------------------- NVFP4, see nv.rs
/// 32 weights as two vectors of f32, each times its scale: exact.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn n_block(m: *const u8, sc: *const u8, k: usize) -> (__m512, __m512) {
    let v = _mm_loadu_si128(m.add(k * 16) as _);
    let f = _mm_set1_epi8(15);
    let val = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let w = |c: __m128i| _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(val, c)));
    let s = |i: usize| _mm512_set1_ps(*UE.get_unchecked(*sc.add(k * 2 + i) as usize & 127));
    (_mm512_mul_ps(w(_mm_and_si128(v, f)), s(0)), _mm512_mul_ps(w(_mm_and_si128(_mm_srli_epi16::<4>(v), f)), s(1)))
}
/// 32 rows from row `q` on of a matrix of `n` weights, times x.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn n_rows32<const KB: usize>(m: *const u8, n: usize, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let mut a = [_mm512_setzero_ps(); 32];
    let sc = m.add(n / 2);
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(m.add((at + TILE * 2) * 16 + l * 64) as _); } }
        let xp = x.add(c * 32);
        let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
        for r in 0..32 {
            let (l0, h0) = n_block(m, sc, at + r * 2);
            let (l1, h1) = n_block(m, sc, at + r * 2 + 1);
            let d = _mm512_fmadd_ps(h0, v[1], _mm512_mul_ps(l0, v[0]));
            let e = _mm512_fmadd_ps(h1, v[3], _mm512_mul_ps(l1, v[2]));
            a[r] = _mm512_add_ps(a[r], _mm512_add_ps(d, e));
        }
    }
    for r in 0..32 { out[r] = _mm512_reduce_add_ps(a[r]); }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn n_gemm<const KB: usize>(m: *const u8, n: usize, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    #[repr(align(64))]
    struct Piece([f32; 16 * 64]);
    let mut piece = Piece([0.0; 16 * 64]);
    let pp = piece.0.as_mut_ptr();
    let sc = m.add(n / 2);
    for q in (0..rows).step_by(16) {
        let mut a = [[_mm512_setzero_ps(); 16]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { for l in 0..8 { _mm_prefetch::<_MM_HINT_T0>(m.add((at + TILE * 2) * 16 + l * 64) as _); } }
            for b in 0..32 {
                let (lo, hi) = n_block(m, sc, at + b);
                _mm512_store_ps(pp.add(b * 32), lo);
                _mm512_store_ps(pp.add(b * 32 + 16), hi);
            }
            for (t, xt) in x.iter().enumerate() {
                let xp = xt.add(c * 32);
                let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
                let at = a.get_unchecked_mut(t);
                for r in 0..16 {
                    let rp = pp.add(r * 64);
                    let d = _mm512_fmadd_ps(_mm512_load_ps(rp.add(16)), v[1], _mm512_mul_ps(_mm512_load_ps(rp), v[0]));
                    let e = _mm512_fmadd_ps(_mm512_load_ps(rp.add(48)), v[3], _mm512_mul_ps(_mm512_load_ps(rp.add(32)), v[2]));
                    at[r] = _mm512_add_ps(at[r], _mm512_add_ps(d, e));
                }
            }
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..16 { *yt.add(q + r) = _mm512_reduce_add_ps(a[t][r]); } }
    }
}

// ---------------------------------------------------------------- i-quants, see iq.rs
/// 32 weights as two vectors of f32, each times its scale: exact.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn i_block(m: iq::Matrix, g: &iq::Grids, k: usize, unit: f32) -> (__m512, __m512) {
    let (w, s, meta) = m.raw(g, k);
    let w = _mm256_set_epi64x(w[3] as i64, w[2] as i64, w[1] as i64, w[0] as i64);
    let w = _mm256_mask_sub_epi8(w, s, _mm256_setzero_si256(), w);
    let v = |c: __m128i, i: usize| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(c)), _mm512_set1_ps(iq::Matrix::scale(meta, i, unit)));
    (v(_mm256_castsi256_si128(w), 0), v(_mm256_extracti128_si256::<1>(w), 1))
}
/// The next 64 columns of `rows` rows: indices, signs and scales.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
unsafe fn i_ahead(m: iq::Matrix, at: usize, rows: usize) {
    for (part, size) in [(0, 8), (iq::sgn_at(m.n), 4), (iq::meta_at(m.n), 2)] {
        for l in 0..rows * 2 * size / 64 { _mm_prefetch::<_MM_HINT_T0>(m.m.add(part + (at + TILE * 2) * size + l * 64) as _); }
    }
}
/// 32 rows from row `q` on, times x.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn i_rows32<const KB: usize>(m: iq::Matrix, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let g = iq::tables();
    let mut a = [_mm512_setzero_ps(); 32];
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        if c + 2 < KB { i_ahead(m, at, 32); }
        let xp = x.add(c * 32);
        let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
        for r in 0..32 {
            let unit = m.unit(q + r, c, KB);
            let (l0, h0) = i_block(m, g, at + r * 2, unit);
            let (l1, h1) = i_block(m, g, at + r * 2 + 1, unit);
            let d = _mm512_fmadd_ps(h0, v[1], _mm512_mul_ps(l0, v[0]));
            let e = _mm512_fmadd_ps(h1, v[3], _mm512_mul_ps(l1, v[2]));
            a[r] = _mm512_add_ps(a[r], _mm512_add_ps(d, e));
        }
    }
    for r in 0..32 { out[r] = _mm512_reduce_add_ps(a[r]); }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
pub unsafe fn i_gemm<const KB: usize>(m: iq::Matrix, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    #[repr(align(64))]
    struct Piece([f32; 16 * 64]);
    let mut piece = Piece([0.0; 16 * 64]);
    let pp = piece.0.as_mut_ptr();
    let g = iq::tables();
    for q in (0..rows).step_by(16) {
        let mut a = [[_mm512_setzero_ps(); 16]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { i_ahead(m, at, 16); }
            for b in 0..32 {
                let (lo, hi) = i_block(m, g, at + b, m.unit(q + b / 2, c, KB));
                _mm512_store_ps(pp.add(b * 32), lo);
                _mm512_store_ps(pp.add(b * 32 + 16), hi);
            }
            for (t, xt) in x.iter().enumerate() {
                let xp = xt.add(c * 32);
                let v = [_mm512_loadu_ps(xp), _mm512_loadu_ps(xp.add(16)), _mm512_loadu_ps(xp.add(32)), _mm512_loadu_ps(xp.add(48))];
                let at = a.get_unchecked_mut(t);
                for r in 0..16 {
                    let rp = pp.add(r * 64);
                    let d = _mm512_fmadd_ps(_mm512_load_ps(rp.add(16)), v[1], _mm512_mul_ps(_mm512_load_ps(rp), v[0]));
                    let e = _mm512_fmadd_ps(_mm512_load_ps(rp.add(48)), v[3], _mm512_mul_ps(_mm512_load_ps(rp.add(32)), v[2]));
                    at[r] = _mm512_add_ps(at[r], _mm512_add_ps(d, e));
                }
            }
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..16 { *yt.add(q + r) = _mm512_reduce_add_ps(a[t][r]); } }
    }
}
