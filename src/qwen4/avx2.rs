// The experts' maths with AVX2, for processors without AVX-512. It does the same sums in the same order as avx512.rs, eight numbers
// at a time instead of sixteen, so the results are the same to the last bit: change both together.
use super::experts::{place, TILE};
use super::iq;
use super::kq::{Matrix, Scales, NL};
use super::nv::UE;
use crate::cpu::sum16;
use crate::gguf::{IQ4_XS, Q5_1, Q5_K, Q6_K, Q8_0};
use std::arch::x86_64::*;

/// x / (1 + e^-x)
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn silu8(x: __m256) -> __m256 {
    let s = |v: f32| _mm256_set1_ps(v);
    // below -87 e^t + 1 is 1 anyway
    let t = _mm256_max_ps(_mm256_min_ps(_mm256_sub_ps(_mm256_setzero_ps(), x), s(88.0)), s(-87.0));
    let n = _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_ps(t, s(std::f32::consts::LOG2_E)));
    let r = _mm256_fnmadd_ps(n, s(-2.121_944_4e-4), _mm256_fnmadd_ps(n, s(0.693_359_4), t));
    let mut p = s(1.0 / 5040.0);
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { p = _mm256_fmadd_ps(p, r, s(c)); }
    let k = _mm256_castsi256_ps(_mm256_slli_epi32::<23>(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)))); // 2^n
    _mm256_div_ps(x, _mm256_add_ps(_mm256_mul_ps(p, k), s(1.0)))
}
/// out = silu(g) * u for `n` values, a multiple of 16.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn glu(g: *const f32, u: *const f32, out: *mut f32, n: usize) {
    for i in (0..n).step_by(8) { _mm256_storeu_ps(out.add(i), _mm256_mul_ps(silu8(_mm256_loadu_ps(g.add(i))), _mm256_loadu_ps(u.add(i)))); }
}
/// Eight weights, not yet scaled.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn eight(p: *const i8) -> __m256 { _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p as _))) }
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn scales(s: *const u16, n: usize, out: *mut f32) { for i in (0..n).step_by(8) { _mm256_storeu_ps(out.add(i), _mm256_cvtph_ps(_mm_loadu_si128(s.add(i) as _))); } }
/// Of 64 numbers the first or second half of every sixteen.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn halves(x: *const f32, h: usize) -> [__m256; 4] { std::array::from_fn(|i| _mm256_loadu_ps(x.add(i * 16 + h * 8))) }

/// 32 rows from row `q` on, times x. Step by step through the tiles, so that memory is read in pieces of 2 KiB.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn rows32<const KB: usize>(w: *const u8, s: *const u8, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let mut a = [[_mm256_setzero_ps(); 2]; 32];
    let mut sc = [0f32; 64];
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        let p = w.add(at * 32) as *const i8;
        if c + 2 < KB { for l in 0..32 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
        scales((s as *const u16).add(at), 64, sc.as_mut_ptr());
        for h in 0..2 {
            let v = halves(x.add(c * 32), h);
            for r in 0..32 {
                let p = p.add(r * 64 + h * 8);
                let d = _mm256_fmadd_ps(eight(p.add(16)), v[1], _mm256_mul_ps(eight(p), v[0]));
                let e = _mm256_fmadd_ps(eight(p.add(48)), v[3], _mm256_mul_ps(eight(p.add(32)), v[2]));
                a[r][h] = _mm256_fmadd_ps(e, _mm256_broadcast_ss(sc.get_unchecked(r * 2 + 1)), _mm256_fmadd_ps(d, _mm256_broadcast_ss(sc.get_unchecked(r * 2)), a[r][h]));
            }
        }
    }
    for r in 0..32 { out[r] = sum16(a[r]); }
}

/// Rows of a piece.
const NR: usize = 16;
#[repr(align(64))]
struct Piece([f32; NR * 64]);
type Sums = [[[__m256; 2]; NR]; 32];
/// Adds the products of a piece of NR rows x 64 columns with every token's 64 numbers from column `c` on.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn meet(piece: &Piece, x: &[*const f32], c: usize, a: &mut Sums) {
    for (t, xt) in x.iter().enumerate() {
        let at = a.get_unchecked_mut(t);
        for h in 0..2 {
            let v = halves(xt.add(c), h);
            for r in 0..NR {
                let rp = piece.0.as_ptr().add(r * 64 + h * 8);
                let d = _mm256_fmadd_ps(_mm256_load_ps(rp.add(16)), v[1], _mm256_mul_ps(_mm256_load_ps(rp), v[0]));
                let e = _mm256_fmadd_ps(_mm256_load_ps(rp.add(48)), v[3], _mm256_mul_ps(_mm256_load_ps(rp.add(32)), v[2]));
                at[r][h] = _mm256_add_ps(at[r][h], _mm256_add_ps(d, e));
            }
        }
    }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of NR rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let mut piece = Piece([0.0; NR * 64]);
    let mut sc = [0f32; 32];
    for q in (0..rows).step_by(NR) {
        let mut a: Sums = [[[_mm256_setzero_ps(); 2]; NR]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            let p = w.add(at * 32) as *const i8;
            if c + 2 < KB { for l in 0..NR { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
            scales((s as *const u16).add(at), NR * 2, sc.as_mut_ptr());
            let pp = piece.0.as_mut_ptr();
            for b in 0..NR * 2 {
                let f = _mm256_broadcast_ss(sc.get_unchecked(b));
                for i in 0..4 { _mm256_store_ps(pp.add(b * 32 + i * 8), _mm256_mul_ps(eight(p.add(b * 32 + i * 8)), f)); }
            }
            meet(&piece, x, c * 32, &mut a);
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..NR { *yt.add(q + r) = sum16(a[t][r]); } }
    }
}

// ---------------------------------------------------------------- 4 to 6 bits, see kq.rs
/// The sums of x over every 16 columns.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn sums(x: *const f32, out: &mut [f32]) { for (i, s) in out.iter_mut().enumerate() { *s = sum16([_mm256_loadu_ps(x.add(i * 16)), _mm256_loadu_ps(x.add(i * 16 + 8))]); } }
/// q of 32 weights as four vectors of f32.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn k_block<const TY: u32>(low: *const u8, ext: *const u32, k: usize) -> [__m256; 4] {
    let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(low.add(k * 16) as _));
    let mut q = _mm256_and_si256(_mm256_srlv_epi64(v, _mm256_setr_epi64x(0, 0, 4, 4)), _mm256_set1_epi8(15));
    let upper = |p: *const u32| _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(p.read_unaligned() as i32), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi8(1));
    if TY == IQ4_XS { q = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(NL.as_ptr() as _)), q); }
    if TY == Q8_0 { // signed: the upper 4 bits lie like the lower ones
        let u = _mm256_broadcastsi128_si256(_mm_loadu_si128((ext as *const u8).add(k * 16) as _));
        q = _mm256_or_si256(q, _mm256_and_si256(_mm256_sllv_epi64(u, _mm256_setr_epi64x(4, 4, 0, 0)), _mm256_set1_epi8(-16)));
        let (a, b) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
        return [a, _mm_unpackhi_epi64(a, a), b, _mm_unpackhi_epi64(b, b)].map(|v| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(v)));
    }
    if TY == Q5_K || TY == Q5_1 { q = _mm256_or_si256(q, _mm256_slli_epi16::<4>(upper(ext.add(k)))); }
    if TY == Q6_K { q = _mm256_or_si256(q, _mm256_or_si256(_mm256_slli_epi16::<4>(upper(ext.add(k * 2))), _mm256_slli_epi16::<5>(upper(ext.add(k * 2 + 1))))); }
    let (a, b) = (_mm256_castsi256_si128(q), _mm256_extracti128_si256::<1>(q));
    [a, _mm_unpackhi_epi64(a, a), b, _mm_unpackhi_epi64(b, b)].map(|v| _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(v)))
}
/// 32 rows from row `q` on, times x. `sums`: the sums of x over every 16 columns.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn k_rows32<const TY: u32, const KB: usize>(m: Matrix<TY>, q: usize, x: *const f32, sums: &[f32], out: &mut [f32; 32]) {
    let mut a = [[_mm256_setzero_ps(); 2]; 32];
    let mut off = [0f32; 32];
    let mut s = Scales::new();
    let ext = m.ext;
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(m.m.add((at + TILE * 2) * 16 + l * 64) as _); } }
        m.scales(q, c, KB, at, 32, &mut s);
        let xp = x.add(c * 32);
        let t = &sums[c * 2..c * 2 + 4];
        let x = |i: usize| _mm256_loadu_ps(xp.add(i * 8));
        let one = |v: &f32| _mm256_broadcast_ss(v);
        for r in 0..32 {
            let (i, j) = (r * 2, r * 2 + 1);
            let u = k_block::<TY>(m.m, ext, at + i);
            let w = k_block::<TY>(m.m, ext, at + j);
            for h in 0..2 {
                if TY == Q6_K {
                    let mut b = _mm256_fmadd_ps(_mm256_mul_ps(u[h], x(h)), one(&s.a[i]), a[r][h]);
                    b = _mm256_fmadd_ps(_mm256_mul_ps(u[2 + h], x(2 + h)), one(&s.b[i]), b);
                    b = _mm256_fmadd_ps(_mm256_mul_ps(w[h], x(4 + h)), one(&s.a[j]), b);
                    a[r][h] = _mm256_fmadd_ps(_mm256_mul_ps(w[2 + h], x(6 + h)), one(&s.b[j]), b);
                } else {
                    let d = _mm256_fmadd_ps(u[2 + h], x(2 + h), _mm256_mul_ps(u[h], x(h)));
                    let e = _mm256_fmadd_ps(w[2 + h], x(6 + h), _mm256_mul_ps(w[h], x(4 + h)));
                    a[r][h] = _mm256_fmadd_ps(e, one(&s.a[j]), _mm256_fmadd_ps(d, one(&s.a[i]), a[r][h]));
                }
            }
            if TY == Q6_K { off[r] += s.la[i] * t[0] + s.lb[i] * t[1] + s.la[j] * t[2] + s.lb[j] * t[3]; }
            else { off[r] += s.la[i] * (t[0] + t[1]) + s.la[j] * (t[2] + t[3]); }
        }
    }
    for r in 0..32 { out[r] = sum16(a[r]) - off[r]; }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of NR rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn k_gemm<const TY: u32, const KB: usize>(m: Matrix<TY>, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let mut piece = Piece([0.0; NR * 64]);
    let mut s = Scales::new();
    let ext = m.ext;
    for q in (0..rows).step_by(NR) {
        let mut a: Sums = [[[_mm256_setzero_ps(); 2]; NR]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { for l in 0..NR / 2 { _mm_prefetch::<_MM_HINT_T0>(m.m.add((at + TILE * 2) * 16 + l * 64) as _); } }
            m.scales(q, c, KB, at, NR, &mut s);
            let pp = piece.0.as_mut_ptr();
            for b in 0..NR * 2 {
                let v = k_block::<TY>(m.m, ext, at + b);
                for i in 0..4 {
                    let (f, l) = if i < 2 { (&s.a[b], &s.la[b]) } else { (&s.b[b], &s.lb[b]) };
                    _mm256_store_ps(pp.add(b * 32 + i * 8), _mm256_fmsub_ps(v[i], _mm256_broadcast_ss(f), _mm256_broadcast_ss(l)));
                }
            }
            meet(&piece, x, c * 32, &mut a);
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..NR { *yt.add(q + r) = sum16(a[t][r]); } }
    }
}

// ---------------------------------------------------------------- NVFP4, see nv.rs
/// 32 weights as four vectors of f32, each times its scale: exact.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn n_block(m: *const u8, sc: *const u8, k: usize) -> [__m256; 4] {
    let v = _mm_loadu_si128(m.add(k * 16) as _);
    let f = _mm_set1_epi8(15);
    let val = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    let (lo, hi) = (_mm_shuffle_epi8(val, _mm_and_si128(v, f)), _mm_shuffle_epi8(val, _mm_and_si128(_mm_srli_epi16::<4>(v), f)));
    let s = |i: usize| _mm256_broadcast_ss(UE.get_unchecked(*sc.add(k * 2 + i) as usize & 127));
    let w = |c: __m128i, s: __m256| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), s);
    [w(lo, s(0)), w(_mm_unpackhi_epi64(lo, lo), s(0)), w(hi, s(1)), w(_mm_unpackhi_epi64(hi, hi), s(1))]
}
/// 32 rows from row `q` on of a matrix of `n` weights, times x.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn n_rows32<const KB: usize>(m: *const u8, n: usize, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let mut a = [[_mm256_setzero_ps(); 2]; 32];
    let sc = m.add(n / 2);
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(m.add((at + TILE * 2) * 16 + l * 64) as _); } }
        let xp = x.add(c * 32);
        let x = |i: usize| _mm256_loadu_ps(xp.add(i * 8));
        for r in 0..32 {
            let u = n_block(m, sc, at + r * 2);
            let w = n_block(m, sc, at + r * 2 + 1);
            for h in 0..2 {
                let d = _mm256_fmadd_ps(u[2 + h], x(2 + h), _mm256_mul_ps(u[h], x(h)));
                let e = _mm256_fmadd_ps(w[2 + h], x(6 + h), _mm256_mul_ps(w[h], x(4 + h)));
                a[r][h] = _mm256_add_ps(a[r][h], _mm256_add_ps(d, e));
            }
        }
    }
    for r in 0..32 { out[r] = sum16(a[r]); }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of NR rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn n_gemm<const KB: usize>(m: *const u8, n: usize, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let mut piece = Piece([0.0; NR * 64]);
    let sc = m.add(n / 2);
    for q in (0..rows).step_by(NR) {
        let mut a: Sums = [[[_mm256_setzero_ps(); 2]; NR]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { for l in 0..NR / 2 { _mm_prefetch::<_MM_HINT_T0>(m.add((at + TILE * 2) * 16 + l * 64) as _); } }
            let pp = piece.0.as_mut_ptr();
            for b in 0..NR * 2 {
                let v = n_block(m, sc, at + b);
                for i in 0..4 { _mm256_store_ps(pp.add(b * 32 + i * 8), v[i]); }
            }
            meet(&piece, x, c * 32, &mut a);
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..NR { *yt.add(q + r) = sum16(a[t][r]); } }
    }
}

// ---------------------------------------------------------------- i-quants, see iq.rs
/// 32 weights as four vectors of f32, each times its scale: exact.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn i_block(m: iq::Matrix, g: &iq::Grids, k: usize, unit: f32) -> [__m256; 4] {
    let (w, s, meta) = m.raw(g, k);
    let w = _mm256_set_epi64x(w[3] as i64, w[2] as i64, w[1] as i64, w[0] as i64);
    // bit i of the signs as byte i: all ones where the weight is negative
    let s = _mm256_shuffle_epi8(_mm256_set1_epi32(s as i32), _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3));
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let s = _mm256_cmpeq_epi8(_mm256_and_si256(s, bit), bit);
    let w = _mm256_sub_epi8(_mm256_xor_si256(w, s), s);
    let (lo, hi) = (_mm256_castsi256_si128(w), _mm256_extracti128_si256::<1>(w));
    let v = |c: __m128i, i: usize| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c)), _mm256_set1_ps(iq::Matrix::scale(meta, i, unit)));
    [v(lo, 0), v(_mm_unpackhi_epi64(lo, lo), 0), v(hi, 1), v(_mm_unpackhi_epi64(hi, hi), 1)]
}
/// The next 64 columns of `rows` rows: indices, signs and scales.
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn i_ahead(m: iq::Matrix, at: usize, rows: usize) {
    for (part, size) in [(0, 8), (iq::sgn_at(m.n), 4), (iq::meta_at(m.n), 2)] {
        for l in 0..rows * 2 * size / 64 { _mm_prefetch::<_MM_HINT_T0>(m.m.add(part + (at + TILE * 2) * size + l * 64) as _); }
    }
}
/// 32 rows from row `q` on, times x.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn i_rows32<const KB: usize>(m: iq::Matrix, q: usize, x: *const f32, out: &mut [f32; 32]) {
    let g = iq::tables();
    let mut a = [[_mm256_setzero_ps(); 2]; 32];
    for c in (0..KB).step_by(2) {
        let at = place(q, c, KB);
        if c + 2 < KB { i_ahead(m, at, 32); }
        let xp = x.add(c * 32);
        let x = |i: usize| _mm256_loadu_ps(xp.add(i * 8));
        for r in 0..32 {
            let unit = m.unit(q + r, c, KB);
            let u = i_block(m, g, at + r * 2, unit);
            let w = i_block(m, g, at + r * 2 + 1, unit);
            for h in 0..2 {
                let d = _mm256_fmadd_ps(u[2 + h], x(2 + h), _mm256_mul_ps(u[h], x(h)));
                let e = _mm256_fmadd_ps(w[2 + h], x(6 + h), _mm256_mul_ps(w[h], x(4 + h)));
                a[r][h] = _mm256_add_ps(a[r][h], _mm256_add_ps(d, e));
            }
        }
    }
    for r in 0..32 { out[r] = sum16(a[r]); }
}
/// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of NR rows x 64 columns is decoded once into L1 and meets all of them.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn i_gemm<const KB: usize>(m: iq::Matrix, x: &[*const f32], rows: usize, y: &[*mut f32]) {
    let mut piece = Piece([0.0; NR * 64]);
    let g = iq::tables();
    for q in (0..rows).step_by(NR) {
        let mut a: Sums = [[[_mm256_setzero_ps(); 2]; NR]; 32];
        for c in (0..KB).step_by(2) {
            let at = place(q, c, KB);
            if c + 2 < KB { i_ahead(m, at, NR); }
            let pp = piece.0.as_mut_ptr();
            for b in 0..NR * 2 {
                let v = i_block(m, g, at + b, m.unit(q + b / 2, c, KB));
                for i in 0..4 { _mm256_store_ps(pp.add(b * 32 + i * 8), v[i]); }
            }
            meet(&piece, x, c * 32, &mut a);
        }
        for (t, yt) in y.iter().enumerate() { for r in 0..NR { *yt.add(q + r) = sum16(a[t][r]); } }
    }
}
