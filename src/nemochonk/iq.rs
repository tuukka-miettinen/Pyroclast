// Rows of an expert in i-quants times a vector, with AVX2 on every processor, FP32 sums. The numbers of the file lie as muse/mixed.rs sorts
// them, row after row: A with the indices into a codebook (IQ2_*: 4 bytes of them, then 4 of signs), B with the signs of IQ3_* or the upper
// bits of IQ1's indices, C with scales, S with the f16 of 256 weights. Nothing is rounded: a weight is its entry's number times a scale, which
// comes in after the sum over the 16 or 32 weights that share it.
//
// An expert is its two matrices, one after the other, wherever it lies: at most 4% more than in the file. No column of the second can be
// skipped as in MXFP4, because an index stands for 4 or 8 of them. The kernels are in kernels/iqn.h.
use super::experts::{I, L, PIECES, ROWS};
use super::{avx2, avx512};
use crate::cpu::{sum16, wide};
use crate::gguf::{IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS};
use crate::muse::mixed;
use crate::qwen4::grids::{M_AT, S_AT, X3_AT, XS_AT};
use crate::qwen4::iq;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Weights per matrix of an expert.
pub const N: usize = I * L;
pub const FORMS: [u32; 7] = [IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S];
/// An i-quant's number in a kind is this much more than in GGUF files: IQ3_S is one of any.rs' formats too, and lies in another way there.
const HERE: usize = 32;
/// The number of an expert whose matrices have these formats, 6 bits each, as in any.rs. IQ1_S is turned into IQ1_M.
pub fn kind(t: [u32; 2]) -> Option<usize> { let of = |t| mixed::kernel_format(t) as usize + HERE; t.iter().all(|t| FORMS.contains(t)).then(|| of(t[0]) | of(t[1]) << 6) }
/// Whether a kind is one of these. All numbers of any.rs are below.
pub const fn is(kind: usize) -> bool { kind & 63 >= HERE + IQ2_XXS as usize }
pub const fn types(kind: usize) -> [u32; 2] { [((kind & 63) - HERE) as u32, ((kind >> 6) - HERE) as u32] }
/// Where the second matrix begins, and the bytes of an expert.
pub fn second_at(kind: usize) -> usize { mixed::size(types(kind)[0], N) }
pub fn used(kind: usize) -> usize { second_at(kind) + mixed::size(types(kind)[1], N) }
/// A matrix of an expert as the file has it, to its place.
pub unsafe fn pack(ty: u32, file: &[u8], to: *mut u8) { mixed::words(ty, file, 0, I, L, to) }
unsafe fn halves(e: *const u8, kind: usize) -> [(u32, Matrix); 2] { let t = types(kind); [(t[0], Matrix::new(t[0], e, N)), (t[1], Matrix::new(t[1], e.add(second_at(kind)), N))] }
unsafe fn activate(y: *mut f32, n: usize) { if wide() { avx512::act(y, n) } else { avx2::act(y, n) } }
/// Rows r0..r1 of the first matrix times each x, activation included.
pub unsafe fn first(e: *const u8, kind: usize, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    let to: Vec<*mut f32> = mid.iter().map(|m| m.add(r0)).collect();
    let [(ty, m), _] = halves(e, kind);
    few(ty, m, L, r0, r1, x, &to);
    for m in to { activate(m, r1 - r0); }
}
/// Piece `q` of the second one: rows q * 128 .. + 128.
pub unsafe fn second(e: *const u8, kind: usize, mid: &[*const f32], q: usize, out: &[*mut f32]) {
    debug_assert!(q < PIECES);
    let to: Vec<*mut f32> = out.iter().map(|o| o.add(q * ROWS)).collect();
    let [_, (ty, m)] = halves(e, kind);
    few(ty, m, I, q * ROWS, (q + 1) * ROWS, mid, &to);
}
/// One whole expert for many tokens.
pub unsafe fn expert(e: *const u8, kind: usize, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    let [(t1, w1), (t2, w2)] = halves(e, kind);
    many(t1, w1, L, 0, I, lat, &mid);
    for m in &mid { activate(*m, I); }
    many(t2, w2, I, 0, L, &mid.iter().map(|&m| m as _).collect::<Vec<*const f32>>(), out);
}

/// `four`: entries for 4 weights, IQ3_S's 512, then IQ3_XXS's 256. `eight`: for 8 weights, IQ2_XXS's 256, then IQ2_XS's 512. As bytes, so that
/// they fit into the first-level cache: `small`, IQ2_S's 1024, and `one`, IQ1's 4096, which have their signs.
/// `sign`: for a byte with the signs of 8 weights the bits to turn over; `seven`: the same where the last one follows from the others.
#[repr(C, align(64))]
struct Tables { four: [[f32; 4]; 768], eight: [[f32; 8]; 768], sign: [[u32; 8]; 256], seven: [[u32; 8]; 256], small: [u64; 1024], one: [u64; 4096] }
fn tables() -> &'static Tables {
    static T: OnceLock<Box<Tables>> = OnceLock::new();
    T.get_or_init(|| {
        let g = iq::tables();
        // mixed.rs has the signs of weights 2k at bit 15 - k and of 2k + 1 at bit 31 - k; `open` puts the four of each kind side by side
        let bit = |m: usize, i: usize| (m >> (3 - i / 2 + i % 2 * 4) & 1) as u32;
        Box::new(Tables {
            four: std::array::from_fn(|e| std::array::from_fn(|i| (g.four[e] >> (8 * i)) as u8 as f32)),
            eight: std::array::from_fn(|e| std::array::from_fn(|i| (g.eight[e] >> (8 * i)) as u8 as f32)),
            sign: std::array::from_fn(|m| std::array::from_fn(|i| bit(m, i) << 31)),
            seven: std::array::from_fn(|m| std::array::from_fn(|i| if i < 7 { bit(m, i) << 31 } else { (0..7).map(|i| bit(m, i)).sum::<u32>() << 31 })),
            small: std::array::from_fn(|e| g.eight[S_AT + e]),
            one: std::array::from_fn(|e| g.eight[M_AT + e]),
        })
    })
}

/// A matrix of `n` weights in RAM.
#[derive(Clone, Copy)]
pub struct Matrix { a: *const u8, b: *const u8, c: *const u8, s: *const u8 }
impl Matrix { pub unsafe fn new(ty: u32, p: *const u8, n: usize) -> Matrix { let at = mixed::places(ty, n); Matrix { a: p, b: p.add(at[1]), c: p.add(at[2]), s: p.add(at[3]) } } }

/// 256 weights: entries (one per 4 weights with IQ3_*, else per 8), a byte of signs per 8 weights, a scale per 16.
#[repr(C, align(64))]
struct Open { idx: [u16; 64], sgn: [u8; 32], sc: [f32; 16] }
const EMPTY: Open = Open { idx: [0; 64], sgn: [0; 32], sc: [0.0; 16] };
const fn fours(ty: u32) -> bool { ty == IQ3_S || ty == IQ3_XXS }
/// Do the two halves of 32 weights have scales of their own?
const fn two(ty: u32) -> bool { ty == IQ2_S || ty == IQ2_XS || ty == IQ1_M }
/// Block `b` of 256 weights.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn open<const TY: u32>(m: Matrix, b: usize, o: &mut Open) {
    let d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128((m.s.add(b * 2) as *const u16).read_unaligned() as i32)), _mm_set_ss(if TY == IQ3_S { 1.0 } else if TY == IQ3_XXS { 0.25 } else { 0.125 })));
    let scales = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(s), _mm256_set1_epi32(1))), d);
    let (ip, sp, low) = (o.idx.as_mut_ptr(), o.sc.as_mut_ptr(), _mm_set1_epi8(15));
    // eight scales, one per 32 weights, or sixteen
    let each = |s: __m256i| {
        let s = scales(s);
        _mm256_store_ps(sp, _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3)));
        _mm256_store_ps(sp.add(8), _mm256_permutevar8x32_ps(s, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7)));
    };
    let halves = |s: __m128i| { _mm256_store_ps(sp, scales(_mm256_cvtepu8_epi32(s))); _mm256_store_ps(sp.add(8), scales(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(s)))); };
    let nibbles = |v: __m128i| _mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
    if TY == IQ1_M {
        let v = _mm_loadu_si128(m.b.add(b * 16) as _);
        let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
        let entry = |at: usize, more: __m128i| _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 32 + at) as _)), _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(more)));
        _mm256_store_si256(ip as _, entry(0, _mm_unpacklo_epi8(l, h)));
        _mm256_store_si256(ip.add(16) as _, entry(16, _mm_unpackhi_epi8(l, h)));
        let (c, three) = (_mm_loadl_epi64(m.c.add(b * 8) as _), _mm_set1_epi8(7));
        halves(_mm_unpacklo_epi8(_mm_and_si128(c, three), _mm_and_si128(_mm_srli_epi16::<3>(c), three)));
        return;
    }
    let (idx, s) = if const { fours(TY) } { (_mm256_setzero_si256(), _mm256_loadu_si256(m.b.add(b * 32) as _)) } else {
        let (u, v) = (_mm256_loadu_ps(m.a.add(b * 64) as _), _mm256_loadu_ps(m.a.add(b * 64 + 32) as _));
        let sort = |x: __m256| _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(x));
        (sort(_mm256_shuffle_ps::<0b10001000>(u, v)), sort(_mm256_shuffle_ps::<0b11011101>(u, v)))
    };
    // half a byte of each half of a word to every byte, the first weights' first
    let spread = |v: __m256i| { let v = _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32::<8>(v)), _mm256_set1_epi32(0x00FF00FF)); _mm256_and_si256(_mm256_or_si256(v, _mm256_slli_epi32::<4>(v)), _mm256_set1_epi8(15)) };
    let y = _mm256_or_si256(spread(_mm256_and_si256(s, _mm256_set1_epi32(0xFFFF))), _mm256_slli_epi32::<4>(spread(_mm256_srli_epi32::<16>(s))));
    let y = _mm256_shuffle_epi8(y, _mm256_broadcastsi128_si256(_mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12)));
    _mm256_storeu_si256(o.sgn.as_mut_ptr() as _, y);
    // what lies in the place of every eighth sign: bits 16, 20, 24, 28
    let spare = |s: __m256i| _mm256_and_si256(_mm256_srli_epi32::<12>(_mm256_mullo_epi32(_mm256_and_si256(_mm256_srli_epi32::<16>(s), _mm256_set1_epi32(0x1111)), _mm256_set1_epi32(0x1248))), _mm256_set1_epi32(15));
    match TY {
        IQ3_S => {
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            let ninth = _mm256_broadcastsi128_si256(_mm_shuffle_epi8(c, _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15)));
            let bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, -32768);
            let put = |i: usize, h: __m256i| {
                let on = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(h, bit), bit), _mm256_set1_epi16(256));
                _mm256_store_si256(ip.add(i * 16) as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 64 + i * 16) as _)), on));
            };
            let of = |at: i8| _mm256_shuffle_epi8(ninth, _mm256_setr_epi8(at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1, at, at + 1));
            put(0, of(0)); put(1, of(2)); put(2, of(4)); put(3, of(6));
            each(_mm256_cvtepu8_epi32(_mm256_castsi256_si128(_mm256_permute4x64_epi64::<1>(ninth))));
        }
        IQ3_XXS => {
            for i in 0..4 { _mm256_store_si256(ip.add(i * 16) as _, _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(m.a.add(b * 64 + i * 16) as _)), _mm256_set1_epi16(X3_AT as i16))); }
            each(spare(s));
        }
        IQ2_XXS => {
            _mm256_store_si256(ip as _, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(idx)));
            _mm256_store_si256(ip.add(16) as _, _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(idx)));
            each(spare(s));
        }
        IQ2_XS => { // the ninth bits lie in the spare places, which `spread` has brought to bit 4 of each byte
            let ninth = |h: __m128i| _mm256_and_si256(_mm256_slli_epi16::<4>(_mm256_cvtepu8_epi16(h)), _mm256_set1_epi16(256));
            let put = |i: usize, q: __m128i, h: __m128i| _mm256_store_si256(ip.add(i * 16) as _, _mm256_add_epi16(_mm256_or_si256(_mm256_cvtepu8_epi16(q), ninth(h)), _mm256_set1_epi16(XS_AT as i16)));
            put(0, _mm256_castsi256_si128(idx), _mm256_castsi256_si128(y));
            put(1, _mm256_extracti128_si256::<1>(idx), _mm256_extracti128_si256::<1>(y));
            halves(nibbles(_mm_loadl_epi64(m.c.add(b * 8) as _)));
        }
        _ => {
            let c = _mm_loadu_si128(m.c.add(b * 16) as _);
            // byte c of the upper bits goes to the four indices of its 32 weights, shifted there by a product
            let high = |v: __m128i| _mm256_and_si256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(v), _mm256_setr_epi16(256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4, 256, 64, 16, 4)), _mm256_set1_epi16(0x300));
            let four = |at: i8| _mm_shuffle_epi8(c, _mm_add_epi8(_mm_setr_epi8(0, 0, 0, 0, 2, 2, 2, 2, 4, 4, 4, 4, 6, 6, 6, 6), _mm_set1_epi8(at)));
            _mm256_store_si256(ip as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(idx)), high(four(0))));
            _mm256_store_si256(ip.add(16) as _, _mm256_or_si256(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(idx)), high(four(8))));
            halves(nibbles(_mm_shuffle_epi8(c, _mm_setr_epi8(1, 3, 5, 7, 9, 11, 13, 15, -1, -1, -1, -1, -1, -1, -1, -1))));
        }
    }
}
/// For the compiler: what was stored is read from memory. Left alone, it replaces the cheap loads of single indices by twice as many shuffles.
#[inline(always)]
unsafe fn keep(o: &mut Open) { std::arch::asm!("/* {0} */", in(reg) o as *mut Open, options(nostack, preserves_flags)); }
/// Weights 8l .. 8l + 7 of an opened block, without their scale.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn eight<const TY: u32>(o: &Open, t: &Tables, l: usize) -> __m256 {
    let bytes = |e: &u64| _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(e as *const u64 as _)));
    if TY == IQ1_M { return bytes(t.one.get_unchecked(*o.idx.get_unchecked(l) as usize)); }
    let minus = if TY == IQ3_S || TY == IQ2_S { &t.sign } else { &t.seven }.get_unchecked(*o.sgn.get_unchecked(l) as usize).as_ptr() as *const f32;
    let size = if const { fours(TY) } {
        let e = |j: usize| t.four.get_unchecked(*o.idx.get_unchecked(l * 2 + j) as usize).as_ptr();
        _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(_mm_load_ps(e(0))), _mm_load_ps(e(1)))
    } else if TY == IQ2_S { bytes(t.small.get_unchecked(*o.idx.get_unchecked(l) as usize)) } else { _mm256_load_ps(t.eight.get_unchecked(*o.idx.get_unchecked(l) as usize).as_ptr()) };
    _mm256_xor_ps(size, _mm256_load_ps(minus))
}
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn total(a: [__m256; 2]) -> f32 { sum16(a) }

/// Rows `r0..r1` of a matrix with `kb` times 256 columns, times T vectors; the results begin with row r0. With any T the bits are the same.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn rows<const TY: u32, const T: usize>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    let (t, mut o) = (tables(), EMPTY);
    let mut at = r0 * kb;
    for r in 0..r1 - r0 {
        let mut a = [[_mm256_setzero_ps(); 2]; T];
        for b in 0..kb {
            for d in [512, 576] { _mm_prefetch::<_MM_HINT_T0>(m.a.wrapping_add(at * if TY == IQ1_M { 32 } else { 64 } + d) as _); }
            if const { fours(TY) } { _mm_prefetch::<_MM_HINT_T0>(m.b.wrapping_add(at * 32 + 256) as _); }
            open::<TY>(m, at, &mut o);
            keep(&mut o);
            at += 1;
            for c in 0..8 {
                let mut d = [[_mm256_setzero_ps(); 2]; T];
                let w = [eight::<TY>(&o, t, c * 4), eight::<TY>(&o, t, c * 4 + 1), eight::<TY>(&o, t, c * 4 + 2), eight::<TY>(&o, t, c * 4 + 3)];
                for i in 0..T {
                    let xp = x.get_unchecked(i).add(b * 256 + c * 32);
                    let v = |l: usize| _mm256_loadu_ps(xp.add(l * 8));
                    d[i] = [_mm256_fmadd_ps(w[1], v(1), _mm256_mul_ps(w[0], v(0))), _mm256_fmadd_ps(w[3], v(3), _mm256_mul_ps(w[2], v(2)))];
                }
                let s0 = _mm256_broadcast_ss(o.sc.get_unchecked(c * 2));
                let s1 = if const { two(TY) } { _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + 1)) } else { s0 };
                for i in 0..T { a[i] = [_mm256_fmadd_ps(d[i][0], s0, a[i][0]), _mm256_fmadd_ps(d[i][1], s1, a[i][1])]; }
            }
        }
        for i in 0..T { *y.get_unchecked(i).add(r) = total(a[i]); }
    }
}
/// R rows of 256 unpacked weights at `w` times T vectors at x + `col`, added to sums[token][row].
#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn meet<const R: usize, const T: usize>(w: *const f32, x: *const *const f32, col: usize, sums: *mut __m256, stride: usize) {
    let mut a: [[__m256; R]; T] = std::array::from_fn(|t| std::array::from_fn(|r| _mm256_load_ps(sums.add(t * stride + r) as _)));
    let xs: [*const f32; T] = std::array::from_fn(|t| (*x.add(t)).add(col));
    for k in (0..256).step_by(8) {
        let v: [__m256; R] = std::array::from_fn(|r| _mm256_load_ps(w.add(r * 256 + k)));
        for t in 0..T { let q = _mm256_loadu_ps(xs[t].add(k)); for r in 0..R { a[t][r] = _mm256_fmadd_ps(v[r], q, a[t][r]); } }
    }
    for t in 0..T { for r in 0..R { _mm256_store_ps(sums.add(t * stride + r) as _, a[t][r]); } }
}
/// The same as `rows` for many vectors, for prompts: other last bits, because it adds in another order.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn gemm<const TY: u32>(m: Matrix, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    const Q: usize = 6;
    #[repr(align(64))]
    struct Piece([f32; Q * 256]);
    let (t, mut o, mut piece) = (tables(), EMPTY, Piece([0.0; Q * 256]));
    let (w, n) = (piece.0.as_mut_ptr(), x.len());
    let mut sums = vec![_mm256_setzero_ps(); n * Q];
    for q in (r0..r1).step_by(Q) {
        let have = Q.min(r1 - q); // rows past the last are whatever was there and go nowhere
        sums.fill(_mm256_setzero_ps());
        for b in 0..kb {
            for r in 0..have {
                open::<TY>(m, (q + r) * kb + b, &mut o);
                keep(&mut o);
                for l in 0..32 { _mm256_store_ps(w.add(r * 256 + l * 8), _mm256_mul_ps(eight::<TY>(&o, t, l), _mm256_broadcast_ss(o.sc.get_unchecked(l / 2)))); }
            }
            for part in 0..have.div_ceil(3) {
                let (w, s) = (w.add(part * 3 * 256), sums.as_mut_ptr().add(part * 3));
                for i in (0..n / 4 * 4).step_by(4) { meet::<3, 4>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
                for i in n / 4 * 4..n { meet::<3, 1>(w, x.as_ptr().add(i), b * 256, s.add(i * Q), Q); }
            }
        }
        for (i, y) in y.iter().enumerate() { for r in 0..have { *y.add(q - r0 + r) = total([sums[i * Q + r], _mm256_setzero_ps()]); } }
    }
}

macro_rules! by_type { ($ty:expr, $f:ident $(, $t:literal)? ( $($a:expr),* )) => { match $ty { IQ1_M => $f::<IQ1_M $(, $t)?>($($a),*), IQ2_XXS => $f::<IQ2_XXS $(, $t)?>($($a),*), IQ2_XS => $f::<IQ2_XS $(, $t)?>($($a),*), IQ2_S => $f::<IQ2_S $(, $t)?>($($a),*),
    IQ3_XXS => $f::<IQ3_XXS $(, $t)?>($($a),*), IQ3_S => $f::<IQ3_S $(, $t)?>($($a),*), _ => unreachable!("type {} is not read here", $ty) } } }
/// Rows of a matrix of type `ty` (IQ1_S counts as IQ1_M) with `k` columns times each x, a few tokens at a time. A token's bits do not depend on the others.
pub unsafe fn few(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    for (x, y) in x.chunks(4).zip(y.chunks(4)) {
        match x.len() { 1 => by_type!(ty, rows, 1(m, k / 256, r0, r1, x, y)), 2 => by_type!(ty, rows, 2(m, k / 256, r0, r1, x, y)), 3 => by_type!(ty, rows, 3(m, k / 256, r0, r1, x, y)), _ => by_type!(ty, rows, 4(m, k / 256, r0, r1, x, y)) }
    }
}
pub unsafe fn many(ty: u32, m: Matrix, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) { by_type!(ty, gemm(m, k / 256, r0, r1, x, y)) }

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::deepseek::raw::tests::dice;
    /// An expert of random weights in i-quants, and its two matrices, row after row.
    pub fn made_up_expert(k: usize, next: &mut impl FnMut() -> u32) -> (Vec<u8>, [Vec<f64>; 2]) {
        let (mut e, mut w) = (vec![0u8; used(k) + 4096], [vec![], vec![]]);
        for (i, (ty, at)) in [(types(k)[0], 0), (types(k)[1], second_at(k))].into_iter().enumerate() {
            let file: Vec<u8> = (0..N / 256).flat_map(|_| mixed::made_up(ty, next)).collect();
            w[i] = file.chunks_exact(mixed::bytes(ty)).flat_map(|b| mixed::weights(ty, b)).collect();
            unsafe { pack(ty, &file, e.as_mut_ptr().add(at)) };
        }
        (e, w)
    }
    #[test] fn i_quants_against_the_formula() {
        let mut next = dice(4);
        for (up, down) in [(IQ3_S, IQ3_XXS), (IQ3_XXS, IQ2_S), (IQ2_XXS, IQ3_S), (IQ2_S, IQ2_XS), (IQ2_XS, IQ1_M), (IQ1_M, IQ2_XXS), (IQ1_S, IQ3_S)] {
            let k = kind([up, down]).unwrap();
            let (b, [w1, w2]) = made_up_expert(k, &mut next);
            let e = b.as_ptr();
            assert!(is(k) && k < 4096);
            let xs: Vec<Vec<f32>> = (0..9).map(|_| (0..L).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * 20.0).collect()).collect();
            let from: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut out = vec![vec![0f32; L]; 9];
            unsafe { expert(e, k, &from, &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for t in [0, 8] {
                let mid: Vec<f64> = (0..I).map(|r| { let v: f64 = w1[r * L..(r + 1) * L].iter().zip(&xs[t]).map(|(w, x)| w * *x as f64).sum(); if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 } }).collect();
                let want: Vec<f64> = (0..L).map(|r| w2[r * I..(r + 1) * I].iter().zip(&mid).map(|(w, m)| w * m).sum()).collect();
                let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
                for r in 0..L { assert!(top > 1e-3 && (want[r] - out[t][r] as f64).abs() < top * 4e-6, "{k:?}, {r}: {} instead of {}", out[t][r], want[r]); }
            }
            // in pieces, as while writing: alone or with others the bits are the same
            let run = |ts: std::ops::Range<usize>| unsafe {
                let (mut m, mut o) = (vec![vec![0f32; I]; ts.len()], vec![vec![0f32; L]; ts.len()]);
                let (mp, op): (Vec<_>, Vec<_>) = (m.iter_mut().map(|m| m.as_mut_ptr()).collect(), o.iter_mut().map(|o| o.as_mut_ptr()).collect());
                for q in 0..16 { first(e, k, &from[ts.clone()], q * I / 16, (q + 1) * I / 16, &mp); }
                let mp: Vec<_> = mp.iter().map(|&m| m as *const f32).collect();
                for q in 0..PIECES { second(e, k, &mp, q, &op); }
                o
            };
            let (all, one) = (run(0..8), run(2..3));
            assert!(all[2].iter().zip(&one[0]).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?}: a token alone comes out differently");
            let top = out[2].iter().fold(0f32, |a, b| a.max(b.abs()));
            assert!(one[0].iter().zip(&out[2]).all(|(a, b)| (a - b).abs() < top * 4e-6));
        }
    }
    /// What one core can do with weights from its own cache: `cargo test --release nemochonk::iq::tests::speed -- --ignored --nocapture`.
    #[test] #[ignore] fn speed() {
        crate::cpu::pin(2);
        let mut next = dice(5);
        for ty in [IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M] { for kb in [3usize, 16] {
            let n = 768 / kb;
            let file: Vec<u8> = (0..n * kb).flat_map(|_| mixed::made_up(ty, &mut next)).collect();
            let mut m = vec![0u8; mixed::size(ty, n * kb * 256) + 4096];
            let at = mixed::places(ty, n * kb * 256);
            for (i, b) in file.chunks_exact(mixed::bytes(ty)).enumerate() { unsafe { mixed::store(ty, &mixed::read(ty, b), std::array::from_fn(|j| m.as_mut_ptr().add(at[j])), i, |c| i * 8 + c) }; }
            let m = unsafe { Matrix::new(ty, m.as_ptr(), n * kb * 256) };
            let xs: Vec<Vec<f32>> = (0..32).map(|_| (0..kb * 256).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let mut y = vec![vec![0f32; n]; 32];
            let mut time = |t: usize| {
                let (x, y): (Vec<_>, Vec<_>) = (0..t).map(|i| (xs[i].as_ptr(), y[i].as_mut_ptr())).unzip();
                (0..300).map(|_| { let s = std::time::Instant::now(); unsafe { if t > 4 { many(ty, m, kb * 256, 0, n, &x, &y) } else { few(ty, m, kb * 256, 0, n, &x, &y) } }; s.elapsed().as_secs_f64() }).fold(1.0, f64::min) * 1e9 / (n * kb) as f64
            };
            println!("type {ty}, {kb:2} blocks per row: ns per 256 weights: 1 token {:.1}, 2 {:.1}, 4 {:.1}, 32 {:.1}", time(1), time(2), time(4), time(32));
        } }
    }
}
