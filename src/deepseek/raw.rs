// Rows of weights in IQ1_M, IQ2_XXS and IQ2_XS times a vector, straight from the bytes of the model file, FP32 sums.
//
// Qwen4's experts are sorted into another layout (qwen4/iq.rs), which takes 3.6 bits per weight. Here that would be nearly twice the
// file's 1.75 to 2.3 bits, and memory is what DeepSeek is short of. So an expert stays as it is, wherever it lies: on the SSD, in RAM, in VRAM.
//
// A block has 256 weights of a row. It is opened first: which entry of a codebook each group of 8 weights is, which weights are negative,
// and what each 16 of them are multiplied by. Entry times scale is exact in f32. Every row has four sums of 16 lanes, weights 0-15, 16-31,
// 32-47 and 48-63 of every 64; the AVX2 code does the same in the same order.
//
// For a few tokens AVX-512 has code of its own (`few`), which multiplies a block's scales in at the end instead of first. It is as exact,
// but adds in another order: its last bits differ from those of the code for many tokens and of AVX2.
use crate::cpu::wide;
use crate::gguf::{f16_to_f32, IQ1_M, IQ2_XS, IQ2_XXS};
use crate::qwen4::iq;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Bytes of 256 weights.
pub const fn block(ty: u32) -> usize { match ty { IQ1_M => 56, IQ2_XXS => 66, IQ2_XS => 74, _ => 0 } }
/// Bytes of `n` weights.
pub const fn bytes(ty: u32, n: usize) -> usize { n / 256 * block(ty) }
pub fn known(ty: u32) -> bool { block(ty) != 0 }

/// `two`: the sizes of IQ2_XXS's 256 entries, then of IQ2_XS's 512, as f32. `one`: IQ1_M's 4096 as signed bytes; as f32 they would not
/// fit into the first-level cache.
#[repr(C, align(64))]
/// For AVX-512, which takes the entries apart in its registers: `code2` has 2 bits for each of an entry's 8 sizes, which one of `size2` it is,
/// `code1` 4 bits for each of IQ1_M's, which one of `size1`. `bytes2`: the 4 sizes and the same below zero, 64 too large, over and over.
struct Tables { two: [[f32; 8]; 768], one: [u64; 4096], code2: [u16; 768], code1: [u32; 4096], size2: [f32; 16], size1: [f32; 16], bytes2: [u8; 64] }
const ONE_AT: usize = 1792; // where IQ1_M's entries begin in iq::Grids
fn tables() -> &'static Tables {
    static T: OnceLock<Box<Tables>> = OnceLock::new();
    T.get_or_init(|| {
        let g = &iq::tables().eight;
        // the different numbers that entries consist of: few
        let few = |of: &[u64]| { let mut v: Vec<i8> = of.iter().flat_map(|e| e.to_le_bytes()).map(|b| b as i8).collect(); v.sort(); v.dedup(); v };
        let (s2, s1) = (few(&g[..768]), few(&g[ONE_AT..ONE_AT + 4096]));
        assert!(s2.len() <= 4 && s1.len() <= 16 && s2.iter().all(|v| v.abs() < 64));
        let code = |e: u64, s: &[i8], bits: usize| (0..8).map(|i| (s.iter().position(|&v| v == (e >> (8 * i)) as i8).unwrap() as u32) << (bits * i)).sum::<u32>();
        Box::new(Tables {
            two: std::array::from_fn(|e| std::array::from_fn(|i| (g[e] >> (8 * i)) as u8 as f32)), one: std::array::from_fn(|e| g[ONE_AT + e]),
            code2: std::array::from_fn(|e| code(g[e], &s2, 2) as u16), code1: std::array::from_fn(|e| code(g[ONE_AT + e], &s1, 4)),
            size2: std::array::from_fn(|i| s2.get(i % 4).map_or(0.0, |&v| v as f32)), size1: std::array::from_fn(|i| s1.get(i).map_or(0.0, |&v| v as f32)),
            bytes2: std::array::from_fn(|i| { let v = s2.get(i % 4).map_or(0, |&v| v as i32); (64 + if i & 4 > 0 { -v } else { v }) as u8 }),
        })
    })
}

/// An opened block: entries, signs (bit i of word c: weight 32c + i), and the scale of every 16 weights.
#[repr(C, align(64))]
struct Open { idx: [u16; 32], sgn: [u32; 8], sc: [f32; 16] }
const EMPTY: Open = Open { idx: [0; 32], sgn: [0; 8], sc: [0.0; 16] };

/// IQ1_M hides the f16 of a block in the upper bits of its four words with scales.
#[inline(always)]
unsafe fn unit<const TY: u32>(b: *const u8) -> u16 {
    if TY != IQ1_M { return (b as *const u16).read_unaligned(); }
    let v = (b.add(48) as *const u64).read_unaligned();
    ((v >> 12 & 0xF) | (v >> 24 & 0xF0) | (v >> 36 & 0xF00) | (v >> 48 & 0xF000)) as u16
}

mod w512 {
    use super::*;
    /// The same with the entries' codes in place of their numbers: of two entries per word, or of one with IQ1_M.
    #[repr(C, align(64))]
    struct Codes { code: [u32; 32], sc: [f32; 16], sgn: [u32; 8] }
    const NO_CODES: Codes = Codes { code: [0; 32], sc: [0.0; 16], sgn: [0; 8] };
    /// Four times 7 bits of signs per word, a byte each: adds the eighth, which makes the number of negative weights even.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    unsafe fn eighth(s: __m256i) -> __m256i {
        let a = _mm256_xor_si256(s, _mm256_srli_epi32::<4>(s));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<2>(a));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<1>(a));
        _mm256_or_si256(s, _mm256_slli_epi32::<7>(_mm256_and_si256(a, _mm256_set1_epi32(0x01010101))))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    unsafe fn parts<const TY: u32>(b: *const u8, t: &Tables) -> (__m512i, __m256i, __m512) {
        // not through a register whose other parts are kept: every block would wait for the one before
        let half: __m128i;
        std::arch::asm!("vmovd {}, {:e}", out(xmm_reg) half, in(reg) unit::<TY>(b) as u32, options(pure, nomem, nostack, preserves_flags));
        let d = _mm512_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(half), _mm_set_ss(0.125)));
        let scales = |s: __m512i| _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_or_si512(_mm512_slli_epi32::<1>(s), _mm512_set1_epi32(1))), d);
        let mut sgn = _mm256_setzero_si256();
        let (idx, sc): (__m512i, __m512i) = { let (idx, sc): (__m512i, __m512i);
        match TY {
            // 8 times: four indices, then four times 7 bits of signs and the scale
            IQ2_XXS => {
                let z = _mm512_loadu_si512(b.add(2) as _);
                idx = _mm512_cvtepu8_epi16(_mm512_cvtepi64_epi32(z));
                let a = _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(z));
                let part = |v: __m256i, m: i32| _mm256_and_si256(v, _mm256_set1_epi32(m));
                let s = _mm256_or_si256(_mm256_or_si256(part(a, 0x7F), part(_mm256_slli_epi32::<1>(a), 0x7F00)), _mm256_or_si256(part(_mm256_slli_epi32::<2>(a), 0x7F0000), part(_mm256_slli_epi32::<3>(a), 0x7F000000)));
                sgn = eighth(s);
                sc = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7), _mm512_castsi256_si512(_mm256_srli_epi32::<28>(a)));
            }
            // 32 times 9 bits of index and 7 of signs, then the scales, 4 bits each
            IQ2_XS => {
                let z = _mm512_loadu_si512(b.add(2) as _);
                idx = _mm512_and_si512(z, _mm512_set1_epi16(511));
                sgn = eighth(_mm512_cvtepi16_epi8(_mm512_srli_epi16::<9>(z)));
                let v = _mm_loadl_epi64(b.add(66) as _);
                let low = _mm_set1_epi8(15);
                sc = _mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low)));
            }
            // the low bytes of 32 indices, four more bits for each, four words with four scales of 3 bits
            _ => {
                let (v, low) = (_mm_loadu_si128(b.add(32) as _), _mm_set1_epi8(15));
                let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
                let more = _mm512_cvtepu8_epi16(_mm256_set_m128i(_mm_unpackhi_epi8(l, h), _mm_unpacklo_epi8(l, h)));
                idx = _mm512_or_si512(_mm512_cvtepu8_epi16(_mm256_loadu_si256(b as _)), _mm512_slli_epi16::<8>(more));
                let w = _mm512_permutexvar_epi32(_mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3), _mm512_castsi128_si512(_mm_cvtepu16_epi32(_mm_loadl_epi64(b.add(48) as _))));
                sc = _mm512_and_si512(_mm512_srlv_epi32(w, _mm512_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9, 0, 3, 6, 9)), _mm512_set1_epi32(7));
            }
        }
        (idx, sc) };
        let part = |i: usize| _mm512_load_si512(t.code2.as_ptr().add(i * 32) as _);
        // 64 entries at a time are looked up in two registers
        let look = |i: usize| _mm512_permutex2var_epi16(part(i), idx, part(i + 1));
        let bit = |b: i16| _mm512_test_epi16_mask(idx, _mm512_set1_epi16(b));
        let four = |i: usize, b6: u32, b7: u32| _mm512_mask_blend_epi16(b7, _mm512_mask_blend_epi16(b6, look(i), look(i + 2)), _mm512_mask_blend_epi16(b6, look(i + 4), look(i + 6)));
        let code = match TY {
            IQ2_XXS => four(0, bit(64), bit(128)),
            IQ2_XS => { let (b6, b7) = (bit(64), bit(128)); _mm512_mask_blend_epi16(bit(256), four(8, b6, b7), four(16, b6, b7)) }
            _ => idx,
        };
        (code, sgn, scales(sc))
    }
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    unsafe fn open<const TY: u32>(b: *const u8, t: &Tables, o: &mut Codes) {
        let (code, sgn, sc) = parts::<TY>(b, t);
        _mm512_store_si512(o.code.as_mut_ptr() as _, code);
        if TY != IQ1_M { _mm256_store_si256(o.sgn.as_mut_ptr() as _, sgn); }
        _mm512_store_ps(o.sc.as_mut_ptr(), sc);
        // read back piece by piece: left alone, the compiler replaces the 48 cheap loads by twice as many shuffles
        std::arch::asm!("/* {0} */", in(reg) o as *mut Codes, options(nostack, preserves_flags));
    }
    /// Weights 32c .. 32c + 31 of an opened block.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl")]
    unsafe fn weights<const TY: u32>(o: &Codes, t: &Tables, c: usize) -> [__m512; 2] {
        let sc = |i: usize| _mm512_set1_ps(*o.sc.get_unchecked(c * 2 + i));
        if TY == IQ1_M {
            let size = _mm512_load_ps(t.size1.as_ptr());
            let by = _mm512_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28);
            let w = |i: usize| {
                let e = |l: usize| *t.code1.get_unchecked(*(o.code.as_ptr() as *const u16).add(c * 4 + i * 2 + l) as usize) as i32;
                let two = _mm512_mask_set1_epi32(_mm512_set1_epi32(e(0)), 0xFF00, e(1));
                _mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srlv_epi32(two, by), size), sc(i))
            };
            return [w(0), w(1)];
        }
        let size = _mm512_load_ps(t.size2.as_ptr());
        let by = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        let w = |i: usize, k: __mmask16| {
            let v = _mm512_mul_ps(_mm512_permutevar_ps(size, _mm512_srlv_epi32(_mm512_set1_epi32(*o.code.get_unchecked(c * 2 + i) as i32), by)), sc(i));
            _mm512_mask_xor_ps(v, k, v, _mm512_set1_ps(-0.0))
        };
        let s = (o.sgn.as_ptr() as *const __mmask16).add(c * 2);
        [w(0, _load_mask16(s)), w(1, _load_mask16(s.add(1)))]
    }
    /// The vector x as `few` wants it: of every 256 numbers first those that the 16 scales of a block meet first, then the next 16.
    #[target_feature(enable = "avx512f")]
    pub unsafe fn turn(x: *const f32, kb: usize, to: *mut f32) {
        for b in 0..kb {
            let (x, to) = (x.add(b * 256), to.add(b * 256));
            let r = |i: usize| _mm512_loadu_ps(x.add(i * 16));
            let mut v = [_mm512_setzero_ps(); 16];
            for q in 0..4 {
                let (a, b, c, d) = (r(q * 4), r(q * 4 + 1), r(q * 4 + 2), r(q * 4 + 3));
                let (l, h, m, n) = (_mm512_unpacklo_ps(a, b), _mm512_unpackhi_ps(a, b), _mm512_unpacklo_ps(c, d), _mm512_unpackhi_ps(c, d));
                let lo = |a, b| _mm512_castpd_ps(_mm512_unpacklo_pd(_mm512_castps_pd(a), _mm512_castps_pd(b)));
                let hi = |a, b| _mm512_castpd_ps(_mm512_unpackhi_pd(_mm512_castps_pd(a), _mm512_castps_pd(b)));
                (v[q * 4], v[q * 4 + 1], v[q * 4 + 2], v[q * 4 + 3]) = (lo(l, m), hi(l, m), lo(h, n), hi(h, n));
            }
            for c in 0..4 {
                let (a, b) = (_mm512_shuffle_f32x4::<0x88>(v[c], v[4 + c]), _mm512_shuffle_f32x4::<0xDD>(v[c], v[4 + c]));
                let (d, e) = (_mm512_shuffle_f32x4::<0x88>(v[8 + c], v[12 + c]), _mm512_shuffle_f32x4::<0xDD>(v[8 + c], v[12 + c]));
                _mm512_store_ps(to.add(c * 16), _mm512_shuffle_f32x4::<0x88>(a, d));
                _mm512_store_ps(to.add((8 + c) * 16), _mm512_shuffle_f32x4::<0xDD>(a, d));
                _mm512_store_ps(to.add((4 + c) * 16), _mm512_shuffle_f32x4::<0x88>(b, e));
                _mm512_store_ps(to.add((12 + c) * 16), _mm512_shuffle_f32x4::<0xDD>(b, e));
            }
        }
    }
    /// Rows `r0..r1` of a matrix of `kb` blocks per row, times T vectors that went through `turn`. A register holds one weight of each 16
    /// that share a scale: so the scales wait until the block is summed, and there is one load per 16 weights in place of four. With any
    /// T the bits are the same.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub unsafe fn few<const TY: u32, const T: usize>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32; T], out: &[*mut f32; T]) {
        macro_rules! all { ($f:ident: $($j:literal)*) => { $( $f!($j); )* } }
        let t = tables();
        let mut p = m.add(r0 * kb * block(TY));
        let (size, minus) = (if TY == IQ1_M { _mm512_load_ps(t.size1.as_ptr()) } else { _mm512_load_ps(t.size2.as_ptr()) }, _mm512_set1_epi32(i32::MIN));
        let mut sum = [_mm512_setzero_ps(); T];
        let (mut b, mut r) = (0, 0);
        macro_rules! end { ($a:ident, $s:expr) => {
            for i in 0..T { sum[i] = _mm512_fmadd_ps(_mm512_add_ps(_mm512_add_ps($a[i][0], $a[i][1]), _mm512_add_ps($a[i][2], $a[i][3])), $s, sum[i]); }
            b += 1;
            if b == kb { for i in 0..T { *out[i].add(r) = _mm512_reduce_add_ps(sum[i]); sum[i] = _mm512_setzero_ps(); } (b, r) = (0, r + 1); }
        } }
        let n = (r1 - r0) * kb;
        if TY == IQ1_M {
            // An entry is one of too many for registers: they are looked up one by one. A block is opened, its entries are looked up one
            // round later, and it is used three rounds after that: by then what was stored can be read again in larger pieces, and the
            // three kinds of work, which need different parts of the core, go on side by side.
            const RING: usize = 8;
            const LAG: usize = 4;
            #[repr(align(64))] struct Ring([[u16; 32]; RING], [[u32; 32]; RING]);
            let mut ring = std::mem::MaybeUninit::<Ring>::uninit();
            let (ids, codes) = (&raw mut (*ring.as_mut_ptr()).0 as *mut u16, &raw mut (*ring.as_mut_ptr()).1 as *mut u32);
            let mut sc = [_mm512_setzero_ps(); RING];
            for q in 0..n + LAG {
                if q < n {
                    _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD) as _);
                    let (idx, _, s) = parts::<TY>(p, t);
                    _mm512_store_si512(ids.add(q % RING * 32) as _, idx);
                    sc[q % RING] = s;
                    p = p.add(block(TY));
                }
                if q > 0 && q <= n {
                    let (from, to) = (ids.add((q - 1) % RING * 32), codes.add((q - 1) % RING * 32));
                    macro_rules! look { ($g:literal) => { *to.add($g) = *t.code1.get_unchecked(*from.add($g * 2) as usize); *to.add($g + 16) = *t.code1.get_unchecked(*from.add($g * 2 + 1) as usize); } }
                    all!(look: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                }
                if q >= LAG {
                    let c = (q - LAG) % RING;
                    let mut a = [[_mm512_setzero_ps(); 4]; T];
                    let (c0, c1) = (_mm512_load_si512(codes.add(c * 32) as _), _mm512_load_si512(codes.add(c * 32 + 16) as _));
                    macro_rules! one { ($j:literal) => {
                        let v = _mm512_permutexvar_ps(if $j < 8 { _mm512_srli_epi32::<{ ($j % 8) * 4 }>(c0) } else { _mm512_srli_epi32::<{ ($j % 8) * 4 }>(c1) }, size);
                        for i in 0..T { a[i][$j % 4] = _mm512_fmadd_ps(v, _mm512_load_ps(x[i].add(b * 256 + $j * 16)), a[i][$j % 4]); }
                    } }
                    all!(one: 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
                    end!(a, sc[c]);
                }
            }
        } else {
            for _ in 0..n {
                _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD) as _);
                _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD + 64) as _);
                let (code, sgn, s) = parts::<TY>(p, t);
                p = p.add(block(TY));
                // the sign of weight 15 is at the top; adding a number to itself brings up the next one, and more units can add than shift
                let mut sgn = _mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(sgn));
                let mut a = [[_mm512_setzero_ps(); 4]; T];
                macro_rules! one { ($j:literal) => {
                    let v = _mm512_castps_si512(_mm512_permutevar_ps(size, _mm512_srli_epi32::<{ $j * 2 }>(code)));
                    // the size, xor its sign
                    let v = _mm512_castsi512_ps(_mm512_ternarylogic_epi32::<0x78>(v, sgn, minus));
                    sgn = double(sgn);
                    for i in 0..T { a[i][$j % 4] = _mm512_fmadd_ps(v, _mm512_load_ps(x[i].add(b * 256 + $j * 16)), a[i][$j % 4]); }
                } }
                all!(one: 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1 0);
                let _ = sgn;
                end!(a, s);
            }
        }
    }
    #[cfg(test)] #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub unsafe fn few_one<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: *const f32, y: *mut f32) { few::<TY, 1>(m, kb, r0, r1, &[x], &[y]) }
    #[cfg(test)] #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx512vbmi,avx512vnni")]
    pub unsafe fn dense_one<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: *const f32, y: *mut f32) { dense::<TY, 1>(m, kb, r0, r1, &[x], &[y]) }
    /// The vector x as `dense` wants it. Of every 256 numbers: whole numbers of up to 30 bits, in units of a power of two that fits the
    /// largest of them, as four digits from -128 to 127 in base 256. A register has one digit of four numbers for each of the 16 scales of a
    /// block. Then what the sums of digits begin with, because the weights are 64 too large there, and the unit.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vnni")]
    pub unsafe fn digits(x: *const f32, kb: usize, to: *mut f32) {
        #[repr(align(64))] struct Bytes([[[[i8; 16]; 16]; 4]; LONGEST]);
        let mut d = std::mem::MaybeUninit::<Bytes>::uninit();
        let d = &raw mut (*d.as_mut_ptr()).0 as *mut __m128i;
        let mut unit = [0f32; LONGEST];
        for b in 0..kb {
            let r = |i: usize| _mm512_loadu_ps(x.add(b * 256 + i * 16));
            let (mut top, mut odd) = (_mm512_setzero_ps(), 0);
            for i in 0..16 { top = _mm512_max_ps(top, _mm512_abs_ps(r(i))); odd |= _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(r(i), r(i)); }
            let top = _mm512_reduce_max_ps(top);
            // 2^e times the largest lies between 2^29 and 2^30: an f32 has 24 bits, so nothing is lost of numbers down to a 64th of it
            let e = (29 - ((top.to_bits() >> 23) as i32 - 127)).clamp(-126, 120);
            let two = |e: i32| f32::from_bits(((e + 127) as u32) << 23);
            unit[b] = if odd != 0 || !top.is_finite() { f32::NAN } else { two(-e) };
            let by = _mm512_set1_ps(two(e));
            let half = _mm512_set1_epi32(128);
            for i in 0..16 {
                let v = _mm512_cvtps_epi32(_mm512_mul_ps(r(i), by));
                let v1 = _mm512_srai_epi32::<8>(_mm512_add_epi32(v, half));
                let v2 = _mm512_srai_epi32::<8>(_mm512_add_epi32(v1, half));
                let v3 = _mm512_srai_epi32::<8>(_mm512_add_epi32(v2, half));
                // the lowest byte of each, read as a signed one, is the digit
                _mm_store_si128(d.add((b * 4) * 16 + i), _mm512_cvtepi32_epi8(v));
                _mm_store_si128(d.add((b * 4 + 1) * 16 + i), _mm512_cvtepi32_epi8(v1));
                _mm_store_si128(d.add((b * 4 + 2) * 16 + i), _mm512_cvtepi32_epi8(v2));
                _mm_store_si128(d.add((b * 4 + 3) * 16 + i), _mm512_cvtepi32_epi8(v3));
            }
        }
        let order = _mm512_setr_epi32(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
        for b in 0..kb {
            let to = to.add(b * DIGITS);
            for k in 0..4 {
                let r = |i: usize| _mm512_load_si512(d.add((b * 4 + k) * 16 + i * 4) as _);
                let (p, q, s, t) = (r(0), r(1), r(2), r(3));
                let (l, h, m, n) = (_mm512_unpacklo_epi32(p, q), _mm512_unpackhi_epi32(p, q), _mm512_unpacklo_epi32(s, t), _mm512_unpackhi_epi32(s, t));
                let mut sum = _mm512_setzero_si512();
                for (j, v) in [_mm512_unpacklo_epi64(l, m), _mm512_unpackhi_epi64(l, m), _mm512_unpacklo_epi64(h, n), _mm512_unpackhi_epi64(h, n)].into_iter().enumerate() {
                    let v = _mm512_permutexvar_epi32(order, v);
                    sum = _mm512_dpbusd_epi32(sum, _mm512_set1_epi8(OVER), v);
                    _mm512_store_si512(to.add((j * 4 + k) * 16) as _, v);
                }
                _mm512_store_si512(to.add((16 + k) * 16) as _, _mm512_sub_epi32(_mm512_setzero_si512(), sum));
            }
            _mm512_store_ps(to.add(20 * 16), _mm512_set1_ps(unit[b]));
        }
    }
    /// Numbers of 4 bytes that `digits` makes of 256.
    pub const DIGITS: usize = 21 * 16;
    /// What is added to a weight's size and sign to make it a byte without a sign.
    const OVER: i8 = 64;
    /// Which bits of every 64 go to its bytes: codes of 2 bits, signs (to the third bit).
    #[repr(align(64))] struct Spread([[u8; 64]; 8]);
    static SPREAD: Spread = {
        let mut s = [[0u8; 64]; 8];
        let mut r = 0;
        while r < 4 {
            let mut i = 0;
            while i < 64 {
                let (w, b) = (i % 8 / 4 * 32, i % 4);
                s[r][i] = (w + 8 * r + 2 * b) as u8;
                s[4 + r][i] = ((w + 4 * r + b + 62) % 64) as u8;
                i += 1;
            }
            r += 1;
        }
        Spread(s)
    };
    /// What `few` does with IQ2_XXS and IQ2_XS, with vectors that went through `digits`. 64 weights share a register, and 16 of them that have
    /// the same scale are summed as whole numbers, digit by digit, without any rounding. With any T the bits are the same.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c,avx512vbmi,avx512vnni")]
    pub unsafe fn dense<const TY: u32, const T: usize>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32; T], out: &[*mut f32; T]) {
        macro_rules! all { ($f:ident: $($j:literal)*) => { $( $f!($j); )* } }
        let t = tables();
        let mut p = m.add(r0 * kb * block(TY));
        let bytes = _mm512_load_si512(t.bytes2.as_ptr() as _);
        let (three, high) = (_mm512_set1_epi8(3), _mm512_set1_ps(65536.0));
        let spread = |i: usize, v: __m512i| _mm512_multishift_epi64_epi8(_mm512_load_si512(SPREAD.0.as_ptr().add(i) as _), v);
        let mut sum = [_mm512_setzero_ps(); T];
        let (mut b, mut r) = (0, 0);
        let n = (r1 - r0) * kb;
        // one block, whose weights are in w and whose scales are in s
        macro_rules! meet { ($w:ident, $s:expr) => {
            for i in 0..T {
                let x = x[i].add(b * DIGITS);
                let d = |i: usize| _mm512_load_si512(x.add(i * 16) as _);
                let mut a = [d(16), d(17), d(18), d(19)];
                macro_rules! four { ($q:literal) => { a[0] = _mm512_dpbusd_epi32(a[0], $w[$q], d($q * 4)); a[1] = _mm512_dpbusd_epi32(a[1], $w[$q], d($q * 4 + 1)); a[2] = _mm512_dpbusd_epi32(a[2], $w[$q], d($q * 4 + 2)); a[3] = _mm512_dpbusd_epi32(a[3], $w[$q], d($q * 4 + 3)); } }
                all!(four: 0 1 2 3);
                let two = |h, l| _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32::<8>(h), l));
                let v = _mm512_fmadd_ps(two(a[3], a[2]), high, two(a[1], a[0]));
                sum[i] = _mm512_fmadd_ps(v, _mm512_mul_ps($s, _mm512_load_ps(x.add(20 * 16))), sum[i]);
            }
            b += 1;
            if b == kb { for i in 0..T { *out[i].add(r) = _mm512_reduce_add_ps(sum[i]); sum[i] = _mm512_setzero_ps(); } (b, r) = (0, r + 1); }
        } }
        for _ in 0..n {
            _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD) as _);
            _mm_prefetch::<_MM_HINT_T0>(p.add(AHEAD + 64) as _);
            let (code, sgn, s) = parts::<TY>(p, t);
            p = p.add(block(TY));
            let sgn = _mm512_cvtepu16_epi32(sgn);
            // two bits say which size, the third which sign; the table does not mind the others
            let one = |r: usize| _mm512_permutexvar_epi8(_mm512_ternarylogic_epi32::<0xE4>(spread(r, code), spread(4 + r, sgn), three), bytes);
            let w = [one(0), one(1), one(2), one(3)];
            meet!(w, s);
        }
    }
    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn double(v: __m512i) -> __m512i { let mut v = v; std::arch::asm!("vpaddd {0}, {0}, {0}", inout(zmm_reg) v, options(pure, nomem, nostack, preserves_flags)); v }
    /// The same for many vectors: 16 rows x 256 columns are opened once, into the first-level cache, and meet all of them.
    #[target_feature(enable = "avx512f,avx512bw,avx512dq,avx512vl,f16c")]
    pub unsafe fn gemm<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32], sums: &mut Vec<__m512>) {
        #[repr(align(64))]
        struct Piece([f32; 16 * 256]);
        let (t, mut o, mut piece) = (tables(), [NO_CODES; 16], Piece([0.0; 16 * 256]));
        let pp = piece.0.as_mut_ptr();
        for q in (r0..r1).step_by(16) {
            let n = 16.min(r1 - q);
            sums.clear();
            sums.resize(x.len() * 64, _mm512_setzero_ps());
            for b in 0..kb {
                for r in 0..n {
                    let p = m.add(((q + r) * kb + b) * block(TY));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY)) as _);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY) + 64) as _);
                    open::<TY>(p, t, o.get_unchecked_mut(r));
                }
                for r in 0..n {
                    for c in 0..8 { let w = weights::<TY>(o.get_unchecked(r), t, c); _mm512_store_ps(pp.add(r * 256 + c * 32), w[0]); _mm512_store_ps(pp.add(r * 256 + c * 32 + 16), w[1]); }
                }
                for (i, xt) in x.iter().enumerate() {
                    let xp = xt.add(b * 256);
                    for r in (0..n).step_by(4) { // four rows share a load of x; rows past the last are whatever was there and go nowhere
                        let s = sums.as_mut_ptr().add(i * 64 + r * 4);
                        let mut a: [__m512; 16] = std::array::from_fn(|j| _mm512_load_ps(s.add(j) as _));
                        for c in (0..16).step_by(4) {
                            for k in 0..4 {
                                let v = _mm512_loadu_ps(xp.add((c + k) * 16));
                                for j in 0..4 { a[j * 4 + k] = _mm512_fmadd_ps(_mm512_load_ps(pp.add((r + j) * 256 + (c + k) * 16)), v, a[j * 4 + k]); }
                            }
                        }
                        for (j, v) in a.iter().enumerate() { _mm512_store_ps(s.add(j) as _, *v); }
                    }
                }
            }
            for (i, yt) in y.iter().enumerate() {
                for r in 0..n { let a = &sums[i * 64 + r * 4..][..4]; *yt.add(q - r0 + r) = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3]))); }
            }
        }
    }
}
/// How far ahead of the row memory is asked for: the processor's own look-ahead stops at every page of 4 KiB.
const AHEAD: usize = 2048;
/// Blocks of the longest row there is. A whole row is opened before any of it is used: what has just been stored is slow to read again
/// in other pieces, and that cost more than the calculation.
const LONGEST: usize = 5120 / 256;

mod w256 {
    use super::*;
    use crate::cpu::{add2, sum16};
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn eighth(s: __m256i) -> __m256i {
        let a = _mm256_xor_si256(s, _mm256_srli_epi32::<4>(s));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<2>(a));
        let a = _mm256_xor_si256(a, _mm256_srli_epi32::<1>(a));
        _mm256_or_si256(s, _mm256_slli_epi32::<7>(_mm256_and_si256(a, _mm256_set1_epi32(0x01010101))))
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn open<const TY: u32>(b: *const u8, o: &mut Open) {
        let d = _mm256_broadcastss_ps(_mm_mul_ss(_mm_cvtph_ps(_mm_cvtsi32_si128(unit::<TY>(b) as i32)), _mm_set_ss(0.125)));
        let scales = |s: __m256i| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_or_si256(_mm256_slli_epi32::<1>(s), _mm256_set1_epi32(1))), d);
        let low = _mm_set1_epi8(15);
        let ip = o.idx.as_mut_ptr();
        let sp = o.sc.as_mut_ptr();
        match TY {
            IQ2_XXS => {
                let (u, v) = (_mm256_loadu_ps(b.add(2) as _), _mm256_loadu_ps(b.add(34) as _));
                let sort = |x: __m256| _mm256_permute4x64_epi64::<0b11011000>(_mm256_castps_si256(x));
                let (i, a) = (sort(_mm256_shuffle_ps::<0b10001000>(u, v)), sort(_mm256_shuffle_ps::<0b11011101>(u, v)));
                _mm256_store_si256(ip as _, _mm256_cvtepu8_epi16(_mm256_castsi256_si128(i)));
                _mm256_store_si256(ip.add(16) as _, _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(i)));
                let part = |v: __m256i, m: i32| _mm256_and_si256(v, _mm256_set1_epi32(m));
                let s = _mm256_or_si256(_mm256_or_si256(part(a, 0x7F), part(_mm256_slli_epi32::<1>(a), 0x7F00)), _mm256_or_si256(part(_mm256_slli_epi32::<2>(a), 0x7F0000), part(_mm256_slli_epi32::<3>(a), 0x7F000000)));
                _mm256_store_si256(o.sgn.as_mut_ptr() as _, eighth(s));
                let sc = _mm256_srli_epi32::<28>(a);
                _mm256_store_ps(sp, scales(_mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3))));
                _mm256_store_ps(sp.add(8), scales(_mm256_permutevar8x32_epi32(sc, _mm256_setr_epi32(4, 4, 5, 5, 6, 6, 7, 7))));
            }
            IQ2_XS => {
                let (u, v) = (_mm256_loadu_si256(b.add(2) as _), _mm256_loadu_si256(b.add(34) as _));
                let entry = |x: __m256i| _mm256_add_epi16(_mm256_and_si256(x, _mm256_set1_epi16(511)), _mm256_set1_epi16(256));
                _mm256_store_si256(ip as _, entry(u));
                _mm256_store_si256(ip.add(16) as _, entry(v));
                let s = _mm256_permute4x64_epi64::<0b11011000>(_mm256_packus_epi16(_mm256_srli_epi16::<9>(u), _mm256_srli_epi16::<9>(v)));
                _mm256_store_si256(o.sgn.as_mut_ptr() as _, eighth(s));
                let v = _mm_loadl_epi64(b.add(66) as _);
                let n = _mm_unpacklo_epi8(_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
                _mm256_store_ps(sp, scales(_mm256_cvtepu8_epi32(n)));
                _mm256_store_ps(sp.add(8), scales(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(n))));
            }
            _ => {
                let v = _mm_loadu_si128(b.add(32) as _);
                let (l, h) = (_mm_and_si128(v, low), _mm_and_si128(_mm_srli_epi16::<4>(v), low));
                let entry = |at: usize, more: __m128i| _mm256_or_si256(_mm256_cvtepu8_epi16(_mm_loadu_si128(b.add(at) as _)), _mm256_slli_epi16::<8>(_mm256_cvtepu8_epi16(more)));
                _mm256_store_si256(ip as _, entry(0, _mm_unpacklo_epi8(l, h)));
                _mm256_store_si256(ip.add(16) as _, entry(16, _mm_unpackhi_epi8(l, h)));
                let w = _mm256_castsi128_si256(_mm_cvtepu16_epi32(_mm_loadl_epi64(b.add(48) as _)));
                let sc = |at: __m256i| scales(_mm256_and_si256(_mm256_srlv_epi32(_mm256_permutevar8x32_epi32(w, at), _mm256_setr_epi32(0, 3, 6, 9, 0, 3, 6, 9)), _mm256_set1_epi32(7)));
                _mm256_store_ps(sp, sc(_mm256_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1)));
                _mm256_store_ps(sp.add(8), sc(_mm256_setr_epi32(2, 2, 2, 2, 3, 3, 3, 3)));
            }
        }
    }
    /// Weights 32c .. 32c + 31 of an opened block, by eights.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn weights<const TY: u32>(o: &Open, t: &Tables, c: usize) -> [__m256; 4] {
        let e = |l: usize| *o.idx.get_unchecked(c * 4 + l) as usize;
        let sc = |l: usize| _mm256_broadcast_ss(o.sc.get_unchecked(c * 2 + l / 2));
        if TY == IQ1_M {
            let w = |l: usize| _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(t.one.as_ptr().add(e(l)) as _))), sc(l));
            return [w(0), w(1), w(2), w(3)];
        }
        let s = _mm256_set1_epi32(*o.sgn.get_unchecked(c) as i32);
        let w = |l: usize, up: __m256i| {
            let minus = _mm256_and_ps(_mm256_castsi256_ps(_mm256_sllv_epi32(s, up)), _mm256_set1_ps(-0.0));
            _mm256_xor_ps(_mm256_mul_ps(_mm256_load_ps(t.two.get_unchecked(e(l)).as_ptr()), sc(l)), minus)
        };
        [w(0, _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24)), w(1, _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16)),
         w(2, _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8)), w(3, _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0))]
    }
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn open_row<const TY: u32>(mut p: *const u8, kb: usize, row: &mut [Open; LONGEST]) -> *const u8 {
        for b in 0..kb {
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD) as _);
            _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD + 64) as _);
            open::<TY>(p, row.get_unchecked_mut(b));
            p = p.add(block(TY));
        }
        p
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: *const f32, out: *mut f32) {
        let (t, mut row) = (tables(), [EMPTY; LONGEST]);
        let mut p = m.add(r0 * kb * block(TY));
        for r in r0..r1 {
            p = open_row::<TY>(p, kb, &mut row);
            let mut a = [_mm256_setzero_ps(); 8];
            for b in 0..kb {
                let o = row.get_unchecked(b);
                for c in (0..8).step_by(2) {
                    let xp = x.add(b * 256 + c * 32);
                    let w = weights::<TY>(o, t, c);
                    for l in 0..4 { a[l] = _mm256_fmadd_ps(w[l], _mm256_loadu_ps(xp.add(l * 8)), a[l]); }
                    let w = weights::<TY>(o, t, c + 1);
                    for l in 0..4 { a[4 + l] = _mm256_fmadd_ps(w[l], _mm256_loadu_ps(xp.add(32 + l * 8)), a[4 + l]); }
                }
            }
            *out.add(r - r0) = sum16(add2(add2([a[0], a[1]], [a[2], a[3]]), add2([a[4], a[5]], [a[6], a[7]])));
        }
    }
    // Two to six inputs can share decoded weights. Keep one group of 16
    // partial sums per input live at a time (up to 12 YMM registers).
    // Visit every fourth group in order, then reduce as in rows.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn batch<const TY: u32, const N: usize>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32; N], y: &[*mut f32; N]) {
        let (t, mut row) = (tables(), [EMPTY; LONGEST]);
        let mut p = m.add(r0 * kb * block(TY));
        for r in r0..r1 {
            p = open_row::<TY>(p, kb, &mut row);
            let mut parts = [[[_mm256_setzero_ps(); 2]; N]; 4];
            for b in 0..kb {
                for half in 0..2 {
                    macro_rules! evaluate {
                        ($p:literal) => {{
                            let mut a = parts[half * 2 + $p];
                            for c in (half..8).step_by(2) {
                                let w = weights::<TY>(row.get_unchecked(b), t, c);
                                for l in 0..2 {
                                    let j = 2 * $p + l;
                                    let off = b * 256 + c * 32 + j * 8;
                                    for i in 0..N { a[i][l] = _mm256_fmadd_ps(w[j], _mm256_loadu_ps(x[i].add(off)), a[i][l]); }
                                }
                            }
                            parts[half * 2 + $p] = a;
                        }};
                    }
                    evaluate!(0);
                    evaluate!(1);
                }
            }
            for i in 0..N {
                *y[i].add(r - r0) = sum16(add2(add2(parts[0][i], parts[1][i]), add2(parts[2][i], parts[3][i])));
            }
        }
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn few<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
        macro_rules! run {
            ($n:literal) => { batch::<TY, $n>(m, kb, r0, r1, x.try_into().unwrap(), y.try_into().unwrap()) };
        }
        match x.len() { 2 => run!(2), 3 => run!(3), 4 => run!(4), 5 => run!(5), 6 => run!(6), _ => unreachable!() }
    }
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn gemm<const TY: u32>(m: *const u8, kb: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32], sums: &mut Vec<__m256>) {
        #[repr(align(32))]
        struct Piece([f32; 8 * 256]);
        let (t, mut o, mut piece) = (tables(), [EMPTY; 8], Piece([0.0; 8 * 256]));
        let pp = piece.0.as_mut_ptr();
        for q in (r0..r1).step_by(8) {
            let n = 8.min(r1 - q);
            sums.clear();
            sums.resize(x.len() * 64, _mm256_setzero_ps());
            for b in 0..kb {
                for r in 0..n {
                    let p = m.add(((q + r) * kb + b) * block(TY));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY)) as _);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(block(TY) + 64) as _);
                    open::<TY>(p, o.get_unchecked_mut(r));
                }
                for r in 0..n {
                    for c in 0..8 { for (l, w) in weights::<TY>(o.get_unchecked(r), t, c).into_iter().enumerate() { _mm256_store_ps(pp.add(r * 256 + c * 32 + l * 8), w); } }
                }
                for (i, xt) in x.iter().enumerate() {
                    let xp = xt.add(b * 256);
                    for r in 0..n {
                        let s = sums.as_mut_ptr().add(i * 64 + r * 8);
                        let mut a: [__m256; 8] = std::array::from_fn(|j| _mm256_load_ps(s.add(j) as _));
                        for c in 0..4 { for (j, a) in a.iter_mut().enumerate() { *a = _mm256_fmadd_ps(_mm256_load_ps(pp.add(r * 256 + c * 64 + j * 8)), _mm256_loadu_ps(xp.add(c * 64 + j * 8)), *a); } }
                        for (j, v) in a.iter().enumerate() { _mm256_store_ps(s.add(j) as _, *v); }
                    }
                }
            }
            for (i, yt) in y.iter().enumerate() {
                for r in 0..n { let a = &sums[i * 64 + r * 8..][..8]; *yt.add(q - r0 + r) = sum16(add2(add2([a[0], a[1]], [a[2], a[3]]), add2([a[4], a[5]], [a[6], a[7]]))); }
            }
        }
    }
}

macro_rules! by_type { ($ty:expr, $m:ident :: $f:ident ( $($a:expr),* )) => { match $ty { IQ1_M => $m::$f::<IQ1_M>($($a),*), IQ2_XXS => $m::$f::<IQ2_XXS>($($a),*), IQ2_XS => $m::$f::<IQ2_XS>($($a),*), _ => unreachable!("type {} is not read here", $ty) } } }
/// Tokens up to which `rows` is the faster way.
pub const FEW: usize = 6;
/// Whether the processor has what `dense` needs: Zen 4 and later, Ice Lake and later.
pub fn bytewise(ty: u32) -> bool { static B: OnceLock<bool> = OnceLock::new(); *B.get_or_init(|| is_x86_feature_detected!("avx512vbmi") && is_x86_feature_detected!("avx512vnni")) && ty != IQ1_M }
/// Rows `r0..r1` of matrices of type `ty` with `k` columns, times each x: `m` lists them with a place for each result, which begins with
/// row r0. The bits do not depend on how many tokens there are, up to FEW of them.
pub unsafe fn rows(ty: u32, m: &[(*const u8, &[*mut f32])], k: usize, r0: usize, r1: usize, x: &[*const f32]) {
    assert!(k / 256 <= LONGEST && x.len() <= FEW);
    if !wide() {
        for (m, y) in m {
            if let ([x], [y]) = (x, y) {
                by_type!(ty, w256::rows(*m, k / 256, r0, r1, *x, *y));
            } else if !x.is_empty() {
                by_type!(ty, w256::few(*m, k / 256, r0, r1, x, y));
            }
        }
        return;
    }
    thread_local! { static X: std::cell::RefCell<Vec<__m512>> = const { std::cell::RefCell::new(vec![]) }; }
    X.with(|v| {
        let v = &mut *v.borrow_mut();
        let dense = bytewise(ty);
        let len = if dense { k / 256 * w512::DIGITS } else { k };
        if v.len() < x.len() * len / 16 { v.resize(x.len() * len / 16, std::mem::zeroed()); }
        let to = v.as_mut_ptr() as *mut f32;
        for (i, &x) in x.iter().enumerate() { if dense { w512::digits(x, k / 256, to.add(i * len)); } else { w512::turn(x, k / 256, to.add(i * len)); } }
        for (m, y) in m {
            macro_rules! tokens { ($($n:literal)*) => { match x.len() { $($n => { let (x, y): ([*const f32; $n], [*mut f32; $n]) = (std::array::from_fn(|i| to.add(i * len) as _), std::array::from_fn(|i| y[i]));
                if dense { match ty { IQ2_XXS => w512::dense::<IQ2_XXS, $n>(*m, k / 256, r0, r1, &x, &y), IQ2_XS => w512::dense::<IQ2_XS, $n>(*m, k / 256, r0, r1, &x, &y), _ => unreachable!("type {ty} is not read here") } }
                else { match ty { IQ1_M => w512::few::<IQ1_M, $n>(*m, k / 256, r0, r1, &x, &y), IQ2_XXS => w512::few::<IQ2_XXS, $n>(*m, k / 256, r0, r1, &x, &y), IQ2_XS => w512::few::<IQ2_XS, $n>(*m, k / 256, r0, r1, &x, &y), _ => unreachable!("type {ty} is not read here") } } })* _ => unreachable!() } } }
            tokens!(1 2 3 4 5 6);
        }
    })
}
/// The same for many vectors: other last bits with AVX-512, because it adds in another order.
pub unsafe fn gemm(ty: u32, m: *const u8, k: usize, r0: usize, r1: usize, x: &[*const f32], y: &[*mut f32]) {
    thread_local! { static A: std::cell::RefCell<(Vec<__m512>, Vec<__m256>)> = const { std::cell::RefCell::new((vec![], vec![])) }; }
    A.with(|a| { let (a, b) = &mut *a.borrow_mut(); if wide() { by_type!(ty, w512::gemm(m, k / 256, r0, r1, x, y, a)) } else { by_type!(ty, w256::gemm(m, k / 256, r0, r1, x, y, b)) } })
}/// The f32 every weight of a block is multiplied by, besides its scale: for checks.
#[allow(dead_code)]
pub fn unit_of(ty: u32, b: &[u8]) -> f32 { f16_to_f32(unsafe { match ty { IQ1_M => unit::<IQ1_M>(b.as_ptr()), _ => unit::<IQ2_XS>(b.as_ptr()) } }) * 0.125 }

#[cfg(test)]
pub mod tests {
    use super::*;
    use crate::cpu::tests::same;
    use crate::qwen4::iq::tests::plain;
    pub const ALL: [u32; 3] = [IQ1_M, IQ2_XXS, IQ2_XS];
    pub fn dice(mut seed: u32) -> impl FnMut() -> u32 { move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 } }
    /// A made-up matrix with rows of `kb` blocks, and room behind it, as every matrix but the last has.
    pub fn made_up(ty: u32, rows: usize, kb: usize, next: &mut impl FnMut() -> u32) -> Vec<u8> {
        let mut m: Vec<u8> = (0..rows * kb).flat_map(|_| iq::made_up(ty, next)).collect();
        m.resize(m.len() + 4096, 0);
        m
    }
    #[test] fn rows_as_the_file_describes_them() {
        let mut next = dice(3);
        for ty in ALL { for kb in [9, 20] {
            let (n, k) = (37, kb * 256);
            let m = made_up(ty, n, kb, &mut next);
            let xs: Vec<Vec<f32>> = (0..FEW).map(|_| (0..k).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let mut got = vec![0f32; n - 2];
            unsafe { rows(ty, &[(m.as_ptr(), &[got.as_mut_ptr()])], k, 2, n, &[xs[0].as_ptr()]) };
            for r in 2..n {
                let w: Vec<f64> = m[r * kb * block(ty)..(r + 1) * kb * block(ty)].chunks_exact(block(ty)).flat_map(|b| plain(ty, b)).collect();
                let (sum, size) = w.iter().zip(&xs[0]).fold((0f64, 0f64), |a, (w, x)| (a.0 + w * *x as f64, a.1 + (w * *x as f64).abs()));
                assert!(size > 0.0 && (sum - got[r - 2] as f64).abs() < size * 2e-7, "type {ty}, row {r}: {} instead of {sum}", got[r - 2]);
            }
            // Exercise every decode width, including an odd number of rows
            // and a nonzero starting row, with the same FP32 reduction.
            for count in 2..=FEW {
                let mut many = vec![vec![0f32; n - 2]; count];
                let inputs: Vec<_> = xs[..count].iter().map(|x| x.as_ptr()).collect();
                let outputs: Vec<_> = many.iter_mut().map(|y| y.as_mut_ptr()).collect();
                unsafe { rows(ty, &[(m.as_ptr(), &outputs)], k, 2, n, &inputs) };
                for (x, y) in xs.iter().zip(&many) {
                    unsafe { rows(ty, &[(m.as_ptr(), &[got.as_mut_ptr()])], k, 2, n, &[x.as_ptr()]) };
                    assert!(got.iter().zip(y).all(|(a, b)| a.to_bits() == b.to_bits()), "type {ty}: one vector and {count} differ");
                }
            }
        } }
    }
    #[test] fn avx2_batches_match_gemm() {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) { return; }
        let mut next = dice(91);
        for ty in ALL { for kb in [9, 20] {
            let m = made_up(ty, 23, kb, &mut next);
            let xs: Vec<Vec<f32>> = (0..FEW).map(|_| (0..kb * 256).map(|_| (next() % 20001) as f32 * 0.001 - 10.0).collect()).collect();
            let x: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let mut reference = [[0f32; 21]; FEW];
            let y = reference.each_mut().map(|r| r.as_mut_ptr());
            unsafe { by_type!(ty, w256::gemm(m.as_ptr(), kb, 1, 22, &x, &y, &mut vec![])); }
            for n in 2..=FEW {
                let mut got = [[0f32; 21]; FEW];
                let y = got.each_mut().map(|r| r.as_mut_ptr());
                unsafe { by_type!(ty, w256::few(m.as_ptr(), kb, 1, 22, &x[..n], &y[..n])); }
                for i in 0..n {
                    assert_eq!(got[i].map(f32::to_bits), reference[i].map(f32::to_bits), "type {ty}, {kb} blocks, {n} vectors");
                }
            }
        } }
    }
    /// Errors against f64, relative to the size of the exact sums, of the byte-wise code and of the one before: `accuracy -- --nocapture`.
    #[test] fn accuracy() {
        if !wide() || !bytewise(IQ2_XS) { return; }
        let (mut news, mut olds) = (0.0, 0.0);
        let mut next = dice(17);
        let mut even = || (next() % 2000001) as f64 / 1e6 - 1.0;
        for ty in [IQ2_XXS, IQ2_XS] { for (name, power) in [("even", 1), ("a few large ones", 9), ("many tiny ones", 25)] {
            let (n, k, kb) = (2304, 5120, 20);
            let m = made_up(ty, n, kb, &mut dice(power as u32));
            let x: Vec<f32> = (0..k).map(|_| (even().powi(power) * 7.3) as f32).collect();
            let want: Vec<f64> = (0..n).map(|r| m[r * kb * block(ty)..(r + 1) * kb * block(ty)].chunks_exact(block(ty)).flat_map(|b| plain(ty, b)).zip(&x).map(|(w, x)| w * *x as f64).sum()).collect();
            let size = (want.iter().map(|w| w * w).sum::<f64>() / n as f64).sqrt();
            let off = |old: bool| {
                let mut y = vec![0f32; n];
                unsafe {
                    let mut to = vec![std::mem::zeroed::<__m512>(); kb * w512::DIGITS / 16];
                    let (to, y) = (to.as_mut_ptr() as *mut f32, y.as_mut_ptr());
                    if old { w512::turn(x.as_ptr(), kb, to); by_type!(ty, w512::few_one(m.as_ptr(), kb, 0, n, to, y)); } else { w512::digits(x.as_ptr(), kb, to); if ty == IQ2_XS { w512::dense_one::<IQ2_XS>(m.as_ptr(), kb, 0, n, to, y) } else { w512::dense_one::<IQ2_XXS>(m.as_ptr(), kb, 0, n, to, y) } }
                }
                ((0..n).map(|r| (y[r] as f64 - want[r]).powi(2)).sum::<f64>() / n as f64).sqrt() / size
            };
            let (new, old) = (off(false), off(true));
            println!("type {ty}, {name}: off by {new:.2e}, before {old:.2e}");
            (news, olds) = (news + new, olds + old);
        } }
        assert!(news < olds, "less exact than before");
    }
    /// What one core can do with weights from its own cache: `cargo test --release deepseek::raw::tests::speed -- --ignored --nocapture`.
    #[test] #[ignore] fn speed() {
        crate::cpu::pin(2);
        let mut next = dice(5);
        for ty in ALL { for kb in [20, 9] {
            let n = 192;
            let m = made_up(ty, n, kb, &mut next);
            let xs: Vec<Vec<f32>> = (0..2).map(|_| (0..kb * 256).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let mut y = vec![vec![0f32; n]; 2];
            let mut time = |t: usize, old: bool| {
                let (x, y): (Vec<_>, Vec<_>) = (0..t).map(|i| (xs[i].as_ptr(), y[i].as_mut_ptr())).unzip();
                (0..200).map(|_| { let s = std::time::Instant::now(); unsafe { if old { gemm(ty, m.as_ptr(), kb * 256, 0, n, &x, &y) } else { rows(ty, &[(m.as_ptr(), &y)], kb * 256, 0, n, &x) } }; s.elapsed().as_secs_f64() }).fold(1.0, f64::min)
            };
            let (a, b, c) = (time(1, false), time(2, false), time(2, true));
            let gb = (n * kb * block(ty)) as f64 / 1e9;
            println!("type {ty}, {kb:2} blocks: 1 token {:.1} GB/s ({:.1} ns per block), 2 tokens {:.1} GB/s, many {:.1}; all 16 cores {:.0} GB/s", gb / a, a * 1e9 / (n * kb) as f64, gb / b, gb / c, 16.0 * gb / a);
        } }
    }
    #[test] fn both_kinds_of_code_agree() {
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut next = dice(8);
        for ty in ALL {
            let m = made_up(ty, 33, 9, &mut next);
            let x: Vec<Vec<f32>> = (0..3).map(|_| (0..2304).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let xp: Vec<_> = x.iter().map(|x| x.as_ptr()).collect();
            let (mut a, mut b) = (vec![vec![0f32; 33]; 4], vec![vec![0f32; 33]; 4]);
            let ap: Vec<_> = a.iter_mut().map(|y| y.as_mut_ptr()).collect();
            let bp: Vec<_> = b.iter_mut().map(|y| y.as_mut_ptr()).collect();
            unsafe {
                rows(ty, &[(m.as_ptr(), &ap[3..])], 2304, 0, 33, &xp[..1]); by_type!(ty, w256::rows(m.as_ptr(), 9, 0, 33, xp[0], bp[3]));
                by_type!(ty, w512::gemm(m.as_ptr(), 9, 0, 33, &xp, &ap[..3], &mut vec![])); by_type!(ty, w256::gemm(m.as_ptr(), 9, 0, 33, &xp, &bp[..3], &mut vec![]));
            }
            assert!(a.concat().iter().all(|v| v.is_finite() && *v != 0.0));
            same(&a[..3].concat(), &b[..3].concat(), &format!("type {ty}"));
            let most = b[3].iter().fold(0f32, |m, v| m.max(v.abs()));
            assert!(a[3].iter().zip(&b[3]).all(|(a, b)| (a - b).abs() < most * 1e-6), "type {ty}");
        }
    }
}
