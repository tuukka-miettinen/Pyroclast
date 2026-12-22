// Experts in the "i-quants" of files with 2 to 3 bits per weight (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S; a GSQ-RCO file has
// another one of them in every block) as the kernels want them, and the maths of those that are not in VRAM.
//
// The file has blocks of 256 weights. Weights come in groups of 8 (IQ1_M, IQ2_*) or of 4 (IQ3_*): an index picks the sizes of a
// group's weights from a codebook (grids.rs) and a bit per weight says which are negative; 16 or 32 weights share a scale 2s + 1
// with an s of 3 or 4 bits, the block one f16.
// Here the same numbers lie sorted by kind in the tiles of the other formats, in blocks of 32 weights, and nothing is rounded. A
// matrix of n weights:
//   8 bytes per block: the indices. Groups of 8: four u16, the numbers of entries of grids::eight(), where the codebooks of all
//     such formats follow each other. Groups of 4: eight bytes, the low 8 bits of the numbers of entries of grids::four()
//   4 bytes per block: bit i is set if weight i is negative
//   2 bytes per block: s of the first and of the second 16 weights, 4 bits each; then, with groups of 4, the ninth bits of the indices
//   4 bytes per 256 weights of a row, row by row: an f32, the block's f16 times what its format multiplies every weight by
// A weight is its entry's byte * (2s + 1) * that f32: as in the file, exact in f32.
use super::experts::{glu, pair_row, H, M, PIECES};
use super::grids::{self, M_AT, S_AT, X3_AT, XS_AT};
use super::{avx2, avx512};
use crate::cpu::wide;
use crate::gguf::{f16_to_f32, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS};
use std::sync::OnceLock;

/// How the groups of a matrix are found: 8 weights per index; 4 with IQ3_S's codebook; 4 with IQ3_XXS's.
pub const EIGHT: usize = 0;
pub const FOUR: usize = 1;
pub const FOUR_X: usize = 2;
pub fn form(ty: u32) -> Option<usize> { match ty { IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S => Some(EIGHT), IQ3_S => Some(FOUR), IQ3_XXS => Some(FOUR_X), _ => None } }
/// The kind of a block's experts: the form of gate and up, and three times that of down.
pub fn kind(up: usize, down: usize) -> u8 { (up + 3 * down) as u8 }

/// Where the parts of a matrix of `n` weights begin (after the indices, at 0), and its size.
pub const fn sgn_at(n: usize) -> usize { n / 4 }
pub const fn meta_at(n: usize) -> usize { n / 4 + n / 8 }
pub const fn unit_at(n: usize) -> usize { n / 4 + n / 8 + n / 16 }
pub const fn size(n: usize) -> usize { unit_at(n) + n / 64 }
pub const N1: usize = 2 * M * H;
pub const N2: usize = H * M;
/// One expert, the same bytes in RAM and in VRAM: gate and up in one matrix of 1024 rows (32 of gate, 32 of up, and so on), then down.
/// Every kind takes the same room: 3.625 bits per weight.
pub const DOWN_AT: usize = size(N1);
pub const SLOT: usize = DOWN_AT + size(N2);
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert. Measured with the test `speed` on a
/// Ryzen 9 7950X3D (16 threads, AVX-512), between experts in groups of 8 weights (27 and 3.5) and in groups of 4 (40 and 3.5).
pub const COST: (f64, f64) = (40.0, 3.5);

/// The codebooks as the processor reads them, with room behind them so that no index of whatever bytes leads outside.
pub struct Grids { pub four: Vec<u32>, pub eight: Vec<u64> }
pub fn tables() -> &'static Grids {
    static G: OnceLock<Grids> = OnceLock::new();
    G.get_or_init(|| { let (mut four, mut eight) = (grids::four(), grids::eight()); four.resize(1024, 0); eight.resize(65536, 0); Grids { four, eight } })
}

/// 256 weights as the file has them, sorted: of every 32 the indices, the signs and the two bytes with the scales; and the f32.
pub struct Block { pub idx: [[u8; 8]; 8], pub sgn: [u32; 8], pub meta: [u16; 8], pub unit: f32 }
pub fn bytes(ty: u32) -> usize { match ty { IQ1_M => 56, IQ2_XXS => 66, IQ2_XS => 74, IQ2_S => 82, IQ3_XXS => 98, IQ3_S => 110, _ => unreachable!() } }
/// Seven bits of signs and the eighth, which makes the number of negative weights even.
fn signs(s: u32) -> u32 { let s = s & 127; s | (s.count_ones() & 1) << 7 }
pub fn read(ty: u32, b: &[u8]) -> Block {
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]]));
    let two = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as u32;
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let mut r = Block { idx: [[0; 8]; 8], sgn: [0; 8], meta: [0; 8], unit: 0.0 };
    // group `l` of 8 weights of block `c` is entry `e`
    let entry = |r: &mut Block, c: usize, l: usize, e: usize| r.idx[c][l * 2..l * 2 + 2].copy_from_slice(&(e as u16).to_le_bytes());
    for c in 0..8 {
        match ty {
            // per 32 weights: four indices, then four times 7 bits of signs and the scale
            IQ2_XXS => {
                let aux = word(6 + c * 8);
                for l in 0..4 { entry(&mut r, c, l, b[2 + c * 8 + l] as usize); r.sgn[c] |= signs(aux >> (7 * l)) << (8 * l); }
                r.meta[c] = ((aux >> 28) * 17) as u16;
            }
            // per 8 weights: 9 bits of index, 7 of signs; a scale per 16 weights behind them all
            IQ2_XS => {
                for l in 0..4 { let q = two(2 + c * 8 + l * 2); entry(&mut r, c, l, XS_AT + (q & 511) as usize); r.sgn[c] |= signs(q >> 9) << (8 * l); }
                r.meta[c] = b[66 + c] as u16;
            }
            // the low bytes of all indices, the signs, two more bits per index, a scale per 16 weights
            IQ2_S => {
                for l in 0..4 { entry(&mut r, c, l, S_AT + (b[2 + c * 4 + l] as usize | (b[66 + c] as usize) << (8 - 2 * l) & 0x300)); }
                r.sgn[c] = word(34 + c * 4);
                r.meta[c] = b[74 + c] as u16;
            }
            // the indices of all groups of 4, then per 32 weights four times 7 bits of signs and the scale
            IQ3_XXS => {
                let aux = word(66 + c * 4);
                r.idx[c].copy_from_slice(&b[2 + c * 8..10 + c * 8]);
                for l in 0..4 { r.sgn[c] |= signs(aux >> (7 * l)) << (8 * l); }
                r.meta[c] = ((aux >> 28) * 17) as u16;
            }
            // the low bytes of all indices, their ninth bits, the signs, a scale per 32 weights
            IQ3_S => {
                r.idx[c].copy_from_slice(&b[2 + c * 8..10 + c * 8]);
                r.sgn[c] = word(74 + c * 4);
                r.meta[c] = (b[106 + c / 2] >> (4 * (c % 2)) & 15) as u16 * 17 | (b[66 + c] as u16) << 8;
            }
            // IQ1_M. The low bytes of all indices; per 8 weights three more bits and whether an eighth is added or taken off; per 16
            // weights 3 bits of scale, and the block's f16 in what is left of those four u16
            _ => {
                for l in 0..4 { let h = (b[32 + c * 2 + l / 2] >> (4 * (l % 2))) as usize; entry(&mut r, c, l, M_AT + ((h & 15) << 8 | b[c * 4 + l] as usize)); }
                let sc = two(48 + c / 2 * 2) >> (6 * (c % 2));
                r.meta[c] = (sc & 7 | (sc >> 3 & 7) << 4) as u16;
            }
        }
    }
    r.unit = match ty {
        IQ1_M => f16_to_f32((two(48) >> 12 | two(50) >> 8 & 0xF0 | two(52) >> 4 & 0xF00 | two(54) & 0xF000) as u16) * 0.125,
        IQ3_S => half(0),
        IQ3_XXS => half(0) * 0.25,
        _ => half(0) * 0.125,
    };
    r
}
/// Puts a block in its place. `at(c)`: the number of the row's block of 32 weights `c`; `sup`: that of its 256 weights.
/// Indices, signs, scales and the f32 may lie in different memory: `to` has the four beginnings.
pub unsafe fn store(b: &Block, to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) {
    (to[3].add(sup * 4) as *mut f32).write_unaligned(b.unit);
    for c in 0..8 {
        let k = at(c);
        std::ptr::copy_nonoverlapping(b.idx[c].as_ptr(), to[0].add(k * 8), 8);
        (to[1].add(k * 4) as *mut u32).write_unaligned(b.sgn[c]);
        (to[2].add(k * 2) as *mut u16).write_unaligned(b.meta[c]);
    }
}
pub fn parts(m: *mut u8, n: usize) -> [*mut u8; 4] { unsafe { [m, m.add(sgn_at(n)), m.add(meta_at(n)), m.add(unit_at(n))] } }

/// A matrix of `n` weights and how its groups are found.
#[derive(Clone, Copy)]
pub struct Matrix { pub m: *const u8, pub n: usize, pub form: usize }
impl Matrix {
    /// What block `b` of 32 weights says: a byte per weight as four u64 (its size; IQ1_M's have their sign), bit i set if weight i
    /// is negative, and the two bytes with the scales.
    #[inline(always)]
    pub unsafe fn raw(&self, g: &Grids, b: usize) -> ([u64; 4], u32, usize) {
        let idx = self.m.add(b * 8);
        let meta = (self.m.add(meta_at(self.n) + b * 2) as *const u16).read_unaligned() as usize;
        let w = if self.form == EIGHT {
            std::array::from_fn(|l| *g.eight.get_unchecked((idx.add(l * 2) as *const u16).read_unaligned() as usize))
        } else {
            let base = if self.form == FOUR_X { X3_AT } else { 0 };
            let e = |j: usize| *g.four.get_unchecked(base + (*idx.add(j) as usize | (meta >> (8 + j) & 1) << 8)) as u64;
            std::array::from_fn(|l| e(l * 2) | e(l * 2 + 1) << 32)
        };
        (w, (self.m.add(sgn_at(self.n) + b * 4) as *const u32).read_unaligned(), meta)
    }
    /// What the first (`i` = 0) or the second 16 weights of a block are multiplied by. `unit`: the f32 of their 256 weights.
    #[inline(always)]
    pub fn scale(meta: usize, i: usize, unit: f32) -> f32 { unit * (2 * (meta >> (4 * i) & 15) + 1) as f32 }
    /// The f32 of the 256 weights that block `c` of row `row` is part of; a row has `kb` blocks.
    #[inline(always)]
    pub unsafe fn unit(&self, row: usize, c: usize, kb: usize) -> f32 { (self.m.add(unit_at(self.n) + (row * (kb / 8) + c / 8) * 4) as *const f32).read_unaligned() }
    /// Weight `i` of block `b`.
    pub unsafe fn weight(&self, b: usize, i: usize, unit: f32) -> f32 {
        let (w, s, meta) = self.raw(tables(), b);
        let v = (w[i / 8] >> (i % 8 * 8)) as i8 as f32 * Self::scale(meta, i / 16, unit);
        if s >> i & 1 != 0 { -v } else { v }
    }
}
/// The weights of a block of the file.
pub fn values(ty: u32, b: &[u8]) -> Vec<f32> {
    let (k, mut m) = (read(ty, b), vec![0u8; size(256)]);
    unsafe { store(&k, parts(m.as_mut_ptr(), 256), 0, |c| c) };
    let x = Matrix { m: m.as_ptr(), n: 256, form: form(ty).unwrap() };
    (0..256).map(|i| unsafe { x.weight(i / 32, i % 32, k.unit) }).collect()
}
/// A block of the file with whatever in it, and a scale as files have them. `next` gives random bits.
pub fn made_up(ty: u32, next: &mut impl FnMut() -> u32) -> Vec<u8> {
    let mut b: Vec<u8> = (0..bytes(ty)).map(|_| next() as u8).collect();
    let d = crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6);
    if ty == IQ1_M { for i in 0..4 { b[49 + i * 2] = b[49 + i * 2] & 15 | (d >> (4 * i) & 15) as u8 * 16; } } else { b[..2].copy_from_slice(&d.to_le_bytes()); }
    b
}

// ---------------------------------------------------------------- weights of another format, rounded
/// For every four sizes 1, 3 .. 15 the nearest entry of IQ3_S's codebook.
fn near() -> &'static [u16] {
    static N: OnceLock<Vec<u16>> = OnceLock::new();
    N.get_or_init(|| {
        let g = grids::four();
        (0..4096usize).map(|t| (0..512).min_by_key(|&e| (0..4).map(|j| { let d = (2 * (t >> (3 * j) & 7) + 1) as i32 - (g[e] >> (8 * j) & 255) as i32; d * d }).sum::<i32>()).unwrap() as u16).collect()
    })
}
/// 256 weights as a file would have them if they were its numbers in IQ3_S, but with a scale for every 16 of them. Rounds, so only
/// for the draft head, whose guesses are all checked.
pub fn round(w: &[f32]) -> Block {
    let (near, g) = (near(), &tables().four);
    let mut r = Block { idx: [[0; 8]; 8], sgn: [0; 8], meta: [0; 8], unit: 0.0 };
    // the step that makes the largest weight of 16 the largest size, 15; the largest of these steps gets s = 15
    let step: Vec<f32> = w.chunks_exact(16).map(|p| p.iter().fold(0f32, |a, x| a.max(x.abs())) / 15.0).collect();
    r.unit = step.iter().fold(0f32, |a, &x| a.max(x)) / 31.0;
    if !(r.unit > 0.0 && r.unit.is_finite()) { r.unit = 0.0; return r; }
    for (h, p) in w.chunks_exact(16).enumerate() {
        let s0 = (((step[h] / r.unit - 1.0) * 0.5).round() as i32).clamp(0, 15);
        let mut best = (f32::MAX, 0u16, [0u16; 4]);
        for s in (s0 - 1).max(0)..=(s0 + 1).min(15) {
            let scale = r.unit * (2 * s + 1) as f32;
            let (mut err, mut e) = (0f32, [0u16; 4]);
            for (j, q) in p.chunks_exact(4).enumerate() {
                let t = (0..4).fold(0usize, |a, i| a | ((((q[i].abs() / scale - 1.0) * 0.5).round() as i32).clamp(0, 7) as usize) << (3 * i));
                e[j] = near[t];
                for i in 0..4 { err += (q[i].abs() - scale * (g[e[j] as usize] >> (8 * i) & 255) as f32).powi(2); }
            }
            if err < best.0 { best = (err, s as u16, e); }
        }
        let (c, at) = (h / 2, h % 2);
        r.meta[c] |= best.1 << (4 * at);
        for j in 0..4 {
            r.idx[c][at * 4 + j] = best.2[j] as u8;
            r.meta[c] |= (best.2[j] >> 8) << (8 + at * 4 + j);
        }
        for (i, x) in p.iter().enumerate() { if *x < 0.0 { r.sgn[c] |= 1 << (at * 16 + i); } }
    }
    r
}

// ---------------------------------------------------------------- experts that are not in VRAM, FP32 sums
/// 32 rows from row `q` on, times x.
unsafe fn rows32<const KB: usize>(m: Matrix, q: usize, x: *const f32, out: &mut [f32; 32]) { if wide() { avx512::i_rows32::<KB>(m, q, x, out) } else { avx2::i_rows32::<KB>(m, q, x, out) } }
/// Y[t][r] = W[r] . X[t] for up to 32 tokens.
unsafe fn gemm<const KB: usize>(m: Matrix, x: &[*const f32], rows: usize, y: &[*mut f32]) { if wide() { avx512::i_gemm::<KB>(m, x, rows, y) } else { avx2::i_gemm::<KB>(m, x, rows, y) } }
pub fn up(e: *const u8, kind: usize) -> Matrix { Matrix { m: e, n: N1, form: kind % 3 } }
pub fn down(e: *const u8, kind: usize) -> Matrix { Matrix { m: unsafe { e.add(DOWN_AT) }, n: N2, form: kind / 3 } }

/// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
pub unsafe fn layer1(e: *const u8, kind: usize, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        rows32::<64>(up(e, kind), pair_row(0, b), x, &mut g);
        rows32::<64>(up(e, kind), pair_row(1, b), x, &mut u);
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
/// Piece `q` of the second layer.
pub unsafe fn layer2(e: *const u8, kind: usize, mid: *const f32, q: usize, out: *mut f32) {
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) { rows32::<16>(down(e, kind), b, mid, &mut *(out.add(b) as *mut [f32; 32])); }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
pub unsafe fn expert(e: *const u8, kind: usize, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    gemm::<64>(up(e, kind), x, 2 * M, &both);
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(32) { glu(b.add(pair_row(0, r)), b.add(pair_row(1, r)), b.add(2 * M + r), 32); }
        b.add(2 * M) as *const f32
    }).collect();
    gemm::<16>(down(e, kind), &mid, H, out);
}

#[cfg(test)]
pub mod tests {
    use super::super::experts::place;
    use super::super::grids::{IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, LEVELS2, LEVELS3X};
    use super::*;
    const ALL: [u32; 6] = [IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S];
    /// The weights of a block of the file, straight from the description of the formats: weight by weight, as ggml reads them.
    pub fn plain(ty: u32, b: &[u8]) -> Vec<f64> {
        let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]])) as f64;
        let two = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as usize;
        let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap()) as usize;
        // of 7 bits of signs: weight j of the 8; the last one's makes the number of negative ones even
        let seven = |s: usize, j: usize| { let s = s & 127; if (s | (s.count_ones() as usize & 1) << 7) >> j & 1 != 0 { -1.0 } else { 1.0 } };
        let bit = |s: usize, j: usize| if s >> j & 1 != 0 { -1.0 } else { 1.0 };
        let l2 = |t: &[u16], e: usize, j: usize| LEVELS2[(t[e] >> (2 * j) & 3) as usize] as f64;
        (0..256).map(|i| {
            let (ib, l, j) = (i / 32, i % 32 / 8, i % 8);
            match ty {
                IQ2_XXS => { let aux = word(6 + ib * 8); half(0) * (0.5 + (aux >> 28) as f64) * 0.25 * l2(&IQ2XXS, b[2 + ib * 8 + l] as usize, j) * seven(aux >> (7 * l), j) }
                IQ2_XS => { let (q, sc) = (two(2 + (4 * ib + l) * 2), b[66 + ib]); half(0) * (0.5 + (if l < 2 { sc & 15 } else { sc >> 4 }) as f64) * 0.25 * l2(&IQ2XS, q & 511, j) * seven(q >> 9, j) }
                IQ2_S => {
                    let (e, sc) = (b[2 + 4 * ib + l] as usize | (b[66 + ib] as usize) << (8 - 2 * l) & 0x300, b[74 + ib]);
                    half(0) * (0.5 + (if l < 2 { sc & 15 } else { sc >> 4 }) as f64) * 0.25 * l2(&IQ2S, e, j) * bit(b[34 + 4 * ib + l] as usize, j)
                }
                IQ3_XXS => { let aux = word(66 + 4 * ib); half(0) * (0.5 + (aux >> 28) as f64) * 0.5 * LEVELS3X[(IQ3XXS[b[2 + 8 * ib + 2 * l + j / 4] as usize] >> (3 * (j % 4)) & 7) as usize] as f64 * seven(aux >> (7 * l), j) }
                IQ3_S => {
                    let qh = b[66 + ib] as usize;
                    let e = b[2 + 8 * ib + 2 * l + j / 4] as usize | if j < 4 { qh << (8 - 2 * l) & 256 } else { qh << (7 - 2 * l) & 256 };
                    half(0) * (1 + 2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 15)) as f64 * (2 * (IQ3S[e] >> (3 * (j % 4)) & 7) + 1) as f64 * bit(b[74 + 4 * ib + l] as usize, j)
                }
                _ => {
                    let sc: Vec<usize> = (0..4).map(|k| two(48 + k * 2)).collect();
                    let d = f16_to_f32((sc[0] >> 12 | sc[1] >> 8 & 0xF0 | sc[2] >> 4 & 0xF00 | sc[3] & 0xF000) as u16) as f64;
                    let h = b[32 + 2 * ib + l / 2] as usize;
                    let e = b[4 * ib + l] as usize | h << (if l % 2 == 0 { 8 } else { 4 }) & 0x700;
                    let delta = if h & (if l % 2 == 0 { 0x08 } else { 0x80 }) != 0 { -0.125 } else { 0.125 };
                    d * (2 * (sc[ib / 2] >> (6 * (ib % 2) + 3 * (l / 2)) & 7) + 1) as f64 * ((IQ1S[e] >> (2 * j) & 3) as f64 - 1.0 + delta)
                }
            }
        }).collect()
    }
    /// A slot with an expert of made-up weights whose gate and up are of type `a` and whose down is of type `d`; its three matrices, plain.
    pub fn made_up_expert(a: u32, d: u32, next: &mut impl FnMut() -> u32) -> (Vec<u8>, Vec<Vec<f64>>) {
        let (mut e, mut want) = (vec![0u8; SLOT], vec![]);
        for which in 0..3 {
            let (ty, k, rows, at, n) = if which < 2 { (a, H, M, 0, N1) } else { (d, M, H, DOWN_AT, N2) };
            let mut w = vec![];
            for r in 0..rows {
                for s in 0..k / 256 {
                    let b = made_up(ty, next);
                    w.extend(plain(ty, &b));
                    let q = if which < 2 { pair_row(which, r) } else { r };
                    unsafe { store(&read(ty, &b), parts(e.as_mut_ptr().add(at), n), q * (k / 256) + s, |c| place(q, s * 8 + c, k / 32)) };
                }
            }
            want.push(w);
        }
        (e, want)
    }
    #[test] fn weights_as_in_the_file() {
        let mut seed = 3u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        assert_eq!(grids::four().len(), 768);
        assert_eq!(grids::eight().len(), M_AT + 4096);
        // the GPU's kernels make a byte negative by turning its bits over and adding one, four bytes in a word: no size may be 0
        assert!(grids::four().iter().all(|e| e.to_le_bytes().iter().all(|b| *b != 0)) && grids::eight().iter().all(|e| e.to_le_bytes().iter().all(|b| *b != 0)));
        for ty in ALL {
            for _ in 0..500 {
                let b = made_up(ty, &mut next);
                let (got, want) = (values(ty, &b), plain(ty, &b));
                for i in 0..256 { assert!(got[i] as f64 == want[i], "type {ty}, weight {i}: {} instead of {}", got[i], want[i]); }
                assert!(want.iter().any(|x| *x != 0.0));
            }
        }
    }
    /// Weights of a real file against what gguf-py makes of the same blocks: `PYROCLAST_IQ_FILE` is the file (its first part),
    /// `PYROCLAST_IQ_REF` a folder of files NAME.BLOCK.f32 with the weights of tensor NAME from its block BLOCK on, which
    /// tools/gguf_weights.py writes. `cargo test --release iq::tests::real_files -- --ignored --nocapture`
    #[test] #[ignore] fn real_files() {
        use super::super::kq;
        use crate::gguf::{Aligned, Gguf, IQ4_XS, Q4_K, Q5_K, Q6_K};
        let (Ok(file), Ok(dir)) = (std::env::var("PYROCLAST_IQ_FILE"), std::env::var("PYROCLAST_IQ_REF")) else { panic!("set PYROCLAST_IQ_FILE and PYROCLAST_IQ_REF") };
        let g = Gguf::open(std::path::Path::new(&file)).unwrap();
        let (mut buf, mut seen) = (Aligned::new(), std::collections::BTreeSet::new());
        let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|f| f.unwrap().path()).collect();
        names.sort();
        for path in names {
            let Some(stem) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_suffix(".f32")) else { continue };
            let (name, first) = stem.rsplit_once('.').unwrap();
            let (t, first) = (g.tensor(name).unwrap(), first.parse::<usize>().unwrap());
            let exact = form(t.ty).is_some() || t.ty == IQ4_XS;
            if !exact && !matches!(t.ty, Q4_K | Q5_K | Q6_K) { continue; }
            let want: Vec<f32> = std::fs::read(&path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
            let d = g.read(t, first * 256, want.len(), &mut buf).unwrap();
            let got: Vec<f32> = if form(t.ty).is_some() { d.chunks_exact(bytes(t.ty)).flat_map(|b| values(t.ty, b)).collect() } else { d.chunks_exact(kq::bytes(t.ty)).flat_map(|b| kq::values(t.ty, b)).collect() };
            assert_eq!(got.len(), want.len(), "{name}");
            let (mut other, mut worst, mut top) = (0, 0f32, 0f32);
            for (a, b) in got.iter().zip(&want) { other += (a.to_bits() != b.to_bits() && !(*a == 0.0 && *b == 0.0)) as usize; worst = worst.max((a - b).abs()); top = top.max(b.abs()); }
            println!("{name:36} type {:2}, {} weights from block {first}: {other} differ, by {:.1e} of the largest at most", t.ty, got.len(), worst / top);
            assert!(top > 0.0 && if exact { other == 0 } else { worst <= top * 1e-6 }, "{name}");
            seen.insert(t.ty);
        }
        println!("types seen: {seen:?}");
        assert!(!seen.is_empty(), "no file in {dir} is of a type that is read here");
    }
    #[test] fn rounding() {
        let mut seed = 11u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let back = |w: &[f32]| -> Vec<f32> {
            let (k, mut m) = (round(w), vec![0u8; size(256)]);
            unsafe { store(&k, parts(m.as_mut_ptr(), 256), 0, |c| c) };
            let x = Matrix { m: m.as_ptr(), n: 256, form: FOUR };
            (0..256).map(|i| unsafe { x.weight(i / 32, i % 32, k.unit) }).collect()
        };
        let off = |w: &[f32], r: &[f32]| { let (mut e, mut a) = (0f64, 0f64); for (x, y) in w.iter().zip(r) { e += (*x as f64 - *y as f64).powi(2); a += (*x as f64).powi(2); } (e / a).sqrt() };
        // nothing at all stays nothing
        assert!(back(&[0.0; 256]).iter().all(|x| *x == 0.0));
        // weights like a model's: sums of a few random numbers, rows of different size
        let (mut worst, mut mean) = (0f64, 0f64);
        for round in 0..200 {
            let size = 0.01 * (1 + round % 7) as f32;
            let w: Vec<f32> = (0..256).map(|i| (0..6).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).sum::<f32>() * size * if i / 16 % 5 == 0 { 0.3 } else { 1.0 }).collect();
            let e = off(&w, &back(&w));
            worst = worst.max(e);
            mean += e / 200.0;
        }
        println!("rounded to IQ3_S with a scale per 16 weights: off by {:.1} % on average, {:.1} % at worst", mean * 100.0, worst * 100.0);
        assert!(mean < 0.16 && worst < 0.22, "{mean} {worst}");
        // what IQ3_S itself can say comes back nearly as it was
        let mut all = 0f64;
        for _ in 0..200 {
            let w = values(IQ3_S, &made_up(IQ3_S, &mut next));
            all += off(&w, &back(&w)) / 200.0;
        }
        println!("weights that were IQ3_S: off by {:.1} %", all * 100.0);
        assert!(all < 0.12, "{all}");
    }
    #[test] fn one_token_or_many() {
        let mut seed = 1u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for (a, d) in [(IQ1_M, IQ2_XXS), (IQ2_XXS, IQ3_S), (IQ2_XS, IQ2_S), (IQ2_S, IQ3_XXS), (IQ3_XXS, IQ2_XS), (IQ3_S, IQ3_S)] {
            let (e, want) = made_up_expert(a, d, &mut next);
            let kind = kind(form(a).unwrap(), form(d).unwrap()) as usize;
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let mut many = vec![vec![0f32; H]; 5];
            unsafe { expert(e.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for (x, y) in xs.iter().zip(&many) {
                let row = |w: &[f64], r: usize| (0..H).map(|i| w[r * H + i] * x[i] as f64).sum::<f64>();
                let mid: Vec<f64> = (0..M).map(|r| { let g = row(&want[0], r); g / (1.0 + (-g).exp()) * row(&want[1], r) }).collect();
                let out: Vec<f64> = (0..H).map(|r| (0..M).map(|i| want[2][r * M + i] * mid[i]).sum()).collect();
                let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
                assert!(top > 1e-4, "the made-up expert says nothing: {top}");
                let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
                unsafe { for q in 0..16 { layer1(e.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * 4e-6 && (out[r] - one[r] as f64).abs() < top * 4e-6, "types {a} and {d}, {r}: {} {} {}", out[r], y[r], one[r]); }
            }
        }
    }
    #[test] fn both_kinds_of_kernels_agree() {
        use crate::cpu::tests::same;
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut seed = 5u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for (a, d) in [(IQ1_M, IQ2_XXS), (IQ2_XS, IQ2_S), (IQ3_XXS, IQ3_S), (IQ3_S, IQ3_XXS)] {
            let (e, _) = made_up_expert(a, d, &mut next);
            let kind = kind(form(a).unwrap(), form(d).unwrap()) as usize;
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
            let xp: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
            let run = |wide: bool| unsafe {
                let mut one = vec![[0f32; 32]; 2 * M / 32];
                let mut many = vec![vec![0f32; 2 * M]; 5];
                let to: Vec<_> = many.iter_mut().map(|y| y.as_mut_ptr()).collect();
                let mut low = vec![[0f32; 32]; H / 32];
                let (u, w) = (up(e.as_ptr(), kind), down(e.as_ptr(), kind));
                if wide {
                    for (i, o) in one.iter_mut().enumerate() { avx512::i_rows32::<64>(u, i * 32, xp[0], o); }
                    avx512::i_gemm::<64>(u, &xp, 2 * M, &to);
                    for (i, o) in low.iter_mut().enumerate() { avx512::i_rows32::<16>(w, i * 32, xp[1], o); }
                } else {
                    for (i, o) in one.iter_mut().enumerate() { avx2::i_rows32::<64>(u, i * 32, xp[0], o); }
                    avx2::i_gemm::<64>(u, &xp, 2 * M, &to);
                    for (i, o) in low.iter_mut().enumerate() { avx2::i_rows32::<16>(w, i * 32, xp[1], o); }
                }
                (one.concat(), many.concat(), low.concat())
            };
            let (x, y) = (run(true), run(false));
            assert!(x.0.iter().chain(&x.1).chain(&x.2).all(|v| v.is_finite() && *v != 0.0));
            same(&x.0, &y.0, &format!("rows32, types {a} and {d}")); same(&x.1, &y.1, &format!("gemm, types {a} and {d}")); same(&x.2, &y.2, &format!("rows32 of the second matrix, types {a} and {d}"));
        }
    }
}
