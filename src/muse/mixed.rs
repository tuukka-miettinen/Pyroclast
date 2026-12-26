// Matrices of files in which every tensor may have another format, 2 to 8 bits per weight: from the file's order into that of
// kernels/mix.h, where the four parts A, B, C and S are explained. Only the order changes, no number is rounded.
use crate::gguf::{f16_to_f32, IQ1_M, IQ1_S, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0};
use crate::qwen4::grids::{IQ1S, IQ2S, IQ2XS, IQ2XXS, IQ3S, IQ3XXS, LEVELS2, LEVELS3X};
use crate::qwen4::kq;

pub const ALL: [u32; 15] = [Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, Q2_0];
/// The format the kernels are told.
pub fn kernel_format(ty: u32) -> u32 { if ty == IQ1_S { IQ1_M } else { ty } }
/// Bytes of A, B and C per 32 weights, and of S per 256: MIX_A .. MIX_S in kernels/mix.h.
pub fn sizes(ty: u32) -> [usize; 4] {
    match ty {
        Q8_0 => [32, 0, 2, 0], Q2_K => [8, 0, 2, 4], Q3_K => [8, 4, 2, 2], Q4_K => [16, 0, 2, 4], Q5_K => [16, 4, 2, 4], Q6_K => [16, 8, 2, 2], IQ4_XS => [16, 0, 1, 2],
        IQ2_XXS => [8, 0, 0, 2], IQ2_XS => [8, 0, 1, 2], IQ2_S => [8, 0, 2, 2], IQ3_XXS => [8, 4, 0, 2], IQ3_S => [8, 4, 2, 2], IQ1_S | IQ1_M => [4, 2, 1, 2], Q2_0 => [8, 0, 2, 0],
        _ => unreachable!(),
    }
}
/// Where the parts of a matrix of `n` weights begin, and its size.
pub fn places(ty: u32, n: usize) -> [usize; 5] {
    let [a, b, c, s] = sizes(ty);
    let n = n / 32;
    [0, n * a, n * (a + b), n * (a + b + c), n * (a + b + c) + n / 8 * s]
}
pub fn size(ty: u32, n: usize) -> usize { places(ty, n)[4] }

/// 256 weights of the file in the parts' order: A, B and C of every 32, and S.
#[derive(Default)]
pub struct Cell { pub a: [[u8; 32]; 8], pub b: [[u8; 8]; 8], pub c: [[u8; 2]; 8], pub s: [u8; 4] }

/// 32 numbers of 4 bits, of 2 bits, or bit `bit` of each.
fn nibbles(q: &[u8], to: &mut [u8]) { for j in 0..16 { to[j] = q[j] & 15 | (q[j + 16] & 15) << 4; } }
fn pairs(q: &[u8], to: &mut [u8]) { for (i, x) in q.iter().enumerate() { to[i / 16 * 4 + i % 4] |= (x & 3) << (i % 16 / 4 * 2); } }
fn bits(is: impl Fn(usize) -> bool) -> u32 { (0..32).fold(0, |a, i| a | (is(i) as u32) << (i % 4 * 8 + i / 4)) }
fn signs(neg: u32) -> u32 { (0..32).fold(0, |a, i| a | (neg >> i & 1) << (15 - i / 2 + i % 2 * 16)) }
/// Signs of which the last of every 8 follows from the others; the four places get the bits of `spare`, the lowest at bit 16.
fn spare(neg: u32, spare: u32) -> u32 { (0..4).fold(signs(neg & 0x7F7F7F7F), |a, g| a | (spare >> g & 1) << (16 + 4 * g)) }

pub fn read(ty: u32, b: &[u8]) -> Cell {
    let mut r = Cell::default();
    let two = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as u32;
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    // four times seven signs, as IQ2_XXS and IQ3_XXS have them, a bit per weight; the places of the eighth stay empty
    let sevens = |x: u32| (0..4).fold(0u32, |a, l| a | (x >> (7 * l) & 127) << (8 * l));
    match ty {
        Q8_0 => for (c, x) in b.chunks_exact(34).enumerate() { r.c[c].copy_from_slice(&x[..2]); r.a[c].copy_from_slice(&x[2..]); },
        Q4_K | Q5_K | Q6_K | IQ4_XS => {
            let k = kq::read(ty, b);
            r.s = k.sup;
            r.c = k.sc;
            for (c, q) in k.q.chunks_exact(32).enumerate() {
                nibbles(q, &mut r.a[c]);
                r.b[c][..4].copy_from_slice(&bits(|i| q[i] & 16 != 0).to_le_bytes());
                r.b[c][4..].copy_from_slice(&bits(|i| q[i] & 32 != 0).to_le_bytes());
            }
        }
        Q2_K | Q3_K => { // 2 bits of 128 weights in 32 bytes, 32 weights side by side
            let at = if ty == Q2_K { 16 } else { 32 };
            for c in 0..8 {
                let q: [u8; 32] = std::array::from_fn(|i| b[at + c / 4 * 32 + i] >> (2 * (c % 4)) & 3);
                pairs(&q, &mut r.a[c]);
                if ty == Q3_K { r.b[c][..4].copy_from_slice(&bits(|i| b[i] >> c & 1 != 0).to_le_bytes()); }
            }
            if ty == Q2_K {
                for i in 0..16 { r.c[i / 2][i % 2] = b[i]; }
                r.s.copy_from_slice(&b[80..84]);
            } else {
                // 16 scales of 6 bits, less 32: the low four of i and i + 8 in byte i, the upper two of i, i + 4, i + 8, i + 12 in byte 8 + i % 4
                for i in 0..16 { r.c[i / 2][i % 2] = ((b[96 + i % 8] >> (i / 8 * 4) & 15 | (b[104 + i % 4] >> (i / 4 * 2) & 3) << 4) as i8 - 32) as u8; }
                r.s[..2].copy_from_slice(&b[108..110]);
            }
        }
        Q2_0 => for c in 0..8 { // 64 weights: an f16, then 2 bits each
            let x = &b[c / 2 * 18..][..18];
            r.c[c].copy_from_slice(&x[..2]);
            let q: [u8; 32] = std::array::from_fn(|i| { let i = c % 2 * 32 + i; x[2 + i / 4] >> (i % 4 * 2) & 3 });
            pairs(&q, &mut r.a[c]);
        },
        IQ2_XXS => {
            r.s[..2].copy_from_slice(&b[..2]);
            for c in 0..8 { let x = word(6 + c * 8); r.a[c][..4].copy_from_slice(&b[2 + c * 8..][..4]); r.a[c][4..8].copy_from_slice(&spare(sevens(x), x >> 28).to_le_bytes()); }
        }
        IQ2_XS => {
            r.s[..2].copy_from_slice(&b[..2]);
            for c in 0..8 {
                let q: [u32; 4] = std::array::from_fn(|l| two(2 + c * 8 + l * 2));
                for l in 0..4 { r.a[c][l] = q[l] as u8; }
                let (neg, high) = (0..4).fold((0, 0), |(n, h), l| (n | (q[l] >> 9) << (8 * l), h | (q[l] >> 8 & 1) << (3 - l)));
                r.a[c][4..8].copy_from_slice(&spare(neg, high).to_le_bytes());
                r.c[c][0] = b[66 + c];
            }
        }
        IQ2_S => {
            r.s[..2].copy_from_slice(&b[..2]);
            for c in 0..8 {
                let neg = word(34 + c * 4);
                r.a[c][..4].copy_from_slice(&b[2 + c * 4..][..4]);
                r.a[c][4..8].copy_from_slice(&signs(neg).to_le_bytes());
                r.c[c] = [b[66 + c], b[74 + c]];
            }
        }
        IQ3_XXS => {
            r.s[..2].copy_from_slice(&b[..2]);
            for c in 0..8 { let x = word(66 + c * 4); r.a[c][..8].copy_from_slice(&b[2 + c * 8..][..8]); r.b[c][..4].copy_from_slice(&spare(sevens(x), x >> 28).to_le_bytes()); }
        }
        IQ3_S => {
            r.s[..2].copy_from_slice(&b[..2]);
            for c in 0..8 {
                let neg = word(74 + c * 4);
                r.a[c][..8].copy_from_slice(&b[2 + c * 8..][..8]);
                r.b[c][..4].copy_from_slice(&signs(neg).to_le_bytes());
                r.c[c] = [b[66 + c], b[106 + c / 2] >> (4 * (c % 2)) & 15];
            }
        }
        IQ1_S => {
            r.s[..2].copy_from_slice(&b[..2]);
            for c in 0..8 {
                let h = two(34 + c * 2); // four times 3 bits of index, 3 of scale, and whether an eighth is taken off
                r.a[c][..4].copy_from_slice(&b[2 + c * 4..][..4]);
                r.b[c][..2].copy_from_slice(&(0..4).fold(0u16, |a, l| a | ((h >> (3 * l) & 7 | (h >> 15) << 3) as u16) << (4 * l)).to_le_bytes());
                r.c[c][0] = ((h >> 12 & 7) * 9) as u8;
            }
        }
        IQ1_M => {
            r.s[..2].copy_from_slice(&((two(48) >> 12 | two(50) >> 8 & 0xF0 | two(52) >> 4 & 0xF00 | two(54) & 0xF000) as u16).to_le_bytes());
            for c in 0..8 {
                r.a[c][..4].copy_from_slice(&b[c * 4..][..4]);
                r.b[c][..2].copy_from_slice(&b[32 + c * 2..][..2]);
                r.c[c][0] = (two(48 + c / 2 * 2) >> (6 * (c % 2)) & 63) as u8;
            }
        }
        _ => unreachable!(),
    }
    r
}
/// Puts a cell in its place: the four parts of a matrix begin at `to`. `at(c)`: the number of the row's block of 32 weights `c`; `sup`:
/// that of its 256 weights.
/// # Safety
/// The places have to lie within the matrix.
pub unsafe fn store(ty: u32, x: &Cell, to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) {
    let [a, b, c, s] = sizes(ty);
    for i in 0..8 {
        let k = at(i);
        std::ptr::copy_nonoverlapping(x.a[i].as_ptr(), to[0].add(k * a), a);
        std::ptr::copy_nonoverlapping(x.b[i].as_ptr(), to[1].add(k * b), b);
        std::ptr::copy_nonoverlapping(x.c[i].as_ptr(), to[2].add(k * c), c);
    }
    std::ptr::copy_nonoverlapping(x.s.as_ptr(), to[3].add(sup * s), s);
}
/// Rows of a table of `rows` rows of `k` weights, as the file has them, from row `from` on: into the four parts at `to`, row by row.
/// # Safety
/// `to` has room for `size(ty, rows * k)` bytes.
pub unsafe fn words(ty: u32, d: &[u8], from: usize, rows: usize, k: usize, to: *mut u8) {
    let p = places(ty, rows * k);
    let to = std::array::from_fn(|i| to.add(p[i]));
    for (q, x) in d.chunks_exact(bytes(ty)).enumerate() { let q = from * (k / 256) + q; store(ty, &read(ty, x), to, q, |c| q * 8 + c); }
}

/// The weights of a block of the file, straight from what the formats are said to be (ggml's dequantize_row_*): what the kernels are
/// checked against.
pub fn values(ty: u32, b: &[u8]) -> Vec<f64> {
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]])) as f64;
    let two = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]) as usize;
    let word = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    let minus = |x: bool| if x { -1.0 } else { 1.0 };
    let seven = |s: u32, j: usize| { let s = s & 127; minus(if j < 7 { s >> j & 1 != 0 } else { s.count_ones() % 2 != 0 }) };
    let odd = |s: u32| (2 * s + 1) as f64;
    let level = |g: u16, j: usize| LEVELS2[(g >> (2 * j) & 3) as usize] as f64 * 0.125;
    (0..256).map(|i| {
        let (c, l, j) = (i / 32, i % 32 / 8, i % 8);
        match ty {
            Q2_K => { let s = b[i / 16]; half(80) * (s & 15) as f64 * (b[16 + i / 128 * 32 + i % 32] >> (i % 128 / 32 * 2) & 3) as f64 - half(82) * (s >> 4) as f64 }
            Q3_K => {
                let k = i / 16;
                let s = (b[96 + k % 8] >> (k / 8 * 4) & 15) as i32 + ((b[104 + k % 4] >> (k / 4 * 2) & 3) as i32) * 16 - 32;
                let q = (b[32 + i / 128 * 32 + i % 32] >> (i % 128 / 32 * 2) & 3) as i32 - if b[i % 32] >> c & 1 != 0 { 0 } else { 4 };
                half(108) * s as f64 * q as f64
            }
            Q2_0 => half(i / 64 * 18) * ((b[i / 64 * 18 + 2 + i % 64 / 4] >> (i % 4 * 2) & 3) as f64 - 1.0),
            IQ1_S => { let h = two(34 + c * 2); let g = IQ1S[b[2 + c * 4 + l] as usize | (h >> (3 * l) & 7) << 8]; half(0) * odd((h >> 12 & 7) as u32) * ((g >> (2 * j) & 3) as f64 - 1.0 + 0.125 * minus(h >> 15 != 0)) }
            IQ1_M => {
                let d = f16_to_f32((two(48) >> 12 | two(50) >> 8 & 0xF0 | two(52) >> 4 & 0xF00 | two(54) & 0xF000) as u16) as f64;
                let h = b[32 + c * 2 + l / 2] >> (l % 2 * 4);
                let g = IQ1S[b[c * 4 + l] as usize | (h as usize & 7) << 8];
                d * odd((two(48 + c / 2 * 2) >> (6 * (c % 2) + l / 2 * 3) & 7) as u32) * ((g >> (2 * j) & 3) as f64 - 1.0 + 0.125 * minus(h & 8 != 0))
            }
            IQ2_XXS => { let x = word(6 + c * 8); half(0) * odd(x >> 28) * level(IQ2XXS[b[2 + c * 8 + l] as usize], j) * seven(x >> (7 * l), j) }
            IQ2_XS => { let q = two(2 + c * 8 + l * 2); half(0) * odd((b[66 + c] >> (l / 2 * 4) & 15) as u32) * level(IQ2XS[q & 511], j) * seven(q as u32 >> 9, j) }
            IQ2_S => half(0) * odd((b[74 + c] >> (l / 2 * 4) & 15) as u32) * level(IQ2S[b[2 + c * 4 + l] as usize | (b[66 + c] as usize >> (2 * l) & 3) << 8], j) * minus(b[34 + i / 8] >> j & 1 != 0),
            IQ3_XXS => { let x = word(66 + c * 4); half(0) * odd(x >> 28) * 0.25 * LEVELS3X[(IQ3XXS[b[2 + i / 4] as usize] >> (i % 4 * 3) & 7) as usize] as f64 * seven(x >> (7 * l), j) }
            IQ3_S => {
                let g = IQ3S[b[2 + i / 4] as usize | (b[66 + c] as usize >> (i % 32 / 4) & 1) << 8];
                half(0) * odd((b[106 + c / 2] >> (c % 2 * 4) & 15) as u32) * odd((g >> (i % 4 * 3) & 7) as u32) * minus(b[74 + i / 8] >> j & 1 != 0)
            }
            _ => unreachable!(),
        }
    }).collect()
}
/// The same for every format; those of kq.rs have their own tests there.
pub fn weights(ty: u32, b: &[u8]) -> Vec<f64> { if matches!(ty, Q8_0 | Q4_K | Q5_K | Q6_K | IQ4_XS) { kq::values(ty, b).into_iter().map(|x| x as f64).collect() } else { values(ty, b) } }
/// Bytes of 256 weights in the file.
pub fn bytes(ty: u32) -> usize { crate::gguf::Tensor { name: String::new(), ty, dims: vec![256], file: 0, off: 0 }.bytes_of(256) }
/// A block of the file with whatever in it, and scales as files have them. `next` gives random bits.
pub fn made_up(ty: u32, next: &mut impl FnMut() -> u32) -> Vec<u8> {
    let mut b: Vec<u8> = (0..bytes(ty)).map(|_| next() as u8).collect();
    let mut scale = |b: &mut [u8], at: usize| b[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6).to_le_bytes());
    match ty {
        Q8_0 => for i in 0..8 { scale(&mut b, i * 34); },
        Q2_0 => for i in 0..4 { scale(&mut b, i * 18); },
        Q2_K => { scale(&mut b, 80); scale(&mut b, 82); }
        Q3_K => scale(&mut b, 108),
        Q6_K => scale(&mut b, 208),
        Q4_K | Q5_K => { scale(&mut b, 0); scale(&mut b, 2); }
        IQ1_M => { let mut d = [0; 2]; scale(&mut d, 0); let d = u16::from_le_bytes(d); for i in 0..4 { b[49 + i * 2] = b[49 + i * 2] & 15 | (d >> (4 * i) & 15) as u8 * 16; } }
        _ => scale(&mut b, 0),
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::iq;
    #[test] fn formats_agree() { // `values` against the decoders the experts of Qwen4 use
        let mut x = 7u32;
        let mut next = || { x ^= x << 13; x ^= x >> 17; x ^= x << 5; x };
        for ty in [IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S] {
            for _ in 0..50 { let b = made_up(ty, &mut next); for (a, w) in values(ty, &b).iter().zip(iq::values(ty, &b)) { assert!((a - w as f64).abs() <= a.abs() * 1e-6, "{ty}: {a} {w}"); } }
        }
    }
    #[test] fn sizes_are_close_to_the_files() {
        for ty in ALL {
            let (ours, file, most) = (size(ty, 1 << 20), bytes(ty) << 12, if ty == IQ1_S { 1.17 } else { 1.12 }); // IQ1_S is kept as IQ1_M
            assert!(ours >= file - file / 100 && ours as f64 <= file as f64 * most, "{ty}: {ours} for {file}");
        }
    }
}
