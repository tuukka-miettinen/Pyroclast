// AVX2 and AVX-512 kernels for experts that are not in VRAM.
use std::arch::x86_64::*;

pub const L: usize = 768;
pub const I: usize = 4096;
pub const W_NIB: usize = I * L / 2;
pub const W_SCL: usize = I * L / 32;
/// One expert: [W1 nibbles][W1 scales][W2 nibbles][W2 scales], the same bytes in RAM and in VRAM.
///
/// The activation between W1 and W2 is a squared ReLU: about 84% of its results are exactly zero, and then that column of W2 does
/// not matter. So W2 lies column by column, and only the columns that count are ever read. In pieces of 128 rows: a column is 64
/// bytes, byte i = row i (low nibble) and row i + 64 (high). A block of 32 columns shares 128 scales, four at a time for the rows
/// 2i, 2i + 1, 2i + 64, 2i + 65.
pub const SLOT: usize = 2 * (W_NIB + W_SCL);

static LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

mod avx2;
mod avx512;
#[cfg(test)]
mod tests;

/// Rows r0..r1 of the first layer of one expert, activation included.
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    if crate::cpu::avx512() { avx512::layer1(e, lat, r0, r1, inter) } else { avx2::layer1(e, lat, r0, r1, inter) }
}
pub const ROWS: usize = 128; // rows of W2 in one piece
pub const PIECES: usize = L / ROWS;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (35.0, 1.6);
/// Piece q of the second layer, reading only columns whose input is not zero.
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    if crate::cpu::avx512() { avx512::layer2(e, inter, q, out) } else { avx2::layer2(e, inter, q, out) }
}
/// Brings W2 from the order of the file (rows of blocks: one scale, then 16 bytes for 32 columns) into the one above.
pub unsafe fn pack2(src: *const u8, dst: *mut u8) {
    let low = _mm_set1_epi8(15);
    for q in 0..PIECES {
        for b in 0..I / 32 {
            let from = |r: usize| src.add(((q * ROWS + r) * (I / 32) + b) * 17);
            let to = dst.add(q * I * 64 + b * 32 * 64);
            for g in 0..4 {
                let (mut x, mut y) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
                for i in 0..16 {
                    let (u, v) = (_mm_loadu_si128(from(g * 16 + i).add(1) as _), _mm_loadu_si128(from(g * 16 + i + 64).add(1) as _));
                    x[i] = _mm_or_si128(_mm_and_si128(u, low), _mm_slli_epi16::<4>(_mm_and_si128(v, low)));
                    y[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(u), low), _mm_andnot_si128(low, v));
                }
                for (m, first) in [(&mut x, 0), (&mut y, 16)] {
                    for _ in 0..4 { // four perfect shuffles turn rows into columns
                        let o = *m;
                        for i in 0..8 { m[2 * i] = _mm_unpacklo_epi8(o[i], o[i + 8]); m[2 * i + 1] = _mm_unpackhi_epi8(o[i], o[i + 8]); }
                    }
                    for i in 0..16 { _mm_storeu_si128(to.add((first + i) * 64 + g * 16) as _, m[i]); }
                }
            }
            let sc = dst.add(W_NIB + q * I / 32 * ROWS + b * ROWS);
            for i in 0..32 { for (k, r) in [2 * i, 2 * i + 1, 2 * i + 64, 2 * i + 65].into_iter().enumerate() { *sc.add(i * 4 + k) = *from(r); } }
        }
    }
}

/// One whole expert for many tokens. lat[t] and out[t] are 768 floats each.
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    if crate::cpu::avx512() { avx512::expert(e, lat, out, tmp) } else { avx2::expert(e, lat, out, tmp) }
}
