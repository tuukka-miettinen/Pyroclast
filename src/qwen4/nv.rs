// NVFP4 experts (4-bit floating point: 16 weights share one unsigned 8-bit scale, a whole matrix one FP32 factor) as the kernels
// want them, and the maths of those that are not in VRAM.
//
// The file has blocks of 64 weights: four scales, then four times 8 bytes, of which byte j holds weights j and j + 8 of its 16.
// Here a matrix of n weights lies in the same tiles as the other formats, in blocks of 32:
//   16 bytes per block: byte j holds weight j and, in its upper half, weight j + 16
//   2 bytes per block: the scales of its first and of its second 16 weights
// A weight is VAL[its 4 bits] * UE[its scale] * the matrix's factor. Nothing is rounded.
use super::experts::{glu, pair_row, H, M, PIECES};
use super::{avx2, avx512};
use crate::cpu::wide;

pub const N1: usize = 2 * M * H;
pub const N2: usize = H * M;
/// Where the scales of a matrix of `n` weights begin, and its size.
pub const fn sc_at(n: usize) -> usize { n / 2 }
pub const fn size(n: usize) -> usize { n / 2 + n / 16 }
/// One expert, the same bytes in RAM and in VRAM: gate and up in one matrix of 1024 rows (32 of gate, 32 of up, and so on), down,
/// then the three factors (gate, up, down) as f32.
pub const DOWN_AT: usize = size(N1);
pub const FACTORS_AT: usize = DOWN_AT + size(N2);
pub const SLOT: usize = FACTORS_AT + 256;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (40.0, 2.6);

/// Twice what 4 bits stand for: a sign, two bits of exponent, one of mantissa.
pub const VAL: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
/// Half of a scale: 4 bits of exponent, 3 of mantissa, never negative.
pub const fn ue(c: u8) -> f32 {
    let (e, m) = ((c >> 3 & 15) as u32, (c & 7) as u32);
    if e == 0 { m as f32 * (1.0 / 1024.0) } else { f32::from_bits((e + 119) << 23 | m << 20) }
}
pub static UE: [f32; 128] = { let mut t = [0.0; 128]; let mut i = 0; while i < 128 { t[i] = ue(i as u8); i += 1; } t };
/// A scale of the file as it is kept here, so that the kernels need no exceptions: llama.cpp reads the one "no number" as 0 and
/// overlooks the sign bit.
pub const fn kept(x: u8) -> u8 { if x == 0x7F { 0 } else if x == 0xFF { 0x7F } else { x & 0x7F } }

/// Puts 64 weights of the file (36 bytes) into the blocks `at[0]` and `at[1]` of a matrix of `n` weights.
pub unsafe fn store(b: &[u8], m: *mut u8, n: usize, at: [usize; 2]) {
    for h in 0..2 {
        let (qa, qb) = (&b[4 + h * 16..12 + h * 16], &b[12 + h * 16..20 + h * 16]);
        let to = m.add(at[h] * 16);
        for j in 0..8 {
            *to.add(j) = qa[j] & 15 | (qb[j] & 15) << 4;
            *to.add(j + 8) = qa[j] >> 4 | qb[j] >> 4 << 4;
        }
        let s = m.add(sc_at(n) + at[h] * 2);
        *s = kept(b[h * 2]);
        *s.add(1) = kept(b[h * 2 + 1]);
    }
}
/// Weight `i` of block `b` of a matrix of `n` weights, without the matrix's factor.
pub unsafe fn weight(m: *const u8, n: usize, b: usize, i: usize) -> f32 {
    let code = *m.add(b * 16 + i % 16) >> (i / 16 * 4) & 15;
    VAL[code as usize] as f32 * UE[*m.add(sc_at(n) + b * 2 + i / 16) as usize & 127]
}
/// 32 weights as the file would have them if they were its numbers: the nearest of the 16 values times the best scale. Rounds, so
/// only for the draft head, whose guesses are all checked. Writes block `at` of a matrix of `n` weights.
pub unsafe fn round(w: &[f32], m: *mut u8, n: usize, at: usize) {
    let mut bytes = [0u8; 16];
    for h in 0..2 {
        let part = &w[h * 16..h * 16 + 16];
        let top = part.iter().fold(0f32, |a, x| a.max(x.abs()));
        let mut best = (f32::MAX, 0u8, [0u8; 16]);
        // the largest weight may be any of the seven values: the scales that make it so, and their neighbours
        'all: for v in [12f32, 8.0, 6.0, 4.0, 3.0, 2.0, 1.0] {
            if top == 0.0 { best = (0.0, 0, [0; 16]); break; }
            let want = top / v;
            let near = UE[1..127].partition_point(|&s| s < want) as u8 + 1; // the first scale that is not smaller
            for c in near.saturating_sub(1).max(1)..=near.min(126) {
                let s = UE[c as usize];
                let (mut err, mut codes) = (0f32, [0u8; 16]);
                for (i, &x) in part.iter().enumerate() {
                    let a = x.abs() / s;
                    let k = (a > 0.5) as u8 + (a > 1.5) as u8 + (a > 2.5) as u8 + (a > 3.5) as u8 + (a > 5.0) as u8 + (a > 7.0) as u8 + (a > 10.0) as u8;
                    codes[i] = k | if x < 0.0 && k > 0 { 8 } else { 0 };
                    err += (VAL[codes[i] as usize] as f32 * s - x).powi(2);
                }
                if err < best.0 { best = (err, c, codes); }
                if err == 0.0 { break 'all; }
            }
        }
        for i in 0..16 { bytes[i] |= best.2[i] << (h * 4); }
        *m.add(sc_at(n) + at * 2 + h) = best.1;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), m.add(at * 16), 16);
}

// ---------------------------------------------------------------- experts that are not in VRAM, FP32 sums
/// 32 rows from row `q` on of a matrix of `n` weights, times x.
unsafe fn rows32<const KB: usize>(m: *const u8, n: usize, q: usize, x: *const f32, out: &mut [f32; 32]) { if wide() { avx512::n_rows32::<KB>(m, n, q, x, out) } else { avx2::n_rows32::<KB>(m, n, q, x, out) } }
/// Y[t][r] = W[r] . X[t] for up to 32 tokens.
unsafe fn gemm<const KB: usize>(m: *const u8, n: usize, x: &[*const f32], rows: usize, y: &[*mut f32]) { if wide() { avx512::n_gemm::<KB>(m, n, x, rows, y) } else { avx2::n_gemm::<KB>(m, n, x, rows, y) } }
pub unsafe fn factors(e: *const u8) -> [f32; 3] { (e.add(FACTORS_AT) as *const [f32; 3]).read_unaligned() }

/// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
pub unsafe fn layer1(e: *const u8, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let f = factors(e);
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        rows32::<64>(e, N1, pair_row(0, b), x, &mut g);
        rows32::<64>(e, N1, pair_row(1, b), x, &mut u);
        for i in 0..32 { g[i] *= f[0]; u[i] *= f[1]; }
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
/// Piece `q` of the second layer.
pub unsafe fn layer2(e: *const u8, mid: *const f32, q: usize, out: *mut f32) {
    let f = factors(e)[2];
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) {
        let o = &mut *(out.add(b) as *mut [f32; 32]);
        rows32::<16>(e.add(DOWN_AT), N2, b, mid, o);
        for v in o.iter_mut() { *v *= f; }
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
pub unsafe fn expert(e: *const u8, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    let f = factors(e);
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    gemm::<64>(e, N1, x, 2 * M, &both);
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(32) {
            let (g, u) = (b.add(pair_row(0, r)), b.add(pair_row(1, r)));
            for i in 0..32 { *g.add(i) *= f[0]; *u.add(i) *= f[1]; }
            glu(g, u, b.add(2 * M + r), 32);
        }
        b.add(2 * M) as *const f32
    }).collect();
    gemm::<16>(e.add(DOWN_AT), N2, &mid, H, out);
    for &o in out { for i in 0..H { *o.add(i) *= f[2]; } }
}

#[cfg(test)]
pub mod tests {
    use super::super::experts::place;
    use super::*;
    /// The 64 weights of a block of the file, as llama.cpp reads them.
    pub fn of_file(b: &[u8]) -> [f32; 64] {
        let mut y = [0f32; 64];
        for s in 0..4 {
            let x = b[s];
            let d = if x == 0 || x == 0x7F { 0.0 } else { let (e, m) = ((x >> 3 & 15) as i32, (x & 7) as f32); (if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) }) * 0.5 };
            for j in 0..8 {
                y[s * 16 + j] = VAL[(b[4 + s * 8 + j] & 15) as usize] as f32 * d;
                y[s * 16 + j + 8] = VAL[(b[4 + s * 8 + j] >> 4) as usize] as f32 * d;
            }
        }
        y
    }
    /// An expert of made-up weights; `next` gives random bits.
    pub fn made_up(next: &mut impl FnMut() -> u32) -> Vec<u8> {
        let mut e = vec![0u8; SLOT];
        for (at, n, kb) in [(0, N1, 64), (DOWN_AT, N2, 16)] {
            for q in 0..n / 32 / kb {
                for c in (0..kb).step_by(2) {
                    let mut b = [0u8; 36];
                    for x in &mut b[4..] { *x = next() as u8; }
                    for x in &mut b[..4] { *x = 40 + (next() % 30) as u8; }
                    unsafe { store(&b, e.as_mut_ptr().add(at), n, [place(q, c, kb), place(q, c + 1, kb)]) };
                }
            }
        }
        for (i, f) in [0.011f32, 0.017, 0.0093].iter().enumerate() { e[FACTORS_AT + i * 4..FACTORS_AT + i * 4 + 4].copy_from_slice(&f.to_le_bytes()); }
        e
    }
    #[test] fn weights_as_in_the_file() {
        let mut seed = 3u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let mut m = vec![0u8; size(64)];
        for round in 0..2000 {
            let mut b = [0u8; 36];
            for x in &mut b { *x = next() as u8; }
            if round % 7 == 0 { b[round % 4] = [0, 0x7F, 0xFF, 0x80][round / 7 % 4]; }
            unsafe { store(&b, m.as_mut_ptr(), 64, [0, 1]) };
            let want = of_file(&b);
            for i in 0..64 { assert_eq!(unsafe { weight(m.as_ptr(), 64, i / 32, i % 32) }.to_bits() & 0x7FFF_FFFF, want[i].to_bits() & 0x7FFF_FFFF, "weight {i} of {b:?}"); assert!(want[i] == unsafe { weight(m.as_ptr(), 64, i / 32, i % 32) }); }
        }
    }
    #[test] fn rounding_finds_what_was_there() {
        let mut seed = 11u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let (mut a, mut b) = (vec![0u8; size(64)], vec![0u8; size(64)]);
        for _ in 0..500 {
            let mut f = [0u8; 36];
            for x in &mut f[4..] { *x = next() as u8; }
            for x in &mut f[..4] { *x = 8 + (next() % 100) as u8; }
            unsafe { store(&f, a.as_mut_ptr(), 64, [0, 1]) };
            for blk in 0..2 {
                let w: Vec<f32> = (0..32).map(|i| unsafe { weight(a.as_ptr(), 64, blk, i) }).collect();
                unsafe { round(&w, b.as_mut_ptr(), 64, blk) };
                for i in 0..32 { assert_eq!(w[i], unsafe { weight(b.as_ptr(), 64, blk, i) }, "weight {i}"); }
            }
        }
    }
    #[test] fn one_token_or_many() {
        let mut seed = 1u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let e = made_up(&mut next);
        let f = unsafe { factors(e.as_ptr()) };
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let w = |at: usize, n: usize, r: usize, k: usize, i: usize| unsafe { weight(e.as_ptr().add(at), n, place(r, i / 32, k / 32), i % 32) } as f64;
        let mut many = vec![vec![0f32; H]; 5];
        unsafe { expert(e.as_ptr(), &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
        for (x, y) in xs.iter().zip(&many) {
            let row = |up, r| (0..H).map(|i| w(0, N1, pair_row(up, r), H, i) * x[i] as f64).sum::<f64>() * f[up] as f64;
            let mid: Vec<f64> = (0..M).map(|r| { let g = row(0, r); g / (1.0 + (-g).exp()) * row(1, r) }).collect();
            let want: Vec<f64> = (0..H).map(|r| (0..M).map(|i| w(DOWN_AT, N2, r, M, i) * mid[i]).sum::<f64>() * f[2] as f64).collect();
            let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
            assert!(top > 1e-3, "the made-up expert says nothing: {top}");
            let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
            unsafe { for q in 0..16 { layer1(e.as_ptr(), x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), m.as_ptr(), q, one.as_mut_ptr()); } }
            for r in 0..H { assert!((want[r] - y[r] as f64).abs() < top * 2e-6 && (want[r] - one[r] as f64).abs() < top * 2e-6, "{r}: {} {} {}", want[r], y[r], one[r]); }
        }
    }
    #[test] fn both_kinds_of_kernels_agree() {
        use crate::cpu::tests::same;
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut seed = 5u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let e = made_up(&mut next);
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
        let xp: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
        let run = |wide: bool| unsafe {
            let mut one = vec![[0f32; 32]; 2 * M / 32];
            let mut many = vec![vec![0f32; 2 * M]; 5];
            let to: Vec<_> = many.iter_mut().map(|y| y.as_mut_ptr()).collect();
            let mut down = vec![[0f32; 32]; H / 32];
            if wide {
                for (i, o) in one.iter_mut().enumerate() { avx512::n_rows32::<64>(e.as_ptr(), N1, i * 32, xp[0], o); }
                avx512::n_gemm::<64>(e.as_ptr(), N1, &xp, 2 * M, &to);
                for (i, o) in down.iter_mut().enumerate() { avx512::n_rows32::<16>(e.as_ptr().add(DOWN_AT), N2, i * 32, xp[1], o); }
            } else {
                for (i, o) in one.iter_mut().enumerate() { avx2::n_rows32::<64>(e.as_ptr(), N1, i * 32, xp[0], o); }
                avx2::n_gemm::<64>(e.as_ptr(), N1, &xp, 2 * M, &to);
                for (i, o) in down.iter_mut().enumerate() { avx2::n_rows32::<16>(e.as_ptr().add(DOWN_AT), N2, i * 32, xp[1], o); }
            }
            (one.concat(), many.concat(), down.concat())
        };
        let (a, b) = (run(true), run(false));
        assert!(a.0.iter().chain(&a.1).chain(&a.2).all(|x| x.is_finite() && *x != 0.0));
        same(&a.0, &b.0, "rows32, NVFP4"); same(&a.1, &b.1, "gemm, NVFP4"); same(&a.2, &b.2, "rows32 of the second matrix, NVFP4");
    }
}
