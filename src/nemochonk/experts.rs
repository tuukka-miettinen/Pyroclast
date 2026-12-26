// The experts that are not in VRAM: how they lie in memory, and which kernels compute them, those of avx512.rs or of avx2.rs.
use super::{any, avx2, avx512, iq};
use crate::cpu::wide;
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

pub(super) static LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// With eight AVX2 workers, assigning 32 rows at a time lets the last
/// few workers share the tail of a cold expert. Every dot stays intact.
pub fn layer1_parts(threads: usize) -> usize {
    if threads == 8 && !wide() { I / 32 } else { PARTS }
}

/// Rows r0..r1 of the first layer of one expert, activation included.
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    let s = e.add(W_NIB);
    if wide() { avx512::gemv::<24>(e, s, lat, r0, r1, inter); avx512::act(inter.add(r0), r1 - r0); }
    else { avx2::gemv::<24>(e, s, lat, r0, r1, inter); avx2::act(inter.add(r0), r1 - r0); }
}
/// As in layer1, with independent destinations for two or more tokens.
pub unsafe fn layer1_batch(e: *const u8, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    debug_assert_eq!(x.len(), mid.len());
    if wide() {
        for (&src, &dst) in x.iter().zip(mid) { layer1(e, src, r0, r1, dst); }
        return;
    }
    for (xs, ys) in x.chunks(4).zip(mid.chunks(4)) {
        match xs.len() {
            4 => avx2::gemv_group::<4>(e, xs, r0, r1, ys),
            3 => avx2::gemv_group::<3>(e, xs, r0, r1, ys),
            2 => avx2::gemv_group::<2>(e, xs, r0, r1, ys),
            _ => { layer1(e, xs[0], r0, r1, ys[0]); continue; }
        }
        for &dst in ys { avx2::act(dst.add(r0), r1 - r0); }
    }
}

pub const ROWS: usize = 128; // rows of W2 in one piece
pub const PIECES: usize = L / ROWS;
/// The same for the first layer.
pub const PARTS: usize = 16;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (35.0, 1.6);
/// What `time_cpu` finds on the same PC: microseconds per expert with 1 token and with 32. PYROCLAST_PACE=1 prints them.
pub const TIMED: (f64, f64) = (38.2, 133.0);
/// The same for i-quants, on a Ryzen 7 5800X3D (8 cores, AVX2).
pub const IQ_COST: (f64, f64) = (120.0, 19.0);
pub const IQ_TIMED: (f64, f64) = (140.0, 740.0);
/// Piece `q` of the second layer: rows q * 128 .. + 128. Reads only the columns whose input is not zero.
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) { if wide() { avx512::layer2(e, inter, q, out) } else { avx2::layer2(e, inter, q, out) } }
/// Share the MXFP4 read across tokens when the AVX2 batch kernels can be used.
///
/// These three take what `Model::weights` gives: experts begin on pages, and the lower bits of the address are their kind in any.rs or iq.rs, or 0.
pub unsafe fn first(e: *const u8, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    let (e, kind) = kind_of(e);
    if iq::is(kind) { return iq::first(e, kind, x, r0, r1, mid); }
    if kind != 0 { for (x, m) in x.iter().zip(mid) { any::layer1(e, kind, *x, r0, r1, *m); } return; }
    if x.len() == 1 { layer1(e, x[0], r0, r1, mid[0]); }
    else { layer1_batch(e, x, r0, r1, mid); }
}
fn kind_of(e: *const u8) -> (*const u8, usize) { let k = e as usize & 4095; (e.wrapping_sub(k), k) }
pub unsafe fn second(e: *const u8, mid: &[*const f32], q: usize, out: &[*mut f32]) {
    let (e, kind) = kind_of(e);
    if iq::is(kind) { return iq::second(e, kind, mid, q, out); }
    if kind != 0 { for (m, o) in mid.iter().zip(out) { any::layer2(e, kind, *m, q, *o); } return; }
    for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); }
}
/// Brings W2 from the order of the file (rows of blocks: one scale, then 16 bytes for 32 columns) into the one above.
/// Only the pieces `qs`; `src` begins with the first of them, `dst` is all of W2.
pub unsafe fn pack2(src: *const u8, dst: *mut u8, qs: std::ops::Range<usize>) {
    let low = _mm_set1_epi8(15);
    for q in qs.clone() {
        for b in 0..I / 32 {
            let from = |r: usize| src.add((((q - qs.start) * ROWS + r) * (I / 32) + b) * 17);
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

/// One whole expert for many tokens. `lat[t]` and `out[t]` are 768 floats each.
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    let (e, kind) = kind_of(e);
    if iq::is(kind) { return iq::expert(e, kind, lat, out, tmp); }
    if kind != 0 { return any::expert(e, kind, lat, out, tmp); }
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    if wide() { avx512::gemm::<24>(e, e.add(W_NIB), lat, I, &mid); for m in &mid { avx512::act(*m, I); } }
    else { avx2::gemm::<24>(e, e.add(W_NIB), lat, I, &mid); for m in &mid { avx2::act(*m, I); } }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grouped_rows_match_independent_decode() {
        if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") { return; }
        let mut x = 119u64;
        let mut next = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let mut data = vec![0u8; W_NIB + W_SCL];
        for b in &mut data[..W_NIB] { *b = next() as u8; }
        for b in &mut data[W_NIB..] { *b = if next() % 49 == 0 { 0 } else { (next() % 24 + 108) as u8 }; }
        let inputs: Vec<Vec<f32>> = (0..8).map(|_| (0..L).map(|_| (next() % 20001) as f32 * 0.001 - 10.0).collect()).collect();
        let xs: Vec<_> = inputs.iter().map(|x| x.as_ptr()).collect();
        let w = data.as_ptr();
        let mut want = vec![vec![-1.0; I]; 8];
        for (src, dst) in xs.iter().zip(&mut want) {
            unsafe {
                avx2::gemv::<24>(w, w.add(W_NIB), *src, 256, 768, dst.as_mut_ptr());
                avx2::act(dst.as_mut_ptr().add(256), 512);
            }
        }
        for rows in [32, 256] {
            for n in 1..=8 {
                let mut have = vec![vec![-1.0; I]; n];
                let out: Vec<_> = have.iter_mut().map(|v| v.as_mut_ptr()).collect();
                for at in (256..768).step_by(rows) {
                    unsafe { layer1_batch(w, &xs[..n], at, at+rows, &out); }
                }
                for (a,b) in want.iter().zip(&have) {
                    assert!(a.iter().zip(b).all(|(x,y)| x.to_bits() == y.to_bits()), "{rows} rows, group of {n}");
                }
            }
        }
    }

    #[test] fn second_layer_by_columns() {
        let mut x = 12345u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        let src: Vec<u8> = (0..W_SCL * 17).map(|i| if i % 17 == 0 { 110 + (rnd() % 12) as u8 } else { rnd() as u8 }).collect();
        #[repr(C, align(64))] #[derive(Clone)] struct A { _bytes: [u8; 64] }
        let mut e = vec![A { _bytes: [0; 64] }; SLOT / 64];
        let p = e.as_mut_ptr().cast::<u8>();
        unsafe { pack2(src.as_ptr(), p.add(W_NIB + W_SCL), 0..PIECES) };
        let inter: Vec<f32> = (0..I).map(|_| if rnd() % 6 == 0 { (rnd() % 1000) as f32 / 100.0 } else { 0.0 }).collect();
        let mut out = vec![0f32; L];
        for q in 0..PIECES { unsafe { layer2(p, inter.as_ptr(), q, out.as_mut_ptr()) }; }
        for r in 0..L {
            let want: f64 = (0..I).map(|c| { let b = &src[(r * 128 + c / 32) * 17..]; let v = b[1 + c % 16] >> (c % 32 / 16 * 4) & 15; LUT[v as usize] as f64 * f32::from_bits((b[0] as u32) << 23) as f64 * inter[c] as f64 }).sum();
            assert!((out[r] as f64 - want).abs() < 1e-4 * want.abs().max(0.1), "row {r}: {} instead of {want}", out[r]);
        }
    }
    #[test] fn both_kinds_of_kernels_agree() {
        use crate::cpu::tests::{odd_numbers, same};
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut x = 99u64;
        let mut rnd = || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x };
        #[repr(C, align(64))] #[derive(Clone)] struct A { _bytes: [u8; 64] }
        let mut e = vec![A { _bytes: [0; 64] }; SLOT / 64];
        let p = e.as_mut_ptr().cast::<u8>();
        for i in 0..SLOT { let q = i % (W_NIB + W_SCL); unsafe { *p.add(i) = if q < W_NIB { rnd() as u8 } else if rnd() % 50 == 0 { (rnd() % 3) as u8 } else { 100 + (rnd() % 30) as u8 }; } }
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..L).map(|_| (rnd() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
        let s = unsafe { p.add(W_NIB) };
        let run = |wide: bool| unsafe {
            let (mut one, mut many, mut out) = (vec![0f32; I], vec![vec![0f32; I]; 5], vec![0f32; L]);
            let mut v = odd_numbers();
            let (lat, to): (Vec<_>, Vec<_>) = (xs.iter().map(|x| x.as_ptr()).collect(), many.iter_mut().map(|y| y.as_mut_ptr()).collect());
            let n = v.len();
            if wide { avx512::gemv::<24>(p, s, xs[0].as_ptr(), 0, I, one.as_mut_ptr()); avx512::act(v.as_mut_ptr(), n); avx512::gemm::<24>(p, s, &lat, I, &to); }
            else { avx2::gemv::<24>(p, s, xs[0].as_ptr(), 0, I, one.as_mut_ptr()); avx2::act(v.as_mut_ptr(), n); avx2::gemm::<24>(p, s, &lat, I, &to); }
            let mut mid = one.clone();
            for (i, m) in mid.iter_mut().enumerate() { *m = if i % 6 == 0 || i / 32 == 9 { m.abs() } else { 0.0 }; }
            for q in 0..PIECES { if wide { avx512::layer2(p, mid.as_ptr(), q, out.as_mut_ptr()) } else { avx2::layer2(p, mid.as_ptr(), q, out.as_mut_ptr()) } }
            (one, many.concat(), v, out)
        };
        let (a, b) = (run(true), run(false));
        assert!(a.0.iter().chain(&a.1).chain(&a.3).all(|x| x.is_finite()) && a.3.iter().any(|&x| x != 0.0));
        same(&a.0, &b.0, "gemv"); same(&a.1, &b.1, "gemm"); same(&a.2, &b.2, "act"); same(&a.3, &b.3, "layer2");
    }
}

#[cfg(test)]
#[path = "experts/tests.rs"]
mod reference_tests;
