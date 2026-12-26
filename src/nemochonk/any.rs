// NemoChonk's experts in files that have them in any of the common formats, layer by layer another if need be, or in MXFP4: finetunes
// and dynamic files. Nothing is rounded.
//
// The first matrix comes first in a slot. It lies like those of Qwen4's experts (kq.rs, in tiles), the second column by column, because
// five of six columns meet a zero and are never read: how is in kernels/anyx.h. In MXFP4 both lie as in files with nothing else.
use super::experts::{pack2, I, L, PIECES, ROWS, W_NIB, W_SCL};
use super::{avx2, avx512};
use crate::cpu::wide;
use crate::gguf::{IQ3_S, IQ4_XS, MXFP4, Q2_K, Q3_K, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0};
use crate::qwen4::experts::place;
use crate::qwen4::kq::{self, ext_at, sc_at, sup_at, Block, Matrix};

pub const N: usize = I * L;
pub const KB: usize = L / 32;
pub use crate::qwen4::kq::by16;
/// Whether a scale is an f16.
/// Whether a second matrix has something taken off; in all other formats the numbers have a sign, and this is what 0 stands for.
pub const fn less(ty: u32) -> bool { matches!(ty, Q4_K | Q5_K | Q2_K) }
pub const fn zero(ty: u32) -> i8 { match ty { Q6_K => 32, Q3_K => 4, Q4_0 => 8, Q5_0 => 16, _ => 0 } }
/// What 4 bits mean in formats that have no more, as bytes and as floats.
pub const fn four(ty: u32) -> [i8; 16] {
    let (mut t, mut i) = ([0; 16], 0);
    while i < 16 { t[i] = match ty { IQ4_XS => kq::STEPS[i], IQ3_S => 2 * i as i8 - 15, _ => i as i8 - zero(ty) }; i += 1; }
    t
}
pub const fn floats(t: [i8; 16]) -> [f32; 16] { let (mut f, mut i) = ([0.0; 16], 0); while i < 16 { f[i] = t[i] as f32; i += 1; } f }
pub const fn half(ty: u32) -> bool { matches!(ty, Q8_0 | Q4_0 | Q5_0) }

/// The number of an expert whose matrices have these formats, their numbers in GGUF files, 6 bits each. 0 are those of MXFP4 files.
pub fn kind(t: [u32; 2]) -> Option<usize> { t.iter().all(|&t| t == MXFP4 || crate::qwen4::any::LIST.contains(&t)).then(|| (t[0] | t[1] << 6) as usize) }
pub const fn types(kind: usize) -> [u32; 2] { [kind as u32 & 63, kind as u32 >> 6] }
const fn bytes(ty: u32) -> usize { if ty == MXFP4 { W_NIB + W_SCL } else { kq::size(ty, N) } }
/// Where the second matrix begins, and the bytes of an expert.
pub const fn second_at(kind: usize) -> usize { bytes(types(kind)[0]) }
pub const fn used(kind: usize) -> usize { second_at(kind) + bytes(types(kind)[1]) }

/// 256 weights of a file. Those in MXFP4 fit exactly into formats with an f16 per 32 weights, which is for `trial`.
fn read(ty: u32, from: u32, b: &[u8]) -> Block {
    if from != MXFP4 { return kq::read(from, b); }
    const TWICE: [u8; 8] = [0, 1, 2, 3, 4, 6, 8, 12];
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    for (c, x) in b.chunks_exact(17).enumerate() {
        r.sc[c] = crate::gguf::f32_to_f16((x[0] as f32 - 128.0).exp2()).to_le_bytes();
        for i in 0..32 { let q = x[1 + i % 16] >> (i / 16 * 4) & 15; let v = TWICE[q as usize & 7]; r.q[c * 32 + i] = (if q > 7 { v.wrapping_neg() } else { v }).wrapping_add(if ty == Q5_0 { 16 } else { 0 }); }
    }
    r
}
fn block(from: u32) -> usize { if from == MXFP4 { 136 } else { kq::bytes(from) } }
/// PYROCLAST_ANY=mix: the experts of an MXFP4 file in another mix in every layer, with the same numbers. For testing.
pub fn trial(layer: usize) -> Option<usize> {
    const MIX: [[u32; 2]; 5] = [[MXFP4, Q5_0], [Q5_0, MXFP4], [MXFP4; 2], [Q5_0; 2], [MXFP4, Q8_0]];
    std::env::var("PYROCLAST_ANY").is_ok_and(|v| v == "mix").then(|| kind(MIX[layer % 5]).unwrap())
}
/// Where row `r` of a piece of 128 is among the rows' scales, which lie as the lanes of the GPU have them.
const fn seat(r: usize) -> usize { r % 64 / 2 * 4 + r % 2 + r / 64 * 2 }
/// A whole first matrix from the order of the file.
pub unsafe fn pack_first(ty: u32, from: u32, src: &[u8], m: *mut u8) {
    if ty == MXFP4 { super::model::pack1(src, m, 0..W_SCL); return; }
    for (i, b) in src.chunks_exact(block(from)).take(N / 256).enumerate() { kq::store(ty, &read(ty, from, b), kq::parts(m, N), i, |c| place(i / (L / 256), i % (L / 256) * 8 + c, KB)); }
}
/// A whole second matrix.
pub unsafe fn pack_second(ty: u32, from: u32, src: &[u8], m: *mut u8) {
    if ty == MXFP4 { pack2(src.as_ptr(), m, 0..PIECES); return; }
    let size = block(from);
    let extra = kq::upper(ty, ROWS); // bytes of upper bits per column
    for q in 0..PIECES {
        for g in 0..I / 256 {
            let rows: Vec<Block> = (0..ROWS).map(|r| read(ty, from, &src[((q * ROWS + r) * (I / 256) + g) * size..][..size])).collect();
            let (sup, first) = (m.add(sup_at(N) + (q * (I / 256) + g) * 512), q * I + g * 256);
            for (r, b) in rows.iter().enumerate() {
                std::ptr::copy_nonoverlapping(b.sup.as_ptr(), sup.add(seat(r) * 2), 2);
                std::ptr::copy_nonoverlapping(b.sup.as_ptr().add(2), sup.add(256 + seat(r) * 2), 2);
                for c in 0..8 {
                    let sc = m.add(sc_at(N) + (first / 32 + c) * 256);
                    if half(ty) { std::ptr::copy_nonoverlapping(b.sc[c].as_ptr(), sc.add(seat(r) * 2), 2); }
                    else { *sc.add(seat(r)) = b.sc[c][0]; *sc.add(128 + seat(r)) = b.sc[c][1]; }
                }
            }
            for c in 0..256 {
                let v: [u8; ROWS] = std::array::from_fn(|r| rows[r].q[c]);
                let low = &mut *(m.add((first + c) * 64) as *mut [u8; 64]);
                for (r, o) in low.iter_mut().enumerate() { *o = v[r] & 15 | v[r + 64] << 4; }
                let up = std::slice::from_raw_parts_mut(m.add(ext_at(N) + (first + c) * extra), extra);
                // bit `b` of the four rows of lane i
                let four = |i: usize, b: u32| (0..4).fold(0u8, |a, k| a | (v[2 * i + k % 2 + k / 2 * 64] >> b & 1) << k);
                match extra {
                    16 => for (j, o) in up.iter_mut().enumerate() { *o = four(2 * j, 4) | four(2 * j + 1, 4) << 4; },
                    32 => for (i, o) in up.iter_mut().enumerate() { *o = four(i, 4) | four(i, 5) << 4; },
                    64 => for (r, o) in up.iter_mut().enumerate() { *o = v[r] >> 4 | v[r + 64] & 0xF0; },
                    _ => {}
                }
            }
        }
    }
}

macro_rules! with { ($ty:expr, $f:ident $(, $kb:ident)?, ($($a:expr),*), $m:expr) => { match $ty {
    Q4_K => $f::<Q4_K $(, $kb)?>($m, $($a),*), Q5_K => $f::<Q5_K $(, $kb)?>($m, $($a),*), Q6_K => $f::<Q6_K $(, $kb)?>($m, $($a),*), Q8_0 => $f::<Q8_0 $(, $kb)?>($m, $($a),*),
    Q4_0 => $f::<Q4_0 $(, $kb)?>($m, $($a),*), IQ4_XS => $f::<IQ4_XS $(, $kb)?>($m, $($a),*), IQ3_S => $f::<IQ3_S $(, $kb)?>($m, $($a),*), Q3_K => $f::<Q3_K $(, $kb)?>($m, $($a),*),
    Q2_K => $f::<Q2_K $(, $kb)?>($m, $($a),*), _ => $f::<Q5_0 $(, $kb)?>($m, $($a),*),
} } }
unsafe fn rows32<const TY: u32>(e: *const u8, q: usize, x: *const f32, sums: &[f32], out: &mut [f32; 32]) { kq::rows32::<TY, KB>(Matrix { m: e, n: N, ext: e.add(ext_at(N)) as _ }, q, x, sums, out) }
unsafe fn many<const TY: u32>(e: *const u8, x: &[*const f32], y: &[*mut f32]) { kq::gemm::<TY, KB>(Matrix { m: e, n: N, ext: e.add(ext_at(N)) as _ }, x, I, y) }
unsafe fn piece<const TY: u32>(m: *const u8, inter: *const f32, q: usize, out: *mut f32) { if wide() { avx512::second::<TY>(m, inter, q, out) } else { avx2::second::<TY>(m, inter, q, out) } }

/// Rows r0..r1 of the first layer, activation included.
pub unsafe fn layer1(e: *const u8, kind: usize, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    let ty = types(kind)[0];
    if ty == MXFP4 { return super::experts::layer1(e, lat, r0, r1, inter); }
    let s = kq::sums::<{ L / 16 }>(lat);
    for q in (r0..r1).step_by(32) { let o = &mut *(inter.add(q) as *mut [f32; 32]); with!(ty, rows32, (q, lat, &s, o), e); }
    if wide() { avx512::act(inter.add(r0), r1 - r0) } else { avx2::act(inter.add(r0), r1 - r0) }
}
/// Piece `q` of the second layer: rows q * 128 .. + 128.
pub unsafe fn layer2(e: *const u8, kind: usize, inter: *const f32, q: usize, out: *mut f32) {
    let (m, ty) = (e.add(second_at(kind)), types(kind)[1]);
    if ty == MXFP4 { if wide() { avx512::layer2(m.wrapping_sub(W_NIB + W_SCL), inter, q, out) } else { avx2::layer2(m.wrapping_sub(W_NIB + W_SCL), inter, q, out) } }
    else { with!(ty, piece, (inter, q, out), m) }
}
/// One whole expert for up to 32 tokens.
pub unsafe fn expert(e: *const u8, kind: usize, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(lat.len() * I, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..lat.len()).map(|t| base.add(t * I)).collect();
    let ty = types(kind)[0];
    if ty == MXFP4 { if wide() { avx512::gemm::<KB>(e, e.add(W_NIB), lat, I, &mid) } else { avx2::gemm::<KB>(e, e.add(W_NIB), lat, I, &mid) } }
    else { for (x, y) in lat.chunks(32).zip(mid.chunks(32)) { with!(ty, many, (x, y), e); } }
    for m in &mid { if wide() { avx512::act(*m, I) } else { avx2::act(*m, I) } }
    for q in 0..PIECES { for (m, o) in mid.iter().zip(out) { layer2(e, kind, *m, q, *o); } }
}

/// Kinds for tests: every format as the first and as the second matrix.
pub fn some() -> Vec<usize> {
    let l: Vec<u32> = crate::qwen4::any::LIST.into_iter().chain([MXFP4]).collect();
    (0..l.len()).map(|i| kind([l[i], l[(i + 4) % l.len()]]).unwrap()).collect()
}
/// A random matrix as a file has it, with small numbers, and its values.
pub fn random(ty: u32, n: usize, next: &mut impl FnMut() -> u64) -> (Vec<u8>, Vec<f32>) {
    let (mut b, mut v) = (vec![], vec![]);
    if ty == MXFP4 {
        const SIZE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for _ in 0..n / 32 {
            let c: [u8; 17] = std::array::from_fn(|i| if i == 0 { 114 + (next() % 6) as u8 } else { next() as u8 });
            v.extend((0..32).map(|i| { let q = c[1 + i % 16] >> (i / 16 * 4) & 15; SIZE[q as usize & 7] * if q > 7 { -1.0 } else { 1.0 } * f32::from_bits((c[0] as u32) << 23) }));
            b.extend(c);
        }
        return (b, v);
    }
    for _ in 0..n / 256 {
        let mut c: Vec<u8> = (0..kq::bytes(ty)).map(|_| next() as u8).collect();
        for at in kq::halves_at(ty) { c[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(if ty == Q6_K { 1e-5 } else { 1e-4 } + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
        v.extend(kq::values(ty, &c));
        b.extend(c);
    }
    (b, v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::experts::PARTS;
    #[repr(align(4096))] #[derive(Clone)] struct Page([u8; 4096]);
    #[test] fn experts_of_any_kind() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
        for kind in some() {
            let t = types(kind);
            assert!(kind < 4096 && kind > 0);
            let mut e = vec![Page([0; 4096]); used(kind).div_ceil(4096)];
            let e = e.as_mut_ptr() as *mut u8;
            let ((b1, w1), (b2, w2)) = (random(t[0], N, &mut next), random(t[1], N, &mut next));
            unsafe { pack_first(t[0], t[0], &b1, e); pack_second(t[1], t[1], &b2, e.add(second_at(kind))) };
            let xs: Vec<Vec<f32>> = (0..3).map(|_| (0..L).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).map(|x: Vec<f32>| { let m = x.iter().sum::<f32>() / L as f32; x.iter().map(|v| v - m).collect() }).collect(); // half of the rows below 0, whatever the weights lean to
            let mut all = vec![vec![0f32; L]; 3];
            unsafe { expert(e, kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &all.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for (x, y) in xs.iter().zip(&all) {
                let act = |v: f64| if v > 0.0 { (16.0 * (v / 16.0).tanh()).powi(2) } else { 0.0 };
                let mid: Vec<f64> = w1.chunks_exact(L).map(|w| act(w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum())).collect();
                let out: Vec<f64> = w2.chunks_exact(I).map(|w| w.iter().zip(&mid).map(|(a, b)| *a as f64 * b).sum()).collect();
                let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
                let (mut m, mut one) = (vec![0f32; I], vec![0f32; L]);
                unsafe { for p in 0..PARTS { layer1(e, kind, x.as_ptr(), p * I / PARTS, (p + 1) * I / PARTS, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e, kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                assert!((I / 8..I * 7 / 8).contains(&m.iter().filter(|&&v| v == 0.0).count()), "{t:?}: {}", m.iter().filter(|&&v| v == 0.0).count());
                for r in 0..L { assert!((out[r] - y[r] as f64).abs() < top * 1e-5 && (out[r] - one[r] as f64).abs() < top * 1e-5, "{t:?}, {r}: {} {} {}", out[r], y[r], one[r]); }
                // the other kind of processor, if this one has both
                if wide() && t[1] != MXFP4 {
                    let mut o = vec![0f32; L];
                    unsafe fn other<const TY: u32>(m: *const u8, inter: *const f32, q: usize, out: *mut f32) { avx2::second::<TY>(m, inter, q, out) }
                    for q in 0..PIECES { unsafe { with!(t[1], other, (m.as_ptr(), q, o.as_mut_ptr()), e.add(second_at(kind))) }; }
                    for r in 0..L { assert!((out[r] - o[r] as f64).abs() < top * 1e-5, "AVX2, {t:?}, {r}: {} {}", out[r], o[r]); }
                }
            }
        }
    }
    /// Microseconds on one thread, for each format: a first matrix, a second one with a sixth of its inputs, both kinds of processor.
    #[test] #[ignore] fn speed() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
        const MANY: usize = 24; // more than the caches hold
        let x: Vec<f32> = (0..L).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let mid: Vec<f32> = (0..I).map(|_| if next() % 6 == 0 { (next() % 1000) as f32 / 100.0 } else { 0.0 }).collect();
        for ty in crate::qwen4::any::LIST.into_iter().chain([MXFP4]) {
            let kind = kind([ty; 2]).unwrap();
            let size = used(kind).div_ceil(4096);
            let mut all = vec![Page([1; 4096]); size * MANY];
            let base = all.as_mut_ptr() as *mut u8;
            let (mut y, mut o) = (vec![0f32; I], vec![0f32; L]);
            let time = |f: &mut dyn FnMut(*const u8)| { let mut best = f64::MAX; for _ in 0..5 { let t = std::time::Instant::now(); for i in 0..MANY { f(unsafe { base.add(i * size * 4096) }); } best = best.min(t.elapsed().as_secs_f64() * 1e6 / MANY as f64); } best };
            let a = time(&mut |e| unsafe { layer1(e, kind, x.as_ptr(), 0, I, y.as_mut_ptr()) });
            let b = time(&mut |e| unsafe { for q in 0..PIECES { layer2(e, kind, mid.as_ptr(), q, o.as_mut_ptr()); } });
            println!("type {ty}: {a:6.0} {b:6.0}");
        }
    }
}
