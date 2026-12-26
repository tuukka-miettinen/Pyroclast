// Experts of the files that fit none of the other kernel sets, which know a few formats each: finetunes and dynamic files in the common
// formats. Here every one of an expert's three matrices has a format of its own, any of LIST, and may have another in every block.
//
// Down comes first in a slot, then gate, then up, each a whole matrix of N weights as in kq.rs: low bits, scales, the f16 of every 256
// weights, upper bits. The kernels look up the formats when they run (kernels/any.h). Nothing is rounded.
use super::experts::{glu, place, H, M, PIECES};
use super::kq::{self, ext_at, gemm, rows32, sums, Matrix};
use crate::gguf::{BF16, F16, IQ3_S, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_0, Q4_K, Q5_0, Q5_K, Q6_K, Q8_0};

pub const LIST: [u32; 10] = [Q4_K, Q5_K, Q6_K, Q8_0, Q4_0, IQ4_XS, IQ3_S, Q3_K, Q2_K, Q5_0];
pub const N: usize = M * H;
/// What a draft head's matrices become if their format is none of LIST: its guesses are all checked.
pub const ROUGH: u32 = Q5_K;

/// The format of LIST that a matrix is held in: its own, or one that has the same numbers.
pub const fn held(ty: u32) -> u32 { if ty == Q2_0 { Q4_0 } else { ty } }
/// Whether a matrix can be held as it is.
pub fn fits(ty: u32) -> bool { LIST.contains(&held(ty)) }
/// Bytes of a matrix of n weights. Shared experts may have 16 bits per number too: then it lies as in the file.
pub const fn size(ty: u32, n: usize) -> usize { if matches!(ty, F16 | BF16) { n * 2 } else { kq::size(ty, n) } }

/// The number of an expert whose gate, up and down have these formats: their numbers in GGUF files, 5 bits each.
pub fn kind(t: [u32; 3]) -> Option<usize> { t.iter().all(|t| LIST.contains(t)).then(|| (t[0] | t[1] << 5 | t[2] << 10) as usize) }
/// Its formats: gate, up, down.
pub const fn types(kind: usize) -> [u32; 3] { [kind as u32 & 31, kind as u32 >> 5 & 31, kind as u32 >> 10] }
/// Where one of its matrices begins: 0 gate, 1 up, 2 down.
pub const fn at(kind: usize, which: usize) -> usize { let t = types(kind); match which { 2 => 0, 0 => kq::size(t[2], N), _ => kq::size(t[2], N) + kq::size(t[0], N) } }
/// Bytes of an expert.
pub const fn used(kind: usize) -> usize { at(kind, 1) + kq::size(types(kind)[1], N) }
pub fn parts_of(e: *mut u8, kind: usize, which: usize) -> [*mut u8; 4] { kq::parts(unsafe { e.add(at(kind, which)) }, N) }
/// Where the 32 weights from weight `i` of a matrix on go.
#[inline] pub fn seat(which: usize, i: usize) -> usize { let k = if which < 2 { H } else { M }; place(i / k, i % k / 32, k / 32) }

unsafe fn matrix<const TY: u32>(p: *const u8) -> Matrix<TY> { Matrix { m: p, n: N, ext: p.add(ext_at(N)) as _ } }
/// `$f` with the matrix at `$p`, whose format is `$ty` and which has `$kb` blocks of 32 columns.
macro_rules! with { ($f:ident, $ty:expr, $kb:expr, $p:expr, $($a:expr),*) => { match $ty {
    Q4_K => $f::<Q4_K, { $kb }>(matrix($p), $($a),*), Q5_K => $f::<Q5_K, { $kb }>(matrix($p), $($a),*), Q6_K => $f::<Q6_K, { $kb }>(matrix($p), $($a),*),
    Q8_0 => $f::<Q8_0, { $kb }>(matrix($p), $($a),*), Q4_0 => $f::<Q4_0, { $kb }>(matrix($p), $($a),*), IQ4_XS => $f::<IQ4_XS, { $kb }>(matrix($p), $($a),*),
    IQ3_S => $f::<IQ3_S, { $kb }>(matrix($p), $($a),*), Q3_K => $f::<Q3_K, { $kb }>(matrix($p), $($a),*), Q2_K => $f::<Q2_K, { $kb }>(matrix($p), $($a),*),
    _ => $f::<Q5_0, { $kb }>(matrix($p), $($a),*),
} } }
pub unsafe fn layer1(e: *const u8, kind: usize, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let (s, t) = (sums::<{ H / 16 }>(x), types(kind));
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        for (which, out) in [(0, &mut g), (1, &mut u)] { with!(rows32, t[which], H / 32, e.add(at(kind, which)), b, x, &s, out); }
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
pub unsafe fn layer2(e: *const u8, kind: usize, mid: *const f32, q: usize, out: *mut f32) {
    let s = sums::<{ M / 16 }>(mid);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) {
        let o = &mut *(out.add(b) as *mut [f32; 32]);
        with!(rows32, types(kind)[2], M / 32, e, b, mid, &s, o);
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are H floats each.
pub unsafe fn expert(e: *const u8, kind: usize, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let (base, t) = (tmp.as_mut_ptr(), types(kind));
    let at_ = |i: usize| (0..x.len()).map(|t| base.add((t * 3 + i) * M)).collect::<Vec<*mut f32>>(); // of a token: gate, up, their product
    for which in 0..2 { with!(gemm, t[which], H / 32, e.add(at(kind, which)), x, M, &at_(which)); }
    let mid: Vec<*const f32> = at_(0).into_iter().map(|b| { glu(b, b.add(M), b.add(2 * M), M); b.add(2 * M) as *const f32 }).collect();
    with!(gemm, t[2], M / 32, e, &mid, H, out);
}

/// Kinds for tests: every format once as gate, as up and as down; every format as both gate and up; and the pairs that have a loop of
/// their own (ANY_PAIRS in kernels/any.h). The first ones have none and go through the two matrices one after the other.
pub fn some() -> Vec<usize> {
    let n = LIST.len();
    let pairs = [(Q6_K, Q8_0), (Q4_K, Q6_K), (Q5_K, Q8_0), (Q4_K, Q5_K), (IQ4_XS, Q5_K)];
    (0..n).map(|i| [LIST[i], LIST[(i + 3) % n], LIST[(i + 7) % n]]).chain(LIST.map(|t| [t, t, Q6_K])).chain(pairs.map(|(g, u)| [g, u, Q8_0])).map(|t| kind(t).unwrap()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn kinds() {
        for a in LIST { for b in LIST { for c in LIST { let k = kind([a, b, c]).unwrap(); assert!(types(k) == [a, b, c] && k < 1 << 16); } } }
        assert_eq!(kind([Q4_K, Q4_K, crate::gguf::IQ2_XS]), None);
    }
    #[test] fn two_bits_fit_in_four() {
        let b: Vec<u8> = (0..4).flat_map(|b| crate::gguf::f32_to_f16(0.5 + b as f32).to_le_bytes().into_iter().chain((0..16).map(move |i| (i * 37 + b * 11) as u8))).collect();
        let mut m = vec![0u8; kq::size(Q4_0, 256)];
        unsafe { kq::store(Q4_0, &kq::read(Q2_0, &b), kq::parts(m.as_mut_ptr(), 256), 0, |c| c) };
        for (i, v) in kq::values(Q2_0, &b).into_iter().enumerate() {
            let want = ((b[i / 64 * 18 + 2 + i % 64 / 4] >> (i % 4 * 2) & 3) as f32 - 1.0) * (0.5 + (i / 64) as f32);
            let q = m[i / 32 * 16 + i % 16] >> (i % 32 / 16 * 4) & 15; // as the kernels read it
            assert!(v == want && (q as f32 - 8.0) * (0.5 + (i / 64) as f32) == want, "{i}: {v} {q} {want}");
        }
    }
    #[test] fn experts_of_any_kind() {
        if super::super::sizes::NEXT { return; } // its experts are 640 wide, no whole number of blocks
        let mut seed = 7u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for kind in some() {
            let mut e = vec![0u8; used(kind)];
            let mut want: Vec<Vec<f64>> = vec![]; // gate, up, down as plain matrices
            for which in 0..3 {
                let (ty, mut w) = (types(kind)[which], vec![]);
                for i in 0..N / 256 {
                    let mut b: Vec<u8> = (0..kq::bytes(ty)).map(|_| next() as u8).collect();
                    for at in kq::halves_at(ty) { b[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
                    w.extend(kq::tests::plain(ty, &b));
                    unsafe { kq::store(ty, &kq::read(ty, &b), parts_of(e.as_mut_ptr(), kind, which), i, |c| seat(which, i * 256 + c * 32)) };
                }
                want.push(w);
            }
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let mut many = vec![vec![0f32; H]; 5];
            unsafe { expert(e.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for (x, y) in xs.iter().zip(&many) {
                let row = |w: &[f64], r: usize| (0..H).map(|i| w[r * H + i] * x[i] as f64).sum::<f64>();
                let mid: Vec<f64> = (0..M).map(|r| { let g = row(&want[0], r); g / (1.0 + (-g).exp()) * row(&want[1], r) }).collect();
                let out: Vec<f64> = (0..H).map(|r| (0..M).map(|i| want[2][r * M + i] * mid[i]).sum()).collect();
                let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
                let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
                unsafe { for q in 0..M / 32 { layer1(e.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * 4e-6 && (out[r] - one[r] as f64).abs() < top * 4e-6, "{:?}, {r}: {} {} {}", types(kind), out[r], y[r], one[r]); }
            }
        }
    }
}
