// The experts that are not in VRAM (src/flash/mod.rs compiles this file once more, with its own sizes): down(silu(gate x) * (up x)), all three matrices Q8_0, FP32 sums. How they lie in memory, and
// which kernels compute them, those of avx512.rs or of avx2.rs.
use super::{avx2, avx512};
use crate::cpu::wide;

pub use super::sizes::{H, M};
/// One expert, the same bytes in RAM and in VRAM: gate and up in one matrix of 1024 rows (32 of gate, 32 of up, and so on), its
/// scales (one f16 per 32 weights), down, its scales.
pub const W1: usize = 2 * M * H;
pub const S1: usize = W1 / 16;
pub const W2: usize = H * M;
pub const S2: usize = W2 / 16;
pub const SLOT: usize = W1 + S1 + W2 + S2;
/// Both matrices lie in tiles of 256 rows x 64 columns, the pieces the GPU's matrix units take at a time: the number of the block
/// of 32 weights (and of its scale) for matrix row `q`, block `c` of the `kb` blocks of a row.
pub const TILE: usize = 256;
pub fn place(q: usize, c: usize, kb: usize) -> usize { q / TILE * TILE * kb + c / 2 * TILE * 2 + q % TILE * 2 + c % 2 }
pub fn pair_row(up: usize, r: usize) -> usize { (r >> 5) * 64 + up * 32 + (r & 31) }

/// 32 rows from row `q` on, times x.
unsafe fn rows32<const KB: usize>(w: *const u8, s: *const u8, q: usize, x: *const f32, out: &mut [f32; 32]) { if wide() { avx512::rows32::<KB>(w, s, q, x, out) } else { avx2::rows32::<KB>(w, s, q, x, out) } }
/// Y[t][r] = W[r] . X[t] for up to 32 tokens.
unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) { if wide() { avx512::gemm::<KB>(w, s, x, rows, y) } else { avx2::gemm::<KB>(w, s, x, rows, y) } }
/// out = silu(g) * u for `n` values, a multiple of 16.
pub(crate) unsafe fn glu(g: *const f32, u: *const f32, out: *mut f32, n: usize) { if wide() { avx512::glu(g, u, out, n) } else { avx2::glu(g, u, out, n) } }
/// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
pub unsafe fn layer1(e: *const u8, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let s = e.add(W1);
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        rows32::<{ H / 32 }>(e, s, pair_row(0, b), x, &mut g);
        rows32::<{ H / 32 }>(e, s, pair_row(1, b), x, &mut u);
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
pub const PIECES: usize = 16;
/// The same for the first layer.
pub const PARTS: usize = super::sizes::FIRST;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (55.0, 2.6);
/// What `time_cpu` finds on the same PC: microseconds per expert with 1 token and with 32. PYROCLAST_PACE=1 prints them.
pub const TIMED: (f64, f64) = (43.3, 91.6);
/// Piece `q` of the second layer.
pub unsafe fn layer2(e: *const u8, mid: *const f32, q: usize, out: *mut f32) {
    let w = e.add(W1 + S1);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) { rows32::<{ M / 32 }>(w, w.add(W2), b, mid, &mut *(out.add(b) as *mut [f32; 32])); }
}

/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are H floats each.
pub unsafe fn expert(e: *const u8, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    gemm::<{ H / 32 }>(e, e.add(W1), x, 2 * M, &both);
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(32) { glu(b.add(pair_row(0, r)), b.add(pair_row(1, r)), b.add(2 * M + r), 32); }
        b.add(2 * M) as *const f32
    }).collect();
    let w = e.add(W1 + S1);
    gemm::<{ M / 32 }>(w, w.add(W2), &mid, H, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn one_token_or_many() {
        let mut seed = 1u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let mut e = vec![0u8; SLOT];
        for (at, n) in [(0, W1), (W1 + S1, W2)] { for b in &mut e[at..at + n] { *b = (next() % 255) as i8 as u8; } }
        for (at, n) in [(W1, S1), (W1 + S1 + W2, S2)] { for i in 0..n / 2 { let h = crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-5); e[at + i * 2..at + i * 2 + 2].copy_from_slice(&h.to_le_bytes()); } }
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let w = |at: usize, r: usize, k: usize, i: usize, s: usize| { let b = place(r, i / 32, k / 32); e[at + b * 32 + i % 32] as i8 as f64 * crate::gguf::f16_to_f32(u16::from_le_bytes([e[s + b * 2], e[s + b * 2 + 1]])) as f64 };
        let mut many = vec![vec![0f32; H]; 5];
        unsafe { expert(e.as_ptr(), &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
        for (x, y) in xs.iter().zip(&many) {
            let row = |up, r| (0..H).map(|i| w(0, pair_row(up, r), H, i, W1) * x[i] as f64).sum::<f64>();
            let mid: Vec<f64> = (0..M).map(|r| { let g = row(0, r); g / (1.0 + (-g).exp()) * row(1, r) }).collect();
            let want: Vec<f64> = (0..H).map(|r| (0..M).map(|i| w(W1 + S1, r, M, i, W1 + S1 + W2) * mid[i]).sum()).collect();
            let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
            let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
            unsafe { for q in 0..M / 32 { layer1(e.as_ptr(), x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), m.as_ptr(), q, one.as_mut_ptr()); } }
            for r in 0..H { assert!((want[r] - y[r] as f64).abs() < top * 2e-6 && (want[r] - one[r] as f64).abs() < top * 2e-6, "{r}: {} {} {}", want[r], y[r], one[r]); }
        }
    }
    #[test] fn both_kinds_of_kernels_agree() {
        use super::super::kq::{self, Matrix};
        use crate::{cpu::tests::{odd_numbers, same}, gguf::{Q4_K, Q5_K, Q6_K}};
        if !is_x86_feature_detected!("avx512bw") || !is_x86_feature_detected!("avx512dq") || !is_x86_feature_detected!("avx512vl") { return; }
        let mut seed = 5u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        let v = odd_numbers();
        let u: Vec<f32> = v.iter().map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect();
        let (mut a, mut b) = (vec![0f32; v.len()], vec![0f32; v.len()]);
        unsafe { avx512::glu(v.as_ptr(), u.as_ptr(), a.as_mut_ptr(), v.len()); avx2::glu(v.as_ptr(), u.as_ptr(), b.as_mut_ptr(), v.len()); }
        same(&a, &b, "glu");
        let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 20001) as f32 / 1000.0 - 10.0).collect()).collect();
        let xp: Vec<_> = xs.iter().map(|x| x.as_ptr()).collect();
        // any bytes are weights in all formats, only the f16 must not be infinite or no number
        let w: Vec<u8> = (0..W1).map(|_| next() as u8).collect();
        let s: Vec<u8> = (0..S1).map(|i| if i % 2 == 0 { next() as u8 } else { (next() % 60) as u8 | (next() % 2 << 7) as u8 }).collect();
        let mut k = vec![0u8; kq::size(Q6_K, W1)];
        for b in &mut k { *b = next() as u8; }
        for i in kq::sup_at(W1)..kq::ext_at(W1) { if i % 2 == 1 { k[i] &= 0xBB; } }
        let mut t = [[0f32; H / 16]; 2];
        unsafe { avx512::sums(xp[0], &mut t[0]); avx2::sums(xp[0], &mut t[1]); }
        same(&t[0], &t[1], "sums");
        for which in 0..4 {
            let run = |wide: bool| unsafe {
                let mut one = vec![[0f32; 32]; 2 * M / 32];
                let mut many = vec![vec![0f32; 2 * M]; 5];
                let to: Vec<_> = many.iter_mut().map(|y| y.as_mut_ptr()).collect();
                macro_rules! k { ($m:ident, $ty:ident) => {{ let m = Matrix::<$ty> { m: k.as_ptr(), n: W1, ext: k[kq::ext_at(W1)..].as_ptr() as _ }; for (i, o) in one.iter_mut().enumerate() { $m::k_rows32::<$ty, { H / 32 }>(m, i * 32, xp[0], &t[0], o); } $m::k_gemm::<$ty, { H / 32 }>(m, &xp, 2 * M, &to); }} }
                macro_rules! all { ($m:ident) => { match which {
                    0 => { for (i, o) in one.iter_mut().enumerate() { $m::rows32::<{ H / 32 }>(w.as_ptr(), s.as_ptr(), i * 32, xp[0], o); } $m::gemm::<{ H / 32 }>(w.as_ptr(), s.as_ptr(), &xp, 2 * M, &to); }
                    1 => k!($m, Q4_K), 2 => k!($m, Q5_K), _ => k!($m, Q6_K),
                } } }
                if wide { all!(avx512) } else { all!(avx2) }
                (one.concat(), many.concat())
            };
            let (a, b) = (run(true), run(false));
            assert!(a.0.iter().chain(&a.1).all(|x| x.is_finite() && *x != 0.0));
            same(&a.0, &b.0, &format!("rows32, format {which}")); same(&a.1, &b.1, &format!("gemm, format {which}"));
        }
    }
}
