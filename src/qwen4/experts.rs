// AVX2 and AVX-512 kernels for experts that are not in VRAM: down(silu(gate x) * (up x)), all three matrices Q8_0, FP32 sums.
use std::arch::x86_64::*;

pub const H: usize = 2048;
pub const M: usize = 512;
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

pub const PIECES: usize = 16;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = (55.0, 2.6);

// Keep the arithmetic and accumulation order identical in both CPU backends.
macro_rules! kernels {
    ($($feature:meta),*) => {
        /// x / (1 + e^-x)
        #[inline]
        $(#[$feature])*
        pub(crate) unsafe fn silu16(x: F32x16) -> F32x16 {
            let s = v_set1_ps;
            let t = v_max_ps(v_min_ps(v_sub_ps(v_setzero_ps(), x), s(88.0)), s(-100.0));
            let n = v_roundscale_ps::<0>(v_mul_ps(t, s(std::f32::consts::LOG2_E)));
            let r = v_fnmadd_ps(n, s(-2.121_944_4e-4), v_fnmadd_ps(n, s(0.693_359_4), t));
            let mut p = s(1.0 / 5040.0);
            for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] { p = v_fmadd_ps(p, r, s(c)); }
            v_div_ps(x, v_add_ps(v_scalef_ps(p, n), s(1.0)))
        }
        /// Two blocks of 16 weights, not yet scaled.
        #[inline]
        $(#[$feature])*
        unsafe fn block(p: *const i8) -> (F32x16, F32x16) {
            let w = |p: *const i8| v_signed_bytes_ps(_mm_loadu_si128(p as _));
            (w(p), w(p.add(16)))
        }
        #[inline]
        $(#[$feature])*
        unsafe fn scales(s: *const u16, n: usize, out: *mut f32) { for i in (0..n).step_by(16) { v_storeu_ps(out.add(i), v_cvtph_ps(_mm256_loadu_si256(s.add(i) as _))); } }

        /// 32 rows from row `q` on, times x. Step by step through the tiles, so that memory is read in pieces of 2 KiB.
        #[inline]
        $(#[$feature])*
        unsafe fn rows32<const KB: usize>(w: *const u8, s: *const u8, q: usize, x: *const f32, out: &mut [f32; 32]) {
            let mut a = [v_setzero_ps(); 32];
            let mut sc = [0f32; 64];
            for c in (0..KB).step_by(2) {
                let at = place(q, c, KB);
                let p = w.add(at * 32) as *const i8;
                if c + 2 < KB { for l in 0..32 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
                scales((s as *const u16).add(at), 64, sc.as_mut_ptr());
                let xp = x.add(c * 32);
                let v = [v_loadu_ps(xp), v_loadu_ps(xp.add(16)), v_loadu_ps(xp.add(32)), v_loadu_ps(xp.add(48))];
                for r in 0..32 {
                    let (l0, h0) = block(p.add(r * 64));
                    let (l1, h1) = block(p.add(r * 64 + 32));
                    let d = v_fmadd_ps(h0, v[1], v_mul_ps(l0, v[0]));
                    let e = v_fmadd_ps(h1, v[3], v_mul_ps(l1, v[2]));
                    a[r] = v_fmadd_ps(e, v_set1_ps(*sc.get_unchecked(r * 2 + 1)), v_fmadd_ps(d, v_set1_ps(*sc.get_unchecked(r * 2)), a[r]));
                }
            }
            for r in 0..32 { out[r] = v_reduce_add_ps(a[r]); }
        }
        /// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
        $(#[$feature])*
        pub unsafe fn layer1(e: *const u8, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
            let s = e.add(W1);
            let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
            for b in (r0..r1).step_by(32) {
                rows32::<64>(e, s, pair_row(0, b), x, &mut g);
                rows32::<64>(e, s, pair_row(1, b), x, &mut u);
                for i in [0, 16] { v_storeu_ps(mid.add(b + i), v_mul_ps(silu16(v_loadu_ps(g.as_ptr().add(i))), v_loadu_ps(u.as_ptr().add(i)))); }
            }
        }
        /// Piece `q` of the second layer.
        $(#[$feature])*
        pub unsafe fn layer2(e: *const u8, mid: *const f32, q: usize, out: *mut f32) {
            let w = e.add(W1 + S1);
            for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) { rows32::<16>(w, w.add(W2), b, mid, &mut *(out.add(b) as *mut [f32; 32])); }
        }

        /// Y[t][r] = W[r] . X[t] for up to 32 tokens: a piece of 16 rows x 64 columns is decoded once into L1 and meets all of them.
        #[inline]
        $(#[$feature])*
        unsafe fn gemm<const KB: usize>(w: *const u8, s: *const u8, x: &[*const f32], rows: usize, y: &[*mut f32]) {
            #[repr(align(64))]
            struct Piece([f32; 16 * 64]);
            let mut piece = Piece([0.0; 16 * 64]);
            let pp = piece.0.as_mut_ptr();
            let mut sc = [0f32; 32];
            for q in (0..rows).step_by(16) {
                let mut a = [[v_setzero_ps(); 16]; 32];
                for c in (0..KB).step_by(2) {
                    let at = place(q, c, KB);
                    let p = w.add(at * 32) as *const i8;
                    if c + 2 < KB { for l in 0..16 { _mm_prefetch::<_MM_HINT_T0>(p.add(TILE * 64 + l * 64)); } }
                    scales((s as *const u16).add(at), 32, sc.as_mut_ptr());
                    for b in 0..32 {
                        let f = v_set1_ps(*sc.get_unchecked(b));
                        let (lo, hi) = block(p.add(b * 32));
                        v_store_ps(pp.add(b * 32), v_mul_ps(lo, f));
                        v_store_ps(pp.add(b * 32 + 16), v_mul_ps(hi, f));
                    }
                    for (t, xt) in x.iter().enumerate() {
                        let xp = xt.add(c * 32);
                        let v = [v_loadu_ps(xp), v_loadu_ps(xp.add(16)), v_loadu_ps(xp.add(32)), v_loadu_ps(xp.add(48))];
                        let at = a.get_unchecked_mut(t);
                        for r in 0..16 {
                            let rp = pp.add(r * 64);
                            let d = v_fmadd_ps(v_load_ps(rp.add(16)), v[1], v_mul_ps(v_load_ps(rp), v[0]));
                            let e = v_fmadd_ps(v_load_ps(rp.add(48)), v[3], v_mul_ps(v_load_ps(rp.add(32)), v[2]));
                            at[r] = v_add_ps(at[r], v_add_ps(d, e));
                        }
                    }
                }
                for (t, yt) in y.iter().enumerate() { for r in 0..16 { *yt.add(q + r) = v_reduce_add_ps(a[t][r]); } }
            }
        }
        /// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
        $(#[$feature])*
        pub unsafe fn expert(e: *const u8, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
            tmp.resize(x.len() * 3 * M, 0.0);
            let base = tmp.as_mut_ptr();
            let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
            gemm::<64>(e, e.add(W1), x, 2 * M, &both);
            let mid: Vec<*const f32> = both.iter().map(|&b| {
                for r in (0..M).step_by(16) { v_storeu_ps(b.add(2 * M + r), v_mul_ps(silu16(v_loadu_ps(b.add(pair_row(0, r)))), v_loadu_ps(b.add(pair_row(1, r))))); }
                b.add(2 * M) as *const f32
            }).collect();
            let w = e.add(W1 + S1);
            gemm::<16>(w, w.add(W2), &mid, H, out);
        }

    };
}

pub(super) mod avx2 {
    use super::*;
    use crate::cpu::simd16::*;
    kernels!();
}
pub(super) mod avx512 {
    use super::*;
    use crate::cpu::simd512::*;
    kernels!(target_feature(enable = "avx512f,avx512dq,avx512bw,avx512vl"));
}

/// Values r0..r1 of silu(gate x) * (up x).
pub unsafe fn layer1(e: *const u8, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    if crate::cpu::avx512() { avx512::layer1(e, x, r0, r1, mid) } else { avx2::layer1(e, x, r0, r1, mid) }
}
/// Piece q of the second layer.
pub unsafe fn layer2(e: *const u8, mid: *const f32, q: usize, out: *mut f32) {
    if crate::cpu::avx512() { avx512::layer2(e, mid, q, out) } else { avx2::layer2(e, mid, q, out) }
}
/// One whole Q8 expert for up to 32 tokens.
pub unsafe fn expert(e: *const u8, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    if crate::cpu::avx512() { avx512::expert(e, x, out, tmp) } else { avx2::expert(e, x, out, tmp) }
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
            unsafe { for q in 0..16 { layer1(e.as_ptr(), x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), m.as_ptr(), q, one.as_mut_ptr()); } }
            for r in 0..H { assert!((want[r] - y[r] as f64).abs() < top * 2e-6 && (want[r] - one[r] as f64).abs() < top * 2e-6, "{r}: {} {} {}", want[r], y[r], one[r]); }
        }
    }
}
