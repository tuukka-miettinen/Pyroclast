// A routed expert of DeepSeek: down(silu(min(gate x, 10)) * clamp(up x, -10, 10)). Its bytes are those of the file, the three matrices one
// after the other, wherever it lies; see raw.rs. This is the maths of those that are not in VRAM.
use super::raw;
use crate::gguf::{IQ1_M, IQ2_XS, IQ2_XXS};
use crate::qwen4::experts::glu;

pub const H: usize = 5120;
pub const M: usize = 2304;
/// Weights per matrix.
pub const N: usize = H * M;
/// What the numbers before the product are limited to; the gate only from above.
pub const LIMIT: f32 = 10.0;

/// The formats of the experts of a layer: gate and up have the same one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Kind { pub up: u32, pub down: u32 }
impl Kind {
    pub const fn up_at(self) -> usize { raw::bytes(self.up, N) }
    pub const fn down_at(self) -> usize { 2 * raw::bytes(self.up, N) }
    pub const fn size(self) -> usize { self.down_at() + raw::bytes(self.down, N) }
    /// What the kernels call it: the format of gate and up, and three times that of down.
    pub fn number(self) -> i32 { let n = |t: u32| match t { IQ1_M => 0, IQ2_XXS => 1, IQ2_XS => 2, _ => unreachable!() }; n(self.up) + 3 * n(self.down) }
}
/// Room for any of them.
pub const LARGEST: usize = Kind { up: IQ2_XS, down: IQ2_XS }.size();

/// An expert in RAM.
#[derive(Clone, Copy)]
pub struct E { pub p: *const u8, pub kind: Kind }
unsafe impl Send for E {}
unsafe impl Sync for E {}

/// Parts the first and the second layer are cut into. An expert is large: with 16 of each, threads waited for the last ones.
pub const PARTS: usize = 48;
pub fn layer1_parts(_: usize) -> usize { PARTS }
pub const PIECES: usize = 32;

/// silu(min(g, 10)) * clamp(u, -10, 10) to `out`; `g` and `u` are overwritten.
unsafe fn meet(g: &mut [f32], u: &mut [f32], out: *mut f32) {
    for v in g.iter_mut() { *v = v.min(LIMIT); }
    for v in u.iter_mut() { *v = v.clamp(-LIMIT, LIMIT); }
    glu(g.as_ptr(), u.as_ptr(), out, g.len());
}
/// Values r0..r1 of the first layer for each of the inputs; r1 - r0 is a multiple of 16.
pub unsafe fn layer1(e: E, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) {
    let n = r1 - r0;
    let (mut g, mut u) = (vec![0f32; n * x.len()], vec![0f32; n * x.len()]);
    let up = e.p.add(e.kind.up_at());
    let to = |v: &mut Vec<f32>| -> Vec<*mut f32> { let p = v.as_mut_ptr(); (0..x.len()).map(|t| p.add(t * n)).collect() };
    if x.len() <= raw::FEW {
        raw::rows(e.kind.up, &[(e.p, &to(&mut g)), (up, &to(&mut u))], H, r0, r1, x);
    } else {
        raw::gemm(e.kind.up, e.p, H, r0, r1, x, &to(&mut g));
        raw::gemm(e.kind.up, up, H, r0, r1, x, &to(&mut u));
    }
    for (t, m) in mid.iter().enumerate() { meet(&mut g[t * n..(t + 1) * n], &mut u[t * n..(t + 1) * n], m.add(r0)); }
}
/// Piece `q` of the second layer for each of them.
pub unsafe fn layer2(e: E, mid: &[*const f32], q: usize, out: &[*mut f32]) {
    let (r0, r1) = (q * H / PIECES, (q + 1) * H / PIECES);
    let down = e.p.add(e.kind.down_at());
    let to: Vec<*mut f32> = out.iter().map(|o| o.add(r0)).collect();
    if mid.len() <= raw::FEW { raw::rows(e.kind.down, &[(down, &to)], M, r0, r1, mid); } else { raw::gemm(e.kind.down, down, M, r0, r1, mid, &to); }
}
/// The names the engine has for them: tokens that share an expert are calculated together.
pub use layer1 as first;
pub use layer2 as second;
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert (32 tokens: 1450).
pub const COST: (f64, f64) = (115.0, 45.0);
/// One whole expert for up to 32 inputs.
pub unsafe fn expert(e: E, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * M, 0.0);
    let base = tmp.as_mut_ptr();
    let mid: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * M)).collect();
    for r in (0..M).step_by(256) { layer1(e, x, r, r + 256, &mid); }
    let from: Vec<*const f32> = mid.iter().map(|&m| m as *const f32).collect();
    for q in 0..PIECES { layer2(e, &from, q, out); }
}

#[cfg(test)]
pub mod tests {
    use super::super::raw::tests::{dice, made_up};
    use super::*;
    use crate::cpu::{choose, cores, pin, Pool};
    use crate::qwen4::iq::tests::plain;
    use std::sync::atomic::{AtomicUsize, Ordering::*};
    pub const KINDS: [Kind; 3] = [Kind { up: IQ1_M, down: IQ2_XXS }, Kind { up: IQ2_XXS, down: IQ2_XS }, Kind { up: IQ2_XS, down: IQ1_M }];
    /// An expert of random weights, its matrices row after row.
    pub fn made_up_expert(k: Kind, next: &mut impl FnMut() -> u32) -> Vec<u8> {
        let mut e = vec![];
        for (ty, rows, kb) in [(k.up, M, H / 256), (k.up, M, H / 256), (k.down, H, M / 256)] { let m = made_up(ty, rows, kb, next); e.extend(&m[..m.len() - 4096]); }
        assert_eq!(e.len(), k.size());
        e.resize(LARGEST + 4096, 0);
        e
    }
    #[test] fn an_expert_against_the_formula() {
        let mut next = dice(1);
        for k in KINDS {
            let e = made_up_expert(k, &mut next);
            let xs: Vec<Vec<f32>> = (0..3).map(|_| (0..H).map(|_| ((next() % 2001) as f32 / 1000.0 - 1.0) * if k.up == IQ1_M { 600.0 } else { 60.0 }).collect()).collect(); // large enough for the limits
            let mut out = vec![vec![0f32; H]; 3];
            unsafe { expert(E { p: e.as_ptr(), kind: k }, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &out.iter_mut().map(|o| o.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            let mul = |ty: u32, at: usize, rows: std::ops::Range<usize>, x: &[f64]| -> Vec<f64> {
                let row = x.len() / 256 * raw::block(ty);
                rows.map(|r| e[at + r * row..at + (r + 1) * row].chunks_exact(raw::block(ty)).flat_map(|b| plain(ty, b)).zip(x).map(|(w, x)| w * x).sum()).collect()
            };
            let x: Vec<f64> = xs[1].iter().map(|&x| x as f64).collect();
            let (g, u) = (mul(k.up, 0, 0..M, &x), mul(k.up, k.up_at(), 0..M, &x));
            assert!(g.iter().any(|g| *g > 10.0) && u.iter().any(|u| *u < -10.0) && u.iter().any(|u| *u > 10.0), "nothing reaches the limits");
            let mid: Vec<f64> = g.iter().zip(&u).map(|(&g, &u)| { let g = g.min(10.0); g / (1.0 + (-g).exp()) * u.clamp(-10.0, 10.0) }).collect();
            let want = mul(k.down, k.down_at(), 0..96, &mid);
            let top = want.iter().fold(0f64, |a, b| a.max(b.abs()));
            for r in 0..96 { assert!(top > 1e-3 && (want[r] - out[1][r] as f64).abs() < top * 4e-6, "{k:?}, {r}: {} instead of {}", out[1][r], want[r]); }
            // in pieces, one token alone: as while writing
            let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
            let w = E { p: e.as_ptr(), kind: k };
            unsafe { for q in 0..PARTS { layer1(w, &[xs[1].as_ptr()], q * M / PARTS, (q + 1) * M / PARTS, &[m.as_mut_ptr()]); } for q in 0..PIECES { layer2(w, &[m.as_ptr()], q, &[one.as_mut_ptr()]); } }
            assert!(one.iter().zip(&out[1]).all(|(a, b)| a.to_bits() == b.to_bits()), "{k:?}: a token alone comes out differently");
        }
    }
    /// Microseconds per expert from RAM: `cargo test --release deepseek::experts::tests::speed -- --ignored --nocapture`.
    #[test] #[ignore] fn speed() {
        let threads = std::env::var("THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(cores().len().clamp(1, 16));
        pin(0);
        let pool = Pool::new(threads);
        pool.hot(true);
        const ROOM: usize = 6 << 30;
        let l = std::alloc::Layout::from_size_align(ROOM, 4096).unwrap();
        let mem = unsafe { std::alloc::alloc(l) } as usize;
        pool.run(256, &|j| unsafe { let (n, mut x) = (ROOM / 8 / 256, j as u64 * 0x9E37_79B9_7F4A_7C15 + 1); for i in j * n..(j + 1) * n { x ^= x << 13; x ^= x >> 7; x ^= x << 17; *(mem as *mut u64).add(i) = x; } });
        let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
        // how fast this RAM can be read at all
        let read = median((0..12).map(|i| {
            let t = std::time::Instant::now();
            pool.run(256, &|j| unsafe {
                #[target_feature(enable = "avx2")] unsafe fn sum(p: *const u8, n: usize) -> i64 { use std::arch::x86_64::*; let mut a = [_mm256_setzero_si256(); 4]; for i in (0..n).step_by(128) { for k in 0..4 { a[k] = _mm256_xor_si256(a[k], _mm256_loadu_si256(p.add(i + k * 32) as _)); } } _mm256_extract_epi64::<0>(_mm256_xor_si256(_mm256_xor_si256(a[0], a[1]), _mm256_xor_si256(a[2], a[3]))) }
                std::hint::black_box(sum((mem + (i % 6 << 30) + j * (1 << 22)) as *const u8, 1 << 22));
            });
            (1u64 << 30) as f64 / t.elapsed().as_secs_f64() / 1e9
        }).collect());
        println!("{threads} threads; RAM is read at {read:.1} GB/s; us per expert");
        let x: Vec<Vec<f32>> = (0..32).map(|t| (0..H).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        for want in ["avx512", "avx2"] {
            if choose(Some(want)).is_err() { continue; }
            for k in [Kind { up: IQ1_M, down: IQ1_M }, Kind { up: IQ2_XXS, down: IQ2_XXS }, Kind { up: IQ2_XS, down: IQ2_XS }] {
                let (all, next) = (ROOM / LARGEST - 1, AtomicUsize::new(0));
                let e = |i: usize| E { p: (mem + i * 97 % all * LARGEST) as *const u8, kind: k };
                let decode = |tokens: usize, same: bool| median((0..40).map(|_| {
                    let first = next.fetch_add(if same { 0 } else { 3 }, Relaxed);
                    let (mut m, mut o) = (vec![0f32; 3 * tokens * M], vec![0f32; 3 * tokens * H]);
                    let (mp, op) = (m.as_mut_ptr() as usize, o.as_mut_ptr() as usize);
                    let t = std::time::Instant::now();
                    let xs: Vec<usize> = (0..tokens).map(|t| x[t].as_ptr() as usize).collect();
                    pool.run(3 * PARTS, &|j| unsafe { let (i, p) = (if same { 0 } else { j / PARTS }, j % PARTS);
                        let (from, to): (Vec<_>, Vec<_>) = (0..tokens).map(|t| (xs[t] as *const f32, (mp as *mut f32).add((j / PARTS * tokens + t) * M))).unzip();
                        layer1(e(first + i), &from, p * M / PARTS, (p + 1) * M / PARTS, &to) });
                    pool.run(3 * PIECES, &|j| unsafe { let (i, p) = (if same { 0 } else { j / PIECES }, j % PIECES);
                        let (from, to): (Vec<_>, Vec<_>) = (0..tokens).map(|t| ((mp as *const f32).add((j / PIECES * tokens + t) * M), (op as *mut f32).add((j / PIECES * tokens + t) * H))).unzip();
                        layer2(e(first + i), &from, p, &to) });
                    t.elapsed().as_secs_f64() * 1e6 / 3.0
                }).collect());
                let (one, two, four, cached) = (decode(1, false), decode(2, false), decode(4, false), decode(1, true));
                let many = median((0..4).map(|_| {
                    let first = next.fetch_add(32, Relaxed);
                    let t = std::time::Instant::now();
                    pool.run(32, &|j| unsafe {
                        let mut out = vec![0f32; 32 * H];
                        let (xs, ys): (Vec<_>, Vec<_>) = (0..32).map(|t| (x[t].as_ptr(), out.as_mut_ptr().add(t * H))).unzip();
                        expert(e(first + j), &xs, &ys, &mut vec![]);
                    });
                    t.elapsed().as_secs_f64() * 1e6 / 32.0
                }).collect());
                let (three, five, six) = (decode(3, false), decode(5, false), decode(6, false));
                println!("{:8} {:.2} MiB: 1 token {one:6.1} ({:.1} GB/s; from the cache {cached:.1}), 2 tokens {two:.1}, 4 tokens {four:.1}, 32 tokens {many:.1}, 3 tokens {three:.1}, 5 tokens {five:.1}, 6 tokens {six:.1}", crate::cpu::kind(), k.size() as f64 / 1048576.0, k.size() as f64 / one / 1e3);
            }
        }
        pool.hot(false);
        unsafe { std::alloc::dealloc(mem as *mut u8, l) };
    }
}
