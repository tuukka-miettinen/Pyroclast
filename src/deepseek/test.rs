// `pyroclast deepseek-test`: every kernel alone, on made-up numbers, against plain.rs. No model needed.
use super::args::*;
use super::experts::{self, Kind, M};
use super::plain::{self, *};
use super::raw;
use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16, IQ1_M, IQ2_XS, IQ2_XXS, Q5_K};
use crate::hip::{self, Module, Ptr, Stream};
use crate::qwen4::{iq, kq};
pub use rayon_free::each;
use std::time::Instant;

/// Rows of work on all cores, without a library.
mod rayon_free {
    pub fn each<T: Send, F: Fn(usize) -> T + Sync>(n: usize, f: F) -> Vec<T> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut all: Vec<(usize, T)> = std::thread::scope(|s| {
            let h: Vec<_> = (0..threads).map(|_| s.spawn(|| { let mut v = vec![]; loop { let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed); if i >= n { return v; } v.push((i, f(i))); } })).collect();
            h.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        all.sort_by_key(|a| a.0);
        all.into_iter().map(|a| a.1).collect()
    }
}

struct Lab { s: Stream, m: Module, seed: u64, fail: bool }
impl Lab {
    fn next(&mut self) -> u32 { let s = &mut self.seed; *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; (*s >> 16) as u32 }
    /// About as normal numbers are: most of them small, some large.
    fn num(&mut self) -> f32 { let a = (0..4).map(|_| (self.next() % 20001) as f32 / 10000.0 - 1.0).sum::<f32>(); a * 0.9 }
    fn nums(&mut self, n: usize, by: f32) -> Vec<f32> { (0..n).map(|_| self.num() * by).collect() }
    fn up<T: Copy>(&self, v: &[T]) -> Ptr { let n = std::mem::size_of_val(v); let p = hip::malloc(n.max(256)); self.s.copy_h2d(p, v.as_ptr() as _, n); self.s.sync(); p }
    fn room(&self, n: usize) -> Ptr { let p = hip::malloc(n); self.s.zero(p, n); self.s.sync(); p }
    fn get<T: Copy + Default>(&self, p: Ptr, n: usize) -> Vec<T> { let mut v = vec![T::default(); n]; self.s.copy_d2h(v.as_mut_ptr() as _, p, std::mem::size_of_val(&v[..])); self.s.sync(); v }
    fn run<A: Copy>(&self, name: &str, groups: (usize, usize), local: u32, a: &A) { self.s.launch(self.m.get(name), (groups.0 as u32, groups.1 as u32), local, a); self.s.sync(); }
    fn told(&mut self, what: &str, good: bool, how: String) { self.fail |= !good; println!("  {what:58} {how}{}", if good { "" } else { "  <-- FAIL" }); }
    /// Relative error of all together.
    fn near(&mut self, what: &str, got: &[f32], want: &[f64], limit: f64) {
        let e = off(got, want);
        self.told(what, e < limit, format!("off by {e:.1e}"));
    }
    /// Numbers with few bits: a sum that lies between two of them may fall to either side.
    fn few(&mut self, what: &str, got: &[f64], want: &[f64], limit: f64) {
        let other = got.iter().zip(want).filter(|(g, w)| !((*g - *w).abs() <= 1e-6 * w.abs())).count();
        self.told(what, got.len() == want.len() && !got.is_empty() && other as f64 <= limit * got.len() as f64, format!("{other} of {} differ", got.len()));
    }
}
fn off(got: &[f32], want: &[f64]) -> f64 {
    let (e, b) = got.iter().zip(want).fold((0f64, 0f64), |a, (g, w)| (a.0 + (*g as f64 - w).powi(2), a.1 + w * w));
    if got.len() == want.len() && b > 0.0 { (e / b).sqrt() } else { f64::NAN }
}
fn wide(v: &[f32]) -> Vec<f64> { v.iter().map(|x| *x as f64).collect() }

// ---------------------------------------------------------------- made-up matrices: their bytes as the kernels want them, and their weights
fn eight(l: &mut Lab, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let q: Vec<u8> = (0..n * k).map(|_| (l.next() % 255) as u8 ^ 128).collect();
    let sc: Vec<u16> = (0..n * k / 32).map(|_| f32_to_f16(1e-4 + (l.next() % 100) as f32 * 1e-6)).collect();
    let w = q.iter().enumerate().map(|(i, q)| *q as i8 as f32 * f16_to_f32(sc[i / 32])).collect();
    (q.into_iter().chain(sc.iter().flat_map(|s| s.to_le_bytes())).collect(), w)
}
fn brain(l: &mut Lab, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let b: Vec<u16> = (0..n * k).map(|_| ((l.num() * 0.02).to_bits() >> 16) as u16).collect();
    (b.iter().flat_map(|b| b.to_le_bytes()).collect(), b.iter().map(|b| bf16_to_f32(*b)).collect())
}
fn five(l: &mut Lab, n: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let (mut m, mut w) = (vec![0u8; kq::size(Q5_K, n * k)], Vec::with_capacity(n * k));
    for i in 0..n * k / 256 {
        let mut b: Vec<u8> = (0..kq::bytes(Q5_K)).map(|_| l.next() as u8).collect();
        for at in [0, 2] { b[at..at + 2].copy_from_slice(&f32_to_f16((1.0 + (l.next() % 100) as f32 * 0.01) * if at == 0 { 2e-5 } else { 3e-4 }).to_le_bytes()); }
        w.extend(kq::values(Q5_K, &b));
        unsafe { kq::store(Q5_K, &kq::read(Q5_K, &b), kq::parts(m.as_mut_ptr(), n * k), i, |c| i * 8 + c) };
    }
    (m, w)
}
/// Rows of w times x.
pub fn times(w: &[f32], x: &[f64]) -> Vec<f64> { let k = x.len(); each(w.len() / k, |r| w[r * k..(r + 1) * k].iter().zip(x).map(|(w, x)| *w as f64 * x).sum()) }

fn streams(l: &mut Lab) {
    println!("The four streams");
    const T: usize = 3;
    let (f, base, scale) = (l.nums(24 * S * H, 0.02), l.nums(24, 1.0), vec![0.9f32, 1.1, 1.3]);
    let nw = l.nums(H, 1.0);
    let u = l.nums(T * H, 1.0);
    let (pf, pb, ps, pn, pu) = (l.up(&f), l.up(&base), l.up(&scale), l.up(&nw), l.up(&u));
    let (st, mix, x, part, y) = (l.room(T * S * H * 4), l.room(T * 24 * 4), l.room(T * H * 4), l.room(T * 20 * 32 * 4), l.room(T * H * 4));
    let (f, base, scale, nw) = (wide(&f), wide(&base), wide(&scale), wide(&nw));
    let mut h: Vec<Vec<f64>> = (0..T).map(|t| (0..S).flat_map(|_| wide(&u[t * H..(t + 1) * H])).collect()).collect();
    let mut m: Vec<Mix> = vec![Mix { pre: [1.0, 0.0, 0.0, 0.0], post: [0.0; S], comb: [[0.0; S]; S] }; T];
    for (step, how) in [(0, 1), (1, 0), (2, 0), (3, 2)] {
        if how == 0 { for t in 0..T { h[t] = spread(&h[t], &m[t], &wide(&u[t * H..(t + 1) * H])); } }
        l.run("d_wide", (20, T), 256, &WideArgs { st, u: pu, mix, func: pf, x, part, how, t: T as i32 });
        l.run("d_fin", (T, 1), 256, &FinArgs { part, scale: ps, base: pb, mix, x, norm: pn, y });
        let want: Vec<f64> = (0..T).flat_map(|t| plain::norm(&gather(&h[t], &m[t].pre), &nw)).collect();
        let got = l.get::<f32>(y, T * H);
        l.near(&format!("step {step} (how {how}): the next half's input"), &got, &want, 3e-6);
        m = (0..T).map(|t| mixes(&h[t], &f, &base, &scale)).collect();
        let want: Vec<f64> = m.iter().flat_map(|m| m.pre.iter().chain(&m.post).chain(m.comb.iter().flatten()).cloned().collect::<Vec<_>>()).collect();
        let got = l.get::<f32>(mix, T * 24);
        l.near(&format!("step {step} (how {how}): how the streams mix"), &got, &want, 3e-6);
        let got = l.get::<f32>(st, T * S * H);
        l.near(&format!("step {step} (how {how}): the streams"), &got, &h.concat(), 3e-6);
    }
    println!("The table of word groups");
    let mut rows = vec![0u8; T * 192 * 18];
    for b in rows.chunks_exact_mut(18) { for v in b.iter_mut() { *v = l.next() as u8; } let s = f32_to_f16(1e-3 + (l.next() % 100) as f32 * 1e-5); b[..2].copy_from_slice(&s.to_le_bytes()); }
    let near: Vec<f64> = rows.chunks_exact(18).flat_map(|b| { let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64; (0..32).map(|i| s * kq::STEPS[(b[2 + i % 16] >> (i / 16 * 4) & 15) as usize] as f64).collect::<Vec<_>>() }).collect();
    let pr = l.up(&rows);
    let ny = l.room(T * 6144 * 4);
    l.run("d_near", (T, 1), 192, &NearArgs { rows: pr, y: ny });
    let got = l.get::<f32>(ny, T * 6144);
    l.near("the table's numbers", &got, &near, 1e-7);
    let (kv, gate) = (l.nums(T * 5 * H, 0.7), l.nums(4 * H, 1.0));
    let (pk, pg, on) = (l.up(&kv), l.up(&gate), l.up(&[1u32, 0, 1]));
    for t in 0..T {
        h[t] = spread(&h[t], &m[t], &wide(&u[t * H..(t + 1) * H]));
        if t != 1 { engram(&mut h[t], &wide(&kv[t * 5 * H..(t + 1) * 5 * H]), &wide(&gate)); }
    }
    l.run("d_engram", (T, 1), 256, &EngramArgs { st, u: pu, mix, kv: pk, gate: pg, on, how: 0, pad: 0 });
    let got = l.get::<f32>(st, T * S * H);
    l.near("the streams after it", &got, &h.concat(), 3e-6);
    // words: Q8_0 as the file has it
    let mut table = vec![0u8; 50 * 5440];
    for b in table.chunks_exact_mut(34) { for v in b.iter_mut() { *v = l.next() as u8; } let s = f32_to_f16(1e-3 + (l.next() % 100) as f32 * 1e-5); b[..2].copy_from_slice(&s.to_le_bytes()); }
    let ids = [7u32, 49, 0];
    let want: Vec<f64> = ids.iter().flat_map(|&i| table[i as usize * 5440..(i as usize + 1) * 5440].chunks_exact(34).flat_map(|b| { let s = f16_to_f32(u16::from_le_bytes([b[0], b[1]])) as f64; b[2..].iter().map(|&q| q as i8 as f64 * s).collect::<Vec<_>>() }).collect::<Vec<_>>()).collect();
    let (pt, pi) = (l.up(&table), l.up(&ids));
    l.run("d_embed", (T, 1), 160, &EmbedArgs { table: pt, ids: pi, u: x });
    let got = l.get::<f32>(x, T * H);
    l.near("words", &got, &want, 1e-7);
    for p in [pf, pb, ps, pn, pu, st, mix, x, part, y, pr, ny, pk, pg, on, pt, pi] { hip::free(p); }
}

fn matrices(l: &mut Lab) {
    println!("Matrices");
    // (kernel, width of x, threads, rows per group, the parts: (format, rows))
    let list: [(&str, usize, u32, usize, usize, [(char, usize); 2]); 6] = [("d_in", H, 160, 4, 0, [('8', 1792), ('b', 1056)]), ("d_qb", QR, 160, 16, 0, [('5', 2048), ('b', 4096)]), ("d_outa", 4096, 128, 4, 8, [('5', 8192), ('-', 0)]),
        ("d_mul_8192", 8192, 256, 4, 1, [('5', 128), ('-', 0)]), ("d_mul_5120", H, 160, 4, 1, [('5', 256), ('-', 0)]), ("d_mul_6144", 6144, 192, 4, 1, [('5', 256), ('-', 0)])];
    for (name, k, local, per, parts, two) in list {
        let made: Vec<(Vec<u8>, Vec<f32>)> = two.iter().map(|&(f, n)| match f { '8' => eight(l, n, k), '5' => five(l, n, k), 'b' => brain(l, n, k), _ => (vec![0; 4], vec![]) }).collect();
        let p: Vec<Ptr> = made.iter().map(|m| l.up(&m.0)).collect();
        let (n, width) = (two[0].1 + two[1].1, k * parts.max(1));
        let x = l.nums(6 * width, 1.0);
        let (px, y) = (l.up(&x), l.room(6 * n * 4));
        let want: Vec<f64> = (0..6).flat_map(|t| {
            let x = wide(&x[t * width..(t + 1) * width]);
            if parts == 8 { (0..8).flat_map(|g| times(&made[0].1[g * 1024 * k..(g + 1) * 1024 * k], &x[g * k..(g + 1) * k])).collect() }
            else { made.iter().flat_map(|m| times(&m.1, &x)).collect::<Vec<_>>() }
        }).collect();
        let mut worst = 0f64;
        for t in 1..=6 {
            l.s.zero(y, 6 * n * 4);
            let groups = two[0].1 / per + two[1].1 / per;
            if parts == 0 { l.run(&format!("{name}_t{t}"), (groups, 1), local, &InArgs { a: Part { w: p[0], n: two[0].1 as i32, at: 0 }, b: Part { w: p[1], n: two[1].1 as i32, at: two[0].1 as i32 }, x: px, y, stride: n as i32, pad: 0 }); }
            else { l.run(&format!("{name}_t{t}"), (groups, 1), local, &MulArgs { w: p[0], x: px, y, n: n as i32, stride: n as i32 }); }
            let got = l.get::<f32>(y, t * n);
            let e = off(&got, &want[..t * n]);
            worst = if e < worst { worst } else { e };
        }
        l.told(&format!("{name}, 1 to 6 tokens"), worst < 1e-6, format!("off by {worst:.1e}"));
        for p in p.into_iter().chain([px, y]) { hip::free(p); }
    }
    // the gate, and gate and up of the shared expert with what comes after them
    let ((g, gw), (w, ww)) = (brain(l, EXPERTS, H), five(l, 2 * M, H));
    let x = l.nums(6 * H, 1.5);
    let (pg, pw, px, lo, mid) = (l.up(&g), l.up(&w), l.up(&x), l.room(6 * EXPERTS * 4), l.room(6 * M * 4));
    let (mut e1, mut e2) = (0f64, 0f64);
    let want: Vec<(Vec<f64>, Vec<f64>)> = (0..6).map(|t| { let x = wide(&x[t * H..(t + 1) * H]); let (a, b) = (times(&ww[..M * H], &x), times(&ww[M * H..], &x)); (times(&gw, &x), a.iter().zip(&b).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect()) }).collect();
    let cut = want.iter().flat_map(|w| &w.1).filter(|v| v.abs() > 50.0).count();
    for t in 1..=6 {
        l.run(&format!("d_gates_t{t}"), (EXPERTS / 4 + M / 2, 1), 160, &GateArgs { gate: pg, w: pw, x: px, logits: lo, mid });
        let (a, b) = (l.get::<f32>(lo, t * EXPERTS), l.get::<f32>(mid, t * M));
        e1 = e1.max(off(&a, &want[..t].iter().flat_map(|w| w.0.clone()).collect::<Vec<_>>()));
        e2 = e2.max(off(&b, &want[..t].iter().flat_map(|w| w.1.clone()).collect::<Vec<_>>()));
    }
    l.told("d_gates: which experts", e1 < 1e-6, format!("off by {e1:.1e}"));
    l.told("d_gates: the shared expert's first layer", e2 < 1e-6, format!("off by {e2:.1e} ({cut} products near their limit)"));
    for p in [pg, pw, px, lo, mid] { hip::free(p); }
}

/// What the context's memory says about key j of a source, and the key to find it by.
fn kept(mem: &[u8], src: usize, j: usize) -> (Vec<f64>, Vec<f64>) {
    let n = if src < 3 { 2048 } else { 4096 };
    let (b, i) = (j / n, j % n);
    let p = &mem[mem.len() - (b + 1) * KV_BLOCK + src * 2048 * KEY..];
    let four = |c: u8| [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] * if c & 8 != 0 { -1.0 } else { 1.0 };
    let half = |b: u8, up: bool| four(if up { b >> 4 } else { b & 15 });
    let small = |c: u8| if c < 8 { c as f64 / 512.0 } else { (1.0 + (c & 7) as f64 / 8.0) * 2f64.powi((c >> 3) as i32 - 7) };
    let key = (0..HD).map(|d| half(p[i * 256 + d / 16 * 8 + d % 8], d % 16 >= 8) * small(p[n * 256 + i * 32 + d / 16])).collect();
    let find = (0..ID).map(|d| half(p[n * 288 + i * 64 + d / 64 * 32 + d % 32], d % 64 >= 32) * 2f64.powi(p[n * 352 + i * 4 + d / 32] as i32 - 127)).collect();
    (key, find)
}
// ROCm can give the same zero opposite signs in the two output formats.
// Compare the rounded values exactly and report any sign-only differences.
fn prompt_attention_diff(half: &[u16], decode: &[f64]) -> (usize, usize) {
    let mut different = half.len().abs_diff(decode.len());
    let mut zero_signs = 0;
    for (&h, &g) in half.iter().zip(decode) {
        let expected = f32_to_f16(g as f32);
        if f16_to_f32(h) != f16_to_f32(expected) { different += 1; }
        else if h != expected { zero_signs += 1; }
    }
    (different, zero_signs)
}

#[test]
fn prompt_attention_rounding() {
    assert_eq!(prompt_attention_diff(&[0, 0x8000, 0x3c00], &[-0.0, 0.0, 1.0]), (0, 2));
    assert_eq!(prompt_attention_diff(&[1, 0x3c01, 0x7e00], &[0.0, 1.0, f64::NAN]), (3, 0));
    assert_eq!(prompt_attention_diff(&[0], &[]), (1, 0));
}

fn attention(l: &mut Lab) {
    println!("Keys, the search among them, attention");
    const STRIDE: usize = 2848;
    const N: usize = 40;                                   // tokens, in passes of up to 6
    let (qn, kn, cn, fnorm) = (l.nums(QR, 1.0), l.nums(HD, 1.0), l.nums(HD, 0.2), l.nums(ID, 1.0));
    let (find, fw) = brain(l, ID, HD);
    let t2 = turns(true);
    let (pqn, pkn, pcn, pfn, pfind, pt) = (l.up(&qn), l.up(&kn), l.up(&cn), l.up(&fnorm), l.up(&find), l.up(&t2));
    let (qn, kn, cn, fnorm, fw) = (wide(&qn), wide(&kn), wide(&cn), wide(&fnorm), wide(&fw));
    // two blocks of context, full of made-up keys
    let mut mem: Vec<u8> = (0..2 * KV_BLOCK).map(|_| l.next() as u8).collect();
    for b in 0..2 { for (src, n) in [(0, 2048), (1, 2048), (2, 2048), (3, 4096)] {
        let p = &mut mem[(1 - b) * KV_BLOCK + src * 2048 * KEY..];
        for i in 0..n * 32 { p[n * 256 + i] = 40 + p[n * 256 + i] % 24; }
        for i in 0..n * 4 { p[n * 352 + i] = 124 + p[n * 352 + i] % 4; }
    } }
    let pm = l.up(&mem);
    let end = pm + mem.len() as u64;
    // Two logical pages in the opposite physical order with an unrelated
    // zero page between them. Exercise the same cases with both layouts.
    let first = l.room(3 * KV_BLOCK);
    let second = first + (2 * KV_BLOCK) as Ptr;
    l.s.copy_d2d(first, pm + KV_BLOCK as Ptr, KV_BLOCK);
    l.s.copy_d2d(second, pm, KV_BLOCK);
    let pages = l.up(&[first, second]);
    let mapped = pages | 1;
    let (win, pairs, qr) = (l.room(256 * HD * 2), l.room(16 * 1024 * 4), l.room(6 * QR * 4));
    let y = l.nums(N * STRIDE, 1.0);
    let py = l.up(&y);
    for (src, first) in [(1usize, 4095usize), (3, 5001)] {
        let ratio = if src < 3 { 2 } else { 1 };
        let mut at = 0;
        let mut step = 0;
        let mut squeezed = vec![];
        while at < N {
            let t = (step % 6 + 1).min(N - at); step += 1;
            let pos = first + at;
            let yy = py + (at * STRIDE * 4) as u64;
            l.run("d_prep", (t, 1), 256, &PrepArgs { y: yy, qn: pqn, kn: pkn, turns: pt, qr, win, pairs: if src < 3 { pairs } else { 0 }, pos: pos as i32, stride: STRIDE as i32, ring: 255, pring: 15 });
            squeezed.extend(l.get::<f32>(qr, t * QR));
            let (j0, j1) = (pos / ratio, (pos + t) / ratio);
            for end in [end, mapped] {
                l.run("d_latent", (j1 - j0, 1), 256, &LatentArgs { y: yy, pairs, norm: pcn, find: pfind, fnorm: pfn, turns: pt, end, src: src as i32, first: j0 as i32, pos: pos as i32, stride: STRIDE as i32, pring: 15, pad: 0 });
            }
            at += t;
        }
        let of = |p: usize, a: usize, n: usize| wide(&y[(p - first) * STRIDE + a..(p - first) * STRIDE + a + n]);
        let want: Vec<f64> = (first..first + N).flat_map(|p| plain::norm(&of(p, 0, QR), &qn)).collect();
        l.near(&format!("source {src}: the squeezed queries"), &squeezed, &want, 1e-6);
        let w = l.get::<u16>(win, 256 * HD);
        let got: Vec<f64> = (first..first + N).flat_map(|p| w[p % 256 * HD..(p % 256 + 1) * HD].iter().map(|h| f16_to_f32(*h) as f64).collect::<Vec<_>>()).collect();
        let want: Vec<f64> = (first..first + N).flat_map(|p| window_key(plain::norm(&of(p, QR, HD), &kn), &t2, p)).collect();
        l.few(&format!("source {src}: the window's keys"), &got, &want, 2e-4);
        l.s.copy_d2h(mem.as_mut_ptr(), pm, mem.len()); l.s.sync();
        let (mut g, mut w) = ((vec![], vec![]), (vec![], vec![]));
        for j in first.div_ceil(ratio)..(first + N) / ratio {
            let k = if src < 3 { pooled([&of(2 * j, 1792, HD), &of(2 * j + 1, 1792, HD)], [&of(2 * j, 2304, HD), &of(2 * j + 1, 2304, HD)]) } else { of(j, 1792, HD) };
            let (k, f) = latent(&plain::norm(&k, &cn), &fw, &fnorm, &t2, j * ratio);
            let (gk, gf) = kept(&mem, src, j);
            g.0.extend(gk); g.1.extend(gf); w.0.extend(k); w.1.extend(f);
        }
        l.few(&format!("source {src}: the keys that stay"), &g.0, &w.0, 5e-4);
        l.few(&format!("source {src}: the keys to find them by"), &g.1, &w.1, 5e-4);
    }
    let written = l.get::<u8>(first, 3 * KV_BLOCK);
    l.told("paged keys and guard page", written[..KV_BLOCK] == mem[KV_BLOCK..]
        && written[KV_BLOCK..2 * KV_BLOCK].iter().all(|&x| x == 0)
        && written[2 * KV_BLOCK..] == mem[..KV_BLOCK], String::new());
    // the search: three tokens; source 1 as it is, source 3 with the blocks it offers to later layers
    const T: usize = 3;
    let (iq_, iw) = (l.nums(T * IH * ID, 1.0), l.nums(T * IH, 1.0));
    let (pq, pw, fq) = (l.up(&iq_), l.up(&iw), l.room(T * FIND_Q));
    let (q, sink) = (l.nums(T * HEADS * HD, 0.6), l.nums(HEADS, 2.0));
    let (dq, ds, o) = (l.up(&q), l.up(&sink), l.room(T * HEADS * HD * 4));
    let sink = wide(&sink);
    let w = l.get::<u16>(win, 256 * HD);
    let lists = l.room(T * PICKS * 4);
    let blocks = l.room(T * BLOCKS * 4);
    // later positions than any test before; then few keys, so that none is left out; then the beginning of a chat
    for (src, pos, later) in [(1usize, 5030usize, false), (3, 5030, false), (3, 5030, true), (0, 700, false), (3, 60, false), (9, 100, false)] {
        let what = format!("source {src}, position {pos}{}", if later { ", a later layer" } else { "" });
        let div = if src < 3 { 2 } else { 1 };
        let n = |t: usize| if src > 3 { 0 } else { (pos + t + 1) / div };
        let mut picks: Vec<Vec<usize>> = (0..T).map(|t| (0..n(t)).collect()).collect();
        let search = n(T - 1) > PICKS;
        if search {
            l.run("d_find_q", (T, 1), 256, &FindArgs { q: pq, w: pw, turns: pt, out: fq, pos: pos as i32, stride: (IH * ID) as i32, wstride: IH as i32, pad: 0 });
            let stride = n(T - 1).next_multiple_of(8);
            let score = l.room(T * stride * 4);
            let a = ScoreArgs { end, q: fq, blocks: if later { blocks } else { 0 }, score, src: src as i32, n0: pos as i32 + 1, div: div as i32, stride: stride as i32 };
            l.run("d_score", (stride.div_ceil(256), T), 64, &a);
            let got = l.get::<f32>(score, T * stride);
            l.s.zero(score, T * stride * 4);
            l.run("d_score", (stride.div_ceil(256), T), 64, &ScoreArgs { end: mapped, ..a });
            l.told(&format!("{what}: paged scores"), l.get::<f32>(score, T * stride) == got, String::new());
            let keys: Vec<Vec<f64>> = each(n(T - 1), |j| kept(&mem, src, j).1);
            let want: Vec<Vec<f64>> = (0..T).map(|t| { let q = find_query(wide(&iq_[t * IH * ID..(t + 1) * IH * ID]), &t2, pos + t); let w = wide(&iw[t * IH..(t + 1) * IH]); each(n(t), |j| find_score(&q, &w, &keys[j])) }).collect();
            let g: Vec<f32> = (0..T).flat_map(|t| got[t * stride..t * stride + n(t)].to_vec()).collect();
            l.near(&format!("{what}: scores"), &g, &want.concat(), 1e-3);
            let rest = (0..T).all(|t| got[t * stride + n(t)..(t + 1) * stride].iter().all(|v| *v == f32::NEG_INFINITY));
            l.told(&format!("{what}: nothing behind the last key"), rest, String::new());
            l.run("k_row", (T, 1), 256, &Top { v: score, hist: 0, meta: 0, cnt: 0, out: lists, stride: stride as i32, n0: pos as i32 + 1, inc: 1, level: div as i32 });
            let li = l.get::<i32>(lists, T * PICKS);
            picks = (0..T).map(|t| if n(t) <= PICKS { (0..n(t)).collect() } else { li[t * PICKS..(t + 1) * PICKS].iter().map(|i| *i as usize).collect() }).collect();
            let best_: Vec<Vec<usize>> = want.iter().map(|w| best(w, PICKS)).collect();
            let other: usize = picks.iter().zip(&best_).map(|(p, b)| p.iter().filter(|i| b.binary_search(i).is_err()).count()).sum();
            let order = picks.iter().all(|p| p.windows(2).all(|w| w[0] < w[1]));
            l.told(&format!("{what}: the best 512"), order && other <= 2, format!("{other} of {} others", T * PICKS));
            if src == 3 && !later {
                let nb = stride.div_ceil(8);
                let bs = l.room(T * nb * 4);
                l.run("d_blocks", (nb.div_ceil(256), T), 256, &ScoreArgs { blocks: bs, ..a });
                let g = l.get::<f32>(bs, T * nb);
                let good = (0..T).all(|t| (0..nb).all(|b| { let m = got[t * stride + b * 8..(t * stride + b * 8 + 8).min(t * stride + stride)].iter().cloned().fold(f32::NEG_INFINITY, f32::max); g[t * nb + b] == if b == (n(t) - 1) / 8 { f32::INFINITY } else { m } }));
                l.told(&format!("{what}: the best of every 8"), good, String::new());
                l.run("b_row", (T, 1), 256, &Top { v: bs, hist: 0, meta: 0, cnt: 0, out: blocks, stride: nb as i32, n0: pos as i32 + 8, inc: 1, level: 8 });
                let b = l.get::<i32>(blocks, T * BLOCKS);
                l.told(&format!("{what}: all blocks, as there are few"), (0..T).all(|t| (0..n(t).div_ceil(8)).all(|i| b[t * BLOCKS + i] == i as i32)), String::new());
                hip::free(bs);
            }
            hip::free(score);
        }
        let args = AttnArgs { q: dq, win, end, list: if search { lists } else { 0 }, blocks: if later { blocks } else { 0 }, sink: ds, turns: pt, o, src: if src > 3 { -1 } else { src as i32 }, pos: pos as i32, n0: pos as i32 + 1, div: div as i32, stride: (HEADS * HD) as i32, ring: 255 };
        l.run("d_attn", (16, T), 160, &args);
        let got: Vec<f64> = l.get::<f32>(o, T * HEADS * HD).iter().map(|v| *v as f64).collect();
        l.s.zero(o, T * HEADS * HD * 4);
        l.run("d_attn", (16, T), 160, &AttnArgs { end: mapped, ..args });
        l.told(&format!("{what}: paged attention"), wide(&l.get::<f32>(o, got.len())) == got, String::new());
        let want: Vec<f64> = each(T, |t| {
            let p = pos + t;
            let mut keys: Vec<Vec<f64>> = ((p + 1).saturating_sub(WIN)..=p).map(|i| w[i % 256 * HD..(i % 256 + 1) * HD].iter().map(|h| f16_to_f32(*h) as f64).collect()).collect();
            keys.extend(picks[t].iter().map(|&j| kept(&mem, src, j).0));
            attend(&wide(&q[t * HEADS * HD..(t + 1) * HEADS * HD]), &keys.iter().map(|k| &k[..]).collect::<Vec<_>>(), &sink, &t2, p)
        }).concat();
        l.few(&format!("{what}: attention"), &got, &want, 5e-4);
        // for prompts: the same with f16 results
        let half = l.room(T * HEADS * HD * 2);
        l.run("p_attn", (16, T), 160, &AttnArgs { o: half, ..args });
        let reference = l.get::<u16>(half, T * HEADS * HD);
        l.s.zero(half, T * HEADS * HD * 2);
        l.run("p_attn", (16, T), 160, &AttnArgs { o: half, end: mapped, ..args });
        l.told(&format!("{what}: paged prompt attention"), l.get::<u16>(half, reference.len()) == reference, String::new());
        let (different, zero_signs) = prompt_attention_diff(&l.get::<u16>(half, T * HEADS * HD), &got);
        l.told(&format!("{what}: attention for prompts"), different == 0, format!("{different} unequal, {zero_signs} zero signs differ"));
        if !(hip::gpu().rdna2() || hip::gpu().rdna4()) {
            l.run("p_attn_mm", (4, T), 320, &AttnArgs { o: half, ..args });
            let contiguous = l.get::<u16>(half, T * HEADS * HD);
            l.s.zero(half, T * HEADS * HD * 2);
            l.run("p_attn_mm", (4, T), 320, &AttnArgs { o: half, end: mapped, ..args });
            let paged = l.get::<u16>(half, contiguous.len());
            l.told(&format!("{what}: paged matrix prompt attention"), paged == contiguous, String::new());
            let got: Vec<f64> = paged.iter().map(|&h| f16_to_f32(h) as f64).collect();
            l.few(&format!("{what}: attention for prompts, matrix units"), &got, &want, 5e-4);
        }
        hip::free(half);
    }
    for p in [pqn, pkn, pcn, pfn, pfind, pt, pm, first, pages, win, pairs, qr, py, pq, pw, fq, dq, ds, o, lists, blocks] { hip::free(p); }
}
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }

/// Beyond 16,384 positions the finders of later layers may only choose from the best 2048 blocks of eight keys.
fn far(l: &mut Lab) {
    println!("The search in a long text");
    const T: usize = 3;
    const POS: usize = 17_500;
    let mut mem: Vec<u8> = (0..5 * KV_BLOCK).map(|_| l.next() as u8).collect();
    for b in 0..5 {
        let p = &mut mem[b * KV_BLOCK + 3 * 2048 * KEY..];
        for i in 0..4096 * 32 { p[4096 * 256 + i] = 40 + p[4096 * 256 + i] % 24; }
        for i in 0..4096 * 4 { p[4096 * 352 + i] = 124 + p[4096 * 352 + i] % 4; }
    }
    let (pm, t2) = (l.up(&mem), turns(true));
    let end = pm + mem.len() as u64;
    let win: Vec<u16> = l.nums(256 * HD, 1.0).iter().map(|x| f32_to_f16(*x)).collect();
    let (q, sink) = (l.nums(T * HEADS * HD, 0.6), l.nums(HEADS, 2.0));
    let (pw, dq, ds, pt, o) = (l.up(&win), l.up(&q), l.up(&sink), l.up(&t2), l.room(T * HEADS * HD * 4));
    let (fq, lists, blocks) = (l.room(T * FIND_Q), l.room(T * PICKS * 4), l.room(T * BLOCKS * 4));
    let keys: Vec<Vec<f64>> = each(POS + T, |j| kept(&mem, 3, j).1);
    let n = |t: usize| POS + t + 1;
    let mut open: Vec<Vec<usize>> = vec![];               // the blocks each token may choose from, as the kernels chose them
    let mut picks: Vec<Vec<usize>> = vec![];
    for later in [false, true] {
        let what = if later { "a later layer" } else { "the layer that offers" };
        let (iq_, iw) = (l.nums(T * IH * ID, 1.0), l.nums(T * IH, 1.0));
        let (pq, pwt) = (l.up(&iq_), l.up(&iw));
        l.run("d_find_q", (T, 1), 256, &FindArgs { q: pq, w: pwt, turns: pt, out: fq, pos: POS as i32, stride: (IH * ID) as i32, wstride: IH as i32, pad: 0 });
        let row = if later { BLOCKS * 8 } else { n(T - 1).next_multiple_of(8) };
        let score = l.room(T * row * 4);
        let a = ScoreArgs { end, q: fq, blocks: if later { blocks } else { 0 }, score, src: 3, n0: POS as i32 + 1, div: 1, stride: row as i32 };
        l.run("d_score", (row.div_ceil(256), T), 64, &a);
        let want: Vec<Vec<f64>> = each(T, |t| { let q = find_query(wide(&iq_[t * IH * ID..(t + 1) * IH * ID]), &t2, POS + t); let w = wide(&iw[t * IH..(t + 1) * IH]); (0..n(t)).map(|j| find_score(&q, &w, &keys[j])).collect() });
        // later layers: the scores of the open blocks lie one after the other, and nothing else counts
        let at = |t: usize, c: usize| if later { open[t][c / 8] * 8 + c % 8 } else { c };
        let got = l.get::<f32>(score, T * row);
        let (g, w): (Vec<f32>, Vec<f64>) = (0..T).flat_map(|t| (0..row).filter(move |&c| at(t, c) < n(t)).map(move |c| (t, c))).map(|(t, c)| (got[t * row + c], want[t][at(t, c)])).unzip();
        l.near(&format!("{what}: scores"), &g, &w, 1e-3);
        let none = (0..T).all(|t| (0..row).all(|c| at(t, c) < n(t) || got[t * row + c] == f32::NEG_INFINITY));
        l.told(&format!("{what}: nothing behind the last key"), none, String::new());
        let (n0, inc) = if later { (row as i32, 0) } else { (POS as i32 + 1, 1) };
        l.run("k_row", (T, 1), 256, &Top { v: score, hist: 0, meta: 0, cnt: 0, out: lists, stride: row as i32, n0, inc, level: 1 });
        let li = l.get::<i32>(lists, T * PICKS);
        picks = (0..T).map(|t| li[t * PICKS..(t + 1) * PICKS].iter().map(|&c| at(t, c as usize)).collect()).collect();
        let good: Vec<Vec<usize>> = (0..T).map(|t| best(&if later { let mut s = vec![f64::NEG_INFINITY; n(t)]; for c in 0..row { let j = at(t, c); if j < n(t) { s[j] = want[t][j]; } } s } else { want[t].clone() }, PICKS)).collect();
        let other: usize = picks.iter().zip(&good).map(|(p, b)| p.iter().filter(|i| b.binary_search(i).is_err()).count()).sum();
        l.told(&format!("{what}: the best 512"), other <= 2 && picks.iter().all(|p| p.windows(2).all(|w| w[0] < w[1])), format!("{other} of {} others", T * PICKS));
        if !later {
            let nb = row / 8;
            let bs = l.room(T * nb * 4);
            l.run("d_blocks", (nb.div_ceil(256), T), 256, &ScoreArgs { blocks: bs, ..a });
            l.run("b_row", (T, 1), 256, &Top { v: bs, hist: 0, meta: 0, cnt: 0, out: blocks, stride: nb as i32, n0: POS as i32 + 8, inc: 1, level: 8 });
            let b = l.get::<i32>(blocks, T * BLOCKS);
            open = (0..T).map(|t| b[t * BLOCKS..(t + 1) * BLOCKS].iter().map(|x| *x as usize).collect()).collect();
            let good: Vec<Vec<usize>> = want.iter().map(|w| best_blocks(w)).collect();
            let other: usize = open.iter().zip(&good).map(|(p, b)| p.iter().filter(|i| b.binary_search(i).is_err()).count()).sum();
            l.told(&format!("{what}: the best 2048 of {nb} blocks"), other <= 2 && open.iter().all(|p| p.windows(2).all(|w| w[0] < w[1])), format!("{other} of {} others", T * BLOCKS));
            hip::free(bs);
        }
        for p in [pq, pwt, score] { hip::free(p); }
    }
    l.run("d_attn", (16, T), 160, &AttnArgs { q: dq, win: pw, end, list: lists, blocks, sink: ds, turns: pt, o, src: 3, pos: POS as i32, n0: POS as i32 + 1, div: 1, stride: (HEADS * HD) as i32, ring: 255 });
    let got = wide(&l.get::<f32>(o, T * HEADS * HD));
    let want: Vec<f64> = each(T, |t| {
        let p = POS + t;
        let mut keys: Vec<Vec<f64>> = (p + 1 - WIN..=p).map(|i| win[i % 256 * HD..(i % 256 + 1) * HD].iter().map(|h| f16_to_f32(*h) as f64).collect()).collect();
        keys.extend(picks[t].iter().map(|&j| kept(&mem, 3, j).0));
        attend(&wide(&q[t * HEADS * HD..(t + 1) * HEADS * HD]), &keys.iter().map(|k| &k[..]).collect::<Vec<_>>(), &wide(&sink), &t2, p)
    }).concat();
    l.few("a later layer: attention", &got, &want, 5e-4);
    for p in [pm, pw, dq, ds, pt, o, fq, lists, blocks] { hip::free(p); }
}

fn mixture(l: &mut Lab) {
    println!("Experts");
    const T: usize = 2;
    for kind in [Kind { up: IQ1_M, down: IQ2_XXS }, Kind { up: IQ2_XXS, down: IQ2_XS }, Kind { up: IQ2_XS, down: IQ1_M }] {
        let name = format!("kind {}", kind.number());
        let slot = experts::LARGEST.next_multiple_of(4096) + 32;     // not every expert begins at a multiple of 64
        let (logits, bias) = (l.nums(T * EXPERTS, 2.0), l.nums(EXPERTS, 0.3));
        let (x, shared) = (l.nums(T * H, 1.0), l.nums(T * M, 1.0));
        let (sw, sv) = five(l, H, M);
        let chosen: Vec<Vec<(usize, f64)>> = (0..T).map(|t| choose(&wide(&logits[t * EXPERTS..(t + 1) * EXPERTS]), &wide(&bias))).collect();
        // two of each token's experts are not in VRAM
        let mut table = vec![-1i32; EXPERTS];
        let mut held = vec![];
        for c in &chosen { for (k, &(e, _)) in c.iter().enumerate() { if k != 2 && k != 5 && table[e] < 0 { table[e] = held.len() as i32; held.push(e); } } }
        let mut made = std::collections::HashMap::new();
        let mut arena = vec![0u8; (held.len() + 1) * slot];
        for c in &chosen { for &(e, _) in c { if !made.contains_key(&e) {
            let mut next = || l.next();
            let mut b: Vec<u8> = vec![];
            let mut w = vec![];
            for ty in [kind.up, kind.up, kind.down] { let mut v = Vec::with_capacity(experts::N); for _ in 0..experts::N / 256 { let q = iq::made_up(ty, &mut next); v.extend(iq::values(ty, &q)); b.extend(q); } w.push(v); }
            assert_eq!(b.len(), raw::bytes(kind.up, experts::N) * 2 + raw::bytes(kind.down, experts::N));
            if table[e] >= 0 { let at = table[e] as usize * slot; arena[at..at + b.len()].copy_from_slice(&b); }
            made.insert(e, w);
        } } }
        let one = |e: usize, x: &[f64]| { let w = &made[&e]; let mid: Vec<f64> = times(&w[0], x).iter().zip(&times(&w[1], x)).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect(); times(&w[2], &mid) };
        let mut want = vec![];
        let mut cpu = vec![0f32; T * H];
        for t in 0..T {
            let x = wide(&x[t * H..(t + 1) * H]);
            let mut sum = times(&sv, &wide(&shared[t * M..(t + 1) * M]));
            for &(e, w) in &chosen[t] { let o = one(e, &x); for i in 0..H { sum[i] += w * o[i]; if table[e] < 0 { cpu[t * H + i] += (w * o[i]) as f32; } } }
            want.extend(sum);
        }
        let mail = hip::host_alloc(T * MAIL, true);
        let flag = hip::host_alloc(4096, true);
        unsafe { std::ptr::write_bytes(mail, 0, T * MAIL); (flag as *mut u32).write_volatile(41); }
        let (pl, pb, px, pt, pa, ps, pm, pc) = (l.up(&logits), l.up(&bias), l.up(&x), l.up(&table), l.up(&arena), l.up(&sw), l.up(&shared), l.up(&cpu));
        let (route, y1, y2, u) = (l.room(T * ROUTE), l.room(T * KX * M * 4), l.room(T * KX * H * 4), l.room(T * H * 4));
        l.run("d_route", (T, 1), 32, &RouteArgs { logits: pl, bias: pb, x: px, table: pt, route, mail: mail as u64, seq: 41, batch: 7 });
        let good = (0..T).all(|t| unsafe {
            let m = std::slice::from_raw_parts(mail.add(t * MAIL) as *const u32, MAIL / 4);
            let cold = chosen[t].iter().filter(|c| table[c.0] < 0).count();
            m[0] == 41 && m[1] == cold as u32 && m[2] == 7 && chosen[t].iter().enumerate().all(|(k, c)| m[3 + k] == c.0 as u32 && (f32::from_bits(m[9 + k]) as f64 - c.1).abs() < 1e-6 && m[15 + k] as i32 == table[c.0])
                && (0..H).all(|i| m[21 + i] == x[t * H + i].to_bits())
        });
        l.told(&format!("{name}: the chosen ones and the letter to the CPU"), good, String::new());
        let none = l.up(&vec![0f32; EXPERTS]);
        l.run("d_look", (T, 1), 32, &LookArgs { logits: pl, was: 0, diff: 0, now: pl, next: none, bias: pb, mail: mail as u64, seq: 43, rate: 0.0 });
        hip::free(none);
        let good = (0..T).all(|t| unsafe {
            let m = std::slice::from_raw_parts(mail.add(t * MAIL + 20992) as *const u32, 21);
            let key: Vec<f64> = (0..EXPERTS).map(|e| (logits[t * EXPERTS + e] as f64).exp().ln_1p().sqrt() + bias[e] as f64).collect();
            let mut o: Vec<usize> = (0..EXPERTS).collect();
            o.sort_by(|&a, &b| key[b].total_cmp(&key[a]));
            let mean = key.iter().sum::<f64>() / EXPERTS as f64;
            let dev = (key.iter().map(|k| (k - mean).powi(2)).sum::<f64>() / EXPERTS as f64).sqrt();
            let line = (key[o[5]] + key[o[6]]) / 2.0;
            m[0] == 43 && (0..10).all(|k| m[1 + k] == o[k] as u32 && (f32::from_bits(m[11 + k]) as f64 - (key[o[k]] - line) / dev).abs() < 1e-3)
                && *(mail.add(t * MAIL) as *const u32) == 41
        });
        l.told(&format!("{name}: the guess at the next layer's experts"), good, String::new());
        let a = FfnArgs { arena: pa, route, x: px, y: y1, w: ps, mid: pm, u, slot: slot as i64, kind: kind.number(), t: T as i32 };
        l.run("d_ffn1", (T * KX * M / 2, 1), 160, &a);
        l.run("d_ffn2", (T * (KX + 1) * H / 16, 1), 288, &FfnArgs { x: y1, y: y2, ..a });
        l.run("d_merge", (T, 1), 256, &MergeArgs { route, part: y2, flag: flag as u64, cpu: pc, u, seq: 41, pad: 0 });
        let got = l.get::<f32>(u, T * H);
        l.near(&format!("{name}: all experts of a token together"), &got, &want, 1e-6);
        for p in [pl, pb, px, pt, pa, ps, pm, pc, route, y1, y2, u] { hip::free(p); }
        hip::host_free(mail); hip::host_free(flag);
    }
}

fn halves(v: &[f32]) -> (Vec<u16>, Vec<f64>) { let h: Vec<u16> = v.iter().map(|x| f32_to_f16(*x)).collect(); let w = h.iter().map(|x| f16_to_f32(*x) as f64).collect(); (h, w) }
fn from_half(v: &[u16]) -> Vec<f32> { v.iter().map(|x| f16_to_f32(*x)).collect() }
fn prompts(l: &mut Lab) {
    println!("Prompts");
    const T: usize = 130; // one tile of 128 tokens and a bit of the next
    {
        const T: usize = 19;
        let (f, base, scale, nw, u) = (l.nums(24 * S * H, 0.02), l.nums(24, 1.0), vec![0.9f32, 1.1, 1.3], l.nums(H, 1.0), l.nums(T * H, 1.0));
        let (h0, m0) = (l.nums(T * S * H, 1.0), l.nums(T * 24, 0.4));
        let (pf, pb, ps, pn, pu, st, mix) = (l.up(&f), l.up(&base), l.up(&scale), l.up(&nw), l.up(&u), l.up(&h0), l.up(&m0));
        let (x, part, y) = (l.room(T * H * 4), l.room(T * 20 * 32 * 4), l.room(T * H * 2));
        l.run("p_wide", (20, T.div_ceil(16)), 256, &WideArgs { st, u: pu, mix, func: pf, x, part, how: 0, t: T as i32 });
        l.run("p_fin", (T, 1), 256, &FinArgs { part, scale: ps, base: pb, mix, x, norm: pn, y });
        let (mut a, mut b, mut c) = (vec![], vec![], vec![]);
        for t in 0..T {
            let m = |i: usize| m0[t * 24 + i] as f64;
            let old = Mix { pre: std::array::from_fn(&m), post: std::array::from_fn(|k| m(4 + k)), comb: std::array::from_fn(|j| std::array::from_fn(|k| m(8 + 4 * j + k))) };
            let h = spread(&wide(&h0[t * S * H..(t + 1) * S * H]), &old, &wide(&u[t * H..(t + 1) * H]));
            a.extend(plain::norm(&gather(&h, &old.pre), &wide(&nw)));
            let m = mixes(&h, &wide(&f), &wide(&base), &wide(&scale));
            b.extend(m.pre.iter().chain(&m.post).chain(m.comb.iter().flatten()).cloned());
            c.extend(h);
        }
        let got = from_half(&l.get::<u16>(y, T * H)); l.near("p_wide, p_fin: the next half's input", &got, &a, 3e-4);
        let got = l.get::<f32>(mix, T * 24); l.near("p_wide, p_fin: how the streams mix", &got, &b, 3e-6);
        let got = l.get::<f32>(st, T * S * H); l.near("p_wide: the streams", &got, &c, 3e-6);
        // rings of different sizes
        let (small, big) = (l.up(&(0..256 * 256u32).collect::<Vec<_>>()), l.room(1024 * 1024));
        l.run("p_ring", (200, 1), 256, &RingArgs { from: small, to: big, fring: 255, tring: 1023, pos: 5000, words: 256 });
        let got = l.get::<u32>(big, 1024 * 256);
        l.told("p_ring", (5000..5200usize).all(|p| (0..256).all(|i| got[(p % 1024) * 256 + i] == ((p % 256) * 256 + i) as u32)), String::new());
        for p in [pf, pb, ps, pn, pu, st, mix, x, part, y, small, big] { hip::free(p); }
    }
    for (name, k, n, form) in [("p_mul_q8", H, 300usize, '8'), ("p_mul_b", H, 384, 'b'), ("p_mul_b", QR, 200, 'b'), ("p_mul_k", QR, 256, '5'), ("p_mul_k", M, 256, '5'), ("p_mul_k", 6144, 256, '5'), ("p_mul_k", 8192, 128, '5'), ("p_outa", 4096, 8192, '5')] {
        let (w, v) = match form { '8' => eight(l, n, k), 'b' => brain(l, n, k), _ => five(l, n, k) };
        let width = if name == "p_outa" { HEADS * HD } else { k };
        let (x, xw) = halves(&l.nums(T * width, 1.0));
        let (pw, px, y) = (l.up(&w), l.up(&x), l.room(T * n * 4));
        let want: Vec<f64> = (0..T).flat_map(|t| { let x = &xw[t * width..(t + 1) * width]; if width > k { (0..8).flat_map(|g| times(&v[g * 1024 * k..(g + 1) * 1024 * k], &x[g * k..(g + 1) * k])).collect() } else { times(&v, x) } }).collect();
        let mut worst = 0f64;
        for rows in [0, 1] {
            let (a, b) = (T.div_ceil(128), n.div_ceil(128));
            l.run(name, if rows == 1 { (b, a) } else { (a, b) }, 128, &PMulArgs { w: pw, x: px, y, t: T as i32, k: k as i32, n: n as i32, stride: n as i32, rows, pad: 0 });
            let got = if width > k { from_half(&l.get::<u16>(y, T * n)) } else { l.get::<f32>(y, T * n) };
            let e = off(&got, &want);
            worst = if e < worst { worst } else { e };
            // in groups of 256 rows: the same bits
            if let Some(tall) = match name { "p_mul_k" => Some("p_mul_k_tall"), "p_outa" => Some("p_outa_tall"), _ => None } {
                let (b, y2) = (n.div_ceil(256), l.room(T * n * 4));
                l.run(tall, if rows == 1 { (b, a) } else { (a, b) }, 256, &PMulArgs { w: pw, x: px, y: y2, t: T as i32, k: k as i32, n: n as i32, stride: n as i32, rows, pad: 0 });
                let other = if width > k { from_half(&l.get::<u16>(y2, T * n)) } else { l.get::<f32>(y2, T * n) };
                if got.iter().zip(&other).any(|(a, b)| a.to_bits() != b.to_bits()) { worst = 9.0; }
                hip::free(y2);
            }
        }
        l.told(&format!("{name}, {k} columns"), worst < 4e-4, format!("off by {worst:.1e}"));
        for p in [pw, px, y] { hip::free(p); }
    }
    for kind in [Kind { up: IQ1_M, down: IQ2_XXS }, Kind { up: IQ2_XXS, down: IQ2_XS }, Kind { up: IQ2_XS, down: IQ1_M }] {
        let name = format!("kind {}", kind.number());
        const N: usize = 3; // experts: one with a full group and two more tokens, one with 5 tokens, one with 1
        let slot = experts::LARGEST.next_multiple_of(4096) + 32;
        let mut arena = vec![0u8; N * slot];
        let mut made = vec![];
        for e in 0..N {
            let mut next = || l.next();
            let (mut b, mut w): (Vec<u8>, Vec<Vec<f32>>) = (vec![], vec![]);
            for ty in [kind.up, kind.up, kind.down] { let mut v = Vec::with_capacity(experts::N); for _ in 0..experts::N / 256 { let q = iq::made_up(ty, &mut next); v.extend(iq::values(ty, &q)); b.extend(q); } w.push(v); }
            arena[e * slot..e * slot + b.len()].copy_from_slice(&b);
            made.push(w);
        }
        // task = token * 6 + rank; rank 0 is expert 0 for all tokens, rank 3 is expert 1 or 2 for a few; the rest is the CPU's
        let (x, xw) = halves(&l.nums(T * H, 1.0));
        let of: Vec<(usize, u32, usize)> = (0..T).map(|t| (0, (t * KX) as u32, t)).chain((0..5).map(|t| (1, (t * 7 * KX + 3) as u32, t * 7))).chain([(2, (129 * KX + 3) as u32, 129)]).collect();
        #[repr(C)] #[derive(Clone, Copy)] struct Group { at: Ptr, off: u32, cnt: u32 }
        let pa = l.up(&arena);
        let groups = [Group { at: pa, off: 0, cnt: 128 }, Group { at: pa, off: 128, cnt: 2 }, Group { at: pa + slot as u64, off: 130, cnt: 5 }, Group { at: pa + 2 * slot as u64, off: 135, cnt: 1 }];
        let (pg, pt, px) = (l.up(&groups), l.up(&of.iter().map(|o| o.1).collect::<Vec<_>>()), l.up(&x));
        let (inter, part) = (l.room(of.len() * M * 2), l.room(T * KX * H * 2));
        let a = ExpertArgs { groups: pg, tasks: pt, x: px, inter, part, kind: kind.number(), pad: 0 };
        l.run("p_expert1", (M / 128, 4), 256, &a);
        l.run("p_expert2", (H / 256, 4), 256, &a);
        let one = |e: usize, x: &[f64]| { let w: &Vec<Vec<f32>> = &made[e]; let mid: Vec<f64> = times(&w[0], x).iter().zip(&times(&w[1], x)).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect(); times(&w[2], &mid) };
        let out: Vec<Vec<f64>> = of.iter().map(|o| one(o.0, &xw[o.2 * H..(o.2 + 1) * H])).collect();
        let got = l.get::<u16>(part, T * KX * H);
        let g: Vec<f32> = of.iter().flat_map(|o| from_half(&got[o.1 as usize * H..(o.1 as usize + 1) * H])).collect();
        l.near(&format!("{name}: experts"), &g, &out.concat(), 6e-4);
        // the shared expert, then the sum
        let ((w1, v1), (w2, v2)) = (five(l, 2 * M, H), five(l, H, M));
        let (p1, p2, mid, u) = (l.up(&w1), l.up(&w2), l.room(T * M * 2), l.room(T * H * 4));
        l.run("p_shared1", (M / 64, T.div_ceil(128)), 128, &PSharedArgs { w: p1, x: px, y: mid, t: T as i32, pad: 0 });
        l.run("p_mul_k", (T.div_ceil(128), H / 128), 128, &PMulArgs { w: p2, x: mid, y: u, t: T as i32, k: M as i32, n: H as i32, stride: H as i32, rows: 0, pad: 0 });
        let (wts, cpu) = (l.nums(T * KX, 0.5), l.nums(T * H, 1.0));
        let mut on = vec![0u8; T * KX];
        for o in &of { on[o.1 as usize] = 1; }
        for t in 40..T { for k in 1..KX { on[t * KX + k] = 1; } } // those tokens have nothing from the CPU; what is not there counts as zero
        let mut want: Vec<f64> = (0..T).flat_map(|t| { let x = &xw[t * H..(t + 1) * H]; let mid: Vec<f64> = times(&v1[..M * H], x).iter().zip(&times(&v1[M * H..], x)).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect(); times(&v2, &mid) }).collect();
        let got = l.get::<f32>(u, T * H);
        l.near(&format!("{name}: the shared expert"), &got, &want, 6e-4);
        for (o, v) in of.iter().zip(&out) { for i in 0..H { want[o.2 * H + i] += wts[o.1 as usize] as f64 * v[i]; } }
        for t in 0..40 { for i in 0..H { want[t * H + i] += cpu[t * H + i] as f64; } }
        let (pw, po, pc) = (l.up(&wts), l.up(&on), l.up(&cpu));
        l.run("p_merge", (T, 1), 256, &PMergeArgs { wts: pw, on: po, part, cpu: pc, u });
        let got = l.get::<f32>(u, T * H);
        l.near(&format!("{name}: all together"), &got, &want, 6e-4);
        for p in [pa, pg, pt, px, inter, part, p1, p2, mid, u, pw, po, pc] { hip::free(p); }
    }
    let (logits, bias) = (l.nums(T * EXPERTS, 2.0), l.nums(EXPERTS, 0.3));
    let (pl, pb, ids, wts) = (l.up(&logits), l.up(&bias), l.room(T * KX * 4), l.room(T * KX * 4));
    l.run("p_route", (T, 1), 32, &PRouteArgs { logits: pl, bias: pb, ids, wts });
    let (i, w) = (l.get::<u32>(ids, T * KX), l.get::<f32>(wts, T * KX));
    let good = (0..T).all(|t| choose(&wide(&logits[t * EXPERTS..(t + 1) * EXPERTS]), &wide(&bias)).iter().enumerate().all(|(k, c)| i[t * KX + k] == c.0 as u32 && (w[t * KX + k] as f64 - c.1).abs() < 1e-6));
    l.told("p_route", good, String::new());
    for p in [pl, pb, ids, wts] { hip::free(p); }
}

/// An expert of the guesser as its kernels want it, and its weights: gate, up, down.
fn small_expert(l: &mut Lab) -> (Vec<u8>, [Vec<f32>; 3]) {
    const V: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let q: Vec<u8> = (0..GSLOT / 17 * 16).map(|_| l.next() as u8).collect();
    let e: Vec<u8> = (0..GSLOT / 17).map(|_| 118 + (l.next() % 4) as u8).collect();
    let w: Vec<f32> = (0..GSLOT / 17 * 32).map(|i| { let c = q[i / 32 * 16 + i % 16] >> (i % 32 / 16 * 4) & 15; V[c as usize & 7] * if c > 7 { -1.0 } else { 1.0 } * 2f32.powi(e[i / 32] as i32 - 127) }).collect();
    (q.into_iter().chain(e).collect(), std::array::from_fn(|i| w[i * H * M..(i + 1) * H * M].to_vec()))
}
fn guesser(l: &mut Lab) {
    println!("The guesser");
    const T: usize = GT;
    // what the last layers see, and the matrix that makes one row of it: for 1 to 6 tokens
    let (h, nw) = (l.nums(6 * S * H, 1.0), l.nums(H, 1.0));
    let (st, tap, pn) = (l.up(&h), l.room(6 * 3 * H * 4), l.up(&nw));
    for at in 0..3 { l.run("g_tap", (6, 1), 256, &TapArgs { st, y: tap, at, pad: 0 }); }
    let got = l.get::<f32>(tap, 6 * 3 * H);
    let want: Vec<f64> = (0..6).flat_map(|t| { let one: Vec<f64> = (0..H).map(|i| (0..S).map(|j| h[(t * S + j) * H + i] as f64).sum::<f64>() / 4.0).collect(); one.repeat(3) }).collect();
    l.near("g_tap", &got, &want, 1e-6);
    let x = l.nums(6 * 3 * H, 1.0);
    let (w, v) = eight(l, 64, 3 * H);
    let (px, pw) = (l.up(&x), l.up(&w));
    for t in 1..=6 {
        let y = l.room(t * 64 * 4);
        l.run(&format!("g_main_t{t}"), (16, 1), 480, &MulArgs { w: pw, x: px, y, n: 64, stride: 64 });
        let want: Vec<f64> = (0..t).flat_map(|t| times(&v, &wide(&x[t * 3 * H..(t + 1) * 3 * H]))).collect();
        let got = l.get::<f32>(y, t * 64); l.near(&format!("g_main, {t} tokens"), &got, &want, 1e-6);
        hip::free(y);
    }
    let y = l.room(6 * H * 4);
    l.run("g_norm", (6, 1), 256, &GNormArgs { x: px, w: pn, y });
    let want: Vec<f64> = (0..6).flat_map(|t| plain::norm(&wide(&x[t * H..(t + 1) * H]), &wide(&nw))).collect();
    let got = l.get::<f32>(y, 6 * H); l.near("g_norm", &got, &want, 1e-6);
    for p in [st, tap, pn, px, pw, y] { hip::free(p); }
    // the other large matrices
    for (name, k, n, per, th) in [("g_qb", QR, 256usize, 16usize, 160u32), ("g_outb", 8192, 64, 4, 256), ("g_outa", 4096, 8192, 4, 128)] {
        let (w, v) = eight(l, n, k);
        let width = if name == "g_outa" { HEADS * HD } else { k };
        let x = l.nums(T * width, 1.0);
        let (pw, px, y) = (l.up(&w), l.up(&x), l.room(T * n * 4));
        l.run(name, (n / per, 1), th, &MulArgs { w: pw, x: px, y, n: n as i32, stride: n as i32 });
        let want: Vec<f64> = (0..T).flat_map(|t| { let x = wide(&x[t * width..(t + 1) * width]); (0..width / k).flat_map(|g| { let r = n / (width / k); times(&v[g * r * k..(g + 1) * r * k], &x[g * k..(g + 1) * k]) }).collect::<Vec<_>>() }).collect();
        let got = l.get::<f32>(y, T * n); l.near(name, &got, &want, 1e-6);
        for p in [pw, px, y] { hip::free(p); }
    }
    // a block looks at the window before it and at itself; at the beginning of a text there is little before it
    let win: Vec<u16> = l.nums(256 * HD, 1.0).iter().map(|x| f32_to_f16(*x)).collect();
    let (q, sink, t1) = (l.nums(T * HEADS * HD, 0.6), l.nums(HEADS, 2.0), turns(false));
    let (pw, pq, ps, pt, o) = (l.up(&win), l.up(&q), l.up(&sink), l.up(&t1), l.room(T * HEADS * HD * 4));
    for pos in [3usize, 700] {
        l.run("g_attn", (16, T), 128, &AttnArgs { q: pq, win: pw, end: 0, list: 0, blocks: 0, sink: ps, turns: pt, o, src: -1, pos: pos as i32, n0: pos as i32 - WIN as i32, div: 1, stride: (HEADS * HD) as i32, ring: 255 });
        let keys: Vec<Vec<f64>> = (pos.saturating_sub(WIN)..pos + T).map(|i| win[i % 256 * HD..(i % 256 + 1) * HD].iter().map(|h| f16_to_f32(*h) as f64).collect()).collect();
        let keys: Vec<&[f64]> = keys.iter().map(|k| &k[..]).collect();
        let want = each(T, |t| attend(&wide(&q[t * HEADS * HD..(t + 1) * HEADS * HD]), &keys, &wide(&sink), &t1, pos + t)).concat();
        let got = wide(&l.get::<f32>(o, T * HEADS * HD));
        l.few(&format!("g_attn from position {pos}"), &got, &want, 5e-4);
    }
    for p in [pw, pq, ps, pt, o] { hip::free(p); }
    // experts: every one that is chosen but the first token's second is in VRAM
    let (logits, bias, x) = (l.nums(T * GE, 2.0), l.nums(GE, 0.3), l.nums(T * H, 1.0));
    let ((gw, gv), (w1, v1), (w2, v2)) = (brain(l, GE, H), eight(l, 2 * M, H), eight(l, H, M));
    let (pg, p1, p2, px, sc, mid, u) = (l.up(&gw), l.up(&w1), l.up(&w2), l.up(&x), l.room(T * GE * 4), l.room(T * M * 4), l.room(T * H * 4));
    l.run("g_gates", (GE / 4 + M / 2, 1), 160, &GateArgs { gate: pg, w: p1, x: px, logits: sc, mid });
    let meets = |g: &[f64], u: &[f64]| -> Vec<f64> { g.iter().zip(u).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect() };
    let xs: Vec<Vec<f64>> = (0..T).map(|t| wide(&x[t * H..(t + 1) * H])).collect();
    let want: Vec<f64> = xs.iter().flat_map(|x| times(&gv, x)).collect();
    let got = l.get::<f32>(sc, T * GE); l.near("g_gates: the gate", &got, &want, 1e-6);
    let mids: Vec<Vec<f64>> = xs.iter().map(|x| meets(&times(&v1[..M * H], x), &times(&v1[M * H..], x))).collect();
    let got = l.get::<f32>(mid, T * M); l.near("g_gates: the shared expert", &got, &mids.concat(), 1e-6);
    let chosen: Vec<Vec<(usize, f64)>> = (0..T).map(|t| {
        let s: Vec<f64> = logits[t * GE..(t + 1) * GE].iter().map(|x| (*x as f64).exp().ln_1p().sqrt()).collect();
        let mut by: Vec<usize> = (0..GE).collect();
        by.sort_by(|&a, &b| (s[b] + bias[b] as f64).total_cmp(&(s[a] + bias[a] as f64)).then(a.cmp(&b)));
        let sum: f64 = by[..GX].iter().map(|&e| s[e]).sum();
        by[..GX].iter().map(|&e| (e, s[e] / (sum + 1e-20) * 1.5)).collect()
    }).collect();
    let (mut table, mut arena, mut made) = (vec![-1i32; GE], vec![], vec![]);
    for c in &chosen { for (k, &(e, _)) in c.iter().enumerate() { if table[e] < 0 && k != 1 { table[e] = made.len() as i32; let (b, w) = small_expert(l); arena.extend(b); made.push(w); } } }
    let (pl, pb, pt, pa, route) = (l.up(&logits), l.up(&bias), l.up(&table), l.up(&arena), l.room(T * GROUTE));
    let told = hip::host_alloc(4096, true);
    l.run("g_route", (T, 1), 32, &GRouteArgs { logits: pl, bias: pb, table: pt, route, told: told as u64 });
    let r = l.get::<u32>(route, T * GROUTE / 4);
    let good = (0..T).all(|t| chosen[t].iter().enumerate().all(|(k, c)| { let r = &r[t * 9..]; r[k] == c.0 as u32 && (f32::from_bits(r[3 + k]) as f64 - c.1).abs() < 1e-6 && r[6 + k] as i32 == table[c.0] && unsafe { *(told as *const u32).add(t * GX + k) } == c.0 as u32 }));
    l.told("g_route", good, String::new());
    let (y1, y2, y3) = (l.room(T * GX * 2 * M * 4), l.room(T * GX * M * 4), l.room(T * GX * H * 4));
    let a = GFfnArgs { arena: pa, route, x: px, y: y1, w: p2, mid, u };
    l.run("g_ffn1", (T * GX * M / 2, 1), 32, &a);
    l.run("g_meet", (T * GX, 1), 256, &GFfnArgs { x: y1, y: y2, ..a });
    l.run("g_ffn2", ((1 + T * GX) * H / 16, 1), 288, &GFfnArgs { x: y2, y: y3, ..a });
    l.run("g_merge", (T, 1), 256, &GFfnArgs { x: y3, ..a });
    let want: Vec<f64> = (0..T).flat_map(|t| {
        let mut sum = times(&v2, &mids[t]);
        for &(e, wt) in &chosen[t] { if table[e] >= 0 { let w = &made[table[e] as usize]; for (s, v) in sum.iter_mut().zip(times(&w[2], &meets(&times(&w[0], &xs[t]), &times(&w[1], &xs[t])))) { *s += wt * v; } } }
        sum
    }).collect();
    let got = l.get::<f32>(u, T * H); l.near("the guesser's experts, all together", &got, &want, 1e-6);
    hip::host_free(told);
    for p in [pg, p1, p2, px, sc, mid, u, pl, pb, pt, pa, route, y1, y2, y3] { hip::free(p); }
    // the guesses themselves
    const V: usize = super::model::VOCAB;
    let (logits, conf, x) = (l.nums(V, 3.0), l.nums(H + 256, 0.01), l.nums(H, 1.0));
    let ((w2, v2), (w1, v1)) = (eight(l, V, 256), brain(l, 8, 256));
    let v2: Vec<f32> = v2.iter().map(|x| x * 100.0).collect();
    let w2: Vec<u8> = { let (q, s) = w2.split_at(V * 256); q.iter().copied().chain(s.chunks(2).flat_map(|s| f32_to_f16(f16_to_f32(u16::from_le_bytes([s[0], s[1]])) * 100.0).to_le_bytes())).collect() };
    let host = hip::host_alloc(4096, true);
    let (pl, pc, px, p2, p1, token, part) = (l.up(&logits), l.up(&conf), l.up(&x), l.up(&w2), l.up(&w1), l.up(&[5u32, 0]), l.room(8192));
    let a = MarkovArgs { logits: pl, w2: p2, w1: p1, conf: pc, x: px, token, part, host: host as u64, inv_temp: 0.0, u: 0.0 };
    l.run("g_markov", (V.div_ceil(MROWS), 1), 256, &a);
    l.run("g_best", (1, 1), 256, &a);
    let e = wide(&v1[5 * 256..6 * 256]);
    let s: Vec<f64> = times(&v2, &e).iter().zip(&logits).map(|(a, b)| a + *b as f64).collect();
    let top = (0..V).fold(0, |a, b| if s[b] > s[a] { b } else { a });
    let z: f64 = s.iter().map(|x| (x - s[top]).exp()).sum();
    let sure = dot(&wide(&conf[..H]), &wide(&x)) + dot(&wide(&conf[H..]), &e);
    let h: Vec<u32> = (0..3).map(|i| unsafe { *(host as *const u32).add(i) }).collect();
    let (g1, g2) = (f32::from_bits(h[1]) as f64, f32::from_bits(h[2]) as f64);
    let next = l.get::<u32>(token, 2)[1];
    l.told("g_markov, g_best", h[0] == top as u32 && next == top as u32 && (g1 * z - 1.0).abs() < 1e-3 && (g2 - sure).abs() < 1e-5, format!("token {} of {top}, {g1:.5} of {:.5}, {g2:.5} of {sure:.5}", h[0], 1.0 / z));
    // the same with random numbers: those of the sampler, whose 64 groups see the finished scores
    let full: Vec<f32> = s.iter().map(|x| *x as f32).chain(std::iter::repeat_n(f32::NEG_INFINITY, 262144 - V)).collect();
    let (pf, red, out) = (l.up(&full), l.room(8192), hip::host_alloc(4096, true));
    let mut same = 0;
    for i in 0..40 {
        let (temp, u) = (0.6 + (i % 5) as f32 * 0.2, (i as f32 + 0.5) / 40.0);
        l.run("g_markov", (V.div_ceil(MROWS), 1), 256, &MarkovArgs { inv_temp: 1.0 / temp, u, ..a });
        l.run("g_best", (1, 1), 256, &MarkovArgs { inv_temp: 1.0 / temp, u, ..a });
        #[repr(C)] #[derive(Clone, Copy)] struct Sample { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: [f32; 8] }
        let b = Sample { logits: pf, red, list: red, token: part, out: out as u64, seq: 1, mode: 2, top_k: 0, inv_temp: 1.0 / temp, top_p: 1.0, min_p: 0.0, u: [u; 8] };
        for (k, n) in [("s_max", 64), ("s_gum", 64), ("s_pick", 1)] { l.run(k, (n, 1), 256, &b); }
        same += (unsafe { *(host as *const u32) } == unsafe { *(out as *const u32).add(1) }) as usize;
    }
    l.told("g_markov draws as the sampler does", same >= 39, format!("{same} of 40")); // rounding may turn a near tie
    hip::host_free(out);
    for p in [pf, red] { hip::free(p); }
    hip::host_free(host);
    for p in [pl, pc, px, p2, p1, token, part] { hip::free(p); }
}

pub fn run() -> Result<(), String> {
    let t0 = Instant::now();
    let mut l = Lab { s: Stream::new(), m: Module::load(hip::gpu().deepseek())?, seed: 0x9E37_79B9_7F4A_7C15, fail: false };
    streams(&mut l);
    matrices(&mut l);
    attention(&mut l);
    far(&mut l);
    mixture(&mut l);
    prompts(&mut l);
    guesser(&mut l);
    println!("{} s", t0.elapsed().as_secs());
    if l.fail { Err("a kernel does not compute what it should".into()) } else { println!("all good"); Ok(()) }
}
