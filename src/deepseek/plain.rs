// What DeepSeek V4.1 Flash computes, in f64 and as plainly as possible: the measure for the kernels. Nothing here is fast, and nothing
// here is used to answer anybody. Numbers of one token at a time; `H` numbers are a residual stream, a token has `S` of them.
#![allow(dead_code)]
pub const H: usize = 5120;
pub const S: usize = 4;
pub const HEADS: usize = 64;
pub const HD: usize = 512;
pub const ROT: usize = 64;
pub const QR: usize = 1280;
pub const WIN: usize = 128;
pub const PICKS: usize = 512;
pub const IH: usize = 32;
pub const ID: usize = 128;
pub const BLOCKS: usize = 2048;
pub const EXPERTS: usize = 384;
pub const KX: usize = 6;
const EPS: f64 = 1e-20;

pub fn dot(a: &[f64], b: &[f64]) -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() }
pub fn sigmoid(x: f64) -> f64 { 1.0 / (1.0 + (-x).exp()) }
pub fn silu(x: f64) -> f64 { x * sigmoid(x) }
/// 1 / root mean square.
pub fn rrms(x: &[f64]) -> f64 { 1.0 / (dot(x, x) / x.len() as f64 + EPS).sqrt() }
pub fn norm(x: &[f64], w: &[f64]) -> Vec<f64> { let r = rrms(x); x.iter().zip(w).map(|(x, w)| x * r * w).collect() }
/// Rows of `w` times x.
pub fn mul(w: &[f64], x: &[f64]) -> Vec<f64> { w.chunks_exact(x.len()).map(|r| dot(r, x)).collect() }

// ---------------------------------------------------------------- the streams
/// How a half layer takes from the streams and gives to them. `comb[j][k]`: from stream j to stream k.
#[derive(Clone, Debug)]
pub struct Mix { pub pre: [f64; S], pub post: [f64; S], pub comb: [[f64; S]; S] }
pub fn mixes(h: &[f64], f: &[f64], base: &[f64], scale: &[f64]) -> Mix {
    let r = rrms(h);
    let m: Vec<f64> = mul(f, h).iter().map(|v| v * r).collect();
    let mut comb = [[0.0; S]; S];
    for j in 0..S {
        let row: Vec<f64> = (0..S).map(|k| m[8 + j * S + k] * scale[2] + base[8 + j * S + k]).collect();
        let top = row.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = row.iter().map(|v| (v - top).exp()).collect();
        for k in 0..S { comb[j][k] = e[k] / e.iter().sum::<f64>() + 1e-6; }
    }
    let columns = |c: &mut [[f64; S]; S]| for k in 0..S { let z = (0..S).map(|j| c[j][k]).sum::<f64>() + 1e-6; for j in 0..S { c[j][k] /= z; } };
    let rows = |c: &mut [[f64; S]; S]| for r in c.iter_mut() { let z = r.iter().sum::<f64>() + 1e-6; for v in r { *v /= z; } };
    columns(&mut comb);
    for _ in 0..19 { rows(&mut comb); columns(&mut comb); }
    Mix { pre: std::array::from_fn(|i| sigmoid(m[i] * scale[0] + base[i]) + 1e-6), post: std::array::from_fn(|i| 2.0 * sigmoid(m[4 + i] * scale[1] + base[4 + i])), comb }
}
/// What a half layer takes in, before its norm.
pub fn gather(h: &[f64], pre: &[f64; S]) -> Vec<f64> { (0..H).map(|i| (0..S).map(|j| pre[j] * h[j * H + i]).sum()).collect() }
/// The streams after a half layer whose result is u.
pub fn spread(h: &[f64], m: &Mix, u: &[f64]) -> Vec<f64> { (0..S * H).map(|n| { let (k, i) = (n / H, n % H); m.post[k] * u[i] + (0..S).map(|j| m.comb[j][k] * h[j * H + i]).sum::<f64>() }).collect() }
/// The table of word groups: kv has a key for each stream, then the value.
pub fn engram(h: &mut [f64], kv: &[f64], gate: &[f64]) {
    for j in 0..S {
        let (s, k, g) = (&mut h[j * H..(j + 1) * H], &kv[j * H..(j + 1) * H], &gate[j * H..(j + 1) * H]);
        let d = (0..H).map(|i| s[i] * g[i] * k[i]).sum::<f64>() * rrms(s) * rrms(k) / (H as f64).sqrt();
        let a = sigmoid(d.signum() * d.abs().max(1e-6).sqrt());
        for i in 0..H { s[i] += a * kv[S * H + i]; }
    }
}

// ---------------------------------------------------------------- numbers with few bits
fn pow2_up(x: f64) -> f64 { let mut p = 2f64.powi(x.log2().ceil() as i32); while p < x { p *= 2.0; } while p / 2.0 >= x { p /= 2.0; } p }
/// Ties to even.
fn even(x: f64) -> f64 { x.round_ties_even() }
/// 4 bits of exponent, 3 of mantissa.
pub fn e4m3(x: f64) -> f64 { if x == 0.0 { return 0.0; } let ulp = 2f64.powi((x.abs().log2().floor() as i32).max(-6) - 3); even(x / ulp) * ulp }
/// 32 numbers at a time, with a power of two.
pub fn fp8(v: &mut [f64]) {
    for g in v.chunks_mut(32) {
        let s = pow2_up(g.iter().fold(1e-4f64, |a, x| a.max(x.abs())) / 448.0);
        for x in g { *x = e4m3((*x / s).clamp(-448.0, 448.0)) * s; }
    }
}
const SIZES: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
fn four(x: f64) -> f64 {
    let a = x.abs().min(6.0);
    let v = if a < 2.0 { even(a * 2.0) / 2.0 } else if a < 4.0 { even(a) } else { even(a / 2.0) * 2.0 };
    debug_assert!(SIZES.contains(&v));
    v.copysign(x)
}
/// `n` numbers at a time; the scale is a power of two, or a number with 8 bits.
pub fn fp4(v: &mut [f64], n: usize, power: bool) {
    for g in v.chunks_mut(n) {
        let top = g.iter().fold(0f64, |a, x| a.max(x.abs()));
        let s = if power { pow2_up(top.max(6.0 * 2f64.powi(-126)) / 6.0) } else { e4m3(top.max(6.0 * 2f64.powi(-9)) / 6.0) };
        for x in g { *x = four(*x / s) * s; }
    }
}

// ---------------------------------------------------------------- positions
/// Turns per position of the 32 pairs. Two layers and the guesser turn the plain way, the others the stretched way.
pub fn turns(stretched: bool) -> [f64; ROT / 2] {
    let base: f64 = if stretched { 160000.0 } else { 10000.0 };
    let pi2 = 2.0 * std::f64::consts::PI;
    let at = |r: f64| ROT as f64 * (65536.0 / (r * pi2)).ln() / (2.0 * base.ln());
    let (low, high) = (at(32.0).floor().max(0.0), at(1.0).ceil().min(ROT as f64 - 1.0));
    std::array::from_fn(|i| {
        let f = base.powf(-(2.0 * i as f64) / ROT as f64);
        let ramp = ((i as f64 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
        (if stretched { f / 16.0 * ramp + f * (1.0 - ramp) } else { f }) / pi2
    })
}
/// Turns the last 64 numbers of v; `by`: the position, or minus it.
pub fn turn(v: &mut [f64], turns: &[f64], by: f64) {
    let at = v.len() - ROT;
    for (p, t) in v[at..].chunks_exact_mut(2).zip(turns) {
        let (s, c) = (by * t * 2.0 * std::f64::consts::PI).sin_cos();
        (p[0], p[1]) = (p[0] * c - p[1] * s, p[0] * s + p[1] * c);
    }
}

// ---------------------------------------------------------------- attention
/// The window's key of a position, from the normalized one.
pub fn window_key(mut k: Vec<f64>, t: &[f64], pos: usize) -> Vec<f64> { turn(&mut k, t, pos as f64); fp8(&mut k); k }
/// One key of a pair.
pub fn pooled(kv: [&[f64]; 2], gate: [&[f64]; 2]) -> Vec<f64> { (0..HD).map(|i| { let a = sigmoid(gate[0][i] - gate[1][i]); kv[0][i] * a + kv[1][i] * (1.0 - a) }).collect() }
/// A key that stays (already normalized) and the key to find it by; `find`: 128 rows.
pub fn latent(k: &[f64], find: &[f64], fnorm: &[f64], t: &[f64], at: usize) -> (Vec<f64>, Vec<f64>) {
    let mut f = norm(&mul(find, k), fnorm);
    turn(&mut f, t, at as f64);
    fp4(&mut f, 32, true);
    let mut k = k.to_vec();
    turn(&mut k, t, at as f64);
    fp4(&mut k, 16, false);
    (k, f)
}
/// The query of the search: 32 heads of 128.
pub fn find_query(mut q: Vec<f64>, t: &[f64], pos: usize) -> Vec<f64> { for h in q.chunks_exact_mut(ID) { turn(h, t, pos as f64); fp4(h, 32, true); } q }
/// `w`: the heads' weights as the matrix gives them.
pub fn find_score(q: &[f64], w: &[f64], key: &[f64]) -> f64 { q.chunks_exact(ID).zip(w).map(|(q, w)| dot(q, key).max(0.0) * w / 64.0).sum() }
/// The best n by score, in order of position.
pub fn best(score: &[f64], n: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..score.len()).filter(|&i| score[i] > f64::NEG_INFINITY).collect();
    i.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    i.truncate(n);
    i.sort();
    i
}
/// The blocks of 8 that later layers may choose from.
pub fn best_blocks(score: &[f64]) -> Vec<usize> {
    let mut b: Vec<f64> = score.chunks(8).map(|c| c.iter().cloned().fold(f64::NEG_INFINITY, f64::max)).collect();
    if let Some(l) = b.last_mut() { *l = f64::INFINITY; }
    best(&b, BLOCKS)
}
/// Heads times keys: q is not turned yet, the keys are as they are kept. The result before the squeeze.
pub fn attend(q: &[f64], keys: &[&[f64]], sink: &[f64], t: &[f64], pos: usize) -> Vec<f64> {
    let mut o = vec![0f64; HEADS * HD];
    for h in 0..HEADS {
        let mut q = q[h * HD..(h + 1) * HD].to_vec();
        turn(&mut q, t, pos as f64);
        let s: Vec<f64> = keys.iter().map(|k| dot(&q, k) / (HD as f64).sqrt()).collect();
        let top = s.iter().cloned().fold(sink[h], f64::max);
        let z = s.iter().map(|s| (s - top).exp()).sum::<f64>() + (sink[h] - top).exp();
        let o = &mut o[h * HD..(h + 1) * HD];
        for (k, s) in keys.iter().zip(&s) { let w = (s - top).exp() / z; for i in 0..HD { o[i] += w * k[i]; } }
        turn(o, t, -(pos as f64));
        fp8(o);
    }
    o
}

// ---------------------------------------------------------------- experts
/// The chosen experts and their weights, best first.
pub fn choose(logits: &[f64], bias: &[f64]) -> Vec<(usize, f64)> {
    let s: Vec<f64> = logits.iter().map(|x| if *x > 30.0 { *x } else { x.exp().ln_1p() }.sqrt()).collect();
    let mut i: Vec<usize> = (0..s.len()).collect();
    i.sort_by(|&a, &b| (s[b] + bias[b]).total_cmp(&(s[a] + bias[a])).then(a.cmp(&b)));
    i.truncate(KX);
    let z: f64 = i.iter().map(|&i| s[i]).sum::<f64>() + 1e-20;
    i.iter().map(|&e| (e, s[e] / z * 1.5)).collect()
}
/// gate, up, down: rows one after the other.
pub fn expert(gate: &[f64], up: &[f64], down: &[f64], x: &[f64]) -> Vec<f64> {
    let mid: Vec<f64> = mul(gate, x).iter().zip(&mul(up, x)).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect();
    mul(down, &mid)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn few_bits() {
        assert_eq!([0.24, 0.25, 0.26, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, 9.0, -2.5].map(four), [0.0, 0.0, 0.5, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, -2.0]);
        assert_eq!([1.0, 1.06, 1.0625, 1.07, 448.0, 0.001, 0.0].map(e4m3), [1.0, 1.0, 1.0, 1.125, 448.0, 0.001953125, 0.0]);
        assert_eq!([1.0, 1.01, 0.5, 0.75].map(pow2_up), [1.0, 2.0, 0.5, 1.0]);
        let mut v = vec![448.0 * 0.25; 32]; v[1] = 1.0;
        fp8(&mut v);
        assert_eq!((v[0], v[1]), (112.0, 1.0));
    }
    #[test] fn turning_back() {
        let t = turns(true);
        let v: Vec<f64> = (0..HD).map(|i| (i as f64 * 0.7).sin()).collect();
        let mut w = v.clone();
        turn(&mut w, &t, 12345.0);
        assert_eq!(w[..HD - ROT], v[..HD - ROT]);
        turn(&mut w, &t, -12345.0);
        assert!(v.iter().zip(&w).all(|(a, b)| (a - b).abs() < 1e-9));
    }
    #[test] fn mixing_keeps_sums() {
        let h: Vec<f64> = (0..S * H).map(|i| (i as f64).sin()).collect();
        let f: Vec<f64> = (0..24 * S * H).map(|i| (i as f64 * 1.3).cos() * 0.01).collect();
        let m = mixes(&h, &f, &vec![0.1; 24], &[1.0, 1.0, 1.0]);
        for k in 0..S { assert!(((0..S).map(|j| m.comb[j][k]).sum::<f64>() - 1.0).abs() < 1e-4 && (m.comb[k].iter().sum::<f64>() - 1.0).abs() < 1e-3); }
    }
}
