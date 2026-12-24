// `pyroclast plain`: the whole model in f64, layer by layer, for a few tokens. Slow, and the measure for the engine: only the experts'
// rows are multiplied by the engine's own code (raw.rs, in f32), which has its own test.
use super::model::{BLOCKS, EXPERTS, FINDERS, OFFERS, SOURCES, TABLES, VOCAB};
use super::plain::*;
use super::raw;
use super::table::{Table, NONE};
use super::test::{each, times};
use crate::gguf::{self, f16_to_f32, Aligned, Gguf};
use crate::qwen4::kq;

/// A tensor's numbers.
fn numbers(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name)?;
    let mut b = Aligned::new();
    Ok(match t.ty {
        gguf::Q8_0 => g.read(t, 0, t.count(), &mut b)?.chunks_exact(34).flat_map(|x| { let s = f16_to_f32(u16::from_le_bytes([x[0], x[1]])); x[2..].iter().map(move |q| *q as i8 as f32 * s) }).collect(),
        gguf::Q5_K => g.read(t, 0, t.count(), &mut b)?.chunks_exact(kq::bytes(gguf::Q5_K)).flat_map(|x| kq::values(gguf::Q5_K, x)).collect(),
        _ => g.floats(name)?,
    })
}
fn wide(v: &[f32]) -> Vec<f64> { v.iter().map(|x| *x as f64).collect() }

/// Logits after every token of `ids`, which begin a text. `layers`: only so many.
pub fn run(g: &Gguf, ids: &[u32], layers: usize) -> Result<Vec<Vec<f32>>, String> {
    let n = ids.len();
    let start = std::time::Instant::now();
    let table = Table::load(g)?;
    let words: Vec<u32> = ids.iter().map(|&t| table.word(t)).collect();
    let mut buf = Aligned::new();
    let mut h = vec![];
    for &t in ids {
        let e = g.tensor("token_embd.weight")?;
        let row = g.read(e, t as usize * H, H, &mut buf)?;
        let v: Vec<f64> = row.chunks_exact(34).flat_map(|x| { let s = f16_to_f32(u16::from_le_bytes([x[0], x[1]])) as f64; x[2..].iter().map(move |q| *q as i8 as f64 * s) }).collect();
        h.push(v.repeat(S));
    }
    let mut pre = vec![[1.0, 0.0, 0.0, 0.0]; n];
    let (mut keys, mut finds): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![], vec![]); // of the last source
    let mut picks: Vec<Vec<usize>> = vec![vec![]; n];
    let mut offer: Vec<Vec<usize>> = vec![vec![]; n];
    for b in 0..layers.min(BLOCKS) {
        let get = |s: &str| numbers(g, &format!("blk.{b}.{s}.weight"));
        if let Some(l) = TABLES.iter().position(|&t| t == b) {
            let (kv, gate) = (get("engram_kv")?, wide(&get("engram_gate")?));
            let t = g.tensor("per_layer_token_embd.weight")?;
            for i in 0..n {
                let near = std::array::from_fn(|k| if i >= k { words[i - k] } else { NONE });
                let mut x = vec![];
                for r in table.rows_of(near)[l] {
                    for c in g.read(t, r as usize * 256, 256, &mut buf)?.chunks_exact(18) {
                        let s = f16_to_f32(u16::from_le_bytes([c[0], c[1]])) as f64;
                        let v = |q: u8| (kq::NL[q as usize] as f64 - 128.0) * s;
                        x.extend(c[2..].iter().map(|q| v(q & 15)));
                        x.extend(c[2..].iter().map(|q| v(q >> 4)));
                    }
                }
                engram(&mut h[i], &times(&kv, &x), &gate);
            }
        }
        let half = |what: &str| -> Result<[Vec<f64>; 4], String> { Ok([wide(&get(&format!("hc_{what}_fn"))?), wide(&get(&format!("hc_{what}_base"))?), wide(&get(&format!("hc_{what}_scale"))?), wide(&get(&format!("{what}_norm"))?)]) };
        // attention
        let t = turns(b >= SOURCES[0].0);
        let src = SOURCES.iter().rposition(|s| s.0 <= b);
        let div = src.map_or(1, |s| SOURCES[s].1);
        let f = half("attn")?;
        let m = each(n, |i| mixes(&h[i], &f[0], &f[1], &f[2]));
        let x = each(n, |i| norm(&gather(&h[i], &pre[i]), &f[3]));
        let (wk, kn, qa, qn, qb) = (get("attn_kv")?, wide(&get("attn_kv_a_norm")?), get("attn_q_a")?, wide(&get("attn_q_a_norm")?), get("attn_q_b")?);
        let win: Vec<Vec<f64>> = (0..n).map(|i| window_key(norm(&times(&wk, &x[i]), &kn), &t, i)).collect();
        let qr: Vec<Vec<f64>> = (0..n).map(|i| norm(&times(&qa, &x[i]), &qn)).collect();
        if let Some(&(_, r)) = SOURCES.iter().find(|s| s.0 == b) {
            let (kv, nw) = (get("attn_compressor_kv")?, wide(&get("attn_compressor_norm")?));
            let (find, fnorm) = (wide(&get("indexer.attn_k")?), wide(&get("indexer.k_norm")?));
            let raw: Vec<Vec<f64>> = x.iter().map(|x| times(&kv, x)).collect();
            let gate: Vec<Vec<f64>> = if r == 2 { let w = get("attn_compressor_gate")?; x.iter().map(|x| times(&w, x)).collect() } else { vec![] };
            (keys, finds) = (0..n / r).map(|j| latent(&norm(&if r == 2 { pooled([&raw[2 * j], &raw[2 * j + 1]], [&gate[2 * j], &gate[2 * j + 1]]) } else { raw[j].clone() }, &nw), &find, &fnorm, &t, j * r)).unzip();
        }
        let seen = |i: usize| if src.is_some() { (i + 1) / div } else { 0 };
        if FINDERS.contains(&b) && seen(n - 1) > PICKS {
            let (qw, w) = (get("indexer.attn_q_b")?, get("indexer.proj")?);
            for i in 0..n {
                let (q, w) = (find_query(times(&qw, &qr[i]), &t, i), times(&w, &x[i]));
                let mut s = each(seen(i), |j| find_score(&q, &w, &finds[j]));
                if b == OFFERS { offer[i] = best_blocks(&s); }
                if b > OFFERS { for (j, s) in s.iter_mut().enumerate() { if offer[i].binary_search(&(j / 8)).is_err() { *s = f64::NEG_INFINITY; } } }
                picks[i] = best(&s, PICKS);
            }
        } else if FINDERS.contains(&b) { for i in 0..n { picks[i] = (0..seen(i)).collect(); } }
        let (sink, oa, ob) = (wide(&get("attn_sinks")?), get("attn_output_a")?, get("attn_output_b")?);
        let u: Vec<Vec<f64>> = (0..n).map(|i| {
            let mut k: Vec<&[f64]> = (i.saturating_sub(WIN - 1)..=i).map(|j| &win[j][..]).collect();
            if src.is_some() { k.extend(picks[i].iter().map(|&j| &keys[j][..])); }
            let o = attend(&times(&qb, &qr[i]), &k, &sink, &t, i);
            let group = |g: usize| times(&oa[g * 1024 * 4096..(g + 1) * 1024 * 4096], &o[g * 4096..(g + 1) * 4096]);
            times(&ob, &(0..8).flat_map(group).collect::<Vec<f64>>())
        }).collect();
        h = each(n, |i| spread(&h[i], &m[i], &u[i]));
        for i in 0..n { pre[i] = m[i].pre; }
        // experts
        let f = half("ffn")?;
        let m = each(n, |i| mixes(&h[i], &f[0], &f[1], &f[2]));
        let x = each(n, |i| norm(&gather(&h[i], &pre[i]), &f[3]));
        let (gate, bias) = (get("ffn_gate_inp")?, wide(&g.floats(&format!("blk.{b}.exp_probs_b.bias"))?));
        let shared = [get("ffn_gate_shexp")?, get("ffn_up_shexp")?, get("ffn_down_shexp")?];
        let mut u = vec![];
        for x in &x {
            let act = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(g, u)| silu(g.min(10.0)) * u.clamp(-10.0, 10.0)).collect() };
            let mut y = times(&shared[2], &act(&times(&shared[0], x), &times(&shared[1], x)));
            for (e, w) in choose(&times(&gate, x), &bias) {
                let mut mat = |what: &str, x: &[f64], rows: usize| -> Result<Vec<f64>, String> {
                    let t = g.tensor(&format!("blk.{b}.ffn_{what}_exps.weight"))?;
                    let d = g.read(t, e * rows * x.len(), rows * x.len(), &mut buf)?;
                    let x: Vec<f32> = x.iter().map(|x| *x as f32).collect();
                    // the code for rows looks a little ahead: a copy with room behind it
                    let mut own = d.to_vec(); own.resize(d.len() + 4096, 0);
                    let p = own.as_ptr() as usize;
                    Ok(each(rows / 32, |r| { let mut o = [0f32; 32]; unsafe { raw::rows(t.ty, &[(p as *const u8, &[o.as_mut_ptr()])], x.len(), r * 32, r * 32 + 32, &[x.as_ptr()]) }; o.map(|x| x as f64) }).concat())
                };
                let mid = act(&mat("gate", x, 2304)?, &mat("up", x, 2304)?);
                for (y, v) in y.iter_mut().zip(mat("down", &mid, H)?) { *y += v * w; }
            }
            u.push(y);
        }
        h = each(n, |i| spread(&h[i], &m[i], &u[i]));
        for i in 0..n { pre[i] = m[i].pre; }
        eprintln!("  layer {b:2}: {:.0} s", start.elapsed().as_secs_f32());
    }
    debug_assert!(EXPERTS == 384);
    let (nw, head) = (wide(&numbers(g, "output_norm.weight")?), numbers(g, "output.weight")?);
    if head.len() != VOCAB * H { return Err("the head has another size".into()); }
    Ok((0..n).map(|i| times(&head, &norm(&gather(&h[i], &pre[i]), &nw)).iter().map(|x| *x as f32).collect()).collect())
}
