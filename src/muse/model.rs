// The weights of Muse Glimmer 1.5 30B: all in VRAM but the token table, which stays in RAM. Files in Q4_K_M and INT4 (all Q4_K) have
// kernels of their own; files of other or changing formats go through those of kernels/mix.h, see mixed.rs.
//
// Matrices lie in tiles of 128 rows, a tile in steps of 32 columns (see kernels/muse.cpp). Nothing is rounded: the numbers of the
// file are only put in another order.
use super::mixed;
use crate::gguf::{Aligned, Gguf, Value, BF16, Q4_0, Q4_K, Q6_K, Q8_0};
use crate::hip::{self, Ptr, Stream};
use crate::mem;
use crate::qwen4::kq;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub const H: usize = 6656;
pub const LAYERS: usize = 52;
pub const HEADS: usize = 32;
pub const KEYH: usize = 2;
pub const HD: usize = 128;
pub const ATT: usize = HEADS * HD;
pub const KEYS: usize = KEYH * HD;
pub const QKGV: usize = 2 * ATT + 2 * KEYS;
pub const MIDDLE: usize = 19968;
pub const VOCAB: usize = 202048;
pub const WINDOW: usize = 2048;
/// Every fourth block sees everything and does not turn its queries and keys; the others see the last WINDOW tokens.
pub fn full(layer: usize) -> bool { layer % 4 == 3 }

/// `n`: rows in memory, a multiple of 128; `rows`: the real ones. `mix`: laid out as in mixed.rs.
#[derive(Clone, Copy)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub rows: usize, pub ty: u32, pub mix: bool }
impl Mat {
    fn size(ty: u32, mix: bool, n: usize) -> usize { if mix { return mixed::size(ty, n); } match ty { Q8_0 => n / 32 * 34, Q4_0 => n / 32 * 18, _ => kq::size(ty, n) } }
}
#[derive(Clone, Copy)]
pub struct Block { pub norm: Ptr, pub q_norm: Ptr, pub k_norm: Ptr, pub post: Ptr, pub ffn_norm: Ptr, pub ffn_post: Ptr, pub mats: Mats }
/// The matrices of a block. `Same`: queries, gates, keys and values as one matrix, gate and up of the feed-forward as another. `Mixed`:
/// every one in its own format: queries, gates, keys with values; then gate, up. `v`: the values, if their format is not that of the keys.
#[derive(Clone, Copy)]
pub enum Mats { Same { qkgv: Mat, out: Mat, pair: Mat, down: Mat }, Mixed { qkgv: [Mat; 3], v: Option<Mat>, out: Mat, pair: [Mat; 2], down: Mat } }
impl Mats {
    /// Do the kernels for the queries want the sums of their input?
    pub fn sums(&self) -> bool { matches!(self, Mats::Same { qkgv, .. } if qkgv.ty == Q4_K) }
    pub fn mixed(&self) -> bool { matches!(self, Mats::Mixed { .. }) }
}
/// A BF16 matrix row by row, as it lies in the draft model's file; the kernel reads it as it is.
#[derive(Clone, Copy)]
pub struct Bf16Mat { pub w: Ptr, pub k: usize, pub rows: usize }
/// A small draft model matrix: Q4_0 or Q4_K as a Mat, or BF16 as it lies in the file.
#[derive(Clone, Copy)]
pub enum Weight { Mat(Mat), Bf16(Bf16Mat) }
pub struct Model { pub blocks: Vec<Block>, pub norm: Ptr, pub head: Mat, /// where the GPU sees the token table
    pub table: Ptr, pub table_bytes: usize, pub table_ty: u32, /// the table has the parts of mixed.rs, row by row
    pub table_mix: bool, pub scale: f32, pub ctx: usize, pub vram: usize, /// eyes::MOST bytes in one piece, with the first weights: a picture is read there
    pub desk: Ptr }
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

/// Tiles t0 .. t1 of a matrix made of `parts`, tensors one under the other, or, for `pair`, 32 rows of each in turn.
pub struct Job { parts: Vec<(String, usize)>, pair: bool, to: Mat, t0: usize, t1: usize }
/// `desk`: one piece of VRAM that is filled with weights first, its size and how much of it is taken.
pub struct Loader<'a> { g: &'a Gguf, pub jobs: Vec<Job>, pub vram: usize, s: Stream, desk: (Ptr, usize, usize) }
const STAGE: usize = 20 << 20;

/// Row `r` of a matrix: (which part, its row there).
fn source(parts: &[(String, usize)], pair: bool, r: usize) -> Option<(usize, usize)> {
    if pair { return Some((r / 32 % 2, r / 64 * 32 + r % 32)).filter(|x| x.1 < parts[x.0].1); }
    let mut r = r;
    for (i, p) in parts.iter().enumerate() { if r < p.1 { return Some((i, r)); } r -= p.1; }
    None
}
/// Where the block of 32 weights `c` of row `r` lies, both counted from the beginning of the same tile.
fn block_at(k: usize, r: usize, c: usize) -> usize { (r / 128) * (k / 32) * 128 + c * 128 + r % 128 }

impl<'a> Loader<'a> {
    pub fn new(g: &'a Gguf) -> Loader<'a> { Loader { g, jobs: vec![], vram: 0, s: Stream::new(), desk: (0, 0, 0) } }
    fn get(&mut self, n: usize) -> Result<Ptr, String> {
        let (at, size, taken) = self.desk;
        if n <= size - taken { self.desk.2 = (taken + n).next_multiple_of(4096).min(size); return Ok(at + taken as Ptr); }
        self.vram += n;
        hip::try_malloc(n).map_err(|e| format!("not enough VRAM for the model: {e}"))
    }
    pub fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        if v.len() != n { return Err(format!("{name}: expected {n} values, found {}", v.len())); }
        let p = self.get(n * 4)?;
        self.s.copy_h2d(p, v.as_ptr() as _, n * 4);
        self.s.sync();
        Ok(p)
    }
    /// A matrix in the layout of mixed.rs, in any format that has.
    pub fn mix(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> { self.any(parts, false, k, &mixed::ALL, true) }
    pub fn mat(&mut self, parts: &[(String, usize)], pair: bool, k: usize, kinds: &[u32]) -> Result<Mat, String> { self.any(parts, pair, k, kinds, false) }
    fn any(&mut self, parts: &[(String, usize)], pair: bool, k: usize, kinds: &[u32], mix: bool) -> Result<Mat, String> {
        let ty = self.g.tensor(&parts[0].0)?.ty;
        for (name, rows) in parts {
            let t = self.g.tensor(name)?;
            if !kinds.contains(&t.ty) || t.ty != ty { return Err(format!("{name}: numbers of type {} are not supported here", t.ty)); }
            // the file may name further dimensions of 1
            if t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected {k} x {rows}, found {:?}", t.dims)); }
        }
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let n = rows.next_multiple_of(128);
        let w = self.get(Mat::size(ty, mix, n * k))?;
        let to = Mat { w, s: match ty { _ if mix => 0, Q8_0 => w + (n * k) as Ptr, Q4_0 => w + (n * k / 2) as Ptr, _ => 0 }, k, n, rows, ty, mix };
        let step = ((8 << 20) / (128 * k)).max(1);
        for t0 in (0..n / 128).step_by(step) { self.jobs.push(Job { parts: parts.to_vec(), pair, to, t0, t1: (t0 + step).min(n / 128) }); }
        Ok(to)
    }
    /// A BF16 matrix: row by row, exactly as the file has it.
    pub fn bf16(&mut self, name: &str, k: usize, rows: usize) -> Result<Bf16Mat, String> {
        let t = self.g.tensor(name)?;
        if t.ty != crate::gguf::BF16 || t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected {k} x {rows} as BF16")); }
        let n = k * rows * 2;
        let p = self.get(n)?;
        let mut buf = Aligned::new();
        let d = self.g.read(t, 0, k * rows, &mut buf)?;
        self.s.copy_h2d(p, d.as_ptr() as _, n);
        self.s.sync();
        Ok(Bf16Mat { w: p, k, rows })
    }
    /// A draft model matrix that is either quantized (Q4_0 or Q4_K) or BF16.
    pub fn weight(&mut self, name: &str, k: usize, rows: usize) -> Result<Weight, String> {
        if self.g.tensor(name)?.ty == crate::gguf::BF16 { return self.bf16(name, k, rows).map(Weight::Bf16); }
        self.mat(&[(name.to_string(), rows)], false, k, &[Q4_0, Q4_K]).map(Weight::Mat)
    }
}

/// Reads one job's rows and puts them in order at `stage`.
fn arrange(g: &Gguf, j: &Job, bufs: &mut [Aligned], stage: *mut u8) -> Result<(), String> {
    let (k, ty, first) = (j.to.k, j.to.ty, j.t0 * 128);
    let rows = (j.t1 - j.t0) * 128;
    unsafe { std::ptr::write_bytes(stage, 0, Mat::size(ty, j.to.mix, rows * k)) };
    for (i, buf) in bufs.iter_mut().enumerate().take(j.parts.len()) {
        // rows of this part, in rising order without gaps
        let mine: Vec<(usize, usize)> = (0..rows).filter_map(|r| source(&j.parts, j.pair, first + r).filter(|x| x.0 == i).map(|x| (r, x.1))).collect();
        let Some(&(_, from)) = mine.first() else { continue };
        let t = g.tensor(&j.parts[i].0)?;
        let d = g.read(t, from * k, mine.len() * k, buf)?;
        let row = t.bytes_of(k);
        for (at, &(r, src)) in mine.iter().enumerate() {
            debug_assert_eq!(src, from + at);
            let d = &d[at * row..(at + 1) * row];
            if j.to.mix {
                let p = mixed::places(ty, rows * k);
                let to = std::array::from_fn(|i| unsafe { stage.add(p[i]) });
                for (q, x) in d.chunks_exact(t.bytes_of(256)).enumerate() { unsafe { mixed::store(ty, &mixed::read(ty, x), to, block_at(k / 8, r, q), |c| block_at(k, r, q * 8 + c)) }; }
            } else if ty == Q8_0 {
                for (c, x) in d.chunks_exact(34).enumerate() {
                    let b = block_at(k, r, c);
                    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), stage.add(rows * k + b * 2), 2); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(b * 32), 32); }
                }
            } else if ty == Q4_0 {
                for (c, x) in d.chunks_exact(18).enumerate() {
                    let b = block_at(k, r, c);
                    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), stage.add(rows * k / 2 + b * 2), 2); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(b * 16), 16); }
                }
            } else {
                let to = kq::parts(stage, rows * k);
                for (q, x) in d.chunks_exact(t.bytes_of(256)).enumerate() { unsafe { kq::store(ty, &kq::read(ty, x), to, block_at(k / 8, r, q), |c| block_at(k, r, q * 8 + c)) }; }
            }
        }
    }
    Ok(())
}
fn run(g: &Gguf, j: &Job, bufs: &mut [Aligned], stage: *mut u8, s: &Stream) -> Result<(), String> {
    arrange(g, j, bufs, stage)?;
    let (k, all, first, n) = (j.to.k, j.to.n * j.to.k, j.t0 * 128 * j.to.k, (j.t1 - j.t0) * 128 * j.to.k);
    debug_assert_eq!(k % 256, 0);
    if j.to.mix {
        let (from, to, per) = (mixed::places(j.to.ty, n), mixed::places(j.to.ty, all), mixed::sizes(j.to.ty));
        for i in 0..4 { if per[i] > 0 { s.copy_h2d(j.to.w + (to[i] + first / if i < 3 { 32 } else { 256 } * per[i]) as Ptr, unsafe { stage.add(from[i]) }, from[i + 1] - from[i]); } }
    } else if j.to.ty == Q8_0 || j.to.ty == Q4_0 {
        let per = if j.to.ty == Q8_0 { 1 } else { 2 }; // weights in a byte
        s.copy_h2d(j.to.w + (first / per) as Ptr, stage, n / per);
        s.copy_h2d(j.to.s + (first / 16) as Ptr, unsafe { stage.add(n / per) }, n / 16);
    } else {
        let from = kq::parts(stage, n);
        let mut parts = vec![(0, 2), (kq::sc_at(all), 16), (kq::sup_at(all), 64)];
        if j.to.ty == Q6_K { parts.push((kq::ext_at(all), 4)); }
        for (i, (at, per)) in parts.into_iter().enumerate() { s.copy_h2d(j.to.w + (at + first / per) as Ptr, from[i], n / per); }
    }
    s.sync();
    Ok(())
}

/// Loads all `jobs`, several at a time.
pub fn run_jobs(g: &Gguf, mut jobs: Vec<Job>, threads: usize) -> Result<(), String> {
    jobs.sort_by_key(|j| (g.tensor(&j.parts[0].0).map_or(0, |t| t.off), j.t0));
    let (next, err) = (AtomicUsize::new(0), Mutex::new(None));
    std::thread::scope(|sc| for _ in 0..threads {
        sc.spawn(|| {
            hip::bind_thread();
            let (s, stage) = (Stream::new(), hip::host_alloc(STAGE, false));
            let mut bufs: Vec<Aligned> = (0..4).map(|_| Aligned::new()).collect();
            while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) { if let Err(e) = run(g, j, &mut bufs, stage, &s) { *err.lock().unwrap() = Some(e); break; } }
            hip::host_free(stage);
        });
    });
    err.into_inner().unwrap().map_or(Ok(()), Err)
}

impl Model {
    pub fn load(g: &Gguf, threads: usize) -> Result<Model, String> {
        for (k, want) in [("block_count", LAYERS), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("attention.head_count", HEADS), ("attention.head_count_kv", KEYH), ("attention.key_length", HD), ("attention.sliding_window", WINDOW)] {
            let found = g.int(&format!("muse-glimmer.{k}"));
            if found != Some(want as i64) { return Err(format!("this Muse Glimmer has {k} = {found:?}; only the 30B with {want} is supported")); }
        }
        if let Some(Value::Ints(p)) = g.meta.get("muse-glimmer.attention.sliding_window_pattern") { if p.iter().enumerate().any(|(i, &x)| (x == 0) != full(i)) { return Err("the order of this model's blocks is not supported".into()); } }
        let number = |k: &str| match g.meta.get(&format!("muse-glimmer.{k}")) { Some(Value::Float(x)) => *x, _ => 0.0 };
        if number("rope.freq_base") != 500000.0 || number("final_logit_softcapping") != 20.0 { return Err("this model turns its positions or bends its scores in an unknown way".into()); }
        let mut l = Loader::new(g);
        l.desk = (l.get(super::eyes::MOST)?, super::eyes::MOST, 0);
        // the files with kernels of their own; everything else is `mixed`
        let is = |i: usize, x: &str, kinds: &[u32]| g.tensor(&format!("blk.{i}.{x}.weight")).map(|t| t.ty).is_ok_and(|ty| kinds.contains(&ty));
        let same = |i: usize| [Q8_0, Q4_K].iter().any(|&ty| ["attn_q", "attn_gate", "attn_k", "attn_v"].iter().all(|x| is(i, x, &[ty]))) && is(i, "attn_output", &[Q8_0, Q4_K]) && is(i, "ffn_gate", &[Q4_K]) && is(i, "ffn_up", &[Q4_K]) && is(i, "ffn_down", &[Q4_K, Q6_K]);
        let plain = (0..LAYERS).all(same) && matches!(g.tensor("output.weight")?.ty, Q8_0 | Q4_K);
        let mut blocks = vec![];
        for i in 0..LAYERS {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            let mats = if plain {
                Mats::Same {
                    qkgv: l.mat(&[(n("attn_q"), ATT), (n("attn_gate"), ATT), (n("attn_k"), KEYS), (n("attn_v"), KEYS)], false, H, &[Q8_0, Q4_K])?, out: l.mat(&[(n("attn_output"), H)], false, ATT, &[Q8_0, Q4_K])?,
                    pair: l.mat(&[(n("ffn_gate"), MIDDLE), (n("ffn_up"), MIDDLE)], true, H, &[Q4_K])?, down: l.mat(&[(n("ffn_down"), H)], false, MIDDLE, &[Q4_K, Q6_K])?,
                }
            } else {
                let (keys, values) = ((n("attn_k"), KEYS), (n("attn_v"), KEYS));
                let apart = g.tensor(&keys.0)?.ty != g.tensor(&values.0)?.ty;
                let (kv, v) = if apart { (vec![keys], Some(l.mix(&[values], H)?)) } else { (vec![keys, values], None) };
                Mats::Mixed {
                    qkgv: [l.mix(&[(n("attn_q"), ATT)], H)?, l.mix(&[(n("attn_gate"), ATT)], H)?, l.mix(&kv, H)?], v, out: l.mix(&[(n("attn_output"), H)], ATT)?,
                    pair: [l.mix(&[(n("ffn_gate"), MIDDLE)], H)?, l.mix(&[(n("ffn_up"), MIDDLE)], H)?], down: l.mix(&[(n("ffn_down"), H)], MIDDLE)?,
                }
            };
            blocks.push(Block {
                norm: l.floats(&n("attn_norm"), H)?, q_norm: l.floats(&n("attn_q_norm"), HD)?, k_norm: l.floats(&n("attn_k_norm"), HD)?,
                post: l.floats(&n("post_attention_norm"), H)?, ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_post: l.floats(&n("post_ffw_norm"), H)?, mats,
            });
        }
        let norm = l.floats("output_norm.weight", H)?;
        let head = [("output.weight".to_string(), VOCAB)];
        let head = if plain { l.mat(&head, false, H, &[Q8_0, Q4_K])? } else { l.mix(&head, H)? };
        let t = g.tensor("token_embd.weight")?;
        let table_mix = !matches!(t.ty, Q8_0 | Q4_K | BF16);
        if table_mix && !mixed::ALL.contains(&t.ty) || t.count() != VOCAB * H { return Err(format!("token_embd.weight: numbers of type {} are not supported here", t.ty)); }
        let table_bytes = if table_mix { mixed::size(t.ty, VOCAB * H) } else { t.bytes_of(VOCAB * H) }.next_multiple_of(4096);
        let (host, table) = mem::gpu_host(table_bytes)?;

        let mut jobs = std::mem::take(&mut l.jobs);
        jobs.sort_by_key(|j| (g.tensor(&j.parts[0].0).map_or(0, |t| t.off), j.t0));
        const ROWS: usize = 1024;
        let next = AtomicUsize::new(0);
        let err: Mutex<Option<String>> = Mutex::new(None);
        let to = host as usize;
        std::thread::scope(|sc| for _ in 0..threads {
            sc.spawn(|| {
                hip::bind_thread();
                let s = Stream::new();
                let stage = hip::host_alloc(STAGE, false);
                let mut bufs: Vec<Aligned> = (0..4).map(|_| Aligned::new()).collect();
                loop {
                    let i = next.fetch_add(1, Relaxed);
                    let r = if let Some(j) = jobs.get(i) { run(g, j, &mut bufs, stage, &s) } else {
                        let from = (i - jobs.len()) * ROWS;
                        if from >= VOCAB || err.lock().unwrap().is_some() { break; }
                        g.read(t, from * H, ROWS.min(VOCAB - from) * H, &mut bufs[0]).map(|d| unsafe { if table_mix { mixed::words(t.ty, d, from, VOCAB, H, to as *mut u8) } else { std::ptr::copy_nonoverlapping(d.as_ptr(), (to as *mut u8).add(t.bytes_of(from * H)), d.len()) } })
                    };
                    if let Err(e) = r { *err.lock().unwrap() = Some(e); break; }
                }
                hip::host_free(stage);
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        Ok(Model { blocks, norm, head, table, table_bytes, table_ty: t.ty, table_mix, scale: number("logit_scale") as f32, ctx: g.int("muse-glimmer.context_length").unwrap_or(1 << 20) as usize, vram: l.vram, desk: l.desk.0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn every_row_has_one_place() {
        let pair = vec![("gate".to_string(), MIDDLE), ("up".to_string(), MIDDLE)];
        let mut seen = vec![[false; 2]; MIDDLE];
        for r in 0..2 * MIDDLE { let (i, q) = source(&pair, true, r).unwrap(); assert!(!seen[q][i]); seen[q][i] = true; }
        assert_eq!(source(&pair, true, 64 * 5 + 33), Some((1, 5 * 32 + 1)));
        let stack = vec![("q".to_string(), ATT), ("g".to_string(), ATT), ("k".to_string(), KEYS), ("v".to_string(), KEYS)];
        assert_eq!(source(&stack, false, 2 * ATT + KEYS + 3), Some((3, 3)));
        assert_eq!(source(&stack, false, QKGV), None);
        let mut b: Vec<usize> = (0..256).flat_map(|r| (0..H / 32).map(move |c| block_at(H, r, c))).collect();
        b.sort();
        assert!(b.iter().enumerate().all(|(i, &x)| i == x));
    }
}
