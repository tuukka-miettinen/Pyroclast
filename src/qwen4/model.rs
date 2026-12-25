// Loading Qwen4 35B-A3B: dense weights to VRAM, all 10240 experts and the n-gram table to page-locked RAM.
// Files with NVFP4 experts (made for the Ember engine) have them as in nv.rs, the n-gram table in FP8, and some dense weights apart or as bf16.
// Files with mixed experts (4 to 8 bits, another in every block) have a part of them apart, see kq.rs, and their words in 8 bits.
// Files with experts in i-quants (GSQ-RCO) have them as in iq.rs, their large projections in K formats or IQ4_XS (kq.rs), their words as bf16.
use super::experts::{self, pair_row, place, M, S1, W1, W2};
use super::kq::Sort;
use super::{iq, kq, maths, nv};
use crate::gguf::{self, f16_to_f32, Aligned, Gguf, Tensor};
use crate::hip::{self, Ptr, Stream};
use crate::mem::{self, gpu_host};
use crate::rows::{Place, Rows};
use crate::store::{Sizes, Store};
pub use crate::mem::Vram;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub use super::sizes::{AH, ATTN, BLOCKS, EXPERTS, H, HG, HV, JOIN, KX, LOW, NEXT, PLE_SIZE, PLE_W};
use super::sizes::{NAME, PLE_FROM, PLE_ROWS};
pub const WIDE: usize = 4 * H; // the four residual streams
pub const VOCAB: usize = 248320;
pub const MOE: usize = BLOCKS;
pub const GCONV: usize = (2 * 16 + HV) * 128; // a linear attention's queries, keys and values
pub const GDIM: usize = GCONV + HV * 128 + 2 * HV; // its projection: those, then gate, beta and alpha
pub const ADIM: usize = AH * 512 + 2 * 512 + 512 + 128; // an attention's: queries with their gates, keys, values, the indexer's
/// The 16 rows of the n-gram table for a token, `t[0]`, and the two before it, as `ple_row` in kernels/qwen4.cpp finds them.
pub fn rows_of(t: [u32; 3]) -> [u32; 16] {
    const EOT: u32 = 248044;
    let t2 = if t[1] != EOT { t[2] } else { EOT };
    let two = (t[0] as u64).wrapping_mul(23703573157769) ^ (t[1] as u64).wrapping_mul(20109073645365);
    let three = two ^ (t2 as u64).wrapping_mul(8052911324071);
    std::array::from_fn(|g| (if g < 8 { two } else { three } % PLE_SIZE[g] as u64) as u32 + PLE_FROM[g])
}
/// What stands before the first token.
pub const NOTHING: u32 = 248044;

/// A matrix in VRAM. Q8: int8 [n][k], then one f16 scale per 32 columns. Else f16 [n][k], to be multiplied by `scale`.
/// k6: the output head of a 4-bit file, see kq.rs. kq: the type of a matrix that lies the same way, 0 if it is none.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub scale: f32, pub k6: bool, pub kq: u32 }
impl Mat {
    pub fn q8(&self) -> bool { self.s != 0 }
    /// f16, to be multiplied by `scale`.
    pub fn half(&self) -> bool { self.w != 0 && !self.q8() && !self.k6 && self.kq == 0 }
    pub fn bytes(&self) -> usize { if self.k6 { kq::size(gguf::Q6_K, self.n * self.k) } else if self.kq != 0 { kq::size(self.kq, self.n * self.k) } else if self.q8() { self.n * self.k / 32 * 34 } else { self.n * self.k * 2 } }
    /// What the kernels call the format of such a matrix: the bits of a K format, 0 for IQ4_XS.
    pub fn fmt(&self) -> i32 { match self.kq { gguf::Q4_K => 4, gguf::Q5_K => 5, gguf::Q6_K => 6, _ => 0 } }
}
/// What turns the four streams into one vector: norm weights [WIDE], the rows that set how much of the result goes back into each
/// stream (f32 [4][WIDE]), a squeeze to LOW numbers, and the gates made from them [WIDE][LOW].
#[derive(Clone, Copy, Default)]
pub struct Mix { pub norm: Ptr, pub inject: Ptr, pub down: Mat, pub up: Mat }
#[derive(Clone, Copy, Default)]
pub struct Gdn { pub proj: Mat, /// beta and alpha, if they are not the last rows of `proj`
    pub ba: Mat, pub out: Mat, pub conv: Ptr, pub a: Ptr, pub dt: Ptr, pub norm: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Attn { pub layer: usize, pub proj: Mat, /// the indexer's rows, if they are not the last ones of `proj`
    pub idx: Mat, pub out: Mat, pub nq: Ptr, pub nk: Ptr, pub niq: Ptr, pub nik: Ptr }
pub enum Mixer { Gdn(Gdn), Attn(Attn) }
#[derive(Clone, Copy, Default)]
pub struct Moe { pub router: Mat, pub gate: Ptr, pub s1: Mat, pub s2: Mat, /// what the kernels call the kind of its experts
    pub kind: i32 }
pub struct Block { pub amix: Mix, pub mixer: Mixer, pub fmix: Mix, pub moe: Moe }
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PleKind { #[default] Native, Q8, Bf16 }
#[derive(Clone, Copy, Default)]
pub struct Ple { pub kv: Mat, pub nk: Ptr, pub nq: Ptr, pub nc: Ptr, pub conv: Ptr, /// the n-gram table, as the GPU addresses it; 0 if it stays on the SSD
    pub table: Ptr, /// what an FP8 table's values are multiplied by
    pub scale: f32, pub kind: PleKind }

pub struct Model {
    pub blocks: Vec<Block>,
    pub ple: Ple,
    pub head_mix: Mix,
    pub head: Mat,
    pub rot: Ptr,             // rotations by 0..1023 positions, then by 0..1023 times 1024, 32 pairs of cos and sin each
    pub store: Store,         // the experts in RAM, by block * EXPERTS + e
    classes: (Vec<u8>, Sizes), // Flash-Next: the layers' experts differ in size
    names: Vec<String>,       // of the experts' tensors, by block and part: for those that stay on the SSD
    pub source: Option<Gguf>, // the model file, if there are any
    later: [Vec<Job>; 2],     // what loads them, for the model and for the draft head
    pub host: usize,          // bytes of RAM the rest takes
    pub four: bool,           // a 3- or 4-bit file: experts as in kq.rs, shared experts and most dense weights 8 bits, tables 4
    s: Stream,                // the one the weights were loaded with. A stream more or less changes which of them share a hardware queue: with one more, prompts were read 11% slower
    pub sort: Sort,           // which sort of a 3- or 4-bit file: slots and kernels of its own
    pub nv: bool,             // experts in NVFP4 as in nv.rs, shared experts 8 bits, the n-gram table FP8
    pub iq: bool,             // experts in i-quants as in iq.rs, shared experts 8 bits, the words bf16, the n-gram table 4 bits or bf16
    pub kinds: Vec<u8>,       // of the experts, by block: index into kq::KINDS, or iq::kind; 0 in an 8-bit file
    pub embed_dev: Ptr,       // page-locked rows as in the file, 64 blocks each, as the GPU addresses them
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
    pub draft: Option<Draft>,
    pub rows: Option<Rows>,   // the n-gram table, if it stays on the SSD
}
/// The draft head ("MTP"): one more attention + MoE block that guesses the next token from the model's four residual streams.
pub struct Draft { pub ne: Ptr, pub nh: Ptr, pub join: Mat, pub amix: Mix, pub attn: Attn, pub fmix: Mix, pub moe: Moe, pub head_mix: Mix }
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Model {
    pub fn code(&self) -> &'static [u8] { code(self.four, self.sort, self.nv, self.iq) }
    pub fn mixed(&self) -> bool { self.four && self.sort == Sort::Mixed }
    /// See `Lists`: with mixed experts the kernels must know which expert a slot has.
    pub fn mark(&self) -> u32 { (self.mixed() as u32) << 16 }
    /// Bytes per expert.
    pub fn slot(&self) -> usize { slot(self.four, self.sort, self.nv, self.iq) }
    pub fn places(&self) -> Sizes { self.classes.1.clone() }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    /// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
    pub fn cost(&self) -> (f64, f64) { if self.iq { iq::COST } else if self.nv { nv::COST } else if self.four { kq::COST } else { experts::COST } }
    /// Nobody has timed NVFP4 experts or experts in i-quants on that PC yet.
    /// How often each expert is used, if that is known before the first word.
    pub fn usual() -> Option<Vec<f32>> { super::sizes::USAGE.map(|u| u.iter().map(|&x| (x as f32 / 255.0).powi(2)).collect()) }
    pub fn timed(&self) -> Option<(f64, f64)> { if self.nv || self.iq { None } else if self.four { Some(kq::TIMED) } else { Some(experts::TIMED) } }
    /// Bytes of expert `id`, at most a slot.
    pub fn size(&self, id: usize) -> usize { if self.four { kq::used(self.kinds[id / EXPERTS] as usize) } else { self.slot() } }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
    pub fn weights(&self, id: usize) -> maths::E { maths::E { p: self.expert(id), kind: if self.iq { maths::IQ + self.kinds[id / EXPERTS] as usize } else if self.nv { maths::NV } else if self.four { self.kinds[id / EXPERTS] as usize + 1 } else { 0 }, more: self.store.apart.get(id / EXPERTS).map_or(std::ptr::null(), |&(p, each)| p.wrapping_add(id % EXPERTS * each)) } }
    /// What the experts of a token read in block `b`: first and second matrix.
    pub fn experts_bytes(&self, b: usize) -> (usize, usize) {
        if self.iq { return (KX * iq::size(iq::N1), KX * iq::size(iq::N2)); }
        if self.nv { return (KX * nv::size(nv::N1), KX * nv::size(nv::N2)); }
        let (a, d) = if self.four { kq::KINDS[self.kinds[b] as usize] } else { return (KX * (W1 + S1), KX * (W2 + W2 / 16)) };
        (KX * kq::size(a, kq::N1), KX * if NEXT { kq::tight(d, kq::N2) } else { kq::size(d, kq::N2) })
    }
    pub fn moe_blocks(&self) -> Vec<usize> { (0..BLOCKS).collect() }
}

fn slot(four: bool, sort: Sort, nv: bool, iq: bool) -> usize { if iq { iq::SLOT } else if nv { nv::SLOT } else if four { sort.slot() } else { experts::SLOT } }
/// The kernels for a file.
pub fn code(four: bool, sort: Sort, nv: bool, iq: bool) -> &'static [u8] { let g = hip::gpu(); if iq { g.qwen4i() } else if nv { g.qwen4n() } else if four { sort.code() } else { g.qwen4() } }
fn is_k(t: &Tensor) -> bool { matches!(t.ty, gguf::Q4_K | gguf::Q5_K | gguf::Q6_K | gguf::IQ4_XS) }
/// Which way the experts of a file with i-quants are read, see iq.rs. Those of another kind of file, which only a draft head may
/// have, are rounded into IQ3_S's codebook.
fn form(t: &Tensor) -> usize { iq::form(t.ty).unwrap_or(iq::FOUR) }
/// Accepted table types: the build's native one plus Q8_0 and BF16.
fn ple_ty_ok(ty: u32, four: bool, nv: bool) -> Result<PleKind, String> {
    let (native, name) = if nv { (gguf::F8, "F8") } else if four { (gguf::IQ4_NL, "IQ4_NL") } else { (gguf::Q8_0, "Q8_0") };
    if ty == native { return Ok(PleKind::Native); }
    if ty == gguf::Q8_0 { return Ok(PleKind::Q8); }
    if ty == gguf::BF16 { return Ok(PleKind::Bf16); }
    let mut allowed = vec![name];
    if native != gguf::Q8_0 { allowed.push("Q8_0"); }
    allowed.push("BF16");
    Err(format!("per_layer_token_embd.weight: type {ty} is not supported; allowed types: {}", allowed.join(", ")))
}
/// Q8_0 blocks as numbers.
fn from_q8(d: &[u8]) -> Vec<f32> { d.chunks_exact(34).flat_map(|c| { let s = f16_to_f32(u16::from_le_bytes([c[0], c[1]])); c[2..].iter().map(move |&q| q as i8 as f32 * s) }).collect() }
/// Values of a tensor in a K format as Q8_0 blocks: rounds, so only for the draft head, whose guesses are all checked. Q4_0 fits exactly.
fn as_q8(t: &Tensor, d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len() * 2);
    if t.ty == gguf::Q4_0 {
        for b in d.chunks_exact(18) { out.extend(&b[..2]); out.extend((0..32).map(|i| (b[2 + i % 16] >> (i / 16 * 4) & 15).wrapping_sub(8))); }
        return out;
    }
    for b in d.chunks_exact(t.bytes_of(256)) {
        for w in kq::values(t.ty, b).chunks_exact(32) {
            let s = gguf::f32_to_f16(w.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
            let up = f16_to_f32(s).recip();
            out.extend(s.to_le_bytes());
            out.extend(w.iter().map(|x| if s == 0 { 0 } else { (x * up).round().clamp(-127.0, 127.0) as i8 as u8 }));
        }
    }
    out
}

/// Where row `r` of a tensor goes in its matrix, so that rows the GPU needs together lie together (see kernels/qwen4.cpp).
#[derive(Clone, Copy)]
enum Order { Plain, Streams, Pair(usize) }
impl Order {
    fn at(self, r: usize) -> usize {
        match self { Order::Plain => r, Order::Streams => { let (s, h) = (r / H, r % H); (h >> 4) * 64 + s * 16 + (h & 15) } Order::Pair(up) => pair_row(up, r) }
    }
}
enum Job {
    /// rows of a Q8_0 tensor -> rows of a device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat, at: usize, order: Order },
    /// a shared expert's gate and up, Q8_0, laid out like a routed expert's
    Pair { gate: String, up: String, to: Mat },
    /// rows of the output head, Q6_K
    Head { name: &'static str, from: usize, rows: usize, to: Ptr },
    /// rows of a tensor in a K format or IQ4_XS -> rows of a device matrix of `n` rows that lies as in kq.rs
    Rows { name: String, from: usize, rows: usize, to: Ptr, n: usize },
    /// bf16 tensors one under the other -> an f16 matrix; its factor goes into `scales[id]`
    Half { parts: Vec<(String, usize)>, order: Vec<Order>, to: Ptr, k: usize, id: usize, exact: bool },
    /// experts e0..e1 of one block; which = 0 gate, 1 up, 2 down
    Experts { name: String, b: usize, e0: usize, e1: usize, which: usize },
    /// bytes of a Q8_0 tensor as they are in the file, for tables in RAM
    Table { name: &'static str, from: usize, rows: usize, to: usize },
}

/// `exact`: refuse weights that f16 cannot hold. Only the draft head, whose guesses are all checked, may round.
struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream, halves: usize, exact: bool, four: bool, sort: Sort, nv: bool, iq: bool, kinds: Vec<u8> }
impl Loader<'_> {
    fn dev<T>(&mut self, v: &[T]) -> Ptr {
        let n = std::mem::size_of_val(v);
        let p = self.v.get(n);
        self.s.copy_h2d(p, v.as_ptr() as _, n);
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str, n: usize) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        if v.len() != n { return Err(format!("{name}: expected {n} values, found {}", v.len())); }
        Ok(self.dev(&v))
    }
    /// Whether a tensor can go into a matrix of 8 bits.
    fn eight(&self, t: &Tensor) -> bool { t.ty == gguf::Q8_0 || !self.exact && (is_k(t) || t.ty == gguf::Q4_0) }
    /// Tensors one under the other, 8 bits if the file has them so, else f16; one alone in a K format or IQ4_XS stays as it is.
    fn dense(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let t = self.g.tensor(&parts[0].0)?;
        if self.exact && parts.len() == 1 && is_k(t) { return self.rows(&parts[0].0, k, parts[0].1); }
        if self.eight(t) { self.stack(parts, k) } else { self.half(&parts.iter().map(|p| (p.0.clone(), p.1, Order::Plain)).collect::<Vec<_>>(), k) }
    }
    /// A tensor in a K format or IQ4_XS, nothing rounded: its rows one after the other as in kq.rs.
    fn rows(&mut self, name: &str, k: usize, n: usize) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if !is_k(t) || t.dims != [k, n] || k % 1024 != 0 || n % 4 != 0 { return Err(format!("{name}: expected a K format or IQ4_XS, {k} x {n}, found type {} {:?}", t.ty, t.dims)); }
        let w = self.v.get(kq::size(t.ty, n * k));
        let step = (8 << 20) / k;
        for from in (0..n).step_by(step) { self.jobs.push(Job::Rows { name: name.into(), from, rows: step.min(n - from), to: w, n }); }
        Ok(Mat { w, s: 0, k, n, scale: 1.0, k6: false, kq: t.ty })
    }
    fn q8(&mut self, name: &str, k: usize, n: usize, rows: usize, order: Order) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if !self.eight(t) || t.dims != [k, n] { return Err(format!("{name}: expected Q8_0 {k} x {n}, found type {} {:?}", t.ty, t.dims)); }
        let w = self.v.get(rows * k / 32 * 34);
        let m = Mat { w, s: w + (rows * k) as Ptr, k, n: rows, scale: 1.0, k6: false, kq: 0 };
        let step = if let Order::Plain = order { (8 << 20) / k } else { rows };
        for from in (0..rows).step_by(step) { self.jobs.push(Job::Q8 { name: name.into(), from, rows: step.min(rows - from), to: m, at: 0, order }); }
        Ok(m)
    }
    /// Q8_0 tensors one under the other.
    fn stack(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> { self.stack_and(parts, k, 0) }
    /// The same with room for `more` bytes right behind.
    fn stack_and(&mut self, parts: &[(String, usize)], k: usize, more: usize) -> Result<Mat, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let w = self.v.get(n * k / 32 * 34 + more);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n, scale: 1.0, k6: false, kq: 0 };
        let mut at = 0;
        for (name, rows) in parts {
            let t = self.g.tensor(name)?;
            if !self.eight(t) || t.dims != [k, *rows] { return Err(format!("{name}: expected Q8_0 {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
            let step = (8 << 20) / k;
            for from in (0..*rows).step_by(step) { self.jobs.push(Job::Q8 { name: name.clone(), from, rows: step.min(rows - from), to: m, at, order: Order::Plain }); }
            at += rows;
        }
        Ok(m)
    }
    /// `scale` holds the number of the factor until `finish`.
    fn half(&mut self, parts: &[(String, usize, Order)], k: usize) -> Result<Mat, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        for (name, rows, _) in parts {
            let t = self.g.tensor(name)?;
            if !(matches!(t.ty, gguf::BF16 | gguf::F32) || t.ty == gguf::Q8_0 && !self.exact) || t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected BF16 {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
        }
        let w = self.v.get(n * k * 2);
        self.jobs.push(Job::Half { parts: parts.iter().map(|p| (p.0.clone(), p.1)).collect(), order: parts.iter().map(|p| p.2).collect(), to: w, k, id: self.halves, exact: self.exact });
        self.halves += 1;
        Ok(Mat { w, s: 0, k, n, scale: (self.halves - 1) as f32, k6: false, kq: 0 })
    }
    /// `down`: with `inject`, the squeeze and under it the four rows that say how much of a result each stream takes. Files made
    /// from the original weights have the two apart ("x_down_inject" is then "x_down" and "x_inject"), and as bf16.
    fn mix(&mut self, norm: &str, down: &str, up: &str, inject: bool) -> Result<Mix, String> {
        let apart = inject && self.g.tensor(down).is_err();
        let (own, rows) = (down.replace("_down_inject", "_down"), down.replace("_down_inject", "_inject"));
        let down = if apart { own.as_str() } else { down };
        let n = if inject && !apart { LOW + 4 } else { LOW };
        let d = if self.eight(self.g.tensor(down)?) { self.q8(down, WIDE, n, LOW, Order::Plain)? } else { self.half(&[(down.into(), LOW, Order::Plain)], WIDE)? };
        let inj = if apart {
            let t = self.g.tensor(&rows)?;
            let v = if t.ty == gguf::Q8_0 { from_q8(self.g.read(t, 0, t.count(), &mut Aligned::new())?) } else if t.ty == gguf::Q4_0 { from_q8(&as_q8(t, self.g.read(t, 0, t.count(), &mut Aligned::new())?)) } else { self.g.floats(&rows)? };
            if v.len() != 4 * WIDE { return Err(format!("{rows}: expected {} values, found {}", 4 * WIDE, v.len())); }
            self.dev(&v)
        } else if inject {
            let mut b = Aligned::new();
            let t = self.g.tensor(down)?;
            let raw = self.g.read(t, LOW * WIDE, 4 * WIDE, &mut b)?;
            let raw = &if t.ty == gguf::Q8_0 { raw.to_vec() } else { as_q8(t, raw) };
            self.dev(&from_q8(raw))
        } else { 0 };
        let u = if !self.eight(self.g.tensor(up)?) { self.half(&[(up.into(), WIDE, Order::Streams)], LOW)? } else { self.q8(up, LOW, WIDE, WIDE, Order::Streams)? };
        Ok(Mix { norm: self.floats(norm, WIDE)?, inject: inj, down: d, up: u })
    }
    /// Reads everything that was planned but the experts, whose jobs it returns, with the factors.
    fn run(&mut self, threads: usize, embed: *mut u8, ple: *mut u8) -> Result<(Vec<f32>, Vec<Job>), String> {
        let (later, now) = std::mem::take(&mut self.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        Ok((run_all(self.g, now, threads, &Store::none(), [embed, ple], self.halves, (self.four, self.nv, self.iq), &self.kinds, false)?, later))
    }
}
/// Runs the jobs in file order, so the drive sees long sequential runs. Returns the factors.
#[allow(clippy::too_many_arguments)]
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, [embed, ple]: [*mut u8; 2], halves: usize, file: (bool, bool, bool), kinds: &[u8], together: bool) -> Result<Vec<f32>, String> {
    // expert by expert if they need a place only until they are whole
    if together { jobs.sort_by_key(|j| if let Job::Experts { b, e0, which, .. } = j { (*b, *e0, *which) } else { (0, 0, 0) }); } else { jobs.sort_by_key(|j| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), *from), Job::Pair { gate, .. } => (gate.as_str(), 0), Job::Head { name, from, .. } => (*name, *from), Job::Rows { name, from, .. } => (name.as_str(), *from), Job::Half { parts, .. } => (parts[0].0.as_str(), 0), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Table { name, from, .. } => (*name, *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) }); }
    let next = AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let scales = Mutex::new(vec![0f32; halves]);
    let host = [0, embed as usize, ple as usize];
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                hip::bind_thread();
                let s = Stream::new();
                let stage = hip::host_alloc(STAGE, false);
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = run(g, j, &mut buf, stage, &s, store, host, &scales, file, kinds) { *err.lock().unwrap() = Some(e); break; }
                }
                s.sync();
                hip::host_free(stage);
            });
        }
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(scales.into_inner().unwrap()) }
}
const STAGE: usize = 9 << 20;

#[allow(clippy::too_many_arguments)]
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, host: [usize; 3], scales: &Mutex<Vec<f32>>, (four, nv, iq): (bool, bool, bool), kinds: &[u8]) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to, at, order } => {
            let k = to.k;
            let t = g.tensor(name)?;
            let d = g.read(t, from * k, rows * k, buf)?;
            let own;
            let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
            let (nb, sc) = (k / 32, unsafe { stage.add(rows * k) });
            for r in 0..*rows {
                let q = order.at(r);
                for b in 0..nb {
                    let x = &d[(r * nb + b) * 34..];
                    unsafe {
                        std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add((q * nb + b) * 2), 2);
                        std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add((q * nb + b) * 32), 32);
                    }
                }
            }
            s.copy_h2d(to.w + ((at + from) * k) as Ptr, stage, rows * k);
            s.copy_h2d(to.s + ((at + from) * k / 16) as Ptr, sc, rows * k / 16);
            s.sync();
        }
        Job::Pair { gate, up, to } => {
            let sc = unsafe { stage.add(2 * M * H) };
            for (which, name) in [gate, up].into_iter().enumerate() {
                let t = g.tensor(name)?;
                let d = g.read(t, 0, M * H, buf)?;
                let own;
                let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
                for (i, x) in d.chunks_exact(34).enumerate() {
                    let q = pair_row(which, i / (H / 32)) * (H / 32) + i % (H / 32);
                    unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add(q * 2), 2); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(q * 32), 32); }
                }
            }
            s.copy_h2d(to.w, stage, 2 * M * H);
            s.copy_h2d(to.s, sc, 2 * M * H / 16);
            s.sync();
        }
        Job::Head { name, from, rows, to } => {
            let t = g.tensor(name)?;
            let d = g.read(t, from * H, rows * H, buf)?;
            let part = kq::parts(stage, rows * H);
            for (i, b) in d.chunks_exact(t.bytes_of(256)).enumerate() { unsafe { kq::store(t.ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) }; }
            let (n, first) = (VOCAB * H, from * H);
            for (i, (at, per)) in [(0, 2), (kq::sc_at(n), 16), (kq::sup_at(n), 64), (kq::ext_at(n), 4)].into_iter().enumerate() { s.copy_h2d(*to + (at + first / per) as Ptr, part[i], rows * H / per); }
            s.sync();
        }
        Job::Rows { name, from, rows, to, n } => {
            let t = g.tensor(name)?;
            let k = t.dims[0];
            let d = g.read(t, from * k, rows * k, buf)?;
            let part = kq::parts(stage, rows * k);
            for (i, b) in d.chunks_exact(t.bytes_of(256)).enumerate() { unsafe { kq::store(t.ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) }; }
            let (all, first) = (n * k, from * k);
            // low bits, scales, the f16; then the upper bits, if the format has any
            let upper = match t.ty { gguf::Q5_K => 8, gguf::Q6_K => 4, _ => 0 };
            for (i, (at, per)) in [(0, 2), (kq::sc_at(all), 16), (kq::sup_at(all), 64), (kq::ext_at(all), upper)].into_iter().enumerate() { if per != 0 { s.copy_h2d(*to + (at + first / per) as Ptr, part[i], rows * k / per); } }
            s.sync();
        }
        Job::Half { parts, order, to, k, id, exact } => {
            let n: usize = parts.iter().map(|p| p.1).sum();
            let mut v = vec![0f32; n * k];
            let mut at = 0;
            for ((name, rows), o) in parts.iter().zip(order) {
                let t = g.tensor(name)?;
                let d = g.read(t, 0, rows * k, buf)?;
                for r in 0..*rows {
                    let base = if let Order::Pair(_) = o { 0 } else { at }; // pairs interleave over the whole matrix
                    let y = &mut v[(base + o.at(r)) * k..][..*k];
                    if t.ty == gguf::BF16 { for (y, x) in y.iter_mut().zip(d[r * k * 2..].chunks_exact(2)) { *y = f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16); } }
                    else if t.ty == gguf::Q8_0 { for (y, x) in y.chunks_exact_mut(32).zip(d[r * k / 32 * 34..].chunks_exact(34)) { let s = f16_to_f32(u16::from_le_bytes([x[0], x[1]])); for i in 0..32 { y[i] = x[2 + i] as i8 as f32 * s; } } }
                    else { for (y, x) in y.iter_mut().zip(d[r * k * 4..].chunks_exact(4)) { *y = f32::from_le_bytes(x.try_into().unwrap()); } }
                }
                at += rows;
            }
            let (h, scale) = halves(&v, *exact).map_err(|e| format!("{}: {e}", parts[0].0))?;
            scales.lock().unwrap()[*id] = scale;
            for (i, c) in h.chunks(STAGE / 2).enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr() as *const u8, stage, c.len() * 2) };
                s.copy_h2d(to + (i * (STAGE / 2) * 2) as Ptr, stage, c.len() * 2);
                s.sync();
            }
        }
        Job::Experts { name, b, e0, e1, which } => {
            let n = H * M;
            let t = g.tensor(name)?;
            let d = g.read(t, e0 * n, (e1 - e0) * n, buf)?;
            if iq {
                let (k, at, all) = if *which < 2 { (H, 0, iq::N1) } else { (M, iq::DOWN_AT, iq::N2) };
                let mut w = [0f32; 256];
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, r, c) = (e0 + i * 256 / n, i * 256 % n / k, i * 256 % k / 32);
                    let q = if *which < 2 { pair_row(*which, r) } else { r };
                    let block = if iq::form(t.ty).is_some() { iq::read(t.ty, x) } else {
                        // the draft head as other files have it: rounded, its guesses are all checked
                        if t.ty == gguf::Q8_0 { for (w, x) in w.chunks_exact_mut(32).zip(x.chunks_exact(34)) { let sc = f16_to_f32(u16::from_le_bytes([x[0], x[1]])); for j in 0..32 { w[j] = x[2 + j] as i8 as f32 * sc; } } }
                        else { w.copy_from_slice(&kq::values(t.ty, x)); }
                        iq::round(&w)
                    };
                    let to = unsafe { iq::parts(store.load_to(b * EXPERTS + e).add(at), all) };
                    unsafe { iq::store(&block, to, q * (k / 256) + c / 8, |j| place(q, c + j, k / 32)) };
                }
                for e in *e0..*e1 { store.loaded(b * EXPERTS + e, iq::SLOT, stage, s); }
                return Ok(());
            }
            if nv {
                let (k, all, base) = if *which < 2 { (H, nv::N1, 0) } else { (M, nv::N2, nv::DOWN_AT) };
                let dst: Vec<*mut u8> = (*e0..*e1).map(|e| store.load_to(b * EXPERTS + e)).collect();
                // where the 32 weights from weight `i` of expert `e0 + e` on go
                let to = |e: usize, i: usize| { let (r, c) = (i / k, i % k / 32); (unsafe { dst[e].add(base) }, place(if *which < 2 { pair_row(*which, r) } else { r }, c, k / 32)) };
                // every expert has a factor for each of its three matrices
                let factors = if t.ty == gguf::NVFP4 {
                    for (i, x) in d.chunks_exact(36).enumerate() {
                        let (e, i) = (i * 64 / n, i * 64 % n);
                        let (m, a) = to(e, i);
                        unsafe { nv::store(x, m, all, [a, to(e, i + 32).1]) };
                    }
                    g.floats(&name.replace(".weight", ".scale"))?
                } else { // the draft head as other files have it: rounded to NVFP4, its guesses are all checked
                    let own;
                    let d = if t.ty == gguf::Q8_0 { d } else { own = as_q8(t, d); &own };
                    let mut w = [0f32; 32];
                    for (i, x) in d.chunks_exact(34).enumerate() {
                        let sc = f16_to_f32(u16::from_le_bytes([x[0], x[1]]));
                        for j in 0..32 { w[j] = x[2 + j] as i8 as f32 * sc; }
                        let (m, a) = to(i * 32 / n, i * 32 % n);
                        unsafe { nv::round(&w, m, all, a) };
                    }
                    vec![1.0; EXPERTS]
                };
                for (i, e) in (*e0..*e1).enumerate() {
                    unsafe {
                        (dst[i].add(nv::FACTORS_AT + which * 4) as *mut f32).write_unaligned(factors[e]);
                        // what follows the factors belongs to no matrix: the same bytes in every copy
                        if *which == 0 { std::ptr::write_bytes(dst[i].add(nv::FACTORS_AT + 12), 0, nv::SLOT - nv::FACTORS_AT - 12); }
                    }
                    store.loaded(b * EXPERTS + e, nv::SLOT, stage, s);
                }
                return Ok(());
            }
            if four {
                let kind = kinds[*b] as usize;
                let ty = if *which < 2 { kq::KINDS[kind].0 } else { kq::KINDS[kind].1 };
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, i) = (e0 + i * 256 / n, i * 256 % n);
                    let more = store.apart.get(*b).map_or(std::ptr::null_mut(), |&(p, each)| p.wrapping_add(e * each));
                    let to = kq::parts_of(store.load_to(b * EXPERTS + e), more, kind, *which == 2);
                    // Flash-Next's draft head has experts in 8 or 4 bits: rounded, its guesses are all checked
                    let block = if t.ty == ty { kq::read(ty, x) } else {
                        let own;
                        let x = if t.ty == gguf::Q4_0 { own = as_q8(t, x); &own } else { x };
                        let mut w = [0f32; 256];
                        for (w, x) in w.chunks_exact_mut(32).zip(x.chunks_exact(34)) { let s = f16_to_f32(u16::from_le_bytes([x[0], x[1]])); for j in 0..32 { w[j] = x[2 + j] as i8 as f32 * s; } }
                        kq::round(ty, &w)
                    };
                    unsafe { kq::store(ty, &block, to, kq::pair(*which, i), |j| kq::seat(*which, i + j * 32)) };
                }
                for e in *e0..*e1 { store.loaded(b * EXPERTS + e, kq::used(kinds[*b] as usize), stage, s); }
                return Ok(());
            }
            let nb = if *which < 2 { H / 32 } else { M / 32 };
            for e in *e0..*e1 {
                let src = &d[(e - e0) * n / 32 * 34..];
                let dst = store.load_to(b * EXPERTS + e);
                let (w, scl) = if *which < 2 { (0, W1) } else { (W1 + S1, W1 + S1 + W2) };
                for i in 0..n / 32 {
                    let (r, c) = (i / nb, i % nb);
                    let q = place(if *which < 2 { pair_row(*which, r) } else { r }, c, nb);
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(i * 34), dst.add(scl + q * 2), 2);
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(i * 34 + 2), dst.add(w + q * 32), 32);
                    }
                }
                store.loaded(b * EXPERTS + e, experts::SLOT, stage, s);
            }
        }
        Job::Table { name, from, rows, to } => {
            let t = g.tensor(name)?;
            let k = t.dims[0];
            let d = g.read(t, from * k, rows * k, buf)?;
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), (host[*to] as *mut u8).add(t.bytes_of(from * k)), d.len()) };
        }
    }
    Ok(())
}
/// bf16 values as f16 ones times a power of two. A bf16 number has 8 significant bits and an f16 number 11, so only values some
/// 2^32 times smaller than the largest one would lose anything; a matrix where that matters is refused.
fn halves(v: &[f32], exact: bool) -> Result<(Vec<u16>, f32), String> {
    let top = v.iter().fold(0f32, |a, x| a.max(x.abs()));
    let up = 2f32.powi(14 - top.log2().floor() as i32);
    let mut h = vec![0u16; v.len()];
    for (h, v) in h.chunks_mut(16).zip(v.chunks(16)) { for i in 0..v.len() { h[i] = gguf::f32_to_f16(v[i] * up); } }
    let worst = h.iter().zip(v).fold(0f32, |a, (h, v)| a.max((f16_to_f32(*h) / up - v).abs()));
    if exact && worst > top * 1e-10 { return Err(format!("its values do not fit into f16 (error {worst:e} of {top:e})")); }
    Ok((h, 1.0 / up))
}

impl Model {
    /// Whether the experts have 4 bits in the K formats, or NVFP4, or are i-quants, and how the n-gram table is stored (in a file with
    /// i-quants it has 4 bits like a 4-bit file's); or why this table cannot be used.
    pub fn formats(g: &Gguf) -> Result<(bool, bool, bool, PleKind), String> {
        let ty = g.tensor("blk.0.ffn_gate_exps.weight")?.ty;
        let (nv, iq) = (ty == gguf::NVFP4, Self::iquants(g));
        let four = !nv && !iq && ty != gguf::Q8_0;
        let t = g.tensor("per_layer_token_embd.weight").map_err(|e| format!("{e}: if it is in a file of its own, name that with --ple"))?;
        let kind = ple_ty_ok(t.ty, four || iq, nv)?;
        if t.dims != [PLE_W, PLE_ROWS] { return Err(format!("per_layer_token_embd.weight: expected {PLE_W} x {PLE_ROWS}, found {:?}", t.dims)); }
        Ok((four, nv, iq, kind))
    }
    /// Which sort of a 3- or 4-bit file it is. Any other file: `Four`, which then means nothing.
    pub fn sort(g: &Gguf) -> Sort {
        if NEXT { return Sort::Next; }
        let ty = |b: usize, m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map_or(u32::MAX, |t| t.ty);
        if matches!(ty(0, "gate"), gguf::IQ3_S | gguf::IQ4_XS) && !Self::iquants(g) { return Sort::Three; }
        let all = |s: Sort| (0..BLOCKS).all(|b| s.find(ty(b, "gate"), ty(b, "down")).is_some());
        if !all(Sort::Four) && ty(0, "gate") != gguf::Q8_0 && all(Sort::Mixed) { Sort::Mixed } else { Sort::Four }
    }
    /// Bytes of a file's experts that lie apart, see kq.rs: always in VRAM, and in RAM for the processor.
    fn apart(g: &Gguf, draft: bool) -> usize {
        if Self::sort(g) != Sort::Mixed { return 0; }
        let ty = |b: usize, m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map_or(u32::MAX, |t| t.ty);
        (0..BLOCKS + draft as usize).filter_map(|b| Sort::Mixed.find(ty(b, "gate"), ty(b, "down"))).map(|k| EXPERTS * kq::apart(k)).sum()
    }
    /// Whether the experts are i-quants (GSQ-RCO): both matrices of an expert of block 0. A 3-bit file may have IQ3_S for gate and up
    /// too, but its down is always Q4_K.
    fn iquants(g: &Gguf) -> bool { ["gate", "down"].iter().all(|m| g.tensor(&format!("blk.0.ffn_{m}_exps.weight")).is_ok_and(|t| iq::form(t.ty).is_some())) }
    /// Bytes: of the n-gram table, of an expert and of all of them in RAM, the draft head's included if there is one, and of what always lies in VRAM.
    pub fn sizes(g: &Gguf, draft: bool) -> Result<(usize, usize, usize, usize), String> {
        let (four, nv, iq, _) = Self::formats(g)?;
        let t = g.tensor("per_layer_token_embd.weight")?;
        let one = slot(four, Self::sort(g), nv, iq);
        let apart = Self::apart(g, draft);
        let other: usize = g.tensors.values().filter(|t| !t.name.contains("_exps") && !t.name.ends_with("token_embd.weight")).map(|t| t.bytes_of(t.count())).sum();
        let ty = |b: usize, m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map_or(u32::MAX, |t| t.ty);
        let experts = if NEXT { (0..MOE + draft as usize).map(|b| EXPERTS * kq::used(Sort::Next.find(ty(b, "gate"), ty(b, "down")).unwrap_or(kq::NEXT)).next_multiple_of(4096)).sum() } else { (MOE + draft as usize) * EXPERTS * one };
        Ok((t.bytes_of(t.count()), one, experts + apart, other + apart))
    }
    /// The n-gram table where it lies in the file.
    pub fn table(g: &Gguf) -> Result<Rows, String> {
        let t = g.tensor("per_layer_token_embd.weight")?;
        Rows::open(Place { path: g.paths[t.file].clone(), off: t.off, row: t.bytes_of(PLE_W), rows: PLE_ROWS })
    }
    /// `rows`: the n-gram table, if it is to stay on the SSD.
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize, rows: Option<Rows>) -> Result<Model, String> {
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"qwen4exp" => {}
            a => return Err(format!("not a Qwen4 file: {a:?}")),
        }
        for (k, want) in [("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", KX)] {
            if g.int(&format!("qwen4exp.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("qwen4exp.{k} is not {want}, so this is not {NAME}")); }
        }
        let (four, nv, iq, ple_kind) = Self::formats(g)?;
        let (table_t, sort) = (g.tensor("per_layer_token_embd.weight")?, Self::sort(g));
        let mixed = four && sort == Sort::Mixed;
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new(), halves: 0, exact: true, four, sort, nv, iq, kinds: vec![] };
        let mut blocks = vec![];
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let amix = l.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), true)?;
            let mixer = if b % 4 == 3 {
                let (main, idx) = ([(n("attn_q"), AH * 512), (n("attn_k"), 512), (n("attn_v"), 512)], [(n("indexer.q_proj"), 512), (n("indexer.k_proj"), 128)]);
                // with experts in i-quants: the queries as the file has them (a K format or IQ4_XS), all other rows together (bf16)
                let (proj, idx) = if iq { (l.dense(&main[..1], H)?, l.dense(&[&main[1..], &idx[..]].concat(), H)?) } else if four || nv { (l.stack(&main, H)?, l.dense(&idx, H)?) } else { (l.dense(&[&main[..], &idx[..]].concat(), H)?, Mat::default()) };
                Mixer::Attn(Attn {
                    layer: b / 4, proj, idx, out: l.dense(&[(n("attn_output"), H)], AH * 256)?,
                    nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)?, niq: l.floats(&n("indexer.q_norm"), 128)?, nik: l.floats(&n("indexer.k_norm"), 128)?,
                })
            } else {
                let (main, ba) = ((n("attn_qkv_gate"), GCONV + HV * 128), n("ssm_beta_alpha"));
                // files made from the original weights have the four parts apart, beta and alpha as bf16
                let (proj, ba) = if g.tensor(&main.0).is_err() { (l.dense(&[(n("attn_qkv"), GCONV), (n("attn_gate"), HV * 128)], H)?, l.half(&[(n("ssm_beta"), HV, Order::Plain), (n("ssm_alpha"), HV, Order::Plain)], H)?) }
                    else if four && l.eight(g.tensor(&ba)?) { (l.stack(&[main, (ba, 2 * HV)], H)?, Mat::default()) } else { (l.dense(&[main], H)?, if l.eight(g.tensor(&ba)?) { l.q8(&ba, H, 2 * HV, 2 * HV, Order::Plain)? } else { l.half(&[(ba, 2 * HV, Order::Plain)], H)? }) };
                Mixer::Gdn(Gdn {
                    proj, ba, out: l.dense(&[(n("ssm_out"), H)], HV * 128)?,
                    conv: l.floats(&n("ssm_conv1d"), 4 * GCONV)?, a: l.floats(&format!("blk.{b}.ssm_a"), HV)?, dt: l.floats(&format!("blk.{b}.ssm_dt.bias"), HV)?, norm: l.floats(&n("ssm_norm"), 128)?,
                })
            };
            let fmix = l.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), true)?;
            let moe = l.moe(b)?;
            l.experts(b)?;
            blocks.push(Block { amix, mixer, fmix, moe });
        }
        let n = |s: &str| format!("blk.1.{s}.weight");
        let mut ple = Ple {
            kv: l.dense(&[(n("ple_key"), WIDE), (n("ple_value"), H)], H)?, nk: l.floats(&n("ple_norm_key"), WIDE)?, nq: l.floats(&n("ple_norm_query"), WIDE)?, nc: l.floats(&n("ple_norm_conv"), WIDE)?,
            conv: l.floats(&n("ple_conv1d"), 4 * WIDE)?, table: 0, scale: 0.0, kind: ple_kind,
        };
        if nv && ple_kind == PleKind::Native { ple.scale = *g.floats("per_layer_token_embd.scale")?.first().ok_or("per_layer_token_embd.scale is empty")?; }
        let mut head_mix = l.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)?;
        let head = if g.tensor("output.weight")?.ty == gguf::Q6_K && g.tensor("output.weight")?.dims == [H, VOCAB] {
            let w = l.v.get(kq::size(gguf::Q6_K, H * VOCAB));
            for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Head { name: "output.weight", from, rows: 4096.min(VOCAB - from), to: w }); }
            Mat { w, s: 0, k: H, n: VOCAB, scale: 1.0, k6: true, kq: 0 }
        } else { l.q8("output.weight", H, VOCAB, VOCAB, Order::Plain)? };
        let turn = |p: usize| (0..32).flat_map(move |i| { let a = p as f64 * 1e7f64.powf(-(i as f64) / 32.0); [a.cos() as f32, a.sin() as f32] });
        let rot: Vec<f32> = (0..1024).flat_map(turn).chain((0..1024).flat_map(|p| turn(p * 1024))).collect();
        let rot = l.dev(&rot);
        let small = four && !mixed && !NEXT; // words in 4 bits
        let block = if small { 18 } else { 34 };
        let t = g.tensor("token_embd.weight")?;
        let ty = if iq { gguf::BF16 } else if small { gguf::IQ4_NL } else { gguf::Q8_0 };
        if t.ty != ty || t.dims != [H, VOCAB] { return Err(format!("token_embd.weight: expected type {ty}, {H} x {VOCAB}, found type {} {:?}", t.ty, t.dims)); }
        for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Table { name: "token_embd.weight", from, rows: 4096.min(VOCAB - from), to: 1 }); }
        if rows.is_none() { for from in (0..PLE_ROWS).step_by(65536) { l.jobs.push(Job::Table { name: "per_layer_token_embd.weight", from, rows: 65536.min(PLE_ROWS - from), to: 2 }); } }
        let t = std::time::Instant::now();
        let (n, table) = ((if iq { VOCAB * H * 2 } else { VOCAB * H / 32 * block }).next_multiple_of(4096), table_t.bytes_of(table_t.count()).next_multiple_of(4096));
        let (embed, embed_dev) = gpu_host(n)?;
        let (grams, grams_dev) = if rows.is_some() { (std::ptr::null_mut(), 0) } else { gpu_host(table)? };
        let table = if rows.is_some() { crate::rows::CACHE } else { table };
        mem::told(if rows.is_some() { n } else { n + table }, 0, t);
        let (scales, main) = l.run(threads, embed, grams)?;
        let mut later = [main, vec![]];
        let fix = |m: &mut Mat| if m.half() { m.scale = scales[m.scale as usize]; };
        let mut vram = l.v.total;
        let mut kinds = std::mem::take(&mut l.kinds);
        let draft = match draft { None => None, Some(g) => { let (d, n, jobs) = Draft::load(g, threads, (four, nv, iq), sort, &mut kinds)?; vram += n; later[1] = jobs; Some(d) } };
        for b in &mut blocks {
            for m in [&mut b.amix.down, &mut b.amix.up, &mut b.fmix.down, &mut b.fmix.up, &mut b.moe.router, &mut b.moe.s1, &mut b.moe.s2] { fix(m); }
            match &mut b.mixer { Mixer::Gdn(g) => { fix(&mut g.proj); fix(&mut g.ba); fix(&mut g.out); } Mixer::Attn(a) => { fix(&mut a.proj); fix(&mut a.idx); fix(&mut a.out); } }
        }
        fix(&mut ple.kv);
        fix(&mut head_mix.down);
        fix(&mut head_mix.up);
        ple.table = grams_dev;
        let apart: usize = if mixed { kinds.iter().map(|&k| EXPERTS * kq::apart(k as usize)).sum() } else { 0 };
        let classes = if NEXT { Sizes::of(&kinds.iter().map(|&k| kq::used(k as usize)).collect::<Vec<_>>()) } else { (vec![0; BLOCKS + 1], Sizes::one(slot(four, sort, nv, iq))) };
        let eps = match g.meta.get("qwen4exp.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Model { blocks, ple, head_mix, head, rot, store: Store::none(), classes, names: vec![], source: None, later, host: n + table + apart, four, s: l.s, sort, nv, iq, kinds, embed_dev, eps, ctx: (g.int("qwen4exp.context_length").unwrap_or(1 << 20) as usize).min(1 << 20), vram, draft, rows })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, draft: Option<&Gguf>, threads: usize, places: usize, direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let (sizes, class) = (self.places(), if NEXT { (0..all).map(|e| self.class(e)).collect() } else { vec![] });
        let group = if NEXT { sizes.group() * if places < all { 1 } else { 8 } } else if places < all { 64 } else { EXPERTS };
        self.store = Store::sized(sizes, class, places, group, 3, direct, skip.contains(&true))?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        if self.mixed() {
            for &k in &self.kinds { let each = kq::apart(k as usize); self.store.apart.push((if each > 0 { mem::big_host(each * EXPERTS)? } else { std::ptr::null_mut() }, each)); }
        }
        let [mut main, more] = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.names = vec![String::new(); MOE * 3];
            for j in &main { if let Job::Experts { name, b, which, .. } = j { self.names[b * 3 + which] = name.clone(); } }
            main = main.into_iter().flat_map(|j| match j {
                Job::Experts { name, b, e0, e1, which } => (e0..e1).filter(|e| !skip[b * EXPERTS + e]).map(|e| Job::Experts { name: name.clone(), b, e0: e, e1: e + 1, which }).collect(),
                j => vec![j],
            }).collect();
        }
        for (g, jobs) in [(Some(g), main), (draft, more)] {
            if let Some(g) = g { run_all(g, jobs, threads, &self.store, [std::ptr::null_mut(); 2], 0, (self.four, self.nv, self.iq), &self.kinds, places < all)?; }
        }
        // Of an expert that stays on the SSD, what lies apart is needed all the same: it is read once, into a spare place.
        let miss: Vec<usize> = (0..MOE * EXPERTS).filter(|&e| skip[e] && self.store.apart.get(e / EXPERTS).is_some_and(|a| a.1 > 0)).collect();
        if !miss.is_empty() {
            let (next, err) = (std::sync::atomic::AtomicUsize::new(0), Mutex::new(None));
            let me = &*self;
            std::thread::scope(|sc| for _ in 0..threads {
                sc.spawn(|| {
                    let work = || -> Result<(), String> {
                        let (g, mut buf) = (me.source.as_ref().unwrap().twin()?, Aligned::new());
                        while let Some(&e) = miss.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                            me.store.begin(e, me.store.take(0).ok_or("no spare place in RAM")?.0, 3);
                            for which in 0..3 { me.load_part(&g, e, which, &mut buf, &Stream::nowhere())?; }
                            me.store.release(e);
                        }
                        Ok(())
                    };
                    if let Err(e) = work() { *err.lock().unwrap() = Some(e); }
                });
            });
            if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        }
        // what lies apart goes to VRAM, behind the shared expert's second matrix
        let s = self.s;
        let moes = self.blocks.iter().map(|b| &b.moe).chain(self.draft.iter().map(|d| &d.moe));
        for (q, &(p, each)) in moes.zip(&self.store.apart) { if each > 0 { s.copy_h2d(q.s2.w + (H * M / 32 * 34) as Ptr, p, each * EXPERTS); s.sync(); } }
        Ok(())
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        let j = Job::Experts { name: self.names[id / EXPERTS * 3 + which].clone(), b: id / EXPERTS, e0: id % EXPERTS, e1: id % EXPERTS + 1, which };
        run(g, &j, buf, std::ptr::null_mut(), s, &self.store, [0; 3], &Mutex::new(vec![]), (self.four, self.nv, self.iq), &self.kinds)
    }
    /// How many experts there are, the draft head's included.
    pub fn all(&self) -> usize { (MOE + self.draft.is_some() as usize) * EXPERTS }
}
impl Draft {
    fn load(g: &Gguf, threads: usize, (four, nv, iq): (bool, bool, bool), sort: Sort, kinds: &mut Vec<u8>) -> Result<(Draft, usize, Vec<Job>), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new(), halves: 0, exact: false, four, sort, nv, iq, kinds: std::mem::take(kinds) };
        let mut d = Draft {
            ne: l.floats(&n("nextn.enorm"), H)?, nh: l.floats(&n("nextn.hnorm"), WIDE)?, join: l.stack(&[(n("nextn.eh_proj"), H)], 2 * H)?,
            amix: l.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), true)?,
            // it looks back on a window of fixed length, so its indexer stays unused
            attn: Attn { layer: 0, idx: Mat::default(), proj: l.stack(&[(n("attn_q"), AH * 512), (n("attn_k"), 512), (n("attn_v"), 512)], H)?, out: l.stack(&[(n("attn_output"), H)], AH * 256)?, nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)?, niq: 0, nik: 0 },
            fmix: l.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), true)?, moe: l.moe(b)?,
            head_mix: l.mix(&n("nextn.hc_head_norm"), &n("nextn.hc_head_down"), &n("nextn.hc_head_up"), false)?,
        };
        l.experts(b)?;
        let (scales, later) = l.run(threads, std::ptr::null_mut(), std::ptr::null_mut())?;
        for m in [&mut d.amix.down, &mut d.amix.up, &mut d.fmix.down, &mut d.fmix.up, &mut d.head_mix.down, &mut d.head_mix.up, &mut d.moe.router, &mut d.moe.s1, &mut d.moe.s2] { if m.half() { m.scale = scales[m.scale as usize]; } }
        *kinds = l.kinds;
        Ok((d, l.v.total, later))
    }
}
impl Loader<'_> {
    fn moe(&mut self, b: usize) -> Result<Moe, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let kind = if self.four || self.iq { self.kind(b)? } else { 0 };
        let apart = if self.four { EXPERTS * kq::apart(kind as usize) } else { 0 };
        Ok(Moe {
            router: self.half(&[(n("ffn_gate_inp"), EXPERTS, Order::Plain)], H)?, gate: self.floats(&n("ffn_gate_inp_shexp"), H)?,
            s1: self.pair(&n("ffn_gate_shexp"), &n("ffn_up_shexp"))?, s2: if self.four || self.nv || self.iq { self.stack_and(&[(n("ffn_down_shexp"), H)], M, apart)? } else { self.half(&[(n("ffn_down_shexp"), H, Order::Plain)], M)? },
            kind: if self.four { self.sort.number(kind as usize) } else { kind as i32 },
        })
    }
    /// Which of kq::KINDS the experts of block `b` are; with i-quants, their iq::kind.
    fn kind(&self, b: usize) -> Result<u8, String> {
        if self.iq {
            let t = |t: &str| self.g.tensor(&format!("blk.{b}.ffn_{t}_exps.weight"));
            let (g, u, d) = (t("gate")?, t("up")?, t("down")?);
            // gate and up are one matrix here
            if form(g) != form(u) { return Err(format!("block {b}: the experts' gate and up are of types {} and {}, whose indices are read differently", g.ty, u.ty)); }
            return Ok(iq::kind(form(g), form(d)));
        }
        let ty = |t: &str| self.g.tensor(&format!("blk.{b}.ffn_{t}_exps.weight")).map(|t| t.ty);
        let (g, u, d) = (ty("gate")?, ty("up")?, ty("down")?);
        if NEXT {
            if b == BLOCKS && ([g, u, d] == [gguf::Q8_0; 3] || [g, u, d] == [gguf::Q4_0; 3]) { return Ok(kq::NEXT as u8); } // see `run`: rounded into this kind
            return Sort::Next.find(g, d).filter(|_| g == u).map(|k| k as u8).ok_or_else(|| format!("block {b}: experts of types {g}, {u}, {d}. Of this model only UD-Q4_K_XL is supported"));
        }
        // a draft head in a file of its own may be of the other sort
        let sort = if self.sort == Sort::Four && b == BLOCKS && g == gguf::Q4_K && d == gguf::Q4_K { Sort::Three } else { self.sort };
        sort.find(g, d).filter(|_| g == u).map(|k| k as u8)
            .ok_or_else(|| format!("block {b}: experts of types {g}, {u}, {d}. Of the 3- and 4-bit files only UD-Q3_K_XL, UD-Q4_K_XL and those with experts in Q4_K, Q6_K and Q8_0 are supported, with gate and up of the same type"))
    }
    fn experts(&mut self, b: usize) -> Result<(), String> {
        let kind = if self.four || self.iq { self.kind(b)? } else { 0 };
        self.kinds.push(kind);
        for (which, t) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
            let name = format!("blk.{b}.{t}.weight");
            let x = self.g.tensor(&name)?;
            if self.iq {
                // the draft head may be that of a file of another kind: `run` rounds its experts
                let dims = if which < 2 { [H, M, EXPERTS] } else { [M, H, EXPERTS] };
                if !(iq::form(x.ty).is_some() || b == BLOCKS && (x.ty == gguf::Q8_0 || is_k(x))) || x.dims != dims { return Err(format!("{name}: expected experts in i-quants {dims:?}, found type {} {:?}", x.ty, x.dims)); }
            } else if self.nv {
                // the draft head may be that of a file of another kind: `run` rounds its experts to NVFP4
                let dims = if which < 2 { [H, M, EXPERTS] } else { [M, H, EXPERTS] };
                if !(x.ty == gguf::NVFP4 || b == BLOCKS && (x.ty == gguf::Q8_0 || is_k(x))) || x.dims != dims { return Err(format!("{name}: expected NVFP4 experts {dims:?}, found type {} {:?}", x.ty, x.dims)); }
                let scale = name.replace(".weight", ".scale");
                if x.ty == gguf::NVFP4 && self.g.tensor(&scale)?.count() != EXPERTS { return Err(format!("{scale}: expected one factor per expert")); }
            } else if !self.four && x.ty != gguf::Q8_0 || x.count() != H * M * EXPERTS { return Err(format!("{name}: expected Q8_0 experts")); }
            for e0 in (0..EXPERTS).step_by(8) { self.jobs.push(Job::Experts { name: name.clone(), b, e0, e1: e0 + 8, which }); }
        }
        Ok(())
    }
    /// The shared expert's gate and up, laid out like a routed expert's.
    fn pair(&mut self, gate: &str, up: &str) -> Result<Mat, String> {
        if self.four || self.nv || self.iq {
            for name in [gate, up] { let t = self.g.tensor(name)?; if !self.eight(t) || t.dims != [H, M] { return Err(format!("{name}: expected Q8_0 {H} x {M}, found type {} {:?}", t.ty, t.dims)); } }
            let w = self.v.get(2 * M * H / 32 * 34);
            let to = Mat { w, s: w + (2 * M * H) as Ptr, k: H, n: 2 * M, scale: 1.0, k6: false, kq: 0 };
            self.jobs.push(Job::Pair { gate: gate.into(), up: up.into(), to });
            return Ok(to);
        }
        self.half(&[(gate.into(), M, Order::Pair(0)), (up.into(), M, Order::Pair(1))], H)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ple_types_by_build() {
        for (four, nv, native, native_kind) in [(true, false, gguf::IQ4_NL, PleKind::Native), (false, false, gguf::Q8_0, PleKind::Native), (false, true, gguf::F8, PleKind::Native)] {
            assert_eq!(ple_ty_ok(native, four, nv).unwrap(), native_kind);
            assert_eq!(ple_ty_ok(gguf::Q8_0, four, nv).unwrap(), if native == gguf::Q8_0 { PleKind::Native } else { PleKind::Q8 });
            assert_eq!(ple_ty_ok(gguf::BF16, four, nv).unwrap(), PleKind::Bf16);
            for bad in [7u32, gguf::F16, gguf::F32, gguf::Q4_K, gguf::NVFP4] {
                let e = ple_ty_ok(bad, four, nv).unwrap_err();
                assert!(e.contains("allowed types") && e.contains("Q8_0") && e.contains("BF16"), "{e}");
            }
        }
    }

    #[test]
    fn ple_table_bytes() {
        let t = |ty| gguf::Tensor { name: "per_layer_token_embd.weight".into(), ty, dims: vec![PLE_W, PLE_ROWS], file: 0, off: 0 };
        let row = |ty| t(ty).bytes_of(PLE_W);
        if NEXT { assert_eq!((row(gguf::IQ4_NL), t(gguf::IQ4_NL).bytes_of(PLE_W * PLE_ROWS)), (90, 28_800_138_240)); return; }
        assert_eq!((row(gguf::F8), row(gguf::IQ4_NL), row(gguf::Q8_0), row(gguf::BF16)), (128, 72, 136, 256));
        let total = |ty| { let t = t(ty); t.bytes_of(t.count()) };
        assert_eq!((total(gguf::F8), total(gguf::IQ4_NL), total(gguf::Q8_0), total(gguf::BF16)), (20_480_458_752, 11_520_258_048, 21_760_487_424, 40_960_917_504));
    }
}

