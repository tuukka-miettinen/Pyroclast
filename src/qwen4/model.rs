// Loading Qwen4 35B-A3B: dense weights to VRAM, all 10240 experts and the n-gram table to page-locked RAM.
// Files with NVFP4 experts (made for the Ember engine) have them as in nv.rs, the n-gram table in FP8, and some dense weights apart or as bf16.
use super::experts::{self, pair_row, place, M, S1, W1, W2};
use super::{kq, maths, nv};
use crate::gguf::{self, f16_to_f32, Aligned, Gguf, Tensor};
use crate::hip::{self, Ptr, Stream};
use crate::mem::{self, gpu_host};
use crate::store::Store;
pub use crate::mem::Vram;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub const BLOCKS: usize = 40;
pub const H: usize = 2048;
pub const WIDE: usize = 4 * H; // the four residual streams
pub const VOCAB: usize = 248320;
pub const EXPERTS: usize = 256;
pub const MOE: usize = 40;
pub const ATTN: usize = 10; // attention layers: blocks 3, 7, .. 39; the others are linear attention
pub const GDIM: usize = 12352;
pub const ADIM: usize = 9856;
const PLE_ROWS: usize = 160003584;

/// A matrix in VRAM. Q8: int8 [n][k], then one f16 scale per 32 columns. Else f16 [n][k], to be multiplied by `scale`.
/// k6: the output head of a 4-bit file, see kq.rs.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize, pub scale: f32, pub k6: bool }
impl Mat {
    pub fn q8(&self) -> bool { self.s != 0 }
    pub fn bytes(&self) -> usize { if self.k6 { kq::size(gguf::Q6_K, self.n * self.k) } else if self.q8() { self.n * self.k / 32 * 34 } else { self.n * self.k * 2 } }
}
/// What turns the four streams into one vector: norm weights [8192], the rows that set how much of the result goes back into each
/// stream (f32 [4][8192]), a squeeze to 256 numbers, and the gates made from them [8192][256].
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
pub struct Moe { pub router: Mat, pub gate: Ptr, pub s1: Mat, pub s2: Mat, /// index into kq::KINDS
    pub kind: i32 }
pub struct Block { pub amix: Mix, pub mixer: Mixer, pub fmix: Mix, pub moe: Moe }
#[derive(Clone, Copy, Default)]
pub struct Ple { pub kv: Mat, pub nk: Ptr, pub nq: Ptr, pub nc: Ptr, pub conv: Ptr, /// the n-gram table, as the GPU addresses it
    pub table: Ptr, /// what an FP8 table's values are multiplied by
    pub scale: f32 }

pub struct Model {
    pub blocks: Vec<Block>,
    pub ple: Ple,
    pub head_mix: Mix,
    pub head: Mat,
    pub rot: Ptr,             // rotations by 0..1023 positions, then by 0..1023 times 1024, 32 pairs of cos and sin each
    pub store: Store,         // the experts in RAM, by block * 256 + e
    later: [Vec<Job>; 2],     // what loads them, for the model and for the draft head
    pub host: usize,          // bytes of RAM the rest takes
    pub four: bool,           // a 4-bit file: experts as in kq.rs, shared experts and most dense weights 8 bits, tables 4
    pub nv: bool,             // experts in NVFP4 as in nv.rs, shared experts 8 bits, the n-gram table FP8
    pub kinds: Vec<u8>,       // of such experts, by block: index into kq::KINDS; 0 in an 8-bit file
    pub embed_dev: Ptr,       // page-locked rows as in the file, 64 blocks each, as the GPU addresses them
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
    pub draft: Option<Draft>,
}
/// The draft head ("MTP"): one more attention + MoE block that guesses the next token from the model's four residual streams.
pub struct Draft { pub ne: Ptr, pub nh: Ptr, pub join: Mat, pub amix: Mix, pub attn: Attn, pub fmix: Mix, pub moe: Moe, pub head_mix: Mix }
unsafe impl Send for Model {}
unsafe impl Sync for Model {}
impl Model {
    pub fn code(&self) -> &'static [u8] { if self.nv { hip::gpu().qwen4n() } else if self.four { hip::gpu().qwen4k() } else { hip::gpu().qwen4() } }
    /// Bytes per expert.
    pub fn slot(&self) -> usize { slot(self.four, self.nv) }
    /// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
    pub fn cost(&self) -> (f64, f64) { if self.nv { nv::COST } else if self.four { kq::COST } else { experts::COST } }
    /// Bytes of expert `id`, at most a slot.
    pub fn size(&self, id: usize) -> usize { if self.four { kq::used(self.kinds[id / EXPERTS] as usize) } else { self.slot() } }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
    pub fn weights(&self, id: usize) -> maths::E { maths::E { p: self.expert(id), kind: if self.nv { maths::NV } else if self.four { self.kinds[id / EXPERTS] as usize + 1 } else { 0 } } }
    /// What the eight experts of a token read in block `b`: first and second matrix.
    pub fn experts_bytes(&self, b: usize) -> (usize, usize) {
        if self.nv { return (8 * nv::size(nv::N1), 8 * nv::size(nv::N2)); }
        let (a, d) = if self.four { kq::KINDS[self.kinds[b] as usize] } else { return (8 * (W1 + S1), 8 * (W2 + W2 / 16)) };
        (8 * kq::size(a, kq::N1), 8 * kq::size(d, kq::N2))
    }
    pub fn moe_blocks(&self) -> Vec<usize> { (0..BLOCKS).collect() }
}

fn slot(four: bool, nv: bool) -> usize { if nv { nv::SLOT } else if four { kq::SLOT } else { experts::SLOT } }
fn is_k(t: &Tensor) -> bool { matches!(t.ty, gguf::Q4_K | gguf::Q5_K | gguf::Q6_K) }
/// Values of a tensor in a K format as Q8_0 blocks: rounds, so only for the draft head, whose guesses are all checked.
fn as_q8(t: &Tensor, d: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(d.len() * 2);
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
    /// bf16 tensors one under the other -> an f16 matrix; its factor goes into `scales[id]`
    Half { parts: Vec<(String, usize)>, order: Vec<Order>, to: Ptr, k: usize, id: usize, exact: bool },
    /// experts e0..e1 of one block; which = 0 gate, 1 up, 2 down
    Experts { name: String, b: usize, e0: usize, e1: usize, which: usize },
    /// bytes of a Q8_0 tensor as they are in the file, for tables in RAM
    Table { name: &'static str, from: usize, rows: usize, to: usize },
}

/// `exact`: refuse weights that f16 cannot hold. Only the draft head, whose guesses are all checked, may round.
struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream, halves: usize, exact: bool, four: bool, nv: bool, kinds: Vec<u8> }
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
    fn eight(&self, t: &Tensor) -> bool { t.ty == gguf::Q8_0 || !self.exact && is_k(t) }
    /// Tensors one under the other, 8 bits if the file has them so, else f16.
    fn dense(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> {
        if self.eight(self.g.tensor(&parts[0].0)?) { self.stack(parts, k) } else { self.half(&parts.iter().map(|p| (p.0.clone(), p.1, Order::Plain)).collect::<Vec<_>>(), k) }
    }
    fn q8(&mut self, name: &str, k: usize, n: usize, rows: usize, order: Order) -> Result<Mat, String> {
        let t = self.g.tensor(name)?;
        if !self.eight(t) || t.dims != [k, n] { return Err(format!("{name}: expected Q8_0 {k} x {n}, found type {} {:?}", t.ty, t.dims)); }
        let w = self.v.get(rows * k / 32 * 34);
        let m = Mat { w, s: w + (rows * k) as Ptr, k, n: rows, scale: 1.0, k6: false };
        let step = if let Order::Plain = order { (8 << 20) / k } else { rows };
        for from in (0..rows).step_by(step) { self.jobs.push(Job::Q8 { name: name.into(), from, rows: step.min(rows - from), to: m, at: 0, order }); }
        Ok(m)
    }
    /// Q8_0 tensors one under the other.
    fn stack(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let w = self.v.get(n * k / 32 * 34);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n, scale: 1.0, k6: false };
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
        Ok(Mat { w, s: 0, k, n, scale: (self.halves - 1) as f32, k6: false })
    }
    /// `down`: with `inject`, the squeeze and under it the four rows that say how much of a result each stream takes. Files made
    /// from the original weights have the two apart ("x_down_inject" is then "x_down" and "x_inject"), and as bf16.
    fn mix(&mut self, norm: &str, down: &str, up: &str, inject: bool) -> Result<Mix, String> {
        let apart = inject && self.g.tensor(down).is_err();
        let (own, rows) = (down.replace("_down_inject", "_down"), down.replace("_down_inject", "_inject"));
        let down = if apart { own.as_str() } else { down };
        let n = if inject && !apart { 260 } else { 256 };
        let d = if self.eight(self.g.tensor(down)?) { self.q8(down, WIDE, n, 256, Order::Plain)? } else { self.half(&[(down.into(), 256, Order::Plain)], WIDE)? };
        let inj = if apart {
            let v = self.g.floats(&rows)?;
            if v.len() != 4 * WIDE { return Err(format!("{rows}: expected {} values, found {}", 4 * WIDE, v.len())); }
            self.dev(&v)
        } else if inject {
            let mut b = Aligned::new();
            let t = self.g.tensor(down)?;
            let raw = self.g.read(t, 256 * WIDE, 4 * WIDE, &mut b)?;
            let raw = &if t.ty == gguf::Q8_0 { raw.to_vec() } else { as_q8(t, raw) };
            let v: Vec<f32> = raw.chunks_exact(34).flat_map(|c| { let s = f16_to_f32(u16::from_le_bytes([c[0], c[1]])); c[2..].iter().map(move |&q| q as i8 as f32 * s) }).collect();
            self.dev(&v)
        } else { 0 };
        let u = if !self.eight(self.g.tensor(up)?) { self.half(&[(up.into(), WIDE, Order::Streams)], 256)? } else { self.q8(up, 256, WIDE, WIDE, Order::Streams)? };
        Ok(Mix { norm: self.floats(norm, WIDE)?, inject: inj, down: d, up: u })
    }
    /// Reads everything that was planned but the experts, whose jobs it returns, with the factors.
    fn run(&mut self, threads: usize, embed: *mut u8, ple: *mut u8) -> Result<(Vec<f32>, Vec<Job>), String> {
        let (later, now) = std::mem::take(&mut self.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        Ok((run_all(self.g, now, threads, &Store::none(), [embed, ple], self.halves, self.four, self.nv, &self.kinds, false)?, later))
    }
}
/// Runs the jobs in file order, so the drive sees long sequential runs. Returns the factors.
#[allow(clippy::too_many_arguments)]
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, [embed, ple]: [*mut u8; 2], halves: usize, four: bool, nv: bool, kinds: &[u8], together: bool) -> Result<Vec<f32>, String> {
    // expert by expert if they need a place only until they are whole
    if together { jobs.sort_by_key(|j| if let Job::Experts { b, e0, which, .. } = j { (*b, *e0, *which) } else { (0, 0, 0) }); } else { jobs.sort_by_key(|j| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), *from), Job::Pair { gate, .. } => (gate.as_str(), 0), Job::Head { name, from, .. } => (*name, *from), Job::Half { parts, .. } => (parts[0].0.as_str(), 0), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Table { name, from, .. } => (*name, *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) }); }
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
                    if let Err(e) = run(g, j, &mut buf, stage, &s, store, host, &scales, four, nv, kinds) { *err.lock().unwrap() = Some(e); break; }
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
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, host: [usize; 3], scales: &Mutex<Vec<f32>>, four: bool, nv: bool, kinds: &[u8]) -> Result<(), String> {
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
                let (k, at, all) = if *which < 2 { (H, kq::up_at(kinds[*b] as usize), kq::N1) } else { (M, 0, kq::N2) };
                for (i, x) in d.chunks_exact(t.bytes_of(256)).enumerate() {
                    let (e, r, c) = (e0 + i * 256 / n, i * 256 % n / k, i * 256 % k / 32);
                    let q = if *which < 2 { pair_row(*which, r) } else { r };
                    let to = unsafe { kq::parts(store.load_to(b * EXPERTS + e).add(at), all) };
                    unsafe { kq::store(t.ty, &kq::read(t.ty, x), to, q * (k / 256) + c / 8, |j| place(q, c + j, k / 32)) };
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
                store.loaded(b * EXPERTS + e, slot(four, false), stage, s);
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
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize) -> Result<Model, String> {
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"qwen4exp" => {}
            a => return Err(format!("not a Qwen4 file: {a:?}")),
        }
        for (k, want) in [("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", 8)] {
            if g.int(&format!("qwen4exp.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("qwen4exp.{k} is not {want}: only Qwen4 35B-A3B is supported")); }
        }
        let nv = g.tensor("blk.0.ffn_gate_exps.weight")?.ty == gguf::NVFP4;
        let four = !nv && g.tensor("blk.0.ffn_gate_exps.weight")?.ty != gguf::Q8_0;
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new(), halves: 0, exact: true, four, nv, kinds: vec![] };
        let mut blocks = vec![];
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let amix = l.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), true)?;
            let mixer = if b % 4 == 3 {
                let (main, idx) = ([(n("attn_q"), 8192), (n("attn_k"), 512), (n("attn_v"), 512)], [(n("indexer.q_proj"), 512), (n("indexer.k_proj"), 128)]);
                let (proj, idx) = if four || nv { (l.stack(&main, H)?, l.dense(&idx, H)?) } else { (l.dense(&[&main[..], &idx[..]].concat(), H)?, Mat::default()) };
                Mixer::Attn(Attn {
                    layer: b / 4, proj, idx, out: l.dense(&[(n("attn_output"), H)], 4096)?,
                    nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)?, niq: l.floats(&n("indexer.q_norm"), 128)?, nik: l.floats(&n("indexer.k_norm"), 128)?,
                })
            } else {
                let (main, ba) = ((n("attn_qkv_gate"), 12288), n("ssm_beta_alpha"));
                // files made from the original weights have the four parts apart, beta and alpha as bf16
                let (proj, ba) = if g.tensor(&main.0).is_err() { (l.dense(&[(n("attn_qkv"), 8192), (n("attn_gate"), 4096)], H)?, l.half(&[(n("ssm_beta"), 32, Order::Plain), (n("ssm_alpha"), 32, Order::Plain)], H)?) }
                    else if four { (l.stack(&[main, (ba, 64)], H)?, Mat::default()) } else { (l.dense(&[main], H)?, l.q8(&ba, H, 64, 64, Order::Plain)?) };
                Mixer::Gdn(Gdn {
                    proj, ba, out: l.dense(&[(n("ssm_out"), H)], 4096)?,
                    conv: l.floats(&n("ssm_conv1d"), 4 * 8192)?, a: l.floats(&format!("blk.{b}.ssm_a"), 32)?, dt: l.floats(&format!("blk.{b}.ssm_dt.bias"), 32)?, norm: l.floats(&n("ssm_norm"), 128)?,
                })
            };
            let fmix = l.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), true)?;
            let moe = l.moe(b)?;
            l.experts(b)?;
            blocks.push(Block { amix, mixer, fmix, moe });
        }
        let n = |s: &str| format!("blk.1.{s}.weight");
        let mut ple = Ple {
            kv: l.half(&[(n("ple_key"), WIDE, Order::Plain), (n("ple_value"), H, Order::Plain)], H)?, nk: l.floats(&n("ple_norm_key"), WIDE)?, nq: l.floats(&n("ple_norm_query"), WIDE)?, nc: l.floats(&n("ple_norm_conv"), WIDE)?,
            conv: l.floats(&n("ple_conv1d"), 4 * WIDE)?, table: 0, scale: 0.0,
        };
        if nv { ple.scale = *g.floats("per_layer_token_embd.scale")?.first().ok_or("per_layer_token_embd.scale is empty")?; }
        let mut head_mix = l.mix("output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", false)?;
        let head = if g.tensor("output.weight")?.ty == gguf::Q6_K && g.tensor("output.weight")?.dims == [H, VOCAB] {
            let w = l.v.get(kq::size(gguf::Q6_K, H * VOCAB));
            for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Head { name: "output.weight", from, rows: 4096.min(VOCAB - from), to: w }); }
            Mat { w, s: 0, k: H, n: VOCAB, scale: 1.0, k6: true }
        } else { l.q8("output.weight", H, VOCAB, VOCAB, Order::Plain)? };
        let turn = |p: usize| (0..32).flat_map(move |i| { let a = p as f64 * 1e7f64.powf(-(i as f64) / 32.0); [a.cos() as f32, a.sin() as f32] });
        let rot: Vec<f32> = (0..1024).flat_map(turn).chain((0..1024).flat_map(|p| turn(p * 1024))).collect();
        let rot = l.dev(&rot);
        let block = if four { 18 } else { 34 };
        for (name, k, n, step, to) in [("token_embd.weight", H, VOCAB, 4096, 1), ("per_layer_token_embd.weight", 128, PLE_ROWS, 65536, 2)] {
            let t = g.tensor(name)?;
            let ty = if nv && to == 2 { gguf::F8 } else if four { gguf::IQ4_NL } else { gguf::Q8_0 };
            if t.ty != ty || t.dims != [k, n] { return Err(format!("{name}: expected type {ty}, {k} x {n}, found type {} {:?}", t.ty, t.dims)); }
            for from in (0..n).step_by(step) { l.jobs.push(Job::Table { name, from, rows: step.min(n - from), to }); }
        }
        let t = std::time::Instant::now();
        let (n, table) = ((VOCAB * H / 32 * block).next_multiple_of(4096), (if nv { PLE_ROWS * 128 } else { PLE_ROWS * 128 / 32 * block }).next_multiple_of(4096));
        let (embed, embed_dev) = gpu_host(n)?;
        let (grams, grams_dev) = gpu_host(table)?;
        mem::told(n + table, 0, t);
        let (scales, main) = l.run(threads, embed, grams)?;
        let mut later = [main, vec![]];
        let fix = |m: &mut Mat| if m.w != 0 && !m.q8() { m.scale = scales[m.scale as usize]; };
        let mut vram = l.v.total;
        let mut kinds = std::mem::take(&mut l.kinds);
        let draft = match draft { None => None, Some(g) => { let (d, n, jobs) = Draft::load(g, threads, four, nv, &mut kinds)?; vram += n; later[1] = jobs; Some(d) } };
        for b in &mut blocks {
            for m in [&mut b.amix.down, &mut b.amix.up, &mut b.fmix.down, &mut b.fmix.up, &mut b.moe.router, &mut b.moe.s1, &mut b.moe.s2] { fix(m); }
            match &mut b.mixer { Mixer::Gdn(g) => { fix(&mut g.proj); fix(&mut g.ba); fix(&mut g.out); } Mixer::Attn(a) => { fix(&mut a.proj); fix(&mut a.idx); fix(&mut a.out); } }
        }
        fix(&mut ple.kv);
        fix(&mut head_mix.down);
        fix(&mut head_mix.up);
        ple.table = grams_dev;
        let eps = match g.meta.get("qwen4exp.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Model { blocks, ple, head_mix, head, rot, store: Store::none(), later, host: n + table, four, nv, kinds, embed_dev, eps, ctx: (g.int("qwen4exp.context_length").unwrap_or(1 << 20) as usize).min(1 << 20), vram, draft })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    pub fn load_experts(&mut self, g: &Gguf, draft: Option<&Gguf>, threads: usize, places: usize, direct: Vec<Ptr>) -> Result<(), String> {
        let (t, all, size) = (std::time::Instant::now(), direct.len(), self.slot());
        self.store = Store::new(size, places, if places < all { 64 } else { EXPERTS }, 3, direct)?;
        mem::told(self.store.locked * size, self.store.places - self.store.locked, t);
        let [main, more] = std::mem::take(&mut self.later);
        for (g, jobs) in [(Some(g), main), (draft, more)] {
            if let Some(g) = g { run_all(g, jobs, threads, &self.store, [std::ptr::null_mut(); 2], 0, self.four, self.nv, &self.kinds, places < all)?; }
        }
        Ok(())
    }
    /// How many experts there are, the draft head's included.
    pub fn all(&self) -> usize { (MOE + self.draft.is_some() as usize) * EXPERTS }
}
impl Draft {
    fn load(g: &Gguf, threads: usize, four: bool, nv: bool, kinds: &mut Vec<u8>) -> Result<(Draft, usize, Vec<Job>), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new(), halves: 0, exact: false, four, nv, kinds: std::mem::take(kinds) };
        let mut d = Draft {
            ne: l.floats(&n("nextn.enorm"), H)?, nh: l.floats(&n("nextn.hnorm"), WIDE)?, join: l.stack(&[(n("nextn.eh_proj"), H)], 2 * H)?,
            amix: l.mix(&n("hc_attn_norm"), &n("hc_attn_down_inject"), &n("hc_attn_up"), true)?,
            // it looks back on a window of fixed length, so its indexer stays unused
            attn: Attn { layer: 0, idx: Mat::default(), proj: l.stack(&[(n("attn_q"), 8192), (n("attn_k"), 512), (n("attn_v"), 512)], H)?, out: l.stack(&[(n("attn_output"), H)], 2 * H)?, nq: l.floats(&n("attn_q_norm"), 256)?, nk: l.floats(&n("attn_k_norm"), 256)?, niq: 0, nik: 0 },
            fmix: l.mix(&n("hc_ffn_norm"), &n("hc_ffn_down_inject"), &n("hc_ffn_up"), true)?, moe: l.moe(b)?,
            head_mix: l.mix(&n("nextn.hc_head_norm"), &n("nextn.hc_head_down"), &n("nextn.hc_head_up"), false)?,
        };
        l.experts(b)?;
        let (scales, later) = l.run(threads, std::ptr::null_mut(), std::ptr::null_mut())?;
        for m in [&mut d.amix.down, &mut d.amix.up, &mut d.fmix.down, &mut d.fmix.up, &mut d.head_mix.down, &mut d.head_mix.up, &mut d.moe.router, &mut d.moe.s1, &mut d.moe.s2] { if !m.q8() { m.scale = scales[m.scale as usize]; } }
        *kinds = l.kinds;
        Ok((d, l.v.total, later))
    }
}
impl Loader<'_> {
    fn moe(&mut self, b: usize) -> Result<Moe, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        Ok(Moe {
            router: self.half(&[(n("ffn_gate_inp"), EXPERTS, Order::Plain)], H)?, gate: self.floats(&n("ffn_gate_inp_shexp"), H)?,
            s1: self.pair(&n("ffn_gate_shexp"), &n("ffn_up_shexp"))?, s2: if self.four || self.nv { self.stack(&[(n("ffn_down_shexp"), H)], M)? } else { self.half(&[(n("ffn_down_shexp"), H, Order::Plain)], M)? },
            kind: if self.four { self.kind(b)? as i32 } else { 0 },
        })
    }
    /// Which of kq::KINDS the experts of block `b` are.
    fn kind(&self, b: usize) -> Result<u8, String> {
        let ty = |t: &str| self.g.tensor(&format!("blk.{b}.ffn_{t}_exps.weight")).map(|t| t.ty);
        let (g, u, d) = (ty("gate")?, ty("up")?, ty("down")?);
        kq::KINDS.iter().position(|k| (g, u, d) == (k.0, k.0, k.1)).map(|k| k as u8).ok_or_else(|| format!("block {b}: experts of types {g}, {u}, {d}. Of the 4-bit files only UD-Q4_K_XL is supported"))
    }
    fn experts(&mut self, b: usize) -> Result<(), String> {
        let kind = if self.four { self.kind(b)? } else { 0 };
        self.kinds.push(kind);
        for (which, t) in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
            let name = format!("blk.{b}.{t}.weight");
            let x = self.g.tensor(&name)?;
            if self.nv {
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
        if self.four || self.nv {
            for name in [gate, up] { let t = self.g.tensor(name)?; if !self.eight(t) || t.dims != [H, M] { return Err(format!("{name}: expected Q8_0 {H} x {M}, found type {} {:?}", t.ty, t.dims)); } }
            let w = self.v.get(2 * M * H / 32 * 34);
            let to = Mat { w, s: w + (2 * M * H) as Ptr, k: H, n: 2 * M, scale: 1.0, k6: false };
            self.jobs.push(Job::Pair { gate: gate.into(), up: up.into(), to });
            return Ok(to);
        }
        self.half(&[(gate.into(), M, Order::Pair(0)), (up.into(), M, Order::Pair(1))], H)
    }
}

