// Loading NemoChonk: dense weights to VRAM, all 14336 experts to page-locked RAM, and the plan of the 40 blocks.
use super::experts::{pack2, PIECES, SLOT, W_NIB, W_SCL};
use crate::gguf::{self, f32_to_f16, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream};
pub use crate::mem::Vram;
use crate::mem::{self, gpu_host};
use super::{any as mix, iq};
use crate::muse::mixed;
use crate::qwen4::{any, kq};
use crate::store::{Sizes, Store};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub const BLOCKS: usize = 40;
pub const H: usize = 3072;
pub const VOCAB: usize = 262144;
pub const EXPERTS: usize = 512;
pub const MOE: usize = 28;
pub const DSA: [usize; 8] = [3, 7, 12, 17, 22, 27, 32, 36];
const NO_FFN: [usize; 8] = [2, 6, 11, 16, 21, 26, 31, 35];
const DENSE: [usize; 4] = [0, 1, 38, 39];
pub const GDIM: usize = 18528;
/// For every expert, layer by layer: 255 times the root of the share of words that choose it, counted in 50 answers about many things in
/// twelve languages. So that the busy ones are in VRAM before the first word.
static USAGE: &[u8; MOE * EXPERTS] = include_bytes!("usage.bin");
/// The keep16 cut: some quants (unsloth's) keep tensors this small at F32; mat() converts them instead of refusing.
const KEEP16: usize = 65_536;

/// A Q8 matrix in VRAM: int8 [n][k], then one f16 scale per 32 columns. In a file with other formats (`Model::any`) the two say where the
/// matrix' parts are and in which formats, see `Parts::mat`. In a file with i-quants (`Model::iq`) they are that only where bit 62 of `s` is set.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize }
const FEW_BITS: Ptr = 1 << 62; // see `Mat`
impl Mat { pub fn bytes(&self) -> usize { self.n * self.k / 32 * 34 } }

/// AnyParts in kernels/anyn.h: the tensors of a file that are one matrix here, each in its own format.
#[repr(C)] #[derive(Clone, Copy, Default)] pub struct Part { pub w: Ptr, pub from: i32, pub rows: i32, pub ty: i32, pub pad: i32 }
#[repr(C)] #[derive(Clone, Copy, Default)] pub struct Parts { pub p: [Part; 6], pub n: i32, pub pad: i32 }
impl Parts {
    /// Bytes of a part: Q8_0 lies as in a `Mat` of its own, the others as in kq.rs or, with 16 bits per number, as in the file.
    pub fn size(ty: u32, n: usize) -> usize { if ty == gguf::Q8_0 { n / 32 * 34 } else { any::size(ty, n) } }
    /// `w` and `s` of the matrix: its only part, or where `list` puts the list of them.
    pub fn mat(&self, k: usize, n: usize, list: impl FnOnce(&[u8]) -> Ptr) -> Mat {
        let p = self.p[0];
        if self.n == 1 && p.from == 0 { return Mat { w: p.w, s: 1 << 63 | (p.rows as Ptr) << 8 | p.ty as Ptr, k, n }; }
        Mat { w: 0, s: list(unsafe { std::slice::from_raw_parts(self as *const Parts as *const u8, std::mem::size_of::<Parts>()) }), k, n }
    }
}

impl Parts {
    /// The same for the kernels for i-quants.
    pub fn few(&self, k: usize, n: usize, list: impl FnOnce(&[u8]) -> Ptr) -> Mat { let m = self.mat(k, n, list); Mat { s: m.s | FEW_BITS, ..m } }
}

/// A normalized read of the three residual streams.
#[derive(Clone, Copy, Default)]
pub struct ReadOp { pub r: [f32; 3], pub norm: Ptr }
/// An update of the three residual streams.
#[derive(Clone, Copy, Default)]
pub struct WriteOp { pub wr: [f32; 3], pub rt: [f32; 3] }

#[derive(Clone, Copy, Default)]
pub struct Gdp { pub proj: Mat, pub out: Mat, pub conv: Ptr, pub a: Ptr, pub dt: Ptr, pub norm: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Attn { pub layer: usize, pub proj: Mat, pub qb: Mat, pub out: Mat, pub kw: Ptr, pub kb: Ptr, pub qw: Ptr, pub qb_b: Ptr }
#[derive(Clone, Copy, Default)]
pub struct Moe { pub mi: usize, pub gate: Ptr, pub bias: Ptr, pub down: Mat, pub up: Mat, pub s1: Mat, pub s2: Mat, pub norm: Ptr, pub read: ReadOp }

pub enum Mixer { Gdp(Gdp), Attn(Attn) }
pub enum Ffn { None, Dense(Mat, Mat), Moe(Moe) }
pub struct Block { pub mixer: Mixer, pub ffn: Ffn, pub aread: ReadOp, pub awrite: WriteOp, pub fread: ReadOp, pub fwrite: WriteOp }

/// The draft head ("MTP"): one more attention + MoE block that guesses the next token from the model's last hidden state.
pub struct Draft { pub e_norm: Ptr, pub h_norm: Ptr, pub join: Mat, pub attn_norm: Ptr, pub attn: Attn, pub ffn_norm: Ptr, pub moe: Moe, pub norm: Ptr,
    /// On cards with room for it: weights and scales of the output head's first `FEW` rows in MXFP4. Only for guesses, which the model checks: half the bits, twice
    /// the tokens in the same time.
    pub few: Option<(Ptr, Ptr)> }
/// Rows of the output head that the draft head looks at: the most common tokens. With 32,768 in 8 bits 52 guesses in 100 were right, with these 57.
pub const FEW: usize = 131072;
/// On smaller cards the draft head looks at so many rows of the output head itself. There the copy's 214 MB are worth more as places for
/// experts: with 16 GB (simulated) it wrote 142 instead of 146 tok/s.
pub const SHORT: usize = 32768;

pub struct Model {
    pub flash: Option<super::engine::Flash>,
    pub draft: Option<Draft>,
    pub blocks: Vec<Block>,
    pub head: Mat,
    pub head_read: ReadOp,
    pub store: Store,         // the experts in RAM, by mi * 512 + e
    names: Vec<String>,       // of the experts' tensors, by block and part: for those that stay on the SSD
    pub source: Option<Gguf>, // the model file, if there are any
    later: [Vec<Job>; 2],     // what loads them, for the model and for the draft head
    pub host: usize,          // bytes of RAM the rest takes
    pub embed_dev: Ptr,       // page-locked Q8_0 rows, 96 x 34 bytes each, as the GPU addresses them
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
    /// matrices and words are in the file's formats, whatever they are
    pub any: bool,
    /// its experts are i-quants, so other kernels read it (kernels/iqn.h); `any` is set as well
    pub iq: bool,
    /// then: of each layer's experts, the draft head's last, their kind in any.rs or iq.rs; and the sizes of their places
    pub kinds: Vec<u16>,
    classes: (Vec<u8>, Sizes),
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

enum Job {
    /// rows of a Q8_0 tensor -> rows of a device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat, at: usize },
    /// experts e0..e1 of one layer; which = 0 for W1, 1 for W2
    /// `kind`: see any.rs and iq.rs; 0 in files whose experts are all MXFP4
    Experts { name: String, mi: usize, e0: usize, e1: usize, which: usize, kind: usize },
    Embed { from: usize, rows: usize },
    /// rows of a tensor -> rows from `at` on of a part of `n` rows that lies as in kq.rs, in format `ty`
    Rows { name: String, from: usize, rows: usize, to: Ptr, n: usize, at: usize, ty: u32 },
    /// the same for a part that lies as in muse/mixed.rs
    Few { name: String, from: usize, rows: usize, to: Ptr, n: usize },
    /// the words as a matrix that lies the same way
    Words { from: usize, rows: usize },
}
/// The format a matrix is held in, if files may have it so: nothing is rounded but F32, to 16 bits.
fn held(ty: u32) -> Option<u32> { match ty { gguf::F16 | gguf::F32 => Some(gguf::F16), gguf::BF16 => Some(ty), _ => any::fits(ty).then(|| any::held(ty)) } }

/// Whether files that fit the kernels for Q8_0 go through the others all the same, to compare the two: PYROCLAST_ANY=1, or mix, see `trial` in any.rs.
fn compare() -> bool { matches!(std::env::var("PYROCLAST_ANY").as_deref(), Ok("1" | "mix")) }

/// How a file is read: for the kernels that take MXFP4 and Q8_0 alone, for those for any common formats, or for those for i-quants.
#[derive(Clone, Copy, PartialEq)]
enum Way { Own, Any, Iq }
/// Formats of large matrices with 1 to 6 bits per weight, in blocks of 256.
fn few_bits(ty: u32) -> bool { mixed::ALL.contains(&ty) && ty != gguf::Q8_0 && ty != gguf::Q2_0 }
/// Those of them that the kernels for i-quants read (`iq_pick` in iqn.h); the others are rounded to 8 bits there.
fn kept(ty: u32) -> bool { few_bits(ty) && !matches!(ty, gguf::Q2_K | gguf::Q3_K | gguf::Q5_K | gguf::Q6_K) }

struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream, way: Way, /// matrices in 16 bits become Q8_0, as with `Way::Own`
    round: bool, kinds: Vec<u16> }
impl Loader<'_> {
    /// `dry`: only to find out whether the file fits: nothing but its header is read, and the graphics card is not touched.
    fn new(g: &Gguf, way: Way, round: bool, dry: bool) -> Loader<'_> {
        Loader { g, jobs: vec![], v: if dry { Vram::counting() } else { Vram::new() }, s: if dry { Stream::nowhere() } else { Stream::new() }, way, round, kinds: vec![] }
    }
    /// A small tensor's numbers; zeros if this only plans.
    fn numbers(&self, name: &str) -> Result<Vec<f32>, String> {
        if !self.v.dry { return self.g.floats(name); }
        let t = self.g.tensor(name)?;
        if matches!(t.ty, gguf::F32 | gguf::F16 | gguf::BF16) && t.count() <= 1 << 24 { Ok(vec![0.0; t.count()]) } else { Err(format!("{name}: expected floats, found type {} {:?}", t.ty, t.dims)) }
    }
    fn dev(&mut self, bytes: &[u8]) -> Ptr {
        let p = self.v.get(bytes.len());
        if self.v.dry { return p; }
        self.s.copy_h2d(p, bytes.as_ptr(), bytes.len());
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str) -> Result<Ptr, String> {
        let v = self.numbers(name)?;
        Ok(self.dev(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }))
    }
    /// Stacks Q8_0 tensors with the same number of columns into one matrix.
    /// Tensors the file keeps at BF16/F16, or at F32 and no bigger than KEEP16, convert here, so every row of a Mat is Q8_0 however it shipped.
    fn mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        if self.way == Way::Any { return self.any_mat(names, k); }
        let n: usize = names.iter().map(|x| x.1).sum();
        let w = self.v.get(n * k / 32 * 34);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n };
        let mut at = 0;
        for (name, rows) in names {
            if name.is_empty() { at += rows; continue; } // unused rows that only keep the layout
            let t = self.g.tensor(name)?;
            // The official MXFP4 file keeps its dense weights at BF16; other files may use F16 or F32.
            // Small F32 tensors convert synchronously here. BF16/F16 can far exceed KEEP16, so they convert in chunks via Job::Q8 (see run()).
            let convert = t.ty == gguf::F32 && t.count() <= KEEP16;
            let chunked = t.ty == gguf::Q8_0 || t.ty == gguf::BF16 || t.ty == gguf::F16 || self.way == Way::Iq && few_bits(t.ty) && k % 256 == 0;
            if t.dims[0] != k || t.count() != k * rows || (!convert && !chunked) {
                return Err(format!("{name}: expected Q8_0, BF16 or F16 (F32 up to KEEP16) {k} x {rows}, found type {} {:?}", t.ty, t.dims));
            }
            if convert && self.v.dry {
            } else if convert {
                let x = self.g.floats(name)?;
                let (q, d) = q8_0(&x);
                self.s.copy_h2d(m.w + (at * k) as Ptr, q.as_ptr(), q.len());
                self.s.copy_h2d(m.s + (at * k / 32 * 2) as Ptr, d.as_ptr(), d.len());
                self.s.sync();
            } else {
                let step = (8 << 20) / k;
                for from in (0..*rows).step_by(step) {
                    self.jobs.push(Job::Q8 { name: name.clone(), from, rows: step.min(rows - from), to: m, at: at + from });
                }
            }
            at += rows;
        }
        Ok(m)
    }
    /// The same in the file's formats: neighbours that have the same one are one part.
    fn any_mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let (mut all, mut i, mut from) = (Parts::default(), 0, 0);
        while i < names.len() {
            if names[i].0.is_empty() { from += names[i].1; i += 1; continue; } // unused rows that only keep the layout
            let ty = |i: usize| -> Result<u32, String> { let t = self.g.tensor(&names[i].0)?; held(t.ty).map(|t| if self.round && kq_floats(t) { gguf::Q8_0 } else { t }).ok_or_else(|| format!("{}: type {} is not supported", t.name, t.ty)) };
            let (first, mut j) = (ty(i)?, i + 1);
            while j < names.len() && !names[j].0.is_empty() && ty(j)? == first { j += 1; }
            let n: usize = names[i..j].iter().map(|x| x.1).sum();
            let w = self.v.get(Parts::size(first, n * k));
            all.p[all.n as usize] = Part { w, from: from as i32, rows: n as i32, ty: first as i32, pad: 0 };
            all.n += 1;
            let mut at = 0;
            for (name, rows) in &names[i..j] {
                let t = self.g.tensor(name)?;
                if t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected {k} x {rows}, found {:?}", t.dims)); }
                let step = (8 << 20) / k;
                for f in (0..*rows).step_by(step) {
                    let (name, r) = (name.clone(), step.min(rows - f));
                    self.jobs.push(if first == gguf::Q8_0 { Job::Q8 { name, from: f, rows: r, to: Mat { w, s: w + (n * k) as Ptr, k, n }, at: at + f } } else { Job::Rows { name, from: f, rows: r, to: w, n, at, ty: first } });
                }
                at += rows;
            }
            from += n;
            i = j;
        }
        Ok(all.mat(k, from, |list| self.dev(list)))
    }
    /// The same as `mat` for the matrices that the kernels for i-quants read in the formats of the file: parts in few bits stay as they are.
    fn few_mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let few = |g: &Gguf, name: &str| g.tensor(name).is_ok_and(|t| kept(t.ty));
        if self.way != Way::Iq || !names.iter().any(|x| few(self.g, &x.0)) { return self.mat(names, k); }
        let (mut all, mut i, mut from) = (Parts::default(), 0, 0);
        while i < names.len() {
            let (name, rows) = &names[i];
            let part = if few(self.g, name) {
                let t = self.g.tensor(name)?;
                if t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected {k} x {rows}, found {:?}", t.dims)); }
                let w = self.v.get(mixed::size(t.ty, k * rows));
                let step = (8 << 20) / k;
                for f in (0..*rows).step_by(step) { self.jobs.push(Job::Few { name: name.clone(), from: f, rows: step.min(rows - f), to: w, n: *rows }); }
                i += 1;
                Part { w, from: from as i32, rows: *rows as i32, ty: mixed::kernel_format(t.ty) as i32, pad: 0 }
            } else {                                       // neighbours in 8 bits are one part
                let end = (i..names.len()).find(|&i| few(self.g, &names[i].0)).unwrap_or(names.len());
                let m = self.mat(&names[i..end], k)?;
                i = end;
                Part { w: m.w, from: from as i32, rows: m.n as i32, ty: gguf::Q8_0 as i32, pad: 0 }
            };
            from += part.rows as usize;
            if from % 128 != 0 && i < names.len() { return Err(format!("{name}: {} rows before those of another format", part.rows)); }
            all.p[all.n as usize] = part;
            all.n += 1;
        }
        Ok(all.few(k, from, |list| self.dev(list)))
    }
    fn attn(&mut self, b: usize, layer: usize) -> Result<Attn, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let proj = self.mat(&[(n("attn_q"), 4096), (n("attn_k"), 256), (n("attn_v"), 256), (n("indexer.attn_k"), 128), (if b < BLOCKS { n("indexer.proj") } else { String::new() }, 4)], H)?;
        Ok(Attn {
            layer, proj, qb: self.mat(&[(n("indexer.attn_q_b"), 512)], H)?, out: self.mat(&[(n("attn_output"), H)], 4096)?,
            kw: self.floats(&n("indexer.k_norm"))?, kb: self.floats(&format!("blk.{b}.indexer.k_norm.bias"))?,
            qw: self.floats(&n("indexer.q_norm"))?, qb_b: self.floats(&format!("blk.{b}.indexer.q_norm.bias"))?,
        })
    }
    fn moe(&mut self, b: usize, mi: usize, streams: bool) -> Result<Moe, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        // gate = hi + lo / 4096 with both halves f16: the FP32 router weights to ~23 bits, usable by the matrix units
        let gate = self.numbers(&n("ffn_gate_inp"))?;
        let mut hl = vec![0u16; gate.len() * 2];
        for (i, &w) in gate.iter().enumerate() {
            hl[i] = f32_to_f16(w);
            hl[gate.len() + i] = f32_to_f16((w - gguf::f16_to_f32(hl[i])) * 4096.0);
        }
        let gate = self.dev(unsafe { std::slice::from_raw_parts(hl.as_ptr() as *const u8, hl.len() * 2) });
        let bias = if self.g.tensors.contains_key(&n("exp_probs_b")) { n("exp_probs_b") } else { format!("blk.{b}.exp_probs_b.bias") };
        let read = if streams { self.read(&n("hc_moe_read"), &n("ffn_pre_exp_norm"))? } else { ReadOp { r: [0.0; 3], norm: self.floats(&n("ffn_pre_exp_norm"))? } };
        Ok(Moe {
            mi, gate, bias: self.floats(&bias)?, down: self.mat(&[(n("ffn_latent_down"), 768)], H)?, up: self.mat(&[(n("ffn_latent_up"), H)], 768)?,
            s1: self.few_mat(&[(n("ffn_up_shexp"), 4096)], H)?, s2: self.few_mat(&[(n("ffn_down_shexp"), H)], 4096)?,
            norm: self.floats(&n("ffn_routed_norm"))?, read,
        })
    }
    fn experts(&mut self, b: usize, mi: usize) -> Result<(), String> {
        let names = ["ffn_up_exps", "ffn_down_exps"].map(|t| format!("blk.{b}.{t}.weight"));
        let mut ty = [0; 2];
        for (name, ty) in names.iter().zip(&mut ty) {
            let x = self.g.tensor(name)?;
            if x.count() != 768 * 4096 * EXPERTS { return Err(format!("{name}: {:?} is not the size of NemoChonk's experts", x.dims)); }
            *ty = any::held(x.ty);
        }
        let kind = match self.way {
            Way::Own => (ty == [gguf::MXFP4; 2]).then_some(0),
            Way::Any => mix::trial(mi).filter(|_| ty == [gguf::MXFP4; 2]).or_else(|| mix::kind(ty)),
            // the kernels for i-quants take MXFP4 only while writing, for the draft head
            Way::Iq => iq::kind(ty).or_else(|| mix::kind(ty).filter(|_| mi == MOE && ty == [gguf::MXFP4; 2])),
        }.ok_or_else(|| format!("{}: experts of types {} and {} are not supported{}", names[0], ty[0], ty[1], if self.way == Way::Iq { " beside i-quants of 1 to 3 bits" } else { "" }))?;
        if self.way != Way::Own { self.kinds.push(kind as u16); }
        for (which, name) in names.iter().enumerate() { for e0 in (0..EXPERTS).step_by(8) { self.jobs.push(Job::Experts { name: name.clone(), mi, e0, e1: e0 + 8, which, kind }); } }
        Ok(())
    }
    /// Reads everything that was planned but the experts, whose jobs it returns.
    fn run(&mut self, threads: usize, embed: *mut u8) -> Result<Vec<Job>, String> {
        let (later, now) = std::mem::take(&mut self.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        run_all(self.g, now, threads, &Store::none(), embed, false)?;
        Ok(later)
    }
    fn vec3(&self, name: &str) -> Result<[f32; 3], String> { self.numbers(name)?.try_into().map_err(|_| format!("{name}: expected 3 values")) }
    fn read(&mut self, r: &str, norm: &str) -> Result<ReadOp, String> { Ok(ReadOp { r: self.vec3(r)?, norm: self.floats(norm)? }) }
    fn write(&self, p: &str) -> Result<WriteOp, String> {
        let m = self.numbers(&format!("{p}_mix.weight"))?;
        if m.len() != 9 { return Err(format!("{p}_mix.weight: expected 9 values")); }
        Ok(WriteOp { wr: self.vec3(&format!("{p}_write.weight"))?, rt: [m[0], m[4], m[8]] })
    }
}

/// Runs the jobs in file order, so the drive sees long sequential runs.
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, embed: *mut u8, together: bool) -> Result<(), String> {
    let key = |j: &Job| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), from * 1000), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Embed { from, .. } | Job::Words { from, .. } => ("token_embd.weight", *from), Job::Rows { name, from, .. } | Job::Few { name, from, .. } => (name.as_str(), from * 1000) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) };
    // expert by expert if they need a place only until they are whole
    if together { jobs.sort_by_key(|j| if let Job::Experts { mi, e0, which, .. } = j { (*mi, *e0, *which) } else { (0, 0, 0) }); } else { jobs.sort_by_key(key); }
    let next = AtomicUsize::new(0);
    let err: Mutex<Option<String>> = Mutex::new(None);
    let em = embed as usize;
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                hip::bind_thread();
                let s = Stream::new();
                let stage = hip::host_alloc(9 << 20, false);
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    if let Err(e) = run(g, j, &mut buf, stage, &s, store, em as *mut u8) { *err.lock().unwrap() = Some(e); break; }
                }
                s.sync();
                hip::host_free(stage);
            });
        }
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
}

impl Model {
    /// Whether this is NemoChonk Nano 95B, by the numbers in the header.
    fn known(g: &Gguf) -> Result<(), String> {
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"nemochonk" => {}
            a => return Err(format!("Pyroclast only runs the nemochonk architecture, this file is {a:?}")),
        }
        for (k, want) in [("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", 10)] {
            if g.int(&format!("nemochonk.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("nemochonk.{k} is not {want}: only NemoChonk Nano 95B is supported")); }
        }
        // block_count is BLOCKS, or BLOCKS+1 when the file carries its own MTP block at blk.40
        if let Some(v) = g.int("nemochonk.block_count") {
            if v != BLOCKS as i64 && v != BLOCKS as i64 + 1 { return Err(format!("nemochonk.block_count is not {BLOCKS} or {BLOCKS}+1 (built-in MTP block): only NemoChonk Nano 95B is supported")); }
        }
        Ok(())
    }
    /// Whether the file can be loaded, or why not, by its header alone.
    pub fn fits(g: &Gguf) -> Result<(), String> {
        Self::known(g)?;
        Self::plan(&mut Loader::new(g, Self::way(g), false, true)).map(|_| ())
    }
    /// `roomy`: the card has room for `Draft::few`.
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize, roomy: bool) -> Result<Model, String> {
        Self::known(g)?;
        let way = match (Self::way(g), draft.map(Self::way)) { (Way::Own, Some(d)) => d, (w, _) => w };
        let (any, few_bits) = (way == Way::Any, way == Way::Iq);
        let mut l = Loader::new(g, way, any && !Self::other(g) && !draft.is_some_and(Self::other), false);
        let (blocks, head, head_read) = Self::plan(&mut l)?;
        let t = g.tensor("token_embd.weight")?;
        let host = if any { any::size(held(t.ty).unwrap(), VOCAB * H).next_multiple_of(4096) } else { VOCAB * 96 * 34 };
        let words = t.ty;
        let t = std::time::Instant::now();
        let (embed, mut embed_dev) = gpu_host(host)?;
        if any { assert!(embed_dev % 4096 == 0); embed_dev += held(words).unwrap() as Ptr; } // see `any_word`
        mem::told(host, 0, t);
        let mut later = [l.run(threads, embed)?, vec![]];
        let mut vram = l.v.total;
        let draft = match draft { None => None, Some(g) => { let (mut d, n, jobs, kinds) = Draft::load(g, threads, way, l.round)?; l.kinds.extend(kinds); vram += n; later[1] = jobs; if roomy { d.few = Some(if any || few_bits && head.s & FEW_BITS != 0 { few_of(&l.s, l.g, threads, &mut vram)? } else { few(&l.s, &head, threads, &mut vram) }); } Some(d) } };
        let eps = match g.meta.get("nemochonk.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        let ctx = g.int("nemochonk.context_length").unwrap_or(1 << 20) as usize;
        Ok(Model { flash: None, draft, blocks, head, head_read, embed_dev, store: Store::none(), names: vec![], source: None, later, host, eps, ctx, vram, any: any || few_bits, iq: few_bits, classes: if few_bits { classes(&l.kinds) } else if any { Sizes::of(&l.kinds.iter().map(|&k| mix::used(k as usize)).collect::<Vec<_>>()) } else { (vec![], Sizes::one(SLOT)) }, kinds: l.kinds })
    }
    /// The plan of the blocks, the head and what the head reads; `l` then has the jobs that load it all.
    fn plan(l: &mut Loader) -> Result<(Vec<Block>, Mat, ReadOp), String> {
        let (g, any) = (l.g, l.way == Way::Any);
        let mut blocks = vec![];
        let (mut mi, mut ai) = (0, 0);
        for b in 0..BLOCKS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            let aread = l.read(&n("hc_attn_read"), &n("attn_norm"))?;
            let awrite = l.write(&format!("blk.{b}.hc_attn"))?;
            let mixer = if DSA.contains(&b) {
                let a = l.attn(b, ai)?;
                ai += 1;
                Mixer::Attn(a)
            } else {
                let proj = l.few_mat(&[(n("attn_q"), 3072), (n("attn_k"), 9216), (n("attn_v"), 4608), (n("attn_gate"), 1536), (n("ssm_alpha"), 24), (n("ssm_beta"), 72)], H)?;
                let ssm_a = if g.tensors.contains_key(&n("ssm_a")) { n("ssm_a") } else { format!("blk.{b}.ssm_a") };
                Mixer::Gdp(Gdp {
                    proj, out: l.few_mat(&[(n("attn_output"), H)], 1536)?, conv: l.floats(&n("ssm_conv1d"))?, a: l.floats(&ssm_a)?,
                    dt: l.floats(&format!("blk.{b}.ssm_dt.bias"))?, norm: l.floats(&n("ssm_norm"))?,
                })
            };
            if NO_FFN.contains(&b) {
                blocks.push(Block { mixer, ffn: Ffn::None, aread, awrite, fread: aread, fwrite: awrite });
                continue;
            }
            let fread = l.read(&n("hc_ffn_read"), &n("ffn_norm"))?;
            let fwrite = l.write(&format!("blk.{b}.hc_ffn"))?;
            let ffn = if DENSE.contains(&b) {
                Ffn::Dense(l.mat(&[(n("ffn_up"), 12288)], H)?, l.mat(&[(n("ffn_down"), H)], 12288)?)
            } else {
                let m = l.moe(b, mi, true)?;
                l.experts(b, mi)?;
                mi += 1;
                Ffn::Moe(m)
            };
            blocks.push(Block { mixer, ffn, aread, awrite, fread, fwrite });
        }
        let head = l.few_mat(&[("output.weight".into(), VOCAB)], H)?;
        let head_read = l.read("hc_head_read.weight", "output_norm.weight")?;
        let t = g.tensor("token_embd.weight")?;
        if t.dims[0] != H || t.count() != VOCAB * H || if any { held(t.ty).is_none() } else { ![gguf::Q8_0, gguf::BF16, gguf::F16, gguf::F32].contains(&t.ty) } {
            return Err(format!("token_embd.weight: type {} {:?} is not supported", t.ty, t.dims));
        }
        for from in (0..VOCAB).step_by(4096) { l.jobs.push(if any { Job::Words { from, rows: 4096 } } else { Job::Embed { from, rows: 4096 } }); }
        Ok((blocks, head, head_read))
    }
    /// Which kernels a file needs. I-quants that those for any formats do not know decide for the others.
    fn way(g: &Gguf) -> Way {
        let own = |t: &gguf::Tensor| t.name.starts_with("blk.") || t.name == "output.weight";
        if g.tensors.values().any(|t| own(t) && iq::FORMS.contains(&t.ty) && !any::fits(t.ty)) { return Way::Iq; }
        if compare() || Self::other(g) { Way::Any } else { Way::Own }
    }
    /// Whether a file has matrices or words in formats that the kernels for Q8_0 do not take, or experts in others than MXFP4.
    fn other(g: &Gguf) -> bool {
        g.tensors.values().any(|t| (t.name.starts_with("blk.") || t.name == "output.weight" || t.name == "token_embd.weight") && if t.name.contains("_exps") { t.ty != gguf::MXFP4 } else { ![gguf::Q8_0, gguf::BF16, gguf::F16, gguf::F32].contains(&t.ty) })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, draft: Option<&Gguf>, threads: usize, places: usize, direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let (sizes, class) = (self.places(), if self.any { (0..all).map(|e| self.class(e)).collect() } else { vec![] });
        let group = if self.any { sizes.group() * if places < all { 1 } else { 8 } } else if places < all { 64 } else { EXPERTS };
        self.store = Store::sized(sizes, class, places, group, 2, direct, skip.contains(&true))?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        let [mut main, more] = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.store.pieces = if self.any { [2, 2] } else { [6, 2] };
            self.names = vec![String::new(); MOE * 2];
            for j in &main { if let Job::Experts { name, mi, which, .. } = j { self.names[mi * 2 + which] = name.clone(); } }
            main = main.into_iter().flat_map(|j| match j {
                Job::Experts { name, mi, e0, e1, which, kind } => (e0..e1).filter(|e| !skip[mi * EXPERTS + e]).map(|e| Job::Experts { name: name.clone(), mi, e0: e, e1: e + 1, which, kind }).collect(),
                j => vec![j],
            }).collect();
        }
        run_all(g, main, threads, &self.store, std::ptr::null_mut(), places < all)?;
        if let Some(g) = draft { run_all(g, more, threads, &self.store, std::ptr::null_mut(), places < all)?; }
        Ok(())
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself.
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        if which >= 6 || self.any {
            let which = if self.any { which } else { which - 6 };
            let j = Job::Experts { name: self.names[id / EXPERTS * 2 + which].clone(), mi: id / EXPERTS, e0: id % EXPERTS, e1: id % EXPERTS + 1, which, kind: self.kind(id / EXPERTS) };
            return run(g, &j, buf, std::ptr::null_mut(), s, &self.store, std::ptr::null_mut());
        }
        // thirds of both matrices: the drive and the processor get through them side by side
        let (w, i) = (which / 3, which % 3);
        let n = 768 * 4096 / 3;
        let d = g.read(g.tensor(&self.names[id / EXPERTS * 2 + w])?, (id % EXPERTS * 3 + i) * n, n, buf)?;
        unsafe {
            let dst = self.store.load_to(id).add(w * (W_NIB + W_SCL));
            if w == 1 { pack2(d.as_ptr(), dst, i * PIECES / 3..(i + 1) * PIECES / 3) } else { pack1(d, dst, i * W_SCL / 3..(i + 1) * W_SCL / 3) }
        }
        self.store.loaded(id, SLOT, std::ptr::null_mut(), s);
        Ok(())
    }
    /// How many experts there are, the draft head's included.
    pub fn all(&self) -> usize { (MOE + self.draft.is_some() as usize) * EXPERTS }
    pub fn moe_blocks(&self) -> Vec<usize> { self.blocks.iter().enumerate().filter(|b| matches!(b.1.ffn, Ffn::Moe(_))).map(|b| b.0).collect() }
    pub fn code(&self) -> &'static [u8] { let g = crate::hip::gpu(); if self.iq { g.nemochonki() } else if self.any { g.nemochonka() } else { g.nemochonk() } }
    /// Bytes of the largest expert's place.
    pub fn slot(&self) -> usize { self.classes.1.large() }
    pub fn places(&self) -> Sizes { self.classes.1.clone() }
    pub fn class(&self, id: usize) -> u8 { self.classes.0.get(id / EXPERTS).copied().unwrap_or(0) }
    /// What the experts of a layer are, see any.rs and iq.rs; 0 in MXFP4 files.
    pub fn kind(&self, layer: usize) -> usize { self.kinds.get(layer).map_or(0, |&k| k as usize) }
    pub fn size(&self, id: usize) -> usize { match self.kind(id / EXPERTS) { 0 => SLOT, k => used(k) } }
    /// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
    /// See `Lists`: the kernels need no expert's number.
    pub fn mark(&self) -> u32 { 0 }
    pub fn cost(&self) -> (f64, f64) { if self.iq { super::experts::IQ_COST } else { super::experts::COST } }
    /// How often each expert is used, if that is known before the first word.
    pub fn usual() -> Option<Vec<f32>> { Some(USAGE.iter().map(|&x| (x as f32 / 255.0).powi(2)).collect()) }
    pub fn timed(&self) -> Option<(f64, f64)> { Some(if self.iq { super::experts::IQ_TIMED } else { super::experts::TIMED }) }
    /// An expert for the maths of experts.rs: its address and, in the lower bits, its kind if that is not MXFP4 throughout.
    pub fn weights(&self, id: usize) -> *const u8 { let (e, k) = (self.expert(id), self.kind(id / EXPERTS)); debug_assert!(e as usize % 4096 == 0); e.wrapping_add(if !iq::is(k) && mix::types(k) == [gguf::MXFP4; 2] { 0 } else { k }) }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
}

/// Bytes of an expert of this kind.
fn used(kind: usize) -> usize { if iq::is(kind) { iq::used(kind) } else { mix::used(kind) } }
/// Places for a file with i-quants: a few classes of sizes. The draft head's experts (MXFP4) are larger than the model's and would be alone in
/// their class; if RAM is short, there would be too few places for them. So the three largest layers share it.
fn classes(kinds: &[u16]) -> (Vec<u8>, Sizes) {
    let mut size: Vec<usize> = kinds.iter().map(|&k| used(k as usize)).collect();
    if let Some(&draft) = size.get(MOE) {
        let mut by: Vec<usize> = (0..MOE).collect();
        by.sort_by_key(|&i| std::cmp::Reverse(size[i]));
        for &i in &by[..3] { size[i] = size[i].max(draft); }
    }
    Sizes::of(&size)
}

/// 32 weights of Q8_0 (`unit` times whole numbers) as a block of MXFP4: its 16 bytes, and the exponent of the power of two that fits best.
fn four_bits(q: &[i8], unit: f32) -> ([u8; 16], u8) {
    const SIZE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    const HALFWAY: [f32; 7] = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0];
    let most = q.iter().map(|x| x.unsigned_abs()).max().unwrap() as f32 * unit.abs();
    if most == 0.0 { return ([0; 16], 1); }
    let top = (most / 6.0).log2().ceil().clamp(-125.0, 120.0) as i32;
    let fit = |e: i32| {
        let (by, mut c, mut off) = (unit * (-e as f32).exp2(), [0u8; 32], 0.0);
        for (c, &q) in c.iter_mut().zip(q) {
            let v = q as f32 * by;
            let k = HALFWAY.iter().map(|&h| (v.abs() > h) as u8).sum::<u8>();
            off += (v.abs() - SIZE[k as usize]).powi(2);
            *c = k | ((v < 0.0) as u8) << 3;
        }
        (off * (2.0 * e as f32).exp2(), e, c)
    };
    let (a, b) = (fit(top - 1), fit(top));
    let (_, e, c) = if a.0 < b.0 { a } else { b };
    (std::array::from_fn(|i| c[i] | c[i + 16] << 4), (e + 127) as u8)
}
/// `Draft::few`, made from the head as it lies in VRAM, whatever the file has. `s`: the loader's stream, since one more would share a queue with the others.
fn few(s: &Stream, head: &Mat, threads: usize, vram: &mut usize) -> (Ptr, Ptr) {
    let (nw, ns) = (FEW * H, FEW * H / 32);
    let (mut w, mut sc, mut to, mut ts) = (vec![0i8; nw], vec![0u16; ns], vec![[0u8; 16]; ns], vec![0u8; ns]);
    s.copy_d2h(w.as_mut_ptr() as _, head.w, nw);
    s.copy_d2h(sc.as_mut_ptr() as _, head.s, ns * 2);
    s.sync();
    let part = ns.div_ceil(threads.max(1));
    std::thread::scope(|t| for (((w, sc), to), ts) in w.chunks(part * 32).zip(sc.chunks(part)).zip(to.chunks_mut(part)).zip(ts.chunks_mut(part)) {
        t.spawn(move || {
            let mut unit = vec![0f32; sc.len().next_multiple_of(16)];
            let mut half = sc.to_vec(); half.resize(unit.len(), 0);
            unsafe { crate::cpu::half_to_f32(half.as_ptr(), unit.as_mut_ptr(), unit.len()) };
            for (i, q) in w.chunks_exact(32).enumerate() { (to[i], ts[i]) = four_bits(q, unit[i]); }
        });
    });
    let mut v = Vram::new();
    let at = (v.get(nw / 2), v.get(ns));
    s.copy_h2d(at.0, to.as_ptr() as _, nw / 2);
    s.copy_h2d(at.1, ts.as_ptr(), ns);
    s.sync();
    *vram += v.total;
    at
}

/// The same from the file, for a head in another format.
fn few_of(s: &Stream, g: &Gguf, threads: usize, vram: &mut usize) -> Result<(Ptr, Ptr), String> {
    let (nw, ns) = (FEW * H, FEW * H / 32);
    let (mut to, mut ts) = (vec![[0u8; 16]; ns], vec![0u8; ns]);
    let t = g.tensor("output.weight")?;
    let part = ns.div_ceil(threads.max(1)).next_multiple_of(H / 32);
    let bad = Mutex::new(None);
    std::thread::scope(|sc| for (i, (to, ts)) in to.chunks_mut(part).zip(ts.chunks_mut(part)).enumerate() {
        let bad = &bad;
        sc.spawn(move || {
            let mut buf = Aligned::new();
            let step = 256 * H / 32; // blocks of 32 weights
            for (j, (to, ts)) in to.chunks_mut(step).zip(ts.chunks_mut(step)).enumerate() {
                match g.read(t, (i * part + j * step) * 32, to.len() * 32, &mut buf) {
                    Ok(d) => for (k, w) in numbers(t.ty, d).chunks_exact(32).enumerate() { let (unit, q) = q8_block(w.try_into().unwrap()); (to[k], ts[k]) = four_bits(&q, gguf::f16_to_f32(unit)); },
                    Err(e) => { *bad.lock().unwrap() = Some(e); return; }
                }
            }
        });
    });
    if let Some(e) = bad.into_inner().unwrap() { return Err(e); }
    let mut v = Vram::new();
    let at = (v.get(nw / 2), v.get(ns));
    s.copy_h2d(at.0, to.as_ptr() as _, nw / 2);
    s.copy_h2d(at.1, ts.as_ptr(), ns);
    s.sync();
    *vram += v.total;
    Ok(at)
}
/// The numbers of whole blocks of a tensor in a format that `held` or `few_bits` knows.
fn numbers(ty: u32, d: &[u8]) -> Vec<f32> {
    match ty {
        gguf::F32 | gguf::F16 | gguf::BF16 => (0..d.len() / if ty == gguf::F32 { 4 } else { 2 }).map(|i| dec_el(ty, d, i)).collect(),
        _ if !any::fits(ty) => d.chunks_exact(mixed::bytes(ty)).flat_map(|b| mixed::weights(ty, b)).map(|v| v as f32).collect(),
        _ => d.chunks_exact(kq::bytes(ty)).flat_map(|b| kq::values(ty, b)).collect(),
    }
}

impl Draft {
    fn load(g: &Gguf, threads: usize, way: Way, round: bool) -> Result<(Draft, usize, Vec<Job>, Vec<u16>), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader::new(g, way, round, false);
        let d = Draft {
            e_norm: l.floats(&n("nextn.enorm"))?, h_norm: l.floats(&n("nextn.hnorm"))?, join: l.mat(&[(n("nextn.eh_proj"), H)], 2 * H)?, attn_norm: l.floats(&n("attn_norm"))?,
            attn: l.attn(b, 0)?, ffn_norm: l.floats(&n("ffn_norm"))?, moe: l.moe(b, 0, false)?, norm: l.floats(&n("nextn.shared_head_norm"))?, few: None,
        };
        l.experts(b, MOE)?;
        let later = l.run(threads, std::ptr::null_mut())?;
        Ok((d, l.v.total, later, l.kinds))
    }
}

fn kq_floats(ty: u32) -> bool { matches!(ty, gguf::F16 | gguf::BF16) }
/// Decode one element of a raw tensor read, at element index `ei`.
#[inline]
fn dec_el(ty: u32, d: &[u8], ei: usize) -> f32 {
    match ty {
        gguf::BF16 => gguf::bf16_to_f32(u16::from_le_bytes(d[ei * 2..ei * 2 + 2].try_into().unwrap())),
        gguf::F16 => gguf::f16_to_f32(u16::from_le_bytes(d[ei * 2..ei * 2 + 2].try_into().unwrap())),
        _ => f32::from_le_bytes(d[ei * 4..ei * 4 + 4].try_into().unwrap()),
    }
}

/// Quantize 32 f32 values into one Q8_0 block:
/// the max-abs scale is rounded to f16 first, then values are scaled by the reciprocal of that f16 scale.
#[inline]
fn q8_block(vals: &[f32; 32]) -> (u16, [i8; 32]) {
    let s = f32_to_f16(vals.iter().fold(0f32, |m, &x| m.max(x.abs())) / 127.0);
    let up = if s == 0 { 0.0 } else { gguf::f16_to_f32(s).recip() };
    let mut q = [0i8; 32];
    for i in 0..32 { q[i] = if s == 0 { 0 } else { (vals[i] * up).round().clamp(-127.0, 127.0) as i8 }; }
    (s, q)
}

fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, embed: *mut u8) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to, at } => {
            let k = to.k;
            let t = g.tensor(name)?;
            let n = rows * k;
            let nb = n / 32;
            let d = g.read(t, from * k, n, buf)?;
            let sc = unsafe { stage.add(n) };
            if t.ty == gguf::Q8_0 {
                for b in 0..nb {
                    unsafe {
                        std::ptr::copy_nonoverlapping(d.as_ptr().add(b * 34), sc.add(b * 2), 2);
                        std::ptr::copy_nonoverlapping(d.as_ptr().add(b * 34 + 2), stage.add(b * 32), 32);
                    }
                }
            } else if few_bits(t.ty) {
                for (i, v) in numbers(t.ty, d).chunks_exact(32).enumerate() {
                    let (sf, q) = q8_block(v.try_into().unwrap());
                    unsafe {
                        std::ptr::copy_nonoverlapping(sf.to_le_bytes().as_ptr(), sc.add(i * 2), 2);
                        std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, stage.add(i * 32), 32);
                    }
                }
            } else {
                // BF16 / F16 dense weights: decode, then quantize each 32-element block to Q8_0
                let mut vals = [0f32; 32];
                for b in 0..nb {
                    for i in 0..32 { vals[i] = dec_el(t.ty, d, b * 32 + i); }
                    let (sf, q) = q8_block(&vals);
                    let sfb = sf.to_le_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(sfb.as_ptr(), sc.add(b * 2), 2);
                        std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, stage.add(b * 32), 32);
                    }
                }
            }
            s.copy_h2d(to.w + (at * k) as Ptr, stage, n);
            s.copy_h2d(to.s + (at * k / 32 * 2) as Ptr, sc, nb * 2);
            s.sync();
        }
        Job::Rows { name, from, rows, to, n, at, ty } => {
            let t = g.tensor(name)?;
            let k = t.dims[0];
            let d = g.read(t, from * k, rows * k, buf)?;
            let (all, first) = (n * k, (at + from) * k);
            if kq_floats(*ty) { // two bytes per number, as in the file
                let own: Vec<u8>;
                let d = if t.ty == *ty { d } else { own = numbers(t.ty, d).iter().flat_map(|&x| f32_to_f16(x).to_le_bytes()).collect(); &own };
                for (i, c) in d.chunks(8 << 20).enumerate() {
                    unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), stage, c.len()) };
                    s.copy_h2d(*to + (first * 2 + i * (8 << 20)) as Ptr, stage, c.len());
                    s.sync();
                }
                return Ok(());
            }
            let part = kq::parts(stage, rows * k);
            for (i, b) in d.chunks_exact(kq::bytes(t.ty)).enumerate() { unsafe { kq::store(*ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) }; }
            // low bits, scales, the f16; then the upper bits, if the format has any
            let upper = match kq::upper(*ty, 32) { 0 => 0, n => 32 / n };
            for (i, (at, per)) in [(0, 2), (kq::sc_at(all), 16), (kq::sup_at(all), 64), (kq::ext_at(all), upper)].into_iter().enumerate() { if per != 0 { s.copy_h2d(*to + (at + first / per) as Ptr, part[i], rows * k / per); } }
            s.sync();
        }
        Job::Few { name, from, rows, to, n } => {
            let t = g.tensor(name)?;
            let (k, ty) = (t.dims[0], mixed::kernel_format(t.ty));
            let d = g.read(t, from * k, rows * k, buf)?;
            let (all, mine) = (mixed::places(ty, n * k), mixed::places(ty, rows * k));
            let part: [*mut u8; 4] = std::array::from_fn(|i| unsafe { stage.add(mine[i]) });
            for (i, b) in d.chunks_exact(mixed::bytes(t.ty)).enumerate() { unsafe { mixed::store(ty, &mixed::read(t.ty, b), part, i, |c| i * 8 + c) }; }
            for i in 0..4 {
                let len = mine[i + 1] - mine[i];
                if len > 0 { s.copy_h2d(*to + (all[i] + from * len / rows) as Ptr, part[i], len); }
            }
            s.sync();
        }
        Job::Words { from, rows } => {
            let t = g.tensor("token_embd.weight")?;
            let d = g.read(t, from * H, rows * H, buf)?;
            let ty = held(t.ty).unwrap();
            if kq_floats(ty) {
                let to = unsafe { embed.add(from * H * 2) };
                if t.ty == ty { unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), to, d.len()) }; }
                else { for (i, x) in numbers(t.ty, d).into_iter().enumerate() { unsafe { (to as *mut [u8; 2]).add(i).write(f32_to_f16(x).to_le_bytes()) }; } }
                return Ok(());
            }
            let part = kq::parts(embed, VOCAB * H);
            for (i, b) in d.chunks_exact(kq::bytes(t.ty)).enumerate() { let i = from * H / 256 + i; unsafe { kq::store(ty, &kq::read(t.ty, b), part, i, |c| i * 8 + c) }; }
        }
        Job::Experts { name, mi, e0, e1, which, kind } => {
            let n = 768 * 4096;
            let t = g.tensor(name)?;
            let d = g.read(t, e0 * n, (e1 - e0) * n, buf)?;
            if iq::is(*kind) {
                for (e, src) in (*e0..*e1).zip(d.chunks_exact(d.len() / (e1 - e0))) {
                    let id = mi * EXPERTS + e;
                    unsafe { iq::pack(t.ty, src, store.load_to(id).add(if *which == 0 { 0 } else { iq::second_at(*kind) })) };
                    store.loaded(id, iq::used(*kind), stage, s);
                }
                return Ok(());
            }
            if *kind != 0 {
                for (e, src) in (*e0..*e1).zip(d.chunks_exact(d.len() / (e1 - e0))) {
                    let id = mi * EXPERTS + e;
                    unsafe { if *which == 0 { mix::pack_first(mix::types(*kind)[0], t.ty, src, store.load_to(id)) } else { mix::pack_second(mix::types(*kind)[1], t.ty, src, store.load_to(id).add(mix::second_at(*kind))) } }
                    store.loaded(id, mix::used(*kind), stage, s);
                }
                return Ok(());
            }
            for e in *e0..*e1 {
                let src = &d[(e - e0) * (W_NIB + W_SCL)..];
                let id = mi * EXPERTS + e;
                let dst = unsafe { store.load_to(id).add(which * (W_NIB + W_SCL)) };
                if *which == 1 { unsafe { pack2(src.as_ptr(), dst, 0..PIECES) } } else { unsafe { pack1(src, dst, 0..W_SCL) } }
                store.loaded(id, SLOT, stage, s);
            }
        }
        Job::Embed { from, rows } => {
            let t = g.tensor("token_embd.weight")?;
            let n = rows * H;
            let d = g.read(t, from * H, n, buf)?;
            let out = unsafe { embed.add(from * 96 * 34) };
            if t.ty == gguf::Q8_0 {
                unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), out, d.len()) };
            } else {
                // BF16 / F32 / F16 token_embd: decode and quantize each block into the Q8_0-row layout
                let mut vals = [0f32; 32];
                for b in 0..n / 32 {
                    for i in 0..32 { vals[i] = dec_el(t.ty, d, b * 32 + i); }
                    let (sf, q) = q8_block(&vals);
                    let sfb = sf.to_le_bytes();
                    unsafe {
                        std::ptr::copy_nonoverlapping(sfb.as_ptr(), out.add(b * 34), 2);
                        std::ptr::copy_nonoverlapping(q.as_ptr() as *const u8, out.add(b * 34 + 2), 32);
                    }
                }
            }
        }
    }
    Ok(())
}

/// The blocks `bs` of W1: the scales go behind all the weights. `src` begins with the first of them, `dst` is all of W1.
pub(super) unsafe fn pack1(src: &[u8], dst: *mut u8, bs: std::ops::Range<usize>) {
    for (x, b) in src.chunks_exact(17).zip(bs) {
        *dst.add(W_NIB + b) = x[0];
        std::ptr::copy_nonoverlapping(x.as_ptr().add(1), dst.add(b * 16), 16);
    }
}

/// F32 values as Q8_0 blocks: one f16 scale per 32 (the amax over 127), then rounded values (the rounding of qwen4's as_q8).
fn q8_0(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let (mut q, mut d) = (Vec::with_capacity(x.len()), Vec::with_capacity(x.len() / 32 * 2));
    for c in x.chunks_exact(32) {
        let (s, v) = q8_block(c.try_into().unwrap());
        d.extend(s.to_le_bytes());
        q.extend(v.map(|x| x as u8));
    }
    (q, d)
}

#[cfg(test)]
mod tests {
    use super::{dec_el, four_bits, q8_0, q8_block};
    use crate::gguf;

    #[test]
    fn f32_becomes_q8_0_blocks() {
        let mut x = vec![0.0f32; 64];
        x[0] = 1.0; x[1] = -2.0; x[2] = 0.5;
        let (q, d) = q8_0(&x);
        assert_eq!(q.len(), 64);
        assert_eq!(d.len(), 4); // two blocks, one f16 scale each
        let s = gguf::f16_to_f32(u16::from_le_bytes([d[0], d[1]]));
        assert!((s - 2.0 / 127.0).abs() < 0.001, "scale {s}");
        assert_eq!(q[1], (-127i8) as u8); // -2 rides the clamp: 2 is the block amax
        assert_eq!(q[3], 0);
        for (i, v) in x.iter().enumerate() {
            let back = (q[i] as i8) as f32 * s;
            assert!((back - *v).abs() <= s / 2.0 + 1e-6, "{i}: {v} -> {back}");
        }
        assert_eq!(&d[2..], &[0, 0]); // the all-zero block keeps a zero scale
        assert!(q[32..].iter().all(|&b| b == 0));
    }

    /// What the loader makes of a BF16, F16 or F32 tensor's bytes is what q8_0 makes of the same values.
    #[test]
    fn dense_weights_become_q8_0_however_they_are_stored() {
        // 8 significant digits, so that BF16, F16 and F32 all hold them exactly; the third block is zero
        let x: Vec<f32> = (0..96).map(|i| if i >= 64 { 0.0 } else { ((i * 37 % 255) as f32 - 127.0) / 256.0 }).collect();
        let bf16: Vec<u8> = x.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let f16: Vec<u8> = x.iter().flat_map(|v| gguf::f32_to_f16(*v).to_le_bytes()).collect();
        let f32s: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let (q, d) = q8_0(&x);
        for (ty, bytes) in [(gguf::BF16, bf16), (gguf::F16, f16), (gguf::F32, f32s)] {
            for b in 0..3 {
                let vals: [f32; 32] = std::array::from_fn(|i| dec_el(ty, &bytes, b * 32 + i));
                assert_eq!(vals[..], x[b * 32..b * 32 + 32], "type {ty}, block {b}");
                let (s, v) = q8_block(&vals);
                assert_eq!(s.to_le_bytes(), d[b * 2..b * 2 + 2]);
                assert_eq!(v.map(|x| x as u8), q[b * 32..b * 32 + 32]);
            }
        }
    }

    #[test] fn weights_in_four_bits() {
        let lut = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        let back = |b: &([u8; 16], u8)| -> Vec<f32> { (0..32).map(|i| { let c = b.0[i % 16] >> (i / 16 * 4) & 15; lut[c as usize & 7] * if c > 7 { -1.0 } else { 1.0 } * (b.1 as f32 - 127.0).exp2() }).collect() };
        // what the format can hold comes back as it was
        let q: Vec<i8> = (0..32).map(|i| [0, 8, 16, 24, 32, 48, 64, 96][i % 8] * if i % 3 == 0 { -1 } else { 1 }).collect();
        for unit in [1.0 / 16.0, 0.25, 1.0 / 4096.0] { assert_eq!(back(&four_bits(&q, unit)), q.iter().map(|&x| x as f32 * unit).collect::<Vec<_>>()); }
        // anything else to within half a step, a third of the largest at most
        let q: Vec<i8> = (0..32).map(|i| (i * 53 % 255 - 127) as i8).collect();
        for unit in [0.00031f32, 0.0177, -0.002] { for (a, &b) in back(&four_bits(&q, unit)).iter().zip(&q) { assert!((a - b as f32 * unit).abs() <= 127.0 * unit.abs() / 3.0); } }
        assert_eq!(back(&four_bits(&[0; 32], 0.5)), vec![0.0; 32]);
    }
}

#[cfg(test)]
mod files {
    use super::*;
    /// SURVEY_NEMO: a text file with the tensors of many files. Says for each whether it would be loaded, or why not.
    #[test] #[ignore] fn survey() {
        let all = std::fs::read_to_string(std::env::var("SURVEY_NEMO").unwrap()).unwrap();
        for f in all.split("= ").filter(|f| !f.is_empty()) {
            let mut l = f.lines();
            let name = l.next().unwrap();
            let mut g = Gguf::listed(l.map(|l| { let x: Vec<&str> = l.split(' ').collect(); gguf::Tensor { name: x[0].into(), ty: x[1].parse().unwrap(), dims: x[2].split(',').map(|d| d.parse().unwrap()).collect(), file: 0, off: 0 } }).collect());
            g.meta.insert("general.architecture".into(), gguf::Value::Str(b"nemochonk".to_vec()));
            println!("{} | {name}", match Model::fits(&g) { Ok(()) => if Model::other(&g) { "any formats".into() } else { "its own kernels".to_string() }, Err(e) => format!("NO: {e}") });
        }
    }
}
