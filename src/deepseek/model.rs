// Loading DeepSeek V4.1 Flash: the dense weights to VRAM, its 15360 experts to RAM as the file has them, the words to page-locked RAM.
// The table of word groups (103 GiB) stays on the SSD, and so do the rarest experts on a PC that cannot hold them all.
use super::args::{Part, GE, GSLOT, GUESS_LAYERS};
use super::experts::{Kind, E, M, N};
use super::table::Table;
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream};
pub use crate::mem::Vram;
use crate::mem::{self, gpu_host};
use crate::qwen4::kq;
use crate::rows::{Place, Rows};
use crate::store::Store;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

pub const BLOCKS: usize = 40;
pub const MOE: usize = BLOCKS;
pub const H: usize = 5120;
pub const VOCAB: usize = 129280;
pub const EXPERTS: usize = 384;
pub const QR: usize = 1280;
pub const HD: usize = 512;
/// Rows that every layer's input is multiplied with first: the squeezed query, the window's key.
pub const FIRST: usize = QR + HD;
/// The layers whose keys stay, and how many tokens share one; later layers read those of the last one before them.
pub const SOURCES: [(usize, usize); 4] = [(2, 2), (8, 2), (14, 2), (20, 1)];
/// The layers that search among the keys; the others take over what the last one before them chose.
pub const FINDERS: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
/// Layers from here on only choose among the blocks this one offers.
pub const OFFERS: usize = 20;
/// The layers before which the table of word groups is added.
pub const TABLES: [usize; 2] = [1, 14];
/// Room for any expert: whole pages, so that places can be page-locked.
pub const SLOT: usize = super::experts::LARGEST.next_multiple_of(4096);
/// In how many pieces an expert is read from the SSD: when it is needed at once, and when many are.
const PIECES: [u8; 2] = [6, 3];

/// A matrix in a K format in VRAM.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub k: usize, pub n: usize }
impl Mat { pub fn bytes(&self) -> usize { kq::size(gguf::Q5_K, self.n * self.k) } }
/// How the four streams mix at a half layer, and the norm of its input.
#[derive(Clone, Copy, Default)]
pub struct Half { pub func: Ptr, pub scale: Ptr, pub base: Ptr, pub norm: Ptr }
/// What a layer whose keys stay has besides: the norm of a key, the 128 rows that make the number to find it by, and that one's norm.
#[derive(Clone, Copy)]
pub struct Source { pub norm: Ptr, pub find: Ptr, pub fnorm: Ptr }
pub struct Block {
    /// the word table's matrix (four keys and a value) and its gate
    pub table: Option<(Mat, Ptr)>,
    pub attn: Half, pub ffn: Half,
    /// rows for the attention's input: 8 bits, then bf16 (the compressor's, the search's weights)
    pub first: [Part; 2], pub stride: usize,
    pub qn: Ptr, pub kn: Ptr,
    /// queries from the squeezed one: attention's, then the search's
    pub query: [Part; 2],
    pub outa: Mat, pub outb: Mat, pub sinks: Ptr,
    /// index into SOURCES
    pub keys: Option<usize>, pub source: Option<Source>, pub finds: bool,
    pub gate: Ptr, pub bias: Ptr, pub bias_pictures: Ptr, pub shared: [Mat; 2], pub kind: Kind,
}
/// A layer of the guesser: one of the model's in small. Its large matrices are bf16 in the file and rounded to 8 bits here, as all it says
/// is checked.
pub struct DraftBlock { pub attn: Half, pub ffn: Half, pub first: [Part; 2], pub qn: Ptr, pub kn: Ptr, pub query: Ptr, pub outa: Ptr, pub outb: Ptr, pub sinks: Ptr, pub gate: Ptr, pub bias: Ptr, pub shared: [Ptr; 2], pub table: Ptr }
/// The guesser ("DSpark"), see deepguess.h.
pub struct Draft {
    pub main: Ptr, pub main_norm: Ptr, // from what the model's last three layers see to its own inputs
    pub blocks: Vec<DraftBlock>, pub norm: Ptr,
    pub w1: Ptr, pub w2: Ptr,          // what usually follows a token: a row for each (page-locked RAM), and what that adds to the scores
    pub conf: Ptr,
    pub experts: Ptr, pub held: Vec<u32>, // those in VRAM, by layer * 128 + e
}
pub struct Model {
    pub draft: Option<Draft>, /// the class of each layer's experts, and the sizes
    classes: (Vec<u8>, crate::store::Sizes),
    pub blocks: Vec<Block>,
    pub head: Mat,
    pub norm: Ptr,
    pub turns: [Ptr; 2],      // turns per position: the plain way (layers 0 and 1), the stretched way
    pub table: Table,
    pub rows: Rows,           // its rows, on the SSD
    pub store: Store,         // the experts in RAM, by layer * 384 + e
    names: Vec<String>,       // of the experts' tensors, by layer and part
    pub source: Option<Gguf>, // the model file, if some of them stay on the SSD
    later: Vec<Job>,          // what loads them
    pub host: usize,          // bytes of RAM the rest takes
    pub embed_dev: Ptr,       // page-locked Q8_0 rows as in the file, as the GPU addresses them
    pub ctx: usize,
    pub vram: usize,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

#[derive(Clone)]
enum Job {
    /// rows of a Q8_0 tensor -> rows of a matrix of `n` rows: weights, then all scales
    Q8 { name: String, k: usize, from: usize, rows: usize, to: Ptr, n: usize, at: usize },
    /// the same for Q5_K, see kq.rs
    K5 { name: String, k: usize, from: usize, rows: usize, to: Ptr, n: usize, at: usize },
    /// as in the file
    Same { name: String, to: Ptr },
    Embed { from: usize, rows: usize },
    /// a bf16 matrix of the guesser, rounded to 8 bits: rows as for Q8
    Round { name: String, k: usize, from: usize, rows: usize, to: Ptr, n: usize, at: usize },
    /// an expert of the guesser, MXFP4: 16 bytes per block of its three matrices, then all scales
    Guess { b: usize, which: usize, e: usize, to: Ptr },
    /// experts e0..e1 of a layer; which: 0 gate, 1 up, 2 down
    Experts { b: usize, which: usize, e0: usize, e1: usize },
}
const EXPS: [&str; 3] = ["gate", "up", "down"];
fn exps(b: usize, which: usize) -> String { format!("blk.{b}.ffn_{}_exps.weight", EXPS[which]) }

struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream }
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
    /// The tensor must have this format, `k` columns and `n` rows.
    fn is(&self, name: &str, ty: u32, k: usize, n: usize) -> Result<(), String> {
        let t = self.g.tensor(name)?;
        if t.ty != ty || t.dims[0] != k || t.count() != k * n { return Err(format!("{name}: expected type {ty}, {k} x {n}, found type {} {:?}", t.ty, t.dims)); }
        Ok(())
    }
    fn q8(&mut self, parts: &[(String, usize)], k: usize) -> Result<Part, String> {
        let n = parts.iter().map(|p| p.1).sum();
        let (to, mut at) = (self.v.get(n * k / 32 * 34), 0);
        for (name, rows) in parts {
            self.is(name, gguf::Q8_0, k, *rows)?;
            self.jobs.push(Job::Q8 { name: name.clone(), k, from: 0, rows: *rows, to, n, at });
            at += rows;
        }
        Ok(Part { w: to, n: n as i32, at: 0 })
    }
    fn k5(&mut self, parts: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let n = parts.iter().map(|p| p.1).sum();
        let (to, mut at, step) = (self.v.get(kq::size(gguf::Q5_K, n * k)), 0, (8 << 20) / k);
        for (name, rows) in parts {
            self.is(name, gguf::Q5_K, k, *rows)?;
            for from in (0..*rows).step_by(step) { self.jobs.push(Job::K5 { name: name.clone(), k, from, rows: step.min(rows - from), to, n, at: at + from }); }
            at += rows;
        }
        Ok(Mat { w: to, k, n })
    }
    /// Rows of bf16; their results follow the first `at`.
    fn bf16(&mut self, parts: &[(String, usize)], k: usize, at: usize) -> Result<Part, String> {
        let n: usize = parts.iter().map(|p| p.1).sum();
        if n == 0 { return Ok(Part { w: 0, n: 0, at: at as i32 }); }
        let (w, mut o) = (self.v.get(n * k * 2), 0);
        for (name, rows) in parts {
            self.is(name, gguf::BF16, k, *rows)?;
            self.jobs.push(Job::Same { name: name.clone(), to: w + (o * k * 2) as Ptr });
            o += rows;
        }
        Ok(Part { w, n: n as i32, at: at as i32 })
    }
    fn half(&mut self, b: usize, what: &str) -> Result<Half, String> {
        let n = |s: &str| format!("blk.{b}.hc_{what}_{s}.weight");
        Ok(Half { func: self.floats(&n("fn"), 24 * 4 * H)?, scale: self.floats(&n("scale"), 3)?, base: self.floats(&n("base"), 24)?, norm: self.floats(&format!("blk.{b}.{what}_norm.weight"), H)? })
    }
    fn block(&mut self, b: usize) -> Result<Block, String> {
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let keys = SOURCES.iter().rposition(|s| s.0 <= b);
        let own = keys.filter(|&i| SOURCES[i].0 == b);
        let finds = FINDERS.contains(&b);
        let mut more = vec![];
        if let Some(i) = own { more.push((n("attn_compressor_kv"), HD)); if SOURCES[i].1 == 2 { more.push((n("attn_compressor_gate"), HD)); } }
        if finds { more.push((n("indexer.proj"), 32)); }
        let first = [self.q8(&[(n("attn_q_a"), QR), (n("attn_kv"), HD)], H)?, self.bf16(&more, H, FIRST)?];
        let query = self.k5(&[(n("attn_q_b"), 64 * HD)], QR)?;
        let ty = |g: &Gguf, which: usize| -> Result<u32, String> {
            let t = g.tensor(&exps(b, which))?;
            let k = if which == 2 { M } else { H };
            if t.dims != [k, N / k, EXPERTS] || !matches!(t.ty, gguf::IQ1_M | gguf::IQ2_XXS | gguf::IQ2_XS) { return Err(format!("{}: experts of type {} {:?} are not supported", t.name, t.ty, t.dims)); }
            Ok(t.ty)
        };
        let kind = Kind { up: ty(self.g, 0)?, down: ty(self.g, 2)? };
        if ty(self.g, 1)? != kind.up { return Err(format!("layer {b}: gate and up of the experts have different formats: not supported")); }
        for which in 0..3 { for e0 in (0..EXPERTS).step_by(4) { self.jobs.push(Job::Experts { b, which, e0, e1: e0 + 4 }); } }
        Ok(Block {
            table: if TABLES.contains(&b) { Some((self.k5(&[(n("engram_kv"), 5 * H)], 24 * 256)?, self.floats(&n("engram_gate"), 4 * H)?)) } else { None },
            attn: self.half(b, "attn")?, ffn: self.half(b, "ffn")?,
            stride: FIRST + first[1].n as usize, first,
            qn: self.floats(&n("attn_q_a_norm"), QR)?, kn: self.floats(&n("attn_kv_a_norm"), HD)?,
            query: [Part { w: query.w, n: query.n as i32, at: 0 }, if finds { self.bf16(&[(n("indexer.attn_q_b"), 32 * 128)], QR, 64 * HD)? } else { Part { w: 0, n: 0, at: 0 } }],
            outa: self.k5(&[(n("attn_output_a"), 8 * 1024)], 4096)?, outb: self.k5(&[(n("attn_output_b"), H)], 8 * 1024)?, sinks: self.floats(&n("attn_sinks"), 64)?,
            keys, finds, source: if own.is_some() { Some(Source { norm: self.floats(&n("attn_compressor_norm"), HD)?, find: self.bf16(&[(n("indexer.attn_k"), 128)], HD, 0)?.w, fnorm: self.floats(&n("indexer.k_norm"), 128)? }) } else { None },
            gate: self.bf16(&[(n("ffn_gate_inp"), EXPERTS)], H, 0)?.w, bias: self.floats(&format!("blk.{b}.exp_probs_b.bias"), EXPERTS)?, bias_pictures: self.floats(&format!("blk.{b}.exp_probs_b_vl.bias"), EXPERTS)?,
            shared: [self.k5(&[(n("ffn_gate_shexp"), M), (n("ffn_up_shexp"), M)], H)?, self.k5(&[(n("ffn_down_shexp"), H)], M)?], kind,
        })
    }
}

impl Loader<'_> {
    /// Rows of bf16 as 8 bits with a scale for each 32.
    fn round(&mut self, parts: &[(String, usize)], k: usize) -> Result<Part, String> {
        let n = parts.iter().map(|p| p.1).sum();
        let (to, mut at, step) = (self.v.get(n * k / 32 * 34), 0, (8 << 20) / k);
        for (name, rows) in parts {
            self.is(name, gguf::BF16, k, *rows)?;
            for from in (0..*rows).step_by(step) { self.jobs.push(Job::Round { name: name.clone(), k, from, rows: step.min(rows - from), to, n, at }); }
            at += rows;
        }
        Ok(Part { w: to, n: n as i32, at: 0 })
    }
}
/// For every expert of the model, layer by layer, then for those of the guesser: 255 times the root of how often it is used.
static USAGE: &[u8; BLOCKS * EXPERTS + GUESS_LAYERS * GE] = include_bytes!("usage.bin");
fn share(x: &u8) -> f32 { (*x as f32 / 255.0).powi(2) }

// Touch the empty expert mapping on several cores. Otherwise HIP's
// registration thread has to fault in almost 80 GiB of pages on its own.
fn prepare_experts(bytes: &mut [u8]) {
    if cfg!(target_os = "linux") && std::env::var("PYROCLAST_DEEPSEEK_PREFAULT").as_deref() == Ok("1") {
        let cores = std::thread::available_parallelism().map_or(1, usize::from);
        prefault(bytes, cores.min(8));
    }
}

fn prefault(bytes: &mut [u8], workers: usize) {
    if bytes.is_empty() || workers < 2 { return; }
    let span = bytes.len().div_ceil(workers).next_multiple_of(2 << 20);
    std::thread::scope(|scope| {
        for region in bytes.chunks_mut(span) {
            // If a worker cannot start, HIP will fault in its pages as usual.
            let _ = std::thread::Builder::new().spawn_scoped(scope, move || {
                for page in region.chunks_mut(4096) {
                    // This store is for the page fault even though the byte
                    // is already zero. Each worker owns disjoint pages.
                    unsafe { std::ptr::write_volatile(&mut page[0], 0); }
                }
            });
        }
    });
}

#[test]
fn prefault_covers_partial_last_pages() {
    let mut bytes = vec![0xA5; (5 << 20) + 1];
    prefault(&mut bytes, 3);
    for (i, &v) in bytes.iter().enumerate() { assert_eq!(v, if i % 4096 == 0 { 0 } else { 0xA5 }); }
    prefault(&mut [], 8);
}

impl Draft {
    /// `held`: the experts that get a place in VRAM; the others are left out when they are chosen.
    fn load(g: &Gguf, threads: usize, held: Vec<u32>) -> Result<(Draft, usize), String> {
        match g.meta.get("general.architecture") { Some(gguf::Value::Str(s)) if s == b"dflash" => {} a => return Err(format!("this file is not DeepSeek's guesser but {a:?}")) }
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new() };
        let experts = l.v.get(held.len() * GSLOT);
        let mut blocks = vec![];
        for b in 0..GUESS_LAYERS {
            let n = |s: &str| format!("blk.{b}.{s}.weight");
            for which in 0..3 { let t = g.tensor(&exps(b, which))?; let k = if which == 2 { M } else { H }; if t.ty != gguf::MXFP4 || t.dims != [k, N / k, GE] { return Err(format!("{}: experts of type {} {:?} are not supported", t.name, t.ty, t.dims)); } }
            let mut table = vec![-1i32; GE];
            for (i, &x) in held.iter().enumerate() { if x as usize / GE == b { table[x as usize % GE] = i as i32; for which in 0..3 { l.jobs.push(Job::Guess { b, which, e: x as usize % GE, to: experts + (i * GSLOT) as Ptr }); } } }
            let gate: Vec<u16> = { l.is(&n("ffn_gate_inp"), gguf::F32, H, GE)?; g.floats(&n("ffn_gate_inp"))?.iter().map(|x| (x.to_bits().saturating_add(0x8000) >> 16) as u16).collect() };
            blocks.push(DraftBlock {
                attn: l.half(b, "attn")?, ffn: l.half(b, "ffn")?, first: [l.round(&[(n("attn_q_a"), QR)], H)?, l.bf16(&[(n("attn_kv"), HD)], H, QR)?],
                qn: l.floats(&n("attn_q_a_norm"), QR)?, kn: l.floats(&n("attn_kv_a_norm"), HD)?, query: l.round(&[(n("attn_q_b"), 64 * HD)], QR)?.w,
                outa: l.round(&[(n("attn_output_a"), 8 * 1024)], 4096)?.w, outb: l.round(&[(n("attn_output_b"), H)], 8 * 1024)?.w, sinks: l.floats(&n("attn_sinks"), 64)?,
                gate: l.dev(&gate), bias: l.floats(&format!("blk.{b}.exp_probs_b.bias"), GE)?, shared: [l.round(&[(n("ffn_gate_shexp"), M), (n("ffn_up_shexp"), M)], H)?.w, l.round(&[(n("ffn_down_shexp"), H)], M)?.w], table: l.dev(&table),
            });
        }
        l.is("markov_w1.weight", gguf::BF16, 256, VOCAB)?;
        let (w1, w1_dev) = gpu_host(VOCAB * 512)?;
        { let mut buf = Aligned::new(); let d = g.read(g.tensor("markov_w1.weight")?, 0, VOCAB * 256, &mut buf)?; unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), w1, d.len()) }; }
        let d = Draft { main: l.round(&[("fc.weight".into(), H)], 3 * H)?.w, main_norm: l.floats("enc.output_norm.weight", H)?, blocks, norm: l.floats("output_norm.weight", H)?, w1: w1_dev, w2: l.round(&[("markov_w2.weight".into(), VOCAB)], 256)?.w, conf: l.floats("conf_proj.weight", H + 256)?, experts, held };
        run_all(g, std::mem::take(&mut l.jobs), threads, &Store::none(), &[], std::ptr::null_mut(), false)?;
        Ok((d, l.v.total))
    }
}

/// Runs the jobs in file order, so the drive sees long sequential runs. `together`: expert by expert, if they need a place only until they are whole.
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, kinds: &[Kind], embed: *mut u8, together: bool) -> Result<(), String> {
    let key = |j: &Job| {
        let (n, f) = match j { Job::Q8 { name, from, .. } | Job::K5 { name, from, .. } | Job::Round { name, from, .. } => (name.clone(), *from), Job::Guess { b, which, e, .. } => (exps(*b, *which), *e), Job::Same { name, .. } => (name.clone(), 0), Job::Embed { from, .. } => ("token_embd.weight".into(), *from), Job::Experts { b, which, e0, .. } => (exps(*b, *which), *e0) };
        let t = g.tensor(&n).unwrap();
        (t.file, t.off, f)
    };
    if together { jobs.sort_by_key(|j| if let Job::Experts { b, which, e0, .. } = j { (*b, *e0, *which) } else { (0, 0, 0) }); } else { jobs.sort_by_cached_key(key); }
    let (next, err, em) = (AtomicUsize::new(0), Mutex::new(None), embed as usize);
    std::thread::scope(|sc| for _ in 0..threads {
        sc.spawn(|| {
            hip::bind_thread();
            let s = Stream::new();
            let stage = hip::host_alloc(STAGE, false);
            let mut buf = Aligned::new();
            while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                if let Err(e) = run(g, j, &mut buf, stage, &s, store, kinds, em as *mut u8) { *err.lock().unwrap() = Some(e); break; }
            }
            s.sync();
            hip::host_free(stage);
        });
    });
    match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
}
const STAGE: usize = 24 << 20;

#[allow(clippy::too_many_arguments)]
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, kinds: &[Kind], embed: *mut u8) -> Result<(), String> {
    match j {
        Job::Q8 { name, k, from, rows, to, n, at } => {
            let d = g.read(g.tensor(name)?, from * k, rows * k, buf)?;
            let sc = unsafe { stage.add(rows * k) };
            for (i, x) in d.chunks_exact(34).enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), sc.add(i * 2), 2); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), stage.add(i * 32), 32); }
            }
            s.copy_h2d(to + ((at + from) * k) as Ptr, stage, rows * k);
            s.copy_h2d(to + (n * k + (at + from) * k / 16) as Ptr, sc, rows * k / 16);
            s.sync();
        }
        Job::K5 { name, k, from, rows, to, n, at } => {
            let d = g.read(g.tensor(name)?, from * k, rows * k, buf)?;
            let part = kq::parts(stage, rows * k);
            for (i, b) in d.chunks_exact(kq::bytes(gguf::Q5_K)).enumerate() { unsafe { kq::store(gguf::Q5_K, &kq::read(gguf::Q5_K, b), part, i, |c| i * 8 + c) }; }
            let (all, first) = (n * k, at * k);
            for (i, (o, per)) in [(0, 2), (kq::sc_at(all), 16), (kq::sup_at(all), 64), (kq::ext_at(all), 8)].into_iter().enumerate() { s.copy_h2d(*to + (o + first / per) as Ptr, part[i], rows * k / per); }
            s.sync();
        }
        Job::Same { name, to } => {
            let t = g.tensor(name)?;
            let d = g.read(t, 0, t.count(), buf)?;
            for (i, x) in d.chunks(STAGE).enumerate() {
                unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), stage, x.len()) };
                s.copy_h2d(to + (i * STAGE) as Ptr, stage, x.len());
                s.sync();
            }
        }
        Job::Round { name, k, from, rows, to, n, at } => {
            let d = g.read(g.tensor(name)?, from * k, rows * k, buf)?;
            let sc = unsafe { stage.add(rows * k) } as *mut u16;
            for (i, x) in d.chunks_exact(64).enumerate() {
                let v: [f32; 32] = std::array::from_fn(|j| gguf::bf16_to_f32(u16::from_le_bytes([x[2 * j], x[2 * j + 1]])));
                let s = gguf::f32_to_f16(v.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
                let up = if s == 0 { 0.0 } else { gguf::f16_to_f32(s).recip() };
                unsafe { *sc.add(i) = s; for (j, v) in v.iter().enumerate() { *(stage.add(i * 32 + j) as *mut i8) = (v * up).round().clamp(-127.0, 127.0) as i8; } }
            }
            s.copy_h2d(to + ((at + from) * k) as Ptr, stage, rows * k);
            s.copy_h2d(to + (n * k + (at + from) * k / 16) as Ptr, sc as _, rows * k / 16);
            s.sync();
        }
        Job::Guess { b, which, e, to } => {
            let d = g.read(g.tensor(&exps(*b, *which))?, e * N, N, buf)?;
            let sc = unsafe { stage.add(N / 2) };
            for (i, x) in d.chunks_exact(17).enumerate() { unsafe { *sc.add(i) = x[0]; std::ptr::copy_nonoverlapping(x.as_ptr().add(1), stage.add(i * 16), 16); } }
            s.copy_h2d(to + (which * N / 2) as Ptr, stage, N / 2);
            s.copy_h2d(to + (GSLOT / 17 * 16 + which * N / 32) as Ptr, sc, N / 32);
            s.sync();
        }
        Job::Embed { from, rows } => {            let d = g.read(g.tensor("token_embd.weight")?, from * H, rows * H, buf)?;
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), embed.add(from * H / 32 * 34), d.len()) };
        }
        Job::Experts { b, which, e0, e1 } => {
            let (kind, t) = (kinds[*b], g.tensor(&exps(*b, *which))?);
            let d = g.read(t, e0 * N, (e1 - e0) * N, buf)?;
            for (e, x) in (*e0..*e1).zip(d.chunks_exact(t.bytes_of(N))) {
                let id = b * EXPERTS + e;
                unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), store.load_to(id).add([0, kind.up_at(), kind.down_at()][*which]), x.len()) };
                store.loaded(id, kind.size(), stage, s);
            }
        }
    }
    Ok(())
}

impl Model {
    /// Whether this file is one this loader knows; says what is wrong with it.
    fn check(g: &Gguf) -> Result<(), String> {
        match g.meta.get("general.architecture") { Some(gguf::Value::Str(s)) if s == b"deepseek41" => {} a => return Err(format!("this file is not a DeepSeek V4.1 model but {a:?}")) }
        for (k, want) in [("block_count", BLOCKS), ("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", 6), ("expert_feed_forward_length", M), ("expert_gating_func", 4), ("attention.head_count", 64), ("attention.key_length", HD), ("attention.q_lora_rank", QR),
            ("attention.sliding_window", 128), ("attention.indexer.head_count", 32), ("attention.indexer.key_length", 128), ("attention.indexer.top_k", 512), ("attention.indexer.candidate_block_size", 8), ("attention.indexer.candidate_top_k_blocks", 2048),
            ("attention.indexer.candidate_source_layer", OFFERS), ("attention.output_group_count", 8), ("attention.output_lora_rank", 1024), ("hyper_connection.count", 4), ("hyper_connection.sinkhorn_iterations", 20), ("rope.scaling.original_context_length", 65536)] {
            if g.int(&format!("deepseek41.{k}")) != Some(want as i64) { return Err(format!("deepseek41.{k} is not {want}: only DeepSeek V4.1 Flash is supported")); }
        }
        let lists: [(&str, Vec<i64>); 3] = [("attention.kv_source_layers", SOURCES.iter().map(|s| s.0 as i64).collect()), ("attention.indexer.source_layers", FINDERS.iter().map(|&s| s as i64).collect()), ("ple.layers", TABLES.iter().map(|&s| s as i64).collect())];
        for (k, want) in lists {
            if !matches!(g.meta.get(&format!("deepseek41.{k}")), Some(gguf::Value::Ints(v)) if *v == want) { return Err(format!("deepseek41.{k} is not {want:?}: only DeepSeek V4.1 Flash is supported")); }
        }
        Ok(())
    }
    /// The table of word groups, in whichever file it is.
    pub fn table(g: &Gguf, t: &Table) -> Result<Rows, String> {
        let x = g.tensor("per_layer_token_embd.weight").map_err(|_| "the word table is missing: a file with \"Engram\" in its name belongs beside the model".to_string())?;
        if x.ty != gguf::IQ4_NL || x.dims != [256, t.rows] { return Err(format!("{}: expected type {} [256, {}], found type {} {:?}", x.name, gguf::IQ4_NL, t.rows, x.ty, x.dims)); }
        Rows::open(Place { path: g.paths[x.file].clone(), off: x.off, row: x.bytes_of(256), rows: t.rows })
    }
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize) -> Result<Model, String> {
        Model::check(g)?;
        let table = Table::load(g)?;
        let rows = Model::table(g, &table)?;
        eprintln!("  the word table ({:.0} GiB) stays on the drive: {:.0} thousand reads per second", (table.rows * rows.row()) as f64 / (1u64 << 30) as f64, rows.speed / 1000.0);
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new() };
        let blocks = (0..BLOCKS).map(|b| l.block(b)).collect::<Result<Vec<_>, _>>()?;
        let head = l.k5(&[("output.weight".into(), VOCAB)], H)?;
        let norm = l.floats("output_norm.weight", H)?;
        let turns = [l.dev(&super::plain::turns(false)), l.dev(&super::plain::turns(true))];
        l.is("token_embd.weight", gguf::Q8_0, H, VOCAB)?;
        for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Embed { from, rows: 4096.min(VOCAB - from) }); }
        let (t, n) = (std::time::Instant::now(), VOCAB * H / 32 * 34);
        let (embed, embed_dev) = gpu_host(n)?;
        mem::told(n, 0, t);
        let (later, now) = std::mem::take(&mut l.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        run_all(g, now, threads, &Store::none(), &[], embed, false)?;
        let ctx = g.int("deepseek41.context_length").unwrap_or(1 << 20) as usize;
        let classes = crate::store::Sizes::of(&blocks.iter().map(|b| b.kind.size()).collect::<Vec<_>>());
        let (draft, more) = match draft {
            None => (None, (0, 0)),
            Some(d) => {
                let most = std::env::var("PYROCLAST_GUESS_EXPERTS").ok().and_then(|x| x.parse().ok()).unwrap_or(96).min(GUESS_LAYERS * GE); // of 384: they are 84% of what it uses, and the VRAM of the others is worth more to the model
                let often = &USAGE[BLOCKS * EXPERTS..];
                let mut best: Vec<u32> = (0..often.len() as u32).collect();
                best.sort_by_key(|&e| std::cmp::Reverse(often[e as usize]));
                best.truncate(most);
                let (d, vram) = Draft::load(d, threads, best)?;
                (Some(d), (vram, VOCAB * 512))
            }
        };
        Ok(Model { draft, classes, blocks, head, norm, turns, table, rows, store: Store::none(), names: vec![], source: None, later, host: n + crate::rows::CACHE + more.1, embed_dev, ctx, vram: l.v.total + more.0 })
    }
    fn kinds(&self) -> Vec<Kind> { self.blocks.iter().map(|b| b.kind).collect() }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    /// Those in `skip` stay on the SSD.
    pub fn load_experts(&mut self, g: &Gguf, threads: usize, places: usize, direct: Vec<Ptr>, skip: &[bool]) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        let (sizes, class) = (self.places(), (0..all).map(|e| self.class(e)).collect());
        let group = sizes.group() * if places < all { 1 } else { 8 };
        self.store = Store::sized_with(sizes, class, places, group, 3, direct, skip.contains(&true), prepare_experts)?;
        mem::told(self.store.sizes.at(self.store.locked), self.store.places - self.store.locked, t);
        let mut jobs = std::mem::take(&mut self.later);
        if self.store.on_ssd {
            self.source = Some(g.twin()?);
            self.store.pieces = PIECES;
            self.names = (0..BLOCKS * 3).map(|i| exps(i / 3, i % 3)).collect();
            jobs = jobs.into_iter().flat_map(|j| match j {
                Job::Experts { b, which, e0, e1 } => (e0..e1).filter(|e| !skip[b * EXPERTS + e]).map(|e| Job::Experts { b, which, e0: e, e1: e + 1 }).collect(),
                j => vec![j],
            }).collect();
        }
        run_all(g, jobs, threads, &self.store, &self.kinds(), std::ptr::null_mut(), places < all)
    }
    /// Loads part `which` of expert `id` into its place in RAM, by itself: halves of its three matrices, then whole ones (see PIECES).
    pub fn load_part(&self, g: &Gguf, id: usize, which: usize, buf: &mut Aligned, s: &Stream) -> Result<(), String> {
        let small = PIECES[0] as usize;
        let (m, from, n) = if which < small { (which / 2, which % 2 * (N / 2), N / 2) } else { (which - small, 0, N) };
        let (b, e) = (id / EXPERTS, id % EXPERTS);
        let (kind, t) = (self.blocks[b].kind, g.tensor(&self.names[b * 3 + m])?);
        let d = g.read(t, e * N + from, n, buf)?;
        unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), self.store.load_to(id).add([0, kind.up_at(), kind.down_at()][m] + t.bytes_of(from)), d.len()) };
        self.store.loaded(id, kind.size(), std::ptr::null_mut(), s);
        Ok(())
    }
    pub fn all(&self) -> usize { MOE * EXPERTS }
    pub fn moe_blocks(&self) -> Vec<usize> { (0..BLOCKS).collect() }
    pub fn code(&self) -> &'static [u8] { hip::gpu().deepseek() }
    pub fn slot(&self) -> usize { SLOT }
    /// The layers differ by a third: places come in classes.
    pub fn places(&self) -> crate::store::Sizes { self.classes.1.clone() }
    pub fn class(&self, id: usize) -> u8 { self.classes.0[id / EXPERTS] }
    pub fn size(&self, id: usize) -> usize { self.blocks[id / EXPERTS].kind.size() }
    /// See `Lists`: the kernels need no expert's number.
    pub fn mark(&self) -> u32 { 0 }
    pub fn cost(&self) -> (f64, f64) { super::experts::COST }
    /// The share of words for which a layer chooses each expert, counted in answers about many things in several languages.
    pub fn usual() -> Option<Vec<f32>> { Some(USAGE[..BLOCKS * EXPERTS].iter().map(share).collect()) }
    pub fn timed(&self) -> Option<(f64, f64)> { None }
    pub fn weights(&self, id: usize) -> E { E { p: self.expert(id), kind: self.blocks[id / EXPERTS].kind } }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
}
