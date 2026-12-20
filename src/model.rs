// Loading NemoChonk: dense weights to VRAM, all 14336 experts to page-locked RAM, and the plan of the 40 blocks.
use crate::cpu::{pack2, SLOT, W_NIB, W_SCL};
use crate::gguf::{self, f32_to_f16, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream};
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

/// A Q8 matrix in VRAM: int8 [n][k], then one f16 scale per 32 columns.
#[derive(Clone, Copy, Default)]
pub struct Mat { pub w: Ptr, pub s: Ptr, pub k: usize, pub n: usize }
impl Mat { pub fn bytes(&self) -> usize { self.n * self.k / 32 * 34 } }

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
pub struct Draft { pub e_norm: Ptr, pub h_norm: Ptr, pub join: Mat, pub attn_norm: Ptr, pub attn: Attn, pub ffn_norm: Ptr, pub moe: Moe, pub norm: Ptr }

pub struct Model {
    pub draft: Option<Draft>,
    pub blocks: Vec<Block>,
    pub head: Mat,
    pub head_read: ReadOp,
    pub experts: *const u8, // [mi * 512 + e] slots
    pub locked: usize,      // so many of them, from the first on, are page-locked: the GPU fetches those by itself
    pub embed_dev: Ptr,       // page-locked Q8_0 rows, 96 x 34 bytes each, as the GPU addresses them
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

/// Bump allocator over 64 MiB VRAM blocks.
pub struct Vram { cur: Ptr, left: usize, pub total: usize }
impl Vram {
    pub fn new() -> Vram { Vram { cur: 0, left: 0, total: 0 } }
    pub fn get(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        if n >= 8 << 20 { self.total += n; return hip::malloc(n); }
        if n > self.left { self.cur = hip::malloc(64 << 20); self.left = 64 << 20; self.total += 64 << 20; }
        let p = self.cur;
        self.cur += n as Ptr;
        self.left -= n;
        p
    }
}

enum Job {
    /// rows of a Q8_0 tensor -> rows of a device matrix
    Q8 { name: String, from: usize, rows: usize, to: Mat, at: usize },
    /// experts e0..e1 of one layer; which = 0 for W1, 1 for W2
    Experts { name: String, mi: usize, e0: usize, e1: usize, which: usize },
    Embed { from: usize, rows: usize },
}

struct Loader<'a> { g: &'a Gguf, jobs: Vec<Job>, v: Vram, s: Stream }
impl Loader<'_> {
    fn dev(&mut self, bytes: &[u8]) -> Ptr {
        let p = self.v.get(bytes.len());
        self.s.copy_h2d(p, bytes.as_ptr(), bytes.len());
        self.s.sync();
        p
    }
    fn floats(&mut self, name: &str) -> Result<Ptr, String> {
        let v = self.g.floats(name)?;
        Ok(self.dev(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }))
    }
    /// Stacks Q8_0 tensors with the same number of columns into one matrix.
    fn mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let n: usize = names.iter().map(|x| x.1).sum();
        let w = self.v.get(n * k / 32 * 34);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n };
        let mut at = 0;
        for (name, rows) in names {
            if name.is_empty() { at += rows; continue; } // unused rows that only keep the layout
            let t = self.g.tensor(name)?;
            if t.ty != gguf::Q8_0 || t.dims[0] != k || t.count() != k * rows { return Err(format!("{name}: expected Q8_0 {k} x {rows}, found type {} {:?}", t.ty, t.dims)); }
            let step = (8 << 20) / k;
            for from in (0..*rows).step_by(step) {
                self.jobs.push(Job::Q8 { name: name.clone(), from, rows: step.min(rows - from), to: m, at: at + from });
            }
            at += rows;
        }
        Ok(m)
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
        let gate = self.g.floats(&n("ffn_gate_inp"))?;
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
            s1: self.mat(&[(n("ffn_up_shexp"), 4096)], H)?, s2: self.mat(&[(n("ffn_down_shexp"), H)], 4096)?,
            norm: self.floats(&n("ffn_routed_norm"))?, read,
        })
    }
    fn experts(&mut self, b: usize, mi: usize) -> Result<(), String> {
        for (which, t) in ["ffn_up_exps", "ffn_down_exps"].iter().enumerate() {
            let name = format!("blk.{b}.{t}.weight");
            let x = self.g.tensor(&name)?;
            if x.ty != gguf::MXFP4 || x.count() != 768 * 4096 * EXPERTS { return Err(format!("{name}: expected MXFP4 experts")); }
            for e0 in (0..EXPERTS).step_by(8) { self.jobs.push(Job::Experts { name: name.clone(), mi, e0, e1: e0 + 8, which }); }
        }
        Ok(())
    }
    /// Reads everything that was planned, in file order, so the drive sees long sequential runs.
    fn run(&mut self, threads: usize, experts: *mut u8, embed: *mut u8) -> Result<(), String> {
        let g = self.g;
        let mut jobs = std::mem::take(&mut self.jobs);
        let key = |j: &Job| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), from * 1000), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Embed { from, .. } => ("token_embd.weight", *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) };
        jobs.sort_by_key(key);
        let next = AtomicUsize::new(0);
        let err: Mutex<Option<String>> = Mutex::new(None);
        let (ex, em) = (experts as usize, embed as usize);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    hip::bind_thread();
                    let s = Stream::new();
                    let stage = hip::host_alloc(9 << 20, false);
                    let mut buf = Aligned::new();
                    while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                        if let Err(e) = run(g, j, &mut buf, stage, &s, ex as *mut u8, em as *mut u8) { *err.lock().unwrap() = Some(e); break; }
                    }
                    s.sync();
                    hip::host_free(stage);
                });
            }
        });
        match err.into_inner().unwrap() { Some(e) => Err(e), None => Ok(()) }
    }
    fn vec3(&self, name: &str) -> Result<[f32; 3], String> { self.g.floats(name)?.try_into().map_err(|_| format!("{name}: expected 3 values")) }
    fn read(&mut self, r: &str, norm: &str) -> Result<ReadOp, String> { Ok(ReadOp { r: self.vec3(r)?, norm: self.floats(norm)? }) }
    fn write(&self, p: &str) -> Result<WriteOp, String> {
        let m = self.g.floats(&format!("{p}_mix.weight"))?;
        Ok(WriteOp { wr: self.vec3(&format!("{p}_write.weight"))?, rt: [m[0], m[4], m[8]] })
    }
}

impl Model {
    pub fn load(g: &Gguf, draft: Option<&Gguf>, threads: usize) -> Result<Model, String> {
        match g.meta.get("general.architecture") {
            Some(gguf::Value::Str(s)) if s == b"nemochonk" => {}
            a => return Err(format!("Pyroclast only runs the nemochonk architecture, this file is {a:?}")),
        }
        for (k, want) in [("block_count", BLOCKS), ("embedding_length", H), ("expert_count", EXPERTS), ("expert_used_count", 10)] {
            if g.int(&format!("nemochonk.{k}")).is_some_and(|v| v as usize != want) { return Err(format!("nemochonk.{k} is not {want}: only NemoChonk Nano 95B is supported")); }
        }
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new() };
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
                let proj = l.mat(&[(n("attn_q"), 3072), (n("attn_k"), 9216), (n("attn_v"), 4608), (n("attn_gate"), 1536), (n("ssm_alpha"), 24), (n("ssm_beta"), 72)], H)?;
                let ssm_a = if g.tensors.contains_key(&n("ssm_a")) { n("ssm_a") } else { format!("blk.{b}.ssm_a") };
                Mixer::Gdp(Gdp {
                    proj, out: l.mat(&[(n("attn_output"), H)], 1536)?, conv: l.floats(&n("ssm_conv1d"))?, a: l.floats(&ssm_a)?,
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
        let head = l.mat(&[("output.weight".into(), VOCAB)], H)?;
        let head_read = l.read("hc_head_read.weight", "output_norm.weight")?;
        for from in (0..VOCAB).step_by(4096) { l.jobs.push(Job::Embed { from, rows: 4096 }); }

        let t = std::time::Instant::now();
        let layers = MOE + draft.is_some() as usize; // the draft head's experts come last
        // Windows limits how much RAM one program may page-lock (76 GiB on a PC with 96, about 46.5 on one with 64). What the GPU
        // reads directly comes first, then the experts: they are only ever copied. If not all fit, the draft head's stay behind,
        // which reading a prompt never needs.
        let n = VOCAB * 96 * 34;
        let embed = big_host(n)?;
        let embed_dev = hip::host_register(embed, n).map_err(|e| format!("page-locking RAM: {e}"))?;
        let experts = big_host(layers * EXPERTS * SLOT)?;
        let locked = lock(experts, layers, EXPERTS * SLOT, ENGINE_PINS) * EXPERTS;
        eprintln!("  page-locked {:.1} GiB of RAM in {:.1} s{}", (locked * SLOT + n) as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f32(),
            if locked < layers * EXPERTS { format!("; OS allows no more, {} experts take a detour", layers * EXPERTS - locked) } else { String::new() });
        l.run(threads, experts, embed)?;
        let mut vram = l.v.total;
        let draft = match draft { None => None, Some(g) => { let (d, n) = Draft::load(g, threads, experts)?; vram += n; Some(d) } };
        let eps = match g.meta.get("nemochonk.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        let ctx = g.int("nemochonk.context_length").unwrap_or(1 << 20) as usize;
        Ok(Model { draft, blocks, head, head_read, embed_dev, experts, locked, eps, ctx, vram })
    }
    pub fn expert(&self, id: usize) -> *const u8 { unsafe { self.experts.add(id * SLOT) } }
}

impl Draft {
    fn load(g: &Gguf, threads: usize, experts: *mut u8) -> Result<(Draft, usize), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new() };
        let d = Draft {
            e_norm: l.floats(&n("nextn.enorm"))?, h_norm: l.floats(&n("nextn.hnorm"))?, join: l.mat(&[(n("nextn.eh_proj"), H)], 2 * H)?, attn_norm: l.floats(&n("attn_norm"))?,
            attn: l.attn(b, 0)?, ffn_norm: l.floats(&n("ffn_norm"))?, moe: l.moe(b, 0, false)?, norm: l.floats(&n("nextn.shared_head_norm"))?,
        };
        l.experts(b, MOE)?;
        l.run(threads, experts, std::ptr::null_mut())?;
        Ok((d, l.v.total))
    }
}

const ENGINE_PINS: usize = 1 << 30; // more than the loader's and the engine's own page-locked buffers take
/// RAM in whole pages, to be page-locked.
pub fn big_host(n: usize) -> Result<*mut u8, String> {
    let p = unsafe { crate::platform::alloc(n) };
    if p.is_null() { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    Ok(p)
}
/// Page-locks `parts` pieces of `each` bytes from `p` on, as long as Windows allows it and would allow `spare` bytes more.
/// Returns how many it got.
pub fn lock(p: *mut u8, parts: usize, each: usize, spare: usize) -> usize {
    assert!(each % 4096 == 0);
    let Ok(hold) = big_host(spare) else { return 0 };
    let held = hip::host_register(hold, spare).is_ok();
    let n = if held { (0..parts).take_while(|i| hip::host_register(unsafe { p.add(i * each) }, each).is_ok()).count() } else { 0 };
    if held { hip::host_unregister(hold); }
    unsafe { crate::platform::free(hold, spare) };
    n
}
fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, experts: *mut u8, embed: *mut u8) -> Result<(), String> {
    match j {
        Job::Q8 { name, from, rows, to, at } => {
            let k = to.k;
            let d = g.read(g.tensor(name)?, from * k, rows * k, buf)?;
            let nb = rows * k / 32;
            let sc = unsafe { stage.add(rows * k) };
            for b in 0..nb {
                unsafe {
                    std::ptr::copy_nonoverlapping(d.as_ptr().add(b * 34), sc.add(b * 2), 2);
                    std::ptr::copy_nonoverlapping(d.as_ptr().add(b * 34 + 2), stage.add(b * 32), 32);
                }
            }
            s.copy_h2d(to.w + (at * k) as Ptr, stage, rows * k);
            s.copy_h2d(to.s + (at * k / 32 * 2) as Ptr, sc, nb * 2);
            s.sync();
        }
        Job::Experts { name, mi, e0, e1, which } => {
            let n = 768 * 4096;
            let d = g.read(g.tensor(name)?, e0 * n, (e1 - e0) * n, buf)?;
            for e in *e0..*e1 {
                let src = &d[(e - e0) * (W_NIB + W_SCL)..];
                let dst = unsafe { experts.add((mi * EXPERTS + e) * SLOT + which * (W_NIB + W_SCL)) };
                if *which == 1 { unsafe { pack2(src.as_ptr(), dst) }; continue; }
                for b in 0..W_SCL {
                    unsafe {
                        *dst.add(W_NIB + b) = src[b * 17];
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(b * 17 + 1), dst.add(b * 16), 16);
                    }
                }
            }
        }
        Job::Embed { from, rows } => {
            let d = g.read(g.tensor("token_embd.weight")?, from * H, rows * H, buf)?;
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), embed.add(from * 96 * 34), d.len()) };
        }
    }
    Ok(())
}
