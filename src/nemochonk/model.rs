// Loading NemoChonk: dense weights to VRAM, all 14336 experts to page-locked RAM, and the plan of the 40 blocks.
use super::experts::{pack2, SLOT, W_NIB, W_SCL};
use crate::gguf::{self, f32_to_f16, Aligned, Gguf};
use crate::hip::{self, Ptr, Stream};
pub use crate::mem::Vram;
use crate::mem::{self, gpu_host};
use crate::store::Store;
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
/// The keep16 cut: some quants (unsloth's) keep tensors this small at F32; mat() converts them instead of refusing.
const KEEP16: usize = 65_536;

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
    pub store: Store,         // the experts in RAM, by mi * 512 + e
    later: [Vec<Job>; 2],     // what loads them, for the model and for the draft head
    pub host: usize,          // bytes of RAM the rest takes
    pub embed_dev: Ptr,       // page-locked Q8_0 rows, 96 x 34 bytes each, as the GPU addresses them
    pub eps: f32,
    pub ctx: usize,
    pub vram: usize,
}
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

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
    /// Tensors the file keeps at F32 and no bigger than KEEP16 convert here, so every row of a Mat is Q8_0 however it shipped.
    fn mat(&mut self, names: &[(String, usize)], k: usize) -> Result<Mat, String> {
        let n: usize = names.iter().map(|x| x.1).sum();
        let w = self.v.get(n * k / 32 * 34);
        let m = Mat { w, s: w + (n * k) as Ptr, k, n };
        let mut at = 0;
        for (name, rows) in names {
            if name.is_empty() { at += rows; continue; } // unused rows that only keep the layout
            let t = self.g.tensor(name)?;
            let convert = t.ty == gguf::F32 && t.count() <= KEEP16;
            if t.dims[0] != k || t.count() != k * rows || (t.ty != gguf::Q8_0 && !convert) {
                return Err(format!("{name}: expected Q8_0 {k} x {rows}, found type {} {:?}", t.ty, t.dims));
            }
            if convert {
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
    /// Reads everything that was planned but the experts, whose jobs it returns.
    fn run(&mut self, threads: usize, embed: *mut u8) -> Result<Vec<Job>, String> {
        let (later, now) = std::mem::take(&mut self.jobs).into_iter().partition(|j| matches!(j, Job::Experts { .. }));
        run_all(self.g, now, threads, &Store::none(), embed, false)?;
        Ok(later)
    }
    fn vec3(&self, name: &str) -> Result<[f32; 3], String> { self.g.floats(name)?.try_into().map_err(|_| format!("{name}: expected 3 values")) }
    fn read(&mut self, r: &str, norm: &str) -> Result<ReadOp, String> { Ok(ReadOp { r: self.vec3(r)?, norm: self.floats(norm)? }) }
    fn write(&self, p: &str) -> Result<WriteOp, String> {
        let m = self.g.floats(&format!("{p}_mix.weight"))?;
        Ok(WriteOp { wr: self.vec3(&format!("{p}_write.weight"))?, rt: [m[0], m[4], m[8]] })
    }
}

/// Runs the jobs in file order, so the drive sees long sequential runs.
fn run_all(g: &Gguf, mut jobs: Vec<Job>, threads: usize, store: &Store, embed: *mut u8, together: bool) -> Result<(), String> {
    let key = |j: &Job| { let (n, f) = match j { Job::Q8 { name, from, .. } => (name.as_str(), from * 1000), Job::Experts { name, e0, .. } => (name.as_str(), *e0), Job::Embed { from, .. } => ("token_embd.weight", *from) }; let t = g.tensor(n).unwrap(); (t.file, t.off, f) };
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
        let host = VOCAB * 96 * 34;
        let (embed, embed_dev) = gpu_host(host)?;
        mem::told(host, 0, t);
        let mut later = [l.run(threads, embed)?, vec![]];
        let mut vram = l.v.total;
        let draft = match draft { None => None, Some(g) => { let (d, n, jobs) = Draft::load(g, threads)?; vram += n; later[1] = jobs; Some(d) } };
        let eps = match g.meta.get("nemochonk.attention.layer_norm_rms_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        let ctx = g.int("nemochonk.context_length").unwrap_or(1 << 20) as usize;
        Ok(Model { draft, blocks, head, head_read, embed_dev, store: Store::none(), later, host, eps, ctx, vram })
    }
    /// Loads the experts into `places` places in RAM; the ones with an address in `direct` end up there, in VRAM, and only there.
    pub fn load_experts(&mut self, g: &Gguf, draft: Option<&Gguf>, threads: usize, places: usize, direct: Vec<Ptr>) -> Result<(), String> {
        let (t, all) = (std::time::Instant::now(), direct.len());
        self.store = Store::new(SLOT, places, if places < all { 64 } else { EXPERTS }, 2, direct)?;
        mem::told(self.store.locked * SLOT, self.store.places - self.store.locked, t);
        let [main, more] = std::mem::take(&mut self.later);
        run_all(g, main, threads, &self.store, std::ptr::null_mut(), places < all)?;
        if let Some(g) = draft { run_all(g, more, threads, &self.store, std::ptr::null_mut(), places < all)?; }
        Ok(())
    }
    /// How many experts there are, the draft head's included.
    pub fn all(&self) -> usize { (MOE + self.draft.is_some() as usize) * EXPERTS }
    pub fn moe_blocks(&self) -> Vec<usize> { self.blocks.iter().enumerate().filter(|b| matches!(b.1.ffn, Ffn::Moe(_))).map(|b| b.0).collect() }
    pub fn code(&self) -> &'static [u8] { crate::hip::gpu().nemochonk() }
    pub fn slot(&self) -> usize { SLOT }
    pub fn size(&self, _id: usize) -> usize { SLOT }
    /// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
    pub fn cost(&self) -> (f64, f64) { super::experts::COST }
    pub fn weights(&self, id: usize) -> *const u8 { self.expert(id) }
    pub fn expert(&self, id: usize) -> *const u8 { self.store.at(id) }
}

impl Draft {
    fn load(g: &Gguf, threads: usize) -> Result<(Draft, usize, Vec<Job>), String> {
        let b = BLOCKS;
        let n = |s: &str| format!("blk.{b}.{s}.weight");
        let mut l = Loader { g, jobs: vec![], v: Vram::new(), s: Stream::new() };
        let d = Draft {
            e_norm: l.floats(&n("nextn.enorm"))?, h_norm: l.floats(&n("nextn.hnorm"))?, join: l.mat(&[(n("nextn.eh_proj"), H)], 2 * H)?, attn_norm: l.floats(&n("attn_norm"))?,
            attn: l.attn(b, 0)?, ffn_norm: l.floats(&n("ffn_norm"))?, moe: l.moe(b, 0, false)?, norm: l.floats(&n("nextn.shared_head_norm"))?,
        };
        l.experts(b, MOE)?;
        let later = l.run(threads, std::ptr::null_mut())?;
        Ok((d, l.v.total, later))
    }
}

fn run(g: &Gguf, j: &Job, buf: &mut Aligned, stage: *mut u8, s: &Stream, store: &Store, embed: *mut u8) -> Result<(), String> {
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
                let id = mi * EXPERTS + e;
                let dst = unsafe { store.load_to(id).add(which * (W_NIB + W_SCL)) };
                if *which == 1 { unsafe { pack2(src.as_ptr(), dst) }; store.loaded(id, SLOT, stage, s); continue; }
                for b in 0..W_SCL {
                    unsafe {
                        *dst.add(W_NIB + b) = src[b * 17];
                        std::ptr::copy_nonoverlapping(src.as_ptr().add(b * 17 + 1), dst.add(b * 16), 16);
                    }
                }
                store.loaded(id, SLOT, stage, s);
            }
        }
        Job::Embed { from, rows } => {
            let d = g.read(g.tensor("token_embd.weight")?, from * H, rows * H, buf)?;
            unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), embed.add(from * 96 * 34), d.len()) };
        }
    }
    Ok(())
}

/// F32 values as Q8_0 blocks: one f16 scale per 32 (the amax over 127), then rounded values (the rounding of qwen4's as_q8).
fn q8_0(x: &[f32]) -> (Vec<u8>, Vec<u8>) {
    let (mut q, mut d) = (vec![0u8; x.len()], Vec::with_capacity(x.len() / 32 * 2));
    for (b, c) in x.chunks_exact(32).enumerate() {
        let s = f32_to_f16(c.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0);
        let up = gguf::f16_to_f32(s).recip();
        d.extend(s.to_le_bytes());
        for (j, v) in c.iter().enumerate() { q[b * 32 + j] = if s == 0 { 0 } else { (v * up).round().clamp(-127.0, 127.0) as i8 as u8 }; }
    }
    (q, d)
}

#[cfg(test)]
mod tests {
    use super::q8_0;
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
}
