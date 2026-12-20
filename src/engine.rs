// The engine: one sequence, one GPU, all experts in RAM and the busiest ones also in VRAM.
//
// Decode: whole tokens are queued ahead of the GPU. The GPU picks its experts, finds them in its own residency table and
// mails the CPU only the ones that are not in VRAM; a service thread answers through page-locked memory.
// Prefill: up to `chunk` tokens per layer pass on the matrix units; missing experts are split between PCIe and the CPU.
//
// VRAM arena:  [expert slots ->            <- KV blocks of 4096 positions]
use crate::cpu::{self, Pool, SLOT};
use crate::grammar::Rules;
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::model::*;
use crate::picture::{Eyes, Picture};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const KX: usize = 10;
const L: usize = 768;
const I: usize = 4096;
const KV_POS: usize = 4096;
const ABATCH: usize = 128; // prompt tokens per attention batch
const ALL: usize = (MOE + 1) * EXPERTS; // the model's experts, then the draft head's
const DRAFT_WORTH: f32 = 0.5; // a draft expert in VRAM only makes a guess better, a main one saves the CPU its work
const SEEN: usize = 2048; // pairs the draft head attends to
const SHORT: usize = 32768; // the draft head only proposes the most common tokens: the first rows of the output head
const PCIE: f64 = 128.0;
const KV_BLOCK: usize = 8 * KV_POS * 1280;
const TOPN: usize = 2048;
pub const VT: usize = 8; // most tokens in one decode pass: one real token and the guesses
const DRAFTS: usize = 3; // guesses in a row from the draft head; text that was seen before may fill the whole pass
const RING: usize = 9; // recurrent states: one before and one after every token of a pass; kernels know this number too
const AHEAD: u64 = 2;
const CONV: usize = 16896 * 3 * 4;
const SSM: usize = 24 * 64 * 128 * 4;
const STATE: usize = 32 * (CONV + SSM);
const SUB: usize = 2048; // prefill tokens per mixer pass
const TASKS: usize = 16384; // routed (token, expert) pairs per prefill batch
const STAGE: usize = 12; // experts per part of the PCIe staging area, which is a ring of parts
const PARTS: usize = 2; // parts while writing; a prompt borrows more, see `ring_of`
const MAX_PARTS: usize = 12;
const FEWEST: usize = 64; // expert slots that always stay, the staging area included
const CPU_TASKS: usize = 24576; // routed pairs the CPU may take per layer pass

// ---------------------------------------------------------------- kernel arguments (same layout as engine.cpp)
#[repr(C)] #[derive(Clone, Copy)] struct Gemv { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Wide { st: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, wr: [f32; 3], rt: [f32; 3], r1: [f32; 3], r2: [f32; 3], eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, st: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Router { gate: Ptr, dw: Ptr, ds: Ptr, x: Ptr, logits: Ptr, lat: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, bias: Ptr, lat: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Table { table: Ptr, n: u32, pad: u32, idx: [u32; 32], val: [i32; 32] }
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { sw: Ptr, ss: Ptr, sx: Ptr, sy: Ptr, arena: Ptr, route: Ptr, ex: Ptr, ey: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Merge { route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, seq: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: [Ptr; RING], c: Ptr, s: Ptr, ring: i32, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gemm { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gate { gate: Ptr, x: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Group { expert: Ptr, off: u32, cnt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, lat: Ptr, inter: Ptr, part: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PMerge { wts: Ptr, on_gpu: Ptr, part: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGdp { x: Ptr, c: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, conv_in: Ptr, conv_out: Ptr, ssm_in: Ptr, ssm_out: Ptr, o: Ptr, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct AttnA { x: Ptr, kv: Ptr, q: Ptr, iw: Ptr, nw: Ptr, nb: Ptr, y: Ptr, score: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SampleA { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: f32 }

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, xs: i32, os: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Adjust { logits: Ptr, list: Ptr, n: i32, rep: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct TokenA { token: Ptr, v: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Guess { logits: Ptr, red: Ptr, token: Ptr, host: Ptr, n: i32 }

#[repr(C)] struct Mail { seq: AtomicU32, n_cold: u32, batch: u32, ids: [u32; KX], wts: [f32; KX], slots: [i32; KX], lat: [f32; L] }
#[repr(C)] struct Out { seq: AtomicU32, token: u32, overflow: u32, max_logit: f32 }

macro_rules! kernels { ($($n:ident)*) => { #[derive(Clone, Copy)] struct Kernels { $($n: Kernel,)* } impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } } } }
kernels! {
    d_wide p_wide d_embed d_route d_table
    d_merge d_gdp p_gemm p_gemm_act p_gate p_route p_expert1 p_expert2 p_merge p_conv p_gdp p_gdp_norm d_attn_prep p_attn_prep d_idx_norm
    p_idx_norm p_idx_score a_dot a_soft a_val d_attn_sum p_attn_sum t_hist t_pick t_count t_emit v_put s_adjust s_max s_gum s_sum s_pick d_token
    d_copy d_flag m_norm m_sum m_pick
}

/// Decode kernels that exist once per number of tokens in the pass; index with T - 1.
macro_rules! batch_kernels { ($($n:ident)*) => { #[derive(Clone, Copy)] struct Batched { $($n: [Kernel; VT],)* } impl Batched { fn new(m: &Module) -> Batched { Batched { $($n: std::array::from_fn(|i| m.get(&format!("{}_t{}", stringify!($n), i + 1))),)* } } } } }
batch_kernels! { d_gemv_768 d_gemv_1536 d_gemv_3072 d_gemv_3072_act d_gemv_4096 d_gemv_6144 d_gemv_12288 d_router d_ffn1 d_ffn2 d_idx_score }

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy)]
struct Scratch {
    st: Ptr, xa: Ptr, xr: Ptr, um: Ptr, us: Ptr, uu: Ptr, logits: Ptr, lat: Ptr, inter: Ptr, part: Ptr, proj: Ptr, conv: Ptr, o: Ptr,
    iq: Ptr, aq: Ptr, aiw: Ptr, route: Ptr, hid: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, list: Ptr, red: Ptr, vocab: Ptr, token: Ptr, groups: Ptr, tasks: Ptr,
    join: Ptr, res: Ptr, na: Ptr, nb: Ptr, dh: Ptr, dkv: Ptr, // draft head
    score: Ptr, score_len: usize, dots: Ptr, apart: Ptr, abatch: usize,
}

impl Scratch {
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        let sub = c.min(SUB);
        let abatch = c.min(ABATCH);
        let (dots, apart) = (abatch * 16 * TOPN * 4, abatch * 64 * 4096 * 4);
        let part = if c <= 8 { (VT * KX * L * 4).max((VT + 1) * ctx * 4) } else { (c * KX * L * 4).max(64 << 20) };
        let (partp, interp) = (get(part), get(if c <= 8 { dots + apart } else { (c.min(TASKS / KX + 1) * KX).clamp(sub, TASKS).max(TASKS.min(c * KX)) * I * 2 }.max(dots + apart)));
        Scratch {
            st: get(c * 3 * H * 4), xa: get(c * H * 4), xr: get(c * H * if c <= 8 { 4 } else { 2 }), um: get(c * H * if c <= 8 { 4 } else { 2 }), us: get(c * H * if c <= 8 { 4 } else { 2 }), uu: get(c * H * if c <= 8 { 4 } else { 2 }),
            logits: get(c * EXPERTS * 4), lat: get(c * L * 4), inter: interp, part: partp, proj: get(sub * GDIM * if c <= 8 { 4 } else { 2 }), conv: get(sub * 16896 * 2), o: get(sub * 4096 * if c <= 8 { 4 } else { 2 }),
            iq: get(sub * 512 * 4), aq: get(sub * 4096 * 4), aiw: get(sub * 16), list: get(abatch * TOPN * 4), groups: get(1 << 20), tasks: get(c * KX * 4 + 4096),
            score: partp, score_len: part / 4, dots: interp, apart: interp + dots as Ptr, abatch, ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

/// Which experts are in VRAM, and how busy every expert has been lately.
struct Cache {
    table: Vec<i32>, // expert -> slot or -1 (what the GPU's table will say once the queue has run)
    slots: Vec<i32>, // slot -> expert, -1 empty, -2 staging
    heat: Vec<f32>,  // share of recent tokens that used the expert
    prior: Vec<f32>,
    stage: Vec<Vec<u32>>,
    staged: Vec<Vec<i32>>, // the expert each of those slots holds, or -1
}
const PRIOR: f32 = 0.15;
impl Cache {
    fn score(&self, e: usize) -> f32 { self.heat[e] + PRIOR * self.prior[e] }
    fn coldest(&self, below: usize) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (s, &e) in self.slots[..below].iter().enumerate() {
            if e == -2 { continue; }
            let v = if e < 0 { -1.0 } else { self.score(e as usize) };
            if best.is_none_or(|b| v < b.1) { best = Some((s, v)); }
        }
        best
    }
}

impl Cache {
    /// What may go while a prompt is read. Not the draft head's experts: nothing uses them then, so they only look idle.
    fn idlest(&self) -> Option<(usize, f32)> { self.resident().min_by(|a, b| a.1.total_cmp(&b.1)) }
    fn resident(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.slots.iter().enumerate().filter(|x| *x.1 != -2 && *x.1 < (MOE * EXPERTS) as i32).map(|(s, &e)| (s, if e < 0 { -1.0 } else { self.score(e as usize) }))
    }
}

#[derive(Default, Clone, Copy)]
pub struct Stats { pub lookups: u64, pub cold: u64, pub reads: u64, pub swaps: u64, pub cpu_us: u64, pub passes: u64, pub guesses: u64, pub right: u64 }

/// Shared with the service thread that computes cold experts for decode.
pub struct Timeline { pub gap: [f64; MOE], pub reply: [f64; MOE], pub cold: [u32; MOE], pub n: u32, pub launch: f64, pub launches: u32, pub worst: Vec<(f64, u32, usize, f64)> }
struct Service { line: Mutex<Timeline>, target: AtomicU32, reset: Mutex<Option<u32>>, done: AtomicU32, memory: AtomicU32, on: AtomicBool, cache: Mutex<(Cache, Stats)> }

#[derive(Clone, Copy)]
enum Swap { Idle, Retired(u64), Copying }
struct Checkpoint { pos: usize, buf: *mut u8, base: bool } // base: where other conversations are likely to branch off
/// A conversation set aside in RAM: its context, its recurrent state and the newest checkpoints, bit for bit.
struct Parked { tokens: Vec<u32>, kv: Vec<u8>, state: Vec<u8>, marks: Vec<(usize, bool, Vec<u8>)>, used: u64 }
impl Parked {
    /// Its first `keep` tokens as a conversation of their own; `keep` is the position of one of its checkpoints.
    fn branch(&self, keep: usize) -> Parked {
        let kv = keep.div_ceil(KV_POS) * KV_BLOCK; // the context grows downwards: the first positions are at the end
        let marks: Vec<_> = self.marks.iter().filter(|m| m.0 <= keep).cloned().collect();
        Parked { tokens: self.tokens[..keep].to_vec(), kv: self.kv[self.kv.len() - kv..].to_vec(), state: marks.last().unwrap().2.clone(), marks, used: 0 }
    }
    fn bytes(&self) -> usize { self.kv.len() + self.state.len() * (1 + self.marks.len()) }
}

#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temp: f32, pub top_p: f32, pub min_p: f32, pub top_k: i32, pub seed: u64, pub penalty: Penalty }
/// `repeat` divides the score of every token among the last `window` ones, the question included; `frequency` (times how often)
/// and `presence` are subtracted for tokens of the answer.
#[derive(Clone, Copy, Debug)]
pub struct Penalty { pub repeat: f32, pub window: usize, pub frequency: f32, pub presence: f32 }
impl Default for Penalty { fn default() -> Penalty { Penalty { repeat: 1.0, window: 64, frequency: 0.0, presence: 0.0 } } }
const PENALIZED: usize = 1 << 16; // most tokens the penalties can cover
/// What the penalties count. Control tokens are exempt: an answer must be able to end.
struct Repeats { p: Penalty, free: u32, text: Vec<u32>, near: HashMap<u32, u32>, said: HashMap<u32, u32> }
impl Repeats {
    fn new(p: Penalty, free: u32, text: Vec<u32>) -> Option<Repeats> {
        if p.repeat == 1.0 && p.frequency == 0.0 && p.presence == 0.0 { return None; }
        let mut r = Repeats { p, free, near: HashMap::new(), said: HashMap::new(), text };
        for i in r.text.len().saturating_sub(p.window)..r.text.len() { *r.near.entry(r.text[i]).or_insert(0) += 1; }
        Some(r)
    }
    fn less(m: &mut HashMap<u32, u32>, t: u32) { if let Some(n) = m.get_mut(&t) { *n -= 1; if *n == 0 { m.remove(&t); } } }
    fn push(&mut self, t: u32) {
        self.text.push(t);
        *self.said.entry(t).or_insert(0) += 1;
        *self.near.entry(t).or_insert(0) += 1;
        if self.text.len() > self.p.window { Self::less(&mut self.near, self.text[self.text.len() - 1 - self.p.window]); }
    }
    fn pop(&mut self) {
        let t = self.text.pop().unwrap();
        Self::less(&mut self.said, t);
        Self::less(&mut self.near, t);
        if self.text.len() >= self.p.window { *self.near.entry(self.text[self.text.len() - self.p.window]).or_insert(0) += 1; }
    }
    /// Entries for the kernel s_adjust; every token at most once.
    fn list(&self, out: &mut [[u32; 2]]) -> usize {
        let usual = |t: u32| t >= self.free && (t as usize) < VOCAB;
        let less = |n: u32| self.p.frequency * n as f32 + self.p.presence;
        let said = self.said.iter().filter(|x| usual(*x.0)).map(|(&t, &n)| [t | if self.p.repeat != 1.0 && self.near.contains_key(&t) { 1 << 31 } else { 0 }, less(n).to_bits()]);
        let near = self.near.keys().filter(|t| self.p.repeat != 1.0 && usual(**t) && !self.said.contains_key(t)).map(|&t| [t | 1 << 31, 0]);
        let mut n = 0;
        for (o, e) in out.iter_mut().zip(said.chain(near)) { *o = e; n += 1; }
        n
    }
}

pub struct Options { pub chunk: usize, pub reserve: f64, pub card: usize, pub threads: usize, pub ctx: usize, pub swaps: usize, pub checkpoints: usize, pub park: usize, pub guess: usize, pub copy: usize, pub bar: f32, pub memory: f32, pub profile: Option<std::path::PathBuf> }

pub struct Engine {
    pub m: Arc<Model>,
    k: Kernels,
    kt: Batched,
    look: Lookup,
    pace: [(f32, f32); 2], // recent tokens and milliseconds per pass, without and with guesses
    rest: usize,         // tokens to write without the draft head, because it did not pay
    trust: [[f32; 10]; VT - 1], // how often a guess is right, by its position and the draft head's confidence
    last_h: Ptr,         // final hidden states of the last `last_n` processed tokens, for the draft head
    last_n: usize,
    last_chunk: bool,    // of the prompt being read
    pairs: usize,        // (token, hidden state) pairs the draft head has seen
    main: Stream,
    copy: Stream,
    ferry: Ferry,   // for `copy`, from RAM that is not page-locked
    sc: Scratch,    // what the kernels use now: `small`, or a large one while a prompt is read
    small: Scratch,
    arena: Ptr,
    arena_len: usize,
    own: usize,          // bytes of VRAM asked for in all
    kv_end: Ptr,
    table: Ptr,
    n_slots: usize,
    state: [Ptr; RING],
    ring: usize, // the state after `tokens`
    pub tokens: Vec<u32>,
    marks: Vec<Checkpoint>,
    spare: Vec<*mut u8>,
    parked: Vec<Parked>,
    splits: Vec<usize>,  // positions of the next prompt to keep a checkpoint at
    clock: u64,          // counts conversation switches, to find the oldest one
    pub cancel: Arc<AtomicBool>, // stops a long prompt between two chunks
    svc: Arc<Service>,
    pool: Pool,
    mails: *mut Mail,
    replies: *mut f32,
    reply_flags: *mut AtomicU32,
    outs: *mut Out,
    step: u64, // decode steps ever launched
    ev: Vec<Event>,
    part_done: Vec<Event>,
    swap: Swap,
    swap_ev: Event,
    moving: Vec<(usize, usize)>, // expert, slot
    part_ready: Vec<Event>,
    // prefill host buffers
    h_ids: *mut u32,
    h_route: *mut u32,
    h_wts: *mut f32,
    h_lat: *mut u16,
    h_on: *mut u8,
    h_cpu: *mut f32,
    h_groups: *mut Group,
    h_tasks: *mut u32,
    h_table: *mut i32,
    flag: *mut AtomicU32,
    flag_seq: u32,
    h_adjust: *mut [u32; 2], // VT lists of PENALIZED entries; allocated when first needed
    adjust: [usize; VT],     // their lengths for the next pass
    pub free: u32,           // tokens below this one are control tokens
    pub pictures: Vec<(usize, Arc<Picture>)>, // of the next prompt, with the positions they start at
    eyes: Option<Eyes>,
    cpu_part: Vec<f32>,
    cpu_lat: Vec<f32>,
    pub opt: Options,
    pcie: f64, // microseconds to bring one expert into VRAM
    pub times: [f64; 6], // prefill: wait for routing, plan, launch, cpu, sync, total
}
unsafe impl Send for Engine {}

fn p<T>(x: *mut T) -> Ptr { x as Ptr }
fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
/// The token itself, or [IMG] for a stand-in that only marks a part of a picture.
fn word(t: u32) -> u32 { if (t as usize) < VOCAB { t } else { crate::tok::IMG } }
fn bin(p: f32) -> usize { ((p * 10.0) as usize).min(9) }
/// Spins until `f` turns true; gives the core away if it takes long.
fn spin(f: impl Fn() -> bool) {
    let mut n = 0u32;
    while !f() {
        n += 1;
        if n > 200_000 { std::thread::sleep(std::time::Duration::from_micros(200)); } else { std::hint::spin_loop(); }
    }
}

impl Engine {
    pub fn new(m: Model, mut opt: Options) -> Result<Engine, String> {
        if hip::gpu().rdna4() { crate::probe::matrix_units()?; } // rather no answer than a wrong one
        let module = Module::load(hip::gpu().engine())?;
        let (k, kt) = (Kernels::new(&module), Batched::new(&module));
        std::mem::forget(module);
        let (main, copy) = (Stream::new(), Stream::new());
        let mut v = Vram::new();
        let zero = Scratch { st: 0, xa: 0, xr: 0, um: 0, us: 0, uu: 0, logits: 0, lat: 0, inter: 0, part: 0, proj: 0, conv: 0, o: 0, iq: 0, aq: 0, aiw: 0, list: 0, groups: 0, tasks: 0, score: 0, score_len: 0, dots: 0, apart: 0, abatch: 0,
            route: v.get(2048), hid: v.get(VT * (KX * I + 12288) * 4), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(2048), vocab: v.get(VT * VOCAB * 4), token: v.get(256),
            join: v.get(VT * 2 * H * 4), res: v.get(VT * H * 4), na: v.get(VT * H * 4), nb: v.get(VT * H * 4), dh: v.get(H * 4), dkv: v.get(KV_POS * 1280),
        };
        let sc = zero.sized(&mut |n| v.get(n), 8, opt.ctx.min(m.ctx));
        main.zero(sc.hist, ABATCH * 2048 * 4);
        let state: [Ptr; RING] = std::array::from_fn(|_| v.get(STATE));
        for s in state { main.zero(s, STATE); }
        let table = v.get(ALL * 4);
        main.sync();

        // Everything that is left, minus the reserve for Windows and other programs, is the arena.
        let total = hip::mem_info().1.min(opt.card);
        let reserve = (opt.reserve * (1u64 << 30) as f64) as usize;
        let room = total.saturating_sub(reserve + m.vram + v.total);
        let arena_len = room & !((2 << 20) - 1);
        // Big chunks read fastest, but their buffers push experts out of VRAM while a prompt is read: small cards take small ones.
        while opt.chunk > 256 && sc.size(opt.chunk) > arena_len / 3 { opt.chunk = (opt.chunk / 2).next_multiple_of(128); }
        let c = opt.chunk;
        let (least, g) = (sc.size(c) + FEWEST * SLOT + 2 * KV_BLOCK, (1u64 << 30) as f64);
        if arena_len < least {
            return Err(format!("{:.2} GiB of VRAM is left for experts and context, at least {:.2} is needed: the card has {:.1}, the model's other weights take {:.2}, working memory {:.2}, and {:.2} stay free for Windows and other programs.\nClose programs that use the graphics card, or lower --reserve at your own risk.",
                room as f64 / g, least as f64 / g, total as f64 / g, m.vram as f64 / g, v.total as f64 / g, opt.reserve));
        }
        let own = m.vram + v.total + arena_len;
        let arena = hip::try_malloc(arena_len).map_err(|e| format!("{e}: expert arena of {:.1} GiB", arena_len as f64 / (1u64 << 30) as f64))?;

        let co = |n: usize| hip::host_alloc(n, true);
        let mut prior = opt.profile.as_deref().and_then(read_profile).unwrap_or(vec![0.0; MOE * EXPERTS]);
        prior.resize(ALL, if m.draft.is_some() { 0.1 } else { -1.0 });
        let n_slots = (arena_len - KV_BLOCK) / SLOT;
        let mut cache = Cache { table: vec![-1; ALL], slots: vec![-1; n_slots], heat: vec![0.0; ALL], prior, stage: vec![vec![]; PARTS], staged: vec![vec![-1; STAGE]; PARTS] };
        for i in 0..PARTS * STAGE { cache.slots[i] = -2; cache.stage[i / STAGE].push(i as u32); }
        let svc = Arc::new(Service {
            line: Mutex::new(Timeline { gap: [0.0; MOE], reply: [0.0; MOE], cold: [0; MOE], n: 0, launch: 0.0, launches: 0, worst: vec![] }),
            target: AtomicU32::new(0), reset: Mutex::new(None), done: AtomicU32::new(0), memory: AtomicU32::new(opt.memory.to_bits()), on: AtomicBool::new(false),
            cache: Mutex::new((cache, Stats::default())),
        });
        let mut e = Engine {
            own, k, kt, small: sc, look: Lookup::default(), pace: [(1.0, 8.5), (1.6, 10.5)], rest: 0, trust: std::array::from_fn(|_| std::array::from_fn(|b| 0.1 + 0.08 * b as f32)), last_h: 0, last_n: 0, last_chunk: false, pairs: 0, main, copy, ferry: Ferry::new(), sc, arena, arena_len, kv_end: arena + arena_len as Ptr, table, n_slots, state, ring: 0, tokens: vec![], marks: vec![], spare: vec![], parked: vec![], splits: vec![], clock: 0, cancel: Arc::new(AtomicBool::new(false)),
            svc, pool: Pool::new(opt.threads), mails: co((MOE + 1) * VT * 4096) as _, replies: co(MOE * VT * L * 4) as _, reply_flags: co(MOE * 64) as _, outs: co(8192) as _,
            step: 0, ev: (0..8).map(|_| Event::new()).collect(), part_done: (0..MAX_PARTS).map(|_| Event::new()).collect(), swap: Swap::Idle, swap_ev: Event::new(), moving: vec![], part_ready: (0..MAX_PARTS).map(|_| Event::new()).collect(),
            h_ids: co(c.max(64) * 4) as _, h_route: co(c * KX * 4) as _, h_wts: co(c * KX * 4) as _, h_lat: co(c * L * 2) as _, h_on: co(c * KX) as _, h_cpu: co(c * L * 4) as _,
            h_groups: co(1 << 20) as _, h_tasks: co(c * KX * 4 + 4096) as _, h_table: co(ALL * 4) as _, flag: co(4096) as _, flag_seq: 0,
            h_adjust: std::ptr::null_mut(), adjust: [0; VT], free: 0, pictures: vec![], eyes: None,
            cpu_part: vec![0.0; CPU_TASKS * L], cpu_lat: vec![0.0; c * L], opt, pcie: PCIE, times: [0.0; 6], m: Arc::new(m),
        };
        // only ever copied: ordinary RAM will do if Windows allows no more page-locked RAM
        e.spare = (0..e.opt.checkpoints).map(|_| hip::try_host_alloc(STATE, false).unwrap_or_else(|_| Box::leak(vec![0u8; STATE].into_boxed_slice()).as_mut_ptr())).collect();
        e.fill();
        e.main.sync();
        e.pcie = e.time_pcie();
        e.start_service();
        Ok(e)
    }

    /// Cards with fewer or faster PCIe lanes than the usual x16 of generation 4 get their own measured time.
    fn time_pcie(&self) -> f64 {
        let run = || { let t = Instant::now(); for i in 0..PARTS * STAGE { self.bring(i, self.slot(i)); } self.copy.sync(); t.elapsed().as_secs_f64() * 1e6 / (PARTS * STAGE) as f64 };
        let us = (0..4).map(|_| run()).fold(f64::MAX, f64::min); // the staging slots: nothing is kept there
        if (90.0..180.0).contains(&us) { PCIE } else { us * 1.1 }
    }
    pub fn pcie(&self) -> f64 { self.pcie }
    pub fn vram_bytes(&self) -> usize { self.own }
    /// Tokens over which expert use is averaged.
    pub fn set_memory(&mut self, tokens: f32) { self.opt.memory = tokens; self.svc.memory.store(tokens.to_bits(), Relaxed); }
    pub fn trust(&self) -> String { self.trust.iter().map(|r| r.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join(" | ") }
    pub fn vram_experts(&self) -> usize { self.svc.cache.lock().unwrap().0.slots.iter().filter(|&&e| e >= 0).count() }
    pub fn stats(&self) -> Stats { self.svc.cache.lock().unwrap().1 }

    // ------------------------------------------------------------ expert cache
    /// Puts the best missing experts into empty slots and rewrites the GPU's table. Only with both streams idle.
    fn fill(&mut self) {
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let c = &mut g.0;
        let mut want: Vec<usize> = (0..ALL).filter(|&e| c.table[e] < 0 && c.prior[e] >= 0.0).collect();
        // prior 0 everywhere (no profile): interleave the layers
        want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)).then((a % EXPERTS).cmp(&(b % EXPERTS))));
        let mut w = want.into_iter();
        for s in 0..c.slots.len() {
            if c.slots[s] != -1 { continue; }
            let Some(e) = w.next() else { break };
            self.bring(e, self.slot(s));
            c.slots[s] = e as i32;
            c.table[e] = s as i32;
        }
        self.copy.sync();
        self.push_table(c);
    }
    /// Brings up to `n` of the busiest missing experts in at once, for the least busy ones. About 0.12 ms each.
    fn rebalance(&mut self, n: usize) {
        self.finish_swap();
        self.main.sync();
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let (c, st) = &mut *g;
        let mut want: Vec<(f32, usize)> = (0..ALL).filter(|&e| c.table[e] == -1 && c.prior[e] >= 0.0).map(|e| (c.score(e), e)).collect();
        let mut have: Vec<(f32, usize)> = c.slots.iter().enumerate().filter(|x| *x.1 > -2).map(|(s, &e)| (if e < 0 { -1.0 } else { c.score(e as usize) }, s)).collect();
        want.sort_by(|a, b| b.0.total_cmp(&a.0));
        have.sort_by(|a, b| a.0.total_cmp(&b.0));
        for ((hot, e), (low, s)) in want.into_iter().zip(have).take(n) {
            if hot < low * 1.1 + 0.002 { break; }
            if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
            self.bring(e, self.slot(s));
            c.slots[s] = e as i32;
            c.table[e] = s as i32;
            st.swaps += 1;
        }
        self.copy.sync();
        self.push_table(c);
    }
    /// Sets the size of the staging ring. A part is free again only once the GPU has used it, and while reading a long prompt it
    /// gets there late: with two parts the copies, and then the GPU, spent their time waiting for each other. The parts are the
    /// slots of the idlest experts, and are given back with the expert they held last. Streams must be idle.
    fn ring_of(&mut self, parts: usize) {
        self.finish_swap();
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let c = &mut g.0;
        while c.stage.len() > parts {
            for (s, e) in c.stage.pop().unwrap().into_iter().zip(c.staged.pop().unwrap()) {
                let free = e >= 0 && c.table[e as usize] == -1;
                c.slots[s as usize] = if free { e } else { -1 };
                if free { c.table[e as usize] = s as i32; }
            }
        }
        while c.stage.len() < parts {
            let mut part = vec![];
            for _ in 0..STAGE {
                let (s, _) = c.idlest().expect("arena too small");
                if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
                c.slots[s] = -2;
                part.push(s as u32);
            }
            c.stage.push(part);
            c.staged.push(vec![-1; STAGE]);
        }
    }
    fn push_table(&self, c: &Cache) {
        unsafe { std::ptr::copy_nonoverlapping(c.table.as_ptr(), self.h_table, c.table.len()) };
        self.main.copy_h2d(self.table, self.h_table as *const u8, c.table.len() * 4);
        self.main.sync();
    }
    fn slot(&self, s: usize) -> Ptr { self.arena + (s * SLOT) as Ptr }
    /// Queues the copy of an expert from RAM into VRAM.
    fn bring(&self, e: usize, to: Ptr) {
        if e < self.m.locked { self.copy.copy_h2d(to, self.m.expert(e), SLOT); } else { self.ferry.copy_h2d(&self.copy, to, self.m.expert(e), SLOT); }
    }

    /// Makes room for KV up to `pos` positions (experts at that end of the arena give way), or hands it back.
    fn fit_kv(&mut self, pos: usize) { self.room(pos, 0) }
    /// The same with `extra` bytes between the experts and the KV for the buffers of a prompt.
    fn room(&mut self, pos: usize, extra: usize) {
        let blocks = pos.div_ceil(KV_POS).max(1);
        let n = (self.arena_len - (blocks * KV_BLOCK + extra).min(self.arena_len)) / SLOT;
        if n == self.n_slots { return; }
        self.n_slots = n;
        self.finish_swap();
        // Both streams run dry first, and only then is the cache locked: passes still queued may need the service thread, which
        // takes the lock at the end of every pass. The other way round, both waited for ever (issue 3).
        self.main.sync();
        self.copy.sync();
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let c = &mut g.0;
        if n < c.slots.len() {
            for s in n..c.slots.len() {
                match c.slots[s] {
                    -1 => {}
                    -2 => {
                        let (to, _) = c.coldest(n).expect("arena too small");
                        if c.slots[to] >= 0 { c.table[c.slots[to] as usize] = -1; }
                        c.slots[to] = -2;
                        for (h, held) in c.stage.iter_mut().zip(&mut c.staged) { for (x, e) in h.iter_mut().zip(held) { if *x == s as u32 { (*x, *e) = (to as u32, -1); } } }
                    }
                    e => c.table[e as usize] = -1,
                }
            }
        }
        c.slots.resize(n, -1);
        self.push_table(c);
    }
    /// Room for experts if the context grew to `pos`; used to refuse contexts that cannot fit.
    pub fn max_ctx(&self) -> usize { (((self.arena_len - FEWEST * SLOT - self.small.size(self.opt.chunk)) / KV_BLOCK) * KV_POS).min(self.opt.ctx).min(self.m.ctx) }

    /// Between two tokens: keep the busiest experts in VRAM without ever stalling the GPU. A batch of swaps takes three steps:
    /// 1. the victims leave the GPU's table, in stream order; 2. once every token that could still use them has finished
    /// (`seen` results have arrived), the copy queue overwrites their slots; 3. once the data is there, the table gets the new ones.
    fn swap_in(&mut self, launched: u64, seen: u64) {
        match self.swap {
            Swap::Retired(at) if seen >= at => {
                for &(e, s) in &self.moving { self.bring(e, self.slot(s)); }
                self.copy.record(self.swap_ev);
                self.swap = Swap::Copying;
            }
            Swap::Copying if self.swap_ev.done() => self.publish(),
            Swap::Idle => {
                let svc = self.svc.clone();
                let mut g = svc.cache.lock().unwrap();
                let (c, st) = &mut *g;
                let n = if c.slots.contains(&-1) && self.opt.swaps > 0 { 32 } else { self.opt.swaps.min(32) }; // empty slots first
                // the hottest missing experts against the coldest resident ones
                let mut want: Vec<(f32, usize)> = (0..c.table.len()).filter(|&e| c.table[e] == -1).map(|e| (c.score(e), e)).filter(|x| x.0 > 0.02).collect();
                let mut have: Vec<(f32, usize)> = c.slots.iter().enumerate().filter(|x| *x.1 > -2).map(|(s, &e)| (if e < 0 { -1.0 } else { c.score(e as usize) }, s)).collect();
                if want.len() > n { want.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0)); want.truncate(n); }
                if have.len() > n { have.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0)); have.truncate(n); }
                want.sort_by(|a, b| b.0.total_cmp(&a.0));
                have.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut t = Table { table: self.table, n: 0, pad: 0, idx: [0; 32], val: [-1; 32] };
                for ((hot, e), (cold, s)) in want.into_iter().zip(have) {
                    if hot < cold * 1.25 + 0.008 { break; }
                    if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; t.idx[t.n as usize] = old as u32; t.n += 1; }
                    c.slots[s] = -3;
                    c.table[e] = -2;
                    self.moving.push((e, s));
                }
                st.swaps += self.moving.len() as u64;
                if !self.moving.is_empty() {
                    if t.n > 0 { self.main.launch(self.k.d_table, (1, 1), 32, &t); }
                    self.swap = Swap::Retired(launched);
                }
            }
            _ => {}
        }
    }
    fn publish(&mut self) {
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let mut t = Table { table: self.table, n: 0, pad: 0, idx: [0; 32], val: [0; 32] };
        for (e, s) in self.moving.drain(..) {
            g.0.slots[s] = e as i32;
            g.0.table[e] = s as i32;
            t.idx[t.n as usize] = e as u32;
            t.val[t.n as usize] = s as i32;
            t.n += 1;
        }
        self.main.launch(self.k.d_table, (1, 1), 32, &t);
        self.swap = Swap::Idle;
    }
    /// Completes a batch that is under way. Call before anything else touches the slots.
    fn finish_swap(&mut self) {
        if self.moving.is_empty() { return; }
        self.main.sync();
        if let Swap::Retired(_) = self.swap { for &(e, s) in &self.moving { self.bring(e, self.slot(s)); } }
        self.copy.sync();
        self.publish();
    }

    // ------------------------------------------------------------ shared launch helpers
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let (k, per, th) = match m.k { 768 => (self.kt.d_gemv_768, 16, 96), 1536 => (self.kt.d_gemv_1536, 8, 96), 3072 => (self.kt.d_gemv_3072, 4, 96), 4096 => (self.kt.d_gemv_4096, 4, 128), 6144 => (self.kt.d_gemv_6144, 4, 192), 12288 => (self.kt.d_gemv_12288, 4, 384), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, per), 1), th, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 });
    }
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, act: bool) {
        self.main.launch(if act { self.k.p_gemm_act } else { self.k.p_gemm }, (groups(t, 128), groups(m.n, 128)), 128, &Gemm { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32 });
    }
    /// Update the streams (if u1), then up to two normalized reads.
    fn wide(&self, k: Kernel, t: usize, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) {
        let w = up.map_or(WriteOp::default(), |u| *u.2);
        let (a, b) = (o1.map_or(ReadOp::default(), |x| *x.1), o2.map_or(ReadOp::default(), |x| *x.1));
        self.main.launch(k, (t as u32, 1), 256, &Wide {
            st: self.sc.st, u1: up.map_or(0, |u| u.0), u2: up.map_or(0, |u| u.1), n1: a.norm, o1: o1.map_or(0, |x| x.0), n2: b.norm, o2: o2.map_or(0, |x| x.0),
            wr: w.wr, rt: w.rt, r1: a.r, r2: b.r, eps: self.m.eps,
        });
    }
    /// The reads block `b` starts with: mixer input into xa and, for MoE blocks, router input into xr. Past the end: head input.
    fn next_reads<'a>(&self, m: &'a Model, b: usize) -> (Option<(Ptr, &'a ReadOp)>, Option<(Ptr, &'a ReadOp)>) {
        let Some(x) = m.blocks.get(b) else { return (Some((self.sc.xa, &m.head_read)), None) };
        (Some((self.sc.xa, &x.aread)), if let Ffn::Moe(q) = &x.ffn { Some((self.sc.xr, &q.read)) } else { None })
    }
    /// Top-2048 indexer lists for `t` consecutive positions whose scores are in `score`.
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let nmax = n0 + inc * (t - 1);
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(nmax, 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }

    // ------------------------------------------------------------ decode
    /// Queues one pass over `n` consecutive tokens (1 to VT), whose ids are at `ids` (GPU or page-locked memory), from
    /// position `pos` on. The weights are read once for all of them. With `sample`, draws the successor of every token.
    fn pass(&mut self, ids: Ptr, pos: usize, n: usize, sample: Option<(&Sampling, &[f32])>, want_logits: bool) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, eps, i, tn) = (self.step, m.eps, n - 1, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: m.embed_dev, ids, st: sc.st });
        let (r1, r2) = self.next_reads(&m, 0);
        self.wide(k.d_wide, n, None, r1, r2);
        let mut gi = 0;
        for (b, blk) in m.blocks.iter().enumerate() {
            if let Ffn::Moe(q) = &blk.ffn {
                s.launch(kt.d_router[i], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat });
                s.launch(k.d_route, (tn, 1), 32, &RouteA {
                    logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (q.mi * EXPERTS * 4) as Ptr, route: sc.route,
                    mail: p(self.mails) + (q.mi * VT * 4096) as Ptr, seq: seq_of(step, q.mi), batch: tn,
                });
            }
            match &blk.mixer {
                Mixer::Gdp(g) => {
                    self.gemv(&g.proj, sc.xa, sc.proj, n);
                    s.launch(k.d_gdp, (24, 1), 256, &GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: (gi * CONV) as Ptr, s: (32 * CONV + gi * SSM) as Ptr, ring: self.ring as i32, t: n as i32, eps });
                    self.gemv(&g.out, sc.o, sc.um, n);
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    self.gemv(&a.proj, sc.xa, sc.proj, n);
                    let end = pos + n;
                    let mut t = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 32, stride: end as i32, eps: 1e-6 };
                    s.launch(k.d_attn_prep, (tn, 1), 256, &t);
                    if end > TOPN {
                        s.launch(k.d_idx_norm, (tn, 1), 256, &AttnA { x: sc.xa, nw: a.qw, nb: a.qb_b, y: sc.us, ..t });
                        self.gemv(&a.qb, sc.us, sc.iq, n);
                        s.launch(kt.d_idx_score[i], (groups(end, 128), 1), 32, &AttnA { x: sc.iq, ..t });
                        self.top(sc.score, sc.list, end, pos + 1, 1, n);
                        t.list = sc.list;
                    }
                    let g = groups(end.min(TOPN), 32);
                    s.launch(k.a_dot, (g, tn), 32, &t);
                    s.launch(k.a_soft, (16, tn), 256, &t);
                    s.launch(k.a_val, (g, tn), 32, &t);
                    s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    self.gemv(&a.out, sc.o, sc.um, n);
                }
            }
            let (r1, r2) = self.next_reads(&m, b + 1);
            let xf = sc.xr;
            match &blk.ffn {
                Ffn::None => self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), r1, r2),
                Ffn::Dense(up, down) => {
                    self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    s.launch(kt.d_gemv_3072_act[i], (groups(up.n, 4), 1), 96, &Gemv { w: up.w, s: up.s, x: xf, y: sc.hid, rows: up.n as i32 });
                    self.gemv(down, sc.hid, sc.us, n);
                    self.wide(k.d_wide, n, Some((sc.us, 0, &blk.fwrite)), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    let eh = sc.hid + (VT * I * 4) as Ptr;
                    let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: xf, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: eh };
                    s.launch(kt.d_ffn1[i], (1024 + groups(n * 640, 3), 1), 96, &f);
                    s.launch(kt.d_ffn2[i], (768 + tn * 60, 1), 128, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
                    let seq = seq_of(step, q.mi);
                    s.launch(k.d_merge, (tn, 1), 256, &Merge { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (q.mi * 64) as Ptr, cpu: p(self.replies) + (q.mi * VT * L * 4) as Ptr, norm: q.norm, out: sc.conv, seq, eps });
                    self.gemv(&q.up, sc.conv, sc.uu, n);
                    self.wide(k.d_wide, n, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2);
                }
            }
        }
        let lg = self.logits_at(step, n, 0);
        if want_logits || sample.is_some() { self.gemv(&m.head, sc.xa, lg, n); }
        if let Some((sp, us)) = sample {
            let mode = if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 { 2 } else { 0 };
            for t in 0..n {
                let lg = self.logits_at(step, n, t);
                let a = SampleA {
                    logits: lg, red: sc.red, list: sc.list, token: sc.token + (t * 4) as Ptr, out: p(self.out_at(step, t) as *mut Out), seq: step as u32 + 1, mode,
                    top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p, u: us[t],
                };
                if self.adjust[t] > 0 { s.launch(k.s_adjust, (groups(self.adjust[t], 64), 1), 64, &Adjust { logits: lg, list: p(self.h_adjust) + (t * PENALIZED * 8) as Ptr, n: self.adjust[t] as i32, rep: sp.penalty.repeat }); }
                s.launch(k.s_max, (64, 1), 256, &a);
                match mode {
                    0 => { s.launch(k.s_sum, (64, 1), 256, &a); self.top(lg, sc.list, VOCAB, VOCAB, 0, 1); }
                    2 => s.launch(k.s_gum, (64, 1), 256, &a),
                    _ => {}
                }
                s.launch(k.s_pick, (1, 1), 256, &a);
            }
        }
        self.ring = (self.ring + n) % RING;
        (self.last_h, self.last_n) = (self.sc.xa, n);
        self.step += 1;
        self.svc.target.store(seq_of(self.step, 0), Release);
        s.record(self.ev[(step % 8) as usize]); // hands the pass to the GPU
    }
    /// Shows the draft head `n` new pairs: the tokens at `ids` and the hidden states (at `hs`) of the tokens before them.
    /// Only writes its cache and leaves the block input in sc.res.
    fn draft_in(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize) {
        let (k, s, sc, eps, tn) = (self.k, self.main, &self.sc, self.m.eps, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: self.m.embed_dev, ids, st: sc.st });
        let nm = Norm { x: sc.st, u1: 0, u2: 0, n1: d.e_norm, o1: sc.join, n2: 0, o2: 0, xs: 3 * H as i32, os: 2 * H as i32, eps };
        s.launch(k.m_norm, (tn, 1), 256, &nm);
        s.launch(k.m_norm, (tn, 1), 256, &Norm { x: hs, n1: d.h_norm, o1: sc.join + (H * 4) as Ptr, xs: H as i32, ..nm });
        self.gemv(&d.join, sc.join, sc.res, n);
        s.launch(k.m_norm, (tn, 1), 256, &Norm { x: sc.res, n1: d.attn_norm, o1: sc.na, n2: d.moe.read.norm, o2: sc.nb, xs: H as i32, os: H as i32, ..nm });
        self.gemv(&d.attn.proj, sc.na, sc.proj, n);
        let a = self.draft_attn(d, at, n);
        s.launch(k.d_attn_prep, (tn, 1), 256, &a);
    }
    fn draft_attn(&self, d: &Draft, at: usize, n: usize) -> AttnA {
        let sc = &self.sc;
        AttnA { x: sc.proj, kv: sc.dkv + KV_BLOCK as Ptr, q: sc.aq, iw: sc.aiw, nw: d.attn.kw, nb: d.attn.kb, y: sc.o, score: 0, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: (at % SEEN) as i32, t: n as i32, chunk: 32, stride: 0, eps: 1e-6 }
    }
    /// One guess: takes in `n` pairs, then puts the most likely token after the last one at `out` and into `host`.
    /// The hidden state that led to it goes to sc.dh. Nothing here touches the model's own state.
    fn draft_step(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize, out: Ptr, host: Ptr, mail: Ptr) {
        self.draft_in(d, ids, hs, n, at);
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, self.m.eps);
        let row = |p: Ptr, w: usize| p + ((n - 1) * w * 4) as Ptr;
        let keys = (at + n).min(SEEN);
        let a = AttnA { q: row(sc.aq, 4096), pos: keys as i32 - 1, t: 1, ..self.draft_attn(d, 0, 1) };
        let g = groups(keys, 32);
        s.launch(k.a_dot, (g, 1), 32, &a);
        s.launch(k.a_soft, (16, 1), 256, &a);
        s.launch(k.a_val, (g, 1), 32, &a);
        s.launch(k.d_attn_sum, (16, 1), 256, &a);
        self.gemv(&d.attn.out, sc.o, sc.um, 1);
        let q = &d.moe;
        s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: row(sc.nb, H), logits: sc.logits, lat: sc.lat });
        s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (MOE * EXPERTS * 4) as Ptr, route: sc.route, mail, seq: 0, batch: 1 });
        let nm = Norm { x: row(sc.res, H), u1: sc.um, u2: 0, n1: d.ffn_norm, o1: sc.na, n2: 0, o2: 0, xs: H as i32, os: H as i32, eps };
        s.launch(k.m_norm, (1, 1), 256, &nm);
        let eh = sc.hid + (VT * I * 4) as Ptr;
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.na, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: eh };
        s.launch(self.kt.d_ffn1[0], (1024 + groups(640, 3), 1), 96, &f);
        s.launch(self.kt.d_ffn2[0], (768 + 60, 1), 128, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
        s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps });
        self.gemv(&q.up, sc.conv, sc.uu, 1);
        s.launch(k.m_norm, (1, 1), 256, &Norm { u1: sc.us, u2: sc.uu, n1: d.norm, o1: sc.dh, ..nm });
        self.gemv(&Mat { n: SHORT, ..self.m.head }, sc.dh, sc.vocab, 1);
        s.launch(k.s_max, ((SHORT / 4096) as u32, 1), 256, &SampleA { logits: sc.vocab, red: sc.red, list: 0, token: 0, out: 0, seq: 0, mode: 1, top_k: 0, inv_temp: 1.0, top_p: 1.0, min_p: 0.0, u: 0.0 });
        let ga = Guess { logits: sc.vocab, red: sc.red, token: out, host, n: (SHORT / 4096) as i32 };
        s.launch(k.m_sum, ((SHORT / 4096) as u32, 1), 256, &ga);
        s.launch(k.m_pick, (1, 1), 1, &ga);
    }
    /// Guesses up to `most` tokens after `input`, going on while the chance that all of them are right is good enough.
    /// Returns where the pass finds [input, guesses], and the guesses with the draft head's own confidence.
    fn draft(&mut self, input: u32, most: usize) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        let d = m.draft.as_ref().unwrap();
        let c = self.new_pairs(input);
        let gid = self.sc.token + 64;
        self.main.launch(self.k.d_token, (1, 1), 1, &TokenA { token: gid, v: input });
        let (mut out, mut all) = (vec![], 1.0);
        for i in 0..most {
            let (ids, hs, c, at) = if i == 0 { (p(self.h_ids), self.last_h, c, self.pairs) } else { (gid + (i * 4) as Ptr, self.sc.dh, 1, self.pairs + c + i - 1) };
            let host = unsafe { &*(self.guess_at(i) as *const [AtomicU32; 2]) };
            host[0].store(u32::MAX, Release);
            self.draft_step(d, ids, hs, c, at, gid + (i * 4 + 4) as Ptr, p(self.guess_at(i)), p(self.mails) + ((MOE * VT + i) * 4096) as Ptr);
            self.flush();
            spin(|| host[0].load(Acquire) != u32::MAX);
            let (tok, prob) = (host[0].load(Acquire), f32::from_bits(host[1].load(Acquire)));
            all *= self.trust[i][bin(prob)];
            if all < self.opt.bar && i > 0 { break; }
            out.push((tok, prob));
            if all < self.opt.bar * 1.6 { break; } // the next one would hardly pass
        }
        self.pairs += c;
        (gid, out)
    }
    /// Lists the pairs of the last pass for the draft head: each processed token's hidden state and the token after it.
    fn new_pairs(&self, input: u32) -> usize {
        let c = self.last_n;
        unsafe {
            for i in 1..c { *self.h_ids.add(i - 1) = word(self.tokens[self.tokens.len() - c + i]); }
            *self.h_ids.add(c - 1) = input;
        }
        c
    }
    fn guess_at(&self, i: usize) -> *mut u32 { unsafe { (self.outs as *mut u32).add(1024 + i * 16) } }
    /// Where the logits of token `t` of a pass go. Single tokens are run ahead, so they take turns.
    fn logits_at(&self, step: u64, n: usize, t: usize) -> Ptr { self.sc.vocab + ((if n == 1 { step as usize % VT } else { t }) * VOCAB * 4) as Ptr }
    fn out_at(&self, step: u64, t: usize) -> *const Out { unsafe { (self.outs as *const u8).add((step as usize % 8 * VT + t) * 64) as *const Out } }
    /// Waits for the token drawn after token `t` of pass `step`. None: its nucleus is wider than the GPU's 2048 candidates.
    fn drawn(&self, step: u64, t: usize) -> Option<u32> {
        let o = unsafe { &*self.out_at(step, t) };
        spin(|| o.seq.load(Acquire) == step as u32 + 1);
        unsafe { if std::ptr::read_volatile(&o.overflow) != 0 { None } else { Some(std::ptr::read_volatile(&o.token)) } }
    }

    fn service(&self, on: bool) {
        if on {
            *self.svc.reset.lock().unwrap() = Some(seq_of(self.step, 0));
            self.svc.target.store(seq_of(self.step, 0), Release);
            self.pool.hot(true);
        } else { self.pool.hot(false); }
        self.svc.on.store(on, Release);
    }

    /// Generates from `first` (the last prompt token, not yet processed). `f` gets each new token and returns false to stop.
    /// Afterwards `tokens` holds everything the state has seen.
    ///
    /// Without a guess, single tokens are queued ahead of the GPU. When earlier text suggests how it goes on, one pass
    /// checks up to three guessed tokens together with the real one. The model draws its own token at every position;
    /// a guess only counts if it is that very token, so guessing changes the speed and never the text.
    ///
    /// `rules` limit the answer: a drawn token they forbid is drawn again among the allowed ones. That gives every token the
    /// same chance as if the forbidden ones had been taken out at once, but costs time only when it happens.
    pub fn generate(&mut self, first: u32, max: usize, sp: &Sampling, mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        // one random number per position, so the text does not depend on how it was cut into passes
        let uniform = |seed: u64, pos: usize| {
            let mut x = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((pos as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((x ^ (x >> 31)) >> 40) as f32 + 0.5) / 16777216.0
        };
        let (again, uniform) = (|pos: usize| uniform(sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C, pos), |pos: usize| uniform(sp.seed, pos));
        let max = max.min(self.max_ctx().saturating_sub(self.tokens.len() + VT));
        if max == 0 { return; }
        self.adjust = [0; VT];
        let mut repeats = Repeats::new(sp.penalty, self.free, self.tokens.iter().copied().chain([first]).collect());
        if repeats.is_some() && self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(VT * PENALIZED * 8, true) as _; }
        let most = if self.opt.guess == 0 { 0 } else { self.opt.copy.clamp(self.opt.guess.min(DRAFTS), VT - 1) };
        if most > 0 { self.look.start(&self.tokens, first); }
        self.service(true);
        let m_draft = self.m.draft.is_some() && most > 0;
        let mut input = first;
        let mut on_gpu = false;  // the GPU's own copy of `input` is current
        let mut ahead = 0usize;  // single-token passes queued and not yet received
        let mut got = 0usize;    // tokens received
        let (mut sent, mut seen) = (0u64, 0u64); // passes
        let mut last = Instant::now();
        let mut hold = false;    // a guess is waiting for the queue to run dry
        loop {
            if ahead == 0 && most > 0 {
                let room = most.min(max - got - 1);
                let t0 = Instant::now();
                let text = self.look.guess(room); // also judged when not used
                let at = self.tokens.len() + 1;
                // A long match in the text beats the draft head; otherwise the draft head guesses, unless it did not pay lately.
                let copy = !text.is_empty() && room > 0 && self.look.rate[self.look.class] > if m_draft { 0.8 } else { 0.4 };
                if copy || (m_draft && self.last_n > 0 && room > 0 && self.rest == 0) {
                    let (ids, guess, sure) = if copy {
                        unsafe { *self.h_ids.add(8) = input; std::ptr::copy_nonoverlapping(text.as_ptr(), self.h_ids.add(9), text.len()); }
                        if m_draft { self.draft_catch_up(input); }
                        (p(self.h_ids) + 32, text.clone(), vec![])
                    } else {
                        let (ids, g) = self.draft(input, room.min(self.opt.guess).min(DRAFTS));
                        (ids, g.iter().map(|x| x.0).collect(), g.iter().map(|x| x.1).collect::<Vec<f32>>())
                    };
                    let drafted = sure.len();
                    let (n, pos, step) = (1 + guess.len(), self.tokens.len(), self.step);
                    self.fit_kv(pos + n);
                    self.swap_in(sent, seen);
                    let us: Vec<f32> = (0..n).map(|t| uniform(pos + t)).collect();
                    if let Some(r) = &mut repeats { self.penalize(r, &guess); }
                    self.pass(ids, pos, n, Some((sp, &us)), false);
                    sent += 1;
                    let (mut used, mut stop) = (0, false);
                    for t in 0..n {
                        let drawn = self.drawn(step, t);
                        let tok = match drawn { Some(x) if rules.as_mut().is_none_or(|r| r.allows(x)) => x, _ => self.redraw(self.logits_at(step, n, t), sp, rules.as_deref_mut(), if drawn.is_some() { again(pos + t) } else { us[t] }) };
                        if let Some(r) = &mut rules { r.take(tok); }
                        if let Some(r) = &mut repeats { r.push(tok); }
                        self.tokens.push(input);
                        used += 1;
                        got += 1;
                        input = tok;
                        self.look.push(tok);
                        let right = t + 1 < n && guess[t] == tok;
                        stop = !f(tok) || got >= max;
                        if stop && right { self.tokens.push(tok); used += 1; } // already processed: keep that state
                        if stop || !right { break; }
                    }
                    if used < n { self.drawn(step, n - 1); } // the rest of the pass must be over before its state is dropped
                    seen = sent;
                    for i in 0..drafted.min(used) { let r = &mut self.trust[i][bin(sure[i])]; *r += 0.03 * ((i + 1 < used) as u32 as f32 - *r); }
                    let news: Vec<u32> = self.tokens[at.min(self.tokens.len())..].iter().copied().chain(std::iter::once(input)).collect();
                    self.look.learn(&text, &news);
let ms = (t0.elapsed().as_secs_f32() * 1000.0).min(40.0);
                    self.pace[1].0 += 0.03 * (used as f32 - self.pace[1].0);
                    self.pace[1].1 += 0.03 * (ms - self.pace[1].1);
                    if self.pace[1].1 / self.pace[1].0 > self.pace[0].1 * 1.02 { self.rest = 60; self.pace[1] = (1.6, 10.5); } // slower than without
                    self.last_n = used;
                    { let mut g = self.svc.cache.lock().unwrap(); g.1.passes += 1; g.1.guesses += guess.len() as u64; g.1.right += used as u64 - 1;
                        for i in 0..drafted { let ids = unsafe { std::ptr::read_volatile(&(*(self.mails as *const u8).add((MOE * VT + i) * 4096).cast::<Mail>()).ids) }; for e in ids { g.0.heat[MOE * EXPERTS + e as usize % EXPERTS] += DRAFT_WORTH / self.opt.memory; } } }
                    self.ring = (self.ring + RING - (n - used)) % RING;
                    on_gpu = false;
                    hold = false;
                    if stop { self.main.sync(); break; }
                    continue;
                }
                hold = false;
            }
            if !on_gpu { self.set_token(input); on_gpu = true; }
            while ahead < 1 + if repeats.is_some() { 0 } else { AHEAD as usize } && got + ahead < max && !(hold && ahead > 0) {
                let pos = self.tokens.len() + ahead;
                self.fit_kv(pos + 1);
                self.swap_in(sent, seen);
                let u = uniform(pos);
                if let Some(r) = &mut repeats { self.penalize(r, &[]); }
                let t = Instant::now();
                self.pass(self.sc.token, pos, 1, Some((sp, &[u])), false);
                { let mut l = self.svc.line.lock().unwrap(); l.launch += t.elapsed().as_secs_f64(); l.launches += 1; }
                sent += 1;
                ahead += 1;
            }
            let step = self.step - ahead as u64;
            let drawn = self.drawn(step, 0);
            let pos = self.tokens.len();
            self.tokens.push(input);
            got += 1;
            ahead -= 1;
            seen += 1;
            input = drawn.filter(|&x| rules.as_mut().is_none_or(|r| r.allows(x))).unwrap_or_else(|| {
                // Finish the queue, drop the run-ahead and draw on the CPU.
                let t = self.redraw(self.logits_at(step, 1, 0), sp, rules.as_deref_mut(), if drawn.is_some() { again(pos) } else { uniform(pos) });
                self.ring = (self.ring + RING - ahead) % RING;
                self.wait_service();
                self.finish_swap();
                if ahead > 0 { self.last_n = 0; }
                ahead = 0;
                seen = sent;
                on_gpu = false;
                t
            });
            if let Some(r) = &mut rules { r.take(input); }
            if let Some(r) = &mut repeats { r.push(input); }
            { let mut g = self.svc.cache.lock().unwrap(); g.1.passes += 1; }
            if most > 0 { self.look.push(input);
                let now = last.elapsed().as_secs_f32() * 1000.0;
                last = Instant::now();
if ahead > 0 { self.pace[0].1 += 0.03 * (now.min(40.0) - self.pace[0].1); }
                self.rest = self.rest.saturating_sub(1);
                hold = max > got + 1 && (self.look.promising() || (m_draft && self.rest == 0));
            }
            if !f(input) || got >= max {
                self.main.sync();
                // If the stop token was already processed by the run-ahead, keep that state: the next turn starts after it.
                let keep = (ahead > 0) as usize;
                if keep > 0 { self.tokens.push(input); }
                if ahead > keep { self.last_n = 0; } // the hidden state at hand belongs to a dropped token
                self.ring = (self.ring + RING - (ahead - keep)) % RING;
                break;
            }
        }
        self.wait_service();
        self.finish_swap();
        self.service(false);
    }
    /// Writes the penalty lists of the next pass: for each position as if the guesses before it were right. If one is not,
    /// nothing drawn after it counts anyway.
    fn penalize(&mut self, r: &mut Repeats, guess: &[u32]) {
        self.adjust = [0; VT];
        for t in 0..=guess.len() {
            if t > 0 { r.push(guess[t - 1]); }
            self.adjust[t] = r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add(t * PENALIZED), PENALIZED) });
        }
        for _ in guess { r.pop(); }
    }
    /// Draws on the CPU: when the GPU could not, or drew a token that the rules forbid.
    fn redraw(&self, from: Ptr, sp: &Sampling, rules: Option<&mut Rules>, u: f32) -> u32 {
        self.main.sync();
        let mut l = self.read_logits(from);
        if let Some(r) = rules { r.mask(&mut l); }
        pick(&l, sp, u)
    }
    /// Before a pass with guesses from the text: the draft head still has to see the pairs of the last pass.
    fn draft_catch_up(&mut self, input: u32) {
        if self.last_n == 0 { return; }
        let (m, c) = (self.m.clone(), self.new_pairs(input));
        self.draft_in(m.draft.as_ref().unwrap(), p(self.h_ids), self.last_h, c, self.pairs);
        self.pairs += c;
    }
    fn wait_service(&self) { spin(|| self.svc.done.load(Acquire) == self.svc.target.load(Acquire)); }
    fn set_token(&self, t: u32) {
        self.main.launch(self.k.d_token, (1, 1), 1, &TokenA { token: self.sc.token, v: t });
    }
    fn read_logits(&self, from: Ptr) -> Vec<f32> {
        let mut v = vec![0f32; VOCAB];
        self.main.sync(); // a copy queued right after an event record can overtake the kernels before it
        self.main.copy_d2h(v.as_mut_ptr() as *mut u8, from, VOCAB * 4);
        self.main.sync();
        v
    }
    /// Feeds tokens through the decode path, `n` per pass, without sampling. With `logits`, returns them for every token.
    pub fn feed(&mut self, ids: &[u32], n: usize, mut logits: Option<&mut dyn FnMut(&[f32])>) {
        self.service(true);
        for c in ids.chunks(16 * n) {
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), self.h_ids, c.len()) };
            for (i, g) in c.chunks(n).enumerate() {
                self.fit_kv(self.tokens.len() + g.len());
                let step = self.step;
                self.pass(p(self.h_ids) + (i * n * 4) as Ptr, self.tokens.len(), g.len(), None, logits.is_some());
                self.tokens.extend_from_slice(g);
                if let Some(f) = &mut logits { for t in 0..g.len() { let l = self.read_logits(self.logits_at(step, g.len(), t)); f(&l); } }
            }
            self.main.sync();
        }
        self.wait_service();
        self.service(false);
    }

    /// Times every decode kernel: many launches back to back, so launch and barrier overhead is included once each.
    pub fn profile(&mut self) {
        let m = self.m.clone();
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, m.eps);
        let (g, gb) = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some((*g, b)) } else { None }).unwrap();
        let a = m.blocks.iter().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(*a) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(*q) } else { None }).unwrap();
        let (du, dd) = m.blocks.iter().find_map(|b| if let Ffn::Dense(u, d) = &b.ffn { Some((*u, *d)) } else { None }).unwrap();
        let route: [u32; 31] = std::array::from_fn(|i| if i == 0 || i >= 21 { 0 } else { 1 });
        let mut route = route;
        { let c = self.svc.cache.lock().unwrap(); let mut r = (0..c.0.slots.len()).filter(|&x| c.0.slots[x] >= 0); for x in &mut route[21..31] { *x = r.next().unwrap() as u32 * 37 % 4000 + 100; } }
        s.copy_h2d(sc.route, route.as_ptr() as *const u8, 124);
        s.sync();
        let mut total = 0.0;
        let mut t = |name: &str, per_token: usize, bytes: usize, f: &dyn Fn()| {
            let n = 300;
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..n { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
            total += us * per_token as f64;
            println!("{name:28} {us:8.1} us x {per_token:3} = {:7.0} us  {:5.0} GB/s", us * per_token as f64, bytes as f64 / us / 1000.0);
        };
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.xr, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: sc.hid + 16384 };
        let half = (cpu::W_NIB + cpu::W_SCL) * KX;
        let at = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: 4095, t: 1, chunk: 32, stride: 4096, eps: 1e-6 };
        t("wide", 69, 0, &|| self.wide(k.d_wide, 1, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("router (gate + down)", 28, q.down.bytes() + 512 * H * 4, &|| s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat }));
        t("route + mail", 28, 0, &|| s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table, route: sc.route + 1024, mail: p(self.mails) + (MOE * VT * 4096 - 4096) as Ptr, seq: 0, batch: 1 }));
        t("GDP projection", 32, g.proj.bytes(), &|| self.gemv(&g.proj, sc.xa, sc.proj, 1));
        t("GDP recurrence", 32, 0, &|| s.launch(k.d_gdp, (24, 1), 256, &GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: 0, s: (32 * CONV) as Ptr, ring: 0, t: 1, eps }));
        t("GDP output", 32, g.out.bytes(), &|| self.gemv(&g.out, sc.o, sc.um, 1));
        t("experts + shared, layer 1", 28, q.s1.bytes() + half, &|| s.launch(self.kt.d_ffn1[0], (1024 + 214, 1), 96, &f));
        t("experts + shared, layer 2", 28, q.s2.bytes() + half, &|| s.launch(self.kt.d_ffn2[0], (768 + 60, 1), 128, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: sc.hid + 16384, ey: sc.part, ..f }));
        t("merge", 28, 0, &|| s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps }));
        t("latent up", 28, q.up.bytes(), &|| self.gemv(&q.up, sc.conv, sc.uu, 1));
        t("attention projection", 8, a.proj.bytes(), &|| self.gemv(&a.proj, sc.xa, sc.proj, 1));
        t("attention output", 8, a.out.bytes(), &|| self.gemv(&a.out, sc.o, sc.um, 1));
        t("indexer score + top 2048", 8, 0, &|| { s.launch(self.kt.d_idx_score[0], (32, 1), 32, &AttnA { x: sc.iq, ..at }); self.top(sc.score, sc.list, 4096, 4096, 1, 1); });
        t("dot + softmax + values", 8, 0, &|| { s.launch(k.a_dot, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.a_soft, (16, 1), 256, &at); s.launch(k.a_val, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.d_attn_sum, (16, 1), 256, &at); });
        t("dense up", 4, du.bytes(), &|| s.launch(self.kt.d_gemv_3072_act[0], (groups(du.n, 4), 1), 96, &Gemv { w: du.w, s: du.s, x: sc.xr, y: sc.hid, rows: du.n as i32 }));
        t("dense down", 4, dd.bytes(), &|| self.gemv(&dd, sc.hid, sc.us, 1));
        t("output head", 1, m.head.bytes(), &|| self.gemv(&m.head, sc.xa, sc.vocab, 1));
        if let Some(d) = &m.draft { t("draft head, one guess", 0, 0, &|| self.draft_step(d, p(self.h_ids), sc.xa, 1, 2048, sc.token + 68, p(self.guess_at(0)), p(self.mails) + (MOE * VT * 4096) as Ptr)); }
        println!("sum {:.2} ms per token", total / 1000.0);
        self.bandwidth();
    }

    /// Speed of whole tokens if every expert were in VRAM: the GPU's table points all experts at resident slots for the test.
    /// The text is nonsense, the work and memory traffic are real.
    pub fn all_hot(&mut self) {
        self.reset();
        let ids: Vec<u32> = (0..65).map(|i| 2000 + i * 7).collect();
        self.prepare(&ids);
        let swaps = std::mem::replace(&mut self.opt.swaps, 0);
        let live: Vec<i32> = { let g = self.svc.cache.lock().unwrap(); (0..g.0.slots.len()).filter(|&s| g.0.slots[s] >= 0).map(|s| s as i32).collect() };
        let t: Vec<i32> = (0..ALL).map(|e| live[e % live.len()]).collect();
        for n in 1..=VT {
            self.reset(); // a growing context would bring the real table back
            self.prepare(&ids);
            self.main.sync();
            self.main.copy_h2d(self.table, t.as_ptr() as *const u8, t.len() * 4);
            self.main.sync();
            let before = self.stats();
            let ids: Vec<u32> = (0..n * 256).map(|i| 3000 + (i * 13) as u32 % 4000).collect();
            self.feed(&ids[..n * 16], n, None);
            let t0 = Instant::now();
            self.feed(&ids, n, None);
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 256.0;
            println!("pass over {n} token(s), every expert in VRAM, without the output head: {ms:.2} ms = {:.2} ms per token ({} cold)", ms / n as f64, self.stats().cold - before.cold);
        }
        self.opt.swaps = swaps;
        { let g = self.svc.clone(); let g = g.cache.lock().unwrap(); self.push_table(&g.0); }
        self.main.sync();
        self.reset();
    }

    /// Times the prefill kernels on a full mixer pass (2048 tokens) or chunk.
    pub fn profile_prefill(&mut self) {
        self.reset();
        self.prompt_room(2 * SUB);
        let m = self.m.clone();
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, m.eps);
        let (g, gb) = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some((*g, b)) } else { None }).unwrap();
        let a = m.blocks.iter().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(*a) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(*q) } else { None }).unwrap();
        let (du, dd) = m.blocks.iter().find_map(|b| if let Ffn::Dense(u, d) = &b.ffn { Some((*u, *d)) } else { None }).unwrap();
        let n = SUB;
        let mut total = 0.0;
        // `times`: passes of 2048 tokens for a 4096-token prompt
        let mut t = |name: &str, times: usize, macs: f64, f: &dyn Fn()| {
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..4 { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 4.0;
            total += us * times as f64;
            println!("{name:28} {us:8.0} us x {times:3} = {:7.1} ms  {:5.1} T mult-adds/s", us * times as f64 / 1000.0, macs / us / 1e6);
        };
        let mac = |m: &Mat| (m.k * m.n * n) as f64;
        t("wide", 69 * 2, 0.0, &|| self.wide(k.p_wide, n, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("gate", 56, (n * 512 * H * 2) as f64, &|| s.launch(k.p_gate, (groups(n, 128), 4), 128, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: n as i32 }));
        t("latent down", 56, mac(&q.down), &|| self.gemm(&q.down, sc.xr, sc.lat, n, false));
        t("route", 56, 0.0, &|| s.launch(k.p_route, (n as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) }));
        t("GDP projection", 64, mac(&g.proj), &|| self.gemm(&g.proj, sc.xa, sc.proj, n, false));
        let z = (32 * CONV) as Ptr;
        let x = PGdp { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: self.state[1], conv_out: self.state[2], ssm_in: self.state[1] + z, ssm_out: self.state[2] + z, o: sc.o, t: n as i32, eps };
        t("GDP convolution", 64, 0.0, &|| s.launch(k.p_conv, (66, n as u32), 256, &x));
        t("GDP recurrence", 64, 0.0, &|| s.launch(k.p_gdp, (24, 16), 32, &x));
        t("GDP norm", 64, 0.0, &|| s.launch(k.p_gdp_norm, (24, n as u32), 32, &x));
        t("GDP output", 64, mac(&g.out), &|| self.gemm(&g.out, sc.o, sc.um, n, false));
        t("attention, all of it", 16, 0.0, &|| self.attention(&a, sc.xa, sc.um, 2048, n));
        t("shared expert 1", 56, mac(&q.s1), &|| self.gemm(&q.s1, sc.xr, sc.inter, n, true));
        t("shared expert 2", 56, mac(&q.s2), &|| self.gemm(&q.s2, sc.inter, sc.us, n, false));
        t("latent up", 56, mac(&q.up), &|| self.gemm(&q.up, sc.lat, sc.uu, n, false));
        t("dense up", 8, mac(&du), &|| self.gemm(&du, sc.xr, sc.inter, n, true));
        t("dense down", 8, mac(&dd), &|| self.gemm(&dd, sc.inter, sc.us, n, false));
        // 160 experts with 128 tokens each = 20480 pairs = one chunk of 2048
        for cap in [TASKS] {
            let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap, batches: vec![] };
            let mut i = 0u32;
            for e in 0..160 { let v: Vec<u32> = (0..128).map(|_| { i += 1; (i - 1) % (n * KX) as u32 }).collect(); w.add(&v, self.slot(30 + e * 7), None); }
            w.close(None);
            s.copy_h2d(sc.groups, self.h_groups as *const u8, w.ng * 16);
            s.copy_h2d(sc.tasks, self.h_tasks as *const u8, w.nt * 4);
            s.sync();
            {
                let f2 = k.p_expert2;
                t("routed experts", 56, w.nt as f64 * (2 * I * L) as f64, &|| for b in &w.batches {
                    let x = ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part };
                    s.launch(k.p_expert1, ((b.g1 - b.g0) as u32, 16), 128, &x);
                    s.launch(f2, ((b.g1 - b.g0) as u32, 3), 128, &x);
                });
            }
        }
        t("merge", 56, 0.0, &|| s.launch(k.p_merge, (n as u32, 1), 256, &PMerge { wts: p(self.h_wts), on_gpu: p(self.h_on), part: sc.part, cpu: 0, norm: q.norm, out: sc.lat, eps }));
        println!("sum {:.2} s for 4096 tokens = {:.0} tok/s", total / 1e6, 4096.0 / total * 1e6);
        self.main.sync();
        self.sc = self.small;
        self.fit_kv(1);
        self.reset();
    }
    /// Streaming speed over weights that do not fit the GPU's cache.
    pub fn bandwidth(&self) {
        let s = self.main;
        let run = |name: &str, list: &[Mat]| {
            let bytes: usize = list.iter().map(|m| m.bytes()).sum();
            let mut best = f64::MAX;
            for _ in 0..6 {
                s.sync();
                let t = Instant::now();
                for m in list { self.gemv(m, self.sc.xa, self.sc.vocab, 1); }
                s.record(self.ev[7]);
                s.sync();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{name:44} {:6.0} MB {:6.0} GB/s", bytes as f64 / 1e6, bytes as f64 / best / 1e9);
        };
        let mats: Vec<Mat> = self.m.blocks.iter().filter_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some(g.proj) } else { None }).collect();
        run("all GDP projections, one after another", &mats);
        run("output head", &[self.m.head]);
        let h = self.m.head;
        let cut = |base: Ptr, n: usize| -> Vec<Mat> { (0..n).map(|i| { let w = base + (i * 18432 * 3264) as Ptr; Mat { w, s: w + (18432 * 3072) as Ptr, k: 3072, n: 18432 } }).collect() };
        run("output head memory, as 14 matrices", &cut(h.w, 14));
        for g in [0, self.arena_len / 4, self.arena_len / 2] { run(&format!("expert arena at {:.1} GiB, as 14 matrices", g as f64 / (1u64 << 30) as f64), &cut(self.arena + g as Ptr, 14)); }
    }
    pub fn timeline(&self) {
        let l = self.svc.line.lock().unwrap();
        let moe: Vec<usize> = self.m.blocks.iter().enumerate().filter(|b| matches!(b.1.ffn, Ffn::Moe(_))).map(|b| b.0).collect();
        let n = l.n.max(1) as f64;
        println!("launching a token takes the CPU {:.0} us; time from the previous MoE layer's mail to this one's (us), CPU answer time, cold experts:", l.launch * 1e6 / l.launches.max(1) as f64);
        for i in 0..MOE { println!("  block {:2} {:6.0} {:6.0} {:5.2}", moe[i], l.gap[i] * 1e6 / n, l.reply[i] * 1e6 / n, l.cold[i] as f64 / n); }
        println!("  slow moments (token, layer, reply ms, gap ms): {:?}", l.worst.iter().take(40).map(|w| (w.1, w.2, (w.0 * 1e3) as i32, (w.3 * 1e3) as i32)).collect::<Vec<_>>());
        println!("  total {:.0} us", l.gap.iter().sum::<f64>() * 1e6 / n);
    }

    /// After `feed`: scores every position for the last attention layer again and compares the GPU's choice of 2048 with a
    /// plain sort, and the scores with ones computed here from the cached keys.
    pub fn verify_indexer(&self) -> Result<String, String> {
        let n = self.tokens.len();
        if n <= TOPN { return Ok("context too short for the indexer".into()); }
        let sc = &self.sc;
        let a = self.m.blocks.iter().rev().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(a) } else { None }).unwrap();
        self.main.sync();
        self.main.launch(self.kt.d_idx_score[0], (groups(n, 128), 1), 32, &AttnA { x: sc.iq, kv: self.kv_end, q: 0, iw: sc.aiw, nw: 0, nb: 0, y: 0, score: sc.score, list: 0, dots: 0, part: 0, layer: a.layer as i32, pos: n as i32 - 1, t: 1, chunk: 32, stride: n as i32, eps: 1e-6 });
        self.top(sc.score, sc.list, n, n, 1, 1);
        self.main.sync();
        let get = |p: Ptr, bytes: usize| { let mut v = vec![0u32; bytes / 4]; self.main.copy_d2h(v.as_mut_ptr() as *mut u8, p, bytes); self.main.sync(); v };
        let f = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let score = f(get(sc.score, n * 4));
        let list = get(sc.list, TOPN * 4);
        let mut want: Vec<u32> = (0..n as u32).collect();
        want.sort_by(|&x, &y| score[y as usize].total_cmp(&score[x as usize]).then(x.cmp(&y)));
        want.truncate(TOPN);
        want.sort();
        if want != list { return Err(format!("the GPU's 2048 positions differ from a plain sort in {} places", want.iter().zip(&list).filter(|(a, b)| a != b).count())); }
        let (q, w) = (f(get(sc.iq, 2048)), f(get(sc.aiw, 16)));
        let mut worst = 0f32;
        let step = (n / 400).max(1);
        for j in (0..n).step_by(step) {
            let at = self.kv_end - ((j / KV_POS + 1) * KV_BLOCK) as Ptr + (a.layer * KV_POS * 1280 + KV_POS * 1024 + j % KV_POS * 256) as Ptr;
            let k: Vec<f32> = get(at, 256).iter().flat_map(|&x| [x as u16, (x >> 16) as u16]).map(crate::gguf::f16_to_f32).collect();
            let s: f32 = (0..4).map(|h| w[h] * (0..128).map(|i| q[h * 128 + i] * k[i]).sum::<f32>().max(0.0)).sum();
            worst = worst.max((s - score[j]).abs());
        }
        let top = score.iter().copied().fold(f32::MIN, f32::max);
        Ok(format!("the 2048 chosen of {n} positions match a plain sort exactly (from {} to {}); scores recomputed on the CPU differ by at most {worst:.1e} (best score {top:.2})", list[0], list[TOPN - 1]))
    }

    fn start_service(&self) {
        let (svc, pool, m) = (self.svc.clone(), self.pool.clone(), self.m.clone());
        let (mails, replies, flags) = (self.mails as usize, self.replies as usize, self.reply_flags as usize);
        std::thread::Builder::new().name("cold experts".into()).spawn(move || {
            cpu::pin(0);
            let mut step = 0u64; // layers answered, as a sequence counter
            let mut inter = vec![0f32; VT * KX * I];
            let mut part = vec![0f32; VT * KX * L];
            let mut lat = vec![[0f32; L]; VT];

            let mut used: Vec<u32> = Vec::with_capacity(MOE * KX);
            let mut st = Stats::default();
            let mut last = Instant::now();
            let (mut gap, mut reply, mut colds) = ([0f64; MOE], [0f64; MOE], [0u32; MOE]);
            loop {
                if !svc.on.load(Acquire) { std::thread::sleep(std::time::Duration::from_micros(200)); continue; }
                if let Some(s) = svc.reset.lock().unwrap().take() { step = s as u64 - 1; svc.done.store(s, Release); }
                let want = step as u32 + 1;
                if want == svc.target.load(Acquire) { std::hint::spin_loop(); continue; }
                let mi = (want as usize - 1) % MOE;
                let mail = |t: usize| unsafe { &*((mails + (mi * VT + t) * 4096) as *const Mail) };
                let wait = |t: usize| { let mut n = 0u32; while (mail(t).seq.load(Acquire).wrapping_sub(want) as i32) < 0 { n += 1; if n > 4_000_000 { std::thread::yield_now(); } else { std::hint::spin_loop(); } } };
                wait(0);
                let now = Instant::now();
                gap[mi] = (now - last).as_secs_f64();
                last = now;
                let batch = unsafe { std::ptr::read_volatile(&mail(0).batch) } as usize;
                let mut cold: [(usize, f32, usize); VT * KX] = [(0, 0.0, 0); VT * KX]; // expert, weight, token
                let mut nc = 0;
                for t in 0..batch {
                    wait(t);
                    let r = unsafe { std::ptr::read_volatile(&(mail(t).ids, mail(t).wts, mail(t).slots)) };
                    let before = nc;
                    for j in 0..KX {
                        used.push((mi * EXPERTS) as u32 + r.0[j]);
                        if r.2[j] < 0 { cold[nc] = (mi * EXPERTS + r.0[j] as usize, r.1[j], t); nc += 1; }
                    }
                    if nc > before { lat[t] = mail(t).lat; } // out of uncached-for-the-GPU memory into L1
                }
                if nc > 0 {
                    let t0 = Instant::now();
                    let (ip, pp) = (inter.as_mut_ptr() as usize, part.as_mut_ptr() as usize);
                    let per = 16;
                    // Tokens that share an expert share one read of it from RAM: `of[u]` lists the entries of expert u.
                    let mut of = [(0usize, [0usize; VT], 0usize); VT * KX];
                    let mut nu = 0;
                    for e in 0..nc {
                        let u = (0..nu).find(|&u| of[u].0 == cold[e].0).unwrap_or(nu);
                        if u == nu { of[u] = (cold[e].0, [0; VT], 0); nu += 1; }
                        let o = &mut of[u];
                        o.1[o.2] = e;
                        o.2 += 1;
                    }
                    st.reads += nu as u64;
                    let (cold, lat, of) = (&cold, &lat, &of);
                    pool.run(nu * per, &|j| unsafe {
                        let (o, q) = (&of[j / per], j % per);
                        for &e in &o.1[..o.2] { cpu::layer1(m.expert(o.0), lat[cold[e].2].as_ptr(), q * I / per, (q + 1) * I / per, (ip as *mut f32).add(e * I)); }
                    });
                    pool.run(nu * cpu::PIECES, &|j| unsafe {
                        let (o, q) = (&of[j / cpu::PIECES], j % cpu::PIECES);
                        for &e in &o.1[..o.2] { cpu::layer2(m.expert(o.0), (ip as *const f32).add(e * I), q, (pp as *mut f32).add(e * L)); }
                    });
                    for t in 0..batch {
                        let mut sum = [0f32; L];
                        for e in 0..nc { if cold[e].2 == t { unsafe { cpu::axpy(cold[e].1, part.as_ptr().add(e * L), sum.as_mut_ptr(), L) }; } }
                        unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr(), (replies + (mi * VT + t) * L * 4) as *mut f32, L); }
                    }
                    unsafe { (*((flags + mi * 64) as *const AtomicU32)).store(want, Release); }
                    st.cpu_us += t0.elapsed().as_micros() as u64;
                }
                reply[mi] = now.elapsed().as_secs_f64();
                colds[mi] = nc as u32;
                st.lookups += (KX * batch) as u64;
                st.cold += nc as u64;
                step += 1;
                if mi == MOE - 1 {
                    let mut g = svc.cache.lock().unwrap();
                    let (c, s) = &mut *g;
                    let decay = 1.0 - 1.0 / f32::from_bits(svc.memory.load(Relaxed));
                    let d = decay.powi(batch as i32);
                    for h in &mut c.heat { *h *= d; }
                    for &e in &used { c.heat[e as usize] += 1.0 - decay; }
                    s.lookups += st.lookups; s.cold += st.cold; s.reads += st.reads; s.cpu_us += st.cpu_us;
                    st = Stats::default();
                    used.clear();
                    let mut l = svc.line.lock().unwrap();
                    for i in 0..MOE { l.gap[i] += gap[i]; l.reply[i] += reply[i]; l.cold[i] += colds[i]; }
                    l.n += 1;
                    let n = l.n;
                    for i in 0..MOE { if reply[i] > 2e-3 || (gap[i] > 4e-3 && i > 0) { l.worst.push((reply[i], n, i, gap[i])); } }
                }
                svc.done.store(step as u32 + 1, Release);
            }
        }).unwrap();
    }

    // ------------------------------------------------------------ sessions
    /// Brings the state to just before the last token of `ids`, reusing as much of the current sequence as possible.
    /// Returns (tokens reused, tokens processed).
    pub fn prepare(&mut self, ids: &[u32]) -> (usize, usize) {
        let want = ids.len() - 1;
        let same = self.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(want);
        if self.tokens.len() > same {
            // back to the newest checkpoint on the shared part
            while self.marks.last().is_some_and(|m| m.pos > same) { let m = self.marks.pop().unwrap(); self.spare.push(m.buf); }
            let pos = self.marks.last().map_or(0, |m| m.pos);
            self.main.sync();
            match self.marks.last() {
                Some(m) => self.main.copy_h2d(self.state[self.ring], m.buf, STATE),
                None => self.main.zero(self.state[self.ring], STATE),
            }
            self.main.sync();
            self.pairs = self.pairs.saturating_sub(self.tokens.len() - pos);
            self.last_n = 0;
            self.tokens.truncate(pos);
        }
        let reused = self.tokens.len();
        let rest = &ids[reused..want];
        for (at, p) in self.pictures.clone() { if at < want && at + p.tokens() > reused && p.seen().is_none() && !self.cancel.load(Relaxed) { self.read_picture(&p); } }
        if rest.len() <= 4 && rest.iter().all(|&t| word(t) == t) { self.fit_kv(want + 1); if !rest.is_empty() { self.feed(rest, 1, None); } } else { self.prefill(rest, None); }
        self.splits.clear();
        self.mark(false);
        (reused, rest.len())
    }
    /// Loads the picture reader into RAM if it is not there yet. Needed before a prompt with these pictures (and their places).
    pub fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        for (at, p) in pictures {
            if Eyes::room(p) + at.div_ceil(KV_POS).max(1) * KV_BLOCK + FEWEST * SLOT > self.arena_len { return Err("this picture needs more VRAM than this graphics card can spare: send a smaller one".into()); }
        }
        if self.eyes.is_none() { self.eyes = Some(Eyes::load(file.ok_or("there is no picture reader")?)?); }
        Ok(())
    }
    /// Some experts give way while the picture is read; reading the prompt right after brings them back.
    fn read_picture(&mut self, p: &Picture) {
        let (pos, size) = (self.tokens.len(), Eyes::room(p));
        self.main.sync();
        self.room(pos, size);
        self.eyes.as_ref().expect("open_eyes comes first").read(p, self.kv_end - (pos.div_ceil(KV_POS).max(1) * KV_BLOCK + size) as Ptr, self.main, self.copy, &self.ferry);
    }
    /// Puts what the picture reader saw where the embeddings of the pictures' tokens would be, in a chunk from `pos` on.
    fn place_pictures(&self, pos: usize, t: usize) {
        let rows = t.next_multiple_of(SUB).min(self.opt.chunk) / 2; // fit into sc.um
        for (at, p) in &self.pictures {
            let (mut i, end) = (pos.max(*at), (pos + t).min(at + p.tokens()));
            while i < end {
                let n = rows.min(end - i);
                let seen = &p.seen().expect("read before the prompt")[(i - at) * H..];
                self.main.sync(); // the piece before has left sc.um
                self.main.copy_h2d(self.sc.um, seen.as_ptr() as _, n * H * 4);
                #[repr(C)] #[derive(Clone, Copy)] struct Put { x: Ptr, st: Ptr }
                self.main.launch(self.k.v_put, (n as u32, 1), 256, &Put { x: self.sc.um, st: self.sc.st + ((i - pos) * 3 * H * 4) as Ptr });
                i += n;
            }
        }
    }
    /// Keeps a checkpoint at this position of the next prompt: a point where other conversations are likely to branch off.
    pub fn split_at(&mut self, pos: usize) { if pos >= 1024 { self.splits.push(pos); } }
    /// How many tokens of `ids` a conversation can keep: up to its newest checkpoint on the common part.
    fn keeps(tokens: &[u32], marks: impl Iterator<Item = usize>, ids: &[u32]) -> usize {
        let same = tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
        if same == tokens.len() { same } else { marks.filter(|&p| p <= same).max().unwrap_or(0) }
    }
    /// Before `prepare`: if `ids` goes on from a conversation set aside in RAM, brings that one back; if it would overwrite
    /// much of the present one, sets that one aside first. Returns whether one was brought back.
    pub fn switch_to(&mut self, ids: &[u32]) -> bool {
        if self.opt.park == 0 { return false; }
        let here = Self::keeps(&self.tokens, self.marks.iter().map(|m| m.pos), ids);
        // Where this prompt leaves a conversation we know, the next one may well leave too: a checkpoint there will serve it.
        let common = |t: &[u32]| t.iter().zip(ids).take_while(|(a, b)| a == b).count();
        let fork = self.parked.iter().map(|p| common(&p.tokens)).chain(std::iter::once(common(&self.tokens))).max().unwrap();
        if fork + 1024 < ids.len() && self.splits.iter().all(|s| s.abs_diff(fork) > 512) { self.splits.push(fork); }
        let best = self.parked.iter().enumerate().map(|(i, p)| (Self::keeps(&p.tokens, p.marks.iter().map(|m| m.0), ids), i)).max(); // (kept, which)
        let back = best.filter(|b| b.0 > here + 1024);
        // A new answer to the same question loses little; another conversation loses nearly everything.
        let mut next = back.map(|(keep, i)| if keep > self.parked[i].tokens.len() / 4 * 3 { self.parked.remove(i) } else { self.clock += 1; self.parked[i].used = self.clock; self.parked[i].branch(keep) });
        if self.tokens.len() >= 2048 && self.tokens.len() - here > self.tokens.len() / 4 { self.set_aside(); }
        if let Some(p) = next.take() { self.bring_back(p); return true; }
        false
    }
    fn set_aside(&mut self) {
        self.main.sync();
        let grab = |from: Ptr, n: usize| { let mut v: Vec<u8> = Vec::with_capacity(n); unsafe { v.set_len(n); } self.main.copy_d2h(v.as_mut_ptr(), from, n); self.main.sync(); v };
        let n = self.tokens.len().div_ceil(KV_POS) * KV_BLOCK;
        let newest = self.marks.len().saturating_sub(3);
        let keep: Vec<&Checkpoint> = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= newest).map(|x| x.1).collect();
        let need = n + (1 + keep.len()) * STATE;
        if need > self.opt.park { return; }
        // an earlier copy of the same conversation is of no more use
        let tokens = &self.tokens;
        self.parked.retain(|p| !tokens.starts_with(&p.tokens));
        while self.parked.iter().map(|p| p.bytes()).sum::<usize>() + need > self.opt.park {
            let i = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used).unwrap();
            self.parked.remove(i);
        }
        let marks = keep.iter().map(|m| (m.pos, m.base, unsafe { std::slice::from_raw_parts(m.buf, STATE) }.to_vec())).collect();
        self.clock += 1;
        self.parked.push(Parked { tokens: self.tokens.clone(), kv: grab(self.kv_end - n as Ptr, n), state: grab(self.state[self.ring], STATE), marks, used: self.clock });
    }
    fn bring_back(&mut self, p: Parked) {
        self.main.sync();
        while let Some(m) = self.marks.pop() { self.spare.push(m.buf); }
        self.fit_kv(p.tokens.len() + 1);
        self.main.copy_h2d(self.kv_end - p.kv.len() as Ptr, p.kv.as_ptr(), p.kv.len());
        self.main.copy_h2d(self.state[self.ring], p.state.as_ptr(), STATE);
        self.main.sync();
        for (pos, base, v) in &p.marks {
            let Some(buf) = self.spare.pop() else { break };
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), buf, STATE) };
            self.marks.push(Checkpoint { pos: *pos, buf, base: *base });
        }
        self.tokens = p.tokens;
        (self.pairs, self.last_n) = (0, 0); // the draft head starts afresh: that costs a few guesses, no correctness
    }
    pub fn reset(&mut self) {
        self.main.sync();
        self.main.zero(self.state[self.ring], STATE);
        self.main.sync();
        self.tokens.clear();
        (self.pairs, self.last_n) = (0, 0);
        while let Some(m) = self.marks.pop() { self.spare.push(m.buf); }
    }
    /// Saves the recurrent state so that a later prompt can branch off here.
    fn mark(&mut self, base: bool) {
        let pos = self.tokens.len();
        if pos == 0 || self.marks.last().is_some_and(|m| m.pos >= pos) { return; }
        if self.spare.is_empty() {
            if self.marks.len() < 2 { return; }
            // drop the one whose loss leaves the smallest gap
            let bases = self.marks.iter().filter(|m| m.base).count();
            if bases > 4 { self.marks.iter_mut().find(|m| m.base).unwrap().base = false; }
            let i = (0..self.marks.len() - 1).filter(|&i| !self.marks[i].base).min_by_key(|&i| self.marks[i + 1].pos - if i == 0 { 0 } else { self.marks[i - 1].pos }).unwrap();
            let m = self.marks.remove(i);
            self.spare.push(m.buf);
        }
        let buf = self.spare.pop().unwrap();
        self.main.copy_d2h(buf, self.state[self.ring], STATE);
        self.main.sync();
        self.marks.push(Checkpoint { pos, buf, base });
    }

    // ------------------------------------------------------------ prefill
    fn signal(&mut self) -> u32 {
        self.flag_seq = self.flag_seq.wrapping_add(1);
        #[repr(C)] #[derive(Clone, Copy)] struct A { flag: Ptr, v: u32 }
        self.main.launch(self.k.d_flag, (1, 1), 1, &A { flag: p(self.flag), v: self.flag_seq });
        self.flag_seq
    }
    fn flush(&self) { self.main.record(self.ev[7]); }

    /// Prefill that also returns the logits of every position from `from` on (for checks; slow).
    pub fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32])) { self.prefill(ids, Some((from, f))); }
    pub fn prefill(&mut self, ids: &[u32], mut logits: Option<(usize, &mut dyn FnMut(&[f32]))>) {
        self.wait_service();
        let t0 = Instant::now();
        let mut at = 0;
        while at < ids.len() && !self.cancel.load(Relaxed) {
            // a chunk also ends where a checkpoint is wanted
            let (now, end) = (self.tokens.len(), self.tokens.len() + ids.len() - at);
            let split = self.splits.iter().copied().filter(|&s| s >= now + 512 && s < end).min().map(|s| s - now);
            let t = (ids.len() - at).min(self.opt.chunk).min(split.unwrap_or(usize::MAX));
            self.ring_of(PARTS); // gives the borrowed slots back first: the room for this chunk may come out of them
            self.prompt_room(t);
            self.ring_of((t / 128).min(self.n_slots / (8 * STAGE)).clamp(PARTS, MAX_PARTS)); // at most an eighth of the experts in VRAM
            if self.svc.cache.lock().unwrap().0.slots.contains(&-1) { self.fill(); }
            self.last_chunk = at + t == ids.len();
            self.chunk(&ids[at..at + t]);
            if let Some((from, f)) = logits.as_mut().filter(|l| l.0 < at + t) {
                // FP32 head reads of all tokens, then the decode head one token at a time
                let m = self.m.clone();
                self.wide(self.k.d_wide, t, None, Some((self.sc.xa, &m.head_read)), None);
                for i in from.saturating_sub(at)..t {
                    self.gemv(&m.head, self.sc.xa + (i * H * 4) as Ptr, self.sc.vocab, 1);
                    let l = self.read_logits(self.sc.vocab);
                    f(&l);
                }
            }
            self.last_n = 0;
            if let Some(d) = &self.m.clone().draft {
                // the draft head sees the last SEEN pairs of the prompt
                self.wide(self.k.d_wide, t, None, Some((self.sc.xa, &self.m.head_read)), None);
                let st = ids.len().saturating_sub(SEEN).max(at) - at;
                for i in (st..t.saturating_sub(1)).step_by(VT) {
                    let n = VT.min(t - 1 - i);
                    self.draft_in(d, p(self.h_ids) + (i * 4 + 4) as Ptr, self.sc.xa + (i * H * 4) as Ptr, n, self.pairs);
                    self.pairs += n;
                }
                if at + t == ids.len() {
                    let r = &self.m.head_read;
                    self.main.launch(self.k.d_wide, (1, 1), 256, &Wide { st: self.sc.st + ((t - 1) * 3 * H * 4) as Ptr, u1: 0, u2: 0, n1: r.norm, o1: self.small.xa, n2: 0, o2: 0, wr: [0.0; 3], rt: [0.0; 3], r1: r.r, r2: [0.0; 3], eps: self.m.eps });
                    (self.last_h, self.last_n) = (self.small.xa, 1);
                }
                self.main.sync();
            }
            self.tokens.extend_from_slice(&ids[at..at + t]);
            at += t;
            if at < ids.len() { self.mark(split == Some(t)); }
        }
        self.main.sync();
        self.copy.sync();
        self.sc = self.small;
        self.ring_of(PARTS);
        self.fit_kv(self.tokens.len() + 1);
        self.rebalance((ids.len() / 16).min(1200));
        self.times[5] += t0.elapsed().as_secs_f64();
    }

    /// Makes room for `t` more positions and for the buffers to read them with.
    fn prompt_room(&mut self, t: usize) {
        let c = t.next_multiple_of(SUB).min(self.opt.chunk);
        let (pos, size) = (self.tokens.len() + t, self.small.size(c));
        self.main.sync();
        self.room(pos, size);
        let mut at = self.kv_end - (pos.div_ceil(KV_POS).max(1) * KV_BLOCK + size) as Ptr;
        self.sc = self.small.sized(&mut |n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p }, c, 0);
    }
    fn chunk(&mut self, ids: &[u32]) {
        let m = self.m.clone();
        let t = ids.len();
        let pos = self.tokens.len();
        let k = self.k;
        let s = self.main;
        let eps = m.eps;
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        s.launch(k.d_embed, (t as u32, 1), 96, &Embed { table: m.embed_dev, ids: p(self.h_ids), st: self.sc.st });
        self.place_pictures(pos, t);
        let (r1, r2) = self.next_reads(&m, 0);
        self.wide(k.p_wide, t, None, r1, r2);
        let ring0 = self.ring;
        let subs = t.div_ceil(SUB);
        let mut gi = 0;
        for (b, blk) in m.blocks.iter().enumerate() {
            let mut seq = 0;
            if let Ffn::Moe(q) = &blk.ffn {
                let sc = &self.sc;
                s.launch(k.p_gate, (groups(t, 128), 4), 128, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: t as i32 });
                self.gemm(&q.down, sc.xr, sc.lat, t, false);
                s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) });
                s.copy_d2h(self.h_lat as *mut u8, sc.lat, t * L * 2);
                seq = self.signal();
                self.flush();
            }
            let sc = &self.sc;
            for j in 0..subs {
                let (o, n) = (j * SUB, SUB.min(t - j * SUB));
                let x = sc.xa + (o * H * 2) as Ptr;
                let um = sc.um + (o * H * 2) as Ptr;
                match &blk.mixer {
                    Mixer::Gdp(g) => {
                        self.gemm(&g.proj, x, sc.proj, n, false);
                        let (from, to) = (self.state[(ring0 + j) % RING], self.state[(ring0 + j + 1) % RING]);
                        let (c, z) = ((gi * CONV) as Ptr, (32 * CONV + gi * SSM) as Ptr);
                        let a = PGdp { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: from + c, conv_out: to + c, ssm_in: from + z, ssm_out: to + z, o: sc.o, t: n as i32, eps };
                        s.launch(k.p_conv, (66, n as u32), 256, &a);
                        s.launch(k.p_gdp, (24, 16), 32, &a);
                        s.launch(k.p_gdp_norm, (24, n as u32), 32, &a);
                        self.gemm(&g.out, sc.o, um, n, false);
                    }
                    Mixer::Attn(a) => self.attention(a, x, um, pos + o, n),
                }
            }
            if matches!(blk.mixer, Mixer::Gdp(_)) { gi += 1; }
            let (r1, r2) = self.next_reads(&m, b + 1);
            let sc = &self.sc;
            let xf = sc.xr;
            match &blk.ffn {
                Ffn::None => self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), r1, r2),
                Ffn::Dense(up, down) => {
                    self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    for o in (0..t).step_by(SUB) {
                        let n = SUB.min(t - o);
                        self.gemm(up, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.gemm(down, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.wide(k.p_wide, t, Some((sc.us, 0, &blk.fwrite)), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    for o in (0..t).step_by(TASKS) {
                        let n = TASKS.min(t - o);
                        self.gemm(&q.s1, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.gemm(&q.s2, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.flush();
                    let cpu = self.experts(q, t, seq);
                    let sc = &self.sc;
                    s.launch(k.p_merge, (t as u32, 1), 256, &PMerge { wts: p(self.h_wts), on_gpu: p(self.h_on), part: sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, norm: q.norm, out: sc.lat, eps });
                    self.gemm(&q.up, sc.lat, sc.uu, t, false);
                    self.wide(k.p_wide, t, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2);
                }
            }
            if b % 8 == 7 { self.flush(); }
        }
        self.ring = (ring0 + subs) % RING;
        let t1 = Instant::now();
        s.sync();
        self.times[4] += t1.elapsed().as_secs_f64();
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }

    fn attention(&self, a: &Attn, x: Ptr, um: Ptr, pos: usize, n: usize) {
        let (k, s, sc) = (self.k, self.main, &self.sc);
        self.gemm(&a.proj, x, sc.proj, n, false);
        let end = pos + n;
        let base = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 64, stride: end as i32, eps: 1e-6 };
        s.launch(k.p_attn_prep, (n as u32, 1), 256, &base);
        if end > TOPN {
            s.launch(k.p_idx_norm, (n as u32, 1), 256, &AttnA { x, nw: a.qw, nb: a.qb_b, y: um, ..base }); // um is free until the output
            self.gemm(&a.qb, um, sc.iq, n, false);
        }
        let batch = sc.abatch.min(sc.score_len / end).max(1);
        for o in (0..n).step_by(batch) {
            let c = batch.min(n - o);
            let last = pos + o + c;
            let off = |b: Ptr, per: usize| b + (o * per) as Ptr;
            let mut t = AttnA { q: off(sc.aq, 4096 * 4), iw: off(sc.aiw, 16), y: off(sc.o, 4096 * 2), pos: (pos + o) as i32, t: c as i32, ..base };
            if last > TOPN {
                s.launch(k.p_idx_score, (groups(last, 128), c as u32), 32, &AttnA { x: off(sc.iq, 1024), ..t });
                self.top(sc.score, sc.list, end, pos + o + 1, 1, c);
                t.list = sc.list;
            }
            let g = (groups(last.min(TOPN), 64), c as u32);
            s.launch(k.a_dot, g, 32, &t);
            s.launch(k.a_soft, (16, c as u32), 256, &t);
            s.launch(k.a_val, g, 32, &t);
            s.launch(k.p_attn_sum, (16, c as u32), 256, &t);
        }
        self.gemm(&a.out, sc.o, um, n, false);
    }

    /// Routed experts of one layer pass. Returns whether the CPU computed any.
    fn experts(&mut self, q: &Moe, t: usize, seq: u32) -> bool {
        let t0 = Instant::now();
        let fl = self.flag as usize;
        spin(|| unsafe { (*(fl as *const AtomicU32)).load(Acquire) } == seq);
        let t1 = Instant::now();
        let route = unsafe { std::slice::from_raw_parts(self.h_route, t * KX) };
        // bucket the (token, rank) pairs by expert
        let mut start = [0u32; EXPERTS + 1];
        for &e in route { start[e as usize + 1] += 1; }
        for e in 0..EXPERTS { start[e + 1] += start[e]; }
        let count = |e: usize| (start[e + 1] - start[e]) as usize;
        let mut fillp = start;
        let mut tasks = vec![0u32; t * KX];
        for (i, &e) in route.iter().enumerate() { tasks[fillp[e as usize] as usize] = i as u32; fillp[e as usize] += 1; }

        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let (c, st) = &mut *g;
        let lay = q.mi * EXPERTS;
        let keep = (1.0 - 1.0 / 160.0f32).powi(t as i32);
        for e in 0..EXPERTS { c.heat[lay + e] = c.heat[lay + e] * keep + (1.0 - keep) * count(e) as f32 / t as f32; }
        if self.last_chunk {
            // What comes next resembles the end of the prompt more than its average.
            let d = 1.0 - 1.0 / 300.0f32;
            let mut w = 0.5 * (1.0 - d);
            for e in 0..EXPERTS { c.heat[lay + e] *= 0.5; }
            for x in (t.saturating_sub(2000)..t).rev() { for &e in &route[x * KX..(x + 1) * KX] { c.heat[lay + e as usize] += w; } w *= d; }
        }
        let (mut hot, mut cold): (Vec<usize>, Vec<usize>) = (0..EXPERTS).filter(|&e| count(e) > 0).partition(|&e| c.table[lay + e] >= 0);
        // Missing experts: the CPU takes the least used ones, PCIe the rest, so that both finish together.
        cold.sort_by_key(|&e| count(e));
        let (pcie, read, per) = (self.pcie, 35.0, 1.6); // microseconds: one transfer; one expert from RAM; one token of one expert
        let mut n_cpu = 0;
        let (mut us, mut taken) = (0.0, 0);
        while n_cpu < cold.len() {
            let n = count(cold[n_cpu]);
            let next = us + f64::max(read, n as f64 * per);
            if next > (cold.len() - n_cpu) as f64 * pcie || taken + n > CPU_TASKS { break; }
            us = next;
            taken += n;
            n_cpu += 1;
        }
        let stream = cold.split_off(n_cpu);
        let on = unsafe { std::slice::from_raw_parts_mut(self.h_on, t * KX) };
        on.fill(1);

        // GPU work lists: resident experts first, then the streamed ones part by part.
        let ring = c.stage.len();
        hot.sort_by_key(|&e| c.table[lay + e]);
        let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, batches: vec![] };
        let of = |e: usize| &tasks[start[e] as usize..start[e + 1] as usize];
        for &e in &hot { w.add(of(e), self.slot(c.table[lay + e] as usize), None); }
        w.close(None);
        let parts: Vec<&[usize]> = stream.chunks(STAGE).collect();
        for (i, part) in parts.iter().enumerate() {
            for (j, &e) in part.iter().enumerate() { w.add(of(e), self.slot(c.stage[i % ring][j] as usize), Some(i)); }
            w.close(Some(i));
        }
        let (k, main, copy) = (self.k, self.main, self.copy);
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        main.launch(k.d_copy, (groups(w.ng * 16, 4096), 1), 256, &Cp { dst: self.sc.groups, src: p(self.h_groups) });
        main.launch(k.d_copy, (groups(w.nt * 4, 4096), 1), 256, &Cp { dst: self.sc.tasks, src: p(self.h_tasks) });
        let go = |b: &Batch| {
            let x = ExpertA { groups: self.sc.groups + (b.g0 * 16) as Ptr, tasks: self.sc.tasks + (b.t0 * 4) as Ptr, lat: self.sc.lat, inter: self.sc.inter, part: self.sc.part };
            main.launch(k.p_expert1, ((b.g1 - b.g0) as u32, 16), 128, &x);
            main.launch(k.p_expert2, ((b.g1 - b.g0) as u32, 3), 128, &x);
        };
        for b in w.batches.iter().filter(|b| b.part.is_none()) { go(b); }
        self.flush();
        for (i, part) in parts.iter().enumerate() {
            let h = i % ring;
            #[cfg(target_os = "linux")]
            self.part_done[h].wait();
            #[cfg(windows)]
            copy.wait_event(self.part_done[h]);
            for (j, &e) in part.iter().enumerate() { self.bring(lay + e, self.slot(c.stage[h][j] as usize)); c.staged[h][j] = (lay + e) as i32; }
            copy.record(self.part_ready[h]);
            main.wait_event(self.part_ready[h]);
            for b in w.batches.iter().filter(|b| b.part == Some(i)) { go(b); }
            main.record(self.part_done[h]);
        }
        let t2 = Instant::now();

        // The CPU's share, largest first
        if !cold.is_empty() {
            let mut at = vec![u32::MAX; t * KX]; // pair -> its output in cpu_part
            let mut n = 0u32;
            for &e in &cold { for &i in of(e) { at[i as usize] = n; on[i as usize] = 0; n += 1; } }
            let (hl, cl, cp, hc) = (self.h_lat as usize, self.cpu_lat.as_mut_ptr() as usize, self.cpu_part.as_mut_ptr() as usize, self.h_cpu as usize);
            let wts = self.h_wts as usize;
            let m = &self.m;
            self.pool.hot(true);
            self.pool.run(t.div_ceil(64), &|j| unsafe {
                let (a, b) = (j * 64, ((j + 1) * 64).min(t));
                cpu::half_to_f32((hl as *const u16).add(a * L), (cl as *mut f32).add(a * L), (b - a) * L);
            });
            self.pool.run(cold.len(), &|j| unsafe {
                thread_local! { static TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
                let e = cold[cold.len() - 1 - j];
                for part in of(e).chunks(32) {
                    let x: Vec<*const f32> = part.iter().map(|&i| (cl as *const f32).add(i as usize / KX * L)).collect();
                    let y: Vec<*mut f32> = part.iter().map(|&i| (cp as *mut f32).add(at[i as usize] as usize * L)).collect();
                    TMP.with(|tmp| cpu::expert(m.expert(lay + e), &x, &y, &mut tmp.borrow_mut()));
                }
            });
            self.pool.run(t.div_ceil(32), &|j| unsafe {
                let mut sum = [0f32; L];
                for x in j * 32..((j + 1) * 32).min(t) {
                    sum.fill(0.0);
                    for i in x * KX..(x + 1) * KX {
                        if at[i] != u32::MAX { cpu::axpy(*(wts as *const f32).add(i), (cp as *const f32).add(at[i] as usize * L), sum.as_mut_ptr(), L); }
                    }
                    std::ptr::copy_nonoverlapping(sum.as_ptr(), (hc as *mut f32).add(x * L), L);
                }
            });
            self.pool.hot(false);
        }

        // Streamed experts are in VRAM now. A busy one stays: it takes over its stage slot, and the slot of the idlest
        // resident expert becomes the new stage slot. Only the last round of the ring is still there.
        let mut idle: Vec<(f32, usize)> = c.resident().map(|(s, v)| (v, s)).collect();
        let n_last = parts.len().saturating_sub(ring);
        let cand: usize = parts[n_last..].iter().map(|x| x.len()).sum();
        if cand > 0 && idle.len() > cand {
            idle.select_nth_unstable_by(cand, |a, b| a.0.total_cmp(&b.0));
            idle.truncate(cand);
            idle.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut cs: Vec<(f32, usize, usize, usize)> = vec![];
            for (i, part) in parts.iter().enumerate().skip(n_last) { for (j, &e) in part.iter().enumerate() { cs.push((c.score(lay + e), lay + e, i % ring, j)); } }
            cs.sort_by(|a, b| b.0.total_cmp(&a.0));
            for ((score, e, h, j), (low, s)) in cs.into_iter().zip(idle) {
                if score < low * 1.1 + 0.002 { break; }
                if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
                let mine = c.stage[h][j] as usize;
                c.slots[mine] = e as i32;
                c.table[e] = mine as i32;
                c.slots[s] = -2;
                c.stage[h][j] = s as u32;
                c.staged[h][j] = -1;
                st.swaps += 1;
            }
        }
        let t3 = Instant::now();
        for (i, d) in [t1 - t0, t2 - t1, t3 - t2].iter().enumerate() { self.times[i] += d.as_secs_f64(); }
        !cold.is_empty()
    }
}

struct Batch { g0: usize, g1: usize, t0: usize, part: Option<usize> }
/// Work lists for p_expert1/2: groups of up to 64 tokens of one expert, in batches whose activations fit the scratch buffer.
struct Lists { hg: *mut Group, ht: *mut u32, ng: usize, nt: usize, g0: usize, t0: usize, cap: usize, batches: Vec<Batch> }
impl Lists {
    fn add(&mut self, mut tasks: &[u32], at: Ptr, part: Option<usize>) {
        while !tasks.is_empty() {
            let room = self.cap - (self.nt - self.t0);
            if room == 0 { self.close(part); continue; }
            let n = tasks.len().min(64).min(room);
            unsafe {
                *self.hg.add(self.ng) = Group { expert: at, off: (self.nt - self.t0) as u32, cnt: n as u32 };
                std::ptr::copy_nonoverlapping(tasks.as_ptr(), self.ht.add(self.nt), n);
            }
            self.ng += 1;
            self.nt += n;
            tasks = &tasks[n..];
        }
    }
    fn close(&mut self, part: Option<usize>) {
        if self.nt > self.t0 { self.batches.push(Batch { g0: self.g0, g1: self.ng, t0: self.t0, part }); }
        self.g0 = self.ng;
        self.t0 = self.nt;
    }
}
/// 1-based sequence number of one MoE layer of one decode step; never 0.
fn seq_of(step: u64, mi: usize) -> u32 { (step * MOE as u64 + mi as u64 + 1) as u32 }

fn read_profile(p: &std::path::Path) -> Option<Vec<f32>> {
    let b = std::fs::read(p).ok()?;
    if b.len() != 16 + MOE * EXPERTS * 8 || &b[..8] != b"NCEPROF1" { return None; }
    let v: Vec<f64> = b[16..].chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap()) as f64).collect();
    let mut out = vec![0f32; v.len()];
    for l in 0..MOE {
        let r = l * EXPERTS..(l + 1) * EXPERTS;
        let sum: f64 = v[r.clone()].iter().sum::<f64>().max(1.0);
        for i in r { out[i] = (v[i] / sum * KX as f64) as f32; }
    }
    Some(out)
}

/// Sampling on the CPU from full logits: for nuclei wider than 2048 tokens and for answers with rules.
fn pick(lg: &[f32], sp: &Sampling, u: f32) -> u32 {
    let m = lg.iter().copied().fold(f32::MIN, f32::max);
    if sp.temp <= 0.0 { return lg.iter().position(|&x| x == m).unwrap_or(0) as u32; }
    let mut v: Vec<(f32, u32)> = lg.iter().enumerate().filter(|x| *x.1 > f32::NEG_INFINITY).map(|(i, &x)| (((x - m) / sp.temp).exp(), i as u32)).collect();
    v.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let z: f64 = v.iter().map(|x| x.0 as f64).sum();
    let mut cum = 0f64;
    let mut n = 0;
    while n < v.len() && v[n].0 >= sp.min_p && !(sp.top_k > 0 && n >= sp.top_k as usize) { cum += v[n].0 as f64; n += 1; if cum >= sp.top_p as f64 * z { break; } }
    let mut r = u as f64 * cum;
    for x in &v[..n.max(1)] { r -= x.0 as f64; if r < 0.0 { return x.1; } }
    v[n.max(1) - 1].1
}

// ---------------------------------------------------------------- guesses from earlier text
/// Finds where the last few tokens occurred before and proposes what followed. Free to ask, often right in code, quotes,
/// edits and tables. Keeps track of how often guesses come true, by length of the match, and only proposes those that pay.
#[derive(Default)]
struct Lookup { hist: Vec<u32>, head: std::collections::HashMap<[u32; 3], u32>, prev: Vec<u32>, rate: [f32; 4], class: usize }
impl Lookup {
    fn start(&mut self, tokens: &[u32], next: u32) {
        let same = self.hist.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        if same < self.hist.len() { self.hist.clear(); self.prev.clear(); self.head.clear(); }
        if self.rate[3] == 0.0 { self.rate = [0.35, 0.5, 0.7, 0.85]; }
        for i in self.hist.len()..tokens.len() { self.push(tokens[i]); }
        self.push(next);
    }
    fn push(&mut self, t: u32) {
        self.hist.push(t);
        let n = self.hist.len();
        let link = if n >= 3 { self.head.insert([self.hist[n - 3], self.hist[n - 2], t], n as u32).unwrap_or(0) } else { 0 };
        self.prev.push(link); // end of the previous occurrence of the last three tokens
    }
    /// (end of the best earlier match, its length); the longest, then the latest.
    fn find(&self) -> Option<(usize, usize)> {
        let h = &self.hist;
        let n = h.len();
        let mut at = *self.prev.last()? as usize;
        let mut best = None;
        for _ in 0..24 {
            if at == 0 { break; }
            let len = (0..at.min(40)).take_while(|&i| h[at - 1 - i] == h[n - 1 - i]).count();
            if best.is_none_or(|b: (usize, usize)| len > b.1) { best = Some((at, len)); }
            at = self.prev[at - 1] as usize;
        }
        best
    }
    fn class_of(len: usize) -> usize { match len { 0..=4 => 0, 5..=8 => 1, 9..=20 => 2, _ => 3 } }
    fn promising(&self) -> bool { self.find().is_some_and(|(_, len)| self.rate[Self::class_of(len)] > 0.4) }
    /// Up to `most` tokens that followed the best earlier match. `class` says which rate applies.
    fn guess(&mut self, most: usize) -> Vec<u32> {
        let Some((at, len)) = self.find() else { return vec![] };
        self.class = Self::class_of(len);
        // each further token only as long as the chance that all before it are right pays for its work
        let (mut n, mut all) = (0, self.rate[self.class]);
        while n < most && (n < DRAFTS || all > 0.35) { n += 1; all *= self.rate[self.class]; }
        self.hist[at..(at + n).min(self.hist.len())].iter().copied().take_while(|&t| word(t) == t).collect()
    }
    /// `news`: the tokens that really came next.
    fn learn(&mut self, guess: &[u32], news: &[u32]) {
        let r = &mut self.rate[self.class];
        for (g, t) in guess.iter().zip(news) { *r += 0.06 * ((g == t) as u32 as f32 - *r); if g != t { break; } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lists(r: &Repeats) -> Vec<[u32; 2]> { let mut v = vec![[0; 2]; 100]; let n = r.list(&mut v); v.truncate(n); v.sort(); v }
    #[test] fn penalties_follow_the_text() {
        let p = Penalty { repeat: 1.2, window: 3, frequency: 0.5, presence: 0.25 };
        assert!(Repeats::new(Penalty::default(), 1000, vec![5000]).is_none());
        let mut r = Repeats::new(p, 1000, vec![5000, 5001, 5002, 4]).unwrap();
        let near = |t: u32| t | 1 << 31;
        assert_eq!(lists(&r), vec![[near(5001), 0], [near(5002), 0]]); // 4 is a control token, 5000 too long ago
        let start = lists(&r);
        for t in [6000, 6000, 5002] { r.push(t); }
        assert_eq!(lists(&r), vec![[near(5002), 0.75f32.to_bits()], [near(6000), 1.25f32.to_bits()]]);
        r.push(7000); r.push(7001);
        assert_eq!(lists(&r), vec![[6000, 1.25f32.to_bits()], [near(5002), 0.75f32.to_bits()], [near(7000), 0.75f32.to_bits()], [near(7001), 0.75f32.to_bits()]]);
        for _ in 0..5 { r.pop(); }
        assert_eq!(lists(&r), start);
    }
    #[test] fn forbidden_tokens_are_never_picked() {
        let mut l = vec![f32::NEG_INFINITY; 50];
        (l[7], l[9]) = (1.0, 0.5);
        for (temp, top_p) in [(0.0, 1.0), (1.0, 1.0), (0.7, 0.95)] {
            for u in [0.0, 0.3, 0.6, 0.999_999_9, 1.0] {
                let t = pick(&l, &Sampling { temp, top_p, min_p: 0.0, top_k: 0, seed: 0, penalty: Penalty::default() }, u);
                assert!(t == 7 || (t == 9 && temp > 0.0), "{t}");
            }
        }
    }
}
