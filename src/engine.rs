// The engine: one or more sequences, one GPU, all experts in RAM and the busiest ones also in VRAM.
//
// Decode: whole tokens are queued ahead of the GPU. The GPU picks its experts, finds them in its own residency table and
// mails the CPU only the ones that are not in VRAM; a service thread answers through page-locked memory.
// Prefill: up to `chunk` tokens per layer pass on the matrix units; missing experts are split between PCIe and the CPU.
//
// VRAM arena:  [expert slots ->            <- KV blocks of 4096 positions]
//
// This file is compiled once per model (see src/nemochonk/mod.rs, src/qwen4/mod.rs), each time together with that model's
// graph.rs, which brings the widths, the kernels and the order in which they run.
use super::maths;
use super::model::*;
use crate::cpu::{self, Pool};
use crate::grammar::Rules;
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Relay, Stream};
use super::eyes::Eyes;
use crate::picture::{Picture, Reader};
use crate::run::{Kv, Options, Penalty, Sampling, Stats};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const KV_POS: usize = 4096;
const ALL: usize = (MOE + 1) * EXPERTS; // the model's experts, then the draft head's
const DRAFT_WORTH: f32 = 0.5; // a draft expert in VRAM only makes a guess better, a main one saves the CPU its work
const PCIE: f64 = 128.0 / 3342336.0; // microseconds per byte
const AHEAD: u64 = 2;
const CONV_T: usize = 8; // tokens per group of p_conv
const SUB: usize = 2048; // prefill tokens per mixer pass
const TASKS: usize = 16384; // routed (token, expert) pairs per prefill batch
const STAGE: usize = 12; // experts per part of the PCIe staging area, which is a ring of parts
const PARTS: usize = 2; // parts while writing; a prompt borrows more, see `ring_of`
const FEWEST: usize = 64; // expert slots that always stay, the staging area included
const LOOSE: usize = 320; // the same besides those of `Cache::lone`, if there are any
/// With little RAM: contexts that should stay possible, each with the smallest chunks a prompt may be cut into for it.
const WISHES: [(usize, usize); 3] = [(65536, 2 * SUB), (32768, SUB), (8192, SUB)];
const SAVES: usize = 16; // experts per batch that are copied to RAM before they leave VRAM
const BELT: usize = 4; // batches of swaps on their way at once where many experts are missing
const REFILL: usize = 64; // experts per batch that go back to VRAM after a prompt
const CPU_TASKS: usize = 24576; // routed pairs the CPU may take per layer pass

// ---------------------------------------------------------------- kernel arguments (same layout as in kernels/)
#[repr(C)] #[derive(Clone, Copy)] struct Table { table: Ptr, n: u32, pad: u32, idx: [u32; 32], val: [i32; 32] }
#[repr(C)] #[derive(Clone, Copy)] struct Group { expert: Ptr, off: u32, cnt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SampleA { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: [f32; ROWS] }

#[repr(C)] #[derive(Clone, Copy)] struct Adjust { logits: Ptr, list: Ptr, n: [i32; ROWS], rep: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct TokenA { token: Ptr, v: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Guess { logits: Ptr, red: Ptr, token: Ptr, host: Ptr, n: i32 }

#[repr(C)] struct Mail { seq: AtomicU32, n_cold: u32, batch: u32, ids: [u32; KX], wts: [f32; KX], slots: [i32; KX], lat: [f32; XI] }
#[repr(C)] struct Out { seq: AtomicU32, token: u32, overflow: u32, max_logit: f32 }

macro_rules! kernels { ($($n:ident)*) => { #[derive(Clone, Copy)] struct Kernels { $($n: Kernel,)* } impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } } } }

macro_rules! batch_kernels { ($($n:ident)*) => { #[derive(Clone, Copy)] struct Batched { $($n: [Kernel; VT],)* } impl Batched { fn new(m: &Module) -> Batched { Batched { $($n: std::array::from_fn(|i| m.get(&format!("{}_t{}", stringify!($n), i + 1))),)* } } } } }


/// Which experts are in VRAM, and how busy every expert has been lately.
struct Cache {
    calibrating: Option<Vec<u64>>,
    table: Vec<i32>, // expert -> slot or -1 (what the GPU's table will say once the queue has run)
    slots: Vec<i32>, // slot -> expert, -1 empty, -2 staging
    heat: Vec<f32>,  // share of recent tokens that used the expert
    prior: Vec<f32>,
    prior_weight: f32,
    stage: Vec<Vec<u32>>,
    staged: Vec<Vec<i32>>, // the expert each of those slots holds, or -1
    ahead: Vec<u32>, // slots for experts of the next layer of a prompt, fetched before anyone asked for them
    /// Slots whose experts have no copy in RAM, if that is short (store.rs); otherwise empty. Always the same slots: who moves in gives
    /// up its copy, who moves out gets one first. Only `swap_in` does that; everything else leaves these slots alone.
    lone: std::ops::Range<usize>,
}
const PRIOR: f32 = 0.15;
impl Cache {
    fn score(&self, e: usize) -> f32 { self.heat[e] + self.prior_weight * self.prior[e] }
    fn coldest(&self, below: usize) -> Option<(usize, f32)> {
        let mut best: Option<(usize, f32)> = None;
        for (s, &e) in self.slots[..below].iter().enumerate() {
            if e == -2 || self.lone.contains(&s) { continue; }
            let v = if e < 0 { -1.0 } else { self.score(e as usize) };
            if best.is_none_or(|b| v < b.1) { best = Some((s, v)); }
        }
        best
    }
}

impl Cache {
    /// What may go while a prompt is read. Not the draft head's experts, which only look idle because nothing uses them then,
    /// unless they hold every slot that is left: a long context or short RAM can leave fewer slots than the draft head has experts.
    fn idlest(&self) -> Option<(usize, f32)> {
        self.resident().min_by(|a, b| a.1.total_cmp(&b.1)).or_else(|| self.coldest(self.slots.len()))
    }
    fn resident(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.slots.iter().enumerate().filter(|x| *x.1 != -2 && *x.1 < (MOE * EXPERTS) as i32 && !self.lone.contains(&x.0)).map(|(s, &e)| (s, if e < 0 { -1.0 } else { self.score(e as usize) }))
    }
}

/// Shared with the service thread that computes cold experts for decode.
pub struct Timeline { pub gap: [f64; MOE], pub reply: [f64; MOE], pub cold: [u32; MOE], pub helped: u64, pub n: u32, pub launch: f64, pub launches: u32, pub worst: Vec<(f64, u32, usize, f64)> }
/// How the GPU helps the CPU with experts that are not in VRAM (d_route_share): where it finds them in RAM, and what one costs, in us.
#[allow(dead_code)] #[derive(Clone, Copy, Default)] struct Share { ram: Ptr, cpu: f32, gpu: f32, begin: f32 }
const FROM_RAM: i32 = 1 << 30; // in an expert's slot number: the GPU reads it from RAM, at this place
struct Service { line: Mutex<Timeline>, target: AtomicU32, reset: Mutex<Option<u32>>, done: AtomicU32, memory: AtomicU32, on: AtomicBool, cache: Mutex<(Cache, Stats)> }

#[derive(Clone, Copy)]
enum Swap { Saving, Retired(u64), Copying }
/// Experts that change places together: (who moves in, the slot), and those of `lone` slots on their way to RAM: their places there,
/// and where their bytes wait if the GPU cannot write there. `ev`: what the copy queue is doing for them is done.
struct Moves { at: Swap, ev: Event, bounce: *mut u8, moving: Vec<(usize, usize)>, saving: Vec<(usize, u32, *mut u8)> }
include!("checkpoints.rs");
/// A conversation set aside in RAM: its context, its recurrent state and the newest checkpoints, bit for bit.
struct Parked {
    tokens: Vec<u32>, kv: Vec<Arc<Vec<u8>>>, state: Arc<Vec<u8>>,
    marks: Vec<(usize, bool, Arc<Vec<u8>>)>, used: u64,
}
impl Parked {
    /// A branch owns its token list but the immutable page images and
    /// checkpoint buffers need no copies, even for a very long prefix.
    fn branch(&self, keep: usize) -> Parked {
        let kv = self.kv[..keep.div_ceil(KV_POS)].to_vec();
        let marks: Vec<_> = self.marks.iter().filter(|m| m.0 <= keep).cloned().collect();
        Parked { tokens: self.tokens[..keep].to_vec(), kv, state: marks.last().unwrap().2.clone(), marks, used: 0 }
    }
    // A conservative charge keeps RAM bounded even when a sibling is evicted.
    fn bytes(&self) -> usize {
        self.kv.iter().map(|v| v.len()).sum::<usize>() + self.state.len() * (1 + self.marks.len())
    }
}

const ROWS: usize = 8; // most tokens drawn in one launch; VT or more
const PENALIZED: usize = 1 << 16; // most tokens the penalties can cover
/// What the penalties count. Control tokens are exempt: an answer must be able to end.
pub(crate) struct Repeats { p: Penalty, usual: std::ops::Range<u32>, text: Vec<u32>, near: HashMap<u32, u32>, said: HashMap<u32, u32> }
impl Repeats {
    pub(crate) fn new(p: Penalty, usual: std::ops::Range<u32>, text: Vec<u32>) -> Option<Repeats> {
        if p.repeat == 1.0 && p.frequency == 0.0 && p.presence == 0.0 { return None; }
        let mut r = Repeats { p, usual, near: HashMap::new(), said: HashMap::new(), text };
        for i in r.text.len().saturating_sub(p.window)..r.text.len() { *r.near.entry(r.text[i]).or_insert(0) += 1; }
        Some(r)
    }
    fn less(m: &mut HashMap<u32, u32>, t: u32) { if let Some(n) = m.get_mut(&t) { *n -= 1; if *n == 0 { m.remove(&t); } } }
    pub(crate) fn push(&mut self, t: u32) {
        self.text.push(t);
        *self.said.entry(t).or_insert(0) += 1;
        *self.near.entry(t).or_insert(0) += 1;
        if self.text.len() > self.p.window { Self::less(&mut self.near, self.text[self.text.len() - 1 - self.p.window]); }
    }
    pub(crate) fn pop(&mut self) {
        let t = self.text.pop().unwrap();
        Self::less(&mut self.said, t);
        Self::less(&mut self.near, t);
        if self.text.len() >= self.p.window { *self.near.entry(self.text[self.text.len() - self.p.window]).or_insert(0) += 1; }
    }
    /// Entries for the kernel s_adjust; every token at most once.
    pub(crate) fn list(&self, out: &mut [[u32; 2]]) -> usize {
        let usual = |t: u32| self.usual.contains(&t);
        let less = |n: u32| self.p.frequency * n as f32 + self.p.presence;
        let said = self.said.iter().filter(|x| usual(*x.0)).map(|(&t, &n)| [t | if self.p.repeat != 1.0 && self.near.contains_key(&t) { 1 << 31 } else { 0 }, less(n).to_bits()]);
        let near = self.near.keys().filter(|t| self.p.repeat != 1.0 && usual(**t) && !self.said.contains_key(t)).map(|&t| [t | 1 << 31, 0]);
        let mut n = 0;
        for (o, e) in out.iter_mut().zip(said.chain(near)) { *o = e; n += 1; }
        n
    }
}

include!("slots.rs");
include!("kv_pages.rs");

fn uniform(seed: u64, pos: usize) -> f32 {
    let mut x = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((pos as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((x ^ (x >> 31)) >> 40) as f32 + 0.5) / 16777216.0
}


pub struct Engine {
    peers: Vec<Option<Peer>>, // the selected slot is in the engine fields
    batching: bool,
    during_prompt: bool, // decode between layers must leave the prompt arena in place
    #[allow(dead_code)]
    prompt_state: Ptr, // private output while the decode ring is in use
    selected: usize,
    pages: Pages,
    suspended: Option<Suspended>,
    in_progress: Option<PartialRead>,
    prompt_spills: u64,
    packed: Vec<Span>, // consecutive spans of a joint prefill or target pass
    continuation: Option<Option<Repeats>>, // Some(None) resumes without penalties
    #[cfg(target_os = "linux")]
    hotspot: Option<crate::thermal::Pacer>,
    m: Arc<Model>,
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
    kvb: usize,          // bytes of one block of 4096 positions of context, which depends on how keys and values are kept (--kv)
    table: Ptr,
    n_slots: usize,
    state: [Ptr; RING],
    ring: usize, // the state after `tokens`
    tokens: Vec<u32>,
    marks: Vec<Checkpoint>,
    spare: Vec<*mut u8>,
    parked: Vec<Parked>,
    passing: usize,      // tokens at the end of the next prompt that the prompt after it will not have (0 or 2)
    lead: Option<u32>,   // the first of them, which `prepare` leaves for the first pass of `generate`
    splits: Vec<usize>,  // positions of the next prompt to keep a checkpoint at
    clock: u64,          // counts conversation switches, to find the oldest one
    cancel: Arc<AtomicBool>, // stops a long prompt between two chunks
    svc: Arc<Service>,
    pool: Pool,
    mails: *mut Mail,
    share: Option<Share>,
    replies: *mut f32,
    reply_flags: *mut AtomicU32,
    outs: *mut Out,
    step: u64, // decode steps ever launched
    ev: Vec<Event>,
    flush_next: std::cell::Cell<usize>,
    part_done: Vec<Relay>,
    belt: Vec<Moves>, // the oldest first
    lanes: Vec<(Event, *mut u8)>, // what the batches that may still start would use: at most `Options::belt` are on their way at once
    leaving: VecDeque<(u64, usize)>, // experts that moved into such slots; their copies go once this many passes are over
    refill: VecDeque<(Event, Vec<(usize, usize)>)>, // the same for batches on their way since the end of a prompt
    refill_ev: Vec<Event>,
    eager: bool, // the GPU has nothing to do: hand it the next pass in pieces
    part_ready: Vec<Relay>,
    coming: Vec<usize>,  // the experts that are in, or on their way to, the cache's `ahead` slots
    ahead_ready: Relay,
    ahead_done: Relay,
    // the inputs of a prompt's experts go to RAM (for the CPU's share) on a queue of their own: the main one goes on meanwhile
    back: Stream,
    lat_ready: Event,
    lat_copied: Event,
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
    usual: std::ops::Range<u32>, // ordinary tokens, not control tokens
    pictures: Vec<(usize, Arc<Picture>)>, // of the next prompt, with the positions they start at
    eyes: Option<Eyes>,
    /// Pictures move the positions after them: a table for the tokens of a prompt, up to where it holds, and what is taken off behind it.
    #[allow(dead_code)] placed: (Ptr, i32, i32),
    cpu_part: Vec<f32>,
    cpu_lat: Vec<f32>,
    opt: Options,
    pcie: f64, // microseconds to bring one expert into VRAM
    times: [f64; 6], // prefill: wait for routing, plan, launch, cpu, sync, total
    #[allow(dead_code)] near: Near, // only Qwen4 has something in it
}
unsafe impl Send for Engine {}

fn p<T>(x: *mut T) -> Ptr { x as Ptr }
fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
/// The token itself, or [IMG] for a stand-in that only marks a part of a picture.
fn word(t: u32) -> u32 { if (t as usize) < VOCAB { t } else { IMG } }
fn bin(p: f32) -> usize { ((p * 10.0) as usize).min(9) }
/// Spins until `f` turns true; gives the core away if it takes long.
fn spin(f: impl Fn() -> bool) {
    let mut n = 0u32;
    while !f() {
        n += 1;
        if n > 200_000 { std::thread::sleep(std::time::Duration::from_micros(200)); } else { std::hint::spin_loop(); }
    }
}

/// Measuring only: with PYROCLAST_STAMPS set, the GPU writes its clock after every step of a prompt chunk.
static STAMPS: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
static STAMPED: Mutex<Vec<&'static str>> = Mutex::new(vec![]);
fn stamps() -> Option<usize> { *STAMPS.get_or_init(|| std::env::var("PYROCLAST_STAMPS").ok().map(|_| hip::host_alloc(1 << 20, true) as usize)) }
impl Engine {
    /// `what`: the step that ends here.
    fn stamp(&self, what: &'static str) {
        let Some(h) = stamps() else { return };
        #[repr(C)] #[derive(Clone, Copy)] struct A { out: Ptr }
        let mut l = STAMPED.lock().unwrap();
        if l.len() >= 1 << 17 { return; }
        self.main.launch(self.k.d_stamp, (1, 1), 1, &A { out: p((h + l.len() * 8) as *mut u8) });
        l.push(what);
    }
    /// After a chunk, with the queue empty: how long the GPU spent in each kind of step.
    fn report_stamps(&self, t: usize, host: f64) {
        let Some(h) = stamps() else { return };
        let l = std::mem::take(&mut *STAMPED.lock().unwrap());
        let v = unsafe { std::slice::from_raw_parts(h as *const u64, l.len()) };
        let mut sum: Vec<(&str, f64)> = vec![];
        for i in 1..l.len() {
            let us = (v[i] as f64 - v[i - 1] as f64) / 100.0;
            match sum.iter_mut().find(|x| x.0 == l[i]) { Some(x) => x.1 += us, None => sum.push((l[i], us)) }
        }
        let all: f64 = sum.iter().map(|x| x.1).sum();
        println!("chunk of {t} tokens: GPU {:.1} ms from first to last stamp, host {:.1} ms", all / 1000.0, host * 1000.0);
        sum.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (n, us) in sum { println!("  {n:44} {:8.1} ms {:5.1} %", us / 1000.0, us / all * 100.0); }
    }
}
/// Bytes of RAM besides the model and parked chats, for chunks of `c` tokens and so many checkpoints.
pub fn besides(c: usize, marks: usize) -> usize { c * (KX * 17 + XI * 6 + XO * 4) + CPU_TASKS * XO * 4 + marks * STATE + (512 << 20) }

impl Engine {
    /// `load` loads the experts, see `Model::load_experts`.
    pub fn new(mut m: Model, mut opt: Options, load: &dyn Fn(&mut Model, usize, Vec<Ptr>) -> Result<(), String>) -> Result<Engine, String> {
        if hip::gpu().rdna4() || hip::gpu().rdna2() { crate::probe::matrix_units()?; } // rather no answer than a wrong one
        #[cfg(target_os = "linux")]
        let hotspot = crate::thermal::Pacer::from_env(&hip::gpu().pci)?;
        let module = Module::load(m.code())?;
        let (k, kt) = (Kernels::new(&module), Batched::new(&module));
        std::mem::forget(module);
        let (main, copy) = (Stream::new(), Stream::new());
        let mut v = Vram::new();
        let zero = Scratch::fixed(&mut v);
        let sc = zero.sized(&mut |n| v.get(n), VT, opt.ctx.min(m.ctx));
        main.zero(sc.hist, ABATCH * 2048 * 4);
        if VOCAB < LOGITS { // rows past the vocabulary stay impossible
            let none = vec![f32::NEG_INFINITY; LOGITS];
            for t in 0..VT { main.copy_h2d(sc.vocab + (t * LOGITS * 4) as Ptr, none.as_ptr() as _, LOGITS * 4); main.sync(); }
        }
        let state: [Ptr; RING] = std::array::from_fn(|_| v.get(STATE));
        for s in state { main.zero(s, STATE); }
        let page_stride = opt.ctx.min(m.ctx).div_ceil(KV_POS).max(1);
        let tables = if opt.parallel > 1 { v.get(opt.parallel * page_stride * 8) } else { 0 };
        let pages = Pages::new(tables, page_stride);
        let prompt_state = if opt.parallel > 1 { v.get(STATE) } else { 0 };
        let peers = (0..opt.parallel).map(|i| (i != 0).then(|| Peer::new(&mut v, main))).collect();
        let table = v.get(ALL * 4);
        main.sync();

        // Everything that is left, minus the reserve for Windows and other programs, is the arena.
        let total = hip::mem_info().1.min(opt.card);
        let reserve = (opt.reserve * (1u64 << 30) as f64) as usize;
        let room = total.saturating_sub(reserve + m.vram + v.total);
        let arena_len = room & !((2 << 20) - 1);
        let kvb = kv_block(opt.kv)?;
        // Big chunks read fastest, but their buffers push experts out of VRAM while a prompt is read: small cards take small ones.
        while opt.chunk > 256 && sc.size(opt.chunk) > arena_len / 3 { opt.chunk = (opt.chunk / 2).next_multiple_of(128); }
        // Experts take most of the RAM. If it is short, some live in VRAM alone; the smaller the buffers of a prompt, the more can.
        let g = (1u64 << 30) as f64;
        let size = m.slot();
        let mut alone = 0;
        if let Some(ram) = opt.ram {
            let rest = |c: usize, marks: usize, park: usize| besides(c, marks) + park;
            if ram < rest(opt.chunk, opt.checkpoints, 0) + m.all() * size {
                (opt.checkpoints, opt.park) = (opt.checkpoints.min(8), opt.park.min(1 << 30));
                let slots = |c: usize, ctx: usize| (arena_len.saturating_sub(sc.size(c) + ctx.min(opt.ctx).div_ceil(KV_POS) * kvb * opt.parallel) / size).saturating_sub(LOOSE).min(MOE * EXPERTS);
                let alone_at = |c: usize| crate::store::alone(m.all(), size, ram.saturating_sub(rest(c, opt.checkpoints, opt.park)));
                let sizes = |least: usize| std::iter::successors(Some(opt.chunk), |c| Some(c / 2)).take_while(move |&c| c >= least);
                let Some(c) = WISHES.iter().find_map(|&(ctx, least)| sizes(least).find(|&c| alone_at(c) <= slots(c, ctx))) else {
                    let more = alone_at(SUB).saturating_sub(slots(SUB, 8192)) * size;
                    return Err(format!("not enough RAM: {:.1} GiB is free, and with the VRAM this graphics card has left {:.1} more is needed.\nClose other programs, or use a smaller model file.", ram as f64 / g, more as f64 / g + 0.1));
                };
                (opt.chunk, alone) = (c, alone_at(c));
            } else { opt.park = opt.park.min(ram - rest(opt.chunk, opt.checkpoints, 0) - m.all() * size); } // chats set aside take only what is left
        }
        let c = opt.chunk;
        let (least, g) = (sc.size(c) + (if alone == 0 { FEWEST } else { alone + LOOSE }) * m.slot() + opt.parallel.max(2) * kvb, g);
        if arena_len < least {
            return Err(format!("{:.2} GiB of VRAM is left for experts and context, at least {:.2} is needed: the card has {:.1}, the model's other weights take {:.2}, working memory {:.2}, and {:.2} stay free for Windows and other programs.\nClose programs that use the graphics card, or lower --reserve at your own risk.",
                room as f64 / g, least as f64 / g, total as f64 / g, m.vram as f64 / g, v.total as f64 / g, opt.reserve));
        }
        let own = m.vram + v.total + arena_len;
        let arena = hip::try_malloc(arena_len).map_err(|e| format!("{e}: expert arena of {:.1} GiB", arena_len as f64 / (1u64 << 30) as f64))?;

        let co = |n: usize| hip::host_alloc(n, true);
        let mut prior = opt.profile.as_deref().and_then(read_profile).unwrap_or(vec![0.0; MOE * EXPERTS]);
        prior.resize(ALL, if m.draft.is_some() { 0.1 } else { -1.0 });
        let n_slots = (arena_len - kvb) / m.slot();
        // the busiest live in VRAM alone, in the order `fill` has
        let lone = PARTS * STAGE..PARTS * STAGE + alone;
        let mut direct = vec![0 as Ptr; m.all()];
        let mut best: Vec<usize> = (0..MOE * EXPERTS).collect();
        best.sort_by(|&a, &b| prior[b].total_cmp(&prior[a]).then((a % EXPERTS).cmp(&(b % EXPERTS))));
        best.truncate(alone);
        for (&e, s) in best.iter().zip(lone.clone()) { direct[e] = arena + (s * size) as Ptr; }
        let places = if alone == 0 { m.all() } else { m.all() - alone + crate::store::SPARE };
        load(&mut m, places, direct)?;
        if alone > 0 { eprintln!("  RAM is short: {alone} experts stay in VRAM only, the other {} take {:.1} GiB of RAM", m.all() - alone, (places * size) as f64 / g); }
        let mut cache = Cache { prior_weight: if opt.parallel > 1 { 0.04 } else { PRIOR }, calibrating: None, table: vec![-1; ALL], slots: vec![-1; n_slots], heat: vec![0.0; ALL], prior, stage: vec![vec![]; PARTS], staged: vec![vec![-1; STAGE]; PARTS], ahead: vec![], lone: lone.clone() };
        for (&e, s) in best.iter().zip(lone.clone()) { cache.slots[s] = e as i32; cache.table[e] = s as i32; }
        for i in 0..PARTS * STAGE { cache.slots[i] = -2; cache.stage[i / STAGE].push(i as u32); }
        let svc = Arc::new(Service {
            line: Mutex::new(Timeline { gap: [0.0; MOE], reply: [0.0; MOE], cold: [0; MOE], helped: 0, n: 0, launch: 0.0, launches: 0, worst: vec![] }),
            target: AtomicU32::new(0), reset: Mutex::new(None), done: AtomicU32::new(0), memory: AtomicU32::new(opt.memory.to_bits()), on: AtomicBool::new(false),
            cache: Mutex::new((cache, Stats::default())),
        });
        if opt.prefill_stage_parts == 0 { opt.prefill_stage_parts = MAX_PARTS; }
        let mut e = Engine {
            #[cfg(target_os = "linux")]
            hotspot,
            suspended: None, in_progress: None, prompt_spills: 0, peers, batching: false, during_prompt: false, prompt_state, selected: 0, pages, packed: Vec::with_capacity(MAX_SLOTS), continuation: None,
            own, k, kt, small: sc, look: Lookup::default(), pace: [(1.0, 8.5), (1.6, 10.5)], rest: 0, trust: std::array::from_fn(|_| std::array::from_fn(|b| 0.1 + 0.08 * b as f32)), last_h: 0, last_n: 0, last_chunk: false, pairs: 0, main, copy, ferry: Ferry::new(), sc, arena, arena_len, kv_end: arena + arena_len as Ptr, kvb, table, n_slots, state, ring: 0, tokens: vec![], marks: vec![], spare: vec![], parked: vec![], passing: 0, lead: None, splits: vec![], clock: 0, cancel: Arc::new(AtomicBool::new(false)),
            svc, pool: Pool::new(opt.threads), mails: co((MOE + 1) * VT * MAIL) as _, share: None, replies: co(MOE * VT * XO * 4) as _, reply_flags: co(MOE * 64) as _, outs: co(8192) as _,
            step: 0, ev: (0..8 + opt.prefill_flush_events).map(|_| Event::new()).collect(), flush_next: std::cell::Cell::new(0), part_done: (0..opt.prefill_stage_parts).map(|_| Relay::new()).collect(), belt: vec![], lanes: vec![], leaving: VecDeque::new(), refill: VecDeque::new(), refill_ev: vec![], eager: false, part_ready: (0..opt.prefill_stage_parts).map(|_| Relay::new()).collect(), coming: vec![], ahead_ready: Relay::new(), ahead_done: Relay::new(), back: Stream::new(), lat_ready: Event::new(), lat_copied: Event::new(),
            h_ids: co(c.max(64) * 4) as _, h_route: co(c * KX * 4) as _, h_wts: co(c * KX * 4) as _, h_lat: co(c * XI * 2) as _, h_on: co(c * KX) as _, h_cpu: co(c * XO * 4) as _,
            h_groups: co(1 << 20) as _, h_tasks: co(c * KX * 4 + 4096) as _, h_table: co(ALL * 4) as _, flag: co(4096) as _, flag_seq: 0,
            h_adjust: std::ptr::null_mut(), adjust: [0; VT], usual: 0..VOCAB as u32, pictures: vec![], eyes: None, placed: (0, 0, 0),
            cpu_part: vec![0.0; CPU_TASKS * XO], cpu_lat: vec![0.0; c * XI], opt, pcie: 0.0, times: [0.0; 6], near: Near::new(&m, c), m: Arc::new(m),
        };
        e.fill();
        // measured: with 46% of the experts in VRAM and all of them in RAM (8-bit, 24 GB, 16 cores) it gains nothing, with 56% and short RAM a little
        let crowded = |e: &Engine| { let part = e.vram_experts() as f64 / (MOE * EXPERTS) as f64; SHARES && (part < 0.45 || alone > 0 && part < 0.67) };
        let bounce = e.m.store.places > e.m.store.locked && alone > 0;
        e.opt.belt = e.opt.belt.or_else(|| Some(if crowded(&e) { BELT } else { 1 }));
        e.lanes = (0..e.opt.belt.unwrap().max(1)).map(|_| (Event::new(), if bounce { hip::host_alloc(SAVES * size, false) } else { std::ptr::null_mut() })).collect();
        // only ever copied: ordinary RAM will do if Windows allows no more page-locked RAM
        e.spare = (0..e.opt.checkpoints).map(|_| hip::try_host_alloc(STATE, false).unwrap_or_else(|_| Box::leak(vec![0u8; STATE].into_boxed_slice()).as_mut_ptr())).collect();
        e.main.sync();
        e.pcie = e.time_pcie();
        if e.opt.cpu_pace.is_none() { e.opt.cpu_pace = Some(e.time_cpu()); }
        e.share = if e.opt.belt != Some(1) { e.sharing() } else { None };
        if e.share.is_some() { let svc = e.svc.clone(); let g = svc.cache.lock().unwrap(); e.push_table(&g.0); }
        e.start_service();
        Ok(e)
    }

    fn sharing(&self) -> Option<Share> {
        if !SHARES { return None; }
        // PYROCLAST_SHARE: 0 = off, or the three times to use
        let want: Option<Vec<f32>> = std::env::var("PYROCLAST_SHARE").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect());
        if want.as_ref().is_some_and(|w| w.len() < 3) { return None; }
        let (one, pace) = (self.m.timed()?.0, self.opt.cpu_pace.unwrap_or((1.0, 1.0)).0);
        let t = want.unwrap_or_else(|| vec![(one * pace) as f32, self.pcie as f32 * 0.87, 12.0]);
        Some(Share { ram: self.m.store.for_gpu()?, cpu: t[0], gpu: t[1], begin: t[2] })
    }
    /// What the GPU's table has for an expert that is not in VRAM: -1, or where in RAM the GPU can read it.
    fn outside(&self, e: usize) -> i32 { if self.share.is_none() { -1 } else { self.m.store.locked_place(e).map_or(-1, |p| -2 - p as i32) } }
    /// Cards with fewer or faster PCIe lanes than the usual x16 of generation 4 get their own measured time.
    fn time_pcie(&self) -> f64 {
        let any: Vec<usize> = (0..MOE * EXPERTS).filter(|&e| self.m.store.has(e)).take(PARTS * STAGE).collect();
        let run = || { let t = Instant::now(); for (i, &e) in any.iter().enumerate() { self.bring(e, self.slot(i)); } self.copy.sync(); t.elapsed().as_secs_f64() * 1e6 / any.len() as f64 };
        let us = (0..4).map(|_| run()).fold(f64::MAX, f64::min); // the staging slots: nothing is kept there
        let usual = PCIE * self.m.slot() as f64;
        if (usual * 0.7..usual * 1.4).contains(&us) { usual } else { us * 1.1 }
    }
    /// The same for the processor: how much longer than on the PC where `COST` was found it takes to read an expert from RAM (one token
    /// is little to calculate), and to calculate with it (32 tokens). Compared are times of this very function, because made-up inputs
    /// leave more to calculate than real ones.
    fn time_cpu(&self) -> (f64, f64) {
        const N: usize = 96; // experts per run
        let any: Vec<usize> = (0..MOE * EXPERTS).filter(|&e| self.m.store.has(e)).collect();
        let Some(usual) = self.m.timed().filter(|_| any.len() >= N) else { return (1.0, 1.0) };
        let x: Vec<Vec<f32>> = (0..32).map(|t| (0..XI).map(|i| ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
        let (m, mut next) = (&self.m, 0);
        self.pool.hot(true);
        let mut run = |tokens: usize| {
            let first = next;
            next += N;
            let t = Instant::now();
            self.pool.run(N, &|j| unsafe {
                thread_local! { static TMP: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((vec![], vec![])) }; }
                TMP.with(|v| {
                    let (tmp, out) = &mut *v.borrow_mut();
                    out.resize(32 * XO, 0.0);
                    let (from, to): (Vec<_>, Vec<_>) = (0..tokens).map(|t| (x[t].as_ptr(), out.as_mut_ptr().add(t * XO))).unzip();
                    // far apart, so that no cache has them yet
                    maths::expert(m.weights(any[(first + j) * 97 % any.len()]), &from, &to, tmp);
                });
            });
            t.elapsed().as_secs_f64() * 1e6 / N as f64
        };
        let mut best = |tokens: usize| (0..8).map(|_| run(tokens)).fold(f64::MAX, f64::min);
        let (one, many) = (best(1), best(32));
        self.pool.hot(false);
        if std::env::var_os("PYROCLAST_PACE").is_some() { eprintln!("  timed: {one:.2} us per expert with 1 token, {many:.2} with 32"); }
        let pace = |us: f64, usual: f64| if (usual * 0.7..usual * 1.4).contains(&us) { 1.0 } else { us / usual };
        (pace(one, usual.0), pace(many, usual.1))
    }
    /// Tokens over which expert use is averaged.
    pub fn set_memory(&mut self, tokens: f32) { self.opt.memory = tokens; self.svc.memory.store(tokens.to_bits(), Relaxed); }
    pub fn trust(&self) -> String { self.trust.iter().map(|r| r.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(" ")).collect::<Vec<_>>().join(" | ") }
    /// Of the model's own experts: the draft head's are not counted, as they are not in `all_experts` either.
    pub fn vram_experts(&self) -> usize { self.svc.cache.lock().unwrap().0.table[..MOE * EXPERTS].iter().filter(|&&s| s >= 0).count() }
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
    /// Brings up to `n` of the busiest missing experts in, for the least busy ones. That takes about 0.12 ms each, but nobody waits
    /// for it: they come in batches, the busiest first, and `refilled` tells the GPU about those that have arrived.
    fn rebalance(&mut self, n: usize) {
        self.finish_swap();
        self.main.sync();
        let mut all = vec![];
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let (c, st) = &mut *g;
        let mut want: Vec<(f32, usize)> = (0..ALL).filter(|&e| c.table[e] == -1 && c.prior[e] >= 0.0).map(|e| (c.score(e), e)).collect();
        let mut have: Vec<(f32, usize)> = c.slots.iter().enumerate().filter(|x| *x.1 > -2 && !c.lone.contains(&x.0)).map(|(s, &e)| (if e < 0 { -1.0 } else { c.score(e as usize) }, s)).collect();
        want.sort_by(|a, b| b.0.total_cmp(&a.0));
        have.sort_by(|a, b| a.0.total_cmp(&b.0));
        for ((hot, e), (low, s)) in want.into_iter().zip(have).take(n) {
            if hot < low * 1.1 + 0.002 { break; }
            if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
            c.slots[s] = -3;
            c.table[e] = -2;
            all.push((e, s));
            st.swaps += 1;
        }
        self.push_table(c); // from here on the GPU leaves those slots alone
        for b in all.chunks(REFILL) {
            for &(e, s) in b { self.bring(e, self.slot(s)); }
            let ev = self.refill_ev.pop().unwrap_or_else(Event::new);
            self.copy.record(ev);
            self.refill.push_back((ev, b.to_vec()));
        }
    }
    /// Publishes the batches of `rebalance` that have arrived.
    fn refilled(&mut self) {
        while self.refill.front().is_some_and(|b| b.0.done()) {
            let (ev, b) = self.refill.pop_front().unwrap();
            self.refill_ev.push(ev);
            self.publish(&b);
        }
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
        for (i, &s) in c.table.iter().enumerate() { unsafe { *self.h_table.add(i) = if s >= 0 { s } else { self.outside(i) } }; } // the GPU knows a slot or none
        self.main.copy_h2d(self.table, self.h_table as *const u8, c.table.len() * 4);
        self.main.sync();
    }
    fn slot(&self, s: usize) -> Ptr { self.arena + (s * self.m.slot()) as Ptr }
    /// Queues the copy of an expert from RAM into VRAM.
    fn bring(&self, e: usize, to: Ptr) {
        if self.m.store.is_locked(e) { self.copy.copy_h2d(to, self.m.expert(e), self.m.size(e)); } else { self.ferry.copy_h2d(&self.copy, to, self.m.expert(e), self.m.size(e)); }
    }

    /// Makes room for KV up to `pos` positions (experts at that end of the arena give way), or hands it back.
    fn fit_kv(&mut self, pos: usize) {
        if self.during_prompt {
            assert!(pos <= self.pages.map[self.selected].len() * KV_POS);
        } else { self.room(pos, 0); }
    }
    /// The same with `extra` bytes between the experts and the KV for the buffers of a prompt.
    fn room(&mut self, pos: usize, extra: usize) {
        let blocks = pos.div_ceil(KV_POS).max(1);
        self.reserve_blocks(blocks, extra);
    }
    // Called before any other scratch, picture or KV allocation can
    // overwrite a paused prompt. Its RAM fallback is already budgeted.
    fn protect_prompt(&mut self, bytes: usize) -> usize {
        let free = self.arena_len.checked_sub(bytes).expect("arena too small");
        let n = free / self.m.slot();
        if let Some(p) = self.in_progress.as_mut() {
            if let PromptImage::Device { start, bytes, slots } = p.image {
                if start + bytes as Ptr <= self.arena + free as Ptr {
                    // Avoid refilling slots the resumed prompt would evict.
                    return n.min(slots);
                }
                let mut image = vec![0u8; bytes];
                self.main.copy_d2h(image.as_mut_ptr(), start, bytes);
                self.main.sync();
                p.image = PromptImage::Host(image);
                self.prompt_spills += 1;
            }
        }
        n
    }
    fn resize_cache(&mut self, bytes: usize) {
        let n = self.protect_prompt(bytes);
        self.resize_slots(n);
    }
    fn resize_slots(&mut self, n: usize) {
        if n == self.n_slots { return; }
        self.n_slots = n;
        self.finish_swap();
        // All streams run dry first, and only then is the cache locked: passes still queued may need the service thread, which
        // takes the lock at the end of every pass. The other way round, both waited for ever (issue 3).
        self.main.sync();
        self.copy.sync();
        self.back.sync();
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
                        for (x, e) in c.stage.iter_mut().flatten().zip(c.staged.iter_mut().flatten()) { if *x == s as u32 { (*x, *e) = (to as u32, -1); } }
                        for x in &mut c.ahead { if *x == s as u32 { *x = to as u32; } }
                    }
                    e => c.table[e as usize] = -1,
                }
            }
        }
        c.slots.resize(n, -1);
        self.push_table(c);
    }
    /// Slots that a context or a picture must leave.
    fn fewest(&self) -> usize { let n = self.svc.cache.lock().unwrap().0.lone.len(); if n == 0 { FEWEST } else { n + LOOSE } }
    /// Slots whose experts may give way while a prompt is read.
    fn loose(&self) -> usize { self.n_slots - self.svc.cache.lock().unwrap().0.lone.len() }
    /// Room for experts if the context grew to `pos`; used to refuse contexts that cannot fit.
    fn page_budget(&self) -> usize {
        (self.arena_len - self.fewest() * self.m.slot() - self.small.size(self.opt.chunk)) / self.kvb
    }
    pub fn max_ctx(&self) -> usize { (self.page_budget() * KV_POS).min(self.opt.ctx).min(self.m.ctx) }

    /// Between two tokens: keep the busiest experts in VRAM without ever stalling the GPU. A batch of swaps takes three steps:
    /// 1. the victims leave the GPU's table, in stream order; 2. once every token that could still use them has finished
    /// (`seen` results have arrived), the copy queue overwrites their slots; 3. once the data is there, the table gets the new ones.
    /// Victims that have no copy in RAM get one before all that: the CPU may need them as soon as they have left the table.
    /// Several such batches may be on their way, one step apart. `start`: another one may begin.
    fn swap_in(&mut self, launched: u64, seen: u64, start: bool) {
        // The prefill stream has already reserved experts for the
        // next layer. Let it own all placement until the chunk ends.
        // A decode transfer here could publish the same expert twice.
        if self.during_prompt {
            debug_assert!(self.belt.is_empty() && self.refill.is_empty());
            return;
        }
        self.left(seen);
        if !self.refill.is_empty() { return self.refilled(); }
        for mut b in std::mem::take(&mut self.belt) {
            match b.at {
                Swap::Saving if b.ev.done() => self.retire(&mut b, launched),
                Swap::Retired(at) if seen >= at => {
                    for &(e, s) in &b.moving { self.bring(e, self.slot(s)); }
                    self.copy.record(b.ev);
                    b.at = Swap::Copying;
                }
                Swap::Copying if b.ev.done() => { self.arrived(b, launched); continue; }
                _ => {}
            }
            self.belt.push(b);
        }
        if !start || self.opt.swaps == 0 { return; }
        let Some((ev, bounce)) = self.lanes.pop() else { return };
        let mut b = Moves { at: Swap::Saving, ev, bounce, moving: vec![], saving: vec![] };
        {
            let svc = self.svc.clone();
            let g = svc.cache.lock().unwrap();
            let c = &g.0;
            let n = if c.slots.contains(&-1) && self.opt.swaps > 0 { 32 } else { self.opt.swaps.min(32) }; // empty slots first
            // the hottest missing experts against the coldest resident ones, without those an earlier batch is about to move
            // the draft head leaves out what is missing, and guesses worse: its experts stay when many are on the move
            let keep = self.opt.belt != Some(1);
            // Retired and copying batches have already marked their experts
            // and slots -2 and -3. Only a batch still saving to RAM needs an
            // explicit exclusion. Typically both lists are empty.
            let (coming, going): (Vec<usize>, Vec<usize>) = self.belt.iter()
                .filter(|b| matches!(b.at, Swap::Saving)).flat_map(|b| b.moving.iter().copied()).unzip();
            let mut want: Vec<(f32, usize)> = (0..c.table.len()).filter(|&e| c.table[e] == -1).map(|e| (c.score(e), e)).filter(|x| x.0 > 0.02 && !coming.contains(&x.1)).collect();
            let mut have: Vec<(f32, usize)> = c.slots.iter().enumerate().filter(|x| *x.1 > -2 && !going.contains(&x.0) && !(keep && *x.1 >= (MOE * EXPERTS) as i32)).map(|(s, &e)| (if e < 0 { -1.0 } else { c.score(e as usize) }, s)).collect();
            if want.len() > n { want.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0)); want.truncate(n); }
            if have.len() > n { have.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0)); have.truncate(n); }
            want.sort_by(|a, b| b.0.total_cmp(&a.0));
            have.sort_by(|a, b| a.0.total_cmp(&b.0));
            for ((hot, e), (cold, s)) in want.into_iter().zip(have) {
                if hot < cold * 1.25 + 0.008 { break; }
                if c.lone.contains(&s) {
                    let old = c.slots[s] as usize;
                    if self.m.store.has(old) { self.leaving.retain(|x| x.1 != old); } // it came in just now: its copy is still there
                    else {
                        if b.saving.len() == SAVES { break; }
                        let Some((place, to, direct)) = self.m.store.take() else { break };
                        let to = if direct { to } else { unsafe { b.bounce.add(b.saving.len() * self.m.slot()) } };
                        self.copy.copy_d2h(to, self.slot(s), self.m.slot());
                        b.saving.push((old, place, to));
                    }
                }
                b.moving.push((e, s));
            }
        }
        if b.moving.is_empty() { self.lanes.push((b.ev, b.bounce)); return; }
        if b.saving.is_empty() { self.retire(&mut b, launched); } else { self.copy.record(b.ev); }
        self.belt.push(b);
    }
    /// The victims of a batch leave the GPU's table; each has its copy in RAM by now.
    fn retire(&mut self, b: &mut Moves, launched: u64) {
        for (old, place, at) in b.saving.drain(..) {
            self.m.store.put(old, place);
            let to = self.m.store.at(old) as *mut u8;
            if to != at { unsafe { std::ptr::copy_nonoverlapping(at, to, self.m.slot()) }; }
        }
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let (c, st) = &mut *g;
        let mut t = Table { table: self.table, n: 0, pad: 0, idx: [0; 32], val: [-1; 32] };
        for &(e, s) in &b.moving {
            if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; t.idx[t.n as usize] = old as u32; t.val[t.n as usize] = self.outside(old); t.n += 1; }
            c.slots[s] = -3;
            c.table[e] = -2;
        }
        st.swaps += b.moving.len() as u64;
        if t.n > 0 { self.main.launch(self.k.d_table, (1, 1), 32, &t); }
        b.at = Swap::Retired(launched);
    }
    /// Copies in RAM that nobody can ask for any more, now that `seen` passes are over, make room for others.
    fn left(&mut self, seen: u64) {
        while self.leaving.front().is_some_and(|x| x.0 <= seen) { let (_, e) = self.leaving.pop_front().unwrap(); self.m.store.release(e); }
    }
    /// These experts are in their slots now: from the next pass on the GPU uses them.
    fn publish(&self, new: &[(usize, usize)]) {
        let mut g = self.svc.cache.lock().unwrap();
        for part in new.chunks(32) {
            let mut t = Table { table: self.table, n: part.len() as u32, pad: 0, idx: [0; 32], val: [0; 32] };
            for (i, &(e, s)) in part.iter().enumerate() {
                g.0.slots[s] = e as i32;
                g.0.table[e] = s as i32;
                (t.idx[i], t.val[i]) = (e as u32, s as i32);
            }
            self.main.launch(self.k.d_table, (1, 1), 32, &t);
        }
    }
    /// `launched` passes may still take the ones that are in now for missing and ask the CPU.
    fn arrived(&mut self, b: Moves, launched: u64) {
        self.publish(&b.moving);
        let g = self.svc.cache.lock().unwrap();
        for (e, s) in b.moving { if g.0.lone.contains(&s) { self.leaving.push_back((launched, e)); } }
        self.lanes.push((b.ev, b.bounce));
    }
    /// Completes a batch that is under way. Call before anything else touches the slots.
    fn finish_swap(&mut self) {
        if !self.refill.is_empty() { self.copy.sync(); self.refilled(); }
        if self.belt.is_empty() && self.leaving.is_empty() { return; }
        self.main.sync(); // every pass is over, and with it the CPU's part of it
        self.copy.sync();
        for mut b in std::mem::take(&mut self.belt) {
            if let Swap::Saving = b.at { self.retire(&mut b, 0); }
            if let Swap::Retired(_) = b.at { for &(e, s) in &b.moving { self.bring(e, self.slot(s)); } }
            self.copy.sync();
            self.arrived(b, 0);
        }
        self.left(u64::MAX);
    }

    /// With PYROCLAST_SUMS set: whether every expert, in VRAM, in RAM or in both, still has the bytes of the file.
    pub fn verify_experts(&mut self) -> Result<String, String> {
        self.finish_swap();
        self.copy.sync();
        let m = self.m.clone();
        if !m.store.summed() { return Ok("set PYROCLAST_SUMS to check the experts".into()); }
        let (n, bin) = (m.slot(), hip::host_alloc(m.slot(), false));
        let (mut vram, mut ram, mut both) = (0, 0, 0);
        let g = self.svc.cache.lock().unwrap();
        for e in 0..m.all() {
            let (s, has) = (g.0.table[e], m.store.has(e));
            if s >= 0 {
                if g.0.slots[s as usize] != e as i32 { return Err(format!("expert {e} and slot {s} disagree")); }
                self.copy.copy_d2h(bin, self.slot(s as usize), n);
                self.copy.sync();
                if !m.store.right(e, unsafe { std::slice::from_raw_parts(bin, m.size(e)) }) { return Err(format!("expert {e} has other bytes in VRAM slot {s}")); }
                vram += 1;
            }
            if has {
                if !m.store.right(e, unsafe { std::slice::from_raw_parts(m.expert(e), m.size(e)) }) { return Err(format!("expert {e} has other bytes in RAM")); }
                ram += 1;
            }
            if s < 0 && !has { return Err(format!("expert {e} is nowhere")); }
            if s >= 0 && !has != g.0.lone.contains(&(s as usize)) { return Err(format!("expert {e} in slot {s}: a copy in RAM is {has}")); }
            both += (s >= 0 && has) as usize;
        }
        hip::host_free(bin);
        Ok(format!("all {} experts have the bytes of the file: {vram} in VRAM, {ram} in RAM, {both} of them in both; {} of {} of the draft head in VRAM", m.all(), g.0.table[MOE * EXPERTS..].iter().filter(|&&s| s >= 0).count(), g.0.table.len() - MOE * EXPERTS))
    }

    // ------------------------------------------------------------ draft head
    /// Lists the pairs of the last pass for the draft head: each processed token's hidden state and the token after it.
    fn new_pairs(&self, input: u32) -> usize {
        let c = self.last_n;
        unsafe {
            for i in 1..c { *self.h_ids.add(i - 1) = word(self.tokens[self.tokens.len() - c + i]); }
            *self.h_ids.add(c - 1) = input;
        }
        c
    }
    fn draft_limit(&self) -> usize {
        self.opt.guess.min(if self.opt.dflash { VT - 1 } else { DRAFTS })
    }
    fn guess_at(&self, i: usize) -> *mut u32 { unsafe { (self.outs as *mut u32).add(1024 + i * 16) } }
    // ------------------------------------------------------------ decode
    /// Queues one pass over `n` consecutive tokens (1 to VT), whose ids are at `ids` (GPU or page-locked memory), from
    /// position `pos` on. The weights are read once for all of them. With `sample`, draws the successor of every token.
    fn pass(&mut self, ids: Ptr, pos: usize, n: usize, sample: Option<(&Sampling, &[f32])>, want_logits: bool) {
        let (m, s, sc, step) = (self.m.clone(), self.main, &self.sc, self.step);
        self.svc.target.store(seq_of(self.step + 1, 0), Release); // the GPU may start before all is queued, and then needs answers
        self.graph(ids, pos, n);
        let lg = if self.packed.is_empty() { self.logits_at(step, n, 0) } else { sc.vocab };
        if want_logits || sample.is_some() { self.gemv(&m.head, sc.xa, lg, n); }
        if let Some((sp, us)) = sample { self.draw(lg, step, n, sp, us); }
        self.ring = (self.ring + n) % RING;
        (self.last_h, self.last_n) = (self.for_draft(), n);
        self.step += 1;
        s.record(self.ev[(step % 8) as usize]); // hands the pass to the GPU
        self.near_over();
    }
    /// Queues the draw of a token from each of the `n` rows of logits at `lg`, one after another in memory.
    fn draw(&self, lg: Ptr, step: u64, n: usize, sp: &Sampling, us: &[f32]) {
        self.draw_at(lg, step, 0, n, sp, us);
    }
    fn draw_at(&self, lg: Ptr, step: u64, offset: usize, n: usize, sp: &Sampling, us: &[f32]) {
        let (k, s, sc, tn) = (self.k, self.main, &self.sc, n as u32);
        let mode = if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 { 2 } else { 0 };
        let a = SampleA {
            logits: lg, red: sc.red, list: sc.list, token: sc.token, out: p(self.out_at(step, offset) as *mut Out), seq: step as u32 + 1, mode,
            top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p, u: std::array::from_fn(|t| us.get(t).copied().unwrap_or(0.0)),
        };
        let most = self.adjust[offset..offset+n].iter().copied().max().unwrap_or(0);
        if most > 0 { s.launch(k.s_adjust, (groups(most, 64), tn), 64, &Adjust { logits: lg, list: p(self.h_adjust) + (offset * PENALIZED * 8) as Ptr, n: std::array::from_fn(|t| self.adjust.get(offset + t).map_or(0, |&x| x as i32)), rep: sp.penalty.repeat }); }
        s.launch(k.s_max, (64, tn), 256, &a);
        match mode {
            0 => { s.launch(k.s_sum, (64, tn), 256, &a); self.top(lg, sc.list, LOGITS, LOGITS, 0, n); }
            2 => s.launch(k.s_gum, (64, tn), 256, &a),
            _ => {}
        }
        s.launch(k.s_pick, (1, tn), 256, &a);
    }
    /// For checks: the tokens drawn for 8 rows at once and one row at a time, from random logits, and how long both take.
    pub fn verify_sampler(&mut self) -> Result<String, String> {
        let (mut x, lg) = (1u64, self.sc.vocab);
        let mut rnd = || { x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (x >> 40) as f32 / 16777216.0 };
        let rows: Vec<f32> = (0..VT * LOGITS).map(|i| if i % LOGITS < VOCAB { let r = rnd(); 24.0 * r * r * r * r * r * r * r * r - 8.0 * rnd() } else { f32::NEG_INFINITY }).collect();
        self.main.copy_h2d(lg, rows.as_ptr() as _, rows.len() * 4);
        self.main.sync();
        self.adjust = [0; VT];
        let mut told = vec![];
        for (name, temp, top_p, top_k) in [("nucleus", 0.7, 0.95, 0), ("top 40", 1.0, 0.9, 40), ("greedy", 0.0, 1.0, 0), ("all", 1.0, 1.0, 0)] {
            let sp = Sampling { temp, top_p, min_p: 0.005, top_k, seed: 1, penalty: Default::default() };
            let mut all = [vec![], vec![]];
            for _ in 0..25 {
                let us: Vec<f32> = (0..VT).map(|_| rnd()).collect();
                let read = |e: &Engine, t: usize| { let o = unsafe { &*e.out_at(0, t) }; (o.token, o.overflow, o.max_logit.to_bits()) };
                self.draw(lg, 0, VT, &sp, &us);
                self.main.sync();
                for t in 0..VT { all[0].push(read(self, t)); }
                for t in 0..VT { self.draw(lg + (t * LOGITS * 4) as Ptr, 0, 1, &sp, &us[t..t + 1]); self.main.sync(); all[1].push(read(self, 0)); }
            }
            if all[0] != all[1] { return Err(format!("{name}: a row alone draws another token")); }
            let kinds: std::collections::HashSet<u32> = all[0].iter().map(|x| x.0).collect();
            let us = [0.5; VT];
            let time = |n: usize, times: usize| { let t = Instant::now(); for _ in 0..200 { for i in 0..times { self.draw(lg + (i * LOGITS * 4) as Ptr, 0, n, &sp, &us[..n]); } } self.main.sync(); t.elapsed().as_secs_f64() * 5e3 };
            time(1, 1);
            told.push(format!("{name}: same ({} different tokens), 3 tokens {:.0} us instead of {:.0}", kinds.len(), time(3, 1), time(1, 3)));
        }
        Ok(told.join("; "))
    }
    /// Where the logits of token `t` of a pass go. Single tokens are run ahead, so they take turns.
    fn logits_at(&self, step: u64, n: usize, t: usize) -> Ptr { self.sc.vocab + ((if n == 1 { step as usize % VT } else { t }) * LOGITS * 4) as Ptr }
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
    pub fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        self.generate_until(first, max, sp, rules, f, None);
    }
    fn generate_until(&mut self, first: u32, max: usize, sp: &Sampling, mut rules: Option<&mut Rules>,
                      f: &mut dyn FnMut(u32) -> bool, active: Option<&std::sync::atomic::AtomicUsize>) -> bool {
        // one random number per position, so the text does not depend on how it was cut into passes
        let (again, uniform) = (|pos: usize| uniform(sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C, pos), |pos: usize| uniform(sp.seed, pos));
        let max = max.min(self.max_ctx().saturating_sub(self.tokens.len() + VT));
        if max == 0 { return false; }
        let lead = self.lead.take();
        self.adjust = [0; VT];
        let resume = self.continuation.take();
        let fresh = resume.is_none();
        let mut repeats = resume.unwrap_or_else(|| self.new_repeats(sp, lead, first));
        if repeats.is_some() && self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(VT * PENALIZED * 8, true) as _; }
        let most = if self.opt.guess == 0 { 0 } else { self.opt.copy.clamp(self.draft_limit(), VT - 1) };
        if fresh && most > 0 { self.look.start(&self.tokens, lead.unwrap_or(first)); if lead.is_some() { self.look.push(first); } }
        self.service(true);
        let m_draft = (self.m.draft.is_some() || self.opt.dflash) && most > 0;
        let mut input = first;
        let mut on_gpu = false;  // the GPU's own copy of `input` is current
        let mut ahead = 0usize;  // single-token passes queued and not yet received
        let mut got = 0usize;    // tokens received
        let (mut sent, mut seen) = (0u64, 0u64); // passes
        let mut last = Instant::now();
        let mut hold = false;    // a guess is waiting for the queue to run dry
        let mut over = false;
        if let Some(lead) = lead {
            // `prepare` left a token out behind its checkpoint: it goes through together with `first`, like a guess known to be right
            unsafe { *self.h_ids.add(8) = lead; *self.h_ids.add(9) = first; }
            if m_draft { self.draft_catch_up(lead); }
            let (pos, step) = (self.tokens.len(), self.step);
            self.fit_kv(pos + 2);
            let us = [uniform(pos), uniform(pos + 1)];
            if let Some(r) = &mut repeats { self.adjust[1] = r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add(PENALIZED), PENALIZED) }); }
            self.now(&[lead, first]);
            self.eager = true;
            self.pass(p(self.h_ids) + 32, pos, 2, Some((sp, &us)), false);
            self.eager = false;
            sent += 1;
            self.swap_in(sent, seen, true);
            self.drawn(step, 0);
            let drawn = self.drawn(step, 1);
            input = match drawn { Some(x) if rules.as_mut().is_none_or(|r| r.allows(x)) => x, _ => self.redraw(self.logits_at(step, 2, 1), sp, rules.as_deref_mut(), if drawn.is_some() { again(pos + 1) } else { us[1] }) };
            if let Some(r) = &mut rules { r.take(input); }
            if let Some(r) = &mut repeats { r.push(input); }
            self.tokens.extend([lead, first]);
            (got, seen, self.last_n) = (1, sent, 2);
            if most > 0 { self.look.push(input); }
            self.svc.cache.lock().unwrap().1.passes += 1;
            over = !f(input) || got >= max;
            if over { self.main.sync(); }
            last = Instant::now();
        }
        let mut yielded = false;
        while !over {
            // An eager stop would keep a verified token that the next
            // slice expects as input. Finish the current pass and drain
            // previously submitted singles before returning to admission.
            if got > 0 && active.is_some_and(|a| a.load(Relaxed) > 1) {
                if ahead == 0 {
                    self.main.sync();
                    yielded = true;
                    break;
                }
                hold = true;
            }
            #[cfg(target_os = "linux")]
            if let Some(pacer) = &mut self.hotspot { pacer.tick(self.main); }
            if ahead == 0 && most > 0 {
                let room = most.min(max - got - 1);
                let t0 = Instant::now();
                let text = self.look.guess(room); // also judged when not used
                let at = self.tokens.len() + 1;
                // A long match in the text beats the draft head; otherwise the draft head guesses, unless it did not pay lately.
                let copy = !text.is_empty() && room > 0 && self.look.rate[self.look.class] > if m_draft { 0.8 } else { 0.4 };
                if copy || (m_draft && self.last_n > 0 && room > 0 && self.rest == 0) {
                    self.soon(&[input]);
                    let (ids, guess, sure) = if copy {
                        unsafe { *self.h_ids.add(8) = input; std::ptr::copy_nonoverlapping(text.as_ptr(), self.h_ids.add(9), text.len()); }
                        if m_draft { self.draft_catch_up(input); }
                        (p(self.h_ids) + 32, text.clone(), vec![])
                    } else {
                        let (ids, g) = self.draft(input, room.min(self.draft_limit()));
                        (ids, g.iter().map(|x| x.0).collect(), g.iter().map(|x| x.1).collect::<Vec<f32>>())
                    };
                    let drafted = if self.opt.dflash { 0 } else { sure.len() };
                    let (n, pos, step) = (1 + guess.len(), self.tokens.len(), self.step);
                    self.fit_kv(pos + n);
                    let us: Vec<f32> = (0..n).map(|t| uniform(pos + t)).collect();
                    if let Some(r) = &mut repeats { self.penalize(r, &guess); }
                    if self.step_by_step() { let all = [&[input], &guess[..]].concat(); self.now(&all); }
                    self.eager = true;
                    self.pass(ids, pos, n, Some((sp, &us)), false);
                    self.eager = false;
                    sent += 1;
                    self.swap_in(sent, seen, true); // the GPU is busy now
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
                    if self.opt.belt != Some(1) { self.swap_in(sent, seen, false); }
                    for i in 0..sure.len().min(used) { let r = &mut self.trust[i][bin(sure[i])]; *r += 0.03 * ((i + 1 < used) as u32 as f32 - *r); }
                    let news: Vec<u32> = self.tokens[at.min(self.tokens.len())..].iter().copied().chain(std::iter::once(input)).collect();
                    self.look.learn(&text, &news);
                    let ms = (t0.elapsed().as_secs_f32() * 1000.0).min(40.0);
                    self.pace[1].0 += 0.03 * (used as f32 - self.pace[1].0);
                    self.pace[1].1 += 0.03 * (ms - self.pace[1].1);
                    if self.pace[1].1 / self.pace[1].0 > self.pace[0].1 * 1.02 { self.rest = 60; self.pace[1] = (1.6, 10.5); } // slower than without
                    self.last_n = used;
                    { let mut g = self.svc.cache.lock().unwrap(); g.1.passes += 1; g.1.guesses += guess.len() as u64; g.1.right += used as u64 - 1;
                        for i in 0..drafted { let ids = unsafe { std::ptr::read_volatile(&(*(self.mails as *const u8).add((MOE * VT + i) * MAIL).cast::<Mail>()).ids) }; for e in ids { g.0.heat[MOE * EXPERTS + e as usize % EXPERTS] += DRAFT_WORTH / self.opt.memory; } } }
                    self.ring = (self.ring + RING - (n - used)) % RING;
                    on_gpu = false;
                    hold = false;
                    if stop { self.main.sync(); break; }
                    continue;
                }
                hold = false;
            }
            if !on_gpu { self.set_token(input); on_gpu = true; }
            if self.step_by_step() { last = Instant::now(); }
            while ahead < 1 + if repeats.is_some() || self.step_by_step() { 0 } else { AHEAD as usize } && got + ahead < max && !(hold && ahead > 0) {
                let pos = self.tokens.len() + ahead;
                self.fit_kv(pos + 1);
                self.swap_in(sent, seen, true);
                let u = uniform(pos);
                if let Some(r) = &mut repeats { self.penalize(r, &[]); }
                let t = Instant::now();
                self.now(&[input]);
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
                if ahead > 0 || self.step_by_step() { self.pace[0].1 += 0.03 * (now.min(40.0) - self.pace[0].1); }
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
        // At the requested limit no run-ahead or speculative input is outstanding.
        // The last emitted token is the input of the next slice.
        if self.opt.parallel > 1 { self.continuation = Some(repeats); }
        yielded
    }
    /// Writes the penalty lists of the next pass: for each position as if the guesses before it were right. If one is not,
    /// nothing drawn after it counts anyway.
    fn penalize(&mut self, r: &mut Repeats, guess: &[u32]) {
        self.adjust = [0; VT];
        self.penalize_at(r, guess, 0);
    }
    fn penalize_at(&mut self, r: &mut Repeats, guess: &[u32], offset: usize) {
        for t in 0..=guess.len() {
            if t > 0 { r.push(guess[t - 1]); }
            self.adjust[offset + t] = r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add((offset + t) * PENALIZED), PENALIZED) });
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
        self.finish_swap();
        self.service(true);
        for c in ids.chunks(16 * n) {
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), self.h_ids, c.len()) };
            for (i, g) in c.chunks(n).enumerate() {
                self.fit_kv(self.tokens.len() + g.len());
                let step = self.step;
                self.now(g);
                self.pass(p(self.h_ids) + (i * n * 4) as Ptr, self.tokens.len(), g.len(), None, logits.is_some());
                self.tokens.extend_from_slice(g);
                if let Some(f) = &mut logits { for t in 0..g.len() { let l = self.read_logits(self.logits_at(step, g.len(), t)); f(&l); } }
            }
            self.main.sync();
        }
        self.wait_service();
        self.service(false);
    }

    /// Speed of whole tokens if every expert were in VRAM: the GPU's table points all experts at resident slots for the test.
    /// The text is nonsense, the work and memory traffic are real.
    pub fn all_hot(&mut self) {
        self.reset();
        let ids: Vec<u32> = (0..65).map(|i| 2000 + i * 7).collect();
        self.prepare(&ids);
        self.finish_swap();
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

    pub fn timeline(&self) {
        let l = self.svc.line.lock().unwrap();
        let moe = self.m.moe_blocks();
        let n = l.n.max(1) as f64;
        println!("launching a token takes the CPU {:.0} us; time from the previous MoE layer's mail to this one's (us), CPU answer time, cold experts:", l.launch * 1e6 / l.launches.max(1) as f64);
        for i in 0..MOE { println!("  block {:2} {:6.0} {:6.0} {:5.2}", moe[i], l.gap[i] * 1e6 / n, l.reply[i] * 1e6 / n, l.cold[i] as f64 / n); }
        println!("  slow moments (token, layer, reply ms, gap ms): {:?}", l.worst.iter().take(40).map(|w| (w.1, w.2, (w.0 * 1e3) as i32, (w.3 * 1e3) as i32)).collect::<Vec<_>>());
        println!("  the GPU read {:.2} experts per layer from RAM, the CPU {:.2}", l.helped as f64 / n / MOE as f64, l.cold.iter().map(|&c| c as f64).sum::<f64>() / n / MOE as f64);
        println!("  total {:.0} us", l.gap.iter().sum::<f64>() * 1e6 / n);
    }

    fn start_service(&self) {
        let (svc, pool, m) = (self.svc.clone(), self.pool.clone(), self.m.clone());
        let (mails, replies, flags) = (self.mails as usize, self.replies as usize, self.reply_flags as usize);
        std::thread::Builder::new().name("cold experts".into()).spawn(move || {
            cpu::pin(0);
            let mut step = 0u64; // layers answered, as a sequence counter
            let mut inter = vec![0f32; VT * KX * XM];
            let mut part = vec![0f32; VT * KX * XO];
            let mut lat = vec![[0f32; XI]; VT];

            let mut used: Vec<u32> = Vec::with_capacity(MOE * KX);
            let mut st = Stats::default();
            let mut last = Instant::now();
            let mut all_helped = 0u64;
            let (mut gap, mut reply, mut colds) = ([0f64; MOE], [0f64; MOE], [0u32; MOE]);
            loop {
                if !svc.on.load(Acquire) { std::thread::sleep(std::time::Duration::from_micros(200)); continue; }
                if let Some(s) = svc.reset.lock().unwrap().take() { step = s as u64 - 1; svc.done.store(s, Release); }
                let want = step as u32 + 1;
                if want == svc.target.load(Acquire) { std::hint::spin_loop(); continue; }
                let mi = (want as usize - 1) % MOE;
                let mail = |t: usize| unsafe { &*((mails + (mi * VT + t) * MAIL) as *const Mail) };
                let wait = |t: usize| { let mut n = 0u32; while (mail(t).seq.load(Acquire).wrapping_sub(want) as i32) < 0 { n += 1; if n > 4_000_000 { std::thread::yield_now(); } else { std::hint::spin_loop(); } } };
                wait(0);
                let now = Instant::now();
                gap[mi] = (now - last).as_secs_f64();
                last = now;
                let batch = unsafe { std::ptr::read_volatile(&mail(0).batch) } as usize;
                let mut cold: [(usize, f32, usize); VT * KX] = [(0, 0.0, 0); VT * KX]; // expert, weight, token
                let (mut nc, mut helped) = (0, 0u64);
                for t in 0..batch {
                    wait(t);
                    let r = unsafe { std::ptr::read_volatile(&(mail(t).ids, mail(t).wts, mail(t).slots)) };
                    let before = nc;
                    for j in 0..KX {
                        used.push((mi * EXPERTS) as u32 + r.0[j]);
                        if r.2[j] < 0 { cold[nc] = (mi * EXPERTS + r.0[j] as usize, r.1[j], t); nc += 1; }
                        else if r.2[j] >= FROM_RAM { helped += 1; }
                    }
                    if nc > before { lat[t] = mail(t).lat; } // out of uncached-for-the-GPU memory into L1
                }
                if nc > 0 {
                    let t0 = Instant::now();
                    let (ip, pp) = (inter.as_mut_ptr() as usize, part.as_mut_ptr() as usize);
                    let (per, pieces) = (16, maths::PIECES);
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
                        let (w, lo, hi) = (m.weights(o.0), q * XM / per, (q + 1) * XM / per);
                        if o.2 == 1 {
                            let e = o.1[0];
                            maths::layer1(w, lat[cold[e].2].as_ptr(), lo, hi, (ip as *mut f32).add(e * XM));
                        } else {
                            let mut x = [std::ptr::null(); VT];
                            let mut y = [std::ptr::null_mut(); VT];
                            for (i, &e) in o.1[..o.2].iter().enumerate() {
                                x[i] = lat[cold[e].2].as_ptr();
                                y[i] = (ip as *mut f32).add(e * XM);
                            }
                            maths::layer1_batch(w, &x[..o.2], lo, hi, &y[..o.2]);
                        }
                    });
                    pool.run(nu * pieces, &|j| unsafe {
                        let (o, q) = (&of[j / pieces], j % pieces);
                        for &e in &o.1[..o.2] { maths::layer2(m.weights(o.0), (ip as *const f32).add(e * XM), q, (pp as *mut f32).add(e * XO)); }
                    });
                    for t in 0..batch {
                        let mut sum = [0f32; XO];
                        for e in 0..nc { if cold[e].2 == t { unsafe { cpu::axpy(cold[e].1, part.as_ptr().add(e * XO), sum.as_mut_ptr(), XO) }; } }
                        unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr(), (replies + (mi * VT + t) * XO * 4) as *mut f32, XO); }
                    }
                    unsafe { (*((flags + mi * 64) as *const AtomicU32)).store(want, Release); }
                    st.cpu_us += t0.elapsed().as_micros() as u64;
                }
                reply[mi] = now.elapsed().as_secs_f64();
                colds[mi] = nc as u32;
                st.lookups += (KX * batch) as u64;
                st.cold += nc as u64 + helped;
                all_helped += helped;
                step += 1;
                if mi == MOE - 1 {
                    let mut g = svc.cache.lock().unwrap();
                    let (c, s) = &mut *g;
                    let decay = 1.0 - 1.0 / f32::from_bits(svc.memory.load(Relaxed));
                    let d = decay.powi(batch as i32);
                    for h in &mut c.heat { *h *= d; }
                    for &e in &used { c.heat[e as usize] += 1.0 - decay; }
                    if let Some(hist) = &mut c.calibrating {
                        for &e in &used { hist[e as usize] += 1; }
                    }
                    s.lookups += st.lookups; s.cold += st.cold; s.reads += st.reads; s.cpu_us += st.cpu_us;
                    st = Stats::default();
                    used.clear();
                    let mut l = svc.line.lock().unwrap();
                    for i in 0..MOE { l.gap[i] += gap[i]; l.reply[i] += reply[i]; l.cold[i] += colds[i]; }
                    l.n += 1;
                    l.helped += std::mem::take(&mut all_helped);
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
        let plan = self.begin_prompt(ids);
        let stays = &ids[plan.cached..plan.end];
        if stays.len() <= 4 && stays.iter().all(|&t| word(t) == t) { self.fit_kv(ids.len()); if !stays.is_empty() { self.feed(stays, 1, None); } } else { self.prefill_from(stays, None, plan.same); }
        self.splits.clear();
        self.mark(false);
        (plan.cached, ids.len() - 1 - plan.cached)
    }
    fn begin_prompt(&mut self, ids: &[u32]) -> crate::run::Reading {
        self.continuation = None;
        let want = ids.len() - 1;
        let same = self.tokens.iter().zip(ids).take_while(|(a, b)| a == b).count().min(want);
        if self.tokens.len() > same {
            // back to the newest checkpoint on the shared part
            self.trim_marks(same);
            let pos = self.marks.last().map_or(0, |m| m.pos);
            self.main.sync();
            match self.marks.last() {
                Some(m) => self.main.copy_h2d(self.state[self.ring], m.buf(), STATE),
                None => self.main.zero(self.state[self.ring], STATE),
            }
            self.main.sync();
            self.pairs = self.pairs.saturating_sub(self.tokens.len() - pos);
            self.last_n = 0;
            self.tokens.truncate(pos);
        }
        self.turned();
        let reused = self.tokens.len();
        let rest = &ids[reused..want];
        for (at, p) in self.pictures.clone() { if at < want && at + p.tokens() > reused && p.seen().is_none() && !self.cancel.load(Relaxed) { self.read_picture(&p); } }
        // what will be missing in the next prompt is read after the checkpoint, together with the last token, when the answer begins
        let (stays, passes) = rest.split_at((ids.len() - std::mem::take(&mut self.passing).min(ids.len())).clamp(reused, want) - reused);
        debug_assert!(passes.len() < 2);
        self.lead = passes.first().copied();
        crate::run::Reading { pos: reused, cached: reused, same, end: reused + stays.len(), held: None }
    }
    /// Loads the picture reader into RAM if it is not there yet. Needed before a prompt with these pictures (and their places).
    pub fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        for (at, p) in pictures {
            if Eyes::room(p) + (at.div_ceil(KV_POS).max(1) + self.pages.map.iter().enumerate().filter(|(s,_)| *s != self.selected).map(|(_,m)| m.len()).sum::<usize>()) * self.kvb + self.fewest() * self.m.slot() > self.arena_len { return Err("this picture needs more VRAM than this graphics card can spare: send a smaller one".into()); }
        }
        if self.eyes.is_none() { self.eyes = Some(Eyes::load(file.ok_or("there is no picture reader")?)?); }
        Ok(())
    }
    /// Some experts give way while the picture is read; reading the prompt right after brings them back.
    fn read_picture(&mut self, p: &Picture) {
        let (pos, size) = (self.tokens.len(), Eyes::room(p));
        self.main.sync();
        self.room(pos, size);
        self.eyes.as_ref().expect("open_eyes comes first").read(p, self.scratch_end() - size as Ptr, self.main, self.copy, &self.ferry);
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
        let mut next = back.map(|(keep, i)| {
            let n = self.parked[i].tokens.len();
            // The reservation covers this request, not the longer suffix
            // of a previous conversation. Restore only its matching branch.
            if keep > n / 4 * 3 && (self.opt.parallel == 1 || n < ids.len()) {
                self.parked.remove(i)
            } else {
                self.clock += 1;
                self.parked[i].used = self.clock;
                self.parked[i].branch(keep)
            }
        });
        if self.tokens.len() >= 2048 && self.tokens.len() - here > self.tokens.len() / 4 { self.set_aside(); }
        if let Some(p) = next.take() { self.bring_back(p); return true; }
        false
    }
    fn set_aside(&mut self) {
        self.main.sync();
        let n = self.tokens.len().div_ceil(KV_POS) * self.kvb;
        let newest = self.marks.len().saturating_sub(3);
        let keep: Vec<&Checkpoint> = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= newest).map(|x| x.1).collect();
        let need = n + (1 + keep.len()) * STATE;
        let budget = self.parking_left();
        if need > budget { return; }
        // an earlier copy of the same conversation is of no more use
        let tokens = &self.tokens;
        self.parked.retain(|p| !tokens.starts_with(&p.tokens));
        let marks = keep.iter().map(|m| (m.pos, m.base, m.parked())).collect();
        self.trim_parked(budget - need);
        self.clock += 1;
        let kv = self.save_pages();
        self.parked.push(Parked { tokens: self.tokens.clone(), kv, state: self.save_state(), marks, used: self.clock });
    }
    fn save_state(&self) -> Arc<Vec<u8>> {
        let mut state = vec![0; STATE];
        self.main.copy_d2h(state.as_mut_ptr(), self.state[self.ring], STATE);
        self.main.sync();
        Arc::new(state)
    }

    fn trim_parked(&mut self, budget: usize) {
        if self.parked.iter().map(Parked::bytes).sum::<usize>() <= budget { return; }
        // Charge immutable pages and recurrent checkpoints once, even
        // when several parked conversations branched from the same state.
        self.parked.sort_by_key(|p| std::cmp::Reverse(p.used));
        let mut charged = std::collections::HashSet::new();
        let mut bytes = 0;
        for (i,p) in self.parked.iter().enumerate() {
            let images = p.kv.iter().chain(std::iter::once(&p.state)).chain(p.marks.iter().map(|m| &m.2));
            for v in images {
                if charged.insert(Arc::as_ptr(v)) { bytes += v.len(); }
            }
            if bytes > budget { self.parked.truncate(i); break; }
        }
    }

    fn bring_back(&mut self, p: Parked) {
        self.main.sync();
        self.trim_marks(0);
        self.load_pages(&p.kv, p.tokens.len());
        self.main.copy_h2d(self.state[self.ring], p.state.as_ptr(), STATE);
        self.main.sync();
        for (pos, base, v) in &p.marks {
            let Some(buf) = self.spare.pop() else { break };
            unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), buf, STATE) };
            let mark = Checkpoint::new(*pos, *base, buf);
            *mark.image.parked.lock().unwrap() = Arc::downgrade(v);
            self.marks.push(mark);
        }
        self.tokens = p.tokens;
        self.restored();
        (self.pairs, self.last_n) = (0, 0); // the draft head starts afresh: that costs a few guesses, no correctness
    }
    pub fn reset(&mut self) {
        self.main.sync();
        self.main.zero(self.state[self.ring], STATE);
        self.main.sync();
        self.tokens.clear();
        self.turned();
        (self.pairs, self.last_n) = (0, 0);
        self.trim_marks(0);
    }
    /// Saves the recurrent state so that a later prompt can branch off here.
    fn mark(&mut self, base: bool) {
        self.mark_at(self.tokens.len(), self.ring, base);
    }
    fn mark_at(&mut self, pos: usize, ring: usize, base: bool) {
        if pos == 0 { return; }
        if let Some(m) = self.marks.last_mut().filter(|m| m.pos >= pos) {
            if m.pos == pos { m.base |= base; }
            return;
        }
        if self.spare.is_empty() && self.opt.parallel > 1 {
            self.evict_mark();
            if self.spare.is_empty() { return; }
        } else if self.spare.is_empty() {
            if self.marks.len() < 2 { return; }
            // drop the one whose loss leaves the smallest gap
            let bases = self.marks.iter().filter(|m| m.base).count();
            if bases > 4 { self.marks.iter_mut().find(|m| m.base).unwrap().base = false; }
            let i = (0..self.marks.len() - 1).filter(|&i| !self.marks[i].base).min_by_key(|&i| self.marks[i + 1].pos - if i == 0 { 0 } else { self.marks[i - 1].pos }).unwrap_or(0);
            let m = self.marks.remove(i);
            m.release(&mut self.spare);
        }
        let buf = self.spare.pop().unwrap();
        self.main.copy_d2h(buf, self.state[ring], STATE);
        self.main.sync();
        self.marks.push(Checkpoint::new(pos, base, buf));
    }

    // ------------------------------------------------------------ prefill
    fn signal(&mut self) -> u32 {
        self.flag_seq = self.flag_seq.wrapping_add(1);
        #[repr(C)] #[derive(Clone, Copy)] struct A { flag: Ptr, v: u32 }
        self.main.launch(self.k.d_flag, (1, 1), 1, &A { flag: p(self.flag), v: self.flag_seq });
        self.flag_seq
    }
    fn flush(&self) {
        if self.opt.prefill_flush_events == 0 { self.main.hand_over(self.ev[7]); return; }
        // Submission markers have no consumers. Rotate distinct events so recording
        // a marker does not wait for the preceding marker to finish.
        let i = self.flush_next.get();
        self.main.record(self.ev[8 + i]);
        self.flush_next.set((i + 1) % self.opt.prefill_flush_events);
    }
    /// Before block `b` of a pass. Queued work reaches the GPU only when it is handed over: if the GPU has nothing else to do, it
    /// gets the first blocks at once instead of waiting until the last one is queued.
    fn hand_over(&self, b: usize) { if self.eager && matches!(b, 1 | 4 | 12) { self.flush(); } }
    /// After the router: the experts' inputs of `t` tokens (sc.lat) to RAM beside the main queue. The CPU waits for them in
    /// `experts`; nothing writes sc.lat before the layer has taken the CPU's results.
    fn lat_to_ram(&self, t: usize) {
        self.main.record(self.lat_ready);
        self.back.wait_event(self.lat_ready);
        self.back.copy_d2h(self.h_lat as *mut u8, self.sc.lat, t * XI * 2);
        self.back.record(self.lat_copied);
    }

    /// Reads tokens in chunks; `logits` also gets the logits of every position from the given one on (for checks; slow).
    pub fn prefill(&mut self, ids: &[u32], logits: Option<(usize, &mut dyn FnMut(&[f32]))>) {
        self.prefill_from(ids, logits, 0);
    }
    // The verified common prefix can extend past the last restorable checkpoint.
    // Use it as a hint for where to save state, never as permission to skip work.
    fn prefill_from(&mut self, ids: &[u32], mut logits: Option<(usize, &mut dyn FnMut(&[f32]))>, same: usize) {
        self.wait_service();
        let t0 = Instant::now();
        let mut at = 0;
        while at < ids.len() && !self.cancel.load(Relaxed) {
            // a chunk also ends where a checkpoint is wanted
            let (now, end) = (self.tokens.len(), self.tokens.len() + ids.len() - at);
            let split = self.splits.iter().copied().filter(|&s| s >= now + 512 && s < end).min().map(|s| s - now);
            let t = (ids.len() - at).min(self.opt.chunk).min(split.unwrap_or(usize::MAX));
            self.run_chunk(&ids[at..at + t], &ids[at + t..], same.saturating_sub(now).min(t));
            if let Some((from, f)) = logits.as_mut().filter(|l| l.0 < at + t) {
                // FP32 head reads of all tokens, then the decode head one token at a time
                let m = self.m.clone();
                self.hidden(t);
                for i in from.saturating_sub(at)..t {
                    self.gemv(&m.head, self.sc.xa + (i * H * 4) as Ptr, self.sc.vocab, 1);
                    let l = self.read_logits(self.sc.vocab);
                    f(&l);
                }
            }
            self.last_n = 0;
            self.prompt_pairs(ids, at, t);
            self.tokens.extend_from_slice(&ids[at..at + t]);
            at += t;
            if at < ids.len() { self.mark(split == Some(t)); }
        }
        self.end_chunks(ids.len());
        self.times[5] += t0.elapsed().as_secs_f64();
    }

    fn run_chunk(&mut self, ids: &[u32], next: &[u32], shared: usize) {
        self.run_turns(ids, next, shared, None);
    }
    fn run_turns(&mut self, ids: &[u32], next: &[u32], shared: usize, turns: Option<&mut Turns>) {
        let t = ids.len();
        self.ring_of(PARTS); // gives the borrowed slots back first: the room for this chunk may come out of them
        self.prompt_room(t);
        // at most an eighth of the experts in VRAM, and no more than a layer streams
        let streamed = self.missing().saturating_sub(self.svc.cache.lock().unwrap().0.ahead.len());
        self.ring_of((t / 128).min(self.loose() / (8 * STAGE)).min(streamed.div_ceil(STAGE)).clamp(PARTS, self.opt.prefill_stage_parts));
        if self.svc.cache.lock().unwrap().0.slots.contains(&-1) { self.fill(); }
        self.last_chunk = next.is_empty();
        let first = self.in_progress.as_ref().filter(|r| r.holds(self.selected)).map_or(0, |r| r.moe);
        if first < MOE {
            let svc = self.svc.clone();
            let g = svc.cache.lock().unwrap();
            self.fetch_ahead(&g.0, first);
        }
        self.near_next(next);
        self.chunk(ids, shared, turns);
    }
    fn end_chunks(&mut self, n: usize) {
        self.release_prompt();
        self.fit_kv(self.tokens.len() + 1);
        self.rebalance((n / 16).min(1200));
    }
    // More prompt-only work is pending. Skip refilling the scratch range
    // with experts that the next chunk would evict immediately.
    fn release_prompt(&mut self) {
        self.main.sync();
        self.copy.sync();
        self.back.sync();
        self.sc = self.small;
        self.set_ahead(0);
        self.ring_of(PARTS);
    }

    fn yield_prompt(&mut self) {
        self.release_prompt();
        // Streaming experts can have changed the table since the last
        // completed layer. A cache-hit request may go straight to decode.
        self.push_table(&self.svc.cache.lock().unwrap().0);
    }

    // SUB is the largest mixer pass. Even a short prompt used to
    // displace a full pass worth of experts. Keep the same alignment
    // and minimum size as an explicit small --chunk, including vision.
    fn scratch_rows(&self, t: usize) -> usize {
        if self.opt.parallel > 1 { t.max(256).next_multiple_of(128).min(self.opt.chunk) }
        else { t.next_multiple_of(SUB).min(self.opt.chunk) }
    }
    /// Makes room for `t` more positions and for the buffers to read them with.
    fn prompt_room(&mut self, t: usize) {
        let c = self.scratch_rows(t);
        let (pos, size) = (self.tokens.len() + self.packed.first().map_or(t, |r| r.len), self.small.size(c));
        self.main.sync();
        if self.in_progress.as_ref().is_some_and(|p| p.holds(self.selected)) {
            // These private pages already hold the completed layers. Only
            // the physical addresses can have changed during the pause.
            assert_eq!(self.pages.map[self.selected].len(), pos.div_ceil(KV_POS));
            assert!((self.tokens.len()/KV_POS..pos.div_ceil(KV_POS)).all(|i| !self.pages.shared(self.selected, i)));
            let free = self.arena_len - self.pages.live.len() * self.kvb - size;
            self.resize_slots(self.n_slots.min(free / self.m.slot()));
        } else {
            self.room(pos, size);
        }
        let mut at = self.scratch_end() - size as Ptr;
        self.sc = self.small.sized(&mut |n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p }, c, 0);
        let ahead = if self.opt.prefill_ahead { crate::run::nemo_prefetch(t) } else { t / AHEAD_TOKENS };
        self.set_ahead(ahead.min(self.missing() * 4 / 3).min(self.loose() / 8));
    }
    /// How many experts of a layer are not in VRAM, on average.
    fn missing(&self) -> usize { (MOE * EXPERTS).saturating_sub(self.n_slots).div_ceil(MOE) }
    /// Sets how many slots are kept for experts fetched ahead; the idlest experts give way. Only with both streams idle.
    fn set_ahead(&mut self, n: usize) {
        self.coming.clear();
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let c = &mut g.0;
        if n == c.ahead.len() { return; }
        self.copy.sync();
        while c.ahead.len() > n { let s = c.ahead.pop().unwrap(); c.slots[s as usize] = -1; }
        while c.ahead.len() < n {
            let Some((s, _)) = c.idlest() else { break };
            if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
            c.slots[s] = -2;
            c.ahead.push(s as u32);
        }
        self.push_table(c);
    }
    /// While the GPU is busy with what comes before layer `mi`'s experts: brings in the busiest ones that are missing. In a long
    /// prompt nearly every expert is needed, so it does not matter that nobody has asked for them yet.
    fn fetch_ahead(&mut self, c: &Cache, mi: usize) {
        self.coming.clear();
        if c.ahead.is_empty() { return; }
        let lay = mi * EXPERTS;
        let mut want: Vec<usize> = (lay..lay + EXPERTS).filter(|&e| c.table[e] == -1).collect();
        want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)));
        want.truncate(c.ahead.len());
        self.copy.wait_event(self.ahead_done.last());
        for (&e, &s) in want.iter().zip(&c.ahead) { self.bring(e, self.slot(s as usize)); }
        self.ahead_ready.record(&self.copy);
        self.coming = want;
    }
    /// Routed experts of one layer pass. Returns whether the CPU computed any.
    fn experts(&mut self, mi: usize, t: usize, seq: u32) -> bool {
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
        let lay = mi * EXPERTS;
        if let Some(hist) = &mut c.calibrating {
            for e in 0..EXPERTS { hist[lay + e] += count(e) as u64; }
        }
        if self.opt.parallel > 1 {
            // A long block of input can swamp the history of several
            // ongoing answers. Cap its influence and normalize the tail
            // separately so short prompts never halve the entire history.
            let weight = (1.0 - (1.0 - 1.0 / self.opt.memory).powi(t as i32)).min(0.08);
            let tail = if self.last_chunk && t > 300 { 0.5 } else { 0.0 };
            for e in 0..EXPERTS {
                c.heat[lay + e] = (1.0 - weight) * c.heat[lay + e]
                    + weight * (1.0 - tail) * count(e) as f32 / t as f32;
            }
            if tail > 0.0 {
                let d = 1.0 - 1.0 / 300.0f32;
                let mut w = tail * weight * (1.0 - d) / (1.0 - d.powi(t.min(2000) as i32));
                for row in route.chunks_exact(KX).rev().take(2000) {
                    for &e in row { c.heat[lay + e as usize] += w; }
                    w *= d;
                }
            }
        } else {
            let keep = (1.0 - 1.0 / 160.0f32).powi(t as i32);
            for e in 0..EXPERTS { c.heat[lay + e] = c.heat[lay + e] * keep + (1.0 - keep) * count(e) as f32 / t as f32; }
            if self.last_chunk {
                // What comes next resembles the end of the prompt more than its average.
                let d = 1.0 - 1.0 / 300.0f32;
                let mut w = 0.5 * (1.0 - d);
                for e in 0..EXPERTS { c.heat[lay + e] *= 0.5; }
                for x in (t.saturating_sub(2000)..t).rev() { for &e in &route[x * KX..(x + 1) * KX] { c.heat[lay + e as usize] += w; } w *= d; }
            }
        }
        let (mut hot, mut cold): (Vec<usize>, Vec<usize>) = (0..EXPERTS).filter(|&e| count(e) > 0).partition(|&e| c.table[lay + e] >= 0);
        let coming = std::mem::take(&mut self.coming);
        assert!(coming.iter().all(|&e| (lay..lay+EXPERTS).contains(&e) && c.table[e] == -1));
        cold.retain(|&e| !coming.contains(&(lay + e)));
        // Missing experts: the CPU takes the least used ones, PCIe the rest, so that both finish together.
        cold.sort_by_key(|&e| count(e));
        let (pcie, (read, per)) = (self.pcie, self.m.cost()); // microseconds: one transfer; one expert from RAM; one token of one expert
        let pace = self.opt.cpu_pace.unwrap_or((1.0, 1.0));
        let (read, per) = (read * pace.0, per * pace.1);
        let cpu_cost = crate::run::prefill_cost(self.opt.prefill_cpu_cost, self.opt.prefill_cpu_cost_1k, t, self.opt.parallel);
        let mut n_cpu = 0;
        let (mut us, mut taken) = (0.0, 0);
        while n_cpu < cold.len() {
            let n = count(cold[n_cpu]);
            let next = us + cpu_cost * f64::max(read, n as f64 * per);
            if next > (cold.len() - n_cpu) as f64 * pcie || taken + n > CPU_TASKS { break; }
            us = next;
            taken += n;
            n_cpu += 1;
        }
        let stream = cold.split_off(n_cpu);
        let on = unsafe { std::slice::from_raw_parts_mut(self.h_on, t * KX) };
        on.fill(1);

        let shape = self.expert_shape(t);
        // GPU work lists: resident experts first, then the streamed ones part by part.
        let ring = c.stage.len();
        hot.sort_by_key(|&e| c.table[lay + e]);
        let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, limit: t * KX, per: shape.0, batches: vec![] };
        let of = |e: usize| &tasks[start[e] as usize..start[e + 1] as usize];
        for &e in &hot { w.add(of(e), self.slot(c.table[lay + e] as usize), None); }
        w.close(None);
        for (j, &e) in coming.iter().enumerate() { w.add(of(e - lay), self.slot(c.ahead[j] as usize), Some(usize::MAX)); }
        w.close(Some(usize::MAX));
        let parts: Vec<&[usize]> = stream.chunks(STAGE).collect();
        for (i, part) in parts.iter().enumerate() {
            for (j, &e) in part.iter().enumerate() { w.add(of(e), self.slot(c.stage[i % ring][j] as usize), Some(i)); }
            w.close(Some(i));
        }
        assert_eq!(w.nt + taken, t * KX, "every prompt route must run exactly once");
        let (k, main, copy) = (self.k, self.main, self.copy);
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        main.launch(k.d_copy, (groups(w.ng * 16, 4096), 1), 256, &Cp { dst: self.sc.groups, src: p(self.h_groups) });
        main.launch(k.d_copy, (groups(w.nt * 4, 4096), 1), 256, &Cp { dst: self.sc.tasks, src: p(self.h_tasks) });
        self.stamp("lists to the GPU");
        let go = |b: &Batch| {
            let x = self.expert_args(mi, b);
            main.launch(shape.2, (XG.0, (b.g1 - b.g0) as u32), shape.1, &x);
            main.launch(shape.3, (XG.1, (b.g1 - b.g0) as u32), shape.1, &x);
        };
        for b in w.batches.iter().filter(|b| b.part.is_none()) { go(b); }
        self.stamp("experts in VRAM");
        self.flush();
        if !coming.is_empty() {
            main.wait_event(self.ahead_ready.last());
            for b in w.batches.iter().filter(|b| b.part == Some(usize::MAX)) { go(b); }
            self.flush();
        }
        self.stamp("experts fetched ahead");
        for (i, part) in parts.iter().enumerate() {
            let h = i % ring;
            copy.wait_event(self.part_done[h].last());
            for (j, &e) in part.iter().enumerate() { self.bring(lay + e, self.slot(c.stage[h][j] as usize)); c.staged[h][j] = (lay + e) as i32; }
            self.part_ready[h].record(&copy);
            main.wait_event(self.part_ready[h].last());
            for b in w.batches.iter().filter(|b| b.part == Some(i)) { go(b); }
            self.part_done[h].record(&main);
        }
        self.stamp("experts streamed, with waiting for PCIe");
        // Streamed experts are in VRAM now. A busy one stays: it takes over its stage slot, and the slot of the idlest
        // resident expert becomes the new stage slot. Only the last round of the ring is still there.
        let mut idle: Vec<(f32, usize)> = c.resident().map(|(s, v)| (v, s)).collect();
        let n_last = parts.len().saturating_sub(ring);
        let cand: usize = parts[n_last..].iter().map(|x| x.len()).sum::<usize>() + coming.len();
        if cand > 0 && idle.len() > cand {
            idle.select_nth_unstable_by(cand, |a, b| a.0.total_cmp(&b.0));
            idle.truncate(cand);
            idle.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut cs: Vec<(f32, usize, usize, usize)> = vec![];
            for (i, part) in parts.iter().enumerate().skip(n_last) { for (j, &e) in part.iter().enumerate() { cs.push((c.score(lay + e), lay + e, i % ring, j)); } }
            for (j, &e) in coming.iter().enumerate() { cs.push((c.score(e), e, ring, j)); }
            cs.sort_by(|a, b| b.0.total_cmp(&a.0));
            for ((score, e, h, j), (low, s)) in cs.into_iter().zip(idle) {
                if score < low * 1.1 + 0.002 { break; }
                if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
                let place = if h == ring { &mut c.ahead[j] } else { c.staged[h][j] = -1; &mut c.stage[h][j] };
                let mine = std::mem::replace(place, s as u32) as usize;
                c.slots[mine] = e as i32;
                c.table[e] = mine as i32;
                c.slots[s] = -2;
                st.swaps += 1;
            }
        }
        self.ahead_done.record(&main);
        if mi + 1 < MOE { self.fetch_ahead(c, mi + 1); }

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
            self.lat_copied.wait();
            self.pool.run(t.div_ceil(64), &|j| unsafe {
                let (a, b) = (j * 64, ((j + 1) * 64).min(t));
                cpu::half_to_f32((hl as *const u16).add(a * XI), (cl as *mut f32).add(a * XI), (b - a) * XI);
            });
            self.pool.run(cold.len(), &|j| unsafe {
                thread_local! { static TMP: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) }; }
                let e = cold[cold.len() - 1 - j];
                for part in of(e).chunks(32) {
                    let x: Vec<*const f32> = part.iter().map(|&i| (cl as *const f32).add(i as usize / KX * XI)).collect();
                    let y: Vec<*mut f32> = part.iter().map(|&i| (cp as *mut f32).add(at[i as usize] as usize * XO)).collect();
                    TMP.with(|tmp| maths::expert(m.weights(lay + e), &x, &y, &mut tmp.borrow_mut()));
                }
            });
            self.pool.run(t.div_ceil(32), &|j| unsafe {
                let mut sum = [0f32; XO];
                for x in j * 32..((j + 1) * 32).min(t) {
                    if at[x * KX..(x + 1) * KX].iter().all(|&n| n == u32::MAX) { continue; } // the GPU does not read this row
                    sum.fill(0.0);
                    for i in x * KX..(x + 1) * KX {
                        if at[i] != u32::MAX { cpu::axpy(*(wts as *const f32).add(i), (cp as *const f32).add(at[i] as usize * XO), sum.as_mut_ptr(), XO); }
                    }
                    std::ptr::copy_nonoverlapping(sum.as_ptr(), (hc as *mut f32).add(x * XO), XO);
                }
            });
            self.pool.hot(false);
        }

        let t3 = Instant::now();
        for (i, d) in [t1 - t0, t2 - t1, t3 - t2].iter().enumerate() { self.times[i] += d.as_secs_f64(); }
        !cold.is_empty()
    }
}

impl crate::run::Engine for Engine {
    fn slots(&mut self) -> Option<&mut dyn crate::run::Slots> { if self.opt.parallel > 1 { Some(self) } else { None } }
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize) { Engine::prepare(self, ids) }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) { Engine::generate(self, first, max, sp, rules, f) }
    fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>) { Engine::feed(self, ids, n, logits) }
    fn prefill(&mut self, ids: &[u32]) { Engine::prefill(self, ids, None) }
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32])) { Engine::prefill(self, ids, Some((from, f))) }
    fn reset(&mut self) { Engine::reset(self) }
    fn switch_to(&mut self, ids: &[u32]) -> bool { Engine::switch_to(self, ids) }
    fn split_at(&mut self, pos: usize) { Engine::split_at(self, pos) }
    fn passing(&mut self, n: usize) { self.passing = n; }
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> { Engine::open_eyes(self, file, pictures) }
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>) { self.pictures = p; }
    fn set_cancel(&mut self, c: Arc<AtomicBool>) { self.cancel = c; self.splits.clear(); }
    fn set_usual(&mut self, usual: std::ops::Range<u32>) { self.usual = usual; }
    fn set_memory(&mut self, tokens: f32) { Engine::set_memory(self, tokens) }
    fn tokens(&self) -> &[u32] { &self.tokens }
    fn opt(&mut self) -> &mut Options { &mut self.opt }
    fn times(&mut self) -> &mut [f64; 6] { &mut self.times }
    fn stats(&self) -> Stats { Engine::stats(self) }
    fn trust(&self) -> String { Engine::trust(self) }
    fn pcie(&self) -> f64 { self.pcie }
    fn max_ctx(&self) -> usize { Engine::max_ctx(self) }
    fn vram_bytes(&self) -> usize { self.own }
    fn vram_experts(&self) -> usize { Engine::vram_experts(self) }
    fn all_experts(&self) -> usize { MOE * EXPERTS }
    fn lookups(&self) -> usize { MOE * KX }
    fn widest(&self) -> usize { VT }
    fn verify_indexer(&mut self) -> Result<String, String> { Engine::verify_indexer(self) }
    fn verify_sampler(&mut self) -> Result<String, String> { Engine::verify_sampler(self) }
    fn verify_experts(&mut self) -> Result<String, String> { Engine::verify_experts(self) }
    fn expert_profile(&mut self, samples: &[Vec<u32>], n: usize, eos: u32) -> Result<Vec<u8>, String> {
        let ctx = self.max_ctx().saturating_sub(VT);
        if samples.is_empty() || samples.iter().any(|ids| ids.is_empty() || ids.len().saturating_add(n) > ctx) {
            return Err("calibration sample exceeds the context or is empty".into());
        }
        // Only this standalone command accumulates counts. Include speculative
        // target rows, which need real experts even when a guess misses.
        self.svc.cache.lock().unwrap().0.calibrating = Some(vec![0; MOE * EXPERTS]);
        let sp = Sampling { temp: 0.0, top_p: 1.0, min_p: 0.0, top_k: 0, seed: 1, penalty: Default::default() };
        for ids in samples {
            self.reset();
            if n == 0 { self.prefill(ids, None); }
            else {
                self.prepare(ids);
                self.generate(*ids.last().unwrap(), n, &sp, None, &mut |id| id != eos);
            }
        }
        let counts = self.svc.cache.lock().unwrap().0.calibrating.take().unwrap();
        let rows = counts[..EXPERTS].iter().sum::<u64>() / KX as u64;
        let mut bytes = b"NCEPROF1".to_vec();
        bytes.extend(rows.to_le_bytes());
        for layer in counts.chunks_exact(EXPERTS) {
            if rows == 0 || layer.iter().sum::<u64>() != rows * KX as u64 {
                return Err("incomplete routing statistics".into());
            }
            for n in layer { bytes.extend(n.to_le_bytes()); }
        }
        Ok(bytes)
    }
    fn profile(&mut self) { self.all_hot(); self.profile_decode(); self.profile_prefill(); }
    fn timeline(&mut self) { Engine::timeline(self) }
    fn share_test(&mut self) -> Result<String, String> { Engine::share_test(self) }
}

struct Batch { g0: usize, g1: usize, t0: usize, part: Option<usize> }
/// Work lists for p_expert1/2: groups of up to `per` tokens of one expert, in batches whose activations fit the scratch buffer.
struct Lists { hg: *mut Group, ht: *mut u32, ng: usize, nt: usize, g0: usize, t0: usize, cap: usize, limit: usize, per: usize, batches: Vec<Batch> }
impl Lists {
    fn add(&mut self, mut tasks: &[u32], at: Ptr, part: Option<usize>) {
        assert!(tasks.len() <= self.limit - self.nt);
        while !tasks.is_empty() {
            let room = self.cap - (self.nt - self.t0);
            if room == 0 { self.close(part); continue; }
            let n = tasks.len().min(self.per).min(room);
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

pub(crate) fn read_profile(path: &std::path::Path) -> Option<Vec<f32>> {
    if path.metadata().ok()?.len() != (16 + MOE * EXPERTS * 8) as u64 { return None; }
    decode_profile(&std::fs::read(path).ok()?)
}

fn decode_profile(bytes: &[u8]) -> Option<Vec<f32>> {
    if bytes.len() != 16 + MOE * EXPERTS * 8 || &bytes[..8] != b"NCEPROF1" { return None; }
    let rows = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
    if rows == 0 { return None; }
    let expected = rows.checked_mul(KX as u64)?;
    let mut prior = Vec::with_capacity(MOE * EXPERTS);
    for layer in bytes[16..].chunks_exact(EXPERTS * 8) {
        let mut total = 0u64;
        for value in layer.chunks_exact(8) {
            let count = u64::from_le_bytes(value.try_into().ok()?);
            if count > rows { return None; }
            total = total.checked_add(count)?;
            prior.push((count as f64 / rows as f64) as f32);
        }
        if total != expected { return None; }
    }
    Some(prior)
}

#[test]
fn profiles_are_complete_routing_counts() {
    let mut data = b"NCEPROF1".to_vec();
    data.extend(7u64.to_le_bytes());
    for i in 0..MOE * EXPERTS {
        data.extend(if i % EXPERTS < KX { 7u64 } else { 0u64 }.to_le_bytes());
    }
    let prior = decode_profile(&data).unwrap();
    assert_eq!(prior.len(), MOE * EXPERTS);
    assert_eq!(prior[0], 1.0);
    assert_eq!(prior[KX], 0.0);
    assert!(decode_profile(&data[..data.len()-8]).is_none());
    data[16] = 6;
    assert!(decode_profile(&data).is_none());
    data[24] = 8;
    assert!(decode_profile(&data).is_none());
    data[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
    assert!(decode_profile(&data).is_none());
}

/// Sampling on the CPU from full logits: for nuclei wider than 2048 tokens and for answers with rules.
pub(crate) fn pick(lg: &[f32], sp: &Sampling, u: f32) -> u32 {
    let m = lg.iter().copied().fold(f32::MIN, f32::max);
    if sp.temp <= 0.0 { return lg.iter().position(|&x| x == m).unwrap_or(0) as u32; }
    let mut v: Vec<(f32, u32)> = lg.iter().enumerate().filter(|x| *x.1 > f32::NEG_INFINITY).map(|(i, &x)| (((x - m) / sp.temp).exp(), i as u32)).collect();
    // every logit NaN or -inf: a wrong computation upstream of here; say so instead of taking the whole server down
    if v.is_empty() { eprintln!("pick: no token has a finite score (NaN logits?); taking the first one"); return 0; }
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
pub(crate) struct Lookup { hist: Vec<u32>, head: std::collections::HashMap<[u32; 3], u32>, prev: Vec<u32>, pub(crate) rate: [f32; 4], pub(crate) class: usize }
impl Lookup {
    pub(crate) fn start(&mut self, tokens: &[u32], next: u32) {
        let same = self.hist.iter().zip(tokens).take_while(|(a, b)| a == b).count();
        if same < self.hist.len() { self.hist.clear(); self.prev.clear(); self.head.clear(); }
        if self.rate[3] == 0.0 { self.rate = [0.35, 0.5, 0.7, 0.85]; }
        for i in self.hist.len()..tokens.len() { self.push(tokens[i]); }
        self.push(next);
    }
    pub(crate) fn push(&mut self, t: u32) {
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
    pub(crate) fn guess(&mut self, most: usize) -> Vec<u32> {
        let Some((at, len)) = self.find() else { return vec![] };
        self.class = Self::class_of(len);
        // each further token only as long as the chance that all before it are right pays for its work
        let (mut n, mut all) = (0, self.rate[self.class]);
        while n < most && (n < DRAFTS || all > 0.35) { n += 1; all *= self.rate[self.class]; }
        self.hist[at..(at + n).min(self.hist.len())].iter().copied().take_while(|&t| word(t) == t).collect()
    }
    /// `news`: the tokens that really came next.
    pub(crate) fn learn(&mut self, guess: &[u32], news: &[u32]) {
        let r = &mut self.rate[self.class];
        for (g, t) in guess.iter().zip(news) { *r += 0.06 * ((g == t) as u32 as f32 - *r); if g != t { break; } }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn lists(r: &Repeats) -> Vec<[u32; 2]> { let mut v = vec![[0; 2]; 100]; let n = r.list(&mut v); v.truncate(n); v.sort(); v }
    #[test] fn draft_experts_give_way_last() {
        let main = MOE * EXPERTS;
        let mut c = Cache { prior_weight: PRIOR, calibrating: None, table: vec![-1; ALL], slots: vec![-2, 0, 1, main as i32, main as i32 + 1], heat: vec![0.0; ALL], prior: vec![0.0; ALL], stage: vec![], staged: vec![], ahead: vec![], lone: 1..2 };
        c.heat[1] = 0.9; // busy, but the only one of the model that may go
        c.heat[main] = 0.2;
        assert_eq!(c.idlest().unwrap().0, 2);
        c.slots[2] = -2;
        assert_eq!(c.idlest().unwrap().0, 4); // the idler one of the draft head's
        (c.slots[3], c.slots[4]) = (-2, -2);
        assert!(c.idlest().is_none()); // never the one that has no copy in RAM
    }
    #[test] fn penalties_follow_the_text() {
        let p = Penalty { repeat: 1.2, window: 3, frequency: 0.5, presence: 0.25 };
        assert!(Repeats::new(Penalty::default(), 1000..9000, vec![5000]).is_none());
        let mut r = Repeats::new(p, 1000..9000, vec![5000, 5001, 5002, 4]).unwrap();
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
    #[test] fn no_finite_score_does_not_panic() {
        for l in [[f32::NAN; 8], [f32::NEG_INFINITY; 8]] { assert_eq!(pick(&l, &Sampling { temp: 0.7, top_p: 0.95, min_p: 0.0, top_k: 0, seed: 0, penalty: Penalty::default() }, 0.5), 0); }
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
