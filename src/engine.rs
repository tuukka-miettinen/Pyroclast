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
use crate::run::{Kv, Options, Pen, Penalty, Sampling, Stats};
use crate::store::Sizes;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const KV_POS: usize = 4096;
const ALL: usize = (MOE + 1) * EXPERTS; // the model's experts, then the draft head's
const PCIE: f64 = 128.0 / 3342336.0; // microseconds per byte
const AHEAD: u64 = 2;
const SURE: f32 = 0.75; // how often a guess of the draft head has to be right to count as sure, see Pays
const CONV_T: usize = 8; // tokens per group of p_conv
const SUB: usize = 2048; // prefill tokens per mixer pass
const TASKS: usize = 16384; // routed (token, expert) pairs per prefill batch
const STAGE: usize = 12; // experts per part of the PCIe staging area, which is a ring of parts
const PARTS: usize = 2; // parts while writing; a prompt borrows more, see `ring_of`
const FEWEST: usize = 64; // expert slots that always stay, the staging area included
const LOOSE: usize = 320; // the same besides those of `Cache::lone`, if there are any
/// With little RAM: contexts that should stay possible, each with the smallest chunks a prompt may be cut into for it.
const WISHES: [(usize, usize); 3] = [(65536, 2 * SUB), (32768, SUB), (8192, SUB)];
const HELD: f64 = 0.4; // share of the experts that VRAM and RAM must hold; the SSD has the rest
const SAVES: usize = 32; // experts per batch that are copied to RAM before they leave VRAM
const DETOURS: usize = 4; // of those, how many may go to places in RAM where the GPU cannot write by itself
const BELT: usize = 4; // batches of swaps on their way at once where many experts are missing
const REFILL: usize = 64; // experts per batch that go back to VRAM after a prompt
const CPU_TASKS: usize = 24576; // routed pairs the CPU may take per layer pass
const LENT: usize = 1 << 24; // slot numbers from here on lie in the buffers of a prompt, see `lent`

// ---------------------------------------------------------------- kernel arguments (same layout as in kernels/)
#[repr(C)] #[derive(Clone, Copy)] struct Table { table: Ptr, n: u32, pad: u32, idx: [u32; 32], val: [i32; 32] }
#[repr(C)] #[derive(Clone, Copy)] struct Group { expert: Ptr, off: u32, cnt: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct SampleA { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: [f32; ROWS] }

#[repr(C)] #[derive(Clone, Copy)] struct Adjust { logits: Ptr, list: Ptr, n: [i32; ROWS], rep: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct TokenA { token: Ptr, v: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Guess { logits: Ptr, red: Ptr, token: Ptr, host: Ptr, n: i32 }

#[repr(C)] struct Mail { seq: AtomicU32, n_cold: u32, batch: u32, ids: [u32; KX], wts: [f32; KX], slots: [i32; KX], lat: [f32; XI] }
/// The best ten for the next layer, and how far above the line each one lies: see d_look.
#[repr(C)] struct Hint { seq: AtomicU32, ids: [u32; 10], above: [f32; 10] }
#[repr(C)] struct Out { seq: AtomicU32, token: u32, overflow: u32, max_logit: f32 }

macro_rules! kernels { ($($n:ident)*) => { #[derive(Clone, Copy)] struct Kernels { $($n: Kernel,)* } impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } } } }

macro_rules! batch_kernels { ($($n:ident)* $(; $a:ident = $k:expr)?) => { #[derive(Clone, Copy)] struct Batched { $($n: [Kernel; VT],)* $($a: [Kernel; VT],)? } impl Batched { fn new(m: &Module) -> Batched { let get = |n: &str| std::array::from_fn(|i| m.get(&format!("{n}_t{}", i + 1))); Batched { $($n: get(stringify!($n)),)* $($a: get($k),)? } } } } }


/// Which experts are in VRAM, and how busy every expert has been lately.
struct Cache {
    calibrating: Option<Vec<u64>>,
    table: Vec<i32>, // expert -> slot or -1 (what the GPU's table will say once the queue has run)
    slots: Vec<i32>, // slot -> expert, -1 empty, -2 staging
    heat: Vec<f32>,  // share of recent tokens that used the expert
    prior: Vec<f32>,
    prior_weight: f32,
    last: Vec<u32>, // the pass that used the expert last
    pass: u32,
    stage: Vec<Vec<u32>>,
    staged: Vec<Vec<i32>>, // the expert each of those slots holds, or -1
    ahead: Vec<u32>, // slots for experts of the next layer of a prompt, fetched before anyone asked for them
    /// Slots whose experts have no copy in RAM, if that is short (store.rs); otherwise empty. Always the same slots: who moves in gives
    /// up its copy, who moves out gets one first. Only `swap_in` does that; everything else leaves these slots alone.
    lone: std::ops::Range<usize>,
}
const PRIOR: f32 = 0.15;
/// Which expert of `n`, and which of its `parts` parts, is job `j` of the processor's threads? Even jobs are even parts: each of two caches
/// keeps its half. In turns, neighbouring jobs belong to different experts.
fn part_of(j: usize, n: usize, parts: usize) -> (usize, usize) { if TURNS && parts % 2 == 0 { (j / 2 % n, j / 2 / n * 2 + j % 2) } else { (j / parts, j % parts) } }
/// How far above the line a guessed expert of the next layer has to lie to be read from the SSD ahead of time.
const ABOVE: f32 = 0.3;
/// The same for the processor's caches: also those just below the line. RAM costs nothing while nobody else reads it.
const NEARLY: f32 = -0.3;
impl Cache {
    fn score(&self, e: usize) -> f32 { self.heat[e] + self.prior_weight * self.prior[e] }
    /// How much its copy in RAM is worth: the pass that used it last, then its score. Measured with DeepSeek: 6 to 10% fewer reads from
    /// the SSD than by score alone.
    fn worth(&self, e: usize) -> f32 { if HINT > 0 { self.last[e] as f32 + 0.9 * self.score(e).min(1.0) } else { self.score(e) } }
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

/// How a token is drawn: 0 among the likeliest, 1 the best one, 2 among all (s_gum).
fn draw_mode(sp: &Sampling) -> i32 { if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 { 2 } else { 0 } }

/// DSpark can use the target sampler's draws. The seed and position
/// belong to the selected request, independent of the batch layout.
fn draft_draws(sp: &Sampling, pos: usize) -> (f32, [f32; ROWS]) {
    if !DSPARK || draw_mode(sp) != 2 { return (0.0, [0.0; ROWS]); }
    (1.0 / sp.temp, std::array::from_fn(|i| uniform(sp.seed, pos + i)))
}

/// If slots have classes, a prompt's staging ring cannot borrow any slot: the ones beyond `PARTS` get so many bytes beside the buffers
/// of a chunk of `t` tokens.
fn lent(sizes: &Sizes, t: usize) -> usize { if sizes.classes() == 1 { 0 } else { ((t / 128).clamp(PARTS, MAX_PARTS) - PARTS) * STAGE * sizes.large() } }
/// Who moves in for whom: the hottest of `want` for the coldest of `have` of the same class. Both are sorted.
fn pairs(want: Vec<(f32, usize)>, have: Vec<(f32, usize)>, sizes: &Sizes, class: impl Fn(usize) -> u8) -> Vec<((f32, usize), (f32, usize))> {
    let mut of: Vec<VecDeque<(f32, usize)>> = vec![VecDeque::new(); sizes.classes()];
    for h in have { of[sizes.class(h.1) as usize].push_back(h); }
    want.into_iter().filter_map(|w| of[class(w.1) as usize].pop_front().map(|h| (w, h))).collect()
}

/// Which guesses go into a pass that several chats share: none of the draft head's, those it is sure of, or all. A guess takes a row, and in
/// a shared pass a row costs more than for one chat, because its experts are rarely those of the others. What pays depends on the PC and
/// on the texts, so it is measured: tokens and milliseconds of the latest rounds for each way.
#[derive(Clone, Copy)]
struct Pays { sums: [(f32, f32); 3], round: u32, known: bool }
impl Pays {
    /// Before anything is known: all guesses pay for two chats, none for more.
    fn new(chats: usize) -> Pays { let k = chats.max(1) as f32 * 20.0; Pays { sums: if chats < 3 { [(k * 0.95, k), (k * 0.98, k), (k, k)] } else { [(k, k), (k * 0.98, k), (k * 0.95, k)] }, round: 0, known: false } }
    fn best(&self) -> usize { (0..3).max_by(|&a, &b| (self.sums[a].0 / self.sums[a].1).total_cmp(&(self.sums[b].0 / self.sums[b].1))).unwrap() }
    /// The way for the next round: the best one, and now and then one of the others for a few rounds, to see whether that is still so.
    fn next(&mut self) -> usize {
        self.round += 1;
        match self.round % 160 { 20..=25 => (self.best() + 1) % 3, 100..=105 => (self.best() + 2) % 3, _ => self.best() }
    }
    fn learn(&mut self, way: usize, tokens: usize, ms: f32) {
        // the first real numbers replace the assumption, which is in no real unit
        if !std::mem::replace(&mut self.known, true) { let k = ms / tokens as f32; for x in &mut self.sums { x.1 *= k; } }
        let x = &mut self.sums[way];
        *x = (x.0 * 0.98 + tokens as f32, x.1 * 0.98 + ms);
    }
}
/// Whether the kernels can draw for both in one launch.
fn same_draw(a: &Sampling, b: &Sampling) -> bool { (a.temp, a.top_p, a.min_p, a.top_k, a.penalty.repeat) == (b.temp, b.top_p, b.min_p, b.top_k, b.penalty.repeat) }
/// One random number per position, so the text does not depend on how it was cut into passes.
fn uniform(seed: u64, pos: usize) -> f32 {
    let mut x = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((pos as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((x ^ (x >> 31)) >> 40) as f32 + 0.5) / 16777216.0
}
/// Shared with the service thread that computes cold experts for decode.
pub struct Timeline { pub gap: [f64; MOE], pub reply: [f64; MOE], pub cold: [u32; MOE], pub helped: u64, pub n: u32, pub launch: f64, pub launches: u32, pub worst: Vec<(f64, u32, usize, f64)> }
/// How the GPU helps the CPU with experts that are not in VRAM (d_route_share): where it finds them in RAM, and what one costs, in us.
#[allow(dead_code)] #[derive(Clone, Copy, Default)] struct Share { ram: Ptr, cpu: f32, gpu: f32, begin: f32 }
const FROM_RAM: i32 = 1 << 30; // in an expert's slot number: the GPU reads it from RAM, at this place
struct Service { fetch: Arc<crate::fetch::Fetch>, lost: AtomicBool, line: Mutex<Timeline>, target: AtomicU32, reset: Mutex<Option<u32>>, done: AtomicU32, memory: AtomicU32, on: AtomicBool, cache: Mutex<(Cache, Stats)> }

#[derive(Clone, Copy)]
enum Swap { Saving, Retired(u64), Copying }
/// Experts that change places together: (who moves in, the slot), and those of `lone` slots on their way to RAM: their places there,
/// and where their bytes wait if the GPU cannot write there. `ev`: what the copy queue is doing for them is done.
struct Moves { at: Swap, ev: Event, bounce: *mut u8, moving: Vec<(usize, usize)>, saving: Vec<(usize, u32, *mut u8)> }
include!("checkpoints.rs");
/// What belongs to one chat. With several (--slots), the present one's is in the engine's own fields, and `exchange` swaps them; only
/// what follows `held` is kept here for all of them.
struct Chat {
    tokens: Vec<u32>, marks: Vec<Checkpoint>, state: Ptr, own: Own,
    look: Lookup, last_h: Ptr, last_n: usize, pairs: usize, lead: Option<u32>, passing: usize, splits: Vec<usize>, pictures: Vec<(usize, Arc<Picture>)>, placed: (Ptr, i32, i32), cancel: Arc<AtomicBool>,
    held: usize, // blocks of 4096 positions it has at the end of the arena; the chats lie there one below the other
    kv_end: Ptr,
    shown: Ptr,  // room for what the draft head has yet to see, while other chats have their passes
    goal: usize, // blocks it needs for the prompt that is being read
    used: Instant,
    wrote: u64,  // when it last had a turn, by Engine::clock
    answer: Option<Writing>,
    away: Option<Vec<u8>>, // its context, if it had to give way in the middle of its answer
}
impl Chat {
    fn new(state: Ptr, own: Own, kv_end: Ptr, shown: Ptr) -> Chat { Chat { tokens: vec![], marks: vec![], state, own, look: Lookup::default(), last_h: 0, last_n: 0, pairs: 0, lead: None, passing: 0, splits: vec![], pictures: vec![], placed: (0, 0, 0), cancel: Arc::default(), held: 0, kv_end, shown, goal: 0, used: Instant::now(), wrote: 0, answer: None, away: None } }
}
/// Positions that an answer has at least before its context has to grow.
const AMPLE: usize = 64;
/// Passes per turn if there are more chats than go together.
const TURN: usize = 12;
/// Most chats in one pass. More rows need more different experts, and most of those that are not in VRAM cost the processor their full time.
const CROWD: usize = 6;
/// Seconds after which an idle chat makes room for experts while others are at work.
const IDLE: u64 = 60;
/// An answer that is being written: what is needed to go on with it.
struct Writing { input: u32, left: usize, sp: Sampling, repeats: Option<Repeats>, begun: bool, over: bool, told: crate::run::Told }
impl Writing { fn new(first: u32, max: usize, sp: &Sampling) -> Writing { Writing { input: first, left: max, sp: *sp, repeats: None, begun: false, over: false, told: Default::default() } } }
/// A pass for several chats: chat i has the rows first[i] to first[i + 1] - 1. `from`: its state before them; `to`: where the state after
/// each row goes; `kv`, `pos`, `past`: each row's cache, position and list of tokens.
#[allow(dead_code)]
struct Rows { n: usize, first: Vec<usize>, from: Vec<Ptr>, to: [Ptr; VT], kv: [Ptr; VT], pos: [usize; VT], past: [Ptr; VT], shift: [i32; VT] }
#[allow(dead_code)]
impl Rows {
    fn chats(&self) -> usize { self.first.len() - 1 }
    /// The position after the last row of the longest chat.
    fn end(&self) -> usize { self.pos[..self.n].iter().max().unwrap() + 1 }
}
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

fn grab(main: Stream, from: Ptr, n: usize) -> Vec<u8> {
    let mut v = vec![0; n];
    if n > 0 { main.copy_d2h(v.as_mut_ptr(), from, n); main.sync(); }
    v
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
    sk: Option<SpillKernels>,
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
    kvkvb: usize,        // streamed: bytes of the K/V part of one block for the selected --kv format
    kv_layer: usize,     // streamed: bytes of one layer in one block, raw indexer keys included
    kv_stage: usize,     // streamed prompt: bytes of keys and values of one layer in one block that staging carries
    kv_idxb: usize,      // streamed: bytes of the finished indexer stack of one block
    stage: Ptr,          // streamed prompt: VRAM staging for the current layer of the spilled blocks; 0 = direct reads
    stage_bufs: [Ptr; 2], // streamed prompt: two staging buffers, so the next layer fetches while the current one computes
    win_base: Ptr,       // streamed: bottom of the window ring (top of the indexer stack)
    win: usize,          // streamed: blocks in the window ring; 0 = off
    win_mask: u32,
    first: usize,        // streamed: oldest resident block
    spill_host: *mut u8, // streamed: page-locked host spill, one format-sized K/V block per spilled block
    spill_dev: Ptr,
    spill_blocks: usize,
    spill_src: Relay,
    spill_dst: Relay,
    spill_copy: Stream,
    stage_ready: [Relay; 2],
    stage_free: [Relay; 2],
    table: Ptr,
    n_slots: usize, sizes: Sizes, /// where the slots from `LENT` on are
    lent: Ptr,
    state: [Ptr; RING],
    states: usize, // how many of them there are: FEW_STATES on cards under ROOMY, where every slot counts
    ring: usize, // the state after `tokens`
    tokens: Vec<u32>,
    marks: Vec<Checkpoint>,
    spare: Vec<*mut u8>,
    parked: Vec<Parked>,
    passing: usize,      // tokens at the end of the next prompt that the prompt after it will not have (0 or 2)
    chats: Vec<Chat>,    // one per slot
    cur: usize,          // the present one, whose entry above waits empty
    ids_at: usize,       // where `new_pairs` puts its ids: several chats' may be on their way at once
    pays: [Pays; VT + 1],
    pause: Option<Arc<AtomicBool>>, // several slots: something else wants a turn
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
    from_ssd: FromSsd,
    early: Vec<(usize, Vec<usize>)>, // slots with classes: parts of the ring that were queued before the layer asked, and their experts
    turn: usize, // slots with classes: parts queued in this chunk so far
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
    #[allow(dead_code)] near: Near, // Qwen4: rows of its table; NemoChonk: rare words that its draft head may guess
}
unsafe impl Send for Engine {}

fn p<T>(x: *mut T) -> Ptr { x as Ptr }
fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
/// The token itself, or [IMG] for a stand-in that only marks a part of a picture.
fn word(t: u32) -> u32 { if (t as usize) < VOCAB { t } else { IMG } }

/// Streamed KV: a power-of-two window ring of blocks in VRAM, older blocks in a page-locked host spill.
#[derive(Clone, Copy, Default, Debug)]
struct KvPlan { win: usize, win_mask: u32, spill_blocks: usize, spill_bytes: usize }

/// Without --kv-window at most this many blocks stay in VRAM: more of them push out experts, which costs more than reading old blocks from RAM.
const AUTO_WIN: usize = 8;

fn pow2_le(n: usize) -> usize { if n == 0 { 0 } else { 1 << (usize::BITS - 1 - n.leading_zeros()) } }

/// Sizes the streaming layout from spill bytes and window blocks. `kv_kv_block` and `kv_idx_block` depend on the model's
/// `--kv` format; returns the plan and the chunk size (shrunk when that lets the window fit a power of two).
fn kv_plan(ctx: usize, chunk: usize, kv_spill: usize, kv_window: usize, scratch: impl Fn(usize) -> usize, arena_len: usize, size: usize, kv_kv_block: usize, kv_idx_block: usize, kv_name: &str) -> Result<(KvPlan, usize), String> {
    if kv_spill == 0 { return Ok((KvPlan::default(), chunk)); }
    if kv_kv_block == 0 || kv_idx_block == 0 { return Err("KV streaming: invalid block size".into()); }
    let spill_blocks = kv_spill / kv_kv_block;
    let mib = kv_kv_block as f64 / (1u64 << 20) as f64;
    if spill_blocks == 0 { return Err(format!("--kv-spill is smaller than one spill block ({mib:.2} MiB for --kv {kv_name})")); }
    let spill_bytes = spill_blocks.checked_mul(kv_kv_block).ok_or("--kv-spill is too large")?;
    let want = if kv_window > 0 { pow2_le(kv_window).max(1) } else { 0 };
    let ctx_blocks = ctx.div_ceil(KV_POS).max(1);
    let mut c = chunk;
    loop {
        let min_win = 1 + c.div_ceil(KV_POS);
        let afford = arena_len.saturating_sub(scratch(c) + FEWEST * size + kv_idx_block) / kv_kv_block;
        let need = ctx_blocks.max(min_win).checked_next_power_of_two().unwrap_or(usize::MAX);
        let auto = pow2_le(afford.min(need)).min(AUTO_WIN.max(min_win.next_power_of_two()));
        let win = if want > 0 { want } else { auto };
        if want > 0 && win >= min_win && want > afford {
            return Err(format!("--kv-window {kv_window}: at most {afford} blocks of {mib:.2} MiB fit in VRAM for the window with --kv {kv_name}"));
        }
        if win >= min_win {
            return Ok((KvPlan { win, win_mask: (win - 1) as u32, spill_blocks, spill_bytes }, c));
        }
        if want > 0 { return Err(format!("--kv-window {kv_window}: {want} blocks (a power of two) is fewer than --chunk {c} needs in the window ({min_win} blocks)")); }
        if c <= 256 { return Err(format!("not enough VRAM for a streamed KV window: {afford} blocks of {mib:.2} MiB fit, at least {min_win} are needed with --chunk 256 (--kv {kv_name})")); }
        c = (c / 2).next_multiple_of(128).max(256);
    }
}
fn bin(p: f32) -> usize { ((p * 10.0) as usize).min(9) }
/// Spins until `f` turns true; gives the core away only if it takes very long (a tenth of a second or so). Asleep, the host would see
/// the words of a step about 0.3 ms late, and a step with guesses takes only about 9 ms.
fn spin(f: impl Fn() -> bool) {
    let mut n = 0u32;
    while !f() {
        n += 1;
        if n > 4_000_000 { std::thread::sleep(std::time::Duration::from_micros(200)); } else { std::hint::spin_loop(); }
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
    pub fn new(mut m: Model, mut opt: Options, load: &dyn Fn(&mut Model, usize, Vec<Ptr>, &[bool]) -> Result<(), String>) -> Result<Engine, String> {
        if hip::gpu().rdna4() || hip::gpu().rdna2() { crate::probe::matrix_units()?; } // rather no answer than a wrong one
        #[cfg(target_os = "linux")]
        let hotspot = crate::thermal::Pacer::from_env(&hip::gpu().pci)?;
        let module = Module::load(m.code())?;
        let (k, kt) = (Kernels::new(&module), Batched::new(&module));
        let (main, copy) = (Stream::new(), Stream::new());
        let mut v = Vram::new();
        let zero = Scratch::fixed(&mut v);
        let sc = zero.sized(&mut |n| v.get(n), VT, opt.ctx.min(m.ctx));
        main.zero(sc.hist, ABATCH * 2048 * 4);
        if VOCAB < LOGITS { // rows past the vocabulary stay impossible
            let none = vec![f32::NEG_INFINITY; LOGITS];
            for t in 0..VT { main.copy_h2d(sc.vocab + (t * LOGITS * 4) as Ptr, none.as_ptr() as _, LOGITS * 4); main.sync(); }
        }
        let states = if hip::mem_info().1.min(opt.card) < ROOMY { FEW_STATES } else { RING };
        let one = if ONE_STATE { v.get(STATE) } else { 0 };
        let state: [Ptr; RING] = std::array::from_fn(|i| if ONE_STATE { one } else if i < states { v.get(STATE) } else { 0 });
        for &s in &state[..states] { main.zero(s, STATE); }
        let page_stride = opt.ctx.min(m.ctx).div_ceil(KV_POS).max(1);
        let tables = if opt.parallel > 1 { v.get(opt.parallel * page_stride * 8) } else { 0 };
        let pages = Pages::new(tables, page_stride);
        let prompt_state = if opt.parallel > 1 { v.get(STATE) } else { 0 };
        let peers = (0..opt.parallel).map(|i| (i != 0).then(|| Peer::new(&mut v, main))).collect();
        if opt.kv_spill > 0 && opt.slots > 1 { eprintln!("  --slots {}: not together with --kv-spill; one chat at a time", opt.slots); opt.slots = 1; }
        let more: Vec<(Ptr, Own)> = (1..opt.slots).map(|_| { let s = v.get(STATE); main.zero(s, STATE); (s, Own::new(&mut v)) }).collect();
        let shown: Vec<Ptr> = (0..opt.slots).map(|_| if opt.slots > 1 { v.get((VT * SHOWN).next_multiple_of(4096)) } else { 0 }).collect();
        let table = v.get(ALL * 4 + FORESEEN);
        main.sync();

        // Everything that is left, minus the reserve for Windows and other programs, is the arena.
        let total = hip::mem_info().1.min(opt.card);
        let reserve = (opt.reserve * (1u64 << 30) as f64) as usize;
        let room = total.saturating_sub(reserve + m.vram + v.total);
        let arena_len = room & !((2 << 20) - 1);
        let kvb = kv_block(opt.kv)?;
        let kvkvb = kv_kv_block(opt.kv);
        let kv_layer = kv_kv_layer(opt.kv);
        let kv_stage = kv_stage_layer(opt.kv);
        let kv_idxb = KV_IDX_BLOCK;
        let kv_name = opt.kv.name();
        // Big chunks read fastest, but their buffers push experts out of VRAM while a prompt is read: small cards take small ones.
        let sizes = m.places().after(PARTS * STAGE);
        let buffers = |c: usize| sc.size(c) + lent(&sizes, c);
        let most = if sizes.classes() == 1 { arena_len / 3 } else { arena_len / 20 * 9 };
        while opt.chunk > 256 && buffers(opt.chunk) > most { opt.chunk = if sizes.classes() > 1 && opt.chunk > 8192 { opt.chunk - 4096 } else { (opt.chunk / 2).next_multiple_of(128) }; }
        // Experts take most of the RAM. If it is short, some live in VRAM alone; the smaller the buffers of a prompt, the more can.
        let g = (1u64 << 30) as f64;
        let size = m.slot();
        let (plan, chunk) = kv_plan(opt.ctx, opt.chunk, opt.kv_spill, opt.kv_window, |c| buffers(c), arena_len, size, kvkvb, kv_idxb, kv_name)?;
        opt.chunk = chunk;
        let sk = if plan.win > 0 { Some(SpillKernels::new(&module)) } else { None };
        std::mem::forget(module);
        let kv_ram = opt.kv_spill;
        let kv_vram = |blocks: usize| if plan.win > 0 { plan.win * kvkvb + blocks * kv_idxb + 2 * blocks.saturating_sub(plan.win) * kv_stage } else { blocks * kvb };
        let (mut alone, mut held, mut places) = (0, m.all(), 0); // experts in VRAM only; those that have a place in VRAM or RAM
        if let Some(ram) = opt.ram {
            let rest = |c: usize, marks: usize, park: usize| besides(c, marks) + park + kv_ram;
            if ram < rest(opt.chunk, opt.checkpoints, 0) + m.places().at(m.all()) {
                // With one checkpoint per lane every other lane's newest
                // state is protected. Saving the end of a new prompt then
                // evicts its own system prefix. Budget for both on DeepSeek.
                let cap = if DSPARK { 8.max(2 * opt.parallel) } else { 8 };
                (opt.checkpoints, opt.park) = (opt.checkpoints.min(cap), opt.park.min(1 << 30));
                let slots = |c: usize, ctx: usize| {
                    let pages = ctx.min(opt.ctx).div_ceil(KV_POS);
                    // DeepSeek can share one large context budget across its
                    // agents. Keep the existing planning for other models.
                    let reserve = if DSPARK && opt.parallel > 1 {
                        kv_vram(crate::run::shared_kv_pages(pages, opt.parallel, opt.kv_budget, KV_POS))
                    } else { kv_vram(pages) * opt.parallel };
                    sizes.fit(arena_len.saturating_sub(buffers(c) + reserve)).saturating_sub(LOOSE).min(MOE * EXPERTS)
                };
                let fit = |c: usize| m.places().fit(ram.saturating_sub(rest(c, opt.checkpoints, opt.park)));
                let alone_at = |c: usize| m.places().alone(m.all(), ram.saturating_sub(rest(c, opt.checkpoints, opt.park)));
                let cuts = |least: usize| std::iter::successors(Some(opt.chunk), |c| Some(c / 2)).take_while(move |&c| c >= least);
                let fits = |wishes: &[(usize, usize)]| wishes[..if opt.ssd == Some(true) { 1 } else { wishes.len() }].iter().find_map(|&(ctx, least)| cuts(least).find(|&c| alone_at(c) <= slots(c, ctx)));
                // otherwise the rarest experts stay on the SSD
                let ssd = |wishes: &[(usize, usize)]| if opt.ssd == Some(false) { None } else { wishes.iter().find_map(|&(ctx, least)| cuts(least).filter(|&c| c <= SSD_CHUNK).find_map(|c| {
                    let (vram, places) = (slots(c, ctx), sizes.whole(fit(c)));
                    let held = vram + places.saturating_sub(sizes.spare());
                    // A zero count of VRAM-only experts means 'all fit in
                    // RAM' to the loader. Never use that sentinel for SSD.
                    ((!DSPARK || vram > 0) && places > sizes.spare() + EXPERTS && held as f64 >= HELD * m.all() as f64).then_some((c, vram, held.min(m.all())))
                })) };
                let found = |wishes: &[(usize, usize)]| fits(wishes).map(|c| (c, alone_at(c), m.all())).or_else(|| ssd(wishes));
                // A longer chat that someone asked for comes first, even if more experts go to the SSD for it.
                let asked = (opt.ctx_asked && opt.ctx > WISHES[0].0).then(|| found(&[(opt.ctx, SUB)]));
                if asked == Some(None) { eprintln!("  --ctx {}: there is no room for a chat that long beside the experts; the longest that fits is named below", opt.ctx); }
                let Some((c, n, h)) = asked.flatten().or_else(|| found(&WISHES)) else {
                    let more = alone_at(SUB).saturating_sub(slots(SUB, 8192)) * size;
                    return Err(format!("not enough RAM: {:.1} GiB is free, and with the VRAM this graphics card has left {:.1} more is needed.\nClose other programs, or use a smaller model file.", ram as f64 / g, more as f64 / g + 0.1));
                };
                (opt.chunk, alone, held, places) = (c, n, h, sizes.whole(fit(c).min(m.all())));
            } else { opt.park = opt.park.min(ram - rest(opt.chunk, opt.checkpoints, 0) - m.places().at(m.all())); } // chats set aside take only what is left
        }
        let c = opt.chunk;
        let (least, g) = (buffers(c) + sizes.at(if alone == 0 { FEWEST } else { alone + LOOSE }) + if plan.win > 0 { plan.win * kvkvb + kv_idxb } else { opt.parallel.max(2) * kvb }, g);
        if arena_len < least {
            return Err(format!("{:.2} GiB of VRAM is left for experts and context, at least {:.2} is needed: the card has {:.1}, the model's other weights take {:.2}, working memory {:.2}, and {:.2} stay free for Windows and other programs.\nClose programs that use the graphics card, or lower --reserve at your own risk.",
                room as f64 / g, least as f64 / g, total as f64 / g, m.vram as f64 / g, v.total as f64 / g, opt.reserve));
        }
        let own = m.vram + v.total + arena_len;
        let arena = hip::try_malloc(arena_len).map_err(|e| format!("{e}: expert arena of {:.1} GiB", arena_len as f64 / (1u64 << 30) as f64))?;
        let (spill_host, spill_dev) = if plan.win > 0 {
            let (h, d) = crate::mem::gpu_host(plan.spill_bytes).map_err(|e| format!("--kv-spill {:.2} GiB (--kv {kv_name}): {e}", plan.spill_bytes as f64 / g))?;
            (h, d)
        } else { (std::ptr::null_mut(), 0) };
        if plan.win > 0 {
            let mib = kvkvb as f64 / (1u64 << 20) as f64;
            eprintln!("  KV streaming (--kv {kv_name}): window of {} blocks ({:.2} MiB of VRAM, {mib:.2} MiB blocks), spill of {} blocks ({:.2} GiB of page-locked RAM)", plan.win, (plan.win * kvkvb) as f64 / (1u64 << 20) as f64, plan.spill_blocks, plan.spill_bytes as f64 / g);
        }

        let co = |n: usize| hip::host_alloc(n, true);
        let mut prior = opt.profile.as_deref().and_then(read_profile).or_else(Model::usual).unwrap_or(vec![0.0; MOE * EXPERTS]);
        prior.resize(ALL, if m.all() > MOE * EXPERTS { 0.1 } else { -1.0 });
        let n_slots = sizes.fit(arena_len - if plan.win > 0 { plan.win * kvkvb + kv_idxb } else { kvb });
        // the busiest live in VRAM alone, in the order `fill` has
        let lone = PARTS * STAGE..PARTS * STAGE + alone;
        let mut direct = vec![0 as Ptr; m.all()];
        let mut best: Vec<usize> = (0..MOE * EXPERTS).collect(); // the busiest first
        best.sort_by(|&a, &b| prior[b].total_cmp(&prior[a]).then((a % EXPERTS).cmp(&(b % EXPERTS))));
        let mut skip = vec![false; m.all()];
        if alone == 0 { places = m.all(); } else if sizes.classes() == 1 { places = held - alone + sizes.spare(); }
        let mut first: Vec<(usize, usize)> = vec![]; // who begins in which of those slots
        for class in 0..sizes.classes() as u8 {
            let mine: Vec<usize> = best.iter().copied().filter(|&e| m.class(e) == class).collect();
            let at: Vec<usize> = lone.clone().filter(|&s| sizes.class(s) == class).collect();
            first.extend(mine.iter().copied().zip(at.iter().copied()));
            if held == m.all() { continue; }
            // never the draft head's
            let hold = at.len() + m.places().count(class, places) - sizes.spare_of() - if m.all() > MOE * EXPERTS && class == m.class(MOE * EXPERTS) { EXPERTS } else { 0 };
            for &e in mine.iter().skip(hold) { skip[e] = true; }
        }
        held = m.all() - skip.iter().filter(|&&s| s).count();
        for &(e, s) in &first { direct[e] = arena + sizes.at(s) as Ptr; }
        load(&mut m, places, direct, &skip)?;
        if held < m.all() { eprintln!("  the {} rarest of {} experts stay on the SSD", m.all() - held, m.all()); }
        if alone > 0 { eprintln!("  RAM is short: {alone} experts stay in VRAM only, {} others take {:.1} GiB of RAM", held - alone, m.places().at(places) as f64 / g); }
        let mut cache = Cache { prior_weight: if opt.parallel > 1 { 0.04 } else { PRIOR }, calibrating: None, table: vec![-1; ALL], slots: vec![-1; n_slots], heat: vec![0.0; ALL], prior, last: vec![0; ALL], pass: 1, stage: vec![vec![]; PARTS], staged: vec![vec![-1; STAGE]; PARTS], ahead: vec![], lone: lone.clone() };
        for &(e, s) in &first { cache.slots[s] = e as i32; cache.table[e] = s as i32; }
        for i in 0..PARTS * STAGE { cache.slots[i] = -2; cache.stage[i / STAGE].push(i as u32); }
        let svc = Arc::new(Service {
            fetch: Arc::default(), lost: AtomicBool::new(false),
            line: Mutex::new(Timeline { gap: [0.0; MOE], reply: [0.0; MOE], cold: [0; MOE], helped: 0, n: 0, launch: 0.0, launches: 0, worst: vec![] }),
            target: AtomicU32::new(0), reset: Mutex::new(None), done: AtomicU32::new(0), memory: AtomicU32::new(opt.memory.to_bits()), on: AtomicBool::new(false),
            cache: Mutex::new((cache, Stats::default())),
        });
        let kv_top = arena + arena_len as Ptr;
        if opt.prefill_stage_parts == 0 { opt.prefill_stage_parts = MAX_PARTS; }
        let mut e = Engine {
            #[cfg(target_os = "linux")]
            hotspot,
            suspended: None, in_progress: None, prompt_spills: 0, peers, batching: false, during_prompt: false, prompt_state, selected: 0, pages, packed: Vec::with_capacity(MAX_SLOTS), continuation: None,
            own, sizes, lent: 0, k, kt, sk, states, small: sc, look: Lookup::default(), pace: PACE, rest: 0, trust: std::array::from_fn(|_| std::array::from_fn(|b| 0.1 + 0.08 * b as f32)), last_h: 0, last_n: 0, last_chunk: false, pairs: 0, main, copy, ferry: Ferry::new(), sc, arena, arena_len, kv_end: arena + arena_len as Ptr, kvb, kvkvb, kv_layer, kv_stage, kv_idxb, stage: 0, win_base: if plan.win > 0 { arena + arena_len as Ptr - (plan.win * kvkvb) as Ptr } else { 0 }, win: plan.win, win_mask: plan.win_mask, first: 0, spill_host, spill_dev, spill_blocks: plan.spill_blocks, spill_src: Relay::new(), spill_dst: Relay::new(), spill_copy: Stream::new(), stage_bufs: [0; 2], stage_ready: [Relay::new(), Relay::new()], stage_free: [Relay::new(), Relay::new()], table, n_slots, state, ring: 0, tokens: vec![], marks: vec![], spare: vec![], parked: vec![], passing: 0, chats: std::iter::once((0, Own::default())).chain(more).zip(shown).map(|((s, o), h)| Chat::new(s, o, kv_top, h)).collect(), cur: 0, ids_at: 0, pays: std::array::from_fn(Pays::new), pause: None, lead: None, splits: vec![], clock: 0, cancel: Arc::new(AtomicBool::new(false)),
            svc, pool: Pool::new(opt.threads), mails: co((MOE + 1) * VT * MAIL) as _, share: None, replies: co(MOE * VT * XO * 4) as _, reply_flags: co(MOE * 64) as _, outs: co(8192) as _,
            step: 0, ev: (0..8 + opt.prefill_flush_events).map(|_| Event::new()).collect(), flush_next: std::cell::Cell::new(0), part_done: (0..opt.prefill_stage_parts).map(|_| Relay::new()).collect(), belt: vec![], lanes: vec![], leaving: VecDeque::new(), refill: VecDeque::new(), refill_ev: vec![], eager: false, part_ready: (0..opt.prefill_stage_parts).map(|_| Relay::new()).collect(), early: vec![], turn: 0, from_ssd: FromSsd { read: vec![0; ALL], ..Default::default() }, coming: vec![], ahead_ready: Relay::new(), ahead_done: Relay::new(), back: Stream::new(), lat_ready: Event::new(), lat_copied: Event::new(),
            h_ids: co(c.max(64) * 4) as _, h_route: co(c * KX * 4) as _, h_wts: co(c * KX * 4) as _, h_lat: co(c * XI * 2) as _, h_on: co(c * KX) as _, h_cpu: co(c * XO * 4) as _,
            h_groups: co(1 << 20) as _, h_tasks: co(c * KX * 4 + 4096) as _, h_table: co(ALL * 4) as _, flag: co(4096) as _, flag_seq: 0,
            h_adjust: std::ptr::null_mut(), adjust: [0; VT], usual: 0..VOCAB as u32, pictures: vec![], eyes: None, placed: (0, 0, 0),
            cpu_part: vec![0.0; CPU_TASKS * XO], cpu_lat: vec![0.0; c * XI], opt, pcie: 0.0, times: [0.0; 6], near: Near::new(&m, c), m: Arc::new(m),
        };
        if e.m.store.on_ssd {
            let (m, s) = (e.m.clone(), e.copy);
            e.svc.fetch.start(e.m.source.as_ref().unwrap(), Arc::new(move |g, id, part, buf| m.load_part(g, id, part, buf, &s)))?;
            let ms = e.time_ssd()?;
            if ms > 6.0 { return Err(format!("not enough RAM for all experts, and the drive with the model file is too slow to fetch them when they are needed: {ms:.1} ms each")); }
            eprintln!("  {ms:.2} ms to fetch one of them");
        }
        e.fill();
        e.fill_ram()?;
        // measured: with 46% of the experts in VRAM and all of them in RAM (8-bit, 24 GB, 16 cores) it gains nothing, with 56% and short RAM a little
        let crowded = |e: &Engine| { let part = e.vram_experts() as f64 / (MOE * EXPERTS) as f64; SHARES && (part < 0.45 || alone > 0 && part < 0.67) };
        let bounce = e.m.store.places > e.m.store.locked && alone > 0;
        e.opt.belt = e.opt.belt.or_else(|| Some(if crowded(&e) { BELT } else { 1 }));
        e.lanes = (0..e.opt.belt.unwrap().max(1)).map(|_| (Event::new(), if bounce { hip::host_alloc(DETOURS * size, false) } else { std::ptr::null_mut() })).collect();
        // only ever copied: ordinary RAM will do if Windows allows no more page-locked RAM
        e.spare = (0..e.opt.checkpoints).map(|_| hip::try_host_alloc(STATE, false).unwrap_or_else(|_| Box::leak(vec![0u8; STATE].into_boxed_slice()).as_mut_ptr())).collect();
        e.main.sync();
        e.pcie = e.time_pcie();
        if e.opt.cpu_pace.is_none() { e.opt.cpu_pace = Some(e.time_cpu()); }
        e.share = if e.opt.belt != Some(1) && !e.m.store.on_ssd { e.sharing() } else { None };
        if e.share.is_some() { let svc = e.svc.clone(); let g = svc.cache.lock().unwrap(); e.push_table(&g.0); }
        if FORESEEN > 0 { e.main.zero(e.table + (ALL * 4) as Ptr, FORESEEN); e.main.sync(); }
        e.start_service();
        Ok(e)
    }

    fn sharing(&self) -> Option<Share> {
        if !SHARES { return None; }
        // PYROCLAST_SHARE: 0 = off, or the three times to use
        let want: Option<Vec<f32>> = std::env::var("PYROCLAST_SHARE").ok().map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect());
        if want.as_ref().is_some_and(|w| w.len() < 3) { return None; }
        let (one, pace) = (self.m.timed()?.0, self.opt.cpu_pace.unwrap_or((1.0, 1.0)).0);
        let t = want.unwrap_or_else(|| vec![(one * pace) as f32 * WARMED, self.pcie as f32 * 0.87, 12.0]);
        Some(Share { ram: self.m.store.for_gpu()?, cpu: t[0], gpu: t[1], begin: t[2] })
    }
    /// What the GPU's table has for an expert that is not in VRAM: -1, or where in RAM the GPU can read it.
    fn outside(&self, e: usize) -> i32 { if self.share.is_none() { -1 } else { self.m.store.locked_place(e).map_or(-1, |p| -2 - self.m.store.sizes.number(p as usize)) } }
    /// Milliseconds until an expert is there from the SSD: one at a time, as while writing.
    fn time_ssd(&self) -> Result<f64, String> {
        let st = &self.m.store;
        let mut ms = vec![];
        for e in (0..MOE * EXPERTS).filter(|&e| !st.has(e) && self.svc.cache.lock().unwrap().0.table[e] < 0).step_by(37).take(16) {
            let Some((place, _, _)) = st.take(st.class(e)) else { break };
            let t = Instant::now();
            st.begin(e, place, st.pieces[0]);
            self.svc.fetch.ask(e, 0..st.pieces[0], true);
            while !st.has(e) { if self.svc.fetch.bad.load(Acquire) || t.elapsed().as_secs() > 20 { return Err("the drive with the model file does not answer".into()); } std::hint::spin_loop(); }
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            st.release(e);
        }
        ms.sort_by(f64::total_cmp);
        Ok(ms.get(ms.len() / 2).copied().unwrap_or(0.0))
    }
    /// Cards with fewer or faster PCIe lanes than the usual x16 of generation 4 get their own measured time.
    fn time_pcie(&self) -> f64 {
        let any: Vec<usize> = (0..MOE * EXPERTS).filter(|&e| self.m.store.has(e)).take(PARTS * STAGE).collect();
        let run = || { let t = Instant::now(); for (i, &e) in any.iter().enumerate() { self.bring(e, self.slot(i)); } self.copy.sync(); t.elapsed().as_secs_f64() * 1e6 / any.len() as f64 };
        let us = (0..4).map(|_| run()).fold(f64::MAX, f64::min); // the staging slots: nothing is kept there
        if self.sizes.classes() > 1 { // the time for an expert of average size
            let (mean, had) = (self.sizes.mean() as f64, any.iter().map(|&e| self.m.size(e)).sum::<usize>() as f64 / any.len() as f64);
            return if (PCIE * had * 0.7..PCIE * had * 1.4).contains(&us) { PCIE * mean } else { us * 1.1 * mean / had };
        }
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
        let mut want: Vec<usize> = (0..ALL).filter(|&e| c.table[e] < 0 && c.prior[e] >= 0.0 && self.m.store.has(e)).collect();
        // prior 0 everywhere (no profile): interleave the layers
        want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)).then((a % EXPERTS).cmp(&(b % EXPERTS))));
        let mut w: Vec<VecDeque<usize>> = vec![VecDeque::new(); self.sizes.classes()];
        for e in want { w[self.m.class(e) as usize].push_back(e); }
        for s in 0..c.slots.len() {
            if c.slots[s] != -1 { continue; }
            let Some(e) = w[self.sizes.class(s) as usize].pop_front() else { continue };
            self.bring(e, self.slot(s));
            c.slots[s] = e as i32;
            c.table[e] = s as i32;
        }
        self.copy.sync();
        self.push_table(c);
    }
    /// After loading many experts are in VRAM and in RAM. If others are only on the SSD, those that are used most take the second places.
    fn fill_ram(&self) -> Result<(), String> {
        let st = &self.m.store;
        if HINT == 0 || !st.on_ssd { return Ok(()); }
        let mut all = vec![];
        {
            let g = self.svc.cache.lock().unwrap();
            let c = &g.0;
            let mut twice = vec![0; self.sizes.classes()];
            for e in 0..MOE * EXPERTS { if c.table[e] >= 0 && st.has(e) { twice[st.class(e) as usize] += 1; } }
            let mut want: Vec<usize> = (0..MOE * EXPERTS).filter(|&e| c.table[e] == -1 && !st.has(e) && !st.coming(e)).collect();
            want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)));
            for e in want { let n = &mut twice[st.class(e) as usize]; if *n > 0 { *n -= 1; all.push(e); } }
            read_in(c, st, &self.svc.fetch, &all, false, &|_| false);
        }
        let t = Instant::now();
        while all.iter().any(|&e| !st.has(e)) {
            if self.svc.fetch.bad.load(Acquire) || t.elapsed().as_secs() > 60 { return Err("the drive with the model file does not answer".into()); }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        Ok(())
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
        let mut want: Vec<(f32, usize)> = (0..ALL).filter(|&e| c.table[e] == -1 && c.prior[e] >= 0.0 && self.m.store.has(e)).map(|e| (c.score(e), e)).collect();
        let mut have: Vec<(f32, usize)> = c.slots.iter().enumerate().filter(|x| *x.1 > -2 && !c.lone.contains(&x.0)).map(|(s, &e)| (if e < 0 { -1.0 } else { c.score(e as usize) }, s)).collect();
        want.sort_by(|a, b| b.0.total_cmp(&a.0));
        have.sort_by(|a, b| a.0.total_cmp(&b.0));
        for ((hot, e), (low, s)) in pairs(want, have, &self.sizes, |e| self.m.class(e)).into_iter().filter(|p| p.0.0 >= p.1.0 * 1.1 + 0.002).take(n) {
            debug_assert!(hot >= low);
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
        if self.sizes.classes() > 1 { return self.lent_ring(parts); }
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
    /// The same if slots have classes: the parts beyond `PARTS` lie beside the prompt's buffers, where no expert lives.
    fn lent_ring(&mut self, parts: usize) {
        self.finish_swap();
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let c = &mut g.0;
        c.stage.truncate(parts);
        c.staged.truncate(parts);
        while c.stage.len() < parts {
            let at = LENT + (c.stage.len() - PARTS) * STAGE;
            c.stage.push((at as u32..(at + STAGE) as u32).collect());
            c.staged.push(vec![-1; STAGE]);
        }
    }
    fn push_table(&self, c: &Cache) {
        for (i, &s) in c.table.iter().enumerate() { unsafe { *self.h_table.add(i) = if s >= 0 { self.sizes.number(s as usize) } else { self.outside(i) } }; } // the GPU knows a slot or none
        self.main.copy_h2d(self.table, self.h_table as *const u8, c.table.len() * 4);
        self.main.sync();
    }
    fn slot(&self, s: usize) -> Ptr { if s >= LENT { self.lent + ((s - LENT) * self.sizes.large()) as Ptr } else { self.arena + self.sizes.at(s) as Ptr } }
    /// Bytes of the places where an expert like `e` may be.
    fn place(&self, e: usize) -> usize { self.sizes.of_class(self.m.class(e)) }
    /// Queues the copy of an expert from RAM into VRAM.
    fn bring(&self, e: usize, to: Ptr) {
        if self.m.store.is_locked(e) { self.copy.copy_h2d(to, self.m.expert(e), self.m.size(e)); } else { self.ferry.copy_h2d(&self.copy, to, self.m.expert(e), self.m.size(e)); }
    }

    /// VRAM the KV region takes for `blocks` blocks: the fixed window ring plus the indexer stack when streaming.
    fn kv_bytes(&self, blocks: usize) -> usize { if self.win > 0 { self.win * self.kvkvb + blocks * self.kv_idxb } else { blocks * self.kvb } }
    /// Makes room for KV up to `pos` positions (experts at that end of the arena give way), or hands it back.
    fn fit_kv(&mut self, pos: usize) {
        if self.during_prompt {
            assert!(pos <= self.pages.map[self.selected].len() * KV_POS);
        } else {
            self.room(pos, 0);
            self.advance_kv(pos);
        }
    }
    /// The same with `extra` bytes between the experts and the KV for the buffers of a prompt.
    fn room(&mut self, pos: usize, extra: usize) {
        let blocks = pos.div_ceil(KV_POS).max(1);
        if self.opt.slots > 1 { self.hold(blocks, extra); }
        else if self.win > 0 { self.resize_cache(self.kv_bytes(blocks) + extra); }
        else { self.reserve_blocks(blocks, extra); }
    }
    // Called before any other scratch, picture or KV allocation can
    // overwrite a paused prompt. Its RAM fallback is already budgeted.
    fn protect_prompt(&mut self, bytes: usize) -> usize {
        let free = self.arena_len.checked_sub(bytes).expect("arena too small");
        let n = self.sizes.fit(free);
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
    /// Blocks of context that the other chats have.
    fn others(&self) -> usize { self.chats.iter().enumerate().filter(|c| c.0 != self.cur).map(|c| c.1.held).sum() }
    /// The present chat gets `blocks` blocks of context, with `extra` bytes free below those of all chats.
    fn hold(&mut self, blocks: usize, extra: usize) {
        let all = blocks + self.others();
        if blocks < self.chats[self.cur].held { self.shift(blocks); }
        self.resize_cache(self.kv_bytes(all) + extra);
        if blocks > self.chats[self.cur].held { self.shift(blocks); }
    }
    /// Moves the chats below the present one, so that it has `blocks` blocks. What they move to is free, and the queue keeps the order.
    fn shift(&mut self, blocks: usize) {
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        let had = std::mem::replace(&mut self.chats[self.cur].held, blocks);
        let below: usize = self.chats[self.cur + 1..].iter().map(|c| c.held).sum();
        let end = self.kv_end - (had * self.kvb) as Ptr; // of those below, as they are now
        let new = self.kv_end - (blocks * self.kvb) as Ptr;
        for i in 0..below {
            let b = if blocks > had { below - i } else { i + 1 }; // the end that moves away goes first
            let at = (b * self.kvb) as Ptr;
            self.main.launch(self.k.d_copy, (groups(self.kvb, 4096), 1), 256, &Cp { dst: new - at, src: end - at });
        }
        for c in &mut self.chats[self.cur + 1..] { c.kv_end = c.kv_end.wrapping_add(new).wrapping_sub(end); }
        if below > 0 { self.main.sync(); }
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
    /// Streaming: copies the blocks that leave the window to the host spill (one format-sized block each, same layout).
    /// The copy stream waits for the main stream's writes first; main waits for the copies before their slots are read or overwritten.
    fn advance_kv(&mut self, end: usize) {
        if self.win == 0 { return; }
        let blocks = end.div_ceil(KV_POS).max(1);
        let target = blocks.saturating_sub(self.win);
        if target <= self.first { return; }
        if target > self.spill_blocks { panic!("KV streaming: a context of {end} positions needs {target} spill blocks, the spill holds {}", self.spill_blocks); }
        let check = std::env::var_os("PYROCLAST_SPILL_SUMS").is_some();
        self.spill_src.record(&self.main);
        self.copy.wait_event(self.spill_src.last());
        for b in self.first..target {
            let src = self.win_base + ((b & self.win_mask as usize) * self.kvkvb) as Ptr;
            let dst = unsafe { self.spill_host.add(b * self.kvkvb) };
            self.copy.copy_d2h(dst, src, self.kvkvb);
            if check {
                self.copy.sync();
                let mut back = vec![0u8; self.kvkvb];
                self.copy.copy_d2h(back.as_mut_ptr(), src, self.kvkvb);
                self.copy.sync();
                let host = unsafe { std::slice::from_raw_parts(dst, self.kvkvb) };
                if back != host { panic!("spilled block {b} differs from its window slot ({} bytes)", self.kvkvb); }
            }
        }
        self.first = target;
        self.spill_dst.record(&self.copy);
        self.main.wait_event(self.spill_dst.last());
    }
    /// Streaming prompt: starts fetching one layer of the spilled blocks into staging buffer `buf`; attention waits for it before it reads that layer.
    fn prefetch_layer(&self, layer: usize, buf: usize) {
        if self.stage_bufs[0] == 0 || self.first == 0 || self.kv_stage == 0 { return; }
        let (stage, kv_layer, kv_stage, kvkvb) = (self.stage_bufs[buf], self.kv_layer, self.kv_stage, self.kvkvb);
        self.stage_free[buf].record(&self.main);
        self.spill_copy.wait_event(self.stage_free[buf].last());
        for b in 0..self.first {
            let src = unsafe { self.spill_host.add(b * kvkvb + layer * kv_layer) };
            self.spill_copy.copy_h2d(stage + (b * kv_stage) as Ptr, src, kv_stage);
        }
        self.stage_ready[buf].record(&self.spill_copy);
    }
    /// Slots that a context or a picture must leave.
    fn fewest(&self) -> usize { let n = self.svc.cache.lock().unwrap().0.lone.len(); if n == 0 { FEWEST } else { n + LOOSE } }
    /// Slots whose experts may give way while a prompt is read.
    fn loose(&self) -> usize { self.n_slots - self.svc.cache.lock().unwrap().0.lone.len() }
    /// Positions the present chat can have beside the others.
    fn limit(&self) -> usize { let n = self.others() * KV_POS; if n == 0 { self.max_ctx() } else { self.max_ctx().min(self.fits().saturating_sub(n)) } }
    /// Positions of all chats together that there can be room for.
    fn fits(&self) -> usize { ((self.arena_len - self.sizes.at(self.fewest()) - self.small.size(self.opt.chunk) - lent(&self.sizes, self.opt.chunk)) / self.kvb) * KV_POS }
    /// Room for experts if the context grew to `pos`; used to refuse contexts that cannot fit.
    fn page_budget(&self) -> usize {
        self.arena_len.saturating_sub(self.sizes.at(self.fewest()) + self.small.size(self.opt.chunk) + lent(&self.sizes, self.opt.chunk)) / self.kvb
    }
    pub fn max_ctx(&self) -> usize {
        let (fit, cap) = if self.win > 0 {
            let avail = self.arena_len.saturating_sub(self.sizes.at(self.fewest()) + self.small.size(self.opt.chunk) + lent(&self.sizes, self.opt.chunk) + self.win * self.kvkvb);
            let idx = self.kv_idxb.max(1);
            let layer = 2 * self.kv_stage;
            let blocks = if layer == 0 || avail <= self.win * idx { avail / idx } else { (avail + self.win * layer) / (idx + layer) };
            (blocks * KV_POS, (self.win + self.spill_blocks) * KV_POS)
        } else {
            (self.page_budget() * KV_POS, usize::MAX)
        };
        fit.min(cap).min(self.opt.ctx).min(self.m.ctx)
    }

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
            let keep = self.opt.belt != Some(1) && !DRAFT_LEAVES;
            // Retired and copying batches have already marked their experts
            // and slots -2 and -3. Only a batch still saving to RAM needs an
            // explicit exclusion. Typically both lists are empty.
            let (coming, going): (Vec<usize>, Vec<usize>) = self.belt.iter()
                .filter(|b| matches!(b.at, Swap::Saving)).flat_map(|b| b.moving.iter().copied()).unzip();
            let mut want: Vec<(f32, usize)> = (0..c.table.len()).filter(|&e| c.table[e] == -1).map(|e| (c.score(e), e)).filter(|x| x.0 > 0.02 && !coming.contains(&x.1) && (!self.m.store.on_ssd || self.m.store.has(x.1))).collect();
            let mut have: Vec<(f32, usize)> = c.slots.iter().enumerate().filter(|x| *x.1 > -2 && !going.contains(&x.0) && !(keep && *x.1 >= (MOE * EXPERTS) as i32)).map(|(s, &e)| (if e < 0 { -1.0 } else { c.score(e as usize) }, s)).collect();
            if want.len() > n { want.select_nth_unstable_by(n, |a, b| b.0.total_cmp(&a.0)); want.truncate(n); }
            if have.len() > n && self.sizes.classes() == 1 { have.select_nth_unstable_by(n, |a, b| a.0.total_cmp(&b.0)); have.truncate(n); }
            want.sort_by(|a, b| b.0.total_cmp(&a.0));
            have.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut detours = 0;
            for ((hot, e), (cold, s)) in pairs(want, have, &self.sizes, |e| self.m.class(e)) {
                if hot < cold * 1.25 + 0.008 { continue; }
                // with experts on the SSD, no slot's expert has a copy for long
                if c.lone.contains(&s) || self.m.store.on_ssd && c.slots[s] >= 0 {
                    let old = c.slots[s] as usize;
                    if self.m.store.has(old) { self.leaving.retain(|x| x.1 != old); } // it came in just now: its copy is still there
                    else {
                        if b.saving.len() == SAVES { break; }
                        let Some((place, to, direct)) = self.m.store.take(self.m.class(old)) else { break };
                        let to = if direct { to } else if detours < DETOURS { detours += 1; unsafe { b.bounce.add((detours - 1) * self.m.slot()) } } else { self.m.store.give_back(self.m.class(old), place); break };
                        self.copy.copy_d2h(to, self.slot(s), self.place(old));
                        b.saving.push((old, place, to));
                    }
                }
                if self.m.store.on_ssd {
                    self.m.store.pin(e, true);
                    if c.slots[s] >= 0 { self.m.store.pin(c.slots[s] as usize, true); } // its copy is the only one soon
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
            if to != at { unsafe { std::ptr::copy_nonoverlapping(at, to, self.place(old)) }; }
        }
        let svc = self.svc.clone();
        let mut g = svc.cache.lock().unwrap();
        let (c, st) = &mut *g;
        let mut t = Table { table: self.table, n: 0, pad: 0, idx: [0; 32], val: [-1; 32] };
        for &(e, s) in &b.moving {
            if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; self.m.store.pin(old, false); t.idx[t.n as usize] = old as u32; t.val[t.n as usize] = self.outside(old); t.n += 1; }
            c.slots[s] = -3;
            c.table[e] = -2;
        }
        st.swaps += b.moving.len() as u64;
        if t.n > 0 { self.main.launch(self.k.d_table, (1, 1), 32, &t); }
        b.at = Swap::Retired(launched);
    }
    /// Copies in RAM that nobody can ask for any more, now that `seen` passes are over, make room for others.
    fn left(&mut self, seen: u64) {
        while self.leaving.front().is_some_and(|x| x.0 <= seen) { let (_, e) = self.leaving.pop_front().unwrap(); self.m.store.release(e); self.m.store.pin(e, false); }
    }
    /// These experts are in their slots now: from the next pass on the GPU uses them.
    fn publish(&self, new: &[(usize, usize)]) {
        let mut g = self.svc.cache.lock().unwrap();
        for part in new.chunks(32) {
            let mut t = Table { table: self.table, n: part.len() as u32, pad: 0, idx: [0; 32], val: [0; 32] };
            for (i, &(e, s)) in part.iter().enumerate() {
                g.0.slots[s] = e as i32;
                g.0.table[e] = s as i32;
                (t.idx[i], t.val[i]) = (e as u32, self.sizes.number(s));
            }
            self.main.launch(self.k.d_table, (1, 1), 32, &t);
        }
    }
    /// `launched` passes may still take the ones that are in now for missing and ask the CPU.
    fn arrived(&mut self, b: Moves, launched: u64) {
        self.publish(&b.moving);
        let g = self.svc.cache.lock().unwrap();
        for (e, s) in b.moving {
            // the SSD has no copy of the draft head's experts
            if g.0.lone.contains(&s) || self.m.store.on_ssd && e < MOE * EXPERTS { self.leaving.push_back((launched, e)); } else { self.m.store.pin(e, false); }
        }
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
        let (mut vram, mut ram, mut both, mut ssd) = (0, 0, 0, 0);
        let g = self.svc.cache.lock().unwrap();
        for e in 0..m.all() {
            let (s, has) = (g.0.table[e], m.store.has(e));
            if s >= 0 {
                if g.0.slots[s as usize] != e as i32 { return Err(format!("expert {e} and slot {s} disagree")); }
                self.copy.copy_d2h(bin, self.slot(s as usize), n.min(self.place(e)));
                self.copy.sync();
                if !m.store.right(e, unsafe { std::slice::from_raw_parts(bin, m.size(e)) }) { return Err(format!("expert {e} has other bytes in VRAM slot {s}")); }
                vram += 1;
            }
            if has {
                if !m.store.right(e, unsafe { std::slice::from_raw_parts(m.expert(e), m.size(e)) }) { return Err(format!("expert {e} has other bytes in RAM")); }
                ram += 1;
            }
            if s < 0 && !has { if m.store.on_ssd { ssd += 1; continue; } return Err(format!("expert {e} is nowhere")); }
            if !m.store.on_ssd && s >= 0 && !has != g.0.lone.contains(&(s as usize)) { return Err(format!("expert {e} in slot {s}: a copy in RAM is {has}")); }
            both += (s >= 0 && has) as usize;
        }
        hip::host_free(bin);
        Ok(format!("all {} experts have the bytes of the file: {vram} in VRAM, {ram} in RAM, {both} of them in both, {ssd} on the SSD only; {} of {} of the draft head in VRAM", m.all(), g.0.table[MOE * EXPERTS..].iter().filter(|&&s| s >= 0).count(), g.0.table.len() - MOE * EXPERTS))
    }

    // ------------------------------------------------------------ draft head
    /// Lists the pairs of the last pass for the draft head: each processed token's hidden state and the token after it.
    fn new_pairs(&self, input: u32) -> usize {
        let c = self.last_n;
        unsafe {
            let ids = self.h_ids.add(self.ids_at);
            for i in 1..c { *ids.add(i - 1) = word(self.tokens[self.tokens.len() - c + i]); }
            *ids.add(c - 1) = input;
        }
        c
    }
    fn draft_limit(&self) -> usize {
        self.opt.guess.min(if self.opt.dflash { VT - 1 } else { DRAFTS })
    }
    #[allow(dead_code)]
    fn pair_ids(&self) -> Ptr { p(self.h_ids) + (self.ids_at * 4) as Ptr }
    fn guess_at(&self, i: usize) -> *mut u32 { unsafe { (self.outs as *mut u32).add(1024 + i * 16) } }
    // ------------------------------------------------------------ decode
    /// Most tokens in one pass: one state is the one before it.
    fn widest(&self) -> usize { self.states - 1 }
    /// Queues one pass over `n` consecutive tokens (1 to `widest`), whose ids are at `ids` (GPU or page-locked memory), from
    /// position `pos` on. The weights are read once for all of them. With `sample`, draws the successor of every token.
    fn pass(&mut self, ids: Ptr, pos: usize, n: usize, sample: Option<(&Sampling, &[f32])>, want_logits: bool) {
        let (m, s, sc, step) = (self.m.clone(), self.main, &self.sc, self.step);
        self.svc.target.store(seq_of(self.step + 1, 0), Release); // the GPU may start before all is queued, and then needs answers
        self.graph(ids, pos, n, None);
        let lg = if self.packed.is_empty() { self.logits_at(step, n, 0) } else { sc.vocab };
        if want_logits || sample.is_some() { self.gemv(&m.head, sc.xa, lg, n); }
        if let Some((sp, us)) = sample { self.draw(lg, step, 0, n, sp, us); }
        self.ring = (self.ring + n) % self.states;
        (self.last_h, self.last_n) = (self.for_draft(), n);
        self.step += 1;
        s.record(self.ev[(step % 8) as usize]); // hands the pass to the GPU
        self.near_over();
    }
    /// Queues the draw of a token from each of the `n` rows of logits at `lg`, one after another in memory: rows `r` and on of the pass.
    fn draw(&self, lg: Ptr, step: u64, r: usize, n: usize, sp: &Sampling, us: &[f32]) {
        let (k, s, sc, tn) = (self.k, self.main, &self.sc, n as u32);
        let list = sc.list + (r * 2048 * 4) as Ptr;
        let mode = draw_mode(sp);
        let a = SampleA {
            logits: lg, red: sc.red + (r * 2048) as Ptr, list, token: sc.token + (r * 4) as Ptr, out: p(self.out_at(step, r) as *mut Out), seq: step as u32 + 1, mode,
            top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p, u: std::array::from_fn(|t| us.get(t).copied().unwrap_or(0.0)),
        };
        let most = self.adjust[r..r + n].iter().copied().max().unwrap_or(0);
        if most > 0 { s.launch(k.s_adjust, (groups(most, 64), tn), 64, &Adjust { logits: lg, list: p(self.h_adjust) + (r * PENALIZED * 8) as Ptr, n: std::array::from_fn(|t| self.adjust.get(r + t).map_or(0, |&x| x as i32)), rep: sp.penalty.repeat }); }
        s.launch(k.s_max, (64, tn), 256, &a);
        match mode {
            0 => { s.launch(k.s_sum, (64, tn), 256, &a); self.top(lg, list, LOGITS, LOGITS, 0, n); }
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
                self.draw(lg, 0, 0, VT, &sp, &us);
                self.main.sync();
                for t in 0..VT { all[0].push(read(self, t)); }
                for t in 0..VT { self.draw(lg + (t * LOGITS * 4) as Ptr, 0, 0, 1, &sp, &us[t..t + 1]); self.main.sync(); all[1].push(read(self, 0)); }
            }
            if all[0] != all[1] { return Err(format!("{name}: a row alone draws another token")); }
            let kinds: std::collections::HashSet<u32> = all[0].iter().map(|x| x.0).collect();
            let us = [0.5; VT];
            let time = |n: usize, times: usize| { let t = Instant::now(); for _ in 0..200 { for i in 0..times { self.draw(lg + (i * LOGITS * 4) as Ptr, 0, 0, n, &sp, &us[..n]); } } self.main.sync(); t.elapsed().as_secs_f64() * 5e3 };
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
        self.drive_answers();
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
    fn generate_until(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>,
                      f: &mut dyn FnMut(u32) -> bool, active: Option<&std::sync::atomic::AtomicUsize>) -> bool {
        let mut w = Writing::new(first, max, sp);
        if let Some(repeats) = self.continuation.take() {
            w.repeats = repeats;
            w.begun = true;
        }
        let yielded = self.go_on(&mut w, usize::MAX, rules, f, active);
        // A verified pass is complete before another slot can take its turn.
        if self.opt.parallel > 1 { self.continuation = Some(w.repeats); }
        yielded
    }
    /// Goes on with an answer for up to `most` tokens, or until `pause` is set. It can be continued afterwards unless it is over: the last
    /// token is drawn, but not processed.
    fn go_on(&mut self, w: &mut Writing, most: usize, mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool,
             active: Option<&std::sync::atomic::AtomicUsize>) -> bool {
        let sp = &w.sp.clone();
        let (again, uniform) = (|pos: usize| uniform(sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C, pos), |pos: usize| uniform(sp.seed, pos));
        let first = w.input;
        let full = w.left.min(self.limit().saturating_sub(self.tokens.len() + VT));
        let mut max = full.min(most);
        let end = |e: &Engine| e.tokens.len() + VT >= e.max_ctx();
        if max == 0 { w.over = w.left == 0 || end(self); return false; }
        let mut stopped = false;
        let f = &mut |t: u32| { let go = f(t); stopped = !go; go };
        let (stamped, host0) = (self.svc.cache.lock().unwrap().1.passes, Instant::now());
        let lead = self.lead.take();
        self.adjust = [0; VT];
        let mut repeats = if w.begun { w.repeats.take() } else { self.new_repeats(sp, lead, first) };
        if repeats.is_some() && self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(VT * PENALIZED * 8, true) as _; }
        let most = if self.opt.guess == 0 { 0 } else { self.opt.copy.clamp(self.draft_limit(), self.widest() - 1) };
        if most > 0 && !w.begun { self.look.start(&self.tokens, lead.unwrap_or(first)); if lead.is_some() { self.look.push(first); } }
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
            if self.pause.as_ref().is_some_and(|p| p.load(Relaxed)) { max = max.min(got + ahead.max(1)); } // whoever waits gets a turn after this pass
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
                        let luck = draft_draws(sp, self.tokens.len());
                        let (ids, g) = self.draft(input, room.min(self.draft_limit()), luck);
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
                    let ms = (t0.elapsed().as_secs_f32() * 1000.0).min(SLOW);
                    self.pace[1].0 += 0.03 * (used as f32 - self.pace[1].0);
                    self.pace[1].1 += 0.03 * (ms - self.pace[1].1);
                    if self.pace[1].1 / self.pace[1].0 > self.pace[0].1 * 1.02 { self.rest = 60; self.pace[1] = PACE[1]; } // slower than without
                    self.last_n = used;
                    { let mut g = self.svc.cache.lock().unwrap(); g.1.passes += 1; g.1.guesses += guess.len() as u64; g.1.right += used as u64 - 1;
                        for i in 0..if self.m.all() > MOE * EXPERTS { drafted } else { 0 } { let ids = unsafe { std::ptr::read_volatile(&(*(self.mails as *const u8).add((MOE * VT + i) * MAIL).cast::<Mail>()).ids) }; for e in ids { g.0.heat[MOE * EXPERTS + e as usize % EXPERTS] += DRAFT_WORTH / self.opt.memory; } } }
                    self.ring = (self.ring + self.states - (n - used)) % self.states;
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
                self.ring = (self.ring + self.states - ahead) % self.states;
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
                if ahead > 0 || self.step_by_step() { self.pace[0].1 += 0.03 * (now.min(SLOW) - self.pace[0].1); }
                self.rest = self.rest.saturating_sub(1);
                hold = max > got + 1 && (self.look.promising() || (m_draft && self.rest == 0));
            }
            if !f(input) || got >= max {
                self.main.sync();
                // If the stop token was already processed by the run-ahead, keep that state: the next turn starts after it.
                let keep = (ahead > 0) as usize;
                if keep > 0 { self.tokens.push(input); }
                if ahead > keep { self.last_n = 0; } // the hidden state at hand belongs to a dropped token
                self.ring = (self.ring + self.states - (ahead - keep)) % self.states;
                break;
            }
        }
        self.wait_service();
        self.main.sync();
        if stamps().is_some() { println!("{} passes", self.svc.cache.lock().unwrap().1.passes - stamped); self.report_stamps(got, host0.elapsed().as_secs_f64()); }
        self.finish_swap();
        self.service(false);
        (w.input, w.repeats, w.begun) = (input, repeats, true);
        w.left = w.left.saturating_sub(got);
        w.over = stopped || w.left == 0 || end(self);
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
    fn wait_service(&self) { spin(|| self.svc.done.load(Acquire) == self.svc.target.load(Acquire)); self.drive_answers(); }
    /// Rather no answer than a wrong one.
    fn drive_answers(&self) { if self.svc.lost.load(Acquire) { panic!("the drive with the model file did not deliver an expert in time: is it still there, or very busy?"); } }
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
    pub fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>) {
        self.feed_rows(ids, n, logits, false);
    }

    /// Short, unbatched prompt suffixes can use a few target passes. In
    /// this case all IDs fit in the host buffer at once. Hand each row to
    /// MTP with its successor before the next pass reuses the hidden states.
    fn feed_rows(&mut self, ids: &[u32], n: usize, mut logits: Option<&mut dyn FnMut(&[f32])>, prompt: bool) {
        debug_assert!(!prompt || ids.len() <= 16 * n);
        self.finish_swap();
        self.service(true);
        for c in ids.chunks(16 * n) {
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), self.h_ids, c.len()) };
            for (i, g) in c.chunks(n).enumerate() {
                self.fit_kv(self.tokens.len() + g.len());
                let step = self.step;
                self.now(g);
                let at = p(self.h_ids) + (i * n * 4) as Ptr;
                self.pass(at, self.tokens.len(), g.len(), None, logits.is_some());
                if prompt && (i + 1) * n < c.len() {
                    if let Some(d) = &self.m.draft {
                        self.draft_in(d, at + 4, self.last_h, g.len(), self.pairs);
                        self.pairs += g.len();
                    }
                }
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
        let live: Vec<i32> = { let g = self.svc.cache.lock().unwrap(); (0..g.0.slots.len()).filter(|&s| g.0.slots[s] >= 0).map(|s| self.sizes.number(s)).collect() };
        let t: Vec<i32> = (0..ALL).map(|e| live[e % live.len()]).collect();
        for n in 1..=self.widest() {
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
        let per = maths::layer1_parts(self.opt.threads);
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
            // how many experts of the next layer the processor's caches are filled with while the GPU calculates attention: two thirds of them at most
            let warm = if HINT > 0 { WARM.min(cpu::cache_bytes(pool.two).map_or(4, |c| c * 2 / 3 / m.store.sizes.mean().max(1))) } else { 0 };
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
                    let pieces = maths::PIECES;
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
                    // those the SSD has to deliver come last: the others are calculated meanwhile
                    let mut late = 0;
                    if m.store.on_ssd {
                        let (mut a, mut b) = (0, nu);
                        while a < b { if m.store.has(of[a].0) { a += 1; } else { b -= 1; of.swap(a, b); } }
                        late = nu - a;
                        if late > 0 {
                            let g = svc.cache.lock().unwrap();
                            let need: Vec<usize> = of[a..nu].iter().map(|o| o.0).collect();
                            read_in(&g.0, &m.store, &svc.fetch, &need, true, &|e| of[..a].iter().any(|b| b.0 == e));
                        }
                    }
                    let (cold, lat, of) = (&cold, &lat, &of);
                    // While the others calculate, one thread starts to read what the next layer will probably need from the SSD. The
                    // whole team waits for it, so nothing that it is reading can lose its place.
                    let now = |e: usize| of[..nu].iter().any(|o| o.0 == e);
                    let look = || { look_ahead(&svc, &m.store, mails, mi, want, batch, &now) };
                    let ahead = HINT > 0 && m.store.on_ssd && mi + 1 < MOE;
                    if ahead && late == nu { look(); }
                    for (from, nu, wait) in [(0, nu - late, false), (nu - late, late, true)] {
                    if nu == 0 { continue; }
                    let of = &of[from..from + nu];
                    if wait {
                        let t = Instant::now();
                        while of.iter().any(|o| !m.store.has(o.0)) { if svc.lost.load(Relaxed) || t.elapsed() > crate::fetch::PATIENCE || svc.fetch.bad.load(Acquire) { svc.lost.store(true, Release); break; } std::hint::spin_loop(); }
                        st.ssd += nu as u64;
                        st.ssd_us += t.elapsed().as_micros() as u64;
                        if svc.lost.load(Acquire) { break; }
                    }
                    // One job for both layers: where an expert's first is done its second can begin, while others are still at their first.
                    #[repr(align(64))] struct Did(AtomicU32);
                    let did: [Did; VT * KX] = std::array::from_fn(|_| Did(AtomicU32::new(0)));
                    let extra = if ahead && !wait { (nu * per).min(32) } else { usize::MAX };
                    let taken = [Did(AtomicU32::new(0)), Did(AtomicU32::new(0))];
                    let by_side = HINT > 0 && pool.two;
                    pool.run(nu * (per + pieces) + (extra < usize::MAX) as usize, &|j| unsafe {
                        if j == extra { look(); return; }
                        let mut j = j - (j > extra) as usize;
                        if by_side {
                            // the threads of one cache take every other part, in the order of all, and what the others left at the end
                            let n = nu * (per + pieces);
                            let mine = cpu::side() & 1;
                            let i = taken[mine].0.fetch_add(1, Relaxed) as usize * 2 + mine;
                            j = if i < n { i } else { taken[mine ^ 1].0.fetch_add(1, Relaxed) as usize * 2 + (mine ^ 1) };
                        }
                        if j < nu * per {
                            let (u, q) = part_of(j, nu, per);
                            let o = &of[u];
                            let (mut x, mut y) = ([std::ptr::null(); VT], [std::ptr::null_mut(); VT]);
                            for (i, &e) in o.1[..o.2].iter().enumerate() { (x[i], y[i]) = (lat[cold[e].2].as_ptr(), (ip as *mut f32).add(e * XM)); }
                            maths::first(m.weights(o.0), &x[..o.2], q * XM / per, (q + 1) * XM / per, &y[..o.2]);
                            did[u].0.fetch_add(1, Release);
                            return;
                        }
                        let j = j - nu * per;
                        let (u, q) = part_of(j, nu, pieces);
                        while did[u].0.load(Acquire) < per as u32 { std::hint::spin_loop(); }
                        let o = &of[u];
                        let (mut x, mut y) = ([std::ptr::null(); VT], [std::ptr::null_mut(); VT]);
                        for (i, &e) in o.1[..o.2].iter().enumerate() { (x[i], y[i]) = ((ip as *const f32).add(e * XM), (pp as *mut f32).add(e * XO)); }
                        maths::second(m.weights(o.0), &x[..o.2], q, &y[..o.2]);
                    });
                    }
                    for t in 0..batch {
                        let mut sum = [0f32; XO];
                        for e in 0..nc { if cold[e].2 == t { unsafe { cpu::axpy(cold[e].1, part.as_ptr().add(e * XO), sum.as_mut_ptr(), XO) }; } }
                        unsafe { std::ptr::copy_nonoverlapping(sum.as_ptr(), (replies + (mi * VT + t) * XO * 4) as *mut f32, XO); }
                    }
                    unsafe { (*((flags + mi * 64) as *const AtomicU32)).store(want, Release); }
                    st.cpu_us += t0.elapsed().as_micros() as u64;
                }
                else if HINT > 0 && m.store.on_ssd && mi + 1 < MOE { look_ahead(&svc, &m.store, mails, mi, want, batch, &|_| false); }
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
                    c.pass += 1;
                    for &e in &used { c.heat[e as usize] += 1.0 - decay; c.last[e as usize] = c.pass; }
                    if let Some(hist) = &mut c.calibrating {
                        for &e in &used { hist[e as usize] += 1; }
                    }
                    s.lookups += st.lookups; s.cold += st.cold; s.reads += st.reads; s.cpu_us += st.cpu_us; s.ssd += st.ssd; s.ssd_us += st.ssd_us;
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
                // Until the next letter comes the RAM has nothing to do: the experts that will probably be in it come into the caches.
                if HINT > 0 && mi + 1 < MOE && warm > 0 {
                    let (all, n) = likely(mails, mi, want, batch, &|_, v| v > NEARLY);
                    let mut list = [(0usize, 0usize); WARM];
                    let mut k = 0;
                    if let Ok(g) = svc.cache.try_lock() { for x in &all[..n] { if k < warm && g.0.table[x.1] == -1 { if let Some(p) = m.store.seat(x.1) { list[k] = (x.1, p as usize); k += 1; } } } }
                    let next = unsafe { &*((mails + (mi + 1) * VT * MAIL) as *const Mail) };
                    let (each, taken) = (maths::PARTS + maths::PIECES, [AtomicU32::new(0), AtomicU32::new(0)]);
                    let two = pool.two;
                    let (list, m) = (&list, &m);
                    pool.run(k * each, &|mut j| {
                        if (next.seq.load(Acquire).wrapping_sub(want + 1) as i32) >= 0 { return; }
                        if two {
                            let mine = cpu::side() & 1;
                            j = taken[mine].fetch_add(1, Relaxed) as usize * 2 + mine;
                            if j >= k * each { return; } // what the other cache has is of no use here
                        }
                        let (e, p) = list[j / each];
                        touch(m, e, p, j % each);
                    });
                }            }
        }).unwrap();
    }

    // ------------------------------------------------------------ several chats at once (--slots)
    /// The present chat's things go from the engine's fields to its entry, or back.
    fn exchange(&mut self) {
        use std::mem::swap;
        let c = &mut self.chats[self.cur];
        swap(&mut self.tokens, &mut c.tokens);
        swap(&mut self.marks, &mut c.marks);
        swap(&mut self.state[self.ring], &mut c.state);
        if ONE_STATE { self.state = [self.state[self.ring]; RING]; }
        swap(&mut self.look, &mut c.look);
        (swap(&mut self.last_h, &mut c.last_h), swap(&mut self.last_n, &mut c.last_n), swap(&mut self.pairs, &mut c.pairs));
        (swap(&mut self.lead, &mut c.lead), swap(&mut self.passing, &mut c.passing), swap(&mut self.splits, &mut c.splits));
        (swap(&mut self.pictures, &mut c.pictures), swap(&mut self.placed, &mut c.placed), swap(&mut self.cancel, &mut c.cancel));
        self.kv_end = c.kv_end;
        let mut own = std::mem::take(&mut c.own);
        self.swap_own(&mut own);
        self.chats[self.cur].own = own;
    }
    /// Puts what the draft head has yet to see of a chat where no other chat's pass overwrites it. The chat is in its entry.
    fn keep_shown(&mut self, i: usize) {
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        let c = &mut self.chats[i];
        if SHOWN == 0 { c.last_n = 0; }
        if c.last_n == 0 || c.last_h == c.shown { return; }
        self.main.launch(self.k.d_copy, (groups(c.last_n * SHOWN, 4096), 1), 256, &Cp { dst: c.shown, src: c.last_h });
        c.last_h = c.shown;
    }
    /// Makes a chat the present one. No pass may be on its way.
    fn select_chat(&mut self, i: usize) {
        if i == self.cur { return; }
        self.exchange();
        self.keep_shown(self.cur);
        self.cur = i;
        self.exchange();
    }
    fn chat(&self, i: usize) -> (&[u32], &[Checkpoint]) { if i == self.cur { (&self.tokens, &self.marks) } else { (&self.chats[i].tokens, &self.chats[i].marks) } }
    fn blocks_for(tokens: usize) -> usize { (tokens + AMPLE).div_ceil(KV_POS) }
    /// Blocks of context that a busy chat needs for its next steps, or has.
    fn wants(&self, i: usize, cap: usize) -> usize { let c = &self.chats[i]; Self::blocks_for(self.chat(i).0.len()).max(c.goal).max(c.held).min(cap) }

    /// See run.rs.
    fn seat(&mut self, ids: &[u32], pictures: &[(usize, Arc<Picture>)], busy: &[usize]) -> Option<(usize, bool)> {
        let cap = self.fits() / KV_POS;
        // a chat that comes back from RAM may be a third longer than the part of it that is used
        let longer = self.parked.iter().any(|p| p.tokens.len() > ids.len());
        let need = Self::blocks_for(if longer { ids.len() / 3 * 4 } else { ids.len() }) + pictures.iter().map(|x| Eyes::room(&x.1)).max().unwrap_or(0).div_ceil(self.kvb);
        if !busy.is_empty() && busy.iter().map(|&i| self.wants(i, cap)).sum::<usize>() + need > cap { return None; }
        let free: Vec<usize> = (0..self.chats.len()).filter(|i| !busy.contains(i)).collect();
        let kept = |e: &Engine, i: usize| { let (t, m) = e.chat(i); if t.is_empty() { 0 } else { Self::keeps(t, m.iter().map(|m| m.pos), ids) } };
        // the slot whose chat goes on here, or an empty one, or the one that has been idle longest
        let on = free.iter().copied().filter(|&i| { let k = kept(self, i); k > 0 && k >= self.chat(i).0.len() / 4 * 3 }).max_by_key(|&i| kept(self, i));
        let i = on.or_else(|| free.iter().copied().find(|&i| self.chat(i).0.is_empty())).or_else(|| free.iter().copied().min_by_key(|&i| self.chats[i].used))?;
        self.select_chat(i);
        if on.is_none() && !self.tokens.is_empty() { self.empty(i); }
        self.chats[i].goal = need.min(cap);
        self.settle_chats(&[busy, &[i]].concat());
        self.select_chat(i);
        let back = self.switch_to(ids);
        // another chat may begin the same way: agents often share their first thousands of tokens
        let here = kept(self, i);
        let other = (0..self.chats.len()).filter(|&j| j != i && self.chats[j].away.is_none()).filter_map(|j| {
            let (t, m) = self.chat(j);
            let same = t.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1);
            m.iter().rposition(|m| m.pos <= same).map(|k| (m[k].pos, j, k))
        }).max();
        if let Some((pos, j, k)) = other { if pos > here + 1024 { self.branch_off(pos, j, k); } }
        Some((i, back))
    }
    /// The present chat becomes a copy of chat `j` up to its checkpoint `k`, at `pos`.
    fn branch_off(&mut self, pos: usize, j: usize, k: usize) {
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        self.reset();
        self.room(pos + 1, 0);
        for b in 1..=pos.div_ceil(KV_POS) {
            let at = (b * self.kvb) as Ptr;
            self.main.launch(self.k.d_copy, (groups(self.kvb, 4096), 1), 256, &Cp { dst: self.kv_end - at, src: self.chats[j].kv_end - at });
        }
        self.main.copy_h2d(self.state[self.ring], self.chats[j].marks[k].buf(), STATE);
        self.main.sync();
        self.tokens = self.chats[j].tokens[..pos].to_vec();
        self.restored();
        self.mark(true);
    }
    /// The chat in slot `i` goes to RAM if there is room for it, and its slot is empty.
    fn empty(&mut self, i: usize) {
        self.select_chat(i);
        if self.tokens.len() >= 2048 { self.set_aside(); }
        self.reset();
        self.hold(0, 0);
    }
    /// See run.rs.
    fn settle_chats(&mut self, busy: &[usize]) -> Vec<usize> {
        let cap = self.fits() / KV_POS;
        let (mut stay, mut sum) = (vec![], 0);
        for &i in busy {
            let b = self.wants(i, cap).max(self.chats[i].away.as_ref().map_or(0, |v| v.len() / self.kvb));
            if !stay.is_empty() && sum + b > cap { break; }
            sum += b;
            stay.push(i);
        }
        for &i in busy { if !stay.contains(&i) && self.chats[i].held > 0 { self.shelve(i); } }
        let mut idle: Vec<usize> = (0..self.chats.len()).filter(|i| !busy.contains(i) && self.chats[*i].held > 0).collect();
        idle.sort_by_key(|&i| self.chats[i].used);
        for i in idle.clone() {
            let all: usize = idle.iter().map(|&i| self.chats[i].held).sum();
            let long = self.chats[i].used.elapsed().as_secs() >= IDLE && self.chats[i].held > 1 && self.chats[i].held * self.kvb + 4 * STATE <= self.opt.park;
            if sum + all > cap || long && !busy.is_empty() { self.empty(i); }
        }
        for &i in &stay { if self.chats[i].away.is_some() { self.unshelve(i); } }
        stay
    }
    /// Takes the context of a chat out of VRAM, in the middle of its answer. Everything else it has stays where it is.
    fn shelve(&mut self, i: usize) {
        self.select_chat(i);
        self.main.sync();
        let n = self.chats[i].held * self.kvb;
        while !self.parked.is_empty() && self.parked.iter().map(|p| p.bytes()).sum::<usize>() + n > self.opt.park {
            let old = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used).unwrap();
            self.parked.remove(old);
        }
        self.chats[i].away = Some(grab(self.main, self.kv_end - n as Ptr, n));
        self.hold(0, 0);
    }
    fn unshelve(&mut self, i: usize) {
        self.select_chat(i);
        let v = self.chats[i].away.take().unwrap();
        self.hold(v.len() / self.kvb, 0);
        self.main.copy_h2d(self.kv_end - v.len() as Ptr, v.as_ptr(), v.len());
        self.main.sync();
    }
    /// Goes on with one answer for up to `most` tokens.
    fn alone(&mut self, pen: &mut Pen, most: usize) {
        self.select_chat(pen.slot);
        let mut w = self.chats[pen.slot].answer.take().expect("begin comes first");
        let before = self.stats();
        self.go_on(&mut w, most, pen.rules.as_deref_mut(), pen.f, None);
        let (s, t) = (self.stats(), &mut w.told);
        (t.passes, t.guesses, t.right) = (t.passes + s.passes - before.passes, t.guesses + s.guesses - before.guesses, t.right + s.right - before.right);
        (t.lookups, t.cold) = (t.lookups + s.lookups - before.lookups, t.cold + s.cold - before.cold);
        pen.over = w.over;
        self.chats[pen.slot].answer = Some(w);
    }
    /// See run.rs.
    fn write(&mut self, pens: &mut [Pen]) {
        if let [one] = pens { return self.alone(one, usize::MAX); }
        for p in pens.iter_mut() { if self.chats[p.slot].answer.as_ref().is_some_and(|w| !w.begun) { self.alone(p, 1); } }
        if pens.iter().any(|p| p.over) { return; }
        if !self.shares() { for p in pens { self.alone(p, TURN); } return; }
        let most = self.widest().min(CROWD);
        if pens.len() <= most { return self.together(pens, usize::MAX); }
        // a full pass is the best use of the time: those who wrote longest ago go next
        pens.sort_by_key(|p| self.chats[p.slot].wrote);
        self.clock += 1;
        for p in &pens[..most] { self.chats[p.slot].wrote = self.clock; }
        self.together(&mut pens[..most], TURN);
    }
    /// What the present chat probably goes on with: tokens, the draft head's confidence if they are its, and the guess from the text.
    /// `way`: see Pays.
    fn guesses(&mut self, input: u32, room: usize, sp: &Sampling, way: usize) -> (Vec<u32>, Vec<f32>, Vec<u32>) {
        if self.opt.guess == 0 { return Default::default(); }
        let m_draft = self.m.draft.is_some();
        let text = self.look.guess(room);
        if !text.is_empty() && room > 0 && self.look.rate[self.look.class] > if m_draft { 0.8 } else { 0.4 } {
            if m_draft { self.draft_catch_up(input); }
            return (text.clone(), vec![], text);
        }
        if !m_draft || self.last_n == 0 || room == 0 || way == 0 { return (vec![], vec![], text); }
        let (luck, at) = (if draw_mode(sp) == 2 { 1.0 / sp.temp } else { 0.0 }, self.tokens.len());
        let (_, mut g) = self.draft(input, room.min(self.opt.guess).min(DRAFTS), (luck, std::array::from_fn(|i| uniform(sp.seed, at + i))));
        if way == 1 { let sure = (0..g.len()).take_while(|&i| self.trust[i][bin(g[i].1)] >= SURE).count(); g.truncate(sure); }
        if self.m.all() > MOE * EXPERTS {
            let mut c = self.svc.cache.lock().unwrap();
            for i in 0..g.len() { for e in unsafe { std::ptr::read_volatile(&(*(self.mails as *const u8).add((MOE * VT + i) * MAIL).cast::<Mail>()).ids) } { c.0.heat[MOE * EXPERTS + e as usize % EXPERTS] += DRAFT_WORTH / self.opt.memory; } }
        }
        (g.iter().map(|x| x.0).collect(), g.iter().map(|x| x.1).collect(), text)
    }
    /// Passes that serve all these chats at once, up to `most` of them. Each chat has its token and guesses in rows of its own; the
    /// weights are read once for all. What a chat gets is what it would get alone.
    fn together(&mut self, pens: &mut [Pen], most: usize) {
        let who: Vec<usize> = pens.iter().map(|p| p.slot).collect();
        for (p, &i) in pens.iter_mut().zip(&who) {
            self.select_chat(i);
            let len = self.tokens.len();
            if len + VT >= self.max_ctx() { p.over = true; return; }
            if len + VT >= self.limit() { return; } // `settle` decides who gives way
            let next = (len + AMPLE).min(self.limit());
            self.fit_kv(next);
        }
        self.exchange(); // from here on every chat is in its entry
        self.main.sync();
        for &i in &who { self.keep_shown(i); }
        let mut work: Vec<Writing> = who.iter().map(|&i| self.chats[i].answer.take().unwrap()).collect();
        if work.iter().any(|w| w.repeats.is_some()) && self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(VT * PENALIZED * 8, true) as _; }
        let free: Vec<usize> = (0..self.states).filter(|&i| i != self.ring).collect();
        let (m, n_chats) = (self.m.clone(), who.len());
        self.service(true);
        let (mut sent, mut seen) = (0u64, 0u64);
        let mut over = false;
        for turn in 0..most {
            if over || who.iter().any(|&i| self.chats[i].tokens.len() + VT > self.chats[i].held * KV_POS) || turn > 0 && self.pause.as_ref().is_some_and(|p| p.load(Relaxed)) { break; }
            #[cfg(target_os = "linux")]
            if let Some(pacer) = &mut self.hotspot { pacer.tick(self.main); }
            // the rows: each chat's token and its guesses
            let (began, way) = (Instant::now(), self.pays[n_chats].next());
            let mut news = 0;
            let spare = self.widest() - n_chats;
            let mut rows = Rows { n: 0, first: vec![0], from: vec![], to: std::array::from_fn(|r| free.get(r).map_or(0, |&f| self.state[f])), kv: [0; VT], pos: [0; VT], past: [0; VT], shift: [0; VT] };
            let mut said = vec![];
            self.now(&[]);
            for j in 0..n_chats {
                let (i, w) = (who[j], &work[j]);
                let room = (spare / n_chats + ((j + turn) % n_chats < spare % n_chats) as usize).min(w.left - 1);
                (self.cur, self.ids_at) = (i, 16 + j * VT);
                self.exchange();
                let g = self.guesses(w.input, room, &w.sp, way);
                self.now_too(&[&[w.input], &g.0[..]].concat());
                self.exchange();
                let (c, r0) = (&self.chats[i], rows.n);
                for (t, &id) in std::iter::once(&w.input).chain(&g.0).enumerate() {
                    unsafe { *self.h_ids.add(8 + r0 + t) = id; }
                    (rows.kv[r0 + t], rows.pos[r0 + t], rows.past[r0 + t], rows.shift[r0 + t]) = (c.kv_end, c.tokens.len() + t, self.past(&c.own), c.placed.2);
                }
                rows.n += 1 + g.0.len();
                rows.first.push(rows.n);
                rows.from.push(c.state);
                said.push(g);
            }
            self.ids_at = 0;
            self.adjust = [0; VT];
            for (j, w) in work.iter_mut().enumerate() { if let Some(r) = &mut w.repeats {
                for t in 0..=said[j].0.len() {
                    if t > 0 { r.push(said[j].0[t - 1]); }
                    let row = rows.first[j] + t;
                    self.adjust[row] = r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add(row * PENALIZED), PENALIZED) });
                }
                for _ in &said[j].0 { r.pop(); }
            } }
            // the pass
            let step = self.step;
            self.svc.target.store(seq_of(step + 1, 0), Release);
            self.eager = true;
            self.graph(p(self.h_ids) + 32, 0, rows.n, Some(&rows));
            self.eager = false;
            let lg = self.logits_at(step, rows.n, 0);
            self.gemv(&m.head, self.sc.xa, lg, rows.n);
            let mut j = 0;
            while j < n_chats {
                // chats with the same settings share the launches
                let (sp, j0) = (work[j].sp, j);
                while j < n_chats && same_draw(&work[j].sp, &sp) { j += 1; }
                let (r0, r1) = (rows.first[j0], rows.first[j]);
                let us: Vec<f32> = (j0..j).flat_map(|j| (rows.first[j]..rows.first[j + 1]).map(|r| uniform(work[j].sp.seed, rows.pos[r])).collect::<Vec<_>>()).collect();
                self.draw(lg + (r0 * LOGITS * 4) as Ptr, step, r0, r1 - r0, &sp, &us);
            }
            self.step += 1;
            self.main.record(self.ev[(step % 8) as usize]);
            sent += 1;
            let before = self.stats();
            self.swap_in(sent, seen, true);
            // what came of it. All rows are looked at before the draft head writes over the logits.
            for (j, pen) in pens.iter_mut().enumerate() {
                let (i, w, (guess, sure, text)) = (who[j], &mut work[j], &said[j]);
                let at = self.chats[i].tokens.len() + 1;
                let (mut used, r0, n) = (0, rows.first[j], 1 + guess.len());
                for t in 0..n {
                    let (row, pos) = (r0 + t, rows.pos[r0 + t]);
                    let drawn = self.drawn(step, row);
                    let tok = match drawn { Some(x) if pen.rules.as_mut().is_none_or(|r| r.allows(x)) => x, _ => self.redraw(self.logits_at(step, rows.n, row), &w.sp, pen.rules.as_deref_mut(), uniform(if drawn.is_some() { w.sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C } else { w.sp.seed }, pos)) };
                    if let Some(r) = &mut pen.rules { r.take(tok); }
                    if let Some(r) = &mut w.repeats { r.push(tok); }
                    let c = &mut self.chats[i];
                    c.tokens.push(w.input);
                    c.look.push(tok);
                    used += 1;
                    w.input = tok;
                    w.left -= 1;
                    let right = t + 1 < n && guess[t] == tok;
                    let stop = !(pen.f)(tok) || w.left == 0;
                    if stop { w.over = true; }
                    if stop && right { c.tokens.push(tok); used += 1; } // already processed: keep that state
                    if stop || !right { break; }
                }
                news += used;
                let at_draft = self.for_draft();
                let c = &mut self.chats[i];
                std::mem::swap(&mut self.state[free[r0 + used - 1]], &mut c.state);
                (c.last_h, c.last_n) = (at_draft + (r0 * SHOWN) as Ptr, used);
                for i in 0..sure.len().min(used) { let r = &mut self.trust[i][bin(sure[i])]; *r += 0.03 * ((i + 1 < used) as u32 as f32 - *r); }
                let news: Vec<u32> = c.tokens[at.min(c.tokens.len())..].iter().copied().chain(std::iter::once(w.input)).collect();
                c.look.learn(text, &news);
                w.over |= c.tokens.len() + VT >= self.max_ctx();
                (w.told.passes, w.told.guesses, w.told.right) = (w.told.passes + 1, w.told.guesses + guess.len() as u64, w.told.right + used as u64 - 1);
                { let mut g = self.svc.cache.lock().unwrap(); g.1.guesses += guess.len() as u64; g.1.right += used as u64 - 1; }
                pen.over = w.over;
                over |= w.over;
            }
            self.drawn(step, rows.n - 1); // the whole pass must be over before its states are dropped
            self.svc.cache.lock().unwrap().1.passes += 1;
            self.near_over();
            if self.step_by_step() { for (j, w) in work.iter().enumerate() { self.cur = who[j]; self.exchange(); self.soon(&[w.input]); self.exchange(); } }
            seen = sent;
            if turn > 0 { self.pays[n_chats].learn(way, news, (began.elapsed().as_secs_f32() * 1000.0).min(SLOW * 4.0)); }
            if self.opt.belt != Some(1) { self.swap_in(sent, seen, false); }
            let s = self.stats();
            for w in &mut work { (w.told.lookups, w.told.cold) = (w.told.lookups + s.lookups - before.lookups, w.told.cold + s.cold - before.cold); }
        }
        self.wait_service();
        self.main.sync();
        self.finish_swap();
        self.service(false);
        for (&i, w) in who.iter().zip(work) { self.keep_shown(i); self.chats[i].answer = Some(w); }
        self.cur = who[0];
        self.exchange();
    }

    // ------------------------------------------------------------ sessions
    /// Brings the state to just before the last token of `ids`, reusing as much of the current sequence as possible.
    /// Returns (tokens reused, tokens processed).
    pub fn prepare(&mut self, ids: &[u32]) -> (usize, usize) { let (reused, read, _) = self.prepare_part(ids, usize::MAX); (reused, read) }
    /// The same for about `most` tokens at a time. The last value: whether that was all.
    fn prepare_part(&mut self, ids: &[u32], most: usize) -> (usize, usize, bool) {
        let passing = self.passing;
        let plan = self.begin_prompt(ids);
        let stays = &ids[plan.cached..plan.end];
        if self.pictures.is_empty() && stays.len() > most.saturating_add(most / 4) {
            // The optional empty thought belongs to the final portion only.
            self.passing = passing;
            self.lead = None;
            self.prefill_from(&stays[..most], None, plan.same);
            if self.splits.contains(&self.tokens.len()) { self.mark(true); }
            return (plan.cached, self.tokens.len() - plan.cached, false);
        }
        if stays.len() <= 4 && stays.iter().all(|&t| word(t) == t) { self.fit_kv(ids.len().min(self.limit())); if !stays.is_empty() { self.feed(stays, 1, None); } } else { self.prefill_from(stays, None, plan.same); }
        self.splits.clear();
        self.mark(false);
        (plan.cached, ids.len() - 1 - plan.cached, true)
    }
    fn begin_prompt(&mut self, ids: &[u32]) -> crate::run::Reading {
        self.continuation = None;
        let want = ids.len() - 1;
        let same = crate::source::common(&self.tokens, ids).min(want);
        if self.tokens.len() > same { self.go_back(same); }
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
    /// Back to the newest checkpoint that is not after `same`.
    fn go_back(&mut self, same: usize) {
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
        if self.win > 0 {
            let blocks = self.tokens.len().div_ceil(KV_POS);
            let target = blocks.saturating_sub(self.win);
            if target < self.first {
                for b in target..self.first.min(blocks) {
                    let src = unsafe { self.spill_host.add(b * self.kvkvb) };
                    let slot = self.win_base + ((b & self.win_mask as usize) * self.kvkvb) as Ptr;
                    self.main.copy_h2d(slot, src, self.kvkvb);
                }
                self.first = target;
                self.stage = 0;
                self.stage_bufs = [0, 0];
                self.main.sync();
            }
        }
    }
    /// Loads the picture reader into RAM if it is not there yet. Needed before a prompt with these pictures (and their places).
    pub fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        for (at, p) in pictures {
            let blocks = at.div_ceil(KV_POS).max(1);
            let kv = if self.win > 0 { self.win * self.kvkvb + blocks * self.kv_idxb + 2 * blocks.saturating_sub(self.win) * self.kv_stage } else { (blocks + self.others() + self.pages.map.iter().enumerate().filter(|(s,_)| *s != self.selected).map(|(_,m)| m.len()).sum::<usize>()) * self.kvb };
            if Eyes::room(p) + kv + self.sizes.at(self.fewest()) > self.arena_len { return Err("this picture needs more VRAM than this graphics card can spare: send a smaller one".into()); }
        }
        if self.eyes.is_none() { self.eyes = Some(Eyes::load(file.ok_or("there is no picture reader")?)?); }
        Ok(())
    }
    /// Some experts give way while the picture is read; reading the prompt right after brings them back.
    fn read_picture(&mut self, p: &Picture) {
        let (pos, size) = (self.tokens.len(), Eyes::room(p));
        self.main.sync();
        self.room(pos, size);
        let blocks = pos.div_ceil(KV_POS).max(1);
        let at = if self.win > 0 { self.win_base - (blocks * self.kv_idxb + size) as Ptr } else { self.scratch_end() - size as Ptr };
        self.eyes.as_ref().expect("open_eyes comes first").read(p, at, self.main, self.copy, &self.ferry);
    }
    /// Keeps a checkpoint at this position of the next prompt: a point where other conversations are likely to branch off.
    pub fn split_at(&mut self, pos: usize) { if pos >= 1024 { self.splits.push(pos); } }
    /// How many tokens of `ids` a conversation can keep: up to its newest checkpoint on the common part.
    fn keeps(tokens: &[u32], marks: impl Iterator<Item = usize>, ids: &[u32]) -> usize {
        let same = crate::source::common(tokens, ids).min(ids.len() - 1);
        if same == tokens.len() { same } else { marks.filter(|&p| p <= same).max().unwrap_or(0) }
    }
    /// Before `prepare`: if `ids` goes on from a conversation set aside in RAM, brings that one back; if it would overwrite
    /// much of the present one, sets that one aside first. Returns whether one was brought back.
    pub fn switch_to(&mut self, ids: &[u32]) -> bool {
        if self.opt.park == 0 { return false; }
        let here = Self::keeps(&self.tokens, self.marks.iter().map(|m| m.pos), ids);
        // Where this prompt leaves a conversation we know, the next one may well leave too: a checkpoint there will serve it.
        let common = |t: &[u32]| crate::source::common(t, ids);
        let fork = self.parked.iter().map(|p| common(&p.tokens)).chain(self.chats.iter().map(|c| common(&c.tokens))).chain(std::iter::once(common(&self.tokens))).max().unwrap();
        if fork + 1024 < ids.len() && self.splits.iter().all(|s| s.abs_diff(fork) > 512) { self.splits.push(fork); }
        let best = self.parked.iter().enumerate().map(|(i, p)| (Self::keeps(&p.tokens, p.marks.iter().map(|m| m.0), ids), i)).max(); // (kept, which)
        let back = best.filter(|b| b.0 > here + 1024);
        // A new answer to the same question loses little; another conversation loses nearly everything.
        let mut next = back.map(|(keep, i)| {
            let n = self.parked[i].tokens.len();
            // The reservation covers this request, not the longer suffix
            // of a previous conversation. Restore only its matching branch.
            if keep > n / 4 * 3 && ((self.opt.parallel == 1 && self.opt.slots == 1) || n < ids.len()) {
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
    /// Copies the present chat to RAM. Whether there was room for it.
    fn set_aside(&mut self) -> bool {
        self.main.sync();
        if self.win > 0 { self.copy.sync(); }
        let blocks = self.tokens.len().div_ceil(KV_POS);
        let n = if self.win > 0 { blocks * (self.kv_idxb + self.kvkvb) } else { blocks * self.kvb };
        let newest = self.marks.len().saturating_sub(3);
        let keep: Vec<&Checkpoint> = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= newest).map(|x| x.1).collect();
        let need = n + (1 + keep.len()) * STATE;
        let budget = self.parking_left();
        if need > budget { return false; }
        // an earlier copy of the same conversation is of no more use
        let tokens = &self.tokens;
        self.parked.retain(|p| !tokens.starts_with(&p.tokens));
        let marks = keep.iter().map(|m| (m.pos, m.base, m.parked())).collect();
        self.trim_parked(budget - need);
        self.clock += 1;
        let kv = self.save_pages();
        self.parked.push(Parked { tokens: self.tokens.clone(), kv, state: self.save_state(), marks, used: self.clock });
        true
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
        if self.win > 0 { self.copy.sync(); }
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
    /// Back to an empty context. Only measurements and checks call this; the server goes from chat to chat with `prepare`.
    pub fn reset(&mut self) {
        self.main.sync();
        self.forget();
        self.main.zero(self.state[self.ring], STATE);
        self.main.sync();
        self.tokens.clear();
        self.turned();
        (self.pairs, self.last_n) = (0, 0);
        self.trim_marks(0);
        self.first = 0;
        self.stage = 0;
        self.stage_bufs = [0, 0];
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
            // of the chat that has most of them
            let marks = self.chats.iter_mut().map(|c| &mut c.marks).fold(&mut self.marks, |a, b| if b.len() > a.len() { b } else { a });
            if marks.len() < 2 { return; }
            // drop the one whose loss leaves the smallest gap
            let bases = marks.iter().filter(|m| m.base).count();
            if bases > 4 { marks.iter_mut().find(|m| m.base).unwrap().base = false; }
            let least = |marks: &[Checkpoint]| (0..marks.len() - 1).filter(|&i| !marks[i].base).min_by_key(|&i| marks[i + 1].pos - if i == 0 { 0 } else { marks[i - 1].pos });
            // a chat with few of them may have nothing but the kind that is kept
            let i = least(marks).unwrap_or(0);
            let m = marks.remove(i);
            m.release(&mut self.spare);
            if self.spare.is_empty() { return; }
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

    // Before a new prefill, including a chunk scheduled between decode passes.
    fn make_ssd_room(&mut self) {
        if self.m.store.on_ssd {
            // a prompt needs all spare places; copies of the draft head's experts may have taken some
            self.finish_swap();
            let g = self.svc.cache.lock().unwrap();
            for class in 0..self.sizes.classes() as u8 { for (_, e) in coldest(&g.0, &self.m.store, self.m.store.short(class), class, &|_| false) { self.m.store.release(e); } }
        }
    }

    /// Reads tokens in chunks; `logits` also gets the logits of every position from the given one on (for checks; slow).
    pub fn prefill(&mut self, ids: &[u32], logits: Option<(usize, &mut dyn FnMut(&[f32]))>) {
        self.prefill_from(ids, logits, 0);
    }
    // The verified common prefix can extend past the last restorable checkpoint.
    // Use it as a hint for where to save state, never as permission to skip work.
    fn prefill_from(&mut self, ids: &[u32], mut logits: Option<(usize, &mut dyn FnMut(&[f32]))>, same: usize) {
        self.wait_service();
        self.make_ssd_room();
        let t0 = Instant::now();
        let mut at = 0;
        while at < ids.len() && !self.cancel.load(Relaxed) {
            // a chunk also ends where a checkpoint is wanted
            let (now, end) = (self.tokens.len(), self.tokens.len() + ids.len() - at);
            let split = self.splits.iter().copied().filter(|&s| s >= now + 512 && s < end).min().map(|s| s - now);
            let t = (ids.len() - at).min(self.opt.chunk).min(split.unwrap_or(usize::MAX));
            // what follows this chunk before the state must be complete: up to a checkpoint that is wanted, or the end
            let more = self.splits.iter().filter(|&&s| s >= now + t).map(|s| s - now - t).min().unwrap_or(usize::MAX).min(ids.len() - at - t);
            self.run_turns(&ids[at..at + t], &ids[at + t..], same.saturating_sub(now).min(t), None, if logits.is_some() { None } else { Some(more) });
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
            if at < ids.len() && self.complete() { self.mark(split == Some(t)); }
        }
        self.end_chunks(ids.len());
        self.times[5] += t0.elapsed().as_secs_f64();
    }

    fn run_turns(&mut self, ids: &[u32], next: &[u32], shared: usize, turns: Option<&mut Turns>, more: Option<usize>) {
        let t = ids.len();
        self.ring_of(PARTS); // gives the borrowed slots back first: the room for this chunk may come out of them
        self.prompt_room(t);
        // at most an eighth of the experts in VRAM, and no more than a layer streams
        let streamed = self.missing().saturating_sub(self.svc.cache.lock().unwrap().0.ahead.len());
        let most = if self.sizes.classes() == 1 { self.loose() / (8 * STAGE) } else { MAX_PARTS };
        self.ring_of((t / 128).min(most).min(streamed.div_ceil(STAGE)).clamp(PARTS, self.opt.prefill_stage_parts));
        if self.svc.cache.lock().unwrap().0.slots.contains(&-1) { self.fill(); }
        self.last_chunk = next.is_empty();
        self.early.clear();
        self.turn = 0;
        let first = self.in_progress.as_ref().filter(|r| r.holds(self.selected)).map_or(0, |r| r.moe);
        if first < MOE {
            let svc = self.svc.clone();
            let g = svc.cache.lock().unwrap();
            self.fetch_ahead(&g.0, first);
            self.read_ahead(&g.0, first, t);
            self.early_from_ram(&g.0, first, t);
        }
        self.near_next(next, more);
        self.chunk(ids, shared, turns);
    }
    fn end_chunks(&mut self, n: usize) {
        self.release_prompt();
        self.fit_kv((self.tokens.len() + 1).min(self.limit()));
        self.rebalance((n / 16).min(1200));
    }
    // More prompt-only work is pending. Skip refilling the scratch range
    // with experts that the next chunk would evict immediately.
    fn release_prompt(&mut self) {
        self.main.sync();
        self.copy.sync();
        self.back.sync();
        if !self.complete() { self.go_back(self.tokens.len()); } // stopped in the middle
        self.ssd_over();
        self.sc = self.small;
        self.set_ahead(0);
        self.ring_of(PARTS);
        self.stage = 0;
        self.stage_bufs = [0, 0];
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

    /// Where the context of all chats begins; below it is what `room` was asked for besides.
    fn floor(&self) -> Ptr { self.arena + (self.arena_len - (self.others() + self.chats[self.cur].held) * self.kvb) as Ptr }
    /// Makes room for `t` more positions and for the buffers to read them with.
    fn prompt_room(&mut self, t: usize) {
        let c = self.scratch_rows(t);
        let (pos, size) = (self.tokens.len() + self.packed.first().map_or(t, |r| r.len), self.small.size(c));
        self.main.sync();
        let lent = lent(&self.sizes, t);
        let mut at = if self.win > 0 {
            let blocks = pos.div_ceil(KV_POS).max(1);
            let spilled = self.first.max(blocks.saturating_sub(self.win));
            let stage_bytes = spilled * self.kv_stage;
            self.room(pos, size + 2 * stage_bytes + lent);
            self.advance_kv(pos);
            let below_idx = self.win_base - (blocks * self.kv_idxb) as Ptr;
            self.stage = 0;
            self.stage_bufs = if stage_bytes > 0 { [below_idx - stage_bytes as Ptr, below_idx - (2 * stage_bytes) as Ptr] } else { [0, 0] };
            below_idx - (2 * stage_bytes + size) as Ptr
        } else {
            if self.in_progress.as_ref().is_some_and(|p| p.holds(self.selected)) {
                // These private pages already hold the completed layers. Only
                // the physical addresses can have changed during the pause.
                assert_eq!(self.pages.map[self.selected].len(), pos.div_ceil(KV_POS));
                assert!((self.tokens.len()/KV_POS..pos.div_ceil(KV_POS)).all(|i| !self.pages.shared(self.selected, i)));
                let free = self.arena_len - self.pages.live.len() * self.kvb - size - lent;
                self.resize_slots(self.n_slots.min(self.sizes.fit(free)));
            } else {
                self.room(pos, size + lent);
            }
            self.scratch_end() - size as Ptr
        };
        self.lent = at - lent as Ptr;
        self.sc = self.small.sized(&mut |n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p }, c, 0);
        let ahead = if self.sizes.classes() != 1 { 0 } else if self.opt.prefill_ahead { crate::run::nemo_prefetch(t, self.opt.parallel) } else { t / AHEAD_TOKENS };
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
        let mut want: Vec<usize> = (lay..lay + EXPERTS).filter(|&e| c.table[e] == -1 && self.m.store.has(e)).collect();
        want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)));
        want.truncate(c.ahead.len());
        self.copy.wait_event(self.ahead_done.last());
        for (&e, &s) in want.iter().zip(&c.ahead) { self.bring(e, self.slot(s as usize)); }
        self.ahead_ready.record(&self.copy);
        if self.m.store.on_ssd { let f = &mut self.from_ssd; for &e in &want { f.read[e] = f.pass + 1; } }
        self.coming = want;
    }
    /// Reads the experts of layer `mi` that are on the SSD, before anyone asks for them: as many as there is room for, of those that a
    /// prompt chunk of `t` tokens probably needs.
    fn read_ahead(&mut self, c: &Cache, mi: usize, t: usize) {
        if !self.m.store.on_ssd { return; }
        let (st, lay) = (&self.m.store, mi * EXPERTS);
        let mut want: Vec<usize> = (lay..lay + EXPERTS).filter(|&e| c.table[e] == -1 && !st.has(e) && !st.coming(e) && t as f32 * c.score(e).max(5e-4) > 1.2).collect();
        want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)));
        for e in want {
            let Some((place, _, _)) = st.take(st.class(e)) else {
                if st.sizes.classes() == 1 { break; }
                self.from_ssd.wait.push_back(e);
                self.from_ssd.begun.push(e);
                continue;
            };
            let few = st.few();
            st.begin(e, place, few.len() as u8);
            self.svc.fetch.ask(e, few, false);
            self.from_ssd.begun.push(e);
        }
    }
    /// Slots with classes: queues the copies of a part of layer `mi`'s experts into the next part of the ring.
    fn send_early(&mut self, c: &Cache, part: Vec<usize>) {
        let h = self.turn % c.stage.len();
        self.turn += 1;
        self.copy.wait_event(self.part_done[h].last());
        for (&e, &s) in part.iter().zip(&c.stage[h]) { self.bring(e, self.slot(s as usize)); }
        self.part_ready[h].record(&self.copy);
        if self.m.store.on_ssd { let f = &mut self.from_ssd; for &e in &part { f.read[e] = f.pass + 1; } }
        self.early.push((h, part));
    }
    /// Slots with classes: while the GPU calculates what comes before the experts of layer `mi`, PCIe brings those that a chunk of `t`
    /// tokens probably needs. A third of the ring stays for those that come from the SSD in that time.
    fn early_from_ram(&mut self, c: &Cache, mi: usize, t: usize) {
        if self.sizes.classes() == 1 || c.stage.len() <= PARTS { return; }
        let (st, lay) = (&self.m.store, mi * EXPERTS);
        let mut want: Vec<usize> = (lay..lay + EXPERTS).filter(|&e| c.table[e] == -1 && st.is_locked(e) && t as f32 * c.score(e).max(5e-4) > 1.2).collect();
        want.sort_by(|&a, &b| c.score(b).total_cmp(&c.score(a)));
        want.truncate((c.stage.len() - if st.on_ssd { c.stage.len() / 3 } else { 0 }) * STAGE);
        self.flush(); // the copies wait for what the GPU does with the ring
        for part in want.chunks(STAGE) { self.send_early(c, part.to_vec()); }
    }
    /// The same for what has arrived from the SSD; also keeps the drive busy. Called while waiting for the router of the layer from `lay` on.
    fn early_from_ssd(&mut self, lay: usize) {
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        let mut f = std::mem::take(&mut self.from_ssd);
        f.pump(&g.0, &self.m.store, &svc.fetch, lay);
        let mut there: Vec<usize> = f.begun.iter().copied().filter(|&e| self.m.store.is_locked(e)).collect();
        let pass = f.pass; // not the coming one: what that has queued by then may still have to be read
        self.from_ssd = f;
        while there.len() >= STAGE && self.early.len() < g.0.stage.len() {
            let part: Vec<usize> = there.drain(..STAGE).collect();
            self.from_ssd.begun.retain(|e| !part.contains(e));
            self.send_early(&g.0, part.clone());
            let ready = self.part_ready[self.early.last().unwrap().0].last();
            self.from_ssd.held.push_back((ready, pass, part));
        }
    }
    /// After a prompt: every place that was borrowed for experts from the SSD is free again. The copy queue must be idle.
    fn ssd_over(&mut self) {
        if !self.m.store.on_ssd { return; }
        let svc = self.svc.clone();
        self.copy.sync();
        let mut f = std::mem::take(&mut self.from_ssd);
        f.coldest.clear();
        f.spare.append(&mut f.begun);
        let t = Instant::now();
        while !(f.spare.is_empty() && f.held.is_empty()) {
            { let g = svc.cache.lock().unwrap(); f.pump(&g.0, &self.m.store, &svc.fetch, MOE * EXPERTS); }
            self.drive(t);
        }
        self.from_ssd = f;
    }
    /// While waiting for the SSD since `t`, with nothing on the GPU that waits too.
    fn drive(&self, t: Instant) {
        if self.svc.fetch.bad.load(Acquire) || t.elapsed().as_secs() > 60 { panic!("the drive with the model file does not deliver: is it still there?"); }
        std::thread::yield_now();
    }
    /// The CPU's share of a layer's experts, largest first.
    fn cpu_share(&mut self, t: usize, lay: usize, cold: &[usize], start: &[u32; EXPERTS + 1], tasks: &[u32]) {
        if cold.is_empty() { return; }
        let of = |e: usize| &tasks[start[e] as usize..start[e + 1] as usize];
        let on = unsafe { std::slice::from_raw_parts_mut(self.h_on, t * KX) };
        let mut at = vec![u32::MAX; t * KX]; // pair -> its output in cpu_part
        let mut n = 0u32;
        for &e in cold { for &i in of(e) { at[i as usize] = n; on[i as usize] = 0; n += 1; } }
        let (hl, cl, cp, hc) = (self.h_lat as usize, self.cpu_lat.as_mut_ptr() as usize, self.cpu_part.as_mut_ptr() as usize, self.h_cpu as usize);
        let wts = self.h_wts as usize;
        let m = &self.m;
        // A row can visit several CPU experts. Expand it once, and only
        // when a CPU route needs it. Large reads usually leave most rows
        // on the GPU. Keep a contiguous conversion for dense assignments.
        let used = |i: usize| at[i*KX..(i+1)*KX].iter().any(|&x| x != u32::MAX);
        self.pool.hot(true);
        self.lat_copied.wait();
        self.pool.run(t.div_ceil(64), &|j| unsafe {
            let (a, b) = (j * 64, ((j + 1) * 64).min(t));
            let convert = |i, rows| cpu::half_to_f32((hl as *const u16).add(i * XI), (cl as *mut f32).add(i * XI), rows * XI);
            if (n as usize) < t {
                for i in a..b { if used(i) { convert(i, 1); } }
            } else { convert(a, b - a); }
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
                if !used(x) { continue; } // the GPU does not read this row
                sum.fill(0.0);
                for i in x * KX..(x + 1) * KX {
                    if at[i] != u32::MAX { cpu::axpy(*(wts as *const f32).add(i), (cp as *const f32).add(at[i] as usize * XO), sum.as_mut_ptr(), XO); }
                }
                std::ptr::copy_nonoverlapping(sum.as_ptr(), (hc as *mut f32).add(x * XO), XO);
            }
        });
        self.pool.hot(false);
    }
    /// Routed experts of one layer pass. Returns whether the CPU computed any.
    fn experts(&mut self, mi: usize, t: usize, seq: u32) -> bool {
        let t0 = Instant::now();
        let fl = self.flag as usize;
        let routed = || unsafe { (*(fl as *const AtomicU32)).load(Acquire) } == seq;
        if self.sizes.classes() > 1 && self.m.store.on_ssd { while !routed() { self.early_from_ssd(mi * EXPERTS); for _ in 0..200 { std::hint::spin_loop(); } } }
        spin(routed);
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
            for e in 0..EXPERTS { c.heat[lay + e] = c.heat[lay + e] * keep + (1.0 - keep) * count(e) as f32 / t as f32; if count(e) > 0 { c.last[lay + e] = c.pass; } }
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
        let early = std::mem::take(&mut self.early);
        cold.retain(|&e| !early.iter().any(|p| p.1.contains(&(lay + e))));
        // Those from the SSD all go to VRAM, after everything else: until then they have time to arrive.
        let mut ssd = std::mem::take(&mut self.from_ssd);
        let mut far = vec![];
        if self.m.store.on_ssd {
            ssd.pass += 1;
            let (again, spare) = std::mem::take(&mut ssd.spare).into_iter().partition(|e| (lay..lay + EXPERTS).contains(e));
            ssd.spare = spare;
            let mut begun: Vec<usize> = again;
            begun.append(&mut ssd.begun);
            let (used, not): (Vec<usize>, Vec<usize>) = begun.into_iter().partition(|&e| count(e - lay) > 0);
            ssd.wait.retain(|&e| used.contains(&e));
            ssd.spare.extend(not.into_iter().filter(|&e| self.m.store.has(e) || self.m.store.coming(e)));
            let (f, near): (Vec<usize>, Vec<usize>) = cold.into_iter().partition(|&e| used.contains(&(lay + e)) || !self.m.store.has(lay + e));
            cold = near;
            far = f;
            far.sort_by_key(|&e| (used.iter().position(|&u| u == lay + e).unwrap_or(usize::MAX), std::cmp::Reverse(count(e))));
            let new: Vec<usize> = far.iter().map(|&e| lay + e).filter(|&e| !self.m.store.has(e) && !self.m.store.coming(e) && !ssd.wait.contains(&e)).collect();
            ssd.wait.extend(new); // one left over from the chunk before may have lost its place
            ssd.pump(c, &self.m.store, &svc.fetch, lay);
        }
        // Missing experts: the CPU takes the least used ones, PCIe the rest, so that both finish together.
        cold.sort_by_key(|&e| count(e));
        let pcie = if self.sizes.classes() == 1 { self.pcie } else { self.pcie * self.m.size(lay) as f64 / self.sizes.mean() as f64 };
        let (read, per) = self.m.cost(); // microseconds: one transfer; one expert from RAM; one token of one expert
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
        let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, limit: t * KX, per: shape.0, mark: self.m.mark(), batches: vec![] };
        let of = |e: usize| &tasks[start[e] as usize..start[e + 1] as usize];
        for &e in &hot { w.add(of(e), self.slot(c.table[lay + e] as usize), e, None); }
        w.close(None);
        for (j, &e) in coming.iter().enumerate() { w.add(of(e - lay), self.slot(c.ahead[j] as usize), e - lay, Some(usize::MAX)); }
        w.close(Some(usize::MAX));
        // the part of the ring, and whose experts it holds; the first ones are on their way already
        let sent = early.len();
        let near = sent + stream.len().div_ceil(STAGE);
        let mut parts: Vec<(usize, Vec<usize>)> = early.into_iter().map(|(h, p)| (h, p.into_iter().map(|e| e - lay).collect())).collect();
        for part in stream.chunks(STAGE).chain(far.chunks(STAGE)) { parts.push(((self.turn + parts.len() - sent) % ring, part.to_vec())); }
        if self.sizes.classes() > 1 { self.turn += parts.len() - sent; }
        for (i, (h, part)) in parts.iter().enumerate() {
            for (j, &e) in part.iter().enumerate() { w.add(of(e), self.slot(c.stage[*h][j] as usize), e, Some(i)); }
            w.close(Some(i));
        }
        assert_eq!(w.nt + taken, t * KX, "every prompt route must run exactly once");
        let (k, main, copy) = (self.k, self.main, self.copy);
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        main.launch(k.d_copy, (groups(w.ng * 16, 4096), 1), 256, &Cp { dst: self.sc.groups, src: p(self.h_groups) });
        main.launch(k.d_copy, (groups(w.nt * 4, 4096), 1), 256, &Cp { dst: self.sc.tasks, src: p(self.h_tasks) });
        self.stamp("lists to the GPU");
        let go = |b: &Batch| {
            self.run_experts(mi, b, shape);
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
        let mut calculated = false;
        for (i, (h, part)) in parts.iter().enumerate() {
            let h = *h;
            if i >= near {
                self.flush();
                if !calculated { calculated = true; self.cpu_share(t, lay, &cold, &start, &tasks); }
                let t = Instant::now();
                while part.iter().any(|&e| !self.m.store.has(lay + e)) { ssd.pump(c, &self.m.store, &svc.fetch, lay); self.drive(t); }
            }
            for (j, &e) in part.iter().enumerate() { c.staged[h][j] = (lay + e) as i32; }
            if i >= sent {
                copy.wait_event(self.part_done[h].last());
                for (j, &e) in part.iter().enumerate() { self.bring(lay + e, self.slot(c.stage[h][j] as usize)); }
                self.part_ready[h].record(&copy);
            }
            main.wait_event(self.part_ready[h].last());
            self.stamp("waiting for experts from RAM or the SSD");
            for b in w.batches.iter().filter(|b| b.part == Some(i)) { self.run_experts(mi, b, shape); }
            self.stamp("streamed experts");
            self.part_done[h].record(&main);
            if self.m.store.on_ssd { for &e in part { ssd.read[lay + e] = ssd.pass; } }
            if i >= near { ssd.held.push_back((self.part_ready[h].last(), ssd.pass, part.iter().map(|e| lay + e).collect())); ssd.pump(c, &self.m.store, &svc.fetch, lay); }
        }
        // Streamed experts are in VRAM now. A busy one stays: it takes over its stage slot, and the slot of the idlest
        // resident expert becomes the new stage slot. Only the last round of the ring is still there.
        let classes = self.sizes.classes() > 1;
        let mut idle: Vec<(f32, usize)> = c.resident().filter(|x| !classes || self.sizes.class(x.0) == self.m.class(lay)).map(|(s, v)| (v, s)).collect();
        let mut main_copied = 0u32;
        let n_last = parts.len().saturating_sub(ring);
        let cand: usize = parts[n_last..].iter().map(|x| x.1.len()).sum::<usize>() + coming.len();
        if cand > 0 && (idle.len() > cand || classes) {
            if idle.len() > cand { idle.select_nth_unstable_by(cand, |a, b| a.0.total_cmp(&b.0)); idle.truncate(cand); }
            idle.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut cs: Vec<(f32, usize, usize, usize)> = vec![];
            for (h, part) in &parts[n_last..] { for (j, &e) in part.iter().enumerate() { cs.push((c.score(lay + e), lay + e, *h, j)); } }
            for (j, &e) in coming.iter().enumerate() { cs.push((c.score(e), e, ring, j)); }
            cs.sort_by(|a, b| b.0.total_cmp(&a.0));
            for ((score, e, h, j), (low, s)) in cs.into_iter().zip(idle) {
                if score < low * 1.1 + 0.002 { break; }
                if c.slots[s] >= 0 { let old = c.slots[s] as usize; c.table[old] = -1; }
                if classes { // the stage slot is not of this class: the GPU copies the expert
                    main.launch(k.d_copy, (groups(self.place(e), 4096), 1), 256, &Cp { dst: self.slot(s), src: self.slot(c.stage[h][j] as usize) });
                    main_copied |= 1 << h;
                    c.staged[h][j] = -1;
                    c.slots[s] = e as i32;
                    c.table[e] = s as i32;
                    st.swaps += 1;
                    continue;
                }
                let place = if h == ring { &mut c.ahead[j] } else { c.staged[h][j] = -1; &mut c.stage[h][j] };
                let mine = std::mem::replace(place, s as u32) as usize;
                c.slots[mine] = e as i32;
                c.table[e] = mine as i32;
                c.slots[s] = -2;
                st.swaps += 1;
            }
        }
        for h in 0..ring { if main_copied >> h & 1 != 0 { self.part_done[h].record(&main); } } // only then may the next layer's experts overwrite them
        self.ahead_done.record(&main);
        ssd.coldest.clear();
        self.from_ssd = ssd;
        let next = self.tokens_after(t);
        if mi + 1 < MOE && next > 0 { self.fetch_ahead(c, mi + 1); }
        if mi + 1 < MOE && next > 0 { self.read_ahead(c, mi + 1, next); self.early_from_ram(c, mi + 1, next); }

        let t2 = Instant::now();

        if !calculated { self.cpu_share(t, lay, &cold, &start, &tasks); }

        let t3 = Instant::now();
        for (i, d) in [t1 - t0, t2 - t1, t3 - t2].iter().enumerate() { self.times[i] += d.as_secs_f64(); }
        !cold.is_empty()
    }
}

impl crate::run::Engine for Engine {
    fn parallel_slots(&mut self) -> Option<&mut dyn crate::run::Slots> { if self.opt.parallel > 1 { Some(self) } else { None } }
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize) { Engine::prepare(self, ids) }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) { Engine::generate(self, first, max, sp, rules, f) }
    fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>) { Engine::feed(self, ids, n, logits) }
    fn prefill(&mut self, ids: &[u32]) { Engine::prefill(self, ids, None) }
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32])) { Engine::prefill(self, ids, Some((from, f))) }
    fn reset(&mut self) { Engine::reset(self) }
    fn switch_to(&mut self, ids: &[u32]) -> bool { Engine::switch_to(self, ids) }
    fn split_at(&mut self, pos: usize) { Engine::split_at(self, pos) }
    fn passing(&mut self, n: usize) { self.passing = n; }
    fn width(&self) -> usize { H }
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> { Engine::open_eyes(self, file, pictures) }
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>) { self.pictures = p; }
    fn set_cancel(&mut self, c: Arc<AtomicBool>) { self.cancel = c; self.splits.clear(); }
    fn set_usual(&mut self, usual: std::ops::Range<u32>) { self.usual = usual; }
    fn set_memory(&mut self, tokens: f32) { Engine::set_memory(self, tokens) }
    fn sources(&mut self, all: &[u32]) { self.look.sources(all) }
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
    fn widest(&self) -> usize { Engine::widest(self) }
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
    fn profile(&mut self) { if self.win > 0 { eprintln!("profile: kernel timings need --kv-spill 0"); return; } self.all_hot(); self.profile_decode(); self.profile_prefill(); }
    fn timeline(&mut self) { Engine::timeline(self) }
    fn share_test(&mut self) -> Result<String, String> { Engine::share_test(self) }
    fn slots(&self) -> usize { self.chats.len() }
    fn set_pause(&mut self, p: Arc<AtomicBool>) { self.pause = Some(p); }
    fn seat(&mut self, ids: &[u32], pictures: &[(usize, Arc<Picture>)], busy: &[usize]) -> Option<(usize, bool)> { Engine::seat(self, ids, pictures, busy) }
    fn settle(&mut self, busy: &[usize]) -> Vec<usize> { Engine::settle_chats(self, busy) }
    fn select(&mut self, slot: usize) { Engine::select_chat(self, slot) }
    fn read(&mut self, ids: &[u32], most: usize) -> (usize, usize, bool) {
        let r = self.prepare_part(ids, most);
        if r.2 { self.chats[self.cur].goal = 0; }
        r
    }
    fn begin(&mut self, first: u32, max: usize, sp: &Sampling) { self.chats[self.cur].answer = Some(Writing::new(first, max, sp)); }
    fn write(&mut self, pens: &mut [Pen]) { Engine::write(self, pens) }
    fn finish(&mut self, slot: usize) -> crate::run::Told {
        // stopped while its context was in RAM
        if self.chats[slot].away.take().is_some() { Engine::select_chat(self, slot); Engine::reset(self); }
        let c = &mut self.chats[slot];
        (c.goal, c.used) = (0, Instant::now());
        c.answer.take().map(|w| w.told).unwrap_or_default()
    }
}

/// The `n` experts of a class whose places in RAM are missed least, the first one least of all: those that VRAM has as well, then by use. None of `busy`.
fn coldest(c: &Cache, st: &crate::store::Store, n: usize, class: u8, busy: &dyn Fn(usize) -> bool) -> Vec<(f32, usize)> {
    let mut out: Vec<(f32, usize)> = Vec::with_capacity(n + 1);
    if n == 0 { return out; }
    for e in 0..MOE * EXPERTS {
        let v = match c.table[e] { -1 => c.worth(e), -2 => continue, _ => -1.0 };
        if out.len() == n && out.last().is_none_or(|x| v >= x.0) { continue; }
        if st.class(e) != class || st.pinned(e) || !st.has(e) || busy(e) { continue; }
        out.insert(out.partition_point(|x| x.0 <= v), (v, e));
        out.truncate(n);
    }
    out
}
/// Starts to read the experts `want` from the SSD, each into the place of the one in RAM that was needed least lately, but none of `busy`.
/// `c` is locked: the engine's thread chooses what moves to VRAM under the same lock, and pins it.
fn read_in(c: &Cache, st: &crate::store::Store, fetch: &crate::fetch::Fetch, want: &[usize], first: bool, busy: &dyn Fn(usize) -> bool) {
    for class in 0..st.sizes.classes() as u8 {
        let mine: Vec<usize> = want.iter().copied().filter(|&e| st.class(e) == class && !st.coming(e) && !st.has(e)).collect();
        if mine.is_empty() { continue; }
        let mut out = coldest(c, st, mine.len(), class, &|e| busy(e) || want.contains(&e)).into_iter();
        let mut room = st.room(class);
        for e in mine {
            let free = if room > 0 { room -= 1; st.take(class).map(|t| t.0) } else { None };
            let place = free.or_else(|| out.next().map(|x| st.evict(x.1))).or_else(|| st.take(class).map(|t| t.0)).expect("no place in RAM for an expert from the SSD");
            st.begin(e, place, st.pieces[0]);
            fetch.ask(e, 0..st.pieces[0], first);
        }
    }
}
/// The experts that the layer after `mi` will probably use, the likeliest first: those of the card's guess that `keep` likes, given how
/// far above the line each one lies.
fn likely(mails: usize, mi: usize, want: u32, batch: usize, keep: &dyn Fn(usize, f32) -> bool) -> ([(f32, usize); VT * 10], usize) {
    let mut all = [(0f32, 0usize); VT * 10];
    let mut n = 0;
    let t0 = Instant::now();
    for t in 0..batch {
        let h = unsafe { &*((mails + (mi * VT + t) * MAIL + HINT) as *const Hint) };
        while h.seq.load(Acquire) != want { if t0.elapsed().as_micros() > 150 { return (all, 0); } std::hint::spin_loop(); }
        let (ids, by) = unsafe { std::ptr::read_volatile(&(h.ids, h.above)) };
        for (&e, &v) in ids.iter().zip(&by) {
            let e = (mi + 1) * EXPERTS + e as usize % EXPERTS;
            if !keep(e, v) { continue; }
            match all[..n].iter_mut().find(|x| x.1 == e) { Some(x) => x.0 = x.0.max(v), None => { all[n] = (v, e); n += 1; } }
        }
    }
    all[..n].sort_by(|a, b| b.0.total_cmp(&a.0));
    (all, n)
}
/// Starts to read the experts that the layer after `mi` will probably need and that are only on the SSD. `busy`: those in use now.
fn look_ahead(svc: &Service, st: &crate::store::Store, mails: usize, mi: usize, want: u32, batch: usize, busy: &dyn Fn(usize) -> bool) {
    let (all, n) = likely(mails, mi, want, batch, &|e, v| v >= ABOVE && !st.has(e) && !st.coming(e));
    if n == 0 { return; }
    let g = svc.cache.lock().unwrap();
    let list: Vec<usize> = all[..n].iter().map(|x| x.1).filter(|&e| g.0.table[e] == -1).collect();
    read_in(&g.0, st, &svc.fetch, &list, false, &|e| e / EXPERTS == mi + 1 || busy(e));
}
/// Experts of a prompt that come from the SSD: those of layer `lay` / EXPERTS that are on their way or there, those that wait for a place,
/// and those that the copy queue reads or has read, with what says so.
#[derive(Default)] struct FromSsd { /// layers so far, and the one that queued the last copy of each expert from RAM
    pass: u32, read: Vec<u32>, begun: Vec<usize>, wait: VecDeque<usize>, held: VecDeque<(Event, u32, Vec<usize>)>, spare: Vec<usize>, coldest: Vec<(f32, usize)> }
impl FromSsd {
    /// Frees the places of those that are in VRAM now, and begins to read others. One that is needed more often than another in RAM
    /// keeps its place, and that other one goes: only from layers this chunk is through with, up to `end`.
    fn pump(&mut self, c: &Cache, st: &crate::store::Store, fetch: &crate::fetch::Fetch, end: usize) {
        self.spare.retain(|&e| st.coming(e) || { st.release(e); false });
        while self.held.front().is_some_and(|h| h.0.done()) {
            let (_, pass, mut v) = self.held.pop_front().unwrap();
            while let Some(e) = v.pop() { self.leave(c, st, e, &v, pass, end); }
        }
        while let Some(&e) = self.wait.front() {
            let Some((place, _, _)) = st.take(st.class(e)) else { break };
            let few = st.few();
            st.begin(e, place, few.len() as u8);
            fetch.ask(e, few, false);
            self.wait.pop_front();
        }
    }
    /// The copy of `e` was queued in layer `pass` and is made, and so are all that were queued before it; those of `others` follow.
    fn leave(&mut self, c: &Cache, st: &crate::store::Store, e: usize, others: &[usize], pass: u32, end: usize) {
        if self.coldest.first().is_some_and(|x| st.class(x.1) != st.class(e)) { self.coldest.clear(); }
        if self.coldest.is_empty() {
            let mut v: Vec<(f32, usize)> = (0..MOE * EXPERTS).filter(|&x| (c.table[x] == -1 && x < end || c.table[x] >= 0) && st.class(x) == st.class(e) && st.has(x) && !st.pinned(x) && self.read[x] <= pass && x != e && !others.contains(&x) && !self.held.iter().any(|h| h.2.contains(&x)))
                .map(|x| (if c.table[x] >= 0 { -1.0 } else { c.score(x) }, x)).collect();
            if v.len() > 256 { v.select_nth_unstable_by(256, |a, b| a.0.total_cmp(&b.0)); v.truncate(256); }
            v.sort_by(|a, b| b.0.total_cmp(&a.0)); // the least needed is the last
            self.coldest = v;
        }
        while self.coldest.last().is_some_and(|x| x.1 == e || others.contains(&x.1) || c.table[x.1] == -2 || !st.has(x.1)) { self.coldest.pop(); }
        match self.coldest.last() { Some(&(v, old)) if c.table[e] == -1 && c.score(e) > v * 1.1 => { self.coldest.pop(); st.release(old); } _ => st.release(e) }
    }
}
struct Batch { g0: usize, g1: usize, t0: usize, part: Option<usize> }
/// Work lists for p_expert1/2: groups of up to `per` tokens of one expert, in batches whose activations fit the scratch buffer.
struct Lists { hg: *mut Group, ht: *mut u32, ng: usize, nt: usize, g0: usize, t0: usize, cap: usize, limit: usize, per: usize, /// what a group's `cnt` has added for each expert before this one: 1 << 16 if the kernels must know which expert it is
    mark: u32, batches: Vec<Batch> }
impl Lists {
    fn add(&mut self, mut tasks: &[u32], at: Ptr, e: usize, part: Option<usize>) {
        assert!(tasks.len() <= self.limit - self.nt);
        while !tasks.is_empty() {
            let room = self.cap - (self.nt - self.t0);
            if room == 0 { self.close(part); continue; }
            let n = tasks.len().min(self.per).min(room);
            unsafe {
                *self.hg.add(self.ng) = Group { expert: at, off: (self.nt - self.t0) as u32, cnt: n as u32 | self.mark * e as u32 };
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
/// Text, and where every run of three tokens in it occurred last.
#[derive(Default)]
struct Runs { text: Vec<u32>, head: std::collections::HashMap<[u32; 3], u32>, prev: Vec<u32> }
impl Runs {
    const MATCH: usize = 40;
    fn push(&mut self, t: u32) {
        self.text.push(t);
        let n = self.text.len();
        let link = if n >= 3 { self.head.insert([self.text[n - 3], self.text[n - 2], t], n as u32).unwrap_or(0) } else { 0 };
        self.prev.push(link); // end of the previous occurrence of the last three tokens
    }
    /// Restore the previous occurrence of each trigram when a tool turn
    /// rewrites the tail of a long history. A new conversation starts fresh.
    /// Return the length of the unchanged prefix for the draft head.
    fn update(&mut self, tokens: &[u32]) -> usize {
        let common = crate::source::common(&self.text, tokens);
        if common < self.text.len() {
            if common <= self.text.len() / 2 {
                *self = Self::default();
            } else {
                for i in (common.max(2)..self.text.len()).rev() {
                    let key = &self.text[i - 2..=i];
                    let prev = self.prev[i];
                    if prev == 0 { self.head.remove(key); }
                    else { *self.head.get_mut(key).unwrap() = prev; }
                }
                self.text.truncate(common);
                self.prev.truncate(common);
            }
        }
        for &t in &tokens[self.text.len()..] { self.push(t); }
        common
    }
    /// (end of the place that matches the end of `h` best, its length), beginning at `at`; the longest, then the latest.
    fn best(&self, mut at: usize, h: &[u32]) -> Option<(usize, usize)> {
        let mut best = None;
        for _ in 0..24 {
            if at == 0 { break; }
            let len = (0..at.min(Self::MATCH).min(h.len())).take_while(|&i| self.text[at - 1 - i] == h[h.len() - 1 - i]).count();
            if best.is_none_or(|b: (usize, usize)| len > b.1) { best = Some((at, len)); }
            at = self.prev[at - 1] as usize;
        }
        best
    }
}
/// Finds where the last few tokens occurred before and proposes what followed. Free to ask, often right in code, quotes,
/// edits and tables. Keeps track of how often guesses come true, by length of the match, and only proposes those that pay.
/// `said` is the chat, `ready` its files the way the model would write them (source.rs); each has four rates of its own.
/// `heard`: how much of `said` and of `ready` NemoChonk's draft head has looked through for rare words (`Near::hear` in its graph.rs).
#[derive(Default)]
pub(crate) struct Lookup {
    said: Runs, ready: Runs, pub(crate) rate: [f32; 8], pub(crate) class: usize,
    heard: [usize; 2],
    // Position in a prepared file and number of consecutive matching tokens.
    following: Option<(usize, usize)>,
}
impl Lookup {
    pub(crate) fn start(&mut self, tokens: &[u32], next: u32) {
        self.following = None;
        if self.rate[3] == 0.0 { self.rate = [0.35, 0.5, 0.7, 0.85, 0.35, 0.5, 0.7, 0.85]; }
        self.heard[0] = self.heard[0].min(self.said.update(tokens));
        self.said.push(next);
    }
    /// The texts to copy from in the next answer besides the chat itself. No guess goes past the end of one: u32::MAX is no word.
    pub(crate) fn sources(&mut self, all: &[u32]) {
        self.following = None;
        let old = self.ready.text.len();
        if self.ready.update(all) < old { self.heard[1] = 0; }
    }
    pub(crate) fn push(&mut self, t: u32) {
        self.said.push(t);
        // Advance only on actual target tokens, including tokens that came
        // from the draft head. A change to the file breaks the match.
        if let Some((at, len)) = self.following {
            self.following = (self.ready.text.get(at) == Some(&t) && t != u32::MAX).then_some((at + 1, len + 1));
        }
    }
    /// (whether in the prepared text, end of the best earlier match, its length).
    fn find(&self) -> Option<(bool, usize, usize)> {
        // Repeated boilerplate can put the correct source outside the
        // bounded search. Prefer the verified run once the scan would tie.
        let run = self.following.filter(|&(at, _)| self.ready.text.get(at).is_some_and(|&t| t != u32::MAX));
        if let Some((at, len)) = run {
            if len >= Runs::MATCH { return Some((true, at, len)); }
        }
        let h = &self.said.text;
        let a = self.said.best(*self.said.prev.last()? as usize, h);
        let n = h.len();
        let b = if n >= 3 { self.ready.head.get(&h[n - 3..]).and_then(|&at| self.ready.best(at as usize, h)) } else { None };
        // Even a short match can have more occurrences than we scan.
        let b = run.into_iter().chain(b).max_by_key(|&(_, len)| len);
        match (a, b) { (Some(a), Some(b)) if a.1 >= b.1 => Some((false, a.0, a.1)), (_, Some(b)) => Some((true, b.0, b.1)), (a, None) => a.map(|a| (false, a.0, a.1)) }
    }
    fn class_of(ready: bool, len: usize) -> usize { ready as usize * 4 + match len { 0..=4 => 0, 5..=8 => 1, 9..=20 => 2, _ => 3 } }
    fn promising(&self) -> bool { self.find().is_some_and(|(r, _, len)| self.rate[Self::class_of(r, len)] > 0.4) }
    /// Up to `most` tokens that followed the best earlier match. `class` says which rate applies.
    pub(crate) fn guess(&mut self, most: usize) -> Vec<u32> {
        let Some((ready, at, len)) = self.find() else { return vec![] };
        self.following = ready.then_some((at, len));
        self.class = Self::class_of(ready, len);
        // each further token only as long as the chance that all before it are right pays for its work
        let (mut n, mut all) = (0, self.rate[self.class]);
        while n < most && (n < DRAFTS || all > 0.35) { n += 1; all *= self.rate[self.class]; }
        let from = if ready { &self.ready.text } else { &self.said.text };
        from[at..(at + n).min(from.len())].iter().copied().take_while(|&t| word(t) == t).collect()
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
    #[test] fn every_part_is_calculated_once() {
        for n in 1..=12 { for parts in [maths::PARTS, maths::PIECES] {
            let mut seen = vec![0; n * parts];
            for j in 0..n * parts { let (u, q) = part_of(j, n, parts); assert!(u < n && q < parts); if parts % 2 == 0 { assert_eq!(q % 2, j % 2); } seen[u * parts + q] += 1; }
            assert!(seen.iter().all(|&x| x == 1), "{n} experts in {parts} parts");
        } }
    }
    #[test] fn copies_from_prepared_text() {
        let mut l = Lookup::default();
        l.sources(&[5, 6, 7, 8, 9, 10, u32::MAX, 20, 21, 22, 23, u32::MAX]);
        l.start(&[1, 2, 5, 6], 7);
        assert_eq!(l.guess(3), [8, 9, 10]);
        assert_eq!(l.class, 4);
        l.push(8); l.push(9);
        assert_eq!(l.guess(3), [10]); // not into the next text
        // the same texts and one more: what is there stays, and is found as before
        l.sources(&[5, 6, 7, 8, 9, 10, u32::MAX, 20, 21, 22, 23, u32::MAX, 30, 31, 32, 33, u32::MAX]);
        assert_eq!(l.ready.text.len(), 7 + 5 + 5);
        for t in [30, 31, 32] { l.push(t); }
        assert_eq!(l.guess(3), [33]);
        l.sources(&[]);
        assert!(l.guess(3).is_empty() && l.ready.text.is_empty());
        // the chat itself wins if it matches as well
        l.start(&[5, 6, 7, 40, 41, 42, 5, 6], 7);
        l.sources(&[5, 6, 7, 8, u32::MAX]);
        assert_eq!(l.guess(1), [40]);
    }
    #[test] fn editing_the_tail_restores_previous_trigrams() {
        let mut r = Runs::default();
        let mut check = |text: &[u32]| {
            r.update(text);
            let mut reference = Runs::default();
            for &t in text { reference.push(t); }
            assert_eq!(r.text, reference.text);
            assert_eq!(r.head, reference.head);
            assert_eq!(r.prev, reference.prev);
        };
        let file = [1, 2, 1, 2, 1, 2, 1, 2, 1, u32::MAX, 1, 2, 1, 2, 1];
        check(&file);
        check(&file[..9]);
        check(&file);
        check(&[1, 2, 1, 2, 1, 2, 1, 2, 5, 2, 1]);
        for n in (0..=file.len()).rev() { check(&file[..n]); }
        check(&[1, 1, 1, 1]);
        check(&[2, 2]);
    }
    #[test] fn follows_the_file_through_repeated_code() {
        let mut l = Lookup::default();
        let shared = (100..150).collect::<Vec<_>>();
        let mut text = vec![40, 41, 42];
        text.extend(&shared);
        text.push(900);
        for n in 0..32 { text.extend(&shared); text.push(1000 + n); }
        text.push(u32::MAX);
        l.sources(&text);
        l.start(&[40, 41], 42);
        assert_eq!(l.guess(2), [100, 101]);
        for chunk in shared.chunks(3) {
            assert_eq!(l.guess(chunk.len()), chunk);
            for &t in chunk { l.push(t); }
        }
        assert_eq!(l.guess(1), [900]);
        l.push(999);
        assert_eq!(l.following, None);
        l.sources(&[40, 41, 42, 900, u32::MAX]);
        l.start(&[40, 41], 42);
        assert_eq!(l.guess(3), [900]);
        l.push(900);
        assert!(l.guess(3).is_empty());
        l.start(&[1, 2], 3);
        assert_eq!(l.following, None);
    }
    #[test]
    fn experts_change_places_within_their_class() {
        let one = Sizes::one(10);
        let (want, have) = (vec![(0.9, 7), (0.8, 5), (0.7, 6)], vec![(0.1, 3), (0.2, 0)]);
        assert_eq!(pairs(want.clone(), have, &one, |_| 0), [((0.9, 7), (0.1, 3)), ((0.8, 5), (0.2, 0))]);
        assert_eq!(lent(&one, 8192), 0);
        // two classes; slots 0 and 1 have room for any expert, the pattern begins after them
        let (class, s) = Sizes::of(&[4096, 8192, 4096, 8192, 4096, 8192, 4096, 8192]);
        let s = s.after(2);
        let have: Vec<(f32, usize)> = (2..8).map(|i| (i as f32 / 100.0, i)).collect();
        let p = pairs(want, have, &s, |e| class[e]);
        assert_eq!(p.len(), 3);
        for (w, h) in &p { assert_eq!(class[w.1], s.class(h.1)); }
        assert!(p[0].1.1 < p[1].1.1); // the hottest gets the coldest
        assert_eq!((lent(&s, 100), lent(&s, 1 << 20)), (0, (MAX_PARTS - PARTS) * STAGE * 8192));
    }
    #[test] fn draft_experts_give_way_last() {
        let main = MOE * EXPERTS;
        let mut c = Cache { prior_weight: PRIOR, calibrating: None, table: vec![-1; ALL], slots: vec![-2, 0, 1, main as i32, main as i32 + 1], heat: vec![0.0; ALL], prior: vec![0.0; ALL], last: vec![0; ALL], pass: 1, stage: vec![], staged: vec![], ahead: vec![], lone: 1..2 };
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
    #[test] fn kv_plan_sizes_format_blocks() {
        let (f16, int8, four, idx) = (90usize << 20, 53_739_520usize, 34_078_720usize, 2_621_440usize);
        assert_eq!(pow2_le(0), 0); assert_eq!((pow2_le(1), pow2_le(7), pow2_le(8)), (1, 4, 8));
        let p = |ctx, spill, window, chunk, arena, block, idxb, name| kv_plan(ctx, chunk, spill, window, |_| 0, arena, 4096, block, idxb, name);
        let (zero, c) = p(1 << 16, 0, 0, 16384, 1 << 30, f16, idx, "f16").unwrap();
        assert_eq!((zero.win, zero.spill_blocks, zero.spill_bytes, c), (0, 0, 0, 16384));
        assert!(p(1 << 16, f16 - 1, 0, 16384, 1 << 30, f16, idx, "f16").unwrap_err().contains("90.00 MiB"));
        let (one, _) = p(1 << 16, f16, 0, 16384, 1 << 30, f16, idx, "f16").unwrap();
        assert_eq!((one.spill_blocks, one.spill_bytes), (1, f16));
        // 1 GiB rounds to different block counts for each Qwen4 format.
        for (name, block, want) in [("f16", f16, 11), ("int8", int8, 19), ("nvfp4", four, 31), ("q4", four, 31)] {
            let (plan, _) = p(1 << 16, 1 << 30, 0, 16384, 1 << 30, block, idx, name).unwrap();
            assert_eq!(plan.spill_blocks, want, "{name}");
        }
        // NemoChonk: 32 MiB vertex blocks with its 8 MiB indexer stack.
        let nemo = |spill, window, arena| p(1 << 16, spill, window, 16384, arena, 32 << 20, 8 << 20, "f16");
        assert!(nemo((32 << 20) - 1, 0, 1 << 30).is_err());
        assert_eq!(nemo(32 << 20, 0, 1 << 30).unwrap().0.spill_blocks, 1);
        let arena = 8 * f16 + idx + (8 << 20);
        let (a, c) = p(1 << 16, f16, 0, 16384, arena, f16, idx, "f16").unwrap();
        assert_eq!((a.win, a.win_mask, c), (8, 7, 16384));
        assert!(p(1 << 16, f16, 6, 16384, arena, f16, idx, "f16").is_err());
        assert_eq!(p(1 << 16, f16, 8, 16384, arena, f16, idx, "f16").unwrap().0.win, 8);
        assert!(p(1 << 16, f16, usize::MAX, 16384, arena, f16, idx, "f16").is_err());
        let tight = 4 * f16 + idx + (8 << 20);
        let (t, c) = p(1 << 16, f16, 0, 16384, tight, f16, idx, "f16").unwrap();
        assert_eq!((t.win, c), (4, 8192));
        // plenty of VRAM and a long context: still 8 blocks, unless more are asked for
        assert_eq!(p(1 << 19, 6 << 30, 0, 16384, 16 << 30, f16, idx, "f16").unwrap().0.win, 8);
        assert_eq!(p(1 << 19, 6 << 30, 32, 16384, 16 << 30, f16, idx, "f16").unwrap().0.win, 32);
    }
    #[test] fn parked_branch_keeps_the_first_streamed_blocks() {
        let (kvkvb, idxb) = (80usize, 20usize);
        let kv = (0..3).map(|i| {
            let mut image = vec![i + 1; idxb];
            image.extend(std::iter::repeat_n(i + 11, kvkvb));
            Arc::new(image)
        }).collect();
        let p = Parked { tokens: vec![0; 3 * KV_POS], kv, state: Arc::default(),
            marks: vec![(KV_POS + 1, false, Arc::default())], used: 0 };
        let b = p.branch(KV_POS + 1);
        assert_eq!(b.tokens.len(), KV_POS + 1);
        assert_eq!(b.kv.len(), 2);
        for (i, image) in b.kv.iter().enumerate() {
            assert!(Arc::ptr_eq(image, &p.kv[i]));
            assert!(image[..idxb].iter().all(|&x| x == i as u8 + 1));
            assert!(image[idxb..].iter().all(|&x| x == i as u8 + 11));
        }
    }
    #[test] fn parked_branch_keeps_the_last_full_blocks() {
        // GPU pages grow downwards. Snapshots always use logical order.
        let kv = (20..=22).rev().map(|b| Arc::new(vec![b; 100])).collect();
        let p = Parked { tokens: vec![0; 3 * KV_POS], kv, state: Arc::default(),
            marks: vec![(KV_POS + 1, false, Arc::default())], used: 0 };
        let b = p.branch(KV_POS + 1);
        assert_eq!(b.kv, [Arc::new(vec![22; 100]), Arc::new(vec![21; 100])]);
    }
}
