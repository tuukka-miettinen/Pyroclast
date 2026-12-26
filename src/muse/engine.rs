// The engine for Muse Glimmer: one sequence, one GPU, every weight in VRAM.
//
// Writing: a pass runs up to WIDEST tokens at once, the last real one and guesses for those after it. Reading the weights takes the
// time, not the tokens, so guesses are nearly free. The model draws its own token at every position; a guess only counts if it is
// that very token, so guessing changes the speed and never the text. The draft model's guesses branch where it is not sure.
// Three of four blocks see the last WINDOW tokens only and keep them in a ring; going back further takes a checkpoint in RAM.
use super::draft::{Draft, BLOCK, DKEYS, QKV, RANK, TAPS};
use super::kvq::Form;
use super::model::*;
use crate::grammar::Rules;
use crate::hip::{self, Event, Kernel, Module, Ptr, Relay, Stream};
use crate::mem;
use crate::muse::eyes::{Eyes, MOST};
use crate::picture::{Picture, Reader};
use crate::tok::muse::IMG;
use crate::qwen4::engine::{pick, Lookup, Repeats};
use crate::run::{Kv, Options, Sampling, Stats};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
use std::sync::Arc;
use std::time::Instant;

pub const WIDEST: usize = 16; // most tokens in one pass: the rows of a matrix operand
const CHUNK: usize = 1024; // prompt tokens per pass
const LONG_CHUNK: usize = 1536; // reads 2% faster, but its buffers take the room of 7000 tokens of context: only if ROOMY are left. 2048: 1% more, for as much again
const ROOMY: usize = 262144;
const TALL: usize = 768; // tokens in a chunk from which groups of 256 rows are faster than those of 128
const BATCH: usize = 128; // of them per attention launch
const PARTS: usize = 8; // FA_SPLIT in kernels/muse.cpp
const PROMPT_BATCH: usize = 512; // the same two for prompts: PA_SPLIT, and tokens
const PROMPT_PARTS: usize = 2;
const LOGITS: usize = 262144; // floats per row of logits; those past the vocabulary are never drawn
const DRAWN: usize = 8; // rows per launch of the drawing kernels
const PENALIZED: usize = 1 << 16; // ENTRIES in kernels/sample.h
const DOWN_PARTS: usize = 3; // groups that share the columns of `down`; its 208 groups of rows alone would leave the GPU half idle
const MIX_ROWS: usize = 32; // 16 MIX_Q in kernels/mix.h
const UNITS: usize = 64; // most units of a chat in attention: BATCH * PARTS results have room for 16 tokens
const NARROW: usize = 8; // tokens for which its faster kernels do
const MIDDLE_SCALE: f32 = 16.0; // 1 / MID in kernels/muse.cpp
const SLOT: usize = KEYS * 2; // bytes of the keys, and of the values, of one position in one block
const SLIDING: usize = LAYERS / 4 * 3;
const HELD: usize = (WINDOW + 32) * 2 * SLOT * SLIDING; // bytes of a checkpoint; the draft model needs DHELD more
const LEAST: f32 = 0.02; // chance that a guess and all before it are right
const FLAT: f32 = 0.7; // the draft model is surer than it is right: its scores are taken this much flatter
const LONG_PREFIX: usize = 65536;
const DSLOT: usize = DKEYS * 2;
const DHELD: usize = (WINDOW + 32) * 2 * DSLOT * TAPS.len();
const SPLIT: usize = 8; // DSPLIT in kernels/dflash.h

// Each extra branch attends to the whole prefix in 13 layers. On the
// 7900 XTX it pays to propose fewer branches once that prefix is long.
// Only the draft uses these scores. The target still verifies each token.
fn draft_scores(trim: bool, pos: usize) -> (f32, f32) {
    if trim && pos >= LONG_PREFIX { (0.6, 0.09) } else { (FLAT, LEAST) }
}

// A changed question can reach past the last full chunk. The ordinary
// checkpoint spacing can evict the entire preceding 32K on long prompts.
// Retain the chunk boundary two attention windows before the end, using
// the same pool of buffers. Do not split a chunk just to take a snapshot.
fn tail_mark(end: usize, rest: usize, chunk: usize) -> bool {
    end >= LONG_PREFIX && rest <= 2 * WINDOW && 2 * WINDOW < rest + chunk
}

// Streamed full-context KV: 4096-position blocks, a power-of-two window in VRAM, older blocks in page-locked RAM.
const KV_POS: usize = 4096;
const FULL_LAYERS: usize = LAYERS - SLIDING;
const NO_PREFETCH: usize = usize::MAX;
fn pow2_le(n: usize) -> usize { if n == 0 { 0 } else { 1 << (usize::BITS - 1 - n.leading_zeros()) } }
fn full_index(layer: usize) -> usize { layer / 4 }

// ---------------------------------------------------------------- kernel arguments (same layout as in kernels/)
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, s: Ptr, x: Ptr, sx: Ptr, y: Ptr, sy: Ptr, t: i32, k: i32, n: i32, stride: i32, scale: f32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct FormatMat { w: Ptr, rows: i32, fmt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Formats { m: [FormatMat; 3], x: Ptr, y: Ptr, t: i32, k: i32, stride: i32, limit: i32, scale: f32, parts: i32, bend: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, h: Ptr, plain: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct EmbedMix { table: Ptr, ids: Ptr, h: Ptr, plain: i32, fmt: i32, rows: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Sums { x: Ptr, sx: Ptr, k: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Bf16Mul { w: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Turn { y: Ptr, wy: Ptr, h: Ptr, wx: Ptr, x: Ptr, sx: Ptr, tap: Ptr, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Tree { way: [u64; WIDEST], depth: [u8; WIDEST], on: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Kept { k: Ptr, v: Ptr, ring: i32, width: i32, from: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Move { kept: Ptr, way: u64, pos: i32, n: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Attn { y: Ptr, wq: Ptr, wk: Ptr, turns: Ptr, k: Ptr, v: Ptr, q: Ptr, part: Ptr, dots: Ptr, x: Ptr, sx: Ptr, pos: i32, window: i32, ring: i32, t: i32, tree: Tree }
#[repr(C)] #[derive(Clone, Copy)] struct AttnS { a: Attn, old: Ptr, first_pos: u32, pad: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Conv { x: Ptr, dyns: Ptr, base: Ptr, o: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Mix { y: Ptr, dyns: Ptr, base: Ptr, h: Ptr, wx: Ptr, x: Ptr, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { y: Ptr, wq: Ptr, wk: Ptr, turns: Ptr, k: Ptr, v: Ptr, q: Ptr, part: Ptr, dots: Ptr, x: Ptr, pos: i32, from: i32, ring: i32, stride: i32, heads: i32, tree: i32, depth: [u8; WIDEST] }
#[repr(C)] #[derive(Clone, Copy)] struct Pick { logits: Ptr, seg: Ptr, cand: Ptr, unary: Ptr, gate: Ptr, prev: Ptr, next: Ptr, ids: Ptr, host_ids: Ptr, host_scores: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Flag { flag: Ptr, v: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct Top { v: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, out: Ptr, stride: i32, n0: i32, inc: i32, level: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Sample { logits: Ptr, red: Ptr, list: Ptr, token: Ptr, out: Ptr, seq: u32, mode: i32, top_k: i32, inv_temp: f32, top_p: f32, min_p: f32, u: [f32; DRAWN] }
#[repr(C)] #[derive(Clone, Copy)] struct Adjust { logits: Ptr, list: Ptr, n: [i32; DRAWN], rep: f32 }
#[repr(C, align(64))] struct Out { seq: AtomicU32, token: u32, overflow: u32, max_logit: f32 }

macro_rules! kernels { ($($n:ident)*) => { struct Kernels { $($n: Kernel,)* } impl Kernels { fn new(m: &Module) -> Kernels { Kernels { $($n: m.get(stringify!($n)),)* } } } } }
kernels! { d_mul_q8 d_mul_k4 d_mul_k6 d_head d_head_k4 d_ffn1 p_mul_q8 p_mul_k4 p_mul_k6 p_ffn1 p_mul_q8_tall p_mul_k4_tall p_mul_k6_tall p_ffn1_tall d_mix d_mix_ffn d_mix8 d_mix8_ffn p_mix p_mix_ffn m_embed_bf16 m_embed_mix p_turn p_attn p_attn_s p_sum m_embed m_embed_k4 m_sums m_turn a_prep a_flash a_flash_s a_sum a_long a_long_sum m_move t_hist t_pick t_count t_emit s_adjust s_max s_gum s_sum s_pick f_mul f_mul_wide f_ffn f_mul_k4 f_mul_wide_k4 f_ffn_k4 f_head f_head_k4 f_mul_bf16 f_conv f_turn f_prep f_attn f_join f_top f_pick f_score f_score_bf16 d_flag v_put }

/// The kernels for keys and values with fewer bits, in the blocks that see everything.
struct Less { prep: Kernel, long: Kernel, long_sum: Kernel, prompt: Kernel, prompt_sum: Kernel, flash_s: Kernel, sum: Kernel, prompt_s: Kernel, moves: Kernel }
impl Less {
    fn new(m: &Module, kv: Kv) -> Option<Less> {
        let of = match kv { Kv::F16 => return None, Kv::Int8 => "i8", Kv::K6v4 => "k6", _ => "q4" };
        let g = |n: &str| m.get(&format!("{n}_{of}"));
        Some(Less { prep: g("a_prep"), long: g("a_long"), long_sum: m.get("a_long_sum_back"), prompt: g("p_attn"), prompt_sum: m.get("p_sum_back"), flash_s: g("a_flash_s"), sum: m.get("a_sum_back"), prompt_s: g("p_attn_s"), moves: g("m_move") })
    }
}

/// No branches: every token follows the one before it.
const LINE: Tree = Tree { way: [0; WIDEST], depth: [0; WIDEST], on: 0, pad: 0 };
impl Tree {
    /// Of a token and the guesses after it, each with the row it follows.
    fn of(guess: &[(u32, usize)]) -> Tree {
        let mut a = LINE;
        for (i, &(_, from)) in guess.iter().enumerate() {
            let (row, depth) = (i + 1, a.depth[from] + 1);
            a.depth[row] = depth;
            a.way[row] = a.way[from] | (row as u64) << (4 * depth);
            a.on |= (from != i) as i32;
        }
        a
    }
    fn deep(&self, row: usize) -> usize { self.depth[row] as usize }
}

/// Seconds that a guess with its pass takes, for passes of up to NARROW tokens and for wider ones, as measured while writing. More
/// guesses come true in a wide pass, but it takes longer: where the draft model is unsure, a narrow one gives more tokens a second.
/// Which it is changes nothing in the text.
#[derive(Default)]
struct Pace { sec: [f64; 2], seen: [u32; 2] }
impl Pace {
    const TRIES: u32 = 3; // of each kind before they are compared
    fn learn(&mut self, n: usize, sec: f64) {
        let (i, other) = if n <= NARROW { (0, 1) } else { (1, 0) };
        self.seen[i] += 1;
        let old = self.sec[i];
        // the first ones after a pause are slow, and now and then one waits for another program
        self.sec[i] = if self.seen[i] <= Self::TRIES { if old == 0.0 { sec } else { old.min(sec) } } else { old + 0.05 * (sec.min(old * 1.5) - old) };
        // what makes one kind slower, like a longer chat, does the same to the other
        if self.seen[0] > Self::TRIES && self.seen[1] > Self::TRIES { self.sec[other] *= self.sec[i] / old; }
    }
    /// Are `few` expected tokens from a narrow pass better than `many` from a wide one?
    fn narrow(&self, few: f32, many: f32) -> bool {
        match (self.seen[0] < Self::TRIES, self.seen[1] < Self::TRIES) { (_, true) => false, (true, _) => true, _ => few as f64 * self.sec[1] >= many as f64 * self.sec[0] }
    }
}

/// How many keys a group of a_long takes in a chat of this length: always the same between two powers of two, so that a token's result
/// does not depend on where its pass began.
fn unit(pos: usize) -> usize { ((pos + 1).next_power_of_two() / UNITS).max(128) }
/// Tokens that fit into a pass that begins at `pos`: it must not go past a length where the unit changes.
fn room_to_step(pos: usize) -> usize { let next = (pos + 1).next_power_of_two(); if unit(next) == unit(pos) { usize::MAX } else { next - pos } }

/// Buffers for one pass.
struct Scratch { h: Ptr, x: Ptr, y: Ptr, mid: Ptr, q: Ptr, att: Ptr, part: Ptr, dots: Ptr, sx: Ptr, sums: Ptr, logits: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, list: Ptr, red: Ptr, token: Ptr, turns: Ptr }
struct Checkpoint { pos: usize, buf: *mut u8, base: bool, seen: usize } // base: where other conversations are likely to branch off

/// A conversation set aside in RAM: the keys and values of the blocks that see everything, and its newest checkpoints, the last one
/// at its end. All of it page-locked, so that it comes back at the speed of the bus.
struct Parked { tokens: Vec<u32>, kv: *mut u8, size: usize, marks: Vec<Checkpoint>, used: u64 }

/// The draft model at work. `seen`: positions whose keys its rings hold; `top`: the end of all it has written.
struct Flash {
    d: Draft, kv: Vec<(Ptr, Ptr)>, taps: Ptr, pad: Ptr, seen: (usize, usize), top: usize,
    ids: *mut u32, best: *mut u32, scores: *mut f32, flag: *mut u32, seq: u32, trim_long: bool,
}

pub struct Engine {
    #[cfg(target_os = "linux")]
    hotspot: Option<crate::thermal::Pacer>,
    flash: Option<Flash>,
    m: Model,
    k: Kernels,
    _module: Module,
    main: Stream,
    sc: Scratch,
    kv: Vec<(Ptr, Ptr)>, // keys and values of every block
    ctx: usize,
    ring: usize,         // positions the blocks with a window keep
    win: usize,          // streamed: blocks of full-context KV kept in VRAM; 0 = off
    win_mask: u32,
    first: usize,        // streamed: oldest full-context block in the window (0..first are in the spill)
    spill_host: *mut u8,
    spill_blocks: usize,
    spill_per_layer: usize,
    spill_copy: Stream,
    spill_src: Relay,
    spill_dst: Relay,
    stage_bufs: [Ptr; 2],
    stage_ready: [Relay; 2],
    stage_free: [Relay; 2],
    stage_parity: usize,       // buffer of full layer 0 in the next graph
    stage_prefetched: usize,   // spilled blocks already copied for the next graph's layer 0, or NO_PREFETCH
    tree: Tree,          // how the tokens of the pass follow each other
    kept_less: (Ptr, u32), // the same for blocks whose keys and values have fewer bits
    form: Form, less: Option<Less>,
    kept: (Ptr, u32),    // for m_move: what belongs to the keys of every block, and the draft model's
    held: (usize, usize), // from .. to: the positions their rings hold now
    tokens: Vec<u32>,    // everything the caches have seen
    marks: Vec<Checkpoint>,
    spare: Vec<*mut u8>,
    pictures: Vec<(usize, Arc<Picture>)>, // of the next prompt, with the positions they start at
    eyes: Option<(Eyes, Stream, hip::Ferry)>,
    weights_copy: *mut u8, // a copy in RAM of the weights on the model's `desk`, once there has been a picture
    parked: Vec<Parked>,
    clock: u64,
    splits: Vec<usize>,  // positions of the next prompt to keep a checkpoint at
    h_ids: *mut u32,     // by position; the ids of a decode pass come after the last one
    outs: *mut Out,
    h_adjust: *mut [u32; 2], // WIDEST lists of PENALIZED entries; allocated when first needed
    step: u32,
    ev: [Event; 4],
    look: Lookup,
    pace: Pace,
    usual: std::ops::Range<u32>,
    cancel: Arc<AtomicBool>,
    opt: Options,
    own: usize,
    stats: Stats,
    times: [f64; 6],
}
unsafe impl Send for Engine {}

fn p<T>(x: *mut T) -> Ptr { x as Ptr }
/// The token itself, or <|patch|> for a stand-in that only marks a part of a picture.
fn word(t: u32) -> u32 { if (t as usize) < VOCAB { t } else { IMG } }
fn groups(n: usize, per: usize) -> u32 { n.div_ceil(per) as u32 }
/// Waits for the GPU's answer without giving the core away; a pass takes about 20 ms, so it rests while there is time.
fn wait(o: &Out, seq: u32) { let t = Instant::now(); while o.seq.load(Acquire) != seq { if t.elapsed().as_millis() > 2000 { std::thread::yield_now(); } else { std::hint::spin_loop(); } } }

impl Engine {
    pub fn new(m: Model, draft: Option<Draft>, opt: Options) -> Result<Engine, String> {
        let form = Form::of(opt.kv)?;
        let trim_long = draft.is_some() && match std::env::var("PYROCLAST_MUSE_LONG_DRAFT").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("0") => false,
            Ok("1") => true,
            _ => return Err("PYROCLAST_MUSE_LONG_DRAFT must be 0 or 1".into()),
        };
        hip::bind_thread();
        #[cfg(target_os = "linux")]
        let hotspot = crate::thermal::Pacer::from_env(&hip::gpu().pci)?;
        if crate::hip::gpu().rdna4() || crate::hip::gpu().rdna2() { crate::probe::matrix_units()?; } // rather no answer than a wrong one
        let module = Module::load(hip::gpu().muse())?;
        let k = Kernels::new(&module);
        let own = std::cell::Cell::new(m.vram + draft.as_ref().map_or(0, |d| d.vram));
        let budget = opt.card.saturating_sub((opt.reserve * (1u64 << 30) as f64) as usize);
        let each = MIDDLE * 2 + H * 6 + QKGV * 4 + 2 * SLIDING * SLOT + draft.as_ref().map_or(0, |d| TAPS.len() * H * 2 + 2 * d.layers.len() * DSLOT); // what a token of a chunk takes
        let left = budget.saturating_sub(own.get()).min(hip::mem_info().0.saturating_sub(256 << 20)).saturating_sub((64 << 20) + (WINDOW + LONG_CHUNK) * each);
        let roomy = left / (FULL_LAYERS * form.both()) >= ROOMY.min(opt.ctx).min(m.ctx);
        let chunk = opt.chunk.clamp(256, if roomy { LONG_CHUNK } else { CHUNK });
        let get = |n: usize| -> Result<Ptr, String> { let n = n.next_multiple_of(256); own.set(own.get() + n); hip::try_malloc(n).map_err(|e| format!("not enough VRAM: {e}")) };
        // queries and the attention's result are done with when the middle of the feed-forward is written: they share its memory
        let mid = get(chunk * MIDDLE * 2)?;
        let sc = Scratch {
            h: get(chunk * H * 4)?, x: get(chunk * H * 2)?, y: get(chunk * QKGV * 4)?, mid, q: mid, att: mid + (chunk * ATT * 4) as Ptr,
            part: get(BATCH * PARTS * ATT * 4)?, dots: get(BATCH * PARTS * HEADS * 8)?, sx: get(TAPS.len() * H / 32 * 16 * 4)?, sums: get(MIDDLE / 32 * 16 * 4)?,
            logits: get(WIDEST * LOGITS * 4)?, hist: get(WIDEST * 2048 * 4)?, meta: get(WIDEST * 16)?, cnt: get(WIDEST * 1024)?, list: get(WIDEST * 2048 * 4)?, red: get(WIDEST * 2048)?, token: get(256)?, turns: get(HD / 2 * 8)?,
        };
        let ring = (WINDOW + chunk + 32).next_multiple_of(16);
        let mut kv = vec![(0, 0); LAYERS];
        for (i, x) in kv.iter_mut().enumerate() { if !full(i) { *x = (get(ring * SLOT)?, get(ring * SLOT)?); } }
        let mut flash = None;
        if let Some(d) = draft {
            if trim_long { eprintln!("  Muse DFlash: prune low-probability branches from {LONG_PREFIX} tokens"); }
            let mut kv = vec![];
            for _ in 0..d.layers.len() { kv.push((get(ring * DSLOT)?, get(ring * DSLOT)?)); }
            flash = Some(Flash {
                d, kv, taps: get(chunk * TAPS.len() * H * 2)?, pad: get(1 << 18)?, seen: (0, 0), top: 0,
                ids: hip::try_host_alloc(4096, true)? as _, best: hip::try_host_alloc(4096, true)? as _,
                scores: hip::try_host_alloc(BLOCK * RANK * 4, true)? as _, flag: hip::try_host_alloc(4096, true)? as _,
                seq: 0, trim_long,
            });
        }
        let gib = |n: usize| n as f64 / (1u64 << 30) as f64;
        let mib = |n: usize| n as f64 / (1u64 << 20) as f64;
        let room = budget.saturating_sub(own.get()).min(hip::mem_info().0.saturating_sub(256 << 20));
        let mut win = 0usize;
        let mut win_mask = 0u32;
        let mut spill_blocks = 0usize;
        let mut spill_per_layer = 0usize;
        let mut spill_host: *mut u8 = std::ptr::null_mut();
        let mut stage_bufs = [0 as Ptr; 2];
        let ctx: usize;
        if opt.kv_spill == 0 {
            ctx = (room / (FULL_LAYERS * form.both())).min(opt.ctx).min(m.ctx) / 1024 * 1024;
            if ctx < 8192 { return Err(format!("not enough VRAM: the model takes {:.1} GiB, and with {:.1} GiB left for other programs there is room for {ctx} tokens only (8192 are needed). Close other programs or use a smaller --reserve", gib(own.get()), opt.reserve)); }
            let bytes = FULL_LAYERS * ctx * form.both();
            if ctx < opt.ctx.min(m.ctx) {
                eprintln!("  graphics memory: {:.1} GiB, less {:.1} for other programs (--reserve) and {:.1} for the model and its working memory: {:.1} are left for the chat, {ctx} of {} tokens. Every GiB more holds {} more",
                    gib(opt.card), opt.reserve, gib(own.get()), gib(bytes), opt.ctx.min(m.ctx), (1 << 30) / (FULL_LAYERS * form.both()) / 1000 * 1000);
            }
            // Each block its own piece: if Windows finds no room for all of them on the card, it moves whole pieces to system RAM.
            for (_, x) in kv.iter_mut().enumerate().filter(|x| full(x.0)) { *x = (get(ctx * form.k)?, get(ctx * form.v)?); }
        } else {
            let (layer_block, block) = (KV_POS * form.both(), FULL_LAYERS * KV_POS * form.both()); // K then V of one full layer in a block of positions; all of them
            spill_blocks = opt.kv_spill / block;
            if spill_blocks == 0 { return Err(format!("--kv-spill is smaller than one spill block ({:.2} MiB for --kv {})", mib(block), opt.kv.name())); }
            let spill_bytes = spill_blocks.checked_mul(block).ok_or("--kv-spill is too large")?;
            let want = if opt.kv_window > 0 { pow2_le(opt.kv_window).max(1) } else { 0 };
            let min_win = 1 + chunk.div_ceil(KV_POS);
            let ctx_blocks = opt.ctx.min(m.ctx).div_ceil(KV_POS).max(1);
            let afford = room / block;
            if want > 0 {
                win = want;
                if win > afford { return Err(format!("--kv-window {}: at most {afford} blocks of {:.2} MiB fit in VRAM for the window with --kv {}", opt.kv_window, mib(block), opt.kv.name())); }
                if win < min_win { return Err(format!("--kv-window {}: {win} blocks (a power of two) is fewer than --chunk {chunk} needs in the window ({min_win} blocks)", opt.kv_window)); }
            } else {
                // Keep the most context, then the largest window that fits its two staging buffers.
                let mut best = (0usize, 0usize);
                let mut w = pow2_le(ctx_blocks.max(min_win.next_power_of_two()));
                while w >= min_win {
                    if let Some(bytes) = w.checked_mul(block).filter(|&bytes| bytes <= room) {
                        let stage_each = (room - bytes) / (2 * layer_block);
                        let max_vram = (w + stage_each).saturating_mul(KV_POS);
                        let max_spill = (w + spill_blocks).saturating_mul(KV_POS);
                        let c = opt.ctx.min(m.ctx).min(max_vram).min(max_spill) / 1024 * 1024;
                        if c >= 8192 && (c, w) > best { best = (c, w); }
                    }
                    w >>= 1;
                }
                if best.1 == 0 { return Err(format!("not enough VRAM for a streamed KV window: {afford} blocks of {:.2} MiB fit, at least {min_win} are needed with --chunk {chunk} (--kv {})", mib(block), opt.kv.name())); }
                win = best.1;
            }
            win_mask = (win - 1) as u32;
            let window_bytes = win.checked_mul(block).ok_or("--kv-window is too large")?;
            let stage_each = room.saturating_sub(window_bytes) / (2 * layer_block);
            let max_vram = (win + stage_each).saturating_mul(KV_POS);
            let max_spill = (win + spill_blocks).saturating_mul(KV_POS);
            ctx = opt.ctx.min(m.ctx).min(max_vram).min(max_spill) / 1024 * 1024;
            if ctx < 8192 { return Err(format!("not enough VRAM: the model takes {:.1} GiB, and with {:.1} GiB left for other programs there is room for {ctx} tokens only (8192 are needed). Close other programs or use a smaller --reserve", gib(own.get()), opt.reserve)); }
            let (sh, _) = mem::gpu_host(spill_bytes).map_err(|e| format!("--kv-spill {:.2} GiB (--kv {}): {e}", gib(spill_bytes), opt.kv.name()))?;
            spill_host = sh; spill_per_layer = spill_blocks * layer_block;
            let spilled = ctx.div_ceil(KV_POS).saturating_sub(win);
            let stage_bytes = spilled * layer_block;
            let window_base = get(window_bytes)?;
            let (part_k, both) = (win * KV_POS * form.k, win * KV_POS * form.both());
            for (fi, layer) in (0..LAYERS).filter(|&i| full(i)).enumerate() {
                kv[layer] = (window_base + (fi * both) as Ptr, window_base + (fi * both + part_k) as Ptr);
            }
            stage_bufs = if stage_bytes > 0 { [get(stage_bytes)?, get(stage_bytes)?] } else { [0, 0] };
            eprintln!("  KV streaming (--kv {}): window of {} blocks ({:.2} MiB of VRAM, {:.2} MiB blocks), spill of {} blocks ({:.2} GiB of page-locked RAM)", opt.kv.name(), win, mib(window_bytes), mib(block), spill_blocks, gib(spill_bytes));
        }
        let main = Stream::new();
        let spill_copy = if win > 0 { Stream::new() } else { Stream::nowhere() }; // one more stream would share a queue with the others
        let (mut kept, mut kept_less) = (vec![], vec![]);
        let own_keys = kv.iter().enumerate().filter(|x| opt.kv == Kv::F16 || !full(x.0)).map(|(i, &x)| (x, if full(i) { if win > 0 { win * KV_POS } else { ctx } } else { ring }, KEYS));
        if opt.kv != Kv::F16 { for (_, x) in kv.iter().enumerate().filter(|x| full(x.0)) { kept_less.push(Kept { k: x.0, v: x.1, ring: if win > 0 { win * KV_POS } else { ctx } as i32, width: 0, from: 0, pad: 0 }); } }
        for (x, ring, width) in own_keys.chain(flash.iter().flat_map(|f: &Flash| f.kv.iter().map(|&x| (x, ring, DKEYS)))) {
            for from in (0..width).step_by(256) { kept.push(Kept { k: x.0, v: x.1, ring: ring as i32, width: width as i32, from: from as i32, pad: 0 }); }
        }
        let kept_at = get(std::mem::size_of_val(&kept[..]))?;
        main.copy_h2d(kept_at, kept.as_ptr() as _, std::mem::size_of_val(&kept[..]));
        let less_at = if kept_less.is_empty() { 0 } else { get(std::mem::size_of_val(&kept_less[..]))? };
        if less_at != 0 { main.copy_h2d(less_at, kept_less.as_ptr() as _, std::mem::size_of_val(&kept_less[..])); }
        let turns: Vec<f64> = (0..HD / 2).map(|i| 500000f64.powf(-2.0 * i as f64 / HD as f64) / std::f64::consts::TAU).collect();
        main.copy_h2d(sc.turns, turns.as_ptr() as _, HD / 2 * 8);
        let none = vec![f32::NEG_INFINITY; WIDEST * LOGITS];
        main.copy_h2d(sc.logits, none.as_ptr() as _, none.len() * 4);
        main.zero(sc.hist, WIDEST * 2048 * 4);
        main.sync();
        let spare = (0..opt.checkpoints.clamp(2, 8)).map(|_| hip::try_host_alloc(HELD + if flash.is_some() { DHELD } else { 0 }, false)).collect::<Result<_, _>>()?;
        Ok(Engine {
            #[cfg(target_os = "linux")]
            hotspot,
            flash,
            k, main, sc, kv, ctx, ring, win, win_mask, first: 0, spill_host, spill_blocks, spill_per_layer, spill_copy, spill_src: Relay::new(), spill_dst: Relay::new(), stage_bufs, stage_ready: [Relay::new(), Relay::new()], stage_free: [Relay::new(), Relay::new()], stage_parity: 0, stage_prefetched: NO_PREFETCH, tree: LINE, kept: (kept_at, kept.len() as u32), kept_less: (less_at, kept_less.len() as u32), form, less: Less::new(&module, opt.kv), _module: module, held: (0, 0), tokens: vec![], marks: vec![], spare, parked: vec![], clock: 0, pictures: vec![], eyes: None, weights_copy: std::ptr::null_mut(), splits: vec![],
            h_ids: hip::try_host_alloc((ctx + WIDEST) * 4, true)? as _, outs: hip::try_host_alloc(WIDEST * 64, true)? as _, h_adjust: std::ptr::null_mut(),
            step: 0, ev: std::array::from_fn(|_| Event::new()), look: Lookup::default(), pace: Pace::default(), usual: 0..VOCAB as u32, cancel: Arc::default(),
            opt: Options { chunk, park: opt.park.min(opt.ram.map_or(usize::MAX, |r| r / 2)), ..opt }, own: own.get(), m, stats: Stats::default(), times: [0.0; 6],
        })
    }

    // ------------------------------------------------------------ the graph
    /// Block sums of `n` f16 rows of `k` values, for the K4T decode kernels.
    fn sums(&self, x: Ptr, k: usize, n: usize) { self.main.launch(self.k.m_sums, (n as u32, 1), 256, &Sums { x, sx: self.sc.sx, k: k as i32 }); }
    /// Tokens from the RAM table, in the format the model file has.
    fn embed(&self, ids: Ptr, h: Ptr, plain: i32, n: usize) {
        if self.m.table_mix { return self.main.launch(self.k.m_embed_mix, (n as u32, 1), 256, &EmbedMix { table: self.m.table, ids, h, plain, fmt: super::mixed::kernel_format(self.m.table_ty) as i32, rows: VOCAB as i32, pad: 0 }); }
        let k = match self.m.table_ty { crate::gguf::Q4_K => self.k.m_embed_k4, crate::gguf::BF16 => self.k.m_embed_bf16, _ => self.k.m_embed };
        self.main.launch(k, (n as u32, 1), 256, &Embed { table: self.m.table, ids, h, plain });
    }
    /// Tall groups for a prompt's products? Only on the chip they were measured on (RX 7900). For mixed formats they are 9% slower.
    fn tall(&self, n: usize) -> bool { n >= TALL && hip::gpu().chip == "gfx1100" && !hip::gpu().rdna4() && !hip::gpu().rdna2() }
    /// y = W x for `n` tokens; `sx`: the sums of x, for formats that need them.
    #[allow(clippy::too_many_arguments)]
    fn mul(&self, m: &Mat, x: Ptr, sx: Ptr, y: Ptr, n: usize, scale: f32, prompt: bool) {
        use crate::gguf::{Q4_K, Q8_0};
        let k = &self.k;
        let [q8, k4, k6] = if !prompt { [k.d_mul_q8, k.d_mul_k4, k.d_mul_k6] } else if self.tall(n) { [k.p_mul_q8_tall, k.p_mul_k4_tall, k.p_mul_k6_tall] } else { [k.p_mul_q8, k.p_mul_k4, k.p_mul_k6] };
        let k = match m.ty { Q8_0 => q8, Q4_K => k4, _ => k6 };
        let sx = if !prompt && m.ty == Q4_K && sx == 0 { self.sums(x, m.k, n); self.sc.sx } else { sx };
        self.launch_mul(k, m, Mul { w: m.w, s: m.s, x, sx, y, sy: 0, t: n as i32, k: m.k as i32, n: m.n as i32, stride: m.rows as i32, scale, parts: if m.k == MIDDLE && !prompt { DOWN_PARTS as i32 } else { 1 } }, prompt);
    }
    /// y = W x with matrices of any formats, up to three one under the other. `bend`: for the output head.
    #[allow(clippy::too_many_arguments)]
    fn mix(&self, m: &[Mat], x: Ptr, y: Ptr, stride: usize, n: usize, scale: f32, prompt: bool, bend: bool) {
        let parts = if m[0].k == MIDDLE && !prompt { DOWN_PARTS } else { 1 };
        let a = self.mix_args(m, x, y, stride, n, scale, parts, bend);
        let rows = m.iter().map(|m| m.n).sum();
        assert_eq!(m[0].k / 32 % (8 * parts), 0, "columns would be left out");
        if prompt { let (g, first) = hip::tiles(n, rows); return self.main.launch(self.k.p_mix, g, 128, &Formats { parts: 1 + first as i32, ..a }); }
        self.main.launch(if n <= NARROW { self.k.d_mix8 } else { self.k.d_mix }, (groups(rows, MIX_ROWS), parts as u32), 256, &a);
    }
    #[allow(clippy::too_many_arguments)]
    fn mix_args(&self, m: &[Mat], x: Ptr, y: Ptr, stride: usize, n: usize, scale: f32, parts: usize, bend: bool) -> Formats {
        let mats = std::array::from_fn(|i| m.get(i).map_or(FormatMat { w: 0, rows: 1 << 30, fmt: 0 }, |m| FormatMat { w: m.w, rows: m.n as i32, fmt: super::mixed::kernel_format(m.ty) as i32 }));
        Formats { m: mats, x, y, t: n as i32, k: m[0].k as i32, stride: stride as i32, limit: m.iter().map(|m| m.rows).sum::<usize>() as i32, scale, parts: parts as i32, bend: bend as i32, pad: 0 }
    }
    /// silu(gate x) * up x, the middle of the feed-forward.
    fn mix_ffn(&self, pair: &[Mat; 2], x: Ptr, y: Ptr, n: usize, prompt: bool) {
        let a = self.mix_args(pair, x, y, MIDDLE, n, 1.0, 1, false);
        if prompt { let (g, first) = hip::tiles(n, 2 * MIDDLE); return self.main.launch(self.k.p_mix_ffn, g, 128, &Formats { parts: 1 + first as i32, ..a }); }
        self.main.launch(if n <= NARROW { self.k.d_mix8_ffn } else { self.k.d_mix_ffn }, (groups(MIDDLE, MIX_ROWS), 1), 256, &a);
    }
    // the four products of a block; those of the feed-forward's middle and `down` go by sc.mid
    fn mul_qkgv(&self, b: &Block, sums: bool, n: usize, prompt: bool) {
        let sc = &self.sc;
        match &b.mats { Mats::Same { qkgv, .. } => self.mul(qkgv, sc.x, if sums && b.mats.sums() { sc.sx } else { 0 }, sc.y, n, 1.0, prompt), Mats::Mixed { qkgv, v, .. } => {
            self.mix(qkgv, sc.x, sc.y, QKGV, n, 1.0, prompt, false);
            if let Some(v) = v { self.mix(&[*v], sc.x, sc.y + ((QKGV - KEYS) * 4) as Ptr, QKGV, n, 1.0, prompt, false); }
        } }
    }
    fn mul_out(&self, b: &Block, sums: bool, n: usize, prompt: bool) {
        let sc = &self.sc;
        match &b.mats { Mats::Same { out, .. } => self.mul(out, sc.att, if sums && out.ty == crate::gguf::Q4_K { sc.sx } else { 0 }, sc.y, n, 1.0, prompt), Mats::Mixed { out, .. } => self.mix(&[*out], sc.att, sc.y, H, n, 1.0, prompt, false) }
    }
    fn mul_pair(&self, b: &Block, n: usize, prompt: bool) {
        let sc = &self.sc;
        match &b.mats {
            Mats::Same { pair, .. } => self.launch_mul(if !prompt { self.k.d_ffn1 } else if self.tall(n) { self.k.p_ffn1_tall } else { self.k.p_ffn1 }, pair, Mul { w: pair.w, s: 0, x: sc.x, sx: sc.sx, y: sc.mid, sy: sc.sums, t: n as i32, k: H as i32, n: pair.n as i32, stride: MIDDLE as i32, scale: 1.0, parts: 1 }, prompt),
            Mats::Mixed { pair, .. } => self.mix_ffn(pair, sc.x, sc.mid, n, prompt),
        }
    }
    fn mul_down(&self, b: &Block, n: usize, prompt: bool) {
        let sc = &self.sc;
        match &b.mats { Mats::Same { down, .. } => self.mul(down, sc.mid, sc.sums, sc.y, n, MIDDLE_SCALE, prompt), Mats::Mixed { down, .. } => self.mix(&[*down], sc.mid, sc.y, H, n, MIDDLE_SCALE, prompt, false) }
    }
    fn launch_mul(&self, k: Kernel, m: &Mat, a: Mul, prompt: bool) {
        if prompt { // `parts`, of use to the other kernels, is 2 if the groups go along the rows first
            let high = self.tall(a.t as usize); // `k` is the tall kernel then
            let (g, rows) = hip::tiles(a.t as usize, if high { m.n.div_ceil(2) } else { m.n });
            return self.main.launch(k, g, if high { 256 } else { 128 }, &Mul { parts: 1 + rows as i32, ..a });
        }
        // rows per group, waves that share the columns, lanes: the shapes in kernels/muse.cpp
        let (rows, shares, lanes) = if m.k == MIDDLE { (32, 16, 512) } else if m.ty != crate::gguf::Q8_0 && m.rows == 2 * MIDDLE { (64, 16, 512) } else if m.ty != crate::gguf::Q8_0 { (32, 16, 512) } else if m.rows == VOCAB { (128, 4, 256) } else { (32, 4, 128) };
        assert_eq!(m.k / 32 % (shares * a.parts as usize), 0, "columns would be left out");
        self.main.launch(k, (groups(m.n, rows), a.parts as u32), lanes, &a);
    }
    /// One pass over the `n` tokens whose ids are at `ids`, from position `pos` on. Afterwards sc.x has the input of the output
    /// head, unless `blind`: then only the caches are of interest.
    fn graph(&mut self, ids: Ptr, pos: usize, n: usize, prompt: bool, blind: bool) {
        use crate::gguf::Q4_K;
        let parity = self.stage_parity & 1;
        let (m, s, k, sc) = (&self.m, &self.main, &self.k, &self.sc);
        let t = n as u32;
        let turn = |y: Ptr, wy: Ptr, wx: Ptr, sums: bool, parts: usize, tap: Ptr| s.launch(if prompt { k.p_turn } else { k.m_turn }, (t, 1), if prompt { 224 } else { 256 }, &Turn { y, wy, h: sc.h, wx, x: sc.x, sx: if sums && !prompt { sc.sx } else { 0 }, tap, parts: if prompt { 1 } else { parts as i32 } });
        self.embed(ids, sc.h, 0, n);
        self.place_pictures(pos, n);
        if self.win > 0 && self.first > 0 && self.stage_bufs[0] != 0 && self.stage_prefetched != self.first { self.prefetch_layer(3, parity); }
        self.stage_prefetched = NO_PREFETCH;
        turn(0, 0, m.blocks[0].norm, m.blocks[0].mats.sums(), 1, 0);
        for (i, b) in m.blocks.iter().enumerate() {
            // A whole prompt chunk can keep the card busy for hundreds of
            // milliseconds after the CPU finishes queueing it. Only with
            // pacing enabled, bound the backlog before checking the sensor.
            #[cfg(target_os = "linux")]
            if let Some(pacer) = &mut self.hotspot {
                if prompt && i % 2 == 0 { s.sync(); }
                if prompt || i == 0 { pacer.tick(*s); }
            }
            // Queued work reaches the GPU only when it is handed over: the first blocks go at once.
            if !prompt && matches!(i, 1 | 6 | 20) { s.hand_over(self.ev[3]); }
            // a_sum and m_turn already leave the block sums of sc.att and sc.x, so Q4_K matmuls take them from there
            self.mul_qkgv(b, !prompt, n, prompt);
            let mut old = 0;
            if full(i) && self.win > 0 {
                let fi = full_index(i);
                let cur = (fi + parity) & 1;
                if self.first > 0 && self.stage_bufs[0] != 0 {
                    self.main.wait_event(self.stage_ready[cur].last());
                    old = self.stage_bufs[cur];
                }
                let next = (fi + 1) * 4 + 3;
                if next < LAYERS { self.prefetch_layer(next, (fi + 1 + parity) & 1); }
                else if self.first > 0 && self.stage_bufs[0] != 0 {
                    self.prefetch_layer(3, parity ^ 1);
                    self.stage_prefetched = self.first;
                }
            }
            let window = if full(i) { 1 << 30 } else { WINDOW };
            let ring = if full(i) { if self.win > 0 { self.win * KV_POS } else { self.ctx } } else { self.ring };
            let a = Attn { y: sc.y, wq: b.q_norm, wk: b.k_norm, turns: if full(i) { 0 } else { sc.turns }, k: self.kv[i].0, v: self.kv[i].1, q: sc.q, part: sc.part, dots: sc.dots, x: sc.att, sx: if prompt || b.mats.mixed() { 0 } else { sc.sx }, pos: pos as i32, window: window as i32, ring: ring as i32, t: n as i32, tree: self.tree };
            s.launch(self.prep(i), ((HEADS + KEYH) as u32, t), 128, &a);
            if blind && i + 1 == LAYERS { return; }
            self.look(&a, i, n, prompt, old);
            self.mul_out(b, !prompt, n, prompt);
            turn(sc.y, b.post, b.ffn_norm, !b.mats.mixed(), 1, 0);
            self.mul_pair(b, n, prompt);
            self.mul_down(b, n, prompt);
            let tap = match (&self.flash, TAPS.iter().position(|&l| l == i + 1)) { (Some(f), Some(at)) => f.taps + (at * H * 2) as Ptr, _ => 0 };
            let next_sums = if i + 1 < LAYERS { m.blocks[i + 1].mats.sums() } else { m.head.ty == Q4_K && !m.head.mix };
            turn(sc.y, b.ffn_post, if i + 1 < LAYERS { m.blocks[i + 1].norm } else { m.norm }, next_sums, DOWN_PARTS, tap);
        }
    }
    /// Puts what the picture reader saw where the embeddings of the pictures' tokens would be, in a pass from `pos` on.
    fn place_pictures(&self, pos: usize, n: usize) {
        for (at, p) in &self.pictures {
            let (from, end) = (pos.max(*at), (pos + n).min(at + p.tokens()));
            if from >= end { continue; }
            let seen = &p.seen().expect("read before the prompt")[(from - at) * H..(end - at) * H];
            self.main.sync(); // what came before has left sc.y
            self.main.copy_h2d(self.sc.y, seen.as_ptr() as _, seen.len() * 4);
            self.main.sync();
            #[repr(C)] #[derive(Clone, Copy)] struct Put { x: Ptr, h: Ptr }
            self.main.launch(self.k.v_put, ((end - from) as u32, 1), 256, &Put { x: self.sc.y, h: self.sc.h + ((from - pos) * H * 4) as Ptr });
        }
    }
    fn prep(&self, layer: usize) -> Kernel { match &self.less { Some(l) if full(layer) => l.prep, _ => self.k.a_prep } }
    /// Attention of `n` tokens whose queries, keys and values are ready.
    fn look(&self, a: &Attn, layer: usize, n: usize, prompt: bool, old: Ptr) {
        let (batch, parts) = if prompt { (PROMPT_BATCH, PROMPT_PARTS) } else { (BATCH, PARTS) };
        let k = &self.k;
        let [long, long_sum, whole_prompt, prompt_sum, flash_s, sum, prompt_s] = match &self.less {
            Some(l) if full(layer) => [l.long, l.long_sum, l.prompt, l.prompt_sum, l.flash_s, l.sum, l.prompt_s],
            _ => [k.a_long, k.a_long_sum, k.p_attn, k.p_sum, k.a_flash_s, k.a_sum, k.p_attn_s],
        };
        for from in (0..n).step_by(batch) {
            let t = (n - from).min(batch);
            let a = Attn { y: a.y + (from * QKGV * 4) as Ptr, q: a.q + (from * ATT * 4) as Ptr, x: a.x + (from * ATT * 2) as Ptr, pos: a.pos + from as i32, t: t as i32, ..*a };
            if self.win > 0 && full(layer) && self.first > 0 {
                let sa = AttnS { a, old, first_pos: (self.first * KV_POS) as u32, pad: 0 };
                if prompt { self.main.launch(prompt_s, ((HEADS / 8 * parts) as u32, groups(t, 4)), 128, &sa); } else { self.main.launch(flash_s, ((HEADS / 8 * parts) as u32, t as u32), 64, &sa); }
            } else if !prompt && a.window > WINDOW as i32 {
                debug_assert!(t <= WIDEST);
                let (pos, unit) = (a.pos as usize, unit(a.pos as usize));
                let a = Attn { window: unit as i32, ..a };
                let (whole, all) = (pos / unit, (pos + t - 1) / unit + 1);
                self.main.launch(long, ((HEADS / 8) as u32 * (whole as u32 * groups(t, 4) + ((all - whole) * t) as u32), 1), 128, &a);
                self.main.launch(long_sum, (HEADS as u32, t as u32), 128, &a);
                continue;
            } else if prompt { self.main.launch(whole_prompt, ((HEADS / 8 * parts) as u32, groups(t, 4)), 128, &a); } else { self.main.launch(self.k.a_flash, ((HEADS / 8 * parts) as u32, t as u32), 64, &a); }
            self.main.launch(if prompt { prompt_sum } else { sum }, (HEADS as u32, t as u32), 128, &a);
        }
    }
    /// The scores of up to WIDEST tokens from their inputs at `x`.
    /// The head when the sums of x are already in sc.sx (decode turns write them), or when it needs none.
    fn head_ready(&self, x: Ptr, n: usize) {
        let m = &self.m.head;
        if m.mix {
            self.mix(&[*m], x, self.sc.logits, LOGITS, n, self.m.scale, false, true);
        } else if m.ty == crate::gguf::Q4_K {
            self.main.launch(self.k.d_head_k4, (groups(m.n, 128), 1), 256, &Mul { w: m.w, s: m.s, x, sx: self.sc.sx, y: self.sc.logits, sy: 0, t: n as i32, k: H as i32, n: m.n as i32, stride: VOCAB as i32, scale: self.m.scale, parts: 1 });
        } else {
            self.launch_mul(self.k.d_head, m, Mul { w: m.w, s: m.s, x, sx: 0, y: self.sc.logits, sy: 0, t: n as i32, k: H as i32, n: m.n as i32, stride: VOCAB as i32, scale: self.m.scale, parts: 1 }, false);
        }
    }
    fn head(&self, x: Ptr, n: usize) {
        if self.m.head.ty == crate::gguf::Q4_K && !self.m.head.mix { self.sums(x, H, n); }
        self.head_ready(x, n);
    }
    fn wrote(&mut self, pos: usize, n: usize) { self.held = (self.held.0.max((pos + n).saturating_sub(self.ring)), pos + n); }

    // ------------------------------------------------------------ streamed full-context KV
    /// Copies the blocks that leave the window to the host spill before anything overwrites their slots.
    fn advance_kv(&mut self, end: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        if self.win == 0 { return; }
        let blocks = end.div_ceil(KV_POS).max(1);
        let target = blocks.saturating_sub(self.win);
        if target <= self.first { return; }
        if target > self.spill_blocks { panic!("KV streaming: a context of {end} positions needs {target} spill blocks, the spill holds {}", self.spill_blocks); }
        let check = std::env::var_os("PYROCLAST_SPILL_SUMS").is_some();
        self.spill_src.record(&self.main);
        self.spill_copy.wait_event(self.spill_src.last());
        for b in self.first..target {
            let slot = b & self.win_mask as usize;
            for layer in (0..LAYERS).filter(|&i| full(i)) {
                let fi = full_index(layer);
                let (kptr, vptr) = self.kv[layer];
                let src_k = kptr + (slot * k_bytes) as Ptr;
                let src_v = vptr + (slot * v_bytes) as Ptr;
                let dst = unsafe { self.spill_host.add(fi * self.spill_per_layer + b * (k_bytes + v_bytes)) };
                self.spill_copy.copy_d2h(dst, src_k, k_bytes);
                self.spill_copy.copy_d2h(unsafe { dst.add(k_bytes) }, src_v, v_bytes);
                if check {
                    self.spill_copy.sync();
                    let mut back = vec![0u8; k_bytes];
                    self.spill_copy.copy_d2h(back.as_mut_ptr(), src_k, k_bytes);
                    self.spill_copy.sync();
                    if back.as_slice() != unsafe { std::slice::from_raw_parts(dst, k_bytes) } { panic!("spilled block {b} layer {layer} K differs from its window slot"); }
                    back.resize(v_bytes, 0);
                    self.spill_copy.copy_d2h(back.as_mut_ptr(), src_v, v_bytes);
                    self.spill_copy.sync();
                    if back.as_slice() != unsafe { std::slice::from_raw_parts(dst.add(k_bytes), v_bytes) } { panic!("spilled block {b} layer {layer} V differs from its window slot"); }
                }
            }
        }
        self.first = target;
        self.spill_dst.record(&self.spill_copy);
        self.main.wait_event(self.spill_dst.last());
    }
    /// Starts fetching the spilled blocks of one full layer into staging buffer `buf`; attention waits for it first.
    fn prefetch_layer(&self, layer: usize, buf: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        if self.win == 0 || self.stage_bufs[0] == 0 || self.first == 0 { return; }
        let n = self.first * (k_bytes + v_bytes);
        let stage = self.stage_bufs[buf];
        let src = unsafe { self.spill_host.add(full_index(layer) * self.spill_per_layer) };
        self.stage_free[buf].record(&self.main);
        self.spill_copy.wait_event(self.stage_free[buf].last());
        self.spill_copy.copy_h2d(stage, src, n);
        self.stage_ready[buf].record(&self.spill_copy);
    }
    /// Saves the full-layer history of the current conversation into a parked conversation's buffer.
    fn save_stream_full(&self, n: usize, room: usize, buf: *mut u8) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        let (positions, stride) = (n.min(room), room * self.form.both());
        let blocks_total = positions.div_ceil(KV_POS);
        let mut fi = 0;
        for layer in (0..LAYERS).filter(|&i| full(i)) {
            let (kptr, vptr) = self.kv[layer];
            let part_k = unsafe { buf.add(fi * stride) };
            let part_v = unsafe { buf.add(fi * stride + room * self.form.k) };
            let layer_host = unsafe { self.spill_host.add(fi * self.spill_per_layer) };
            for b in 0..self.first.min(blocks_total) {
                let src = unsafe { layer_host.add(b * (k_bytes + v_bytes)) };
                unsafe {
                    std::ptr::copy_nonoverlapping(src, part_k.add(b * k_bytes), k_bytes);
                    std::ptr::copy_nonoverlapping(src.add(k_bytes), part_v.add(b * v_bytes), v_bytes);
                }
            }
            for b in self.first..blocks_total {
                let start = b * KV_POS;
                let count = (positions - start).min(KV_POS);
                if count == 0 { continue; }
                let slot = b & self.win_mask as usize;
                self.main.copy_d2h(unsafe { part_k.add(start * self.form.k) }, kptr + (slot * k_bytes) as Ptr, count * self.form.k);
                self.main.copy_d2h(unsafe { part_v.add(start * self.form.v) }, vptr + (slot * v_bytes) as Ptr, count * self.form.v);
            }
            fi += 1;
        }
        self.main.sync();
    }
    /// Restores a parked conversation's full-layer history into the active spill and window.
    fn restore_stream_full(&mut self, p: &Parked, keep: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        let room = p.tokens.len().next_multiple_of(16);
        let stride = room * self.form.both();
        let blocks_keep = keep.div_ceil(KV_POS);
        let first = blocks_keep.saturating_sub(self.win);
        let keep_round = keep.next_multiple_of(16);
        let load_blocks = keep_round.div_ceil(KV_POS);
        let mut fi = 0;
        for layer in (0..LAYERS).filter(|&i| full(i)) {
            let (kptr, vptr) = self.kv[layer];
            let part_k = unsafe { p.kv.add(fi * stride) };
            let part_v = unsafe { p.kv.add(fi * stride + room * self.form.k) };
            let layer_host = unsafe { self.spill_host.add(fi * self.spill_per_layer) };
            for b in 0..first {
                let dst = unsafe { layer_host.add(b * (k_bytes + v_bytes)) };
                unsafe {
                    std::ptr::copy_nonoverlapping(part_k.add(b * k_bytes), dst, k_bytes);
                    std::ptr::copy_nonoverlapping(part_v.add(b * v_bytes), dst.add(k_bytes), v_bytes);
                }
            }
            for b in first..load_blocks {
                let start = b * KV_POS;
                let end = keep_round.min(start + KV_POS);
                if end <= start { continue; }
                let count = end - start;
                let slot = b & self.win_mask as usize;
                self.main.copy_h2d(kptr + (slot * k_bytes) as Ptr, unsafe { part_k.add(start * self.form.k) as *const u8 }, count * self.form.k);
                self.main.copy_h2d(vptr + (slot * v_bytes) as Ptr, unsafe { part_v.add(start * self.form.v) as *const u8 }, count * self.form.v);
            }
            fi += 1;
        }
        self.first = first;
        self.stage_prefetched = NO_PREFETCH;
        self.main.sync();
    }
    /// Truncates the streamed full-layer state to `pos` tokens, restoring any blocks that become resident again.
    fn truncate_stream_full(&mut self, pos: usize) {
        let (k_bytes, v_bytes) = (KV_POS * self.form.k, KV_POS * self.form.v);
        if self.win == 0 { return; }
        let blocks = pos.div_ceil(KV_POS);
        let target = blocks.saturating_sub(self.win);
        if target < self.first {
            let end = self.first.min(blocks);
            for b in target..end {
                let slot = b & self.win_mask as usize;
                for layer in (0..LAYERS).filter(|&i| full(i)) {
                    let fi = full_index(layer);
                    let (kptr, vptr) = self.kv[layer];
                    let src = unsafe { self.spill_host.add(fi * self.spill_per_layer + b * (k_bytes + v_bytes)) };
                    self.main.copy_h2d(kptr + (slot * k_bytes) as Ptr, src, k_bytes);
                    self.main.copy_h2d(vptr + (slot * v_bytes) as Ptr, unsafe { src.add(k_bytes) }, v_bytes);
                }
            }
            self.main.sync();
        }
        self.first = target;
    }

    // ------------------------------------------------------------ the draft model
    /// y = W x, both of up to 16 tokens; returns in how many parts y is.
    fn draft_mul(&self, m: &Mat, x: Ptr, sx: Ptr, y: Ptr, n: usize, scale: f32) -> i32 {
        use crate::gguf::{Q4_0, Q4_K};
        let wide = m.k > H;
        let parts = if m.k == MIDDLE { DOWN_PARTS } else { 1 };
        assert_eq!(m.k / 32 % (if wide { 16 } else { 4 } * parts), 0, "columns would be left out");
        let sx = if m.ty == Q4_K && sx == 0 { self.sums(x, m.k, n); self.sc.sx } else { sx };
        let (k, lanes) = match (m.ty, wide) { (Q4_K, true) => (self.k.f_mul_wide_k4, 512), (Q4_K, false) => (self.k.f_mul_k4, 128), (Q4_0, true) => (self.k.f_mul_wide, 512), (_, false) => (self.k.f_mul, 128), _ => (self.k.f_mul_wide, 512) };
        self.main.launch(k, (groups(m.n, 32), parts as u32), lanes, &Mul { w: m.w, s: m.s, x, sx, y, sy: 0, t: n as i32, k: m.k as i32, n: m.n as i32, stride: m.rows as i32, scale, parts: parts as i32 });
        parts as i32
    }
    /// A BF16 matrix of the draft model: y = W x, up to 16 tokens.
    fn draft_bf16(&self, m: &Bf16Mat, x: Ptr, y: Ptr, n: usize) {
        self.main.launch(self.k.f_mul_bf16, (groups(m.rows, 16), 1), 128, &Bf16Mul { w: m.w, x, y, t: n as i32, k: m.k as i32, n: m.rows as i32, stride: m.rows as i32, scale: 1.0 });
    }
    /// A convolution projection or the selector gate of the draft model, in whichever format its file has.
    fn draft_weight(&self, w: &Weight, x: Ptr, y: Ptr, n: usize) {
        match w { Weight::Mat(m) => { self.draft_mul(m, x, 0, y, n, 1.0); }, Weight::Bf16(m) => self.draft_bf16(m, x, y, n) }
    }
    /// Gate and up of the draft model together; Q4_K needs the sums of its input and leaves the sums of its output for `down`.
    fn draft_ffn(&self, pair: &Mat, x: Ptr, y: Ptr) {
        let q4 = pair.ty == crate::gguf::Q4_K;
        let sx = if q4 { self.sums(x, H, BLOCK); self.sc.sx } else { 0 };
        self.main.launch(if q4 { self.k.f_ffn_k4 } else { self.k.f_ffn }, (groups(pair.n, 64), 1), 512, &Mul { w: pair.w, s: pair.s, x, sx, y, sy: if q4 { self.sc.sums } else { 0 }, t: BLOCK as i32, k: H as i32, n: pair.n as i32, stride: MIDDLE as i32, scale: 1.0, parts: 1 });
    }
    fn look_args(&self, f: &Flash, layer: usize, pos: usize, from: usize) -> Look {
        let (l, sc) = (&f.d.layers[layer], &self.sc);
        Look { y: sc.y, wq: l.q_norm, wk: l.k_norm, turns: sc.turns, k: f.kv[layer].0, v: f.kv[layer].1, q: sc.q, part: sc.part, dots: sc.dots, x: sc.att, pos: pos as i32, from: from as i32, ring: self.ring as i32, stride: QKV as i32, heads: HEADS as i32, tree: 0, depth: [0; WIDEST] }
    }
    /// Shows it `n` tokens of the pass just queued, from the pass's token `first` on, which has position `pos`.
    fn remember(&mut self, first: usize, pos: usize, n: usize) {
        if n == 0 { return; }
        let Some(f) = &mut self.flash else { return };
        if pos > f.seen.1 || pos < f.seen.0 { f.seen.0 = pos; }
        f.seen.1 = pos + n;
        f.top = f.top.max(pos + n);
        let (f, s, sc) = (self.flash.as_ref().unwrap(), &self.main, &self.sc);
        let kv_q4 = f.d.layers[0].kv.ty == crate::gguf::Q4_K;
        for at in (0..n).step_by(WIDEST) {
            let t = (n - at).min(WIDEST);
            self.draft_mul(&f.d.fc, f.taps + ((first + at) * TAPS.len() * H * 2) as Ptr, 0, sc.y, t, 1.0);
            // the five layers read the same x: m_turn writes its sums once for all of them
            s.launch(self.k.m_turn, (t as u32, 1), 256, &Turn { y: 0, wy: 0, h: sc.y, wx: f.d.seen_norm, x: sc.x, sx: if kv_q4 { sc.sx } else { 0 }, tap: 0, parts: 1 });
            for (i, l) in f.d.layers.iter().enumerate() {
                self.draft_mul(&l.kv, sc.x, if kv_q4 { sc.sx } else { 0 }, sc.y, t, 1.0);
                s.launch(self.k.f_prep, ((DKEYS / HD) as u32, t as u32), 128, &Look { stride: 2 * DKEYS as i32, heads: 0, tree: self.tree.on, depth: self.tree.depth, ..self.look_args(f, i, pos + at, 0) });
            }
        }
    }
    /// Queues a guess of what follows `last`, the token at the present position.
    fn sketch(&mut self, last: u32) {
        let pos = self.tokens.len();
        let ring = self.ring;
        let f = self.flash.as_mut().unwrap();
        f.seq = f.seq.wrapping_add(1).max(1);
        f.top = f.top.max(pos + BLOCK);
        let from = f.seen.0.max((pos + BLOCK).saturating_sub(WINDOW)).max(f.top.saturating_sub(ring)).next_multiple_of(16).min(pos / 16 * 16);
        unsafe { for i in 0..BLOCK { *f.ids.add(i) = if i == 0 { last } else { f.d.mask }; } }
        let (f, s, sc, k, n) = (self.flash.as_ref().unwrap(), &self.main, &self.sc, &self.k, BLOCK as u32);
        // more room of the same buffers: the mixed input, and the factors
        let (x2, dyns) = (sc.x + (2 * BLOCK * H * 2) as Ptr, sc.y + (4 << 20));
        self.embed(p(f.ids), sc.h, 1, BLOCK);
        s.launch(k.m_turn, (n, 1), 256, &Turn { y: 0, wy: 0, h: sc.h, wx: f.d.layers[0].norm, x: sc.x, sx: 0, tap: 0, parts: 1 });
        for (i, l) in f.d.layers.iter().enumerate() {
            self.draft_weight(&l.conv, sc.x, dyns, BLOCK);
            s.launch(k.f_conv, (n, 1), 256, &Conv { x: sc.x, dyns, base: l.base, o: x2 });
            self.draft_mul(&l.qkv, x2, 0, sc.y, BLOCK, 1.0);
            let a = self.look_args(f, i, pos, from);
            s.launch(k.f_prep, ((HEADS + DKEYS / HD) as u32, n), 128, &a);
            s.launch(k.f_attn, ((DKEYS / HD * SPLIT) as u32, 1), 128, &a);
            s.launch(k.f_join, (HEADS as u32, n), 128, &a);
            let parts = self.draft_mul(&l.out, sc.att, 0, sc.y, BLOCK, 1.0);
            s.launch(k.f_turn, (n, 1), 256, &Mix { y: sc.y, dyns, base: l.base, h: sc.h, wx: l.ffn_norm, x: sc.x, parts });
            self.draft_weight(&l.ffn_conv, sc.x, dyns, BLOCK);
            s.launch(k.f_conv, (n, 1), 256, &Conv { x: sc.x, dyns, base: l.ffn_base, o: x2 });
            self.draft_ffn(&l.pair, x2, sc.mid);
            let parts = self.draft_mul(&l.down, sc.mid, if l.pair.ty == crate::gguf::Q4_K { sc.sums } else { 0 }, sc.y, BLOCK, MIDDLE_SCALE);
            s.launch(k.f_turn, (n, 1), 256, &Mix { y: sc.y, dyns, base: l.ffn_base, h: sc.h, wx: f.d.layers.get(i + 1).map_or(f.d.norm, |l| l.norm), x: sc.x, parts });
            if i == 0 { s.hand_over(self.ev[2]); } // the GPU may begin
        }
        // without the model's scale and bend: with them, half as many guesses came true
        let h = &self.m.head;
        if h.mix {
            self.mix(&[*h], sc.x, sc.logits, LOGITS, BLOCK, 1.0, false, false);
        } else if h.ty == crate::gguf::Q4_K {
            self.sums(sc.x, H, BLOCK);
            s.launch(k.f_head_k4, (groups(h.n, 128), 1), 256, &Mul { w: h.w, s: h.s, x: sc.x, sx: sc.sx, y: sc.logits, sy: 0, t: BLOCK as i32, k: H as i32, n: h.n as i32, stride: VOCAB as i32, scale: 1.0, parts: 1 });
        } else {
            s.launch(k.f_head, (groups(h.n, 128), 1), 256, &Mul { w: h.w, s: h.s, x: sc.x, sx: 0, y: sc.logits, sy: 0, t: BLOCK as i32, k: H as i32, n: h.n as i32, stride: VOCAB as i32, scale: 1.0, parts: 1 });
        }
        self.draft_weight(&f.d.gate, sc.x, sc.y, BLOCK);
        let a = Pick { logits: sc.logits, seg: f.pad, cand: f.pad + (1 << 17), unary: f.pad + (1 << 17) + 4096, gate: sc.y, prev: f.d.prev, next: f.d.next, ids: p(f.ids), host_ids: p(f.best), host_scores: p(f.scores) };
        s.launch(k.f_top, (groups(VOCAB, 8192), n - 1), 256, &a);
        s.launch(k.f_pick, (n - 1, 1), 256, &a);
        s.launch(if f.d.sel_bf16 { k.f_score_bf16 } else { k.f_score }, (n - 1, 1), 256, &a);
        s.launch(k.d_flag, (1, 1), 1, &Flag { flag: p(f.flag), v: f.seq });
        s.hand_over(self.ev[2]);
    }
    /// The guesses most likely to come true, at most `deep` tokens ahead: each with the row of the pass it follows. A straight line
    /// where the draft model is sure, branches where it is not.
    fn grow(&self, deep: usize, room: usize) -> Vec<(u32, usize)> {
        let f = self.flash.as_ref().unwrap();
        let (flat, least) = draft_scores(f.trim_long, self.tokens.len());
        let flag = unsafe { AtomicU32::from_ptr(f.flag) };
        while flag.load(Acquire) != f.seq { std::hint::spin_loop(); }
        let (best, scores) = unsafe { (std::slice::from_raw_parts(f.best, BLOCK * 16), std::slice::from_raw_parts(f.scores, BLOCK * RANK)) };
        struct Node { p: f32, depth: usize, j: usize, from: usize }
        let (mut open, mut took) = (vec![], vec![Node { p: 1.0, depth: 0, j: 0, from: 0 }]);
        while took.len() < WIDEST.min(room) {
            let (from, last) = (took.len() - 1, took.last().unwrap());
            if last.depth < deep.min(BLOCK - 1) {
                let row = &scores[(last.depth + 1) * RANK + last.j * 16..][..16];
                let top = row.iter().fold(f32::MIN, |a, &x| a.max(x));
                let e: [f32; 16] = std::array::from_fn(|j| ((row[j] - top) * flat).exp());
                let all = last.p / e.iter().sum::<f32>();
                open.extend((0..16).map(|j| Node { p: e[j] * all, depth: last.depth + 1, j, from }).filter(|n| n.p >= least));
            }
            let Some(i) = (0..open.len()).max_by(|&a, &b| open[a].p.total_cmp(&open[b].p)) else { break };
            took.push(open.swap_remove(i));
        }
        // they were taken by falling chance, so the first ones are the best few
        let hope = |n: &[Node]| n.iter().map(|n| n.p).sum::<f32>();
        if took.len() > NARROW && self.pace.narrow(hope(&took[..NARROW]), hope(&took)) { took.truncate(NARROW); }
        // the likeliest line first: if it comes true, its keys are where they belong
        let (mut out, mut todo) = (vec![], vec![(0, 0)]);
        while let Some((i, row)) = todo.pop() {
            let row = if i > 0 { out.push((best[took[i].depth * 16 + took[i].j], row)); out.len() } else { 0 };
            for c in (i + 1..took.len()).rev().filter(|&c| took[c].from == i) { todo.push((c, row)); } // they were taken by falling chance
        }
        out
    }
    /// Puts the keys of a pass's rows that came true in order: row rows[i] to position pos + i.
    fn settle(&self, pos: usize, rows: &[usize]) {
        if rows.iter().enumerate().all(|(i, &r)| i == r) { return; }
        let way = rows.iter().enumerate().fold(0, |w, (i, &r)| w | (r as u64) << (4 * i));
        self.main.launch(self.k.m_move, (self.kept.1, 1), 256, &Move { kept: self.kept.0, way, pos: pos as i32, n: rows.len() as i32 });
        if let Some(l) = &self.less { self.main.launch(l.moves, (self.kept_less.1, 1), 256, &Move { kept: self.kept_less.0, way, pos: pos as i32, n: rows.len() as i32 }); }
    }
    /// Does a token among branches get the same bits as in a row, and does the next one after its keys were moved?
    fn verify_tree(&mut self) -> Result<String, String> {
        let pos = self.tokens.len();
        if pos < 8 { return Ok("too early for a test of branches".into()); }
        let line = self.tokens[pos - 7..].to_vec();
        const AT: [usize; 6] = [0, 2, 3, 7, 11, 15];
        self.pass(&line[..6], None, true);
        let mut want: Vec<Vec<f32>> = (0..6).map(|t| self.row(t)).collect();
        self.tokens.extend_from_slice(&line[..6]);
        self.pass(&line[6..], None, true);
        want.push(self.row(0));
        self.tokens.truncate(pos);
        let guess: Vec<(u32, usize)> = (1..WIDEST).map(|t| AT.iter().position(|&x| x == t).map_or((1000 + t as u32, t * 5 % 7 % t), |i| (line[i], AT[i - 1]))).collect();
        self.tree = Tree::of(&guess);
        let ids: Vec<u32> = std::iter::once(line[0]).chain(guess.iter().map(|g| g.0)).collect();
        self.pass(&ids, None, true);
        self.tree = LINE;
        let mut got: Vec<Vec<f32>> = AT.iter().map(|&t| self.row(t)).collect();
        self.settle(pos, &AT);
        self.tokens.extend_from_slice(&line[..6]);
        self.pass(&line[6..], None, true);
        got.push(self.row(0));
        self.tokens.truncate(pos);
        let wrong: Vec<usize> = (0..7).filter(|&i| want[i].iter().zip(&got[i]).any(|(a, b)| a.to_bits() != b.to_bits())).collect();
        if wrong.is_empty() { Ok("none in this engine; guesses that branch: identical to the last bit".into()) } else { Err(format!("tokens {wrong:?} differ among branches")) }
    }

    /// Milliseconds of what `f` queues, a few times in a row.
    fn lap(&mut self, f: impl Fn(&mut Engine)) -> f64 {
        const TIMES: usize = 4;
        f(self);
        self.main.sync();
        let t = Instant::now();
        for _ in 0..TIMES { f(self); }
        self.main.sync();
        t.elapsed().as_secs_f64() * 1000.0 / TIMES as f64
    }
    /// `remember`, but it leaves no trace in the books.
    fn again(&mut self, first: usize, pos: usize, n: usize) {
        let old = self.flash.as_ref().map(|f| (f.seen, f.top));
        self.remember(first, pos, n);
        if let (Some(f), Some(o)) = (&mut self.flash, old) { (f.seen, f.top) = o; }
    }
    /// Time of every kernel of a writing pass: each kind over all blocks, a few times in a row.
    fn timeline(&mut self) {
        if self.win > 0 { println!("timeline: not available with --kv-spill"); return; }
        use crate::gguf::{Q4_K, Q8_0};
        let bytes = |m: &Mat| if m.mix { super::mixed::size(m.ty, m.n * m.k) } else { m.n * m.k / 32 * if m.ty == Q8_0 { 34 } else if m.ty == Q4_K { 18 } else { 26 } + if m.ty == Q8_0 { 0 } else { m.n * m.k / 64 } };
        // sizes of a block's four products
        let sizes = |b: &Block| match &b.mats { Mats::Same { qkgv, out, pair, down } => [bytes(qkgv), bytes(out), bytes(pair), bytes(down)], Mats::Mixed { qkgv, v, out, pair, down } => [qkgv.iter().chain(v).map(bytes).sum(), bytes(out), pair.iter().map(bytes).sum(), bytes(down)] };
        for n in [1usize, 7, 16] {
            let pos = self.tokens.len().max(1);
            let guessing = self.flash.is_some().then(|| (self.lap(|e| e.sketch(1000)), self.lap(|e| e.again(0, pos, n))));
            let (m, k, sc, s) = (&self.m, &self.k, &self.sc, &self.main);
            let (mut all, mut told) = (0.0, vec![]);
            let mut time = |name: &str, size: usize, f: &dyn Fn()| {
                const TIMES: usize = 4;
                f();
                s.sync();
                let t = Instant::now();
                for _ in 0..TIMES { f(); }
                s.sync();
                let ms = t.elapsed().as_secs_f64() * 1000.0 / TIMES as f64;
                all += ms;
                told.push(if size > 0 { format!("{name} {ms:.2} ms ({:.0} GB/s)", size as f64 / ms / 1e6) } else { format!("{name} {ms:.2} ms") });
            };
            let sum = |i: usize| m.blocks.iter().map(|b| sizes(b)[i]).sum::<usize>();
            time("QKGV", sum(0), &|| for b in &m.blocks { self.mul_qkgv(b, false, n, false); });
            time("attention out", sum(1), &|| for b in &m.blocks { self.mul_out(b, false, n, false); });
            time("gate and up", sum(2), &|| for b in &m.blocks { self.mul_pair(b, n, false); });
            time("down", sum(3), &|| for b in &m.blocks { self.mul_down(b, n, false); });
            time("head", bytes(&m.head), &|| self.head(sc.x, n));
            let pos = self.tokens.len().max(1);
            time("attention", 0, &|| for i in 0..LAYERS {
                let b = &m.blocks[i];
                let (window, ring) = if full(i) { (1 << 30, self.ctx) } else { (WINDOW, self.ring) };
                let a = Attn { y: sc.y, wq: b.q_norm, wk: b.k_norm, turns: if full(i) { 0 } else { sc.turns }, k: self.kv[i].0, v: self.kv[i].1, q: sc.q, part: sc.part, dots: sc.dots, x: sc.att, sx: 0, pos: pos as i32, window: window as i32, ring: ring as i32, t: n as i32, tree: self.tree };
                s.launch(self.prep(i), ((HEADS + KEYH) as u32, n as u32), 128, &a);
                self.look(&a, i, n, false, 0);
            });
            time("between", 0, &|| for b in &m.blocks { for _ in 0..2 { s.launch(k.m_turn, (n as u32, 1), 256, &Turn { y: sc.y, wy: b.post, h: sc.h, wx: b.norm, x: sc.x, sx: sc.sx, tap: 0, parts: 1 }); } });
            if let Some((draft, kept)) = guessing { all += draft + kept; told.push(format!("draft {draft:.2} ms, what it remembers {kept:.2} ms")); }
            println!("{n:2} tokens, {pos} before: {:.1} ms = {}", all, told.join(", "));
        }
        self.draft_timeline();
        self.prompt_timeline();
    }
    /// The same for the parts of a guess.
    fn draft_timeline(&mut self) {
        let Some(f) = &self.flash else { return };
        let (s, sc, k, n, pos) = (&self.main, &self.sc, &self.k, BLOCK as u32, self.tokens.len());
        let (x2, dyns) = (sc.x + (2 * BLOCK * H * 2) as Ptr, sc.y + (4 << 20));
        let (mut all, mut told) = (0.0, vec![]);
        let mut time = |name: &str, f: &dyn Fn()| {
            f();
            s.sync();
            let t = Instant::now();
            for _ in 0..8 { f(); }
            s.sync();
            let ms = t.elapsed().as_secs_f64() * 1000.0 / 8.0;
            all += ms;
            told.push(format!("{name} {ms:.2}"));
        };
        let each = |g: &dyn Fn(usize, &super::draft::Layer)| for (i, l) in f.d.layers.iter().enumerate() { g(i, l); };
        time("token", &|| { self.embed(p(f.ids), sc.h, 1, BLOCK); s.launch(k.m_turn, (n, 1), 256, &Turn { y: 0, wy: 0, h: sc.h, wx: f.d.layers[0].norm, x: sc.x, sx: 0, tap: 0, parts: 1 }); });
        time("factors", &|| each(&|_, l| { self.draft_weight(&l.conv, sc.x, dyns, BLOCK); self.draft_weight(&l.ffn_conv, sc.x, dyns, BLOCK); }));
        time("convolution", &|| each(&|_, l| for b in [l.base, l.ffn_base] { s.launch(k.f_conv, (n, 1), 256, &Conv { x: sc.x, dyns, base: b, o: x2 }); }));
        time("QKV", &|| each(&|_, l| { self.draft_mul(&l.qkv, x2, 0, sc.y, BLOCK, 1.0); }));
        time("attention", &|| each(&|i, _| { let a = self.look_args(f, i, pos, pos.saturating_sub(WINDOW - BLOCK).next_multiple_of(16)); s.launch(k.f_prep, ((HEADS + DKEYS / HD) as u32, n), 128, &a); s.launch(k.f_attn, ((DKEYS / HD * SPLIT) as u32, 1), 128, &a); s.launch(k.f_join, (HEADS as u32, n), 128, &a); }));
        time("out", &|| each(&|_, l| { self.draft_mul(&l.out, sc.att, 0, sc.y, BLOCK, 1.0); }));
        time("between", &|| each(&|_, l| for _ in 0..2 { s.launch(k.f_turn, (n, 1), 256, &Mix { y: sc.y, dyns, base: l.base, h: sc.h, wx: l.ffn_norm, x: sc.x, parts: 3 }); }));
        time("gate and up", &|| each(&|_, l| self.draft_ffn(&l.pair, x2, sc.mid)));
        time("down", &|| each(&|_, l| { self.draft_mul(&l.down, sc.mid, if l.pair.ty == crate::gguf::Q4_K { sc.sums } else { 0 }, sc.y, BLOCK, MIDDLE_SCALE); }));
        println!("draft model: {all:.2} ms before the head = {} ms", told.join(", "));
    }
    /// The same for a chunk of a prompt, with the multiply-adds a second.
    fn prompt_timeline(&mut self) {
        let (chunk, at) = (self.opt.chunk, self.tokens.len());
        let drafting = self.flash.is_some().then(|| self.lap(|e| e.again(0, at.saturating_sub(chunk), chunk)));
        let (m, k, sc, s, n) = (&self.m, &self.k, &self.sc, &self.main, self.opt.chunk);
        let (mut all, mut told) = (0.0, vec![]);
        let mut time = |name: &str, size: usize, f: &dyn Fn()| {
            f();
            s.sync();
            let t = Instant::now();
            for _ in 0..2 { f(); }
            s.sync();
            let ms = t.elapsed().as_secs_f64() * 500.0;
            all += ms;
            told.push(if size > 0 { format!("{name} {ms:.1} ms ({:.1} T/s)", (size * n) as f64 / ms / 1e9) } else { format!("{name} {ms:.1} ms") });
        };
        time("QKGV", LAYERS * QKGV * H, &|| for b in &m.blocks { self.mul_qkgv(b, false, n, true); });
        time("attention out", LAYERS * H * ATT, &|| for b in &m.blocks { self.mul_out(b, false, n, true); });
        time("gate and up", LAYERS * 2 * MIDDLE * H, &|| for b in &m.blocks { self.mul_pair(b, n, true); });
        time("down", LAYERS * H * MIDDLE, &|| for b in &m.blocks { self.mul_down(b, n, true); });
        let pos = (self.tokens.len().max(n) - n) / 16 * 16;
        let look = |i: usize| {
            let b = &m.blocks[i];
            let (window, ring) = if full(i) { (1 << 30, self.ctx) } else { (WINDOW, self.ring) };
            Attn { y: sc.y, wq: b.q_norm, wk: b.k_norm, turns: if full(i) { 0 } else { sc.turns }, k: self.kv[i].0, v: self.kv[i].1, q: sc.q, part: sc.part, dots: sc.dots, x: sc.att, sx: 0, pos: pos as i32, window: window as i32, ring: ring as i32, t: n as i32, tree: self.tree }
        };
        time("keys and queries", 0, &|| for i in 0..LAYERS { s.launch(self.prep(i), ((HEADS + KEYH) as u32, n as u32), 128, &look(i)); });
        for (name, all) in [("attention, windows", false), ("attention, whole", true)] {
            time(name, 0, &|| for i in (0..LAYERS).filter(|&i| full(i) == all) { self.look(&look(i), i, n, true, 0); });
        }
        time("between", 0, &|| for b in &m.blocks { for _ in 0..2 { s.launch(k.p_turn, (n as u32, 1), 224, &Turn { y: sc.y, wy: b.post, h: sc.h, wx: b.norm, x: sc.x, sx: 0, tap: 0, parts: 1 }); } });
        if let Some(ms) = drafting { all += ms; told.push(format!("draft model {ms:.1} ms")); }
        println!("prompt, {n} tokens, {pos} before: {all:.0} ms = {:.0} tok/s = {}", n as f64 / all * 1000.0, told.join(", "));
    }

    // ------------------------------------------------------------ writing
    /// Queues a pass over `ids` and hands it to the GPU.
    fn pass(&mut self, ids: &[u32], sample: Option<(&Sampling, &[f32], &[usize])>, logits: bool) {
        let (pos, n) = (self.tokens.len(), ids.len());
        if self.win > 0 { self.advance_kv(pos + n); }
        let at = unsafe { self.h_ids.add(self.ctx) };
        for (i, &id) in ids.iter().enumerate() { unsafe { *at.add(i) = word(id) }; }
        self.graph(p(at), pos, n, false, false);
        self.stage_parity ^= 1;
        if logits || sample.is_some() { self.head_ready(self.sc.x, n); }
        self.step = self.step.wrapping_add(1).max(1);
        if let Some((sp, us, adjust)) = sample { self.draw(n, sp, us, adjust); }
        self.main.hand_over(self.ev[3]);
        self.wrote(pos, n);
        if self.flash.is_some() && self.opt.guess > 0 { self.remember(0, pos, n); self.main.hand_over(self.ev[3]); }
    }
    /// Queues the draw of a token from each of the first `n` rows of logits.
    fn draw(&self, n: usize, sp: &Sampling, us: &[f32], adjust: &[usize]) {
        let (k, s, sc) = (&self.k, &self.main, &self.sc);
        let mode = if sp.temp <= 0.0 { 1 } else if sp.top_p >= 1.0 && sp.top_k <= 0 { 2 } else { 0 };
        for from in (0..n).step_by(DRAWN) {
            let (rows, at) = ((n - from).min(DRAWN), |p: Ptr, each: usize| p + (from * each) as Ptr);
            let logits = at(sc.logits, LOGITS * 4);
            let a = Sample { logits, red: at(sc.red, 2048), list: at(sc.list, 8192), token: at(sc.token, 4), out: at(p(self.outs), 64), seq: self.step, mode, top_k: sp.top_k, inv_temp: if sp.temp > 0.0 { 1.0 / sp.temp } else { 1.0 }, top_p: sp.top_p, min_p: sp.min_p, u: std::array::from_fn(|t| us.get(from + t).copied().unwrap_or(0.0)) };
            let g = |per: usize| (groups(LOGITS, per), rows as u32);
            let most = adjust.iter().skip(from).take(rows).copied().max().unwrap_or(0);
            if most > 0 { s.launch(k.s_adjust, (groups(most, 64), rows as u32), 64, &Adjust { logits, list: at(p(self.h_adjust), PENALIZED * 8), n: std::array::from_fn(|t| adjust.get(from + t).map_or(0, |&x| x as i32)), rep: sp.penalty.repeat }); }
            s.launch(k.s_max, g(4096), 256, &a);
            match mode {
                0 => {
                    s.launch(k.s_sum, g(4096), 256, &a);
                    let mut b = Top { v: logits, hist: at(sc.hist, 8192), meta: at(sc.meta, 16), cnt: at(sc.cnt, 1024), out: a.list, stride: LOGITS as i32, n0: LOGITS as i32, inc: 0, level: 0 };
                    for level in 0..3 { b.level = level; s.launch(k.t_hist, g(8192), 256, &b); s.launch(k.t_pick, (1, rows as u32), 32, &b); }
                    s.launch(k.t_count, g(8192), 256, &b);
                    s.launch(k.t_emit, g(8192), 256, &b);
                }
                2 => s.launch(k.s_gum, g(4096), 256, &a),
                _ => {}
            }
            s.launch(k.s_pick, (1, rows as u32), 256, &a);
        }
    }
    /// Waits for the token drawn from row `t`. None: its nucleus is wider than the GPU's 2048 candidates.
    fn drawn(&self, t: usize) -> Option<u32> {
        let o = unsafe { &*self.outs.add(t) };
        wait(o, self.step);
        unsafe { if std::ptr::read_volatile(&o.overflow) != 0 { None } else { Some(std::ptr::read_volatile(&o.token)) } }
    }
    fn row(&self, t: usize) -> Vec<f32> {
        let mut v = vec![0f32; VOCAB];
        self.main.sync();
        self.main.copy_d2h(v.as_mut_ptr() as _, self.sc.logits + (t * LOGITS * 4) as Ptr, VOCAB * 4);
        self.main.sync();
        v
    }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, mut rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) {
        // one random number per position, so the text does not depend on how it was cut into passes
        let uniform = |seed: u64, pos: usize| {
            let mut x = (seed ^ 0x9E37_79B9_7F4A_7C15).wrapping_add((pos as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (((x ^ (x >> 31)) >> 40) as f32 + 0.5) / 16777216.0
        };
        let max = max.min(self.ctx.saturating_sub(self.tokens.len() + WIDEST));
        let most = if self.opt.guess == 0 { 0 } else { self.opt.copy.min(WIDEST - 1) };
        let mut repeats = Repeats::new(sp.penalty, self.usual.clone(), self.tokens.iter().copied().chain([first]).collect());
        if repeats.is_some() && self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(WIDEST * PENALIZED * 8, true) as _; }
        if most > 0 { self.look.start(&self.tokens, first); }
        let drafts = self.flash.is_some() && self.opt.guess > 0;
        let (mut input, mut got) = (first, 0);
        while got < max {
            let (pos, began) = (self.tokens.len(), Instant::now());
            let room = room_to_step(pos);
            let text: Vec<u32> = if most > 0 { self.look.guess(most.min(max - got - 1).min(room - 1)).into_iter().take_while(|&t| word(t) == t).collect() } else { vec![] }; // also judged when not used
            let sure = if drafts { 0.8 } else { 0.3 }; // what repeats is better than the draft model's guess only if it nearly always comes true
            let copied = !text.is_empty() && self.look.rate[self.look.class] > sure;
            let guess: Vec<(u32, usize)> = if copied { text.iter().copied().zip(0..).collect() } else if drafts && got + 1 < max { self.sketch(input); self.grow(max - got - 1, room) } else { vec![] };
            let tree = Tree::of(&guess);
            let ids: Vec<u32> = std::iter::once(input).chain(guess.iter().map(|g| g.0)).collect();
            let us: Vec<f32> = (0..ids.len()).map(|t| uniform(sp.seed, pos + tree.deep(t))).collect();
            let mut adjust = vec![];
            if let Some(r) = &mut repeats { // for each position as if the guesses before it were right; if one is not, nothing after it counts
                for t in 0..ids.len() {
                    for d in 1..=tree.deep(t) { r.push(ids[(tree.way[t] >> (4 * d) & 15) as usize]); }
                    adjust.push(r.list(unsafe { std::slice::from_raw_parts_mut(self.h_adjust.add(t * PENALIZED), PENALIZED) }));
                    for _ in 0..tree.deep(t) { r.pop(); }
                }
            }
            self.tree = tree;
            self.pass(&ids, Some((sp, &us, &adjust)), false);
            self.tree = LINE;
            let (mut used, mut news, mut rows, mut t) = (0, vec![], vec![], 0);
            let stop = loop {
                let drawn = self.drawn(t);
                let tok = match drawn { Some(x) if rules.as_mut().is_none_or(|r| r.allows(x)) => x, _ => {
                    let mut l = self.row(t);
                    if let Some(r) = &mut rules { r.mask(&mut l); }
                    pick(&l, sp, if drawn.is_some() { uniform(sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C, pos + tree.deep(t)) } else { us[t] })
                } };
                if let Some(r) = &mut rules { r.take(tok); }
                if let Some(r) = &mut repeats { r.push(tok); }
                self.tokens.push(input);
                rows.push(t);
                (used, got, input) = (used + 1, got + 1, tok);
                self.look.push(tok);
                news.push(tok);
                let right = guess.iter().position(|&g| g == (tok, t)).map(|i| i + 1);
                let stop = !f(tok) || got >= max;
                if let (true, Some(row)) = (stop, right) { self.tokens.push(tok); rows.push(row); } // already processed
                match right { Some(row) if !stop => t = row, _ => break stop }
            };
            self.drawn(ids.len() - 1); // the whole pass must be over before its buffers are used again
            self.settle(pos, &rows);
            self.look.learn(&text, &news);
            if drafts && !copied { self.pace.learn(ids.len(), began.elapsed().as_secs_f64()); }
            self.stats.passes += 1;
            self.stats.guesses += guess.len() as u64;
            self.stats.right += used as u64 - 1;
            if stop { break; }
        }
        self.main.sync();
    }
    /// Feeds tokens through the decode path, `n` per pass, without drawing. With `logits`, returns them for every token.
    fn feed(&mut self, ids: &[u32], n: usize, mut logits: Option<&mut dyn FnMut(&[f32])>) {
        let mut rest = ids;
        while !rest.is_empty() {
            let (g, after) = rest.split_at(n.min(WIDEST).min(room_to_step(self.tokens.len())).min(rest.len()));
            rest = after;
            self.pass(g, None, logits.is_some());
            self.main.sync();
            self.tokens.extend_from_slice(g);
            if let Some(f) = &mut logits { for t in 0..g.len() { f(&self.row(t)); } }
        }
    }

    // ------------------------------------------------------------ reading
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize) {
        let want = (ids.len() - 1).min(self.ctx - WIDEST);
        let same = crate::source::common(&self.tokens, ids).min(want);
        if self.tokens.len() > same { self.back_to(same); }
        let reused = self.tokens.len();
        for (at, p) in self.pictures.clone() { if at < want && at + p.tokens() > reused && p.seen().is_none() && !self.cancel.load(Relaxed) { self.read_picture(&p); } }
        self.prefill(&ids[reused..want], None);
        self.splits.clear();
        self.mark(false);
        (reused, want - reused)
    }
    /// Loads the picture reader into RAM if it is not there yet. Needed before a prompt with these pictures.
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> {
        if pictures.iter().any(|(_, p)| Eyes::room(p) > MOST) { return Err("this picture is too large: send a smaller one".into()); }
        if self.eyes.is_none() { self.eyes = Some((Eyes::load(file.ok_or("there is no picture reader")?)?, Stream::new(), hip::Ferry::new())); }
        Ok(())
    }
    /// The picture is read where the first weights lie, which come back from RAM afterwards. They were the first on the card, so Windows has
    /// not moved them to system RAM, as it does with the context when VRAM is short: there a picture took ten times as long. And no
    /// picture is too large for a short context.
    fn read_picture(&mut self, p: &Picture) {
        let (eyes, copy, ferry) = self.eyes.as_ref().expect("open_eyes comes first");
        self.main.sync();
        if self.weights_copy.is_null() {
            self.weights_copy = hip::try_host_alloc(MOST, false).unwrap_or_else(|_| Box::leak(vec![0u8; MOST].into_boxed_slice()).as_mut_ptr());
            self.main.copy_d2h(self.weights_copy, self.m.desk, MOST);
            self.main.sync();
        }
        eyes.read(p, self.m.desk, self.main, *copy, ferry);
        self.main.copy_h2d(self.m.desk, self.weights_copy, MOST);
        self.main.sync();
    }
    /// Drops everything after the first `same` tokens, and as much more as it must: to the newest checkpoint before them if the
    /// rings no longer reach back far enough.
    fn back_to(&mut self, same: usize) {
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        while self.marks.last().is_some_and(|m| m.pos > same) { let m = self.marks.pop().unwrap(); self.spare.push(m.buf); }
        let mut pos = same;
        if same.saturating_sub(WINDOW) < self.held.0 {
            pos = self.marks.last().map_or(0, |m| m.pos);
            if let Some(m) = self.marks.last() { self.window(m.pos, m.buf, true); self.main.sync(); }
            let seen = self.marks.last().map_or(0, |m| m.seen);
            if let Some(f) = &mut self.flash { f.seen = (seen, pos); f.top = pos; }
            self.held.0 = pos.saturating_sub(WINDOW);
        }
        self.held.1 = pos;
        if let Some(f) = &mut self.flash { f.seen = (f.seen.0.min(pos), f.seen.1.min(pos)); }
        self.tokens.truncate(pos);
        self.truncate_stream_full(pos);
    }
    /// Before `prepare`: if `ids` goes on from a conversation set aside in RAM, brings that one back; if it would overwrite much of
    /// the present one, sets that one aside first. Returns whether one was brought back.
    fn switch_to(&mut self, ids: &[u32]) -> bool {
        if self.opt.park == 0 || ids.is_empty() { return false; }
        let common = |t: &[u32]| crate::source::common(t, ids);
        let newest = |marks: &[Checkpoint], same: usize| marks.iter().map(|m| m.pos).filter(|&p| p <= same).max().unwrap_or(0);
        let same = common(&self.tokens).min(ids.len() - 1);
        let here = if same.saturating_sub(WINDOW) >= self.held.0 { same } else { newest(&self.marks, same) };
        // Where this prompt leaves a conversation we know, the next one may well leave too: a checkpoint there will serve it.
        let fork = self.parked.iter().map(|p| common(&p.tokens)).fold(common(&self.tokens), usize::max);
        if fork >= 1024 && fork + 1024 < ids.len() && self.splits.iter().all(|s| s.abs_diff(fork) > 512) { self.splits.push(fork); }
        let best = self.parked.iter().enumerate().map(|(i, p)| (newest(&p.marks, common(&p.tokens).min(ids.len() - 1)), i)).max(); // (kept, which)
        let next = best.filter(|b| b.0 > here + 1024).map(|(keep, i)| (keep, self.parked.remove(i)));
        // A new answer to the same question loses little; another conversation loses nearly everything.
        if self.tokens.len() >= 2048 && self.tokens.len() - here > self.tokens.len() / 4 { self.set_aside(next.as_ref().map_or(0, |n| self.weight(&n.1))); }
        let Some((keep, p)) = next else { return false };
        self.bring_back(p, keep);
        true
    }
    fn held_bytes(&self) -> usize { HELD + if self.flash.is_some() { DHELD } else { 0 } }
    fn weight(&self, p: &Parked) -> usize { p.size + p.marks.len() * self.held_bytes() }
    /// Buffers for checkpoints go back to the pile, or to the system if there are enough.
    fn recycle(&mut self, marks: Vec<Checkpoint>) {
        for m in marks { if self.spare.len() + self.marks.len() < self.opt.checkpoints.clamp(2, 8) { self.spare.push(m.buf); } else { hip::host_free(m.buf); } }
    }
    fn forget(&mut self, p: Parked) { hip::host_free(p.kv); self.recycle(p.marks); }
    /// Copies the first `n` positions of the blocks without a window to `buf`, or `back` from there; `room`: positions `buf` is laid out for.
    fn whole(&self, n: usize, room: usize, buf: *mut u8, back: bool) {
        let mut at = buf;
        for (part, size) in self.kv.iter().enumerate().filter(|x| full(x.0)).flat_map(|x| [(x.1.0, self.form.k), (x.1.1, self.form.v)]) {
            if back { self.main.copy_h2d(part, at, n * size); } else { self.main.copy_d2h(at, part, n * size); }
            at = unsafe { at.add(room * size) };
        }
    }
    /// `other`: bytes of a conversation that is about to come back and may stay in RAM as well.
    fn set_aside(&mut self, other: usize) {
        self.mark(false); // its end
        let len = self.tokens.len();
        if self.marks.last().is_none_or(|m| m.pos != len) { return; }
        let last = self.marks.len().saturating_sub(3);
        let keeps = self.marks.iter().enumerate().filter(|(i, m)| m.base || *i >= last).count();
        let (room, each) = (len.next_multiple_of(16), self.held_bytes());
        let size = room * self.form.both() * FULL_LAYERS;
        let need = size + keeps * each;
        if need + other > self.opt.park { return; }
        // an earlier copy of the same conversation is of no more use
        while let Some(i) = self.parked.iter().position(|p| self.tokens.starts_with(&p.tokens)) { let p = self.parked.remove(i); self.forget(p); }
        while self.parked.iter().map(|p| self.weight(p)).sum::<usize>() + need + other > self.opt.park {
            let i = (0..self.parked.len()).min_by_key(|&i| self.parked[i].used).unwrap();
            let p = self.parked.remove(i);
            self.forget(p);
        }
        let Ok(kv) = hip::try_host_alloc(size, false) else { return };
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        if self.win > 0 { self.save_stream_full(room, room, kv); } else { self.whole(room, room, kv, false); }
        self.main.sync();
        let (mut marks, mut rest) = (vec![], vec![]);
        for (i, m) in std::mem::take(&mut self.marks).into_iter().enumerate() { if m.base || i >= last { marks.push(m) } else { rest.push(m) } }
        self.recycle(rest);
        while self.spare.len() < 3 { match hip::try_host_alloc(each, false) { Ok(b) => self.spare.push(b), Err(_) => break } }
        self.clock += 1;
        self.parked.push(Parked { tokens: std::mem::take(&mut self.tokens), kv, size, marks, used: self.clock });
        // nothing of it is left here
        self.held = (0, 0);
        if self.win > 0 { self.first = 0; self.stage_prefetched = NO_PREFETCH; }
        if let Some(f) = &mut self.flash { f.seen = (0, 0); f.top = 0; }
    }
    /// Goes on from the first `keep` tokens of `p`, where it has a checkpoint. A copy stays in RAM if most of it lies beyond.
    fn bring_back(&mut self, mut p: Parked, keep: usize) {
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        let old = std::mem::take(&mut self.marks);
        self.recycle(old);
        if self.win > 0 { self.restore_stream_full(&p, keep); } else { self.whole(keep.next_multiple_of(16), p.tokens.len().next_multiple_of(16), p.kv, true); }
        let i = p.marks.iter().position(|m| m.pos == keep).unwrap();
        self.window(keep, p.marks[i].buf, true);
        self.main.sync();
        self.tokens = p.tokens[..keep].to_vec();
        self.held = (keep.saturating_sub(WINDOW), keep);
        if let Some(f) = &mut self.flash { f.seen = (p.marks[i].seen, keep); f.top = keep; }
        if keep > p.tokens.len() / 4 * 3 {
            let after = p.marks.split_off(i + 1);
            self.marks = std::mem::take(&mut p.marks);
            self.recycle(after);
            hip::host_free(p.kv);
        } else {
            if let Some(buf) = self.spare.pop() {
                let m = &p.marks[i];
                unsafe { std::ptr::copy_nonoverlapping(m.buf, buf, self.held_bytes()) };
                self.marks.push(Checkpoint { buf, ..*m });
            }
            self.clock += 1;
            p.used = self.clock;
            self.parked.push(p);
        }
    }
    /// Copies what the blocks with a window need to go on from `pos`: to `buf`, or `back` from there.
    fn window(&self, pos: usize, buf: *mut u8, back: bool) {
        let (from, to) = (pos.saturating_sub(WINDOW) / 16 * 16, pos.next_multiple_of(16));
        let mut at = buf;
        let drafts = self.flash.iter().flat_map(|f| f.kv.iter().map(|kv| (kv, DSLOT)));
        for (kv, size) in self.kv.iter().enumerate().filter(|x| !full(x.0)).map(|x| (x.1, SLOT)).chain(drafts) {
            for part in [kv.0, kv.1] {
                let mut a = from;
                while a < to { // in one piece, or two around the ring's end
                    let slot = a % self.ring;
                    let n = (to - a).min(self.ring - slot);
                    let gpu = part + (slot * size) as Ptr;
                    if back { self.main.copy_h2d(gpu, at, n * size); } else { self.main.copy_d2h(at, gpu, n * size); }
                    at = unsafe { at.add(n * size) };
                    a += n;
                }
            }
        }
        debug_assert!(at as usize - buf as usize <= HELD + if self.flash.is_some() { DHELD } else { 0 });
    }
    /// Keeps a checkpoint at the present position.
    fn mark(&mut self, base: bool) {
        let pos = self.tokens.len();
        if pos < 256 || self.marks.last().is_some_and(|m| m.pos >= pos) || pos.saturating_sub(WINDOW) < self.held.0 { return; }
        if self.spare.is_empty() {
            if self.marks.len() < 2 { return; }
            // drop the one whose loss leaves the smallest gap
            if self.marks.iter().filter(|m| m.base).count() > 2 { self.marks.iter_mut().find(|m| m.base).unwrap().base = false; }
            let i = (0..self.marks.len() - 1).filter(|&i| !self.marks[i].base).min_by_key(|&i| self.marks[i + 1].pos - if i == 0 { 0 } else { self.marks[i - 1].pos }).unwrap_or(0);
            let m = self.marks.remove(i);
            self.spare.push(m.buf);
        }
        let buf = self.spare.pop().unwrap();
        self.main.sync(); // a copy queued right after an event record can overtake the kernels before it
        self.window(pos, buf, false);
        self.main.sync();
        let seen = self.flash.as_ref().map_or(0, |f| if f.seen.1 == pos { f.seen.0 } else { pos }); // the draft model may not have read this far
        self.marks.push(Checkpoint { pos, buf, base, seen });
    }
    /// Reads tokens in chunks; `logits` also gets the logits of every position from the given one on (for checks; slow).
    fn prefill(&mut self, ids: &[u32], mut logits: Option<(usize, &mut dyn FnMut(&[f32]))>) {
        let t0 = Instant::now();
        let (mut at, mut sent) = (0, 0usize);
        while at < ids.len() && !self.cancel.load(Relaxed) {
            let (now, end) = (self.tokens.len(), self.tokens.len() + ids.len() - at);
            // a chunk also ends where a checkpoint is wanted
            let split = self.splits.iter().copied().filter(|&s| s >= now + 256 && s < end).min().map(|s| s - now);
            let t = (ids.len() - at).min(self.opt.chunk).min(split.unwrap_or(usize::MAX));
            if sent >= 2 { self.ev[sent % 2].wait(); } // at most two chunks ahead of the GPU, so that a cancelled prompt ends soon
            if self.win > 0 { self.advance_kv(now + t); }
            let place = unsafe { self.h_ids.add(now) };
            for (i, &id) in ids[at..at + t].iter().enumerate() { unsafe { *place.add(i) = word(id) }; }
            self.graph(p(place), now, t, true, logits.is_none());
            self.stage_parity ^= 1;
            // the draft model needs the last WINDOW tokens before the end, or before a checkpoint
            if logits.is_none() { let from = split.map_or(end, |s| now + s).saturating_sub(WINDOW).clamp(now, now + t); self.remember(from - now, from, now + t - from); }
            self.main.record(self.ev[sent % 2]);
            sent += 1;
            self.wrote(now, t);
            if let Some((from, f)) = logits.as_mut().filter(|l| l.0 < at + t) {
                for i in (from.saturating_sub(at)..t).step_by(WIDEST) {
                    let n = (t - i).min(WIDEST);
                    self.head(self.sc.x + (i * H * 2) as Ptr, n);
                    for r in 0..n { f(&self.row(r)); }
                }
            }
            self.tokens.extend_from_slice(&ids[at..at + t]);
            at += t;
            // One more shortly before the end, for another question about the same text, and one now and then in long prompts.
            let rest = ids.len() - at;
            if split == Some(t) || (self.opt.tail_checkpoint && logits.is_none() && tail_mark(end, rest, t)) { self.mark(true); }
            else if logits.is_none() && rest >= 64 && (rest < self.opt.chunk + 64 || (now + t) / 8192 > now / 8192) { self.mark(rest < self.opt.chunk + 64 && ids.len() >= 4096); } // the end of a long document is worth keeping
        }
        self.main.sync();
        if self.win > 0 { self.spill_copy.sync(); }
        self.times[5] += t0.elapsed().as_secs_f64();
    }
}

impl crate::run::Engine for Engine {
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize) { Engine::prepare(self, ids) }
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool) { Engine::generate(self, first, max, sp, rules, f) }
    fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>) { Engine::feed(self, ids, n, logits) }
    fn prefill(&mut self, ids: &[u32]) { Engine::prefill(self, ids, None) }
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32])) { Engine::prefill(self, ids, Some((from, f))) }
    fn reset(&mut self) { self.main.sync(); if self.win > 0 { self.spill_copy.sync(); self.first = 0; self.stage_parity = 0; self.stage_prefetched = NO_PREFETCH; } if let Some(f) = &mut self.flash { f.seen = (0, 0); f.top = 0; } self.tokens.clear(); self.held = (0, 0); while let Some(m) = self.marks.pop() { self.spare.push(m.buf); } }
    fn switch_to(&mut self, ids: &[u32]) -> bool { Engine::switch_to(self, ids) }
    fn split_at(&mut self, pos: usize) { if pos >= 1024 { self.splits.push(pos); } }
    fn width(&self) -> usize { H }
    fn open_eyes(&mut self, file: Option<&std::path::Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String> { Engine::open_eyes(self, file, pictures) }
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>) { self.pictures = p; }
    fn set_cancel(&mut self, c: Arc<AtomicBool>) { self.cancel = c; }
    fn set_usual(&mut self, usual: std::ops::Range<u32>) { self.usual = usual; }
    fn set_memory(&mut self, _tokens: f32) {}
    fn sources(&mut self, all: &[u32]) { self.look.sources(all) }
    fn tokens(&self) -> &[u32] { &self.tokens }
    fn opt(&mut self) -> &mut Options { &mut self.opt }
    fn times(&mut self) -> &mut [f64; 6] { &mut self.times }
    fn stats(&self) -> Stats { self.stats }
    fn trust(&self) -> String { "-".into() }
    fn pcie(&self) -> f64 { 0.0 }
    fn max_ctx(&self) -> usize { self.ctx }
    fn vram_bytes(&self) -> usize { self.own }
    fn vram_experts(&self) -> usize { 0 }
    fn all_experts(&self) -> usize { 0 }
    fn lookups(&self) -> usize { 0 }
    fn widest(&self) -> usize { WIDEST }
    fn verify_indexer(&mut self) -> Result<String, String> { self.verify_tree() }
    fn verify_sampler(&mut self) -> Result<String, String> { Ok("the kernels of the other engines".into()) }
    fn verify_experts(&mut self) -> Result<String, String> { Ok("no experts in this model".into()) }
    fn profile(&mut self) { println!("not available for this model"); }
    fn timeline(&mut self) { Engine::timeline(self) }
}

#[test]
fn long_draft_uses_live_prefix_only_when_enabled() {
    assert_eq!(draft_scores(false, 262144), (FLAT, LEAST));
    assert_eq!(draft_scores(true, 65535), (FLAT, LEAST));
    assert_eq!(draft_scores(true, 65536), (0.6, 0.09));
    assert_eq!(draft_scores(true, 131072), (0.6, 0.09));
    assert_eq!(draft_scores(true, 1024), (FLAT, LEAST));
}

#[test]
fn tail_checkpoint_uses_one_existing_boundary() {
    let positions = |start: usize, end: usize, chunk: usize| {
        (start..end).step_by(chunk).filter_map(|now| {
            let t = chunk.min(end - now);
            tail_mark(end, end - now - t, t).then_some(now + t)
        }).collect::<Vec<_>>()
    };
    assert!(positions(0, 65535, 1024).is_empty());
    assert_eq!(positions(0, 65536, 1024), [61440]);
    assert_eq!(positions(0, 131007, 1024), [126976]);
    assert_eq!(positions(0, 262079, 1024), [258048]);
    assert!(positions(130000, 131007, 1024).is_empty());
    for chunk in [256, 511, 768, 1024] {
        let marks = positions(1429, 100000, chunk);
        assert_eq!(marks.len(), 1);
        assert!((4097 - chunk..=4096).contains(&(100000 - marks[0])));
    }
}

/// `pyroclast spill-test`: streamed Muse attention against the normal kernels on made-up data.
pub fn spill_test() -> Result<(), String> {
    use crate::gguf::f32_to_f16;
    const KV_K_BYTES: usize = KV_POS * SLOT;
    const FULL_BLOCK_LAYER: usize = 2 * KV_K_BYTES;
    let module = Module::load(hip::gpu().muse())?;
    let s = Stream::new();
    let (k_flash, k_flash_s, k_sum, k_p_attn, k_p_attn_s, k_p_sum) = (module.get("a_flash"), module.get("a_flash_s"), module.get("a_sum"), module.get("p_attn"), module.get("p_attn_s"), module.get("p_sum"));
    let total = KV_POS + 640; // block 0 is spilled, block 1 is in the window
    let ring = 2 * KV_POS;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    let mut kb = vec![0u8; total * SLOT];
    let mut vb = vec![0u8; total * SLOT];
    for i in 0..total * KEYS {
        let x = f32_to_f16(rnd() * 0.5).to_le_bytes();
        kb[2 * i..2 * i + 2].copy_from_slice(&x);
    }
    for i in 0..total * KEYS {
        let x = f32_to_f16(rnd() * 0.5).to_le_bytes();
        vb[2 * i..2 * i + 2].copy_from_slice(&x);
    }
    let upload = |b: &[u8]| -> Ptr { let p = hip::malloc(b.len()); s.copy_h2d(p, b.as_ptr(), b.len()); p };
    let mut wk = vec![0u8; ring * SLOT];
    let mut wv = vec![0u8; ring * SLOT];
    let off = KV_POS * SLOT;
    let tail = (total - KV_POS) * SLOT;
    wk[off..off + tail].copy_from_slice(&kb[off..off + tail]);
    wv[off..off + tail].copy_from_slice(&vb[off..off + tail]);
    let mut block = vec![0u8; FULL_BLOCK_LAYER];
    block[..KV_K_BYTES].copy_from_slice(&kb[..KV_K_BYTES]);
    block[KV_K_BYTES..].copy_from_slice(&vb[..KV_K_BYTES]);
    let (nk, nv) = (upload(&kb), upload(&vb));
    let (wk_dev, wv_dev) = (upload(&wk), upload(&wv));
    let (stage, spill) = (upload(&block), upload(&block));
    let read = |p: Ptr, n: usize| -> Vec<u8> { let mut v = vec![0u8; n]; s.copy_d2h(v.as_mut_ptr(), p, n); s.sync(); v };
    let f32_buf = |n: usize, gen: &mut dyn FnMut() -> f32| -> Ptr {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n { v.push(gen()); }
        let p = hip::malloc(n * 4);
        s.copy_h2d(p, v.as_ptr() as _, n * 4);
        p
    };
    let same = |name: &str, a: Ptr, b: Ptr, n: usize| -> Result<(), String> {
        if read(a, n) != read(b, n) { return Err(format!("spill-test (Muse): {name} differs")); }
        Ok(())
    };
    // Decode: one token at position total - 1, over all positions including block 0 in host spill.
    {
        let (t, pos) = (1usize, total - 1);
        let q = f32_buf(t * HEADS * HD, &mut rnd);
        let y = f32_buf(t * QKGV, &mut rnd);
        let (part_n, dots_n, x_n) = (hip::malloc(t * PARTS * HEADS * HD * 4), hip::malloc(t * PARTS * HEADS * 8), hip::malloc(t * ATT * 2));
        let (part_s, dots_s, x_s) = (hip::malloc(t * PARTS * HEADS * HD * 4), hip::malloc(t * PARTS * HEADS * 8), hip::malloc(t * ATT * 2));
        let (part_b, dots_b, x_b) = (t * PARTS * HEADS * HD * 4, t * PARTS * HEADS * 8, t * ATT * 2);
        for (p, n) in [(part_n, part_b), (dots_n, dots_b), (x_n, x_b), (part_s, part_b), (dots_s, dots_b), (x_s, x_b)] { s.zero(p, n); }
        let an = Attn { y, wq: 0, wk: 0, turns: 0, k: nk, v: nv, q, part: part_n, dots: dots_n, x: x_n, sx: 0, pos: pos as i32, window: 1 << 30, ring: total as i32, t: 1, tree: LINE };
        s.launch(k_flash, ((HEADS / 8 * PARTS) as u32, 1), 64, &an);
        s.launch(k_sum, (HEADS as u32, 1), 128, &an);
        let a_s = Attn { k: wk_dev, v: wv_dev, part: part_s, dots: dots_s, x: x_s, ring: ring as i32, ..an };
        let as_ = AttnS { a: a_s, old: spill, first_pos: KV_POS as u32, pad: 0 };
        s.launch(k_flash_s, ((HEADS / 8 * PARTS) as u32, 1), 64, &as_);
        s.launch(k_sum, (HEADS as u32, 1), 128, &a_s);
        s.sync();
        same("decode x", x_n, x_s, x_b)?;
        same("decode part", part_n, part_s, part_b)?;
        same("decode dots", dots_n, dots_s, dots_b)?;
    }
    // Prompt: eight tokens ending at the end of the first window block, reading staged block 0 and window block 1.
    {
        let (t, pos) = (8usize, total - 8);
        let q = f32_buf(t * HEADS * HD, &mut rnd);
        let y = f32_buf(t * QKGV, &mut rnd);
        let (part_n, dots_n, x_n) = (hip::malloc(t * PROMPT_PARTS * HEADS * HD * 4), hip::malloc(t * PROMPT_PARTS * HEADS * 8), hip::malloc(t * ATT * 2));
        let (part_s, dots_s, x_s) = (hip::malloc(t * PROMPT_PARTS * HEADS * HD * 4), hip::malloc(t * PROMPT_PARTS * HEADS * 8), hip::malloc(t * ATT * 2));
        let (part_b, dots_b, x_b) = (t * PROMPT_PARTS * HEADS * HD * 4, t * PROMPT_PARTS * HEADS * 8, t * ATT * 2);
        for (p, n) in [(part_n, part_b), (dots_n, dots_b), (x_n, x_b), (part_s, part_b), (dots_s, dots_b), (x_s, x_b)] { s.zero(p, n); }
        let grid = ((HEADS / 8 * PROMPT_PARTS) as u32, groups(t, 4));
        let an = Attn { y, wq: 0, wk: 0, turns: 0, k: nk, v: nv, q, part: part_n, dots: dots_n, x: x_n, sx: 0, pos: pos as i32, window: 1 << 30, ring: total as i32, t: t as i32, tree: LINE };
        s.launch(k_p_attn, grid, 128, &an);
        s.launch(k_p_sum, (HEADS as u32, t as u32), 128, &an);
        let a_s = Attn { k: wk_dev, v: wv_dev, part: part_s, dots: dots_s, x: x_s, ring: ring as i32, ..an };
        let as_ = AttnS { a: a_s, old: stage, first_pos: KV_POS as u32, pad: 0 };
        s.launch(k_p_attn_s, grid, 128, &as_);
        s.launch(k_p_sum, (HEADS as u32, t as u32), 128, &a_s);
        s.sync();
        same("prompt x", x_n, x_s, x_b)?;
        same("prompt part", part_n, part_s, part_b)?;
        same("prompt dots", dots_n, dots_s, dots_b)?;
    }
    println!("spill-test (Muse): PASS");
    Ok(())
}

/// `pyroclast kv-test`: attention on keys and values with fewer bits, from the numbers a matrix would leave to the result, against a plain
/// calculation in f64 on what the kernels stored; and how far those are from the f16 ones.
pub fn kv_test() -> Result<(), String> {
    use super::kvq;
    use crate::gguf::{f16_to_f32, f32_to_f16};
    let module = Module::load(hip::gpu().muse())?;
    let s = Stream::new();
    let (total, batch, last) = (KV_POS + 640, 512usize, 16usize); // the blocks before the last 4096 positions lie elsewhere for the kernels of --kv-spill
    let ring = 2 * KV_POS;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    let upload = |b: &[f32]| -> Ptr { let p = hip::malloc(b.len() * 4); s.copy_h2d(p, b.as_ptr() as _, b.len() * 4); s.sync(); p };
    let read = |p: Ptr, n: usize| -> Vec<u8> { let mut v = vec![0u8; n]; s.copy_d2h(v.as_mut_ptr(), p, n); s.sync(); v };
    let floats = |p: Ptr, n: usize| -> Vec<f32> { read(p, n * 4).chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect() };
    let w: Vec<f32> = (0..HD).map(|_| 1.2 + 0.3 * rnd()).collect();
    let (wq, wk) = (upload(&w), upload(&w));
    // some columns are much larger than the others, as in the model
    let tall: Vec<f32> = (0..QKGV).map(|i| if i % 61 == 0 { 9.0 } else { 1.0 }).collect();
    let ys: Vec<Vec<f32>> = (0..total.div_ceil(batch)).map(|_| (0..batch * QKGV).map(|i| rnd() * rnd() * 3.0 * tall[i % QKGV]).collect()).collect();
    let dev: Vec<Ptr> = ys.iter().map(|y| upload(y)).collect();
    let (q, part, dots, x) = (hip::malloc(batch * ATT * 4), hip::malloc(BATCH * PARTS * ATT * 4), hip::malloc(BATCH * PARTS * HEADS * 8), hip::malloc(batch * ATT * 2));
    let args = |k: Ptr, v: Ptr, y: Ptr, pos: usize, t: usize, ring: usize| Attn { y, wq, wk, turns: 0, k, v, q, part, dots, x, sx: 0, pos: pos as i32, window: 1 << 30, ring: ring as i32, t: t as i32, tree: LINE };
    let (pos, t) = (total - last, last);
    let seen: Vec<f32> = (pos..total).flat_map(|p| ys[p / batch][p % batch * QKGV..(p % batch + 1) * QKGV].to_vec()).collect();
    let asked = upload(&seen);
    for kv in [Kv::Int8, Kv::K6v4, Kv::Q4] {
        let form = Form::of(kv)?;
        let l = Less::new(&module, kv).unwrap();
        let (kb, vb) = match kv { Kv::Int8 => (8, 8), Kv::K6v4 => (6, 4), _ => (4, 4) };
        let room = total.next_multiple_of(KV_POS);
        let (k, v, wk_, wv_) = (hip::malloc(room * form.k), hip::malloc(room * form.v), hip::malloc(ring * form.k), hip::malloc(ring * form.v));
        let block = hip::malloc(KV_POS * form.both());
        for (i, &y) in dev.iter().enumerate() {
            let (at, n) = (i * batch, batch.min(total - i * batch));
            s.launch(l.prep, ((HEADS + KEYH) as u32, n as u32), 128, &args(k, v, y, at, n, room));
            s.launch(l.prep, ((HEADS + KEYH) as u32, n as u32), 128, &args(wk_, wv_, y, at, n, ring));
        }
        s.sync();
        let (kr, vr) = (read(k, room * form.k), read(v, room * form.v));
        let old: Vec<u8> = [&kr[..KV_POS * form.k], &vr[..KV_POS * form.v]].concat();
        s.copy_h2d(block, old.as_ptr(), old.len());
        s.sync();
        // the block that left the window must not be needed there
        s.zero(wk_, KV_POS * form.k); s.zero(wv_, KV_POS * form.v);
        let keys: Vec<[f32; 128]> = (0..total * KEYH).map(|i| kvq::key(&kr[i * form.k / KEYH..], kb)).collect();
        let vals: Vec<[f32; 128]> = (0..total * KEYH).map(|i| { let (p, h) = (i / KEYH, i % KEYH); kvq::value(&vr[(p / 4 * KEYH + h) * 4 * form.v / KEYH..], vb, p % 4) }).collect();
        if let Some(bad) = keys.iter().chain(&vals).flatten().find(|x| f16_to_f32(f32_to_f16(**x)) != **x) { return Err(format!("kv-test (Muse), {}: {bad} is not an f16", kv.name())); }
        // how far what is stored is from what the f16 KV would hold
        let (mut off, mut all) = ([0f64; 2], [0f64; 2]);
        for i in 0..total * KEYH {
            let (p, h) = (i / KEYH, i % KEYH);
            let y = &ys[p / batch][p % batch * QKGV..];
            let from = |at: usize| -> Vec<f64> { y[at + h * HD..at + (h + 1) * HD].iter().map(|&x| x as f64).collect() };
            let mut a = from(2 * ATT);
            let r = 1.0 / (a.iter().map(|x| x * x).sum::<f64>() / HD as f64 + 1e-5).sqrt();
            for (x, w) in a.iter_mut().zip(&w) { *x *= r * *w as f64; }
            for (which, (a, got)) in [(a, &keys[i]), (from(2 * ATT + KEYS), &vals[i])].into_iter().enumerate() {
                let mut b: Vec<f64> = got.iter().map(|&x| x as f64).collect();
                kvq::turn(&mut b);
                for (a, b) in a.iter().zip(&b) { off[which] += (a - b / 16.0).powi(2); all[which] += a * a; }
            }
        }
        let far = |i: usize| (off[i] / all[i]).sqrt();
        let most = |bits: usize| match bits { 8 => 0.01, 6 => 0.03, _ => 0.13 };
        if far(0) > most(kb) || far(1) > most(vb) { return Err(format!("kv-test (Muse), {}: keys are off by {:.4}, values by {:.4}", kv.name(), far(0), far(1))); }
        // the attention itself
        s.launch(l.prep, ((HEADS + KEYH) as u32, t as u32), 128, &args(k, v, asked, pos, t, room));
        s.sync();
        let qs = floats(q, t * ATT);
        let mut want = vec![0f64; t * ATT];
        for (i, out) in want.chunks_exact_mut(HD).enumerate() {
            let (row, h) = (i / HEADS, i % HEADS);
            let n = pos + row + 1;
            let score: Vec<f64> = (0..n).map(|p| (0..HD).map(|d| qs[i * HD + d] as f64 * keys[p * KEYH + h / 16][d] as f64).sum::<f64>() / (HD as f64).sqrt()).collect();
            let m = score.iter().copied().fold(f64::MIN, f64::max);
            let mut z = 0.0;
            for (p, s) in score.iter().enumerate() { let c = (s - m).exp(); z += c; for d in 0..HD { out[d] += c * vals[p * KEYH + h / 16][d] as f64; } }
            kvq::turn(out);
            for d in 0..HD { out[d] *= 1.0 / 16.0 / z / (1.0 + (-seen[row * QKGV + ATT + h * HD + d] as f64).exp()); }
        }
        let size = (want.iter().map(|x| x * x).sum::<f64>() / want.len() as f64).sqrt();
        let mut told = vec![];
        let a = args(k, v, asked, pos, t, room);
        let sa = AttnS { a: Attn { k: wk_, v: wv_, ring: ring as i32, ..a }, old: block, first_pos: KV_POS as u32, pad: 0 };
        for name in ["writing", "prompt", "writing, blocks in RAM", "prompt, blocks in RAM"] {
            s.zero(x, t * ATT * 2);
            let grid = ((HEADS / 8 * PROMPT_PARTS) as u32, groups(t, 4));
            match name {
                "writing" => {
                    let unit = unit(pos);
                    let a = Attn { window: unit as i32, ..a };
                    let (whole, all) = (pos / unit, (pos + t - 1) / unit + 1);
                    s.launch(l.long, ((HEADS / 8) as u32 * (whole as u32 * groups(t, 4) + ((all - whole) * t) as u32), 1), 128, &a);
                    s.launch(l.long_sum, (HEADS as u32, t as u32), 128, &a);
                }
                "prompt" => { s.launch(l.prompt, grid, 128, &a); s.launch(l.prompt_sum, (HEADS as u32, t as u32), 128, &a); }
                "writing, blocks in RAM" => { s.launch(l.flash_s, ((HEADS / 8 * PARTS) as u32, t as u32), 64, &sa); s.launch(l.sum, (HEADS as u32, t as u32), 128, &sa.a); }
                _ => { s.launch(l.prompt_s, grid, 128, &sa); s.launch(l.prompt_sum, (HEADS as u32, t as u32), 128, &sa.a); }
            }
            s.sync();
            let got: Vec<f32> = read(x, t * ATT * 2).chunks_exact(2).map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]]))).collect();
            let worst = got.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs() / (size + b.abs())).fold(0.0, f64::max);
            told.push(format!("{name} {worst:.5}"));
            if worst.is_nan() || worst > 0.002 { return Err(format!("kv-test (Muse), {}: {name} is off by up to {worst:.5}; before: {}", kv.name(), told.join(", "))); }
        }
        println!("kv-test (Muse), {}: keys off by {:.4}, values by {:.4} of their size; the result differs from f64 by at most: {}", kv.name(), far(0), far(1), told.join(", "));
        for p in [k, v, wk_, wv_, block] { hip::free(p); }
    }
    println!("kv-test (Muse): PASS");
    Ok(())
}
