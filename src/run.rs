// What the programs around an engine see of it, whichever model it runs.
use crate::grammar::Rules;
use crate::picture::Picture;
use std::path::Path;
use std::sync::{atomic::AtomicBool, Arc};

#[derive(Default, Clone, Copy)]
pub struct Stats { pub lookups: u64, pub cold: u64, pub reads: u64, pub swaps: u64, pub cpu_us: u64, pub passes: u64, pub guesses: u64, pub right: u64, /// experts read from the SSD while writing, and how long the GPU waited for them
    pub ssd: u64, pub ssd_us: u64 }

#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temp: f32, pub top_p: f32, pub min_p: f32, pub top_k: i32, pub seed: u64, pub penalty: Penalty }
/// `repeat` divides the score of every token among the last `window` ones, the question included; `frequency` (times how often)
/// and `presence` are subtracted for tokens of the answer.
#[derive(Clone, Copy, Debug)]
pub struct Penalty { pub repeat: f32, pub window: usize, pub frequency: f32, pub presence: f32 }
impl Default for Penalty { fn default() -> Penalty { Penalty { repeat: 1.0, window: 64, frequency: 0.0, presence: 0.0 } } }

/// How keys and values are kept (--kv): as f16, which is exact, or in fewer bits for more context (Qwen4 and Muse;
/// see src/qwen4/kvq.rs and src/muse/kvq.rs).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Kv { #[default] F16, Nvfp4, Q4, Int8, K6v4 }
impl Kv {
    pub fn parse(s: &str) -> Result<Kv, String> {
        match s.to_ascii_lowercase().as_str() { "f16" => Ok(Kv::F16), "nvfp4" => Ok(Kv::Nvfp4), "q4_0" | "q4" => Ok(Kv::Q4), "int8" | "i8" => Ok(Kv::Int8), "k6v4" => Ok(Kv::K6v4), _ => Err(format!("--kv: '{s}' is none of f16, int8, k6v4, nvfp4, q4_0")) }
    }
    /// Bits of an element of a key or value, scales apart.
    pub fn bits(self) -> &'static str { match self { Kv::F16 => "16", Kv::Int8 => "8", Kv::K6v4 => "6 and 4", _ => "4" } }
    pub fn name(self) -> &'static str { match self { Kv::F16 => "f16", Kv::Nvfp4 => "nvfp4", Kv::Q4 => "q4_0", Kv::Int8 => "int8", Kv::K6v4 => "k6v4" } }
}
/// `ram`: bytes of RAM the engine may still take, if known.
/// `ssd`: whether the rarest experts may stay on the SSD: only if there is no other way (None), rather than a short context, or never.
/// `cpu_pace`: how much longer than on the PC of the estimates (`COST`) the processor takes to read an expert, and to calculate with it;
/// None: the engine measures it.
pub struct Options { pub ssd: Option<bool>, pub kv_spill: usize, pub kv_window: usize, pub kv_budget: Option<usize>, pub dflash: bool, pub verify_drafts: bool, pub parallel: usize, pub slots: usize, pub cpu_pace: Option<(f64, f64)>, pub tail_checkpoint: bool, pub prefill_ahead: bool, pub prefill_flush_events: usize, pub prefill_stage_parts: usize, pub prefill_cpu_cost: f64, pub prefill_cpu_cost_1k: Option<f64>, pub ram: Option<usize>, pub chunk: usize, pub reserve: f64, pub card: usize, pub threads: usize, pub ctx: usize, pub ctx_asked: bool, pub swaps: usize, pub belt: Option<usize>, pub checkpoints: usize, pub park: usize, pub kv: Kv, pub guess: usize, pub copy: usize, pub bar: f32, pub memory: f32, pub profile: Option<std::path::PathBuf> }

/// One full context must fit. When the scheduler enforces a smaller total
/// than one context per slot, the remaining space can hold more experts.
pub fn shared_kv_pages(per_slot: usize, slots: usize, budget: Option<usize>, page: usize) -> usize {
    let all = per_slot.saturating_mul(slots);
    budget.map_or(all, |n| all.min((n / page).max(per_slot).max(slots)))
}

#[test]
fn shared_page_reservation() {
    let pages = |n, cap| shared_kv_pages(256, n, cap, 4096);
    assert_eq!(pages(8, None), 2048);
    assert_eq!(pages(8, Some(1 << 20)), 256);
    assert_eq!(pages(4, Some(3 << 19)), 384);
    assert_eq!(pages(2, Some(4 << 20)), 512);
    assert_eq!(pages(2, Some(0)), 256); // an invalid cap can't shrink a single context
    assert_eq!(pages(1, None), 256);
}


/// On Mainframe, tool results of several hundred tokens already benefit
/// from overlapping the next layer's transfers. Keep the single-slot
/// schedule. Tiny requests rarely need enough of the predicted experts.
pub fn nemo_prefetch(tokens: usize, parallel: usize) -> usize {
    let (minimum, per) = if parallel > 1 { (320, 10) } else { (1024, 40) };
    if (minimum..=6144).contains(&tokens) { (tokens / per).min(80) } else { 0 }
}

#[test]
fn nemo_prefetch_limits() {
    for (n, expected) in [(0, 0), (1023, 0), (1024, 25), (2048, 51), (4096, 80),
                          (6144, 80), (6145, 0), (16384, 0)] {
        assert_eq!(nemo_prefetch(n, 1), expected);
    }
    for (n, expected) in [(0, 0), (319, 0), (320, 32), (512, 51), (799, 79), (800, 80),
                          (1024, 80), (6144, 80), (6145, 0), (16384, 0)] {
        assert_eq!(nemo_prefetch(n, 8), expected);
    }
}

/// With short chunks, CPU computation can overlap transfers of missing experts.
/// Scale the estimate by the number of new tokens, capped at the fixed cost.
pub fn prefill_cost(fixed: f64, per_1k: Option<f64>, tokens: usize, parallel: usize) -> f64 {
    // At small batch sizes the grouped AVX2 path can finish more work
    // during the same transfers. Preserve the single-slot cost model.
    let floor = if parallel > 1 { 0.55 } else { 1.0 };
    match per_1k {
        Some(cost) => fixed.min(cost * (tokens as f64 / 1024.0).max(floor)),
        None => fixed,
    }
}

#[test]
fn prefill_cost_limits() {
    for size in [1, 512, 1024, 1536, 4096, 16384] {
        assert_eq!(prefill_cost(64.0, None, size, 1), 64.0);
    }
    for (size, want) in [(1, 4.0), (512, 4.0), (1024, 4.0), (1536, 6.0),
                         (4096, 16.0), (16384, 64.0), (32768, 64.0)] {
        assert_eq!(prefill_cost(64.0, Some(4.0), size, 1), want);
    }
    assert_eq!(prefill_cost(1.0, Some(4.0), 512, 1), 1.0);
    assert_eq!(prefill_cost(64.0, None, 96, 8), 64.0);
    assert_eq!(prefill_cost(64.0, Some(2.0), 96, 8), 1.1);
    assert_eq!(prefill_cost(64.0, Some(2.0), 768, 2), 1.5);
    assert_eq!(prefill_cost(64.0, Some(2.0), 2048, 8), 4.0);
    assert_eq!(prefill_cost(1.0, Some(2.0), 512, 8), 1.0);
}

// One guaranteed target row per lane. Keep GdpPack and Gather in
// kernels/nemochonk.cpp and the page owner bit mask in sync.
pub const MAX_SLOTS: usize = 8;

/// A prompt between cache lookup and generation. The trailing token(s) go through decode.
pub struct Reading {
    pub pos: usize, pub cached: usize, pub same: usize, pub end: usize,
    /// Length and checkpoint status of the in-progress chunk, if any.
    pub held: Option<(usize, bool)>,
}

pub struct Prefill<'a> {
    pub slot: usize,
    pub ids: &'a [u32],
    pub plan: &'a mut Reading,
}
pub struct Lane<'a> {
    pub slot: usize,
    pub input: u32,
    pub remaining: usize,
    pub priority: i32,
    pub sp: &'a Sampling,
    pub rules: Option<&'a mut Rules>,
    pub emit: Box<dyn FnMut(u32) -> bool + 'a>,
}

/// Generation that can make progress between layers of a prompt.
/// Each call accounts for the tokens emitted before the scheduler resumes.
pub struct Turns<'a> {
    pub lanes: Vec<Lane<'a>>,
    pub stats: [Stats; MAX_SLOTS],
    pub arrivals: Option<(&'a std::sync::atomic::AtomicUsize, usize)>,
    pub interrupted: bool,
    pub batches: u64,
    pub passes: u64,
    pub priority: i32,
}
/// A single owner schedules these operations at synchronized chunk or decode boundaries.
pub trait Slots {
    /// One low-priority stream may wait in the existing RAM parking budget.
    fn suspend(&mut self, slot: usize) -> bool;
    fn resume(&mut self, slot: usize);
    fn abandon(&mut self);
    fn kv_usage(&self) -> (usize,usize);
    fn prompt_spills(&self) -> u64;
    fn capacity(&self) -> (usize, usize);
    fn interleaved_limit(&self) -> usize;
    fn reclaim(&mut self, free: &[usize], selected: usize, spare: usize);
    fn select(&mut self, slot: usize);
    fn preferred(&self, ids: &[u32], free: &[usize], waiting: &[&[u32]],
                 recent_images: &[u8; MAX_SLOTS]) -> usize;
    fn begin(&mut self, ids: &[u32]) -> Reading;
    /// Install speculative copy candidates only in the requesting slot.
    fn sources_for(&mut self, slot: usize, texts: &[u32]);
    /// Advance a set of prompts, sharing prefix or expert work where possible.
    fn read(&mut self, prompts: &mut [Prefill], turns: &mut Turns);
    /// Advance one stream until its limit or another request arrives.
    fn stream(&mut self, lane: Lane, active: &std::sync::atomic::AtomicUsize) -> bool;
    fn decode(&mut self, lanes: &mut [Lane]) -> [Stats; MAX_SLOTS];
    fn end_batch(&mut self);
    fn settle(&mut self);
}

/// One of several answers that are being written: its slot, its rules, who gets the tokens (false: stop), and whether it is over.
pub struct Pen<'a> { pub slot: usize, pub rules: Option<&'a mut Rules>, pub f: &'a mut dyn FnMut(u32) -> bool, pub over: bool }
/// How an answer was written. A pass for several chats counts for each of them, and so do the experts it looked up.
#[derive(Default, Clone, Copy)]
pub struct Told { pub passes: u64, pub guesses: u64, pub right: u64, pub lookups: u64, pub cold: u64 }

/// One model on one GPU, with one conversation at a time or, with --slots, several. src/engine.rs implements it once per model.
pub trait Engine: Send {
    fn parallel_slots(&mut self) -> Option<&mut dyn Slots> { None }
    fn prepare(&mut self, ids: &[u32]) -> (usize, usize);
    fn generate(&mut self, first: u32, max: usize, sp: &Sampling, rules: Option<&mut Rules>, f: &mut dyn FnMut(u32) -> bool);
    fn feed(&mut self, ids: &[u32], n: usize, logits: Option<&mut dyn FnMut(&[f32])>);
    fn prefill(&mut self, ids: &[u32]);
    fn prefill_logits(&mut self, ids: &[u32], from: usize, f: &mut dyn FnMut(&[f32]));
    fn reset(&mut self);
    fn switch_to(&mut self, ids: &[u32]) -> bool;
    fn split_at(&mut self, pos: usize);
    /// The next prompt's last `n` tokens will be missing when the chat goes on: `prepare` keeps its checkpoint before them.
    fn passing(&mut self, _n: usize) {}
    /// Values per token between the layers: what a picture reader has to put out.
    fn width(&self) -> usize;
    fn open_eyes(&mut self, file: Option<&Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String>;
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>);
    fn set_cancel(&mut self, c: Arc<AtomicBool>);
    /// Ordinary tokens, the ones repetition penalties apply to.
    fn set_usual(&mut self, usual: std::ops::Range<u32>);
    fn set_memory(&mut self, tokens: f32);
    /// Text the next answer may copy, besides the chat itself (source.rs): only for guesses.
    fn sources(&mut self, all: &[u32]);
    fn tokens(&self) -> &[u32];
    fn opt(&mut self) -> &mut Options;
    /// Seconds of reading: waiting for routing, planning, CPU, -, the end, in all.
    fn times(&mut self) -> &mut [f64; 6];
    fn stats(&self) -> Stats;
    fn trust(&self) -> String;
    fn pcie(&self) -> f64;
    fn max_ctx(&self) -> usize;
    fn vram_bytes(&self) -> usize;
    fn vram_experts(&self) -> usize;
    fn all_experts(&self) -> usize;
    /// Expert look-ups per token.
    fn lookups(&self) -> usize;
    /// Most tokens in one decode pass.
    fn widest(&self) -> usize;
    fn verify_indexer(&mut self) -> Result<String, String>;
    fn verify_sampler(&mut self) -> Result<String, String>;
    fn verify_experts(&mut self) -> Result<String, String>;
    fn profile(&mut self);
    /// Count routing choices during a dedicated offline calibration run.
    fn expert_profile(&mut self, _samples: &[Vec<u32>], _n: usize, _eos: u32) -> Result<Vec<u8>, String> { Err("this model has no routed experts".into()) }
    fn timeline(&mut self);
    fn share_test(&mut self) -> Result<String, String> { Err("this model keeps no experts in RAM".into()) }
    // ---- several chats at once: only for engines whose `slots` is more than 1. `busy`: the slots that read or write, the oldest first.
    fn slots(&self) -> usize { 1 }
    /// While this is set, `write` returns after the next pass.
    fn set_pause(&mut self, _: Arc<AtomicBool>) {}
    /// Finds a slot for a prompt and makes it the present one; with whatever is known of the prompt already. None: there is no room now.
    /// The second value: whether a chat came back from RAM.
    fn seat(&mut self, _ids: &[u32], _pictures: &[(usize, Arc<Picture>)], _busy: &[usize]) -> Option<(usize, bool)> { None }
    /// The busy slots that can go on now. If their contexts have outgrown the VRAM, the newest wait in RAM.
    fn settle(&mut self, _busy: &[usize]) -> Vec<usize> { vec![] }
    fn select(&mut self, _slot: usize) {}
    /// `prepare` for the present slot, but at most about `most` tokens: (tokens known already, tokens read, whether that was all).
    fn read(&mut self, _ids: &[u32], _most: usize) -> (usize, usize, bool) { unreachable!() }
    fn begin(&mut self, _first: u32, _max: usize, _sp: &Sampling) {}
    /// Goes on with these answers, until one is over or `pause` is set, or for a while.
    fn write(&mut self, _pens: &mut [Pen]) {}
    /// The slot is free again.
    fn finish(&mut self, _slot: usize) -> Told { Told::default() }
}
