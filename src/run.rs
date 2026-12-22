// What the programs around an engine see of it, whichever model it runs.
use crate::grammar::Rules;
use crate::picture::Picture;
use std::path::Path;
use std::sync::{atomic::AtomicBool, Arc};

#[derive(Default, Clone, Copy)]
pub struct Stats { pub lookups: u64, pub cold: u64, pub reads: u64, pub swaps: u64, pub cpu_us: u64, pub passes: u64, pub guesses: u64, pub right: u64 }

#[derive(Clone, Copy, Debug)]
pub struct Sampling { pub temp: f32, pub top_p: f32, pub min_p: f32, pub top_k: i32, pub seed: u64, pub penalty: Penalty }
/// `repeat` divides the score of every token among the last `window` ones, the question included; `frequency` (times how often)
/// and `presence` are subtracted for tokens of the answer.
#[derive(Clone, Copy, Debug)]
pub struct Penalty { pub repeat: f32, pub window: usize, pub frequency: f32, pub presence: f32 }
impl Default for Penalty { fn default() -> Penalty { Penalty { repeat: 1.0, window: 64, frequency: 0.0, presence: 0.0 } } }

/// How keys and values are kept (--kv): as f16, which is exact, or at 8.25 or 4.5 bits per element for more context (Qwen4 only;
/// see src/qwen4/kvq.rs).
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub enum Kv { #[default] F16, Nvfp4, Q4, Int8 }
impl Kv {
    pub fn parse(s: &str) -> Result<Kv, String> {
        match s.to_ascii_lowercase().as_str() { "f16" => Ok(Kv::F16), "nvfp4" => Ok(Kv::Nvfp4), "q4_0" | "q4" => Ok(Kv::Q4), "int8" | "i8" => Ok(Kv::Int8), _ => Err(format!("--kv: '{s}' is none of f16, int8, nvfp4, q4_0")) }
    }
    /// Bits of an element of a key or value, scales apart.
    pub fn bits(self) -> usize { match self { Kv::F16 => 16, Kv::Int8 => 8, _ => 4 } }
    pub fn name(self) -> &'static str { match self { Kv::F16 => "f16", Kv::Nvfp4 => "nvfp4", Kv::Q4 => "q4_0", Kv::Int8 => "int8" } }
}
/// `ram`: bytes of RAM the engine may still take, if known.
/// `cpu_pace`: how much longer than on the PC of the estimates (`COST`) the processor takes to read an expert, and to calculate with it;
/// None: the engine measures it.
pub struct Options { pub cpu_pace: Option<(f64, f64)>, pub tail_checkpoint: bool, pub prefill_ahead: bool, pub prefill_flush_events: usize, pub prefill_stage_parts: usize, pub prefill_cpu_cost: f64, pub prefill_cpu_cost_1k: Option<f64>, pub ram: Option<usize>, pub chunk: usize, pub reserve: f64, pub card: usize, pub threads: usize, pub ctx: usize, pub swaps: usize, pub belt: Option<usize>, pub checkpoints: usize, pub park: usize, pub kv: Kv, pub guess: usize, pub copy: usize, pub bar: f32, pub memory: f32, pub profile: Option<std::path::PathBuf> }


/// On the 5700X and 7900 XTX, copying one expert per 40 new tokens overlaps
/// the previous layer. Shorter chunks seldom need all predicted experts.
/// On long chunks the GPU is busy enough without borrowing more cache slots.
pub fn nemo_prefetch(tokens: usize) -> usize {
    if (1024..=6144).contains(&tokens) { (tokens / 40).min(80) } else { 0 }
}

#[test]
fn nemo_prefetch_limits() {
    for (n, expected) in [(0, 0), (1023, 0), (1024, 25), (2048, 51), (4096, 80),
                          (6144, 80), (6145, 0), (16384, 0)] {
        assert_eq!(nemo_prefetch(n), expected);
    }
}

/// With short chunks, CPU computation can overlap transfers of missing experts.
/// Scale the estimate by the number of new tokens, capped at the fixed cost.
pub fn prefill_cost(fixed: f64, per_1k: Option<f64>, tokens: usize) -> f64 {
    match per_1k {
        Some(cost) => fixed.min(cost * (tokens.max(1024) as f64 / 1024.0)),
        None => fixed,
    }
}

#[test]
fn prefill_cost_limits() {
    for size in [1, 512, 1024, 1536, 4096, 16384] {
        assert_eq!(prefill_cost(64.0, None, size), 64.0);
    }
    for (size, want) in [(1, 4.0), (512, 4.0), (1024, 4.0), (1536, 6.0),
                         (4096, 16.0), (16384, 64.0), (32768, 64.0)] {
        assert_eq!(prefill_cost(64.0, Some(4.0), size), want);
    }
    assert_eq!(prefill_cost(1.0, Some(4.0), 512), 1.0);
}

/// One model on one GPU with one conversation at a time. src/engine.rs implements it once per model.
pub trait Engine: Send {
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
    fn open_eyes(&mut self, file: Option<&Path>, pictures: &[(usize, Arc<Picture>)]) -> Result<(), String>;
    fn set_pictures(&mut self, p: Vec<(usize, Arc<Picture>)>);
    fn set_cancel(&mut self, c: Arc<AtomicBool>);
    /// Ordinary tokens, the ones repetition penalties apply to.
    fn set_usual(&mut self, usual: std::ops::Range<u32>);
    fn set_memory(&mut self, tokens: f32);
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
    fn timeline(&mut self);
    fn share_test(&mut self) -> Result<String, String> { Err("this model keeps no experts in RAM".into()) }
}
