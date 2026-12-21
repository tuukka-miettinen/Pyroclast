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

/// `ram`: bytes of RAM the engine may still take, if known.
pub struct Options { pub ram: Option<usize>, pub prefill_cpu_cost: f64, pub prefill_cpu_cost_1k: Option<f64>, pub prefill_flush_events: usize, pub prefill_stage_parts: usize, pub chunk: usize, pub reserve: f64, pub card: usize, pub threads: usize, pub ctx: usize, pub swaps: usize, pub checkpoints: usize, pub park: usize, pub guess: usize, pub copy: usize, pub bar: f32, pub memory: f32, pub profile: Option<std::path::PathBuf> }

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
    fn verify_indexer(&self) -> Result<String, String>;
    fn verify_sampler(&mut self) -> Result<String, String>;
    fn verify_experts(&mut self) -> Result<String, String>;
    fn profile(&mut self);
    fn timeline(&self);
}
