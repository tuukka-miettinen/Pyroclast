// Pyroclast: a from-scratch inference engine for NemoChonk Nano 95B, Qwen4 35B-A3B and Muse Glimmer 1.5 30B on one Radeon (RDNA 2, 3 or 4) and a Ryzen.
mod cpu;
#[allow(dead_code)] // not wired in yet
mod deepseek;
mod fetch;
mod gguf;
mod grammar;
mod hip;
mod json;
mod mem;
mod muse;
mod nemochonk;
mod picture;
mod platform;
mod probe;
mod prompt;
mod qwen4;
mod flash;
mod responses;
mod rows;
mod run;
mod server;
mod source;
mod store;
#[cfg(target_os = "linux")]
mod thermal;
mod tok;
mod ui;
mod unicode;
mod win;

use run::{Engine, Options, Penalty, Sampling, Stats};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// From Cargo.toml. CHANGELOG.md says what each version brought.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const USAGE: &str = "Pyroclast - NemoChonk, Qwen4, Qwen3.8-Flash-Next, Muse Glimmer or DeepSeek V4.1 Flash on one Radeon (RDNA 2, 3 or 4)

  pyroclast serve [--port 8083,8082] [--park 8] [--parallel 1..8]                      OpenAI-compatible server (--park: GiB of RAM for conversations set aside)
                  [--kv-budget TOKENS]                               total KV pool limit for all slots (multiples of 4096)
                  [--slots 1..16]                                    upstream scheduler, mutually exclusive with --parallel > 1
                  [--tailscale on|off]                               discover this machine's Tailscale Serve name (default off)
                  [--hosts NAME,NAME]                                names under which a proxy on this PC is reached
                  [--allow-host HOST]                                explicit HTTPS proxy name, overriding Tailscale discovery
                  [--bind ADDR]                                      address to listen on (default 127.0.0.1: this PC only; 0.0.0.0: the network)
  pyroclast ui [--port 8090] [--browser off] [--models DIR]           a page in the browser: start and stop models, settings, chat (also without the word ui)
  pyroclast chat TEXT [--file DOCUMENT] [--picture FILE] [--system TEXT] [--effort none|low|high|max]   one answer, printed as it is written
  pyroclast bench [--pp 4096] [--tg 256] [--rounds 3]                speed of reading and writing
  pyroclast logits --ids FILE --from N --out FILE [--mode decode|prefill]   raw logits of both paths
  pyroclast check [--at 60,3000] [--n 12] [--text FILE]               do both paths give the same answers?
  pyroclast same [--at 900,5000] [--n 200] [--parallel 1..8 | --slots 1..16]          does guessing ahead leave the text unchanged?
          [--tails on]                                                               also pack unequal prompt suffixes (NemoChonk or DeepSeek, multiple slots)
  pyroclast tune --set bar|memory|swaps|guess --to 0.2,0.3           writing speed in chats for several settings
  pyroclast profile                                                  time of every decode kernel
  pyroclast expert-profile --prompts FILE --out NEW_FILE [--n 160]   count expert usage on one chat per line
  pyroclast expert-profile --text FILE --out NEW_FILE                count expert usage on a calibration document
  pyroclast tokens TEXT | --file FILE                                token ids
  pyroclast see FILE [--out FILE]                                    reads one picture with the picture reader alone
  pyroclast probe                                                    hardware checks, no model needed
  pyroclast --version                                                which version this is

Common: --model nemochonk|qwen4|qwen4-4bit|qwen4-3bit|qwen4-unbound|flash-next|deepseek|muse|muse-int4|muse-3bit|DIR  --ple FILE (Qwen4 and DeepSeek: n-gram table from a separate GGUF)  --ctx N (defaults to the model limit if it fits)  --chunk 16384  --reserve GIB (VRAM left for others)  --swaps 16 (8-bit Qwen4: 32)  --guess 3 (tokens guessed per pass, 0 = off)  --draft DIR|off (draft head or draft model)  --dflash2 DIR (NemoChonk BF16 block drafter)
        --expert-profile FILE (start with a custom NemoChonk expert placement)
        --gpu N (which graphics card, if there are several)  --card GIB (use no more VRAM than a card of this size has)  --ram GIB (use no more RAM than this)
        --ssd auto|on|off (whether the rarest experts may stay on the SSD: if they fit nowhere else, for a longer context too, or never)
        --table auto|ram|disk (Qwen4: whether its word table for the layers lies in RAM or stays on the SSD)
        --threads N (default: the processor's cores, at most 16)  --simd avx2|avx512 (default: the best the processor has)
Prefill: --prefill-cpu-cost 1  [--prefill-cpu-cost-1k N]            CPU cost relative to the model estimate
         [--tail-checkpoint on|off]                                 NemoChonk and Muse: save a prefix for edits near the end (default off)
         [--prefill-ahead on|off]                                   NemoChonk: prefetch experts on medium chunks (default off)
         [--prefill-flush-events N]  [--prefill-stage-parts N]     override submission markers and staging ring size
        --kv f16|int8|nvfp4|q4_0 (Qwen4) or f16|int8|k6v4|q4_0 (NemoChonk and Muse). Compressed KV is approximate. NemoChonk needs --parallel 1 with compressed KV.
        --kv-spill GIB (stream old KV blocks to page-locked RAM, default 0 = off, requires --parallel 1)  --kv-window N (blocks of 4096 positions kept in VRAM, default auto)
Sampling: --n 2048  --temp 0.7  --top-p 0.95  --min-p 0.005  --top-k 0  --seed N  --repeat 1.0 --window 64  --frequency 0  --presence 0";

pub struct Args { pub pos: Vec<String>, opt: HashMap<String, String> }
impl Args {
    fn parse(it: impl Iterator<Item = String>) -> Result<Args, String> {
        let (mut pos, mut opt) = (vec![], HashMap::new());
        let mut it = it.peekable();
        while let Some(a) = it.next() {
            match a.strip_prefix("--") {
                Some(k) => { let v = it.next().ok_or_else(|| format!("--{k} needs a value"))?; opt.insert(k.to_string(), v); }
                None => pos.push(a),
            }
        }
        Ok(Args { pos, opt })
    }
    pub fn str(&self, k: &str) -> Option<&str> { self.opt.get(k).map(|s| s.as_str()) }
    pub fn num<T: std::str::FromStr>(&self, k: &str, d: T) -> Result<T, String> {
        match self.opt.get(k) { None => Ok(d), Some(v) => v.parse().map_err(|_| format!("--{k}: '{v}' is not a valid number")) }
    }
    pub fn sampling(&self) -> Result<Sampling, String> {
        let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64);
        Ok(Sampling { temp: self.num("temp", 0.7)?, top_p: self.num("top-p", 0.95)?, min_p: self.num("min-p", 0.005)?, top_k: self.num("top-k", 0)?, seed: self.num("seed", seed)?,
            penalty: Penalty { repeat: self.num("repeat", 1.0)?, window: self.num("window", 64)?, frequency: self.num("frequency", 0.0)?, presence: self.num("presence", 0.0)? } })
    }
}

fn model_dir(a: &Args) -> Result<PathBuf, String> {
    let (name, file) = match a.str("model").unwrap_or("nemochonk") {
        "nemochonk" => ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", ""),
        // the draft head lies in the same folder, so the first part of the model itself is named
        "qwen4" => ("Qwen4-35B-A3B-GGUF/UD-Q8_K_XL", "Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf"),
        "qwen4-4bit" => ("Qwen4-35B-A3B-GGUF/UD-Q4_K_XL", "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
        "qwen4-3bit" => ("Qwen4-35B-A3B-GGUF/UD-Q3_K_XL", "Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf"),
        "qwen4-unbound" => ("Qwen4-35B-A3B-Unbound-GGUF/Q4_K_M-Paired", "Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00001-of-00002.gguf"),
        "flash-next" => ("Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", "Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"),
        "muse" => ("Muse-Glimmer-1.5-30B-Unbound-GGUF", "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf"),
        "muse-int4" => ("Muse-Glimmer-1.5-30B-INT4", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"),
        "muse-3bit" => ("Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"),
        "deepseek" => ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"),
        m => return Ok(m.into()),
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let d = exe.ancestors().map(|d| d.join("models").join(name)).find(|d| d.is_dir()).ok_or_else(|| format!("no models/{name} folder found: use --model DIR"))?;
    Ok(if file.is_empty() { d } else { d.join(file) })
}

fn gpu_wanted(a: &Args) -> Result<Option<usize>, String> { a.str("gpu").map(|_| a.num("gpu", 0)).transpose() }

/// What the model's path says until its own tokenizer is read.
fn family_guess(a: &Args) -> tok::Family {
    let m = model_dir(a).map_or(String::new(), |m| m.to_string_lossy().to_lowercase());
    if m.contains("qwen") { tok::Family::Qwen } else if m.contains("muse") { tok::Family::Muse } else if m.contains("deepseek") { tok::Family::DeepSeek } else { tok::Family::Tekken }
}

/// The picture reader's file: models\NemoChonk-llama\mmproj-*.gguf, for Qwen4 and Muse mmproj-*.gguf beside the model or one folder up, or --eyes FILE.
fn eyes_file(a: &Args) -> Option<PathBuf> {
    match a.str("eyes") { Some("off") => return None, Some(f) => return Some(f.into()), None => {} }
    let model = model_dir(a).ok()?;
    let dir = if model.is_dir() { model } else { model.parent()?.to_path_buf() };
    let is = |n: &str| (n.starts_with("mmproj-") || n.ends_with("-mmproj.gguf")) && n.ends_with(".gguf");
    let find = |dir: PathBuf, kind: picture::Kind| std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| is(&n.to_string_lossy())) && gguf::Gguf::open(p).is_ok_and(|g| picture::Kind::of(&g) == Some(kind)));
    let up = dir.parent()?.to_path_buf();
    // a finetune without one: more training rarely touches the picture reader, so that of another model of its family will do
    let near = |kind: picture::Kind, wide: i64| gguf::draft_near(&dir, is, |g| picture::Kind::of(g) == Some(kind) && g.int("clip.vision.projection_dim").is_none_or(|n| n == wide));
    if family_guess(a) == tok::Family::DeepSeek { return find(dir, picture::Kind::Deep).or_else(|| find(up, picture::Kind::Deep)); }
    let next = dir.to_string_lossy().to_lowercase().contains("flash-next");
    if family_guess(a) == tok::Family::Qwen { return find(dir.clone(), picture::Kind::Qwen).or_else(|| find(up, picture::Kind::Qwen)).or_else(|| near(picture::Kind::Qwen, if next { flash::model::H } else { qwen4::model::H } as i64)); }
    if family_guess(a) == tok::Family::Muse { return find(dir.clone(), picture::Kind::Muse).or_else(|| find(up, picture::Kind::Muse)).or_else(|| near(picture::Kind::Muse, muse::model::H as i64)); }
    find(up.join("NemoChonk-llama"), picture::Kind::Nemo).or_else(|| near(picture::Kind::Nemo, nemochonk::model::H as i64)).or_else(|| find(dir, picture::Kind::Qwen)).or_else(|| find(up, picture::Kind::Qwen))
}

fn prefill_cost(a: &Args) -> Result<(f64, Option<f64>), String> {
    let positive = |name| {
        let v = a.num(name, 1.0f64)?;
        if v.is_finite() && v > 0.0 { Ok(v) } else { Err(format!("--{name} must be positive and finite")) }
    };
    let fixed = positive("prefill-cpu-cost")?;
    let per_1k = a.str("prefill-cpu-cost-1k").map(|_| positive("prefill-cpu-cost-1k")).transpose()?;
    Ok((fixed, per_1k))
}

#[test]
fn validate_prefill_cost() {
    let parse = |s: &str| prefill_cost(&Args::parse(s.split_whitespace().map(str::to_owned))?);
    assert_eq!(parse("").unwrap(), (1.0, None));
    assert_eq!(parse("--prefill-cpu-cost 64 --prefill-cpu-cost-1k 4").unwrap(), (64.0, Some(4.0)));
    for key in ["prefill-cpu-cost", "prefill-cpu-cost-1k"] {
        for v in ["0", "-1", "NaN", "inf", "bad"] { assert!(parse(&format!("--{key} {v}")).is_err()); }
    }
}

/// A test of `qwen4::engine`; with --model flash-next, the same with that model's sizes and kernels.
macro_rules! here { ($f:ident($($x:expr),*)) => { if NEXT_TESTS.load(std::sync::atomic::Ordering::Relaxed) { flash::engine::$f($($x),*) } else { qwen4::engine::$f($($x),*) } } }
static NEXT_TESTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
const DECENT: usize = 65536; // tokens of context
const LONGEST: usize = 1 << 20; // the longest any of the models was made for; each stops at its own limit
/// Bytes of RAM Pyroclast leaves alone: for Windows and the picture reader.
fn ram_left(a: &Args) -> usize { ((if eyes_file(a).is_some() { 1.9 } else { 1.0 }) * (1u64 << 30) as f64) as usize }

/// Whether a file with Qwen4's architecture is the wider Qwen3.8-Flash-Next.
fn is_next(g: &gguf::Gguf) -> bool { g.int("qwen4exp.embedding_length") == Some(flash::model::H as i64) }
/// Qwen4's n-gram table stays on the SSD if RAM cannot hold it beside the experts (--table ram|disk decides otherwise). Prompts are
/// read a little faster with the table in RAM. So it goes there, and experts live in VRAM alone, as long as that leaves a decent context.
/// `vram`: bytes the card has for Pyroclast.
fn table_on_disk(a: &Args, g: &gguf::Gguf, draft: bool, vram: usize) -> Result<Option<rows::Rows>, String> {
    let want = a.str("table").unwrap_or("auto");
    if !matches!(want, "auto" | "ram" | "disk") { return Err(format!("--table {want}: it is auto, ram or disk")); }
    let gib = (1u64 << 30) as f64;
    let next = is_next(g);
    let (table, one, experts, weights) = if next { flash::model::Model::sizes(g, draft)? } else { qwen4::model::Model::sizes(g, draft)? };
    let (besides, context_in) = if next { (flash::engine::besides as fn(usize, usize) -> usize, flash::engine::context_in as fn(usize, run::Kv) -> Result<usize, String>) } else { (qwen4::engine::besides as _, qwen4::engine::context_in as _) };
    let free = match a.str("ram") { Some(_) => Some((a.num("ram", 0.0)? * gib) as usize), None => win::free_ram().map(|n| n.saturating_sub(ram_left(a))) };
    let needs = table + experts + besides(a.num("chunk", 16384usize)?.clamp(256, 16384), a.num("checkpoints", 16)?);
    if want == "ram" || want == "auto" && free.is_none_or(|n| n >= needs) { return Ok(None); }
    // about what is left on the card for the context if the experts that RAM cannot hold live there: 2 GiB are buffers
    let left = vram.saturating_sub(weights + (2 << 30) + (needs - free.unwrap_or(needs).min(needs)).next_multiple_of(one));
    if want == "auto" && context_in(left, a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?)? >= DECENT.min(a.num("ctx", LONGEST)?) {
        eprintln!("  RAM is short: with --table disk the word table for the layers ({:.1} GiB) would stay on the SSD, for a longer context", table as f64 / gib);
        return Ok(None);
    }
    let r = if next { flash::model::Model::table(g)? } else { qwen4::model::Model::table(g)? };
    let told = format!("{:.0} thousand reads per second", r.speed / 1000.0);
    if want == "auto" && !r.fast() { eprintln!("  RAM is short, but the drive with the model is too slow to help ({told}): an SSD would"); return Ok(None); }
    eprintln!("  {}the word table for the layers ({:.1} GiB) stays on the drive: {told}", if want == "auto" { "RAM is short: " } else { "" }, table as f64 / gib);
    Ok(Some(r))
}

/// --ple: Qwen4's n-gram table from a file of its own, with its scale if it has one.
fn other_table(g: &mut gguf::Gguf, file: &str) -> Result<(), String> { g.adopt(std::path::Path::new(file), "per_layer_token_embd.weight", "per_layer_token_embd.scale") }

/// Says so if a draft model lies in another folder than the model's, `dir`.
fn borrowed(dir: &std::path::Path, file: Option<PathBuf>) -> Option<PathBuf> { if let Some(f) = file.as_ref().filter(|f| f.parent() != Some(dir)) { eprintln!("  this model came without a draft model: guessing ahead with {}", f.display()); } file }

/// Whether a model has a word table for the layers in a format that its kernels take. Only Qwen4 35B-A3B can use them all.
fn table_fits(g: &gguf::Gguf) -> bool {
    let qwen = matches!(g.meta.get("general.architecture"), Some(gguf::Value::Str(s)) if s == b"qwen4exp") && !is_next(g);
    g.tensor("per_layer_token_embd.weight").is_ok_and(|t| gguf::is_table(t.ty) || qwen && gguf::is_more_table(t.ty))
}

fn load(a: &Args) -> Result<(Box<dyn Engine>, tok::Tokenizer), String> {
    let t0 = Instant::now();
    cpu::choose(a.str("simd"))?;
    let (prefill_cpu_cost, prefill_cpu_cost_1k) = prefill_cost(a)?;
    // whoever sets the cost by hand means it relative to the estimate itself
    let cpu_pace = ["prefill-cpu-cost", "prefill-cpu-cost-1k"].iter().any(|k| a.str(k).is_some()).then_some((1.0, 1.0));
    let mut g = gguf::Gguf::open(&model_dir(a)?)?;
    let tk = tok::Tokenizer::load(&g)?;
    let env = std::env::var("PYROCLAST_EXPERT_PROFILE").ok();
    let calibration = a.str("expert-profile").or(env.as_deref()).map(PathBuf::from);
    if let Some(path) = &calibration {
        if tk.family != tok::Family::Tekken { return Err("--expert-profile requires NemoChonk".into()); }
        if nemochonk::engine::read_profile(path).is_none() {
            return Err(format!("invalid or unreadable NemoChonk profile {}", path.display()));
        }
        eprintln!("  expert profile {}", path.display());
    }
    let flash = a.str("dflash2");
    if flash.is_some() && (tk.family != tok::Family::Tekken || a.str("draft").is_some()) {
        return Err("--dflash2 DIR is for NemoChonk and cannot be combined with --draft".into());
    }
    let parallel = if a.pos.first().is_some_and(|s| s == "serve" || (s == "same" && a.str("parallel").is_some())) {
        let env = std::env::var("PYROCLAST_PARALLEL").ok();
        match a.str("parallel").or(env.as_deref()) {
            None | Some("1") => 1,
            Some(n) => {
                let n = n.parse::<usize>().ok().filter(|n| (1..=run::MAX_SLOTS).contains(n))
                    .ok_or_else(|| format!("--parallel expects 1 to {}", run::MAX_SLOTS))?;
                if n > 1 && !matches!(tk.family, tok::Family::Tekken | tok::Family::DeepSeek) {
                    return Err("--parallel > 1 requires NemoChonk or DeepSeek".into());
                }
                n
            }
        }
    } else { 1 };
    let slots = a.num("slots", 1usize)?.clamp(1, server::MOST_SLOTS);
    if slots > 1 && parallel > 1 {
        return Err("choose one scheduler: --slots or --parallel (including PYROCLAST_PARALLEL)".into());
    }
    if slots > 1 && flash.is_some() {
        return Err("use --parallel for multiple chats with --dflash2".into());
    }
    let kv = a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?;
    if parallel > 1 && tk.family == tok::Family::Tekken && kv != run::Kv::F16 {
        return Err("NemoChonk --parallel > 1 uses f16 KV pages. Choose --parallel 1 for compressed KV.".into());
    }
    let kv_spill_gib = a.num("kv-spill", 0.0f64)?;
    if !kv_spill_gib.is_finite() || kv_spill_gib < 0.0 { return Err("--kv-spill must be non-negative and finite".into()); }
    if kv_spill_gib > 0.0 && parallel > 1 {
        return Err("--kv-spill needs --parallel 1: the RAM window holds one context. Use --kv-budget to bound the shared GPU pages across slots.".into());
    }
    let ssd = match a.str("ssd").unwrap_or("auto") { "auto" => None, "on" => Some(true), "off" => Some(false), x => return Err(format!("--ssd {x}: it is auto, on or off")) };
    let tail_checkpoint = match a.str("tail-checkpoint") {
        None | Some("off") => false,
        Some("on") if matches!(tk.family, tok::Family::Tekken | tok::Family::Muse) => true,
        Some("on") => return Err("--tail-checkpoint on is for NemoChonk and Muse only".into()),
        _ => return Err("--tail-checkpoint expects on or off".into()),
    };
    let prefill_ahead = match a.str("prefill-ahead") {
        None | Some("off") => false,
        Some("on") if tk.family == tok::Family::Tekken => true,
        Some("on") => return Err("--prefill-ahead on is for NemoChonk only".into()),
        _ => return Err("--prefill-ahead expects on or off".into()),
    };
    let (qwen, deepseek) = (tk.family == tok::Family::Qwen, tk.family == tok::Family::DeepSeek);
    if let Some(file) = a.str("ple") {
        if !qwen && !deepseek { return Err("--ple is only for Qwen4 and DeepSeek models".into()); }
        other_table(&mut g, file)?;
    } else if (qwen || deepseek) && !table_fits(&g) {
        if let Some(p) = gguf::table_near(&g.dir) { eprintln!("  the word table for the layers comes from {}", p.display()); other_table(&mut g, &p.to_string_lossy())?; }
    }
    // Windows moves VRAM to system RAM when programs together ask for too much, and everything crawls from then on.
    // The driver takes another 1 GiB for itself (see --vram 1); 1 GiB more stays free.
    let before = win::vram_in_use();
    hip::init(gpu_wanted(a)?)?;
    let gpu = hip::gpu();
    let others = win::of_card(&before, gpu.luid, &gpu.pci).unwrap_or(2.0);
    let card = a.num("card", 1024.0f64)?.min(hip::mem_info().1 as f64 / (1u64 << 30) as f64);
    // (least reserve, what stays free besides the other programs' share): cards with little VRAM cannot spare as much
    // Muse takes all its VRAM at the start and fetches nothing later: the driver's share and a little are enough
    let (least, more) = if tk.family == tok::Family::Muse { (3.0, 1.25) } else if card > 19.0 { (4.0, 2.0) } else if card > 14.0 { (2.5, 2.0) } else { (1.5, 1.25) };
    let reserve = a.num("reserve", f64::max(least, ((others + more) * 4.0).ceil() / 4.0))?;
    eprintln!("Pyroclast {VERSION} on {} ({}, {}, {card:.0} GiB), processor with {} cores, {} | other programs hold {others:.1} GiB of VRAM, reserving {reserve:.2}", gpu.name, gpu.chip, gpu.family(), cpu::cores().len(), cpu::kind());
    let mut paced = "Ryzen 9 9950X3D"; // whose times the processor's are compared with
    enum Loaded { N(nemochonk::model::Model), Q(qwen4::model::Model), F(flash::model::Model), M(muse::model::Model, Option<muse::draft::Draft>), D(deepseek::model::Model) }

    let (m, vram, dg) = if tk.family == tok::Family::Muse {
        // the draft model lies next to the model: dflash-*.gguf or *-dflash.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => borrowed(&g.dir, gguf::draft_near(&g.dir, |n| n.starts_with("dflash-") || n.ends_with("-dflash.gguf"), muse::draft::Draft::fits)) };
        let m = muse::model::Model::load(&g, 16)?;
        let d = file.map(|f| muse::draft::Draft::load(&gguf::Gguf::open_draft(&f)?, 16)).transpose()?;
        let v = m.vram + d.as_ref().map_or(0, |d| d.vram);
        (Loaded::M(m, d), v, None)
    } else if deepseek {
        // the guesser lies next to the model: dspark-*.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => std::fs::read_dir(&g.dir).ok().and_then(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("dspark-") && n.ends_with(".gguf") }))) };
        let dg = file.map(|f| gguf::Gguf::open_draft(&f)).transpose()?;
        let m = deepseek::model::Model::load(&g, dg.as_ref(), 16)?;
        let v = m.vram;
        (Loaded::D(m), v, None)
    } else if qwen {
        // the draft head lies next to the model: mtp-*.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => {
            let (head, wide) = if is_next(&g) { (flash::model::BLOCKS, flash::model::H) } else { (qwen4::model::BLOCKS, qwen4::model::H) };
            let head = format!("blk.{head}.nextn.eh_proj.weight");
            let within = g.tensors.contains_key(&head); // then only a head that lies beside the model comes before the model's own
            borrowed(&g.dir, gguf::draft_near(&g.dir, |n| n.starts_with("mtp-"), |d| !within && d.tensors.get(&head).is_some_and(|t| t.dims == [2 * wide, wide])))
        } };
        let dg = file.map(|f| gguf::Gguf::open_draft(&f)).transpose()?;
        // or it is part of the file
        let own = dg.is_none() && a.str("draft") != Some("off") && g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", if is_next(&g) { flash::model::BLOCKS } else { qwen4::model::BLOCKS }));
        let rows = table_on_disk(a, &g, dg.is_some() || own, ((card - reserve).max(0.0) * (1u64 << 30) as f64) as usize)?;
        let (m, v) = if is_next(&g) { let m = flash::model::Model::load(&g, dg.as_ref().or(own.then_some(&g)), 16, rows)?; let v = m.vram; (Loaded::F(m), v) } else { let m = qwen4::model::Model::load(&g, dg.as_ref().or(own.then_some(&g)), 16, rows)?; let v = m.vram; (Loaded::Q(m), v) };
        let dg = if own { Some(gguf::Gguf::open(&model_dir(a)?)?) } else { dg }; (m, v, dg) } else {
        // the draft head lies next to the model: models\NemoChonk-MTP, or mtp-*.gguf in the model's own folder
        let dir = match a.str("draft") { _ if flash.is_some() => None, Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => g.dir.ancestors().skip(1).take(3).map(|p| p.join("NemoChonk-MTP")).find(|d| d.is_dir())
            .or_else(|| std::fs::read_dir(&g.dir).ok()?.flatten().map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("mtp-") && n.ends_with(".gguf") }))) };
        // or it is part of the file
        let own = flash.is_none() && dir.is_none() && a.str("draft") != Some("off") && g.tensors.contains_key(&format!("blk.{}.nextn.eh_proj.weight", nemochonk::model::BLOCKS));
        let dg = if own { Some(gguf::Gguf::open(&model_dir(a)?)?) } else { dir.map(|d| gguf::Gguf::open_draft(&d)).transpose()? };
        let mut m = nemochonk::model::Model::load(&g, dg.as_ref(), 16, card > 18.0)?;
        if let Some(dir) = flash {
            let f = nemochonk::engine::Flash::load(std::path::Path::new(dir), parallel)?;
            eprintln!("  DFlash2: linear BF16 proposals, 64 recent target positions");
            m.vram += f.bytes;
            m.flash = Some(f);
        }
        if m.iq { paced = "Ryzen 7 5800X3D"; }
        let v = m.vram;
        (Loaded::N(m), v, dg)
    };
    let show = |what: &str, ours: usize| if a.str("vram").is_some() { hip::bind_thread(); let g = (1u64 << 30) as f64; let now = win::of_card(&win::vram_in_use(), gpu.luid, &gpu.pci).unwrap_or(0.0); eprintln!("  VRAM {what}: OS counts {now:.2} GiB; others {others:.2} + ours {:.2}; unexplained {:.2}", ours as f64 / g, now - others - ours as f64 / g); };
    show("with the weights", vram);
    eprintln!("  weights loaded after {:.1} s ({:.2} GiB in VRAM)", t0.elapsed().as_secs_f32(), vram as f64 / (1u64 << 30) as f64);
    // Unless explicitly overridden, use the platform's hand_over markers.
    let prefill_flush_events = match a.str("prefill-flush-events") {
        None => 0,
        Some(_) => match a.num("prefill-flush-events", 0usize)? {
            n @ 1..=64 => n,
            _ => return Err("--prefill-flush-events must be from 1 to 64".into()),
        },
    };
    let prefill_stage_parts = a.num("prefill-stage-parts", 0usize)?;
    if prefill_stage_parts != 0 && !(2..=64).contains(&prefill_stage_parts) { return Err("--prefill-stage-parts must be 0 (model default) or from 2 to 64".into()); }
    // What the experts may take: without --ram all that is free now, less what Windows and the picture reader need.
    let host = match &m { Loaded::N(m) => m.host, Loaded::Q(m) => m.host, Loaded::F(m) => m.host, Loaded::M(m, d) => m.table_bytes + d.as_ref().map_or(0, |d| d.host), Loaded::D(m) => m.host };
    let gib = |x: f64| (x * (1u64 << 30) as f64) as usize;
    let ram = match a.str("ram") { Some(_) => Some(gib(a.num("ram", 0.0)?).saturating_sub(host)), None => win::free_ram().map(|n| n.saturating_sub(ram_left(a))) };
    // Swaps per batch. Where half of the experts are missing and cheap to fetch, more of them fill the card sooner: 8-bit Qwen4 passes are
    // 5% shorter in the first chats. Flash-Next, with a third missing, writes 5% faster. NemoChonk and 4-bit Qwen4 gained nothing from 32.
    let busy = match &m { Loaded::Q(m) if !m.four => 32, Loaded::F(_) => 32, _ => 16 };
    // Text that repeats is copied 7 tokens at a time; Muse has no experts to fetch, so 15 cost it hardly more: 543 instead of 306 tok/s.
    let opt = Options { ssd, dflash: flash.is_some(), verify_drafts: false, parallel, ram, cpu_pace, tail_checkpoint, prefill_ahead, prefill_cpu_cost, prefill_cpu_cost_1k, prefill_flush_events, prefill_stage_parts,
        chunk: a.num("chunk", 16384usize)?.clamp(256, 16384).next_multiple_of(128), reserve, card: (card * (1u64 << 30) as f64) as usize, threads: a.num("threads", if cpu::cores().is_empty() { 16 } else { cpu::cores().len() })?.clamp(1, 16), ctx: a.num("ctx", LONGEST)?, ctx_asked: a.str("ctx").is_some() || deepseek /* its context is small: a million tokens cost 0.5% of the places for experts */,
        slots,
        swaps: a.num("swaps", busy)?, belt: a.str("belt").map(|_| a.num("belt", 1)).transpose()?, guess: a.num("guess", if deepseek { deepseek::args::GT } else { 3 })?, copy: a.num("copy", if tk.family == tok::Family::Muse { 15 } else { 7 })?, bar: a.num("bar", if deepseek || matches!(m, Loaded::F(_)) { 0.45 } else { 0.35 })?, memory: a.num("memory", 160.0)?, checkpoints: a.num("checkpoints", 16)?, park: (a.num("park", 8.0f64)? * (1u64 << 30) as f64) as usize, kv, profile: Some(calibration.unwrap_or_else(|| g.dir.join(if qwen { "qwen4.eprof" } else if deepseek { "deepseek.eprof" } else { "nemochonk.eprof" }))),
        kv_spill: (kv_spill_gib * (1u64 << 30) as f64) as usize, kv_window: a.num("kv-window", 0usize)?,
        kv_budget: if a.pos.first().is_some_and(|s| s == "serve") {
            a.str("kv-budget").map(|_| a.num::<usize>("kv-budget", 0)).transpose()?
        } else { None },
    };
    let chunk = opt.chunk;
    let mut e: Box<dyn Engine> = match m { Loaded::N(m) => Box::new(nemochonk::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::Q(m) => Box::new(qwen4::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::F(m) => Box::new(flash::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, dg.as_ref(), 16, n, d, k))?), Loaded::M(m, d) => Box::new(muse::engine::Engine::new(m, d, opt)?), Loaded::D(m) => Box::new(deepseek::engine::Engine::new(m, opt, &|m, n, d, k| m.load_experts(&g, 16, n, d, k))?) };
    e.set_usual(tk.usual());
    show("with the engine", e.vram_bytes());
    // what became of the wishes
    if a.str("chunk").is_some() && e.opt().chunk < chunk { eprintln!("  --chunk {chunk}: {} is used, the most this model and the free graphics memory allow", e.opt().chunk); }
    let (wish, most) = (e.opt().ctx, e.max_ctx());
    if a.str("ctx").is_some() && e.all_experts() > 0 && most < wish { eprintln!("  --ctx {wish}: {most} is the longest chat possible here; a smaller --reserve leaves more room"); }
    if e.all_experts() == 0 { let chunk = e.opt().chunk; eprintln!("  ready after {:.1} s: context up to {}, prompts in chunks of {chunk}, {:.2} GiB of VRAM in all", t0.elapsed().as_secs_f32(), e.max_ctx(), e.vram_bytes() as f64 / (1u64 << 30) as f64); return Ok((e, tk)); }
    if e.opt().kv != run::Kv::F16 { eprintln!("  --kv {}: keys and values of the context in {} bits, which is not exact: answers can differ from those with f16", e.opt().kv.name(), e.opt().kv.bits()); }
    eprintln!("  ready after {:.1} s: {} of {} experts in VRAM, context up to {}, prompts in chunks of {}, {:.0} us per expert over PCIe", t0.elapsed().as_secs_f32(), e.vram_experts(), e.all_experts(), e.max_ctx(), e.opt().chunk.min(chunk), e.pcie());
    if let Some((read, count)) = e.opt().cpu_pace.filter(|&p| p != (1.0, 1.0)) { eprintln!("  reading prompts: this processor takes {read:.1} times as long as a {paced} to fetch an expert from RAM, {count:.1} times to calculate, and gets less to do"); }
    Ok((e, tk))
}

fn report(e: &dyn Engine, before: Stats, n: usize, secs: f64) -> String {
    let (s, per) = (e.stats(), e.lookups() as f64);
    let (l, c) = (s.lookups - before.lookups, s.cold - before.cold);
    let guesses = format!(", {:.2} tokens per pass ({} of {} guesses right)", n as f64 / (s.passes - before.passes).max(1) as f64, s.right - before.right, s.guesses - before.guesses);
    if e.all_experts() == 0 { return format!("{:.1} tok/s, {:.2} ms per pass{guesses}", n as f64 / secs, secs * 1000.0 / (s.passes - before.passes).max(1) as f64); }
    format!("{:.1} tok/s, {:.1}% of experts in VRAM, {:.1} cold per token, CPU {:.2} ms per token, {} swaps", n as f64 / secs, 100.0 * (1.0 - c as f64 / l.max(1) as f64),
        c as f64 / (l.max(1) as f64 / per), (s.cpu_us - before.cpu_us) as f64 / 1000.0 / (l.max(1) as f64 / per), s.swaps - before.swaps) + &if s.ssd > before.ssd { format!(", {:.2} from the SSD per token ({:.2} ms)", (s.ssd - before.ssd) as f64 / (l.max(1) as f64 / per), (s.ssd_us - before.ssd_us) as f64 / 1e3 / (l.max(1) as f64 / per)) } else { String::new() }
        + &guesses
}

/// One question to Muse, DeepSeek or Qwen3.8-Flash-Next.
fn ask(tk: &tok::Tokenizer, system: Option<&str>, effort: &str, text: &str, picture: Option<std::sync::Arc<picture::Picture>>) -> Result<prompt::Prompt, String> {
    let m = |r: &str, t: &str| format!("{{\"role\":\"{r}\",\"content\":{}}}", json::q(t));
    let user = if picture.is_some() { format!("{{\"role\":\"user\",\"content\":[{{\"type\":\"image\",\"image\":\"\"}},{}]}}", json::q(text)) } else { m("user", text) };
    let b = format!("{{\"reasoning_effort\":{},\"messages\":[{}{user}]}}", json::q(effort), system.map_or(String::new(), |s| m("system", s) + ","));
    prompt::build(&json::J::parse(&b)?, tk, &prompt::Memory::default(), Some(&|_: &str| picture.clone().ok_or("no picture".to_string())))
}

fn chat(a: &Args) -> Result<(), String> {
    let mut text = a.pos.get(1).ok_or("chat needs a text")?.clone();
    if let Some(f) = a.str("file") { text = format!("{}\n\n{text}", std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?); }
    let mut sp = a.sampling()?;
    let (mut e, tk) = load(a)?;
    let ids = if tk.family == tok::Family::Muse {
        if a.str("temp").is_none() { sp.temp = 1.0; }
        if a.str("min-p").is_none() { sp.min_p = 0.0; }
        if a.str("top-k").is_none() { sp.top_k = 64; }
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Muse, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("xhigh"), &text, pic)?;
        if !q.pictures.is_empty() { e.open_eyes(eyes_file(a).as_deref(), &q.pictures)?; e.set_pictures(q.pictures); }
        q.ids
    } else if tk.family == tok::Family::DeepSeek {
        if a.str("temp").is_none() { sp.temp = 1.0; }
        if a.str("min-p").is_none() { sp.min_p = 0.0; }
        if a.str("top-p").is_none() { sp.top_p = 1.0; }
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Deep, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("high"), &text, pic)?;
        if !q.pictures.is_empty() { e.open_eyes(eyes_file(a).as_deref(), &q.pictures)?; e.set_pictures(q.pictures); }
        q.ids
    } else if tk.family == tok::Family::Qwen {
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Qwen, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let (ids, at) = if tk.next { let q = ask(&tk, a.str("system"), a.str("effort").unwrap_or("xhigh"), &text, pic.clone())?; (q.ids, q.pictures.first().map_or(0, |p| p.0)) } else { prompt::qwen_chat(&tk, a.str("system"), a.str("effort").unwrap_or("high"), &text, pic.as_deref())? };
        if let Some(p) = pic {
            let all = vec![(at, p)];
            e.open_eyes(eyes_file(a).as_deref(), &all)?;
            e.set_pictures(all);
        }
        ids
    } else {
        let mut ids = vec![tok::BOS];
        if let Some(s) = a.str("system") { ids.push(tok::SYS); ids.extend(tk.encode(s)); ids.push(tok::SYS_END); }
        let eff = a.str("effort").unwrap_or("low");
        if eff != "none" { ids.push(tok::SETTINGS); ids.extend(tk.encode(&format!("{{\"reasoning_effort\": \"{eff}\"}}"))); ids.push(tok::SETTINGS_END); }
        ids.push(tok::INST);
        if let Some(f) = a.str("picture") {
            let p = std::sync::Arc::new(picture::Picture::new(picture::Kind::Nemo, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?);
            let all = vec![(ids.len(), p.clone())];
            e.open_eyes(eyes_file(a).as_deref(), &all)?;
            e.set_pictures(all);
            ids.extend(p.ids());
            ids.push(tok::IMG_END);
        }
        ids.extend(tk.encode(&text)); ids.push(tok::INST_END);
        if eff == "none" { ids.extend([tok::THINK, tok::THINK_END]); }
        ids
    };
    let t = Instant::now();
    e.prepare(&ids);
    let tp = t.elapsed().as_secs_f64();
    let before = e.stats();
    let (mut n, mut first) = (0usize, 0.0);
    let t = Instant::now();
    e.generate(*ids.last().unwrap(), a.num("n", 2048)?, &sp, None, &mut |id| {
        if n == 0 { first = t.elapsed().as_secs_f64(); }
        n += 1;
        if id == tk.c.eos { return false; }
        let mut o = std::io::stdout().lock();
        let _ = o.write_all(tk.bytes(id));
        let _ = o.flush();
        true
    });
    let dt = t.elapsed().as_secs_f64() - first;
    eprintln!("\n\nread {} tokens in {tp:.2} s | wrote {n}: {}", ids.len(), report(&*e, before, n.saturating_sub(1), dt));
    if a.str("verify").is_some() {
        let mut all = ids.clone();
        all.extend(e.tokens()[ids.len()..].iter().take(12));
        println!("\n\n{}", both_paths(&mut *e, &all, ids.len() - 1));
    }
    if let Some(f) = a.str("save-ids") {
        let all: Vec<String> = ids.iter().chain(&e.tokens()[ids.len().min(e.tokens().len())..]).map(|x| x.to_string()).collect();
        std::fs::write(f, all.join("\n")).map_err(|e| format!("{f}: {e}"))?;
        eprintln!("{} prompt tokens + {} answer tokens saved to {f}", ids.len(), all.len() - ids.len());
    }
    Ok(())
}

/// Real text for tests: this program's own source code.
const SAMPLE: [&str; 5] = [include_str!("engine.rs"), include_str!("nemochonk/graph.rs"), include_str!("nemochonk/model.rs"), include_str!("server.rs"), include_str!("grammar.rs")];

fn bench(a: &Args) -> Result<(), String> {
    let (pp, tg, rounds) = (a.num("pp", 4096usize)?, a.num("tg", 256usize)?, a.num("rounds", 3usize)?);
    let mut sp = a.sampling()?;
    sp.temp = a.num("temp", 0.0)?;
    sp.seed = a.num("seed", 1)?;
    let (mut e, tk) = load(a)?;
    // Real text, so that expert choice is realistic: a file, or this program's own source code.
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let mut ids = tk.encode(&text);
    while ids.len() < pp * rounds { ids.extend_from_within(..); }
    for r in 0..rounds {
        let mut p = vec![tk.first()];
        p.extend(&ids[r * pp..(r + 1) * pp]);
        e.reset();
        *e.times() = [0.0; 6];
        let t = Instant::now();
        e.prepare(&p);
        let s = t.elapsed().as_secs_f64();
        let x = *e.times();
        println!("round {}: read {pp} tokens in {s:.3} s = {:.0} tok/s  (waiting {:.2}, planning {:.2}, CPU {:.2}, end {:.2} s)", r + 1, pp as f64 / s, x[0], x[1], x[2], x[4]);
        if tg == 0 { continue; }
        let before = e.stats();
        let (mut n, mut first) = (0, 0.0);
        let t = Instant::now();
        let mut out = vec![];
        e.generate(p[pp], tg, &sp, None, &mut |x| { n += 1; out.push(x); if n == 1 { first = t.elapsed().as_secs_f64(); } true });
        println!("         wrote {n} tokens: {}", report(&*e, before, n - 1, t.elapsed().as_secs_f64() - first));
        if let Some(f) = a.str("save") { std::fs::write(format!("{f}.{r}"), out.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("\n")).map_err(|e| e.to_string())?; }
    }
    if a.str("timeline").is_some() { e.timeline(); }
    experts_whole(&mut *e)
}
/// With PYROCLAST_SUMS set: whether all experts still have the bytes of the file.
fn experts_whole(e: &mut dyn run::Engine) -> Result<(), String> {
    if std::env::var_os("PYROCLAST_SUMS").is_some() { println!("{}", e.verify_experts()?); }
    Ok(())
}

/// For checks: --picture FILE stands where `ids` have stand-ins for it already, or else after the 30th token.
fn with_picture(a: &Args, e: &mut dyn run::Engine, tk: &tok::Tokenizer, ids: &mut Vec<u32>) -> Result<(), String> {
    let Some(f) = a.str("picture") else { return Ok(()) };
    let kind = picture::Kind::for_model(tk.family);
    let p = std::sync::Arc::new(picture::Picture::new(kind, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?);
    let at = ids.iter().position(|i| i >> 31 == 1).unwrap_or_else(|| { let at = ids.len().min(30); ids.splice(at..at, p.ids()); at });
    let all = vec![(at, p.clone())];
    e.open_eyes(eyes_file(a).as_deref(), &all)?;
    e.set_pictures(all);
    e.prepare(&ids[..(at + p.tokens() + 1).min(ids.len())]); // reads the picture
    e.reset();
    eprintln!("picture: tokens {at} to {}", at + p.tokens() - 1);
    Ok(())
}

/// The logits of DeepSeek's plain f64 calculation, in the same form as `logits`.
fn plain(a: &Args) -> Result<(), String> {
    let f = a.str("ids").ok_or("--ids FILE is needed")?;
    let ids: Vec<u32> = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.split([',', '\n', '\r', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().map_err(|_| format!("bad id {x}"))).collect::<Result<_, _>>()?;
    let out = a.str("out").ok_or("--out FILE is needed")?;
    let mut g = gguf::Gguf::open(&model_dir(a)?)?;
    if let Some(p) = gguf::table_near(&g.dir) { other_table(&mut g, &p.to_string_lossy())?; }
    let rows = deepseek::whole::run(&g, &ids, a.num("layers", 40)?)?;
    std::fs::write(out, rows.concat().iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{out}: {e}"))
}

fn logits(a: &Args) -> Result<(), String> {
    let f = a.str("ids").ok_or("--ids FILE is needed")?;
    let mut ids: Vec<u32> = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?.split([',', '\n', '\r', ' ']).filter(|x| !x.is_empty()).map(|x| x.parse().map_err(|_| format!("bad id {x}"))).collect::<Result<_, _>>()?;
    let from: usize = a.num("from", 0)?;
    let out = a.str("out").ok_or("--out FILE is needed")?;
    let (mut e, tk) = load(a)?;
    with_picture(a, &mut *e, &tk, &mut ids)?;
    for mode in ["decode", "prefill"] {
        if a.str("mode").is_some_and(|m| m != mode) { continue; }
        let f = format!("{out}.{mode}");
        let mut w = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&f).map_err(|e| format!("{f}: {e}"))?);
        let mut n = 0usize;
        let mut sink = |l: &[f32]| { let b = unsafe { std::slice::from_raw_parts(l.as_ptr() as *const u8, l.len() * 4) }; w.write_all(b).expect("writing logits"); n += 1; };
        e.reset();
        if mode == "prefill" { e.prefill_logits(&ids, from, &mut sink); }
        else { if from > 0 { e.prefill(&ids[..from]); } e.feed(&ids[from..], 1, Some(&mut sink)); }
        eprintln!("{n} rows of {} logits in {f}", tk.len());
    }
    Ok(())
}

/// KL divergence of two rows of logits, and whether both prefer the same token.
fn kl(a: &[f32], b: &[f32]) -> (f64, bool) {
    let soft = |x: &[f32]| {
        let m = x.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln();
        x.iter().map(|&v| v as f64 - m - z).collect::<Vec<f64>>()
    };
    let best = |x: &[f32]| (0..x.len()).max_by(|&i, &j| x[i].total_cmp(&x[j]));
    let (p, q) = (soft(a), soft(b));
    (p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum(), best(a) == best(b))
}

/// Runs ids[from..] through both paths from the same checkpoint: decode (one by one) and prefill (as a block).
fn both_paths(e: &mut dyn Engine, ids: &[u32], from: usize) -> String {
    let (mut x, mut y) = (vec![], vec![]);
    let n = ids.len() - from;
    e.prepare(&ids[..from + 1]);
    e.feed(&ids[from..], 1, Some(&mut |l| y.push(l.to_vec())));
    let mut sizes = vec![];
    for t in 2..=e.widest() {
        let mut z = vec![];
        e.prepare(&ids[..from + 1]);
        e.feed(&ids[from..], t, Some(&mut |l| z.push(l.to_vec())));
        let same = y.iter().zip(&z).filter(|(a, b)| a == b).count();
        sizes.push(if same == n { format!("{t}: yes") } else { format!("{t}: NO, {same}/{n}, worst KL {:.1e}", y.iter().zip(&z).map(|(a, b)| kl(a, b).0).fold(0.0, f64::max)) });
    }
    let ix = e.verify_indexer().unwrap_or_else(|x| format!("WRONG: {x}"));
    e.prepare(&ids[..from + 1]);
    e.prefill_logits(&ids[from..], 0, &mut |l| x.push(l.to_vec()));
    let r: Vec<(f64, bool)> = x.iter().zip(&y).map(|(a, b)| kl(a, b)).collect();
    format!("position {from:6}: mean KL {:.6}, worst {:.6}, same best token {}/{n}\n  identical to the last bit, by tokens per pass: {}\n  indexer: {ix}", r.iter().map(|x| x.0).sum::<f64>() / n as f64, r.iter().map(|x| x.0).fold(0.0, f64::max), r.iter().filter(|x| x.1).count(), sizes.join(", "))
}
/// Build an optional cold-start routing profile without storing prompts or model responses.
fn expert_profile(a: &Args) -> Result<(), String> {
    use std::io::Write;
    let (input, n) = match (a.str("text"), a.str("prompts")) {
        (Some(t), None) => (t, 0),
        (None, Some(p)) => (p, a.num("n", 160usize)?.max(1)),
        _ => return Err("expert-profile needs either --text FILE or --prompts FILE".into()),
    };
    let out = a.str("out").ok_or("expert-profile needs --out NEW_FILE")?;
    if std::path::Path::new(out).exists() { return Err(format!("{out} already exists")); }
    let text = std::fs::read_to_string(input).map_err(|e| format!("{input}: {e}"))?;
    if text.trim().is_empty() { return Err("empty calibration file".into()); }
    if family_guess(a) != tok::Family::Tekken { return Err("expert-profile requires NemoChonk".into()); }
    let (mut e, tk) = load(a)?;
    let mut samples = vec![];
    if n == 0 {
        let mut ids = vec![tk.first()];
        ids.extend(tk.encode(&text));
        samples.push(ids);
    } else {
        for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
            let effort = a.str("effort").unwrap_or("none");
            let body = format!(r#"{{"reasoning_effort":{},"messages":[{{"role":"user","content":{}}}]}}"#, json::q(effort), json::q(line));
            samples.push(prompt::build(&json::J::parse(&body)?, &tk, &prompt::Memory::default(), None)?.ids);
        }
    }
    let bytes = e.expert_profile(&samples, n, tk.c.eos)?;
    let rows = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    std::fs::File::create_new(out).and_then(|mut f| f.write_all(&bytes)).map_err(|e| format!("{out}: {e}"))?;
    println!("Expert counts for {rows} target rows written to {out}");
    Ok(())
}

fn check(a: &Args) -> Result<(), String> {
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let at = a.str("at").unwrap_or("1,60,1500,2040,2200,3000,5000");
    let n: usize = a.num("n", 12)?;
    let (mut e, tk) = load(a)?;
    let mut ids = vec![tk.first()];
    ids.extend(tk.encode(&text));
    with_picture(a, &mut *e, &tk, &mut ids)?;
    for f in at.split(',') {
        let from: usize = f.trim().parse().map_err(|_| format!("--at: '{f}' is not a position"))?;
        while ids.len() < from + n { ids.extend_from_within(1..); }
        e.reset();
        println!("{}", both_paths(&mut *e, &ids[..from + n], from));
    }
    e.reset();
    println!("drawing: {}", e.verify_sampler().unwrap_or_else(|x| format!("WRONG: {x}")));
    Ok(())
}

/// Compare the same per-lane checkpoints under solo and packed scheduling.
/// Keep expert placement fixed. Unrelated requests can otherwise move an
/// expert between CPU and GPU and change floating point reductions.
fn same_slots(e: &mut dyn Engine, a: &Args, words: Option<&std::sync::Arc<grammar::Words>>,
              ids: &[u32], start: u32, at: usize, n: usize) -> Result<(), String> {
    let width = e.opt().parallel;
    let (pages, size) = e.parallel_slots().unwrap().capacity();
    let required = at.saturating_add(n).saturating_add(e.widest());
    if n < 2 || at < width || at > ids.len()/2 || required > e.max_ctx() || required.div_ceil(size) > pages / width {
        return Err("same --parallel requires at least two output tokens and enough input and context for every slot".into());
    }
    let guessing = e.opt().guess;
    // Include a slot that continues through several passes, and both
    // exact and partial groups of rows. The last token starts generation.
    let tails = match a.str("tails") {
        None | Some("off") => [0; run::MAX_SLOTS],
        Some("on") if (32..=65536).contains(&at) => [3, 14, 2, 5, 6, 1, 8, 4],
        Some("on") => return Err("same --tails on needs --at between 32 and 65536".into()),
        _ => return Err("--tails expects on or off".into()),
    };
    e.opt().verify_drafts = true;
    e.opt().swaps = 0;
    let mut inputs = vec![];
    let mut params = vec![];
    for slot in 0..width {
        let mut p = vec![start];
        p.extend_from_slice(&ids[at - slot..2*at - slot]);
        e.parallel_slots().unwrap().select(slot);
        e.reset();
        e.prepare(&p[..=at-tails[slot]]);
        inputs.push(p);
        params.push(Sampling {
            temp: [0.0, 0.7, 1.0][slot%3], top_p: if slot%3 == 2 { 1.0 } else { 0.95 },
            seed: if slot == 1 { 72 } else { 7+slot as u64 }, ..a.sampling()?
        });
    }
    e.parallel_slots().unwrap().settle();
    let rules = || words.map(|w| grammar::Rules::new(None, w.clone(), false, false)).transpose();
    let mut control = Vec::with_capacity(width);
    let mut packed = Vec::with_capacity(width);
    for (slot, (p, sp)) in inputs.iter().zip(&params).enumerate() {
        e.parallel_slots().unwrap().select(slot);
        let mut single = vec![];
        let limit = n - slot*(n/2)/width;
        e.opt().guess = 0;
        let pos = at - tails[slot];
        if pos < at { e.feed(&p[pos..at], 1, None); }
        e.generate(p[at], limit, sp, rules()?.as_mut(), &mut |t| { single.push(t); true });
        if single.len() != limit || e.prepare(&p[..=pos]).0 != pos {
            return Err(format!("slot {slot}: missing prompt checkpoint or truncated solo run"));
        }
        control.push(single);
        packed.push((rules()?, vec![], limit));
    }
    e.opt().guess = guessing;
    let pause = e.opt().park > 0;
    let mut round = 0;
    let mut suspended = false;
    let mut resumed = false;
    let mut passes = 0;
    let mut right = 0;
    let slots = e.parallel_slots().unwrap();
    if tails[0] != 0 {
        let mut plans: Vec<_> = inputs.iter().enumerate().map(|(slot, ids)| {
            slots.select(slot);
            slots.begin(ids)
        }).collect();
        let mut prompts: Vec<_> = inputs.iter().zip(&mut plans).enumerate()
            .map(|(slot, (ids, plan))| run::Prefill { slot, ids, plan }).collect();
        let mut turns = run::Turns {
            lanes: vec![], stats: [Stats::default(); run::MAX_SLOTS], arrivals: None, interrupted: false,
            batches: 0, passes: 0, priority: 0,
        };
        slots.read(&mut prompts, &mut turns);
        for r in &prompts {
            if r.plan.pos != at || r.plan.cached != at - tails[r.slot] {
                return Err(format!("slot {}: wrong prompt suffix", r.slot));
            }
        }
        println!("prompt suffixes: {:?} rows", &tails[..width]);
    }
    loop {
        if pause && round == 2 && packed[1].1.len() < packed[1].2 {
            suspended = slots.suspend(1);
            if !suspended { return Err("same --parallel needs enough --park for one interruption, or --park 0".into()); }
        } else if suspended {
            slots.resume(1);
            suspended = false;
            resumed = true;
        }
        let mut lanes = vec![];
        for (slot, (rule, out, limit)) in packed.iter_mut().enumerate() {
            if (suspended && slot == 1) || out.len() == *limit { continue; }
            lanes.push(run::Lane {
                slot, input: out.last().copied().unwrap_or(inputs[slot][at]),
                remaining: *limit - out.len(), priority: slot as i32, sp: &params[slot], rules: rule.as_mut(),
                emit: Box::new(move |t| { out.push(t); true }),
            });
        }
        if lanes.is_empty() {
            if !suspended { break; }
        } else {
            if round == 0 || (lanes.len() == 1 && !suspended) {
                // Exercise the HTTP scheduler's solo -> batch -> solo
                // transitions at a verified pass boundary.
                let lane = lanes.remove(0);
                slots.end_batch();
                slots.select(lane.slot);
                let active = std::sync::atomic::AtomicUsize::new(if round == 0 { 2 } else { 1 });
                slots.stream(lane, &active);
            } else {
                for s in slots.decode(&mut lanes) { passes += s.passes; right += s.right; }
            }
        }
        round += 1;
    }
    slots.end_batch();
    let mut equal = true;
    for (slot, ((_, out, limit), want)) in packed.iter().zip(control).enumerate() {
        let same = out.iter().zip(&want).take_while(|(a,b)| a == b).count();
        println!("prompt {at}, slot {slot}, temperature {}: {same}/{limit} identical", params[slot].temp);
        equal &= *out == want;
    }
    println!("packed scheduling: {round} rounds, {passes} packed lane passes, {right} packed guesses accepted, resumed {resumed}");
    if !equal { return Err("packed output differs from solo generation".into()); }
    experts_whole(e)
}

/// Does guessing change the text? Writes the same continuation again and again from one saved state: without guesses, without
/// guesses once more (the control), and with guesses.
/// With --slots: as many chats as there are slots, of different lengths and with different ways to draw, each alone (twice) and then all at
/// once. The experts stay where they are, because the card and the processor round differently.
fn same_chats(e: &mut dyn run::Engine, ids: &[u32], start: u32, n: usize) -> Result<(), String> {
    let k = e.slots();
    e.opt().swaps = 0;
    // different beginnings; the longest are past the point from which attention chooses what it looks at
    let prompts: Vec<Vec<u32>> = (0..k).map(|i| { let len = [1000, 2600, 1023, 4100, 1700, 3000, 1300, 2047][i % 8].min(ids.len() / 2); let from = i * 311 % (ids.len() - len); std::iter::once(start).chain(ids[from..from + len].iter().copied()).collect() }).collect();
    let draws: Vec<Sampling> = (0..k).map(|i| { let (temp, top_p, top_k, repeat) = [(0.0, 1.0, 0, 1.0), (0.7, 0.95, 0, 1.0), (1.0, 1.0, 0, 1.0), (0.8, 0.9, 40, 1.1)][i % 4]; Sampling { temp, top_p, min_p: 0.0, top_k, seed: 7 + i as u64, penalty: run::Penalty { repeat, ..Default::default() } } }).collect();
    let read = |e: &mut dyn run::Engine, i: usize, busy: &[usize]| -> Result<usize, String> {
        let (slot, _) = e.seat(&prompts[i], &[], busy).ok_or("no room for all these chats at once")?;
        while !e.read(&prompts[i], 2048).2 { if !e.settle(&[busy, &[slot]].concat()).contains(&slot) { return Err("no room for all these chats at once".into()); } e.select(slot); }
        Ok(slot)
    };
    // the first time only fills the slots, so that every later run begins in the same way
    let mut slots = vec![];
    for i in 0..k { let s = read(e, i, &slots)?; slots.push(s); }
    let write = |e: &mut dyn run::Engine, who: &[usize]| -> Result<(Vec<Vec<u32>>, f64), String> {
        for &i in who { let others: Vec<usize> = who.iter().map(|&j| slots[j]).filter(|&s| s != slots[i]).collect(); if read(e, i, &others)? != slots[i] { return Err(format!("chat {i} went to another slot")); } }
        let mut out = vec![vec![]; k];
        let mut left = who.to_vec();
        for &i in who { e.select(slots[i]); e.begin(*prompts[i].last().unwrap(), n, &draws[i]); }
        let t = Instant::now();
        while !left.is_empty() {
            let mut takers: Vec<_> = out.iter_mut().enumerate().filter(|(i, _)| left.contains(i)).map(|(i, o)| (i, move |x: u32| { o.push(x); true })).collect();
            let mut pens: Vec<run::Pen> = takers.iter_mut().map(|(i, f)| run::Pen { slot: slots[*i], rules: None, f, over: false }).collect();
            e.write(&mut pens);
            let over: Vec<usize> = pens.iter().filter(|p| p.over).map(|p| p.slot).collect();
            for &s in &over { e.finish(s); }
            left.retain(|&i| !over.contains(&slots[i]));
        }
        Ok((out, t.elapsed().as_secs_f64()))
    };
    let one = |e: &mut dyn run::Engine| -> Result<(Vec<Vec<u32>>, f64), String> { let (mut all, mut t) = (vec![], 0.0); for i in 0..k { let (mut o, s) = write(e, &[i])?; all.push(std::mem::take(&mut o[i])); t += s; } Ok((all, t)) };
    let (alone, t1) = one(e)?;
    let (again, _) = one(e)?;
    let (all, t2) = write(e, &(0..k).collect::<Vec<_>>())?;
    let eq = |x: &[u32], y: &[u32]| x.iter().zip(y).take_while(|(a, b)| a == b).count();
    let mut bad = 0;
    for i in 0..k {
        let (c, g) = (eq(&alone[i], &again[i]), eq(&alone[i], &all[i]));
        bad += (g < n) as usize;
        println!("chat {i}, {} tokens, temperature {}: control {c}/{n} identical, beside {} others {g}/{n} identical", prompts[i].len(), draws[i].temp, k - 1);
    }
    println!("{k} chats one after another {:.0} tok/s, at once {:.0} tok/s", (n * k) as f64 / t1, (n * k) as f64 / t2);
    if bad > 0 { Err(format!("{bad} of {k} chats got another text")) } else { Ok(()) }
}
fn same(a: &Args) -> Result<(), String> {
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let (at, n, swaps): (String, usize, usize) = (a.str("at").unwrap_or("900,5000").into(), a.num("n", 200)?, a.num("swaps", 0)?);
    let (mut e, tk) = load(a)?;
    let (ids, start) = (tk.encode(&text), tk.first());
    // --json any: the text must be a JSON object, which the model has no mind to write here, so the rules get much to do
    if e.slots() > 1 { return same_chats(&mut *e, &ids, start, n); }
    let words = a.str("json").map(|_| std::sync::Arc::new(grammar::Words::new(std::sync::Arc::new(tk))));
    for f in at.split(',') {
        let from: usize = f.trim().parse().map_err(|_| format!("--at: '{f}' is not a position"))?;
        if e.opt().parallel > 1 {
            same_slots(&mut *e, a, words.as_ref(), &ids, start, from, n)?;
            continue;
        }
        let mut p = vec![start];
        p.extend(&ids[from..2 * from]);
        e.reset();
        e.prepare(&p);
        for temp in [0.0, 0.7, 1.0] {
            let sp = Sampling { temp, top_p: if temp == 1.0 { 1.0 } else { 0.95 }, min_p: 0.005, top_k: 0, seed: 7, penalty: a.sampling()?.penalty };
            let mut runs: Vec<(Vec<u32>, f64, Stats)> = vec![];
            for guess in [0, 0, 3] {
                e.opt().guess = guess;
                e.opt().swaps = swaps;
                e.prepare(&p);
                let mut rules = words.as_ref().map(|w| grammar::Rules::new(None, w.clone(), false, false)).transpose()?;
                let before = e.stats();
                let mut out = vec![];
                let t = Instant::now();
                e.generate(p[from], n, &sp, rules.as_mut(), &mut |x| { out.push(x); true });
                let mut s = e.stats();
                s.passes -= before.passes;
                s.right -= before.right;
                runs.push((out, t.elapsed().as_secs_f64(), s));
            }
            let eq = |x: &[u32], y: &[u32]| x.iter().zip(y).take_while(|(a, b)| a == b).count();
            let mark = runs[0].0.iter().fold(0xCBF2_9CE4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01B3)); // to compare two builds
            println!("prompt {from}, temperature {temp}, text {:08x}: control {}/{n} identical, guessed {}/{n} identical ({} passes, {} guesses right, {:.0} against {:.0} tok/s)",
                mark as u32, eq(&runs[0].0, &runs[1].0), eq(&runs[0].0, &runs[2].0), runs[2].2.passes, runs[2].2.right, n as f64 / runs[2].1, n as f64 / runs[1].1);
        }
        experts_whole(&mut *e)?;
    }
    Ok(())
}

/// Writing speed in ordinary chats for several values of one setting: --set bar|memory|swaps|guess --to 0.2,0.3
fn tune(a: &Args) -> Result<(), String> {
    const CHATS: [&str; 4] = ["Explain to a curious teenager why the sky is blue and sunsets are red, then write a short story about a lighthouse keeper.",
        "Write a complete, well commented Python module with an LRU cache class, a TTL cache class, and unit tests for both.",
        "What are the trade-offs between PostgreSQL and SQLite for a small web shop? Give a recommendation and a migration plan.",
        "Schreibe eine ausfuehrliche Anleitung, wie man einen Gemuesegarten im ersten Jahr anlegt."];
    let (what, to) = (a.str("set").unwrap_or("bar").to_string(), a.str("to").unwrap_or("0.25").to_string());
    let n: usize = a.num("n", 350)?;
    let (mut e, tk) = load(a)?;
    for v in to.split(',') {
        let (what, v) = v.split_once('=').unwrap_or((&what, v)); // "--to memory=80,swaps=8" mixes settings
        let x: f32 = v.parse().map_err(|_| format!("--to: '{v}' is not a number"))?;
        match what { "bar" => e.opt().bar = x, "memory" => e.set_memory(x), "swaps" => e.opt().swaps = x as usize, "guess" => e.opt().guess = x as usize, "copy" => e.opt().copy = x as usize, _ => return Err(format!("--set {what}: unknown setting")) }
        let (mut line, mut all, mut spent, start) = (String::new(), 0.0, 0.0, e.stats());
        for (i, c) in CHATS.iter().enumerate() {
            let ids = if tk.next || matches!(tk.family, tok::Family::Muse | tok::Family::DeepSeek) { ask(&tk, None, "low", c, None)?.ids } else if tk.family == tok::Family::Qwen { prompt::qwen_chat(&tk, None, "low", c, None)?.0 } else {
                let mut ids = vec![tok::BOS, tok::SETTINGS];
                ids.extend(tk.encode("{\"reasoning_effort\": \"low\"}"));
                ids.extend([tok::SETTINGS_END, tok::INST]);
                ids.extend(tk.encode(c));
                ids.push(tok::INST_END);
                ids
            };
            e.reset();
            e.prepare(&ids);
            let (t, mut k) = (Instant::now(), 0);
            e.generate(*ids.last().unwrap(), n, &Sampling { temp: 0.7, top_p: 0.95, min_p: 0.005, top_k: 0, seed: 11 + i as u64, penalty: Penalty::default() }, None, &mut |t| { k += 1; t != tk.c.eos });
            let s = t.elapsed().as_secs_f64();
            all += s / k as f64; spent += s;
            line += &format!(" {:6.1}", k as f64 / s);
        }
        let s = e.stats();
        println!("{what} {v:>5}:{line}  | mean {:.1} tok/s | {:.2} tokens per pass, {:.0}% right, {:.1}% of experts in VRAM, per pass {:.1} swaps, {:.1} cold, {:.1} read from RAM, {:.1} from the SSD, a pass takes {:.1} ms: CPU {:.2}, of that waiting for the SSD {:.2}", CHATS.len() as f64 / all, 1.0 + (s.right - start.right) as f64 / (s.passes - start.passes) as f64,
            100.0 * (s.right - start.right) as f64 / (s.guesses - start.guesses).max(1) as f64, 100.0 * (1.0 - (s.cold - start.cold) as f64 / (s.lookups - start.lookups) as f64),
            (s.swaps - start.swaps) as f64 / (s.passes - start.passes) as f64, (s.cold - start.cold) as f64 / (s.passes - start.passes) as f64, (s.reads - start.reads) as f64 / (s.passes - start.passes) as f64, (s.ssd - start.ssd) as f64 / (s.passes - start.passes) as f64, spent * 1e3 / (s.passes - start.passes) as f64, (s.cpu_us - start.cpu_us) as f64 / 1e3 / (s.passes - start.passes) as f64, (s.ssd_us - start.ssd_us) as f64 / 1e3 / (s.passes - start.passes) as f64);
    }
    println!("trust by position and confidence: {}", e.trust());
    experts_whole(&mut *e)
}

/// What the server calls the model: its file's name without the part number.
fn served_name(a: &Args) -> Result<String, String> {
    let m = model_dir(a)?;
    let file = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut names: Vec<String> = if m.is_dir() { std::fs::read_dir(&m).map_err(|e| format!("{}: {e}", m.display()))?.filter_map(|e| e.ok()).map(|e| file(&e.path())).filter(|n| n.ends_with(".gguf") && !gguf::is_companion(n)).collect() } else { vec![file(&m)] };
    names.sort();
    // the first part of a model comes before anything that lies beside it, such as its word table
    let n = names.iter().find(|n| n.contains("-00001-of-")).or(names.first()).map_or("model", |n| n.trim_end_matches(".gguf"));
    Ok(n.split_once("-00001-of-").map_or(n, |x| x.0).to_string())
}

fn tailscale_name(status: &str) -> Result<String, String> {
    let status = json::J::parse(status)?;
    if status.get("BackendState").and_then(json::J::str) != Some("Running") {
        return Err("Tailscale is not connected".into());
    }
    let name = status.get("Self").and_then(|n| n.get("DNSName")).and_then(json::J::str)
        .unwrap_or("").trim_end_matches('.');
    if name.is_empty() || name.split('.').any(|label| label.is_empty() || !label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')) {
        return Err("Tailscale has no valid MagicDNS name".into());
    }
    Ok(name.to_ascii_lowercase())
}

fn tailscale_host(mode: Option<&str>) -> Result<Option<String>, String> {
    match mode {
        None | Some("off") => return Ok(None),
        Some("on") => {}
        _ => return Err("--tailscale expects on or off".into()),
    }
    let output = std::process::Command::new("tailscale").args(["status", "--json"]).output()
        .map_err(|e| format!("cannot run tailscale status: {e}"))?;
    if !output.status.success() { return Err("tailscale status failed".into()); }
    tailscale_name(&String::from_utf8_lossy(&output.stdout)).map(Some)
}

#[test]
fn tailscale_discovery() {
    assert_eq!(tailscale_host(None).unwrap(), None);
    assert_eq!(tailscale_host(Some("off")).unwrap(), None);
    assert!(tailscale_host(Some("yes")).is_err());
    let ok = r#"{"BackendState":"Running","Self":{"DNSName":"Node.Example."}}"#;
    assert_eq!(tailscale_name(ok).unwrap(), "node.example");
    for bad in ["", ".", "https://node.example", "a,b", "node:443"] {
        assert!(tailscale_name(&ok.replace("Node.Example.", bad)).is_err());
    }
    assert!(tailscale_name(&ok.replace("Running", "Stopped")).is_err());
    assert!(tailscale_name(r#"{"BackendState":"Running"}"#).is_err());
}

fn serve(a: &Args) -> Result<(), String> {
    let ports: Vec<u16> = a.str("port").unwrap_or("8083,8082").split(',').map(|p| p.trim().parse().map_err(|_| format!("--port: '{p}' is not a port"))).collect::<Result<_, _>>()?;
    let hosts = a.str("hosts").unwrap_or("").split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
    let discovered = tailscale_host(a.str("tailscale"))?;
    let https_host = a.str("allow-host").or(discovered.as_deref());
    let bind = a.str("bind").unwrap_or("127.0.0.1");
    let s = server::Server::open(&ports, { model_dir(a)?; family_guess(a) }, served_name(a)?, hosts, https_host.map(str::to_owned), bind)?;
    if a.str("allow-host").is_none() {
        if let Some(host) = discovered { println!("Tailscale HTTPS: https://{host}/v1 (via Tailscale Serve)"); }
    }
    // Without the engine nothing can be answered: if one of its threads fails, the whole program ends and says why.
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| { old(i); if !std::thread::current().name().is_some_and(|n| n.starts_with("http")) { std::process::exit(3); } }));
    let (mut e, tk) = load(a)?;
    let address = std::net::SocketAddr::new(bind.parse().unwrap(), ports[0]);
    println!("listening on http://{address}/v1");
    let eyes = eyes_file(a).filter(|f| match picture::usable(f, picture::Kind::for_model(tk.family), e.width()) { Ok(()) => true, Err(x) => { eprintln!("  no pictures: {x}"); false } });
    let kv_budget = e.opt().kv_budget;
    if let Some(tokens) = kv_budget {
        if e.opt().parallel == 1 { return Err("--kv-budget requires --parallel 2 or more".into()); }
        let (_, page) = e.parallel_slots().unwrap().capacity();
        if tokens < e.max_ctx().next_multiple_of(page) || tokens % page != 0 {
            return Err(format!("--kv-budget must cover --ctx and be a multiple of {page} tokens"));
        }
    }
    s.run(e, tk, eyes, kv_budget);
    Ok(())
}

fn main() {
    if std::env::args().nth(1).is_some_and(|a| matches!(a.as_str(), "--version" | "-V" | "version")) { return println!("pyroclast {VERSION}"); }
    if std::env::args().nth(1).is_some_and(|a| matches!(a.as_str(), "--help" | "-h" | "help")) { return println!("{USAGE}"); }
    let r = Args::parse(std::env::args().skip(1)).inspect(|a| NEXT_TESTS.store(a.str("model") == Some("flash-next"), std::sync::atomic::Ordering::Relaxed)).and_then(|a| match a.pos.first().map(|s| s.as_str()) {
        Some("probe") => cpu::choose(a.str("simd")).and_then(|_| gpu_wanted(&a)).and_then(probe::run),
        Some("chat") => chat(&a),
        Some("serve") => serve(&a),
        Some("ui") => ui::run(&a),
        Some("prompt") => {
            let tk = tok::Tokenizer::load(&gguf::Gguf::open(&model_dir(&a)?)?)?;
            for f in &a.pos[1..] {
                let r = std::fs::read_to_string(f).map_err(|e| e.to_string()).and_then(|t| json::J::parse(&t)).and_then(|b| prompt::build(&b, &tk, &prompt::Memory::default(), Some(&|u: &str| picture::from_url(picture::Kind::for_model(tk.family), u)))).map_err(|e| format!("{f}: {e}"))?;
                let text: Vec<u8> = r.ids.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect();
                println!("{}", json::q(&String::from_utf8_lossy(&text)));
            }
            Ok(())
        }
        Some("see") => eyes_file(&a).ok_or("no picture reader found: use --eyes FILE".to_string()).and_then(|f| picture::see(&f, a.pos.get(1).ok_or("see needs a file")?, a.str("out"), gpu_wanted(&a)?)),
        Some("bench") => bench(&a),
        Some("logits") => logits(&a),
        Some("plain") => plain(&a),
        Some("check") => check(&a),
        Some("same") => same(&a),
        Some("tune") => tune(&a),
        Some("expert-profile") => expert_profile(&a),
        Some("profile") => load(&a).map(|(mut e, _)| e.profile()),
        Some("replay") => { hip::init(gpu_wanted(&a)?)?; muse::replay::run(a.pos.get(1).ok_or("replay needs a file")?, a.str("out")) }
        Some("attn-test") => { hip::init(gpu_wanted(&a)?)?; let n = |i: usize, d: usize| a.pos.get(i).and_then(|v| v.parse().ok()).unwrap_or(d); here!(attn_test(n(1, 2600), n(2, 64), n(3, 1) == 1, a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?)) }
        Some("kv-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::kv_test()?; muse::engine::kv_test()?; here!(kv_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(37))) }
        Some("ple-test") => { hip::init(gpu_wanted(&a)?)?; here!(ple_test()) }
        Some("tiles-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::tiles_test() }
        Some("low-test") => { hip::init(gpu_wanted(&a)?)?; here!(low_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(200))) }
        Some("any-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::any_test() }
        Some("beside-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::beside_test() }
        Some("chats-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::chats_test()?; here!(chats_test()) }
        Some("spill-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::spill_test()?; here!(spill_test())?; muse::engine::spill_test() }
        Some("choose-test") => { hip::init(gpu_wanted(&a)?)?; here!(choose_test()) }
        Some("search-test") => { hip::init(gpu_wanted(&a)?)?; let p = a.pos.get(1).and_then(|n| n.parse().ok()); for n in p.map_or(vec![1990, 2050, 5003, 16384, 65537, 131070], |p| vec![p]) { here!(search_test(n, a.str("kv").map_or(Ok(run::Kv::F16), run::Kv::parse)?))?; } Ok(()) }
        Some("kq-test") => { hip::init(gpu_wanted(&a)?)?; here!(kq_test()) }
        Some("table-test") => { hip::init(gpu_wanted(&a)?)?; let mut g = gguf::Gguf::open(&model_dir(&a)?)?; if let Some(f) = a.str("ple") { other_table(&mut g, f)?; } here!(table_test(&g)) }
        Some("share-test") => { let (mut e, _) = load(&a)?; println!("{}", e.share_test()?); Ok(()) }
        Some("nv-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::nv_test() }
        Some("deepseek-test") => { hip::init(gpu_wanted(&a)?)?; deepseek::test::run() }
        Some("mix-test") => { hip::init(gpu_wanted(&a)?)?; if a.pos.get(1).is_some_and(|x| x == "speed") { muse::test::speed(a.pos.get(2).map(|x| x.as_str())) } else { muse::test::run(a.pos.get(1).map(|x| x.as_str())) } }
        Some("iq-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::iq_test()?; nemochonk::engine::iq_test() }
        Some("gdn-test") => { hip::init(gpu_wanted(&a)?)?; here!(gdn_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(37))) }
        Some("tokens") => {
            let tk = tok::Tokenizer::load(&gguf::Gguf::open(&model_dir(&a)?)?)?;
            let text = match a.str("file") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => a.pos.get(1).ok_or("tokens needs a text or --file")?.clone() };
            let v: Vec<String> = tk.encode(&text).iter().take(a.num("n", usize::MAX)?).map(|x| x.to_string()).collect();
            println!("{}", v.join(","));
            Ok(())
        }
        // a double-click on the program
        None => ui::run(&a),
        _ => Err(USAGE.into()),
    });
    if let Err(e) = r { eprintln!("{e}"); std::process::exit(1); }
    // The driver needs seconds to unmap 45 GiB politely; Windows does it at once when the process ends.
    std::io::stdout().flush().ok();
    std::process::exit(0);
}
