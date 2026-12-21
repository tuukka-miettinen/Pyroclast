// Pyroclast: a from-scratch inference engine for NemoChonk Nano 95B and Qwen4 35B-A3B on one Radeon (RDNA 3 or RDNA 4) and a Ryzen.
mod cpu;
mod gguf;
mod grammar;
mod hip;
mod json;
mod mem;
mod nemochonk;
mod picture;
mod platform;
mod probe;
mod prompt;
mod qwen4;
mod run;
mod server;
mod store;
mod tok;
mod unicode;
mod win;

use run::{Engine, Options, Penalty, Sampling, Stats};
use std::collections::HashMap;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

/// From Cargo.toml. CHANGELOG.md says what each version brought.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const USAGE: &str = "Pyroclast - NemoChonk Nano 95B or Qwen4 35B-A3B on this PC, with one Radeon (RDNA 3 or RDNA 4)

  pyroclast serve [--port 8083,8082] [--park 8]                      OpenAI-compatible server (--park: GiB of RAM for conversations set aside)
                  [--hosts NAME,NAME]                                names under which a proxy on this PC is reached
                  [--tailscale on|off] [--allow-host HOST]            discover a Tailscale HTTPS name or set one explicitly
  pyroclast chat TEXT [--file DOCUMENT] [--picture FILE] [--system TEXT] [--effort none|low|high|max]   one answer, printed as it is written
  pyroclast bench [--pp 4096] [--tg 256] [--rounds 3]                speed of reading and writing
  pyroclast logits --ids FILE --from N --out FILE [--mode decode|prefill]   raw logits of both paths
  pyroclast check [--at 60,3000] [--n 12] [--text FILE]               do both paths give the same answers?
  pyroclast same [--at 900,5000] [--n 200]                           does guessing ahead leave the text unchanged?
  pyroclast tune --set bar|memory|swaps|guess --to 0.2,0.3           writing speed in chats for several settings
  pyroclast profile                                                  time of every decode kernel
  pyroclast tokens TEXT | --file FILE                                token ids
  pyroclast see FILE [--out FILE]                                    reads one picture with the picture reader alone
  pyroclast probe                                                    hardware checks, no model needed
  pyroclast --version                                                which version this is

Common: --model nemochonk|qwen4|qwen4-4bit|DIR  --ctx 524288  --chunk 16384  --prefill-cpu-cost 1  [--prefill-cpu-cost-1k N]  --prefill-flush-events 1  --prefill-stage-parts 0   --reserve GIB (VRAM left for others)  --swaps 16 (8-bit Qwen4: 32)  --guess 3 (tokens guessed per pass, 0 = off)  --draft DIR|off (draft head)
        --gpu N (which graphics card, if there are several)  --card GIB (use no more VRAM than a card of this size has)  --ram GIB (use no more RAM than this)
        --threads N (default: the processor's cores, at most 16)  --simd avx2|avx512 (default: the best the processor has)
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
        m => return Ok(m.into()),
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let d = exe.ancestors().map(|d| d.join("models").join(name)).find(|d| d.is_dir()).ok_or_else(|| format!("no models/{name} folder found: use --model DIR"))?;
    Ok(if file.is_empty() { d } else { d.join(file) })
}

fn gpu_wanted(a: &Args) -> Result<Option<usize>, String> { a.str("gpu").map(|_| a.num("gpu", 0)).transpose() }

/// The picture reader's file: models\NemoChonk-llama\mmproj-*.gguf, for Qwen4 mmproj-*.gguf beside the model or one folder up, or --eyes FILE.
fn eyes_file(a: &Args) -> Option<PathBuf> {
    match a.str("eyes") { Some("off") => return None, Some(f) => return Some(f.into()), None => {} }
    let model = model_dir(a).ok()?;
    let dir = if model.is_dir() { model } else { model.parent()?.to_path_buf() };
    let find = |dir: PathBuf, kind: picture::Kind| std::fs::read_dir(dir).ok()?.filter_map(|e| e.ok()).map(|e| e.path())
        .find(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("mmproj-") && n.ends_with(".gguf") }) && gguf::Gguf::open(p).is_ok_and(|g| picture::Kind::of(&g) == Some(kind)));
    let up = dir.parent()?.to_path_buf();
    find(up.join("NemoChonk-llama"), picture::Kind::Nemo).or_else(|| find(dir, picture::Kind::Qwen)).or_else(|| find(up, picture::Kind::Qwen))
}

fn load(a: &Args) -> Result<(Box<dyn Engine>, tok::Tokenizer), String> {
    let t0 = Instant::now();
    cpu::choose(a.str("simd"))?;
    let prefill_cpu_cost = a.num("prefill-cpu-cost", 1.0f64)?;
    if !prefill_cpu_cost.is_finite() || prefill_cpu_cost <= 0.0 { return Err("--prefill-cpu-cost must be positive and finite".into()); }
    let prefill_cpu_cost_1k = a.str("prefill-cpu-cost-1k").map(|_| a.num("prefill-cpu-cost-1k", 1.0f64)).transpose()?;
    if prefill_cpu_cost_1k.is_some_and(|x| !x.is_finite() || x <= 0.0) {
        return Err("--prefill-cpu-cost-1k must be positive and finite".into());
    }
    let g = gguf::Gguf::open(&model_dir(a)?)?;
    let tk = tok::Tokenizer::load(&g)?;
    // Windows moves VRAM to system RAM when programs together ask for too much, and everything crawls from then on.
    // The driver takes another 1 GiB for itself (see --vram 1); 1 GiB more stays free.
    let before = win::vram_in_use();
    hip::init(gpu_wanted(a)?)?;
    let gpu = hip::gpu();
    let others = win::of_card(&before, gpu.luid).unwrap_or(2.0);
    let card = a.num("card", 1024.0f64)?.min(hip::mem_info().1 as f64 / (1u64 << 30) as f64);
    // (least reserve, what stays free besides the other programs' share): cards with little VRAM cannot spare as much
    let (least, more) = if card > 19.0 { (4.0, 2.0) } else if card > 14.0 { (2.5, 2.0) } else { (1.5, 1.25) };
    let reserve = a.num("reserve", f64::max(least, ((others + more) * 4.0).ceil() / 4.0))?;
    eprintln!("Pyroclast {VERSION} on {} ({}, {}, {card:.0} GiB), processor with {} cores, {} | other programs hold {others:.1} GiB of VRAM, reserving {reserve:.2}", gpu.name, gpu.chip, gpu.family(), cpu::cores().len(), cpu::kind());
    let qwen = tk.family == tok::Family::Qwen;
    enum Loaded { N(nemochonk::model::Model), Q(qwen4::model::Model) }
    let (m, vram, dg) = if qwen {
        // the draft head lies next to the model: mtp-*.gguf
        let file = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => std::fs::read_dir(&g.dir).ok().and_then(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.starts_with("mtp-") && n.ends_with(".gguf") }))) };
        let dg = file.map(|f| gguf::Gguf::open(&f)).transpose()?;
        // or it is part of the file
        let own = dg.is_none() && a.str("draft") != Some("off") && g.tensors.contains_key("blk.40.nextn.eh_proj.weight");
        let m = qwen4::model::Model::load(&g, dg.as_ref().or(own.then_some(&g)), 16)?; let v = m.vram; let dg = if own { Some(gguf::Gguf::open(&model_dir(a)?)?) } else { dg }; (Loaded::Q(m), v, dg) } else {
        // the draft head lies next to the model: models\NemoChonk-MTP
        let dir = match a.str("draft") { Some("off") => None, Some(d) => Some(PathBuf::from(d)), None => g.dir.parent().map(|p| p.join("NemoChonk-MTP")).filter(|d| d.is_dir()) };
        let dg = dir.map(|d| gguf::Gguf::open(&d)).transpose()?;
        let m = nemochonk::model::Model::load(&g, dg.as_ref(), 16)?;
        let v = m.vram;
        (Loaded::N(m), v, dg)
    };
    let show = |what: &str, ours: usize| if a.str("vram").is_some() { hip::bind_thread(); let g = (1u64 << 30) as f64; let now = win::of_card(&win::vram_in_use(), gpu.luid).unwrap_or(0.0); eprintln!("  VRAM {what}: OS counts {now:.2} GiB; others {others:.2} + ours {:.2}; unexplained {:.2}", ours as f64 / g, now - others - ours as f64 / g); };
    show("with the weights", vram);
    eprintln!("  weights loaded after {:.1} s ({:.2} GiB in VRAM)", t0.elapsed().as_secs_f32(), vram as f64 / (1u64 << 30) as f64);
    let prefill_flush_events = a.num("prefill-flush-events", 1usize)?;
    if !(1..=64).contains(&prefill_flush_events) { return Err("--prefill-flush-events must be from 1 to 64".into()); }
    let prefill_stage_parts = a.num("prefill-stage-parts", 0usize)?;
    if prefill_stage_parts != 0 && !(2..=64).contains(&prefill_stage_parts) { return Err("--prefill-stage-parts must be 0 (model default) or from 2 to 64".into()); }
    // What the experts may take: without --ram all that is free now, less what Windows and the picture reader need.
    let host = match &m { Loaded::N(m) => m.host, Loaded::Q(m) => m.host };
    let gib = |x: f64| (x * (1u64 << 30) as f64) as usize;
    let ram = match a.str("ram") { Some(_) => Some(gib(a.num("ram", 0.0)?).saturating_sub(host)), None => win::free_ram().map(|n| n.saturating_sub(gib(if eyes_file(a).is_some() { 1.9 } else { 1.0 }))) };
    // Swaps per batch. Where half of the experts are missing and cheap to fetch, more of them fill the card sooner: 8-bit Qwen4 passes are
    // 5% shorter in the first chats. NemoChonk and 4-bit Qwen4 gained nothing from 32.
    let busy = match &m { Loaded::Q(m) if !m.four => 32, _ => 16 };
    let opt = Options { ram,
        prefill_cpu_cost, prefill_cpu_cost_1k, prefill_flush_events, prefill_stage_parts,
        chunk: a.num("chunk", 16384usize)?.clamp(256, 16384).next_multiple_of(128), reserve, card: (card * (1u64 << 30) as f64) as usize, threads: a.num("threads", if cpu::cores().is_empty() { 16 } else { cpu::cores().len() })?.clamp(1, 16), ctx: a.num("ctx", 524288)?,
        swaps: a.num("swaps", busy)?, guess: a.num("guess", 3)?, copy: a.num("copy", 7)?, bar: a.num("bar", 0.35)?, memory: a.num("memory", 160.0)?, checkpoints: a.num("checkpoints", 16)?, park: (a.num("park", 8.0f64)? * (1u64 << 30) as f64) as usize, profile: Some(g.dir.join(if qwen { "qwen4.eprof" } else { "nemochonk.eprof" })),
    };
    let chunk = opt.chunk;
    let mut e: Box<dyn Engine> = match m { Loaded::N(m) => Box::new(nemochonk::engine::Engine::new(m, opt, &|m, n, d| m.load_experts(&g, dg.as_ref(), 16, n, d))?), Loaded::Q(m) => Box::new(qwen4::engine::Engine::new(m, opt, &|m, n, d| m.load_experts(&g, dg.as_ref(), 16, n, d))?) };
    e.set_usual(tk.usual());
    show("with the engine", e.vram_bytes());
    eprintln!("  ready after {:.1} s: {} of {} experts in VRAM, context up to {}, prompts in chunks of {}, {:.0} us per expert over PCIe", t0.elapsed().as_secs_f32(), e.vram_experts(), e.all_experts(), e.max_ctx(), e.opt().chunk.min(chunk), e.pcie());
    Ok((e, tk))
}

fn report(e: &dyn Engine, before: Stats, n: usize, secs: f64) -> String {
    let (s, per) = (e.stats(), e.lookups() as f64);
    let (l, c) = (s.lookups - before.lookups, s.cold - before.cold);
    format!("{:.1} tok/s, {:.1}% of experts in VRAM, {:.1} cold per token, CPU {:.2} ms per token, {} swaps", n as f64 / secs, 100.0 * (1.0 - c as f64 / l.max(1) as f64),
        c as f64 / (l.max(1) as f64 / per), (s.cpu_us - before.cpu_us) as f64 / 1000.0 / (l.max(1) as f64 / per), s.swaps - before.swaps)
        + &format!(", {:.2} tokens per pass ({} of {} guesses right)", n as f64 / (s.passes - before.passes).max(1) as f64, s.right - before.right, s.guesses - before.guesses)
}

fn chat(a: &Args) -> Result<(), String> {
    let mut text = a.pos.get(1).ok_or("chat needs a text")?.clone();
    if let Some(f) = a.str("file") { text = format!("{}\n\n{text}", std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?); }
    let sp = a.sampling()?;
    let (mut e, tk) = load(a)?;
    let ids = if tk.family == tok::Family::Qwen {
        let pic = match a.str("picture") { None => None, Some(f) => Some(std::sync::Arc::new(picture::Picture::new(picture::Kind::Qwen, 1, &picture::open(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?)?)?)) };
        let (ids, at) = prompt::qwen_chat(&tk, a.str("system"), a.str("effort").unwrap_or("high"), &text, pic.as_deref())?;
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
    let kind = if tk.family == tok::Family::Qwen { picture::Kind::Qwen } else { picture::Kind::Nemo };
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

/// Does guessing change the text? Writes the same continuation again and again from one saved state: without guesses, without
/// guesses once more (the control), and with guesses.
fn same(a: &Args) -> Result<(), String> {
    let text = match a.str("text") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => SAMPLE.concat() };
    let (at, n, swaps): (String, usize, usize) = (a.str("at").unwrap_or("900,5000").into(), a.num("n", 200)?, a.num("swaps", 0)?);
    let (mut e, tk) = load(a)?;
    let (ids, start) = (tk.encode(&text), tk.first());
    // --json any: the text must be a JSON object, which the model has no mind to write here, so the rules get much to do
    let words = a.str("json").map(|_| std::sync::Arc::new(grammar::Words::new(std::sync::Arc::new(tk))));
    for f in at.split(',') {
        let from: usize = f.trim().parse().map_err(|_| format!("--at: '{f}' is not a position"))?;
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
        let (mut line, mut all, start) = (String::new(), 0.0, e.stats());
        for (i, c) in CHATS.iter().enumerate() {
            let ids = if tk.family == tok::Family::Qwen { prompt::qwen_chat(&tk, None, "low", c, None)?.0 } else {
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
            all += s / k as f64;
            line += &format!(" {:6.1}", k as f64 / s);
        }
        let s = e.stats();
        println!("{what} {v:>5}:{line}  | mean {:.1} tok/s | {:.2} tokens per pass, {:.0}% right, {:.1}% of experts in VRAM, per pass {:.1} cold, {:.1} read from RAM, CPU {:.2} ms", CHATS.len() as f64 / all, 1.0 + (s.right - start.right) as f64 / (s.passes - start.passes) as f64,
            100.0 * (s.right - start.right) as f64 / (s.guesses - start.guesses).max(1) as f64, 100.0 * (1.0 - (s.cold - start.cold) as f64 / (s.lookups - start.lookups) as f64),
            (s.cold - start.cold) as f64 / (s.passes - start.passes) as f64, (s.reads - start.reads) as f64 / (s.passes - start.passes) as f64, (s.cpu_us - start.cpu_us) as f64 / 1e3 / (s.passes - start.passes) as f64);
    }
    println!("trust by position and confidence: {}", e.trust());
    experts_whole(&mut *e)
}

/// Discover the HTTPS hostname assigned to this node by Tailscale.
fn tailscale_host() -> Result<String, String> {
    let output = std::process::Command::new("tailscale").args(["status", "--json"]).output()
        .map_err(|e| format!("cannot run tailscale status: {e}"))?;
    if !output.status.success() { return Err("tailscale status failed".into()); }
    let status = json::J::parse(&String::from_utf8_lossy(&output.stdout))?;
    if status.get("BackendState").and_then(json::J::str) != Some("Running") {
        return Err("Tailscale is not connected".into());
    }
    let host = status.get("Self").and_then(|n| n.get("DNSName")).and_then(json::J::str)
        .unwrap_or("").trim_end_matches('.');
    if host.is_empty() { return Err("Tailscale has no MagicDNS hostname".into()); }
    Ok(host.to_owned())
}

/// What the server calls the model: its file's name without the part number.
fn served_name(a: &Args) -> Result<String, String> {
    let m = model_dir(a)?;
    let file = |p: &std::path::Path| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mut names: Vec<String> = if m.is_dir() { std::fs::read_dir(&m).map_err(|e| format!("{}: {e}", m.display()))?.filter_map(|e| e.ok()).map(|e| file(&e.path())).filter(|n| n.ends_with(".gguf") && !n.starts_with("mmproj") && !n.starts_with("mtp")).collect() } else { vec![file(&m)] };
    names.sort();
    let n = names.first().map_or("model", |n| n.trim_end_matches(".gguf"));
    Ok(n.split_once("-00001-of-").map_or(n, |x| x.0).to_string())
}

fn serve(a: &Args) -> Result<(), String> {
    let ports: Vec<u16> = a.str("port").unwrap_or("8083,8082").split(',').map(|p| p.trim().parse().map_err(|_| format!("--port: '{p}' is not a port"))).collect::<Result<_, _>>()?;
    let discovered = match a.str("tailscale").unwrap_or("off") {
        "on" => Some(tailscale_host()?),
        "off" => None,
        _ => return Err("--tailscale expects on or off".into()),
    };
    let allowed_host = a.str("allow-host").or(discovered.as_deref());
    // what the folder says until the model's own tokenizer is read
    let hosts = a.str("hosts").unwrap_or("").split(',').map(|h| h.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()).collect();
    let s = server::Server::open(&ports, model_dir(a)?.to_string_lossy().to_lowercase().contains("qwen"), served_name(a)?, hosts, allowed_host)?;
    if let Some(host) = discovered.as_deref() { println!("Tailscale HTTPS: https://{host}/v1 (via Tailscale Serve)"); }
    // Without the engine nothing can be answered: if one of its threads fails, the whole program ends and says why.
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| { old(i); if !std::thread::current().name().is_some_and(|n| n.starts_with("http")) { std::process::exit(3); } }));
    let (e, tk) = load(a)?;
    println!("listening on http://127.0.0.1:{}/v1", ports[0]);
    let eyes = eyes_file(a).filter(|f| match picture::usable(f, if tk.family == tok::Family::Qwen { picture::Kind::Qwen } else { picture::Kind::Nemo }) { Ok(()) => true, Err(x) => { eprintln!("  no pictures: {x}"); false } });
    s.run(e, tk, eyes);
    Ok(())
}

fn main() {
    if std::env::args().nth(1).is_some_and(|a| matches!(a.as_str(), "--version" | "-V" | "version")) { return println!("pyroclast {VERSION}"); }
    let r = Args::parse(std::env::args().skip(1)).and_then(|a| match a.pos.first().map(|s| s.as_str()) {
        Some("probe") => cpu::choose(a.str("simd")).and_then(|_| gpu_wanted(&a)).and_then(probe::run),
        Some("chat") => chat(&a),
        Some("serve") => serve(&a),
        Some("prompt") => {
            let tk = tok::Tokenizer::load(&gguf::Gguf::open(&model_dir(&a)?)?)?;
            for f in &a.pos[1..] {
                let r = std::fs::read_to_string(f).map_err(|e| e.to_string()).and_then(|t| json::J::parse(&t)).and_then(|b| prompt::build(&b, &tk, &prompt::Memory::default(), Some(&|u: &str| picture::from_url(if tk.family == tok::Family::Qwen { picture::Kind::Qwen } else { picture::Kind::Nemo }, u)))).map_err(|e| format!("{f}: {e}"))?;
                let text: Vec<u8> = r.ids.iter().flat_map(|&i| tk.bytes(i).to_vec()).collect();
                println!("{}", json::q(&String::from_utf8_lossy(&text)));
            }
            Ok(())
        }
        Some("see") => eyes_file(&a).ok_or("no picture reader found: use --eyes FILE".to_string()).and_then(|f| picture::see(&f, a.pos.get(1).ok_or("see needs a file")?, a.str("out"), gpu_wanted(&a)?)),
        Some("bench") => bench(&a),
        Some("logits") => logits(&a),
        Some("check") => check(&a),
        Some("same") => same(&a),
        Some("tune") => tune(&a),
        Some("profile") => load(&a).map(|(mut e, _)| e.profile()),
        Some("attn-test") => { hip::init(gpu_wanted(&a)?)?; let n = |i: usize, d: usize| a.pos.get(i).and_then(|v| v.parse().ok()).unwrap_or(d); qwen4::engine::attn_test(n(1, 2600), n(2, 64), n(3, 1) == 1) }
        Some("tiles-test") => { hip::init(gpu_wanted(&a)?)?; nemochonk::engine::tiles_test() }
        Some("low-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::low_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(200)) }
        Some("choose-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::choose_test() }
        Some("kq-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::kq_test() }
        Some("gdn-test") => { hip::init(gpu_wanted(&a)?)?; qwen4::engine::gdn_test(a.pos.get(1).and_then(|n| n.parse().ok()).unwrap_or(37)) }
        Some("tokens") => {
            let tk = tok::Tokenizer::load(&gguf::Gguf::open(&model_dir(&a)?)?)?;
            let text = match a.str("file") { Some(f) => std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?, None => a.pos.get(1).ok_or("tokens needs a text or --file")?.clone() };
            let v: Vec<String> = tk.encode(&text).iter().take(a.num("n", usize::MAX)?).map(|x| x.to_string()).collect();
            println!("{}", v.join(","));
            Ok(())
        }
        _ => Err(USAGE.into()),
    });
    if let Err(e) = r { eprintln!("{e}"); std::process::exit(1); }
    // The driver needs seconds to unmap 45 GiB politely; Windows does it at once when the process ends.
    std::io::stdout().flush().ok();
    std::process::exit(0);
}
