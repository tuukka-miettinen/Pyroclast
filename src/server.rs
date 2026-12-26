// The OpenAI-compatible HTTP server. One thread owns the engine and schedules inference for all live requests; every connection has
// its own thread that reads the request, builds the prompt and passes the answer on as it is written.
#[path = "kv_budget.rs"]
mod kv_budget;
use kv_budget::{Budget, Claim};
use crate::run::{MAX_SLOTS, Engine, Lane, Pen, Told, Penalty, Prefill, Reading, Sampling, Stats, Turns};
use crate::grammar::{Rules, Words};
use crate::json::{q, J};
use crate::picture::{Album, Kind, Picture};
use crate::prompt::{self, Answer, Piece};
use crate::tok::{Family, Tokenizer};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Name and kind of the model; programs that look for the engine know them.
fn model(sh: &Shared) -> (&str, &'static str) {
    (&sh.name, KINDS[sh.kind.load(SeqCst)].1)
}
fn model_details(sh: &Shared) -> String {
    let ctx = sh.ready.get().map_or(0, |x| x.1);
    let input = if sh.sees.load(SeqCst) { "[\"text\",\"image\"]" } else { "[\"text\"]" };
    format!("{{\"id\":{},\"object\":\"model\",\"created\":0,\"owned_by\":\"pyroclast\",\"context_length\":{ctx},\"max_model_len\":{ctx},\"meta\":{{\"n_ctx\":{ctx}}},\"architecture\":{{\"input_modalities\":{input},\"output_modalities\":[\"text\"]}}}}", q(model(sh).0))
}
const KINDS: [(Family, &str); 4] = [(Family::Tekken, "nemochonk"), (Family::Qwen, "qwen4"), (Family::Muse, "muse"), (Family::DeepSeek, "deepseek")];
fn kind(f: Family) -> usize { KINDS.iter().position(|k| k.0 == f).unwrap() }
const MAX_BODY: usize = 256 << 20;
const MAX_CONNECTIONS: usize = 64;

/// The most chats at once (--slots).
pub const MOST_SLOTS: usize = 16;
/// What a slot is doing, for those who watch (/stats): one of DOING, the prompt's tokens, how many of them are known, and those written.
#[derive(Default)]
struct SlotStatus { doing: AtomicUsize, prompt: AtomicUsize, read: AtomicUsize, written: AtomicUsize }
const DOING: [&str; 4] = ["idle", "reading", "writing", "waiting"];
const IDLE: usize = 0;
const READS: usize = 1;
const WRITES: usize = 2;
const WAITS: usize = 3;
/// What the connections know about the engine.
pub struct Shared {
    ready: OnceLock<(Arc<Tokenizer>, usize)>, // tokenizer and longest context, once the model is loaded
    vram_experts: AtomicUsize,
    all_experts: AtomicUsize,
    active: AtomicUsize,
    decoding: AtomicUsize,
    parallel: AtomicUsize,
    running: AtomicUsize,
    batches: AtomicU64,
    decode_batches: AtomicU64,
    interleaved: AtomicU64,
    prompt_yields: AtomicU64,
    prompt_spills: AtomicU64,
    kv_budget: AtomicUsize,
    kv_reserved: AtomicUsize,
    kv_blocked: AtomicUsize,
    preemptions: AtomicU64,
    paused: AtomicUsize,
    kv_bytes: AtomicUsize,
    kv_saved: AtomicUsize,
    reading: AtomicUsize,
    slots: AtomicUsize,
    lanes: [SlotStatus; MOST_SLOTS],
    tokens: AtomicU64,
    pp_tokens: AtomicU64,
    pp_us: AtomicU64,
    tg_tokens: AtomicU64,
    tg_us: AtomicU64,
    cached: AtomicU64,
    last_prompt: AtomicU64,
    last_gen: AtomicU64,
    last: Mutex<String>,
    read: Mutex<(u64, f64)>, // tokens read and the milliseconds that took, counted after every portion of a prompt
    connections: AtomicUsize,
    serial: AtomicU64,
    memory: RwLock<prompt::Memory>,
    sees: AtomicBool, // there is a picture reader
    kind: AtomicUsize, // which of KINDS
    /// the model's name, with its quantization
    name: String,
    album: Album,
    words: OnceLock<Arc<Words>>,
    https_host: Option<String>, // automatically discovered Tailscale Serve name
    hosts: Vec<String>, // names besides this PC's own that requests may carry
}
impl Shared {
    /// The slots as JSON; none with one slot, where the other numbers say it all.
    fn agents(&self) -> String {
        let n = self.capacity();
        (0..if n > 1 { n } else { 0 }).map(|i| { let l = &self.lanes[i]; format!("{{\"slot\":{i},\"state\":\"{}\",\"prompt\":{},\"read\":{},\"written\":{}}}", DOING[l.doing.load(SeqCst)], l.prompt.load(SeqCst), l.read.load(SeqCst), l.written.load(SeqCst)) }).collect::<Vec<_>>().join(",")
    }
    fn did_read(&self, tokens: usize, ms: f64) { let mut r = self.read.lock().unwrap(); (r.0, r.1) = (r.0 + tokens as u64, r.1 + ms); }
    fn capacity(&self) -> usize { self.slots.load(SeqCst).max(self.parallel.load(SeqCst)) }
    fn processing(&self) -> usize {
        if self.slots.load(SeqCst) > 1 { self.reading.load(SeqCst) + self.decoding.load(SeqCst) }
        else { self.running.load(SeqCst) }
    }
    /// Requests that wait for a slot.
    fn queued(&self) -> usize { self.active.load(SeqCst).saturating_sub(self.processing()) }
}
struct Job { priority: i32, seen: usize, begun: Vec<u32>, schemas: Vec<(String, J)>, ids: Vec<u32>, base: usize, start: prompt::Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, max: usize, sp: Sampling, rules: Option<Rules>, pictures: Vec<(usize, Arc<Picture>)>, to: Sender<Event>, cancel: Arc<AtomicBool> }
enum Event { Piece(Piece), Done(Report), Failed(String) }
#[derive(Clone)]
/// drafted/accepted: tokens guessed ahead and kept (MTP head and repeated text together), llama.cpp's draft_n / draft_n_accepted.
struct Report { finish: &'static str, prompt: usize, cached: usize, written: usize, thought: usize, drafted: usize, accepted: usize, read_ms: f64, write_ms: f64 }
impl Report {
    fn usage(&self) -> String {
        format!("{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}}}}", self.prompt, self.written, self.prompt + self.written, self.cached)
    }
    fn timings(&self) -> String {
        let rate = |n: usize, ms: f64| if ms > 0.0 { n as f64 / ms * 1000.0 } else { 0.0 };
        let read = self.prompt - self.cached;
        format!("{{\"cache_n\":{},\"prompt_n\":{read},\"prompt_ms\":{:.1},\"prompt_per_second\":{:.1},\"predicted_n\":{},\"predicted_ms\":{:.1},\"predicted_per_second\":{:.1},\"draft_n\":{},\"draft_n_accepted\":{}}}",
            self.cached, self.read_ms, rate(read, self.read_ms), self.written, self.write_ms, rate(self.written.saturating_sub(1), self.write_ms), self.drafted, self.accepted)
    }
}

/// Counts one up for as long as it lives.
struct Count<'a>(&'a AtomicUsize);
impl<'a> Count<'a> { fn new(c: &'a AtomicUsize) -> Count<'a> { c.fetch_add(1, SeqCst); Count(c) } }
impl Drop for Count<'_> { fn drop(&mut self) { self.0.fetch_sub(1, SeqCst); } }

pub struct Server { shared: Arc<Shared>, jobs: Receiver<Job> }

impl Server {
    /// Takes the ports. Requests that come in while the model is loading wait for it.
    pub fn open(ports: &[u16], family: Family, name: String, hosts: Vec<String>, https_host: Option<String>, bind: &str) -> Result<Server, String> {
        let shared = Arc::new(Shared { ready: OnceLock::new(), vram_experts: AtomicUsize::new(0), all_experts: AtomicUsize::new(0), active: AtomicUsize::new(0), decoding: AtomicUsize::new(0), reading: AtomicUsize::new(0), slots: AtomicUsize::new(1), lanes: Default::default(), read: Mutex::default(), tokens: AtomicU64::new(0), pp_tokens: AtomicU64::new(0), pp_us: AtomicU64::new(0), tg_tokens: AtomicU64::new(0), tg_us: AtomicU64::new(0), cached: AtomicU64::new(0), last_prompt: AtomicU64::new(0), last_gen: AtomicU64::new(0), last: Mutex::new("null".into()), connections: AtomicUsize::new(0), serial: AtomicU64::new(1), memory: RwLock::default(), running: AtomicUsize::new(0), parallel: AtomicUsize::new(1), batches: AtomicU64::new(0), decode_batches: AtomicU64::new(0), interleaved: AtomicU64::new(0), prompt_yields: AtomicU64::new(0), prompt_spills: AtomicU64::new(0), kv_budget: AtomicUsize::new(0), kv_reserved: AtomicUsize::new(0), kv_blocked: AtomicUsize::new(0), preemptions: AtomicU64::new(0), paused: AtomicUsize::new(0), kv_bytes: AtomicUsize::new(0), kv_saved: AtomicUsize::new(0), sees: AtomicBool::new(false), kind: AtomicUsize::new(kind(family)), name, album: Album::default(), words: OnceLock::new(), hosts, https_host });
        let (tx, jobs) = channel();
        // By default this PC only: nothing is reachable from the network. --bind lifts that, and there is no password.
        let ip: std::net::IpAddr = bind.parse().map_err(|e| format!("bind {bind}: {e}"))?;
        if !ip.is_loopback() { eprintln!("  warning: --bind {ip}: every device that reaches this address can use the model and read its answers; there is no password and no encryption"); }
        let open = ports.iter().map(|&p| TcpListener::bind((ip, p)).map_err(|e| format!("port {p}: {e}"))).collect::<Result<Vec<_>, _>>()?;
        for l in open {
            let (shared, tx) = (shared.clone(), tx.clone());
            std::thread::Builder::new().name("http accept".into()).spawn(move || for s in l.incoming() {
                let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
                let (shared, tx) = (shared.clone(), tx.clone());
                if shared.connections.load(SeqCst) >= MAX_CONNECTIONS { continue; } // dropping it closes it
                let _ = std::thread::Builder::new().name("http".into()).spawn(move || { let _n = Count::new(&shared.connections); let _ = serve(s, &shared, &tx); });
            }).map_err(|e| e.to_string())?;
        }
        Ok(Server { shared, jobs })
    }

    /// Answers requests until the program is stopped.
    pub fn run(self, mut e: Box<dyn Engine>, tk: Tokenizer, eyes: Option<std::path::PathBuf>, kv_budget: Option<usize>) {
        self.shared.sees.store(eyes.is_some(), SeqCst);
        self.shared.kind.store(kind(tk.family), SeqCst);
        let tk = Arc::new(tk);
        self.shared.vram_experts.store(e.vram_experts(), SeqCst);
        self.shared.all_experts.store(e.all_experts(), SeqCst);
        let parallel = e.opt().parallel;
        self.shared.parallel.store(parallel, SeqCst);
        self.shared.slots.store(e.slots(), SeqCst);
        let _ = self.shared.ready.set((tk.clone(), e.max_ctx()));
        if e.slots() > 1 { return self.run_many(e, tk, eyes); }
        let sh = &self.shared;
        // A scheduler turn can include generation between prefill layers
        // followed by a solo slice or a packed pass.
        const SOLO_SLICE: usize = 48;
        let (capacity, page) = e.parallel_slots().map_or((usize::MAX, 1), |s| s.capacity());
        let budget = capacity.min(kv_budget.unwrap_or(usize::MAX) / page);
        let (ctx, width) = (e.max_ctx(), e.widest());
        let turn = SOLO_SLICE.max(width) + e.parallel_slots().map_or(0, |s| s.interleaved_limit());
        if parallel > 1 { sh.kv_budget.store(budget * page, Relaxed); }
        let reserve = |j: &Job, written| if parallel == 1 { Claim::default() } else {
            Claim::new(j.ids.len(), written, j.max, turn, width, ctx, page)
        };
        let mut kv = Budget::default();
        let mut waiting = Vec::new();
        let mut slots: Vec<Option<RequestState>> = (0..parallel).map(|_| None).collect();
        let mut sources: Vec<_> = (0..parallel).map(|_| crate::source::Sources::default()).collect();
        let mut paused: Option<RequestState> = None;
        let mut cursor = 0;
        // A text request may finish tokenizing before the other agents
        // have decoded their images. Let a recent image survive up to
        // two bursts of unrelated arrivals when another slot is free.
        let mut recent_images = [0u8; MAX_SLOTS];
        loop {
            let empty = slots.iter().all(Option::is_none);
            if empty && waiting.is_empty() && paused.is_none() {
                if let Some(engine) = e.parallel_slots() { engine.end_batch(); }
                let Ok(job) = self.jobs.recv() else { return };
                waiting.push(job);
            }
            waiting.extend(self.jobs.try_iter());
            // Coalesce a burst, including simultaneous arrivals while
            // another stream is running. Wait for active tokenizers only
            // once, and never wait for the queue when all slots are busy.
            if parallel > 1 && !waiting.is_empty() && paused.is_none() {
                let start = Instant::now();
                let long = waiting[0].ids.len() > 512;
                let running = sh.running.load(SeqCst);
                while running + waiting.len() < parallel {
                    let parsing = sh.active.load(SeqCst) > running + waiting.len();
                    let ms = if !empty {
                        if !long || !parsing { break; }
                        8
                    } else if long && parsing { 45 } else if long { 6 } else { 2 };
                    let until = start + Duration::from_millis(ms);
                    let Ok(job) = self.jobs.recv_timeout(until.saturating_duration_since(Instant::now())) else { break };
                    waiting.push(job);
                }
            }
            waiting.retain(|job| !job.cancel.load(Relaxed));
            for (i, slot) in slots.iter_mut().enumerate() {
                if slot.as_ref().is_some_and(|r| r.job.cancel.load(Relaxed)) {
                    sh.lanes[i].doing.store(IDLE, Relaxed);
                    *slot = None;
                    kv = kv.with(i, Claim::default());
                }
            }
            let mut free: Vec<_> = (0..parallel).filter(|&i| slots[i].is_none()).collect();
            if paused.as_ref().is_some_and(|r| r.job.cancel.load(Relaxed)) {
                e.parallel_slots().unwrap().abandon();
                paused = None;
                sh.paused.store(0, SeqCst);
            }
            // A higher-priority job can take one occupied slot. Text
            // prompts can restart the current chunk from a committed
            // boundary. Leave image reads and final decode passes alone.
            let urgent = waiting.iter().min_by_key(|j| -j.priority);
            if let Some(job) = urgent.filter(|j| parallel > 1 && paused.is_none()
                && free.last().is_none_or(|&i| kv.with(i, reserve(j, 0)).reserved() > budget)) {
                let highest = job.priority;
                let victim = slots.iter().enumerate().filter_map(|(i, slot)| {
                    let r = slot.as_ref()?;
                    let cost = match &r.reading {
                        Some(p) if r.seen == 0 => p.pos,
                        None if r.job.max - r.n > width => r.job.ids.len() + r.n,
                        _ => return None,
                    };
                    (r.job.priority < highest && kv.with(i, reserve(job, 0)).reserved() <= budget)
                        .then_some((r.job.priority, cost, i))
                }).min();
                if let Some((_, _, i)) = victim {
                    if e.parallel_slots().unwrap().suspend(i) {
                        let mut r = slots[i].take().unwrap();
                        kv = kv.with(i, Claim::default());
                        if let Some(p) = r.reading.as_mut() { p.held = None; }
                        r.decoding.take();
                        r.running.take();
                        paused = Some(r);
                        free.push(i);
                        sh.preemptions.fetch_add(1, Relaxed);
                        sh.paused.store(1, SeqCst);
                    }
                }
            }
            if !free.is_empty() && (!waiting.is_empty() || paused.is_some()) {
                while !free.is_empty() {
                    let next = waiting.iter().enumerate().min_by_key(|(_, j)| -j.priority).map(|(i, _)| i);
                    if paused.as_ref().is_some_and(|r| next.is_none_or(|i| waiting[i].priority <= r.job.priority)) {
                        let r = paused.as_ref().unwrap();
                        let next = kv.with(*free.last().unwrap(), reserve(&r.job, r.n));
                        if next.reserved() > budget { break; }
                        kv = next;
                        let mut r = paused.take().unwrap();
                        let index = free.pop().unwrap();
                        let engine = e.parallel_slots().unwrap();
                        engine.end_batch();
                        engine.reclaim(&free, index, budget - kv.current());
                        engine.resume(index);
                        recent_images[index] = 0;
                        r.running = Some(Count::new(&sh.running));
                        if r.reading.is_none() { r.decoding = Some(Count::new(&sh.decoding)); }
                        slots[index] = Some(r);
                        sh.paused.store(0, SeqCst);
                        continue;
                    }
                    let Some(i) = next else { break; };
                    let claim = reserve(&waiting[i], 0);
                    let needed = kv.with(free[0], claim).reserved();
                    if needed > budget { break; } // preserve priority and FIFO when memory is tight
                    let job = waiting.remove(i);
                    let index = if let Some(engine) = e.parallel_slots() {
                        engine.end_batch();
                        let pending: Vec<_> = waiting.iter().take(free.len()-1)
                            .map(|w| w.ids.as_slice()).collect();
                        let slot = engine.preferred(&job.ids, &free, &pending, &recent_images);
                        engine.reclaim(&free, slot, budget - kv.with(slot, claim).current());
                        engine.select(slot);
                        slot
                    } else { 0 };
                    slots[index] = RequestState::start(job, &mut *e, &tk, eyes.as_deref(), sh, &mut sources[index]);
                    if slots[index].is_some() {
                        for age in &mut recent_images { *age = age.saturating_sub(1); }
                        recent_images[index] = if slots[index].as_ref().unwrap().seen > 0 { 2*parallel as u8 } else { 0 };
                        kv = kv.with(index, claim);
                        free.retain(|&s| s != index);
                    }
                }
            }

            // Extend only slots about to cross a page boundary. When
            // capacity is tight a lane keeps its state and waits while a
            // peer completes. The reservation invariant guarantees progress.
            let mut granted = [true; MAX_SLOTS];
            let mut order = [0; MAX_SLOTS];
            let mut requests = 0;
            for (i, slot) in slots.iter().enumerate() {
                if slot.is_some() {
                    order[requests] = i;
                    requests += 1;
                }
            }
            let order = &mut order[..requests];
            order.sort_by_key(|&i| std::cmp::Reverse(slots[i].as_ref().unwrap().job.priority));
            for &i in order.iter() {
                let r = slots[i].as_ref().unwrap();
                granted[i] = kv.grow(i, reserve(&r.job, r.n), budget);
            }
            // Publish the same per-chat progress for both schedulers.
            if parallel > 1 {
                for (i, slot) in slots.iter().enumerate() {
                    let l = &sh.lanes[i];
                    let Some(r) = slot else { l.doing.store(IDLE, Relaxed); continue };
                    l.prompt.store(r.job.ids.len(), Relaxed);
                    l.read.store(r.reading.as_ref().map_or(r.job.ids.len(), |p| p.pos), Relaxed);
                    l.written.store(r.n, Relaxed);
                    l.doing.store(if !granted[i] { WAITS } else if r.reading.is_some() { READS } else { WRITES }, Relaxed);
                }
            }
            let needed = kv.reserved();
            // The largest slot can grow while the total reservation
            // stays constant. Recheck idle pages against actual claims.
            if parallel > 1 && requests > 0 && !free.is_empty() {
                e.parallel_slots().unwrap().reclaim(&free, MAX_SLOTS, budget - kv.current());
            }
            sh.kv_reserved.store(needed * page, Relaxed);
            sh.kv_blocked.store(granted.iter().filter(|&&b| !b).count(), Relaxed);

            // Give a newly arrived short request a bounded first turn even when
            // another slot has a large backlog. Rotate ties across long reads.
            let mut readers: Vec<_> = (0..parallel).filter_map(|i| {
                let r = slots[i].as_ref()?;
                let p = r.reading.as_ref()?;
                Some((i, r.job.priority, p.end - p.pos, r.seen != 0, p.held.is_some()))
            }).collect();
            if !readers.is_empty() {
                // A suspended leader may be building a prefix for the other
                // readers. Let it publish the checkpoint before an equal
                // priority peer starts the same long computation again.
                readers.sort_by_key(|&(i, pri, n, _, held)| (-pri, n > 512, !held, (i + parallel - cursor) % parallel));
                let (i, priority, left, pictures, resume) = readers[0];
                cursor = (i + 1) % parallel;
                let busy = slots.iter().enumerate().any(|(i,r)| granted[i] && r.as_ref().is_some_and(|r| r.reading.is_none()));
                let mut group = vec![i];
                if resume {
                    // Resume only survivors of the same paused chunk.
                    for &(slot, _, _, _, held) in &readers[1..] {
                        if held { group.push(slot); }
                    }
                } else if !pictures && left > 0 {
                    for &(slot, second, n, images, held) in &readers[1..] {
                        if images || held || n == 0 || (busy && priority > second) { continue; }
                        // A short prompt never waits behind an unrelated long
                        // read just to save a round of weight transfers.
                        if (n > 512) != (left > 512) || (priority > second && left <= 256 && n > 256) { continue; }
                        group.push(slot);
                    }
                }
                let active = sh.running.load(SeqCst);
                let arrivals = (!resume && (!busy || active < parallel) && readers.len() == group.len()
                    && paused.is_none() && waiting.is_empty())
                    .then_some((&sh.active, active));
                let engine = e.parallel_slots().unwrap();
                engine.end_batch();
                let mut turns = Turns { lanes: vec![], stats: [Stats::default(); crate::run::MAX_SLOTS],
                    arrivals, interrupted: false, batches: 0, passes: 0, priority: readers[0].1 };
                let mut prompts = Vec::with_capacity(group.len());
                let mut prepare = [None; MAX_SLOTS];
                for (slot, entry) in slots.iter_mut().enumerate() {
                    let Some(r) = entry else { continue; };
                    if group.contains(&slot) {
                        if !r.prepared {
                            prepare[slot] = Some(r.job.ids.as_slice());
                            r.prepared = true;
                        }
                        let task = Prefill { slot, ids: &r.job.ids, plan: r.reading.as_mut().unwrap() };
                        prompts.push(task);
                    } else if granted[slot] && r.reading.is_none() && !r.finished() {
                        turns.lanes.push(r.lane(slot, &tk, sh));
                    }
                }
                prompts.sort_by_key(|r| group.iter().position(|&i| i == r.slot));
                // Match the single-stream overlap. Build each request's candidates
                // only once, even if its prompt yields or shares a prefix.
                std::thread::scope(|scope| {
                    let tokenizer = tk.as_ref();
                    let work: Vec<_> = sources.iter_mut().enumerate().filter_map(|(slot, cache)| {
                        let ids = prepare[slot]?;
                        Some((slot, scope.spawn(move || cache.of(tokenizer, ids))))
                    }).collect();
                    engine.read(&mut prompts, &mut turns);
                    for (slot, job) in work {
                        engine.sources_for(slot, job.join().unwrap_or_default());
                    }
                });
                if turns.interrupted && prompts[0].plan.held.is_some() { sh.prompt_yields.fetch_add(1, Relaxed); }
                if group.len() > 1 { sh.batches.fetch_add(1, Relaxed); }
                sh.interleaved.fetch_add(turns.passes, Relaxed);
                sh.decode_batches.fetch_add(turns.batches, Relaxed);
                let stats = turns.stats;
                drop(turns);
                for (slot, entry) in slots.iter_mut().enumerate() {
                    if let Some(r) = entry { r.add(stats[slot]); }
                }
                for slot in group {
                    let r = slots[slot].as_mut().unwrap();
                    let p = r.reading.as_ref().unwrap();
                    r.cached = p.cached;
                    if p.pos == p.end { r.ready(sh); }
                }
            }
            let mut ready = slots.iter_mut().enumerate().filter_map(|(i, slot)| {
                let r = slot.as_mut()?;
                (granted[i] && r.reading.is_none() && !r.finished()).then_some((i, r))
            }).collect::<Vec<_>>();
            if ready.len() >= 2 {
                let mut lanes: Vec<_> = ready.iter_mut().map(|(i,r)| r.lane(*i, &tk, sh)).collect();
                let stats = e.parallel_slots().unwrap().decode(&mut lanes);
                sh.decode_batches.fetch_add(1, Relaxed);
                drop(lanes);
                for (i, r) in ready { r.add(stats[i]); }
            } else if let Some((i,r)) = ready.pop() {
                if let Some(engine) = e.parallel_slots() { engine.end_batch(); engine.select(i); }
                let competing = readers.iter().filter(|q| q.0 != i).map(|q| q.1).max();
                let solo = parallel > 1 && competing.is_none() && waiting.is_empty() && paused.is_none();
                let quantum = match competing {
                    None if parallel == 1 => usize::MAX,
                    None if solo => SOLO_SLICE, // new arrivals are checked at each pass
                    None => 16,
                    Some(priority) if r.job.priority > priority => 32,
                    Some(priority) if r.job.priority < priority => 4,
                    Some(_) => 8,
                };
                let before = e.stats();
                let limit = quantum.min(r.job.max - r.n);
                let n = r.n;
                let yielded = {
                    let mut lane = r.lane(i, &tk, sh);
                    if solo {
                        lane.remaining = limit;
                        e.parallel_slots().unwrap().stream(lane, &sh.active)
                    } else {
                        e.generate(lane.input, limit, lane.sp, lane.rules, &mut lane.emit);
                        false
                    }
                };
                let s = e.stats();
                r.add(Stats { passes: s.passes - before.passes, guesses: s.guesses - before.guesses, right: s.right - before.right, lookups: s.lookups - before.lookups, cold: s.cold - before.cold, ..Stats::default() });
                if !yielded && r.n - n < limit { r.job.max = r.n; }
            } else if let Some(engine) = e.parallel_slots() { engine.end_batch(); }
            if let Some(engine) = e.parallel_slots() {
                sh.prompt_spills.store(engine.prompt_spills(), Relaxed);
                let (used, saved) = engine.kv_usage();
                sh.kv_bytes.store(used, Relaxed);
                sh.kv_saved.store(saved, Relaxed);
            }
            let mut releases = 0;
            for (i, slot) in slots.iter_mut().enumerate() {
                if slot.as_ref().is_some_and(RequestState::finished) {
                    sh.lanes[i].doing.store(IDLE, Relaxed);
                    kv = kv.with(i, Claim::default());
                    let r = slot.take().unwrap();
                    releases += 1;
                    r.finish(&*e, sh);
                }
            }
            if releases > 0 {
                sh.kv_reserved.store(kv.reserved() * page, Relaxed);
                if slots.iter().all(Option::is_none) { sh.kv_blocked.store(0, Relaxed); }
            }
        }
    }

    /// The same for an engine with several slots. Prompts are read one at a time and in portions, so that the answers that are being
    /// written go on in between; those get their tokens in shared passes. What there is no slot or no room for waits in line.
    fn run_many(self, mut e: Box<dyn Engine>, tk: Arc<Tokenizer>, eyes: Option<std::path::PathBuf>) {
        /// A prompt that is being read.
        struct Prompt { job: Job, slot: usize, rules: Option<Rules>, cached: Option<usize>, swapped: bool, since: Instant, serial: u64 }
        struct Talking<'a> { talk: Talk, slot: usize, rules: Option<Rules>, serial: u64, _d: Count<'a> }
        let sh = self.shared.clone();
        let (mut waiting, mut reading, mut talks): (VecDeque<(Job, Instant)>, Vec<Prompt>, Vec<Talking>) = Default::default();
        let mut sources = crate::source::Sources::default();
        let pause = Arc::new(AtomicBool::new(false));
        e.set_pause(pause.clone());
        let mut serial = 0;
        loop {
            // new requests
            if waiting.is_empty() && reading.is_empty() && talks.is_empty() {
                match self.jobs.recv() { Ok(j) => waiting.push_back((j, Instant::now())), Err(_) => return }
            }
            pause.store(false, SeqCst);
            while let Ok(j) = self.jobs.try_recv() { waiting.push_back((j, Instant::now())); }
            waiting.retain(|w| !w.0.cancel.load(SeqCst));
            let stopped = |p: &Prompt| p.job.cancel.load(SeqCst);
            for p in reading.iter().filter(|p| stopped(p)) { println!("{} [{}] request cancelled while reading ({} tokens)", clock(), p.slot, p.job.ids.len()); e.finish(p.slot); sh.lanes[p.slot].doing.store(IDLE, SeqCst); }
            reading.retain(|p| !stopped(p));

            // One prompt at a time, so that the next one finds what they have in common; a much shorter one may overtake.
            while let Some((job, _)) = waiting.front() {
                let left = |p: &Prompt, e: &mut Box<dyn Engine>| { e.select(p.slot); p.job.ids.len().saturating_sub(e.tokens().len()) };
                let next = match reading.last() { None => true, Some(p) => reading.len() < 2 && job.ids.len() * 4 < left(p, &mut e) };
                if !next || reading.len() + talks.len() >= e.slots() { break; }
                let mut busy: Vec<(u64, usize)> = reading.iter().map(|p| (p.serial, p.slot)).chain(talks.iter().map(|t| (t.serial, t.slot))).collect();
                busy.sort();
                let busy: Vec<usize> = busy.into_iter().map(|b| b.1).collect();
                if !job.pictures.is_empty() { if let Err(x) = e.open_eyes(eyes.as_deref(), &job.pictures) { println!("{} {x}", clock()); let _ = job.to.send(Event::Failed(x)); waiting.pop_front(); continue; } }
                let Some((slot, swapped)) = e.seat(&job.ids, &job.pictures, &busy) else { break };
                let (mut job, since) = waiting.pop_front().unwrap();
                e.set_cancel(job.cancel.clone());
                e.set_pictures(std::mem::take(&mut job.pictures));
                e.split_at(job.base);
                e.passing(job.passing(&tk));
                e.sources(sources.of(&tk, &job.ids));
                serial += 1;
                let l = &sh.lanes[slot];
                (l.prompt.store(job.ids.len(), SeqCst), l.read.store(e.tokens().len().min(job.ids.len()), SeqCst), l.written.store(0, SeqCst), l.doing.store(READS, SeqCst));
                reading.push(Prompt { rules: job.rules.take(), job, slot, cached: None, swapped, since, serial });
            }
            sh.reading.store(reading.len(), SeqCst);

            // who can go on; the oldest come first
            let mut busy: Vec<(u64, usize)> = reading.iter().map(|p| (p.serial, p.slot)).chain(talks.iter().map(|t| (t.serial, t.slot))).collect();
            busy.sort();
            let go = e.settle(&busy.iter().map(|b| b.1).collect::<Vec<_>>());

            for (_, i) in &busy { if !go.contains(i) { sh.lanes[*i].doing.store(WAITS, SeqCst); } }
            for t in talks.iter().filter(|t| go.contains(&t.slot)) { sh.lanes[t.slot].doing.store(WRITES, SeqCst); }
            for p in reading.iter().filter(|p| go.contains(&p.slot)) { sh.lanes[p.slot].doing.store(READS, SeqCst); }
            // a portion of the newest prompt
            if let Some(p) = reading.last_mut().filter(|p| go.contains(&p.slot)) {
                e.select(p.slot);
                let (t, had) = (Instant::now(), e.tokens().len());
                let (cached, _, done) = e.read(&p.job.ids, if talks.is_empty() { ALONE } else { PORTION });
                let from = if p.cached.is_none() { cached } else { had };
                p.cached.get_or_insert(cached);
                let now = e.tokens().len().min(p.job.ids.len());
                sh.lanes[p.slot].read.store(now, SeqCst);
                sh.did_read(if done { p.job.ids.len() } else { now }.saturating_sub(from), t.elapsed().as_secs_f64() * 1000.0);
                if done && !p.job.cancel.load(SeqCst) {
                    let p = reading.pop().unwrap();
                    e.begin(*p.job.ids.last().unwrap(), p.job.max, &p.job.sp);
                    talks.push(Talking { talk: Talk::new(p.job, &tk, p.cached.unwrap(), p.swapped, p.since.elapsed().as_secs_f64() * 1000.0), slot: p.slot, rules: p.rules, serial: p.serial, _d: Count::new(&sh.decoding) });
                    talks.last_mut().unwrap().talk.slot = Some(p.slot);
                    sh.lanes[p.slot].read.store(sh.lanes[p.slot].prompt.load(SeqCst), SeqCst);
                    sh.lanes[p.slot].doing.store(WRITES, SeqCst);
                    sh.reading.store(reading.len(), SeqCst);
                    // whoever is waiting is read before all others write on: the next prompt may share this one's beginning
                    if !waiting.is_empty() && talks.len() + reading.len() < e.slots() { pause.store(true, SeqCst); }
                }
            }

            // the answers
            let until = (!reading.is_empty()).then(|| Instant::now() + WRITING);
            let come = std::cell::RefCell::new(vec![]);
            let mut write: Vec<&mut Talking> = talks.iter_mut().filter(|t| go.contains(&t.slot)).collect();
            if !write.is_empty() {
                let (jobs, pause, come, sh, tk) = (&self.jobs, &pause, &come, &sh, &tk);
                let mut takers: Vec<_> = write.iter_mut().map(|t| {
                    let Talking { talk, rules, slot, .. } = &mut **t;
                    let f = move |id: u32| {
                        let go = talk.token(id, tk, sh);
                        if let Ok(j) = jobs.try_recv() { come.borrow_mut().push(j); pause.store(true, SeqCst); }
                        if until.is_some_and(|t| Instant::now() > t) { pause.store(true, SeqCst); }
                        go
                    };
                    (*slot, rules.as_mut(), f)
                }).collect();
                let mut pens: Vec<Pen> = takers.iter_mut().map(|(slot, rules, f)| Pen { slot: *slot, rules: rules.as_deref_mut(), f, over: false }).collect();
                e.write(&mut pens);
                let over: Vec<usize> = pens.iter().filter(|p| p.over).map(|p| p.slot).collect();
                drop(pens);
                drop(takers);
                let mut i = 0;
                while i < talks.len() {
                    // one that waits in RAM can be cancelled as well
                    if !over.contains(&talks[i].slot) && !talks[i].talk.job.cancel.load(SeqCst) { i += 1; continue; }
                    let t = talks.remove(i);
                    let told = e.finish(t.slot);
                    sh.vram_experts.store(e.vram_experts(), SeqCst);
                    drop(t._d);
                    sh.lanes[t.slot].doing.store(IDLE, SeqCst);
                    t.talk.end(told, t.rules.as_ref(), sh, e.all_experts() > 0);
                }
            }
            for j in come.into_inner() { waiting.push_back((j, Instant::now())); }
        }
    }
}
/// Tokens of a prompt read at once while answers are being written, and while none is.
const PORTION: usize = 2048;
const ALONE: usize = 16384;
/// How long the answers go on between two portions of a prompt.
const WRITING: Duration = Duration::from_millis(250);

impl Job {
    /// NemoChonk without thoughts: the empty thought that starts this answer is not part of the chat afterwards.
    fn passing(&self, tk: &Tokenizer) -> usize { if tk.family == Family::Tekken && self.ids.ends_with(&[tk.c.think, tk.c.think_end]) { 2 } else { 0 } }
}
/// An answer that is being written, as its reader sees it.
struct Talk { job: Job, a: Answer, muse: bool, slot: Option<usize>, cached: usize, swapped: bool, pictures: usize, read_ms: f64, n: usize, over: bool, first: Instant, thinking: bool, thought: usize, out: Vec<Piece>, wrote: Vec<u32>, said: (String, String, Vec<(String, String)>) }
impl Talk {
    fn new(mut job: Job, tk: &Tokenizer, cached: usize, swapped: bool, read_ms: f64) -> Talk {
        let (stops, tools, schemas) = (std::mem::take(&mut job.stops), std::mem::take(&mut job.tools), std::mem::take(&mut job.schemas));
        let a = match tk.family {
            Family::Qwen => Answer::qwen(&job.start, stops, job.one_call, tools, schemas, job.begun.contains(&tk.c.think) && !job.begun.contains(&tk.c.think_end)),
            Family::Muse => Answer::muse(&job.start, stops, job.one_call, tools, schemas, crate::muse::chat::within(&job.ids)),
            Family::DeepSeek => Answer::deepseek(&job.start, stops, job.one_call, tools, schemas, job.ids.last() == Some(&tk.c.think)),
            Family::Tekken => Answer::new(&job.start, stops, job.one_call, tools),
        };
        Talk { a, muse: tk.family == Family::Muse, slot: None, cached, swapped, pictures: job.seen, read_ms, n: 0, over: false, first: Instant::now(), thinking: within_thought(&job.ids, &job.begun, tk), thought: 0, out: vec![], wrote: std::mem::take(&mut job.begun), said: Default::default(), job }
    }
    /// Takes the next token. Whether the answer goes on.
    fn token(&mut self, id: u32, tk: &Tokenizer, sh: &Shared) -> bool {
        if self.n == 0 { self.first = Instant::now(); }
        self.n += 1;
        if let Some(s) = self.slot { sh.lanes[s].written.store(self.n, Relaxed); }
        if self.muse {} else if id == tk.c.think { self.thinking = true; } else if id == tk.c.think_end { self.thinking = false; } else if self.thinking { self.thought += 1; }
        sh.tokens.fetch_add(1, Relaxed);
        self.over = !self.a.token(id, tk.bytes(id), tk.is_special(id), &mut self.out);
        if id != tk.c.eos { self.wrote.push(id); }
        if self.muse { match self.out.last() { Some(Piece::Think(_)) => self.thinking = true, Some(_) => self.thinking = false, None => {} } if self.thinking { self.thought += 1; } } // it has no marks around its thoughts
        for p in &self.out { match p { Piece::Think(t) => self.said.0 += t, Piece::Text(t) => self.said.1 += t, Piece::Call { name, args } => self.said.2.push((name.clone(), args.clone())) } }
        for p in self.out.drain(..) { if self.job.to.send(Event::Piece(p)).is_err() { self.job.cancel.store(true, SeqCst); } }
        !self.over && !self.job.cancel.load(Relaxed)
    }
    /// The last pieces, the numbers, and a line for the window.
    fn end(mut self, told: Told, rules: Option<&Rules>, sh: &Shared, experts: bool) {
        let (n, job) = (self.n, &self.job);
        if !self.over { self.a.finish(&mut self.out); for p in self.out.drain(..) { let _ = job.to.send(Event::Piece(p)); } }
        if self.a.ended && job.start == prompt::Start::Text { sh.memory.write().unwrap().add(prompt::meaning(&self.said.0, &self.said.1, self.said.2.iter().map(|c| (c.0.as_str(), c.1.clone()))), self.wrote); }
        let finish = if !self.over { "length" } else if self.a.calls > 0 { "tool_calls" } else { "stop" };
        let r = Report { finish, prompt: job.ids.len(), cached: self.cached, written: n, thought: self.thought, drafted: told.guesses as usize, accepted: told.right as usize, read_ms: self.read_ms, write_ms: self.first.elapsed().as_secs_f64() * 1000.0 };
        *sh.last.lock().unwrap() = r.timings();
        sh.pp_tokens.fetch_add((r.prompt - r.cached) as u64, Relaxed);
        sh.pp_us.fetch_add((r.read_ms * 1000.0) as u64, Relaxed);
        sh.tg_tokens.fetch_add(r.written as u64, Relaxed); // together with their time, or a rate made of both would jump
        sh.tg_us.fetch_add((r.write_ms * 1000.0) as u64, Relaxed);
        sh.cached.fetch_add(r.cached as u64, Relaxed);
        sh.last_prompt.store((r.prompt - r.cached) as u64, Relaxed);
        sh.last_gen.store(r.written as u64, Relaxed);
        println!("{} {}read {} of {} tokens in {:.2} s{} | wrote {n} at {:.1} tok/s, {:.2} per pass{}{}{} | {}", clock(), self.slot.map_or(String::new(), |s| format!("[{s}] ")), r.prompt - r.cached, r.prompt, r.read_ms / 1000.0,
            if self.swapped { " (conversation restored)" } else { "" }, n.saturating_sub(1) as f64 / (r.write_ms / 1000.0).max(1e-9), n as f64 / told.passes.max(1) as f64,
            if experts { format!(", {:.0}% of experts in VRAM", 100.0 * (1.0 - told.cold as f64 / told.lookups.max(1) as f64)) } else { String::new() },
            if self.pictures > 0 { format!(" | {} picture(s)", self.pictures) } else { String::new() }, rules.map_or(String::new(), |r| format!(" | {}, {} tokens redrawn", r.label(), r.redrawn)), if job.cancel.load(SeqCst) { "cancelled" } else { finish });
        let _ = job.to.send(Event::Done(r));
    }
}

/// Whether the prompt ends within a thought. Some models have a line break after the mark, so what the chat code has begun counts as well.
fn within_thought(ids: &[u32], begun: &[u32], tk: &Tokenizer) -> bool {
    tk.family != Family::Muse && (ids.last() == Some(&tk.c.think) || begun.contains(&tk.c.think) && !begun.contains(&tk.c.think_end))
}

struct RequestState<'a> {
    job: Job,
    answer: Answer,
    seen: usize,
    swapped: bool,
    cached: usize,
    prepared: bool,
    reading: Option<Reading>,
    start: Instant,
    read_ms: f64,
    first: Option<Instant>,
    n: usize,
    thinking: bool,
    thought: usize,
    input: u32,
    over: bool,
    wrote: Vec<u32>,
    said: (String, String, Vec<(String, String)>),
    stats: Stats,
    running: Option<Count<'a>>,
    decoding: Option<Count<'a>>,
}

impl<'a> RequestState<'a> {
    fn start(mut job: Job, e: &mut dyn Engine, tk: &Tokenizer, eyes: Option<&std::path::Path>, sh: &'a Shared,
             sources: &mut crate::source::Sources) -> Option<Self> {
        let start = Instant::now();
        let running = Count::new(&sh.running);
        let seen = job.pictures.len();
        if seen > 0 {
            if let Err(x) = e.open_eyes(eyes, &job.pictures) { let _ = job.to.send(Event::Failed(x)); return None; }
        }
        e.set_cancel(job.cancel.clone());
        e.set_pictures(std::mem::take(&mut job.pictures));
        e.split_at(job.base);
        e.passing(job.passing(tk));
        let swapped = e.switch_to(&job.ids);
        let reading = e.parallel_slots().map(|engine| engine.begin(&job.ids));
        if reading.is_some() { job.max = job.max.min(e.max_ctx().saturating_sub(job.ids.len() - 1 + e.widest())); }
        let cached = reading.as_ref().map_or_else(|| std::thread::scope(|scope| {
            let work = scope.spawn(|| sources.of(tk, &job.ids));
            let cached = e.prepare(&job.ids).0;
            e.sources(work.join().unwrap_or_default());
            cached
        }), |p| p.cached);
        let (stops, tools, schemas) = (std::mem::take(&mut job.stops), std::mem::take(&mut job.tools), std::mem::take(&mut job.schemas));
        let answer = match tk.family {
            Family::Qwen => Answer::qwen(&job.start, stops, job.one_call, tools, schemas, job.begun.contains(&tk.c.think) && !job.begun.contains(&tk.c.think_end)),
            Family::DeepSeek => Answer::deepseek(&job.start, stops, job.one_call, tools, schemas, job.ids.last() == Some(&tk.c.think)),
            Family::Muse => Answer::muse(&job.start, stops, job.one_call, tools, schemas, crate::muse::chat::within(&job.ids)),
            Family::Tekken => Answer::new(&job.start, stops, job.one_call, tools),
        };
        let input = *job.ids.last().unwrap();
        let thinking = within_thought(&job.ids, &job.begun, tk);
        let wrote = std::mem::take(&mut job.begun);
        let mut r = Self {
            job, answer, seen, swapped, cached, prepared: reading.is_none(), reading, start, read_ms: 0.0, first: None,
            n: 0, thinking, thought: 0, input, over: false, wrote, said: Default::default(), stats: Stats::default(),
            running: Some(running), decoding: None,
        };
        if r.reading.is_none() { r.ready(sh); }
        Some(r)
    }
    fn ready(&mut self, sh: &'a Shared) {
        self.reading = None;
        self.read_ms = self.start.elapsed().as_secs_f64() * 1000.0;
        sh.did_read(self.job.ids.len().saturating_sub(self.cached), self.read_ms);
        self.decoding = Some(Count::new(&sh.decoding));
    }
    fn finished(&self) -> bool { self.over || self.n >= self.job.max || self.job.cancel.load(Relaxed) }
    fn add(&mut self, s: Stats) {
        self.stats.passes += s.passes;
        self.stats.guesses += s.guesses;
        self.stats.right += s.right;
        self.stats.cold += s.cold;
        self.stats.lookups += s.lookups;
    }
    fn lane<'b>(&'b mut self, slot: usize, tk: &'b Tokenizer, sh: &'b Shared) -> Lane<'b> {
        let Self { job, answer, first, n, thinking, thought, over, wrote, said, input, .. } = self;
        let to = &job.to;
        let cancel = &job.cancel;
        let next = *input;
        let remaining = job.max - *n;
        let mut out = vec![];
        Lane { slot, input: next, remaining, priority: job.priority, sp: &job.sp, rules: job.rules.as_mut(), emit: Box::new(move |id| {
            first.get_or_insert_with(Instant::now);
            *n += 1;
            *input = id;
            sh.tokens.fetch_add(1, Relaxed);
            *over = !answer.token(id, tk.bytes(id), tk.is_special(id), &mut out);
            if id != tk.c.eos { wrote.push(id); }
            // The token counter lives with the request, even if it is parked
            // and later resumes in a different slot. Muse uses message types.
            if tk.family == Family::Muse {
                if let Some(piece) = out.last() { *thinking = matches!(piece, Piece::Think(_)); }
                if *thinking { *thought += 1; }
            } else if id == tk.c.think { *thinking = true; }
            else if id == tk.c.think_end { *thinking = false; }
            else if *thinking { *thought += 1; }
            for p in out.drain(..) {
                match &p { Piece::Think(t) => said.0 += t, Piece::Text(t) => said.1 += t, Piece::Call { name, args } => said.2.push((name.clone(), args.clone())) }
                if to.send(Event::Piece(p)).is_err() { cancel.store(true, SeqCst); }
            }
            !*over && !cancel.load(Relaxed)
        }) }
    }
    fn finish(mut self, e: &dyn Engine, sh: &Shared) {
        let Self { job, mut answer, over, wrote, said, n, thought, cached, first, stats: s, read_ms, seen, swapped, .. } = self;
        if job.cancel.load(Relaxed) { return; }
        if !over {
            let mut out = vec![];
            answer.finish(&mut out);
            for p in out { let _ = job.to.send(Event::Piece(p)); }
        }
        if answer.ended && job.start == prompt::Start::Text {
            let key = prompt::meaning(&said.0, &said.1, said.2.iter().map(|c| (c.0.as_str(), c.1.clone())));
            sh.memory.write().unwrap().add(key, wrote);
        }
        let finish = if !over { "length" } else if answer.calls > 0 { "tool_calls" } else { "stop" };
        let r = Report { finish, prompt: job.ids.len(), cached, written: n, thought, drafted: s.guesses as usize, accepted: s.right as usize, read_ms, write_ms: first.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0) };
        *sh.last.lock().unwrap() = r.timings();
        sh.pp_tokens.fetch_add((r.prompt - r.cached) as u64, Relaxed);
        sh.pp_us.fetch_add((r.read_ms * 1000.0) as u64, Relaxed);
        sh.tg_tokens.fetch_add(r.written as u64, Relaxed); // together with their time, or a rate made of both would jump
        sh.tg_us.fetch_add((r.write_ms * 1000.0) as u64, Relaxed);
        sh.cached.fetch_add(r.cached as u64, Relaxed);
        sh.last_prompt.store((r.prompt - r.cached) as u64, Relaxed);
        sh.last_gen.store(r.written as u64, Relaxed);
        sh.vram_experts.store(e.vram_experts(), SeqCst);
        println!("{} read {} of {} tokens in {:.2} s{} | wrote {n} at {:.1} tok/s, {:.2} per pass{}{}{} | {}", clock(), r.prompt - cached, r.prompt, read_ms / 1000.0,
            if swapped { " (conversation restored)" } else { "" }, n.saturating_sub(1) as f64 / (r.write_ms / 1000.0).max(1e-9), n as f64 / (s.passes).max(1) as f64,
            if s.lookups == 0 || sh.parallel.load(Relaxed) > 1 { String::new() } else { format!(", {:.0}% of experts in VRAM", 100.0 * (1.0 - (s.cold) as f64 / (s.lookups).max(1) as f64)) },
            if seen > 0 { format!(" | {seen} picture(s)") } else { String::new() }, job.rules.as_ref().map_or(String::new(), |r| format!(" | {}, {} tokens redrawn", r.label(), r.redrawn)), finish);
        self.decoding.take();
        self.running.take();
        let _ = job.to.send(Event::Done(r));
    }
}

fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }
fn clock() -> String { let s = now() as u64; format!("{:02}:{:02}:{:02}Z", s / 3600 % 24, s / 60 % 60, s % 60) }

// ---------------------------------------------------------------- HTTP
pub struct Request { pub method: String, pub path: String, pub origin: Option<String>, pub host: String, pub keep: bool, pub body: Vec<u8> }

fn line(r: &mut impl BufRead, left: &mut usize) -> std::io::Result<String> {
    let mut b = vec![];
    r.by_ref().take(*left as u64).read_until(b'\n', &mut b)?;
    *left -= b.len();
    if !b.ends_with(b"\n") { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
    Ok(String::from_utf8_lossy(&b).trim_end().to_string())
}
/// Ok(Err(..)): a request that deserves an error answer.
pub fn read_request(r: &mut BufReader<TcpStream>) -> std::io::Result<Result<Request, (u16, &'static str)>> {
    let mut left = 64 << 10;
    let first = line(r, &mut left)?;
    let mut w = first.split(' ');
    let (method, path) = (w.next().unwrap_or("").to_string(), w.next().unwrap_or("").split('?').next().unwrap_or("").to_string());
    let mut q = Request { method, path, origin: None, host: String::new(), keep: !first.ends_with("HTTP/1.0"), body: vec![] };
    let (mut len, mut go_on) = (0usize, false);
    loop {
        let l = line(r, &mut left)?;
        if l.is_empty() { break; }
        let Some((k, v)) = l.split_once(':') else { return Ok(Err((400, "bad header"))) };
        let v = v.trim();
        match k.to_ascii_lowercase().as_str() {
            "content-length" => match v.parse() { Ok(n) => len = n, Err(_) => return Ok(Err((400, "bad Content-Length"))) },
            "transfer-encoding" => return Ok(Err((411, "send the body with a Content-Length"))),
            "connection" => if v.eq_ignore_ascii_case("close") { q.keep = false; },
            "expect" => go_on = true,
            "origin" => q.origin = Some(v.into()),
            "host" => q.host = v.into(),
            _ => {}
        }
    }
    if len > MAX_BODY { return Ok(Err((413, "the request is too large"))); }
    if go_on && len > 0 { r.get_mut().write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?; }
    r.by_ref().take(len as u64).read_to_end(&mut q.body)?;
    if q.body.len() < len { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
    Ok(Ok(q))
}
/// A host without scheme and port, in small letters.
fn bare(s: &str) -> String {
    let h = s.strip_prefix("http://").or(s.strip_prefix("https://")).unwrap_or(s);
    (if h.starts_with('[') { h.split_inclusive(']').next().unwrap_or("") } else { h.split(':').next().unwrap_or("") }).to_ascii_lowercase()
}
/// A web page must not reach the engine through the browser of this PC. Its requests carry its own Origin, except when it reads from
/// a name that is its own and was pointed at 127.0.0.1 afterwards (DNS rebinding): only the Host header gives that away, and every
/// connection comes from this PC. So names have to be known. An address is no such name, so it may stand in Host: a proxy on this PC,
/// such as llama-swap, passes on what its client called. `hosts`: names the user trusts (--hosts), for both headers.
fn welcome(host: &str, origin: Option<&str>, hosts: &[String], https_host: Option<&str>) -> Result<(), String> {
    let known = |h: &str| matches!(h, "127.0.0.1" | "localhost" | "[::1]") || hosts.iter().any(|x| x == h);
    let address = |h: &str| h.parse::<std::net::Ipv4Addr>().is_ok() || h.strip_prefix('[').and_then(|h| h.strip_suffix(']')).is_some_and(|h| h.parse::<std::net::Ipv6Addr>().is_ok());
    let h = bare(host);
    // Tailscale Serve forwards the original host. Only add the matching HTTPS
    // origin for requests to that name. Explicit --hosts entries keep their scope.
    let https = https_host.filter(|n| host.eq_ignore_ascii_case(n) || host.eq_ignore_ascii_case(&format!("{n}:443")));
    let who = if !known(&h) && !address(&h) && https.is_none() { h } else {
        match origin {
            Some(o) if !known(&bare(o)) && !https.is_some_and(|n| o.eq_ignore_ascii_case(&format!("https://{n}"))) => bare(o),
            _ => return Ok(()),
        }
    };
    Err(format!("only programs on this PC may use this server; if '{who}' is a proxy of yours, start Pyroclast with --hosts {who}"))
}
pub fn reason(code: u16) -> &'static str { match code { 200 => "OK", 204 => "No Content", 400 => "Bad Request", 403 => "Forbidden", 404 => "Not Found", 405 => "Method Not Allowed", 411 => "Length Required", 413 => "Content Too Large", 503 => "Service Unavailable", _ => "Error" } }
fn cors(q: Option<&Request>) -> String {
    q.and_then(|q| q.origin.as_ref()).map_or(String::new(), |o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"))
}
fn reply(s: &mut TcpStream, q: Option<&Request>, code: u16, body: &str) -> std::io::Result<()> {
    let keep = q.is_some_and(|q| q.keep);
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}Connection: {}\r\n\r\n{body}", reason(code), body.len(), cors(q), if keep { "keep-alive" } else { "close" }).as_bytes())
}
fn fail(kind: &str, msg: &str) -> String { format!("{{\"error\":{{\"message\":{},\"type\":{},\"code\":null,\"param\":null}}}}", q(msg), q(kind)) }

/// Has the other side closed the connection?
pub fn gone(s: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    if s.set_nonblocking(true).is_err() { return true; }
    let r = s.peek(&mut b);
    let back = s.set_nonblocking(false);
    back.is_err() || match r { Ok(n) => n == 0, Err(e) => e.kind() != std::io::ErrorKind::WouldBlock }
}

fn serve(mut s: TcpStream, sh: &Shared, jobs: &Sender<Job>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(120)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        let rq = match read_request(&mut r)? { Ok(q) => q, Err((code, why)) => return reply(&mut s, None, code, &fail("invalid_request_error", why)) };
        if let Err(why) = welcome(&rq.host, rq.origin.as_deref(), &sh.hosts, sh.https_host.as_deref()) { return reply(&mut s, None, 403, &fail("forbidden", &why)); }
        let path = rq.path.strip_prefix("/v1").unwrap_or(&rq.path);
        match (rq.method.as_str(), path) {
            ("OPTIONS", _) => reply(&mut s, Some(&rq), 204, "")?,
            ("GET", "/health") => {
                // llama.cpp contract: 503 with an error body while the model loads, so llama-swap keeps polling instead of
                // calling it ready at once. Progress is not reported: set healthCheckTimeout in llama-swap for slow loads.
                // The rest is the same either way, so that a launcher can tell a loading Pyroclast from another program.
                // `arch` and `shim` are what opencode's engine-switch plugin and engines\nemochonk.ps1 look for
                let (code, status, ctx) = sh.ready.get().map_or((503, "\"loading\",\"message\":\"loading model\",\"error\":{\"message\":\"Loading model\",\"type\":\"server_error\"}", 0), |x| (200, "\"ok\"", x.1));
                let (name, arch) = model(sh);
                let b = format!("{{\"status\":{status},\"engine\":\"pyroclast\",\"version\":\"{}\",\"model\":\"{name}\",\"arch\":\"{arch}\",\"shim\":\"{arch}-tools\",\"tools\":true,\"vision\":{},\"max_ctx\":{ctx},\"vram_experts\":{},\"total_experts\":{}}}", crate::VERSION, sh.sees.load(SeqCst), sh.vram_experts.load(SeqCst), sh.all_experts.load(SeqCst));
                reply(&mut s, Some(&rq), code, &b)?
            }
            ("GET", "/stats") => {
                let r = *sh.read.lock().unwrap();
                let b = format!("{{\"active\":{},\"decoding\":{},\"running\":{},\"prefill_batches\":{},\"decode_batches\":{},\"interleaved\":{},\"prompt_yields\":{},\"prompt_spills\":{},\"preemptions\":{},\"paused\":{},\"kv_capacity_tokens\":{},\"kv_reserved_tokens\":{},\"kv_blocked\":{},\"kv_bytes\":{},\"kv_saved_bytes\":{},\"slots\":{},\"queued\":{},\"agents\":[{}],\"read\":[{},{:.1}],\"tokens_total\":{},\"last\":{},\"now\":{:.3}}}", sh.active.load(SeqCst), sh.decoding.load(SeqCst), sh.processing(), sh.batches.load(Relaxed), sh.decode_batches.load(Relaxed), sh.interleaved.load(Relaxed), sh.prompt_yields.load(Relaxed), sh.prompt_spills.load(Relaxed), sh.preemptions.load(Relaxed), sh.paused.load(SeqCst), sh.kv_budget.load(Relaxed), sh.kv_reserved.load(Relaxed), sh.kv_blocked.load(Relaxed), sh.kv_bytes.load(Relaxed), sh.kv_saved.load(Relaxed), sh.capacity(), sh.queued(), sh.agents(), r.0, r.1, sh.tokens.load(SeqCst), sh.last.lock().unwrap(), now());
                reply(&mut s, Some(&rq), 200, &b)?
            }
            ("GET", "/status") => {
                // Strata-shaped liveness+activity for watchers like the hub tracker: busy/phase plus the last request sizes.
                let (act, dec) = (sh.active.load(SeqCst), sh.decoding.load(SeqCst));
                let phase = if dec > 0 { "decode" } else if act > 0 { "prefill" } else { "idle" };
                let b = format!("{{\"busy\":{},\"queued\":{},\"running\":{},\"slots\":{},\"phase\":\"{phase}\",\"prompt_tokens\":{},\"generated\":{},\"model\":\"{}\"}}",
                    act > 0, act.saturating_sub(sh.processing()), sh.processing(), sh.capacity(), sh.last_prompt.load(SeqCst), sh.last_gen.load(SeqCst), model(sh).0);
                reply(&mut s, Some(&rq), 200, &b)?
            }
            ("GET", "/metrics") => {
                // Prometheus text under the llama.cpp counter names: the hub tracker turns deltas into pp/tg rates.
                let (pp_t, pp_us, tg_us, ca, tk, running) = (sh.pp_tokens.load(SeqCst), sh.pp_us.load(SeqCst), sh.tg_us.load(SeqCst), sh.cached.load(SeqCst), sh.tg_tokens.load(SeqCst), sh.processing());
                let queued = sh.active.load(SeqCst).saturating_sub(running);
                let b = format!("# HELP llamacpp:prompt_tokens_total Prompt tokens processed.\n# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total {pp_t}\n# HELP llamacpp:prompt_seconds_total Seconds spent processing prompts.\n# TYPE llamacpp:prompt_seconds_total counter\nllamacpp:prompt_seconds_total {:.3}\n# HELP llamacpp:tokens_predicted_total Tokens generated.\n# TYPE llamacpp:tokens_predicted_total counter\nllamacpp:tokens_predicted_total {tk}\n# HELP llamacpp:tokens_predicted_seconds_total Seconds spent generating.\n# TYPE llamacpp:tokens_predicted_seconds_total counter\nllamacpp:tokens_predicted_seconds_total {:.3}\n# HELP llamacpp:prompt_tokens_cached_total Prompt tokens served from cache.\n# TYPE llamacpp:prompt_tokens_cached_total counter\nllamacpp:prompt_tokens_cached_total {ca}\n# HELP llamacpp:requests_processing Requests in flight.\n# TYPE llamacpp:requests_processing gauge\nllamacpp:requests_processing {running}\n# HELP llamacpp:requests_deferred Requests waiting for a slot.\n# TYPE llamacpp:requests_deferred gauge\nllamacpp:requests_deferred {queued}\n", pp_us as f64 / 1e6, tg_us as f64 / 1e6);
                let keep = rq.keep;
                s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{b}", b.len(), if keep { "keep-alive" } else { "close" }).as_bytes())?
            }
            ("GET", "/models") => {
                reply(&mut s, Some(&rq), 200, &format!("{{\"object\":\"list\",\"data\":[{}]}}", model_details(sh)))?
            }
            ("GET", p) if p.strip_prefix("/models/").is_some_and(|id| id == model(sh).0) => reply(&mut s, Some(&rq), 200, &model_details(sh))?,
            ("GET", "/context") => {
                let ctx = sh.ready.get().map_or(0, |x| x.1);
                reply(&mut s, Some(&rq), 200, &format!("{{\"model\":{},\"n_ctx\":{ctx},\"context_length\":{ctx}}}", q(model(sh).0)))?
            }
            ("GET", "/props") => {
                let ctx = sh.ready.get().map_or(0, |x| x.1);
                reply(&mut s, Some(&rq), 200, &format!("{{\"model_path\":\"{}\",\"total_slots\":{},\"default_generation_settings\":{{\"n_ctx\":{ctx}}},\"modalities\":{{\"vision\":{},\"audio\":false}}}}", model(sh).0, sh.capacity(), sh.sees.load(SeqCst)))?
            }
            ("POST", "/chat/completions") => match chat(&mut s, &rq, sh, jobs, false)? { true => {} false => return Ok(()) },
            ("POST", "/responses") => match chat(&mut s, &rq, sh, jobs, true)? { true => {} false => return Ok(()) },
            (_, "/health" | "/stats" | "/status" | "/metrics" | "/models" | "/context" | "/props" | "/chat/completions" | "/responses") => reply(&mut s, Some(&rq), 405, &fail("invalid_request_error", "wrong method"))?,
            _ => reply(&mut s, Some(&rq), 404, &fail("not_found", "not found"))?,
        }
        if !rq.keep { return Ok(()); }
    }
}

fn number(b: &J, key: &str, d: f64, min: f64, max: f64) -> Result<f64, String> {
    let Some(v) = b.get(key) else { return Ok(d) };
    v.num().filter(|x| (min..=max).contains(x)).ok_or_else(|| format!("'{key}' must be a number from {min} to {max}"))
}

/// The JSON the answer has to be: None = free text, Some(None) = any object, Some(schema).
fn form(b: &J) -> Result<Option<Option<J>>, String> {
    if b.get("grammar").is_some() { return Err("'grammar' is not supported: use response_format with a json_schema".into()); }
    let Some(f) = b.get("response_format") else { return Ok(b.get("json_schema").map(|s| Some(s.clone()))) };
    match f.get("type").and_then(|t| t.str()) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(f.get("schema").cloned())),
        Some("json_schema") => f.get("json_schema").and_then(|s| s.get("schema")).or(f.get("schema")).map(|s| Some(Some(s.clone()))).ok_or_else(|| "response_format has no json_schema.schema".into()),
        t => Err(format!("response_format '{}' is unknown: use text, json_object or json_schema", t.unwrap_or(""))),
    }
}

type Plan = (prompt::Prompt, Sampling, Vec<String>, usize, Option<Rules>);
fn plan(b: &J, tk: &Arc<Tokenizer>, ctx: usize, sh: &Shared) -> Result<Plan, (&'static str, String)> {
    let bad = |e: String| ("invalid_request_error", e);
    if b.get("n").and_then(|n| n.num()).is_some_and(|n| n != 1.0) { return Err(bad("only n = 1 is supported".into())); }
    let form = form(b).map_err(bad)?;
    // `repeat_penalty` is llama.cpp's name and looks back 64 tokens, `repetition_penalty` is vLLM's and looks at everything
    let all = b.get("repeat_penalty").is_none() && b.get("repetition_penalty").is_some();
    let back = number(b, "repeat_last_n", if all { -1.0 } else { 64.0 }, -1.0, 1e9).map_err(bad)?;
    let penalty = Penalty {
        repeat: if back == 0.0 { 1.0 } else { number(b, if all { "repetition_penalty" } else { "repeat_penalty" }, 1.0, 0.1, 10.0).map_err(bad)? as f32 },
        window: if back < 1.0 { 1 << 16 } else { (back as usize).min(1 << 16) },
        frequency: number(b, "frequency_penalty", 0.0, -2.0, 2.0).map_err(bad)? as f32, presence: number(b, "presence_penalty", 0.0, -2.0, 2.0).map_err(bad)? as f32,
    };
    let fresh = now().to_bits() ^ 0x5DEE_CE66_D1CE_4E5B;
    // what the makers of the model recommend
    let (temp, top_p, min_p, top_k) = match tk.family { Family::Qwen => (1.0, 0.95, 0.0, 20.0), Family::Muse => (1.0, 0.95, 0.0, 64.0), Family::DeepSeek => (1.0, 1.0, 0.0, 0.0), Family::Tekken => (0.7, 0.95, 0.005, 0.0) };
    let sp = Sampling {
        temp: number(b, "temperature", temp, 0.0, 10.0).map_err(bad)? as f32, top_p: number(b, "top_p", top_p, 0.0, 1.0).map_err(bad)?.max(1e-6) as f32,
        min_p: number(b, "min_p", min_p, 0.0, 1.0).map_err(bad)? as f32, top_k: number(b, "top_k", top_k, -1.0, 1e9).map_err(bad)?.max(0.0) as i32,
        seed: b.get("seed").and_then(|s| s.num()).map_or(fresh, |s| s as i64 as u64), penalty,
    };
    let stops: Vec<String> = match b.get("stop") { Some(J::Str(s)) => vec![s.clone()], Some(J::Arr(a)) => a.iter().filter_map(|s| s.str()).map(|s| s.to_string()).collect(), _ => vec![] };
    let look = |url: &str| sh.album.get(Kind::for_model(tk.family), url);
    // The engine needs the write lock to finish a turn. Never hold the
    // read lock while tokenizing another client's history or opening images.
    let p = {
        let memory = sh.memory.read().unwrap().clone();
        prompt::build(b, tk, &memory, if sh.sees.load(SeqCst) { Some(&look) } else { None }).map_err(bad)?
    };
    let rules = match form {
        form if tk.family == Family::Muse && (form.is_some() && p.start == prompt::Start::Text || p.start == prompt::Start::ToolName) => {
            let within = crate::muse::chat::within(&p.ids);
            if within && b.get("messages").and_then(|m| m.arr().last()).is_some_and(|m| m.get("role").and_then(|r| r.str()) == Some("assistant")) { return Err(bad("response_format cannot be combined with an answer that is already begun".into())); }
            let words = sh.words.get_or_init(|| Arc::new(Words::new(tk.clone()))).clone();
            let form = form.filter(|_| p.start == prompt::Start::Text);
            Some(Rules::muse(form.as_ref().map(|s| s.as_ref()), words, &p.tools, within).map_err(|e| bad(format!("response_format: {e}")))?)
        }
        // an answer that has to be a tool call is no JSON answer
        Some(schema) if p.start == prompt::Start::Text => {
            if b.get("messages").and_then(|m| m.arr().last()).is_some_and(|m| m.get("role").and_then(|r| r.str()) == Some("assistant")) { return Err(bad("response_format cannot be combined with an answer that is already begun".into())); }
            let words = sh.words.get_or_init(|| Arc::new(Words::new(tk.clone()))).clone();
            let over = p.begun.contains(&tk.c.think_end);
            Some(Rules::new(schema.as_ref(), words, !over && !p.ids.ends_with(&[tk.c.think, tk.c.think_end]), !p.tools.is_empty()).map_err(|e| bad(format!("response_format: {e}")))?)
        }
        // Prior tool results can elicit another call even with the schemas
        // hidden. DeepSeek spells the opening tag with '<' and DSML, so
        // forbid its control token, leaving ordinary '<' available for code.
        // DeepSeek has no single call opener and sets c.calls to PAD.
        None if b.get("tool_choice").and_then(J::str) == Some("none") => match tk.family {
            Family::DeepSeek => Some(Rules::no_calls(crate::tok::deepseek::DSML)),
            Family::Tekken | Family::Qwen => Some(Rules::no_calls(tk.c.calls)),
            Family::Muse => None,
        },
        _ => None,
    };
    // llama.cpp's names and meaning: 0 = no thoughts, -1 = no limit
    let budget = match b.get("reasoning_budget_tokens").or(b.get("thinking_budget_tokens")) {
        None => None,
        Some(v) => match v.num().filter(|n| n.fract() == 0.0 && *n >= -1.0) { Some(n) => (n >= 0.0).then_some(n as usize), None => return Err(bad("'reasoning_budget_tokens' must be a whole number, or -1 for no limit".into())) },
    };
    let rules = match (rules, budget) {
        (r, Some(_)) if tk.family == Family::Muse => r, // it has chosen the model's reasoning strength (muse/chat.rs)
        (rules, Some(n)) => Some(rules.unwrap_or_else(Rules::text).budget(n, tk.c.think, tk.c.think_end)),
        (r, None) => r,
    };
    let rules = rules.map(|r| if within_thought(&p.ids, &p.begun, tk) { r.thinking() } else { r });
    // room for at least a short answer; the wording is the one clients know from llama.cpp
    if p.ids.len() + 64 > ctx { return Err(("exceed_context_size_error", format!("request ({} tokens) exceeds the available context size ({ctx} tokens), try increasing it", p.ids.len()))); }
    let max = match b.get("max_completion_tokens").or(b.get("max_tokens")) { None => usize::MAX, Some(v) => v.num().filter(|&n| n >= 1.0).ok_or_else(|| bad("'max_tokens' must be at least 1".into()))? as usize };
    Ok((p, sp, stops.into_iter().filter(|s| !s.is_empty()).collect(), max, rules))
}

/// Returns whether the connection can be used again.
fn chat(s: &mut TcpStream, rq: &Request, sh: &Shared, jobs: &Sender<Job>, responses: bool) -> std::io::Result<bool> {
    let _active = Count::new(&sh.active);
    let b = match std::str::from_utf8(&rq.body).map_err(|e| e.to_string()).and_then(J::parse) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &format!("bad JSON: {e}")))?; return Ok(rq.keep); } };
    let b = if !responses { b } else { match crate::responses::to_chat(&b) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &e))?; return Ok(rq.keep); } } };
    let (tk, ctx) = loop {
        if let Some(x) = sh.ready.get() { break x; }
        if gone(s) { return Ok(false); }
        std::thread::sleep(Duration::from_millis(100));
    };
    let (p, sp, stops, max, rules) = match plan(&b, tk, *ctx, sh) { Ok(x) => x, Err((kind, e)) => { reply(s, Some(rq), 400, &fail(kind, &e))?; return Ok(rq.keep); } };
    let id = format!("chatcmpl-pyro{:x}-{}", now() as u64, sh.serial.fetch_add(1, SeqCst));
    let made = now() as u64;
    let model = b.get("model").and_then(|m| m.str()).unwrap_or(model(sh).0).to_string();
    let one_call = b.get("parallel_tool_calls") == Some(&J::Bool(false));
    let cancel = Arc::new(AtomicBool::new(false));
    let (to, events) = channel();
    let stream = b.get("stream").is_some_and(|x| x.is_true());
    let priority = match number(&b, "priority", 0.0, -100.0, 100.0) {
        Ok(v) if v.fract() == 0.0 => v as i32,
        _ => { reply(s, Some(rq), 400, &fail("invalid_request_error", "priority must be an integer from -100 to 100"))?; return Ok(rq.keep); }
    };
    if jobs.send(Job { priority, seen: p.pictures.len(), begun: p.begun, schemas: p.schemas, ids: p.ids, base: p.base, start: p.start, stops, one_call, tools: p.tools, max, sp, rules, pictures: p.pictures, to, cancel: cancel.clone() }).is_err() { reply(s, Some(rq), 500, &fail("engine_error", "the engine has stopped"))?; return Ok(false); }
    let r = if responses { answer(s, rq, &events, &mut crate::responses::Writer::new(stream, id.rsplit("pyro").next().unwrap_or(&id), made, &model)) }
        else if stream { streamed(s, rq, &b, &events, &id, made, &model) } else { whole(s, rq, &events, &id, made, &model) };
    if !matches!(r, Ok(Some(_))) { cancel.store(true, SeqCst); } // the client left or cannot be written to
    r.map(|k| k.unwrap_or(false))
}

// A queued request, a long prompt or a buffered tool call can leave a stream
// silent for minutes. SSE comments keep the connection alive without a delta.
const SSE_KEEPALIVE: Duration = Duration::from_secs(15);
struct EventWait {
    checked: Instant,
    last_write: Option<Instant>, // None for a single JSON reply
}
impl EventWait {
    fn new(stream: bool) -> Self {
        let now = Instant::now();
        Self { checked: now, last_write: stream.then_some(now) }
    }
    fn write(&mut self, s: &mut impl Write, bytes: &[u8]) -> std::io::Result<()> {
        let Some(last) = &mut self.last_write else { return Ok(()) };
        if !bytes.is_empty() {
            s.write_all(bytes)?;
            *last = Instant::now();
        }
        Ok(())
    }
    fn keepalive(&mut self, s: &mut impl Write) -> std::io::Result<()> {
        if self.last_write.is_some_and(|t| t.elapsed() >= SSE_KEEPALIVE) {
            self.write(s, b": keepalive\n\n")?;
        }
        Ok(())
    }
    /// The next event, or None if the client went away or the engine died.
    fn next(&mut self, s: &mut TcpStream, ev: &Receiver<Event>) -> std::io::Result<Option<Event>> {
        let poll = Duration::from_millis(250);
        loop {
            if self.checked.elapsed() >= poll {
                self.checked = Instant::now();
                if gone(s) { return Ok(None); }
            }
            match ev.recv_timeout(poll) {
                Ok(e) => return Ok(Some(e)),
                Err(RecvTimeoutError::Timeout) => self.keepalive(s)?,
                Err(RecvTimeoutError::Disconnected) => return Ok(None),
            }
        }
    }
}
fn call_json(index: Option<usize>, id: &str, n: usize, name: &str, args: &str) -> String {
    let tail = id.rsplit("pyro").next().unwrap_or(id);
    format!("{{{}\"id\":\"call_{tail}-{n}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}", index.map_or(String::new(), |i| format!("\"index\":{i},")), q(name), q(args))
}

fn streamed(s: &mut TcpStream, rq: &Request, b: &J, ev: &Receiver<Event>, id: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n", cors(Some(rq))).as_bytes())?;
    let head = format!("{{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{made},\"model\":{}", q(model));
    let chunk = |delta: &str, finish: &str, more: &str| format!("data: {head},\"choices\":[{{\"index\":0,\"delta\":{delta},\"finish_reason\":{finish}}}]{more}}}\n\n");
    s.write_all(chunk("{\"role\":\"assistant\",\"content\":\"\"}", "null", "").as_bytes())?;
    let (mut wait, mut n) = (EventWait::new(true), 0);
    loop {
        let Some(mut e) = wait.next(s, ev)? else { return Ok(None) };
        // everything that is already there goes out in one write
        let mut o = String::new();
        loop {
            match e {
                Event::Piece(Piece::Think(t)) => o += &chunk(&format!("{{\"reasoning_content\":{}}}", q(&t)), "null", ""),
                Event::Piece(Piece::Text(t)) => o += &chunk(&format!("{{\"content\":{}}}", q(&t)), "null", ""),
                Event::Piece(Piece::Call { name, args }) => { o += &chunk(&format!("{{\"tool_calls\":[{}]}}", call_json(Some(n), id, n, &name, &args)), "null", ""); n += 1; }
                Event::Failed(x) => { s.write_all(format!("{o}data: {}\n\n", fail("engine_error", &x)).as_bytes())?; return Ok(Some(false)); }
                Event::Done(r) => {
                    o += &chunk("{}", &q(r.finish), &format!(",\"timings\":{}", r.timings()));
                    if b.get("stream_options").and_then(|x| x.get("include_usage")).is_some_and(|x| x.is_true()) { o += &format!("data: {head},\"choices\":[],\"usage\":{}}}\n\n", r.usage()); }
                    o += "data: [DONE]\n\n";
                    s.write_all(o.as_bytes())?;
                    return Ok(Some(false));
                }
            }
            match ev.try_recv() { Ok(x) => e = x, Err(_) => break }
        }
        wait.write(s, o.as_bytes())?;
    }
}

/// The answer to a Responses API request, streamed or whole.
fn answer(s: &mut TcpStream, rq: &Request, ev: &Receiver<Event>, w: &mut crate::responses::Writer) -> std::io::Result<Option<bool>> {
    if w.stream { s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n{}Connection: close\r\n\r\n{}", cors(Some(rq)), w.start()).as_bytes())?; }
    let mut wait = EventWait::new(w.stream);
    loop {
        let Some(mut e) = wait.next(s, ev)? else { return Ok(None) };
        let mut o = String::new();
        loop {
            match e {
                Event::Piece(p) => o += &w.piece(p),
                Event::Failed(x) if w.stream => { s.write_all((o + &w.failed(&x)).as_bytes())?; return Ok(Some(false)); }
                Event::Failed(x) => { reply(s, Some(rq), 500, &fail("engine_error", &x))?; return Ok(Some(rq.keep)); }
                Event::Done(r) => {
                    let end = w.finish(r.finish, r.prompt, r.cached, r.written, r.thought);
                    if w.stream { s.write_all((o + &end).as_bytes())?; return Ok(Some(false)); }
                    reply(s, Some(rq), 200, &end)?;
                    return Ok(Some(rq.keep));
                }
            }
            match ev.try_recv() { Ok(x) => e = x, Err(_) => break }
        }
        wait.write(s, o.as_bytes())?;
    }
}

fn whole(s: &mut TcpStream, rq: &Request, ev: &Receiver<Event>, id: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    let (mut think, mut text, mut calls) = (String::new(), String::new(), vec![]);
    let mut wait = EventWait::new(false);
    loop {
        match wait.next(s, ev)? {
            None => return Ok(None),
            Some(Event::Piece(Piece::Think(t))) => think += &t,
            Some(Event::Piece(Piece::Text(t))) => text += &t,
            Some(Event::Piece(Piece::Call { name, args })) => calls.push(call_json(None, id, calls.len(), &name, &args)),
            Some(Event::Failed(x)) => { reply(s, Some(rq), 500, &fail("engine_error", &x))?; return Ok(Some(rq.keep)); }
            Some(Event::Done(r)) => {
                let mut m = format!("{{\"role\":\"assistant\",\"content\":{}", if text.is_empty() && !calls.is_empty() { "null".into() } else { q(&text) });
                if !think.is_empty() { m += &format!(",\"reasoning_content\":{}", q(&think)); }
                if !calls.is_empty() { m += &format!(",\"tool_calls\":[{}]", calls.join(",")); }
                reply(s, Some(rq), 200, &format!("{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{made},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{m}}},\"finish_reason\":\"{}\"}}],\"usage\":{},\"timings\":{}}}", q(model), r.finish, r.usage(), r.timings()))?;
                return Ok(Some(rq.keep));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{welcome, EventWait, Report, SSE_KEEPALIVE};
    use std::time::Instant;

    #[test]
    fn keepalives_repeat_only_during_stream_silence() {
        let mut out = vec![];
        let mut wait = EventWait::new(true);
        wait.keepalive(&mut out).unwrap();
        assert!(out.is_empty());
        for _ in 0..2 {
            wait.last_write = Some(Instant::now() - SSE_KEEPALIVE);
            wait.write(&mut out, b"").unwrap();
            wait.keepalive(&mut out).unwrap();
            wait.keepalive(&mut out).unwrap();
        }
        assert_eq!(out, b": keepalive\n\n: keepalive\n\n");
        wait.last_write = Some(Instant::now() - SSE_KEEPALIVE);
        wait.write(&mut out, b"data: {}\n\n").unwrap();
        wait.keepalive(&mut out).unwrap();
        assert!(out.ends_with(b"data: {}\n\n"));
    }

    #[test]
    fn no_keepalive_before_a_nonstreaming_reply() {
        let mut wait = EventWait::new(false);
        let mut out = vec![];
        wait.checked = Instant::now() - SSE_KEEPALIVE;
        wait.write(&mut out, b"").unwrap();
        wait.keepalive(&mut out).unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn failed_keepalive_propagates_the_write_error() {
        let mut wait = EventWait::new(true);
        wait.last_write = Some(Instant::now() - SSE_KEEPALIVE);
        let mut full: &mut [u8] = &mut [];
        assert_eq!(wait.keepalive(&mut full).unwrap_err().kind(), std::io::ErrorKind::WriteZero);
    }

    #[test]
    fn timings_carries_draft_tokens() {
        let r = Report { finish: "stop", prompt: 100, cached: 40, written: 30, thought: 0, drafted: 12, accepted: 7, read_ms: 50.0, write_ms: 200.0 };
        let t = r.timings();
        assert!(t.contains("\"draft_n\":12"), "{t}");
        assert!(t.contains("\"draft_n_accepted\":7"), "{t}");
        assert!(t.contains("\"predicted_per_second\""), "{t}");
    }

    #[test]
    fn tailscale_https_origin() {
        let ok = |host, origin| welcome(host, origin, &[], Some("node.example")).is_ok();
        assert!(ok("NODE.example", None));
        assert!(ok("node.example:443", Some("https://node.example")));
        assert!(!ok("node.example", Some("http://node.example")));
        assert!(!ok("node.example:8080", None));
        assert!(!ok("node.example", Some("https://unrelated.example")));
        assert!(!ok("localhost", Some("https://node.example")));
        assert!(!ok("node.example.other", None));
    }

    #[test]
    fn only_this_pc_and_trusted_names() {
        let mine = ["llm.lan".to_string()];
        let ok = |h: &str, o: Option<&str>| welcome(h, o, &mine, None).is_ok();
        for h in ["127.0.0.1:8083", "localhost", "LOCALHOST:8083", "[::1]:8083", "192.168.1.5:8080", "[fe80::1]:8080", "llm.lan:8080"] { assert!(ok(h, None), "{h}"); }
        for h in ["", "evil.example:8083", "127.0.0.1.evil.example", "localhost.evil.example", "1.2.3", "[evil]", "x.llm.lan"] { assert!(!ok(h, None), "{h}"); }
        for o in ["http://localhost:3000", "http://127.0.0.1", "https://llm.lan"] { assert!(ok("127.0.0.1:8083", Some(o)), "{o}"); }
        for o in ["https://evil.example", "null", "http://192.168.1.5:8080", "http://6.6.6.6"] { assert!(!ok("127.0.0.1:8083", Some(o)), "{o}"); }
        assert!(welcome("llm.lan", None, &[], None).is_err());
    }
}
