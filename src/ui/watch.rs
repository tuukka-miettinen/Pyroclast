// Watches the engine on our port, whoever started it: /health and /stats a few times per second while a
// page is open, now and then otherwise. The last speeds of every model are kept in logs/speeds.json.
use super::keeper::{self, Phase};
use super::insight::{self, Facts, Log};
use super::sensors::{self, Now, Sensors};
use super::Ui;
use crate::json::{q, J};
use std::collections::{HashMap, VecDeque};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::{Duration, Instant, SystemTime};

const GIB: f64 = (1u64 << 30) as f64;

/// GET on this PC. None if nobody answers in time.
pub fn ask(port: u16, path: &str) -> Option<String> {
    let mut s = connect(port)?;
    s.set_read_timeout(Some(Duration::from_secs(3))).ok()?;
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut b = vec![];
    let _ = s.take(1 << 20).read_to_end(&mut b);
    let text = String::from_utf8_lossy(&b);
    Some(text.split_once("\r\n\r\n").map_or(String::new(), |x| x.1.to_string()))
}
/// The answer to /health, if it is from Pyroclast.
pub fn ours(health: &str) -> Option<J> { J::parse(health).ok().filter(|h| h.get("engine").and_then(J::str) == Some("pyroclast")) }
pub fn connect(port: u16) -> Option<TcpStream> { TcpStream::connect_timeout(&SocketAddr::from(([127, 0, 0, 1], port)), Duration::from_millis(300)).ok() }

/// The last speeds of a model. `read`: new tokens, all tokens of the prompt, seconds; `write`: tokens, tokens per second; `long`: reading
/// speed of the last prompt with 1,000 or more new tokens; with several agents, who write between its portions, that of the portions.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Speeds { pub read: Option<(f64, f64, f64)>, pub write: Option<(f64, f64)>, pub long: f64 }
impl Speeds {
    fn from(j: &J) -> Speeds {
        let list = |k: &str| j.get(k).map_or(vec![], |a| a.arr().iter().filter_map(J::num).collect::<Vec<f64>>());
        Speeds { read: match list("read")[..] { [a, b, c] => Some((a, b, c)), _ => None }, write: match list("write")[..] { [a, b] => Some((a, b)), _ => None }, long: j.get("read_speed").and_then(J::num).unwrap_or(0.0) }
    }
    fn json(&self) -> String {
        format!("{{\"read\": {}, \"write\": {}, \"read_speed\": {}}}", self.read.map_or("null".into(), |r| format!("[{}, {}, {}]", r.0, r.1, r.2)), self.write.map_or("null".into(), |w| format!("[{}, {}]", w.0, w.1)), self.long)
    }
    /// From the numbers the server reports about its last answer. A follow-up of a few tokens says nothing about the speed.
    fn add(&mut self, t: &J, alone: bool) {
        let n = |k: &str| t.get(k).and_then(J::num).unwrap_or(0.0);
        let (new, sec, wrote) = (n("prompt_n"), (n("prompt_ms") / 10.0).round() / 100.0, n("predicted_n"));
        if new >= 20.0 || self.read.is_none() && new > 0.0 { self.read = Some((new, new + n("cache_n"), sec)); }
        if alone && new >= 1000.0 && n("prompt_ms") > 0.0 { self.long = new / n("prompt_ms") * 1000.0; }
        if wrote >= 20.0 { self.write = Some((wrote, n("predicted_per_second"))); }
    }
}
/// The kept speeds of all models, or None if the file cannot be read just now.
fn all_speeds(ui: &Ui) -> Option<Vec<(String, J)>> {
    match std::fs::read_to_string(ui.root.join("logs").join("speeds.json")) {
        Ok(t) => match J::parse(&t) { Ok(J::Obj(o)) => Some(o), _ => None },
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(vec![]),
        Err(_) => None,
    }
}
pub fn speeds(ui: &Ui) -> HashMap<String, Speeds> { all_speeds(ui).unwrap_or_default().iter().map(|(k, v)| (k.clone(), Speeds::from(v))).collect() }
fn keep(ui: &Ui, name: &str, s: &Speeds) {
    let (Some(mut all), Ok(new)) = (all_speeds(ui), J::parse(&s.json())) else { return };
    if let Some(x) = all.iter_mut().find(|x| x.0 == name) { x.1 = new; } else { all.push((name.into(), new)); }
    let _ = std::fs::create_dir_all(ui.root.join("logs"));
    let _ = super::settings::replace(&ui.root.join("logs").join("speeds.json"), &J::Obj(all).python());
}

#[derive(Clone, Default)]
pub struct Agent { slot: usize, state: String, prompt: usize, read: usize, written: usize, speed: f64 }
/// Time and tokens so far, for the speed right now.
type Marks = VecDeque<(f64, f64)>;
/// Tokens per second over the last 1.5 seconds.
fn pace(k: &Marks) -> f64 {
    let Some(&end) = k.back() else { return 0.0 };
    let from = k.iter().take(k.len() - 1).find(|x| end.0 - x.0 <= 1.6).or(k.iter().rev().nth(1));
    from.filter(|a| end.0 > a.0).map_or(0.0, |a| ((end.1 - a.1) / (end.0 - a.0)).max(0.0))
}
/// The same once there is almost a second of it: two numbers right after the start say little.
fn steady(k: &Marks) -> Option<f64> { k.front().zip(k.back()).filter(|(a, b)| b.0 - a.0 >= 0.9).map(|_| pace(k)) }
fn mark(k: &mut Marks, now: f64, tokens: f64) { if k.back().is_some_and(|b| b.1 > tokens) { k.clear(); } if k.len() >= 40 { k.pop_front(); } k.push_back((now, tokens)); }

/// What is known about the engine on our port. `name` and `last` stay when it has gone.
#[derive(Default)]
pub struct Seen {
    pub up: bool, pub ready: bool, pub name: String, version: String, sees: bool, ctx: usize, fit: usize, experts: usize,
    doing: &'static str, began: Option<Instant>, first: f64, total: f64, active: usize, queued: usize, slots: usize, agents: Vec<Agent>,
    marks: Marks, paces: HashMap<usize, Marks>, raw: Option<J>, last: Speeds, chat: usize,
    pc: Pc,
    /// which process `log` and `from` are about; `mine`: it has given our logs folder its lines
    pid: Option<u32>, mine: bool,
    /// a script or a terminal started it, but from this very program: then the page may stop it too
    same: bool, from: Option<SystemTime>, log: Log,
    prompts: (f64, f64), // tokens read, and tokens that were still there
    most: f64, least: f64, // bytes: the most it had on the card, the least it had in RAM as graphics memory
    count: Option<(f64, f64)>, // /stats "read": tokens and milliseconds so far
    quick: Option<f64>, // a prompt that was read between two looks
    past: VecDeque<Past>, // the last minute
}
/// A moment. `read` and `write`: tokens per second, 0 if there was none; None: it was reading or writing, but the speed is not known yet.
struct Past { at: Instant, reads: bool, read: Option<f64>, write: Option<f64> }
/// What the PC's sensors said. `vram`: GiB in use and in all; `ram`: bytes free and in all; `energy`: Wh of the card so far.
#[derive(Clone, Default)]
struct Pc { now: Now, vram: Option<(f64, f64)>, ram: Option<(usize, usize)>, energy: f64 }
impl Seen {
    fn health(&mut self, h: &J) {
        let n = |k: &str| h.get(k).and_then(J::num).unwrap_or(0.0) as usize;
        let s = |k: &str| h.get(k).and_then(J::str).unwrap_or("").to_string();
        self.up = true;
        self.ready = s("status") == "ok";
        (self.version, self.sees, self.ctx, self.fit, self.experts) = (s("version"), h.get("vision").is_some_and(J::is_true), n("max_ctx"), n("vram_experts"), n("total_experts"));
    }
    /// Takes /stats. Whether there are new last speeds.
    fn stats(&mut self, s: &J) -> bool {
        let n = |j: &J, k: &str| j.get(k).and_then(J::num).unwrap_or(0.0);
        let (now, total) = (n(s, "now"), n(s, "tokens_total"));
        (self.active, self.queued, self.slots) = (n(s, "active") as usize, n(s, "queued") as usize, n(s, "slots").max(1.0) as usize);
        let doing = if n(s, "decoding") > 0.0 { "writing" } else if self.active > 0 { "reading" } else { "idle" };
        if doing != self.doing {
            // with several agents a prompt between two answers is no new beginning
            if doing != "idle" && !(doing == "reading" && self.doing == "writing" && self.active > 1) { self.began = Some(Instant::now()); }
            self.know(pace(&self.marks)); // an answer of less than a second
            (self.doing, self.first) = (doing, total);
            self.marks.clear();
        }
        self.total = total;
        // reading is counted after every portion of a prompt, with one chat that is the whole prompt
        if let Some([tokens, ms]) = s.get("read").map(|r| r.arr().iter().filter_map(J::num).collect::<Vec<_>>()).as_deref() {
            let (new, took) = self.count.replace((*tokens, *ms)).map_or((0.0, 0.0), |c| (tokens - c.0, ms - c.1));
            // a follow-up of a few tokens says nothing about the speed
            if new >= 20.0 && took > 0.0 { let v = new / took * 1000.0; if self.slots > 1 && new >= 1000.0 { self.last.long = v; } if !self.know_read(v) { self.quick = Some(v); } }
        }
        if doing == "writing" { mark(&mut self.marks, now, total); }
        self.agents = s.get("agents").map_or(vec![], |a| a.arr().iter().map(|a| {
            let (slot, state, written) = (n(a, "slot") as usize, a.get("state").and_then(J::str).unwrap_or("idle").to_string(), n(a, "written"));
            let k = self.paces.entry(slot).or_default();
            if state == "writing" { mark(k, now, written); } else { k.clear(); }
            Agent { slot, speed: pace(k), state, prompt: n(a, "prompt") as usize, read: n(a, "read") as usize, written: written as usize }
        }).collect());
        let Some(last) = s.get("last").filter(|l| Some(*l) != self.raw.as_ref()) else { return false };
        self.raw = Some(last.clone());
        self.chat = (n(last, "cache_n") + n(last, "prompt_n") + n(last, "predicted_n")) as usize;
        let before = self.last.clone();
        self.last.add(last, self.slots < 2);
        self.last != before
    }
    /// Follows the logs and the graphics memory of the process. `own`: we started it, so the logs in our folder are its.
    fn look(&mut self, root: &std::path::Path, pid: Option<u32>, from: Option<SystemTime>, own: bool) {
        if pid.is_some() && pid != self.pid {
            (self.pid, self.mine, self.log, self.most, self.least, self.raw, self.chat) = (pid, false, Log::default(), 0.0, f64::MAX, None, 0);
            self.same = pid.is_some_and(super::pc::is_us);
            self.past.clear();
            (self.count, self.quick) = (None, None);
        }
        self.from = from;
        if pid.is_none() { return; }
        // somebody else's may be from this folder too (pyroclast.ps1): then its log is younger than it
        self.mine = self.mine || own || from.zip(std::fs::metadata(root.join("logs").join("server.log")).and_then(|m| m.modified()).ok()).is_some_and(|(f, m)| m + Duration::from_secs(2) >= f);
        if self.mine { self.log.follow(root); }
        if let Some((card, ram)) = self.pc.now.own.filter(|_| self.ready) { self.most = self.most.max(card); if ram > 0.0 { self.least = self.least.min(ram); } }
    }
    /// The last minute, for the picture of it.
    fn remember(&mut self) {
        while self.past.front().is_some_and(|p| p.at.elapsed() > Duration::from_secs(62)) { self.past.pop_front(); }
        let write = if self.doing == "writing" { steady(&self.marks) } else { Some(0.0) };
        if let Some(v) = write { self.know(v); }
        let reads = self.doing == "reading" || self.agents.iter().any(|a| a.state == "reading");
        let read = self.quick.take().or(if reads { None } else { Some(0.0) });
        self.past.push_back(Past { at: Instant::now(), reads, read, write });
    }
    /// The beginning of an answer gets the speed that was measured over it.
    fn know(&mut self, v: f64) { for p in self.past.iter_mut().rev().take_while(|p| p.write.is_none()) { p.write = Some(v); } }
    /// The same for a portion of a prompt. False if nobody saw it being read.
    fn know_read(&mut self, v: f64) -> bool {
        let mut any = false;
        for p in self.past.iter_mut().rev().take_while(|p| p.read.is_none()) { p.read = Some(v); any = true; }
        any
    }
    /// The numbers for insight.rs.
    fn facts<'a>(&'a self, loading: bool, stage: &'a str, doing: &'a str) -> Facts<'a> {
        let left = self.pc.now.own.map_or(0.0, |(card, ram)| (self.most - card).min(ram - self.least.min(ram)) / GIB);
        Facts { loading, stage, doing, since: self.began.map_or(0.0, |t| t.elapsed().as_secs_f64()), left, hot: self.pc.now.hot, load: self.pc.now.load, ram_free: self.pc.ram.map(|r| r.0 as f64 / GIB), fit: self.fit, experts: self.experts, hit: self.log.hit, step: self.log.step,
            wrote: self.total, read: self.prompts.0, kept: self.prompts.1, energy: self.pc.energy, peak: self.log.peak, card_free: self.pc.vram.map(|v| (v.1 - v.0).max(0.0)), wrote_last: self.last.write.is_some(), pictures: self.sees }
    }
    /// The process that is not our child but that we may stop.
    pub fn theirs(&self) -> Option<u32> { self.pid.filter(|_| self.up && self.same) }
    /// Another model: nothing of the one before holds any more.
    fn become_(&mut self, ui: &Ui, name: &str) {
        if self.name == name { return; }
        *self = Seen { name: name.into(), last: speeds(ui).remove(name).unwrap_or_default(), pc: std::mem::take(&mut self.pc), ..Seen::default() };
    }
}

/// Seconds since this program started: the page's clock for the last minute.
fn since(t: Instant) -> f64 {
    static BEGAN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    t.duration_since(*BEGAN.get_or_init(Instant::now)).as_secs_f64()
}

pub fn run(ui: &Ui) {
    since(Instant::now());
    let (mut n, mut sensed) = (0usize, None::<Instant>);
    let mut sensors = Sensors::new(ui.card.as_ref());
    loop {
        let watched = ui.asked.lock().unwrap().is_some_and(|t| t.elapsed() < Duration::from_secs(5));
        let (serial, own_pid) = { let o = ui.own.lock().unwrap(); (o.serial, matches!(o.phase, Phase::Loading | Phase::Ready).then_some(o.pid)) };
        let (ready, up, known) = { let s = ui.seen.lock().unwrap(); (s.ready, s.up, s.pid) };
        let port = ui.engine[0];
        let health = if n % 8 == 0 || !ready { Some(ask(port, "/health").and_then(|b| ours(&b))) } else { None };
        let stats = if ready || matches!(&health, Some(Some(h)) if h.get("status").and_then(J::str) == Some("ok")) { ask(port, "/stats").and_then(|b| J::parse(&b).ok()) } else { None };
        let metrics = if ready && n % 4 == 0 { ask(port, "/metrics") } else { None };
        // somebody else's engine: its process is the one that listens on the port
        let pid = own_pid.or_else(|| if !up && !matches!(&health, Some(Some(_))) { None } else if known.is_some() && n % 8 != 0 { known } else { sensors::listener(port) });
        let from = pid.and_then(sensors::started);
        let memory = ((watched || up) && sensed.is_none_or(|t| t.elapsed() > Duration::from_secs(1))).then(|| {
            let hours = sensed.replace(Instant::now()).map_or(0.0, |t| t.elapsed().as_secs_f64().min(5.0) / 3600.0);
            let now = sensors.read(pid);
            let wh = now.power.unwrap_or(0) as f64 * hours;
            Pc { now, vram: vram(ui), ram: crate::win::free_ram().zip(super::pc::total_ram()), energy: wh }
        });
        let mut own = ui.own.lock().unwrap();
        let mut seen = ui.seen.lock().unwrap();
        if let Some(new) = memory { seen.pc = Pc { energy: seen.pc.energy + if up { new.energy } else { 0.0 }, ..new }; }
        // what was asked before a new start says nothing about the new engine
        if own.serial == serial {
            match &health {
                Some(Some(h)) => { let name = h.get("model").and_then(J::str).unwrap_or("").to_string(); seen.become_(ui, &name); seen.health(h); }
                Some(None) => gone(&mut seen),
                None if stats.is_none() => gone(&mut seen), // it answered before: ask for its health next time
                None => {}
            }
            if own.phase == Phase::Loading && seen.ready { own.phase = Phase::Ready; own.what.undo = None; }
            seen.look(&ui.root, pid, from, own_pid.is_some());
            // ours has ended and a script has started another one: what ours said last is of no interest any more
            if own.phase == Phase::Crashed && seen.up && pid.is_some_and(|p| p != own.pid) { own.phase = Phase::None; }
            if let Some(m) = metrics { let get = |k: &str| m.lines().find_map(|l| l.strip_prefix(k)?.trim().parse().ok()).unwrap_or(0.0); seen.prompts = (get("llamacpp:prompt_tokens_total "), get("llamacpp:prompt_tokens_cached_total ")); }
            let fresh = stats.is_some_and(|s| seen.stats(&s));
            seen.remember();
            let (name, last) = (seen.name.clone(), seen.last.clone());
            let foreign = seen.up && own.phase == Phase::None;
            let room = if seen.up && seen.ready { seen.ctx } else { 0 };
            drop((own, seen));
            super::connect::learned(ui, &name, room);
            if fresh && !name.is_empty() { keep(ui, &name, &last); }
            if foreign { ui.remember(|k| if k.last.1 != name { k.last = (String::new(), name.clone()); }); }
        } else { drop((own, seen)); }
        n += 1;
        std::thread::sleep(Duration::from_millis(if watched { 350 } else { 2000 }));
    }
}
pub fn gone(s: &mut Seen) { (s.up, s.ready, s.doing, s.active, s.queued, s.raw, s.chat) = (false, false, "idle", 0, 0, None, 0); s.agents.clear(); s.marks.clear(); (s.pid, s.same, s.from, s.prompts) = (None, false, None, (0.0, 0.0)); }

/// GiB of graphics memory in use and in all.
fn vram(ui: &Ui) -> Option<(f64, f64)> {
    let c = ui.card.as_ref().filter(|c| c.memory > 0)?;
    Some((crate::win::of_card(&crate::win::vram_in_use(), c.luid, &c.id)?, c.memory as f64 / GIB))
}

/// Whether somebody has the page open. A browser asks for a page in the background only once a minute.
pub fn open(ui: &Ui) -> bool { ui.asked.lock().unwrap().is_some_and(|t| t.elapsed() < Duration::from_secs(90)) }

/// Everything the status page shows. Unknown things are null: the page leaves them out.
pub fn state(ui: &Ui) -> String {
    *ui.asked.lock().unwrap() = Some(Instant::now());
    let own = ui.own.lock().unwrap().clone();
    let (last_id, last_name) = ui.kept.lock().unwrap().last.clone();
    let mut s = ui.seen.lock().unwrap();
    let ours = matches!(own.phase, Phase::Loading | Phase::Ready);
    let engine = match own.phase { Phase::Loading => "loading", Phase::Ready => "ready", _ if s.up => if s.ready { "ready" } else { "loading" }, Phase::Crashed => "crashed", Phase::None => "none" };
    let crashed = engine == "crashed";
    let name = if ours || crashed { own.what.name.clone() } else if s.up { s.name.clone() } else { last_name };
    let id = if ours || crashed { own.what.id.clone() } else if s.up { String::new() } else { last_id };
    if !s.up { s.become_(ui, &name); } // so that its last speeds are there before and after it runs
    let some = |x: usize| if x > 0 { x.to_string() } else { "null".into() };
    let live = engine == "ready" && s.up;
    let doing = if live { s.doing } else { "idle" };
    let agents: Vec<String> = s.agents.iter().map(|a| format!("{{\"slot\":{},\"state\":{},\"prompt\":{},\"read\":{},\"written\":{},\"speed\":{:.1}}}", a.slot, q(&a.state), a.prompt, a.read, a.written, a.speed)).collect();
    let lines = |l: Vec<String>| l.iter().map(|x| q(x)).collect::<Vec<_>>().join(",");
    let secs = |t: Option<Instant>| t.map_or("null".into(), |t| format!("{:.1}", t.elapsed().as_secs_f64()));
    let stage = s.log.stage.unwrap_or("Starting");
    let mut o = format!("{{\"ui\":\"pyroclast\",\"version\":{},\"port\":{},\"engine\":\"{engine}\",\"own\":{},\"id\":{},\"name\":{},", q(crate::VERSION), ui.engine[0], ours || s.theirs().is_some(), q(&id), q(&name));
    o += &format!("\"since\":{},\"stage\":{},\"why\":{},\"note\":{},\"log\":[{}],", if ours { secs(Some(own.since)) } else { "null".into() }, if engine == "loading" { q(stage) } else { "null".into() },
        q(if crashed { &own.why } else { "" }), q(if ours || crashed { &own.note } else { "" }), if crashed { lines(keeper::last_words(&ui.root)) } else { String::new() });
    o += &format!("\"engine_version\":{},\"pictures\":{},\"ctx\":{},\"fit\":{},\"experts\":{},", q(if live { &s.version } else { "" }), live && s.sees, if live { some(s.ctx) } else { "null".into() }, s.fit, s.experts);
    o += &format!("\"doing\":\"{doing}\",\"busy\":{},\"speed\":{:.1},\"tokens\":{},\"active\":{},\"queued\":{},\"slots\":{},\"agents\":[{}],\"chat\":{},", if doing == "idle" { "null".into() } else { secs(s.began) }, if doing == "writing" { steady(&s.marks).unwrap_or(0.0) } else { 0.0 }, (s.total - s.first).max(0.0), s.active, s.queued, s.slots.max(1), if live { agents.join(",") } else { String::new() }, if live { some(s.chat) } else { "null".into() });
    o += &format!("\"last\":{},\"ram\":{},", s.last.json(), s.pc.ram.map_or("null".into(), |r| format!("[{},{}]", r.1.saturating_sub(r.0), r.1)));
    // ---- the card, the processor, what the model does with them
    let n = &s.pc.now;
    let whole = |x: Option<u32>| x.map_or("null".into(), |x| x.to_string());
    let part = |x: Option<f64>| x.map_or("null".into(), |x| format!("{x:.3}"));
    o += &format!("\"pc\":{{\"load\":{},\"clock\":{},\"power\":{},\"hot\":{},\"cpu\":{},\"own_cpu\":{}}},", whole(n.load), whole(n.clock), whole(n.power), whole(n.hot), part(n.cpu), part(n.own_cpu));
    let up = (live || engine == "loading") && s.up;
    let seconds = s.from.filter(|_| up).and_then(|t| t.elapsed().ok()).map(|t| t.as_secs_f64());
    let prompts = s.prompts.0 + s.prompts.1;
    o += &format!("\"up\":{},\"answers\":{},\"hit\":{},\"step\":{},\"kept\":{},", part(seconds), if live && s.mine { s.log.answers.to_string() } else { "null".into() }, part(s.log.hit.filter(|_| live)), part(s.log.step.filter(|_| live)), part((live && prompts > 0.0).then(|| s.prompts.1 / prompts)));
    // GiB of the model that stay on the card, of its experts and the chat, of other programs, and free
    o += &format!("\"vram\":{},", s.pc.vram.map_or("null".into(), |(used, all)| {
        let own = n.own.filter(|_| up).map_or(0.0, |o| o.0.max(0.0) / GIB).min(used);
        let model = s.log.weights.min(own);
        format!("{{\"all\":{all:.2},\"own\":{own:.2},\"model\":{model:.2},\"other\":{:.2},\"free\":{:.2}}}", used - own, (all - used).max(0.0))
    }));
    let one = |x: Option<f64>| x.map_or("null".into(), |v| format!("{v:.1}"));
    let past: Vec<String> = s.past.iter().map(|p| format!("[{:.2},{},{},{}]", since(p.at), p.reads, one(p.read), one(p.write))).collect();
    let f = s.facts(engine == "loading", stage, doing);
    let v = insight::verdict(&f);
    o + &format!("\"clock\":{:.2},\"past\":[{}],\"verdict\":{},\"facts\":[{}]}}", since(Instant::now()), if live { past.join(",") } else { String::new() }, if up { format!("[\"{}\",{},{}]", v.0, q(&v.1), q(&v.2)) } else { "null".into() }, if live { lines(insight::facts(&f)) } else { String::new() })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn reads_what_the_server_says() {
        let mut s = Seen::default();
        s.health(&J::parse(r#"{"status":"loading","engine":"pyroclast","version":"1","model":"M","vision":false,"max_ctx":0}"#).unwrap());
        assert!(s.up && !s.ready);
        s.health(&J::parse(r#"{"status":"ok","version":"1","vision":true,"max_ctx":65536,"vram_experts":3,"total_experts":9}"#).unwrap());
        assert!(s.ready && s.sees && s.ctx == 65536 && s.experts == 9);
        let at = |now: f64, total: u32, decoding: u32, last: &str| J::parse(&format!(r#"{{"active":1,"decoding":{decoding},"slots":2,"queued":0,"agents":[{{"slot":1,"state":"writing","prompt":10,"read":10,"written":{total}}}],"tokens_total":{total},"last":{last},"now":{now}}}"#)).unwrap();
        assert!(!s.stats(&at(100.0, 0, 0, "null")));
        assert_eq!(s.doing, "reading");
        for i in 0..10 {
            s.stats(&at(101.0 + i as f64 * 0.4, i * 40, 1, "null")); s.remember();
            // the first second has no speed of its own, then it gets the one that was measured over it
            assert!(s.past.iter().all(|p| if i < 3 { p.write.is_none() } else { (p.write.unwrap() - 100.0).abs() < 1.0 }), "{i}");
        }
        assert!((pace(&s.marks) - 100.0).abs() < 1.0 && (s.agents[0].speed - 100.0).abs() < 1.0);
        // a prompt: its speed is known when it has been read, and then it holds for all of it
        let reads = |now: f64, active: u32, tokens: u32, ms: u32| J::parse(&format!(r#"{{"active":{active},"decoding":0,"slots":1,"queued":0,"agents":[],"tokens_total":360,"read":[{tokens},{ms}],"last":null,"now":{now}}}"#)).unwrap();
        s.past.clear();
        for i in 0..4 { s.stats(&reads(105.0 + i as f64 * 0.4, 1, 5000, 2000)); s.remember(); }
        assert!(s.past.len() == 4 && s.past.iter().all(|p| p.reads && p.read.is_none() && p.write == Some(0.0)));
        s.stats(&reads(106.6, 0, 9000, 4000)); s.remember();
        assert!(s.past.iter().take(4).all(|p| p.read == Some(2000.0)) && s.past[4].read == Some(0.0));
        // a short one between two looks, then a few tokens that say nothing
        s.stats(&reads(107.0, 0, 9300, 4100)); s.remember(); s.stats(&reads(107.4, 0, 9305, 4150)); s.remember();
        assert!(s.past[5].read == Some(3000.0) && s.past[6].read == Some(0.0));
        let last = r#"{"cache_n":100,"prompt_n":2000,"prompt_ms":500.0,"predicted_n":300,"predicted_per_second":150.5}"#;
        assert!(s.stats(&at(110.0, 400, 0, last)) && !s.stats(&at(110.4, 400, 0, last)));
        // two agents: between the portions of that prompt the other one wrote, so its time says nothing about the speed; one agent: it does
        assert_eq!(s.last, Speeds { read: Some((2000.0, 2100.0, 0.5)), write: Some((300.0, 150.5)), long: 0.0 });
        let two = |tokens: u32, ms: u32| J::parse(&format!(r#"{{"active":1,"decoding":1,"slots":2,"queued":0,"agents":[],"tokens_total":400,"read":[{tokens},{ms}],"last":null,"now":110.6}}"#)).unwrap();
        s.stats(&two(9305, 4150)); s.stats(&two(11305, 4550));
        assert_eq!(s.last.long, 5000.0);
        s.last.add(&J::parse(last).unwrap(), true);
        assert_eq!(s.last.long, 4000.0);
        s.raw = J::parse(last).ok();
        assert_eq!(s.chat, 2400);
        // a short follow-up leaves the speeds alone
        assert!(!s.stats(&at(111.0, 405, 0, r#"{"cache_n":2400,"prompt_n":5,"prompt_ms":50,"predicted_n":5,"predicted_per_second":90}"#)));
        assert_eq!(Speeds::from(&J::parse(&s.last.json()).unwrap()), s.last);
        assert_eq!(Speeds::from(&J::parse(r#"{"read":null,"write":[42,269.2],"read_speed":0.0}"#).unwrap()), Speeds { read: None, write: Some((42.0, 269.2)), long: 0.0 });
    }
}
