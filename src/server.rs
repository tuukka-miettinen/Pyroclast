// The OpenAI-compatible HTTP server. One thread owns the engine and answers one request after another; every connection has
// its own thread that reads the request, builds the prompt and passes the answer on as it is written.
use crate::run::{Engine, Penalty, Sampling};
use crate::grammar::{Rules, Words};
use crate::json::{q, J};
use crate::picture::{Album, Kind, Picture};
use crate::prompt::{self, Answer, Piece};
use crate::tok::{Family, Tokenizer};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Name and kind of the model; programs that look for the engine know them.
fn model(sh: &Shared) -> (&str, &'static str) {
    (&sh.name, KINDS[sh.kind.load(SeqCst)].1)
}
const KINDS: [(Family, &str); 3] = [(Family::Tekken, "nemochonk"), (Family::Qwen, "qwen4"), (Family::Muse, "muse")];
fn kind(f: Family) -> usize { KINDS.iter().position(|k| k.0 == f).unwrap() }
const MAX_BODY: usize = 256 << 20;
const MAX_CONNECTIONS: usize = 64;

/// What the connections know about the engine.
pub struct Shared {
    ready: OnceLock<(Arc<Tokenizer>, usize)>, // tokenizer and longest context, once the model is loaded
    vram_experts: AtomicUsize,
    all_experts: AtomicUsize,
    active: AtomicUsize,
    decoding: AtomicUsize,
    tokens: AtomicU64,
    pp_tokens: AtomicU64,
    pp_us: AtomicU64,
    tg_tokens: AtomicU64,
    tg_us: AtomicU64,
    cached: AtomicU64,
    last_prompt: AtomicU64,
    last_gen: AtomicU64,
    last: Mutex<String>,
    connections: AtomicUsize,
    serial: AtomicU64,
    memory: Mutex<prompt::Memory>,
    sees: AtomicBool, // there is a picture reader
    kind: AtomicUsize, // which of KINDS
    /// the model's name, with its quantization
    name: String,
    album: Album,
    words: OnceLock<Arc<Words>>,
    https_host: Option<String>, // automatically discovered Tailscale Serve name
    hosts: Vec<String>, // names besides this PC's own that requests may carry
}
struct Job { begun: Vec<u32>, schemas: Vec<(String, J)>, ids: Vec<u32>, base: usize, start: prompt::Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, max: usize, sp: Sampling, rules: Option<Rules>, pictures: Vec<(usize, Arc<Picture>)>, to: Sender<Event>, cancel: Arc<AtomicBool> }
enum Event { Piece(Piece), Done(Report), Failed(String) }
#[derive(Clone)]
/// drafted/accepted: tokens guessed ahead and kept (MTP head and repeated text together), llama.cpp's draft_n / draft_n_accepted.
struct Report { finish: &'static str, prompt: usize, cached: usize, written: usize, drafted: usize, accepted: usize, read_ms: f64, write_ms: f64 }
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
        let shared = Arc::new(Shared { ready: OnceLock::new(), vram_experts: AtomicUsize::new(0), all_experts: AtomicUsize::new(0), active: AtomicUsize::new(0), decoding: AtomicUsize::new(0), tokens: AtomicU64::new(0), pp_tokens: AtomicU64::new(0), pp_us: AtomicU64::new(0), tg_tokens: AtomicU64::new(0), tg_us: AtomicU64::new(0), cached: AtomicU64::new(0), last_prompt: AtomicU64::new(0), last_gen: AtomicU64::new(0), last: Mutex::new("null".into()), connections: AtomicUsize::new(0), serial: AtomicU64::new(1), memory: Mutex::default(), sees: AtomicBool::new(false), kind: AtomicUsize::new(kind(family)), name, album: Album::default(), words: OnceLock::new(), hosts, https_host });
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
    pub fn run(self, mut e: Box<dyn Engine>, tk: Tokenizer, eyes: Option<std::path::PathBuf>) {
        self.shared.sees.store(eyes.is_some(), SeqCst);
        self.shared.kind.store(kind(tk.family), SeqCst);
        let tk = Arc::new(tk);
        self.shared.vram_experts.store(e.vram_experts(), SeqCst);
        self.shared.all_experts.store(e.all_experts(), SeqCst);
        let _ = self.shared.ready.set((tk.clone(), e.max_ctx()));
        for mut job in self.jobs {
            if job.cancel.load(SeqCst) { continue; }
            e.set_cancel(job.cancel.clone());
            let t = Instant::now();
            if !job.pictures.is_empty() { if let Err(x) = e.open_eyes(eyes.as_deref(), &job.pictures) { println!("{} {x}", clock()); let _ = job.to.send(Event::Failed(x)); continue; } }
            let seen = job.pictures.len();
            e.set_pictures(std::mem::take(&mut job.pictures));
            e.split_at(job.base);
            // NemoChonk without thoughts: the empty thought that starts this answer is not part of the chat afterwards
            e.passing(if tk.family == Family::Tekken && job.ids.ends_with(&[tk.c.think, tk.c.think_end]) { 2 } else { 0 });
            let swapped = e.switch_to(&job.ids);
            let (cached, _) = e.prepare(&job.ids);
            let read_ms = t.elapsed().as_secs_f64() * 1000.0;
            if job.cancel.load(SeqCst) { println!("{} request cancelled while reading ({} tokens)", clock(), job.ids.len()); continue; }
            let mut a = match tk.family {
                Family::Qwen => Answer::qwen(&job.start, job.stops, job.one_call, job.tools, job.schemas, job.ids.last() == Some(&tk.c.think)),
                Family::Muse => Answer::muse(&job.start, job.stops, job.one_call, job.tools, job.schemas, crate::muse::chat::within(&job.ids)),
                Family::Tekken => Answer::new(&job.start, job.stops, job.one_call, job.tools),
            };
            let (mut n, mut over, mut first) = (0usize, false, Instant::now());
            let before = e.stats();
            let mut out = vec![];
            let (mut wrote, mut said) = (job.begun, (String::new(), String::new(), vec![]));
            {
                let _d = Count::new(&self.shared.decoding);
                e.generate(*job.ids.last().unwrap(), job.max, &job.sp, job.rules.as_mut(), &mut |id| {
                    if n == 0 { first = Instant::now(); }
                    n += 1;
                    self.shared.tokens.fetch_add(1, Relaxed);
                    over = !a.token(id, tk.bytes(id), tk.is_special(id), &mut out);
                    if id != tk.c.eos { wrote.push(id); }
                    for p in &out { match p { Piece::Think(t) => said.0 += t, Piece::Text(t) => said.1 += t, Piece::Call { name, args } => said.2.push((name.clone(), args.clone())) } }
                    for p in out.drain(..) { if job.to.send(Event::Piece(p)).is_err() { job.cancel.store(true, SeqCst); } }
                    !over && !job.cancel.load(Relaxed)
                });
            }
            if !over { a.finish(&mut out); for p in out.drain(..) { let _ = job.to.send(Event::Piece(p)); } }
            if a.ended && job.start == prompt::Start::Text { self.shared.memory.lock().unwrap().add(prompt::meaning(&said.0, &said.1, said.2.iter().map(|c| (c.0.as_str(), c.1.clone()))), wrote); }
            let finish = if !over { "length" } else if a.calls > 0 { "tool_calls" } else { "stop" };
            let s = e.stats();
            let r = Report { finish, prompt: job.ids.len(), cached, written: n, drafted: s.guesses.saturating_sub(before.guesses) as usize, accepted: s.right.saturating_sub(before.right) as usize, read_ms, write_ms: first.elapsed().as_secs_f64() * 1000.0 };
            *self.shared.last.lock().unwrap() = r.timings();
            self.shared.pp_tokens.fetch_add((r.prompt - r.cached) as u64, Relaxed);
            self.shared.pp_us.fetch_add((r.read_ms * 1000.0) as u64, Relaxed);
            self.shared.tg_tokens.fetch_add(r.written as u64, Relaxed); // together with their time, or a rate made of both would jump
            self.shared.tg_us.fetch_add((r.write_ms * 1000.0) as u64, Relaxed);
            self.shared.cached.fetch_add(r.cached as u64, Relaxed);
            self.shared.last_prompt.store((r.prompt - r.cached) as u64, Relaxed);
            self.shared.last_gen.store(r.written as u64, Relaxed);
            self.shared.vram_experts.store(e.vram_experts(), SeqCst);
            println!("{} read {} of {} tokens in {:.2} s{} | wrote {n} at {:.1} tok/s, {:.2} per pass{}{}{} | {}", clock(), r.prompt - cached, r.prompt, read_ms / 1000.0,
                if swapped { " (conversation restored)" } else { "" }, n.saturating_sub(1) as f64 / (r.write_ms / 1000.0).max(1e-9), n as f64 / (s.passes - before.passes).max(1) as f64,
                if e.all_experts() == 0 { String::new() } else { format!(", {:.0}% of experts in VRAM", 100.0 * (1.0 - (s.cold - before.cold) as f64 / (s.lookups - before.lookups).max(1) as f64)) },
                if seen > 0 { format!(" | {seen} picture(s)") } else { String::new() }, job.rules.as_ref().map_or(String::new(), |r| format!(" | JSON, {} tokens redrawn", r.redrawn)), if job.cancel.load(SeqCst) { "cancelled" } else { finish });
            let _ = job.to.send(Event::Done(r));
        }
    }
}

fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }
fn clock() -> String { let s = now() as u64; format!("{:02}:{:02}:{:02}Z", s / 3600 % 24, s / 60 % 60, s % 60) }

// ---------------------------------------------------------------- HTTP
struct Request { method: String, path: String, origin: Option<String>, host: String, keep: bool, body: Vec<u8> }

fn line(r: &mut impl BufRead, left: &mut usize) -> std::io::Result<String> {
    let mut b = vec![];
    r.by_ref().take(*left as u64).read_until(b'\n', &mut b)?;
    *left -= b.len();
    if !b.ends_with(b"\n") { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
    Ok(String::from_utf8_lossy(&b).trim_end().to_string())
}
/// Ok(Err(..)): a request that deserves an error answer.
fn read_request(r: &mut BufReader<TcpStream>) -> std::io::Result<Result<Request, (u16, &'static str)>> {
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
fn reason(code: u16) -> &'static str { match code { 200 => "OK", 204 => "No Content", 400 => "Bad Request", 403 => "Forbidden", 404 => "Not Found", 405 => "Method Not Allowed", 411 => "Length Required", 413 => "Content Too Large", 503 => "Service Unavailable", _ => "Error" } }
fn cors(q: Option<&Request>) -> String {
    q.and_then(|q| q.origin.as_ref()).map_or(String::new(), |o| format!("Access-Control-Allow-Origin: {o}\r\nVary: Origin\r\nAccess-Control-Allow-Headers: content-type, authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"))
}
fn reply(s: &mut TcpStream, q: Option<&Request>, code: u16, body: &str) -> std::io::Result<()> {
    let keep = q.is_some_and(|q| q.keep);
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n{}Connection: {}\r\n\r\n{body}", reason(code), body.len(), cors(q), if keep { "keep-alive" } else { "close" }).as_bytes())
}
fn fail(kind: &str, msg: &str) -> String { format!("{{\"error\":{{\"message\":{},\"type\":{},\"code\":null,\"param\":null}}}}", q(msg), q(kind)) }

/// Has the other side closed the connection?
fn gone(s: &TcpStream) -> bool {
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
                let b = format!("{{\"active\":{},\"decoding\":{},\"tokens_total\":{},\"last\":{},\"now\":{:.3}}}", sh.active.load(SeqCst), sh.decoding.load(SeqCst), sh.tokens.load(SeqCst), sh.last.lock().unwrap(), now());
                reply(&mut s, Some(&rq), 200, &b)?
            }
            ("GET", "/status") => {
                // Strata-shaped liveness+activity for watchers like the hub tracker: busy/phase plus the last request sizes.
                let (act, dec) = (sh.active.load(SeqCst), sh.decoding.load(SeqCst));
                let phase = if dec > 0 { "decode" } else if act > 0 { "prefill" } else { "idle" };
                let b = format!("{{\"busy\":{},\"queued\":{},\"phase\":\"{phase}\",\"prompt_tokens\":{},\"generated\":{},\"model\":\"{}\"}}",
                    act > 0, act.saturating_sub(1), sh.last_prompt.load(SeqCst), sh.last_gen.load(SeqCst), model(sh).0);
                reply(&mut s, Some(&rq), 200, &b)?
            }
            ("GET", "/metrics") => {
                // Prometheus text under the llama.cpp counter names: the hub tracker turns deltas into pp/tg rates.
                let (pp_t, pp_us, tg_us, ca, tk, act) = (sh.pp_tokens.load(SeqCst), sh.pp_us.load(SeqCst), sh.tg_us.load(SeqCst), sh.cached.load(SeqCst), sh.tg_tokens.load(SeqCst), sh.active.load(SeqCst));
                let b = format!("# HELP llamacpp:prompt_tokens_total Prompt tokens processed.\n# TYPE llamacpp:prompt_tokens_total counter\nllamacpp:prompt_tokens_total {pp_t}\n# HELP llamacpp:prompt_seconds_total Seconds spent processing prompts.\n# TYPE llamacpp:prompt_seconds_total counter\nllamacpp:prompt_seconds_total {:.3}\n# HELP llamacpp:tokens_predicted_total Tokens generated.\n# TYPE llamacpp:tokens_predicted_total counter\nllamacpp:tokens_predicted_total {tk}\n# HELP llamacpp:tokens_predicted_seconds_total Seconds spent generating.\n# TYPE llamacpp:tokens_predicted_seconds_total counter\nllamacpp:tokens_predicted_seconds_total {:.3}\n# HELP llamacpp:prompt_tokens_cached_total Prompt tokens served from cache.\n# TYPE llamacpp:prompt_tokens_cached_total counter\nllamacpp:prompt_tokens_cached_total {ca}\n# HELP llamacpp:requests_processing Requests in flight.\n# TYPE llamacpp:requests_processing gauge\nllamacpp:requests_processing {act}\n", pp_us as f64 / 1e6, tg_us as f64 / 1e6);
                let keep = rq.keep;
                s.write_all(format!("HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: {}\r\n\r\n{b}", b.len(), if keep { "keep-alive" } else { "close" }).as_bytes())?
            }
            ("GET", "/models") => {
                let ctx = sh.ready.get().map_or(0, |x| x.1);
                reply(&mut s, Some(&rq), 200, &format!("{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":0,\"owned_by\":\"pyroclast\",\"context_length\":{ctx}}}]}}", model(sh).0))?
            }
            ("GET", "/props") => {
                let ctx = sh.ready.get().map_or(0, |x| x.1);
                reply(&mut s, Some(&rq), 200, &format!("{{\"model_path\":\"{}\",\"total_slots\":1,\"default_generation_settings\":{{\"n_ctx\":{ctx}}},\"modalities\":{{\"vision\":{},\"audio\":false}}}}", model(sh).0, sh.sees.load(SeqCst)))?
            }
            ("POST", "/chat/completions") => match chat(&mut s, &rq, sh, jobs)? { true => {} false => return Ok(()) },
            (_, "/health" | "/stats" | "/status" | "/metrics" | "/models" | "/props" | "/chat/completions") => reply(&mut s, Some(&rq), 405, &fail("invalid_request_error", "wrong method"))?,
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
    let (temp, min_p, top_k) = match tk.family { Family::Qwen => (1.0, 0.0, 20.0), Family::Muse => (1.0, 0.0, 64.0), Family::Tekken => (0.7, 0.005, 0.0) };
    let sp = Sampling {
        temp: number(b, "temperature", temp, 0.0, 10.0).map_err(bad)? as f32, top_p: number(b, "top_p", 0.95, 0.0, 1.0).map_err(bad)?.max(1e-6) as f32,
        min_p: number(b, "min_p", min_p, 0.0, 1.0).map_err(bad)? as f32, top_k: number(b, "top_k", top_k, -1.0, 1e9).map_err(bad)?.max(0.0) as i32,
        seed: b.get("seed").and_then(|s| s.num()).map_or(fresh, |s| s as i64 as u64), penalty,
    };
    let stops: Vec<String> = match b.get("stop") { Some(J::Str(s)) => vec![s.clone()], Some(J::Arr(a)) => a.iter().filter_map(|s| s.str()).map(|s| s.to_string()).collect(), _ => vec![] };
    let look = |url: &str| sh.album.get(Kind::for_model(tk.family), url);
    let p = prompt::build(b, tk, &sh.memory.lock().unwrap(), if sh.sees.load(SeqCst) { Some(&look) } else { None }).map_err(bad)?;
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
            let r = Rules::new(schema.as_ref(), words, !p.ids.ends_with(&[tk.c.think, tk.c.think_end]), !p.tools.is_empty()).map_err(|e| bad(format!("response_format: {e}")))?;
            Some(if p.ids.last() == Some(&tk.c.think) { r.thinking() } else { r })
        }
        _ => None,
    };
    // room for at least a short answer; the wording is the one clients know from llama.cpp
    if p.ids.len() + 64 > ctx { return Err(("exceed_context_size_error", format!("request ({} tokens) exceeds the available context size ({ctx} tokens), try increasing it", p.ids.len()))); }
    let max = match b.get("max_completion_tokens").or(b.get("max_tokens")) { None => usize::MAX, Some(v) => v.num().filter(|&n| n >= 1.0).ok_or_else(|| bad("'max_tokens' must be at least 1".into()))? as usize };
    Ok((p, sp, stops.into_iter().filter(|s| !s.is_empty()).collect(), max, rules))
}

/// Returns whether the connection can be used again.
fn chat(s: &mut TcpStream, rq: &Request, sh: &Shared, jobs: &Sender<Job>) -> std::io::Result<bool> {
    let _active = Count::new(&sh.active);
    let b = match std::str::from_utf8(&rq.body).map_err(|e| e.to_string()).and_then(J::parse) { Ok(b) => b, Err(e) => { reply(s, Some(rq), 400, &fail("invalid_request_error", &format!("bad JSON: {e}")))?; return Ok(rq.keep); } };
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
    if jobs.send(Job { begun: p.begun, schemas: p.schemas, ids: p.ids, base: p.base, start: p.start, stops, one_call, tools: p.tools, max, sp, rules, pictures: p.pictures, to, cancel: cancel.clone() }).is_err() { reply(s, Some(rq), 500, &fail("engine_error", "the engine has stopped"))?; return Ok(false); }
    let r = if stream { streamed(s, rq, &b, &events, &id, made, &model) } else { whole(s, rq, &events, &id, made, &model) };
    if !matches!(r, Ok(Some(_))) { cancel.store(true, SeqCst); } // the client left or cannot be written to
    r.map(|k| k.unwrap_or(false))
}

/// The next event, or None if the client went away or the engine died.
fn next(s: &TcpStream, ev: &Receiver<Event>, seen: &mut Instant) -> Option<Event> {
    loop {
        if seen.elapsed() > Duration::from_millis(250) { *seen = Instant::now(); if gone(s) { return None; } }
        match ev.recv_timeout(Duration::from_millis(250)) { Ok(e) => return Some(e), Err(RecvTimeoutError::Timeout) => {} Err(_) => return None }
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
    let (mut seen, mut n) = (Instant::now(), 0);
    loop {
        let Some(mut e) = next(s, ev, &mut seen) else { return Ok(None) };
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
        s.write_all(o.as_bytes())?;
    }
}

fn whole(s: &mut TcpStream, rq: &Request, ev: &Receiver<Event>, id: &str, made: u64, model: &str) -> std::io::Result<Option<bool>> {
    let (mut think, mut text, mut calls) = (String::new(), String::new(), vec![]);
    let mut seen = Instant::now();
    loop {
        match next(s, ev, &mut seen) {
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
    use super::{welcome, Report};

    #[test]
    fn timings_carries_draft_tokens() {
        let r = Report { finish: "stop", prompt: 100, cached: 40, written: 30, drafted: 12, accepted: 7, read_ms: 50.0, write_ms: 200.0 };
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
