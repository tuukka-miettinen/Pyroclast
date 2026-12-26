// `pyroclast ui`: a page in the browser to start and stop models, change their settings, check the PC and chat. This program only serves
// the page and looks after the engine, which runs as a process of its own (keeper.rs): it loads no model and never touches the card.
//
// The page can start programs and read file names, so nobody else may use it: it listens on 127.0.0.1 only, `allowed` refuses other
// web pages, and models are named by an id from our own scan, never by a path.
mod chats;
mod connect;
mod fetch;
mod hub;
mod insight;
mod jobs;
mod keeper;
mod models;
mod pc;
mod sensors;
mod settings;
mod watch;

use crate::json::{q, J};
use crate::server::{gone, read_request, reason, Request};
use keeper::{Do, Own, Phase, Start};
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the engine listens if nothing else is said, as in `serve`.
const PORTS: [u16; 2] = [8083, 8082];
const PORT: u16 = 8090;

/// What the page remembers: a folder with models that the user named, and the model that ran last (id and name). In ui.json.
#[derive(Default, Clone, PartialEq)]
struct Kept { folder: String, last: (String, String) }
/// The models that were found, and where was looked.
#[derive(Default)]
struct Scan { busy: bool, folders: Vec<PathBuf>, list: Vec<models::Found> }

pub struct Ui {
    port: u16,
    engine: Vec<u16>,
    /// The folder of pyroclast.ps1 and pyroclast.sh, with settings.json and logs.
    root: PathBuf,
    /// --models
    extra: Option<PathBuf>,
    card: Option<pc::Card>,
    keeper: Mutex<Sender<Do>>,
    own: Mutex<Own>, // before `seen`, if both are needed
    seen: Mutex<watch::Seen>,
    scan: Mutex<Scan>,
    kept: Mutex<Kept>,
    asked: Mutex<Option<Instant>>,
    connections: AtomicUsize,
    hub: hub::Hub,
    jobs: jobs::Jobs,
    /// Taken before `scan`, if both are needed.
    link: Mutex<connect::Link>,
}

pub fn run(a: &crate::Args) -> Result<(), String> {
    let port: u16 = a.num("port", PORT)?;
    let engine = match a.str("engine-port") { None => PORTS.to_vec(), Some(p) => p.split(',').map(|p| p.trim().parse().map_err(|_| format!("--engine-port: '{p}' is not a port"))).collect::<Result<_, _>>()? };
    let browser = match a.str("browser").unwrap_or("on") { "on" => true, "off" => false, x => return Err(format!("--browser {x}: it is on or off")) };
    // a script started an engine and wants it to be seen: no second page beside an open one, no window, and this program ends when it is not needed
    let aside = match a.str("aside").unwrap_or("off") { "on" => true, "off" => false, x => return Err(format!("--aside {x}: it is on or off")) };
    let extra = a.str("models").map(|d| std::path::absolute(d).ok().filter(|d| d.is_dir()).ok_or_else(|| format!("--models {d}: there is no such folder"))).transpose()?;
    let url = format!("http://127.0.0.1:{port}");
    let listen = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        // started a second time: show the page that is there
        Err(_) if there(port).is_some() => {
            let open = aside && there(port).is_some_and(|s| s.contains("\"open\":true"));
            println!("The page is there already: {url}");
            if browser && !open { pc::open(&url); }
            return Ok(());
        }
        Err(e) => return Err(format!("port {port}: {e}\nAnother program uses it. Choose another one with --port N")),
    };
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let root = exe.ancestors().find(|d| d.join("pyroclast.ps1").is_file() || d.join("pyroclast.sh").is_file()).or(exe.parent()).unwrap_or(&exe).to_path_buf();
    let (kept, link) = (Kept::load(&root), connect::Link::load(&root));
    let (tx, rx) = channel();
    let ui = Arc::new(Ui { port, engine, root, extra, card: pc::card(), keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::new(kept), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::new(link) });
    ui.jobs.load(&ui.root);
    let go = |name: &str, f: Box<dyn FnOnce() + Send>| std::thread::Builder::new().name(name.into()).spawn(f).map(|_| ()).map_err(|e| e.to_string());
    let u = ui.clone(); go("keeper", Box::new(move || keeper::run(&u, rx)))?;
    let u = ui.clone(); go("watch", Box::new(move || watch::run(&u)))?;
    let u = ui.clone(); go("downloads", Box::new(move || jobs::Jobs::run(&u)))?;
    rescan(&ui);
    if aside { let u = ui.clone(); go("aside", Box::new(move || leave(&u)))?; }
    println!("Pyroclast {}: {url}", crate::VERSION);
    if !aside { println!("This window belongs to the page. Closing it (or Ctrl+C) also stops the model that was started there."); }
    if browser && !pc::open(&url) { println!("No browser could be opened. Open the address above yourself."); }
    for s in listen.incoming() {
        let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
        if ui.connections.load(SeqCst) >= 64 { continue; } // dropping it closes it
        ui.connections.fetch_add(1, SeqCst);
        let u = ui.clone();
        if go("http", Box::new(move || { let _ = serve(s, &u); u.connections.fetch_sub(1, SeqCst); })).is_err() { ui.connections.fetch_sub(1, SeqCst); }
    }
    Ok(())
}

/// What our page on a port says, also one from before it knew /api/open.
fn there(port: u16) -> Option<String> { ["/api/open", "/api/state"].iter().find_map(|p| watch::ask(port, p).filter(|s| s.starts_with("{\"ui\":\"pyroclast\""))) }

/// Ends this program when nobody has had the page open for ten minutes, no engine runs and nothing is being downloaded.
fn leave(ui: &Ui) {
    let mut last = Instant::now();
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let needed = watch::open(ui) || ui.jobs.busy() || matches!(ui.own.lock().unwrap().phase, Phase::Loading | Phase::Ready) || ui.seen.lock().unwrap().up;
        if needed { last = Instant::now(); } else if last.elapsed() > Duration::from_secs(600) { std::process::exit(0); }
    }
}

impl Kept {
    fn load(root: &std::path::Path) -> Kept {
        let j = std::fs::read_to_string(root.join("ui.json")).ok().and_then(|t| J::parse(&t).ok()).unwrap_or(J::Null);
        let s = |k: &str| j.get(k).and_then(J::str).unwrap_or("").to_string();
        Kept { folder: s("folder"), last: (s("last_id"), s("last_name")) }
    }
    fn json(&self) -> String { format!("{{\n  \"folder\": {},\n  \"last_id\": {},\n  \"last_name\": {}\n}}", q(&self.folder), q(&self.last.0), q(&self.last.1)) }
}
impl Ui {
    fn remember(&self, change: impl FnOnce(&mut Kept)) {
        let mut k = self.kept.lock().unwrap();
        let before = k.clone();
        change(&mut k);
        if *k != before { let _ = settings::replace(&self.root.join("ui.json"), &k.json()); }
    }
    fn folders(&self) -> Vec<PathBuf> {
        let picked = self.kept.lock().unwrap().folder.clone();
        let mut all = models::usual();
        for f in self.extra.iter().cloned().chain((!picked.is_empty()).then(|| picked.into())) { if !all.contains(&f) { all.push(f); } }
        all
    }
    /// Where downloads go: the folder the user named, else the first of the usual ones, else a new one: beside Pyroclast's folder, as in the
    /// docs, or in it if it holds nothing but the program.
    fn store(&self) -> PathBuf {
        let picked = PathBuf::from(self.kept.lock().unwrap().folder.clone());
        if picked.is_dir() { return picked; }
        if let Some(f) = self.extra.iter().cloned().chain(models::usual()).next() { return f; }
        let beside = if self.root.join("pyroclast.ps1").is_file() || self.root.join("pyroclast.sh").is_file() { self.root.parent() } else { None };
        beside.unwrap_or(&self.root).join("models")
    }
    /// The card's memory and the PC's in GiB, 0 if not known.
    fn sizes(&self) -> (f64, f64) {
        let gib = (1u64 << 30) as f64;
        (self.card.as_ref().map_or(0.0, |c| (c.memory as f64 / gib).round()), pc::total_ram().map_or(0.0, |r| r as f64 / gib))
    }
    fn limits(&self) -> settings::Limits {
        let gib = (1u64 << 30) as f64;
        settings::Limits { cores: match crate::cpu::cores().len() { 0 => 16, n => n }, card: self.card.as_ref().filter(|c| c.memory > 0).map_or(999.0, |c| (c.memory as f64 / gib).round()), ram: pc::total_ram().map_or(999.0, |r| r as f64 / gib) }
    }
    /// Only what the scan found has an id, so nothing else can be started.
    fn found(&self, body: &J) -> Result<models::Found, String> {
        let id = body.get("id").and_then(J::str).unwrap_or("");
        self.scan.lock().unwrap().list.iter().find(|f| f.id == id).cloned().ok_or_else(|| "This model is no longer there. Look for models again.".into())
    }
    fn tell(&self, what: impl FnOnce(Sender<Result<(), String>>) -> Do) -> Result<(), String> {
        let (tx, rx) = channel();
        let dead = |_| "The engine's keeper has ended. Start this program again.".to_string();
        self.keeper.lock().unwrap().send(what(tx)).map_err(|_| dead(()))?;
        rx.recv().map_err(|_| dead(()))?
    }
    fn start(&self, f: &models::Found, undo: Option<settings::Chosen>) -> Result<(), String> {
        if !f.verdict.ok { return Err(f.verdict.why.clone()); }
        let s = Start { id: f.id.clone(), name: f.name.clone(), model: f.model(), key: f.key().into(), undo };
        self.tell(|t| Do::Start(Box::new(s), t))
    }
}

/// Looks for models in the background. A second one while the first is busy does nothing.
fn rescan(ui: &Arc<Ui>) {
    { let mut s = ui.scan.lock().unwrap(); if s.busy { return; } s.busy = true; }
    let u = ui.clone();
    let work = move || loop {
        let folders = u.folders();
        let list = models::scan(&folders);
        let again = u.folders() != folders; // another folder was named meanwhile
        let mut s = u.scan.lock().unwrap();
        (s.list, s.folders) = (list, folders);
        if !again { s.busy = false; drop(s); connect::sync(&u); return; }
    };
    if std::thread::Builder::new().name("scan".into()).spawn(work).is_err() { ui.scan.lock().unwrap().busy = false; }
}

// ---------------------------------------------------------------- the page and its questions
/// Only this page may ask. A web page elsewhere sends its own Origin with every request that changes something; a name that was pointed at
/// 127.0.0.1 (DNS rebinding) shows in Host. So Host must be this server's address, Origin the same if there is one, and without one
/// nothing can be changed.
fn allowed(q: &Request, port: u16) -> Result<(), &'static str> {
    let host = q.host.to_ascii_lowercase();
    if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") { return Err("this address does not belong to Pyroclast's page"); }
    match &q.origin {
        Some(o) if o.to_ascii_lowercase() == format!("http://{host}") => Ok(()),
        None if q.method == "GET" => Ok(()),
        _ => Err("only Pyroclast's own page may do this"),
    }
}

const NOBODY_ELSE: &str = "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\nCache-Control: no-store\r\n";
fn reply(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool) -> std::io::Result<()> {
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\n{NOBODY_ELSE}Connection: {}\r\n\r\n{body}", reason(code), body.len(), if keep { "keep-alive" } else { "close" }).as_bytes())
}

/// The engine inherits the connections that are open when it starts (on Windows), so closing ours would not end them: the page would wait
/// for the end of an answer for ever. Hence the shutdown.
fn serve(s: TcpStream, ui: &Arc<Ui>) -> std::io::Result<()> {
    let end = s.try_clone()?;
    let r = requests(s, ui);
    let _ = end.shutdown(std::net::Shutdown::Write);
    r
}
fn requests(mut s: TcpStream, ui: &Arc<Ui>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        let rq = match read_request(&mut r)? { Ok(q) => q, Err((code, why)) => return reply(&mut s, code, "text/plain", why, false) };
        if let Err(why) = allowed(&rq, ui.port) { return reply(&mut s, 403, "text/plain", why, false); }
        let file = match rq.path.as_str() {
            "/" => Some(("text/html", include_str!("page/index.html"))),
            "/ui.css" => Some(("text/css", include_str!("page/ui.css"))),
            "/ui.js" => Some(("text/javascript", include_str!("page/ui.js"))),
            "/get.js" => Some(("text/javascript", include_str!("page/get.js"))),
            "/chat.js" => Some(("text/javascript", include_str!("page/chat.js"))),
            "/icon.svg" => Some(("image/svg+xml", include_str!("page/icon.svg"))),
            _ => None,
        };
        match (rq.method.as_str(), file) {
            ("GET", Some((kind, text))) => reply(&mut s, 200, kind, text, rq.keep)?,
            ("POST", _) if rq.path == "/api/chat" => return relay(&mut s, &rq.body, ui.engine[0]),
            (m, _) => {
                let (code, body) = match answer(ui, m, &rq.path, &rq.body) { None => (404, "{\"error\":\"not found\"}".to_string()), Some(Ok(b)) => (200, b), Some(Err(e)) => (400, format!("{{\"error\":{}}}", q(&e))) };
                reply(&mut s, code, "application/json", &body, rq.keep)?
            }
        }
        if !rq.keep { return Ok(()); }
    }
}

/// The answers in JSON. None: there is no such question.
fn answer(ui: &Arc<Ui>, method: &str, path: &str, body: &[u8]) -> Option<Result<String, String>> {
    let sent = || std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(J::parse);
    let done = |r: Result<(), String>| r.map(|_| "{}".to_string());
    Some(match (method, path) {
        ("GET", "/api/state") => Ok(watch::state(ui)),
        ("POST", "/api/closed") => { *ui.asked.lock().unwrap() = None; Ok("{}".into()) }
        ("GET", "/api/open") => Ok(format!("{{\"ui\":\"pyroclast\",\"open\":{}}}", watch::open(ui))),
        ("GET", "/api/models") => {
            let speeds = watch::speeds(ui);
            let (picked, sizes) = (ui.kept.lock().unwrap().folder.clone(), ui.sizes());
            let s = ui.scan.lock().unwrap();
            let folders: Vec<String> = s.folders.iter().map(|f| format!("{{\"path\":{},\"picked\":{},\"there\":{}}}", q(&f.to_string_lossy()), !picked.is_empty() && *f == PathBuf::from(&picked), f.is_dir())).collect();
            let list: Vec<String> = s.list.iter().map(|f| f.json(&settings::load(&ui.root, f.key()), speeds.get(&f.name).and_then(|s| s.write).map(|w| w.1), sizes)).collect();
            Ok(format!("{{\"busy\":{},\"folders\":[{}],\"models\":[{}]}}", s.busy, folders.join(","), list.join(",")))
        }
        ("GET", "/api/get") => {
            let ((card, ram), store) = (ui.sizes(), ui.store());
            Ok(format!("{{\"offers\":{},\"jobs\":{},\"folder\":{},\"room\":{},\"curl\":{},\"card\":{card}}}", hub::Hub::offers(card, ram), ui.jobs.json(), q(&store.to_string_lossy()), hub::room(&store).map_or("null".into(), |r| r.to_string()), fetch::there()))
        }
        ("GET", "/api/get/jobs") => Ok(ui.jobs.json()),
        ("POST", "/api/get/search") => sent().and_then(|b| ui.hub.search(&b)),
        ("POST", "/api/get/project") => sent().and_then(|b| ui.hub.project(&b)),
        ("POST", "/api/get/plan") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.plan(&b, &ui.store(), card, ram) }),
        ("POST", "/api/get/start") => done(sent().and_then(|b| ui.hub.planned(&b)).and_then(|p| ui.jobs.add(&ui.root, p))),
        ("POST", "/api/get/change") => done(sent().and_then(|b| ui.jobs.change(&ui.root, &b))),
        ("GET", "/api/options") => Ok(settings::options(&ui.limits())),
        ("GET", "/api/checks") => Ok(format!("[{}]", pc::checks(&ui.folders(), &ui.store()).iter().map(|c| c.json()).collect::<Vec<_>>().join(","))),
        ("GET", "/api/opencode") => Ok(connect::state(ui)),
        ("POST", "/api/opencode") => done(sent().and_then(|b| connect::switch(ui, b.get("on").is_some_and(J::is_true)))),
        ("GET", "/api/log") => { let l = |n: &str| keeper::tail(&ui.root, n, 200).iter().map(|x| q(x)).collect::<Vec<_>>().join(","); Ok(format!("{{\"engine\":[{}],\"server\":[{}]}}", l("engine.log"), l("server.log"))) }
        ("GET", "/api/chats") => Ok(chats::list(&ui.root)),
        ("POST", "/api/chats/open") => sent().and_then(|b| chats::open(&ui.root, &b)),
        ("POST", "/api/chats/save") => done(sent().and_then(|b| chats::save(&ui.root, &b))),
        ("POST", "/api/chats/delete") => done(sent().and_then(|b| chats::delete(&ui.root, &b))),
        ("POST", "/api/start") => done(sent().and_then(|b| ui.found(&b)).and_then(|f| ui.start(&f, None))),
        ("POST", "/api/stop") => done(ui.tell(Do::Stop)),
        ("POST", "/api/scan") => { rescan(ui); Ok("{}".into()) }
        ("POST", "/api/folder") => done(sent().and_then(|b| {
            let path = b.get("path").and_then(J::str).unwrap_or("").trim().trim_matches('"').to_string();
            if !path.is_empty() && !(PathBuf::from(&path).is_absolute() && PathBuf::from(&path).is_dir()) { return Err("There is no such folder. Write the whole path, as the address bar of the file manager shows it.".into()); }
            ui.remember(|k| k.folder = path);
            rescan(ui);
            Ok(())
        })),
        ("POST", "/api/settings") => done(sent().and_then(|b| {
            let f = ui.found(&b)?;
            let old = settings::load(&ui.root, f.key());
            let new = settings::check(b.get("values").unwrap_or(&J::Null), f.verdict.kind.who(), &old, &ui.limits())?;
            settings::save(&ui.root, f.key(), &new)?;
            let runs = { let o = ui.own.lock().unwrap(); matches!(o.phase, Phase::Loading | Phase::Ready) && o.what.id == f.id } || { let s = ui.seen.lock().unwrap(); s.theirs().is_some() && s.name == f.name };
            if b.get("restart").is_some_and(J::is_true) && runs { ui.start(&f, Some(old)) } else { Ok(()) }
        })),
        _ => return None,
    })
}

/// Hands a chat request to the engine and its answer back as it comes. If the page goes away, so does the request.
fn relay(s: &mut TcpStream, body: &[u8], port: u16) -> std::io::Result<()> {
    let Some(mut e) = watch::connect(port) else { return reply(s, 503, "application/json", "{\"error\":\"No model is running.\"}", false) };
    e.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes())?;
    e.write_all(body)?;
    e.set_read_timeout(Some(Duration::from_millis(250)))?;
    let mut b = [0u8; 16 << 10];
    loop {
        match e.read(&mut b) {
            Ok(0) => return Ok(()),
            Ok(n) => s.write_all(&b[..n])?,
            Err(x) if matches!(x.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => if gone(s) { return Ok(()); },
            Err(x) => return Err(x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ask(method: &str, host: &str, origin: Option<&str>) -> bool { allowed(&Request { method: method.into(), path: "/".into(), origin: origin.map(|o| o.into()), host: host.into(), keep: true, body: vec![] }, 8090).is_ok() }

    #[test] fn only_the_own_page() {
        for h in ["127.0.0.1:8090", "localhost:8090", "LOCALHOST:8090"] { assert!(ask("GET", h, None), "{h}"); }
        for h in ["", "127.0.0.1", "127.0.0.1:8091", "evil.example:8090", "127.0.0.1.evil.example:8090", "localhost.evil.example:8090", "192.168.1.5:8090", "[::1]:8090"] { assert!(!ask("GET", h, None), "{h}"); }
        for (h, o) in [("127.0.0.1:8090", "http://127.0.0.1:8090"), ("localhost:8090", "http://localhost:8090")] { assert!(ask("POST", h, Some(o)) && ask("GET", h, Some(o)), "{o}"); }
        assert!(!ask("POST", "127.0.0.1:8090", None)); // a browser always says where a POST comes from
        for o in ["null", "https://evil.example", "http://127.0.0.1", "http://127.0.0.1:3000", "https://127.0.0.1:8090", "http://localhost:8090", "http://127.0.0.1:8090.evil.example", ""] {
            assert!(!ask("POST", "127.0.0.1:8090", Some(o)) && !ask("GET", "127.0.0.1:8090", Some(o)), "{o}");
        }
        assert!(!ask("OPTIONS", "127.0.0.1:8090", None));
    }
    #[test] fn starts_only_what_was_found() {
        let (tx, _rx) = channel();
        let verdict = models::Verdict { kind: models::Kind::Muse, ok: false, why: "no".into(), detail: String::new() };
        let one = models::Found { id: "00ff".into(), file: "m.gguf".into(), name: "m".into(), title: "m".into(), quant: String::new(), bits: None, bytes: 1, known: None, pictures: false, verdict };
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-none", std::process::id()));
        let ui = Arc::new(Ui { port: 1, engine: vec![1], root, extra: None, card: None, keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::new(Scan { list: vec![one], ..Scan::default() }), kept: Mutex::default(), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::default() });
        let start = |b: &str| answer(&ui, "POST", "/api/start", b.as_bytes()).unwrap().unwrap_err();
        for b in [r#"{"id":"C:\\Windows\\notepad.exe"}"#, r#"{"id":"m.gguf"}"#, r#"{"id":"../m"}"#, r#"{"id":""}"#, r#"{"path":"m.gguf"}"#, "{}"] { assert!(start(b).contains("no longer there"), "{b}"); }
        assert_eq!(start(r#"{"id":"00ff"}"#), "no"); // found, but it cannot run
        assert!(answer(&ui, "POST", "/api/folder", br#"{"path":"models"}"#).unwrap().is_err()); // no relative paths
        assert!(answer(&ui, "GET", "/api/start", b"{}").is_none() && answer(&ui, "GET", "/ui.json", b"").is_none());
    }
}
