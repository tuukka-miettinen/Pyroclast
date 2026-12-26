// The engine as a child process: one thread starts it, notices when it ends and stops it. An engine that
// somebody else started it only touches if that is this very program too (pyroclast.ps1, opencode). The logs go where pyroclast.ps1 puts them.
use super::{settings, watch, Ui};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Phase { None, Loading, Ready, Crashed }
/// What the page may know about our child. `why`: what it said before it ended; `note`: what we did about that.
#[derive(Clone)]
pub struct Own { pub phase: Phase, pub what: Start, pub since: Instant, pub why: String, pub note: String, /// counts the starts
    pub serial: u64, pub pid: u32 }
impl Default for Own { fn default() -> Own { Own { phase: Phase::None, what: Start::default(), since: Instant::now(), why: String::new(), note: String::new(), serial: 0, pid: 0 } } }

/// `model`: what follows --model. `key`: its name in settings.json. `undo`: the settings before, if new ones are being tried.
#[derive(Clone, Default)]
pub struct Start { pub id: String, pub name: String, pub model: String, pub key: String, pub undo: Option<settings::Chosen> }
pub enum Do { Start(Box<Start>, Sender<Result<(), String>>), Stop(Sender<Result<(), String>>) }

const LAST: usize = 14; // lines of the log that are shown when it has crashed

/// Runs for as long as the program: on Linux the child ends with the thread that started it.
pub fn run(ui: &Ui, todo: Receiver<Do>) {
    let mut child: Option<Child> = None;
    loop {
        match todo.recv_timeout(Duration::from_millis(250)) {
            Ok(Do::Start(s, tell)) => { stop(&mut child); let r = end_theirs(ui).and_then(|_| start(ui, *s, String::new(), &mut child)); if r.is_err() { ui.own.lock().unwrap().phase = Phase::None; } let _ = tell.send(r); }
            Ok(Do::Stop(tell)) => {
                // after a crash this puts the message away
                let mut own = ui.own.lock().unwrap();
                let ours = child.is_some() || own.phase == Phase::Crashed;
                if ours { own.phase = Phase::None; }
                drop(own);
                let r = if ours { Ok(()) } else { end_theirs(ui).and_then(|any| if any { Ok(()) } else { Err("Nothing that this page can stop is running.".into()) }) };
                stop(&mut child);
                let _ = tell.send(r);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return stop(&mut child),
        }
        let Some(Ok(Some(code))) = child.as_mut().map(|c| c.try_wait()) else { continue };
        child = None;
        // pyroclast.ps1 or opencode stopped it to start another one: that is no crash
        if super::pc::sent_away(&code) { ui.own.lock().unwrap().phase = Phase::None; continue; }
        let why = reason(&tail(&ui.root, "engine.log", 200)).unwrap_or_else(|| format!("It ended without a word ({code})."));
        let own = ui.own.lock().unwrap().clone();
        // new settings it does not start with: back to those before
        if let (Phase::Loading, Some(old)) = (own.phase, own.what.undo.clone()) {
            let again = settings::save(&ui.root, &own.what.key, &old).and_then(|_| start(ui, Start { undo: None, ..own.what }, format!("The model did not start with the new settings, so the ones before are back. Reason: {why}"), &mut child));
            if again.is_ok() { continue; }
        }
        let mut own = ui.own.lock().unwrap();
        (own.phase, own.why) = (Phase::Crashed, why);
    }
}

/// Ends an engine that a script started, if there is one. Whether there was one.
fn end_theirs(ui: &Ui) -> Result<bool, String> {
    let Some(pid) = ui.seen.lock().unwrap().theirs() else { return Ok(false) };
    super::pc::end(pid)?;
    watch::gone(&mut ui.seen.lock().unwrap());
    Ok(true)
}
fn stop(child: &mut Option<Child>) { if let Some(mut c) = child.take() { let _ = c.kill(); let _ = c.wait(); } }

fn start(ui: &Ui, what: Start, note: String, child: &mut Option<Child>) -> Result<(), String> {
    for &p in &ui.engine {
        match watch::ask(p, "/health") {
            Some(b) if watch::ours(&b).is_some() => return Err("Pyroclast is running already, started in another way. Stop it there first: two do not fit on the card.".into()),
            Some(_) => return Err(format!("Another program uses port {p}, which Pyroclast needs. Close that program first.")),
            None => {}
        }
    }
    let logs = ui.root.join("logs");
    let file = |n: &str| { let f = logs.join(format!("{n}.log")); let _ = std::fs::rename(&f, logs.join(format!("{n}.prev.log"))); std::fs::File::create(&f).map_err(|e| format!("{}: {e}", f.display())) };
    std::fs::create_dir_all(&logs).map_err(|e| format!("{}: {e}", logs.display()))?;
    let (out, err) = (file("server")?, file("engine")?);
    // PYROCLAST_UI_ENGINE: another program in place of this one, its words separated by |, for tests without a graphics card
    let other = std::env::var("PYROCLAST_UI_ENGINE").unwrap_or_default();
    let mut c = if other.is_empty() { Command::new(std::env::current_exe().map_err(|e| e.to_string())?) } else { let mut w = other.split('|'); let mut c = Command::new(w.next().unwrap_or_default()); c.args(w); c };
    c.args(["serve", "--model", &what.model]).args(settings::args(&settings::load(&ui.root, &what.key)));
    if ui.engine != super::PORTS { c.args(["--port", &ui.engine.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(",")]); }
    c.current_dir(&ui.root).stdin(Stdio::null()).stdout(out).stderr(err);
    super::pc::prepare(&mut c);
    let new = c.spawn().map_err(|e| format!("the engine could not be started: {e}"))?;
    super::pc::leash(&new);
    let pid = new.id();
    *child = Some(new);
    ui.remember(|k| k.last = (what.id.clone(), what.name.clone()));
    let mut own = ui.own.lock().unwrap();
    watch::gone(&mut ui.seen.lock().unwrap()); // what is known is about the one before
    *own = Own { phase: Phase::Loading, what, since: Instant::now(), why: String::new(), note, serial: own.serial + 1, pid };
    Ok(())
}

/// The last lines of a log, without colours.
pub fn tail(root: &Path, name: &str, lines: usize) -> Vec<String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut b = vec![];
    if let Ok(mut f) = std::fs::File::open(root.join("logs").join(name)) {
        let n = f.metadata().map_or(0, |m| m.len());
        let _ = f.seek(SeekFrom::Start(n.saturating_sub(64 << 10))).and_then(|_| f.take(64 << 10).read_to_end(&mut b));
    }
    let text = String::from_utf8_lossy(&b);
    let all: Vec<String> = text.lines().map(bare).filter(|l| !l.trim().is_empty()).collect();
    all[all.len().saturating_sub(lines)..].to_vec()
}
/// Without escape sequences such as \x1b[31m.
fn bare(l: &str) -> String {
    let mut out = String::new();
    let mut c = l.trim_end().chars();
    while let Some(x) = c.next() {
        if x == '\x1b' { if c.next() == Some('[') { for y in c.by_ref() { if ('@'..='~').contains(&y) { break; } } } } else if !x.is_control() || x == '\t' { out.push(x); }
    }
    out
}
/// The line that says why it ended: the last one with an error, or else the last one.
fn reason(log: &[String]) -> Option<String> {
    let log: Vec<&String> = log.iter().filter(|l| !l.trim_start().starts_with("note:")).collect();
    log.iter().rev().find(|l| { let l = l.to_lowercase(); l.contains("error") || l.contains("failed") || l.contains("not enough") }).or(log.last()).map(|l| l.trim().to_string())
}
/// What the page shows of the log when the engine has crashed.
pub fn last_words(root: &Path) -> Vec<String> { tail(root, "engine.log", LAST) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn finds_the_reason() {
        let l = |s: &str| s.lines().map(bare).collect::<Vec<_>>();
        assert_eq!(bare("\x1b[1;31mred\x1b[0m and\x07 plain  "), "red and plain");
        assert_eq!(reason(&l("Pyroclast 1\n  not enough VRAM for the model: x\n  bye")).unwrap(), "not enough VRAM for the model: x");
        assert_eq!(reason(&l("thread 'main' panicked at src/hip.rs:85:9:\nHIP kernel launch failed: x (719)\nnote: run with `RUST_BACKTRACE=1`")).unwrap(), "HIP kernel launch failed: x (719)");
        assert_eq!(reason(&l("port 8083: in use\nnote: x")).unwrap(), "port 8083: in use");
        assert_eq!(reason(&[]), None);
    }
}
