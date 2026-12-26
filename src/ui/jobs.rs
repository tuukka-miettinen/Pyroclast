// The downloads: one model after another, in a thread of its own. The list is kept in downloads.json, so what was not complete when the
// program ended is there the next time and goes on when the user says so.
use super::fetch::{self, End, Item};
use super::{hub, models, settings, Ui};
use crate::json::{q, J};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Now { Waiting, Loading, Paused, Failed, Done }
struct Job {
    n: u64, title: String, project: String, items: Vec<Item>, now: Now, why: String,
    got: Arc<AtomicU64>, stop: Arc<AtomicBool>, checking: Arc<AtomicBool>,
    /// The last seconds, for the speed.
    past: std::collections::VecDeque<(Instant, u64)>,
}
#[derive(Default)]
pub struct Jobs { list: Mutex<Vec<Job>>, count: AtomicU64 }

const FILE: &str = "downloads.json";
/// Whether two lists of files are the same download.
fn same(a: &[Item], b: &[Item]) -> bool { a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.to == b.to) }

impl Job {
    fn new(n: u64, title: String, project: String, items: Vec<Item>, now: Now) -> Job {
        let got = items.iter().map(|i| fetch::done(i)).sum();
        Job { n, title, project, items, now, why: String::new(), got: Arc::new(AtomicU64::new(got)), stop: Arc::default(), checking: Arc::default(), past: Default::default() }
    }
    fn json(&self) -> String {
        let (all, got) = (self.items.iter().map(|i| i.bytes).sum::<u64>(), self.got.load(SeqCst));
        let speed = match (self.past.front(), self.past.back()) { (Some(a), Some(b)) if self.now == Now::Loading && b.0 > a.0 => b.1.saturating_sub(a.1) as f64 / (b.0 - a.0).as_secs_f64(), _ => 0.0 };
        let now = match self.now { Now::Loading if self.checking.load(SeqCst) => "checking", Now::Loading if self.stop.load(SeqCst) => "pausing", Now::Loading => "loading", Now::Waiting => "waiting", Now::Paused => "paused", Now::Failed => "failed", Now::Done => "done" };
        format!("{{\"job\":{},\"title\":{},\"project\":{},\"now\":\"{now}\",\"why\":{},\"bytes\":{all},\"got\":{},\"speed\":{speed:.0},\"model\":{},\"folder\":{}}}", self.n, q(&self.title), q(&self.project), q(&self.why), got.min(all), q(&models::id(&self.items[0].to)), q(&self.items[0].to.parent().unwrap_or(Path::new("")).to_string_lossy()))
    }
}

impl Jobs {
    pub fn json(&self) -> String { format!("[{}]", self.list.lock().unwrap().iter().map(Job::json).collect::<Vec<_>>().join(",")) }
    /// Whether something is being downloaded or about to be.
    pub fn busy(&self) -> bool { self.list.lock().unwrap().iter().any(|j| matches!(j.now, Now::Waiting | Now::Loading)) }

    pub fn load(&self, root: &Path) {
        let Some(j) = std::fs::read_to_string(root.join(FILE)).ok().and_then(|t| J::parse(&t).ok()) else { return };
        let mut list = self.list.lock().unwrap();
        for x in j.arr() {
            let s = |x: &J, k: &str| x.get(k).and_then(J::str).unwrap_or("").to_string();
            let items: Vec<Item> = x.get("files").map_or(&[][..], |f| f.arr()).iter().filter_map(|f| Some(Item { url: s(f, "url"), to: PathBuf::from(s(f, "to")), bytes: f.get("bytes")?.num()? as u64, sha: s(f, "sha") })).collect();
            if items.is_empty() || !items.iter().all(|i| hub::ours(&i.url) && i.to.is_absolute() && i.bytes > 0) { continue; }
            list.push(Job::new(self.count.fetch_add(1, SeqCst) + 1, s(x, "title"), s(x, "project"), items, Now::Paused));
        }
    }
    fn save(&self, root: &Path, list: &[Job]) {
        let all: Vec<String> = list.iter().filter(|j| j.now != Now::Done).map(|j| {
            let files: Vec<String> = j.items.iter().map(|i| format!("{{\"url\":{},\"to\":{},\"bytes\":{},\"sha\":{}}}", q(&i.url), q(&i.to.to_string_lossy()), i.bytes, q(&i.sha))).collect();
            format!("{{\"title\":{},\"project\":{},\"files\":[\n  {}]}}", q(&j.title), q(&j.project), files.join(",\n  "))
        }).collect();
        if all.is_empty() { let _ = std::fs::remove_file(root.join(FILE)); } else { let _ = settings::replace(&root.join(FILE), &format!("[{}]", all.join(",\n"))); }
    }

    pub fn add(&self, root: &Path, p: hub::Plan) -> Result<(), String> {
        p.may()?;
        let mut list = self.list.lock().unwrap();
        if let Some(j) = list.iter_mut().find(|j| same(&j.items, &p.items) && j.now != Now::Done) {
            if matches!(j.now, Now::Paused | Now::Failed) { (j.items, j.now, j.why) = (p.items, Now::Waiting, String::new()); }
            return Ok(());
        }
        list.retain(|j| !same(&j.items, &p.items));
        list.push(Job::new(self.count.fetch_add(1, SeqCst) + 1, p.title.clone(), p.repo().into(), p.items, Now::Waiting));
        self.save(root, &list);
        Ok(())
    }
    pub fn change(&self, root: &Path, b: &J) -> Result<(), String> {
        let n = b.get("job").and_then(J::num).unwrap_or(0.0) as u64;
        let mut list = self.list.lock().unwrap();
        let at = list.iter().position(|j| j.n == n).ok_or("This download is no longer in the list.")?;
        let j = &mut list[at];
        match b.get("do").and_then(J::str).unwrap_or("") {
            "pause" => { j.stop.store(true, SeqCst); if j.now == Now::Waiting { j.now = Now::Paused; } }
            "go" => if matches!(j.now, Now::Paused | Now::Failed) { (j.now, j.why) = (Now::Waiting, String::new()); },
            // takes it out of the list, and what is not complete off the drive
            "drop" => {
                if j.now == Now::Loading { return Err("Pause the download first.".into()); }
                if j.now != Now::Done { for i in &j.items { fetch::forget(i); } }
                list.remove(at);
                self.save(root, &list);
            }
            _ => return Err("not understood".into()),
        }
        Ok(())
    }

    /// Works off the list, for as long as the program runs.
    pub fn run(ui: &Arc<Ui>) {
        let me = &ui.jobs;
        loop {
            std::thread::sleep(Duration::from_millis(250));
            let next = {
                let mut list = me.list.lock().unwrap();
                list.iter_mut().find(|j| j.now == Now::Waiting).map(|j| { j.now = Now::Loading; j.stop.store(false, SeqCst); j.got.store(0, SeqCst); j.past.clear(); (j.n, j.items.clone(), j.got.clone(), j.stop.clone(), j.checking.clone()) })
            };
            let Some((n, items, got, stop, checking)) = next else { continue };
            // the files that are complete or begun count from the start
            let ahead: u64 = items.iter().map(fetch::done).sum();
            got.store(ahead, SeqCst);
            let ended = AtomicBool::new(false);
            let r = std::thread::scope(|s| {
                s.spawn(|| while !ended.load(SeqCst) {
                    if let Some(j) = me.list.lock().unwrap().iter_mut().find(|j| j.n == n) { j.past.push_back((Instant::now(), got.load(SeqCst))); if j.past.len() > 16 { j.past.pop_front(); } }
                    std::thread::sleep(Duration::from_millis(500));
                });
                let r = items.iter().try_for_each(|i| { got.fetch_sub(fetch::done(i), SeqCst); fetch::file(i, &stop, &got, &checking) });
                ended.store(true, SeqCst);
                r
            });
            let mut list = me.list.lock().unwrap();
            if let Some(j) = list.iter_mut().find(|j| j.n == n) {
                (j.now, j.why) = match r { Ok(()) => (Now::Done, String::new()), Err(End::Stopped) => (Now::Paused, String::new()), Err(End::Failed(e)) => (Now::Failed, e) };
                let now: u64 = items.iter().map(fetch::done).sum();
                j.got.store(now, SeqCst);
            }
            me.save(&ui.root, &list);
            let done = list.iter().any(|j| j.n == n && j.now == Now::Done);
            drop(list);
            if done { super::rescan(ui); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn keeps_what_is_not_done() {
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-jobs", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let item = |n: &str| Item { url: format!("{}/a/b/resolve/main/{n}", hub::site()), to: root.join(n), bytes: 10, sha: String::new() };
        let a = Jobs::default();
        a.list.lock().unwrap().push(Job::new(1, "T \"x\"".into(), "a/b".into(), vec![item("m.gguf"), item("n.gguf")], Now::Loading));
        a.list.lock().unwrap().push(Job::new(2, "done".into(), "a/b".into(), vec![item("d.gguf")], Now::Done));
        a.save(&root, &a.list.lock().unwrap());
        let b = Jobs::default();
        b.load(&root);
        { let l = b.list.lock().unwrap(); assert!(l.len() == 1 && l[0].title == "T \"x\"" && l[0].now == Now::Paused && l[0].items == [item("m.gguf"), item("n.gguf")]); }
        // an address of another site is not taken over
        std::fs::write(root.join(FILE), r#"[{"title":"x","project":"y","files":[{"url":"https://evil.example/a/resolve/main/x","to":"C:\\x.gguf","bytes":1,"sha":""}]}]"#).unwrap();
        let c = Jobs::default();
        c.load(&root);
        assert!(c.list.lock().unwrap().is_empty());
        b.change(&root, &J::parse(r#"{"job":1,"do":"drop"}"#).unwrap()).unwrap();
        assert!(!root.join(FILE).exists() && !b.busy());
        let _ = std::fs::remove_dir_all(&root);
    }
}
