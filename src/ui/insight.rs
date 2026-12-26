// What the page makes of the numbers: the engine's log lines, what limits the speed right now, and the lines
// that are good to know.
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const MOVER: &str = if cfg!(windows) { "Windows" } else { "The driver" };

/// One answer as the server logs it: "read 302 of 402 tokens in 2.68 s | wrote 55 at 27.8 tok/s, 1.83 per pass, 39% of experts in VRAM".
#[derive(Debug, PartialEq)]
pub struct Answer { pub wrote: f64, pub speed: f64, pub step: f64, pub hit: Option<f64> }
fn answer(line: &str) -> Option<Answer> {
    if !line.contains("read ") { return None; }
    let rest = line.split_once("| wrote ")?.1;
    let (wrote, rest) = rest.split_once(" at ")?;
    let (speed, rest) = rest.split_once(" tok/s, ")?;
    let (step, rest) = rest.split_once(" per pass")?;
    let hit = rest.strip_prefix(", ").and_then(|r| r.split_once("% of experts")).and_then(|x| x.0.parse::<f64>().ok()).map(|x| x / 100.0);
    Some(Answer { wrote: wrote.parse().ok()?, speed: speed.parse().ok()?, step: step.parse().ok()?, hit })
}

/// What the logs of one engine have said so far. `hit`: which part of the experts used was on the card; `step`: tokens per step;
/// `peak`: the fastest answer; `weights`: GiB of the model that lie on the card all the time.
#[derive(Clone, Default, Debug)]
pub struct Log { at: [u64; 2], pub answers: usize, pub step: Option<f64>, pub hit: Option<f64>, pub peak: f64, pub weights: f64, pub stage: Option<&'static str> }
impl Log {
    /// Reads what is new in logs/engine.log and logs/server.log.
    pub fn follow(&mut self, root: &Path) {
        for (i, name) in ["engine.log", "server.log"].iter().enumerate() {
            for l in new_lines(&root.join("logs").join(name), &mut self.at[i]).lines() { self.line(l); }
        }
    }
    fn line(&mut self, l: &str) {
        if let Some(a) = answer(l) {
            self.answers += 1;
            if a.wrote >= 20.0 { (self.step, self.hit) = (Some(a.step), a.hit); }
            if a.wrote >= 100.0 { self.peak = self.peak.max(a.speed); }
        } else if l.contains("weights loaded after") {
            self.weights = l.split_once('(').and_then(|x| x.1.split_once(" GiB in VRAM")).and_then(|x| x.0.parse().ok()).unwrap_or(0.0);
            self.stage = Some("Preparing the experts and the chat memory");
        } else if l.contains("page-locked") && self.stage.is_none() { self.stage = Some("Loading the model into RAM and onto the card"); }
    }
}
/// Whole lines after `at`, which moves on.
fn new_lines(file: &Path, at: &mut u64) -> String {
    let mut b = vec![];
    if let Ok(mut f) = std::fs::File::open(file) {
        if f.metadata().map_or(0, |m| m.len()) < *at { *at = 0; } // a new file
        let _ = f.seek(SeekFrom::Start(*at)).and_then(|_| f.take(16 << 20).read_to_end(&mut b));
    }
    b.truncate(b.iter().rposition(|&c| c == b'\n').map_or(0, |i| i + 1));
    *at += b.len() as u64;
    String::from_utf8_lossy(&b).into_owned()
}

/// Everything `verdict` and `facts` look at. Sizes in GiB. `left`: graphics memory of ours that left the card and turned up in RAM.
#[derive(Clone, Default)]
pub struct Facts<'a> {
    pub loading: bool, pub stage: &'a str, pub doing: &'a str, pub since: f64, pub left: f64, pub hot: Option<u32>, pub load: Option<u32>, pub ram_free: Option<f64>,
    pub fit: usize, pub experts: usize, pub hit: Option<f64>, pub step: Option<f64>,
    pub wrote: f64, pub read: f64, pub kept: f64, pub energy: f64, pub peak: f64, pub card_free: Option<f64>, pub wrote_last: bool, pub pictures: bool,
}

/// How good or bad it is (good, plain, warn or bad), a headline and an explanation, from the numbers alone. The first match wins, the
/// most harmful first.
pub fn verdict(f: &Facts) -> (&'static str, String, String) {
    let say = |c, a: &str, b: String| (c, a.to_string(), b);
    if f.loading { return say("plain", "Loading the model", f.stage.into()); }
    if f.left > 1.0 { return say("bad", "Graphics memory is full", format!("{MOVER} moved {:.1} GiB of Pyroclast's graphics memory to the much slower RAM. Close games and videos. If it stays slow, restart Pyroclast.", f.left)); }
    if let Some(h) = f.hot.filter(|&h| h >= 108) { return say("bad", "The graphics card is too hot", format!("Its hottest spot has {h} °C, close to the limit of 110. The card slows itself down to cool off.")); }
    if let Some(r) = f.ram_free.filter(|&r| r < 1.5) { return say("bad", "RAM is almost full", format!("Only {r:.1} GiB are left, which can slow down the whole PC. Close other programs.")); }
    if f.doing == "idle" { return say("good", "Nothing, Pyroclast is waiting for you", "Send a message, and this shows what limits the speed while it works.".into()); }
    if f.doing == "reading" {
        if f.since < 1.5 { return say("plain", "Nothing worth mentioning", "Short prompts are read in a fraction of a second.".into()); }
        // without a sensor there is nothing to say about the load
        let Some(load) = f.load else { return say("plain", "Reading the prompt", "How busy the graphics card is cannot be read on this PC.".into()) };
        if load >= 85 { return say("plain", "The graphics card", format!("It is {load}% busy with the prompt, which is as it should be: nothing else holds it up.")); }
        return say("warn", "The way from RAM to the card", format!("The card is {load}% busy. The rest of the time it waits for experts that have to be copied over from RAM."));
    }
    if f.experts == 0 { return say("plain", "The graphics card's memory", "The whole model is on the card and is read from its memory for every step. Nothing has to come from RAM.".into()); }
    let Some(hit) = f.hit else { return say("plain", "Getting to know your topic", format!("{:.0}% of the experts fit on the card. The ones your topic needs are moving there now, so the speed climbs during the first answer.", 100.0 * f.fit as f64 / f.experts as f64)) };
    if hit < 0.98 { return say(if hit < 0.8 { "warn" } else { "plain" }, "Experts that are not on the card", format!("In the last answer, {:.0} of 100 experts were not on the card. The processor calculates those from RAM, and the card waits for it.", 100.0 * (1.0 - hit))); }
    if let Some(s) = f.step.filter(|&s| s > 0.0 && s < 1.5) { return say("warn", "Hard to guess", format!("Only {s:.1} tokens per step in the last answer: few of the words guessed ahead were right. Normal for creative text.")); }
    say("good", "The graphics card itself", "Nearly all the experts it needs are on the card. This is about as fast as it gets.".into())
}

/// 1234567 as 1.2M, 45678 as 46K, 1234 as 1,234.
fn count(n: f64) -> String { if n >= 1e6 { format!("{:.1}M", n / 1e6) } else if n >= 1e4 { format!("{:.0}K", n / 1e3) } else { commas(n) } }
fn commas(n: f64) -> String {
    let s = format!("{n:.0}");
    s.chars().enumerate().fold(String::new(), |mut o, (i, c)| { if i > 0 && (s.len() - i) % 3 == 0 { o.push(','); } o.push(c); o })
}
fn span(s: f64) -> String { let n = s as u64; if n >= 3600 { format!("{} h {} min", n / 3600, n % 3600 / 60) } else if n >= 60 { format!("{} min {} s", n / 60, n % 60) } else { format!("{s:.0} s") } }

pub fn facts(f: &Facts) -> Vec<String> {
    let mut o = vec![];
    if f.wrote > 0.0 { o.push(format!("Pyroclast wrote {} tokens since it started, about {} words or {}.", count(f.wrote), count(f.wrote * 0.75), if f.wrote < 600.0 { "one book page".into() } else { format!("{:.0} book pages", f.wrote * 0.75 / 300.0) })); }
    if f.kept > 0.0 { o.push(format!("{} prompt tokens did not have to be read again, because Pyroclast remembered them from the message before ({:.0}%).", count(f.kept), 100.0 * f.kept / (f.kept + f.read))); }
    if f.energy >= 0.1 { o.push(format!("The graphics card used {:.1} Wh since this page's program was started, as much as a 10 W LED lamp in {}.", f.energy, span(f.energy * 360.0))); }
    if f.peak > 0.0 { o.push(format!("The fastest answer so far was written at {:.0} tokens per second. People read about 5.", f.peak)); }
    if f.experts > 0 { o.push(format!("{} of the model's {} experts are on the card at a time. They swap places all the time to follow the topic.", commas(f.fit as f64), commas(f.experts as f64))); }
    if let Some(free) = f.card_free { o.push(format!("{free:.1} GiB of graphics memory are free. A game that needs more than that slows Pyroclast down.")); }
    if let Some(s) = f.step.filter(|_| f.wrote_last) { o.push(format!("Pyroclast guesses the next words and checks them all at once. In the last answer that gave {s:.1} tokens per step instead of 1.")); }
    if f.pictures { o.push("This model can look at pictures: attach one in your chat program.".into()); }
    o.push("Nothing you write leaves this PC. Closing this page in the browser does not stop the model.".into());
    o
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn reads_the_log() {
        let a = |s: &str| answer(s);
        assert_eq!(a("15:20:51Z read 302 of 302 tokens in 2.68 s | wrote 55 at 27.8 tok/s, 1.83 per pass, 39% of experts in VRAM | tool_calls"), Some(Answer { wrote: 55.0, speed: 27.8, step: 1.83, hit: Some(0.39) }));
        assert_eq!(a("15:20:51Z [2] read 5 of 900 tokens in 0.05 s (conversation restored) | wrote 300 at 240.1 tok/s, 2.90 per pass | 1 picture(s) | stop"), Some(Answer { wrote: 300.0, speed: 240.1, step: 2.9, hit: None }));
        assert_eq!(a("listening on http://127.0.0.1:8083/v1"), None);
        let mut l = Log::default();
        for x in ["  page-locked 0.7 GiB of RAM in 0.1 s", "  weights loaded after 5.4 s (7.74 GiB in VRAM)", "  page-locked 73.7 GiB of RAM in 6.7 s"] { l.line(x); }
        assert_eq!((l.weights, l.stage), (7.74, Some("Preparing the experts and the chat memory")));
        l.line("x read 3 of 3 tokens in 0.1 s | wrote 5 at 9.0 tok/s, 1.00 per pass, 10% of experts in VRAM | stop");
        assert_eq!((l.answers, l.hit), (1, None)); // too short to say anything
    }
    #[test] fn follows_a_log() {
        let f = std::env::temp_dir().join(format!("pyroclast-ui-{}-log", std::process::id()));
        std::fs::write(&f, "one\ntw").unwrap();
        let mut at = 0;
        assert_eq!(new_lines(&f, &mut at), "one\n");
        std::fs::write(&f, "one\ntwo\n").unwrap();
        assert_eq!(new_lines(&f, &mut at), "two\n");
        std::fs::write(&f, "new\n").unwrap();
        assert_eq!(new_lines(&f, &mut at), "new\n");
        let _ = std::fs::remove_file(&f);
    }
    #[test] fn judges_what_limits_the_speed() {
        let w = Facts { doing: "writing", fit: 6000, experts: 10000, hit: Some(0.7), step: Some(2.5), load: Some(90), ..Facts::default() };
        let v = |f: Facts| { let v = verdict(&f); (v.0, v.1) };
        assert_eq!(v(w.clone()), ("warn", "Experts that are not on the card".into()));
        assert_eq!(v(Facts { hit: Some(0.9), ..w.clone() }).0, "plain");
        assert_eq!(v(Facts { hit: None, ..w.clone() }).1, "Getting to know your topic");
        assert_eq!(v(Facts { hit: Some(0.99), step: Some(1.2), ..w.clone() }).1, "Hard to guess");
        assert_eq!(v(Facts { hit: Some(0.99), ..w.clone() }).0, "good");
        assert_eq!(v(Facts { experts: 0, ..w.clone() }).1, "The graphics card's memory");
        assert_eq!(v(Facts { left: 2.0, hot: Some(109), ..w.clone() }).1, "Graphics memory is full");
        assert_eq!(v(Facts { hot: Some(109), ..w.clone() }).1, "The graphics card is too hot");
        assert_eq!(v(Facts { doing: "reading", since: 5.0, load: Some(40), ..w.clone() }).1, "The way from RAM to the card");
        assert_eq!(v(Facts { doing: "idle", ram_free: Some(1.0), ..w }).1, "RAM is almost full");
        assert_eq!((count(1234.0), count(45678.0), count(1.25e6), commas(1234567.0)), ("1,234".into(), "46K".into(), "1.2M".into(), "1,234,567".into()));
    }
}
