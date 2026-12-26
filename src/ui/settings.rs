// The settings page: options for the next start of a model, kept in settings.json. pyroclast.ps1 and pyroclast.sh pass them on too; a test
// makes sure that they know all of them.
use crate::json::{q, J};
use std::path::Path;

/// `who`: the models it is for (n, q, m). `values`: the first one is Pyroclast's own choice, which is not passed on.
pub struct Opt { pub name: &'static str, pub label: &'static str, pub who: &'static str, pub values: &'static [(&'static str, &'static str)], pub what: &'static str }
const fn o(name: &'static str, label: &'static str, who: &'static str, values: &'static [(&'static str, &'static str)], what: &'static str) -> Opt { Opt { name, label, who, values, what } }
/// Who moves graphics memory to RAM when the card is full.
const MOVER: &str = if cfg!(windows) { "Windows" } else { "the driver" };

pub const OPTIONS: [Opt; 21] = [
    o("ctx", "Longest chat", "nqm", &[("", "automatic"), ("16384", "16K tokens"), ("32768", "32K tokens"), ("65536", "64K tokens"), ("98304", "96K tokens"), ("131072", "128K tokens"), ("196608", "192K tokens"), ("262144", "256K tokens"), ("393216", "384K tokens"), ("524288", "512K tokens"), ("786432", "768K tokens"), ("1048576", "1024K tokens")],
        "How long one chat can get. Shorter leaves more room on the card for experts. Your chat program has a limit of its own: it must not be higher than this one."),
    o("kv-spill", "Old chat parts in RAM", "nqm", &[("", "off"), ("1", "1 GiB"), ("2", "2 GiB"), ("4", "4 GiB"), ("6", "6 GiB"), ("8", "8 GiB"), ("12", "12 GiB"), ("16", "16 GiB")],
        "Moves the older part of a long chat from the card to RAM, with the same answers. Worth it for very long chats on small cards: they get longer, and reading stays close to resident speed. Writing at long contexts can be slower."),
    o("kv-window", "Chat part on the card", "nqm", &[("", "automatic"), ("2", "newest 8K tokens"), ("4", "newest 16K tokens"), ("8", "newest 32K tokens"), ("16", "newest 64K tokens"), ("32", "newest 128K tokens")],
        "Only with old chat parts in RAM: how much of the chat stays on the card. Automatic keeps up to the newest 32K tokens for NemoChonk and Qwen4; Muse Glimmer uses the largest power of two that fits. More takes room from the experts, which was slower in every test."),
    o("kv", "Chat memory", "q", &[("", "16-bit, exact"), ("int8", "8-bit, not exact"), ("nvfp4", "4-bit NVFP4, not exact"), ("q4_0", "4-bit Q4_0, not exact")],
        "Fewer bits make room for 1.7 (8-bit) or 2.6 times (4-bit) as long chats, but they round: answers can differ from the exact ones. All other settings here keep the answers as good as they are."),
    o("kv", "Chat memory", "n", &[("", "16-bit, exact"), ("int8", "8-bit, balanced"), ("k6v4", "6 and 4-bit, smaller"), ("q4_0", "4-bit, smallest")],
        "How exactly Pyroclast remembers the chat. 16-bit is exact and best if your chats fit. 8-bit makes room for 1.6 times as long chats, 6 and 4-bit for 2.1 times, 4-bit for 2.4 times, but they round: answers can differ a little. In very long chats they also write about 4% faster."),
    o("kv", "Chat memory", "m", &[("", "16-bit, exact"), ("int8", "8-bit, balanced"), ("k6v4", "6 and 4-bit, smaller"), ("q4_0", "4-bit, smallest")],
        "How exactly Pyroclast remembers the chat. 16-bit is exact and best if your chats fit. 8-bit makes room for 1.9 times as long chats, 6 and 4-bit for 2.9 times, 4-bit for 3.6 times, but they round: answers can differ a little. It is no faster."),
    o("reserve", "Left for other programs", "nqm", &[("", "automatic"), ("2", "2 GiB"), ("3", "3 GiB"), ("4", "4 GiB"), ("5", "5 GiB"), ("6", "6 GiB"), ("8", "8 GiB"), ("10", "10 GiB")],
        "Graphics memory that Pyroclast leaves alone. More helps if you play or watch videos meanwhile. Too little, and {MOVER} moves Pyroclast's memory to RAM, which makes everything very slow."),
    o("card", "Graphics memory at most", "nqm", &[("", "the whole card"), ("8", "8 GiB"), ("10", "10 GiB"), ("12", "12 GiB"), ("16", "16 GiB"), ("20", "20 GiB")],
        "Uses no more than a card of this size has. For trying out how Pyroclast runs on a smaller card, or for keeping a lot free."),
    o("ram", "RAM at most", "nq", &[("", "what is free"), ("16", "16 GiB"), ("24", "24 GiB"), ("32", "32 GiB"), ("48", "48 GiB"), ("64", "64 GiB")],
        "How much RAM Pyroclast may use. If that is too little for all experts, some are kept on the card only, or the rarest on the SSD."),
    o("table", "Word table", "q", &[("", "automatic"), ("ram", "in RAM"), ("disk", "on the SSD")],
        "Qwen4 has a large word table, 11 to 20 GiB. On the SSD it takes no RAM, and the answers are the same. Automatic uses the SSD only if RAM is short."),
    o("ssd", "Rarest experts", "nq", &[("", "automatic"), ("on", "also for longer chats"), ("off", "never on the SSD")],
        "If the experts do not fit into graphics memory and RAM together, the rarest can stay on the SSD, with the same answers. Automatic does that only if the model would not start otherwise. Prompts are then read much slower."),
    o("slots", "Agents at once", "nq", &[("", "one"), ("2", "2"), ("3", "3"), ("4", "4"), ("6", "6"), ("8", "8")],
        "How many answers are written at the same time, for programs that run several agents. Each writes slower, all together faster. They share the chat memory; one alone is as fast as ever. Not together with old chat parts in RAM."),
    o("park", "Other chats kept ready", "nqm", &[("", "automatic (8 GiB)"), ("0", "none"), ("2", "2 GiB"), ("4", "4 GiB"), ("16", "16 GiB"), ("32", "32 GiB")],
        "RAM for chats you left for another one, so that they need not be read again when you come back."),
    o("eyes", "Pictures", "nqm", &[("", "on"), ("off", "off")],
        "Whether the model can look at pictures. Its picture reader is only loaded when the first one comes, so switching it off gains little."),
    o("draft", "Draft model", "nqm", &[("", "on"), ("off", "off")],
        "The small model or head that does the guessing takes graphics memory. Without it more room is left for the model and the chat, but it writes much more slowly."),
    o("guess", "Words guessed ahead", "nqm", &[("", "automatic (3)"), ("0", "off"), ("1", "1"), ("2", "2")],
        "Pyroclast guesses the next words and checks them together. The text stays the same, only the speed changes. Automatic is nearly always fastest."),
    o("swaps", "Experts swapped at once", "nq", &[("", "automatic"), ("0", "none"), ("4", "4"), ("8", "8"), ("16", "16"), ("24", "24"), ("32", "32")],
        "How many experts change places between RAM and the card at a time while Pyroclast writes. More follows a new topic sooner, but keeps the card busier."),
    o("belt", "Batches of swaps", "nq", &[("", "automatic"), ("1", "1"), ("2", "2"), ("4", "4")],
        "How many batches of experts are on their way to the card at once. Automatic takes 4 where few experts fit on the card, otherwise 1."),
    o("chunk", "Prompt read in pieces of", "nqm", &[("", "automatic"), ("256", "256 tokens"), ("512", "512 tokens"), ("1024", "1,024 tokens"), ("2048", "2,048 tokens"), ("4096", "4,096 tokens"), ("8192", "8,192 tokens"), ("16384", "16,384 tokens")],
        "Large pieces read long prompts fastest. Small ones need less graphics memory while a prompt is read. Muse never takes more than 1,536."),
    o("prefill-cpu-cost", "Processor when reading", "nq", &[("", "automatic"), ("1", "1, helps most"), ("2", "2"), ("3", "3"), ("5", "5"), ("8", "8"), ("16", "16, helps least")],
        "How much the processor helps to read prompts. Pyroclast times it at the start, which is usually best. A higher number leaves more to the graphics card."),
    o("threads", "Processor threads", "nq", &[("", "automatic"), ("4", "4"), ("6", "6"), ("8", "8"), ("12", "12"), ("16", "16")],
        "How many threads calculate the experts that are not on the card. Fewer leave more of the processor to other programs."),
];

/// What this PC has: no larger values are offered. `card`: GiB of graphics memory.
pub struct Limits { pub cores: usize, pub card: f64, pub ram: f64 }
impl Limits {
    fn allow(&self, option: &str, value: &str) -> bool {
        let most = match option { "threads" => self.cores as f64, "card" => self.card - 1.0, "ram" => self.ram, _ => return true };
        value.parse::<f64>().map_or(true, |v| v <= most)
    }
}

/// The options as the page wants them.
pub fn options(l: &Limits) -> String {
    let one = |x: &Opt| {
        let values: Vec<String> = x.values.iter().filter(|v| l.allow(x.name, v.0)).map(|v| format!("[{},{}]", q(v.0), q(v.1))).collect();
        format!("{{\"name\":{},\"label\":{},\"who\":{},\"values\":[{}],\"what\":{}}}", q(x.name), q(x.label), q(x.who), values.join(","), q(&x.what.replace("{MOVER}", MOVER)))
    };
    format!("[{}]", OPTIONS.iter().map(one).collect::<Vec<_>>().join(","))
}

pub type Chosen = Vec<(String, String)>;

/// The whole file: an object, or an empty one if there is no file yet. An unreadable file is an error, so that nobody writes over it.
fn read(file: &Path) -> Result<Vec<(String, J)>, String> {
    let text = match std::fs::read_to_string(file) { Ok(t) => t, Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]), Err(e) => return Err(format!("settings.json: {e}")) };
    match J::parse(text.trim_start_matches('\u{feff}')) { Ok(J::Obj(o)) => Ok(o), _ => Err("settings.json cannot be read. Repair it or delete it: then all settings are automatic again.".into()) }
}
fn of(all: &[(String, J)], key: &str) -> Chosen {
    let Some((_, J::Obj(mine))) = all.iter().rev().find(|x| x.0 == key) else { return vec![] };
    mine.iter().filter_map(|(k, v)| Some((k.clone(), match v { J::Str(s) => s.clone(), J::Num(n) => n.clone(), _ => return None }))).collect()
}
/// What is chosen for a model. `key`: the name after --model, or the file's name for models without such a name.
pub fn load(root: &Path, key: &str) -> Chosen { read(&root.join("settings.json")).map_or(vec![], |all| of(&all, key)) }

pub fn save(root: &Path, key: &str, chosen: &Chosen) -> Result<(), String> {
    let file = root.join("settings.json");
    let mut all = read(&file)?;
    let new = J::Obj(chosen.iter().map(|(k, v)| (k.clone(), J::Str(v.clone()))).collect());
    if chosen.is_empty() { all.retain(|x| x.0 != key); } else if let Some(x) = all.iter_mut().find(|x| x.0 == key) { x.1 = new; } else { all.push((key.into(), new)); }
    replace(&file, &pretty(&J::Obj(all), 0))
}
/// Writes a file in one go: whoever reads it meanwhile sees the old or the new one.
pub fn replace(file: &Path, text: &str) -> Result<(), String> {
    let new = file.with_extension("json.new");
    std::fs::write(&new, text).and_then(|_| std::fs::rename(&new, file)).map_err(|e| format!("{}: {e}", file.display()))
}
/// Two spaces for each level.
fn pretty(j: &J, deep: usize) -> String {
    match j {
        J::Obj(o) if !o.is_empty() => {
            let pad = "  ".repeat(deep + 1);
            format!("{{\n{}\n{}}}", o.iter().map(|(k, v)| format!("{pad}{}: {}", q(k), pretty(v, deep + 1))).collect::<Vec<_>>().join(",\n"), "  ".repeat(deep))
        }
        x => x.python(),
    }
}

fn plain(v: &str) -> bool { !v.is_empty() && v.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') }
/// As options for the start. Only known names and plain values get through, as in pyroclast.ps1.
pub fn args(chosen: &Chosen) -> Vec<String> {
    let spill = chosen.iter().any(|c| c.0 == "kv-spill"); // without it the window says nothing
    chosen.iter().filter(|(k, v)| OPTIONS.iter().any(|o| o.name == k) && plain(v) && (k != "kv-window" || spill)).flat_map(|(k, v)| [format!("--{k}"), v.clone()]).collect()
}

/// Settings from the page: only options for this model, with values that are offered or that were there before.
pub fn check(from: &J, who: char, old: &Chosen, l: &Limits) -> Result<Chosen, String> {
    let J::Obj(from) = from else { return Err("no settings".into()) };
    let mut new = vec![];
    for (k, v) in from {
        let v = v.str().ok_or("a setting is not a text")?;
        let o = OPTIONS.iter().find(|o| o.name == k && o.who.contains(who)).ok_or_else(|| format!("this model has no setting '{k}'"))?;
        if v.is_empty() { continue; }
        let kept = plain(v) && old.iter().any(|x| x.0 == *k && x.1 == v);
        if !kept && !o.values.iter().any(|x| x.0 == v && l.allow(k, v)) { return Err(format!("{}: '{v}' is not one of the choices", o.label)); }
        new.push((k.clone(), v.to_string()));
    }
    // what this list does not know stays as it is
    new.extend(old.iter().filter(|x| !OPTIONS.iter().any(|o| o.name == x.0)).cloned());
    Ok(new)
}

#[cfg(test)]
mod tests {
    use super::*;
    const PC: Limits = Limits { cores: 8, card: 16.0, ram: 32.0 };
    fn folder(tag: &str) -> std::path::PathBuf { let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-{tag}", std::process::id())); let _ = std::fs::remove_dir_all(&d); std::fs::create_dir_all(&d).unwrap(); d }

    #[test] fn the_start_scripts_pass_them_on() {
        let (windows, linux) = (include_str!("../../pyroclast.ps1"), include_str!("../../tools/start.py"));
        for o in &OPTIONS { assert!(windows.contains(&format!("'{}'", o.name)) && linux.contains(&format!("\"{}\"", o.name)), "{}", o.name); }
    }
    #[test] fn only_known_and_plain_options_start() {
        let c = |x: &[(&str, &str)]| -> Chosen { x.iter().map(|x| (x.0.into(), x.1.into())).collect() };
        assert_eq!(args(&c(&[("ctx", "65536"), ("bind", "0.0.0.0"), ("kv", "int8 --bind 0.0.0.0"), ("kv-window", "4")])), ["--ctx", "65536"]);
        assert_eq!(args(&c(&[("kv-window", "4"), ("kv-spill", "2")])), ["--kv-window", "4", "--kv-spill", "2"]);
    }
    #[test] fn checks_what_the_page_sends() {
        let old = vec![("ctx".to_string(), "70000".to_string()), ("later".to_string(), "1".to_string())];
        let ask = |s: &str, who| check(&J::parse(s).unwrap(), who, &old, &PC);
        assert_eq!(ask(r#"{"ctx":"70000","reserve":"","guess":"0"}"#, 'q').unwrap(), [("ctx".to_string(), "70000".to_string()), ("guess".into(), "0".into()), ("later".into(), "1".into())]);
        for bad in [r#"{"bind":"0.0.0.0"}"#, r#"{"ctx":"70001"}"#, r#"{"threads":"16"}"#, r#"{"card":"16"}"#, r#"{"ram":"64"}"#, r#"{"ctx":5}"#, r#"[1]"#] { assert!(ask(bad, 'q').is_err(), "{bad}"); }
        assert!(ask(r#"{"slots":"2"}"#, 'm').is_err()); // not for Muse
        assert!(!options(&PC).contains("[\"64\",\"64 GiB\"]") && options(&PC).contains("[\"32\",\"32 GiB\"]"));
    }
    #[test] fn keeps_the_other_models() {
        let d = folder("settings");
        std::fs::write(d.join("settings.json"), "\u{feff}{\"qwen4\": {\"ctx\": \"65536\"}, \"muse\": {\"reserve\": 3}}").unwrap();
        assert_eq!(load(&d, "muse"), [("reserve".to_string(), "3".to_string())]);
        save(&d, "nemochonk", &vec![("slots".into(), "4".into())]).unwrap();
        save(&d, "muse", &vec![]).unwrap();
        assert_eq!(std::fs::read_to_string(d.join("settings.json")).unwrap(), "{\n  \"qwen4\": {\n    \"ctx\": \"65536\"\n  },\n  \"nemochonk\": {\n    \"slots\": \"4\"\n  }\n}");
        std::fs::write(d.join("settings.json"), "{ broken").unwrap();
        assert!(save(&d, "muse", &vec![]).is_err() && load(&d, "muse").is_empty());
        assert_eq!(std::fs::read_to_string(d.join("settings.json")).unwrap(), "{ broken");
        let _ = std::fs::remove_dir_all(&d);
    }
}
