// Puts the models on this PC into opencode's list, if the user switches that on. opencode's file belongs to the user: only our own section
// in it is touched, every other character stays, comments too. What is written is read again first; if anything else would differ, nothing
// is written. In connect.json: whether it is on, which entries are ours, and how long a chat could get when each model ran last.
use super::models::Kind;
use super::Ui;
use crate::json::{q, J};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const FILE: &str = "connect.json";
/// The name of our section among opencode's providers. The docs use it too, so there may be one written by hand.
const ID: &str = "pyroclast";
const TITLE: &str = "Pyroclast (local)";
/// The longest chat of a model that has not run yet: short enough for every card. The first start corrects it.
const GUESS: usize = 65536;

#[derive(Default)]
pub struct Link { on: bool, wrote: Vec<String>, ctx: BTreeMap<String, usize>, trouble: String }
impl Link {
    pub fn load(root: &Path) -> Link {
        let j = std::fs::read_to_string(root.join(FILE)).ok().and_then(|t| J::parse(&t).ok()).unwrap_or(J::Null);
        let ctx = match j.get("ctx") { Some(J::Obj(o)) => o.iter().filter_map(|(k, v)| Some((k.clone(), v.num()? as usize))).collect(), _ => BTreeMap::new() };
        Link { on: j.get("on").is_some_and(J::is_true), wrote: j.get("wrote").map_or(vec![], |a| a.arr().iter().filter_map(|x| Some(x.str()?.to_string())).collect()), ctx, trouble: String::new() }
    }
    fn save(&self, root: &Path) -> Result<(), String> {
        let wrote: Vec<String> = self.wrote.iter().map(|w| q(w)).collect();
        let ctx: Vec<String> = self.ctx.iter().map(|(k, v)| format!("\n    {}: {v}", q(k))).collect();
        super::settings::replace(&root.join(FILE), &format!("{{\n  \"on\": {},\n  \"wrote\": [{}],\n  \"ctx\": {{{}}}\n}}", self.on, wrote.join(", "), ctx.join(",")))
    }
}

/// A model as opencode should list it. `name`: as the server reports it.
#[derive(Clone)]
struct Entry { name: String, family: &'static str, short: String, title: String, pictures: bool, ctx: usize, brief: bool }
impl Entry {
    /// What Pyroclast knows better than anybody. The rest of an entry may be changed by hand.
    fn facts(&self) -> [(String, J); 2] {
        let text = |t: &[&str]| J::Arr(t.iter().map(|t| J::Str(t.to_string())).collect());
        let n = |n: usize| J::Num(n.to_string());
        let output = (self.ctx / 4).min(65536);
        [("capabilities".into(), obj(vec![("tools", J::Bool(true)), ("input", text(if self.pictures { &["text", "image"] } else { &["text"] })), ("output", text(&["text"]))])),
            ("limit".into(), obj(vec![("context", n(self.ctx)), ("input", n(self.ctx - output)), ("output", n(output))]))]
    }
    fn json(&self) -> J {
        let mut o = vec![("modelID", J::Str(self.name.clone())), ("name", J::Str(self.title.clone())), ("compatibility", obj(vec![("reasoningField", J::Str("reasoning_content".into()))]))];
        if self.brief { o.insert(2, ("settings", obj(vec![("reasoningEffort", J::Str("low".into()))]))); }
        let J::Obj(mut o) = obj(o) else { unreachable!() };
        o.extend(self.facts());
        J::Obj(o)
    }
}
fn obj(o: Vec<(&str, J)>) -> J { J::Obj(o.into_iter().map(|(k, v)| (k.to_string(), v)).collect()) }
fn set(o: &mut Vec<(String, J)>, key: &str, v: J) { if let Some(x) = o.iter_mut().rev().find(|x| x.0 == key) { x.1 = v; } else { o.push((key.into(), v)); } }

// ---------------------------------------------------------------- opencode's files
/// Its folder, found as opencode finds it.
fn folder() -> Option<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    var("OPENCODE_CONFIG_DIR").or_else(|| Some(var("XDG_CONFIG_HOME").or_else(|| Some(home()?.join(".config")))?.join("opencode")))
}
fn home() -> Option<PathBuf> { std::env::var_os(if cfg!(windows) { "USERPROFILE" } else { "HOME" }).filter(|v| !v.is_empty()).map(PathBuf::from) }
fn installed(dir: &Path) -> bool {
    let names: &[&str] = if cfg!(windows) { &["opencode.exe", "opencode.cmd"] } else { &["opencode"] };
    let path = std::env::var_os("PATH").unwrap_or_default();
    dir.is_dir() || std::env::split_paths(&path).chain(home().map(|h| h.join(".opencode").join("bin"))).any(|d| names.iter().any(|n| d.join(n).is_file()))
}
/// opencode reads both and joins them.
fn files(dir: &Path) -> [PathBuf; 2] { [dir.join("opencode.json"), dir.join("opencode.jsonc")] }
fn read(file: &Path) -> Result<Option<String>, String> {
    match std::fs::read_to_string(file) { Ok(t) => Ok(Some(t)), Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None), Err(e) => Err(format!("{} cannot be read: {e}", file.display())) }
}
/// The file our section is in, or belongs in, with its text; and what both files say.
fn open(dir: &Path) -> Result<(PathBuf, Option<String>, Vec<J>), String> {
    let mut all = vec![];
    for f in files(dir) {
        let Some(text) = read(&f)? else { continue };
        let j = if text.trim_start_matches('\u{feff}').trim().is_empty() { J::Obj(vec![]) } else { bare(&text).and_then(|b| J::parse(&b)).map_err(|e| format!("{} has a mistake in it, so nothing was changed: {}", f.display(), line(&e, &text)))? };
        if !matches!(j, J::Obj(_)) { return Err(format!("{} is not a list of settings, so nothing was changed.", f.display())); }
        all.push((f, text, j));
    }
    let at = all.iter().position(|x| mine(&x.2).is_some()).unwrap_or(0);
    let says = all.iter().map(|x| x.2.clone()).collect();
    Ok(if all.is_empty() { (files(dir)[0].clone(), None, says) } else { let x = all.swap_remove(at); (x.0, Some(x.1), says) })
}
/// "... at byte 120" as "... in line 7".
fn line(e: &str, text: &str) -> String {
    let Some((what, at)) = e.rsplit_once(" at byte ").and_then(|(w, n)| Some((w, n.parse::<usize>().ok()?))) else { return e.into() };
    format!("{what} in line {}", text.as_bytes().iter().take(at).filter(|c| **c == b'\n').count() + 1)
}
fn mine(j: &J) -> Option<&J> { j.get("providers")?.get(ID) }

/// Writes in one go, with the rights of the old file: there may be keys in it. A link stays a link.
fn store(file: &Path, text: &str) -> Result<(), String> {
    use std::io::Write;
    let real = std::fs::canonicalize(file).unwrap_or(file.into());
    let mut name = real.file_name().unwrap_or_default().to_os_string();
    name.push(".new");
    let new = real.with_file_name(name);
    let go = || {
        let mut f = std::fs::File::create(&new)?;
        if let Ok(m) = std::fs::metadata(&real) { std::fs::set_permissions(&new, m.permissions())?; }
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        drop(f);
        std::fs::rename(&new, &real)
    };
    go().map_err(|e| { let _ = std::fs::remove_file(&new); format!("{} cannot be written: {e}", file.display()) })
}

// ---------------------------------------------------------------- changing one section of a text
/// The same text as strict JSON: comments, commas before a bracket and a byte order mark become spaces, so every place stays where it was.
fn bare(text: &str) -> Result<String, String> {
    let mut b = text.as_bytes().to_vec();
    if text.starts_with('\u{feff}') { b[..3].fill(b' '); }
    let (mut i, mut comma) = (0, None);
    while i < b.len() {
        match b[i] {
            b'"' => { i = string(&b, i); comma = None; continue; }
            b'/' if b.get(i + 1) == Some(&b'/') => while i < b.len() && b[i] != b'\n' { if b[i] != b'\r' { b[i] = b' '; } i += 1; },
            b'/' if b.get(i + 1) == Some(&b'*') => {
                let end = (i + 2..b.len().saturating_sub(1)).find(|&k| &b[k..k + 2] == b"*/").ok_or("a comment does not end")? + 2;
                for c in &mut b[i..end] { if !matches!(c, b'\n' | b'\r') { *c = b' '; } }
                i = end;
            }
            b',' => { comma = Some(i); i += 1; }
            b'}' | b']' => { if let Some(c) = comma.take() { b[c] = b' '; } i += 1; }
            c => { if !c.is_ascii_whitespace() { comma = None; } i += 1; }
        }
    }
    String::from_utf8(b).map_err(|e| e.to_string())
}
/// The place behind the string that begins at `i`.
fn string(b: &[u8], mut i: usize) -> usize {
    i += 1;
    while i < b.len() && b[i] != b'"' { i += if b[i] == b'\\' { 2 } else { 1 }; }
    (i + 1).min(b.len())
}
/// Behind the value that begins at `i`.
fn value(b: &[u8], mut i: usize) -> usize {
    let mut deep = 0;
    while i < b.len() {
        match b[i] {
            b'"' => { i = string(b, i); if deep == 0 { return i; } continue; }
            b'{' | b'[' => deep += 1,
            b'}' | b']' => { if deep == 0 { return i; } deep -= 1; if deep == 0 { return i + 1; } }
            b',' if deep == 0 => return i,
            c if deep == 0 && c.is_ascii_whitespace() => return i,
            _ => {}
        }
        i += 1;
    }
    i
}
fn skip(b: &[u8], mut i: usize) -> usize { while b.get(i).is_some_and(|c| c.is_ascii_whitespace()) { i += 1; } i }
/// A name with its value: where the name begins, where the value begins and ends.
struct Member { key: String, from: usize, at: usize, end: usize }
/// What is in the object that opens at `open`, in a text that is known to be right; and where it closes.
fn members(t: &str, open: usize) -> Option<(Vec<Member>, usize)> {
    let b = t.as_bytes();
    let (mut list, mut i) = (vec![], skip(b, open + 1));
    while b.get(i)? != &b'}' {
        let from = i;
        i = string(b, i);
        let key = J::parse(t.get(from..i)?).ok()?.str()?.to_string();
        let at = skip(b, skip(b, i) + 1);
        let end = value(b, at);
        list.push(Member { key, from, at, end });
        i = skip(b, end);
        if b.get(i)? == &b',' { i = skip(b, i + 1); }
    }
    Some((list, i))
}
/// How the file is laid out: line ends and one step to the right.
struct Look { line: &'static str, step: String }
impl Look {
    fn of(t: &str) -> Look {
        let step = t.lines().skip(1).filter(|l| !l.trim().is_empty()).map(|l| &l[..l.len() - l.trim_start().len()]).filter(|i| !i.is_empty()).min_by_key(|i| i.len()).unwrap_or("  ").to_string();
        Look { line: if t.contains("\r\n") { "\r\n" } else { "\n" }, step: if step.len() > 8 { "  ".into() } else { step } }
    }
    fn pad(&self, deep: usize) -> String { self.step.repeat(deep) }
    fn json(&self, j: &J, deep: usize) -> String {
        let J::Obj(o) = j else { return j.python() };
        if o.is_empty() || !o.iter().any(|x| matches!(x.1, J::Obj(_))) && j.python().len() < 100 { return j.python(); }
        let all: Vec<String> = o.iter().map(|(k, v)| format!("{}{}: {}", self.pad(deep + 1), q(k), self.json(v, deep + 1))).collect();
        format!("{{{}{}{0}{}}}", self.line, all.join(&format!(",{}", self.line)), self.pad(deep))
    }
    /// `name: value` as the last member of the object that opens at `open`, whose members are at `deep`.
    fn add(&self, t: &str, open: usize, (list, close): &(Vec<Member>, usize), deep: usize, name: &str, v: &J) -> String {
        let new = format!("{}{}{}: {}", self.line, self.pad(deep), q(name), self.json(v, deep));
        match list.last() {
            Some(l) => format!("{},{new}{}", &t[..l.end], &t[l.end..]),
            None => format!("{}{new}{}{}", &t[..=open], if t[open..*close].contains('\n') { String::new() } else { format!("{}{}", self.line, self.pad(deep - 1)) }, if t[open + 1..*close].contains('\n') { &t[open + 1..] } else { t[open + 1..].trim_start_matches(' ') }),
        }
    }
}
/// Takes out a member with its comma, and its line if nothing else is on it.
fn drop_(t: &str, b: &str, list: &[Member], i: usize) -> String {
    let m = &list[i];
    let line = t[..m.from].rfind('\n').map(|n| if t[..n].ends_with('\r') { n - 1 } else { n }).filter(|&n| t[n..m.from].trim().is_empty());
    let from = line.unwrap_or(m.from);
    let next = skip(b.as_bytes(), m.end);
    if b.as_bytes().get(next) == Some(&b',') { return format!("{}{}", &t[..from], &t[next + 1..]); }
    let before = i.checked_sub(1).and_then(|p| Some(list[p].end + b[list[p].end..m.from].find(',')?)); // now it would be one too many
    before.map_or_else(|| format!("{}{}", &t[..from], &t[m.end..]), |c| format!("{}{}{}", &t[..c], &t[c + 1..from.max(c + 1)], &t[m.end..]))
}
/// The text with this as our section, or without one.
fn put(text: &str, new: Option<&J>) -> Result<String, String> {
    let odd = || "it is written in a way that Pyroclast does not understand".to_string();
    let t = if text.trim_start_matches('\u{feff}').trim().is_empty() { "{\n  \"$schema\": \"https://opencode.ai/config.json\"\n}\n" } else { text };
    let (b, look) = (bare(t)?, Look::of(t));
    let was = J::parse(&b)?;
    if mine(&was) == new { return Ok(t.into()); }
    let open = b.find('{').ok_or_else(odd)?;
    let top = members(&b, open).ok_or_else(odd)?;
    let out = match top.0.iter().rposition(|m| m.key == "providers") {
        Some(p) => {
            let at = top.0[p].at;
            if b.as_bytes()[at] != b'{' { return Err(odd()); }
            let all = members(&b, at).ok_or_else(odd)?;
            match (all.0.iter().rposition(|m| m.key == ID), new) {
                (Some(i), Some(j)) => format!("{}{}{}", &t[..all.0[i].at], look.json(j, 2), &t[all.0[i].end..]),
                (None, Some(j)) => look.add(t, at, &all, 2, ID, j),
                (Some(_), None) if all.0.len() == 1 => drop_(t, &b, &top.0, p),
                (Some(i), None) => drop_(t, &b, &all.0, i),
                (None, None) => t.into(),
            }
        }
        None => match new { Some(j) => look.add(t, open, &top, 1, "providers", &J::Obj(vec![(ID.into(), j.clone())])), None => t.into() },
    };
    let is = J::parse(&bare(&out)?)?;
    if mine(&is) != new || others(&is) != others(&was) { return Err(odd()); }
    Ok(out)
}
/// Everything but our section.
fn others(j: &J) -> J {
    let J::Obj(o) = j else { return j.clone() };
    J::Obj(o.iter().map(|(k, v)| (k.clone(), match v { J::Obj(p) if k == "providers" => J::Obj(p.iter().filter(|x| x.0 != ID).cloned().collect()), v => v.clone() })).filter(|(k, v)| !(k == "providers" && *v == J::Obj(vec![]))).collect())
}

// ---------------------------------------------------------------- which models
/// Host and port of an address. All names for this PC are one.
fn host(url: &str) -> String { url.split("://").last().unwrap_or("").split('/').next().unwrap_or("").to_lowercase().replace("localhost", "127.0.0.1").replace("[::1]", "127.0.0.1") }
/// Models that somebody has put into opencode by hand for this server: (what the provider is called, the model).
fn by_hand(says: &[J], at: &str, wrote: &[String]) -> Vec<(String, String)> {
    let mut out = vec![];
    for (list, how) in says.iter().flat_map(|j| [(j.get("providers"), "settings"), (j.get("provider"), "options")]) {
        let Some(J::Obj(list)) = list else { continue };
        for (id, p) in list {
            if p.get(how).and_then(|s| s.get("baseURL")).and_then(J::str).is_none_or(|u| host(u) != at) { continue; }
            let Some(J::Obj(models)) = p.get("models") else { continue };
            let title = p.get("name").and_then(J::str).unwrap_or(id);
            for (k, m) in models { if id != ID || !wrote.contains(k) { out.push((title.to_string(), m.get("modelID").and_then(J::str).unwrap_or(k).to_string())); } }
        }
    }
    out
}
/// Our section with these models. What was written there by hand stays. None: nothing would be in it.
fn section(old: Option<&J>, add: &[Entry], wrote: &[String], url: &str) -> Result<Option<J>, String> {
    let mut o = match old { Some(J::Obj(o)) => o.clone(), _ => vec![] };
    let theirs = old.and_then(|p| p.get("settings")).and_then(|s| s.get("baseURL")).and_then(J::str).filter(|u| host(u) != host(url));
    let mut models = match old.and_then(|p| p.get("models")) { Some(J::Obj(m)) => m.clone(), _ => vec![] };
    if let Some(u) = theirs.filter(|_| !add.is_empty() && models.iter().any(|m| !wrote.contains(&m.0))) { return Err(format!("opencode has a section \"{ID}\" already, for the address {u}. Rename or remove it there first.")); }
    models.retain(|m| !wrote.contains(&m.0) || add.iter().any(|e| e.name == m.0));
    for e in add {
        match models.iter_mut().find(|m| m.0 == e.name) { Some((_, J::Obj(m))) => for (k, v) in e.facts() { set(m, &k, v); }, Some(m) => m.1 = e.json(), None => models.push((e.name.clone(), e.json())) }
    }
    if models.is_empty() { return Ok(None); }
    if !add.is_empty() {
        if old.is_none() { o = vec![("name".into(), J::Str(TITLE.into())), ("package".into(), J::Str("aisdk:@ai-sdk/openai-compatible".into())), ("settings".into(), obj(vec![("baseURL", J::Null), ("timeout", J::Bool(false))]))]; }
        let mut s = match o.iter().find(|x| x.0 == "settings") { Some((_, J::Obj(s))) => s.clone(), _ => vec![] };
        if theirs.is_some() || !s.iter().any(|x| x.0 == "baseURL" && x.1 != J::Null) { set(&mut s, "baseURL", J::Str(url.into())); set(&mut o, "settings", J::Obj(s)); }
    }
    set(&mut o, "models", J::Obj(models));
    Ok(Some(J::Obj(o)))
}
/// What a file's name says beyond its family: "Qwen4-35B-A3B-Unbound" of Qwen4 35B-A3B is "Unbound".
fn beyond(title: &str, family: &str) -> String {
    let plain = |s: &str| s.replace(['-', '_'], " ").to_ascii_lowercase(); // as long as before
    let rest = match plain(title).find(&plain(family)) { Some(i) => format!("{} {}", &title[..i], title[i + family.len()..].trim_start_matches("-A7B").trim_start_matches("-Preview")), None => title.into() };
    rest.split(' ').map(|w| w.trim_matches(['-', '_'])).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}
/// The models that can run, each once. None while it is not known yet which there are.
fn entries(ui: &Ui, l: &Link) -> Option<Vec<Entry>> {
    let s = ui.scan.lock().unwrap();
    if s.busy || s.folders.is_empty() { return None; }
    let mut out: Vec<Entry> = vec![];
    for f in s.list.iter().filter(|f| f.verdict.ok) {
        if out.iter().any(|e| e.name == f.name) { continue; }
        let set = super::settings::load(&ui.root, f.key()).iter().find(|c| c.0 == "ctx").and_then(|c| c.1.parse().ok());
        let (family, more) = (f.verdict.kind.name(), beyond(&f.title, f.verdict.kind.name()));
        let short = [more.as_str(), &f.quant].into_iter().filter(|x| !x.is_empty()).collect::<Vec<_>>().join(", ");
        let title = format!("{family}{}{more}{}{}", if more.is_empty() { "" } else { " " }, if f.quant.is_empty() { "" } else { ", " }, f.quant);
        out.push(Entry { name: f.name.clone(), family, short, title, pictures: f.pictures, ctx: l.ctx.get(&f.name).copied().or(set).unwrap_or(GUESS), brief: f.verdict.kind == Kind::NemoChonk });
    }
    Some(out)
}
fn url(ui: &Ui) -> String { format!("http://127.0.0.1:{}/v1", ui.engine[0]) }

/// Brings opencode's list up to date. `on`: with our models or without them. Writes only if something changes.
fn write(ui: &Ui, l: &mut Link, dir: &Path, on: bool) -> Result<(), String> {
    let (file, text, says) = open(dir)?;
    let url = url(ui);
    let mut add = vec![];
    if on {
        let Some(all) = entries(ui, l) else { return Ok(()) };
        let there = by_hand(&says, &host(&url), &l.wrote);
        add = all.into_iter().filter(|e| !there.iter().any(|t| t.1.eq_ignore_ascii_case(&e.name))).collect();
    }
    let old = says.iter().find_map(mine);
    let new = section(old, &add, &l.wrote, &url)?;
    let names: Vec<String> = add.into_iter().map(|e| e.name).collect();
    if new.as_ref() != old {
        let to = put(text.as_deref().unwrap_or(""), new.as_ref()).map_err(|e| format!("{} was not changed: {e}", file.display()))?;
        // remembered before: an entry that is ours but not known as such would stay for ever
        for n in &names { if !l.wrote.contains(n) { l.wrote.push(n.clone()); } }
        l.save(&ui.root)?;
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        store(&file, &to)?;
    }
    if l.wrote != names { l.wrote = names; l.save(&ui.root)?; }
    Ok(())
}
/// After something has changed: other models, or another length.
pub fn sync(ui: &Ui) {
    let mut l = ui.link.lock().unwrap();
    if !l.on { return; }
    let Some(dir) = folder() else { return };
    l.trouble = write(ui, &mut l, &dir, true).err().unwrap_or_default();
}
/// A running model says how long a chat can get. That differs a little from start to start, so only what matters is written.
pub fn learned(ui: &Ui, name: &str, ctx: usize) {
    {
        let mut l = ui.link.lock().unwrap();
        if name.is_empty() || ctx < 1024 || l.ctx.get(name).is_some_and(|&c| ctx >= c && ctx <= c + c / 10) { return; }
        l.ctx.insert(name.into(), ctx);
        let _ = l.save(&ui.root);
    }
    sync(ui);
}
fn copy_of(file: &Path) -> PathBuf { let mut n = file.file_name().unwrap_or_default().to_os_string(); n.push(".before-pyroclast"); file.with_file_name(n) }
/// The switch on the page.
pub fn switch(ui: &Ui, on: bool) -> Result<(), String> {
    let mut l = ui.link.lock().unwrap();
    let dir = folder().ok_or("This PC does not say where your own folder is.")?;
    if on {
        if !installed(&dir) { return Err("opencode was not found on this PC.".into()); }
        if entries(ui, &l).is_none() { return Err("Pyroclast is still looking for models. Try again in a moment.".into()); }
        let (file, text, _) = open(&dir)?;
        if text.is_some() && !l.on { std::fs::copy(&file, copy_of(&file)).map_err(|e| format!("No copy of {} could be made, so nothing was changed: {e}", file.display()))?; }
    }
    write(ui, &mut l, &dir, on)?;
    (l.on, l.trouble) = (on, String::new());
    l.save(&ui.root)
}
/// For the page.
pub fn state(ui: &Ui) -> String {
    let l = ui.link.lock().unwrap();
    let Some(dir) = folder() else { return "{\"found\":false}".into() };
    let read = open(&dir);
    let (file, says, bad) = match &read { Ok((f, _, s)) => (f.clone(), s.clone(), String::new()), Err(e) => (files(&dir)[0].clone(), vec![], e.clone()) };
    let url = url(ui);
    let all = entries(ui, &l);
    let there = by_hand(&says, &host(&url), &l.wrote);
    let at = |e: &Entry| there.iter().find(|t| t.1.eq_ignore_ascii_case(&e.name)).map(|t| t.0.clone());
    let list: Vec<String> = all.iter().flatten().map(|e| format!("{{\"family\":{},\"short\":{},\"ctx\":{},\"by\":{}}}", q(e.family), q(if e.short.is_empty() { e.family } else { &e.short }), l.ctx.get(&e.name).map_or("null".into(), |c| c.to_string()), at(e).map_or("null".into(), |t| q(&t)))).collect();
    let new: Vec<Entry> = all.iter().flatten().filter(|e| at(e).is_none()).cloned().collect();
    let text = section(None, &new, &[], &url).ok().flatten().map_or(String::new(), |j| Look { line: "\n", step: "  ".into() }.json(&obj(vec![("providers", J::Obj(vec![(ID.into(), j)]))]), 0));
    let trouble = if l.trouble.is_empty() { &bad } else { &l.trouble };
    let copy = copy_of(&file);
    format!("{{\"found\":{},\"on\":{},\"busy\":{},\"file\":{},\"copy\":{},\"trouble\":{},\"models\":[{}],\"text\":{}}}", installed(&dir), l.on, all.is_none(), q(&file.to_string_lossy()), if copy.is_file() { q(&copy.to_string_lossy()) } else { "null".into() }, q(trouble), list.join(","), q(&text))
}

#[cfg(test)]
mod tests {
    use super::*;
    const URL: &str = "http://127.0.0.1:8083/v1";
    fn e(name: &str, ctx: usize) -> Entry { Entry { name: name.into(), family: "", short: String::new(), title: name.into(), pictures: true, ctx, brief: false } }
    fn read(t: &str) -> J { J::parse(&bare(t).unwrap()).unwrap() }

    #[test] fn every_place_stays_where_it_was() {
        let t = "\u{feff}{ // é \"x\"\r\n \"a\": \"// no , }\", /* ü, } */ \"b\": [1, 2, /* c */ ], \"c\\\"\": \"\\\\\",\n}";
        let b = bare(t).unwrap();
        assert_eq!((b.len(), J::parse(&b).unwrap().python()), (t.len(), "{\"a\": \"// no , }\", \"b\": [1, 2], \"c\\\"\": \"\\\\\"}".into()));
        assert!(bare("{ /* ").is_err() && bare("{} /*/").is_err());
    }
    #[test] fn only_our_section_changes() {
        let ours = section(None, &[e("A", 262144)], &[], URL).unwrap().unwrap();
        for t in ["{}", "{ }", "{\n}", "{\"a\":1}", "{\"a\": 1, }", "// top\n{\n  // one\n  \"a\": {\"providers\": 1}, // two\n}\n", "{\r\n\t\"providers\": {\r\n\t\t\"x\": {\"k\": \"}\"} // last\r\n\t},\r\n\t\"b\": [1, 2,],\r\n}\r\n",
            "{\"providers\": {}, \"b\": 2}", "{\n    \"providers\": {\n        // none yet\n    }\n}", "\u{feff}{\"providers\": {\"x\": {}, \"y\": {},}}"] {
            let with = put(t, Some(&ours)).unwrap_or_else(|e| panic!("{t}: {e}"));
            assert_eq!(mine(&read(&with)), Some(&ours), "{t}");
            assert_eq!(put(&with, Some(&ours)).unwrap(), with);
            // all of the old text is still there, in its order
            let mut rest = with.as_str();
            for c in t.chars().filter(|c| !c.is_whitespace()) { rest = &rest[rest.find(c).unwrap_or_else(|| panic!("{t}\n{with}")) + c.len_utf8()..]; }
            assert_eq!(with.contains("\r\n"), t.contains("\r\n"));
            assert!(!t.contains("\r\n") || !with.replace("\r\n", "").contains('\n'));
            let without = put(&with, None).unwrap();
            assert_eq!(others(&read(&without)), others(&read(t)), "{with}\n{without}");
            assert!(mine(&read(&without)).is_none());
            for c in ["// one", "// two", "// last", "// top"] { assert_eq!(without.contains(c), t.contains(c), "{t}\n{without}"); }
        }
        // back to the very same text where nothing was unusual
        for t in ["{\n  \"a\": 1\n}\n", "{\r\n  \"providers\": {\r\n    \"x\": {}\r\n  },\r\n  \"b\": 2\r\n}"] { assert_eq!(put(&put(t, Some(&ours)).unwrap(), None).unwrap(), t); }
        for bad in ["{", "[]", "{\"providers\": 5}", "{\"a\" 1}", "nothing"] { assert!(put(bad, Some(&ours)).is_err(), "{bad}"); }
        assert!(put("", Some(&ours)).unwrap().contains("$schema"));
    }
    #[test] fn what_is_written_by_hand_stays() {
        let hand = read(r#"{"name": "Mine", "settings": {"baseURL": "http://localhost:8083/v1", "x": 1}, "models": {"mine": {"modelID": "B"}, "A": {"name": "My A", "limit": {"context": 1}}, "Gone": {}}}"#);
        let wrote = vec!["A".to_string(), "Gone".to_string()];
        let j = section(Some(&hand), &[e("A", 8192), e("C", 100_000)], &wrote, URL).unwrap().unwrap();
        let m = j.get("models").unwrap();
        assert!(m.get("mine").is_some() && m.get("Gone").is_none() && m.get("C").is_some());
        assert_eq!((m.get("A").unwrap().get("name").unwrap().str(), m.get("A").unwrap().get("limit").unwrap().python()), (Some("My A"), "{\"context\": 8192, \"input\": 6144, \"output\": 2048}".into()));
        assert_eq!(j.get("settings").unwrap().python(), "{\"baseURL\": \"http://localhost:8083/v1\", \"x\": 1}");
        // switched off: only ours go
        let off = section(Some(&j), &[], &["A".to_string(), "C".to_string()], URL).unwrap().unwrap();
        assert_eq!(off.get("models").unwrap().python(), "{\"mine\": {\"modelID\": \"B\"}}");
        assert!(section(section(None, &[e("A", 8192)], &[], URL).unwrap().as_ref(), &[], &["A".to_string()], URL).unwrap().is_none());
        // somebody's section for another PC
        let other = read(r#"{"settings": {"baseURL": "http://10.0.0.5:8083/v1"}, "models": {"m": {}}}"#);
        assert!(section(Some(&other), &[e("A", 8192)], &[], URL).is_err());
    }
    #[test] fn short_names() {
        for (t, f, want) in [("NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO", "NemoChonk Nano 95B", "GSQ-RCO"), ("Qwen4 35B-A3B Unbound", "Qwen4 35B-A3B", "Unbound"), ("Qwen4-35B-A3B", "Qwen4 35B-A3B", ""), ("OpenUncensored_Qwen4-35B-A3B-Uncensored", "Qwen4 35B-A3B", "OpenUncensored Uncensored"),
            ("Muse-Glimmer-1.5-30B-GSQ-RCO", "Muse Glimmer 1.5 30B", "GSQ-RCO"), ("my-model", "Qwen4 35B-A3B", "my-model"), ("é-Qwen4-35B-A3B-ü", "Qwen4 35B-A3B", "é ü")] { assert_eq!(beyond(t, f), want, "{t}"); }
    }
    #[test] fn finds_models_that_are_listed_already() {
        let j = read(r#"{"providers": {"n": {"name": "N", "settings": {"baseURL": "http://LOCALHOST:8083/v1/"}, "models": {"a": {"modelID": "A"}, "B": {}}}, "o": {"settings": {"baseURL": "http://127.0.0.1:8081/v1"}, "models": {"C": {}}}, "pyroclast": {"settings": {"baseURL": "http://127.0.0.1:8083"}, "models": {"D": {}, "E": {}}}},
            "provider": {"old": {"options": {"baseURL": "http://127.0.0.1:8083/v1"}, "models": {"F": {}}}}}"#);
        let l = by_hand(&[j], &host(URL), &["D".to_string()]);
        assert_eq!(l.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(), ["A", "B", "E", "F"]);
        assert_eq!(l[0].0, "N");
    }
    #[test] fn a_file_with_a_mistake_is_left_alone() {
        let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-connect", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        assert!(matches!(open(&d), Ok((f, None, s)) if f == d.join("opencode.json") && s.is_empty()));
        std::fs::write(d.join("opencode.jsonc"), "{\"providers\": {\"pyroclast\": {}}}").unwrap();
        std::fs::write(d.join("opencode.json"), "{}").unwrap();
        assert_eq!(open(&d).unwrap().0, d.join("opencode.jsonc")); // where our section is
        store(&d.join("opencode.json"), "{\"a\": 1}").unwrap();
        assert_eq!(std::fs::read_to_string(d.join("opencode.json")).unwrap(), "{\"a\": 1}");
        std::fs::write(d.join("opencode.json"), "{ \"a\": ").unwrap();
        assert!(open(&d).unwrap_err().contains("nothing was changed"));
        assert_eq!(line("expected : at byte 5", "{\n\n\"a\" 1"), "expected : in line 3");
        let l = Link { on: true, wrote: vec!["a \"b\"".into()], ctx: [("m".to_string(), 81920)].into(), trouble: String::new() };
        l.save(&d).unwrap();
        let k = Link::load(&d);
        assert!(k.on && k.wrote == l.wrote && k.ctx == l.ctx);
        let _ = std::fs::remove_dir_all(&d);
    }
}
