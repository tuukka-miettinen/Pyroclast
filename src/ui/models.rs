// The models page: looks for GGUF files in the folders with models and reads from their headers whether Pyroclast can run them.
use crate::gguf::{self, Gguf, Value};
use crate::json::q;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The names --model knows and what the page calls them.
const KNOWN: [(&str, &str); 10] = [("nemochonk", "NemoChonk Nano 95B"), ("qwen4", "Qwen4 35B-A3B, 8-bit"), ("qwen4-4bit", "Qwen4 35B-A3B, 4-bit"), ("qwen4-3bit", "Qwen4 35B-A3B, 3-bit"), ("qwen4-unbound", "Qwen4 35B-A3B Unbound"),
    ("muse", "Muse Glimmer 1.5 30B"), ("muse-int4", "Muse Glimmer 1.5 30B, INT4"), ("muse-3bit", "Muse Glimmer 1.5 30B, 3-bit"), ("flash-next", "Qwen3.8-Flash-Next"), ("deepseek", "DeepSeek V4.1 Flash")];

/// The models Pyroclast has GPU code for, and anything else. The order is that of the page.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Kind { NemoChonk, Qwen4, Muse, FlashNext, DeepSeek, Other }
impl Kind {
    pub fn name(self) -> &'static str { match self { Kind::NemoChonk => "NemoChonk Nano 95B", Kind::Qwen4 => "Qwen4 35B-A3B", Kind::Muse => "Muse Glimmer 1.5 30B", Kind::FlashNext => "Qwen3.8-Flash-Next", Kind::DeepSeek => "DeepSeek V4.1 Flash", Kind::Other => "Other files" } }
    /// Whose settings these are (`who` in settings.rs). There are none for the last two yet.
    pub fn who(self) -> char { match self { Kind::NemoChonk => 'n', Kind::Qwen4 => 'q', Kind::Muse => 'm', _ => '-' } }
}

/// Whether Pyroclast can run a file. `why`: what is in the way, in plain words; `detail`: the same for those who know the formats.
#[derive(Clone, Debug)]
pub struct Verdict { pub kind: Kind, pub ok: bool, pub why: String, pub detail: String }

#[derive(Clone, Debug)]
pub struct Found {
    /// What the page calls the file. Its path never comes back from there.
    pub id: String,
    /// The file or its first part.
    pub file: PathBuf,
    /// As the server reports it: the file's name without the number of the part.
    pub name: String,
    pub title: String, pub quant: String, pub bits: Option<u32>, pub bytes: u64,
    /// The name after --model, if it is the file behind one of those.
    pub known: Option<&'static str>,
    pub pictures: bool, pub verdict: Verdict,
}
impl Found {
    /// What stands for this model in settings.json.
    pub fn key(&self) -> &str { self.known.unwrap_or(&self.name) }
    /// What follows --model.
    pub fn model(&self) -> String { self.known.map_or_else(|| self.file.to_string_lossy().into_owned(), |k| k.into()) }
    pub fn json(&self, chosen: &super::settings::Chosen, wrote: Option<f64>, (card, ram): (f64, f64)) -> String {
        let v = &self.verdict;
        let (level, say) = if v.ok { super::hub::fit(v.kind, self.bytes, 0, card, ram) } else { (super::hub::Level::Unknown, String::new()) };
        let chosen: Vec<String> = chosen.iter().map(|(k, v)| format!("{}:{}", q(k), q(v))).collect();
        format!("{{\"id\":{},\"name\":{},\"title\":{},\"quant\":{},\"bits\":{},\"bytes\":{},\"where\":{},\"group\":{},\"who\":\"{}\",\"known\":{},\"pictures\":{},\"ok\":{},\"why\":{},\"detail\":{},\"fit\":\"{}\",\"say\":{},\"chosen\":{{{}}},\"wrote\":{}}}",
            q(&self.id), q(&self.name), q(&self.title), q(&self.quant), self.bits.map_or("null".into(), |b| b.to_string()), self.bytes, q(&self.file.parent().unwrap_or(&self.file).to_string_lossy()), q(v.kind.name()), v.kind.who(),
            self.known.map_or("null".into(), q), self.pictures, v.ok, q(&v.why), q(&v.detail), super::hub::word(level), q(&say), chosen.join(","), wrote.map_or("null".into(), |w| format!("{w:.1}")))
    }
}

/// The folders `models` that --model NAME looks into: beside the program and beside every folder above it.
pub fn usual() -> Vec<PathBuf> { std::env::current_exe().map_or(vec![], |e| e.ancestors().map(|d| d.join("models")).filter(|d| d.is_dir()).collect()) }

/// All .gguf files in a folder and the folders in it. Hidden ones hold unfinished downloads.
fn files(dir: &Path, deep: usize, out: &mut Vec<(PathBuf, u64)>) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let (p, n) = (e.path(), e.file_name().to_string_lossy().into_owned());
        if n.starts_with('.') || out.len() > 5000 { continue; }
        let Ok(m) = std::fs::metadata(&p) else { continue }; // follows links
        if m.is_dir() { if deep > 0 { files(&p, deep - 1, out); } } else if n.to_lowercase().ends_with(".gguf") { out.push((p, m.len())); }
    }
}

/// "Name-00002-of-00003.gguf" as (Name, 2, 3); a file in one piece as (Name, 1, 1).
pub fn part(file: &str) -> (&str, usize, usize) {
    let stem = file.get(..file.len().saturating_sub(5)).unwrap_or(file); // without .gguf
    let split = || {
        let (rest, of) = stem.rsplit_once("-of-")?;
        let (name, n) = rest.rsplit_once('-')?;
        (n.len() == 5 && of.len() == 5).then_some((name, n.parse().ok()?, of.parse().ok()?))
    };
    split().unwrap_or((stem, 1, 1))
}

/// A file name as (model, quantization, bits): "Qwen4-35B-A3B-UD-Q8_K_XL" is Qwen4-35B-A3B in UD-Q8_K_XL, 8 bits.
pub fn quant(name: &str) -> (String, String, Option<u32>) {
    let bits = |s: &str| {
        let s = s.to_uppercase();
        let digits = ["MXFP", "NVFP", "FP", "INT", "IQ", "Q", "BF", "F"].iter().find_map(|p| s.strip_prefix(p))?;
        let n: u32 = digits.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()?;
        matches!(n, 1..=8 | 16 | 32).then_some(n)
    };
    let starts = std::iter::once(0).chain(name.match_indices(['-', '.']).map(|(i, _)| i + 1));
    for at in starts.filter(|&at| at > 0) {
        let Some(b) = bits(&name[at..]) else { continue };
        let base = &name[..at - 1];
        let at = if base.ends_with("-UD") { at - 3 } else { at };
        return (name[..at - 1].into(), name[at..].into(), Some(b));
    }
    (name.into(), String::new(), None)
}

/// A name for a path that says nothing about it and stays the same.
pub fn id(p: &Path) -> String { format!("{:016x}", p.to_string_lossy().bytes().fold(0xCBF2_9CE4_8422_2325u64, |h, x| (h ^ x as u64).wrapping_mul(0x100_0000_01B3))) }

/// Every model in these folders, sorted as the page shows them.
pub fn scan(folders: &[PathBuf]) -> Vec<Found> {
    let mut all = vec![];
    for f in folders { files(f, 4, &mut all); }
    all.sort();
    all.dedup();
    // the parts of a model together
    let mut groups: BTreeMap<(PathBuf, String, usize), Vec<(usize, PathBuf, u64)>> = BTreeMap::new();
    for (p, bytes) in all {
        let n = p.file_name().unwrap_or_default().to_string_lossy().into_owned();
        // helpers of a model that lie beside it: draft models, picture readers, word tables
        if gguf::is_companion(&n) || gguf::is_table_name(&n) { continue; }
        let (name, i, of) = part(&n);
        groups.entry((p.parent().unwrap_or(Path::new("")).into(), name.into(), of)).or_default().push((i, p.clone(), bytes));
    }
    let known: Vec<(PathBuf, usize)> = KNOWN.iter().enumerate().filter_map(|(i, k)| Some((crate::model_dir(&args(k.0)?).ok()?, i))).collect();
    let mut found: Vec<Found> = groups.into_iter().map(|((dir, name, of), mut parts)| {
        parts.sort();
        let file = parts[0].1.clone();
        let short = known.iter().find(|k| k.0 == file || k.0 == dir).map(|k| KNOWN[k.1]); // NemoChonk's is a folder
        let (base, quant, bits) = quant(&name);
        let missing: Vec<usize> = (1..=of).filter(|i| !parts.iter().any(|p| p.0 == *i)).collect();
        let verdict = with_parts(check(&file), &missing, of);
        let mut f = Found { id: id(&file), known: None, title: base, quant, bits, bytes: parts.iter().map(|p| p.2).sum(), pictures: false, verdict, file, name };
        if f.verdict.ok {
            if let Some((k, title)) = short { f.known = Some(k); f.title = title.split(", ").next().unwrap_or(title).into(); }
            f.pictures = args(&f.model()).and_then(|a| crate::eyes_file(&a)).is_some();
        }
        f
    }).collect();
    found.sort_by_key(|f| (f.verdict.kind, !f.verdict.ok, f.known.is_none(), f.title.clone(), f.bits, f.quant.clone()));
    found
}
fn args(model: &str) -> Option<crate::Args> { crate::Args::parse(["--model".to_string(), model.to_string()].into_iter()).ok() }

/// A part that is not there is worth a word only if the model does not work without it: Qwen4 Unbound comes with a word table of its own
/// in place of its second part.
fn with_parts(mut v: Verdict, missing: &[usize], of: usize) -> Verdict {
    if !v.ok && !missing.is_empty() {
        let list = missing.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
        v.why = format!("Part {list} of {of} is missing. Was the download interrupted?");
    }
    v
}

fn format_name(ty: u32) -> String {
    const NAMES: [(u32, &str); 25] = [(gguf::F32, "F32"), (gguf::F16, "F16"), (gguf::Q4_0, "Q4_0"), (gguf::Q4_1, "Q4_1"), (6, "Q5_0"), (gguf::Q5_1, "Q5_1"), (gguf::Q8_0, "Q8_0"), (gguf::Q2_K, "Q2_K"), (gguf::Q3_K, "Q3_K"), (gguf::Q4_K, "Q4_K"), (gguf::Q5_K, "Q5_K"), (gguf::Q6_K, "Q6_K"),
        (gguf::IQ2_XXS, "IQ2_XXS"), (gguf::IQ2_XS, "IQ2_XS"), (gguf::IQ3_XXS, "IQ3_XXS"), (gguf::IQ1_S, "IQ1_S"), (gguf::IQ4_NL, "IQ4_NL"), (gguf::IQ3_S, "IQ3_S"), (gguf::IQ2_S, "IQ2_S"), (gguf::IQ4_XS, "IQ4_XS"), (gguf::IQ1_M, "IQ1_M"), (gguf::BF16, "BF16"), (gguf::MXFP4, "MXFP4"), (gguf::NVFP4, "NVFP4"), (gguf::F8, "FP8")];
    NAMES.iter().find(|n| n.0 == ty).map_or(format!("type {ty}"), |n| n.1.into())
}

/// Whether Pyroclast can run this file, by its header alone: THE one place that decides it for the page. NemoChonk's and Qwen4's loaders
/// plan the whole file without a card, so what they say holds. For the others this looks at what their loaders look at first and can miss
/// a detail; then the start fails and says why.
pub fn check(file: &Path) -> Verdict {
    match Gguf::open(file) {
        Ok(g) => judge(g),
        Err(e) if e.contains("is cut off") || e.contains("file ends in it") => no(Kind::Other, "The file is incomplete. Was the download interrupted?", e),
        Err(e) => no(Kind::Other, "The file cannot be read as a GGUF model.", e),
    }
}
fn no(kind: Kind, why: &str, detail: String) -> Verdict { Verdict { kind, ok: false, why: why.into(), detail } }
/// The same for a file that is open already, or of which only the beginning is here.
pub fn judge(mut g: Gguf) -> Verdict {
    let arch = match g.meta.get("general.architecture") { Some(Value::Str(s)) => String::from_utf8_lossy(s).into_owned(), _ => return no(Kind::Other, "The file does not say what kind of model it is, so it is only a part of one or something else.", String::new()) };
    let has = |g: &Gguf, k: &str, want: usize| g.int(&format!("{arch}.{k}")).is_none_or(|v| v as usize == want);
    let another = |kind: Kind| no(Kind::Other, &format!("It is built like {} but has another size, and Pyroclast's GPU code is made for that one alone.", kind.name()), format!("architecture {arch}, embedding_length {:?}, block_count {:?}", g.int(&format!("{arch}.embedding_length")), g.int(&format!("{arch}.block_count"))));
    let (kind, formats) = match arch.as_str() {
        "nemochonk" => {
            use crate::nemochonk::model::*;
            if !(has(&g, "embedding_length", H) && has(&g, "expert_count", EXPERTS) && (has(&g, "block_count", BLOCKS) || has(&g, "block_count", BLOCKS + 1))) { return another(Kind::NemoChonk); }
            (Kind::NemoChonk, Model::fits(&g))
        }
        "qwen4exp" => {
            let next = crate::is_next(&g);
            let kind = if next { Kind::FlashNext } else { Kind::Qwen4 };
            let (h, experts) = if next { (crate::flash::model::H, crate::flash::model::EXPERTS) } else { (crate::qwen4::model::H, crate::qwen4::model::EXPERTS) };
            if !(has(&g, "embedding_length", h) && has(&g, "expert_count", experts)) { return another(kind); }
            if let Err(why) = word_table(&mut g) { return no(kind, why, "per_layer_token_embd.weight".into()); }
            (kind, if next { next_formats(&g) } else { crate::qwen4::model::Model::formats(&g).map(|_| ()) })
        }
        "muse-glimmer" => {
            use crate::muse::{mixed, model::*};
            if !(has(&g, "embedding_length", H) && has(&g, "block_count", LAYERS) && has(&g, "feed_forward_length", MIDDLE)) { return another(Kind::Muse); }
            const MATRICES: [&str; 8] = ["attn_q.weight", "attn_gate.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"];
            (Kind::Muse, MATRICES.iter().try_for_each(|m| only(&g, &format!(".{m}"), &mixed::ALL)).and_then(|_| only(&g, "output.weight", &mixed::ALL)))
        }
        "deepseek41" => {
            use crate::deepseek::model::*;
            if !(has(&g, "embedding_length", H) && has(&g, "block_count", BLOCKS) && has(&g, "expert_count", EXPERTS)) { return another(Kind::DeepSeek); }
            if let Err(why) = word_table(&mut g) { return no(Kind::DeepSeek, why, "per_layer_token_embd.weight".into()); }
            (Kind::DeepSeek, only(&g, "_exps.weight", &[gguf::IQ1_M, gguf::IQ2_XXS, gguf::IQ2_XS]))
        }
        _ => return no(Kind::Other, "Pyroclast has no GPU code for this kind of model. It runs NemoChonk Nano 95B, Qwen4 35B-A3B, Muse Glimmer 1.5 30B, Qwen3.8-Flash-Next and DeepSeek V4.1 Flash.", format!("architecture {arch}")),
    };
    if let Err(detail) = formats {
        if detail.contains("no tensor") { return no(kind, "It is not a whole model: something that belongs to one is missing.", detail); }
        return no(kind, "Its numbers are stored in formats that Pyroclast cannot read for this model.", detail);
    }
    // a tokenizer with fewer kinds than tokens would trip the loader
    let lists = (g.meta.get("tokenizer.ggml.tokens"), g.meta.get("tokenizer.ggml.token_type"));
    let whole = matches!(lists, (Some(Value::Strs(a)), Some(Value::Ints(b))) if a.len() == b.len());
    match if whole { crate::tok::Tokenizer::load(&g).map(|_| ()) } else { Err("the lists of tokens are missing or of different lengths".into()) } {
        Ok(()) => Verdict { kind, ok: true, why: String::new(), detail: String::new() },
        Err(e) => no(kind, "Its list of words is not the one Pyroclast knows for this model.", e),
    }
}

/// Finds the word table for the layers where `load` in main.rs finds it: in the model, or in a file of its own beside it.
fn word_table(g: &mut Gguf) -> Result<(), &'static str> {
    if crate::table_fits(g) { return Ok(()); }
    let there = g.tensors.contains_key("per_layer_token_embd.weight");
    match gguf::table_near(&g.dir) {
        Some(p) => crate::other_table(g, &p.to_string_lossy()).map_err(|_| "Its word table for the layers cannot be read."),
        None if there => Ok(()), // `formats` says what is wrong with it
        None => Err("Its word table for the layers is missing. That is a file with \"engram\" or \"ngram\" in its name, and it belongs beside the model."),
    }
}

/// Whether all tensors whose name ends like this have one of these formats; there must be some.
fn only(g: &Gguf, end: &str, formats: &[u32]) -> Result<(), String> {
    let mut found: Vec<u32> = g.tensors.values().filter(|t| t.name.ends_with(end) && !t.name.contains("shexp")).map(|t| t.ty).collect();
    if found.is_empty() { return Err(format!("there is no tensor {end}")); }
    found.sort();
    found.dedup();
    let bad: Vec<String> = found.into_iter().filter(|t| !formats.contains(t)).map(format_name).collect();
    if bad.is_empty() { Ok(()) } else { Err(format!("{end} in {}", bad.join(", "))) }
}
/// The formats of the experts of a block: gate, up, down.
fn experts(g: &Gguf, b: usize) -> Result<[u32; 3], String> {
    let ty = |m: &str| g.tensor(&format!("blk.{b}.ffn_{m}_exps.weight")).map(|t| t.ty);
    Ok([ty("gate")?, ty("up")?, ty("down")?])
}
fn unknown(b: usize, [g, u, d]: [u32; 3]) -> String { format!("experts of layer {b} in {}, {}, {}", format_name(g), format_name(u), format_name(d)) }
fn next_formats(g: &Gguf) -> Result<(), String> {
    use crate::flash::model::*;
    Model::formats(g)?;
    let sort = Model::sort(g);
    for b in 0..BLOCKS { let e = experts(g, b)?; if e[0] != e[1] || sort.find(e[0], e[2]).is_none() { return Err(unknown(b, e)); } }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    /// A file with an architecture and a tensor, or one that is no GGUF at all.
    fn write(p: &Path, arch: &str) {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes()); b.extend(1u64.to_le_bytes()); b.extend(1u64.to_le_bytes());
        let text = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        text(&mut b, "general.architecture"); b.extend(8u32.to_le_bytes()); text(&mut b, arch);
        text(&mut b, "a.weight"); b.extend(1u32.to_le_bytes()); b.extend(4u64.to_le_bytes()); b.extend(gguf::F8.to_le_bytes()); b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32) + 4, 0);
        std::fs::write(p, b).unwrap();
    }

    #[test] fn reads_names() {
        for (n, base, qu, bits) in [("Qwen4-35B-A3B-UD-Q8_K_XL", "Qwen4-35B-A3B", "UD-Q8_K_XL", 8), ("Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS", "Muse-Glimmer-1.5-30B-GSQ-RCO", "IQ3_XXS", 3), ("Qwen4-35B-A3B-Unbound-Q4_K_M-Paired", "Qwen4-35B-A3B-Unbound", "Q4_K_M-Paired", 4),
            ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", "NemoChonk-Nano-95B-A7B-Preview-Uncensored", "MXFP4_MOE", 4), ("model.Q5_K_M", "model", "Q5_K_M", 5), ("Some-BF16", "Some", "BF16", 16), ("Muse-Glimmer-1.5-30B-INT4-Q4_K", "Muse-Glimmer-1.5-30B", "INT4-Q4_K", 4)] {
            assert_eq!(quant(n), (base.to_string(), qu.to_string(), Some(bits)), "{n}");
        }
        assert_eq!(quant("Qwen3.8-Flash-Next"), ("Qwen3.8-Flash-Next".to_string(), String::new(), None));
        assert_eq!(part("a-b-00002-of-00003.gguf"), ("a-b", 2, 3));
        assert_eq!(part("a-of-b.gguf"), ("a-of-b", 1, 1));
        assert_eq!(part("é-00001-of-00002.GGUF"), ("é", 1, 2));
    }
    #[test] fn finds_models_and_says_what_is_wrong() {
        let d = std::env::temp_dir().join(format!("pyroclast-ui-{}-scan", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("one").join(".cache")).unwrap();
        write(&d.join("one").join("Other-Q4_K_M.gguf"), "llama");
        write(&d.join("one").join(".cache").join("half.gguf"), "llama");
        write(&d.join("one").join("mmproj-Other.gguf"), "clip");
        write(&d.join("Muse-Q2_K.gguf"), "muse-glimmer");
        write(&d.join("Split-Q4_K-00001-of-00003.gguf"), "nemochonk");
        write(&d.join("Split-Q4_K-00003-of-00003.gguf"), "nemochonk");
        std::fs::write(d.join("broken.gguf"), b"GGUF").unwrap();
        std::fs::write(d.join("text.gguf"), vec![b'x'; 5000]).unwrap();
        let all = scan(&[d.clone(), d.clone()]);
        let get = |n: &str| all.iter().find(|f| f.name == n).unwrap_or_else(|| panic!("{n} was not found"));
        assert_eq!(all.len(), 5);
        assert!(all.iter().all(|f| !f.verdict.ok && f.known.is_none()));
        assert!(get("Other-Q4_K_M").verdict.why.contains("no GPU code"));
        assert!(get("Split-Q4_K").verdict.why.starts_with("Part 2 of 3 is missing"));
        assert!(get("broken").verdict.why.contains("incomplete"));
        assert!(get("text").verdict.why.contains("cannot be read"));
        assert_eq!(get("Muse-Q2_K").verdict.kind, Kind::Muse);
        assert!(all.iter().all(|f| f.id.len() == 16 && all.iter().filter(|g| g.id == f.id).count() == 1));
        let _ = std::fs::remove_dir_all(&d);
    }
}
