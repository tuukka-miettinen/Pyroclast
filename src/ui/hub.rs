// "Get models": what can be downloaded from Hugging Face and what belongs to it. The models that were tested here have fixed lists of files.
// Of any other one the first megabytes are read before the download, which is where a file says what is in it: the same check as for the
// files on this PC then says whether it can run.
//
// The page names a model of our list, or a project and one of the models in the list of its files. Every address and every file name on this
// PC is made here.
use super::fetch::{self, Item};
use super::models::{self, Kind, Verdict};
use crate::gguf::{self, Gguf};
use crate::json::{q, J};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// PYROCLAST_HUB: another address on this PC, for tests without the internet.
pub fn site() -> String { std::env::var("PYROCLAST_HUB").ok().filter(|s| s.starts_with("http://127.0.0.1:")).unwrap_or("https://huggingface.co".into()) }

const GIB: f64 = (1u64 << 30) as f64;
/// Files of a project: all whose path fits `what`, in which one * may stand for anything. `to`: their folder in the folder of the models.
struct Take { repo: &'static str, what: &'static str, to: &'static str, role: Role }
#[derive(Clone, Copy, PartialEq, Debug)]
enum Role { Model, Table, Draft, Eyes }
impl Role { fn name(self) -> &'static str { match self { Role::Model => "the model", Role::Table => "word table for the layers", Role::Draft => "draft model, for speed", Role::Eyes => "picture reader" } } }
/// A model that was tested here. `id`: its name after --model. `file`: the name of its file without the number of the part, by which it is
/// recognised in any folder. The folders are those where `model_dir` in main.rs looks for that name.
struct Offer { id: &'static str, file: &'static str, kind: Kind, title: &'static str, quant: &'static str, bits: u32, about: &'static str, take: &'static [Take] }

const fn t(repo: &'static str, what: &'static str, to: &'static str, role: Role) -> Take { Take { repo, what, to, role } }
const QWEN: &str = "unsloth/Qwen4-35B-A3B-GGUF";
const QWEN_EYES: Take = t(QWEN, "mmproj-BF16.gguf", "Qwen4-35B-A3B-GGUF", Role::Eyes);
const META: &str = "meta-models/Muse-Glimmer-1.5-30B-GGUF";
const OFFERS: [Offer; 10] = [
    Offer { id: "qwen4-4bit", file: "Qwen4-35B-A3B-UD-Q4_K_XL", kind: Kind::Qwen4, title: "Qwen4 35B-A3B", quant: "UD-Q4_K_XL", bits: 4, about: "Fast, and a good all-rounder for chat and code.",
        take: &[t(QWEN, "UD-Q4_K_XL/*.gguf", "Qwen4-35B-A3B-GGUF/UD-Q4_K_XL", Role::Model), QWEN_EYES] },
    Offer { id: "qwen4-3bit", file: "Qwen4-35B-A3B-UD-Q3_K_XL", kind: Kind::Qwen4, title: "Qwen4 35B-A3B", quant: "UD-Q3_K_XL", bits: 3, about: "For cards with 12 or 16 GB: faster there than the 4-bit file, but less exact.",
        take: &[t(QWEN, "UD-Q3_K_XL/*.gguf", "Qwen4-35B-A3B-GGUF/UD-Q3_K_XL", Role::Model), QWEN_EYES] },
    Offer { id: "qwen4", file: "Qwen4-35B-A3B-UD-Q8_K_XL", kind: Kind::Qwen4, title: "Qwen4 35B-A3B", quant: "UD-Q8_K_XL", bits: 8, about: "Closest to the original model, but slower than the 4-bit file.",
        take: &[t(QWEN, "UD-Q8_K_XL/*.gguf", "Qwen4-35B-A3B-GGUF/UD-Q8_K_XL", Role::Model), t(QWEN, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "Qwen4-35B-A3B-GGUF/UD-Q8_K_XL", Role::Draft), QWEN_EYES] },
    Offer { id: "qwen4-unbound", file: "Qwen4-35B-A3B-Unbound-Q4_K_M-Paired", kind: Kind::Qwen4, title: "Qwen4 35B-A3B Unbound", quant: "Q4_K_M-Paired", bits: 4, about: "Its refusals were removed: its makers warn that it also follows harmful instructions.",
        take: &[t("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "Q4_K_M-Paired/*-00001-of-00002.gguf", "Qwen4-35B-A3B-Unbound-GGUF/Q4_K_M-Paired", Role::Model),
            t("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "engram/*-engram-IQ4_NL.gguf_file", "Qwen4-35B-A3B-Unbound-GGUF/engram", Role::Table), t("nokeepai/Qwen4-35B-A3B-Unbound-GGUF", "mmproj-BF16.gguf", "Qwen4-35B-A3B-Unbound-GGUF", Role::Eyes)] },
    Offer { id: "nemochonk", file: "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", kind: Kind::NemoChonk, title: "NemoChonk Nano 95B Uncensored", quant: "MXFP4_MOE", bits: 4, about: "The larger mixture of experts, for chats of up to a million tokens. Its makers removed much of the original's refusals.",
        take: &[t("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF", "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*.gguf", "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", Role::Model), NEMO_DRAFT, NEMO_EYES] },
    Offer { id: "muse-3bit", file: "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS", kind: Kind::Muse, title: "Muse Glimmer 1.5 30B", quant: "GSQ-RCO-IQ3_XXS", bits: 3, about: "Lies on the graphics card as a whole and needs little RAM. The fastest Muse, for cards with 16 GB or more.",
        take: &[t("ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", "Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", Role::Model),
            t(META, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", Role::Draft), t(META, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF", Role::Eyes)] },
    Offer { id: "muse-int4", file: "Muse-Glimmer-1.5-30B-INT4-Q4_K", kind: Kind::Muse, title: "Muse Glimmer 1.5 30B", quant: "INT4-Q4_K", bits: 4, about: "The official 4-bit file from Meta, for cards with 20 GB or more.",
        take: &[t(META, "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-INT4", Role::Model), t(META, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "Muse-Glimmer-1.5-30B-INT4", Role::Draft),
            t(META, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "Muse-Glimmer-1.5-30B-INT4", Role::Eyes)] },
    Offer { id: "muse", file: "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M", kind: Kind::Muse, title: "Muse Glimmer 1.5 30B Unbound", quant: "Q4_K_M", bits: 4, about: "Larger than the INT4 file, for cards with 24 GB. Its refusals were removed: its makers warn that it also follows harmful instructions.",
        take: &[t("nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF", "Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf", "Muse-Glimmer-1.5-30B-Unbound-GGUF", Role::Model),
            t("nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF", "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf", "Muse-Glimmer-1.5-30B-Unbound-GGUF", Role::Draft), t("nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF", "mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf", "Muse-Glimmer-1.5-30B-Unbound-GGUF", Role::Eyes)] },
    Offer { id: "flash-next", file: "Qwen3.8-Flash-Next-UD-Q4_K_XL", kind: Kind::FlashNext, title: "Qwen3.8-Flash-Next", quant: "UD-Q4_K_XL", bits: 4, about: "Much larger than Qwen4 35B. Made and tested with 96 GB of RAM.",
        take: &[t("unsloth/Qwen3.8-Flash-Next-GGUF", "UD-Q4_K_XL/*.gguf", "Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", Role::Model), t("unsloth/Qwen3.8-Flash-Next-GGUF", "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf", "Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", Role::Draft),
            t("unsloth/Qwen3.8-Flash-Next-GGUF", "mmproj-BF16.gguf", "Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF", Role::Eyes)] },
    Offer { id: "deepseek", file: "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS", kind: Kind::DeepSeek, title: "DeepSeek V4.1 Flash", quant: "GSQ-RCO-IQ2_XXS", bits: 2, about: "The largest one by far, and slower than the others. Made and tested with 96 GB of RAM and a fast SSD.",
        take: &[t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-*.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Model), t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "*-Engram-IQ4_NL.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Table),
            t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "dspark-*-MXFP4.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Draft), t("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", "mmproj-*-BF16.gguf", "DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF", Role::Eyes)] },
];
const NEMO_DRAFT: Take = t("unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF", "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "NemoChonk-MTP", Role::Draft);
const NEMO_EYES: Take = t("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF", "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "NemoChonk-llama", Role::Eyes);
/// What a finetune takes from the model it was made from, if it came without: (draft model, picture reader, word table).
fn family(k: Kind) -> [Option<Take>; 3] {
    match k {
        Kind::NemoChonk => [Some(NEMO_DRAFT), Some(NEMO_EYES), None],
        Kind::Qwen4 => [Some(t(QWEN, "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "", Role::Draft)), Some(QWEN_EYES), Some(t(QWEN, "engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", "", Role::Table))],
        Kind::Muse => [Some(t(META, "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "", Role::Draft)), Some(t(META, "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", "", Role::Eyes)), None],
        _ => [None, None, None],
    }
}
/// What to search for: the names under which the families are found.
const FAMILIES: [(&str, &str); 3] = [("qwen4", "Qwen4-35B-A3B"), ("nemochonk", "NemoChonk-Nano-95B"), ("muse", "Muse-Glimmer-1.5-30B")];

/// Whether a path fits a pattern with at most one *.
fn fits(what: &str, path: &str) -> bool { match what.split_once('*') { None => what == path, Some((a, b)) => path.len() >= a.len() + b.len() && path.starts_with(a) && path.ends_with(b) && !path[a.len()..path.len() - b.len()].contains('/') } }

/// How well a model fits this PC. `card` and `ram` in GiB, 0 if not known.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Level { Good, Slow, No, Unknown }
/// By what was measured (docs/MODELS.md, docs/HARDWARE.md): `main` is the size of the model's own files with its word table, `draft` that of
/// its draft model, in bytes.
pub fn fit(kind: Kind, main: u64, draft: u64, card: f64, ram: f64) -> (Level, String) {
    use Level::*;
    let (main, draft) = (main as f64 / GIB, draft as f64 / GIB);
    if card <= 0.0 { return (Unknown, "No AMD graphics card was found in this PC.".into()); }
    match kind {
        Kind::Muse => {
            // the model lies on the card as a whole, except for its words. The 3-bit file ran with 16 GB, and without its draft model with 12
            let (with, without) = (main + draft + 2.4, main + 0.2);
            if with <= card { (Good, "Fits on your graphics card.".into()) }
            else if without <= card { (Slow, format!("Tight on your card with {card:.0} GB: switch its draft model off in the settings. It then writes much more slowly.")) }
            else { (No, format!("Too large for your card with {card:.0} GB: it needs about {:.0} GB.", without.ceil())) }
        }
        _ if card < 7.5 => (No, format!("Your card has {card:.0} GB. Nobody has run it with less than 8 GB.")),
        Kind::NemoChonk | Kind::Qwen4 => {
            // with 32 GB of RAM both were run with a part on the SSD
            if ram >= main + 5.0 { (Good, "Fits into the memory of your PC.".into()) }
            else if ram >= 29.0 { (Slow, format!("Larger than your RAM ({ram:.0} GB): a part of it stays on the drive, which has to be an SSD. It runs, but slower.")) }
            else { (No, format!("Your PC has {ram:.0} GB of RAM. It was never run with less than 32 GB.")) }
        }
        Kind::FlashNext | Kind::DeepSeek => {
            if ram >= 88.0 && card > 19.0 { (Good, "Your PC has the memory it was tested with.".into()) }
            else { (No, format!("It was only tested with 96 GB of RAM and a card with 24 GB. Your PC has {ram:.0} and {card:.0} GB.")) }
        }
        Kind::Other => (Unknown, String::new()),
    }
}

/// A file as the site lists it.
#[derive(Clone, Debug, PartialEq)]
struct Remote { path: String, bytes: u64, sha: String }
/// What is about to be downloaded, after the check. Kept until the page says yes.
#[derive(Clone)]
pub struct Plan { pub title: String, pub kind: Kind, pub items: Vec<Item>, roles: Vec<Role>, repo: String, pub first: PathBuf, verdict: Verdict, fit: (Level, String), folder: PathBuf }
#[derive(Default)]
pub struct Hub { lists: Mutex<HashMap<String, (Instant, Vec<Remote>)>>, judged: Mutex<HashMap<String, (Verdict, bool)>>, plans: Mutex<Vec<(u64, Plan)>>, count: Mutex<u64> }

/// "owner/name", from that or from an address that was pasted.
fn repo_name(s: &str) -> Option<String> {
    let s = s.trim();
    let s = ["https://huggingface.co/", "https://hf.co/", "huggingface.co/", "hf.co/"].iter().find_map(|h| s.strip_prefix(h)).unwrap_or(s);
    let mut p = s.split(['/', '?', '#']);
    let ok = |x: &str| !x.is_empty() && x.len() <= 96 && !x.starts_with(['.', '-']) && !x.contains("..") && x.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
    let (a, b) = (p.next()?, p.next()?);
    (ok(a) && ok(b)).then(|| format!("{a}/{b}"))
}
/// Whether a path from the site may become a path here: plain names, no way out of the folder, nothing Windows reads as something else.
fn safe(path: &str) -> bool {
    !path.is_empty() && path.len() < 400 && path.split('/').all(|p| {
        let stem = p.split('.').next().unwrap_or("").to_ascii_uppercase();
        let device = matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL") || stem.len() == 4 && (stem.starts_with("COM") || stem.starts_with("LPT"));
        !p.is_empty() && !p.starts_with(['.', ' ', '-']) && !p.ends_with(['.', ' ']) && !device && !p.chars().any(|c| c.is_control() || matches!(c, '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    })
}
/// A folder in a folder, with the separators of this system.
fn under(folder: &Path, to: &str) -> PathBuf { let mut p = folder.to_path_buf(); p.extend(to.split('/').filter(|x| !x.is_empty())); p }
fn escaped(s: &str) -> String { s.bytes().map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/') { (b as char).to_string() } else { format!("%{b:02X}") }).collect() }
fn address(repo: &str, path: &str) -> String { format!("{}/{repo}/resolve/main/{}", site(), escaped(path)) }
/// Whether an address from downloads.json is one of ours.
pub fn ours(url: &str) -> bool { url.strip_prefix(&site()).is_some_and(|r| r.starts_with('/') && r.contains("/resolve/main/") && !r.contains("..")) }

fn listing(text: &str) -> Result<Vec<Remote>, String> {
    let j = J::parse(text)?;
    Ok(j.arr().iter().filter(|f| f.get("type").and_then(J::str) == Some("file")).filter_map(|f| {
        let (path, big) = (f.get("path")?.str()?.to_string(), f.get("lfs"));
        let sha = big.and_then(|l| l.get("oid")).and_then(J::str).unwrap_or("").to_ascii_lowercase();
        let sha = if sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()) { sha } else { String::new() };
        safe(&path).then_some(Remote { bytes: big.and_then(|l| l.get("size")).or(f.get("size"))?.num()? as u64, path, sha })
    }).collect())
}

impl Hub {
    fn list(&self, repo: &str) -> Result<Vec<Remote>, String> {
        if let Some((t, l)) = self.lists.lock().unwrap().get(repo) { if t.elapsed() < Duration::from_secs(600) { return Ok(l.clone()); } }
        let l = listing(&fetch::text(&format!("{}/api/models/{repo}/tree/main?recursive=true", site()))?)?;
        self.lists.lock().unwrap().insert(repo.into(), (Instant::now(), l.clone()));
        Ok(l)
    }
    /// The files that a Take means, each with its place in the folder `to`.
    fn take(&self, k: &Take, to: &Path) -> Result<Vec<(Item, Role)>, String> {
        let mut v: Vec<(Item, Role)> = self.list(k.repo)?.into_iter().filter(|r| fits(k.what, &r.path)).map(|r| (Item { url: address(k.repo, &r.path), to: to.join(r.path.rsplit('/').next().unwrap()), bytes: r.bytes, sha: r.sha }, k.role)).collect();
        v.sort_by(|a, b| a.0.to.cmp(&b.0.to));
        if v.is_empty() { Err(format!("{} is no longer in {} on Hugging Face.", k.what, k.repo)) } else { Ok(v) }
    }

    /// Projects with files of a family, most downloaded first.
    pub fn search(&self, b: &J) -> Result<String, String> {
        let of = b.get("family").and_then(J::str).unwrap_or("");
        let words: String = b.get("text").and_then(J::str).unwrap_or("").chars().filter(|c| !c.is_control()).take(100).collect();
        let words = words.trim();
        if let Some(r) = repo_name(words).filter(|_| words.contains('/')) { return Ok(format!("{{\"projects\":[{{\"id\":{},\"downloads\":null}}]}}", q(&r))); }
        let name = FAMILIES.iter().find(|f| f.0 == of).map_or("", |f| f.1);
        if name.is_empty() && words.is_empty() { return Err("Write what to look for.".into()); }
        let j = J::parse(&fetch::text(&format!("{}/api/models?filter=gguf&sort=downloads&direction=-1&limit=60&search={}", site(), escaped(format!("{name} {words}").trim())))?)?;
        let list: Vec<String> = j.arr().iter().filter_map(|m| { let id = repo_name(m.get("id")?.str()?)?; Some(format!("{{\"id\":{},\"downloads\":{}}}", q(&id), m.get("downloads").and_then(J::num).map_or("null".into(), |n| format!("{n:.0}")))) }).collect();
        Ok(format!("{{\"projects\":[{}]}}", list.join(",")))
    }
    /// The models in a project: every quantization with its size.
    pub fn project(&self, b: &J) -> Result<String, String> {
        let repo = repo_name(b.get("project").and_then(J::str).unwrap_or("")).ok_or("This is not the name of a project.")?;
        let list: Vec<String> = groups(&self.list(&repo)?).into_iter().map(|(key, files)| {
            let (_, quant, bits) = models::quant(key.rsplit('/').next().unwrap());
            format!("{{\"key\":{},\"quant\":{},\"bits\":{},\"bytes\":{}}}", q(&key), q(&quant), bits.map_or("null".into(), |b| b.to_string()), files.iter().map(|f| f.bytes).sum::<u64>())
        }).collect();
        Ok(format!("{{\"project\":{},\"models\":[{}]}}", q(&repo), list.join(",")))
    }

    /// The tested models. Nothing is asked for on the internet, so the sizes are those of the files on the day they were tested.
    pub fn offers(card: f64, ram: f64) -> String {
        const SIZES: [(&str, u64, u64, u64); 10] = [("qwen4-4bit", 36_239_364_384, 0, 37_142_186_528), ("qwen4-3bit", 30_881_001_760, 0, 31_783_823_904), ("qwen4", 62_290_657_568, 2_006_805_984, 65_200_285_696), ("qwen4-unbound", 35_505_197_504, 0, 36_408_019_424),
            ("nemochonk", 53_382_543_904, 3_530_492_736, 60_288_515_360), ("muse-3bit", 12_627_774_976, 1_883_980_192, 16_176_048_928), ("muse-int4", 15_686_273_440, 1_883_980_192, 19_234_547_392), ("muse", 20_137_128_224, 1_573_620_736, 25_563_535_680),
            ("flash-next", 111_334_654_778, 2_786_568_256, 115_028_765_978), ("deepseek", 249_400_979_751, 8_506_280_032, 258_879_467_879)];
        let list: Vec<String> = OFFERS.iter().map(|o| {
            let (_, main, draft, all) = SIZES.iter().find(|s| s.0 == o.id).unwrap();
            let (level, say) = fit(o.kind, *main, *draft, card, ram);
            format!("{{\"id\":{},\"file\":{},\"title\":{},\"quant\":{},\"bits\":{},\"bytes\":{all},\"about\":{},\"fit\":\"{}\",\"say\":{},\"project\":{}}}", q(o.id), q(o.file), q(o.title), q(o.quant), o.bits, q(o.about), word(level), q(&say), q(o.take[0].repo))
        }).collect();
        format!("[{}]", list.join(","))
    }

    /// Finds out what belongs to a model, and whether it can run here. Answers with the plan for the page.
    pub fn plan(&self, b: &J, folder: &Path, card: f64, ram: f64) -> Result<String, String> {
        let p = match b.get("offer").and_then(J::str) {
            Some(id) => self.plan_offer(OFFERS.iter().find(|o| o.id == id).ok_or("There is no such model in the list.")?, folder, card, ram)?,
            None => {
                let repo = repo_name(b.get("project").and_then(J::str).unwrap_or("")).ok_or("This is not the name of a project.")?;
                self.plan_other(&repo, b.get("key").and_then(J::str).unwrap_or(""), folder, card, ram)?
            }
        };
        let n = { let mut c = self.count.lock().unwrap(); *c += 1; *c };
        let text = p.json(n);
        let mut all = self.plans.lock().unwrap();
        if all.len() > 20 { all.remove(0); }
        all.push((n, p));
        Ok(text)
    }
    pub fn planned(&self, b: &J) -> Result<Plan, String> {
        let n = b.get("plan").and_then(J::num).unwrap_or(0.0) as u64;
        self.plans.lock().unwrap().iter().find(|p| p.0 == n).map(|p| p.1.clone()).ok_or_else(|| "This list of files is too old. Choose the model again.".into())
    }

    fn plan_offer(&self, o: &Offer, folder: &Path, card: f64, ram: f64) -> Result<Plan, String> {
        let mut all = vec![];
        for k in o.take {
            let to = under(folder, k.to);
            let new = self.take(k, &to)?;
            // a helper that is here already, under another name, need not come again
            if matches!(k.role, Role::Draft | Role::Eyes) && !new.iter().any(|f| to.join(f.0.to.file_name().unwrap()).exists()) && here(&under(folder, o.take[0].to), o.kind, k.role) { continue; }
            all.extend(new);
        }
        let sum = |r: &[Role]| all.iter().filter(|x| r.contains(&x.1)).map(|x| x.0.bytes).sum::<u64>();
        let fit = fit(o.kind, sum(&[Role::Model, Role::Table]), sum(&[Role::Draft]), card, ram);
        let first = all[0].0.to.clone();
        let (items, roles) = all.into_iter().unzip();
        Ok(Plan { title: format!("{}, {}", o.title, o.quant), kind: o.kind, items, roles, repo: o.take[0].repo.into(), first, verdict: Verdict { kind: o.kind, ok: true, why: String::new(), detail: String::new() }, fit, folder: folder.into() })
    }

    /// Any other file of a project: its header says what it is.
    fn plan_other(&self, repo: &str, key: &str, folder: &Path, card: f64, ram: f64) -> Result<Plan, String> {
        let list = self.list(repo)?;
        let (_, files) = groups(&list).into_iter().find(|g| g.0 == key).ok_or("This model is no longer in the project.")?;
        let (_, _, of) = models::part(files[0].path.rsplit('/').next().unwrap());
        let name = repo.split('/').nth(1).unwrap();
        let inner = files[0].path.rsplit_once('/').map_or("", |p| p.0);
        let dir = under(&folder.join(name), inner);
        let item = |r: &Remote, to: &Path| Item { url: address(repo, &r.path), to: to.join(r.path.rsplit('/').next().unwrap()), bytes: r.bytes, sha: r.sha.clone() };
        let mut all: Vec<(Item, Role)> = files.iter().map(|r| (item(r, &dir), Role::Model)).collect();
        let first = all[0].0.to.clone();
        let own = |f: &dyn Fn(&str) -> bool| list.iter().filter(|r| f(r.path.rsplit('/').next().unwrap())).collect::<Vec<_>>();

        // its header, and with it a word table if one has to come from another file
        let mut heads: Vec<Item> = all.iter().map(|x| x.0.clone()).collect();
        let (mut verdict, mut draft_inside) = self.judge(&heads)?;
        if !verdict.ok && verdict.detail == "per_layer_token_embd.weight" {
            let mut of_it = own(&|n| { let l = n.to_lowercase(); gguf::is_table_name(n) && (l.contains("iq4_nl") || l.contains("q8_0")) && (l.ends_with(".gguf") || l.ends_with(".gguf_file")) });
            of_it.sort_by_key(|r| !r.path.to_lowercase().contains("iq4_nl")); // half the size
            let table = match (of_it.first(), &family(verdict.kind)[2]) { (Some(r), _) => Some((item(r, &dir), Role::Table)), (None, Some(k)) => self.take(k, &dir)?.pop(), _ => None };
            if let Some(t) = table {
                heads.push(t.0.clone());
                (verdict, draft_inside) = self.judge(&heads)?;
                if verdict.ok { all.push(t); }
            }
        }
        // some projects have the word table once for all their files, so that every one of them is "part 1 of 2" and still whole
        if !verdict.ok && files.len() < of && (verdict.why.contains("missing") || verdict.why.contains("only a part")) {
            verdict.detail = format!("{} {}", verdict.why, verdict.detail).trim().into();
            verdict.why = format!("This project has only {} of the {of} parts of this model, and it cannot run without the others.", files.len());
        }
        let main: u64 = all.iter().map(|x| x.0.bytes).sum();
        let (mut draft, mut eyes) = (None, None);
        if verdict.ok {
            let [d, e, _] = family(verdict.kind);
            if !draft_inside && !here(&dir, verdict.kind, Role::Draft) { if let Some(k) = d { draft = self.take(&k, &if k.to.is_empty() { dir.clone() } else { under(folder, k.to) })?.pop(); } }
            if !here(&dir, verdict.kind, Role::Eyes) {
                // the project's own, in 16 bits if there is one
                let mut o = own(&|n| n.contains("mmproj") && n.ends_with(".gguf"));
                o.sort_by_key(|r| { let n = r.path.to_uppercase(); if n.contains("BF16") { 0 } else if n.contains("F16") { 1 } else if n.contains("F32") { 3 } else { 2 } });
                eyes = match (o.first(), e) {
                    // the loader looks for names that begin or end like this
                    (Some(r), _) if verdict.kind != Kind::NemoChonk && { let n = r.path.rsplit('/').next().unwrap(); n.starts_with("mmproj-") || n.ends_with("-mmproj.gguf") } => Some((item(r, &folder.join(name)), Role::Eyes)),
                    (_, Some(k)) => self.take(&k, &if k.to.is_empty() { dir.clone() } else { under(folder, k.to) })?.pop(),
                    _ => None,
                };
            }
        }
        let fit = fit(verdict.kind, main, draft.as_ref().map_or(0, |d: &(Item, Role)| d.0.bytes), card, ram);
        all.extend(draft.into_iter().chain(eyes));
        let (items, roles) = all.into_iter().unzip();
        let (title, quant, _) = models::quant(models::part(first.file_name().unwrap().to_string_lossy().as_ref()).0);
        Ok(Plan { title: if quant.is_empty() { title } else { format!("{title}, {quant}") }, kind: verdict.kind, items, roles, repo: repo.into(), first, verdict, fit, folder: folder.into() })
    }

    /// Reads the beginnings of these files, as much as their headers take, and has the models' loaders look at them. The bool: whether the
    /// draft model is part of the file.
    fn judge(&self, files: &[Item]) -> Result<(Verdict, bool), String> {
        let key: String = files.iter().map(|f| format!("{} {}\n", f.url, f.sha)).collect();
        if let Some(v) = self.judged.lock().unwrap().get(&key) { return Ok(v.clone()); }
        let dir = std::env::temp_dir().join(format!("pyroclast-look-{}-{}", std::process::id(), { let mut c = self.count.lock().unwrap(); *c += 1; *c })).join("models").join("one");
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let r = (|| -> Result<(Verdict, bool), String> {
            let here: Vec<(PathBuf, u64)> = files.iter().map(|f| (dir.join(f.to.file_name().unwrap()), f.bytes)).collect();
            let got: Vec<Result<(), String>> = std::thread::scope(|s| {
                let all: Vec<_> = files.iter().zip(&here).enumerate().map(|(i, (f, (p, _)))| s.spawn(move || {
                    // the words of the tokenizer are in the first file and take most of the space
                    let mut n = if i == 0 { 16u64 << 20 } else { 1 << 20 };
                    loop {
                        std::fs::write(p, fetch::beginning(&f.url, n)?).map_err(|e| format!("{}: {e}", p.display()))?;
                        match Gguf::beginnings(vec![(p.clone(), f.bytes)]) {
                            Err(e) if e.contains("the file ends in it") && n < 256 << 20 && n < f.bytes => n *= 4,
                            _ => return Ok(()), // whatever else is wrong, the check below says it
                        }
                    }
                })).collect();
                all.into_iter().map(|t| t.join().unwrap_or(Err("the check of the file broke off".into()))).collect()
            });
            got.into_iter().collect::<Result<Vec<_>, _>>()?;
            // a word table of its own takes the place of the model's, as `load` in main.rs does it
            let (tables, parts): (Vec<_>, Vec<_>) = here.into_iter().partition(|p| gguf::is_table_name(&p.0.file_name().unwrap().to_string_lossy()));
            let g = Gguf::beginnings([parts, tables].concat()).map_err(|e| format!("The file cannot be read as a GGUF model: {}", e.replace(&*dir.to_string_lossy(), "").trim_start_matches(['\\', '/'])))?;
            let inside = [crate::nemochonk::model::BLOCKS, crate::qwen4::model::BLOCKS].iter().any(|b| g.tensors.contains_key(&format!("blk.{b}.nextn.eh_proj.weight")));
            Ok((models::judge(g), inside))
        })();
        let _ = std::fs::remove_dir_all(dir.ancestors().nth(2).unwrap());
        let r = r?;
        self.judged.lock().unwrap().insert(key, r.clone());
        Ok(r)
    }
}
pub fn word(l: Level) -> &'static str { match l { Level::Good => "good", Level::Slow => "slow", Level::No => "no", Level::Unknown => "" } }
/// Whether a helper for the model in `dir` is on this PC already, where the loader finds it by itself: beside it or beside another model.
fn here(dir: &Path, kind: Kind, role: Role) -> bool {
    let wide = match kind { Kind::NemoChonk => crate::nemochonk::model::H, Kind::Qwen4 => crate::qwen4::model::H, Kind::Muse => crate::muse::model::H, Kind::FlashNext => crate::flash::model::H, _ => return false } as i64;
    let up = dir.parent().unwrap_or(dir);
    let is = |n: &str| if role == Role::Eyes { (n.starts_with("mmproj-") || n.ends_with("-mmproj.gguf")) && n.ends_with(".gguf") } else { gguf::is_draft(n) };
    let good = |g: &Gguf| if role == Role::Eyes { crate::picture::Kind::of(g) == Some(reader(kind)) && g.int("clip.vision.projection_dim").is_none_or(|n| n == wide) } else { draft_of(kind, g) };
    [dir, up].iter().any(|d| std::fs::read_dir(d).into_iter().flatten().flatten().any(|e| is(&e.file_name().to_string_lossy()) && Gguf::open(&e.path()).is_ok_and(|g| good(&g)))) || gguf::draft_near(dir, |n| is(n), good).is_some()
}
fn reader(k: Kind) -> crate::picture::Kind { match k { Kind::NemoChonk => crate::picture::Kind::Nemo, Kind::Muse => crate::picture::Kind::Muse, Kind::DeepSeek => crate::picture::Kind::Deep, _ => crate::picture::Kind::Qwen } }
/// Whether a file is a draft model for this family.
fn draft_of(k: Kind, g: &Gguf) -> bool {
    let head = |b: usize, h: usize| g.tensors.get(&format!("blk.{b}.nextn.eh_proj.weight")).is_some_and(|t| t.dims == [2 * h, h]);
    match k {
        Kind::NemoChonk => head(crate::nemochonk::model::BLOCKS, crate::nemochonk::model::H),
        Kind::Qwen4 => head(crate::qwen4::model::BLOCKS, crate::qwen4::model::H),
        Kind::Muse => crate::muse::draft::Draft::fits(g),
        _ => false,
    }
}

/// The models among the files of a project: the parts of each together, without its helpers. The key is the path without the number of the part.
fn groups(list: &[Remote]) -> Vec<(String, Vec<Remote>)> {
    let mut all: std::collections::BTreeMap<String, Vec<Remote>> = Default::default();
    for r in list {
        let (dir, n) = r.path.rsplit_once('/').unwrap_or(("", &r.path));
        if !n.to_lowercase().ends_with(".gguf") || gguf::is_companion(n) || gguf::is_table_name(n) || n.to_lowercase().contains("imatrix") { continue; }
        let name = models::part(n).0;
        all.entry(if dir.is_empty() { name.into() } else { format!("{dir}/{name}") }).or_default().push(r.clone());
    }
    let mut v: Vec<_> = all.into_iter().collect();
    for g in &mut v { g.1.sort_by(|a, b| a.path.cmp(&b.path)); }
    v.sort_by_key(|g| g.1.iter().map(|f| f.bytes).sum::<u64>());
    v
}

impl Plan {
    pub fn repo(&self) -> &str { &self.repo }
    /// Bytes that still have to come.
    pub fn missing(&self) -> u64 { self.items.iter().map(|i| i.bytes - fetch::done(i).min(i.bytes)).sum() }
    fn json(&self, n: u64) -> String {
        let files: Vec<String> = self.items.iter().zip(&self.roles).map(|(i, r)| format!("{{\"name\":{},\"what\":{},\"bytes\":{},\"there\":{}}}", q(&i.to.file_name().unwrap().to_string_lossy()), q(r.name()), i.bytes, fetch::complete(i))).collect();
        format!("{{\"plan\":{n},\"title\":{},\"family\":{},\"project\":{},\"ok\":{},\"why\":{},\"detail\":{},\"fit\":\"{}\",\"say\":{},\"files\":[{}],\"bytes\":{},\"missing\":{},\"room\":{},\"folder\":{}}}",
            q(&self.title), q(self.kind.name()), q(&self.repo), self.verdict.ok, q(&self.verdict.why), q(&self.verdict.detail), word(self.fit.0), q(&self.fit.1), files.join(","), self.items.iter().map(|i| i.bytes).sum::<u64>(), self.missing(),
            room(&self.folder).map_or("null".into(), |r| r.to_string()), q(&self.folder.to_string_lossy()))
    }
    pub fn may(&self) -> Result<(), String> {
        if !self.verdict.ok { return Err(self.verdict.why.clone()); }
        match room(&self.folder) { Some(r) if r < self.missing() + (2 << 30) => Err(format!("There is not enough room on the drive: it takes {:.1} GiB, and {:.1} GiB are free.", self.missing() as f64 / GIB, r as f64 / GIB)), _ => Ok(()) }
    }
}
/// Bytes free where this folder is or will be.
pub fn room(d: &Path) -> Option<u64> { d.ancestors().find(|d| d.is_dir()).and_then(super::pc::room).map(|r| r.0) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn names_of_projects() {
        for s in ["unsloth/Qwen4-35B-A3B-GGUF", "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF", " hf.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main?x=1#y "] { assert_eq!(repo_name(s).as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"), "{s}"); }
        for s in ["", "a", "a/", "/b", "../b", "a/..", "a b/c", "-x/y", "a/b\"c", "https://evil.example/a/b/c d", "a/b%2e"] { assert_eq!(repo_name(s), None, "{s}"); }
        assert_eq!(address("a/b", "x y/ä#.gguf"), format!("{}/a/b/resolve/main/x%20y/%C3%A4%23.gguf", site()));
        assert!(ours(&address("a/b", "c.gguf")) && !ours("https://evil.example/a/b/resolve/main/c") && !ours("https://huggingface.co.evil.example/a/resolve/main/c"));
    }
    #[test] fn only_plain_paths() {
        for p in ["a.gguf", "UD-Q4_K_XL/a-00001-of-00002.gguf", "engram/x.gguf_file"] { assert!(safe(p), "{p}"); }
        for p in ["", "/a", "../a", "a/../b", "a//b", "C:/a", "a\\b", ".ssh/a", "a/.b", "-rf", "nul.gguf", "a/COM1.gguf", "a./b", "a /b", "a\nb", "a:b", "a*b"] { assert!(!safe(p), "{p}"); }
    }
    #[test] fn patterns() {
        assert!(fits("a/*.gguf", "a/b.gguf") && fits("x-*-y", "x-1-y") && fits("a", "a"));
        assert!(!fits("a/*.gguf", "a/b/c.gguf") && !fits("a/*.gguf", "b/b.gguf") && !fits("ab*ba", "aba") && !fits("a", "ab"));
    }
    #[test] fn reads_lists() {
        let sha = "a".repeat(64);
        let l = listing(&format!(r#"[{{"type":"directory","path":"d","size":0}},{{"type":"file","path":"d/M-Q4_K-00002-of-00002.gguf","size":5,"lfs":{{"oid":"{sha}","size":7}}}},{{"type":"file","path":"d/M-Q4_K-00001-of-00002.gguf","size":9}},
            {{"type":"file","path":"../x.gguf","size":1}},{{"type":"file","path":"mmproj-M.gguf","size":1}},{{"type":"file","path":"M-Q2_K.gguf","size":3,"lfs":{{"oid":"--config x","size":3}}}}]"#)).unwrap();
        assert_eq!(l.len(), 4);
        assert_eq!((l[0].bytes, l[0].sha.as_str(), l[3].sha.as_str()), (7, sha.as_str(), ""));
        let g = groups(&l);
        assert_eq!(g.iter().map(|g| (g.0.as_str(), g.1.len())).collect::<Vec<_>>(), [("M-Q2_K", 1), ("d/M-Q4_K", 2)]);
        assert!(g[1].1[0].path.contains("00001"));
    }
    #[test] fn word_tables_are_no_models() {
        let l: Vec<Remote> = ["M-IQ3_S-00001-of-00002.gguf", "ngram/M-ngram-Q8_0.gguf", "engram/M-engram-IQ4_NL.gguf", "hotswap/M-ngram-Q8_0-00002-of-00002.gguf"].iter().map(|p| Remote { path: p.to_string(), bytes: 1, sha: String::new() }).collect();
        assert_eq!(groups(&l).iter().map(|g| g.0.as_str()).collect::<Vec<_>>(), ["M-IQ3_S"]);
    }
    #[test] fn offers_are_the_known_models() {
        for o in &OFFERS {
            assert_eq!(o.take[0].role, Role::Model);
            for k in o.take { assert!(repo_name(k.repo).is_some() && safe(&k.what.replace('*', "x")) && safe(k.to) && k.what.matches('*').count() < 2, "{}", o.id); }
        }
        let j = J::parse(&Hub::offers(24.0, 96.0)).unwrap();
        assert!(j.arr().len() == OFFERS.len() && j.arr().iter().all(|o| o.get("fit").unwrap().str() == Some("good")));
    }
    #[test] fn fits_the_pc() {
        let g = |x: f64| (x * GIB) as u64;
        assert_eq!(fit(Kind::Muse, g(11.76), g(1.75), 16.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Muse, g(11.76), g(1.75), 12.0, 32.0).0, Level::Slow);
        assert_eq!(fit(Kind::Muse, g(14.6), g(1.8), 20.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Muse, g(18.8), g(1.5), 24.0, 32.0).0, Level::Good);
        assert_eq!(fit(Kind::Muse, g(18.8), g(1.5), 16.0, 96.0).0, Level::No);
        assert_eq!(fit(Kind::Qwen4, g(33.7), 0, 24.0, 64.0).0, Level::Good);
        assert_eq!(fit(Kind::Qwen4, g(33.7), 0, 12.0, 32.0).0, Level::Slow);
        assert_eq!(fit(Kind::NemoChonk, g(49.7), g(3.3), 16.0, 16.0).0, Level::No);
        assert_eq!(fit(Kind::DeepSeek, g(232.0), g(7.9), 24.0, 64.0).0, Level::No);
        assert_eq!(fit(Kind::Qwen4, g(33.7), 0, 0.0, 64.0).0, Level::Unknown);
    }
}
