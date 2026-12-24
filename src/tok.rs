// The tokenizers, read from the GGUF metadata: Tekken v15 (NemoChonk), Qwen3.5 (Qwen4) and Muse Glimmer's, which cuts text like
// GPT-4o's. All are byte-level BPE and differ in how text is cut into pieces first, and in where the control tokens are.
use crate::gguf::{Gguf, Value};
use crate::unicode::RUNS;
use std::collections::HashMap;

/// Exact encodings of complete tool blocks, scoped to this tokenizer. Only the
/// most recent opted-in prompt is kept. Never cache a partial BPE segment.
#[derive(Default)]
pub(crate) struct ToolBlocks {
    entries: HashMap<Box<str>, Box<[u32]>>,
    bytes: usize,
}

impl ToolBlocks {
    const LIMIT: usize = 4 << 20;
    pub(crate) fn append(&mut self, previous: &mut Self, text: &str, ids: &mut Vec<u32>, encode: impl FnOnce() -> Vec<u32>) {
        if !(512..=Self::LIMIT).contains(&text.len()) {
            ids.extend(encode());
            return;
        }
        if let Some(tokens) = self.entries.get(text) {
            ids.extend_from_slice(tokens);
            return;
        }
        let (key, tokens) = match previous.entries.remove_entry(text) {
            Some((key, tokens)) => (Some(key), tokens),
            None => (None, encode().into_boxed_slice()),
        };
        ids.extend_from_slice(&tokens);
        let size = text.len() + tokens.len() * 4;
        if self.bytes + size <= Self::LIMIT && self.entries.len() < 512 {
            self.bytes += size;
            self.entries.insert(key.unwrap_or_else(|| text.into()), tokens);
        }
    }
}

#[test]
fn exact_tool_blocks() {
    let (mut old, mut new, mut ids) = (ToolBlocks::default(), ToolBlocks::default(), vec![1]);
    let text = "é".repeat(256);
    old.append(&mut ToolBlocks::default(), &text, &mut vec![], || vec![2, 3]);
    new.append(&mut old, &text, &mut ids, || panic!("previous message missed"));
    new.append(&mut old, &text, &mut ids, || panic!("duplicate missed"));
    new.append(&mut old, &(text.clone() + " "), &mut ids, || vec![2, 3, 4]);
    new.append(&mut old, "short", &mut ids, || vec![5]);
    assert_eq!(ids, [1, 2, 3, 2, 3, 2, 3, 4, 5]);
    assert_eq!(new.entries.len(), 2);
    new.append(&mut old, &"x".repeat(ToolBlocks::LIMIT), &mut ids, || vec![6]);
    assert_eq!(ids.last(), Some(&6));
    assert_eq!(new.entries.len(), 2);
    assert!(old.entries.is_empty());
}

pub const BOS: u32 = 1;
pub const EOS: u32 = 2;
pub const INST: u32 = 3;
pub const INST_END: u32 = 4;
pub const TOOLS: u32 = 5;
pub const TOOLS_END: u32 = 6;
pub const RESULTS: u32 = 7;
pub const RESULTS_END: u32 = 8;
pub const CALLS: u32 = 9;
pub const IMG: u32 = 10;
pub const IMG_END: u32 = 13;
pub const SYS: u32 = 17;
pub const SYS_END: u32 = 18;
pub const ARGS: u32 = 32;
pub const CALL_ID: u32 = 33;
pub const THINK: u32 = 34;
pub const THINK_END: u32 = 35;
pub const SETTINGS: u32 = 36;
pub const SETTINGS_END: u32 = 37;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Family { Tekken, Qwen, Muse }
/// The control tokens the engine asks for. Muse has none for thoughts and tool calls: there `think` and the others are never written.
#[derive(Clone, Copy)]
pub struct Control { pub eos: u32, pub think: u32, pub think_end: u32, pub calls: u32 }
pub mod qwen {
    pub const END_OF_TEXT: u32 = 248044;
    pub const START: u32 = 248045;
    pub const END: u32 = 248046;
    pub const SEE: u32 = 248053;
    pub const SEE_END: u32 = 248054;
    pub const IMG: u32 = 248056;
    pub const CALL: u32 = 248058;
    pub const CALL_END: u32 = 248059;
    pub const THINK: u32 = 248068;
    pub const THINK_END: u32 = 248069;
}

pub mod muse {
    pub const BEGIN: u32 = 200000;
    pub const END_OF_TEXT: u32 = 200001;
    pub const END_OF_MESSAGE: u32 = 200007;
    pub const END_OF_TURN: u32 = 200008;
    pub const PAD: u32 = 200018;
    pub const START: u32 = 200022;
    pub const MESSAGE: u32 = 200023;
    pub const IMG_START: u32 = 200080;
    pub const IMG_END: u32 = 200081;
    pub const IMG: u32 = 200092;
}

pub struct Tokenizer { pub family: Family, pub c: Control, bytes: Vec<Vec<u8>>, rank: HashMap<Vec<u8>, u32>, base: u32, usual: std::ops::Range<u32>, ascii: [u8; 128], pub(crate) tools: std::sync::Mutex<ToolBlocks> }

fn class(c: char) -> u8 { RUNS[RUNS.partition_point(|r| r.0 <= c as u32) - 1].1 }

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Tokenizer, String> {
        let Some(Value::Strs(toks)) = g.meta.get("tokenizer.ggml.tokens") else { return Err("the model file has no tokenizer".into()) };
        let Some(Value::Ints(types)) = g.meta.get("tokenizer.ggml.token_type") else { return Err("the model file has no token types".into()) };
        let family = match g.meta.get("tokenizer.ggml.pre") { Some(Value::Str(p)) if p.starts_with(b"qwen") => Family::Qwen, Some(Value::Str(p)) if p == b"llama4" || p == b"inkling2" => Family::Muse, _ => Family::Tekken };
        let (usual, c) = match family {
            Family::Tekken => (types.iter().take_while(|&&t| t == 3).count() as u32..toks.len() as u32, Control { eos: EOS, think: THINK, think_end: THINK_END, calls: CALLS }),
            Family::Qwen => {
                for (id, want) in [(qwen::END_OF_TEXT, "<|endoftext|>"), (qwen::START, "<|im_start|>"), (qwen::END, "<|im_end|>"), (qwen::SEE, "<|vision_start|>"), (qwen::SEE_END, "<|vision_end|>"), (qwen::IMG, "<|image_pad|>"), (qwen::CALL, "<tool_call>"), (qwen::CALL_END, "</tool_call>"), (qwen::THINK, "<think>"), (qwen::THINK_END, "</think>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this Qwen tokenizer is not supported")); }
                }
                (0..qwen::END_OF_TEXT, Control { eos: qwen::END, think: qwen::THINK, think_end: qwen::THINK_END, calls: qwen::CALL })
            }
            Family::Muse => {
                for (id, want) in [(muse::BEGIN, "<|begin_of_text|>"), (muse::END_OF_TEXT, "<|end_of_text|>"), (muse::END_OF_MESSAGE, "<|eom|>"), (muse::END_OF_TURN, "<|eot|>"), (muse::START, "<|start|>"), (muse::MESSAGE, "<|message|>"), (muse::IMG_START, "<|image_start|>"), (muse::IMG_END, "<|image_end|>"), (muse::IMG, "<|patch|>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this tokenizer is not supported")); }
                }
                (0..muse::BEGIN, Control { eos: muse::END_OF_TURN, think: muse::PAD, think_end: muse::PAD, calls: muse::PAD })
            }
        };
        let base = usual.start;
        // GPT-2 byte-to-character table, reversed
        let mut back: HashMap<char, u8> = HashMap::new();
        let mut extra = 0;
        for b in 0..=255u8 {
            if matches!(b, 33..=126 | 161..=172 | 174..=255) { back.insert(b as char, b); }
            else { back.insert(char::from_u32(256 + extra).unwrap(), b); extra += 1; }
        }
        let mut bytes = Vec::with_capacity(toks.len());
        let mut rank = HashMap::with_capacity(toks.len());
        for (i, t) in toks.iter().enumerate() {
            if !usual.contains(&(i as u32)) { bytes.push(t.clone()); continue; }
            let raw: Vec<u8> = String::from_utf8_lossy(t).chars().map(|c| back.get(&c).copied().ok_or_else(|| format!("token {i} is not byte-encoded"))).collect::<Result<_, _>>()?;
            rank.insert(raw.clone(), i as u32 - base);
            bytes.push(raw);
        }
        let mut ascii = [0; 128];
        for (i, a) in ascii.iter_mut().enumerate() { *a = class(i as u8 as char); }
        Ok(Tokenizer { family, c, bytes, rank, base, usual, ascii, tools: Default::default() })
    }
    pub fn bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map_or(&[], |b| b) }
    pub fn is_special(&self, id: u32) -> bool { !self.usual.contains(&id) }
    /// The ordinary tokens; all others are control tokens.
    pub fn usual(&self) -> std::ops::Range<u32> { self.usual.clone() }
    pub fn len(&self) -> usize { self.bytes.len() }
    /// The token a text starts with in tests.
    pub fn first(&self) -> u32 { match self.family { Family::Tekken => BOS, Family::Qwen => qwen::START, Family::Muse => muse::BEGIN } }
    fn cls(&self, c: char) -> u8 { if (c as u32) < 128 { self.ascii[c as usize] } else { class(c) } }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut cs = Vec::with_capacity(text.len());
        cs.extend(text.chars().map(|c| (c, self.cls(c))));
        let ascii = cs.len() == text.len();
        let mut out = Vec::with_capacity(text.len() / 3);
        // Code and test logs repeat identifiers many times. Memoize complete
        // pre-tokenized pieces within this call only. Output indices survive
        // reallocations, and a collision always falls back to the full BPE.
        let slots = if text.len() < 512 { 0 } else { (text.len() / 8).next_power_of_two().clamp(256, 4096) };
        let mut memo = vec![(&[][..], 0usize, 0usize); slots];
        let (mut i, mut at) = (0, 0);
        while i < cs.len() {
            let j = match self.family { Family::Qwen => split_qwen(&cs, i), f => split(&cs, i, f == Family::Muse) };
            let end = if ascii { j } else { at + cs[i..j].iter().map(|(c, _)| c.len_utf8()).sum::<usize>() };
            let piece = &text.as_bytes()[at..end];
            if slots == 0 || piece.len() > 64 {
                self.bpe(piece, &mut out);
            } else {
                let key = piece.iter().fold(0usize, |h, &b| h.wrapping_mul(31).wrapping_add(b as usize));
                let entry = &mut memo[key & (slots - 1)];
                if entry.0 == piece {
                    out.extend_from_within(entry.1..entry.2);
                } else {
                    let start = out.len();
                    self.bpe(piece, &mut out);
                    *entry = (piece, start, out.len());
                }
            }
            i = j;
            at = end;
        }
        out
    }

    fn bpe(&self, p: &[u8], out: &mut Vec<u32>) {
        if let Some(&r) = self.rank.get(p) { out.push(r + self.base); return; }
        const NONE: u32 = u32::MAX;
        // parts as a linked list over byte positions, best pair from a heap: n log n even for very long runs
        let n = p.len();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut rk = vec![NONE; n];
        let pair = |next: &[usize], i: usize| -> u32 {
            let m = next[i];
            if m >= n { NONE } else { self.rank.get(&p[i..next[m]]).copied().unwrap_or(NONE) }
        };
        let mut heap = std::collections::BinaryHeap::new();
        for i in 0..n {
            rk[i] = pair(&next, i);
            if rk[i] != NONE { heap.push(std::cmp::Reverse((rk[i], i))); }
        }
        while let Some(std::cmp::Reverse((r, i))) = heap.pop() {
            if rk[i] != r { continue; } // stale entry
            let m = next[i];
            next[i] = next[m];
            if next[i] < n { prev[next[i]] = i; }
            rk[m] = NONE;
            rk[i] = pair(&next, i);
            if rk[i] != NONE { heap.push(std::cmp::Reverse((rk[i], i))); }
            if prev[i] < n {
                let q = prev[i];
                rk[q] = pair(&next, q);
                if rk[q] != NONE { heap.push(std::cmp::Reverse((rk[q], q))); }
            }
        }
        let mut i = 0;
        while i < n { out.push(self.rank.get(&p[i..next[i]]).map_or(0, |r| r + self.base)); i = next[i]; }
    }
}

#[test]
fn repeated_pieces_match_uncached_bpe() {
    let mut rank: HashMap<Vec<u8>, u32> = (0..256).map(|i| (vec![i as u8], i)).collect();
    for pair in ["Aa", "BB", "ab", "cd", "abcd", "é", "  ", "\r\n", "⏱"] {
        rank.insert(pair.as_bytes().to_vec(), rank.len() as u32);
    }
    let mut tk = Tokenizer { family: Family::Tekken, c: Control { eos: EOS, think: THINK, think_end: THINK_END, calls: CALLS },
        ascii: std::array::from_fn(|i| class(i as u8 as char)), bytes: vec![], rank, usual: 100..400, base: 100, tools: Default::default() };
    // Aa and BB hash to the same entry. Include multi-byte characters,
    // long pieces and enough unmerged bytes to grow the output repeatedly.
    let sample = "Aa BB Aa BB abcd.abcd() ⏱ café  粗体  \tSää\r\n\"test_01\":true\n";
    for family in [Family::Tekken, Family::Qwen, Family::Muse] {
        tk.family = family;
        for text in [String::new(), "a".repeat(511), "b".repeat(512), "abcdefgh\n".repeat(512), sample.repeat(480)] {
            let chars: Vec<_> = text.char_indices().collect();
            let cs: Vec<_> = chars.iter().map(|&(_, c)| (c, tk.cls(c))).collect();
            let mut reference = vec![];
            let mut i = 0;
            while i < cs.len() {
                let j = if family == Family::Qwen { split_qwen(&cs, i) } else { split(&cs, i, family == Family::Muse) };
                let end = chars.get(j).map_or(text.len(), |c| c.0);
                tk.bpe(&text.as_bytes()[chars[i].0..end], &mut reference);
                i = j;
            }
            assert_eq!(tk.encode(&text), reference);
        }
    }
}

/// End of the piece starting at `i`: the Tekken v15 pattern, alternative by alternative; `muse`: with GPT-4o's differences, which are
/// that 's 't 're 've 'm 'll 'd belong to the word before them and that long numbers are cut from the left.
fn split(s: &[(char, u8)], i: usize, muse: bool) -> usize {
    let n = s.len();
    let upper = |k: usize| matches!(s[k].1, 1 | 3 | 4); // Lu Lt Lm Lo M
    let lower = |k: usize| matches!(s[k].1, 2 | 3 | 4); // Ll Lm Lo M
    let letter = |k: usize| matches!(s[k].1, 1 | 2 | 3);
    let nl = |k: usize| matches!(s[k].0, '\r' | '\n');
    let ws = |k: usize| s[k].0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    let prefix = !nl(i) && !letter(i) && s[i].1 != 5;
    let word = |k: usize| if muse { k + short(s, k) } else { k };
    for start in [if prefix { i + 1 } else { i }, i] {
        let u = run(start, &upper);
        let l = run(u, &lower);
        if l > u || (u > start && lower(u - 1)) { return word(l); }
        // [upper]*[lower]+ can also give back: "ªB" stops after the last char that is in both classes
        if let Some(k) = (start..u).rev().find(|&k| lower(k)) { return word(k + 1); }
    }
    for start in [if prefix { i + 1 } else { i }, i] {
        let u = run(start, &upper);
        if u > start { return word(run(u, &lower)); }
    }
    if s[i].1 == 5 {
        let all = run(i, &|k| s[k].1 == 5) - i;
        if muse { return i + all.min(3); }
        let r = all % 3;
        return i + if r == 0 { 3 } else { r };
    }
    let start = if s[i].0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s[k].1 != 5);
    if j > start { return run(j, &|k| nl(k) || s[k].0 == '/'); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
/// Length of 's|'t|'re|'ve|'m|'ll|'d (any case) at `i`, 0 if there is none. (?i) also matches the long s (U+017F) for s.
fn short(s: &[(char, u8)], i: usize) -> usize {
    let low = |k: usize| s.get(k).map_or('\0', |x| match x.0 { '\u{17F}' => 's', c => c.to_ascii_lowercase() });
    match (low(i), low(i + 1), low(i + 2)) { ('\'', 's' | 't' | 'm' | 'd', _) => 2, ('\'', 'r' | 'v', 'e') | ('\'', 'l', 'l') => 3, _ => 0 }
}
/// End of the piece starting at `i`, the Qwen3.5 pattern:
/// 's|'t|'re|'ve|'m|'ll|'d (any case) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
fn split_qwen(s: &[(char, u8)], i: usize) -> usize {
    let n = s.len();
    let letter = |k: usize| matches!(s[k].1, 1..=4); // L and M
    let nl = |k: usize| matches!(s[k].0, '\r' | '\n');
    let ws = |k: usize| s[k].0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if short(s, i) > 0 { return i + short(s, i); }
    // a mark is no letter: it may stand before the letters, which then may be more marks
    if !nl(i) && !matches!(s[i].1, 1..=3 | 5) { let e = run(i + 1, &letter); if e > i + 1 { return e; } }
    if letter(i) { return run(i, &letter); }
    if s[i].1 == 5 { return i + 1; }
    let start = if s[i].0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s[k].1 != 5);
    if j > start { return run(j, &nl); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
