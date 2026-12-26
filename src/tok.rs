// The tokenizers, read from the GGUF metadata: Tekken v15 (NemoChonk), Qwen3.5 (Qwen4), DeepSeek's and Muse Glimmer's, which cuts text like
// GPT-4o's. All are byte-level BPE and differ in how text is cut into pieces first, and in where the control tokens are.
use crate::gguf::{Gguf, Value};
use crate::unicode::{RUNS, SIGNS};
use std::collections::HashMap;
use std::sync::Arc;

/// Exact encodings of complete tool blocks, scoped to this tokenizer. Only the
/// most recent completed opt-in prompt is retained between requests.
/// Concurrent readers can share its blocks. Never cache a partial BPE segment.
#[derive(Default)]
pub(crate) struct ToolBlocks {
    entries: HashMap<Arc<str>, Arc<[u32]>>,
    bytes: usize,
}

impl ToolBlocks {
    const LIMIT: usize = 4 << 20;
    pub(crate) fn append(&mut self, previous: &Self, text: &str, ids: &mut Vec<u32>, encode: impl FnOnce() -> Vec<u32>) {
        if !(512..=Self::LIMIT).contains(&text.len()) {
            ids.extend(encode());
            return;
        }
        if let Some(tokens) = self.entries.get(text) {
            ids.extend_from_slice(tokens);
            return;
        }
        let (key, tokens): (_, Arc<[u32]>) = match previous.entries.get_key_value(text) {
            Some((key, tokens)) => (Some(key.clone()), tokens.clone()),
            None => (None, encode().into()),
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
    old.append(&ToolBlocks::default(), &text, &mut vec![], || vec![2, 3]);
    new.append(&old, &text, &mut ids, || panic!("previous message missed"));
    new.append(&old, &text, &mut ids, || panic!("duplicate missed"));
    new.append(&old, &(text.clone() + " "), &mut ids, || vec![2, 3, 4]);
    new.append(&old, "short", &mut ids, || vec![5]);
    assert_eq!(ids, [1, 2, 3, 2, 3, 2, 3, 4, 5]);
    assert_eq!(new.entries.len(), 2);
    new.append(&old, &"x".repeat(ToolBlocks::LIMIT), &mut ids, || vec![6]);
    assert_eq!(ids.last(), Some(&6));
    assert_eq!(new.entries.len(), 2);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                let mut other = ToolBlocks::default();
                let mut ids = vec![];
                other.append(&old, &text, &mut ids, || panic!("concurrent reader missed"));
                assert_eq!(ids, [2, 3]);
                let entry = |blocks: &ToolBlocks| blocks.entries[text.as_str()].clone();
                assert!(Arc::ptr_eq(&entry(&new), &entry(&other)));
                assert_eq!(other.bytes, text.len() + 8);
            });
        }
    });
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
pub enum Family { Tekken, Qwen, Muse, DeepSeek }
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

pub mod deepseek {
    pub const BEGIN: u32 = 0;
    pub const END: u32 = 1;
    pub const PAD: u32 = 2;
    pub const USUAL_END: u32 = 128000;
    pub const SYSTEM: u32 = 128799;
    pub const USER: u32 = 128803;
    pub const ASSISTANT: u32 = 128804;
    pub const THINK: u32 = 128821;
    pub const THINK_END: u32 = 128822;
    pub const DSML: u32 = 128825;
    pub const REMINDER: u32 = 128828;
    pub const IMG: u32 = 129264;
}

pub struct Tokenizer { pub family: Family, pub next: bool, pub c: Control, bytes: Vec<Vec<u8>>, rank: HashMap<Vec<u8>, u32>, short: Vec<u32>, base: u32, usual: std::ops::Range<u32>, ascii: [u8; 128], pub(crate) tools: std::sync::Mutex<Arc<ToolBlocks>> }

const NO_RANK: u32 = u32::MAX;
const SMALL: usize = 16;

// The first round of BPE only needs the ranks of single bytes and pairs.
// Index the vocabulary once. No part of a user's text lives in this table.
fn byte_ranks(rank: &HashMap<Vec<u8>, u32>) -> Vec<u32> {
    let mut table = vec![NO_RANK; 256 + 65536];
    for (bytes, &value) in rank {
        match bytes[..] {
            [a] => table[a as usize] = value,
            [a, b] => table[256 + a as usize * 256 + b as usize] = value,
            _ => {}
        }
    }
    table
}

fn class(c: char) -> u8 { RUNS[RUNS.partition_point(|r| r.0 <= c as u32) - 1].1 }

impl Tokenizer {
    pub fn load(g: &Gguf) -> Result<Tokenizer, String> {
        let Some(Value::Strs(toks)) = g.meta.get("tokenizer.ggml.tokens") else { return Err("the model file has no tokenizer".into()) };
        let Some(Value::Ints(types)) = g.meta.get("tokenizer.ggml.token_type") else { return Err("the model file has no token types".into()) };
        let family = match g.meta.get("tokenizer.ggml.pre") { Some(Value::Str(p)) if p.starts_with(b"qwen") => Family::Qwen, Some(Value::Str(p)) if p == b"llama4" || p == b"inkling2" => Family::Muse, Some(Value::Str(p)) if p == b"joyai-llm" => Family::DeepSeek, _ => Family::Tekken };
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
            Family::DeepSeek => {
                use deepseek::*;
                for (id, want) in [(BEGIN, "<｜begin▁of▁sentence｜>"), (END, "<｜end▁of▁sentence｜>"), (PAD, "<｜▁pad▁｜>"), (SYSTEM, "<｜System｜>"), (USER, "<｜User｜>"), (ASSISTANT, "<｜Assistant｜>"), (THINK, "<think>"), (THINK_END, "</think>"), (DSML, "｜DSML｜"), (REMINDER, "<｜latest_reminder｜>"), (IMG, "<｜deepseek_image｜>")] {
                    if toks.get(id as usize).map(|t| &t[..]) != Some(want.as_bytes()) { return Err(format!("token {id} is not {want}: this DeepSeek tokenizer is not supported")); }
                }
                if types[PAD as usize + 1..USUAL_END as usize].iter().any(|&t| t != 1) { return Err("the ordinary tokens are not where DeepSeek has them: this tokenizer is not supported".into()); }
                (PAD + 1..USUAL_END, Control { eos: END, think: THINK, think_end: THINK_END, calls: PAD })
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
        let short = byte_ranks(&rank);
        Ok(Tokenizer { family, next: crate::is_next(g), c, bytes, rank, short, base, usual, ascii, tools: Default::default() })
    }
    pub fn bytes(&self, id: u32) -> &[u8] { self.bytes.get(id as usize).map_or(&[], |b| b) }
    pub fn is_special(&self, id: u32) -> bool { !self.usual.contains(&id) }
    /// The ordinary tokens; all others are control tokens.
    pub fn usual(&self) -> std::ops::Range<u32> { self.usual.clone() }
    pub fn len(&self) -> usize { self.bytes.len() }
    /// The token a text starts with in tests.
    pub fn first(&self) -> u32 { match self.family { Family::Tekken => BOS, Family::Qwen => qwen::START, Family::Muse => muse::BEGIN, Family::DeepSeek => deepseek::BEGIN } }
    fn cls(&self, c: char) -> u8 { if (c as u32) < 128 { self.ascii[c as usize] } else { class(c) } }

    // ASCII code can be indexed directly. Only allocate a per-character
    // table for texts where character and byte offsets may differ.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_ascii() {
            let bytes = text.as_bytes();
            self.encode_chars::<true>(text, bytes.len(), |i| {
                let b = bytes[i];
                (b as char, self.ascii[b as usize])
            })
        } else {
            let cs: Vec<_> = text.chars().map(|c| (c, self.cls(c))).collect();
            self.encode_chars::<false>(text, cs.len(), |i| cs[i])
        }
    }

    fn encode_chars<const ASCII: bool>(&self, text: &str, len: usize, at_char: impl Fn(usize) -> (char, u8) + Copy) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3);
        // Code and test logs repeat identifiers many times. Memoize complete
        // pre-tokenized pieces within this call only. Output indices survive
        // reallocations, and a collision always falls back to the full BPE.
        let slots = if text.len() < 512 { 0 } else { (text.len() / 8).next_power_of_two().clamp(256, 16384) };
        let mut memo = vec![(&[][..], 0usize, 0usize); slots];
        let (mut i, mut at, mut number_end, mut part) = (0, 0, 0, 0);
        while i < len {
            let j = match self.family {
                Family::Qwen => split_qwen(at_char, len, i),
                Family::DeepSeek => split_deepseek(at_char, len, i, &mut part),
                f => split(at_char, len, i, f == Family::Muse, ASCII, &mut number_end),
            };
            let end = if ASCII { j } else { at + (i..j).map(|k| at_char(k).0.len_utf8()).sum::<usize>() };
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
        let n = p.len();
        if n == 0 || n > SMALL { return self.bpe_heap(p, out); }
        let rank = |piece: &[u8]| match *piece {
            [a] => self.short[a as usize],
            [a, b] => self.short[256 + a as usize * 256 + b as usize],
            _ => self.rank.get(piece).copied().unwrap_or(NO_RANK),
        };
        let direct = rank(p);
        if direct != NO_RANK { out.push(direct + self.base); return; }

        // For short identifiers the whole merge queue fits on the stack.
        // A part is indexed by its first byte. Only the two neighbouring
        // pairs change after a merge. Break ties at the lowest byte index,
        // as the heap does for longer pieces.
        let (mut next, mut prev) = ([0u8; SMALL], [0u8; SMALL]);
        let (mut pair, mut part) = ([NO_RANK; SMALL], [NO_RANK; SMALL]);
        for i in 0..n-1 {
            next[i] = (i + 1) as u8;
            prev[i+1] = i as u8;
            pair[i] = rank(&p[i..i+2]);
        }
        next[n-1] = n as u8;
        loop {
            let (mut best, mut i) = (NO_RANK, 0);
            for (j, &r) in pair[..n-1].iter().enumerate() {
                if r < best { best = r; i = j; }
            }
            if best == NO_RANK { break; }
            let m = next[i] as usize;
            let end = next[m] as usize;
            part[i] = best;
            next[i] = end as u8;
            pair[m] = NO_RANK;
            pair[i] = if end < n {
                prev[end] = i as u8;
                rank(&p[i..next[end] as usize])
            } else { NO_RANK };
            if i > 0 {
                let left = prev[i] as usize;
                pair[left] = rank(&p[left..end]);
            }
        }
        let mut i = 0;
        while i < n {
            let r = if part[i] == NO_RANK { self.short[p[i] as usize] } else { part[i] };
            out.push(if r == NO_RANK { 0 } else { r + self.base });
            i = next[i] as usize;
        }
    }

    fn bpe_heap(&self, p: &[u8], out: &mut Vec<u32>) {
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

#[cfg(test)]
pub(crate) fn tiny_tokenizer() -> Tokenizer {
    let mut rank: HashMap<Vec<u8>, u32> = (0..256).map(|i| (vec![i as u8], i)).collect();
    for pair in ["Aa", "BB", "ab", "cd", "abcd", "é", "  ", "\r\n", "⏱", "aa", "aaa", "bc", "bcd", "ba", "abc", "aaab"] {
        rank.insert(pair.as_bytes().to_vec(), rank.len() as u32);
    }
    let mut bytes = vec![vec![]; 100+rank.len()];
    for (piece, &r) in &rank { bytes[100+r as usize] = piece.clone(); }
    Tokenizer { family: Family::Tekken, next: false, c: Control { eos: EOS, think: THINK, think_end: THINK_END, calls: CALLS },
        ascii: std::array::from_fn(|i| class(i as u8 as char)), usual: 100..bytes.len() as u32,
        bytes, short: byte_ranks(&rank), rank, base: 100, tools: Default::default() }
}

#[test]
fn short_merges_match_the_heap() {
    let mut tk = tiny_tokenizer();
    tk.rank.remove(&[255u8][..]);
    tk.short = byte_ranks(&tk.rank);
    let mut seed = 1031u32;
    for len in 0..=SMALL+1 {
        for alphabet in [b"aaaa".as_slice(), b"aaaabbcd", b"AaBBabcd\r\n \0\xff"] {
            for _ in 0..120 {
                let bytes: Vec<_> = (0..len).map(|_| {
                    seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
                    alphabet[seed as usize % alphabet.len()]
                }).collect();
                let (mut reference, mut got) = (vec![42], vec![42]);
                tk.bpe_heap(&bytes, &mut reference);
                tk.bpe(&bytes, &mut got);
                assert_eq!(got, reference, "input {bytes:?}");
            }
        }
    }
}

#[test]
fn repeated_pieces_match_uncached_bpe() {
    let mut tk = tiny_tokenizer();
    // Aa and BB hash to the same entry. Include multi-byte characters,
    // long pieces and enough unmerged bytes to grow the output repeatedly.
    let sample = "Aa BB Aa BB abcd.abcd() ⏱ café  粗体  \tSää\r\n\"test_01\":true\n";
    for family in [Family::Tekken, Family::Qwen, Family::Muse, Family::DeepSeek] {
        tk.family = family;
        for text in [String::new(), "a".repeat(511), "b".repeat(512), "abcdefgh\n".repeat(512), sample.repeat(480),
                     "1234567 abcABCd A's ISO_00900\r\n\t   \x0b//BB".repeat(90), (0..=127u8).map(char::from).collect()] {
            let chars: Vec<_> = text.char_indices().collect();
            let cs: Vec<_> = chars.iter().map(|&(_, c)| (c, tk.cls(c))).collect();
            let mut reference = vec![];
            let mut i = 0;
            while i < cs.len() {
                let j = if family == Family::Qwen { split_qwen(|j| cs[j], cs.len(), i) }
                        else if family == Family::DeepSeek { split_deepseek(|j| cs[j], cs.len(), i, &mut 0) }
                        else { split(|j| cs[j], cs.len(), i, family == Family::Muse, false, &mut 0) };
                let end = chars.get(j).map_or(text.len(), |c| c.0);
                tk.bpe_heap(&text.as_bytes()[chars[i].0..end], &mut reference);
                i = j;
            }
            assert_eq!(tk.encode(&text), reference);
        }
    }
}

#[test]
fn decimal_runs_keep_their_grouping() {
    // All characters here are in Unicode number class 5. Only Tekken
    // starts with a short group when the run length is not divisible by 3.
    for digit in ['7', '٧'] {
        for muse in [false, true] {
            for n in [1, 2, 3, 4, 5, 6, 32_768] {
                let (mut i, mut end) = (0, 0);
                while i < n {
                    let j = split(|_| (digit, class(digit)), n, i, muse, digit.is_ascii(), &mut end);
                    let width = if muse { 3.min(n-i) } else { (n-i-1)%3+1 };
                    assert_eq!((j, end), (i+width, n));
                    i = j;
                }
            }
        }
    }
}

/// End of the piece starting at `i`: the Tekken v15 pattern, alternative by alternative; `muse`: with GPT-4o's differences, which are
/// that 's 't 're 've 'm 'll 'd belong to the word before them and that long numbers are cut from the left.
fn split(s: impl Fn(usize) -> (char, u8) + Copy, n: usize, i: usize, muse: bool, ascii: bool, number_end: &mut usize) -> usize {
    let upper = |k: usize| matches!(s(k).1, 1 | 3 | 4); // Lu Lt Lm Lo M
    let lower = |k: usize| matches!(s(k).1, 2 | 3 | 4); // Ll Lm Lo M
    let letter = |k: usize| matches!(s(k).1, 1 | 2 | 3);
    let nl = |k: usize| matches!(s(k).0, '\r' | '\n');
    let ws = |k: usize| s(k).0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if s(i).1 == 5 {
        // Tekken groups digits from the right. Find the end of each run
        // once, including when a tool sends a very long decimal string.
        if i >= *number_end { *number_end = run(i, &|k| s(k).1 == 5); }
        let all = *number_end - i;
        if muse { return i + all.min(3); }
        let r = all % 3;
        return i + if r == 0 { 3 } else { r };
    }
    let prefix = !nl(i) && !letter(i);
    let word = |k: usize| if muse { k + short(s, n, k) } else { k };
    if ascii {
        // On ASCII the upper and lower classes never overlap. A single
        // pass handles both word alternatives without backtracking.
        let start = i + prefix as usize;
        let end = run(run(start, &upper), &lower);
        if end > start { return word(end); }
    } else {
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
    }
    let start = if s(i).0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s(k).1 != 5);
    if j > start { return run(j, &|k| nl(k) || s(k).0 == '/'); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
/// Length of 's|'t|'re|'ve|'m|'ll|'d (any case) at `i`, 0 if there is none. (?i) also matches the long s (U+017F) for s.
fn short(s: impl Fn(usize) -> (char, u8) + Copy, n: usize, i: usize) -> usize {
    let low = |k: usize| if k >= n { '\0' } else { match s(k).0 { '\u{17F}' => 's', c => c.to_ascii_lowercase() } };
    match (low(i), low(i + 1), low(i + 2)) { ('\'', 's' | 't' | 'm' | 'd', _) => 2, ('\'', 'r' | 'v', 'e') | ('\'', 'l', 'l') => 3, _ => 0 }
}
/// End of the piece starting at `i`, the Qwen3.5 pattern:
/// 's|'t|'re|'ve|'m|'ll|'d (any case) | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ | \p{N} | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
fn split_qwen(s: impl Fn(usize) -> (char, u8) + Copy, n: usize, i: usize) -> usize {
    let letter = |k: usize| matches!(s(k).1, 1..=4); // L and M
    let nl = |k: usize| matches!(s(k).0, '\r' | '\n');
    let ws = |k: usize| s(k).0.is_whitespace();
    let run = |mut k: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if s(i).0 == '\'' { let suffix = short(s, n, i); if suffix > 0 { return i + suffix; } }
    // a mark is no letter: it may stand before the letters, which then may be more marks
    if !nl(i) && !matches!(s(i).1, 1..=3 | 5) { let e = run(i + 1, &letter); if e > i + 1 { return e; } }
    if letter(i) { return run(i, &letter); }
    if s(i).1 == 5 { return i + 1; }
    let start = if s(i).0 == ' ' { i + 1 } else { i };
    let j = run(start, &|k| !ws(k) && !letter(k) && s(k).1 != 5);
    if j > start { return run(j, &nl); }
    let e = run(i, &ws);
    if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return k + 1; }
    if e == n || e - i < 2 { e.max(i + 1) } else { e - 1 }
}
/// Punctuation or a symbol.
fn sign(c: char) -> bool { if c.is_ascii() { c.is_ascii_punctuation() } else { let i = SIGNS.partition_point(|r| r.0 <= c as u32); i > 0 && (c as u32) < SIGNS[i - 1].1 } }
/// End of the piece starting at `i`, DeepSeek's way: first \p{N}{1,3} is cut out, then runs of Chinese characters and kana, and what lies
/// between them is cut by itself:
/// [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ | ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
/// `part`: where the part between such characters ends that the last piece came from; looked for once per part, not once per piece.
fn split_deepseek(s: impl Fn(usize) -> (char, u8) + Copy, len: usize, i: usize, part: &mut usize) -> usize {
    let far = |k: usize| matches!(s(k).0, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{30FF}');
    let run = |mut k: usize, n: usize, f: &dyn Fn(usize) -> bool| { while k < n && f(k) { k += 1; } k };
    if s(i).1 == 5 { return run(i, len.min(i + 3), &|k| s(k).1 == 5); }
    if far(i) { return run(i, len, &far); }
    if *part <= i { *part = run(i, len, &|k| s(k).1 != 5 && !far(k)); }
    let n = *part;
    let letter = |k: usize| matches!(s(k).1, 1..=4); // L and M
    let nl = |k: usize| matches!(s(k).0, '\r' | '\n');
    let ws = |k: usize| s(k).0.is_whitespace();
    let piece = |i: usize| -> Option<usize> {
        if s(i).0.is_ascii_punctuation() { let e = run(i + 1, n, &|k| s(k).0.is_ascii_alphabetic()); if e > i + 1 { return Some(e); } }
        if !nl(i) && !matches!(s(i).1, 1..=3) && !sign(s(i).0) { let e = run(i + 1, n, &letter); if e > i + 1 { return Some(e); } }
        if letter(i) { return Some(run(i, n, &letter)); }
        let start = if s(i).0 == ' ' { i + 1 } else { i };
        let j = run(start, n, &|k| sign(s(k).0));
        if j > start { return Some(run(j, n, &nl)); }
        let e = run(i, n, &ws);
        if let Some(k) = (i..e).rev().find(|&k| nl(k)) { return Some(k + 1); }
        if e == i { None } else if e == n || e - i < 2 { Some(e) } else { Some(e - 1) }
    };
    // what fits nothing stays together up to where something fits again
    piece(i).unwrap_or_else(|| (i + 1..n).find(|&k| piece(k).is_some()).unwrap_or(n))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn deepseek_pieces() {
        let cut = |t: &str| { let s: Vec<(char, u8)> = t.chars().map(|c| (c, class(c))).collect(); let (mut i, mut part, mut out) = (0, 0, vec![]); while i < s.len() { let j = split_deepseek(|k| s[k], s.len(), i, &mut part); assert_eq!(j, split_deepseek(|k| s[k], s.len(), i, &mut 0)); out.push(s[i..j].iter().map(|x| x.0).collect::<String>()); i = j; } out };
        assert_eq!(cut("Hello world, it's 12345 x"), ["Hello", " world", ",", " it", "'s", " ", "123", "45", " x"]);
        assert_eq!(cut("a.b (foo) \"bar\"!\n\nnext"), ["a", ".b", " (", "foo", ")", " \"", "bar", "\"!\n\n", "next"]);
        assert_eq!(cut("  two   three  \n \n    x"), [" ", " two", "  ", " three", "  \n \n", "   ", " x"]);
        assert_eq!(cut("end  "), ["end", "  "]);
        assert_eq!(cut("n  7"), ["n", "  ", "7"]); // the digit is cut out first: nothing follows the spaces
        assert_eq!(cut("中文字と kana。1年"), ["中文字と", " kana", "。", "1", "年"]);
        assert_eq!(cut("\u{1}\u{2}?"), ["\u{1}\u{2}", "?"]);
        assert_eq!(cut("\u{1}\u{2}ab"), ["\u{1}", "\u{2}ab"]);
        assert_eq!(cut("€5 – ok"), ["€", "5", " –", " ok"]);
        let t = std::time::Instant::now(); // a long text without digits, once cut in quadratic time
        let s: Vec<(char, u8)> = "word ".repeat(200_000).chars().map(|c| (c, class(c))).collect();
        let (mut i, mut part, mut k) = (0, 0, 0);
        while i < s.len() { i = split_deepseek(|k| s[k], s.len(), i, &mut part); k += 1; }
        assert_eq!(k, 200_001);
        assert!(t.elapsed().as_secs() < 5);
    }
}
