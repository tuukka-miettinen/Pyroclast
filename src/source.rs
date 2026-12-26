// Text the model may copy, written the way it would write it: agents show files with numbered lines, and the model
// writes them back without the numbers, some models as a JSON string. Only guesses come from here, never the answer.
use crate::json::J;
use crate::tok::{Family, Tokenizer};

/// Shorter runs of numbered lines are not worth it.
const LINES: usize = 3;

/// "  12: text", "12|text", "00012| text", "12<tab>text": the number, and what follows it.
fn numbered(line: &str, compact: bool) -> Option<(u64, &str)> {
    let l = line.trim_start_matches(' ');
    let n = l.bytes().take_while(|b| b.is_ascii_digit()).count();
    if n == 0 || n > 7 { return None; }
    let rest = &l[n..];
    let pipe = if compact { "|" } else { "| " };
    let rest = rest.strip_prefix(": ").or_else(|| rest.strip_prefix(pipe)).or_else(|| rest.strip_prefix('\t')).or_else(|| rest.strip_prefix('\u{2192}'))
        .or_else(|| rest.strip_prefix('|')).or_else(|| (rest == ":").then_some(""))?;
    Some((l[..n].parse().ok()?, rest))
}

/// The runs of numbered lines in `text`, without their numbers.
pub fn files(text: &str) -> Vec<String> {
    numbered_files(text, false)
}

fn numbered_files(text: &str, compact: bool) -> Vec<String> {
    let (mut all, mut now, mut lines, mut last) = (vec![], String::new(), 0, 0);
    let mut end = |now: &mut String, lines: &mut usize| { if *lines >= LINES { all.push(std::mem::take(now)); } now.clear(); *lines = 0; };
    for l in text.lines() {
        match numbered(l, compact) {
            Some((n, rest)) if lines == 0 || n == last + 1 => { now.push_str(rest); now.push('\n'); lines += 1; last = n; }
            Some((n, rest)) => { end(&mut now, &mut lines); now.push_str(rest); now.push('\n'); lines = 1; last = n; }
            None => end(&mut now, &mut lines),
        }
    }
    end(&mut now, &mut lines);
    all
}

/// Hermes returns a JSON object with a string in "content" (read_file) or
/// "output" (terminal). Its pipe immediately precedes the source including
/// indentation. Decode the wrapper once, never change the actual prompt.
fn tool_files(text: &str) -> Option<Vec<String>> {
    if !text.trim_start().starts_with('{') || !text.contains("\\n") { return None; }
    let body = J::parse(text).ok()?;
    let source = body.get("content").or_else(|| body.get("output"))?.str()?;
    if !source.contains('\n') { return None; }
    let files = numbered_files(source, true);
    Some(if files.is_empty() { vec![source.to_string()] } else { files })
}

/// As it stands inside a JSON string.
fn json(s: &str) -> String { let q = crate::json::q(s); q[1..q.len() - 1].to_string() }

/// What the model may copy out of one part of a prompt, in tokens.
fn prepared(tk: &Tokenizer, part: &[u32]) -> Vec<Vec<u32>> {
    let mut out = vec![];
    let calls_in_json = tk.family == Family::Tekken;
    let bytes: Vec<u8> = part.iter().flat_map(|&t| tk.bytes(t).iter().copied()).collect();
    let text = String::from_utf8_lossy(&bytes);
    let files = if calls_in_json { tool_files(&text).unwrap_or_else(|| files(&text)) } else { files(&text) };
    for f in &files {
        out.push(tk.encode(f));
        if calls_in_json { out.push(tk.encode(&json(f))); }
    }
    if files.is_empty() && calls_in_json && text.contains('\n') { out.push(tk.encode(&json(&text))); }
    out
}

/// Number of identical leading token IDs. Equality on whole slices uses
/// the platform's vectorized comparison. Resolve only the first differing
/// block one token at a time.
pub(crate) fn common(a: &[u32], b: &[u32]) -> usize {
    let n = a.len().min(b.len());
    let mut at = 0;
    const BLOCK: usize = 16;
    while n - at >= BLOCK && a[at..at+BLOCK] == b[at..at+BLOCK] { at += BLOCK; }
    at + a[at..n].iter().zip(&b[at..n]).take_while(|(x, y)| x == y).count()
}

/// Cached input and speculative copy candidates for a single slot.
#[derive(Default)]
pub struct Sources {
    ids: Vec<u32>,
    // Ends of complete input spans (including the delimiter) and the
    // corresponding end of the prepared output. Empty spans need no entry.
    ends: Vec<(usize, usize)>,
    ready: Vec<u32>,
}
impl Sources {
    /// Return the files in prompt order. Only rebuild the changed suffix.
    /// No guess may cross a file boundary, marked by a non-token (u32::MAX).
    pub fn of(&mut self, tk: &Tokenizer, ids: &[u32]) -> &[u32] {
        let same = common(&self.ids, ids);
        if same == self.ids.len() && same == ids.len() { return &self.ready; }
        let keep = self.ends.partition_point(|&(i, _)| i <= same);
        self.ends.truncate(keep);
        let (mut at, out) = self.ends.last().copied().unwrap_or_default();
        self.ready.truncate(out);
        for part in ids[at..].split(|&t| tk.is_special(t)) {
            at += part.len() + 1;
            if part.len() < 16 { continue; }
            for file in prepared(tk, part) {
                self.ready.extend(file);
                self.ready.push(u32::MAX);
            }
            if at <= ids.len() { self.ends.push((at, self.ready.len())); }
        }
        self.ids.truncate(same);
        self.ids.extend_from_slice(&ids[same..]);
        &self.ready
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn common_handles_shorter_branches_and_partial_blocks() {
        let a = (0..259).collect::<Vec<_>>();
        let mut b = a.clone();
        for n in 0..=a.len() {
            assert_eq!(common(&a, &b[..n]), n);
            assert_eq!(common(&b[..n], &a), n);
            if n == a.len() { break; }
            b[n] += 1;
            assert_eq!(common(&a, &b), n);
            b[n] -= 1;
        }
    }

    #[test] fn incremental_files_match_a_fresh_scan() {
        let mut tk = crate::tok::tiny_tokenizer();
        for family in [Family::Tekken, Family::Qwen, Family::Muse] {
            tk.family = family;
            let file = tk.encode("1: first line\n2: second line\n3: third line\n");
            let json = tk.encode(r#"{"content":"7|def f(a):\n8|    return a\n9|end"}"#);
            let mut ids = [file.as_slice(), &[1, 2], &json, &[3], &file].concat();
            let mut cache = Sources::default();
            let mut check = |ids: &[u32]| {
                let expected: Vec<u32> = ids.split(|&t| tk.is_special(t)).filter(|p| p.len() >= 16)
                    .flat_map(|p| prepared(&tk, p)).flat_map(|v| v.into_iter().chain([u32::MAX])).collect();
                assert_eq!(cache.of(&tk, ids), expected);
                assert_eq!(cache.of(&tk, ids), expected);
            };
            for i in 0..=ids.len() { check(&ids[..i]); }
            // Replace a separator, change a previous file, then shorten the chat.
            ids[file.len()+1] = 100;
            ids[file.len()] = 100;
            check(&ids);
            ids[7] += 1;
            check(&ids);
            for i in (0..=ids.len()).rev() { check(&ids[..i]); }
        }
    }

    #[test] fn hermes_files_preserve_source_whitespace() {
        let body = r#"{"content":"17|def cost(amount):\n18|    unit = \"€\"\n19|\n20|    return amount, unit","total_lines":20}"#;
        let file = "def cost(amount):\n    unit = \"€\"\n\n    return amount, unit\n";
        assert_eq!(tool_files(body).unwrap(), [file]);
        assert_eq!(tool_files(r#"{"content":"     5|a\n     6| b\n     7|\tc"}"#).unwrap(), ["a\n b\n\tc\n"]);
        assert_eq!(tool_files(r#"{"output":"a\nb\nc","exit_code":0}"#).unwrap(), ["a\nb\nc"]);
        assert_eq!(tool_files(r#"{"content":"1|a\n2|b\n3|c\n10|d\n11|e\n12|f"}"#).unwrap(), ["a\nb\nc\n", "d\ne\nf\n"]);
        for s in [r#"{"content":"x\\ny"}"#, r#"{"content":"a\nb""#, r#"{"content":[{"text":"x\ny"}]}"#,
                  r#"{"name":"a\nb"}"#, "012| not json\n013| text"] {
            assert!(tool_files(s).is_none());
        }
    }
    #[test] fn numbers_of_lines_go() {
        let t = "<file>\n1: fn a() {\n2:     b: 5\n3:\n4: }\n</file>\n7: x\n8: y\n";
        assert_eq!(files(t), ["fn a() {\n    b: 5\n\n}\n"]);
        assert_eq!(files("   9\ta\n  10\tb\n  11\tc"), ["a\nb\nc\n"]);
        assert_eq!(files("00001| a\n00002| \n00003| c\n1: x\n2: y\n3: z"), ["a\n\nc\n", "x\ny\nz\n"]);
        assert!(files("3 apples\n4 pears\n5 plums\n1999: a year\n12 : no").is_empty());
        assert_eq!(json("a \"b\"\n\tc\\"), "a \\\"b\\\"\\n\\tc\\\\");
    }
}
