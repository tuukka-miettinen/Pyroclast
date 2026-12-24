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

/// The parts of the last prompt with their texts: a chat that goes on only adds to them.
#[derive(Default)]
pub struct Sources { parts: Vec<(Vec<u32>, Vec<Vec<u32>>)> }
impl Sources {
    /// What the model may copy out of the prompt `ids`, in tokens, in the order of the prompt.
    pub fn of(&mut self, tk: &Tokenizer, ids: &[u32]) -> Vec<Vec<u32>> {
        let mut n = 0;
        for part in ids.split(|&t| tk.is_special(t)).filter(|p| p.len() >= 16) {
            if self.parts.get(n).is_none_or(|p| p.0 != part) { self.parts.truncate(n); self.parts.push((part.to_vec(), prepared(tk, part))); }
            n += 1;
        }
        self.parts.truncate(n);
        self.parts.iter().flat_map(|p| p.1.iter().cloned()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
