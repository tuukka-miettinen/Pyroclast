// OpenAI chat messages -> DeepSeek V4.1's prompt, and its tool calls -> JSON. The layout follows the chat template in the GGUF file; the
// text of a message never becomes a control token.
use crate::json::J;
use crate::prompt::{meaning_of, role, url, Look, Memory, Out, Prompt, Start, PICTURE};
use crate::qwen4::chat::{kinds, value};
use crate::tok::{deepseek::*, Tokenizer};

/// The token that marks the tags of a tool call, as text.
pub const MARK: &str = "｜DSML｜";
const TOOLS: &str = r#"## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<｜DSML｜ calls>" block like the following:

<｜DSML｜ calls>
<｜DSML｜ invoke name="$TOOL_NAME">
<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>
...
</｜DSML｜ invoke>
<｜DSML｜ invoke name="$TOOL_NAME2">
...
</｜DSML｜ invoke>
</｜DSML｜ calls>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.

Otherwise, output directly after </think> with tool calls or final response.

### Available Tool Schemas

"#;

/// How much the model shall think, 1 to 100; None: answer at once.
fn effort(body: &J) -> Result<Option<usize>, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    let off = |k: &str| kw(k).or(body.get(k)) == Some(&J::Bool(false));
    if off("enable_thinking") || off("thinking") { return Ok(None); }
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort"));
    let n = match set { None => return Ok(Some(75)), Some(J::Str(s)) => match s.as_str() { "none" | "off" => return Ok(None), "minimal" | "low" => return Ok(Some(50)), "medium" | "high" | "xhigh" => return Ok(Some(75)), "max" => return Ok(Some(100)), s => s.parse().ok() }, Some(x) => x.num() };
    match n { Some(n) if (1.0..=100.0).contains(&n) => Ok(Some(n as usize)), _ => Err("reasoning_effort is unknown: use off, low, high, max or a number from 1 to 100".into()) }
}

impl Out<'_> {
    /// Text of the template: the mark in it is the control token.
    fn tags(&mut self, s: &str) { for (i, x) in s.split(MARK).enumerate() { if i > 0 { self.special(DSML); } self.text(x); } }
    /// A message's content; its parts stand an empty line apart.
    fn parts(&mut self, m: &J, some: &mut bool) -> Result<(), String> {
        let mut gap = |o: &mut Self| { if *some { o.text("\n\n"); } *some = true; };
        match m.get("content") {
            None | Some(J::Null) => gap(self),
            Some(J::Str(s)) => { gap(self); self.text(s); }
            Some(J::Arr(parts)) => for p in parts {
                match p.get("type").and_then(|t| t.str()).unwrap_or("text") {
                    _ if p.str().is_some() => { gap(self); self.text(p.str().unwrap()); }
                    "text" | "input_text" | "output_text" => { gap(self); self.text(p.get("text").and_then(|t| t.str()).unwrap_or("")); }
                    "image" | "image_url" | "input_image" => {
                        gap(self);
                        let Some(look) = self.look else { self.text(PICTURE); continue };
                        if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
                        let pic = look(url(p).ok_or("a picture part has no picture")?)?;
                        self.flush();
                        let at = self.ids.len();
                        self.ids.extend(pic.ids());
                        self.pictures.push((at, pic));
                    }
                    "thinking" | "reasoning" => {}
                    kind => return Err(format!("content of type '{kind}' is not supported")),
                }
            },
            Some(_) => return Err("a message's content must be text or a list of parts".into()),
        }
        Ok(())
    }
    fn invokes(&mut self, calls: &[J]) -> Result<(), String> {
        if calls.is_empty() { return Ok(()); }
        self.tags("\n\n<｜DSML｜ calls>");
        for c in calls {
            let f = c.get("function").unwrap_or(c);
            self.tags("\n<｜DSML｜ invoke name=\"");
            self.text(f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?);
            self.text("\">\n");
            let args = match f.get("arguments") { Some(J::Str(s)) if s.trim().is_empty() => None, Some(J::Str(s)) => Some(J::parse(s).unwrap_or(J::Str(s.clone()))), a => a.cloned() };
            let args = match args { Some(J::Obj(o)) => o, None | Some(J::Null) => vec![], Some(x) => vec![("arguments".into(), x)] };
            for (i, (k, v)) in args.iter().enumerate() {
                if i > 0 { self.text("\n"); }
                self.tags("<｜DSML｜ parameter name=\"");
                self.text(&format!("{k}\" string=\"{}\">{}", v.str().is_some(), v.str().map_or_else(|| v.python(), |s| s.to_string())));
                self.tags("</｜DSML｜ parameter>");
            }
            self.tags("\n</｜DSML｜ invoke>");
        }
        self.tags("\n</｜DSML｜ calls>");
        Ok(())
    }
}

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    let effort = effort(body)?;
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<(String, &J)> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| { let f = t.get("function").unwrap_or(t); Some((f.get("name")?.str()?.to_string(), f)) }).collect();
    let form = body.get("response_format").filter(|f| f.get("type").and_then(|t| t.str()) == Some("json_schema"));
    let system = role(&msgs[0]) == "system";

    o.special(BEGIN);
    if effort.is_some() || system || !tools.is_empty() || form.is_some() { o.special(SYSTEM); }
    if let Some(n) = effort { o.text(&format!("Reasoning Effort: {n} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")); }
    if system { o.parts(&msgs[0], &mut false)?; }
    if !tools.is_empty() {
        o.text("\n\n");
        o.tags(&TOOLS.replace("\r\n", "\n")); // files keep the line ends of whoever checked them out
        for (i, t) in tools.iter().enumerate() { if i > 0 { o.text("\n"); } o.text(&t.1.python()); }
        o.text("\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n");
    }
    if let Some(f) = form { o.text(&format!("\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{}", f.python())); }

    // Thoughts from before the last question are left out, unless there are tools.
    let last = msgs.iter().rposition(|m| matches!(role(m), "user" | "system")).unwrap_or(0);
    let keep = |i: usize| effort.is_some() && (!tools.is_empty() || i > last);
    let mut base = 0;
    let mut open = false; // the last message is an answer to be continued
    let mut i = system as usize;
    let mut order: Vec<&str> = vec![]; // ids of the latest tool calls
    while i < msgs.len() {
        let m = &msgs[i];
        match role(m) {
            "system" => { o.special(SYSTEM); o.parts(m, &mut false)?; }
            // results of tools and what the user says next are one message
            "user" | "tool" => {
                if base == 0 { o.flush(); base = o.ids.len(); }
                o.special(USER);
                let mut some = false;
                let n = msgs[i..].iter().take_while(|m| matches!(role(m), "user" | "tool")).count();
                // the results in the order of the calls, if every result says which call it belongs to
                let mut run: Vec<(Option<usize>, &J)> = msgs[i..i + n].iter().filter(|m| role(m) == "tool").map(|m| (m.get("tool_call_id").and_then(|x| x.str()).and_then(|x| order.iter().position(|o| *o == x)), m)).collect();
                if run.iter().all(|r| r.0.is_some()) { run.sort_by_key(|r| r.0); }
                let mut run = run.into_iter();
                for m in &msgs[i..i + n] {
                    if role(m) == "user" { o.parts(m, &mut some)?; continue; }
                    if some { o.text("\n\n"); }
                    some = true;
                    o.text("<tool_result>");
                    o.parts(run.next().unwrap().1, &mut false)?;
                    o.text("</tool_result>");
                }
                i += n - 1;
            }
            "assistant" => {
                let calls = m.get("tool_calls").map_or(&[][..], |c| c.arr());
                order = calls.iter().filter_map(|c| c.get("id")?.str()).collect();
                open = i + 1 == msgs.len() && m.get("prefix").is_some_and(|p| p.is_true());
                o.special(ASSISTANT);
                if let Some(ids) = meaning_of(m).filter(|_| !open).and_then(|k| memory.get(&k)) {
                    // its own words; thoughts included, if they stay
                    o.ids.extend(&ids[if keep(i) { 0 } else { ids.iter().position(|&t| t == THINK_END).unwrap_or(0) }..]);
                } else {
                    if keep(i) { o.special(THINK); o.text(m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).unwrap_or("")); }
                    o.special(THINK_END);
                    o.parts(m, &mut false)?;
                    o.invokes(calls)?;
                }
                if !open { o.special(END); }
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
        i += 1;
    }
    let mut start = Start::Text;
    let mut begun = vec![];
    if !open {
        // A prior invocation is an example of DSML even after removing
        // tool schemas. Explain this turn's restriction as well as masking
        // the control token, or the model may imitate a call in plain text.
        if no_tools && form.is_none() && msgs.iter().any(|m| role(m) == "tool"
            || m.get("tool_calls").is_some_and(|v| !v.arr().is_empty())) {
            o.special(SYSTEM);
            o.text("Tools are disabled for this response. Answer the user directly without calling tools or writing tool-call markup.");
        }
        o.special(ASSISTANT);
        let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
        if let Some(n) = named {
            if !tools.iter().any(|t| t.0 == n) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
            start = Start::ToolArgs(n.into());
        } else if choice.and_then(|c| c.str()) == Some("required") {
            if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
            start = Start::ToolName;
        }
        begun.push(if effort.is_none() || start != Start::Text { THINK_END } else { THINK });
        o.ids.extend(&begun);
        o.tags(&begin(&start));
    }
    o.flush();
    let schemas = tools.iter().map(|t| (t.0.clone(), t.1.get("parameters").cloned().unwrap_or(J::Null))).collect();
    Ok(Prompt { ids: o.ids, start, tools: tools.into_iter().map(|t| t.0).collect(), base, pictures: o.pictures, begun, schemas })
}
/// How a forced call begins: up to where a token of the model ends anyway.
pub fn begin(s: &Start) -> String { match s { Start::Text => String::new(), Start::ToolName => format!("\n\n<{MARK} calls>\n"), Start::ToolArgs(n) => format!("\n\n<{MARK} calls>\n<{MARK} invoke name=\"{n}\">\n") } }
/// Whether all calls (`one`: the first call) have been written.
pub fn over(raw: &str, one: bool) -> bool { raw.trim_end().ends_with(if one { "</｜DSML｜ invoke>" } else { "</｜DSML｜ calls>" }) }

/// The calls in a block, as name and JSON arguments. `whole`: the model ended the answer itself.
pub fn calls(raw: &str, schemas: &[(String, J)], whole: bool) -> Vec<(String, String)> {
    const OPEN: &str = "<｜DSML｜ invoke name=\"";
    const PARAMETER: &str = "<｜DSML｜ parameter name=\"";
    const CLOSE: &str = "</｜DSML｜ parameter>";
    const END: &str = "</｜DSML｜ invoke>";
    let mut found = vec![];
    let mut s = raw;
    while let Some((_, rest)) = s.split_once(OPEN) {
        let Some((name, mut rest)) = rest.split_once("\">") else { break };
        let schema = schemas.iter().find(|t| t.0 == name).map(|t| &t.1);
        let mut args: Vec<(String, J)> = vec![];
        while let Some(r) = rest.trim_start().strip_prefix(PARAMETER) {
            let Some((head, r)) = r.split_once("\">") else { break };
            let (key, text) = match head.split_once("\" string=\"") { Some((k, t)) => (k, Some(t == "true")), None => (head, None) };
            // the value may contain the closing tag itself: the real one is followed by the next tag
            let end = r.match_indices(CLOSE).map(|x| x.0).find(|&at| { let t = r[at + CLOSE.len()..].trim_start(); t.is_empty() || t.starts_with(PARAMETER) || t.starts_with(END) });
            let (v, after) = match end { Some(at) => (&r[..at], &r[at + CLOSE.len()..]), None if !whole => return found, None => match r.rfind(END) { Some(at) => (&r[..at], &r[at..]), None => (r, "") } };
            let v = match (text, J::parse(v)) {
                (Some(true), _) => J::Str(v.into()),
                (Some(false), Ok(j)) => j,
                _ => value(v, &schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(key)).map_or(vec![], |p| kinds(p, s, 0)))),
            };
            args.retain(|a| a.0 != key);
            args.push((key.into(), v));
            rest = after;
        }
        if !whole && !rest.trim_start().starts_with(END) { return found; } // cut off in the middle
        found.push((name.into(), J::Obj(args).python()));
        s = rest;
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn calls_become_json() {
        let t = vec![("f".to_string(), J::parse(r#"{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"}}}"#).unwrap())];
        let one = |a: &str| vec![("f".to_string(), a.to_string())];
        let c = |x: &str, whole| calls(&format!("<{MARK} calls>\n<{MARK} invoke name=\"f\">\n{}", x.replace('~', MARK)), &t, whole);
        assert_eq!(c("<~ parameter name=\"path\" string=\"true\"> 12\n</~ parameter>\n<~ parameter name=\"n\" string=\"false\">12</~ parameter>\n<~ parameter name=\"x\" string=\"false\">[1, \"a\"]</~ parameter>\n</~ invoke>\n</~ calls>", true), one(r#"{"path": " 12\n", "n": 12, "x": [1, "a"]}"#));
        assert_eq!(c("\n</~ invoke>\n</~ calls>", false), one("{}"));
        // a value may hold tags of its own; the kind of a value can be missing or wrong
        assert_eq!(c("<~ parameter name=\"path\" string=\"true\">a</~ parameter> b</~ parameter>\n</~ invoke>", false), one(&format!(r#"{{"path": "a</{MARK} parameter> b"}}"#)));
        assert_eq!(c("<~ parameter name=\"path\">7</~ parameter>\n<~ parameter name=\"n\" string=\"false\">seven</~ parameter>\n</~ invoke>", false), one(r#"{"path": "7", "n": "seven"}"#));
        let two = c("\n</~ invoke>\n<~ invoke name=\"g\">\n<~ parameter name=\"a\" string=\"true\">unfin", false);
        assert_eq!(two, one("{}"));
        assert!(calls("no call", &t, true).is_empty());
        assert!(!over(&begin(&Start::ToolArgs("f".into())), true));
    }
}
