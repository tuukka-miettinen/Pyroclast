// OpenAI chat messages -> Muse Glimmer's prompt, and its tool calls -> JSON. The layout follows the chat template in the GGUF file, but
// for one thing: the template breaks up "<|" in what people write, so that it cannot become a control token. Here text never does,
// so it stays as it is.
//
// An answer is a row of messages, each with a recipient: "to=self" are thoughts, "to=commentary" is said between tool calls, "to=user"
// is the answer, and any other name is the tool that is called.
use crate::json::J;
use crate::prompt::{meaning_of, role, url, Look, Memory, Out, Prompt, Start, PICTURE};
use crate::qwen4::chat::{kinds, value};
use crate::tok::{muse::*, Tokenizer};

const HEAD: &str = "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\nCurrent date: ";
const TOOLS: &str = r#"In this environment you have access to a set of tools you can use to answer the user's question.

You can invoke a function by writing a "<atem:function_calls>" block like the following:
<atem:function_calls>
<atem:invoke name="$FUNCTION_NAME">
<atem:parameter name="$PARAMETER_NAME">$PARAMETER_VALUE</atem:parameter>
...
</atem:invoke>
</atem:function_calls>

String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.
Here are the functions available in JSONSchema format:
// Tool metadata
{"name": "", "description": ""}
// Function schemas"#;
const EXAMPLES: &str = r#"

Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:
(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)

to=example_tool_name_1.example_function_name_1

<atem:function_calls>
<atem:invoke name="example_tool_name_1.example_function_name_1">
<atem:parameter name="example_parameter_1">value_1</atem:parameter>
</atem:invoke>
</atem:function_calls>

to=example_tool_name_2.example_function_name_2

<atem:function_calls>
<atem:invoke name="example_tool_name_2.example_function_name_2">
<atem:parameter name="example_parameter_2">This is the value for the second parameter
that can span
"multiple" lines
</atem:parameter>
<atem:parameter name="example_parameter_3">value_3</atem:parameter>
</atem:invoke>
</atem:function_calls>

Tool Use Constraints:
You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message."#;
const TO: &str = r#"Use the appropriate recipient for each message:

- "self": private reasoning and tool planning.
- "commentary": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.
"#;

/// Files keep the line ends of whoever checked them out; the model shall always see the same.
fn lines(s: &str) -> String { s.replace("\r\n", "\n") }
fn line(s: &str) -> String { s.replace(['\r', '\n'], " ") }
fn attr(s: &str) -> String { line(s).replace('&', "&amp;").replace('"', "&quot;").replace('\'', "&#39;").replace('<', "&lt;").replace('>', "&gt;") }
fn plain(s: &str) -> String { s.replace("&gt;", ">").replace("&lt;", "<").replace("&#39;", "'").replace("&quot;", "\"").replace("&amp;", "&") }

fn part(p: &J) -> Result<&str, String> {
    match p.get("type").and_then(|t| t.str()).unwrap_or("text") {
        _ if p.str().is_some() => Ok(p.str().unwrap()),
        "text" | "input_text" | "output_text" => Ok(p.get("text").and_then(|t| t.str()).unwrap_or("")),
        "image" | "image_url" | "input_image" => Ok(PICTURE),
        "thinking" | "reasoning" => Ok(""),
        kind => Err(format!("content of type '{kind}' is not supported")),
    }
}
fn text(m: &J) -> Result<String, String> {
    match m.get("content") {
        None | Some(J::Null) => Ok(String::new()),
        Some(J::Str(s)) => Ok(s.clone()),
        Some(J::Arr(parts)) => parts.iter().map(part).collect(),
        Some(_) => Err("a message's content must be text or a list of parts".into()),
    }
}
/// The model's "reasoning strength"; 0: answer at once. A thought cannot be cut short here, so a budget in tokens (llama.cpp's page sends one:
/// 512, 2048, 8192) only chooses the strength, and only if the request names no effort.
fn strength(body: &J) -> Result<usize, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    if kw("enable_thinking").or(body.get("enable_thinking")) == Some(&J::Bool(false)) { return Ok(0); }
    let budget = body.get("reasoning_budget_tokens").or(body.get("thinking_budget_tokens")).and_then(|n| n.num()).filter(|&n| n >= 0.0);
    match (budget, set) { (Some(0.0), _) => return Ok(0), (Some(n), None) => return Ok(if n <= 512.0 { 8 } else if n <= 2048.0 { 32 } else { 256 }), _ => {} }
    Ok(match set.unwrap_or("xhigh") { "none" | "off" => 0, "minimal" | "low" => 8, "medium" => 32, "high" => 256, "xhigh" | "max" => 512, e => return Err(format!("reasoning_effort '{e}' is unknown: use off, low, medium, high or xhigh")) })
}
fn schema(f: &J) -> String {
    match f.get("parameters") {
        None | Some(J::Null) => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into(),
        Some(J::Obj(o)) if o.is_empty() => r#"{"type": "object", "properties": {}, "additionalProperties": false}"#.into(),
        Some(p @ J::Obj(_)) if p.get("additionalProperties").is_none() => { let s = p.python(); format!("{}, \"additionalProperties\": false}}", &s[..s.len() - 1]) }
        Some(p) => p.python(),
    }
}
/// The date here, as the template wants it.
pub fn today() -> String { let (y, m, d) = crate::win::today(); format!("{y:04}-{m:02}-{d:02}") }

impl Out<'_> {
    /// A message's content with its pictures in their places.
    fn message(&mut self, m: &J) -> Result<(), String> {
        let is_picture = |p: &J| p.str().is_none() && matches!(p.get("type").and_then(|t| t.str()), Some("image" | "image_url" | "input_image"));
        let (Some(look), Some(J::Arr(parts))) = (self.look, m.get("content")) else { let s = text(m)?; self.text(&s); return Ok(()) };
        for p in parts {
            if !is_picture(p) { let s = part(p)?; self.text(s); continue; }
            if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
            let pic = look(url(p).ok_or("a picture part has no picture")?)?;
            self.special(IMG_START);
            let at = self.ids.len();
            self.ids.extend(pic.ids());
            self.ids.push(IMG_END);
            self.pictures.push((at, pic));
        }
        Ok(())
    }
    fn head(&mut self, who: &str) { self.special(START); self.text(who); self.special(MESSAGE); }
    fn call(&mut self, f: &J) -> Result<(), String> {
        let name = f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?;
        self.head(&format!("assistant to={}", line(name)));
        self.text(&begin(name));
        let args = match f.get("arguments") { Some(J::Str(s)) if s.trim().is_empty() => None, Some(J::Str(s)) => Some(J::parse(s).unwrap_or(J::Str(s.clone()))), a => a.cloned() };
        match args {
            Some(J::Obj(o)) => for (k, v) in o { self.text(&format!("<atem:parameter name=\"{}\">{}</atem:parameter>\n", attr(&k), v.str().map_or_else(|| v.python(), |s| s.to_string()))); },
            Some(J::Str(s)) => self.text(&format!("{s}\n")), // a call that was cut off
            Some(J::Null) | None => {}
            Some(_) => return Err("the arguments of a tool call must be an object".into()),
        }
        self.text("</atem:invoke>\n</atem:function_calls>");
        Ok(())
    }
}
/// How a call begins.
pub fn begin(name: &str) -> String { format!("<atem:function_calls>\n<atem:invoke name=\"{}\">\n", attr(name)) }

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, date: &str, look: Option<Look>) -> Result<Prompt, String> {
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    let strength = strength(body)?;
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<(String, &J)> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| { let f = t.get("function").unwrap_or(t); Some((f.get("name")?.str()?.to_string(), f)) }).collect();

    // everything about the model, the caller's own instructions among it, is one message
    let own = if role(&msgs[0]) == "system" { Some(text(&msgs[0])?).filter(|s| !s.is_empty()) } else { None }
        .map(|s| [("Reasoning effort", "Reasoning strength"), ("Reasoning Effort", "Reasoning Strength"), ("reasoning effort", "reasoning strength"), ("REASONING EFFORT", "REASONING STRENGTH")].iter().fold(s, |s, (a, b)| s.replace(a, b)));
    o.special(BEGIN);
    o.head("system");
    o.text(&format!("{HEAD}{date}.\n\n"));
    if let Some(s) = &own { o.text(s); o.text("\n\n"); }
    if !tools.is_empty() {
        o.text(&lines(TOOLS));
        for (name, f) in &tools { o.text(&format!("\n{{\"name\": {}, \"description\": {}, \"parameters\": {}}}", J::Str(name.clone()).python(), J::Str(f.get("description").and_then(|d| d.str()).unwrap_or("").into()).python(), schema(f))); }
        o.text(&lines(EXAMPLES));
        o.text("\n\n");
    }
    if let Some(s) = body.get("response_format").filter(|f| f.get("type").and_then(|t| t.str()) == Some("json_schema")).and_then(|f| f.get("json_schema")?.get("schema")) {
        o.text(&format!("In your final response to the user's latest message the output must adhere to the following json schema: {}\n\n", s.python()));
    }
    if !own.is_some_and(|s| s.to_lowercase().contains("reasoning strength:")) { o.text(&format!("Reasoning strength: {}.\n\n", strength.max(8))); }
    o.text(&lines(TO));
    if !tools.is_empty() { o.text("- \"tool\" or \"[tool name]\": the name of the tool to call.\n"); }
    o.text("- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n# Valid recipients: \"self\", \"commentary\", ");
    if let Some(t) = tools.first() { o.text(&format!("\"[func_name] (e.g., {})\", ", line(&t.0))); }
    o.text("\"user\".");
    o.special(END_OF_TURN);

    let mut base = 0;
    let mut open = false; // the last message is an answer to be continued
    let mut i = (role(&msgs[0]) == "system") as usize;
    let mut order: Vec<&str> = vec![]; // ids of the latest tool calls
    let mut names: Vec<(&str, &str)> = vec![]; // ids of all calls so far, and which tool
    while i < msgs.len() {
        let m = &msgs[i];
        match role(m) {
            r @ ("system" | "user") => {
                if r == "user" && base == 0 { o.flush(); base = o.ids.len(); }
                o.head(if r == "user" { r } else { m.get("role").and_then(|r| r.str()).unwrap_or(r) });
                o.message(m)?;
                o.special(END_OF_TURN);
            }
            "assistant" => {
                let calls = m.get("tool_calls").map_or(&[][..], |c| c.arr());
                order = calls.iter().filter_map(|c| c.get("id")?.str()).collect();
                names.extend(calls.iter().filter_map(|c| Some((c.get("id")?.str()?, c.get("function").unwrap_or(c).get("name")?.str()?))));
                open = i + 1 == msgs.len() && m.get("prefix").is_some_and(|p| p.is_true());
                // its own words, thoughts included
                if let Some(ids) = meaning_of(m).filter(|_| !open).and_then(|k| memory.get(&k)) {
                    o.special(START);
                    o.text("assistant");
                    o.flush();
                    o.ids.extend(ids);
                    o.special(END_OF_TURN);
                    i += 1;
                    continue;
                }
                let thoughts = m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).unwrap_or("");
                if !thoughts.is_empty() { o.head("assistant to=self"); o.text(thoughts); o.special(END_OF_MESSAGE); }
                let said = text(m)?;
                if !calls.is_empty() {
                    if !said.is_empty() { o.head("assistant to=commentary"); o.text(&said); o.special(END_OF_MESSAGE); }
                    let more = msgs.get(i + 1).is_some_and(|n| role(n) == "assistant");
                    for (k, c) in calls.iter().enumerate() {
                        o.call(c.get("function").unwrap_or(c))?;
                        o.special(if k + 1 < calls.len() || more { END_OF_MESSAGE } else { END_OF_TURN });
                    }
                } else if !said.is_empty() || thoughts.is_empty() || open {
                    o.head("assistant to=user");
                    o.text(&said);
                    if !open { o.special(END_OF_TURN); }
                }
            }
            "tool" => {
                // in the order of the calls if every result says which call it belongs to
                let n = msgs[i..].iter().take_while(|m| role(m) == "tool").count();
                let id = |m: &J| m.get("tool_call_id").and_then(|x| x.str()).unwrap_or("").to_string();
                let mut run: Vec<(Option<usize>, &J)> = msgs[i..i + n].iter().map(|m| (order.iter().position(|o| *o == id(m)), m)).collect();
                if run.iter().all(|r| r.0.is_some()) { run.sort_by_key(|r| r.0); }
                for (_, m) in run {
                    let id = id(m);
                    let name = m.get("name").and_then(|n| n.str()).filter(|n| !n.is_empty()).or_else(|| names.iter().rev().find(|x| x.0 == id).map(|x| x.1)).unwrap_or(&id);
                    if name.is_empty() { return Err("a tool's result has neither a name nor the id of a call".into()); }
                    o.head(&format!("tool {}", line(name)));
                    o.text(&format!("<tool_output name=\"{}\">\n", attr(name)));
                    o.message(m)?;
                    o.text("\n</tool_output>");
                    o.special(END_OF_TURN);
                }
                i += n - 1;
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
        i += 1;
    }
    // What the answer begins with, if that is settled already.
    let (mut start, mut begun) = (Start::Text, vec![]);
    let to = |who: &str| [tk.encode(&format!(" to={who}")), vec![MESSAGE]].concat();
    if open { begun = to("user"); } else {
        o.special(START);
        o.text("assistant");
        o.flush();
        let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
        if let Some(n) = named {
            if !tools.iter().any(|t| t.0 == n) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
            start = Start::ToolArgs(n.into());
            o.ids.extend(to(n));
            o.text(&begin(n));
        } else if choice.and_then(|c| c.str()) == Some("required") {
            if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
            start = Start::ToolName; // the rules see to it
        } else if strength == 0 && tools.is_empty() {
            begun = to("user");
            o.ids.extend(&begun);
        }
    }
    o.flush();
    let schemas = tools.iter().map(|t| (t.0.clone(), t.1.get("parameters").cloned().unwrap_or(J::Null))).collect();
    Ok(Prompt { ids: o.ids, start, tools: tools.into_iter().map(|t| t.0).collect(), base, pictures: o.pictures, begun, schemas })
}
/// Whether a prompt ends within a message, not where the next one gets its recipient.
pub fn within(ids: &[u32]) -> bool { ids.iter().rev().find(|&&i| i == START || i == MESSAGE) == Some(&MESSAGE) }

/// The recipient in what stands between <|start|> and <|message|>; None if it is not the assistant who speaks.
pub fn recipient(head: &str) -> Option<&str> {
    let rest = head.trim().strip_prefix("assistant")?;
    Some(rest.trim().strip_prefix("to=").unwrap_or("").split_whitespace().next().unwrap_or("user"))
}
/// The calls in a message to the tool `to`, as name and JSON arguments. `whole`: the model ended the message itself.
pub fn calls(raw: &str, to: &str, schemas: &[(String, J)], whole: bool) -> Vec<(String, String)> {
    const OPEN: &str = "<atem:invoke name=\"";
    const PARAMETER: &str = "<atem:parameter name=\"";
    const CLOSE: &str = "</atem:parameter>";
    const END: &str = "</atem:invoke>";
    let mut found = vec![];
    let mut s = raw;
    while let Some((_, rest)) = s.split_once(OPEN) {
        let Some((name, mut rest)) = rest.split_once("\">") else { break };
        let name = if name.is_empty() { to.to_string() } else { plain(name) };
        let schema = schemas.iter().find(|t| t.0 == name).map(|t| &t.1);
        let mut args: Vec<(String, J)> = vec![];
        while let Some(r) = rest.trim_start().strip_prefix(PARAMETER) {
            let Some((key, r)) = r.split_once("\">") else { break };
            // the value may contain the closing tag itself: the real one is followed by the next tag
            let end = r.match_indices(CLOSE).map(|x| x.0).find(|&at| { let t = r[at + CLOSE.len()..].trim_start(); t.is_empty() || t.starts_with(PARAMETER) || t.starts_with(END) });
            let (v, after) = match end { Some(at) => (&r[..at], &r[at + CLOSE.len()..]), None if !whole => return found, None => match r.rfind(END) { Some(at) => (&r[..at], &r[at..]), None => (r, "") } };
            let key = plain(key);
            let kinds = schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(&key)).map_or(vec![], |p| kinds(p, s, 0)));
            args.retain(|a| a.0 != key);
            args.push((key, value(v, &kinds)));
            rest = after;
        }
        if !whole && !rest.trim_start().starts_with(END) { return found; } // cut off in the middle
        found.push((name, J::Obj(args).python()));
        s = rest;
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn calls_become_json() {
        let t = vec![("f".to_string(), J::parse(r#"{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"},"tags":{"type":"array"}}}"#).unwrap())];
        let c = |x: &str, whole| calls(x, "f", &t, whole);
        let one = |a: &str| vec![("f".to_string(), a.to_string())];
        assert_eq!(c("<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"path\"> 12\n</atem:parameter>\n<atem:parameter name=\"n\">12</atem:parameter>\n<atem:parameter name=\"tags\">[1, \"a\"]</atem:parameter>\n</atem:invoke>\n</atem:function_calls>", true), one(r#"{"path": " 12\n", "n": 12, "tags": [1, "a"]}"#));
        // a value may hold tags of its own
        assert_eq!(c("<atem:invoke name=\"f\">\n<atem:parameter name=\"path\">a</atem:parameter> b</atem:parameter>\n</atem:invoke>", false), one(r#"{"path": "a</atem:parameter> b"}"#));
        assert_eq!(c("<atem:function_calls>\n<atem:invoke name=\"f\">\n</atem:invoke>\n</atem:function_calls>", false), one("{}"));
        assert_eq!(c("<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"path\">unfin", false), vec![]);
        assert_eq!(c("<atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"path\">x</atem:parameter>\n", false), vec![]);
        assert_eq!(c("no call", true), vec![]);
    }
    #[test] fn budgets_choose_the_strength() {
        for (b, want) in [("{}", 512), (r#"{"thinking_budget_tokens":-1}"#, 512), (r#"{"thinking_budget_tokens":512}"#, 8), (r#"{"reasoning_budget_tokens":2048}"#, 32),
            (r#"{"thinking_budget_tokens":8192}"#, 256), (r#"{"thinking_budget_tokens":0}"#, 0), (r#"{"thinking_budget_tokens":0,"reasoning_effort":"high"}"#, 0),
            (r#"{"thinking_budget_tokens":512,"reasoning_effort":"xhigh"}"#, 512), (r#"{"thinking_budget_tokens":8192,"chat_template_kwargs":{"enable_thinking":false}}"#, 0)] {
            assert_eq!(strength(&J::parse(b).unwrap()), Ok(want), "{b}");
        }
    }
    #[test] fn recipients() {
        for (h, r) in [("assistant to=self", Some("self")), ("assistant", Some("user")), ("assistant to=get_weather ", Some("get_weather")), ("user", None), ("tool x", None)] { assert_eq!(recipient(h), r, "{h}"); }
        assert!(within(&[START, 5, MESSAGE, 6]) && !within(&[MESSAGE, 6, END_OF_TURN, START, 5]));
    }
}
