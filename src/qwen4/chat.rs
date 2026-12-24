// OpenAI chat messages -> Qwen4's prompt, and its tool calls -> JSON. The layout follows the chat template in the GGUF file; as the
// template's own notes ask, the text of a message never becomes a control token.
use crate::json::J;
use crate::prompt::{meaning_of, role, url, Look, Memory, Out, Prompt, Start, PICTURE};
use crate::tok::{qwen::*, Tokenizer};

fn part(p: &J) -> Result<&str, String> {
    match p.get("type").and_then(|t| t.str()).unwrap_or("text") {
        _ if p.str().is_some() => Ok(p.str().unwrap()),
        "text" | "input_text" | "output_text" => Ok(p.get("text").and_then(|t| t.str()).unwrap_or("")),
        "image" | "image_url" | "input_image" => Ok(PICTURE),
        "thinking" | "reasoning" => Ok(""),
        kind => Err(format!("content of type '{kind}' is not supported")),
    }
}
pub fn text(m: &J) -> Result<String, String> {
    match m.get("content") {
        None => Ok(String::new()),
        Some(J::Str(s)) => Ok(s.clone()),
        Some(J::Arr(parts)) => parts.iter().map(part).collect(),
        Some(_) => Err("a message's content must be text or a list of parts".into()),
    }
}
fn effort(body: &J) -> Result<&'static str, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    if kw("enable_thinking").or(body.get("enable_thinking")) == Some(&J::Bool(false)) { return Ok("off"); }
    // off | low | high | xhigh are the model's own levels; the others are OpenAI's names
    Ok(match set.unwrap_or("high") { "none" | "off" => "off", "minimal" | "low" => "low", "medium" | "high" => "high", "xhigh" | "max" => "xhigh", e => return Err(format!("reasoning_effort '{e}' is unknown: use off, low, high or xhigh")) })
}

impl Out<'_> {
    pub fn open(&mut self, role: &str) { self.special(START); self.text(role); self.text("\n"); }
    /// A message's content with its pictures in their places.
    pub fn content(&mut self, m: &J) -> Result<(), String> {
        let is_picture = |p: &J| p.str().is_none() && matches!(p.get("type").and_then(|t| t.str()), Some("image" | "image_url" | "input_image"));
        let (Some(look), Some(J::Arr(parts))) = (self.look, m.get("content")) else { let s = text(m)?; self.text(&s); return Ok(()) };
        for p in parts {
            if !is_picture(p) { let s = part(p)?; self.text(s); continue; }
            if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
            let pic = look(url(p).ok_or("a picture part has no picture")?)?;
            self.special(SEE);
            let at = self.ids.len();
            self.ids.extend(pic.ids());
            self.ids.push(SEE_END);
            self.pictures.push((at, pic));
        }
        Ok(())
    }
    pub fn close(&mut self) { self.special(END); self.text("\n"); }
    /// The tool calls of an answer; `first` stands before the first one, `between` before the others.
    pub fn calls(&mut self, m: &J, first: &str, between: &str) -> Result<(), String> {
        for (i, c) in m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().enumerate() {
            self.text(if i == 0 { first } else { between });
            let f = c.get("function").unwrap_or(c);
            self.special(CALL);
            self.text(&format!("\n<function={}>\n", f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?));
            let args = match f.get("arguments") { Some(J::Str(s)) if s.trim().is_empty() => None, Some(J::Str(s)) => Some(J::parse(s).unwrap_or(J::Str(s.clone()))), a => a.cloned() };
            match args {
                Some(J::Obj(o)) => for (k, v) in o { self.text(&format!("<parameter={k}>\n{}\n</parameter>\n", v.str().map_or_else(|| v.python(), |s| s.to_string()))); },
                Some(J::Str(s)) => self.text(&format!("{s}\n")), // a call that was cut off
                Some(_) => return Err("the arguments of a tool call must be an object".into()),
                None => {}
            }
            self.text("</function>\n");
            self.special(CALL_END);
        }
        Ok(())
    }
}

/// The tools a question offers, by name.
pub fn tools(body: &J) -> Vec<(String, J)> {
    body.get("tools").map_or(&[][..], |t| t.arr()).iter().filter_map(|t| {
        let f = t.get("function").unwrap_or(t);
        let whole = t.get("type").and_then(|x| x.str()) == Some("function") && t.get("function").is_some();
        Some((f.get("name")?.str()?.to_string(), if whole { t.clone() } else { J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), f.clone())]) }))
    }).collect()
}
pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    let effort = effort(body)?;
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools = if no_tools { vec![] } else { tools(body) };

    o.open("system");
    o.text(&format!("Reasoning effort is set to {effort}."));
    if !tools.is_empty() {
        o.text("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for t in &tools { o.text(&t.1.python()); o.text("\n"); }
        o.text("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        o.special(CALL);
        o.text("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
        o.special(CALL_END);
    }
    o.close();
    let mut base = 0;
    let mut open = false; // the last message is an answer to be continued
    let mut i = 0;
    let mut order: Vec<&str> = vec![]; // ids of the latest tool calls
    while i < msgs.len() {
        let m = &msgs[i];
        match role(m) {
            r @ ("system" | "user") => {
                if r == "user" && base == 0 { o.flush(); base = o.ids.len(); }
                o.open(r);
                o.content(m)?;
                o.close();
            }
            "assistant" => {
                order = m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().filter_map(|c| c.get("id")?.str()).collect();
                open = i + 1 == msgs.len() && m.get("prefix").is_some_and(|p| p.is_true());
                o.open("assistant");
                match meaning_of(m).filter(|_| !open).and_then(|k| memory.get(&k)) {
                    Some(ids) => { o.flush(); o.ids.extend(ids); } // its own words, thoughts included
                    None => {
                        o.special(THINK);
                        o.text(m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).unwrap_or("").trim());
                        o.special(THINK_END);
                        o.text(text(m)?.trim());
                        o.calls(m, "", "")?;
                    }
                }
                if !open { o.close(); }
            }
            "tool" => {
                // in the order of the calls if every result says which call it belongs to
                let n = msgs[i..].iter().take_while(|m| role(m) == "tool").count();
                let mut run: Vec<(Option<usize>, &J)> = msgs[i..i + n].iter().map(|m| (m.get("tool_call_id").and_then(|x| x.str()).and_then(|x| order.iter().position(|o| *o == x)), m)).collect();
                if run.iter().all(|r| r.0.is_some()) { run.sort_by_key(|r| r.0); }
                for (_, m) in run { o.open("tool"); o.content(m)?; o.text("\n"); o.close(); }
                i += n - 1;
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
        i += 1;
    }
    // A forced tool call is started for the model, and so are its thoughts.
    let mut start = Start::Text;
    let mut begun = vec![];
    if !open {
        o.open("assistant");
        let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
        begun.push(THINK);
        o.special(THINK);
        if let Some(n) = named {
            if !tools.iter().any(|t| t.0 == n) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
            start = Start::ToolArgs(n.into());
        } else if choice.and_then(|c| c.str()) == Some("required") {
            if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
            start = Start::ToolName;
        }
        if effort == "off" || start != Start::Text { begun.push(THINK_END); o.special(THINK_END); }
        if start != Start::Text { o.special(CALL); o.text(&begin(&start)); }
    }
    o.flush();
    let schemas = tools.iter().map(|t| (t.0.clone(), t.1.get("function").and_then(|f| f.get("parameters")).cloned().unwrap_or(J::Null))).collect();
    Ok(Prompt { ids: o.ids, start, tools: tools.into_iter().map(|t| t.0).collect(), base, pictures: o.pictures, begun, schemas })
}
/// How a forced call begins. Only a whole name: cut off after "<function=", the text would end where the model never ends a token,
/// and it went astray.
pub fn begin(s: &Start) -> String { match s { Start::Text | Start::ToolName => String::new(), Start::ToolArgs(n) => format!("\n<function={n}>\n") } }

/// The text between <tool_call> and </tool_call> as name and JSON arguments. `whole`: the model ended the call itself.
pub fn call(raw: &str, schemas: &[(String, J)], whole: bool) -> Option<(String, String)> {
    let (name, mut s) = raw.split_once("<function=")?.1.split_once('>')?;
    let name = name.trim();
    if name.is_empty() || (!whole && !raw.trim_end().ends_with("</function>")) { return None; }
    let schema = schemas.iter().find(|t| t.0 == name).map(|t| &t.1);
    let mut args: Vec<(String, J)> = vec![];
    while let Some(rest) = s.trim_start().strip_prefix("<parameter=") {
        let (key, rest) = rest.split_once('>')?;
        const CLOSE: &str = "</parameter>";
        // the value may contain the closing tag itself: the real one is followed by the next tag
        let end = rest.match_indices(CLOSE).map(|x| x.0).find(|&at| { let t = rest[at + CLOSE.len()..].trim_start(); t.is_empty() || t.starts_with("<parameter=") || t.starts_with("</function>") });
        let (v, after) = match end { Some(at) => (&rest[..at], &rest[at + CLOSE.len()..]), None => (rest.trim_end().strip_suffix("</function>").unwrap_or(rest), "") };
        let v = v.strip_prefix('\n').unwrap_or(v);
        let v = v.strip_suffix('\n').unwrap_or(v);
        let key = key.trim().to_string();
        let kinds = schema.map_or(vec![], |s| s.get("properties").and_then(|p| p.get(&key)).map_or(vec![], |p| kinds(p, s, 0)));
        args.retain(|a| a.0 != key);
        args.push((key, value(v, &kinds)));
        s = after;
    }
    Some((name.into(), J::Obj(args).python()))
}
/// The JSON types a schema allows; none if it does not say.
pub fn kinds(s: &J, root: &J, deep: usize) -> Vec<&'static str> {
    if deep > 8 { return vec![]; }
    let known = |t: &str| ["string", "integer", "number", "boolean", "null", "object", "array"].into_iter().find(|k| *k == t);
    let of = |v: &J| match v { J::Null => "null", J::Bool(_) => "boolean", J::Num(_) => "number", J::Str(_) => "string", J::Arr(_) => "array", J::Obj(_) => "object" };
    match s.get("type") { Some(J::Str(t)) => return known(t).into_iter().collect(), Some(J::Arr(a)) => return a.iter().filter_map(|t| known(t.str()?)).collect(), _ => {} }
    if let Some(e) = s.get("enum") { return e.arr().iter().map(of).collect(); }
    if let Some(c) = s.get("const") { return vec![of(c)]; }
    if let Some(r) = s.get("$ref").and_then(|r| r.str()).and_then(|r| r.strip_prefix("#/")) {
        return r.split('/').try_fold(root, |at, k| at.get(k)).map_or(vec![], |x| kinds(x, root, deep + 1));
    }
    ["anyOf", "oneOf", "allOf"].iter().filter_map(|k| s.get(k)).flat_map(|a| a.arr()).flat_map(|x| kinds(x, root, deep + 1)).collect()
}
/// The model writes every value as plain text: the tool's schema says what it is.
pub fn value(v: &str, kinds: &[&str]) -> J {
    let t = v.trim();
    let j = J::parse(match t { "True" => "true", "False" => "false", "None" => "null", t => t }).ok().filter(|j| j.str().is_none());
    let fits = |j: &J| match j {
        J::Null => kinds.contains(&"null"),
        J::Arr(_) => kinds.contains(&"array"),
        J::Obj(_) => kinds.contains(&"object"),
        _ => false, // "5" where a text or a number may stand is a text
    };
    match j { Some(j) if !kinds.contains(&"string") || fits(&j) => j, _ => J::Str(v.into()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn calls_become_json() {
        let s = J::parse(r##"{"type":"object","properties":{"path":{"type":"string"},"n":{"type":"integer"},"on":{"type":"boolean"},"tags":{"type":"array"},"who":{"$ref":"#/$defs/who"},"or":{"anyOf":[{"type":"string"},{"type":"null"}]}},"$defs":{"who":{"type":"object"}}}"##).unwrap();
        let t = vec![("f".to_string(), s)];
        let c = |x: &str| call(x, &t, true).unwrap().1;
        assert_eq!(c("\n<function=f>\n<parameter=path>\n12\n</parameter>\n<parameter=n>\n12\n</parameter>\n<parameter=on>\nTrue\n</parameter>\n</function>\n"), r#"{"path": "12", "n": 12, "on": true}"#);
        assert_eq!(c("<function=f><parameter=tags>[1, \"a\"]</parameter><parameter=who>{\"a\": 1}</parameter><parameter=or>null</parameter></function>"), r#"{"tags": [1, "a"], "who": {"a": 1}, "or": null}"#);
        // only the line breaks next to the tags go; a value may hold tags of its own
        assert_eq!(c("\n<function=f>\n<parameter=path>\n\n  a</parameter> b\n\n</parameter>\n</function>\n"), r#"{"path": "\n  a</parameter> b\n"}"#);
        assert_eq!(c("\n<function=f>\n<parameter=other>\n{\"k\": 2}\n</parameter>\n<parameter=more>\nplain\n</parameter>\n</function>"), r#"{"other": {"k": 2}, "more": "plain"}"#);
        assert_eq!(call("\n<function=f>\n</function>\n", &t, false), Some(("f".into(), "{}".into())));
        assert_eq!(call("\n<function=f>\n<parameter=path>\nunfin", &t, false), None);
        assert_eq!(call("no call", &t, true), None);
    }
}
