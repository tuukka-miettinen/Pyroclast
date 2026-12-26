// The OpenAI Responses API (POST /v1/responses) on top of the chat path: a request becomes the chat request that asks the same,
// and the answer's pieces become Responses items and events. Stateless: every request carries the whole conversation.
use crate::json::{q, J};
use crate::prompt::Piece;

fn s(x: &str) -> J { J::Str(x.into()) }
fn obj<const N: usize>(f: [(&str, J); N]) -> J { J::Obj(f.into_iter().map(|(k, v)| (k.to_string(), v)).collect()) }
fn kind(x: &J) -> &str { x.get("type").and_then(|t| t.str()).unwrap_or("") }
fn role(m: &J) -> &str { m.get("role").and_then(|r| r.str()).unwrap_or("") }
/// Sets `key`, replacing what was there.
fn set(m: &mut J, key: &str, v: J) {
    if let J::Obj(o) = m { match o.iter_mut().find(|(k, _)| k == key) { Some(e) => e.1 = v, None => o.push((key.into(), v)) } }
}
/// The text of a reasoning item: its full content if it has one, otherwise its summary.
fn reasoning_text(it: &J) -> String {
    let join = |k: &str| it.get(k).map_or(String::new(), |p| p.arr().iter().filter_map(|x| x.get("text")?.str()).collect::<Vec<_>>().join("\n\n"));
    let full = join("content");
    if full.is_empty() { join("summary") } else { full }
}

/// The chat request that asks the same as this Responses request.
pub fn to_chat(b: &J) -> Result<J, String> {
    if b.get("previous_response_id").is_some() || b.get("conversation").is_some() { return Err("previous_response_id and conversation are not supported: send the whole conversation in 'input'".into()); }
    let mut msgs: Vec<J> = vec![];
    match b.get("instructions") { None => {} Some(J::Str(t)) => if !t.is_empty() { msgs.push(obj([("role", s("system")), ("content", s(t))])) }, Some(_) => return Err("'instructions' must be text".into()) }
    // a reasoning item waits for the answer it belongs to
    let mut thought = String::new();
    let answer = |msgs: &mut Vec<J>, thought: &mut String| -> usize {
        // the text and the calls of one answer go into one assistant message
        if !msgs.last().is_some_and(|m| role(m) == "assistant") { msgs.push(obj([("role", s("assistant")), ("content", s(""))])); }
        let i = msgs.len() - 1;
        if !thought.is_empty() && msgs[i].get("reasoning_content").is_none() { set(&mut msgs[i], "reasoning_content", s(thought)); }
        thought.clear();
        i
    };
    match b.get("input") {
        Some(J::Str(t)) => msgs.push(obj([("role", s("user")), ("content", s(t))])),
        Some(J::Arr(items)) => for it in items {
            match kind(it) {
                "reasoning" => { if !thought.is_empty() { thought += "\n\n"; } thought += &reasoning_text(it); }
                "function_call" => {
                    let name = it.get("name").and_then(|n| n.str()).filter(|n| !n.is_empty()).ok_or("a function_call has no name")?;
                    let args = match it.get("arguments") { Some(J::Str(a)) => s(a), None => s("{}"), Some(a) => s(&a.python()) };
                    let call = obj([("id", it.get("call_id").or(it.get("id")).cloned().unwrap_or(s(""))), ("type", s("function")), ("function", obj([("name", s(name)), ("arguments", args)]))]);
                    let i = answer(&mut msgs, &mut thought);
                    let mut calls = msgs[i].get("tool_calls").map_or(vec![], |c| c.arr().to_vec());
                    calls.push(call);
                    set(&mut msgs[i], "tool_calls", J::Arr(calls));
                }
                "function_call_output" => {
                    let out = match it.get("output") { Some(o @ (J::Str(_) | J::Arr(_))) => o.clone(), Some(o) => s(&o.python()), None => return Err("a function_call_output has no output".into()) };
                    msgs.push(obj([("role", s("tool")), ("tool_call_id", it.get("call_id").cloned().unwrap_or(s(""))), ("content", out)]));
                }
                "" | "message" => {
                    let r = role(it);
                    if !matches!(r, "user" | "assistant" | "system" | "developer") { return Err(format!("a message with the role '{r}' is not supported")); }
                    let content = match it.get("content") {
                        Some(J::Str(t)) => s(t),
                        // an answer's text as one string, so that it is recognized as an answer given before
                        Some(J::Arr(p)) if r == "assistant" => s(&p.iter().filter_map(|x| x.get("text").or(x.get("refusal")).and_then(|t| t.str())).collect::<String>()),
                        Some(J::Arr(p)) => J::Arr(p.iter().map(|x| if kind(x) == "refusal" { obj([("type", s("text")), ("text", x.get("refusal").cloned().unwrap_or(s("")))]) } else { x.clone() }).collect()),
                        _ => return Err("a message's content must be text or a list of parts".into()),
                    };
                    if r == "assistant" {
                        let i = answer(&mut msgs, &mut thought);
                        let before = msgs[i].get("content").and_then(|c| c.str()).unwrap_or("").to_string();
                        set(&mut msgs[i], "content", s(&(before + content.str().unwrap_or(""))));
                    } else {
                        msgs.push(obj([("role", s(r)), ("content", content)]));
                    }
                }
                t => return Err(format!("input items of type '{t}' are not supported")),
            }
        },
        _ => return Err("'input' must be text or a list of items".into()),
    }
    let mut c = vec![("messages".to_string(), J::Arr(msgs))];
    for k in ["model", "stream", "priority", "pyroclast_cache_tools", "temperature", "top_p", "top_k", "min_p", "seed", "stop", "parallel_tool_calls", "repeat_penalty", "repeat_last_n", "repetition_penalty", "presence_penalty", "frequency_penalty", "reasoning_budget_tokens", "thinking_budget_tokens"] {
        if let Some(v) = b.get(k) { c.push((k.into(), v.clone())); }
    }
    if let Some(n) = b.get("max_output_tokens") { c.push(("max_completion_tokens".into(), n.clone())); }
    if let Some(e) = b.get("reasoning").and_then(|r| r.get("effort")) { c.push(("reasoning_effort".into(), e.clone())); }
    // only function tools: the others (web search, files, ...) are run by OpenAI's servers
    let tools: Vec<J> = b.get("tools").map_or(&[][..], |t| t.arr()).iter().filter(|t| kind(t) == "function" && t.get("name").is_some()).map(|t| {
        let f: Vec<(String, J)> = ["name", "description", "parameters"].into_iter().filter_map(|k| Some((k.to_string(), t.get(k)?.clone()))).collect();
        obj([("type", s("function")), ("function", J::Obj(f))])
    }).collect();
    if !tools.is_empty() { c.push(("tools".into(), J::Arr(tools))); }
    match b.get("tool_choice") {
        Some(J::Str(t)) => c.push(("tool_choice".into(), s(t))),
        Some(t) if kind(t) == "function" => if let Some(n) = t.get("name") { c.push(("tool_choice".into(), obj([("type", s("function")), ("function", obj([("name", n.clone())]))]))); },
        _ => {}
    }
    if let Some(f) = b.get("text").and_then(|t| t.get("format")).filter(|f| kind(f) != "text") { c.push(("response_format".into(), f.clone())); }
    Ok(J::Obj(c))
}

#[derive(PartialEq, Clone, Copy)]
enum Kind { Reasoning, Message }
/// Turns the pieces of one answer into Responses events (when streaming) and, at the end, the response.
pub struct Writer { pub stream: bool, key: String, made: u64, model: String, seq: usize, done: Vec<String>, open: Option<(Kind, String)>, text: String }

impl Writer {
    pub fn new(stream: bool, key: &str, made: u64, model: &str) -> Writer { Writer { stream, key: key.into(), made, model: model.into(), seq: 0, done: vec![], open: None, text: String::new() } }
    pub fn id(&self) -> String { format!("resp_{}", self.key) }
    fn event(&mut self, kind: &str, fields: &str) -> String {
        if !self.stream { return String::new(); }
        self.seq += 1;
        format!("event: response.{kind}\ndata: {{\"type\":\"response.{kind}\",\"sequence_number\":{},{fields}}}\n\n", self.seq - 1)
    }
    fn response(&self, status: &str, more: &str) -> String {
        format!("{{\"id\":\"{}\",\"object\":\"response\",\"created_at\":{},\"status\":\"{status}\",\"model\":{},\"output\":[{}],\"error\":null,\"incomplete_details\":null,\"usage\":null{more}}}",
            self.id(), self.made, q(&self.model), self.done.join(","))
    }
    fn item_id(&self, prefix: &str) -> String { format!("{prefix}_{}_{}", self.key, self.done.len()) }
    fn item(k: Kind, id: &str, status: &str, text: Option<&str>) -> String {
        match k {
            Kind::Message => format!("{{\"type\":\"message\",\"id\":\"{id}\",\"status\":\"{status}\",\"role\":\"assistant\",\"content\":[{}]}}", text.map_or(String::new(), Self::text_part)),
            Kind::Reasoning => format!("{{\"type\":\"reasoning\",\"id\":\"{id}\",\"status\":\"{status}\",\"summary\":[{}]}}", text.map_or(String::new(), Self::summary_part)),
        }
    }
    fn text_part(t: &str) -> String { format!("{{\"type\":\"output_text\",\"text\":{},\"annotations\":[],\"logprobs\":[]}}", q(t)) }
    fn summary_part(t: &str) -> String { format!("{{\"type\":\"summary_text\",\"text\":{}}}", q(t)) }
    /// "item_id", "output_index" and the index of the part: where a delta goes.
    fn at(k: Kind, id: &str, index: usize) -> String { format!("\"item_id\":\"{id}\",\"output_index\":{index},\"{}\":0", if k == Kind::Message { "content_index" } else { "summary_index" }) }

    pub fn start(&mut self) -> String {
        let r = self.response("in_progress", "");
        self.event("created", &format!("\"response\":{r}")) + &self.event("in_progress", &format!("\"response\":{r}"))
    }
    fn begin(&mut self, k: Kind) -> String {
        let mut o = self.close("completed");
        let id = self.item_id(if k == Kind::Message { "msg" } else { "rs" });
        let (n, empty) = (self.done.len(), if k == Kind::Message { Self::text_part("") } else { Self::summary_part("") });
        o += &self.event("output_item.added", &format!("\"output_index\":{n},\"item\":{}", Self::item(k, &id, "in_progress", None)));
        o += &self.event(if k == Kind::Message { "content_part.added" } else { "reasoning_summary_part.added" }, &format!("{},\"part\":{empty}", Self::at(k, &id, n)));
        self.open = Some((k, id));
        o
    }
    /// Ends the item being written, if there is one.
    fn close(&mut self, status: &str) -> String {
        let Some((k, id)) = self.open.take() else { return String::new() };
        let text = std::mem::take(&mut self.text);
        let n = self.done.len();
        let (channel, part, at) = match k { Kind::Message => ("output_text", Self::text_part(&text), Self::at(k, &id, n)), Kind::Reasoning => ("reasoning_summary_text", Self::summary_part(&text), Self::at(k, &id, n)) };
        let item = Self::item(k, &id, status, Some(&text));
        let mut o = self.event(&format!("{channel}.done"), &format!("{at},\"text\":{}", q(&text)));
        o += &self.event(if k == Kind::Message { "content_part.done" } else { "reasoning_summary_part.done" }, &format!("{at},\"part\":{part}"));
        o += &self.event("output_item.done", &format!("\"output_index\":{n},\"item\":{item}"));
        self.done.push(item);
        o
    }

    /// The events for one piece of the answer (nothing when not streaming).
    pub fn piece(&mut self, p: Piece) -> String {
        match p {
            Piece::Think(t) => self.write(Kind::Reasoning, &t),
            Piece::Text(t) => self.write(Kind::Message, &t),
            Piece::Call { name, args } => {
                let mut o = self.close("completed");
                let (id, n) = (self.item_id("fc"), self.done.len());
                let call = format!("call_{}_{n}", self.key);
                let item = |status: &str, a: &str| format!("{{\"type\":\"function_call\",\"id\":\"{id}\",\"call_id\":\"{call}\",\"name\":{},\"arguments\":{},\"status\":\"{status}\"}}", q(&name), q(a));
                o += &self.event("output_item.added", &format!("\"output_index\":{n},\"item\":{}", item("in_progress", "")));
                o += &self.event("function_call_arguments.delta", &format!("\"item_id\":\"{id}\",\"output_index\":{n},\"delta\":{}", q(&args)));
                o += &self.event("function_call_arguments.done", &format!("\"item_id\":\"{id}\",\"output_index\":{n},\"name\":{},\"arguments\":{}", q(&name), q(&args)));
                let done = item("completed", &args);
                o += &self.event("output_item.done", &format!("\"output_index\":{n},\"item\":{done}"));
                self.done.push(done);
                o
            }
        }
    }
    fn write(&mut self, k: Kind, t: &str) -> String {
        if t.is_empty() { return String::new(); }
        let mut o = if self.open.as_ref().map(|x| x.0) != Some(k) { self.begin(k) } else { String::new() };
        self.text += t;
        let (id, n) = (self.open.as_ref().unwrap().1.clone(), self.done.len());
        let more = if k == Kind::Message { ",\"logprobs\":[]" } else { "" };
        o += &self.event(if k == Kind::Message { "output_text.delta" } else { "reasoning_summary_text.delta" }, &format!("{},\"delta\":{}{more}", Self::at(k, &id, n), q(t)));
        o
    }

    /// The end: the last events when streaming, otherwise the whole response. `finish` is the chat finish reason.
    pub fn finish(&mut self, finish: &str, prompt: usize, cached: usize, written: usize, thought: usize) -> String {
        let cut = finish == "length";
        let mut o = self.close(if cut { "incomplete" } else { "completed" });
        let usage = format!(",\"usage\":{{\"input_tokens\":{prompt},\"input_tokens_details\":{{\"cached_tokens\":{cached}}},\"output_tokens\":{written},\"output_tokens_details\":{{\"reasoning_tokens\":{thought}}},\"total_tokens\":{}}}", prompt + written);
        let status = if cut { "incomplete" } else { "completed" };
        let r = self.response(status, "").replace(",\"usage\":null", &usage).replace("\"incomplete_details\":null", if cut { "\"incomplete_details\":{\"reason\":\"max_output_tokens\"}" } else { "\"incomplete_details\":null" });
        if !self.stream { return r; }
        o += &self.event(status, &format!("\"response\":{r}"));
        o
    }
    /// When streaming: the engine failed.
    pub fn failed(&mut self, why: &str) -> String {
        let mut o = self.close("incomplete");
        let r = self.response("failed", "").replace("\"error\":null", &format!("\"error\":{{\"code\":\"server_error\",\"message\":{}}}", q(why)));
        o += &self.event("failed", &format!("\"response\":{r}"));
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn chat(s: &str) -> J { to_chat(&J::parse(s).unwrap()).unwrap() }
    /// The data of every event, checking that each is JSON with its own type and the next number.
    fn events(sse: &str) -> Vec<J> {
        let mut out = vec![];
        for block in sse.split("\n\n").filter(|b| !b.is_empty()) {
            let (e, d) = block.split_once('\n').unwrap();
            let d = J::parse(d.strip_prefix("data: ").unwrap()).unwrap_or_else(|x| panic!("{x}: {block}"));
            assert_eq!(Some(e.strip_prefix("event: ").unwrap()), d.get("type").and_then(|t| t.str()));
            assert_eq!(d.get("sequence_number").and_then(|n| n.num()), Some(out.len() as f64));
            out.push(d);
        }
        out
    }
    fn types(e: &[J]) -> Vec<&str> { e.iter().map(|x| x.get("type").unwrap().str().unwrap().strip_prefix("response.").unwrap()).collect() }

    #[test] fn responses_preserve_agent_settings() {
        let c = chat(r#"{"input":"Hi","priority":37,"pyroclast_cache_tools":true,"tool_choice":"none","reasoning_budget_tokens":0}"#);
        assert_eq!(c.get("priority").and_then(J::num), Some(37.0));
        assert!(c.get("pyroclast_cache_tools").is_some_and(J::is_true));
        assert_eq!(c.get("tool_choice").and_then(J::str), Some("none"));
        assert_eq!(c.get("reasoning_budget_tokens").and_then(J::num), Some(0.0));
    }
    #[test] fn text_input() {
        let c = chat(r#"{"model":"m","instructions":"Be brief.","input":"Hi","max_output_tokens":50,"reasoning":{"effort":"medium"},"stream":true}"#);
        assert_eq!(c.python(), r#"{"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}], "model": "m", "stream": true, "max_completion_tokens": 50, "reasoning_effort": "medium"}"#);
    }
    #[test] fn history_with_calls() {
        let c = chat(r#"{"input":[
            {"role":"developer","content":"Rules."},
            {"type":"message","role":"user","content":[{"type":"input_text","text":"Weather?"},{"type":"input_image","image_url":"data:image/png;base64,AA"}]},
            {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"Need a tool."}]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
            {"type":"function_call","call_id":"c1","name":"weather","arguments":"{\"city\":\"Oslo\"}"},
            {"type":"function_call","call_id":"c2","name":"time","arguments":""},
            {"type":"function_call_output","call_id":"c1","output":"Rain"},
            {"type":"function_call_output","call_id":"c2","output":[{"type":"input_text","text":"9:00"}]}],
            "tools":[{"type":"function","name":"weather","description":"d","parameters":{"type":"object"},"strict":true},{"type":"web_search"}],
            "tool_choice":{"type":"function","name":"weather"},"text":{"format":{"type":"json_schema","name":"x","schema":{"type":"object"}}}}"#);
        let m = c.get("messages").unwrap().arr();
        assert_eq!(m.len(), 5);
        assert_eq!(m[0].python(), r#"{"role": "developer", "content": "Rules."}"#);
        assert_eq!(m[1].get("content").unwrap().arr().len(), 2);
        assert_eq!(m[2].python(), r#"{"role": "assistant", "content": "Checking.", "reasoning_content": "Need a tool.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\":\"Oslo\"}"}}, {"id": "c2", "type": "function", "function": {"name": "time", "arguments": ""}}]}"#);
        assert_eq!(m[3].python(), r#"{"role": "tool", "tool_call_id": "c1", "content": "Rain"}"#);
        assert_eq!(m[4].get("content").unwrap().arr()[0].get("text").unwrap().str(), Some("9:00"));
        assert_eq!(c.get("tools").unwrap().python(), r#"[{"type": "function", "function": {"name": "weather", "description": "d", "parameters": {"type": "object"}}}]"#);
        assert_eq!(c.get("tool_choice").unwrap().python(), r#"{"type": "function", "function": {"name": "weather"}}"#);
        assert_eq!(c.get("response_format").unwrap().get("schema").unwrap().python(), r#"{"type": "object"}"#);
    }
    #[test] fn refused_inputs() {
        for bad in [r#"{"input":"a","previous_response_id":"resp_1"}"#, r#"{"input":[{"type":"item_reference","id":"x"}]}"#, r#"{"input":[{"role":"tool","content":"x"}]}"#, r#"{}"#, r#"{"input":[{"type":"function_call","arguments":"{}"}]}"#] {
            assert!(to_chat(&J::parse(bad).unwrap()).is_err(), "{bad}");
        }
    }
    #[test] fn streamed_events() {
        let mut w = Writer::new(true, "k", 7, "nemo");
        let mut o = w.start();
        for p in [Piece::Think("hm".into()), Piece::Think(" ok".into()), Piece::Text("Hi".into()), Piece::Text("!".into()), Piece::Call { name: "f".into(), args: "{\"a\": 1}".into() }] { o += &w.piece(p); }
        o += &w.finish("tool_calls", 10, 4, 6, 2);
        let e = events(&o);
        assert_eq!(types(&e), ["created", "in_progress",
            "output_item.added", "reasoning_summary_part.added", "reasoning_summary_text.delta", "reasoning_summary_text.delta", "reasoning_summary_text.done", "reasoning_summary_part.done", "output_item.done",
            "output_item.added", "content_part.added", "output_text.delta", "output_text.delta", "output_text.done", "content_part.done", "output_item.done",
            "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done", "completed"]);
        assert_eq!(e[6].get("text").unwrap().str(), Some("hm ok"));
        assert_eq!(e[13].get("text").unwrap().str(), Some("Hi!"));
        let r = e.last().unwrap().get("response").unwrap();
        let out = r.get("output").unwrap().arr();
        assert_eq!(out.len(), 3);
        assert_eq!(out[1].get("content").unwrap().arr()[0].get("text").unwrap().str(), Some("Hi!"));
        assert_eq!(out[2].python(), r#"{"type": "function_call", "id": "fc_k_2", "call_id": "call_k_2", "name": "f", "arguments": "{\"a\": 1}", "status": "completed"}"#);
        assert_eq!(r.get("usage").unwrap().python(), r#"{"input_tokens": 10, "input_tokens_details": {"cached_tokens": 4}, "output_tokens": 6, "output_tokens_details": {"reasoning_tokens": 2}, "total_tokens": 16}"#);
        // every item that is added is done once, at the same place
        for (i, x) in e.iter().enumerate().filter(|(_, x)| x.get("type").unwrap().str() == Some("response.output_item.added")) {
            let done = e[i..].iter().find(|d| d.get("type").unwrap().str() == Some("response.output_item.done")).unwrap();
            assert_eq!(done.get("output_index"), x.get("output_index"));
            assert_eq!(done.get("item").unwrap().get("id"), x.get("item").unwrap().get("id"));
        }
    }
    #[test] fn whole_and_cut_off() {
        let mut w = Writer::new(false, "k", 7, "nemo");
        assert_eq!(w.start() + &w.piece(Piece::Text("Hello".into())), "");
        let r = J::parse(&w.finish("length", 3, 0, 5, 0)).unwrap();
        assert_eq!(r.get("status").unwrap().str(), Some("incomplete"));
        assert_eq!(r.get("incomplete_details").unwrap().python(), r#"{"reason": "max_output_tokens"}"#);
        assert_eq!(r.get("output").unwrap().arr()[0].get("status").unwrap().str(), Some("incomplete"));
        let mut w = Writer::new(true, "k", 7, "nemo");
        let e = events(&(w.start() + &w.piece(Piece::Text("x".into())) + &w.failed("boom")));
        assert_eq!(e.last().unwrap().get("response").unwrap().get("error").unwrap().get("message").unwrap().str(), Some("boom"));
    }
}
