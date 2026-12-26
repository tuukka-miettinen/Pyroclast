// OpenAI chat messages -> NemoChonk's prompt, and either model's answer -> text, reasoning and tool calls. Qwen4's prompt is in
// qwen4/chat.rs. The layout follows Mistral's full chat template for this model (the one inside the GGUF file has no tools).
use crate::json::J;
use crate::picture::Picture;
use crate::tok::{self, Tokenizer};
use std::sync::Arc;

/// What the answer starts with.
#[derive(Clone, PartialEq, Debug)]
pub enum Start { Text, ToolName, ToolArgs(String) }
pub struct Prompt { pub ids: Vec<u32>, pub start: Start, pub tools: Vec<String>, /// tokens before the first user message
    pub base: usize, /// where each picture starts
    pub pictures: Vec<(usize, Arc<Picture>)>, /// what of the answer stands at the end of the prompt already and belongs to it when it is sent back
    pub begun: Vec<u32>, /// Qwen4: what the tools take, by name
    pub schemas: Vec<(String, J)> }
/// Opens the picture behind a data: URL.
pub type Look<'a> = &'a dyn Fn(&str) -> Result<Arc<Picture>, String>;

/// The model's own answers, by what they say. Clients send an answer back with small changes that mean nothing, such as other
/// spaces in the arguments of a tool call; written out again it would be other tokens, and everything from there on would have
/// to be read anew. So an answer that says the same returns as exactly the tokens the model wrote.
#[derive(Clone, Default)]
pub struct Memory(Arc<Recent>);
#[derive(Clone, Default)]
struct Recent {
    known: std::collections::HashMap<Arc<str>, Arc<[u32]>>,
    order: std::collections::VecDeque<Arc<str>>,
}
impl Memory {
    pub fn get(&self, key: &str) -> Option<&[u32]> { self.0.known.get(key).map(|ids| ids.as_ref()) }
    pub fn add(&mut self, key: String, ids: Vec<u32>) {
        // A prompt in progress may be reading the last version. In that case
        // copy just the index, sharing all its text and token buffers.
        let recent = Arc::make_mut(&mut self.0);
        let key: Arc<str> = key.into();
        if recent.known.insert(key.clone(), ids.into()).is_none() { recent.order.push_back(key); }
        while recent.order.len() > 1000 { let k = recent.order.pop_front().unwrap(); recent.known.remove(&k); }
    }
}
/// What an answer says, whatever its layout.
pub fn meaning<'a>(think: &str, text: &str, calls: impl Iterator<Item = (&'a str, String)>) -> String {
    let mut k = format!("{}\u{1}{}", think.trim(), text.trim());
    for (name, args) in calls { k += &format!("\u{1}{name}\u{2}{}", J::parse(&args).map_or(args, |j| j.sorted().python())); }
    k
}
pub fn meaning_of(m: &J) -> Option<String> {
    let text = match m.get("content") { None => String::new(), Some(J::Str(s)) => s.clone(), Some(J::Arr(p)) if p.len() == 1 && p[0].get("type").and_then(|t| t.str()) == Some("text") => p[0].get("text")?.str()?.into(), _ => return None };
    let calls: Vec<(&str, String)> = m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().map(|c| {
        let f = c.get("function").unwrap_or(c);
        Some((f.get("name")?.str()?, match f.get("arguments") { Some(J::Str(s)) if !s.trim().is_empty() => s.clone(), Some(J::Str(_)) | None => "{}".into(), Some(a) => a.python() }))
    }).collect::<Option<_>>()?;
    Some(meaning(m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).unwrap_or(""), &text, calls.into_iter()))
}


pub struct Out<'a> { pub tk: &'a Tokenizer, pub ids: Vec<u32>, pub buf: String, pub look: Option<Look<'a>>, pub pictures: Vec<(usize, Arc<Picture>)> }
impl Out<'_> {
    pub fn text(&mut self, s: &str) { self.buf.push_str(s); }
    /// Control tokens only come from here: the same letters inside a message stay ordinary text.
    pub fn special(&mut self, id: u32) { self.flush(); self.ids.push(id); }
    pub fn flush(&mut self) { if !self.buf.is_empty() { self.ids.extend(self.tk.encode(&self.buf)); self.buf.clear(); } }
}

pub const PICTURE: &str = "[A picture was attached here, but the picture reader is not installed.]";
/// The data of a picture part in the spellings clients use: image_url as a text or with a url inside, image, source.data.
pub fn url(p: &J) -> Option<&str> {
    let u = |k: &str| p.get(k).and_then(|x| x.str().or_else(|| x.get("url")?.str()));
    u("image_url").or(u("image")).or(u("url")).or(p.get("source").and_then(|s| s.get("data")?.str()))
}

/// Appends a message's text. `text`: whether text of the same block stands before it.
fn content(m: &J, text: &mut bool, o: &mut Out) -> Result<(), String> {
    let mut sep = if *text { "\n\n" } else { "" };
    match m.get("content") {
        None => {}
        Some(J::Str(s)) => if !s.is_empty() { o.text(sep); o.text(s); *text = true; },
        Some(J::Arr(parts)) => for p in parts {
            let kind = p.get("type").and_then(|t| t.str()).unwrap_or("text");
            let s = match kind {
                _ if p.str().is_some() => p.str().unwrap(),
                "text" | "input_text" | "output_text" => p.get("text").and_then(|t| t.str()).unwrap_or(""),
                "image" | "image_url" | "input_image" => match o.look {
                    None => PICTURE,
                    Some(look) => {
                        if !matches!(role(m), "user" | "tool") { return Err(format!("a picture cannot stand in a message with the role '{}'", role(m))); }
                        let pic = look(url(p).ok_or("a picture part has no picture")?)?;
                        o.flush();
                        let at = o.ids.len();
                        o.ids.extend(pic.ids());
                        o.ids.push(tok::IMG_END);
                        o.pictures.push((at, pic));
                        (sep, *text) = ("", false);
                        ""
                    }
                },
                "thinking" | "reasoning" => {
                    o.special(tok::THINK);
                    o.text(p.get("thinking").or(p.get("text")).and_then(|t| t.str()).unwrap_or(""));
                    o.special(tok::THINK_END);
                    (sep, *text) = ("", false);
                    ""
                }
                _ => return Err(format!("content of type '{kind}' is not supported")),
            };
            if !s.is_empty() { o.text(sep); o.text(s); (sep, *text) = ("", true); }
        },
        Some(_) => return Err("a message's content must be text or a list of parts".into()),
    }
    Ok(())
}

pub fn role(m: &J) -> &str {
    match m.get("role").and_then(|r| r.str()).unwrap_or("user") { "developer" => "system", "function" => "tool", r => r }
}

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    match tk.family { tok::Family::Qwen if tk.next => return crate::flash::chat::build(body, tk, memory, look), tok::Family::Qwen => return crate::qwen4::chat::build(body, tk, memory, look), tok::Family::Muse => return crate::muse::chat::build(body, tk, memory, &crate::muse::chat::today(), look), tok::Family::DeepSeek => return crate::deepseek::chat::build(body, tk, memory, look), tok::Family::Tekken => {} }
    // Tool definitions and string results have a control token at both ends.
    // Encode the whole block exactly as flush() would. All other content,
    // including multimodal results, takes the ordinary path.
    let cache = body.get("pyroclast_cache_tools").is_some_and(J::is_true);
    // Concurrent follow-ups can all read the same last completed catalog.
    let prior = cache.then(|| tk.tools.lock().unwrap().clone());
    let mut next = tok::ToolBlocks::default();
    let mut tool_text = |o: &mut Out, text: &str| {
        debug_assert!(o.buf.is_empty());
        if let Some(blocks) = &prior { next.append(blocks, text, &mut o.ids, || tk.encode(text)); }
        else { o.text(text); }
    };
    let mut base = 0;
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    // none | low | high | max are the model's own levels; the others are OpenAI's names
    let effort = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).and_then(|e| e.str()).unwrap_or("low");
    let effort = match effort { "none" | "off" => "none", "minimal" | "low" => "low", "medium" | "high" => "high", "xhigh" | "max" => "max", e => return Err(format!("reasoning_effort '{e}' is unknown: use none, low, high or max")) };
    let choice = body.get("tool_choice");
    let no_tools = choice.and_then(|c| c.str()) == Some("none");
    let tools: Vec<J> = body.get("tools").filter(|_| !no_tools).map_or(&[][..], |t| t.arr()).iter().filter_map(|t| {
        let f = t.get("function").unwrap_or(t);
        let name = f.get("name")?.clone();
        Some(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), J::Obj(vec![("name".into(), name),
            ("description".into(), f.get("description").cloned().unwrap_or(J::Str(String::new()))), ("parameters".into(), f.get("parameters").cloned().unwrap_or(J::Obj(vec![])))]))]))
    }).collect();

    o.special(tok::BOS);
    let (mut settings, mut text) = (false, false);
    let mut calls: Vec<&J> = vec![];
    let mut results: Vec<&J> = vec![];
    for (i, m) in msgs.iter().enumerate() {
        let r = role(m);
        let first = i == 0 || role(&msgs[i - 1]) != r;
        let last = i + 1 == msgs.len() || role(&msgs[i + 1]) != r;
        if first || r == "system" { text = false; }
        match r {
            "system" => { o.special(tok::SYS); content(m, &mut text, &mut o)?; o.special(tok::SYS_END); }
            "user" => {
                if !settings {
                    settings = true;
                    if !tools.is_empty() { o.special(tok::TOOLS); tool_text(&mut o, &J::Arr(tools.clone()).python()); o.special(tok::TOOLS_END); }
                    if effort != "none" { o.special(tok::SETTINGS); o.text(&format!("{{\"reasoning_effort\": \"{effort}\"}}")); o.special(tok::SETTINGS_END); }
                }
                if base == 0 { o.flush(); base = o.ids.len(); }
                if first { o.special(tok::INST); }
                content(m, &mut text, &mut o)?;
                if last { o.special(tok::INST_END); }
            }
            "assistant" => {
                let prefix = m.get("prefix").is_some_and(|p| p.is_true());
                if let Some(ids) = Some(m).filter(|_| first && last && !prefix).and_then(meaning_of).and_then(|k| memory.get(&k)) {
                    o.flush();
                    o.ids.extend(ids);
                    o.special(tok::EOS);
                    calls = m.get("tool_calls").map_or(&[][..], |c| c.arr()).iter().collect();
                    continue;
                }
                if let Some(t) = m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).filter(|t| !t.is_empty()) {
                    o.special(tok::THINK); o.text(t); o.special(tok::THINK_END);
                    text = false;
                }
                content(m, &mut text, &mut o)?;
                if first { calls.clear(); }
                calls.extend(m.get("tool_calls").map_or(&[][..], |c| c.arr()));
                if last {
                    for c in &calls {
                        let f = c.get("function").unwrap_or(c);
                        o.special(tok::CALLS);
                        o.text(f.get("name").and_then(|n| n.str()).ok_or("a tool call has no name")?);
                        o.special(tok::ARGS);
                        match f.get("arguments") { Some(J::Str(s)) if !s.is_empty() => o.text(s), Some(J::Str(_)) | None => o.text("{}"), Some(a) => o.text(&a.python()) }
                    }
                    if !prefix { o.special(tok::EOS); }
                }
            }
            "tool" => {
                results.push(m);
                if last {
                    // in the order of the calls, whatever order the results came in
                    let id = |m: &J| m.get("tool_call_id").and_then(|i| i.str()).unwrap_or("").to_string();
                    let order: Vec<String> = calls.iter().filter_map(|c| c.get("id").and_then(|i| i.str()).map(|s| s.to_string())).filter(|s| !s.is_empty()).collect();
                    let known = |m: &J| order.contains(&id(m));
                    let sorted: Vec<&J> = order.iter().flat_map(|c| results.iter().copied().filter(|m| id(m) == *c).collect::<Vec<_>>()).chain(results.iter().copied().filter(|m| !known(m))).collect();
                    for m in sorted {
                        o.special(tok::RESULTS);
                        if let Some(J::Str(s)) = m.get("content") { tool_text(&mut o, s); }
                        else { content(m, &mut false, &mut o)?; }
                        o.special(tok::RESULTS_END);
                    }
                    results.clear();
                    calls.clear();
                }
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
    }
    // A forced tool call: the answer is started for the model.
    let mut start = Start::Text;
    let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
    if let Some(n) = named {
        if !tools.iter().any(|t| t.get("function").and_then(|f| f.get("name")).and_then(|x| x.str()) == Some(n)) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
        o.special(tok::CALLS); o.text(n); o.special(tok::ARGS);
        start = Start::ToolArgs(n.into());
    } else if choice.and_then(|c| c.str()) == Some("required") {
        if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
        o.special(tok::CALLS);
        start = Start::ToolName;
    } else if effort == "none" && role(msgs.last().unwrap()) != "assistant" { o.special(tok::THINK); o.special(tok::THINK_END); }
    o.flush();
    let tools = tools.iter().filter_map(|t| t.get("function")?.get("name")?.str().map(|s| s.to_string())).collect();
    if cache { *tk.tools.lock().unwrap() = Arc::new(next); }
    Ok(Prompt { ids: o.ids, start, tools, base, pictures: o.pictures, begun: vec![], schemas: vec![] })
}

/// One question to Qwen4, up to where its thoughts begin.
/// `picture` stands before the text; also returns where.
pub fn qwen_chat(tk: &Tokenizer, system: Option<&str>, effort: &str, text: &str, picture: Option<&Picture>) -> Result<(Vec<u32>, usize), String> {
    use tok::qwen::*;
    if !matches!(effort, "xhigh" | "high" | "low" | "off") { return Err(format!("--effort {effort} is unknown: use xhigh, high, low or off")); }
    let mut ids = vec![];
    let turn = |ids: &mut Vec<u32>, s: &str| { ids.push(START); ids.extend(tk.encode(s)); ids.push(END); ids.extend(tk.encode("\n")); };
    turn(&mut ids, &format!("system\nReasoning effort is set to {effort}."));
    if let Some(s) = system { turn(&mut ids, &format!("system\n{s}")); }
    let mut at = 0;
    match picture {
        None => turn(&mut ids, &format!("user\n{text}")),
        Some(p) => {
            ids.push(START);
            ids.extend(tk.encode("user\n"));
            ids.push(SEE);
            at = ids.len();
            ids.extend(p.ids());
            ids.push(SEE_END);
            ids.extend(tk.encode(text));
            ids.push(END);
            ids.extend(tk.encode("\n"));
        }
    }
    ids.push(START);
    ids.extend(tk.encode("assistant\n"));
    ids.push(THINK);
    if effort == "off" { ids.push(THINK_END); }
    Ok((ids, at))
}

// ---------------------------------------------------------------- answers
#[derive(Debug, PartialEq, Clone)]
pub enum Piece { Think(String), Text(String), Call { name: String, args: String } }

#[derive(PartialEq, Clone, Copy, Debug)]
enum Mode { Text, Think, Name, Id, Args, /// a tool call of Qwen4, from tag to tag
    Tags }

/// Takes the model's tokens one by one and cuts them into pieces.
pub struct Answer { mode: Mode, bytes: Vec<u8>, held: String, name: String, args: String, stops: Vec<String>, one_call: bool, tools: Vec<String>, pub calls: usize, /// for Qwen4's and Muse's answers: what the tools take
    qwen: Option<Vec<(String, J)>>, /// Muse: whether thoughts and text have been handed out
    muse: Option<(bool, bool)>, /// an answer of DeepSeek
    deep: bool, /// nothing but white space since the thoughts or the last call
    fresh: bool, /// the model ended the answer itself
    pub ended: bool }

impl Answer {
    pub fn new(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>) -> Answer {
        let (mode, name) = match start { Start::Text => (Mode::Text, String::new()), Start::ToolName => (Mode::Name, String::new()), Start::ToolArgs(n) => (Mode::Args, n.clone()) };
        Answer { mode, bytes: vec![], held: String::new(), name, args: String::new(), stops, one_call, tools, calls: 0, qwen: None, muse: None, deep: false, fresh: false, ended: false }
    }
    /// An answer of Qwen4. `think`: it begins in the middle of a thought.
    pub fn qwen(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, think: bool) -> Answer {
        let mode = if think { Mode::Think } else if *start == Start::Text { Mode::Text } else { Mode::Tags };
        Answer { mode, args: crate::qwen4::chat::begin(start), name: String::new(), qwen: Some(schemas), fresh: true, ..Answer::new(&Start::Text, stops, one_call, tools) }
    }
    /// An answer of Muse Glimmer. `within`: it begins within a message, not with who it is for.
    pub fn muse(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, within: bool) -> Answer {
        let (mode, name, args) = match start { Start::ToolArgs(n) => (Mode::Tags, n.clone(), crate::muse::chat::begin(n)), _ if within => (Mode::Text, String::new(), String::new()), _ => (Mode::Name, "assistant".into(), String::new()) };
        Answer { mode, name, args, qwen: Some(schemas), muse: Some((false, false)), ..Answer::new(&Start::Text, stops, one_call, tools) }
    }
    /// An answer of DeepSeek. `think`: it begins in the middle of a thought.
    pub fn deepseek(start: &Start, stops: Vec<String>, one_call: bool, tools: Vec<String>, schemas: Vec<(String, J)>, think: bool) -> Answer {
        Answer { args: crate::deepseek::chat::begin(start), deep: true, ..Answer::qwen(start, stops, one_call, tools, schemas, think) }
    }
    /// A control token of DeepSeek. The tags of its calls are text with a token of their own in it: "<", the token, " calls>".
    fn deep_token(&mut self, id: u32, out: &mut Vec<Piece>) -> bool {
        use tok::deepseek::*;
        if id == DSML {
            if self.mode == Mode::Text && self.held.ends_with('<') {
                self.held.pop();
                self.held.truncate(self.held.trim_end().len());
                self.let_go(out);
                if self.one_call && self.calls > 0 { return false; }
                self.mode = Mode::Tags;
                self.args.push('<');
            }
            return self.add(crate::deepseek::chat::MARK, out);
        }
        if !self.rest(out) { return false; }
        match id {
            THINK => self.mode = Mode::Think,
            THINK_END => { self.end_call(out, true); (self.mode, self.fresh) = (Mode::Text, true) }
            BEGIN | END | SYSTEM | USER | ASSISTANT => { self.end_call(out, true); self.ended = id == END; return false; }
            _ => {}
        }
        true
    }
    /// A control token of Muse.
    fn turn(&mut self, id: u32, out: &mut Vec<Piece>) -> bool {
        use tok::muse::*;
        match id {
            END_OF_TURN | END_OF_TEXT | BEGIN => { self.end_call(out, true); self.ended = id == END_OF_TURN; return false; }
            END_OF_MESSAGE => { self.end_call(out, true); self.mode = Mode::Id; }
            START => { self.end_call(out, true); self.name.clear(); self.mode = Mode::Name; }
            MESSAGE if self.mode == Mode::Name => {
                let head = std::mem::take(&mut self.name);
                let told = self.muse.unwrap_or_default();
                // several thoughts, or several messages to the user, become one
                self.mode = match crate::muse::chat::recipient(&head) {
                    None => return false,
                    Some("self") => { if told.0 { out.push(Piece::Think("\n\n".into())); } Mode::Think }
                    Some("user" | "commentary") => { if told.1 { out.push(Piece::Text("\n\n".into())); } Mode::Text }
                    Some(tool) => { if self.one_call && self.calls > 0 { return false; } self.name = tool.into(); Mode::Tags }
                };
            }
            _ => {}
        }
        true
    }
    /// Returns false when the answer is over.
    pub fn token(&mut self, id: u32, raw: &[u8], special: bool, out: &mut Vec<Piece>) -> bool {
        if !special {
            self.bytes.extend_from_slice(raw);
            // hold back an unfinished character at the end
            let keep = match std::str::from_utf8(&self.bytes) { Err(e) if e.error_len().is_none() => e.valid_up_to(), _ => self.bytes.len() };
            let s = String::from_utf8_lossy(&self.bytes[..keep]).into_owned();
            self.bytes.drain(..keep);
            return self.add(&s, out);
        }
        if self.deep { return self.deep_token(id, out); }
        if !self.rest(out) { return false; }
        if self.muse.is_some() { return self.turn(id, out); }
        if self.qwen.is_some() {
            use tok::qwen::*;
            match id {
                END | END_OF_TEXT | START => { self.end_call(out, true); self.ended = id == END; return false; }
                THINK => self.mode = Mode::Think,
                THINK_END => (self.mode, self.fresh) = (Mode::Text, true),
                CALL => {
                    self.end_call(out, true);
                    if self.one_call && self.calls > 0 { return false; }
                    self.mode = Mode::Tags;
                }
                CALL_END => { self.end_call(out, true); self.fresh = true; }
                _ => {}
            }
            return true;
        }
        match id {
            tok::EOS | tok::BOS | tok::INST => { self.end_call(out, true); self.ended = id == tok::EOS; return false; }
            tok::THINK => self.mode = Mode::Think,
            tok::THINK_END => self.mode = Mode::Text,
            tok::CALLS => {
                self.end_call(out, true);
                if self.one_call && self.calls > 0 { return false; }
                self.mode = Mode::Name;
            }
            tok::CALL_ID if self.mode == Mode::Name => self.mode = Mode::Id,
            tok::ARGS if matches!(self.mode, Mode::Name | Mode::Id) => self.mode = Mode::Args,
            _ => {}
        }
        true
    }
    fn add(&mut self, s: &str, out: &mut Vec<Piece>) -> bool {
        if s.is_empty() { return true; }
        if let Some(m) = &mut self.muse { match self.mode { Mode::Think => m.0 = true, Mode::Text => m.1 = true, _ => {} } }
        match self.mode {
            Mode::Think => out.push(Piece::Think(s.into())),
            Mode::Name => self.name.push_str(s),
            Mode::Args | Mode::Tags => {
                self.args.push_str(s);
                if self.deep && s.contains('>') && crate::deepseek::chat::over(&self.args, self.one_call) { self.end_call(out, true); self.fresh = true; return !self.one_call; }
            }
            Mode::Id => {}
            Mode::Text => {
                let s = if self.fresh { s.trim_start() } else { s };
                if s.is_empty() { return true; }
                self.fresh = false;
                self.held.push_str(s);
                if let Some(at) = self.stops.iter().filter_map(|x| self.held.find(x.as_str())).min() {
                    self.held.truncate(at);
                    self.let_go(out);
                    return false;
                }
                // what could still become a stop string waits
                let n = (0..self.held.len()).find(|&i| self.held.is_char_boundary(i) && self.stops.iter().any(|x| x.starts_with(&self.held[i..]))).unwrap_or(self.held.len());
                // and what could still turn out to stand before a call
                let n = if self.deep { n.min(self.held.strip_suffix('<').unwrap_or(&self.held).trim_end().len()) } else { n };
                if n > 0 { out.push(Piece::Text(self.held.drain(..n).collect())); }
            }
        }
        true
    }
    fn let_go(&mut self, out: &mut Vec<Piece>) { if !self.held.is_empty() { out.push(Piece::Text(std::mem::take(&mut self.held))); } }
    /// Ends a run of ordinary text before a control token.
    fn rest(&mut self, out: &mut Vec<Piece>) -> bool {
        if !self.bytes.is_empty() { let s = String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned(); if !self.add(&s, out) { return false; } }
        self.let_go(out);
        true
    }
    /// Hands out the tool call being written. `whole`: the model ended it itself.
    fn end_call(&mut self, out: &mut Vec<Piece>, whole: bool) {
        if self.mode == Mode::Tags {
            self.mode = Mode::Text;
            let raw = std::mem::take(&mut self.args);
            if self.muse.is_some() {
                let to = std::mem::take(&mut self.name);
                for (name, args) in crate::muse::chat::calls(&raw, &to, self.qwen.as_deref().unwrap_or(&[]), whole) { self.calls += 1; out.push(Piece::Call { name, args }); }
                return;
            }
            if self.deep {
                let one = if self.one_call { 1 } else { usize::MAX };
                for (name, args) in crate::deepseek::chat::calls(&raw, self.qwen.as_deref().unwrap_or(&[]), whole).into_iter().take(one) { self.calls += 1; out.push(Piece::Call { name, args }); }
                return;
            }
            if let Some((name, args)) = crate::qwen4::chat::call(&raw, self.qwen.as_deref().unwrap_or(&[]), whole) { self.calls += 1; out.push(Piece::Call { name, args }); }
            return;
        }
        if self.muse.is_some() || !matches!(self.mode, Mode::Name | Mode::Id | Mode::Args) { return; }
        let (name, args) = (std::mem::take(&mut self.name), std::mem::take(&mut self.args));
        let had_args = self.mode == Mode::Args;
        self.mode = Mode::Text;
        if !whole && J::parse(&args).is_err() { return; } // cut off in the middle
        let name = name.trim();
        if !had_args && name.starts_with(['[', '{']) {
            // older form: a JSON list of {"name", "arguments"}
            if let Ok(v) = J::parse(name) {
                let one = [v.clone()];
                for c in if let J::Arr(a) = &v { &a[..] } else { &one } {
                    let Some(n) = c.get("name").and_then(|n| n.str()) else { continue };
                    let a = match c.get("arguments") { Some(J::Str(s)) => s.clone(), Some(a) => a.python(), None => "{}".into() };
                    self.call(n, &a, out);
                }
            }
            return;
        }
        match name.find('{') { Some(i) if !had_args => self.call(name[..i].trim(), &name[i..], out), _ => self.call(name, &args, out) }
    }
    fn call(&mut self, name: &str, args: &str, out: &mut Vec<Piece>) {
        if name.is_empty() { return; }
        // Made to call a tool at once, the model may think aloud first, right where the name belongs: "I'll look it up.get_weather"
        let mut name = name;
        if !self.tools.iter().any(|t| t == name) {
            let word = |c: char| c.is_alphanumeric() || c == '_' || c == '-';
            let found = self.tools.iter().filter(|t| name.strip_suffix(t.as_str()).is_some_and(|b| !b.ends_with(word))).max_by_key(|t| t.len());
            if let Some(t) = found {
                let (thought, n) = name.split_at(name.len() - t.len());
                if !thought.trim().is_empty() { out.push(Piece::Think(thought.trim().into())); }
                name = n;
            }
        }
        self.calls += 1;
        out.push(Piece::Call { name: name.into(), args: if args.trim().is_empty() { "{}".into() } else { args.trim().into() } });
    }
    /// The answer stopped without an end token (length limit or cancelled).
    pub fn finish(&mut self, out: &mut Vec<Piece>) { self.rest(out); self.end_call(out, false); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn answer_snapshot_survives_replacement_and_eviction() {
        let mut current = Memory::default();
        for i in 0..1000 { current.add(format!("call {i}"), vec![i]); }
        let building = current.clone();
        current.add("call 1".into(), vec![7, 9]);
        current.add("call 1000".into(), vec![1000]);
        assert_eq!(current.get("call 0"), None);
        assert_eq!(current.get("call 1"), Some([7, 9].as_slice()));
        assert_eq!(building.get("call 0"), Some([0].as_slice()));
        assert_eq!(building.get("call 1"), Some([1].as_slice()));
        assert_eq!(building.get("call 1000"), None);
        assert!(std::ptr::eq(building.get("call 2").unwrap(), current.get("call 2").unwrap()));
        assert_eq!((current.0.known.len(), current.0.order.len()), (1000, 1000));
    }

    #[test]
    #[ignore = "set PYROCLAST_TEST_NEMO to the NemoChonk GGUF directory"]
    fn tool_replay() {
        let path = std::env::var_os("PYROCLAST_TEST_NEMO").unwrap();
        let g = crate::gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
        let tk = Tokenizer::load(&g).unwrap();
        assert_eq!(tk.family, tok::Family::Tekken);
        let memory = Memory::default();
        let run = |body: &J| build(body, &tk, &memory, None).unwrap();
        let compare = |body: &J| {
            let mut cached = body.clone();
            if let J::Obj(fields) = &mut cached { fields.push(("pyroclast_cache_tools".into(), J::Bool(true))); }
            let a = run(body);
            let check = || {
                let b = run(&cached);
                assert_eq!(a.ids, b.ids);
                assert_eq!((a.base, &a.tools, &a.start), (b.base, &b.tools, &b.start));
            };
            check();
            std::thread::scope(|scope| {
                for _ in 0..8 { scope.spawn(check); }
            });
        };
        let sample = r#"{"messages":[{"role":"user","content":"read"},{"role":"assistant","reasoning_content":"review","tool_calls":[{"id":"a","function":{"name":"read","arguments":"{}"}},{"id":"b","function":{"name":"read","arguments":"{}"}}]},{"role":"tool","tool_call_id":"b","content":"DATA"},{"role":"tool","tool_call_id":"a","content":[{"type":"text","text":"DATA"}]}],"tools":[{"function":{"name":"read","description":"DESC"}}]}"#;
        for tail in ["!", "?", " ", "🔥"] {
            let s = sample.replace("DATA", &("ß[TOOL_RESULTS]".repeat(160) + tail)).replace("DESC", &("description ".repeat(80) + tail));
            compare(&J::parse(&s).unwrap());
        }
        compare(&J::parse(r#"{"messages":[{"role":"user","content":"ok"}]}"#).unwrap());
        if let Some(file) = std::env::var_os("PYROCLAST_TEST_REPLAY") {
            for line in std::fs::read_to_string(file).unwrap().lines() {
                let body = J::parse(line).unwrap();
                compare(&body);
                let mut cached = body.clone();
                if let J::Obj(fields) = &mut cached { fields.push(("pyroclast_cache_tools".into(), J::Bool(true))); }
                let mut ms = [vec![], vec![]];
                for i in 0..32 {
                    let k = (i / 2 + i) % 2;
                    let t = std::time::Instant::now();
                    let p = run(if k == 0 { &body } else { &cached });
                    ms[k].push(t.elapsed().as_secs_f64() * 1000.);
                    std::hint::black_box(p);
                }
                for v in &mut ms { v.sort_by(f64::total_cmp); }
                println!("tokens={} plain_ms={:.3} cached_ms={:.3}", run(&body).ids.len(), (ms[0][7]+ms[0][8])/2., (ms[1][7]+ms[1][8])/2.);
            }
        }
    }
    fn run(a: &mut Answer, toks: &[(u32, &[u8])]) -> (Vec<Piece>, bool) {
        let mut out = vec![];
        for &(id, b) in toks { if !a.token(id, b, id < 1000, &mut out) { return (out, false); } }
        (out, true)
    }
    const T: u32 = 5000;
    #[test] fn calls_and_thoughts() {
        let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
        let (p, go) = run(&mut a, &[(tok::THINK, b""), (T, b"hm"), (tok::THINK_END, b""), (T, b"Ok."), (tok::CALLS, b""), (T, b"re"), (T, b"ad"), (tok::ARGS, b""), (T, b"{\"a\":"), (T, b" 1}"),
            (tok::CALLS, b""), (T, b"ls"), (tok::ARGS, b""), (tok::EOS, b"")]);
        assert!(!go);
        assert_eq!(p, vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), Piece::Call { name: "read".into(), args: "{\"a\": 1}".into() }, Piece::Call { name: "ls".into(), args: "{}".into() }]);
        assert_eq!(a.calls, 2);
    }
    #[test] fn qwen_answers() {
        use tok::qwen::*;
        let schemas = vec![("ls".to_string(), J::parse(r#"{"properties": {"n": {"type": "integer"}}}"#).unwrap())];
        let mut a = Answer::qwen(&Start::Text, vec![], false, vec!["ls".into()], schemas.clone(), true);
        let mut p = vec![];
        for (id, b) in [(T, &b"hm"[..]), (THINK_END, b""), (T, b"\n\n"), (T, b" Ok."), (CALL, b""), (T, b"\n<function=l"), (T, b"s>\n<parameter=n>\n3\n</parameter>\n</function>\n"), (CALL_END, b""), (T, b"\n"), (CALL, b""), (T, b"\n<function=ls>\n</function>\n"), (CALL_END, b"")] { assert!(a.token(id, b, id >= END_OF_TEXT, &mut p)); }
        assert!(!a.token(END, b"", true, &mut p) && a.ended);
        assert_eq!(p, vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), Piece::Call { name: "ls".into(), args: "{\"n\": 3}".into() }, Piece::Call { name: "ls".into(), args: "{}".into() }]);
        let mut a = Answer::qwen(&Start::ToolName, vec![], false, vec!["ls".into()], schemas, false);
        let mut p = vec![];
        a.token(T, b"\n<function=ls>\n</function>\n", false, &mut p); a.token(CALL_END, b"", true, &mut p);
        assert_eq!(p, vec![Piece::Call { name: "ls".into(), args: "{}".into() }]);
    }
    #[test] fn deepseek_answers() {
        use tok::deepseek::*;
        let schemas = vec![("ls".to_string(), J::parse(r#"{"properties": {"n": {"type": "integer"}}}"#).unwrap())];
        let say = |a: &mut Answer, t: &[(u32, &str)]| { let mut p = vec![]; let mut go = true; for &(id, b) in t { go = a.token(id, b.as_bytes(), !(3..USUAL_END).contains(&id), &mut p); if !go { break; } } (p, go) };
        const M: (u32, &str) = (DSML, "");
        let call = [(T, "<"), M, (T, " invoke name=\"ls"), (T, "\">\n<"), M, (T, " parameter name=\"n\" string=\"false\">3</"), M, (T, " parameter"), (T, ">\n</"), M, (T, " invoke"), (T, ">\n")];
        let mut all = vec![(T, "hm"), (THINK_END, ""), (T, "a <"), (T, " b"), (T, ".\n\n"), (T, "<"), M, (T, " calls>\n")];
        all.extend(call); all.extend(call); all.extend([(T, "</"), M, (T, " calls"), (T, ">"), (END, "")]);
        let ls = Piece::Call { name: "ls".into(), args: "{\"n\": 3}".into() };
        let mut a = Answer::deepseek(&Start::Text, vec![], false, vec!["ls".into()], schemas.clone(), true);
        assert_eq!(say(&mut a, &all), (vec![Piece::Think("hm".into()), Piece::Text("a".into()), Piece::Text(" < b".into()), Piece::Text(".".into()), ls.clone(), ls.clone()], false));
        assert!(a.ended && a.calls == 2);
        // one call is enough; a forced one has begun already
        let mut a = Answer::deepseek(&Start::Text, vec![], true, vec!["ls".into()], schemas.clone(), true);
        assert_eq!(say(&mut a, &all).0.len(), 5);
        let mut a = Answer::deepseek(&Start::ToolName, vec![], true, vec!["ls".into()], schemas.clone(), false);
        assert_eq!(say(&mut a, &call), (vec![ls], false));
        let mut a = Answer::deepseek(&Start::Text, vec![], false, vec![], vec![], false);
        assert_eq!(say(&mut a, &[(T, "1 <"), (END, "")]), (vec![Piece::Text("1".into()), Piece::Text(" <".into())], false));
    }
    #[test] fn muse_answers() {
        use tok::muse::*;
        let schemas = vec![("ls".to_string(), J::parse(r#"{"properties": {"n": {"type": "integer"}}}"#).unwrap())];
        let say = |a: &mut Answer, t: &[(u32, &[u8])]| { let mut p = vec![]; let mut go = true; for &(id, b) in t { go = a.token(id, b, id >= BEGIN, &mut p); if !go { break; } } (p, go) };
        let mut a = Answer::muse(&Start::Text, vec![], false, vec!["ls".into()], schemas.clone(), false);
        let call = &b"<atem:function_calls>\n<atem:invoke name=\"ls\">\n<atem:parameter name=\"n\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"[..];
        let (p, go) = say(&mut a, &[(T, b" to"), (T, b"=self"), (MESSAGE, b""), (T, b"hm"), (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=commentary"), (MESSAGE, b""), (T, b"Ok."), (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=ls"), (MESSAGE, b""), (T, call),
            (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=user"), (MESSAGE, b""), (T, b"Done"), (END_OF_TURN, b"")]);
        assert!(!go && a.ended);
        assert_eq!(p, vec![Piece::Think("hm".into()), Piece::Text("Ok.".into()), Piece::Call { name: "ls".into(), args: "{\"n\": 3}".into() }, Piece::Text("\n\n".into()), Piece::Text("Done".into())]);
        let mut a = Answer::muse(&Start::ToolArgs("ls".into()), vec![], true, vec!["ls".into()], schemas.clone(), true);
        let (p, go) = say(&mut a, &[(T, b"</atem:invoke>\n</atem:function_calls>"), (END_OF_MESSAGE, b""), (START, b""), (T, b"assistant to=ls"), (MESSAGE, b""), (T, call)]);
        assert!(!go);
        assert_eq!(p, vec![Piece::Call { name: "ls".into(), args: "{}".into() }]);
        let mut a = Answer::muse(&Start::Text, vec![], false, vec![], vec![], true);
        assert_eq!(say(&mut a, &[(T, b"Hi"), (END_OF_MESSAGE, b""), (START, b""), (T, b"user"), (MESSAGE, b"")]), (vec![Piece::Text("Hi".into())], false));
    }
    #[test] fn split_characters() {
        let mut a = Answer::new(&Start::Text, vec![], false, vec![]);
        let e = "é€😀".as_bytes();
        let (p, _) = run(&mut a, &e.iter().map(std::slice::from_ref).map(|b| (T, b)).collect::<Vec<_>>());
        assert_eq!(p, vec![Piece::Text("é".into()), Piece::Text("€".into()), Piece::Text("😀".into())]);
    }
    #[test] fn stop_strings() {
        let mut a = Answer::new(&Start::Text, vec!["END".into(), "\n\n".into()], false, vec![]);
        let (p, go) = run(&mut a, &[(T, b"one E"), (T, b"Nd two EN"), (T, b"D three")]);
        assert!(!go);
        let s: String = p.iter().map(|x| if let Piece::Text(t) = x { t.as_str() } else { "" }).collect();
        assert_eq!(s, "one ENd two ");
    }
    #[test] fn cut_off_call_is_dropped() {
        let mut a = Answer::new(&Start::ToolArgs("w".into()), vec![], false, vec![]);
        let (mut p, _) = run(&mut a, &[(T, b"{\"x\": \"unfin")]);
        a.finish(&mut p);
        assert!(p.is_empty() && a.calls == 0);
    }
    #[test] fn older_call_form() {
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec![]);
        let (p, _) = run(&mut a, &[(T, b"[{\"name\": \"f\", \"arguments\": {\"k\": [1, 2.50]}}]"), (tok::EOS, b"")]);
        assert_eq!(p, vec![Piece::Call { name: "f".into(), args: "{\"k\": [1, 2.50]}".into() }]);
    }
    #[test] fn thoughts_before_the_name() {
        let mut a = Answer::new(&Start::ToolName, vec![], false, vec!["weather".into(), "get_weather".into()]);
        let (p, _) = run(&mut a, &[(T, b"I'll call.get_weather"), (tok::ARGS, b""), (T, b"{}"), (tok::CALLS, b""), (T, b"my_weather"), (tok::ARGS, b""), (tok::EOS, b"")]);
        let call = |n: &str| Piece::Call { name: n.into(), args: "{}".into() };
        assert_eq!(p, vec![Piece::Think("I'll call.".into()), call("get_weather"), call("my_weather")]);
    }
    #[test] fn same_meaning() {
        let m = |s: &str| meaning_of(&J::parse(s).unwrap()).unwrap();
        let a = meaning("think\n", "", [("edit", "{\"b\": 1.0, \"a\": [\"x y\"]}".to_string())].into_iter());
        assert_eq!(a, m(r#"{"reasoning_content":"think","content":null,"tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x y\"],\"b\":1}"}}]}"#));
        assert_ne!(a, m(r#"{"reasoning_content":"think","content":"","tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x  y\"],\"b\":1}"}}]}"#));
        assert_ne!(a, m(r#"{"content":"","tool_calls":[{"function":{"name":"edit","arguments":"{\"a\":[\"x y\"],\"b\":1}"}}]}"#));
    }
    #[test] fn json_round_trip() {
        let s = "{\"a\": [1, -2.50, 1e-7, true, null], \"b\": {\"ü\\n\\\"\\\\\": \"\\u0001😀\"}}";
        assert_eq!(J::parse(s).unwrap().python(), s);
        assert_eq!(J::parse("\"\\ud83d\\ude00\\ud800x\"").unwrap(), J::Str("😀\u{FFFD}x".into()));
        for bad in ["", "{", "[1,]", "{\"a\"}", "\"\\u12\"", "01x", "nul", "[1] 2"] { assert!(J::parse(bad).is_err(), "{bad}"); }
        assert!(J::parse(&"[".repeat(100000)).is_err());
    }
}
