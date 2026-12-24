// OpenAI chat messages -> the prompt of Qwen3.8-Flash-Next. Its tokens and the form of its tool calls are Qwen4's; the layout around them
// follows the chat template in its GGUF file. The text of a message never becomes a control token.
use crate::json::J;
use crate::prompt::{meaning_of, role, Look, Memory, Out, Prompt, Start, PICTURE};
use crate::qwen4::chat::{begin, text, tools};
use crate::tok::{qwen::*, Tokenizer};

const XHIGH: &str = "Reasoning effort is set to xhigh. Please think carefully through the task, validate key assumptions, consider plausible alternatives, and prioritize correctness, consistency, and clarity in the final answer.";
const LOW: &str = "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to the conclusion without unnecessary elaboration.";
const AFTER_TOOLS: [&str; 3] = ["\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n",
    "\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n</function>\n",
    "\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within "];
const AFTER_TAGS: &str = " XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>";
const RESPONSE: u32 = 248066;
const RESPONSE_END: u32 = 248067;

/// What the model is told about thinking; None: it is not to think.
fn effort(body: &J) -> Result<Option<&'static str>, String> {
    let kw = |k: &str| body.get("chat_template_kwargs").and_then(|x| x.get(k));
    if kw("enable_thinking").or(body.get("enable_thinking")) == Some(&J::Bool(false)) { return Ok(None); }
    let set = body.get("reasoning_effort").or_else(|| body.get("reasoning").and_then(|r| r.get("effort"))).or_else(|| kw("reasoning_effort")).and_then(|e| e.str());
    // low | medium | xhigh are the model's own levels
    Ok(Some(match set.unwrap_or("xhigh") { "none" | "off" => return Ok(None), "minimal" | "low" => LOW, "medium" => "", "high" | "xhigh" | "max" => XHIGH, e => return Err(format!("reasoning_effort '{e}' is unknown: use off, low, medium or xhigh")) }))
}
/// A message's content without the white space around it; pictures keep their places.
fn content(o: &mut Out, m: &J) -> Result<(), String> {
    let s = text(m)?;
    if o.look.is_some() && s.contains(PICTURE) { return o.content(m); }
    o.text(s.trim());
    Ok(())
}

pub fn build(body: &J, tk: &Tokenizer, memory: &Memory, look: Option<Look>) -> Result<Prompt, String> {
    let msgs = body.get("messages").ok_or("'messages' is missing")?.arr();
    if msgs.is_empty() { return Err("'messages' is empty".into()); }
    let mut o = Out { tk, ids: vec![], buf: String::new(), look, pictures: vec![] };
    let effort = effort(body)?;
    let choice = body.get("tool_choice");
    let tools = if choice.and_then(|c| c.str()) == Some("none") { vec![] } else { tools(body) };

    // all system messages at the beginning become one
    let first = msgs.iter().take_while(|m| role(m) == "system").count();
    let system: Vec<String> = msgs[..first].iter().map(|m| Ok(text(m)?.trim().to_string())).collect::<Result<Vec<_>, String>>()?.into_iter().filter(|s| !s.is_empty()).collect();
    let system = system.join("\n");
    let told = effort.unwrap_or("");
    if !tools.is_empty() || !told.is_empty() || !system.is_empty() {
        o.open("system");
        let mut gap = "";
        if !told.is_empty() { o.text(told); gap = "\n\n"; }
        if !tools.is_empty() {
            o.text(gap);
            o.text("# Tools\n\nYou have access to the following functions:\n\n<tools>");
            for t in &tools { o.text("\n"); o.text(&t.1.python()); }
            o.text(AFTER_TOOLS[0]);
            o.special(CALL);
            o.text(AFTER_TOOLS[1]);
            o.special(CALL_END);
            o.text(AFTER_TOOLS[2]);
            o.special(CALL);
            o.special(CALL_END);
            o.text(AFTER_TAGS);
            gap = "\n\n";
        }
        if !system.is_empty() { o.text(gap); o.text(&system); }
        o.close();
    }
    let mut base = 0;
    let mut open = false; // the last message is an answer to be continued
    for (i, m) in msgs.iter().enumerate().skip(first) {
        match role(m) {
            r @ ("system" | "user") => {
                if r == "user" && base == 0 { o.flush(); base = o.ids.len(); }
                o.open(r);
                content(&mut o, m)?;
                o.close();
            }
            "assistant" => {
                open = i + 1 == msgs.len() && m.get("prefix").is_some_and(|p| p.is_true());
                o.open("assistant");
                match meaning_of(m).filter(|_| !open).and_then(|k| memory.get(&k)) {
                    Some(ids) => { o.flush(); o.ids.extend(ids); } // its own words, thoughts included
                    None => {
                        o.special(THINK);
                        o.text(&format!("\n{}\n", m.get("reasoning_content").or(m.get("reasoning")).and_then(|t| t.str()).unwrap_or("").trim()));
                        o.special(THINK_END);
                        let said = text(m)?;
                        let said = said.trim();
                        o.text("\n\n");
                        o.text(said);
                        o.calls(m, if said.is_empty() { "" } else { "\n\n" }, "\n")?;
                    }
                }
                if !open { o.close(); }
            }
            "tool" => {
                // results in a row share one turn of the user
                if i == first || role(&msgs[i - 1]) != "tool" { o.special(START); o.text("user"); }
                o.text("\n");
                o.special(RESPONSE);
                o.text("\n");
                content(&mut o, m)?;
                o.text("\n");
                o.special(RESPONSE_END);
                if msgs.get(i + 1).is_none_or(|m| role(m) != "tool") { o.close(); }
            }
            r => return Err(format!("role '{r}' is unknown")),
        }
    }
    // A forced tool call is started for the model, and so are its thoughts.
    let mut start = Start::Text;
    let mut begun = vec![];
    if !open {
        o.open("assistant");
        let named = choice.and_then(|c| c.get("function").unwrap_or(c).get("name")).and_then(|n| n.str());
        if let Some(n) = named {
            if !tools.iter().any(|t| t.0 == n) { return Err(format!("tool_choice names '{n}', which is not among the tools")); }
            start = Start::ToolArgs(n.into());
        } else if choice.and_then(|c| c.str()) == Some("required") {
            if tools.is_empty() { return Err("tool_choice is 'required' but there are no tools".into()); }
            start = Start::ToolName;
        }
        o.flush();
        let at = o.ids.len();
        o.special(THINK);
        if effort.is_none() || start != Start::Text { o.text("\n\n"); o.special(THINK_END); o.text("\n\n"); } else { o.text("\n"); }
        o.flush();
        begun = o.ids[at..].to_vec();
        if start != Start::Text { o.special(CALL); o.text(&begin(&start)); }
    }
    o.flush();
    let schemas = tools.iter().map(|t| (t.0.clone(), t.1.get("function").and_then(|f| f.get("parameters")).cloned().unwrap_or(J::Null))).collect();
    Ok(Prompt { ids: o.ids, start, tools: tools.into_iter().map(|t| t.0).collect(), base, pictures: o.pictures, begun, schemas })
}
