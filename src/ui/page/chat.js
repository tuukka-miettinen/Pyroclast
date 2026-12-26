"use strict";
// The chat page of `pyroclast ui`. Uses what ui.js defines and comes after it.

// a chat: {id, title, messages}; a message: {role, content, files, reasoning_content, ...}; a file: {name, kind, data, size}, where data is
// a data: address of a picture, or a text
const hex = () => Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2, "0")).join("");
const fresh = () => ({ id: hex(), title: "", messages: [] });
let chat = fresh(), talk = chat.messages;
let writing = null, growing = null; // what stops the answer that is on its way; the answer that is still being drawn
let chats = [], files = [];         // the list at the side; what goes with the next message
const canChat = () => state && state.engine === "ready";
function drawChatState() {
  $("send").disabled = !canChat() || !!writing;
  show($("halt"), !!writing);
  $("attach").disabled = !canChat();
  put($("keys"), writing && growing && growing.home !== chat ? "Still writing in another chat" : "Enter sends, Shift+Enter makes a new line");
  drawChats();
  if (talk.length) return;
  const text = canChat() ? `What would you like to know?${state.pictures ? " This model can see pictures too." : ""}` : state && state.engine === "loading" ? "The model is still loading." : "Start a model first, then you can chat with it here.";
  if ($("talk").textContent !== text) $("talk").replaceChildren(el("p", "welcome", text));
}

// ---------------------------------------------------------------- earlier chats
async function loadChats() { try { chats = await get("/api/chats"); } catch (e) { return; } drawChats(); }
function drawChats() {
  const day = new Date(); day.setHours(0, 0, 0, 0);
  const ago = t => { const d = (day / 1000 - t) / 86400; return d <= 0 ? "Today" : d <= 1 ? "Yesterday" : d <= 7 ? "Last 7 days" : "Older"; };
  const rows = [];
  let group = "";
  for (const c of chats) { const g = ago(c.time); if (g !== group) rows.push(["group " + (group = g), null]); rows.push([c.id, c]); }
  keep($("chats"), rows, x => {
    if (!x[1]) return el("h3", "", x[0].slice(6));
    const id = x[0], open = button("", "open", () => openChat(id)), away = button("×", "delete", () => {
      if (away.classList.contains("sure")) return dropChat(id);
      away.classList.add("sure"); put(away, "Delete?");
      setTimeout(() => { away.classList.remove("sure"); put(away, "×"); }, 3000);
    });
    away.setAttribute("aria-label", "Delete this chat");
    return el("div", "past", el("span", "busy"), open, away);
  }, (e, [id, c]) => {
    if (!c) return;
    e.classList.toggle("here", id === chat.id);
    show(e.children[0], !!growing && growing.home.id === id);
    put(e.children[1], c.title); e.children[1].title = c.title;
  });
  show($("earlier"), chats.length > 0);
}
const KEPT = ["role", "content", "files", "reasoning_content", "thought", "numbers", "error"];
async function saveChat(c) {
  if (c.gone || !c.messages.length) return;
  const now = Date.now() / 1000, first = c.messages[0];
  c.title = c.title || first.content.split("\n").find(l => l.trim()) || (first.files && first.files[0] && first.files[0].name) || "A chat";
  chats = [{ id: c.id, title: c.title.trim().slice(0, 80), time: now }, ...chats.filter(x => x.id !== c.id)];
  drawChats();
  try { await post("/api/chats/save", { id: c.id, title: c.title, messages: c.messages.map(m => Object.fromEntries(KEPT.filter(k => m[k]).map(k => [k, m[k]]))) }); } catch (e) { complain(e instanceof TypeError ? GONE : e.message); }
}
function showChat(c) {
  chat = c; talk = c.messages; follow = true;
  try { localStorage.setItem("chat", c.id); } catch (e) { /* then the next visit begins with a new chat */ }
  $("talk").replaceChildren();
  for (const m of talk) { m.box = null; m.born = []; m.cold = 0; if (m === growing) m.shown = m.content.length; drawSaid(m, performance.now()); }
  $("history").classList.remove("unfolded"); $("earlier").setAttribute("aria-expanded", "false");
  drawChatState();
  if (page === "chat") scrollTo(0, depth());
}
async function openChat(id) {
  if (id === chat.id) return;
  if (growing && growing.home.id === id) return showChat(growing.home);
  complain("");
  try {
    const list = await post("/api/chats/open", { id }), known = chats.find(c => c.id === id);
    const text = x => typeof x === "string" ? x : "";
    showChat({ id, title: known ? known.title : "", messages: list.filter(m => m && (m.role === "user" || m.role === "assistant")).map(m => ({ role: m.role, content: text(m.content), files: Array.isArray(m.files) ? m.files.filter(f => f && typeof f.data === "string" && typeof f.name === "string") : [], reasoning_content: text(m.reasoning_content), thought: +m.thought || 0, numbers: text(m.numbers), error: text(m.error), done: true })) });
  } catch (e) { complain(e instanceof TypeError ? GONE : e.message); loadChats(); }
}
async function dropChat(id) {
  if (growing && growing.home.id === id) { growing.home.gone = true; if (writing) writing.abort(); writing = growing = null; }
  if (id === chat.id) { chat.gone = true; showChat(fresh()); }
  chats = chats.filter(c => c.id !== id); drawChats();
  try { await post("/api/chats/delete", { id }); } catch (e) { complain(e instanceof TypeError ? GONE : e.message); loadChats(); }
}
$("earlier").onclick = () => $("earlier").setAttribute("aria-expanded", `${$("history").classList.toggle("unfolded")}`);
$("new").onclick = async () => {
  if (talk.length && !still.matches) await $("talk").animate([{ opacity: 1 }, { opacity: 0, transform: "translateY(-10px)" }], { duration: 200, easing: "ease-in" }).finished;
  if (talk.length) showChat(fresh());
  $("text").focus();
};

// ---------------------------------------------------------------- files
const PICTURE = /\.(png|jpe?g|webp|gif|bmp)$/i, MOST = 32 << 20, MOST_TEXT = 4 << 20;
const isPicture = f => f.kind === "picture" && /^data:image\//.test(f.data);
/// A text in UTF-8, UTF-16 or the old Western encoding; null if it is none.
function asText(b) {
  const a = new Uint8Array(b);
  if (a[0] === 0xFF && a[1] === 0xFE) return new TextDecoder("utf-16le").decode(a);
  if (a.subarray(0, 65536).includes(0)) return null;
  try { return new TextDecoder("utf-8", { fatal: true }).decode(a); } catch (e) { /* not UTF-8 */ }
  // text has hardly any control characters, other files are full of them
  const odd = a.subarray(0, 65536).filter(x => x < 32 && x !== 9 && x !== 10 && x !== 13).length;
  return odd ? null : new TextDecoder("windows-1252").decode(a);
}
async function addFiles(list) {
  const no = [];
  for (const f of list) {
    try {
      if (f.size > MOST) no.push(`${f.name} is larger than 32 MiB.`);
      else if (PICTURE.test(f.name) || /^image\/(png|jpeg|webp|gif|bmp)$/.test(f.type)) {
        if (!state || !state.pictures) { no.push(`${f.name}: this model cannot see pictures.`); continue; }
        const data = await new Promise((ok, bad) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = () => bad(r.error); r.readAsDataURL(f); });
        // a picture whose type the browser did not know goes by its name
        const kind = (f.name.match(PICTURE) || [, "png"])[1].toLowerCase().replace("jpg", "jpeg");
        files.push({ name: f.name || "picture", kind: "picture", data: /^data:image\//.test(data) ? data : data.replace(/^data:[^;,]*/, "data:image/" + kind), size: f.size });
      } else {
        const text = f.size > MOST_TEXT ? null : asText(await f.arrayBuffer());
        if (f.size > MOST_TEXT) no.push(`${f.name}: text files can have 4 MiB at most.`);
        else if (text == null) no.push(`${f.name} cannot be read here: only pictures and text files work, such as code, notes and tables in CSV.`);
        else if (!text.trim()) no.push(`${f.name} is empty.`);
        else files.push({ name: f.name || "text", kind: "text", data: text, size: f.size });
      }
    } catch (e) { no.push(`${f.name} could not be read.`); }
  }
  put($("attach-note"), no.join(" ")); show($("attach-note"), no.length > 0);
  drawFiles();
}
const kib = n => n < 1024 ? `${n} bytes` : n < 1 << 20 ? `${Math.round(n / 1024)} KiB` : `${(n / (1 << 20)).toFixed(1)} MiB`;
function chip(f) {
  const picture = isPicture(f) ? el("img") : null;
  if (picture) { picture.src = f.data; picture.alt = ""; }
  return [picture, el("span", "", f.name), el("span", "dim", kib(+f.size || 0))];
}
function drawFiles() {
  $("files").replaceChildren(...files.map(f => {
    const away = button("×", "", () => { files = files.filter(x => x !== f); drawFiles(); $("text").focus(); });
    away.setAttribute("aria-label", `Leave out ${f.name}`);
    return el("li", "file", ...chip(f), away);
  }));
  show($("files"), files.length > 0);
}
$("attach").onclick = () => $("pick").click();
$("pick").onchange = async () => { await addFiles([...$("pick").files]); $("pick").value = ""; $("text").focus(); };
$("text").onpaste = e => { if (e.clipboardData.files.length) { e.preventDefault(); addFiles([...e.clipboardData.files]); } };
let over = 0; // how deep the mouse is inside while it carries files
const carries = e => page === "chat" && [...e.dataTransfer.types].includes("Files");
addEventListener("dragenter", e => { if (carries(e)) { over++; $("chat").classList.toggle("over", !!canChat()); } });
addEventListener("dragleave", e => { if (carries(e) && --over <= 0) { over = 0; $("chat").classList.remove("over"); } });
// also outside the chat: otherwise the browser would open the file in place of this page
addEventListener("dragover", e => { if ([...e.dataTransfer.types].includes("Files")) e.preventDefault(); });
addEventListener("drop", e => { if (!e.dataTransfer.files.length) return; e.preventDefault(); over = 0; $("chat").classList.remove("over"); if (page === "chat" && canChat()) addFiles([...e.dataTransfer.files]); });

/// A message as the engine wants it: texts as part of the message, pictures beside it if the model can see them.
function forModel(m) {
  if (m.role !== "user") return { role: "assistant", content: m.content, reasoning_content: m.reasoning_content };
  const all = m.files || [], sees = state && state.pictures, pictures = all.filter(f => isPicture(f) && sees);
  const texts = all.filter(f => !pictures.includes(f)).map(f => {
    if (f.kind === "picture") return `(A picture, ${f.name}, was here. You cannot see pictures.)`;
    let fence = "```";
    while (f.data.includes(fence)) fence += "`";
    return `File ${f.name}:\n${fence}\n${f.data.replace(/\s+$/, "")}\n${fence}`;
  });
  const text = [...texts, m.content].filter(x => x).join("\n\n");
  if (!pictures.length) return { role: "user", content: text };
  return { role: "user", content: [...pictures.map(f => ({ type: "image_url", image_url: { url: f.data } })), ...(text ? [{ type: "text", text }] : [])] };
}

// ---------------------------------------------------------------- drawing messages
/// **bold**, `code` and links in a line.
function inline(text) {
  const out = [];
  let at = 0;
  for (const m of text.matchAll(/`([^`]+)`|\*\*(.+?)\*\*|\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g)) {
    out.push(text.slice(at, m.index));
    if (m[1]) out.push(el("code", "", m[1])); else if (m[2]) out.push(el("strong", "", ...inline(m[2])));
    else { const a = el("a", "", m[3]); a.href = m[4]; a.target = "_blank"; a.rel = "noopener noreferrer"; out.push(a); }
    at = m.index + m[0].length;
  }
  out.push(text.slice(at));
  return out;
}
/// The common part of Markdown as elements: code, headings, lists, tables, paragraphs.
function markdown(text) {
  const out = [], lines = text.split("\n");
  const cells = l => l.trim().replace(/^\||\|$/g, "").split("|").map(c => c.trim());
  const row = (l, kind) => el("tr", "", ...cells(l).map(c => el(kind, "", ...inline(c))));
  for (let i = 0; i < lines.length; i++) {
    const l = lines[i];
    let m;
    if (m = l.match(/^\s*(```+|~~~+)/)) {
      const code = [];
      while (++i < lines.length && !lines[i].trim().startsWith(m[1])) code.push(lines[i]);
      out.push(el("pre", "", el("code", "", code.join("\n"))));
    } else if (m = l.match(/^#{1,6}\s+(.*)/)) out.push(el("h3", "", ...inline(m[1])));
    else if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)) continue;
    else if (/^\s*([-*+]|\d+[.)])\s+/.test(l)) {
      const list = el(/^\s*\d/.test(l) ? "ol" : "ul");
      if (list.tagName === "OL") list.start = parseInt(l, 10) || 1;
      for (; i < lines.length && /^\s*([-*+]|\d+[.)])\s+|^\s{2,}\S/.test(lines[i]); i++) {
        const t = lines[i].match(/^\s*(?:[-*+]|\d+[.)])\s+(.*)/);
        if (t) list.append(el("li", "", ...inline(t[1]))); else list.lastChild.append(" ", ...inline(lines[i].trim()));
      }
      i--;
      out.push(list);
    } else if (l.includes("|") && /^\s*\|?\s*:?-{2,}[-|:\s]*$/.test(lines[i + 1] || "")) {
      const body = el("tbody");
      out.push(el("table", "", el("thead", "", row(l, "th")), body));
      for (i += 2; i < lines.length && lines[i].includes("|"); i++) body.append(row(lines[i], "td"));
      i--;
    } else if (l.trim()) {
      const last = out[out.length - 1];
      if (i && lines[i - 1].trim() && last && last.tagName === "P") last.append(el("br"), ...inline(l)); else out.push(el("p", "", ...inline(l)));
    }
  }
  return out;
}
/// Boxes for one message; `m.box` holds them while an answer grows.
function drawSaid(m, now) {
  if (!m.box) {
    if (m.role === "user") {
      const given = (m.files || []).map(f => { if (!isPicture(f)) return el("span", "file", ...chip(f)); const i = el("img"); i.src = f.data; i.alt = f.name; return i; });
      m.box = el("div", "said user", given.length ? el("div", "given", ...given) : null, m.content ? el("div", "", m.content) : null);
      $("talk").append(m.box); return;
    }
    m.box = el("div", "said", el("details", "", el("summary"), el("div", "thoughts")), el("div", "text"), el("p", "embers", el("i"), el("i"), el("i"), el("span")), el("p", "numbers"));
    $("talk").append(m.box);
  }
  const [thoughts, text, embers, numbers] = m.box.children, shown = m.done ? m.content : m.content.slice(0, m.shown);
  show(thoughts, !!m.reasoning_content);
  thoughts.classList.toggle("now", !m.done && !m.content);
  put(thoughts.firstChild, m.thought ? `Thought for ${time(m.thought / 1000)}` : m.done ? "Thoughts" : "Thinking");
  if (thoughts.open || m.done) put(thoughts.lastChild, m.reasoning_content.trim());
  // what has not changed stays, so that text can be marked while more is written
  const blocks = markdown(shown);
  if (!m.done && blocks.length) glowing(blocks, m, now);
  blocks.forEach((b, i) => { const old = text.children[i]; if (!old) text.append(b); else if (!old.isEqualNode(b)) old.replaceWith(b); });
  while (text.children.length > blocks.length) text.lastChild.remove();
  if (m.error) text.append(el("p", "bad", m.error));
  show(embers, !m.done && !shown && !m.reasoning_content);
  put(embers.lastChild, state && state.doing === "reading" ? "Reading" : "");
  put(numbers, m.done ? m.numbers : shown && state && state.slots < 2 && state.speed > 0 ? `${speed(state.speed)} tokens/s` : "");
  show(numbers, !!numbers.textContent);
}
/// New words come in glowing and cool down to the colour of the text, with an ember behind the last one.
const COOL = 650; // ms
function glowing(blocks, m, now) {
  const nodes = [];
  for (const b of blocks) { const w = document.createTreeWalker(b, NodeFilter.SHOW_TEXT); while (w.nextNode()) nodes.push(w.currentNode); }
  const all = nodes.reduce((n, x) => n + x.length, 0), born = m.born;
  while (born.length && born[born.length - 1][0] > all) born.pop(); // a ** that has found its end shortens the text
  if (!born.length || born[born.length - 1][0] < all) born.push([all, now]);
  while (born.length > 1 && now - born[0][1] > COOL) m.cold = born.shift()[0];
  if (!still.matches) {
    let end = all;
    for (let i = nodes.length - 1; i >= 0 && end > m.cold; i--) {
      const node = nodes[i], from = end - node.length, parts = [];
      let cut = from;
      for (const [to, at] of [[m.cold, -1e9], ...born]) {
        if (to <= cut) continue;
        const piece = node.data.slice(cut - from, to - from), hot = Math.max(0, 1 - (now - at) / COOL);
        if (piece) {
          if (hot > 0) { const s = el("span", "", piece); s.style.color = `color-mix(in srgb, #ffb066 ${Math.round(100 * hot)}%, currentColor)`; s.style.opacity = Math.min(1, 1.6 * (1 - hot)).toFixed(2); parts.push(s); } else parts.push(piece);
        }
        cut = Math.max(cut, to);
        if (cut >= end) break;
      }
      if (parts.length) node.replaceWith(...parts);
      end = from;
    }
  }
  // behind the last word, inside its paragraph, list entry or code
  let last = blocks[blocks.length - 1];
  while (last.lastElementChild && /^(UL|OL|LI|PRE|CODE|TABLE|TBODY|TR|TD)$/.test(last.lastElementChild.tagName) && last.lastChild === last.lastElementChild) last = last.lastElementChild;
  last.append(el("i", "ember"));
}
/// While an answer is written the page follows it, until somebody scrolls up; at the end it follows again.
let follow = true, scrolled = 0;
const depth = () => document.documentElement.scrollHeight - innerHeight;
addEventListener("scroll", () => { if (page !== "chat") return; if (scrollY < scrolled - 4) follow = false; else if (scrollY > depth() - 40) follow = true; scrolled = scrollY; }, { passive: true });
function glide(dt) {
  const left = depth() - scrollY;
  if (!follow || !talk.length || left < 1) return;
  scrollTo(0, still.matches ? depth() : scrollY + Math.max(1, left * (1 - Math.exp(-dt / .12))));
  scrolled = scrollY;
}
/// One step of the answer that is being written: the text comes in lumps from the engine and is shown at an even pace.
function flow(now) {
  const m = growing;
  if (m && m.home !== chat) { // it goes on while another chat is looked at
    if (m.ended) { m.done = true; growing = null; saveChat(m.home); drawChatState(); }
    return;
  }
  if (!m || now - (m.at || 0) < (m.wait || 0)) return;
  const left = m.content.length - m.shown, step = Math.min(.2, (now - (m.at || now - 16)) / 1000);
  // not later than a third of a second behind the engine
  m.shown += still.matches ? left : Math.min(left, Math.ceil(left * (1 - Math.exp(-step / .15))));
  m.at = now;
  if (m.ended && m.shown >= m.content.length && (still.matches || !m.born.length || now - m.born[m.born.length - 1][1] > COOL)) { m.done = true; growing = null; saveChat(chat); drawChatState(); }
  if (!m.done && now - m.kept > 5000) { m.kept = now; saveChat(chat); } // in case the page is closed meanwhile
  drawSaid(m, now);
  m.wait = 4 * (performance.now() - now); // very long answers: draw less often rather than keep the browser busy
}
async function send(text, given) {
  if (!talk.length) $("talk").replaceChildren();
  talk.push({ role: "user", content: text, files: given });
  drawSaid(talk[talk.length - 1]);
  const a = { role: "assistant", content: "", reasoning_content: "", numbers: "", shown: 0, born: [], cold: 0, home: chat, kept: performance.now() }, stop = writing = new AbortController();
  const body = { stream: true, messages: talk.filter(m => m.content || m.files && m.files.length).map(forModel) };
  if ($("effort").value) body.reasoning_effort = $("effort").value;
  talk.push(a);
  if (growing) { growing.done = true; drawSaid(growing); }
  growing = a; follow = true;
  drawSaid(a, performance.now()); drawChatState(); saveChat(chat);
  let began = 0;
  try {
    const r = await fetch("/api/chat", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal: stop.signal });
    if (!r.ok) { const j = await r.json().catch(() => ({})); throw new Error(j.error && (j.error.message || j.error) || `The model did not answer (${r.status}).`); }
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let rest = "", ended = false;
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const l of lines) {
        if (!l.startsWith("data:")) continue;
        const d = l.slice(5).trim();
        if (d === "[DONE]") { ended = true; continue; }
        const j = JSON.parse(d);
        if (j.error) throw new Error(j.error.message || j.error);
        const c = j.choices && j.choices[0];
        if (c && c.delta) {
          if (c.delta.reasoning_content) { began = began || performance.now(); a.reasoning_content += c.delta.reasoning_content; }
          if (c.delta.content) { if (began && !a.thought) a.thought = performance.now() - began; a.content += c.delta.content; }
        }
        const t = j.timings;
        if (t && t.predicted_n) a.numbers = `read ${num(t.prompt_n)} tokens${t.prompt_n >= 20 ? ` at ${speed(t.prompt_per_second)} tokens/s` : ""}  ·  wrote ${num(t.predicted_n)} at ${speed(t.predicted_per_second)} tokens/s`;
      }
    }
    if (!ended) throw new Error("The answer ended early. The Status page says whether the model is still running.");
  } catch (e) {
    if (e.name === "AbortError") { a.numbers = a.numbers || "stopped"; a.shown = a.content.length; }
    else a.error = e instanceof TypeError ? "The answer ended early. The Status page says whether the model is still running." : e.message;
  }
  a.ended = true; // `flow` shows the rest and finishes it
  if (writing === stop) writing = null;
  drawChatState();
}
$("ask").onsubmit = e => {
  e.preventDefault();
  const text = $("text").value.trim(), given = files;
  if (!text && !given.length || writing || !canChat()) return;
  $("text").value = ""; files = []; drawFiles(); show($("attach-note"), false);
  send(text, given);
};
$("text").onkeydown = e => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("ask").requestSubmit(); } };
$("halt").onclick = () => { if (writing) writing.abort(); };

loadChats().then(() => {
  let last = null;
  try { last = localStorage.getItem("chat"); } catch (e) { /* no memory: a new chat */ }
  if (!talk.length && chats.some(x => x.id === last)) openChat(last);
});
