"use strict";
// The page of `pyroclast ui`. File names, logs and answers only ever become text (textContent), never HTML.
const $ = id => document.getElementById(id);
const el = (tag, cls, ...kids) => { const e = document.createElement(tag); if (cls) e.className = cls; e.append(...kids.filter(k => k != null)); return e; };
const put = (e, text) => { if (e.textContent !== text) e.textContent = text; };
const show = (e, on) => { e.hidden = !on; };
const button = (text, cls, go) => { const b = el("button", cls, text); b.type = "button"; b.onclick = go; return b; };
const num = n => Math.round(n).toLocaleString("en-US");
const speed = n => n >= 100 ? num(n) : n.toFixed(1);
const time = s => s < 60 ? `${s < 10 ? s.toFixed(1) : Math.round(s)} s` : `${Math.floor(s / 60)} min ${Math.floor(s % 60)} s`;
const gib = b => b / 2 ** 30;
const size = b => gib(b) >= 1 ? `${gib(b).toFixed(1)} GiB` : `${Math.max(1, Math.round(b / 2 ** 20))} MiB`;

const MONO = getComputedStyle(document.documentElement).getPropertyValue("--mono"), still = matchMedia("(prefers-reduced-motion: reduce)");
let state = null, models = [], scanning = false, folders = [], options = null;

// ---------------------------------------------------------------- questions to the program
async function get(path) { const r = await fetch(path); if (!r.ok) throw new Error(await r.text()); return r.json(); }
async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || `It did not work (${r.status}).`);
  return j;
}
function complain(text) { put($("message").firstElementChild, text); show($("message"), !!text); }
$("message").lastElementChild.onclick = () => complain("");
const GONE = "Pyroclast's page program does not answer. Was its window closed? Start it again with: pyroclast ui";
/// Runs what a button does: the button waits, an error is shown at the top.
async function act(b, go) {
  if (b) b.disabled = true;
  complain("");
  try { await go(); } catch (e) { complain(e instanceof TypeError ? GONE : e.message); window.scrollTo(0, 0); }
  if (b) b.disabled = false;
  await look();
}

// ---------------------------------------------------------------- pages
const PAGES = ["status", "chat", "models", "get", "settings", "setup"];
let page = "";
function turn() {
  const want = location.hash.slice(1);
  page = PAGES.includes(want) ? want : "status";
  for (const p of PAGES) show($(p), p === page);
  for (const a of document.querySelectorAll("nav a")) { if (a.hash === "#" + page) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
  show($("strip"), page !== "status");
  window.scrollTo(0, 0);
  if (page === "models") loadModels();
  if (page === "get") loadModels().then(loadShop).then(watchJobs);
  if (page === "settings") loadModels().then(drawSettings);
  if (page === "setup") { check(); drawLink(); loadModels().then(loadShop).then(watchJobs); }
  draw();
}
addEventListener("hashchange", turn);

// ---------------------------------------------------------------- status
/// Block digits: 3 x 5.
const DIGITS = { 0: "███ █ █ █ █ █ █ ███", 1: " █  ██   █   █  ███", 2: "███   █ ███ █   ███", 3: "███   █ ███   █ ███", 4: "█ █ █ █ ███   █   █", 5: "███ █   ███   █ ███", 6: "███ █   ███ █ █ ███", 7: "███   █   █   █   █", 8: "███ █ █ ███ █ █ ███", 9: "███ █ █ ███   █ ███" };
function big(at, n, old) {
  at.to = n; at.old = old;
  if (at.now == null || !n) at.now = n; // the first number is there at once, later ones glide
}
function drawBig(at) {
  const text = at.now > 0 ? num(at.now) : "", key = text + at.old;
  if (at.dataset.key === key) return;
  at.dataset.key = key;
  if (!text) return at.replaceChildren("nothing yet");
  let d = "", x = 0;
  for (const c of text) {
    if (c === ",") { d += `M${x} 4h1v1h-.5v.7h-.5z`; x += 2; continue; }
    for (let i = 0; i < 19; i++) if (DIGITS[c][i] === "█") d += `M${x + i % 4} ${i >> 2}h1.02v1.02h-1.02z`;
    x += 4;
  }
  let s = at.querySelector("svg");
  if (!s) {
    s = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    s.append(document.createElementNS(s.namespaceURI, "path")); s.setAttribute("role", "img");
    at.replaceChildren(s, "tokens/s");
  }
  s.setAttribute("viewBox", `0 0 ${x - 1} 5.7`); s.setAttribute("aria-label", text); s.setAttribute("class", at.old ? "old" : "");
  s.firstChild.setAttribute("d", d);
}
const running = () => state && (state.engine === "ready" || state.engine === "loading");
const foreign = () => running() && !state.own;
const modelOf = s => models.find(m => s.id ? m.id === s.id : m.name === s.name);
const plain = m => m.quant ? `${m.title}, ${m.quant}` : m.title;
/// With its folder if there are two of that name.
const title = m => models.some(x => x !== m && plain(x) === plain(m)) ? `${plain(m)} (${m.where.split(/[\\/]/).pop()})` : plain(m);
const nameNow = () => { const m = modelOf(state); return m ? (state.id ? title(m) : plain(m)) : state.name; };
const isIt = m => running() && (state.id ? m.id === state.id : m.name === state.name);

/// The speed to show for reading: of the last long prompt, or else of the last one.
const readSpeed = l => l.read_speed > 0 ? l.read_speed : l.read && l.read[2] > 0 ? l.read[0] / l.read[2] : 0;
const WORDS = { none: "Nothing is running", loading: "Loading", ready: "Ready", crashed: "It has stopped with an error" };

const count = n => n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : n >= 1e4 ? `${Math.round(n / 1e3)}K` : num(n);
const span = s => s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.floor(s % 3600 / 60)} min` : time(s);
/// Shows a list and keeps the elements that are there already, so that they glide to their new values. Each entry begins with its name.
function keep(at, list, make, fill) {
  const have = new Map([...at.children].map(c => [c.dataset.key, c]));
  const out = list.map(x => { let e = have.get(x[0]); if (!e) { e = make(x); e.dataset.key = x[0]; } fill(e, x); return e; });
  if (out.length !== at.children.length || out.some((e, i) => e !== at.children[i])) at.replaceChildren(...out);
}
const bar = () => el("div", "bar", el("i"));
function fillBar(b, part, cls) { b.className = "bar " + (cls || ""); b.firstChild.style.width = `${Math.max(0, Math.min(100, 100 * part))}%`; }
/// Lines with a bar: [name, part, text, class]. Without a number there is no line.
function meters(at, list) {
  keep(at, list.filter(x => x && x[1] != null && !isNaN(x[1])), x => el("div", "", el("dt", "", x[0]), el("dd", "", bar()), el("dd")), (e, x) => { fillBar(e.children[1].firstChild, x[1], x[3]); put(e.children[2], x[2]); });
}

/// The last minute as two curves that move on by themselves, reading and writing, each with a scale of its own. They run a little late, so
/// that the next number is always there before it is needed. How fast a prompt was read is only known when that is done: until then a low
/// mark says that it is being read, then the curve grows out of it.
const PASTS = [
  { id: "read-past", at: 2, step: 500, line: "#4fa3e0", fill: ["rgb(79 163 224 / .5)", "rgb(63 143 208 / .1)"], mark: "#2f6590", what: "reading" },
  { id: "write-past", at: 3, step: 50, line: "#ffa04d", fill: ["rgb(255 160 77 / .55)", "rgb(217 88 28 / .12)"], what: "writing" }];
let pointed = null, offset = null; // where the mouse is, from 0 to 1, in both; the program's clock minus ours
function drawPast(o, now) {
  const c = $(o.id), W = c.clientWidth, H = c.clientHeight, k = devicePixelRatio || 1;
  if (!W || !state || offset == null) return;
  if (c.width !== Math.round(W * k) || c.height !== Math.round(H * k)) { c.width = Math.round(W * k); c.height = Math.round(H * k); }
  const g = c.getContext("2d"), right = W - 50, top = 8, low = H - 5, end = now + offset - 1.6, past = state.past;
  // numbers that came later grow to their height, all others are there at once
  const seen = o.seen || new Map(); o.seen = new Map();
  for (const p of past) { const to = p[o.at] || 0, had = seen.get(p[0]); o.seen.set(p[0], had == null || still.matches ? to : had + (to - had) * .13); }
  const v = p => o.seen.get(p[0]), peak = Math.max(0, ...past.map(p => p[o.at] || 0));
  if (!o.scale || peak > o.scale || peak < o.scale - 1.3 * o.step) o.scale = Math.max(o.step, Math.ceil(peak / o.step) * o.step); // some slack, or it would go up and down
  o.most = o.most ? o.most + (o.scale - o.most) * (still.matches ? 1 : .08) : o.scale;
  const x = t => right - (end - t) / 60 * right, y = n => low - (low - top) * n / o.most;
  g.setTransform(k, 0, 0, k, 0, 0); g.clearRect(0, 0, W, H);
  g.font = "12px " + MONO; g.fillStyle = "#a89488"; g.strokeStyle = "#4a382e"; g.lineWidth = 1;
  for (const n of [o.scale, o.scale / 2, 0]) { const h = Math.round(y(n)) + .5; if (h < 0) continue; g.beginPath(); g.moveTo(0, h); g.lineTo(right, h); g.stroke(); g.fillText(num(n), right + 8, h + 4); }
  g.save(); g.beginPath(); g.rect(0, 0, right, H); g.clip();
  if (o.mark) { g.fillStyle = o.mark; past.forEach((p, i) => { if (p[1]) { const a = x(p[0]), b = x(past[i + 1] ? past[i + 1][0] : p[0] + .4); g.fillRect(a, low - 5, b - a + .5, 5); } }); }
  // a smooth curve through every number that never goes above or below them
  const dots = past.map(p => [x(p[0]), y(v(p))]);
  if (dots.length > 1) {
    const line = new Path2D();
    const steep = i => (dots[i + 1][1] - dots[i][1]) / Math.max(.01, dots[i + 1][0] - dots[i][0]);
    const lean = dots.map((d, i) => { if (!i || i === dots.length - 1) return 0; const a = steep(i - 1), b = steep(i); return a * b <= 0 ? 0 : 2 * a * b / (a + b); });
    line.moveTo(...dots[0]);
    for (let i = 1; i < dots.length; i++) {
      const [ax, ay] = dots[i - 1], [bx, by] = dots[i], w = (bx - ax) / 3;
      line.bezierCurveTo(ax + w, ay + lean[i - 1] * w, bx - w, by - lean[i] * w, bx, by);
    }
    const area = new Path2D(line), last = dots[dots.length - 1];
    area.lineTo(last[0], low); area.lineTo(dots[0][0], low);
    const fill = g.createLinearGradient(0, top, 0, low);
    fill.addColorStop(0, o.fill[0]); fill.addColorStop(1, o.fill[1]);
    g.fillStyle = fill; g.fill(area);
    // the line only where there is something
    g.beginPath(); g.rect(0, 0, right, low - 1); g.clip();
    g.strokeStyle = o.line; g.lineWidth = 2; g.stroke(line);
  }
  g.restore();
  const note = $(o.id + "-note");
  if (pointed == null || !past.length) { put(note, ""); return; }
  const t = end - 60 * (1 - Math.min(1, pointed * W / right)), p = past.reduce((a, b) => Math.abs(b[0] - t) < Math.abs(a[0] - t) ? b : a), near = Math.abs(p[0] - t) < 2.5;
  g.strokeStyle = "#a89488"; g.lineWidth = 1; g.beginPath(); g.moveTo(x(t), top); g.lineTo(x(t), low); g.stroke();
  if (near && p[o.at] > 0) { g.fillStyle = "#fff4ec"; g.beginPath(); g.arc(x(p[0]), y(v(p)), 4, 0, 7); g.fill(); }
  put(note, `${Math.max(0, Math.round(end - t))} s ago: ${near && p[o.at] > 0 ? `${speed(p[o.at])} tokens/s` : near && p[o.at] == null ? o.what : `not ${o.what}`}`);
}
for (const o of PASTS) {
  $(o.id).onmousemove = e => { const r = $(o.id).getBoundingClientRect(); pointed = (e.clientX - r.left) / r.width; };
  $(o.id).onmouseleave = () => { pointed = null; };
}

/// A lane for every agent: what it is doing, how fast it gets its words, how long its chat is.
function drawAgents(s) {
  const most = Math.max(40, ...s.agents.map(a => a.speed)), busy = s.agents.filter(a => a.state !== "idle").length;
  keep($("agents"), s.agents.map(a => [`${a.slot}`, a]), () => el("div", "", el("span"), el("span", "doing"), bar(), el("span", "fast"), el("span", "more dim")), (e, [, a]) => {
    const part = a.read / Math.max(1, a.prompt), [name, doing, much, fast, more] = e.children;
    const [what, long, right, say] = a.state === "writing" ? ["writing", a.speed / most, `${speed(a.speed)} tok/s`, `${count(a.written)} written, chat of ${count(a.prompt + a.written)}`]
      : a.state === "reading" ? ["reading", part, `${Math.round(100 * part)}%`, `${count(a.read)} of ${count(a.prompt)} tokens`]
      : a.state === "waiting" ? ["paused", 0, "", "waits in RAM for room on the card"] : ["free", 0, "", a.written ? `last answer ${count(a.written)} tokens` : "no agent yet"];
    e.className = "agent " + a.state;
    put(name, `Agent ${a.slot + 1}`); put(doing, what); fillBar(much, long); put(fast, right); put(more, say);
  });
  put($("queue"), `${busy} of ${s.slots} at work${s.speed > 0 ? ` · ${speed(s.speed)} tokens/s in all` : ""}${s.queued ? ` · ${s.queued} in line` : ""}`);
}
/// Everything below the speeds: agents, graphs, what limits, the PC, the model and the graphics memory.
function drawDetails(s) {
  const live = s.engine === "ready", p = s.pc, busy = s.doing !== "idle";
  show($("agents-panel"), live && s.slots > 1);
  if (live && s.slots > 1) drawAgents(s);
  show($("pasts"), live);
  // while it loads, the panel at the top says all there is
  show($("verdict"), live && !!s.verdict);
  if (live && s.verdict) {
    const [how, title, why] = s.verdict, [head, first, second] = $("verdict").children;
    if ($("verdict").dataset.key !== title) { $("verdict").dataset.key = title; if (!still.matches) for (const x of [first, second]) x.animate([{ opacity: 0 }, { opacity: 1 }], 400); }
    $("verdict").className = "panel " + how;
    put(head, live && busy ? "What limits the speed right now" : "Status");
    put(first.firstChild, `${{ good: "✓", bad: "!", warn: "▲" }[how] || "→"} ${title}`);
    put(second, why);
  }
  meters($("pc"), [
    ["Graphics card", p.load == null ? null : p.load / 100, `${p.load}%${p.clock ? `  ${num(p.clock)} MHz` : ""}`],
    ["Power", p.power == null ? null : p.power / 400, `${p.power} W`],
    ["Hottest spot", p.hot == null ? null : p.hot / 110, `${p.hot} °C of 110`, p.hot >= 105 ? "bad" : p.hot >= 95 ? "hot" : ""],
    ["Processor", p.cpu == null ? null : p.cpu / 100, `${Math.round(p.cpu)}%${p.own_cpu == null ? "" : `, engine ${Math.round(p.own_cpu)}%`}`],
    s.ram && ["RAM", s.ram[0] / s.ram[1], `${Math.round(gib(s.ram[1] - s.ram[0]))} of ${Math.round(gib(s.ram[1]))} GiB free`]]);
  show($("pc-panel"), $("pc").children.length > 0);
  const dash = "not known yet";
  show($("use-panel"), live);
  if (live) meters($("use"), [
    s.experts ? ["Experts used", s.hit || 0, s.hit == null ? dash : `${Math.round(100 * s.hit)}% on the card`, s.hit != null && s.hit < .8 ? "hot" : ""] : ["On the card", 1, "the whole model"],
    s.experts && ["Experts there", s.fit / s.experts, `${num(s.fit)} of ${num(s.experts)}`],
    ["Per step", (s.step || 0) / 4, s.step == null ? dash : `${s.step.toFixed(1)} tokens`],
    ["Remembered", s.kept || 0, s.kept == null ? dash : `${Math.round(100 * s.kept)}% of prompts`],
    s.ctx && ["Last chat", (s.chat || 0) / s.ctx, `${count(s.chat || 0)} of ${Math.round(s.ctx / 1024)}K`]]);
  const v = s.vram;
  show($("vram-panel"), !!v);
  if (v) {
    const parts = [["model", "model", v.model], ["experts", s.experts ? "experts and chat" : v.model ? "chat" : "Pyroclast", v.own - v.model], ["other", v.own > 0 ? "other programs" : "in use", v.other], ["free", "free", v.free]];
    keep($("vram"), parts, x => el("i", "part-" + x[0]), (e, x) => { e.style.flexGrow = x[2]; show(e, x[2] >= .05); });
    keep($("vram-parts"), parts.filter(x => x[2] >= .05), x => el("li", "", el("i", "part-" + x[0]), el("span"), el("span", "dim")), (e, x) => { put(e.children[1], x[1]); put(e.children[2], `  ${x[2].toFixed(1)} GiB`); });
    put($("vram-note"), `${Math.round(v.all)} GiB`);
  }
  show($("facts-panel"), s.facts.length > 0);
  if ($("facts").dataset.key !== s.facts.join()) { $("facts").dataset.key = s.facts.join(); $("facts").replaceChildren(...s.facts.map(f => el("li", "", f))); }
}
function draw() {
  if (!state) return;
  const s = state, l = s.last, writing = s.doing === "writing", reading = s.doing === "reading";
  for (const x of document.querySelectorAll(".state .lamp, #strip .lamp")) x.className = `lamp ${s.engine}${s.doing === "idle" ? "" : " busy"}`;
  put($("version"), `Pyroclast ${s.version}`);
  document.title = s.engine === "ready" ? (writing ? `${speed(s.speed)} tokens/s - Pyroclast` : "Pyroclast") : s.engine === "none" ? "Pyroclast" : `${WORDS[s.engine]} - Pyroclast`;
  if (page !== "status") {
    put($("strip-name"), s.engine === "none" ? WORDS.none : `${nameNow()}${s.engine === "ready" ? "" : s.engine === "loading" ? ", loading" : ", stopped with an error"}`);
    put($("strip-read"), readSpeed(l) ? `read ${speed(readSpeed(l))}` : "");
    put($("strip-write"), writing && s.speed ? `writing ${speed(s.speed)} tokens/s` : l.write ? `write ${speed(l.write[1])} tokens/s` : "");
    if (page === "chat") drawChatState();
    if (page === "settings") drawSave();
    if (page === "models") drawList();
    return;
  }
  put($("state-word"), s.engine === "ready" && s.doing !== "idle" ? (writing ? "Writing" : "Reading") : WORDS[s.engine]);
  put($("state-time"), s.engine === "loading" && s.since != null ? `${s.stage || "Starting"}, ${time(s.since)}` : s.engine === "ready" && s.doing === "writing" ? `${num(s.tokens)} tokens in ${time(s.busy || 0)}` : s.engine === "ready" && s.doing === "reading" ? `the prompt, for ${time(s.busy || 0)}` : s.engine === "ready" && s.up != null ? `running for ${span(s.up)}${s.answers == null ? "" : `, ${num(s.answers)} answer${s.answers === 1 ? "" : "s"}`}` : "");
  const mine = modelOf(s), about = s.engine === "ready" ? [mine && mine.bits ? `${mine.bits}-bit` : null, s.ctx ? `${Math.round(s.ctx / 1024)}K tokens of chat` : null, s.pictures ? "reads pictures" : null, s.slots < 2 && s.active > 1 ? `${s.active - 1} more waiting` : null].filter(x => x) : [];
  put($("model-about"), about.join(" · ")); show($("model-about"), about.length > 0);
  put($("model-name"), s.engine === "none" ? (s.name ? "" : "Choose a model to start.") : nameNow());
  put($("model-note"), foreign() ? "It was started in another way, so it cannot be stopped here." : s.engine === "none" && s.name ? `Last time: ${nameNow()}` : s.note || "");
  show($("model-name"), !!$("model-name").textContent);
  show($("model-note"), !!$("model-note").textContent);
  show($("loading"), s.engine === "loading");
  show($("why"), s.engine === "crashed"); put($("why"), s.why);
  show($("log"), s.engine === "crashed" && s.log.length > 0); put($("log"), s.log.join("\n"));
  const last = modelOf(s), can = !running() && last && last.ok;
  show($("again"), !!can);
  if (can) put($("again"), s.engine === "crashed" ? "Try again" : "Start it");
  show($("again").parentElement, !foreign());
  $("again").onclick = () => act($("again"), () => post("/api/start", { id: last.id }));
  show($("stop"), s.own); show($("choose"), !foreign()); show($("away"), s.engine === "crashed");
  put($("choose"), running() || can ? "Choose another model" : "Choose a model");

  big($("read-big"), readSpeed(l), !reading);
  put($("read-text"), reading ? "Reading a prompt now." : l.read ? `Last prompt: ${num(l.read[0])} new tokens${l.read[1] > l.read[0] ? ` of ${num(l.read[1])}` : ""}${l.read[2] > 0 ? ` in ${time(l.read[2])}` : ""}${s.slots > 1 && l.read[0] >= 1000 && l.read[0] / l.read[2] < readSpeed(l) * .8 ? ", between the words of others" : ""}` : "");
  const now = writing && s.speed > 0;
  big($("write-big"), now ? s.speed : l.write ? l.write[1] : 0, !now);
  put($("write-text"), writing ? `Now: ${num(s.tokens)} tokens` : l.write ? `Last answer: ${num(l.write[0])} tokens` : "");

  drawDetails(s);
  show($("connect"), s.engine === "ready");
  put($("address"), `http://127.0.0.1:${s.port}/v1`);
}
$("stop").onclick = () => act($("stop"), () => post("/api/stop"));
$("away").onclick = () => act($("away"), () => post("/api/stop"));

let looking = false, lost = 0;
async function look() {
  if (looking) return;
  looking = true;
  try {
    state = await get("/api/state");
    const o = state.clock - performance.now() / 1000;
    offset = offset == null || Math.abs(o - offset) > 1 ? o : offset + (o - offset) * .1;
    if (lost > 1) complain("");
    lost = 0;
    draw();
  } catch (e) { if (++lost === 2) complain(GONE); }
  looking = false;
}

// ---------------------------------------------------------------- models
let waiting = 0;
async function loadModels() {
  clearTimeout(waiting);
  try { const m = await get("/api/models"); models = m.models; folders = m.folders; scanning = m.busy; } catch (e) { return; }
  drawFolders();
  draw();
  drawShop(); drawJobs(); drawSteps(); // in get.js: they show which models are there
  if (scanning) waiting = setTimeout(async () => { await loadModels(); if (page === "settings" && !scanning) drawSettings(); }, 700);
}
let drawn = "";
/// Only when something has changed, so that the keyboard's place in the list stays.
function drawList() {
  const key = JSON.stringify([models, scanning, state && [state.engine, state.own, state.id, state.name]]);
  if (key === drawn) return;
  drawn = key;
  const fine = models.filter(m => m.ok).length;
  put($("scan-text"), scanning ? "Looking for models ..." : models.length ? `${fine} of ${models.length} can run` : "");
  const out = [];
  let group = "";
  for (const m of models) {
    if (m.group !== group) out.push(el("h3", "", group = m.group));
    const facts = [m.quant || "unknown quantization", m.bits ? `${m.bits}-bit` : null, size(m.bytes), m.ok && m.pictures ? "sees pictures" : null, m.wrote ? `last wrote ${speed(m.wrote)} tokens/s` : null].filter(x => x);
    const say = m.ok ? (m.fit === "good" ? null : fitLine(m.fit, m.say)) : el("p", "off", m.why);
    const left = el("div", "", el("h4", "", m.title), el("p", "facts", facts.join("  ·  ")), say, m.detail ? el("p", "where", m.detail) : null, el("p", "where", m.where));
    const right = el("div", "do");
    if (m.ok && isIt(m)) {
      right.append(el("span", "dim", state.engine === "ready" ? "Running" : "Loading"));
      if (state.own) right.append(button("Stop", "", e => act(e.target, () => post("/api/stop"))));
    } else if (m.ok && !foreign()) right.append(button(running() ? "Switch to it" : "Start", "main", e => act(e.target, async () => { await post("/api/start", { id: m.id }); location.hash = "#status"; })));
    if (m.ok && m.who !== "-") right.append(button("Settings", "", () => { which = m.id; location.hash = "#settings"; }));
    out.push(el("div", m.ok ? "item" : "item no", left, right));
  }
  if (foreign()) out.unshift(el("p", "dim", "A model is running that was started in another way. Stop it there before you start one here."));
  if (!models.length && !scanning) out.push(el("p", "", "No models were found. Pyroclast looks for .gguf files in the folders below."));
  $("list").replaceChildren(...out);
}
function drawFolders() {
  $("folders").replaceChildren(...folders.map(f => el("li", "", f.path, f.there ? "" : " (not there)", f.picked ? " " : "", f.picked ? button("Remove", "small", e => act(e.target, async () => { await post("/api/folder", { path: "" }); await loadModels(); })) : "")));
  if (!folders.length) $("folders").replaceChildren(el("li", "dim", "There is no folder called models beside Pyroclast."));
}
$("rescan").onclick = () => act($("rescan"), async () => { await post("/api/scan"); await loadModels(); });
$("folder").onsubmit = e => { e.preventDefault(); if ($("path").value.trim()) act(e.submitter, async () => { await post("/api/folder", { path: $("path").value }); $("path").value = ""; await loadModels(); }); };

// ---------------------------------------------------------------- settings
let which = "", values = {}, before = "{}";
const chosen = () => models.find(m => m.id === which);
async function drawSettings() {
  try { options = options || await get("/api/options"); } catch (e) { return; }
  const can = models.filter(m => m.ok);
  if (!chosen() || !chosen().ok) which = (can.find(isIt) || can.find(m => state && m.id === state.id) || can[0] || { id: "" }).id;
  $("which").replaceChildren(...can.map(m => { const o = el("option", "", title(m)); o.value = m.id; o.selected = m.id === which; return o; }));
  show($("which").parentElement, can.length > 0);
  const m = chosen();
  const mine = m ? options.filter(o => o.who.includes(m.who)) : [];
  values = {};
  for (const o of mine) values[o.name] = m.chosen[o.name] || "";
  before = JSON.stringify(values);
  put($("set-text"), !m ? (scanning ? "Looking for models ..." : "There is no model yet that can run.") : mine.length ? "" : "There are no settings for this model yet: Pyroclast chooses everything itself.");
  show($("save-row"), mine.length > 0);
  $("options").replaceChildren(...mine.map(o => {
    const s = el("select"), label = el("label", "", o.label), list = o.values.slice();
    // a value from the terminal or by hand that is not in the list
    if (values[o.name] && !list.some(v => v[0] === values[o.name])) list.push([values[o.name], values[o.name]]);
    s.id = "option-" + o.name; label.htmlFor = s.id;
    s.append(...list.map(v => { const x = el("option", "", v[1]); x.value = v[0]; return x; }));
    s.value = values[o.name];
    const mark = () => s.classList.toggle("set", s.value !== "");
    s.onchange = () => { values[o.name] = s.value; mark(); put($("saved"), ""); drawSave(); };
    mark();
    return el("div", "option", label, s, el("p", "", o.what));
  }));
  put($("saved"), "");
  drawSave();
}
function drawSave() {
  const m = chosen(), changed = JSON.stringify(values) !== before, live = m && state && state.own && isIt(m);
  put($("save"), live ? "Save and start again with them" : "Save");
  $("save").disabled = !changed;
  $("reset").disabled = Object.values(values).every(v => !v);
  if (changed) put($("saved"), live ? "The model has to load again for that." : "");
}
$("which").onchange = () => { which = $("which").value; drawSettings(); };
$("reset").onclick = () => { for (const s of document.querySelectorAll("#options select")) if (s.value) { s.value = ""; s.onchange(); } };
$("save").onclick = () => act($("save"), async () => {
  const live = state.own && isIt(chosen());
  await post("/api/settings", { id: which, values, restart: live });
  await loadModels();
  await drawSettings();
  if (live) location.hash = "#status"; else put($("saved"), isIt(chosen()) ? "Saved. They apply the next time the model starts." : "Saved.");
});

// ---------------------------------------------------------------- setup check
async function check() {
  const MARK = { ok: "✓ OK", look: "! Note", problem: "✕ Problem" };
  try {
    const all = await get("/api/checks");
    checked = all; drawSteps();
    $("checks").replaceChildren(...all.map(c => el("li", c.state, el("span", "mark", MARK[c.state]), el("strong", "", c.name), el("div", "", el("p", "", c.found), c.todo ? el("p", "dim", c.todo) : null))));
    return all;
  } catch (e) { complain(GONE); }
}
/// The check takes only a moment, and mostly the same comes out again. So it is shown long enough to be seen, and says when it was.
$("recheck").onclick = () => act($("recheck"), async () => {
  put($("recheck"), "Checking ..."); put($("check-text"), ""); $("checks").classList.add("busy");
  const [all] = await Promise.all([check(), drawLink(), new Promise(r => setTimeout(r, 700))]);
  put($("recheck"), "Check again"); $("checks").classList.remove("busy");
  if (!all) return;
  const n = s => all.filter(c => c.state === s).length, some = [[n("problem"), "problem"], [n("look"), "note"]].filter(x => x[0]).map(x => `${x[0]} ${x[1]}${x[0] === 1 ? "" : "s"}`).join(" and ");
  put($("check-text"), `Checked at ${new Date().toLocaleTimeString()}: ${some || "everything is OK"}`);
});

// ---------------------------------------------------------------- opencode
let linkWait = 0;
async function drawLink() {
  clearTimeout(linkWait);
  let l;
  try { l = await get("/api/opencode"); } catch (e) { return; }
  const list = l.models || [], ours = list.filter(m => !m.by).length, theirs = list.length - ours;
  const many = n => `${n} model${n === 1 ? "" : "s"}`;
  put($("link-state"), !l.found ? "Not found on this PC" : l.busy ? "Looking for models ..." : l.on ? `Connected: ${many(ours)} in opencode's list` : "Not connected");
  $("link-top").classList.toggle("on", !!l.on);
  put($("link-text"), !l.found ? "If you install opencode, Pyroclast can put your models into its list."
    : l.on ? `They are under "Pyroclast (local)", new downloads too. Start a model here before you pick it there.`
    : "Puts your models into opencode's list, with the right chat length, and keeps it up to date. Only Pyroclast's own section of opencode's settings changes, and a copy is saved first.");
  put($("link-trouble"), l.trouble || ""); show($("link-trouble"), !!l.trouble);
  // one box for each family, one line for each model
  const boxes = [...new Set(list.map(m => m.family))].map(f => el("div", "family", el("h3", "", f), el("ul", "", ...list.filter(m => m.family === f).map(m =>
    el("li", m.by ? "theirs" : "", el("span", "", m.short), el("span", "dim", m.by ? "added by you" : m.ctx ? `${num(m.ctx)} tokens` : "not started yet"))))));
  $("link-models").replaceChildren(...(!l.found ? [] : boxes.length || l.busy ? boxes : [el("p", "dim", "There is no model yet that can run.")]));
  const s = $("link-switch");
  show(s, l.found && (l.on || !l.trouble)); put(s, l.on ? "Disconnect" : "Connect opencode"); s.className = l.on ? "" : "main";
  s.onclick = () => act(s, async () => { await post("/api/opencode", { on: !l.on }); await drawLink(); });
  const notes = !l.found ? [] : [list.some(m => !m.by && !m.ctx) ? "How long a chat can get is entered when a model runs for the first time." : "", theirs ? `${many(theirs)} you added to opencode yourself: left as they are.` : "", l.on && l.copy ? `Copy of the old settings: ${l.copy}` : ""].filter(x => x);
  put($("link-note"), notes.join(" ")); show($("link-note"), notes.length > 0);
  show($("link-more"), !!l.text && !l.on || !!l.trouble && !!l.text);
  put($("link-json"), l.text || ""); put($("link-file"), l.file ? `Belongs in ${l.file}` : "");
  if (l.busy && page === "setup") linkWait = setTimeout(drawLink, 1000);
}
$("link-copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("link-json").textContent); put($("link-copy"), "Copied"); } catch (e) { getSelection().selectAllChildren($("link-json")); put($("link-copy"), "Press Ctrl+C"); }
  setTimeout(() => put($("link-copy"), "Copy"), 2000);
};

// ---------------------------------------------------------------- the banner: a field of experts
// The harder the graphics card works, the more of them glow. While a prompt is read a wave runs through them, while Pyroclast writes
// sparks fly, the more the faster it writes. At rest it flickers slowly, with a spark now and then.
const field = $("field");
const FIRE = [[.56, 46, 35, 29], [.69, 138, 59, 22], [.84, 217, 88, 28], [1, 255, 160, 77], [1.5, 255, 244, 236]]; // heat and colour
// Whatever moves has a clock of its own that only runs on, now faster, now slower. Time since the start times a speed would jump whenever the
// speed changes, and the more the longer the page is open.
let dots = [], wide = 1, heat = { load: 0, wave: 0, sparks: 0 }, wave = 0, shine = -20, haste = 20, at = 0;
function lay() {
  const w = field.clientWidth, h = field.clientHeight, k = devicePixelRatio || 1;
  field.width = w * k; field.height = h * k;
  const from = document.querySelector(".logo").getBoundingClientRect().right - field.getBoundingClientRect().left + 24;
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  dots = []; wide = Math.max(1, w - from);
  for (let y = 6; y < h; y += 13) for (let x = from; x < w - 4; x += 13) dots.push({ x, y, u: (x - from) / wide, noise: (random() + random() + random() - 1.5) * .32, pace: .6 + random() * 1.6, phase: random() * 6.3, hot: 0, spark: 0 });
}
function colour(v) {
  if (v <= FIRE[0][0]) return "rgb(46 35 29)";
  for (let i = 1; i < FIRE.length; i++) if (v < FIRE[i][0] || i === FIRE.length - 1) {
    const a = FIRE[i - 1], b = FIRE[i], p = Math.min(1, (v - a[0]) / (b[0] - a[0]));
    return `rgb(${a[1] + (b[1] - a[1]) * p | 0} ${a[2] + (b[2] - a[2]) * p | 0} ${a[3] + (b[3] - a[3]) * p | 0})`;
  }
}
function glow(dt) {
  const s = state, c = field.getContext("2d"), k = devicePixelRatio || 1, soft = 1 - Math.exp(-dt / 1.2);
  const doing = !s ? "" : s.engine === "loading" ? "loading" : s.engine === "ready" ? s.doing : "";
  const to = { load: s && s.pc.load != null ? s.pc.load / 100 : doing === "writing" || doing === "reading" ? .7 : 0, wave: doing === "reading" || doing === "loading" ? 1 : 0, sparks: doing === "writing" ? Math.min(30, 6 + s.speed / 12) : 2.5 };
  if (still.matches) to.wave = to.sparks = 0; // a still picture that only follows the load
  for (const x in heat) heat[x] += (to[x] - heat[x]) * soft;
  // each spark is a dot that flares up and cools down
  for (let n = heat.sparks * dt; n > 0 && dots.length; n--) if (Math.random() < n) dots[Math.random() * dots.length | 0].hot = 1;
  if (!still.matches) wave = (wave + dt * (doing === "loading" ? .3 : .45)) % 1.5;
  c.setTransform(k, 0, 0, k, 0, 0);
  c.clearRect(0, 0, field.width, field.height);
  for (const d of dots) {
    d.hot *= Math.exp(-dt / .5); d.spark += (d.hot - d.spark) * (1 - Math.exp(-dt / .09));
    if (!still.matches) d.phase = (d.phase + dt * d.pace * (1 + heat.load)) % (2 * Math.PI);
    const near = (d.u + d.y / 400 - wave + .25) / .11;
    const v = d.u * .62 + d.y / field.clientHeight * .2 + d.noise - .08 + heat.load * .32 + Math.sin(d.phase) * (.1 + .03 * heat.load) + heat.wave * .6 * Math.exp(-near * near) + d.spark * .8;
    c.fillStyle = colour(v);
    c.beginPath(); c.arc(d.x, d.y, 3.2 + .9 * Math.min(1, d.spark), 0, 7); c.fill();
  }
}
addEventListener("resize", lay);

/// The light that runs over the name: slowly at rest, twice as fast while Pyroclast works. In letters' cells, 10 wide.
const SHINE = [$("shine"), $("shine-thin")];
function shimmer(dt) {
  const live = state && ["reading", "writing"].includes(state.doing), old = shine;
  haste += ((live ? 46 : 20) - haste) * (1 - Math.exp(-dt / .8));
  shine = still.matches ? -20 : shine + dt * haste > 178 ? -12 : shine + dt * haste;
  if (old < 90 || shine < 90) for (const g of SHINE) g.setAttribute("gradientTransform", `translate(${(shine * 10).toFixed(1)})`);
}

/// Everything that moves by itself, up to 60 times a second; the browser stops it while the page is not in sight. Who has switched
/// animations off gets a new picture twice a second.
function frame(ms) {
  requestAnimationFrame(frame);
  if (ms - at < (still.matches ? 500 : 14)) return;
  const dt = Math.min(.1, (ms - at) / 1000);
  at = ms;
  glow(still.matches ? 9 : dt);
  shimmer(dt);
  flow(performance.now());
  if (page === "chat") glide(dt);
  if (page !== "status") return;
  for (const b of [$("read-big"), $("write-big")]) {
    if (b.now == null) continue;
    b.now = still.matches || Math.abs(b.to - b.now) < .5 ? b.to : b.now + (b.to - b.now) * (1 - Math.exp(-dt / .25));
    drawBig(b);
  }
  if (!$("pasts").hidden) for (const o of PASTS) drawPast(o, performance.now() / 1000);
}

// ---------------------------------------------------------------- start
async function run() {
  await look();
  setTimeout(run, document.hidden ? 3000 : 500);
}
// the next start of a model opens the page again; another tab that is still there says so itself with its next question
addEventListener("pagehide", () => navigator.sendBeacon("/api/closed"));
// chat.js comes after this file, so everything begins when both are there
addEventListener("DOMContentLoaded", () => {
  lay();
  turn();
  if (page !== "models" && page !== "settings") loadModels();
  run();
  requestAnimationFrame(frame);
});
