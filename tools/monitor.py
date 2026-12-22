"""Pyroclast's live display: what the engine is doing, what holds it back, and good-to-know numbers.

Opened by pyroclast.ps1 when Pyroclast starts (PYROCLAST_MONITOR=0 switches that off). It only reads: the server's /health, /stats and /metrics (port 8083),
the logs, and the sensors of Windows and the graphics driver. Closing it (or Q) does not stop Pyroclast; when Pyroclast stops, it closes by itself.
Needs Python with psutil.
"""
import ctypes as C, json, math, msvcrt, os, random, re, subprocess, sys, textwrap, threading, time, urllib.error, urllib.request
from collections import deque
import psutil

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "..", "logs")
PORT = 8083
URL = f"http://127.0.0.1:{PORT}"
W, H = 108, 39
GIB = 2 ** 30

# ---------------------------------------------------------------- colours and text
# the colours of the banner on GitHub (tools/readme_art.py)
PAPER, ASH, RUST, EMBER, FLAME = (23, 17, 14), (46, 35, 29), (138, 59, 22), (217, 88, 28), (255, 160, 77)
NAME, TITLE, TEXT, DIM, LINE = (255, 244, 236), (255, 184, 122), (226, 205, 191), (160, 140, 128), (74, 56, 46)
GOOD, WARN, BAD = FLAME, (255, 214, 90), (255, 86, 70)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def c(rgb, s, bold=False): return f"\x1b[{'1;' if bold else ''}38;2;{rgb[0]};{rgb[1]};{rgb[2]}m{s}\x1b[0m"
def mix(a, b, t): return tuple(int(x + (y - x) * max(0, min(1, t))) for x, y in zip(a, b))
def width(s): return len(ANSI.sub("", s))


def fit(s, w):
    """Exactly w characters wide, colours not counted."""
    n = width(s)
    if n <= w: return s + " " * (w - n)
    out, left = [], w
    for part in re.split(r"(\x1b\[[0-9;]*m)", s):
        if part.startswith("\x1b"): out.append(part)
        else: out.append(part[:left]); left -= len(part[:left])
    return "".join(out) + "\x1b[0m"


def block(rgb, n=1): return f"\x1b[48;2;{rgb[0]};{rgb[1]};{rgb[2]}m" + " " * n + "\x1b[0m" if n > 0 else ""


def bar(part, w, rgb, back=ASH):
    """A bar with a resolution of an eighth of a character."""
    e = round(max(0, min(1, part)) * w * 8)
    full, rest = divmod(e, 8)
    edge = f"\x1b[48;2;{back[0]};{back[1]};{back[2]}m" + c(rgb, " ▏▎▍▌▋▊▉"[rest]) if rest else ""
    return block(rgb, full) + edge + block(back, w - full - bool(rest))


def panel(title, lines, w, rgb=LINE, right=""):
    top = c(rgb, "╭─ ") + c(TITLE, title, True) + " "
    tail = (" " + right + c(rgb, " ─╮")) if right else c(rgb, "─╮")
    top += c(rgb, "─" * (w - width(top) - width(tail))) + tail
    return [top] + [c(rgb, "│ ") + fit(l, w - 4) + c(rgb, " │") for l in lines] + [c(rgb, "╰" + "─" * (w - 2) + "╯")]


def beside(a, b, gap=2): return [x + " " * gap + y for x, y in zip(a, b)]
def count(n): return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}K" if n >= 1e4 else f"{n:,.0f}"
def span(s): return f"{int(s // 3600)} h {int(s % 3600 // 60)} min" if s >= 3600 else f"{int(s // 60)} min {int(s % 60)} s" if s >= 60 else f"{s:.0f} s"


# ---------------------------------------------------------------- what is known about the engine
class State:
    def __init__(s):
        s.pid = s.proc = s.gone = None; s.seen = time.time(); s.reset()
        s.card = 24; s.gpu = {}; s.cpu = s.own_cpu = 0.0; s.ram = None; s.vram_used = 0

    def reset(s):
        s.ready = False; s.stage = "Starting"; s.model = ""; s.ctx = s.fit = s.experts = 0; s.pictures = False
        s.state = "loading"; s.active = 0; s.began = 0.0; s.first = 0; s.marks = deque(maxlen=40); s.total = 0; s.m = {}
        s.at = {}; s.requests = 0; s.read = s.write = s.hit = s.step = None; s.read_speed = s.peak = s.wh = 0.0; s.weights = 0.0
        s.dedicated = s.shared = s.shared_low = None; s.dedicated_top = 0

    def speed(s):
        """Tokens per second over the last 1.5 seconds."""
        k = list(s.marks)
        if len(k) < 2: return 0.0
        a = next((x for x in k[:-1] if k[-1][0] - x[0] <= 1.6), k[-2]); dt = k[-1][0] - a[0]
        return max(0.0, (k[-1][1] - a[1]) / dt) if dt > 0 else 0.0


S = State()


def get(path, timeout=5):
    try: return urllib.request.urlopen(URL + path, timeout=timeout).read().decode("utf8", "replace")
    except urllib.error.HTTPError as e: return e.read().decode("utf8", "replace")  # while loading, /health answers with 503


def find_server():
    """The Pyroclast that serves on our port (benchmarks run others)."""
    for p in psutil.process_iter(["name"]):
        if (p.info["name"] or "").lower() != "pyroclast.exe": continue
        try: line = p.cmdline()
        except psutil.Error: continue
        port = line[line.index("--port") + 1] if "--port" in line[:-1] else str(PORT)
        if "serve" in line and port == str(PORT): return p


def watch_server():
    while True:
        if S.proc is not None and not S.proc.is_running(): S.proc = S.pid = None; S.gone = time.time(); S.reset(); S.state = "stopped"
        if S.proc is None:
            p = find_server()
            if p: S.reset(); S.proc, S.pid, S.gone = p, p.pid, None; S.seen = p.create_time()
            elif S.gone is None: S.gone = time.time(); S.state = "stopped"
        time.sleep(1)


def watch_engine():
    n = 0
    while True:
        busy = S.state in ("reading", "writing")
        try:
            if S.pid is None: time.sleep(.5); continue
            if n % 8 == 0 or not S.ready:
                h = json.loads(get("/health"))
                S.model, S.pictures, S.ctx, S.fit, S.experts = h.get("model", ""), h.get("vision"), h.get("max_ctx", 0), h.get("vram_experts", 0), h.get("total_experts", 0)
                S.ready = h.get("status") == "ok"
            if S.ready:
                s = json.loads(get("/stats")); S.active, S.total = s["active"], s["tokens_total"]
                new = "writing" if s["decoding"] else "reading" if s["active"] else "idle"
                if new != S.state:
                    if new != "idle" and not (new == "reading" and S.state == "writing" and S.active > 1): S.began = time.time()
                    S.state = new; S.first = S.total; S.marks.clear()
                if new == "writing": S.marks.append((s["now"], S.total))
                if n % 4 == 0: S.m = {k.split(":", 1)[-1]: float(v) for k, _, v in (l.rpartition(" ") for l in get("/metrics").splitlines() if l and l[0] != "#")}
        except (OSError, ValueError, KeyError): pass
        n += 1; time.sleep(.25 if busy else .4)


def read_shared(path, at):
    """New text of a log file, opened so that others may still rename or delete it."""
    k = C.WinDLL("kernel32", use_last_error=True); k.CreateFileW.restype = C.c_void_p
    h = k.CreateFileW(C.c_wchar_p(path), 0x80000000, 7, None, 3, 0, None)
    if h in (None, C.c_void_p(-1).value): raise OSError("no log")
    with os.fdopen(msvcrt.open_osfhandle(h, os.O_RDONLY), "rb") as f:
        size = f.seek(0, 2)
        f.seek(at if at <= size else 0); b = f.read()
    cut = b.rfind(b"\n") + 1
    return b[:cut].decode("utf8", "replace"), (at if at <= size else 0) + cut


def remember(save):
    """The last speeds of each model, so that they are there right after a start too."""
    path = os.path.join(LOGS, "monitor.json")
    try:
        with open(path, encoding="utf8") as f: kept = json.load(f)
    except (OSError, ValueError): kept = {}
    if save and S.model:
        kept[S.model] = dict(read=S.read, write=S.write, read_speed=S.read_speed)
        with open(path, "w", encoding="utf8") as f: json.dump(kept, f)
    elif not save and (k := kept.get(S.model)):
        S.read, S.write, S.read_speed = S.read or k["read"], S.write or k["write"], S.read_speed or k["read_speed"]


def watch_logs():
    saved = (None, 0)
    while True:
        for name in ("engine.log", "server.log"):
            try:
                path = os.path.join(LOGS, name)
                if S.pid is None or os.path.getmtime(path) < S.seen - 2: continue
                text, S.at[name] = read_shared(path, S.at.get(name, 0))
            except OSError: continue
            for l in text.splitlines():
                if x := re.search(r"\(gfx.*?, (\d+) GiB\)", l): S.card = int(x[1])
                elif "page-locked" in l: S.stage = "Loading the model into RAM and onto the card"
                elif x := re.search(r"weights loaded after .*\(([\d.]+) GiB in VRAM\)", l): S.weights = float(x[1]) * GIB; S.stage = "Preparing the experts and the chat memory"
                elif x := re.search(r"read (\d+) of (\d+) tokens in ([\d.]+) s.*?\| wrote (\d+) at ([\d.]+) tok/s, ([\d.]+) per pass(?:, (\d+)% of experts)?", l):
                    S.requests += 1; new, whole, sec, wrote = int(x[1]), int(x[2]), float(x[3]), int(x[4])
                    if new >= 20 or not S.read: S.read = (new, whole, sec)  # a follow-up of a few tokens says nothing about the speed
                    if new >= 1000 and sec: S.read_speed = new / sec
                    if wrote >= 20:
                        S.write = (wrote, float(x[5])); S.step = float(x[6]); S.hit = int(x[7]) / 100 if x[7] else None
                        if wrote >= 100: S.peak = max(S.peak, float(x[5]))
            if name == "server.log" and S.model and (S.requests != saved[1] or S.pid != saved[0]):
                if S.pid != saved[0]: remember(False)
                if S.requests: remember(True)
                saved = (S.pid, S.requests)
        time.sleep(.5)


# ---------------------------------------------------------------- the PC's sensors
class Sensors:
    """AMD's driver library (ADL): load, clocks, temperatures and power of the first card that answers."""
    WHAT = dict(clock=1, memclock=2, temp=8, memtemp=9, fan=14, load=19, hot=27, power=73, asic=23)

    def __init__(s):
        s.ok = False; s.keep = []
        try:
            s.d = C.WinDLL("atiadlxx.dll")
            def alloc(n): b = C.create_string_buffer(n); s.keep.append(b); return C.addressof(b)
            s.alloc = C.CFUNCTYPE(C.c_void_p, C.c_int)(alloc); s.ctx = C.c_void_p()
            s.ok = s.d.ADL2_Main_Control_Create(s.alloc, 1, C.byref(s.ctx)) == 0
        except (OSError, AttributeError): pass

    def read(s):
        if not s.ok: return {}
        class Log(C.Structure): _fields_ = [("size", C.c_int), ("s", C.c_int * 512)]
        l = Log(); l.size = C.sizeof(l)
        if s.d.ADL2_New_QueryPMLogData_Get(s.ctx, 0, C.byref(l)) != 0: return {}
        return {k: l.s[2 * i + 1] for k, i in s.WHAT.items() if l.s[2 * i]}


class GraphicsMemory:
    """As Windows counts it: what one process has on the card and in RAM, and what all programs together have on the card."""
    class Item(C.Structure): _fields_ = [("name", C.c_wchar_p), ("status", C.c_uint32), ("value", C.c_double)]

    def __init__(s):
        s.p = C.WinDLL("pdh.dll"); s.q = C.c_void_p(); s.p.PdhOpenQueryW(None, None, C.byref(s.q)); s.c = []
        for path in (r"\GPU Process Memory(*)\Dedicated Usage", r"\GPU Process Memory(*)\Shared Usage", r"\GPU Adapter Memory(*)\Dedicated Usage"):
            h = C.c_void_p(); s.p.PdhAddEnglishCounterW(s.q, C.c_wchar_p(path), None, C.byref(h)); s.c.append(h)

    def read(s, pid):
        s.p.PdhCollectQueryData(s.q); out = []
        for h in s.c:
            size, n = C.c_uint32(0), C.c_uint32(0)
            s.p.PdhGetFormattedCounterArrayW(h, 0x200, C.byref(size), C.byref(n), None)
            if not size.value: return None
            b = C.create_string_buffer(size.value)
            if s.p.PdhGetFormattedCounterArrayW(h, 0x200, C.byref(size), C.byref(n), b): return None
            items = C.cast(b, C.POINTER(s.Item))
            seen = [(items[i].name or "", items[i].value) for i in range(n.value)]
            out.append(sum(v for k, v in seen if k.startswith(f"pid_{pid}_")) if len(out) < 2 else max(v for _, v in seen))
        return out


def watch_pc():
    a, m, cores, last, n = Sensors(), GraphicsMemory(), psutil.cpu_count(), time.time(), 0
    while True:
        try:
            now = time.time(); S.gpu = a.read(); S.cpu = psutil.cpu_percent(); S.ram = psutil.virtual_memory()
            if S.pid: S.wh += (S.gpu.get("power") or S.gpu.get("asic") or 0) * min(5, now - last) / 3600
            last = now
            if S.proc is not None:
                S.own_cpu = S.proc.cpu_percent() / cores
                if n % 2 == 0 and S.ready and (v := m.read(S.pid)):
                    S.dedicated, S.shared, S.vram_used = v; S.dedicated_top = max(S.dedicated_top, S.dedicated)
                    if S.shared: S.shared_low = min(S.shared_low or S.shared, S.shared)
            n += 1
        except (psutil.Error, OSError): pass
        time.sleep(1)


# ---------------------------------------------------------------- what holds it back
def verdict(d):
    """(colour, headline, explanation) from the numbers alone. First match wins, the most harmful first."""
    st, hit, load = d["state"], d.get("hit"), d.get("load") or 0
    out = min(d.get("dedicated_top", 0) - (d.get("dedicated") or 0), (d.get("shared") or 0) - (d.get("shared_low") or 0)) / GIB  # left the card and turned up in RAM
    if st == "stopped": return DIM, "Pyroclast has stopped", "This window closes by itself in a moment."
    if st == "loading": return TITLE, "Loading the model", d.get("stage", "")
    if out > 1: return BAD, "Graphics memory is full", f"Windows moved {out:.1f} GiB of Pyroclast's graphics memory to the much slower RAM. Close games and videos. If it stays slow, restart Pyroclast."
    if (d.get("hot") or 0) >= 108: return BAD, "The graphics card is too hot", f"Its hottest spot has {d['hot']} °C, close to the limit of 110. The card slows itself down to cool off."
    if d.get("ram_free") is not None and d["ram_free"] < 1.5: return BAD, "RAM is almost full", f"Only {d['ram_free']:.1f} GiB are left, which can slow down the whole PC. Close other programs."
    if st == "idle": return GOOD, "Nothing, Pyroclast is waiting for you", "Send a message, and this shows what limits the speed while it works."
    if st == "reading":
        if d.get("since", 0) < 1.5: return TITLE, "Nothing worth mentioning", "Short prompts are read in a fraction of a second."
        if load >= 85: return TITLE, "The graphics card", f"It is {load}% busy with the prompt, which is as it should be: nothing else holds it up."
        return WARN, "The way from RAM to the card", f"The card is {load}% busy. The rest of the time it waits for experts that have to be copied over from RAM."
    if not d.get("experts"): return TITLE, "The graphics card's memory", "The whole model is on the card and is read from its memory for every step. Nothing has to come from RAM."
    if hit is None: return TITLE, "Getting to know your topic", f"{d['fit'] / d['experts']:.0%} of the experts fit on the card. The ones your topic needs are moving there now, so the speed climbs during the first answer."
    if hit < .98: return (WARN if hit < .8 else TITLE), "Experts that are not on the card", f"In the last answer, {(1 - hit) * 100:.0f} of 100 experts were not on the card. The processor calculates those from RAM, and the card waits for it."
    if (d.get("step") or 9) < 1.5: return WARN, "Hard to guess", f"Only {d['step']:.1f} tokens per step in the last answer: few of the words guessed ahead were right. Normal for creative text."
    return GOOD, "The graphics card itself", "Nearly all the experts it needs are on the card. This is about as fast as it gets."


def facts():
    m, out = S.m, []
    wrote, read, kept = S.total, m.get("prompt_tokens_total", 0), m.get("prompt_tokens_cached_total", 0)
    if wrote: out.append(f"Pyroclast wrote {count(wrote)} tokens since it started, about {count(wrote * .75)} words or {max(1, wrote * .75 / 300):.0f} book pages.")
    if kept: out.append(f"{count(kept)} prompt tokens did not have to be read again, because Pyroclast remembered them from the message before ({kept / max(1, kept + read):.0%}).")
    if S.wh >= .1: out.append(f"The graphics card used {S.wh:.1f} Wh since this window opened, as much as a 10 W LED lamp in {span(S.wh / 10 * 3600)}.")
    if S.peak: out.append(f"The fastest answer so far was written at {S.peak:.0f} tokens per second. People read about 5.")
    if S.experts: out.append(f"{S.fit:,} of the model's {S.experts:,} experts are on the card at a time. They swap places all the time to follow the topic.")
    if S.vram_used: out.append(f"{(size_of_card() - S.vram_used) / GIB:.1f} GiB of graphics memory are free. A game that needs more than that slows Pyroclast down.")
    if S.write and S.step: out.append(f"Pyroclast guesses the next words and checks them all at once. In the last answer that gave {S.step:.1f} tokens per step instead of 1.")
    if S.pictures: out.append("This model can look at pictures: attach one in your chat program.")
    out.append(f"Any program made for OpenAI's API can use Pyroclast: {URL}/v1")
    out.append("Nothing you write leaves this PC. Closing this window does not stop Pyroclast, Q closes it as well.")
    return out


def size_of_card():
    return S.card * GIB


# ---------------------------------------------------------------- the picture
LETTERS = dict(P="██████╗ |██╔══██╗|██████╔╝|██╔═══╝ |██║     |╚═╝     ", Y="██╗   ██╗|╚██╗ ██╔╝| ╚████╔╝ |  ╚██╔╝  |   ██║   |   ╚═╝   ", R="██████╗ |██╔══██╗|██████╔╝|██╔══██╗|██║  ██║|╚═╝  ╚═╝",
               O=" ██████╗ |██╔═══██╗|██║   ██║|██║   ██║|╚██████╔╝| ╚═════╝ ", C=" ██████╗|██╔════╝|██║     |██║     |╚██████╗| ╚═════╝", L="██╗     |██║     |██║     |██║     |███████╗|╚══════╝",
               A=" █████╗ |██╔══██╗|███████║|██╔══██║|██║  ██║|╚═╝  ╚═╝", S="███████╗|██╔════╝|███████╗|╚════██║|███████║|╚══════╝", T="████████╗|╚══██╔══╝|   ██║   |   ██║   |   ██║   |   ╚═╝   ")
WORD = [" " + "".join(LETTERS[x].split("|")[r] for x in "PYROCLAST") for r in range(6)]
SPARKS = random.Random(7)
FIELD = [[(SPARKS.gauss(0, .16), SPARKS.uniform(.6, 2.2), SPARKS.uniform(0, 6.3)) for _ in range(W // 2)] for _ in range(8)]


def banner(t, load, live):
    """As on GitHub: the name before a field of experts, some of them glowing. The harder the card works, the more of them glow."""
    out = []; at = (t * (46 if live else 20)) % 190 - 12
    for y in range(8):
        name = WORD[y - 1] if 1 <= y <= 6 else ""; s = ""
        for x, ch in enumerate(name):
            if ch == " ": s += ch; continue
            base = mix(NAME, FLAME, max(0, (y - 2) / 4)); col = base if ch == "█" else mix(PAPER, base, .42); near = abs(x + y - at)
            if near < 8: col = mix(col, (255, 255, 255) if y < 4 else (255, 226, 150), .8 * (1 - near / 8))
            s += block(col) if ch == "█" else c(col, ch)
        edge = max(len(name) + 2, 44 if not name else 0); edge += edge % 2; s += " " * (edge - len(name))
        for x in range(edge // 2, W // 2):
            noise, pace, phase = FIELD[y][x]
            heat = x / (W / 2) * .75 + y / 7 * .25 + noise - .06 + load * .2 + math.sin(t * pace * (2 if live else .7) + phase) * (.1 if live else .04)
            for lo, hi, a, b in ((.56, .69, ASH, RUST), (.69, .84, RUST, EMBER), (.84, 1.0, EMBER, FLAME)):
                if heat < hi: col = mix(a, b, (heat - lo) / (hi - lo)); break
            else: col = mix(FLAME, NAME, (heat - 1) * 1.5)
            s += c(col, "▪ ")
        out.append(fit(s, W))
    return out


DIGITS = {"0": "███ █ █ █ █ █ █ ███", "1": " █  ██   █   █  ███", "2": "███   █ ███ █   ███", "3": "███   █ ███   █ ███", "4": "█ █ █ █ ███   █   █", "5": "███ █   ███   █ ███",
          "6": "███ █   ███ █ █ ███", "7": "███   █   █   █   █", "8": "███ █ █ ███ █ █ ███", "9": "███ █ █ ███   █ ███", ",": "            █   █  ", "-": "        ███        ", " ": " " * 19}


def big(text, rgb):
    """Numbers five lines high."""
    out = [""] * 5
    for ch in text:
        g = DIGITS[ch]; wide = 1 if ch == "," else 3
        for r in range(5): out[r] += "".join(block(rgb, 2) if x != " " else "  " for x in g[r * 4:r * 4 + 3].ljust(3)[:wide]) + "  "
    return out


def glow(t):
    """In place of the number while there is none yet."""
    return ["".join(block(mix(PAPER, FLAME if r > 2 else EMBER, h), 2) if (h := .5 + .5 * math.sin(t * 3 - x * .7) - (4 - r) * .22) > .08 else "  " for x in range(14)) for r in range(5)]


def chart(hist, w, h):
    """Writing speed of the last minute; dotted where a prompt was being read."""
    top = max([50] + [v for k, v in hist if k == "writing"]); top = math.ceil(top / 50) * 50
    cells = list(hist)[-w:]; cells = [("", 0)] * (w - len(cells)) + cells; out = []
    for r in range(h - 1, -1, -1):
        s = ""
        for k, v in cells:
            if k == "reading": s += c(EMBER, "░") if r == 0 else " "; continue
            e = round(v / top * h * 8) - r * 8
            s += block(mix(EMBER, FLAME, r / (h - 1))) if e >= 8 else c(mix(EMBER, FLAME, r / (h - 1)), " ▁▂▃▄▅▆▇"[e]) if e > 0 else c(LINE, "▁") if r == 0 else " "
        out.append(s + c(DIM, f" {top if r == h - 1 else 0 if r == 0 else '':>4}"))
    return out


class Screen:
    def __init__(s): s.shown = {}; s.hist = deque(maxlen=98); s.sampled = 0; s.lines = []

    def ease(s, k, v, rate=.25):
        o = s.shown.get(k, v); s.shown[k] = v if abs(v - o) < .05 else o + (v - o) * rate
        return s.shown[k]

    def frame(s, t):
        st, g = S.state, S.gpu; live = st in ("reading", "writing"); now = time.time()
        speed = S.speed() if st == "writing" else 0.0; load = s.ease("load", g.get("load", 0))
        if now - s.sampled >= .6: s.hist.append((st, speed)); s.sampled = now
        out = banner(t, load / 100, live) + [""]
        # ---- speed as big numbers, and what it is doing
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(t * 10) % 10] if st in ("reading", "writing", "loading") else "●"
        colour = {"writing": FLAME, "reading": EMBER, "idle": TITLE, "loading": WARN}.get(st, DIM); pulse = mix(colour, NAME, .3 + .3 * math.sin(t * 5)) if live else colour
        said = {"writing": "WRITING", "reading": "READING THE PROMPT", "idle": "READY", "loading": "STARTING", "stopped": "STOPPED"}[st]
        num, unit = "-", ""
        if st == "writing": num, unit = f"{s.ease('w', speed):.0f}", "tokens per second, right now"
        elif st == "reading" and S.read_speed: num, unit = f"{S.read_speed:,.0f}", "tokens per second, last long prompt"
        elif st == "idle" and S.write: num, unit = f"{S.write[1]:.0f}", "tokens per second, last answer"
        if st != "writing": s.shown.pop("w", None)
        extra = {"writing": f"{S.total - S.first:,} tokens in {span(now - S.began)}", "reading": f"for {now - S.began:.1f} s", "loading": f"{S.stage}, {span(now - S.seen)}",
                 "idle": f"running for {span(now - S.seen)}, {S.requests:,} answer{'s' * (S.requests != 1)}"}.get(st, "") + (f", {S.active - 1} more waiting" if S.active > 1 else "")
        low = S.model.lower(); name = "NemoChonk Nano 95B" if "nemochonk" in low else "Qwen4 35B-A3B" if "qwen4-35b" in low else "Muse Glimmer 1.5 30B" if "muse" in low else S.model
        quant = "8-bit" if "q8" in low else "4-bit" if "q4" in low or "fp4" in low else ""
        about = " · ".join(x for x in (quant, f"{S.ctx // 1024}K tokens of chat" if S.ctx else "", "reads pictures" if S.pictures else "") if x)
        lastr = c(TEXT, f"{S.read[0]:,} tokens at ") + c(NAME, f"{S.read[0] / max(.001, S.read[2]):,.0f} tok/s", True) if S.read else c(TEXT, "nothing yet")
        if S.read and S.read[0] < 1000 and S.read_speed: lastr += c(DIM, " · long prompts ") + c(NAME, f"{S.read_speed:,.0f}", True)
        lastw = c(TEXT, f"{S.write[0]:,} tokens at ") + c(NAME, f"{S.write[1]:,.0f} tok/s", True) if S.write else c(TEXT, "nothing yet")
        side = [c(pulse, f"{spin} {said}", True) + "  " + c(DIM, unit), c(TEXT, extra), c(TITLE, name, True) + "  " + c(DIM, about), c(DIM, "last read   ") + lastr,
                c(DIM, "last write  ") + lastw]
        out += [" " + fit(a, 40) + " " + b for a, b in zip(big(num, colour if live else TITLE) if num != "-" else glow(t), side)] + [""]
        # ---- speed of the last minute
        out += panel("Writing speed, last minute", chart(s.hist, W - 10, 4), W, right=c(EMBER, "░") + c(DIM, " reading a prompt"))
        # ---- what holds it back
        d = dict(state=st, stage=S.stage, hit=S.hit, step=S.step, fit=S.fit, experts=S.experts, load=g.get("load"), hot=g.get("hot"), since=now - S.began, shared=S.shared, shared_low=S.shared_low,
                 dedicated=S.dedicated, dedicated_top=S.dedicated_top, ram_free=S.ram.available / GIB if S.ram else None)
        rgb, title, why = verdict(d); mark = {GOOD: "✓", BAD: "!", WARN: "▲"}.get(rgb, "►")
        text = (textwrap.wrap(why, W - 6) + ["", ""])[:2]
        out += panel("What limits the speed right now" if live else "Status", [c(rgb, f"{mark} {title}", True)] + ["  " + c(TEXT, x) for x in text], W, mix(LINE, rgb, .45))
        # ---- the PC, the model
        half = W // 2 - 1; power, hot = g.get("power", g.get("asic", 0)), g.get("hot", 0)
        heat = BAD if hot >= 105 else WARN if hot >= 95 else GOOD
        row = lambda n, b, v: c(DIM, f"{n:<14}") + b + " " + c(TEXT, v)
        ram = S.ram; left = [row("Graphics card", bar(load / 100, 18, FLAME), f"{load:.0f}%  {g.get('clock', 0):,} MHz"), row("Power", bar(s.ease("power", power) / 400, 18, EMBER), f"{power} W"),
                             row("Hottest spot", bar(s.ease("hot", hot) / 110, 18, heat), f"{hot} °C of 110"), row("Processor", bar(s.ease("cpu", S.cpu) / 100, 18, EMBER), f"{S.cpu:.0f}%, engine {S.own_cpu:.0f}%"),
                             row("RAM", bar(ram.percent / 100 if ram else 0, 18, RUST), f"{ram.available / GIB:.0f} GiB free" if ram else "")]
        hit = s.ease("hit", (S.hit or 0) * 100); m = S.m; kept, read = m.get("prompt_tokens_cached_total", 0), m.get("prompt_tokens_total", 0); long = S.read[1] + (S.write[0] if S.write else 0) if S.read and S.requests else 0
        right = [row("Experts used", bar(hit / 100, 18, FLAME if hit >= 80 else WARN), f"{hit:.0f}% on the card" if S.hit is not None else "-"),
                 row("Experts there", bar(S.fit / max(1, S.experts), 18, EMBER), f"{S.fit:,} of {S.experts:,}")] if S.experts or not S.ready else [row("On the card", bar(1, 18, FLAME), "the whole model"), row("Experts", bar(0, 18, EMBER), "has none")]
        right += [row("Per step", bar((S.step or 0) / 4, 18, EMBER), f"{S.step:.1f} tokens" if S.step else "-"), row("Remembered", bar(kept / (kept + read) if kept else 0, 18, RUST), f"{kept / (kept + read):.0%} of prompts" if kept + read else "-"),
                  row("Last chat", bar(long / S.ctx if S.ctx else 0, 18, RUST), f"{count(long)} of {S.ctx // 1024}K" if S.ctx else "-")]
        out += beside(panel("Your PC", left, half), panel("The model", right, half))
        # ---- graphics memory
        size = size_of_card() if S.dedicated else 0; own = S.dedicated or 0; model = min(S.weights, own); free = max(0, size - S.vram_used)
        parts = (("model", model, RUST), ("experts and chat" if S.experts else "chat", own - model, FLAME), ("other programs", max(0, size - free - own), DIM), ("free", free, ASH)); line = legend = ""; done = 0; inner = W - 4
        if size:
            acc_ = 0
            for n, v, col in parts:
                acc_ += v; end = round(acc_ / size * inner); line += block(col, end - done); done = end
                legend += c(col, "■ ") + c(TEXT, n) + c(DIM, f" {v / GIB:.1f} GiB      ")
        out += panel("Graphics memory", [line or c(DIM, "waiting for Pyroclast"), legend], W, right=c(DIM, f"{size / GIB:.0f} GiB") if size else "")
        # ---- good to know
        f = facts(); k = int(t / 9) % len(f); fade = min(1, (t % 9) * 2, (9 - t % 9) * 2); text = (textwrap.wrap(f[k], W - 6) + [""])[:2]
        out += [c(mix(PAPER, FLAME, fade), " ▪ ") + c(mix(PAPER, TEXT, fade), text[0]), "   " + c(mix(PAPER, TEXT, fade), text[1])]
        return [fit(x, W) for x in out[:H]] + [" " * W] * max(0, H - len(out))

    def paint(s, lines):
        o = [f"\x1b[{i + 1};1H{l}" for i, l in enumerate(lines) if i >= len(s.lines) or s.lines[i] != l]; s.lines = lines
        if o: sys.stdout.buffer.write(("\x1b[?2026h" + "".join(o) + "\x1b[?2026l").encode("utf8")); sys.stdout.buffer.flush()


# ---------------------------------------------------------------- the window
def set_up_window():
    k = C.WinDLL("kernel32"); k.GetStdHandle.restype = C.c_void_p; k.SetConsoleTitleW("Pyroclast")
    out, inp = C.c_void_p(k.GetStdHandle(-11)), C.c_void_p(k.GetStdHandle(-10)); mode = C.c_uint32()
    class Coord(C.Structure): _fields_ = [("x", C.c_short), ("y", C.c_short)]
    class Font(C.Structure): _fields_ = [("size", C.c_uint32), ("n", C.c_uint32), ("dim", Coord), ("family", C.c_uint32), ("weight", C.c_uint32), ("face", C.c_wchar * 32)]
    k.SetConsoleOutputCP(65001); k.GetLargestConsoleWindowSize.restype = Coord; k.GetLargestConsoleWindowSize.argtypes = [C.c_void_p]
    for px in (20, 18, 16, 14, 12, 10):  # the biggest letters with which the window fits on the screen
        f = Font(); f.size = C.sizeof(f); f.dim = Coord(0, px); f.family = 54; f.weight = 400; f.face = "Cascadia Mono"
        k.SetCurrentConsoleFontEx(out, 0, C.byref(f)); big_ = k.GetLargestConsoleWindowSize(out)
        if big_.y >= (H + 4) * 1.15 and big_.x >= W: break
    os.system(f"mode con: cols={W} lines={H}")
    k.GetConsoleMode(out, C.byref(mode)); k.SetConsoleMode(out, mode.value | 4)
    k.GetConsoleMode(inp, C.byref(mode)); k.SetConsoleMode(inp, (mode.value & ~0x40) | 0x80)  # a click must not freeze the picture
    sys.stdout.buffer.write(b"\x1b]11;rgb:17/11/0e\x1b\\\x1b[?1049h\x1b[?25l\x1b[2J"); sys.stdout.buffer.flush()


def place_window(front):
    """At the right edge of the screen and visible, but the keyboard stays with the window that had it."""
    u = C.WinDLL("user32"); k = C.WinDLL("kernel32"); u.GetForegroundWindow.restype = k.GetConsoleWindow.restype = C.c_void_p
    class Rect(C.Structure): _fields_ = [(n, C.c_long) for n in "ltrb"]
    me, r, area = C.c_void_p(k.GetConsoleWindow()), Rect(), Rect()
    u.GetWindowRect(me, C.byref(r)); u.SystemParametersInfoW(0x30, 0, C.byref(area), 0); x = max(area.l, area.r - (r.r - r.l) - 12)
    if front and u.GetForegroundWindow() == me.value: u.SetForegroundWindow(C.c_void_p(front))
    for above in (-1, -2): u.SetWindowPos(me, C.c_void_p(above), x, area.t + 12, 0, 0, 0x11)


def open_window():
    """Started without a window of its own (pythonw): opens the console and notes who has the keyboard."""
    u = C.WinDLL("user32"); u.GetForegroundWindow.restype = C.c_void_p; how = subprocess.STARTUPINFO(); how.dwFlags, how.wShowWindow = 1, 4
    python = os.path.join(os.path.dirname(sys.executable), "python.exe")
    subprocess.Popen([os.path.join(os.environ["SystemRoot"], "System32", "conhost.exe"), python, os.path.abspath(__file__), str(u.GetForegroundWindow() or 0)], startupinfo=how, cwd=HERE)


def main():
    if "--open" in sys.argv: return open_window()
    k = C.WinDLL("kernel32", use_last_error=True); k.CreateMutexW(None, False, "Local\\PyroclastMonitor")
    if C.get_last_error() == 183: return  # one is open already, it picks up the new Pyroclast
    set_up_window(); place_window(int(sys.argv[1]) if len(sys.argv) > 1 else 0); psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    for f in (watch_server, watch_engine, watch_logs, watch_pc): threading.Thread(target=f, daemon=True).start()
    s, t0, bad = Screen(), time.time(), 0
    while True:
        a = time.time()
        try: s.paint(s.frame(a - t0)); bad = 0
        except (TypeError, ValueError, ZeroDivisionError, AttributeError):  # the engine changed while the picture was made: the next one is right
            bad += 1
            if bad > 20: raise
        if msvcrt.kbhit() and msvcrt.getwch().lower() == "q": return
        if S.gone and a - S.gone > 30: return
        time.sleep(max(.02, (.125 if S.state in ("reading", "writing", "loading") else .2) - (time.time() - a)))


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: pass
    except Exception:
        import traceback
        with open(os.path.join(LOGS, "monitor.error.log"), "w", encoding="utf8") as f: traceback.print_exc(file=f)
        raise
