"""Pyroclast's live display: what the engine is doing, what holds it back, and good-to-know numbers.

Opened by pyroclast.ps1 (Windows) or pyroclast.sh (Linux) when Pyroclast starts (PYROCLAST_MONITOR=0 switches that off). It only reads: the server's /health, /stats
and /metrics (port 8083), the logs, and the sensors of the system and the graphics driver. Closing it (or Q) does not stop Pyroclast; when Pyroclast stops, it closes by itself.
Only the settings page (S) changes something: it writes settings.json, which those scripts read, and restarts the model when told to.
Needs Python with psutil.
"""
import ctypes as C, glob, json, math, os, random, re, shutil, signal, subprocess, sys, textwrap, threading, time, urllib.error, urllib.request
from collections import deque
import psutil
WIN = os.name == "nt"
if WIN: import msvcrt
else: import fcntl, select, termios, tty

HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(HERE, "..", "logs")
PORT = 8083
URL = f"http://127.0.0.1:{PORT}"
W, H = 108, 39
GIB = 2 ** 30
MOVER = "Windows" if WIN else "the driver"  # who moves graphics memory to RAM when the card is full

# ---------------------------------------------------------------- colours and text
# the colours of the banner on GitHub (tools/readme_art.py)
PAPER, ASH, RUST, EMBER, FLAME = (23, 17, 14), (46, 35, 29), (138, 59, 22), (217, 88, 28), (255, 160, 77)
NAME, TITLE, TEXT, DIM, LINE = (255, 244, 236), (255, 184, 122), (226, 205, 191), (160, 140, 128), (74, 56, 46)
GOOD, WARN, BAD = FLAME, (255, 214, 90), (255, 86, 70)
ANSI = re.compile(r"\x1b\[[0-9;]*m")
PLAIN = "\x1b[0m" if WIN else f"\x1b[0;48;2;{PAPER[0]};{PAPER[1]};{PAPER[2]}m"  # not every terminal on Linux lets us change its background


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
        if (p.info["name"] or "").lower() not in ("pyroclast.exe", "pyroclast"): continue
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
    if WIN:
        k = C.WinDLL("kernel32", use_last_error=True); k.CreateFileW.restype = C.c_void_p
        h = k.CreateFileW(C.c_wchar_p(path), 0x80000000, 7, None, 3, 0, None)
        if h in (None, C.c_void_p(-1).value): raise OSError("no log")
        h = msvcrt.open_osfhandle(h, os.O_RDONLY)
    else: h = os.open(path, os.O_RDONLY)
    with os.fdopen(h, "rb") as f:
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


class LinuxCard:
    """The same from the amdgpu driver's files: the card that Pyroclast uses, otherwise the one with the most memory (many processors have a small one of their own)."""
    SYS = "/sys"

    def __init__(s): s.card = None

    def text(s, *path):
        try:
            with open(os.path.join(*path)) as f: return f.read().strip()
        except OSError: return ""

    def number(s, *path): x = s.text(*path); return int(x) if x.isdigit() else None

    def used_by(s, pid):
        """(PCI address, bytes) of the card on which the process has most, or None."""
        best = None
        for node in glob.glob(f"{s.SYS}/class/kfd/kfd/topology/nodes/*"):
            card = s.number(node, "gpu_id"); have = s.number(f"{s.SYS}/class/kfd/kfd/proc/{pid}", f"vram_{card}") if card else None
            if have is None or best and have <= best[1]: continue
            p = dict(l.split(None, 1) for l in s.text(node, "properties").splitlines() if " " in l); at = int(p.get("location_id", 0))
            best = f"{int(p.get('domain', 0)):04x}:{at >> 8 & 255:02x}:{at >> 3 & 31:02x}.{at & 7}", have
        return best

    def find(s, address=None):
        cards = [d for d in glob.glob(f"{s.SYS}/class/drm/card*/device") if s.number(d, "mem_info_vram_total")]
        s.card = next((d for d in cards if address and os.path.basename(os.path.realpath(d)) == address), None) or max(cards, key=lambda d: s.number(d, "mem_info_vram_total"), default=None)

    def sensors(s):
        if not s.card: s.find()
        if not s.card: return {}
        S.card = s.number(s.card, "mem_info_vram_total") / GIB; h = next(iter(glob.glob(f"{s.card}/hwmon/hwmon*")), ""); out = {"load": s.number(s.card, "gpu_busy_percent")}
        temps = {s.text(f): s.number(f.replace("_label", "_input")) for f in glob.glob(f"{h}/temp*_label")}
        if t := temps.get("junction") or temps.get("edge") or s.number(h, "temp1_input"): out["hot"] = t // 1000
        if p := s.number(h, "power1_average") or s.number(h, "power1_input"): out["power"] = p // 1000000
        if f := s.number(h, "freq1_input"): out["clock"] = f // 1000000
        return {k: v for k, v in out.items() if v is not None}

    def read(s, pid):
        """[Pyroclast's memory on the card, its share in RAM, all memory in use on the card], as GraphicsMemory gives it. When the driver has to move memory
        to RAM, it still counts it for the process, but the card and the count of borrowed RAM show it."""
        if not (own := s.used_by(pid)): return None
        s.find(own[0]); used = s.number(s.card, "mem_info_vram_used") if s.card else None
        return None if used is None else [min(own[1], used), s.number(s.card, "mem_info_gtt_used") or 0, used]


def watch_pc():
    if WIN: a, m = Sensors(), GraphicsMemory(); sense = a.read
    else: m = LinuxCard(); sense = m.sensors
    cores, last, n = psutil.cpu_count(), time.time(), 0
    while True:
        try:
            now = time.time(); S.gpu = sense(); S.cpu = psutil.cpu_percent(); S.ram = psutil.virtual_memory()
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
    if out > 1: return BAD, "Graphics memory is full", f"{MOVER.capitalize()} moved {out:.1f} GiB of Pyroclast's graphics memory to the much slower RAM. Close games and videos. If it stays slow, restart Pyroclast."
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
        keys = c(FLAME, "S", True) + c(DIM, " settings    ") + c(FLAME, "Q", True) + c(DIM, " close "); out = banner(t, load / 100, live) + [" " * (W - width(keys)) + keys]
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
        low = S.model.lower(); name = "NemoChonk Nano 95B" if "nemochonk" in low else "Qwen4 35B-A3B Unbound" if "qwen4-35b-a3b-unbound" in low else "Qwen4 35B-A3B" if "qwen4-35b" in low else "Muse Glimmer 1.5 30B" if "muse" in low else "Qwen3.8-Flash-Next" if "flash-next" in low else "DeepSeek V4.1 Flash" if "deepseek" in low else S.model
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
        o = [f"\x1b[{i + 1};1H" + (l if WIN else PLAIN + l.replace("\x1b[0m", PLAIN)) for i, l in enumerate(lines) if i >= len(s.lines) or s.lines[i] != l]; s.lines = lines
        if o: sys.stdout.buffer.write(("\x1b[?2026h" + "".join(o) + "\x1b[?2026l").encode("utf8")); sys.stdout.buffer.flush()


# ---------------------------------------------------------------- the settings
SCRIPT, SAVED, EXE = (os.path.normpath(os.path.join(HERE if WIN else os.path.realpath(HERE), "..", *p)) for p in
                      (("pyroclast.ps1" if WIN else "pyroclast.sh",), ("settings.json",), ("target", "release", "pyroclast.exe" if WIN else "pyroclast")))
NAMES = {"nemochonk": "NemoChonk Nano 95B", "qwen4": "Qwen4 35B-A3B, 8-bit", "qwen4-4bit": "Qwen4 35B-A3B, 4-bit", "qwen4-3bit": "Qwen4 35B-A3B, 3-bit", "qwen4-unbound": "Qwen4 35B-A3B Unbound", "muse": "Muse Glimmer 1.5 30B", "muse-int4": "Muse Glimmer 1.5 30B, INT4", "muse-3bit": "Muse Glimmer 1.5 30B, 3-bit", "flash-next": "Qwen3.8-Flash-Next", "deepseek": "DeepSeek V4.1 Flash"}
def gib(*n): return [(str(x), f"{x} GiB") for x in n]
def plain(*n): return [(str(x), str(x)) for x in n]
# option, name, models it is for (n, q, m), values (the first one is Pyroclast's own choice and is not passed on), what it does
OPTIONS = [
    ("ctx", "Longest chat", "nqm", [(None, "automatic")] + [(str(k * 1024), f"{k}K tokens") for k in (16, 32, 64, 96, 128, 192, 256, 384, 512, 768, 1024)],
     "How long one chat can get. Shorter leaves more room on the card for experts. Your chat program has a limit of its own: it must not be higher than this one."),
    ("kv-spill", "Old chat parts in RAM", "nq", [(None, "off")] + gib(1, 2, 4, 6, 8, 12, 16),
     "Moves the older part of a long chat from the card to RAM, with the same answers. Worth it for very long chats on small cards: they get longer and are written faster. Short chats gain nothing, and with 24 GB writing gets a little slower."),
    ("kv-window", "Chat part on the card", "nq", [(None, "automatic")] + [(str(n), f"newest {n * 4}K tokens") for n in (2, 4, 8, 16, 32)],
     "Only with old chat parts in RAM: how much of the chat stays on the card. Automatic keeps at most the newest 32K tokens there. More takes room from the experts, which was slower in every test."),
    ("kv", "Chat memory", "q", [(None, "16-bit, exact"), ("int8", "8-bit, not exact"), ("nvfp4", "4-bit NVFP4, not exact"), ("q4_0", "4-bit Q4_0, not exact")],
     "Fewer bits make room for 1.7 (8-bit) or 2.6 times (4-bit) as long chats, but they round: answers can differ from the exact ones. All other settings here keep the answers as good as they are."),
    ("reserve", "Left for other programs", "nqm", [(None, "automatic")] + gib(2, 3, 4, 5, 6, 8, 10),
     f"Graphics memory that Pyroclast leaves alone. More helps if you play or watch videos meanwhile. Too little, and {MOVER} moves Pyroclast's memory to RAM, which makes everything very slow."),
    ("card", "Graphics memory at most", "nqm", [(None, "the whole card")] + gib(8, 10, 12, 16, 20),
     "Uses no more than a card of this size has. For trying out how Pyroclast runs on a smaller card, or for keeping a lot free."),
    ("ram", "RAM at most", "nq", [(None, "what is free")] + gib(16, 24, 32, 48, 64),
     "How much RAM Pyroclast may use. If that is too little for all experts, some are kept on the card only, or the rarest on the SSD."),
    ("table", "Word table", "q", [(None, "automatic"), ("ram", "in RAM"), ("disk", "on the SSD")],
     "Qwen4 has a large word table, 11 to 20 GiB. On the SSD it takes no RAM, and the answers are the same. Automatic uses the SSD only if RAM is short."),
    ("ssd", "Rarest experts", "nq", [(None, "automatic"), ("on", "also for longer chats"), ("off", "never on the SSD")],
     "If the experts do not fit into graphics memory and RAM together, the rarest can stay on the SSD, with the same answers. Automatic does that only if the model would not start otherwise. Prompts are then read much slower."),
    ("park", "Other chats kept ready", "nqm", [(None, "automatic (8 GiB)"), ("0", "none")] + gib(2, 4, 16, 32),
     "RAM for chats you left for another one, so that they need not be read again when you come back."),
    ("eyes", "Pictures", "nqm", [(None, "on"), ("off", "off")],
     "Whether the model can look at pictures. Its picture reader is only loaded when the first one comes, so switching it off gains little."),
    ("guess", "Words guessed ahead", "nqm", [(None, "automatic (3)"), ("0", "off")] + plain(1, 2),
     "Pyroclast guesses the next words and checks them together. The text stays the same, only the speed changes. Automatic is nearly always fastest."),
    ("swaps", "Experts swapped at once", "nq", [(None, "automatic"), ("0", "none")] + plain(4, 8, 16, 24, 32),
     "How many experts change places between RAM and the card at a time while Pyroclast writes. More follows a new topic sooner, but keeps the card busier."),
    ("belt", "Batches of swaps", "nq", [(None, "automatic")] + plain(1, 2, 4),
     "How many batches of experts are on their way to the card at once. Automatic takes 4 where few experts fit on the card, otherwise 1."),
    ("chunk", "Prompt read in pieces of", "nqm", [(None, "automatic")] + [(str(n), f"{n:,} tokens") for n in (256, 512, 1024, 2048, 4096, 8192, 16384)],
     "Large pieces read long prompts fastest. Small ones need less graphics memory while a prompt is read. Muse never takes more than 1,024."),
    ("prefill-cpu-cost", "Processor when reading", "nq", [(None, "automatic")] + [(str(n), t) for n, t in ((1, "1, helps most"), (2, "2"), (3, "3"), (5, "5"), (8, "8"), (16, "16, helps least"))],
     "How much the processor helps to read prompts. Pyroclast times it at the start, which is usually best. A higher number leaves more to the graphics card."),
    ("threads", "Processor threads", "nq", [(None, "automatic")] + plain(4, 6, 8, 12, 16),
     "How many threads calculate the experts that are not on the card. Fewer leave more of the processor to other programs."),
]


def load_settings():
    try:
        with open(SAVED, encoding="utf-8-sig") as f: d = json.load(f)
        return {k: {o: str(v) for o, v in x.items()} for k, x in d.items() if isinstance(x, dict)}
    except (OSError, ValueError, AttributeError): return {}


def save_settings(key, chosen):
    d = load_settings(); d[key] = chosen
    if not chosen: del d[key]
    with open(SAVED + ".new", "w", encoding="utf8") as f: json.dump(d, f, indent=2)
    os.replace(SAVED + ".new", SAVED)


def what_runs():
    """The name with which our script started the model that runs, or None."""
    try:
        if not WIN:  # many start it themselves here, with options that a restart would lose: only what pyroclast.sh started counts
            with open(os.path.join(LOGS, "start.json"), encoding="utf8") as f:
                if json.load(f)["pid"] != S.pid: return None
        line = S.proc.cmdline(); key = line[line.index("--model") + 1]
        return key if key in NAMES and os.path.normcase(S.proc.exe().replace(" (deleted)", "")) == os.path.normcase(EXE) else None
    except (AttributeError, ValueError, IndexError, KeyError, TypeError, OSError, psutil.Error): return None


def restart(key):
    """Restarts the model through our script, which reads settings.json. Returns why it did not start, or None."""
    how = ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", SCRIPT, "-Do", "restart", "-Model", key] if WIN else [sys.executable, os.path.join(HERE, "start.py"), "restart", key]
    p = subprocess.run(how, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, "PYROCLAST_MONITOR": "0"},
                       **(dict(creationflags=0x08000000) if WIN else dict(start_new_session=True)))
    if p.returncode == 0: return None
    try:
        with open(os.path.join(LOGS, "engine.log"), encoding="utf8", errors="replace") as f: said = [l.strip() for l in f if l.strip()]
        return next((l for l in reversed(said) if "error" in l.lower()), said[-1])
    except (OSError, IndexError): return "it did not start"


class Settings:
    """The page behind the key S. Nothing changes before Enter; then the model is started again, and if that fails, once more with what worked before."""
    def __init__(s): s.key = None; s.rows = []; s.at = 0; s.old = {}; s.new = {}; s.sure = s.working = False; s.began = 0; s.said = (DIM, "")

    def open(s):
        if s.working: return
        key = what_runs(); s.sure = False; s.said = (DIM, "")
        if key != s.key: s.at = 0
        s.key = key; s.old = load_settings().get(key, {}); s.new = dict(s.old)
        cores = psutil.cpu_count(logical=False) or 16; low = {"threads": cores, "card": S.card - 1, "ram": S.ram.total / GIB if S.ram else 999}
        s.rows = [(o, n, [v for v in vals if v[0] is None or o not in low or float(v[0]) <= low[o]], why) for o, n, who, vals, why in OPTIONS if key and key[0] in who]

    def value(s, o, vals, d):
        v = d.get(o); return next((t for x, t in vals if x == v), str(v))

    def press(s, k):
        if s.working or not s.rows: return
        o, _, vals, _ = s.rows[s.at]
        if k != "enter": s.sure = False; s.said = (DIM, "")
        if k in ("up", "down"): s.at = (s.at + (1 if k == "down" else -1)) % len(s.rows)
        elif k in ("left", "right"):
            have = [x for x, _ in vals]; now = s.new.get(o); i = have.index(now) if now in have else 0
            v = have[(i + (1 if k == "right" else -1)) % len(have)]
            if v is None: s.new.pop(o, None)
            else: s.new[o] = v
        elif k == "r": s.new = {}; s.said = (TITLE, "All settings are back to Pyroclast's own choice. Enter applies that.")
        elif k == "enter":
            if s.new == s.old: s.said = (DIM, "Nothing has changed yet."); return
            if what_runs() != s.key: s.open(); s.said = (WARN, "Another model runs now. These are its settings."); return
            if S.state in ("reading", "writing") and not s.sure: s.sure = True; s.said = (WARN, "Pyroclast is answering, and a restart cuts that off. Enter again: restart anyway."); return
            s.working, s.began = True, time.time(); threading.Thread(target=s.apply, daemon=True).start()

    def apply(s):
        key, old, new = s.key, dict(s.old), dict(s.new)
        try:
            s.said = (TITLE, "Restarting with the new settings"); save_settings(key, new); why = restart(key)
            if why is None: s.old = new; s.said = (GOOD, "Done. They are kept for this model" + (", also when opencode starts it." if WIN else "."))
            else:
                s.said = (WARN, "That did not start. Going back to the settings before"); save_settings(key, old); again = restart(key)
                s.said = (BAD, ("The settings before are back. " if again is None else "The settings before are back, but Pyroclast does not start with them either. ") + "Reason: " + re.sub(r"\x1b\[[0-9;]*m", "", why))
        except OSError as e: s.said = (BAD, f"That did not work: {e}")
        finally: s.working = False; S.gone = None if S.proc else time.time()

    def frame(s, t):
        out = banner(t, S.gpu.get("load", 0) / 100, s.working) + [""]
        if not s.rows:
            out += panel("Settings", [c(TEXT, f"Settings can be changed here when {os.path.basename(SCRIPT)}{' or opencode' if WIN else ''} has started the model."), c(DIM, "Now nothing runs, or Pyroclast was started in another way.")], W)
        else:
            lines = []
            for i, (o, name, vals, _) in enumerate(s.rows):
                here, was, now = i == s.at, s.value(o, vals, s.old), s.value(o, vals, s.new); idle = o == "kv-window" and "kv-spill" not in s.new
                col = DIM if idle else WARN if "not exact" in now else FLAME if o in s.new else TEXT
                mark = c(WARN, f"was: {was}") if now != was else c(DIM, "needs old chat parts in RAM") if idle and o in s.new else c(TITLE, "chosen by you") if o in s.new else ""
                lines.append(c(FLAME, "► " if here else "  ") + c(NAME if here else DIM if idle else TEXT, f"{name:<26}", here) + (c(FLAME, "◄ ") if here else "  ") + c(col, now, here) + (c(FLAME, " ►") if here else "") + " " * max(1, 28 - len(now) - (2 if here else 0)) + mark)
            out += panel(f"Settings for {NAMES[s.key]}", lines, W, right=c(DIM, "kept for each model"))
            out += panel(s.rows[s.at][1], [c(TEXT, x) for x in (textwrap.wrap(s.rows[s.at][3], W - 6) + ["", "", ""])[:3]], W)
        col, said = s.said; wait = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[int(t * 10) % 10] + " " if s.working else ""
        if s.working: said += f", {time.time() - s.began:.0f} s"
        text = textwrap.wrap(said, W - 4)[:3]; out += [" " + c(col, wait + x) for x in text]
        out = [fit(x, W) for x in out[:H - 1]]; out += [" " * W] * (H - 1 - len(out))
        def hint(k, what): return c(FLAME, k, True) + c(DIM, " " + what + "    ")
        return out + [fit(" " + (hint("Up Down", "choose") + hint("Left Right", "change") + hint("Enter", "apply and restart the model") + hint("R", "all automatic") if s.rows and not s.working else "") + hint("Esc", "back"), W)]


def pressed():
    """The key that was pressed, by name, or None."""
    if not WIN: return pressed_linux()
    if not msvcrt.kbhit(): return None
    k = msvcrt.getwch()
    if k in ("\x00", "\xe0"): return {"H": "up", "P": "down", "K": "left", "M": "right"}.get(msvcrt.getwch(), "")
    return {"\r": "enter", "\x1b": "esc"}.get(k, k.lower())


TYPED = bytearray()


def pressed_linux():
    """The terminal sends arrows as several bytes that begin with Esc."""
    def more(wait):
        if not select.select([0], [], [], wait)[0]: return False
        b = os.read(0, 256)
        if not b: raise SystemExit  # the terminal is gone
        TYPED.extend(b); return True
    if not TYPED and not more(0): return None
    if TYPED[0] == 27:
        while len(TYPED) < 3 and more(.03): pass  # the rest may still be on its way
        if x := re.match(rb"\x1b(?:\[[0-9;?]*|O)([@-~])", bytes(TYPED)):
            del TYPED[:x.end()]; return {b"A": "up", b"B": "down", b"C": "right", b"D": "left"}.get(x[1], "")
        del TYPED[:1]; return "esc"
    n = next((n for lead, n in ((0xF0, 4), (0xE0, 3), (0xC0, 2)) if TYPED[0] >= lead), 1); k = bytes(TYPED[:n]).decode("utf8", "replace"); del TYPED[:n]
    return "enter" if k in "\r\n" else k.lower()


# ---------------------------------------------------------------- the window
def only_one():
    """Something that lasts as long as this window, or None if one is open already."""
    if WIN:
        k = C.WinDLL("kernel32", use_last_error=True); k.CreateMutexW(None, False, "Local\\PyroclastMonitor")
        return C.get_last_error() != 183 or None
    os.makedirs(LOGS, exist_ok=True); f = open(os.path.join(LOGS, "monitor.lock"), "w")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); return f
    except OSError: f.close()


# Terminals and how they open W x H characters and run a command in them. The last two do not say how large they get.
TERMINALS = {"konsole": ["-p", f"TerminalColumns={W}", "-p", f"TerminalRows={H}", "-e"], "gnome-terminal": [f"--geometry={W}x{H}", "--"], "xfce4-terminal": [f"--geometry={W}x{H}", "-x"],
             "mate-terminal": [f"--geometry={W}x{H}", "-x"], "kitty": ["-o", "remember_window_size=no", "-o", f"initial_window_width={W}c", "-o", f"initial_window_height={H}c"],
             "alacritty": ["-o", f"window.dimensions.columns={W}", "-o", f"window.dimensions.lines={H}", "-e"], "foot": [f"--window-size-chars={W}x{H}"],
             "wezterm": ["--config", f"initial_cols={W}", "--config", f"initial_rows={H}", "start", "--"], "xterm": ["-geometry", f"{W}x{H}", "-fa", "Monospace", "-fs", "11", "-e"],
             "ptyxis": ["--new-window", "--"], "x-terminal-emulator": ["-e"]}


def open_terminal():
    """Linux has no console of its own to open: the first terminal that is there and works."""
    if not (f := only_one()): return
    f.close(); mine = os.path.basename(os.environ.get("TERMINAL", ""))
    for name in sorted(TERMINALS, key=lambda n: n != mine):
        if not shutil.which(name): continue
        p = subprocess.Popen([name, *TERMINALS[name], sys.executable, os.path.abspath(__file__)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, cwd=HERE)
        try:
            if p.wait(2) == 0: return  # some hand the window over to a program that runs already
        except subprocess.TimeoutExpired: return
    print("Pyroclast's live display found no terminal to open. In one of your own: python3 tools/monitor.py")


class Terminal:
    """A terminal on Linux: prepared for the picture, and left as it was."""
    def __enter__(s):
        s.before = termios.tcgetattr(0); s.size = None; tty.setcbreak(0); signal.signal(signal.SIGTERM, lambda *_: sys.exit())
        s.send(f"\x1b]0;Pyroclast\x07\x1b[?1049h\x1b[?25l\x1b]11;rgb:17/11/0e\x1b\\\x1b[8;{H};{W}t\x1b[2J"); return s

    def __exit__(s, *_):
        try: termios.tcsetattr(0, termios.TCSADRAIN, s.before); s.send("\x1b[0m\x1b]111\x1b\\\x1b[?25h\x1b[?1049l")
        except (OSError, termios.error): pass  # it was closed

    def send(s, text): sys.stdout.buffer.write(text.encode("utf8")); sys.stdout.buffer.flush()

    def fits(s, screen):
        """Whether the picture fits. After a change of size everything is painted again."""
        size = os.get_terminal_size(1)
        if size != s.size:
            s.size = size; screen.lines = []; s.send(PLAIN + "\x1b[2J")
            if size.columns < W or size.lines < H:
                for i, l in enumerate(("Pyroclast's live display does not fit.", f"It needs {W} x {H} characters, here are {size.columns} x {size.lines}.", "Make the window larger or the letters smaller. Q closes it.")): s.send(f"\x1b[{i + 1};1H{l[:size.columns]}")
        return size.columns >= W and size.lines >= H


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
    if "--open" in sys.argv: return open_window() if WIN else open_terminal()
    if not (one := only_one()): return None if WIN else print("The live display is open already.")  # it picks up the new Pyroclast
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if WIN else 5)
    if WIN: set_up_window(); place_window(int(sys.argv[1]) if len(sys.argv) > 1 else 0); return watch()
    if not (os.isatty(0) and os.isatty(1)): return print("The live display needs a terminal.")
    with Terminal() as t: watch(t)


def watch(terminal=None):
    for f in (watch_server, watch_engine, watch_logs, watch_pc): threading.Thread(target=f, daemon=True).start()
    s, page, shown, t0, bad = Screen(), Settings(), False, time.time(), 0
    while True:
        a = time.time()
        try:
            picture = page.frame(a - t0) if shown else s.frame(a - t0)
            if not terminal or terminal.fits(s): s.paint(picture)
            bad = 0
        except (TypeError, ValueError, ZeroDivisionError, AttributeError):  # the engine changed while the picture was made: the next one is right
            bad += 1
            if bad > 20: raise
        if S.gone and a - S.gone > 30 and not page.working: return
        end = max(time.time() + .02, a + (.125 if S.state in ("reading", "writing", "loading") or page.working else .2))
        while time.time() < end:
            if k := pressed():
                if k == "q" and not page.working: return  # not while a restart may still have to be undone
                if k == "s" and not shown: page.open(); shown = True
                elif k in ("esc", "s"): shown = False
                elif shown: page.press(k)
                break
            time.sleep(.02 if shown else .05)


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: pass
    except Exception:
        import traceback
        with open(os.path.join(LOGS, "monitor.error.log"), "w", encoding="utf8") as f: traceback.print_exc(file=f)
        raise
