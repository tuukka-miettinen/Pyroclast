"""Starts and stops the Pyroclast server on Linux, as pyroclast.ps1 does on Windows. Called by pyroclast.sh:

  ./pyroclast.sh start [MODEL]     http://127.0.0.1:8083/v1 (also 8082); another model that runs is stopped first
  ./pyroclast.sh stop
  ./pyroclast.sh status
  ./pyroclast.sh restart [MODEL]   also when the model runs already: this is how the live display applies new settings

MODEL is nemochonk (the default), qwen4 (8-bit), qwen4-4bit, qwen4-3bit, qwen4-unbound, flash-next, deepseek, muse, muse-int4 or muse-3bit. settings.json holds the settings chosen in the live display (key S), for each
model; they are passed on as options here. Needs nothing but Python; the live display also needs psutil.
"""
import importlib.util, json, os, re, signal, socket, subprocess, sys, time, urllib.error, urllib.request

ROOT = os.path.realpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
EXE, LOGS, PORT = os.path.join(ROOT, "target", "release", "pyroclast"), os.path.join(ROOT, "logs"), 8083
MODELS = {"nemochonk": "NemoChonk Nano 95B MXFP4_MOE", "qwen4": "Qwen4 35B-A3B UD-Q8_K_XL", "qwen4-4bit": "Qwen4 35B-A3B UD-Q4_K_XL", "qwen4-3bit": "Qwen4 35B-A3B UD-Q3_K_XL", "qwen4-unbound": "Qwen4 35B-A3B Unbound v2.0 Q4_K_M-Paired",
          "muse": "Muse Glimmer 1.5 30B Q4_K_M", "muse-int4": "Muse Glimmer 1.5 30B INT4", "muse-3bit": "Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS",
          "flash-next": "Qwen3.8-Flash-Next UD-Q4_K_XL", "deepseek": "DeepSeek V4.1 Flash 1214 GSQ-RCO IQ2_XXS"}
KNOWN = ("ctx", "kv-spill", "kv-window", "kv", "reserve", "card", "ram", "table", "ssd", "park", "eyes", "guess", "swaps", "belt", "chunk", "prefill-cpu-cost", "threads")
# A restart from the live display comes from another terminal, which may not have these. So they are kept from the start before.
KEPT = re.compile(r"(PYROCLAST_(?!MONITOR)|HSA_|HIP_|ROCR_|GPU_|AMD_)\w+|LD_LIBRARY_PATH|PYTHONPATH")
NOTE = os.path.join(LOGS, "start.json")  # the process this script started, and those variables


def say(model, text):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{model}] {text}"; print(line, flush=True)
    with open(os.path.join(LOGS, "start.log"), "a", encoding="utf8") as f: f.write(line + "\n")


def chosen(model):
    """The options from settings.json for this model. Only known names and plain values get through."""
    try:
        with open(os.path.join(ROOT, "settings.json"), encoding="utf-8-sig") as f: mine = json.load(f).get(model) or {}
        return [x for o, v in mine.items() if o in KNOWN and re.fullmatch(r"[\w.]+", str(v)) and (o != "kv-window" or mine.get("kv-spill")) for x in ("--" + o, str(v))]
    except FileNotFoundError: return []
    except (OSError, ValueError, AttributeError): say(model, "settings.json cannot be read and is ignored"); return []


def servers():
    """The servers of this folder on our port: {process id: model}."""
    out = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            exe = os.readlink(f"/proc/{pid}/exe").replace(" (deleted)", "")  # that is what Linux adds after a new build
            with open(f"/proc/{pid}/cmdline", "rb") as f: line = f.read().decode("utf8", "replace").split("\0")[:-1]
        except OSError: continue
        after = lambda o, default: line[line.index(o) + 1] if o in line[:-1] else default
        if exe == EXE and "serve" in line and after("--port", str(PORT)) == str(PORT): out[int(pid)] = after("--model", "nemochonk")
    return out


def health():
    try: b = urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=3).read()
    except urllib.error.HTTPError as e: b = e.read()  # 503 while the model loads
    except OSError: return None
    try: h = json.loads(b); return h if h.get("engine") == "pyroclast" else None
    except (ValueError, AttributeError): return None


def stop():
    for how, tries in ((signal.SIGTERM, 60), (signal.SIGKILL, 20)):
        for pid in servers():
            try: os.kill(pid, how)
            except ProcessLookupError: pass
        for _ in range(tries):
            if not servers(): return True
            time.sleep(.5)
    return False


def open_monitor(model):
    """The live display (tools/monitor.py): one window, however often this is called. PYROCLAST_MONITOR=0 switches it off."""
    if os.environ.get("PYROCLAST_MONITOR") == "0": return
    if not importlib.util.find_spec("psutil"): return say(model, "the live display needs psutil (python3-psutil, or pip install psutil)")
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")): return say(model, "live display: python3 tools/monitor.py in a second terminal")
    subprocess.Popen([sys.executable, os.path.join(ROOT, "tools", "monitor.py"), "--open"], stdin=subprocess.DEVNULL, start_new_session=True)


def start(model, again):
    runs = servers()
    if not again and model in runs.values(): open_monitor(model); say(model, "already running"); return 0
    if not os.path.exists(EXE): say(model, f"not built: {EXE} (run cargo build --release)"); return 1
    env = {k: v for k, v in os.environ.items() if KEPT.fullmatch(k)}
    if again:
        try:
            with open(NOTE, encoding="utf8") as f: env = {**json.load(f)["env"], **env}
        except (OSError, ValueError, KeyError): pass
    if not stop(): say(model, "the old Pyroclast process does not end"); return 1
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0: say(model, f"port {PORT} is used by another program"); return 1
    for f in ("server", "engine"):
        if os.path.exists(f"{LOGS}/{f}.log"): os.replace(f"{LOGS}/{f}.log", f"{LOGS}/{f}.prev.log")
    opts = chosen(model); say(model, f"starting Pyroclast ({MODELS[model]}) on http://127.0.0.1:{PORT}/v1" + (f", settings: {' '.join(opts)}" if opts else ""))
    with open(f"{LOGS}/server.log", "wb") as out, open(f"{LOGS}/engine.log", "wb") as err:  # a session of its own: closing the terminal does not end it
        p = subprocess.Popen([EXE, "serve", "--model", model, *opts], cwd=ROOT, env={**os.environ, **env}, stdin=subprocess.DEVNULL, stdout=out, stderr=err, start_new_session=True)
    with open(os.open(NOTE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf8") as f: json.dump(dict(pid=p.pid, env=env), f)
    open_monitor(model)
    for i in range(300):
        time.sleep(1)
        if p.poll() is not None:
            say(model, f"exited during start (code {p.returncode}); see logs/engine.log")
            with open(f"{LOGS}/engine.log", encoding="utf8", errors="replace") as f: print("".join(f.readlines()[-8:]))
            return 1
        h = health()
        if h and h.get("status") == "ok":
            say(model, f"ready after {i + 1} s (Pyroclast, context {h.get('max_ctx')}" + (f", {h['vram_experts']} of {h['total_experts']} experts in VRAM)" if h.get("total_experts") else ")")); return 0
    say(model, "not ready after 5 min"); return 1


def main():
    do, model = (sys.argv[1:] + ["", ""])[:2]; runs = servers() if os.path.isdir("/proc/self") else {}
    if do not in ("start", "stop", "status", "restart") or model and model not in MODELS: print(__doc__); return 2
    if do == "status":
        h = health(); print(f"running: {', '.join(runs.values())} ({h['status'] if h else 'does not answer'})" if runs else "nothing is running"); return 0
    os.makedirs(LOGS, exist_ok=True)
    if do == "stop": return 0 if stop() else 1
    if not model: model = next((m for m in runs.values() if m in MODELS), "nemochonk") if do == "restart" else "nemochonk"
    return start(model, do == "restart")


if __name__ == "__main__":
    try: sys.exit(main())
    except KeyboardInterrupt: print("Pyroclast goes on by itself; ./pyroclast.sh stop ends it."); sys.exit(130)
