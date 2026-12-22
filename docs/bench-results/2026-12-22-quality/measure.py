"""How close is each engine to a float32 calculation of the same model file? Next-token probabilities after real text.
usage: measure.py texts | run QUANT NAME... | table QUANT...      QUANT: 4bit 8bit      NAME: see RUNS"""
import json, os, queue, re, subprocess, sys, threading, time
from pathlib import Path
import numpy as np
AI = Path(os.environ["AI"]); Q = Path(__file__).resolve().parent; S = Q.parent
G = AI / "models/Qwen4-35B-A3B-GGUF"; V = 248320; N = 500; TOTAL = 3990
TEXTS = ("code", "docs", "chat"); FILES = {"4bit": "UD-Q4_K_XL", "8bit": "UD-Q8_K_XL"}
PYRO = S / "fast/target/release/pyroclast.exe"
rb = AI / "rocm-10.2/bin"
ENV = dict(os.environ, EXACT="Q4_0,Q8_0,MXFP4,NVFP4,Q4_K,Q5_K,Q6_K,BF16,", PATH=f"{Q / 'llama-exact/build/bin'};{rb};{AI / 'rocm-10.2/lib/llvm/bin'};{os.environ['PATH']}", PYTHONUTF8="1")
AV = dict(os.environ, PATH=f"{S / 'avalon-main/build-rocm10/bin'};{rb};{os.environ['PATH']}", GGML_CUDA_MOE_PIN="0", GGML_CUDA_MOE_CACHE_RESERVE_MB="3072")
gguf = lambda q: G / FILES[q] / f"Qwen4-35B-A3B-{FILES[q]}-00001-of-00002.gguf"
ids_file = lambda t: Q / f"{t}.ids"
raw = lambda q, n, t: Q / f"{q}-{n}-{t}.f32"


def chat():
    """Eight answers by Qwen4 itself, written by the official Avalon."""
    sys.path.insert(0, str(S)); keep, sys.argv = sys.argv, ['official_bench.py']; import official_bench as o, urllib.request; sys.argv = keep
    cmd, cwd, env, _, _ = o.avalon("UD-Q4_K_XL"); url = f"http://127.0.0.1:{o.PORT}"
    log = open(Q / "chat-server.log", "w"); p = subprocess.Popen([str(x) for x in cmd], cwd=cwd, env=env, stdout=log, stderr=log)
    post = lambda path, b: json.load(urllib.request.urlopen(urllib.request.Request(url + path, json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
    try:
        end = time.time() + 300
        while True:
            try:
                if json.load(urllib.request.urlopen(url + "/health", timeout=3)).get("status") == "ok": break
            except OSError: pass
            if p.poll() is not None or time.time() > end: sys.exit("Avalon did not start")
            time.sleep(1)
        m = []
        for x in ("Why is the sky blue, but red in the evening?", "I have 40 minutes, two eggs, rice and some old vegetables. What can I cook, step by step?", "Write a short story about a lighthouse keeper who finds a letter.",
                  "Explain how a hash table works to someone who only knows lists.", "What were the main causes of the First World War?", "A train leaves at 14:10 and drives 230 km at 92 km/h, with a stop of 12 minutes. When does it arrive? Show the steps.",
                  "Help me write a friendly email that moves a meeting from Tuesday to Thursday.", "Compare renting and buying a home: what should I think about?"):
            m.append(dict(role="user", content=x))
            m.append(dict(role="assistant", content=post("/v1/chat/completions", dict(messages=m, max_tokens=900, temperature=0.7, seed=1, chat_template_kwargs=dict(enable_thinking=False)))["choices"][0]["message"]["content"]))
        return post("/apply-template", dict(messages=m + [dict(role="user", content="Thank you!")]))["prompt"]
    finally: p.kill(); p.wait(); log.close()


def markers():
    """Numbers of the chat's control tokens, from the model file."""
    import struct
    b = open(gguf("4bit"), "rb"); r = b.read; u32 = lambda: struct.unpack("<I", r(4))[0]; u64 = lambda: struct.unpack("<Q", r(8))[0]; s = lambda: r(u64())
    r(8); u64(); size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    for _ in range(u64()):
        k, t = s(), u32()
        if t == 8: s()
        elif t == 9:
            e, n = u32(), u64()
            if e != 8: r(size[e] * n); continue
            v = [s() for _ in range(n)]
            if k == b"tokenizer.ggml.tokens": return {x: v.index(x.encode()) for x in ("<|im_start|>", "<|im_end|>", "<think>", "</think>")}
        else: r(size[t])


def texts():
    L = AI / "llama.cpp"
    src = dict(code=(L / "src/llama-kv-cache.cpp").read_text("utf8")[6000:], docs=(L / "docs/autoparser.md").read_text("utf8"),
               chat=(Q / "chat.txt").read_text("utf8") if (Q / "chat.txt").exists() and (Q / "chat.txt").stat().st_size else chat())
    marks = markers()
    for k, t in src.items():
        (Q / f"{k}.txt").write_text(t, "utf8")
        ids = []
        for part in re.split(r"(<\|im_start\|>|<\|im_end\|>|</?think>)", t.replace("\r\n", "\n")) if k == "chat" else [t]:
            if part in marks: ids.append(marks[part]); continue
            if not part: continue
            (Q / "part.txt").write_bytes(part.encode("utf8"))
            ids += [int(x) for x in re.findall(r"\d+", subprocess.run([PYRO, "tokens", "--model", gguf("4bit"), "--file", Q / "part.txt"], env=ENV, capture_output=True, text=True, encoding="utf8", check=True).stdout)]
        print(k, len(ids), "tokens, the first", TOTAL, "are used:", ids[:12]); ids = ids[:TOTAL]; assert len(ids) == TOTAL
        ids_file(k).write_text(",".join(map(str, ids)))


def tool(exe, q, name, mode, env, *args):
    jobs = Q / f"jobs-{q}-{name}.txt"; jobs.write_text("".join(f"{ids_file(t)}\t{TOTAL - N}\t{mode}\t{raw(q, name, t)}\n" for t in TEXTS if not (raw(q, name, t).exists() and raw(q, name, t).stat().st_size == N * V * 4)))
    with open(Q / f"{q}-{name}.log", "w") as log: subprocess.run([exe, jobs, "-m", gguf(q), "--parallel", "1", *args], env=env, stdout=log, stderr=log, check=True, timeout=1500)


def pyro(q, name, mode, *args):
    for t in TEXTS:
        out = Q / f"{q}-{name}-{t}"
        with open(Q / f"{q}-{name}.log", "w") as log:
            subprocess.run([PYRO, "logits", "--model", gguf(q), "--ids", ids_file(t), "--from", str(TOTAL - N), "--mode", mode, "--out", out, *args], env=ENV, stdout=log, stderr=log, check=True, timeout=600)
        os.replace(f"{out}.{mode}", raw(q, name, t))


def strata(q, name, *change):
    """The official engine, one request per position: it writes the first token's logits itself (STRATA_DUMP_FIRST_LOGITS)."""
    iso = S / "strata037/iso"; c = json.load(open(iso / f"install/strata-qwen4-35b-a3b-{FILES[q].lower()}.json", encoding="utf8")); a = list(c["args"])
    for k, v in zip(change[::2], change[1::2]): a[a.index(k) + 1] = v
    one = Q / f"{q}-{name}-one.f32"; exe = iso / "Local/Strata/components/shapes/q4_lite/engine/0.1.89-windows-x86_64-hip/strata.exe"
    log = open(Q / f"{q}-{name}.log", "w")
    p = subprocess.Popen([exe, *a, "--serve"], cwd=c["cwd"], env=dict(ENV, STRATA_DUMP_FIRST_LOGITS=str(one)), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, encoding="utf8")
    lines = queue.Queue(); threading.Thread(target=lambda: [lines.put(x) for x in p.stdout] and None or lines.put(None), daemon=True).start()
    def until(word, limit):
        end = time.time() + limit
        while True:
            x = lines.get(timeout=max(0.1, end - time.time()))
            if x is None: sys.exit(f"Strata ended, see {log.name}")
            if x.startswith("ERR"): sys.exit(x)
            if x.startswith(word): return x
            log.write(x)
    try:
        until("READY", 400); n = 0
        for t in TEXTS:
            ids = ids_file(t).read_text().split(",")
            with open(raw(q, name, t), "wb") as out:
                for k in range(TOTAL - N + 1, TOTAL + 1):
                    p.stdin.write(f"GEN 1 {','.join(ids[:k])}\n"); p.stdin.flush(); until("DONE", 120)
                    f = Path(f"{one}.{n}"); n += 1; b = f.read_bytes(); assert len(b) == V * 4, len(b); out.write(b); f.unlink()
    finally: p.kill(); p.wait(); log.close()


A = "-c 524288 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0".split(); A16 = "-c 65536 -b 32768 -ub 32768 -fa on -ctk f16 -ctv f16".split()
RUNS = {
    "exact": lambda q, n: tool(Q / "rawlogits-exact.exe", q, n, "prompt", ENV, *"-c 8192 -b 4096 -ub 512 -fa off -ctk f32 -ctv f32 --no-warmup --fit off -t 16".split()),
    "exact-again": lambda q, n: tool(Q / "rawlogits-exact.exe", q, n, "prompt", ENV, *"-c 8192 -b 4096 -ub 96 -fa on -ctk f32 -ctv f32 --no-warmup --fit off -t 16".split()),
    "pyro-write": lambda q, n: pyro(q, n, "decode"), "pyro-read": lambda q, n: pyro(q, n, "prefill"),
    "avalon-write": lambda q, n: tool(Q / "rawlogits-avalon.exe", q, n, "decode", AV, *A), "avalon-read": lambda q, n: tool(Q / "rawlogits-avalon.exe", q, n, "prompt", AV, *A),
    "avalon16-write": lambda q, n: tool(Q / "rawlogits-avalon.exe", q, n, "decode", AV, *A16), "avalon16-read": lambda q, n: tool(Q / "rawlogits-avalon.exe", q, n, "prompt", AV, *A16),
    "strata": lambda q, n: strata(q, n), "strata16": lambda q, n: strata(q, n, "--kv", "fp16", "--max-context", "65536"),
}


def lp(x): x = x.astype(np.float64); x -= x.max(-1, keepdims=True); return x - np.log(np.exp(x).sum(-1, keepdims=True))


def score(q, name):
    out = {}
    for t in TEXTS:
        ids = np.array([int(x) for x in ids_file(t).read_text().split(",")])[TOTAL - N:]
        a, b = (np.memmap(raw(q, n, t), np.float32, "r").reshape(-1, V) for n in ("exact", name)); assert len(a) == len(b) == N, (len(a), len(b))
        kl, same, nll = [], [], []
        for i in range(0, N, 50):
            x, y = lp(a[i:i + 50]), lp(b[i:i + 50]); kl += list((np.exp(x) * (x - y)).sum(-1)); same += list(x.argmax(-1) == y.argmax(-1))
            nx = ids[i + 1:i + 51]; nll += list(-y[np.arange(len(nx)), nx])
        out[t] = dict(kl=[float(v) for v in kl], same=[bool(v) for v in same], nll=[float(v) for v in nll])
    json.dump(out, open(Q / f"score-{q}-{name}.json", "w"))


def busy(): return re.findall(r"(?im)^((?:strata|llama-server|pyro|rawlogits)[\w-]*)\.exe", subprocess.run(["tasklist"], capture_output=True, text=True).stdout)


def run(q, names):
    for n in names:
        if busy(): sys.exit(f"an engine is running: {busy()}")
        t0 = time.time(); RUNS[n](q, n); t1 = time.time(); score(q, n)
        if n != "exact": [os.remove(raw(q, n, t)) for t in TEXTS]
        table([q], [n]); print(f"   ({t1 - t0:.0f} s, scored in {time.time() - t1:.0f} s)", flush=True)


def table(qs, only=None):
    for q in qs:
        ref = json.load(open(Q / f"score-{q}-exact.json")); base = np.concatenate([ref[t]["nll"] for t in TEXTS])
        for n in only or [n for n in RUNS if (Q / f"score-{q}-{n}.json").exists()]:
            d = json.load(open(Q / f"score-{q}-{n}.json")); kl = np.concatenate([d[t]["kl"] for t in TEXTS]); same = np.concatenate([d[t]["same"] for t in TEXTS]); nll = np.concatenate([d[t]["nll"] for t in TEXTS]); e = nll - base
            print(f"{q} {n:15} same word {same.sum():4}/{len(same)} ({', '.join(f'{t} {sum(d[t]["same"])}' for t in TEXTS)}) | KL mean {kl.mean():.5f} median {np.median(kl):.5f} 99% {np.quantile(kl, .99):.4f} worst {kl.max():.3f} | "
                  f"surprise {nll.mean():.4f}, against exact {e.mean():+.4f} +- {e.std() / len(e) ** .5:.4f}")


if sys.argv[1] == "texts": texts()
elif sys.argv[1] == "run": run(sys.argv[2], sys.argv[3:])
else: table(sys.argv[2:])
