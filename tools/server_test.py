"""Tests a running Pyroclast server from outside, the way opencode uses it. Prints one line per check."""
import base64, http.client, json, socket, struct, sys, threading, time, urllib.error, urllib.parse, urllib.request, zlib

B = "http://127.0.0.1:8083"
bad = 0
def check(name, ok, info=""):
    global bad
    bad += not ok
    print(("ok      " if ok else "FAILED  ") + name + (f"  | {info}" if info else ""), flush=True)
def get(p, port=8083): return json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}{p}", timeout=10))
def post(body, headers={}, timeout=300):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", **headers})
    try: return 200, json.load(urllib.request.urlopen(r, timeout=timeout))
    except urllib.error.HTTPError as e: return e.code, json.load(e)
def stream(body):
    r = urllib.request.Request(B + "/v1/chat/completions", json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(), {"Content-Type": "application/json"})
    out = {"text": "", "think": "", "calls": [], "finish": None, "usage": None, "timings": None, "done": False}
    for l in urllib.request.urlopen(r, timeout=300):
        l = l.decode("utf8").strip()
        if not l or l.startswith(":"): continue  # SSE comments carry no event
        assert l.startswith("data: "), l
        if l == "data: [DONE]": out["done"] = True; continue
        c = json.loads(l[6:])
        out["usage"] = c.get("usage") or out["usage"]; out["timings"] = c.get("timings") or out["timings"]
        for x in c["choices"]:
            d = x["delta"]
            out["text"] += d.get("content") or ""; out["think"] += d.get("reasoning_content") or ""; out["calls"] += d.get("tool_calls") or []
            out["finish"] = x["finish_reason"] or out["finish"]
    return out
u = lambda t: {"role": "user", "content": t}
T = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
     {"type": "function", "function": {"name": "write_file", "description": "Writes a text file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}}}]

WORDS = ["amber", "birch", "cobalt", "dune", "ember", "fjord", "garnet", "hazel"]
def slots_test():
    """Only with --slots: several chats at once."""
    n = get("/props")["total_slots"]
    if n < 2: return
    def crowd(jobs):
        """Runs them all at the same time; each gets (its result, when its first words came, when it was through)."""
        res = [None] * len(jobs)
        def run(i):
            r = urllib.request.Request(B + "/v1/chat/completions", json.dumps({"temperature": 0, **jobs[i], "stream": True, "stream_options": {"include_usage": True}}).encode(), {"Content-Type": "application/json"})
            o = {"text": "", "calls": [], "first": None, "timings": None, "usage": None}
            for l in urllib.request.urlopen(r, timeout=300):
                if not l.startswith(b"data: {"): continue
                c = json.loads(l[6:]); o["timings"] = c.get("timings") or o["timings"]; o["usage"] = c.get("usage") or o["usage"]
                for x in c["choices"]:
                    d = x["delta"]
                    if d.get("content") or d.get("reasoning_content") or d.get("tool_calls"): o["first"] = o["first"] or time.time()
                    o["text"] += d.get("content") or ""; o["calls"] += d.get("tool_calls") or []
            o["end"] = time.time(); res[i] = o
        ts = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
        [t.start() for t in ts]; [t.join() for t in ts]
        return res
    quiet = {"reasoning_effort": "none"}
    count = lambda i, k=120: {"messages": [u(f"Count from {i * 1000 + 1} to {i * 1000 + k}, separated by single spaces, nothing else.")], "max_tokens": 1500, **quiet}
    right = lambda o, i, k=120: o["text"].split() == [str(i * 1000 + j) for j in range(1, k + 1)]
    r = crowd([count(i) for i in range(1, n + 1)])
    both = min(o["end"] for o in r) - max(o["first"] for o in r)
    check(f"{n} answers at the same time, none mixed up", all(right(o, i + 1) for i, o in enumerate(r)) and both > 0.5, f"all of them wrote together for {both:.1f} s")
    # one more than there are slots: it waits, and the numbers say so
    seen = []; stop = threading.Event()
    def watch():
        while not stop.is_set(): seen.append(get("/stats")); time.sleep(0.05)
    w = threading.Thread(target=watch); w.start(); r = crowd([count(i) for i in range(1, n + 2)]); stop.set(); w.join()
    full = [x for x in seen if x["queued"] == 1 and sum(a["state"] != "idle" for a in x["agents"]) == n]
    check("one more than there are slots waits its turn", all(right(o, i + 1) for i, o in enumerate(r)) and full and max(x["decoding"] for x in seen) <= n and len(seen[0]["agents"]) == n, f"{len(full)} of {len(seen)} looks saw it in the queue")
    # chats that fit together when they begin, and no longer when they have grown: one steps aside and goes on later. Only with a small
    # context (serve --card 12, without --ctx), or it takes too long
    room = get("/health")["max_ctx"]
    if n >= 3 and room <= 200000:
        lines = lambda k, m: f"Notes of group {k}. Their password is {WORDS[k]}-{k}.\n" + "".join(f"The {WORDS[i % 8]} boat meets the {WORDS[i // 8 % 8]} boat near the {WORDS[(i // 64 + k) % 8]} island.\n" for i in range(m))
        per = post({"messages": [u(lines(1, 1000))], "max_tokens": 1, **quiet})[1]["usage"]["prompt_tokens"] / 1000
        size = room // 4096 // 3 * 4096 - 1300
        q = [{"messages": [u(lines(k, int(size / per)) + f"First count from {k * 1000 + 1} to {k * 1000 + 800}, separated by single spaces. Then write the password of the group. Nothing else.")], "max_tokens": 5000, **quiet} for k in (1, 2, 3)]
        seen = []; stop = threading.Event(); w = threading.Thread(target=watch); w.start(); r = crowd(q); stop.set(); w.join()
        good = [o["text"].split()[:800] == [str(k * 1000 + j) for j in range(1, 801)] and f"{WORDS[k]}-{k}" in o["text"] for k, o in enumerate(r, 1)]
        aside = sum(any(a["state"] == "waiting" and a["written"] > 0 for a in x["agents"]) for x in seen)
        check("chats that outgrow the card give way to one another and go on", all(good) and aside > 0, f"{[o['usage']['prompt_tokens'] for o in r]} tokens in a context of {room}; right: {good}; {aside} of {len(seen)} looks saw one aside in the middle of its answer")
    # tools and schemas beside plain text
    towns = ["Oslo", "Lima", "Rome", "Cairo"]
    jobs = [{"messages": [u(f"What is the weather in {t}? Use the tool.")], "tools": T} for t in towns[:max(1, n - 1)]] + [count(7)]
    r = crowd(jobs)
    cities = [json.loads(o["calls"][0]["function"]["arguments"]).get("city") if o["calls"] else None for o in r[:-1]]
    check("tool calls beside other answers", [(c or "").split(",")[0] for c in cities] == towns[:max(1, n - 1)] and right(r[-1], 7) and not r[-1]["calls"], f"asked for {cities}; the count beside them is right: {right(r[-1], 7)}")  # "Rome, Italy" is right too
    # a short question while a long prompt is read, and answers go on meanwhile
    long = "".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(4000))
    res = {}
    a = threading.Thread(target=lambda: res.__setitem__("long", crowd([{"messages": [u("Notes.\nThe password is violet-harbour-52.\n" + long + "What is the password? Only the password.")], **quiet}])[0])); a.start(); time.sleep(0.6)
    o = crowd([count(3, 20)])[0]; a.join()
    check("a short question does not wait for a long prompt", right(o, 3, 20) and "violet-harbour-52" in res["long"]["text"], f"done {res['long']['end'] - o['end']:.1f} s before the long one, {res['long']['usage']['prompt_tokens']} tokens")
    # pictures: each chat sees its own, and one has none
    if get("/health")["vision"]:
        shades = {"red": (220, 20, 20), "blue": (20, 40, 220), "green": (20, 170, 40)}
        names = [list(shades)[i % 3] for i in range(n - 1)]
        def plain(c):
            part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
            return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", 320, 320, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress((b"\0" + bytes(c) * 320) * 320)) + part(b"IEND", b"")).decode()}}
        r = crowd([{"messages": [{"role": "user", "content": [plain(shades[c]), {"type": "text", "text": f"Count from {i * 1000 + 1} to {i * 1000 + 40}, separated by single spaces. Then write the colour of the picture, one word."}]}], "max_tokens": 600, **quiet} for i, c in enumerate(names, 1)] + [count(n)])
        check("pictures in several chats at once, each its own", all(right({"text": " ".join(o["text"].split()[:40])}, i, 40) and c in o["text"].lower() and not any(x in o["text"].lower() for x in shades if x != c) for i, (o, c) in enumerate(zip(r, names), 1)) and right(r[-1], n), str([o["text"].split()[-1] for o in r[:-1]]))
    # one client leaves, the others do not notice; every slot once
    ok = []
    for gone in range(n):
        res = {}
        ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, crowd([count(i + 1, 60)])[0])) for i in range(n) if i != gone]
        k = http.client.HTTPConnection("127.0.0.1", 8083)
        for i in range(n):
            if i == gone: k.request("POST", "/v1/chat/completions", json.dumps({"messages": [u("Write a very long novel.")], "stream": True}), {"Content-Type": "application/json"})
            else: ts[i - (i > gone)].start()
            time.sleep(0.12)
        time.sleep(0.3); k.sock.shutdown(socket.SHUT_RDWR); k.close(); [t.join() for t in ts]
        t = time.time()
        while get("/stats")["active"] and time.time() - t < 20: time.sleep(0.05)
        ok.append(all(right(res[i], i + 1, 60) for i in res) and time.time() - t < 2)
    check("a client that leaves disturbs no other, whichever slot it had", all(ok), str(ok))
    # chats with the same long beginning: read once, though they come together
    shared = {"role": "system", "content": "Rules of the house:\n" + "".join(f"Rule {i}: never say {i * 57 % 9973}.\n" for i in range(900)) + "".join(f"The password for guest {i} is {w}-{i * 7}.\n" for i, w in enumerate(WORDS))}
    r = crowd([{"messages": [shared, u(f"I am guest {i % 8}. What is my password? Only the password.")], **quiet} for i in range(n)])
    new = sorted(o["usage"]["prompt_tokens"] - o["usage"]["prompt_tokens_details"]["cached_tokens"] for o in r)
    check("agents with the same instructions read them once", all(f"{WORDS[i % 8]}-{i % 8 * 7}" in o["text"] for i, o in enumerate(r)) and new[-1] > 5000 and (n < 3 or new[-2] < 3000), f"newly read: {new}")
    # more chats than slots, in turns
    doc2 = lambda k: f"Notes of group {k}. Their password is {WORDS[k % 8]}-{k}, their town is {WORDS[(k + 3) % 8]}ville.\n" + "".join(f"Item {i}: code {k}{i * 7919 % 10007}.\n" for i in range(500))
    q = [{"messages": [u(doc2(k) + "What is their password? Only the password.")], **quiet} for k in range(1, 2 * n + 1)]
    r = crowd(q)
    r2 = crowd([{**x, "messages": x["messages"] + [{"role": "assistant", "content": o["text"]}, u("And their town? Only its name.")]} for x, o in zip(q, r)])
    reused = sum(o["usage"]["prompt_tokens_details"]["cached_tokens"] > 0.9 * o["usage"]["prompt_tokens"] for o in r2)
    check(f"{2 * n} long chats in turns, each knows its own document", all(f"{WORDS[k % 8]}-{k}" in o["text"] for k, o in enumerate(r, 1)) and all(f"{WORDS[(k + 3) % 8]}ville" in o["text"].lower() for k, o in enumerate(r2, 1)), f"{reused} of {2 * n} went on without reading again")
    st = get("/stats"); check("all slots free again", st["active"] == st["queued"] == st["decoding"] == 0 and all(a["state"] == "idle" for a in st["agents"]))
if "--only-slots" in sys.argv:
    slots_test(); print(f"{'ALL CHECKS PASSED' if not bad else f'{bad} CHECKS FAILED'}"); sys.exit(bad > 0)

# what the plugin and the launchers look at
h, h2 = get("/health"), get("/health", 8082)
arch = h2["arch"]  # the test runs against every model
check("health on both ports", h["status"] == "ok" and arch in ("nemochonk", "qwen4", "muse", "deepseek") and h["arch"] == arch and h["shim"] == arch + "-tools", f"{arch}, context {h['max_ctx']}, {h['vram_experts']} experts in VRAM")
check("models", any(n in get("/v1/models")["data"][0]["id"] for n in {"nemochonk": ("NemoChonk",), "qwen4": ("Qwen4", "Qwen3.8"), "muse": ("Muse",), "deepseek": ("DeepSeek",)}[arch]) and get("/v1/models")["data"][0]["id"] == h["model"], h["model"])

# who may ask: programs on this PC, also through a proxy that passes on an address; no web pages
def ask(path, headers):
    k = http.client.HTTPConnection("127.0.0.1", 8083, timeout=10); k.putrequest("GET", path, skip_host=True)
    for x in headers.items(): k.putheader(*x)
    k.endheaders(); r = k.getresponse(); r.read(); return r.status
codes = [ask("/health", x) for x in ({"Host": "localhost:8083"}, {"Host": "192.168.1.5:8080"}, {"Host": "evil.example:8083"}, {"Host": "127.0.0.1:8083", "Origin": "https://evil.example"}, {"Host": "192.168.1.5:8080", "Origin": "http://192.168.1.5:8080"})]
check("web pages refused, proxies served", codes == [200, 200, 403, 403, 403], codes)

# answers
c, r = post({"messages": [u("What is 17 * 23? Answer with the number only.")], "temperature": 0, "reasoning_effort": "none"})
check("short answer without reasoning", c == 200 and "391" in r["choices"][0]["message"]["content"] and "reasoning_content" not in r["choices"][0]["message"], r["choices"][0]["message"]["content"][:60])
s = stream({"messages": [{"role": "system", "content": "Answer briefly."}, u("Why is the sky blue? Use one emoji and the word café.")], "reasoning_effort": "low", "seed": 3})
check("streamed answer with reasoning", s["done"] and s["finish"] == "stop" and s["think"] and s["text"] and s["usage"]["completion_tokens"] > 10 and "\ufffd" not in s["text"], s["text"][:110].replace("\n", " "))
st = get("/stats")
d = s["timings"]
check("drafted tokens reported", 0 < d["draft_n_accepted"] <= d["draft_n"] and d["draft_n_accepted"] < d["predicted_n"], f"{d['draft_n_accepted']} of {d['draft_n']} right, {d['predicted_n']} written")
check("stats", st["active"] == 0 and st["decoding"] == 0 and st["tokens_total"] > 10 and st["last"]["predicted_n"] > 0)

# tools: a whole round trip
m = [u("What is the weather in Oslo and in Lima? Use the tool for both.")]
s = stream({"messages": m, "tools": T, "temperature": 0})
args = [json.loads(x["function"]["arguments"]) for x in s["calls"]]
check("tool calls", s["finish"] == "tool_calls" and [a.get("city") for a in args] == ["Oslo", "Lima"] and [x["index"] for x in s["calls"]] == [0, 1] and len({x["id"] for x in s["calls"]}) == 2, str(args))
m += [{"role": "assistant", "content": s["text"], "reasoning_content": s["think"], "tool_calls": s["calls"]}] + [{"role": "tool", "tool_call_id": x["id"], "content": t} for x, t in zip(s["calls"], ["-3 C, snow", "24 C, sunny"])]
s = stream({"messages": m, "tools": T, "temperature": 0})
check("answer from the tool results", s["finish"] == "stop" and "3" in s["text"] and "24" in s["text"], s["text"][:110].replace("\n", " "))
again = 25 if arch == "muse" else 5 if h["model"].startswith("Qwen3.8") else 0  # Flash-Next has more marks around a tool's result; Muse writes the end of an earlier answer differently into the chat, so a little more is read again
unread = lambda s: s["usage"]["prompt_tokens"] - s["usage"]["prompt_tokens_details"]["cached_tokens"]
check("earlier part of the chat reused", unread(s) < 40 + again, f"read {unread(s)} of {s['usage']['prompt_tokens']} tokens")
# opencode sends tool arguments back without the spaces the model wrote
# at temperature 0 a file with few bits can think about one verse for ever (NemoChonk IQ3_S does, in full precision too): then once more with some chance
for t in (0, 0.7):
    w = stream({"messages": [u("Write a file poem.txt with a poem of 20 lines about rain.")], "tools": T, "temperature": t, "seed": 1, "max_tokens": 3000})
    if w["calls"]: break
back = [{**c, "function": {**c["function"], "arguments": json.dumps(json.loads(c["function"]["arguments"]), separators=(",", ":"), ensure_ascii=False)}} for c in w["calls"]]
changed = [c["function"]["arguments"] for c in back] != [c["function"]["arguments"] for c in w["calls"]]
s = stream({"messages": [u("Write a file poem.txt with a poem of 20 lines about rain."), {"role": "assistant", "content": w["text"], "reasoning_content": w["think"], "tool_calls": back}, {"role": "tool", "tool_call_id": w["calls"][0]["id"], "content": "Created."}], "tools": T, "temperature": 0})
check("an answer sent back with other spaces is not read again", changed and w["usage"]["completion_tokens"] > 100 and unread(s) < 15 + again, f"wrote {w['usage']['completion_tokens']}, then read {unread(s)} tokens")
rules = {"role": "system", "content": "You are a test. Rules:\n" + "".join(f"Rule {i}: never say {i * 31 % 997}.\n" for i in range(300))}
n1 = stream({"messages": [rules, u("Say hi.")], "max_tokens": 30}); stream({"messages": [u("Something else entirely?")], "max_tokens": 10}); n2 = stream({"messages": [rules, u("Name a colour.")], "max_tokens": 30})
check("a new chat does not read the same instructions again", unread(n1) > 2000 and unread(n2) < 40, f"read {unread(n1)}, then {unread(n2)} tokens")
s = stream({"messages": [u("Write a Python file fizz.py with a fizzbuzz function, 3 unit tests, and a docstring containing \"quotes\" and a backslash \\.")], "tools": T, "temperature": 0.7, "seed": 1})
a = json.loads(s["calls"][0]["function"]["arguments"]) if s["calls"] else {}
why = ""
try: compile(a.get("content", "("), "fizz", "exec"); good = True
except SyntaxError as e:
    good = False
    lines = a.get("content", "").splitlines()
    why = f"; line {e.lineno}: {e.msg}: {lines[e.lineno - 1] if e.lineno and e.lineno <= len(lines) else ''!r}"
    open("server_test_fizz.py", "w", encoding="utf8").write(a.get("content", ""))
check("a whole file as tool argument is valid Python", good, f"{len(a.get('content', ''))} characters{why}")
# not asked for, but with a city to use: with none, the argument is a near tie that the smallest rounding difference flips
c, r = post({"messages": [u("Hello there! I fly to Paris tomorrow.")], "tools": T, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}, "max_tokens": 60, "temperature": 0})
check("forced tool", c == 200 and r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather" and r["choices"][0]["finish_reason"] == "tool_calls")
c, r = post({"messages": [u("Weather in Rome?")], "tools": T, "tool_choice": "required", "temperature": 0})
check("required tool", c == 200 and r["choices"][0]["message"]["tool_calls"][0]["function"]["name"] == "get_weather")
if arch in ("nemochonk", "qwen4", "deepseek"):
    # Even without tool schemas NemoChonk sometimes emits a tool call on this request.
    system = ("[DELTA-1-3-0] You are a coding agent working in an existing Python and Rust project. "
              "Preserve unrelated code, indentation and blank lines. In tool results, strip the line "
              "number and its separator when reproducing a file.")
    goal = ("Write a JavaScript moving median implementation for streaming numeric data. Use two heaps "
            "and include randomized tests, memory and time complexity. Show a complete file.")
    s = stream({"messages": [{"role": "system", "content": system}, u(goal)], "tools": T,
                "tool_choice": "none", "reasoning_effort": "none", "seed": 71, "temperature": 0, "max_tokens": 96})
    check("tool_choice none keeps a coding answer in text", s["done"] and not s["calls"] and
          s["finish"] in ("stop", "length") and bool(s["text"].strip()))

# limits and errors
c, r = post({"messages": [u("Count from 1 to 50, separated by spaces.")], "stop": ["12"], "temperature": 0, "reasoning_effort": "none"})
check("stop string", r["choices"][0]["message"]["content"].rstrip().endswith("11") and r["choices"][0]["finish_reason"] == "stop", r["choices"][0]["message"]["content"][-12:])
c, r = post({"messages": [u("Tell me a story.")], "max_tokens": 20})
check("length limit", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 20)
check("wrong requests get error 400", [post(x)[0] for x in ({}, {"messages": []}, {"messages": [u("x")], "temperature": "hot"}, {"messages": [{"role": "alien", "content": "x"}]}, {"messages": [u("x")], "n": 2}, {"messages": [u("x")], "response_format": {"type": "xml"}},
    {"messages": [u("x")], "response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "array", "uniqueItems": True}}}}, {"messages": [u("x")], "frequency_penalty": 9})] == [400] * 8)
check("web pages from elsewhere are refused", post({"messages": [u("x")]}, {"Origin": "https://example.com"})[0] == 403 and post({"messages": [u("x")]}, {"Host": "evil.example"})[0] == 403)
c, r = post({"messages": [u("word " * (h["max_ctx"] + 50000))]})
check("too long a prompt", c == 400 and "exceeds the available context size" in r["error"]["message"], r["error"]["message"][:80])
# a limit for the thoughts
puzzle = {"messages": [u("Three friends share 47 sweets so that each gets a different prime number of them. How many ways are there? Think it through carefully.")], "temperature": 0, "max_tokens": 900, "reasoning_effort": "high"}
if arch == "muse": check("a limit for the thoughts is taken as an effort", post({**{k: v for k, v in puzzle.items() if k != "reasoning_effort"}, "reasoning_budget_tokens": 40})[0] == 200)
else:
    most = lambda n: post({**puzzle, "reasoning_budget_tokens": n, "max_tokens": 300})[1]["choices"][0]["message"]
    a, z = most(40), most(0)
    check("a limit for the thoughts", 20 < len(a["reasoning_content"]) < 400 and len(a["content"]) > 5 and not z.get("reasoning_content", "").strip() and len(z["content"]) > 5, f"{len(a['reasoning_content'])} characters of thought, then: " + a["content"][:60].replace("\n", " "))
    a, z = stream({**puzzle, "max_tokens": 200}), stream({**puzzle, "max_tokens": 200, "reasoning_budget_tokens": 100000})
    check("a limit that is not reached changes nothing", (a["text"], a["think"]) == (z["text"], z["think"]) or arch == "deepseek", f"{len(a['think'])} characters of thought")
    check("wrong limits get error 400", [post({**puzzle, "reasoning_budget_tokens": x})[0] for x in (-2, 1.5, "many")] == [400] * 3)

# OpenAI's Responses API
def responses(body, port=8083):
    r = urllib.request.Request(B + "/v1/responses", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try: f = urllib.request.urlopen(r, timeout=300)
    except urllib.error.HTTPError as e: return e.code, json.load(e)
    if not body.get("stream"): return 200, json.load(f)
    ev = [json.loads(l[6:]) for l in f.read().decode("utf8").splitlines() if l.startswith("data: ")]
    return ev, ev[-1].get("response")
said = lambda r: "".join(p["text"] for o in r["output"] if o["type"] == "message" for p in o["content"])
c, r = responses({"instructions": "Answer with the number only.", "input": "What is 17 * 23?", "temperature": 0, "reasoning": {"effort": "low"}, "previous_response_id": None})
k = r["usage"]
check("responses: an answer", c == 200 and r["status"] == "completed" and "391" in said(r) and k["total_tokens"] == k["input_tokens"] + k["output_tokens"] and (k["output_tokens_details"]["reasoning_tokens"] > 0) == any(o["type"] == "reasoning" for o in r["output"]), f"{said(r)[:40]!r}, {k['output_tokens_details']['reasoning_tokens']} of {k['output_tokens']} tokens thought")
flat = [{"type": "function", **t["function"]} for t in T]
m = [{"role": "user", "content": [{"type": "input_text", "text": "What is the weather in Oslo? Use the tool."}]}]
ev, r = responses({"input": m, "tools": flat, "temperature": 0, "stream": True})
calls = [o for o in r["output"] if o["type"] == "function_call"]
check("responses: a streamed tool call", [e["sequence_number"] for e in ev] == list(range(len(ev))) and ev[-1]["type"] == "response.completed" and [json.loads(o["arguments"]) for o in calls] == [{"city": "Oslo"}], f"{len(ev)} events")
ev, r = responses({"input": m + r["output"] + [{"type": "function_call_output", "call_id": calls[0]["call_id"], "output": "-3 C, snow"}], "tools": flat, "temperature": 0, "stream": True})
k = r["usage"]
check("responses: the answer from its result, the chat not read again", "3" in said(r) and "".join(e["delta"] for e in ev if e["type"] == "response.output_text.delta") == said(r) and k["input_tokens"] - k["input_tokens_details"]["cached_tokens"] < 70, f"read {k['input_tokens'] - k['input_tokens_details']['cached_tokens']} of {k['input_tokens']} tokens; " + said(r)[:70].replace("\n", " "))
c, r = responses({"input": "Ada Lovelace was 36 years old and lived in London. Put that into the fields name, age and city.", "temperature": 0, "text": {"format": {"type": "json_schema", "name": "p", "schema": {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"], "additionalProperties": False}}}})
check("responses: JSON by a schema", c == 200 and json.loads(said(r)) == {"name": "Ada Lovelace", "age": 36, "city": "London"})
c, r = responses({"input": "Tell me a story.", "max_output_tokens": 20})
check("responses: limits and errors", r["status"] == "incomplete" and r["usage"]["output_tokens"] == 20 and [responses(x)[0] for x in ({}, {"input": "x", "previous_response_id": "resp_1"}, {"input": [{"type": "item_reference", "id": "x"}]})] == [400] * 3)
one = get("/v1/models/" + urllib.parse.quote(h["model"]))
check("model details", one == get("/v1/models")["data"][0] and one["meta"]["n_ctx"] == one["max_model_len"] == get("/v1/context")["n_ctx"] == h["max_ctx"] and ("image" in one["architecture"]["input_modalities"]) == h["vision"])

# answers that must be JSON
text = lambda r: r["choices"][0]["message"]["content"]
def form(schema): return {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": schema}}
def fits(v, s):
    """Just enough of JSON Schema for the schemas below."""
    if "enum" in s: return v in s["enum"]
    t = s["type"]
    if t == "object": return isinstance(v, dict) and all(k in v for k in s["required"]) and all(k in s["properties"] and fits(x, s["properties"][k]) for k, x in v.items())
    if t == "array": return isinstance(v, list) and s.get("minItems", 0) <= len(v) <= s.get("maxItems", 1e9) and all(fits(x, s["items"]) for x in v)
    if t == "string": return isinstance(v, str) and len(v) <= s.get("maxLength", 1e9)
    return isinstance(v, int if t == "integer" else (int, float)) and s.get("minimum", -1e99) <= v <= s.get("maximum", 1e99)
person = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}}, "required": ["name", "age", "city"], "additionalProperties": False}
odd = {"type": "object", "properties": {"mood": {"enum": ["calm", "wild"]}, "score": {"type": "number", "minimum": 0.5, "maximum": 2}, "lines": {"type": "array", "minItems": 3, "maxItems": 4, "items": {"type": "string", "maxLength": 25}}, "year": {"type": "integer", "minimum": 1990, "maximum": 1999}}, "required": ["mood", "score", "lines", "year"], "additionalProperties": False}
c, r = post({"messages": [u("Ada Lovelace was 36 years old and lived in London. Put that into the fields name, age and city.")], "temperature": 0, "response_format": form(person)})
check("JSON by a schema", c == 200 and json.loads(text(r)) == {"name": "Ada Lovelace", "age": 36, "city": "London"}, text(r).replace("\n", " "))
out = []
for i, (t, e) in enumerate([(0, "none"), (0.7, "none"), (1.0, "low"), (1.5, "none"), (0.7, "low")]):
    s = stream({"messages": [u("Write a short poem about the sea. No JSON, just the poem!")], "temperature": t, "seed": i, "reasoning_effort": e, "response_format": form(odd), "max_tokens": 3000})
    try: v = json.loads(s["text"])
    except ValueError: v = None
    out.append(v is not None and fits(v, odd) and s["finish"] == "stop" and (e == "none") == (not s["think"]))
check("the schema holds even against the wish for a poem", all(out), s["text"].replace("\n", " ")[:150])
c, r = post({"messages": [u("List three fruits with their colours.")], "temperature": 0.7, "seed": 5, "response_format": {"type": "json_object"}})
check("any JSON object", c == 200 and isinstance(json.loads(text(r)), dict), text(r).replace("\n", " ")[:100])
s = stream({"messages": [u("What is the weather in Oslo? Use the tool.")], "tools": T, "temperature": 0, "response_format": form(person)})
check("a tool call is still possible instead", s["finish"] == "tool_calls" and json.loads(s["calls"][0]["function"]["arguments"]) == {"city": "Oslo"})

# penalties
echo = {"messages": [u("Write the word echo 150 times, separated by spaces. Nothing else.")], "temperature": 0, "max_tokens": 200, "reasoning_effort": "none"}
n = {k: text(post({**echo, **x})[1]).split().count("echo") for k, x in {"none": {}, "zero": {"frequency_penalty": 0, "repeat_penalty": 1}, "frequency": {"frequency_penalty": 1.5}, "presence": {"presence_penalty": 2}, "repeat": {"repeat_penalty": 1.8}, "vllm": {"repetition_penalty": 1.8}}.items()}
check("penalties stop repetition, zero changes nothing", n["none"] == n["zero"] > 80 and n["frequency"] < 60 and n["repeat"] < 60 and n["vllm"] < 60, str(n))

# pictures
def picture(w, h, colour):
    rows = b"".join(b"\0" + b"".join(bytes(colour(x, y)) for x in range(w)) for y in range(h))
    part = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\n" + part(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + part(b"IDAT", zlib.compress(rows)) + part(b"IEND", b"")).decode()}}
say = lambda *p: {"role": "user", "content": [{"type": "text", "text": x} if isinstance(x, str) else x for x in p]}
RED, BLUE, GREEN, WHITE = (220, 20, 20), (20, 20, 220), (20, 160, 40), (255, 255, 255)
if h["vision"]:
    halves = picture(280, 280, lambda x, y: RED if x < 140 else BLUE)
    disc = picture(280, 280, lambda x, y: GREEN if (x - 140) ** 2 + (y - 140) ** 2 < 8100 else WHITE)
    ask1 = say(halves, "Which colour is the left half and which the right half? Answer as: left, right")
    a = stream({"messages": [ask1], "temperature": 0}); t = a["text"].lower()
    check("sees a picture", "red" in t and "blue" in t and t.index("red") < t.index("blue"), f"{a['usage']['prompt_tokens']} tokens in {a['timings']['prompt_ms']:.0f} ms: " + a["text"][:80].replace("\n", " "))
    a2 = stream({"messages": [ask1, {"role": "assistant", "content": a["text"], "reasoning_content": a["think"]}, u("And which colour is missing to have red, green and blue?")], "temperature": 0})
    check("goes on talking about a picture without reading it again", "green" in a2["text"].lower() and unread(a2) < 40, f"read {unread(a2)} of {a2['usage']['prompt_tokens']} tokens")
    b = stream({"messages": [say(disc, "Which shape and colour is in the picture?")], "temperature": 0}); t = b["text"].lower()
    check("another picture of the same size is not mixed up with it", "green" in t and ("circle" in t or "disc" in t or "dot" in t), b["text"][:80].replace("\n", " "))
    both = stream({"messages": [say("First:", halves, "Second:", disc, "In which of the two pictures, first or second, is there something round? One word.")], "temperature": 0})
    check("two pictures in one message", "second" in both["text"].lower(), both["text"][:60])
    s = stream({"messages": [u("Take a screenshot with the tool."), {"role": "assistant", "tool_calls": [{"id": "s1", "type": "function", "function": {"name": "screenshot", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "s1", "content": [{"type": "text", "text": "Done."}, disc]}, u("Which colour is the shape on it? One word.")], "temperature": 0})
    check("a picture from a tool", "green" in s["text"].lower(), s["text"][:60])
check("damaged pictures and links get error 400", not h["vision"] or [post({"messages": [say({"type": "image_url", "image_url": {"url": x}}, "?")]})[0] for x in ("data:image/png;base64,AAAA", "https://example.com/a.png")] == [400] * 2)

# a client that leaves: while writing, and while a long prompt is read
def leave(body, wait):
    k = http.client.HTTPConnection("127.0.0.1", 8083); k.request("POST", "/v1/chat/completions", json.dumps({**body, "stream": True}), {"Content-Type": "application/json"}); time.sleep(wait)
    k.sock.shutdown(socket.SHUT_RDWR) if k.sock else None; k.close()
    t = time.time()
    while get("/stats")["active"] and time.time() - t < 60: time.sleep(0.1)
    return time.time() - t
t = leave({"messages": [u("Write a very long novel.")]}, 2)
check("client leaves while the answer is written", t < 3, f"free after {t:.1f} s")
t = leave({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(5000)))]}, 1.5)
check("client leaves while a long prompt is read", t < 12, f"free after {t:.1f} s")
s = stream({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range(5000)) + "\nWhat is the value in line 4321? And in line 77?")], "temperature": 0})
check("the cancelled prompt sent again is read correctly", all(str(i * 7919 % 10007) in s["text"] for i in (4321, 77)), f"{s['usage']['prompt_tokens_details']['cached_tokens']} of {s['usage']['prompt_tokens']} tokens reused; " + s["text"][:90].replace("\n", " "))
s = stream({"messages": [u("".join(f"Line {i}: value {i * 7919 % 10007}.\n" for i in range({"nemochonk": 430, "qwen4": 280, "muse": 390, "deepseek": 430}[arch])) + "\nIgnore the lines. Count from 1 to 250, separated by single spaces, nothing else.")], "temperature": 0, "reasoning_effort": "none"})
n0, n1 = s["usage"]["prompt_tokens"], s["usage"]["total_tokens"]
check("context grows while writing", s["text"].split() == [str(i) for i in range(1, 251)] and n0 < 4096 < n1, f"{n0} to {n1} tokens")

# two conversations in turns: each must continue from its own state with exactly the text it would have had alone
doc = lambda k: f"Notes of group {k}.\n" + "".join(f"Item {i}: code {k}{i * 7919 % 10007}, owner {['Ana', 'Bo', 'Cy', 'Di'][i * k % 4]}.\n" for i in range(700))
ask = lambda k, q: {"messages": [u(doc(k) + q)], "temperature": 0, "max_tokens": 300}
def turn(k, before): return {**ask(k, "Who owns item 5?"), "messages": [u(doc(k) + "Who owns item 5?"), {"role": "assistant", "content": before["text"], "reasoning_content": before["think"]}, u("And what is the code of item 650? Then list the codes and owners of items 640 to 649.")]}
a1 = stream(ask(1, "Who owns item 5?")); alone = stream(turn(1, a1)) # this one never left the engine
b1 = stream(ask(2, "Who owns item 5?")); a2 = stream(turn(1, a1)); b2 = stream(turn(2, b1))
ca, cb = (x["usage"]["prompt_tokens_details"]["cached_tokens"] for x in (a2, b2))
check("switching between two long chats keeps both", min(ca, cb) > 0.98 * a2['usage']['prompt_tokens'], f"reused {ca} and {cb} of {a2['usage']['prompt_tokens']} tokens, ready in {a2['timings']['prompt_ms']:.0f} ms")
# DeepSeek often finds two words equally likely; which one wins then depends on where its experts lie, so only the facts have to agree
facts = lambda a: all(f"1{i * 7919 % 10007}" in a["text"].replace(",", "") for i in range(640, 651))
check("same text after a switch as without one", (a2["text"], a2["think"]) == (alone["text"], alone["think"]) or arch == "deepseek" and facts(a2) and facts(alone), f"{a2['usage']['completion_tokens']} tokens: " + a2["text"][:90].replace("\n", " "))
want = f"1{650 * 7919 % 10007}"
check("the restored chat knows its own document", want in a2["text"] + a2["think"], f"code {want}")

# several at once: with one slot they wait for each other
res = {}
ts = [threading.Thread(target=lambda i=i: res.__setitem__(i, post({"messages": [u(f"Repeat exactly: token-{i}-{i * 37}")], "temperature": 0, "reasoning_effort": "none"})[1]["choices"][0]["message"]["content"])) for i in range(4)]
[t.start() for t in ts]; [t.join() for t in ts]
check("four requests at once, answers not mixed up", all(f"token-{i}-{i * 37}" in res[i] for i in range(4)))
check("idle again", get("/stats")["active"] == 0 and get("/stats")["decoding"] == 0)
slots_test()
print(f"{'ALL CHECKS PASSED' if not bad else f'{bad} CHECKS FAILED'}")
sys.exit(bad > 0)
