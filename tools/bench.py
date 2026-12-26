"""Pyroclast standard benchmark (protocol pyroclast-bench-v1), after Strata's benchmark protocol.

Beats a running Pyroclast server over loopback HTTP, streaming, one request at a time. See bench_agents.py for concurrent requests.
Prompt and decode rates come from the server's own timings (prompt_n/prompt_ms, predicted_n/predicted_ms,
the llama.cpp field names), never from counting stream chunks. TTFT and total time are client wall clock.

    python tools/bench.py [--base http://127.0.0.1:8083] [--rounds 3] [--skip-sanity]
                          [--gpu "AMD Radeon RX 7900 XTX"] [--cpu "..."] [--ram-gib 96]

Writes docs/bench-results/<date>-pyroclast-<gpu>-<run-id>/{results.json, outputs.jsonl, README.md}.
The server is usually already warm: the expert cache stays enabled and evolves during the run, and prompt
tokens reused from an earlier conversation are reported (cached_tokens), not hidden. Fresh conversations
here share only the fixed template prefix.
"""
import argparse, datetime, json, platform, secrets, statistics, sys, time, urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECORD = "record{n:06d}: alpha beta gamma delta epsilon zeta eta theta.\n"  # about 14 tokens per record in a chat prompt
PROMPT4K, PROMPT16K = 289, 1165  # records: about 4,096 and 16,384 tokens including template and question


def records(n, inserts=None):
    lines = [RECORD.format(n=i) for i in range(n)]
    for at, line in (inserts or {}).items():
        lines.insert(int(at * n), line + "\n")
    return "".join(lines)


def ask_records(payload, question):
    return f"{payload}\n{question}"


TOOLS = [
    {"type": "function", "function": {"name": "lookup_record", "description": "Synthetic benchmark lookup; no external action is performed.",
     "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_weather", "description": "Synthetic benchmark lookup; no external action is performed.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}, "required": ["city", "unit"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "convert_units", "description": "Synthetic benchmark lookup; no external action is performed.",
     "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"}, "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"], "additionalProperties": False}}},
    {"type": "function", "function": {"name": "get_build_status", "description": "Synthetic benchmark lookup; no external action is performed.",
     "parameters": {"type": "object", "properties": {"project": {"type": "string"}, "build": {"type": "integer"}}, "required": ["project", "build"], "additionalProperties": False}}},
]
TOOL_FOR = {"T1": "lookup_record", "T2": "get_weather", "T3": "convert_units", "T4": "get_build_status"}


def sanity_cases():
    j = lambda o: {"json": o}
    return [
        ("I1", "instruction", "Return only a JSON object with ok set to true and count set to the integer 3. No other keys.", j({"ok": True, "count": 3})),
        ("I2", "instruction", "Sort these integers in ascending order and remove duplicates: 9, 2, -4, 2, 1. Return only a JSON array.", j([-4, 1, 2, 9])),
        ("I3", "instruction", "Project: Basalt. Build: 42. Return only a JSON object with keys project (string) and build (integer).", j({"project": "Basalt", "build": 42})),
        ("I4", "instruction", "Reply with exactly the word READY in uppercase and nothing else.", {"text": "READY"}),
        ("R1", "retrieval", ask_records(records(PROMPT4K, {0.10: "access_code = PYRO-731"}), "What is access_code? Reply only with its value."), {"text": "PYRO-731"}),
        ("R2", "retrieval", ask_records(records(PROMPT4K, {0.50: "storage_label = BASALT-118"}), "What is storage_label? Reply only with its value."), {"text": "BASALT-118"}),
        ("R3", "retrieval", ask_records(records(PROMPT16K, {0.90: "archive_code = EMBER-552"}), "What is archive_code? Reply only with its value."), {"text": "EMBER-552"}),
        ("R4", "retrieval", ask_records(records(PROMPT16K, {0.10: "north = N-124", 0.90: "south = S-875"}), "Return only a JSON object containing north and south and their values."), j({"north": "N-124", "south": "S-875"})),
        ("T1", "tool_call", "Use lookup_record to look up record A-17.", {"tool": ("lookup_record", {"id": "A-17"})}),
        ("T2", "tool_call", "Use get_weather for Reykjavik in celsius.", {"tool": ("get_weather", {"city": "Reykjavik", "unit": "celsius"})}),
        ("T3", "tool_call", "Use convert_units to convert 3 km to m.", {"tool": ("convert_units", {"value": 3, "from_unit": "km", "to_unit": "m"})}),
        ("T4", "tool_call", "Use get_build_status for project Basalt, build 42.", {"tool": ("get_build_status", {"project": "Basalt", "build": 42})}),
    ]


def score(case, want, out):
    """(passed, reason). Exact text after stripping whitespace; JSON parsed whole; one structured tool call."""
    if "tool" in want:
        name, args = want["tool"]
        calls = out["calls"]
        if len(calls) != 1:
            return False, f"expected exactly 1 tool call, got {len(calls)}"
        try:
            got = json.loads(calls[0]["function"]["arguments"])
        except Exception as e:
            return False, f"tool arguments are not JSON: {e}"
        fn = calls[0]["function"]["name"]
        return (fn == name and got == args), f"expected {name}({args}), got {fn}({got})"
    text = out["text"].strip()
    if "json" in want:
        try:
            got = json.loads(text)
        except Exception as e:
            return False, f"answer is not one JSON value: {e}"
        return got == want["json"], f"expected {want['json']}, got {got}"
    return text == want["text"], f"expected {want['text']!r}, got {text[:80]!r}"


class Client:
    def __init__(self, base):
        self.base = base.rstrip("/")

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 503:  # still loading; the answer says so
                return json.load(e)
            raise

    def stream(self, body):
        """One streamed chat completion. Returns timings/usage plus client-measured TTFT and total."""
        req = urllib.request.Request(self.base + "/v1/chat/completions",
                                     json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}}).encode(),
                                     {"Content-Type": "application/json"})
        out = {"text": "", "think": "", "calls": [], "finish": None, "usage": None, "timings": None,
               "ttft_s": None, "first_answer_s": None, "total_s": None, "error": None}
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                for raw in resp:
                    line = raw.decode("utf8").strip()
                    if not line.startswith("data: "):
                        continue
                    if line == "data: [DONE]":
                        break
                    c = json.loads(line[6:])
                    out["usage"] = c.get("usage") or out["usage"]
                    out["timings"] = c.get("timings") or out["timings"]
                    for x in c["choices"]:
                        d = x["delta"]
                        now = time.monotonic() - t0
                        if d.get("reasoning_content"):
                            out["think"] += d["reasoning_content"]
                            if out["ttft_s"] is None: out["ttft_s"] = now
                        if d.get("content"):
                            out["text"] += d["content"]
                            if out["ttft_s"] is None: out["ttft_s"] = now
                            if out["first_answer_s"] is None: out["first_answer_s"] = now
                        if d.get("tool_calls"):
                            out["calls"] += d["tool_calls"]
                            if out["ttft_s"] is None: out["ttft_s"] = now
                            if out["first_answer_s"] is None: out["first_answer_s"] = now
                        out["finish"] = x["finish_reason"] or out["finish"]
        except Exception as e:
            out["error"] = f"{type(e).__name__}: {e}"
        out["total_s"] = time.monotonic() - t0
        return out


def rates(out):
    """Engine rates from the response timings; None where a count or duration is missing or zero."""
    t, u = out["timings"] or {}, out["usage"] or {}
    prompt_s = (t.get("prompt_ms") or 0) / 1000
    decode_s = (t.get("predicted_ms") or 0) / 1000
    read = t.get("prompt_n")
    written = t.get("predicted_n")
    return {
        "prompt_tps": read / prompt_s if read and prompt_s > 0 else None,
        "decode_tps": (written - 1) / decode_s if written and written > 1 and decode_s > 0 else None,
        "prompt_tokens": u.get("prompt_tokens"), "cached_tokens": (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "read_tokens": read, "output_tokens": u.get("completion_tokens"), "decode_tokens": written,
        "prompt_s": prompt_s or None, "decode_s": decode_s or None,
    }


def summarize(requests, case):
    rows = [r for r in requests if r["case_id"] == case and r["status"] in ("completed", "truncated")]
    def stat(key):
        vals = [r["metrics"][key] for r in rows if r["metrics"].get(key) is not None]
        return {"median": statistics.median(vals), "min": min(vals), "max": max(vals), "n": len(vals)} if vals else {"median": None, "min": None, "max": None, "n": 0}
    return {"case_id": case, "capped": sum(r["status"] == "truncated" for r in rows),
            "prompt_tokens": rows[0]["tokens"]["input_tokens"] if rows else None,
            "prompt_tps": stat("prompt_tps"), "decode_tps": stat("decode_tps"),
            "ttft_s": stat("ttft_s"), "total_s": stat("total_s")}


def fmt(stat, unit="", digits=1):
    if stat["median"] is None: return "not measured"
    return f'{stat["median"]:.{digits}f} ({stat["min"]:.{digits}f}-{stat["max"]:.{digits}f}){unit}'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="http://127.0.0.1:8083")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--skip-sanity", action="store_true")
    ap.add_argument("--pause-seconds", type=int, default=0,
                    help="Idle time between requests, excluded from each request's timing")
    ap.add_argument("--gpu", default="not recorded")
    ap.add_argument("--cpu", default=platform.processor() or "not recorded")
    ap.add_argument("--ram-gib", type=float, default=0)
    ap.add_argument("--out", default=str(ROOT / "docs" / "bench-results"))
    a = ap.parse_args()
    if a.pause_seconds < 0:
        ap.error("--pause-seconds must be nonnegative")

    client = Client(a.base)
    try:
        health, models = client.get("/health"), client.get("/v1/models")
    except Exception as e:
        print(f"no Pyroclast server at {a.base}: {e}\nstart one first (pyroclast serve, or ..\\start-pyroclast.bat)", file=sys.stderr)
        return 2
    if health.get("engine") != "pyroclast" or health.get("status") != "ok":
        print(f"{a.base} answers but is not a ready Pyroclast server: {health}", file=sys.stderr)
        return 2
    model_id = models["data"][0]["id"] if models.get("data") else "unknown"

    nonce = secrets.token_hex(4)  # in every marker, so no run can reuse an earlier run's prompt from the cache
    perf_common = {"temperature": 0, "top_p": 0.95, "min_p": 0.005, "seed": 1, "reasoning_effort": "low", "max_tokens": 512}
    perf = [
        ("short", "Explain how a hash table finds a value, including collisions and one small example."),
        ("prompt-4k", ask_records(records(PROMPT4K), "Summarize the structure of these records and explain how to look up a record by its ID.")),
        ("prompt-16k", ask_records(records(PROMPT16K), "Summarize the structure of these records and explain how to look up a record by its ID.")),
    ]
    plan = [("warmup", "warmup", 1, {"messages": [{"role": "user", "content": "Reply with the word READY and nothing else."}], **perf_common, "max_tokens": 128, "reasoning_effort": "none"})]
    for r in range(1, a.rounds + 1):
        for case, text in perf:
            # per-request marker: without it, a repeated prompt is read from the conversation cache, not freshly
            text = f"[case {nonce} performance-{case}-r{r}]\n{text}"
            plan.append(("performance", case, r, {"messages": [{"role": "user", "content": text}], **perf_common, "seed": r}))
    sanity = [] if a.skip_sanity else sanity_cases()
    for case, _cat, text, _want in sanity:
        if case.startswith("R"):  # same marker rule as the performance prompts: fresh read, not a cache hit
            text = f"[case {nonce} sanity-{case}]\n{text}"
        body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "seed": 1, "reasoning_effort": "none", "max_tokens": 256}
        if case.startswith("T"):
            body.update({"tools": [t for t in TOOLS if t["function"]["name"] == TOOL_FOR[case]], "tool_choice": "auto"})
        plan.append(("sanity", case, 1, body))

    started = datetime.datetime.now(datetime.timezone.utc)
    requests, outputs = [], []
    print(f"Pyroclast at {a.base}: {health.get('vram_experts')} of {health.get('total_experts')} experts in VRAM, context {health['max_ctx']:,}", flush=True)
    for phase, case, rep, body in plan:
        rid = "warmup" if phase == "warmup" else f"{phase}-{case}-r{rep}" if phase == "performance" else f"sanity-{case}"
        if requests and a.pause_seconds:
            time.sleep(a.pause_seconds)
        out = client.stream(body)
        r = rates(out)
        status = "failed" if out["error"] or out["finish"] is None else "truncated" if out["finish"] == "length" else "completed"
        rec = {"id": rid, "phase": phase, "case_id": case, "repetition": rep, "seed": body.get("seed"),
               "max_output_tokens": body.get("max_tokens"), "status": status, "finish_reason": out["finish"], "error": out["error"],
               "tokens": {"input_tokens": r["prompt_tokens"], "cached_tokens": r["cached_tokens"], "read_tokens": r["read_tokens"],
                          "output_tokens": r["output_tokens"], "decode_tokens": r["decode_tokens"]},
               "timings": {"prompt_s": r["prompt_s"], "decode_s": r["decode_s"], "ttft_s": out["ttft_s"],
                           "first_answer_s": out["first_answer_s"], "total_s": out["total_s"]},
               "metrics": {"prompt_tps": r["prompt_tps"], "decode_tps": r["decode_tps"], "ttft_s": out["ttft_s"], "total_s": out["total_s"]},
               "prompt_chars": len(body["messages"][0]["content"]), "evaluation": None}
        if phase == "sanity":
            want = next(w for c, _cat, _t, w in sanity if c == case)
            passed, why = (False, out["error"] or f"no finish reason") if status == "failed" else score(case, want, out)
            rec["evaluation"] = {"passed": passed, "reason": why}
        requests.append(rec)
        outputs.append({"request_id": rid, "text": out["text"], "reasoning": out["think"], "tool_calls": out["calls"],
                        "finish_reason": out["finish"], "usage": out["usage"], "timings": out["timings"], "error": out["error"]})
        extra = f', {r["prompt_tps"]:.0f} tok/s read' if r["prompt_tps"] else ""
        extra += f', {r["decode_tps"]:.0f} tok/s wrote' if r["decode_tps"] else ""
        verdict = "" if rec["evaluation"] is None else f' | {"PASS" if rec["evaluation"]["passed"] else "FAIL: " + rec["evaluation"]["reason"]}'
        print(f"{rid:26s} {status:10s} {out['total_s']:6.2f} s{extra}{verdict}", flush=True)
        if status == "failed" and phase == "warmup":
            print("warm-up failed; remaining cases skipped", file=sys.stderr)
            break

    summaries = [summarize(requests, c) for c, _ in perf]
    quality = {"passed": sum(1 for r in requests if r["evaluation"] and r["evaluation"]["passed"]), "total": len(sanity)}
    for cat in ("instruction", "retrieval", "tool_call"):
        ids = [c for c, cc, _t, _w in sanity if cc == cat]
        quality[cat] = {"passed": sum(1 for r in requests if r["case_id"] in ids and r["evaluation"] and r["evaluation"]["passed"]), "total": len(ids)}
    duration = sum(r["timings"]["total_s"] or 0 for r in requests)
    run_id = f"{a.gpu.split()[-1].lower() if a.gpu != 'not recorded' else 'unknown'}-{started:%H%M%S}"
    result = {
        "format": "pyroclast-benchmark", "schema_version": 1,
        "protocol": {"id": "pyroclast-bench-v1", "corpus": "synthetic records (289 records ~4K tokens, 1165 records ~16K tokens; actual counts in each request record)"},
        "run": {"id": run_id, "started_at": started.isoformat(), "status": "complete" if len(requests) == len(plan) else "partial",
                "duration_s": round(duration, 1), "base_url": "loopback", "timings_source": "server timings (prompt_n/prompt_ms, predicted_n/predicted_ms)"},
        "hardware": {"gpu": a.gpu, "cpu": a.cpu, "ram_gib": a.ram_gib or None, "os": f"{platform.system()} {platform.release()}",
                     "background": "server already running (warm expert cache); no other inference client"},
        "software": {"server": health, "python": platform.python_version()},
        "model": {"id": model_id, "context_tokens": health.get("max_ctx"), "files": None,
                  "files_note": "model file paths and hashes are not reported by the server; record them with the run if you publish it"},
        "configuration": {"track": "local-default", "concurrency": 1, "performance": perf_common,
                          "sanity": {"temperature": 0, "seed": 1, "reasoning_effort": "none"}},
        "quality": quality, "summaries": summaries, "requests": requests,
        "notes": ["decode_tps uses (predicted_n - 1) / (predicted_ms/1000), matching the server's own predicted_per_second",
                  "prompt_tps uses freshly read tokens only (prompt_n); cached_tokens are reported per request",
                  "warm expert cache: the server had already answered requests before this run"],
    }
    if a.pause_seconds:
        result["configuration"]["pause_seconds"] = a.pause_seconds
        result["notes"].append("duration_s is the sum of request times and excludes inter-request pauses.")
    outdir = Path(a.out) / f"{started:%Y-%m-%d}-pyroclast-{run_id}"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
    (outdir / "outputs.jsonl").write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in outputs), encoding="utf8")

    lines = [f"# Pyroclast benchmark — {started:%Y-%m-%d}", "",
             f"Protocol `pyroclast-bench-v1` ({'complete' if len(requests) == len(plan) else 'partial'} run, {duration:.0f} s of requests), "
             f"{a.gpu}, {a.cpu}, {platform.system()} {platform.release()}. Model: `{model_id}`. "
             f"{health.get('vram_experts')} of {health.get('total_experts')} experts in VRAM at start, context {health.get('max_ctx'):,}. "
             "Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.", "",
             "| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |",
             "| --- | ---: | --- | --- | ---: | ---: | ---: |"]
    if a.pause_seconds:
        lines[4:4] = [f"The client paused {a.pause_seconds} seconds between requests. Timings exclude these pauses.", ""]
    for s in summaries:
        lines.append(f"| {s['case_id']} | {s['prompt_tokens']} | {fmt(s['prompt_tps'])} | {fmt(s['decode_tps'])} | "
                     f"{fmt(s['ttft_s'], digits=2)} | {s['capped']} | {s['decode_tps']['n']} |")
    lines += ["", f"Sanity checks: {quality['passed']}/{quality['total']}"
              f" (instruction {quality['instruction']['passed']}/4, retrieval {quality['retrieval']['passed']}/4, tool_call {quality['tool_call']['passed']}/4).", ""]
    for r in requests:
        if r["evaluation"]:
            lines.append(f"- `{r['id']}`: {'pass' if r['evaluation']['passed'] else 'FAIL — ' + r['evaluation']['reason']}")
    lines += ["", "Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), "
              "decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.", ""]
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf8")
    print(f"\nwrote {outdir}  (sanity {quality['passed']}/{quality['total']})")
    return 1 if any(r["status"] == "failed" for r in requests) else 0


if __name__ == "__main__":
    sys.exit(main())
