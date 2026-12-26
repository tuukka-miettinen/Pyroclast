"""Replay synthetic Hermes tool calls and coding jobs on an idle Pyroclast.

No tools are executed, no private prompts are read and results contain only
measurements, response digests and correctness checks. Run the same marker
and cases after each restart. The two sides should see the same inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import time

from bench import Client, rates


def tool(name, desc, fields, required):
    obj = {"type": "object", "properties": {
        field: {"type": kind, "description": hint} for field, kind, hint in fields
    }, "required": required}
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": obj}}


PATH = ("path", "string", "Path of the file relative to the project root.")
TOOLS = [
    tool("read_file", "Read a numbered page of a text file.", [
        PATH, ("offset", "integer", "First line to return, starting at 1."),
        ("limit", "integer", "Maximum number of lines to read.")], ["path"]),
    tool("patch", "Replace a unique region of a file. Copy exact whitespace without line numbers.", [
        PATH, ("old_string", "string", "Existing region to find."),
        ("new_string", "string", "Replacement region."),
        ("replace_all", "boolean", "Replace every occurrence.")], ["path", "old_string", "new_string"]),
    tool("write_file", "Save a complete file. Do not include line numbers or markdown fences.", [
        PATH, ("content", "string", "Full text of the new file.")], ["path", "content"]),
    tool("terminal", "Run a command in the project directory.", [
        ("command", "string", "Shell command to run."), ("timeout", "integer", "Time limit in seconds.")], ["command"]),
    tool("search_files", "Find matches in the repository.", [
        ("pattern", "string", "Search expression."), PATH, ("file_glob", "string", "Optional filename filter.")], ["pattern"]),
]


def source(n):
    """Independent, numbered Python functions with whitespace and string literals."""
    blocks = []
    for i in range(n):
        blocks.append(f'''def record_{i:03d}(values, limit={1729 + i * 19}):
    """Collect valid rows from sensor {i:03d}."""
    label = "rack-{i:03d}"
    readings = []
    for row in values:
        amount = row.get("count", 0)
        if amount > limit:
            readings.append((label, amount))
    return sorted(readings, key=lambda pair: pair[1])
''')
    return "\n\n".join(blocks)


def read(src, fmt):
    lines = src.splitlines()
    if fmt == "plain":
        return src
    if fmt == "numbered":
        return "\n".join(f"{i}: {s}" for i, s in enumerate(lines, 1))
    numbered = "\n".join(f"{i}|{s}" for i, s in enumerate(lines, 1))
    return json.dumps({"content": numbered, "total_lines": len(lines), "file_size": len(src.encode()),
                       "truncated": False}, ensure_ascii=False)


def assistant(name, args, index):
    return {"role": "assistant", "content": None, "tool_calls": [{
        "id": f"call_{index}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)}}]}


def result(text, index):
    return {"role": "tool", "tool_call_id": f"call_{index}", "content": text}


def query(marker, goal):
    return [{"role": "system", "content": f"[{marker}] You are a coding agent working in an existing "
             "Python and Rust project. Preserve unrelated code, indentation and blank lines. "
             "In tool results, strip the line number and its separator when reproducing a file."},
            {"role": "user", "content": goal}]


def request(messages, cap, forced=None):
    body = {"messages": messages, "tools": TOOLS, "max_tokens": cap, "temperature": 0,
            "seed": 71, "reasoning_effort": "none"}
    if forced:
        body["tool_choice"] = {"type": "function", "function": {"name": forced}}
    return body


def exact_tool(name, fields):
    def check(answer):
        if len(answer["calls"]) != 1 or answer["finish"] != "tool_calls":
            return False
        call = answer["calls"][0]["function"]
        if call["name"] != name:
            return False
        args = json.loads(call["arguments"])
        return all(isinstance(args.get(k), str) and args[k].rstrip("\n") == v.rstrip("\n")
                   for k, v in fields.items())
    return check


MODULE = '''from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import csv


def load_samples(root: Path, day: str):
    """Read each station once and keep a timestamp for duplicate records."""
    found = {}
    for filename in sorted(root.glob(f"{day}/*.csv")):
        with filename.open(newline="", encoding="utf-8") as handle:
            for index, row in enumerate(csv.DictReader(handle), start=2):
                key = row["station"].strip()
                if not key:
                    raise ValueError(f"{filename}:{index}: missing station")
                stamp = datetime.fromisoformat(row["observed"]).astimezone(timezone.utc)
                value = float(row["temperature"])
                found[key, stamp] = (value, filename.name)
    return found


def hourly(samples):
    buckets = defaultdict(list)
    for (name, stamp), (degrees, _) in samples.items():
        hour = stamp.replace(minute=0, second=0, microsecond=0)
        buckets[name, hour].append(degrees)
    for (name, hour), readings in sorted(buckets.items()):
        yield {
            "site": name,
            "hour": hour.isoformat(),
            "minimum": min(readings),
            "average": sum(readings) / len(readings),
            "maximum": max(readings),
        }


def export(root, day, destination):
    columns = ["site", "hour", "minimum", "average", "maximum"]
    with destination.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(hourly(load_samples(root, day)))
'''


def edit(kind, marker, variant=0):
    path = "sensors.py"
    patch = kind == "patch"
    raw = kind == "chat"
    fmt = kind if kind in ("plain", "numbered") else "hermes"
    name = "patch" if patch else "write_file"
    src = MODULE if variant == 0 else MODULE.replace("station", "district").replace("temperature", "humidity")
    if kind == "blocks":
        src = source(9)
    if patch:
        old = src[src.index("def hourly("):src.index("def export(")].rstrip()
        new = old.replace("sum(readings) / len(readings)", "round(sum(readings) / len(readings), 2)")
        fields = {"path": path, "old_string": old, "new_string": new}
        goal = ("Use patch on sensors.py. Round the average in hourly() to two decimal places. "
                "For old_string and new_string use the complete hourly function, from def through the closing brace, "
                "with exactly one change to round(sum(readings) / len(readings), 2). Preserve indentation.")
    else:
        fields = {"path": "mirror.py", "content": src}
        goal = ("Show the complete contents of sensors.py as plain text in your reply. No Markdown or commentary."
                if raw else "Read sensors.py and use write_file to save an exact copy to mirror.py.")
        goal += " Remove only the line numbers and separator. Preserve all code, spaces and blank lines."
    msgs = query(marker, goal) + [assistant("read_file", {"path": path}, 1), result(read(src, fmt), 1)]
    check = (lambda a: a["text"].rstrip("\n") == src.rstrip("\n")) if raw else exact_tool(name, fields)
    return request(msgs, 1600 if kind == "blocks" else 800, None if raw else name), check


def new_code(kind, marker):
    language = "Rust" if kind == "rust" else "Python"
    msgs = query(marker, "Write a " + language + " module implementing a streaming CSV parser that handles "
                 "quoted fields, doubled quotes, and embedded newlines. Include tests for five different edge cases. "
                 "Show the complete module directly, with no tool calls.")
    body = request(msgs, 320)
    body["tool_choice"] = "none"
    return body, lambda a: a["finish"] == "length" and len(a["text"]) > 300 and ("fn " if kind == "rust" else "def ") in a["text"]


def history(marker, blocks):
    goal = ("Inspect sensors.py. Read the default limit for record_017. Output just the number. "
            "After each terminal result, repeat only the number on its last line.")
    msgs = query(marker, goal)
    msgs += [assistant("read_file", {"path": "sensors.py"}, 1), result(read(source(blocks), "hermes"), 1)]
    yield request(list(msgs), 24), lambda a: a["text"].strip() == str(1729 + 17 * 19)
    for i, size in enumerate((0, 7, 40, 2)):
        answer = str(90371 + 137 * i)
        log = "".join(f"tests/test_sensors.py::test_limit_{j:02} PASSED\n" for j in range(size))
        msgs += [assistant("terminal", {"command": f"pytest -v tests/test_sensors.py -k batch_{i}"}, i + 2),
                 result(json.dumps({"output": log + answer, "exit_code": 0}), i + 2),
                 {"role": "user", "content": "Report just the number on the final line of the latest terminal output."}]
        yield request(list(msgs), 24), lambda a, expected=answer: a["text"].strip() == expected


def same_tools(marker):
    """Independent tasks sharing the system prompt and tool definitions."""
    for name in ("parser.py", "cli.rs", "testing.md", "events.rs", "numbers.py", "layout.toml"):
        msgs = query(marker, f"Use read_file to inspect {name} with the default offset and limit.")
        yield request(msgs, 64, "read_file"), exact_tool("read_file", {"path": name})


def workflow(marker):
    """A fixed replay of a small edit, with no tool forcing and no tool execution."""
    msgs = query(marker, "Use read_file on sensors.py. Change only the expression sum(readings) / len(readings) "
                 "to round(sum(readings) / len(readings), 2) with patch. Set old_string and new_string to those "
                 "exact expressions. Then run pytest -q in terminal. Respond only with the number of tests passed. "
                 "Use one tool at a time without commentary.")
    for i, (name, args, reply) in enumerate((
        ("read_file", {"path": "sensors.py"}, read(MODULE, "hermes")),
        ("patch", {"path": "sensors.py", "old_string": "sum(readings) / len(readings)",
                   "new_string": "round(sum(readings) / len(readings), 2)"}, '{"success": true}'),
        ("terminal", {"command": "pytest -q"}, '{"output": "23 passed in 0.37s", "exit_code": 0}'),
    ), 1):
        yield name, (request(list(msgs), 180), exact_tool(name, args))
        msgs += [assistant(name, args, i), result(reply, i)]
    yield "report", (request(list(msgs), 32), lambda a: a["text"].strip() == "23")


def planner(marker):
    """A capped open-ended coding request using the agent's reasoning mode."""
    msgs = query(marker, "Prepare a migration plan for a Rust event store from one local file to a directory "
                 "of per-day logs. Include crash recovery, concurrency control, a test plan and representative code. "
                 "Do not invoke tools.")
    body = request(msgs, 384)
    body["reasoning_effort"] = "medium"
    return body, lambda a: a["finish"] == "length" and len(a["think"] + a["text"]) > 300


def run(client, label, rnd, task, barrier=None):
    body, check = task
    if barrier is not None:
        barrier.wait(30)
    answer = client.stream(body)
    if answer["error"] or not answer["timings"] or not answer["usage"]:
        raise RuntimeError(f"Bad response for {label}. Check the server and its timeouts.")
    t = answer["timings"]
    try:
        valid = check(answer)
    except (ValueError, KeyError, TypeError, AttributeError):
        valid = False
    output = [answer["text"], answer["think"], [c["function"] for c in answer["calls"]]]
    return dict(case=label, round=rnd, **rates(answer), valid=valid, finish=answer["finish"],
                draft=t.get("draft_n"), accepted=t.get("draft_n_accepted"), ttft_s=answer["ttft_s"],
                wall_s=answer["total_s"], digest=hashlib.sha256(json.dumps(output).encode()).hexdigest())


CASES = ("python", "rust", "patch", "write", "chat", "numbered", "plain", "history", "tools", "workflow", "planner",
         "pair", "quad", "blocks")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8083")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--marker", default="CROWN")
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--settings", required=True, help="Record hardware, build and launch settings")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--strict", action="store_true", help="Exit unsuccessfully on a failed check or unrelated generation")
    opt = parser.parse_args()
    client = Client(opt.base)
    cases = opt.cases.split(",")
    if not set(cases) <= set(CASES) or len(set(cases)) != len(cases) or opt.rounds < 1:
        parser.error("Choose distinct cases from " + ",".join(CASES) + " and a positive round count")
    health = client.get("/health")
    stats = client.get("/stats")
    if health.get("status") != "ok" or any(stats.get(k) for k in ("active", "running", "paused")):
        raise SystemExit("Start with an idle Pyroclast server.")
    results = []
    output = dict(settings=opt.settings, marker=opt.marker, cases=cases, rounds=opt.rounds,
                  version=health["version"], context=health["max_ctx"], requests=results)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    opt.out.touch(exist_ok=False)
    for rnd in range(1, opt.rounds + 1):
        for kind in cases:
            marker = f"{opt.marker}-{rnd}-{kind}"
            before = len(results)
            if kind == "history":
                for i, task in enumerate(history(marker, 152)):
                    results.append(run(client, "cold" if not i else f"follow{i}", rnd, task))
            elif kind == "tools":
                for i, task in enumerate(same_tools(marker)):
                    results.append(run(client, "init" if not i else "reuse", rnd, task))
            elif kind == "workflow":
                for step, task in workflow(marker):
                    results.append(run(client, "agent_" + step, rnd, task))
            elif kind == "planner":
                results.append(run(client, kind, rnd, planner(marker)))
            elif kind in ("pair", "quad"):
                width = 2 if kind == "pair" else 4
                gate = threading.Barrier(width)
                with ThreadPoolExecutor(max_workers=width) as pool:
                    tasks = [edit("write", marker + str(i), i // 2) if i % 2 == 0
                             else new_code("rust" if i == 1 else "python", marker + str(i))
                             for i in range(width)]
                    start = time.monotonic()
                    futures = [pool.submit(run, client, kind, rnd, task, gate) for task in tasks]
                    rows = [f.result() for f in futures]
                    wall = time.monotonic() - start
                for row in rows:
                    row["batch_s"] = wall
                results.extend(rows)
            else:
                job = new_code(kind, marker) if kind in ("python", "rust") else edit(kind, marker)
                results.append(run(client, kind, rnd, job))
            opt.out.write_text(json.dumps(output, indent=2) + "\n")
            for r in results[before:]:
                print(rnd, r["case"], "read", r["read_tokens"], "cache", r["cached_tokens"],
                      "pp_ms", round((r["prompt_s"] or 0) * 1000), "out", r["output_tokens"],
                      "tg", round(r["decode_tps"] or 0, 1), "accepted", r["accepted"], "of", r["draft"],
                      "wall", round(r["wall_s"], 3), "valid", r["valid"], flush=True)
    output["complete"] = True
    output["extra_generated_tokens"] = (client.get("/stats")["tokens_total"] - stats["tokens_total"]
                                       - sum(r["output_tokens"] for r in results))
    opt.out.write_text(json.dumps(output, indent=2) + "\n")
    print("Validated", sum(r["valid"] for r in results), "of", len(results),
          "extra tokens", output["extra_generated_tokens"])
    if opt.strict and (output["extra_generated_tokens"] or not all(r["valid"] for r in results)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
