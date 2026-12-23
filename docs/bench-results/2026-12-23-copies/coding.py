"""Coding requests the way opencode sends them (files with numbered lines, edit and write tools). Prints the speed of each answer."""
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')  # as of version 0.5.3
OUT = sys.argv[1]
ONLY = sys.argv[2].split(',') if len(sys.argv) > 2 else None


def tool(name, text, **props):
    return {"type": "function", "function": {"name": name, "description": text, "parameters": {"type": "object", "properties": {k: {"type": "string", "description": v} for k, v in props.items()}, "required": list(props)}}}


TOOLS = [
    tool("read", "Read the contents of a file or directory. Each text line is prefixed by its 1-based line number as <line>: <content>. The prefix is for reference and is not part of the file content.", path="File to read"),
    tool("edit", "Edit a file by replacing `oldString` with `newString`. The text must match exactly, without the line numbers.", path="File to edit", oldString="Exact text to replace", newString="Replacement text, which must differ from oldString"),
    tool("write", "Write a file, replacing what was there.", path="File to write", content="The complete content"),
]
SYSTEM = "You are a coding agent working in the user's project. Use the tools to read and change files. Be brief: do the work, then say in one or two sentences what you did."


def numbered(f):
    return "\n".join(f"{i}: {l}" for i, l in enumerate(open(os.path.join(ROOT, f), encoding='utf8').read().splitlines(), 1))


TASKS = [
    ("small edit", "tools/start.py", "In tools/start.py, make the function `say` also write the line to a second file `events.log` in the same folder. Use the edit tool.", True),
    ("several edits", "tools/start.py", "In tools/start.py, rename the function `chosen` to `settings_for` everywhere, and give every function that has no docstring a one-line docstring. Make the changes with the edit tool, as several calls in one answer.", True),
    ("rewrite a file", "src/fetch.rs", "Rewrite src/fetch.rs: same behaviour, but with a clear doc comment above every struct, field and function. Write the complete file with the write tool.", True),
    ("full code in chat", "tools/start.py", "Show me the complete tools/start.py with type hints added to all functions. Give the whole file in one code block, no tools.", False),
    ("new tests", "src/json.rs", "Write unit tests for src/json.rs as a new file tests/json_more.rs, with the write tool. Cover numbers, strings with escapes, nesting and errors.", True),
    ("explain", "src/fetch.rs", "Explain in a few paragraphs how src/fetch.rs works and what could go wrong. No code, no tools.", False),
]


def ask(body):
    r = urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=300))


res = []
for name, f, what, tools in TASKS:
    if ONLY and name not in ONLY:
        continue
    m = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": what},
         {"role": "assistant", "content": "", "tool_calls": [{"id": "call00001", "type": "function", "function": {"name": "read", "arguments": json.dumps({"path": f})}}]},
         {"role": "tool", "tool_call_id": "call00001", "name": "read", "content": numbered(f)}]
    t = time.time()
    a = ask({"messages": m, "tools": TOOLS, "temperature": 0.6, "seed": 7, "max_tokens": 3500, "reasoning_effort": "low"})
    msg, tm, us = a["choices"][0]["message"], a.get("timings", {}), a["usage"]
    calls = msg.get("tool_calls") or []
    res.append({"task": name, "answer": msg, "timings": tm, "usage": us})
    print(f"{name:18} {us['completion_tokens']:5} tokens {tm.get('predicted_per_second', 0):6.1f} tok/s | calls: {', '.join(c['function']['name'] for c in calls) or '-'} | {a['choices'][0]['finish_reason']} | {time.time() - t:.1f} s", flush=True)
json.dump(res, open(OUT, 'w', encoding='utf8'), indent=1)
n = sum(r['usage']['completion_tokens'] for r in res)
s = sum(r['usage']['completion_tokens'] / r['timings']['predicted_per_second'] for r in res if r['timings'].get('predicted_per_second'))
print(f"{'all':18} {n:5} tokens {n / s:6.1f} tok/s")
