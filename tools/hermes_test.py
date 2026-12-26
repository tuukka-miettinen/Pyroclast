"""Verify short tool prefixes and independent JSON file copies on an idle server.

Use NemoChonk with --parallel 8 --tail-checkpoint on. All requests stay on
one port. No tool returned by the model is ever executed.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import time

from bench import Client
from bench_coder import assistant, exact_tool, query, read, request, result, same_tools


def verify(port):
    client = Client(f"http://127.0.0.1:{port}")
    assert client.get("/health")["arch"] == "nemochonk"
    slots = client.get("/props")["total_slots"]
    assert slots >= 2 and not client.get("/stats")["active"]
    marker = str(time.monotonic_ns())
    # Changing the first user message must keep only the exact common part.
    for i, (body, check) in enumerate(same_tools(marker)):
        # Exact token IDs must agree across both catalog encoding paths.
        body["pyroclast_cache_tools"] = bool(i % 2)
        reply = client.stream(body)
        assert not reply["error"] and check(reply), i
        usage = reply["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        if i:
            assert 256 <= cached < usage["prompt_tokens"], (i, cached)
        else:
            assert cached == 0, cached

    # Vary just the user turn across the short-suffix boundary, then
    # return to a short turn. Both paths must retain the right tool call.
    lengths = []
    for i, extra in enumerate((0, 12, 19, 28, 54, 2)):
        body, check = next(same_tools(marker))
        question = body["messages"][-1]
        question["content"] = f"Task {i}." + " x" * extra + "\n" + question["content"]
        reply = client.stream(body)
        assert not reply["error"] and check(reply), (i, extra)
        usage = reply["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        assert 256 <= cached < usage["prompt_tokens"]
        lengths.append(usage["prompt_tokens"] - cached)
    assert min(lengths) <= 48 < max(lengths), lengths

    # A new marker changes the first system tokens even though the tools match.
    body, check = next(same_tools("different-" + marker))
    reply = client.stream(body)
    assert not reply["error"] and check(reply)
    assert not reply["usage"]["prompt_tokens_details"]["cached_tokens"]

    width = min(slots, 4)
    start = threading.Barrier(width)

    def copy(i):
        code = (f'def batch_{i}(entries):\n'
                f'    """Return records from queue {i}."""\n'
                f'    prefix = "group-{i}"\n'
                '    selected = []\n'
                '    for entry in entries:\n'
                '        if entry.startswith(prefix):\n'
                '            selected.append(entry)\n'
                '    return sorted(selected)\n')
        message = query(marker, "Use write_file to save an exact copy of tasks.py as saved.py. "
                        "Strip the line numbers and separators. Preserve all code and indentation.")
        message += [assistant("read_file", {"path": "tasks.py"}, 1), result(read(code, "hermes"), 1)]
        if i % 2:
            message[-1]["content"] = json.dumps({"output": code, "exit_code": 0})
            message[-2] = assistant("terminal", {"command": "cat tasks.py"}, 1)
        start.wait(30)
        answer = client.stream(request(message, 256, "write_file"))
        assert not answer["error"], i
        assert exact_tool("write_file", {"path": "saved.py", "content": code})(answer), i
        return answer["timings"]["draft_n_accepted"]

    before = client.get("/stats")["decode_batches"]
    with ThreadPoolExecutor(width) as pool:
        accepted = sum(pool.map(copy, range(width))) + sum(pool.map(copy, range(width, width * 2)))
    stats = client.get("/stats")
    assert not stats["active"]
    assert stats["decode_batches"] > before, "file copies never decoded together"
    assert accepted > 0
    print(f"PASS tool prefix reuse and invalidation, {width * 2} JSON file copies across {width} slots")


if __name__ == "__main__":
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
