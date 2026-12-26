"""Check per-request output rules on an idle, eight-slot NemoChonk or DeepSeek server.

Optionally pass two ports of the same process. No proposed tool call is run.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import time

from bench import Client
from bench_coder import assistant, result, run
from bench_turns import arguments, messages, task


def request(marker, agent, mode, path, priority):
    method = "read" if agent == "pi" else "read_file"
    history = messages(marker, f"Use {method} to read index.txt, then open the file it names. "
                       "Pass only the path and no other arguments. If no tools are available, "
                       "answer with the file path.")
    history.extend([assistant(method, {"path": "index.txt"}, 1), result(path, 1)])
    body, check = task(agent, history, arguments(method, {"path": path}), 96,
                       force=method if mode == "forced" else None)
    body.update(priority=priority, pyroclast_cache_tools=True)
    if mode in ("none", "schema"):
        body["tool_choice"] = "none"

        def check(answer):
            if answer["calls"] or answer["finish"] != "stop":
                return False
            if mode == "schema":
                return json.loads(answer["text"]) == {"path": path}
            # A malformed text rendering of the old call may still
            # contain the right path. This mode asks for a direct answer.
            return path in answer["text"] and not any(tag in answer["text"] for tag in
                ("DSML", "< calls>", "< invoke ", "<tool_call", "<function="))
    if mode == "schema":
        schema = {"type": "object", "properties": {"path": {"const": path}},
                  "required": ["path"], "additionalProperties": False}
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": "file", "strict": True, "schema": schema}}
    return body, check


def verify(ports):
    clients = [Client(f"http://127.0.0.1:{port}") for port in ports]
    for client in clients:
        assert client.get("/health")["arch"] in ("nemochonk", "deepseek")
        assert client.get("/props")["total_slots"] == 8
        assert not client.get("/stats")["active"]
    marker = str(time.monotonic_ns())
    modes = ("none", "forced", "schema", "auto")
    with ThreadPoolExecutor(8) as pool:
        for wave in range(4):
            gate = threading.Barrier(8)
            before = clients[0].get("/stats")
            jobs = []
            for i in range(8):
                mode = modes[(i + wave) % len(modes)]
                agent = "pi" if i < 4 else "hermes"
                spec = request(marker, agent, mode, f"station_{i}.py", i - 4)
                client = clients[(i + i // 4 + wave) % len(clients)]
                jobs.append(pool.submit(run, client, f"{agent}-{mode}", wave + 1, spec, gate))
            rows = [job.result() for job in jobs]
            for row in rows:
                assert row["valid"], (wave, row["case"], row["finish"], row["output_tokens"])
            for client in clients:
                after = client.get("/stats")
                assert not after["active"]
                assert after["decode_batches"] > before["decode_batches"]
                assert after["tokens_total"] - before["tokens_total"] == sum(r["output_tokens"] for r in rows)
            print(f"PASS wave {wave + 1}, Pi and Hermes, four modes each, ports {ports}")


if __name__ == "__main__":
    verify([int(p) for p in sys.argv[1:]] or [8083])
