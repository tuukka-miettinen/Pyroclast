"""Time CPU-side request preparation on an idle, local NemoChonk server.

This is specific to the validation order of these Pyroclast builds. The
request deliberately sets max_tokens to zero. The server must reject it
AFTER constructing the prompt and BEFORE submitting it for inference.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from http.client import HTTPConnection
import json
from pathlib import Path
from statistics import median
import sys
import threading
import time

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[2] / "tools"))
sys.path.insert(0, str(here.parent / "hermes-tool-cache-20261222"))
from bench import Client
from fixtures import body


def batch(pool, clients, data):
    gate = threading.Barrier(len(data))

    def submit(arg):
        client, payload = arg
        gate.wait(10)
        before = time.perf_counter_ns()
        client.request("POST", "/v1/chat/completions", payload, {"Content-Type": "application/json"})
        response = client.getresponse()
        result = response.read()
        after = time.perf_counter_ns()
        if response.status != 400 or json.loads(result)["error"]["message"] != "'max_tokens' must be at least 1":
            raise RuntimeError("Unexpected validation result")
        return before, after

    spans = list(pool.map(submit, zip(clients, data)))
    return (max(end for _, end in spans) - min(start for start, _ in spans)) / 1e6


def timing(pool, clients, count, width, pairs):
    fixture = body(count)
    inputs = []
    for i in range(width):
        fixture["messages"][-1]["content"] = f"Iteration {i}. Answer with only the word BLUE."
        inputs.append({flag: json.dumps(dict(fixture, pyroclast_cache_tools=flag)).encode()
                       for flag in (False, True)})
    samples = {"plain": [], "cached": []}
    for i in range(pairs + 1):
        for flag in ((False, True) if i % 2 == 0 else (True, False)):
            elapsed = batch(pool, clients, [row[flag] for row in inputs])
            if i:  # discard the warm-up pair
                samples["cached" if flag else "plain"].append(round(elapsed, 6))
    return dict(tool_results=count, clients=width, batch_ms=samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8083)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=16)
    args = parser.parse_args()
    if args.pairs <= 0 or args.pairs % 2:
        parser.error("Use a positive even pair count to balance both orders")
    service = Client(f"http://127.0.0.1:{args.port}")
    health, before = service.get("/health"), service.get("/stats")
    if (health["arch"] != "nemochonk" or health["max_ctx"] < 100000
            or before["active"] or service.get("/status")["queued"]):
        parser.error("Use an idle NemoChonk server with at least 100K context")
    result = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                  pairs=args.pairs, runs=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as f, ExitStack() as stack, ThreadPoolExecutor(8) as pool:
        clients = [stack.enter_context(closing(HTTPConnection("127.0.0.1", args.port, timeout=30)))
                   for _ in range(8)]
        for count in (0, 24, 64):
            for width in (1, 4, 8):
                r = timing(pool, clients, count, width, args.pairs)
                result["runs"].append(r)
                print(count, width, *(round(median(t), 3) for t in r["batch_ms"].values()))
        after = service.get("/stats")
        if after["tokens_total"] != before["tokens_total"] or after["active"]:
            raise RuntimeError("Inference detected during prompt preparation")
        json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
