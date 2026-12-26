"""Measure concurrent uncached code prefill on one idle Pyroclast.

Use a new marker unless restarting between trials. All clients send a single
request together. Only new prompt tokens count. Elapsed time includes the
queue, tokenization, first sample and HTTP overhead through the slowest first
stream event. Overlapping server timings must not be added together.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
import threading

from bench import Client
from bench_agents import stream
from bench_coder import source


def body(marker, rep, clients, size, lane):
    # Vary the first user token and function identifiers. Changing only a
    # suffix would allow the prefix cache to serve most of the test.
    tag = f"[{lane} {rep} {clients} {size} {marker}]"
    code = source(13 * size).replace("record_", f"record{chr(65 + lane)}_")
    content = f"{tag}\n{code}\nAcknowledge this file. Reply with just OK."
    return dict(messages=[dict(role="user", content=content)], temperature=0,
                max_tokens=1, reasoning_effort="none")


def measure(rows, before, after):
    if any(r["cache_n"] != 0 for r in rows):
        raise ValueError("Prefix reuse detected. Restart or use a fresh marker.")
    if any(r["predicted_n"] != 1 or r["prompt_n"] <= 0 for r in rows):
        raise ValueError("Expected one generated token per prompt")
    if after["tokens_total"] - before["tokens_total"] != len(rows):
        raise ValueError("Unexpected server traffic during prefill")
    begin = min(r["start"] for r in rows)
    first = sorted(r["first"] - begin for r in rows)
    tokens = sum(r["prompt_n"] for r in rows)
    return dict(clients=len(rows), fresh=tokens, cached=0, tps=tokens / first[-1],
                launch_skew_s=max(r["start"] for r in rows) - begin,
                first_s=first[0], median_s=median(first), last_s=first[-1],
                prefill_batches=after["prefill_batches"] - before["prefill_batches"],
                prompts=[r["prompt_n"] for r in rows],
                server_prompt_ms=[r["prompt_ms"] for r in rows])


def batch(client, pool, marker, rep, clients, size):
    tasks = [body(marker, rep, clients, size, i) for i in range(clients)]
    before = client.get("/stats")
    if before["active"] or client.get("/status")["queued"]:
        raise RuntimeError("Server busy, retry when idle")
    gate = threading.Barrier(clients)

    def send(task):
        gate.wait(10)
        return stream(client.base, task, threading.Event())

    rows = list(pool.map(send, tasks))
    return dict(round=rep, size_k=size, **measure(rows, before, client.get("/stats")))


def design(rounds):
    widths = [1, 2, 4, 8]
    for i in range(rounds):
        offset = i % len(widths)
        for size in ([4, 1] if i % 2 else [1, 4]):
            for n in widths[offset:] + widths[:offset]:
                yield i + 1, n, size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8083")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--marker", required=True)
    parser.add_argument("--settings", required=True, help="Machine and service settings")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("Expected one or more rounds")
    client = Client(args.base)
    data = dict(settings=args.settings, marker=args.marker, rounds=args.rounds,
                slots=client.get("/props")["total_slots"], complete=False, runs=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x") as out, ThreadPoolExecutor(8) as pool:
        for rep, n, size in design(args.rounds):
            row = batch(client, pool, args.marker, rep, n, size)
            data["runs"].append(row)
            data["complete"] = len(data["runs"]) == 8 * args.rounds
            out.seek(0)
            json.dump(data, out, indent=2)
            out.truncate()
            out.flush()
            print(f"{rep} {n} x {size}K {row['fresh']} fresh {row['tps']:.1f} tok/s "
                  f"first {row['first_s']:.3f}s last {row['last_s']:.3f}s", flush=True)


if __name__ == "__main__":
    main()
