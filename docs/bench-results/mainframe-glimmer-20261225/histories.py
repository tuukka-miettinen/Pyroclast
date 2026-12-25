"""Replay eight independent long histories on a fresh single-slot Muse server.

Run only on Mainframe's isolated ports. The synthetic answers stay in
memory until the follow-ups. Save timings, hashes and correctness flags.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from bench import Client, rates, records


def memory():
    fields = ("MemAvailable", "SwapFree")
    return {k + "_kib": int(value.split()[0])
            for line in Path("/proc/meminfo").read_text().splitlines()
            for k, value in [line.split(":", 1)] if k in fields}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--rows", type=int, default=4400)
    parser.add_argument("--seed", type=int, default=99217)
    args = parser.parse_args()
    client = Client(args.base)
    health, props = client.get("/health"), client.get("/props")
    stats = client.get("/stats")
    if (health.get("arch") != "muse" or health["status"] != "ok" or props["total_slots"] != 1
            or stats["tokens_total"] or client.get("/status")["busy"]):
        raise SystemExit("Use a fresh, idle Muse engine with one slot")
    data = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                seed=args.seed, rows=args.rows, memory_before=memory(), requests=[], complete=False)
    args.out.touch(exist_ok=False)
    codes = random.Random(args.seed).sample(range(10000000, 100000000), 16)
    histories = []
    for i in range(8):
        doc = records(args.rows, {0.2: f"Special record. The BEACON code is {codes[i]}.",
                                  0.8: f"Special record. The KITE code is {codes[i + 8]}."})
        text = (f"[Document {i}] Keep track of the two special records in this archive.\n\n" + doc +
                "\nWhat is the eight-digit BEACON code? Give only the number.")
        histories.append([dict(role="user", content=text)])

    for turn in range(2):
        times = []
        for i, history in enumerate(histories):
            status = client.get("/status")
            if status["busy"] or status["queued"]:
                raise SystemExit("Unexpected requests")
            if turn:
                history.append(dict(role="user", content="Now give only the eight-digit KITE code."))
            start = time.monotonic()
            reply = client.stream(dict(messages=history, max_tokens=24, temperature=0,
                                       reasoning_effort="none", seed=1))
            wall = time.monotonic() - start
            if reply["error"] or not reply["timings"] or not reply["usage"]:
                raise RuntimeError(f"No answer for case {i}")
            history.append(dict(role="assistant", content=reply["text"],
                                reasoning_content=reply["think"]))
            valid = reply["text"].strip() == str(codes[i + 8 * turn]) and reply["finish"] == "stop"
            result = dict(document=i, turn=turn, valid=valid, **rates(reply), finish=reply["finish"],
                          digest=hashlib.sha256(reply["text"].encode()).hexdigest(),
                          ttft_s=reply["ttft_s"], wall_s=wall, memory=memory())
            data["requests"].append(result)
            args.out.write_text(json.dumps(data, indent=2) + "\n")
            times.append(wall)
            print("turn", turn, "doc", i, "read", result["read_tokens"], "cached",
                  result["cached_tokens"], "seconds", round(wall, 3), "valid", valid, flush=True)
        print("Turn", turn, "total", round(sum(times), 3),
              "median", round(statistics.median(times), 3))
    data["extra_tokens"] = client.get("/stats")["tokens_total"] - sum(
        r["output_tokens"] for r in data["requests"])
    data["complete"] = True
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    if data["extra_tokens"] or not all(r["valid"] for r in data["requests"]):
        raise SystemExit("Check traffic and document retrieval")


if __name__ == "__main__":
    main()
