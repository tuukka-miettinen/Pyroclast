"""Test the configured NemoChonk, DeepSeek or Muse context limit on an idle HTTP server.

One long synthetic request reads three records at 1%, 50% and 99%.
This can occupy the engine for over an hour. Only measurements are
saved. The test does not change settings or start another model.
"""
import argparse
import datetime
import json
from pathlib import Path
import random
import re
import time
import urllib.error
import urllib.request

from bench import Client


RECORD = "record{n:06d}: alpha beta gamma delta epsilon zeta eta theta.\n"
TAGS = ("ORBIT", "LANTERN", "CEDAR")
QUESTION = ("\n\nWhat are the eight-digit verification codes for ORBIT, LANTERN and CEDAR, "
            "in that exact order? Write the three numbers only separated by spaces. No commentary.")


def archive(count, codes, seed):
    lines = [RECORD.format(n=i) for i in range(count)]
    positions = [count // 100, count // 2, count * 99 // 100]
    for tag, code, index in reversed(list(zip(TAGS, codes, positions))):
        lines.insert(index, f"\nPriority archive entry. The verification code for {tag} is {code}.\n\n")
    return (f"Archive test version {seed}. Use the three priority archive entries to answer "
            "the question below.\n\n" + "".join(lines) + "\nEnd of records. Padding:")


def post(client, prefix, padding, limit, timeout=2400):
    body = dict(messages=[dict(role="user", content=prefix + " z" * padding + QUESTION)],
                priority=-100, max_tokens=limit, temperature=0, seed=1, reasoning_effort="none", stream=False)
    request = urllib.request.Request(client.base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


def rejected_length(client, prefix, padding, context):
    status, data = post(client, prefix, padding, 1)
    message = data.get("error", {}).get("message", "")
    match = re.search(r"request \((\d+) tokens\) exceeds the available context size \((\d+) tokens\)", message)
    if status != 400 or not match or int(match[2]) != context:
        raise RuntimeError(f"Expected a context-length rejection, got HTTP {status}")
    return int(match[1])


def size_input(client, context, codes, seed):
    # The HTTP API reserves 64 tokens for a response. Size an oversized
    # input using the server tokenizer and trim single-token padding.
    goal = context - 64
    rows = (goal - 2048) // 14
    for _ in range(5):
        prefix = archive(rows, codes, seed)
        # A full context of one-token padding keeps even an overestimate
        # of tokens per row from accidentally launching a long inference.
        unpadded = rejected_length(client, prefix, context, context) - context
        padding = goal - unpadded
        if 8 < padding < 4096:
            over = rejected_length(client, prefix, padding + 1, context)
            if over != goal + 1:
                raise RuntimeError("The token immediately over the limit was not rejected as expected")
            return prefix, padding, rows
        rows += round((padding - 1500) * rows / unpadded)
    raise RuntimeError("Could not size the archive for this tokenizer")


def idle(client):
    stats = client.get("/stats")
    if any(stats[k] for k in ("active", "running", "decoding", "paused")) or client.get("/status")["queued"]:
        raise RuntimeError("The service is busy")
    return stats


def probe_timeout(health, arch, seconds):
    # Preserve unqualified NemoChonk and DeepSeek commands. A Muse probe
    # on the separate Glimmer ports has always required --arch muse.
    allowed = (arch,) if arch else ("nemochonk", "deepseek")
    if health["status"] != "ok" or health["arch"] not in allowed or health["max_ctx"] < 65536:
        raise ValueError(f"Use a ready {' or '.join(allowed)} server with a context of at least 65536")
    if seconds is not None and seconds < 1:
        raise ValueError("--timeout must be positive")
    return seconds or (14400 if health["arch"] == "deepseek" else 2400)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8083")
    parser.add_argument("--arch", choices=("nemochonk", "deepseek", "muse"),
                        help="Require a specific model. With no flag, accept NemoChonk or DeepSeek.")
    parser.add_argument("--seed", type=int, default=1427)
    parser.add_argument("--timeout", type=int, help="Seconds to wait for the full input (DeepSeek 14400, others 2400)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True, help="Record hardware, build and server flags")
    args = parser.parse_args()
    client = Client(args.base)
    health = client.get("/health")
    try:
        timeout = probe_timeout(health, args.arch, args.timeout)
    except ValueError as error:
        parser.error(str(error))
    if args.out.exists():
        parser.error("Choose a new output file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    idle(client)
    context = health["max_ctx"]
    codes = random.Random(args.seed).sample(range(10000000, 100000000), 3)
    prefix, padding, rows = size_input(client, context, codes, args.seed)
    before = idle(client)
    print("Rejected", context - 63, "tokens. Testing", context - 64, "input tokens.", flush=True)
    start = time.monotonic()
    status, result = post(client, prefix, padding, 48, timeout=timeout)
    wall = time.monotonic() - start
    if status != 200:
        raise RuntimeError(f"Expected a complete answer, got HTTP {status}")
    message = result["choices"][0]
    numbers = re.findall(r"\b[0-9]{8}\b", message["message"].get("content") or "")
    usage = result["usage"]
    after = idle(client)
    record = dict(settings=args.settings, version=health["version"], seed=args.seed, context=context,
                  utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  records=rows, padding=padding, rejected_input=context - 63, input_tokens=usage["prompt_tokens"],
                  cached_tokens=usage["prompt_tokens_details"]["cached_tokens"],
                  completion_tokens=usage["completion_tokens"], wall_s=round(wall, 3),
                  prompt_ms=result["timings"]["prompt_ms"], kv_bytes=after["kv_bytes"],
                  kv_blocked=after["kv_blocked"] - before["kv_blocked"],
                  extra_tokens=after["tokens_total"] - before["tokens_total"] - usage["completion_tokens"],
                  found=[str(x) in numbers for x in codes], ordered=numbers == list(map(str, codes)),
                  stopped=message["finish_reason"] == "stop")
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(record, file, indent=2)
        file.write("\n")
    print("Read", record["input_tokens"], "tokens in", record["wall_s"], "s including the reply.",
          "Retrieved", sum(record["found"]), "of 3 in order" if record["ordered"] else "of 3.")
    if record["input_tokens"] != context - 64 or not record["completion_tokens"] or not record["stopped"]:
        raise SystemExit("The longest accepted prompt did not finish normally")
    if record["extra_tokens"] or record["cached_tokens"]:
        raise SystemExit("Use a fresh seed and a server with no other traffic for an uncached measurement")
    if not record["ordered"]:
        raise SystemExit("The request fit, but the model did not retrieve the three codes in order")


if __name__ == "__main__":
    main()
