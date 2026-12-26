"""Measure useful generation and cache reuse after a full context limit test.

Run immediately after context_test.py with the same idle Glimmer server.
Use an identical synthetic document but leave room for a longer answer.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics

from bench import Client, rates
from context_test import archive


TASKS = (
    "Implement a Python function that extracts tagged verification codes from the archive format above. "
    "Include tests for duplicate and missing entries. Write the code directly.",
    "Design a Rust command line program that validates one archive in a single pass. Include code and "
    "a brief explanation of its memory use.",
    "Explain in Finnish how to check the consistency of a large archive of numbered text records. "
    "Give detailed examples for a beginner.",
    "Propose a SQL schema for the archive. Include constraints, example inserts, two audit queries, "
    "and a short migration plan.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    args = parser.parse_args()
    prior = json.loads(args.previous.read_text())
    client = Client(args.base)
    health = client.get("/health")
    if (health.get("arch") != "muse" or health["status"] != "ok" or
            health["max_ctx"] != prior["context"] or prior["settings"] != args.settings or
            client.get("/status")["busy"]):
        raise SystemExit("Use the same idle Glimmer server as the full archive test")
    args.out.touch(exist_ok=False)
    codes = random.Random(prior["seed"]).sample(range(10000000, 100000000), 3)
    prefix = archive(prior["records"], codes, prior["seed"]).rsplit("\n", 48)[0]
    rows = []
    data = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                seed=prior["seed"], records=prior["records"], requests=rows, complete=False)
    before = client.get("/stats")["tokens_total"]
    for i, task in enumerate(TASKS):
        body = dict(messages=[dict(role="user", content=prefix + "\n\nEnd of records.\n" + task)],
                    temperature=0 if i < 2 else 0.7, top_p=0.95, seed=2039 + i,
                    max_tokens=192, reasoning_effort="none", priority=-100)
        reply = client.stream(body)
        if reply["error"] or not reply["timings"] or not reply["usage"]:
            raise RuntimeError(f"No response to case {i}")
        row = dict(case=i, temperature=body["temperature"], **rates(reply), finish=reply["finish"],
                   digest=hashlib.sha256(json.dumps([reply["text"], reply["think"]]).encode()).hexdigest(),
                   ttft_s=reply["ttft_s"], total_s=reply["total_s"])
        rows.append(row)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
        print(i, "cached", row["cached_tokens"], "read", row["read_tokens"], "out", row["output_tokens"],
              "generation", round(row["decode_tps"] or 0, 2), "TTFT", round(row["ttft_s"], 3), flush=True)
        if row["cached_tokens"] < prior["context"] - 10000:
            raise SystemExit("Archive prefix not reused")
    data["extra_tokens"] = client.get("/stats")["tokens_total"] - sum(r["output_tokens"] for r in rows) - before
    data["complete"] = True
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Median generation", round(statistics.median(r["decode_tps"] for r in rows), 2))
    if data["extra_tokens"] or not all(r["decode_tps"] and r["finish"] in ("stop", "length") for r in rows):
        raise SystemExit("Check traffic or replies")


if __name__ == "__main__":
    main()
