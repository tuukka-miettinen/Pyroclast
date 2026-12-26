"""Measure new prompt tokens in a long conversation on an idle, private server."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
import bench


def run(base, out):
    client = bench.Client(base)
    assert not client.get("/status")["busy"]
    report = dict(health=client.get("/health"), props=client.get("/props"), runs=[])
    # 14 tokens per record plus the fixed template. Grow one conversation in place.
    messages = []
    first = 0
    for i, count in enumerate([9500, 1150, 1150, 1150, 100]):
        chunk = "".join(bench.RECORD.format(n=n) for n in range(first, first + count))
        first += count
        content = f"[archive batch {i}]\n{chunk}Reply with the single word OK."
        messages.append(dict(role="user", content=content))
        body = dict(messages=messages, temperature=0, seed=1, reasoning_effort="none", max_tokens=8)
        digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        row = dict(batch=i, records=count, body_sha256=digest)
        result = client.stream(body)
        if result["error"]:
            raise ValueError(result["error"])
        row.update(bench.rates(result))
        row.update(answer=result["text"], finish=result["finish"],
                   ttft_s=result["ttft_s"], total_s=result["total_s"])
        print(json.dumps(row), flush=True)
        report["runs"].append(row)
        out.write_text(json.dumps(report, indent=2) + "\n")
        assert row["prompt_tokens"] >= 131072 and (not i or row["cached_tokens"] >= 131072)
        assert row["answer"].strip().upper().rstrip(".") == "OK"
        messages.append(dict(role="assistant", content=result["text"]))
        time.sleep(4)
    print("Median appended tok/s", statistics.median(x["prompt_tps"] for x in report["runs"][1:4]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    run(args.base, args.out)
