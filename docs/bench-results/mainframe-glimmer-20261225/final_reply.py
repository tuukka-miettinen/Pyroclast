"""Exercise an explicit answer-only turn and a replayed workflow on Muse.

Callers choose the final (tool_choice=none) stage. Earlier calls use automatic
selection with the benchmark's normal tools. No proposed action is executed.
"""
import argparse
import hashlib
import json
from pathlib import Path

from bench import Client, rates
from bench_coder import history, workflow


def cases():
    for i, (body, check) in enumerate(history("mainframe-glimmer-1-history", 152)):
        body["tool_choice"] = "none"
        yield f"history{i}", body, check
    for name, (body, check) in workflow("mainframe-glimmer-1-workflow"):
        if name == "report":
            body["tool_choice"] = "none"
        yield name, body, check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    args = parser.parse_args()
    client = Client(args.base)
    health = client.get("/health")
    if health.get("arch") != "muse" or health["status"] != "ok" or client.get("/status")["busy"]:
        raise SystemExit("Expected idle Muse")
    args.out.touch(exist_ok=False)
    initial = client.get("/stats")["tokens_total"]
    rows = []
    data = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                requests=rows, complete=False)
    for name, body, check in cases():
        final = body.get("tool_choice") == "none"
        reply = client.stream(body)
        if reply["error"] or not reply["timings"] or not reply["usage"]:
            raise RuntimeError(f"No response for case {name}")
        functions = [call["function"] for call in reply["calls"]]
        digest = hashlib.sha256(json.dumps([reply["text"], functions]).encode()).hexdigest()
        valid = check(reply)
        if final:
            valid = valid and reply["finish"] == "stop" and not functions and not reply["think"]
        row = dict(name=name, cap=body["max_tokens"], tool_choice=body.get("tool_choice", "auto"),
                   valid=valid, reason_characters=len(reply["think"]), calls=len(functions),
                   finish=reply["finish"], digest=digest, **rates(reply),
                   ttft_s=reply["ttft_s"], wall_s=reply["total_s"])
        rows.append(row)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
        print(name, "valid", valid, "calls", row["calls"], "finish", row["finish"],
              "tokens", row["output_tokens"], "read", row["read_tokens"])
    data["extra_tokens"] = client.get("/stats")["tokens_total"] - initial - sum(r["output_tokens"] for r in rows)
    data["complete"] = True
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Validated", sum(r["valid"] for r in rows), "of", len(rows), "extra", data["extra_tokens"])
    if data["extra_tokens"] or not all(r["valid"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
