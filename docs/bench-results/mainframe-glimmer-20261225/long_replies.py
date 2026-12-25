"""Check if a longer cap changes the five short answers to a long tool history."""
import argparse
import hashlib
import json
from pathlib import Path

from bench import Client, rates
from bench_coder import history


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
    for i, (body, check) in enumerate(history("mainframe-glimmer-1-history", 152)):
        body["max_tokens"] = 256
        reply = client.stream(body)
        if reply["error"] or not reply["timings"] or not reply["usage"]:
            raise RuntimeError(f"No response for case {i}")
        digest = [reply["text"], [call["function"] for call in reply["calls"]]]
        exact = check(reply)
        row = dict(case=i, cap=body["max_tokens"], exact=exact,
                   valid=exact and reply["finish"] == "stop" and not reply["calls"] and not reply["think"],
                   reason_characters=len(reply["think"]), answer_characters=len(reply["text"]),
                   calls=len(reply["calls"]), finish=reply["finish"], **rates(reply),
                   digest=hashlib.sha256(json.dumps(digest).encode()).hexdigest(),
                   ttft_s=reply["ttft_s"], wall_s=reply["total_s"])
        rows.append(row)
        args.out.write_text(json.dumps(data, indent=2) + "\n")
        print(i, "valid", row["valid"], "exact", exact, "calls", row["calls"], "finish", row["finish"],
              "chars", row["answer_characters"], row["reason_characters"], "tokens", row["output_tokens"])
    data["extra_tokens"] = client.get("/stats")["tokens_total"] - initial - sum(r["output_tokens"] for r in rows)
    data["complete"] = True
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Validated", sum(r["valid"] for r in rows), "of", len(rows), "extra", data["extra_tokens"])
    if data["extra_tokens"] or not all(r["valid"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
