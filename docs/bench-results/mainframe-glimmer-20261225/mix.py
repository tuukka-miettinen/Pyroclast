"""Short generated-code, prose and sampling workloads for Muse on a fresh Pyroclast."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from bench import Client, rates
from bench_agents import TASKS


TASKS_EXTRA = (
    "Implement interval merging and intersection in Python with type annotations and seven pytest cases. Start with code.",
    "Design a minimal asynchronous job scheduler in Rust. Include a working example and a cancellation test.",
    "Explain in Finnish, in four paragraphs, why snow sometimes sounds crunchy. Give concrete examples.",
    "Write a dialogue in a train station. Give each speaker a different explanation for the lost luggage.",
    "Write a tutorial on preparing a vegetable garden for winter. Include a checklist and a weekly timeline.",
    "Create a database migration plan for a bookstore. Show SQL statements and a rollback plan.",
    "Create a shell script to report per-user storage locally. Explain each line in a comment.",
    "Design a JSON event format for a delivery truck. Give five realistic sample records and document each field.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8083")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True)
    parser.add_argument("--limit", type=int, default=224)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()
    client = Client(args.base)
    health = client.get("/health")
    if health.get("arch") != "muse" or health["status"] != "ok":
        raise SystemExit("Expected Glimmer")
    requests = []
    data = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                limit=args.limit, requests=requests)
    args.out.touch(exist_ok=False)
    for rnd in range(args.rounds):
        for i, prompt in enumerate(TASKS + TASKS_EXTRA):
            temp = (0, 0.7)[(rnd + i // 2) % 2]
            effort = ("low", "none")[i % 2]
            text = f"[Mainframe {rnd}/{i}] " + prompt
            request = dict(messages=[dict(role="user", content=text)],
                           reasoning_effort=effort, temperature=temp, top_p=0.95,
                           seed=5107 + 37 * rnd + i, max_tokens=args.limit)
            response = client.stream(request)
            if response["error"] or not response["finish"] or not response["timings"]:
                raise RuntimeError(f"Chat {i} failed {response['error']}")
            tokens = [response["text"], response["think"], response["finish"]]
            digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
            timing = response["timings"]
            stat = dict(case=i, round=rnd, temp=temp, effort=effort, **rates(response),
                        ttft_s=response["ttft_s"], total_s=response["total_s"],
                        digest=digest, finish=response["finish"],
                        draft=timing.get("draft_n"), accepted=timing.get("draft_n_accepted"))
            requests.append(stat)
            args.out.write_text(json.dumps(data, indent=2) + "\n")
            print(f"{rnd}/{i} temp {temp:.1f} {effort} {stat['decode_tokens']} tokens "
                  f"{stat['decode_tps']:.1f} tok/s {digest[:10]}", flush=True)
    print("Median generated tokens/s", round(statistics.median(r["decode_tps"] for r in requests), 2))


if __name__ == "__main__":
    main()
