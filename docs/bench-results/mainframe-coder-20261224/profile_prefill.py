"""Replay the timestamp profile on an idle server started with PYROCLAST_STAMPS=1.

Run this script from the fork root. Each output row matches one "chunk of"
section in the server log. No completions or model data are written.
"""
import argparse
from pathlib import Path
import sys
from threading import Event

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from bench import Client
from bench_agents import stream
from bench_coder import source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    args = parser.parse_args()
    client = Client(args.base)
    order = [[13, 52, 102, 198], [198, 52, 13, 102], [102, 198, 13, 52]]
    print("Round Blocks Tokens Prompt_ms First_s")
    for rep, sizes in enumerate(order):
        for blocks in sizes:
            prompt = f"[{rep} {blocks} Trace]\n" + source(blocks) + "\nReply only OK."
            body = dict(messages=[dict(role="user", content=prompt)], max_tokens=1,
                        temperature=0, reasoning_effort="none")
            if client.get("/stats")["active"] or client.get("/status")["queued"]:
                raise RuntimeError("Server busy, retry when idle")
            row = stream(client.base, body, Event())
            if row["cache_n"]:
                raise RuntimeError("Unexpected prefix reuse. Restart between runs.")
            print(rep, blocks, row["prompt_n"], row["prompt_ms"], row["ttft"], flush=True)


if __name__ == "__main__":
    main()
