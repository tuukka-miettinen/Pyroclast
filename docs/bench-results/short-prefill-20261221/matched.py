"""Measure small, fresh code prompts. Run from the repository root with the server running."""
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, "tools")
from bench import Client


def main():
    client = Client("http://127.0.0.1:8083")
    source = Path(__file__).with_name("source.txt").read_text()
    sizes = [512, 1536, 3072, 6144, 12288]
    for r in range(3):
        for j, size in enumerate(sizes):
            if client.get("/stats")["active"]:
                raise SystemExit("Server busy")
            start = r * 39000 + j * 3000
            sample = source[start:start + size]
            assert len(sample) == size
            text = f"[request {chr(65 + 5*r + j)}]\n{sample}\nReply with only OK."
            reply = client.stream({
                "messages": [{"role": "user", "content": text}],
                "temperature": 0, "seed": 1, "reasoning_effort": "none", "max_tokens": 8,
            })
            if reply["error"] or not reply["timings"]:
                raise SystemExit(reply["error"] or "Missing server timings")
            t = reply["timings"]
            # The original 'bytes' label is a slice length in characters. 'read' counts tokens.
            row = dict(r=r, bytes=size, read=t["prompt_n"], cached=t["cache_n"],
                       ms=t["prompt_ms"], rate=t["prompt_per_second"],
                       ttft=round(1000 * reply["ttft_s"], 2), ok=reply["text"].strip() == "OK")
            print(json.dumps(row), flush=True)
            time.sleep(2.5 if size > 7000 else 0.6)


if __name__ == "__main__":
    main()
