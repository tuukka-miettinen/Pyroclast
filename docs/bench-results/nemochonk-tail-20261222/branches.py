"""Measure changed questions over shared, uncached code and a changed-prefix control."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, "tools")
from bench import Client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8083)
    args = parser.parse_args()
    client = Client(f"http://127.0.0.1:{args.port}")
    text = args.text.read_text()
    for doc, start, size in [("A", 0, 18000), ("B", 52000, 41700)]:
        source = text[start:start + size]
        for turn, word in enumerate(["BLUE", "RED", "GREEN", "WHITE", "BLACK"]):
            if client.get("/stats")["active"]:
                raise RuntimeError("Server busy")
            # Change the very first line on the final turn. A cached answer or
            # a state from the other branch would give the wrong access label.
            label = "PINE" if turn == 4 else "OAK"
            user = (f"Document {doc}. Project label: {label}.\n\n```rust\n{source}\n```\n\n"
                    f"{word} is the requested color. Reply with the project label from the first line "
                    "followed by a space and the requested color. Only these two words, uppercase.")
            out = client.stream({"messages": [{"role":"user","content":user}], "temperature":0,
                                 "reasoning_effort":"none", "seed":1, "max_tokens":12})
            if out["error"] or not out["timings"]:
                raise RuntimeError(out["error"] or "No timings")
            t = out["timings"]
            print(json.dumps(dict(doc=doc, turn=turn, cached=t["cache_n"], read=t["prompt_n"],
                                  ms=t["prompt_ms"], ttft=round(1000*out["ttft_s"],2),
                                  answer=out["text"].strip(), ok=out["text"].strip()==label+" "+word)),flush=True)
            time.sleep(3 if doc=="A" else 7)


if __name__ == "__main__":
    main()
