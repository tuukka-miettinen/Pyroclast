"""Change one field in a code review request, then change its first line as a control."""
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
    for doc, start, size, lines in [("A", 0, 18000, 32), ("B", 52000, 41700, 65)]:
        source = text[start:start + size]
        notes = "".join(f"Item {i}: verify the return value.\n" for i in range(lines))
        edits = [("start","BLUE","ONE"), ("end","BLUE","TWO"),
                 ("middle","RED","TWO"), ("middle","GREEN","TWO"),
                 ("middle","WHITE","TWO"), ("end","WHITE","THREE"),
                 ("control","BLACK","FOUR")]
        for case, color, number in edits:
            if client.get("/stats")["active"]:
                raise RuntimeError("Server busy")
            label = "PINE" if case == "control" else "OAK"
            user = (f"Document {doc}. Project label: {label}.\n\n```rust\n{source}\n```\n\n"
                    f"Assigned color: {color}.\nReview checklist:\n{notes}\n"
                    f"Revision: {number}. Reply with the project label from the first line, "
                    "the assigned color and the revision, separated by spaces. "
                    "Only those three uppercase words, without punctuation.")
            out = client.stream({"messages": [{"role":"user","content":user}], "temperature":0,
                                 "reasoning_effort":"none", "seed":1, "max_tokens":16})
            if out["error"] or not out["timings"]:
                raise RuntimeError(out["error"] or "No timings")
            t = out["timings"]
            print(json.dumps(dict(doc=doc, case=case, cached=t["cache_n"], read=t["prompt_n"],
                                  ms=t["prompt_ms"], ttft=round(1000*out["ttft_s"],2),
                                  answer=out["text"].strip(), ok=out["text"].strip()==f"{label} {color} {number}")),flush=True)
            time.sleep(2 if doc=="A" else 5)


if __name__ == "__main__":
    main()
