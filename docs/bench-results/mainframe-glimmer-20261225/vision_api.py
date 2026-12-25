"""Exercise the full 4,096-token Muse vision input on an isolated local server."""
import argparse
import base64
import json
from pathlib import Path
import struct
import zlib

from bench import Client, rates


def halves(left, right):
    side = 1792
    raw = (b"\x00" + bytes(left) * (side // 2) + bytes(right) * (side // 2)) * side

    def chunk(key, data):
        return struct.pack(">I", len(data)) + key + data + struct.pack(">I", zlib.crc32(key + data))

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," +
            base64.b64encode(png).decode("ascii")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--settings", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    client = Client(args.base)
    health = client.get("/health")
    if health.get("arch") != "muse" or not health.get("vision") or health["status"] != "ok":
        raise SystemExit("Expected Glimmer with vision")
    args.out.touch(exist_ok=False)
    requests, messages = [], []
    report = dict(settings=args.settings, version=health["version"], context=health["max_ctx"],
                  pixels=[1792, 1792], requests=requests)

    def send(parts, expected):
        messages.append({"role": "user", "content": parts})
        resp = client.stream(dict(messages=messages, temperature=0, reasoning_effort="none",
                                  seed=8, max_tokens=48))
        if resp["error"] or not resp["timings"] or not resp["usage"]:
            raise RuntimeError("Bad response")
        text = resp["text"].lower()
        at = [text.find(word) for word in expected]
        good = min(at) >= 0 and at == sorted(at) and resp["finish"] == "stop"
        row = dict(**rates(resp), text=resp["text"], valid=good, finish=resp["finish"],
                   ttft_s=resp["ttft_s"], total_s=resp["total_s"])
        messages.append({"role": "assistant", "content": resp["text"], "reasoning_content": resp["think"]})
        requests.append(row)
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        print(len(requests), row["prompt_tokens"], row["cached_tokens"], row["valid"], row["text"][:60])

    send([halves((225, 22, 22), (22, 22, 225)),
          {"type": "text", "text": "Which colour is on the left and which on the right? Two words in order."}],
         ["red", "blue"])
    send([halves((22, 175, 22), (245, 245, 22)),
          {"type": "text", "text": "Look only at this new image. Name its left and right colours in order."}],
         ["green", "yellow"])
    send("Name the right colour of the first image then the right colour of the second image.", ["blue", "yellow"])
    if (not all(r["valid"] for r in requests) or requests[0]["read_tokens"] < 4096 or
            requests[1]["read_tokens"] < 4096 or requests[1]["cached_tokens"] < 4096 or
            requests[2]["cached_tokens"] < 8192 or requests[2]["read_tokens"] >= 80):
        raise SystemExit("Inspect the colour answers and cache counts")


if __name__ == "__main__":
    main()
