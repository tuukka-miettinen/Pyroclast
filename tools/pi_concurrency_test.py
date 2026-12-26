"""Verify that two to eight Pi clients reach one Pyroclast queue and decode together.

Uses the selected Pi provider from models.json and requires a direct /v1 URL
with /health, /props and /stats on the same host. Start with an idle server.
The requests use temporary directories, no tools and no saved sessions.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from urllib.parse import urlsplit


LABELS = ("AMBER", "COBALT", "IVORY", "JADE", "CORAL", "SLATE", "RUBY", "LIME")


def settings(provider, model):
    home = Path(os.environ.get("PI_CODING_AGENT_DIR", "~/.pi/agent")).expanduser()
    entry = json.loads((home / "models.json").read_text())["providers"][provider]
    url = urlsplit(entry["baseUrl"])
    if (url.scheme not in ("http", "https") or not url.hostname or url.username
            or url.password or url.path.rstrip("/") != "/v1" or url.query or url.fragment):
        raise ValueError("Expected a direct Pi baseUrl ending in /v1")
    ids = [row["id"] for row in entry["models"]]
    if not model:
        matches = [name for name in ids if name.lower().startswith("nemochonk")]
        if len(matches) != 1:
            raise ValueError("Use --model to select one configured NemoChonk ID")
        model = matches[0]
    if model not in ids:
        raise ValueError("Model not listed under the selected Pi provider")
    return url, model


def read(url, path):
    conn = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    client = conn(url.hostname, url.port, timeout=5)
    try:
        client.request("GET", path)
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        client.close()


def run(pi, provider, model, name, barrier, origin):
    prompt = (f"Print 120 lines numbered 001 to 120. Each line must contain the word {name} "
              f"followed by a space and its three digit number. Begin with {name} 001. "
              f"End with {name} 120. Include all intermediate lines. No commentary or Markdown.")
    args = [pi, "--offline", "--no-approve", "-p", "--mode", "json", "--provider", provider,
            "--model", model, "--thinking", "off", "--no-session", "--no-context-files",
            "--no-extensions", "--no-skills", "--no-prompt-templates", "--no-tools", "--no-mcp",
            "--system-prompt", "Follow the formatting instructions exactly. Output only the requested list.",
            prompt]
    first = last = final = None
    with tempfile.TemporaryDirectory(prefix="pi-concurrency-") as work:
        barrier.wait(15)
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, cwd=work) as process:
            timer = threading.Timer(90, process.kill)
            timer.start()
            try:
                for line in process.stdout:
                    try:
                        event = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if event.get("type") == "message_update" and event.get("assistantMessageEvent", {}).get("type") == "text_delta":
                        last = time.monotonic() - origin
                        if first is None:
                            first = last
                    if event.get("type") == "message_end" and event.get("message", {}).get("role") == "assistant":
                        final = event["message"]
                status = process.wait()
            finally:
                timer.cancel()
    if status or not final or first is None or final.get("stopReason") != "stop":
        raise RuntimeError(f"Pi stream {name} did not finish normally. Check the Pi version and provider.")
    if final.get("provider") != provider or final.get("model") != model:
        raise RuntimeError("Pi selected a different provider or model")
    text = "".join(c["text"] for c in final["content"] if c.get("type") == "text")
    return dict(first=first, last=last, exact=text.strip().splitlines() ==
                [f"{name} {i:03d}" for i in range(1, 121)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", default="pyroclast")
    parser.add_argument("--model")
    parser.add_argument("--clients", type=int, default=2, choices=range(2, len(LABELS) + 1),
                        help="Number of Pi processes to start together (default 2)")
    args = parser.parse_args()
    n = args.clients
    pi = shutil.which("pi")
    if not pi:
        parser.error("Pi must be on PATH")
    url, model = settings(args.provider, args.model)
    if read(url, "/health").get("arch") != "nemochonk" or read(url, "/props")["total_slots"] < n:
        parser.error(f"Expected NemoChonk with at least {n} slots")
    initial = read(url, "/stats")
    if any(initial[k] for k in ("active", "running", "decoding", "paused")) or read(url, "/status")["queued"]:
        parser.error("Server busy, retry when idle")
    barrier = threading.Barrier(n)
    origin = time.monotonic()
    peak = 0
    with ThreadPoolExecutor(n) as pool:
        jobs = [pool.submit(run, pi, args.provider, model, name, barrier, origin) for name in LABELS[:n]]
        while not all(job.done() for job in jobs):
            peak = max(peak, read(url, "/stats")["decoding"])
            time.sleep(.10)
        rows = [job.result() for job in jobs]
    batches = read(url, "/stats")["decode_batches"] - initial["decode_batches"]
    all_started = max(r["first"] for r in rows)
    overlap = min(r["last"] for r in rows) - all_started
    print(f"Peak decoding {peak}, joint decode batches {batches}, stream overlap {overlap:.2f} s")
    print(f"All {n} Pi clients received text by {all_started:.2f} s including startup")
    print(f"Exact 120-line lists {sum(r['exact'] for r in rows)}/{n}")
    if peak != n or batches <= 0 or overlap <= 0:
        raise SystemExit(f"Could not verify {n} concurrent streams. Retry on an idle server.")
    print("PASS")


if __name__ == "__main__":
    main()
