"""Run the port's model and API checks serially; never load two engines at once.

Run after sourcing tools/env-mainframe.sh. --wait-model waits for the checked download manifest.
"""
import argparse
import datetime
import json
import pathlib
import re
import subprocess
import time
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("--wait-model", action="store_true")
parser.add_argument("--benchmark-repeats", type=int, default=1)
args = parser.parse_args()
repo = pathlib.Path(__file__).resolve().parents[1]
manifest = repo.parent / "models" / "pyroclast-manifest.json"
if args.wait_model:
    while not manifest.is_file():
        print("Waiting for checked model downloads", flush=True)
        time.sleep(30)
if not manifest.is_file():
    raise SystemExit("Run tools/download_models.py first")
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
logs = repo / "docs" / "bench-results" / "linux-port" / stamp
logs.mkdir(parents=True, exist_ok=True)
results = {"machine": "Linux test host", "cpu": "Ryzen 7 5700X / AVX2", "gpu": "RX 7900 XTX", "ram_gib": 92,
           "context": 131072, "threads": 8, "results": [], "complete": False}
(repo / "last-validation-path.txt").write_text(str(logs) + "\n")

def record(name, **extra):
    results["results"].append({"name": name, **extra})
    (logs / "validation.json").write_text(json.dumps(results, indent=2) + "\n")

def run(name, command, timeout):
    print(f"Starting {name}", flush=True)
    with (logs / f"{name}.log").open("w") as out:
        out.write("Command: " + repr([str(x) for x in command]) + "\n")
        out.flush()
        start = time.monotonic()
        p = subprocess.run(command, cwd=repo, stdout=out, stderr=subprocess.STDOUT, timeout=timeout)
    record(name, command=[str(x) for x in command], exit_code=p.returncode, seconds=time.monotonic() - start)
    if p.returncode:
        raise RuntimeError(f"{name} failed: {logs / (name + '.log')}")
    print(f"Passed {name}", flush=True)
    return (logs / f"{name}.log").read_text()

engine = [str(repo / "tools/run-linux.sh")]
options = ["--ctx", "131072", "--threads", "8"]
server = None
try:
    run("unit", ["cargo", "test", "--release"], 300)
    run("build", ["cargo", "build", "--release"], 300)
    smoke = run("chat", [*engine, "chat", "What is 17 times 23? Reply with the number only.", *options,
                         "--effort", "none", "--temp", "0", "--n", "64", "--park", "0"], 600)
    if not re.search(r"\b391\b", smoke):
        raise RuntimeError("The arithmetic smoke answer is wrong")
    check = run("check", [*engine, "check", *options, "--at", "60,3000", "--n", "12", "--park", "0"], 900)
    if "NO," in check or "WRONG:" in check:
        raise RuntimeError("Decode batch consistency or indexer check failed")
    same = run("same", [*engine, "same", *options, "--at", "5000", "--park", "0"], 1200)
    matches = re.findall(r"control (\d+)/(\d+) identical, guessed (\d+)/(\d+) identical", same)
    if len(matches) != 3 or any(len(set(m)) != 1 for m in matches):
        raise RuntimeError("Speculative decoding changes the token sequence")
    print("Starting API server", flush=True)
    with (logs / "server.log").open("w") as out:
        server = subprocess.Popen([*engine, "serve", *options], cwd=repo, stdout=out, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 300
    while True:
        if server.poll() is not None:
            raise RuntimeError("API server exited during startup")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8083/health", timeout=2) as r:
                if json.load(r).get("status") == "ok":
                    break
        except (OSError, ValueError):
            pass
        if time.monotonic() > deadline:
            raise RuntimeError("API server did not become ready")
        time.sleep(1)
    run("server-test", ["python3", "tools/server_test.py"], 1800)
    for i in range(max(1, args.benchmark_repeats)):
        benchmark = run(f"benchmark-{i + 1}", ["python3", "tools/bench.py", "--rounds", "1", "--gpu", "RX 7900 XTX",
                          "--cpu", "AMD Ryzen 7 5700X (AVX2)", "--ram-gib", "92"], 180)
        if "(sanity 12/12)" not in benchmark:
            raise RuntimeError("Benchmark sanity checks did not all pass")
    results["complete"] = True
    record("complete", passed=True)
    print(f"All validation passed: {logs}", flush=True)
except BaseException as e:
    record("failure", error=str(e))
    raise
finally:
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
