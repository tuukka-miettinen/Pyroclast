"""Compare RAM settings on Mainframe using its existing NemoChonk service.

The default checks readiness only. --run sends the three benchmark workloads.
No service management, firmware changes, model launches or elevated privileges.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import secrets
from statistics import median
import subprocess
import sys
import tempfile
import time

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))
import bench
import bench_prefill
from glimmer_guard import CUTOFF, INTERVAL, launch, read, sensors


def hardware():
    output = subprocess.check_output(
        ["udevadm", "info", "-q", "property", "-p", "/sys/devices/virtual/dmi/id"], text=True
    )
    fields = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    dimms = []
    for i in range(int(fields["MEMORY_ARRAY_NUM_DEVICES"])):
        key = f"MEMORY_DEVICE_{i}_"
        if int(fields.get(key + "SIZE", "0")):
            dimms.append((int(fields[key + "SIZE"]), int(fields[key + "CONFIGURED_SPEED_MTS"])))
    speeds = {speed for _, speed in dimms}
    if len(dimms) != 4 or len(speeds) != 1 or min(speeds) <= 0:
        raise SystemExit(f"Expected four DIMMs at one known rate. Found {dimms}")
    cpu = next(s.split(":", 1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
               if s.startswith("model name"))
    return cpu, sum(size for size, _ in dimms) // 2**30, speeds.pop()


def idle(client):
    stats = client.get("/stats")
    status = client.get("/status")
    if status["busy"] or status["queued"] or any(stats[k] for k in
            ("active", "decoding", "running", "paused", "kv_reserved_tokens")):
        raise SystemExit("NemoChonk is busy. Wait until all clients are idle.")
    return stats["tokens_total"]


def code_trial(out):
    # Reuse the single-lane 1K case. The full sweep has eight concurrent
    # 4K reads, which hit the thermal cutoff here and obscure CPU effects.
    client = bench.Client("http://127.0.0.1:8083")
    marker = secrets.token_hex(4)
    with ThreadPoolExecutor(1) as pool:
        rows = [bench_prefill.batch(client, pool, marker, rep, 1, 1) for rep in range(4)]
    with out.open("x") as f:
        json.dump(dict(marker=marker, warmup=rows[0], runs=rows[1:]), f, indent=2)
        f.write("\n")


def run_tool(script, options, paths, peak):
    # Only the benchmark client belongs to us. Never signal the model service.
    def sample():
        temps = read(paths)
        for label, value in temps.items():
            peak[label] = max(peak.get(label, 0), value)
        if max(temps.values()) >= CUTOFF:
            raise SystemExit(f"Stopped the benchmark at {temps}. Let the GPU cool.")

    sample()
    cmd = [sys.executable, "-B", script, *options]
    with launch(cmd, os.environ.copy()) as child:
        try:
            while child.poll() is None:
                sample()
                try:
                    child.wait(timeout=INTERVAL)
                except subprocess.TimeoutExpired:
                    pass
            sample()
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    if child.returncode:
        raise SystemExit(f"{script.name} exited with status {child.returncode}. Discard this trial.")


def summarize(out, count):
    (report,) = out.glob("standard/*/results.json")
    data = json.loads(report.read_text())
    prefill = json.loads((out / "prefill.json").read_text())
    agents = json.loads((out / "agents.json").read_text())["runs"]
    rows = [r for r in data["requests"] if r["phase"] == "performance"]
    if (data["run"]["status"] != "complete" or len(rows) != 9 or
            any(r["status"] == "failed" for r in data["requests"]) or
            data["quality"]["passed"] != 12 or data["configuration"].get("pause_seconds") != 4 or
            len(prefill["runs"]) != 3 or len(agents) != 3):
        raise SystemExit("Incomplete trial or failed sanity checks. Review the saved results.")
    if any(r["tokens"]["cached_tokens"] for r in rows) or any(
            r["cache_n"] for a in agents for r in a["requests"]):
        raise SystemExit("Cached input detected. Discard this trial.")
    expected = sum(r["tokens"]["output_tokens"] for r in data["requests"])
    expected += sum(r["predicted_n"] for a in agents for r in a["requests"])
    expected += 1 + len(prefill["runs"])  # warm-up plus single-token replies
    if count != expected:
        raise SystemExit("Other traffic or a restart detected. Discard this trial.")
    result = {"1K first token (ms)": 1000 * median(r["first_s"] for r in prefill["runs"])}
    for row in data["summaries"]:
        if row["case_id"] == "short":
            result["Short decode (tok/s)"] = row["decode_tps"]["median"]
        else:
            result[row["case_id"].removeprefix("prompt-").upper() + " prefill (tok/s)"] = row["prompt_tps"]["median"]
    result["Eight clients (total tok/s)"] = median(a["throughput"] for a in agents)
    if len(result) != 5 or any(not v or v < 0 for v in result.values()):
        raise SystemExit("Missing or invalid timings. Discard this trial.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="send benchmark requests after checks")
    parser.add_argument("--code-trial", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    if args.code_trial:
        code_trial(args.code_trial)
        return
    cpu, gib, speed = hardware()
    client = bench.Client("http://127.0.0.1:8083")
    h = client.get("/health")
    if h.get("status") != "ok" or h.get("arch") != "nemochonk":
        raise SystemExit("Wait for the usual NemoChonk service on 8083.")
    slots = client.get("/props")["total_slots"]
    if slots != 8 or h["max_ctx"] != 524288:
        raise SystemExit("This comparison expects eight slots and 524288 context.")
    start = idle(client)
    paths = sensors()
    peak = read(paths)
    settings = (f"{cpu}, {gib} GiB DDR4 at {speed} MT/s, RX 7900 XTX, "
                f"{h['model']} v{h['version']}, {slots} slots, ctx {h['max_ctx']}")
    print(settings, flush=True)
    print("Server idle. GPU temperatures in C", peak, flush=True)
    if not args.run:
        print("Checks only. Use --run to measure.")
        return
    if max(peak.values()) >= 75:
        raise SystemExit("Wait for the GPU to cool below 75 C before starting.")
    root = Path.home() / ".local/state/pyroclast/ram-tests"
    root.mkdir(exist_ok=True, parents=True)
    out = Path(tempfile.mkdtemp(prefix=f"ddr4-{speed}-", dir=root))
    print("Writing results to", out, flush=True)
    run_tool(Path(__file__), ["--code-trial", out / "prefill.json"], paths, peak)
    idle(client)
    run_tool(TOOLS / "bench.py", [
        "--rounds", "3", "--pause-seconds", "4", "--cpu", cpu, "--gpu", "AMD Radeon RX 7900 XTX",
        "--ram-gib", str(gib), "--out", out / "standard"
    ], paths, peak)
    time.sleep(5)
    idle(client)
    run_tool(TOOLS / "bench_agents.py", [
        "--rounds", "3", "--marker", secrets.token_hex(4), "--settings", settings,
        "--cases", "eight", "--limit", "128", "--out", out / "agents.json"
    ], paths, peak)
    count = idle(client) - start
    metrics = summarize(out, count)
    summary = dict(settings=settings, speed_mts=speed, peak_c=peak, medians=metrics)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for label, value in metrics.items():
        print(f"{label:30} {value:8.2f}")
    print("GPU peaks in C", peak)
    print("Saved", out / "summary.json")


if __name__ == "__main__":
    main()
