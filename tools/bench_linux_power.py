"""Read AMD GPU sensors on Linux or measure a local Pyroclast workload.

Use --observe for a snapshot without sending requests. Otherwise start
with an idle server for the prompt and generation benchmark. Both modes
print JSON and leave power settings unchanged.
"""
import argparse
import json
import secrets
import statistics
import threading
import time
from pathlib import Path

import bench


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def number(path, scale=1):
    raw = read(path)
    return int(raw) / scale if raw and raw.isdigit() else None


def gpu_path(card):
    root = Path("/sys/class/drm")
    devices = [p / "device" for p in root.glob("card[0-9]*")
               if p.name[4:].isdigit() and read(p / "device/vendor") == "0x1002"]
    if card:
        devices = [d for d in devices if d.parent.name == card]
    if len(devices) != 1:
        raise SystemExit("Select the AMD GPU with --card cardN")
    return devices[0]


def sample(gpu, hw):
    row = {"gpu_busy_pct": number(gpu / "gpu_busy_percent"),
           "mem_busy_pct": number(gpu / "mem_busy_percent"),
           "gpu_W": number(hw / "power1_average", 1e6),
           "core_MHz": number(hw / "freq1_input", 1e6),
           "memory_MHz": number(hw / "freq2_input", 1e6),
           "fan_rpm": number(hw / "fan1_input")}
    for path in hw.glob("temp*_label"):
        label = read(path)
        if label:
            row[label + "_C"] = number(hw / path.name.replace("_label", "_input"), 1000)
    return row


def summarize(rows, detailed=False):
    fields = {}
    for key in dict.fromkeys(k for row in rows for k in row):
        vals = [row[key] for row in rows if row.get(key) is not None]
        if vals:
            fields[key] = {"median": statistics.median(vals), "max": max(vals)}
            if detailed:
                # Nearest rank, including a one-sample window.
                fields[key].update(n=len(vals), p95=sorted(vals)[(95 * len(vals) - 1) // 100])
    return {"samples": len(rows), **fields}


def observe(gpu, hw, seconds):
    start = time.monotonic()
    rows = [sample(gpu, hw)]
    while (elapsed := time.monotonic() - start) < seconds:
        # Skip missed ticks if reading the sensors took longer than usual.
        time.sleep((int(elapsed * 4) + 1) / 4 - elapsed)
        rows.append(sample(gpu, hw))
    result = {"card": gpu.parent.name, "latest": rows[-1]}
    if seconds:
        result.update(seconds=round(time.monotonic() - start, 3), window=summarize(rows, detailed=True))
    return result


def run(client, gpu, hw):
    if client.get("/stats")["active"]:
        raise SystemExit("Another request is running")
    text = (f"[power test {secrets.token_hex(4)}]\n" + bench.records(bench.PROMPT16K)
            + "\nExplain hash tables, balanced trees and bloom filters with Python examples. "
              "Compare their complexity under load. Write at least 900 words.")
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0,
            "seed": 1, "reasoning_effort": "none", "max_tokens": 384}
    result = {}
    done = threading.Event()

    def request():
        try:
            result.update(client.stream(body))
        finally:
            done.set()

    phases = {"prefill": [], "decode": []}
    thread = threading.Thread(target=request)
    thread.start()
    while not done.wait(0.2):
        stats = client.get("/stats")
        if stats["active"] > 1:
            raise SystemExit("Concurrent request detected, discard this run")
        if not stats["active"]:
            continue
        phases["decode" if stats["decoding"] else "prefill"].append(sample(gpu, hw))
    thread.join()
    if not result.get("timings") or result.get("error"):
        raise SystemExit(result.get("error") or "No timings in server response")
    return {"timings": result["timings"], **{k: summarize(v) for k, v in phases.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", help="DRM card name, e.g. card1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--rounds", type=int, default=3)
    mode.add_argument("--observe", type=int, nargs="?", const=0, metavar="SECONDS",
                      help="Read sensors only, once or over the given number of seconds")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.observe is not None and args.observe < 0:
        parser.error("--observe needs a nonnegative duration")
    gpu = gpu_path(args.card)
    hw = next((p for p in (gpu / "hwmon").glob("hwmon*") if read(p / "name") == "amdgpu"), None)
    if hw is None:
        parser.error("No amdgpu hardware monitor")
    if args.observe is not None:
        print(json.dumps(observe(gpu, hw, args.observe), indent=2))
        return
    client = bench.Client("http://127.0.0.1:8083")
    health = client.get("/health")
    if health.get("status") != "ok":
        parser.error("Wait for the local server to finish loading")
    cpu = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    report = {"server": health, "card": gpu.parent.name, "gpu_cap_W": number(hw / "power1_cap", 1e6),
              "visible_vram_MiB": number(gpu / "mem_info_vis_vram_total", 2**20),
              "gpu_mode": read(gpu / "power_dpm_force_performance_level"),
              "governor": read(cpu / "scaling_governor"), "epp": read(cpu / "energy_performance_preference"),
              "runs": [run(client, gpu, hw) for _ in range(args.rounds)]}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
