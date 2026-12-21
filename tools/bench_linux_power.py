"""Sample a local Pyroclast server during a long prompt and generation on Linux.

Run with the server idle. This tool only reads Linux settings. It prints JSON
so runs on different power profiles can be compared without changing the engine.
"""
import argparse
import json
import secrets
import statistics
import threading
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


def summarize(rows):
    fields = {}
    for key in rows[0] if rows else ():
        vals = [row[key] for row in rows if row[key] is not None]
        if vals:
            fields[key] = {"median": statistics.median(vals), "max": max(vals)}
    return {"samples": len(rows), **fields}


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
        row = {"gpu_busy_pct": number(gpu / "gpu_busy_percent"),
               "mem_busy_pct": number(gpu / "mem_busy_percent"),
               "gpu_W": number(hw / "power1_average", 1e6),
               "core_MHz": number(hw / "freq1_input", 1e6),
               "memory_MHz": number(hw / "freq2_input", 1e6)}
        for path in hw.glob("temp*_label"):
            label = read(path)
            if label:
                row[label + "_C"] = number(hw / path.name.replace("_label", "_input"), 1000)
        phases["decode" if stats["decoding"] else "prefill"].append(row)
    thread.join()
    if not result.get("timings") or result.get("error"):
        raise SystemExit(result.get("error") or "No timings in server response")
    return {"timings": result["timings"], **{k: summarize(v) for k, v in phases.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", help="DRM card name, e.g. card1")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    gpu = gpu_path(args.card)
    hw = next((p for p in (gpu / "hwmon").glob("hwmon*") if read(p / "name") == "amdgpu"), None)
    if hw is None:
        parser.error("No amdgpu hardware monitor")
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
