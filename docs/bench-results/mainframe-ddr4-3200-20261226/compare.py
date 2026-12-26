"""Recompute the Mainframe comparisons from recorded requests. No GPU or server needed."""
from collections import defaultdict
from pathlib import Path
import json
import re
from statistics import median

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "mainframe-nemochonk-68-20261225" / "merged"
RAM = ROOT.parent / "mainframe-ddr4-20261225"
LABELS = {
    "short": "Short",
    "prompt-4k": "4K",
    "prompt-16k": "16K",
}
ORDER = ["1K code first token (ms)", "Short first token (ms)", "4K first token (ms)",
         "16K first token (ms)", "4K prefill", "16K prefill", "Short decode",
         "4K decode", "16K decode", "Eight clients combined",
         "All eight started (ms)", "Longest stream gap (ms)"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def reads(path):
    data = defaultdict(list)
    for count, rate in re.findall(r"(\d+) worker\(s\) median ([.\d]+) GB/s", path.read_text()):
        data[count + " worker" + ("" if count == "1" else "s")].append(float(rate))
    assert len(data) == 3 and all(len(v) == 2 for v in data.values())
    return data


def guard(path, target):
    record = load(path / "server-temps.json")
    assert record["error"] is None and record["target_c"] == target
    assert max(record["peak_c"].values()) < record["cutoff_c"] == 90


def measurements(*paths):
    data = defaultdict(list)
    binaries, pauses = set(), set()
    for path in paths:
        path = ROOT / path
        trial = load(path / "results.json")
        assert trial["run"]["status"] == "complete"
        assert trial["quality"]["passed"] == trial["quality"]["total"] == 12
        assert trial["hardware"]["ram_gib"] == 96
        assert trial["software"]["server"]["arch"] == "nemochonk"
        assert trial["model"]["context_tokens"] == 524288
        binaries.add(trial["software"]["sha256"])
        pauses.add(trial["configuration"]["pause_seconds"])
        rows = [r for r in trial["requests"] if r["phase"] == "performance"]
        assert len(rows) == 9
        for row in rows:
            assert row["error"] is None and row["tokens"]["cached_tokens"] == 0
            name = LABELS[row["case_id"]]
            metrics = row["metrics"]
            data[name + " first token (ms)"].append(metrics["ttft_s"] * 1000)
            if name != "Short":
                data[name + " prefill"].append(metrics["prompt_tps"])
            data[name + " decode"].append(metrics["decode_tps"])
        if path == OLD:
            continue
        paced = path.name.startswith("paced-")
        guard(path, 81 if paced else 77)
        assert trial["configuration"]["pause_seconds"] == (4 if paced else 1)
        assert trial["hardware"]["ram_mts"] == 3200
        agents = load(path / "agents.json")
        assert agents["props"]["total_slots"] == 8 and len(agents["runs"]) == 3
        for i, run in enumerate(agents["runs"], 1):
            marker = "34b2ea43" if paced else "a68dec26"
            assert run["marker"] == f"{marker} {i} eight"
            assert len(run["requests"]) == 8 and run["scenario"] == "eight"
            assert all(not r["cache_n"] and r["predicted_n"] == 128 for r in run["requests"])
            assert abs(run["throughput"] * run["elapsed"] - 1024) < 1e-5
            data["Eight clients combined"].append(run["throughput"])
            data["All eight started (ms)"].append(run["both_started"] * 1000)
            gap = max(row["gap_max"] for row in run["requests"])
            data["Longest stream gap (ms)"].append(gap * 1000)
        if paced:
            code = load(path / "prefill.json")
            assert code["marker"] == "34b2ea43" and len(code["runs"]) == 3
            for run in code["runs"]:
                assert run["cached"] == 0 and run["fresh"] == 1058
                data["1K code first token (ms)"].append(run["first_s"] * 1000)
    assert len(binaries) == len(pauses) == 1
    assert all(len(values) == 3 * len(paths) for values in data.values())
    return {key: data[key] for key in ORDER if key in data}


def table(label, a, b, x, y, digits=1):
    print(f"\n| {label} | {a} | {b} | Change |")
    print("| --- | ---: | ---: | ---: |")
    for key in x:
        left, right = median(x[key]), median(y[key])
        delta = (right / left - 1) * 100
        change = f"{delta:+.1f}%" if round(delta, 1) != 0 else "0.0%"
        print(f"| {key} | {left:,.{digits}f} | {right:,.{digits}f} | {change} |")


def matched_outputs():
    saved = load(ROOT / "output-digests.json")["runs"]
    by_id = {}
    for group, records in saved.items():
        path = OLD if group == "ram-2133" else ROOT / group
        rows = [r for r in load(path / "results.json")["requests"] if r["phase"] == "performance"]
        by_id[group] = {r["id"]: r for r in rows}
        assert records.keys() == by_id[group].keys() and len(records) == 9
        for key, entry in records.items():
            assert entry["output_tokens"] == by_id[group][key]["tokens"]["output_tokens"]
            assert 0 <= entry["accepted"] <= entry["drafted"]
        if group != "ram-2133":
            assert records == saved["ram-1"]
    matched = [key for key, record in saved["ram-2133"].items()
               if record["sha256"] == saved["ram-1"][key]["sha256"]]
    print(f"\nIdentical standard responses between boots, {len(matched)} of 9.")
    for key in matched:
        prior = by_id["ram-2133"][key]["metrics"]["decode_tps"]
        current = median(by_id[g][key]["metrics"]["decode_tps"] for g in ("ram-1", "ram-2", "ram-3"))
        print(f"{key} from {prior:.1f} to {current:.1f} tok/s ({(current / prior - 1) * 100:+.1f}%)")


def long_context():
    paths = ["long-before", "long-after", "long-whole"]
    samples = []
    for path in paths:
        trial = load(ROOT / path / "long.json")
        build = "before" if path == "long-before" else "after"
        expected = load(ROOT / "checks.json")["executables"][build]["sha256"]
        assert trial["executable_sha256"] == expected
        assert trial["search"] == ("whole" if path == "long-whole" else "default")
        guard(ROOT / path, 74)
        rows = trial["runs"]
        assert len(rows) == 5 and not rows[0]["cached_tokens"]
        assert all(r["cached_tokens"] >= 131072 for r in rows[1:])
        assert all(r["answer"] == "OK" and r["finish"] == "stop" for r in rows)
        samples.append(rows)
    print("\n| New tokens per turn | Before | After | Change | After, full search |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for group in zip(*samples):
        for key in ("body_sha256", "prompt_tokens", "cached_tokens", "read_tokens"):
            assert len({r[key] for r in group}) == 1
        before, after, whole = (r["prompt_tps"] for r in group)
        tokens = group[0]["read_tokens"]
        cached = group[0]["cached_tokens"]
        print(f"| {tokens:,} after {cached:,} | {before:,.1f} | {after:,.1f} | "
              f"{(after / before - 1) * 100:+.1f}% | {whole:,.1f} |")
    before, after, whole = (median(r["prompt_tps"] for r in rows[1:4]) for rows in samples)
    print(f"| Median of three 16K turns | {before:,.1f} | {after:,.1f} | "
          f"{(after / before - 1) * 100:+.1f}% | {whole:,.1f} |")
    print(f"\nDefault vs full search at 0.6.1, 16K turns {(after / whole - 1) * 100:+.1f}%")


def scheduler():
    normal = measurements("after-1", "after-2")
    other = measurements("slots-1", "slots-2")
    table("Scheduler in 0.6.1", "`--parallel 8`", "`--slots 8`", normal, other)


def paced():
    historical = measurements("paced-old")
    old = measurements("paced-before", "paced-before-2")
    new = measurements("paced-after", "paced-after-2")
    hashes = load(ROOT / "paced-digests.json")
    assert len(hashes) == 4 and all(len(run) == 9 for run in hashes.values())
    for i, suffix in enumerate(["", "-2"], 1):
        a, b = hashes["paced-before" + suffix], hashes["paced-after" + suffix]
        assert a.keys() == b.keys()
        matched = sum(a[key] == b[key] for key in a)
        print(f"Service pair {i}, {matched}/9 responses identical")
    print(f"\nHistorical build at 3200, median 1K code TTFT {median(historical[ORDER[0]]):.1f} ms")
    table("Service pacing at 3200", "Before", "After", old, new)


def available_memory():
    snapshots = load(ROOT / "memory.json")
    recent = [row for key, row in snapshots.items() if key != "ram-2133"]
    assert len(recent) == 7
    for at in ("start", "stop"):
        values = [row[at]["available_kib"] / 2**20 for row in recent]
        assert all(row[at]["swap_used_kib"] == 0 for row in recent)
        print(f"Memory available at {at}, {min(values):.2f} to {max(values):.2f} GiB")


def main():
    checks = load(ROOT / "checks.json")
    verification = load(ROOT / "verification.json")
    assert checks["executables"]["after"]["sha256"] == verification["sha256"]
    assert verification["servers"]["slots-pressure"]["outgrow_case"]
    for category, names in [
        ("historical_service", ["paced-old"]),
        ("ram_control", [OLD, "ram-1", "ram-2", "ram-3"]),
        ("before", ["before-1", "before-2", "paced-before", "paced-before-2"]),
        ("after", ["after-1", "after-2", "slots-1", "slots-2", "paced-after", "paced-after-2"]),
    ]:
        for path in names:
            digest = load(ROOT / path / "results.json")["software"]["sha256"]
            assert checks["executables"][category]["sha256"] == digest

    table("Read rate (GB/s)", "2133", "3200", reads(RAM / "read-2133.txt"), reads(ROOT / "read-3200.txt"), 2)
    table("Same executable", "2133", "3200", measurements(OLD), measurements("ram-1", "ram-2", "ram-3"))
    table("Merge at 3200", "Before", "After", measurements("before-1", "before-2"), measurements("after-1", "after-2"))
    matched_outputs()
    available_memory()
    long_context()
    scheduler()
    paced()


if __name__ == "__main__":
    main()
