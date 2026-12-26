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
        guard(path, 81 if paced or path.name.startswith("probe-81") else 77)
        assert trial["configuration"]["pause_seconds"] == (4 if paced else 1)
        assert trial["hardware"]["ram_mts"] == 3200
        if path.name.startswith("probe-"):
            continue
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


def explain_decode():
    # The server logs rounded tokens per pass, including the first token.
    # Convert that ratio back to approximate elapsed decode time per pass.
    saved = load(ROOT / "decode-diagnostics.json")["runs"]
    controls = load(ROOT / "output-digests.json")["runs"]
    expected = load(ROOT / "checks.json")["executables"]["ram_control"]["sha256"]
    probes = ["probe-81a", "probe-77a", "probe-77b", "probe-81b"]
    original = ["ram-2133", "ram-1", "ram-2", "ram-3"]
    assert set(saved) == set(original + probes)
    decode = {}
    for run, data in saved.items():
        path = OLD if run == "ram-2133" else ROOT / run
        trial = load(path / "results.json")
        assert trial["software"]["sha256"] == expected
        rows = {r["id"]: r for r in trial["requests"] if r["phase"] == "performance"}
        assert rows.keys() == data.keys()
        decode[run] = {}
        for key, entry in data.items():
            n = rows[key]["tokens"]["output_tokens"]
            assert n == entry["output_tokens"] and 0 <= entry["accepted"] <= entry["drafted"]
            if run in original:
                assert all(entry[k] == v for k, v in controls[run][key].items())
            elapsed = rows[key]["timings"]["decode_s"]
            tokens = entry["tokens_per_pass"]
            decode[run][key] = (rows[key]["metrics"]["decode_tps"], tokens, 1000 * elapsed * tokens / n)

    print("\n| 16K round | Accepted drafts, 2133 → 3200 | Tokens/pass | Approx. ms/pass | Decode (tok/s) |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for i in range(1, 4):
        key = f"performance-prompt-16k-r{i}"
        a, b = [saved[run][key]["accepted"] for run in original[:2]]
        values = [decode[run][key] for run in original]
        older, newer = values[0], [median(col) for col in zip(*values[1:])]
        print(f"| {i} | {a} → {b} | {older[1]:.2f} → {newer[1]:.2f} | "
              f"{older[2]:.1f} → {newer[2]:.1f} | {older[0]:.1f} → {newer[0]:.1f} |")

    cool = measurements("probe-77a", "probe-77b")
    normal = measurements("probe-81a", "probe-81b")
    rows = ["4K prefill", "16K prefill", "Short decode", "4K decode", "16K decode"]
    table("Only the pacing target changes", "77 °C", "81 °C", {k: cool[k] for k in rows}, normal)
    for i in (1, 2, 3):
        key = f"performance-prompt-16k-r{i}"
        print(f"16K round {i}")
        for run in probes:
            d = saved[run][key]
            print(run, d["sha256"][:8], d["accepted"], d["drafted"],
                  round(decode[run][key][0], 1), d["junction_c"]["median"])
    for suffix in ("a", "b"):
        x, y = [saved[f"probe-{t}{suffix}"] for t in (77, 81)]
        print(f"Pair {suffix} matched hashes", sum(x[k]["sha256"] == y[k]["sha256"] for k in x))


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


def new_release():
    release = ROOT / "upstream-062"
    verification = load(release / "verification.json")
    summaries = load(ROOT / "checks.json")
    assert verification["sha256"] == summaries["executables"]["0.6.2"]["sha256"]
    assert verification["servers"]["slots-pressure"]["outgrow_case"]
    saved = load(release / "digests.json")["runs"]
    assert len(saved) == 8

    def rates(prefix, label):
        paths = []
        for i in (1, 2):
            name = f"{prefix}{label}-{i}"
            path = release / name
            paths.append(path)
            trial = load(path / "results.json")
            version = "before" if label == "ref" else "0.6.2"
            assert trial["software"]["sha256"] == summaries["executables"][version]["sha256"]
            assert trial["software"]["server"]["version"] == ("0.5.11" if label == "ref" else "0.6.2")
            request = {r["id"]: r for r in trial["requests"] if r["phase"] == "performance"}
            assert saved[name].keys() == request.keys()
            for key, counts in saved[name].items():
                assert len(counts["sha256"]) == 64
                assert counts["output_tokens"] == request[key]["tokens"]["output_tokens"]
                assert 0 <= counts["accepted"] <= counts["drafted"]
        return measurements(*paths)

    comparisons = []
    for prefix in ("", "paced-"):
        a, b = [rates(prefix, name) for name in ("ref", "next")]
        comparisons.append((a, b))
        matches = same_counts = 0
        for i in (1, 2):
            x, y = [saved[f"{prefix}{name}-{i}"] for name in ("ref", "next")]
            matches += sum(x[key]["sha256"] == y[key]["sha256"] for key in x)
            same_counts += sum(x[key] == y[key] for key in x)
        print(f"{prefix or 'standard-'}matched {matches}/18 response hashes, {same_counts}/18 including drafts")

    def cells(x, y, key):
        if key not in x:
            return "— | — | —"
        before, after = median(x[key]), median(y[key])
        delta = (after / before - 1) * 100
        show = f"{delta:+.1f}%" if round(delta, 1) else "0.0%"
        return f"{before:,.1f} | {after:,.1f} | {show}"

    print("\n| At 3200 MT/s | 0.5.11, 77 °C | 0.6.2, 77 °C | Change | 0.5.11, 81 °C | 0.6.2, 81 °C | Change |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in ORDER:
        print(f"| {key} | " + " | ".join(cells(x, y, key) for x, y in comparisons) + " |")

    for label, (a, b) in zip(["77 °C", "81 °C"], comparisons):
        for key in ["4K prefill", "16K prefill", "Short decode", "4K decode", "16K decode", "Eight clients combined"]:
            r, n = a[key], b[key]
            pairs = [(r[:3], n[:3]), (r[3:], n[3:])]
            shifts = ", ".join(f"{(median(y)/median(x)-1)*100:+.1f}%" for x, y in pairs)
            print(f"{label} {key} {min(r):.1f}–{max(r):.1f} vs {min(n):.1f}–{max(n):.1f}, paired changes {shifts}")

    baseline = load(ROOT / "long-before" / "long.json")["runs"]
    turns = []
    for trial, build in [("long-ref", "before"), ("long-next", "0.6.2")]:
        directory = release / trial
        guard(directory, 74)
        data = load(directory / "long.json")
        assert data["search"] == "default"
        assert data["executable_sha256"] == summaries["executables"][build]["sha256"]
        assert len(data["runs"]) == len(baseline) == 5
        for row, original in zip(data["runs"], baseline):
            assert all(row[k] == original[k] for k in ("body_sha256", "read_tokens", "cached_tokens", "prompt_tokens"))
            assert row["answer"] == "OK" and row["finish"] == "stop"
        turns.append(data["runs"])

    def turn_rates(rows):
        return {"Initial 133K": [rows[0]["prompt_tps"]],
                "Median of three 16K additions": [r["prompt_tps"] for r in rows[1:4]],
                "Final 1,419 tokens": [rows[4]["prompt_tps"]]}

    table("Long-chat prefill", "0.5.11", "0.6.2", turn_rates(turns[0]), turn_rates(turns[1]))
    excluded = load(release / "aborted-slots-81.json")
    assert excluded["peak_c"]["junction"] == excluded["cutoff_c"] == 90
    assert excluded["target_c"] == 81 and "thermal cutoff" in excluded["error"]
    startup = load(release / "startup.json")
    assert len(startup) == 12
    schedulers = []
    for i, prefix in enumerate(("", "paced-")):
        for label in ("ref", "next", "slots"):
            for number in (1, 2):
                run = f"{prefix}{label}-{number}"
                info = startup[run]
                data = load(release / run / "results.json")
                assert info["executable_sha256"] == data["software"]["sha256"]
                assert info["version"] == data["software"]["server"]["version"]
                assert info["target_c"] == (81 if prefix else 77)
                assert info["scheduler"] == ("--slots 8" if label == "slots" else "--parallel 8")
                assert info["vram_experts_at_startup"] == (4840 if label == "slots" else 4830)
        other = [release / f"{prefix}slots-{n}" for n in (1, 2)]
        for path in other:
            assert load(path / "results.json")["software"]["sha256"] == verification["sha256"]
        slots, parallel = measurements(*other), comparisons[i][1]
        schedulers.append((slots, parallel))

    print("\n| Scheduler in 0.6.2 | `--slots 8` 77 °C | `--parallel 8` 77 °C | Change | "
          "`--slots 8` 81 °C | `--parallel 8` 81 °C | Change |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in ["Eight clients combined", "All eight started (ms)", "Longest stream gap (ms)",
                "Short first token (ms)", "16K prefill", "16K decode"]:
        print(f"| {key} | " + " | ".join(cells(x, y, key) for x, y in schedulers) + " |")
    for label, (a, b) in zip(["77 °C", "81 °C"], schedulers):
        rates_a, rates_b = a["Eight clients combined"], b["Eight clients combined"]
        print(label, f"slots {min(rates_a):.1f}–{max(rates_a):.1f}, "
              f"parallel {min(rates_b):.1f}–{max(rates_b):.1f} tok/s")
    for prefix in ("", "paced-"):
        matched = 0
        for n in (1, 2):
            left, right = [load(release / f"{prefix}{label}-{n}" / "agents.json")["runs"]
                           for label in ("slots", "next")]
            for group, (a, b) in enumerate(zip(left, right), 1):
                assert a["marker"] == b["marker"] and a["tokens_total"] == b["tokens_total"] == 1024
                assert a["decode_batches"] == 0 and b["decode_batches"] == 128
                matches = sum(x["sha"] == y["sha"] for x, y in zip(a["requests"], b["requests"]))
                matched += matches
                if matches == 8:
                    print(f"{prefix or 'standard-'}launch {n}, group {group}, 8/8 outputs matched "
                          f"at {a['throughput']:.1f} vs {b['throughput']:.1f} tok/s")
        print(f"{prefix or 'standard-'}scheduler comparison, {matched}/48 matching client responses")


def final_release():
    release = ROOT / "upstream-0621"
    previous = ROOT / "upstream-062"
    metadata = load(ROOT / "checks.json")
    tests = load(release / "verification.json")
    digest = metadata["executables"]["0.6.21"]["sha256"]
    assert tests["sha256"] == digest
    assert tests["bench_sha256"] == metadata["bench"]["sha256"]
    assert tests["agent_bench_sha256"] == metadata["bench"]["bench_agents_sha256"]
    assert tests["servers"]["parallel"]["passed"] == 59
    assert tests["servers"]["parallel"]["clients"]["concurrency"]["pass_lines"] == 9
    assert tests["same"]["matched"] == tests["same"]["total"] == 600
    assert tests["check"]["top_tokens_matched"] == tests["check"]["total"] == 24
    objects = list(tests["gpu_objects"].values())
    assert len(objects) == 14 and sum(obj["exported_kernels"] for obj in objects) == 3458
    for obj in objects:
        assert not obj["different_functions"]
        assert not set(obj["sections_changed"]) & {".text", ".rodata", ".note"}
    models = load(release / "alternates.json")
    assert set(models) == {"muse", "deepseek"}
    for m in models.values():
        assert m["version"] == "0.6.21" and m["context"] == 131072
        assert m["responses_ok"] == 2 and max(m["peak_c"].values()) < 90

    saved = load(release / "digests.json")["runs"]
    prior = load(previous / "digests.json")["runs"]
    names = ["paced-final-1", "paced-final-2"]
    assert set(names) == set(saved)
    for name in names:
        trial = load(release / name / "results.json")
        assert trial["software"]["sha256"] == digest and trial["software"]["server"]["version"] == "0.6.21"
        rows = {r["id"]: r for r in trial["requests"] if r["phase"] == "performance"}
        assert rows.keys() == saved[name].keys()
        for key, counts in saved[name].items():
            assert counts["output_tokens"] == rows[key]["tokens"]["output_tokens"]
            assert 0 <= counts["accepted"] <= counts["drafted"] and len(counts["sha256"]) == 64
    labels = [("0.5.11", "paced-ref-"), ("0.6.2", "paced-next-")]
    for version, prefix in labels:
        matches = sum(saved[name][k]["sha256"] == prior[prefix + str(i)][k]["sha256"]
                      for i, name in enumerate(names, 1) for k in saved[name])
        print(f"0.6.21 vs {version}, {matches}/18 matching response hashes")

    old, interim = [measurements(*(previous / (prefix + str(i)) for i in (1, 2))) for _, prefix in labels]
    new = measurements(*(release / name for name in names))
    print("\n| Service pacing at 3200 | 0.5.11 | 0.6.2 | 0.6.21 | 0.6.21 vs 0.5.11 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for key in ORDER:
        a, b, c = [median(rates[key]) for rates in (old, interim, new)]
        delta = (c / a - 1) * 100
        show = f"{delta:+.1f}%" if round(delta, 1) else "0.0%"
        print(f"| {key} | {a:,.1f} | {b:,.1f} | {c:,.1f} | {show} |")
    for key in ["16K decode", "Eight clients combined"]:
        print(key, "by launch")
        for version, rates in zip(("0.5.11", "0.6.2", "0.6.21"), (old, interim, new)):
            print(version, f"{median(rates[key][:3]):.1f}, {median(rates[key][3:]):.1f}")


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
    explain_decode()
    available_memory()
    long_context()
    scheduler()
    paced()
    new_release()
    final_release()


if __name__ == "__main__":
    main()
