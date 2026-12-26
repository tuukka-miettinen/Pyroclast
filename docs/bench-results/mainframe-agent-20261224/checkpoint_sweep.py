"""Measure how eight private histories compete for prefix checkpoints.

Run once per server configuration on an idle NemoChonk process. Uses only
generated source files and simulated results. Nothing proposed by the
model is executed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))

from bench import Client
from bench_coder import assistant, read, result, run, source
from bench_turns import messages, number, ready, task


def history(label, agent, lane):
    pi = agent == "pi"
    data = source(136 if pi else 80).replace("record_", f"station_{lane}_")
    reader = "read" if pi else "read_file"
    chat = messages(f"{label}-{lane}", "Read this file as context for later changes. Do not edit it.")
    chat.extend([assistant(reader, {"path": "sensors.py"}, 1),
                 result(data if pi else read(data, "hermes"), 1),
                 {"role": "assistant", "content": "Reviewed."}])
    return chat


def branch(agent, seed, index):
    shell = "bash" if agent == "pi" else "terminal"
    output = f"Tests passed. The result code follows.\n{seed}"
    answer = output if agent == "pi" else json.dumps(dict(output=output, exit_code=0))
    return [dict(role="user", content="Run tests. Report only the code on the last line of the output."),
            assistant(shell, {"command": f"pytest -q -k station_{index}"}, index + 10),
            result(answer, index + 10)]


def replay(client, marker, serial):
    agents = ["pi", "hermes"] * 4
    histories = [history(marker, name, i) for i, name in enumerate(agents)]
    label = "serial" if serial else "together"

    def body(i, wave):
        agent, saved = agents[i], histories[i]
        if wave == 0:
            return task(agent, saved + [dict(role="user", content="Reply with the single word Ready.")], ready, 16)
        n = 53011 + 73 * wave + 7 * i
        endpoint = saved + branch(agent, n, wave)
        if wave in (3, 4):
            histories[i] = endpoint + [dict(role="assistant", content=str(n))]
        return task(agent, endpoint, number(n), 20)

    with ThreadPoolExecutor(len(agents)) as pool:
        for wave, kind in enumerate(("prime", "edit1", "edit2", "edit3", "append1", "append2")):
            specs = [body(i, wave) for i in range(len(agents))]
            before = client.get("/stats")
            start = time.monotonic()
            if serial and wave == 0:
                rows = [run(client, a, wave, spec) for a, spec in zip(agents, specs)]
            else:
                gate = threading.Barrier(len(agents))
                jobs = [pool.submit(run, client, a, wave, spec, gate) for a, spec in zip(agents, specs)]
                rows = [j.result() for j in jobs]
            elapsed = time.monotonic() - start
            after = client.get("/stats")
            if after["tokens_total"] - before["tokens_total"] != sum(r["output_tokens"] for r in rows):
                raise RuntimeError("Other requests interfered with the trial")
            yield dict(prime=label, wave=kind, wall_s=elapsed, requests=rows,
                       batches=after["prefill_batches"]-before["prefill_batches"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:8083")
    parser.add_argument("--settings", required=True)
    parser.add_argument("--marker", default="CYPRESS")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    client = Client(args.base)
    health, props, stats = client.get("/health"), client.get("/props"), client.get("/stats")
    if health["arch"] != "nemochonk" or props["total_slots"] != 8 or health["max_ctx"] < 131072:
        parser.error("Use an eight-slot NemoChonk server with at least 131072 context")
    if any(stats[k] for k in ("active", "running", "decoding", "paused")) or client.get("/status")["queued"]:
        parser.error("Start with an idle server")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = dict(settings=args.settings, marker=args.marker, slots=props["total_slots"],
                  context=health["max_ctx"], version=health["version"], runs=[])
    passed = 0
    with args.out.open("x") as f:
        for separate in (True, False):
            tag = args.marker + ("-S" if separate else "-T")
            for group in replay(client, tag, separate):
                report["runs"].append(group)
                rows = group["requests"]
                hits = sum(int(r["valid"]) for r in rows)
                passed += hits
                print(group["prime"], group["wave"], f"{hits}/8", sum(r["read_tokens"] for r in rows),
                      round(group["wall_s"], 3), flush=True)
        json.dump(report, f, indent=2)
    if passed != 96:
        raise SystemExit(f"Passed {passed}/96 checks")


if __name__ == "__main__":
    main()
