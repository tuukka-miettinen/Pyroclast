"""Replay the six Mainframe prompts or the long-context retrieval tests.

Run this script from the fork root against an idle, already running server.
The disk counter is the whole drive, including reads by other applications.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from bench import Client, rates, records, PROMPT4K, PROMPT16K


def samples():
    cases = [
        ('math', 'What is 17 times 23? Reply with the number only.', 18),
        ('code', 'Explain how to implement a bounded priority queue in Rust. Provide an example and a test. Be thorough.', 80),
        ('read', records(14) + '\nExplain the structure of the records. Include two examples of filtering records by score.', 48),
        ('english', 'Write an extensive guide to the geology and biology of the Baltic Sea, aimed at a marine science student.', 80),
        ('read4k', records(PROMPT4K) + '\nSummarize these records, including how to look up IDs and compare their scores.', 48),
        ('code2', 'Explain in detail how hash tables work. Provide a Python implementation with resizing and collision handling.', 80),
    ]
    for i, (name, prompt, limit) in enumerate(cases):
        yield name, f'[fp ds v1 {i}]\n' + prompt, limit, '391' if name == 'math' else ''


def retrieval():
    query = "storage_label = BASALT-118"
    for i, n in enumerate((PROMPT16K, PROMPT4K, 92, 0)):
        lines = records(n, {0.63: query}) if n else query
        prompt = f"[mf-ds-prefill {i}]\n{lines}\nWhat is storage_label? Reply with just its value."
        yield str(n), prompt, 20, 'BASALT-118'


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 1048576, 3)
    raise RuntimeError("Missing MemAvailable")


def measure(client, body, drive, name, expected):
    def reads():
        return int(drive.read_text().split()[2]) * 512

    before = reads()
    answer = client.stream(body)
    assert not answer['error'] and answer['finish'] in ('stop', 'length'), answer
    assert answer['text'] and '\ufffd' not in answer['text'], (name, answer)
    assert expected in answer['text'], (name, answer)
    if expected == 'BASALT-118':
        assert answer['finish'] == 'stop'
    r = rates(answer)
    timing = answer['timings']
    assert r['prompt_tokens'] == timing['prompt_n'] + timing['cache_n']
    assert r['output_tokens'] == timing['predicted_n']
    return dict(case=name, ttft=answer['ttft_s'], seconds=answer['total_s'],
                read_gib=round((reads() - before) / 2**30, 3), avail_gib=available_gib(),
                finish=answer['finish'], sha=hashlib.sha256(answer['text'].encode()).hexdigest(),
                rates=r, timing=timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", required=True, help="Machine, build and launch settings")
    parser.add_argument("--base", default="http://127.0.0.1:18083")
    parser.add_argument("--disk", type=Path, default=Path("/sys/block/nvme0n1/stat"))
    parser.add_argument("--retrieval", action="store_true")
    args = parser.parse_args()
    client = Client(args.base)
    data = dict(settings=args.settings, health=client.get('/health'), props=client.get('/props'), samples=[])
    if data['health']['arch'] != 'deepseek' or client.get('/status')['busy']:
        raise SystemExit("Expected an idle DeepSeek server")
    with args.out.open('x') as out:
        for name, prompt, limit, expected in retrieval() if args.retrieval else samples():
            body = dict(messages=[dict(role='user', content=prompt)], temperature=0,
                        reasoning_effort='none', seed=42, max_tokens=limit)
            row = measure(client, body, args.disk, name, expected)
            data["samples"].append(row)
            out.seek(0)
            json.dump(data, out, indent=2)
            out.write('\n')
            out.truncate()
            out.flush()
            print(f"{name} first token {row['ttft']:.3f}s, {row['read_gib']} GiB read, "
                  f"{row['avail_gib']} GiB available", flush=True)
    if not args.retrieval:
        median = statistics.median(r['rates']['decode_tps'] for r in data["samples"][1:])
        print(f"Median generation speed {median:.3f} tokens/s (excluding arithmetic)")


if __name__ == '__main__':
    main()
