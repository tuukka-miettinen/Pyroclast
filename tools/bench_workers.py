"""Measure one to eight active workers against an idle server.

Run from the Pyroclast tree. Pass a new marker and output file each time.
Use --workload code for direct code completion in eight languages.
Use --workers 1 for a solo run or --workers 1,4,8 for a shorter sweep.
Only counts, timings and test settings are saved. The benchmark stops on
unrelated traffic, short responses, prompt cache hits or serialized streams.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import ceil
from pathlib import Path
import platform
from statistics import median
import threading
import time

from bench import Client
from bench_agents import TASKS, stream


# In the eight rounds each width appears once in every position and
# each ordered transition between distinct widths occurs once within a round.
ORDER = (1, 2, 8, 3, 7, 4, 6, 5)
WIDTHS = tuple(sorted(ORDER))
TASK_ORDER = (0, 5, 2, 7, 4, 3, 6, 1)
LANGUAGES = ("python", "rust", "typescript", "go", "java", "c", "swift", "cpp")
CODE_TASKS = (
    "Implement an incremental CSV reader in Python with escaped quotes, embedded line breaks, and a pytest suite.",
    "Write a Rust library for a bounded event queue, including iteration, graceful shutdown, and unit tests.",
    "Implement a streaming log viewer in TypeScript with filtering, pagination, cancellation, and tests.",
    "Write a Go package for a scheduled job queue with bounded concurrency, context cancellation, and race tests.",
    "Implement a Java cache with per-key expiration, a controllable clock, eviction statistics, and JUnit tests.",
    "Write a C library for growing a byte buffer safely, with checked size arithmetic and a standalone test harness.",
    "Implement a Swift actor for a batch HTTP client with retry limits, cancellation support, and XCTest cases.",
    "Write a C++17 library to merge sorted streams with duplicate keys and custom comparators. Include unit tests.",
)


def widths(value):
    values = tuple(sorted(int(v) for v in value.split(",")))
    if len(set(values)) != len(values) or not set(values).issubset(WIDTHS):
        raise ValueError("Choose distinct worker counts from 1 through 8")
    return values


def design(workers=WIDTHS):
    for r in range(8):
        for i in ORDER:
            n = 1 + (i + r - 1) % 8
            if n not in workers:
                continue
            ids = [TASK_ORDER[(j + r) % 8] for j in range(n)]
            yield r, n, ids


def check_idle(client):
    info = client.get('/stats')
    if info['active'] or info['running'] or info['paused'] or client.get('/status')['queued']:
        raise RuntimeError('Unrelated traffic, benchmark stopped')
    return info


def messages(question, language=None):
    if language is None:
        return [dict(role="user", content=question)]
    # Seed only the opening fence. Otherwise the model may choose an
    # editor tool and stop before generating the fixed output budget.
    return [dict(role="user", content=question + " Answer directly with the full code and tests. No tools."),
            dict(role="assistant", content="```" + language + "\n", prefix=True)]


def trial(client, pool, marker, limit, r, n, ids, last, tasks=TASKS):
    before = check_idle(client)
    if last is not None and before['tokens_total'] != last:
        raise RuntimeError('Unrelated traffic between batches')
    gate = threading.Barrier(n)
    first = threading.Event()

    def task(i):
        question = f'[{marker} {r} {n} {i}]\n' + tasks[i]
        language = LANGUAGES[i] if tasks is CODE_TASKS else None
        body = dict(messages=messages(question, language), seed=i+1,
                    reasoning_effort='none', temperature=0, max_tokens=limit)
        gate.wait(8)
        row = stream(client.base, body, first)
        if row['predicted_n'] != limit or row['cache_n'] != 0 or row['finish'] != 'length':
            raise RuntimeError(f"Round {r+1}, width {n}, task {i}: {row['predicted_n']}/{limit} tokens, "
                               f"{row['cache_n']} cached, finish {row['finish']}")
        row.pop('sha', None)
        return dict(task=i, **row)

    rows = list(pool.map(task, ids))
    after = check_idle(client)
    count = sum(row['predicted_n'] for row in rows)
    if count != after['tokens_total'] - before['tokens_total']:
        raise RuntimeError('Unrelated traffic during the batch')
    origin = min(row['start'] for row in rows)
    for row in rows:
        for k in ('start', 'first', 'stop'):
            row[k] -= origin
    elapsed = max(row['stop'] for row in rows)
    visible = max(row['first'] for row in rows)
    if visible >= min(row['stop'] for row in rows):
        raise RuntimeError('The streams did not overlap')
    metrics = dict(round=r+1, workers=n, elapsed=elapsed, all_started_s=visible,
                   throughput=count/elapsed, completion_tokens=count, requests=rows,
                   decode_batches=after['decode_batches']-before['decode_batches'])
    return metrics, after['tokens_total']


def summary(runs, workers=WIDTHS):
    if not workers or len(runs) != 8 * len(workers):
        raise ValueError('Incomplete worker benchmark')
    result = {}
    for n in workers:
        batches = [b for b in runs if b['workers'] == n]
        rows = [r for b in batches for r in b['requests']]
        if len(batches) != 8 or sorted(r['task'] for r in rows) != sorted(list(range(8)) * n):
            raise ValueError('Unbalanced task distribution')
        # Keep the rates unrounded until printing the comparison table.
        times = [b['elapsed'] for b in batches]
        counts = [sum(r['predicted_n'] for r in b['requests']) for b in batches]
        if counts != [b['completion_tokens'] for b in batches] or min(counts) < 1 or min(times) <= 0:
            raise ValueError('Incorrect completion token accounting or elapsed time')
        tps = [count / t for count, t in zip(counts, times)]
        latency = sorted(r['ttft'] for r in rows)
        result[n] = dict(median_tps=median(tps), combined_tps=sum(counts) / sum(times),
                         decode=median(r['predicted_per_second'] for r in rows),
                         first_s=median(latency), first_p95_s=latency[ceil(.95 * len(latency)) - 1])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8083')
    parser.add_argument('--marker', required=True)
    parser.add_argument('--settings', required=True)
    parser.add_argument('--workers', type=widths, default=WIDTHS,
                        help="Comma-separated active client counts (default 1 through 8)")
    parser.add_argument('--limit', type=int, default=192)
    parser.add_argument('--workload', choices=('mixed', 'code'), default='mixed')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    client = Client(args.base)
    health, props = client.get('/health'), client.get('/props')
    if health['status'] != 'ok' or props['total_slots'] < max(args.workers) or args.limit < 1:
        raise SystemExit('Needs an idle server with at least one slot per active worker and a positive output cap')
    tasks = CODE_TASKS if args.workload == 'code' else TASKS
    data = dict(settings=args.settings, workload=args.workload, health=health, props=props, marker=args.marker,
                limit=args.limit, workers=args.workers, platform=platform.platform(), start=time.time(), runs=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as out, ThreadPoolExecutor(8) as pool:
        last = None
        for r, n, ids in design(args.workers):
            stats, last = trial(client, pool, args.marker, args.limit, r, n, ids, last, tasks)
            data['runs'].append(stats)
            out.seek(0)
            json.dump(data, out, allow_nan=False)
            out.truncate()
            out.flush()
            print(r+1, n, round(stats['throughput'], 2), flush=True)
    print('Workers   Median tok/s   Combined tok/s   Decode per worker   First p50 (s)   First p95 (s)')
    for n, s in summary(data['runs'], args.workers).items():
        print(f"{n:7d} {s['median_tps']:14.2f} {s['combined_tps']:16.2f} "
              f"{s['decode']:19.2f} {s['first_s']:15.3f} {s['first_p95_s']:15.3f}")


if __name__ == '__main__':
    main()
