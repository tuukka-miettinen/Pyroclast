"""Run a closed-loop multi-agent load with a higher-priority foreground chat.

Start with an idle Pyroclast server. Workers submit another task as soon as
their previous stream finishes. The main agent asks for a short response at
three progress milestones, regardless of how quickly this build runs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import platform
import threading
import time

from bench import Client, records
from bench_agents import TASKS, stream


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(values) * fraction) - 1)]


def workload(client, marker, workers, jobs, limit):
    before = client.get('/stats')
    if before['active'] or client.get('/status')['queued']:
        raise RuntimeError('This test needs an idle server')

    first = threading.Event()
    started = threading.Barrier(workers)
    milestones = {jobs // 3: threading.Event(), 2 * jobs // 3: threading.Event()}
    counter = 0
    lock = threading.Lock()
    prefix = dict(role='system', content=f'Project {marker}. Answer the user directly. '
                  'Use these records when relevant.\n' + records(96))

    def submit(question, priority, cap, seed):
        body = dict(messages=[prefix, dict(role='user', content=question)],
                    priority=priority, max_tokens=cap, reasoning_effort='none',
                    temperature=0, seed=seed)
        result = stream(client.base, body, first)
        if not 0 < result['predicted_n'] <= cap:
            raise RuntimeError('Unexpected completion length')
        return dict(priority=priority, limit=cap, task=seed, **result)

    def worker(i):
        nonlocal counter
        rows = []
        started.wait(20)
        for j in range(i, jobs, workers):
            cap = limit * (4 + (j * 5 % 7)) // 8
            rows.append(submit(f'Task {j}. ' + TASKS[j % len(TASKS)], 0, cap, j + 1))
            with lock:
                counter += 1
                if counter in milestones:
                    milestones[counter].set()
        return rows

    with ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(worker, i) for i in range(workers)]
        urgent = []
        for i, trigger in enumerate([first, *milestones.values()]):
            if not trigger.wait(300):
                for f in futures:
                    if f.done():
                        f.result()
                raise RuntimeError('Timed out waiting for workers')
            urgent.append(submit(f'Question {i}. List ten types of fruit.', 50, 16, jobs + 1 + i))
        background = [row for future in futures for row in future.result()]

    after = client.get('/stats')
    rows = background + urgent
    count = sum(r['predicted_n'] for r in rows)
    if after['tokens_total'] - before['tokens_total'] != count:
        raise RuntimeError('Unrelated traffic detected. Discarding trial.')
    origin = min(r['start'] for r in rows)
    for r in rows:
        for key in ('start', 'stop', 'first'):
            r[key] -= origin
    elapsed = max(r['stop'] for r in rows)
    startup = [r['ttft'] for r in background]
    metrics = dict(
        elapsed=elapsed,
        completion_tokens=count,
        throughput=count / elapsed,
        worker_ttft_p50=percentile(startup, .5),
        worker_ttft_p95=percentile(startup, .95),
        worker_gap_p95=percentile([r['gap_max'] for r in background], .95),
        urgent_ttft_p50=percentile([r['ttft'] for r in urgent], .5),
        urgent_ttft_max=max(r['ttft'] for r in urgent),
        urgent_complete_max=max(r['stop'] - r['start'] for r in urgent),
        preemptions=after.get('preemptions', 0) - before.get('preemptions', 0),
        cached_tokens=sum(r['cache_n'] for r in rows),
    )
    return dict(marker=marker, requests=rows, **metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8083')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--jobs', type=int, default=24)
    parser.add_argument('--limit', type=int, default=128)
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--marker', required=True)
    parser.add_argument('--settings', required=True, help='Machine and service settings')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.workers <= 32 and args.jobs >= max(3, args.workers)
            and args.limit >= 8 and args.rounds >= 1):
        parser.error('Invalid job count, worker count, limit or number of rounds')
    client = Client(args.base)
    data = dict(settings=args.settings, health=client.get('/health'), props=client.get('/props'),
                platform=platform.platform(), start=time.time(), workers=args.workers,
                jobs=args.jobs, limit=args.limit, runs=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out:
        for rep in range(1, args.rounds + 1):
            run = workload(client, f'{args.marker} {rep}', args.workers, args.jobs, args.limit)
            data['runs'].append(run)
            out.seek(0)
            json.dump(data, out, indent=2)
            out.truncate()
            out.flush()
            print(f"{rep} {run['throughput']:.1f} tok/s, worker TTFT p95 {run['worker_ttft_p95']:.3f}s, "
                  f"urgent TTFT median {run['urgent_ttft_p50']:.3f}s, "
                  f"worst {run['urgent_ttft_max']:.3f}s, {run['preemptions']} preemptions", flush=True)


if __name__ == '__main__':
    main()
