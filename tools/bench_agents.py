"""Paired and mixed latency benchmarks for one already-running server.

Run from the fork root. Fresh markers within each run allow exact replay
against another build after restart. Never start a second server.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import threading
import time
import urllib.request

from bench import Client, PROMPT4K, PROMPT16K, records

TASKS = (
    "Write a detailed engineering tutorial on hash table collision resolution with worked examples and Python implementations. Cover at least eight sections with 150 words each.",
    "Write a detailed engineering tutorial on priority queue scheduling with worked examples and Python implementations. Cover at least eight sections with 150 words each.",
    "Explain LRU caching with Python examples and include a walk-through of an entire test run. Produce a complete chapter of 2000 words.",
    "Write a full chapter on B-trees for a database textbook with examples, code and tests. Include at least 2000 words.",
    "Write a long guide to watercolor techniques, supplies and exercises, in at least 12 chapters.",
    "Write a week-long itinerary through Finland with a full paragraph each for breakfast, lunch, dinner, and two excursions each day.",
    "Explain how to build a realistic flight simulator in Rust. Write a whole chapter with code and tests.",
    "Describe the history of the telescope and its most important discoveries. Give at least twenty detailed examples.",
)
CASES = ('solo', 'short', 'sample', 'long', 'separate', 'shared', 'mixed', 'late', 'priority', 'four', 'copy', 'eight', 'stagger', 'fanout', 'join', 'join_shared')
def bodies(scenario, marker, limit):
    def make(i, rows=0, common=False, temp=0, priority=0, cap=limit):
        prefix = f"[{marker} {'shared' if common else str(i)}]\n"
        text = prefix + (records(rows) if rows else '') + '\n' + TASKS[i]
        return dict(messages=[dict(role='user', content=text)], seed=1+i, temperature=temp,
                    reasoning_effort='none', max_tokens=cap, priority=priority)
    if scenario == 'solo': return [make(0)]
    if scenario == 'long': return [make(0, PROMPT16K, cap=48)]
    if scenario == 'eight': return [make(i) for i in range(8)]
    if scenario == 'fanout': return [make(i, PROMPT4K, True, cap=64) for i in range(4)]
    if scenario == 'four': return [make(i) for i in range(4)]
    if scenario == 'sample': return [make(i, temp=0.7) for i in range(2)]
    if scenario in ('join', 'join_shared'):
        return [make(0, cap=limit*2)] + [make(i, PROMPT4K, scenario=='join_shared', cap=64) for i in range(1,4)]
    if scenario == 'mixed': return [make(0, cap=limit*2), make(1, PROMPT4K, cap=64)]
    if scenario in ('late', 'stagger'): return [make(0, PROMPT16K, cap=48), make(1, cap=24, priority=10)]
    if scenario == 'priority': return [make(0, priority=10), make(1)]
    if scenario == 'copy':
        inputs = [make(i) for i in range(2)]
        for i, body in enumerate(inputs):
            body['messages'][0]['content'] = f'[{marker} {i}]\n' + records(42) + '\nReproduce all the records above exactly. Output the records only.'
        return inputs
    return [make(i, PROMPT4K if scenario in ('separate', 'shared') else 0, scenario=='shared') for i in range(2)]

def stream(base, body, first):
    request = urllib.request.Request(base + '/v1/chat/completions',
        json.dumps(dict(body, stream=True, stream_options={'include_usage': True})).encode(),
        {'Content-Type':'application/json'})
    times, chunks, timing, finish, usage = [], [], None, None, None
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=300) as resp:
        for line in resp:
            if not line.startswith(b'data: '): continue
            if line.strip() == b'data: [DONE]': break
            event = json.loads(line[6:])
            timing = event.get('timings') or timing
            usage = event.get('usage') or usage
            for choice in event['choices']:
                delta = choice.get('delta', {})
                word = delta.get('content') or delta.get('reasoning_content')
                if word:
                    times.append(time.monotonic())
                    chunks.append(word)
                    first.set()
                finish = choice.get('finish_reason') or finish
    stop = time.monotonic()
    assert times and timing and usage and finish, (timing, usage, finish)
    assert usage['completion_tokens'] == timing['predicted_n']
    assert usage['prompt_tokens'] == timing['prompt_n'] + timing['cache_n']
    gaps = [b-a for a,b in zip(times,times[1:])] or [0]
    return dict(start=start, finish=finish, stop=stop, ttft=times[0]-start, first=times[0],
                gap_max=max(gaps), gap_p95=sorted(gaps)[int(.95*(len(gaps)-1))],
                sha=hashlib.sha256(''.join(chunks).encode()).hexdigest(), **timing)

def test(client, pool, scenario, marker, limit):
    tasks = bodies(scenario, marker, limit)
    before = client.get('/stats')
    if before['active'] or client.get('/status')['queued']:
        raise RuntimeError('Server busy, retry when idle')
    start = threading.Barrier(len(tasks))
    first = threading.Event()
    def submit(arg):
        i,body = arg
        start.wait(10)
        if i and scenario in ('mixed', 'join', 'join_shared'):
            if not first.wait(120): raise RuntimeError('first stream did not start')
            time.sleep(.15)
        if i and scenario == 'late': time.sleep(.25)
        if i and scenario == 'stagger': time.sleep(1.3)
        return stream(client.base, body, first)
    rows = list(pool.map(submit, enumerate(tasks)))
    after = client.get('/stats')
    start_time = min(r['start'] for r in rows)
    for r in rows:
        for key in ('start','stop','first'): r[key] -= start_time
    elapsed = max(r['stop'] for r in rows)
    count = sum(r['predicted_n'] for r in rows)
    diffs = {k: after[k]-before[k] for k in ('prefill_batches','decode_batches','tokens_total')}
    if diffs['tokens_total'] != count:
        raise RuntimeError('Unrelated traffic detected. Discarding trial.')
    return dict(scenario=scenario, marker=marker, requests=rows, elapsed=elapsed,
                throughput=count/elapsed, both_started=max(r['first'] for r in rows), **diffs)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8083')
    parser.add_argument('--cases', default=','.join(CASES))
    parser.add_argument('--rounds', type=int, default=3)
    parser.add_argument('--start', type=int, default=1)
    parser.add_argument('--marker', required=True)
    parser.add_argument('--limit', type=int, default=192)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--settings', required=True, help='Machine and service settings')
    args = parser.parse_args()
    cases = args.cases.split(',')
    if not set(cases) <= set(CASES): parser.error(f'Expected cases from {CASES}')
    client = Client(args.base)
    health, props = client.get('/health'), client.get('/props')
    assert health.get('status')=='ok'
    data = dict(settings=args.settings, health=health, props=props, platform=platform.platform(),
                limit=args.limit, start=time.time(), runs=[])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x') as out, ThreadPoolExecutor(8) as pool:
        for rep in range(args.start, args.start+args.rounds):
            for case in cases:
                row = test(client, pool, case, f'{args.marker} {rep} {case}', args.limit)
                data['runs'].append(row)
                out.seek(0)
                json.dump(data, out, indent=2)
                out.truncate()
                out.flush()
                requests = row['requests']
                gaps = [round(r['gap_max'],3) for r in requests]
                print(f"{rep} {case:<10} {row['throughput']:6.1f} tok/s {row['elapsed']:6.3f}s "
                      f"started {row['both_started']:5.3f}s gaps {gaps} "
                      f"cached {sum(r['cache_n'] for r in requests)} joint {row['decode_batches']}", flush=True)

if __name__ == '__main__': main()
