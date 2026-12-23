"""Summarize synthetic benchmark runs without including individual responses.

Run bench_load.py and bench_agents.py in sequence on the same configuration.
Optionally pass results.json from bench.py, or its parent run directory.
All times in the report are seconds. The wall rate for a group includes
time spent waiting for admission, reading the input and finishing streams.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def distribution(values):
    samples = sorted(values)
    if not samples or not all(math.isfinite(x) and x >= 0 for x in samples):
        raise ValueError("Missing or invalid timing samples")
    return dict(n=len(samples), median=round(median(samples), 5),
                p95=round(samples[math.ceil(.95 * len(samples)) - 1], 5),
                maximum=round(samples[-1], 5))


def rates(rows):
    counts, times, throughput = [], [], []
    for row in rows:
        count = sum(r['predicted_n'] for r in row['requests'])
        if count <= 0 or count != row.get('completion_tokens', row.get('tokens_total')):
            raise ValueError("Incorrect completion token accounting")
        counts.append(count)
        times.append(row['elapsed'])
        throughput.append(round(count / row['elapsed'], 3))
    return dict(completion_tokens=counts, wall_s=[round(t, 5) for t in times],
                tokens_per_second=throughput, median_tps=median(throughput),
                combined_tps=round(sum(counts) / sum(times), 3))


def closed_loop(data):
    rows = data['runs']
    if not rows or any(len(row['requests']) != data['jobs'] + 3 for row in rows):
        raise ValueError("Incomplete closed-loop benchmark")
    tasks = [r for row in rows for r in row['requests']]
    workers = [r for r in tasks if r['priority'] == 0]
    urgent = [r for r in tasks if r['priority'] > 0]
    return dict(workers=data['workers'], jobs_per_round=data['jobs'], limit=data['limit'],
                **rates(rows), worker_ttft_s=distribution(r['ttft'] for r in workers),
                worker_worst_gap_s=distribution(r['gap_max'] for r in workers),
                foreground_ttft_s=distribution(r['ttft'] for r in urgent),
                foreground_total_s=distribution(r['stop'] - r['start'] for r in urgent),
                preemptions=sum(row['preemptions'] for row in rows),
                cached_tokens=sum(row['cached_tokens'] for row in rows))


def cases(data):
    groups = defaultdict(list)
    for row in data['runs']:
        groups[row['scenario']].append(row)
    if not groups or len({len(v) for v in groups.values()}) != 1:
        raise ValueError("Incomplete agent benchmark")
    summary = {}
    for case, rows in groups.items():
        requests = [r for row in rows for r in row['requests']]
        entry = dict(**rates(rows), ttft_s=distribution(r['ttft'] for r in requests),
                     last_to_start_s=distribution(row['both_started'] for row in rows),
                     longest_gap_s=distribution(max(r['gap_max'] for r in row['requests']) for row in rows),
                     cached_tokens=sum(r['cache_n'] for r in requests),
                     drafts=sum(r['draft_n'] for r in requests),
                     accepted=sum(r['draft_n_accepted'] for r in requests))
        if case in ('late', 'stagger', 'mixed', 'join', 'join_shared'):
            entry['later_ttft_s'] = distribution(r['ttft'] for row in rows for r in row['requests'][1:])
            entry['original_gap_s'] = distribution(row['requests'][0]['gap_max'] for row in rows)
        summary[case] = entry
    return summary


def summarize(agents, workload, standard):
    data = load(agents)
    result = dict(settings=data['settings'], model=data['health']['model'],
                  context=data['health']['max_ctx'], slots=data['props']['total_slots'],
                  limit=data['limit'], scenarios=cases(data))
    if workload:
        other = load(workload)
        if other['settings'] != data['settings'] or other['props'] != data['props']:
            raise ValueError("The two benchmarks used different configurations")
        result['load'] = closed_loop(other)
    if standard:
        run = load(standard / 'results.json' if standard.is_dir() else standard)
        if run['run']['status'] != 'complete' or any(r['status'] == 'failed' for r in run['requests']):
            raise ValueError("Incomplete standard benchmark")
        if run['model']['context_tokens'] != result['context'] or run['software']['server']['model'] != result['model']:
            raise ValueError("The standard benchmark used a different model or context")
        result['standard'] = dict(id=run['run']['id'], protocol=run['protocol']['id'],
                                  quality=run['quality'], summaries=run['summaries'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--agents', type=Path, required=True)
    parser.add_argument('--load', type=Path)
    parser.add_argument('--standard', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.agents, args.load, args.standard)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f"{summary['slots']} slots, {len(summary['scenarios'])} scenarios in {args.out}")


if __name__ == '__main__':
    main()
