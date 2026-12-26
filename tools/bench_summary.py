"""Summarize synthetic benchmark runs without including individual responses.

Run bench_agents.py on an idle server. Optionally add bench_load.py,
bench_coder.py and results.json from bench.py on the same configuration.
All times in the report are seconds. The wall rate for a group includes
time spent waiting for admission, reading the input and finishing streams.
"""
import argparse
from collections import Counter, defaultdict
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


def coding(data):
    """Count each concurrent group once, even though all its streams record its wall time."""
    if not data.get('complete') or data['extra_generated_tokens'] != 0:
        raise ValueError("Incomplete coding benchmark or unrelated traffic")
    rounds = data['rounds']
    if rounds < 1:
        raise ValueError("Missing coding rounds")
    cases, groups = defaultdict(list), defaultdict(list)
    widths = {'pair': 2, 'quad': 4}
    elapsed, tokens = [0.0] * rounds, [0] * rounds
    counts = [Counter() for _ in range(rounds)]
    for r in data['requests']:
        i, name = r['round'] - 1, r['case']
        if not 0 <= i < rounds or (r['output_tokens'] or 0) <= 0:
            raise ValueError("Invalid round or missing completion tokens")
        if (name in widths) != ('batch_s' in r):
            raise ValueError(f"Unexpected or missing batch timing for {name}")
        seconds = r.get('batch_s', r['wall_s'])
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"Invalid elapsed time for {name}")
        counts[i][name] += 1
        cases[name].append(r)
        tokens[i] += r['output_tokens']
        if 'batch_s' in r:
            groups[i, name].append(r)
        else:
            elapsed[i] += r['wall_s']
    if not cases or any(counter != counts[0] for counter in counts):
        raise ValueError("Missing coding requests")
    for (i, name), rows in groups.items():
        if len(rows) != widths[name] or len({r['batch_s'] for r in rows}) != 1:
            raise ValueError(f"Incomplete or inconsistent {name} timing")
        elapsed[i] += rows[0]['batch_s']
    summary = {}
    for name, rows in cases.items():
        entry = dict(requests=len(rows), passed=sum(r['valid'] for r in rows),
                     cached_tokens=sum(r['cached_tokens'] for r in rows),
                     drafts=sum(r['draft'] or 0 for r in rows), accepted=sum(r['accepted'] or 0 for r in rows))
        for key in ('prompt_s', 'ttft_s', 'decode_tps', 'wall_s'):
            samples = [r[key] for r in rows if r[key] is not None]
            if samples:
                entry[key] = distribution(samples)
        batches = [g for (_, case), g in groups.items() if case == name]
        if batches:
            entry['batch_s'] = distribution(g[0]['batch_s'] for g in batches)
            entry['batch_tps'] = distribution(sum(r['output_tokens'] for r in g) / g[0]['batch_s'] for g in batches)
        summary[name] = entry
    return dict(rounds=rounds, requests=len(data['requests']), passed=sum(r['valid'] for r in data['requests']),
                completion_tokens=tokens, wall_s=[round(t, 5) for t in elapsed],
                median_wall_s=round(median(elapsed), 5), cases=summary)


def summarize(agents, workload, standard, coder=None):
    data = load(agents)
    result = dict(settings=data['settings'], model=data['health']['model'],
                  context=data['health']['max_ctx'], slots=data['props']['total_slots'],
                  limit=data['limit'], scenarios=cases(data))
    if workload:
        other = load(workload)
        if other['settings'] != data['settings'] or other['props'] != data['props']:
            raise ValueError("The two benchmarks used different configurations")
        result['load'] = closed_loop(other)
    if coder:
        other = load(coder)
        if (other['settings'] != data['settings'] or other['context'] != result['context']
                or other['version'] != data['health']['version']):
            raise ValueError("The coding benchmark used a different configuration")
        result['coding'] = coding(other)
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
    parser.add_argument('--coder', type=Path)
    parser.add_argument('--standard', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    summary = summarize(args.agents, args.load, args.standard, args.coder)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    print(f"{summary['slots']} slots, {len(summary['scenarios'])} scenarios in {args.out}")


if __name__ == '__main__':
    main()
