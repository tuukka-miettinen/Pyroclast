"""Check numbered-file copying and slot reuse on one idle NemoChonk endpoint.

Run once with MTP and once with --draft off to isolate lookup proposals.
"""
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time

from bench import Client


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    slots = client.get('/props')['total_slots']
    width = max(n for n in (1, 2, 4) if n <= slots)
    assert client.get('/health')['arch'] == 'nemochonk'
    assert not client.get('/stats')['active']
    keys = ('AMBER', 'COBALT', 'TOPAZ', 'VIOLET', 'TEAL', 'ONYX', 'CORAL', 'PEARL')
    marker = str(time.monotonic_ns())
    barrier = threading.Barrier(width)
    total = 0

    def copy(i):
        key = keys[i]
        lines = [f'{key}_value_{j} = {1000 * (i+1) + j}' for j in range(12)]
        numbered = '\n'.join(f'{j+1:04d}| {line}' for j, line in enumerate(lines))
        text = (f'File {marker} in a numbered editor. Copy its contents exactly. '
                'Remove the line numbers and the | separator. '
                'Return only the 12 lines, without explanation or Markdown.\n\n' + numbered)
        body = dict(messages=[dict(role='user', content=text)], seed=1, temperature=0,
                    reasoning_effort='none', max_tokens=192)
        barrier.wait(15)
        result = client.stream(body)
        assert not result['error'] and result['finish'] == 'stop', i
        actual = result['text'].strip().splitlines()
        if actual and actual[0].startswith('```') and actual[-1] == '```':
            actual = actual[1:-1]
        assert actual == lines, (i, len(actual))
        return result['timings']['draft_n_accepted']

    with ThreadPoolExecutor(width) as pool:
        for i in range(0, len(keys), width):
            total += sum(pool.map(copy, range(i, i + width)))
    assert not client.get('/stats')['active']
    assert total > 0
    print(f'PASS numbered files, {width} simultaneous streams, {total} accepted guesses')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
