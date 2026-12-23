"""Check nested prefix forks on an eight-slot test server with 16 checkpoints and --tail-checkpoint on."""
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time

from bench import Client, records


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    assert client.get('/props')['total_slots'] == 8
    assert not client.get('/stats')['active']
    marker = str(time.monotonic_ns())
    root = f'Archive {marker}\n' + records(309)
    keys = ('ORANGE', 'CHERRY', 'COBALT', 'AMBER', 'GREEN', 'VIOLET', 'LEMON', 'BLUE')
    barrier = threading.Barrier(len(keys))

    def ask(i, wave):
        key = keys[(i + wave) % len(keys)]
        text = root
        if wave == 0:
            text += f'Region {i//4}\n' + records(75) + f'Group {i//2}\n' + records(69)
        elif wave == 1:
            text += f'Edited region {i}\n'
        else:
            text += f'New segment {i % 2}\n' + records(120)
        text += f'\nMy unique label is {key}. Reply with only my unique label.'
        body = dict(messages=[dict(role='user', content=text)], temperature=0,
                    reasoning_effort='none', max_tokens=16, seed=i+1)
        barrier.wait(15)
        result = client.stream(body)
        assert result['text'].strip() == key, (i, wave, result['text'], result['error'])
        return result['timings']['cache_n']

    with ThreadPoolExecutor(8) as pool:
        for wave in range(3):
            hits = list(pool.map(lambda i: ask(i, wave), range(8)))
            if wave:
                assert min(hits) >= 4096, hits
            else:
                assert sum(h >= 4096 for h in hits) >= 7, hits
            print(f'PASS branch wave {wave+1}, reused {hits}')
    assert not client.get('/stats')['active']


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
