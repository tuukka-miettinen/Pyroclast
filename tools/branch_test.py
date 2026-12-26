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


def tool_branches(port):
    """Revising the last question must keep the file and use the new question."""
    from bench_coder import assistant, result, source

    client = Client(f'http://127.0.0.1:{port}')
    if client.get('/health')['arch'] != 'nemochonk':
        return
    header = dict(role='system', content=f'Archive {time.monotonic_ns()}. Respond with just the requested number.')
    history = [header, dict(role='user', content='Review sensors.py.'),
               assistant('read', {'path': 'sensors.py'}, 1), result(source(73), 1),
               dict(role='assistant', content='Reviewed.')]
    hits = []
    for i in [17, 26, 53, 8]:
        msg = dict(role='user', content=f'What is the default value of limit in record_{i:03d}? Reply with only the number.')
        r = client.stream(dict(messages=history+[msg], max_tokens=16, seed=71, temperature=0, reasoning_effort='none'))
        assert not r['error'] and r['finish'] == 'stop', r['error']
        assert r['text'].strip() == str(1729 + 19*i), (i, r['text'])
        hits.append(r['timings']['cache_n'])
        if len(hits) > 1:
            assert hits[-1] >= 4096 and r['timings']['prompt_n'] <= 48, r['timings']
    print(f'PASS revised instructions after tool result, reused {hits}')


if __name__ == '__main__':
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8083
    verify(port)
    tool_branches(port)
