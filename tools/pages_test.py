"""Exercise multi-page shared prefixes, copy-on-write and parking.

Use an idle NemoChonk server with several slots and the default parking budget.
"""
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time
from bench import Client, records


def prompt(tag, code, prefix, branch):
    suffix = f'\n{branch} The verification code is {code}. Output only the verification code, nothing else.'
    return dict(messages=[dict(role='user', content=tag+'\n'+prefix+suffix)],
                temperature=0, reasoning_effort='none', seed=1, max_tokens=20)


def verify(client):
    slots = client.get('/props')['total_slots']
    assert 2 <= slots <= 8 and not client.get('/stats')['active']
    keys = ['ORANGE', 'CHERRY', 'COBALT', 'AMBER', 'GREEN', 'VIOLET', 'LEMON', 'BLUE'][:slots]
    marker = str(time.monotonic_ns())
    barrier = threading.Barrier(slots)

    def run(body):
        barrier.wait(15)
        result = client.stream(body)
        assert result['text'], result['error']
        return result['text'], result['timings']['cache_n'], result['usage']['prompt_tokens']

    base = records(660)
    # Pairs share a longer suffix than the whole group. Check that the
    # shortest substantial branch wins, regardless of which agent leads.
    branches = ('Inspect the data now.', 'Inspect the data now.',
                'Read the records carefully.', 'Read and review the data.')
    common = [prompt('Red '+marker, k, base, branches[i % 4]) for i,k in enumerate(keys)]
    separate = [prompt(f'Blue {k} {marker}', k, records(90 + i*760//(slots-1)), 'Check the following.')
                for i,k in enumerate(keys)]
    with ThreadPoolExecutor(slots) as pool:
        for i, jobs in enumerate([common, separate, common[::-1]]):
            results = list(pool.map(run, jobs))
            stats = client.get('/stats')
            for (answer, _, _), key in zip(results, keys[::-1] if i == 2 else keys):
                assert key in answer, (answer, key)
            cached = sum(n for _,n,_ in results)
            print(f"pass {i+1}, {cached} cached tokens, {stats['kv_bytes']} allocated bytes, "
                  f"{stats['kv_saved_bytes']} shared bytes")
            if i != 1:
                assert stats['kv_saved_bytes'] >= (slots-1) * 2 * 4096 * 8 * 1280
                # A different agent can lead at each chunk boundary.
                measured = sum(total-hit for _, hit, total in results)
                assert measured <= max(total for _,_,total in results) + 64 * slots, results
    print('PASS long shared prefix, private tails, page movement and restoration')


if __name__ == '__main__':
    port = sys.argv[1] if len(sys.argv) > 1 else '8083'
    verify(Client(f'http://127.0.0.1:{port}'))
