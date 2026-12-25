"""Exercise KV growth under pressure.

Run on a NemoChonk or DeepSeek test server with --parallel 8 --ctx 8192 --kv-budget 36864.
Every request starts on one page. During the second half of a reply only
one stream at a time has room for a second page. All eight must finish.
"""
from concurrent.futures import ThreadPoolExecutor, wait
import sys
import threading
import time

from bench import Client, records
from pages_test import bytes_per_page


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    props, before = client.get('/props'), client.get('/stats')
    assert props['total_slots'] == 8 and props['default_generation_settings']['n_ctx'] == 8192
    assert before['kv_capacity_tokens'] == 9 * 4096 and not before['active']
    capacity_bytes = 9 * bytes_per_page(client.get('/health')['arch'])
    barrier = threading.Barrier(8)
    base = str(time.monotonic_ns()) + '\n' + records(250)
    limit = 768

    def request(i):
        question = base + f'\nFor agent {i}, copy all 250 records exactly in the same order. Only output the records.'
        body = dict(messages=[dict(role='user', content=question)], max_tokens=limit,
                    seed=i+1, priority=i, reasoning_effort='none', temperature=0)
        barrier.wait(15)
        result = client.stream(body)
        assert not result['error'], result['error']
        assert result['usage']['completion_tokens'] == limit, (i, result['usage'])
        assert result['usage']['prompt_tokens'] < 3700
        assert result['usage']['prompt_tokens'] + limit > 4096
        return result['usage']['completion_tokens']

    high, blocked = 0, 0
    with ThreadPoolExecutor(8) as pool:
        futures = [pool.submit(request, i) for i in range(8)]
        while wait(futures, timeout=.04).not_done:
            state = client.get('/stats')
            assert state['kv_reserved_tokens'] <= before['kv_capacity_tokens']
            assert state['kv_bytes'] <= capacity_bytes, state
            high = max(high, state['running'])
            blocked = max(blocked, state['kv_blocked'])
        assert sum(f.result() for f in futures) == 8 * limit
    assert high == 8 and blocked > 0, (high, blocked)
    after = client.get('/stats')
    assert after['tokens_total'] - before['tokens_total'] == 8 * limit
    assert not any(after[k] for k in ('running', 'active', 'kv_reserved_tokens', 'kv_blocked'))
    print(f'PASS all {high} streams crossed a page boundary. Up to {blocked} waited for space.')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
