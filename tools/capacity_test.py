"""Check KV admission and cancellation on a running multi-slot server.

Run only on an idle server with at least 1 GiB of parking space. The long answers are disconnected as soon as the
reservations have been observed. No full-size contexts are materialized.
"""
import http.client
import json
import sys
import time
from bench import Client


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    props = client.get('/props')
    ctx = props['default_generation_settings']['n_ctx']
    slots = props['total_slots']
    stats = client.get('/stats')
    budget = stats['kv_capacity_tokens']
    assert slots > 1 and not stats['active']
    assert budget >= ctx
    # The longest possible output is charged once. Each other short
    # input needs only one page until it approaches a boundary.
    reservation = (ctx + 4095) // 4096 * 4096
    expected = min(slots, 1 + (budget - reservation) // 4096)
    needed = reservation + (expected - 1) * 4096
    connections = []

    def wait_for(predicate):
        until = time.monotonic() + 30
        while time.monotonic() < until:
            stats = client.get('/stats')
            assert stats['kv_reserved_tokens'] <= budget
            if predicate(stats):
                return stats
            time.sleep(.025)
        raise AssertionError(stats)

    try:
        # Exercise both explicit maximum and omitted output limits.
        # At least one request must wait, even with ample memory.
        for i in range(slots + 1):
            body = dict(messages=[dict(role='user', content=f'Count from {781+i} to 100000 in order. Only numbers.')],
                        temperature=0, seed=2, reasoning_effort='none', max_tokens=ctx, stream=True)
            if i % 2: del body['max_tokens']
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
            connections.append(conn)
            conn.request('POST', '/v1/chat/completions', json.dumps(body).encode(), {'Content-Type':'application/json'})
        stats = wait_for(lambda s: s['decoding'] == expected and s['active'] == slots + 1
                         and s['kv_reserved_tokens'] == needed)
        assert stats['running'] == expected
        assert client.get('/status')['queued'] == slots + 1 - expected
        print(f"PASS {expected} contexts admitted, {slots+1-expected} waiting, "
              f"{stats['kv_reserved_tokens']}/{budget} tokens reserved")
        before = stats['tokens_total']
        urgent = client.stream(dict(messages=[dict(role='user', content='Output only 6391.')],
                                    temperature=0, max_tokens=8, reasoning_effort='none', priority=60))
        assert '6391' in urgent['text'], urgent
        assert client.get('/stats')['tokens_total'] > before
        print('PASS urgent request during reservation pressure')
    finally:
        for conn in connections:
            conn.close()
    wait_for(lambda s: not (s['active'] or s['running'] or s['paused'] or s['kv_reserved_tokens'] or s['kv_blocked']))
    print('PASS all reservations released after disconnect')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv)>1 else 8083)
