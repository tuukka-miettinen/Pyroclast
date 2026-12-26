"""Keep individual requests isolated when a packed prefill is interrupted.

Use an idle server with at least four slots, --chunk 16384, a 32K or
larger context and at least 1 GiB of RAM parking space.
"""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import sys
import threading
import time

from bench import Client, PROMPT4K, PROMPT16K, records


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    assert client.get('/props')['total_slots'] >= 4
    marker = str(time.monotonic_ns())
    keys = ('COBALT', 'AMBER', 'PURPLE')

    def body(text, priority=0, cap=24):
        return dict(messages=[dict(role='user', content=text)], seed=21, temperature=0,
                    priority=priority, reasoning_effort='none', max_tokens=cap)

    def await_stats(predicate):
        deadline = time.monotonic() + 40
        while True:
            stats = client.get('/stats')
            if predicate(stats):
                return stats
            assert time.monotonic() < deadline, stats
            time.sleep(.015)

    for trial, dropped in enumerate(((), (1,), (0, 2))):
        before = await_stats(lambda s: not (s['active'] or s['running']))
        barrier = threading.Barrier(3)
        requests = []
        for i, key in enumerate(keys):
            data = records(PROMPT4K - i * 19, {.79: 'agent_color = ' + key})
            text = f'Archive {marker}-{trial}-{i}\n{data}\nWhat is agent_color? Return only its value.'
            requests.append(body(text))

        def submit(i):
            barrier.wait(15)
            if i not in dropped:
                return client.stream(requests[i])
            connection = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
            raw = json.dumps(dict(requests[i], stream=True)).encode()
            connection.request('POST', '/v1/chat/completions', raw, {'Content-Type': 'application/json'})
            return connection

        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(submit, i) for i in range(3)]
            await_stats(lambda s: s['running'] == 3)
            time.sleep(.45)
            # A large priority prompt also exercises eviction of the old
            # scratch after some of its original members have disconnected.
            if trial == 1:
                b = body(f'Priority {marker}\n' + records(PROMPT16K, {.65:'urgent_code = SKY-334'})
                         + '\nReturn only urgent_code.', 80)
                expected = 'SKY-334'
            else:
                b = body('Output only 7319.', 80, 10)
                expected = '7319'
            urgent = pool.submit(client.stream, b)
            await_stats(lambda s: s['prompt_yields'] > before['prompt_yields'])
            for i in dropped:
                jobs[i].result().close()
            answer = urgent.result()
            assert expected in answer['text'], (trial, answer['text'])
            for i, job in enumerate(jobs):
                if i not in dropped:
                    result = job.result()
                    assert not result['error'] and keys[i] in result['text'], (trial, i, result['text'])
        after = await_stats(lambda s: not (s['active'] or s['running'] or s['paused']))
        if trial == 1:
            assert after['prompt_spills'] > before['prompt_spills']
        print(f"PASS retained {3-len(dropped)} readers, foreground TTFT {answer['ttft_s']:.3f}s")

    # This time the readers share nearly the entire document. Interrupt
    # the common prefix once and reuse the exact checkpoint on both peers.
    before = await_stats(lambda s: not s['active'])
    data = records(PROMPT16K, {.55:'shared_code = PINK-419'})
    barrier = threading.Barrier(3)

    def shared(i):
        b = body(f'Shared {marker}\n{data}\nReport {i}. Return only shared_code.')
        barrier.wait(15)
        return client.stream(b)

    with ThreadPoolExecutor(3) as pool:
        jobs = [pool.submit(shared, i) for i in range(3)]
        await_stats(lambda s: s['running'] == 3)
        time.sleep(.5)
        answer = client.stream(body('Output only 8731.', 80, 10))
        assert '8731' in answer['text']
        results = [job.result() for job in jobs]
    assert all('PINK-419' in r['text'] for r in results)
    assert sum(r['timings']['cache_n'] for r in results) > 28000
    after = await_stats(lambda s: not (s['active'] or s['running'] or s['paused']))
    assert after['prompt_yields'] > before['prompt_yields']
    print('PASS resumed a common prefix and shared both copies')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
