"""Interrupt a long prompt, then disconnect a separate client during prefill.

Use an idle NemoChonk server with at least two slots and --park 1 or more.
"""
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import sys
import time

from bench import Client, PROMPT16K, records


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8083
client = Client(f'http://127.0.0.1:{port}')


def body(text, **extra):
    return dict(messages=[dict(role='user', content=text)], seed=21,
                temperature=0, reasoning_effort='none', max_tokens=40) | extra


def wait_for(predicate):
    until = time.monotonic() + 30
    while time.monotonic() < until:
        stats = client.get('/stats')
        if predicate(stats):
            return stats
        time.sleep(.025)
    raise AssertionError(stats)


def verify():
    stats = client.get('/stats')
    assert not stats['active'] and client.get('/props')['total_slots'] >= 2
    marker = str(time.monotonic_ns())
    data = records(PROMPT16K, {0.1: 'north = N-124', 0.9: 'south = S-875'})
    question = '\nReturn only a JSON object containing north and south and their values.'
    with ThreadPoolExecutor(2) as pool:
        for i, delay in enumerate((.3, 1.3)):
            prompt = body(f'Job {marker}-{i}\n' + data + question,
                          response_format={'type': 'json_object'})
            task = pool.submit(client.stream, prompt)
            wait_for(lambda s: s['running'] == 1)
            time.sleep(delay)
            urgent = client.stream(body('Output only 7319.', priority=65, max_tokens=12))
            assert '7319' in urgent['text'] and not task.done(), urgent
            result = task.result()
            assert json.loads(result['text']) == {'north':'N-124', 'south':'S-875'}, result
            assert result['usage']['prompt_tokens'] == result['timings']['prompt_n'] + result['timings']['cache_n']
            print(f"PASS urgent job started after {urgent['ttft_s']:.3f}s, resumed retrieval returned both markers")
    current = client.get('/stats')
    assert current['prompt_yields'] >= stats['prompt_yields'] + 2, current
    assert current['prompt_spills'] == stats['prompt_spills'], current
    # Another large prompt needs the same scratch. It must spill the old
    # residuals before touching them, and preserve the original KV layers.
    with ThreadPoolExecutor(2) as pool:
        a = body(f'Job {marker}-A\n' + data + question, response_format={'type': 'json_object'})
        task = pool.submit(client.stream, a)
        wait_for(lambda s: s['running'] == 1)
        time.sleep(.45)
        other = records(PROMPT16K, {.1:'north = P-422', .9:'south = A-558'})
        b = body(f'Job {marker}-B\n' + other + question, priority=60, response_format={'type': 'json_object'})
        reply = client.stream(b)
        assert json.loads(reply['text']) == {'north':'P-422', 'south':'A-558'}, reply
        result = task.result()
        assert json.loads(result['text']) == {'north':'N-124', 'south':'S-875'}, result
        after = client.get('/stats')
        assert after['prompt_yields'] > current['prompt_yields'], after
        assert after['prompt_spills'] > current['prompt_spills'], after
        print('PASS overlapping large prompts spilled and resumed the right source')
    if client.get('/props')['total_slots'] >= 4:
        # Keep a generation going while three unrelated documents are read
        # through a joint prefill. Each has its own KV and recurrent state.
        with ThreadPoolExecutor(4) as pool:
            anchor = pool.submit(client.stream, body('Count from 1 to 2000, separated by spaces only.', max_tokens=400))
            wait_for(lambda s: s['decoding'] == 1)
            jobs = []
            for i, key in enumerate(('COBALT', 'PURPLE', 'AMBER')):
                data2 = records(300, {.3: 'team_label = ' + key})
                task = body(f'Report {i} {marker}\n' + data2 + '\nWhat is team_label? Return its value only.')
                jobs.append((key, pool.submit(client.stream, task)))
            for key, job in jobs:
                result = job.result()
                assert key in result['text'], result
            assert anchor.result()['timings']['predicted_n'] == 400
            after = client.get('/stats')
            assert after['interleaved'] > current['interleaved'] and after['prefill_batches'] > current['prefill_batches']
            print('PASS one stream progressed during three independent prompt reads')
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=30)
    raw = json.dumps(body(f'Cancel {marker}\n' + data + question, stream=True)).encode()
    conn.request('POST', '/v1/chat/completions', raw, {'Content-Type':'application/json'})
    wait_for(lambda s: s['running'] == 1)
    time.sleep(.2)
    conn.close()
    wait_for(lambda s: not s['active'] and not s['running'])
    out = client.stream(body('Output only 3746.', max_tokens=8))
    assert '3746' in out['text'], out
    print('PASS disconnect during prefill and subsequent slot reuse')


if __name__ == '__main__':
    verify()
