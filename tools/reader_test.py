"""Queue an urgent request while every slot is reading a different document.

Use an idle server with at least two slots, a 16K chunk, 16K or more context
and --park 1 or more. The first chunk must leave every document unfinished.
"""
from concurrent.futures import ThreadPoolExecutor
import sys
import threading
import time

from bench import Client, records


def verify(port, baseline=False):
    client = Client(f'http://127.0.0.1:{port}')
    slots = client.get('/props')['total_slots']
    before = client.get('/stats')
    assert slots >= 2 and not before['active']
    keys = ('COBALT', 'PURPLE', 'AMBER', 'RUBY', 'SILVER', 'GOLD', 'BRONZE', 'GREEN')
    gate = threading.Barrier(slots)
    marker = str(time.monotonic_ns())

    def request(text, priority, limit):
        return dict(messages=[dict(role='user', content=text)], seed=21, temperature=0,
                    priority=priority, reasoning_effort='none', max_tokens=limit)

    def reader(i):
        text = f'Report {i} {marker}\n' + records(2200 // slots, {.22: 'agent_color = ' + keys[i]})
        job = request(text + '\nWhich word is assigned to agent_color? Reply with the word only.', -i-1, 8)
        gate.wait(30)
        result = client.stream(job)
        assert not result['error'] and keys[i] in result['text'], (i, result['text'])
        return result['timings']['predicted_n']

    with ThreadPoolExecutor(slots) as pool:
        tasks = [pool.submit(reader, i) for i in range(slots)]
        deadline = time.monotonic() + 15
        while client.get('/stats')['running'] != slots:
            assert time.monotonic() < deadline, 'Could not fill all slots'
            time.sleep(.01)
        assert client.get('/stats')['decoding'] == 0
        urgent = client.stream(request('Output only 7319.', 60, 10))
        ahead = sum(not task.done() for task in tasks)
        assert '7319' in urgent['text'], urgent
        generated = urgent['timings']['predicted_n'] + sum(task.result() for task in tasks)
    after = client.get('/stats')
    assert not (after['paused'] or after['active'] or after['running'])
    assert after['tokens_total'] - before['tokens_total'] == generated
    preempt = after['preemptions'] - before['preemptions']
    print(f"{slots} readers, priority TTFT {urgent['ttft_s']:.3f}s, completed ahead of {ahead}, preempted {preempt}")
    if not baseline:
        assert ahead == slots and preempt == 1, (before, after)
    print('PASS all resumed documents returned their own identifiers')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083, '--baseline' in sys.argv)
