"""Run independent, simulated tool round trips through a single server port.

All tool results are synthetic. Nothing returned by the model is executed.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import threading
import time

from bench import Client, records


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    n = client.get('/props')['total_slots']
    before = client.get('/stats')
    assert 2 <= n <= 8 and not before['active']
    cities = ('Oslo', 'Lima', 'Tokyo', 'Paris', 'Helsinki', 'Rome', 'Vienna', 'London')[:n]
    labels = ('RUBY', 'OAK', 'BIRCH', 'PEARL', 'SLATE', 'SAND', 'PLUM', 'MINT')[:n]
    common = dict(role='system', content=f'Test archive {time.monotonic_ns()}.\n' + records(175)
                  + '\nUse the lookup tool to get the badge for the requested city. '
                    'Reply with a JSON object with one field, "badge", from the tool result.')
    lookup = dict(type='function', function=dict(name='get_badge', description='Look up a city badge.',
                  parameters=dict(type='object', properties=dict(city=dict(type='string')),
                                  required=['city'])))
    gate = threading.Barrier(n)

    def call(i):
        messages = [common, dict(role='user', content=f'Find the badge for {cities[i]}.')]
        body = dict(messages=messages, tools=[lookup], seed=i+1, temperature=0,
                    reasoning_effort='none', max_tokens=96)
        gate.wait(30)
        result = client.stream(dict(body, tool_choice=dict(type='function', function=dict(name='get_badge'))))
        assert not result['error'] and result['finish'] == 'tool_calls', (i, result['error'], result['finish'])
        assert len(result['calls']) == 1, (i, result['calls'])
        action = result['calls'][0]
        assert action['index'] == 0 and action['function']['name'] == 'get_badge'
        assert json.loads(action['function']['arguments']) == {'city': cities[i]}, (i, action)
        messages.append(dict(role='assistant', content=result['text'], reasoning_content=result['think'],
                             tool_calls=result['calls']))
        messages.append(dict(role='tool', tool_call_id=action['id'], content=json.dumps({'badge': labels[i]})))
        return action['id'], body, result['usage']['completion_tokens']

    def resume(i):
        gate.wait(30)
        result = client.stream(dict(calls[i][1], response_format=dict(type='json_object')))
        assert not result['error'] and result['finish'] == 'stop', (i, result['error'], result['finish'])
        assert json.loads(result['text']) == {'badge': labels[i]}, (i, result['text'])
        assert result['timings']['cache_n'] >= 2048, (i, result['timings'])
        return result['usage']['completion_tokens']

    with ThreadPoolExecutor(n) as pool:
        calls = list(pool.map(call, range(n)))
        assert len({c[0] for c in calls}) == n
        completed = list(pool.map(resume, reversed(range(n))))
    after = client.get('/stats')
    assert after['tokens_total'] - before['tokens_total'] == sum(c[2] for c in calls) + sum(completed)
    assert not after['active']
    assert after['decode_batches'] > before['decode_batches']
    print(f'PASS {n} simultaneous tool calls and private JSON results on port {port}')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
