"""Regression tests for NemoChonk serve --parallel 2..8. Run against an idle server."""
import concurrent.futures
import json
import sys
import threading
import time
import urllib.request

base = 'http://127.0.0.1:' + (sys.argv[1] if len(sys.argv) > 1 else '8083')
def get(path):
    return json.load(urllib.request.urlopen(base + path, timeout=10))

def request(text, **extra):
    return dict(messages=[dict(role='user', content=text)], reasoning_effort='none',
                seed=42, temperature=0, max_tokens=128) | extra

def stream(body, first=None, stop=None):
    req = urllib.request.Request(base + '/v1/chat/completions',
        json.dumps(dict(body, stream=True, stream_options={'include_usage': True})).encode(),
        {'Content-Type': 'application/json'})
    text = ''
    usage = timings = None
    with urllib.request.urlopen(req, timeout=180) as resp:
        for line in resp:
            if not line.startswith(b'data: '):
                continue
            if line.strip() == b'data: [DONE]':
                assert usage and timings
                assert usage['completion_tokens'] == timings['predicted_n']
                assert usage['prompt_tokens'] == timings['prompt_n'] + timings['cache_n']
                return text, timings
            event = json.loads(line[6:])
            usage = event.get('usage', usage)
            timings = event.get('timings', timings)
            for item in event['choices']:
                text += item['delta'].get('content') or ''
            if text and first:
                first.set()
            if stop and stop.is_set():
                return
    raise AssertionError('missing [DONE]')

slots = get('/props')['total_slots']
assert 2 <= slots <= 8
before = get('/stats')
with concurrent.futures.ThreadPoolExecutor(slots+2) as pool:
    barrier = threading.Barrier(2)
    def together(body):
        barrier.wait(10)
        return stream(body)
    tasks = [request(f'Agent {name}. Count from {i} to {i+90}, separated by single spaces. Only output numbers.',
                     frequency_penalty=0.1, repeat_penalty=1.02, max_tokens=96)
             for name, i in [('red', 1), ('blue', 501)]]
    pair = list(pool.map(together, tasks))
    after = get('/stats')
    print('joint batches', after['prefill_batches'] - before['prefill_batches'], after['decode_batches'] - before['decode_batches'])
    assert after['decode_batches'] > before['decode_batches']
    for task, (text, timing) in zip(tasks, pair):
        print(text[:72], timing['draft_n'], timing['draft_n_accepted'])
        assert timing['predicted_n'] == 96
        reference = stream(task)[0]
        assert text == reference, (text, reference)
    print('PASS paired generation with penalties matches solo generation')
    first = threading.Event()
    long = pool.submit(stream, request('Count from 1 to 900 in order using spaces only.', max_tokens=512), first)
    assert first.wait(30)
    text, timing = stream(request('Output only 7319.', priority=10, max_tokens=12))
    assert '7319' in text and not long.done(), text
    assert long.result()[1]['predicted_n'] == 512
    print('PASS a late short request finishes while the first is streaming')
    first.clear()
    stop = threading.Event()
    prefix = 'Group atlas reference facts. ' + 'User code K44. ' * 300
    def with_prefix(text, **extra):
        r = request(text, **extra)
        r['messages'].insert(0, dict(role='system', content=prefix))
        return r
    long = pool.submit(stream, with_prefix('Count from 1 to 900.', max_tokens=900), first, stop)
    assert first.wait(60)
    other = pool.submit(stream, with_prefix('Output a JSON object with the key code and value K44.',
                                        response_format={'type':'json_object'}, max_tokens=96))
    deadline = time.monotonic() + 10
    while get('/stats')['running'] < 2 and time.monotonic() < deadline and not other.done():
        time.sleep(.01)
    stop.set()
    long.result()
    text, timing = other.result()
    print('prefix cache hit', timing['cache_n'], text)
    assert json.loads(text)['code'] == 'K44'
    assert timing['cache_n'] > 0
    print('PASS cancellation, independent JSON and shared prefix')

    # The common system prompt is new to both slots. Verify additive usage
    # accounting, and that neither suffix sees the other agent's data.
    system = dict(role='system', content='You copy a single marker from the end of each request. ' +
                  'Use only the last marker. ' * 210)
    tasks = [request('Reply with just the marker '+token, max_tokens=20) for token in ('SUNRAY', 'SKYLARK')]
    for task in tasks:
        task['messages'].insert(0, system)
    pair = list(pool.map(together, tasks))
    assert max(t['cache_n'] for _, t in pair) >= 1024, pair
    assert 'SUNRAY' in pair[0][0] and 'SKYLARK' in pair[1][0], pair
    print('PASS simultaneous cold shared prefix')

    # Two distinct long documents exercise the sparse attention index and
    # relocation when an earlier slot expands past a KV block.
    def document(key, length):
        text = f'Reference {key}.\n' + ''.join(f'Row {n} has label {key}{n}.\n' for n in range(length))
        return request(text + 'What is the label of row 37? Give only that label.', max_tokens=32)
    docs = [document('JUN', 570), document('FEB', 520)]
    pair = list(pool.map(together, docs))
    for (text, timing), label in zip(pair, ['JUN37', 'FEB37']):
        assert timing['prompt_n'] + timing['cache_n'] > 4096
        assert label in text, text
    print('PASS two independent contexts beyond 4096 tokens')

    # Keep the sampler, seed and grammar local even when the requests use
    # different settings and draw from different portions of the logits.
    sampling = [
        request('Write a paragraph about Lake Saimaa in winter.', temperature=.7, seed=13, max_tokens=55),
        request('Write a JSON object with five fictional titles about the sea.', temperature=.9, seed=228,
                max_tokens=70, response_format={'type': 'json_object'}, presence_penalty=.25),
    ]
    pair = list(pool.map(together, sampling))
    for task, (text, _) in zip(sampling, pair):
        assert text and stream(task)[0] == text, text
    print('PASS seeded sampling and grammar match solo generation')

    if slots > 2:
        # Distinct output lengths shrink a batch while the others continue.
        # The second pass through each request is the solo reference.
        barrier = threading.Barrier(slots)
        many = [
            request('Write a tale about an apple tree.', temperature=.7, max_tokens=98, seed=10),
            request('Write Python to sort an array.', temperature=0, repeat_penalty=1.05, max_tokens=71),
            request('Return JSON with a list of mountains.', temperature=.8, max_tokens=63,
                    presence_penalty=.2, response_format={'type':'json_object'}),
            request('Count from 501 to 900 separated by spaces.', temperature=0, priority=5, max_tokens=47),
            request('Count from 101 to 200.', temperature=0, max_tokens=63),
            request('Write a Python function to print Fibonacci numbers.', max_tokens=52),
            request('Give the days of a year, numbered from one.', temperature=.2, max_tokens=80),
            request('Return JSON with integers from one to sixty.', temperature=.5,
                    response_format={'type':'json_object'}, max_tokens=92),
        ][:slots]
        group = list(pool.map(together, many))
        for task, (text, timing) in zip(many, group):
            assert text and stream(task)[0] == text, (task, text)
            assert timing['predicted_n'] <= task['max_tokens']
        print('PASS simultaneous mixed sampling and shrinking batch')
        barrier = threading.Barrier(2)
    starts = [threading.Event() for _ in range(slots)]
    stops = [threading.Event() for _ in range(slots)]
    blockers = [pool.submit(stream, request(f'Count from {i+1} to 1000, spaces only.', max_tokens=1200), starts[i], stops[i])
                for i in range(slots)]
    assert all(ev.wait(30) for ev in starts)
    low = pool.submit(stream, request('Count from 1 to 900 in order using spaces.', priority=-10, max_tokens=192))
    high = pool.submit(stream, request('Say OK.', priority=0, max_tokens=2))
    deadline = time.monotonic() + 10
    while get('/status')['queued'] < 2:
        assert time.monotonic() < deadline, get('/stats')
        time.sleep(.01)
    stops[0].set()
    blockers[0].result()
    assert high.result()[0].strip() and not low.done() and not blockers[1].done()
    for stop in stops[1:]: stop.set()
    for blocker in blockers[1:]: blocker.result()
    low.result()
    print('PASS higher priority gets the first available slot')

    # Fill every slot, then interrupt the lowest-priority stream. Its
    # grammar, penalties, RNG position and next input must survive resumption.
    if 'preemptions' in before and '--no-parking' not in sys.argv:
        starts = [threading.Event() for _ in range(slots)]
        stops = [threading.Event() for _ in range(slots)]
        target = request('Output only a JSON object with key numbers and an array of every integer from 1 to 200 in order.',
                         priority=-20, seed=72, max_tokens=144, temperature=.7, frequency_penalty=.12,
                         response_format={'type':'json_object'})
        want, _ = stream(target)
        anchor = pool.submit(stream, target, starts[0])
        blockers = [pool.submit(stream, request(f'Count from {i+14} to 1800 using spaces.', max_tokens=1500),
                                starts[i], stops[i]) for i in range(1, slots)]
        assert all(ev.wait(30) for ev in starts)
        old = get('/stats')['preemptions']
        t0 = time.monotonic()
        text, _ = stream(request('Give three names for a cloud.', priority=50, max_tokens=10))
        delay = time.monotonic()-t0
        assert text and not anchor.done() and not any(b.done() for b in blockers)
        assert get('/stats')['preemptions'] == old+1
        for stop in stops[1:]: stop.set()
        for b in blockers: b.result()
        actual, timings = anchor.result()
        assert actual == want, (actual, want)
        assert timings['predicted_n'] == target['max_tokens']
        assert get('/stats')['paused'] == 0
        print(f'PASS full-batch priority interruption and exact JSON resumption, urgent completion {delay:.3f}s')

assert get('/stats')['running'] == 0
assert get('/status')['queued'] == 0
print('ALL CONCURRENCY CHECKS PASSED')
