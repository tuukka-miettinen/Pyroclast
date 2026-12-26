"""Mix same-sized images and text prompts on a single NemoChonk endpoint."""
from concurrent.futures import ThreadPoolExecutor
import base64
import struct
import sys
import threading
import zlib

from bench import Client, records


def halves(left, right):
    def part(kind, data):
        return (struct.pack('>I', len(data)) + kind + data
                + struct.pack('>I', zlib.crc32(kind + data)))

    header = struct.pack('>IIBBBBB', 280, 280, 8, 2, 0, 0, 0)
    row = b'\0' + bytes(left) * 140 + bytes(right) * 140
    png = (b'\x89PNG\r\n\x1a\n' + part(b'IHDR', header)
           + part(b'IDAT', zlib.compress(row * 280)) + part(b'IEND', b''))
    url = 'data:image/png;base64,' + base64.b64encode(png).decode()
    return dict(type='image_url', image_url=dict(url=url))


def verify(port):
    client = Client(f'http://127.0.0.1:{port}')
    if not client.get('/health')['vision']:
        print('SKIP missing vision projector')
        return
    slots = client.get('/props')['total_slots']
    assert 2 <= slots <= 8 and not client.get('/stats')['active']
    red, blue = (220, 20, 20), (20, 20, 220)
    pictures = [halves(red, blue), halves(blue, red)]
    question = dict(type='text', text='Which colour is the left half and which the right half? Answer as left, right.')
    words = ('red', 'blue')
    seen = [None, None]

    def submit(i):
        if i < 2:
            index = (i + wave) % 2
            messages = [dict(role='user', content=[pictures[index], question])]
            if seen[index] is not None:
                messages.append(dict(role='assistant', content=seen[index]))
                messages.append(dict(role='user', content='Now return only the colour on the left.'))
        else:
            code = str(4300 + wave * 10 + i)
            messages = [dict(role='user', content=f'Output only {code}.')]
        gate.wait(15)
        result = client.stream(dict(messages=messages, temperature=0, seed=i + 1,
                                    reasoning_effort='none', max_tokens=48))
        assert not result['error'] and result['finish'] == 'stop', (wave, i)
        text = result['text'].strip().lower()
        if i >= 2:
            assert text == code, (wave, i)
        elif seen[index] is None:
            assert words[index] in text and words[1-index] in text, (wave, i)
            assert text.index(words[index]) < text.index(words[1-index]), (wave, i)
            seen[index] = result['text']
        else:
            assert words[index] in text and words[1-index] not in text, (wave, i)
            assert result['timings']['cache_n'] > 64, (wave, i)
        return result['usage']['completion_tokens']

    def unrelated(n, rows):
        sync = threading.Barrier(n)

        def ask(i):
            task = f'Archive {rows} {i}\n' + records(rows) + 'Output only 7319.'
            sync.wait(15)
            result = client.stream(dict(messages=[dict(role='user', content=task)],
                                        reasoning_effort='none', max_tokens=8, temperature=0))
            assert not result['error'] and result['usage']['completion_tokens'] > 0

        list(pool.map(ask, range(n)))

    with ThreadPoolExecutor(slots) as pool:
        # Fill the idle slots with longer text so that the images are
        # expensive to replace despite their small number of tokens.
        if slots >= 4:
            unrelated(slots, 50)

        widths = sorted({min(slots, n) for n in (3, 5, 7, 8)})
        if len(widths) == 1:
            widths.append(slots)
        for wave, width in enumerate(widths):
            if wave == 1 and slots >= 4:
                # The text requests finish before image follow-ups enter
                # the queue, as when clients take time to encode an image.
                unrelated(slots - 2, 0)
            gate = threading.Barrier(width)
            before = client.get('/stats')
            generated = sum(pool.map(submit, range(width)))
            after = client.get('/stats')
            assert after['tokens_total'] - before['tokens_total'] == generated
            assert not (after['active'] or after['paused'])
            print(f'PASS two image conversations and {width-2} text requests')


if __name__ == '__main__':
    verify(int(sys.argv[1]) if len(sys.argv) > 1 else 8083)
