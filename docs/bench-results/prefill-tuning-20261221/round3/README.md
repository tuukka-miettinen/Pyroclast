# NemoChonk AVX2 expert optimization, December 21

Tested on mainframe-ai with a Ryzen 7 5700X, 92 GiB RAM and an RX 7900 XTX
(24 GiB, gfx1100). Both Linux release builds ran NemoChonk Nano 95B A7B
MXFP4_MOE with the same options.

```sh
--ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32
```

The baseline is `79f90c6`. The candidate changes only the AVX2 CPU expert
implementation and removes an unused SIMD helper. MXFP4 lookup uses one
eight-entry magnitude table and applies the sign with XOR. The second matrix
uses an eight-column nonzero mask and unpacks scale bytes with a shuffle.
FP32 accumulation order, expert selection and GPU code are unchanged.

## Paired source-code benchmark

The two builds started separately with identical source text and default
greedy decoding. Each round reads a different slice of the same file.
Recreate the input from the original tuning baseline with the command below.

```sh
for path in src/engine.rs src/nemochonk/graph.rs src/nemochonk/model.rs src/server.rs src/grammar.rs
do
    git show 48e1d33:"$path"
done > source.txt
sha256sum source.txt
tools/run-linux.sh bench --ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32 \
  --pp 16384 --tg 256 --rounds 3 --park 0 --text source.txt --save tokens
```

The input SHA-256 was `4630fcb9c6d5a65591e0b0f0bb52b764452eaef19cc7cee571bfad4730ad7b22`.

| Round | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,548 | 3,562 | 134.5 | 137.6 |
| 2 | 3,571 | 3,574 | 174.7 | 179.4 |
| 3 | 3,569 | 3,570 | 149.0 | 153.8 |
| Median | 3,569 | 3,570 | 149.0 | 153.8 |

All three 256-token continuations matched byte for byte. See [baseline](before.txt),
[candidate](after.txt) and [token file checksums](tokens.sha256). The median
generation rate rose 3.2%. The prefill difference is negligible. The test
includes speculative decoding, which accepts different numbers of guesses
depending on the source text. Compare each round with the same round.

The [isolated CPU test](kernel.txt) compared one synthetic expert across
100 calls per layer, using one thread and an AVX2 release build. With about
one in six intermediate values nonzero, the two layers together went from
533.6 to 322.7 microseconds. The test checked bitwise equality at all three
densities. Real generation includes memory transfers and GPU work.

## API benchmark

One fresh process per build with the service settings above, tested over
loopback with `python3 tools/bench.py --rounds 1`. Each run uses its own
random prompt marker and can generate different text. The direct comparison
above controls for those differences.

| Prompt | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Short | 119.6 | 122.5 | 74.4 | 85.2 |
| 4K | 2,939.7 | 2,971.2 | 83.4 | 91.1 |
| 16K | 3,506.6 | 3,504.8 | 84.7 | 92.6 |

Both the [baseline](baseline/2026-12-21-pyroclast-xtx-100004/README.md)
and [candidate](candidate/2026-12-21-pyroclast-xtx-100451/README.md) passed
12/12 sanity cases. Short and 16K completions reached the 512-token cap on both builds.

## Validation

- [Release tests](unit.txt) include an exhaustive packed-byte test covering both nibbles and signed zero.
- [Prefill versus decode](check.txt) matched 24/24 best tokens. Decode batch sizes 2 through 8 produced bit-identical logits.
- [Speculative decoding](same.txt) reproduced all 200 tokens at each of three temperatures.
- [Server tests](server-test.txt) exercise the OpenAI API and concurrent HTTP requests.

The one-shot HIP commands still print a SharedSignalPool warning on exit,
as they did on the baseline. The production server continues to process one
inference request at a time.
