# Mainframe after the Pyroclast 0.5.5 merge

[The merge](https://github.com/tuukka-miettinen/Pyroclast/commit/60f5233eab1b9cc4aff93ce300e6be927574487b)
combines [upstream 0.5.5](https://github.com/AlienTekOrigin/Pyroclast/commit/2d70b1186f374165f31bf0cc6dc6e7b2a24c904d)
and the [eight-slot Mainframe fork](https://github.com/tuukka-miettinen/Pyroclast/commit/ca37613f649b6941b09a722265d5eef0b7dd9ed5).
All measurements below used a single GPU and one model instance at a time.

Keep eight slots for Mainframe. A single client measured 118.7 tok/s
during short-form decode. Eight workers with an additional priority
chat reached 167.3 tok/s across the whole workload. The merged build
uses one endpoint for all requests.

## Test setup

Mainframe, 23 December 2026. Radeon RX 7900 XTX (24 GiB, gfx1100),
Ryzen 7 5700X, 96 GiB RAM, Ubuntu 26.04, ROCm 7.1, LLVM 21, Rust
1.99.1, AVX2. NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE,
FP16 KV and Q8_0 MTP with three guesses. The release executable's
SHA-256 starts with `1b4250eea47c78ce`. The process used
`PYROCLAST_HOTSPOT_C=81`, `PYROCLAST_HUGEPAGES=1` and the
[existing calibration](../mainframe-optimization-20261223/README.md#reproduction).

```text
--parallel 8 --ctx 262144 --chunk 16384 --threads 8 --reserve 2
--prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --prefill-flush-events 32
--prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on
--swaps 32 --memory 320 --belt 3 --expert-profile <160-token chat calibration>
```

The test server listened on loopback ports 18083 and 18082 while the
regular server was stopped. Both listeners used the same scheduler.
The usual client address remains `http://127.0.0.1:8083/v1`.

## Sustained requests

We ran [the same queue workload](../mainframe-optimization-20261223/README.md#sustained-traffic)
as the previous fork with eight slots. Eight workers processed 24 tasks
per round. A priority client submitted three additional short requests
at fixed progress milestones. Each round returned 2,720 tokens including
the priority requests. Each build reused 106,392 input tokens across three
rounds and preempted three times.

| Metric | Fork 0.4.2 | Merged 0.5.5 |
| --- | ---: | ---: |
| Generated tok/s in each round | 162.9, 166.7, 164.2 | 162.5, 167.6, 167.3 |
| Median generated tok/s | 164.2 | 167.3 |
| Worker first token, median (s) | 0.333 | 0.335 |
| Worker first token, p95 (s) | 1.221 | 1.217 |
| Foreground first token, median (s) | 0.203 | 0.200 |
| Foreground completion, median (s) | 0.785 | 0.820 |

The median rose 1.9%. The runs overlap, so the small difference could
be ordinary variation. Foreground completion took 35 ms longer at the
median. The previous [balanced worker sweep](../mainframe-workers-20261223/README.md)
measures how the number of active clients affects each stream.

## Short bursts and late arrivals

[The concurrent benchmark](../../../tools/bench_agents.py) used the same
case order, markers and caps for both builds. These rates are medians
of three complete batches. They include prompt processing and the time
until every request in the batch finished. The single-client protocol
below measures decode separately.

| Batch | Fork 0.4.2 (tok/s) | Merged 0.5.5 (tok/s) | Change |
| --- | ---: | ---: | ---: |
| One short request | 98.9 | 111.5 | +12.8% |
| Two short requests | 154.4 | 167.7 | +8.6% |
| Two sampled requests | 151.4 | 166.6 | +10.1% |
| One 16K prompt | 10.3 | 11.8 | +14.3% |
| Two independent 4K prompts | 79.5 | 88.4 | +11.2% |
| Two with one 4K prefix | 97.4 | 105.4 | +8.2% |
| One stream plus one 4K read | 85.1 | 92.9 | +9.2% |
| Priority chat 250 ms into a 16K read | 14.2 | 15.7 | +10.3% |
| Two with different priorities | 148.1 | 156.7 | +5.8% |
| Four short requests | 214.0 | 222.2 | +3.8% |
| Two copying records | 165.3 | 162.4 | -1.8% |
| Eight short requests | 189.0 | 187.8 | -0.6% |
| Priority chat 1.3 s into a 16K read | 14.4 | 15.6 | +8.8% |
| Four with one 4K prefix | 89.4 | 99.9 | +11.8% |
| One stream plus three 4K reads | 69.5 | 73.9 | +6.3% |
| One stream plus three shared reads | 97.8 | 104.8 | +7.2% |

Across 48 batches and 132 requests per build, all paired batches generated
the same number of tokens. The median throughput rose in 14 of 16 cases.
The two declines were 1.8% when copying records and 0.6% for eight short
requests. With only three repetitions, small differences are inconclusive.

A priority chat arriving 250 ms into a 16K read waited 357 ms for its
first visible token, down from 424 ms. With three 4K reads joining one
stream, the median wait for a new reader was 4.10 s with independent
prompts and 1.77 s with a common prefix.

The four-request batch uses four specific tasks. The eight-request batch
adds four different ones. Both ran with the server limit set to eight.
The four-request rate does not measure a server capped at four slots.
See the [controlled slot-limit comparison](../mainframe-optimization-20261223/README.md#slot-count-and-draft-choice)
and [balanced client sweep](../mainframe-workers-20261223/README.md)
on the previous fork for that decision.

## One active client

Both versions passed all 12 sanity tests in [the standard benchmark](../../../tools/bench.py).
Each completed 22 requests with zero failed requests. The performance
cases used temperature zero, low reasoning effort, a fresh marker for
each prompt and a maximum of 512 output tokens. Rates are medians over
three rounds. Response lengths varied, so the percentages describe these
runs and do not isolate kernel speed.

| Input tokens | Decode 0.4.2 (tok/s) | Decode 0.5.5 (tok/s) | Change | Prefill 0.4.2 (tok/s) | Prefill 0.5.5 (tok/s) | First token 0.4.2 (s) | First token 0.5.5 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 44 | 110.8 | 118.7 | +7.2% | 135 | 143 | 0.345 | 0.326 |
| 4,096 | 97.8 | 103.9 | +6.3% | 3,563 | 3,725 | 1.211 | 1.154 |
| 16,360 | 94.6 | 104.5 | +10.4% | 3,745 | 3,911 | 4.434 | 4.245 |

## Correctness

- `cargo test --release` passed 135 tests with six ignored. Three of
  those also passed separately with the local models, covering the real
  tokenizer, replay of tool history and the Qwen4 weight reader.
- The full Linux build produced nine kernel objects for each of the 13
  targets. The gfx1100 instructions matched the single-target build.
  Only the RX 7900 XTX was tested on hardware. On this card, both
  `as-rdna2` and `as-rdna4` builds passed the synthetic spill, tiles,
  beside, KV and K-quant checks.
- The seven GPU checks passed, including `spill-test` for NemoChonk
  and all four Qwen4 KV formats. For the new tiled attention path
  using host memory, the compiler reported zero spilled vector registers.
- With `--swaps 0` and one slot, `check --at 60,3000` gave 12/12 best
  tokens at both positions, identical logits across decode widths two
  through eight and matching sampler results. The Linux equivalent of
  `same --at 5000` ran with a 150-second limit. Both control and
  speculative continuations matched for all 200 tokens at each of
  three temperatures. With the same fixed input, all three control
  fingerprints also matched the previous fork.
- The multi-slot `same` checks matched every one of 4,805 output tokens
  across 62 lanes. They used fixed expert placement, frequency penalty
  0.12 and repeat penalty 1.03, including the following configurations.

| Mode | Slots | Positions | Token cap | Lanes checked |
| --- | ---: | --- | ---: | ---: |
| MTP | 8 | 160, 5000 | 104 | 16 |
| MTP with JSON rules | 8 | 160, 5000 | 104 | 16 |
| MTP across a page boundary | 4 | 4090 | 144 | 4 |
| MTP with sparse attention | 2 | 34300 | 60 | 2 |
| DFlash2, seven guesses | 4 | 260, 5000 | 96 | 8 |
| Neural drafter disabled | 8 | 129, 2210 | 80 | 16 |

### RAM-backed KV

With one slot, `--kv-spill 1 --kv-window 2 --chunk 4096 --swaps 0` and
the spill checksums enabled, `check` gave 12/12 best tokens at 8,190 and
12,300. All decode widths and the sampler agreed. The control and guessed
continuations matched for all 100 tokens at 12,400 at each temperature.

We also compared the last 12 rows of a 12,410-token synthetic input with
and without spilling. The regular builds reported 4,973 versus 4,962
experts in VRAM at startup. The raw logits differed as the CPU and GPU
performed different portions of the work. To isolate KV arithmetic we
used a diagnostic build of the same source with the initial and resized
expert cache lengths fixed at 3,500 slots. The test asserted that both
layouts could fit at least that many. Both reported 2,964 resident experts
at startup. All 12 rows of 262,144 FP32 scores matched byte for byte in
both prefill and decode. The release build retains dynamic allocation.

To reproduce the input, set token `i` to `1000 + (i * 7933) % 70000` for
`0 <= i < 12410` and use `logits --ids FILE --from 12398` with the above
options, once with the two-block window and once without spilling.

### HTTP and scheduled requests

The single-slot server with `--kv-spill 1 --kv-window 2 --chunk 4096`
passed all 40 checks in `tools/server_test.py`, including switching
between two long chats, cancelling and replaying a prompt, pictures,
JSON and tool calls. The eight-slot `--draft off` run verified
two waves of four concurrent requests that copied different numbered
files. The eight responses matched the intended lines and the target
accepted 482 proposed tokens.

The eight-slot MTP process passed all 40 standard HTTP checks and ten
additional suites. They covered overlapping requests, interrupted
prefill and resumption, admission limits, private tool results, mixed
image and text conversations, shared prefixes, cache movement and nested
branches. The numbered-file test returned the correct contents in both
waves and accepted 496 proposed tokens. Each HTTP suite used one
scheduler. The standard test also checked the alias listener.

The SSD fallback and concurrent use of the RAM window were outside the
measured configuration. The window is restricted to one slot. Multiple
slots use [shared GPU pages](../../../LINUX.md#memory-and-diagnostics).

### Qwen4 cross-checks

For the installed 35B-A3B UD-Q8_K_XL and UD-Q4_K_XL weights, we compared
the fork and unmodified upstream with the same input (the merged
`SAMPLE` passed as a text file) and the same CPU allocation settings.
Each used FP16 KV, `--ctx 131072 --threads 8 --reserve 2 --swaps 0
--prefill-cpu-cost 1`. Every decode width from two to six gave bit-identical
results to single-token decode. Both builds reported the same prefill
versus decode measurements.

| File | Position | Same best tokens | Mean KL divergence | Worst KL divergence |
| --- | ---: | ---: | ---: | ---: |
| 8-bit | 60 | 12/12 | 0.000000 | 0.000001 |
| 8-bit | 3000 | 12/12 | 0.000002 | 0.000012 |
| 4-bit | 60 | 12/12 | 0.000001 | 0.000002 |
| 4-bit | 3000 | 11/12 | 0.003939 | 0.031479 |

The automatic CPU calibration varied while compilation was running. In
that initial 8-bit check the fork had 11/12 top tokens at position 60.
Using a fixed CPU cost isolates the merge from the cost of competing for
CPU time. For the 8-bit file, `share-test` compared 131,072 values with
the same bits when read from RAM and VRAM.

Both installed Qwen4 files also passed `same --at 5000` for all 200 tokens
at each of three temperatures. The 3-bit and Unbound files were
unavailable. Their kernels were compiled and checked with synthetic
inputs only.

## Reproduce the benchmark

Start from an idle, freshly loaded server using the settings above.
The three benchmarks share that process and run in order. Change the
base address if the server is using the ordinary 8083 port. Use a new
output directory for every run. Results include model-generated text,
so keep the raw files on the benchmark machine.

```bash
base=http://127.0.0.1:18083
out=docs/bench-results/mainframe-upstream-055-20261223/bench-api
mkdir -p "$out"
settings='Mainframe RX 7900 XTX, Ryzen 7 5700X, 96 GiB, 60f5233, NemoChonk 8 slots as in the 0.5.5 merge report'
python3 tools/bench_load.py --base "$base" --marker LIME --rounds 3 \
    --settings "$settings" --out "$out/load.json"
python3 tools/bench_agents.py --base "$base" --marker SPRING --rounds 3 \
    --limit 192 --settings "$settings" --out "$out/cases.json"
python3 tools/bench.py --base "$base" --rounds 3 \
    --gpu 'AMD Radeon RX 7900 XTX' --cpu 'AMD Ryzen 7 5700X' \
    --ram-gib 96 --out "$out/standard"
python3 tools/bench_summary.py --agents "$out/cases.json" \
    --load "$out/load.json" --standard "$out"/standard/*/results.json \
    --out "$out/summary.json"
```

See the [Linux checks](../../../LINUX.md#reproducing-the-tests)
for the HTTP suites. Stop the server before running offline model checks.
