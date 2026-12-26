# How many workers should Mainframe run?

Keep **eight server slots**. With the same pool of short tasks at each
width, eight active clients gave the highest median aggregate rate.
For interactive work, six background clients left two places for new
requests while delivering 96% of the eight-client throughput. All clients
used one instance and one endpoint on port 8083.

## Active clients on the installed 0.4.2 fork

Measured on Mainframe on 23 December 2026 at
[`ca37613`](https://github.com/tuukka-miettinen/Pyroclast/commit/ca37613f649b6941b09a722265d5eef0b7dd9ed5).
The server always had eight slots. Each row covers eight synchronized
batches of 192 output tokens per client.

| Active clients | Median total tok/s | All tokens / total batch time (tok/s) | Median decode per client (tok/s) | Median first visible token (s) | First token p95 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 100.20 | 96.44 | 112.65 | 0.227 | 0.246 |
| 2 | 145.29 | 144.10 | 82.95 | 0.297 | 0.332 |
| 3 | 174.63 | 172.43 | 65.75 | 0.340 | 0.404 |
| 4 | 176.71 | 178.09 | 49.40 | 0.407 | 0.450 |
| 5 | 185.44 | 188.77 | 41.60 | 0.436 | 0.482 |
| 6 | 196.40 | 196.68 | 36.05 | 0.471 | 0.545 |
| 7 | 193.96 | 194.33 | 30.15 | 0.537 | 0.572 |
| 8 | **204.55** | **203.25** | 27.55 | 0.563 | 0.613 |

Eight clients delivered 15.8% more output per second than four. Eight
beat four in all eight rounds and six in seven of the eight rounds. Each
individual stream slowed down as more clients shared the GPU. The server
can use spare rows for speculative decoding whenever fewer clients are
active. Setting the server limit to eight still allows a single request
to use the whole model.

The two total rates include queueing, prefill and the time until the last
stream finished. One takes the median of the eight batch rates. The other
divides all output by the sum of batch times. Per-client decode uses the
server's generation timings. First token uses the client's streaming
clock. The p95 is the nearest-rank 95th percentile across requests at
that width. The six- and seven-client results overlap across repetitions, so
the small difference between those medians is inconclusive.

The [earlier slot-limit comparison](../mainframe-optimization-20261223/README.md#slot-count-and-draft-choice)
kept eight workers and a priority client while restarting the server with
different limits. It measured 150.8, 154.0 and 164.2 tok/s with four, six
and eight slots respectively. The same load reached 176.7 tok/s at eight
slots with `--draft off`. Keep MTP for mixed use and individual chats.
The earlier four-client burst used a fixed subset of the eight tasks.
Here each task appears equally often at every width, which makes the
comparison less sensitive to which prompts come first.

## Method and reproduction

One Radeon RX 7900 XTX (24 GiB, gfx1100), Ryzen 7 5700X, 96 GiB RAM,
Ubuntu 26.04, ROCm 7.1, Rust 1.99.1 and AVX2. NemoChonk Nano 95B
A7B Preview Uncensored MXFP4_MOE, FP16 KV, Q8_0 MTP with three guesses.
The [Mainframe tuning report](../mainframe-optimization-20261223/README.md)
describes the 160-token expert calibration. The server used
`PYROCLAST_HOTSPOT_C=81`, `PYROCLAST_HUGEPAGES=1` and these options.

```text
--parallel 8 --ctx 262144 --chunk 16384 --threads 8 --reserve 2
--prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --prefill-flush-events 32
--prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on
--swaps 32 --memory 320 --belt 3 --expert-profile <160-token chat calibration>
```

[The benchmark](../../../tools/bench_workers.py) uses the eight prompts
from `tools/bench_agents.py`, temperature zero and reasoning disabled.
It rotates task subsets and batch sizes so each width appears once in
every position over eight rounds. Every prompt had a fresh identifier.
All 288 requests reached the cap with zero cached tokens. All streams in
each batch overlapped. There were 55,296 generated tokens and no outside
traffic in the measured interval.

Run against an idle eight-slot server. Pick a fresh marker and output
filename for every run. The script keeps per-request numbers on the host.

```bash
python3 tools/bench_workers.py --marker ASPEN --limit 192 \
  --settings 'Mainframe, ca37613, settings from the worker sweep' \
  --out docs/bench-results/mainframe-workers-20261223/active.json
```
