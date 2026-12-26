# Concurrent agents on Mainframe

Measured on 23 December 2026 with one RX 7900 XTX (24 GiB, gfx1100),
a Ryzen 7 5700X (8 cores), 96 GiB installed RAM, Ubuntu 26.04, ROCm 7.1,
Rust 1.99.1 and the Linux AVX2 build. The model was NemoChonk Nano
95B A7B Preview Uncensored MXFP4_MOE with FP16 KV and the Q8_0 MTP head.
One process handled all clients on one HTTP port. No multi-GPU code
or extra model instance was used.

## Sustained traffic

The baseline was the previous Mainframe two-slot build. The new build
allows eight slots. The results include changes in expert placement,
scheduling and kernels as well as the increase in slot count. Each of
three rounds started eight workers, which submitted 24 tasks in total.
A foreground client submitted three 16-token questions at priority 50.
The workers used priority 0. Tasks shared the same system prompt within a round.
Each round returned 2,720 generated tokens including the foreground questions.

| Metric | Two slots | Eight slots |
| --- | ---: | ---: |
| Generated tokens/s by round | 97.4, 97.0, 96.2 | 162.9, 166.7, 164.2 |
| Median generated tokens/s | 97.0 | **164.2 (+69.3%)** |
| Median completion time per round | 28.05 s | 16.57 s |
| Worker first token, median | 6.771 s | 0.333 s |
| Worker first token, p95 | 8.344 s | 1.221 s |
| Worker completion, median | 8.879 s | 5.059 s |
| Worker completion, p95 | 10.612 s | 7.651 s |
| Foreground first token, median | 1.805 s | 0.203 s |
| Slowest foreground first token | 2.360 s | 0.221 s |
| Foreground completion, median | 2.024 s | 0.785 s |
| Worker gap, median | 140 ms | 91 ms |
| Worker gap, p95 | 174 ms | 140 ms |
| Longest worker gap | 193 ms | 780 ms |
| Workers with a gap over 500 ms | 0 / 72 | 3 / 72 |
| Input tokens reused | 106,392 / 112,941 | 106,392 / 112,941 |

Throughput divides all generated tokens by elapsed wall time, from
the first request to the last completed stream. It includes queueing and
prompt processing. First token means the first visible text or reasoning
event at the client. Worker statistics cover 72 requests and foreground
statistics cover nine. We used the nearest-rank method for p95. For gaps we
took the longest interval between consecutive visible events for each
worker. Input reuse includes all worker and foreground prompts.

Median time to the main agent’s first token fell by 89%. Workers
usually started and finished sooner too, but three had pauses over
half a second. The new scheduler temporarily parked one worker per
round to admit priority work. Both builds reused the same number
of input tokens.

### Slot count and draft choice

We also restarted the candidate with the following options and ran
exactly the same eight-worker load first each time. The no-draft run
used `--draft off`, which still permits repeated-text lookup. DFlash2
used its BF16 checkpoint and `--guess 7`. All other tuning stayed fixed.

| Configuration | Median tok/s | Worker first token p95 (s) | Worker finish p95 (s) | Foreground first token median (s) | Foreground finish median (s) | Max worker gap (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four slots, MTP | 150.8 | 4.719 | 7.344 | 0.339 | 0.600 | 0.460 |
| Six slots, MTP | 154.0 | 3.788 | 7.549 | 0.369 | 0.710 | 0.553 |
| Eight slots, MTP | 164.2 | 1.221 | 7.651 | 0.203 | 0.785 | 0.780 |
| Eight slots, draft off | 176.7 | 1.131 | 7.080 | 0.189 | 0.794 | 0.735 |
| Eight slots, DFlash2 | 157.6 | 1.206 | 7.930 | 0.208 | 0.823 | 0.819 |

Four slots offered a shorter foreground completion time for these
16-token replies. Eight let the workers start sooner. The fastest
sustained configuration used eight slots and `--draft off`, 7.6% ahead
of eight-slot MTP. It held 5,451 target experts at startup, compared
with 4,897 for MTP and 4,935 for DFlash2. With eight active answers
the verifier has no spare rows for guesses. The drafter comparison
below includes lighter traffic.

### Installed service on port 8083

The systemd user service ran the same eight-slot MTP binary on the
7900 XTX and 5700X, with the settings below. All inference requests
used port 8083. A monitoring client queried the 8082 alias about five
times per second. It saw the same token counters. Each round included
three foreground questions in addition to the worker tasks. The second
test kept the same process warm and doubled the number of workers.

| Workers | Jobs per round | Rounds | Generated tokens/s | Worker first token p95 (s) | Foreground first token median (s) | Peak decoding | Peak waiting |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 24 | 3 | 166.1 | 1.212 | 0.1948 | 8 | 1 |
| 16 | 64 | 1 | 175.0 | 6.718 | 0.4095 | 8 | 9 |

The GPU's sampled hotspot peaked at 83 °C with eight workers and 85 °C
with sixteen. The engine paces work toward 81 °C and can overshoot that
target. The Linux hwmon sensor reported median GPU power of 244 W and
247.5 W respectively.

Waiting counts include clients preparing prompts and temporarily
suspended requests. They are sampled peaks. After each test there
were no active requests, suspended streams or outstanding reservations.
The 16-worker result is a single stress test. It generated 7,168 tokens.

To repeat these tests on an idle service, pass `--marker 'SERVICE 8' --workers 8 --jobs 24
--rounds 3` and then `--marker 'SERVICE 16' --workers 16 --jobs 64
--rounds 1` to `tools/bench_load.py` with the same settings and different
output files.

## Synchronized and staggered requests

Each cell is the median across three runs. Start time is the time from
the first submission until every request has displayed something.
Rates include reading the inputs. The short prompts used an output
limit of 192 tokens per request. The synthetic copy task asked two
clients to reproduce records exactly.

| Traffic | 2 slots, tok/s | 8 slots, tok/s | Change | 2 slots, start (s) | 8 slots, start (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One short prompt | 94.4 | 98.9 | +4.7% | 0.242 | 0.230 |
| Two short prompts | 126.0 | 154.4 | +22.6% | 0.348 | 0.312 |
| Two sampled prompts | 121.5 | 151.4 | +24.6% | 0.255 | 0.239 |
| Two with different priorities | 96.9 | 148.1 | +52.9% | 0.435 | 0.328 |
| Four short prompts | 123.6 | 214.0 | +73.1% | 3.445 | 0.446 |
| Eight short prompts | 98.9 | 189.0 | +91.0% | 12.523 | 0.840 |
| Two independent 4K prompts | 57.8 | 79.5 | +37.5% | 2.348 | 2.309 |
| Two with one 4K prefix | 70.6 | 97.4 | +38.0% | 1.492 | 1.508 |
| Four with one 4K prefix | 56.1 | 89.4 | +59.4% | 3.581 | 1.546 |
| One 16K prompt | 7.9 | 10.3 | +29.7% | 5.150 | 4.239 |
| Two copying records | 203.4 | 165.3 | -18.7% | 0.676 | 0.758 |
| One stream plus one 4K read | 50.5 | 85.1 | +68.4% | 4.491 | 1.893 |
| One stream plus three 4K reads | 33.6 | 69.5 | +106.9% | 15.589 | 4.892 |
| One stream plus three shared reads | 50.0 | 97.8 | +95.3% | 8.580 | 2.322 |
| Priority chat 250 ms into a 16K read | 11.5 | 14.2 | +24.1% | 5.481 | 4.633 |
| Priority chat 1.3 s into a 16K read | 11.8 | 14.4 | +21.5% | 4.984 | 4.501 |

Four short jobs gave the highest rate in this test. With eight, every
request started within the first second in the median run. Copying was
the exception to the throughput gains. The pair dropped from 203.4 to
165.3 tokens/s. Workloads dominated by verbatim copying may benefit
from different expert placement settings.

When a short priority request arrives during a long prefill, the
long document still has to finish. The next table isolates the later
client's own wait. For the last three rows the new client or clients
join 150 ms after the original stream displays its first token. The
gap column measures the original client's longest pause between visible
events.

| Arrival | 2 slots, wait (s) | 8 slots, wait (s) | 2 slots, gap (s) | 8 slots, gap (s) |
| --- | ---: | ---: | ---: | ---: |
| Priority chat 250 ms into a 16K read | 3.269 | 0.424 | 0.045 | 0.043 |
| Priority chat 1.3 s into a 16K read | 3.665 | 0.285 | 0.085 | 0.045 |
| One stream plus one 4K read | 4.032 | 1.482 | 0.546 | 0.115 |
| One stream plus three 4K reads | 9.494 | 4.537 | 0.530 | 0.185 |
| One stream plus three shared reads | 5.876 | 1.930 | 0.460 | 0.250 |

A priority chat submitted 1.3 seconds into a 16K read waited 285 ms
for its own first visible output. The long read still determined when
both clients had started. With three independent documents arriving
during generation, the original stream's typical worst gap fell from
530 to 185 ms.

## Standard one-client benchmark

Both runs used `pyroclast-bench-v1` after the multi-agent benchmarks.
Server prompt and generation rates use their respective timed phases.
They exclude the time spent waiting for admission. These are medians
of three runs. The benchmark can stop before the output limit.

| Case | Old prompt tok/s | New prompt tok/s | Old decode tok/s | New decode tok/s | Old first token (s) | New first token (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 110 | 135 | 108.3 | 110.8 | 0.420 | 0.345 |
| prompt-4k | 3549 | 3563 | 91.7 | 97.8 | 1.226 | 1.211 |
| prompt-16k | 3143 | 3745 | 87.7 | 94.6 | 5.285 | 4.434 |

Runs `xtx-175641` and `xtx-190652` each passed all 12 quality checks
on instructions, retrieval and tool calls. The unique markers made the
new prompts one token longer (44, 4,096 and 16,360 tokens). One short
reply in each run hit the cap. On the 16K prompts the old run reached
the output cap once and the new run three times. For that reason,
prefer phase rates when comparing single-client speed.

## MTP, DFlash2 and generation without a neural drafter

All three modes started fresh with eight slots. We ran three rounds of
`bench_agents.py --marker WILLOW --limit 192 --cases solo,short,sample,four,eight,copy,mixed,join_shared`.
MTP used its default limit of three guesses. DFlash2 used `--guess 7`.
Each workload returned equal token counts across modes. MTP beat
DFlash2 in seven of the eight workloads. Neither neural drafter made a
proposal in the eight-agent case because the target rows were all in
use. Accepted draft tokens therefore cannot explain that row.

For example, the four-agent runs accepted 798 of 1,493 proposals with
DFlash2 and 630 of 775 with MTP, including repeated-text lookup. The
extra accepted tokens did not outweigh the cost of the larger drafter.

| Workload | MTP tok/s | DFlash2 tok/s | Draft off tok/s | DFlash2 vs MTP | Draft off vs MTP |
| --- | ---: | ---: | ---: | ---: | ---: |
| One short prompt | 109.5 | 81.3 | 83.9 | -25.8% | -23.4% |
| Two short prompts | 162.5 | 137.2 | 145.7 | -15.5% | -10.3% |
| Two sampled prompts | 167.9 | 137.2 | 144.1 | -18.3% | -14.2% |
| Four short prompts | 214.3 | 161.3 | 205.7 | -24.7% | -4.0% |
| Eight short prompts | 179.3 | 180.7 | 216.6 | +0.8% | +20.8% |
| Two copying records | 162.9 | 153.6 | 188.7 | -5.7% | +15.8% |
| One stream plus one 4K read | 82.5 | 68.4 | 70.9 | -17.1% | -14.0% |
| One stream plus three shared reads | 107.5 | 83.9 | 89.0 | -21.9% | -17.2% |

We kept MTP for a service that alternates between one agent and many.
It led six of the eight cases, including all the one- to four-agent
chat workloads. For a service that keeps eight workers decoding nearly
all the time, use `--draft off` at startup. This mode also led the
verbatim copy test. It can still propose tokens from the existing text
and verify them with the target. Restart the single service to switch
modes. The number of HTTP ports and the client API stay the same.

## What changed

- Each request has private sampling, grammar, attention and recurrent
  state. There are eight target rows per pass. New arrivals can join
  a batch when an answer finishes. Real inputs take priority over guesses.
- Prompts can share a common read, run in a group, or yield at a model
  layer. A suspended prefill keeps its intermediate state in GPU
  memory unless it must release the space. The RAM parking budget
  limits both this fallback and priority preemption.
- KV grows in 4,096-token pages. A fork shares full pages until a
  writer branches. Reservations guarantee room for at least one
  request to finish, even if clients omit the output limit.
- The AVX2 path groups tokens that need the same expert. The GPU batches
  attention and speculative verification, including long-context index
  selection. The target still evaluates all routed experts.
- An optional calibration file contains expert counts from 18 bundled
  synthetic prompts. The original model profile stays untouched. This
  is a startup placement hint. The server does not collect calibration
  data from incoming requests.

## Tuning decisions

The numbers in this section are exploratory runs, separate from the
three-round comparison above. They used the same machine and model
with eight slots, the tuned flags below and the 160-token calibration
unless the experiment varied those settings.

- **GPU registers.** On gfx1100 with LLVM 21.1.8, reducing the live
  tiles in the attention kernel and adjusting router loop unrolling
  eliminated compiler-reported vector register spills in `p_dot_tiles`
  (32 to zero) and `d_router_t6` (11 to zero). All 12 `d_pack_*` and
  12 `flash_*` kernels also reported zero. The vision kernel `v_dot`
  still reported 16. These counts come from the code object metadata.
- **Initial placement.** Ranking 4,897 target experts by the stock profile
  covered 39.4% of calls in a held-out synthetic generation trace. The
  160-token calibration covered 60.0%. A 512-token calibration with
  tuned settings covered 55.3%. Both the settings and the amount of
  calibration text changed. These are static coverage calculations. In
  service the placement changes as requests run.
- **Small prompts.** A scratch-size and CPU-cost sweep covered seven
  request sizes, seven settings and three repetitions each, using
  40-token caps. With a 256-row minimum allocation, lowering the cost
  from 2 to 1.1 reduced median time to first output from 140 to 122 ms
  for one short request and from 276 to 261 ms for four requests. For
  eight it went from 418 to 423 ms. The multi-slot cost now scales down
  to 55% of the per-1K setting for small batches.
- **Batch width.** On an earlier eight-slot build, we warmed the experts,
  cleared the prompt context between trials and ran eight different short
  prompts with 128-token caps twice per setting. One eight-row pass gave
  191.6 tokens/s. Capping passes at four, three and two agents gave 167.0,
  151.7 and 135.1 tokens/s respectively. We kept full passes when eight
  clients are ready, even though smaller groups leave more room for
  speculative tokens.
- **Cache turnover.** In two rounds with a four-request warmup before
  each pair, giving a prompt full weight raised exact-copy throughput
  from 209 to 235 tokens/s. It reduced throughput on ordinary document
  questions from 107 to 88 tokens/s and on the short pair immediately
  after copying from 124 to 101 tokens/s. The chosen policy caps the
  weight of a prompt chunk at 8% when multiple slots are enabled.

## Validation

- The gfx1100 build passed 122 release unit tests. Two normally ignored
  tests also passed with the real NemoChonk tokenizer, covering grammar
  masking and replay of tool history. The full Linux build compiled
  all 13 Radeon targets. Only gfx1100 was exercised on hardware.
- `tiles-test` and `beside-test` passed. At positions 60 and 3,000,
  `check` agreed on 12 of 12 best tokens at each position. The
  sampler check passed.
- The Linux equivalent of `same --at 5000` ran with a 150-second limit.
  All three temperatures matched for 200 tokens each, in both the
  control and speculative runs. The same check passed with the older
  two-slot source as the fixed input.
- With expert placement fixed, all 4,805 tokens in 62 packed lane
  comparisons matched solo runs. They included unconstrained and
  JSON-constrained generation at positions 160 and 5,000, page
  crossing from 4,090, sparse attention from 34,300, DFlash2 at 260
  and 5,000 and neural drafting disabled at 129 and 2,210.
- Under a nine-page KV budget (`--ctx 8192 --kv-budget 36864`), up to
  seven streams waited for growth. All eight streams finished 768-token
  outputs and returned their reservations.
- We tested one slot, two slots with parking disabled and eight slots.
  The eight-slot DFlash2 configuration passed concurrent tool use,
  interrupted prefill, mixed text and image follow-ups, KV admission
  and cancellation. The image tests used two mirrored pictures, unrelated
  text and four waves of requests with both MTP and DFlash2.
- On the eight-slot MTP server, all 40 API checks passed. The nine
  additional HTTP suites covered overlapping streams, priorities,
  cancellation, reader resumption, branching, KV sharing, tools, images
  and memory limits.
- A priority request interrupted eight simultaneous document reads.
  Its first visible output took 311 ms, and it completed before any of
  the readers. The scheduler preempted one slot. Every reader returned
  its own document's identifier.
- In the eight-way test with a 660-record prefix, KV used 400 MiB
  and sharing saved 560 MiB on the first pass. After eight unrelated
  documents and a return in reverse order, KV used 400 MiB and saved
  560 MiB again. In the nested branch test, all eight requests reused
  at least 4,224 tokens in each of two subsequent waves.

The seed controls the draws. A new HTTP request can still produce
different text as expert placement changes the order of CPU and GPU
floating-point reductions. The exact comparison uses identical saved
states and fixed placement. Cancellation and cross-request isolation
are also tested through the HTTP API.

## Reproduction

The two-slot baseline used port 8083 with the original profile,
`--parallel 2`, `--prefill-cpu-cost-1k 4`, `--memory 160`, `--swaps 16`
and the default belt. Its binary SHA-256 started with `c04eb840307b`.
The candidate used the source from [42d88c0](https://github.com/tuukka-miettinen/Pyroclast/commit/42d88c0f5b70eb1d1ba63514165075e26dea662c).
Its gfx1100 binary SHA-256 started with `aa4c48073b16`. Isolated tests
used loopback port 18083. The ordinary service keeps 8083 and the existing 8082 alias.
The following commands use the ordinary port. Both ports reach the
same scheduler. Use an idle server for the benchmark and stop it
before any new engine or offline model command.

```bash
source tools/env-mainframe.sh
export PYROCLAST_CHIPS=gfx1100 PYROCLAST_HOTSPOT_C=81 PYROCLAST_HUGEPAGES=1
cargo build --release
cargo test --release
common=(--ctx 262144 --threads 8 --reserve 2 --prefill-cpu-cost 64
        --prefill-flush-events 32 --prefill-stage-parts 32
        --prefill-ahead on --tail-checkpoint on)
tools/run-linux.sh expert-profile "${common[@]}" --prefill-cpu-cost-1k 4 \
  --prompts tools/calibration-prompts.txt --n 160 --out agents.eprof
tuned=(--prefill-cpu-cost-1k 2 --belt 3 --memory 320 --expert-profile agents.eprof)
tools/run-linux.sh check "${common[@]}" "${tuned[@]}" --swaps 0 --at 60,3000
timeout -k 6 150 tools/run-linux.sh same "${common[@]}" "${tuned[@]}" --swaps 0 --at 5000
tools/run-linux.sh serve "${common[@]}" "${tuned[@]}" --port 8083,8082 --parallel 8 --swaps 32
```

From a second shell, run the following commands in order after the
server becomes healthy. Choose a new output directory for each run.
Use the same markers across fresh processes and different markers
for repeats without restarting. The raw synthetic runs stay on the
benchmark host. This report includes only aggregate measurements.

```bash
out=docs/bench-results/replay-8
settings='RX 7900 XTX 24 GiB gfx1100, 5700X, 96 GiB, AVX2, 8 threads, NemoChonk MXFP4 MTP Q8_0, 262144 ctx, reserve 2, 8 slots, 64/2, events/stages 32, ahead/tail on, memory 320, swaps 32, belt 3, profile 160, hugepages, 81 C'
python3 tools/bench_load.py --marker LIME --rounds 3 --settings "$settings" --out "$out/load.json"
python3 tools/bench_agents.py --marker SPRING --rounds 3 --limit 192 --settings "$settings" --out "$out/cases.json"
python3 tools/bench.py --rounds 3 --gpu 'AMD Radeon RX 7900 XTX' \
  --cpu 'AMD Ryzen 7 5700X' --ram-gib 96 --out "$out/standard"
python3 tools/bench_summary.py --agents "$out/cases.json" --load "$out/load.json" \
  --standard "$out"/standard/*/results.json --out "$out/summary.json"
```

See [the Linux guide](../../../LINUX.md#concurrent-agents-on-one-radeon)
for runtime controls, HTTP checks and DFlash2 installation.

## What a second GPU might add

This build runs on one GPU. Plugging in a second Radeon alone gives
**no inference speedup**. The projections below assume a future
implementation that keeps additional routed experts on a second card
and runs them there concurrently with the first GPU and the CPU.

The [RX 7900 XTX](https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7900xtx.html)
has 24 GB of local memory and up to 960 GB/s of memory bandwidth.
The [RX 9070 XT](https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070XT.html)
adds 16 GB on its own device with up to 640 GB/s. The two memory
spaces remain separate. The [ROG Strix X570-E Gaming specifications](https://rog.asus.com/us/motherboards/rog-strix/rog-strix-x570-e-gaming-model/spec/)
list dual x8 operation in the CPU-connected slots. Mainframe currently
runs the 7900 XTX at PCIe 4.0 x16. Splitting the lanes could hurt
prompt workloads that stream large amounts of data from RAM.

There are 14,336 target experts, each 3.1875 MiB in this build. Their
weights alone occupy 44.625 GiB. The eight-slot MTP server reported
4,897 experts in VRAM at startup (34% of the target experts). Reserving
13–14 GiB of the second GPU for experts would add about 4,200–4,500
slots, bringing the total to roughly 63–66%. This measures capacity.
A few popular experts can handle a large share of requests. The two
GPUs would still rely on system memory, especially as KV memory grows.

### Decode throughput projections

These estimates apply to aggregate generation while the requests are
active. They exclude loading the model, reading prompts, queueing and
time spent on external tools. The wait column measures the fraction
of single-GPU decode time spent waiting for CPU experts. All gains in
the other columns are projections.

| Workload | Measured wait on 7900 XTX | Estimated gain at 30 µs per served layer | Sensitivity range |
| --- | ---: | ---: | ---: |
| One agent | 38.9% | 17% | 7–20% |
| Two agents, greedy | 30.9% | 20% | 10–24% |
| Four agents | 38.5% | 29% | 17–34% |
| Eight agents | 58.9% | 43% | 30–48% |

An instrumented copy of the eight-slot build on the same host used the
160-token profile, MTP, the tuned settings above, the marker `MAPLE`
and a 320-token generation limit. It timed GPU waits for the CPU
experts in each routed layer, over two rounds of one-, two-, four-
and eight-agent work, sampled pairs and copy tasks. The figures come
from the second round. The extra instrumentation affects timing.

For each workload we ranked distinct missing experts by their use in
the other workloads in round one, then simulated keeping the top
4,300 on the second card. For each layer we multiplied the measured
wait by the fraction of its distinct missing experts covered. We
subtracted that saving and added an assumed transfer, synchronization
and compute cost each time the second GPU was used. Estimated gain is
original decode time divided by modeled decode time, minus one.
The middle estimate assumes 30 µs of extra work on the critical path
per layer that uses the second GPU. The sensitivity range varies both
the number of additional experts and the cost of serving them. Its
endpoints use 3,600 experts at 80 µs and 4,600 experts at 15 µs. This
is a scenario range. It does not have a statistical confidence level.
With the same central assumptions, two sampled requests gained about
17% and the pair copying records gained about 10% in the model.

The 9070 XT has not been tested on this machine. Transfer overhead,
peer access, the narrower PCIe links, cache churn and load imbalance
could change the result substantially. The model assumes CPU waiting
time falls in proportion to the number of experts offloaded. Actual
gains could fall outside these ranges. Tensor parallelism would need
a different implementation and measurement.
