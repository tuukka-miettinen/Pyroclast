# Coding and tool use on Mainframe

The same 30-request coding session took **46.13 seconds** on the tuned
build, down from 53.71 seconds on the previous deployment and 52.98
seconds after merging upstream. The largest gains came from reusing a
tool list and reproducing code. Each round generated 6,089 tokens and
passed every replay check. For uncached 4K prompts, four concurrent
clients reached **4,338 new input tokens per second in total**.

All three builds ran on the same RX 7900 XTX and Ryzen 7 5700X with
the same 524,288-token limit, eight slots, MTP and expert profile.
[Full settings and reproduction](#reproduce-the-measurements) are below.
[Numeric results](metrics.json) include the per-case timings and build hashes.

## What one coding session costs

Each round of [the coding replay](../../../tools/bench_coder.py) sent
30 requests. It included fresh code, file copies, edits, a plan, tool
calls, updates to a long history and two simultaneous batches. We sum
elapsed times, counting each concurrent batch once. Reported times are
medians over three rounds. A negative change in time means less waiting.

| Measurement | Previous 0.4.2 | Merged 0.5.5 | Tuned 0.5.5 | vs previous |
| --- | ---: | ---: | ---: | ---: |
| Full replay (s) | 53.71 | 52.98 | 46.13 | -14.1% |
| Read, patch, receive mock test output and report (s) | 2.02 | 2.03 | 2.00 | -1.1% |
| Four follow-ups after the 18K file (s) | 1.41 | 1.43 | 1.41 | +0.0% |
| Two agents, file copy and new code (s) | 5.45 | 5.74 | 5.37 | -1.3% |
| Four agents, copies and new code (s) | 7.43 | 8.09 | 7.28 | -2.0% |

| Build | Round times (s) | Generated per round | Replay checks | API benchmark checks |
| --- | --- | --- | ---: | ---: |
| Previous | 53.71, 53.60, 55.08 | 6089, 6089, 6089 | 90/90 | 12/12 |
| Merged | 52.17, 52.98, 54.03 | 6089, 6089, 6089 | 90/90 | 12/12 |
| Tuned | 46.13, 45.98, 47.15 | 6089, 6089, 6089 | 90/90 | 12/12 |

The workflow plays back fixed results for `read_file`, `patch` and
`terminal`, then asks the model to report the result. File checks compare
the expected contents and indentation, allowing trailing newlines. The
open-ended cases check length and format. No generated code was executed.
These checks measure response fidelity on the fixtures. General coding ability
requires a separate evaluation.

## Prompt processing

The table shows median server prompt time in milliseconds. It excludes
network time and the rest of the answer. A reused prompt includes only
work remaining after cache reuse.

| Measurement | Previous 0.4.2 | Merged 0.5.5 | Tuned 0.5.5 | vs previous |
| --- | ---: | ---: | ---: | ---: |
| First use of tool list | 695.1 | 707.0 | 667.5 | -4.0% |
| Reused tool list | 649.9 | 658.0 | 88.7 | -86.4% |
| New Python task | 347.8 | 351.1 | 353.8 | +1.7% |
| Hermes file edit | 861.1 | 857.5 | 842.5 | -2.2% |
| Hermes file copy | 817.5 | 820.5 | 815.9 | -0.2% |
| First 18K read | 4553.0 | 4617.0 | 4559.3 | +0.1% |
| Follow-up after a test run | 219.9 | 230.2 | 233.7 | +6.3% |
| Short tool result after the patch | 142.2 | 142.7 | 139.3 | -2.0% |
| Final report after the test result | 115.5 | 115.2 | 122.9 | +6.4% |

The tuned server reused a median of 608 of 632 tokens when the tool
list stayed the same and the user question changed. With the merged
build it had to read all 632. The first request still has to read the
tools. This saving depends on an exact match of the token prefix.

### Concurrent prefill without reuse

[The concurrent prefill benchmark](../../../tools/bench_prefill.py) starts
the clients together. Each sends Python code with a distinct prefix and
asks for one output token. All runs had zero cached tokens. The token
count is the sum of fresh input across clients. The rate divides that
count by elapsed time from the first request until **all** clients see
their first token. It includes queueing, tokenization and HTTP overhead.
Each cell is a median of three rounds on the same eight-slot configuration.
The average per client is the total divided by the number of clients.
The final two columns show when the first and last clients started
receiving output on the tuned build.

| Per client | Clients | Fresh tokens | Merged tok/s | Tuned tok/s | Tuned tok/s per client | First (s) | Last (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1 | 1055 | 1671 | 1743 | 1743 | 0.61 | 0.61 |
| 1K | 2 | 2110 | 2481 | 2424 | 1212 | 0.87 | 0.87 |
| 1K | 4 | 4220 | 3766 | 4050 | 1013 | 1.04 | 1.04 |
| 1K | 8 | 8440 | 3956 | 4194 | 524 | 2.00 | 2.01 |
| 4K | 1 | 4136 | 3316 | 3528 | 3528 | 1.17 | 1.17 |
| 4K | 2 | 8272 | 3692 | 3869 | 1935 | 2.14 | 2.14 |
| 4K | 4 | 16544 | 4135 | 4338 | 1084 | 3.81 | 3.81 |
| 4K | 8 | 33088 | 3855 | 4096 | 512 | 8.06 | 8.08 |

For these 4K requests four clients gave the highest total rate. Eight
clients sent twice as many tokens, and the last client waited more than
twice as long. All four 4K medians improved relative to the merged
build. At 1K, two clients lost about 2% and eight clients had the
highest total. The first round started with a freshly loaded model.
Expert residency and temperature can change between batches. With three
rounds, small differences are uncertain. A shared document can change
this calculation substantially because matching tokens can be read once.

### Where prefill time goes

A separate run used `PYROCLAST_STAMPS=1` on each 0.5.5 build. The
clock on the GPU records elapsed time between launches, including waits.
The expert share includes work on resident, prefetched and streamed routed
experts plus explicit waits for CPU experts. It excludes shared experts,
attention and projections. Transfers can overlap other work. The streamed
interval includes computation and time waiting for PCIe. The CPU column
counts only the time the GPU had to wait for the CPU.

| Stamped tokens | Merged ms | Tuned ms | Merged expert share | Tuned expert share | Tuned CPU wait (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1027 | 673.0 | 652.6 | 71.7% | 71.6% | 266.0 |
| 4069 | 1036.0 | 1049.4 | 34.4% | 32.5% | 0.2 |
| 7969 | 1815.7 | 1798.9 | 32.4% | 28.3% | 0.2 |
| 15457 | 3469.9 | 3395.7 | 28.4% | 25.8% | 0.2 |

Each share is the median of three per-request fractions. The engine
handled two more input tokens outside the stamped chunk in each case.
For reproduction, restart with the same settings and stamps enabled,
then run [the profiling requests](profile_prefill.py). Use the server
log for the stage times. Instrumentation affects performance, so use the
uncached sweep for user-facing throughput. Every run used one GPU.

## Generation

Median decode tokens per second, excluding the first generated token.
These are the server's own timings. Positive changes mean faster generation.
For comparisons between builds, file copies and new implementations are
separate because their opportunities for speculation differ substantially.

| Measurement | Previous 0.4.2 | Merged 0.5.5 | Tuned 0.5.5 | vs previous |
| --- | ---: | ---: | ---: | ---: |
| New Python code | 107.6 | 107.9 | 110.4 | +2.6% |
| New Rust code | 154.4 | 155.4 | 160.5 | +4.0% |
| Migration plan | 107.6 | 108.9 | 110.9 | +3.1% |
| Hermes patch | 165.4 | 167.2 | 199.7 | +20.8% |
| Hermes write_file | 193.1 | 190.4 | 289.7 | +50.0% |
| Hermes file in chat | 192.5 | 193.6 | 316.7 | +64.5% |
| Repeated functions | 233.1 | 226.7 | 284.0 | +21.8% |
| Colon-numbered file | 188.3 | 312.2 | 327.6 | +74.0% |
| Unnumbered file | 195.5 | 349.7 | 335.8 | +71.8% |

Generating new implementations improved modestly. Reproducing files
benefited more. For the Hermes write request, the tuned model accepted
1,067 of 1,108 proposed tokens over three rounds. The merged build
accepted 881 of 1,323. Those totals include both MTP and copies from
the prompt. The file contents passed the same checks on all builds.

Much of the improvement for plain and colon-numbered text was already
in upstream 0.5.5. Plain file copying was about 4% slower on the tuned
build than on the merged build. The short workflow and the four turns
after the large file changed little in total. Individual follow-ups
could still take longer.

## Standard and concurrent benchmarks

[The standard benchmark](../../../tools/bench.py) ran three rounds
per build. Prefill counts newly processed tokens. The last column
counts completions ending at the output limit.

| Case | Build | Prefill (tok/s) | Decode (tok/s) | First token (s) | At output cap |
| --- | --- | ---: | ---: | ---: | ---: |
| Short | Previous | 168 | 118.3 | 0.300 | 2/3 |
| Short | Merged | 172 | 118.3 | 0.298 | 0/3 |
| Short | Tuned | 130 | 120.1 | 0.376 | 0/3 |
| 4K | Previous | 3738 | 112.5 | 1.152 | 0/3 |
| 4K | Merged | 3578 | 107.9 | 1.209 | 1/3 |
| 4K | Tuned | 3735 | 110.3 | 1.148 | 0/3 |
| 16K | Previous | 4057 | 105.4 | 4.090 | 2/3 |
| 16K | Merged | 3906 | 104.8 | 4.251 | 3/3 |
| 16K | Tuned | 3970 | 108.1 | 4.181 | 3/3 |

The short prompt was a regression. The first token arrived in a median
of 376 ms, up from 300 ms on the previous deployment. The 4K case was
close to the previous deployment, and 16K prefill was about 2% slower.
The two longer prompts improved over the merged build. Output length
varied, so use the fixed coding replay for comparing total time.

[The agent benchmark](../../../tools/bench_agents.py) uses a separate
set of prompts. The following numbers are median total generated tokens
per wall second over three groups at each load, including the time to
read the prompts. The last scenario sends two concurrent requests with
different priorities.

| Measurement | Previous 0.4.2 | Merged 0.5.5 | Tuned 0.5.5 | vs previous |
| --- | ---: | ---: | ---: | ---: |
| One agent | 106.5 | 105.1 | 107.1 | +0.5% |
| Two agents | 152.2 | 149.2 | 155.2 | +2.0% |
| Four agents | 199.6 | 202.4 | 208.6 | +4.5% |
| Eight agents | 193.1 | 187.1 | 193.9 | +0.4% |
| Shared prefix | 97.8 | 97.1 | 98.8 | +1.1% |
| Three readers join one stream | 99.5 | 97.4 | 98.2 | -1.3% |
| Foreground and background pair | 155.8 | 152.7 | 159.0 | +2.0% |

## How many agents to keep busy

**Keep eight slots available.** For these fixed-size tasks, eight busy
clients produced the most total tokens in both sweeps. Four active
clients retained 91% of peak code throughput and 92% of peak mixed
throughput. At four, a typical code stream decoded at 67.3 tokens/s,
roughly twice its speed at eight. Start around four while waiting for
a result interactively. Use more for independent background jobs where
total output matters more than the speed of one stream.

With only one worker, the code workload averaged 117.6 generated
tokens per wall second including prefill. The median decode rate
inside a single code stream was 151.0 tokens/s. This distinction
matters for short turns.

| Active clients | Code total (tok/s) | Code per stream | Code first p95 (s) | Mixed total (tok/s) | Mixed per stream | Mixed first p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 117.6 | 151.0 | 0.338 | 95.2 | 113.7 | 0.298 |
| 2 | 176.2 | 106.8 | 0.375 | 140.7 | 81.7 | 0.320 |
| 3 | 207.6 | 84.2 | 0.427 | 159.1 | 60.7 | 0.390 |
| 4 | 225.8 | 67.3 | 0.481 | 170.8 | 47.5 | 0.445 |
| 5 | 234.8 | 55.2 | 0.517 | 175.1 | 38.6 | 0.466 |
| 6 | 237.5 | 44.8 | 0.581 | 178.6 | 32.5 | 0.544 |
| 7 | 235.3 | 37.4 | 0.619 | 178.3 | 27.4 | 0.555 |
| 8 | 247.1 | 33.9 | 0.658 | 185.8 | 24.8 | 0.596 |

[The balanced sweep](../../../tools/bench_workers.py) uses a freshly
loaded eight-slot server per workload. For each width, eight batches
rotate through the prompts and starting order. Each client generates
192 tokens at temperature zero with reasoning off. Total throughput
divides all generated tokens by the sum of batch elapsed times, including
prefill. Per-stream speed is median server decode tokens per second. The
first-token p95 uses the nearest rank across requests at that width.
The code suite covers Python, Rust, TypeScript, Go, Java, C, Swift and
C++. The assistant prefix contains only an opening code fence and the
language name. The initial unseeded run stopped when a client produced a
tool call at 47 tokens. We excluded that incomplete run and restarted the
whole sweep. The mixed suite uses the eight original agent prompts.

### Configured slots versus active clients

Here we restarted the server with each slot limit. Each cell shows
combined tokens per wall second for the same set of clients. The last
column shows the median time until all eight clients received their
first token. The benchmark sent `--cases solo,four,eight --marker CANOPY`
with `--limit 192 --rounds 3` to [bench_agents.py](../../../tools/bench_agents.py)
on each fresh instance. Its fixed subsets differ from the balanced
rotation above.

| Configured slots | One client | Four clients | Eight clients | Last first token, eight clients (s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 93.1 | 103.6 | 100.0 | 13.844 |
| 4 | 93.6 | 204.7 | 177.7 | 4.906 |
| 8 | 93.3 | 202.3 | 202.4 | 0.565 |

Changing the configured limit made less than a 1% difference to
throughput with one client. Four clients were about 1% faster at four
slots than at eight. With eight clients, increasing the limit from four
to eight raised combined throughput by 14% and cut the time for the last
client to start from 4.91 seconds to 0.57 seconds. The one-slot service
had a lower first-token median for one client, 0.20 seconds compared
with 0.26 seconds at eight slots. These tests hold the prompt set fixed
within each column.

## Context limits

| Configured | Accepted input | Rejected input | Prompt tok/s | Generated | Wall (s) | Codes in order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 524288 | 524224 | 524225 | 2778 | 12 | 189.06 | 3/3 |
| 1048576 | 1048512 | 1048513 | 2124 | 12 | 494.14 | 3/3 |

We restarted with each limit and submitted one uncached synthetic archive
using [the context probe](../../../tools/context_test.py), seed 1427.
The API reserves 64 tokens beyond the formatted input. The probe checked
that one additional input token returned HTTP 400, then asked for codes
placed around 1%, 50% and 99% of the archive. Both answers ended normally.
The server reported 5 GiB and 10 GiB of KV respectively. The 1M request
ran alone and used the same FP16 cache format.

A successful retrieval on this input demonstrates capacity and three
lookups. It cannot establish general long-context reasoning accuracy.
Allow room for a useful reply and more tool calls. The normal service
limit stays at 524,288 tokens. See the [temporary 1M setup](../../../LINUX.md#occasional-1m-context-jobs)
for running a large job by itself.

## Upstream coding sample

For a separate check, we ran the six prompts in
[upstream's coding script](../2026-12-23-copies/coding.py) once per
build. Only the server address was changed to the test port. Each cell
shows completion tokens at decode tokens per second, with the number
of tool calls in parentheses. This sample uses temperature 0.6 and low
reasoning. The answers and amounts of work varied, so we exclude these
numbers from the matched replay comparison.

| Upstream task | Previous | Merged | Tuned |
| --- | --- | --- | --- |
| small edit | 161 at 86.1 (1) | 163 at 83.5 (1) | 175 at 95.0 (1) |
| several edits | 665 at 121.3 (7) | 285 at 101.5 (1) | 402 at 107.7 (1) |
| rewrite a file | 922 at 141.0 (1) | 1041 at 144.6 (1) | 974 at 149.2 (1) |
| full code in chat | 2612 at 163.2 (0) | 3028 at 174.8 (0) | 2775 at 196.5 (0) |
| new tests | 20 at 109.1 (2) | 20 at 91.7 (2) | 20 at 88.7 (2) |
| explain | 957 at 99.9 (0) | 1030 at 100.7 (0) | 1187 at 100.8 (0) |

## What changed and what stayed the same

For Hermes, the engine unpacks multiline JSON tool results and preserves
the indentation after compact line numbers. When a repeated sequence
matches a prepared file, a cursor follows verified tokens through repeated
blocks. The target model still verifies every proposed token. Updating
an existing sequence can now undo a changed suffix in the lookup index.
The tokenizer caches the token IDs of repeated pieces only within one
call, checking the bytes on every hit.

On a quiet eight-slot server, a short text suffix can go through up to
six target passes below 65,536 tokens of history and up to four passes
below 524,288 tokens. Longer histories get one pass. Another decoder or
SSD-backed experts limit this path to four tokens. The draft head receives
the intermediate hidden states. Common tool prefixes of 256 to 1,023
tokens can save an additional checkpoint before the first user message.

The CPU records the scale block boundaries when compacting nonzero
inputs to the second expert matrix. On gfx1100 the long-prompt GPU kernels
use 256 threads for 64 input tokens per group. The one-token decode kernel
fetches 16 columns at a time. No expert is omitted. The original weights,
accumulation order and FP16 KV format are unchanged.

### Alternatives tested

These are separate selection runs on Mainframe with intermediate builds.
The machine and settings below apply except where the table says otherwise.
Each pair used the same build and the same inputs. Each cell gives the
two individual wall times in seconds. A concurrent batch counts once.

| Choice | Reference | Alternative | Work per round |
| --- | ---: | ---: | --- |
| MTP with 3 guesses vs DFlash2 with 7 | 32.662, 32.758 | 37.831, 38.560 | 13 requests, 5,124 output tokens |
| 2 GiB vs 1.5 GiB VRAM reserve | 46.213, 46.580 | 45.710, 46.058 | 30 requests, 6,089 output tokens |
| General vs coding-only expert profile | 25.188, 25.285 | 25.405, 25.406 | 19 requests, 3,319 output tokens |

The first two comparisons used the same intermediate build and the
`APRIL` marker. The DFlash2 subset covered Python, Rust, patch, write,
chat, planning, two and four clients, and repeated functions. The MTP
times for this subset come from the corresponding cases in the full
replay, so the preceding cache histories differ. The smaller reserve
left only 975 MiB available in a VRAM sample. We kept the 2 GiB reserve
and MTP. The profile comparison used an earlier build, the `PETAL` marker
and 160 generated calibration tokens per prompt for each profile. It
covered tool reuse, a four-step workflow, planning, patch, write, Python,
Rust and four clients. The [coding calibration set](calibration-coder.txt)
did not improve this replay. The general profile remains in use.

## Correctness

The Mainframe release build passed 145 Rust tests. Six tests were
ignored by the default command. Two of those were also run separately
with the real NemoChonk tokenizer. The prefill and decode `check` comparisons
at 60 and 3,000 tokens agreed on all 12 best tokens at each position.
The Linux equivalent of the 150-second `same --at 5000` check matched
all 200 tokens at each of three temperatures, with and without guessing.
Packed tests matched 36 lanes across ordinary generation, JSON constraints
and the 4,096-token page boundary.

The GPU `tiles-test` and `beside-test` checks passed. With routing held on the
GPU, a 4,608-token chunk and 512-token suffix produced identical logits
on all 528 positions compared, across the full 262,144-entry vocabulary.
The changed gfx1100 kernels had zero scalar and vector register spills.
The separate vision kernel `v_dot` still had 16 vector spills, as in the
control. Mainframe ran the AVX2 path. The AVX-512 implementation was
compiled but could not be exercised natively on the 5700X.

The HTTP suite passed all 40 checks on the two loopback test ports.
Eleven additional suites covered concurrent streams, interruptions,
queued readers, interrupted batches, page sharing, branching, tool
calls, capacity, images, source copies and Hermes-style messages.
Source and Hermes checks passed with the draft head disabled. DFlash2
also passed the source, tool and Hermes checks plus eight packed lanes.

The shared Rust code was also checked with Qwen4 8-bit and 4-bit.
For both, the merged and tuned builds gave the same results at positions
60 and 3,000 and the same three 200-token text fingerprints at 5,000.
These checks used `src/server.rs` with a 131,072-token context, eight CPU
threads, 2 GiB reserved, swaps disabled and a fixed prefill CPU cost of 1.
ROCm 7.1 printed the previously observed `SharedSignalPool` warnings on
exit from standalone commands on both builds. Each successive model
loaded successfully.

## Reproduce the measurements

All measurements here used Mainframe, a single Radeon RX 7900 XTX
(24 GiB, gfx1100), Ryzen 7 5700X, 96 GiB RAM, Ubuntu 26.04, ROCm 7.1,
Rust 1.99.1 and AVX2. The model was NemoChonk Nano 95B A7B Preview
Uncensored MXFP4_MOE, with the Q8_0 MTP head, three guesses and FP16 KV.
Huge pages were enabled and the GPU hotspot target was 81 °C.

The previous build was the installed fork on `ca37613`. The merged build
was the fork on `68098a1` with upstream `2d70b11`. The tuned build includes
the changes in this report. Both 0.5.5 executables use the upstream version
number. [Numeric results](metrics.json) include the executable SHA-256
values, per-case medians, individual round totals, latency and draft counts.
The tests used synthetic messages. They did not run Hermes, Pi or any
tool the model requested.

Use one engine at a time. Stop an existing server before loading a model,
including for calibration, `check` or `same`. The calibration file was built
once from the [18 chat prompts](../../../tools/calibration-prompts.txt)
and reused unchanged.

```bash
export PYROCLAST_HOTSPOT_C=81 PYROCLAST_HUGEPAGES=1
tools/run-linux.sh expert-profile --prompts tools/calibration-prompts.txt --n 160 --out agents.eprof
tools/run-linux.sh serve --bind 127.0.0.1 --port 18083,18082 \
  --ctx 524288 --parallel 8 --guess 3 --chunk 16384 --threads 8 --reserve 2 \
  --prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --prefill-flush-events 32 \
  --prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on \
  --swaps 32 --memory 320 --belt 3 --expert-profile agents.eprof
```

Use the same benchmark clients for all three builds. For each comparison,
load the model afresh, leave the service idle and run the following
commands in order from a second shell. Set `BENCH_SETTINGS` to the machine,
build and server options, and choose a new output directory. Both server
ports are local to the test. The normal Mainframe listeners are 8083 and
8082.

```bash
base=http://127.0.0.1:18083
out=docs/bench-results/my-coder-run
settings="${BENCH_SETTINGS:?describe the machine, build and server flags}"
python3 tools/bench_coder.py --base "$base" --settings "$settings" \
  --marker APRIL --rounds 3 --strict --out "$out/coder.json"
python3 tools/bench.py --base "$base" --rounds 3 --out "$out/standard" \
  --gpu 'AMD Radeon RX 7900 XTX' --cpu 'AMD Ryzen 7 5700X' --ram-gib 96
python3 tools/bench_agents.py --base "$base" --settings "$settings" \
  --marker MAPLE --rounds 3 --limit 192 --out "$out/agents.json" \
  --cases solo,short,four,eight,shared,join_shared,priority
python3 tools/bench_summary.py --agents "$out/agents.json" --coder "$out/coder.json" \
  --standard "$out"/standard/*/results.json --out "$out/summary.json"
```

Restart the test server separately for the prefill test and each worker
sweep. Change `code` to
`mixed` for the second sweep and use a separate output file. The context
probe also needs a fresh test server for each context size. A near-limit
request can occupy the GPU for several minutes.

```bash
python3 tools/bench_prefill.py --base "$base" --settings "$settings" \
  --marker SPRUCE --rounds 3 --out "$out/prefill.json"
python3 tools/bench_workers.py --base "$base" --settings "$settings" \
  --workload code --marker MAPLE --limit 192 --out "$out/workers-code.json"
python3 tools/context_test.py --base "$base" --settings "$settings" --seed 1427 \
  --out "$out/limit-524288.json"
```
