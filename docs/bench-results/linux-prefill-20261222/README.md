# NemoChonk expert placement on the Ryzen 7 5700X

December 22, 2026. Linux 7.0.0-48-generic, Ryzen 7 5700X (AVX2), RX 7900 XTX
(24 GiB, gfx1100), 92 GiB RAM, HIP 7.1, LLVM 21, Rust 1.99.1.
NemoChonk Nano 95B A7B MXFP4_MOE with its MTP draft, native image decoding,
and the same precision and GPU settings throughout. The baseline was
`6a70095`. All servers used the same settings below.

```bash
export PYROCLAST_HUGEPAGES=1
opts=(--ctx 262144 --threads 8 --reserve 2 --chunk 16384
      --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4
      --prefill-stage-parts 32 --prefill-flush-events 32)
tools/run-linux.sh serve "${opts[@]}" --tailscale on
```

## What changed

The new `--prefill-ahead on` option lets NemoChonk copy likely experts for
the next layer while the GPU is busy. It plans one expert per 40 new
tokens, capped at 80, for chunks of 1,024 to 6,144 tokens. Existing limits
based on available slots and missing experts still apply. The option
defaults to off. A preliminary sweep showed benefits around 2K and 4K.
The same strategy did little for 8K or 16K. The profile described below
is independent of the flag.

For the matched code prompts, the combined change reduced prefill time
by 5.0% and mean time to first token by 43 ms. The profile alone helped
in the first five requests. Over the next 16 requests the combined
change reduced prefill time by 3.9%, while the profile alone was within
0.2% of the baseline.

## Matched requests

Each configuration started in a fresh server process. The combined run added
`--prefill-ahead on` to the launch command. Each ran the same
[21 requests](matched.py) using the [fixed text](../short-prefill-20261221/README.md#settings-and-reproduction)
from the earlier prefill study. Run the script from the repository root
with `--text PATH_TO_SOURCE_TXT`. The client defaults to port 8083.
The requests used loopback, concurrency one, greedy sampling, reasoning
disabled, an eight-token output limit and a different marker on each prompt.
The two trial servers listened on 18083 and 18082, with the client port
adjusted to match. The [per-request measurements](matched.csv) record
server prefill time and client time to first token (TTFT). Each run read
40,414 tokens with no prompt cache hits. Throughput divides total tokens
by total prefill time.

| Run | First five (s) | Next 16 (s) | Total (s) | Tokens/s | Mean TTFT (ms) | Correct |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 4.206 | 14.148 | 18.354 | 2201.9 | 897.4 | 21/21 |
| Profile only | 3.947 | 14.169 | 18.116 | 2230.8 | 886.3 | 21/21 |
| Profile and prefetch | 3.837 | 13.603 | 17.440 | 2317.3 | 854.3 | 21/21 |
| First baseline (build in progress) | 4.281 | 14.295 | 18.576 | 2175.6 | 908.1 | 21/21 |

A low-priority build overlapped some requests in the first baseline.
The baseline used for comparisons is the repeat after the build finished.
The first five requests illustrate startup behavior. The remaining requests
include the effect of changes in the expert cache. These are measurements
of a specific sequence on one machine.

## Reproducing the expert profile

The loader already reads `nemochonk.eprof` from the directory containing
the model shards. This file records per-layer expert counts. The engine
uses them to choose which experts to load into VRAM initially and gives
them a small weight alongside recent activity. It still runs the experts
selected by the router for each token.

To reproduce the profile, use a separate checkout at `6a70095` with the
same models, no existing profile and the server stopped. Use the same
build environment and settings as above. The collection patch is only
for the calibration build. The benchmark and server binaries omit it.

```bash
# Set evidence to this results directory in the updated checkout.
git apply "$evidence/collect.patch"
source tools/env-mainframe.sh
PYROCLAST_CHIPS=gfx1100 cargo build --release
cat docs/{USAGE,HOW-IT-WORKS,HARDWARE,MODELS,QUALITY}.md \
    src/{tok,cpu,json,run}.rs tools/bench_linux_power.py > calibrate.txt
test ! -e counts.txt || exit 1
R7_COUNTS="$PWD/counts.txt" tools/run-linux.sh bench "${opts[@]}" \
    --pp 8192 --tg 0 --rounds 3 --text calibrate.txt
python3 "$evidence/profile.py" counts.txt nemochonk.eprof
```

The calibration text has SHA-256
`3cc0a7843f71fb8065004f8a889da363b1851ea483282d2cdd104174d2cdaa7e`.
It came from project files separate from the matched prompts. The
[converter](profile.py) checks all 28 layers and ten routes per token,
then writes 512 counts per layer. For this run it recorded 6,881,280
routes from 24,576 tokens. Move the resulting file into the NemoChonk
model directory before starting the server. To undo, move the file
outside that directory and restart the server.

## Standard API benchmark

One round of `tools/bench.py` followed the matched prompts on the
[first baseline](before-standard/README.md) and [combined run](both-standard/README.md).
The client paused eight seconds before requests over 30,000 characters
for cooling. The benchmark uses different request markers on each run.
Both runs passed all 12 sanity checks. The record prompts showed little
change in prefill throughput at 4K or 16K. Both hit the 512-token generation cap.
One sample per case cannot establish a generation speed difference.

## Correctness

The release unit suite passed 76 tests with three optional tests skipped.
The unit build included gfx1100 and gfx1101 for device selection.
The release used gfx1100. With the profile in place, the server stopped
and the same options and fixed input as above, the commands were

```bash
tools/run-linux.sh check "${opts[@]}" --prefill-ahead on --at 60,1024,3000,4096 --n 12 --text "$TEXT"
PYROCLAST_SUMS=1 tools/run-linux.sh same "${opts[@]}" --prefill-ahead on --at 5000 --text "$TEXT"
```

[Prefill and decode](check.txt) agreed on 48/48 best tokens.
[Speculative and ordinary decoding](same.txt) agreed on 200/200 tokens
at each of temperatures 0, 0.7 and 1. The integrity check covered all
14,848 experts including the draft head. HIP continued to print a
SharedSignalPool warning on standalone command exit.

The speculative test compares two decoding paths within one configuration.
The 200-token continuation hashes changed from the earlier validation of
`6a70095` at all three temperatures. Expert placement can change which
computations run on CPU and GPU. Expect possible variation in wording
even with a fixed seed across configurations.

All 40 API tests passed. A temporary copy of `tools/server_test.py` used
loopback ports 18083 and 18082 with the same cooling pauses as the
previous Linux validation. The tests included requests with images,
tool calls, cancellation and retry of a 48,532-token prompt, conversation
switching and four queued requests. The maximum sampled hotspot during
the tuning and validation runs was 90°C.

The optional NemoChonk vocabulary and Qwen4 file tests also passed when
run explicitly. After deployment a two-turn request over Tailscale HTTPS
gave the expected answers, reusing 4,824 of 4,841 tokens on the follow-up.
