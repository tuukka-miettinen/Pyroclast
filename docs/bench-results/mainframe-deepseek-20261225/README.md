# DeepSeek V4.1 Flash on Mainframe

These tests used an AMD Radeon RX 7900 XTX (24 GiB, gfx1100), Ryzen 7
5700X (8 cores, 16 threads, AVX2), 96 GB DDR4 and a Samsung 980 PRO 1 TB
NVMe SSD. The host ran Ubuntu 26.04, kernel 7.0.0-48-generic, the Linux
HIP 7.1 runtime, Clang 21 and Rust 1.99.1. All clients used loopback.
Each server owned the GPU exclusively. No two models were loaded at once.

The model was the [ISTA-DASLab GSQ-RCO IQ2_XXS release](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5).
All eight downloads matched their SHA-256 digests at that revision.
The five parts, IQ4_NL Engram table, MXFP4 DSpark and BF16 projector
occupy 258,879,467,879 bytes. The table and thousands of rarely used
experts stay on the SSD. The [Linux guide](../../../LINUX.md#deepseek-v41-flash)
gives the exact download command and profile switch.

## Which mode to use

Start with `tools/mainframe-deepseek.sh` for several clients. It replaces
an idle NemoChonk process for the lifetime of the terminal session and
restores the original user service on exit. The default profile serves
eight requests with one copy of the DeepSeek model, a total of 1,179,648
KV positions and a limit of 262,144 positions per request. The pool
holds four full requests with 131,072 positions left over.

For day-to-day use, add **`--128k`**. That gives each of the eight
slots room for 131,072 positions. Reading a fresh near-limit prompt
on this machine took 3 min 17 s at 128K with the final cooling
settings and 7 min 36 s at 256K. [See the long-input results](#memory-pressure-and-long-inputs).
The limit includes space for generated tokens. A cached prompt can
start much faster.

The gain is largest for concurrent answers. For one long document, try
`tools/mainframe-deepseek.sh --128k --single`. This finished the same
128K test in 2 min 25 s. It uses the same tuned binary and one queue. In either mode, expert placement is dynamic and
DSpark is off by default. You can enable the draft model with `--dspark`.
Temperatures in this report are readings from this card under these
workloads. The launcher includes a 90°C cutoff on all three GPU sensors.

### Matched runs on Pyroclast 0.5.10

[Merged](merged) is [the updated Linux fork](https://github.com/tuukka-miettinen/Pyroclast/commit/ebe7e879d35c465f4c7549fe6943435dd83edd05).
It processes one DeepSeek request at a time. [Tuned](tuned) is [the separate
DeepSeek build](https://github.com/tuukka-miettinen/Pyroclast/commit/33210562c9457546244987777ae3d3aad2cb80fe)
with eight slots. Later changes to explicit `tool_choice: none` and
hotspot pacing past 65,536 positions address cases outside these speed
comparisons. Both servers ran from a fresh
start with the same model, host memory limit, CPU threads, 4,096-token
prompt chunks, 77°C pacing target and DSpark disabled. Only the tuned
build faults in pages in parallel before HIP registration. Complete
settings and binary hashes are in [profiles.csv](profiles.csv) under
`serial5` and `tuned5`. Both runs configured an experimental 1,048,576
per-request ceiling. The longest single request in the speed table
used about 16K input tokens. The launcher now caps a request at 256K
and keeps the multi-client pool the same size as in `tuned5`.

The table uses the median of three rounds of 80 generated tokens per
client. Throughput is total generated tokens divided by elapsed time from
the first request to the last completion, including queueing and prompt
work. “All started” measures time to the last client's first streamed
token. The same client mix can run faster overall with four clients than
with eight. The target verifies at most six rows per pass.

| Simultaneous clients | Merged tok/s | Tuned tok/s | Change | All started, merged (s) | All started, tuned (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 11.01 | 12.11 | +10.0% | 1.36 | 1.46 |
| 2 | 11.69 | 15.77 | +34.9% | 7.98 | 1.51 |
| 4 | 11.65 | 17.90 | +53.7% | 21.89 | 2.20 |
| 8 | 11.18 | 15.94 | +42.5% | 51.22 | 3.62 |

[Raw merged trials](merged/agents-core.json) · [Raw tuned trials](tuned/agents-core.json)

### Model loading and a single user

The registration measurement includes faulting in pages and pinning the
expert region. Engine load excludes stopping the previous service.
The six fixed samples generated 338 tokens in both runs. The median
generation rate excludes warm-up and prompt time. Output length alone
does not establish that the generated answers are the same.

| Metric | Merged | Tuned |
| --- | ---: | ---: |
| Engine load (s) | 52.0 | 40.9 |
| Time spent registering expert memory (s) | 19.6 | 8.9 |
| Main experts in VRAM at startup | 2008 | 1990 |
| Experts initially on the SSD only | 4511 | 4542 |
| Generation, five prompts (median tok/s) | 14.44 | 14.34 |
| Six prompts including warm-up (s) | 36.07 | 35.13 |
| Whole-drive reads for those six (GiB) | 47.09 | 40.45 |
| First token after 16,343 input tokens (s) | 19.07 | 23.20 |
| Whole-drive reads for that prompt (GiB) | 57.06 | 61.70 |
| Peak edge temperature (°C) | 64 | 64 |
| Peak junction temperature (°C) | 89 | 88 |
| Peak memory temperature (°C) | 80 | 80 |

[Single-slot run](single) uses the same binary as Tuned with
`--parallel 1` and no shared budget. Its median generation rate was
13.93 tokens/s. The 16,343-token request took **19.12 s** to start and
read 55.83 GiB. Startup took 41.1 s, with 9.0 s spent registering the
expert memory. The peak junction temperature was 88°C. This run also
passed all 12 standard checks. See `solo5` in the profile list.

The four retrieval answers had matching digests across both branches
and the single-slot run. Only two of six fixed sample digests matched
between Merged and Tuned with normal expert swapping. The checks with
fixed settings below test exact output separately.

### Independent prompts and shared prefixes

The four cases below were run once per server. For shared instructions
the first client can publish a checkpoint that the others reuse. A long
prompt arriving mid-answer starts earlier in the tuned run, though the
two answers together finish more slowly. Two copy requests also start
earlier with a loss of aggregate throughput.

| Other requests | Merged tok/s | Tuned tok/s | Last to start, merged (s) | Last to start, tuned (s) |
| --- | ---: | ---: | ---: | ---: |
| Two sampled answers | 10.43 | 13.25 | 7.54 | 2.29 |
| Four sharing a 4K-token prefix | 5.06 | 11.24 | 44.81 | 9.43 |
| One running, one joining with a 4K-token prompt | 8.96 | 8.04 | 16.08 | 12.18 |
| Two copy requests | 10.78 | 9.82 | 9.00 | 4.43 |

[Raw merged trials](merged/agents-mixed.json) · [Raw tuned trials](tuned/agents-mixed.json)

### Code prompts

Two rounds at each size requested a single output token. All prompt
tokens were fresh. Rates are the mean of total fresh tokens divided by
wall time in each round. The first and last columns for timing report
the mean delay before the first and last client, respectively, saw output.

| Clients | Total fresh tokens | Merged tok/s | Tuned tok/s | First client merged (s) | First client tuned (s) | Last client merged (s) | Last client tuned (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1068 | 250 | 298 | 4.30 | 3.88 | 4.30 | 3.88 |
| 2 | 2136 | 309 | 386 | 3.58 | 5.69 | 6.92 | 5.69 |
| 4 | 4272 | 301 | 393 | 3.44 | 10.88 | 14.35 | 10.89 |
| 8 | 8544 | 271 | 453 | 3.67 | 18.84 | 31.55 | 18.89 |
| 1 | 4188 | 501 | 526 | 8.38 | 7.96 | 8.38 | 7.96 |
| 2 | 8376 | 502 | 442 | 8.28 | 18.96 | 16.70 | 18.96 |
| 4 | 16752 | 518 | 472 | 8.09 | 35.51 | 32.34 | 35.51 |
| 8 | 33504 | 526 | 490 | 7.96 | 68.28 | 63.71 | 68.38 |

With eight 1,068-token prompts the last answer started 12.66 s earlier.
The first answer had to wait for the other prompts in the batch.
For eight 4,188-token prompts, even the last answer started 4.67 s later.
If many long, unrelated inputs arrive together, the single queue can
produce useful output sooner.

[Raw merged trials](merged/codeprefill.json) · [Raw tuned trials](tuned/codeprefill.json)

### Standard benchmark

Both runs passed 12 of 12 checks, four each for following instructions,
retrieval and tool calls. The speed tests below use one round per server
and independent random prompt markers. They describe these prompts only.
Small differences can change sign between runs.

| Standard test | Merged / tuned input tokens | Merged prompt tok/s | Tuned prompt tok/s | Merged generation tok/s | Tuned generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| short | 60 / 60 | 30.71 | 29.07 | 17.50 | 17.03 |
| prompt-4k | 4112 / 4112 | 558.00 | 603.10 | 17.21 | 17.73 |
| prompt-16k | 16376 / 16376 | 867.64 | 699.06 | 17.49 | 18.15 |

[Raw merged run](merged/results.json) · [Raw tuned run](tuned/results.json)

The [earlier eight-slot run](initial-eight) used the same launch flags
with a 512-token mixed prompt limit. Its three-round median was 17.91
tokens/s with four clients and 15.49 with eight. Its 16,343-token request
waited 23.43 s for the first token. The 2,048-token limit affects arrivals
during another answer. A separate comparison below isolates that change.

### Day-to-day 128K profile

The [routine profile](routine-128k) used the final binary, `--128k`,
eight slots, normal swaps and DSpark off. The [comparison run](control-128k)
also used eight slots. It disabled new decode swaps and raised the prompt
CPU cost from 5 to 65,536. This sends prompt experts to the GPU on this
host. These are two different settings changed together. Neither run
used the temporary changes to the cache described below.

Each started fresh with the same nine startup checks, six fixed samples,
one 64-token round of the five client scenarios, a standard speed run
with all 12 quality checks, and four retrieval prompts. Each server used
77°C pacing with the same 90°C cutoff. The standard test uses a new
random marker. The fixed samples and the client scenarios use the same
markers. Client throughput includes prefill and queueing.

| Metric | Routine | Comparison |
| --- | ---: | ---: |
| Standard checks passed out of 12 | 12 | 12 |
| Generation, five fixed samples (median tok/s) | 13.68 | 11.73 |
| Time for six fixed samples (s) | 35.73 | 38.67 |
| Tokens in six samples | 338 | 338 |
| 4K prompt (tok/s) | 612 | 550 |
| Generation after 4K (tok/s) | 17.09 | 12.69 |
| 16K prompt (tok/s) | 703 | 655 |
| Generation after 16K (tok/s) | 18.36 | 14.40 |
| 16,343-token retrieval, first token (s) | 23.40 | 23.98 |
| Four clients, aggregate tok/s | 19.09 | 15.49 |
| Eight clients, aggregate tok/s | 17.24 | 14.45 |
| Eight clients, all started (s) | 3.25 | 3.01 |
| Peak junction (°C) | 88 | 89 |

Both runs passed all 12 quality checks. The routine settings gave more
tokens per second in this trial. The other profile started all eight
streams about 0.24 s earlier. For routine chats we kept the faster
generation. Neither configuration promises identical text across restarts.

See `usual128i` and `control128i` in the [launch records](validation.json)
for the exact settings, binary digest and thermal measurements.

### Reproducing the comparison

All paths below start in the root of this worktree. Build
`target/release/pyroclast` here and a second executable from `ebe7e87`
in another worktree. Both runs use the guard from this branch. Leave
the regular server stopped for a manual comparison. To try the tuned
profile alone, the launcher in the Linux guide handles the switch.

```bash
source tools/env-mainframe.sh
export PYROCLAST_HUGEPAGES=0
unset PYROCLAST_EXPERT_PROFILE PYROCLAST_PARALLEL
common=(serve --bind 127.0.0.1 --port 18083,18082 --model deepseek
        --threads 8 --reserve 2 --ram 82 --park 1 --ctx 1048576 --chunk 4096
        --prefill-cpu-cost 5 --draft off)
# Choose one run. Point MERGED at the executable built from ebe7e87.
PYROCLAST_DEEPSEEK_PREFAULT=0 python3 tools/deepseek_guard.py -- \
    "${MERGED:?set MERGED to the other pyroclast binary}" "${common[@]}" --parallel 1
# Stop the first server before starting this one.
PYROCLAST_DEEPSEEK_PREFAULT=1 python3 tools/deepseek_guard.py -- \
    target/release/pyroclast "${common[@]}" --parallel 8 --kv-budget 1179648
```

The client first checked both ports, simple arithmetic, streaming,
a tool call, constrained JSON and a synthetic red and blue image.
This pays the one-time loading cost of the picture reader before
measuring text. The same client scripts then ran in this order on each
freshly started server. No caches were flushed between prompts.
The standard benchmark adds a random marker to prevent prefix reuse.
The fixed samples, retrieval prompts and concurrent runs use matching
markers across the two servers.

```bash
base=http://127.0.0.1:18083
dir=docs/bench-results/mainframe-deepseek-20261225
out=$(mktemp -d)
# Set RUN to merged or tuned to label this machine's repeat.
settings=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"])' \
    "$dir/${RUN:?set RUN to merged or tuned}/agents-core.json")
client=(--base "$base" --settings "$settings")
python3 "$dir/sample.py" "${client[@]}" --out "$out/sample.json"
python3 tools/bench_agents.py "${client[@]}" --out "$out/agents-quartet.json" \
    --marker "mainframe deepseek quartet" --cases solo,short,sample,four,eight --limit 64 --rounds 1
python3 tools/bench.py --base "$base" --rounds 1 --gpu "AMD Radeon RX 7900 XTX" \
    --cpu "AMD Ryzen 7 5700X" --ram-gib 96 --out "$out/bench"
python3 "$dir/sample.py" "${client[@]}" --retrieval --out "$out/read.json"
python3 tools/bench_agents.py "${client[@]}" --out "$out/agents-core.json" \
    --marker "mainframe deepseek core" --cases solo,short,four,eight --limit 80 --rounds 3
python3 tools/bench_agents.py "${client[@]}" --out "$out/agents-mixed.json" \
    --marker "mainframe deepseek mixed" --cases sample,fanout,mixed,copy --limit 64 --rounds 1
python3 tools/bench_prefill.py "${client[@]}" --out "$out/codeprefill.json" \
    --marker "mainframe deepseek code" --rounds 2
```

The 64-token quartet is a screening run. The headline throughputs
come from the three 80-token rounds. They include queueing and prompt
processing. `both_started` in the raw files measures how long the last
client in the group waited for its first streamed token. The single
request generation rates drop prompt time. Drive reads use the entire
NVMe device, so other programs can contribute to the count.

### When a prompt arrives mid-answer

A separate test varied the maximum amount of prompt work between
decoding steps. Each pass over the layers may reread experts from the
SSD. A larger chunk reduces the number of such passes. A smaller one
limits the delay for a stream already in progress.

The first three cases submit new prompts 150 ms after the first token
of a 128-token answer. Incoming prompts ask for 64 tokens each. The
last case submits an urgent short request 250 ms into a 16K prompt,
before generation begins. Each row is the mean over two rounds. Times
start at the incoming client's own submission for TTFT, and at the
original client's submission for total wall time. The gap column is the
largest pause between streamed chunks for the original answer in each
round, averaged over both rounds.

| Incoming work | Limit (tokens) | Last newcomer TTFT (s) | Existing stream gap (s) | Total wall (s) |
| --- | ---: | ---: | ---: | ---: |
| One 4K prompt | 512 | 18.98 | 2.56 | 29.09 |
| One 4K prompt | 2,048 | 8.10 | 3.97 | 20.60 |
| Three independent 4K prompts | 512 | 44.09 | 2.38 | 57.63 |
| Three independent 4K prompts | 2,048 | 27.72 | 4.77 | 44.08 |
| Three 4K prompts with a common prefix | 512 | 22.60 | 2.44 | 37.76 |
| Three 4K prompts with a common prefix | 2,048 | 10.32 | 4.04 | 26.05 |
| Short priority request during 16K input | 512 | 7.52 | n/a | 30.51 |
| Short priority request during 16K input | 2,048 | 7.19 | n/a | 29.28 |

The 2,048-token limit reduced the wait for new work in all three
mid-answer cases. The tradeoff was a longer pause for the existing
answer. The longest observed gap for that client grew from 2.77 s to
5.17 s. The shared-prefix case also reused more tokens across requests,
8,122 per round compared with 7,168. This is an end-to-end comparison
of what the scheduler actually did. The other cases had no cache hits.

DeepSeek now takes up to 2,048 prompt tokens per turn when experts
are on the SSD and another request is decoding. If the running stream
has higher priority than the new prompt, the cap stays at 512.
The main prompt chunk remains 4,096 when no one else is decoding.
Neither cap is a bound on elapsed time. The 512-token build reached
87°C at the junction and the 2,048-token build reached 86°C.

Each limit used a fresh server with the tuned flags. See the raw
[512-token results](turn-512/agents-join.json) and
[2,048-token results](turn-2048/agents-join.json).
After the same startup probes, use this client once per build.

```bash
python3 tools/bench_agents.py "${client[@]}" --out "$out/agents-join.json" \
    --marker "mainframe deepseek join" --cases mixed,join,join_shared,late --limit 64 --rounds 2
```

### Correctness checks

Four gfx1100 kernels that read or write compressed keys can now address
non-contiguous pages. The GPU test compares a mapped pair of pages
separated by a gap with the same data in contiguous storage. This
covers `d_latent`, `d_score`, `d_attn` and `p_attn`. The two builds
produced identical instruction and constant sections for all 130
non-DeepSeek code objects across the 13 compilation targets. None of the
136 DeepSeek kernels on gfx1100 reported a VGPR spill. Compiling a target
does not establish that it runs on that card. Only the 7900 XTX was used.

The following checks use DSpark and disable decode swaps with
`--swaps 0`. The CPU and GPU can round experts differently. Changing
expert placement can affect generation even at zero temperature.
The reference and draft comparison starts from the same prompt state.

* At positions 60 and 3,000, prompt and incremental evaluation chose the
  same top token in 11 of 12 and 12 of 12 comparisons, respectively.
  The mean KL divergences were 0.004182 and 0.000884. At both positions
  all **decode** comparisons at widths 2–6 agreed bit for bit. The prompt
  kernels and single-token kernels can round differently.
* After a 5,000-token input, control and speculative output matched for
  all 200 tokens at each of temperatures 0, 0.7 and 1.
* Four requests starting at 160 and 4,090 tokens and eight with unequal
  prompt suffixes starting at 128 tested the page boundary, frequency and
  repetition penalties, and pause and resume. The reference and packed
  runs matched on 590 of 590 generated tokens.

These commands use a separate engine for each check. Stop any running
server first. Run from the repository root in the Linux build environment.
The input to `same` is the concatenation of the merged branch's two source
files, 318,718 bytes with SHA-256
`58c71a8194348ca939195690f80c44d573974e5151cf8f9ed578fc9966f78820`.

```bash
source tools/env-mainframe.sh
export PYROCLAST_HUGEPAGES=0 PYROCLAST_DEEPSEEK_PREFAULT=1
sample=$(mktemp)
git show ebe7e87:src/engine.rs > "$sample"
git show ebe7e87:src/nemochonk/graph.rs >> "$sample"
guard=(python3 tools/deepseek_guard.py --target-c 74 -- target/release/pyroclast)
common=(--model deepseek --threads 8 --reserve 2 --ram 82 --park 1 --chunk 4096
        --prefill-cpu-cost 5 --swaps 0)
pair=(--text "$sample" --frequency 0.12 --repeat 1.03)
"${guard[@]}" deepseek-test
"${guard[@]}" check "${common[@]}" --ctx 262144 --at 60,3000
"${guard[@]}" same "${common[@]}" --ctx 262144 --text "$sample" --at 5000 --n 200
"${guard[@]}" same "${common[@]}" "${pair[@]}" --ctx 262144 --parallel 4 --at 160,4090 --n 48
"${guard[@]}" same "${common[@]}" "${pair[@]}" --ctx 131072 --parallel 8 --at 128 --n 44 --tails on
# Keep "$sample" for the score comparison below.
```

#### Comparing separate launches

The [command-line records](cli.json) use the merged build as the
reference. For `check`, the reference read the exact source sample
embedded in the revised binary. Both printed the same mean and worst
KL divergences, top-token counts and bitwise agreement across decode
widths. Here is how to provide that input to either build from a
checkout of this branch.

```bash
check_input=$(mktemp)
cat src/engine.rs src/nemochonk/graph.rs src/nemochonk/model.rs src/server.rs src/grammar.rs > "$check_input"
"${guard[@]}" check "${common[@]}" --ctx 262144 --at 60,3000 --text "$check_input"
rm -- "$check_input"
```

The peak temperature across all sensors in these DeepSeek checks was
81°C. The three 200-token outputs agreed within each process, including
the repeat without guessing. With the same `--text` and `--swaps 0`,
the fingerprints **differed across processes**.

| Temperature | Merged | Revised |
| ---: | --- | --- |
| 0 | `2cff54df` | `8d2bc4e7` |
| 0.7 | `0d390260` | `1ff09efd` |
| 1 | `deba3690` | `f6e2bdc8` |

We then compared the next-token scores themselves. For the same first
5,000 input tokens, each run evaluated 16 given continuation tokens
one at a time. This avoids comparing different continuations once
answers diverge. There were 129,280 possible outputs per position. The
first four launches ran merged, revised, revised, merged, with decode
swaps off and the profile's usual CPU cost of 5. The last two used
65,536, high enough for this GPU to perform every prompt expert
calculation. This diagnostic leaves the weights and target precision
unchanged.

| Comparison | Identical score rows | Same top token | Mean KL |
| --- | ---: | ---: | ---: |
| Merged launch 1 vs 2 | 0/16 | 16/16 | 0.000038 |
| Revised launch 1 vs 2 | 0/16 | 15/16 | 0.001794 |
| Merged vs revised, first pair | 0/16 | 16/16 | 0.001317 |
| Merged vs revised, second pair | 0/16 | 15/16 | 0.003694 |
| Merged vs revised, GPU prompt experts | 16/16 | 16/16 | 0 |

In the last pair **all 2,068,480 FP32 values matched byte for byte**.
With the regular CPU cost, even two launches of the same executable
produced different scores. Setting `--swaps 0` alone does not pin the
assignment of prompt experts. Which experts have arrived from the
SSD can affect whether the CPU or GPU computes them. This comparison
supports that explanation without isolating every source of variation.
[Score file hashes and statistics](scores.json)

To check the last pair, keep the `common` flags above but change
`--prefill-cpu-cost 5` to `--prefill-cpu-cost 65536` and use the same
input on both builds. Set `PYROCLAST_DEEPSEEK_PREFAULT=0` for the
merged binary. Keep the temporary sample until both tests finish. Run the tokenizer
only once with the server stopped.
The leading 0 is the DeepSeek beginning-of-text token.

```bash
scores=$(mktemp -d)
"${guard[@]}" tokens --model deepseek --file "$sample" --n 10015 |
    python3 -c 'import sys; v=sys.stdin.read().strip().split(","); print(",".join(["0"]+v[5000:10015]))' > "$scores/test.ids"
"${guard[@]}" logits "${common[@]}" --ctx 262144 --ids "$scores/test.ids" \
    --from 5000 --mode decode --out "$scores/out"
sha256sum "$scores/out.decode"
# Remove "$sample" after the comparisons below.
```

#### Longer generations and expert placement

The 16 score rows above used the same continuation. That measurement
does not guarantee repeatable long generations. At a CPU cost of 65,536
and with decode swaps off, the two unmodified builds still produced
different 200-token fingerprints. Within each process, the control and
draft runs still matched all 600 tokens.

To isolate changes in expert placement, we made two temporary copies of
the source, one per build. Each reused its own compiled gfx1100 code.
In both copies, the `if cand > 0` branch in `src/engine.rs` that keeps
experts from the prompt staging ring was disabled. The `rebalance` call
in `end_chunks` was given zero instead of `(n / 16).min(1200)`. This
kept the test from moving more experts into GPU slots at the end of the
prompt. The same 5K input, 200-token output length, GPU prompt calculation,
DSpark and zero decode swaps were used throughout.

| Temperature | Merged, regular cache | Revised, regular cache | Merged, fixed cache | Revised, fixed cache |
| ---: | --- | --- | --- | --- |
| 0 | `45a0c311` | `38796027` | `e09f1cd4` | `e09f1cd4` |
| 0.7 | `4b5ce023` | `9e8e8663` | `b3adb527` | `b3adb527` |
| 1 | `56793c74` | `10841e77` | `05280f37` | `05280f37` |

All three cross-build fingerprints matched after controlling placement.
On the revised executable the complete run took 239.5 s with the
diagnostic changes, compared with 193.6 s without them. That includes
model loading and three generations per temperature. The two sets of
answers can have different draft acceptance rates. This experiment
supports the role of cache placement and CPU/GPU rounding. The diagnostic
changes are absent from the launcher and release binary. The
[CLI summary](cli.json) records the hashes and settings for both pairs.

#### Other models

As a check on the change to memory registration, we also ran Qwen4
UD-Q8_K_XL. Both builds used `PYROCLAST_STAMPS=1 PYROCLAST_PACE=1`,
77°C pacing, the same source file as `same` above, and
`bench --model qwen4 --threads 8 --reserve 2 --chunk 4096 --ctx 32768 --pp 4096 --tg 8 --rounds 4`.
All four saved outputs matched byte for byte. The mean GPU time in
`router, route` was 10.45 ms before and 10.50 ms after. Prompt rates
ranged from 3,627 to 4,832 tokens/s before and 3,565 to 4,903 after,
including the first prompt in each run. Both runs were standalone
command-line processes. Their hotspot peaks were 82°C and 81°C.
The [run data](cli.json) give each round.

The [NemoChonk checks](cli.json) on the DeepSeek branch used the
existing Mainframe expert calibration and eight-slot settings. Decode
widths 2–8 were bitwise identical. The prompt path and decode path
chose the same best token in 24 of 24 comparisons. Guessing reproduced
the control text for 200 tokens at each of three temperatures. Eight
packed requests with different suffixes reproduced 378 tokens and
resumed successfully. The server passed 50 HTTP checks and all nine
concurrency checks, with an 88°C peak. Eight tool results stayed
private across simultaneous requests. Four waves of eight agent
requests and both Responses API checks passed too. These runs
check compatibility. They do not measure a speed change in NemoChonk.

The Linux HIP runtime sometimes printed a `SharedSignalPool` leak
warning at process exit, also seen on the merged build. Each test
waited for the preceding process to exit before loading another model.

### Server checks

The [validation summary](validation.json) contains the launch settings,
binary hash, check counts, failures and GPU guard records. The tests used
the same two loopback ports as the speed tests. For the standard HTTP
test we replaced port numbers 8083 and 8082 by 18083 and 18082 in a
temporary copy of the test script.

The [tool-choice fix](https://github.com/tuukka-miettinen/Pyroclast/commit/64abe7cd82aec2740ae8a1ce5f572fcd16102038)
is included in all three runs below. `http5g` and `http5gs` used
the earlier 1M ceiling. `http5i` tested the final binary with the
new 256K limit and the same 1,179,648-position pool.

| Run | DSpark | [HTTP checks](../../../tools/server_test.py) | Mixed Pi and Hermes | Junction peak |
| --- | --- | ---: | ---: | ---: |
| http5g | Off | 50/50 | 32/32 | 87°C |
| http5gs | On | 50/50 | 32/32 | 87°C |
| http5i | Off | 50/50 | 32/32 | 87°C |

A separate startup probe in `http5i` still expected 1,048,576 positions
and stopped after its first two checks. The server correctly reported
262,144 on both ports. With that assertion corrected, a fresh run
(`smoke256i`) passed all nine checks with identical server settings,
including streaming, structured output, a tool call and a two-colour
image. Its peak junction temperature was 73°C.

Each server in the table processed four waves of eight concurrent requests across
ports 18083 and 18082. Each wave mixed automatic calls, a forced tool,
tools explicitly disabled and a required JSON schema. The clients used
different paths, histories and priorities. Four additional requests per
server checked a previous tool result with tools now disabled, with
and without a reasoning budget. All returned the requested file path
as text.

In the earlier run `plainjobs5`, an agent received another tool call
after it set `"tool_choice": "none"`. Hiding the schemas still left
the previous call as an example. DeepSeek uses a special DSML marker
after the ordinary less-than sign. The server now masks that marker for
a text-only turn. Masking alone allowed imitation tags in plain text,
so a DeepSeek chat with earlier tool results also gets a short reminder
when it explicitly disables tools. The [mixed-mode test](../../../tools/agent_modes_test.py)
now rejects those imitations too.

The initial `plainapi5d` run passed 49/49 HTTP checks and `dsapi5d`
passed 48/49. The latter produced invalid Python in one proposed file
argument at temperature 0.7 with seed 1. It escaped the quotes of the
opening docstring. This happened once without DSpark too. In a separate
[six-request replay](tool-syntax.json), five proposed files compiled,
including both attempts at temperature zero. The order was temperature
0.7 with seed 1, zero with seed 1, 0.7 with seeds 3, 7 and 1, and zero
with seed 1. The input and tool definitions were those of the FizzBuzz
check in `server_test.py`.

DeepSeek tool arguments marked as strings are literal. Stripping
backslashes in the server would change valid file contents too. Review
generated patches and check syntax before use. The tool test compiled
the proposed content to check syntax. It never executed generated code
or called a tool.

All three runs passed the separate Responses API checks with different
schema constraints, IDs and reasoning limits in one batch. The observed
reasoning counts were 0, 7, 3 and 0, as requested. In the initial runs, both also passed
eight simultaneous tool calls with private results, two simultaneous
image inputs alongside up to six text requests, and page sharing and
restoration. After all slots had been used, both reused 2,649 tokens
and read just eight from a follow-up with changed instructions.

With DSpark off and the original 1M ceiling, the capacity check admitted eight requests
and queued the ninth at 1,077,248 reserved positions. An urgent request
ran and all reservations were released after disconnect. Three further
eight-client waves with branching prefixes passed.

#### Scheduling and repeated requests

A separate [concurrency test](../../../tools/concurrency_test.py)
compares a sampled answer in a pair with a solo replay of the same
request. The default profile returned a different JSON list of fictional
titles. The same check also failed with DSpark enabled in an earlier run.
By default the engine can swap up to 16 experts per step during decode.
CPU and GPU arithmetic can round differently. The expert locations also
depend on earlier traffic.

For a repeatability check, use `tools/mainframe-deepseek.sh --no-swaps`.
This sets `--swaps 0` for generation and costs throughput. Prompt
processing can still move experts. These results do not guarantee
identical text for arbitrary histories.

With decode swaps disabled, **all nine concurrency checks passed on
both profiles**. The tests covered paired generation with penalties,
late arrivals, cancellation with a shared system message, independent
documents past 4,096 tokens, seeded samples and JSON, shrinking batches
and priority handling. A high-priority request interrupted a full group
and finished in 3.83 s without DSpark and 4.89 s with it. The paused
JSON request then reproduced its uninterrupted answer exactly in both
runs. Peak junction temperatures were 85°C and 82°C respectively.

### Coding and tool use

The [coding replay](../../../tools/bench_coder.py) used the build with
the tool-choice fix and the earlier 1M ceiling. The longest replay input
was well below the new 256K ceiling. The two profiles used one fresh
server each, the same marker and normal expert swaps.
It uses synthetic tool results. The edit and copy checks compare actual
tool arguments, including whitespace. The Python and Rust generation
checks look for a language-specific marker and enough text to reach the
output cap. They cannot establish that the generated modules work.

Times are wall seconds for each request or sequence. The four parallel
jobs count once from submission until all four finished. Both runs had
zero unrelated generated tokens and peaked at 86°C at the junction.

| Replay | Checks, DSpark off | Checks, DSpark on | DSpark off (s) | DSpark on (s) |
| --- | ---: | ---: | ---: | ---: |
| Read a 20K-token file, then four follow-ups | 5/5 | 5/5 | 39.79 | 40.16 |
| Six separate file lookups | 6/6 | 6/6 | 32.72 | 34.18 |
| Four-step tool workflow | 4/4 | 4/4 | 18.17 | 18.54 |
| Exact change to an existing function | 1/1 | 1/1 | 20.24 | 22.63 |
| Exact file copy | 1/1 | 1/1 | 27.88 | 25.52 |
| Generate Python, capped at 320 tokens | 1/1 | 1/1 | 22.23 | 24.61 |
| Generate Rust, capped at 320 tokens | 1/1 | 1/1 | 21.02 | 21.32 |
| Two file copies and two new modules in parallel | 4/4 | 4/4 | 94.13 | 99.77 |
| **All** | 23/23 | 23/23 | 276.18 | 286.74 |

The drafter helped the isolated copy. The whole replay took about 3.7%
less time with it disabled. Only one paired run is shown. With DSpark
off there were 1,990 main experts in VRAM at startup and 4,542 only on
the SSD. With DSpark on these numbers were 1,704 and 4,868.

[Raw default results](coding/coder.json) · [Raw DSpark results](coding-dspark/coder.json)

To reproduce, start the launcher with `--test-ports`, once per profile.
Set `dir`, `base` and `out` as above and use a new output directory for
each run. Set `profile=coding-dspark` with `--dspark`.

```bash
profile=coding
settings=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["settings"])' \
    "$dir/$profile/coder.json")
python3 tools/bench_coder.py --base "$base" --settings "$settings" --out "$out/coder.json" \
    --marker FROST --cases history,tools,workflow,patch,write,python,rust,quad --rounds 1 --strict
```

### Memory pressure and long inputs

The [pressure test](../../../tools/pressure_test.py) ran the default
profile with `--ctx 8192 --kv-budget 36864`. Nine 4,096-position pages
were available to eight clients. Every client crossed one page boundary
and completed 768 output tokens, 6,144 in total. Up to three clients
waited for space. The pool stayed within its limit and released all
reservations. The hotspot peaked at 83°C.

The [context test](../../../tools/context_test.py) inserted three
random eight-digit codes into a synthetic archive at about 1%, 50%
and 99%. The seed was 1427. Each server started fresh. The API reserves
64 positions for a response, so the first rejected input is 63 tokens
short of the context length. The first run used `--ctx 131072` and
`--kv-budget 1048576`. The 256K test used `--ctx 262144` with
`--kv-budget 1179648`. Separate exploratory tests used the latter
budget with `--ctx 1048576`. Each had eight slots with a single active request, DSpark off and normal swaps.
The client checked that no prompt tokens were cached and no other
requests contributed to generation.

On the [first build with the tool-choice fix](https://github.com/tuukka-miettinen/Pyroclast/commit/64abe7cd82aec2740ae8a1ce5f572fcd16102038),
128K passed. At 1M the guard stopped the server after roughly 291 s
of prompt work when the GPU junction reached 90°C. This run produced
no answer. The service recovered. The raw record is `1m-initial`.

The [revised Linux pacing](https://github.com/tuukka-miettinen/Pyroclast/commit/10baa2190ad8eecd1b1d4ee30f6f056bec59f4e3)
applies to DeepSeek with the hotspot controller enabled. A prompt
chunk of 512 or more rows that crosses position 65,536 or starts
beyond it uses a target of at most 70°C for that chunk. The engine
samples between groups of at most 1,024 rows inside long attention
layers. This can add latency. The other chunks still use the launch
target of 77°C. The independent shutdown threshold remained at 90°C.
This completed 256K. At 1M the guard again stopped the server at
90°C after roughly 21 minutes of prompt work, around three fifths
of the way through the input. The second stopped run is recorded
as `1m-256k-pacing`. The usual NemoChonk service returned after each
stop.

The [next revision](https://github.com/tuukka-miettinen/Pyroclast/commit/83f150ca2b08d5d098ee64d4f16e481dcf97c3d4)
keeps the same targets, kernel sizes and order. When one prompt goes
past position 262,144 in a chunk of at least 512 rows, the controller
can also pause after each 512-row block and between search batches
with at least 65,536 scores per row. It checks at intervals as short as
8 ms and allows up to 75% idle time in those sections, up from 50%.
These changes apply only to DeepSeek on Linux with pacing enabled.
The final exploratory 1M attempt was stopped manually during prefill
with 164 of 256 pages allocated. The guard reported an 86°C peak
and no temperature fault. It produced no answer. Only the two limits
below have a completed end-to-end retrieval test. The launcher offers
those two limits.

| Context | Input | First rejected | Wall (s) | Prompt tok/s | Codes | Drive reads (GiB) | GPU junction (°C) | SSD composite (°C) |
| ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 131,072 | 131,008 | 131,009 | 178.1 | 741 | 3/3 in order | 476.7 | 86 | 66.85 |
| 262,144 | 262,080 | 262,081 | 456.2 | 577 | 3/3 in order | 589.1 | 85 | 63.85 |

Wall time includes generation. Prompt speed uses the server timing.
The drive counters cover all reads from the device during the test.
In addition to the GPU guard, the test client watched the NVMe drive
once per second and would stop on a thermal alarm, a composite reading
of 76°C or a reading of 82°C on any sensor. The normal launcher uses
the GPU guard. [Raw measurements](context.json)

This tests the input limit and three lookups within highly repetitive
text. It does not measure comprehension of a codebase or the accuracy
of answers to general long-document questions.

To run the 256K test, start the launcher with `--test-ports` and leave
the server idle. For the shorter test add `--128k` and change `256k` to
`128k` below. Use the same `dir`, `base` and a fresh `out` as in the
other examples.

```bash
settings=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["256k"]["context"]["settings"])' \
    "$dir/context.json")
python3 tools/context_test.py --base "$base" --settings "$settings" --out "$out/context.json" --timeout 1800
```

#### Reading one large document

The [128K runs](context-128k.json) used the final binary, the same
uncached archive as above and one active request. Both rejected the
first oversized input at 131,009. The eight-slot run reserved a total
of 1,048,576 positions. The single-slot run had no shared pool. The
initial 178.1 s measurement above predates the new pacing policy.
The [256K single-slot trial](context-256k-single.json) used the same
final binary and rejected 262,081 input tokens. The eight-slot 256K row
repeats the measurement above with the preceding build. The last change
to the engine only adds pacing above 262,144 positions.

| Profile | Input | Wall (s) | Prompt tok/s | Codes | Drive reads (GiB) | GPU junction (°C) | SSD composite (°C) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 128K, eight slots | 131,008 | 197.3 | 668 | 3/3 in order | 352.6 | 86 | 67.85 |
| 128K, one slot | 131,008 | 145.1 | 912 | 3/3 in order | 282.6 | 85 | 66.85 |
| 256K, eight slots | 262,080 | 456.2 | 577 | 3/3 in order | 589.1 | 85 | 63.85 |
| 256K, one slot | 262,080 | 334.5 | 787 | 3/3 in order | 478.5 | 85 | 66.85 |

The single-slot 128K run saved 52.2 seconds (26%) and read about
70 GiB less from the drive. At 256K it saved 121.7 seconds (27%).
The single queue is a good choice if only
one client needs this machine. For multiple agents the multi-slot mode
can start more than one answer at a time. These are single trials,
so small differences need repeated measurements.

### Switching between the two models

These [launch tests](launcher-limits.json) used the final binary. Each run
checked that exactly one engine was present, confirmed the context length
and page budget, rejected an overlong request and a second launch, and
answered a short arithmetic question. Ctrl+C restored the original
NemoChonk service. All times start on the host. Readiness requires
both ports to be healthy. Each row represents one session.

| Launcher options | Ports | Limit | Slots | First rejected | DeepSeek ready (s) | NemoChonk restored (s) | Peak junction |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `--test-ports --128k` | 18083 and 18082 | 131,072 | 8 | 131,009 | 43.15 | 33.05 | 67°C |
| Default | 8083 and 8082 | 262,144 | 8 | 262,081 | 43.25 | 32.80 | 66°C |
| `--test-ports --128k --single` | 18083 and 18082 | 131,072 | 1 | 131,009 | 43.26 | 33.05 | 66°C |

#### Earlier recovery tests

The [foreground launcher](../../../tools/mainframe-deepseek.sh) was tested
on [the build before the long-input pacing change](https://github.com/tuukka-miettinen/Pyroclast/commit/64abe7cd82aec2740ae8a1ce5f572fcd16102038)
with the earlier 1M ceiling and the original NemoChonk 0.5.5 user service
(eight slots, 524,288 tokens). All timings below are single runs measured
from a terminal on the server. They exclude SSH connection setup.
Readiness requires a healthy DeepSeek response on both specified ports.
Restoration requires the original user service and both NemoChonk
endpoints. A second launcher could not take the lock in any of these
runs. Each live trial also verified a short answer and the model ID,
slot count, context limit and shared budget.

| Launcher options | End of session | DeepSeek ready (s) | NemoChonk restored (s) |
| --- | --- | ---: | ---: |
| Default, ports 8083 and 8082 | Ctrl+C | 43.23 | 33.30 |
| `--test-ports --single` | Ctrl+C | 43.31 | 32.80 |
| `--test-ports` | Terminal closed unexpectedly | 43.25 | 33.20 |

Two more trials on the test ports exercised the standard termination
signal and a hangup signal. The second used `--dspark --no-swaps`.
Both verified the model list, streaming, a tool call, constrained JSON,
vision and restoration. On the usual ports the running service's
Tailscale option was preserved. The test only contacted loopback.
See [switching.json](switching.json) for the recorded options and peaks.
Closing the terminal also closes its log, so that run has no final
temperature report.

### How the profile was selected

[Screening runs](profiles.csv) include every launch setting, executable
SHA-256, full-drive read counts for the six samples, startup times and
observed GPU peaks. Empty retrieval fields mean the extra retrieval
sequence did not finish or was not requested. The initial runs used
0.5.9. Only the comparison on 0.5.10 is used for the final recommendation.

* `base1` used the default 16,384-token chunk and requested transparent
  huge pages. Page registration alone took 107.2 s. The independent
  90°C guard stopped the long prompt. With 4,096-token chunks, a 74°C
  pacing target and huge pages off, `safe1` completed all three
  benchmark lengths. It used DSpark, eight CPU threads, one slot,
  `--ram 75 --park 2 --reserve 2 --ctx 1048576` and default swaps. Its original [results](baseline/results.json)
  cover speed tests only.
* `p1a` and `p4a` used a larger host cache and the first multi-request
  implementation. Reading a 16K prompt in the multi-request scheduler
  touched 101.9 GiB on the drive. The later implementation reuses the
  existing attention-window optimization for a single prompt while
  retaining a full state at each scheduling boundary. With `p4win`
  that request read 68.1 GiB. Packed prompts still process every row.
* `p4heat` tested a different cache policy plus parallel page faults.
  Only the page-fault change was retained. The next two probes used
  8,192-token chunks. `p4b` reached 89°C and `p4c` tripped the guard
  at 90°C. Both larger chunk sizes were excluded.
* `p4win`, `p4lean` and `p8lean` used the same binary and prompt order.
  Dropping DSpark from the four-slot run left room for 2,003 main
  experts in VRAM instead of 1,717. In the eight-client burst the
  time until every client saw a token fell from 21.07 s with four slots
  to 3.23 s with eight. One verification pass accepts up to six target
  rows. Wider groups split at request boundaries.
* These trials never changed the target weights, expert count per token,
  context precision, card power limits, fan settings or clocks. The
  [temperature guard](../../../tools/deepseek_guard.py) samples GPU edge,
  junction and memory temperatures every 100 ms. Its readings are sampled
  peaks. Stopping a server normally sends SIGTERM, so a clean guard log
  can show signal 15 and child status −15 with a null error.

#### Fresh servers on 0.5.10

These runs used eight slots, one shared pool of 1,048,576 positions,
4,096-token chunks, DSpark off, `--ram 82 --park 1 --reserve 2`,
`--prefill-cpu-cost 5 --prefill-flush-events 32`, huge pages off and
parallel page faults on. Each server saw the same sequence of prompts.
The generation column is the median of five prompts after warm-up.
The four- and eight-client columns are aggregate tokens per second in
one burst of 64 tokens per client. Values this close can change order.

| Run | Change from nom5 | Generation | Four clients | Eight clients | 16K first token (s) | Peak junction (°C) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| nom5 | 8 threads, 16 swaps, memory 160, 74°C | 13.33 | 18.90 | 16.12 | 25.92 | 84 |
| no5 | 0 swaps | 11.64 | 15.20 | 13.69 | 25.78 | 85 |
| mix5 | 12 swaps, memory 80 | 13.31 | 19.06 | 15.86 | 25.43 | 84 |
| smt5 | 16 threads | 8.34 | 12.71 | 11.61 | 26.19 | 85 |
| warm5 | 77°C | 13.94 | 20.31 | 16.56 | 24.08 | 86 |

Eight worker threads, 16 swaps and a 160-token usage history stayed
in the profile. Disabling swaps worked better for a warmed cache in
some CLI runs than for independent requests on a fresh server.

Two changes followed the screening. The first HTTP run with all
eight slots used showed a 2,741-token reread of a prompt with the same
system instructions. A pool of eight checkpoints retained just one
per slot. Saving the end of the new prompt evicted its instructions.
The final build makes room for up to two checkpoints per slot on
DeepSeek within the same RAM cap. The default 16 checkpoints occupy
175 MiB on this model. Second, an uncapped request could reserve the
entire pool. The revised profile budgeted 32 extra pages (111.25 MiB)
so a long request could run alongside shorter ones. Those tests used a
1M ceiling. The launcher now caps individual requests at 256K or 128K.

The [capacity test](../../../tools/capacity_test.py) opens nine streams
with the output length omitted or set to the model limit. The
[repeated instructions test](../../../tools/pages_test.py) uses all
eight slots, asks one question, sends an unrelated request and changes
the question. These two focused runs used DSpark on with the settings
of `warm5` and the two indicated budgets. The table shows one run each.
Prompt time comes from the server log and excludes generation.

| 0.5.10 build | Checkpoints | Shared budget | Admitted / queued | Cached / read on repeat | Prompt time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 8 | 1,048,576 | 1 / 8 | 0 / 2,657 | 4.58 s |
| Revised | 16 | 1,179,648 | 8 / 1 | 2,649 / 8 | 0.26 s |

Both runs served an urgent request while the pool was under pressure and
released all reservations after disconnect. Loading the revised build at
this cap moved 53 more experts onto the SSD, from 4,815 to 4,868 with
DSpark enabled.

#### Prompt processing

The four final screening runs used the revised build at 77°C,
DSpark off and a 1,179,648-token shared budget. `--prefill-cpu-cost`
sets the estimate the scheduler uses when choosing between CPU work
and moving an expert over PCIe. A higher value sends more work to
the GPU. The first three runs used `--prefill-flush-events 32`.
The last used the normal submission path. Each row is one fresh server.

| Run | CPU cost | Time for six prompts (s) | Four clients all started (s) | Eight clients all started (s) | First token at 16K (s) | Peak junction (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cost5 | 5 | 35.51 | 2.02 | 3.28 | 24.00 | 84 |
| cost1 | 1 | 37.03 | 3.19 | 4.93 | 22.19 | 82 |
| cost25 | 2.5 | 35.81 | 2.39 | 3.73 | 23.05 | 83 |
| noevents | 5 | 35.55 | 1.99 | 3.24 | 23.75 | 85 |

The cost of 1 did best on the long retrieval. A cost of 5 gave quicker
starts for short chats, which are common in agent loops. The submission
override made little difference here, so the launcher leaves it unset.
The paired comparison uses the same launch parameters for both servers
apart from the number of slots, shared budget and parallel page faults.

### Expert placement

[The parameter sweep](sweeps.csv) records the CLI's four chat rates
and combined rate, as printed to one decimal place. The columns `sky`,
`python`, `db` and `plants` are tokens per second. Each of the 28 rows
used four prompts of up to 56 generated tokens, for 112 generations.
The GPU reached 76°C at most across these two sweeps. Both used the
topic build of 0.5.10 and the same settings on Mainframe.

```bash
export PYROCLAST_HOTSPOT_C=74 PYROCLAST_HUGEPAGES=0 PYROCLAST_DEEPSEEK_PREFAULT=1
common=(--model deepseek --threads 8 --reserve 2 --ram 82 --park 1 --ctx 1048576
        --chunk 4096 --prefill-cpu-cost 5 --prefill-flush-events 32 --draft off)
# Run each command separately, with the server stopped.
python3 tools/deepseek_guard.py --target-c 74 -- target/release/pyroclast tune "${common[@]}" \
    --set swaps --to 16,0,4,8,12,24,32,16,32,24,12,8,4,0,16 --n 56
python3 tools/deepseek_guard.py --target-c 74 -- target/release/pyroclast tune "${common[@]}" \
    --set memory --to 160,40,80,240,480,1000,160,1000,480,240,80,40,160 --n 56
```

The cache stays warm between settings within a sweep. The GPU also heats
up during the run, so a first pass can flatter a setting. For example,
the two trials with `--swaps 0` returned 19.1 and 15.7 tokens/s. This flag
disables new decode swaps. Prompt processing may still move experts.
The sweep served to select candidates for fresh server tests.

### CPU expert timings

One Ryzen 7 5700X, eight worker threads, AVX2, 96 GB DDR4 and Ubuntu 26.04.
The eight runs alternated between the original and new DeepSeek AVX2 code
in the order A B B A A B B A. A used `src/deepseek/raw.rs` from `3ca779c`.
Both builds used the corrected benchmark on this branch. The previous
benchmark timed only 16 of 32 pieces of the second projection. Each run
uses three synthetic formats, IQ1_M, IQ2_XXS and IQ2_XS. The table shows
the median of four runs per build after averaging those formats within
each run. Timings are microseconds per expert. Negative changes mean
less time. Three overlapping trials were discarded and repeated because
the live server handled requests. The download continued during these
CPU-only tests. [Raw measurements](cpu.csv)

| Tokens per expert | Before (µs) | After (µs) | Time change |
| ---: | ---: | ---: | ---: |
| 1 | 472.9 | 481.2 | 1.7% |
| 2 | 849.7 | 660.0 | -22.3% |
| 3 | 1131.0 | 888.7 | -21.4% |
| 4 | 1364.0 | 1074.2 | -21.2% |
| 5 | 1624.7 | 1303.3 | -19.8% |
| 6 | 1845.1 | 1609.7 | -12.8% |
| 32 | 7971.3 | 8016.9 | 0.6% |

Only widths two through six use the new path. It decodes weights once
for the whole batch and accumulates 16 weights per input at a time.
The tests compare every output bit against the single-vector path and
the previous AVX2 implementation for both row lengths and all three
formats. No precision, router or expert-count changes are involved.

```bash
THREADS=8 cargo test --release deepseek::experts::tests::speed -- --ignored --nocapture
cargo test --release deepseek::raw::tests
```
