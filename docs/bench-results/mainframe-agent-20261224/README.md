# Pi and Hermes on Mainframe

On December 24, 2026, the biggest improvement came when the last
question changed after a large file read. Across 81 revisions the server
reread **17,151 tokens**, down from 473,369.
The complete 90-request session took **224.1 seconds**
instead of 373.1 seconds. Ordinary coding
sessions saw a smaller change.

| Workload | Earlier | New | Time change |
| --- | ---: | ---: | ---: |
| [Pi and Hermes turns](#pi-and-hermes-turns), 40 requests | 35.13 s | 33.35 s | -5.1% |
| [Coding and editing](#code-generation-and-edits), 30 requests | 46.13 s | 44.31 s | -3.9% |
| [Long histories](#long-tool-histories), 90 requests | 373.09 s | 224.09 s | -39.9% |
| Revisions within those histories | 245.66 s | 111.91 s | -54.4% |

Earlier means [the previous Mainframe 0.5.5 build](https://github.com/tuukka-miettinen/Pyroclast/commit/46feb8b7e81deb60d952abf9a8c563033994fa7d).
New means the 0.5.5 build with executable hash starting `9ba8b94f`. Both use a single RX 7900 XTX
and a Ryzen 7 5700X. The tables above use the same model, eight slots,
524,288 tokens and 16 host checkpoints on both builds.
The first two rows are medians over three rounds. The other rows are
sums from a single replay with three repetitions per branch at each length.
The revisions are part of the 90 requests.

**For interactive use**, keep [eight slots](#slots-and-active-clients)
and try four active coding clients. At that load, each stream decoded
at a median 67.4 tok/s. Eight busy clients had the highest total
throughput at 253.2 tok/s including prefill. The [Linux guide](../../../LINUX.md#concurrent-agents-on-one-radeon)
shows how to set up the server and verify concurrency with Pi.

A separate [test of eight independent histories](#eight-independent-tool-histories)
led to a change in the Mainframe service. Raising the host checkpoint
count from 16 to 64 took the 96-request test from 170.6 to 60.1 seconds.
That change is separate from the build comparison above.

The three workloads above use synthetic inputs sent to the chat API.
The [repeat runs](#repeating-the-comparison-in-both-orders) check the
effect of test order. Changes of a few percent can be run-to-run
variation. [Context limits](#context-limits) and [hotspot readings](#gpu-temperature-during-long-reads)
describe a separate 1M run. The [installed service checks](#installed-service-checks)
cover actual Pi and Hermes clients, [large tool histories](#large-tool-histories-in-1m-mode)
and [foreground latency](#priority-with-all-eight-slots-in-use). With eight busy workers,
setting the main agent’s priority to 50 cut the initial median wait
from 2.46 to 0.19 seconds at a 1.9% cost in total throughput.
See the [correctness checks](#correctness),
[commands](#reproduction) and [numeric results](metrics.json) for the
two executable hashes and the measurements behind the tables.

## Pi and Hermes turns

[The turn replay](../../../tools/bench_turns.py) sends 40 requests per
round. It includes a medium-reasoning first read and three new file
names with the same tool definitions. It also checks read, edit and
test sequences, exact file copies, edits to a full code block and
follow-ups after a large file. Two groups each start four requests at
once. Each group counts once in the round time. The replay uses the
normal prompt builder without the optional tool-encoding cache.

| Build | Round times (s) | Median (s) | Output tokens by round | Checks passed |
| --- | ---: | ---: | ---: | ---: |
| Earlier | 35.44, 34.87, 35.13 | 35.13 | 2357, 2371, 2369 | 119/120 |
| New | 33.43, 33.18, 33.35 | 33.35 | 2357, 2365, 2364 | 120/120 |

The median round took **5.1% less time**. The earlier build
missed one Pi test command. The new build passed all the checks.
118 of 120 response hashes matched between builds. Hashes
include reasoning text, so a change can still produce the requested
call. One Pi test call and one Hermes first-read follow-up differed.
The tests use fixed synthetic tool results. The short edits
check the function name and exact arguments. File copies also compare
indentation and trailing newlines. The two clients have different tool
names, schemas and result formats.

Here are median elapsed times and server prefill measurements for
selected steps. The two group rows give wall time for all four clients
and per-request medians for the token and prefill columns.

| Task | Prompt tokens | New cached | Earlier prefill (ms) | New prefill (ms) | Earlier wall (s) | New wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pi first read, medium | 1,207 | 0 | 845.1 | 836.8 | 1.37 | 1.35 |
| Hermes first read, medium | 1,075 | 0 | 835.9 | 821.1 | 1.40 | 1.40 |
| Pi next read, same tools | 1,207 | 1,180 | 73.9 | 71.2 | 0.54 | 0.54 |
| Hermes next read, same tools | 1,075 | 1,047 | 58.4 | 57.8 | 0.42 | 0.43 |
| Pi edit after read | 1,613 | 1,238 | 506.8 | 513.7 | 0.88 | 0.89 |
| Hermes patch after read | 1,639 | 1,106 | 554.6 | 547.6 | 0.81 | 0.79 |
| Pi test call | 1,668 | 1,611 | 157.6 | 156.5 | 0.25 | 0.25 |
| Hermes test call | 1,691 | 1,637 | 120.5 | 118.3 | 0.20 | 0.20 |
| Pi report after tests | 1,690 | 1,666 | 94.7 | 92.0 | 0.14 | 0.14 |
| Hermes report after tests | 1,722 | 1,689 | 99.7 | 96.1 | 0.13 | 0.13 |
| Pi replace a code block | 1,612 | 0 | 1306.5 | 837.3 | 2.66 | 2.19 |
| Hermes replace a code block | 1,637 | 0 | 1348.0 | 847.6 | 2.34 | 1.87 |
| Pi exact file copy | 1,580 | 0 | 1292.3 | 847.5 | 2.65 | 2.22 |
| Hermes exact file copy | 1,607 | 0 | 1322.3 | 849.6 | 2.51 | 2.11 |
| Pi large file | 13,056 | 0 | 3384.4 | 3455.7 | 3.46 | 3.57 |
| Hermes large file | 19,087 | 0 | 4986.8 | 5050.5 | 5.04 | 5.11 |
| Pi short follow-up | 13,093 | 13,054 | 183.6 | 177.3 | 0.23 | 0.24 |
| Hermes short follow-up | 19,136 | 19,085 | 164.0 | 184.2 | 0.19 | 0.21 |
| Four Pi clients, shared prefix | 1,197 | 1,168 | 983.4 | 948.5 | 1.13 | 1.09 |
| Four clients, distinct histories | 1,131 | 0 | 1243.6 | 1238.9 | 1.37 | 1.37 |

### Tool restrictions

When a client sets `tool_choice` to `none`, hiding the tool list alone
can leave the model free to invent calls. The new server blocks the
token that opens a call while allowing normal text and reasoning. The
rule belongs to the individual request. Structured output already
blocks calls when the tool list is empty.

A targeted check with three coding prompts reproduced eight unwanted
calls across nine text-only requests on the earlier build. The new
build returned 9 valid text answers out of nine.
The six automatic or forced call controls passed on both. These prompts
were selected to reproduce the bug. Their failure rate does not estimate
how often it happens in ordinary use.

A separate [mixed-mode test](../../../tools/agent_modes_test.py)
sent eight simultaneous requests across both ports, four times. Each
Pi and Hermes pair rotated through a forced file read, automatic tools,
a text answer and a strict JSON schema. The same 32 requests passed
with MTP, DFlash2 at seven guesses and drafting disabled in separate
runs, including the per-stream file names and shared token counters.

## Code generation and edits

The [coding workload](../../../tools/bench_coder.py) has a longer output
budget than the tool replay. It includes open-ended Python and Rust,
patches, full files, a planner and groups of two and four agents.
See [the earlier comparison](../mainframe-coder-20261224/README.md)
for the previous service and the unoptimized upstream merge. The three builds
used the same benchmark flags and three rounds with marker `APRIL`.

| Build | Times for 30 requests (s) | Median (s) | Output tokens by round | Checks passed |
| --- | ---: | ---: | ---: | ---: |
| Previous 0.4.2 | 53.71, 53.60, 55.08 | 53.71 | 6089, 6089, 6089 | 90/90 |
| Earlier 0.5.5 | 46.13, 45.98, 47.15 | 46.13 | 6089, 6089, 6089 | 90/90 |
| New 0.5.5 | 44.31, 44.08, 45.03 | 44.31 | 6089, 6089, 6089 | 90/90 |

The median round took 3.9% less time than the earlier 0.5.5
deployment and 17.5% less than 0.4.2. The following
decode rates exclude prefill and the first token. They differ widely
because exact passages offer more opportunities to verify several
tokens together than new code does. The new Python and Rust checks
cover length and output shape only. No generated program is executed.

| Task | Earlier decode tok/s | New decode tok/s | Change | Earlier wall (s) | New wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| New Python | 110.4 | 111.8 | +1.3% | 3.27 | 3.19 |
| New Rust | 160.5 | 161.3 | +0.5% | 2.33 | 2.30 |
| Hermes patch | 199.7 | 209.4 | +4.8% | 2.33 | 2.23 |
| Hermes write_file | 289.7 | 308.3 | +6.4% | 2.28 | 2.17 |
| Numbered file | 327.6 | 348.4 | +6.3% | 2.08 | 1.98 |
| Plain file | 335.8 | 356.3 | +6.1% | 2.02 | 1.93 |
| Code in chat | 316.7 | 337.2 | +6.5% | 1.97 | 1.87 |
| Planner | 110.9 | 111.9 | +0.9% | 4.15 | 4.11 |

In the longer history case, four follow-ups took a median
1.43 seconds combined, compared with
1.41 seconds earlier. The four-step simulated
read, patch, test and report sequence took 1.94
seconds, compared with 2.00 seconds earlier.
[Numeric results](metrics.json) include the upstream coding sample,
per-case timings and accepted proposal counts. The [upstream script](../2026-12-23-copies/coding.py)
reads the checkout's source files, which changed between builds.
The new run measured 5,616 output tokens at
152.1 tok/s by the script's formula. Its inputs and
outputs differ from the earlier run, so treat it as a separate sample.

## Long tool histories

When a new question follows a large tool result, the previous end-of-prompt
checkpoint is too late to reuse for an edit. With `--tail-checkpoint on`,
the engine can now save the preceding complete 16-token recurrent block
before that question. It checks every token in the shared prefix. At high
memory use, the checkpoint can displace an older interior state. It uses
the existing checkpoint pool.

[The archive test](../../../tools/bench_turns.py) builds two synthetic
histories. Pi gets plain files. Hermes gets numbered lines in JSON.
Each history grows in stages, with one request to confirm each extension.
At each stage three rounds branch from that history. Each round asks for
a different number from simulated test output, the first 192 tokens
of a Python module and an exact file copy via a tool. The test replays
the same history before each branch. This specifically models editing
the last instruction, retrying or splitting off a new task. A chat that
only appends turns will see different savings.

| Workload | Requests | Earlier fresh tokens | New fresh tokens | Earlier total (s) | New total (s) | Time change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All requests | 90 | 923,706 | 437,219 | 373.09 | 224.09 | -39.9% |
| Extend history | 9 | 450,337 | 420,068 | 127.43 | 112.17 | -12.0% |
| All revisions | 81 | 473,369 | 17,151 | 245.66 | 111.91 | -54.4% |
| Read test result | 27 | 165,234 | 1,608 | 53.97 | 8.10 | -85.0% |
| Begin new Python code | 27 | 165,834 | 2,208 | 102.31 | 48.87 | -52.2% |
| Copy file | 27 | 142,301 | 13,335 | 89.38 | 54.94 | -38.5% |

The last three rows break down the 81 revisions. Both builds generated
16,488 tokens, passed 90/90 checks and saw the same
7,499,587 total input tokens. Of the 90 responses,
78 had identical content hashes. All differences were in the open-ended
Python samples, where the check covers only length and structure.
The test did not execute generated code.

These are **median end-to-end seconds** at each history size. The token
counts apply to the test result request. The copy request includes another
short file. Both have three observations per level. The times include
sending the full input history to the server.

| Agent | Prompt tokens | Earlier fresh | New fresh | Test result, earlier | Test result, new | Copy, earlier | Copy, new |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pi | 4,410 | 44 | 58 | 0.25 | 0.26 | 1.84 | 1.79 |
| Pi | 17,473 | 51 | 49 | 0.25 | 0.26 | 1.82 | 1.83 |
| Pi | 69,641 | 123 | 57 | 0.42 | 0.28 | 1.96 | 1.85 |
| Pi | 138,794 | 3,740 | 58 | 1.24 | 0.29 | 2.85 | 1.92 |
| Pi | 267,022 | 13,582 | 46 | 4.61 | 0.26 | 6.20 | 2.09 |
| Hermes | 4,370 | 3,337 | 66 | 1.18 | 0.29 | 1.63 | 2.08 |
| Hermes | 17,278 | 12,963 | 62 | 3.36 | 0.28 | 1.66 | 2.07 |
| Hermes | 76,806 | 10,431 | 70 | 3.03 | 0.32 | 4.83 | 2.18 |
| Hermes | 152,966 | 10,679 | 70 | 3.38 | 0.34 | 5.33 | 2.32 |

There is a tradeoff on repeated identical copies. With the two shortest
Hermes archives, the earlier build reread a median of one token on the
copy, while the new build read 582 and 578 respectively. Copy times rose
by 0.45 and 0.41 seconds. Reuse of the common history helped the other
branches at both sizes. The three tasks here alternate, so the results
also depend on which checkpoints survive between requests.

The extra checkpoint needs an uninterrupted text read with a tool result
and the final instruction in the last chunk. Other requests can evict
it. A separate [branch check](../../../tools/branch_test.py) asks for
four different constants in a generated source file after three waves
of eight prefix forks. That test detects stale answers as well as lost
prefix reuse.

### Decode after a long tool result

These rates measure **one client** on the same histories. Each value
is the median of three requests in output tokens per second. It excludes
prefill and the first output token. The code column measures 192 tokens
of new Python. The copy column measures a separate request with an
exact file already in the prompt, so the draft path can reuse source
text.

| Agent | Code prompt tokens | Earlier code | New code | Earlier copy | New copy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pi | 4,438 | 140.1 | 144.0 | 311.0 | 325.7 |
| Pi | 17,501 | 144.0 | 144.2 | 318.7 | 312.5 |
| Pi | 69,669 | 130.5 | 135.0 | 308.7 | 312.8 |
| Pi | 138,822 | 122.1 | 129.3 | 275.1 | 303.8 |
| Pi | 267,050 | 90.3 | 119.7 | 240.2 | 271.4 |
| Hermes | 4,385 | 116.4 | 135.6 | 266.9 | 284.9 |
| Hermes | 17,293 | 93.4 | 128.2 | 267.8 | 286.3 |
| Hermes | 76,821 | 90.8 | 119.5 | 230.6 | 271.8 |
| Hermes | 152,981 | 84.3 | 109.0 | 215.2 | 250.6 |

At the longest Pi history, the model generated the Python sample at
119.7 tok/s, up from 90.3. For Hermes the corresponding rates
were 109.0 and 84.3. Output can differ between the Python
samples. Different accepted drafts and expert placements can affect
the measured speed. The copy test checks the exact file each time.

## Eight independent tool histories

[This test](checkpoint_sweep.py) starts four Pi and four Hermes histories.
Each client has its own synthetic file. The first run loads them in
sequence. The second loads eight new histories together. After each
load, the eight clients revise the final request three times and
append two more turns. Each revision or append starts all eight
clients together. The server must return a different status code to
each client.

The table combines the two runs for each checkpoint count. The read
columns count new prompt tokens. Times sum each group's elapsed time
once, even when requests overlapped. There are 16 initial reads,
48 revisions and 32 appends at each setting.

| Host checkpoints | Checks | Initial (s) | Revisions read | Revisions (s) | Appends read | Appends (s) | Total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 96/96 | 44.88 | 488,568 | 123.62 | 1,840 | 2.07 | 170.57 |
| 32 | 96/96 | 44.09 | 51,228 | 15.55 | 1,840 | 1.81 | 61.45 |
| 64 | 96/96 | 43.80 | 49,164 | 14.61 | 1,840 | 1.74 | 60.14 |

These buffers hold recurrent state in host memory. They are separate
from the GPU KV page pool. The count defaults to 16. Each additional
16 buffers reserve about 483 MiB on this model, before other overhead.

**Mainframe uses 64 checkpoints** with eight slots. Most of the
saving came from the first increase to 32. The extra room at 64 gives
the 96 GiB server space for more recent branches. It adds about 1.4 GiB
of host buffers compared with 16. The GPU allocation and arithmetic
are unchanged. Other systems retain their existing defaults.

How those histories entered the server matters. Below, the two time
columns give the mean elapsed time for one group of eight revisions,
over three groups per load method. Each group asked a different
question. The token counts are per group. The memory column shows the
process resident set immediately after the server became ready.

| Host checkpoints | Startup (GiB) | Loaded in sequence, tokens read | Time (s) | Loaded together, tokens read | Time (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 48.45 | 81,428 | 20.63 | 81,428 | 20.57 |
| 32 | 48.92 | 1,184 | 0.80 | 15,892 | 4.39 |
| 64 | 49.86 | 496 | 0.52 | 15,892 | 4.35 |

At 64, the eight separate histories needed only 496 new tokens in all
for each group of revisions after the sequential load. With simultaneous
initial reads the engine combined several prompts and kept earlier chunk
boundaries. It still reread 15,892 tokens per group at both 32 and 64.
A larger checkpoint pool alone cannot add a missing boundary. Ordinary
appends read 460 tokens per group at all three settings.

## Slots and active clients

[The worker test](../../../tools/bench_workers.py) keeps eight slots
configured and changes the number of active clients. Each workload
uses eight prompts in a balanced rotation of 64 batches, with 192
output tokens per request. With N clients, each task appears N times
across the eight batches at that width. The aggregate divides
output tokens by total wall time including prefill. Per-stream decode
uses server timings after the first token. The last two columns show
the 95th percentile of first-token latency across requests.

| Clients | Earlier code tok/s | New code tok/s | Earlier mixed tok/s | New mixed tok/s | Code per stream | Mixed per stream | Code p95 (s) | Mixed p95 (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 117.6 | 112.2 | 95.2 | 94.3 | 137.1 | 109.9 | 0.335 | 0.275 |
| 2 | 176.2 | 173.7 | 140.7 | 142.5 | 107.3 | 82.2 | 0.383 | 0.323 |
| 3 | 207.6 | 205.1 | 159.1 | 162.2 | 82.7 | 62.3 | 0.434 | 0.381 |
| 4 | 225.8 | 225.0 | 170.8 | 175.4 | 67.4 | 49.1 | 0.476 | 0.429 |
| 5 | 234.8 | 235.5 | 175.1 | 179.6 | 54.6 | 39.8 | 0.526 | 0.476 |
| 6 | 237.5 | 237.0 | 178.6 | 183.4 | 45.1 | 33.4 | 0.577 | 0.543 |
| 7 | 235.3 | 240.4 | 178.3 | 182.9 | 38.1 | 28.3 | 0.609 | 0.557 |
| 8 | 247.1 | 253.2 | 185.8 | 195.2 | 34.5 | 26.0 | 0.637 | 0.580 |

The highest total rates in this sweep were 253.2
tok/s with 8 coding clients and
195.2 tok/s with 8 mixed clients.
Four active clients produced 88.9% of the eight-client coding rate
and 89.8% of the eight-client mixed rate, with almost twice the
decode speed per stream. The figures depend on how much code the model can copy, the
prompt size and the draft acceptance rate.

### Changing the slot cap

[The slot test](../../../tools/bench_agents.py) reloads the same model
with different `--parallel` settings. It uses three rounds of a different
set of short inputs and 192 output tokens each. The throughput columns
combine all three rounds, including prefill and any time in the queue.
The latency columns show the median time until every client has started
receiving tokens. These results are for the new build.

| Slot cap | 1 client tok/s | 4 clients tok/s | 8 clients tok/s | 1 client (s) | 4 clients (s) | 8 clients (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 91.5 | 103.0 | 98.7 | 0.201 | 6.062 | 13.889 |
| 4 | 95.1 | 211.0 | 182.2 | 0.224 | 0.339 | 5.121 |
| 8 | 94.9 | 209.0 | 207.1 | 0.253 | 0.349 | 0.557 |

**Keep eight slots on Mainframe.** A solo request measured about 95
tok/s with both four and eight slots. With eight clients, the larger
cap reduced the wait for the last client to start from
5.12 to 0.56 seconds. For interactive use, four
busy workers leave more throughput for each conversation and room
for a foreground request. For background jobs, all eight active
clients gave the highest total rate in the balanced sweep.

### Other traffic

The regular agent replay also mixes short, shared-prefix and priority
work. The replay starts after the coding and standard benchmarks on the
same server. These medians and p95 figures need not match a fresh load.

| Scenario | Earlier combined tok/s | New combined tok/s | Earlier p95 first (s) | New p95 first (s) | New median longest gap (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| solo | 93.6 | 96.8 | 0.245 | 0.238 | 0.029 |
| short | 151.8 | 155.2 | 0.287 | 0.284 | 0.028 |
| four | 205.2 | 214.9 | 0.522 | 0.541 | 0.034 |
| eight | 192.3 | 203.5 | 0.976 | 0.955 | 0.054 |
| shared | 99.0 | 100.8 | 1.398 | 1.332 | 0.037 |
| join_shared | 98.3 | 101.9 | 1.938 | 1.832 | 0.141 |
| priority | 160.6 | 160.5 | 0.249 | 0.252 | 0.027 |

## Prefill for simultaneous requests

[The prefill test](../../../tools/bench_prefill.py) sends distinct Python
source to every client and asks for one token. Each cell is a median
of three starts. The aggregate rate counts all new prompt tokens from
the first launch until **every** client has a first token. It includes
queueing, tokenization and HTTP overhead. The clients shared a single GPU.
No tokens came from the prefix cache in these runs.

| Prompt per client | Clients | New tokens | Earlier tok/s | New tok/s | Change | Earlier all started (s) | New all started (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 1 | 1,055 | 1,743 | 1,758 | +0.9% | 0.61 | 0.60 |
| 1K | 2 | 2,110 | 2,424 | 2,498 | +3.1% | 0.87 | 0.84 |
| 1K | 4 | 4,220 | 4,050 | 4,294 | +6.0% | 1.04 | 0.98 |
| 1K | 8 | 8,440 | 4,194 | 4,515 | +7.6% | 2.01 | 1.87 |
| 4K | 1 | 4,136 | 3,528 | 3,575 | +1.4% | 1.17 | 1.16 |
| 4K | 2 | 8,272 | 3,869 | 3,935 | +1.7% | 2.14 | 2.10 |
| 4K | 4 | 16,544 | 4,338 | 4,404 | +1.5% | 3.81 | 3.76 |
| 4K | 8 | 33,088 | 4,096 | 4,179 | +2.0% | 8.08 | 7.92 |

The rates describe the whole server. Dividing by the number of clients
gives an average share for equally sized inputs. A shared system prompt
can reduce the number of fresh tokens. Short queries and long contexts
have different costs per token.

### Standard benchmark and profiling

[The standard test](../../../tools/bench.py) uses a separate prompt set.
It measures decode after the first token. TTFT is client time to first
token. The short case is particularly sensitive to startup and scheduling.
Each value is a median over three rounds. The short, 4K and 16K answers
hit the 512-token cap 2, 0, 2 times respectively.

| Case | Earlier prefill tok/s | New prefill tok/s | Earlier TTFT (s) | New TTFT (s) | Earlier decode tok/s | New decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| short | 129.9 | 136.8 | 0.376 | 0.357 | 120.1 | 122.0 |
| prompt-4k | 3734.8 | 3917.0 | 1.148 | 1.104 | 110.3 | 110.3 |
| prompt-16k | 3970.5 | 4356.0 | 4.181 | 3.852 | 108.1 | 107.6 |

In a separate instrumented run, the same code inputs used in the
[earlier profile](../mainframe-coder-20261224/README.md#where-prefill-time-goes)
gave these median server times. The profiler measures a full chunk.
Prompt time also includes the two remaining tokens. The CPU wait is
time on the GPU timeline spent waiting for CPU experts. It does not
include CPU work that overlapped the GPU. Pacing measures the interval
between timestamps around the hotspot check. It includes synchronization
and any delay to stay near the target temperature.

| Chunk tokens | Earlier prompt (ms) | New prompt (ms) | New GPU (ms) | New CPU wait (ms) | New streamed experts (ms) | New pacing (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,027 | 760.9 | 808.3 | 696.0 | 306.1 | 150.4 | 36.3 |
| 4,069 | 1095.3 | 1037.7 | 993.5 | 0.2 | 150.4 | 179.0 |
| 7,969 | 1873.7 | 1695.6 | 1622.5 | 0.2 | 141.9 | 207.6 |
| 15,457 | 3515.9 | 3181.1 | 3062.6 | 0.2 | 216.4 | 344.7 |

## Repeating the comparison in both orders

The first single-worker sweep showed a slower result for code, and
the prefill profiler recorded time spent pacing to the hotspot target.
To check order effects, four fresh starts ran the **earlier, new, new,
earlier** binaries on the same inputs. Each start ran 32 prefill
batches, then 24 code batches and eight single-client mixed requests.
The target stayed at 81 °C. These measurements combine all trials
for each build by dividing total tokens by total wall time. The
first four columns after the task show the individual starts, in order.

### Uncached input tokens per second

| Per client × clients | Earlier 1 | New 2 | New 3 | Earlier 4 | Earlier combined | New combined | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K × 1 | 1484 | 1510 | 1514 | 1450 | 1467 | 1512 | +3.1% |
| 1K × 2 | 2537 | 2616 | 2618 | 2496 | 2517 | 2617 | +4.0% |
| 1K × 4 | 3621 | 3932 | 3927 | 3538 | 3579 | 3930 | +9.8% |
| 1K × 8 | 3634 | 3898 | 3963 | 3531 | 3582 | 3930 | +9.7% |
| 4K × 1 | 3362 | 3468 | 3470 | 3264 | 3312 | 3469 | +4.7% |
| 4K × 2 | 3608 | 3796 | 3813 | 3580 | 3594 | 3804 | +5.8% |
| 4K × 4 | 3783 | 3951 | 3952 | 3676 | 3729 | 3952 | +6.0% |
| 4K × 8 | 3864 | 3971 | 3952 | 3774 | 3819 | 3962 | +3.8% |

Across this particular mix of lengths and client counts, the earlier
build processed 3,581 fresh tok/s and the new build
processed 3,774 (+5.4%). Each
start included 311,460 new prompt tokens. No input tokens
were cached. The median of per-batch hotspot readings was
82.0, 82.3, 82.0, 82.5 °C in order.

### Output tokens per second including prefill

| Task × clients | Earlier 1 | New 2 | New 3 | Earlier 4 | Earlier combined | New combined | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code × 1 | 107.8 | 109.8 | 108.8 | 104.3 | 106.0 | 109.3 | +3.1% |
| code × 4 | 218.5 | 225.0 | 225.9 | 216.0 | 217.2 | 225.4 | +3.8% |
| code × 8 | 250.1 | 259.7 | 258.7 | 246.1 | 248.1 | 259.2 | +4.5% |
| mixed × 1 | 81.6 | 83.6 | 83.3 | 81.3 | 81.5 | 83.4 | +2.4% |

Each selected width used the same eight batches from the full
rotation. Only the intervening batches changed. For the solo cases,
it is also possible to combine **decode alone** by dividing the
tokens after the first token of each request by the sum of server
decode times. Parallel decode intervals overlap, so this calculation
is only used for one client.

| Solo case | Earlier decode tok/s | New decode tok/s | Earlier accepted / proposed | New accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| code | 126.7 | 130.5 | 1,518 / 2,418 | 1,521 / 2,428 |
| mixed | 89.6 | 91.6 | 1,027 / 2,278 | 1,011 / 2,236 |

In the full rotation the single-client code figure fell from 117.6
to 112.2 tok/s. After the same prefill warm-up in both orders it
rose from 106.0 to 109.3. The direction changed, so these results
support **roughly similar solo performance** on short coding tasks.
At four and eight clients the new build was faster in the full
rotation and both repeat comparisons. With eight clients in these
runs, each pass already had eight target rows. The server attempted
no draft tokens at that width.

## Preparing Hermes requests

[The CPU-side HTTP test](prepare.py) uses the [same 70-tool catalog](../hermes-tool-cache-20261222/fixtures.py)
in each lane. A final message distinguishes the clients. The server
builds the prompt and then rejects an intentional zero output limit
with HTTP 400. This relies on the validation order of these builds.
It avoids GPU inference. The test verifies the error and checks that
the generated token count did not change.

The two modes alternate order for 16 pairs at each size, after a warm-up
pair. Each value is the median of two per-start medians, in milliseconds
from the first HTTP request until the last reply in a group. The client
used persistent loopback connections. Both modes send the whole request.
Only the reuse mode enables `pyroclast_cache_tools`.

| Tool results | Clients | Earlier plain (ms) | Earlier reuse (ms) | New plain (ms) | New reuse (ms) | New reuse faster, pairs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 0.67 | 0.46 | 0.49 | 0.35 | 32/32 |
| 0 | 4 | 1.11 | 1.04 | 0.80 | 0.64 | 32/32 |
| 0 | 8 | 1.60 | 1.56 | 1.31 | 1.10 | 31/32 |
| 24 | 1 | 1.55 | 0.85 | 1.02 | 0.65 | 32/32 |
| 24 | 4 | 1.86 | 1.93 | 1.41 | 0.97 | 32/32 |
| 24 | 8 | 3.12 | 3.09 | 2.18 | 1.53 | 31/32 |
| 64 | 1 | 2.91 | 1.47 | 1.94 | 1.10 | 32/32 |
| 64 | 4 | 3.59 | 3.87 | 2.23 | 1.42 | 32/32 |
| 64 | 8 | 5.69 | 6.19 | 3.88 | 2.36 | 32/32 |

The separate real-tokenizer test on the new build compared token IDs,
prompt boundaries, tool names and answer starts before timing 16 warm
builds per mode. It exercised eight concurrent readers before timing.
The following medians exclude JSON parsing, HTTP and model work.

| Prompt tokens | Plain (ms) | Reuse (ms) |
| --- | ---: | ---: |
| 13,110 | 0.280 | 0.156 |
| 44,936 | 0.699 | 0.342 |
| 97,976 | 1.378 | 0.658 |

These are request preparation costs. A cache hit for a tool encoding
does not by itself avoid running the model on any new tokens.

With eight clients and 64 tool results, reuse was faster in all
32 pairs on the new build. The median group latency with reuse fell
from 6.19 to 2.36 ms across builds. The earlier cache handed its
entries to just one request at a time. Sharing the prior immutable
entries made a difference even when several requests arrived together.
Enable reuse for a trusted client that repeatedly sends the same
catalog and large tool results. The savings here are milliseconds,
and the server retains some of that text in memory.

## Context limits

The default remains **524,288 tokens**. A separate run temporarily used
1,048,576. The [context probe](../../../tools/context_test.py) reserves
64 tokens for an answer. The API counts formatted input including
special tokens. One more input token must fail. Both sizes use the
same model, draft settings, eight slots and FP16 KV.

| Window | Accepted input | Rejected input | Earlier time (s) | New time (s) | New KV (GiB) | Codes in order |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 524,288 | 524,224 | 524,225 | 189.1 | 163.7 | 5.0 | 3/3 |
| 1,048,576 | 1,048,512 | 1,048,513 | 494.1 | 427.1 | 10.0 | 3/3 |

Each row is a single cold, near-limit request per build. The model
retrieved three identifiers at roughly 1%, 50% and 99% of the input.
This establishes capacity and retrieval on that synthetic input.
It does not establish reasoning quality throughout a million tokens
or space for eight independent million-token conversations. Use
[the temporary 1M procedure](../../../LINUX.md#occasional-1m-context-jobs)
for a large job. Leave room for code, tool calls and subsequent turns.

### GPU temperature during long reads

The server kept its 81 °C hotspot target and the existing fan and power
settings. I read the amdgpu sensors every 250 ms, starting partway
through the 524K request and covering the full 1M request. Counts
refer to samples. A sampled peak may miss briefer excursions.

| Window | Sampled time (s) | Hotspot median (°C) | p95 (°C) | Peak (°C) | Edge median (°C) | Memory median (°C) | Power median (W) | Fan median (rpm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 524,288 | 42.3 | 82 | 88 | 89 | 61 | 81 | 283 | 1,596 |
| 1,048,576 | 427.3 | 83 | 88 | 90 | 61 | 82 | 283 | 1,643 |

The hotspot reached at least 90 °C in 6 of 1,709 samples
during the 1M request. The [pacer](../../../src/thermal.rs) checks
the sensor between layers or passes and can delay subsequent work.
Short excursions above the target are possible.

For a live reading on Mainframe, use
[the Linux sensor command](../../../LINUX.md#linux-memory-and-gpu-measurements).
`python3 tools/bench_linux_power.py --observe 8` reads `junction_C`
and the other available sensors over eight seconds. It sends no
requests to the model.

## What changed inside the engine

### CPU work

A request now holds a read-only snapshot of previous answers while
it tokenizes the prompt. Finishing a different answer no longer waits
for that tokenization. Concurrent requests that enable
`pyroclast_cache_tools` can read the last completed set of tool blocks.
The engine compares the whole text before it reuses an encoding.
The flag is optional. [Retention and setup](../../../LINUX.md#reusing-tool-encodings-for-hermes)
describe what remains in memory.

The [tokenizer](../../../src/tok.rs) handles ASCII and short pieces
directly and scans long decimal runs once. The [JSON code](../../../src/json.rs)
can skip eight ordinary bytes at a time. The [copy index](../../../src/source.rs)
reuses completed segments up to the first changed token. Candidate
files remain separate, and the target model verifies proposed tokens.

The table reports median **microseconds per operation** in isolated
tests on the 5700X. The reference is the implementation before each
experiment. The tests used local source snapshots and synthetic inputs
during development. Input sizes for each snapshot are in the numeric
results. These timings do not include inference.

| Operation | Reference (µs) | Prototype (µs) |
| --- | ---: | ---: |
| NemoChonk encode, 48,925 tokens of Rust | 2141.6 | 1398.7 |
| NemoChonk encode, synthetic tool payloads | 2816.3 | 1872.1 |
| NemoChonk encode, 32,768 decimal digits | 44348.2 | 103.6 |
| Quote 1,644,110 bytes of Rust for JSON | 4491.4 | 428.6 |
| Parse the 1,673,378-byte tool message | 1106.2 | 520.3 |
| Compare 524,280 matching token IDs | 116.1 | 34.0 |
| Update copy candidates, append after about 524K tokens | 1899.4 | 86.6 |
| Update copy candidates, revise the end of that history | 2112.7 | 332.5 |

The large decimal case targets a former repeated scan. It is an
extreme input. The prefix comparison used 16-token blocks. The
copy-candidate prototype used 128-token comparisons, then the
integrated version adopted the faster 16-token comparison. The old
path includes flattening its results as required by the copy index.

The tokenizer trials covered the NemoChonk and Qwen4 vocabularies,
repository files, multilingual strings and 24,000 generated cases.
The JSON trials compared quoting and parsing with 24,000 additional
strings, including malformed and truncated inputs. Counts in
`metrics.json` sum tokens or bytes processed across variants, including
the reference for the timed input sets. They are not unique examples.

### Expert work and attention

On the RX 7900 XTX, the engine changes how many output rows or heads
each work group handles. It chooses the expert tile by the number of
tokens routed to the expert. The attention index uses smaller groups
of positions for a single decode row. The selector keeps positions
from its final radix pass and falls back to a full scan if a lane
would overflow. It keeps the same ordering for ties.

| Isolated gfx1100 operation | Reference (µs) | Prototype (µs) |
| --- | ---: | ---: |
| Index scores, 65,537 positions, 1 row | 21.6 | 15.3 |
| Index scores, 524,281 positions, 1 row | 183.5 | 165.6 |
| Index scores, 1,048,576 positions, 8 rows | 810.6 | 786.0 |
| Select positions, 65,443 positions, 1 row | 57.6 | 37.4 |
| Select positions, 524,281 positions, 128 rows | 2054.3 | 1192.7 |
| Select positions, 1,048,576 positions, 128 rows | 3864.7 | 2410.3 |

These are medians of nine timing samples on synthetic inputs. Variants
ran in shuffled order. The index and selection experiments checked
3,559 and 3,261 output arrays respectively for bitwise equality
across the candidate kernels. The selection tests included ties,
signed zero and infinities. The corresponding release tests also
exercise paged storage and long contexts. A kernel speedup affects
only the portion of a request that spends time in that kernel.

Eight AVX2 threads on Mainframe can share work across smaller ranges
of the first expert matrix during decode. Only rows going to CPU
experts need expansion when the rest of the batch stays on the GPU.
In an interleaved trial with warmed prompts and one to four clients,
changing the division of CPU work took 98.99 s
for 66 requests, compared with 105.48 s. An additional GPU
matrix-vector variant took 100.51 s and was dropped.
All three produced matching response hashes. Only 54 of 66 responses
met the exploratory output checks on each variant, so this is a timing
comparison. Separate fixed-input decode experiments compared
257,949,696 final-row scores across variants.

### Experiments that kept the existing settings

- A shorter wait to gather long requests when the server is idle
  sometimes split a group. A development server ran 480 groups
  across one, two, four and eight clients. Other clients started
  with a requested delay of 0, 0.8 or 2.85 ms. Each setting saw
  516 requests with warm histories and one output token.
  6 ms took 15.59 s, 3 ms took 17.13 s, 1 ms took 20.25 s, 0 ms took 21.68 s.
  These are sums of group times. The 6 ms policy stays in place.
- An alternative CPU kernel for small expert groups and a sweep
  of the prefill CPU cost did not consistently improve the short
  Pi, Hermes and code prompts. The comparison used 200 and 252
  uncached requests respectively. The normal cost remains 64 with
  the 1K override of 2.
- The short single-client path still uses its existing arithmetic.
  No experts were skipped. The KV precision and draft configuration
  are unchanged.

## Correctness

- `cargo test --release` passed 157 tests on Mainframe. Six were
  ignored by default. Two of those passed separately with the real
  tokenizer, including concurrent reuse of tool blocks.
- With the service stopped, `check` agreed on 12 of 12 best tokens at
  positions 60 and 3,000. The Linux equivalent of the 150-second
  `same --at 5000` check matched all 200 tokens at each of three
  temperatures, with and without guessing. The offline checks used
  eight CPU threads and `--swaps 0`.
- Packed generation matched the solo controls for ordinary replies,
  JSON and uneven prompt endings on 16 lanes each. Four lanes also
  crossed a 4,096-token page boundary. An additional check at
  66,048 tokens matched 80 generated tokens at three temperatures.
  Two packed requests crossed the 65,536 position boundary in the
  uneven-tail test.
- `tiles-test`, `beside-test` and `spill-test` passed. A comparison
  with the merged reference held routing on the GPU with
  `--prefill-cpu-cost 65536` and `--swaps 0`. It covered the last
  16 rows of a 4,608-token chunk and a 512-token suffix. Every one
  of the 528 rows of 262,144 logits matched bit for bit. The changed
  gfx1100 kernels had no register spills. The separate vision kernel
  `v_dot` retained its existing 16 vector spills.
- The [HTTP suite](../../../tools/server_test.py) passed all 41 checks
  on two loopback ports of one process. Eleven other suites covered
  concurrency, interruption, queued readers, multiple interrupted
  prompts, page sharing, branching, tools, capacity, images, source
  copies and Hermes messages. A separate [pressure test](../../../tools/pressure_test.py)
  set `--ctx 8192 --kv-budget 36864`, enough for nine pages. Eight
  streams all crossed a page boundary. Up to seven waited for space.
- The source and Hermes checks also passed with drafting disabled.
  DFlash2 at seven guesses passed the source, tool and Hermes checks
  and eight packed lanes each for ordinary and uneven endings.
  The mixed tool-mode test covered all three draft settings.
- Both releases passed all 12 sanity checks in the standard benchmark.

The bitwise comparisons use fixed inputs. Different prompt partitions
or draft choices can still change generated text. The replay sections
report task checks and response hashes separately. Mainframe exercised
AVX2. Native AVX-512 execution requires a different CPU.

With Qwen4 8-bit and 4-bit, both the merged reference and the new
build matched 12 of 12 best tokens at 60 and 3,000. They produced
the same three 200-token text fingerprints at 5,000. These checks used
`src/server.rs`, `--ctx 131072 --threads 8 --reserve 2 --swaps 0` and
`--prefill-cpu-cost 1`. ROCm 7.1 has printed `SharedSignalPool` warnings
when standalone commands exit on this machine. Each following model
loaded successfully.

The new build also passed all 41 HTTP checks with Qwen4 8-bit and
all 41 with Qwen4 4-bit. Both used one slot, the same context and
CPU settings as the Qwen4 checks above, and one process with two
loopback listeners.

A separate `cargo check --release` build generated 36 HIP code
objects for `gfx1030,gfx1101,gfx1151,gfx1201`. This checks compilation
of the other single-GPU paths. Only gfx1100 ran on hardware here.
The Python checks also covered the worker rotation, all 90 original
archive requests, the larger optional fixtures, sensor sampling and
service recovery on interruption or startup failure.

## Installed service checks

The [installed build](https://github.com/tuukka-miettinen/Pyroclast/commit/b21de3f58aa49a898cc7f6ad0d8c18afc1ab30a2)
serves both 8083 and 8082 from one process. It uses eight slots, 64
host checkpoints and a 524,288-token window. The shared KV pool
reported 1,544,192 tokens. See [live.json](live.json)
for both builds, the service settings and the measured data.

### Concurrent Pi and Hermes clients

With the [Pi concurrency test](../../../tools/pi_concurrency_test.py),
each Pi process asked for a different 120-line list with tools and
thinking disabled. Overlap runs from the last client’s first text
to the first client’s final text. The startup time includes launching
the clients on the Mac and contacting Mainframe.

| Pi clients | Peak decoding | Joint decode batches | All started (s) | Overlap (s) | Exact lists |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 187 | 0.90 | 3.29 | 2/2 |
| 8 | 8 | 629 | 1.86 | 9.87 | 8/8 |

In a separate test, half the clients ran Pi 1.10.0 and
half ran [Hermes 1.0.6](https://github.com/NousResearch/hermes-agent/tree/7cc97ea7350a834371e3744e0aa15c27bcc770bc).
Each received a private synthetic Python file, a different target
value and three turns. The agent had to read the file, change only
`DEFAULT_LIMIT` and reply `DONE`. The test checked every byte
of the result and verified that the working directory contained
only that file.

| Build | Clients | HTTP calls | Correct files | Sessions passed | Peak decoding | Joint decode batches | Output tokens | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | 4 | 12 | 4 | 4/4 | 4 | 95 | 592 | 15.45 |
| Earlier | 8 | 24 | 8 | 8/8 | 8 | 172 | 1,118 | 18.40 |
| Installed | 4 | 12 | 4 | 4/4 | 4 | 99 | 592 | 14.57 |
| Installed | 8 | 24 | 8 | 8/8 | 8 | 184 | 1,184 | 16.52 |

These runs include launching the clients, starting the local test
relays, inference and tool execution. The relays restricted each edit
to the fixture. They streamed Hermes replies and buffered Pi replies
to check the tool arguments before allowing execution. Both used
medium reasoning, temperature zero and seed 93. Pi had 384 output
tokens per turn and Hermes had 512 with `pyroclast_cache_tools` enabled.
Each row is one integration check. The earlier build used 16 host
checkpoints and output lengths varied, so these times cannot isolate
a change in engine speed.

After returning from 1M mode to 524K, I repeated the test with four
clients of each kind. Each file had 90 additional functions with
names unique to each workspace. The counts include the entire chat
at every turn, so a cached token can appear repeatedly. The relay
checked that the second request contained the file’s last function name.

| Run | Calls | Prompt tokens | Cached | Output | Peak decoding | Last function present | Correct files | Passed | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 24 | 145,150 | 86,722 | 1,033 | 8 | 8 | 8 | 8/8 | 30.55 |
| 2 | 24 | 145,218 | 88,739 | 1,171 | 7 | 8 | 8 | 8/8 | 32.24 |

### Normal service after agent traffic

After the short file and direct Pi tests, the API replay passed
40/40 turns in 33.93 seconds.
The standard benchmark passed 12/12 checks.
These are three-round medians for one request at a time. The prefill
rate counts only newly read tokens. Server decode timing excludes
the first token.

| Input tokens | Prefill tok/s | Decode tok/s | First token (s) | Hit output limit |
| --- | ---: | ---: | ---: | ---: |
| 43 | 163 | 117.3 | 0.292 | 2/3 |
| 4,095 | 3,906 | 110.6 | 1.108 | 0/3 |
| 16,359 | 4,374 | 103.8 | 3.827 | 2/3 |

The [independent histories](#eight-independent-tool-histories) then
passed 96/96 checks in 62.05 seconds.
The server read 496 new tokens per group of eight edits
after loading histories one at a time and 15,892 after
loading them together. Both counts match the fresh 64-checkpoint run.

### Large tool histories in 1M mode

The [temporary 1M procedure](../../../LINUX.md#occasional-1m-context-jobs)
kept both ports, eight slots and 64 host checkpoints. A separate Pi
profile with a 1,048,576-token limit reached the correct model and
returned a short code exactly. For the long prompts I used the HTTP
replay with generated files. It bypasses any history compaction or
file length limits in the clients. The replay used temperature
zero, seed 71 and no reasoning. The optional tool tokenization
cache was off.

The replay ran Pi first and Hermes second on the same engine. Each
started its own history and added a second file after nine revisions.
Pi used 6,000 functions per file, Hermes 3,800 with numbered lines
and JSON escaping. The first read starts a new conversation. The
second includes the preceding file, so its time measures adding
to the existing history. Prefill counts only new prompt tokens per
second of server prompt time. For a cold read of the entire window, see
[context limits](#context-limits).

| History | Prompt tokens | New tokens | Load (s) | Prefill tok/s | Cached per revision | Checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pi 1 | 490,219 | 490,219 | 155.5 | 3,156 | 490,207 | 10/10 |
| Pi 2 | 979,247 | 489,040 | 240.1 | 2,038 | 979,231 | 10/10 |
| Hermes 1 | 487,307 | 487,307 | 172.6 | 2,826 | 487,290 | 10/10 |
| Hermes 2 | 973,556 | 486,266 | 241.3 | 2,016 | 973,530 | 10/10 |

The server passed 40/40 checks. Each group includes a readiness
reply and three repetitions of three tasks. The short question checks
an exact status code at the end of simulated terminal output. The code
sample checks the 192-token limit and Python source markers. It does
not verify a working program. The copy forces the write tool and
checks its name, destination and the entire file. The times below are
medians over three repetitions and include the client’s request and
response.
The code columns show the first token, total time and decode rate.
Both decode rates use the server’s generation timing.

| History | Short answer (s) | Code first (s) | Code total (s) | Code tok/s | Copy (s) | Copy tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pi 1 | 0.30 | 0.33 | 2.22 | 101.1 | 2.68 | 205.0 |
| Pi 2 | 0.39 | 0.44 | 2.94 | 76.5 | 3.87 | 143.3 |
| Hermes 1 | 0.50 | 0.49 | 4.27 | 50.6 | 5.53 | 92.9 |
| Hermes 2 | 0.48 | 0.47 | 3.43 | 64.5 | 4.11 | 140.9 |

The sensor ran every 250 ms throughout each replay, including the
reads, generation and client overhead. Times below include the
benchmark process starting and writing its data. The pacing target
remained 81 °C.

| Replay | Elapsed (s) | Hotspot median (°C) | p95 (°C) | Peak (°C) | Samples ≥90 °C | Memory peak (°C) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pi | 434.8 | 83 | 88 | 90 | 17/1,739 | 86 |
| Hermes | 470.5 | 84 | 88 | 91 | 30/1,882 | 86 |

### Reclaiming idle GPU memory

In 1M mode, the server reported **1,540,096 tokens**
of physical KV capacity across all slots. After the Pi replay, its
idle history could stay in GPU memory alongside the first Hermes file.
The second Hermes file needed more room.

I sampled `/stats` once a second from the end of the first Hermes
history through the second. In two consecutive readings,
`kv_bytes` fell from 14.10 to 4.84 GiB while one
request kept a reservation of 974,848 tokens.
The [scheduler](../../../src/server.rs) can [free idle pages](../../../src/slots.rs)
for the growing history. All 272 samples reported `kv_blocked`
at zero. Brief waits between samples would not appear here.

For a large job, finish one history before starting the next. Keep
the early messages unchanged across revisions. The server can reclaim
an idle prefix under pressure, so a later return to it may need
another read.

To check the switch back to 524K, I interrupted the helper while the
server was generating a 192-token coding sample. The caller received
all 192 tokens. The helper stopped the large process and restarted
the usual service. Both ports reported 524,288 tokens and eight slots
with the same executable hash.

### Foreground requests during background work

The [load test](../../../tools/bench_load.py) kept eight slots configured
and varied the number of busy background clients. Each run submitted
24 mixed tasks at priority 0, with new work replacing completed tasks.
A foreground client requested up to 16 tokens at priority 50 after the
first background token, then after eight and sixteen background tasks.
All requests in a run shared a prefix of 96 records. Each run used a
fresh marker.

There were 4 runs per setting. The combined rate counts all generated
tokens divided by the sum of elapsed times. Latencies are measured on
Mainframe. Each row covers 96 background and 12 foreground requests.
The p95 gap uses each background stream’s longest pause between chunks.
The percentiles use nearest ranks. The last column counts all preemptions.

| Background clients | Combined tok/s | Background first p95 (s) | Gap p95 (s) | Foreground first p50 (s) | Worst first (s) | Worst finish (s) | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 153.3 | 1.094 | 0.090 | 0.171 | 0.294 | 0.745 | 0 |
| 6 | 166.5 | 1.186 | 0.183 | 0.168 | 0.263 | 0.835 | 0 |
| 7 | 163.4 | 1.161 | 0.094 | 0.162 | 0.218 | 0.783 | 0 |
| 8 | 172.9 | 1.224 | 0.121 | 0.176 | 0.235 | 0.835 | 4 |

During a 160-second window in this sweep, the GPU hotspot
was 81 °C at the median, 82 °C at the 95th percentile and 86 °C
at the peak. The [sensor tool](../../../tools/bench_linux_power.py)
collected 641 readings with `--observe 160`. The window includes
several worker counts.

### Priority with all eight slots in use

I repeated the eight-worker workload with the foreground requests
at priority 0 and 50. Only the trial marker and the priority sent
to the server varied. Each setting ran first and last in one
block of four trials. Each row covers 4 runs. The three milestone
columns show the median seconds until the first foreground token
at that point in a run. The two worst times cover all 12 foreground
requests at each setting.

| Priority | Combined tok/s | After first token (s) | After 8 jobs (s) | After 16 jobs (s) | Worst first (s) | Worst finish (s) | Preemptions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 173.6 | 2.457 | 0.178 | 0.218 | 2.574 | 3.222 | 0 |
| 50 | 170.3 | 0.192 | 0.176 | 0.263 | 0.273 | 0.915 | 4 |

The biggest difference came when the first worker began to decode.
Raising the foreground priority cut the median wait for its first
token from **2.46 to 0.19 seconds**. Across the whole
workload, combined throughput fell by 1.9%. The later requests
arrived as workers finished and priority made much less difference.
The foreground tests used short answers with a shared prefix.

On Mainframe, keep eight slots enabled. Use `"priority": 50` on
the main agent’s request when interactive latency matters and leave
background requests at 0. For long, independent prompts, leave a
slot free for the main agent. A preempted prompt can lose work on
its unfinished chunk. See the [scheduling rules](../../../LINUX.md#scheduling).

## Reproduction

The server measurements used Mainframe, a single Radeon RX 7900 XTX
(24 GiB, gfx1100), Ryzen 7 5700X, 96 GiB RAM, Ubuntu 26.04, ROCm 7.1,
Rust 1.99.1 and AVX2. The model was NemoChonk Nano 95B A7B Preview
Uncensored MXFP4_MOE, with the Q8_0 MTP head, three guesses and FP16 KV.
Huge pages were enabled and the GPU hotspot target was 81 °C.

The build comparisons used the default 16 host checkpoints unless
stated otherwise. For the chosen Mainframe configuration, add
`--checkpoints 64` to the launch command. Use the same checkpoint count
on both sides when comparing code changes.

The baseline is `46feb8b`. Both 0.5.5 executables include upstream
`2d70b11`. The [previous report](../mainframe-coder-20261224/README.md)
gives the 0.4.2 setup and the original 0.5.5 comparison. The executable
hashes in [metrics.json](metrics.json) distinguish the builds.

Start with a [Linux release build](../../../LINUX.md). Stop the
existing engine before loading **any** model, including for calibration,
`check`, `same` or `bench`. Run one engine at a time. Calibrate once
on the [same 18 chats](../../../tools/calibration-prompts.txt) and
reuse that file. The examples below use loopback ports for tests.
The normal service uses 8083 and 8082.

```bash
export PYROCLAST_HOTSPOT_C=81 PYROCLAST_HUGEPAGES=1
tools/run-linux.sh expert-profile --prompts tools/calibration-prompts.txt --n 160 --out agents.eprof
tools/run-linux.sh serve --bind 127.0.0.1 --port 18083,18082 \
  --ctx 524288 --parallel 8 --guess 3 --chunk 16384 --threads 8 --reserve 2 \
  --prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --prefill-flush-events 32 \
  --prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on \
  --swaps 32 --memory 320 --belt 3 --expert-profile agents.eprof
```

Use the current benchmark clients for both builds. Set
`BENCH_SETTINGS` to the machine, build and server flags for that
trial. Use a new output directory for each build and configuration.
The commands below assume Bash and an idle server.

```bash
base=http://127.0.0.1:18083
out=docs/bench-results/my-agent-run
mkdir -p "$out"
args=(--base "$base" --settings "${BENCH_SETTINGS:?describe the machine, build and server flags}")
```

For each of the following commands, restart the test server first.
For the context check, repeat with `--ctx 1048576` and a different
output file. The worker tests keep eight slots enabled.

```bash
python3 tools/bench_turns.py "${args[@]}" --marker MAPLE --rounds 3 --out "$out/turns.json"
python3 tools/bench_turns.py "${args[@]}" --cases archive --marker JUNIPER --rounds 3 --out "$out/archive.json"
python3 tools/bench_prefill.py "${args[@]}" --marker SPRUCE --rounds 3 --out "$out/prefill.json"
python3 tools/bench_workers.py "${args[@]}" --workload code --marker MAPLE --limit 192 --out "$out/code.json"
python3 tools/bench_workers.py "${args[@]}" --workload mixed --marker MAPLE --limit 192 --out "$out/mixed.json"
python3 tools/context_test.py "${args[@]}" --seed 1427 --out "$out/limit-524288.json"
```

The archive benchmark uses the same 90 request bodies, order and
checks as the development replay. The current tool summarizes them
directly. The baseline turn replay records its failed check before
returning a nonzero exit code.

For the main coding, standard and agent tests, start fresh once and run
the following **on the same process** in order. The upstream coding
sample followed these three tests, with only the URL adjusted to the
loopback test port.

```bash
python3 tools/bench_coder.py "${args[@]}" --marker APRIL --rounds 3 --strict --out "$out/coder.json"
python3 tools/bench.py --base "$base" --rounds 3 --out "$out/standard" \
  --gpu 'AMD Radeon RX 7900 XTX' --cpu 'AMD Ryzen 7 5700X' --ram-gib 96
python3 tools/bench_agents.py "${args[@]}" --marker MAPLE --limit 192 --rounds 3 \
  --cases solo,short,four,eight,shared,join_shared,priority --out "$out/agents.json"
```

For the slot and checkpoint tests, restart with the indicated change
for each invocation. Keep the two sweeps separate.

```bash
# With --parallel 1, 4 and 8 in turn, set slots to the current cap.
python3 tools/bench_agents.py "${args[@]}" --marker CANOPY --rounds 3 --limit 192 \
  --cases solo,four,eight --out "$out/slots-$slots.json"
# With --parallel 8 and --checkpoints 16, 32 and 64 in turn, set depth to that count.
python3 docs/bench-results/mainframe-agent-20261224/checkpoint_sweep.py "${args[@]}" \
  --marker CYPRESS --out "$out/checkpoints-$depth.json"
```

For the repeat comparison, start the earlier, new, new and earlier
builds in that order. Run the four checks below in sequence after
each start, using a distinct output directory each time.

```bash
python3 tools/bench_prefill.py "${args[@]}" --marker SPRUCE --rounds 4 --out "$out/repeat.json"
python3 tools/bench_workers.py "${args[@]}" --marker MAPLE --workload code --workers 1,4,8 \
  --limit 192 --out "$out/repeat-code.json"
python3 tools/bench_workers.py "${args[@]}" --marker MAPLE --workload mixed --workers 1 \
  --limit 192 --out "$out/repeat-mixed.json"
python3 docs/bench-results/mainframe-agent-20261224/prepare.py --port 18083 \
  --settings "$BENCH_SETTINGS" --out "$out/prepare.json"
```

The repeat test used the prefill and worker clients with an extra
thread sampling GPU sensors every 160 ms during each batch. Each standalone
command measures the same inputs without sensor polling. The instrumented
profile used `PYROCLAST_STAMPS=1` and three repetitions of 13, 52, 102
and 198 generated source blocks. Isolated experiments in the engine
section used development builds to switch kernels and record
intermediate timings. The release runs cover the integrated changes.
For the prompt-only test with the real tokenizer, follow the
[tool replay instructions](../hermes-tool-cache-20261222/README.md#prompt-assembly)
with the service stopped and the release build from this fork.

### Repeating the service checks

For [direct Pi sessions](../../../LINUX.md#verify-concurrent-pi-sessions),
use the published Pi test on the client machine with an idle server.
The mixed client file checks used a separate local harness. The
HTTP replays use generated inputs and require no agent installation.

For the large histories, switch an idle Mainframe service to
[1M mode](../../../LINUX.md#occasional-1m-context-jobs). Run both
commands from a second shell on Mainframe. Set `BENCH_SETTINGS` there
to include `--ctx 1048576 --checkpoints 64` and the other machine,
build and service details. Use a fresh directory.

```bash
out=docs/bench-results/my-1m-session
mkdir -p "$out"
args=(--base http://127.0.0.1:8083 --settings "${BENCH_SETTINGS:?describe the 1M server}")
for agent in pi hermes; do
  python3 tools/bench_turns.py "${args[@]}" --cases archive --archive-1m "$agent" \
    --marker SEQUOIA --rounds 3 --out "$out/$agent.json"
done
```

Return the service to 524,288 tokens before using the normal profile.

The foreground test used the normal 524,288-token window and 64
host checkpoints. Set `BENCH_SETTINGS` accordingly. Each number in
the loop runs one batch of 24 background and three priority requests.

```bash
out=docs/bench-results/my-worker-run
mkdir -p "$out"
i=0
for workers in 4 6 8 7 6 7 4 8 7 8 6 4 8 4 7 6; do
  i=$((i + 1))
  marker=$(printf '%02d' "$i")
  python3 tools/bench_load.py --workers "$workers" --jobs 24 --limit 128 --rounds 1 \
    --marker "LINDEN-$marker" --settings "${BENCH_SETTINGS:?describe the 524K server}" \
    --out "$out/$marker.json"
done
```

For the priority comparison, run the following from the fork root
on the same idle service. The wrapper changes the priority in the
outgoing request. It keeps the three foreground tasks in the same
positions in the results.

```bash
python3 -B - <<'PY'
import sys
sys.path.insert(0, "tools")
import bench_load

client = bench_load.Client("http://127.0.0.1:8083")
original = bench_load.stream
def send(base, body, first):
    if body["priority"] == 50:
        body = dict(body, priority=current)
    return original(base, body, first)

bench_load.stream = send
for i, current in enumerate([0, 50, 50, 0, 50, 0, 0, 50], 1):
    tag = f"LARCH-{i:02d}"
    run = bench_load.workload(client, tag, 8, 24, 128)
    fg = run["requests"][-3:]
    print(tag, current, [round(x["ttft"], 3) for x in fg], run["preemptions"])
PY
```
