# Pyroclast — Linux / AVX2 fork

> [!IMPORTANT]
> **This fork is tuned specifically for Mainframe, my personal home server.**
> I run several coding agents on a single Radeon RX 7900 XTX (24 GiB), a Ryzen 7 5700X and 96 GiB of RAM.
> The [recommended settings](LINUX.md#concurrent-agents-on-one-radeon) reflect that hardware and workload.

See [how this fork differs from upstream](docs/FORK-DIFFERENCES.md) for the feature list, Mainframe settings and a file-by-file comparison.

This fork of [AlienTekOrigin/Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) combines Linux support and Radeon tuning with upstream AVX2 and AVX-512 CPU kernels. It runs NemoChonk Nano 95B MXFP4_MOE on an RX 7900 XTX using CPU/GPU expert splitting, with an OpenAI-compatible API, image input, tool calls, JSON schemas and speculative decoding.

## Alternate models on Mainframe

The same build supports both alternate models. Start one foreground session at a time. Each launcher checks that NemoChonk is idle, reserves the GPU and restores the original service on Ctrl+C. Append `--check` to inspect the setup without switching.

| Profile | Start from the checkout | Slots | Loopback ports |
| --- | --- | ---: | --- |
| [DeepSeek V4.1 Flash](LINUX.md#using-deepseek-as-an-alternate-model) | `tools/mainframe-deepseek.sh --128k` | 8 | 8083 and 8082 |
| [Muse Glimmer 1.5 30B Unbound](LINUX.md#glimmer-unbound-on-mainframe) | `tools/mainframe-glimmer.sh` | 1 | 18083 and 18082 |

Use 128K for everyday work. For a longer session, omit `--128k` on DeepSeek or add `--256k` on Glimmer. The [DeepSeek measurements](docs/bench-results/mainframe-deepseek-20261225/README.md) include a `--single` option for one long document. The [Glimmer measurements](docs/bench-results/mainframe-glimmer-20261225/README.md) cover images, draft tuning, cache reuse and temperature limits. Each model has its own settings. The weights live outside Git.

## Concurrent NemoChonk chats

Run one server with `tools/run-linux.sh serve --parallel 8 --ctx 524288`.
On Mainframe I also use `--tail-checkpoint on --checkpoints 64` to
[retain more of each agent's tool history](docs/bench-results/mainframe-agent-20261224/README.md#eight-independent-tool-histories).
Point each agent at `http://127.0.0.1:8083/v1`. The main agent can send
`"priority": 50` in the request body. Workers default to priority zero.
The [Linux guide](LINUX.md#concurrent-agents-on-one-radeon) covers shared
prefixes, per-request limits, the KV memory budget and optional DFlash2.
The [Mainframe benchmarks](docs/bench-results/mainframe-optimization-20261223/README.md)
compare slot counts, latency under load and MTP against DFlash2.

For coding agents, see the [Hermes setup](LINUX.md#reusing-tool-encodings-for-hermes)
and [Pi and Hermes measurements](docs/bench-results/mainframe-agent-20261224/README.md).
The [agent replay](tools/bench_turns.py) checks file names, tool arguments
and edit text through follow-up turns. The [coding benchmark](docs/bench-results/mainframe-coder-20261224/README.md)
also measures generation of new Python and Rust code.

The [one-to-eight worker sweep](docs/bench-results/mainframe-workers-20261223/README.md)
measures how the number of active clients affects total throughput and the
speed of each stream on the December 23 Mainframe build.

The [Mainframe RAM and CPU guide](docs/bench-results/mainframe-ddr4-20261225/README.md) shows how to test the mixed 96 GiB DDR4 setup, repeat the NemoChonk benchmark and decide whether a Ryzen 9 5950X would help.

## Mainframe on 0.6.21

[Upstream through `28c1cb0`](https://github.com/AlienTekOrigin/Pyroclast/commit/28c1cb01cd1de74dbe84c995081b0a5be469a109)
adds [OpenCode setup](docs/USAGE.md#opencode) to the browser interface.
The inference code is unchanged from 0.6.2. In [two launches of the final build](docs/bench-results/mainframe-ddr4-3200-20261226/README.md#final-build-0621)
at DDR4-3200 and an 81 °C target, median generation after 16K went from
**142.4 to 155.5 tok/s** compared with 0.5.11 (+9.2%).
Eight clients together went from **294.1 to 282.7 tok/s** (-3.9%).
Both builds ran the same uncensored model with `--parallel 8`.

### Inference changes in 0.6.2

[Upstream through `c23b529`](https://github.com/AlienTekOrigin/Pyroclast/commit/c23b5291eb982c62d6f5a0210a8f6b7fa85e0496)
changes how NemoChonk guesses tokens and handles short follow-ups in
very long chats. It adds [GSQ-RCO weights](docs/MODELS.md#nemochonk-in-2-and-3-bits-gsq-rco)
and [compressed KV](docs/MODELS.md#a-chat-in-fewer-bits). Mainframe keeps
the uncensored MXFP4 model with FP16 KV for `--parallel 8`.

In the [Mainframe comparison with 0.5.11](docs/bench-results/mainframe-ddr4-3200-20261226/README.md#upstream-062-at-ddr4-3200)
at DDR4-3200 and an 81 °C target, generation after 16K rose from
**142.4 to 152.5 tok/s**. Eight clients together fell from **294.1 to
282.1 tok/s**. Prefill changed by less than 1%. Both 16K test orders
favored the new build at 81 °C. At 77 °C, 16K generation changed by
only 0.7%. Responses differed between versions, so the measured rates
apply to these prompts.

For [eight simultaneous clients](docs/bench-results/mainframe-ddr4-3200-20261226/README.md#eight-clients-on-062)
on the same 0.6.2 binary at 81 °C, the fork's `--parallel 8` scheduler
delivered **43.3% more throughput** than upstream's `--slots 8` (282.1
versus 196.9 tok/s). The median longest gap between streamed chunks
fell from 396 to 47 ms. With one short request, `--slots 8` started
the reply 47 ms sooner. At 77 °C the eight-client advantage was 31.9%.

### RAM and the 0.6.1 update

In the [December 26 comparison](docs/bench-results/mainframe-ddr4-3200-20261226/README.md),
moving from DDR4-2133 to DDR4-3200 cut the median wait for NemoChonk's
first token on a short prompt from **308 to 255 ms**. Prefill rose 5.3%
at 4K and 2.9% at 16K. Generation rose 2.2% on short prompts and fell
9.4% after 16K on the first comparison. A [replay](docs/bench-results/mainframe-ddr4-3200-20261226/README.md#why-did-generation-slow-down-after-16k)
at 3200 reached 116.2 tok/s after 16K, close to the 2133 baseline
of 115.4. At 3200 the service's 81 °C target raised the median to
131.5 tok/s in the same one-second-pause test.

With RAM held at 3200, the 0.6.1 merge lifted median prefill by 2.2% at
4K and 1.0% at 16K in the same test. Eight clients together generated
about 211 tok/s on both builds with `--parallel 8` and a 77 °C target.

[Upstream through `ffb1d4a`](https://github.com/AlienTekOrigin/Pyroclast/commit/ffb1d4a937e7e0537803e3d708c643973bdd7668) adds a browser interface, more GGUF
formats, a search optimization beyond 131,072 tokens and a separate
[`--slots` scheduler](docs/USAGE.md#several-agents-at-once).
Mainframe still uses [`--parallel 8`](LINUX.md#concurrent-agents-on-one-radeon)
for NemoChonk and DeepSeek. Choose one scheduler per process.

### NemoChonk after 0.5.11

The previous merge included [upstream through `8984cd6`](https://github.com/AlienTekOrigin/Pyroclast/commit/8984cd66852922b986c9b7e92bc5549cfc101f8e),
including [PR #68](https://github.com/AlienTekOrigin/Pyroclast/pull/68).
NemoChonk now starts with a built-in ranking of frequently used experts.
A [custom expert profile](LINUX.md#expert-placement-and-repeatability) still takes precedence.
With more than 18 GiB of VRAM, MTP can search 131,072 tokens per single
guess. The target model verifies each guess. See the [Mainframe comparison](docs/bench-results/mainframe-nemochonk-68-20261225/README.md)
for results on the 7900 XTX.

### Previous merge at 0.5.11

On RDNA 3, DeepSeek uses matrix instructions for prompt attention.
The [experimental RDNA 4 path](docs/HARDWARE.md#deepseek-on-an-rx-9000-card-testers-wanted)
requires `PYROCLAST_MATRIX_ATTN=1` on those cards.
The fork passes each request's own KV page table to that kernel. With
DSpark enabled, the draft uses the request's seed and token position
when sampling from the full vocabulary.

Glimmer can reuse more work during long chats and choose between short
and wide draft passes. The [3-bit model](docs/MODELS.md#the-3-bit-file)
has a separate `--model muse-3bit` option. The Mainframe launcher keeps
the Unbound Q4_K_M model, its DFlash draft and its temperature settings.
The [Mainframe checks and timings](docs/bench-results/mainframe-upstream-0511-20261225/README.md) cover all three models on the 7900 XTX and Ryzen 7 5700X.
The [upstream benchmarks](docs/bench-results/v0.5.11/README.md) use a different CPU and runtime setup.

### Previous merge at 0.5.10

This merge included [AlienTekOrigin/Pyroclast at `2cb102c`](https://github.com/AlienTekOrigin/Pyroclast/commit/2cb102c9d5d2c86f4ad9cb76438134ec3d6ebc8d).
The [Responses API](docs/USAGE.md#api) uses the same scheduler as chat
completions. Each request can set its own reasoning budget and priority.
This update also added [DeepSeek V4.1 Flash](LINUX.md#deepseek-v41-flash)
and [Qwen3.8-Flash-Next](docs/MODELS.md#qwen38-flash-next), both with image support.
Qwen3.8 gained concurrent requests with `--slots` in a later release.
If you omit `--ctx`, Pyroclast aims
for the model's longest context that fits. The Mainframe service sets its
NemoChonk limit explicitly.

### Previous merge at 0.5.5

That merge included [AlienTekOrigin/Pyroclast at `2d70b11`](https://github.com/AlienTekOrigin/Pyroclast/commit/2d70b1186f374165f31bf0cc6dc6e7b2a24c904d).
It added copy candidates from numbered files, RAM-backed KV streaming for
single-context runs, optional SSD expert loading, Qwen4 Unbound and the
upstream Linux monitor. See [Linux settings](LINUX.md#memory-and-diagnostics)
for how these options interact with multiple slots.
The [Mainframe merge report](docs/bench-results/mainframe-upstream-055-20261223/README.md)
compares the two versions on the same RX 7900 XTX.

## Earlier Linux results

The earlier Linux build incorporated upstream 0.2.0 through [`99836cd`](https://github.com/AlienTekOrigin/Pyroclast/commit/99836cd9f88871cf7940e767d4c47a5f2133e8c9).
That update brought Muse Glimmer support, additional Qwen4 weight and KV cache
formats, the `/status` and `/metrics` endpoints, and better prompt reuse for
NemoChonk follow-ups with reasoning disabled. The fork keeps the Ubuntu
launcher, native image decoding, `--allow-host` and prefill tuning options.
See the [RX 7900 XTX validation](docs/bench-results/linux-avx2-99836cd/README.md)
and [Linux setup](LINUX.md).

The earlier merge included upstream 0.2.0 through [`5528b31`](https://github.com/AlienTekOrigin/Pyroclast/commit/5528b310dceb1b80fa0dd20d3e76b6bed8a0282a).
That merge added support for official NemoChonk MXFP4 weights. The prefill kernels
and memory management work alongside the fork’s adaptive CPU scheduling. See
[Linux setup](LINUX.md) for Tailscale, proxy options and startup checks.
The [RX 7900 XTX validation](docs/bench-results/linux-avx2-5528b31/README.md)
covers the fix for partially filled attention tiles.

The merge through `262af31` incorporates [tanc’s upstream Linux port](docs/LINUX-PORT.md)
and its Fedora benchmarks on a Ryzen 9 5950X. The fork retains its Ubuntu
launcher, native image decoding, prefill tuning and Tailscale Serve support.
See [Linux options](LINUX.md#implementation) and the [5700X validation run](docs/bench-results/linux-avx2-262af31/README.md).

### Earlier Linux merges

The merge through `32b0bc0` brought upstream CPU dispatch to both models.
See the [CPU dispatch validation](docs/bench-results/linux-avx2-32b0bc0/README.md).

Tested on Ubuntu 26.04.1 LTS, Ryzen 7 5700X (8 physical cores), RX 7900 XTX (24 GiB VRAM), 92 GiB usable RAM, HIP 7.1 and LLVM 21.1.8. Context 131,072 tokens, 8 CPU workers, 4 GiB VRAM reserve. Medians of three one-round runs of `tools/bench.py` after API validation warmed the expert cache.

| Prompt | Before read tok/s | Merged read tok/s | Before generation tok/s | Merged generation tok/s |
| --- | ---: | ---: | ---: | ---: |
| short | 91.4 | 120.4 | 59.5 | 77.8 |
| prompt-4k | 948.9 | 900.0 | 71.4 | 81.5 |
| prompt-16k | 1436.7 | 1500.8 | 70.5 | 78.0 |

Merged upstream `079e376`, including the exact-zero column optimization (ported to AVX2), adaptive staging ring, page-lock fallback, additional Radeon targets and KV-growth deadlock fix. All ten GPU targets compile. On the RX 7900 XTX, 34 unit tests (including the vocabulary test), 38 API checks, decoding consistency, and 12/12 sanity checks in each of three benchmark runs passed. The Linux event-lifetime fixes are retained. Other GPU targets have not been tested on hardware in this fork. See [Linux installation and validation](LINUX.md) and [merged benchmark evidence](docs/bench-results/linux-merge/summary.json).

The December 21 upstream merge through `374f1b9` includes both Qwen4 35B-A3B
quantizations and their AVX2 CPU kernels, plus the Tailscale HTTPS server option.
All ten Radeon targets compiled. The NemoChonk API and decoding regression suite
passed, as did Qwen4's synthetic CPU and GPU reference tests on the RX 7900 XTX.
The Qwen4 model files were absent on this host. See the [new Linux validation](LINUX.md#december-21-upstream-merge-validation)
and [NemoChonk benchmark run](docs/bench-results/2026-12-21-pyroclast-xtx-072154/README.md).

## Linux performance tuning (December 21)

On the Ryzen 7 5700X / RX 7900 XTX Linux test machine, the December 21
configuration used a 262,144-token context, 8 CPU workers, 2 GiB VRAM reserve,
16,384-token chunks, and the prefill scheduling options below. Each API column
is one run of `tools/bench.py --rounds 1` against a freshly started server.

| Prompt | Original prefill tok/s | Tuned prefill tok/s | Original decode tok/s | Tuned decode tok/s |
| --- | ---: | ---: | ---: | ---: |
| Short | 98.0 | 123.3 | 66.9 | 72.6 |
| 4K | 805.1 | 2910.4 | 74.8 | 87.1 |
| 16K | 1527.4 | 3514.0 | 77.2 | 85.7 |

For a separate direct source-code benchmark, 16K prefill improved from
1,055 to 3,571 tok/s (three-round medians). A single 64K run after the second
tuning round reached 3,284 tok/s, compared with 2,961 tok/s after the first round.

```bash
tools/run-linux.sh serve --ctx 262144 --threads 8 --reserve 2 \
  --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32
```

All 38 API checks, 12 benchmark sanity checks, and decoding consistency checks
passed. See [first tuning round](docs/bench-results/prefill-tuning-20261221/README.md)
and [second tuning round](docs/bench-results/prefill-tuning-20261221/round2/README.md)
for raw results, including the 64K comparison and the 16K generation cap.

The [third tuning round](docs/bench-results/prefill-tuning-20261221/round3/README.md)
optimized AVX2 expert computation. With the same settings, median generation
on three identical pairs of 16K source-code prompts rose from 149.0 to 153.8
tok/s. All 768 generated token IDs matched. Prefill held steady at about
3,570 tok/s.

The [fourth tuning round](docs/bench-results/prefill-tuning-20261221/round4/README.md)
changed how the RX 7900 XTX reads packed weights during prefill. On the same
16K inputs, median prefill rose from 3,570 to 3,724 tok/s (+4.3%). Median
generation remained at 153.8 tok/s. All three continuations matched.

On the same machine, adding `--prefill-cpu-cost-1k 4` to the settings
above shifts more work to the CPU for short prompts. Across
[15 matched code prompts](docs/bench-results/short-prefill-20261221/README.md)
with 135 to 4,648 fresh tokens, total prefill time fell 11.2% and total
time to first token fell 11.0% compared with the fixed cost of 64.

## Linux quick start

Install Rust 1.99.1, the Linux ROCm/HIP runtime and LLVM device libraries, and GdkPixbuf with its image codecs. The Ubuntu 26.04 user-local dependency helper is available if needed.

```bash
python3 tools/bootstrap-linux.py  # optional, Ubuntu 26.04
source tools/env-mainframe.sh
python3 tools/download_models.py
cargo build --release
cargo test --release
tools/run-linux.sh probe
tools/run-linux.sh serve --ctx 131072 --threads 8
```

The API listens on `http://127.0.0.1:8083/v1`. See [LINUX.md](LINUX.md) for toolchain overrides, exact model revisions, service installation, and limitations. AVX-512 remains available through runtime dispatch. The Windows path has not been retested in this fork.

The original project and license are credited below. The following original README documents the upstream Windows setup and its separately measured benchmarks.

---

<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: large AI models on one Radeon graphics card. Measured on an RX 7900 XTX. NemoChonk Nano 95B: writes 205 and reads up to 5,397 tokens per second, first token after 163 ms; Qwen4 35B-A3B: writes 298 and reads up to 7,126 tokens per second, first token after 136 ms; Muse Glimmer 1.5 30B: writes 165 and reads up to 1,603 tokens per second, first token after 162 ms; Qwen3.8-Flash-Next: writes 90 and reads up to 3,260 tokens per second, first token after 496 ms; DeepSeek V4.1 Flash: writes 48 and reads up to 2,176 tokens per second, first token after 854 ms">
</p>

<p align="center">
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/version-0.6.21-257de0" alt="Version 0.6.21"></a>
  <a href="docs/HARDWARE.md"><img src="https://img.shields.io/badge/GPU-RDNA%203%20%7C%20RDNA%202%20and%204%20(experimental)-ED1C24?logo=amd" alt="GPU: Radeon RDNA 3; RDNA 2 and 4 experimental"></a>
  <a href="docs/HARDWARE.md#ram-and-system"><img src="https://img.shields.io/badge/OS-Windows%2011%20%7C%20Linux-0078D4" alt="Windows 11 and Linux"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-noncommercial-lightgrey" alt="License: noncommercial"></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/alientekorigin"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=black" height="40" alt="Buy me a coffee"></a>
</p>

<p align="center">
  <b><a href="#getting-started">Getting started</a></b> ·
  <a href="#models">Models</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#will-it-run-on-my-pc">Hardware</a> ·
  <a href="#documentation">Documentation</a>
</p>

Pyroclast runs large AI models on your own PC with one AMD Radeon card. It is written from scratch in Rust, with its own GPU code for every
model it supports. You use it on a page in your browser: get a model there, start it, chat, and watch what it does. Chat apps and coding tools connect to it as they would to OpenAI,
except that nothing leaves your computer.

<p align="center">
  <a href="docs/USAGE.md#page-in-the-browser"><img src="docs/img/page-status.png" width="880" alt="The Status page of Pyroclast with 4-bit Qwen4 at work: reading 5,879 and writing 433 tokens per second in total, four agents with their speeds, graphs of the last minute, what limits the speed, the load of the PC and what fills the graphics memory"></a><br>
  <sub>Version 0.6.1 with 4-bit Qwen4 and four agents at once on an RX 7900 XTX. <a href="docs/USAGE.md#page-in-the-browser">More about the page</a></sub>
</p>

**New in 0.6.21:** [one click puts your models into opencode](docs/USAGE.md#opencode). [Changelog](CHANGELOG.md#0621---2026-12-26)

**New in 0.6.2:** a fix for very long NemoChonk chats, [longer chats in the same memory](docs/MODELS.md#a-chat-in-fewer-bits) for NemoChonk and Muse, and [NemoChonk in 2 and 3 bits](docs/MODELS.md#nemochonk-in-2-and-3-bits-gsq-rco). [What else changed](CHANGELOG.md#062---2026-12-26)

> [!NOTE]
> **Testers wanted:** the page on Linux, where it has not been tried yet; [NemoChonk and 8-bit Qwen4 with 32 GB of RAM](docs/bench-results/2026-12-23-experts-on-ssd/README.md) and an SSD, and
> [4-bit Qwen4 with 32 GB](docs/bench-results/2026-12-22-table-on-ssd/README.md) and a 12 or 16 GB card, both only measured by limiting a bigger PC ([tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/29));
> and the [RX 6000 series](docs/HARDWARE.md#testing-on-an-rx-6000).

## Models

| Model family | What runs | Needs | Longest chat |
| --- | --- | --- | ---: |
| **[NemoChonk Nano 95B](docs/MODELS.md#nemochonk-nano-95b)** | the original and [finetunes](docs/MODELS.md#nemochonk-finetunes-and-other-files) | 28 GiB of RAM (2-bit) to 47 GiB (4-bit), or 32 GB and an SSD | 1,048,576 tokens |
| **[Qwen4 35B-A3B](docs/MODELS.md#qwen4-35b-a3b)** | the original and [finetunes](docs/MODELS.md#qwen4-finetunes-and-other-files) | 29 GiB of RAM (3-bit) to 53 GiB (8-bit), or 32 GB and an SSD | 675,840 tokens |
| **[Muse Glimmer 1.5 30B](docs/MODELS.md#muse-glimmer-15-30b)** | the original and [finetunes](docs/MODELS.md#muse-finetunes-and-other-files) | a card with 16 GB (3-bit) to 24 GB (4-bit) | 761,856 tokens |
| **[Qwen3.8-Flash-Next](docs/MODELS.md#qwen38-flash-next)** | one 4-bit file | 96 GB of RAM, a 24 GB card and an SSD | 262,144 tokens |
| **[DeepSeek V4.1 Flash](docs/MODELS.md#deepseek-v41-flash)** | one 2-bit file | 96 GB of RAM, a 24 GB card and a fast SSD | 1,048,576 tokens (262,144 in the Mainframe launcher) |

All of them read pictures, call tools, answer in JSON and think before they answer, if you want. Finetunes run in the common formats; the page checks a file before you download it.
The longest chat is what fitted on a card with 24 GB, with the smallest file of the family; larger files leave less room. [Which file to take, and all tested ones](docs/MODELS.md#which-one)

## Benchmarks

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/models-dark.svg">
  <img src="docs/img/models-light.svg" width="880" alt="Pyroclast against another engine. NemoChonk Nano 95B against Valinor: writes 205 instead of 154 tokens per second, reads 5,001 instead of 2,588. Qwen4 35B-A3B, 4-bit against Avalon: writes 298 instead of 157 tokens per second, reads 6,631 instead of 3,987. Qwen4 35B-A3B, 8-bit against Avalon: writes 203 instead of 122 tokens per second, reads 6,095 instead of 4,068. Qwen4 35B-A3B, 3-bit against Avalon: writes 305 instead of 169 tokens per second, reads 6,691 instead of 5,321. Muse Glimmer 1.5 30B, 4-bit against Avalon: writes 165 instead of 84 tokens per second, reads 1,572 instead of 1,090. Muse Glimmer 1.5 30B, 3-bit against Avalon: writes 240 instead of 107 tokens per second, reads 1,502 instead of 1,074. Qwen3.8-Flash-Next, 4-bit against Avalon: writes 90 instead of 69 tokens per second, reads 2,716 instead of 2,022. DeepSeek V4.1 Flash, 2-bit, not compared: writes 48 tokens per second, reads 1,549.">
</picture>

Reading speed depends on the length of the prompt, and the lead shrinks with longer ones: with Qwen4 in 8 bits, the two engines are about equal at 32K tokens.
Pyroclast itself no longer slows down with long prompts of Qwen4: [130,000 tokens are read as fast as 32,000](docs/bench-results/2026-12-22-long-prompts/README.md).
One quick run each, so small differences mean nothing. Avalon cannot run DeepSeek V4.1 Flash, so there is no comparison for it.

**Writing code:** where a coding tool shows files and the model repeats parts of them, 0.5.5 is [7 to 21% faster than 0.5.3](docs/bench-results/2026-12-23-copies/README.md#with-version-055).

**[All numbers](docs/BENCHMARKS.md)** · [NemoChonk](docs/benchmarks/nemochonk.md) · [Qwen4](docs/benchmarks/qwen4.md) · [Muse Glimmer](docs/benchmarks/muse.md) · [Qwen3.8-Flash-Next](docs/benchmarks/flash-next.md) · [DeepSeek](docs/benchmarks/deepseek.md) · [from version to version](docs/benchmarks/versions.md)

## Will it run on my PC?

| | Graphics card | Processor | System |
| --- | --- | --- | --- |
| ✅ **Tested**, some with [certain models only](docs/HARDWARE.md#graphics-cards) | RX 7900 XTX, RX 7900 XT, RX 7800 XT, RX 9070 XT, RX 9060 XT, RX 6800 XT | Ryzen 9 9950X3D and 5950X, Ryzen 7 5700X, 5800X3D and 7700 | Windows 11, Windows 10 (one report), Linux (the page not yet) |
| 🟡 **Should work** | other RX 7000 and Radeon PRO W7000 | any other with AVX2 | |
| 🧪 **Experimental** | other RX 6000 from the RX 6600 up, other RX 9000, graphics inside Ryzen processors | | |
| ❌ **No** | RX 6500 XT, RX 6400, RX 5000 and older, NVIDIA, Intel | without AVX2, ARM | macOS |

Building it needs ROCm 10.2. On Windows, running it needs only a current graphics driver. [Every card, processor and memory size in detail](docs/HARDWARE.md)

## Getting started

For Windows. On Linux, follow [Pyroclast on Linux](docs/LINUX-PORT.md#building-and-running).

**1. Make a folder** `AI` with ROCm 10.2 for Windows in `AI\rocm-10.2`. If you have installed ROCm already, skip that: `HIP_PATH`, which its installer sets, is enough.

**2. Build Pyroclast.** You need [Rust](https://rustup.rs). In the `AI` folder:

```powershell
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
```

**3. Double-click `open-pyroclast.bat`.** The page opens in your browser and leads through the rest: it checks your PC, shows which models fit, downloads the one you
choose and starts it. Close programs that use a lot of graphics memory first.

**4. Use it:** in the page's own chat, or connect your app to `http://127.0.0.1:8083/v1`, with any API key.

[More about the page](docs/USAGE.md#page-in-the-browser) · [set up opencode](docs/USAGE.md#opencode) · [several agents at once](docs/USAGE.md#several-agents-at-once) · [API](docs/USAGE.md#api)

<details>
<summary><b>Without the page, from the command line</b></summary>
<br>

[Download a model](docs/MODELS.md#folders) into `AI\models`, then:

```powershell
target\release\pyroclast.exe probe               # does the graphics card work as expected?
target\release\pyroclast.exe serve --model muse   # start a model
```

And from a second window:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello! Who are you?" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8083/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

[All start options](docs/USAGE.md#start-options)

</details>

## Good to know

- **Speed never costs quality.** Pyroclast skips nothing, and with Qwen4 it stays closer to a full-precision calculation than Avalon and Strata:
  [the numbers](docs/QUALITY.md). It guesses ahead, but keeps only what the model would have written anyway.
- **Long chats continue at once.** Only what is new gets read, and several chats stay ready in RAM.
- **Private.** Only programs on your own PC can connect, unless you [open it to your network](docs/USAGE.md#start-options).
- **Concurrent agents.** Use [`--slots`](docs/USAGE.md#several-agents-at-once) for upstream scheduling or [`--parallel`](LINUX.md#concurrent-agents-on-one-radeon) for Mainframe’s NemoChonk and DeepSeek scheduler. Both use one model on one graphics card.
- **Not offered:** video, sound, embeddings, links to pictures, passwords.

## Documentation

| | |
| --- | --- |
| [Models](docs/MODELS.md) | downloads, folders, formats, pictures |
| [Hardware](docs/HARDWARE.md) | graphics cards, processors, memory |
| [Using it](docs/USAGE.md) | the page, opencode, start options, API |
| [Benchmarks](docs/BENCHMARKS.md) | every number and how it was measured |
| [Quality](docs/QUALITY.md) | how exactly it calculates, against Avalon and Strata |
| [How it works](docs/HOW-IT-WORKS.md) | why it is fast |
| [Linux](docs/LINUX-PORT.md) | setup and test results |
| [For developers](docs/DEVELOPMENT.md) | source code, tests, tools |
| [Changelog](CHANGELOG.md) | what each version brought |

## License and credits

Free for noncommercial use under its [own license](LICENSE), © 2026 AlienTekOrigin. Selling it or using it in a paid product or service is not allowed.
The model files have their own licenses.

Thanks to Mistral AI, Qwen, Meta and DeepSeek for the models; AtomicChat, Unsloth, nokeep labs and ISTA-DASLab for the GGUF files; GGZ14 for BetterBench; chaples55 for Valinor (before: Avalon-TP)
and its published numbers; and freriadoc for Avalon. The Linux version is the work of [tanc](https://github.com/tanc);
[tuukka-miettinen](https://github.com/tuukka-miettinen), [noctrex](https://github.com/noctrex) and [kpolo528491](https://github.com/kpolo528491) contributed code.
