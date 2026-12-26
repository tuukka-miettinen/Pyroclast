# NemoChonk Nano 95B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Valinor](https://github.com/chaples55/valinor-llm) 1.1.5, until December 2026 called Avalon-TP, on the same PC and with two kinds of drafts.

<a href="../img/nemochonk-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/nemochonk-dark.svg">
  <img src="../img/nemochonk-light.svg" width="880" alt="NemoChonk, Pyroclast against Valinor. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- nemochonk: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Valinor<br>DFlash2 drafts | Valinor<br>MTP drafts | Speedup<br>over the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 240.1 | 157.8 | 129.1 | 1.52x |
| Math | 233.7 | 165.7 | 133.9 | 1.41x |
| JSON | 227.3 | 176.2 | 135.7 | 1.29x |
| Summary | 222.1 | 180.8 | 149.3 | 1.23x |
| Code | 211.2 | 150.8 | 127.8 | 1.40x |
| Reasoning | 180.2 | 140.7 | 126.4 | 1.28x |
| Chat | 174.0 | 121.9 | 111.9 | 1.43x |
| Prose | 168.6 | 132.8 | 114.5 | 1.27x |
| **Weighted average** | **205.0** | **153.6** | **129.0** | **1.33x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Valinor<br>DFlash2 drafts | Valinor<br>MTP drafts | Speedup<br>over the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 4,094 | 2,074 | 2,095 | 1.95x |
| 8K tokens | 5,205 | 3,103 | 3,250 | 1.60x |
| 16K tokens | 5,397 | 2,455 | 2,485 | 2.17x |
| 32K tokens | 5,306 | 2,368 | 2,523 | 2.10x |

**Time to the first token:** 163 ms against 250 ms (weighted median).

<!-- end of nemochonk -->

Both ran on 25 December 2026, each with its own default settings, so they are not quite the same: Valinor thinks more by default, stores the chat's memory in 8 and 4 bits (Pyroclast: 16) and may leave out
experts that matter little. [Settings and caveats](../bench-results/2026-12-25-nemochonk-valinor/README.md). On one RX 7900 XT with Linux, [its author measured](https://github.com/chaples55/valinor-llm/blob/main/docs/DETAILED-BENCHMARKS.md#nemochonk-nano-95b)
125 tokens per second for writing and up to 4,146 for reading with this file. Valinor's version of 19 December, then called Avalon-TP, [wrote 110 here](../bench-results/2026-12-20-betterbench-same-pc/README.md).

## Pyroclast's own benchmark

Before version 0.2.0, temperature 0, median of 3.

| Prompt | Reads | Writes | First token after |
| --- | ---: | ---: | ---: |
| 44 tokens | 291 tok/s | 176.0 tok/s | 0.17 s |
| 4,096 tokens | 3,974 tok/s | 149.9 tok/s | 1.06 s |
| 16,360 tokens | 3,839 tok/s | 145.4 tok/s | 4.28 s |

It also passed all 12 sanity checks: following instructions, finding a hidden value, calling tools.

## Very long chats and pictures

Measured one by one with an early version.

| | |
| --- | --- |
| Reading a 249,554-token text (about 25,000 lines) | 101 s, then found all 3 hidden facts |
| Continuing that chat | only what is new gets read |
| Looking at a 640 x 480 picture | 0.35 s |
| Looking at a 1400 x 1000 picture | 2.8 s |

## Saved runs

[Pyroclast 0.5.12](../bench-results/v0.5.12/README.md) · [0.5.5](../bench-results/v0.5.5/README.md) · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md) ·
[side by side with Valinor](../bench-results/2026-12-25-nemochonk-valinor/README.md) ·
[with Avalon-TP, its version of 19 December](../bench-results/2026-12-20-betterbench-same-pc/README.md) ·
[old against new version](../bench-results/2026-12-20-betterbench-faster/README.md) ·
[what made it faster](../bench-results/2026-12-20-skip-zeros/README.md) ·
[own benchmark](../bench-results/2026-12-20-pyroclast-xtx-193756/README.md) ·
[pictures and long chat](../bench-results/2026-12-20-pictures-and-long-chat/README.md)
