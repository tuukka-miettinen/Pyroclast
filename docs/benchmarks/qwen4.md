# Qwen4 35B-A3B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the three files.

## 4-bit (UD-Q4_K_XL)

<a href="../img/qwen4-4bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-4bit-dark.svg">
  <img src="../img/qwen4-4bit-light.svg" width="880" alt="Qwen4 4-bit, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-4bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 322.5 | 177.4 | 1.82x |
| JSON | 307.3 | 173.8 | 1.77x |
| Summary | 299.0 | 165.9 | 1.80x |
| Code | 292.7 | 164.7 | 1.78x |
| File edit | 289.9 | 162.1 | 1.79x |
| Reasoning | 280.0 | 139.6 | 2.01x |
| Chat | 252.4 | 133.4 | 1.89x |
| Prose | 235.2 | 137.5 | 1.71x |
| **Weighted average** | **284.0** | **156.8** | **1.81x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,481 | 1,598 | 3.43x |
| 8K tokens | 6,841 | 4,693 | 1.46x |
| 16K tokens | 7,159 | 4,388 | 1.63x |
| 32K tokens | 7,024 | 5,271 | 1.33x |

**Time to the first token:** 130 ms against 171 ms (weighted median).

<!-- end of qwen4-4bit -->

## 8-bit (UD-Q8_K_XL)

<a href="../img/qwen4-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-dark.svg">
  <img src="../img/qwen4-light.svg" width="880" alt="Qwen4 8-bit, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- qwen4-8bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 213.0 | 136.6 | 1.56x |
| File edit | 209.7 | 126.6 | 1.66x |
| JSON | 202.7 | 129.2 | 1.57x |
| Code | 198.9 | 126.3 | 1.57x |
| Summary | 198.2 | 119.9 | 1.65x |
| Prose | 173.7 | 106.6 | 1.63x |
| Reasoning | 172.6 | 122.8 | 1.41x |
| Chat | 170.7 | 106.2 | 1.61x |
| **Weighted average** | **191.4** | **122.5** | **1.56x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,742 | 956 | 4.96x |
| 8K tokens | 6,274 | 3,174 | 1.98x |
| 16K tokens | 6,819 | 5,787 | 1.18x |
| 32K tokens | 6,720 | 6,354 | 1.06x |

**Time to the first token:** 178 ms against 468 ms (weighted median).

<!-- end of qwen4-8bit -->

## 3-bit (UD-Q3_K_XL)

<a href="../img/qwen4-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/qwen4-3bit-dark.svg">
  <img src="../img/qwen4-3bit-light.svg" width="880" alt="Qwen4 3-bit, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

On a 24 GB card this file is hardly faster than the 4-bit one. It is meant for [cards with 12 or 16 GB](../bench-results/2026-12-22-qwen4-3bit/README.md).

<!-- qwen4-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Math | 330.1 | 188.4 | 1.75x |
| JSON | 319.7 | 182.7 | 1.75x |
| File edit | 310.4 | 172.5 | 1.80x |
| Code | 309.3 | 175.7 | 1.76x |
| Summary | 302.4 | 171.6 | 1.76x |
| Reasoning | 279.5 | 167.7 | 1.67x |
| Chat | 248.1 | 141.5 | 1.75x |
| Prose | 240.7 | 142.7 | 1.69x |
| **Weighted average** | **294.0** | **169.4** | **1.74x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,628 | 2,911 | 1.93x |
| 8K tokens | 6,928 | 5,741 | 1.21x |
| 16K tokens | 7,232 | 6,180 | 1.17x |
| 32K tokens | 7,112 | 6,450 | 1.10x |

**Time to the first token:** 129 ms against 154 ms (weighted median).

<!-- end of qwen4-3bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
With the 3-bit file, both ran on 22 December. With the other two, Pyroclast 0.3.0 ran on 22 December and Avalon on the 21st, possibly with a lower power limit of the graphics card. How much of the lead is due to that is not known; Pyroclast's versions of those
two days are [here](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) · [3-bit](../bench-results/2026-12-22-qwen4-3bit/README.md) ·
[Pyroclast 0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
