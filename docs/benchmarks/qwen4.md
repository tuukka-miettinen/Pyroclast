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
| Summary | 336.0 | 165.9 | 2.03x |
| Math | 335.7 | 177.4 | 1.89x |
| JSON | 320.7 | 173.8 | 1.84x |
| File edit | 319.2 | 162.1 | 1.97x |
| Code | 299.1 | 164.7 | 1.82x |
| Reasoning | 295.6 | 139.6 | 2.12x |
| Chat | 251.1 | 133.4 | 1.88x |
| Prose | 236.3 | 137.5 | 1.72x |
| **Weighted average** | **297.9** | **156.8** | **1.90x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,568 | 1,598 | 3.48x |
| 8K tokens | 6,798 | 4,693 | 1.45x |
| 16K tokens | 7,126 | 4,388 | 1.62x |
| 32K tokens | 7,031 | 5,271 | 1.33x |

**Time to the first token:** 136 ms against 171 ms (weighted median).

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
| Summary | 227.5 | 119.9 | 1.90x |
| Math | 217.7 | 136.6 | 1.59x |
| Code | 213.1 | 126.3 | 1.69x |
| File edit | 211.5 | 126.6 | 1.67x |
| Reasoning | 199.0 | 122.8 | 1.62x |
| JSON | 198.9 | 129.2 | 1.54x |
| Chat | 180.9 | 106.2 | 1.70x |
| Prose | 172.7 | 106.6 | 1.62x |
| **Weighted average** | **203.4** | **122.5** | **1.66x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,744 | 956 | 4.96x |
| 8K tokens | 6,173 | 3,174 | 1.94x |
| 16K tokens | 6,786 | 5,787 | 1.17x |
| 32K tokens | 6,677 | 6,354 | 1.05x |

**Time to the first token:** 181 ms against 468 ms (weighted median).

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
| JSON | 344.0 | 182.7 | 1.88x |
| Math | 335.6 | 188.4 | 1.78x |
| Code | 320.8 | 175.7 | 1.83x |
| File edit | 319.9 | 172.5 | 1.85x |
| Summary | 307.7 | 171.6 | 1.79x |
| Reasoning | 289.2 | 167.7 | 1.73x |
| Chat | 267.0 | 141.5 | 1.89x |
| Prose | 245.1 | 142.7 | 1.72x |
| **Weighted average** | **305.2** | **169.4** | **1.80x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,611 | 2,911 | 1.93x |
| 8K tokens | 6,885 | 5,741 | 1.20x |
| 16K tokens | 7,201 | 6,180 | 1.17x |
| 32K tokens | 7,066 | 6,450 | 1.10x |

**Time to the first token:** 127 ms against 154 ms (weighted median).

<!-- end of qwen4-3bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
Pyroclast 0.5.5 ran on 23 December. Avalon ran on the 22nd with the 3-bit file and on the 21st with the other two, possibly with a lower power limit of the graphics card.
How much of the lead is due to that is not known; Pyroclast's versions of those days are [here](versions.md).
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) · [3-bit](../bench-results/2026-12-22-qwen4-3bit/README.md) ·
[Pyroclast 0.5.5](../bench-results/v0.5.5/README.md) · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
