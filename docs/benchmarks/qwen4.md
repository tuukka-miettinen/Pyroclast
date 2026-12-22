# Qwen4 35B-A3B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), set up for daily use on the same PC, with each of the two files.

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
| Math | 301.3 | 177.4 | 1.70x |
| JSON | 299.7 | 173.8 | 1.72x |
| Summary | 287.1 | 165.9 | 1.73x |
| File edit | 283.6 | 162.1 | 1.75x |
| Reasoning | 278.0 | 139.6 | 1.99x |
| Code | 273.0 | 164.7 | 1.66x |
| Chat | 244.7 | 133.4 | 1.83x |
| Prose | 217.8 | 137.5 | 1.58x |
| **Weighted average** | **272.2** | **156.8** | **1.74x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,413 | 1,598 | 3.39x |
| 8K tokens | 6,733 | 4,693 | 1.43x |
| 16K tokens | 6,933 | 4,388 | 1.58x |
| 32K tokens | 6,790 | 5,271 | 1.29x |

**Time to the first token:** 131 ms against 171 ms (weighted median).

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
| Summary | 211.0 | 119.9 | 1.76x |
| Math | 209.8 | 136.6 | 1.54x |
| File edit | 199.5 | 126.6 | 1.58x |
| JSON | 192.7 | 129.2 | 1.49x |
| Code | 190.8 | 126.3 | 1.51x |
| Reasoning | 173.1 | 122.8 | 1.41x |
| Chat | 162.5 | 106.2 | 1.53x |
| Prose | 160.9 | 106.6 | 1.51x |
| **Weighted average** | **186.0** | **122.5** | **1.52x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,813 | 956 | 5.03x |
| 8K tokens | 6,088 | 3,174 | 1.92x |
| 16K tokens | 6,606 | 5,787 | 1.14x |
| 32K tokens | 6,390 | 6,354 | 1.01x |

**Time to the first token:** 166 ms against 468 ms (weighted median).

<!-- end of qwen4-8bit -->

## Settings and saved runs

The two engines were not set up identically: Avalon keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16.
[Exact settings, caveats and raw results](../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md) ·
[Pyroclast 0.2.0](../bench-results/v0.2.0/README.md)

[The run before that](../bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.
