# Qwen3.8-Flash-Next: benchmarks

[← All models](../BENCHMARKS.md)

The 4-bit file (UD-Q4_K_XL) with its draft head, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D and 96 GB of RAM. Against
[Avalon](https://github.com/freriadoc/Avalon), unmodified, on the same PC, with the same model file and draft head.

<a href="../img/flash-next-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/flash-next-dark.svg">
  <img src="../img/flash-next-light.svg" width="880" alt="Qwen3.8-Flash-Next, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- flash-next: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon<br>not pinned | Avalon<br>defaults | Speedup<br>over the faster one |
| --- | ---: | ---: | ---: | ---: |
| Math | 96.1 | 91.3 | 86.0 | 1.05x |
| Prose | 93.5 | 67.9 | 67.0 | 1.38x |
| File edit | 91.8 | 66.4 | 62.7 | 1.38x |
| JSON | 91.8 | 74.2 | 68.1 | 1.24x |
| Summary | 90.6 | 65.7 | 61.2 | 1.38x |
| Code | 88.2 | 66.7 | 74.4 | 1.18x |
| Chat | 88.1 | 65.6 | 70.0 | 1.26x |
| Reasoning | 85.9 | 70.3 | 66.1 | 1.22x |
| **Weighted average** | **89.7** | **68.6** | **68.2** | **1.31x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon<br>not pinned | Avalon<br>defaults | Speedup<br>over the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 1,467 | 457 | 444 | 3.21x |
| 8K tokens | 2,886 | 1,682 | 1,612 | 1.72x |
| 16K tokens | 3,250 | 2,655 | 2,824 | 1.15x |
| 32K tokens | 3,260 | 3,217 | 3,208 | 1.01x |

**Time to the first token:** 496 ms against 1027 ms (weighted median).

<!-- end of flash-next -->

## Settings and saved runs

One quick run with Pyroclast 0.5.8, and one for each of two settings of Avalon. By default Avalon leaves out some experts of this model that count little; Pyroclast calculates them all.
[Avalon's settings and raw results](../bench-results/2026-12-24-flash-next-avalon/README.md) · [Pyroclast 0.5.8](../bench-results/v0.5.8/README.md) · [the model](../MODELS.md#qwen38-flash-next)
