# Muse Glimmer 1.5 30B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), unmodified, on the same PC, both with the DFlash2 draft model.

## 4-bit (Unbound Q4_K_M)

<a href="../img/muse-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-dark.svg">
  <img src="../img/muse-light.svg" width="880" alt="Muse Glimmer, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

<!-- muse: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 211.4 | 103.3 | 2.05x |
| JSON | 202.2 | 93.2 | 2.17x |
| File edit | 174.1 | 92.5 | 1.88x |
| Math | 167.6 | 84.6 | 1.98x |
| Code | 158.8 | 78.8 | 2.02x |
| Reasoning | 145.6 | 80.1 | 1.82x |
| Prose | 129.9 | 72.5 | 1.79x |
| Chat | 123.0 | 76.0 | 1.62x |
| **Weighted average** | **165.1** | **84.1** | **1.96x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,595 | 996 | 1.60x |
| 8K tokens | 1,603 | 1,142 | 1.40x |
| 16K tokens | 1,586 | 1,122 | 1.41x |
| 32K tokens | 1,503 | 1,100 | 1.37x |

**Time to the first token:** 162 ms against 349 ms (weighted median).

<!-- end of muse -->

## 3-bit (GSQ-RCO IQ3_XXS)

<a href="../img/muse-3bit-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/muse-3bit-dark.svg">
  <img src="../img/muse-3bit-light.svg" width="880" alt="Muse Glimmer in 3 bits, Pyroclast against Avalon. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

This file is meant for [cards with 16 GB](../MODELS.md#the-3-bit-file). It writes faster than the 4-bit one and reads a little slower, because its weights take more work to unpack.

<!-- muse-3bit: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| Summary | 345.0 | 124.4 | 2.77x |
| File edit | 293.9 | 109.9 | 2.67x |
| Chat | 287.3 | 116.0 | 2.48x |
| JSON | 268.9 | 122.7 | 2.19x |
| Math | 245.0 | 110.5 | 2.22x |
| Code | 234.4 | 110.1 | 2.13x |
| Reasoning | 196.7 | 98.3 | 2.00x |
| Prose | 176.2 | 86.0 | 2.05x |
| **Weighted average** | **240.3** | **107.4** | **2.24x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,535 | 988 | 1.55x |
| 8K tokens | 1,534 | 1,123 | 1.37x |
| 16K tokens | 1,503 | 1,106 | 1.36x |
| 32K tokens | 1,435 | 1,078 | 1.33x |

**Time to the first token:** 141 ms against 365 ms (weighted median).

<!-- end of muse-3bit -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [3-bit](../bench-results/2026-12-25-muse-3bit-avalon/README.md) · [Pyroclast 0.5.11](../bench-results/v0.5.11/README.md), also with the INT4 and the 3-bit file · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
