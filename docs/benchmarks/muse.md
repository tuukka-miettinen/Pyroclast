# Muse Glimmer 1.5 30B: benchmarks

[← All models](../BENCHMARKS.md)

Against [Avalon](https://github.com/freriadoc/Avalon), unmodified, on the same PC, both with the DFlash2 draft model.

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
| Summary | 238.0 | 103.3 | 2.30x |
| JSON | 213.9 | 93.2 | 2.29x |
| File edit | 199.5 | 92.5 | 2.16x |
| Math | 189.3 | 84.6 | 2.24x |
| Reasoning | 160.1 | 80.1 | 2.00x |
| Code | 143.0 | 78.8 | 1.82x |
| Chat | 141.1 | 76.0 | 1.86x |
| Prose | 132.8 | 72.5 | 1.83x |
| **Weighted average** | **170.7** | **84.1** | **2.03x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,452 | 996 | 1.46x |
| 8K tokens | 1,500 | 1,142 | 1.31x |
| 16K tokens | 1,468 | 1,122 | 1.31x |
| 32K tokens | 1,392 | 1,100 | 1.27x |

**Time to the first token:** 162 ms against 349 ms (weighted median).

<!-- end of muse -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [Pyroclast 0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
