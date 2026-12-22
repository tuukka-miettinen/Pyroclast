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
| Summary | 215.8 | 103.3 | 2.09x |
| JSON | 203.7 | 93.2 | 2.18x |
| File edit | 200.9 | 92.5 | 2.17x |
| Math | 186.6 | 84.6 | 2.21x |
| Reasoning | 181.0 | 80.1 | 2.26x |
| Chat | 164.0 | 76.0 | 2.16x |
| Code | 131.7 | 78.8 | 1.67x |
| Prose | 128.4 | 72.5 | 1.77x |
| **Weighted average** | **167.2** | **84.1** | **1.99x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,496 | 996 | 1.50x |
| 8K tokens | 1,536 | 1,142 | 1.35x |
| 16K tokens | 1,504 | 1,122 | 1.34x |
| 32K tokens | 1,423 | 1,100 | 1.29x |

**Time to the first token:** 161 ms against 349 ms (weighted median).

<!-- end of muse -->

## Settings and saved runs

Writing speed varies with the text: two earlier builds of the same day reached 158.8 and 172.9 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md) · [Pyroclast 0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md)
