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
| Summary | 235.5 | 103.3 | 2.28x |
| File edit | 231.6 | 92.5 | 2.50x |
| JSON | 206.8 | 93.2 | 2.22x |
| Math | 180.4 | 84.6 | 2.13x |
| Reasoning | 156.2 | 80.1 | 1.95x |
| Code | 150.4 | 78.8 | 1.91x |
| Prose | 125.5 | 72.5 | 1.73x |
| Chat | 121.6 | 76.0 | 1.60x |
| **Weighted average** | **172.9** | **84.1** | **2.06x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Speedup |
| --- | ---: | ---: | ---: |
| 2K tokens | 1,468 | 996 | 1.47x |
| 8K tokens | 1,504 | 1,142 | 1.32x |
| 16K tokens | 1,475 | 1,122 | 1.31x |
| 32K tokens | 1,421 | 1,100 | 1.29x |

**Time to the first token:** 158 ms against 349 ms (weighted median).

<!-- end of muse -->

## Settings and saved runs

Writing speed varies with the text: an earlier build of the same day reached 158.8 tokens per second in the same test.
[Exact settings, caveats and raw results](../bench-results/2026-12-22-betterbench-muse/README.md)
