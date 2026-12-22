# From version to version

[← All models](../BENCHMARKS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/versions-dark.svg">
  <img src="../img/versions-light.svg" width="880" alt="Pyroclast 0.2.0 against 0.1.0. Reading, average of four prompt lengths: NemoChonk 22% faster, Qwen4 4-bit 2% faster, Qwen4 8-bit 2% faster. Writing: NemoChonk 2% faster, Qwen4 4-bit the same, Qwen4 8-bit 1% slower. All numbers are in the tables below.">
</picture>

What changed in each version is in the [changelog](../../CHANGELOG.md). `pyroclast --version` tells which one you have.

Tokens per second, in brackets the change against the version before. Muse Glimmer is newer than version 0.2.0 and joins with the next one.

<!-- versions: filled in by tools/readme_art.py -->

**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

<!-- end of versions -->

One quick BetterBench run per version and model, on the same PC with the same model files. The texts the models write differ from run to run, so
changes of a few percent mean nothing. Version 0.1.0 with NemoChonk is a run from 21 December, after the graphics card's power limit was lowered,
so that both versions ran under the same conditions. Runs: [0.2.0](../bench-results/v0.2.0/README.md) · [0.1.0](../bench-results/v0.1.0/README.md)
