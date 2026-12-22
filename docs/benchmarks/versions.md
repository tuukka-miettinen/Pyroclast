# From version to version

[← All models](../BENCHMARKS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/versions-dark.svg">
  <img src="../img/versions-light.svg" width="880" alt="Pyroclast 0.3.0 against 0.2.2. Reading, average of four prompt lengths: NemoChonk 95B +9%, Qwen4 4-bit +4%, Qwen4 8-bit +3%, Muse Glimmer 30B +2%. Writing: NemoChonk 95B +1%, Qwen4 4-bit +1%, Qwen4 8-bit +1%, Muse Glimmer 30B +2%. All numbers are in the tables below.">
</picture>

What changed in each version is in the [changelog](../../CHANGELOG.md). `pyroclast --version` tells which one you have.

Tokens per second, in brackets the change against the version before. 0.4.0 only added the [3-bit file of Qwen4](qwen4.md#3-bit-ud-q3_k_xl) and is not in the charts, nor is 0.4.1, which added [GSQ-RCO files of Qwen4](../MODELS.md#qwen4-files-with-experts-in-i-quants-gsq-rco), nor 0.4.2, which added the [INT4 files of Muse Glimmer](../MODELS.md#the-int4-files). 0.3.0 reads faster: NemoChonk by 7 to 12%, Qwen4
by up to 5%, and more the longer the prompt is. This test ends at 32K tokens; with 130,000 tokens, 8-bit Qwen4 is
[17% faster than 0.2.2](../bench-results/2026-12-22-long-prompts/README.md). Writing has not changed.

Version 0.2.2 is about as fast as 0.2.0 on this PC. What got faster there shows on other PCs: [cards with 12 to 20 GB](../bench-results/2026-12-22-table-on-ssd/README.md) and [slower processors](../bench-results/2026-12-22-processor-timing/README.md).

<!-- versions: filled in by tools/readme_art.py -->

**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.3.0** | 192.2 (+1%) | 4,356 (+7%) | 5,186 (+8%) | 5,350 (+11%) | 5,281 (+12%) | 171 ms |
| 0.2.2 | 190.9 (−1%) | 4,055 (+1%) | 4,789 (0%) | 4,840 (+1%) | 4,736 (+1%) | 164 ms |
| 0.2.0 | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.3.0** | 284.0 (+1%) | 5,481 (+3%) | 6,841 (+3%) | 7,159 (+4%) | 7,024 (+4%) | 130 ms |
| 0.2.2 | 282.4 (+4%) | 5,316 (−2%) | 6,650 (−1%) | 6,895 (−1%) | 6,740 (−1%) | 130 ms |
| 0.2.0 | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.3.0** | 191.4 (+1%) | 4,742 (0%) | 6,274 (+3%) | 6,819 (+4%) | 6,720 (+5%) | 178 ms |
| 0.2.2 | 190.4 (+2%) | 4,724 (−2%) | 6,094 (0%) | 6,555 (−1%) | 6,398 (0%) | 184 ms |
| 0.2.0 | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

**Muse Glimmer 30B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.3.0** | 167.2 (+2%) | 1,496 (+1%) | 1,536 (+3%) | 1,504 (+1%) | 1,423 (+3%) | 161 ms |
| 0.2.2 | 163.9 | 1,479 | 1,493 | 1,493 | 1,383 | 163 ms |

<!-- end of versions -->

One quick BetterBench run per version and model, on the same PC with the same model files. The texts the models write differ from run to run, so
changes of a few percent mean nothing. Version 0.1.0 with NemoChonk is a run from 21 December, after the graphics card's power limit was lowered,
like the one of 0.2.0. Version 0.2.2 ran on 22 December, possibly with a higher limit, and 0.3.0 later the same day. Runs: [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md) · [0.1.0](../bench-results/v0.1.0/README.md)
