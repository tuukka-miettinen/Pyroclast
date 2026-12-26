# From version to version

[← All models](../BENCHMARKS.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../img/versions-dark.svg">
  <img src="../img/versions-light.svg" width="880" alt="Pyroclast 0.5.12 against 0.5.5. Reading, average of four prompt lengths: NemoChonk 95B 0%. Writing: NemoChonk 95B +5%. All numbers are in the tables below.">
</picture>

## What each version brought

| Version | In short | Speed on this PC |
| --- | --- | --- |
| **0.6.2** | [NemoChonk in 2 and 3 bits](../MODELS.md#nemochonk-in-2-and-3-bits-gsq-rco), a fix for short questions in NemoChonk chats of more than 163,000 tokens, old parts of a Muse Glimmer chat in RAM | [writes NemoChonk 2% faster](../bench-results/v0.6.2/README.md) |
| 0.6.1 | [a page in the browser](../USAGE.md#page-in-the-browser), [several agents at once](../USAGE.md#several-agents-at-once), any finetune of three model families, downloads | [the same with one chat](../bench-results/2026-12-26-page-and-downloads/README.md); six agents get about twice as much in total; Muse Glimmer [on a full card](../bench-results/2026-12-26-muse-full-card/README.md) writes 46% faster after 40,000 tokens and reads large pictures 7 to 9 times as fast |
| 0.5.12 | [a faster search in very long chats](../bench-results/2026-12-25-nemochonk-deep-search/README.md) and [a faster start](../bench-results/2026-12-25-nemochonk-first-words/README.md) for NemoChonk | writes NemoChonk 5% faster; reads it 23 to 28% faster in chats of more than 284,000 tokens |
| 0.5.11 | [Muse Glimmer in 3 bits](../MODELS.md#the-3-bit-file), for cards with 16 GB; [faster in long chats](../bench-results/v0.5.11/README.md); DeepSeek's attention on the matrix units | writes Muse Glimmer INT4 23 to 26% faster after 59,000 tokens and reads it 10 to 13% faster; reads long prompts with DeepSeek 8 to 16% faster |
| 0.5.10 | the Responses API and [fixes](../bench-results/v0.5.10/README.md) | the same |
| 0.5.9 | [better guesses and fewer instructions for DeepSeek](../bench-results/v0.5.9/README.md) | writes DeepSeek V4.1 Flash 5% faster |
| 0.5.8 | [the next layer's experts are read early](../bench-results/v0.5.8/README.md) | writes Qwen3.8-Flash-Next 12% faster, reads it 2 to 8% faster |
| 0.5.7 | [Qwen3.8-Flash-Next](../MODELS.md#qwen38-flash-next) and [DeepSeek V4.1 Flash](../MODELS.md#deepseek-v41-flash); longer chats | the same for the older models |
| 0.5.5 | [the processor sees new words at once](../bench-results/v0.5.5/README.md) | writes 2 to 6% faster (NemoChonk and Qwen4) |
| 0.5.4 | [repeated code is written faster](../bench-results/2026-12-23-copies/README.md) | coding answers 8 to 20% faster, the rest the same |
| 0.5.3 | [NemoChonk and 8-bit Qwen4 with 32 GB of RAM](../bench-results/2026-12-23-experts-on-ssd/README.md) | the same |
| 0.5.2 | [Qwen4 35B-A3B Unbound](../MODELS.md#qwen4-35b-a3b-unbound) | the same |
| 0.5.1 | the status window of that time on Linux | the same |
| 0.5.0 | settings for every model; [old parts of a chat in RAM](../bench-results/2026-12-23-kv-spill/README.md), for small cards | the same |
| 0.4.2 | [INT4 files of Muse Glimmer](../MODELS.md#the-int4-files) | the same |
| 0.4.1 | [GSQ-RCO files of Qwen4](../MODELS.md#qwen4-files-with-experts-in-i-quants-gsq-rco) | the same |
| 0.4.0 | [Qwen4 in 3 bits](qwen4.md#3-bit-ud-q3_k_xl) | the same |
| 0.3.0 | faster prompts and pictures | reads NemoChonk 7 to 12% faster, Qwen4 up to 5%, [17% with 130,000 tokens](../bench-results/2026-12-22-long-prompts/README.md) |
| 0.2.2 | Muse Glimmer; PCs with [32 GB of RAM or a small card](../bench-results/2026-12-22-table-on-ssd/README.md); [slower processors](../bench-results/2026-12-22-processor-timing/README.md) | about the same, faster on such PCs |
| 0.2.0 | faster prompts | reads NemoChonk 16 to 25% faster |
| 0.1.0 | NemoChonk and Qwen4 | |

Everything in detail: [changelog](../../CHANGELOG.md). `pyroclast --version` tells which version you have.

## Measurements

Tokens per second, in brackets the change against the measured version before. Versions 0.4.0 to 0.5.1 run the same code on the graphics card as 0.3.0
for the models that were there before, so they were not measured. 0.5.3 runs the same as 0.5.2; NemoChonk and 4-bit Qwen4 were compared side by side and are as fast.

0.6.2 was not run with BetterBench: NemoChonk was [compared directly with 0.6.1](../bench-results/v0.6.2/README.md).

0.6.1 was not run with BetterBench: ten models were [compared directly with 0.5.12](../bench-results/2026-12-26-page-and-downloads/README.md) and are as fast.

0.5.4 and 0.5.5 look about 1% slower at reading than 0.5.2 here, and with two Qwen4 files the first token comes about 15 ms later. With the same prompts in direct turn, 0.5.4 was
[as fast as 0.5.3](../bench-results/v0.5.4/README.md#as-fast-as-before) in both, and the code that reads prompts on the graphics card has stayed the same, instruction for instruction.
What 0.5.4 does faster, repeating code, is no part of BetterBench: see [Copying code](../bench-results/2026-12-23-copies/README.md).

0.5.5 was not run with Muse Glimmer, because nothing changes for it. 0.5.7 was run with its two new models only, 0.5.8 with
Qwen3.8-Flash-Next only, 0.5.9 with DeepSeek only, and 0.5.11 with the three files of Muse Glimmer and with DeepSeek only: the others run the same code on the graphics card as in 0.5.5 and write the same texts. The Unbound and INT4 files of Muse Glimmer seem to write 3 and 4% slower with 0.5.11,
but that is chance: with the same text [a pass takes as long as before](../bench-results/v0.5.11/README.md).

0.5.12 was run with NemoChonk only, the one model it changes. Its faster search starts at 131,072 tokens, so these prompts do not show it. The 6% less at 2K are chance:
with the same prompts in direct turn, [old and new are as fast as each other](../bench-results/v0.5.12/README.md#short-prompts).

<!-- versions: filled in by tools/readme_art.py -->

**0.5.12 against 0.5.5**

| Model | Writes | Reads, average of 2K to 32K | First token |
| --- | ---: | ---: | ---: |
| NemoChonk 95B | 196.1 → 205.0 (+5%) | 5,013 → 5,001 (0%) | 169 → 163 ms |



**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.12** | 205.0 (+5%) | 4,094 (−6%) | 5,205 (+1%) | 5,397 (+2%) | 5,306 (+1%) | 163 ms |
| 0.5.5 | 196.1 (+4%) | 4,364 (+4%) | 5,141 (+1%) | 5,295 (+1%) | 5,253 (0%) | 169 ms |
| 0.5.4 | 189.2 (−2%) | 4,189 (−5%) | 5,092 (−1%) | 5,258 (−1%) | 5,232 (0%) | 173 ms |
| 0.5.2 | 193.8 (+1%) | 4,398 (+1%) | 5,149 (−1%) | 5,311 (−1%) | 5,247 (−1%) | 163 ms |
| 0.3.0 | 192.2 (+1%) | 4,356 (+7%) | 5,186 (+8%) | 5,350 (+11%) | 5,281 (+12%) | 171 ms |
| 0.2.2 | 190.9 (−1%) | 4,055 (+1%) | 4,789 (0%) | 4,840 (+1%) | 4,736 (+1%) | 164 ms |
| 0.2.0 | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.5** | 297.9 (+5%) | 5,568 (+5%) | 6,798 (0%) | 7,126 (0%) | 7,031 (+1%) | 136 ms |
| 0.5.4 | 283.9 (+1%) | 5,307 (−2%) | 6,804 (−2%) | 7,154 (−1%) | 6,995 (−1%) | 137 ms |
| 0.5.2 | 282.2 (−1%) | 5,392 (−2%) | 6,943 (+1%) | 7,238 (+1%) | 7,092 (+1%) | 122 ms |
| 0.3.0 | 284.0 (+1%) | 5,481 (+3%) | 6,841 (+3%) | 7,159 (+4%) | 7,024 (+4%) | 130 ms |
| 0.2.2 | 282.4 (+4%) | 5,316 (−2%) | 6,650 (−1%) | 6,895 (−1%) | 6,740 (−1%) | 130 ms |
| 0.2.0 | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.5** | 203.4 (+6%) | 4,744 (−3%) | 6,173 (0%) | 6,786 (0%) | 6,677 (0%) | 181 ms |
| 0.5.4 | 191.9 (0%) | 4,900 (0%) | 6,161 (−2%) | 6,808 (−1%) | 6,660 (−1%) | 179 ms |
| 0.5.2 | 192.4 (+1%) | 4,887 (+3%) | 6,278 (0%) | 6,850 (0%) | 6,718 (0%) | 165 ms |
| 0.3.0 | 191.4 (+1%) | 4,742 (0%) | 6,274 (+3%) | 6,819 (+4%) | 6,720 (+5%) | 178 ms |
| 0.2.2 | 190.4 (+2%) | 4,724 (−2%) | 6,094 (0%) | 6,555 (−1%) | 6,398 (0%) | 184 ms |
| 0.2.0 | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

**Qwen4 3-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.5** | 305.2 (+5%) | 5,611 (+2%) | 6,885 (+1%) | 7,201 (0%) | 7,066 (0%) | 127 ms |
| 0.5.4 | 291.5 (−3%) | 5,527 (−3%) | 6,848 (−1%) | 7,176 (−1%) | 7,075 (−1%) | 130 ms |
| 0.5.2 | 301.6 | 5,711 | 6,893 | 7,252 | 7,122 | 132 ms |

**Muse Glimmer 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.11** | 165.1 (−3%) | 1,595 (+10%) | 1,603 (+7%) | 1,586 (+8%) | 1,503 (+8%) | 162 ms |
| 0.5.4 | 170.7 (0%) | 1,452 (−2%) | 1,500 (0%) | 1,468 (0%) | 1,392 (0%) | 162 ms |
| 0.5.2 | 171.0 (+2%) | 1,479 (−1%) | 1,499 (−2%) | 1,475 (−2%) | 1,398 (−2%) | 159 ms |
| 0.3.0 | 167.2 (+2%) | 1,496 (+1%) | 1,536 (+3%) | 1,504 (+1%) | 1,423 (+3%) | 161 ms |
| 0.2.2 | 163.9 | 1,479 | 1,493 | 1,493 | 1,383 | 163 ms |

**Muse Glimmer 3-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.11** | 240.3 | 1,535 | 1,534 | 1,503 | 1,435 | 141 ms |

**Qwen3.8-Flash-Next**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.8** | 89.7 (+12%) | 1,467 (+8%) | 2,886 (+2%) | 3,250 (+2%) | 3,260 (+2%) | 496 ms |
| 0.5.7 | 80.1 | 1,364 | 2,837 | 3,190 | 3,191 | 495 ms |

**DeepSeek V4.1 Flash**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.11** | 47.6 (0%) | 628 (−2%) | 1,449 (+8%) | 1,942 (+13%) | 2,176 (+16%) | 854 ms |
| 0.5.9 | 47.5 (+5%) | 639 (+3%) | 1,342 (+2%) | 1,715 (+1%) | 1,878 (+1%) | 863 ms |
| 0.5.7 | 45.2 | 620 | 1,318 | 1,690 | 1,861 | 868 ms |

**Qwen4 35B-A3B Unbound**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.5** | 291.8 (+2%) | 5,518 (0%) | 6,763 (0%) | 7,097 (0%) | 6,974 (+1%) | 134 ms |
| 0.5.4 | 286.3 (0%) | 5,518 (+1%) | 6,737 (−2%) | 7,103 (−1%) | 6,934 (−2%) | 136 ms |
| 0.5.2 | 287.0 | 5,467 | 6,907 | 7,205 | 7,059 | 136 ms |

**Muse Glimmer 30B, INT4**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.5.11** | 197.6 (−4%) | 1,620 (+11%) | 1,651 (+10%) | 1,631 (+11%) | 1,562 (+13%) | 153 ms |
| 0.5.4 | 206.7 (−2%) | 1,463 (−1%) | 1,501 (−1%) | 1,466 (−1%) | 1,388 (−1%) | 160 ms |
| 0.5.2 | 211.0 | 1,473 | 1,509 | 1,478 | 1,402 | 156 ms |

<!-- end of versions -->

One quick BetterBench run per version and model, on the same PC with the same model files. The texts the models write differ from run to run, so
changes of a few percent mean nothing. Version 0.1.0 with NemoChonk is a run from 21 December, after the graphics card's power limit was lowered,
like the one of 0.2.0. Version 0.2.2 ran on 22 December, possibly with a higher limit, and 0.3.0 later the same day. Runs: [0.5.5](../bench-results/v0.5.5/README.md) · [0.5.4](../bench-results/v0.5.4/README.md) · [0.5.2](../bench-results/v0.5.2/README.md) · [0.3.0](../bench-results/v0.3.0/README.md) · [0.2.2](../bench-results/v0.2.2/README.md) · [0.2.0](../bench-results/v0.2.0/README.md) · [0.1.0](../bench-results/v0.1.0/README.md)
