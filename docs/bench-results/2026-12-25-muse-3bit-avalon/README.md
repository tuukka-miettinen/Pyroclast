# BetterBench: Muse Glimmer 1.5 30B in 3 bits, Pyroclast against Avalon

Made on 2026-12-25. PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: 5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths. One run per
engine; expect a few percent of difference between runs, mostly in writing. The tables are on [Muse Glimmer's page](../../benchmarks/muse.md#3-bit-gsq-rco-iq3_xxs).

| | Pyroclast | Avalon |
| --- | --- | --- |
| Version | 0.5.11 ([its run](../v0.5.11/README.md)) | [freriadoc/Avalon](https://github.com/freriadoc/Avalon), commit `2b4bf350f` of 24 December, unmodified, built with ROCm 10.2 |
| Model | `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` | the same file |
| Draft model | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, 15 tokens and branches | the same file, up to 6 tokens |
| Context | 40,960 tokens | 40,960 tokens |
| Settings | defaults | `-ngl 99 -ngld 99 -b 2048 -ub 1024 -ubd 64 -fa on --fit off --spec-type draft-dflash --spec-draft-n-max 6` |

- **Avalon's settings** are those of the [4-bit comparison](../2026-12-22-betterbench-muse/README.md). In short trials with this file, 4, 6, 10 and 15 guessed tokens were about equally fast.
- **These writing speeds are the easy case.** Muse Glimmer begins its thoughts by repeating the question, which is easy to guess, and BetterBench ends most answers after 150 to 900 tokens. In longer answers at temperature 0
  Pyroclast wrote about 128 tokens per second of prose, 167 of code and 265 of maths with this file.
- **The 3-bit file does not repeat itself more than the 4-bit ones.** The same prompts were run again with Pyroclast and the texts kept: on average 1 to 9% of the six-word pieces of a task had occurred before,
  with INT4 3 to 12% and with the Unbound file 1 to 19%.

`avalon-*.json` are BetterBench's results with every single pass.
