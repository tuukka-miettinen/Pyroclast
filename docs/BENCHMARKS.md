# Benchmarks

[← Start page](../README.md)

Measured numbers only, each with the machine and settings it was measured with. A number without
a run behind it does not go in this file or in the README.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/models-dark.svg">
  <img src="img/models-light.svg" width="880" alt="Pyroclast against another engine, one row per model. All numbers are in the table below.">
</picture>

<!-- summary: filled in by tools/readme_art.py -->

| Model | Against | Writes | Speedup | Reads up to | Speedup, 2K to 32K prompts | First token |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [NemoChonk Nano 95B](benchmarks/nemochonk.md) | Avalon-TP | 196 tok/s | 1.78x | 5,295 tok/s | 2.92x to 5.33x | 169 ms, instead of 867 |
| [Qwen4 35B-A3B, 4-bit](benchmarks/qwen4.md) | Avalon | 298 tok/s | 1.90x | 7,126 tok/s | 1.33x to 3.48x | 136 ms, instead of 171 |
| [Qwen4 35B-A3B, 8-bit](benchmarks/qwen4.md) | Avalon | 203 tok/s | 1.66x | 6,786 tok/s | 1.05x to 4.96x | 181 ms, instead of 468 |
| [Qwen4 35B-A3B, 3-bit](benchmarks/qwen4.md) | Avalon | 305 tok/s | 1.80x | 7,201 tok/s | 1.10x to 1.93x | 127 ms, instead of 154 |
| [Muse Glimmer 1.5 30B, 4-bit](benchmarks/muse.md) | Avalon | 165 tok/s | 1.96x | 1,603 tok/s | 1.37x to 1.60x | 162 ms, instead of 349 |
| [Muse Glimmer 1.5 30B, 3-bit](benchmarks/muse.md) | Avalon | 240 tok/s | 2.24x | 1,535 tok/s | 1.33x to 1.55x | 141 ms, instead of 365 |
| [Qwen3.8-Flash-Next, 4-bit](benchmarks/flash-next.md) | Avalon | 90 tok/s | 1.31x | 3,260 tok/s | 1.01x to 3.21x | 496 ms, instead of 1027 |
| [DeepSeek V4.1 Flash, 2-bit](benchmarks/deepseek.md) | Avalon cannot run it | 48 tok/s | | 2,176 tok/s | | 854 ms |

<!-- end of summary -->

**Every task and prompt length:** [NemoChonk](benchmarks/nemochonk.md) · [Qwen4](benchmarks/qwen4.md) · [Muse Glimmer](benchmarks/muse.md) · [Qwen3.8-Flash-Next](benchmarks/flash-next.md) · [DeepSeek V4.1 Flash](benchmarks/deepseek.md)<br>
**Quality:** [against Avalon and Strata](QUALITY.md)<br>
**Over time:** [from version to version](benchmarks/versions.md) · [older runs](benchmarks/older-runs.md)

## How the comparison was made

One engine after the other on the same PC with the same model file: Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: five passes for each of eight writing tasks at temperature 0.7, eight prompts for each of four lengths.
That is little, so small differences mean nothing. Where the other engine ran in several setups, the faster one counts.
DeepSeek V4.1 Flash ran with Pyroclast only, because Avalon does not support it.

The models ran against different engines on different days. Compare each model with its rival, not the models with each other.
