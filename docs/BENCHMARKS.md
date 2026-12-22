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
| [NemoChonk Nano 95B](benchmarks/nemochonk.md) | Avalon-TP | 192 tok/s | 1.74x | 4,791 tok/s | 2.63x to 4.90x | 173 ms, instead of 867 |
| [Qwen4 35B-A3B, 4-bit](benchmarks/qwen4.md) | Avalon | 272 tok/s | 1.74x | 6,933 tok/s | 1.29x to 3.39x | 131 ms, instead of 171 |
| [Qwen4 35B-A3B, 8-bit](benchmarks/qwen4.md) | Avalon | 186 tok/s | 1.52x | 6,606 tok/s | 1.01x to 5.03x | 166 ms, instead of 468 |
| [Muse Glimmer 1.5 30B](benchmarks/muse.md) | Avalon | 173 tok/s | 2.06x | 1,504 tok/s | 1.29x to 1.47x | 158 ms, instead of 349 |

<!-- end of summary -->

**Every task and prompt length:** [NemoChonk](benchmarks/nemochonk.md) · [Qwen4](benchmarks/qwen4.md) · [Muse Glimmer](benchmarks/muse.md)<br>
**Quality:** [against Avalon and Strata](QUALITY.md)<br>
**Over time:** [from version to version](benchmarks/versions.md) · [older runs](benchmarks/older-runs.md)

## How the comparison was made

One engine after the other on the same PC with the same model file: Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: five passes for each of eight writing tasks at temperature 0.7, eight prompts for each of four lengths.
That is little, so small differences mean nothing. Where the other engine ran in several setups, the faster one counts.

The models ran against different engines on different days. Compare each model with its rival, not the models with each other.
