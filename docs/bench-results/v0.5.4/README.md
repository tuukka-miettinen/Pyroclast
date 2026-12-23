# BetterBench of Pyroclast 0.5.4

Made on 2026-12-23 with `python tools/version_bench.py`.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144 for NemoChonk, 524,288
for Qwen4, 40,960 for Muse Glimmer. One run per model; expect a few percent of difference between runs, mostly in writing.
Same settings as for version 0.5.2.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. The tables are on [this page](../../benchmarks/versions.md).

BetterBench's prompts hold no files with line numbers, so what 0.5.4 does faster does not show here: see [Copying code](../2026-12-23-copies/README.md).

## As fast as before

Reading came out 1 to 2% lower than in the run of 0.5.2 for almost every model. To find out whether that is real, both versions read the same prompts in turn, twice each
(0.5.3, 0.5.4, 0.5.3, 0.5.4; four to seven prompts per length, 24 short ones). Averages of the two rounds:

| | 1K | 7K | 15K | 31K | First token, short prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen4 4-bit, 0.5.3 | 5,262 | 6,856 | 6,745 | 7,036 tok/s | 146 ms |
| Qwen4 4-bit, 0.5.4 | 5,443 | 6,879 | 6,755 | 7,006 tok/s | 147 ms |
| NemoChonk, 0.5.3 | 3,798 | 5,075 | 4,946 | 5,135 tok/s | 186 ms |
| NemoChonk, 0.5.4 | 3,774 | 5,084 | 4,948 | 5,108 tok/s | 189 ms |

The code on the graphics card that reads prompts is the same in both versions, instruction for instruction, for every model and every card.
