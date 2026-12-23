# BetterBench of Pyroclast 0.5.2

Made on 2026-12-23 with `python tools/version_bench.py`.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144 for NemoChonk, 524,288
for Qwen4, 40,960 for Muse Glimmer. One run per model; expect a few percent of difference between runs, mostly in writing.
Same settings as for version 0.3.0.

The Qwen4 files were measured twice. The first runs, before the release, read 5 to 16% slower and showed a mistake in the new loader, which was then fixed: these are the runs after that.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. The tables are on [this page](../../benchmarks/versions.md).
