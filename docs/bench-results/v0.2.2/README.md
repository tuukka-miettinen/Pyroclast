# BetterBench of Pyroclast 0.2.2

Made on 2026-12-22 with `python tools/version_bench.py`. The version was numbered 0.3.0 at that time, so that is what the files say; only the number has
changed since.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) v26.12.2.2 `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144 for NemoChonk, 524,288
for Qwen4, 40,960 for Muse Glimmer. One run per model; expect a few percent of difference between runs, mostly in writing.
The graphics card's power limit was at +15%; for version 0.2.0 it may have been lower.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. The tables are on [this page](../../benchmarks/versions.md).
