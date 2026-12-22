# BetterBench of Pyroclast 0.2.0

Made on 2026-12-21 with `python tools/version_bench.py`. 8-bit Qwen4 was run again after its default for `--swaps` went from 16 to 32; the other two
are not affected by that change.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) v26.12.2.2 `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144 for NemoChonk, 524,288
for Qwen4. One run per model; expect a few percent of difference between runs, mostly in writing.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. The tables are on [this page](../../benchmarks/versions.md).
