# BetterBench: Muse Glimmer 1.5 30B, Pyroclast against Avalon

Made on 2026-12-22. PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: 5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths. One run per
engine; expect a few percent of difference between runs, mostly in writing. The tables are on [Muse Glimmer's page](../../benchmarks/muse.md).

| | Pyroclast | Avalon |
| --- | --- | --- |
| Version | commit `4fa7b2d`, after 0.2.0 | [freriadoc/Avalon](https://github.com/freriadoc/Avalon), commit `9caf3ee2b`, unmodified |
| Model | `Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf` | the same file |
| Draft model | `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf`, 15 tokens and branches | the same file, up to 6 tokens |
| Context | 40,960 tokens | 40,960 tokens |
| Settings | defaults | `-ngl 99 -b 2048 -ub 1024 -ubd 64 -fa on --fit off --spec-type draft-dflash --spec-draft-n-max 6` |

Avalon's draft length and block sizes were chosen after short trials on this PC. Both engines ran without the picture reader.

- **Writing varies.** An earlier build of the same day wrote 158.8 tokens per second in the same test, this one 172.9. At temperature 0.7 the texts differ from
  run to run, and with them how many guesses are right.
- **2K prompts.** Pyroclast still knew the first 152 tokens of them, the part every chat begins with; Avalon knew none. The tables count only what was read:
  1,468 tokens per second instead of the 1,616 in BetterBench's file.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass.
