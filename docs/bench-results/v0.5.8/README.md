# BetterBench of Pyroclast 0.5.8

Made on 2026-12-24 with `python tools/version_bench.py --only flash-next`: this version changes the speed of Qwen3.8-Flash-Next only.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144. One run; expect a few percent of difference between runs.
The [live display](../../USAGE.md#live-display) was open.

| Tokens per second | 0.5.7 | 0.5.8 | Change |
| --- | ---: | ---: | ---: |
| Writes, weighted average | 80.1 | 89.7 | +12% |
| Reads, 2K tokens | 1,364 | 1,467 | +8% |
| Reads, 8K tokens | 2,837 | 2,886 | +2% |
| Reads, 16K tokens | 3,190 | 3,250 | +2% |
| Reads, 32K tokens | 3,191 | 3,260 | +2% |
| First token, weighted median | 495 ms | 496 ms | |

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. All tasks, and against Avalon: [the model's page](../../benchmarks/flash-next.md).

## What changed

Only 18% of this model's experts fit on a 24 GB card. The processor calculates most of the others from RAM, which used to take about 14 of the 26 ms of a step; for the rest of the step the RAM had nothing to do.

- **Reading ahead.** While the processor still works for one layer, the graphics card runs the next layer's router on what is known so far, and adds what usually changes in between (a running average, an idea
  of [DALI](https://arxiv.org/abs/2602.03495)). Up to eight of the experts it names come into the processor's caches while the card calculates attention: at most two thirds of the caches. In a trial build,
  77 to 79% of the experts that came early were needed, and about 60% of those that the processor calculated had come early. That build also kept the graphics card from taking guessed experts, which raises both
  numbers; the released version does not, and was not counted.
- **Sharing.** The processor's part is cheaper that way, so it takes more of it from the graphics card. For prompts its cost is now set by trying out what reads fastest.
- **A better start.** How busy every expert is was counted once, in 49 answers about many things in nine languages (none of the questions is part of these measurements). The busiest are on the card before the first word.

Four chats with 150 new tokens each at temperature 0.7 (`pyroclast tune`), average speed right after the start and in a second round:

| | 0.5.7 | 0.5.8 |
| --- | ---: | ---: |
| 96 GB of RAM | 80 / 85 tok/s | 94 / 94 tok/s |
| `--ram 40`, 100 new tokens: 9,766 experts on the SSD | 29 / 47 tok/s | 41 / 51 tok/s |

The row with `--ram 40` was measured shortly before the last change to the code, which concerns how the processor and the card share experts; they do not share with so little RAM. No PC with less than 96 GB of RAM has tried this model yet; `--ram` only limits what Pyroclast uses.

## Checks

- `check`, Qwen3.8-Flash-Next: passes of 2 to 6 tokens give the same numbers as single tokens, to the last bit. Guesses only decide what is read early, never whether the processor or the card calculates an expert,
  because the two round differently.
- `same`, 200 tokens each at temperature 0, 0.7 and 1 after 900 and 5,000 tokens: five of six texts the same in every run. In the sixth (temperature 0, 5,000 tokens) a second run without guesses already left the
  first one after 19 tokens, and the run with guesses did so at the same place: experts had moved in between.
- `share-test`: 204,800 values from RAM and from VRAM have the same bits.
- `tools/server_test.py` with Qwen3.8-Flash-Next: stopped once, because the model wrote a poem without saving it with the tool it had been given. The second run passed all checks. The same request, 12 times with
  different seeds: both versions used the tool every time.
- The seven older model files write the same texts as before (`same`, 21 of 21), and the graphics card runs the same instructions for them on RDNA 2 and RDNA 3. DeepSeek V4.1 Flash writes as fast as with
  0.5.7: 35.2 and 35.1 tokens per second in the same six chats.
- `check` also passes with the code for RDNA 2 and RDNA 4, run on this RDNA 3 card.
- 135 unit tests pass, and the code for Linux compiles. The new part has not run on Linux or on another processor yet.
