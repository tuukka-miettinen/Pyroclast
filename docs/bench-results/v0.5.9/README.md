# BetterBench of Pyroclast 0.5.9

Made on 2026-12-24 with `python tools/version_bench.py --only deepseek`: this version changes the speed of DeepSeek V4.1 Flash only. The run before was made with 0.5.7;
0.5.8 is as fast as that with this model.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run; expect a few percent of difference between runs.
The [live display](../../USAGE.md#live-display) was open.

| Tokens per second | 0.5.7 | 0.5.9 | Change |
| --- | ---: | ---: | ---: |
| Writes, weighted average | 45.2 | 47.5 | +5% |
| Reads, 2K tokens | 620 | 639 | +3% |
| Reads, 8K tokens | 1,318 | 1,342 | +2% |
| Reads, 16K tokens | 1,690 | 1,715 | +1% |
| Reads, 32K tokens | 1,861 | 1,878 | +1% |
| First token, weighted median | 868 ms | 863 ms | |

Nothing was changed for reading, so those differences may be chance. `*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. All tasks: [the model's page](../../benchmarks/deepseek.md).

## What changed

- **Better guesses.** Up to eight experts that the next layer will probably need come into the processor's caches early, or from the SSD. The guess now mixes the model's four streams the way the next layer does, and adds what
  usually changes in between (a running average, as with [Qwen3.8-Flash-Next](../v0.5.8/README.md#what-changed)). In the trials, 71% of the experts that came early were needed, before 67%.
- **In turns.** The threads calculate all experts of a layer in turns instead of one after the other. Some come from RAM and others from the caches, and so both are busy.
- **Fewer instructions.** For the formats IQ2_XXS and IQ2_XS, 64 weights now share a register instead of 16. The input is written as four digits in base 256, and the sums inside a block are whole numbers without rounding.
  One core needs 6.4 to 6.8 ns for 256 weights instead of 9.1 to 9.3. This needs AVX-512 with VBMI and VNNI (Zen 4 and later); other processors calculate as before.

Of a step of about 43 ms, about 20 now go into reading experts from RAM at its full speed, 5 into waiting for the SSD and 17 into the graphics card's work.

Four chats with 150 new tokens each at temperature 0.7 (`pyroclast tune`), average speed right after the start and in a second round:

| 0.5.8 | 0.5.9 |
| ---: | ---: |
| 36.6 / 42.0 tok/s | 38.6 / 43.5 tok/s |

Tried and left out, because it was slower or no faster: asking for the next layer's experts while calculating, filling the caches while waiting for the SSD, more early experts, the new calculation for IQ1_M.

## Checks

- Against a calculation of the same file in double precision, over 300 tokens: mean distance (KL divergence) 0.0073, with 0.5.8 0.0078; the same most likely token in 286 and 289 of 300. That is the same within chance.
- The new sums alone, against double precision: 4 to 12% smaller errors than before in all six cases (two formats, three kinds of input).
- `check`: passes of 2 to 6 tokens give the same numbers as single tokens, to the last bit, also with the code for RDNA 2 and RDNA 4, run on this RDNA 3 card.
- `same`, 120 tokens each at temperature 0, 0.7 and 1 after 900 tokens: all texts the same in every run.
- `deepseek-test` and `tools/server_test.py` with DeepSeek: all passed.
- The seven older model files write the same texts as before (`same`, 21 of 21). Qwen3.8-Flash-Next writes as fast as with 0.5.8: 95 and 99 tokens per second in four chats and a second round, before 94 and 97.
- 140 unit tests pass, and the code for Linux compiles. The new part has not run on Linux or on another processor yet.
