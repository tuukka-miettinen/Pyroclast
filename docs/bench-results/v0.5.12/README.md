# BetterBench of Pyroclast 0.5.12

Made on 2026-12-25 with `python tools/version_bench.py --only nemochonk`: this version changes the speed of NemoChonk only. The run before was made with 0.5.5; until 0.5.11 the code for
NemoChonk on the graphics card stayed the same.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run; expect a few percent of difference between runs.
The status window of that version was open.

| Tokens per second | 0.5.5 | 0.5.12 | Change |
| --- | ---: | ---: | ---: |
| Writes, weighted average | 196.1 | 205.0 | +5% |
| Reads, 2K tokens | 4,364 | 4,094 | −6%, [chance](#short-prompts) |
| Reads, 8K tokens | 5,141 | 5,205 | +1% |
| Reads, 16K tokens | 5,295 | 5,397 | +2% |
| Reads, 32K tokens | 5,253 | 5,306 | +1% |
| First token, weighted median | 169 ms | 163 ms | |

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. All tasks: [the model's page](../../benchmarks/nemochonk.md).

## What changed

- **Very long chats.** The search for the 2,048 most relevant earlier positions is faster from 131,072 tokens on, with the same choice. BetterBench's prompts are shorter, so it does not show here:
  [measurements](../2026-12-25-nemochonk-deep-search/README.md).
- **Writing.** The busiest experts are on the card before the first word, and the draft head chooses among four times as many words on cards with more than 18 GB: [measurements](../2026-12-25-nemochonk-first-words/README.md).

## Short prompts

Every version's eight passes at 2K lie between 3,977 and 4,448 tokens per second. To see whether 0.5.12 is slower, 16 prompts of about 1,730 tokens went to the state before these changes and to 0.5.12, each started twice
(old, new, new, old). Medians: 4,002 and 4,000 tokens per second before, 3,980 and 4,142 with 0.5.12. With the same prompt, 0.5.12 needed 0.996 times as long (median).
