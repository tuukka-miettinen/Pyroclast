# BetterBench of Pyroclast 0.5.5

Made on 2026-12-23 with `python tools/version_bench.py --only nemochonk,qwen4-4bit,qwen4-3bit,qwen4-8bit,qwen4-unbound`.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144 for NemoChonk, 524,288
for Qwen4. One run per model; expect a few percent of difference between runs, mostly in writing. Same settings as for version 0.5.4; this time the
[live display](../../USAGE.md#live-display) was open.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. The tables are on [this page](../../benchmarks/versions.md).
Muse Glimmer was not run again: it already waited the way the others do now.

## What changed

A step of writing with guesses takes about 9 ms. Until 0.5.4 the processor looked a while whether the graphics card had finished, and then took naps of 0.2 ms between two looks. It woke up too
late: the words of a step had been there for about 0.3 ms. Now it naps only if a step takes much longer.

The same texts, one way of waiting after the other (tokens per second, temperature 0 / 0.7 / 1):

| | Before | Now |
| --- | ---: | ---: |
| Qwen4 4-bit, after 1,000 tokens | 236 / 189 / 151 | 244 / 196 / 157 |
| the same again | 234 / 188 / 151 | 244 / 198 / 159 |
| Qwen4 4-bit, after 3,000 tokens | 274 / 208 / 182 | 287 / 218 / 190 |
| the same again | 274 / 208 / 180 | 287 / 217 / 192 |
| NemoChonk | 176 / 155 / 165 | 183 / 159 / 170 |
| Qwen4 8-bit | 101 / 81 / 85 | 101 / 85 / 87 |

That is 3 to 7% for 4-bit Qwen4 and 3 to 4% for NemoChonk, with the same number of passes. With 8 bits the number of passes differed, so those numbers say less.
It costs about 2% more processor time. The lines behind this table, from a test build that can wait both ways: [waiting.txt](waiting.txt).

## Checks

- `same` (200 tokens, Muse Glimmer 100, at temperature 0, 0.7 and 1): the same texts as with 0.5.4 for all seven model files, with and without guesses, and for 4-bit Qwen4 also with the
  code for RDNA 2 and RDNA 4 (`as-rdna2`, `as-rdna4`) on this card. One run with 4-bit Qwen4 gave other texts, still the same
  with and without guesses: builds of the program kept the PC busy while the model was loading, and Pyroclast measured the way to the graphics card as 16 times slower than it is. It shares out
  the work on a prompt by that measurement, which is the likely reason. Repeated on a quiet PC, the texts were the usual ones.
- `check` with 4-bit Qwen4: passes of 2, 3, 4, 5 and 6 tokens give the same numbers as single tokens, to the last bit.
- `tools/server_test.py`: all 40 checks with 4-bit Qwen4 and NemoChonk. The 92 unit tests pass, and the code for Linux compiles; 0.5.5 has not run on Linux yet.
- Fewer cores, imitated: 4-bit Qwen4 limited to 8 and to 6 cores with a 16 GB card (`--card 16`) needed about the same time per pass or a little less.
