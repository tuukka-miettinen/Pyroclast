# BetterBench of Pyroclast 0.5.7

Made on 2026-12-24 with `python tools/version_bench.py --only flash-next,deepseek`: the two models that are new in this version.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. Context 262,144 for Qwen3.8-Flash-Next and 1,048,576 for DeepSeek.
One run per model; expect a few percent of difference between runs, mostly in writing. The [live display](../../USAGE.md#live-display) was open.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. The tables: [Qwen3.8-Flash-Next](../../benchmarks/flash-next.md) · [DeepSeek V4.1 Flash](../../benchmarks/deepseek.md).

Qwen3.8-Flash-Next against Avalon: [the comparison](../2026-12-24-flash-next-avalon/README.md).

The older models were not run again. They write the same texts as with 0.5.5, and on RDNA 2 and RDNA 3 the graphics card runs the same instructions for them. (For RDNA 4 the compiler arranges four of Qwen4's search
kernels a little differently in every build, also from the same source.)

## Long prompts

Many lines of numbers or plain words with facts hidden in them, one chat each:

| Model | Prompt | Reads | Then writes | Found |
| --- | ---: | ---: | ---: | --- |
| Qwen3.8-Flash-Next | 151,045 tokens | 3,338 tok/s | not noted; 62 to 71 tok/s after 70,000 to 90,000 | 3 of 3 |
| DeepSeek V4.1 Flash | 147,553 tokens | 2,037 tok/s | 42.5 tok/s | 3 of 3 |
| DeepSeek V4.1 Flash | 553,455 tokens | 1,884 tok/s | 47.1 tok/s | 3 of 3 |
| Qwen4 35B-A3B, 4-bit | 603,340 tokens | 6,509 tok/s | 109 tok/s | 10 of 10 |
| NemoChonk Nano 95B | 622,035 tokens | 3,360 tok/s | 131 tok/s | 10 of 10 |
| Qwen4 35B-A3B, 4-bit, lines of numbers | 592,754 tokens | 6,591 tok/s | 127 tok/s | 2 of 3 |
| NemoChonk Nano 95B, lines of numbers | 375,240 tokens | 4,046 tok/s | 168 tok/s | 2 of 3 |

The last four are longer than, or meant to go beyond, the 524,288 tokens that were the limit before. "Lines of numbers" are tens of thousands of lines like "Line 19013: value 8632.": there each of the two models once
named the value of a line close by (one line and five lines off). With facts written as sentences between ordinary words, both found all ten, from the beginning to the end of the text.

## Exactness

DeepSeek's real files, against a calculation of the whole model in double precision (`pyroclast plain`): distance (mean KL divergence) and how often both name the same most likely token.

| Text | Writing | Reading | Same most likely token |
| --- | ---: | ---: | --- |
| 20 tokens | 0.0007 | 0.0011 | 20 and 20 of 20 |
| 300 tokens | 0.0078 | 0.0087 | 289 and 286 of 300 |

Writing and reading differ from each other as much as from the exact numbers (0.008), the distance does not grow with the text, and the real next token is predicted as well as by the exact calculation
(+0.006 +- 0.009 and -0.007 +- 0.010). That is what rounding looks like. Where another token came first, the two were nearly always about equally likely. A text of 300 tokens is short; longer ones were not compared.

Qwen3.8-Flash-Next, against a full-precision calculation (float32): 0.003 at 4,000 tokens.

## Pictures

The picture readers were compared with a calculation in NumPy from the same files, for two pictures (500 x 380 and 1500 x 900 pixels). A typical number differs by 0.0025% with Qwen3.8-Flash-Next
(the largest difference is 0.04%) and by 0.008% with DeepSeek (the worst token by 0.03%). Reading them takes 0.06 and 0.7 s with Qwen3.8-Flash-Next, 0.11 and 1.1 s with DeepSeek.

## Checks

- `tools/server_test.py`: all checks pass with both new models, and again with NemoChonk and 4-bit Qwen4.
- `check`: with both new models, passes of several tokens choose the same words as single tokens.
- `same`, DeepSeek, with the experts held in place: 200 of 200 tokens the same with and without guesses, at temperature 0, 0.7 and 1.
- DeepSeek often finds two words almost equally likely. Which one wins can depend on whether an expert was calculated by the processor or by the graphics card, because the two round differently.
  So the same question can be answered in other words after another chat has moved the experts. The facts asked for were right every time.
- `same` (200 tokens, Muse Glimmer 100, at temperature 0, 0.7 and 1): the same texts as with 0.5.5 for all seven older model files, with and without guesses. `check` with 4-bit Qwen4: passes of 2 to 6
  tokens give the same numbers as single tokens, to the last bit.
- 135 unit tests pass, and the code for Linux compiles. Neither model has run on Linux, on another card or on another PC yet.
