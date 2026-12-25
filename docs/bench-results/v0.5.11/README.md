# BetterBench of Pyroclast 0.5.11

Made on 2026-12-25 with `python tools/version_bench.py --only muse-3bit,muse-int4,muse` and `--only deepseek`: this version adds the 3-bit file of Muse Glimmer and changes the speed of these two models only.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`:
5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run; expect a few percent of difference between runs.

| Tokens per second | 3-bit, 0.5.11 | INT4, 0.5.4 | INT4, 0.5.11 | Unbound Q4_K_M, 0.5.4 | Unbound Q4_K_M, 0.5.11 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Writes, weighted average | 240.3 | 206.7 | 197.6 | 170.7 | 165.1 |
| Reads, 2K tokens | 1,535 | 1,463 | 1,620 | 1,452 | 1,595 |
| Reads, 8K tokens | 1,534 | 1,501 | 1,651 | 1,500 | 1,603 |
| Reads, 16K tokens | 1,503 | 1,466 | 1,631 | 1,468 | 1,586 |
| Reads, 32K tokens | 1,435 | 1,388 | 1,562 | 1,392 | 1,503 |
| First token, weighted median | 141 ms | 160 ms | 153 ms | 162 ms | 162 ms |

The INT4 and Unbound files do not write slower than before, although it looks so here: the texts are drawn at random, and how well they can be guessed differs. With the same text a pass takes as long as in 0.5.9 or a little less (two rounds each, in turns):

| Milliseconds per pass | 0.5.9 | 0.5.11 |
| --- | ---: | ---: |
| Unbound Q4_K_M, 14.2 tokens a pass | 28.3 and 28.7 | 28.2 and 28.7 |
| INT4, about 8 tokens a pass, the guess included | 28.0 and 28.4 | 27.3 and 27.2 |

## DeepSeek V4.1 Flash

| Tokens per second | 0.5.9 | 0.5.11 |
| --- | ---: | ---: |
| Writes, weighted average | 47.5 | 47.6 |
| Reads, 2K tokens | 639 | 628 |
| Reads, 8K tokens | 1,342 | 1,449 |
| Reads, 16K tokens | 1,715 | 1,942 |
| Reads, 32K tokens | 1,878 | 2,176 |
| First token, weighted median | 863 ms | 854 ms |

- **Attention for prompts** uses the matrix units of RDNA 3 cards. For 16,384 tokens it takes 1.31 instead of 2.44 s of a prompt of about 8.3 s. Cards of RDNA 2 and RDNA 4 keep the code they had.
- **One of the two matrices after attention** is multiplied in groups of 256 rows: 0.59 instead of 0.76 s, with the same bits (RX 7900 only, where it was measured).
- **Guesses** are drawn with the random numbers the model's own draw will use. In six chats at temperature 1 a pass gave 1.78 instead of 1.65 tokens and writing went from 37.3 to 38.8 tokens per second; in BetterBench it makes no difference.

## Long chats: Muse Glimmer

After a prompt of 59,253 tokens in English and one of 59,256 with Python code, 20 answers of 256 tokens each at temperature 1:

| Tokens per second | INT4, before | INT4, 0.5.11 | 3-bit, 0.5.11 |
| --- | ---: | ---: | ---: |
| English | 97.9 | 120.9 | 148.0 |
| Python | 117.6 | 147.8 | 170.2 |

All 20 answers to each prompt found the codes hidden in it. These were measured before the last change to passes of 16 tokens with the 3-bit file, which made them faster.

## What changed

- **3-bit files.** The file mixes 13 formats. Each is multiplied in its own way, with the matrix units of the card. The tables of patterns lie in the memory of a group of threads; in graphics memory a look into them had to wait for the
  weights that were asked for earlier. That was the largest gain. A pass of 16 tokens takes 25.7 ms with this file and 27.3 ms with INT4, the guess included.
- **Passes of up to 8 tokens** are calculated in a way of their own with the 3-bit file: 20.5 ms for 7 tokens, the guess included. Pyroclast measures both kinds while it writes and takes the one that promises more tokens per second.
- **Attention without a window** (13 of the 52 layers). Four tokens of a pass share the keys and values they fetch, and the loop has fewer instructions. After 59,000 tokens it takes 5.3 instead of 9.5 ms for 16 tokens, and 1.0 instead of 4.2 ms for one.
  The keys are cut at fixed places, so that a token's result has the same bits whatever else is in its pass.
- **Reading.** Prompts use the same shorter loop. From 768 tokens on, the INT4 and Unbound files are multiplied in groups of 256 rows instead of 128, which fetch the inputs half as often (RX 7900 only, where it was measured), and long prompts are read 1,536 tokens at a time.
- **4-bit files.** The scales of the rows lie side by side, as the weights do.

In a pass of 7 tokens, about 14 of 21 ms go into the products with the weights, which are read at 500 to 840 GB/s; the best this card reached in the trials was 870.

## Checks

- Against a calculation of the same 3-bit file in 32-bit numbers, over 600 tokens of code and prose: the same most likely token in 600 of 600, both when writing and when reading; mean distance (KL divergence) 0.0000005 to 0.000003.
- `mix-test`: products in all formats, against exact sums, with the code for RDNA 3, RDNA 2 and RDNA 4, run on this RDNA 3 card. The two kinds of passes give the same bits.
- `check` with both files at up to 20,000 tokens, and at up to 3,000 with the code for RDNA 2 and RDNA 4: passes of 2 to 16 tokens, with and without branches, give the same numbers as single tokens, to the last bit.
- `same` with both files, 200 tokens each at temperature 0, 0.7 and 1, after 900 and 8,100 tokens: all texts the same with and without guesses.
- `tools/server_test.py` with the 3-bit file: 46 of 47 passed, pictures too. In the last one the model repeats a list in its thoughts instead of answering; it does the same with the older attention code.
- Texts of INT4 and Unbound can differ from those of 0.5.10 after a while, because the new attention rounds the last bit differently.
- DeepSeek, 300 tokens read as a prompt, against a calculation in 64-bit numbers: mean distance (KL divergence) 0.0072, worst 0.114, the same most likely token in 283 of 300. 0.5.9 has 0.0082, 0.094 and 285: no clear difference either way.
- DeepSeek, `deepseek-test`: the new attention against exact sums; 2 to 7 of 98,304 values are rounded to the neighbouring step. `check` at up to 20,000 tokens and all 49 checks of `tools/server_test.py` passed.
- DeepSeek, `same` after 900 tokens: at temperature 0.7 and 1 all 200 tokens the same with and without guesses. At temperature 0 the texts part after 31 tokens, and so do two runs without guesses: experts move between card and processor, which round differently.
- `tools/server_test.py` with INT4: 46 of 47 passed; the failed one, a context that grows while writing, failed with earlier versions too.
- With `--card 16` and `--card 12 --draft off --reserve 2` it starts, reads and writes. No real card of that size has run it yet.
- 148 unit tests pass, and the code for Linux compiles. It has not run on Linux.
