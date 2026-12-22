# Faster prompts and pictures, 2026-12-22

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. `PYROCLAST_STAMPS=1` with
`pyroclast bench` shows how long the graphics card spends in each step.

| `pyroclast bench`, tokens per second | 0.2.2 | Now | |
| --- | ---: | ---: | ---: |
| NemoChonk, 2,048 tokens | 4,198 | 4,375 | +4% |
| NemoChonk, 32,768 tokens | 4,697 | 5,253 | +12% |
| NemoChonk, 130,000 tokens | 4,412 | 4,940 | +12% |
| Qwen4 8-bit, 2,048 tokens | 5,003 | 5,014 | same |
| Qwen4 8-bit, 32,768 tokens | 6,653 | 6,970 | +5% |
| Qwen4 8-bit, 130,000 tokens | 5,954 | 6,967 | +17% |
| Qwen4 4-bit, 32,768 tokens | 6,938 | 7,347 | +6% |
| Muse, 8,192 tokens | 1,524 | 1,522 | same |

One run of each version, the best round (one to three rounds). Short prompts vary by a few percent from round to round.

# Qwen4 slowed down with long prompts

## The cause

Every token of Qwen4 looks at the 512 best blocks of four earlier tokens. To find them it has to score all blocks, so this work grows with the length of the
chat. Pyroclast scored them with ordinary instructions and then sorted all scores in several passes.

| Per 16,384 tokens, 131,072 tokens into a chat | Before | Now |
| --- | ---: | ---: |
| Finding the blocks, alone on the graphics card (`search-test`) | 740 ms | 146 ms |

## The fix

The matrix units now score all blocks, with slightly rounded numbers. The rounding error has a known limit, so it is certain which blocks could still be among the best 512:
usually 530 to 600. Only these are scored again with the old arithmetic, and the choice is made from those scores. It is the same as before, down to the last tie.
If too many blocks are too close to call, all are scored the old way.

## Speed

| 8-bit Qwen4 (`UD-Q8_K_XL`) | Before | Now | |
| --- | ---: | ---: | ---: |
| 131,072 tokens (`pyroclast bench`, 2 rounds) | 5,951 tok/s | 6,682 tok/s | +12% |

## Checks

- `pyroclast search-test`: the old and the new way choose the same blocks for six kinds of made-up data (also equal keys, and queries without any match) at six lengths
  up to 131,070 tokens, and with `--kv int8`, `nvfp4` and `q4_0`.
- `pyroclast same` with prompts of 30,000 and 110,000 tokens at three temperatures: the same texts before and after.
- The limit of the rounding error, checked on the processor in 56 cases: off by 5 steps at most, 36 are allowed for.
- `PYROCLAST_PROMPT_SEARCH=old` brings the old way back, for comparing. RDNA 2 has no matrix units and still uses it.

# NemoChonk, all models and pictures

## Kernels that ran out of registers

A thread of the graphics card has 256 registers. Kernels that need more keep the rest in memory, which is slow, and nothing warns about it. The compiled files
do say so (`vgpr_spill_count` in `llvm-readelf --notes`). Two kinds of kernels held several large results at once:

| | Values kept in memory | Before | Now |
| --- | ---: | ---: | ---: |
| NemoChonk, choosing the experts, per 16,384 tokens | 371 | 244 ms | 55 ms |
| Picture of 1400 x 1000 pixels, NemoChonk | up to 501 | 4,039 ms | 1,966 ms |
| The same, Muse | up to 481 | 2,214 ms | 1,781 ms |
| The same, Qwen4 | up to 450 | 1,221 ms | 747 ms |

Now twice as many threads do half the work each.

## Neighbours share what they read

A multiplication is cut into tiles that run side by side. They went along the tokens first, so in many steps the same inputs were read from
memory again and again. Now the shorter side goes first, and tiles that run at the same time share their inputs. NemoChonk's shared expert takes about 277 instead of 410 ms.

## Every token fetched once

The convolution of the linear attention needs each token and the three before it. It fetched all four for every token; now eight tokens are worked on together
and fetched once: 35 instead of 103 ms per 16,384 tokens for NemoChonk.

## Checks

- `pyroclast same`: the same texts before and after, at three temperatures, for NemoChonk, Qwen4 (4-bit) and Muse.
- `pyroclast see --out`: the same bytes from all three picture readers.
- The code for RDNA 4, tried on an RX 7900 XTX (`--features as-rdna4`): the same texts as version 0.2.2 with that code, for NemoChonk and 4-bit Qwen4, and the same bytes from the
  picture readers as the RDNA 3 code. Its texts differ from those of the RDNA 3 code, though, and did so in 0.2.2: over 40 tokens of 4-bit Qwen4 the mean KL divergence was 0.009, about
  as much as between reading and writing the same tokens (0.008). Why is not known yet.
- The code for RDNA 2, tried the same way: guessed and unguessed texts identical in `pyroclast same`.
