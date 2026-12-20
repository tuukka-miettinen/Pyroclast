# More Radeons: what was checked, and how (2026-12-20)

The branch `rdna3-rdna4` adds GPU code for every RDNA 3, 3.5 and 4 chip. Only one card was at hand, the RX 7900 XTX
(`gfx1100`, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2). **Nothing here was run on any other card.**

## RDNA 3: same as before

- The machine code (`.text`) and constants (`.rodata`) of the `gfx1100` build are byte-identical to those of `main` (`a7445c2`).
- 3,000 tokens read, logits of the last 150 compared with `main`: bit-identical.
- Speed, `bench --pp 16384 --tg 200 --rounds 3 --ctx 262144`, tok/s in rounds 1 / 2 / 3:

| | Reading | Writing |
| --- | --- | --- |
| `main` | 3692 / 3628 / 3652 | 181.2 / 207.3 / 161.4 |
| this branch | 3732 / 3761 / 3732 | 168.9 / 214.6 / 179.7 |

  Writing varies this much from run to run, because it depends on which guesses come true.

## Other RDNA 3 chips

The code objects for `gfx1101`, `gfx1102` and `gfx1103` were relabeled as `gfx1100` and run on the XTX. Logits of 150 tokens, read
as a block and written one by one: bit-identical to `main` for all three. This shows that the code is right, not how fast those
cards are. The `gfx115x` builds were only compiled.

## RDNA 4

What is different there: each lane of a matrix instruction takes 8 of the 16 columns instead of all of them. The kernels use
that to fetch operands from local memory half as often (32 instead of 64 loads in `p_expert2`), which on the XTX is what limits
them. Precision is the same: FP16 operands, FP32 sums. RDNA 4's FP8 and INT8 matrix modes are not used, because the values that
get multiplied with the weights would have to be rounded.

- The data order comes from two other programs with code for such cards, which agree: llama.cpp's `mma.cuh` and Strata's kernels.
- `--features as-rdna4` runs that code on an RDNA 3 card, with the matrix instruction acted out in the RDNA 4 order. Logits of
  150 tokens and the output of the picture reader: bit-identical to `main`. `check --at 3000`: passed.
- In the `gfx1201` disassembly, the loop that waits for the processor reads past all caches, and barriers use the new instructions.
- At every start on an RDNA 4 card the engine checks the data order first and stops if it is not as expected.

Not checked, for lack of a card: that it runs at all on RDNA 4, and how fast.

## Cards with less memory

An XTX limited with `--card`, one round each. Other programs held 1.7 GiB. A real smaller card has less computing power and
slower memory, so expect less than this.

| `--card` | Reserved | Experts on the card | Blocks of | Prompt | Reads | Writes (150 tokens) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 3.75 GiB | 2,360 | 16,384 | 4,096 | 2,212 | 109.6 |
| 12 | 3.00 GiB | 1,316 | 8,192 | 12,000 | 2,563 | 109.6 |
| 8, `--reserve 2` | 2.00 GiB | 352 | 1,024 | 12,000 | 1,518 | 84.4 |
| 8 | 3.00 GiB | does not start: 0.21 GiB left, 0.52 needed | | | | |

Correctness at `--card 8 --reserve 2`, `check --at 3000,9000`: mean KL 0.000006 and 0.000000, same best token 12/12 and 12/12,
1 to 8 tokens per pass identical to the last bit. At `--card 16`, `same --at 5000 --n 120`: 120/120 identical at all three
temperatures.
