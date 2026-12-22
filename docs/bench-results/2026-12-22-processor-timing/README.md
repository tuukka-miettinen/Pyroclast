# Timing the processor at the start, 2026-12-22

While a prompt is read, the processor computes some of the experts that are not in graphics memory, and the rest go over PCIe to the graphics card. Both should
finish together. Until now Pyroclast assumed the speed of a Ryzen 9 9950X3D. A slower processor got too much, and the graphics card waited for it.
[Seen on a Ryzen 7 5800X3D.](../2026-12-22-rx-6800-xt/README.md)

Now it times 768 experts with 1 token each, which shows how fast RAM is, and 768 with 32 tokens, which shows how fast the processor calculates. That takes 0.1 s on the
Ryzen 9 9950X3D and 0.8 s with 4 of its cores. If a time is close to that processor's (0.7 to 1.4 times), nothing changes.

## Reading speed

NemoChonk, seconds to read a prompt, lower is better. RX 7900 XTX with the RDNA 2 code (`--features as-rdna2 --card 16`), Ryzen 9 9950X3D limited with
`--threads 8` or `4` and `--simd avx2`. "Before" is `--prefill-cpu-cost 1`. Up to 2,000 tokens: median of four rounds. From 4,000: one round.

| Tokens | 8 cores, before | 8 cores, now | 4 cores, before | 4 cores, now |
| ---: | ---: | ---: | ---: | ---: |
| 300 | 0.37 | 0.36 | 0.59 | 0.47 |
| 1,000 | 0.68 | 0.64 | 1.17 | 0.79 |
| 2,000 | 1.26 | 1.03 | 2.23 | 1.18 |
| 4,000 | 2.15 | 1.78 | 3.72 | 1.92 |
| 8,000 | 4.39 | 4.25 | 5.92 | 4.34 |
| 16,000 | 8.04 | 8.14 | 9.23 | 8.19 |

Qwen4 in 4 bits, 8 cores: no gain, as little of its reading is left to the processor. One round: 0.47 instead of 0.41 s at 1,000 tokens, but that was the first prompt after
the start; 1.19 and 1.17 at 4,000; 2.32 and 2.31 at 8,000; 4.49 and 4.72 at 16,000.

A fixed value cannot do the same: `--prefill-cpu-cost 8` was as fast from 2,000 tokens on with 4 cores, but took twice as long as before for 300 tokens with 8.

**With all 16 cores and AVX-512 nothing changes:** both times are within 2% of the stored ones, so the work is shared out as before.

These are not runs on an older PC: its RAM and PCIe are slower as well.

## Checks

- With the new split active (RDNA 2 code, 16 GB, 8 cores, AVX2): `check --at 3000,6000 --n 12` finds the same best token 24 of 24 with NemoChonk and with Qwen4 4-bit;
  `same --at 3000 --n 120` gives 120 of 120 identical tokens at temperatures 0, 0.7 and 1 with both; `tools/server_test.py` passes with NemoChonk.
- On the normal setup (RX 7900 XTX, all cores, AVX-512) `same --at 5000 --n 200 --swaps 0` writes exactly the same text as the version before, at the same speed, with
  NemoChonk and Qwen4 4-bit. Qwen4 8-bit: its times are recognised as the usual ones too, and `check` finds the same best token 12 of 12.
- The unit tests pass. The Linux version compiles; it was not run.
