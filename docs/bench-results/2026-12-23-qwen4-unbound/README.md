# Qwen4 35B-A3B Unbound, 2026-12-23

File: `Q4_K_M-Paired` of version 2.0 from [nokeep labs](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF), 22.3 GiB, with the word table in IQ4_NL (10.7 GiB).

**In short:** it is as fast as the 4-bit file of the original model, and calculated just as exactly.

## Speed

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.

| BetterBench `--quick`, tokens per second | Unbound | Original, 4-bit (UD-Q4_K_XL) |
| --- | ---: | ---: |
| Writes, weighted average of 8 tasks | 287.0 | 282.2 |
| Reads, 2K tokens | 5,467 | 5,392 |
| Reads, 8K tokens | 6,907 | 6,943 |
| Reads, 16K tokens | 7,205 | 7,238 |
| Reads, 32K tokens | 7,059 | 7,092 |
| First token (weighted median) | 136 ms | 122 ms |

One run each with version 0.5.2, so differences of a few percent mean nothing. 8,573 of the 10,240 experts are on the card.

| Smaller cards with 32 GB of RAM, tried by limiting the same PC | Reads 8,000 tokens | Writes, two texts | Longest chat |
| --- | ---: | ---: | ---: |
| 12 GB | 7,126 tok/s | 214 and 166 tok/s | 126,976 tokens |
| 16 GB | 7,116 tok/s | 250 and 223 tok/s | 233,472 tokens |

`bench --pp 8000 --tg 256 --rounds 2 --card 12 --ram 23 --threads 8 --simd avx2`, the word table on the SSD. A real card of that size calculates and copies more slowly than
this one; nobody has tried it on one yet.

## How exactly it is calculated

Next-token probabilities at 1,500 positions against a full-precision calculation of the same file, measured as on [the quality page](../../QUALITY.md#how-it-was-measured).

| | Distance (mean KL divergence) | Same most likely token |
| --- | ---: | ---: |
| Writing | 0.0045 | 1,474 of 1,500 (98.3%) |
| Reading | 0.0054 | 1,469 of 1,500 (97.9%) |

This says how well Pyroclast calculates the file, not how good the model is.

## How it works

The experts have 4 bits in most layers, 4 to 6 in the first ten and two others, and 8 in the last one. If every place for an expert were big enough for the largest, only about half of them would fit on the
card. So a place holds the lower 4 bits only, and the upper bits lie apart. They are needed in 13 of the 40 layers, take about 2 GiB and always stay on the card. Nothing is rounded.

## Checks

- `kq-test`: all kinds of experts against 64-bit arithmetic, on the graphics card and the processor (AVX-512 and AVX2), with the code for RDNA 3, 4 and 2.
- `check` and `same` with the real file (RDNA 3): identical text with and without guesses, also with most experts calculated by the processor.
- The server test (pictures, tools, JSON, long chats) passes all 40 checks.
- The kernels for all other files are the same, instruction by instruction (RDNA 3), and NemoChonk and Qwen4 in 3, 4 and 8 bits write the same texts as before.
