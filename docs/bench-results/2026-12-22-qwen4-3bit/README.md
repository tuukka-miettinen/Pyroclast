# Qwen4 35B-A3B in 3 bits, 2026-12-22

File: `UD-Q3_K_XL` from Unsloth, 28.8 GiB. Its second part is the same as that of `UD-Q4_K_XL`.

**In short:** with 12 and 16 GB of graphics memory it writes 31 and 14% faster than the 4-bit file and has room for much longer chats. With 24 GB it is hardly faster.
Its predictions are further from the 8-bit file's than those of the 4-bit file.

## Speed

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.

| 24 GB, BetterBench `--quick`, tokens per second | 3-bit | 4-bit (0.3.0) | |
| --- | ---: | ---: | ---: |
| Writes, weighted average of 8 tasks | 294.0 | 284.0 | +4% |
| Reads, 2K tokens | 5,628 | 5,481 | +3% |
| Reads, 8K tokens | 6,928 | 6,841 | +1% |
| Reads, 16K tokens | 7,232 | 7,159 | +1% |
| Reads, 32K tokens | 7,112 | 7,024 | +1% |

One run each, so differences of a few percent mean little. 9,852 of the 10,240 experts are on the card.

Against [Avalon](https://github.com/freriadoc/Avalon) with the same file, one run each:

| 24 GB, BetterBench `--quick`, tokens per second | Pyroclast | Avalon | |
| --- | ---: | ---: | ---: |
| Writes, weighted average of 8 tasks | 294.0 | 169.4 | 1.74x |
| Reads, 2K tokens | 5,628 | 2,911 | 1.93x |
| Reads, 8K tokens | 6,928 | 5,741 | 1.21x |
| Reads, 16K tokens | 7,232 | 6,180 | 1.17x |
| Reads, 32K tokens | 7,112 | 6,450 | 1.10x |

First token (weighted median): 129 ms against 154. [Chart and every task](../../benchmarks/qwen4.md#3-bit-ud-q3_k_xl).

Avalon is commit `2d0c982a4`, unchanged, built with ROCm 10.2, with the settings of [the 4-bit comparison](../../bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md#settings).
It keeps its memory of the chat in 8 and 4 bits, Pyroclast in 16, and it was not tuned for this test. Pyroclast is 0.3.0 plus the reader for this file.

| Smaller cards, tried by limiting the same PC | 3-bit writes | 4-bit writes | | 3-bit, longest chat | 4-bit, longest chat |
| --- | ---: | ---: | ---: | ---: | ---: |
| 12 GB | 199 tok/s | 152 tok/s | +31% | 184,320 tokens | 65,536 tokens |
| 16 GB | 213 tok/s | 187 tok/s | +14% | 331,776 tokens | 163,840 tokens |

`tune` with `--ram 23 --threads 8 --simd avx2`, average of four fresh chats of up to 350 tokens each ([chats.txt](chats.txt)). Nobody has tried it on a real card
of that size yet.

## Quality

Next-token probabilities at 1,500 positions, measured as on [the quality page](../../QUALITY.md#how-it-was-measured).

| | Distance (mean KL divergence) | Same most likely token |
| --- | ---: | ---: |
| **What the file costs:** 3-bit against a full-precision calculation of the 8-bit file | 0.0346 ± 0.0032 | 1,433 of 1,500 (95.5%) |
| 4-bit against the same | 0.0220 ± 0.0018 | 1,442 of 1,500 (96.1%) |
| **What Pyroclast adds:** 3-bit, writing, against a full-precision calculation of the 3-bit file | 0.0038 | 1,479 of 1,500 (98.6%) |
| 3-bit, reading, against the same | 0.0041 | 1,480 of 1,500 (98.7%) |

*Corrected on 22 December:* the last two rows were 0.0066 and 0.0065 before. The reference had rounded the inputs of the 3-bit formats to 8 bits instead of using full precision
([its change to llama.cpp now](llama-exact.patch)). The first two rows never used that part.

## How it works

The file has two formats that were new to Pyroclast, both only in the experts' first matrices. IQ3_S stores groups of four numbers as an entry in a list of 512, plus their
signs. Every number is one of 16 evenly spaced steps, so Pyroclast writes them down as plain 4-bit numbers when it loads the file: nothing is rounded, and the graphics card
needs no list. IQ4_XS picks one of 16 unevenly spaced numbers. An expert takes 1.7 MiB instead of 2.2.

## Checks

- `kq-test`: all kinds of experts against 64-bit arithmetic, on the graphics card and the processor, with the code for RDNA 3, 4 and 2.
- `check` and the server test (pictures, tools, JSON, long chats) with the real file on the RX 7900 XTX, and `same` there with the code for RDNA 3, 4 and 2.
- The kernels for all other files are the same, instruction by instruction (RDNA 3).
