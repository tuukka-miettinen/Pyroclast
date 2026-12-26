# NemoChonk Nano 95B with experts in i-quants (GSQ-RCO), 26 December 2026

The file `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S` from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), in which every matrix has a format
of its own: IQ2_XXS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS or Q4_K. With the draft head (MXFP4) and the picture reader (BF16) of the same page.

PC: Radeon RX 7900 XTX (24 GB), Ryzen 7 5800X3D (8 cores, no AVX-512), 64 GB of RAM, Windows 11, ROCm 10.2. One PC, one file: nothing else was tried.

Measured with this support on top of version 0.5.12, before it was moved onto 0.6.1. What was repeated there is [at the end](#on-061).

**In short:** it runs, as exactly as the other files. Beside Unsloth's UD-Q4_K_XL on the same PC it is as fast at writing, reads 4 to 6% slower, takes 8 GiB less RAM and
has room for a longer chat.

## Beside the 4-bit file

Both with `--reserve 4.25 --park 2`; Unsloth's also with `--ram 45`, which this PC needs for it.

| | IQ3_S | Unsloth UD-Q4_K_XL |
| --- | ---: | ---: |
| On disk | 37.2 GiB | 49.7 GiB |
| Experts in VRAM at the start | 6,081 of 14,336 | 4,177 of 14,336 |
| Page-locked RAM for the experts | 36.6 GiB | 42.2 GiB, and 1,408 experts in VRAM alone |
| Weights in VRAM besides the experts | 2.99 GiB | 4.64 GiB |
| Longest chat | 1,048,576 tokens | 765,952 tokens |
| Reads 4,096 tokens (`tools/bench.py`, median of 3) | 4,117 tok/s | 4,384 tok/s |
| Reads 16,360 tokens | 4,869 tok/s | 5,063 tok/s |
| Writes, four chats of 300 tokens (`tune`, three rounds) | 123, 133, 130 tok/s | 126, 129, 125 tok/s |
| Experts found in VRAM while writing | 89 to 90% | 80 to 81% |

More experts are on the card, but one that is not costs the processor more: about 115 microseconds instead of 65. Its second matrix cannot skip the inputs that are zero (84%), because one
index stands for 4 or 8 of them.

## Exactness

Against a calculation of the same file in 32-bit numbers (llama.cpp on the processor with [llama-exact.patch](../2026-12-22-qwen4-3bit/llama-exact.patch)), the last 300 of 400 tokens:

| Text | | Distance (mean KL divergence) | Same most likely token |
| --- | --- | ---: | ---: |
| Code | writing | 0.0012 ± 0.0001 | 295 of 300 |
| Code | reading | 0.0010 ± 0.0001 | 295 of 300 |
| Prose | writing | 0.0026 ± 0.0003 | 292 of 300 |
| Prose | reading | 0.0025 ± 0.0003 | 292 of 300 |

No weight in few bits is rounded. The few matrices that the file has in 16 bits become Q8_0, as with every NemoChonk file.

## Checks

| | |
| --- | --- |
| The readers against gguf-py, 13 tensors of all six formats, a million weights each | no weight differs |
| `iq-test`: every kernel and format, one to eight tokens, against f64 | pass |
| `check` | passes, 2 to 8 tokens per pass identical to the last bit |
| `same --at 5000` | 200 of 200 identical at all three temperatures |
| `same` with `--ram 30`, and with `--ram 20` (1,686 experts only on the SSD), `PYROCLAST_SUMS=1` | identical, all experts have the bytes of the file |
| `tools/server_test.py` | all 49 checks pass, after a change to the test: see below |
| `--features as-rdna2` and `as-rdna4`: `iq-test`, `check`, `same`; server test with `as-rdna2` | pass |
| Unsloth's file: `check`, `same --at 5000` | pass |
| Kernels of all 13 chips against 0.5.12 | 129 of 143 files are the same instructions. The other 14 (Qwen4 on RDNA 4, DeepSeek on two chips) have the same source; for one of them the unchanged source was compiled twice, and the two results differed from each other as well |

**A loop at temperature 0.** The server test asks for a poem of 20 lines at temperature 0 and without a limit. With this file the model never stopped thinking about line 18. The calculation in 32 bits
follows the same text just as closely (445 of 450 tokens the same as Pyroclast's choice), so it is the file, not the engine. With temperature 0.7 or 1 it finishes. The test now has a limit and then tries again with 0.7.

## On 0.6.1

The same PC and file. The formats and the arithmetic are those above; how the kernels are told what they read changed, to that of the files in any common formats.

| | |
| --- | --- |
| Against the version above, `same --at 5000 --n 100 --ram 30`, the same text | the same answers at temperature 0, 0.7 and 1, token for token |
| `iq-test` | pass |
| `check` at 60, 1,500 and 3,000 tokens | passes, 2 to 8 tokens per pass identical to the last bit |
| `same --at 5000` with 200 tokens, and with 100 and `--ram 20` (2,491 experts not in RAM), `PYROCLAST_SUMS=1` | identical, all experts have the bytes of the file |
| Unsloth's file: `check`, `same --at 5000` | pass |
| `tools/server_test.py` | all 49 checks pass, and with `--slots 4` the 9 for several chats at once |
| Writes, `tune --set swaps --to 16,16,16`, two starts of each version in turns, mean of six | 119.4 tok/s, the version above 120.5: no difference beyond what two rounds differ by |

Kernels of all 13 chips against 0.6.1: 151 of 169 files are the same instructions, among them all for gfx1100. The other 18 (Qwen4 on RDNA 4, DeepSeek on two chips, NemoChonk's for any formats on one) have the same source after
the preprocessor, so the compiler does not always make the same of it. Not repeated: the distance from a full-precision calculation, `--features as-rdna2` and `as-rdna4`, the reading speed with `tools/bench.py`.

## IQ2_XXS on a second PC

`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS` (26.2 GiB) with version 0.6.2: Radeon RX 7900 XTX, Ryzen 9 9950X3D (16 cores, AVX-512), 96 GB of RAM, Windows 11. Beside it the MXFP4 file on the same PC.

| | IQ2_XXS | MXFP4 |
| --- | ---: | ---: |
| Experts in VRAM at the start | 8,474 of 14,336 | about 4,000 of 14,336 |
| Page-locked RAM for the experts | 27.2 GiB | 46.2 GiB |
| Weights in VRAM besides the experts | 2.53 GiB | 4.64 GiB |
| Reads 8,192 tokens (`bench`, mean of 4) | 4,615 tok/s | 5,025 tok/s |
| Writes, four chats (`tune`, mean of 4 and of 10 rounds) | 183.2 tok/s | 168.0 tok/s |
| Experts found in VRAM while writing | 94 to 95% | 79 to 82% |

`check` passes (2 to 8 tokens per pass identical to the last bit), `same` is 120 of 120 identical for all six prompts, and all 49 checks of `tools/server_test.py` pass. How far its answers are from the original model was not measured.

## Files

- `iq3_s/`, `unsloth/`: `tools/bench.py`
- `raw/`: distances and the script that made them, the two texts, the server test
