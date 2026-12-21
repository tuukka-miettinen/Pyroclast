# AVX2 instead of AVX-512, 2026-12-21

What does Pyroclast lose on a processor without AVX-512? Measured by switching AVX-512 off (`--simd avx2`) on the same PC:
RX 7900 XTX 24 GB (power limit lowered), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
An older processor also has slower cores and slower RAM, and loses more than this: see [the last part](#a-processor-without-avx-512).

`pyroclast bench --pp 16000 --tg 300 --rounds 3`, always the same text, one run each, medians of three rounds, tokens per second:

| Model | | AVX-512, 16 cores | AVX2, 16 cores | AVX2, 8 cores (`--threads 8`) |
| --- | --- | ---: | ---: | ---: |
| NemoChonk Nano 95B | reading | 3,903 | 3,897 | 3,588 |
| | writing | 183 | 182 | 181 |
| Qwen4 35B-A3B, 8-bit | reading | 6,592 | 6,595 | 6,589 |
| | writing | 201 | 206 | 189 |
| Qwen4 35B-A3B, 4-bit | reading | 6,979 | 6,929 | 6,976 |
| | writing | 283 | 284 | 283 |

Single rounds of writing differ by 10 to 20%, so small differences in that row mean nothing.

Why so little: when writing, the processor mostly waits for RAM, and when reading, the graphics card does most of the work.

## Same results

The logits of 600 positions after a prompt of 2,478 tokens are the same to the last bit with both, for all three model files, and the
same as those of the version before (`dc9d766`), which had AVX-512 only. `check`, `same` and `tools/server_test.py` pass with AVX2.

## The experts' maths alone

`cargo test --release speed -- --ignored --nocapture`: made-up experts in RAM, 16 cores, microseconds per expert, typical of several runs:

| | One token at a time, AVX-512 / AVX2 | 32 tokens at once, AVX-512 / AVX2 |
| --- | ---: | ---: |
| NemoChonk | 30 / 30 | 97 / 175 (AVX-512 before: 200) |
| Qwen4, 8-bit | 46 / 48 | 83 / 126 |
| Qwen4, 4-bit | 30 / 32 | 90 / 133 |

## A processor without AVX-512

[tanc](https://github.com/tanc) ran the version with the Linux port (`34538c2`) on a Ryzen 9 5950X with an RX 7900 XTX and 128 GB of RAM, on Linux with ROCm 10.2,
and [reported the numbers](https://github.com/AlienTekOrigin/Pyroclast/pull/4). The same benchmark on the PC above, on Windows with AVX2: [raw results](windows-settings-of-the-linux-run/README.md).
Both: NemoChonk, `serve --reserve 4 --swaps 32 --guess 1`, `tools/bench.py --rounds 2`, tokens per second:

| | | Ryzen 9 5950X, Linux | Ryzen 9 9950X3D, Windows, AVX2 | |
| --- | --- | ---: | ---: | ---: |
| 4K prompt | reading | 3,057 | 3,894 | 79% |
| | writing | 112.0 | 147.2 | 76% |
| 16K prompt | reading | 3,589 | 3,875 | 93% |
| | writing | 109.7 | 144.6 | 76% |
| Short prompt | writing | 126.5 | 164.9 | 77% |

Processor, RAM, system and driver all differ, so the difference is not the processor's alone.
