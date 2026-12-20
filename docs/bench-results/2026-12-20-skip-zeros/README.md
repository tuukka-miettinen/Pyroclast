# Reading less, waiting less, 2026-12-20

Two changes on `rdna3-rdna4`, compared with the version just before them (9137bda). Neither changes precision or leaves out
anything that counts.

**1. Columns that are multiplied by zero are no longer read.** Between an expert's two matrices sits a squared ReLU, and about 84%
of its results are exactly zero (measured while writing chats). The second matrix now lies column by column, so writing reads only
the other columns, from RAM and from VRAM. The processor's part of a pass fell from 5.5-5.8 to 3.9-4.1 ms.

**2. A larger staging ring while reading.** Experts that are not in VRAM came in through two buffers of 12. The third batch could
not start before the GPU had used the first, so the GPU and PCIe waited for each other. A prompt now borrows up to 12 buffers from
the idlest experts (one per 128 tokens) and gives them back afterwards.

PC: RX 7900 XTX 24 GB, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. Draft head on. "46.5 GiB" is the same PC with the
page-lock limit of a 64 GB PC, see [there](../2026-12-20-page-lock-limit/README.md). All in tok/s.

| | limit | before | after | |
| --- | ---: | ---: | ---: | ---: |
| writing, 4 chats, temperature 0.7 (2 runs each) | 76 GiB | 131.3, 132.5 | 154.8, 154.2 | +17% |
| the same (1 run each) | 46.5 GiB | 132.5 | 155.8 | +18% |
| reading 1,000 tokens (16 passages) | 76 GiB | 2,039 | 2,784 | +37% |
| the same (12 passages) | 46.5 GiB | 2,061 | 2,805 | +36% |
| reading 4,000 tokens (12 passages) | 76 GiB | 2,976 | 3,503 | +18% |
| reading 16,000 tokens (4 passages) | 76 GiB | 3,674 | 3,816 | +4% |
| the same | 46.5 GiB | 3,704 | 3,841 | +4% |

Writing after those prompts (250 tokens, temperature 0) was 7 to 16% faster. It varies with the text, because the two versions do
not always write the same words: the processor adds up in a different order, and sums of rounded numbers differ in the last digits.

Checks, all at both limits:

- Raw logits, 151 positions. Writing: mean KL 4e-10 against the version before, same best token 151 of 151. Reading with the GPU
  alone: bit-identical. Reading with the processor's share: mean KL 1.6e-3 against the version before; the distance to the exact
  (FP32) path is 1.9e-3, before it was 2.1e-3, so nothing got worse. Change 2 alters no bit of either.
- `same --at 5000`: 200/200 at temperatures 0, 0.7 and 1. `check --at 3000`: same best token 12/12. `server_test.py`: all passed.
- Unit test of the second layer against plain FP64 arithmetic. The `as-rdna4` build gives the same bits (change 1; change 2 has no GPU code).

Tried and dropped: the same for the shared expert (half of its values are not zero, and with several tokens per pass nearly every
column is needed by one of them) and for the dense layers (26% not zero, about 1% of a pass); the first matrix in tiles (no
difference); more than 12 buffers (no difference). Not tested: a PC that really has 64 GB, and a real RDNA 4 card.