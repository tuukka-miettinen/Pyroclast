# RX 6800 XT, the first real RDNA 2 card, 2026-12-22

Measured and reported by [maxrightgame in issue 26](https://github.com/AlienTekOrigin/Pyroclast/issues/26), which has the full output. Not measured by the author of Pyroclast.

PC: RX 6800 XT 16 GB (`gfx1030`), Ryzen 7 5800X3D (8 cores, AVX2), 96 GB RAM, Windows 10 22H2, ROCm 10.2, Pyroclast 0.2.0 (branch `rdna2`, `87ce53d`).

## Speed

`pyroclast bench`, tokens per second. 8,000 tokens in, 256 out: median of three rounds. 32,000 in, 200 out: one round.

| | Reading, 8K | Writing, 8K | Reading, 32K | Writing, 32K |
| --- | ---: | ---: | ---: | ---: |
| NemoChonk | 903 | 76.6 | 1,171 | 74.1 |
| Qwen4, 4-bit | 2,324 | 109.8 | 2,328 | 92.4 |

## Is that what the card should do?

Compared with an RX 7900 XTX running the RDNA 2 code of the same commit (`--features as-rdna2 --card 16 --threads 8 --simd avx2`, Ryzen 9 9950X3D), with the
same kind of text:

| | RX 6800 XT | RX 7900 XTX, limited | |
| --- | ---: | ---: | ---: |
| Graphics memory, best of `probe` | 458 GB/s | 816 GB/s | 56% |
| Matrix products, large test of `probe` | 14.1 T/s | 20.5 T/s | 69% |
| PCIe | 13.9 GB/s | 28.5 GB/s | 49% |
| Qwen4 4-bit, reading 8K | 2,324 | 3,396 | 68% |
| Qwen4 4-bit, writing | 109.8 | 163.9 | 67% |
| NemoChonk, writing | 76.6 | 124.9 | 61% |
| **NemoChonk, reading 8K** | **903** | **1,859** | **49%** |

All but the last fit the card. While NemoChonk read, the graphics card waited for the processor: 7.4 of 8.9 seconds. Pyroclast shared out the work as if the
processor were a Ryzen 9 9950X3D. The owner then tried higher values by hand, 8,000 tokens in and 256 out, three rounds each:

| `--prefill-cpu-cost` | Reading | Median | Writing | Median |
| ---: | ---: | ---: | ---: | ---: |
| 1 (default of 0.2.0) | 711 / 903 / 982 | 903 | 76.6 / 73.4 / 85.7 | 76.6 |
| 3 | 1,245 / 1,375 / 1,409 | 1,375 | 76.6 / 73.4 / 84.5 | 76.6 |
| 8 | 1,582 / 1,569 / 1,566 | **1,569** | 75.1 / 70.0 / 80.2 | 75.1 |

Pyroclast [now measures the processor at the start](../2026-12-22-processor-timing/README.md) instead. That version has not been tried on this PC yet.

## Checks

- `probe`: data order as assumed; the smallest f16 numbers are not cut to 0.
- `check --at 3000 --n 12`: same best token 12 of 12 with both models. Mean KL 0.000000 (NemoChonk) and 0.0103 (Qwen4 4-bit).
- The second number is not a sign of trouble. It depends much on the text and the position: the RX 7900 XTX gave 0.0104 with the RDNA 2 code and the same kind of text.
  At eight positions of that text the mean was 0.00039 with the RDNA 2 code and 0.00044 with the matrix units, same best token 96 of 96 with both.
- Not tried on this card: the server, pictures, `same`, 8-bit Qwen4. Muse Glimmer needs 24 GB.
