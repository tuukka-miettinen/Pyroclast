# NemoChonk prefill tuning

Mainframe-ai, Linux, Ryzen 7 5700X (AVX2), RX 7900 XTX (24 GiB), 92 GiB RAM. Context 262144. Model NemoChonk Nano 95B MXFP4_MOE, Pyroclast upstream merge 48e1d33 with the experimental CPU cost option added.

The direct benchmark used 16,384-token source-code prompts, three rounds, no generation, no parked chats. Each round uses a different contiguous source-code segment. The original source text was kept fixed for the candidate builds (SHA-256 4630fcb9c6d5a65591e0b0f0bb52b764452eaef19cc7cee571bfad4730ad7b22).

| Configuration | Median prefill tok/s |
|---|---:|
| 4 GiB reserve, chunk 16384, 8 threads | 1055 |
| 2 GiB reserve | 1194 |
| Chunk 8192 | 887 |
| 16 threads | 1208 |
| 2 GiB reserve, 4x CPU cost | 2063 |
| 2 GiB reserve, 16x CPU cost | 2997 |
| 2 GiB reserve, 64x CPU cost | 3222 |

The selected settings use 8 threads, chunk 16384, reserve 2 GiB, and --prefill-cpu-cost 64. The multiplier adjusts the existing prefill CPU/GPU routing cost estimate. It does not change model weights or skip experts.

The standard API benchmark was run once against each freshly started server at context 262144. Both passes scored 12/12 sanity checks.

| Prompt | Baseline prefill tok/s | Selected prefill tok/s | Baseline decode tok/s | Selected decode tok/s |
|---|---:|---:|---:|---:|
| Short | 98 | 113 | 67 | 78 |
| 4K | 805 | 2283 | 75 | 83 |
| 16K | 1527 | 3269 | 77 | 81 |

The full server regression passed all 38 checks. The decode/prefill comparison matched all 24 best tokens, with worst KL 0.001300 at position 60 and 0.000013 at position 3000. The speculative decode comparison produced 200/200 matching tokens at each of three temperatures. See the raw logs and benchmark result folders beside this file.
