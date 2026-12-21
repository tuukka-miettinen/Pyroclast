# Prefill scheduling tuning, second round

Mainframe-ai, Linux, Ryzen 7 5700X (AVX2), RX 7900 XTX (24 GiB), 92 GiB RAM. NemoChonk Nano 95B MXFP4_MOE, 262,144-token context, 2 GiB VRAM reserve, 8 CPU threads, 16,384-token chunks. The compared source-code prompts are identical to the first tuning round.

| Configuration | Median 16K prefill tok/s |
|---|---:|
| Previous deployed build | 3,222 |
| 32 submission marker events | 3,286 |
| 24 staging parts | 3,563 |
| 24 staging parts, 32 marker events | 3,594 |
| CPU cost 256 | 3,267 |
| Distinct stage events, 12 staging parts, 32 marker events | 3,351 |
| Distinct stage events, 24 staging parts, 32 marker events | 3,597 |
| Distinct stage events, 24 staging parts, 32 marker events, CPU cost 256 | 3,589 |
| 32 staging parts, 32 marker events | 3,597 |
| 32 staging parts, 32 marker events, CPU cost 256 | 3,590 |
| Final build with staging reclaimed after prefill | 3,571 |

The selected configuration uses 32 staging parts, 32 rotating submission marker events, and the original CPU cost multiplier 64. Returning staging slots after prefill allows the decoder to reuse that VRAM for experts. The experimental distinct-stage-event implementation yielded little additional throughput and was removed from the selected build.

| Benchmark | Previous prefill tok/s | Final prefill tok/s |
|---|---:|---:|
| Standard API, short | 113 | 123 |
| Standard API, 4K | 2,283 | 2,910 |
| Standard API, 16K | 3,269 | 3,514 |
| Direct source code, 16K (median of 3) | 3,222 | 3,571 |
| Direct source code, 64K (1 round) | 2,961 | 3,284 |

The standard API benchmark used a single fresh server run per configuration. The final 16K generation hit the normal 512-token cap. Its prefill measurement is complete.

The 43 default release unit tests, all 38 API checks, and 12/12 standard benchmark sanity cases passed. The decode/prefill check matched all 24 best tokens, with worst KL 0.001300 at position 60 and 0.001115 at position 3000. The speculative decode check returned 200/200 matching tokens for each of three temperatures. See the accompanying logs and standard API result folder.
