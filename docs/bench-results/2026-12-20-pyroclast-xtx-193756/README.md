# Pyroclast benchmark — 2026-12-20

Protocol `pyroclast-bench-v1` (complete run, 56 s of requests), Radeon RX 7900 XTX, AMD Ryzen 9 9950X3D, Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4839 of 14336 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 291.0 (282.1-357.7) | 176.0 (160.2-181.2) | 0.17 (0.14-0.19) | 0 | 3 |
| prompt-4k | 4096 | 3974.4 (3961.7-3990.3) | 149.9 (147.9-152.4) | 1.06 (1.05-1.06) | 0 | 3 |
| prompt-16k | 16360 | 3839.3 (3816.3-3906.5) | 145.4 (144.3-151.6) | 4.28 (4.22-4.33) | 2 | 3 |

Sanity checks: 12/12 (instruction 4/4, retrieval 4/4, tool_call 4/4).

- `sanity-I1`: pass
- `sanity-I2`: pass
- `sanity-I3`: pass
- `sanity-I4`: pass
- `sanity-R1`: pass
- `sanity-R2`: pass
- `sanity-R3`: pass
- `sanity-R4`: pass
- `sanity-T1`: pass
- `sanity-T2`: pass
- `sanity-T3`: pass
- `sanity-T4`: pass

Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.
