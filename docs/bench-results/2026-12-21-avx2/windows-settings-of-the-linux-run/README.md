# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 41 s of requests), not recorded, AMD64 Family 26 Model 68 Stepping 0, AuthenticAMD, Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4839 of 14336 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 46 | 325.3 (282.2-368.3) | 164.9 (162.5-167.2) | 0.17 (0.14-0.20) | 0 | 2 |
| prompt-4k | 4098 | 3893.5 (3870.8-3916.3) | 147.2 (147.0-147.3) | 1.07 (1.06-1.08) | 0 | 2 |
| prompt-16k | 16362 | 3875.0 (3870.2-3879.7) | 144.6 (143.7-145.6) | 4.24 (4.23-4.25) | 1 | 2 |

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
