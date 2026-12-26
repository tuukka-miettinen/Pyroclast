# Pyroclast benchmark — 2026-12-26

Protocol `pyroclast-bench-v1` (complete run, 60 s of requests), not recorded, AMD Ryzen 7 5800X3D, Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL`. 4177 of 14336 experts in VRAM at start, context 765,952. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 46 | 174.0 (170.0-209.7) | 132.3 (117.7-136.9) | 0.28 (0.24-0.29) | 1 | 3 |
| prompt-4k | 4098 | 4384.3 (4335.6-4418.8) | 114.2 (109.7-117.9) | 0.97 (0.96-0.99) | 0 | 3 |
| prompt-16k | 16362 | 5062.7 (5036.3-5076.2) | 118.7 (112.6-119.2) | 3.30 (3.29-3.30) | 1 | 3 |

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
