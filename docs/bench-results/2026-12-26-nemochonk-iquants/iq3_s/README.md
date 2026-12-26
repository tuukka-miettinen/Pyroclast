# Pyroclast benchmark — 2026-12-26

Protocol `pyroclast-bench-v1` (complete run, 58 s of requests), not recorded, AMD Ryzen 7 5800X3D, Windows 11. Model: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S`. 6113 of 14336 experts in VRAM at start, context 1,048,576. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 172.9 (162.8-237.8) | 132.2 (119.7-135.8) | 0.28 (0.20-0.29) | 0 | 3 |
| prompt-4k | 4096 | 4117.4 (4099.3-4124.9) | 120.7 (115.5-122.3) | 1.04 (1.04-1.04) | 0 | 3 |
| prompt-16k | 16360 | 4868.8 (4811.6-4879.5) | 111.3 (109.7-117.5) | 3.41 (3.40-3.45) | 1 | 3 |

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
