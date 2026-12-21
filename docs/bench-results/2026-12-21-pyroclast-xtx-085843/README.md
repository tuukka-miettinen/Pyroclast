# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 56 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 5950X, Linux 7.3.6-300.fc45.x86_64. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4762 of 14336 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 45 | 202.0 (149.3-254.8) | 120.6 (112.4-128.7) | 0.25 (0.19-0.32) | 1 | 2 |
| prompt-4k | 4097 | 2200.6 (2178.2-2223.0) | 111.4 (111.4-111.4) | 1.88 (1.86-1.90) | 0 | 2 |
| prompt-16k | 16361 | 3112.5 (3110.3-3114.7) | 108.7 (107.7-109.7) | 5.28 (5.27-5.28) | 1 | 2 |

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
