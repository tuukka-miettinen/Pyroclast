# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 41 s of requests), RX 7900 XTX, Ryzen 7 5700X (AVX2), Linux 7.0.0-48-generic. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 5485 of 14336 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 45 | 119.6 (119.6-119.6) | 74.4 (74.4-74.4) | 0.41 (0.41-0.41) | 1 | 1 |
| prompt-4k | 4097 | 2939.7 (2939.7-2939.7) | 83.4 (83.4-83.4) | 1.43 (1.43-1.43) | 0 | 1 |
| prompt-16k | 16361 | 3506.6 (3506.6-3506.6) | 84.7 (84.7-84.7) | 4.71 (4.71-4.71) | 1 | 1 |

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
