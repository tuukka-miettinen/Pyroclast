# Pyroclast benchmark — 2026-12-20

Protocol `pyroclast-bench-v1` (complete run, 73 s of requests), RX 7900 XTX, AMD Ryzen 7 5700X (AVX2), Linux 7.0.0-48-generic. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4714 of 14336 experts in VRAM at start, context 131,072. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 46 | 94.0 (94.0-94.0) | 59.5 (59.5-59.5) | 0.53 (0.53-0.53) | 0 | 1 |
| prompt-4k | 4098 | 902.5 (902.5-902.5) | 71.4 (71.4-71.4) | 4.58 (4.58-4.58) | 0 | 1 |
| prompt-16k | 16362 | 1436.7 (1436.7-1436.7) | 72.0 (72.0-72.0) | 11.45 (11.45-11.45) | 1 | 1 |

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
