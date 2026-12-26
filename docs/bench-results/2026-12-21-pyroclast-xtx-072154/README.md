# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 65 s of requests), RX 7900 XTX, AMD Ryzen 7 5700X (AVX2), Linux 7.0.0-48-generic. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 4678 of 14336 experts in VRAM at start, context 131,072. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 120.3 (120.3-120.3) | 82.0 (82.0-82.0) | 0.39 (0.39-0.39) | 0 | 1 |
| prompt-4k | 4096 | 933.3 (933.3-933.3) | 81.0 (81.0-81.0) | 4.43 (4.43-4.43) | 0 | 1 |
| prompt-16k | 16360 | 1500.9 (1500.9-1500.9) | 78.1 (78.1-78.1) | 10.95 (10.95-10.95) | 0 | 1 |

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
