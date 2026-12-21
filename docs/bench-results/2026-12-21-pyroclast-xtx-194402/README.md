# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 49 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 5 7600, Linux 7.3.8-300.fc45.x86_64. Model: `NemoChonk-Nano-95B-A7B-Preview-MXFP4`. 4842 of 14336 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 186.8 (158.0-215.7) | 123.4 (110.1-136.7) | 0.26 (0.22-0.30) | 1 | 2 |
| prompt-4k | 4096 | 2512.6 (2248.4-2776.8) | 113.6 (112.3-114.8) | 1.70 (1.53-1.87) | 0 | 2 |
| prompt-16k | 16360 | 4221.9 (4121.3-4322.6) | 109.0 (108.6-109.5) | 3.92 (3.83-4.02) | 1 | 2 |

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
