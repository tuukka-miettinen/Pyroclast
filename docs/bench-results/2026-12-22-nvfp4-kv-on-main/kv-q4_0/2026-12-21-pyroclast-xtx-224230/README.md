# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 44 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-NVFP4-Q8dense`. 10240 of 10240 experts in VRAM at start, context 315,392. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 55 | 282.5 (254.0-591.4) | 221.3 (212.1-243.1) | 0.21 (0.10-0.23) | 3 | 3 |
| prompt-4k | 5553 | 6227.4 (6217.0-6266.1) | 230.8 (219.5-243.2) | 0.90 (0.90-0.90) | 1 | 3 |
| prompt-16k | 22198 | 6075.3 (6016.4-6088.1) | 211.9 (210.3-212.7) | 3.67 (3.66-3.70) | 1 | 3 |

Sanity checks: 8/12 (instruction 1/4, retrieval 3/4, tool_call 4/4).

- `sanity-I1`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I2`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I3`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I4`: pass
- `sanity-R1`: pass
- `sanity-R2`: pass
- `sanity-R3`: pass
- `sanity-R4`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-T1`: pass
- `sanity-T2`: pass
- `sanity-T3`: pass
- `sanity-T4`: pass

Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.
