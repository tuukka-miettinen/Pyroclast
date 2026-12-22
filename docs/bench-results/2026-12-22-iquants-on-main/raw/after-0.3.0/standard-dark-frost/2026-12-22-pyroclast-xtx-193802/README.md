# Pyroclast benchmark — 2026-12-22

Protocol `pyroclast-bench-v1` (complete run, 45 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-RCO-Imatrix-IQ3_XXS`. 10240 of 10240 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 55 | 196.7 (194.5-606.4) | 243.0 (228.0-249.9) | 0.29 (0.10-0.29) | 3 | 3 |
| prompt-4k | 5553 | 6451.0 (6442.0-6457.0) | 225.9 (220.3-227.0) | 0.87 (0.87-0.87) | 1 | 3 |
| prompt-16k | 22198 | 6411.3 (6390.7-6416.3) | 218.1 (213.0-221.6) | 3.48 (3.47-3.49) | 1 | 3 |

Sanity checks: 10/12 (instruction 3/4, retrieval 3/4, tool_call 4/4).

- `sanity-I1`: pass
- `sanity-I2`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I3`: pass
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
