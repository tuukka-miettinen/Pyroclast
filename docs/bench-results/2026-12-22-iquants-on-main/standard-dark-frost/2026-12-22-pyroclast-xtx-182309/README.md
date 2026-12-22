# Pyroclast benchmark — 2026-12-22

Protocol `pyroclast-bench-v1` (complete run, 46 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-RCO-Imatrix-IQ3_XXS`. 10240 of 10240 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 54 | 214.1 (207.1-596.7) | 236.3 (228.2-245.0) | 0.26 (0.10-0.27) | 3 | 3 |
| prompt-4k | 5552 | 6184.0 (6173.7-6190.2) | 225.1 (223.3-225.6) | 0.91 (0.91-0.91) | 3 | 3 |
| prompt-16k | 22197 | 6058.5 (6056.3-6062.3) | 222.7 (213.6-225.1) | 3.68 (3.67-3.68) | 3 | 3 |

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
