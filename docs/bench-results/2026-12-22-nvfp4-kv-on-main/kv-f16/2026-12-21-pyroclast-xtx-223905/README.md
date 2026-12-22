# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 44 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-NVFP4-Q8dense`. 10240 of 10240 experts in VRAM at start, context 118,784. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 56 | 203.2 (197.5-598.3) | 228.7 (214.0-233.8) | 0.29 (0.11-0.30) | 3 | 3 |
| prompt-4k | 5554 | 6450.6 (6427.5-6479.2) | 229.4 (228.5-239.5) | 0.87 (0.87-0.88) | 0 | 3 |
| prompt-16k | 22199 | 6205.5 (6204.1-6302.6) | 220.5 (219.4-226.8) | 3.59 (3.54-3.59) | 3 | 3 |

Sanity checks: 9/12 (instruction 2/4, retrieval 3/4, tool_call 4/4).

- `sanity-I1`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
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
