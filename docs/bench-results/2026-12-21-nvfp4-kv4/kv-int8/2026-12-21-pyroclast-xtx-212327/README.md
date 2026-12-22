# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 44 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-NVFP4-Q8dense`. 10240 of 10240 experts in VRAM at start, context 344,064. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 55 | 201.1 (192.9-593.3) | 235.3 (222.7-235.6) | 0.29 (0.11-0.30) | 3 | 3 |
| prompt-4k | 5553 | 6535.2 (6366.7-6539.9) | 217.6 (210.0-227.6) | 0.86 (0.86-0.88) | 1 | 3 |
| prompt-16k | 22198 | 6300.2 (6296.1-6312.7) | 211.3 (207.6-216.2) | 3.54 (3.53-3.54) | 1 | 3 |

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
