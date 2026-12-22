# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 45 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 9 7950X3D, Linux 7.0.0-48-generic. Model: `Qwen4-Dark-Frost-35B-NVFP4-Q8dense`. 10240 of 10240 experts in VRAM at start, context 524,288. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 55 | 256.6 (215.8-592.7) | 228.6 (222.8-231.4) | 0.23 (0.11-0.27) | 3 | 3 |
| prompt-4k | 5553 | 6254.8 (6238.6-6297.3) | 217.2 (212.5-220.6) | 0.90 (0.89-0.90) | 1 | 3 |
| prompt-16k | 22198 | 6016.0 (5765.6-6060.7) | 203.2 (202.7-215.2) | 3.70 (3.68-3.86) | 2 | 3 |

Sanity checks: 7/12 (instruction 1/4, retrieval 2/4, tool_call 4/4).

- `sanity-I1`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I2`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I3`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-I4`: pass
- `sanity-R1`: pass
- `sanity-R2`: pass
- `sanity-R3`: FAIL — expected 'EMBER-552', got '**EMBER-552**'
- `sanity-R4`: FAIL — answer is not one JSON value: Expecting value: line 1 column 1 (char 0)
- `sanity-T1`: pass
- `sanity-T2`: pass
- `sanity-T3`: pass
- `sanity-T4`: pass

Rates are the server's own: prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. Raw per-request records: `results.json`; answers: `outputs.jsonl`.
