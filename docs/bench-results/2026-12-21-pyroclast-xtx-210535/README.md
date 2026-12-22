# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 76 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 5700X, Linux 7.0.0-48-generic. Model: `Qwen4-35B-A3B-UD-Q8_K_XL`. 5650 of 10240 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 55 | 104.9 (103.7-176.6) | 131.5 (92.7-131.8) | 0.56 (0.36-0.56) | 3 | 3 |
| prompt-4k | 5553 | 5393.4 (4783.8-5893.0) | 97.0 (96.9-97.3) | 1.07 (0.99-1.20) | 3 | 3 |
| prompt-16k | 22198 | 6313.6 (6312.3-6314.3) | 93.8 (85.4-95.3) | 3.56 (3.56-3.56) | 3 | 3 |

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

## Qwen4 8-bit on Ubuntu

This run used [`488b282`](https://github.com/tuukka-miettinen/Pyroclast/commit/488b282276cda456f3d1efeb8cfde005274c6b29), the same build as the
[NemoChonk run](../2026-12-21-pyroclast-xtx-203935/README.md).
The only change from upstream `5528b31` was in `kernels/nemochonk.cpp`.
All Qwen4 code and the benchmark workload match that upstream revision.

- Ryzen 7 5700X (8 physical cores, AVX2), RX 7900 XTX (gfx1100, 24 GiB), 92 GiB RAM visible to Linux.
- Ubuntu 26.04, HIP 7.1, LLVM 21.1.8 and Rust 1.99.1.
- GPU power limit 315 W, voltage offset −20 mV, automatic fan targets of 1,300 RPM and 85°C. Peak sampled hotspot during the benchmark was 90°C.
- [Unsloth Qwen4 35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/3260a77d6f04ad2a5b227b1915b6a1d148140fad), `UD-Q8_K_XL` with the separate `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` draft head placed alongside the model shards and `mmproj-BF16.gguf`. All files matched the SHA-256 digests at that revision.

### Reproduction

Follow the [model layout](../../../README.md#getting-started) and start one server.

```sh
PYROCLAST_CHIPS=gfx1100 cargo build --release
target/release/pyroclast serve --model qwen4 --ctx 262144 --reserve 2 --threads 8 --chunk 16384 --port 18083,18082
```

In a separate shell, run the standard workload.

```sh
python3 tools/bench.py --base http://127.0.0.1:18083 --gpu "AMD Radeon RX 7900 XTX" \
  --cpu "AMD Ryzen 7 5700X" --ram-gib 92 --rounds 3
```

For cooling, the runner paused eight seconds before requests whose first
message exceeded 30,000 characters, outside the timed interval. All nine
performance requests reported zero cached tokens. Medians include runs that
reached the 512-token cap.

The benchmark scored 8/12 on sanity checks. I1, I2, I3 and R4 wrapped JSON in Markdown fences. R4 also returned the numbers 124 and 875 instead of the strings `N-124` and `S-875`.

### Checks

- `check --at 60,3000 --n 12` matched all 24 top tokens.
- `same --at 5000` matched 200/200 tokens at each of temperatures 0, 0.7 and 1.
- Both standalone checks used the same model, context, reserve, threads and chunk size as the server and a [fixed source text](https://github.com/tuukka-miettinen/Pyroclast/blob/3037cac/docs/bench-results/short-prefill-20261221/README.md#settings-and-reproduction). HIP printed SharedSignalPool resource leak warnings at process exit.
- All 40 checks in `tools/server_test.py` passed on the alternate loopback ports. The runner added cooldowns between heavy requests and kept all assertions.
