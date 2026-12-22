# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 77 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 5700X, Linux 7.0.0-48-generic. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 5485 of 14336 experts in VRAM at start, context 262,144. Server already warm (expert cache enabled); loopback, concurrency 1, greedy (temperature 0), seeds 1-3, 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 128.7 (126.2-147.2) | 117.3 (82.1-118.6) | 0.37 (0.33-0.37) | 3 | 3 |
| prompt-4k | 4096 | 2156.8 (2011.9-2244.0) | 100.0 (98.0-103.1) | 1.93 (1.86-2.06) | 1 | 3 |
| prompt-16k | 16360 | 3896.9 (3756.4-3901.9) | 94.4 (93.4-94.9) | 4.24 (4.23-4.39) | 1 | 3 |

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

## Ryzen 7 5700X on Ubuntu

This run used [`488b282`](https://github.com/tuukka-miettinen/Pyroclast/commit/488b282276cda456f3d1efeb8cfde005274c6b29),
upstream `5528b31` with the partial attention tile fix only. On this machine
the first-positions case in `tiles-test` failed before that fix and passed
afterwards. The CPU cost model, HIP event handling and memory policy here
are upstream defaults.

- Ryzen 7 5700X (8 physical cores, AVX2), RX 7900 XTX (gfx1100, 24 GiB), 92 GiB RAM visible to Linux.
- Ubuntu 26.04, HIP 7.1, LLVM 21.1.8 and Rust 1.99.1.
- GPU power limit 315 W, voltage offset −20 mV, automatic fan targets of 1,300 RPM and 85°C. Peak sampled hotspot 89°C.

### Reproduction

Run the following release build with the MXFP4_MOE model and its MTP head.

```sh
PYROCLAST_CHIPS=gfx1100 cargo build --release
target/release/pyroclast serve --ctx 262144 --reserve 2 --threads 8 --chunk 16384
```

The measured server also allowed the local proxy name via `--hosts`.
The benchmark used loopback. In a separate shell, run the standard workload.

```sh
python3 tools/bench.py --gpu "AMD Radeon RX 7900 XTX" \
  --cpu "AMD Ryzen 7 5700X" --ram-gib 92 --rounds 3
```

For cooling, the runner paused eight seconds before each request whose
first message exceeded 30,000 characters. These pauses were outside the
timed interval. The table reports medians and ranges including capped runs.
All three short runs and one run at each longer size reached 512 output tokens.
Different model versions, clocks and server flags affect these rates.

### Checks

- `PYROCLAST_CHIPS=gfx1100,gfx1101 cargo test --release` passed 49 tests, with 3 ignored. The GPU selection test uses two target IDs.
- `check --at 60,3000 --n 12` matched all 24 top tokens.
- `same --at 5000` matched 200/200 tokens at each of temperatures 0, 0.7 and 1.
- Both standalone checks used the server's context, reserve, thread and chunk settings and a [fixed source text](https://github.com/tuukka-miettinen/Pyroclast/blob/3037cac/docs/bench-results/short-prefill-20261221/README.md#settings-and-reproduction). HIP printed SharedSignalPool warnings at process exit.
- All 40 checks in `tools/server_test.py` passed. The runner added cooldowns between heavy requests and kept all assertions.
