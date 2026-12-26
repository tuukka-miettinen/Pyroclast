# Pyroclast benchmark — 2026-12-21

Protocol `pyroclast-bench-v1` (complete run, 36 s of requests), AMD Radeon RX 7900 XTX, AMD Ryzen 7 5700X, Linux 7.0.0-48-generic. Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE`. 5485 of 14336 experts in VRAM at start, context 262,144. The benchmark ran once over loopback after a server restart and one warmup request, with the expert cache enabled, concurrency 1, temperature 0, seed 1 and a 512-token cap.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 116.2 (116.2-116.2) | 82.6 (82.6-82.6) | 0.41 (0.41-0.41) | 0 | 1 |
| prompt-4k | 4096 | 2971.6 (2971.6-2971.6) | 91.8 (91.8-91.8) | 1.41 (1.41-1.41) | 0 | 1 |
| prompt-16k | 16360 | 3700.9 (3700.9-3700.9) | 93.4 (93.4-93.4) | 4.46 (4.46-4.46) | 1 | 1 |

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

The server reports prompt reads `prompt_n/prompt_ms` (freshly read tokens only), decode `(predicted_n-1)/predicted_ms`. See [per-request timings](results.json) and [synthetic benchmark outputs](outputs.jsonl).

## Linux merge through `262af31`

The machine ran Ubuntu 26.04 with 92 GiB RAM, HIP 7.1, LLVM 21.1.8 and Rust 1.99.1.
The Ryzen 7 5700X used AVX2. The RX 7900 XTX had a 315 W power cap and a
0 mV voltage offset. This single round is a validation run with the default
Linux build. The 16K case hit the output limit.

With `PYROCLAST_HUGEPAGES=1` the server used these options.

```bash
tools/run-linux.sh serve --ctx 262144 --threads 8 --reserve 2 --chunk 16384 \
  --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32 \
  --port 8083,8082 --tailscale on
```

Run the benchmark from a second shell.

```bash
python3 tools/bench.py --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 7 5700X" --ram-gib 92 --rounds 1
```

## Verification

- `cargo test --release` passed 49 tests. The model vocabulary test passed
  separately. A `PYROCLAST_CHIPS=gfx1100` build with `--features pillow`
  also passed 49 tests.
- With the server stopped and the same engine options, `check --at 60,3000 --n 12`
  matched all 24 best tokens with `PYROCLAST_DIRECT_IO=1`. With default reads,
  `same --at 5000` matched 200 of 200 tokens for both control and speculative
  decoding at temperatures 0, 0.7 and 1.
- The synthetic `gdn-test` and `attn-test` passed. Qwen4 weights were unavailable
  for end-to-end testing. ROCm 7.1 continued to report `SharedSignalPool`
  warnings at standalone process exit.
- All 38 API tests in `tools/server_test.py` passed, including streamed reasoning, tool calls, image input and four concurrent clients.
