# Linux AVX2 validation for Pyroclast 0.4.2

Merged upstream `f6508a6` into `bb3b293`. Tested NemoChonk Nano 95B A7B
MXFP4_MOE with its MTP head and vision projector on Linux, Ryzen 7 5700X,
96 GiB RAM and Radeon RX 7900 XTX 24 GiB. Rust 1.99.1, LLVM 21, ROCm 7.1,
`PYROCLAST_CHIPS=gfx1100`, `PYROCLAST_HUGEPAGES=1`, AVX2.

```sh
pyroclast serve --ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4 --prefill-flush-events 32 --prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on --port 18083,18082 --tailscale on
```

- Release unit tests passed (91 passed, 6 ignored). All six GGUF tests also passed with direct I/O enabled.
- GPU tests passed for tiles, KV, NVFP4, IQ and search at 16384 positions.
- `check` matched all 12 best tokens at both 60 and 3000 positions. Pass sizes 2 through 8 were bit-identical.
- `same --at 5000` matched 200 of 200 tokens with and without guessing at temperatures 0, 0.7 and 1.
- The server passed all 40 API checks on isolated ports, with pauses between heavy test groups for cooling.
- The [single-round benchmark](2026-12-22-pyroclast-xtx-231916/README.md) passed 12 of 12 sanity checks.

The first benchmark stopped at the 95 °C GPU hotspot guard. The completed run
used eight-second cooling pauses before performance cases and between groups
of sanity checks. No request or thermal limit was changed.

The ROCm runtime printed SharedSignalPool leak warnings when the standalone GPU
test processes exited, as on the previous build. This run did not test Windows,
other GPU architectures or live Qwen4 and Muse models.
