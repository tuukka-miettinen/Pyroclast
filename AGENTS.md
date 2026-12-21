# AGENTS.md

Pyroclast: a from-scratch inference engine in Rust (no crates) with HIP C++ kernels, written for two
models, NemoChonk Nano 95B A7B (MXFP4_MOE) and Qwen4 35B-A3B (UD-Q8_K_XL), on one Radeon with RDNA 3 or RDNA 4. Developed and tested on one PC with Windows;
the Linux version (docs/LINUX-PORT.md) was tested by its author only, on one PC. Every other number comes from this PC:
Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM.
See [README.md](README.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Layout:

- `src/main.rs` commands: `serve`, `chat`, `bench`, `logits`, `check`, `same`, `tune`, `profile`,
  `tokens`, `see`, `probe`, `prompt`, `gdn-test`, `attn-test`
- `src/engine.rs` the engine (prefill/decode, expert cache, draft guessing), shared by both models: it is included by
  `src/nemochonk/mod.rs` and `src/qwen4/mod.rs`. Each of these folders holds what is the model's own: `model.rs` shapes and weight
  loading, `graph.rs` what a pass launches on the GPU, `experts.rs` the experts on the CPU, their maths
  twice: `avx512.rs` and `avx2.rs`, chosen at the start (`src/cpu.rs`)
- `src/run.rs` what commands and the server need from either engine; `src/cpu.rs` the thread pool; `src/mem.rs` VRAM and page-locked RAM
- `src/server.rs` OpenAI-compatible HTTP server (`/v1/chat/completions`, `/health`, `/stats`, `/props`);
  `src/prompt.rs` chat layout and tool calls; `src/tok.rs` tokenizer; `src/json.rs` JSON
- `src/grammar.rs` answers that must be JSON (schema to byte rules); `src/picture.rs` pictures: opening, cutting up, the picture reader
- `kernels/nemochonk.cpp`, `kernels/qwen4.cpp` (sharing `gemv.h`, `gemm.h`, `sample.h`), `kernels/probe.cpp` HIP kernels, compiled by `build.rs` with the ROCm 10.2 in `..\rocm-10.2`
  (override with `PYROCLAST_ROCM`) once per chip: RDNA 3 (gfx1100 to 1103), 3.5 (gfx1150 to 1153), 4 (gfx1200, 1201).
  `src/hip.rs` picks the card and its code. What differs on RDNA 4 is behind `RDNA4` in `kernels/prelude.h`
- `tools/server_test.py` checks a running server from outside; `tools/bench.py` the standard benchmark

Rules of the road:

- Only one engine fits in VRAM/RAM. Never start a second Pyroclast (its `bench`/`check`/`same`/`profile`
  load the model too) while the server is up, and stop the server before running them.
- Every measured number needs its machine and settings. Run `python tools/bench.py` and keep the run
  under `docs/bench-results/`; never paste a number you did not measure.
- Speed must never come from lower precision, skipped experts or approximations: `check` (both paths
  agree) and `same` (guessing changes speed, not text) must keep passing after engine changes.
- Only the RX 7900 XTX is tested. Never claim that another card works, or how fast it is, without a run on that card.
- RDNA 4 changes must not touch RDNA 3: compare the disassembly of the gfx1100 code object before and after.
  Test RDNA 4 code with `--features as-rdna4`: logits must be bit-identical to the normal build's.
- Windows limits page-locked RAM per program (76 GiB with 96 GB of RAM, about 46.5 with 64). Anything big that is only copied
  must also work unlocked (`Ferry`). To test: `docs/bench-results/2026-12-20-page-lock-limit/less-page-locking.patch`.
- `avx512.rs` and `avx2.rs` must give the same results to the last bit (test `both_kinds_of_kernels_agree`): change both together.
  AVX-512 instructions belong nowhere else, or the program no longer starts on other processors. Speed of both:
  `cargo test --release speed -- --ignored --nocapture`.
- NemoChonk: an expert's second matrix lies column by column (`pack2` in `experts.rs`), because most of its inputs are exactly zero. RAM and VRAM hold the
  same bytes: a change of layout means `pack2`, `layer2`, `columns` in `nemochonk.cpp` and `MX4C` in `gemm.h` together.
- Before calling a change done: `cargo test --release`, `python tools/server_test.py` against a
  running server, and `tools\run.ps1 "same --at 5000" 150` with the server stopped.
