# AGENTS.md

Pyroclast: a from-scratch inference engine in Rust (no crates) with HIP C++ kernels, written for three
models, NemoChonk Nano 95B A7B (MXFP4_MOE), Qwen4 35B-A3B (UD-Q8_K_XL and UD-Q4_K_XL) and Muse Glimmer 1.5 30B (Q4_K_M), on one Radeon with RDNA 3 or RDNA 4. Developed and tested on one PC with Windows;
the Linux version (docs/LINUX-PORT.md) was tested by its author only, on one PC. Every other number comes from this PC:
Radeon RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM.
See [README.md](README.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

Layout:

- `src/main.rs` commands: `serve`, `chat`, `bench`, `logits`, `check`, `same`, `tune`, `profile`,
  `tokens`, `see`, `probe`, `prompt`, `gdn-test`, `attn-test`, `tiles-test`, `nv-test`, `kv-test`
- `src/engine.rs` the engine (prefill/decode, expert cache, draft guessing), shared by NemoChonk and Qwen4: it is included by
  `src/nemochonk/mod.rs` and `src/qwen4/mod.rs`. Each of these folders holds what is the model's own: `model.rs` shapes and weight
  loading, `graph.rs` what a pass launches on the GPU, `experts.rs` the experts on the CPU, their maths
  twice: `avx512.rs` and `avx2.rs`, chosen at the start (`src/cpu.rs`)
- `src/muse/` Muse Glimmer: a dense model that lies in VRAM as a whole, so it has an engine of its own (`engine.rs`), its draft model
  (`draft.rs`), chat layout (`chat.rs`) and picture reader (`eyes.rs`). Kernels: `kernels/muse.cpp`, `kernels/museeyes.h`
- `src/qwen4/nv.rs` Qwen4 files with NVFP4 experts (made for the Ember engine: experts NVFP4, word table FP8, the rest Q8_0). Their word
  table takes 19.6 GiB of RAM, so with 32 GB most of their experts live in VRAM alone (`src/store.rs`): they are loaded like any others.
  `src/qwen4/kvq.rs` keys and values of the context in 8 or 4 bits (`--kv int8|nvfp4|q4_0`), the same rounding as the kernels, and its tests
- `src/run.rs` what commands and the server need from either engine; `src/cpu.rs` the thread pool; `src/mem.rs` VRAM and page-locked RAM
- `src/server.rs` OpenAI-compatible HTTP server (`/v1/chat/completions`, `/health`, `/stats`, `/props`);
  `src/prompt.rs` chat layout and tool calls; `src/tok.rs` tokenizer; `src/json.rs` JSON
- `src/grammar.rs` answers that must be JSON (schema to byte rules); `src/picture.rs` pictures: opening, cutting up, the picture reader
- `kernels/nemochonk.cpp`, `kernels/qwen4.cpp` (sharing `gemv.h`, `gemm.h`, `tiles.h`, `sample.h`; compiled three times: 8-bit files, `-DK4`
  4-bit files, `-DNV4` NVFP4 files), `kernels/probe.cpp` HIP kernels, compiled by `build.rs` with the ROCm 10.2 in `..\rocm-10.2`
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
- `--kv int8|nvfp4|q4_0` is the one place where precision is given up, for 1.7 times the context (8 bits) or 2.6 times (4 bits): only when
  asked for, never the default, and said at the start. The kernels must write exactly what `kvq.rs` writes (`kv-test`) and read it as it is
  (`attn-test --kv`, also with `PYROCLAST_ATTN_OUTLIERS=1`).
- New kinds of files or of KV must leave the code of the others alone: compare the disassembly of all their kernels before and after
  (the f16 `a_val` and `p_attn_exact` are kept apart from their 4-bit twins for this reason, and int8 has kernels of its own:
  `p_int8`, `p_int8_sum` beside `p_flash`, `p_flash_sum`).
- NVFP4 files and the 8- and 4-bit KV were tested on one Linux PC only (RX 7900 XTX, Ryzen 9 7950X3D, 32 GB RAM, ROCm 10.1), with one model
  (a Qwen4 35B-A3B finetune), not on Windows: see `docs/bench-results/2026-12-22-nvfp4-kv-on-main`, and `2026-12-21-nvfp4-kv4` for what 8 and
  4 bits cost. There the longest chat depends on `--chunk`: smaller chunks leave more VRAM for the context.
- Only the RX 7900 XTX is tested. Never claim that another card works, or how fast it is, without a run on that card.
- RDNA 4 changes must not touch RDNA 3: compare the disassembly of the gfx1100 code object before and after.
  Test RDNA 4 code with `--features as-rdna4`: logits must be bit-identical to the normal build's.
- Windows limits page-locked RAM per program (76 GiB with 96 GB of RAM, about 46.5 with 64). Anything big that is only copied
  must also work unlocked (`Ferry`). To test: `docs/bench-results/2026-12-20-page-lock-limit/less-page-locking.patch`.
- On Linux an event must not be recorded again while it is pending: `record` waits for it there. Where the record only hands work over, use
  `hand_over`, and where the same event returns in every layer, a `Relay`, or the program stalls. `--features as-linux` does the same on Windows, for tests.
- `src/store.rs` knows where each expert is in RAM. With enough RAM every expert has its place. With less (`--ram GIB` imitates it) the experts in the
  slots `Cache::lone` have no copy there: only `swap_in` may change who lives in them (`Swap::Saving` copies the victim to RAM first), prompts never
  touch them. `PYROCLAST_SUMS=1` makes `bench`, `same` and `check` compare every expert's bytes with the file at the end; `PYROCLAST_LOCK=GIB`
  imitates a lower page-lock limit. The draft head's experts can fill every slot that may give way, so `idlest` takes them last.
- `same` prints a fingerprint of every text. To compare two builds give both `--text FILE`: the built-in sample is made of source files, so every
  change of the code changes the prompt. Speeds of `bench` depend on the text too; compare ms per pass, not tok/s.
- `draw` samples all tokens of a pass in one row of launches; `check` ends with `verify_sampler` (8 rows at once against one at a time).
- `avx512.rs` and `avx2.rs` must give the same results to the last bit (test `both_kinds_of_kernels_agree`): change both together.
  AVX-512 instructions belong nowhere else, or the program no longer starts on other processors. Speed of both:
  `cargo test --release speed -- --ignored --nocapture`.
- NemoChonk: an expert's second matrix lies column by column (`pack2` in `experts.rs`), because most of its inputs are exactly zero. RAM and VRAM hold the
  same bytes: a change of layout means `pack2`, `layer2`, `columns` in `nemochonk.cpp` and `MX4C` in `gemm.h` together.
- NemoChonk's prompts: linear attention, position scores and queries x keys run on the matrix units (`p_gdp_blocks`, `p_gdp_scan`,
  `p_idx_tiles`, `p_dot_tiles`). `tiles-test` compares them with f64 and with the kernels they replaced; `PYROCLAST_PROMPT=fp32`
  (the old ones) and `=exact` (f64, slow) do it on real text. Judge changes against `exact`, on text the model wrote itself.
- A matrix unit rounds its running sum 8 times per product: add long sums outside it (`d += mmul(a, b, zero)`), and look at the
  register spills in the `.co` notes afterwards: a spilling kernel is 4 times slower and still right.
- Decode passes with guesses are handed to the GPU in pieces (`hand_over`) while they are still being queued: `target` must be set before the
  first piece, or the GPU waits for answers nobody is working on. Experts that return after a prompt (`rebalance`) arrive while the
  answer is being written: whatever touches slots or the table calls `finish_swap` first.
- NemoChonk's `p_expert*` and `p_expert*_wide` must give the same bits (compare `logits` files of a prompt over 4,096 tokens).
- Before calling a change done: `cargo test --release`, `python tools/server_test.py` against a
  running server, and `tools\run.ps1 "same --at 5000" 150` with the server stopped.

## Versions

`version` in `Cargo.toml` is the only place the program takes it from (`--version`, the first line at the start, `/health`). Before 1.0 the second
number rises when something gets faster, new or different, the third for corrections. For a new version, in this order:

1. Raise `version` in `Cargo.toml`, build, run the checks (unit tests, `check`, `same`, `tools/server_test.py` with both models).
2. `python tools/version_bench.py --models DIR`: BetterBench `--quick` with all four model files, about 15 minutes, to `docs/bench-results/vX.Y.Z`.
   Same PC, same power limit, same settings as the version before, or say so on the page.
3. `python tools/readme_art.py` draws every chart with the newest version, compares it with the one before and fills in the tables in `docs`. Adapt the badge
   and the texts of `README.md` by hand. The start page stays short: details belong in `docs`, a new model is one more row (see `MODELS` in the script).
4. A section in `CHANGELOG.md`. A slowdown is named there like a gain.
5. After the merge, a tag `vX.Y.Z` on `main`.
