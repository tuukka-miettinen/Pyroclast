# Changelog

Speeds are from an RX 7900 XTX with a Ryzen 9 9950X3D. All numbers: [from version to version](docs/benchmarks/versions.md).

## Unreleased

- New model: Muse Glimmer 1.5 30B (Q4_K_M), with its DFlash2 draft model, tools, JSON, thinking and pictures. It needs a card with 24 GB. Start it with
  `--model muse`. [Benchmarks](docs/benchmarks/muse.md).
- NemoChonk could read prompts wrongly when built with another compiler than ROCm 10.2's, such as LLVM 21: in the last, incomplete group of 16 earlier
  tokens. `tiles-test` finds it. Builds with ROCm 10.2 were not affected. By tuukka-miettinen (#15).
- Linux: HIP events are no longer recorded again while they are pending (#19), and `PYROCLAST_HUGEPAGES=1` asks for large memory pages, which shortens the
  start (#18). Runs with NemoChonk and Qwen4 on a Ryzen 7 5700X (#16). By tuukka-miettinen.
- `--prefill-cpu-cost` and `--prefill-cpu-cost-1k` shift work from the processor to the graphics card while prompts are read, for PCs with a slower processor.
  By tuukka-miettinen (#20).
- `--bind` opens the server to the network, if you want that. `/status` and `/metrics` for dashboards. By kpolo528491 (#21).
- `--tailscale on` finds the name under which `tailscale serve` passes requests on. By tuukka-miettinen (#17).
- NemoChonk without thoughts (`reasoning_effort: none`) no longer reads thousands of tokens again for a follow-up question, only the last answer and the
  question: 0.13 to 0.23 s to the first token instead of 0.4 to 2.7 s. What the model reads is the same as before.
- New page: [how exactly Pyroclast, Avalon and Strata calculate](docs/QUALITY.md), measured with Qwen4 against a full-precision reference.
- The start page is much shorter. The details have pages of their own in `docs`.
- Qwen4 writes 3 to 5% faster, in 4 and in 8 bits: the gates of its mixers read their weights first and are split into smaller pieces. The text stays
  the same.
- NemoChonk writes up to 1% faster: the routed experts start while the block's attention or recurrence is still at work. The text stays the same.
- NemoChonk loads the official MXFP4 file from ggml-org, with the draft head that is built into it. Its 16-bit weights outside the experts are turned into
  Q8_0 while loading, the format they have in the MXFP4_MOE file; the experts stay as they are. By kpolo528491 (#14).
- NemoChonk loads Unsloth's UD-Q4_K_XL file: its eight small F32 matrices are turned into Q8_0, as they are in the MXFP4_MOE file. By noctrex (#12).
- The `timings` of an answer say how many tokens were guessed and how many of them were right (`draft_n`, `draft_n_accepted`), as llama.cpp does. By
  noctrex (#8).
- `/health` answers with code 503 while the model loads, so llama-swap waits for it. The body still names engine and model. By noctrex (#10).
- Proxies on this PC that pass on the address their client called are served; `--hosts` allows names as well. Web pages are still refused. After an idea
  by Tony Dwire (#6).
- Qwen4 files with NVFP4 experts, as they are made for the Ember engine (experts in NVFP4, the word table for the layers in FP8, everything else in
  Q8_0), are loaded: `--model` takes the file. With 32 GB of RAM most of their experts live in graphics memory alone. Tried with one finetune on
  one Linux PC with an RX 7900 XTX, not on Windows: [numbers](docs/bench-results/2026-12-22-nvfp4-kv-on-main/README.md). `nv-test` checks their kernels. By D4rkTT (#22).
- Qwen4: `--kv int8`, `--kv nvfp4` and `--kv q4_0` keep the context's keys and values in 8 or 4 bits instead of 16, so 1.7 or 2.6 times as many
  tokens fit on the card. This is not exact, and the first setting that gives up precision: only when asked for, and said at the start. With
  `int8` prompts are read as fast as before, in 4 bits 2 to 7% slower. `kv-test` and `attn-test --kv` check the kernels. By D4rkTT (#22).

## 0.2.0 - 2026-12-21

**Faster**
- NemoChonk reads prompts 16 to 25% faster: 4,011 to 4,791 instead of 3,452 to 3,855 tokens per second. More of its work now runs on the graphics
  card's matrix units.
- Qwen4 reads prompts of 8K tokens and more 2 to 5% faster.
- 8-bit Qwen4 fills the graphics card with the right experts sooner: the first chats after a start are written about 5% faster (`--swaps` is 32 there).

**New**
- PCs with little RAM: when RAM is short, experts that are in graphics memory are no longer kept in RAM as well. 4-bit Qwen4 runs with 32 GB of RAM and
  a 20 GB card (tried by blocking the rest of the test PC's RAM). `--ram` sets how much RAM to use.
- Picture readers (`mmproj`) in F16 work, not only those in BF16. A quantized one is reported at the start instead of failing at the first picture.
- `pyroclast --version`, and the version in `/health`.

**Fixed**
- The server could stop with "arena too small" when nearly all experts that may give way to a growing chat belonged to the draft head.

**Unchanged**
- Writing speed is the same within the usual variation (+2%, 0% and -1%), and so is reading 2K-token prompts with Qwen4 (-1%).
- Guessing ahead still leaves the text as it would have been without it.

## 0.1.0 - 2026-12-21

The first numbered version: NemoChonk Nano 95B and Qwen4 35B-A3B (4-bit and 8-bit) on RDNA 3 and, untested, RDNA 4; Windows and Linux; AVX-512 and AVX2;
pictures, tools, JSON schemas, thinking and penalties.
