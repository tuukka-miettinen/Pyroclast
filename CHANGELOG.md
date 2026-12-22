# Changelog

Speeds are from an RX 7900 XTX with a Ryzen 9 9950X3D. All numbers: [from version to version](docs/benchmarks/versions.md).

## Unreleased

- `--model muse-int4` starts the INT4 files of Muse Glimmer from `models\Muse-Glimmer-1.5-30B-INT4`, also in `pyroclast.ps1`.

## 0.4.2 - 2026-12-22

By [noctrex](https://github.com/noctrex) (#36, asked for in #35).

**New**
- The official INT4 (Q4_K) files of Muse Glimmer 1.5 30B load, with their draft model and picture reader. Compared with the Unbound file they read about 5% faster
  and write 23% faster on average (one of three texts was slower), and a 24 GB card has room for chats of 378,880 tokens instead of 121,856.
  With a card limited to 20 GB there is room for about 56,000. [How to get them](docs/MODELS.md#the-int4-files) · [measurements](docs/bench-results/2026-12-22-muse-int4/README.md).
- The server test (`tools/server_test.py`) knows Muse Glimmer.

Muse Glimmer Unbound writes the same texts at the same speed as with 0.4.1, and the kernels for NemoChonk and Qwen4 are the same. The benchmarks were therefore not repeated.

## 0.4.1 - 2026-12-22

Both by [D4rkTT](https://github.com/D4rkTT) (#33).

**Faster**
- Linux: a word table that stays on the SSD is read faster. 128 threads take the rows of a request in long strides instead of side by side, a row across
  two pages is two reads, and the drive is kept from resting (a row a second, one every 0.5 ms while an answer is written, 65,536 rows while the model
  loads). On one Linux PC with an RX 7900 XTX, a Ryzen 9 7950X3D, 32 GB of RAM and a Crucial T500 the drive gives 610,000 to 640,000 rows per second where
  it gave 140,000 to 310,000; measured before 0.3.0, the first prompt of 4,096 tokens after the start took 0.71 to 0.73 s instead of 0.94 to 1.06, one of
  40,000 tokens 6.4 to 6.8 s instead of 6.7 to 7.4. Writing is as fast as before, and nothing changes on Windows. `rows::tests::drive` measures a drive.
  [Measurements](docs/bench-results/2026-12-22-iquants-on-main/README.md#the-table-on-the-ssd).

**New**
- Qwen4 files with experts in i-quants (GSQ-RCO) load: the experts in IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another in every block, the large
  projections in Q4_K, Q5_K, Q6_K or IQ4_XS, the words in 16 bits, the draft head inside. Every expert takes 3.625 bits per weight in memory, and nothing is
  rounded but the experts of the draft head. Their word table for the layers (10.7 GiB in 4 bits, or 38.1 GiB in 16) stays on the SSD like any other.
  On the same Linux PC, 40,000 tokens are read at 6,400 to 6,500 per second, and 133 are written per second without guesses, 190 to
  290 with them. The kernels of the other files are the same; `iq-test` checks the new ones.
  On Windows one file was tried (IQ3_XXS): it works, but on an RX 7900 XTX it is not faster than `UD-Q3_K_XL` and less close to the 8-bit file
  ([comparison](docs/bench-results/2026-12-22-iquants-windows/README.md)).
  [More](docs/MODELS.md#qwen4-files-with-experts-in-i-quants-gsq-rco) · [measurements](docs/bench-results/2026-12-22-iquants-on-main/README.md).

The other files give the same texts at the same speed as with 0.4.0. Their benchmarks were therefore not repeated.

## 0.4.0 - 2026-12-22

**New**
- Qwen4 in 3 bits (`UD-Q3_K_XL`, 28.8 GiB), with `--model qwen4-3bit`. It is meant for smaller cards: with 12 and 16 GB it writes 31 and 14% faster than the 4-bit file and
  has room for two to three times longer chats, tried by limiting a bigger PC. With 24 GB it is hardly faster. It is a little less exact than the 4-bit file.
  Against Avalon with the same file, it writes 1.74 times as fast and reads 1.10 to 1.93 times as fast.
  [Speed and quality](docs/bench-results/2026-12-22-qwen4-3bit/README.md).

Nothing changes for the other files: the graphics card runs the same instructions for them as in 0.3.0. Their benchmarks were therefore not repeated.

## 0.3.0 - 2026-12-22

**Faster**
- Qwen4 no longer slows down with long prompts on RDNA 3 and 4: the 8-bit file reads 130,000 tokens at 6,967 instead of 5,954 tokens per second (+17%), as fast as
  32,768 tokens. Those are read 5% faster than before, 6% with the 4-bit file. [Why it slowed down](docs/bench-results/2026-12-22-long-prompts/README.md).
- NemoChonk reads long prompts 12% faster: 32,768 tokens at 5,253 instead of 4,697 tokens per second, 130,000 tokens at 4,940 instead of 4,412.
- Pictures are read faster: one of 1400 x 1000 pixels takes NemoChonk 2.0 instead of 4.0 seconds, Qwen4 0.75 instead of 1.2 and Muse Glimmer 1.8 instead of 2.2.

The answers stay the same: identical test texts with all three models on an RX 7900 XTX, and identical results of the picture readers. Writing speed has not changed.

**New**
- `search-test` checks the faster search of Qwen4, and `PYROCLAST_STAMPS=1` with `bench` shows how long the graphics card spends in each step.

**Known**
- The RDNA 4 code, tried on an RX 7900 XTX, writes other texts than the RDNA 3 code. That was already so in 0.2.2. The difference is as small as rounding makes it, but
  its cause has not been found.

## 0.2.2 - 2026-12-22

**Faster**
- Qwen4 writes 18 to 30% faster in fresh chats on cards with 12 to 20 GB when RAM is short: experts move to the card in several batches at once, and the card calculates some of those
  that are only in RAM itself, instead of waiting for the processor. Nothing changes where most experts fit on the card. `--belt` decides otherwise, `share-test` checks it.
  Tried by limiting a bigger PC: [measurements](docs/bench-results/2026-12-22-table-on-ssd/README.md).
- Qwen4 writes 3 to 5% faster, in 4 and in 8 bits: the gates of its mixers read their weights first and are split into smaller pieces. The text stays
  the same.
- NemoChonk writes up to 1% faster: the routed experts start while the block's attention or recurrence is still at work. The text stays the same.
- NemoChonk without thoughts (`reasoning_effort: none`) no longer reads thousands of tokens again for a follow-up question, only the last answer and the
  question: 0.13 to 0.23 s to the first token instead of 0.4 to 2.7 s. What the model reads is the same as before.
- Pyroclast times the processor at the start and gives a slower one less to do while a prompt is read. On an RX 7900 XTX that runs the RDNA 2 code with 16 GB,
  limited to 8 cores with AVX2, NemoChonk reads 2,000 to 4,000 tokens in about a fifth less time, with 4 cores in half the time. Nothing changes with a Ryzen 9
  9950X3D, or if `--prefill-cpu-cost` is set. [Measurements](docs/bench-results/2026-12-22-processor-timing/README.md).
- `--prefill-cpu-cost` and `--prefill-cpu-cost-1k` shift work from the processor to the graphics card while prompts are read, for PCs with a slower processor.
  By tuukka-miettinen (#20).
- The header of a model file is read past the Windows file cache. As long as the cache had something of the file, Windows did all other reads of it one by one.

**New**
- New model: Muse Glimmer 1.5 30B (Q4_K_M), with its DFlash2 draft model, tools, JSON, thinking and pictures. It needs a card with 24 GB. Start it with
  `--model muse`. [Benchmarks](docs/benchmarks/muse.md).
- Qwen4 for PCs with 32 GB of RAM: if RAM is short, its word table for the layers (10.7 GiB in the 4-bit file, 20.3 in the 8-bit one) stays on the SSD, and only the
  rows a token needs are read. With 25 GiB of RAM free, the 4-bit file
  now starts with a card of 12, 16 or 20 GB, where it did not before. The text is the same, and nothing changes with enough RAM. `--table` decides otherwise, `table-test` checks it. Tried by
  limiting a bigger PC: [measurements](docs/bench-results/2026-12-22-table-on-ssd/README.md). Asked for by tanzim-vibecoder (#29).
- RX 6000 cards (RDNA 2) are supported experimentally, with ordinary instructions in place of the matrix units they lack. The code for RDNA 3 and 4 is the same as before.
- First report from a real RX 6000 card: an RX 6800 XT with a Ryzen 7 5800X3D runs NemoChonk and 4-bit Qwen4. With the processor timed, it reads NemoChonk prompts at 1,574
  instead of 903 tokens per second. By maxrightgame (#26).
- A [live display](docs/USAGE.md#live-display) for Windows: a window with the speed, what limits it right now, the PC's load and temperatures, and what fills the graphics memory.
- Qwen4: `--ple FILE` takes the word table for the layers from a file of its own, for model files that come without one, or in place of the model's.
  Besides the model's own format it can be Q8_0 or BF16, and it can stay on the SSD like any other. [More](docs/MODELS.md#a-word-table-from-another-file). By noctrex (#28).
- Qwen4 files with NVFP4 experts, as they are made for the Ember engine (experts in NVFP4, the word table for the layers in FP8, everything else in
  Q8_0), are loaded: `--model` takes the file. With 32 GB of RAM most of their experts live in graphics memory alone. Tried with one finetune on
  one Linux PC with an RX 7900 XTX, not on Windows: [numbers](docs/bench-results/2026-12-22-nvfp4-kv-on-main/README.md). `nv-test` checks their kernels. By D4rkTT (#22).
- Qwen4: `--kv int8`, `--kv nvfp4` and `--kv q4_0` keep the context's keys and values in 8 or 4 bits instead of 16, so 1.7 or 2.6 times as many
  tokens fit on the card. This is not exact, and the first setting that gives up precision: only when asked for, and said at the start. With
  `int8` prompts are read as fast as before, in 4 bits 2 to 7% slower. `kv-test` and `attn-test --kv` check the kernels. By D4rkTT (#22).
- NemoChonk loads the official MXFP4 file from ggml-org, with the draft head that is built into it. Its 16-bit weights outside the experts are turned into
  Q8_0 while loading, the format they have in the MXFP4_MOE file; the experts stay as they are. By kpolo528491 (#14).
- NemoChonk loads Unsloth's UD-Q4_K_XL file: its eight small F32 matrices are turned into Q8_0, as they are in the MXFP4_MOE file. By noctrex (#12).
- `--bind` opens the server to the network, if you want that. `/status` and `/metrics` for dashboards. By kpolo528491 (#21).
- `--tailscale on` finds the name under which `tailscale serve` passes requests on. By tuukka-miettinen (#17).
- Proxies on this PC that pass on the address their client called are served; `--hosts` allows names as well. Web pages are still refused. After an idea
  by Tony Dwire (#6).
- `/health` answers with code 503 while the model loads, so llama-swap waits for it. The body still names engine and model. By noctrex (#10).
- The `timings` of an answer say how many tokens were guessed and how many of them were right (`draft_n`, `draft_n_accepted`), as llama.cpp does. By
  noctrex (#8).
- New page: [how exactly Pyroclast, Avalon and Strata calculate](docs/QUALITY.md), measured with Qwen4 against a full-precision reference.
- The start page is much shorter. The details have pages of their own in `docs`.

**Fixed**
- `--model` with a folder no longer takes a draft model (`mtp-*`, `dflash-*`) or a picture reader (`mmproj`) in it for a part of the model. With Muse Glimmer's folder,
  Pyroclast did not start.
- NemoChonk could read prompts wrongly when built with another compiler than ROCm 10.2's, such as LLVM 21: in the last, incomplete group of 16 earlier
  tokens. `tiles-test` finds it. Builds with ROCm 10.2 were not affected. By tuukka-miettinen (#15).
- Linux: HIP events are no longer recorded again while they are pending (#19), and `PYROCLAST_HUGEPAGES=1` asks for large memory pages, which shortens the
  start (#18). Runs with NemoChonk and Qwen4 on a Ryzen 7 5700X (#16). By tuukka-miettinen.
- Linux with several graphics cards: the memory that other programs use is that of the card Pyroclast runs on, not of the busiest one. By iojeda (#30).
- If a wrong calculation leaves no usable score for any token, the server says so in its log instead of stopping. By iojeda (#31).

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
