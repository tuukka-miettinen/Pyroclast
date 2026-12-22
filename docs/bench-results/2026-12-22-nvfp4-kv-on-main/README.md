# Qwen4 files with NVFP4 experts and 8- or 4-bit keys and values, on main's expert store, 2026-12-22

The same PC, model and settings as in [2026-12-21-nvfp4-kv4](../2026-12-21-nvfp4-kv4/README.md), with newer code: that branch
(`0c1d02b`) merged with `main` (`0d20586`, version 0.2.0). The branch had a way of its own to live with little RAM. It is gone:
NVFP4 experts are now loaded like any others, and `src/store.rs` of `main` decides which of them have a place in RAM.

One PC, Linux only: RX 7900 XTX 24 GB, Ryzen 9 7950X3D, 32 GB RAM (30.5 GiB usable), Ubuntu 26.04 (Linux 7.0), ROCm 10.1.
Nothing of this was run on Windows or on another card. The PC's clock runs on UTC, hence `2026-12-21` in the names of the runs.

Model: `Dark-Frost-35B-NVFP4-Q8dense.gguf`, a Qwen4 35B-A3B finetune packed for the Ember engine, 39.1 GiB in one file:
experts in NVFP4, the word table for the layers in FP8, everything else in Q8_0, with its draft head (`mtp-*-Q8_0.gguf`) and picture
reader (`mmproj-*-F16.gguf`) beside it, reached through a link named `Qwen4-Dark-Frost-...`.

Settings: `--reserve 1` (the PC has no screen, nothing else uses the card), everything else as it comes unless a line says otherwise.
Every server and every command started fresh, one at a time.

## What changed against the earlier page

- **The answers did not.** Logits of the last 100 of 6,000 tokens ([the same tokens](../2026-12-21-nvfp4-kv4/raw/ids6000.txt)) are
  identical to the last bit between the build before the merge and the merged one, for `f16`, `int8`, `nvfp4` and `q4_0`, read as a
  prompt and token by token: [raw](raw/logits-before-and-after.txt). What 8 and 4 bits cost is therefore still what the
  [earlier page](../2026-12-21-nvfp4-kv4/README.md#what-8-and-4-bits-cost) says.
- **The longest chat did**, and it now depends on `--chunk`. The branch cut prompts into chunks of 8,192 tokens when RAM was short;
  `main` keeps its 16,384 as long as a chat of 65,536 tokens stays possible, and keeps 320 slots free for experts that come and go.
  With the default chunk the longest chat is shorter than before (122,880 instead of 188,416 tokens with `f16` and the draft head),
  with `--chunk 8192` or `4096` it is as long as before or longer: see the table below.
- **`--ram GIB` means what it means on `main`:** all the RAM Pyroclast may use, not the RAM for experts. Without it, what is free
  at the start counts.
- Experts that live in VRAM only can now leave it as well: they are copied to RAM first (`Swap::Saving`).

## Memory

| | |
| --- | --- |
| RAM, page-locked | 19.6 GiB, the word table for the layers |
| Experts that also have a place in RAM | 1,664 to 1,984, in 3.0 to 3.5 GiB |
| Experts that live in VRAM only | 8,256 to 8,832 |
| In VRAM at the start | all 10,240 experts, other weights 2.68 GiB, 2.78 with the draft head |
| Ready after | 15.2 to 15.7 s, 18.1 to 18.3 s with the draft head |

Experts without a place in RAM cannot simply make room, so the context gets what is left of VRAM after them, after 320 more slots
and after the work space of one chunk of a prompt. Longest chat as said at the start, with the draft head / with `--draft off`
([raw](raw/context.txt)):

| `--kv` | Per token and attention layer | `--chunk 16384` (as it comes) | `--chunk 8192` | `--chunk 4096` |
| --- | ---: | ---: | ---: | ---: |
| `f16` | 2,368 bytes | 122,880 / 151,552 | 163,840 / 196,608 | 188,416 / 225,280 |
| `int8` | 1,376 bytes | 204,800 / 253,952 | 286,720 / 344,064 | 327,680 / 376,832 |
| `nvfp4` | 896 bytes | 315,392 / 393,216 | 438,272 / 524,288 | 507,904 / 524,288 |
| `q4_0` | 896 bytes | 315,392 / 405,504 | 438,272 / 524,288 | 520,192 / 524,288 |

524,288 is the limit of `--ctx`. The numbers follow the RAM that happens to be free and move by a few percent from start to start:
other starts with the same settings said 118,784 (`f16`) and 212,992 (`int8`) with the draft head, and 155,648 (`f16`), 262,144 and
270,336 (`int8`), 405,504 (`nvfp4`) and 417,792 (`q4_0`) without it.

What smaller chunks cost: a prompt of 65,536 tokens, `f16`, `--draft off`, three rounds each ([raw](raw/chunk-speed.txt)):

| `--chunk` | Reading, tok/s | Against 16,384 | Longest chat at that start |
| --- | ---: | ---: | ---: |
| 16,384 | 6,179, 6,160, 6,137 | | 151,552 |
| 8,192 | 6,036, 6,028, 6,017 | 2% slower | 200,704 |
| 4,096 | 5,743, 5,732, 5,721 | 7% slower | 229,376 |

## Speed

`pyroclast bench --pp 8192 --tg 128 --rounds 3`, tokens per second, all three rounds:

| `--kv` | Reading, `--draft off` | Writing, `--draft off` | Reading, with draft head | Writing, with draft head |
| --- | --- | --- | --- | --- |
| `f16` | 6,663, 6,633, 6,632 | 262.8, 143.2, 147.6 | 6,624, 6,607, 6,597 | 336.1, 241.0, 267.4 |
| `int8` | 6,670, 6,633, 6,645 | 264.0, 137.6, 134.6 | 6,618, 6,610, 6,597 | 337.7, 240.0, 254.9 |
| `nvfp4` | 6,238, 6,213, 6,203 | 293.6, 161.6, 136.6 | 6,172, 6,182, 6,163 | 347.8, 259.2, 239.6 |
| `q4_0` | 6,335, 6,287, 6,266 | 262.8, 152.9, 136.0 | 6,297, 6,262, 6,237 | 335.3, 235.0, 234.1 |

Reading with `int8` is as fast as with `f16`; with `nvfp4` it is 6 to 7% slower and with `q4_0` 5%. Writing depends on the text
more than on the kind: the first round's 128 tokens are easy to guess in every run, and the rounds of one setting differ more than
the settings do. The attention of 64 tokens over 2,304 keys each takes 118 µs with `f16`, 124 with `int8`, 206 with `nvfp4` and
187 with `q4_0` (`attn-test`, one run each, [raw](raw/kernel-tests.txt)).

The standard benchmark (`tools/bench.py`, with the draft head, medians of three):

| `--kv` | Reading 5,554 tokens | Writing after them | Reading 22,199 tokens | Writing after them | Sanity checks | Run |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `f16` | 6,450.6 | 229.4 | 6,205.5 | 220.5 | 9 of 12 | [run](kv-f16/2026-12-21-pyroclast-xtx-223905/README.md) |
| `int8` | 6,517.6 | 234.4 | 6,354.8 | 217.9 | 8 of 12 | [run](kv-int8/2026-12-21-pyroclast-xtx-224014/README.md) |
| `nvfp4` | 6,149.9 | 232.3 | 5,967.3 | 217.2 | 8 of 12 | [run](kv-nvfp4/2026-12-21-pyroclast-xtx-224122/README.md) |
| `q4_0` | 6,227.4 | 230.8 | 6,075.3 | 211.9 | 8 of 12 | [run](kv-q4_0/2026-12-21-pyroclast-xtx-224230/README.md) |

Every missed sanity check is a right answer in a code fence: this finetune likes to wrap JSON in one, which the checks do not
accept. `f16` wrapped three of its answers, the others four.

One long prompt, `--draft off`, one round each, with `PYROCLAST_SUMS=1`. The text repeats itself, so what was written after it says
nothing about writing speed.

| `--kv` | `--chunk` | Prompt | Reading | Experts in VRAM afterwards | Experts at the end |
| --- | ---: | ---: | ---: | ---: | --- |
| `f16` | 16,384 | 140,000 tokens | 5,553 tok/s (25.2 s) | 99.9% | all 10,240 have the bytes of the file |
| `int8` | 8,192 | 280,000 tokens | 4,707 tok/s (59.5 s) | 99.8% | all 10,240 have the bytes of the file |

[f16](raw/long-f16.txt), [int8](raw/long-int8.txt). The output of all commands: [raw](raw).

## Checks

- `cargo test --release`: 56 pass, 3 are skipped as on `main`, with Pillow from a virtual environment (this PC's own Python has
  none, and `opens_a_bitmap` fails without it, before and after).
- `nv-test`, `kv-test` (the kernels write byte for byte what `src/qwen4/kvq.rs` writes), `attn-test --kv f16|int8|nvfp4|q4_0`: pass,
  also with a few elements ten times as large as the others (`PYROCLAST_ATTN_OUTLIERS=1`): [raw](raw/kernel-tests.txt).
- `check` for all four kinds: 2, 3 and 4 tokens per pass are identical to the last bit, the chosen blocks match a plain sort and
  `verify_sampler` agrees, also at 140,000 tokens (`f16`) and at 150,000 and 300,000 (`int8`, `--chunk 8192`). Decode against prompt at
  its seven positions: the same most likely token 12 of 12 times everywhere with `f16`; mean KL at most 0.011 with `int8` (at position 1,
  with 10 of 12, 12 of 12 elsewhere), 0.012 with `nvfp4` (11 of 12 at one position) and 0.026 with `q4_0` (11 of 12 at one position).
- `PYROCLAST_SUMS=1 tools/run.sh "same --at 5000 ..." 150`: 200 of 200 tokens identical with and without guessing at all three
  temperatures, with the draft head for `f16`, `int8`, `nvfp4` and `q4_0` and with `--draft off` for `f16` and `int8`; every run ends
  with all experts having the bytes of the file. The log of the first of these runs (`f16` with the draft head) was not kept.
- `tools/server_test.py`: 39 of 40 with `f16` and with `int8`. The one miss is `four requests at once, answers not mixed up`: this
  model answers `TOKEN-2-74` for `token-2-74`, also when it is asked alone.
- The code of the other files is untouched: for all ten chips, every kernel of `main` (`0d20586`) disassembles to the same
  instructions in the merged build: NemoChonk 169, Qwen4 in 8 and in 4 bits 133 each, `probe` 6, together 4,410 the same, none
  different, none gone. 740 are new: 37 in each Qwen4 object, and the objects for NVFP4 files.
- `--features as-rdna4`: `kv-test` and `attn-test` pass for all four kinds, and the logits of 60 positions after 5,940 tokens are
  identical to the normal build's to the last bit for all four kinds, decode and prompt, with
  `PYROCLAST_PROMPT_GDN=fp32 PYROCLAST_PROMPT_ATTN=fp32`.
- The Windows build was only type-checked (`cargo check --target x86_64-pc-windows-msvc`), never run.
