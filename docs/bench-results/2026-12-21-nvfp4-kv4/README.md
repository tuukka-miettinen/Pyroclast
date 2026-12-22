# A Qwen4 file with NVFP4 experts in 32 GB of RAM, and the context's keys and values in 8 or 4 bits, 2026-12-21

**Newer:** [2026-12-22-nvfp4-kv-on-main](../2026-12-22-nvfp4-kv-on-main/README.md) has the numbers of this code merged with `main`,
whose expert store took the place of the one described here. Memory, the longest chat and `--ram` are different there;
the logits are the same to the last bit, so [what 8 and 4 bits cost](#what-8-and-4-bits-cost) holds as it stands.

One PC, Linux only: RX 7900 XTX 24 GB, Ryzen 9 7950X3D, 32 GB RAM (30.5 GiB usable), Ubuntu 26.04 (Linux 7.0), ROCm 10.1.
Nothing of this was run on Windows or on another card.

Model: `Dark-Frost-35B-NVFP4-Q8dense.gguf`, a Qwen4 35B-A3B finetune packed for the Ember engine, 39.1 GiB in one file:
experts in NVFP4, the word table for the layers in FP8, everything else in Q8_0. Its draft head (`mtp-*-Q8_0.gguf`) and picture
reader (`mmproj-*-F16.gguf`) lie beside it. The runs reached it through a link named `Qwen4-Dark-Frost-...`, hence that name in them.

Settings: `--reserve 1` (the PC has no screen, nothing else uses the card), everything else as it comes. Code: the working tree on
top of `262af31`. Every server and every command below started fresh, one at a time.

## Memory

| | |
| --- | --- |
| RAM, page-locked | 19.6 GiB, the word table for the layers |
| RAM for experts | what is free after that: 2.8 to 3.5 GiB, 1,700 to 2,100 experts (`--ram` sets it) |
| Experts read from the file straight into VRAM | 8,100 to 8,800, they stay there for good |
| In VRAM at the start | all 10,240 experts (16.9 GiB), other weights 2.68 GiB, 2.78 with the draft head |
| Ready after | 14.5 s, 17.6 s with the draft head |

Only experts that are also in RAM can leave VRAM when a chat grows long, so the longest chat depends on the RAM that was free at the start:

| `--kv` | Per token and attention layer | Per 4,096 tokens | Longest chat, as said at the start |
| --- | ---: | ---: | ---: |
| `f16` | 2,368 bytes | 92.5 MiB | 184,320 to 204,800 tokens |
| `int8` | 1,376 bytes | 53.8 MiB | 323,584 to 344,064 |
| `nvfp4` | 896 bytes | 35 MiB | 495,616 to 524,288 |
| `q4_0` | 896 bytes | 35 MiB | 503,808 to 524,288 |

524,288 is the limit of `--ctx`. In 4 bits, 896 bytes are 576 of keys and values and 320 of the keys that choose where to look, which stay f16;
in 8 bits, 1,376 bytes are 1,056 and the same 320.

## Speed

`pyroclast bench --pp 8192 --tg 128 --rounds 3`, medians of three rounds, tokens per second:

| `--kv` | Reading | Writing, no draft head (`--draft off`) | Reading, with draft head | Writing, with draft head |
| --- | ---: | ---: | ---: | ---: |
| `f16` | 6,629 | 134 | 6,603 | 242 |
| `int8` | 6,592 | 139 | 6,543 | 233 |
| `nvfp4` | 6,256 | 129 | 6,226 | 242 |
| `q4_0` | 6,355 | 138 | 6,328 | 254 |

Single rounds of writing differ by 10% and more (127 to 153 for one setting), so the writing columns show no difference.
Reading is 5.6% slower with `nvfp4` and 4.1% slower with `q4_0`: the keys and values are unpacked while they are read.
With `int8` it is as fast as with `f16`: run in turns without the draft head, `f16` read 6,613 and 6,612 tokens per second and `int8`
6,612 and 6,652 (medians of three rounds, [raw](raw/bench8k-turns.txt)). Its bytes go to the matrix units as they are, in kernels of their own:
the attention of 64 tokens over 2,304 keys each takes 118 µs with `f16`, 123 with `int8`, 205 with `nvfp4` and 186 with `q4_0`
(`attn-test`, medians of three runs, [raw](raw/attn-test-times.txt)).

One long prompt, `--draft off`, one round each. The text repeats itself, so what was written after it says nothing about writing speed.

| `--kv` | Prompt | Reading | Experts in VRAM afterwards |
| --- | ---: | ---: | ---: |
| `f16` | 180,000 tokens | 5,185 tok/s (34.7 s) | 99.7% |
| `int8` | 320,000 tokens | 4,484 tok/s (71.4 s) | 99.4% |
| `nvfp4` | 480,000 tokens | 3,728 tok/s (128.8 s) | 99.5% |
| `q4_0` | 480,000 tokens | 3,769 tok/s (127.3 s) | 99.5% |

The output of these commands: [raw](raw). The standard benchmark (`tools/bench.py`, with the draft head): [f16](kv-f16/2026-12-21-pyroclast-xtx-190355/README.md),
[int8](kv-int8/2026-12-21-pyroclast-xtx-212327/README.md), [nvfp4](kv-nvfp4/2026-12-21-pyroclast-xtx-190502/README.md), [q4_0](kv-q4_0/2026-12-21-pyroclast-xtx-190611/README.md).
Its sanity checks say 8, 8, 8 and 7 of 12. Every miss is a right answer in other clothes: this finetune likes to put JSON into
a code fence and to print a value in bold, which the checks do not accept. Which answers it dresses up differs between the runs.

## What 8 and 4 bits cost

Keys and values in 8 or 4 bits are not exact. Logits of the last 100 of 6,000 tokens (the start of this repository's `README.md` as it was
that day, the tokens are in [raw/ids6000.txt](raw/ids6000.txt)), against `--kv f16`:

| | Mean KL divergence | Worst | Same most likely token |
| --- | ---: | ---: | ---: |
| `int8`, read as a prompt | 0.00022 | 0.0062 | 99 of 100 |
| `int8`, token by token | 0.00028 | 0.0065 | 97 of 100 |
| `nvfp4`, read as a prompt | 0.00135 | 0.0262 | 96 of 100 |
| `nvfp4`, token by token | 0.00133 | 0.0218 | 98 of 100 |
| `q4_0`, read as a prompt | 0.00294 | 0.0515 | 94 of 100 |
| `q4_0`, token by token | 0.00307 | 0.0535 | 94 of 100 |
| for comparison: `f16` as a prompt against `f16` token by token | 0.00001 | 0.0002 | 100 of 100 |

The median is 0.00000 in every row: most positions do not notice, a few near-ties go the other way.
`int8` follows Strata's rule: 64 values share a scale, the largest becomes 127 times it, and a value is a whole number from -127 to 127
times that f16 scale, never rounded again on its way into the sums: 8.25 bits per value. On this model's own keys and values (the first
1,024 of these tokens, all ten layers) that is off by 0.6% of their size for keys and 0.7% for values; a scale per 16 values would only
bring that to 0.5%. `nvfp4` follows llama.cpp's and Ember's rule (16 values share a scale, the largest becomes 6 times it); `q4_0` is
llama.cpp's Q4_0 (32 values share a scale), with the scale rounded so that every value is exactly an f16. Both take 4.5 bits per value.

The start of a text is where this finetune notices most. Over the first 1,024 tokens read as one prompt, mean KL against `f16` from
token 64 on is 0.007 to 0.008 with `int8` and 0.015 to 0.019 in 4 bits, where `f16` itself moves by 0.003 to 0.005 when only the
arithmetic of its attention changes (f64 in place of the matrix units). For tokens 16 to 63 it is 0.05 to 0.07 with all three kinds,
`int8` no better than 4 bits: [numbers](raw/kl-first-1024.txt).

## Is the model itself right?

With `--kv f16`, against a llama.cpp that knows NVFP4, on the processor, 96 positions each:
a passage of code: the same most likely token 95 times token by token and 96 times as a prompt, mean KL 0.0018;
a passage of prose: 89 and 88 times, mean KL 0.025 and 0.032. Against Ember, writing greedily: the same 59 of 64 tokens.
The prose differs more because this finetune's router gives several experts nearly the same weight (0.075 and 0.075 for the eighth
and ninth): which one is taken then depends on the last bit, in every engine.

## Checks

- `cargo test --release`: all 48 pass, with Pillow from a virtual environment (this PC's own Python has none, and `opens_a_bitmap`
  fails without it, before and after).
- `nv-test`, `kv-test` (the kernels write byte for byte what `src/qwen4/kvq.rs` writes), `attn-test --kv f16|int8|nvfp4|q4_0`: pass,
  also with a few elements ten times as large as the others (`PYROCLAST_ATTN_OUTLIERS=1`).
- `check` for all four kinds: 2, 3 and 4 tokens per pass are identical to the last bit and the chosen blocks match a plain sort,
  also at 150,000 and 190,000 tokens (`f16`), at 150,000 and 300,000 (`int8`) and at 150,000 and 450,000 tokens (both 4-bit kinds).
  Decode against prompt at its seven positions: mean KL at most 0.0004 with `f16` (the same most likely token 12 of 12 times everywhere),
  at most 0.011 with `int8` (at position 1, with 10 of 12; 0.003 and 11 of 12 at worst elsewhere), 0.012 with `nvfp4` and 0.026 with `q4_0`
  (11 of 12 at one and at two positions): rounding enlarges the small differences between the two paths.
- `same --at 5000`: 200 of 200 tokens identical with and without guessing, at all three temperatures, for all four kinds and with the draft head.
- `tools/server_test.py`: 38 of 38 with `nvfp4` and with `q4_0`; 37 of 38 with `f16` and with `int8`, where the model answered `TOKEN-2-74` for
  `token-2-74` (it does so when asked alone, too). Pictures were read with Pillow from a virtual environment.
- The code of the other files is untouched: for all ten chips, every kernel of NemoChonk (142), of Qwen4 in 8 and in 4 bits (132 each)
  and of `probe` (6) disassembles to the same instructions as before; 37 kernels are new, 13 of them for `int8`, which left the 24 of
  the 4-bit kinds as they were.
- The Windows build was only type-checked (`cargo check --target x86_64-pc-windows-msvc`), never run.
- `--features as-rdna4`: logits of 60 positions after 5,940 tokens are identical to the normal build's to the last bit for all four
  kinds, decode and prompt, with `PYROCLAST_PROMPT_GDN=fp32 PYROCLAST_PROMPT_ATTN=fp32`. Without these two, prompts differ in the last
  bits, as they do before this change: `gdn-test` and `attn-test` of `262af31` give the same differences between its two builds.
