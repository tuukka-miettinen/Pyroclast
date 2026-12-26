# Muse Glimmer: keys and values with fewer bits

Measured on Windows 11 with an RX 7900 XTX, a Ryzen 9 9950X3D and 96 GB of RAM, using Muse Glimmer 1.5 30B INT4 (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) with its draft model. One run each.

## Speed with 64K tokens before

`bench --pp 65536 --tg 384 --rounds 1 --ctx 131072 --kv KIND --timeline 1`

| `--kv` | VRAM in all | Reading | A pass while writing | Attention of a pass, 1 / 7 / 16 tokens |
| --- | ---: | ---: | ---: | ---: |
| `f16` | 18.02 GiB | 1,288 tok/s | 33.7 ms | 2.11 / 5.01 / 9.00 ms |
| `int8` | 17.26 GiB | 1,273 tok/s | 33.3 ms | 2.28 / 5.06 / 8.96 ms |
| `k6v4` | 16.96 GiB | 1,262 tok/s | 33.5 ms | 2.34 / 5.11 / 9.07 ms |
| `q4_0` | 16.85 GiB | 1,266 tok/s | 36.0 ms | 2.32 / 5.06 / 9.07 ms |

Fewer bits save memory, not time. The tokens per second while writing are left out: the texts differ, and with them how many guesses come true (7.1 to 8.5 tokens per pass).

## How far the answers are from those with `f16`

The logits of the last 256 of 12,000 tokens of this project's documents, read as a prompt (`logits --mode prefill`), over the whole vocabulary:

| `--kv` | Mean KL | Median KL | Worst KL | Same most likely token |
| --- | ---: | ---: | ---: | ---: |
| `int8` | 0.00018 | 0.000008 | 0.0042 | 99.2% |
| `k6v4` | 0.0015 | 0.00005 | 0.063 | 99.6% |
| `q4_0` | 0.0031 | 0.00012 | 0.094 | 98.8% |

This is one text of one length. How well the model still follows instructions or finds things in very long chats was not tested.

## Correctness

`kv-test` compares attention on made-up keys and values, with 4,736 tokens before, with a plain calculation in f64 on what the kernels stored: writing and prompts, with and without blocks in RAM. The largest difference is 0.00045 of a number's size plus the usual size, which is what rounding to f16 gives. The same with `--features as-rdna2` and `--features as-rdna4`, on the same card.

`check --at 60,3000 --n 8 --kv k6v4`: the same bits for 2 to 16 tokens per pass and for guesses that branch.

The same check passes with `int8` and `q4_0`, and at 20,000 tokens with blocks in RAM for `int8` and `k6v4`. `same` with `k6v4`: 100 of 100 tokens identical with and without guesses, for four prompts.

`tools/server_test.py` with `k6v4`, with and without blocks in RAM: 46 checks pass and one fails, "context grows while writing". That one fails with `f16` and this file too.

## Not tried

- RDNA 2 and RDNA 4 on real hardware.
- The other Muse files. The kernels and the layout do not depend on the file's format.
