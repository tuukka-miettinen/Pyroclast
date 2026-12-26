# NemoChonk: keys and values with fewer bits

Measured on Windows 11 with an RX 7900 XTX, a Ryzen 9 9950X3D and 96 GB of RAM, using the 4-bit file (MXFP4) with its draft head. One run each.

## Speed in long chats

`bench --pp TOKENS --tg 384 --rounds 1 --kv KIND`, with `--ctx` 8,192 above the prompt. The second part uses `--card 16`, which limits the same card to the memory of a 16 GB one.

| Memory | Tokens before | `--kv` | Reading | Writing | Experts used that were in VRAM |
| --- | ---: | --- | ---: | ---: | ---: |
| 24 GB | 262,144 | `f16` | 4,345 tok/s | 350.8 tok/s | 78.7% |
| 24 GB | 262,144 | `int8` | 4,373 tok/s | 364.1 tok/s | 80.8% |
| 24 GB | 262,144 | `k6v4` | 4,377 tok/s | 367.1 tok/s | 81.3% |
| 16 GB | 131,072 | `f16` | 4,975 tok/s | 235.2 tok/s | 60.5% |
| 16 GB | 131,072 | `int8` | 5,039 tok/s | 244.0 tok/s | 63.9% |

**Compare these only with each other.** Nearly all guesses came true here (89 to 99%), because the text after such a prompt repeats itself. Ordinary answers are written much more slowly.

## How far the answers are from those with `f16`

The logits of the last 256 of 12,000 tokens of this project's documents, read as a prompt (`logits --mode prefill`), over the whole vocabulary:

| `--kv` | Mean KL | Median KL | Worst KL | Same most likely token |
| --- | ---: | ---: | ---: | ---: |
| `int8` | 0.0010 | 0.00014 | 0.016 | 98.8% |
| `k6v4` | 0.0019 | 0.00038 | 0.022 | 98.4% |
| `q4_0` | 0.0046 | 0.00064 | 0.081 | 98.0% |

This is one text of one length. How well the model still follows instructions or finds things in very long chats was not tested.

## Correctness

- `kv-test`: attention on made-up keys and values, with 8,892 tokens before, against a plain calculation in f64 on what the kernels stored: writing and prompts, with and without blocks in RAM. The largest difference is 0.001 of a number's size plus the usual size. The scores of the search, at about 100 positions, are right too. The same with `--features as-rdna2` and `--features as-rdna4`, on the same card.
- `check` with `k6v4` at 60 and 6,000 tokens, with `int8` at 150,000, and with `int8` and blocks in RAM at 60 and 20,000: the same bits for 2 to 8 tokens per pass, and the search picks the positions a plain sort picks. At 150,000 tokens the faster search gives the same result as the whole one (`PYROCLAST_SEARCH=whole`).
- `same` with `int8`: 100 of 100 tokens identical with and without guesses, for six prompts.
- `tools/server_test.py`: all 49 checks pass with `k6v4`, and with `int8` and blocks in RAM; the 9 for several agents pass with `int8` and `--slots 4`. The agents take turns then, which is no faster than one after the other.

## Not tried

- RDNA 2 and RDNA 4 on real hardware.
- Quality and speed with other files than the 4-bit one. IQ2_XXS was only started with `int8` and answered one question.
