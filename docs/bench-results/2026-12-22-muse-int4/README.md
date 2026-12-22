# Muse Glimmer 1.5 30B, the official INT4 files

The files from [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (language model, draft model and picture reader),
tried on Windows 11 with an RX 7900 XTX, a Ryzen 9 9950X3D and 96 GB of RAM. The support for them is by [noctrex](https://github.com/noctrex).

| | Unbound Q4_K_M | Official INT4 |
| --- | ---: | ---: |
| Size of the language model | 18.8 GiB | 14.6 GiB |
| Reads 8,192 tokens | 1,474 tok/s | 1,545 tok/s |
| Writes, average of three texts | 234 tok/s | 288 tok/s |
| Writes, text by text | 208 / 128 / 365 tok/s | 186 / 214 / 462 tok/s |
| Longest chat | 121,856 tokens | 378,880 tokens |

`bench --pp 8192 --tg 384 --rounds 3`, two runs each, in turns. These are different models that write different texts, so part of the difference in writing
is how well the draft model guesses them.

**A 20 GB card, simulated** with `--card 20 --reserve 3 --ctx 57344`: the same speed (1,539 and 288 tok/s), 16.99 GiB of graphics memory in all. Nobody has tried a real one yet.

## Checks

- **Accuracy:** against a full-precision calculation of the same file on the processor, 200 positions in two texts: the same most likely word 199 times when writing and
  200 times when reading, mean KL below 0.00001. The Unbound file: 200 and 200.
- **`check`** passes, started with the folder ([output](check.txt)). **`same`** gives 100 of 100 identical tokens at three temperatures, with and without guesses. The code for RDNA 2 and RDNA 4 passes
  it too, run on this RX 7900 XTX (RDNA 4 with 40 tokens per temperature).
- **The server test passes 39 of 40 checks** (Unbound: 40), pictures, tools and JSON included. In the other one the model should ignore a list and count to 250. With prompts of about
  2,800 tokens and more it repeats the values of the list instead; with 2,000 it counts. That comes from the model:

  | First word of the answer, 2,844 tokens | Full precision | Pyroclast |
  | --- | ---: | ---: |
  | "791", from the first value of the list | 55.9% | 56.1% |
  | "0" | 18.2% | 17.8% |
  | "1", which would be right | 9.6% | 9.7% |

- **The other files:** the kernels for NemoChonk and Qwen4 are the same, instruction by instruction (RDNA 3). Muse Unbound writes the same texts at the same speed; one kernel of its
  draft model was compiled slightly differently (one instruction, for addressing).
