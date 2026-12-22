# Qwen4 GSQ-RCO on Windows

The file `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS` from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), tried on Windows 11 with an RX 7900 XTX,
a Ryzen 9 9950X3D and 96 GB of RAM. The word table was the one of Unsloth's 3-bit file (IQ4_NL). The support for these files is by [D4rkTT](https://github.com/D4rkTT),
who measured it [on Linux](../2026-12-22-iquants-on-main/README.md).

**In short:** it works. On this PC it is not faster than Unsloth's 3-bit file (`UD-Q3_K_XL`), and its answers are further from the 8-bit file's.

| | UD-Q3_K_XL | GSQ-RCO IQ3_XXS |
| --- | ---: | ---: |
| Size without the word table | 18.0 GiB | 14.5 GiB |
| Reads 16,384 tokens | 7,554 tok/s | 7,155 tok/s |
| Writes | 332 tok/s | 332 tok/s |
| Same most likely word as the 8-bit file | 1,433 of 1,500 | 1,394 of 1,500 |
| Distance from the 8-bit file (mean KL, lower is closer) | 0.035 ± 0.003 | 0.077 ± 0.006 |
| 12 GB card, simulated: writes | 199 tok/s | 194 tok/s |
| 12 GB card, simulated: longest chat | 184,320 tokens | 45,056 tokens |
| 16 GB card, simulated: writes | 213 tok/s | 214 tok/s |
| 16 GB card, simulated: longest chat | 331,776 tokens | 102,400 tokens |

Speeds are from `bench --pp 16384 --tg 384 --rounds 3`, the simulated cards from `tune` with `--ram 23 --threads 8 --simd avx2` ([12 GB](tune-12gb.txt), [16 GB](tune-16gb.txt)).
The distance says how closely a file follows the 8-bit file, not how good its answers are. The makers' own benchmarks put this file level with the original model.

## Checks

- The reader gives the same weights as gguf-py: 20 tensors of all ten formats, none differs.
- `check` passes ([output](check.txt)), and `same --at 5000` gives 200 of 200 identical tokens at all three temperatures. The RDNA 2 and RDNA 4 code passes `same` too, on this RX 7900 XTX.
- Against a full-precision calculation of the same file, Pyroclast picks the same word 1,473 times of 1,500 when writing (mean KL 0.0054) and 1,471 times when reading (0.0057).
- **The server test passes 39 of 40 checks.** The other one asks to repeat "token-3-111", and the answer is a refusal. It is a close call: with this
  file, full precision gives the refusal 35%, Pyroclast 54%. Pyroclast reads prompts with 16-bit numbers, which is enough to tip it. When it writes, its numbers are those of full precision here.
  With `UD-Q3_K_XL` full precision gives the refusal 26%, with the 4-bit file 3% and with the 8-bit file 0.5%.
- The other models write the same texts as with 0.4.0, at the same speed.

*Corrected on 22 December:* the reference had rounded the inputs of the i-quant formats to 8 bits, so this page first named larger distances (0.0102 and 0.0105) and said that
full precision prefers the refusal too.

The quality, the simulated cards and the runs of the RDNA 2 and RDNA 4 code with this file were measured just before the last update of the pull request, with a build that writes the same test texts.
