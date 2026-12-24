# BetterBench: Qwen3.8-Flash-Next, Pyroclast against Avalon

Made on 2026-12-24. PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, WD_BLACK SN850X, Windows 11, ROCm 10.2.
[BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: 5 passes for each of 8 tasks at temperature 0.7, 8 prompts for each of 4 lengths. One run per
setup; expect a few percent of difference between runs, mostly in writing. The tables are on [the model's page](../../benchmarks/flash-next.md).

Since then Pyroclast has become faster with this model: [version 0.5.8](../v0.5.8/README.md) writes 89.7 tokens per second. This page keeps the numbers of 0.5.7.

| | Pyroclast | Avalon |
| --- | --- | --- |
| Version | 0.5.7 ([its run](../v0.5.7/README.md)) | [freriadoc/Avalon](https://github.com/freriadoc/Avalon), commit `2b4bf350f` of 24 December, unmodified, built with ROCm 10.2 |
| Model | `Qwen3.8-Flash-Next-UD-Q4_K_XL` (Unsloth) | the same files |
| Draft head | `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | the same file, up to 4 tokens, and `ngram-simple` |
| Context | 262,144 tokens | 262,144 tokens |
| Settings | defaults | the command of its README: `-b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --parallel 1 --spec-type ngram-simple,draft-mtp -ubd 256 -ctkd q8_0 -ctvd q8_0` |

Two runs of Avalon:

| Tokens per second | Pyroclast | Avalon, defaults | Avalon, `GGML_CUDA_MOE_PIN=0` |
| --- | ---: | ---: | ---: |
| Writes, weighted average | 80.1 | 68.2 | 68.6 |
| Reads, 2K / 8K tokens | 1,364 / 2,837 | 444 / 1,612 | 457 / 1,682 |
| Reads, 16K / 32K tokens | 3,190 / 3,191 | 2,824 / 3,208 | 2,655 / 3,217 |
| First token, weighted median | 495 ms | 1,027 ms | 1,031 ms |

- **Not quite the same work.** For this model Avalon by default leaves out experts that are not on the graphics card and that every token of a step ranks 7th or lower of its ten (its README: "tail skip", which changes the output).
  It says that this makes it 8% faster on short prompts. Pyroclast calculates every expert. Avalon also stores the chat memory in 8 and 4 bits, as its README advises; Pyroclast uses 16.
- **Avalon's own numbers are higher:** 98 tokens per second on an RX 7900 XT with Linux, with a smaller file made for it (2 to 4 bits per number), at temperature 0. That file was not tried here.
- **Other settings:** in short trials, keeping 3 GB of graphics memory free did not help (`GGML_CUDA_MOE_CACHE_RESERVE_MB=3072`).
- **DeepSeek V4.1 Flash** does not start in this version of Avalon: "unknown model architecture: 'deepseek41'".

`avalon-*.json` are BetterBench's results with every single pass.
