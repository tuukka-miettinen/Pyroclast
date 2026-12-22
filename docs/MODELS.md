# The models

[← Start page](../README.md)

[Which one?](#which-one) · [Folders](#folders) · [NemoChonk](#nemochonk-nano-95b) · [Qwen4](#qwen4-35b-a3b) · [Muse Glimmer](#muse-glimmer-15-30b) · [Pictures](#pictures)

One model runs at a time. Every model needs its own GPU code, so models and files that are not listed here do not work.

## Which one?

| | Longest chat | Tested with | Memory it needs | Option |
| --- | --- | ---: | --- | --- |
| **NemoChonk Nano 95B** | 524,288 tokens | 249,554 | 47 GiB of RAM | `--model nemochonk` |
| **Qwen4 35B-A3B, 4-bit** | 524,288 tokens | 32,000 | 34 GiB of RAM | `--model qwen4-4bit` |
| **Qwen4 35B-A3B, 8-bit** | 524,288 tokens | 32,000 | 53 GiB of RAM | `--model qwen4` |
| **Muse Glimmer 1.5 30B** | 80,000 to 100,000 tokens on a 24 GB card | 32,000 | a 24 GB graphics card | `--model muse` |

How fast each one is: [benchmarks](BENCHMARKS.md). Quantization (4-bit, 8-bit) stores a model's numbers in fewer bits so that it fits into memory.
**Which Qwen4?** The 4-bit file is faster and needs less RAM, the 8-bit file is closer to the original model.

## Folders

Pyroclast looks for the models and ROCm next to its own folder. You need only the model you want to use:

```text
AI\
├─ Pyroclast\                 this repository
├─ rocm-10.2\                 ROCm 10.2 for Windows
└─ models\
   ├─ NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE\     NemoChonk, 49.7 GiB
   ├─ NemoChonk-MTP\          its draft head, 3.3 GiB (optional, for speed)
   ├─ NemoChonk-llama\        its picture reader, 3.1 GiB (optional, for pictures)
   ├─ Muse-Glimmer-1.5-30B-Unbound-GGUF\     Muse, 18.8 GiB, with its draft model, 1.5 GiB
   │                          (optional, for speed), and its picture reader, 3.6 GiB (optional, for pictures)
   └─ Qwen4-35B-A3B-GGUF\     its picture reader, 0.8 GiB (optional, for pictures), and one or both of:
      ├─ UD-Q4_K_XL\          Qwen4 in 4 bits, 33.7 GiB (its draft head is inside)
      └─ UD-Q8_K_XL\          Qwen4 in 8 bits, 58.0 GiB, and its draft head, 1.9 GiB (optional, for speed)
```

The commands below use the [Hugging Face command line tool](https://huggingface.co/docs/huggingface_hub/guides/cli). Run them in the `AI` folder.

## NemoChonk Nano 95B

Made by [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview); this is the "Uncensored" version from [AtomicChat](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF).

```powershell
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" --local-dir models
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir models\NemoChonk-MTP
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir models\NemoChonk-llama
```

> [!IMPORTANT]
> "Uncensored" means that its makers removed much of the original model's refusal behavior. Judge its answers accordingly.

| | |
| --- | --- |
| **Name** | NemoChonk Nano 95B A7B Preview, Uncensored, MXFP4_MOE |
| **On disk** | 49.7 GiB (53 GB), GGUF in two files |
| **Type** | Mixture of experts: 40 layers, 28 of them with 512 experts each, 14,336 in total. Each token uses 10 per layer, about 7 billion parameters. |
| **Context** | 1,048,576 tokens by design; Pyroclast supports 524,288, or what fits on the card |
| **License** | Mistral 5 Ecosystem Open-Weight License (comes with the model) |

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | MXFP4 (4-bit floating point with a shared scale per 32 numbers) | about 95% |
| Attention and all other large layers | Q8_0 (8-bit) | about 5% |
| Routing and normalization | 32- and 16-bit | under 0.1% |
| Draft head (guesses ahead), separate file | Q8_0 and MXFP4 | 3.3 GiB |
| Picture reader, separate file | BF16 (16-bit) | 3.1 GiB |

It also runs from Unsloth's UD-Q4_K_XL file (`--model` with its folder; tested by [noctrex](https://github.com/noctrex)) and from the official MXFP4 file of ggml-org
(by [kpolo528491](https://github.com/kpolo528491)).

## Qwen4 35B-A3B

Made by [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B); the files are from [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).

Qwen4 in 4 bits, with its picture reader:

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-GGUF
```

Qwen4 in 8 bits, with its picture reader (the draft head has to lie next to the model, hence the last line):

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-BF16.gguf --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q8_K_XL/*" --local-dir models\Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir models\Qwen4-35B-A3B-GGUF
move models\Qwen4-35B-A3B-GGUF\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf models\Qwen4-35B-A3B-GGUF\UD-Q8_K_XL
```

| | |
| --- | --- |
| **Name** | Qwen4 35B-A3B, UD-Q4_K_XL or UD-Q8_K_XL |
| **On disk** | 4-bit: 33.7 GiB (36 GB); 8-bit: 58.0 GiB (62 GB); GGUF in two files each |
| **Type** | Mixture of experts: 40 layers with 256 experts each, 10,240 in total. Each token uses 8 per layer and a shared one, about 3 billion parameters. 30 layers use linear attention; the other 10 look back at the most relevant parts of the chat. |
| **Context** | 1,048,576 tokens by design; Pyroclast supports 524,288, or what fits on the card |
| **License** | Apache 2.0 |

The 8-bit file:

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | mostly Q8_0 (8-bit), some BF16 (16-bit) | about 58% |
| Word table for the layers | Q8_0 | about 35% |
| Attention and everything else | BF16 and Q8_0, a little in 32-bit | about 7% |
| Draft head (guesses ahead), separate file | Q8_0 | 1.9 GiB |
| Picture reader, separate file, for both | BF16 (16-bit) | 0.8 GiB |

In the 4-bit file the experts have 4 to 6 bits, the word table for the layers 4 and the output layer 6; its draft head is inside. On 1,000 positions
of ordinary text the two files agree on the most likely next token 956 times.

### Qwen4 files with NVFP4 experts

Files packed for the Ember engine also load: the experts in NVFP4 (4.5 bits), the word table for the layers in FP8, everything else in Q8_0.
Added and tested by [D4rkTT](https://github.com/D4rkTT) with one finetune (39.1 GiB in one file) on Linux with an RX 7900 XTX and 32 GB of RAM. Not tried on Windows.

```
pyroclast serve --model path/to/model.gguf
```

A draft head (`mtp-*.gguf`) and a picture reader (`mmproj-*.gguf`) beside the file are found by themselves.

- **32 GB of RAM are enough.** RAM holds the word table (19.6 GiB) and about 3 GiB of experts; the other 8,300 to 8,800 experts live in graphics memory alone.
- **Longer chats with `--chunk`.** With so little RAM, smaller pieces of a prompt leave more graphics memory for the chat. `--chunk 8192` makes room for about
  164,000 tokens instead of 123,000 and reads a prompt of 65,536 tokens 2% slower, `--chunk 4096` for about 188,000 and reads it 7% slower.
- **Longer chats with `--kv`, which is not exact.** About 205,000 tokens fit with `int8` and 315,000 with `nvfp4` or `q4_0`. On 100 positions after 6,000
  tokens the most likely next token was the same as with 16 bits 97 to 99 times with `int8` and 94 to 98 times in 4 bits. Leave it off if the chat fits without it.

[Numbers and checks](bench-results/2026-12-22-nvfp4-kv-on-main/README.md) · [what 8 and 4 bits cost](bench-results/2026-12-21-nvfp4-kv4/README.md#what-8-and-4-bits-cost)

## Muse Glimmer 1.5 30B

Made by Meta; this is the "Unbound" version from [nokeep labs](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF). With its draft model and picture reader:

```powershell
hf download nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf --local-dir models\Muse-Glimmer-1.5-30B-Unbound-GGUF
```

> [!WARNING]
> "Unbound" means that the original model's refusals were removed. Its makers warn that it follows harmful instructions and should not be offered to other
> people without moderation of your own.

| | |
| --- | --- |
| **Name** | Muse Glimmer 1.5 30B Unbound, Q4_K_M |
| **On disk** | 18.8 GiB (20.1 GB), GGUF in one file |
| **Type** | Dense: 52 blocks, every token uses all 30 billion parameters. Three of every four blocks look at the last 2,048 tokens, the fourth at the whole chat. |
| **Context** | what fits on the card, 80,000 to 100,000 tokens with 24 GB |
| **License** | Apache 2.0 |

| Part | Format |
| --- | --- |
| Feed-forward layers, most of the model | Q4_K and Q6_K (4 and 6 bits) |
| Attention, word table and output layer | Q8_0 (8-bit) |
| Draft model (guesses ahead), separate file | Q4_0, 1.5 GiB |
| Picture reader, separate file | BF16 (16-bit), 3.6 GiB |

The other sizes on that page do not work.

## Pictures

| | One token for every | Largest picture | Reading 640 x 480 | Reading 1400 x 1000 | Reading the largest |
| --- | --- | --- | ---: | ---: | ---: |
| **NemoChonk** | 28 x 28 pixels | the longer side 1,540 pixels, about 3,100 tokens | 0.35 s | 2.8 s | |
| **Qwen4** | 32 x 32 pixels | 4,096 tokens, about 4 megapixels | | | about 9 s |
| **Muse Glimmer** | 28 x 28 pixels | 4,096 tokens, about 3 megapixels | 0.4 s | 2.3 s | about 8 s |

Larger pictures are reduced first. NemoChonk was measured with an early version. Qwen4 took 0.1 s for 500 x 380 pixels and 1.1 s for 1500 x 900. The first picture
after a start takes a second or two longer.
