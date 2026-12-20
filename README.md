# Pyroclast — Linux / AVX2 fork

This fork of [AlienTekOrigin/Pyroclast](https://github.com/AlienTekOrigin/Pyroclast) adds Linux support and an AVX2 CPU backend for Ryzen 5000 and newer x86-64-v3 CPUs. It runs NemoChonk Nano 95B MXFP4_MOE on an RX 7900 XTX using CPU/GPU expert splitting, with an OpenAI-compatible API, image input, tool calls, JSON schemas and speculative decoding.

## Linux results

Tested on Ubuntu 26.04.1 LTS, Ryzen 7 5700X (8 physical cores), RX 7900 XTX (24 GiB VRAM), 92 GiB usable RAM, HIP 7.1 and LLVM 21.1.8. Context 131,072 tokens, 8 CPU workers, 4 GiB VRAM reserve. Medians of three one-round runs of `tools/bench.py` after API validation warmed the expert cache.

| Prompt | Before read tok/s | Merged read tok/s | Before generation tok/s | Merged generation tok/s |
| --- | ---: | ---: | ---: | ---: |
| short | 91.4 | 120.4 | 59.5 | 77.8 |
| prompt-4k | 948.9 | 900.0 | 71.4 | 81.5 |
| prompt-16k | 1436.7 | 1500.8 | 70.5 | 78.0 |

Merged upstream `079e376`, including the exact-zero column optimization (ported to AVX2), adaptive staging ring, page-lock fallback, additional Radeon targets and KV-growth deadlock fix. All ten GPU targets compile. On the RX 7900 XTX, 34 unit tests (including the vocabulary test), 38 API checks, decoding consistency, and 12/12 sanity checks in each of three benchmark runs passed. The Linux event-lifetime fixes are retained. Other GPU targets have not been tested on hardware in this fork. See [Linux installation and validation](LINUX.md) and [merged benchmark evidence](docs/bench-results/linux-merge/summary.json).

## Linux quick start

Install Rust 1.99.1, the Linux ROCm/HIP runtime and LLVM device libraries, and GdkPixbuf with its image codecs. The Ubuntu 26.04 user-local dependency helper is available if needed.

```bash
python3 tools/bootstrap-linux.py  # optional, Ubuntu 26.04
source tools/env-mainframe.sh
python3 tools/download_models.py
cargo build --release
cargo test --release
tools/run-linux.sh probe
tools/run-linux.sh serve --ctx 131072 --threads 8
```

The API listens on `http://127.0.0.1:8083/v1`. See [LINUX.md](LINUX.md) for toolchain overrides, exact model revisions, service installation, and limitations. AVX-512 remains available through runtime dispatch. The Windows path has not been retested in this fork.

The original project and license are credited below. The following original README documents the upstream Windows setup and its separately measured benchmarks.

---

<p align="center">
  <img src="docs/img/hero.svg" width="880" alt="Pyroclast: a 95-billion-parameter AI model on one Radeon graphics card. Measured on an RX 7900 XTX: writes 189.0 tokens per second, reads up to 3,912 tokens per second, 0.18 seconds to the first token, 524,288 tokens of context.">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-noncommercial-lightgrey" alt="License: noncommercial"></a>
  <img src="https://img.shields.io/badge/GPU-RDNA%203%20%7C%20RDNA%204%20(experimental)-ED1C24?logo=amd" alt="GPU: Radeon RDNA 3, RDNA 4 experimental">
  <img src="https://img.shields.io/badge/OS-Windows%2011-0078D4" alt="Windows 11">
  <img src="https://img.shields.io/badge/Rust-no%20crates-orange?logo=rust" alt="Written in Rust without crates">
  <img src="https://img.shields.io/badge/API-OpenAI--compatible-412991" alt="OpenAI-compatible API">
</p>

<p align="center">
  <a href="#supported-graphics-cards">Graphics cards</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#what-it-can-do">Features</a> ·
  <a href="#the-model">Model</a> ·
  <a href="#will-it-run-on-my-pc">Compatibility</a> ·
  <a href="#getting-started">Getting started</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#limits">Limits</a>
</p>

Pyroclast runs **NemoChonk Nano 95B**, a large AI model, entirely on your own PC with one Radeon graphics card.

## Supported graphics cards

| | Graphics card | Memory | Chip |
| --- | --- | --- | --- |
| ✅ | **RX 7900 XTX** | 24 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7900 XT, RX 7900 GRE | 20, 16 GB | RDNA 3, `gfx1100` |
| 🟡 | Radeon PRO W7900, W7800 | 48, 32 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7800 XT, RX 7700 XT, RX 7700, Radeon PRO W7700 | 16, 12, 16, 16 GB | RDNA 3, `gfx1101` |
| 🟡 | RX 7600 XT, RX 7600 | 16, 8 GB ⚠️ | RDNA 3, `gfx1102` |
| 🧪 | RX 9070 XT, RX 9070, RX 9070 GRE | 16 GB | RDNA 4, `gfx1201` |
| 🧪 | Radeon AI PRO R9700, R9600 | 32 GB | RDNA 4, `gfx1201` |
| 🧪 | RX 9060 XT, RX 9060, RX 9050 | 16, 8 ⚠️, 8 GB ⚠️ | RDNA 4, `gfx1200` |
| 🧪 | Graphics inside Ryzen processors, such as Radeon 780M, 890M, 8060S | shared with the PC | RDNA 3 and 3.5, `gfx1103`, `gfx1150` to `gfx1153` |
| ❌ | RX 9050 with 4 GB, RX 6000 and older, NVIDIA, Intel | | |

- ✅ **Tested.** Every speed on this page was measured on this card.
- 🟡 **Should work, but nobody has tried it on such a card yet.** The GPU code for these chips gives bit-identical results on an RX 7900 XTX.
- 🧪 **Experimental: never run on this hardware.** RDNA 4 has its own code for its matrix units, tested only by imitating them on an RX 7900 XTX.
  For the graphics inside processors, the RDNA 3 code (`gfx1103`) gave the right results on that card too; the RDNA 3.5 code has only been compiled.
- ⚠️ **8 GB is very tight.** It starts only if other programs use hardly any graphics memory, and may need `--reserve 2`.

Pyroclast finds the card by itself. **Have one that is not tested?** Please run `pyroclast.exe probe` and open an issue with what it prints.
It needs no model.

## What it is

The model is 53 GB, more than any of these cards can hold, so Pyroclast splits the work between the graphics card and the
processor and keeps both busy.

It is an *inference engine*: the program that loads a model and makes it answer. It was written from scratch for exactly one
model and tuned on one PC, which is where the speed comes from. Chat apps and coding tools connect to it as they would to
OpenAI, except that nothing leaves your computer.

## At a glance

<table>
<tr><td nowrap><b>Model</b></td><td>NemoChonk Nano 95B A7B (Mistral AI), "Uncensored" community version</td></tr>
<tr><td nowrap><b>Quantization</b></td><td>MXFP4 for the experts, 8-bit (Q8_0) for nearly everything else</td></tr>
<tr><td nowrap><b>Writes</b></td><td>154 to 223 tokens per second, depending on the task (about 115 to 165 English words per second), on an RX 7900 XTX</td></tr>
<tr><td nowrap><b>Reads</b></td><td>3,585 to 3,912 tokens per second, on an RX 7900 XTX</td></tr>
<tr><td nowrap><b>Remembers</b></td><td>up to 524,288 tokens in one chat; less on cards with little memory</td></tr>
<tr><td nowrap><b>Understands</b></td><td>text and pictures</td></tr>
<tr><td nowrap><b>Needs</b></td><td>A <a href="#supported-graphics-cards">Radeon from the list above</a>, a processor with AVX-512, 96 GB RAM (less is untested), Windows 11</td></tr>
<tr><td nowrap><b>Connects to</b></td><td><a href="https://opencode.ai">opencode</a> and other programs that speak the OpenAI chat API</td></tr>
</table>

*A token is a piece of text, on average about three quarters of an English word.*

## Benchmarks

**Side by side on the same PC:** Pyroclast against [Avalon-TP](https://github.com/chaples55/Avalon-TP), a fast llama.cpp-based engine
that also runs NemoChonk on Radeon cards. Pyroclast wrote about 1.7 times as fast and read 2.1 to 4.4 times as fast.

<a href="docs/img/benchmarks-wide-dark.svg">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/benchmarks-dark.svg">
  <img src="docs/img/benchmarks-light.svg" width="880" alt="Pyroclast against Avalon-TP. Writing: 189.0 tokens per second on weighted average, 1.72 times as fast. Reading: 2.15 to 4.38 times as fast. All numbers are in the tables below.">
</picture>
</a>

*Click the picture for a wide version.*

> [!NOTE]
> Same PC (RX 7900 XTX, Ryzen 9 9950X3D, 96 GB), same model file, same thinking effort, one engine after the other, using
> [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`. That is only five passes per task (ten for Pyroclast), so small differences mean nothing.
> Pyroclast was measured again after its latest speedup, Avalon-TP the night before. The old Pyroclast, run once more that
> evening, came within 1% of its own weighted result from that night, so the two fit together.
> Avalon-TP is tuned for other hardware (RX 7900 XT) and needed a small fix to finish the test here.
> [Exact settings and caveats](docs/bench-results/2026-12-20-betterbench-same-pc/README.md) ·
> [the new runs, old against new version](docs/bench-results/2026-12-20-betterbench-faster/README.md).

<details>
<summary><b>All numbers</b></summary>

**Writing** (tokens per second, median of 5 passes, for Pyroclast of 10, temperature 0.7)

| Task | Pyroclast | Avalon-TP<br>DFlash2 drafts | Avalon-TP<br>MTP drafts | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 222.7 | 125.1 | 113.3 | 1.78x |
| Math | 209.3 | 126.7 | 115.7 | 1.65x |
| JSON | 202.9 | 118.1 | 111.3 | 1.72x |
| Code | 192.2 | 111.9 | 108.1 | 1.72x |
| Summary | 184.6 | 116.6 | 112.4 | 1.58x |
| Reasoning | 180.7 | 94.6 | 104.5 | 1.73x |
| Prose | 159.9 | 104.2 | 98.9 | 1.53x |
| Chat | 153.9 | 82.8 | 85.3 | 1.80x |
| **Weighted average** | **189.0** | **110.0** | **107.4** | **1.72x** |

**Reading** (prompt tokens per second, median of 8, for Pyroclast of 16, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon-TP<br>blocks of 16,384 | Avalon-TP<br>blocks of 4,096 | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 3,585 | 721 | 818 | 4.38x |
| 8K tokens | 3,911 | 1,477 | 1,176 | 2.65x |
| 16K tokens | 3,912 | 1,814 | 1,330 | 2.16x |
| 32K tokens | 3,825 | 1,783 | 1,311 | 2.15x |

**Time to the first token:** 176 ms against 867 ms (weighted median).

Avalon-TP's author measured it on one and two RX 7900 XT: [those numbers](docs/BENCHMARKS.md#betterbench---quick-same-benchmark-as-the-avalon-tp-card).

**Pyroclast's own benchmark**, run on the current version (temperature 0, median of 3)

| Prompt | Reads | Writes | First token after |
| --- | ---: | ---: | ---: |
| 44 tokens | 291 tok/s | 176.0 tok/s | 0.17 s |
| 4,096 tokens | 3,974 tok/s | 149.9 tok/s | 1.06 s |
| 16,360 tokens | 3,839 tok/s | 145.4 tok/s | 4.28 s |

It also passed all 12 sanity checks: following instructions, finding a hidden value, calling tools.

</details>

**Very long chats and pictures**, measured one by one, before the latest speedup:

<table>
<tr><td nowrap>Reading a 249,554-token text (about 25,000 lines)</td><td>101 s, then found all 3 hidden facts</td></tr>
<tr><td nowrap>Continuing that chat</td><td>only what is new gets read</td></tr>
<tr><td nowrap>Looking at a 640 x 480 picture</td><td>0.35 s</td></tr>
<tr><td nowrap>Looking at a 1400 x 1000 picture</td><td>2.8 s</td></tr>
</table>

Every number has a saved run behind it: [how they were measured](docs/BENCHMARKS.md) ·
[side by side with Avalon-TP](docs/bench-results/2026-12-20-betterbench-same-pc/README.md) ·
[old against new version](docs/bench-results/2026-12-20-betterbench-faster/README.md) ·
[what made it faster](docs/bench-results/2026-12-20-skip-zeros/README.md) ·
[own benchmark](docs/bench-results/2026-12-20-pyroclast-xtx-193756/README.md) ·
[pictures and long chat](docs/bench-results/2026-12-20-pictures-and-long-chat/README.md)

## What it can do

<table>
<tr><td nowrap><b>Pictures</b></td><td>Reads screenshots, photos and charts (PNG, JPEG, WebP, BMP and other formats Windows can open).</td></tr>
<tr><td nowrap><b>Tools</b></td><td>The model can call functions, which is what coding assistants need to edit files and run commands.</td></tr>
<tr><td nowrap><b>Reliable JSON</b></td><td>Give it a JSON schema and the answer fits it, unless the length limit cuts it off.</td></tr>
<tr><td nowrap><b>Thinking, adjustable</b></td><td>Reasoning effort from <code>none</code> to <code>max</code>, delivered separately from the answer.</td></tr>
<tr><td nowrap><b>Long memory</b></td><td>Continues a chat without reading it again and keeps several long chats ready in RAM.</td></tr>
<tr><td nowrap><b>Guessing ahead</b></td><td>Drafts up to seven tokens at once and keeps only what the model would have written anyway.</td></tr>
<tr><td nowrap><b>Repetition control</b></td><td>Frequency, presence and repeat penalties, if you want them.</td></tr>
<tr><td nowrap><b>Private</b></td><td>Only programs on your own PC can connect. Other websites' pages are refused.</td></tr>
</table>

**No shortcuts for speed.** Pyroclast adds no rounding beyond the model file's own, skips no experts and approximates nothing.
A built-in check (`pyroclast same`) confirms that guessing ahead leaves the text unchanged.

## The model

<table>
<tr><td nowrap><b>Name</b></td><td>NemoChonk Nano 95B A7B Preview, Uncensored, MXFP4_MOE</td></tr>
<tr><td nowrap><b>Made by</b></td><td><a href="https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview">Mistral AI</a>; this version is from <a href="https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF">AtomicChat</a></td></tr>
<tr><td nowrap><b>Size</b></td><td>95 billion parameters, 49.7 GiB (53 GB) on disk, GGUF in two files</td></tr>
<tr><td nowrap><b>Type</b></td><td>Mixture of experts: 40 layers, 28 of them with 512 experts each, 14,336 in total. Each token uses 10 per layer, about 7 billion parameters.</td></tr>
<tr><td nowrap><b>Context</b></td><td>1,048,576 tokens by design; Pyroclast supports 524,288, or what fits on the card</td></tr>
<tr><td nowrap><b>License</b></td><td>Mistral 5 Ecosystem Open-Weight License (comes with the model)</td></tr>
</table>

> [!IMPORTANT]
> "Uncensored" means that its makers removed much of the original model's refusal behavior. Judge its answers accordingly.

**What is stored how precisely?** Quantization stores a model's numbers in fewer bits so that it fits into memory.

| Part | Format | Share of the model |
| --- | --- | ---: |
| Experts | MXFP4 (4-bit floating point with a shared scale per 32 numbers) | about 95% |
| Attention and all other large layers | Q8_0 (8-bit) | about 5% |
| Routing and normalization | 32- and 16-bit | under 0.1% |
| Draft head (guesses ahead), separate file | Q8_0 and MXFP4 | 3.3 GiB |
| Picture reader, separate file | BF16 (16-bit) | 3.1 GiB |

Other models, and other quantizations of this one, do not work.

## Will it run on my PC?

Pyroclast was built and tested on one PC. The further yours is from it, the less certain it is to work.

| | Tested | Others |
| --- | --- | --- |
| **Graphics card** | Radeon RX 7900 XTX, 24 GB | See [the list at the top](#supported-graphics-cards). |
| **Processor** | Ryzen 9 9950X3D (16 cores) | AVX-512 is required. Other Ryzen 9000: untested. Ryzen 7000: set `target-cpu=znver4` in `.cargo/config.toml`, untested. With fewer than 16 cores, start with `--threads` and the number of cores. |
| **RAM** | 96 GB | The model takes 47 GiB, parked chats up to 8 GiB more (`--park`). With 64 GB Windows lets a program lock less RAM; Pyroclast then locks what it may. That is [tested with the limit lowered](docs/bench-results/2026-12-20-page-lock-limit/README.md), not on a PC with 64 GB. |
| **System** | Windows 11 | Linux and macOS: no. |
| **GPU software** | ROCm 10.2 for Windows | Other versions are untested. |

**How much graphics memory?** Less graphics memory means that more experts stay with the processor, which makes writing slower but not worse. To see how much
fits, an RX 7900 XTX was limited to the memory of smaller cards (`--card`). A real smaller card is also slower in itself:

| Graphics memory | Experts on the card | Writes, on a limited XTX |
| --- | ---: | ---: |
| 24 GB | 4,839 of 14,336 | 173 to 208 tok/s |
| 16 GB | 2,274 | 131 to 174 tok/s |
| 12 GB | 1,230 | 112 to 140 tok/s |
| 8 GB, with `--reserve 2` | 346 | 97 to 121 tok/s |

These are three short rounds each, not the benchmark above. With 8 GB it only starts if other programs use very little graphics memory.
[These runs](docs/bench-results/2026-12-20-betterbench-faster/README.md#cards-with-less-memory) ·
[how the other cards were checked](docs/bench-results/2026-12-20-more-radeons/README.md).

**Programs that can use it**

<table>
<tr><td nowrap><b>opencode</b></td><td>Tested, including tools and pictures</td></tr>
<tr><td nowrap><b>Other OpenAI-compatible apps</b></td><td>Should work with the address <code>http://127.0.0.1:8083/v1</code> and any API key</td></tr>
<tr><td><b>Apps that need <code>/v1/completions</code>, <code>/v1/responses</code> or embeddings</b></td><td>No: only chat completions are offered</td></tr>
</table>

## Getting started

**1. Lay out the folders.** Pyroclast looks for the model and ROCm next to its own folder:

```text
AI\
├─ Pyroclast\                 this repository
├─ rocm-10.2\                 ROCm 10.2 for Windows
└─ models\
   ├─ NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE\     the model, 49.7 GiB
   ├─ NemoChonk-MTP\          draft head, 3.3 GiB (optional, for speed)
   └─ NemoChonk-llama\        picture reader, 3.1 GiB (optional, for pictures)
```

**2. Download the model** with the [Hugging Face command line tool](https://huggingface.co/docs/huggingface_hub/guides/cli), from the `AI` folder:

```powershell
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF --include "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/*" --local-dir models
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir models\NemoChonk-MTP
hf download AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf --local-dir models\NemoChonk-llama
```

**3. Build it.** You need [Rust](https://rustup.rs). On any processor other than a Ryzen 9000, first change `target-cpu` in
`.cargo/config.toml`. In the `AI` folder:

```powershell
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
cargo build --release
target\release\pyroclast.exe probe      # is the card recognized, and does it behave as expected?
```

**4. Start it.** On the test PC it is ready after about 17 seconds. Close other programs that use a lot of graphics memory first.

```powershell
target\release\pyroclast.exe serve
```

**5. Say hello,** from a second window:

```powershell
$body = @{ messages = @(@{ role = "user"; content = "Hello! Who are you?" }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8083/v1/chat/completions -Method Post -ContentType application/json -Body $body).choices[0].message.content
```

The old Windows PowerShell 5 may garble curly quotes and accents; the answer itself is fine.

<details>
<summary><b>Use it in opencode</b></summary>

Add this to `opencode.json` (tested with opencode 2.5.1), then pick NemoChonk under **Pyroclast (local)** in the model list:

```json
{
  "providers": {
    "pyroclast": {
      "name": "Pyroclast (local)",
      "package": "aisdk:@ai-sdk/openai-compatible",
      "settings": { "baseURL": "http://127.0.0.1:8083/v1", "timeout": false },
      "models": {
        "nemochonk-nano-95b": {
          "modelID": "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE",
          "name": "NemoChonk Nano 95B",
          "settings": { "reasoningEffort": "low" },
          "compatibility": { "reasoningField": "reasoning_content" },
          "capabilities": { "tools": true, "input": ["text", "image"], "output": ["text"] },
          "limit": { "context": 524288, "input": 458752, "output": 65536 }
        }
      }
    }
  }
}
```

</details>

<details>
<summary><b>Start options</b></summary>

| Option | Default | Meaning |
| --- | --- | --- |
| `--ctx` | 524288 | longest chat, in tokens |
| `--reserve` | 4 or more; less on cards under 20 GB | GiB of graphics memory left for Windows and other programs |
| `--gpu` | the largest supported card | which graphics card to use, by number |
| `--threads` | 16 | processor threads for the experts; no more than the processor has cores |
| `--card` | all there is | use no more graphics memory than a card with this many GiB has |
| `--park` | 8 | GiB of RAM for keeping other chats ready (0 = off) |
| `--port` | 8083,8082 | ports to listen on |
| `--model` | found by itself | model folder |
| `--draft` | found by itself | draft head folder, or `off` |
| `--eyes` | found by itself | picture reader file, or `off` |

`pyroclast.exe` without arguments lists all commands, such as `chat` for a single question without a server.

</details>

<details>
<summary><b>API reference</b></summary>

`POST /v1/chat/completions`, streaming or not. Also `/v1/models`, `/health`, `/stats` and `/props`.

| Setting | Notes |
| --- | --- |
| `temperature`, `top_p`, `min_p`, `top_k`, `seed` | choosing words |
| `max_tokens`, `stop` | ending an answer |
| `reasoning_effort` | `none`, `low`, `high`, `max` |
| `tools`, `tool_choice` | function calls |
| `response_format` | `json_object` or `json_schema`. The model does not see the schema, so describe what you want in the prompt. Refused with error 400: `not`, `patternProperties`, `uniqueItems`, `contains`, `multipleOf`, `if`. `oneOf` counts as `anyOf`. |
| `frequency_penalty`, `presence_penalty` | over the answer so far |
| `repeat_penalty` with `repeat_last_n` | as in llama.cpp, over the last 64 tokens |
| `repetition_penalty` | as in vLLM, over everything |

**Pictures** go into user messages or tool results as base64 `data:` URLs; links are not fetched. The longer side is reduced to
1,540 pixels. Every 28 x 28 pixels take one token, at most about 3,100 per picture.

Answers carry OpenAI's `usage` and llama.cpp's `timings`.

</details>

## How it works

NemoChonk is a *mixture of experts*: 14,336 small networks, of which each token needs only a few. Pyroclast uses that. All
experts lie in RAM, and the most useful ones are also on the graphics card, changing as the topic changes. With 24 GB of
graphics memory that is about a third of them.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/flow-dark.svg">
  <img src="docs/img/flow-light.svg" width="880" alt="Diagram: your chat is read in blocks; for every layer the graphics card and the processor work at the same time; out come the next tokens for the answer; a draft head guesses what follows, and the guesses are checked in the next pass.">
</picture>

1. **Reading.** Prompts go through the graphics card in large blocks, with missing experts streamed in from RAM.
2. **Writing.** The graphics card and the processor work on the same layer at the same time, each on the experts it holds.
3. **Guessing ahead.** A small draft model suggests the next tokens, and repeated text is suggested from earlier on. The big
   model checks several at once. A guess counts only if it is the very token the model picks itself.
4. **JSON.** If a token would break the required form, it is drawn again among the allowed ones.
5. **Pictures.** A separate network of 30 layers turns a picture into tokens. It borrows graphics memory only while it works.

## Limits

- **One answer at a time.** Further requests wait their turn.
- **One model, one quantization, one graphics card at a time,** as described above.
- **The answers are the model's.** It can be wrong, above all when asked for one line among thousands of nearly identical ones.
- Not offered: several answers per request (`n` > 1), video and sound, links to pictures, access from other PCs.

## For developers

<details>
<summary><b>Source code and checks</b></summary>

| Where | What |
| --- | --- |
| `src/engine.rs` | the engine: reading, writing, expert cache, guessing |
| `kernels/engine.cpp` | the GPU code (C++/HIP), compiled by `build.rs` |
| `src/cpu.rs` | experts on the processor (AVX-512) |
| `src/picture.rs` | opening pictures and the picture reader |
| `src/grammar.rs` | JSON schemas as rules for the next token |
| `src/server.rs`, `src/prompt.rs` | the server, chat layout and tool calls |
| `tools/` | tests, benchmark and the drawings on this page |

```powershell
cargo test --release                      # unit tests
python tools\server_test.py               # a running server, from outside
python tools\bench.py                     # the standard benchmark, with a running server
tools\run.ps1 "same --at 5000" 150        # guessing on and off give the same text
tools\run.ps1 "same --json any" 150       # the same for JSON answers
tools\run.ps1 "check --at 9000" 150       # writing one by one and reading in blocks agree
cargo build --release --features as-rdna4 --target-dir target\as-rdna4   # RDNA 4 code on an RDNA 3 card, slow, for tests
python tools\readme_art.py                # redraws the charts from the saved results
```

The build contains GPU code for ten chips. `PYROCLAST_CHIPS=gfx1201` (a list with commas) builds only what you need.

Stop the server before `same` and `check`: only one engine fits on the graphics card. Both use the engine's own source as
text unless you pass `--text FILE`; compare two versions with the same file. The rules for changes are in [AGENTS.md](AGENTS.md).

`pyroclast.ps1` starts and stops the server on the author's PC, together with other engines that are not part of this repository.

</details>

## License and credits

Pyroclast is free for noncommercial use under its [own license](LICENSE), © 2026 AlienTekOrigin. Selling it or using it in a
paid product or service is not allowed.

The model files are not part of this repository and have their own license. Thanks to Mistral AI for NemoChonk, AtomicChat and
Unsloth for the GGUF files, GGZ14 for BetterBench and chaples55 for Avalon-TP and its published numbers.
