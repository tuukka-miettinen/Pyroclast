# Changelog

Speeds are from an RX 7900 XTX with a Ryzen 9 9950X3D. All numbers: [Versions](README.md#versions).

## Unreleased

- NemoChonk loads the official MXFP4 file from ggml-org, with the draft head that is built into it. Its 16-bit weights outside the experts are turned into
  Q8_0 while loading, the format they have in the MXFP4_MOE file; the experts stay as they are. By kpolo528491 (#14).
- NemoChonk loads Unsloth's UD-Q4_K_XL file: its eight small F32 matrices are turned into Q8_0, as they are in the MXFP4_MOE file. By noctrex (#12).
- The `timings` of an answer say how many tokens were guessed and how many of them were right (`draft_n`, `draft_n_accepted`), as llama.cpp does. By
  noctrex (#8).
- `/health` answers with code 503 while the model loads, so llama-swap waits for it. The body still names engine and model. By noctrex (#10).
- Proxies on this PC that pass on the address their client called are served; `--hosts` allows names as well. Web pages are still refused. After an idea
  by Tony Dwire (#6).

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
