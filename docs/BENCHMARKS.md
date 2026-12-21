# Benchmarks

Measured numbers only, each with the machine and settings it was measured with. A number without
a run behind it does not go in this file or in the README.

## Versions of Pyroclast

Tokens per second, in brackets the change against the version before. One BetterBench `--quick` run per version and model
(`tools/version_bench.py`); changes of a few percent are within the variation between runs.

**NemoChonk 95B**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 191.9 (+2%) | 4,011 (+16%) | 4,767 (+24%) | 4,791 (+25%) | 4,682 (+25%) | 173 ms |
| 0.1.0 | 187.3 | 3,452 | 3,855 | 3,838 | 3,746 | 176 ms |

**Qwen4 4-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 272.2 (0%) | 5,413 (−1%) | 6,733 (+4%) | 6,933 (+3%) | 6,790 (+2%) | 131 ms |
| 0.1.0 | 271.1 | 5,463 | 6,474 | 6,743 | 6,664 | 131 ms |

**Qwen4 8-bit**

| Version | Writes | Reads 2K | Reads 8K | Reads 16K | Reads 32K | First token |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **0.2.0** | 186.0 (−1%) | 4,813 (−1%) | 6,088 (+4%) | 6,606 (+5%) | 6,390 (+2%) | 166 ms |
| 0.1.0 | 186.9 | 4,859 | 5,863 | 6,288 | 6,268 | 168 ms |

## Qwen4 35B-A3B: side by side with Avalon on the same PC

2026-12-21, BetterBench v26.12.2.2 `--quick`, one engine after the other on the RX 7900 XTX / Ryzen 9 9950X3D PC, same model files,
context 524,288. Pyroclast is version 0.2.0 ([runs](bench-results/v0.2.0/README.md)). [Settings, caveats and raw results](bench-results/2026-12-21-betterbench-qwen4-4bit-8bit/README.md).

4-bit (UD-Q4_K_XL). Writing, tokens per second (median of 5 passes):

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Math | 301.3 | 177.4 | 1.70x |
| JSON | 299.7 | 173.8 | 1.72x |
| Summary | 287.1 | 165.9 | 1.73x |
| File edit | 283.6 | 162.1 | 1.75x |
| Reasoning | 278.0 | 139.6 | 1.99x |
| Code | 273.0 | 164.7 | 1.66x |
| Chat | 244.7 | 133.4 | 1.83x |
| Prose | 217.8 | 137.5 | 1.58x |
| **Weighted average** | **272.2** | **156.8** | **1.74x** |

Reading, prompt tokens per second (`prompt_tokens / TTFT`, median of 8, cold cache):

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,413 | 1,598 | 3.39x |
| 8K tokens | 6,733 | 4,693 | 1.43x |
| 16K tokens | 6,933 | 4,388 | 1.58x |
| 32K tokens | 6,790 | 5,271 | 1.29x |

8-bit (UD-Q8_K_XL). Writing:

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Summary | 211.0 | 119.9 | 1.76x |
| Math | 209.8 | 136.6 | 1.54x |
| File edit | 199.5 | 126.6 | 1.58x |
| JSON | 192.7 | 129.2 | 1.49x |
| Code | 190.8 | 126.3 | 1.51x |
| Reasoning | 173.1 | 122.8 | 1.41x |
| Chat | 162.5 | 106.2 | 1.53x |
| Prose | 160.9 | 106.6 | 1.51x |
| **Weighted average** | **186.0** | **122.5** | **1.52x** |

Reading:

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,813 | 956 | 5.03x |
| 8K tokens | 6,088 | 3,174 | 1.92x |
| 16K tokens | 6,606 | 5,787 | 1.14x |
| 32K tokens | 6,390 | 6,354 | 1.01x |

[The run before that](bench-results/2026-12-21-betterbench-qwen4/README.md), 8-bit only, with an older version: writing 172.0 tok/s, reading 4,435 to 5,680 tok/s.

## NemoChonk Nano 95B: side by side with Avalon-TP on the same PC

2026-12-20, BetterBench v26.12.2.2 `--quick`, both engines one after the other on the RX 7900 XTX / Ryzen 9 9950X3D PC, same model file,
context 262,144, low reasoning effort. Pyroclast 0.2.0 ([runs](bench-results/v0.2.0/README.md)) wrote 1.74 times as fast and read 2.63 to 4.90 times
as fast. It ran on 2026-12-21; Avalon-TP ran the day before, before the graphics card's power limit was lowered, which can only have helped it.
[Old against new version](bench-results/2026-12-20-betterbench-faster/README.md) ·
[Settings, caveats and raw results](bench-results/2026-12-20-betterbench-same-pc/README.md).

Writing, tokens per second (median of 5 passes):

| Task | Pyroclast | Avalon-TP<br>DFlash2 drafts | Avalon-TP<br>MTP drafts | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| File edit | 216.4 | 125.1 | 113.3 | 1.73x |
| Math | 210.8 | 126.7 | 115.7 | 1.66x |
| JSON | 209.2 | 118.1 | 111.3 | 1.77x |
| Code | 196.8 | 111.9 | 108.1 | 1.76x |
| Summary | 181.8 | 116.6 | 112.4 | 1.56x |
| Reasoning | 180.7 | 94.6 | 104.5 | 1.73x |
| Prose | 170.5 | 104.2 | 98.9 | 1.64x |
| Chat | 161.3 | 82.8 | 85.3 | 1.89x |
| **Weighted average** | **191.9** | **110.0** | **107.4** | **1.74x** |

Reading, prompt tokens per second (`prompt_tokens / TTFT`, median of 8, cold cache):

| Prompt | Pyroclast | Avalon-TP<br>blocks of 16,384 | Avalon-TP<br>blocks of 4,096 | Pyroclast against<br>the faster one |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 4,011 | 721 | 818 | 4.90x |
| 8K tokens | 4,767 | 1,477 | 1,176 | 3.23x |
| 16K tokens | 4,791 | 1,814 | 1,330 | 2.64x |
| 32K tokens | 4,682 | 1,783 | 1,311 | 2.63x |

Everything below was measured with NemoChonk, before version 0.2.0.

## Own benchmark: 2026-12-20, after the first speedup

[Full run](bench-results/2026-12-20-pyroclast-xtx-193756/README.md) ·
[results.json](bench-results/2026-12-20-pyroclast-xtx-193756/results.json) ·
[outputs.jsonl](bench-results/2026-12-20-pyroclast-xtx-193756/outputs.jsonl) ·
[what made it faster](bench-results/2026-12-20-skip-zeros/README.md)

Same machine, model and settings as the earlier runs below; 4,839 of 14,336 experts in VRAM at start.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 44 | 291.0 (282.1-357.7) | 176.0 (160.2-181.2) | 0.17 | 0/3 | 3 |
| prompt-4k | 4,096 | 3,974.4 (3,961.7-3,990.3) | 149.9 (147.9-152.4) | 1.06 | 0/3 | 3 |
| prompt-16k | 16,360 | 3,839.3 (3,816.3-3,906.5) | 145.4 (144.3-151.6) | 4.28 | 2/3 | 3 |

Sanity checks: **12/12**.

## Earlier run: 2026-12-20, with pictures, JSON answers and penalties

[Full run](bench-results/2026-12-20-pyroclast-xtx-020804/README.md) ·
[results.json](bench-results/2026-12-20-pyroclast-xtx-020804/results.json) ·
[outputs.jsonl](bench-results/2026-12-20-pyroclast-xtx-020804/outputs.jsonl)

Same machine, model and settings as the earlier run below; 4,746 of 14,336 experts in VRAM at start.

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 45 | 230.8 (223.5-282.7) | 153.8 (137.1-154.4) | 0.23 | 2/3 | 3 |
| prompt-4k | 4,097 | 3,442.3 (3,433.6-3,473.5) | 146.0 (139.3-147.5) | 1.22 | 0/3 | 3 |
| prompt-16k | 16,361 | 3,734.0 (3,609.8-3,753.2) | 133.8 (126.0-134.4) | 4.41 | 2/3 | 3 |

Sanity checks: **12/12**. Pictures and a 250K-token chat were measured by hand:
[notes](bench-results/2026-12-20-pictures-and-long-chat/README.md).

## Earlier run: 2026-12-20, before pictures, JSON answers and penalties

[Full run](bench-results/2026-12-20-pyroclast-xtx-010720/README.md) ·
[results.json](bench-results/2026-12-20-pyroclast-xtx-010720/results.json) ·
[outputs.jsonl](bench-results/2026-12-20-pyroclast-xtx-010720/outputs.jsonl)

- Machine: AMD Radeon RX 7900 XTX (24 GB), AMD Ryzen 9 9950X3D, 96 GB RAM, Windows 11
- Model: NemoChonk Nano 95B A7B (MXFP4_MOE), context 524,288, 4,735 of 14,336 experts in VRAM at start
- Server already running (warm expert cache), loopback, one request at a time (the server is serial)
- Performance: greedy (temperature 0), `reasoning_effort: low`, seeds 1-3, 512-token output cap, 3 rounds per case

| Case | Prompt tokens | Read tok/s (median, min-max) | Decode tok/s (median, min-max) | TTFT s (median) | Capped | n |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| short | 43 | 233.4 (230.1-278.1) | 154.0 (141.2-162.1) | 0.20 | 2/3 | 3 |
| prompt-4k | 4,095 | 3,466.2 (3,464.5-3,473.0) | 143.8 (141.1-155.4) | 1.22 | 1/3 | 3 |
| prompt-16k | 16,359 | 3,688.5 (3,683.3-3,701.2) | 138.7 (135.2-139.6) | 4.47 | 2/3 | 3 |

Sanity checks: **12/12** (instruction 4/4, retrieval 4/4 at 4K and 16K, tool calls 4/4).

## BetterBench --quick (same benchmark as the Avalon-TP card)

The benchmark behind chaples55's
[Avalon-TP card](https://github.com/chaples55/Avalon-TP/blob/main/media/nemochonk-betterbench-card.png),
run unchanged against Pyroclast on 2026-12-20, before the speedup: [GGZ14/BetterBench](https://github.com/GGZ14/BetterBench)
v26.12.2.2, `--quick` (1 warmup + 5 passes per category), corpus v1.0, T=0.7, top_p 0.95, top_k 20,
cold prefix cache (unique nonce per prompt; measured `cached_tokens` = 0 on every decode run here),
decode + prefill phases, MXFP4_MOE weights.

| Category | Pyroclast (1x RX 7900 XTX) | Avalon-TP 1x RX 7900 XT | Avalon-TP 2x RX 7900 XT TP |
| --- | ---: | ---: | ---: |
| JSON | 184.0 | 111.7 | 156.5 |
| File Edit | 183.1 | 103.3 | 159.5 |
| Math | 185.9 | 109.0 | 167.7 |
| Code | 167.5 | 88.3 | 166.5 |
| Summary | 186.0 | 109.6 | 163.0 |
| Prose | 150.6 | 84.8 | 141.4 |
| Reasoning | 160.9 | 91.3 | 125.7 |
| Chat | 139.1 | 82.0 | 129.4 |
| **Weighted decode** | **169.5 tok/s** | 95.5 tok/s | 152.0 tok/s |

Weights: code 30%, reasoning 20%, prose 15%, json 15%, file_edit 10%, summarization 10%
(math and chat unweighted), identical on both cards. Weighted TTFT p50 232 ms vs his 835 ms
(1x MXFP4_MOE). End-to-end prefill (`prompt_tokens / TTFT`, cold cache), Pyroclast:
**2,654 / 3,588 / 3,779 / 3,712 tok/s** at 2k/8k/16k/32k; his 1x MXFP4_MOE: 829 / 1,172 / 1,336 / 1,327.
tok/update by category here: 1.64-2.31 (his weighted: 2.56). 21 of 40 decode runs stopped at
`max_tokens` still reasoning (52%).

Evidence: [run folder](bench-results/2026-12-20-betterbench-quick/README.md) with `results.json`
(every pass), BetterBench's `results.html`, and the [config used](bench-results/2026-12-20-betterbench-quick/config.json).

### Setup: this run (Pyroclast)

- PC: AMD Radeon RX 7900 XTX 24 GB (gfx1100, Windows driver 32.0.32031.5009), AMD Ryzen 9 9950X3D,
  96 GB RAM, WD_BLACK SN850X 2 TB SSD, Windows 11 (build 26300), ROCm 10.2.0 (`..\rocm-10.2`).
  No other engine running; the server was already up and warm (expert cache evolving normally).
- Server: `target\release\pyroclast.exe serve` with no flags - ports 8083/8082, context 524,288,
  prompt chunk 16,384, 16 CPU threads, 16 expert swaps, draft guessing 3, copy guessing 7,
  `--park` 8 GiB. 4,735 of 14,336 experts in VRAM at bench start; the rest page-locked in RAM.
- Model: `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` GGUF shards (29.13 + 20.58 GiB),
  draft head auto-detected next to it: `NemoChonk-MTP\mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.29 GiB).
- Client: BetterBench cloned from GGZ14/BetterBench at v26.12.2.2 (commit `a8269df`), installed with
  `pip install -e .` (Python 3.12.8, numpy 2.5.3), run from that clone on the same PC. Corpus hash
  recorded in `results.json`: `e332dceff176d033` (corpus v1.0). `PYTHONIOENCODING=utf-8` is needed
  on Windows or the final markdown summary crashes on a non-cp1252 character (results are written first).

Reproduce it (server already running, its own results folder as `--out`):

```powershell
git clone https://github.com/GGZ14/BetterBench.git
cd BetterBench; pip install -e .; cd ..
$env:PYTHONIOENCODING = 'utf-8'
betterbench run --endpoint http://127.0.0.1:8083/v1 `
  --model NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE `
  --quick --decode --prefill `
  --config ..\Pyroclast\docs\bench-results\2026-12-20-betterbench-quick\config.json `
  --note engine=Pyroclast --note "gpu=1x RX 7900 XTX 24GB" --note "cpu=Ryzen 9 9950X3D" `
  --note quant=MXFP4_MOE --note ctx=524288 --note draft="own MTP head + copy guessing" `
  --no-update-check --out ..\Pyroclast\docs\bench-results\2026-12-20-betterbench-quick\results.json
```

The config file only sets `"prefill_depths": [2000, 8000, 16000, 32000]` (his card's depths);
everything else is BetterBench's default config. Drop `--quick` for the default 20 passes.

### Setup: his card (Avalon-TP, from its README)

- PC: 1x or 2x AMD Radeon RX 7900 XT 20 GB (gfx1100), Threadripper 2920X, 128 GiB DDR4, ROCm 10.2.
- Server: his `llama-server` fork with `-m NemoChonk-Nano-MXFP4_MOE.gguf` (51.0 GiB trunk),
  `-c 262144 -ctk q8_0 -ctv q4_0 -b 4096 -ub 4096 -fa on -ngl 99 -cmoe --parallel 1`,
  `--cache-ram 16384 --ctx-checkpoints 8 --cache-ram-park-checkpoints 2`, and native RDNA3 GPU
  DFlash2 (`--spec-type draft-dflash`, `Q4_0_Q8cb` head 794 MiB, `LLAMA_DFLASH_HEAD_Q4=1`,
  `LLAMA_DFLASH_CONF=0.20`, 65k Tekken draft vocab, `--spec-draft-n-max 7`); for 1x GPU the
  tensor-parallel variables are omitted and `HIP_VISIBLE_DEVICES=0`. Dynamic RAM expert cache:
  86.9% hit rate on the 1x MXFP4_MOE panel.
- Client: same BetterBench v26.12.2.2 `--quick`, corpus v1.0, T=0.7, cold prefix cache.

### Caveats

- Different hardware (XTX vs XT: more compute units, VRAM and bandwidth; 9950X3D vs Threadripper
  2920X) and unpaired in time. BetterBench's own warning applies: cross-machine deltas mix
  hardware, engine and run-day drift. This says Pyroclast on this PC is faster than Avalon-TP on
  that PC; it does not isolate the engine difference.
- `--quick` is 5 passes per category - BetterBench calls it too thin to publish or compare stacks
  with. The numbers above are a smoke comparison in his format, not a verdict.
- Reasoning effort may differ: BetterBench does not set it. Pyroclast's default is low, the model's chat template
  (which Avalon-TP uses) defaults to high, and the card does not say. In the same-PC runs above the effort made little difference.
- No concurrency sweep on either card (Pyroclast serves one request at a time by design).
- Context differs: 524,288 here vs 262k there; the swept depths (2k-32k) are the same.

## How to read these numbers

- **Read tok/s** is the server's own `prompt_n / prompt_ms`: freshly read prompt tokens only. Tokens
  reused from an earlier conversation never enter the numerator, and every request record carries its
  `cached_tokens` count. For the `short` case the prompt is 43 tokens, so the rate mostly measures
  fixed per-request cost, not reading speed.
- **Decode tok/s** is `(predicted_n - 1) / predicted_ms`, the same figure the server reports as
  `predicted_per_second`. It includes reasoning and answer tokens verified by the model, including
  accepted drafts.
- **Capped** counts requests that reached the 512-token cap still writing. Capped requests stay in
  the speed summaries (the cap is the workload) but would fail a sanity answer.
- Decode falls as context grows (154 to 139 tok/s between a 43-token and a 16,359-token prompt):
  more experts leave VRAM and the KV cache grows. Prompt reading gets faster per token on longer
  prompts because the fixed cost is spread out.
- In ordinary chats the draft head and repeated-text guessing accept more tokens per pass, so decode
  is often higher than in this greedy run; how much depends on how predictable the text is (code
  rewrites guess best). `pyroclast tune` and `pyroclast same` measure that separately.

## Protocol `pyroclast-bench-v1`

`tools/bench.py` sends the workload through the OpenAI-compatible API, streaming, concurrency 1:

1. One warm-up request (excluded from all summaries).
2. Performance: `short`, `prompt-4k`, `prompt-16k`, three rounds each, output cap 512.
   The long prompts are synthetic numbered records (289 records ≈ 4,095 tokens, 1,165 records ≈
   16,359 tokens with this tokenizer; actual counts are recorded per request).
3. Twelve sanity checks: 4 instruction (exact text / JSON answers), 4 retrieval (a value hidden in
   4K or 16K of records at a known position), 4 tool calls (one named function, exact arguments).

Every prompt starts with a per-run marker (`[case <nonce> ...]`). Without it, a repeated prompt
would be served from the conversation cache and the read rate would measure the cache, not the
engine. The warm expert cache is never reset: it is part of how the engine runs, it evolves during
the run, and the VRAM expert count is recorded at the start.

Each run writes `docs/bench-results/<date>-pyroclast-<gpu>-<time>/` with `results.json`
(one record per request, plus summaries and the sanity score), `outputs.jsonl` (the answers) and a
`README.md` with the table above.

## Run it yourself

Only one engine fits on the GPU, so stop Strata/Avalon first, then:

```powershell
..\start-pyroclast.bat                       # or: pyroclast serve
python tools\bench.py --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 9 9950X3D (16-core)" --ram-gib 96
python tools\bench.py --skip-sanity          # quick speed check only
```

Options: `--base` (default `http://127.0.0.1:8083`), `--rounds`, `--out`. The runner refuses to
measure a server that is not a ready Pyroclast (`/health`).

For engine-internal checks without HTTP there is also `pyroclast bench [--pp N] [--tg N]
[--rounds N]`, which reads Pyroclast's own source as the prompt text, and `pyroclast profile`
(per-kernel decode times).

## Limits

- One machine, one GPU, one build per run. Numbers from another computer are another run, not a
  correction to this table.
- Greedy sampling at temperature 0: real chats at temperature 0.7 write different text and guess at
  different rates.
- The server answers one request at a time, so there is no concurrency throughput to report;
  additional clients queue.
- Model files are not hashed by the runner (the server does not report their paths); record the
  model folder and file sizes by hand when publishing a run from another machine.
