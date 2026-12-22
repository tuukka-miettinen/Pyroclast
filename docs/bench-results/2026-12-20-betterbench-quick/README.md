# BetterBench --quick run - Pyroclast, 2026-12-20

Same benchmark and settings as the card in
[chaples55/Avalon-TP](https://github.com/chaples55/Avalon-TP/blob/main/media/nemochonk-betterbench-card.png):
BetterBench v26.12.2.2, `--quick` (1 warmup + 5 passes per category), corpus v1.0, T=0.7, top_p 0.95,
top_k 20, cold prefix cache (unique nonce per prompt), MXFP4_MOE model. Phases: decode + prefill
(depths 2k/8k/16k/32k, see [config.json](config.json)); no concurrency sweep, like his card.
Raw evidence: [results.json](results.json) (every pass), [results.html](results.html) (BetterBench's own report).

## Machine (different from his - read the comparison with that in mind)

| | This run | His card (1x GPU panel) |
| --- | --- | --- |
| Engine | Pyroclast (own MTP draft head + copy guessing) | Avalon-TP (native RDNA3 DFlash2) |
| GPU | 1x Radeon RX **7900 XTX** 24 GB | 1x Radeon RX **7900 XT** 20 GB |
| CPU | Ryzen 9 9950X3D | Threadripper 2920X |
| OS / runtime | Windows 11, ROCm 10.2 | ROCm 10.2 (OS not stated on card) |
| Context | 524,288 | 262k, KV q8_0/q4_0 |
| Expert cache | ~4,800 of 14,336 experts in VRAM, rest in page-locked RAM | dynamic RAM expert cache, 86.9% hit |

## Results

Per-category decode medians (tok/s), 5 passes each:

| Category | Pyroclast (XTX) | Avalon-TP 1x XT MXFP4 | Avalon-TP 2x XT TP MXFP4 |
| --- | ---: | ---: | ---: |
| JSON | 184.0 | 111.7 | 156.5 |
| File Edit | 183.1 | 103.3 | 159.5 |
| Math | 185.9 | 109.0 | 167.7 |
| Code | 167.5 | 88.3 | 166.5 |
| Summary | 186.0 | 109.6 | 163.0 |
| Prose | 150.6 | 84.8 | 141.4 |
| Reasoning | 160.9 | 91.3 | 125.7 |
| Chat | 139.1 | 82.0 | 129.4 |
| **Weighted decode** | **169.5** | **95.5** | **152.0** |

Weights: code 30%, reasoning 20%, prose 15%, json 15%, file_edit 10%, summarization 10%
(math and chat unweighted), same as his card.

- Weighted TTFT p50: 232 ms (his 1x MXFP4: 835 ms)
- Prefill, end-to-end prompt tokens / TTFT, cold cache: **2,654 / 3,588 / 3,779 / 3,712 tok/s**
  at 2k/8k/16k/32k (his 1x MXFP4: 829 / 1,172 / 1,336 / 1,327)
- tok/update: 1.64-2.31 by category (his weighted: 2.56) - Pyroclast guesses fewer tokens per pass
  but each pass is cheaper here
- 21 of 40 decode runs stopped at max_tokens still reasoning (52%), as on his runs a thinking model
  spends much of a --quick pass thinking; decode tok/s counts those tokens either way

## Caveats

- `--quick` is 5 passes per category. BetterBench itself calls this too thin to publish or to
  compare stacks with; treat it as a smoke comparison, not a verdict. A publishable run needs the
  default 20 passes.
- Unpaired in time and on different hardware: XTX vs XT (more compute units, more VRAM, more
  bandwidth) and a much newer CPU. BetterBench's own warning applies - cross-machine deltas mix
  hardware, engine and run-day drift.
- No concurrency sweep: Pyroclast serves one request at a time by design, so there is no
  concurrency throughput to report.

## Reproduce it

Setup details for both sides (Pyroclast server launch and defaults, model files, his Avalon-TP
launch config) are in [the older runs](../../benchmarks/older-runs.md#betterbench---quick-same-benchmark-as-the-avalon-tp-card).
Short version:

```powershell
# server: pyroclast.exe serve (defaults), model and draft head next to the repo under ..\models
git clone https://github.com/GGZ14/BetterBench.git   # v26.12.2.2, commit a8269df
cd BetterBench; pip install -e .; cd ..
$env:PYTHONIOENCODING = 'utf-8'   # Windows console fix for the final summary print
betterbench run --endpoint http://127.0.0.1:8083/v1 `
  --model NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE `
  --quick --decode --prefill --config ..\Pyroclast\docs\bench-results\2026-12-20-betterbench-quick\config.json `
  --note engine=Pyroclast --note "gpu=1x RX 7900 XTX 24GB" --note "cpu=Ryzen 9 9950X3D" `
  --note quant=MXFP4_MOE --note ctx=524288 --note draft="own MTP head + copy guessing" `
  --no-update-check --out ..\Pyroclast\docs\bench-results\2026-12-20-betterbench-quick\results.json
```

Corpus hash of this run (`results.json`): `e332dceff176d033`. Drop `--quick` for the default
20 passes per category.
