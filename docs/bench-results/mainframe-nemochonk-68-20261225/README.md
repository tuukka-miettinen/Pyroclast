# NemoChonk on Mainframe after upstream PR #68

[Previous build](https://github.com/tuukka-miettinen/Pyroclast/commit/400112f0e7fbb1b8667ec05a94dde64c2e3ab977) and [merged build](https://github.com/tuukka-miettinen/Pyroclast/commit/7e56a5d50142ce907d154ee9f197b4dee644d61a) both identify as 0.5.11. The merge includes the subsequent [NemoChonk changes](https://github.com/AlienTekOrigin/Pyroclast/pull/68) and the [18 GiB threshold](https://github.com/AlienTekOrigin/Pyroclast/commit/8984cd66852922b986c9b7e92bc5549cfc101f8e).

With the saved Mainframe profile, median generation was 4.1% faster for short prompts and 5.8% faster after 4K. At 16K the median fell 1.8%. Prompt processing changed by less than 1% at both lengths. Three rounds per case are a small sample, especially for the 16K result.

## Three rounds with one client

Rates are medians in tokens per second. Higher is better for rates and lower is better for time to first token. The last column compares the two medians.

| Measure | Before | Merged | Change |
| --- | ---: | ---: | ---: |
| Short decode | 123.8 | 128.9 | +4.1% |
| 4K decode | 118.3 | 125.2 | +5.8% |
| 16K decode | 117.5 | 115.4 | -1.8% |
| 4K prefill | 4,012.9 | 3,987.5 | -0.6% |
| 16K prefill | 4,476.4 | 4,446.5 | -0.7% |
| Short time to first token, s | 0.303 | 0.308 | +1.9% |
| 4K time to first token, s | 1.053 | 1.066 | +1.3% |
| 16K time to first token, s | 3.701 | 3.731 | +0.8% |

The [before requests](before/results.json) and [merged requests](merged/results.json) include input and output lengths, cached tokens and finish reasons. Both runs passed all 12 instruction, retrieval and tool checks. Of nine timed requests, 4 reached the 512-token generation cap before the merge and 3 after. Each run started a fresh server and made one warmup request. Different generated answers and expert cache histories can affect timings. These samples cover a single client with eight slots available.

## What changed

Both runs used the same saved [expert profile](../../../LINUX.md#expert-placement-and-repeatability). That overrides the new built-in ranking, so this comparison does not measure the [upstream gain on first startup](../2026-12-25-nemochonk-first-words/README.md).

The new MTP projection searches 131,072 tokens for a single guess on this 24 GiB GPU. Its 204 MiB MXFP4 copy left space for 4,830 experts at startup, down from 4,894 with the same server options. Multiple proposal rows still share the 32,768-token Q8 projection. The target model verifies both kinds of guesses.

## Conditions

The machine has an RX 7900 XTX (gfx1100, 24 GiB, 283 W cap), Ryzen 7 5700X (AVX2), 96 GiB DDR4-2133 and a Samsung 980 PRO. Both release builds used Rust 1.99.1, Clang 21.1.8 and ROCm 7.1 on Ubuntu 26.04.1. The [model manifest](../mainframe-upstream-0511-20261225/model-files.json) lists the NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE files and MTP draft. Both servers ran on loopback ports 18083 and 18082, one process at a time. Both used huge pages, FP16 KV and the same agent profile. Its SHA-256 is in [checks.json](checks.json).

```text
serve --bind 127.0.0.1 --port 18083,18082 --model nemochonk
      --ctx 524288 --checkpoints 64 --threads 8 --reserve 2 --chunk 16384
      --prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --prefill-flush-events 32
      --prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on
      --memory 320 --belt 3 --parallel 8 --swaps 32
```

[tools/bench.py](../../../tools/bench.py) ran with `--rounds 3 --pause-seconds 1`. The client used the same marker `a68c1225` on both fresh servers. Case and round suffixes still differed within each run. The previous build ran first. Pauses are excluded from request timings. The server paced work at a 77 °C hotspot target and a separate guard sampled all three GPU sensors about ten times per second with a 90 °C cutoff.

## Verification

* The release suite passed 258 tests and skipped 10 optional tests. Four optional tests ran separately for 10 successful executions across installed model files. All 52 Python tests and the release check for all Cargo targets passed.
* With the built-in ranking, `check --at 60,3000 --n 12` matched all 24 top tokens. Decode widths 2 through 8 produced bit-identical scores at both positions.
* With the saved profile, `same --at 5000 --n 200` matched the control for all 600 tokens at temperatures 0, 0.7 and 1. The eight-slot run with `--parallel 8 --at 160,5000 --n 104` matched all 1,304 tokens from solo controls, including interrupted requests. These comparisons used `--swaps 0` within the merged build. The sample text came from `git show ba544c2:src/engine.rs ba544c2:src/nemochonk/graph.rs`.
* The merged server passed 50 API checks plus the concurrency, batched Responses, batched tools and Hermes suites. Only the test ports changed in the API test script.
* Six existing gfx1100 GPU functions changed and one was added. None of those seven spilled vector registers. The other ten GPU code objects retained identical instructions and read-only data. I also compiled the NemoChonk kernels for gfx1030, gfx1101, gfx1150, gfx1200 and gfx1201. The affected kernels showed no vector register spills on those targets. Only gfx1100 ran on hardware.
* The highest readings across these runs were 88 °C at the junction, 60 °C at the edge and 82 °C in memory. The Linux HIP runtime reported `SharedSignalPool` warnings on CLI exit. Those processes returned success and released the GPU.

[Checks and temperatures](checks.json) include executable hashes, compiler checks, sensor peaks and token counts.
