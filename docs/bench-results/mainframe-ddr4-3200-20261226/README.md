# Mainframe NemoChonk performance on 26–27 December 2026

**Faster RAM helped the first token.** At 3200 MT/s the wait on a short prompt fell from 308 ms to 255 ms on the same executable. The initial 9.4% drop in generation after a 16K prompt [did not repeat](#why-did-generation-slow-down-after-16k). At the same 77 °C target the follow-up reached 116.2 tok/s, close to the 2133 baseline of 115.4.

**For several agents, [keep `--parallel 8`](#eight-clients-on-062).** On the same 0.6.2 binary it handled 43.3% more tokens per second than upstream’s `--slots 8` scheduler at the normal 81 °C target and 31.9% more at 77 °C. With one short prompt, upstream’s scheduler started the reply 46–47 ms sooner.

**[0.5.11 to 0.6.21](#final-build-0621) at DDR4-3200.** At the service’s 81 °C target, generation after 16K went from 142.4 to 155.5 tok/s (+9.2%). Eight clients together went from 294.1 to 282.7 tok/s (-3.9%). Prefill changed by -0.4% at 4K and -0.6% at 16K. The [paired 0.6.2 test](#upstream-062-at-ddr4-3200) gives a second comparison against the same starting point.

**How to read the comparisons.** The RAM test keeps the executable fixed and compares two boots. The build tests keep RAM at 3200 MT/s and use the same scheduler. The scheduler test uses two modes of one executable. Rates are tokens per second unless marked otherwise. Higher rates help. Lower time to first token (TTFT) means a shorter wait for the first streamed token, which can include reasoning.

## DDR4-2133 to DDR4-3200

The Ryzen 7 5700X has two mixed kits totaling 96 GiB, with 48 GiB on each channel. [The previous inventory](../mainframe-ddr4-20261225/README.md#1-record-a-baseline) identifies the four dual-rank modules. Firmware now reports **3200 MT/s on all four**. Timings were left on their base settings according to the operator. The active CAS latency was not measured.

The [1 GiB sequential read test](../mainframe-ddr4-20261225/read.rs) rose from [28.66](../mainframe-ddr4-20261225/read-2133.txt) to [42.05 GB/s](read-3200.txt) with four workers. Each cell below is the median of two runs. Each run drops its warm-up, then takes the median of seven scans. Rates are decimal GB/s and reflect this CPU workload, with checksums verified on every scan.

| Read rate (GB/s) | 2133 | 3200 | Change |
| --- | ---: | ---: | ---: |
| 1 worker | 26.84 | 35.34 | +31.6% |
| 4 workers | 28.66 | 42.05 | +46.7% |
| 8 workers | 27.14 | 39.13 | +44.2% |

The application test reran the exact [0.5.11 executable from 25 December](https://github.com/tuukka-miettinen/Pyroclast/commit/7e56a5d50142ce907d154ee9f197b4dee644d61a) at 3200. The [2133 reference](../mainframe-nemochonk-68-20261225/merged/results.json) has three timed requests per prompt size. The 3200 column pools nine per size across three server launches ([first](ram-1/results.json), [second](ram-2/results.json), [third](ram-3/results.json)).

| Same executable | 2133 | 3200 | Change |
| --- | ---: | ---: | ---: |
| Short first token (ms) | 308.4 | 254.8 | -17.4% |
| 4K first token (ms) | 1,066.3 | 1,005.8 | -5.7% |
| 16K first token (ms) | 3,730.7 | 3,600.7 | -3.5% |
| 4K prefill | 3,987.5 | 4,200.6 | +5.3% |
| 16K prefill | 4,446.5 | 4,577.5 | +2.9% |
| Short decode | 128.9 | 131.7 | +2.2% |
| 4K decode | 125.2 | 120.9 | -3.4% |
| 16K decode | 115.4 | 104.5 | -9.4% |

**The most consistent improvement was the wait for output.** A short request started about 54 ms sooner. At 4K the wait fell by 61 ms, and at 16K it fell by 130 ms. Every measured first token at 3200 arrived sooner than the fastest one at 2133 for its prompt size. NemoChonk splits work between the CPU and GPU. A 47% gain on a CPU memory scan therefore need not yield a similar gain in prefill.

**Generation was mixed.** After a 16K prompt the observed ranges were 112.2–124.5 tok/s at 2133 and 89.2–108.8 at 3200. The requests used the same markers, seed and temperature, but output lengths changed. Three of nine outputs reached 512 tokens at 2133, compared with 15 of 27 at 3200. Generated tokens affect expert selection and draft acceptance. These timings describe the runs, with one boot per memory setting. They cannot isolate the effect of RAM frequency on a fixed sequence of generated tokens. No comparable inference benchmark was captured at 2933.

[Response hashes](output-digests.json) matched across boots for just two of the nine standard prompts. Both were short. For the first, the 2133 result was 122.0 tok/s and the median at 3200 was 144.0 (+18.0%). For the other, it was 130.1 versus 131.7 (+1.3%). That gap between cases is another reason to avoid a single generation multiplier. The file contains hashes and token counts only.

[System memory snapshots](memory.json) show similar headroom across launches. At 3200 Linux reported 40.1–40.2 GiB available just before the standard benchmark and about 39.6 GiB after, with zero swap used at both points. At 2133 it reported 39.8 GiB before and 39.3 GiB after. The snapshots support testing memory speed before buying more capacity for this workload. These system-wide snapshots do not measure peak usage.

The kernel log showed no machine-check or memory error reports during the tests. Mixed kits still need a dedicated memory test at 3200. The benchmarks do not certify memory stability. The earlier Memtest86+ run was at 2933. Check [stability at the current settings](../mainframe-ddr4-20261225/README.md#4-check-stability) before changing timings again.

### What about tighter timings at 3200?

This comparison changed the data rate. We have no measured result for two sets of timings at the same rate. For that experiment, record the active timings in firmware and test the current 3200 settings for stability first. Keep the executable, model, profile, temperature target and prompt markers fixed. Repeat the service test after each boot and compare the normal settings again at the end. A small gain is hard to distinguish from run-to-run variation if the responses or accepted draft counts change.

### Why did generation slow down after 16K?

Pyroclast can verify several guesses in one model pass. Generation gets faster if each pass takes less time or if it emits more tokens. On the 3200 boot each pass took longer in **all three** 16K cases. Only the second case also accepted fewer draft tokens.

| 16K round | Accepted drafts, 2133 → 3200 | Tokens/pass | Approx. ms/pass | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 248 → 252 | 1.94 → 1.97 | 15.5 → 18.7 | 124.5 → 105.2 |
| 2 | 225 → 172 | 1.78 → 1.51 | 15.4 → 16.8 | 115.4 → 89.9 |
| 3 | 199 → 218 | 1.64 → 1.74 | 14.6 → 16.6 | 112.2 → 104.7 |

Each row compares the same prompt and seed. The 3200 column takes the median for that round across three launches. The main table pools all nine 3200 requests, which gives a slightly different median. The [server counters](decode-diagnostics.json) include tokens per pass rounded to two decimals. The estimate for milliseconds per pass divides total decode time by the inferred pass count. It includes CPU work, GPU work and any wait for cooling.

The engine [adjusts its use of drafts](https://github.com/tuukka-miettinen/Pyroclast/blob/7e56a5d50142ce907d154ee9f197b4dee644d61a/src/engine.rs#L1359-L1366) based on recent timing. Its [temperature controller](https://github.com/tuukka-miettinen/Pyroclast/blob/7e56a5d50142ce907d154ee9f197b4dee644d61a/src/thermal.rs) can pause generation even below the independent safety cutoff. The original runs recorded peak temperatures, so they cannot tell us how much time each spent waiting.

#### Check with the same RAM and executable

At DDR4-3200 I reran the original 0.5.11 benchmark, changing only `PYROCLAST_HOTSPOT_C` between launches. I kept the 1 s pauses, the same prompt marker and the 90 °C safety stop. Each launch ran the standard client with 12 sanity checks, without the eight-client groups. The order was [81](probe-81a/results.json), [77](probe-77a/results.json), [77](probe-77b/results.json), [81](probe-81b/results.json). Each cell pools six requests per prompt size.

| Only the pacing target changes | 77 °C | 81 °C | Change |
| --- | ---: | ---: | ---: |
| 4K prefill | 4,290.8 | 4,400.8 | +2.6% |
| 16K prefill | 4,649.0 | 5,065.8 | +9.0% |
| Short decode | 138.6 | 155.8 | +12.5% |
| 4K decode | 124.9 | 153.1 | +22.6% |
| 16K decode | 116.2 | 131.5 | +13.1% |

**The 16K slowdown did not repeat.** The 77 °C replay came within 1% of the 2133 baseline using the same build and pacing. Moving to the service’s 81 °C target at 3200 raised median 16K generation by 13.1%. Across all four replays the highest junction reading was 87 °C and all 48 sanity checks passed.

For the first 16K prompt, all four launches produced the same response hash and 512 tokens, with 252 of 414 draft tokens accepted. At 77 °C they generated 119.7 and 117.6 tok/s. At 81 °C they generated 157.9 and 154.5 tok/s. With identical output and 1.97 tokens per pass, the estimated time per pass fell from 16.43–16.72 to 12.45–12.73 ms. Seven of the nine response hashes matched between targets in each pair.

The second 16K prompt also produced the same answer across targets, but the engine accepted 172 drafts at 77 °C and 199 at 81 °C. The third answer differed. This explains why looking only at response length or peak GPU temperature can mislead. The [diagnostics](decode-diagnostics.json) include junction samples summarized inside the decode interval. To allow for whole-second server timestamps, the sample window starts one second after the earliest possible decode start and ends at the earliest logged finish.

**Keep the service’s existing 81 °C target.** The target is a software setting. It does not cap the instantaneous temperature. The experiment shows that pacing can move generation speed by more than the original difference between boots. It cannot say exactly how much pacing contributed on the older boot. We have no consistent evidence that DDR4-3200 reduced generation speed.

## Final build 0.6.21

[Upstream 0.6.21](https://github.com/AlienTekOrigin/Pyroclast/commit/28c1cb01cd1de74dbe84c995081b0a5be469a109) added the [OpenCode setup page](../../USAGE.md#opencode) during the tests. I built the [final merge](https://github.com/tuukka-miettinen/Pyroclast/commit/cc98142e8d70dee3677b587a6cd87549c81d85f7) on Mainframe. The diff from 0.6.2 leaves the inference source, GPU kernels and benchmark tools unchanged. The compiled GPU instructions for all 3,458 exported functions in 14 gfx1100 objects matched. Some symbol and string tables differed.

I repeated the 81 °C service test at DDR4-3200 with `--parallel 8`, four-second pauses and the same model, profile and markers. The [first](upstream-0621/paced-final-1/summary.json) and [second](upstream-0621/paced-final-2/summary.json) launches ran after the paired [0.5.11 and 0.6.2 comparison](#upstream-062-at-ddr4-3200). This table reuses those earlier controls. It pools six requests per prompt size or six groups of eight clients for each build.

| Service pacing at 3200 | 0.5.11 | 0.6.2 | 0.6.21 | 0.6.21 vs 0.5.11 |
| --- | ---: | ---: | ---: | ---: |
| 1K code first token (ms) | 529.8 | 528.4 | 528.1 | -0.3% |
| Short first token (ms) | 250.8 | 250.4 | 250.8 | 0.0% |
| 4K first token (ms) | 953.8 | 958.7 | 962.6 | +0.9% |
| 16K first token (ms) | 3,302.3 | 3,315.5 | 3,327.2 | +0.8% |
| 4K prefill | 4,400.3 | 4,409.0 | 4,380.5 | -0.4% |
| 16K prefill | 4,991.8 | 4,968.9 | 4,961.5 | -0.6% |
| Short decode | 157.6 | 159.1 | 159.8 | +1.4% |
| 4K decode | 159.9 | 157.2 | 157.4 | -1.6% |
| 16K decode | 142.4 | 152.5 | 155.5 | +9.2% |
| Eight clients combined | 294.1 | 282.1 | 282.7 | -3.9% |
| All eight started (ms) | 457.4 | 463.6 | 448.8 | -1.9% |
| Longest stream gap (ms) | 46.1 | 47.3 | 47.2 | +2.3% |

**Repeatability.** Both 0.6.21 launches had a median of 155.5 tok/s after 16K. The corresponding eight-client totals were 276.9 and 288.5 tok/s. Their junction temperatures peaked at 87 and 88 °C. All 24 sanity checks passed.

Of the 18 [standard response hashes](upstream-0621/digests.json), 4 matched 0.5.11 and 18 matched 0.6.2 when paired by launch number and request. The earlier paired test reversed the order of the builds in the second pair. The final two launches ran later, so small differences from 0.6.2 could reflect normal variation. The measurements cover complete requests, including differences in generated text and draft acceptance.

**Verification.** [The final build](upstream-0621/verification.json) passed 313 Rust tests, including six for the new OpenCode integration. 15 were ignored by default. All 52 Python tests, 59 server checks and nine concurrency checks passed. The Hermes, Responses API and simultaneous tool-call suites also passed. All 24 top tokens and 600 generated tokens matched their respective controls. The ROCm exit warning described below persisted.

[Alternate-model checks](upstream-0621/alternates.json) loaded Glimmer Unbound and DeepSeek V4.1 Flash IQ2_XXS one at a time at a context limit of 131,072. Each returned `OK` on both test ports. The other launcher correctly refused to start while the GPU was reserved. The launchers restored NemoChonk after both checks. These were loading and short-reply tests.

## Upstream 0.6.2 at DDR4-3200

The paired comparison uses [the original service build](https://github.com/tuukka-miettinen/Pyroclast/commit/aee057293a1431cf1984e4c2410129b59906c6e2) and [the Linux fork after merging 0.6.2](https://github.com/tuukka-miettinen/Pyroclast/commit/0adeef0da19216efa9289b51f665da0b9fb91e75). Both use the same uncensored MXFP4 model, MTP draft, saved expert profile, FP16 KV, 524,288-token context and `--parallel 8`. The [upstream release](https://github.com/AlienTekOrigin/Pyroclast/commit/c23b5291eb982c62d6f5a0210a8f6b7fa85e0496) changes attention and draft proposals. The new GSQ-RCO weights and optional KV compression are outside this speed comparison.

I reran the old build alongside the new one. Each comparison used a fresh server for each of four launches. The tables pool six measurements per prompt size or six groups of eight clients for each build. Compare versions **within each temperature target**. The second test also has longer pauses and a different warm-up.

- **77 °C, 1 s pauses.** [Old](upstream-062/ref-1/results.json) → [new](upstream-062/next-1/results.json) → [new](upstream-062/next-2/results.json) → [old](upstream-062/ref-2/results.json).
- **81 °C, 4 s pauses.** [Old](upstream-062/paced-ref-1/summary.json) → [new](upstream-062/paced-next-1/summary.json) → [new](upstream-062/paced-next-2/summary.json) → [old](upstream-062/paced-ref-2/summary.json). The service-paced test also includes 1K code prompts.

| At 3200 MT/s | 0.5.11, 77 °C | 0.6.2, 77 °C | Change | 0.5.11, 81 °C | 0.6.2, 81 °C | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K code first token (ms) | — | — | — | 529.8 | 528.4 | -0.3% |
| Short first token (ms) | 254.5 | 253.9 | -0.2% | 250.8 | 250.4 | -0.1% |
| 4K first token (ms) | 1,011.0 | 1,019.3 | +0.8% | 953.8 | 958.7 | +0.5% |
| 16K first token (ms) | 3,589.3 | 3,624.5 | +1.0% | 3,302.3 | 3,315.5 | +0.4% |
| 4K prefill | 4,180.5 | 4,190.7 | +0.2% | 4,400.3 | 4,409.0 | +0.2% |
| 16K prefill | 4,590.7 | 4,548.6 | -0.9% | 4,991.8 | 4,968.9 | -0.5% |
| Short decode | 135.9 | 136.9 | +0.8% | 157.6 | 159.1 | +1.0% |
| 4K decode | 123.0 | 120.3 | -2.2% | 159.9 | 157.2 | -1.7% |
| 16K decode | 108.1 | 108.9 | +0.7% | 142.4 | 152.5 | +7.1% |
| Eight clients combined | 220.4 | 213.3 | -3.2% | 294.1 | 282.1 | -4.1% |
| All eight started (ms) | 552.3 | 557.3 | +0.9% | 457.4 | 463.6 | +1.4% |
| Longest stream gap (ms) | 48.7 | 47.9 | -1.7% | 46.1 | 47.3 | +2.6% |

**One user.** Time to first token and prefill moved by about 1% or less. Generation after 16K gained 6.8% in the first service-paced pair and 7.5% in the reverse pair. With shorter pauses at 77 °C, the two pairs disagreed (−5.1% and +1.4%). Generation after 4K fell slightly in both protocols.

**Eight users.** The third group in each service-paced launch ran at 291 and 297 tok/s before the merge, then 279 and 285 tok/s after. The first group ran at 197–198 tok/s on both builds. This pattern gives a consistent reduction in the median across the two pairs. The ranges overlap and we only tested three groups per launch.

**What the timing includes.** The new draft head can propose rare words it saw earlier. In both service-paced pairs on the second 16K prompt the old build accepted 226 draft tokens and the new build accepted 244, with 512 output tokens each. The actual responses changed. Across the two releases, [output hashes](upstream-062/digests.json) matched for 6 of 18 standard prompts at 77 °C and 4 of 18 at 81 °C. These measurements show how the full builds handled the same requests. They cannot isolate the speed of a particular kernel or a fixed sequence of generated tokens.

### Long chats on 0.6.2

The [0.6.2 search fix](https://github.com/AlienTekOrigin/Pyroclast/issues/86) matters when a short request follows a very long prompt. The earlier fork skipped the optimization when its buffers were too small. The new code can split the work across buffers. I replayed the same [growing conversation](long_tail.py) on [0.5.11](upstream-062/long-ref/long.json) and [0.6.2](upstream-062/long-next/long.json) at 74 °C, with four-second pauses. The final request reused 181,367 tokens. All five requests returned `OK` on each build.

| Long-chat prefill | 0.5.11 | 0.6.2 | Change |
| --- | ---: | ---: | ---: |
| Initial 133K | 3,663.7 | 3,624.0 | -1.1% |
| Median of three 16K additions | 3,632.6 | 3,650.2 | +0.5% |
| Final 1,419 tokens | 2,558.6 | 2,565.1 | +0.3% |

The last reply started in 576 ms on both builds. Median prefill on the three 16K additions changed by 0.5%. The short follow-up worked correctly after the long prompt. One sequence per build gives little evidence of a speed difference.

### Eight clients on 0.6.2

For each temperature, I ran the upstream scheduler twice after the fork runs on the same 0.6.2 executable. The [first](upstream-062/slots-1/agents.json) and [second](upstream-062/slots-2/agents.json) runs at 77 °C used one-second pauses. The [first](upstream-062/paced-slots-1/agents.json) and [second completed](upstream-062/paced-slots-2/agents.json) runs at 81 °C used four-second pauses. The warm-up, markers and timing matched the corresponding `--parallel 8` tests.

I excluded one [interrupted 81 °C launch](upstream-062/aborted-slots-81.json). The independent guard stopped `--slots 8` when the GPU junction hit 90 °C during the third 16K request, before the eight-client stage. I repeated the entire launch after the card cooled, keeping the same cutoff.

Each of the six groups per column had eight clients generating 128 tokens each. The combined rate includes time to read their prompts. “All eight started” measures the wait for the last client to get its first token. The longest gap is the median of each group’s longest pause between streamed chunks. Changes below use `--slots 8` as the baseline.

| Scheduler in 0.6.2 | `--slots 8` 77 °C | `--parallel 8` 77 °C | Change | `--slots 8` 81 °C | `--parallel 8` 81 °C | Change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Eight clients combined | 161.7 | 213.3 | +31.9% | 196.9 | 282.1 | +43.3% |
| All eight started (ms) | 1,305.0 | 557.3 | -57.3% | 1,084.5 | 463.6 | -57.3% |
| Longest stream gap (ms) | 442.2 | 47.9 | -89.2% | 396.0 | 47.3 | -88.0% |
| Short first token (ms) | 207.6 | 253.9 | +22.3% | 203.1 | 250.4 | +23.3% |
| 16K prefill | 4,570.0 | 4,548.6 | -0.5% | 4,994.2 | 4,968.9 | -0.5% |
| 16K decode | 99.6 | 108.9 | +9.3% | 132.9 | 152.5 | +14.8% |

**The fork kept streams moving more evenly.** At 81 °C the median longest pause fell from 396 to 47 ms, and the wait for all eight streams to start fell by 621 ms. The fork can advance eight answers in one pass. Upstream [rotates through up to six](../../USAGE.md#several-agents-at-once). On the first group of each launch the fork ran at 198 tok/s compared with 188 for upstream. Most of the advantage came in the following groups. For one short prompt the upstream scheduler started the reply about 47 ms sooner.

This compares two schedulers in the Linux fork. Model weights, prompt markers and generated token counts matched. At [startup](upstream-062/startup.json) the fork held 4,830 experts in VRAM and upstream’s scheduler held 4,840. Of 48 paired client responses, 39 hashes matched at 77 °C and 28 at 81 °C. The first 77 °C group matched on all eight outputs and ran at 188.1 tok/s on the fork versus 172.2 on upstream’s scheduler. These measurements do not compare a stock upstream executable or score response quality.

### Verification on 0.6.2

- [GPU checks](upstream-062/cli.json) matched all 24 top tokens, 600 solo tokens and 512 tokens across four upstream slots. All 1,304 tokens matched the reference on the eight-client path, including resumed requests. Repeating the test with `PYROCLAST_ANY=1` gave the same result. All 192 tokens in a separate `--kv k6v4` test matched its own compressed control.
- The [release and server checks](upstream-062/verification.json) include 307 passing Rust tests, 15 ignored by default, eight extra test executions with local files and 52 passing Python tests. The GPU tests include synthetic low-bit expert weights and compressed KV for NemoChonk and Muse. No full GSQ-RCO NemoChonk file was benchmarked.
- All 59 server checks and nine concurrency checks passed with the fork scheduler. The Hermes, Responses API and simultaneous tool-call suites passed. With `--slots 4 --card 12 --reserve 4.875`, the shared context was 151,552 tokens. All ten upstream scheduler tests passed, including three chats that had to yield and resume under memory pressure. The peak junction readings for the two server suites were 86 °C and 82 °C respectively.
- ROCm still printed `SharedSignalPool` resource warnings as the command-line tests exited. The processes exited with status zero and released the GPU before the next test. The gfx1100 compiler still reports register spills in search, vision and some low-bit and streamed-KV kernels. The verification record lists the affected kernels.

## Upstream merge at DDR4-3200

### Earlier 0.6.1 comparison

[Before](https://github.com/tuukka-miettinen/Pyroclast/commit/aee057293a1431cf1984e4c2410129b59906c6e2) is the pre-upgrade 0.5.11 service build. [After](https://github.com/tuukka-miettinen/Pyroclast/commit/1838ebe2b236658ad10a9ff019b48b7909e3109f) includes [upstream 0.6.1 through ffb1d4a](https://github.com/AlienTekOrigin/Pyroclast/commit/ffb1d4a937e7e0537803e3d708c643973bdd7668) and the Linux integration fixes. These numbers measure the whole merge with Mainframe's saved expert profile and `--parallel 8`.

The order was [before](before-1/results.json), [after](after-1/results.json), [after](after-2/results.json), [before](before-2/results.json). Each start was a fresh process. Medians pool six requests per size or six groups of eight simultaneous clients per build. The eight-client figure divides all 1,024 generated tokens by the wall time of each group, including prompt processing. “All eight started” measures time from the first request until all eight clients received output. The longest stream gap is the largest interval between output events on any one stream in the group. Both latency figures are medians over the groups.

| Merge at 3200 | Before | After | Change |
| --- | ---: | ---: | ---: |
| Short first token (ms) | 254.7 | 253.3 | -0.5% |
| 4K first token (ms) | 1,018.0 | 1,001.3 | -1.6% |
| 16K first token (ms) | 3,617.4 | 3,582.2 | -1.0% |
| 4K prefill | 4,142.7 | 4,235.1 | +2.2% |
| 16K prefill | 4,555.6 | 4,602.4 | +1.0% |
| Short decode | 130.5 | 132.2 | +1.3% |
| 4K decode | 120.0 | 119.9 | -0.1% |
| 16K decode | 105.5 | 106.0 | +0.4% |
| Eight clients combined | 210.8 | 211.1 | +0.1% |
| All eight started (ms) | 559.8 | 561.0 | +0.2% |
| Longest stream gap (ms) | 48.5 | 47.2 | -2.7% |

The two builds produced identical [response hashes](output-digests.json) and draft counts for all 18 paired standard requests. The prefill change was small relative to the spread. At 4K the ranges were 4,082–4,259 tok/s before and 4,149–4,292 after. Eight-client groups also overlapped at 188–234 versus 188–236 tok/s. There is little evidence of a general generation speedup on this workload.

### Does the new search help long chats?

[Upstream’s search](../../../kernels/search.h) can narrow the candidates for attention once the chat passes 131,072 tokens. The short benchmarks never reach it. [This client](long_tail.py) built a synthetic conversation, appended three blocks of 16,119 new tokens each, then sent a shorter follow-up. The table shows prefill rates for **new tokens only**. All three launches used the same five request hashes, reused the same number of tokens and answered each request with `OK`.

| New tokens per turn | Before | After | Change | After, full search |
| --- | ---: | ---: | ---: | ---: |
| 133,018 after 0 | 3,651.4 | 3,631.6 | -0.5% | 3,615.8 |
| 16,119 after 133,016 | 3,684.1 | 3,663.2 | -0.6% | 3,652.7 |
| 16,119 after 149,133 | 3,639.6 | 3,654.5 | +0.4% | 3,560.0 |
| 16,119 after 165,250 | 3,504.0 | 3,586.7 | +2.4% | 3,519.4 |
| 1,419 after 181,367 | 2,529.4 | 2,528.1 | -0.1% | 2,516.8 |
| Median of three 16K turns | 3,639.6 | 3,654.5 | +0.4% | 3,560.0 |

The merged build processed the three long follow-ups **2.7% faster** with its default search than with `PYROCLAST_SEARCH=whole` on that same build. Across the two releases, the median changed by only **+0.4%**. Each column represents one growing conversation, so the three follow-ups differ in context depth. This test measures prefill on repetitive records. It cannot establish a typical speedup on a codebase or a long generation.

The run order was [before](long-before/long.json), [after](long-after/long.json), [after with full search](long-whole/long.json). The sustained test used a 74 °C hotspot target and 4 s between turns. To replay one column on a fresh server, run `python3 long_tail.py --base http://127.0.0.1:18083 --out long.json` from this directory. Set the search override on the server for the last column only.

### Which scheduler suits Mainframe?

**Keep `--parallel 8` for several agents.** The new `--slots 8` started a single short reply 51 ms sooner. With eight clients, it took 806 ms longer for every client to start receiving output. Its median combined throughput was 27.4% lower. In the slowest group on the fork scheduler the clients still generated 187.5 tok/s, ahead of the fastest group on the upstream scheduler at 170.3 tok/s.

| Scheduler in 0.6.1 | `--parallel 8` | `--slots 8` | Change |
| --- | ---: | ---: | ---: |
| Short first token (ms) | 253.3 | 201.9 | -20.3% |
| 4K first token (ms) | 1,001.3 | 1,028.0 | +2.7% |
| 16K first token (ms) | 3,582.2 | 3,651.8 | +1.9% |
| 4K prefill | 4,235.1 | 4,142.0 | -2.2% |
| 16K prefill | 4,602.4 | 4,526.4 | -1.7% |
| Short decode | 132.2 | 130.2 | -1.5% |
| 4K decode | 119.9 | 106.8 | -11.0% |
| 16K decode | 106.0 | 95.0 | -10.3% |
| Eight clients combined | 211.1 | 153.2 | -27.4% |
| All eight started (ms) | 561.0 | 1,366.7 | +143.6% |
| Longest stream gap (ms) | 47.2 | 480.5 | +918.3% |

Both columns use 0.6.1 at 3200, with only the scheduler flag changed. The [first](slots-1/agents.json) and [second](slots-2/agents.json) upstream runs followed the four-run build comparison. The same 77 °C target, one-second pauses and number of trials apply. The model generated different responses across schedulers in the single-client tests. For the concurrent comparison both sides generated exactly 128 tokens per client and had no cached prompt tokens. Client timestamps measure the stream gaps. The upstream path does not increment the fork’s batch counters.

### With the normal service temperature target

This is a second build comparison at DDR4-3200, with `--parallel 8`, the service’s 81 °C hotspot target and the same 90 °C emergency stop. It mirrors the [paced RAM check](../mainframe-ddr4-20261225/measure.py) on isolated ports. A short warm-up preceded three uncached 1,058-token code prompts. The standard test used 4 s pauses, followed by a 5 s break before the three eight-client groups. The code and eight-client marker was `34b2ea43`. The standard marker stayed `a68c1225`.

The first pair ran [before](paced-before/summary.json) then [after](paced-after/summary.json). The second pair reversed the order, [after](paced-after-2/summary.json) then [before](paced-before-2/summary.json). Each launch used a fresh server. Each column includes six rounds. The warm-up, pauses and temperature target here differ from the controlled RAM experiment.

| Service pacing at 3200 | Before | After | Change |
| --- | ---: | ---: | ---: |
| 1K code first token (ms) | 530.2 | 534.0 | +0.7% |
| Short first token (ms) | 251.0 | 251.7 | +0.3% |
| 4K first token (ms) | 958.9 | 954.7 | -0.4% |
| 16K first token (ms) | 3,298.1 | 3,279.8 | -0.6% |
| 4K prefill | 4,400.8 | 4,408.1 | +0.2% |
| 16K prefill | 4,997.9 | 5,034.1 | +0.7% |
| Short decode | 157.4 | 157.5 | 0.0% |
| 4K decode | 158.5 | 158.8 | +0.2% |
| 16K decode | 139.1 | 139.7 | +0.4% |
| Eight clients combined | 291.0 | 279.7 | -3.9% |
| All eight started (ms) | 471.6 | 461.4 | -2.2% |
| Longest stream gap (ms) | 46.6 | 46.6 | -0.1% |

Single-client rates changed by less than 1%. All 18 paired standard responses had [matching hashes](paced-digests.json). Each launch passed all 12 sanity checks. The hottest junction readings were 89 °C before and 88 °C after. The guard never tripped.

The **3.9% drop with eight clients** appeared in the third group of both pairs. The first group ran at 197–200 tok/s on both builds. In the second group the older build reached 298–301 and the newer one reached 303–309. In the third group those figures were 290–292 and 279–280. The 77 °C experiment gave a tie. These runs show how much results depend on the request pattern and thermal pacing.

<details>
<summary>Why the 0.5.5 figures from the RAM guide differ</summary>

The [25 December run at 2133](../mainframe-ddr4-20261225/reference/summary.json) used [an older build](https://github.com/tuukka-miettinen/Pyroclast/commit/28b074bc6114411f11d4ee32fe8d7e95b515f6aa), a full code-prompt sweep and no pauses. For reference, [that build at 3200](paced-old/summary.json) took 530 ms for the 1K code case with the paced procedure, compared with 606 ms in the original run. The warm-up and pacing differ. The main RAM comparison above uses the matched 0.5.11 protocol.

</details>

## How to reproduce the comparison

[The verification record](checks.json) lists the exact server arguments, source revisions, executable hashes and expert profile digest. Each new inference results directory contains a server temperature log. A normal stop sends SIGTERM (signal 15) after the last request. The guard records a thermal trip separately as an error.

- Mainframe ran Ubuntu 26.04.1 on a Ryzen 7 5700X with AVX2, a 24 GiB RX 7900 XTX (gfx1100) capped at 283 W, and 96 GiB DDR4. Release builds used Rust 1.99.1, Clang 21.1.8 and ROCm 7.1.
- The [model manifest](../mainframe-upstream-0511-20261225/model-files.json) identifies the NemoChonk Nano 95B A7B Preview Uncensored MXFP4_MOE weights and MTP draft. Huge pages, FP16 KV, the same saved [expert profile](../../../LINUX.md#expert-placement-and-repeatability) and a 524,288-token context were used throughout. The context setting reserves capacity. It does not specify the prompt size.
- One server at a time listened on loopback ports 18083 and 18082. Each run started only after the normal service was idle and stopped. The benchmark server ran with a 77 °C hotspot target unless indicated. An independent guard sampled edge, junction and memory temperatures roughly every 100 ms with a 90 °C cutoff. For each paced trial, `server-temps.json` covers the whole server lifetime. The client also sampled temperatures during requests in `summary.json`, so its peak may be lower.
- [The standard client](../../../tools/bench.py) ran a warm-up, three rounds of short, 4K and 16K requests with 1 s pauses, then 12 sanity checks. To replay the historical prompts exactly, the client returned `a68c1225` for `secrets.token_hex(4)` on each fresh launch. Suffixes vary by case and round. Every timed standard request reported zero cached tokens. Prefill counts prompt tokens processed per server second. Decode excludes the first token. The 512-token generation cap is intentional.
- [The eight-client test](../../../tools/bench_agents.py) followed the standard benchmark with `--cases eight --rounds 3 --marker a68dec26 --limit 128`. Each client generated 128 tokens. This test has no matched 2133 result on the same control binary.

<details>
<summary>Replay the standard comparison on a dedicated, freshly started test server</summary>

Start one server with the settings in [checks.json](checks.json), then run these commands from the repository root. Start a fresh server before reusing a fixed marker. Use a new output directory for each run.

```bash
export OUT="$(mktemp -d)"
export BASE=http://127.0.0.1:18083
PYTHONPATH=tools python3 -B - --base "$BASE" --rounds 3 --pause-seconds 1 \
  --cpu 'AMD Ryzen 7 5700X' --gpu 'AMD Radeon RX 7900 XTX' --ram-gib 96 \
  --out "$OUT/standard" <<'PYTHON'
import runpy
from unittest.mock import patch
with patch("secrets.token_hex", return_value="a68c1225"):
    runpy.run_path("tools/bench.py", run_name="__main__")
PYTHON
python3 -B tools/bench_agents.py --base "$BASE" --cases eight --rounds 3 \
  --marker a68dec26 --limit 128 --out "$OUT/agents.json" --settings 'Mainframe DDR4-3200, --parallel 8, 77 C'
```

</details>

<details>
<summary>Replay the 81 °C service comparison on dedicated ports</summary>

Start a fresh guarded test server with the same model, profile and context and set `PYROCLAST_HOTSPOT_C=81` for that server. Run this client from the repository root. To compare schedulers, restart the server with `--slots 8` in place of `--parallel 8` and update `SCHEDULER` in the client. The fixed markers require a fresh process for every launch.

```bash
export OUT="$(mktemp -d)"
export BASE=http://127.0.0.1:18083
export SCHEDULER="--parallel 8"
PYTHONPATH=tools python3 -B - --base "$BASE" --rounds 3 --pause-seconds 4 \
  --cpu 'AMD Ryzen 7 5700X 8-Core Processor' --gpu 'AMD Radeon RX 7900 XTX' \
  --ram-gib 96 --out "$OUT/standard" <<'PYTHON'
from concurrent.futures import ThreadPoolExecutor
import json, os, runpy
from pathlib import Path
from unittest.mock import patch
import bench, bench_prefill

client = bench.Client(os.environ["BASE"])
marker = "34b2ea43"
with ThreadPoolExecutor(1) as pool:
    rows = [bench_prefill.batch(client, pool, marker, rep, 1, 1) for rep in range(4)]
result = dict(marker=marker, warmup=rows[0], runs=rows[1:])
(Path(os.environ["OUT"]) / "prefill.json").write_text(json.dumps(result, indent=2))
with patch("secrets.token_hex", return_value="a68c1225"):
    runpy.run_path("tools/bench.py", run_name="__main__")
PYTHON
sleep 5
python3 -B tools/bench_agents.py --base "$BASE" --cases eight --rounds 3 \
  --marker 34b2ea43 --limit 128 --out "$OUT/agents.json" \
  --settings "Mainframe DDR4-3200, $SCHEDULER, 81 C"
```

</details>

## Validation on the 7900 XTX for 0.6.1

- The release build passed 301 Rust tests with 14 ignored by default. Eight additional tests against local model files and 52 Python tests passed. See [checks.json](checks.json).
- Top tokens agreed at both test positions (24/24). With swaps disabled, the merged build matched all 600 solo control tokens, all 1,304 tokens across 16 fork scheduler requests including resumption, and all 512 tokens in four upstream slots. These are within-build correctness comparisons. The [GPU record](verification.json) includes kernel metadata and the temperature peaks.
- The Mainframe scheduler passed all 59 server checks and nine concurrency checks, including priority interruption and exact JSON resumption. The Hermes, Responses API and simultaneous tool-call suites passed.
- The upstream scheduler passed nine server checks with `--slots 4 --card 12`. The automatic capacity of 442,368 tokens did not trigger the pressure case. A separate attempt at `--ctx 49152` produced three correct answers but missed the pause assertion because that flag caps each chat. Using `--card 12 --reserve 4.875` with automatic context reduced shared space to 151,552 tokens. The test then observed a pause and verified all three answers after resumption. All ten checks passed.
- [Alternate-model smoke tests](alternates.json) loaded Glimmer Unbound and DeepSeek V4.1 Flash IQ2_XXS one at a time at 131,072 context. Each returned `OK` on both test ports. The other launcher correctly refused to start while the GPU was reserved. Both restored the normal NemoChonk service. These checks cover model loading and short replies only.
- The integration fixes cover the multi-chat index grid on gfx1100, long-prompt scratch space and a Qwen4 test with invalid rotary positions. The first Qwen4 synthetic chat test logged GPU page faults with invalid positions. After the fix, the hardware checks passed and the faults did not recur. Some CLI checks still printed a ROCm `SharedSignalPool` warning on exit, also seen on the previous build. The processes exited before the next test. The gfx1100 compiler still reports register spills in the two new search kernels.

Run `python3 compare.py` from this directory to validate the saved records and print the tables without a GPU. Percentage changes use unrounded medians. Negative changes in latency mean less waiting.
