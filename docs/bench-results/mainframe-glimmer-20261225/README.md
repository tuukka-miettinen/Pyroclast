# Glimmer Unbound on Mainframe

25 December 2026

**Start at 128K with DFlash enabled.** The final build generated 52.3 tokens/s on a mix of new writing and code. I would keep NemoChonk for concurrent agents and use Glimmer for one conversation at a time. For a short reply, send `"reasoning_effort": "none"` and disable tools once the tool phase is over.

* [Long documents](#reading-one-long-document) took around four minutes to read at 128K and 13 minutes 53 seconds at 256K. After an edit near the end, the first answer at 128K started in 6.1 seconds, down from 85.1.
* [Draft tuning](#fewer-draft-branches-for-long-prompts) improved combined decode throughput by 11.2% at 65,536 tokens and 16.3% at 122,880 tokens on the matched workload. Short prompts keep the original settings.
* [BetterBench with reasoning off](#comparing-reasoning-settings) measured 111.9 tokens/s. The benchmark gives different weights to different tasks. Its quick run includes copy-heavy cases and incomplete answers.
* See [switching models](#switching-models), [image processing](#image-processing) and [the commands to reproduce these tests](#reproducing-the-tests).

## Test system

I used one AMD Radeon RX 7900 XTX (24 GiB, gfx1100), Ryzen 7 5700X (eight cores, AVX2), 96 GB DDR4-2133 and a 1 TB Samsung 980 PRO. The system ran Ubuntu 26.04.1, Linux 7.0.0-48-generic, Clang 21.1.8, HIP 7.1 and Rust 1.99.1. The baseline was the [v0.5.10 Mainframe merge](https://github.com/tuukka-miettinen/Pyroclast/commit/ebe7e879d35c465f4c7549fe6943435dd83edd05). I built for gfx1100 only. All clients used loopback. Each test process had exclusive use of the GPU.

The [pinned Glimmer Unbound release](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF/tree/219744f11c812a6c6db5e3afa82ae05d25859f98) supplied the Q4_K_M dense model, its Q4_0 DFlash draft model and the BF16 image projector. All three files matched their published SHA-256 digests. Their combined length was 25,563,535,680 bytes. The engine used FP16 keys and values throughout. See [installation and model switching](../../../LINUX.md#glimmer-unbound-on-mainframe). Upstream already supported this model and DFlash.

## Final 128K profile

I kept DFlash, 1,024-token chunks, a 2 GiB reserve and one active request. The launcher permits up to 24 GiB of host RAM for inactive chats. Starting at 65,536 tokens it prunes the draft tree and keeps a checkpoint near the end of long inputs. It targets 77 °C at the junction, with an independent 90 °C cutoff for edge, junction or memory. A periodic monitor can miss a short spike. The tests left clocks, power limits and fans under their existing control.

I repeated [the standard benchmark](release/results.json) with the final binary on ports 18083 and 18082. All **12/12** sanity checks passed. The nine performance requests had a median generation rate of **76.4 tokens/s**. The second short prompt and the third 16K prompt reached their output caps. The [outputs](release/outputs.jsonl) distinguish these from normal stops.

| Case | New input, median | Prefill tok/s | Generation tok/s | Time to first token (s) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 179 | 322 | 79.0 | 0.494 | 6.574 |
| 4K | 3,787 | 849 | 76.4 | 4.519 | 10.176 |
| 16K | 15,331 | 859 | 72.3 | 17.905 | 24.103 |

Each column reports its own median of three requests. Short answers are sensitive to the input text and how often the model accepts a draft. The earlier run below measured 83.2 tokens/s overall. These two runs used different generated markers and launch histories. They cannot isolate the effect of this branch. See the [matched long prompts](#fewer-draft-branches-for-long-prompts) and the [cache control](#a-new-question-about-the-same-document) for comparisons on identical inputs.

### What to expect in a client

* The [server test](release/server.json) passed **47 of 47 checks**. Cancelled work released the engine in 0.1 seconds. After a retry, both values from the 48,669-token input were correct. Switching between two long chats preserved the answers. Four queued requests stayed separate.
* The [mixed requests](release/mix.json) had a median generation rate of **52.3 tokens/s** and a median time to first token of 0.221 s. The text, reasoning and finish reason all matched the one-token reference on 16 of 16 requests. This mix is more representative of new code and prose than copying file contents.
* The [two large images and one follow-up](release/vision.json) were all correct. Each picture took about 15.5 s. The last question reused 8,398 tokens and took 0.31 s.
* The [unmodified coding replay](release/coder.json) passed 23/30 checks. All 30 response digests matched the earlier build, including the two Python and five history requests that missed their checks. The [output limits](#diagnosing-the-output-limits) explain these misses.
* In the separate [client-side test](release/final.json) the app left automatic tools on for the three intended actions and set `tool_choice` and `reasoning_effort` to `none` for the six final replies. All nine passed. The six replies ended normally with no calls or reasoning. Two of the three action turns included reasoning. No tools were executed.

The [temperature log](release/guard.json) spans the complete server session, including BetterBench. Its peaks were 62 °C edge, 87 °C junction and 86 °C memory over 951 seconds.

## Comparing reasoning settings

I used [BetterBench 26.12.1.1](https://github.com/GGZ14/BetterBench/tree/2e6e42a0d8257c3777d11a6e98a6697edad3d822), the version named in [Paiton's R9700 post](https://www.reddit.com/r/ROCm/comments/1ysw4g1/a_christmas_release_from_paiton_museglimmer1530b/). The post used Paiton's vLLM plugin and different weights. Mainframe ran Pyroclast on a 7900 XTX with the Unbound Q4_K_M release. These measurements describe this installation. They cannot determine which runtime would be faster on an identical card and model.

Each run used `--quick --decode`, one client, the original v1 corpus, one warmup and five measured responses per category. Both used temperature 0.7, top-p 0.95 and top-k 20. The prompt IDs were the same and each run used new nonces and random sampling. The score is a weighted mean of category medians. It counts reasoning tokens as well as visible answer tokens. It excludes time before the first streamed token.

| Category | Weight | Default tok/s | Reasoning off tok/s |
| --- | ---: | ---: | ---: |
| Chat | 0% | 68.8 | 70.2 |
| Code | 30% | 95.5 | 134.8 |
| File edit | 10% | 118.5 | 127.5 |
| Json | 15% | 117.9 | 158.1 |
| Math | 0% | 99.0 | 139.2 |
| Prose | 15% | 70.8 | 50.4 |
| Reasoning | 20% | 79.8 | 64.9 |
| Summarization | 10% | 133.3 | 144.0 |
| **Weighted decode** | 100% | **98.1** | **111.9** |

With the [default reasoning strength](betterbench-local.json) the server generated 16,763 measured tokens. Of 40 requests, 38 reached their output cap. **37 ended during reasoning with no visible answer**, one ended during its answer and two stopped normally. The 98.1 tokens/s score says little about the time to a usable result under these limits.

The [second run](betterbench-no-reasoning.json) explicitly sent `reasoning_effort` set to `none`. It measured **111.9 tokens/s** across category medians. There were 10,243 measured tokens and **29 normal stops with visible answers**. The other 11 responses reached their limit. BetterBench classifies their reasoning split as unknown. I cannot infer an answer rate for that subset. For short requests on this installation, I would turn reasoning off in the client. A normal stop alone says nothing about accuracy.

The short run measures throughput and completion behavior only. Five observations in each category are too few to rank closely matched setups. I did not run the concurrent BetterBench suite. Pyroclast currently serializes Muse generation, so use the [four-request API check](release/server.json) to judge queue handling.

## Reading one long document

I would normally choose the 128K profile. A new 131,008-token input took about four minutes on this computer. The full 262,080-token input needed 13 minutes 53 seconds. The larger profile is useful when the input and the intended answer together exceed 131,072 tokens. Leave space for the whole answer.

I used [context_test.py](../../../tools/context_test.py) with seed 1427 on fresh servers. The API reserves at least 64 positions for output. Each launch rejected a request one token over the boundary, then accepted the largest allowed input, recovered three eight-digit codes in order and stopped normally. The archive is synthetic. These checks cover one retrieval task at each size and do not establish reasoning accuracy throughout the context.

| Launch | New input | Prefill tok/s | Wall including reply (s) | First rejected input | Peak junction / memory °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| [128K control](context-control/context.json) | 131,008 | 542 | 241.968 | 131,009 | 86 / 80 |
| [128K tuned](daily/context.json) | 131,008 | 538 | 243.617 | 131,009 | 85 / 82 |
| [128K launcher](repeat/context.json) | 131,008 | 523 | 250.942 | 131,009 | 83 / 82 |
| [256K tuned](extended/context.json) | 262,080 | 315 | 832.562 | 262,081 | 83 / 80 |

I tried 256K with the 128K batch and temperature settings first. The [guard](extended-cutoff.json) stopped the process during prefill after 681 seconds at 90 °C junction and 78 °C memory. There was no reply. For `--256k` I halved the chunk size to 512 and lowered the target to 74 °C. This gives the engine more frequent pauses between long full-attention layers. The [retry](extended/guard.json) completed all five requests with the original 90 °C cutoff, peaking at 83 °C junction. Both settings changed together.

### A new question about the same document

The [follow-up test](near_limit.py) removed the last 48 lines and filler, then put a new question at the end. I requested 192 tokens each for Python, Rust, Finnish and SQL. For the first follow-up the ordinary cache had already lost a nearby checkpoint. It had to read **30,572 tokens** again. The launcher now keeps an existing chunk boundary about 4,096 tokens before the end of long inputs. This let the same question start after reading **1,900 tokens**. Total time to the first token fell from 85.06 to 6.10 seconds. The digest of the 192-token answer and reasoning matched.

| Launch | First question tokens | Reused | Read | First answer TTFT (s) | Next three TTFT (s) | Generation tok/s, combined |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| [128K control](context-control/near.json) | 128,876 | 98,304 | 30,572 | 85.057 | — | 52.0 (one question) |
| [128K tuned](daily/near.json) | 128,876 | 126,976 | 1,900 | 6.100 | 0.370, 0.380, 0.365 | 36.2 |
| [128K launcher](repeat/near.json) | 128,876 | 126,976 | 1,900 | 6.108 | 0.374, 0.383, 0.367 | 36.3 |
| [256K tuned](extended/near.json) | 259,955 | 258,048 | 1,907 | 10.684 | 0.548, 0.583, 0.541 | 24.7 |

The control stopped after the first answer because its cache reuse fell below the test's minimum. Only the first follow-up has a direct control. Both runs had 24 GiB available for inactive chats. The tuned runs also enable draft pruning. This can change generation speed, while the checkpoint determines how many input tokens the engine can skip. A change early in the document still requires reading the entire changed suffix.

Generation in the last column divides decode tokens by total decode time. It excludes time spent reading the prompt. All four responses in each tuned run reached the 192-token cap. I used them to check timing and reuse, without grading the code. The first 128K measurements used intermediate builds with tool experiments that were inactive here. I repeated the full 128K test with the final binary through the foreground launcher. All four reply digests matched, and it reused exactly the same number of tokens on each follow-up. At 256K with the final binary the first edit reused 258,048 tokens. Further questions read just 30–32 new tokens.

## Switching between long chats

The launcher allows **24 GiB** of host RAM for inactive histories. I used [histories.py](histories.py) to compare 8 and 24 GiB with the same binary and a fresh server each time. Each conversation began with a distinct marker and had 57,413 prompt tokens, including one code at 20% and another at 80% of the records. The test requested the first code from each chat, then asked each chat for the other code in the original order. Temperature was 0, with 24 output tokens available and reasoning off. The server processed these requests one at a time.

| Host cache cap | First eight (s) | Follow-ups reusing over 99% | All follow-ups (s) | Median follow-up TTFT (s) | Lowest available RAM (GiB) | Peak junction / memory °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [8 GiB](park-8/histories.json) | 693.203 | 4/8 | 367.983 | 45.752 | 79.5 | 88 / 79 |
| [24 GiB](park-24/histories.json) | 691.230 | 8/8 | **7.447** | **0.793** | 77.8 | 87 / 80 |

All 16 answers per run were exact, with matching digests and no other traffic. Each hit needed 19 or 20 new tokens. A miss needed 57,436. The larger cache saved 360.54 seconds across the eight follow-ups. Its median follow-up took 0.920 seconds including the answer. The first visits cost about the same with either setting. The first three cold reads at 8 GiB shared CPU time with a build. The follow-ups had exclusive use of the engine under both settings.

The RAM figures are Linux `MemAvailable` sampled at request boundaries. Swap usage did not increase at any of those readings. The cap applies to saved state and is allocated on demand. A session can still evict histories if their combined state exceeds the available budget. Stopping the session discards the cache. The server still generates one response at a time.

I used the intermediate tool grammar build for both sides. No tools were supplied, so that path was inactive. Long-prompt pruning was off for both runs and these chats remain below its activation threshold.

## Switching models

I ran [the launcher](../../../tools/mainframe-glimmer.sh) in a pseudo-terminal. I used the two private loopback ports for live tests and checked `--service-ports` in preflight mode only. I verified the exact model ID, the three weight paths, the draft policy, chunk size, context, vision support, single slot, idle GPU lock and the rejection of a second concurrent session. Both launches answered a simple arithmetic question correctly.

| Session | Ready (s) | How it ended | NemoChonk ready on both ports (s) | Peak junction / memory °C |
| --- | ---: | --- | ---: | ---: |
| [128K](switch-128k.json) | 13.05 | Ctrl+C | 28.55 | 82 / 84 |
| [256K](switch-256k.json) | 13.06 | SIGHUP | 29.05 | 74 / 73 |

The 128K row includes the run with reasoning off. The 256K row only checks launch, input limits and switching. The [full-length run](extended/guard.json) was separate. The launcher also refused a hot card and an active NemoChonk request in two preflights. After each switch I confirmed the original engine's command line and version, one process, and health on both 8083 and 8082. The systemd unit remained unchanged.

The [repeat of the 128K archive](repeat/guard.json) exercised a third exit path. The external test script could not find Git in a clean login environment after the archive tests. Its cleanup sent TERM to the launcher, which restored NemoChonk. I moved the check of BetterBench's Git revision outside that environment and ran it in the Ctrl+C session above.

## Choosing the profile

These measurements use the hardware and files at the top of this page. [Launch records](trials.json) include the executable digest, device memory, pace, peaks and output hashes for each CLI trial. Without a specific context or reserve the merge selected 121,856 tokens. One full 128K slot needed 21.09 GiB total on the GPU. The 256K profile needed 22.72 GiB. Allocation alone does not establish how well a model uses that space.

### Draft model

I ran the three standard performance cases once each with a common prompt marker (`beef6704`). I compared the response text, reasoning and finish reason on the warmup and three cases. All four matched. Each server used a 131,072-token context, reserve of 2 GiB and chunks of 1,024. The table shows generation in tokens per second. Wall time adds the three performance requests, excluding warmup and sanity tests. The guard covers the whole launch, including the 12 sanity tests where enabled.

| DFlash | Target °C | Short | After 4K | After 16K | Total s | Peak junction °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Off](draft-off) | 77 | 32.6 | 26.4 | 27.1 | 67.77 | 81 |
| [On](draft-on) | 77 | 110.8 | 94.3 | 77.0 | 34.85 | 83 |
| [On](pace-80) | 80 | 111.1 | 100.6 | 80.2 | 33.56 | 86 |

The draft model already ships as a supported option upstream. Its benefit here comes from the main model accepting several tokens in one pass. Every proposed token still needs the main model's approval. Turning DFlash off kept text lookup available. The two runs with DFlash enabled both passed 12 of 12 checks. I omitted the sanity tests from the shorter draft-off comparison. These one-round results apply to the particular three requests and to a feature already available on the merged build.

The exploratory 80 °C run used a temporary guard with a higher allowed *target*. It kept the 90 °C cutoff. It saved 1.29 seconds over the three requests. I chose 77 °C for more headroom. The published launcher caps the target at 77 °C.

### Prefill batches

On the same temporary 80 °C setup I tried four chunk sizes in the CLI with `--ctx 131072 --reserve 2 --pp 4096 --tg 192 --rounds 2`. Each round used a different part of the same Rust input. The output tokens matched across chunk sizes within each round. I kept 1,024, the fastest of these settings for reading the prompt. This is also the upstream default for Muse after the engine caps the requested chunk.

| Chunk | Round one prompt tok/s | Round two prompt tok/s | Peak junction °C |
| ---: | ---: | ---: | ---: |
| 256 | 990 | 911 | 85 |
| 512 | 1,106 | 1,019 | 87 |
| 768 | 1,111 | 1,015 | 85 |
| 1,024 | 1,139 | 1,038 | 85 |

### Speculative width

I collected proposal scores on an isolated loopback server using only the 16 synthetic requests from [mix.py](mix.py). An instrumented build ran the target one token at a time and disabled text copying. A CPU [replay](scouting.json) compared 500 ways of choosing branches. With 3,584 positions, the default needed 1,223 passes and the lowest count was 1,215. That difference is under 1%. A prediction based on pass counts alone ignores how extra rows cost more as a prompt grows.

I then measured [50 actual continuations](widths.json) on the GPU at different prefix lengths with `--ctx 262144 --reserve 1.25 --copy 0`. A temporary CLI build reused the growing prefix of the Rust sample. At every length it ran five settings in order and in reverse, greedily generating 128 tokens per setting each time. It asserted that every sequence matched the first sequence at its prompt length. Width includes the current token. The probability is the minimum for a path through the draft tree. Each cell below divides the two runs' combined 256 tokens by their combined decode time. These rates are specific to the source at each position.

| Prefix | 16 rows, 0.02 | 16 rows, 0.08 | 10 rows, 0.02 | 6 rows, 0.02 | 4 rows, 0.02 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 102.1 | 98.1 | 82.0 | 80.1 | 62.8 |
| 16,384 | 97.1 | 93.6 | 92.3 | 78.1 | 65.2 |
| 32,768 | 125.9 | 124.7 | 106.0 | 89.2 | 65.7 |
| 65,536 | 67.8 | 68.9 | 67.5 | 55.6 | 46.7 |
| 131,072 | 56.4 | 56.7 | 55.6 | 58.7 | 48.2 |

The highest rates at the two longer lengths came from different settings. The smaller trees saved work per pass but usually needed more passes. The width sweep peaked at 85 °C junction and 82 °C memory.

### Fewer draft branches for long prompts

I used [12 tasks](long-mix.patch) after 8,192, 32,768, 65,536 and 122,880 tokens of repeated Rust source. The chat framing adds 173 leading tokens and each task adds its own question. I rotated the order of four settings at each length. At every task and length all four generated **the same 160 token IDs**, comparing entire vectors in memory. There were 192 continuations, 30,720 tokens, half greedy and half sampled at temperature 0.7 with top-p 0.95. I disabled text lookup to isolate the draft. The [complete timing record](long-mix.json) includes a CPU build during part of the two shorter series. The GPU was exclusive throughout.

I kept the 16-row ceiling. From 65,536 live tokens the launcher changes the multiplier on draft logits from 0.7 to 0.6 and the minimum path probability from 0.02 to 0.09. This narrows the tree. Each comparison here divides 1,920 output tokens by total decode time, excluding prompt reading. “Wins” counts faster tasks out of 12 for the alternative settings.

| Source tokens | Original tok/s | Narrower tree tok/s | Change | Wins | Original → narrower ms/pass |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 50.905 | 50.705 | −0.4% | 6 | 59.2 → 54.5 |
| 32,768 | 43.002 | 43.881 | +2.0% | 8 | 69.8 → 60.8 |
| 65,536 | 35.033 | 38.954 | **+11.2%** | 12 | 83.4 → 67.9 |
| 122,880 | 28.930 | 33.655 | **+16.3%** | 12 | 101.2 → 79.6 |

At 122,880 tokens each pass processed 6.9 rows on average, down from 15.8. Passes rose from 656 to 717, while time per pass fell. The overall time fell from 66.37 to 57.05 seconds. The median gain across tasks was 13.8%. The per-task range was +7.6% to +29.1%. At 65,536, the median gain was 8.7%. The smaller sizes were inconclusive, so pruning stays off there. The run lasted 1,045 seconds at a 77 °C target with peaks of 86 °C junction and 84 °C memory.

The setting affects only the draft's proposed paths. The target model still verifies every token with the request's original sampling parameters and full KV precision. Ordinary launches keep the upstream settings. `PYROCLAST_MUSE_LONG_DRAFT=0 tools/mainframe-glimmer.sh` disables the new policy in the Mainframe launcher too.

## Earlier build with thermal pacing

The [first build with the complete thermal changes](https://github.com/tuukka-miettinen/Pyroclast/commit/a217561687b39ec3aaa8750855b9465c35776fb9) used 128K, an 8 GiB limit for parked conversations, single-slot scheduling and the original draft settings. I used that build for the [standard run](routine), API and coding tests below. It passed [47/47 server checks](routine/server.json), including streaming, function calls, response schemas, maximum lengths, cancellation, image reuse and queued requests. The [guard](routine/guard.json) recorded 86 °C at both junction and memory over 634 seconds. I subsequently tested the changes to tool handling, long drafts and the host cache separately.

### Standard benchmark

I ran [tools/bench.py](../../../tools/bench.py) unchanged on the 128K profile for three rounds plus the quality suite. The server used DFlash, 1,024-token chunks, a 2 GiB reserve and an 8 GiB host cache for parked conversations. There was one active sequence and no traffic from other clients. All 12 quality checks passed. [Results](routine/results.json) and [synthetic outputs](routine/outputs.jsonl) include the per-request timings. Rates exclude tokens reused from cache. The time to first token is measured at the client.

| Case | Fresh input tokens, median | Prompt tok/s | Generation tok/s | Time to first token (s) | Wall (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 180 | 330 | 84.5 | 0.495 | 5.146 |
| 4K | 3,787 | 906 | 83.6 | 4.236 | 8.676 |
| 16K | 15,332 | 886 | 72.6 | 17.373 | 23.592 |

Each column reports its own median. The median generation rate across the nine requests was 83.2 tokens/s. The first short request reused 149 prompt tokens and read 31 new ones. The other short requests read 180 tokens each. The 4K cases each reused 157 tokens. The 16K cases reused none. The benchmark labels refer to approximate input sizes and tokenization varies by model.

### New text and coding requests

The mix of [16 short prompts](routine/mix.json) includes Rust, Python, Finnish prose and SQL. Each asked for 224 tokens with a fixed seed and `reasoning_effort` low or none. The median generation rate was **53.9 tokens/s** across 3,584 output tokens. The eight greedy requests had a median of 56.2 and the eight at temperature 0.7 had a median of 50.6. Median time to first token was 0.22 seconds. All 16 digests of the text, reasoning and finish reason matched the one-token reference. This comparison checks that drafting preserved the sampled result. It does not grade the answers.

The [coding replay](routine/coder.json) used `tools/bench_coder.py --marker mainframe-glimmer --rounds 1`. I used all 14 cases with the built-in checks. They use synthetic histories, never run tools and do not test whether generated programs work. All 30 requests completed with zero unrelated tokens. The original checks passed **23/30**.

* All six file patch and copy requests passed. Their median generation rate was 244.9 tokens/s. They reused input text extensively, so this is a poor estimate for writing new code.
* The six file-opening requests all passed. All four steps of the unforced read, edit, test and report replay passed in 4.05 s total.
* Two queued requests finished in 7.19 s. Four took 15.89 s. One of those four missed its content check. Additional callers wait for a single active request.
* The other misses were one solo Python request and the five replies about a long tool history. Both Python requests hit 320 tokens. Each history reply hit 24.

### Diagnosing the output limits

The [replay](caps/caps.json) used [output_caps.py](output_caps.py) on a fresh instance with the same markers, settings and tools. Both 320-token Python responses had the same digests as the failed benchmark requests. They started with a class, and the first `def` came after the first 1,350 characters. At 768 tokens a function definition appeared in both cases. With a 3,072-token allowance the two replies stopped normally at 2,339 and 2,125 tokens. Each had two code blocks that parsed with Python's AST parser, including five test functions. No generated code was executed. Raising the cap is useful for actual modules. It does not turn the capped benchmark cases into passes.

For the long tool transcript, the five original responses with a 24-token limit matched the five failed digests. With automatic tool selection the model used the entire limit for reasoning even with `reasoning_effort: "none"`, leaving the caller an empty answer. Increasing the limit to 512 yielded five correct answers. So did setting `tool_choice: "none"` for the final answers at the original 24-token limit.

### Short replies with tools attached

I tried a recipient grammar first. When a client explicitly disabled reasoning, that experiment disallowed the address `self` and let Glimmer decide between text and a call. It passed [14 of 18 checks](grammar-trial/direct.json). Four answers about a long terminal history were wrong or empty. It also missed the initial read in the [four-step workflow](grammar-trial/coder.json). I discarded that change.

The [next comparison](layouts.json) tried six variations in separate, freshly loaded servers. Each ran the five history requests, four workflow requests, and six short probes from [direct.py](direct.py). Three variants changed the prompt's listed recipients, reasoning strength or instructions for taking actions. Each scored 10/15 with the grammar. Beginning with an empty, already closed reasoning message scored 15/15 with or without the grammar, with identical answer digests between those two. Combining the empty message and a shorter list of recipients scored 14/15. Two correct numeric answers still reached the 24-token limit. These small probes measure format and expected content. Real agent actions still need review.

I built the smaller prompt-only change and checked two independent APIs. All [18 direct requests](prefix-trial/direct.json) passed their original predicates. All 24 [function call and result steps](prefix-trial/roundtrips.json) were correct with no reasoning returned. The [control](tool-control/roundtrips.json) also had all 24 answers and calls right, but emitted reasoning on all 24 despite the opt-out. The synthetic instruments never executed calls.

That still missed a regression. With [a 256-token limit](prefix-trial/uncapped.json), two of those correct 24-token answers continued into an unsolicited tool call after the expected five digits. The control at 512 tokens had [answered all five correctly](caps/caps.json). A reply can have exactly the requested text while also carrying a function call. I added [a second check](long_replies.py) that requires the right text, a normal stop, no reasoning and no further calls.

I next tried forbidding progress messages as well as reasoning for such turns. All [24 short API steps](strict-trial/roundtrips.json) were correct. Only [16/18 direct checks](strict-trial/direct.json) and [2/5 longer history checks](strict-trial/uncapped.json) passed. Three of the longer history replies proposed another call. I dropped both the prompt and grammar changes. The shipped branch keeps the original Muse tool and reasoning semantics. For a short final answer, let the client disable tools when it knows the tool phase is over.

## Text correctness

I used one fixed Rust input, made with `cat src/engine.rs src/nemochonk/graph.rs > "$sample"` in the merged checkout. The SHA-256 is `58c71a8194348ca939195690f80c44d573974e5151cf8f9ed578fc9966f78820`. Both files are unchanged on this branch. The [initial checks and fingerprints](accuracy.json) compare a text-paced build with the original kernels against the build that also paces images and changes the vision kernel.

* `check --n 24` at 1, 60, 1500, 2040, 2200, 3000 and 5000 agreed on the top token for all 168 positions. The largest reported KL divergence between the prompt and decode paths was 0.000003. Decode widths 2–16 matched the one-token reference bit for bit. Branching guesses also matched.
* With `same --at 5000 --n 200`, the repeating control and speculative pass produced identical tokens at temperatures 0, 0.7 and 1. The fingerprints also matched the earlier build. Two additional positions used frequency and repetition penalties for 64 tokens each. The JSON-object grammar test used 72 tokens. Across the 12 cases, all 1,200 tokens matched their controls.
* In this initial build, 244 Rust tests passed with 10 ignored. The Python suites passed 38 tests, including the guard's sensor, cutoff, signal and child-process tests. The Linux HIP runtime sometimes warns about a `SharedSignalPool` resource leak on process exit in both builds. A successful process exit does not explain that warning.

### Final release checks

The [final checks](release-checks.json) repeated the 168 top-token checks and the 1,200-token comparison with the same sample and received the same results. I then repeated the input file four times, turned text copying off and generated 96 tokens from position 65,520 at each of the three temperatures. This crosses the 65,536 transition in a single answer. All 288 tokens matched both references. The draft used 18, 18 and 19 passes respectively. Peak junction during these five checks was 83 °C and memory peaked at 84 °C.

In the final build 246 Rust tests passed, with 10 ignored, and 38 Python tests passed. I compared the complete [embedded GPU objects](release-objects.json) in this executable with the build that introduced the image changes. All 11 were byte-identical, covering 2,416 functions. The exit-time HIP warning remains reproducible. These tests cover Linux gfx1100 on this host. I have no new measurements for Windows or a second GPU.

### Qwen4 regression check

I ran a [Qwen4 Q8 comparison](qwen4.json) on the merge and this branch with the fixed Rust text and 77 °C pacing. I used eight CPU threads, 32,768 context, 2 GiB reserve and four 4,096-token chunks followed by eight tokens each. With `PYROCLAST_STAMPS=1`, the GPU's `router, route` step took 10.4–10.6 ms on the merge and 10.5–10.6 ms on the new build. Median prefill was 4,584 and 4,675 tokens/s respectively. All four output files matched byte for byte. This is a check for unintended changes to another model. The small timing difference in one pair of launches is inconclusive.

## Image processing

On Linux gfx1100 the compiler spilled 16 vector registers in Muse's `v_dot`. Its working tile now stages 16 columns at a time instead of 32. The six 16-column products run in the same order. I checked the [11 GPU code objects](kernels.json) with ELF symbols and `llvm-readelf --notes`. The updated kernel has no private scratch bytes and no register spills. None of the 69 Muse kernels reported VGPR spills. Of 2,416 GPU functions only `v_dot` changed. The other ten code objects have identical instructions and read-only sections. Muse's read-only section holds 69 kernel descriptors. Outside the changed descriptor only offsets to relocated instructions differ.

This matters for sustained use because an entire picture can put seconds of work in the GPU queue. During a repeated 1,344 × 896 run with the tile change alone, the guard stopped the process at **90 °C junction**. The first read had finished and its saved output matched. I discarded the incomplete timing. The final image reader periodically waits for queued work before checking the thermal target. With pacing disabled the extra synchronizations stay off.

The [fixture generator](make-fixtures.py) and [image trials](vision.json) use `see FILE --model muse --out PREFIX`. Times below are the second read in each of two fresh processes at the 77 °C target. Peaks include both reads in each launch. Patches and FP32 embeddings matched byte for byte wherever a comparison was available.

| Pixels | Image tokens | Paced read 1 / 2 (ms) | Hottest junction °C | Compared with |
| --- | ---: | ---: | ---: | --- |
| 280 × 280 | 100 | 167 / 167 | 68 | Merge and unpaced tile change |
| 729 × 517 | 513 | 473 / 496 | 81 | Merge and unpaced tile change |
| 1,344 × 896 | 1,536 | 2,036 / 2,059 | 81 | Merge and unpaced tile change |
| 1,792 × 1,792 | 4,096 | 8,057 / 8,202 | 82 | Second paced launch only |

For the 1,344 × 896 image one unpaced comparison measured 1,633 ms on the merge and 1,609 ms with the tile change alone. Both peaked at 89 °C. That small timing difference needs more samples. I kept the extra thermal headroom at the cost of slower large images. I did not repeat the unpaced comparison at maximum size.

On the [live API test](routine/vision.json) I sent two different 1,792 × 1,792 images in consecutive turns of one conversation, then asked about both without sending a new image. The first request took 15.21 s and the second 15.07 s, including the model's prompt work and answer. The third reused 8,398 tokens, read 27 new tokens and took 0.325 s. All three color checks passed. The [test](vision_api.py) generates the two images in memory.

## Reproducing the tests

Use [the Mainframe setup](../../../LINUX.md#glimmer-unbound-on-mainframe) and run from the root of this branch. Start one guarded session in a separate terminal. This temporarily takes the GPU away from NemoChonk. These clients produce synthetic traffic and consume several minutes. Do not mix in other clients.

```bash
export PYTHONPATH="$PWD/tools"
d=docs/bench-results/mainframe-glimmer-20261225
out=$(mktemp -d)
base=http://127.0.0.1:18083
settings="RX 7900 XTX 24 GiB, Ryzen 7 5700X, 96 GB DDR4-2133, Linux, $(git rev-parse --short HEAD), 77 C, cutoff 90 C, tools/mainframe-glimmer.sh"
python3 -B tools/bench.py --base "$base" --rounds 3 --out "$out/bench" \
  --gpu 'AMD Radeon RX 7900 XTX' --cpu 'AMD Ryzen 7 5700X' --ram-gib 96
sed 's/8083/18083/g;s/8082/18082/g' tools/server_test.py > "$out/server_test.py"
python3 -B "$out/server_test.py"
python3 -B tools/bench_coder.py --base "$base" --out "$out/coder.json" \
  --marker mainframe-glimmer --rounds 1 --settings "$settings"
for test in mix vision_api final_reply; do
  python3 -B "$d/$test.py" --base "$base" --settings "$settings" --out "$out/$test.json"
done
```

The separate [direct](direct.py), [long reply](long_replies.py) and [two-API](roundtrips.py) diagnostics deliberately check stricter expectations for an explicit reasoning opt-out. They can exit unsuccessfully on the original engine, including this branch, even for a correct tool call. All use the same `--base`, `--settings` and `--out` options as the scripts above. The results of the discarded experiments remain for comparison.

For context checks use a fresh server for each profile and a new output directory. For a `--256k` session, record the flag, 512-token chunk and 74 °C target in `settings`. For the histories test, use another fresh server.

```bash
out=$(mktemp -d)
python3 -B tools/context_test.py --base "$base" --settings "$settings" --arch muse --out "$out/context.json"
python3 -B "$d/near_limit.py" --base "$base" --settings "$settings" \
  --previous "$out/context.json" --out "$out/near.json"
# After a fresh launch
python3 -B "$d/histories.py" --base "$base" --settings "$settings" --out "$out/histories.json"
```

The separate [BetterBench](https://github.com/GGZ14/BetterBench/tree/2e6e42a0d8257c3777d11a6e98a6697edad3d822) check used version 26.12.1.1 and the original v1 corpus. It uses a different scoring method from `tools/bench.py`. Use the same Glimmer session to repeat it.

```bash
betterbench run --endpoint "$base/v1" --model Muse-Glimmer-1.5-30B-Unbound-Q4_K_M \
  --quick --decode --no-update-check --no-html --out "$out/betterbench.json" \
  --note "settings=$settings" --note "quant=Q4_K_M" --note "DFlash=Q4_0"
```

For the run with reasoning off, replace `betterbench run` with `python3 "$d/bb_no_reasoning.py" run` and add `--note "reasoning_effort=none"`. This [small wrapper](bb_no_reasoning.py) passes an extra field through BetterBench's request API. It uses version 26.12.1.1 and leaves the corpus, timing and scoring code alone.

### Standalone GPU tests

The CLI launches its own model. Run it only with the service stopped and the GPU reserved. The session launcher restores NemoChonk automatically on exit, so leaving an interactive session does not free the card. I held Mainframe's existing GPU locks, checked for an idle service, stopped it, ran each command in isolation and restored both service ports at the end of each batch.

```bash
source tools/env-mainframe.sh
sample=$(mktemp)
cat src/engine.rs src/nemochonk/graph.rs > "$sample"
cat "$sample" "$sample" "$sample" "$sample" > "$sample.long"
export PYROCLAST_MUSE_LONG_DRAFT=1
args=(--model muse --ctx 131072 --reserve 2 --chunk 1024 --park 24 --tail-checkpoint on)
run_glimmer_check() {
  if pgrep -x pyroclast >/dev/null; then
    echo "An engine is running" >&2
    return 1
  fi
  python3 -B tools/glimmer_guard.py -- target/release/pyroclast "$@"
}
run_glimmer_check check "${args[@]}" --text "$sample" --n 24
run_glimmer_check same "${args[@]}" --text "$sample" --at 5000 --n 200
run_glimmer_check same "${args[@]}" --text "$sample" --at 180,2042 --n 64 --frequency 0.12 --repeat 1.03
run_glimmer_check same "${args[@]}" --text "$sample" --at 180 --n 72 --json any
run_glimmer_check same "${args[@]}" --text "$sample.long" --at 65520 --n 96 --copy 0
```

The [width](widths.patch) and [mixed](long-mix.patch) diagnostics each replace the CLI `bench` command for one experiment. Apply each separately with `git apply` to its own disposable checkout of [a217561](https://github.com/tuukka-miettinen/Pyroclast/commit/a217561687b39ec3aaa8750855b9465c35776fb9). The tests reuse prompt state and compare every generated token before summarizing. I compiled the temporary source with the same GPU objects, Rust's `-C target-cpu=x86-64-v3 -C opt-level=2 -C panic=abort -C codegen-units=16`, and the checkout's generated `OUT_DIR`. The two invocations below refer to separate builds. Both need the fixed Rust sample and the same exclusive guard as above.

```bash
# With widths.patch
run_glimmer_check bench --model muse --text "$sample" --ctx 262144 --reserve 1.25 \
  --chunk 1024 --park 8 --copy 0 --tg 128
# With long-mix.patch
run_glimmer_check bench --model muse --text "$sample" --ctx 131072 --reserve 2 \
  --chunk 1024 --park 8 --copy 0 --tg 160
```

The saved standard runs contain synthetic responses. The coding, image, history and long-context diagnostics keep measurements, hashes or expected-answer checks. No external tools, generated programs or real client conversations were used for these tests.
