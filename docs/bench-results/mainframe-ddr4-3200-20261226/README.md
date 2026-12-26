# Mainframe NemoChonk performance on 26 December 2026

**Faster RAM helped the first token more than the software update did.** At 3200 MT/s the wait on a short prompt fell from 308 ms to 255 ms on the same executable. With RAM held at 3200, the pre-merge and merged builds clocked 254.7 and 253.3 ms respectively. After a 16K prompt, generation was 9.4% slower on the 3200 boot, with different generated responses. For eight concurrent clients the two builds were effectively tied at 211 tok/s combined.

**Read the two comparisons separately.** The first keeps the executable fixed and compares two boots. The second keeps the RAM at 3200 MT/s and changes only the build. Rates are tokens per second unless marked otherwise. Higher rates help. Lower time to first token (TTFT) means a shorter wait for the first streamed token, which can include reasoning.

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

The benchmarks do not certify memory stability. The earlier Memtest86+ run was at 2933. Check [stability at the current settings](../mainframe-ddr4-20261225/README.md#4-check-stability) before changing timings again.

## Upstream merge at DDR4-3200

[Before](https://github.com/tuukka-miettinen/Pyroclast/commit/aee057293a1431cf1984e4c2410129b59906c6e2) is the existing 0.5.11 service build. [After](https://github.com/tuukka-miettinen/Pyroclast/commit/1838ebe2b236658ad10a9ff019b48b7909e3109f) includes [upstream 0.6.1 through ffb1d4a](https://github.com/AlienTekOrigin/Pyroclast/commit/ffb1d4a937e7e0537803e3d708c643973bdd7668) and the Linux integration fixes. These numbers measure the whole merge with Mainframe's saved expert profile and `--parallel 8`.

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

## Validation on the 7900 XTX

- The release build passed 301 Rust tests with 14 ignored by default. Eight additional tests against local model files and 52 Python tests passed. See [checks.json](checks.json).
- Top tokens agreed at both test positions (24/24). With swaps disabled, the merged build matched all 600 solo control tokens, all 1,304 tokens across 16 fork scheduler requests including resumption, and all 512 tokens in four upstream slots. These are within-build correctness comparisons. The [GPU record](verification.json) includes kernel metadata and the temperature peaks.
- The Mainframe scheduler passed all 59 server checks and nine concurrency checks, including priority interruption and exact JSON resumption. The Hermes, Responses API and simultaneous tool-call suites passed.
- The upstream scheduler passed nine server checks with `--slots 4 --card 12`. The automatic capacity of 442,368 tokens did not trigger the pressure case. A separate attempt at `--ctx 49152` produced three correct answers but missed the pause assertion because that flag caps each chat. Using `--card 12 --reserve 4.875` with automatic context reduced shared space to 151,552 tokens. The test then observed a pause and verified all three answers after resumption. All ten checks passed.
- [Alternate-model smoke tests](alternates.json) loaded Glimmer Unbound and DeepSeek V4.1 Flash IQ2_XXS one at a time at 131,072 context. Each returned `OK` on both test ports. The other launcher correctly refused to start while the GPU was reserved. Both restored the normal NemoChonk service. These checks cover model loading and short replies only.
- The integration fixes cover the multi-chat index grid on gfx1100, long-prompt scratch space and a Qwen4 test with invalid rotary positions. The hardware tests passed after these fixes. Some CLI checks still printed a ROCm `SharedSignalPool` warning on exit, also seen on the previous build. The processes exited before the next test. The gfx1100 compiler still reports register spills in the two new search kernels.

Run `python3 compare.py` from this directory to validate the saved records and print the tables without a GPU. Percentage changes use unrounded medians. Negative changes in latency mean less waiting.
