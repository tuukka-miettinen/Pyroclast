# Linux memory, scheduling and GPU measurements

Measured on mainframe-ai, December 21, 2026. Linux 7.0.0-48-generic,
Ryzen 7 5700X (8 cores, AVX2), 92 GiB RAM and an ASUS TUF RX 7900 XTX
OC (gfx1100, 24 GiB). Pyroclast served NemoChonk Nano 95B A7B MXFP4_MOE
with the [previous GPU optimizations](../prefill-tuning-20261221/round4/README.md)
and these settings.

```sh
--ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32
```

## Large pages

The host kernel uses transparent huge pages in madvise mode. Setting
`PYROCLAST_HUGEPAGES=1` requests large pages for the large anonymous
expert mapping before HIP registers it. The system-wide policy stays
unchanged. Actual availability depends on the kernel and memory fragmentation.

| Test | Normal pages | Large pages |
| --- | ---: | ---: |
| Page locking, seconds | 13.0 | 6.5 |
| Time to ready, seconds | 33.1 | 26.4 |
| Anonymous huge pages at readiness, KiB | 0 | 48,463,872 |
| Warm four-chat generation, tok/s | 113.3 | 113.6 |
| 16K source prefill, median tok/s | 3,724 | 3,721 |
| Source continuation, median tok/s | 153.8 | 154.0 |

The first four rows come from separate fresh runs of `tune --n 256 --set swaps
--to 16,32,32,16` using the settings above. The warm comparison uses the final
16-swap run on each build. Doubling the swap limit had no consistent benefit.
The earlier 16-swap run started with a colder expert cache. See
[normal pages](tune-0.txt), [large pages](tune-1.txt) and process memory
[before](memory-0.txt) and [after](memory-1.txt).

The last two rows compare the [previous build](../prefill-tuning-20261221/round4/direct.txt)
and [new build](direct.txt) on the same three 16,384-token source-code slices.
All three [256-token continuations](tokens.sha256) matched byte for byte.
The gain is in startup time. The steady-state measurements are effectively
unchanged.

## Linux and GPU settings

The CPU used amd-pstate-epp in active mode with boost enabled, the balanced
profile and balance_performance preference. PCIe negotiated 16 GT/s on
16 lanes. The AMD GPU driver reported 256 MiB of CPU-visible VRAM, automatic
power management, and its default 315 W cap. No clock, voltage or firmware
changes were applied.

[GPU telemetry](balanced.json) came from two long requests against the
previous build using `python3 tools/bench_linux_power.py --rounds 2` at
200 ms sampling intervals. Prefill median power was 315 and 314 W, and the
highest junction temperature was 97 C. Decode median power was 240.5 and
238 W, with a peak junction temperature of 82 C. Short power samples can
exceed the nominal cap. The driver readings are snapshots, and no sustained
thermal or voltage stability test was performed.

[CPU affinity](affinity.jsonl) and [scheduler](uclamp.jsonl) runs used a
warmed local server, temperature 0, a 256-token cap, no reasoning and repeated
short programming questions. In the second test, the default layout was
compared with pinning the eight expert workers to CPUs 0 through 7 and
the main thread to CPU 8, a minimum utilization clamp of 1024 on those
threads, and both settings together. Reversing the order on two prompts
showed no consistent gain. Affinity and scheduler hints were restored.
The SSH session lacked permission to hold the system performance profile.

## Draft threshold and validation

The [draft threshold sweep](draft.txt) used the same four tune prompts with
256 tokens per response. After warmup, the two runs with the default 0.35
scored 111.7 and 113.7 tok/s. Neither 0.45 nor 0.55 clearly improved on
that range. The lower threshold 0.2 fell to 106.5 tok/s. The service keeps
the default.

[Unit tests](unit.txt), [prefill versus decode](check.txt) and
[speculative decoding](same.txt) passed. The baseline HIP SharedSignalPool
warning still appears on exit from one-shot processes.

## Running service

The user unit now sets `PYROCLAST_HUGEPAGES=1` in the hugepages.conf drop-in.
Time to ready in the service log changed from 32.9 to 26.7 seconds.
The [running process](live-memory.txt) used 48,463,872 KiB of anonymous
huge pages. [All 38 server checks](server-test.txt) and all 12 sanity tests in
[one standard API round](live/2026-12-21-pyroclast-xtx-105444/README.md)
passed. The 16K completion reached the 512-token generation cap.
