## Linux validation through `5528b31`

Machine and software used for this run

- Ryzen 7 5700X (AVX2), RX 7900 XTX (gfx1100), 92 GiB RAM.
- Ubuntu 26.04, ROCm/HIP 7.1, LLVM 21.1.8, Rust 1.99.1.
- The GPU was already set to −20 mV and 315 W with automatic fan targets of 1,300 RPM and 85°C.
- The installed model was NemoChonk Nano 95B MXFP4_MOE. The official
  MXFP4 file with BF16 dense weights was covered by conversion unit
  tests only. No full Qwen4 model or other GPU was exercised.

The server used this command with the default 16,384-token chunk.

```bash
PYROCLAST_HUGEPAGES=1 tools/run-linux.sh serve --ctx 262144 --threads 8 --reserve 2 \
  --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4 --prefill-flush-events 32 \
  --prefill-stage-parts 32 --port 8083,8082 --tailscale on
```

### Partial attention tiles

The first merged build failed the first-positions case in `tiles-test`.
The last group of 16 keys may be incomplete. Each matrix multiplication
needs all the lanes in the wave. Writing the entire group to the space
already reserved in each 2,048-entry row keeps the wave active. The softmax
kernel masks entries outside the valid range. See the [original result](tiles-before.txt)
and [release result](tiles-after.txt) against the same CPU reference.
The tolerance remains 3e-7.

### Reproduction

The standalone checks used the same context, reserve, threads, huge page
and prefill options with the server stopped. They used the [same source
input](../short-prefill-20261221/README.md#settings-and-reproduction) as
the short-prompt tests. The commands were `check --at 60,3000 --n 12 --text FILE`
and `same --at 5000 --text FILE`. The latter compares speculative and
ordinary decoding within this build. The AMD runtime reported
SharedSignalPool warnings when the standalone processes exited.


The default release test suite passed 59 tests with three ignored.
[Prefill and decode](check.txt) agreed on 24 of 24 best tokens. The
sampler matched the reference in all four modes. [Speculative decoding](same.txt)
matched all 200 tokens at each of three temperatures (0, 0.7, 1).

The service returned HTTP 503 with the engine, version and model name
while loading. After startup, local and Tailscale health checks returned
HTTP 200. With the discovered host in the Host header, the matching HTTPS
origin received 200, while HTTP and an unrelated origin received 403.

All [40 server checks](server-tests.txt) passed. The test runner added
cooldowns of 4, 6, 10 and 8 seconds before the image tests, long prompt
disconnect, retry and multi-chat tests respectively. Requests and
assertions were unchanged. The highest sampled hotspot was 90°C.

The [standard benchmark](standard/README.md) ran one round using
`tools/bench.py --rounds 1` on the warm server, with an eight-second
pause before requests over 30,000 characters, outside the timed interval.
All 12 sanity checks passed. The short case reached the 512-token limit.
The highest sampled hotspot was 91°C. This run measures the merged
configuration and does not isolate the effect of any single change.
