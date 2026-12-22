# Linux validation through `99836cd`

Tested on December 22, 2026 with a Ryzen 7 5700X (AVX2), RX 7900 XTX
(gfx1100), 92 GiB RAM, Ubuntu 26.04, HIP 7.1, LLVM 21 and Rust 1.99.1.
The server used NemoChonk Nano 95B MXFP4_MOE. The Qwen4 checks covered
kernels and file formats. Full Qwen4 and Muse inference were outside this run.

## Build and configuration

```bash
source tools/env-mainframe.sh
PYROCLAST_CHIPS=gfx1100,gfx1101 cargo test --release
PYROCLAST_CHIPS=gfx1100 cargo build --release
export PYROCLAST_HUGEPAGES=1
opts=(--ctx 262144 --reserve 2 --threads 8 --chunk 16384
      --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4
      --prefill-flush-events 32 --prefill-stage-parts 32)
```

The two GPU targets in the unit build exercise code object selection.
Only the RX 7900 XTX was used for inference. All 75 default tests passed.
Two additional tests passed with the local NemoChonk vocabulary and Qwen4
4-bit and 8-bit files. The optional CPU speed benchmark was skipped.

```bash
PYROCLAST_CHIPS=gfx1100,gfx1101 \
PYROCLAST_MODEL=../models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE \
PYROCLAST_QWEN4=../models/Qwen4-35B-A3B-GGUF \
cargo test --release real_ -- --ignored
```

## Checks

With the server stopped, the `tiles-test`, `kv-test` and `nv-test`
commands passed. The two commands below used the [fixed source text](../short-prefill-20261221/README.md#settings-and-reproduction)
from the earlier Linux runs as `$TEXT`.

```bash
tools/run-linux.sh check "${opts[@]}" --at 60,3000 --n 12 --text "$TEXT"
tools/run-linux.sh same "${opts[@]}" --at 5000 --text "$TEXT"
```

| Position | Best token matches | Mean KL | Worst KL |
| ---: | ---: | ---: | ---: |
| 60 | 12/12 | 0.000227 | 0.001471 |
| 3000 | 12/12 | 0.000147 | 0.001144 |

At temperatures 0, 0.7 and 1, both the control and speculative output
matched 200/200 tokens per temperature. HIP reported a SharedSignalPool
warning on exit from standalone GPU commands, also seen in the prior build.

For the API suite the server ran with `"${opts[@]}" --tailscale on` on
loopback ports 18083 and 18082. A temporary copy of `tools/server_test.py`
used those ports and pauses between heavier requests for cooling. All
assertions were unchanged.

All 40 checks passed. These included image input, tool calls, JSON schemas,
cancelling and retrying a 48,532-token request, switching between two chats
and queueing four requests. The highest sampled hotspot was 89°C.
The server accepted the discovered Tailscale hostname with its HTTPS
origin and returned HTTP 403 for an unrelated origin.

The deployed service answered on ports 8083 and 8082. Over Tailscale
HTTPS, a two-turn request with `reasoning_effort` set to `none` gave
both expected answers. The first prompt contained 4,826 tokens. The
follow-up reused 4,824 of its 4,841 tokens. Both `/status` and `/metrics`
returned data.
