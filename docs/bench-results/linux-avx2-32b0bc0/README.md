# Linux validation of upstream 32b0bc0

Tested December 21, 2026 on Ubuntu 26.04, kernel 7.0.0-48-generic,
Ryzen 7 5700X (8 physical cores, AVX2), RX 7900 XTX (gfx1100, 24 GiB),
92 GiB RAM, HIP 7.1, LLVM 21.1.8 and Rust 1.99.1. The model was
NemoChonk Nano 95B A7B MXFP4_MOE. Resizable BAR was enabled, GPU
power management was automatic with a 315 W cap and 0 mV offset, and
`PYROCLAST_HUGEPAGES=1` was set.

The CPU implementation comes from upstream `45ee253`. This replaces the
previous Linux AVX2 kernels, including the third tuning round. Linux
affinity still respects the process CPU mask. The prefill scheduling and
gfx1100 GPU changes from [round 4](../prefill-tuning-20261221/round4/README.md)
are retained.

## Fixed source prompts

The [previous Linux build](../resizable-bar-20261221/direct.txt) and
[merged build](direct.txt) processed the same three 16,384-token source
slices with 256 greedy output tokens per slice. The input was recreated
using [the round 3 commands](../prefill-tuning-20261221/round3/README.md)
and its SHA-256 matched. The medians below are from one three-round
invocation per build. The small differences may reflect run-to-run variation.

| Build | Prefill (tok/s) | Generation (tok/s) |
| --- | ---: | ---: |
| Previous | 3,744 | 154.4 |
| Merged | 3,760 | 155.1 |

All 768 output token IDs matched the [previous checksums](../resizable-bar-20261221/tokens.sha256).
See [merged checksums](tokens.sha256).

## Reproduction

Run one engine at a time. Stop the service before running the standalone
commands. Use Bash with the Linux build environment from [LINUX.md](../../../LINUX.md).

```bash
export PYROCLAST_HUGEPAGES=1
opts=(--ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32)
tools/run-linux.sh bench "${opts[@]}" --pp 16384 --tg 256 --rounds 3 --park 0 --text source.txt --save candidate
tools/run-linux.sh tokens --file source.txt --n 4097 > prompt.ids
tools/run-linux.sh logits "${opts[@]}" --mode prefill --ids prompt.ids --from 4081 --out new
tools/run-linux.sh check "${opts[@]}" --at 60,3000 --n 12
tools/run-linux.sh same "${opts[@]}" --at 5000
tools/run-linux.sh gdn-test
tools/run-linux.sh attn-test
```

With the server running on ports 8083 and 8082 using the same options,
run the following clients in sequence.

```bash
python3 tools/bench.py --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 7 5700X" --ram-gib 92 --rounds 1
python3 tools/server_test.py
```

## Correctness and coverage

- [Release tests](unit.txt) passed 48 tests. The explicitly enabled
  [NemoChonk vocabulary test](vocab.txt) also passed. AVX-512 comparisons
  skip on this processor. The [unsupported backend check](unsupported.txt)
  confirmed that `probe --simd avx512` rejects the request.
- [Prefill logits](logits.txt) at the final 16 positions of the 4,097-token
  input matched all 4,194,304 FP32 values in the reference by file hash.
  Compare [current](logits.sha256) and [round 4](../prefill-tuning-20261221/round4/logits.sha256).
- [Prefill and decoding](check.txt) agreed on the top token for all 24
  positions. [Speculative decoding](same.txt) reproduced all 200 tokens at
  each of three temperatures (0, 0.7 and 1).
- Qwen4 [linear attention](gdn.txt) and [attention](attn.txt) passed
  synthetic GPU tests. Qwen4 weights were unavailable for full inference.
  This run covers Linux and gfx1100 only.
- ROCm 7.1 still reports SharedSignalPool warnings when the standalone
  commands exit, as in the previous build.

## Live API

The [one-round API benchmark](live/2026-12-21-pyroclast-xtx-125530/README.md)
passed 12 of 12 sanity checks. With a 16,359-token synthetic prompt,
prefill reached 3,692.3 tok/s and generation reached 89.9 tok/s. The
completion hit the 512-token cap. This request used different content
from the fixed source benchmark. Both the health endpoint and model
listing reported 262,144 tokens over Tailscale HTTPS.

All 38 [server checks](server-test.txt) passed, including image input, chat
restoration, tool calls and four concurrent requests.
