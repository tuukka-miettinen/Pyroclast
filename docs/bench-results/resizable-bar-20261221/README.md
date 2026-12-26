# Resizable BAR on mainframe-ai, December 21, 2026

Linux 7.0.0-48, Ryzen 7 5700X (AVX2), 92 GiB RAM, RX 7900 XTX 24 GiB,
NemoChonk Nano 95B A7B MXFP4_MOE. The [driver report](device.txt) shows
a 32 GiB BAR and 25,753,026,560 bytes of visible VRAM, equal to total VRAM.
The [pre-reboot report](../linux-tuning-20261221/balanced.json) showed
256 MiB visible. PCIe remained at 16 GT/s on 16 lanes.

Both runs used the same binary and the balanced Linux power profile with
automatic GPU power management, the default 315 W cap and huge pages enabled.
Settings were `--ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32`.

## Loopback API

One round per fresh server using `python3 tools/bench.py --rounds 1`.
The [previous run](../linux-tuning-20261221/live/2026-12-21-pyroclast-xtx-105444/README.md)
and [new run](2026-12-21-pyroclast-xtx-114405/README.md) both passed 12/12
sanity checks. Random prompt markers and generated text vary. The new short
and 16K completions reached the 512-token cap.

| Prompt | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Short | 121.0 | 119.0 | 80.4 | 82.6 |
| 4K | 2,995.1 | 3,038.2 | 93.5 | 95.6 |
| 16K | 3,671.4 | 3,717.9 | 92.2 | 92.3 |

## Fixed prompts

The [before](../linux-tuning-20261221/direct.txt) and [after](direct.txt)
runs used the same three 16,384-token source-code slices, recreated using
the [round 3 procedure](../prefill-tuning-20261221/round3/README.md).
The source file checksum was verified before the run. All 768 generated
IDs matched exactly, as confirmed by [token file checksums](tokens.sha256).
Both runs had 5,485 experts in VRAM when ready and reported 128 microseconds
per expert over PCIe. The new startup log initially reported 17.3 GiB in
use just after the server stopped. This fell to under 5 GiB during loading,
and the explicit 2 GiB reserve and final allocation were unchanged.

| Median rate | Before (tok/s) | After (tok/s) | Change |
| --- | ---: | ---: | ---: |
| Prefill | 3,721 | 3,744 | +0.6% |
| Generation | 154.0 | 154.4 | +0.3% |

This is a before-and-after comparison across a reboot. Small differences
of this size could be ordinary run-to-run variation.
