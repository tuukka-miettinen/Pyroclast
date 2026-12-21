# NemoChonk GPU prefill tuning, December 21

The RX 7900 XTX (gfx1100) now reads the second expert matrix in tiles of
32 columns instead of 64. Each lane unpacks eight rows for eight columns.
Sixteen consecutive lanes cover the packed bytes of one column. The tile
uses 20 KiB of local data share instead of 40 KiB. Weight layout, precision,
FP32 accumulation order, CPU/GPU work split and decode are unchanged.

All measurements here use mainframe-ai on Linux, RX 7900 XTX (24 GiB),
Ryzen 7 5700X (AVX2), 92 GiB RAM and NemoChonk Nano 95B A7B MXFP4_MOE.
The [previous AVX2 build](../round3/README.md) and this build use the same
settings and input file described there.

```sh
--ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32
```

## Source-code prompts

| Round | Previous prefill (tok/s) | New prefill (tok/s) | Previous decode (tok/s) | New decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,562 | 3,718 | 137.6 | 137.8 |
| 2 | 3,574 | 3,727 | 179.4 | 179.2 |
| 3 | 3,570 | 3,724 | 153.8 | 153.8 |
| Median | 3,570 | 3,724 | 153.8 | 153.8 |

Each build started in a fresh process. Three successive 16,384-token slices
of the source file each produced a 256-token greedy continuation. Median
prefill throughput rose 4.3%. Median prefill time fell from 4.589 to 4.399
seconds. See the [previous run](../round3/after.txt), [new run](direct.txt)
and [token checksums](tokens.sha256). All 768 generated IDs matched.

## Exploratory trials

The [sweep](sweep.txt) used the first 16,384-token slice, one round without
generation per variant, in one process with a shared expert cache. The first
and last runs use the original kernel. The row counts below describe
the output tile. K1 and K2 are column counts per step of each matrix.
The last column reports measured prefill throughput.

| Trial | Tokens × rows | Threads | K1 / K2 | Rows unpacked per lane in matrix 2 | tok/s |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | 64 × 256 | 128 | 32 / 64 | 16 | 3,562 |
| 1 | 128 × 128 | 128 | 32 / 64 | 16 | 3,595 |
| 2 | 128 × 128 | 128 | 32 / 64 | 8 | 3,622 |
| 3 | 128 × 256 | 256 | 32 / 64 | 8 | 3,716 |
| 4 | 64 × 256 | 128 | 32 / 32 | 8 | 3,722 |
| 5 | 64 × 128 | 64 | 32 / 64 | 16 | 3,481 |
| 6 | 128 × 128 | 128 | 64 / 32 | 8 | 3,563 |
| 7 | 64 × 128 | 128 | 32 / 64 | 8 | 3,672 |
| 0 | 64 × 256 | 128 | 32 / 64 | 16 | 3,571 |

Trial 4 kept the original workgroup and token grouping, so only the second
matrix kernel needed to change. Its small lead over trial 3 is within the
variation between baseline runs.

## Correctness checks

The same 4,097 input IDs were used for both builds. At the final 16 positions,
all 4,194,304 FP32 prefill logits were bit-identical. See the [checksums](logits.sha256)
and the [old](old-logits.txt) and [new](new-logits.txt) command output. Reproduce
with the same source file, passing the settings above to each logits command.
Stop the service before loading either engine.

```sh
tools/run-linux.sh tokens --file source.txt --n 4097 > prompt.ids
# Run once per build with a distinct output prefix.
tools/run-linux.sh logits --ctx 262144 --reserve 2 --threads 8 --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 --prefill-stage-parts 32 \
  --mode prefill --ids prompt.ids --from 4081 --out new
cmp old.prefill new.prefill
```

[Compiled code comparison](gpu-code.txt) found that only the gfx1100 NemoChonk
machine code changed among the 40 GPU code objects. Only the RX 7900 XTX
was tested on hardware. The [layout check](layout.py) separately verifies the
address calculation for all 3,145,728 weights of one second matrix against
the packed CPU layout.

See [release tests](unit.txt), [prefill versus decode](check.txt),
[speculative decoding](same.txt) and [API checks](server-test.txt).
The HIP driver still prints the existing SharedSignalPool warning when the
one-shot test commands exit.

## Live API benchmark

One fresh process per build, loopback HTTP, one request at a time,
`python3 tools/bench.py --rounds 1`. The requests include different random
markers, so the exact inputs and generation lengths vary. The
[previous run](../round3/candidate/2026-12-21-pyroclast-xtx-100451/README.md)
and [new run](candidate/2026-12-21-pyroclast-xtx-102013/README.md) both passed
all 12 sanity tests.

| Prompt | Previous prefill (tok/s) | New prefill (tok/s) | Previous TTFT (s) | New TTFT (s) |
| --- | ---: | ---: | ---: | ---: |
| Short | 122.5 | 121.5 | 0.41 | 0.41 |
| 4K | 2,971.2 | 2,966.3 | 1.41 | 1.42 |
| 16K | 3,504.8 | 3,662.5 | 4.71 | 4.50 |
