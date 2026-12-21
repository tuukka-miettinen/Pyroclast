# Short-prompt prefill on the Ryzen 7 5700X

The server can change its estimate of CPU work for each new chunk.
On short inputs many missing experts have only a few tokens to process.
Computing more of those on the CPU lets the GPU spend less time waiting
for weights over PCIe. Long chunks benefit from GPU batching.

## Settings and reproduction

Both builds used NemoChonk Nano 95B A7B MXFP4_MOE on Ubuntu 26.04,
Ryzen 7 5700X (8 physical cores, AVX2), RX 7900 XTX (24 GiB, gfx1100),
92 GiB RAM, HIP 7.1, LLVM 21.1.8 and Rust 1.99.1. The GPU had a 315 W cap
and 0 mV voltage offset. The benchmark client used loopback, one request
at a time. Server settings on the baseline (`5dfab15`) were

```bash
PYROCLAST_HUGEPAGES=1 tools/run-linux.sh serve --ctx 262144 --reserve 2 --threads 8 \
  --chunk 16384 --prefill-cpu-cost 64 --prefill-flush-events 32 \
  --prefill-stage-parts 32 --port 8083,8082 --tailscale on
```

The candidate added `--prefill-cpu-cost-1k 4`. Its estimate is
`min(64, 4 * max(1, new_tokens / 1024))` per chunk, using the number
of uncached tokens. The option is off by default. The fixed multiplier
continues to apply if the option is omitted.

For each build, start a fresh service, then run the following from the
repository root. The input file is a local copy of previously published source.

```bash
d=docs/bench-results/short-prefill-20261221
for path in src/engine.rs src/nemochonk/graph.rs src/nemochonk/model.rs src/server.rs src/grammar.rs
do
    git show 48e1d33:"$path"
done > "$d/source.txt"
sha256sum "$d/source.txt"
python3 "$d/matched.py"
```

The source SHA-256 was `4630fcb9c6d5a65591e0b0f0bb52b764452eaef19cc7cee571bfad4730ad7b22`.
Each of three rounds used different slices. Both builds saw the same slices
in the same order. An unrelated request arrived after the third baseline
round, so the comparison uses only the first three complete rounds.
These measurements isolate prefill and time to first token. The short
completions do not measure sustained generation speed.

## Matched prompt results

Across all 15 pairs, total prefill fell from 14,549.4 to 12,921.6 ms
(11.2% less). Total time to first token fell from 14,810.2 to 13,187.5 ms
(11.0% less). Both times improved in every pair. Every reply was OK and
all requests reported zero cached tokens. See the [baseline](before.jsonl)
and [candidate](after.jsonl) records. The four time columns show medians
for each group of three, and savings use the sum of times within each group.

| Fresh tokens | Before prefill (ms) | After prefill (ms) | Before first token (ms) | After first token (ms) | Prefill time saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 135–168 | 534.7 | 459.6 | 550.9 | 475.9 | 14.4% |
| 465–506 | 755.9 | 660.7 | 768.5 | 673.4 | 11.2% |
| 980–1,095 | 1025.6 | 875.8 | 1040.9 | 890.8 | 13.9% |
| 1,736–2,530 | 1114.5 | 986.3 | 1131.5 | 1010.0 | 12.2% |
| 3,446–4,648 | 1410.4 | 1301.1 | 1429.4 | 1320.5 | 7.2% |

The prompts varied in content and length. Results apply to fresh inputs
on this host. We did not measure follow-up requests with a long cached
history. Peak junction temperature was 90°C in both matched runs.

## Standard benchmark

The [one-round API benchmark](standard/README.md) on the warm candidate
used `tools/bench.py --rounds 1` with an eight-second pause before sending
prompts longer than 30,000 characters. Timings exclude these pauses.
All 12 sanity checks passed. The 16K case reached the generation cap.
The earlier baseline benchmark stopped at the 95°C junction cutoff
during the 16K case. The candidate peaked at 93°C with pauses. These
runs do not establish a change in cooling or sustained decode speed.

## Numerical checks

The [previous binary](baseline-check.txt) and [candidate](check.txt) each
matched prefill and decode on 47 of 48 top-token choices with `check --at
60,512,1024,3000 --n 12` on the fixed source. Each matched 11 of 12 at
position 512 and all 12 at each other position. At 512 the maximum KL
divergence rose from 0.004309 to 0.015888. All decode batch sizes from
2 to 8 matched single-token decode bit for bit. Moving an expert between
CPU and GPU can change rounding even though both paths evaluate the full
model. Identical replies across different scheduling settings are not guaranteed.

With [speculation enabled](same.txt), all 200 generated token IDs matched
the control at each temperature (0, 0.7 and 1) with `same --at 5000` on
the same input. ROCm 7.1 again reported SharedSignalPool warnings when
the standalone tests exited. The release suite passed 50 tests with
three ignored.

## API regression checks

All [38 server checks](server-tests.txt) passed in two parts. The
temperature guard stopped the client at a 95°C junction temperature
after 31 checks, during the retry of a cancelled 48,532-token prompt.
After cooling, we resumed at the retry with the server still running.
It reused 48,531 prompt tokens and returned the expected values.
The last seven checks used an extra eight-second pause before the
two-conversation test and peaked at 91°C.
