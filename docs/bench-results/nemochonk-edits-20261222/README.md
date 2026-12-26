# Reusing a prefix when the edit moves

Tested December 22, 2026 on Linux with a Ryzen 7 5700X (8 physical
cores, AVX2), RX 7900 XTX (24 GiB, gfx1100), 92 GiB RAM, HIP 7.1,
LLVM 21 and Rust 1.99.1. Both servers ran NemoChonk Nano 95B A7B
MXFP4_MOE with its MTP draft and the [December 22 expert profile](../linux-prefill-20261222/README.md).
The baseline was [the first tail checkpoint implementation](../nemochonk-tail-20261222/README.md)
at `c1f21eb`. Both versions used the same settings.

```bash
export PYROCLAST_HUGEPAGES=1
opts=(--ctx 262144 --reserve 2 --threads 8 --chunk 16384
      --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4
      --prefill-flush-events 32 --prefill-stage-parts 32
      --prefill-ahead on --tail-checkpoint on)
tools/run-linux.sh serve "${opts[@]}" --tailscale on
```

## How it works

The last checkpoint before a question cannot help when an earlier field
changes. With at least three spare buffers and a long enough final chunk,
the engine keeps up to two intermediate states. One is 96 to 223 tokens
before the end of the chunk. The other usually covers edits in the last
1,024 to 2,271 tokens by reusing or moving a boundary between existing
recurrent passes.

When the server sees an edit, it also knows how many tokens matched past
the last checkpoint it could restore. During replay it can save the state
at that position rounded down to a 128-token boundary. The next edit
at the same position can reuse more of the prefix. This also lets a
short replay rebuild the near-end checkpoint for a later edit.

A checkpoint is usable only if the entire prefix through it still matches.
No output text is cached. Existing limits on recurrent state slots and
checkpoint buffers apply. The model still gets its ordinary prompt-end
checkpoint. Each intermediate state occupies about 30 MiB of the existing
pool, so fewer old checkpoints may survive. The feature skips pictures,
is specific to NemoChonk and defaults to off.

## Matched edit test

Run [edits.py](edits.py) from the repository root with `--text` pointing
to the [fixed source text](../short-prefill-20261221/README.md#settings-and-reproduction).
The running baseline used loopback port 8083. A fresh candidate server
used 18083 and 18082 with `--port 18083` on the test client.
After creating `source.txt` as linked above, run

```bash
python3 docs/bench-results/nemochonk-edits-20261222/edits.py \
    --text docs/bench-results/short-prefill-20261221/source.txt --port 8083
```

The client streams one request at a time with greedy sampling, reasoning
off and a 16-token limit.

Each document starts with a label. A color follows the code, then a
checklist and a revision number. The seven requests per document consist
of an initial question, a revision change, three color changes above
the checklist, a further revision change and a control changing the label
on the first line. The expected answer is all three fields.

All 14 answers matched the expected fields on each build. These are
arithmetic means in milliseconds. TTFT measures time to the first token
on the loopback client. See the [baseline](before.jsonl) and
[candidate](after.jsonl) for individual timings and token counts.

| Request | Count | Baseline prefill | Candidate prefill | Baseline TTFT | Candidate TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Color above checklist | 6 | 2407.68 | 706.05 | 2433.32 | 726.75 |
| Final revision | 4 | 284.82 | 265.18 | 304.74 | 284.65 |
| Initial or first-line change | 4 | 2420.35 | 2493.00 | 2445.80 | 2518.58 |
| All | 14 | 1804.77 | 1090.64 | 1828.72 | 1112.39 |

On document A (6,041 tokens), the first color change reused 4,096 tokens.
The next two reused 5,632. On B (14,062 tokens), the corresponding
counts were 12,288 and 13,312. The baseline read both documents from the
beginning for every color change. Both builds reread the entire document
after the first-line change.

The six color changes averaged 70.7% less prefill time. Full reads took
3.0% longer. The baseline already had a warm expert cache and the candidate
had just started, so the cost of the extra checkpoint is hard to isolate.
These are two synthetic documents in a fixed order. The mixed average
depends on how often the edits land near the end. This test measures
prompt reuse and cannot establish a change in decode speed.

## Repeat after deployment

After two HTTPS requests warmed the deployed service, a [loopback
repeat](live.jsonl) of the same sequence answered all 14 requests
correctly. Mean prefill for color changes was 708.48 ms, down 70.6%
from the original baseline. Full reads took 2,478 ms on average, up
2.4%. Over the 14 requests, mean prefill was 1,087.33 ms and mean TTFT
was 1,109.07 ms. The two candidate runs share one baseline.

## Verification

- Release unit tests passed (77 passed, 3 ignored). The boundary test
  checks chunk lengths through 16,384, ring capacity and alignment.
- On both builds, tokenize the fixed text with `tokens --file source.txt
  --n 12800` and compare the results of `logits --mode prefill --from
  12671` with the same IDs and server options above, omitting networking.
  All 129 full-prefill rows matched byte for byte, SHA-256
  `98a1c44ea0917c6da3578fab3e993ac4f046166fbc58bd99b7f8ddb2da7cb419`.
  The edit test compares answers, without dumping logits on replay.
- [check](check.txt) agreed on 48/48 best tokens. With the same source
  text, [same at 5,000](same.txt) reproduced all 200 tokens at each of
  three temperatures. `PYROCLAST_SUMS=1` verified all 14,848 experts.
  The standalone commands still printed the HIP SharedSignalPool
  warning on exit.
- The [standard benchmark](standard/README.md) ran one round with a
  cooling pause before the long prompt. All 12 sanity checks passed.
  The 16k case reached the 512-token output cap.
- All 40 checks in `tools/server_test.py` passed on the candidate
  (loopback ports changed to 18083 and 18082 and cooling pauses added).
  The highest sampled GPU hotspot was 91 °C in this suite, below the
  95 °C test cutoff.
- The deployed server returned the expected answer over Tailscale HTTPS.
  Its follow-up reused 4,824 of 4,841 tokens.
