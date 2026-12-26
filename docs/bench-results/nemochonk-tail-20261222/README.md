# Reusing a long document when the question changes

Tested December 22, 2026 on Linux with a Ryzen 7 5700X (8 physical cores,
AVX2), RX 7900 XTX (24 GiB, gfx1100), 92 GiB RAM, HIP 7.1, LLVM 21 and
Rust 1.99.1. Both runs used NemoChonk Nano 95B A7B MXFP4_MOE, the MTP
draft and the [same expert profile](../linux-prefill-20261222/README.md).
The baseline was `df2aef8`. The candidate added `--tail-checkpoint on`.

## Why the end matters

A saved state at the very end of a prompt is too late when the user
changes the final question. Before this change the engine could fall back
to the start of the document. For long text prompts the new option saves
one additional state just before the tail. The next request can use it
only if **every token** through that position matches. Generation still
runs on every request.

The engine splits the last chunk of recurrent processing at a multiple
of 128 tokens. This respects the 16-token recurrence tiles and 128-token
matrix tiles. The copy uses a spare checkpoint buffer and leaves another
available for the normal end checkpoint. The attention and expert batches
keep their original sizes. The model weights, context size, precision,
and number of checkpoint buffers stay the same.

The option defaults to off. It skips prompts with pictures, final chunks
under 2,048 new tokens and requests with fewer than two spare buffers.
The saved prefix leaves 96 to 223 tokens in the final chunk. Edits before
the checkpoint can still require processing most or all of a document.
Each extra state costs about 30 MiB of the existing checkpoint pool and
can displace an older checkpoint sooner.

## Test protocol

Start one server at a time from the corresponding checkout with these settings.

```bash
export PYROCLAST_HUGEPAGES=1
opts=(--ctx 262144 --threads 8 --reserve 2 --chunk 16384
      --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4
      --prefill-stage-parts 32 --prefill-flush-events 32 --prefill-ahead on)
tools/run-linux.sh serve "${opts[@]}" --tailscale on  # add --tail-checkpoint on for the candidate
```

Run [branches.py](branches.py) from the repo root with `--text` pointing
to the [fixed source text](../short-prefill-20261221/README.md#settings-and-reproduction).
The baseline used the running service on loopback port 8083. The candidate
used a fresh instance on loopback port 18083 with `--port 18083` on
the client. Each document starts with a label and ends with a question.
The next three requests change the requested color. A final control also
changes the label on the first line. Answers must contain both fields.
The client sends one request at a time with greedy sampling, no reasoning,
and a 12-token cap.
## Changed-question results

Both builds returned the two expected words on all ten requests.
The six revised questions went from 2,277.7 to 317.3 ms of prefill
on average, a reduction of 86.1%. Average time to first token (TTFT)
went from 2,307.1 to 337.8 ms. Times in this table are arithmetic
means over three edits per document.

| Document | Tokens reused per edit | Tokens read per edit | Prefill before / after (ms) | TTFT before / after (ms) |
| --- | ---: | ---: | ---: | ---: |
| A | 5,632 | 110–111 | 1,471 / 309 | 1,499 / 329 |
| B | 13,312 | 154–155 | 3,084 / 325 | 3,115 / 347 |

All four requests with a fresh or changed initial prefix reported zero
reused tokens. Their average prefill time increased from 2,316 to 2,389 ms
(3.1%). This is a small sample with different initial expert cache histories.
The gains depend on repeated inputs with late edits. These tests do not
measure ordinary generation speed. See the [baseline](before.jsonl)
and [candidate](after.jsonl) for individual timings.

## Numerical checks

For the fixed source, `tokens --file "$TEXT" --n 16384` produced a single
input for both builds. With the server stopped, the `logits` command used
`--mode prefill --from 16255`. The two files were byte-identical across
129 positions and 262,144 logits per position, including the final position
before the extra boundary and all 128 after it. Their SHA-256 was
`4a6fd2650eb8e725f719e88401a357ba0ca8035a4b7fbfbae9c6e6b3673ee74e`.
This compares the first full prefill. The changed-question test above
checks answers and token reuse after restoring the state.

The candidate passed 77 release tests, with three optional tests skipped.
The unit build targeted gfx1100 and gfx1101, with hardware testing on
gfx1100 only. [Prefill vs decode](check.txt) matched 48/48 best tokens
at positions 60, 1024, 3000 and 4096. Standalone commands still printed
the HIP SharedSignalPool warning on exit.

The [speculative decoding test](same.txt) reproduced all three 200-token
continuations from the previous build at temperatures 0, 0.7 and 1.
Both control and speculative output matched, and the integrity check
verified all 14,848 experts.

The [standard API benchmark](standard/README.md) passed 12/12 sanity
checks in one round after the changed-question trials. A wrapper around
`tools/bench.py` inserted eight seconds of cooling before requests
over 30,000 characters. The short and 16K performance outputs reached
the 512-token cap.

All 40 checks in `tools/server_test.py` passed using the two temporary
loopback ports and the same cooling pauses as the preceding validation.
Peak sampled hotspot was 90°C. In a separate HTTPS test after deployment,
changing the final question reused 4,224 of 4,328 tokens, with both
answers correct.
