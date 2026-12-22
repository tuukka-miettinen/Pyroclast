# Reusing tool encodings on repeated Hermes turns

Tested December 22, 2026 on Linux with a Ryzen 7 5700X (8 physical cores,
AVX2), RX 7900 XTX (24 GiB, gfx1100), 92 GiB RAM, HIP 7.1, LLVM 21,
Rust 1.99.1 and NemoChonk Nano 95B A7B Preview MXFP4_MOE.

## Behavior

On a request with `pyroclast_cache_tools: true`, the server can reuse the
token IDs of the serialized tool catalog and string results. These blocks
have control tokens on both sides, so byte-pair encoding never crosses a
cached boundary. A hash lookup always checks exact string equality.
Formatting inside a result, field order in a schema, Unicode and literal
control-token spellings matter. Tool results are still ordered by call ID
and every call still runs. Multimodal parts use the ordinary encoder.
User messages and reasoning are outside this cache.

One tokenizer holds up to 512 entries from the last opted-in build. The
combined text and token data are limited to 4 MiB, plus map overhead.
Entries smaller than 512 bytes bypass it. Data stays in process memory
until replaced, the next opted-in build or process exit. Like the model's
prefix cache, this cache is shared across requests to the same server.
Use it only on a trusted endpoint. There is no disk cache.

## Prompt assembly

[fixtures.py](fixtures.py) generates a synthetic catalog of 70 tools and
0, 24 or 64 previous tool calls. The test loads the real tokenizer without
starting the inference engine. For each fixture it checks the IDs, first
user boundary, tool names and answer start against the ordinary builder
on the first call and on reuse. It also checks edits, parallel result
ordering, a list of parts and literal special-token strings.

From the repository root with the Linux build environment loaded, run

```bash
export PYROCLAST_TEST_NEMO="$HOME/opt/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE"
export PYROCLAST_TEST_REPLAY=$(mktemp)
python3 docs/bench-results/hermes-tool-cache-20261222/fixtures.py > "$PYROCLAST_TEST_REPLAY"
PYROCLAST_CHIPS=gfx1100,gfx1101 cargo test --release tool_replay -- --ignored --nocapture
rm "$PYROCLAST_TEST_REPLAY"
```

Median of 16 warm builds per mode, alternating the order of pairs.
Times include template construction and tokenization. They exclude
parsing HTTP/JSON, the model's prefill and generation, and tool runtime.

| Tokens | Ordinary (ms) | Reuse (ms) | Saved (ms) |
| ---: | ---: | ---: | ---: |
| 13,110 | 0.606 | 0.260 | 0.346 |
| 44,936 | 1.542 | 0.528 | 1.014 |
| 97,976 | 3.102 | 0.970 | 2.132 |

This is a small CPU saving. No gain in GPU throughput is implied. A
different catalog or a new result must still be encoded. For short
requests the lookup and copies may cost more than they save.

## Live verification

Hermes ran in Docker on the companion machine. Its custom-provider
configuration, chat transport and installed OpenAI client 2.54.0 sent
three synthetic requests to the deployed server over Tailscale HTTPS.
Each request carried the opt-in flag, 37 tool definitions, a string tool
result and medium reasoning. Temperature was 0, seed 47 and the output
limit was 512. The 5,237-token requests differed in the color at the end
of the result. The answers followed the edits (BLUE, GREEN, BLUE), and
each response streamed reasoning. This exercised the transport without
sending a Telegram message or running a real tool.

A separate HTTP probe through the same container measured request
preparation over a persistent HTTPS connection. It set `max_tokens` to
zero so that this build returned HTTP 400 **after** building the prompt
and **before** queuing inference. This benchmark depends on that ordering.
It used the same fixtures, varying the final iteration number per pair,
one warmup pair and 16 measured pairs with alternating order. Median
milliseconds for zero, 24 and 64 tool rounds were 7.32, 14.32 and 22.46
without reuse, then 7.01, 12.26 and 18.96 with reuse. Network timing
varies. These figures exclude answer generation.

## Regression suite

- 78 release unit tests passed, with four ignored by default including
  the [token replay test](replay.txt) run separately.
- [Same at 5,000](same.txt) reproduced all 200 tokens at each of three
  temperatures using the [fixed input](../short-prefill-20261221/README.md#settings-and-reproduction).
  All 14,848 experts matched their weights. The existing HIP
  SharedSignalPool warning appeared at command exit.
- All 40 server checks passed with the opt-in flag added to the
  standard post and stream helpers. The [standard benchmark](standard/README.md)
  ran one round with the default API settings and passed 12/12 sanity
  checks. The short and 16k performance cases reached the output cap.
  Cooling pauses preceded heavier requests. Peak sampled GPU hotspot
  was 90 °C. Both suites used the [same server settings](../nemochonk-edits-20261222/README.md)
  with the 262,144-token context and MTP draft.
