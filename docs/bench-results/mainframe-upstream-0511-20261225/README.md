# Pyroclast 0.5.11 on Mainframe

I used one Radeon RX 7900 XTX with 24 GiB of VRAM, a Ryzen 7 5700X with AVX2, 96 GB of DDR4-2133 and a 1 TB Samsung 980 PRO. The build used Rust 1.99.1 and Clang 21.1.8 on Linux with `PYROCLAST_CHIPS=gfx1100`.

The [API and benchmark build](https://github.com/tuukka-miettinen/Pyroclast/commit/4c7a5e0a5228e8c42449a0212b27b3896cc30255) includes [upstream through a9607a6](https://github.com/AlienTekOrigin/Pyroclast/commit/a9607a6c94527686706f4326c934672d8da57633). The [model manifest](model-files.json) lists the GGUF releases and hashes from installation. I checked the recorded hashes against the pinned model metadata and verified file sizes again for this run.

While these tests ran, upstream added an [optional RDNA 4 path](https://github.com/AlienTekOrigin/Pyroclast/commit/19f313592450b6d4a5fc703ce1decfa5a996d892). I [merged it](https://github.com/tuukka-miettinen/Pyroclast/commit/3a63d4ad74667aedd7a12f97f25018ed9dd4ec94) and compared all 2,432 compiled GPU functions for the RX 7900 XTX. Their instructions matched the benchmark build. On that merge I ran `deepseek-test` natively and with `--features as-rdna4`. Both runs passed the six paged matrix attention comparisons. The native DeepSeek model also matched 24 of 24 top tokens with `--at 60,3000 --n 12`. The two RDNA 4 targets `gfx1200` and `gfx1201` compiled. No physical RDNA 4 hardware was used.

## One request at a time

I ran [tools/bench.py](../../../tools/bench.py) once per model with `--rounds 1` after the API tests. Each server used loopback ports 18083 and 18082, with one model loaded at a time. No other client sent requests to the test servers. The prompts contain synthetic records. Each model uses its own tokenizer.

Each rate below comes from **one request**. The first two columns of rates count freshly read prompt tokens. The last three cover generation after prompt processing. A response that reached the 512-token output limit still contributes timings. The JSON files include actual token counts, cache hits, time to first token, finish reasons and sanity checks. The samples give a quick check on this hardware. A version comparison needs repeated runs of both builds under the same conditions.

All rates are in tokens per second.

| Model | 4K read | 16K read | Short decode | 4K decode | 16K decode | Sanity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NemoChonk | 3,384.3 | 3,753.2 | 104.0 | 101.9 | 103.6 | 12/12 |
| Glimmer Unbound | 834.7 | 880.7 | 65.3 | 71.8 | 69.5 | 12/12 |
| DeepSeek Flash | 601.1 | 724.7 | 15.0 | 16.3 | 17.4 | 12/12 |

* NemoChonk [timings](nemochonk/results.json) and [responses](nemochonk/outputs.jsonl)
* Glimmer Unbound [timings](glimmer/results.json) and [responses](glimmer/outputs.jsonl)
* DeepSeek Flash [timings](deepseek/results.json) and [responses](deepseek/outputs.jsonl)

## Settings

* **NemoChonk Nano 95B A7B** used MXFP4_MOE with its MTP draft, eight slots, a 524,288-token context, 64 checkpoints, the existing expert profile, huge pages and eight AVX2 threads. The server used `--reserve 2 --chunk 16384 --prefill-cpu-cost 64 --prefill-cpu-cost-1k 2 --prefill-flush-events 32 --prefill-stage-parts 32 --prefill-ahead on --tail-checkpoint on --memory 320 --belt 3 --swaps 32`.
* **Glimmer 1.5 30B Unbound** ran with [the Glimmer launcher](../../../tools/mainframe-glimmer.sh) and its defaults. The Q4_K_M model used the Q4_0 DFlash draft, one slot, a 131,072-token context, 1,024-token chunks, a 2 GiB reserve and a 24 GiB parking budget. Tail checkpoints and long-context draft pruning were enabled.
* **DeepSeek V4.1 Flash** ran with [the DeepSeek launcher](../../../tools/mainframe-deepseek.sh) and `--test-ports --128k`. The IQ2_XXS model used the IQ4_NL Engram table, eight slots, a 131,072-token context per request, a shared budget of 1,048,576 positions, eight threads, 82 GiB of RAM, a 2 GiB reserve, 1 GiB for parking, 4,096-token chunks, `--prefill-cpu-cost 5 --swaps 16` and DSpark disabled.

The three API runs used a 77 °C hotspot target and a separate process with a 90 °C cutoff on the junction, edge and memory sensors. The server ran [the API suite](../../../tools/server_test.py) with the two port numbers changed to 18083 and 18082. I stopped each test server before loading another model. The regular NemoChonk service came back on both of its ports after each session.

| Model | API checks | Peak edge | Peak hotspot | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| NemoChonk | 50/50 | 61 °C | 87 °C | 80 °C |
| Glimmer Unbound | 47/47 | 62 °C | 85 °C | 84 °C |
| DeepSeek Flash | 50/50 | 64 °C | 86 °C | 82 °C |

## Correctness checks

The [test summary](checks.json) records the release executable hash, CLI checks, API counts and peak temperatures. The release suite passed 257 tests and skipped 10 optional tests. Four of those optional tests ran separately across the installed model files for 10 successful test executions. All 49 Python tests passed.

* **NemoChonk** agreed on 24 of 24 top tokens and reproduced 600 tokens with speculation enabled. These comparisons used `--swaps 0`. The server also ran concurrency, tool batching, Responses and Hermes tests.
* **Glimmer** initially produced slightly different scores for widths that crossed an attention boundary. For example, with `check --at 2040 --n 24` a 3-token pass agreed with the single-token reference on only 8 of 24 score vectors. The whole-unit path had fused the score scaling and subtraction. Keeping the same rounded intermediate in the whole and partial paths fixed this on Linux gfx1100. I checked the compiled GPU object. Only `a_long` changed in this correction. The prompt kernels in the earlier fix also compiled without vector register spills.
* With the fix, Glimmer agreed on all 312 top tokens. Decode widths 2 through 16 gave bit-identical scores at all 13 positions below. The branch test passed at each position. The 1,488 generated tokens with and without speculation also matched. These tests used the installed Unbound Q4_K_M weights. The separate `mix-test` used synthetic mixtures of formats. I did not run a full 3-bit model.
* **DeepSeek** also ran a separate DSpark test with expert swaps off and a 74 °C hotspot target. It used the [initial merge](https://github.com/tuukka-miettinen/Pyroclast/commit/0afffd6bb3b6e26dc6cea597601518a80916a39a). I verified that the 139 DeepSeek GPU functions matched the final build. Prompt and decode agreed on 24 of 24 top tokens. Speculation reproduced 600 tokens, and packed requests matched all 590 tokens from the solo controls, including interruptions and prompt suffixes of different lengths. Six matrix-attention checks compared paged and contiguous storage. The final API tests exercised the launcher with DSpark off.

The Linux HIP runtime printed a `SharedSignalPool` warning when some CLI processes exited. The affected commands returned success and released the GPU.

### Repeating the Glimmer boundary test

Reserve the GPU and stop the regular engine before running the CLI. From the checkout root, use the same source text as the tests. The SHA-256 of the shorter file is `58c71a8194348ca939195690f80c44d573974e5151cf8f9ed578fc9966f78820`. Inspect the width and branch lines in the output, since the command can exit successfully even if some scores differ.

```bash
work=$(mktemp -d)
sample="$work/source.txt"
long="$work/long.txt"
git show ba544c2:src/engine.rs ba544c2:src/nemochonk/graph.rs > "$sample"
cat "$sample" "$sample" "$sample" "$sample" > "$long"
export PYROCLAST_HUGEPAGES=0 PYROCLAST_MUSE_LONG_DRAFT=1
guard=(python3 -B tools/glimmer_guard.py --target-c 77 -- target/release/pyroclast)
args=(--model muse --ctx 131072 --reserve 2 --chunk 1024 --park 24 --tail-checkpoint on)
"${guard[@]}" check "${args[@]}" --text "$sample" --n 24 \
  --at 1,60,120,248,1500,2040,2200,3000,4088,5000,8184,8440,16888
"${guard[@]}" same "${args[@]}" --text "$sample" --at 5000 --n 200
"${guard[@]}" same "${args[@]}" --text "$sample" --at 180,2042 --n 64 --frequency 0.12 --repeat 1.03
"${guard[@]}" same "${args[@]}" --text "$sample" --at 180 --n 72 --json any
"${guard[@]}" same "${args[@]}" --text "$long" --at 65520 --n 96 --copy 0
```
