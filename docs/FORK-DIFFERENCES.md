# Mainframe fork differences

This fork targets one Radeon RX 7900 XTX, a Ryzen 7 5700X and 96 GiB of RAM in my home server. The default branch is `linux-avx2`. The [file inventory](#file-inventory) pins the upstream revision used for this comparison.

## What matters on Mainframe

**Eight agents can make progress on the same pass.** Upstream’s [`--slots` scheduler](USAGE.md#several-agents-at-once) accepts up to 16 chats. It groups up to six NemoChonk chats per pass and rotates the rest. The fork also offers [`--parallel 8`](../LINUX.md#scheduling), which can advance eight NemoChonk answers per pass. For DeepSeek, upstream takes turns between answers and the fork can batch them.

**Interactive work can go first.** A main agent can send `"priority": 50` while background jobs stay at zero. When there is room in RAM, an eligible background stream can yield its slot and continue later. Cached prompt pages and checkpoints help when the next tool call sends back most of the same context.

**The choice depends on the workload.** In the [same-binary comparison](bench-results/mainframe-ddr4-3200-20261226/README.md#eight-clients-on-062) at 81 °C, the fork served eight clients at 282.1 tok/s combined versus 196.9 with upstream’s scheduler. A lone short reply began 47 ms sooner with upstream’s scheduler. The measurements use the same Mainframe model and Linux build for both modes.

## What changes for an agent

| Area | How the fork differs from upstream | Implementation |
| --- | --- | --- |
| Concurrent requests | The fork keeps its eight-way `--parallel` scheduler for NemoChonk and DeepSeek alongside upstream’s `--slots` mode. Both expose queue depth and per-chat progress. | [Scheduler](../src/server.rs) and [slots](../src/slots.rs) |
| Streaming | Chat Completions and Responses send an SSE comment every 15 seconds while the stream is quiet. This keeps clients connected while they wait for a slot, a long prompt or a complete tool call. | [HTTP server](../src/server.rs) and [client handling](../LINUX.md#streaming) |
| DeepSeek | Each request keeps its own attention windows, Engram histories and DSpark inputs. The matrix attention kernel follows the selected slot’s page table on RDNA 3 and on the optional RDNA 4 path. Batched DSpark proposals use each request’s sampling parameters and position. The AVX2 path batches two to six inputs per expert. The foreground launcher switches models only when NemoChonk is idle and restores its service on exit. | [DeepSeek graph](../src/deepseek/graph.rs), [GPU kernels](../kernels/deepseek.cpp), [launcher](../tools/mainframe-deepseek.sh), [temperature guard](../tools/deepseek_guard.py) and [measurements](bench-results/mainframe-deepseek-20261225/README.md) |
| Glimmer Unbound | The foreground launcher switches models while NemoChonk is idle. Both Glimmer ports share one slot. Linux thermal feedback covers Muse text and images. A separate guard watches all three GPU temperatures. | [Launcher](../tools/mainframe-glimmer.sh), [guard](../tools/glimmer_guard.py) and [validation](bench-results/mainframe-glimmer-20261225/README.md) |
| Prompt processing | Independent prompts can share a prefill batch. DeepSeek yields between chunks. NemoChonk can yield between layers and resume from GPU scratch or RAM. Image encoding is synchronous. | [NemoChonk graph](../src/nemochonk/graph.rs) |
| Agent priority | Both chat completions and the Responses API accept integer `priority` from −100 to 100. Higher values enter first. A foreground job can displace an eligible background job when the RAM parking budget allows. | [Scheduling rules](../LINUX.md#scheduling) |
| Context memory | Slots draw from a shared pool of 4,096-token pages. The scheduler reserves room as each answer grows. `--kv-budget` can cap the pool. Identical full pages can be shared until a branch writes to them. | [Pages](../src/kv_pages.rs), [admission](../src/kv_budget.rs) and [checkpoints](../src/checkpoints.rs) |
| Prefix reuse | Slots can reuse another slot’s matching prefix. On NemoChonk, `--tail-checkpoint on` saves intermediate recurrent states so a revised question can reuse most of a long document. Short tool lists can get an aligned checkpoint. A long tool list and the first question can share one pass. For long chats the engine can keep a checkpoint before the last instruction following a tool result. | [Graph](../src/nemochonk/graph.rs) and [branch tests](../tools/branch_test.py) |
| Speculative decoding | The target verifies proposals for several agents together. Unused rows go to draft tokens, with priority and rotating ties. The fork adds optional NemoChonk DFlash2 support and separate copy candidates per slot. | [Drafts](../src/nemochonk/dflash.rs) and [GPU verification](../kernels/nemo_dflash.h) |
| Hermes and code | The fork recognizes escaped multiline `content` and `output` tool results. It preserves source indentation when preparing guesses from compact numbered lines. `pyroclast_cache_tools` can reuse exact tokenizations of whole tool blocks. | [Source preparation](../src/source.rs), [prompt](../src/prompt.rs) and [tokenizer](../src/tok.rs) |
| Tool choice | For NemoChonk, Qwen4 and DeepSeek, explicit `"tool_choice": "none"` blocks the control token required to invoke a tool. DeepSeek can still write the ordinary `<` character. Each slot applies its own output rules and reasoning budget when verifying proposals. | [Request planning](../src/server.rs), [constraints](../src/grammar.rs) and [mixed tool modes](../tools/agent_modes_test.py) |
| Monitoring | `/props` reports the number of slots. `/stats` exposes simultaneous decoders, shared KV bytes, reservations, yields, interruptions and preemptions. A read-only mode samples GPU hotspot, fan speed and power without sending prompts. | [Counters and memory limits](../LINUX.md#memory-and-diagnostics) and [sensor checks](../LINUX.md#linux-memory-and-gpu-measurements) |
| Large jobs | An optional terminal command switches the idle Mainframe service from 524,288 to 1,048,576 tokens on the same ports. It restores the normal service on exit. | [Usage](../LINUX.md#occasional-1m-context-jobs) and [helper](../tools/mainframe_1m.py) |

## What changes under the hood

| Area | Changes maintained here |
| --- | --- |
| Expert placement | [Offline calibration](../LINUX.md#expert-placement-and-repeatability) counts expert use on a separate prompt set. A supplied profile overrides the built-in NemoChonk ranking at startup. Multiple slots share an adaptive expert cache. A long prompt has limited influence on that cache. |
| Short tool turns | An idle slot can process a small prompt suffix through the target model's decode passes. On Mainframe, several agents can also finish short text prompts together. The engine saves the correct hidden rows and recurrent states for each slot. With another agent decoding, the shorter limit still applies. |
| Text processing | The [tokenizer](../src/tok.rs) reads ASCII directly, merges short pieces on the stack, scans decimal runs once and reuses exact token IDs within a call. The [JSON reader and writer](../src/json.rs) scan eight bytes at a time for escapes. Concurrent requests share read-only snapshots of earlier answers and opt-in tool blocks. [Copy candidates](../src/source.rs) reuse the unchanged part of a slot’s tool history. The [copy index](../src/engine.rs) can rewind a changed tail and follow a verified run through repeated code. |
| CPU expert work | The [AVX2](../src/nemochonk/avx2.rs) and [AVX-512](../src/nemochonk/avx512.rs) paths record the ends of weight scale blocks while finding nonzero inputs to NemoChonk's second expert matrix. Eight AVX2 workers share the first matrix in 32-row pieces during decode. Prompt processing expands only rows needed by CPU experts when few rows leave the GPU. |
| RX 7900 XTX | Native gfx1100 uses eight waves for Q8 projections and adapts MXFP4 expert tiles to the number of routed tokens. During attention, two waves split independent heads. Shorter groups of index keys expose more parallel work during decode. The [position selector](../kernels/sample.h) retains candidates from its final radix pass, with a full rescan for crowded lanes. Single-token decode loads 16 columns at a time. On Linux, the [Muse](../kernels/muse.cpp) and [mixed-format](../kernels/mix.h) prompt kernels limit how many inputs Clang schedules together to avoid spilling registers. The products and their order stay the same. During decoding, the long attention kernel rounds each scaled score before subtracting the maximum. Whole and partial groups of keys then use the same arithmetic when a pass crosses a group boundary. |
| Prefill and decode | The fork adds configurable CPU cost, staging depth, event flushing and prefetching for missing experts. The [AVX2 implementation](../src/nemochonk/avx2.rs) shares work across tokens routed to the same expert. [Radeon kernels](../kernels/nemochonk.cpp) handle packed requests, per-lane state and batched sampling. Multiple MTP rows share the Q8 projection. A single row can use the wider upstream draft head. |
| Linux runtime | [Linux setup](../LINUX.md) covers the toolchain pin, local ROCm and compiler overrides, CPU affinity, explicit SIMD selection, memory mapping and optional huge pages. On RDNA 2, the [DeepSeek weight reader](../kernels/raw.h) combines aligned words with shifts to work around a Clang 21 compiler crash. The fork adjusts HIP event handling, checks split GGUF selection and supports buffered weight reads with cache eviction. |
| Images and deployment | The fork includes native GdkPixbuf image decoding, optional upstream Pillow decoding, launch scripts and [systemd examples](../packaging). Proxy settings include an explicit allowed hostname and Tailscale host discovery. [Hotspot pacing](../src/thermal.rs) is optional. |
| Validation | The DeepSeek attention check compares paged and contiguous storage bit for bit in both prompt kernels. The original kernel also checks rounded decode values and reports signed zeros separately. The fork adds packed-versus-solo comparisons including uneven prompt suffixes (`same --tails on`), concurrent API tests, KV pressure and interruption tests, [agent benchmarks](../tools/bench_agents.py), [coding](../tools/bench_coder.py) and [tool replays](../tools/bench_turns.py), [uncached prefill](../tools/bench_prefill.py), a [context limit test](../tools/context_test.py) and [Mainframe measurements](bench-results/mainframe-agent-20261224/README.md). |

## What comes from upstream

Upstream already provides Linux support, AVX2 and AVX-512, the OpenAI-compatible API, image input, JSON constraints, MTP and proposals from numbered files. It also provides Qwen4, Muse, Qwen3.8-Flash-Next and [DeepSeek V4.1 Flash](../LINUX.md#deepseek-v41-flash) support, SSD expert loading, single-context KV streaming and the Linux monitor. Upstream 0.5.11 adds [3-bit Muse](MODELS.md#the-3-bit-file), adaptive draft widths for Muse, RDNA 3 matrix attention for DeepSeek prompts and sampling support in DSpark. The fork’s `--parallel` scheduler supports NemoChonk and DeepSeek. The [Linux guide](../LINUX.md#memory-and-diagnostics) explains the single-slot requirements for KV streaming.

After 0.5.11, [PR #68](https://github.com/AlienTekOrigin/Pyroclast/pull/68) and its follow-up added a built-in expert ranking, changes to attention and expert reduction, and a wider MXFP4 draft search on cards with more than 18 GiB. See [the upstream measurements](bench-results/2026-12-25-nemochonk-first-words/README.md) and [the Mainframe comparison](bench-results/mainframe-nemochonk-68-20261225/README.md).

Version 0.6.1 adds the [browser interface](USAGE.md#page-in-the-browser), broader GGUF support and [upstream scheduling](USAGE.md#several-agents-at-once). On Mainframe the `--slots` path uses the 7900 XTX index kernel’s tile size for each chat. The 0.6.1 merge used full search for continuations too small to hold 64 search rows.

Version 0.6.2 [splits search rows across buffers](https://github.com/AlienTekOrigin/Pyroclast/issues/86) for short continuations in long chats. Mainframe keeps a full-search fallback when no row fits. The new rare-word proposals run on the single-chat draft path. Grouped drafts keep the fork's batched projection. Both paths use eight keys per attention dot-product group. The fork sizes packed expert launches for the selected weight format, including [NemoChonk GSQ-RCO](MODELS.md#nemochonk-in-2-and-3-bits-gsq-rco). Compressed NemoChonk KV needs `--parallel 1` because the fork’s shared pages hold FP16 values.

Version 0.6.21 adds the [OpenCode connection](USAGE.md#opencode) to the browser interface. It keeps the same inference code as 0.6.2. The fork’s Hermes functionality and model launchers remain separate from this optional setup.

## Mainframe settings

The [normal Mainframe configuration](../LINUX.md#concurrent-agents-on-one-radeon) uses a 524,288-token per-request limit, eight slots and one model instance. The listeners on ports 8083 and 8082 share that instance. Slots share physical capacity, so eight slots do not guarantee eight full-length contexts. The service uses MTP and [64 host checkpoints](bench-results/mainframe-agent-20261224/README.md#eight-independent-tool-histories). Local model files, expert profiles and systemd overrides live on the server. Installing the source alone leaves those deployment choices to the operator.

The [alternate DeepSeek profile](../LINUX.md#using-deepseek-as-an-alternate-model) uses eight slots, an 82 GiB RAM limit and 4,096-token chunks. The launcher caps requests at 262,144 positions with 1,179,648 shared. The `--128k` option caps requests at 131,072 with 1,048,576 shared. DSpark is optional. The launcher leaves the NemoChonk unit and its expert profile in place.

The [Glimmer launcher](../tools/mainframe-glimmer.sh) uses a separate foreground process during the switch. It allows up to 24 GiB of system RAM for inactive histories. It applies [stricter draft pruning](../src/muse/engine.rs) once the active prefix reaches 65,536 tokens. Upstream’s adaptive width selection then considers the surviving proposals. Every proposal still goes through the full model. Muse also accepts `--tail-checkpoint on` to retain a chunk boundary near the end of a long prompt. On Linux gfx1100 the [Muse vision attention kernel](../kernels/eyes.h) stages 16 columns at a time to avoid register spills. The weights, arithmetic order and KV precision are unchanged.

Both launchers use the same release binary and reserve the GPU with the same lock. The engine uses one GPU. Tensor parallelism and multi-GPU expert placement remain outside this fork.

The [DDR4-3200 and upstream results through 0.6.21](bench-results/mainframe-ddr4-3200-20261226/README.md) separate the effects of memory speed and software on this machine. The [RAM test guide](bench-results/mainframe-ddr4-20261225/README.md) records the DDR4-2133 baseline and explains how to distinguish CPU wait time from memory throughput when considering an upgrade.

## Keeping this page current

Review the two tables whenever a feature lands or an upstream merge changes ownership. Stage new files first. The helper compares tracked files, including working-tree edits, with the recorded upstream commit. It never fetches or merges anything.

```bash
python3 tools/fork_diff.py
python3 tools/fork_diff.py --check
```

For a partial commit, use `python3 tools/fork_diff.py --staged`. Stage the updated page and run `python3 tools/fork_diff.py --staged --check` to verify exactly what the commit will contain.

After merging an updated upstream branch, refresh the comparison with the last common commit and review the generated changes before committing. When a local `upstream/main` reference exists, the helper also reports newer upstream merges. A clone with only `origin` can use the recorded commit as long as that commit is present in its history.

```bash
python3 tools/fork_diff.py --base "$(git merge-base HEAD upstream/main)"
git diff -- docs/FORK-DIFFERENCES.md
```

## File inventory

<!-- fork-inventory 28c1cb01cd1de74dbe84c995081b0a5be469a109 -->
Compared with [AlienTekOrigin at `28c1cb0`](https://github.com/AlienTekOrigin/Pyroclast/commit/28c1cb01cd1de74dbe84c995081b0a5be469a109). [View the complete fork diff](https://github.com/tuukka-miettinen/Pyroclast/compare/28c1cb01cd1de74dbe84c995081b0a5be469a109...linux-avx2).

| Directory | Change | Files |
| --- | --- | --- |
| `.` | new | `LINUX.md` |
| `.` | changed | `.gitignore`, `AGENTS.md`, `Cargo.toml`, `README.md`, `build.rs`, `rust-toolchain.toml` |
| `docs` | new | `FORK-DIFFERENCES.md` |
| `docs` | changed | `DEVELOPMENT.md`, `HOW-IT-WORKS.md`, `LINUX-PORT.md`, `USAGE.md` |
| `docs/bench-results` | new | 604 benchmark and report files |
| `kernels` | new | `nemo_dflash.h` |
| `kernels` | changed | `deepseek.cpp`, `eyes.h`, `gdp.h`, `gemm.h`, `mix.h`, `muse.cpp`, `nemochonk.cpp`, `raw.h`, `sample.h` |
| `packaging` | new | `5700x-7900xtx.conf`, `concurrent.conf`, `hotspot.conf`, `pyroclast.service` |
| `src` | new | `checkpoints.rs`, `kv_budget.rs`, `kv_pages.rs`, `picture_linux.rs`, `picture_pillow.rs`, `picture_windows.rs`, `platform.rs`, `slots.rs`, `thermal.rs` |
| `src` | changed | `cpu.rs`, `engine.rs`, `gguf.rs`, `grammar.rs`, `hip.rs`, `json.rs`, `main.rs`, `mem.rs`, `picture.rs`, `probe.rs`, `prompt.rs`, `responses.rs`, `rows.rs`, `run.rs`, `server.rs`, `source.rs`, `store.rs`, `tok.rs`, `win.rs` |
| `src/cpu` | new | `tests.rs` |
| `src/deepseek` | changed | `chat.rs`, `experts.rs`, `graph.rs`, `model.rs`, `raw.rs`, `test.rs` |
| `src/muse` | changed | `engine.rs`, `eyes.rs` |
| `src/nemochonk` | new | `dflash.rs` |
| `src/nemochonk` | changed | `avx2.rs`, `avx512.rs`, `experts.rs`, `graph.rs`, `model.rs` |
| `src/nemochonk/experts` | new | `tests.rs` |
| `src/qwen4` | changed | `graph.rs`, `maths.rs` |
| `tools` | new | `agent_modes_test.py`, `batch_interrupt_test.py`, `bench_agents.py`, `bench_coder.py`, `bench_coder_test.py`, `bench_linux_power.py`, `bench_linux_power_test.py`, `bench_load.py`, `bench_prefill.py`, `bench_summary.py`, `bench_test.py`, `bench_turns.py`, `bench_turns_test.py`, `bench_workers.py`, `bootstrap-linux.py`, `branch_test.py`, `calibration-prompts.txt`, `capacity_test.py`, `cc-linux.sh`, `concurrency_test.py`, `context_test.py`, `deepseek_guard.py`, `download_models.py`, `env-mainframe.sh`, `fork_diff.py`, `glimmer_guard.py`, `hermes_test.py`, `interrupt_test.py`, `mainframe-deepseek.sh`, `mainframe-glimmer.sh`, `mainframe_1m.py`, `mainframe_1m_test.py`, `pages_test.py`, `pi_concurrency_test.py`, `pressure_test.py`, `reader_test.py`, `responses_batch_test.py`, `run-linux.sh`, `source_batch_test.py`, `test_deepseek_guard.py`, `test_glimmer_guard.py`, `tool_batch_test.py`, `validate-linux.py`, `vision_batch_test.py` |
| `tools` | changed | `bench.py`, `server_test.py` |
<!-- /fork-inventory -->
