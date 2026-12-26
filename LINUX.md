# Linux / AVX2 port

This fork includes [AlienTekOrigin/Pyroclast 0.6.21 through `28c1cb0`](https://github.com/AlienTekOrigin/Pyroclast/commit/28c1cb01cd1de74dbe84c995081b0a5be469a109).
Test platform: Ubuntu 26.04.1, Linux 7.0.0-48,
Ryzen 7 5700X (8 cores / 16 threads, AVX2), RX 7900 XTX (gfx1100, 24 GiB), 96 GiB RAM installed (about 92 GiB visible to Linux).

For the 96 GiB installed on Mainframe, see [testing DDR4 speed and evaluating a CPU upgrade](docs/bench-results/mainframe-ddr4-20261225/README.md). The guide includes an idle check and a repeatable comparison on the existing server. The [December 26–27 results](docs/bench-results/mainframe-ddr4-3200-20261226/README.md) separate memory speed, GPU temperature pacing and Pyroclast updates through 0.6.21.

## Build and run on Linux

For the example layout, clone the source into `~/opt/pyroclast`. LLVM 21.1.8 and ROCm/HIP 7.1 packages
are extracted into `~/opt/pyroclast-deps/root`; no system packages or drivers are replaced.
Install Rust 1.99.1 using rustup, or set `PYROCLAST_RUST_BIN` to a directory containing `cargo` and `rustc`.

```bash
cd ~/opt/pyroclast
systemctl --user stop pyroclast  # if the service is installed/running
source tools/env-mainframe.sh
cargo build --release
cargo test --release
tools/run-linux.sh probe
tools/run-linux.sh serve --ctx 131072 --threads 8
```

For the example layout, install the optional user service and launcher as follows.

```bash
mkdir -p ~/.local/bin ~/.config/systemd/user
ln -s ~/opt/pyroclast/tools/run-linux.sh ~/.local/bin/pyroclast
cp packaging/pyroclast.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now pyroclast
```

Enable user lingering with `loginctl enable-linger "$USER"` if the server should survive logout.

```bash
systemctl --user start pyroclast
systemctl --user stop pyroclast
journalctl --user -u pyroclast -f
```

Use the API while the service is running. Stop it before running a CLI command that
loads a model or the hardware probe; there is enough VRAM for one engine at a time.

By default the server binds to loopback on ports 8083 and 8082. Its OpenAI-compatible base URL
is `http://127.0.0.1:8083/v1`. Access remotely with an SSH tunnel, for example:

```bash
ssh -N -L 8083:127.0.0.1:8083 user@inference-host
```

To use Tailscale, start Pyroclast with `serve --tailscale on`. It discovers the
connected node's MagicDNS hostname and accepts requests for that hostname. Keep
the loopback listeners and configure Tailscale Serve on the inference host:

```bash
tailscale serve --bg 8083
```

Use the HTTPS base URL reported by Pyroclast in your OpenAI-compatible client.
Tailscale Serve restricts access to the tailnet. For a different trusted HTTPS
reverse proxy, use `--allow-host HOST` with its exact hostname. An explicit
`--allow-host` takes precedence over the discovered name. The separate
upstream `--hosts NAME,NAME` option trusts the listed names in both Host
and Origin, independent of the port. Tailscale Serve does not require
`--hosts`.

While the model loads, `/health` returns HTTP 503 with the engine, version
and model name. Wait for HTTP 200 and `"status":"ok"` before sending work.

The service reports the version compiled into its running executable.
Merging a branch or changing the context limit leaves that version alone.
For the example systemd layout, run these checks from the service checkout
to compare the running binary with the release file on disk.

```bash
curl -fsS http://127.0.0.1:8083/health
pid=$(systemctl --user show pyroclast.service -p MainPID --value)
readlink "/proc/$pid/exe"
sha256sum "/proc/$pid/exe" target/release/pyroclast
git rev-parse --short HEAD
```

The hashes should match after deployment. See the [Pi and Hermes report](docs/bench-results/mainframe-agent-20261224/README.md)
for the build and settings tested on Mainframe.

The upstream `./pyroclast.sh` launcher manages its own instance. For a
systemd installation, keep using `systemctl --user` and the existing unit.
Only one process can load the model on this machine.

The existing model location convention is retained: `../models/` beside this repo.
`python3 tools/download_models.py` downloads the supported MXFP4_MOE model, MTP head,
and vision projector from pinned Hugging Face revisions, checks sizes and SHA-256,
and writes `../models/pyroclast-manifest.json`. Downloads are resumable; aria2 is used
when installed, otherwise curl. Model and engine licenses remain the upstream ones.

The upstream Qwen4 variants use the model layout described in the README. Place
Unsloth's supported GGUF files in the `../models/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/`
or `UD-Q8_K_XL/` subdirectory. Select them with `--model qwen4-4bit` or
`--model qwen4` on the Linux launcher. The download helper above installs
NemoChonk's files.

`python3 tools/bootstrap-linux.py` reproduces the user-local Ubuntu dependency
extraction using the current apt indexes. Other Linux distributions can install
their equivalent ROCm/LLVM and GdkPixbuf packages normally. Build overrides are
`PYROCLAST_CLANG`, `PYROCLAST_DEVICE_LIBS`, and `PYROCLAST_ROCM`. The build looks for
a sibling `../rocm` directory before `/opt/rocm`. At runtime, `PYROCLAST_HIP`
takes precedence over `PYROCLAST_HIP_LIBRARY` for an explicit library path.
Use `LD_LIBRARY_PATH` for additional shared library directories.

## Switching models on Mainframe

Both launchers use `target/release/pyroclast` in this checkout and the same GPU lock. Each applies the settings for its own model. Use one session at a time. The [DeepSeek launcher](#using-deepseek-as-an-alternate-model) takes the usual agent ports by default. Glimmer starts on private ports. Both temporarily stop the idle NemoChonk service. Neither alters its configuration.

## Glimmer Unbound on Mainframe

The [Muse Glimmer 1.5 30B Unbound](https://huggingface.co/nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF/tree/219744f11c812a6c6db5e3afa82ae05d25859f98) profile runs on the RX 7900 XTX. It uses Q4_K_M weights, a Q4_0 DFlash draft model, the BF16 picture reader and FP16 keys and values. The [model guide](docs/MODELS.md#muse-glimmer-15-30b) covers the formats and the publisher's warning about exposing this Unbound model to other users.

The separate [3-bit Glimmer release](docs/MODELS.md#the-3-bit-file)
uses `--model muse-3bit`. It has its own files. The launcher below always
selects Unbound Q4_K_M and checks its file sizes.

### Install the three pinned files

Use the Linux build instructions above from a checkout alongside the `models` directory. These files occupy 23.81 GiB. Keep them outside Git. To install on a new host with the Hugging Face CLI, run the following from the root of the checkout.

```bash
folder="../models/Muse-Glimmer-1.5-30B-Unbound-GGUF"
hf download nokeepai/Muse-Glimmer-1.5-30B-Unbound-GGUF \
  --revision 219744f11c812a6c6db5e3afa82ae05d25859f98 \
  Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf \
  --local-dir "$folder"
(
  cd "$folder" || exit 1
  sha256sum -c - <<'CHECKSUMS'
60e3c87db3721bdd762b93b3bb891ba095f2a1e1423e9d131a648d91fe99f23e  Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf
fb3fd9ce6d4e314b703a5f415d0f9cf74cd5bb791782b65e5744fbc5da123c15  dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf
cdb80826afda09d77f294700e627a9e4198968eb517426a6c8f59e4387942bb1  mmproj-Muse-Glimmer-1.5-30B-Unbound-BF16.gguf
CHECKSUMS
)
```

### Switch models for one session

From this checkout on Mainframe, start with the preflight. It checks the binary, file sizes, two GPU locks, temperatures, listeners and two idle samples of the NemoChonk service. It leaves the service running. The SHA-256 step above checks the contents.

```bash
tools/mainframe-glimmer.sh --check
tools/mainframe-glimmer.sh
```

The foreground session stops the idle user unit and runs Glimmer on loopback ports 18083 and 18082. Point a local client at `http://127.0.0.1:18083/v1`. Both ports lead to the same engine. One request generates at a time and other callers wait. The model accepts `reasoning_effort`, but sending `reasoning_budget_tokens` returns HTTP 400. To avoid sending prompts from the usual clients to this model, the normal ports stay offline during this session.

Use `--service-ports` only if you intend your clients on 8083 and 8082 to talk to Glimmer. This preserves the existing unit's `--tailscale on` hostname checks when present. An existing proxy on these ports could pass requests through. Restrict access to trusted users. The launcher starts no proxy.

Press Ctrl+C to stop Glimmer and wait for NemoChonk to come back on 8083 and 8082. The wrapper also handles TERM, HUP and broken terminal pipes. No unit, weight, clock, fan setting or persistent client configuration changes. If the wrapper itself is killed abruptly, confirm no other engine is running with `pgrep -ax pyroclast` before using `systemctl --user start pyroclast`.

The default profile uses `--parallel 1 --ctx 131072 --chunk 1024 --reserve 2 --park 24 --tail-checkpoint on` with DFlash enabled. For more room use `--256k`, which changes the context to 262144, the chunk to 512 tokens and the reserve to 1.25 GiB. Keep the card free of other GPU workloads. See the [measurements and context checks](docs/bench-results/mainframe-glimmer-20261225/README.md) before choosing.

`--park 24` lets Glimmer use up to 24 GiB of system RAM for inactive chats. The engine allocates space as needed and reduces the cap if its available RAM budget is smaller than 48 GiB. Switching between long histories can then avoid repeating the prompt work. Stopping the process clears this cache.

On Muse, `--tail-checkpoint on` retains one more point near the end of prompts of at least 65,536 tokens. It uses a chunk boundary about 4,096 tokens before the end. A new question after the same document can then reuse more of that document. The option uses the existing checkpoint pool. It stays off in ordinary Muse launches.

The launcher sets `PYROCLAST_MUSE_LONG_DRAFT=1`. When the current prefix reaches 65,536 tokens, DFlash proposes fewer branches to reduce the attention work per pass. The main model verifies each token as before. Shorter prefixes keep their original settings, even after switching back from a longer chat. Set `PYROCLAST_MUSE_LONG_DRAFT=0` to turn this off. Ordinary launches leave it off by default.

The launcher sets `PYROCLAST_HOTSPOT_C=77` at 128K and reduces it to 74 °C at 256K. Near the end of a long prompt, full attention keeps the card busy for longer between temperature checks. The smaller chunk shortens these intervals. An independent [GPU guard](tools/glimmer_guard.py) samples the card's edge, junction and memory temperatures about every 100 ms. It stops Glimmer if any reaches 90 °C or a sensor fails. The software samples are periodic and temperatures can overshoot. The guard requires one AMD GPU with all three sensors. These checks cover model loading, vision, prompt processing and generation.

### Using tools and short replies

With tools attached, `reasoning_effort: "none"` alone can still produce reasoning. A tight output cap can leave the visible reply empty. If your application is ready to give a final answer, send `"tool_choice": "none"` and `"reasoning_effort": "none"` together. With ongoing tool use, allow enough output tokens and inspect every proposed call before acting. Avoid attaching privileged tools to an unattended Unbound session.

## DeepSeek V4.1 Flash

The [supported 2-bit release](docs/MODELS.md#deepseek-v41-flash) uses five
IQ2_XXS shards and a separate IQ4_NL Engram table. Keep the table on a fast
SSD alongside the shards. The complete download includes DSpark for speculative
decoding and a BF16 projector for images. Allow 242 GiB plus working space.

From the repository root, use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)
to download just these eight files into the sibling model directory.

```bash
model=DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF
hf download "ISTA-DASLab/$model" \
  --revision 02631ea947c2548e52b520d72a8fe63d43804bf5 \
  --include '*IQ2_XXS-0*.gguf' '*Engram-IQ4_NL.gguf' 'dspark-*MXFP4.gguf' 'mmproj-*BF16.gguf' \
  --local-dir "../models/$model"
```

### Using DeepSeek as an alternate model

Use the same release build as for Glimmer. On Mainframe the original
user service runs NemoChonk. The [foreground launcher](tools/mainframe-deepseek.sh)
leaves that service definition and its tuning files intact.

```bash
tools/mainframe-deepseek.sh --check
tools/mainframe-deepseek.sh --128k
```

The first command checks file sizes, temperature sensors and both NemoChonk
endpoints. The second stops the idle service, loads DeepSeek on loopback
ports 8083 and 8082 and stays in the foreground. Stop it with Ctrl+C to
restore NemoChonk. Both switches take time to load the new weights. Use
`--test-ports` to listen on 18083 and 18082 during a trial. The trial
also pauses NemoChonk, so callers should allow for a temporary outage.
The launcher exits early if the server is busy. Check the current model
with `curl -fsS http://127.0.0.1:8083/health`.

The built-in model ID is `DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS`.
The switch applies to both ports and every caller. Sending a different
`model` field in a request does not load a model. The response can echo
that field, so use `/health` or `/v1/models` to identify the loaded weights.
Clients using the existing proxy can keep the same base URL. On the normal
ports, the launcher preserves `--tailscale on` when the running service
uses it. It makes no changes to the proxy or the client configuration.
It binds only to loopback. Keep the SSH terminal open for the session.

The [Mainframe measurements](docs/bench-results/mainframe-deepseek-20261225/README.md)
use a shared pool for eight active requests. By default the target model
gets the space that DSpark would otherwise occupy. It can still verify
exact copy candidates. Add `--dspark` to enable the optional drafter.
The switch takes effect at startup. Both modes use the same target
weights and the same attention precision.

For routine work use `--128k` to cap each chat at 131,072 tokens.
Omit it for a ceiling of 262,144 tokens. Both limits include the answer.
On Mainframe, a fresh synthetic 128K input took 3 minutes 17 seconds with
eight slots available, including the answer. A 256K input took 7 minutes
36 seconds. Cached prefixes can save much of that work. A higher limit
does not cause a short prompt to read extra input.

For one long document at a time, use `tools/mainframe-deepseek.sh --128k --single`.
The same 128K test finished in 2 minutes 25 seconds with this setting.
With `--single` alone, the 256K test took 5 minutes 35 seconds.
Other requests then queue. You can combine the context, draft, slot
and port options.

For comparisons within one session, add `--no-swaps` to disable new
expert swaps during generation. This works with either draft setting
and costs throughput. The CPU and GPU can round experts differently.
Even with this option, the prompt can assign different work to the CPU
and GPU on different launches. See the [score comparison](docs/bench-results/mainframe-deepseek-20261225/README.md#comparing-separate-launches)
for a controlled test.

The launcher targets a 77°C hotspot. During DeepSeek prompt processing on
Linux, a chunk of at least 512 rows that reaches past position 65,536
lowers the target to 70°C for that chunk. Custom runs above the launcher's
262,144-position limit also allow extra cooling time during attention
searches. The measured temperature can exceed the target.
The [guard](tools/deepseek_guard.py)
samples edge, junction and memory temperatures every 100 ms. It stops
the DeepSeek process at 90°C on any sensor or if telemetry fails.
The guard runs only for that session. It does not change the card's fan
curve, power limit or clocks. After an abrupt machine or process failure,
check for a running engine before using `systemctl --user start pyroclast`.

The launcher sets `PYROCLAST_HUGEPAGES=0` and
`PYROCLAST_DEEPSEEK_PREFAULT=1` for this process. On Linux, up to eight
CPU workers touch the empty expert allocation before HIP registers it.
This avoids waiting for one thread to fault in the entire mapping.
Neither the system's huge page policy nor the NemoChonk unit changes.
The host must have at least 87 GiB available after unloading NemoChonk
for this 82 GiB profile. On a smaller machine, use a lower `--ram` cap.

For a standalone run with the existing engine stopped, use
`tools/run-linux.sh serve --model deepseek --parallel 1 --ctx 131072`. Omit NemoChonk's
expert profile, DFlash2 and prefill flags. The built-in
`tools/run-linux.sh deepseek-test` uses synthetic inputs and needs the GPU
but no model files.

DeepSeek can share one server across up to eight requests. Each request
keeps its own attention windows, Engram word history and DSpark inputs.
One forward pass verifies up to six target rows. The scheduler splits
larger groups at request boundaries. Image prompts run individually
before joining text generation. With experts on the SSD the scheduler
switches between prompt chunks. While another answer streams, DeepSeek
processes at most 2,048 prompt tokens per turn. It reduces this to 512
if a higher-priority answer is streaming. Expect pauses of several seconds
when a new long prompt arrives. See the [mid-answer tests](docs/bench-results/mainframe-deepseek-20261225/README.md#when-a-prompt-arrives-mid-answer).

An explicit `--kv-budget` reserves a shared total for DeepSeek at load time.
The launcher uses `--ctx 262144 --kv-budget 1179648 --parallel 8`.
This covers four full slots plus 131,072 positions for shorter chats.
With `--128k`, the shared budget is 1,048,576, enough for all eight slots.
Requests queue when the pool cannot cover them. Each
slot can keep a checkpoint for the system instructions and another
for the end of the prompt. Check `/stats` for the actual capacity and
reservations.

## Concurrent agents on one Radeon

Mainframe runs the fork's `--parallel 8` scheduler, which supports
priority, shared KV pages, prompt batching and preemption for NemoChonk
and DeepSeek. In the [0.6.2 scheduler comparison](docs/bench-results/mainframe-ddr4-3200-20261226/README.md#eight-clients-on-062)
at the service’s 81 °C target, eight NemoChonk clients generated
**282.1 tok/s** combined with `--parallel 8` and **196.9 tok/s** with
`--slots 8`. All eight started within a median 464 ms and 1,085 ms
respectively. A single short reply started 47 ms sooner with `--slots 8`.

The [upstream scheduler](docs/USAGE.md#several-agents-at-once)
uses `--slots` for up to 16 chats and has its own memory management.
For example, to try it from a shell that inherits `PYROCLAST_PARALLEL`,
use `tools/run-linux.sh serve --parallel 1 --slots 4` after stopping
the other server. The two schedulers cannot be enabled together.
Use `--parallel` for DFlash2, priorities and `--kv-budget`.
Both schedulers report their capacity in `/props` and per-chat progress in
`/stats`. Muse Glimmer serves one request at a time.

The settings below are for one NemoChonk process. For DeepSeek use the
[separate profile](#deepseek-v41-flash). Every agent sends its normal chat requests to
`http://127.0.0.1:8083/v1/chat/completions`. Port 8082, if enabled, reaches
the same process and queue. A second model process would compete for its memory.

```bash
tools/run-linux.sh serve --parallel 8 --port 8083,8082 --ctx 524288 \
  --tail-checkpoint on --checkpoints 64
```

Mainframe uses 524,288 tokens as the normal per-request limit. Context
pages grow on demand. The total available to concurrent requests depends
on the model, draft head and memory reservation. Check `kv_capacity_tokens`
on `/stats` before planning several long jobs. Some older measurements
and example service files below used a 262,144-token limit.

On the 96 GiB Mainframe server I use 64 host checkpoints. With eight
private histories, the [checkpoint test](docs/bench-results/mainframe-agent-20261224/README.md#eight-independent-tool-histories)
showed that 32 got most of the benefit. The extra room at 64 made
revisions faster after loading histories one at a time. Compared with
the default of 16, 32 costs about 483 MiB more system RAM and 64 costs
about 1.4 GiB more. These buffers hold recurrent state. They leave the
GPU page limit and KV precision unchanged.

Choose one through eight slots with `--parallel` or `PYROCLAST_PARALLEL`.
The flag takes precedence. The default is one. NemoChonk and DeepSeek support multiple slots.
[packaging/concurrent.conf](packaging/concurrent.conf) is an example user
service drop-in. Install it in `pyroclast.service.d` only for NemoChonk.
The [Mainframe measurements](docs/bench-results/mainframe-optimization-20261223/README.md)
include the tested 5700X settings, the cost of preemption and the DFlash2 comparison.
On Mainframe, keep eight slots. The [worker and slot comparison](docs/bench-results/mainframe-agent-20261224/README.md#slots-and-active-clients)
found the highest total throughput with eight busy clients. Four active
coding agents gave each stream almost twice as much decode throughput.
For interactive use, run fewer background jobs than the slot count so
that a foreground request can join without queuing.
The [0.5.5 merge results](docs/bench-results/mainframe-upstream-055-20261223/README.md)
cover the standard benchmark, mixed requests and correctness checks.
The [Pi and Hermes comparison](docs/bench-results/mainframe-agent-20261224/README.md)
measures edits, tool calls and long histories.
The [prefill sweep](docs/bench-results/mainframe-agent-20261224/README.md#prefill-for-simultaneous-requests)
uses independent prompts with zero prefix reuse. All slots share the
machine's prefill capacity. Adding the per-request rates can count the
same time more than once. For a batch, divide the sum of new input tokens
by the wall time until all requests receive their first output token.

For a quick check, run this from a second shell with the server idle.
Both requests use the same OpenAI-compatible endpoint.

```bash
url=http://127.0.0.1:8083/v1/chat/completions
curl -fsS "$url" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"List twenty tree species."}],"reasoning_effort":"none","max_tokens":128}' &
worker=$!
curl -fsS "$url" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"What is 17 times 23?"}],"reasoning_effort":"none","priority":50,"max_tokens":32}'
wait "$worker"
curl -fsS http://127.0.0.1:8083/stats
```

### Verify concurrent Pi sessions

On the machine running Pi, use the configured `pyroclast` provider. Its
`baseUrl` must end in `/v1` and expose `/health`, `/props`, `/status` and
`/stats` on the same host. Start with an idle NemoChonk service.

```bash
python3 tools/pi_concurrency_test.py --provider pyroclast
python3 tools/pi_concurrency_test.py --provider pyroclast --clients 8
```

Add `--model <id>` if the provider has multiple NemoChonk entries. Choose
two to eight clients, up to the number of slots. The default is two.
Each Pi process runs in a separate temporary directory, with tools,
project context, extensions and session saving disabled. The test uses
the Pi 1.10.0 command-line flags.

Look for a peak decoding count equal to the client count, an increase
in `decode_batches` and a positive overlap of **all** the streams. The
test reports the time until every client sees text, including Pi startup.
Formatting of the requested lists is checked separately.
The [Mainframe client tests](docs/bench-results/mainframe-agent-20261224/README.md#concurrent-pi-and-hermes-clients)
show the counters for two and eight Pi processes and for Pi and Hermes
editing separate files at the same time.

For a server-side check of tool behavior, run the following on an idle
eight-slot NemoChonk process. Use both ports only when the same process
listens on them. You can omit the second port for a single listener.

```bash
python3 tools/agent_modes_test.py 8083 8082
```

Four waves of eight synthetic conversations rotate among normal tool use,
a forced file read, a text-only answer and a JSON schema. The test checks
each private file name and verifies the shared decode and token counters.
No proposed tool call is executed.

### Streaming

With `"stream": true`, `/v1/chat/completions` and `/v1/responses` send
a `: keepalive` comment after 15 seconds without output and repeat it
every 15 seconds until output resumes. This can happen while a request
waits in the queue, the engine reads a long prompt or the model writes
the arguments of a tool call.

If you parse server-sent events (SSE) yourself, ignore lines that begin
with `:`. Comments leave the response text, tool arguments, token counts
and event sequence numbers unchanged. A client's overall time limit
still applies. Non-streaming requests receive a single JSON response.

### Scheduling

- A new chat can enter as soon as a slot and memory are available. The
  engine batches prompt and generation work across requests. Each stream
  owns its recurrent state, attention history, sampler, grammar and stops.
- Put common instructions, tools and documents first. Simultaneous text
  prompts can compute an exact common prefix of at least 512 tokens once.
  A later arrival can reuse saved state at an exact prefix. Full 4096-token
  KV pages stay shared until a writer branches. Each continuation has its
  own writable tail. The host checkpoint pool is shared across slots.
- A lone prompt can use the configured `--chunk`. During generation the
  scheduler limits new prompt work and gives active streams decode turns
  between model layers. A late arrival can interrupt a single or batched
  prefill if the parking budget covers the partial state. The engine normally keeps
  it in GPU scratch and spills it to RAM only if another allocation needs
  that space. Image encoding is synchronous.
  Image prompts read separately and can join batched generation.
- Set an optional top-level integer `priority` from -100 to 100. Higher values
  enter first. Ties follow queue order. For example, use `"priority": 50`
  for the main agent and omit it for workers (default 0). A higher-priority
  caller can temporarily move a lower-priority stream to RAM when slots
  are full. A displaced reader restarts its unfinished chunk from the
  last committed boundary. Other readers keep their partial results.
  Image reads and nearly finished answers keep their slots.
  `--park 0` disables RAM parking.
  The [foreground latency test](docs/bench-results/mainframe-agent-20261224/README.md#priority-with-all-eight-slots-in-use)
  compares priority 0 and 50 with eight background workers.
- Every target pass has eight rows. Real inputs take precedence. Remaining
  rows verify speculative proposals, with priority and rotating ties.
  With eight active answers, each can advance one token in the same pass.
  The target samples each answer independently and rejects incorrect drafts.
- The server prepares potential copies from numbered source files and
  JSON strings during prefill. Each slot has a separate candidate list
  even when several requests use the same prefix. The target model
  verifies copied tokens with the same rules as other draft proposals.

### Memory and diagnostics

Mainframe uses `--kv f16` for NemoChonk. The fork's `--parallel` scheduler
requires that format for multiple chats. To try [compressed KV](docs/MODELS.md#a-chat-in-fewer-bits)
on one chat, choose `--parallel 1` and `--kv int8`, `k6v4` or `q4_0`.
Compression can change answers. It is separate from quantizing model weights.

`--kv-spill GIB` uses one sliding window for NemoChonk, Muse Glimmer
or Qwen4 with `--parallel 1`. It defaults to zero. `--kv-window N` sizes
the window in 4,096-token blocks. Old keys and values move to locked
host RAM. [Block sizes](docs/MODELS.md#streamed-kv-for-contexts-larger-than-vram)
depend on the model and KV format. For multiple concurrent chats, use
the shared GPU page pool and `--kv-budget`. One sliding window cannot
track independent positions.

For example, to exercise streaming with a small window, start the
single-slot server with `--parallel 1 --chunk 4096 --kv-window 2 --kv-spill 1`.
Leave `--kv-window` unset to let the engine choose a window for the
configured chunk size. An explicit two-block window needs a chunk
of at most 4,096 tokens.

`--ssd auto` allows rare experts to stay on the model drive when the
weights do not fit in RAM and VRAM. `--ssd off` disables the fallback.
`--ssd on` can favor extra context when memory is tight. While experts
are actively streamed from disk, generation resumes at chunk boundaries
so a decode cannot evict an in-flight expert. With all experts in memory,
generation can also run between prompt layers.

`--ctx` is a per-request maximum. The GPU arena grows KV on demand, giving
back expert slots as needed. Admission reserves a prompt, the next turn
and enough room for at least one stream to finish. Clients may omit
`max_tokens`. If memory runs short, some lanes wait at a safe boundary
until another releases space. Idle prefixes can move to the RAM cache.
`--kv-budget TOKENS` optionally caps the pool across all slots in multiples
of 4096, large enough for one full context. By default the engine uses the
space available after reserving prompt scratch and a minimum expert cache.

- `/props` reports `total_slots`. `/status` reports queued requests.
- `/stats` reports `running`, `decoding`, `prefill_batches`, `decode_batches`,
  `interleaved`, `prompt_yields`, `prompt_spills`, `preemptions` and `paused`.
  Each `prompt_spills` event means that a paused read needed its RAM fallback.
  `kv_capacity_tokens` and `kv_reserved_tokens` are the physical limit and
  scheduling reservation. `kv_blocked` counts streams waiting for growth.
  `kv_bytes` includes idle cached pages. `kv_saved_bytes` counts shared KV
  storage avoided across active and idle slots.
- Usage reports the tokens reused for each request. Request timings
  overlap. Divide the total generated tokens by elapsed wall time to
  measure aggregate throughput.

When `--parallel` exceeds one, `--prefill-cpu-cost-1k` scales with the
total number of new tokens in a batch down to 55% of the specified cost.
For example, a value of 2 gives the CPU a cost of 1.1 for a 256-token
batch, 1.5 for 768 tokens and 4 for 2048 tokens. The fixed cost remains
the upper limit. Without the scaling option the fixed cost applies.

### Occasional 1M context jobs

The normal Mainframe limit is 524,288 tokens. For a larger job, reload
the same model with `--ctx 1048576`. The chat API requires at least
64 tokens of space after the formatted input. Reserve more for a long
answer, tool definitions and later turns. Check the context window in
the client too. A client set to 524,288 can compact its history before
the larger server sees it.

### On Mainframe

From the active service checkout on the server, run

```bash
python3 tools/mainframe_1m.py           # only check readiness
python3 tools/mainframe_1m.py --start   # temporarily replace the idle server
```

The [helper](tools/mainframe_1m.py) expects the eight-slot NemoChonk
user service on 8083 and 8082. It checks for queued or active work,
stops that service and runs the same command with `--ctx 1048576`.
It reuses the service's expert profile, slot count, huge page and hotspot
settings. It leaves the systemd files untouched. Switching discards
in-memory prefix caches.

Wait for `1M ready` and leave this terminal open. Run one large job from
another terminal. In Pi, use a separate provider entry with the same
endpoint and model ID and `"contextWindow": 1048576`. Select that entry
only while the larger server is running. Keep the usual provider at
524,288. Set a matching context window in Hermes if using it instead.

For repeated questions about a large file, keep its tool result and the
preceding messages unchanged. Put the new instruction at the end. See
the [large tool history measurements](docs/bench-results/mainframe-agent-20261224/README.md#large-tool-histories-in-1m-mode)
for the cost of the first read, adding another file and reusing both.

When finished, press Ctrl+C in the server terminal. The helper waits
for the queue to drain and verifies the normal limit on both ports after
restart. If the helper is forcibly killed, first check `pgrep -ax pyroclast`.
Start `systemctl --user start pyroclast.service` only if there is no
engine still running. Check `/health` before sending new work.

### Other Linux installations

On a systemd user installation, first check that `/stats` and `/status`
show no other work. Run the following in a terminal on the server from
the service checkout, with `agents.eprof` from the calibration below.
Adjust the profile path to match the service. This uses the usual ports
and temporarily takes the regular service offline. If the existing
proxy uses Tailscale Serve, keep its `--tailscale on` flag as well.

```bash
(
  set -e
  test -s agents.eprof
  systemctl --user stop pyroclast.service
  trap 'systemctl --user start pyroclast.service' EXIT
  if pgrep -x pyroclast >/dev/null; then
    trap - EXIT
    echo "Another engine is running. Check it before restarting the service."
    exit 1
  fi
  PYROCLAST_HOTSPOT_C=81 PYROCLAST_HUGEPAGES=1 tools/run-linux.sh serve \
    --port 8083,8082 --bind 127.0.0.1 --ctx 1048576 --parallel 8 \
    --threads 8 --reserve 2 --chunk 16384 --prefill-cpu-cost 64 \
    --prefill-cpu-cost-1k 2 --prefill-flush-events 32 --prefill-stage-parts 32 \
    --prefill-ahead on --tail-checkpoint on --swaps 32 --memory 320 \
    --belt 3 --checkpoints 64 --expert-profile agents.eprof
)
```

Wait for `/health` to report `max_ctx` of 1,048,576. Run the large job
by itself. After it finishes, stop the foreground process with Ctrl+C.
The shell restarts the regular unit. Verify the normal limit on
`/health` again. The [context probe](tools/context_test.py) and
[measured limits](docs/bench-results/mainframe-agent-20261224/README.md#context-limits)
describe what was tested on Mainframe.

### Expert placement and repeatability

NemoChonk uses a built-in ranking to place frequently used experts in VRAM
at startup. An explicit `--expert-profile FILE` takes priority over
`PYROCLAST_EXPERT_PROFILE`, which takes priority over that ranking. Build a
profile offline from a UTF-8 file of example requests, one per line. Stop
the server first.

```bash
tools/run-linux.sh expert-profile --prompts tools/calibration-prompts.txt --n 160 --out agents.eprof
tools/run-linux.sh serve --parallel 8 --expert-profile agents.eprof
```

The command creates a new file containing aggregate counts. It refuses to
overwrite an existing file. Only the standalone command records a profile.
Use `--text FILE` for a single document.

When the card limit exceeds 18 GiB, NemoChonk builds a 204 MiB MXFP4 copy
of the first 131,072 output rows for single MTP guesses. This includes a
batch with just one row left to draft. Multiple rows share a read of the
first 32,768 Q8 rows, which are also used on smaller cards. The target
model verifies every proposal with its original weights. DFlash2 loads
its own draft. The [Mainframe comparison](docs/bench-results/mainframe-nemochonk-68-20261225/README.md)
shows the effect on expert capacity and request timings.

A seed controls the sampling draws. Separate HTTP calls can still diverge
when batching or expert placement changes the floating-point reductions.
For an exact comparison from the same checkpoints with fixed placement,
stop the server and run `same --parallel 8 --at 160,5000 --n 104`.
This compares each lane with solo generation and exercises transitions
between solo, batched and suspended execution.

### Optional DFlash2

MTP remains the default. To try the
[TensorFold NemoChonk DFlash2 checkpoint](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2),
use `--dflash2 ../models/NemoChonk-DFlash2` in place of `--draft`. Fetch
the weights if needed with `python3 tools/download_models.py --dflash2-only`.

The drafter runs all five layers on 16-token BF16 blocks and reuses up to
64 recent target readouts per slot. Projections run together, with separate
convolution and attention histories. Confidence limits proposal length.
`--guess` defaults to 3 and can go up to 7 for DFlash2. The target verifies
a linear chain of proposed tokens using its full context. Tree selection
is unused. The offline `same --parallel` test also compares batched drafts
against full-window independent recomputation when DFlash2 is enabled.

### Reproducing the tests

Run `cargo test --release` and the model checks in [AGENTS.md](AGENTS.md).
On an idle eight-slot server with `--tail-checkpoint on`, a 16K chunk,
16 checkpoints and the default parking budget, run the following tests.
The API suite checks both default listeners (`--port 8083,8082`).
All concurrent clients can use 8083.

```bash
python3 tools/server_test.py
for suite in concurrency interrupt reader batch_interrupt pages branch tool_batch capacity vision_batch source_batch hermes
do
    python3 "tools/${suite}_test.py" 8083 || exit 1
done
```

Use a separate test session with `--parallel 8 --ctx 8192 --kv-budget 36864`
for `tools/pressure_test.py`. Stop one engine before starting another.

Run `python3 tools/bench.py` for the standard single-client protocol.
[tools/bench_workers.py](tools/bench_workers.py) rotates eight tasks
through one to eight active clients. The server needs a slot for each
simultaneous client. Select `--workload code` for fresh programming tasks
in eight languages or `--workload mixed` for the default agent prompts.
For a quick comparison on the same running server, use

```bash
python3 tools/bench_workers.py --workload code --workers 1,4,8 \
  --marker MAPLE --limit 192 \
  --settings "${BENCH_SETTINGS:?describe the machine and server flags}" \
  --out docs/bench-results/workers-code.json
```

Use `--workers 1` for just the solo case. Omit the option for the full
sweep. Every selected width still gets eight batches. Compare
`Combined tok/s` for total throughput including prefill, `Decode per worker`
for a typical stream after its first token and `First p95` for the slower
starts. The number of active clients can be smaller than the slot cap.

[tools/bench_agents.py](tools/bench_agents.py) measures synchronized
batches, mixed reads and late arrivals. [tools/bench_load.py](tools/bench_load.py)
keeps workers busy while a foreground chat joins. Set `--settings` to the
hardware and service flags and `--out` to a new JSON path under
`docs/bench-results/`. Use the same `--marker` and case order after each
fresh start. Change the marker between runs on the same process.

## Implementation

- The binary targets x86-64-v3 (AVX2, FMA, F16C). Upstream CPU dispatch
  selects AVX-512 when supported. Use `--simd avx2` or `--simd avx512` to
  select a backend explicitly. An unsupported AVX-512 request fails before
  model loading. Without the flag, `PYROCLAST_CPU=avx2` still forces AVX2.
- Linux counts physical cores within the process CPU affinity mask and
  groups their SMT siblings. Higher-capacity cores come first when the kernel
  reports CPU capacity. The default pool uses up to 16 physical cores.
  `--threads N` overrides that count.
- NemoChonk and Qwen4 have separate CPU kernels in each model directory.
  The fork groups CPU work for NemoChonk agents and tracks the scale
  block boundaries while finding the nonzero columns of the second matrix.
  The Linux tests also compare NemoChonk outputs against a scalar reference
  and check the batched and single-token AVX2 paths against each other.
- HIP is loaded with `dlopen` on Linux. The default build compiles all 13 Radeon targets. Set `PYROCLAST_CHIPS=gfx1100` to build for the RX 7900 XTX alone. Only gfx1100 has been tested on hardware in the Linux fork.
- Linux waits for an event's previous recording before re-recording it, and for a
  streaming stage's consumer before recycling its ready event. The original shared
  submission marker could be recorded repeatedly while still pending. HIP 7.1
  documents this as undefined behavior; an intermittent prefill stall was observed
  during the initial validation. See [AMD's event API contract](https://rocm.docs.amd.com/projects/HIP/en/docs-7.1.1/reference/hip_runtime_api/modules/event_management.html).
- Linux uses `pread` for thread-safe tensor reads and `posix_fadvise(DONTNEED)` to
  avoid retaining the full model in page cache alongside the pinned weights.
  Set `PYROCLAST_DIRECT_IO=1` to request `O_DIRECT` for GGUF weights.
  Qwen4 table rows streamed from SSD always request direct I/O.
  If the filesystem rejects the open, the loader falls back to buffered reads.
- Anonymous `mmap` memory is registered with HIP; failed registrations clean up.
  The hardware probe checks unified addressing and GPU writes to registered RAM.
- GdkPixbuf decodes images, applies EXIF orientation, and composites transparency
  onto white before the unchanged patch preparation. Formats depend on installed
  GdkPixbuf codecs. To use the upstream Python decoder, install Pillow for
  `python3` and build with `cargo build --release --features pillow`.
  Both decoders reject oversized dimensions.
- Windows implementations remain behind platform conditionals. Windows and the
  retained AVX-512 path have not been retested on Windows hardware in this session.

## Validation

Initial Linux build, 2026-12-20, Ryzen 7 5700X / RX 7900 XTX:

- 31 default release unit tests plus the explicitly enabled model-vocabulary test
  pass (32 exercised in total). CPU tests cover scalar f64 expert references, all
  FP16 bit patterns, fused AXPY, activation extremes, batching, and reduction order.
  Linux tests cover concurrent reads at unaligned EOF, truncated files, and image transparency.
- Hardware probe passes WMMA layout, 500 CPU/GPU mailbox trips, registered RAM
  addressing and writes, and 256 recycled two-stream stage/event handoffs.
- Nonzero synthetic CPU/GPU expert comparison passes. Maximum scaled absolute
  differences were 1.97e-6 for layer 1 and 9.89e-5 for a full expert, using
  `abs(CPU-GPU)/(1+abs(GPU))`; no inference-speed claim is based on this check.
- `check --at 60,3000 --n 12`: prefill/decode best tokens match 24/24; mean KL
  0.000001, worst 0.000006. Decode batch sizes 2 through 8 are bit-identical.
  The 2048-position indexer agrees exactly with a plain sort.
- `same --at 5000`: all 200 tokens are identical with speculation on/off, at
  temperatures 0, 0.7, and 1, including the repeat control.
- All 38 API checks pass, including streaming, tools, JSON schemas, images,
  penalties, errors, cancellation, cached conversations, and concurrent requests.
- Three consecutive standard benchmark runs each pass all 12 sanity checks.
  No stalls occurred in the final suite after the event-lifetime changes.

[Summary](docs/bench-results/linux-port/summary.json),
[validation record](docs/bench-results/linux-port/20261220-175227/validation.json),
[model revisions and hashes](docs/bench-results/linux-port/model-manifest.json).
Full measured outputs are retained under `docs/bench-results/`.

Generation and prompt processing below are medians of three one-round runs of
`tools/bench.py`, after the API suite warmed the expert cache. Settings: context
131072, 8 CPU workers, 4 GiB VRAM reserve, default speculation, temperature 0,
512-token output cap, fresh prompt markers, one inference request at a time.

| Case | Prompt tok/s | Generated tok/s | Outputs capped at 512 |
| --- | ---: | ---: | ---: |
| Short | 91.4 | 59.5 | 1/3 |
| 4K prompt | 948.9 | 71.4 | 0/3 |
| 16K prompt | 1436.7 | 70.5 | 3/3 |

These are measurements of this Ryzen 5700X / RX 7900 XTX Linux port. The upstream
Windows benchmark numbers describe different hardware and settings.

The serial validation runner is `python3 tools/validate-linux.py`; add
`--benchmark-repeats 3` for the final stress sequence, or `--wait-model` to queue it
behind checked downloads. It starts and stops its own API server. Stop the
installed Pyroclast service before invoking it.

ROCm 7.1 prints SharedSignalPool signal-leak notices when one-shot commands exit.
The processes' VRAM and pinned RAM were reclaimed after exit. Long-duration
stability beyond these tests has not been characterized. Windows and the retained
AVX-512 path have not been retested on Windows hardware in this session.

## December 20 upstream merge validation

All upstream commits through `079e376` are merged. The AVX2 backend uses the same packed second-layer layout as the upstream AVX-512 and GPU implementations. It skips exactly zero activations and accumulates in FP32. The windowed staging ring preserves the Linux event synchronization fix.

The full release build for ten GPU targets, 34 unit tests, GPU probe, 38 API checks, `check`, `same --at 5000`, and three benchmark runs passed on the RX 7900 XTX (12/12 sanity each). `check` matched all 24 best tokens, worst KL 0.000002; speculative generation matched 200/200 tokens at each temperature. The alternative GPU targets and a reduced pinned-RAM limit have not been tested on this Linux host.

| Prompt | Before read tok/s | Merged read tok/s | Before generation tok/s | Merged generation tok/s |
| --- | ---: | ---: | ---: | ---: |
| short | 91.4 | 120.4 | 59.5 | 77.8 |
| prompt-4k | 948.9 | 900.0 | 71.4 | 81.5 |
| prompt-16k | 1436.7 | 1500.8 | 70.5 | 78.0 |

Raw runs and settings: [summary](docs/bench-results/linux-merge/summary.json).

## December 21 upstream merge validation

Upstream `374f1b9` adds Qwen4 35B-A3B (UD-Q4_K_XL and UD-Q8_K_XL).
The Linux build compiles 40 GPU code objects across the ten Radeon targets.
On the test platform above, 43 default release tests and the NemoChonk vocabulary
test passed. The hardware probe and Qwen4's synthetic `attn-test`, `low-test`,
`choose-test`, `gdn-test` and `kq-test` passed, including comparisons of
the AVX2 experts with the scalar reference for all K-format expert kinds.

The NemoChonk end-to-end run used a 131,072-token context, 8 CPU workers and
a 4 GiB VRAM reserve. The decoding check matched all 24 best tokens and the
speculation check produced 200/200 identical tokens at each of the three
temperatures. All 38 API checks and all 12 benchmark sanity checks passed.

- [Hardware and synthetic Qwen4 test logs](docs/bench-results/linux-qwen4-merge/)
- [NemoChonk validation run](docs/bench-results/linux-port/20261221-071656/validation.json)
- [Standard NemoChonk benchmark](docs/bench-results/2026-12-21-pyroclast-xtx-072154/README.md)

Full-model Qwen4 validation requires the corresponding Unsloth GGUF files,
which were absent on this test host. The native AVX-512 path and the other GPU
targets remain untested on hardware in the Linux merge.

## Reusing tool encodings for Hermes

NemoChonk recognizes a numbered file in a JSON `content` field or
multiline output in an `output` field. [Hermes read_file](https://github.com/NousResearch/hermes-agent/blob/7cc97ea7350a834371e3744e0aa15c27bcc770bc/tools/builtin/files/operations.py#L757-L784)
uses a pipe directly before the source. When preparing a draft, the
engine removes that prefix and keeps the indentation, including spaces
inside [the JSON result](https://github.com/NousResearch/hermes-agent/blob/7cc97ea7350a834371e3744e0aa15c27bcc770bc/tools/builtin/files/tool.py#L836-L840).
The prompt stays unchanged. The target model verifies every proposal.
Repeated identifiers and log entries can reuse their exact token IDs
within one encoding call. That temporary table ends with the call.

With multiple slots and `--tail-checkpoint on`, a fresh text request
can save a checkpoint inside a shared system and tool prefix of 256 to
1,023 tokens. The engine saves the last full 16-token recurrent block
before the first user message when the state is available. A later
request can resume there only if every preceding token matches.
With a longer tool catalog and a substantial first question, the engine
can now read both in one pass and save the exact boundary before the user
message. This needs a spare checkpoint and a text prompt that fits in one
chunk. Interruptions and mixed batches may skip this optimization.

On the RX 7900 XTX, when several agents finish short text prompts together,
the engine can process their remaining tokens in the same verification
pass. Each agent keeps its own attention history and draft state. An
explicit `"tool_choice": "none"` blocks the token required for a call in
NemoChonk, Qwen4 and DeepSeek, even after earlier tool results. DeepSeek
uses a separate DSML control token inside a tag. Normal less-than signs
in code remain available.

On an idle NemoChonk service with `--parallel 8 --tail-checkpoint on`,
verify the checkpoint and concurrent file copies with
`python3 tools/hermes_test.py 8083`. To measure a mix of fresh code,
edits, planning, tool calls and concurrent agents, run the replay below.
Supply a description of the machine, build and server flags in
`BENCH_SETTINGS`. Use a new output filename for each run. For comparisons,
start from a freshly loaded model and use the same marker on both builds.

```bash
python3 tools/bench_coder.py --rounds 3 --marker APRIL --strict \
  --settings "${BENCH_SETTINGS:?describe the machine and server flags}" \
  --out docs/bench-results/coder.json
python3 tools/bench_prefill.py --rounds 3 --marker SPRUCE \
  --settings "${BENCH_SETTINGS:?describe the machine and server flags}" \
  --out docs/bench-results/prefill.json
python3 tools/bench_turns.py --rounds 3 --marker MAPLE \
  --settings "${BENCH_SETTINGS:?describe the machine and server flags}" \
  --out docs/bench-results/turns.json
```

The replay sends synthetic messages directly to the chat API. It never
runs a returned command. It checks file contents and tool arguments,
ignoring trailing newlines, and checks the length and format of open-ended
answers. Those checks do not establish that generated code works.
Run `python3 tools/bench_coder_test.py` for offline checks of the inputs
and timing calculations. With `tools/bench_summary.py`, use `--coder`
to include the replay alongside a matching `--agents` run. The summary
counts a simultaneous batch once when totaling wall time.

`bench_turns.py` uses separate Pi and Hermes fixtures. It checks the
requested paths, edit arguments and file contents, including trailing
newlines. It also replays longer tool histories and mixed requests from
both clients. The fixtures are synthetic and the test never executes the
model's proposed tool calls. Look for the median round time and the
number of passed checks. The output file includes totals for fresh and
cached tokens. A concurrent batch counts once toward wall time. The
test checks the server token counter to detect unrelated generations.
For offline checks, run `python3 tools/bench_turns_test.py`.

To test branches after large tool results, start with an idle 524,288-token
server. The optional `--cases archive` replay builds one history for each
client, then revises the last question several times. It checks the number
returned by a simulated test run and an exact file copy. The Python sample
checks output length and structure only. The summary separates initial
reads and revisions. This test takes several minutes.

```bash
python3 tools/bench_turns.py --cases archive --rounds 3 --marker JUNIPER \
  --settings "${BENCH_SETTINGS:?describe the machine and server flags}" \
  --out docs/bench-results/archive.json
```

For an [occasional 1M session](#occasional-1m-context-jobs), add
`--archive-1m pi` or `--archive-1m hermes` to that command and use a
new output file. This replaces the ordinary histories with two large
files for the selected client. The second file extends the first
history. Revisions test new code, a simulated test result and an exact
file copy. Run one client at a time. This test occupies the GPU for
several minutes and requires the larger context to be active already.

NemoChonk can reuse the tokenization of the tool catalog and unchanged
string results on each tool round. To opt in for a Hermes custom provider,
merge the following into the existing provider entry in `config.yaml`.

```yaml
providers:
  nemochonk:
    extra_body:
      pyroclast_cache_tools: true
```

The tools and reasoning setting stay the same. The most recent completed
opt-in prompt can retain up to 512 blocks and 4 MiB of text and token
data in the server process. Concurrent readers can share that snapshot.
Older snapshots stay alive until their last reader finishes. Use only
with a trusted server. Omit the field to disable reuse for a request.
See [token equality checks, measurements and retention](docs/bench-results/hermes-tool-cache-20261222/README.md).

## Reusing a document with a different final question

For NemoChonk, add `--tail-checkpoint on` to the server command to reuse
unchanged text when an edit moves between the final question and an
earlier field. The engine saves up to two intermediate states from the
last chunk and can move the earlier one closer to an observed edit on
replay. Reuse requires an exact match of every token up to the saved
position. The normal prompt-end checkpoint remains available.

With multiple slots, a tool result and a new user instruction in the last
chunk can also trigger a checkpoint just before that instruction. After
4,096 tokens, an eligible uninterrupted text prompt can keep the last
complete 16-token recurrent block preceding the instruction. A later
edit then rereads at most 15 preceding tokens when that checkpoint is
still available. This uses the existing checkpoint pool. Under pressure
the engine may replace an older checkpoint. It gives the newest state
of each other slot higher priority.

Saving extra states adds work on a fresh prompt. It is optional and off by
default. Use `--tail-checkpoint off` to disable it. See the [long tool
history replay](docs/bench-results/mainframe-agent-20261224/README.md#long-tool-histories).
See also the [moving edit benchmark](docs/bench-results/nemochonk-edits-20261222/README.md)
and [original single-checkpoint results](docs/bench-results/nemochonk-tail-20261222/README.md).

## NemoChonk prefetch and expert placement (December 22)

On the Ryzen 7 5700X and RX 7900 XTX, add `--prefill-ahead on` to the
tuned command below to prefetch experts from RAM. With multiple slots,
chunks of 320 to 6,144 new tokens qualify. With one slot the range is
1,024 to 6,144 new tokens. Prefetching is off by default. Qwen4 uses its own
prefetch policy.

The engine can also read a `nemochonk.eprof` file next to the model
shards at startup. A profile built from public documentation and code
helped the first few requests after a restart. In combination with
prefetch, total prefill time fell from 18.354 to 17.440 seconds on
21 matched code prompts, with little change on the standard 4K and 16K
record prompts. See the [measurements and profile build instructions](docs/bench-results/linux-prefill-20261222/README.md).

## December 21 prefill tuning

The measured configuration for the 5700X and 7900 XTX is

```bash
tools/run-linux.sh serve --ctx 262144 --threads 8 --reserve 2 \
  --prefill-cpu-cost 64 --prefill-cpu-cost-1k 4 \
  --prefill-flush-events 32 --prefill-stage-parts 32
```

The CPU cost multiplier adjusts the existing expert work split. The marker
event pool reduces host waits, and the larger staging ring improves transfer
overlap. The engine returns borrowed staging slots to the expert cache after
prefill. Without these flags the engine uses upstream defaults. On Linux,
upstream now rotates 32 submission markers and uses a model-specific
staging capacity. The measured configuration above sets the staging
capacity to 32 and uses a separate pool of 32 prefill markers.

The optional `--prefill-cpu-cost-1k` scales the cost estimate with the
number of new tokens in each chunk. Here it starts at 4 for up to 1,024
tokens, reaches 16 at 4,096 tokens, and caps at 64 at 16,384 tokens.
This gives the CPU a larger share of work on small requests. Across
[15 matched code prompts](docs/bench-results/short-prefill-20261221/README.md),
total prefill time fell 11.2% compared with the fixed cost of 64.
Omit the new option to return to a fixed estimate.

In the earlier tuning run with a fixed cost, standard API prefill rates
increased from 805 to 2,910 tok/s at 4K and
from 1,527 to 3,514 tok/s at 16K. The before/after runs each used a 262,144-token
context and one benchmark round. The 16K direct source-code median rose from
1,055 to 3,571 tok/s over three rounds. Full API checks, decoding comparisons,
speculative decoding consistency and sanity tests passed.

[Benchmark evidence and commands](docs/bench-results/prefill-tuning-20261221/round2/README.md).

### Persist the tuned settings

The [optional systemd drop-in](packaging/5700x-7900xtx.conf) applies the
settings above and enables transparent huge page requests for this service.
It assumes a release build in `~/opt/pyroclast` and the stock user unit
from the installation instructions. To install it on a fresh setup, run
these commands from that checkout while the server is idle.

```bash
dropins="$HOME/.config/systemd/user/pyroclast.service.d"
mkdir -p "$dropins"
cp packaging/5700x-7900xtx.conf "$dropins/"
systemctl --user daemon-reload
systemctl --user enable pyroclast.service
systemctl --user restart pyroclast.service
systemctl --user show pyroclast.service -p ExecStart
```

For an existing override, merge the options into its `ExecStart` line
and keep the correct checkout path and any `--tailscale on` flag. The
last override that resets `ExecStart` controls the command. The sample
leaves Tailscale off. Enable lingering as described above for startup
before login. The installed file survives rebuilds. Restart the service
after rebuilding to load the new binary. Remove the drop-in, reload
systemd and restart the service to restore the stock settings.

## Optional Radeon hotspot pacing

On Linux, set `PYROCLAST_HOTSPOT_C` to an integer from 70 to 90 to enable
temperature feedback for NemoChonk, Qwen4 and DeepSeek, as well as Muse
text and image processing. Leave it unset to disable pacing. The example
service drop-in targets 81 °C.

The engine reads the selected GPU's amdgpu `junction` sensor through hwmon.
It checks at layer and generation pass boundaries, at most once every 20 ms,
and pauses briefly as the card warms. Temperatures can exceed the target.
This controls Pyroclast's workload only. It leaves clocks, voltage, fans,
power limits and the driver's own protections unchanged.

An invalid target or unreadable sensor at startup returns an error. If the
sensor disappears while running, the engine logs the failure and requests
a fixed 35% idle fraction until readings return.

To enable the measured profile for the user service, run these commands
from the repository when the server is idle.

```sh
install -Dm644 packaging/hotspot.conf ~/.config/systemd/user/pyroclast.service.d/hotspot.conf
systemctl --user daemon-reload
systemctl --user restart pyroclast
journalctl --user -u pyroclast -n 50 | grep 'hotspot pacing'
```

To disable it, move `hotspot.conf` out of the drop-in directory and repeat
the daemon reload and restart.

## Linux memory and GPU measurements

To check the GPU during a request, read the sensors directly. These
commands work even when the server is stopped and send no API traffic.

```bash
python3 tools/bench_linux_power.py --observe
python3 tools/bench_linux_power.py --observe 8
```

`latest.junction_C` is the current hotspot. `edge_C` is the GPU edge
temperature and `mem_C` is memory temperature, when available. With a
duration in seconds, the tool samples about four times a second and
reports the median, 95th percentile, peak and number of successful
readings for each sensor. Brief spikes between samples can be missed.
Use `--card cardN` to select a card on hosts with several AMD GPUs.

Set `PYROCLAST_HUGEPAGES=1` before starting the process to request transparent
huge pages for large host mappings (at least 2 GiB). The default is off.
The request uses Linux `madvise` and falls back to regular pages when needed.
For a systemd user unit use `Environment=PYROCLAST_HUGEPAGES=1` under
`[Service]`. Remove that line and restart the service to revert. The
[measured effect](docs/bench-results/linux-tuning-20261221/README.md)
was a shorter load time on the Ryzen 7 5700X and RX 7900 XTX.

With the server running and idle, measure GPU power, temperatures, clocks
and throughput on long prompts using the following command.

```bash
python3 tools/bench_linux_power.py --rounds 3 > power.json
```

On hosts with multiple AMD GPUs, select the inference GPU with `--card cardN`.
The tool reads amdgpu sysfs and samples the loopback server every 200 ms.
It sends synthetic requests and leaves power settings unchanged. For a
temporary performance profile comparison on a desktop where the active user
has permission, run the following command in the same repository.

```bash
powerprofilesctl launch --profile performance -- python3 tools/bench_linux_power.py --rounds 3 > performance.json
```

Check the reported governor and energy preference. Compare several runs
at similar starting temperatures. Each request includes a unique marker to
avoid prompt reuse, so token counts and generated text can differ.
