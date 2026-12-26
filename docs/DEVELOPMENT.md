# For developers

[← Start page](../README.md)

For Mainframe changes, update the [fork differences](FORK-DIFFERENCES.md)
when behavior changes or an upstream merge changes which features are
unique to this fork. After staging new files, run `python3 tools/fork_diff.py`
to refresh the inventory and `python3 tools/fork_diff.py --check` to verify it.

| Where | What |
| --- | --- |
| `src/engine.rs` | the engine of NemoChonk and Qwen4: reading, writing, expert cache, guessing |
| `src/nemochonk/`, `src/qwen4/` | each model's weights, its layers and its experts on the processor (`avx512.rs`, `avx2.rs`) |
| `src/source.rs` | files from the chat the way the model would write them, for guesses |
| `src/muse/` | Muse Glimmer: its own engine, draft model, chat layout and picture reader |
| `kernels/` | the GPU code (C++/HIP), compiled by `build.rs` |
| `src/picture.rs`, `src/qwen4/eyes.rs` | opening pictures; the picture readers |
| `src/grammar.rs` | JSON schemas as rules for the next token |
| `src/server.rs`, `src/prompt.rs` | the server, chat layout and tool calls |
| `src/ui/` | the [page in the browser](USAGE.md#page-in-the-browser): a small server that starts the engine, watches it, reads the sensors and downloads models. `src/ui/page/` is the page itself: HTML, CSS and JavaScript without libraries, built into the program |
| `tools/` | tests, benchmark and the charts |

```powershell
cargo test --release                      # unit tests
python tools\server_test.py               # a running server, from outside
python tools\bench.py                     # the standard benchmark, with a running server
tools\run.ps1 "same --at 5000" 150        # guessing on and off give the same text
tools\run.ps1 "same --json any" 150       # the same for JSON answers
tools\run.ps1 "check --at 9000" 150       # writing one by one and reading in blocks agree
target\release\pyroclast.exe attn-test    # Qwen4's attention for prompts alone, against 64-bit arithmetic, without the model
cargo build --release --features as-rdna4 --target-dir target\as-rdna4   # RDNA 4 code on an RDNA 3 card, slow, for tests
python tools\version_bench.py --models ..\models   # BetterBench of this version with every model, for the charts
python tools\readme_art.py                # redraws the charts from the saved results and prints the tables
```

The build contains GPU code for ten chips. `PYROCLAST_CHIPS=gfx1201` (a list with commas) builds only what you need.
The kernel compiles go through `ccache` when it is on PATH; `PYROCLAST_CCACHE=0` turns that off and `PYROCLAST_CCACHE=<path>` names one.

Stop the server before `same` and `check`: only one engine fits on the graphics card. Both use the engine's own source as
text unless you pass `--text FILE`; compare two versions with the same file. The rules for changes are in [AGENTS.md](../AGENTS.md).

`pyroclast.ps1` starts and stops the server on the author's PC, together with other engines that are not part of this repository.
On Linux `pyroclast.sh`, `run.sh` and `tools/run.sh` take the place of the PowerShell scripts.
