# Linux port

> This report describes the original upstream Fedora port. For this fork, see
> [Linux setup](../LINUX.md) and [runtime and build options](../LINUX.md#implementation).
> Buffered reads and GdkPixbuf are the defaults here.

By [tanc](https://github.com/tanc), [pull request 4](https://github.com/AlienTekOrigin/Pyroclast/pull/4).

Pyroclast also builds and runs on Linux x86_64. The Windows build is unchanged; both share the same Rust code, HIP
kernels and model files, with the platform differences below selected at compile time.

The original Linux test machine (2026-12-21):

- AMD Ryzen 9 5950X (Zen 3: AVX2, no AVX-512)
- Radeon RX 7900 XTX 24 GB (`gfx1100`)
- 128 GB RAM, Linux 7.3 (Aurora/Fedora)
- ROCm 10.2; the first version of the port also with the ROCm 7.10 SDK (`llvm/bin/clang++`, `lib/libamdhip64.so`, device bitcode)

Windows remains the primary target.

## Ryzen 7 5700X on Ubuntu

These three runs used Ubuntu 26.04, a Ryzen 7 5700X (8 cores, AVX2), RX 7900 XTX
(24 GiB, 315 W, −20 mV), 92 GiB available to Linux and HIP 7.1. The build was
[`488b282`](https://github.com/tuukka-miettinen/Pyroclast/commit/488b282276cda456f3d1efeb8cfde005274c6b29), upstream `5528b31` with a partial attention tile fix
in `kernels/nemochonk.cpp`. Qwen4 is unchanged from upstream.

Median tokens per second over three rounds of `tools/bench.py`, one request at
a time, with `--ctx 262144 --reserve 2 --threads 8 --chunk 16384`. The longer
cases use the same synthetic records across models. The 4K and 16K labels
refer to the workload. Actual token counts depend on the tokenizer and per-run request markers. Follow
each link for ranges, output caps, sanity checks and raw results.

| Model | 4K case (tokens) | Read | Decode | 16K case (tokens) | Read | Decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [NemoChonk](bench-results/2026-12-21-pyroclast-xtx-203935/README.md) | 4,096 | 2,156.8 | 100.0 | 16,360 | 3,896.9 | 94.4 |
| [Qwen4 4-bit](bench-results/2026-12-21-pyroclast-xtx-211205/README.md) | 5,554 | 6,929.5 | 201.9 | 22,199 | 6,726.0 | 192.2 |
| [Qwen4 8-bit](bench-results/2026-12-21-pyroclast-xtx-210535/README.md) | 5,553 | 5,393.4 | 97.0 | 22,198 | 6,313.6 | 93.8 |

All nine performance responses for each Qwen4 run reached the 512-token cap.
NemoChonk passed 12/12 sanity checks, Qwen4 4-bit passed 9/12 and Qwen4 8-bit
passed 8/12. Both Qwen4 runs returned some Markdown-fenced JSON and dropped
the ID prefixes in retrieval case R4.

## What differs

| file | Windows | Linux |
| --- | --- | --- |
| `build.rs` | `lib\llvm\bin\clang++.exe` under `..\rocm-10.2` | `llvm/bin/clang++` or `lib/llvm/bin/clang++` under `PYROCLAST_ROCM`, `../rocm`, or `/opt/rocm`; bitcode found in the SDK layout |
| `src/hip.rs` | `LoadLibraryExW("amdhip64_7.dll")` | `dlopen("libamdhip64.so")` from `PYROCLAST_ROCM`, `../rocm`, or `/opt/rocm`; `PYROCLAST_HIP` points at the library file |
| `src/cpu.rs` | cores from `GetLogicalProcessorInformationEx`, `SetThreadAffinityMask` / `SetThreadPriority` | cores from sysfs, `sched_setaffinity` and `setpriority` |
| `src/gguf.rs` | `seek_read`, `FILE_FLAG_NO_BUFFERING` | `FileExt::read_at`, `O_DIRECT` (falls back to buffered open where the filesystem refuses it) |
| `src/mem.rs` | `VirtualAlloc` / `VirtualFree` | `mmap(MAP_PRIVATE\|MAP_ANONYMOUS)` / `munmap` |
| `src/win.rs` | PDH GPU Adapter Memory counter | `/sys/class/drm/card*/device/mem_info_vram_used` (the busiest card) |
| `src/picture.rs` | Windows Imaging Component (WIC) | Python 3 + Pillow subprocess (EXIF orientation applied, alpha blended over white) |
| `src/ui` (the page) | sensors from ADL and PDH | sensors from `/sys/class/drm`, hwmon and `/sys/class/kfd` |
| `pyroclast.sh`, `run.sh`, `tools/run.sh` | `pyroclast.ps1`, `tools/run.ps1` | `pyroclast.sh` starts and stops the server in the background and opens the [page](USAGE.md#page-in-the-browser); `run.sh` runs any command in the terminal |

The experts' maths uses AVX-512 or AVX2, whichever the processor has. That is decided at the start and is the same on both systems.

On Linux the picture decoder runs `python3 -c ...`; it needs the Pillow package (`pip install Pillow` or the system
package) and inherits `PYTHONPATH` from the server's environment. HEIC needs `pillow-heif`, which Windows gets from the
installed WIC codec.

## Building and running

```sh
export PYROCLAST_ROCM=/path/to/rocm        # a ROCm SDK: llvm/bin/clang++ to build, lib/libamdhip64.so* to run
cargo build --release                      # or: PYROCLAST_CHIPS=gfx1100 cargo build --release
./run.sh probe                             # card recognized, kernels behave as expected
./run.sh ui                                # the page: get a model, start it, chat (http://127.0.0.1:8090)
./run.sh serve                             # or without the page; also: ./run.sh chat "..."
```

[The page in the browser](USAGE.md#page-in-the-browser) is new in 0.6.1 and **has not been tried on Linux yet**, only compiled. If something looks wrong, please open an issue; `serve` does not need it.
`./pyroclast.sh start qwen4-4bit` starts a model in the background and opens the page.

`PYROCLAST_ROCM` may be omitted when a `rocm` folder sits beside the repository, the SDK is in `/opt/rocm`, or `HIP_PATH` or `ROCM_PATH` names its folder. Models are
found in `../models/` as on Windows (see the README), and the same command-line options apply.

## Checks on the Ryzen 9 5950X

With the version that was merged (`34538c2`, ROCm 10.2), [reported by tanc](https://github.com/AlienTekOrigin/Pyroclast/pull/4):

- `cargo test --release`: 41 passed, 0 failed, 3 ignored.
- `tools/server_test.py`: all 38 checks passed. The server chose AVX2.
- `tools/bench.py --rounds 2` against a server with `--reserve 4 --swaps 32 --guess 1`: sanity 12/12.

| Case | Read tok/s (median) | Decode tok/s (median) | TTFT s |
| --- | ---: | ---: | ---: |
| short | 201.6 | 126.5 | 0.25 |
| prompt-4k | 3,057.2 | 112.0 | 1.36 |
| prompt-16k | 3,589.2 | 109.7 | 4.58 |

[The same benchmark on the Windows PC](bench-results/2026-12-21-avx2/README.md#a-processor-without-avx-512)

With the port as first submitted (`5db4411`, ROCm 7.10), which had AVX2 kernels of its own:

- `cargo test --release` — 36 passed, 0 failed, 2 ignored (the ignored tests read real model files).
- `python3 tools/server_test.py` against `./run.sh serve` — **ALL CHECKS PASSED** (both ports, streaming, tools,
  pictures, JSON schemas, long-context 600k rejection, chat switching, four concurrent requests).
- `tools/run.sh "same --at 5000" 400` — 200/200 identical tokens at temperatures 0, 0.7 and 1.
- `python3 tools/bench.py --rounds 2 --gpu "AMD Radeon RX 7900 XTX" --cpu "AMD Ryzen 9 5950X" --ram-gib 125` — sanity 12/12,
  saved in `docs/bench-results/2026-12-21-pyroclast-xtx-085843/`:

| Case | Read tok/s (median) | Decode tok/s (median) | TTFT s |
| --- | ---: | ---: | ---: |
| short | 202.0 | 120.6 | 0.25 |
| prompt-4k | 2,200.6 | 111.4 | 1.88 |
| prompt-16k | 3,112.5 | 108.7 | 5.28 |

## Optional transparent huge pages

For large models, try requesting transparent huge pages before HIP pins
the expert weights. Set the variable only for the process that loads the model.

```sh
PYROCLAST_HUGEPAGES=1 ./run.sh serve
```

This is off by default. It calls `madvise(MADV_HUGEPAGE)` for anonymous host
allocations of at least 2 GiB. Availability depends on kernel policy and
fragmentation. A failed request prints a warning and loading continues.
No system-wide settings or reserved huge page pool are needed.

For an existing systemd user service, run `systemctl --user edit pyroclast.service`
and add the following lines, adjusting the unit name if needed.

```ini
[Service]
Environment=PYROCLAST_HUGEPAGES=1
```

Restart the service when idle. To check how much of the process uses
transparent huge pages, run the following after the model is ready.

```sh
pid=$(systemctl --user show pyroclast.service -p MainPID --value)
grep AnonHugePages /proc/"$pid"/smaps_rollup
```

Remove the environment line and restart the service to restore the default.

## Notes

- On this host the GPU is power-capped at its stock 303 W; prefill and decode rates vary with card clock state.
- `PYROCLAST_HIP` overrides only the runtime library path (for example a different ROCm install than the one used to
  build); the build always uses `PYROCLAST_ROCM`.
- `pyroclast.ps1` and the Windows helper scripts are not used on Linux.
