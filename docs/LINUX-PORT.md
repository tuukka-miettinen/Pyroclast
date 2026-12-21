# Linux port

> This report describes the original upstream Fedora port. For this fork, see
> [Linux setup](../LINUX.md) and [runtime and build options](../LINUX.md#implementation).
> Buffered reads and GdkPixbuf are the defaults here.

By [tanc](https://github.com/tanc), [pull request 4](https://github.com/AlienTekOrigin/Pyroclast/pull/4).

Pyroclast also builds and runs on Linux x86_64. The Windows build is unchanged; both share the same Rust code, HIP
kernels and model files, with the platform differences below selected at compile time.

Tested on one Linux PC (2026-12-21):

- AMD Ryzen 9 5950X (Zen 3: AVX2, no AVX-512)
- Radeon RX 7900 XTX 24 GB (`gfx1100`)
- 128 GB RAM, Linux 7.3 (Aurora/Fedora)
- ROCm 10.2; the first version of the port also with the ROCm 7.10 SDK (`llvm/bin/clang++`, `lib/libamdhip64.so`, device bitcode)

No other Linux distribution, card or ROCm version has been tested, and Qwen4 has not been tried on Linux yet. Windows remains the primary target.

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
| `run.sh`, `tools/run.sh` | `pyroclast.ps1`, `tools/run.ps1` | the POSIX equivalents |

The experts' maths uses AVX-512 or AVX2, whichever the processor has. That is decided at the start and is the same on both systems.

On Linux the picture decoder runs `python3 -c ...`; it needs the Pillow package (`pip install Pillow` or the system
package) and inherits `PYTHONPATH` from the server's environment. HEIC needs `pillow-heif`, which Windows gets from the
installed WIC codec.

## Building and running

```sh
export PYROCLAST_ROCM=/path/to/rocm        # a ROCm SDK: llvm/bin/clang++ to build, lib/libamdhip64.so* to run
cargo build --release                      # or: PYROCLAST_CHIPS=gfx1100 cargo build --release
./run.sh probe                             # card recognized, kernels behave as expected
./run.sh serve                             # or: ./run.sh chat "..."
```

`PYROCLAST_ROCM` may be omitted when a `rocm` folder sits beside the repository or the SDK is in `/opt/rocm`. Models are
found in `../models/` as on Windows (see the README), and the same command-line options apply.

## Checks run on the test machine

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

## Notes

- On this host the GPU is power-capped at its stock 303 W; prefill and decode rates vary with card clock state.
- `PYROCLAST_HIP` overrides only the runtime library path (for example a different ROCm install than the one used to
  build); the build always uses `PYROCLAST_ROCM`.
- `pyroclast.ps1` and the Windows helper scripts are kept as shipped; they are not used on Linux.
