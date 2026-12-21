#!/bin/sh
# Build and run Pyroclast on Linux. PYROCLAST_ROCM points at the ROCm folder that has llvm/bin/clang++ (to build) and
# lib/libamdhip64.so* (to run); a `rocm` folder beside this repository or /opt/rocm works too.
set -eu
cd "$(dirname "$0")"
[ -x target/release/pyroclast ] || cargo build --release || exit 1
exec target/release/pyroclast "$@"
