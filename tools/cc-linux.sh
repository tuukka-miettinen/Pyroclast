#!/usr/bin/env bash
set -euo pipefail
pyroclast_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
pyroclast_sysroot="${PYROCLAST_DEPS:-$pyroclast_repo/../pyroclast-deps}/root"
exec "$pyroclast_sysroot/usr/lib/llvm-21/bin/clang" \
    "--gcc-toolchain=$pyroclast_sysroot/usr" \
    "--ld-path=$pyroclast_sysroot/usr/lib/llvm-21/bin/ld.lld" "$@"
