# Source from bash. Use the user-local ROCm installation on Linux.
pyroclast_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
pyroclast_deps="${PYROCLAST_DEPS:-$pyroclast_repo/../pyroclast-deps}"
pyroclast_sysroot="$pyroclast_deps/root"
pyroclast_rust="${PYROCLAST_RUST_BIN:-$HOME/.cargo/bin}"
if [[ -x "$pyroclast_rust/cargo" ]]; then export PATH="$pyroclast_rust:$PATH"; fi
if [[ -x "$pyroclast_sysroot/usr/lib/llvm-21/bin/clang++" ]]; then
    export PYROCLAST_CLANG="$pyroclast_sysroot/usr/lib/llvm-21/bin/clang++"
    export PYROCLAST_DEVICE_LIBS="$pyroclast_sysroot/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode"
    export PYROCLAST_HIP_LIBRARY="$pyroclast_sysroot/usr/lib/x86_64-linux-gnu/libamdhip64.so.7"
    export LD_LIBRARY_PATH="$pyroclast_sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export PATH="$pyroclast_sysroot/usr/lib/llvm-21/bin:$pyroclast_sysroot/usr/bin:$PATH"
    export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$pyroclast_repo/tools/cc-linux.sh"
fi
export PYROCLAST_DEPS="$pyroclast_deps"
