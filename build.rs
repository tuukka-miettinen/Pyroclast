// Build the same gfx1100 HIP kernels on Windows and Linux. No HIP/C++ headers are needed.
use std::path::{Path, PathBuf};
use std::process::Command;

fn first(paths: Vec<PathBuf>, what: &str) -> PathBuf {
    paths.into_iter().find(|p| p.is_file()).unwrap_or_else(|| panic!("{what} not found; set PYROCLAST_CLANG and PYROCLAST_DEVICE_LIBS"))
}
fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for key in ["PYROCLAST_ROCM", "PYROCLAST_CLANG", "PYROCLAST_DEVICE_LIBS"] { println!("cargo:rerun-if-env-changed={key}"); }
    println!("cargo:rerun-if-changed=kernels");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    let rocm = std::env::var_os("PYROCLAST_ROCM").map(PathBuf::from)
        .unwrap_or_else(|| if windows { root.join("..").join("rocm-10.2") } else { PathBuf::from("/opt/rocm") });
    let clang = std::env::var_os("PYROCLAST_CLANG").map(PathBuf::from).unwrap_or_else(|| {
        if windows { rocm.join("lib/llvm/bin/clang++.exe") }
        else { first(vec![rocm.join("llvm/bin/clang++"), rocm.join("lib/llvm/bin/clang++"), PathBuf::from("/usr/bin/clang++-21"), PathBuf::from("/usr/bin/clang++")], "HIP clang++") }
    });
    if !clang.is_file() { panic!("clang++ not found at {}", clang.display()); }
    let device_libs = std::env::var_os("PYROCLAST_DEVICE_LIBS").map(PathBuf::from).unwrap_or_else(|| {
        let dirs = [rocm.join("lib/llvm/amdgcn/bitcode"), rocm.join("amdgcn/bitcode"), rocm.join("llvm/lib/clang/21/amdgcn/bitcode"), PathBuf::from("/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode")];
        dirs.into_iter().find(|d| d.join("ocml.bc").is_file()).unwrap_or_else(|| panic!("ROCm bitcode not found; set PYROCLAST_DEVICE_LIBS"))
    });
    for name in ["probe", "engine"] {
        let src = root.join("kernels").join(format!("{name}.cpp"));
        let dst = out.join(format!("{name}.co"));
        let mut cmd = Command::new(&clang);
        cmd.args(["-x", "hip", "--offload-arch=gfx1100", "--offload-device-only", "--no-gpu-bundle-output"])
            .args(["-nogpuinc", "-nostdinc", "-O3", "-std=c++20", "-ffp-contract=fast", "-fno-math-errno"])
            .args(["-mno-wavefrontsize64", "-Wall", "-Wno-unused-function"])
            .arg(format!("--rocm-path={}", rocm.display()))
            .arg(format!("--rocm-device-lib-path={}", device_libs.display()));
        // A user-local LLVM installation may not be on PATH.
        if !windows {
            let linker = clang.parent().unwrap_or(Path::new(".")).join("ld.lld");
            if linker.is_file() { cmd.arg(format!("--ld-path={}", linker.display())); }
        }
        let st = cmd.arg("-o").arg(&dst).arg(&src).status().expect("could not start HIP clang++");
        assert!(st.success(), "kernel compile failed: {}", src.display());
    }
}
