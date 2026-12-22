// Compile per-chip HIP kernels on Windows and Linux. No HIP/C++ headers are needed.
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

/// Every RDNA 3 (gfx110x), RDNA 3.5 (gfx115x) and RDNA 4 (gfx120x) chip this compiler knows as a product.
const CHIPS: [&str; 10] = ["gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201"];

fn first(paths: Vec<PathBuf>, what: &str) -> PathBuf {
    paths.into_iter().find(|p| p.is_file()).unwrap_or_else(|| panic!("{what} not found; set PYROCLAST_CLANG and PYROCLAST_DEVICE_LIBS"))
}
fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for key in ["PYROCLAST_ROCM", "PYROCLAST_CLANG", "PYROCLAST_DEVICE_LIBS"] { println!("cargo:rerun-if-env-changed={key}"); }
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=build.rs");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    let rocm = std::env::var_os("PYROCLAST_ROCM").map(PathBuf::from)
        .unwrap_or_else(|| {
            let beside = root.join("..").join(if windows { "rocm-10.2" } else { "rocm" });
            if windows || beside.is_dir() { beside } else { PathBuf::from("/opt/rocm") }
        });
    let clang = std::env::var_os("PYROCLAST_CLANG").map(PathBuf::from).unwrap_or_else(|| {
        if windows { rocm.join("lib/llvm/bin/clang++.exe") }
        else { first(vec![rocm.join("llvm/bin/clang++"), rocm.join("lib/llvm/bin/clang++"), rocm.join("bin/clang++"), PathBuf::from("/usr/bin/clang++-21"), PathBuf::from("/usr/bin/clang++")], "HIP clang++") }
    });
    if !clang.is_file() { panic!("clang++ not found at {}", clang.display()); }
    let device_libs = std::env::var_os("PYROCLAST_DEVICE_LIBS").map(PathBuf::from).unwrap_or_else(|| {
        let dirs = [rocm.join("lib/llvm/amdgcn/bitcode"), rocm.join("lib/llvm/lib/amdgcn/bitcode"), rocm.join("llvm/lib/amdgcn/bitcode"), rocm.join("amdgcn/bitcode"), rocm.join("llvm/lib/clang/21/amdgcn/bitcode"), PathBuf::from("/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode")];
        dirs.into_iter().find(|d| d.join("ocml.bc").is_file()).unwrap_or_else(|| panic!("ROCm bitcode not found; set PYROCLAST_DEVICE_LIBS"))
    });
    println!("cargo:rerun-if-env-changed=PYROCLAST_CHIPS");
    // The test build runs the RDNA 4 code on an RDNA 3 card, see kernels/prelude.h.
    let as_rdna4 = std::env::var_os("CARGO_FEATURE_AS_RDNA4").is_some();
    let chips: Vec<String> = match std::env::var("PYROCLAST_CHIPS") {
        Ok(c) => c.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        Err(_) => CHIPS.iter().filter(|c| !as_rdna4 || c.starts_with("gfx110")).map(|c| c.to_string()).collect(),
    };
    if let Some(c) = chips.iter().find(|c| !CHIPS.contains(&c.as_str())) { panic!("PYROCLAST_CHIPS: {c} is not one of {}", CHIPS.join(", ")); }
    // the long ones first, so that the short ones fill the gaps
    let jobs: Vec<(&str, &String)> = ["nemochonk", "qwen4", "qwen4k", "qwen4n", "muse", "probe"].iter().flat_map(|n| chips.iter().map(move |c| (*n, c))).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len()).min(4);
    std::thread::scope(|s| for _ in 0..threads {
        s.spawn(|| while let Some((name, chip)) = jobs.get(next.fetch_add(1, Relaxed)) {
            // qwen4k, qwen4n: the kernels of Qwen4 once more, for 4-bit files and for files with NVFP4 experts
            let src = root.join("kernels").join(format!("{}.cpp", if name.starts_with("qwen4") { "qwen4" } else { name }));
            let st = Command::new(&clang)
                .args(["-x", "hip", "--offload-device-only", "--no-gpu-bundle-output"])
                .arg(format!("--offload-arch={chip}"))
                .args(["-nogpuinc", "-nostdinc", "-O3", "-std=c++20", "-ffp-contract=fast", "-fno-math-errno"])
                .args(["-mno-wavefrontsize64", "-Wall", "-Wno-unused-function"])
                .args(as_rdna4.then_some("-DAS_RDNA4"))
                .args((*name == "qwen4k").then_some("-DK4"))
                .args((*name == "qwen4n").then_some("-DNV4"))
                .arg(format!("--rocm-path={}", rocm.display()))
                .arg(format!("--rocm-device-lib-path={}", device_libs.display()))
                .arg("-o").arg(out.join(format!("{name}-{chip}.co"))).arg(&src)
                .status()
                .expect("could not start clang++");
            if !st.success() { panic!("kernel compile failed: {} for {chip}", src.display()); }
        });
    });
    let list: String = chips.iter().map(|c| format!("    (\"{c}\", include_bytes!(\"nemochonk-{c}.co\"), include_bytes!(\"qwen4-{c}.co\"), include_bytes!(\"probe-{c}.co\"), include_bytes!(\"qwen4k-{c}.co\"), include_bytes!(\"muse-{c}.co\"), include_bytes!(\"qwen4n-{c}.co\")),\n")).collect();
    std::fs::write(out.join("codes.rs"), format!("&[\n{list}]\n")).unwrap();
}
