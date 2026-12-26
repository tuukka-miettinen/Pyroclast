// Compile per-chip HIP kernels on Windows and Linux. No HIP/C++ headers are needed.
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
// The codebooks of the i-quants: the kernels get them as a header.
#[allow(dead_code)]
#[path = "src/qwen4/grids.rs"]
mod grids;

/// Every RDNA 3 (gfx110x), RDNA 3.5 (gfx115x) and RDNA 4 (gfx120x) chip this compiler knows as a product, and the RDNA 2 cards with
/// 8 GB or more (gfx1030 to 1032). RDNA 2 inside processors is far too slow.
const CHIPS: [&str; 13] = ["gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1200", "gfx1201"];

fn first(paths: Vec<PathBuf>, what: &str) -> PathBuf {
    paths.into_iter().find(|p| p.is_file()).unwrap_or_else(|| panic!("{what} not found; set PYROCLAST_CLANG and PYROCLAST_DEVICE_LIBS"))
}
/// The third is where AMD's installer for Windows puts it, with the bitcode in amdgcn/bitcode.
const CLANG: [&str; 5] = ["lib/llvm/bin/clang++.exe", "lib/llvm/bin/clang++", "bin/clang++.exe", "llvm/bin/clang++", "bin/clang++"];

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    for v in ["PYROCLAST_ROCM", "HIP_PATH", "ROCM_PATH", "PYROCLAST_CLANG", "PYROCLAST_DEVICE_LIBS"] { println!("cargo:rerun-if-env-changed={v}"); }
    println!("cargo:rerun-if-env-changed=PYROCLAST_CHIPS");
    println!("cargo:rerun-if-env-changed=PYROCLAST_CCACHE");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=src/qwen4/grids.rs");
    std::fs::write(out.join("grids.h"), grids::header()).unwrap();
    std::fs::write(out.join("grids16.h"), grids::header16()).unwrap();
    let windows = std::env::var("CARGO_CFG_TARGET_OS").unwrap() == "windows";
    // PYROCLAST_ROCM, else a ROCm folder beside the repository (rocm-10.2 on Windows, rocm on Linux), else /opt/rocm on Linux, else what
    // ROCm's own HIP_PATH or ROCM_PATH name, if there is a compiler. These come last: they often name an older ROCm.
    let rocm = std::env::var_os("PYROCLAST_ROCM").map(PathBuf::from).unwrap_or_else(|| {
        let beside = root.join("..").join(if windows { "rocm-10.2" } else { "rocm" });
        if beside.exists() { return beside; }
        if !windows && PathBuf::from("/opt/rocm").exists() { return PathBuf::from("/opt/rocm"); }
        let own = ["HIP_PATH", "ROCM_PATH"].iter().filter_map(|v| Some((v, PathBuf::from(std::env::var_os(v)?)))).find(|(_, p)| CLANG.iter().any(|c| p.join(c).exists()));
        own.map_or(beside, |(v, p)| { println!("cargo:warning=building with the ROCm that {v} names: {} (tested with 10.2)", p.display()); p })
    });
    let clang = std::env::var_os("PYROCLAST_CLANG").map(PathBuf::from).unwrap_or_else(|| {
        let mut paths: Vec<_> = CLANG.iter().map(|p| rocm.join(p)).collect();
        if !windows { paths.extend([PathBuf::from("/usr/bin/clang++-21"), PathBuf::from("/usr/bin/clang++")]); }
        first(paths, "HIP clang++")
    });
    if !clang.is_file() { panic!("clang++ not found at {}", clang.display()); }
    let device_libs = std::env::var_os("PYROCLAST_DEVICE_LIBS").map(PathBuf::from).unwrap_or_else(|| {
        let dirs = [rocm.join("lib/llvm/amdgcn/bitcode"), rocm.join("lib/llvm/lib/amdgcn/bitcode"), rocm.join("llvm/lib/amdgcn/bitcode"), rocm.join("amdgcn/bitcode"), rocm.join("llvm/lib/clang/21/amdgcn/bitcode"), PathBuf::from("/usr/lib/llvm-21/lib/clang/21/amdgcn/bitcode")];
        dirs.into_iter().find(|d| d.join("ocml.bc").is_file()).unwrap_or_else(|| panic!("ROCm bitcode not found; set PYROCLAST_DEVICE_LIBS"))
    });
    // The test build runs the RDNA 4 code on an RDNA 3 card, see kernels/prelude.h.
    let as_rdna4 = std::env::var_os("CARGO_FEATURE_AS_RDNA4").is_some();
    let as_rdna2 = std::env::var_os("CARGO_FEATURE_AS_RDNA2").is_some(); // the same for RDNA 2
    if as_rdna2 && as_rdna4 { panic!("as-rdna2 and as-rdna4 exclude each other"); }
    // PYROCLAST_CCACHE: path (or "1" for one on PATH, "0" to turn it off); unset uses one on PATH if it starts.
    let ccache = match std::env::var("PYROCLAST_CCACHE") {
        Ok(v) if matches!(v.to_ascii_lowercase().as_str(), "" | "0" | "off" | "false") => None,
        Ok(v) => {
            let p = if v == "1" { PathBuf::from(if cfg!(windows) { "ccache.exe" } else { "ccache" }) } else { PathBuf::from(&v) };
            if !runs(&p) { panic!("PYROCLAST_CCACHE={v}: ccache could not be started"); }
            Some(p)
        }
        Err(_) => {
            let p = PathBuf::from(if cfg!(windows) { "ccache.exe" } else { "ccache" });
            runs(&p).then_some(p)
        }
    };
    let chips: Vec<String> = match std::env::var("PYROCLAST_CHIPS") {
        Ok(c) => c.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect(),
        Err(_) => CHIPS.iter().filter(|c| !(as_rdna4 || as_rdna2) || c.starts_with("gfx110")).map(|c| c.to_string()).collect(),
    };
    if let Some(c) = chips.iter().find(|c| !CHIPS.contains(&c.as_str())) { panic!("PYROCLAST_CHIPS: {c} is not one of {}", CHIPS.join(", ")); }
    // the long ones first, so that the short ones fill the gaps
    let jobs: Vec<(&str, &String)> = ["nemochonk", "nemochonka", "nemochonki", "qwen4", "qwen4k", "qwen4k3", "qwen4km", "qwen4n", "qwen4i", "qwen4f", "qwen4a", "deepseek", "muse", "probe"].iter().flat_map(|n| chips.iter().map(move |c| (*n, c))).collect();
    let next = AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(jobs.len()).min(4);
    std::thread::scope(|s| for _ in 0..threads {
        s.spawn(|| while let Some((name, chip)) = jobs.get(next.fetch_add(1, Relaxed)) {
            // qwen4k, qwen4k3, qwen4km, qwen4n, qwen4i: the kernels of Qwen4 once more, for 4-bit files, 3-bit files, files with mixed experts, files with NVFP4 experts and files with experts in i-quants; qwen4f: for Qwen3.8-Flash-Next; qwen4a: for files in any other of the common formats; nemochonka: NemoChonk's for such files; nemochonki: NemoChonk's for files with experts in i-quants
            let src = root.join("kernels").join(format!("{}.cpp", if name.starts_with("qwen4") { "qwen4" } else if name.starts_with("nemochonk") { "nemochonk" } else { name }));
            let mut cmd = match &ccache {
                Some(c) => { let mut cmd = Command::new(c); cmd.arg(&clang); cmd }
                None => Command::new(&clang),
            };
            let st = cmd
                .args(["-c", "-x", "hip", "--offload-device-only", "--no-gpu-bundle-output"])
                .arg(format!("--offload-arch={chip}"))
                .args(["-nogpuinc", "-nostdinc", "-O3", "-std=c++20", "-ffp-contract=fast", "-fno-math-errno"])
                .args(["-mno-wavefrontsize64", "-Wall", "-Wno-unused-function"])
                .args(as_rdna4.then_some("-DAS_RDNA4"))
                .args(as_rdna2.then_some("-DAS_RDNA2"))
                .args((name.starts_with("qwen4k") || matches!(*name, "qwen4f" | "qwen4a")).then_some("-DK4"))
                .args((*name == "qwen4f").then_some("-DNEXT"))
                .args(matches!(*name, "qwen4a" | "nemochonka").then_some("-DANY"))
                .args((*name == "qwen4k3").then_some("-DK3"))
                .args((*name == "qwen4km").then_some("-DKM"))
                .args((*name == "qwen4n").then_some("-DNV4"))
                .args(matches!(*name, "deepseek" | "muse").then(|| format!("-I{}", out.display())))
                .args(matches!(*name, "qwen4i" | "nemochonki").then(|| ["-DIQ".to_string(), format!("-I{}", out.display())]).into_iter().flatten())
                .arg(format!("--rocm-path={}", rocm.display()))
                .arg(format!("--rocm-device-lib-path={}", device_libs.display()))
                .arg("-o").arg(out.join(format!("{name}-{chip}.co"))).arg(&src)
                .status()
                .expect("could not start clang++");
            if !st.success() { panic!("kernel compile failed: {} for {chip}", src.display()); }
        });
    });
    let list: String = chips.iter().map(|c| format!("    (\"{c}\", include_bytes!(\"nemochonk-{c}.co\"), include_bytes!(\"qwen4-{c}.co\"), include_bytes!(\"probe-{c}.co\"), include_bytes!(\"qwen4k-{c}.co\"), include_bytes!(\"muse-{c}.co\"), include_bytes!(\"qwen4n-{c}.co\"), include_bytes!(\"qwen4k3-{c}.co\"), include_bytes!(\"qwen4i-{c}.co\"), include_bytes!(\"qwen4km-{c}.co\"), include_bytes!(\"deepseek-{c}.co\"), include_bytes!(\"qwen4f-{c}.co\"), include_bytes!(\"qwen4a-{c}.co\"), include_bytes!(\"nemochonka-{c}.co\"), include_bytes!(\"nemochonki-{c}.co\")),\n")).collect();
    std::fs::write(out.join("codes.rs"), format!("&[\n{list}]\n")).unwrap();
}

/// Whether a program starts and exits successfully (probing for ccache).
fn runs(program: &std::path::Path) -> bool {
    Command::new(program).arg("--version")
        .stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null())
        .status().is_ok_and(|s| s.success())
}
