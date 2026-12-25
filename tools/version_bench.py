"""Measures this version with BetterBench --quick, one run per model, for the charts that compare versions:

    python tools/version_bench.py --models DIR [--only NAME,NAME] [--exe FILE]

DIR is the folder that holds the model folders. The results go to docs/bench-results/vX.Y.Z; tools/readme_art.py draws the newest
version against the one before it. Same settings for every version, or they cannot be compared. Takes about 4 minutes per model.
Nothing else may use the graphics card meanwhile."""
import argparse, json, os, socket, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {  # folder or first file, context, quantization
    "nemochonk": ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE", 262144, "MXFP4_MOE"),
    "qwen4-4bit": ("Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf", 524288, "UD-Q4_K_XL"),
    "qwen4-3bit": ("Qwen4-35B-A3B-GGUF/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf", 524288, "UD-Q3_K_XL"),
    "qwen4-8bit": ("Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf", 524288, "UD-Q8_K_XL"),
    "qwen4-unbound": ("Qwen4-35B-A3B-Unbound-GGUF/Q4_K_M-Paired/Qwen4-35B-A3B-Unbound-Q4_K_M-Paired-00001-of-00002.gguf", 524288, "Q4_K_M-Paired"),
    "muse": ("Muse-Glimmer-1.5-30B-Unbound-GGUF/Muse-Glimmer-1.5-30B-Unbound-Q4_K_M.gguf", 40960, "Q4_K_M"),
    "muse-int4": ("Muse-Glimmer-1.5-30B-INT4/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 40960, "INT4"),
    "muse-3bit": ("Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf", 40960, "GSQ-RCO IQ3_XXS"),
    "flash-next": ("Qwen3.8-Flash-Next-UD-Q4_K_XL-GGUF/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf", 262144, "UD-Q4_K_XL"),
    "deepseek": ("DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf", 1048576, "GSQ-RCO IQ2_XXS"),
}
PORT = 8083


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--models", required=True, type=Path)
    a.add_argument("--only", default=",".join(MODELS))
    a.add_argument("--exe", type=Path, default=ROOT / "target/release" / ("pyroclast.exe" if os.name == "nt" else "pyroclast"))
    a.add_argument("--gpu", default="RX 7900 XTX 24GB"); a.add_argument("--cpu", default="Ryzen 9 9950X3D"); a.add_argument("--ram", default="96GB")
    a = a.parse_args()
    version = subprocess.run([a.exe, "--version"], capture_output=True, text=True, check=True).stdout.split()[1]
    if f'version = "{version}"' not in (ROOT / "Cargo.toml").read_text(encoding="utf8"): sys.exit(f"{a.exe} is version {version}, Cargo.toml says something else: build first")
    out = ROOT / "docs/bench-results" / f"v{version}"
    out.mkdir(parents=True, exist_ok=True)
    for port in (PORT, 8082):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0: sys.exit(f"port {port} is taken: another engine is running")
    config = out / "config.json"
    config.write_text(json.dumps({"prefill_depths": [2000, 8000, 16000, 32000]}, indent=2), encoding="utf8")
    for name in a.only.split(","):
        where, ctx, quant = MODELS[name]
        log = Path(tempfile.gettempdir()) / f"pyroclast-bench-{name}.log"
        with open(log, "w") as f: p = subprocess.Popen([a.exe, "serve", "--model", a.models / where, "--ctx", str(ctx)], stdout=f, stderr=subprocess.STDOUT)
        try:
            t, health = time.time(), {}
            while health.get("status") != "ok":
                if p.poll() is not None or time.time() - t > 240: sys.exit(f"{name} did not start:\n" + log.read_text(errors="replace"))
                time.sleep(0.5)
                try: health = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2))
                except OSError: pass
            print(f"{name}: version {health['version']}, ready after {time.time() - t:.0f} s", flush=True)
            for kind, phase in (("writing", "--decode"), ("reading", "--prefill")):
                notes = dict(engine=f"Pyroclast {version}", gpu=a.gpu, cpu=a.cpu, ram=a.ram, quant=quant, ctx=ctx, draft="DFlash2 Q4_0, 15 tokens" if name == "muse" else "DFlash2 Q4_K, 15 tokens" if name in ("muse-int4", "muse-3bit") else "DSpark + copy guessing" if name == "deepseek" else "own MTP head + copy guessing")
                t, to = time.time(), out / f"{name}-{kind}.json"
                r = subprocess.run(["betterbench", "run", "--endpoint", f"http://127.0.0.1:{PORT}/v1", "--model", health["model"], "--quick", phase, "--config", config, "--no-update-check", "--no-html", "--out", to,
                                    *(x for k, v in notes.items() for x in ("--note", f"{k}={v}"))], env=dict(os.environ, PYTHONIOENCODING="utf-8"), capture_output=True, text=True, encoding="utf8", errors="replace")
                if r.returncode: sys.exit(f"{name} {kind} failed:\n{r.stdout[-1500:]}{r.stderr[-1500:]}")
                print(f"  {kind}: {time.time() - t:.0f} s, {to.relative_to(ROOT)}", flush=True)
        finally:
            p.kill()
            p.wait()
        time.sleep(5)
    print("done; now: python tools/readme_art.py")


main()
