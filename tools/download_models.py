"""Download the exact upstream model files, pinned to HF commits and checked against LFS SHA-256."""
import concurrent.futures
import hashlib
import json
import pathlib
import shutil
import subprocess
import urllib.request

root = pathlib.Path(__file__).resolve().parents[2] / "models"
repos = {
    "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF": ("2d97c7fa3125be8cd9be881d815518bfcdbe8d71", [
        ("NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/", ""),
        ("mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "NemoChonk-llama/"),
    ]),
    "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF": ("230bd63684ec5070de38c6feecec8ce2767de429", [
        ("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "NemoChonk-MTP/"),
    ]),
}
jobs = []
for repo, (revision, wanted) in repos.items():
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true") as r:
        meta = json.load(r)
    for f in meta["siblings"]:
        name = f["rfilename"]
        for prefix, destination in wanted:
            if (prefix.endswith("/") and name.startswith(prefix)) or name == prefix:
                path = root / (destination + name if not destination else destination + pathlib.PurePosixPath(name).name)
                jobs.append((repo, meta["sha"], name, path, f.get("size"), f.get("lfs", {}).get("sha256")))
                break

def download(job):
    repo, revision, name, path, size, digest = job
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    if not path.exists():
        url = f"https://huggingface.co/{repo}/resolve/{revision}/{name}?download=true"
        print(f"Downloading {name} ({size} bytes)", flush=True)
        if shutil.which("aria2c"):
            subprocess.run(["aria2c", "--continue=true", "--max-connection-per-server=8", "--split=8", "--min-split-size=32M",
                            "--file-allocation=none", "--auto-file-renaming=false", "--summary-interval=30", "--console-log-level=warn",
                            "--dir", str(path.parent), "--out", partial.name, url], check=True)
        else:
            subprocess.run(["curl", "--fail", "--location", "--retry", "5", "--retry-delay", "2", "--continue-at", "-",
                            "--silent", "--show-error", "--output", str(partial), url], check=True)
        if size is not None and partial.stat().st_size != size:
            raise RuntimeError(f"Incomplete download: {partial}")
        source = partial
    else:
        source = path
    if digest:
        print(f"Checking {name}", flush=True)
        with source.open("rb") as f:
            got = hashlib.file_digest(f, "sha256").hexdigest()
        if got != digest:
            raise RuntimeError(f"Checksum mismatch: {source}")
    if source == partial:
        partial.rename(path)
    print(f"Ready: {path}", flush=True)
    return {"repo": repo, "revision": revision, "file": name, "local": str(path), "size": size, "sha256": digest}

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results = list(pool.map(download, jobs))
root.mkdir(parents=True, exist_ok=True)
(root / "pyroclast-manifest.json").write_text(json.dumps(results, indent=2) + "\n")
