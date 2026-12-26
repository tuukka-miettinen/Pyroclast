"""Extract Ubuntu ROCm/LLVM packages into a user directory without changing system packages.

Tested with the Ubuntu 26.04 package set. Requires existing apt indexes and dpkg-deb.
Install Rust separately using the version in rust-toolchain.toml.
"""
import json
import os
import pathlib
import subprocess

repo = pathlib.Path(__file__).resolve().parents[1]
deps = pathlib.Path(os.environ.get("PYROCLAST_DEPS", repo.parent / "pyroclast-deps"))
debs, root = deps / "debs", deps / "root"
debs.mkdir(parents=True, exist_ok=True)
root.mkdir(parents=True, exist_ok=True)
packages = ["clang-21", "lld-21", "libamdhip64-7", "rocm-device-libs-21", "rocminfo", "aria2"]
plan = subprocess.check_output(["apt-get", "-s", "--no-install-recommends", "install", *packages], text=True)
names = [line.split()[1] for line in plan.splitlines() if line.startswith("Inst ")]
print("Downloading user-local packages:", names, flush=True)
if names:
    subprocess.run(["apt-get", "download", *names], cwd=debs, check=True)
for path in sorted(debs.glob("*.deb")):
    subprocess.run(["dpkg-deb", "-x", str(path), str(root)], check=True)
manifest = [{"file": p.name, "bytes": p.stat().st_size} for p in sorted(debs.glob("*.deb"))]
(deps / "packages.json").write_text(json.dumps(manifest, indent=2) + "\n")
print("Extracted toolchain:", root)
