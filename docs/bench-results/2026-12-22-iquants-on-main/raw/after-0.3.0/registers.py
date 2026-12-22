# Kernels that do not fit into the registers: python3 spills.py NEW_DIR [OLD_DIR] [READELF]. Reads the notes of every NAME-CHIP.co.
# With OLD_DIR, a kernel is listed only if it is new or spills more than there.
import os, re, subprocess, sys
new = sys.argv[1]
old = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None
readelf = sys.argv[3] if len(sys.argv) > 3 else "/opt/rocm/llvm/bin/llvm-readelf"
def spills(path):
    out = subprocess.run([readelf, "--notes", path], capture_output=True, text=True, check=True).stdout
    got, name = {}, None
    for line in out.splitlines():
        m = re.search(r"\.symbol:\s*'?([A-Za-z0-9_]+)\.kd'?", line)
        if m: name = m.group(1); continue
        m = re.search(r"\.vgpr_spill_count:\s*(\d+)", line)
        if m and name: got[name] = int(m.group(1)); name = None
    return got
files = kernels = 0
worse, total = [], {}
for f in sorted(os.listdir(new)):
    if not f.endswith(".co"): continue
    a = spills(os.path.join(new, f))
    b = spills(os.path.join(old, f)) if old and os.path.exists(os.path.join(old, f)) else {}
    files += 1; kernels += len(a)
    spilling = {k: v for k, v in a.items() if v > 0}
    total[f] = len(spilling)
    for k, v in sorted(spilling.items()):
        if old is None or k not in b or v > b[k]: worse.append(f"{f}: {k} keeps {v} values in memory" + (f" (before: {b[k]})" if k in b else " (new)" if old else ""))
print(f"{files} files, {kernels} kernels, {sum(total.values())} of them keep values in memory" + (f"; new or more than before: {len(worse)}" if old else ""))
by = {}
for f, n in total.items(): by.setdefault(f.split("-")[0], []).append(n)
for k, v in sorted(by.items()): print(f"  {k}-*.co: {sum(v)} in {len(v)} files")
for w in worse[:200]: print("  " + w)
