# The kernels of the files with i-quants against those of the 8-bit files of the same build: python3 spills2.py DIR [READELF]
import os, re, subprocess, sys
d = sys.argv[1]
readelf = sys.argv[2] if len(sys.argv) > 2 else "/opt/rocm/llvm/bin/llvm-readelf"
def spills(path):
    out = subprocess.run([readelf, "--notes", path], capture_output=True, text=True, check=True).stdout
    got, name = {}, None
    for line in out.splitlines():
        m = re.search(r"\.symbol:\s*'?([A-Za-z0-9_]+)\.kd'?", line)
        if m: name = m.group(1); continue
        m = re.search(r"\.vgpr_spill_count:\s*(\d+)", line)
        if m and name: got[name] = int(m.group(1)); name = None
    return got
same = 0
for f in sorted(os.listdir(d)):
    if not f.startswith("qwen4i-") or not f.endswith(".co"): continue
    a, b = spills(os.path.join(d, f)), spills(os.path.join(d, f.replace("qwen4i-", "qwen4-")))
    sa, sb = {k: v for k, v in a.items() if v}, {k: v for k, v in b.items() if v}
    own = sorted(k for k in a if k not in b)
    print(f"{f}: {len(a)} kernels, in memory: {', '.join(f'{k} {v}' for k, v in sorted(sa.items())) or 'none'}; {f.replace('qwen4i-', 'qwen4-')}: {', '.join(f'{k} {v}' for k, v in sorted(sb.items())) or 'none'}" + ("" if sa == sb else "  <-- NOT THE SAME"))
    same += sa == sb
    bad = [k for k in own if a[k]]
    if bad: print("   kernels only these files have, in memory: " + ", ".join(bad))
print(f"the same kernels keep the same number of values in memory in {same} of 13 pairs of files")
for k in ["p_mul_k", "p_expert1", "p_expert2", "d_ffn1", "d_ffn1_both", "d_ffn2_t4", "d_ffn2_both_t4", "d_mulk_2048_t4", "d_mulk_4096_t4"]:
    print(f"  {k}: " + ", ".join(str(spills(os.path.join(d, f)).get(k, "-")) for f in sorted(os.listdir(d)) if f.startswith("qwen4i-") and f.endswith(".co")))
