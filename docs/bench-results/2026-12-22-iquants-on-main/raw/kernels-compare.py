# Compares the kernels of two builds: python3 codiff2.py OLD_DIR NEW_DIR [OBJDUMP]. Both hold NAME-CHIP.co files.
# A kernel that differs only in the distance to its table of constants (s_add_u32 or s_add_co_u32 sN, sN, 0x...) is counted apart.
import os, re, subprocess, sys
old, new = sys.argv[1], sys.argv[2]
objdump = sys.argv[3] if len(sys.argv) > 3 else "/opt/rocm/llvm/bin/llvm-objdump"
def kernels(path):
    out = subprocess.run([objdump, "-d", "--no-show-raw-insn", "--no-leading-addr", path], capture_output=True, text=True, check=True).stdout
    fns, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"^(?:[0-9a-f]+ )?<(.+)>:$", line)
        if m: cur = fns.setdefault(m.group(1), []); continue
        if cur is None or not line.strip(): continue
        cur.append(re.sub(r"\s+", " ", line.split("//")[0]).strip())
    return fns
add = re.compile(r"^s_add(?:_co)?_u32 (s\d+), \1, 0x[0-9a-f]+$")
def only_distance(x, y):
    if len(x) != len(y): return False
    for p, q in zip(x, y):
        if p == q: continue
        a, b = add.match(p), add.match(q)
        if not a or not b or a.group(1) != b.group(1): return False
    return True
total = same = dist = other = 0
names, added_all = {}, {}
for f in sorted(os.listdir(old)):
    if not f.endswith(".co"): continue
    if not os.path.exists(os.path.join(new, f)): print(f"{f}: gone"); continue
    a, b = kernels(os.path.join(old, f)), kernels(os.path.join(new, f))
    differ = [k for k in a if k in b and a[k] != b[k]]
    gone = [k for k in a if k not in b]
    added = [k for k in b if k not in a]
    d = [k for k in differ if only_distance(a[k], b[k])]
    o = [k for k in differ if k not in d]
    total += len(a); same += len(a) - len(differ) - len(gone); dist += len(d); other += len(o)
    for k in d: names[k] = names.get(k, 0) + 1
    for k in added: added_all[k] = added_all.get(k, 0) + 1
    print(f"{f:22} {len(a):4} kernels before, {len(a) - len(differ) - len(gone):4} the same, {len(d):2} differ in the distance to their constants only, {len(o)} differ otherwise, {len(gone)} gone, {len(added)} new")
    for k in o:
        x, y = a[k], b[k]
        print(f"    {k}: {len(x)} and {len(y)} lines")
        for i, (p, q) in enumerate(zip(x, y)):
            if p != q: print(f"        {i}: {p}   |   {q}")
    if gone: print("    gone:", " ".join(gone))
new_only = [f for f in sorted(os.listdir(new)) if f.endswith(".co") and not os.path.exists(os.path.join(old, f))]
print()
print(f"{same} of {total} kernels are the same, {dist} differ in the distance to their constants only, {other} differ otherwise; new files: {len(new_only)} ({' '.join(new_only[:3])} ...)")
print("differ in the distance only, by name (files):", ", ".join(f"{k} {v}" for k, v in sorted(names.items())))
print("new kernels in the old files, by name (files):", ", ".join(f"{k} {v}" for k, v in sorted(added_all.items())))
