"""Convert per-layer prefill counts from collect.patch to Pyroclast's NemoChonk expert profile."""
import json
from pathlib import Path
import struct
import sys

layers, experts, top_k = 28, 512, 10
counts = [[0] * experts for _ in range(layers)]
tokens = 0
rows = Path(sys.argv[1]).read_text().splitlines()
if not rows or len(rows) % layers:
    raise ValueError("Incomplete expert counts")
for i, row in enumerate(rows):
    layer, n, data = row.split(" ", 2)
    if i % layers == 0:
        chunk = int(n)
        tokens += chunk
    hits = json.loads(data)
    if int(layer) != i % layers or int(n) != chunk or len(hits) != experts or sum(hits) != top_k * chunk:
        raise ValueError(f"Bad layer or token count on line {i+1}")
    current = counts[int(layer)]
    for j, count in enumerate(hits):
        if not 0 <= count <= chunk:
            raise ValueError("Unexpected expert count")
        current[j] += count
with Path(sys.argv[2]).open("xb") as f:
    f.write(struct.pack("<8sQ", b"NCEPROF1", tokens))
    for layer in counts:
        f.write(struct.pack(f"<{experts}Q", *layer))
print("profile tokens", tokens, "total routes", tokens * layers * top_k)
