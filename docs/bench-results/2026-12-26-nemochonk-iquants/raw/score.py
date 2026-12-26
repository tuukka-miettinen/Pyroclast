"""KL divergence of raw logits (rows of f32) from a reference: score.py REF NAME=FILE ... ; each file has rows of 262144 numbers."""
import sys, numpy as np
V = 262144
def soft(x):
    x = x.astype(np.float64); x -= x.max(-1, keepdims=True); p = np.exp(x); s = p.sum(-1, keepdims=True); return p / s, x - np.log(s)
ref = np.memmap(sys.argv[1], np.float32, 'r').reshape(-1, V)
for a in sys.argv[2:]:
    name, f = a.split('=', 1); m = np.memmap(f, np.float32, 'r').reshape(-1, V); n = min(len(ref), len(m)); kl, top = [], 0
    for i in range(0, n, 32):
        p, lp = soft(ref[i:i+32]); _, lq = soft(m[i:i+32]); kl.append((p * (lp - lq)).sum(-1)); top += (ref[i:i+32].argmax(-1) == m[i:i+32].argmax(-1)).sum()
    kl = np.concatenate(kl); print(f"{name:28} mean KL {kl.mean():.5f} +- {kl.std()/n**.5:.5f}, worst {kl.max():.4f}, same best token {top} of {n}")
