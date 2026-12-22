"""Weights of a GGUF file as gguf-py reads them, for comparing with Pyroclast's own readers.

    python tools/gguf_weights.py OUT_DIR FILE [FILE ...] -- NAME:BLOCK [NAME:BLOCK ...]

Writes OUT_DIR/NAME.BLOCK.f32: the weights of tensor NAME from its block BLOCK on as f32, 4096 blocks of 256 weights (or as many
weights in smaller blocks; fewer if the tensor ends). The test `real_files` in src/qwen4/iq.rs reads them:

    PYROCLAST_IQ_FILE=FILE PYROCLAST_IQ_REF=OUT_DIR cargo test --release iq::tests::real_files -- --ignored --nocapture

Needs the package `gguf`, a version that knows the file's types.
"""
import os
import sys

import numpy as np
from gguf import GGUFReader, quants
from gguf.constants import GGML_QUANT_SIZES


def main():
    out, rest = sys.argv[1], sys.argv[2:]
    files, wants = rest[:rest.index("--")], rest[rest.index("--") + 1:]
    os.makedirs(out, exist_ok=True)
    tensors = {}
    for f in files:
        for t in GGUFReader(f).tensors:
            tensors[t.name] = t
    for w in wants:
        name, first = w.rsplit(":", 1)
        t, first = tensors[name], int(first)
        per, size = GGML_QUANT_SIZES[t.tensor_type]
        raw = np.asarray(t.data).reshape(-1).view(np.uint8)
        blocks = min(4096 * 256 // per, len(raw) // size - first)
        v = quants.dequantize(raw[first * size:(first + blocks) * size].reshape(blocks, size), t.tensor_type).astype(np.float32).reshape(-1)
        v.tofile(os.path.join(out, f"{name}.{first}.f32"))
        rms = float(np.sqrt(np.mean(v.astype(np.float64) ** 2)))
        print(f"{name:34} type {int(t.tensor_type):2} {t.tensor_type.name:8} blocks {first}..{first + blocks}: {v.size} weights, rms {rms:.6f}")


if __name__ == "__main__":
    main()
