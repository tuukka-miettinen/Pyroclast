# Linux hardware validation of upstream 374f1b9

AMD Ryzen 7 5700X (8 physical cores, AVX2), RX 7900 XTX (gfx1100,
24 GiB VRAM), 92 GiB RAM, Ubuntu 26.04.1, LLVM 21.1.8 and ROCm/HIP 7.1.
All model-independent GPU commands used their default arguments with
the inference server stopped. The real-words test used the pinned
NemoChonk MXFP4_MOE model from the Linux download manifest.

See [Linux validation](../../../LINUX.md#december-21-upstream-merge-validation) for
the end-to-end NemoChonk run, context settings and benchmark evidence.
