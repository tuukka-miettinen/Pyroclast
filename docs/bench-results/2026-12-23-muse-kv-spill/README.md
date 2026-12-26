# Muse Glimmer KV spill at 262K tokens

Measured on Windows 11 with an RX 7900 XTX, a Ryzen 9 9950X3D, 24 GB of VRAM and 96 GB of RAM, using Muse Glimmer 1.5 30B INT4 (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) with its draft model.

## Reading and writing speed

`bench --ctx 264192 --pp 262144 --tg 256 --rounds 1 --chunk 1024`, one run each. The 264,192-token context leaves room for the 262,144-token prompt and the 256 written tokens:

| Case | VRAM in all | Reading | Writing |
| --- | ---: | ---: | ---: |
| Spill off | 19.56 GiB | 582 tok/s (450.083 s) | 197.5 tok/s |
| Spill on (`--kv-spill 3 --kv-window 8`) | 17.13 GiB | 599 tok/s (437.778 s) | 128.2 tok/s |
| Spill on, automatic window (64 blocks) | 19.54 GiB | 599 tok/s (437.966 s) | 199.9 tok/s |

Streaming reduced VRAM at startup by 2.43 GiB with the explicit 8-block window. Reading stayed close to resident speed; single runs varied in both directions. During writing, each spilled full-context layer is copied once per pass into the two VRAM staging buffers and reused by all token rows, instead of being read over PCIe by each row; the first layer of the next pass is prefetched during the last layer and sampling of the current pass. With the 8-block window writing is 1.5 times slower than without spill (197.5 to 128.2 tok/s), against 6.5 tok/s with the earlier direct-read path. The automatic window chose 64 blocks at this context and wrote 199.9 tok/s, close to non-spill speed, using 19.54 GiB of VRAM. The 3 GiB spill holds 59 blocks of 52 MiB; with the 8-block window that covers 274,432 tokens.

## Correctness

`check --ctx 262144 --at 256000 --n 12 --kv-spill 3 --kv-window 8 --chunk 1024` passed at position 256,000: mean KL 0.000000, worst KL 0.000000, same best token 12/12, identical tokens per pass for 2 through 16, and identical branched guesses. Output is in [check.txt](check.txt).

`spill-test` passed for Muse as well as NemoChonk and all four Qwen4 formats.

## Other checks

- `cargo test --release`: 88 passed, 5 ignored.
- `same --ctx 262144 --kv-spill 4 --kv-window 2 --at 9000 --n 150`: 150/150 identical at temperatures 0, 0.7 and 1, with and without guesses.
- `PYROCLAST_SPILL_SUMS=1 check --ctx 32768 --at 20000 --n 4 --kv-spill 1 --kv-window 2 --chunk 1024`: mean/worst KL 0.000000, identical tokens per pass and branched guesses, with several spilled blocks verified after decode staging.
- `check --ctx 40960 --at 36000 --n 4 --kv-spill 1 --chunk 1024`: automatic window chose 8 blocks, spilled 2 blocks, and stayed identical to the last bit.
- `tools/server_test.py` against a server with `--ctx 262144 --kv-spill 4 --kv-window 2`: 39 of 40 checks pass. The only failure is the known `context grows while writing` check of the Muse INT4 files documented in `2026-12-22-muse-int4`; its picture checks use the temporary-VRAM branch.
- Picture window branch: `logits --picture docs/img/live-settings.png --from 1070` with `--kv-spill 1 --kv-window 16` matches the non-streamed decode and prefill logits bit-for-bit.
- `--features as-rdna2`: `spill-test`, `check` at 9000, `same` 150/150 at three temperatures, and `server_test.py` 39/40 with the same known failure.
- `--features as-rdna4`: `spill-test` and `check` at 9000 pass; streamed and non-streamed logits are bit-identical within that build. Against the normal build, logits differ by mean KL 4.9e-6 (known RDNA 4 emulation difference, identical with and without spill).
- `--features as-linux`: `spill-test`, `check` at 9000 and `same` 150/150 at three temperatures pass.
- `llvm-readelf --notes`: `a_flash_s` and `p_attn_s` have `.vgpr_spill_count: 0` on gfx1030, gfx1100 and gfx1200; existing Muse kernels have the same gfx1100 disassembly as main.

## Not tried

- RDNA 2, RDNA 4 and Linux on real hardware; only the test builds ran on this RX 7900 XTX.
- The Unbound Q4_K_M Muse file.
