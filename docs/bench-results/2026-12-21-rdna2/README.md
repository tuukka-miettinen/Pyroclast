# RDNA 2 code, run on an RX 7900 XTX, 2026-12-21

**No RDNA 2 card was used.** RDNA 2 (RX 6000) has no matrix units; `mmuls` in `kernels/prelude.h` does their work with ordinary
instructions. The test build `--features as-rdna2` makes an RDNA 3 card run that code. PC: RX 7900 XTX 24 GB (power limit lowered),
Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.

## Speed

`pyroclast bench`, tokens per second. 8,000 tokens in, 256 out: median of two rounds. 32,000 in, 200 out: one round.
"16 GB": limited to the memory of such a card with `--card 16`.

| | | Matrix units | RDNA 2 code | RDNA 2 code, 16 GB |
| --- | --- | ---: | ---: | ---: |
| NemoChonk | reading, 8K | 4,009 | 2,444 | |
| | reading, 32K | 3,774 | 2,410 | 2,418 |
| | writing after 32K | 177 | 180 | 150 |
| Qwen4, 4-bit | reading, 8K | 6,914 | 3,533 | |
| | reading, 32K | 6,892 | 3,577 | 3,583 |
| | writing after 32K | 283 | 287 | 248 |

Writing does not use the matrix units. **A real RX 6000 will be slower than this:** it has fewer or slower compute units and at most about half the
memory bandwidth.

## Checks

- `probe`: data order as assumed; the smallest f16 numbers are not cut to 0. The engine checks the data order again at every start.
- `check --at 3000 --n 12`: same best token 12 of 12, mean KL 4.6e-5 (NemoChonk) and 2e-6 (Qwen4 4-bit).
- `same --at 5000 --n 120` (NemoChonk): guessing ahead changes nothing, at temperatures 0, 0.7 and 1.
- `tools/server_test.py` with `--card 16`: all 38 checks pass with NemoChonk and with Qwen4 4-bit, pictures included.
- The code for `gfx1030`, `gfx1031` and `gfx1032` compiles. For `gfx1100`, `gfx1103` and `gfx1201` every instruction is the same as before.

## Wanted

Somebody with an RX 6000: `pyroclast probe` (needs no model), then `pyroclast check` and `pyroclast bench`.

## Again on 22 December, with version 0.2.0 and Muse Glimmer

After `main` was merged into this branch, the same RX 7900 XTX ran the RDNA 2 code (`--features as-rdna2`) with all three models:

| | `check --at 60,3000 --n 12`, at 3,000 tokens | `same --at 3000 --n 120`, three temperatures |
| --- | --- | --- |
| NemoChonk | same best token 12 of 12, mean KL 0.000079 | 120 of 120 identical |
| Qwen4, 4-bit | same best token 12 of 12, mean KL 0.0013 | 120 of 120 identical |
| Muse Glimmer | same best token 12 of 12, mean KL below 0.000001 | 120 of 120 identical |

`probe`, the unit tests and `server_test.py` with NemoChonk and Qwen4 pass. That script does not know Muse Glimmer; a chat, a tool call and a JSON answer were
right with it. The kernels build for `gfx1030`, `gfx1031` and `gfx1032`, and those for `gfx1100` have the same instructions as on `main`.
Muse Glimmer now also checks the replacement of the matrix units when it starts.

**Muse Glimmer writes slowly with this code:** 65 to 83 tok/s with guesses and 18 without, on the RX 7900 XTX. It also needs a card with 24 GB, which in this generation
only the Radeon PRO W6800 has. Still nothing here has run on a real RX 6000.
