# Starting on a PC where Windows allows less page-locked RAM, 2026-12-20

Reported by 1RAFAL in pull request #2 (RX 7900 XTX, 64 GB RAM): with the draft head, loading stopped with
`page-locking RAM: HIP hipHostRegister: invalid argument (1)`.

**Cause.** One program may page-lock only so much RAM: exactly 76.0 GiB on the test PC (96 GB), about 46.5 GiB on the
reporter's. It does not depend on how much RAM is free or on other programs. Pyroclast wanted about 47.6 GiB.

**Reproduced** on the test PC: `less-page-locking.patch` uses up a part of the limit at the start, by registering the same 1 GiB
again and again, so every later refusal is a real one. With `TEST_BALLAST=29.5` (46.5 GiB left) both `main` (a7445c2) and
`rdna3-rdna4` (e3e6a8b) stop with the same message; with `--draft off` both start.

**Fix.** What the GPU reads directly is page-locked first, then as many experts as Windows allows. The rest are copied through a
32 MiB page-locked ring. At 46.5 GiB those are the draft head's 512 experts. The picture reader does the same. The embedding table
stays in RAM, so no expert loses its place in VRAM.

PC: RX 7900 XTX 24 GB, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. `pyroclast bench --pp 16000 --tg 250 --rounds 3`,
source code as text, temperature 0, draft head on. Ranges over all rounds; single runs of about 10 s, a smoke check.

| | limit | experts in VRAM | reading, tok/s | writing, tok/s |
| --- | ---: | ---: | ---: | ---: |
| before (4 runs) | 76 GiB | 4,839 | 3,571-3,720 | 157.7-177.4 |
| fix (4 runs) | 76 GiB | 4,839 | 3,560-3,711 | 155.5-175.4 |
| before | 46.5 GiB | does not start | | |
| fix (2 runs) | 47 GiB | 4,839 | 3,576-3,594 | 156.3-166.4 |
| pull request #2 on this branch (2 runs) | 47 GiB | 4,583 | 3,574-3,637 | 155.4-171.0 |
| pull request #2 on this branch | 46.5 GiB | does not start | | |
| fix (1 run) | 30 GiB | 4,839 | 2,962-3,051 | 157.7-164.7 |

The card slowed by about 3% during the first eight runs, for both versions alike; on the same text in the same phase they do not
differ. The 256 experts more than in the pull request's version make no measurable difference in this test.

Checks: raw logits (151 positions, both paths) bit-identical to the version before, at 76 and at 46.5 GiB; `server_test.py` all
passed at both, pictures included; `same --at 5000` 200/200 at temperatures 0, 0.7 and 1 at both. Not tested: a PC that really has 64 GB.