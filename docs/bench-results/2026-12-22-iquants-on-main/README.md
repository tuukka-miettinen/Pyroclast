# Qwen4 files with experts in i-quants, and a faster table on the SSD outside Windows

Two things, measured on one PC by [D4rkTT](https://github.com/D4rkTT). Later results from Windows are [on a page of their own](../2026-12-22-iquants-windows/README.md).

- **Qwen4 files with experts in i-quants** (GSQ-RCO) load and run. All checks pass with two such files.
- **The word table for the layers is read faster from the SSD on Linux.** The first prompt after the start takes 23 to 31% less time with
  4,096 tokens and 8 to 10% less with 40,000, later prompts 2 to 7% less. Writing is as fast as before. The Windows reader is as it was.

> [!IMPORTANT]
> **One PC, one drive, Linux only.** AMD Radeon RX 7900 XTX (24 GB), AMD Ryzen 9 7950X3D, 32 GB of RAM (30.5 GiB usable), Ubuntu 26.04 with
> Linux 7.0, ROCm 10.1, models on a Crucial T500 1 TB formatted with NTFS. Nothing here was run on Windows (the code was only type-checked for
> it), on another card or on another drive. The RDNA 2 and RDNA 4 kernels for these files were compiled; the RDNA 4 ones were run on the
> RX 7900 XTX with `--features as-rdna4`, the RDNA 2 ones never.

Settings: defaults everywhere (16 threads, AVX-512, prompts in chunks of 16,384 tokens, 4 GiB of graphics memory reserved), no power limit,
nothing else running on the card. Each command line is the first line of its file in `raw`.

The measurements were made just before versions 0.2.2 and 0.3.0 came out. What was run again on each is at the end: [after 0.2.2](#after-022),
[after 0.3.0](#after-030), where prompts are faster, and [after 0.4.0](#after-040), a short round without a benchmark.

## The files

| | GSQ-RCO IQ3_XXS | Dark-Frost RCO IQ3_XXS | Dark-Frost NVFP4 (for comparison) |
| --- | --- | --- | --- |
| Experts | i-quants | i-quants | NVFP4 |
| Word table for the layers | IQ4_NL, 10.7 GiB, 72 bytes a row | BF16, 38.1 GiB, 256 bytes a row | FP8, 19.1 GiB, 128 bytes a row |
| Where the table was in these runs | on the SSD (`--table disk`), and in RAM (`--table ram`) to compare | on the SSD, chosen by the program: it is larger than the RAM | on the SSD (`--table disk`) |
| Experts in graphics memory | 10,240 of 10,240 | 10,240 of 10,240 | 9,877 of 10,240 |
| Longest chat the start names | 524,288 tokens | 524,288 tokens | 524,288 tokens |

The experts of a file with i-quants are IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another type in every block. In memory every expert takes
the same 3.625 bits per weight, whatever its type was, and nothing is rounded except the experts of the draft head (4 bits in the file). The
large projections are Q4_K, Q5_K, Q6_K or IQ4_XS, the words are in 16 bits.

With the table of the first file in RAM (`--table ram`) the PC is short of RAM: 2,944 experts then live in graphics memory only, and the start
names 507,904 tokens. The table of the second file is larger than the PC's RAM, so it can only stay on the SSD.

## Checks

| Check | Result | File in `raw` |
| --- | --- | --- |
| `cargo test --release` | 79 pass; 5 that need model files or measure speed are left out | `unit-tests.txt` |
| Type check for Windows (`cargo check --target x86_64-pc-windows-msvc`) | no errors, no warnings | `windows-check.txt` |
| The readers against gguf-py (`iq::tests::real_files`) | 20 tensors of all ten types, 1,048,576 weights each: none differs | `readers.txt` |
| `iq-test`: the kernels against `iq.rs` | passes | `kernel-tests.txt` |
| `kv-test`, `nv-test` | pass | `kernel-tests.txt` |
| `table-test` with the GSQ file | same bits as with the table in memory | `kernel-tests.txt` |
| `share-test --card 12` with the GSQ file | same bits from RAM and from graphics memory | `kernel-tests.txt` |
| `logits` with `--table ram` and `--table disk`, GSQ file | the same bytes, when writing and when reading a prompt | `logits-md5.txt` |
| `check`: GSQ (`--table disk`), Dark-Frost, NVFP4 (`--table disk`) | passes; 2, 3 and 4 tokens per pass identical to the last bit at all seven positions | `check-*.txt` |
| `same --at 5000`: all three files, reader before and after | 200 of 200 tokens identical at all three temperatures, and the same texts before and after | `same-*.txt` |
| `tools/server_test.py` with the Dark-Frost file | all 40 checks pass | `server-test-dark.txt` |
| `--features as-rdna4` | `iq-test` passes; logits of 60 positions are the same bytes as the normal build's (GSQ with the table in RAM and on the SSD, Dark-Frost) | `as-rdna4.txt` |
| Kernels of all 13 chips against `main` | see below | `kernels-main-and-this.txt` |

In `check` the two paths chose the same best token 12 times of 12, except once 11 of 12 with the GSQ file (position 60) and once with the NVFP4
file (position 1). The largest mean KL was 0.005 for GSQ, 0.003 for Dark-Frost and 0.013 for NVFP4.

**The kernels of the other files are the same.** Of the 10,291 kernels that `main` builds for its 13 chips, 9,985 are identical instruction for
instruction. The other 306 differ in one number each: the distance to their table of constants, which moved because the files grew
(`d_ple_rows`, `p_ple_rows` and their `_q8` and `_bf16` twins in all 39 Qwen4 files; `p_flash*`, `p_int8` and `p_int8_list` in the nine RDNA 2
files). None differs otherwise and none is gone. New are nine kernels per Qwen4 file (`d_mulk_2048_t1` to `t4`, `d_mulk_4096_t1` to `t4`, `p_mul_k`:
K-quants as large projections) and the 13 files `qwen4i-*.co`. `raw/kernels-compare.py` is the program that compared them.

### The standard benchmark

`python tools/bench.py` with the Dark-Frost file, the table on the SSD: [the run](standard-dark-frost/2026-12-22-pyroclast-xtx-182309/README.md).

| Case | Prompt tokens | Reads (median) | Writes (median) |
| --- | ---: | ---: | ---: |
| short | 54 | 214 tok/s | 236 tok/s |
| prompt-4k | 5,552 | 6,184 tok/s | 225 tok/s |
| prompt-16k | 22,197 | 6,059 tok/s | 223 tok/s |

10 of its 12 sanity checks pass. The two that fail (I2 and R4) ask for one JSON value, and both answers are JSON inside a code fence, which the
checks do not accept. [Another file of this finetune](../2026-12-22-nvfp4-kv-on-main/README.md) did the same.

## The table on the SSD

`src/rows.rs` reads the rows of a table that stays on the SSD. Outside Windows it used 64 threads that took the rows of a request in sorted
order and read each row with one read. Four changes, each measured alone on the drive with `rows::tests::drive` (rows per second, without the
engine):

| | 4-bit table, 65,536 rows | 262,144 rows | bf16 table, 65,536 rows | 262,144 rows |
| --- | ---: | ---: | ---: | ---: |
| As it was | 312,000 | 138,000 | 299,000 | 253,000 |
| A row across two pages is two reads of one page | 335,000 | 142,000 | 415,000 | 307,000 |
| The threads take the sorted rows in long strides | 495,000 | 495,000 | 470,000 | 469,000 |
| 128 threads | 643,000 | 646,000 | 613,000 | 613,000 |

- **Two reads.** One read of two pages slows the drive's other answers down. In the bf16 table one row of 16 lies across two pages, in
  the 4-bit table one of 64, so the bf16 table gains more.
- **Strides.** The rows of a request are sorted. If the threads take neighbours from that list, the drive is asked for rows that lie side by side
  at the same time, and answers far fewer of them. Job `k` of `n` is now row `k * 4099 % n` of the list (65,537 if `n` is a multiple of 4,099).
- **128 threads**, each with one read in flight.

A drive that rests gets slow, so there is a fourth change:

| 65,536 rows after 4 s of rest | 4-bit table | bf16 table | FP8 table |
| --- | ---: | ---: | ---: |
| As it was | 161,000 to 165,000 | 112,000 | not measured |
| With the three changes above | 416,000 to 419,000 | 258,000 to 267,000 | 341,000 to 365,000 |
| And one row read every second | 613,000 to 637,000 | 590,000 to 607,000 | 609,000 to 626,000 |

- **The drive is kept awake** by a thread that reads one row a second, and one every 0.5 ms while an answer is written (for 50 ms after a token
  asked for its rows). At the start, right after the speed of the drive is measured, 65,536 rows are read in the background while the model
  loads: the first reads after a rest are slow, and this way they are not the first prompt's.

The 16 rows of a token, asked for every 7 ms (the time of a pass with all experts on the card), took 0.23 ms before and take 0.19 to 0.23 ms
now. With 15 ms between them they take 0.30 to 0.34 ms without the row every 0.5 ms and 0.19 to 0.23 ms with it. That is little against a pass
of 7 ms, and writing did not get faster (below).

All of this is in `raw/reader-step-by-step` (the changes one by one) and `raw/drive.txt` (the final reader, three tables).

### What it does for the engine

`bench` with the table on the SSD (`--table disk`), seconds for a prompt. Two starts each, with the reader as it was (`was`) and as it is
(`now`); the engine and the kernels are the same in both.

| | Table in RAM | SSD, was | SSD, now |
| --- | ---: | ---: | ---: |
| **GSQ**, first prompt of 4,096 tokens | 0.66 | 0.94 | 0.72 to 0.73 |
| the next two | 0.67 | 0.74 to 0.76 | 0.70 to 0.72 |
| 40,000 tokens, first | 6.52 | 7.34 | 6.69 to 6.76 |
| 40,000 tokens, second | 6.54 | 6.77 to 6.78 | 6.59 to 6.66 |
| **Dark-Frost**, first prompt of 4,096 tokens | does not fit | 1.06 | 0.73 |
| the next two | | 0.76 to 0.78 | 0.71 to 0.72 |
| 40,000 tokens, first | | 7.44 | 6.70 to 6.73 |
| 40,000 tokens, second | | 6.98 to 6.99 | 6.60 to 6.63 |
| **NVFP4**, first prompt of 4,096 tokens | not measured | 0.98 to 1.00 | 0.71 |
| the next two | | 0.73 to 0.74 | 0.69 to 0.70 |
| 40,000 tokens, first | | 7.12 to 7.13 | 6.54 to 6.55 |
| 40,000 tokens, second | | 6.68 to 6.69 | 6.42 to 6.43 |

Writing without guesses (`same --at 5000`, tokens per second):

| | Table in RAM | SSD, was | SSD, now |
| --- | ---: | ---: | ---: |
| GSQ | 136 to 137 | 133 | 133 |
| Dark-Frost | does not fit | 132 to 133 | 133 |
| NVFP4 | not measured | 126 to 127 | 125 to 127 |

With guesses the files with i-quants wrote 188 to 286 tokens per second in `same` and 222 to 317 in `bench`, the same before and after within 1%.
Between 67 and 95% of the guesses were right in `bench`.

## After 0.2.2

Everything above was measured with these changes on `main` as it was just before version 0.2.2 (the start lines say 0.2.0). Version 0.2.2 then
changed how a folder given to `--model` is searched and no kernel. With the changes moved onto 0.2.2, these were run again (`raw/after-0.2.2`):

| Check | Result |
| --- | --- |
| `cargo test --release` | 80 pass (one more test came with 0.2.2), the same 5 are left out |
| Type check for Windows | no errors, no warnings |
| `iq-test`, `table-test` with the GSQ file | pass, same bits |
| `logits` with `--table ram` and `--table disk`, GSQ file | the same bytes, and the same as before 0.2.2 |
| `check`: GSQ (`--table disk`), Dark-Frost | passes, with the same numbers at all seven positions |
| `same --at 5000`: all three files | 200 of 200 identical at all three temperatures, the same texts as before |
| `bench`, 4,096 tokens, GSQ and Dark-Frost | 0.72 to 0.73 s for the first prompt, 0.70 to 0.72 s for the next two, as before |
| `tools/server_test.py` with the Dark-Frost file | all 40 checks pass |
| Kernels against the build that was measured | all 13,180 kernels of the 91 files are the same instructions |

Not run again: the comparison with gguf-py, `--features as-rdna4`, the drive alone, the prompts of 40,000 tokens, `check` with the NVFP4 file and
the standard benchmark.

## After 0.3.0

Version 0.3.0 made prompts faster and changed the kernels that read them: the groups of `p_expert1`, `p_expert2`, `p_shared1` and `p_router` go the
other way, and those of `p_mul` go along the weight rows where that shares more (`hip::tiles`). Merging it took two changes of the code for these
files: `iq-test` launches the expert kernels in the new shape, and `p_mul_k` (a large projection in a K format, for prompts) takes its groups
the way `p_mul` does. Both shapes give the same logits, and the new one is about 1% faster (GSQ file, table in RAM, two starts each: 40,000 tokens in
6.05 to 6.08 s against 6.12 to 6.13 s, 4,096 tokens in 0.64 to 0.65 s against 0.65 to 0.66 s): `raw/after-0.3.0/shape-*.txt`.

Everything was run again on the merged code (`raw/after-0.3.0`):

| Check | Result |
| --- | --- |
| `cargo test --release` | 80 pass, the same 5 are left out |
| Type check for Windows | no errors, no warnings |
| `iq-test` (now with both shapes of `p_mul_k`), `kv-test`, `nv-test`, `search-test`, `table-test`, `share-test --card 12` | pass |
| `logits` with `--table ram` and `--table disk`, GSQ file | the same bytes, and the same as before 0.3.0 |
| `check`: GSQ (`--table disk`), Dark-Frost, NVFP4 (`--table disk`) | passes; 2, 3 and 4 tokens per pass identical to the last bit at all seven positions |
| `same --at 5000`: all three files, GSQ also with the table in RAM | 200 of 200 identical at all three temperatures, the same texts as before |
| `tools/server_test.py` with the Dark-Frost file | all 40 checks pass |
| Kernels of all 13 chips against `main` 0.3.0 | 10,335 of 10,668 are the same instructions, 333 differ in the distance to their constants only (those named above, and `p_find`, `p_find4`, `p_find8` in the nine RDNA 2 files), none otherwise |
| Registers (`llvm-readelf --notes`, all 13 chips) | no kernel of these files that `main` does not have keeps a value in memory; `d_enter_moe` and `p_gdn_scan` do, with the same numbers as in `main`'s own files |
| `--features as-rdna4` | `iq-test` and `search-test` pass; logits: see below |

The RDNA 4 code on this card gives the same logits as the normal build, byte for byte, with `PYROCLAST_PROMPT_GDN=fp32 PYROCLAST_PROMPT_ATTN=fp32`
(GSQ with the table in RAM and on the SSD, Dark-Frost). With default settings it does not, which the changelog of 0.3.0 names as known since 0.2.2.
So with these files the difference comes from the fast prompt kernels of the linear attention or of the attention; which of the two was not tried.

`bench` on 0.3.0, seconds for a prompt, two starts each:

| | GSQ, table in RAM | GSQ, SSD | Dark-Frost, SSD | NVFP4, SSD |
| --- | ---: | ---: | ---: | ---: |
| First prompt of 4,096 tokens | 0.64 | 0.70 | 0.70 | 0.70 |
| The next two | 0.65 | 0.68 to 0.69 | 0.69 to 0.70 | 0.67 |
| 40,000 tokens, first | 6.05 to 6.07 | 6.22 to 6.23 | 6.24 | 6.10 to 6.11 |
| 40,000 tokens, second | 6.07 to 6.08 | 6.12 to 6.13 | 6.13 | 5.99 to 6.00 |

That is 6,400 to 6,500 tokens per second for 40,000 tokens with the table on the SSD (6,600 in RAM), where the same files read 5,900 to 6,100 before
0.3.0. Writing is unchanged: 133 tokens per second without guesses with the table on the SSD, 135 to 136 in RAM, 188 to 285 with guesses in `same`.
The reader as it was before this pull request was not measured again on 0.3.0.

The standard benchmark with the Dark-Frost file ([run](raw/after-0.3.0/standard-dark-frost/2026-12-22-pyroclast-xtx-193802/README.md)): 5,553
tokens are read at 6,451 tokens per second (median) and 22,198 at 6,411, with 226 and 218 written after them. The same two sanity checks fail for
the same reason.

## After 0.4.0

Version 0.4.0 brought Qwen4 in 3 bits (`UD-Q3_K_XL`): experts whose gate and up are IQ3_S, IQ4_XS or Q4_K, kernels of their own (`qwen4k3`).
It touches the same places as the files with i-quants, so merging it took three decisions:

- **IQ4_XS is read once.** `kq.rs` is the one of 0.4.0. It keeps the scale of 32 weights as a number from -32 to 31, where this branch kept 0 to
  63 and took off the 32 in the kernel. The kernels for a large projection in IQ4_XS (`p_mul_k`, `d_mulk_*`) now use `kq_codes<14>` and
  `kq_scale<14>` of 0.4.0 in place of a lookup of their own. The numbers are the same: the logits below did not change by a byte.
- **A 3-bit file and a file with i-quants are told apart by an expert's second matrix.** Both can have IQ3_S for gate and up in block 0. In a
  3-bit file down is always Q4_K, in a file with i-quants it is an i-quant too (`Model::iquants`, and `Model::three` is false for such a file).
- **Both sets of kernels are built**: `qwen4k3` for 3-bit files and `qwen4i` for files with i-quants, eight code objects per chip.

This time only a short round was run on the merged code, no benchmark (`raw/after-0.4.0`):

| Check | Result |
| --- | --- |
| `cargo test --release` | 80 pass, the same 5 are left out |
| Type check for Windows | no errors, no warnings |
| `iq-test`, `kq-test` (4-bit and 3-bit kinds), `nv-test`, `table-test` | pass |
| `logits` with `--table ram` and `--table disk`, GSQ file | the same bytes, and the same as before 0.3.0 and 0.4.0 |
| `check`: Dark-Frost, NVFP4 (`--table disk`) | passes |
| Kernels of all 13 chips against `main` 0.4.0, `qwen4k3` included | 12,762 of 13,206 are the same instructions, 444 differ in the distance to their constants only, none otherwise |
| Registers (`llvm-readelf --notes`, all 13 chips) | as after 0.3.0: no kernel that only these files have keeps a value in memory |
| `tools/server_test.py` with the NVFP4 file, `--kv int8`, a draft model and the picture reader | 38 of 40, see below |

The two checks of the server test that fail are about the file, not about the engine. `models` wants a name that begins with "Qwen4", and this
file is called `Dark-Frost-35B-NVFP4-Q8dense`. "Four requests at once" wants `token-2-74` back and this finetune writes `TOKEN-2-74`: it does so
alone as well as with the three others, with 8-bit and with 16-bit keys and values, and no answer is mixed up (`four-requests.txt`).

Not run again on 0.4.0: `same`, `bench`, the standard benchmark, `kv-test`, `search-test`, `share-test` and the build with `--features as-rdna4`.
**No `UD-Q3_K_XL` file was on this PC.** That the merge leaves 3-bit files alone rests on `kq-test`, on the unit tests and on the kernels of
`qwen4k3`, which are the instructions of `main`; no 3-bit file was loaded.

## What remains

- **Writing is as fast as before**, 2 to 3% slower than with the table in RAM. The rows of a token come in 0.2 ms. The rest comes from the rule
  that no kernel waits for a drive: the processor waits for the rows before it launches the pass, and single tokens are not queued ahead.
- **A prompt still takes 1 to 10% longer than with the table in RAM** (GSQ file: 0.70 to 0.73 s against 0.66 to 0.67 for 4,096 tokens, 6.59 to
  6.76 s against 6.52 to 6.54 for 40,000; on 0.3.0 0.68 to 0.70 s against 0.64 to 0.65, and 6.12 to 6.23 s against 6.05 to 6.08).
- **The numbers of the drive are those of one drive.** The strides, the two reads, the 128 threads and the pauses were chosen by measuring a
  Crucial T500 under Linux with NTFS. `PYROCLAST_TABLE=FILE cargo test --release rows::tests::drive -- --ignored --nocapture` says what another
  drive does.
- **Windows:** its reader (8 threads with 64 reads in flight each) was not changed and nothing here was run there.
- **Small cards:** every run here had all or nearly all experts in graphics memory. `share-test --card 12` checks the kernels that read
  i-quant experts from RAM, but no chat was run that way.

## Files

- `raw/unit-tests.txt`, `raw/windows-check.txt`, `raw/readers.txt`, `raw/kernel-tests.txt`, `raw/as-rdna4.txt`: the checks
- `raw/kernels-main-and-this.txt`, `raw/kernels-compare.py`: the kernels of all chips against `main`
- `raw/logits-md5.txt`, `raw/ids6000.txt`: the logits from token 5,900 on with the table in RAM and on the SSD, and the 6,000 tokens they were made with
- `raw/check-*.txt`, `raw/same-*-was.txt`, `raw/same-*-now.txt`, `raw/same-gsq-ram.txt`: `check` and `same`
- `raw/bench-*-was.txt`, `raw/bench-*-now.txt`, `raw/bench-gsq-ram.txt`: `bench`, two starts each
- `raw/drive.txt`, `raw/reader-step-by-step/`: the drive alone
- `raw/server-test-dark.txt`, `raw/bench-py.txt`, `standard-dark-frost/`: the server test and the standard benchmark
- `raw/after-0.2.2/`: what was run again on version 0.2.2
- `raw/after-0.3.0/`: everything again on version 0.3.0, the two shapes of `p_mul_k`, and the registers
- `raw/after-0.4.0/`: the short round on version 0.4.0
