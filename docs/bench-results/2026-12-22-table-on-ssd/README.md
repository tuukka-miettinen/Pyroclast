# Qwen4 with 32 GB of RAM

Qwen4 35B-A3B (4-bit) normally needs 34 GiB of RAM. A PC with **32 GB of RAM, an SSD and a card with 12 GB or more** is enough too, with the
same answers. Asked for in [issue #29](https://github.com/AlienTekOrigin/Pyroclast/issues/29).

<picture>
<source media="(prefers-color-scheme: dark)" srcset="../../img/small-how-dark.svg">
<img src="../../img/small-how-light.svg" width="880" alt="The word table stays on the SSD, most experts are in RAM, the busiest ones and everything else on the graphics card.">
</picture>

## What to expect

| Card | Longest chat | Reads | Writes |
| --- | ---: | ---: | ---: |
| 20 GB | 336,000 tokens | about 6,700 tok/s | 210 tok/s |
| 16 GB | 152,000 tokens | about 6,700 tok/s | 186 tok/s |
| 12 GB | 74,000 tokens | about 5,800 tok/s | 148 tok/s |

8 GB cards are too small. The 8-bit file needs a card with 24 GB, or version 0.5.3, which can [leave experts on the SSD](../2026-12-23-experts-on-ssd/README.md).

> [!IMPORTANT]
> **These PCs are imitated**, by limiting a PC with an RX 7900 XTX. A real smaller card is slower. If you have such a PC,
> [please tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/29).

## Writing got faster

<picture>
<source media="(prefers-color-scheme: dark)" srcset="../../img/small-cards-dark.svg">
<img src="../../img/small-cards-light.svg" width="880" alt="Writing speed with 32 GB of RAM, now and before. The numbers are in the details below.">
</picture>

A small card holds only some of the experts, and used to wait while the processor calculated the others. Two things changed:

- **The right experts are on the card more often.** They move in several batches at once, so the card follows the topic of the chat sooner.
- **The card helps out.** It reads some of the missing experts straight from RAM and calculates them itself, instead of waiting.

Both start by themselves when few experts fit on the card. With a cache warmed up by the same chats, the gain is smaller: 23% with 12 GB, 11% with 16, 3% with 20.

## Against Avalon

12 GB of graphics memory, 32 GB of RAM, same file, same six requests:

<picture>
<source media="(prefers-color-scheme: dark)" srcset="../../img/small-avalon-dark.svg">
<img src="../../img/small-avalon-light.svg" width="880" alt="12 GB card, 32 GB of RAM: Pyroclast against Avalon. All numbers are in the details below.">
</picture>

Avalon has room for longer chats here: 131,072 tokens, where Pyroclast offered 65,536. It stores the chat in 8 and 4 bits, Pyroclast in 16.

## Good to know

- **Leave Windows' page file on automatic.** Windows sets aside about 30 GiB for Pyroclast, though the page file is hardly used.
- **Use an SSD**, best an NVMe one. On a hard disk Pyroclast does not try.
- **Close big programs first.** Every free GiB of RAM makes the longest chat longer.

## Details

<details>
<summary><b>How the measurements were made</b></summary>

RX 7900 XTX, Ryzen 9 9950X3D with `--threads 8 --simd avx2`, WD SN850X (PCIe 4.0), Windows 11, ROCm 10.2, Qwen4 UD-Q4_K_XL. `--card` limits the graphics memory. When Windows and
other programs take 7 GiB, 25 are left, and Pyroclast leaves 2 of those alone: `--ram 23`.

- **Writing, now and before:** `tune`, four chats of up to 350 tokens each, temperature 0.7 ([chats.txt](chats.txt)). "Before" is commit babc615 of the same day.
- **Reading and longest chat:** `bench --pp 8000 --tg 256 --rounds 2` with source code ([bench-23.txt](bench-23.txt)). Its writing speeds are from before the changes above.

| | 12 GB | 16 GB | 20 GB |
| --- | ---: | ---: | ---: |
| Fresh chats, before | 114.1 tok/s | 148.3 tok/s | 177.1 tok/s |
| Fresh chats, now | 148.0 tok/s | 186.3 tok/s | 209.8 tok/s |
| Warm cache, before | 125.4 tok/s | 173.5 tok/s | 200.2 tok/s |
| Warm cache, now | 154.2 tok/s | 193.3 tok/s | 205.5 tok/s |
| Experts found on the card, before | 70.0% | 80.7% | 89.5% |
| Experts found on the card, now | 82.9% | 90.3% | 94.5% |

</details>

<details>
<summary><b>All bench runs, also with more and less RAM</b></summary>

Both rounds given, writing speeds from before the changes above. "Does not start" before is measured for the 20 GB card; smaller ones have less room still.

| Card | Before | Longest chat | Reads | Writes |
| --- | --- | ---: | ---: | ---: |
| 20 GB | does not start | 335,872 | 6,523 / 6,893 | 281 / 239 |
| 16 GB | does not start | 151,552 | 6,599 / 6,877 | 213 / 138 |
| 12 GB | does not start | 73,728 | 5,523 / 5,994 | 145 / 107 |
| 8 GB, `--reserve 2` | does not start | does not start | | |
| 24 GB, 8-bit file | not tried | 36,864 | 5,725 / 6,326 | 150 / 122 |

With all 25 GiB (`--ram 25`), as if nothing were left alone. An earlier version of this page gave these numbers as those of a PC with 32 GB, which was too good:

| Card | Before | Longest chat | Reads | Writes |
| --- | --- | ---: | ---: | ---: |
| 20 GB | 16,384 tokens, reads 6,438 / 6,748, writes 216 / 160 | 421,888 | 6,443 / 6,834 | 284 / 218 |
| 16 GB | does not start | 241,664 | 6,548 / 6,899 | 219 / 150 |
| 12 GB | not tried | 143,360 | 6,517 / 6,792 | 173 / 107 |
| 8 GB, `--reserve 2` | not tried | 45,056 | 5,007 / 5,399 | 132 / 83 |
| 24 GB, 8-bit file | not tried | 106,496 | 6,360 / 6,591 | 168 / 122 |

A 16 GB card with `--ram 18` still starts, with 8,192 tokens of context: reads 4,401 / 4,803, writes 148 / 115.

With a **24 GB card and 32 GB of RAM** the 4-bit file ran well before, so nothing changes by itself. `--table disk` is a choice there. An earlier build of the same day, which read
the table at 510,000 instead of about 700,000 rows per second, gave:

| 24 GB card, `--ram 25` | Longest chat | Reads | Writes |
| --- | ---: | ---: | ---: |
| table in RAM | 122,880 | 7,189 / 7,267 | 284 / 238 |
| `--table disk` | 524,288 | 6,173 / 6,727 | 285 / 257 |

</details>

<details>
<summary><b>The comparison with Avalon</b></summary>

Official Avalon, unmodified (commit 9caf3ee2b, built with ROCm 10.2), on the same PC with the same draft head. Both got the same 8 cores and the same requests over HTTP: source code and a
question about it, 256 tokens of answer, temperature 0. Another program held the RAM, so that 25 to 26 GiB were free. All programs together used 11.9 (Pyroclast) and 12.1 GiB (Avalon) of
graphics memory.

| Prompt | Pyroclast reads | Avalon reads | First token | Pyroclast writes | Avalon writes |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,020 | 3,987 | 386 | 0.54 / 5.31 s | 125.4 | 95.4 |
| 7,476 | 6,100 | 3,569 | 1.28 / 2.18 s | 135.9 | 91.6 |
| 32,728 | 6,181 | 4,903 | 5.34 / 6.79 s | 130.6 | 99.4 |
| 2,373 | 4,326 | 1,400 | 0.58 / 2.04 s | 127.5 | 111.3 |
| 8,397 | 5,377 | 2,553 | 1.60 / 3.37 s | 132.0 | 91.7 |
| 30,650 | 6,171 | 4,237 | 5.02 / 7.43 s | 105.0 | 93.9 |
| average | | | | **126** | **97** |

- Avalon leaves the table on the drive too, but reads it through the Windows file cache, which is empty at first. That is why its first prompt is so slow.
- Avalon ran with `-ub 16384`, its advice for 12 GB, `--spec-draft-n-max 4` and `GGML_CUDA_MOE_PIN=0`. Without that last setting it was slower (writes 88 on average).
- Pyroclast ran with 12 GiB less taken away and `--ram 23.3` instead, which comes to nearly the same. With the full amount, Windows ran out of memory to promise: it counted the program that
  held the RAM as well as Pyroclast.

</details>

<details>
<summary><b>How the table stays on the SSD</b></summary>

Block 1 of Qwen4 looks up the last two and three tokens in a table of 160 million rows: 10.7 GiB in the 4-bit file, 20.3 GiB in the 8-bit one. A token needs 16 rows of 72 bytes (136 in 8 bits).

- The processor finds the rows of a token by the same sum as the graphics card did, and reads the 4 KiB pages they are in, up to 512 at once.
- A prompt: the reads begin with the chunk, while the card is at block 0, and those of the next chunk while the present one is read.
- Writing: the rows of guessed tokens are read while the draft head goes on guessing. Single tokens are no longer queued ahead of the card, because the processor has
  to know a token before it can fetch its rows.
- 128 MiB of rows read lately stay in RAM. Rows needed twice are read once: of the rows for 8,000 tokens of source code, 61% are different.

Reading random 4 KiB pages of the table: one at a time 12,000 per second, 64 threads with one each 490,000, 8 threads with 64 each 670,000 to 740,000 within Pyroclast. At the start Pyroclast
measures 4,096 reads. Below 2,000 per second, as on a hard disk, it leaves the table alone.

At first the same reads were 50 times slower for up to two seconds after the start. The reason was the file's header, which was read through the Windows file cache: as long as
the cache has something of a file, unbuffered reads of it wait for each other. So a program that reads the model file at the same time can slow Pyroclast down.

</details>

<details>
<summary><b>How the card shares the work</b></summary>

- With a 12 GB card, a layer took about 430 microseconds, and for 290 of them the card waited for the processor. An expert from RAM takes the processor 45 microseconds and the card, which reads it
  over PCIe, about 72. Both at once get through more than either alone.
- Each token gives the card some of its own missing experts, as many as it can finish before the processor is done. The other tokens of a pass play no part in that, because card and
  processor round differently, and guessing tokens must never change the text.
- Up to four batches of 16 experts are on their way between RAM and card at once, one step apart. The experts of the draft head stay on the card.
- It starts when less than 45% of the experts fit on the card, or less than 67% while RAM is short. `--belt 1` switches it off, `--belt 4` on.
- **Tried without success:** guessing the experts of the next layer (only 69% right), and compressing them (they would shrink by 3 to 5%).

</details>

<details>
<summary><b>How the answers were checked</b></summary>

- `table-test`: 4,096 made-up tokens looked up in RAM and on the SSD, the same bits with both files.
- `share-test`: 131,072 values calculated from RAM and from graphics memory, the same bits with both files.
- `same`: the same three texts of 200 tokens as before the changes, on the 12 GB setup and in the normal one, NemoChonk's too.
- `check`: 1, 2, 3 or 4 tokens per pass give the same result to the last bit on the 12 GB setup.
- The server test passes with `--card 12 --ram 23`: pictures, tools, JSON, long chats side by side.
- After the chats, every expert in RAM and on the card had the bytes of the file.
- The GPU code that was there before is the same, instruction by instruction.

</details>
