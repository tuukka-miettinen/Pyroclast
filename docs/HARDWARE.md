# Will it run on my PC?

[← Start page](../README.md)

[Graphics cards](#graphics-cards) · [Graphics memory](#how-much-graphics-memory) · [RAM and system](#ram-and-system) · [Processors](#processors)

Pyroclast was built on one PC with Windows and has been tested on [two with Linux](LINUX-PORT.md), [one with an RX 6800 XT](bench-results/2026-12-22-rx-6800-xt/README.md), [one with an RX 7900 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/29) and by the owners of the other cards marked ✅. The further yours is from these, the less certain it is to work.

## Graphics cards

| | Graphics card | Memory | Chip |
| --- | --- | --- | --- |
| ✅ | **RX 7900 XTX** | 24 GB | RDNA 3, `gfx1100` |
| ✅ | **RX 7900 XT**, with 4-bit Qwen4 | 20 GB | RDNA 3, `gfx1100` |
| ✅ | **RX 7800 XT**, with NemoChonk | 16 GB | RDNA 3, `gfx1101` |
| ✅ | **RX 9070 XT**, on Linux with NemoChonk and 3-bit Muse Glimmer | 16 GB | RDNA 4, `gfx1201` |
| ✅ | **RX 9060 XT**, with 3-bit Qwen4 and 3-bit Muse Glimmer | 16 GB | RDNA 4, `gfx1200` |
| ✅ | **RX 6800 XT**, with NemoChonk, 4-bit Qwen4 and 3-bit Muse Glimmer | 16 GB | RDNA 2, `gfx1030` |
| 🟡 | RX 7900 GRE | 16 GB | RDNA 3, `gfx1100` |
| 🟡 | Radeon PRO W7900, W7800 | 48, 32 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7700 XT, RX 7700, Radeon PRO W7700 | 12, 16, 16 GB | RDNA 3, `gfx1101` |
| 🟡 | RX 7600 XT, RX 7600 | 16, 8 GB ⚠️ | RDNA 3, `gfx1102` |
| 🧪 | RX 9070, RX 9070 GRE | 16 GB | RDNA 4, `gfx1201` |
| 🧪 | Radeon AI PRO R9700, R9600 | 32 GB | RDNA 4, `gfx1201` |
| 🧪 | RX 9060, RX 9050 | 8 GB ⚠️ | RDNA 4, `gfx1200` |
| 🧪 | Graphics inside Ryzen processors, such as Radeon 780M, 890M, 8060S | shared with the PC | RDNA 3 and 3.5, `gfx1103`, `gfx1150` to `gfx1153` |
| 🧪 | RX 6950 XT, RX 6900 XT, RX 6800, Radeon PRO W6800 | 16, 16, 16, 32 GB | RDNA 2, `gfx1030` |
| 🧪 | RX 6750 XT, RX 6700 XT, RX 6700 | 12, 12, 10 GB | RDNA 2, `gfx1031` |
| 🧪 | RX 6650 XT, RX 6600 XT, RX 6600 | 8 GB ⚠️ | RDNA 2, `gfx1032` |
| ❌ | RX 9050 with 4 GB, RX 6500 XT, RX 6400, RX 5000 and older, RDNA 2 inside processors, NVIDIA, Intel | | |

- ✅ **Tested.** Unless it says otherwise, the speeds on this page were measured on the RX 7900 XTX. On the RX 6800 XT its owner ran `probe`, `check` and
  `bench`, not the server or pictures; the same goes for the [RX 7800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/49) and the [RX 9060 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/44). The RX 7900 XT was used with the server and OpenCode; no `check` or pictures were reported.
  On an RX 9070 XT with Linux, [one owner](https://github.com/AlienTekOrigin/Pyroclast/issues/77) ran NemoChonk with the whole server test, pictures and chats of up to 605,000 tokens, and [another](https://github.com/AlienTekOrigin/Pyroclast/issues/81) `check` and `bench` with Muse Glimmer.
  On Windows an RX 9070 XT [once needed `PYROCLAST_LOCK=0`](https://github.com/AlienTekOrigin/Pyroclast/issues/48).
- 🟡 **Should work, but nobody has reported trying it on such a card yet.** With NemoChonk, the GPU code for these chips gives bit-identical results on an RX 7900 XTX.
- 🧪 **Experimental.** RDNA 4 has its own code for its matrix units, tested by imitating them on an RX 7900 XTX and by the owners of an RX 9060 XT and two RX 9070 XT.
  For the graphics inside processors, the RDNA 3 code (`gfx1103`) gave the right results on that card too; the RDNA 3.5 code has only been compiled.
- 🧪 **RDNA 2 (RX 6000) has no matrix units.** Ordinary instructions do their work, so it reads prompts more slowly. That code
  [passed all checks on an RX 7900 XTX](bench-results/2026-12-21-rdna2/README.md), and `probe` and `check` on [an RX 6800 XT](bench-results/2026-12-22-rx-6800-xt/README.md) with Windows 10. AMD's [list for Windows](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html)
  shows these cards as not supported by ROCm.
- ⚠️ **8 GB is very tight.** It starts only if other programs use hardly any graphics memory, and may need `--reserve 2`.

Pyroclast finds the card by itself, and **Setup** on [the page](USAGE.md#page-in-the-browser) says what it makes of your PC. **Have one that is not tested?** Please run `pyroclast.exe probe` and open an issue with what it prints.
It needs no model.

The checks for cards other than the RX 7900 XTX were made with NemoChonk. The other models have been compiled for all of these chips; where nothing else is said above, they have run only on the RX 7900 XTX.

**Muse Glimmer needs a card with 24 GB for the Unbound Q4_K_M file.** Unlike the other models it lies in graphics memory as a whole and takes 19.1 GiB before the first word.
The INT4 files of the model's makers take 15.9 GiB with the draft model, so a 20 GB card has room; tested by limiting a 24 GB card with `--card 20`.
The [3-bit file](MODELS.md#the-3-bit-file) takes 11 GiB with the draft model: a 16 GB card has room for a chat of about 120,000 tokens.

### Testing on an RX 6000

The first test takes a minute and **needs no model**, only [Rust](https://rustup.rs) and ROCm. On Linux, see
[Pyroclast on Linux](LINUX-PORT.md) for what it needs:

```sh
git clone https://github.com/AlienTekOrigin/Pyroclast
cd Pyroclast
export PYROCLAST_ROCM=/path/to/rocm
cargo build --release
./run.sh probe
```

On Windows, follow [Getting started](../README.md#getting-started) and run `target\release\pyroclast.exe probe`.

If that works and you have [a model](MODELS.md) and enough RAM (NemoChonk takes 47 GiB, Qwen4 in 4 bits 34 GiB, or 32 GB in the PC and an SSD), these two show whether the answers
are right and how fast it is:

```sh
./run.sh check --at 3000 --n 12        # with Qwen4 in 4 bits, add: --model qwen4-4bit
./run.sh bench --pp 8000 --tg 256
```

Please [open an issue](https://github.com/AlienTekOrigin/Pyroclast/issues) with what they print, your card, processor, RAM, system and ROCm version, also if
it does not work.

**How fast is it?** An RX 6800 XT with a Ryzen 7 5800X3D, at 8,000 tokens, [measured by its owner](https://github.com/AlienTekOrigin/Pyroclast/issues/26) in December 2026:

| | Reads | Writes |
| --- | ---: | ---: |
| NemoChonk | 1,574 tok/s | 73 tok/s |
| Qwen4, 4-bit | 2,324 tok/s | 110 tok/s |

Version 0.2.0 read NemoChonk prompts at 903 tok/s there, because the processor got too much of the work.
[Pyroclast now measures the processor at the start](bench-results/2026-12-22-processor-timing/README.md) and gives it less to do.

More 16 GB cards, at 8,000 tokens and also measured by their owners in December 2026:

| | Reads | Writes |
| --- | ---: | ---: |
| [RX 7800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/49), Ryzen 9 9950X, 64 GB of RAM, Linux: NemoChonk, 0.5.4 | 2,956 to 2,987 tok/s | 77 to 83 tok/s |
| [RX 9060 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/44), Core i5-14600KF, 32 GB of DDR4, Windows 11: Qwen4, 3-bit, 0.5.2, first round | 2,147 tok/s | 98 tok/s |
| [RX 9070 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/81), Ryzen 7 9700X, Linux: Muse Glimmer, 3-bit (IQ3_XXS), 0.5.12 | 1,477 to 1,488 tok/s | 170 to 211 tok/s |
| [RX 9060 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/76), Core i5-14600KF, Windows 11: Muse Glimmer, 3-bit (IQ3_S), 0.5.12 | 836 to 837 tok/s | 100 to 118 tok/s |
| [RX 6800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/70), Ryzen 7 5800X3D, Windows 10: Muse Glimmer, 3-bit (IQ3_XXS), 0.5.11 | 231 to 233 tok/s | 58 to 69 tok/s |

`bench` writes about its own source code, where few guesses are right; chats are usually faster.

With [another RX 9070 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/77), a Ryzen 7 5800X and 78 GB of RAM on Linux, NemoChonk 0.5.12 read 5,063 tok/s at 15,000 tokens, 4,154 at 244,000 and 3,481 at 605,000, where it still
wrote 58 tok/s; short answers came at 91 tok/s (`tools/bench.py`). An RX 7900 XTX with a Ryzen 7 5800X3D and 64 GB of DDR4 [is described here](https://github.com/AlienTekOrigin/Pyroclast/issues/75).

An RX 7900 XT with a Ryzen 7 7700 and **32 GB of RAM**, with 4-bit Qwen4, [measured by its owner](https://github.com/AlienTekOrigin/Pyroclast/issues/29) in December 2026 with a version between 0.2.0 and 0.2.2:

| Prompt | Default: reads | Writes | `--kv int8 --ctx 172032`: reads | Writes |
| --- | ---: | ---: | ---: | ---: |
| 4K | 3,629 tok/s | 169 tok/s | 4,486 tok/s | 162 tok/s |
| 8K | 4,492 tok/s | 180 tok/s | 5,245 tok/s | 184 tok/s |
| 32K | 4,844 tok/s | 176 tok/s | 5,413 tok/s | 187 tok/s |

By default it offered chats of up to 208K tokens. Reading and writing were worked out from two runs each. 2 to 4 GB of RAM stayed free.

## How much graphics memory?

This is about NemoChonk and Qwen4. Less graphics memory means that more experts stay with the processor, which makes writing slower but not worse. To see how much
fits, an RX 7900 XTX was limited to the memory of smaller cards (`--card`), with NemoChonk. A real smaller card is also slower in itself:

| Graphics memory | Experts on the card | Writes, on a limited XTX |
| --- | ---: | ---: |
| 24 GB | 4,839 of 14,336 | 173 to 208 tok/s |
| 16 GB | 2,274 | 131 to 174 tok/s |
| 12 GB | 1,230 | 112 to 140 tok/s |
| 8 GB, with `--reserve 2` | 346 | 97 to 121 tok/s |

These are three short rounds each, not the BetterBench runs. With 8 GB it only starts if other programs use very little graphics memory.
[These runs](bench-results/2026-12-20-betterbench-faster/README.md#cards-with-less-memory) ·
[how the other cards were checked](bench-results/2026-12-20-more-radeons/README.md).

## RAM and system

| | Tested | Others |
| --- | --- | --- |
| **RAM** | 96 GB, and 64, 32 GB and others in reports | NemoChonk takes 47 GiB, Qwen4 34 GiB in 4 bits and 53 GiB in 8 bits, parked chats up to 8 GiB more (`--park`). Muse Glimmer needs RAM only for parked chats and its picture reader (3.6 GiB). Qwen4 Unbound and NemoChonk [ran with 64 GB](https://github.com/AlienTekOrigin/Pyroclast/issues/75), NemoChonk with little to spare: `--ram 45` left more free and was as fast. The 8-bit Qwen4 will be very tight there. With 64 GB Windows lets a program lock less RAM; Pyroclast then locks what it may. With NemoChonk that is [tested with the limit lowered](bench-results/2026-12-20-page-lock-limit/README.md), not on a PC with 64 GB. If RAM is short, some experts are kept in graphics memory only, Qwen4's biggest table stays on the SSD ([see below](#qwen4-with-32-gb-of-ram)), and if that is not enough, [the rarest experts too](#nemochonk-and-8-bit-qwen4-with-32-gb-of-ram). |
| **System** | Windows 11 | Windows 10 worked in [one report](bench-results/2026-12-22-rx-6800-xt/README.md). **Linux works too:** ported and tested by [tanc](https://github.com/tanc) on Fedora with NemoChonk, and by [tuukka-miettinen](https://github.com/tuukka-miettinen) on Ubuntu with NemoChonk and both Qwen4 files. See [Pyroclast on Linux](LINUX-PORT.md). Muse Glimmer has run there [on an RX 9070 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/81). macOS: no. |
| **GPU software** | ROCm 10.2 for Windows | On Linux ROCm 10.2 and HIP 7.1, an earlier version of the port also with ROCm 7.10. Other versions are untested. |

### Qwen4 with 32 GB of RAM

10.7 GiB of the 4-bit file (20.3 GiB of the 8-bit one) are a table of which every token needs only 16 short rows. If RAM is short, Pyroclast leaves it on the
drive and reads just these rows. The answers are the same. The table below imitates PCs with 32 GB of RAM on which Windows and other programs take 7, on an
RX 7900 XTX limited with `--card`, with 8 threads and AVX2. Of the 25 GiB that are free, Pyroclast leaves 2 alone (`--ram 23`):

| Card | File | Longest chat | Reads 8,000 tokens | Writes |
| --- | --- | ---: | ---: | ---: |
| 20 GB | 4-bit | 335,872 | about 6,700 tok/s | 210 tok/s |
| 16 GB | 4-bit | 151,552 | about 6,700 tok/s | 186 tok/s |
| 12 GB | 4-bit | 73,728 | about 5,800 tok/s | 148 tok/s |
| 24 GB | 8-bit | 36,864 | about 6,000 tok/s | 122 to 150 tok/s, from before the last changes |

- **A real smaller card is slower in itself:** a report from a real PC with 32 GB, [with an RX 7900 XT](#graphics-cards), says 162 to 187 tok/s for writing where this
  table says 210. Writing here is the average of four chats.
- **Every GiB counts.** The longest chat depends on what else runs: with 2 GiB more for Pyroclast it is 241,664 tokens on the 16 GB card. An 8 GB card does not start
  with 23 GiB, only with 25.
- **Leave Windows' page file on automatic.** Windows sets aside room for about 30 GiB while Pyroclast runs, graphics memory included, though the page file is hardly used.
- **It needs an SSD**, best an NVMe one: a prompt of 8,000 tokens takes about 80,000 small reads. The test PC's WD SN850X does about 700,000 per second. On a hard disk
  Pyroclast does not try.
- **Against Avalon** on an imitated 12 GB card: [reads 1.2 to 10 times as fast, writes 30% faster](bench-results/2026-12-22-table-on-ssd/README.md#against-avalon).

[All runs, and how it works](bench-results/2026-12-22-table-on-ssd/README.md).

### Qwen3.8-Flash-Next and DeepSeek V4.1 Flash

Both were made for and tested on one PC only: RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM and a WD_BLACK SN850X. Qwen3.8-Flash-Next keeps 73 GiB of experts in RAM. DeepSeek fills what RAM there is and
reads the rarest third of its experts from the SSD, so a slower drive or less RAM makes it slower. Neither has been tried with 64 GB.

### NemoChonk and 8-bit Qwen4 with 32 GB of RAM

These two do not fit into 32 GB of RAM and a graphics card. Since 0.5.3 the experts that are needed least stay on the SSD, and Pyroclast reads one when a token needs it. The answers
are as good as with enough RAM. The same imitated PCs as above, with AVX-512:

| Model | Card | Longest chat | Reads 2,000 tokens | Reads 12,000 tokens | Writes |
| --- | --- | ---: | ---: | ---: | ---: |
| NemoChonk | 24 GB | 65,536 | 1,240 to 1,430 tok/s | 3,000 to 3,190 tok/s | 110 to 150 tok/s |
| NemoChonk | 12 GB | 65,536 | 640 to 760 tok/s | 1,820 to 2,030 tok/s | 52 to 68 tok/s |
| Qwen4, 8-bit | 24 GB, `--ssd on` | 65,536 | 3,430 to 4,280 tok/s | 5,960 to 6,430 tok/s | 153 to 223 tok/s |
| Qwen4, 8-bit | 16 GB | 65,536 | 1,100 to 2,510 tok/s | 3,870 to 4,340 tok/s | 89 to 131 tok/s |
| Qwen4, 8-bit | 12 GB | 65,536 | 860 to 1,720 tok/s | 3,010 to 3,490 tok/s | 61 to 111 tok/s |

- **No real PC of this size has tried it yet.** A real smaller card is slower in itself. [Tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/42).
- **It needs a fast SSD.** The test PC's WD SN850X (PCIe 4.0) delivers an expert in about 0.9 ms. If a drive takes more than 6 ms, Pyroclast does not start and says so.
- **Short prompts suffer most.** They need many rare experts for few tokens. With enough RAM, NemoChonk reads 2,000 tokens at about 4,400 tok/s.
- With 32 GB of RAM, 3- and 4-bit Qwen4 are faster.

[All runs, and how it works](bench-results/2026-12-23-experts-on-ssd/README.md).

## Processors

| | Processor | Uses |
| --- | --- | --- |
| ✅ | **Ryzen 9 9950X3D** | AVX-512, and AVX2 with AVX-512 switched off |
| ✅ | **Ryzen 9 5950X**, on Linux, tested by [tanc](https://github.com/tanc) | AVX2 |
| ✅ | **Ryzen 7 5700X**, on [Linux](LINUX-PORT.md#ryzen-7-5700x-on-ubuntu), tested by [tuukka-miettinen](https://github.com/tuukka-miettinen) | AVX2 |
| ✅ | **Ryzen 7 5800X3D**, on Windows 10, [with an RX 6800 XT](bench-results/2026-12-22-rx-6800-xt/README.md) | AVX2 |
| ✅ | **Ryzen 7 7700**, on Windows 11, [with an RX 7900 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/29) | AVX-512 |
| ✅ | **Ryzen 9 9950X**, on Linux, [with an RX 7800 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/49) | AVX-512 |
| ✅ | **Core i5-14600KF**, on Windows 11, [with an RX 9060 XT](https://github.com/AlienTekOrigin/Pyroclast/issues/44) | AVX2 |
| 🟡 | Other Ryzen 7000, 8000G and 9000, Ryzen AI 300, Threadripper 7000 and 9000 | AVX-512 |
| 🟡 | Intel Core of the 11th generation, Core X from the 7000 series on, Xeon Scalable | AVX-512 |
| 🟡 | Other Ryzen 1000 to 5000, Threadripper 1000 to 5000 | AVX2 |
| 🟡 | Intel Core of the 4th to 10th generation and from the 12th on, Core Ultra | AVX2 |
| ❌ | Processors without AVX2, such as Intel Core of the 3rd generation and older, AMD FX and many Pentium and Celeron; ARM, such as Snapdragon | |

- ✅ **Tested.** Unless it says otherwise, the speeds on this page were measured with the Ryzen 9 9950X3D.
- 🟡 **Should work, but nobody has reported trying one yet.** Windows 11 itself officially asks for a Ryzen 2000, an 8th-generation Core or newer.

Pyroclast finds out by itself what the processor can do and how many cores it has. The answers are the same either way: AVX2 and AVX-512 give
identical results, to the last bit.

**How much does the processor matter?** Less than one might think, because it mostly waits for RAM. [Measured](bench-results/2026-12-21-avx2/README.md)
on the Ryzen 9 9950X3D:

- **AVX2 instead of AVX-512:** no difference beyond the usual variation.
- **8 cores instead of 16, with AVX2:** NemoChonk reads 8% slower and writes as fast. Qwen4 reads as fast.

**Pyroclast times the processor at the start** and gives a slower one less of a prompt to do, the graphics card more
([measured](bench-results/2026-12-22-processor-timing/README.md)). The numbers above are from before that.

An older processor also has slower cores and often slower RAM, so it loses more than that. With the same graphics card, model and settings, tanc's
Ryzen 9 5950X on Linux wrote [about a quarter slower](bench-results/2026-12-21-avx2/README.md#a-processor-without-avx-512), at 110 to 127 tok/s, and read 7% slower at 16K tokens and 21% slower at 4K.

**Intel processors with fast and slow cores:** Pyroclast uses up to 16 cores, the fast ones first. If it seems slow, try `--threads` with the number of fast cores.

## DeepSeek on an RX 9000 card: testers wanted

DeepSeek V4.1 Flash can do its attention for prompts on the matrix units of RDNA 4. On an RX 7900 XTX that imitates RDNA 4 the results are
as close to the exact reference as without them. That imitation says nothing about speed, so the switch is off until somebody
with such a card has measured it. Run both and compare the lines that begin with `round`:

```powershell
$env:PYROCLAST_MATRIX_ATTN = "0"; .\target\release\pyroclast.exe bench --model FILE --pp 8192 --tg 1 --rounds 3
$env:PYROCLAST_MATRIX_ATTN = "1"; .\target\release\pyroclast.exe bench --model FILE --pp 8192 --tg 1 --rounds 3
```

`FILE` is the first part of the model. [What the model needs](MODELS.md).
