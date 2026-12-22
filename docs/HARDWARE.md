# Will it run on my PC?

[← Start page](../README.md)

[Graphics cards](#graphics-cards) · [Graphics memory](#how-much-graphics-memory) · [RAM and system](#ram-and-system) · [Processors](#processors)

Pyroclast was built on one PC with Windows and has been tested on [two with Linux](LINUX-PORT.md). The further yours is from these, the less certain it is to work.

## Graphics cards

| | Graphics card | Memory | Chip |
| --- | --- | --- | --- |
| ✅ | **RX 7900 XTX** | 24 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7900 XT, RX 7900 GRE | 20, 16 GB | RDNA 3, `gfx1100` |
| 🟡 | Radeon PRO W7900, W7800 | 48, 32 GB | RDNA 3, `gfx1100` |
| 🟡 | RX 7800 XT, RX 7700 XT, RX 7700, Radeon PRO W7700 | 16, 12, 16, 16 GB | RDNA 3, `gfx1101` |
| 🟡 | RX 7600 XT, RX 7600 | 16, 8 GB ⚠️ | RDNA 3, `gfx1102` |
| 🧪 | RX 9070 XT, RX 9070, RX 9070 GRE | 16 GB | RDNA 4, `gfx1201` |
| 🧪 | Radeon AI PRO R9700, R9600 | 32 GB | RDNA 4, `gfx1201` |
| 🧪 | RX 9060 XT, RX 9060, RX 9050 | 16, 8 ⚠️, 8 GB ⚠️ | RDNA 4, `gfx1200` |
| 🧪 | Graphics inside Ryzen processors, such as Radeon 780M, 890M, 8060S | shared with the PC | RDNA 3 and 3.5, `gfx1103`, `gfx1150` to `gfx1153` |
| ❌ | RX 9050 with 4 GB, RX 6000 and older, NVIDIA, Intel | | |

- ✅ **Tested.** Every speed on this page was measured on this card.
- 🟡 **Should work, but nobody has tried it on such a card yet.** With NemoChonk, the GPU code for these chips gives bit-identical results on an RX 7900 XTX.
- 🧪 **Experimental: never run on this hardware.** RDNA 4 has its own code for its matrix units, tested only by imitating them on an RX 7900 XTX.
  For the graphics inside processors, the RDNA 3 code (`gfx1103`) gave the right results on that card too; the RDNA 3.5 code has only been compiled.
- ⚠️ **8 GB is very tight.** It starts only if other programs use hardly any graphics memory, and may need `--reserve 2`.

Pyroclast finds the card by itself. **Have one that is not tested?** Please run `pyroclast.exe probe` and open an issue with what it prints.
It needs no model.

The checks for cards other than the RX 7900 XTX were made with NemoChonk. Qwen4 and Muse Glimmer have been compiled for all of these chips, but run only on the RX 7900 XTX.

**Muse Glimmer needs a card with 24 GB.** Unlike the other models it lies in graphics memory as a whole and takes 19.1 GiB before the first word.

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
| **RAM** | 96 GB | NemoChonk takes 47 GiB, Qwen4 34 GiB in 4 bits and 53 GiB in 8 bits, parked chats up to 8 GiB more (`--park`). Muse Glimmer needs RAM only for parked chats and its picture reader (3.6 GiB). Qwen4 with 64 GB is untested; the 8-bit file will be very tight there. With 64 GB Windows lets a program lock less RAM; Pyroclast then locks what it may. With NemoChonk that is [tested with the limit lowered](bench-results/2026-12-20-page-lock-limit/README.md), not on a PC with 64 GB. If RAM is short, some experts are kept in graphics memory only: Qwen4 in 4 bits then runs with 32 GB of RAM and a 20 GB card (tried by blocking the rest of the test PC's RAM), with up to 32K tokens of context and slower writing. |
| **System** | Windows 11 | **Linux works too:** ported and tested by [tanc](https://github.com/tanc) on Fedora with NemoChonk, and by [tuukka-miettinen](https://github.com/tuukka-miettinen) on Ubuntu with NemoChonk and both Qwen4 files. See [Pyroclast on Linux](LINUX-PORT.md). Muse Glimmer has not been tried there yet. macOS: no. |
| **GPU software** | ROCm 10.2 for Windows | On Linux ROCm 10.2 and HIP 7.1, an earlier version of the port also with ROCm 7.10. Other versions are untested. |

## Processors

| | Processor | Uses |
| --- | --- | --- |
| ✅ | **Ryzen 9 9950X3D** | AVX-512, and AVX2 with AVX-512 switched off |
| ✅ | **Ryzen 9 5950X**, on Linux, tested by [tanc](https://github.com/tanc) | AVX2 |
| ✅ | **Ryzen 7 5700X**, on [Linux](LINUX-PORT.md#ryzen-7-5700x-on-ubuntu), tested by [tuukka-miettinen](https://github.com/tuukka-miettinen) | AVX2 |
| 🟡 | Ryzen 7000, 8000G and 9000, Ryzen AI 300, Threadripper 7000 and 9000 | AVX-512 |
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

An older processor also has slower cores and often slower RAM, so it loses more than that. With the same graphics card, model and settings, tanc's
Ryzen 9 5950X on Linux wrote [about a quarter slower](bench-results/2026-12-21-avx2/README.md#a-processor-without-avx-512), at 110 to 127 tok/s, and read 7% slower at 16K tokens and 21% slower at 4K.

**Intel processors with fast and slow cores:** Pyroclast uses up to 16 cores, the fast ones first. If it seems slow, try `--threads` with the number of fast cores.
