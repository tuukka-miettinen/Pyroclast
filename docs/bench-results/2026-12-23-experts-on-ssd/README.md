# Experts on the SSD

NemoChonk Nano 95B needs 47 GiB of RAM and 8-bit Qwen4 53 GiB. Since version 0.5.3, a PC with **32 GB of RAM and a fast SSD** is enough, with answers that are as good.
Asked for in [issue #42](https://github.com/AlienTekOrigin/Pyroclast/issues/42).

Both models choose a few experts for every token, and some experts are hardly ever chosen: the rarest fifth of NemoChonk's gets about 1% of the work. So the busiest experts are on the
graphics card, the next ones in RAM, and the rarest stay in the model file until a token needs one. Nothing is ever written to the drive.

> [!IMPORTANT]
> **These PCs are imitated**, by limiting a PC with an RX 7900 XTX, a Ryzen 9 9950X3D and a WD SN850X. A real smaller card or a slower SSD is slower. If you have such a PC,
> [please tell us how it goes](https://github.com/AlienTekOrigin/Pyroclast/issues/42).

## What to expect with 32 GB of RAM

| Model | Card | Experts on the SSD | Before | Reads 2,000 tokens | Reads 12,000 tokens | Writes |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| NemoChonk | 24 GB | 30% | does not start | 1,243 / 1,431 / 1,423 | 3,001 / 3,191 / 3,115 | 110 to 150 |
| NemoChonk | 16 GB | 47% | does not start | 765 / 804 / 840 | not measured | 71 to 87 |
| NemoChonk | 12 GB | 54% | does not start | 641 / 752 / 762 | 1,821 / 1,957 / 2,029 | 52 to 68 |
| Qwen4, 8-bit | 24 GB, `--ssd on` | 3% | chats up to 36,864 tokens | 3,429 / 4,009 / 4,280 | 5,956 / 6,420 / 6,433 | 153 to 223 |
| Qwen4, 8-bit | 16 GB | 27% | does not start | 1,101 / 1,995 / 2,514 | 3,870 / 4,244 / 4,339 | 89 to 131 |
| Qwen4, 8-bit | 12 GB | 37% | does not start | 862 / 1,527 / 1,715 | 3,009 / 3,424 / 3,488 | 61 to 111 |

Tokens per second, three rounds each. The longest chat is 65,536 tokens in all of them.

- **Prompts pay the price.** With enough RAM, NemoChonk reads 2,000 tokens at about 4,400 tok/s. A prompt needs many rare experts at once, however short it is.
- **3- and 4-bit Qwen4 are faster** on such PCs: with a 12 GB card the 4-bit file [writes about 148 tok/s](../2026-12-22-table-on-ssd/README.md).
- **PCs with enough RAM are as fast as before**, and get the same texts.

## Options

It starts by itself when a model does not fit otherwise. `--ssd on` also uses it to make room for chats of 65,536 tokens, `--ssd off` never uses it. In the live display it is
"Rarest experts" on the settings page (key S). Muse Glimmer has no experts: every part of it is needed for every token, so this cannot work there.

## Details

<details>
<summary><b>How the measurements were made</b></summary>

`bench --ram 23 --threads 8 --tg 300 --rounds 3` with `--card 24`, `16` or `12` and `--pp 2000` or `12000`, Windows 11, ROCm 10.2, AVX-512. When Windows and other programs take 7 GiB of 32, 25 are
left, and Pyroclast leaves 2 of those alone: `--ram 23`. NemoChonk is the MXFP4 file, Qwen4 is UD-Q8_K_XL, whose word table for the layers stays on the SSD too.

Writing, all rounds (the last column is from a second run, with a version that counts the reads correctly):

| Model, card | After 2,000 tokens | After 12,000 tokens | Read from the SSD per token, after 2,000 |
| --- | ---: | ---: | ---: |
| NemoChonk, 24 GB | 118 / 132 / 132 | 110 / 139 / 150 | 1.8 to 2.1 experts, 1.2 ms of waiting |
| NemoChonk, 16 GB | 71 / 87 / 82 | not measured | 5.6 to 7.9, 3.0 to 3.9 ms |
| NemoChonk, 12 GB | 57 / 66 / 68 | 61 / 66 / 52 | 8.1 to 10.5, 4.2 to 5.3 ms |
| Qwen4 8-bit, 24 GB, `--ssd on` | 180 / 194 / 223 | 153 / 199 / 188 | 0.2, up to 0.2 ms |
| Qwen4 8-bit, 24 GB, without | 181 / 196 / 197 | 150 / 228 / 188 | none |
| Qwen4 8-bit, 16 GB | 131 / 97 / 111 | 89 / 98 / 103 | 1.2 to 3.4, 0.7 to 1.6 ms |
| Qwen4 8-bit, 12 GB | 111 / 69 / 75 | 61 / 74 / 76 | 2.3 to 5.5, 1.2 to 2.0 ms |

Without the SSD, 8-bit Qwen4 on the 24 GB card reads 2,000 tokens at 4,025 / 4,688 / 4,865 and 12,000 at 6,077 / 6,444 / 6,524 tok/s.

</details>

<details>
<summary><b>How it works</b></summary>

- **Writing:** when a token needs an expert that is only on the SSD, eight threads read it into RAM, into the place of the expert that was needed least lately. Meanwhile the processor calculates
  the experts that are there. NemoChonk's are read in six pieces, each unpacked by the thread that read it: 5% faster than two.
- **Prompts:** what is in RAM and on the card is calculated first, and the missing experts arrive meanwhile. Those that the next layer probably needs are read ahead, going by how often they were
  needed lately.
- **Moving up:** an expert that is needed often moves from the SSD to RAM and from there to the card, and others give way.
- **Limits:** graphics memory and RAM together must hold at least 40% of the experts. At the start Pyroclast times 16 of them; if one takes more than 6 ms, it does not start.
- **If the drive hangs** for more than 1.2 seconds, Pyroclast is meant to stop with a message rather than go on without the expert. That was not tested.

**Tried without success: guessing.** The router of the next layer can be asked early which experts it would choose. Following all ten guesses made writing 7% slower, because only 22% of the experts
read that way were needed, and following only the surest two or four gained nothing: a layer is over before the SSD has delivered.

</details>

<details>
<summary><b>How the answers were checked</b></summary>

- `PYROCLAST_SUMS=1`: after the runs, every expert on the card and in RAM had the bytes of the file, and so had every one read again from the SSD.
- `check`: 1 to 8 tokens per pass (Qwen4: 1 to 4) give the same result to the last bit with experts on the SSD, for NemoChonk, 8-bit Qwen4 and Qwen4 Unbound.
- `same`: guessing words changes the speed, not the text, and with `--swaps 0` every text is repeatable, also with 4-bit Qwen4.
- With enough RAM, NemoChonk, 4-bit Qwen4 and Unbound write the same nine texts as 0.5.2.
- The server test passes with NemoChonk and `--ram 23`: 40 of 40.
- The texts differ from those with enough RAM as they do between any two cards: the processor and the graphics card round differently, and here the processor calculates more.
- Not tried: a drive that hangs or is removed, a real PC with 32 GB, Linux (it compiles), an SSD on PCIe 3.0 or SATA.

</details>
