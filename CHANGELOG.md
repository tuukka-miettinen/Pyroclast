# Changelog

Speeds are from an RX 7900 XTX with a Ryzen 9 9950X3D. All numbers: [from version to version](docs/benchmarks/versions.md).

## 0.6.21 - 2026-12-26

**New**
- [Connect opencode](docs/USAGE.md#opencode): a switch on the page, under Setup, that puts your models into opencode's list with the right chat length and keeps it up to date. It changes only its own section of opencode's
  settings and saves a copy first. It is off until you switch it on.

**Better**
- "Check again" under Setup shows that it is checking, and then the result with the time.

## 0.6.2 - 2026-12-26

**Fixed**
- [Short questions in very long NemoChonk chats](https://github.com/AlienTekOrigin/Pyroclast/issues/86): from about 163,000 tokens on, the search for the most relevant earlier positions wrote past the end of its
  memory if the new part of the chat was short. Wrong answers or a crash of the graphics driver were possible. Versions 0.5.12 to 0.6.1 have this fault on RDNA 3 and 4, so please update if your chats get that long. The speed is the same.

**New**
- [NemoChonk in 2 and 3 bits](docs/MODELS.md#nemochonk-in-2-and-3-bits-gsq-rco): ISTA-DASLab's GSQ-RCO files load, in which every matrix has another format of 1.75 to 4.5 bits. Two files were run, each on one PC with an RX 7900 XTX:
  IQ3_S takes about 8 GiB less RAM than a 4-bit file, writes as fast and reads 4 to 6% slower. IQ2_XXS takes 19 GiB less, writes 9% faster and reads 8% slower, but fewer bits mean a less exact model.
  By [ppkrol](https://github.com/AlienTekOrigin/Pyroclast/pull/82). [Measurements](docs/bench-results/2026-12-26-nemochonk-iquants/README.md).
- NemoChonk finds a draft head (`mtp-*.gguf`) in the model's own folder too, if there is no `NemoChonk-MTP` folder.
- Muse Glimmer can keep old parts of a long chat in RAM, with [`--kv-spill`](docs/MODELS.md#streamed-kv-for-contexts-larger-than-vram) as NemoChonk and Qwen4 do. It is off unless you set it.
  By [noctrex](https://github.com/AlienTekOrigin/Pyroclast/pull/40). [Measurements](docs/bench-results/2026-12-23-muse-kv-spill/README.md).
- NemoChonk and Muse Glimmer can keep a chat in fewer bits, as Qwen4 could already: [`--kv int8`, `k6v4` or `q4_0`](docs/MODELS.md#a-chat-in-fewer-bits), or "Chat memory" on the settings page.
  In the same memory fit 1.6, 2.1 or 2.4 times as long chats with NemoChonk and 1.9, 2.9 or 3.6 times with Muse. It is not exact, answers can differ, so it is off unless you set it.
  Measurements: [NemoChonk](docs/bench-results/2026-12-26-nemochonk-kv-bits/README.md), [Muse](docs/bench-results/2026-12-26-muse-kv-bits/README.md).

**Faster**
- NemoChonk writes about 2% faster in ordinary chats, 168.0 instead of 164.3 tokens per second, with the same exactness. Not in files with other formats than the listed one.
  By [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/73). [Measurements](docs/bench-results/v0.6.2/README.md).

## 0.6.1 - 2026-12-26

<img src="docs/img/page.png" width="600" alt="The new page in the browser with 4-bit Qwen4 at work">

**New: a page in the browser**
- [The page](docs/USAGE.md#page-in-the-browser) takes the place of the terminal window. A double-click on `open-pyroclast.bat` or `pyroclast.exe` opens it, and so does a start with `pyroclast.ps1` or `pyroclast.sh`.
  It shows the speed with graphs of the last minute, every agent, what limits the speed, the PC and the graphics memory. It starts and stops models and changes their settings. Not tried on Linux yet.
- **Setup:** without a model it opens with three steps: check the PC, get a model that suits it, start it.
- **Get models:** the ten tested models, whether each fits the PC, and a search for finetunes on Hugging Face. Whether one of those can run is checked before the download, by its first megabytes.
  Downloads can be paused, go on after a crash, and are compared with their checksum.
- **Chat:** a simple chat that keeps earlier chats and takes pictures and text files.

**New: several agents at once** ([#69](https://github.com/AlienTekOrigin/Pyroclast/issues/69))
- With `--slots 4`, or "Agents at once" in the settings, Pyroclast [writes up to four answers at the same time](docs/USAGE.md#several-agents-at-once), at most 16. On an RX 7900 XTX six agents get 422 tokens per
  second in total from 4-bit Qwen4 (one alone: 198) and 281 from NemoChonk (145); four get 82 from Qwen3.8-Flash-Next (64). [Measurements](docs/bench-results/2026-12-26-several-chats/README.md).
- Each agent alone is slower than it would be by itself. If the graphics memory gets short, chats take turns. DeepSeek also takes turns instead of sharing passes, and Muse stays at one.
  Without the option everything runs as before.

**New: finetunes**
- Any finetune of [NemoChonk Nano 95B](docs/MODELS.md#nemochonk-finetunes-and-other-files), [Qwen4 35B-A3B](docs/MODELS.md#qwen4-finetunes-and-other-files) and [Muse Glimmer 1.5 30B](docs/MODELS.md#muse-finetunes-and-other-files) in the
  common formats, not only the listed files: `--model` takes the file. For Qwen4 the experts may have any of eleven formats from 2 to 8 bits, another mix in every layer. By their headers 101 of 104 files on
  Hugging Face fit, about 19 did before. For NemoChonk 39 of 75 files fit; most others have experts of 1 to 3 bits in formats that are still missing.
- One finetune each of Qwen4 and Muse Glimmer was run; the Qwen4 one is as fast as the 4-bit file of the original. The files that worked before use the same GPU code as before.
  Measurements: [Qwen4](docs/bench-results/2026-12-26-qwen4-any-format/README.md), [NemoChonk](docs/bench-results/2026-12-26-nemochonk-any-format/README.md).
- NemoChonk uses the draft head inside a model file if there is no other. Finetunes without a picture reader use that of another model of their family.

**Easier to run**
- ROCm is not needed to run Pyroclast on Windows, only to build it: the current graphics driver brings the library. On an RX 7900 XTX with AMD Software 26.12.1 4-bit Qwen4 writes the same text at the same speed.
- When building, [ROCm is found](https://github.com/AlienTekOrigin/Pyroclast/issues/71) by `HIP_PATH` or `ROCM_PATH`, if it is in none of the usual folders.
- Muse Glimmer takes a thinking budget, as llama.cpp's chat page sends for Low, Medium and High, and chooses the effort by it. By [ppkrol](https://github.com/AlienTekOrigin/Pyroclast/pull/78).
- New setting "Draft model" (`--draft off`): more room on small cards, but much slower writing.
- After error 719 at the start on a PC with graphics inside the processor, the message [says how to hide them](https://github.com/AlienTekOrigin/Pyroclast/issues/48).

**Fixed**
- [Pictures with Muse Glimmer on a full card](https://github.com/AlienTekOrigin/Pyroclast/issues/79): Windows moved the memory they were read in to system RAM, and a picture of 832 x 1472 pixels took 19 to 24 seconds instead of 2 to 3.
  It is now read where the first weights of the model lie, which come back from RAM afterwards. That works at every context length, and no picture is refused for lack of graphics memory any more. Found and measured by ppkrol.
- Muse Glimmer writes faster if the card is too full: after a prompt of 40,000 tokens the Unbound file writes 125 tokens per second instead of 85, because the chat's memory is in several pieces and Windows
  moves less of it. [Measurements of both](docs/bench-results/2026-12-26-muse-full-card/README.md).
- Load, clock and power are those of the graphics card also in PCs with graphics inside the processor. Found by [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/74).
- Word tables with "ngram" in their name are found, not only those with "engram". Several Qwen4 projects with GSQ-RCO files name them that way.

**Gone**
- The terminal window (`tools/monitor.py`) and with it the need for Python. `PYROCLAST_MONITOR=0` is now `PYROCLAST_PAGE=0`. Without arguments `pyroclast` opens the page; `pyroclast help` lists the commands.

With one chat the speed is that of 0.5.12: [ten models compared](docs/bench-results/2026-12-26-page-and-downloads/README.md). [More cards were tested](docs/HARDWARE.md#graphics-cards) by their owners: RX 9070 XT, RX 9060 XT, RX 7800 XT and RX 6800 XT.

## 0.5.12 - 2026-12-25

**Faster**
- NemoChonk reads very long chats faster: 23% between 284,000 and 452,000 tokens and 28% between 452,000 and 574,000 (RX 7900 XTX). For every new token it looks
  for the 2,048 most relevant earlier positions, and that search took longer the longer the chat was. From 131,072 tokens on, a sample now gives a limit that the best 2,048 are
  proven to reach, and everything below it is dropped at once. The choice is the same, to the last bit. RDNA 3 and 4; not measured on a real RDNA 4 card.
  [Measurements](docs/bench-results/2026-12-25-nemochonk-deep-search/README.md).
- NemoChonk writes 5% faster in BetterBench, 205 tokens per second, and more right after the start: the busiest experts are on the card before the first word (about 8% in the first round of chats on a 24 GB card, 4% with 16 GB, simulated). On cards with more than
  18 GB its draft head also chooses among four times as many words, which makes it 2 to 3% faster after that. The model still checks every guess, so the text is as exact as before.
  By [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/68). [Measurements](docs/bench-results/2026-12-25-nemochonk-first-words/README.md).

**New**
- DeepSeek V4.1 Flash: the attention for prompts on matrix units, which made RDNA 3 faster in 0.5.11, now also exists for RDNA 4 (RX 9000). Its results are checked, its speed is not measured yet, so it is
  off unless `PYROCLAST_MATRIX_ATTN=1` is set. [How to try it](docs/HARDWARE.md#deepseek-on-an-rx-9000-card-testers-wanted).

The other models run the same code as before on RDNA 3. [Measurements](docs/bench-results/v0.5.12/README.md).

## 0.5.11 - 2026-12-25

**New**
- [Muse Glimmer 1.5 30B in 3 bits](docs/MODELS.md#the-3-bit-file) (GSQ-RCO IQ3_XXS), for [cards with 16 GB](https://github.com/AlienTekOrigin/Pyroclast/issues/41): there it has room for a chat of about 127,000 tokens, on a
  24 GB card for 762,000. It writes 240 tokens per second in BetterBench, the INT4 file 198.

**Faster**
- Muse Glimmer in long chats: after a prompt of 59,000 tokens the INT4 file writes 121 and 148 tokens per second instead of 98 and 118 (an English and a Python text). The tokens of a pass now share
  the keys and values they look at, instead of each fetching them for itself.
- Muse Glimmer reads 7 to 13% faster than in 0.5.4, the last version it was measured with: the INT4 file up to 1,651 tokens per second.
- DeepSeek V4.1 Flash reads long prompts 8 to 16% faster: 2,176 instead of 1,878 tokens per second at 32,000 tokens. Its attention now uses the matrix units of RDNA 3 cards. It writes as fast as before.

The other models run the same code as before. [Measurements and checks](docs/bench-results/v0.5.11/README.md).

## 0.5.10 - 2026-12-25

**New**
- The Responses API: `POST /v1/responses`, streamed or not, with thoughts, tool calls and JSON answers, for apps that no longer use chat completions. Also `/v1/models/{id}`, `/v1/context` and more about
  the model in `/v1/models`. By [CodeXTF2](https://github.com/AlienTekOrigin/Pyroclast/pull/58).
- `reasoning_budget_tokens` ends the model's thoughts after so many tokens, so that room is left for the answer. Not for Muse Glimmer. After an idea by
  [KikDaCat](https://github.com/AlienTekOrigin/Pyroclast/pull/47).
- The start says why a chat or `--chunk` is shorter than asked for, and for Muse Glimmer [where the graphics memory went](https://github.com/AlienTekOrigin/Pyroclast/issues/51).
- Builds use `ccache` if it is installed. By [noctrex](https://github.com/AlienTekOrigin/Pyroclast/pull/46).

**Fixed**
- Qwen3.8-Flash-Next starts with draft heads in Q4_0. By [noctrex](https://github.com/AlienTekOrigin/Pyroclast/pull/55).
- RDNA 2 on Linux: prompts [could hang](https://github.com/AlienTekOrigin/Pyroclast/issues/32). Pyroclast now uses a single hardware queue there, with which ten of ten runs of the person who reported it finished.
- If the driver gives up at the start after much RAM was page-locked, the message [says what helps](https://github.com/AlienTekOrigin/Pyroclast/issues/48).

[Reports from owners](docs/HARDWARE.md#graphics-cards) of an RX 7800 XT and an RX 9060 XT, the first RDNA 4 card to run a model. The code for the graphics card is the same as in 0.5.9, and so are the speeds. [Checks](docs/bench-results/v0.5.10/README.md).

## 0.5.9 - 2026-12-24

**Faster**
- DeepSeek V4.1 Flash writes 5% faster: 47.5 instead of 45.2 tokens per second in BetterBench, and at least as fast in all eight tasks. The graphics card guesses better which experts the next layer
  will choose, the processor's threads work on all experts of a layer in turns, and processors with AVX-512 VBMI and VNNI (Zen 4 and later) calculate its 2-bit experts with fewer instructions, as
  exactly as before.

The other models write the same texts as before, or run the same code. [Measurements](docs/bench-results/v0.5.9/README.md).

## 0.5.8 - 2026-12-24

**Faster**
- Qwen3.8-Flash-Next writes 12% faster: 90 instead of 80 tokens per second in BetterBench, and faster in all eight tasks. Most of its experts lie in RAM, and the RAM had nothing to do for about half of
  every step, because it waited until a layer had chosen its experts. Now the graphics card guesses early which ones the next layer will choose, and they come into the processor's caches meanwhile.
  A wrong guess costs a little time and never changes the text.
- Its first answers are faster too: the experts that are busy in most chats are on the graphics card from the start.
- It reads prompts of 2,000 tokens 8% faster, and longer ones 2%.

The older models write the same texts as before. [Measurements](docs/bench-results/v0.5.8/README.md).

## 0.5.7 - 2026-12-24

**New**
- Two new models, each with pictures, tools, JSON answers and thinking: **Qwen3.8-Flash-Next** in 4 bits (`--model flash-next`) and **DeepSeek V4.1 Flash 1214** in 2 bits (`--model deepseek`).
  In BetterBench, Flash-Next writes 80 tokens per second and reads up to 3,191, DeepSeek 45 and 1,861. Both need 96 GB of RAM as far as anyone has tried, and DeepSeek 241 GiB on a fast SSD.
  [Downloads](docs/MODELS.md#qwen38-flash-next) · [measurements](docs/bench-results/v0.5.7/README.md).
- Longer chats: a chat can now grow to what the model was made for, if the card has room. Until now 524,288 tokens were the most without `--ctx`. On a 24 GB card NemoChonk now offers 1,048,576 tokens
  and 4-bit Qwen4 671,744. `--ctx` sets any other length, and where RAM is short it now comes first, with more experts on the SSD instead.

**Fixed**
- JSON answers (`response_format`) could come out empty with models that begin their thoughts on a new line, such as Qwen3.8-Flash-Next.
- A picture reader that belongs to a model of another size is refused at the start.

The older models write the same texts as before. Version 0.5.6 was skipped, because each new model counts as one version.

## 0.5.5 - 2026-12-23

**Faster**
- NemoChonk and Qwen4 write 2 to 6% faster than with 0.5.4. In BetterBench, 4-bit Qwen4 goes from 284 to 298 tokens per second, 8-bit from 192 to 203, 3-bit from 292 to 305,
  Unbound from 286 to 292 and NemoChonk from 189 to 196. While it waited for the graphics card, the processor used to take short naps, and so saw the words of a step about 0.3 ms late;
  a step takes about 9 ms. Now it stays awake, for about 2% more processor time. [Measurements](docs/bench-results/v0.5.5/README.md).

The texts are the same as before. Reading and the six [coding tasks](docs/bench-results/2026-12-23-copies/README.md#with-version-055) are about as fast as with 0.5.4 (NemoChonk's coding tasks 1% slower, within what one
run can tell). Nothing changes for Muse Glimmer, which already waited this way.

## 0.5.4 - 2026-12-23

**Faster**
- Coding answers that repeat code: on six typical requests of a coding tool, 4-bit Qwen4 writes 20% faster (312 to 376 tokens per second), 8-bit Qwen4 16%, Muse Glimmer INT4 14% and
  NemoChonk 8%. Whole files gain most, up to 39%. Coding tools show files with line numbers, which the model leaves out when it writes the code back; Pyroclast now guesses from the files
  without the numbers. [Measurements](docs/bench-results/2026-12-23-copies/README.md).
- Qwen4 checks up to six tokens per pass instead of four, on cards with 22 GB or more. This takes about 130 MB of graphics memory. Smaller cards keep four, and their memory.

Ordinary chats and reading are as fast as before, and the first token comes as soon as before. Guesses still never change an answer.

## 0.5.3 - 2026-12-23

**New**
- Models that do not fit into graphics memory and RAM together: the experts that are needed least stay in the model file on the SSD and are read when one is needed. NemoChonk now starts
  on PCs with 32 GB of RAM, and so does 8-bit Qwen4 with cards under 24 GB. The answers are as good as before, and nothing is ever written to the drive. Asked for by FasterFall (#42).
  On a PC limited to a 24 GB card and 32 GB of RAM, NemoChonk writes 110 to 150 tokens per second; prompts are read much slower than with enough RAM. Not yet tried on a real PC of that size.
  [Measurements](docs/bench-results/2026-12-23-experts-on-ssd/README.md).
- `--ssd on` does the same for longer chats: 8-bit Qwen4 with a 24 GB card and 32 GB of RAM gets 65,536 tokens instead of 36,864. `--ssd off` never uses the SSD.
  Also on the settings page of the live display ("Rarest experts"). For NemoChonk and Qwen4; Muse Glimmer has no experts.

Nothing changes on PCs where the model fits: the same texts at the same speed, and the graphics card runs the same instructions as in 0.5.2.

## 0.5.2 - 2026-12-23

**New**
- New model: Qwen4 35B-A3B Unbound (version 2.0, the "Paired" Q4_K_M file), with its draft head and pictures, started with `--model qwen4-unbound`. It is as fast as 4-bit Qwen4: it
  writes 287 and reads up to 7,205 tokens per second. Its experts have 4, 6 or 8 bits, another mix in every layer, and nothing is rounded.
  [How to get it](docs/MODELS.md#qwen4-35b-a3b-unbound) · [measurements](docs/bench-results/2026-12-23-qwen4-unbound/README.md).
- A model without a word table for its layers finds one by itself: a file with "engram" in its name, in the model's folder, the one above, or a folder `engram` in either.
- First report from a real RDNA 4 card: on an RX 9070 XT, `probe` shows what was expected. No model has run there yet. By SeanCreations15 (#38).

The other models write the same texts and are as fast as before. All of them were [measured again](docs/benchmarks/versions.md).

## 0.5.1 - 2026-12-23

**New**
- The live display and its settings page also run on Linux. `./pyroclast.sh start qwen4-4bit` starts a model in the background and opens the window; `stop`, `status` and `restart` do what they
  say. Tried on Ubuntu 22.04 and 24.04 in seven terminal programs, but not yet with a real graphics card: if a number looks wrong, please open an issue.

Only scripts have changed: the engine is the same as in 0.5.0.

## 0.5.0 - 2026-12-23

**New**
- Old parts of a long chat can move from the graphics card to RAM, with the same answers: `--kv-spill GIB`. It is meant for small cards. With a card limited to 12 GB, 4-bit Qwen4 has
  room for 311,296 tokens instead of 192,512, and with 128K tokens in the chat it writes 22% faster. Reading is as fast as before. It is off by default: with 24 GB, Qwen4 writes
  about 10% slower with it, and short chats gain nothing. For NemoChonk and Qwen4, not for Muse Glimmer. By [noctrex](https://github.com/noctrex) (#25, asked for in #23).
  [Options](docs/USAGE.md#start-options) · [measurements](docs/bench-results/2026-12-23-kv-spill/README.md).
- The live display has a settings page (key S): 16 start options with a sentence on each, kept for every model in `settings.json`. Enter restarts the model with them; if it does not start,
  the settings before come back. [More](docs/USAGE.md#settings).
- `--model muse-int4` starts the INT4 files of Muse Glimmer from `models\Muse-Glimmer-1.5-30B-INT4`, also in `pyroclast.ps1`.

**Fixed**
- `pyroclast.ps1` can stop Pyroclast on PCs that do not have the scripts of the author's other engines.

Nothing changes without the new options: the graphics card runs the same instructions as in 0.4.2. The benchmarks were therefore not repeated.

## 0.4.2 - 2026-12-22

By [noctrex](https://github.com/noctrex) (#36, asked for in #35).

**New**
- The official INT4 (Q4_K) files of Muse Glimmer 1.5 30B load, with their draft model and picture reader. Compared with the Unbound file they read about 5% faster
  and write 23% faster on average (one of three texts was slower), and a 24 GB card has room for chats of 378,880 tokens instead of 121,856.
  With a card limited to 20 GB there is room for about 56,000. [How to get them](docs/MODELS.md#the-int4-files) · [measurements](docs/bench-results/2026-12-22-muse-int4/README.md).
- The server test (`tools/server_test.py`) knows Muse Glimmer.

Muse Glimmer Unbound writes the same texts at the same speed as with 0.4.1, and the kernels for NemoChonk and Qwen4 are the same. The benchmarks were therefore not repeated.

## 0.4.1 - 2026-12-22

Both by [D4rkTT](https://github.com/D4rkTT) (#33).

**Faster**
- Linux: a word table that stays on the SSD is read faster. 128 threads take the rows of a request in long strides instead of side by side, a row across
  two pages is two reads, and the drive is kept from resting (a row a second, one every 0.5 ms while an answer is written, 65,536 rows while the model
  loads). On one Linux PC with an RX 7900 XTX, a Ryzen 9 7950X3D, 32 GB of RAM and a Crucial T500 the drive gives 610,000 to 640,000 rows per second where
  it gave 140,000 to 310,000; measured before 0.3.0, the first prompt of 4,096 tokens after the start took 0.71 to 0.73 s instead of 0.94 to 1.06, one of
  40,000 tokens 6.4 to 6.8 s instead of 6.7 to 7.4. Writing is as fast as before, and nothing changes on Windows. `rows::tests::drive` measures a drive.
  [Measurements](docs/bench-results/2026-12-22-iquants-on-main/README.md#the-table-on-the-ssd).

**New**
- Qwen4 files with experts in i-quants (GSQ-RCO) load: the experts in IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS or IQ3_S, another in every block, the large
  projections in Q4_K, Q5_K, Q6_K or IQ4_XS, the words in 16 bits, the draft head inside. Every expert takes 3.625 bits per weight in memory, and nothing is
  rounded but the experts of the draft head. Their word table for the layers (10.7 GiB in 4 bits, or 38.1 GiB in 16) stays on the SSD like any other.
  On the same Linux PC, 40,000 tokens are read at 6,400 to 6,500 per second, and 133 are written per second without guesses, 190 to
  290 with them. The kernels of the other files are the same; `iq-test` checks the new ones.
  On Windows one file was tried (IQ3_XXS): it works, but on an RX 7900 XTX it is not faster than `UD-Q3_K_XL` and less close to the 8-bit file
  ([comparison](docs/bench-results/2026-12-22-iquants-windows/README.md)).
  [More](docs/MODELS.md#qwen4-files-with-experts-in-i-quants-gsq-rco) · [measurements](docs/bench-results/2026-12-22-iquants-on-main/README.md).

The other files give the same texts at the same speed as with 0.4.0. Their benchmarks were therefore not repeated.

## 0.4.0 - 2026-12-22

**New**
- Qwen4 in 3 bits (`UD-Q3_K_XL`, 28.8 GiB), with `--model qwen4-3bit`. It is meant for smaller cards: with 12 and 16 GB it writes 31 and 14% faster than the 4-bit file and
  has room for two to three times longer chats, tried by limiting a bigger PC. With 24 GB it is hardly faster. It is a little less exact than the 4-bit file.
  Against Avalon with the same file, it writes 1.74 times as fast and reads 1.10 to 1.93 times as fast.
  [Speed and quality](docs/bench-results/2026-12-22-qwen4-3bit/README.md).

Nothing changes for the other files: the graphics card runs the same instructions for them as in 0.3.0. Their benchmarks were therefore not repeated.

## 0.3.0 - 2026-12-22

**Faster**
- Qwen4 no longer slows down with long prompts on RDNA 3 and 4: the 8-bit file reads 130,000 tokens at 6,967 instead of 5,954 tokens per second (+17%), as fast as
  32,768 tokens. Those are read 5% faster than before, 6% with the 4-bit file. [Why it slowed down](docs/bench-results/2026-12-22-long-prompts/README.md).
- NemoChonk reads long prompts 12% faster: 32,768 tokens at 5,253 instead of 4,697 tokens per second, 130,000 tokens at 4,940 instead of 4,412.
- Pictures are read faster: one of 1400 x 1000 pixels takes NemoChonk 2.0 instead of 4.0 seconds, Qwen4 0.75 instead of 1.2 and Muse Glimmer 1.8 instead of 2.2.

The answers stay the same: identical test texts with all three models on an RX 7900 XTX, and identical results of the picture readers. Writing speed has not changed.

**New**
- `search-test` checks the faster search of Qwen4, and `PYROCLAST_STAMPS=1` with `bench` shows how long the graphics card spends in each step.

**Known**
- The RDNA 4 code, tried on an RX 7900 XTX, writes other texts than the RDNA 3 code. That was already so in 0.2.2. The difference is as small as rounding makes it, but
  its cause has not been found.

## 0.2.2 - 2026-12-22

**Faster**
- Qwen4 writes 18 to 30% faster in fresh chats on cards with 12 to 20 GB when RAM is short: experts move to the card in several batches at once, and the card calculates some of those
  that are only in RAM itself, instead of waiting for the processor. Nothing changes where most experts fit on the card. `--belt` decides otherwise, `share-test` checks it.
  Tried by limiting a bigger PC: [measurements](docs/bench-results/2026-12-22-table-on-ssd/README.md).
- Qwen4 writes 3 to 5% faster, in 4 and in 8 bits: the gates of its mixers read their weights first and are split into smaller pieces. The text stays
  the same.
- NemoChonk writes up to 1% faster: the routed experts start while the block's attention or recurrence is still at work. The text stays the same.
- NemoChonk without thoughts (`reasoning_effort: none`) no longer reads thousands of tokens again for a follow-up question, only the last answer and the
  question: 0.13 to 0.23 s to the first token instead of 0.4 to 2.7 s. What the model reads is the same as before.
- Pyroclast times the processor at the start and gives a slower one less to do while a prompt is read. On an RX 7900 XTX that runs the RDNA 2 code with 16 GB,
  limited to 8 cores with AVX2, NemoChonk reads 2,000 to 4,000 tokens in about a fifth less time, with 4 cores in half the time. Nothing changes with a Ryzen 9
  9950X3D, or if `--prefill-cpu-cost` is set. [Measurements](docs/bench-results/2026-12-22-processor-timing/README.md).
- `--prefill-cpu-cost` and `--prefill-cpu-cost-1k` shift work from the processor to the graphics card while prompts are read, for PCs with a slower processor.
  By tuukka-miettinen (#20).
- The header of a model file is read past the Windows file cache. As long as the cache had something of the file, Windows did all other reads of it one by one.

**New**
- New model: Muse Glimmer 1.5 30B (Q4_K_M), with its DFlash2 draft model, tools, JSON, thinking and pictures. It needs a card with 24 GB. Start it with
  `--model muse`. [Benchmarks](docs/benchmarks/muse.md).
- Qwen4 for PCs with 32 GB of RAM: if RAM is short, its word table for the layers (10.7 GiB in the 4-bit file, 20.3 in the 8-bit one) stays on the SSD, and only the
  rows a token needs are read. With 25 GiB of RAM free, the 4-bit file
  now starts with a card of 12, 16 or 20 GB, where it did not before. The text is the same, and nothing changes with enough RAM. `--table` decides otherwise, `table-test` checks it. Tried by
  limiting a bigger PC: [measurements](docs/bench-results/2026-12-22-table-on-ssd/README.md). Asked for by tanzim-vibecoder (#29).
- RX 6000 cards (RDNA 2) are supported experimentally, with ordinary instructions in place of the matrix units they lack. The code for RDNA 3 and 4 is the same as before.
- First report from a real RX 6000 card: an RX 6800 XT with a Ryzen 7 5800X3D runs NemoChonk and 4-bit Qwen4. With the processor timed, it reads NemoChonk prompts at 1,574
  instead of 903 tokens per second. By maxrightgame (#26).
- A live display for Windows: a window with the speed, what limits it right now, the PC's load and temperatures, and what fills the graphics memory.
- Qwen4: `--ple FILE` takes the word table for the layers from a file of its own, for model files that come without one, or in place of the model's.
  Besides the model's own format it can be Q8_0 or BF16, and it can stay on the SSD like any other. [More](docs/MODELS.md#a-word-table-from-another-file). By noctrex (#28).
- Qwen4 files with NVFP4 experts, as they are made for the Ember engine (experts in NVFP4, the word table for the layers in FP8, everything else in
  Q8_0), are loaded: `--model` takes the file. With 32 GB of RAM most of their experts live in graphics memory alone. Tried with one finetune on
  one Linux PC with an RX 7900 XTX, not on Windows: [numbers](docs/bench-results/2026-12-22-nvfp4-kv-on-main/README.md). `nv-test` checks their kernels. By D4rkTT (#22).
- Qwen4: `--kv int8`, `--kv nvfp4` and `--kv q4_0` keep the context's keys and values in 8 or 4 bits instead of 16, so 1.7 or 2.6 times as many
  tokens fit on the card. This is not exact, and the first setting that gives up precision: only when asked for, and said at the start. With
  `int8` prompts are read as fast as before, in 4 bits 2 to 7% slower. `kv-test` and `attn-test --kv` check the kernels. By D4rkTT (#22).
- NemoChonk loads the official MXFP4 file from ggml-org, with the draft head that is built into it. Its 16-bit weights outside the experts are turned into
  Q8_0 while loading, the format they have in the MXFP4_MOE file; the experts stay as they are. By kpolo528491 (#14).
- NemoChonk loads Unsloth's UD-Q4_K_XL file: its eight small F32 matrices are turned into Q8_0, as they are in the MXFP4_MOE file. By noctrex (#12).
- `--bind` opens the server to the network, if you want that. `/status` and `/metrics` for dashboards. By kpolo528491 (#21).
- `--tailscale on` finds the name under which `tailscale serve` passes requests on. By tuukka-miettinen (#17).
- Proxies on this PC that pass on the address their client called are served; `--hosts` allows names as well. Web pages are still refused. After an idea
  by Tony Dwire (#6).
- `/health` answers with code 503 while the model loads, so llama-swap waits for it. The body still names engine and model. By noctrex (#10).
- The `timings` of an answer say how many tokens were guessed and how many of them were right (`draft_n`, `draft_n_accepted`), as llama.cpp does. By
  noctrex (#8).
- New page: [how exactly Pyroclast, Avalon and Strata calculate](docs/QUALITY.md), measured with Qwen4 against a full-precision reference.
- The start page is much shorter. The details have pages of their own in `docs`.

**Fixed**
- `--model` with a folder no longer takes a draft model (`mtp-*`, `dflash-*`) or a picture reader (`mmproj`) in it for a part of the model. With Muse Glimmer's folder,
  Pyroclast did not start.
- NemoChonk could read prompts wrongly when built with another compiler than ROCm 10.2's, such as LLVM 21: in the last, incomplete group of 16 earlier
  tokens. `tiles-test` finds it. Builds with ROCm 10.2 were not affected. By tuukka-miettinen (#15).
- Linux: HIP events are no longer recorded again while they are pending (#19), and `PYROCLAST_HUGEPAGES=1` asks for large memory pages, which shortens the
  start (#18). Runs with NemoChonk and Qwen4 on a Ryzen 7 5700X (#16). By tuukka-miettinen.
- Linux with several graphics cards: the memory that other programs use is that of the card Pyroclast runs on, not of the busiest one. By iojeda (#30).
- If a wrong calculation leaves no usable score for any token, the server says so in its log instead of stopping. By iojeda (#31).

## 0.2.0 - 2026-12-21

**Faster**
- NemoChonk reads prompts 16 to 25% faster: 4,011 to 4,791 instead of 3,452 to 3,855 tokens per second. More of its work now runs on the graphics
  card's matrix units.
- Qwen4 reads prompts of 8K tokens and more 2 to 5% faster.
- 8-bit Qwen4 fills the graphics card with the right experts sooner: the first chats after a start are written about 5% faster (`--swaps` is 32 there).

**New**
- PCs with little RAM: when RAM is short, experts that are in graphics memory are no longer kept in RAM as well. 4-bit Qwen4 runs with 32 GB of RAM and
  a 20 GB card (tried by blocking the rest of the test PC's RAM). `--ram` sets how much RAM to use.
- Picture readers (`mmproj`) in F16 work, not only those in BF16. A quantized one is reported at the start instead of failing at the first picture.
- `pyroclast --version`, and the version in `/health`.

**Fixed**
- The server could stop with "arena too small" when nearly all experts that may give way to a growing chat belonged to the draft head.

**Unchanged**
- Writing speed is the same within the usual variation (+2%, 0% and -1%), and so is reading 2K-token prompts with Qwen4 (-1%).
- Guessing ahead still leaves the text as it would have been without it.

## 0.1.0 - 2026-12-21

The first numbered version: NemoChonk Nano 95B and Qwen4 35B-A3B (4-bit and 8-bit) on RDNA 3 and, untested, RDNA 4; Windows and Linux; AVX-512 and AVX2;
pictures, tools, JSON schemas, thinking and penalties.
