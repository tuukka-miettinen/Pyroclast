# Copying code: 0.5.4 against 0.5.3

Coding tools show the model a file with line numbers (`12: let x = 1;`). The model writes the code back without them. Until 0.5.3 Pyroclast looked for
repeated text only in the chat as it stands, so every copy broke off at the end of a line. Since 0.5.4 it also keeps every numbered file without its
numbers and guesses from that. Qwen4 also checks up to six tokens per pass instead of four, on cards with 22 GB or more.

Guesses never change an answer: a guess counts only if it is the very token the model picks itself.

## Speed

Tokens per second while writing, one run each, on 2026-12-23. Six requests the way opencode sends them, about real files of this project.

| Task | Qwen4 4-bit | Qwen4 8-bit | NemoChonk | Muse Glimmer INT4 |
| --- | ---: | ---: | ---: | ---: |
| one small edit | 275 → 304 (+10%) | 175 → 183 (+5%) | 184 → 188 (+2%) | 330 → 348 (+5%) |
| several edits in one file | 318 → 350 (+10%) | 209 → 224 (+7%) | 159 → 163 (+3%) | 316 → 309 (−2%) |
| a whole file through the write tool | 326 → 403 (+24%) | 213 → 259 (+21%) | 226 → 258 (+14%) | 263 → 298 (+14%) |
| a whole file in the chat | 335 → 459 (+37%) | 217 → 279 (+29%) | 266 → 309 (+16%) | 306 → 426 (+39%) |
| asks for files first (20 to 130 tokens) | 277 → 273 (−1%) | 121 → 129 (+7%) | 164 → 156 (−5%) | 280 → 260 (−7%) |
| explains code in words | 247 → 240 (−3%) | 168 → 173 (+3%) | 156 → 157 (+1%) | 108 → 108 (0%) |
| **all six together** | **312 → 376 (+20%)** | **205 → 237 (+16%)** | **220 → 239 (+8%)** | **255 → 292 (+14%)** |

- The gain is in long copies. Explanations and ordinary chats are as fast as before.
- The answers differ a little between the versions (temperature 0.6), so a few percent mean nothing, least of all in the short ones.
- The files with 3 bits, Unbound and the other Muse Glimmer were checked for identical texts, but not timed on these tasks.

## With version 0.5.5

0.5.5 [writes a little faster in general](../v0.5.5/README.md). The same six tasks, 0.5.3 against 0.5.5, one run each on the same day:

| Task | Qwen4 4-bit | Qwen4 8-bit | NemoChonk |
| --- | ---: | ---: | ---: |
| one small edit | 275 → 314 (+14%) | 175 → 186 (+6%) | 184 → 195 (+6%) |
| several edits in one file | 318 → 358 (+13%) | 209 → 217 (+4%) | 159 → 173 (+9%) |
| a whole file through the write tool | 326 → 444 (+36%) | 213 → 267 (+25%) | 226 → 258 (+14%) |
| a whole file in the chat | 335 → 462 (+38%) | 217 → 288 (+32%) | 266 → 292 (+9%) |
| asks for files first (20 to 70 tokens) | 277 → 229 (−18%) | 121 → 132 (+9%) | 164 → 156 (−4%) |
| explains code in words | 247 → 246 (0%) | 168 → 175 (+4%) | 156 → 160 (+3%) |
| **all six together** | **312 → 379 (+21%)** | **205 → 243 (+19%)** | **220 → 236 (+7%)** |

Against 0.5.4 the six together are +1%, +2% and −1%. The answers are not the same texts as before, so differences this small mean nothing. Muse Glimmer was not run again: nothing changed for it.

## Checks

- `same` (200 tokens, Muse Glimmer 100, at temperature 0, 0.7 and 1): identical with and without guesses for all seven model files, on an imitated
  12 GB card (`--card 12 --ram 23`), and with the code for RDNA 2 and RDNA 4 (`as-rdna2`, `as-rdna4`) on this card.
- `check` with 4-bit Qwen4: passes of 2, 3, 4, 5 and 6 tokens give the same numbers as single tokens, to the last bit.
- First token in a chat of 78,000 tokens full of numbered files, 4-bit Qwen4, median of six follow-up questions: 110 ms before, 111 ms now.
- Imitated smaller cards, 4-bit Qwen4 in ordinary chats: 163.5 → 163.0 tokens per second with 12 GB (`--card 12 --ram 23`), 197.9 → 198.4 with 16 GB
  (`--card 16`), with the same chunk size, context and number of experts in graphics memory as before.
- `tools/server_test.py`: all 40 checks with 4-bit Qwen4 and NemoChonk, 39 with Muse Glimmer INT4 (the known one: it repeats a list instead of counting).

## Setup

Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2, default settings. The JSON files hold every answer with its timings.
To repeat it, start a server and run `python coding.py OUT.json` in this folder.
