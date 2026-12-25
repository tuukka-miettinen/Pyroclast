# Version 0.5.10: checks

[← Changelog](../../../CHANGELOG.md)

This version changes the server, the start and the build, not how a model is calculated. RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, 25 December 2026.

- **Code for the graphics card:** all 11 files for `gfx1100` have the same machine code as in 0.5.9.
- **Unit tests:** 146 pass. The versions for Linux, RDNA 2 and RDNA 4 build; Linux and real RDNA 2 or 4 cards were not tried.
- **Draft heads in Q4_0** ([#54](https://github.com/AlienTekOrigin/Pyroclast/issues/54)): with a head converted from the Q8_0 one, 0.5.9 stops with the reported error and 0.5.10 starts. `check` is identical to the last bit for 2 to 6 tokens
  per pass, and `same` finds 6 of 6 texts identical with and without guesses.

**Speed**, `bench --pp 8000 --tg 256` with the same text, three rounds each:

| | | 0.5.9 | 0.5.10 |
| --- | --- | ---: | ---: |
| NemoChonk | reads | 5,244 / 5,421 / 5,365 tok/s | 5,285 / 5,420 / 5,347 tok/s |
| | writes | 164 / 201 / 232 tok/s | 163 / 200 / 232 tok/s |
| Qwen4, 4-bit | reads | 7,094 / 7,480 / 7,454 tok/s | 7,132 / 7,471 / 7,486 tok/s |
| | writes | 380 / 269 / 344 tok/s | 379 / 271 / 345 tok/s |

**Server test** (`tools/server_test.py`, now also with the Responses API and the limit for thoughts):

| | |
| --- | --- |
| NemoChonk; Qwen4, 4-bit | all checks passed |
| Qwen3.8-Flash-Next with the Q4_0 head | all but one: a long answer differed in a few words when the chat was read again. The same happened without switching chats, and not with the usual Q8_0 head in three documents. Which experts lie in graphics memory changes meanwhile, and processor and card round differently in the last bit |
| Muse Glimmer, INT4 | all but one: asked to ignore a long list and count to 250, it repeats the list instead. 0.5.9 gives the same answer, word for word |
