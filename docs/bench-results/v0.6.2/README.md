# Version 0.6.2 against 0.6.1

RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, 26 December 2026. NemoChonk is the MXFP4 file.

## NemoChonk writes 2% faster

`tune --set bar --to 0.25,0.25,0.25,0.25,0.25`: four ordinary chats per round, five rounds per start, started in the order 0.6.1, 0.6.2, 0.6.2, 0.6.1.

| | Rounds, tok/s | Mean |
| --- | --- | ---: |
| 0.6.1 | 164.8, 165.9, 164.6, 165.2, 162.5, 158.9, 163.2, 169.2, 165.5, 162.7 | 164.3 |
| 0.6.2 | 167.8, 167.5, 170.2, 165.8, 166.2, 167.3, 170.6, 167.9, 167.7, 168.6 | 168.0 (+2.3%) |

Reading 8,192 tokens is the same: 4,997 to 5,082 against 5,001 to 5,048 tok/s, four rounds each.

`same` at 900 and 5,000 tokens: 150 of 150 tokens identical with and without guesses, at temperature 0, 0.7 and 1. Five of the six texts are the same as those of 0.6.1. The sixth differs because it depends on
which experts lie on the card: with the same number there, both versions write the same.

## The search in very long chats

[#86](https://github.com/AlienTekOrigin/Pyroclast/issues/86). The search needs memory for at least 64 new tokens at once. Prompts of up to 2,048 tokens have 64 MiB for it, too little from 162,817 tokens on. Now fewer are
searched at once if they do not fit, and part of the data goes into a second buffer that is idle at that time.

| Check | Result |
| --- | --- |
| Layout for all sizes of a prompt and chats up to 1,048,576 tokens, by calculation (a new unit test) | never past the end; the old formula fails the test |
| `tiles-test`: the same lists as the search without the shortcut, also with split rows, 9 to 128 tokens | pass |
| A chat of 320,000 to 337,000 tokens with 37 short questions, every list compared with the plain search | 1,640,120 lists, none differs |
| The same at 180,000 tokens with a scratch made smaller on purpose, so that all rows are split | 458,752 lists, none differs |
| Seven questions 320,000 tokens deep, against `PYROCLAST_SEARCH=whole` | the same answers, 0.30 to 0.61 s each, as fast |

## Muse Glimmer with old parts of the chat in RAM

INT4, `bench --pp 45000 --tg 256 --ctx 262144`, one round each. This version, tokens per second:

| | Reads | Writes |
| --- | ---: | ---: |
| off (as before) | 1,324 | 151 |
| `--kv-spill 3` | 1,310 | 150 |
| `--kv-spill 3 --kv-window 8` | 1,281 | 141 |

0.6.1 read 1,237 and wrote 115 in its one round, with another chunk size and other guesses. That is no measured gain: nothing was changed for runs with the option off.

`tools/server_test.py` with `--kv-spill 3 --kv-window 8`: 46 checks pass. "context grows while writing" fails, as it does with this file without the option.
