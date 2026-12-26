# Several agents at once

RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, 26 December 2026. One run each.

Each agent got a short question of its own and wrote 350 tokens. Tokens per second of all agents together, from sending the questions to the last answer's end:

| Agents | NemoChonk | Qwen4, 4-bit | Qwen3.8-Flash-Next |
| ---: | ---: | ---: | ---: |
| 1 | 145 | 198 | 64 |
| 2 | 204 | 299 | 77 |
| 4 | 262 | 361 | 82 |
| 6 | 281 | 422 | 79 |
| 8 | 269 | 390 | |

Output of the runs: [nemochonk.txt](nemochonk.txt), [qwen4-4bit.txt](qwen4-4bit.txt), [flash-next.txt](flash-next.txt).

**A real job.** opencode with 4-bit Qwen4 and `--slots 5`: a lead agent planned a browser game and started four helpers, each for its own files. All five wrote at the same time, at 411 tokens
per second in total and 81 to 83 each (read off the status window once, with 21,000 to 34,000 tokens in each chat). It measures the engine, not the game: in the game no ball was ever served.

**Why more agents are not always faster.** Different chats need different experts, so each added chat brings more work for the processor and the graphics card. From three agents on, guessing words ahead no
longer pays, so it is off then. At most six chats share a pass; with more, full groups take turns.

**What was checked**
- The same questions with one slot and with several give the same text, token for token: 4 of 4 and 8 of 8 with 4-bit Qwen4, 6 of 6 with its word table on the SSD. Qwen3.8-Flash-Next: 4 of 4 with
  `PYROCLAST_SHARE=0`, which fixes whether the card or the processor calculates an expert. Without that its text can also differ between two runs of a single chat.
- `chats-test`: the passes for several chats give the same bits as single passes, on all three models.
- One slot against the version before (4-bit Qwen4): the same six texts, speeds within 1 to 2%.
- `tools/server_test.py`: separate streams, tool calls and pictures side by side, hanging up in the middle, long chats, and chats that together outgrow the graphics memory.

Measured only on this card.
