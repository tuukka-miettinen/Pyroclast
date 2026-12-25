# NemoChonk: faster first words and better guesses (#68)

RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11. Before: 19f3135 (0.5.11 and what came after it). After: with
[#68](https://github.com/AlienTekOrigin/Pyroclast/pull/68) by CodeXTF2, and the wider search of the draft head only on cards with more than 18 GB.

## Writing speed

`tune --n 200 --to 0.35,0.35,0.35`: four short chats of 200 tokens, three rounds after each start, starts of both versions in turn. The model's folder held no
`nemochonk.eprof`. 16 GB is the same card with `--card 16`, not a real one. Tokens per second:

| Card | Starts of each | Round | Before | After |
| --- | ---: | --- | ---: | ---: |
| 24 GB | 1 | first | 161.7 | 168.0 |
| 24 GB | 1 | second and third | 166.8 | 169.8 |
| 16 GB | 2 | first | 137.4 | 142.9 |
| 16 GB | 2 | second and third | 145.0 | 144.2 |

#68 as submitted, whose code for 24 GB cards does the same, two starts of each with two rounds: first round 158.2 before and 170.4 after, second round 165.6 and 169.9.
With 16 GB it wrote 142.1 instead of 146.4 in the second and third round, because its copy of the output head takes the place of 64 experts. So smaller cards go without that copy.
With 12 GB (simulated) it was level: 119.2 and 118.8.

Reading 4,096 tokens: 5,157 before, 5,142 tokens per second after (as submitted).

## Checks

- The changed kernels give the same scores to the last bit: the old program with the new kernels, 400 positions, read as a prompt and token by token, with experts that stay where they are (`--swaps 0`).
- Between the versions a text can still differ, as it does with another `--reserve`: other experts are on the card, and card and processor round differently.
- As submitted: `same --at 5000`: 200 of 200 tokens identical with and without guesses at three temperatures. `check` at 60, 3,000 and 20,000: identical to the last bit for 2 to 8 tokens per pass.
- The version here: `tools/server_test.py` 49 of 49.
- No kernel spills registers on gfx1030, gfx1100 or gfx1201. Not run on a real RDNA 2 or RDNA 4 card.
