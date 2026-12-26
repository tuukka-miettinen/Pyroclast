# NemoChonk: faster search in very long chats

RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11. Before: 8984cd6. One run each.

## One growing chat

Source code of Python's library as text, `--ctx 600000`; at each length a question in Russian and one for Python code, up to 511 tokens each, temperature 0.

| New part of the chat | Reading before | Reading now | | Writing code before | now |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 to 114,000 tokens | 5,076 tok/s | 4,975 tok/s | −2% | 163.8 tok/s | 163.3 tok/s |
| 114,000 to 284,000 | 4,085 | 4,375 | +7% | 150.0 | 147.8 |
| 284,000 to 452,000 | 3,123 | 3,852 | +23% | 130.1 | 131.9 |
| 452,000 to 574,000 | 2,672 | 3,418 | +28% | 122.6 | 120.5 |

The code for writing did not change, and up to 131,072 tokens neither did that for reading. In the second run another program held more of the card's memory: 4,102 instead of 4,262
experts were in it at the start, which costs a little of everything.

## Why it slowed down

Time per 16,384 tokens in one text of 450,000 tokens (`PYROCLAST_STAMPS=1`, `bench --pp 450000 --tg 0`), in ms, before the change:

| Starting at | 16K | 65K | 131K | 212K | 294K | 376K | 425K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All steps | 3,154 | 3,481 | 3,786 | 4,139 | 5,091 | 5,500 | 5,664 |
| of these, the search for the best 2,048 positions | 130 | 339 | 626 | 1,125 | 1,895 | 2,467 | 2,627 |
| the same search now | 128 | 325 | 522 | 734 | 944 | 1,182 | 1,397 |

The whole text took 102.2 instead of 120.4 s. The new search starts at 131,072 tokens; at 65,536 a first version of it was slower than the old one.

## How it works (`kernels/search.h`)

1. Score every 16th position and take the 2,048th best of those. At least 2,048 positions reach that limit, so nothing below it can be among the best 2,048.
2. Score all positions and keep only those that reach the limit, each part of the chat in its own place with room for all of it: nothing can overflow.
3. Pick the best 2,048 among the kept ones, by the same rules for equal scores.

Up to 512 tokens search at once, because every launch has a fixed cost, and groups that start one after another use the same keys, which are still in the cache then.

## Checks

- `tiles-test`: the same lists as the old search at 70,001, 131,072, 261,144 and 262,144 positions, with equal scores and rows of only negative weights; also with `--features as-rdna4` and `as-rdna2`.
- The scores of the last 300 of 210,000 tokens (`logits --swaps 0`), old against new search: identical to the last bit.
- `tools/server_test.py`: 49 of 49. All 195 existing kernels of NemoChonk compile to the same code on gfx1100.
- Not run on a real RDNA 4 card. `PYROCLAST_SEARCH=whole` brings the old search back for comparing. RDNA 2 keeps the old search.
