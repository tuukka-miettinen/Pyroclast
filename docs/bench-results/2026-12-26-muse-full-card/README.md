# Muse Glimmer on a full card

Reported in [#79](https://github.com/AlienTekOrigin/Pyroclast/issues/79): on a 24 GB card with Windows, pictures took ten times as long with the Unbound Q4_K_M file. It happened here as well.

RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, ROCm 10.2. Other programs held 2.2 GiB of the card. Muse Glimmer 1.5 30B Unbound Q4_K_M with its Q4_0 draft model and BF16 picture reader.

## Why

All of the model lies on the card. The chat's memory came last, in one piece. If it did not fit, Windows put the whole piece into system RAM without an error, and pictures are read in that piece.

Now a picture is read where the first 1.2 GiB of the weights lie. These come first and stay on the card. They come back from a copy in RAM afterwards. The chat's memory is in 26 pieces, and only those that do not fit are moved.

## Pictures

Time for the whole request, four tokens of answer, one start per column. The reader itself is loaded with a small picture first.

| Picture | `--ctx 73728`, before | `--reserve 2.5`, before | `--ctx 73728`, now | `--reserve 3.5`, now |
| --- | ---: | ---: | ---: | ---: |
| 832 x 1472 | 19.35 s | 18.82 s | 2.56 s | 2.52 s |
| 1512 x 1512 | refused | 51.25 s | 5.53 s | 5.48 s |
| 2048 x 2048 | refused | 91.36 s | 9.70 s | 9.71 s |
| Memory in use on the card after the start | 22.56 GiB | 22.54 GiB | 23.47 GiB | 23.58 GiB |

## Text

`bench --tg 256`; both builds took turns.

| File, prompt | Reads, before | Reads, now | Writes, before | Writes, now |
| --- | ---: | ---: | ---: | ---: |
| Unbound Q4_K_M, 40,000 tokens, one round | 1,179 tok/s | 1,276 tok/s | 85.4 tok/s | 124.5 tok/s |
| INT4, 8,000 tokens, two rounds (all of it fits) | 1,516 and 1,524 | 1,526 and 1,525 | 193.7 and 166.7 | 192.9 and 165.7 |

## The same answers

At temperature 0 the old and the new build wrote the same: 300 tokens of text, two descriptions of pictures in one chat, a question about the first of them, and the text once more after the pictures. That was
checked with the Unbound Q4_K_M and the 3-bit IQ3_XXS file.
