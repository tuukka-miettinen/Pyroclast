# Qwen4 35B-A3B files in any common format

RX 7900 XTX (24 GB, Windows 11), Ryzen 9 9950X3D, 96 GB of RAM, `--reserve` as by default, 26 December 2026. One run each.

## A real finetune

`OpenUncensored_Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf` by bartowski (37.3 GB, SHA-256 checked): five kinds of experts, gate and up of different formats in some layers, word
table in Q5_0, draft head inside. Pyroclast 0.5.12 refused it.

| `pyroclast bench` | The finetune | UD-Q4_K_XL, its own kernels |
| --- | ---: | ---: |
| Reads 4,096 tokens, second and third round | 7,169 and 7,236 tok/s | 7,165 and 7,127 tok/s |
| Writes without guesses (`same`, mean of six) | 161 tok/s | 162 tok/s |
| Writes with guesses, three rounds | 405, 238, 268 tok/s | 367, 258, 370 tok/s |
| Experts on the card, of 10,240 | 8,548 | 7,184 |
| Ready after | 12.7 s | 13.3 s |

How fast it writes with guesses depends on how many are right, and so on the text: the two models write different ones.

- `same --at 900,5000 --n 150` at temperatures 0, 0.7 and 1: the text is the same with and without guesses, 150 of 150 tokens in all six cases.
- `check --at 60,3000 --n 12`: writing and reading agree on the best token 24 of 24 times (mean KL 0.00034 and 0.000001); passes of 2 to 6 tokens are the same to the last bit.
- `table-test`: the same bits from the table in RAM and on the SSD.
- Five questions with known answers over the server: all right.

## The general kernels against the special ones

UD-Q4_K_XL through both (`PYROCLAST_ANY=1` for the general ones):

| | Special | General, first version | General now |
| --- | ---: | ---: | ---: |
| Reads 4,096 tokens, second and third round | 7,165 and 7,127 | 6,903 and 6,946 | 7,166 and 7,245 tok/s |
| Writes without guesses, mean of six | 161.5 | 149 | 160.7 tok/s |

UD-Q8_K_XL the same way, two runs each in turns, `same --at 900,5000 --n 100`: it writes 99.8 and 100.3 tok/s with its own kernels and 99.3 and 99.8 with the general ones. That
matters for plain Q8_0 files, which take the general ones: 17 of the files below have all experts in 8 bits but small matrices that the 8-bit kernels do not know.

The first version looked up the format for every block of 32 weights. Now it is chosen once before each loop. With guesses a step takes about 1.5% longer than with the special
kernels, estimated from steps of different length.

`kq-test` compares the general kernels with plain arithmetic in f64: 25 mixes of formats for the experts, among them pairs that no known file has, the ten formats for other
matrices, F16 and BF16 for shared experts, 13 formats for words. Writing is within 2e-7, reading, which works with 16-bit weights, within 4e-4.

## Other files

The headers of 104 files of 35B-A3B on Hugging Face went through the loader's own rules, without their weights: 101 fit, 13 of them only with a word table from another file.
Three do not: one has IQ1_M and IQ2_XS experts in a mix that the i-quant kernels do not take, one a word table in Q2_0, one an expert matrix in F16. These files were not run.

## The files that worked before

Their GPU code is unchanged: the machine code of all 143 earlier code files is the same for every chip, but for `p_find*` on RX 9000, which varies from one compile to the next.
`same --at 900,5000 --n 100`: UD-Q4_K_XL, UD-Q8_K_XL, UD-Q3_K_XL and Unbound Q4_K_M write the same text with and without guesses in all 24 cases. Qwen3.8-Flash-Next did in five of six; in one the
first run left the text of the two later ones after 14 tokens. 36 more runs, half of them with the version before, did not show it again. It reads 32,768 tokens at 1,637 tok/s (before: 1,636).
