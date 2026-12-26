# NemoChonk Nano 95B files in any common format

RX 7900 XTX (24 GB, Windows 11), Ryzen 9 9950X3D, 96 GB of RAM, 26 December 2026. One run each. No finetune in other formats was run yet: what follows was done with the listed file.

## The same model in other formats

`PYROCLAST_ANY=mix` turns the MXFP4 experts into five mixes of MXFP4, Q5_0 and Q8_0, another one in every layer, without changing a number, and takes the general kernels.
So the text must stay the same, up to rounding in the last bits. `same --at 900,5000 --n 100`:

| | Its own kernels | General kernels (`PYROCLAST_ANY=1`) | General kernels, experts in five mixes |
| --- | ---: | ---: | ---: |
| Experts in RAM | 46.2 GiB | 46.2 GiB | 56.5 GiB |
| Experts on the card, of 14,336 | 4,257 | 4,257 | 3,379 |
| Writes without guesses, six texts | 125 to 133 tok/s | 121 to 129 tok/s | 113 to 117 tok/s |
| Text | | the same in 6 of 6 | the same in both at temperature 0 |
| Text with guesses against without | the same | the same | the same |

The mixed one is slower because its experts are 22% larger and fewer of them are on the card. Files that load today keep their own kernels, so the 2 to 3% of the middle column are theirs only for comparison.

## Every format by itself

`any-test` and `beside-test` compare the kernels with plain arithmetic in f64 for every format of the first and the second matrix of an expert: 700 checks, all right, in the RDNA 2, 3 and 4
versions of the code, on an RX 7900 XTX. Writing is within 5e-7, reading, which works with 16-bit weights, within 5e-4.

Microseconds for a layer's experts, first and second matrix (kernels alone):

| Experts | Writing one token | A prompt, 16 groups |
| --- | ---: | ---: |
| MXFP4, its own kernels | 24.2 + 15.1 | 145 + 178 |
| MXFP4, general | 23.1 + 15.7 | 144 + 180 |
| IQ3_S | 27.8 + 17.4 | |
| Q3_K | 25 + 17.8 | |
| IQ4_XS | 30 + 18.3 | |
| Q4_K | 26.7 + 18.1 | 139 + 201 |
| Q6_K | 39.4 + 20.5 | 142 + 222 |
| Q8_0 | 43.7 + 37.3 | 144 + 192 |

One expert on one thread of the processor, in microseconds: MXFP4 54 to 63 + 11, IQ3_S 70 + 10, Q4_K 68 + 12, IQ4_XS 71 + 13, Q3_K 99 + 12, Q8_0 97 + 14, Q5_K 135 + 20, Q6_K 158 + 21.
The conversion of the scales became faster for all files with K formats: 4-bit Qwen4 writes about 2% faster, with the same text.

## Other files

The headers of 75 files on Hugging Face went through the loader's own rules, without their weights: 39 fit, 16 of them with the kernels for MXFP4 and 23 with the general ones. The other 36 have experts
or other matrices in IQ1, IQ2, IQ3_XXS, IQ4_NL or FP8. These files were not run.

## The files that worked before

The machine code of all 156 earlier code files is the same for every chip, but for `p_find*` on RX 9000, which varies from one compile to the next, and for Qwen4's general kernels, which no version has had yet.
