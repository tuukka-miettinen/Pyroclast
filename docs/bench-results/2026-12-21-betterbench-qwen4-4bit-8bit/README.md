# Qwen4 35B-A3B in 4 and 8 bits: Pyroclast and Avalon side by side on the same PC, 2026-12-21

BetterBench v26.12.2.2 `--quick` (corpus v1.0): 1 warm-up and 5 measured passes per task, temperature 0.7, a unique start for every prompt so
that nothing comes from a cache. All requests succeeded. Order: Pyroclast 4-bit, Pyroclast 8-bit, Avalon 8-bit, Avalon 4-bit.

## 4-bit (UD-Q4_K_XL)

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Math | 320.4 | 177.4 | 1.81x |
| File edit | 306.5 | 162.1 | 1.89x |
| JSON | 300.7 | 173.8 | 1.73x |
| Reasoning | 284.0 | 139.6 | 2.03x |
| Summary | 278.6 | 165.9 | 1.68x |
| Code | 257.9 | 164.7 | 1.57x |
| Chat | 223.4 | 133.4 | 1.67x |
| Prose | 221.9 | 137.5 | 1.61x |
| **Weighted average** | **271.1** | **156.8** | **1.73x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 5,463 | 1,598 | 3.42x |
| 8K tokens | 6,474 | 4,693 | 1.38x |
| 16K tokens | 6,743 | 4,388 | 1.54x |
| 32K tokens | 6,664 | 5,271 | 1.26x |

Weighted time to the first token: 131 ms against 171 ms.

## 8-bit (UD-Q8_K_XL)

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Summary | 211.3 | 119.9 | 1.76x |
| Math | 209.7 | 136.6 | 1.54x |
| File edit | 195.0 | 126.6 | 1.54x |
| Code | 193.1 | 126.3 | 1.53x |
| JSON | 184.0 | 129.2 | 1.42x |
| Reasoning | 182.3 | 122.8 | 1.48x |
| Chat | 166.5 | 106.2 | 1.57x |
| Prose | 162.1 | 106.6 | 1.52x |
| **Weighted average** | **186.9** | **122.5** | **1.53x** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,859 | 956 | 5.08x |
| 8K tokens | 5,863 | 3,174 | 1.85x |
| 16K tokens | 6,288 | 5,787 | 1.09x |
| 32K tokens | 6,268 | 6,354 | 0.99x |

Weighted time to the first token: 168 ms against 468 ms.

Weights: code 30%, reasoning 20%, prose 15%, JSON 15%, file edit 10%, summary 10%; math and chat do not count.

## Range of the passes

Writing:

| Task | Pyroclast 4-bit | Avalon 4-bit | Pyroclast 8-bit | Avalon 8-bit |
| --- | ---: | ---: | ---: | ---: |
| JSON | 283 to 330 | 170 to 183 | 156 to 197 | 112 to 136 |
| File edit | 279 to 311 | 158 to 183 | 184 to 211 | 119 to 132 |
| Math | 283 to 346 | 171 to 181 | 186 to 217 | 131 to 138 |
| Code | 234 to 289 | 147 to 171 | 180 to 199 | 117 to 130 |
| Summary | 265 to 299 | 140 to 174 | 186 to 248 | 111 to 143 |
| Prose | 209 to 234 | 128 to 148 | 156 to 175 | 104 to 119 |
| Reasoning | 218 to 311 | 133 to 178 | 146 to 205 | 107 to 136 |
| Chat | 208 to 246 | 130 to 144 | 138 to 180 | 99 to 109 |

Reading:

| Prompt | Pyroclast 4-bit | Avalon 4-bit | Pyroclast 8-bit | Avalon 8-bit |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 5,112 to 5,784 | 1,579 to 1,644 | 4,554 to 5,029 | 938 to 976 |
| 8K tokens | 6,407 to 6,620 | 3,354 to 4,784 | 5,800 to 5,919 | 3,074 to 3,224 |
| 16K tokens | 6,649 to 6,761 | 4,322 to 4,475 | 5,847 to 6,317 | 5,677 to 5,880 |
| 32K tokens | 6,610 to 6,679 | 5,215 to 5,364 | 6,242 to 6,309 | 6,256 to 6,403 |

## Settings

- PC: Radeon RX 7900 XTX 24 GB with a lowered power limit, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
- Model files, both engines: Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL` and `Qwen4-35B-A3B-UD-Q8_K_XL`.
- Pyroclast: commit `dc9d766`, `pyroclast serve` without further options. It uses the draft head inside the 4-bit file, and `mtp-Qwen4-35B-A3B-Q8_0.gguf`
  with the 8-bit file.
- Avalon: [freriadoc/Avalon](https://github.com/freriadoc/Avalon) at `2d0c982a4`, built with ROCm 10.2, started as it is used every day on this PC, with
  `mtp-Qwen4-35B-A3B-Q8_0.gguf` for both files:
  `-c 524288 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 --spec-type draft-mtp --spec-draft-n-max 2 -ubd 1024
  -ctkd q8_0 -ctvd q8_0 --mmproj ...`

## Caveats

- Five passes per task is a quick look, not a verdict. Differences of a few percent mean nothing.
- **Different precision for the memory of the chat:** Avalon keeps it in 8 and 4 bits (`-ctk q8_0 -ctv q4_0`), Pyroclast in 16.
- **Pictures:** Avalon keeps its picture reader on the graphics card (about 0.9 GB). Pyroclast borrows graphics memory only while it reads a picture.
- Avalon was not tuned for this test, and its settings were chosen for the 8-bit file; other settings may be faster.

## Files

`pyroclast-*.json` and `avalon-*.json` are BetterBench's own results for writing and reading, `config.json` is the configuration used.
