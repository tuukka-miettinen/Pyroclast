# Qwen4 35B-A3B: Pyroclast and Avalon side by side on the same PC, 2026-12-21

BetterBench v26.12.2.2 `--quick` (corpus v1.0, hash `e332dceff176d033`): 1 warm-up and 5 measured passes per task, temperature 0.7, a
unique start for every prompt so that nothing comes from a cache. All requests succeeded. Avalon ran first, Pyroclast right after it.

## Results

Writing, tokens per second (median of 5 passes):

| Task | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| Math | 199.9 | 130.6 | 1.53x |
| Summary | 193.8 | 115.9 | 1.67x |
| File edit | 187.1 | 117.0 | 1.60x |
| Code | 175.8 | 122.2 | 1.44x |
| JSON | 169.9 | 123.2 | 1.38x |
| Reasoning | 161.7 | 107.0 | 1.51x |
| Prose | 155.3 | 106.5 | 1.46x |
| Chat | 149.2 | 101.1 | 1.47x |
| **Weighted average** | **172.0** | **115.8** | **1.49x** |

Weights: code 30%, reasoning 20%, prose 15%, JSON 15%, file edit 10%, summary 10%; math and chat do not count.
Weighted time to the first token: 175 ms against 485 ms.
Answers stopped by the length limit: Pyroclast 30 of 40, Avalon 29 of 40.

Range of the 5 passes:

| Task | Pyroclast | Avalon |
| --- | ---: | ---: |
| Math | 178 to 209 | 127 to 133 |
| Summary | 159 to 209 | 113 to 120 |
| File edit | 164 to 192 | 109 to 122 |
| Code | 166 to 186 | 116 to 126 |
| JSON | 165 to 184 | 112 to 133 |
| Reasoning | 143 to 191 | 101 to 130 |
| Prose | 150 to 163 | 105 to 114 |
| Chat | 141 to 172 | 99 to 107 |

Reading, prompt tokens per second (`prompt_tokens / time to first token`, median of 8; real prompt lengths about 1.5K, 6.0K, 11.8K, 23.6K):

| Prompt | Pyroclast | Avalon | Pyroclast against<br>Avalon |
| --- | ---: | ---: | ---: |
| 2K tokens | 4,435 | 949 | 4.67x |
| 8K tokens | 5,338 | 3,150 | 1.69x |
| 16K tokens | 5,662 | 5,474 | 1.03x |
| 32K tokens | 5,680 | 6,039 | 0.94x |

Range of the 8 prompts:

| Prompt | Pyroclast | Avalon |
| --- | ---: | ---: |
| 2K tokens | 4,371 to 4,465 | 910 to 975 |
| 8K tokens | 5,197 to 5,378 | 3,096 to 3,183 |
| 16K tokens | 5,622 to 5,717 | 5,330 to 5,534 |
| 32K tokens | 5,656 to 5,711 | 5,948 to 6,114 |

At 16K tokens the two are about equal, at 32K Avalon is ahead.

## Settings

- PC: Radeon RX 7900 XTX 24 GB with a lowered power limit, Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2.
- Model, both: `Qwen4-35B-A3B-UD-Q8_K_XL` (Unsloth, two files, 58.0 GiB) with the draft head `mtp-Qwen4-35B-A3B-Q8_0.gguf`.
- Pyroclast: commit `d915f3f`, `pyroclast serve` without further options. 5,008 of 10,240 experts in graphics memory at the start.
- Avalon: [freriadoc/Avalon](https://github.com/freriadoc/Avalon) at `2d0c982a4`, built with ROCm 10.2, started as it is used every day on this PC:
  `-c 524288 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 --spec-type draft-mtp --spec-draft-n-max 2 -ubd 1024
  -ctkd q8_0 -ctvd q8_0 --mmproj ...`
- Three test chats, with thinking, tools and tool results, gave the same prompt text in both engines.

## Caveats

- Five passes per task is a quick look, not a verdict. Differences of a few percent mean nothing.
- **Different precision for the memory of the chat:** Avalon keeps it in 8 and 4 bits (`-ctk q8_0 -ctv q4_0`), Pyroclast in 16.
- **Different features loaded:** Avalon had its picture reader on the graphics card (about 0.9 GB), Pyroclast has none for Qwen4.
- Avalon was not tuned for this test; other settings may be faster.
- With the power limit as it was the day before, Avalon read 6,384 tok/s at 32K tokens in the same test, against 6,039 here.

## Files

`pyroclast-*.json` and `avalon-*.json` are BetterBench's own results for writing and reading, `config.json` is the configuration used.
