# Quality: Pyroclast, Avalon and Strata

[← Start page](../README.md)

**In short:** all three engines predict text equally well with the same model file. Pyroclast stays closest to a full-precision calculation: with the
4-bit file it is almost as close as that calculation is to itself when it is cut into other blocks.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/quality-dark.svg">
  <img src="img/quality-light.svg" width="880" alt="Distance of Pyroclast, Strata and Avalon from a full-precision calculation. All numbers are in the tables below.">
</picture>

## The numbers

<!-- quality: filled in by tools/readme_art.py -->

**4-bit file (UD-Q4_K_XL)**

| Engine | | Distance | Same most likely token | Prediction of the real next token |
| --- | --- | ---: | ---: | ---: |
| Pyroclast | writing | 0.0058 ± 0.0005 | 1,476 of 1,500 (98.4%) | +0.0005 ± 0.0034 |
| Pyroclast | reading | 0.0064 ± 0.0006 | 1,477 of 1,500 (98.5%) | −0.0015 ± 0.0033 |
| Strata | 8-bit chat memory | 0.0109 ± 0.0010 | 1,468 of 1,500 (97.9%) | −0.0060 ± 0.0043 |
| Strata | 16-bit chat memory | 0.0105 ± 0.0009 | 1,476 of 1,500 (98.4%) | −0.0035 ± 0.0050 |
| Avalon | writing, 8/4-bit chat memory | 0.0407 ± 0.0035 | 1,419 of 1,500 (94.6%) | −0.0038 ± 0.0086 |
| Avalon | reading, 8/4-bit chat memory | 0.0188 ± 0.0015 | 1,444 of 1,500 (96.3%) | +0.0020 ± 0.0066 |
| Avalon | writing, 16-bit chat memory | 0.0133 ± 0.0009 | 1,455 of 1,500 (97.0%) | −0.0006 ± 0.0044 |
| Avalon | reading, 16-bit chat memory | 0.0132 ± 0.0013 | 1,460 of 1,500 (97.3%) | +0.0003 ± 0.0049 |
| *Full precision* | *another block size* | *0.0045 ± 0.0006* | *1,484 of 1,500 (98.9%)* | *+0.0018 ± 0.0032* |

**8-bit file (UD-Q8_K_XL)**

| Engine | | Distance | Same most likely token | Prediction of the real next token |
| --- | --- | ---: | ---: | ---: |
| Pyroclast | writing | 0.0051 ± 0.0006 | 1,476 of 1,500 (98.4%) | −0.0003 ± 0.0029 |
| Pyroclast | reading | 0.0071 ± 0.0011 | 1,471 of 1,500 (98.1%) | −0.0017 ± 0.0042 |
| Strata | 8-bit chat memory | 0.0132 ± 0.0013 | 1,455 of 1,500 (97.0%) | +0.0003 ± 0.0046 |
| Strata | 16-bit chat memory | 0.0129 ± 0.0010 | 1,450 of 1,500 (96.7%) | −0.0065 ± 0.0048 |
| Avalon | writing, 8/4-bit chat memory | 0.0277 ± 0.0028 | 1,422 of 1,500 (94.8%) | +0.0039 ± 0.0070 |
| Avalon | reading, 8/4-bit chat memory | 0.0238 ± 0.0034 | 1,445 of 1,500 (96.3%) | +0.0034 ± 0.0062 |
| Avalon | writing, 16-bit chat memory | 0.0096 ± 0.0009 | 1,457 of 1,500 (97.1%) | +0.0016 ± 0.0036 |
| Avalon | reading, 16-bit chat memory | 0.0112 ± 0.0016 | 1,459 of 1,500 (97.3%) | −0.0011 ± 0.0049 |

<!-- end of quality -->

- **Distance** compares the probabilities of all possible next tokens with those of the full-precision calculation (mean KL divergence, in nats). 0 is identical.
- **Same most likely token:** how often the engine's first choice is the one of the full-precision calculation.
- **Prediction of the real next token:** how much worse (+) or better (−) the engine predicts the text that really follows, in nats per token. No engine
  differs from full precision by more than chance here.
- **±** is the standard error over the 1,500 positions. The same setup of Strata measured twice gave 0.0107 and 0.0109.

## What the engines round

| | Pyroclast | Strata | Avalon |
| --- | --- | --- | --- |
| Memory of the chat (keys and values) | 16-bit | 8-bit in its own setup, 16-bit possible | 8- and 4-bit in our speed benchmarks, 16-bit possible |
| Numbers multiplied with the weights | 16-bit when reading on the graphics card, sums in 32-bit | partly 8-bit | 8-bit for most weights |

The weights are the same for all: whoever made the model file rounded them, and no engine can undo that. For comparison: the 4-bit and the 8-bit file agree on
the most likely next token [956 times in 1,000](MODELS.md#qwen4-35b-a3b).

## How it was measured

- **Reference:** the official llama.cpp on the processor, [changed](bench-results/2026-12-22-quality/llama-exact.patch) so that every matrix product uses
  32-bit numbers, with a 32-bit chat memory. It is not Pyroclast's code. It takes the rounded weights from the file as they are.
- **Texts:** C++ code and a manual from llama.cpp, and a chat that Qwen4 wrote with Avalon. Of each 3,990 tokens, the last 500 count.
- **Engines:** Pyroclast after version 0.2.0, Strata 0.2.37 (engine 0.1.89) and Avalon 9caf3ee2b, both official and unmodified, on the same RX 7900 XTX.
- **Writing** means one token after the other, **reading** means the whole text at once. Strata got one request per position, which reads the new part of the text.
- Guessing ahead was not part of it. It only decides how fast the tokens come.

## What this does not show

- It is one test on one PC, made by the author of Pyroclast. It measures how exactly an engine calculates, not how good the answers are.
- The texts are short. In long chats a coarser memory may matter more, or less.
- NemoChonk and Muse Glimmer were not measured.

[Script, raw scores and texts](bench-results/2026-12-22-quality/README.md)
