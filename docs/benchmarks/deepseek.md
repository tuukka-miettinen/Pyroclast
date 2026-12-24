# DeepSeek V4.1 Flash: benchmarks

[← All models](../BENCHMARKS.md)

The 2-bit file (GSQ-RCO IQ2_XXS) with its draft model, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D, 96 GB of RAM and a WD_BLACK SN850X. The model is larger
than graphics memory and RAM together: a third of its experts and its word table stay on the SSD, so the drive matters. There is no comparison: Avalon
(24 December 2026) does not know this kind of model and stops with "unknown model architecture: 'deepseek41'".

<!-- deepseek: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| File edit | 52.8 |
| Math | 52.3 |
| JSON | 50.7 |
| Summary | 49.0 |
| Code | 47.9 |
| Prose | 45.8 |
| Reasoning | 42.5 |
| Chat | 37.6 |
| **Weighted average** | **47.5** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 639 |
| 8K tokens | 1,342 |
| 16K tokens | 1,715 |
| 32K tokens | 1,878 |

**Time to the first token:** 863 ms (weighted median).

<!-- end of deepseek -->

## Settings and saved runs

One quick run with version 0.5.9: [settings, checks and raw results](../bench-results/v0.5.9/README.md) · [the model](../MODELS.md#deepseek-v41-flash)
