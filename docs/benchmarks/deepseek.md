# DeepSeek V4.1 Flash: benchmarks

[← All models](../BENCHMARKS.md)

The 2-bit file (GSQ-RCO IQ2_XXS) with its draft model, on a Radeon RX 7900 XTX with a Ryzen 9 9950X3D, 96 GB of RAM and a WD_BLACK SN850X. The model is larger
than graphics memory and RAM together: a third of its experts and its word table stay on the SSD, so the drive matters. There is no comparison: Avalon
(24 December 2026) does not know this kind of model and stops with "unknown model architecture: 'deepseek41'".

<!-- deepseek: filled in by tools/readme_art.py -->

**Writing** (tokens per second, median of 5 passes, temperature 0.7)

| Task | Pyroclast |
| --- | ---: |
| Math | 52.3 |
| JSON | 52.1 |
| File edit | 52.0 |
| Summary | 48.8 |
| Code | 47.8 |
| Prose | 45.1 |
| Reasoning | 42.9 |
| Chat | 37.4 |
| **Weighted average** | **47.6** |

**Reading** (prompt tokens per second, median of 8, nothing reused from earlier chats)

| Prompt | Pyroclast |
| --- | ---: |
| 2K tokens | 628 |
| 8K tokens | 1,449 |
| 16K tokens | 1,942 |
| 32K tokens | 2,176 |

**Time to the first token:** 854 ms (weighted median).

<!-- end of deepseek -->

## Settings and saved runs

One quick run with version 0.5.11: [settings, checks and raw results](../bench-results/v0.5.11/README.md) · [the model](../MODELS.md#deepseek-v41-flash)
