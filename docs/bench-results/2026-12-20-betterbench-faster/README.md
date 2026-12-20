# BetterBench: the old and the new version, 2026-12-20

BetterBench v26.12.2.2 `--quick` (commit `a8269df`, corpus v1.0), with the same PC, model, context (262,144) and settings as
[the comparison with Avalon-TP](../2026-12-20-betterbench-same-pc/README.md): RX 7900 XTX, Ryzen 9 9950X3D, 96 GB RAM, Windows 11,
ROCm 10.2, `pyroclast.exe serve --ctx 262144`. Order: old, new, new, old. No request failed.

- **Old:** `a7445c2` (`main`), files `old-1-*`, `old-2-*`.
- **New:** `9dbcf90` (`rdna3-rdna4`), files `new-1-*`, `new-2-*`. [What changed](../2026-12-20-skip-zeros/README.md).

Writing, tokens per second (median of 10 passes; 5 the night before):

| Task | Old, the night before | Old | New | New against old | Range, new |
| --- | ---: | ---: | ---: | ---: | ---: |
| File edit | 187.2 | 201.5 | 222.7 | +11% | 190 to 295 |
| Math | 182.8 | 189.9 | 209.3 | +10% | 191 to 216 |
| JSON | 183.6 | 183.2 | 202.9 | +11% | 191 to 241 |
| Code | 171.9 | 167.4 | 192.2 | +15% | 169 to 211 |
| Summary | 169.4 | 166.8 | 184.6 | +11% | 163 to 217 |
| Reasoning | 154.2 | 157.2 | 180.7 | +15% | 152 to 203 |
| Prose | 146.2 | 150.4 | 159.9 | +6% | 152 to 179 |
| Chat | 137.1 | 137.5 | 153.9 | +12% | 142 to 183 |
| **Weighted average** | **167.5** | **168.5** | **189.0** | **+12%** | |

The 95% range of the weighted gain is +7% to +17% (resampling the passes). Single tasks are less certain.

Reading, prompt tokens per second (median of 16 prompts; 8 the night before):

| Prompt | Old, the night before | Old | New | New against old |
| --- | ---: | ---: | ---: | ---: |
| 2K tokens | 2,745 | 2,765 | 3,585 | +30% |
| 8K tokens | 3,593 | 3,578 | 3,911 | +9% |
| 16K tokens | 3,768 | 3,769 | 3,912 | +4% |
| 32K tokens | 3,689 | 3,709 | 3,825 | +3% |

Weighted time to the first token: 233 ms before, 176 ms now.

## Cards with less memory

The new version on the same card, limited with `--card`: `bench --pp 12000 --tg 150 --rounds 3`, source code as text, temperature 0.
A real smaller card has less computing power and slower memory, so expect less than this.

| `--card` | Experts on the card | Reads, tok/s | Writes, tok/s |
| --- | ---: | ---: | ---: |
| not limited | 4,839 | 3,783 / 3,830 / 3,884 | 181.4 / 208.1 / 172.6 |
| 16 | 2,274 | 3,464 / 3,619 / 3,594 | 143.9 / 173.9 / 131.0 |
| 12 | 1,230 | 2,868 / 3,027 / 3,055 | 117.5 / 140.3 / 111.5 |
| 8, `--reserve 2` | 346 | 1,733 / 1,775 / 1,749 | 97.4 / 121.1 / 97.1 |

At `--card 8 --reserve 2`: `check --at 3000,9000` gives the same best token 12/12 and 12/12; `same --at 5000 --n 120` is 120/120
identical at all three temperatures.
