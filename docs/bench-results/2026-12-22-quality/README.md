# Quality of Pyroclast, Strata and Avalon, 22 December 2026

The results are in [docs/QUALITY.md](../../QUALITY.md). This folder has what is needed to check them.

| File | |
| --- | --- |
| `raw/score-FILE-SETUP.json` | for each text and position: distance (`kl`), same most likely token (`same`), surprise at the real next token (`nll`) |
| `raw/*.ids`, `raw/chat.txt` | the texts as token numbers, and the chat as text |
| `measure.py` | runs the engines and scores them. It expects the author's folders, so treat it as a description |
| `rawlogits.cpp` | writes the raw logits of llama.cpp and Avalon, loaded with the options of their servers |
| `llama-exact.patch` | makes llama.cpp ef5421c calculate in 32 bits on the processor, for the formats named in the variable `EXACT` |

**Settings.** Reference: `-ub 512 -fa off -ctk f32 -ctv f32`; once more with `-ub 96 -fa on` (`exact-again`). Avalon: `-c 524288 -b 32768 -ub 32768 -fa on -ctk q8_0
-ctv q4_0`, as in the speed benchmarks, and `-c 65536` with `f16` for both (`avalon16`). Strata: the settings of its own setup, `--kv int8`, and `--kv fp16 --max-context 65536`
(`strata16`); its logits come from its own switch `STRATA_DUMP_FIRST_LOGITS`. Pyroclast: `pyroclast logits` with its defaults.

**Two mistakes on the way.** The first reference was wrong: llama.cpp's tiled matrix product expects 8-bit inputs and had to be switched off. Its scores were thrown away.
The first run of Strata with the 8-bit file did not start, because its program files had been removed from the temporary folder; it was unpacked again from the same download.
