# NemoChonk: Pyroclast 0.5.12 and Valinor 1.1.5 on the same PC, 2026-12-25

[Valinor](https://github.com/chaples55/valinor-llm) is the new name of Avalon-TP. Its version of 19 December was [measured here before](../2026-12-20-betterbench-same-pc/README.md) and wrote 110 tokens per second;
this one is much faster. All tables: [the model's page](../../benchmarks/nemochonk.md).

PC: Radeon RX 7900 XTX (24 GB), Ryzen 9 9950X3D, 96 GB RAM, Windows 11, ROCm 10.2. [BetterBench](https://github.com/GGZ14/BetterBench) `--quick`: 5 passes for each of 8 tasks at
temperature 0.7, 8 prompts for each of 4 lengths, nothing reused between prompts. One run each; expect a few percent of difference between runs. All requests succeeded.

| | Pyroclast | Valinor |
| --- | --- | --- |
| Version | 0.5.12 ([its run](../v0.5.12/README.md)) | 1.1.5, commit `b747f0f46`, unmodified, built for `gfx1100` as its guide says |
| Model | `NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE` | the same files |
| Drafts | the model's own MTP head and copy guessing | DFlash2 from [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), converted with Valinor's script to Q4_0 with Q8_0 codebooks; second run: MTP head in Q8_0 |
| Settings | defaults | defaults: only `-m` and `-md` were given, its Autopilot chose the rest |

What Autopilot chose: `-ngl 99 -cmoe --ubatch-fit-nkv -c 262144 -b 16384 -ub 16384 -fa on -ctk q8_0 -ctv q4_0 --parallel 1 --cache-ram 10240`, a reserve of 1,024 MB of graphics memory, and up to 7 tokens per guess with
DFlash2, 2 with MTP.

## What to keep in mind

- **More thinking.** Neither engine was told how much to think. In Valinor's answers 93% of the tokens were thoughts, in Pyroclast's 83%, and 32 or 33 of 40 answers reached the length limit instead of 18. With the version of
  19 December, more thinking was up to 5% faster.
- **Not the same calculation.** Valinor kept the chat's memory in 8 and 4 bits, Pyroclast in 16. By default, Valinor may also leave out experts that matter little for a token; Pyroclast skips nothing.
- **No word list for the drafts.** Its author uses a list of 65,536 frequent tokens for this model, which makes guessing cheaper. The list is not public, so Valinor ran without one, as it does for everyone who downloads it.
- **Its author's numbers for reading are higher:** 4,082 and 4,146 tokens per second at 16K and 32K, on an RX 7900 XT with Linux. Here it was about 2,500. The reason was not looked for.
- **This is Pyroclast's home PC.** Valinor is developed on two RX 7900 XT with Linux.

`*-writing.json` and `*-reading.json` are BetterBench's results with every single pass. Only the folder in the model's name was taken out.
