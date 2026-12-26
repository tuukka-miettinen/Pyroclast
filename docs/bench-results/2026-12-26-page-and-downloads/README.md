# The page, agents, finetunes and downloads: is anything slower than 0.5.12?

RX 7900 XTX, Ryzen 9 9950X3D, 96 GB of RAM, Windows 11, 26 December 2026. 0.5.12 against the version with all of the new parts, one after the other on the same PC.

**No.** Writing: `same` with fixed texts, six per model, 120 tokens each, tokens per second with guesses. Reading: `bench`, 8,192 tokens, average without the first round.

| Model | Writes, 0.5.12 | Writes, new | Reads, 0.5.12 | Reads, new |
| --- | --- | --- | ---: | ---: |
| NemoChonk | 180 158 130 200 170 165 | 180 157 130 201 170 166 | 5,120 to 5,145 | 5,118 to 5,151 |
| Qwen4, 4-bit | 221 203 175 297 284 196 | 232 212 183 308 289 203 | 7,170 | 7,326 |
| Qwen4, 8-bit | 95 103 96 207 173 179 | 95 104 97 203 173 179 | 6,912 | 6,872 |
| Qwen4, 3-bit | 269 243 217 303 263 235 | 268 242 218 290* 287* 249* | 7,375 | 7,374 |
| Qwen4 Unbound | 283 240 200 278 263 227 | 283 240 200 278 262 225 | 7,327 | 7,316 |
| Muse, Unbound | 139 99 154 143 96 126 | 138 98 154 145 96 126 | 1,425 | 1,433 |
| Muse, INT4 | 272 110 112 146 128 130 | 278 111 111 143 141 133 | 1,546 | 1,541 |
| Muse, 3-bit, three runs each | 338 184 177 185 149 107 | 339 183 182 189 149 111 | 1,445 | 1,441 |
| Qwen3.8-Flash-Next | 93 94 101 91* 102* 80* | 95 90 100 94* 93* 77* | 3,119 | 3,111 |
| DeepSeek V4.1 Flash | 42* 40* 36* 50* 41* 50* | 38* 40* 39* 51* 47* 45* | 1,430 | 1,416 |

The text is the same in both versions, except where a * stands. There the processor or the graphics card calculated other experts, which rounds differently and depends on timing. With a
fixed share for the processor (`--prefill-cpu-cost`) the 3-bit file writes the same in both versions too. Flash-Next was compared that way only with an earlier state of the new version (six of six the same), not with 0.5.12.
DeepSeek's texts differ from run to run within 0.5.12 as well.
Flash-Next's and DeepSeek's reading are from three and two runs each, in turns.

## Server test, each model started from the page

`tools/server_test.py`, all checks passed for: NemoChonk (alone and with four agents), 4-bit Qwen4 (alone and with four agents), a finetune of Qwen4 (OpenUncensored Q4_K_M), Flash-Next, DeepSeek. For the finetune one
check first failed because it expected "Qwen4" at the beginning of the file's name; the check was corrected. Muse INT4 fails "context grows while writing", as in earlier versions. That is not a fault: Muse takes all of its graphics memory at the start.

## A first start from an empty folder

`pyroclast.exe` alone in a folder, no ROCm folder, and in place of Hugging Face a server on the same PC with the real lists and files. It ended every fourth connection in the middle and refused every eleventh.

- A file that is no model was refused before the download, and one with a wrong checksum was deleted after it.
- 16.2 GB: paused, continued, the program killed, started again, continued. All three files had their right checksums, and nothing else was left on the drive.
- The model then started with the graphics driver's own library, and answered.

The checks of finetunes were tried with the real Hugging Face: 1 to 4 seconds per file. No large download from there was tried, and nothing on Linux.
