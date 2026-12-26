# How it works

[← Start page](../README.md)

## Models larger than the graphics card

NemoChonk and Qwen4 are a *mixture of experts*: thousands of small networks, of which each token needs only a few. Pyroclast uses that. All
experts lie in RAM, and the most useful ones are also on the graphics card, changing as the topic changes. With 24 GB of
graphics memory that is about a third of NemoChonk's 14,336 experts, about half of Qwen4's 10,240 in 8 bits and three quarters of them in 4 bits.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/flow-dark.svg">
  <img src="img/flow-light.svg" width="880" alt="Diagram: your chat is read in blocks; for every layer the graphics card and the processor work at the same time; out come the next tokens for the answer; a draft head guesses what follows, and the guesses are checked in the next pass.">
</picture>

1. **Reading.** Prompts go through the graphics card in large blocks, with missing experts streamed in from RAM.
2. **Writing.** The graphics card and the processor work on the same layer at the same time, each on the experts it holds.
3. **Guessing ahead.** A small draft model suggests the next tokens, and repeated text is suggested from earlier on. The big
   model checks several at once. A guess counts only if it is the very token the model picks itself.
   Files that a coding tool shows with line numbers are also kept without them, the way the model writes them back:
   [this makes long pieces of code up to 39% faster](bench-results/2026-12-23-copies/README.md).
4. **JSON.** If a token would break the required form, it is drawn again among the allowed ones.

5. **Pictures.** A separate network (30 layers for NemoChonk, 27 for Qwen4, 50 for Muse Glimmer) turns a picture into tokens. It borrows graphics memory only while it works.

## Concurrent NemoChonk requests

With [multiple slots](../LINUX.md#concurrent-agents-on-one-radeon), the
engine admits prompts between decode passes. Slots can share complete
prefix pages. Their writable tails, recurrent states and speculative text
candidates are independent. The scheduler uses idle rows to verify drafts.

## Streamed KV for very long chats

With `--parallel 1 --kv-spill GIB`, old KV blocks move to page-locked RAM and the newest blocks stay in a VRAM window set by `--kv-window N`. The model reads the same KV bytes bit for bit, using separate streamed kernels so the normal kernels stay unchanged.
During prompt reading, each attention layer fetches the spilled K/V rows of every spilled block into two VRAM staging buffers ahead of time, the next layer while the current one computes, so attention over spilled history stays close to resident speed.
Muse Glimmer also stages each spilled layer during writing, reusing the same two staging buffers. Its automatic window chooses the largest power of two that preserves the most context and fits both staging buffers: on INT4 at 262K tokens it chose 64 blocks, wrote 199.9 tok/s against 197.5 without spill, and an explicit 8-block window wrote 128.2 tok/s ([measurements](bench-results/2026-12-23-muse-kv-spill/README.md)). NemoChonk and Qwen4 writing still reads spilled blocks directly over PCIe. For Muse Glimmer this applies to the 13 full-context blocks; its 39 sliding-window blocks keep their fixed ring in VRAM.

## Several agents in one pass

With `--slots`, a pass through the model carries the next token of up to six chats. Most of a pass is the same work for one token or six: the weights
have to be read from memory either way. Each chat keeps its own state, its own keys and values and its own random numbers, so its text is the one it
would get alone. What still costs extra are the experts that are not on the card: different topics need different ones, and the processor has to calculate each.
Guessed tokens take places in the same pass. Pyroclast measures whether they pay; from three chats on they rarely do.

## Muse Glimmer: all on the graphics card

Muse Glimmer is a *dense* model: every token uses all 30 billion parameters, so there are no experts to spread out. It lies in graphics memory as a whole, and
the processor has little to do. Much of its speed comes from guessing: a draft model proposes the next 15 tokens at once, and where it hesitates, several
alternatives are checked in the same pass. As with the other models, a guess counts only if it is the very token the big model picks itself.

In the 3-bit file every matrix has its own format. Many of them are lists of numbers into a table of patterns; a group of threads copies that table into its own fast memory first,
because a look into graphics memory would wait behind the weights that are still on their way. Passes of up to 8 tokens have a faster version, and Pyroclast measures while it writes
whether 8 or 16 tokens a pass give more tokens per second.

## No shortcuts for speed

Pyroclast does not make a model smaller or skip any of its experts to be faster.
A built-in check (`pyroclast same`) confirms that guessing ahead leaves the text unchanged. New GPU code for reading Qwen4 prompts was
compared with a slow, exact version: it is as close to it as the code it replaced.
