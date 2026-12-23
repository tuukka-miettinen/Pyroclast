# Old chat parts in RAM (`--kv-spill`)

What it costs and gains to keep the older part of a chat in RAM instead of on the graphics card. By [noctrex](https://github.com/noctrex), measured on Windows 11 with an RX 7900 XTX, a Ryzen 9
9950X3D and 96 GB of RAM: `bench --rounds 3 --tg 256`, with `--kv-spill 6` and a window of 8 blocks (the newest 32K tokens stay on the card).

| Tokens per second, off → on | Reading | Writing | Longest chat |
| --- | ---: | ---: | ---: |
| **Qwen4 4-bit, 12 GB card (simulated), 128K tokens** | 7,096 → 7,215 | 118 → 144 | 192,512 → 311,296 |
| Qwen4 4-bit, 12 GB card (simulated), 4K tokens | 6,278 → 6,213 | 189 → 182 | |
| Qwen4 4-bit, 24 GB, 64K tokens | 7,352 → 7,303 | 308 → 276 | 524,288 → 311,296 |
| NemoChonk, 24 GB, 64K tokens | 5,197 → 5,166 | 240 → 234 | 524,288 → 524,288 |
| NemoChonk, 24 GB, 4K tokens | 4,815 → 4,687 | 213 → 211 | |

**In short:** worth it for very long chats on small cards. Elsewhere leave it off, as it is by default.

## The window

The newest blocks stay on the card. Pyroclast first took as many as fit, which was slower in every test, because they push out experts. Without `--kv-window` it now keeps at most 8.

| Writing, tokens per second | As many as fit | 8 blocks |
| --- | ---: | ---: |
| Qwen4 4-bit, 12 GB card (simulated), 4K tokens | 142 (32 blocks) | 182 |
| Qwen4 4-bit, 12 GB card (simulated), 128K tokens | 116 (32 blocks) | 144 |
| Qwen4 4-bit, 24 GB, 64K tokens | 177 (128 blocks) | 276 |
| NemoChonk, 24 GB, 4K tokens | 183 (128 blocks) | 211 |

## Checks

- `spill-test` passes for NemoChonk and all four formats of Qwen4, with the code for RDNA 3, 4 and 2, all run on the RX 7900 XTX.
- With a window of only 2 blocks, NemoChonk and 4-bit Qwen4 pass all 40 checks of the server test (cancelled prompts, switching chats, pictures), and `same` gives identical tokens with
  and without guesses, for Qwen4 also with the code for Linux.
- Without the option, both write the same texts as 0.4.2, and all kernels that were there before are the same, instruction by instruction (RDNA 3).

Not tried here: a real card with 12 or 16 GB, and chats of more than 128K tokens. [noctrex measured](https://github.com/AlienTekOrigin/Pyroclast/pull/25) reading 500,000 tokens on an RX 7900 XTX
with a Ryzen 7 5800X3D, one run each: NemoChonk 3,535 tok/s without and 3,536 with it, 4-bit Qwen4 6,636 and 6,614, and `check` passes there.
