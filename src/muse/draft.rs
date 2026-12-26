// The weights of the DFlash 2 draft model (dflash-*.gguf, Q4_0 or INT4 Q4_K with BF16 parts), see kernels/dflash.h: in VRAM, but for
// two tables with a row per token of which a guess needs 32 rows a place; they stay in RAM.
use super::model::{run_jobs, Loader, Mat, Weight, ATT, H, HD, HEADS, LAYERS, MIDDLE, VOCAB, WINDOW};
use crate::gguf::{Aligned, Gguf, Value, BF16, Q4_0, Q4_K};
use crate::hip::Ptr;
use crate::mem;

pub const BLOCK: usize = 16; // the last token and 15 guesses
pub const DKEYS: usize = 8 * HD; // numbers in the keys, and in the values, of one token
pub const QKV: usize = ATT + 2 * DKEYS;
pub const CONV: usize = 4 * H / 16;
pub const RANK: usize = 256;
pub const TAPS: [usize; 5] = [2, 14, 26, 38, 50]; // it sees what goes into these blocks of the model

pub struct Layer { pub norm: Ptr, pub conv: Weight, pub base: Ptr, pub qkv: Mat, pub kv: Mat, pub q_norm: Ptr, pub k_norm: Ptr, pub out: Mat, pub ffn_norm: Ptr, pub ffn_conv: Weight, pub ffn_base: Ptr, pub pair: Mat, pub down: Mat }
pub struct Draft { pub layers: Vec<Layer>, pub fc: Mat, pub seen_norm: Ptr, pub norm: Ptr, pub gate: Weight, pub prev: Ptr, pub next: Ptr, pub mask: u32, pub sel_bf16: bool, pub vram: usize, pub host: usize }
unsafe impl Send for Draft {}
unsafe impl Sync for Draft {}

impl Draft {
    /// Whether this is a draft model for Muse Glimmer 30B: `load` can still refuse its formats.
    pub fn fits(g: &Gguf) -> bool { g.int("dflash.embedding_length") == Some(H as i64) && matches!(g.meta.get("dflash.target_layers"), Some(Value::Ints(t)) if t.iter().map(|&x| x as usize).eq(TAPS)) }
    pub fn load(g: &Gguf, threads: usize) -> Result<Draft, String> {
        for (k, want) in [("block_count", 5), ("embedding_length", H), ("feed_forward_length", MIDDLE), ("attention.head_count", HEADS), ("attention.head_count_kv", DKEYS / HD), ("attention.key_length", HD), ("attention.sliding_window", WINDOW), ("block_size", BLOCK), ("conv_kernel_size", 2), ("conv_group_size", 16), ("selector_rank", RANK), ("selector_top_k", 16)] {
            let found = g.int(&format!("dflash.{k}"));
            if found != Some(want as i64) { return Err(format!("this draft model has {k} = {found:?}; only the one for Muse Glimmer 1.5 30B with {want} is supported")); }
        }
        match g.meta.get("dflash.target_layers") { Some(Value::Ints(t)) if t.iter().map(|&x| x as usize).eq(TAPS) => {} _ => return Err("this draft model looks at other blocks of the model than expected".into()) }
        debug_assert!(TAPS.iter().all(|&t| t < LAYERS));
        let mask = g.int("tokenizer.ggml.mask_token_id").filter(|&m| (0..VOCAB as i64).contains(&m)).ok_or("the draft model names no blank token")? as u32;
        let mut l = Loader::new(g);
        let q = &[Q4_0, Q4_K];
        let mut layers = vec![];
        for i in 0..5 {
            let n = |x: &str| format!("blk.{i}.{x}.weight");
            let qkv = l.mat(&[(n("attn_q"), ATT), (n("attn_k"), DKEYS), (n("attn_v"), DKEYS)], false, H, q)?;
            // Q4_0 keeps its scales in a separate piece, so the last rows can point into the combined matrix; Q4_K packs all of a
            // matrix together, so the keys and values get a matrix of their own.
            let kv = if qkv.ty == Q4_0 { Mat { w: qkv.w + (ATT * H / 2) as Ptr, s: qkv.s + (ATT * H / 16) as Ptr, n: 2 * DKEYS, rows: 2 * DKEYS, ..qkv } } else { l.mat(&[(n("attn_k"), DKEYS), (n("attn_v"), DKEYS)], false, H, q)? };
            layers.push(Layer {
                norm: l.floats(&n("attn_norm"), H)?, conv: l.weight(&n("attn_conv_proj"), H, CONV)?, base: l.floats(&format!("blk.{i}.attn_conv_base"), 4 * H)?,
                qkv, kv,
                q_norm: l.floats(&n("attn_q_norm"), HD)?, k_norm: l.floats(&n("attn_k_norm"), HD)?, out: l.mat(&[(n("attn_output"), H)], false, ATT, q)?,
                ffn_norm: l.floats(&n("ffn_norm"), H)?, ffn_conv: l.weight(&n("ffn_conv_proj"), H, CONV)?, ffn_base: l.floats(&format!("blk.{i}.ffn_conv_base"), 4 * H)?,
                pair: l.mat(&[(n("ffn_gate"), MIDDLE), (n("ffn_up"), MIDDLE)], true, H, q)?, down: l.mat(&[(n("ffn_down"), H)], false, MIDDLE, q)?,
            });
        }
        let fc = l.mat(&[("fc.weight".into(), H)], false, TAPS.len() * H, q)?;
        let (seen_norm, norm) = (l.floats("enc.output_norm.weight", H)?, l.floats("output_norm.weight", H)?);
        let gate = l.weight("selector_hidden.weight", H, RANK)?;
        run_jobs(g, std::mem::take(&mut l.jobs), threads)?;
        let st = g.tensor("selector_predecessor.weight")?;
        let sel_bf16 = st.ty == BF16;
        if st.ty != Q4_0 && !sel_bf16 { return Err(format!("selector_predecessor.weight: expected Q4_0 or BF16, found {}", st.ty)); }
        let size = if sel_bf16 { VOCAB * RANK * 2 } else { VOCAB * RANK / 32 * 18 };
        let host = (2 * size).next_multiple_of(4096);
        let (p, at) = mem::gpu_host(host)?;
        let mut buf = Aligned::new();
        for (i, name) in ["selector_predecessor.weight", "selector_successor.weight"].iter().enumerate() {
            let t = g.tensor(name)?;
            if t.ty != st.ty || t.count() != VOCAB * RANK { return Err(format!("{name}: expected {VOCAB} rows of {RANK} as {}", if sel_bf16 { "BF16" } else { "Q4_0" })); }
            if sel_bf16 {
                const CHUNK: usize = 8192;
                for from in (0..VOCAB).step_by(CHUNK) {
                    let n: usize = if VOCAB - from < CHUNK { VOCAB - from } else { CHUNK };
                    let d = g.read(t, from * RANK, n * RANK, &mut buf)?;
                    unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), p.add(i * size + from * RANK * 2), d.len()); }
                }
            } else {
                for (b, x) in g.read(t, 0, VOCAB * RANK, &mut buf)?.chunks_exact(18).enumerate() {
                    unsafe { let to = p.add(i * size); std::ptr::copy_nonoverlapping(x.as_ptr().add(2), to.add(b * 16), 16); std::ptr::copy_nonoverlapping(x.as_ptr(), to.add(VOCAB * RANK / 2 + b * 2), 2); }
                }
            }
        }
        Ok(Draft { layers, fc, seen_norm, norm, gate, prev: at, next: at + size as Ptr, mask, sel_bf16, vram: l.vram, host })
    }
}
