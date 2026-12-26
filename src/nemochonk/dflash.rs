// Linear DFlash2, for TensorFold/NemoChonk-Nano-95B-A7B-DFlash2.
// The draft sees recent normalized target readouts. It can only propose
// input rows to pass(). No draft probability contributes to sampling.
use crate::gguf::{open_raw, pread, Aligned};
use crate::json::J;
use std::path::Path;

const FLASH_WINDOW: usize = 64;
const FLASH_BLOCK: usize = 16;
const TAPS: [usize; 5] = [0, 10, 19, 29, 39];
const FEATURES: usize = H * TAPS.len();

struct FlashLayer {
    norm: [Ptr; 2], base: [Ptr; 2], dynamic: [Ptr; 2],
    q: Ptr, k: Ptr, v: Ptr, o: Ptr, qnorm: Ptr, knorm: Ptr,
    up: Ptr, gate: Ptr, down: Ptr,
}
pub struct Flash {
    pub bytes: usize,
    layers: Vec<FlashLayer>, fc: Ptr, hidden_norm: Ptr, norm: Ptr,
    taps: Vec<Ptr>, start: [std::sync::atomic::AtomicUsize; MAX_SLOTS],
    ready: [std::sync::atomic::AtomicUsize; MAX_SLOTS],
    history: Vec<Ptr>, packed: Ptr, mixed: Ptr,
    context: Ptr, hidden: Ptr, x: Ptr, dynamic: Ptr, y: Ptr, gate: Ptr, up: Ptr,
    q: Ptr, k: Ptr, v: Ptr, attended: Ptr,
}

#[derive(Default, Clone, Copy)]
#[repr(C)]
struct FlashArgs { x: Ptr, w: Ptr, y: Ptr, aux: Ptr, rows: i32, width: i32, cols: i32, offset: i32 }

// Preserve all BF16 bits. Interleave sixteen output rows so that a
// wave can fetch the entire tile in consecutive memory transactions.
fn tile_weights(raw: &[u8], width: usize) -> Vec<u8> {
    let mut out = vec![0; raw.len()];
    let stride = width * 2;
    for (from, to) in raw.chunks_exact(stride * 16).zip(out.chunks_exact_mut(stride * 16)) {
        for (c, tile) in to.chunks_exact_mut(512).enumerate() {
            for (row, dst) in tile.chunks_exact_mut(32).enumerate() {
                let at = row * stride + c * 32;
                dst.copy_from_slice(&from[at..at + 32]);
            }
        }
    }
    out
}

#[test]
fn draft_weight_tiles_preserve_every_word() {
    let bytes: Vec<u8> = (0..32*48*2).map(|i| (i*37+i/123) as u8).collect();
    let tiled = tile_weights(&bytes,48);
    for r in 0..32 { for c in 0..48 {
        let i = (r*48+c)*2;
        let j = ((r/16*3+c/16)*256 + r%16*16+c%16)*2;
        assert_eq!(bytes[i..i+2], tiled[j..j+2]);
    }}
}

impl Flash {
    pub fn load(dir: &Path, slots: usize) -> Result<Self, String> {
        let file = open_raw(&dir.join("model.safetensors"), false).map_err(|e| format!("DFlash2: {e}"))?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        let mut buf = Aligned::new();
        let s = Stream::new();
        let mut read = |offset: usize, n: usize, target: Ptr, width: usize| -> Result<Vec<u8>, String> {
            let skip = offset % 4096;
            let len = (skip + n).next_multiple_of(4096);
            buf.reserve(len);
            let block = &mut buf.slice()[..len];
            if pread(&file, block, (offset - skip) as u64).map_err(|e| e.to_string())? < skip + n {
                return Err("short DFlash2 tensor read".into());
            }
            let data = &block[skip..skip + n];
            if target == 0 { return Ok(data.to_vec()); }
            let tiled;
            let source = if width > 0 { tiled = tile_weights(data, width); tiled.as_slice() } else { data };
            s.copy_h2d(target, source.as_ptr(), n);
            s.sync();
            Ok(vec![])
        };
        let len = u64::from_le_bytes(read(0, 8, 0, 0)?.try_into().unwrap()) as usize;
        if !(2..=1<<20).contains(&len) { return Err("invalid DFlash2 safetensors header size".into()); }
        let header = J::parse(std::str::from_utf8(&read(8, len, 0, 0)?).map_err(|e| e.to_string())?)?;
        let mut mem = Vram::new();
        let mut get = |name: &str, dims: &[usize]| -> Result<Ptr, String> {
            let t = header.get(name).ok_or_else(|| format!("DFlash2: missing {name}"))?;
            let n = 2 * dims.iter().product::<usize>();
            let shape = J::Arr(dims.iter().map(|d| J::Num(d.to_string())).collect());
            let offsets = t.get("data_offsets").map_or(&[][..], J::arr);
            let bound = |i: usize| offsets.get(i).and_then(|v| match v { J::Num(x) => x.parse::<usize>().ok(), _ => None });
            let from = bound(0).ok_or("invalid DFlash2 tensor offset")?;
            if t.get("dtype").and_then(J::str) != Some("BF16") || t.get("shape") != Some(&shape)
                || offsets.len() != 2 || from.checked_add(n) != bound(1)
                || from.checked_add(n + 8 + len).is_none_or(|end| end as u64 > size) {
                return Err(format!("invalid DFlash2 tensor {name}, expected BF16 {dims:?}"));
            }
            let ptr = mem.get(n);
            let width = if let &[rows, cols] = dims {
                assert!(rows % 16 == 0 && cols % 16 == 0);
                cols
            } else { 0 };
            read(8 + len + from, n, ptr, width)?;
            Ok(ptr)
        };
        let fc = get("fc.weight", &[H, FEATURES])?;
        let hidden_norm = get("hidden_norm.weight", &[H])?;
        let norm = get("norm.weight", &[H])?;
        let mut layers = vec![];
        for i in 0..5 {
            let mut weight = |key: &str, dims: &[usize]| get(&format!("layers.{i}.{key}"), dims);
            layers.push(FlashLayer {
                norm: [weight("input_layernorm.weight", &[H])?, weight("post_attention_layernorm.weight", &[H])?],
                base: [weight("attention_conv.base_kernel", &[2,4,H])?, weight("mlp_conv.base_kernel", &[2,4,H])?],
                dynamic: [weight("attention_conv.kernel_projection.weight", &[1536,H])?, weight("mlp_conv.kernel_projection.weight", &[1536,H])?],
                q: weight("self_attn.q_proj.weight", &[H,H])?, k: weight("self_attn.k_proj.weight", &[1024,H])?,
                v: weight("self_attn.v_proj.weight", &[1024,H])?, o: weight("self_attn.o_proj.weight", &[H,H])?,
                qnorm: weight("self_attn.q_norm.weight", &[128])?, knorm: weight("self_attn.k_norm.weight", &[128])?,
                up: weight("mlp.up_proj.weight", &[12288,H])?, gate: weight("mlp.gate_proj.weight", &[12288,H])?,
                down: weight("mlp.down_proj.weight", &[H,12288])?,
            });
        }
        let batch = slots * FLASH_BLOCK;
        let rows = FLASH_WINDOW + FLASH_BLOCK;
        let mut alloc = |n| mem.get(n * 4usize);
        let mut flash = Self {
            bytes: 0, layers, fc, norm, hidden_norm, start: Default::default(), ready: Default::default(),
            taps: (0..slots).map(|_| alloc((FLASH_WINDOW + VT) * FEATURES)).collect(),
            history: (0..slots).map(|_| alloc(5 * 2 * FLASH_WINDOW * 1024)).collect(),
            packed: alloc(slots * FLASH_WINDOW * FEATURES / 2),
            mixed: alloc(batch * H), context: alloc(slots * FLASH_WINDOW * H),
            hidden: alloc(batch * H), x: alloc(batch * H), dynamic: alloc(batch * 1536),
            y: alloc(batch * H), gate: alloc(batch * 12288), up: alloc(batch * 12288), q: alloc(batch * H),
            k: alloc(slots * rows * 1024), v: alloc(slots * rows * 1024), attended: alloc(batch * H),
        };
        flash.bytes = mem.total;
        Ok(flash)
    }
}

#[derive(Default, Clone, Copy)]
#[repr(C)]
struct FlashRange { history: Ptr, start: i32, old: i32, n: i32, fresh: i32 }

#[derive(Clone, Copy)]
#[repr(C)]
struct FlashGroup { a: FlashArgs, lanes: [FlashRange; MAX_SLOTS] }

struct FlashQuery {
    slot: usize,
    input: u32,
    start: usize,
    old: usize,
    n: usize,
    most: usize,
}

// A block costs the same to propose regardless of how many positions
// the target checks. Verify at least the first guess, then keep the prefix
// whose observed joint acceptance justifies its extra target rows.
fn flash_depth(trust: &[[f32; 10]], bar: f32, guesses: &[(u32, f32)]) -> usize {
    let mut confidence = 1.0;
    for (i, &(_, prob)) in guesses.iter().enumerate() {
        confidence *= trust[i][bin(prob)];
        if i > 0 && confidence < bar { return i; }
    }
    guesses.len()
}

#[test]
fn flash_confidence_is_a_prefix() {
    let trust = [[0.5; 10]; VT-1];
    let g = [(0, 0.1); VT-1];
    assert_eq!(flash_depth(&trust, 0.0, &g), VT-1);
    assert_eq!(flash_depth(&trust, 0.25, &g), 2);
    assert_eq!(flash_depth(&trust, 0.9, &g), 1);
    assert_eq!(flash_depth(&trust, 0.5, &[]), 0);
}

impl Engine {
    fn flash_tap(&self, block: usize, pos: usize, n: usize, width: usize) {
        let Some(f) = &self.m.flash else { return };
        let Some(tap) = TAPS.iter().position(|&b| b == block) else { return };
        let capture = |slot: usize, at: usize, offset: usize, count: usize| {
            let skip = count.saturating_sub(FLASH_WINDOW + VT);
            self.main.launch(self.k.flash_tap, ((count - skip) as u32, 1), 256, &FlashArgs {
                x: self.sc.xa + ((offset + skip) * H * width) as Ptr, y: f.taps[slot],
                offset: (at + skip) as i32, width: width as i32, cols: tap as i32, ..Default::default()
            });
        };
        if self.packed.is_empty() { capture(self.selected, pos, 0, n); }
        for r in &self.packed { capture(r.slot, r.pos, r.offset, r.len); }
    }

    fn flash_query(&self, f: &Flash, slot: usize, input: u32, most: usize) -> FlashQuery {
        let end = self.peers[slot].as_ref().map_or(self.tokens.len(), |peer| peer.tokens.len());
        let start = end.saturating_sub(FLASH_WINDOW).max(f.start[slot].load(Relaxed).min(end));
        let old = f.ready[slot].load(Relaxed).clamp(start, end) - start;
        FlashQuery { slot, input, start, old, n: end-start, most }
    }

    fn flash_draft(&self, f: &Flash, input: u32, most: usize) -> (Ptr, Vec<(u32, f32)>) {
        let (p, mut guesses) = self.flash_batch(f, &[self.flash_query(f, self.selected, input, most)]);
        guesses.truncate(flash_depth(&self.trust, self.opt.bar, &guesses));
        (p, guesses)
    }

    fn flash_group(&self, f: &Flash, lanes: &[Lane], proposals: &mut [Proposal], budget: &[usize; MAX_SLOTS]) -> bool {
        let active: Vec<_> = (0..lanes.len()).filter(|&i| budget[i] > 0 && proposals[i].ids.is_empty()).collect();
        if active.is_empty() { return true; }
        let queries: Vec<_> = active.iter().map(|&i| self.flash_query(f, lanes[i].slot, lanes[i].input, budget[i])).collect();
        let predictions = self.flash_batch(f, &queries).1;
        if self.opt.verify_drafts {
            // same --parallel also checks the proposals, independent of
            // whether the target accepted them. Bypass the history cache.
            let mut reference = Vec::new();
            for mut q in queries {
                q.old = 0;
                reference.extend(self.flash_batch(f, &[q]).1);
            }
            assert_eq!(predictions, reference, "batched DFlash2 differs from full-window solo");
        }
        let mut rest = predictions.as_slice();
        for i in active {
            let (g, next) = rest.split_at(budget[i]);
            rest = next;
            for &(token, prob) in &g[..flash_depth(&self.trust, self.opt.bar, g)] {
                proposals[i].ids.push(token);
                proposals[i].confidence.push(prob);
            }
        }
        true
    }

    // Shared dense projections use one batch. Convolutions restart at
    // every block, and attention sees only that slot's target history.
    fn flash_batch(&self, f: &Flash, queries: &[FlashQuery]) -> (Ptr, Vec<(u32, f32)>) {
        let (s, k, sc) = (self.main, self.k, self.sc);
        let batch = queries.len() * FLASH_BLOCK;
        let pack = |x, rows: usize, width: usize, offset: i32, dst: usize| {
            s.launch(k.flash_pack, ((width/16) as u32, groups(rows+dst%16,16)), 256, &FlashArgs {
                x, y: f.packed, rows: rows as i32, width: width as i32, offset, cols: dst as i32, ..Default::default()
            });
        };
        let multiply = |w, y, rows: usize, width: usize, cols: usize| {
            // RX 7900 XTX. Small projections need more independent
            // workgroups. Wide ones benefit most from sharing weights.
            let tiles = groups(rows, 16);
            let (kernel, step) = if tiles % 4 == 0 && (cols >= 12288 || (tiles >= 8 && cols >= H)) {
                (k.flash_rows4, 4)
            } else if tiles % 2 == 0 && (cols >= 12288 || (tiles >= 4 && cols >= H) || tiles >= 8) {
                (k.flash_rows2, 2)
            } else { (k.flash_linear, 1) };
            s.launch(kernel, (tiles/step, (cols/16) as u32), 128, &FlashArgs {
                w, x: f.packed, y, rows: rows as i32, width: width as i32, cols: cols as i32, ..Default::default()
            });
        };
        let linear = |w, x, y, rows, width, cols| {
            pack(x, rows, width, -1, 0);
            multiply(w, y, rows, width, cols);
        };
        let norm = |w, x, y, rows: usize| s.launch(k.flash_norm, (rows as u32, 1), 256, &FlashArgs { w, x, y, ..Default::default() });
        let at = |p: Ptr, i: usize| p + (i*FLASH_BLOCK*H*4) as Ptr;
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        let copy = |dst, src, rows: usize| s.launch(k.d_copy, ((rows*H*4/4096) as u32, 1), 256, &Cp { dst, src });
        let mut lanes = [FlashRange::default(); MAX_SLOTS];
        let mut fresh = 0;
        let width = queries.len() as u32;
        for (i, q) in queries.iter().enumerate() {
            lanes[i] = FlashRange { history: f.history[q.slot], start: q.start as i32,
                old: q.old as i32, n: q.n as i32, fresh: fresh as i32 };
            let new = q.n - q.old;
            if new > 0 {
                pack(f.taps[q.slot], new, FEATURES, (q.start+q.old) as i32, fresh);
                fresh += new;
            }
            s.launch(k.flash_embed, (16, 1), 256, &FlashArgs { w: self.m.embed_dev, y: at(f.hidden, i), offset: q.input as i32, ..Default::default() });
        }
        if fresh > 0 {
            multiply(f.fc, f.context, fresh, FEATURES, H);
            norm(f.hidden_norm, f.context, f.context, fresh);
        }
        let group = |a| FlashGroup { a, lanes };
        for (layer_id, layer) in f.layers.iter().enumerate() {
            for side in 0..2 {
                norm(layer.norm[side], f.hidden, f.x, batch);
                linear(layer.dynamic[side], f.x, f.dynamic, batch, H, 1536);
                let args = FlashArgs { x: f.x, w: layer.base[side], y: f.mixed, aux: f.dynamic, ..Default::default() };
                s.launch(k.flash_conv, (batch as u32, 1), 256, &args);
                if side == 0 {
                    // Q reads only the draft blocks. Append the new context
                    // for K and V. Their temporary outputs fit in the two
                    // idle MLP buffers (80 * 1024 <= 16 * 12288 per slot).
                    pack(f.mixed, batch, H, -1, 0);
                    multiply(layer.q, f.q, batch, H, H);
                    if fresh > 0 { pack(f.context, fresh, H, -1, batch); }
                    let longest = queries.iter().map(|q| q.n).max().unwrap() as u32 + 16;
                    for (v, w, x, y) in [(0, layer.k, f.gate, f.k), (1, layer.v, f.up, f.v)] {
                        multiply(w, x, batch+fresh, H, 1024);
                        s.launch(k.flash_history, (longest, width), 256, &group(FlashArgs {
                            x, y, width: batch as i32, offset: (layer_id*2+v) as i32, ..Default::default()
                        }));
                    }
                    for (x, w, rows, heads) in [(f.q, layer.qnorm, 16, 24), (f.k, layer.knorm, longest, 8)] {
                        s.launch(k.flash_heads, (rows*heads, width), 32, &group(FlashArgs {
                            x, w, y: x, width: heads as i32, cols: (layer_id != 4) as i32, ..Default::default()
                        }));
                    }
                    s.launch(k.flash_attention, (16*24, width), 32, &group(FlashArgs {
                        x: f.q, w: f.k, aux: f.v, y: f.attended, ..Default::default()
                    }));
                    linear(layer.o, f.attended, f.y, batch, H, H);
                } else {
                    pack(f.mixed, batch, H, -1, 0);
                    multiply(layer.gate, f.gate, batch, H, 12288);
                    multiply(layer.up, f.up, batch, H, 12288);
                    s.launch(k.flash_act, ((batch*12288/256) as u32, 1), 256, &FlashArgs { x: f.gate, aux: f.up, y: f.up, ..Default::default() });
                    linear(layer.down, f.up, f.y, batch, 12288, H);
                }
                s.launch(k.flash_conv, (batch as u32, 1), 256, &FlashArgs { x: f.y, y: f.hidden, offset: 1, ..args });
            }
        }
        norm(f.norm, f.hidden, f.x, batch);
        // Row zero is the known anchor in each block. Pack only masked
        // positions for one full-vocabulary target head projection.
        let mut most = 0;
        for (i,q) in queries.iter().enumerate() {
            copy(f.y + (most*H*4) as Ptr, at(f.x,i) + (H*4) as Ptr, q.most);
            most += q.most;
        }
        assert!((1..=VT).contains(&most));
        self.gemv(&self.m.head, f.y, sc.vocab, most);
        let ids = sc.token + 64;
        s.launch(k.d_token, (1, 1), 1, &TokenA { token: ids, v: queries[0].input });
        self.guess_head(most, VOCAB, ids + 4, p(self.guess_at(0)));
        s.sync();
        for q in queries { f.ready[q.slot].store(q.start+q.n, Relaxed); }
        (ids, (0..most).map(|j| unsafe { (*self.guess_at(j), f32::from_bits(*self.guess_at(j).add(1))) }).collect())
    }
}
