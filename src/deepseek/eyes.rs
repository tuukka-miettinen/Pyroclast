// DeepSeek V4.1's picture reader: a 32-layer transformer in a file of its own (mmproj-*.gguf) that turns every 42 x 42 pixels into the input
// of one token. Its 0.9 GiB stay in page-locked RAM and stream through the GPU layer by layer while a picture is read. All values between
// the layers are f32.
use super::model::H;
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::picture::{each_chunk, Kind, Picture, Reader, DEEP_FOLD as FOLD, DEEP_PATCH as PATCH};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

const D: usize = 1024;
const F: usize = 2816;
const HEADS: usize = 16;
const HD: usize = 64;
const LAYERS: usize = 32;
const PX: usize = 3 * PATCH * PATCH;
const FREQS: usize = HD / 4;
const QUERIES: usize = 256; // patches per attention batch
const PART: usize = 1024; // patches they look at per workgroup
const MLP: usize = 2048; // patches per pass of the wide layers
const CELL: usize = FOLD * FOLD * D;

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, eps: f32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, q: Ptr, k: Ptr, v: Ptr, n: i32, np: i32, gw: i32, pad: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gated { x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Act { x: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32, gh: i32 }

/// (tensors whose rows follow each other, inputs, outputs of all): bf16 weights, then f32 numbers to add, which may be zeros.
type Part = (&'static [&'static str], usize, usize);
const PARTS: [Part; 4] = [(&["attn_qkv"], D, 3 * D), (&["attn_out"], D, D), (&["ffn_gate", "ffn_up"], D, 2 * F), (&["ffn_down"], F, D)];
const ENDS: [Part; 2] = [(&["mm.1"], CELL, H), (&["mm.2"], H, H)];
const fn bytes(p: Part) -> usize { p.1 * p.2 * 2 + p.2 * 4 }
/// Matrices and what they add, one after another, then the norms.
const LAYER: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]) + 2 * D * 4;
const TAIL: usize = bytes(ENDS[0]) + bytes(ENDS[1]) + D * 4;

pub struct Eyes { w: *mut u8, locked: bool, first: Vec<f32>, add: Vec<f32>, marks: [Vec<f32>; 3], eps: f32, k: Kernels }
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, mul: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, gate: Kernel, act: Kernel, fold: Kernel }

impl Eyes {
    /// Hands out the working memory for a picture from `at` on; returns it and where it ends.
    fn lay(at: Ptr, pic: &Picture) -> ([Ptr; 13], Ptr) {
        let (n, cells) = (pic.fine.0 * pic.fine.1, pic.gw * pic.gh);
        let np = n.next_multiple_of(32);
        let (split, scores) = (np * HEADS * HD * 2 * 2, HEADS * QUERIES * np * 4);
        let mut at = at;
        let sizes = [LAYER, LAYER, (n * D).max(cells * CELL) * 4, (n * D).max(cells * H) * 4, split, split, split, scores.max(n.min(MLP) * F * 4), scores, HEADS * QUERIES * np.div_ceil(PART) * 128 * 4, HEADS * QUERIES * 4, (n * 3 * D).max(n.min(MLP) * 2 * F) * 4, pic.fine.0.max(pic.fine.1) * FREQS * 2 * 4];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at.max(p[4] + TAIL.next_multiple_of(4096) as Ptr)) // the last matrices take the place of queries, keys, values and what follows
    }
}

impl Reader for Eyes {
    fn load(file: &Path) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("projector.scale_factor"), int("projection_dim")) != (LAYERS, D, F, HEADS, PATCH, FOLD, H) || Kind::of(&g) != Some(Kind::Deep) {
            return Err(format!("{} is not the picture reader of DeepSeek V4.1 Flash", file.display()));
        }
        let floats = |n: &str, len: usize| g.floats(n).and_then(|v| if v.len() == len { Ok(v) } else { Err(format!("{n}: unexpected size")) });
        let size = (LAYERS * LAYER + TAIL).next_multiple_of(4096);
        let w = mem::big_host(size)?;
        let locked = mem::lock(w, 1, size, 256 << 20) == 1;
        let put = |at: usize, v: &[f32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, w.add(at), v.len() * 4) };
        // (name, elements, where it goes)
        let mut jobs: Vec<(String, usize, usize)> = vec![];
        let mut part = |before: String, p: Part, at: usize| -> Result<(), String> {
            let rows = p.2 / p.0.len();
            for (i, n) in p.0.iter().enumerate() {
                let (name, bias) = (format!("{before}{n}.weight"), format!("{before}{n}.bias"));
                let t = g.tensor(&name)?;
                if ![gguf::BF16, gguf::F16].contains(&t.ty) || t.dims[0] != p.1 || t.count() != p.1 * rows { return Err(format!("{name}: unexpected type or size")); }
                jobs.push((name, p.1 * rows, at + i * p.1 * rows * 2));
                put(at + p.1 * p.2 * 2 + i * rows * 4, &if g.tensors.contains_key(&bias) { floats(&bias, rows)? } else { vec![0.0; rows] });
            }
            Ok(())
        };
        for l in 0..LAYERS {
            let mut at = l * LAYER;
            for p in PARTS { part(format!("v.blk.{l}."), p, at)?; at += bytes(p); }
            for (i, n) in ["ln1", "ln2"].iter().enumerate() { put(at + i * D * 4, &floats(&format!("v.blk.{l}.{n}.weight"), D)?); }
        }
        let mut at = LAYERS * LAYER;
        for p in ENDS { part(String::new(), p, at)?; at += bytes(p); }
        put(at, &floats("v.post_ln.weight", D)?);
        jobs.sort_by_key(|j| g.tensor(&j.0).unwrap().off);
        let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), w as usize);
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    let t = g.tensor(&j.0).unwrap();
                    match g.read(t, 0, j.1, &mut buf).and_then(|d| crate::picture::as_bf16(d, t.ty, &j.0)) { Ok(d) => unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), (to + j.2) as *mut u8, d.len()) }, Err(e) => { *err.lock().unwrap() = Some(e); break; } }
                }
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        // the first matrix, turned: for each value of a patch its weights
        let p = floats("v.patch_embd.weight", PX * D)?;
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = p[o * PX + k]; } }
        let module = Module::load(hip::gpu().deepseek())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), mul: k("v_mul"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), gate: k("v_gate"), act: k("v_act"), fold: k("v_fold") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-6 };
        Ok(Eyes { w, locked, first, add: floats("v.patch_embd.bias", D)?, marks: [floats("v.token_embd.img_start", H)?, floats("v.image_newline", H)?, floats("v.token_embd.img_end", H)?], eps, k })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p).1 as usize }

    fn read(&self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) {
        if pic.seen().is_some() { return; }
        let px = pic.take_patches();
        let (gw, gh) = pic.fine;
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let k = &self.k;
        let ([wa, wb, x, h, q, kk, v, s, p, part, z, ta, rot], _) = Self::lay(at, pic);
        // the first layer on the CPU, in strips of outputs that stay in its cache
        let mut e = vec![0f32; n * D];
        let (first, add) = (&self.first, &self.add);
        each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    o.copy_from_slice(&add[strip..strip + 128]);
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
        });
        // cosine and sine for every place and frequency
        let mut r = vec![0f32; gw.max(gh) * FREQS * 2];
        for (i, r) in r.chunks_exact_mut(2).enumerate() {
            let f = (i / FREQS) as f64 * 10000f64.powf(-((i % FREQS) as f64) / FREQS as f64);
            (r[0], r[1]) = (f.cos() as f32, f.sin() as f32);
        }
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        main.zero(v, np * HEADS * HD * 2 * 2);
        main.sync();
        let fetch = |to: Ptr, from: usize, n: usize| { let from = unsafe { self.w.add(from) } as *const u8; if self.locked { copy.copy_h2d(to, from, n) } else { ferry.copy_h2d(&copy, to, from, n) } };
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 256, &Norm { x, w, y, eps: self.eps, pad: 0 });
        // part `m` at `w` for t patches: to y, or added to `add`
        let mul = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| main.launch(k.mul, (g(t, 128), g(m.2, 128)), 128, &Mul { w, x, add, y, t: t as i32, k: m.1 as i32, n: m.2 as i32, gelu: 0, bias: w + (m.1 * m.2 * 2) as Ptr });
        let (ready, done) = ([Event::new(), Event::new()], [Event::new(), Event::new()]);
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(done[i]);
            fetch(w, l * LAYER, LAYER);
            copy.record(ready[i]);
            main.wait_event(ready[i]);
            let mut at = w;
            let mat: [Ptr; 4] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
            norm(at, h);
            mul(PARTS[0], mat[0], n, h, ta, 0);
            main.launch(k.split, (n as u32, 1), 256, &Split { x: ta, rot, q, k: kk, v, n: n as i32, np: np as i32, gw: gw as i32, pad: 0 });
            for q0 in (0..n).step_by(QUERIES) {
                let cnt = QUERIES.min(n - q0);
                let a = Look { q, k: kk, v, s, p, z, part, o: h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
            }
            mul(PARTS[1], mat[1], n, h, 0, x);
            norm(at + (D * 4) as Ptr, h);
            for o in (0..n).step_by(MLP) {
                let (c, off) = (MLP.min(n - o), (o * D * 4) as Ptr);
                mul(PARTS[2], mat[2], c, h + off, ta, 0);
                main.launch(k.gate, (c as u32, 1), 256, &Gated { x: ta, y: s });
                mul(PARTS[3], mat[3], c, s, 0, x + off);
            }
            main.record(done[i]);
        }
        // nine patches become one, then the model's own width
        main.sync();
        copy.sync();
        fetch(q, LAYERS * LAYER, TAIL);
        copy.sync();
        let cells = pic.gw * pic.gh;
        let second = q + bytes(ENDS[0]) as Ptr;
        norm(second + bytes(ENDS[1]) as Ptr, h);
        main.launch(k.fold, (cells as u32, 1), 128, &Fold { x: h, y: x, gw: gw as i32, gh: gh as i32 });
        mul(ENDS[0], q, cells, x, h, 0);
        main.launch(k.act, (g(cells * H, 1024), 1), 256, &Act { x: h });
        mul(ENDS[1], second, cells, h, x, 0);
        let mut c = vec![0f32; cells * H];
        main.sync();
        main.copy_d2h(c.as_mut_ptr() as _, x, c.len() * 4);
        main.sync();
        for e in ready.into_iter().chain(done) { e.free(); }
        let [start, line, end] = &self.marks;
        let mut out = Vec::with_capacity(pic.tokens() * H);
        out.extend(start);
        for row in c.chunks(pic.gw * H) { out.extend(row); out.extend(line); }
        out.extend(end);
        pic.set_seen(out);
    }
}
