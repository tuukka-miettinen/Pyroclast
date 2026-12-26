// Muse Glimmer 1.5's picture reader: a 50-layer transformer in a file of its own (mmproj-*.gguf) that turns every 28 x 28 pixels into the
// input of one token. Its 3.6 GiB stay in page-locked RAM and stream through the GPU layer by layer while a picture is read. All
// values between the layers are f32. The layout follows the model's own code (transformers): since 1.5 the learned places lie row by row.
use super::model::H;
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::picture::{each_chunk, Kind, Picture, Reader, MUSE_PATCH as PATCH};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::Mutex;

const D: usize = 1536;
const F: usize = 8960;
const HEADS: usize = 16;
const HD: usize = 96;
const LAYERS: usize = 50;
const SIDE: usize = 32; // the learned places form a square; most layers look at squares of the same size only
const PX: usize = 3 * PATCH * PATCH;
const FREQS: usize = HD / 4;
const QUERIES: usize = 128; // patches per attention batch, or more where they look at few
const SQUARE: usize = SIDE * SIDE;
const PART: usize = 1024; // patches they look at per workgroup
const WIDE: usize = 1024; // patches per pass of the wide layers

#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32, bias: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, place: Ptr, q: Ptr, k: Ptr, v: Ptr, t0: i32, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32, most: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Sum { part: Ptr, z: Ptr, o: Ptr, order: Ptr, parts: i32, most: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Act { x: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct QMul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, bias: Ptr, t: i32, k: i32, n: i32, fmt: i32, ystride: i32, ycol: i32 }
#[derive(Clone, Copy)] struct QPart { fmt: i32, w: usize, bias: usize, k: usize, n: usize, ycol: usize }
struct Quant { parts: [QPart; 6], norms: usize }
/// (name, inputs, outputs, column of queries in the 3D-wide output of the first three)
const QSLOTS: [(&str, usize, usize, usize); 6] = [("attn_q", D, D, 0), ("attn_k", D, D, D), ("attn_v", D, D, 2 * D), ("attn_out", D, D, 0), ("ffn_up", D, F, 0), ("ffn_down", F, D, 0)];

/// (name, inputs, outputs): bf16 weights, then f32 numbers to add.
type Part = (&'static str, usize, usize);
const PARTS: [Part; 4] = [("", D, 3 * D), ("attn_out", D, D), ("ffn_up", D, F), ("ffn_down", F, D)]; // the first: queries, keys, values
const ENDS: [Part; 3] = [("mm.0", 4 * D, 4096), ("mm.1", 4096, 4096), ("mm.2", 4096, H)]; // these add nothing
const fn bytes(p: Part) -> usize { p.1 * p.2 * 2 + p.2 * 4 }
/// Matrices and what they add, one after another, then the two norms.
const LAYER: usize = bytes(PARTS[0]) + bytes(PARTS[1]) + bytes(PARTS[2]) + bytes(PARTS[3]) + 4 * D * 4;
const TAIL: usize = bytes(ENDS[0]) + bytes(ENDS[1]) + bytes(ENDS[2]) + 2 * D * 4;
/// Working memory that is enough for every picture, also for the widest: a strip of 4096 x 1 tokens takes 1250.4 MiB.
pub const MOST: usize = 1251 << 20;
fn whole_picture(layer: usize) -> bool { layer % 4 == 3 || layer + 1 == LAYERS }

/// Patches that look at each other: where their numbers begin, how many they are, the same filled up to whole 32, and where they stand
/// in `order`.
#[repr(C)] #[derive(Clone, Copy, PartialEq, Debug)] struct Place { at: i32, n: i32, np: i32, i: i32 }
/// A picture cut into squares of `side` patches: every patch's place, the patches square by square, and the squares.
fn squares(gw: usize, gh: usize, side: usize) -> (Vec<Place>, Vec<u32>, Vec<Place>) {
    let (mut place, mut order, mut all, mut at) = (vec![Place { at: 0, n: 0, np: 0, i: 0 }; gw * gh], vec![], vec![], 0);
    for y0 in (0..gh).step_by(side) { for x0 in (0..gw).step_by(side) {
        let (w, h) = (side.min(gw - x0), side.min(gh - y0));
        let s = Place { at: at as i32, n: (w * h) as i32, np: (w * h).next_multiple_of(32) as i32, i: order.len() as i32 };
        for i in 0..w * h { let t = (y0 + i / w) * gw + x0 + i % w; place[t] = Place { i: i as i32, ..s }; order.push(t as u32); }
        all.push(s);
        at += s.np as usize;
    } }
    (place, order, all)
}
/// The learned places for `gw` x `gh` patches, in a straight line between the middles of the square's cells; beyond them lie zeros.
fn learned(table: &[f32], gw: usize, gh: usize, x: usize, y: usize, out: &mut [f32]) {
    let on = |i: usize, n: usize| { let p = (i as f64 + 0.5) * SIDE as f64 / n as f64 - 0.5; let a = p.floor(); [(a as i64, 1.0 - (p - a)), (a as i64 + 1, p - a)] };
    for (py, fy) in on(y, gh) { for (px, fx) in on(x, gw) {
        let f = (fx * fy) as f32;
        if f == 0.0 || !(0..SIDE as i64).contains(&px) || !(0..SIDE as i64).contains(&py) { continue; }
        for (o, t) in out.iter_mut().zip(&table[(py as usize * SIDE + px as usize) * D..][..D]) { *o += t * f; }
    } }
}

pub struct Eyes {
    #[cfg(target_os = "linux")]
    hotspot: Option<std::cell::RefCell<crate::thermal::Pacer>>,
    w: *mut u8, locked: bool, first: Vec<f32>, places: Vec<f32>, start: Vec<f32>,
    eps: f32, k: Kernels, quant: Option<Quant>, layer_stride: usize, tail_off: usize,
}
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, gemm: Kernel, gemm_q: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, fold: Kernel, act: Kernel }

impl Eyes {
    // The picture reader also runs on its own in `see`. Weight staging
    // already limits the queue to two layers. For large pictures even
    // one attention layer can span several sensor intervals.
    #[cfg(target_os = "linux")]
    fn pace(&self, main: Stream, large: bool) {
        if let Some(pacer) = &self.hotspot {
            if large { main.sync(); }
            pacer.borrow_mut().tick(main);
        }
    }

    /// Hands out the working memory for `gw` x `gh` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, gw: usize, gh: usize) -> ([Ptr; 16], Ptr) {
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let filled = squares(gw, gh, SIDE).2.iter().map(|s| s.np as usize).sum::<usize>().max(np);
        let split = filled * 2 * HEADS * HD * 2;
        let scores = HEADS * (QUERIES * np).max(SQUARE * SQUARE.min(filled)) * 4;
        let mut at = at;
        let sizes = [LAYER, LAYER, n * D * 4, n * H.max(D) * 4, split, split, split, scores, scores, HEADS * SQUARE * 4, HEADS * (QUERIES * np.div_ceil(PART)).max(SQUARE) * 128 * 4, n.min(WIDE) * F * 4, gw.max(gh) * FREQS * 2 * 4, n * 16, n * 16, n * 8];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at.max(p[4] + TAIL.next_multiple_of(4096) as Ptr)) // the last matrices take the place of queries, keys, values and what follows
    }
}

impl Reader for Eyes {
    fn load(file: &Path) -> Result<Eyes, String> {
        #[cfg(target_os = "linux")]
        let hotspot = crate::thermal::Pacer::from_env(&hip::gpu().pci)?.map(std::cell::RefCell::new);
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim")) != (LAYERS, D, F, HEADS, PATCH, 2, H) || Kind::of(&g) != Some(Kind::Muse) {
            return Err(format!("{} is not the picture reader of Muse Glimmer 1.5 30B", file.display()));
        }
        let floats = |n: &str, len: usize| g.floats(n).and_then(|v| if v.len() == len { Ok(v) } else { Err(format!("{n}: unexpected size")) });
        let legacy = (0..LAYERS).all(|l| QSLOTS.iter().all(|&(name, _, _, _)| g.tensor(&format!("v.blk.{l}.{name}.weight")).is_ok_and(|t| [gguf::BF16, gguf::F16].contains(&t.ty))));
        let (layer_stride, quant): (usize, Option<Quant>) = if legacy { (LAYER, None) } else {
            let mut at = 0usize;
            let mut parts = [QPart { fmt: 0, w: 0, bias: 0, k: 0, n: 0, ycol: 0 }; 6];
            for (i, &(name, k, n, ycol)) in QSLOTS.iter().enumerate() {
                let t = g.tensor(&format!("v.blk.0.{name}.weight"))?;
                let fmt = match t.ty { gguf::BF16 | gguf::F16 => 0, gguf::Q8_0 => 1, gguf::Q4_1 => 2, ty => return Err(format!("v.blk.0.{name}.weight: type {ty} is not supported in the picture reader of Muse Glimmer 1.5 30B")) };
                if t.dims[0] != k || t.count() != k * n { return Err(format!("v.blk.0.{name}.weight: unexpected size")); }
                let wb = match fmt { 0 => k * n * 2, 1 => (k / 32 * 34) * n, _ => (k / 32 * 20) * n };
                at = at.next_multiple_of(16);
                let w = at; at += wb;
                at = at.next_multiple_of(4);
                let bias = at; at += n * 4;
                parts[i] = QPart { fmt, w, bias, k, n, ycol };
            }
            let norms = at.next_multiple_of(4);
            let stride = (norms + 4 * D * 4).next_multiple_of(4096);
            if stride > LAYER { return Err("the picture reader layout is larger than expected".into()); }
            (stride, Some(Quant { parts, norms }))
        };
        let tail_off = LAYERS * layer_stride;
        let size = (tail_off + TAIL).next_multiple_of(4096);
        let w = mem::big_host(size)?;
        let locked = mem::lock(w, 1, size, 256 << 20) == 1;
        let put = |at: usize, v: &[f32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, w.add(at), v.len() * 4) };
        // (name, elements, where it goes, format): 0 = BF16/F16 made BF16 here, 1 = Q8_0, 2 = Q4_1 as in the file
        let mut jobs: Vec<(String, usize, usize, i32)> = vec![];
        if let Some(q) = &quant {
            for l in 0..LAYERS {
                let base = l * layer_stride;
                for (i, &(name, k, n, _)) in QSLOTS.iter().enumerate() {
                    let part = q.parts[i];
                    let tensor = format!("v.blk.{l}.{name}.weight");
                    let t = g.tensor(&tensor)?;
                    let ok = t.dims[0] == k && t.count() == k * n && match part.fmt { 0 => [gguf::BF16, gguf::F16].contains(&t.ty), 1 => t.ty == gguf::Q8_0, _ => t.ty == gguf::Q4_1 };
                    if !ok { return Err(format!("{tensor}: unexpected type or size")); }
                    jobs.push((tensor, k * n, base + part.w, part.fmt));
                    put(base + part.bias, &floats(&format!("v.blk.{l}.{name}.bias"), n)?);
                }
                for (i, name) in ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].iter().enumerate() { put(base + q.norms + i * D * 4, &floats(&format!("v.blk.{l}.{name}"), D)?); }
            }
        } else {
            for l in 0..LAYERS {
                let mut at = l * LAYER;
                for p in PARTS {
                    let names: &[&str] = if p.0.is_empty() { &["attn_q", "attn_k", "attn_v"] } else { &[p.0] };
                    let each = p.2 / names.len();
                    for (i, n) in names.iter().enumerate() {
                        jobs.push((format!("v.blk.{l}.{n}.weight"), p.1 * each, at + i * p.1 * each * 2, 0));
                        put(at + p.1 * p.2 * 2 + i * each * 4, &floats(&format!("v.blk.{l}.{n}.bias"), each)?);
                    }
                    at += bytes(p);
                }
                for (i, n) in ["ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias"].iter().enumerate() { put(at + i * D * 4, &floats(&format!("v.blk.{l}.{n}"), D)?); }
            }
        }
        let mut at = tail_off;
        for p in ENDS { jobs.push((format!("{}.weight", p.0), p.1 * p.2, at, 0)); put(at + p.1 * p.2 * 2, &vec![0.0; p.2]); at += bytes(p); }
        for (i, n) in ["v.post_ln.weight", "v.post_ln.bias"].iter().enumerate() { put(at + i * D * 4, &floats(n, D)?); }
        for j in &jobs { let t = g.tensor(&j.0)?; if (j.3 == 0 && ![gguf::BF16, gguf::F16].contains(&t.ty)) || t.count() != j.1 { return Err(format!("{}: unexpected type or size", j.0)); } }
        jobs.sort_by_key(|j| g.tensor(&j.0).unwrap().off);
        let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), w as usize);
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    let t = g.tensor(&j.0).unwrap();
                    let got = g.read(t, 0, j.1, &mut buf).and_then(|d| if j.3 == 0 { crate::picture::as_bf16(d, t.ty, &j.0) } else { Ok(std::borrow::Cow::Borrowed(d)) });
                    match got { Ok(d) => unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), (to + j.2) as *mut u8, d.len()) }, Err(e) => { *err.lock().unwrap() = Some(e); break; } }
                }
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        // The first matrix takes two frames of a film; a picture is the same frame twice. Turned: for each value of a patch its weights.
        let (a, b) = (floats("v.patch_embd.weight", PX * D)?, floats("v.patch_embd.weight.1", PX * D)?);
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = a[o * PX + k] + b[o * PX + k]; } }
        let module = Module::load(hip::gpu().muse())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), gemm: k("v_mul"), gemm_q: k("v_mul_q"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), fold: k("v_fold"), act: k("v_act") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        Ok(Eyes {
            #[cfg(target_os = "linux")]
            hotspot,
            w, locked, first, places: floats("v.position_embd.weight", SIDE * SIDE * D)?, start: [floats("v.pre_ln.weight", D)?, floats("v.pre_ln.bias", D)?].concat(), eps, k, quant, layer_stride, tail_off,
        })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.gw * 2, p.gh * 2).1 as usize }

    fn read(&self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) {
        if pic.seen().is_some() { return; }
        let px = pic.take_patches();
        let (gw, gh) = (pic.gw * 2, pic.gh * 2);
        let n = gw * gh;
        let k = &self.k;
        let ([wa, wb, x, h, q, kk, v, s, p, z, part, ta, rot, near, far, order], _) = Self::lay(at, gw, gh);
        // the first layer on the CPU, in strips of outputs that stay in its cache; then the learned places and the first norm
        let mut e = vec![0f32; n * D];
        let (first, table, start, eps) = (&self.first, &self.places, &self.start, self.eps);
        each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
            for (i, o) in out.chunks_mut(D).enumerate() {
                learned(table, gw, gh, (c * 64 + i) % gw, (c * 64 + i) / gw, o);
                let mean = o.iter().map(|&x| x as f64).sum::<f64>() / D as f64;
                let r = 1.0 / (o.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / D as f64 + eps as f64).sqrt();
                for (j, o) in o.iter_mut().enumerate() { *o = ((*o as f64 - mean) * r) as f32 * start[j] + start[D + j]; }
            }
        });
        // cosine and sine for every place, counted from 1, and frequency
        let side = gw.max(gh);
        let mut r = vec![0f32; side * FREQS * 2];
        for pos in 0..side { for i in 0..FREQS {
            let f = (pos + 1) as f64 * 10000f64.powf(-(i as f64) / FREQS as f64);
            (r[(pos * FREQS + i) * 2], r[(pos * FREQS + i) * 2 + 1]) = (f.cos() as f32, f.sin() as f32);
        } }
        let (squared, one) = (squares(gw, gh, SIDE), squares(gw, gh, side));
        let both = [squared.1.clone(), one.1.clone()].concat();
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        main.copy_h2d(near, squared.0.as_ptr() as _, n * 16);
        main.copy_h2d(far, one.0.as_ptr() as _, n * 16);
        main.copy_h2d(order, both.as_ptr() as _, n * 8);
        main.zero(v, (kk - q) as usize);
        main.sync();
        let fetch = |to: Ptr, from: usize, n: usize| { let from = unsafe { self.w.add(from) } as *const u8; if self.locked { copy.copy_h2d(to, from, n) } else { ferry.copy_h2d(&copy, to, from, n) } };
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 128, &Norm { x, w, y, n: D as i32, eps });
        // part `m` at `w` for t patches: to y, or added to `add`
        let mul = |m: Part, w: Ptr, t: usize, x: Ptr, y: Ptr, add: Ptr| main.launch(k.gemm, (g(t, 128), g(m.2, 128)), 128, &Mul { w, x, add, y, t: t as i32, k: m.1 as i32, n: m.2 as i32, gelu: 0, bias: w + (m.1 * m.2 * 2) as Ptr });
        let act = |x: Ptr, n: usize| main.launch(k.act, (g(n, 1024), 1), 256, &Act { x }); // the last group may run on into the rest of its 4096-byte page, which is free
        let qmul = |p: QPart, w: Ptr, t: usize, xx: Ptr, yy: Ptr, add: Ptr, ystride: usize| main.launch(k.gemm_q, (g(t, 128), g(p.n, 128)), 128, &QMul { w: w + p.w as Ptr, x: xx, add, y: yy, bias: w + p.bias as Ptr, t: t as i32, k: p.k as i32, n: p.n as i32, fmt: p.fmt, ystride: ystride as i32, ycol: p.ycol as i32 });
        let qp = self.quant.as_ref().map(|q| (q.parts, q.norms));
        let (ready, done) = ([Event::new(), Event::new()], [Event::new(), Event::new()]);
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(done[i]);
            fetch(w, l * self.layer_stride, self.layer_stride);
            copy.record(ready[i]);
            main.wait_event(ready[i]);
            let (norms_at, old_mat) = if let Some((_, norms)) = &qp {
                (w + *norms as Ptr, None)
            } else {
                let mut at = w;
                let mat: [Ptr; 4] = PARTS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
                (at, Some(mat))
            };
            let (place, order, groups) = if whole_picture(l) { (far, order + (n * 4) as Ptr, &one.2) } else { (near, order, &squared.2) };
            norm(norms_at, h);
            for o in (0..n).step_by(WIDE) {
                let c = WIDE.min(n - o);
                let hx = h + (o * D * 4) as Ptr;
                if let Some((parts, _)) = &qp {
                    for p in &parts[..3] { qmul(*p, w, c, hx, ta, 0, 3 * D); }
                } else {
                    mul(PARTS[0], old_mat.unwrap()[0], c, hx, ta, 0);
                }
                main.launch(k.split, (c as u32, 1), 256, &Split { x: ta, rot, place, q, k: kk, v, t0: o as i32, gw: gw as i32 });
            }
            for s0 in groups {
                let (cnt_all, np, off) = (s0.n as usize, s0.np as usize, (s0.at as usize * 2 * HEADS * HD * 2) as Ptr);
                let most = if np <= SQUARE { SQUARE } else { QUERIES };
                for q0 in (0..cnt_all).step_by(most) {
                    #[cfg(target_os = "linux")]
                    if cnt_all > 4096 && q0 % 2048 == 0 { self.pace(main, true); }
                    let cnt = most.min(cnt_all - q0);
                    let a = Look { q: q + off, k: kk + off, v: v + off, s, p, z, part, o: 0, n: s0.n, np: s0.np, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32, most: most as i32 };
                    main.launch(k.dot, ((HEADS * most / 128) as u32, g(cnt_all, 128)), 256, &a);
                    main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                    main.launch(k.val, ((HEADS * most / 128) as u32, a.parts as u32), 256, &a);
                    main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &Sum { part, z, o: h, order: order + ((s0.i as usize + q0) * 4) as Ptr, parts: a.parts, most: a.most });
                }
            }
            if let Some((parts, _)) = &qp {
                qmul(parts[3], w, n, h, 0, x, D);
            } else {
                mul(PARTS[1], old_mat.unwrap()[1], n, h, 0, x);
            }
            norm(norms_at + (2 * D * 4) as Ptr, h);
            for o in (0..n).step_by(WIDE) {
                let (c, off) = (WIDE.min(n - o), (o * D * 4) as Ptr);
                #[cfg(target_os = "linux")]
                if n > 4096 && o % 4096 == 0 { self.pace(main, true); }
                if let Some((parts, _)) = &qp {
                    qmul(parts[4], w, c, h + off, ta, 0, F);
                    act(ta, c * F);
                    qmul(parts[5], w, c, ta, 0, x + off, D);
                } else {
                    mul(PARTS[2], old_mat.unwrap()[2], c, h + off, ta, 0);
                    act(ta, c * F);
                    mul(PARTS[3], old_mat.unwrap()[3], c, ta, 0, x + off);
                }
            }
            main.record(done[i]);
            #[cfg(target_os = "linux")]
            self.pace(main, n > 4096);
        }
        // four patches become one, then the model's own width
        main.sync();
        copy.sync();
        fetch(q, self.tail_off, TAIL);
        copy.sync();
        let cells = n / 4;
        let mut at = q;
        let mat: [Ptr; 3] = ENDS.map(|m| { let p = at; at += bytes(m) as Ptr; p });
        norm(at, h);
        main.launch(k.fold, (cells as u32, 1), 128, &Fold { x: h, y: x, gw: gw as i32 });
        mul(ENDS[0], mat[0], cells, x, h, 0);
        act(h, cells * 4096);
        mul(ENDS[1], mat[1], cells, h, x, 0);
        act(x, cells * 4096);
        mul(ENDS[2], mat[2], cells, x, h, 0);
        let mut out = vec![0f32; cells * H];
        main.sync();
        main.copy_d2h(out.as_mut_ptr() as _, h, out.len() * 4);
        main.sync();
        for e in ready.into_iter().chain(done) { e.free(); }
        pic.set_seen(out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn cut_into_squares() {
        let (place, order, all) = squares(70, 40, 32);
        assert_eq!(all.iter().map(|s| (s.at, s.n, s.np, s.i)).collect::<Vec<_>>(), [(0, 1024, 1024, 0), (1024, 1024, 1024, 1024), (2048, 192, 192, 2048), (2240, 256, 256, 2240), (2496, 256, 256, 2496), (2752, 48, 64, 2752)]);
        assert!(order.iter().enumerate().all(|(i, &t)| { let p = place[t as usize]; let s = all.iter().find(|s| s.at == p.at).unwrap(); (s.i + p.i) as usize == i }));
        assert_eq!(order[1024 + 33], 70 + 33);
        let (_, order, all) = squares(70, 40, 70);
        assert!(all.len() == 1 && order.iter().enumerate().all(|(i, &t)| i == t as usize));
    }
    #[test] fn every_picture_fits() {
        // the longest pictures for every width, in tokens; shorter ones take less
        let most = (1..=4096).map(|w| Eyes::lay(0, 2 * w, 4096 / w * 2).1 as usize).max().unwrap();
        assert!(most <= MOST && MOST - most < 1 << 20, "{most}");
    }
    #[test] fn learned_places() {
        let table: Vec<f32> = (0..SIDE * SIDE * D).map(|i| (i / D) as f32 + 1.0).collect(); // each place holds its own number
        let at = |gw, gh, x, y| { let mut o = vec![0f32; D]; learned(&table, gw, gh, x, y, &mut o); o[7] };
        assert_eq!((at(32, 32, 5, 3), at(16, 32, 0, 1), at(32, 16, 0, 0)), ((3 * 32 + 6) as f32, 33.5, 17.0));
        assert_eq!(at(64, 32, 0, 0), 0.75); // a quarter of it lies beyond the edge
    }
}
