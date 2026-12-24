// Pictures. The platform decoder opens the file, the picture is cut into patches the way the model was trained, and the model's picture
// reader (a 30-layer transformer in a file of its own) turns every 28 x 28 pixels into the input of one token.
//
// The reader's 3.2 GiB stay in page-locked RAM. They stream through the GPU layer by layer while a picture is read, so no VRAM
// is taken from the experts for good.
use crate::gguf::{self, Aligned, Gguf};
use crate::hip::{self, Event, Ferry, Kernel, Module, Ptr, Stream};
use crate::mem;
use crate::nemochonk::model::H;
use std::collections::{hash_map::DefaultHasher, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock};

/// Whose picture reader a picture is prepared for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Nemo, Qwen, Muse, Deep }
impl Kind {
    pub fn of(g: &Gguf) -> Option<Kind> { match g.meta.get("clip.projector_type").or(g.meta.get("clip.vision.projector_type")) { Some(gguf::Value::Str(s)) if s == b"pixtral" => Some(Kind::Nemo), Some(gguf::Value::Str(s)) if s == b"qwen3vl_merger" => Some(Kind::Qwen), Some(gguf::Value::Str(s)) if s == b"muse-glimmer-1.5" => Some(Kind::Muse), Some(gguf::Value::Str(s)) if s == b"deepseek41v" => Some(Kind::Deep), _ => None } }
    pub fn for_model(f: crate::tok::Family) -> Kind { match f { crate::tok::Family::Tekken => Kind::Nemo, crate::tok::Family::Qwen => Kind::Qwen, crate::tok::Family::Muse => Kind::Muse, crate::tok::Family::DeepSeek => Kind::Deep } }
}
/// A model's picture reader. Each stays in page-locked RAM and borrows VRAM only while it reads.
pub trait Reader: Sized {
    fn load(file: &Path) -> Result<Self, String>;
    /// VRAM needed to read this picture.
    fn room(p: &Picture) -> usize;
    /// Reads the picture, using the VRAM from `at` on.
    fn read(&self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry);
}

pub const QWEN_PATCH: usize = 16;
const QWEN_CELL: usize = 32;
pub const MUSE_PATCH: usize = 14;
const MUSE_CELL: usize = 28;
const MUSE_TOKENS: usize = 4096; // the most one picture gets
pub const DEEP_PATCH: usize = 14;
pub const DEEP_FOLD: usize = 3; // patches of a token, across and down
const DEEP_TOKENS: usize = 1024; // the most one picture gets, with its marks
const DEEP_PIXELS: f64 = 295936.0; // smaller pictures are enlarged
/// Pixels a picture has for Qwen4. The model itself would take up to four times the most, 16,384 tokens for one picture.
const QWEN_PIXELS: (usize, usize) = (65536, 4096 * QWEN_CELL * QWEN_CELL);

const PATCH: usize = 14;
const CELL: usize = 28; // pixels of one token: 2 x 2 patches
const LONGEST: usize = 1540;
const MAX_PIXELS: usize = 120_000_000;
const D: usize = 2048;
const F: usize = 6144;
const HEADS: usize = 16;
const HD: usize = 128;
const LAYERS: usize = 30;
const PX: usize = 3 * PATCH * PATCH;
const QUERIES: usize = 256; // patches per attention batch
const PART: usize = 1024; // patches they look at per workgroup
const MLP: usize = 2048; // patches per pass of the wide layers
const MEAN: [f32; 3] = [0.48145467, 0.4578275, 0.40821072];
const STD: [f32; 3] = [0.26862955, 0.2613026, 0.2757771];

pub struct Rgb { pub w: usize, pub h: usize, pub px: Vec<u8> }

#[cfg(windows)]
#[path = "picture_windows.rs"]
mod decoder;
#[cfg(target_os = "linux")]
#[cfg_attr(feature = "pillow", path = "picture_pillow.rs")]
#[cfg_attr(not(feature = "pillow"), path = "picture_linux.rs")]
mod decoder;
pub use decoder::open;

pub fn base64(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3);
    let (mut v, mut n) = (0u32, 0);
    for b in s.bytes() {
        let x = match b { b'A'..=b'Z' => b - b'A', b'a'..=b'z' => b - b'a' + 26, b'0'..=b'9' => b - b'0' + 52, b'+' | b'-' => 62, b'/' | b'_' => 63, b'=' | b'\n' | b'\r' | b' ' => continue, _ => return Err("the picture's base64 text is damaged".into()) };
        v = v << 6 | x as u32;
        n += 6;
        if n >= 8 { n -= 8; out.push((v >> n) as u8); }
    }
    Ok(out)
}

/// The picture behind a data: URL (or bare base64).
pub fn from_url(kind: Kind, url: &str) -> Result<Arc<Picture>, String> {
    if url.starts_with("http:") || url.starts_with("https:") || url.starts_with("file:") { return Err("pictures must come along as a data: URL; this server does not fetch links".into()); }
    let data = match url.strip_prefix("data:") { None => url, Some(d) => match d.split_once(',') { Some((head, d)) if head.ends_with(";base64") => d, _ => return Err("a data: URL of a picture must be in base64".into()) } };
    let mut h = DefaultHasher::new();
    data.hash(&mut h);
    Ok(Arc::new(Picture::new(kind, h.finish(), &open(&base64(data)?)?)?))
}
/// The latest pictures. Clients send all pictures of a chat again with every message.
#[derive(Default)]
pub struct Album(Mutex<VecDeque<(u64, usize, Arc<Picture>)>>);
impl Album {
    pub fn get(&self, kind: Kind, url: &str) -> Result<Arc<Picture>, String> {
        let mut h = DefaultHasher::new();
        url.hash(&mut h);
        let key = (h.finish(), url.len());
        if let Some(p) = { let mut a = self.0.lock().unwrap(); let i = a.iter().position(|x| (x.0, x.1) == key); i.map(|i| { let x = a.remove(i).unwrap(); let p = x.2.clone(); a.push_back(x); p }) } { return Ok(p); }
        let p = from_url(kind, url)?;
        let mut a = self.0.lock().unwrap();
        a.push_back((key.0, key.1, p.clone()));
        if a.len() > 32 { a.pop_front(); }
        Ok(p)
    }
}

// ---------------------------------------------------------------- picture -> patches
/// Width and height in tokens.
fn grid(w: usize, h: usize) -> (usize, usize) {
    let ratio = w.max(h) as f64 / LONGEST as f64;
    let fit = |x: usize| if ratio > 1.0 { ((x as f64 / ratio).round_ties_even() as usize).max(1) } else { x };
    (fit(w).div_ceil(CELL), fit(h).div_ceil(CELL))
}
/// Cubic weights of four neighbours for every output pixel, as OpenCV has them.
fn cubic(from: usize, to: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    (0..to).map(|i| {
        let pos = ((i as f64 + 0.5) * (from as f64 / to as f64) - 0.5) as f32;
        let base = pos.floor();
        let (x, y) = (pos - base, 1.0 - (pos - base));
        let w = [A * x * y * y, ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0, ((A + 2.0) * y - (A + 3.0)) * y * y + 1.0];
        (std::array::from_fn(|j| (base as i64 + j as i64 - 1).clamp(0, from as i64 - 1) as usize), [w[0], w[1], w[2], 1.0 - w[0] - w[1] - w[2]])
    }).collect()
}
/// Resized, normalized and cut up: for each patch 3 colours x 14 rows x 14 columns.
fn patches(img: &Rgb, gw: usize, gh: usize) -> Vec<f32> {
    let (w, h) = (gw * CELL, gh * CELL);
    let (cols, rows) = (cubic(img.w, w), cubic(img.h, h));
    let mut out = vec![0f32; w / PATCH * (h / PATCH) * PX];
    let one_to_one = (w, h) == (img.w, img.h);
    each_chunk(&mut out, w / PATCH * PX, |py, band| {
        for dy in 0..PATCH {
            let row = &rows[py * PATCH + dy];
            for (x, col) in cols.iter().enumerate() {
                let mut c = [0f32; 3];
                if one_to_one { let p = ((py * PATCH + dy) * w + x) * 3; for k in 0..3 { c[k] = img.px[p + k] as f32; } }
                else { for j in 0..4 { for i in 0..4 { let (p, f) = ((row.0[j] * img.w + col.0[i]) * 3, col.1[i] * row.1[j]); for k in 0..3 { c[k] += img.px[p + k] as f32 * f; } } } }
                for k in 0..3 { band[x / PATCH * PX + (k * PATCH + dy) * PATCH + x % PATCH] = (c[k] / 255.0 - MEAN[k]) / STD[k]; }
            }
        }
    });
    out
}
/// Runs `f` on equal pieces of `v` on several threads.
pub fn each_chunk<T: Send>(v: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync) {
    let work = Mutex::new(v.chunks_mut(size).enumerate());
    std::thread::scope(|s| for _ in 0..12 { s.spawn(|| loop { let x = work.lock().unwrap().next(); match x { Some((i, c)) => f(i, c), None => break } }); });
}

/// Qwen4: width and height in tokens. Whole cells, about the same shape, not too few and not too many pixels.
fn qwen_grid(w: usize, h: usize) -> Result<(usize, usize), String> {
    if w.max(h) > 200 * w.min(h) { return Err(format!("a picture of {w} x {h} pixels is too narrow")); }
    let (fw, fh, c) = (w as f64, h as f64, QWEN_CELL as f64);
    let near = |x: f64| ((x / c).round_ties_even() as usize).max(1);
    let (gw, gh) = (near(fw), near(fh));
    let px = gw * gh * QWEN_CELL * QWEN_CELL;
    Ok(if px > QWEN_PIXELS.1 {
        let by = (fw * fh / QWEN_PIXELS.1 as f64).sqrt();
        (((fw / by / c).floor() as usize).max(1), ((fh / by / c).floor() as usize).max(1))
    } else if px < QWEN_PIXELS.0 {
        let by = (QWEN_PIXELS.0 as f64 / (fw * fh)).sqrt();
        ((fw * by / c).ceil() as usize, (fh * by / c).ceil() as usize)
    } else { (gw, gh) })
}
/// Muse: width and height in tokens. No more pixels than the picture has, and of the four nearest grids the one most like it in shape.
fn muse_grid(w: usize, h: usize) -> (usize, usize) {
    let (mut fh, mut fw) = (h as f64 / MUSE_CELL as f64, w as f64 / MUSE_CELL as f64);
    let ratio = fw / fh;
    if fh * fw > MUSE_TOKENS as f64 { fh = (MUSE_TOKENS as f64 / ratio).sqrt(); fw = fh * ratio; }
    let mut best: Option<(f64, usize, usize)> = None;
    for a in [fh.floor(), fh.ceil()] { for b in [fw.floor(), fw.ceil()] {
        let (gh, gw, off) = (a as usize, b as usize, (a / b - h as f64 / w as f64).abs());
        if gh < 1 || gw < 1 || gh * gw > MUSE_TOKENS { continue; }
        if best.is_none_or(|x| off < x.0 || off == x.0 && gh * gw > x.1 * x.2) { best = Some((off, gw, gh)); }
    } }
    best.map_or(((fw.round_ties_even() as usize).max(1), (fh.round_ties_even() as usize).max(1)), |x| (x.1, x.2))
}
/// DeepSeek: width and height in patches, as its own preparation finds them.
fn deep_grid(w: usize, h: usize) -> (usize, usize) {
    let (mut w, mut h) = (w as f64, h as f64);
    if w * h < DEEP_PIXELS { let by = (DEEP_PIXELS / (w * h)).sqrt(); (w, h) = ((w * by).floor().max(1.0), (h * by).floor().max(1.0)); }
    let (p, cell) = (DEEP_PATCH as f64, (DEEP_PATCH * DEEP_FOLD) as f64);
    let (gw, gh) = ((w / p).ceil() as usize, (h / p).ceil() as usize);
    if deep_tokens(gw.div_ceil(DEEP_FOLD), gh.div_ceil(DEEP_FOLD)) <= DEEP_TOKENS { return (gw, gh); }
    let r = h / w;
    let mw = ((DEEP_TOKENS - 2) as f64 / r + 0.25).sqrt() - 0.5;
    let mh = mw * r;
    if mw < 1.0 { return (DEEP_FOLD, (DEEP_TOKENS - 2) / 2 * DEEP_FOLD); }
    if mh < 1.0 { return ((DEEP_TOKENS - 3) * DEEP_FOLD, DEEP_FOLD); }
    let by = (mw.floor() * cell / w).min(mh.floor() * cell / h);
    (((w * by / p).floor() as usize).max(1), ((h * by / p).floor() as usize).max(1))
}
/// A mark before the picture, one after each row, and one behind it.
fn deep_tokens(gw: usize, gh: usize) -> usize { gh * (gw + 1) + 2 }
/// The picture in its own shape in the middle, grey beside it.
fn deep_patches(img: &Rgb, gw: usize, gh: usize) -> Vec<f32> {
    let (w, h) = (gw * DEEP_PATCH, gh * DEEP_PATCH);
    let (own, want) = (img.w as f64 / img.h as f64, w as f64 / h as f64);
    let (mut iw, mut ih) = (w, h);
    if own > want { ih = ((img.h as f64 / img.w as f64 * w as f64).round_ties_even() as usize).clamp(1, h); }
    if own < want { iw = ((img.w as f64 / img.h as f64 * h as f64).round_ties_even() as usize).clamp(1, w); }
    let px = resize(img, iw, ih, false);
    if (iw, ih) == (w, h) { return cut::<DEEP_PATCH>(&px, w, h); }
    let (x, y) = (((w - iw) as f64 * 0.5).round_ties_even() as usize, ((h - ih) as f64 * 0.5).round_ties_even() as usize);
    let mut all = vec![127u8; w * h * 3];
    for (r, row) in px.chunks_exact(iw * 3).enumerate() { all[((y + r) * w + x) * 3..][..iw * 3].copy_from_slice(row); }
    cut::<DEEP_PATCH>(&all, w, h)
}
/// The cubic filter of the Python imaging library, which Qwen4 was trained with, or its Lanczos filter, for Muse: shrinking averages over all the pixels that
/// end up in one. For every output pixel the first input pixel and the weights from there on.
fn smooth(from: usize, to: usize, lanczos: bool) -> Vec<(usize, Vec<f32>)> {
    let scale = from as f64 / to as f64;
    let wide = scale.max(1.0);
    let sinc = |x: f64| if x == 0.0 { 1.0 } else { (x * std::f64::consts::PI).sin() / (x * std::f64::consts::PI) };
    let reach = if lanczos { 3.0 } else { 2.0 };
    let f = |x: f64| { let x = x.abs(); if lanczos { if x < 3.0 { sinc(x) * sinc(x / 3.0) } else { 0.0 } } else if x < 1.0 { (1.5 * x - 2.5) * x * x + 1.0 } else if x < 2.0 { ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0 } else { 0.0 } };
    (0..to).map(|i| {
        let mid = (i as f64 + 0.5) * scale;
        let (a, b) = (((mid - reach * wide + 0.5) as i64).max(0) as usize, ((mid + reach * wide + 0.5) as usize).min(from));
        let w: Vec<f64> = (a..b).map(|x| f((x as f64 + 0.5 - mid) / wide)).collect();
        let sum: f64 = w.iter().sum();
        (a, w.iter().map(|x| (x / sum) as f32).collect())
    }).collect()
}
/// First the rows, then the columns, whole colour values after each, as in that library.
fn resize(img: &Rgb, w: usize, h: usize, lanczos: bool) -> Vec<u8> {
    let whole = |v: f32| (v + 0.5).clamp(0.0, 255.0) as u8;
    let mut wide = vec![0u8; w * img.h * 3];
    if w == img.w { wide.copy_from_slice(&img.px); } else {
        let cols = smooth(img.w, w, lanczos);
        each_chunk(&mut wide, w * 3, |y, out| for (o, (a, f)) in out.chunks_mut(3).zip(&cols) {
            let mut c = [0f32; 3];
            for (p, f) in img.px[(y * img.w + a) * 3..].chunks(3).zip(f) { for k in 0..3 { c[k] += p[k] as f32 * f; } }
            for k in 0..3 { o[k] = whole(c[k]); }
        });
    }
    if h == img.h { return wide; }
    let rows = smooth(img.h, h, lanczos);
    let mut out = vec![0u8; w * h * 3];
    each_chunk(&mut out, w * 3, |y, out| {
        let (a, f) = &rows[y];
        let mut sum = vec![0f32; w * 3];
        for (i, f) in f.iter().enumerate() { for (s, p) in sum.iter_mut().zip(&wide[(a + i) * w * 3..]) { *s += *p as f32 * f; } }
        for (o, s) in out.iter_mut().zip(&sum) { *o = whole(*s); }
    });
    out
}
/// 2 x 2 patches make a cell. For Qwen4 and Muse.
fn even_patches<const P: usize>(img: &Rgb, gw: usize, gh: usize, lanczos: bool) -> Vec<f32> { let (w, h) = (gw * 2 * P, gh * 2 * P); cut::<P>(&resize(img, w, h, lanczos), w, h) }
/// For each patch 3 colours x P rows x P columns, from -1 to 1.
fn cut<const P: usize>(px: &[u8], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0f32; w * h * 3];
    each_chunk(&mut out, w * P * 3, |py, band| for dy in 0..P { for x in 0..w { for k in 0..3 {
        band[x / P * (3 * P * P) + (k * P + dy) * P + x % P] = (px[((py * P + dy) * w + x) * 3 + k] as f32 / 255.0 - 0.5) / 0.5;
    } } });
    out
}

/// A picture on its way to the model.
/// `gw` x `gh` tokens, made of `fine.0` x `fine.1` patches.
pub struct Picture { pub kind: Kind, pub id: u64, pub gw: usize, pub gh: usize, pub fine: (usize, usize), patches: Mutex<Vec<f32>>, seen: OnceLock<Vec<f32>> }
impl Picture {
    /// `id` stands for the picture's content: the same picture must always get the same one.
    pub fn new(kind: Kind, id: u64, img: &Rgb) -> Result<Picture, String> {
        if kind == Kind::Deep {
            let (w, h) = deep_grid(img.w, img.h);
            return Ok(Picture { kind, id, gw: w.div_ceil(DEEP_FOLD), gh: h.div_ceil(DEEP_FOLD), fine: (w, h), patches: Mutex::new(deep_patches(img, w, h)), seen: OnceLock::new() });
        }
        let (gw, gh) = match kind { Kind::Nemo => grid(img.w, img.h), Kind::Qwen => qwen_grid(img.w, img.h)?, _ => muse_grid(img.w, img.h) };
        Ok(Picture { kind, id, gw, gh, fine: (gw * 2, gh * 2), patches: Mutex::new(match kind { Kind::Nemo => patches(img, gw, gh), Kind::Qwen => even_patches::<QWEN_PATCH>(img, gw, gh, false), _ => even_patches::<MUSE_PATCH>(img, gw, gh, true) }), seen: OnceLock::new() })
    }
    pub fn take_patches(&self) -> Vec<f32> { std::mem::take(&mut *self.patches.lock().unwrap()) }
    pub fn set_seen(&self, v: Vec<f32>) { let _ = self.seen.set(v); }
    /// Tokens it takes: one per cell; for DeepSeek also its marks; for NemoChonk also one after every row but the last (the end mark that follows is ordinary text).
    pub fn tokens(&self) -> usize { match self.kind { Kind::Nemo => self.gw * self.gh + self.gh - 1, Kind::Deep => deep_tokens(self.gw, self.gh), _ => self.gw * self.gh } }
    /// Stand-ins for its tokens in the text: no real tokens, and different ones for different pictures, so that comparing two
    /// texts also compares their pictures. Qwen4's also say how wide the picture is, because that decides about the positions of
    /// all tokens from there on (see `Places`): 10 bits after the first.
    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        (0..self.tokens() as u64).map(|i| {
            let x = (self.id ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xD6E8_FEB8_6659_FD93);
            1 << 31 | match self.kind { Kind::Nemo | Kind::Muse | Kind::Deep => (x >> 33) as u32, Kind::Qwen => (self.gw as u32) << 21 | (x >> 43) as u32 }
        })
    }
    /// What the model gets instead of token embeddings, H values per token; after `Eyes::read`.
    pub fn seen(&self) -> Option<&[f32]> { self.seen.get().map(|v| &v[..]) }
}

/// Qwen4's positions, token by token. Text counts on by one. All tokens of a picture stand at the same time, and beside it at
/// their row and column; the text after it goes on behind its longer side.
#[derive(Clone, Copy, Default)]
pub struct Places { next: u32, seen: u32, wide: u32 }
impl Places {
    /// Time, and row << 16 | column.
    pub fn step(&mut self, id: u32) -> [u32; 2] {
        if id >> 31 == 0 { self.next = self.next() + 1; self.seen = 0; return [self.next - 1, 0]; }
        self.wide = (id >> 21 & 1023).max(1);
        let i = self.seen;
        self.seen += 1;
        [self.next, i / self.wide << 16 | i % self.wide]
    }
    /// The position of a text token that comes next.
    pub fn next(&self) -> u32 { if self.seen == 0 { self.next } else { self.next + self.wide.max(self.seen.div_ceil(self.wide)) } }
}

// ---------------------------------------------------------------- the picture reader
#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, w: Ptr, y: Ptr, n: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, x: Ptr, add: Ptr, y: Ptr, t: i32, k: i32, n: i32, gelu: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Split { x: Ptr, rot: Ptr, y: Ptr, n: i32, np: i32, gw: i32, v: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Look { q: Ptr, k: Ptr, v: Ptr, s: Ptr, p: Ptr, z: Ptr, part: Ptr, o: Ptr, n: i32, np: i32, q0: i32, cnt: i32, parts: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gated { a: Ptr, b: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Fold { x: Ptr, y: Ptr, gw: i32 }

/// A layer's matrices, one after another in this order, then its two norms.
const PARTS: [(&str, usize, usize); 7] = [("attn_q", D, D), ("attn_k", D, D), ("attn_v", D, D), ("attn_out", D, D), ("ffn_gate", D, F), ("ffn_up", D, F), ("ffn_down", F, D)];
const LAYER: usize = (4 * D * D + 3 * D * F) * 2 + 2 * D * 4;
const TAIL: usize = (4 * D * D + D * H + H * H) * 2 + 2 * D * 4; // merger and projector, input norm and merger norm

pub struct Eyes { w: *mut u8, locked: bool, tail: *mut u8, first: Vec<f32>, stop: Vec<f32>, eps: f32, k: Kernels }
unsafe impl Send for Eyes {}
#[derive(Clone, Copy)]
struct Kernels { norm: Kernel, gemm: Kernel, split: Kernel, dot: Kernel, soft: Kernel, val: Kernel, sum: Kernel, gate: Kernel, fold: Kernel }

/// f32 values that are bf16 ones written out: exact, or an error.
fn exact_bf16(v: &[f32], name: &str) -> Result<Vec<u16>, String> { v.iter().map(|x| if x.to_bits() & 0xFFFF == 0 { Ok((x.to_bits() >> 16) as u16) } else { Err(format!("{name} has more precision than expected")) }).collect() }

/// The same for a matrix as it lies in the file. F16 files are made from BF16 weights, whose 8 digits fit into F16's 11: turned back,
/// they are what they were. The picture readers calculate with BF16.
pub fn as_bf16<'a>(d: &'a [u8], ty: u32, name: &str) -> Result<std::borrow::Cow<'a, [u8]>, String> {
    if ty == gguf::BF16 { return Ok(d.into()); }
    let v: Vec<f32> = d.chunks_exact(2).map(|c| gguf::f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
    Ok(exact_bf16(&v, name)?.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>().into())
}
/// Whether the picture reader in this file can be used, from its list of tensors alone: said at the start, not at the first picture.
pub fn usable(file: &Path, kind: Kind, width: usize) -> Result<(), String> {
    let g = Gguf::open(file)?;
    if Kind::of(&g) != Some(kind) { return Err(format!("{} is not a picture reader for this model", file.display())); }
    if g.int("clip.vision.projection_dim").is_some_and(|x| x as usize != width) { return Err(format!("{} belongs to a model of another size", file.display())); }
    let quant = kind == Kind::Muse;
    match g.tensors.values().find(|t| t.dims.len() > 1 && ![gguf::BF16, gguf::F16, gguf::F32].contains(&t.ty) && !(quant && [gguf::Q8_0, gguf::Q4_1].contains(&t.ty))) {
        Some(t) => Err(format!("{}: {} is quantized; pictures need the BF16 or the F16 file", file.display(), t.name)),
        None => Ok(()),
    }
}

impl Reader for Eyes {
    fn load(file: &Path) -> Result<Eyes, String> {
        let g = Gguf::open(file)?;
        let int = |k: &str| g.int(&format!("clip.vision.{k}")).unwrap_or(-1) as usize;
        if (int("block_count"), int("embedding_length"), int("feed_forward_length"), int("attention.head_count"), int("patch_size"), int("spatial_merge_size"), int("projection_dim"), int("preproc_image_size")) != (LAYERS, D, F, HEADS, PATCH, 2, H, LONGEST) || Kind::of(&g) != Some(Kind::Nemo) {
            return Err(format!("{} is not NemoChonk's picture reader", file.display()));
        }
        let size = (LAYERS * LAYER + TAIL).next_multiple_of(4096);
        let w = mem::big_host(size)?;
        let locked = mem::lock(w, 1, size, 256 << 20) == 1;
        // (tensor, elements, where it goes)
        let mut jobs: Vec<(String, usize, usize)> = vec![];
        for l in 0..LAYERS {
            let mut at = l * LAYER;
            for (n, k, r) in PARTS { jobs.push((format!("v.blk.{l}.{n}.weight"), k * r, at)); at += k * r * 2; }
        }
        let tail = LAYERS * LAYER;
        jobs.push(("mm.1.weight".into(), D * H, tail + 4 * D * D * 2));
        jobs.push(("mm.2.weight".into(), H * H, tail + (4 * D * D + D * H) * 2));
        for j in &jobs { let t = g.tensor(&j.0)?; if ![gguf::BF16, gguf::F16].contains(&t.ty) || t.count() != j.1 { return Err(format!("{}: unexpected type or size", j.0)); } }
        jobs.sort_by_key(|j| g.tensor(&j.0).unwrap().off);
        let (next, err, to) = (AtomicUsize::new(0), Mutex::new(None), w as usize);
        std::thread::scope(|s| for _ in 0..8 {
            s.spawn(|| {
                let mut buf = Aligned::new();
                while let Some(j) = jobs.get(next.fetch_add(1, Relaxed)) {
                    let t = g.tensor(&j.0).unwrap();
                    match g.read(t, 0, j.1, &mut buf).and_then(|d| as_bf16(d, t.ty, &j.0)) { Ok(d) => unsafe { std::ptr::copy_nonoverlapping(d.as_ptr(), (to + j.2) as *mut u8, d.len()) }, Err(e) => { *err.lock().unwrap() = Some(e); break; } }
                }
            });
        });
        if let Some(e) = err.into_inner().unwrap() { return Err(e); }
        let put = |at: usize, v: &[f32]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, w.add(at), v.len() * 4) };
        let floats = |n: &str, len: usize| g.floats(n).and_then(|v| if v.len() == len { Ok(v) } else { Err(format!("{n}: unexpected size")) });
        for l in 0..LAYERS { for i in 0..2 { put((l + 1) * LAYER - (2 - i) * D * 4, &floats(&format!("v.blk.{l}.ln{}.weight", i + 1), D)?); } }
        let m = exact_bf16(&floats("mm.patch_merger.weight", 4 * D * D)?, "mm.patch_merger.weight")?;
        unsafe { std::ptr::copy_nonoverlapping(m.as_ptr() as *const u8, w.add(tail), m.len() * 2) };
        put(tail + TAIL - 2 * D * 4, &floats("v.pre_ln.weight", D)?);
        put(tail + TAIL - D * 4, &floats("mm.input_norm.weight", D)?);
        // first matrix, turned: for each of the 588 values of a patch its 2048 weights
        let p = floats("v.patch_embd.weight", PX * D)?;
        let mut first = vec![0f32; PX * D];
        for o in 0..D { for k in 0..PX { first[k * D + o] = p[o * PX + k]; } }
        let module = Module::load(hip::gpu().nemochonk())?;
        let k = |n: &str| module.get(n);
        let k = Kernels { norm: k("v_norm"), gemm: k("v_gemm"), split: k("v_split"), dot: k("v_dot"), soft: k("v_soft"), val: k("v_val"), sum: k("v_sum"), gate: k("v_gate"), fold: k("v_fold") };
        std::mem::forget(module);
        let eps = match g.meta.get("clip.vision.attention.layer_norm_epsilon") { Some(gguf::Value::Float(f)) => *f as f32, _ => 1e-5 };
        Ok(Eyes { w, locked, tail: unsafe { w.add(tail) }, first, stop: floats("v.token_embd.img_break", H)?, eps, k })
    }

    fn room(p: &Picture) -> usize { Self::lay(0, p.gw * p.gh * 4).1 as usize }
    fn read(&self, pic: &Picture, at: Ptr, main: Stream, copy: Stream, ferry: &Ferry) {
        if pic.seen.get().is_some() { return; }
        let px = pic.take_patches();
        let (gw, gh) = (pic.gw * 2, pic.gh * 2);
        let n = gw * gh;
        let np = n.next_multiple_of(32);
        let k = &self.k;
        let ([wa, wb, x, h, q, kk, v, ta, tb, s, p, z, part, rot], _) = Self::lay(at, n);
        // the first layer on the CPU, in strips of outputs that stay in its cache
        let mut e = vec![0f32; n * D];
        let first = &self.first;
        each_chunk(&mut e, 64 * D, |c, out| {
            for strip in (0..D).step_by(128) {
                for (i, o) in out.chunks_mut(D).enumerate() {
                    let o = &mut o[strip..strip + 128];
                    for (j, &a) in px[(c * 64 + i) * PX..][..PX].iter().enumerate() { let w = &first[j * D + strip..][..128]; for (o, w) in o.iter_mut().zip(w) { *o += a * w; } }
                }
            }
        });
        // cosine and sine for every place and frequency; rows turn the first half of a head, columns the second
        let mut r = vec![0f32; LONGEST / PATCH * HD];
        for pos in 0..LONGEST / PATCH { for i in 0..HD / 2 {
            let f = 10000f64.powf(-2.0 * (i % 32) as f64 / 64.0 - if i >= 32 { 2.0 / 128.0 } else { 0.0 });
            (r[pos * HD + i * 2], r[pos * HD + i * 2 + 1]) = ((pos as f64 * f).cos() as f32, (pos as f64 * f).sin() as f32);
        } }
        main.copy_h2d(x, e.as_ptr() as _, e.len() * 4);
        main.copy_h2d(rot, r.as_ptr() as _, r.len() * 4);
        let fetch = |to: Ptr, from: *const u8, n: usize| if self.locked { copy.copy_h2d(to, from, n) } else { ferry.copy_h2d(&copy, to, from, n) };
        fetch(wa, self.tail, TAIL);
        copy.sync();
        main.zero(v, np * D * 4);
        main.sync();
        let g = |n: usize, per: usize| n.div_ceil(per) as u32;
        let norm = |w: Ptr, y: Ptr| main.launch(k.norm, (n as u32, 1), 256, &Norm { x, w, y, n: D as i32, eps: self.eps });
        let mul = |t: usize, kk: usize, n: usize, a: Mul| main.launch(k.gemm, (g(t, 128), g(n, 128)), 256, &Mul { t: t as i32, k: kk as i32, n: n as i32, ..a });
        let m0 = Mul { w: 0, x: 0, add: 0, y: 0, t: 0, k: 0, n: 0, gelu: 0 };
        norm(wa + (TAIL - 2 * D * 4) as Ptr, x);
        main.sync();
        let (ready, done) = ([Event::new(), Event::new()], [Event::new(), Event::new()]);
        for l in 0..LAYERS {
            // one layer's weights travel while the one before computes
            let (i, w) = (l % 2, [wa, wb][l % 2]);
            copy.wait_event(done[i]);
            fetch(w, unsafe { self.w.add(l * LAYER) }, LAYER);
            copy.record(ready[i]);
            main.wait_event(ready[i]);
            let mut at = w;
            let mat: [Ptr; 7] = PARTS.map(|(_, a, b)| { let p = at; at += (a * b * 2) as Ptr; p });
            norm(at, h);
            for (j, (m, y)) in [(mat[0], q), (mat[1], kk), (mat[2], v)].into_iter().enumerate() {
                mul(n, D, D, Mul { w: m, x: h, y: ta, ..m0 });
                main.launch(k.split, (n as u32, 1), 256, &Split { x: ta, rot, y, n: n as i32, np: np as i32, gw: gw as i32, v: (j == 2) as i32 });
            }
            for q0 in (0..n).step_by(QUERIES) {
                let cnt = QUERIES.min(n - q0);
                let a = Look { q, k: kk, v, s, p, z, part, o: h, n: n as i32, np: np as i32, q0: q0 as i32, cnt: cnt as i32, parts: np.div_ceil(PART) as i32 };
                main.launch(k.dot, ((HEADS * QUERIES / 128) as u32, g(n, 128)), 256, &a);
                main.launch(k.soft, (cnt as u32, HEADS as u32), 256, &a);
                main.launch(k.val, ((HEADS * QUERIES / 128) as u32, a.parts as u32), 256, &a);
                main.launch(k.sum, (cnt as u32, HEADS as u32), 128, &a);
            }
            mul(n, D, D, Mul { w: mat[3], x: h, add: x, ..m0 });
            norm(at + (D * 4) as Ptr, h);
            for o in (0..n).step_by(MLP) {
                let (c, from) = (MLP.min(n - o), h + (o * D * 4) as Ptr);
                mul(c, D, F, Mul { w: mat[4], x: from, y: ta, ..m0 });
                mul(c, D, F, Mul { w: mat[5], x: from, y: tb, ..m0 });
                main.launch(k.gate, (g(c * F, 256), 1), 256, &Gated { a: ta, b: tb, y: s });
                mul(c, F, D, Mul { w: mat[6], x: s, add: x + (o * D * 4) as Ptr, ..m0 });
            }
            main.record(done[i]);
        }
        // four patches become one, then the model's own width
        main.sync();
        copy.sync();
        fetch(wa, self.tail, TAIL);
        copy.sync();
        let cells = n / 4;
        norm(wa + (TAIL - D * 4) as Ptr, h);
        main.launch(k.fold, (cells as u32, 1), 256, &Fold { x: h, y: q, gw: gw as i32 });
        mul(cells, 4 * D, D, Mul { w: wa, x: q, y: h, ..m0 });
        mul(cells, D, H, Mul { w: wa + (4 * D * D * 2) as Ptr, x: h, y: q, gelu: 1, ..m0 });
        mul(cells, H, H, Mul { w: wa + ((4 * D * D + D * H) * 2) as Ptr, x: q, y: x, ..m0 });
        let mut c = vec![0f32; cells * H];
        main.sync();
        main.copy_d2h(c.as_mut_ptr() as _, x, c.len() * 4);
        main.sync();
        let mut out = Vec::with_capacity(pic.tokens() * H);
        for (i, row) in c.chunks(pic.gw * H).enumerate() { if i > 0 { out.extend(&self.stop); } out.extend(row); }
        for e in ready.into_iter().chain(done) { e.free(); }
        pic.set_seen(out);
    }
}
impl Eyes {
    /// Hands out the working memory for `n` patches from `at` on; returns it and where it ends.
    fn lay(at: Ptr, n: usize) -> ([Ptr; 14], Ptr) {
        let np = n.next_multiple_of(32);
        let mlp = n.min(MLP) * F * 4;
        let mut at = at;
        let sizes = [LAYER.max(TAIL), LAYER.max(TAIL), n * D * 4, n * D * 4, n * D * 4, n * D * 4, np * D * 4, (n * D * 4).max(mlp), mlp, HEADS * QUERIES * np * 4, HEADS * QUERIES * np * 4, HEADS * QUERIES * 4, HEADS * QUERIES * np.div_ceil(PART) * HD * 4, LONGEST / PATCH * HD * 4];
        let p = sizes.map(|n| { let p = at; at += n.next_multiple_of(4096) as Ptr; p });
        (p, at)
    }
}

/// `pyroclast see FILE`: the picture reader alone, without the language model.
pub fn see(reader: &Path, file: &str, out: Option<&str>, card: Option<usize>) -> Result<(), String> {
    let g = Gguf::open(reader)?;
    match Kind::of(&g) {
        Some(Kind::Nemo) => see_with::<Eyes>(Kind::Nemo, reader, file, out, card),
        Some(Kind::Qwen) if g.int("clip.vision.projection_dim") == Some(crate::flash::model::H as _) => see_with::<crate::flash::eyes::Eyes>(Kind::Qwen, reader, file, out, card),
        Some(Kind::Qwen) => see_with::<crate::qwen4::eyes::Eyes>(Kind::Qwen, reader, file, out, card),
        Some(Kind::Muse) => see_with::<crate::muse::eyes::Eyes>(Kind::Muse, reader, file, out, card),
        Some(Kind::Deep) => see_with::<crate::deepseek::eyes::Eyes>(Kind::Deep, reader, file, out, card),
        None => Err(format!("{} is not a picture reader for these models", reader.display())),
    }
}
/// Whether `need` more bytes fit on the card beside `used` GiB, with some left for Windows.
fn fits(need: usize, used: f64, total: usize) -> bool { let g = (1u64 << 30) as f64; used + need as f64 / g <= total as f64 / g - 0.6 }
/// The same as things are now.
pub fn fits_now(need: usize) -> bool { fits(need, crate::win::of_card(&crate::win::vram_in_use(), hip::gpu().luid, &hip::gpu().pci).unwrap_or(0.0), hip::mem_info().1) }
fn see_with<E: Reader>(kind: Kind, reader: &Path, file: &str, out: Option<&str>, card: Option<usize>) -> Result<(), String> {
    let t = std::time::Instant::now();
    let img = open(&std::fs::read(file).map_err(|e| format!("{file}: {e}"))?)?;
    let p = Picture::new(kind, 0, &img)?;
    println!("{} x {} pixels -> {} x {} cells, {} tokens, prepared in {:.0} ms", img.w, img.h, p.gw, p.gh, p.tokens(), t.elapsed().as_secs_f64() * 1e3);
    if let Some(o) = out { save(&format!("{o}.patches"), &p.patches.lock().unwrap())?; }
    hip::init(card)?;
    let (t, need, (free, total)) = (std::time::Instant::now(), E::room(&p), hip::mem_info());
    let g = (1u64 << 30) as f64;
    // a server may be running beside this: leave Windows some VRAM, or it starts moving things to RAM
    let used = crate::win::of_card(&crate::win::vram_in_use(), hip::gpu().luid, &hip::gpu().pci).unwrap_or(0.0);
    println!("needs {:.2} GiB of VRAM for now; in use by all programs {used:.2}, free {:.2}", need as f64 / g, free as f64 / g);
    if !fits(need, used, total) { return Err("not enough free VRAM for this picture now".into()); }
    let e = E::load(reader)?;
    println!("reader loaded in {:.2} s", t.elapsed().as_secs_f64());
    let (at, main, copy) = (hip::try_malloc(need)?, Stream::new(), Stream::new());
    for _ in 0..2 { // the second time without warm-up
        let q = Picture::new(kind, 0, &img)?;
        let t = std::time::Instant::now();
        e.read(&q, at, main, copy, &Ferry::new());
        println!("read in {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        if let Some(o) = out { save(&format!("{o}.seen"), q.seen().unwrap())?; }
    }
    Ok(())
}
fn save(f: &str, v: &[f32]) -> Result<(), String> { std::fs::write(f, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).map_err(|e| format!("{f}: {e}")) }

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn sizes() {
        // (picture, cells) as in the reference: at most 1540 on the longer side, then up to whole cells
        for ((w, h), want) in [((1540, 1540), (55, 55)), ((28, 28), (1, 1)), ((1, 1), (1, 1)), ((29, 28), (2, 1)), ((4000, 3000), (55, 42)), ((3000, 4000), (42, 55)), ((1920, 1080), (55, 31)), ((10000, 10), (55, 1)), ((640, 480), (23, 18))] { assert_eq!(grid(w, h), want, "{w} x {h}"); }
    }
    #[test] fn deep_sizes() {
        // patches, as DeepSeek's own preparation has them
        for ((w, h), want) in [((640, 480), (46, 35)), ((1920, 1080), (122, 69)), ((256, 256), (39, 39)), ((100, 50), (55, 28)), ((4000, 3000), (108, 81)), ((48, 80), (31, 51)), ((3000, 40), (337, 5)), ((30, 4000), (4, 449)), ((544, 544), (39, 39)), ((1, 1), (39, 39)), ((20000, 21), (1429, 2))] { assert_eq!(deep_grid(w, h), want, "{w} x {h}"); }
        for w in (1..3000).step_by(7) { for h in (1..9000).step_by(61) { let (a, b) = deep_grid(w, h); assert!(a > 0 && b > 0 && deep_tokens(a.div_ceil(DEEP_FOLD), b.div_ceil(DEEP_FOLD)) <= DEEP_TOKENS, "{w} x {h}"); } }
    }
    #[test] fn qwen_sizes() {
        // as the model's own preparation has them
        for ((w, h), want) in [((640, 480), (20, 15)), ((1920, 1080), (60, 34)), ((256, 256), (8, 8)), ((10, 10), (8, 8)), ((100, 50), (12, 6)), ((4000, 3000), (73, 55)), ((48, 80), (7, 11))] { assert_eq!(qwen_grid(w, h).unwrap(), want, "{w} x {h}"); }
        assert!(qwen_grid(2010, 10).is_err());
    }
    #[test] fn muse_sizes() {
        // as the model's own preparation has them
        for ((w, h), want) in [((640, 480), (23, 17)), ((1920, 1080), (69, 39)), ((28, 28), (1, 1)), ((10, 10), (1, 1)), ((4000, 3000), (73, 55)), ((3000, 4000), (55, 73)), ((224, 224), (8, 8)), ((3840, 2160), (85, 48)), ((5000, 40), (178, 1)), ((17, 900), (1, 33)), ((986, 1262), (36, 46)), ((442, 2974), (16, 107)), ((1642, 1981), (58, 70)), ((654, 389), (24, 14)), ((292, 101), (11, 4)), ((1664, 2270), (54, 74)), ((3779, 1205), (113, 36)), ((3298, 3154), (65, 62)), ((261, 929), (9, 33)), ((2151, 2218), (63, 65)), ((1495, 1153), (53, 41)), ((3213, 727), (115, 26)), ((3406, 454), (121, 16)), ((1092, 898), (39, 32)), ((3882, 3818), (64, 63)), ((125, 3415), (5, 122)), ((2644, 3324), (57, 71)), ((1086, 3298), (36, 111)), ((1133, 812), (40, 29)), ((695, 1289), (25, 46))] { assert_eq!(muse_grid(w, h), want, "{w} x {h}"); }
    }
    #[test] fn qwen_places() {
        // two words, a picture 3 wide and 2 high, a word, one 2 wide and 4 high, a word
        let pic = |w: u32, n: u32| (0..n).map(move |i| 1 << 31 | w << 21 | i * 7);
        let ids: Vec<u32> = [5, 6].into_iter().chain(pic(3, 6)).chain([9]).chain(pic(2, 8)).chain([8]).collect();
        let mut p = Places::default();
        let v: Vec<[u32; 3]> = ids.iter().map(|&i| { let [t, y] = p.step(i); [t, t + (y >> 16), t + (y & 0xFFFF)] }).collect();
        assert_eq!(v[..9], [[0, 0, 0], [1, 1, 1], [2, 2, 2], [2, 2, 3], [2, 2, 4], [2, 3, 2], [2, 3, 3], [2, 3, 4], [5, 5, 5]]);
        assert_eq!((v[9], v[16], v[17], p.next()), ([6, 6, 6], [6, 9, 7], [10, 10, 10], 11));
        let img = Rgb { w: 90, h: 300, px: vec![9; 90 * 300 * 3] };
        let a = Picture::new(Kind::Qwen, 1, &img).unwrap();
        assert!(a.tokens() == a.gw * a.gh && a.ids().all(|i| i >> 31 == 1 && (i >> 21 & 1023) as usize == a.gw));
    }
    #[test] fn resizing() {
        let img = Rgb { w: 97, h: 61, px: vec![200; 97 * 61 * 3] };
        assert!(resize(&img, 64, 96, false).iter().chain(&resize(&img, 64, 96, true)).all(|&p| p == 200));
        let ramp = Rgb { w: 64, h: 2, px: (0..128).flat_map(|i| [(i % 64 * 4) as u8; 3]).collect() };
        let r = resize(&ramp, 32, 2, false);
        assert!((4..28).all(|i| (r[i * 3] as i32 - (i as i32 * 8 + 2)).abs() <= 1), "{:?}", &r[..96]);
    }
    #[test] fn base64_text() {
        assert_eq!(base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64("aGVs\nbG8h").unwrap(), b"hello!");
        assert!(base64("a*b").is_err());
    }
    #[test] fn opens_a_bitmap() {
        // 2 x 1 pixels, 24 bit: red, blue
        let mut b = b"BM".to_vec();
        for v in [62u32, 0, 54, 40, 2, 1, 1 | 24 << 16, 0, 8, 0, 0, 0, 0] { b.extend(v.to_le_bytes()); }
        b.extend([0, 0, 255, 255, 0, 0, 0, 0]);
        let p = open(&b).unwrap();
        assert_eq!((p.w, p.h, &p.px[..]), (2, 1, &[255, 0, 0, 0, 0, 255][..]));
        assert!(open(b"no picture").is_err() && open(&[]).is_err());
    }
    #[test] fn stand_ins() {
        let img = Rgb { w: 60, h: 60, px: vec![9; 60 * 60 * 3] };
        let (a, b) = (Picture::new(Kind::Nemo, 1, &img).unwrap(), Picture::new(Kind::Nemo, 2, &img).unwrap());
        assert_eq!(a.tokens(), 3 * 3 + 2);
        assert!(a.ids().all(|i| i >> 31 == 1) && a.ids().zip(b.ids()).filter(|x| x.0 == x.1).count() == 0);
        // an even picture stays even
        let p = a.patches.lock().unwrap();
        assert!(p.iter().enumerate().all(|(i, x)| { let c = i % PX / 196; (x - (9.0 / 255.0 - MEAN[c]) / STD[c]).abs() < 1e-5 }));
    }
    #[test] fn png_transparency_becomes_white() {
        // 2 x 1 RGBA: opaque red, fully transparent blue.
        let png = [137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82,0,0,0,2,0,0,0,1,8,6,0,0,0,244,34,127,138,0,0,0,13,73,68,65,84,120,156,99,248,207,192,0,70,0,14,250,2,254,245,30,76,169,0,0,0,0,73,69,78,68,174,66,96,130];
        let p = open(&png).unwrap();
        assert_eq!((p.w, p.h, p.px), (2, 1, vec![255, 0, 0, 255, 255, 255]));
    }
}
