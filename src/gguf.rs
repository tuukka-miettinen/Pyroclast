// GGUF v3 reader: metadata, the tensor directory across shards, and unbuffered reads (the model is bigger than the page
// cache can usefully hold next to the page-locked experts).
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(target_os = "linux")]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

/// Positioned read: Windows' `seek_read`, Linux's `read_at`.
#[cfg(windows)]
pub fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.seek_read(buf, off) }
#[cfg(not(windows))]
pub fn pread(f: &File, buf: &mut [u8], off: u64) -> std::io::Result<usize> { f.read_at(buf, off) }
/// Windows always bypasses the page cache. Linux streams table rows with direct I/O
/// and uses buffered reads with DONTNEED for sequential weights unless requested.
#[cfg(windows)]
pub fn open_raw(p: &Path, _streaming: bool) -> std::io::Result<File> { OpenOptions::new().read(true).custom_flags(0x2000_0000).open(p) } // FILE_FLAG_NO_BUFFERING
/// 0x4000 = O_DIRECT, Linux's unbuffered flag; the page cache takes over on filesystems that refuse it.
#[cfg(not(windows))]
pub fn open_raw(p: &Path, streaming: bool) -> std::io::Result<File> {
    if streaming || std::env::var("PYROCLAST_DIRECT_IO").as_deref() == Ok("1") {
        OpenOptions::new().read(true).custom_flags(0x4000).open(p).or_else(|_| File::open(p))
    } else { File::open(p) }
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // float lists are read past, never used
pub enum Value { Int(i64), Float(f64), Str(Vec<u8>), Strs(Vec<Vec<u8>>), Ints(Vec<i64>), Floats(Vec<f64>) }

#[derive(Debug, Clone)]
pub struct Tensor { pub name: String, pub ty: u32, pub dims: Vec<usize>, pub file: usize, pub off: u64 }
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q4_1: u32 = 3;
pub const Q5_0: u32 = 6; // 32 weights: an f16 scale, the fifth bits, then 4 bits each
pub const Q5_1: u32 = 7; // 32 weights: an f16 scale, an f16 to add, the fifth bits, then 4 bits each
pub const Q8_0: u32 = 8;
pub const Q2_K: u32 = 10;
pub const Q3_K: u32 = 11;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ2_XXS: u32 = 16; // the "i-quants": weights in groups of 4 or 8, each group one entry of a codebook, see qwen4/iq.rs
pub const IQ2_XS: u32 = 17;
pub const IQ3_XXS: u32 = 18;
pub const IQ1_S: u32 = 19;
pub const IQ4_NL: u32 = 20;
pub const IQ3_S: u32 = 21;
pub const IQ2_S: u32 = 22;
pub const IQ4_XS: u32 = 23;
pub const IQ1_M: u32 = 29;
pub const BF16: u32 = 30;
pub const MXFP4: u32 = 39;
pub const NVFP4: u32 = 40; // 64 weights: four scales, then 4 bits each
pub const Q2_0: u32 = 42; // 64 weights: an f16 scale, then 2 bits each
pub const F8: u32 = 43; // FP8 (E4M3), a byte per number

impl Tensor {
    pub fn count(&self) -> usize { self.dims.iter().product() }
    /// Bytes of `n` consecutive elements (a multiple of the block size).
    pub fn try_bytes_of(&self, n: usize) -> Option<usize> {
        Some(match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q8_0 => n / 32 * 34, Q4_1 => n / 32 * 20, Q5_0 => n / 32 * 22, Q5_1 => n / 32 * 24, MXFP4 => n / 32 * 17, NVFP4 => n / 64 * 36, F8 => n, Q4_K => n / 256 * 144, Q5_K => n / 256 * 176, Q6_K => n / 256 * 210, Q4_0 | IQ4_NL => n / 32 * 18,
            Q2_K => n / 256 * 84, Q3_K => n / 256 * 110, Q2_0 => n / 64 * 18, IQ1_S => n / 256 * 50,
            IQ1_M => n / 256 * 56, IQ2_XXS => n / 256 * 66, IQ2_XS => n / 256 * 74, IQ2_S => n / 256 * 82, IQ3_XXS => n / 256 * 98, IQ3_S => n / 256 * 110, IQ4_XS => n / 256 * 136, _ => return None })
    }
    pub fn bytes_of(&self, n: usize) -> usize {
        self.try_bytes_of(n).unwrap_or_else(|| panic!("{}: tensor type {} is not supported", self.name, self.ty))
    }
}

pub struct Gguf { pub meta: HashMap<String, Value>, pub tensors: HashMap<String, Tensor>, files: Vec<File>, pub paths: Vec<PathBuf>, pub dir: PathBuf }

/// Reads the header. As long as Windows has anything of a file in its cache, it does unbuffered
/// reads of that file one after another. That lasted for up to two seconds, with a fiftieth of the drive's small reads.
struct Rd<'a> { f: &'a File, buf: Aligned, from: u64, have: usize, at: usize }
impl Rd<'_> {
    const PIECE: usize = 1 << 20;
    fn new(f: &File) -> Rd<'_> { let mut buf = Aligned::new(); buf.reserve(Self::PIECE); Rd { f, buf, from: 0, have: 0, at: 0 } }
    fn position(&self) -> u64 { self.from + self.at as u64 }
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = Vec::with_capacity(n);
        while b.len() < n {
            if self.at == self.have {
                if self.have % 4096 != 0 { return Err("GGUF header: the file ends in it".into()); } // only the end of a file cuts a page short
                (self.from, self.at) = (self.from + self.have as u64, 0);
                self.have = pread(self.f, &mut self.buf.slice()[..Self::PIECE], self.from).map_err(|e| format!("GGUF header: {e}"))?;
                if self.have == 0 { return Err("GGUF header: the file ends in it".into()); }
            }
            let k = (n - b.len()).min(self.have - self.at);
            b.extend_from_slice(&self.buf.slice()[self.at..self.at + k]);
            self.at += k;
        }
        Ok(b)
    }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap())) }
    fn str(&mut self) -> Result<Vec<u8>, String> {
        let n = self.u64()?;
        if n > 1 << 28 { return Err("GGUF header: string too long".into()); }
        self.bytes(n as usize)
    }
    fn scalar(&mut self, t: u32) -> Result<Value, String> {
        Ok(match t {
            0 | 7 => Value::Int(self.bytes(1)?[0] as i64),
            1 => Value::Int(self.bytes(1)?[0] as i8 as i64),
            2 => Value::Int(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            3 => Value::Int(i16::from_le_bytes(self.bytes(2)?.try_into().unwrap()) as i64),
            4 => Value::Int(self.u32()? as i64),
            5 => Value::Int(self.u32()? as i32 as i64),
            6 => Value::Float(f32::from_bits(self.u32()?) as f64),
            8 => Value::Str(self.str()?),
            10 | 11 => Value::Int(self.u64()? as i64),
            12 => Value::Float(f64::from_bits(self.u64()?)),
            _ => return Err(format!("GGUF header: value type {t}")),
        })
    }
    fn value(&mut self, t: u32) -> Result<Value, String> {
        if t != 9 { return self.scalar(t); }
        let et = self.u32()?;
        let n = self.u64()? as usize;
        let (mut s, mut i, mut f) = (vec![], vec![], vec![]);
        for _ in 0..n {
            match self.scalar(et)? { Value::Str(x) => s.push(x), Value::Int(x) => i.push(x), Value::Float(x) => f.push(x), _ => {} }
        }
        Ok(if et == 8 { Value::Strs(s) } else if !f.is_empty() { Value::Floats(f) } else { Value::Ints(i) })
    }
}

/// One GGUF v3 file only, without the other parts of a split model: the file, its metadata, its tensors.
fn open_one(path: &Path) -> Result<(File, HashMap<String, Value>, Vec<Tensor>), String> { open_part(path, None) }
/// The same for a file of which only the beginning is there. `whole`: the size it has when it is complete.
fn open_part(path: &Path, whole: Option<u64>) -> Result<(File, HashMap<String, Value>, Vec<Tensor>), String> {
    let f = open_raw(path, false).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = match whole { Some(n) => n, None => f.metadata().map_err(|e| e.to_string())?.len() };
    let mut r = Rd::new(&f);
    if r.bytes(4)? != b"GGUF" || r.u32()? != 3 { return Err(format!("{}: not a GGUF v3 file", path.display())); }
    let (nt, nk) = (r.u64()?, r.u64()?);
    let mut meta = HashMap::new();
    for _ in 0..nk {
        let k = String::from_utf8_lossy(&r.str()?).into_owned();
        let t = r.u32()?;
        let v = r.value(t)?;
        meta.entry(k).or_insert(v);
    }
    let mut tensors = vec![];
    for _ in 0..nt {
        let name = String::from_utf8_lossy(&r.str()?).into_owned();
        let nd = r.u32()?;
        let dims = (0..nd).map(|_| r.u64().map(|x| x as usize)).collect::<Result<Vec<_>, _>>()?;
        let (ty, off) = (r.u32()?, r.u64()?);
        tensors.push(Tensor { name, ty, dims, file: 0, off });
    }
    let base = r.position().next_multiple_of(32);
    for t in &mut tensors {
        t.off += base;
        // a type that is not supported gets its message from whoever needs the tensor
        if t.try_bytes_of(t.count()).is_some_and(|n| t.off + n as u64 > size) { return Err(format!("{}: {} is cut off (incomplete download?)", path.display(), t.name)); }
    }
    Ok((f, meta, tensors))
}

/// Whether this is a separate n-gram table (--ple) and not a part of the model. The second half of a split model may hold just the
/// table as well (Unsloth's Qwen4 files do): numbered parts always belong to the model.
fn ple_only(path: &Path) -> bool {
    if path.file_name().is_none_or(|n| n.to_string_lossy().contains("-of-")) { return false; }
    // how many tensors there are is at the very beginning; only a file with one is worth reading
    let one = |f: File| { let mut r = Rd::new(&f); Ok::<bool, String>(r.bytes(4)? == b"GGUF" && r.u32()? == 3 && r.u64()? == 1) };
    open_raw(path, false).is_ok_and(|f| one(f).unwrap_or(false)) && open_one(path).is_ok_and(|(_, _, t)| t[0].name == "per_layer_token_embd.weight")
}

/// The formats of n-gram tables that some kind of model can use.
pub fn is_table(ty: u32) -> bool { matches!(ty, IQ4_NL | Q8_0 | BF16 | F8) }
/// Those that Qwen4 35B-A3B can use besides, see qwen4/any.rs.
pub fn is_more_table(ty: u32) -> bool { matches!(ty, Q4_0 | Q4_1 | Q5_0 | Q5_1 | F16) }
/// Whether a file is called an n-gram table: some makers write engram, others ngram, which is in both.
pub fn is_table_name(name: &str) -> bool { name.to_lowercase().contains("ngram") }
/// A separate n-gram table for a model that has none, or one in a format that cannot be used: a file with such a name (*.gguf or
/// *.gguf_file) in the model's folder, in a folder engram or ngram there, or the same one folder up.
pub fn table_near(dir: &Path) -> Option<PathBuf> {
    let up = dir.parent().unwrap_or(dir);
    for d in [dir.to_path_buf(), dir.join("engram"), dir.join("ngram"), up.to_path_buf(), up.join("engram"), up.join("ngram")] {
        let Ok(list) = std::fs::read_dir(d) else { continue };
        let mut v: Vec<PathBuf> = list.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| { let n = name_of(p).to_lowercase(); is_table_name(&n) && (n.ends_with(".gguf") || n.ends_with(".gguf_file")) }).collect();
        v.sort();
        if let Some(p) = v.into_iter().find(|p| open_one(p).is_ok_and(|(_, _, t)| t.iter().any(|t| t.name == "per_layer_token_embd.weight" && is_table(t.ty)))) { return Some(p); }
    }
    None
}

/// Files that lie beside a model without being part of it: draft models and picture readers.
pub fn is_draft(name: &str) -> bool { let n = name.to_lowercase(); n.starts_with("mtp") || n.starts_with("dspark") || n.starts_with("dflash") || n.ends_with("-dflash.gguf") }
pub fn is_companion(name: &str) -> bool { is_draft(name) || name.to_lowercase().contains("mmproj") }
/// A draft model (or a picture reader) for the model in `dir`: a file whose name `is` one, in that folder or, if there is none, in the folder of another model
/// that lies in the same `models` folder and that `fits`. Finetunes rarely come with one, and that of the model they were made from still
/// guesses well. What it guesses is checked, so it changes how fast the text comes and not the text.
pub fn draft_near(dir: &Path, is: impl Fn(&str) -> bool, fits: impl Fn(&Gguf) -> bool) -> Option<PathBuf> {
    let list = |d: &Path| -> Vec<PathBuf> { let mut v: Vec<PathBuf> = std::fs::read_dir(d).into_iter().flatten().filter_map(|e| e.ok()).map(|e| e.path()).collect(); v.sort(); v };
    let drafts = |d: &Path| -> Vec<PathBuf> { list(d).into_iter().filter(|p| { let n = name_of(p); n.ends_with(".gguf") && is(&n) }).collect() };
    if let Some(p) = drafts(dir).into_iter().next() { return Some(p); }
    let models = dir.ancestors().skip(1).take(3).find(|d| name_of(d).eq_ignore_ascii_case("models")).or(dir.parent())?;
    let folders: Vec<PathBuf> = list(models).into_iter().filter(|p| p.is_dir()).flat_map(|d| { let inner: Vec<PathBuf> = list(&d).into_iter().filter(|p| p.is_dir()).collect(); std::iter::once(d).chain(inner) }).collect();
    // the folder whose name begins most like this one's comes first
    let mine = dir.strip_prefix(models).map_or(String::new(), |p| p.to_string_lossy().to_lowercase());
    let alike = |d: &Path| d.strip_prefix(models).map_or(0, |p| p.to_string_lossy().to_lowercase().chars().zip(mine.chars()).take_while(|(a, b)| a == b).count());
    let mut found: Vec<(usize, PathBuf)> = folders.iter().flat_map(|d| { let n = alike(d); drafts(d).into_iter().map(move |p| (n, p)) }).collect();
    found.sort_by_key(|f| std::cmp::Reverse(f.0));
    found.into_iter().map(|f| f.1).find(|p| Gguf::open(p).is_ok_and(|g| fits(&g)))
}
fn name_of(p: &Path) -> String { p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default() }

/// A split GGUF groups files with the same model name and total part count.
/// Ignore "-of-" in parent folders and in the unnumbered part of a name.
fn split_name(name: &str) -> Option<(&str, &str)> {
    let (head, count) = name.rsplit_once("-of-")?;
    let (prefix, part) = head.rsplit_once('-')?;
    let number = |n: &str| n.len() == 5 && n.bytes().all(|c| c.is_ascii_digit());
    (number(part) && number(count.strip_suffix(".gguf")?)).then_some((prefix, count))
}

/// The parts of a model given a .gguf file or a folder.
fn shards(path: &Path) -> Result<Vec<PathBuf>, String> {
    // A missing model must never resolve to the model or picture reader
    // beside it. Only an existing shard can select files in its parent.
    let meta = path.metadata().map_err(|e| format!("{}: {e}", path.display()))?;
    let name = name_of(path);
    let shard = if meta.is_dir() { None } else {
        let Some(key) = split_name(&name) else { return Ok(vec![path.into()]); };
        Some(key)
    };
    let dir = if shard.is_none() { path } else {
        path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
    };
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).filter(|p| !ple_only(p)).collect();
    if let Some(key) = shard {
        v.retain(|p| split_name(&name_of(p)) == Some(key));
    } else if v.iter().any(|p| !is_companion(&name_of(p))) {
        v.retain(|p| !is_companion(&name_of(p)));
    }
    v.sort();
    if v.is_empty() { Err(format!("no .gguf file in {}", dir.display())) } else { Ok(v) }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf, String> { Gguf::of(shards(path)?.into_iter().map(|p| (p, None)).collect()) }
    /// A model of which only the beginnings of its files are here, each with the size of the whole file: enough to say whether it can run,
    /// not to load it.
    pub fn beginnings(list: Vec<(PathBuf, u64)>) -> Result<Gguf, String> { Gguf::of(list.into_iter().map(|(p, n)| (p, Some(n))).collect()) }
    fn of(list: Vec<(PathBuf, Option<u64>)>) -> Result<Gguf, String> {
        let first = list.first().ok_or("no file")?;
        let mut g = Gguf { meta: HashMap::new(), tensors: HashMap::new(), files: vec![], paths: list.iter().map(|p| p.0.clone()).collect(), dir: first.0.parent().unwrap().into() };
        for (fi, (p, whole)) in list.iter().enumerate() {
            let (f, meta, tensors) = open_part(p, *whole)?;
            for (k, v) in meta { g.meta.entry(k).or_insert(v); }
            for mut t in tensors {
                t.file = fi;
                g.tensors.insert(t.name.clone(), t);
            }
            g.files.push(f);
        }
        Ok(g)
    }

    /// A draft model given a file or a folder, which may be the folder of the model itself.
    pub fn open_draft(path: &Path) -> Result<Gguf, String> {
        let mut v: Vec<PathBuf> = if path.is_dir() { std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?.filter_map(|e| e.ok()).map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "gguf") && is_draft(&name_of(p))).collect() } else { vec![] };
        v.sort();
        Gguf::open(v.first().map_or(path, |p| p))
    }

    /// Takes the tensor `name` from another file, and `also` if it is there; everything else stays that of the model.
    pub fn adopt(&mut self, path: &Path, name: &str, also: &str) -> Result<(), String> {
        let (f, _, tensors) = open_one(path)?;
        if !tensors.iter().any(|t| t.name == name) { return Err(format!("{}: no tensor {name}", path.display())); }
        for mut t in tensors {
            if t.name == name || t.name == also { t.file = self.files.len(); self.tensors.insert(t.name.clone(), t); }
        }
        self.files.push(f);
        self.paths.push(path.into());
        Ok(())
    }
    /// A file of which only the list of tensors is known, for tests.
    #[cfg(test)]
    pub fn listed(list: Vec<Tensor>) -> Gguf { Gguf { meta: HashMap::new(), tensors: list.into_iter().map(|t| (t.name.clone(), t)).collect(), files: vec![], paths: vec![], dir: PathBuf::new() } }
    pub fn int(&self, k: &str) -> Option<i64> { match self.meta.get(k) { Some(Value::Int(i)) => Some(*i), _ => None } }
    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> { self.tensors.get(name).ok_or_else(|| format!("the model has no tensor {name}")) }

    /// The same files opened once more, for a thread of its own: Windows does the reads through one open file one after another.
    pub fn twin(&self) -> Result<Gguf, String> {
        let files = self.paths.iter().map(|p| open_raw(p, true).map_err(|e| format!("{}: {e}", p.display()))).collect::<Result<Vec<_>, _>>()?;
        Ok(Gguf { meta: HashMap::new(), tensors: self.tensors.clone(), files, paths: self.paths.clone(), dir: self.dir.clone() })
    }

    /// Reads elements [first, first + n) of a tensor; the returned slice lives in `buf`.
    pub fn read<'a>(&self, t: &Tensor, first: usize, n: usize, buf: &'a mut Aligned) -> Result<&'a [u8], String> {
        let (off, len) = (t.off + t.bytes_of(first) as u64, t.bytes_of(n));
        if len == 0 { return Ok(&[]); }
        let a = off & !4095;
        let skip = (off - a) as usize;
        let want = (skip + len).next_multiple_of(4096);
        buf.reserve(want);
        let mut got = 0;
        while got < skip + len {
            let read = pread(&self.files[t.file], &mut buf.slice()[got..want], a + got as u64);
            let r = match read {
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                other => other.map_err(|e| format!("reading {}: {e}", t.name))?,
            };
            if r == 0 { return Err(format!("reading {}: unexpected end of file", t.name)); }
            got += r;
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            extern "C" { fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32; }
            unsafe { posix_fadvise(self.files[t.file].as_raw_fd(), a as i64, want as i64, 4); } // DONTNEED
        }
        Ok(&buf.slice()[skip..skip + len])
    }
    /// A small tensor as f32 (F32, F16 or BF16).
    pub fn floats(&self, name: &str) -> Result<Vec<f32>, String> {
        let t = self.tensor(name)?;
        let mut b = Aligned::new();
        let d = self.read(t, 0, t.count(), &mut b)?;
        Ok(match t.ty {
            F32 => d.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            F16 => d.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            BF16 => d.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect(),
            t => return Err(format!("{name}: expected floats, found type {t}")),
        })
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    use std::arch::x86_64::*;
    unsafe { _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h as i32))) }
}
pub fn f32_to_f16(x: f32) -> u16 {
    use std::arch::x86_64::*;
    unsafe { _mm_extract_epi16::<0>(_mm_cvtps_ph::<0>(_mm_set_ss(x))) as u16 }
}
/// BF16 is the top half of an f32; widening it is a shift.
pub fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }

/// A 4096-byte aligned, growable byte buffer.
pub struct Aligned { p: *mut u8, n: usize }
unsafe impl Send for Aligned {}
impl Aligned {
    pub fn new() -> Aligned { Aligned { p: std::ptr::null_mut(), n: 0 } }
    pub fn reserve(&mut self, n: usize) {
        if n <= self.n { return; }
        unsafe {
            self.release();
            let l = std::alloc::Layout::from_size_align(n, 4096).unwrap();
            self.p = std::alloc::alloc_zeroed(l);
            if self.p.is_null() { std::alloc::handle_alloc_error(l); }
        }
        self.n = n;
    }
    pub fn slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
    unsafe fn release(&mut self) {
        if self.n > 0 { std::alloc::dealloc(self.p, std::alloc::Layout::from_size_align(self.n, 4096).unwrap()); }
        self.n = 0;
    }
}
impl Drop for Aligned { fn drop(&mut self) { unsafe { self.release() } } }

#[cfg(test)]
mod tests {
    use super::*;
    struct Fixture(PathBuf);
    impl Drop for Fixture { fn drop(&mut self) { std::fs::remove_file(&self.0).ok(); } }
    fn fixture() -> Fixture {
        static ID: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let id = ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("pyroclast-gguf-{}-{id}.gguf", std::process::id()));
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes()); // tensor count
        b.extend(0u64.to_le_bytes()); // metadata count
        b.extend(1u64.to_le_bytes()); b.push(b'x'); // tensor name
        b.extend(1u32.to_le_bytes()); b.extend(19u64.to_le_bytes());
        b.extend(F32.to_le_bytes()); b.extend(0u64.to_le_bytes());
        b.resize(b.len().next_multiple_of(32), 0);
        for i in 0..19 { b.extend((i as f32 * 0.25).to_le_bytes()); }
        std::fs::write(&path, b).unwrap();
        Fixture(path)
    }
    #[test]
    fn positioned_reads_at_unaligned_eof_are_thread_safe() {
        let file = fixture();
        let g = Gguf::open(&file.0).unwrap();
        std::thread::scope(|scope| {
            for first in 0..19 {
                let g = &g;
                scope.spawn(move || {
                    let mut buf = Aligned::new();
                    let data = g.read(g.tensor("x").unwrap(), first, 19 - first, &mut buf).unwrap();
                    let got: Vec<_> = data.chunks_exact(4).map(|p| f32::from_le_bytes(p.try_into().unwrap())).collect();
                    assert_eq!(got, (first..19).map(|i| i as f32 * 0.25).collect::<Vec<_>>());
                    assert!(g.read(g.tensor("x").unwrap(), 0, 0, &mut buf).unwrap().is_empty());
                });
            }
        });
    }
    #[test]
    fn incomplete_model_is_rejected() {
        let file = fixture();
        let f = OpenOptions::new().write(true).open(&file.0).unwrap();
        f.set_len(f.metadata().unwrap().len() - 1).unwrap();
        assert!(matches!(Gguf::open(&file.0), Err(e) if e.contains("cut off")));
    }

    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Clone, Copy)]
    enum M<'a> { Int(i32), Str(&'a str) }
    struct T<'a> { name: &'a str, ty: u32, dims: &'a [usize], data: &'a [u8] }

    fn temp_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let d = std::env::temp_dir().join(format!("pyroclast-gguf-{}-{}-{}", std::process::id(), tag, NEXT.fetch_add(1, Ordering::Relaxed)));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn write_gguf(path: &Path, meta: &[(&str, M)], tensors: &[T]) {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&(meta.len() as u64).to_le_bytes());
        for &(k, v) in meta {
            b.extend_from_slice(&(k.len() as u64).to_le_bytes());
            b.extend_from_slice(k.as_bytes());
            match v {
                M::Int(x) => { b.extend_from_slice(&4u32.to_le_bytes()); b.extend_from_slice(&(x as u32).to_le_bytes()); }
                M::Str(s) => { b.extend_from_slice(&8u32.to_le_bytes()); b.extend_from_slice(&(s.len() as u64).to_le_bytes()); b.extend_from_slice(s.as_bytes()); }
            }
        }
        let mut data = Vec::new();
        for t in tensors {
            let off = data.len() as u64;
            b.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
            b.extend_from_slice(t.name.as_bytes());
            b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
            for &d in t.dims { b.extend_from_slice(&(d as u64).to_le_bytes()); }
            b.extend_from_slice(&t.ty.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            data.extend_from_slice(t.data);
        }
        let base = b.len().next_multiple_of(32);
        b.resize(base, 0);
        b.extend_from_slice(&data);
        std::fs::write(path, b).unwrap();
    }

    #[test]
    fn single_file_open_and_adopt() {
        let d = temp_dir("adopt");
        let model = d.join("model.gguf");
        write_gguf(&model, &[("keep", M::Int(1)), ("only", M::Int(2))], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        let mut g = Gguf::open(&model).unwrap();
        assert!(g.adopt(&d.join("missing.gguf"), "per_layer_token_embd.weight", "per_layer_token_embd.scale").is_err());
        assert!(g.adopt(&d, "per_layer_token_embd.weight", "per_layer_token_embd.scale").is_err());
        let no = d.join("no.gguf");
        write_gguf(&no, &[], &[T { name: "other.weight", ty: F8, dims: &[4], data: &[0, 0, 0, 0] }]);
        assert!(g.adopt(&no, "per_layer_token_embd.weight", "per_layer_token_embd.scale").is_err());

        let data = [9u8, 8, 7, 6, 5, 4, 3, 2];
        let extra = d.join("table.bin");
        write_gguf(&extra, &[("keep", M::Int(9)), ("extra", M::Int(3))], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[8], data: &data }]);
        g.adopt(&extra, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
        let t = g.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!((t.ty, t.dims.as_slice(), t.file), (F8, &[8][..], 1));
        assert_eq!(g.int("keep"), Some(1));
        assert_eq!(g.int("only"), Some(2));
        assert_eq!(g.int("extra"), None);
        assert_eq!(g.paths, [model.clone(), extra.clone()]);
        let mut buf = Aligned::new();
        assert_eq!(g.read(t, 0, 8, &mut buf).unwrap(), &data[..]);

        let direct = d.join("direct.gguf_file");
        write_gguf(&direct, &[("arch", M::Str("qwen4exp"))], &[T { name: "x", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        assert!(Gguf::open(&direct).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn shards_skip_ple_only_files() {
        let d = temp_dir("shards");
        let model = d.join("model.gguf");
        write_gguf(&model, &[], &[T { name: "blk.0.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        let ple = d.join("Qwen4-35B-A3B-PLE-BF16.gguf");
        write_gguf(&ple, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        let g = Gguf::open(&d).unwrap();
        assert!(g.tensor("blk.0.weight").is_ok());
        assert!(g.tensor("per_layer_token_embd.weight").is_err());
        assert_eq!(Gguf::open(&ple).unwrap().tensor("per_layer_token_embd.weight").unwrap().ty, F8);
        assert_eq!(shards(&ple).unwrap(), vec![ple.clone()]);

        let arb = d.join("table.gguf_file");
        write_gguf(&arb, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        assert_eq!(shards(&arb).unwrap(), vec![arb.clone()]);
        assert!(Gguf::open(&arb).is_ok());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn folder_without_companions() {
        let d = temp_dir("companions");
        let one = |name: &str, tensor: &str| { let p = d.join(name); write_gguf(&p, &[], &[T { name: tensor, ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]); p };
        // a folder with nothing but a draft model or a picture reader still opens
        let draft = one("dflash-Muse-Q4_0.gguf", "draft.weight");
        assert_eq!(shards(&d).unwrap(), vec![draft.clone()]);
        one("mmproj-Muse-BF16.gguf", "eyes.weight");
        one("Qwen4-mmproj-F16.gguf", "eyes.weight");
        let model = one("Muse-Q4_K_M.gguf", "blk.0.weight");
        assert_eq!(shards(&d).unwrap(), vec![model]);
        assert!(Gguf::open(&d).unwrap().tensor("draft.weight").is_err());
        // as a draft, the same folder means the draft model
        assert_eq!(Gguf::open_draft(&d).unwrap().paths, vec![draft.clone()]);
        assert_eq!(Gguf::open_draft(&draft).unwrap().paths, vec![draft]);
        // a model in parts beside its draft head
        let e = temp_dir("companions-parts");
        let part = |name: &str| { let p = e.join(name); write_gguf(&p, &[], &[T { name, ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]); p };
        let (a, b) = (part("qwen-00001-of-00002.gguf"), part("qwen-00002-of-00002.gguf"));
        part("mtp-qwen.gguf");
        assert_eq!(shards(&e).unwrap(), vec![a, b]);
        for x in [d, e] { let _ = std::fs::remove_dir_all(&x); }
    }

    #[test]
    fn missing_model_cannot_open_an_unrelated_gguf() {
        let d = temp_dir("pair-of-models");
        let p = d.join("mmproj-BF16.gguf");
        write_gguf(&p, &[], &[T { name: "eyes.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        assert_eq!(shards(&p).unwrap(), [p]);
        assert!(shards(&d.join("UD-Q3_K_XL")).is_err());
        assert!(shards(&d.join("missing.gguf")).is_err());
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn numbered_shards_unchanged() {
        let d = temp_dir("numbered");
        let a = d.join("qwen-00001-of-00002.gguf");
        let b = d.join("qwen-00002-of-00002.gguf");
        write_gguf(&a, &[], &[T { name: "a.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        write_gguf(&b, &[], &[T { name: "b.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        // as Unsloth splits Qwen4: the table alone in the second part, which is not a separate table for that
        let (m, n) = (d.join("split-00001-of-00002.gguf"), d.join("split-00002-of-00002.gguf"));
        write_gguf(&m, &[], &[T { name: "blk.0.weight", ty: F8, dims: &[4], data: &[1, 2, 3, 4] }]);
        write_gguf(&n, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[5, 6, 7, 8] }]);
        assert!(Gguf::open(&m).unwrap().tensor("per_layer_token_embd.weight").is_ok());
        for x in [&m, &n] { std::fs::remove_file(x).unwrap(); }
        let ple = d.join("qwen-PLE.gguf");
        write_gguf(&ple, &[], &[T { name: "per_layer_token_embd.weight", ty: F8, dims: &[4], data: &[9, 10, 11, 12] }]);
        let other = d.join("qwen-large-00001-of-00002.gguf");
        write_gguf(&other, &[], &[T { name: "other", ty: F8, dims: &[4], data: &[9, 8, 7, 6] }]);
        assert_eq!(shards(&a).unwrap(), vec![a.clone(), b.clone()]);
        let g = Gguf::open(&a).unwrap();
        assert!(g.tensor("a.weight").is_ok() && g.tensor("b.weight").is_ok());
        assert!(g.tensor("per_layer_token_embd.weight").is_err());
        let _ = std::fs::remove_dir_all(&d);
    }
}
