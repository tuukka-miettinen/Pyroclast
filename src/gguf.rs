// GGUF v3 reader: metadata, the tensor directory across shards, and unbuffered reads (the model is bigger than the page
// cache can usefully hold next to the page-locked experts).
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek};
#[cfg(windows)]
use std::os::windows::fs::{FileExt, OpenOptionsExt};
#[cfg(target_os = "linux")]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
#[allow(dead_code)] // float lists are read past, never used
pub enum Value { Int(i64), Float(f64), Str(Vec<u8>), Strs(Vec<Vec<u8>>), Ints(Vec<i64>), Floats(Vec<f64>) }

#[derive(Debug, Clone)]
pub struct Tensor { pub name: String, pub ty: u32, pub dims: Vec<usize>, pub file: usize, pub off: u64 }
pub const F32: u32 = 0;
pub const F16: u32 = 1;
pub const Q4_0: u32 = 2;
pub const Q8_0: u32 = 8;
pub const Q4_K: u32 = 12;
pub const Q5_K: u32 = 13;
pub const Q6_K: u32 = 14;
pub const IQ4_NL: u32 = 20;
pub const BF16: u32 = 30;
pub const MXFP4: u32 = 39;
pub const NVFP4: u32 = 40; // 64 weights: four scales, then 4 bits each
pub const F8: u32 = 43; // FP8 (E4M3), a byte per number

impl Tensor {
    pub fn count(&self) -> usize { self.dims.iter().product() }
    /// Bytes of `n` consecutive elements (a multiple of the block size).
    pub fn bytes_of(&self, n: usize) -> usize {
        match self.ty { F32 => n * 4, F16 | BF16 => n * 2, Q8_0 => n / 32 * 34, MXFP4 => n / 32 * 17, NVFP4 => n / 64 * 36, F8 => n, Q4_K => n / 256 * 144, Q5_K => n / 256 * 176, Q6_K => n / 256 * 210, Q4_0 | IQ4_NL => n / 32 * 18, t => panic!("{}: tensor type {t} is not supported", self.name) }
    }
}

pub struct Gguf { pub meta: HashMap<String, Value>, pub tensors: HashMap<String, Tensor>, files: Vec<File>, pub dir: PathBuf }

struct Rd(BufReader<File>);
impl Rd {
    fn bytes(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; n];
        self.0.read_exact(&mut b).map_err(|e| format!("GGUF header: {e}"))?;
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

/// The first shard of a model given a .gguf file or a folder.
fn shards(path: &Path) -> Result<Vec<PathBuf>, String> {
    let dir = if path.is_dir() { path } else { path.parent().unwrap_or(Path::new(".")) };
    if path.is_file() && !path.to_string_lossy().contains("-of-") { return Ok(vec![path.into()]); }
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "gguf")).collect();
    if path.is_file() {
        let n = path.file_name().unwrap().to_string_lossy().into_owned();
        let stem = n[..n.find("-of-").unwrap() - 5].to_string();
        v.retain(|p| p.file_name().unwrap().to_string_lossy().starts_with(&stem));
    }
    v.sort();
    if v.is_empty() { Err(format!("no .gguf file in {}", dir.display())) } else { Ok(v) }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Gguf, String> {
        let list = shards(path)?;
        let mut g = Gguf { meta: HashMap::new(), tensors: HashMap::new(), files: vec![], dir: list[0].parent().unwrap().into() };
        for (fi, p) in list.iter().enumerate() {
            let f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let size = f.metadata().map_err(|e| e.to_string())?.len();
            let mut r = Rd(BufReader::with_capacity(1 << 20, f));
            if r.bytes(4)? != b"GGUF" || r.u32()? != 3 { return Err(format!("{}: not a GGUF v3 file", p.display())); }
            let (nt, nk) = (r.u64()?, r.u64()?);
            for _ in 0..nk {
                let k = String::from_utf8_lossy(&r.str()?).into_owned();
                let t = r.u32()?;
                let v = r.value(t)?;
                g.meta.entry(k).or_insert(v);
            }
            let mut v = vec![];
            for _ in 0..nt {
                let name = String::from_utf8_lossy(&r.str()?).into_owned();
                let nd = r.u32()?;
                let dims = (0..nd).map(|_| r.u64().map(|x| x as usize)).collect::<Result<Vec<_>, _>>()?;
                let (ty, off) = (r.u32()?, r.u64()?);
                v.push(Tensor { name, ty, dims, file: fi, off });
            }
            let base = r.0.stream_position().map_err(|e| e.to_string())?.next_multiple_of(32);
            for mut t in v {
                t.off += base;
                if t.off + t.bytes_of(t.count()) as u64 > size { return Err(format!("{}: {} is cut off (incomplete download?)", p.display(), t.name)); }
                g.tensors.insert(t.name.clone(), t);
            }
            // 0x20000000 = FILE_FLAG_NO_BUFFERING
            let mut options = OpenOptions::new();
            options.read(true);
            #[cfg(windows)]
            options.custom_flags(0x2000_0000);
            // Buffered pread on Linux avoids O_DIRECT alignment restrictions at EOF.
            // Evict each completed range with fadvise, so 50 GiB of file cache does
            // not compete with page-locked weights for the machine's RAM.
            #[cfg(target_os = "linux")]
            let file = if std::env::var("PYROCLAST_DIRECT_IO").as_deref() == Ok("1") {
                options.custom_flags(0x4000).open(p).or_else(|_| File::open(p)) // O_DIRECT
            } else { options.open(p) };
            #[cfg(windows)]
            let file = options.open(p);
            g.files.push(file.map_err(|e| format!("{}: {e}", p.display()))?);
        }
        Ok(g)
    }
    pub fn int(&self, k: &str) -> Option<i64> { match self.meta.get(k) { Some(Value::Int(i)) => Some(*i), _ => None } }
    pub fn tensor(&self, name: &str) -> Result<&Tensor, String> { self.tensors.get(name).ok_or_else(|| format!("the model has no tensor {name}")) }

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
            #[cfg(windows)]
            let read = self.files[t.file].seek_read(&mut buf.slice()[got..want], a + got as u64);
            #[cfg(target_os = "linux")]
            let read = self.files[t.file].read_at(&mut buf.slice()[got..want], a + got as u64);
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
    fn reserve(&mut self, n: usize) {
        if n <= self.n { return; }
        unsafe {
            self.release();
            let l = std::alloc::Layout::from_size_align(n, 4096).unwrap();
            self.p = std::alloc::alloc_zeroed(l);
            if self.p.is_null() { std::alloc::handle_alloc_error(l); }
        }
        self.n = n;
    }
    fn slice(&mut self) -> &mut [u8] { unsafe { std::slice::from_raw_parts_mut(self.p, self.n) } }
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
}
