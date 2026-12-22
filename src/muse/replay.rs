// `pyroclast replay FILE`: runs recorded launches of kernels/muse.cpp one by one, without a model, and compares their results.
use crate::gguf::f16_to_f32;
use crate::hip::{self, Module, Ptr, Stream};

struct Rd<'a>(&'a [u8]);
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] { let (a, b) = self.0.split_at(n); self.0 = b; a }
    fn u32(&mut self) -> usize { u32::from_le_bytes(self.take(4).try_into().unwrap()) as usize }
    fn u64(&mut self) -> usize { u64::from_le_bytes(self.take(8).try_into().unwrap()) as usize }
}
fn numbers(b: &[u8], bytes: usize) -> Vec<f32> { if bytes == 2 { b.chunks_exact(2).map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap()))).collect() } else { b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() } }

/// `out`: a file for the raw results, one after another.
pub fn run(file: &str, out: Option<&str>) -> Result<(), String> {
    let mut raw = vec![];
    let all = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    let (mut r, m, s, mut bad) = (Rd(&all), Module::load(hip::gpu().muse())?, Stream::new(), 0);
    const FENCE: usize = 4096; // bytes around each buffer that must stay as they are
    loop {
        let len = r.u32();
        if len == 0 { break; }
        let name = String::from_utf8_lossy(r.take(len)).into_owned();
        let (gx, gy, local, size) = (r.u32(), r.u32(), r.u32(), r.u32());
        let mut args = [0u64; 32];
        for (a, c) in args.iter_mut().zip(r.take(size).chunks(8)) { let mut b = [0; 8]; b[..c.len()].copy_from_slice(c); *a = u64::from_le_bytes(b); }
        let fix: Vec<_> = (0..r.u32()).map(|_| (r.u32(), r.u32(), r.u64())).collect();
        let bufs: Vec<(Ptr, usize)> = (0..r.u32()).map(|_| {
            let n = r.u64();
            let mut b = vec![0xA5u8; n + 2 * FENCE];
            b[FENCE..FENCE + n].copy_from_slice(r.take(n));
            let p = hip::malloc(b.len());
            s.copy_h2d(p, b.as_ptr(), b.len());
            s.sync();
            (p, n)
        }).collect();
        for (at, id, off) in fix { args[at / 8] = bufs[id].0 + (FENCE + off) as Ptr; }
        s.launch(m.get(&name), (gx as u32, gy as u32), local as u32, &args);
        s.sync();
        let after: Vec<Vec<u8>> = bufs.iter().map(|&(p, n)| { let mut b = vec![0u8; n + 2 * FENCE]; s.copy_d2h(b.as_mut_ptr(), p, b.len()); s.sync(); hip::free(p); b }).collect();
        let fence = after.iter().zip(&bufs).all(|(b, x)| b[..FENCE].iter().chain(&b[FENCE + x.1..]).all(|&v| v == 0xA5));
        let (mut worst, mut ok) = (0f64, fence);
        for _ in 0..r.u32() {
            let (id, off, n, bytes) = (r.u32(), r.u64(), r.u64(), r.u32());
            let limit = f64::from_le_bytes(r.take(8).try_into().unwrap());
            let (want, got) = (numbers(r.take(n * bytes), bytes), numbers(&after[id][FENCE + off..FENCE + off + n * bytes], bytes));
            if out.is_some() { raw.extend_from_slice(&after[id][FENCE + off..FENCE + off + n * bytes]); }
            let top = want.iter().fold(1e-30f64, |a, x| a.max(x.abs() as f64));
            // an empty part's maximum is -3.4e38 in both: that must not hide the others
            let top = if top > 1e30 { want.iter().filter(|x| x.abs() < 1e30).fold(1e-30f64, |a, x| a.max(x.abs() as f64)) } else { top };
            // limit 0: the same bits
            let e = if limit == 0.0 { if want.iter().map(|x| x.to_bits()).eq(got.iter().map(|x| x.to_bits())) { 0.0 } else { f64::INFINITY } } else { want.iter().zip(&got).fold(0f64, |a, (x, y)| if x == y { a } else if (x - y).is_nan() { f64::INFINITY } else { a.max((x - y).abs() as f64 / top) }) };
            worst = worst.max(e);
            ok &= e <= limit;
        }
        if !ok { bad += 1; }
        println!("{name:10} {gx:3} x {gy:3} groups: worst difference {worst:.1e} of the largest value{} {}", if fence { "" } else { ", WROTE OUTSIDE ITS BUFFERS" }, if ok { "ok" } else { "WRONG" });
    }
    if let Some(f) = out { std::fs::write(f, raw).map_err(|e| format!("{f}: {e}"))?; }
    if bad > 0 { Err(format!("{bad} launches are wrong")) } else { println!("all right"); Ok(()) }
}
