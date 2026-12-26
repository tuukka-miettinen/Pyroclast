// `pyroclast mix-test`: the kernels of kernels/mix.h without a model. Matrices with whatever in them, in every format, times whatever
// inputs, against the same sums in f64 from the formats' definitions (mixed::weights).
use super::mixed;
use super::model::{ATT, H, MIDDLE};
use crate::gguf::{f16_to_f32, f32_to_f16};
use crate::hip::{self, Module, Ptr, Stream};

#[repr(C)] #[derive(Clone, Copy)] struct Mat { w: Ptr, rows: i32, fmt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Args { m: [Mat; 3], x: Ptr, y: Ptr, t: i32, k: i32, stride: i32, limit: i32, scale: f32, parts: i32, bend: i32, pad: i32 }

/// `rows` rows of `k` weights: the bytes for the GPU and the numbers they stand for.
fn matrix(ty: u32, rows: usize, k: usize, next: &mut impl FnMut() -> u32) -> (Vec<u8>, Vec<f64>) {
    let mut m = vec![0u8; mixed::size(ty, rows * k)];
    let mut w = Vec::with_capacity(rows * k);
    let p = mixed::places(ty, rows * k);
    let to = std::array::from_fn(|i| unsafe { m.as_mut_ptr().add(p[i]) });
    for r in 0..rows { for q in 0..k / 256 {
        let b = mixed::made_up(ty, next);
        unsafe { mixed::store(ty, &mixed::read(ty, &b), to, (r / 128) * (k / 256) * 128 + q * 128 + r % 128, |c| (r / 128) * (k / 32) * 128 + (q * 8 + c) * 128 + r % 128) };
        w.extend(mixed::weights(ty, &b));
    } }
    (m, w)
}

pub fn run(file: Option<&str>) -> Result<(), String> {
    let (m, s) = (Module::load(file.map(std::fs::read).transpose().map_err(|e| e.to_string())?.as_deref().unwrap_or(hip::gpu().muse()))?, Stream::new());
    let mut seed = 2463534242u32;
    let mut next = move || { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed };
    let up = |b: &[u8]| { let p = hip::malloc(b.len()); s.copy_h2d(p, b.as_ptr(), b.len()); s.sync(); p };
    let mut wrong = 0;
    // three matrices one under the other, as queries, gates and keys with values; `parts`, as `down`; both halves of the feed-forward
    for (at, &ty) in mixed::ALL.iter().enumerate() {
        let (ty2, ty3) = (mixed::ALL[(at + 4) % 15], mixed::ALL[(at + 9) % 15]);
        let (mut worst, mut narrow) = ([0f64; 6], 0);
        for (k, prompt, ffn) in [(H, false, false), (ATT, false, false), (MIDDLE, false, false), (H, true, false), (H, false, true), (H, true, true)] {
            let (t, parts) = (if prompt { 200 } else { 13 }, if k == MIDDLE { 3 } else { 1 });
            let rows: Vec<(u32, usize)> = if ffn { vec![(ty, 128), (ty2, 128)] } else { vec![(ty, 256), (ty2, 128), (ty3, 128)] };
            let made: Vec<_> = rows.iter().map(|&(ty, n)| matrix(ty, n, k, &mut next)).collect();
            let gpu: Vec<Ptr> = made.iter().map(|x| up(&x.0)).collect();
            let x: Vec<u16> = (0..t * k).map(|_| f32_to_f16((next() % 20001) as f32 / 10000.0 - 1.0)).collect();
            let gx = up(unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 2) });
            let n: usize = if ffn { 128 } else { 512 };
            let limit = if ffn { n } else { n - 5 }; // some rows are not real
            let size = parts * t.next_multiple_of(16) * n * 4;
            let gy = up(&vec![0u8; size]);
            let mats = std::array::from_fn(|i| rows.get(i).map_or(Mat { w: 0, rows: 1 << 30, fmt: 0 }, |r| Mat { w: gpu[i], rows: r.1 as i32, fmt: mixed::kernel_format(r.0) as i32 }));
            let a = Args { m: mats, x: gx, y: gy, t: t as i32, k: k as i32, stride: n as i32, limit: limit as i32, scale: 1.0, parts: parts as i32, bend: 0, pad: 0 };
            let name = match (prompt, ffn) { (false, false) => "d_mix", (true, false) => "p_mix", (false, true) => "d_mix_ffn", _ => "p_mix_ffn" };
            if prompt { let (g, first) = hip::tiles(t, if ffn { 2 * n } else { n }); s.launch(m.get(name), g, 128, &Args { parts: 1 + first as i32, ..a }); } else { s.launch(m.get(name), ((n / 32) as u32, parts as u32), 256, &a); }
            let mut raw = vec![0u8; size];
            s.copy_d2h(raw.as_mut_ptr(), gy, size);
            s.sync();
            if !prompt { // the kernels for up to 8 tokens have to give the same bits
                let both: Vec<Vec<u8>> = [name.to_string(), name.replace("mix", "mix8")].iter().map(|name| {
                    s.zero(gy, size);
                    s.launch(m.get(name), ((n / 32) as u32, parts as u32), 256, &Args { t: 7, ..a });
                    let mut raw = vec![0u8; size];
                    s.copy_d2h(raw.as_mut_ptr(), gy, size);
                    s.sync();
                    raw
                }).collect();
                if both[0] != both[1] || both[0].iter().all(|&x| x == 0) {
                    narrow += 1;
                    if !ffn && narrow == 1 {
                        let f = |b: &[u8], i: usize| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
                        let bad: Vec<usize> = (0..size / 4).filter(|&i| f(&both[0], i).to_bits() != f(&both[1], i).to_bits()).collect();
                        println!("  {} of {} differ, k {k}:{}", bad.len(), 7 * n * parts, (0..16).map(|t| format!(" {}", bad.iter().filter(|&&i| i / n == t).count())).collect::<String>());
                    }
                }
            }
            for p in gpu.into_iter().chain([gx, gy]) { hip::free(p); }
            let x: Vec<f64> = x.iter().map(|&x| f16_to_f32(x) as f64).collect();
            let w: Vec<f64> = made.into_iter().flat_map(|x| x.1).collect();
            // for prompts the weights are rounded to f16 first
            let w: Vec<f64> = if prompt { w.into_iter().map(|x| f16_to_f32(f32_to_f16(x as f32)) as f64).collect() } else { w };
            let dot = |t: usize, r: usize| { let (x, w) = (&x[t * k..(t + 1) * k], &w[r * k..(r + 1) * k]); x.iter().zip(w).fold((0f64, 0f64), |(a, b), (x, w)| (a + x * w, b + (x * w).abs())) };
            let e = &mut worst[match (k, prompt, ffn) { (H, false, false) => 0, (ATT, ..) => 1, (MIDDLE, ..) => 2, (_, true, false) => 3, (_, false, true) => 4, _ => 5 }];
            for t in 0..t { for r in 0..n {
                let four = |i: usize| f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()) as f64;
                if ffn {
                    let ((g, ga), (u, ua)) = (dot(t, r), dot(t, n + r));
                    let i = (t * n + r) * 2;
                    let got = f16_to_f32(u16::from_le_bytes([raw[i], raw[i + 1]])) as f64;
                    // what an f16 cannot say is not the kernel's fault
                    *e = e.max((((got - g / (1.0 + (-g).exp()) * u * 0.0625).abs() - got.abs() * 0.0005 - 6e-8).max(0.0)) / (ga * ua * 0.0625));
                } else {
                    let got: f64 = (0..parts).map(|p| four((p * 16 + t) * n + r)).sum();
                    let (want, all) = if r < limit { dot(t, r) } else { (0.0, 1.0) };
                    *e = e.max((got - want).abs() / all);
                }
            } }
        }
        // f32 sums of up to 20000 products; Q2_K, Q4_K and Q5_K take two of them from each other
        let ok = narrow == 0 && worst.iter().enumerate().all(|(i, &e)| e < if i == 3 || i == 5 { 3e-5 } else { 1e-6 });
        if !ok { wrong += 1; }
        println!("format {ty:2} (with {ty2:2} and {ty3:2}): writing {:.0e}, narrow {:.0e}, in 3 parts {:.0e}, feed-forward {:.0e}; prompts {:.0e}, feed-forward {:.0e}; up to 8 tokens {} {}", worst[0], worst[1], worst[2], worst[4], worst[3], worst[5], if narrow == 0 { "the same bits" } else { "DIFFERENT" }, if ok { "ok" } else { "WRONG" });
    }
    // the table of words, in every format: rows 0, 7 .. of 300
    #[repr(C)] #[derive(Clone, Copy)] struct Words { table: Ptr, ids: Ptr, h: Ptr, plain: i32, fmt: i32, rows: i32, pad: i32 }
    for ty in mixed::ALL {
        const ROWS: usize = 300;
        let (mut file, mut want) = (vec![], Vec::with_capacity(ROWS * H));
        for _ in 0..ROWS * H / 256 { let b = mixed::made_up(ty, &mut next); want.extend(mixed::weights(ty, &b)); file.extend(b); }
        let mut table = vec![0u8; mixed::size(ty, ROWS * H)];
        let half = file.len() / ROWS * 100; // in two goes, as when several threads load it
        unsafe { mixed::words(ty, &file[half..], 100, ROWS, H, table.as_mut_ptr()); mixed::words(ty, &file[..half], 0, ROWS, H, table.as_mut_ptr()); }
        let ids: Vec<u8> = (0..43u32).flat_map(|i| (i * 7).to_le_bytes()).collect();
        let (gt, gi, gh) = (up(&table), up(&ids), up(&vec![0u8; 43 * H * 4]));
        let mut worst = [0f64; 2];
        for plain in [0, 1] {
            s.launch(m.get("m_embed_mix"), (43, 1), 256, &Words { table: gt, ids: gi, h: gh, plain, fmt: mixed::kernel_format(ty) as i32, rows: ROWS as i32, pad: 0 });
            let mut got = vec![0f32; 43 * H];
            s.copy_d2h(got.as_mut_ptr() as _, gh, got.len() * 4);
            s.sync();
            for (t, y) in got.chunks_exact(H).enumerate() {
                let w = &want[t * 7 * H..][..H];
                let top = w.iter().fold(0f64, |a, x| a.max(x.abs()));
                let k = if plain == 1 { 1.0 } else { 1.0 / (w.iter().map(|x| x * x).sum::<f64>() / H as f64 + 1e-5).sqrt() };
                for (y, w) in y.iter().zip(w) { worst[plain as usize] = worst[plain as usize].max((*y as f64 - w * k).abs() / (top * k)); }
            }
        }
        for p in [gt, gi, gh] { hip::free(p); }
        let ok = worst.iter().all(|&e| e < 1e-6);
        if !ok { wrong += 1; }
        println!("words in format {ty:2}: {:.0e}, normed {:.0e} {}", worst[1], worst[0], if ok { "ok" } else { "WRONG" });
    }
    if wrong > 0 { Err(format!("{wrong} formats are wrong")) } else { println!("all right"); Ok(()) }
}

/// `pyroclast mix-test speed [FILE.co]`: how fast the kernels for writing (16 tokens) and for prompts (1024) get through matrices of each
/// format, as large as those of the feed-forward. FILE: other kernels than the built-in ones.
pub fn speed(file: Option<&str>) -> Result<(), String> {
    let code = file.map(|f| std::fs::read(f).map_err(|e| format!("{f}: {e}"))).transpose()?;
    let (m, s) = (Module::load(code.as_deref().unwrap_or(hip::gpu().muse()))?, Stream::new());
    let few = std::env::var("MIX_NARROW").is_ok(); // the kernels for up to 8 tokens
    let join: usize = std::env::var("MIX_JOIN").map_or(1, |v| v.parse().unwrap()); // matrices worked on in one go
    let shape: Vec<u32> = std::env::var("MIX_SHAPE").map_or(vec![32, 256], |v| v.split(',').map(|x| x.parse().unwrap()).collect());
    const COPIES: usize = 12; // more than the card's caches hold
    let mut seed = 2463534242u32;
    let bytes: Vec<u32> = (0..COPIES * MIDDLE * H / 4 + 4096).map(|_| { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; seed }).collect();
    let w = hip::malloc(bytes.len() * 4);
    s.copy_h2d(w, bytes.as_ptr() as _, bytes.len() * 4);
    let (x, y) = (hip::malloc(1024 * MIDDLE * 2), hip::malloc(1024 * MIDDLE * 4));
    s.zero(x, 1024 * MIDDLE * 2);
    s.sync();
    let whole = (26.5e9, 1e3); // the model's weights, ms
    let (only, writing) = (std::env::var("MIX_ONLY").ok(), std::env::var("MIX_WRITE").is_ok());
    {
        // the kernels that know only Q4_K, for comparison: as the engine calls them
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Tuned { w: Ptr, s: Ptr, x: Ptr, sx: Ptr, y: Ptr, sy: Ptr, t: i32, k: i32, n: i32, stride: i32, scale: f32, parts: i32 }
        let size = mixed::size(crate::gguf::Q4_K, MIDDLE * H);
        let copies = COPIES * MIDDLE * H / size;
        let per = |down: bool| {
            let count = if down { copies } else { copies / 2 };
            let go = || for i in 0..count {
                let (n, k, stride) = if down { (H, MIDDLE, H) } else { (2 * MIDDLE, H, MIDDLE) };
                let a = Tuned { w: w + (i * size * if down { 1 } else { 2 }) as Ptr, s: 0, x, sx: x, y, sy: 0, t: 16, k: k as i32, n: n as i32, stride: stride as i32, scale: 1.0, parts: if down { 3 } else { 1 } };
                s.launch(m.get(if down { "d_mul_k4" } else { "d_ffn1" }), if down { (n as u32 / 32, 3) } else { (n as u32 / 64, 1) }, 512, &a);
            };
            go();
            s.sync();
            let from = std::time::Instant::now();
            for _ in 0..3 { go(); }
            s.sync();
            from.elapsed().as_secs_f64() / 3.0 / (count * if down { 1 } else { 2 } * MIDDLE * H) as f64 * whole.0 * whole.1
        };
        println!("the kernels for Q4_K only: {:.1} ms for gate and up, {:.1} ms for down", per(false), per(true));
    }
    for ty in mixed::ALL {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|x| x == ty.to_string())) { continue; }
        let size = mixed::size(ty, MIDDLE * H);
        let per = |name: &str, prompt: bool, down: bool, ffn: bool| {
            let (k, n, t) = (if down { MIDDLE } else { H }, if down { H } else { MIDDLE } * join, if prompt { 1024 } else if few { 8 } else { 16 });
            let (size, copies) = (size * join, COPIES * MIDDLE * H / size.max(1) / join);
            let pieces = if prompt { 4 } else { copies };
            let mat = |i: usize| Mat { w: w + (i % copies * size) as Ptr, rows: n as i32, fmt: mixed::kernel_format(ty) as i32 };
            let go = || for i in 0..pieces / if ffn { 2 } else { 1 } {
                let i = if ffn { i * 2 } else { i };
                let a = Args { m: [mat(i), mat(i + 1), mat(i)], x, y, t: t as i32, k: k as i32, stride: n as i32, limit: n as i32, scale: 1.0, parts: if down && !prompt { 3 } else { 1 }, bend: 0, pad: 0 };
                if prompt { let (g, first) = hip::tiles(t, if ffn { 2 * n } else { n }); s.launch(m.get(name), g, 128, &Args { parts: 1 + first as i32, ..a }); } else { s.launch(m.get(name), (n as u32 / shape[0], a.parts as u32), shape[1], &a); }
            };
            go();
            s.sync();
            let from = std::time::Instant::now();
            for _ in 0..3 { go(); }
            s.sync();
            let sec = from.elapsed().as_secs_f64() / 3.0;
            let weights = (pieces / if ffn { 2 } else { 1 } * if ffn { 2 } else { 1 } * n * k) as f64;
            (sec / weights * whole.0 * whole.1, (weights / (n * k) as f64) * size as f64 / sec / 1e9)
        };
        let (a, b, c, d) = (per(if few { "d_mix8_ffn" } else { "d_mix_ffn" }, false, false, true), per(if few { "d_mix8" } else { "d_mix" }, false, true, false), if writing { (0.0, 0.0) } else { per("p_mix_ffn", true, false, true) }, if writing { (0.0, 0.0) } else { per("p_mix", true, true, false) });
        println!("format {ty:2}, {:.2} bits: all weights in {:5.1} ms ({:4.0} GB/s) for gate and up, {:5.1} ms ({:4.0} GB/s) for down; prompts {:4.0} and {:4.0} ms for 1024 tokens", size as f64 * 8.0 / (MIDDLE * H) as f64, a.0, a.1, b.0, b.1, c.0, d.0);
    }
    Ok(())
}
