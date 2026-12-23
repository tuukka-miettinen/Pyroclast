//! `pyroclast probe`: measures the hardware facts the engine's design depends on.
use crate::hip::*;
use std::sync::atomic::{AtomicU32, Ordering::*};
use std::time::Instant;

/// kernel, threads, tokens per group, rows per group, columns, rows
static GEMMS: &[(&str, u32, usize, usize, i32, i32)] = &[("p_gemm", 128, 128, 128, 3072, 18432), ("p_gemm", 128, 128, 128, 4096, 3072)];

/// Do the matrix units lay out their operands and results the way the kernels assume (see `mmul` in kernels/prelude.h)?
/// On RDNA 2, which has none: does the code in their place do so? Checked with inputs that have a single 1: A[r][k] * B[c][k] must land at result [r][c] and nowhere else.
pub fn matrix_units() -> Result<(), String> {
    let (m, s) = (Module::load(gpu().probe())?, Stream::new());
    let wm = m.get("p_wmma");
    let (ha, hb) = (host_alloc(1024, true) as *mut u16, host_alloc(1024, true) as *mut u16);
    let hc = host_alloc(1024, true) as *mut f32;
    let mut wrong = vec![];
    for (r, k, c) in [(0, 0, 0), (3, 5, 9), (15, 12, 2), (7, 15, 15), (10, 8, 7), (1, 9, 8)] {
        unsafe {
            std::ptr::write_bytes(ha, 0, 512);
            std::ptr::write_bytes(hb, 0, 512);
            if gpu().rdna4() {
                // a lane holds 8 of the 16 columns: lanes 0-15 the first half, lanes 16-31 the second
                *ha.add((k / 8 * 16 + r) * 16 + k % 8) = 0x3C00;
                *hb.add((k / 8 * 16 + c) * 16 + k % 8) = 0x3C00;
            } else {
                for half in 0..2 {
                    *ha.add((half * 16 + r) * 16 + k) = 0x3C00;
                    *hb.add((half * 16 + c) * 16 + k) = 0x3C00;
                }
            }
        }
        s.launch(wm, (1, 1), 32, &(ha as Ptr, hb as Ptr, hc as Ptr));
        s.sync();
        let o = unsafe { std::slice::from_raw_parts(hc, 256) };
        let hit: Vec<(usize, usize, f32)> = (0..256).filter(|&i| o[i] != 0.0).map(|i| (i / 8, i % 8, o[i])).collect();
        let want = if gpu().rdna4() { (c + 16 * (r / 8), r % 8, 1.0) } else { (c + 16 * (r % 2), r / 2, 1.0) };
        if hit != vec![want] { wrong.push(format!("A[{r}][{k}] * B[{c}][{k}] lands at (lane, component, value) {hit:?}, expected {want:?}")); }
    }
    for p in [ha as *mut u8, hb as _, hc as _] { host_free(p); }
    if wrong.is_empty() { Ok(()) } else { Err(format!("the matrix units of this card ({}) order their data differently than expected:\n  {}", gpu().chip, wrong.join("\n  "))) }
}

/// Do products of the smallest f16 numbers (subnormals) survive?
fn tiny_kept() -> bool {
    let Ok(m) = Module::load(gpu().probe()) else { return false };
    let s = Stream::new();
    let (ha, hb, hc) = (host_alloc(1024, true) as *mut u16, host_alloc(1024, true) as *mut u16, host_alloc(1024, true) as *mut f32);
    unsafe { for i in 0..512 { *ha.add(i) = 0x0010; *hb.add(i) = 0x3C00; } } // 2^-20 and 1
    s.launch(m.get("p_wmma"), (1, 1), 32, &(ha as Ptr, hb as Ptr, hc as Ptr));
    s.sync();
    let kept = unsafe { std::slice::from_raw_parts(hc, 256) }.iter().all(|&x| x == 16.0 / 1048576.0);
    for p in [ha as *mut u8, hb as _, hc as _] { host_free(p); }
    kept
}

pub fn run(card: Option<usize>) -> Result<(), String> {
    init(card)?;
    let m = Module::load(gpu().probe())?;
    let s = Stream::new();
    let (free, total) = mem_info();
    println!("GPU            {} ({}, {}) | {:.1} of {:.1} GiB free by HIP's count", gpu().name, gpu().chip, gpu().family(), gib(free), gib(total));
    let ev = Event::new();

    println!("matrix units   {}{}", if gpu().rdna2() { "none on this card, ordinary instructions do their work: " } else { "" }, match matrix_units() { Ok(()) => "data order as assumed".into(), Err(e) => e });
    println!("tiny numbers   {}", if tiny_kept() { "f16 numbers below 0.00006 count in products" } else { "f16 numbers below 0.00006 count as 0 in products" });
    // --- one big allocation ---
    for g in [17usize, 16, 15, 12, 8, 4] {
        if let Ok(p) = try_malloc(g << 30) {
            s.zero(p + ((g as u64) << 30) - 4096, 4096);
            s.sync();
            println!("largest block  {g} GiB in one allocation");
            free_(p);
            break;
        }
    }

    // --- launch and submission cost ---
    let buf = malloc(1 << 20);
    let touch = m.get("p_touch");
    // The engine also registers OS-allocated expert memory. Check that this
    // runtime provides the unified addresses that its direct GPU reads require.
    let each = 16 << 20;
    let registered = crate::mem::big_host(2 * each)?;
    let addresses = (0..2).map(|i| host_register(unsafe { registered.add(i*each) }, each)).collect::<Result<Vec<_>, _>>()?;
    let mut mapped_ok = true;
    for (i, &address) in addresses.iter().enumerate() {
        mapped_ok &= address == unsafe { registered.add(i * each) } as Ptr;
        s.launch(touch, (1, 1), 64, &(address, 123u32 + i as u32));
    }
    s.sync();
    for i in 0..2 {
        mapped_ok &= unsafe { std::ptr::read_volatile(registered.add(i * each) as *const u32) } == 123 + i as u32;
        host_unregister(unsafe { registered.add(i * each) });
    }
    unsafe { crate::platform::free(registered, 2 * each); }
    if !mapped_ok { return Err("registered RAM is not coherent at unified CPU/GPU addresses".into()); }
    println!("registered RAM unified CPU/GPU addresses and GPU writes verified (32 MiB)");
    println!("CPU backend    {} | {} available physical cores", crate::cpu::kind(), crate::cpu::cores().len());
    // Recycle a pair of DMA stages and their events across two streams. Every
    // consumer must see its own value, including after many event re-recordings.
    let dma = Stream::new();
    let source = host_alloc(8192, true);
    let stages = malloc(8192);
    let results = malloc(256 * 4);
    let done = [Event::new(), Event::new()];
    let ready = [Event::new(), Event::new()];
    for i in 0..256 {
        let h = i % 2;
        done[h].wait();
        unsafe { *(source.add(h * 4096) as *mut u32) = i as u32; }
        dma.copy_h2d(stages + (h * 4096) as Ptr, unsafe { source.add(h * 4096) }, 4);
        dma.record(ready[h]);
        s.wait_event(ready[h]);
        s.copy_d2d(results + (i * 4) as Ptr, stages + (h * 4096) as Ptr, 4);
        s.record(done[h]);
    }
    let mut values = [0u32; 256];
    s.copy_d2h(values.as_mut_ptr() as *mut u8, results, 256 * 4);
    s.sync();
    dma.sync();
    host_free(source);
    free_(stages); free_(results);
    for e in done.into_iter().chain(ready) { e.free(); }
    if values.iter().enumerate().any(|(i, &v)| v != i as u32) { return Err("recycled event/stage handoff reordered data".into()); }
    println!("event reuse    256 two-stream stage handoffs preserved every value");
    for _ in 0..3 { s.launch(touch, (1, 1), 64, &(buf, 1u32)); }
    s.sync();
    let t = Instant::now();
    for i in 0..1000u32 { s.launch(touch, (1, 1), 64, &(buf, i)); }
    let enq = t.elapsed();
    s.record(ev);
    s.sync();
    println!("1000 launches  {:.2} us each to queue, {:.2} us each end to end", us(enq) / 1000.0, us(t.elapsed()) / 1000.0);

    // --- GPU -> CPU -> GPU round trip inside one pre-queued command stream ---
    let fl = host_alloc(4096, true);
    let (a, b) = unsafe { (&*(fl as *const AtomicU32), &*(fl.add(1024) as *const AtomicU32)) };
    let ping = m.get("p_ping");
    const N: u32 = 500;
    for q in 1..=N { s.launch(ping, (1, 1), 64, &(fl as Ptr, fl as Ptr + 1024, q)); }
    s.record(ev);
    let t0 = Instant::now();
    let mut first = None;
    for q in 1..=N {
        while (a.load(Acquire).wrapping_sub(q) as i32) < 0 {
            std::hint::spin_loop();
            if t0.elapsed().as_secs() > 5 { return Err(format!("the GPU never signalled ping {q}")); }
        }
        if first.is_none() { first = Some(Instant::now()); }
        b.store(q, Release);
    }
    s.sync();
    println!("mailbox trip   {:.2} us for GPU -> CPU -> GPU plus the next launch, {N} in one submission", us(first.unwrap().elapsed()) / N as f64);

    // --- Q8 GEMV bandwidth over 2.5 GB of distinct weights (bigger than any cache) ---
    let (rows, k, mats) = (18432u32, 3072u32, 42u64);
    let (wb, sb) = (rows as u64 * k as u64, rows as u64 * k as u64 / 16);
    let w = malloc(((wb + sb) * mats) as usize);
    s.zero(w, ((wb + sb) * mats) as usize);
    let x = malloc(1 << 20);
    let y = malloc(16 << 20);
    s.zero(x, 1 << 20);
    s.sync();
    for (name, rw) in [("p_gemv_rw4", 4), ("p_gemv_rw8", 8), ("p_gemv_rw16", 16)] {
        let f = m.get(name);
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t = Instant::now();
            for i in 0..mats {
                let p = w + i * (wb + sb);
                #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32);
                s.launch(f, (rows / rw, 1), 32, &A(p, p + wb, x, y, k as i32));
            }
            s.record(ev);
            s.sync();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("Q8 GEMV        {:.0} GB/s with {rw} rows per wave", ((wb + sb) * mats) as f64 / best / 1e9);
    }

    // --- the engine's decode kernels on the same memory: (kernel, threads, columns, rows per group, bytes per 32 weights) ---
    let em = Module::load(gpu().nemochonk())?;
    verify_expert(&em, &s)?;
    let all = ((wb + sb) * mats) as usize;
    for (name, th, k, per, bb) in [("d_gemv_768_t1", 96, 768, 16, 34), ("d_gemv_768_t4", 96, 768, 16, 34), ("d_gemv_1536_t1", 96, 1536, 8, 34), ("d_gemv_1536_t4", 96, 1536, 8, 34),
                                   ("d_gemv_3072_t1", 96, 3072, 4, 34), ("d_gemv_3072_t4", 96, 3072, 4, 34), ("d_gemv_4096_t1", 128, 4096, 4, 34), ("d_gemv_4096_t4", 128, 4096, 4, 34),
                                   ("d_gemv_12288_t1", 384, 12288, 4, 34), ("d_gemv_12288_t4", 384, 12288, 4, 34), ("x_mx1", 32, 768, 64, 17), ("x_mx2", 32, 4096, 4, 17)] {
        let f = em.get(name);
        let n = (32 << 20) / k; // 32M weights per launch
        let one = n * k / 32 * bb;
        let count = all / one;
        let mut best = f64::MAX;
        for _ in 0..4 {
            let t = Instant::now();
            for i in 0..count {
                let p = w + (i * one) as Ptr;
                #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32);
                s.launch(f, ((n / per) as u32, 1), th, &A(p, p + (n * k / 32 * (bb / 17 * 16)) as Ptr, x, y, n as i32));
            }
            s.record(ev);
            s.sync();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name:14} {:.0} GB/s", (one * count) as f64 / best / 1e9);
    }

    // --- matrix-matrix products: 2048 tokens, weights 18432 x 3072 ---
    let xs = malloc(2048 * 12288 * 2);
    let ys = malloc(2048 * 18432 * 2);
    s.zero(xs, 2048 * 12288 * 2);
    for (name, th, t_per, n_per, k, n) in GEMMS {
        let f = em.get(name);
        let mut best = f64::MAX;
        for _ in 0..4 {
            s.sync();
            let t = Instant::now();
            #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32, i32, i32);
            s.launch(f, ((2048 / t_per) as u32, (*n as usize).div_ceil(*n_per) as u32), *th, &A(w, w + (n * k) as Ptr, xs, ys, 2048, *k, *n));
            s.record(ev);
            s.sync();
            best = best.min(t.elapsed().as_secs_f64());
        }
        println!("{name:20} K {k:5} N {n:5}  {:.1} T mult-adds/s", 2048.0 * *k as f64 * *n as f64 / best / 1e12);
    }

    // --- PCIe ---
    let hp = host_alloc(256 << 20, false);
    let dp = malloc(256 << 20);
    s.copy_h2d(dp, hp, 256 << 20); s.sync();
    let t = Instant::now();
    for _ in 0..8 { s.copy_h2d(dp, hp, 256 << 20); }
    s.sync();
    println!("PCIe to GPU    {:.1} GB/s", 8.0 * (256u64 << 20) as f64 / t.elapsed().as_secs_f64() / 1e9);
    Ok(())
}

fn free_(p: Ptr) { crate::hip::free(p) }
fn gib(n: usize) -> f64 { n as f64 / (1u64 << 30) as f64 }
fn us(d: std::time::Duration) -> f64 { d.as_secs_f64() * 1e6 }

/// Compare the selected CPU backend with both nonzero MXFP4 GPU expert layers.
fn verify_expert(module: &Module, stream: &Stream) -> Result<(), String> {
    use crate::nemochonk::experts::{self, I, L, SLOT, W_NIB, W_SCL};
    let mut weights = vec![0u8; SLOT];
    let mut rng = 0x6d2b79f5u32;
    for offset in [0, W_NIB + W_SCL] {
        for b in &mut weights[offset..offset + W_NIB] { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; *b = rng as u8; }
        for (i, b) in weights[offset + W_NIB..offset + W_NIB + W_SCL].iter_mut().enumerate() { *b = 120 + (i % 7) as u8; }
    }
    let mut raw = vec![0u8; W_NIB + W_SCL];
    for b in 0..W_SCL { raw[b*17] = weights[2*W_NIB+W_SCL+b]; raw[b*17+1..b*17+17].copy_from_slice(&weights[W_NIB+W_SCL+b*16..W_NIB+W_SCL+b*16+16]); }
    unsafe { experts::pack2(raw.as_ptr(), weights.as_mut_ptr().add(W_NIB+W_SCL), 0..experts::PIECES); }
    let input: Vec<f32> = (0..L).map(|i| ((i * 13 % 101) as f32 - 50.0) / 97.0).collect();
    let (w, x, mid, out) = (malloc(SLOT), malloc(L * 4), malloc(I * 4), malloc(L * 4));
    stream.copy_h2d(w, weights.as_ptr(), SLOT);
    stream.copy_h2d(x, input.as_ptr() as *const u8, L * 4);
    #[repr(C)] #[derive(Clone, Copy)] struct A(Ptr, Ptr, Ptr, Ptr, i32);
    stream.launch(module.get("x_mx1"), ((I / 64) as u32, 1), 32, &A(w, w + W_NIB as Ptr, x, mid, I as i32));
    let w2 = w + (W_NIB + W_SCL) as Ptr;
    stream.launch(module.get("x_mx2c"), ((L / 128) as u32, 1), 128, &A(w2, w2 + W_NIB as Ptr, mid, out, L as i32));
    let (mut gpu_mid, mut gpu_out) = (vec![0.0f32; I], vec![0.0f32; L]);
    stream.copy_d2h(gpu_mid.as_mut_ptr() as *mut u8, mid, I * 4);
    stream.copy_d2h(gpu_out.as_mut_ptr() as *mut u8, out, L * 4);
    stream.sync();
    for p in [w, x, mid, out] { free_(p); }
    let (mut cpu_mid, mut cpu_out) = (vec![0.0f32; I], vec![0.0f32; L]);
    unsafe {
        experts::layer1(weights.as_ptr(), input.as_ptr(), 0, I, cpu_mid.as_mut_ptr());
        for q in 0..experts::PIECES { experts::layer2(weights.as_ptr(), cpu_mid.as_ptr(), q, cpu_out.as_mut_ptr()); }
    }
    let error = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&a, &b)| {
        if a.is_finite() && b.is_finite() { (a - b).abs() / (1.0 + b.abs()) } else { f32::INFINITY }
    }).fold(0.0f32, f32::max);
    let (first, full) = (error(&cpu_mid, &gpu_mid), error(&cpu_out, &gpu_out));
    println!("MXFP4 accuracy CPU/GPU max |error|/(1+|GPU|): layer1 {first:.2e}, full expert {full:.2e}");
    if first > 3e-5 || full > 5e-4 { return Err("CPU/GPU MXFP4 expert results disagree".into()); }
    Ok(())
}
