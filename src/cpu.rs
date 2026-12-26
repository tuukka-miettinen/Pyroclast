// The processor: which instructions it has, its cores, and the thread pool that computes experts which are not in VRAM. The maths of
// each model is in its experts.rs, avx512.rs and avx2.rs.
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

// ---------------------------------------------------------------- AVX-512 or AVX2
static KIND: AtomicU8 = AtomicU8::new(0); // 1 = AVX2, 2 = AVX-512
fn has_512() -> bool { is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512dq") && is_x86_feature_detected!("avx512vl") }
fn default_wide() -> bool {
    has_512() && std::env::var("PYROCLAST_CPU").as_deref() != Ok("avx2")
}
/// Whether the experts' maths uses AVX-512. Both kinds give the same results to the last bit.
#[inline]
pub fn wide() -> bool {
    match KIND.load(Relaxed) { 0 => { let w = default_wide(); KIND.store(1 + w as u8, Relaxed); w } k => k == 2 }
}
/// Picks the best this processor has, or what `--simd` asks for.
pub fn choose(want: Option<&str>) -> Result<(), String> {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c")) { return Err("this processor is too old: AVX2, FMA and F16C are needed".into()); }
    let w = match want {
        None => default_wide(),
        Some("avx2") => false,
        Some("avx512") if has_512() => true,
        Some("avx512") => return Err("--simd avx512: this processor does not have AVX-512".into()),
        Some(x) => return Err(format!("--simd: '{x}' is neither avx2 nor avx512")),
    };
    KIND.store(1 + w as u8, Relaxed);
    Ok(())
}
pub fn kind() -> &'static str { if wide() { "AVX-512" } else { "AVX2" } }

/// Sixteen numbers as two halves: their sums, one by one and all together, added up in the order of _mm512_reduce_add_ps.
#[inline]
#[target_feature(enable = "avx2")]
pub fn add2(a: [__m256; 2], b: [__m256; 2]) -> [__m256; 2] { [_mm256_add_ps(a[0], b[0]), _mm256_add_ps(a[1], b[1])] }
#[inline]
#[target_feature(enable = "avx2")]
pub fn sum16(a: [__m256; 2]) -> f32 {
    let a = _mm256_add_ps(a[0], a[1]);
    let a = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps::<1>(a));
    let a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)))
}

pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    #[target_feature(enable = "avx512f")]
    unsafe fn by16(src: *const u16, dst: *mut f32, n: usize) { for i in (0..n).step_by(16) { _mm512_storeu_ps(dst.add(i), _mm512_cvtph_ps(_mm256_loadu_si256(src.add(i) as _))); } }
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn by8(src: *const u16, dst: *mut f32, n: usize) { for i in (0..n).step_by(8) { _mm256_storeu_ps(dst.add(i), _mm256_cvtph_ps(_mm_loadu_si128(src.add(i) as _))); } }
    if wide() { by16(src, dst, n) } else { by8(src, dst, n) }
}
/// y += a * x
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    #[target_feature(enable = "avx512f")]
    unsafe fn by16(a: f32, x: *const f32, y: *mut f32, n: usize) { let a = _mm512_set1_ps(a); for i in (0..n).step_by(16) { _mm512_storeu_ps(y.add(i), _mm512_fmadd_ps(a, _mm512_loadu_ps(x.add(i)), _mm512_loadu_ps(y.add(i)))); } }
    #[target_feature(enable = "avx2,fma")]
    unsafe fn by8(a: f32, x: *const f32, y: *mut f32, n: usize) { let a = _mm256_set1_ps(a); for i in (0..n).step_by(8) { _mm256_storeu_ps(y.add(i), _mm256_fmadd_ps(a, _mm256_loadu_ps(x.add(i)), _mm256_loadu_ps(y.add(i)))); } }
    if wide() { by16(a, x, y, n) } else { by8(a, x, y, n) }
}

// ---------------------------------------------------------------- thread pool
type Job = *const (dyn Fn(usize) + Sync);
struct Shared {
    next: AtomicU64, // generation in the high word, unclaimed tasks in the low word
    job: std::cell::UnsafeCell<(Job, usize)>,
    publish: Mutex<()>,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
    done: AtomicUsize,
    hot: AtomicBool, // spin between jobs instead of sleeping
    lock: Mutex<()>,
    wake: Condvar,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

#[derive(Clone)]
pub struct Pool { s: Arc<Shared>, /// the processor has two last-level caches, and there are threads at both
    pub two: bool }

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadPriority(t: isize, p: i32) -> i32;
    fn SetThreadAffinityMask(t: isize, mask: usize) -> usize;
    fn GetLogicalProcessorInformationEx(what: u32, to: *mut u8, bytes: *mut u32) -> i32;
}
/// The hardware threads of every physical core, as Windows' masks, fast cores first.
#[cfg(windows)]
pub fn cores() -> &'static [usize] {
    static CORES: OnceLock<Vec<usize>> = OnceLock::new();
    CORES.get_or_init(|| unsafe {
        let mut n = 0u32;
        GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut n);
        let mut b = vec![0u64; n as usize / 8 + 1];
        if GetLogicalProcessorInformationEx(0, b.as_mut_ptr() as _, &mut n) == 0 { return vec![]; }
        let (p, mut at, mut all) = (b.as_ptr() as *const u8, 0, vec![]);
        // entries: u32 kind, u32 size, u8 flags, u8 class (higher is faster), 20 bytes, u16 groups, then {usize mask, u16 group}
        while at + 48 <= n as usize {
            let e = p.add(at);
            if (e.add(40) as *const u16).read_unaligned() == 0 { all.push((*e.add(9), (e.add(32) as *const usize).read_unaligned())); }
            at += ((e.add(4) as *const u32).read_unaligned() as usize).max(8);
        }
        all.sort_by_key(|c| std::cmp::Reverse(c.0));
        all.into_iter().map(|c| c.1).collect()
    })
}
/// The hardware threads that share a last-level cache, as masks. One mask with all of them if that cannot be found out.
pub fn caches() -> &'static [usize] {
    static CACHES: OnceLock<Vec<usize>> = OnceLock::new();
    CACHES.get_or_init(|| if found().is_empty() { vec![usize::MAX] } else { found().iter().map(|c| c.0).collect() })
}
fn found() -> &'static [(usize, usize)] {
    static FOUND: OnceLock<Vec<(usize, usize)>> = OnceLock::new();
    FOUND.get_or_init(find_caches)
}
/// Bytes that fit into the last-level caches if work is dealt out evenly between them (`two`), or into the one that is used. None: unknown.
pub fn cache_bytes(two: bool) -> Option<usize> { found().iter().map(|c| c.1).min().filter(|&b| b > 0).map(|b| if two { b * 2 } else { b }) }
#[cfg(not(windows))]
fn mask_of(list: &str) -> usize {
    let n = |x: &str| x.trim().parse::<usize>().ok();
    list.trim().split(',').filter_map(|p| match p.split_once('-') { Some((a, b)) => Some((n(a)?, n(b)?)), None => Some((n(p)?, n(p)?)) })
        .flat_map(|(a, b)| a..=b.min(63)).filter(|&i| i < 64).fold(0, |m, i| m | 1 << i)
}
#[cfg(target_os = "linux")]
fn find_caches() -> Vec<(usize, usize)> {
    let mut all: Vec<(usize, usize)> = vec![];
    for i in 0..64 {
        let Ok(s) = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/cache/index3/shared_cpu_list")) else { continue };
        let m = mask_of(&s);
        let size = std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{i}/cache/index3/size")).ok().and_then(|s| s.trim().strip_suffix('K').and_then(|k| k.parse::<usize>().ok()));
        if m != 0 && !all.iter().any(|c| c.0 == m) { all.push((m, size.unwrap_or(0) << 10)); }
    }
    all
}
#[cfg(windows)]
fn find_caches() -> Vec<(usize, usize)> {
    unsafe {
        let mut n = 0u32;
        GetLogicalProcessorInformationEx(2, std::ptr::null_mut(), &mut n);
        let mut b = vec![0u64; n as usize / 8 + 1];
        if GetLogicalProcessorInformationEx(2, b.as_mut_ptr() as _, &mut n) == 0 { return vec![]; }
        let (p, mut at, mut all) = (b.as_ptr() as *const u8, 0, vec![]);
        // entries: u32 kind, u32 size, u8 level, 3 bytes, u32 bytes of the cache, 22 bytes, u16 groups, then {usize mask, u16 group}
        while at + 50 <= n as usize {
            let e = p.add(at);
            let m = (e.add(40) as *const usize).read_unaligned();
            if *e.add(8) == 3 && (e.add(48) as *const u16).read_unaligned() == 0 && !all.iter().any(|c: &(usize, usize)| c.0 == m) { all.push((m, (e.add(12) as *const u32).read_unaligned() as usize)); }
            at += ((e.add(4) as *const u32).read_unaligned() as usize).max(8);
        }
        all
    }
}
thread_local! { static SIDE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
/// Which of `caches` the calling thread uses, if `pin` was called.
pub fn side() -> usize { SIDE.get() }
#[cfg(windows)]
fn core_mask(core: usize) -> usize { cores().get(core).copied().unwrap_or(0) }
#[cfg(target_os = "linux")]
fn core_mask(core: usize) -> usize {
    // Cache IDs use the low 64 CPUs. Keep the full cpuset for affinity.
    cores().get(core).into_iter().flatten().filter(|&&id| id < usize::BITS as usize)
        .fold(0, |mask, &id| mask | (1usize << id))
}
fn find_side(core: usize) {
    let mask = core_mask(core);
    SIDE.set(caches().iter().position(|c| c & mask != 0).unwrap_or(0));
}
/// Keeps the calling thread on one physical core, either hardware thread, at raised priority. Pinned to a single hardware
/// thread at normal priority it now and then lost it to another program for a 25 ms time slice, and every token waited.
#[cfg(windows)]
pub fn pin(core: usize) { unsafe { find_side(core); if let Some(&m) = cores().get(core) { SetThreadAffinityMask(GetCurrentThread(), m); } SetThreadPriority(GetCurrentThread(), 2); } }

#[cfg(target_os = "linux")]
pub use crate::platform::cores;
#[cfg(target_os = "linux")]
pub fn pin(core: usize) {
    if !cores().is_empty() { find_side(core % cores().len()); }
    crate::platform::pin(core);
}

impl Pool {
    /// `threads` workers including the caller of `run`.
    pub fn new(threads: usize) -> Pool {
        fn none(_: usize) {}
        let s = Arc::new(Shared {
            next: AtomicU64::new(0), job: std::cell::UnsafeCell::new((&none as &(dyn Fn(usize) + Sync) as Job, 0)),
            publish: Mutex::new(()), panic: Mutex::new(None), done: AtomicUsize::new(0), hot: AtomicBool::new(false), lock: Mutex::new(()), wake: Condvar::new(),
        });
        for c in 1..threads {
            let s = s.clone();
            std::thread::Builder::new().name(format!("expert {c}")).spawn(move || {
                pin(c);
                let mut seen = 0u64;
                loop {
                    let mut spins = 0u32;
                    while s.next.load(Acquire) >> 32 == seen {
                        _mm_pause();
                        spins += 1;
                        if spins > 2000 && !s.hot.load(Relaxed) {
                            let g = s.lock.lock().unwrap();
                            if s.next.load(Acquire) >> 32 == seen && !s.hot.load(Relaxed) { drop(s.wake.wait(g).unwrap()); }
                        }
                    }
                    seen = s.next.load(Acquire) >> 32;
                    work(&s, seen);
                }
            }).unwrap();
        }
        let at = |c: &usize| (0..threads).any(|i| core_mask(i) & c != 0);
        Pool { s, two: caches().len() == 2 && caches().iter().all(at) }
    }
    pub fn hot(&self, on: bool) {
        self.s.hot.store(on, Relaxed);
        if on { drop(self.s.lock.lock().unwrap()); self.s.wake.notify_all(); }
    }
    /// Runs f(0..n) across the pool. Cloned handles serialize publication.
    /// A task cannot recursively submit to this same pool.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 { return; }
        assert!(n <= u32::MAX as usize);
        let s = &self.s;
        let publishing = s.publish.lock().unwrap();
        s.done.store(0, Relaxed);
        // SAFETY: workers claim a task before reading this pointer. No
        // publisher can replace it until every claim has been completed,
        // and the caller keeps the borrowed closure alive until then.
        let job: Job = unsafe { std::mem::transmute(f as *const _) };
        unsafe { *s.job.get() = (job, n); }
        let g = ((s.next.load(Relaxed) >> 32) + 1) & 0xFFFF_FFFF;
        s.next.store((g << 32) | n as u64, Release);
        if !s.hot.load(Relaxed) { drop(s.lock.lock().unwrap()); s.wake.notify_all(); }
        work(s, g);
        while s.done.load(Acquire) < n { _mm_pause(); }
        // Unwinding builds must also wait for every borrowed call.
        if cfg!(panic = "unwind") {
            let error = s.panic.lock().unwrap().take();
            drop(publishing);
            if let Some(e) = error { std::panic::resume_unwind(e); }
        }
    }
}

fn work(s: &Shared, g: u64) {
    let mut completed = 0;
    let mut claimed = None;
    loop {
        let v = s.next.load(Acquire);
        let left = v as u32 as usize;
        if v >> 32 != g || left == 0 { break; }
        if s.next.compare_exchange_weak(v, v - 1, AcqRel, Relaxed).is_err() { continue; }
        let &(job, n) = &*claimed.get_or_insert_with(|| unsafe { *s.job.get() });
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*job)(n - left) }));
        if let Err(e) = result { *s.panic.lock().unwrap() = Some(e); }
        completed += 1;
    }
    // One release per participating worker avoids a second contended
    // atomic operation on every small tile.
    if completed > 0 { s.done.fetch_add(completed, Release); }
}

#[cfg(test)]
pub mod tests {
    use super::*;
    #[test]
    fn concurrent_publishers_complete_every_task_once() {
        let pool = Pool::new(4);
        pool.hot(true);
        std::thread::scope(|scope| {
            for id in 0..3 {
                let pool = pool.clone();
                scope.spawn(move || {
                    for round in 0..1000 {
                        let n = (id * 17 + round * 23) % 97;
                        let hits = (0..n).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>();
                        pool.run(n, &|i| { hits[i].fetch_add(1, Relaxed); });
                        assert!(hits.iter().all(|h| h.load(Relaxed) == 1));
                    }
                });
            }
        });
        pool.hot(false);
        pool.run(1, &|i| assert_eq!(i, 0));
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn borrowed_job_is_drained_on_panic() {
        let pool = Pool::new(4);
        let count = AtomicUsize::new(0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(100, &|i| {
                count.fetch_add(1, Relaxed);
                assert_ne!(i, 3);
            });
        }));
        assert!(result.is_err());
        assert_eq!(count.load(Relaxed), 100);
        pool.run(1, &|i| assert_eq!(i, 0));
    }

    pub fn same(a: &[f32], b: &[f32], what: &str) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() { assert!(x.to_bits() == y.to_bits(), "{what}, {i}: {x:e} with AVX-512, {y:e} with AVX2"); }
    }
    /// Numbers of all sizes, for functions of one number.
    pub fn odd_numbers() -> Vec<f32> {
        let mut v = vec![0.0, -0.0, 1e-30, -1e-30, 1e-7, 1e6, -1e6, 1e9, -1e9, 696.0, 704.0, 88.0, -88.0, 87.0, -87.0, 100.0];
        v.extend((0..16000).map(|i| (i as f32 - 8000.0) * 0.0317));
        v.extend((0..16000).map(|i| (i as f32 - 8000.0) * 0.00113));
        v
    }
    #[cfg(target_os = "linux")]
    #[test] fn finds_the_cores() {
        let c = cores();
        assert!(!c.is_empty());
        let mut threads = std::collections::BTreeSet::new();
        for core in c {
            assert!(!core.is_empty());
            for &id in core { assert!(threads.insert(id), "two cores share a hardware thread"); }
        }
    }
    #[cfg(windows)]
    #[test] fn finds_the_cores() {
        let c = cores();
        assert!(!c.is_empty());
        for (i, a) in c.iter().enumerate() { assert!(*a != 0); for b in &c[..i] { assert!(a & b == 0, "two cores share a hardware thread"); } }
    }
    #[test] fn halves_and_sums() {
        if !has_512() { return; }
        let v = odd_numbers();
        for c in v.chunks_exact(16) { unsafe {
            let (a, b) = (_mm256_loadu_ps(c.as_ptr()), _mm256_loadu_ps(c.as_ptr().add(8)));
            #[target_feature(enable = "avx512f")] unsafe fn wide(p: *const f32) -> f32 { _mm512_reduce_add_ps(_mm512_loadu_ps(p)) }
            same(&[wide(c.as_ptr())], &[sum16([a, b])], "sum16");
        } }
    }
    /// Microseconds the pool needs for experts that lie in RAM, with both kinds of kernels: `cargo test --release speed -- --ignored --nocapture`. ONLY=Qwen4 leaves the others out.
    #[test] #[ignore] fn speed() {
        use crate::{nemochonk::maths as n, qwen4::{experts as q8, iq, kq, maths as q}};
        let threads = cores().len().clamp(1, 16);
        pin(0);
        let pool = Pool::new(threads);
        pool.hot(true);
        const SETS: usize = 1 << 31;
        let l = std::alloc::Layout::from_size_align(SETS, 4096).unwrap();
        let mem = unsafe { std::alloc::alloc(l) } as usize;
        let fill = |f: &(dyn Fn(usize, u64) -> u64 + Sync)| pool.run(256, &|j| unsafe {
            let (n, mut x) = (SETS / 8 / 256, j as u64 * 0x9E37_79B9_7F4A_7C15 + 1);
            for i in j * n..(j + 1) * n { x ^= x << 13; x ^= x >> 7; x ^= x << 17; *(mem as *mut u64).add(i) = f(i * 8, x); }
        });
        let median = |mut v: Vec<f64>| { v.sort_by(f64::total_cmp); v[v.len() / 2] };
        println!("{threads} threads; decode: three experts at a time, one token; prompts: whole experts, one per thread, us per expert");
        for (name, slot, dim, mid) in [("NemoChonk", n::SLOT, n::L, n::I), ("Qwen4 8-bit", q8::SLOT, q8::H, q8::M), ("Qwen4 4-bit", kq::SLOT, q8::H, q8::M), ("Qwen4 IQ2", iq::SLOT, q8::H, q8::M), ("Qwen4 IQ3", iq::SLOT, q8::H, q8::M)] {
            if std::env::var("ONLY").is_ok_and(|o| !name.contains(&o)) { continue; }
            // 4-bit: gate and up in 4 bits, down in 5. i-quants: both matrices in groups of 8 weights, or both in groups of 4
            let kind = match name { "Qwen4 4-bit" => 1, "Qwen4 IQ2" => q::IQ + iq::kind(iq::EIGHT, iq::EIGHT) as usize, "Qwen4 IQ3" => q::IQ + iq::kind(iq::FOUR, iq::FOUR) as usize, _ => 0 };
            match name {
                // exponents of scales near 2^-10; the first block of 32 columns pulls all rows down, so that 5 of 6 become zero
                "NemoChonk" => fill(&|at, x| { let p = at % n::SLOT; let q = p % (n::W_NIB + n::W_SCL); if q >= n::W_NIB { 0x7575_7575_7575_7575 } else if p < n::W_NIB && p % (n::L / 2) < 16 { 0xCCCC_CCCC_CCCC_CCCC } else { x } }),
                "Qwen4 8-bit" => fill(&|at, x| { let p = at % q8::SLOT; let q = if p < q8::W1 + q8::S1 { p >= q8::W1 } else { p >= q8::W1 + q8::S1 + q8::W2 }; if q { 0x1111_1111_1111_1111 } else { x } }),
                "Qwen4 4-bit" => fill(&|_, x| x & 0x1FFF_1FFF_1FFF_1FFF),
                // indices into all of the codebooks for 8 weights, IQ1_M's 4096 entries included; an f32 near 1e-4 per 256 weights
                _ => fill(&|at, x| { let p = at % iq::SLOT; let (p, n) = if p < iq::DOWN_AT { (p, iq::N1) } else { (p - iq::DOWN_AT, iq::N2) }; if p >= iq::unit_at(n) { 0x38D1_B717_38D1_B717 } else if p < iq::sgn_at(n) { x & 0x0FFF_0FFF_0FFF_0FFF } else { x } }),
            }
            let x: Vec<Vec<f32>> = (0..32).map(|t| (0..dim).map(|i| if name == "NemoChonk" && i < 32 { 0.7 } else { ((i * 7919 + t * 104729) % 2001) as f32 / 1000.0 - 1.0 }).collect()).collect();
            let all = SETS / slot;
            let next = AtomicUsize::new(0);
            let take = |k: usize| next.fetch_add(k, Relaxed) * 97; // far apart, never one that is still in a cache
            let run = |what: usize| -> f64 { // tokens per expert; 0 = decode
                let mut us = vec![];
                let t0 = std::time::Instant::now();
                while us.len() < 40 || t0.elapsed().as_millis() < 700 {
                    let t = std::time::Instant::now();
                    if what == 0 {
                        let first = take(3);
                        let (mut m, mut o) = (vec![0f32; 3 * mid], vec![0f32; 3 * dim]);
                        let (mp, op, x) = (m.as_mut_ptr() as usize, o.as_mut_ptr() as usize, &x[0]);
                        let e = |i: usize| (mem + (first + i * 97) % all * slot) as *const u8;
                        let pieces = if name == "NemoChonk" { n::PIECES } else { q8::PIECES };
                        pool.run(48, &|j| unsafe { let (i, p) = (j / 16, j % 16); let to = (mp as *mut f32).add(i * mid);
                            if name == "NemoChonk" { n::layer1(e(i), x.as_ptr(), p * mid / 16, (p + 1) * mid / 16, to) } else { q::layer1(q::E::new(e(i), kind), x.as_ptr(), p * mid / 16, (p + 1) * mid / 16, to) } });
                        pool.run(3 * pieces, &|j| unsafe { let (i, p) = (j / pieces, j % pieces); let (m, to) = ((mp as *const f32).add(i * mid), (op as *mut f32).add(i * dim));
                            if name == "NemoChonk" { n::layer2(e(i), m, p, to) } else { q::layer2(q::E::new(e(i), kind), m, p, to) } });
                        us.push(t.elapsed().as_secs_f64() * 1e6 / 3.0);
                    } else {
                        let first = take(48);
                        pool.run(48, &|j| unsafe {
                            thread_local! { static T: std::cell::RefCell<(Vec<f32>, Vec<f32>)> = const { std::cell::RefCell::new((vec![], vec![])) }; }
                            T.with(|v| { let (tmp, out) = &mut *v.borrow_mut(); out.resize(32 * dim, 0.0);
                                let (xs, ys): (Vec<_>, Vec<_>) = (0..what).map(|t| (x[t].as_ptr(), out.as_mut_ptr().add(t * dim))).unzip();
                                let e = (mem + (first + j * 97) % all * slot) as *const u8;
                                if name == "NemoChonk" { n::expert(e, &xs, &ys, tmp) } else { q::expert(q::E::new(e, kind), &xs, &ys, tmp) } });
                        });
                        us.push(t.elapsed().as_secs_f64() * 1e6 / 48.0);
                    }
                }
                median(us)
            };
            for want in ["avx512", "avx2", "avx512", "avx2"] {
                if choose(Some(want)).is_err() { continue; }
                println!("{name:12} {:8} decode {:6.1} | prompts, tokens per expert:{}", kind_name(), run(0), [1, 4, 8, 16, 32].map(|k| format!("  {k}: {:.1}", run(k))).concat());
            }
        }
        pool.hot(false);
        unsafe { std::alloc::dealloc(mem as *mut u8, l) };
    }
    fn kind_name() -> &'static str { super::kind() }
}

#[cfg(test)]
#[path = "cpu/tests.rs"]
mod reference_tests;
