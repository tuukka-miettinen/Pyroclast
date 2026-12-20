// The CPU side of the mixture of experts: AVX2/AVX-512 kernels for experts that are not in VRAM, and the thread pool.
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

pub const L: usize = 768;
pub const I: usize = 4096;
pub const W_NIB: usize = I * L / 2;
pub const W_SCL: usize = I * L / 32;
/// One expert: [W1 nibbles][W1 scales][W2 nibbles][W2 scales], the same bytes in RAM and in VRAM.
///
/// The activation between W1 and W2 is a squared ReLU: about 84% of its results are exactly zero, and then that column of W2 does
/// not matter. So W2 lies column by column, and only the columns that count are ever read. In pieces of 128 rows: a column is 64
/// bytes, byte i = row i (low nibble) and row i + 64 (high). A block of 32 columns shares 128 scales, four at a time for the rows
/// 2i, 2i + 1, 2i + 64, 2i + 65.
pub const SLOT: usize = 2 * (W_NIB + W_SCL);

static LUT: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

mod avx2;
mod avx512;
mod simd16;
#[cfg(test)]
mod tests;

// The binary baseline is x86-64-v3 (AVX2, FMA, F16C). Only this dispatch may enter AVX-512 code.
fn avx512() -> bool {
    static USE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE.get_or_init(|| {
        std::env::var("PYROCLAST_CPU").as_deref() != Ok("avx2")
            && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
    })
}
pub fn backend() -> &'static str { if avx512() { "AVX-512" } else { "AVX2" } }
pub unsafe fn layer1(e: *const u8, lat: *const f32, r0: usize, r1: usize, inter: *mut f32) {
    if avx512() { avx512::layer1(e, lat, r0, r1, inter) } else { avx2::layer1(e, lat, r0, r1, inter) }
}
pub const ROWS: usize = 128;
pub const PIECES: usize = L / ROWS;
pub unsafe fn layer2(e: *const u8, inter: *const f32, q: usize, out: *mut f32) {
    if avx512() { avx512::layer2(e, inter, q, out) } else { avx2::layer2(e, inter, q, out) }
}
/// Brings W2 from the order of the file (rows of blocks: one scale, then 16 bytes for 32 columns) into the one above.
pub unsafe fn pack2(src: *const u8, dst: *mut u8) {
    let low = _mm_set1_epi8(15);
    for q in 0..PIECES {
        for b in 0..I / 32 {
            let from = |r: usize| src.add(((q * ROWS + r) * (I / 32) + b) * 17);
            let to = dst.add(q * I * 64 + b * 32 * 64);
            for g in 0..4 {
                let (mut x, mut y) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
                for i in 0..16 {
                    let (u, v) = (_mm_loadu_si128(from(g * 16 + i).add(1) as _), _mm_loadu_si128(from(g * 16 + i + 64).add(1) as _));
                    x[i] = _mm_or_si128(_mm_and_si128(u, low), _mm_slli_epi16::<4>(_mm_and_si128(v, low)));
                    y[i] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(u), low), _mm_andnot_si128(low, v));
                }
                for (m, first) in [(&mut x, 0), (&mut y, 16)] {
                    for _ in 0..4 { // four perfect shuffles turn rows into columns
                        let o = *m;
                        for i in 0..8 { m[2 * i] = _mm_unpacklo_epi8(o[i], o[i + 8]); m[2 * i + 1] = _mm_unpackhi_epi8(o[i], o[i + 8]); }
                    }
                    for i in 0..16 { _mm_storeu_si128(to.add((first + i) * 64 + g * 16) as _, m[i]); }
                }
            }
            let sc = dst.add(W_NIB + q * I / 32 * ROWS + b * ROWS);
            for i in 0..32 { for (k, r) in [2 * i, 2 * i + 1, 2 * i + 64, 2 * i + 65].into_iter().enumerate() { *sc.add(i * 4 + k) = *from(r); } }
        }
    }
}
pub unsafe fn expert(e: *const u8, lat: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    if avx512() { avx512::expert(e, lat, out, tmp) } else { avx2::expert(e, lat, out, tmp) }
}
pub unsafe fn half_to_f32(src: *const u16, dst: *mut f32, n: usize) {
    if avx512() { avx512::half_to_f32(src, dst, n) } else { avx2::half_to_f32(src, dst, n) }
}
pub unsafe fn axpy(a: f32, x: *const f32, y: *mut f32, n: usize) {
    if avx512() { avx512::axpy(a, x, y, n) } else { avx2::axpy(a, x, y, n) }
}

// ---------------------------------------------------------------- thread pool
type Job = *const (dyn Fn(usize) + Sync);
struct Shared {
    next: AtomicU64, // job number << 32 | next task: one word, so a late thread can never take a task of another job
    job: std::cell::UnsafeCell<(Job, usize)>,
    done: AtomicUsize,
    hot: AtomicBool, // spin between jobs instead of sleeping
    lock: Mutex<()>,
    wake: Condvar,
}
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

#[derive(Clone)]
pub struct Pool { s: Arc<Shared> }

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GetCurrentThread() -> isize;
    fn SetThreadPriority(t: isize, p: i32) -> i32;
    fn SetThreadAffinityMask(t: isize, mask: usize) -> usize;
}
/// Keeps the calling thread on one physical core, either hardware thread, at raised priority. Pinned to a single hardware
/// thread at normal priority it now and then lost it to another program for a 25 ms time slice, and every token waited.
#[cfg(windows)]
pub fn pin(core: usize) { unsafe { SetThreadAffinityMask(GetCurrentThread(), 3 << (core * 2)); SetThreadPriority(GetCurrentThread(), 2); } }

#[cfg(target_os = "linux")]
pub fn pin(core: usize) { crate::platform::pin(core); }

impl Pool {
    /// `threads` workers including the caller of `run`.
    pub fn new(threads: usize) -> Pool {
        fn none(_: usize) {}
        let s = Arc::new(Shared {
            next: AtomicU64::new(0), job: std::cell::UnsafeCell::new((&none as &(dyn Fn(usize) + Sync) as Job, 0)),
            done: AtomicUsize::new(0), hot: AtomicBool::new(false), lock: Mutex::new(()), wake: Condvar::new(),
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
                    let (job, n) = unsafe { std::ptr::read_volatile(s.job.get()) };
                    work(&s, seen, job, n);
                }
            }).unwrap();
        }
        Pool { s }
    }
    pub fn hot(&self, on: bool) {
        self.s.hot.store(on, Relaxed);
        if on { drop(self.s.lock.lock().unwrap()); self.s.wake.notify_all(); }
    }
    /// Runs f(0..n) across the pool and returns when all are done. One caller at a time.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        if n == 0 { return; }
        let s = &self.s;
        s.done.store(0, Relaxed);
        let job: Job = unsafe { std::mem::transmute(f as *const _) };
        // Close the old job first, so a late thread that reads the new job's size cannot take a task under the old number.
        s.next.store(s.next.load(Relaxed) | 0xFFFF_FFFF, SeqCst);
        unsafe { std::ptr::write_volatile(s.job.get(), (job, n)) };
        let g = ((s.next.load(Relaxed) >> 32) + 1) & 0xFFFF_FFFF;
        s.next.store(g << 32, Release);
        if !s.hot.load(Relaxed) { drop(s.lock.lock().unwrap()); s.wake.notify_all(); }
        work(s, g, job, n);
        while s.done.load(Acquire) < n { _mm_pause(); }
    }
}
fn work(s: &Shared, g: u64, job: Job, n: usize) {
    loop {
        let v = s.next.load(Acquire);
        if v >> 32 != g || (v & 0xFFFF_FFFF) as usize >= n { return; }
        if s.next.compare_exchange_weak(v, v + 1, AcqRel, Relaxed).is_err() { continue; }
        unsafe { (*job)((v & 0xFFFF_FFFF) as usize) };
        s.done.fetch_add(1, Release);
    }
}
