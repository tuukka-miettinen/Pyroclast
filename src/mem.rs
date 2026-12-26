// Memory for weights: VRAM in big blocks, RAM in one piece, page-locked as far as Windows allows it.
use crate::hip::{self, Ptr};

/// Bump allocator over 64 MiB VRAM blocks.
pub struct Vram { cur: Ptr, left: usize, pub total: usize, /// only counts: nothing is taken, and what `get` returns is no address
    pub dry: bool }
impl Vram {
    pub fn new() -> Vram { Vram { cur: 0, left: 0, total: 0, dry: false } }
    pub fn counting() -> Vram { Vram { dry: true, ..Vram::new() } }
    pub fn get(&mut self, n: usize) -> Ptr {
        let n = n.next_multiple_of(256);
        let take = |n: usize| if self.dry { 1 << 20 } else { hip::malloc(n) };
        if n >= 8 << 20 { let p = take(n); self.total += n; return p; }
        if n > self.left { self.cur = take(64 << 20); self.left = 64 << 20; self.total += 64 << 20; }
        let p = self.cur;
        self.cur += n as Ptr;
        self.left -= n;
        p
    }
}

pub const ENGINE_PINS: usize = 1 << 30; // more than the loader's and the engine's own page-locked buffers take
/// Windows limits how much RAM one program may page-lock: 76 GiB on a PC with 96, about 46.5 on one with 64. So what the GPU reads
/// directly comes first, then the experts: they are only ever copied. If not all fit, the draft head's stay behind, which reading a
/// prompt never needs.
pub fn gpu_host(n: usize) -> Result<(*mut u8, Ptr), String> {
    let p = big_host(n)?;
    match hip::host_register(p, n) {
        Ok(address) => Ok((p, address)),
        Err(e) => {
            unsafe { crate::platform::free(p, n); }
            Err(format!("page-locking RAM: {e}"))
        }
    }
}
/// Whether gigabytes of experts are page-locked: the first suspect if the driver gives up.
pub static MUCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Says how it went: `n` bytes are page-locked, `left` experts are not.
pub fn told(n: usize, left: usize, t: std::time::Instant) {
    if n >= 4 << 30 { MUCH.store(true, std::sync::atomic::Ordering::Relaxed); }
    eprintln!("  page-locked {:.1} GiB of RAM in {:.1} s{}", n as f64 / (1u64 << 30) as f64, t.elapsed().as_secs_f32(),
        if left > 0 { format!("; OS allows no more, {left} experts take a detour") } else { String::new() });
}
/// RAM in whole pages, to be page-locked.
pub fn big_host(n: usize) -> Result<*mut u8, String> {
    let p = unsafe { crate::platform::alloc(n) };
    if p.is_null() { return Err(format!("not enough RAM for {:.1} GiB", n as f64 / (1u64 << 30) as f64)); }
    Ok(p)
}
/// Page-locks `parts` pieces of `each` bytes from `p` on, as long as the OS allows it and would allow `spare` bytes more.
/// Returns how many it got.
pub fn lock(p: *mut u8, parts: usize, each: usize, spare: usize) -> usize {
    assert!(each % 4096 == 0);
    let Ok(hold) = big_host(spare) else { return 0 };
    let held = hip::host_register(hold, spare).is_ok();
    // PYROCLAST_LOCK: GiB at most, for PCs whose driver does not cope with more, and to try what a PC with less RAM does
    let parts = std::env::var("PYROCLAST_LOCK").ok().and_then(|v| v.parse::<f64>().ok()).map_or(parts, |g| parts.min((g * (1u64 << 30) as f64) as usize / each));
    let n = if held { (0..parts).take_while(|i| hip::host_register(unsafe { p.add(i * each) }, each).is_ok()).count() } else { 0 };
    if held { hip::host_unregister(hold); }
    unsafe { crate::platform::free(hold, spare) };
    n
}
