//! Host memory and thread affinity; keep OS APIs out of the inference kernels.
#[cfg(windows)]
mod os {
    #[link(name = "kernel32")]
    extern "system" {
        fn VirtualAlloc(p: *mut u8, n: usize, kind: u32, prot: u32) -> *mut u8;
        fn VirtualFree(p: *mut u8, n: usize, kind: u32) -> i32;
    }
    pub unsafe fn alloc(n: usize) -> *mut u8 { VirtualAlloc(std::ptr::null_mut(), n, 0x3000, 4) }
    pub unsafe fn free(p: *mut u8, _n: usize) { VirtualFree(p, 0, 0x8000); }
}

#[cfg(target_os = "linux")]
mod os {
    use std::collections::BTreeSet;
    use std::sync::OnceLock;
    extern "C" {
        fn mmap(p: *mut u8, n: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn madvise(p: *mut u8, n: usize, advice: i32) -> i32;
        fn munmap(p: *mut u8, n: usize) -> i32;
        fn sched_getaffinity(pid: i32, size: usize, mask: *mut usize) -> i32;
        fn sched_setaffinity(pid: i32, size: usize, mask: *const usize) -> i32;
    }
    pub unsafe fn alloc(n: usize) -> *mut u8 {
        let p = mmap(std::ptr::null_mut(), n, 3, 0x22, -1, 0); // RW, PRIVATE | ANONYMOUS
        if p as isize == -1 { return std::ptr::null_mut(); }
        // Request large pages for the expert mapping before HIP pins it. The
        // kernel can still back any part with ordinary pages. Leave smaller
        // allocations, including the temporary pinning reserve, alone.
        if n >= 2usize << 30 && std::env::var("PYROCLAST_HUGEPAGES").as_deref() == Ok("1") {
            const MADV_HUGEPAGE: i32 = 14;
            if madvise(p, n, MADV_HUGEPAGE) != 0 {
                eprintln!("  huge pages unavailable, continuing with normal pages: {}", std::io::Error::last_os_error());
            }
        }
        p
    }
    pub unsafe fn free(p: *mut u8, n: usize) { munmap(p, n); }

    /// Honor the process cpuset and Linux's actual SMT numbering (e.g. 0,8).
    /// Cache before pinning any thread, since getaffinity reads the calling thread.
    pub fn cores() -> &'static Vec<Vec<usize>> {
        static CORES: OnceLock<Vec<Vec<usize>>> = OnceLock::new();
        CORES.get_or_init(|| {
            let mut allowed = [0usize; 16];
            if unsafe { sched_getaffinity(0, std::mem::size_of_val(&allowed), allowed.as_mut_ptr()) } != 0 { return vec![]; }
            let has = |c: usize| c < 1024 && allowed[c / 64] & (1usize << (c % 64)) != 0;
            let mut groups = BTreeSet::new();
            for c in (0..1024).filter(|&c| has(c)) {
                let path = format!("/sys/devices/system/cpu/cpu{c}/topology/thread_siblings_list");
                let text = std::fs::read_to_string(path).unwrap_or_else(|_| c.to_string());
                let mut siblings = vec![];
                for part in text.trim().split(',') {
                    let (lo, hi) = part.split_once('-').unwrap_or((part, part));
                    if let (Ok(lo), Ok(hi)) = (lo.parse::<usize>(), hi.parse::<usize>()) {
                        siblings.extend((lo..=hi.min(1023)).filter(|&i| has(i)));
                    }
                }
                if siblings.is_empty() { siblings.push(c); }
                groups.insert(siblings);
            }
            let mut cores: Vec<_> = groups.into_iter().collect();
            // Prefer faster cores on heterogeneous systems, within the allowed CPU set.
            cores.sort_by_cached_key(|siblings| {
                let path = format!("/sys/devices/system/cpu/cpu{}/cpu_capacity", siblings[0]);
                std::cmp::Reverse(std::fs::read_to_string(path).ok().and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(0))
            });
            cores
        })
    }
    pub fn pin(core: usize) {
        let cores = cores();
        if cores.is_empty() { return; }
        let mut mask = [0usize; 16];
        for &c in &cores[core % cores.len()] { mask[c / 64] |= 1usize << (c % 64); }
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()); }
    }
}

pub use os::{alloc, free};
#[cfg(target_os = "linux")]
pub use os::{cores, pin};
