// What the graphics card and the processor are doing, from AMD's driver library and Windows' counters, or from the files of the amdgpu driver. It only reads.
use super::pc::Card;
use std::time::{Duration, SystemTime};

/// Clock in MHz, power in W, `hot` in degrees; `load`, `cpu` and `own_cpu` in percent. `own`: bytes that the engine has on the card and
/// in RAM as graphics memory.
#[derive(Clone, Default, Debug)]
pub struct Now { pub load: Option<u32>, pub clock: Option<u32>, pub power: Option<u32>, pub hot: Option<u32>, pub cpu: Option<f64>, pub own_cpu: Option<f64>, pub own: Option<(f64, f64)> }

/// Processor times so far: busy and all, of the whole PC; and of one process.
#[derive(Clone, Copy, Default)]
struct Times { busy: u64, all: u64, pid: u32, own: u64 }

pub struct Sensors { card: imp::Gpu, before: Times }
impl Sensors {
    pub fn new(card: Option<&Card>) -> Sensors { Sensors { card: imp::Gpu::new(card), before: Times::default() } }
    /// `pid`: the engine, if there is one.
    pub fn read(&mut self, pid: Option<u32>) -> Now {
        let mut n = self.card.read(pid);
        let b = self.before;
        if let Some((busy, all)) = imp::cpu() {
            let own = pid.and_then(imp::used);
            let t = Times { busy, all, pid: if own.is_some() { pid.unwrap_or(0) } else { 0 }, own: own.unwrap_or(0) };
            let share = |x: u64| 100.0 * x as f64 / all.saturating_sub(b.all).max(1) as f64;
            if b.all > 0 && all > b.all {
                n.cpu = Some(share(busy.saturating_sub(b.busy)).min(100.0));
                if t.pid != 0 && t.pid == b.pid { n.own_cpu = Some(share(t.own.saturating_sub(b.own)).min(100.0)); }
            }
            self.before = t;
        }
        n
    }
}
pub use imp::{listener, started};

#[cfg(windows)]
mod imp {
    use super::*;
    use std::ffi::{c_char, c_void};
    type H = *mut c_void;
    type Pdh = *mut u8; // as in win.rs
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: H, flags: u32) -> H;
        fn GetProcAddress(m: H, name: *const c_char) -> H;
        fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> H;
        fn GetProcessTimes(p: H, created: *mut u64, ended: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
        fn CloseHandle(h: H) -> i32;
    }
    #[link(name = "iphlpapi")]
    extern "system" { fn GetExtendedTcpTable(to: *mut u32, size: *mut u32, order: i32, family: u32, class: i32, zero: u32) -> u32; }
    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(src: *const u16, user: usize, q: *mut Pdh) -> u32;
        fn PdhAddEnglishCounterW(q: Pdh, path: *const u16, user: usize, c: *mut Pdh) -> u32;
        fn PdhCollectQueryData(q: Pdh) -> u32;
        fn PdhGetFormattedCounterArrayW(c: Pdh, fmt: u32, size: *mut u32, n: *mut u32, items: *mut Item) -> u32;
        fn PdhCloseQuery(q: Pdh) -> u32;
    }
    #[repr(C)]
    struct Item { name: *mut u16, status: u32, value: i64 }
    type Query = unsafe extern "system" fn(H, i32, *mut [i32; 513]) -> i32;
    type Count = unsafe extern "system" fn(H, *mut i32) -> i32;
    type Memory = unsafe extern "system" fn(H, i32, *mut [u64; 37]) -> i32; // ADLMemoryInfo2: the size in bytes, then 288 bytes more

    /// AMD's driver library (ADL): its context, how to ask it, and the number it has for the card.
    pub struct Gpu(Option<(H, Query, i32)>);
    /// The first of those with the most memory, as pc::card chooses too. Graphics inside a processor are often listed first.
    pub(super) fn largest(sizes: impl Iterator<Item = Option<u64>>) -> i32 { sizes.enumerate().filter_map(|(i, n)| Some((n?, i))).fold((0, 0), |a, x| if x.0 > a.0 { x } else { a }).1 as i32 }
    /// ADL asks for memory once and never gives it back.
    unsafe extern "system" fn room(n: i32) -> H { Box::leak(vec![0u64; n.max(0) as usize / 8 + 1].into_boxed_slice()).as_mut_ptr() as H }
    impl Gpu {
        pub fn new(_: Option<&Card>) -> Gpu {
            type Create = unsafe extern "system" fn(unsafe extern "system" fn(i32) -> H, i32, *mut H) -> i32;
            unsafe {
                let name: Vec<u16> = "atiadlxx.dll\0".encode_utf16().collect();
                let m = LoadLibraryExW(name.as_ptr(), std::ptr::null_mut(), 0x800); // from System32 only
                if m.is_null() { return Gpu(None); }
                let (create, query) = (GetProcAddress(m, c"ADL2_Main_Control_Create".as_ptr()), GetProcAddress(m, c"ADL2_New_QueryPMLogData_Get".as_ptr()));
                if create.is_null() || query.is_null() { return Gpu(None); }
                let mut ctx = std::ptr::null_mut();
                if std::mem::transmute::<H, Create>(create)(room, 1, &mut ctx) != 0 { return Gpu(None); }
                let (count, memory) = (GetProcAddress(m, c"ADL2_Adapter_NumberOfAdapters_Get".as_ptr()), GetProcAddress(m, c"ADL2_Adapter_MemoryInfo2_Get".as_ptr()));
                let mut n = 0;
                let known = !count.is_null() && !memory.is_null() && std::mem::transmute::<H, Count>(count)(ctx, &mut n) == 0;
                let at = largest((0..if known { n } else { 0 }).map(|i| { let mut b = [0u64; 37]; (std::mem::transmute::<H, Memory>(memory)(ctx, i, &mut b) == 0).then_some(b[0]) }));
                Gpu(Some((ctx, std::mem::transmute::<H, Query>(query), at)))
            }
        }
        pub fn read(&self, pid: Option<u32>) -> Now {
            let mut n = Now { own: pid.and_then(memory), ..Now::default() };
            let Some((ctx, query, at)) = self.0 else { return n };
            let mut log = [0i32; 513]; // ADLPMLogDataOutput: its size, then for each of 256 sensors whether there is one and what it says
            log[0] = 4 * 513;
            if unsafe { query(ctx, at, &mut log) } != 0 { return n; }
            let get = |i: usize| (log[1 + 2 * i] != 0).then_some(log[2 + 2 * i].max(0) as u32);
            (n.clock, n.load, n.hot, n.power) = (get(1), get(19), get(27), get(73).or(get(23)));
            n
        }
    }
    /// What Windows counts for one process: graphics memory on the card, and in RAM.
    fn memory(pid: u32) -> Option<(f64, f64)> {
        let start = format!("pid_{pid}_");
        unsafe {
            let mut q = std::ptr::null_mut();
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 { return None; }
            let counters = ["\\GPU Process Memory(*)\\Dedicated Usage\0", "\\GPU Process Memory(*)\\Shared Usage\0"].map(|p| { let mut c = std::ptr::null_mut(); PdhAddEnglishCounterW(q, p.encode_utf16().collect::<Vec<_>>().as_ptr(), 0, &mut c); c });
            PdhCollectQueryData(q);
            let sum = |c: Pdh| {
                let (mut size, mut n) = (0u32, 0u32);
                PdhGetFormattedCounterArrayW(c, 0x400, &mut size, &mut n, std::ptr::null_mut()); // 0x400: 64-bit integers
                let mut b = vec![0u64; size as usize / 8 + 1];
                if size == 0 || PdhGetFormattedCounterArrayW(c, 0x400, &mut size, &mut n, b.as_mut_ptr() as *mut Item) != 0 { return None; }
                let name = |p: *const u16| String::from_utf16_lossy(std::slice::from_raw_parts(p, (0..200).take_while(|&i| *p.add(i) != 0).count()));
                Some(std::slice::from_raw_parts(b.as_ptr() as *const Item, n as usize).iter().filter(|i| i.status <= 1 && name(i.name).starts_with(&start)).map(|i| i.value as f64).sum())
            };
            let r = sum(counters[0]).zip(sum(counters[1]));
            PdhCloseQuery(q);
            r
        }
    }
    pub fn cpu() -> Option<(u64, u64)> {
        let (mut idle, mut kernel, mut user) = (0, 0, 0); // the kernel's time contains the idle time
        (unsafe { GetSystemTimes(&mut idle, &mut kernel, &mut user) } != 0).then(|| ((kernel + user).saturating_sub(idle), kernel + user))
    }
    fn times(pid: u32) -> Option<[u64; 4]> {
        unsafe {
            let p = OpenProcess(0x1000, 0, pid); // PROCESS_QUERY_LIMITED_INFORMATION
            if p.is_null() { return None; }
            let mut t = [0u64; 4];
            let [a, b, c, d] = &mut t;
            let ok = GetProcessTimes(p, a, b, c, d) != 0;
            CloseHandle(p);
            ok.then_some(t)
        }
    }
    pub fn used(pid: u32) -> Option<u64> { times(pid).map(|t| t[2] + t[3]) }
    /// When a process was started. Windows counts tenths of microseconds since 1601.
    pub fn started(pid: u32) -> Option<SystemTime> { Some(SystemTime::UNIX_EPOCH + Duration::from_micros((times(pid)?[0] / 10).checked_sub(11_644_473_600_000_000)?)) }
    /// The process that listens on a port of this PC.
    pub fn listener(port: u16) -> Option<u32> {
        let mut size = 0;
        unsafe { GetExtendedTcpTable(std::ptr::null_mut(), &mut size, 0, 2, 3, 0); } // IPv4, TCP_TABLE_OWNER_PID_LISTENER
        let mut b = vec![0u32; size as usize / 4 + 64];
        size = 4 * b.len() as u32;
        if unsafe { GetExtendedTcpTable(b.as_mut_ptr(), &mut size, 0, 2, 3, 0) } != 0 { return None; }
        // a count, then state, address, port, address, port, process for each
        b[1..].chunks_exact(6).take(b[0] as usize).find(|r| (r[2] as u16).swap_bytes() == port).map(|r| r[5])
    }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use std::path::{Path, PathBuf};
    extern "C" { fn sysconf(what: i32) -> i64; }
    fn text(p: impl AsRef<Path>) -> String { std::fs::read_to_string(p).map_or(String::new(), |s| s.trim().to_string()) }
    fn number(p: impl AsRef<Path>) -> Option<u64> { text(p).parse().ok() }
    fn all(dir: impl AsRef<Path>) -> Vec<PathBuf> { std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect() }

    pub struct Gpu(Option<PathBuf>);
    impl Gpu {
        pub fn new(card: Option<&Card>) -> Gpu { Gpu(card.map(|c| Path::new("/sys/bus/pci/devices").join(&c.id))) }
        pub fn read(&self, pid: Option<u32>) -> Now {
            let Some(d) = &self.0 else { return Now::default() };
            let h = all(d.join("hwmon")).into_iter().next().unwrap_or_default();
            let temp = |label: &str| all(&h).into_iter().find(|p| p.to_string_lossy().ends_with("_label") && text(p) == label).and_then(|p| number(p.to_string_lossy().replace("_label", "_input")));
            let small = |x: Option<u64>, by: u64| x.map(|x| (x / by) as u32);
            let used = number(d.join("mem_info_vram_used"));
            // when the driver has to move memory to RAM it still counts it for the process, but the card and the borrowed RAM show it
            let own = pid.and_then(|p| Some((on_card(p)?.min(used?) as f64, number(d.join("mem_info_gtt_used")).unwrap_or(0) as f64)));
            Now { load: small(number(d.join("gpu_busy_percent")), 1), clock: small(number(h.join("freq1_input")), 1_000_000), power: small(number(h.join("power1_average")).or_else(|| number(h.join("power1_input"))), 1_000_000),
                hot: small(temp("junction").or_else(|| temp("edge")).or_else(|| number(h.join("temp1_input"))), 1000), own, ..Now::default() }
        }
    }
    /// Bytes that a process has on the card on which it has most.
    fn on_card(pid: u32) -> Option<u64> { all(format!("/sys/class/kfd/kfd/proc/{pid}")).iter().filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("vram_"))).filter_map(number).max() }
    pub fn cpu() -> Option<(u64, u64)> {
        let s = text("/proc/stat");
        let t: Vec<u64> = s.lines().next()?.split_whitespace().skip(1).take(8).filter_map(|x| x.parse().ok()).collect(); // user nice system idle iowait ...
        let whole: u64 = t.iter().sum();
        Some((whole - t.get(3)? - t.get(4)?, whole))
    }
    /// The numbers of /proc/PID/stat after the name, which may contain anything.
    fn stat(pid: u32) -> Option<Vec<u64>> { Some(text(format!("/proc/{pid}/stat")).rsplit_once(')')?.1.split_whitespace().skip(1).map(|x| x.parse().unwrap_or(0)).collect()) }
    pub fn used(pid: u32) -> Option<u64> { let s = stat(pid)?; Some(s.get(10)? + s.get(11)?) }
    pub fn started(pid: u32) -> Option<SystemTime> {
        let boot: u64 = text("/proc/stat").lines().find_map(|l| l.strip_prefix("btime "))?.trim().parse().ok()?;
        let ticks = unsafe { sysconf(2) }.max(1) as f64; // _SC_CLK_TCK
        Some(SystemTime::UNIX_EPOCH + Duration::from_secs(boot) + Duration::from_secs_f64(*stat(pid)?.get(18)? as f64 / ticks))
    }
    /// The Pyroclast that serves on a port.
    pub fn listener(port: u16) -> Option<u32> {
        all("/proc").iter().find_map(|p| {
            let pid: u32 = p.file_name()?.to_str()?.parse().ok()?;
            let line = std::fs::read(p.join("cmdline")).ok()?;
            let words: Vec<String> = line.split(|&b| b == 0).map(|w| String::from_utf8_lossy(w).into_owned()).collect();
            let ports = words.iter().position(|w| w == "--port").and_then(|i| words.get(i + 1)).cloned().unwrap_or("8083,8082".into());
            (words[0].ends_with("pyroclast") && words.iter().any(|w| w == "serve") && ports.split(',').any(|p| p.trim() == port.to_string())).then_some(pid)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(windows)]
    #[test] fn takes_the_card_with_the_most_memory() {
        for (sizes, want) in [(&[Some(2 << 30), Some(2 << 30), Some(24 << 30), Some(24 << 30)][..], 2), (&[Some(24 << 30), Some(2 << 30)], 0), (&[None, Some(16 << 30)], 1), (&[None], 0), (&[], 0)] { assert_eq!(imp::largest(sizes.iter().copied()), want, "{sizes:?}"); }
    }
    #[test] fn sees_this_process() {
        let me = std::process::id();
        let age = SystemTime::now().duration_since(started(me).unwrap()).unwrap_or_default();
        assert!(age < Duration::from_secs(3600), "{age:?}");
        let mut s = Sensors { card: imp::Gpu::new(None), before: Times::default() };
        assert!(s.read(Some(me)).cpu.is_none()); // nothing to compare with yet
        let t = std::time::Instant::now();
        while t.elapsed() < Duration::from_millis(300) { std::hint::black_box(t); }
        let n = s.read(Some(me));
        assert!(n.cpu.unwrap() > 0.0 && n.own_cpu.unwrap() > 0.0 && n.own_cpu.unwrap() <= 100.0, "{n:?}");
        #[cfg(windows)] {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            assert_eq!(listener(l.local_addr().unwrap().port()), Some(me));
        }
    }
}
