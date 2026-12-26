#![allow(dead_code)]
// The slice of the HIP runtime Pyroclast uses, loaded at run time from the Windows DLL or Linux shared library (nothing is linked).
use std::cell::Cell;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::PathBuf;
#[cfg(windows)]
use std::path::Path;
use std::ptr::null_mut;
use std::sync::OnceLock;

pub type Ptr = u64; // a device address (HIP on one GPU: plain 64-bit pointers, host-pinned memory included)
type H = *mut c_void;

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn LoadLibraryExW(name: *const u16, file: H, flags: u32) -> H;
    fn GetProcAddress(m: H, name: *const c_char) -> H;
    fn GetLastError() -> u32;
}

#[cfg(target_os = "linux")]
#[link(name = "dl")]
extern "C" {
    fn dlopen(name: *const c_char, flags: i32) -> H;
    fn dlsym(m: H, name: *const c_char) -> H;
    fn dlerror() -> *const c_char;
}

macro_rules! hip_api {
    ($($name:ident : fn($($t:ty),*);)*) => {
        #[allow(non_snake_case)]
        struct Api { $($name: unsafe extern "C" fn($($t),*) -> i32,)* hipGetErrorString: unsafe extern "C" fn(i32) -> *const c_char }
        impl Api {
            unsafe fn load(m: H) -> Result<Api, String> {
                Ok(Api {
                    $($name: std::mem::transmute::<H, unsafe extern "C" fn($($t),*) -> i32>(sym(m, stringify!($name))?),)*
                    hipGetErrorString: std::mem::transmute::<H, unsafe extern "C" fn(i32) -> *const c_char>(sym(m, "hipGetErrorString")?),
                })
            }
        }
    };
}

hip_api! {
    hipInit: fn(u32);
    hipSetDevice: fn(i32);
    hipGetDeviceCount: fn(*mut i32);
    hipGetDevicePropertiesR0600: fn(*mut c_void, i32);
    hipDeviceGetPCIBusId: fn(*mut c_char, i32, i32);
    hipMemGetInfo: fn(*mut usize, *mut usize);
    hipMalloc: fn(*mut H, usize);
    hipFree: fn(H);
    hipHostMalloc: fn(*mut H, usize, u32);
    hipHostFree: fn(H);
    hipHostRegister: fn(H, usize, u32);
    hipHostUnregister: fn(H);
    hipHostGetDevicePointer: fn(*mut H, H, u32);
    hipStreamCreateWithFlags: fn(*mut H, u32);
    hipStreamSynchronize: fn(H);
    hipStreamWaitEvent: fn(H, H, u32);
    hipEventCreateWithFlags: fn(*mut H, u32);
    hipEventDestroy: fn(H);
    hipEventRecord: fn(H, H);
    hipEventQuery: fn(H);
    hipEventSynchronize: fn(H);
    hipMemcpyAsync: fn(H, H, usize, i32, H);
    hipMemsetAsync: fn(H, i32, usize, H);
    hipModuleLoadData: fn(*mut H, *const c_void);
    hipModuleGetFunction: fn(*mut H, H, *const c_char);
    hipModuleLaunchKernel: fn(H, u32, u32, u32, u32, u32, u32, u32, H, *mut *mut c_void, *mut *mut c_void);
}

unsafe fn sym(m: H, name: &str) -> Result<H, String> {
    let c = CString::new(name).unwrap();
    #[cfg(windows)]
    let p = GetProcAddress(m, c.as_ptr());
    #[cfg(target_os = "linux")]
    let p = dlsym(m, c.as_ptr());
    if p.is_null() { Err(format!("HIP runtime has no {name}")) } else { Ok(p) }
}

static API: OnceLock<Api> = OnceLock::new();
fn api() -> &'static Api { API.get().expect("hip::init was not called") }

#[track_caller]
fn ck(r: i32, what: &str) {
    if r != 0 {
        let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy();
        let several = match GPU.get() { Some(g) if r == 719 && std::env::var_os("HIP_VISIBLE_DEVICES").is_none() && g.siblings > 1 => format!("\nThis PC has {} AMD graphics units. On one such PC this went away once HIP saw only the card: set the environment variable HIP_VISIBLE_DEVICES to {}.", g.siblings, g.index), _ => String::new() };
        let hint = if r == 719 && crate::mem::MUCH.load(std::sync::atomic::Ordering::Relaxed) { "\nIf this happens at every start: some PCs do not cope with so much page-locked RAM. Set the environment variable PYROCLAST_LOCK to the most GiB to\nlock, for example 16, or 0. That is slower, but the answers are as good." } else { "" };
        panic!("HIP {what} failed: {s} ({r}){several}{hint}");
    }
}
fn try_ck(r: i32, what: &str) -> Result<(), String> {
    if r == 0 { return Ok(()); }
    let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy().into_owned();
    Err(format!("HIP {what}: {s} ({r})"))
}

/// Finds the ROCm folder: PYROCLAST_ROCM, or `rocm-10.2` (Windows) / `rocm` (Linux) beside any parent folder of the program; on Linux then
/// /opt/rocm and what HIP_PATH or ROCM_PATH name. Not so on Windows: these often name an older ROCm, and the driver brings a library that fits.
pub fn rocm_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PYROCLAST_ROCM") { return Some(p.into()); }
    let exe = std::env::current_exe().ok()?;
    #[cfg(windows)] { exe.ancestors().map(|a| a.join("rocm-10.2")).find(|p| p.join("bin").join("amdhip64_7.dll").exists()) }
    #[cfg(not(windows))] {
        exe.ancestors().map(|a| a.join("rocm")).find(|p| hip_libraries(p).next().is_some())
            .or_else(|| std::iter::once(PathBuf::from("/opt/rocm")).chain(["HIP_PATH", "ROCM_PATH"].iter().filter_map(std::env::var_os).map(PathBuf::from)).find(|p| hip_libraries(p).next().is_some()))
    }
}

/// (chip, NemoChonk's kernels, Qwen4's, probe kernels, Qwen4's for 4-bit files, Muse's, Qwen4's for files with NVFP4 experts, Qwen4's for
/// 3-bit files, Qwen4's for files with experts in i-quants, Qwen4's for files with mixed experts, DeepSeek's), one entry per chip build.rs compiled for.
type Code = (&'static str, &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8], &'static [u8]);
static CODES: &[Code] = include!(concat!(env!("OUT_DIR"), "/codes.rs"));

/// `siblings`: how many graphics units HIP sees, with this one.
pub struct Gpu { index: i32, siblings: i32, pub name: String, pub chip: String, pub total: usize, pub integrated: bool, pub luid: u64, pub pci: String }
static GPU: OnceLock<Gpu> = OnceLock::new();
/// The graphics card in use.
pub fn gpu() -> &'static Gpu { GPU.get().expect("hip::init was not called") }
/// The card's PCI address, such as "0000:07:00.0"; empty if the runtime does not say.
fn pci_of(index: i32) -> String {
    let mut s = [0u8; 32];
    if unsafe { (api().hipDeviceGetPCIBusId)(s.as_mut_ptr() as *mut c_char, s.len() as i32, index) } != 0 { return String::new(); }
    String::from_utf8_lossy(&s).trim_end_matches('\0').to_ascii_lowercase()
}
impl Gpu {
    fn all() -> Vec<Gpu> {
        let mut n = 0;
        if unsafe { (api().hipGetDeviceCount)(&mut n) } != 0 { return vec![]; }
        (0..n).filter_map(|index| {
            // hipDeviceProp_tR0600 has 1472 bytes; the places of the fields used here are from hip_runtime_api.h of ROCm 10.2
            let mut p = [0u64; 512];
            if unsafe { (api().hipGetDevicePropertiesR0600)(p.as_mut_ptr() as _, index) } != 0 { return None; }
            let b = unsafe { std::slice::from_raw_parts(p.as_ptr() as *const u8, 4096) };
            let text = |at: usize| b[at..at + 256].iter().take_while(|&&c| c != 0).map(|&c| c as char).collect::<String>();
            let chip = text(1160).split(':').next().unwrap().to_string(); // without ":xnack-" and the like
            Some(Gpu { index, siblings: n, name: text(0), chip, total: p[36] as usize, integrated: b[396..400] != [0; 4], luid: p[34], pci: pci_of(index) })
        }).collect()
    }
    fn codes(&self) -> Option<&'static Code> { CODES.iter().find(|c| c.0 == self.chip) }
    /// Whether the matrix units are of the RDNA 4 kind (or, in the test build, act like it).
    pub fn rdna4(&self) -> bool { cfg!(feature = "as-rdna4") || self.chip.starts_with("gfx12") }
    /// Whether there are no matrix units (or, in the test build, as if).
    pub fn rdna2(&self) -> bool { cfg!(feature = "as-rdna2") || self.chip.starts_with("gfx103") }
    pub fn family(&self) -> &'static str { if self.chip.starts_with("gfx12") { "RDNA 4" } else if self.chip.starts_with("gfx103") { "RDNA 2" } else if self.chip.starts_with("gfx115") { "RDNA 3.5" } else { "RDNA 3" } }
    pub fn nemochonk(&self) -> &'static [u8] { self.codes().unwrap().1 }
    pub fn qwen4(&self) -> &'static [u8] { self.codes().unwrap().2 }
    pub fn qwen4k(&self) -> &'static [u8] { self.codes().unwrap().4 }
    pub fn qwen4k3(&self) -> &'static [u8] { self.codes().unwrap().7 }
    pub fn qwen4km(&self) -> &'static [u8] { self.codes().unwrap().9 }
    pub fn muse(&self) -> &'static [u8] { self.codes().unwrap().5 }
    pub fn qwen4n(&self) -> &'static [u8] { self.codes().unwrap().6 }
    pub fn qwen4i(&self) -> &'static [u8] { self.codes().unwrap().8 }
    pub fn deepseek(&self) -> &'static [u8] { self.codes().unwrap().10 }
    pub fn qwen4f(&self) -> &'static [u8] { self.codes().unwrap().11 }
    pub fn qwen4a(&self) -> &'static [u8] { self.codes().unwrap().12 }
    pub fn nemochonka(&self) -> &'static [u8] { self.codes().unwrap().13 }
    /// For files with experts in i-quants.
    pub fn nemochonki(&self) -> &'static [u8] { self.codes().unwrap().14 }
    pub fn probe(&self) -> &'static [u8] { self.codes().unwrap().3 }
}
/// The card to use: the wanted one, else the largest supported one, graphics inside a processor last.
fn choose(want: Option<usize>, all: Vec<Gpu>, built: impl Fn(&str) -> bool) -> Result<Gpu, String> {
    let list = all.iter().map(|g| format!("\n  --gpu {}  {} ({}, {:.0} GiB){}", g.index, g.name, g.chip, g.total as f64 / (1u64 << 30) as f64, if built(&g.chip) { "" } else { "  not supported" })).collect::<String>();
    let chips = CODES.iter().map(|c| c.0).collect::<Vec<_>>().join(", ");
    let none = || format!("no supported graphics card. This program has GPU code for {chips} (RDNA 2, 3 and 4). Found:{}", if list.is_empty() { " no AMD card at all" } else { &list });
    match want {
        Some(n) => {
            let g = all.into_iter().find(|g| g.index as usize == n).ok_or_else(|| format!("--gpu {n}: there is no such card. Found:{list}"))?;
            if built(&g.chip) { Ok(g) } else { Err(none()) }
        }
        None => all.into_iter().filter(|g| built(&g.chip)).max_by_key(|g| (!g.integrated, g.total, -g.index)).ok_or_else(none),
    }
}

/// Whether these are RDNA 2 cards only. The numbers are Linux's gfx_target_version: 100300 for gfx1030, 0 for a processor.
#[cfg(any(test, not(windows)))]
fn only_rdna2(versions: &[u32]) -> bool { let mut v = versions.iter().filter(|&&v| v > 0).peekable(); v.peek().is_some() && v.all(|v| v / 100 == 1003) }
/// On Linux, prompts hung on an RDNA 2 card in most runs, but in none of ten with a single hardware queue (issue 32; the cause is not known).
/// The runtime reads this when it is loaded. Someone's own setting stays.
#[cfg(not(windows))]
fn settle_queues() {
    if std::env::var_os("GPU_MAX_HW_QUEUES").is_some() { return; }
    let Ok(nodes) = std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes") else { return };
    let v: Vec<u32> = nodes.flatten().filter_map(|n| std::fs::read_to_string(n.path().join("properties")).ok()?.lines().find_map(|l| l.strip_prefix("gfx_target_version ")?.trim().parse().ok())).collect();
    if only_rdna2(&v) { std::env::set_var("GPU_MAX_HW_QUEUES", "1"); eprintln!("  RDNA 2 on Linux: one hardware queue, because prompts can hang with more (GPU_MAX_HW_QUEUES changes it)"); }
}
#[cfg(test)]
#[test] fn finds_rdna2_alone() {
    for (v, want) in [(&[0, 100300][..], true), (&[0, 100302, 100301], true), (&[0, 110000], false), (&[0, 100300, 110000], false), (&[0, 120001], false), (&[0, 90010], false), (&[0], false), (&[], false)] { assert_eq!(only_rdna2(v), want, "{v:?}"); }
}

#[cfg(windows)]
fn load_runtime() -> Result<H, String> {
    use std::os::windows::ffi::OsStrExt;
    let dll = match rocm_dir() { Some(d) => d.join("bin").join("amdhip64_7.dll"), None => Path::new("amdhip64_7.dll").to_path_buf() };
    let w: Vec<u16> = dll.as_os_str().encode_wide().chain([0]).collect();
    unsafe {
        // 0x1100 = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: its own folder first.
        let m = LoadLibraryExW(w.as_ptr(), null_mut(), if dll.is_absolute() { 0x1100 } else { 0 });
        if m.is_null() { return Err(format!("cannot load {} (Windows error {})", dll.display(), GetLastError())); }
        Ok(m)
    }
}

#[cfg(target_os = "linux")]
fn hip_libraries(dir: &std::path::Path) -> impl Iterator<Item = PathBuf> {
    let mut files = Vec::new();
    for sub in ["lib", "lib64", "bin"] {
        let folder = dir.join(sub);
        for name in ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"] {
            let file = folder.join(name);
            if file.is_file() { files.push(file); }
        }
        let mut versions: Vec<_> = std::fs::read_dir(&folder).into_iter().flatten().flatten()
            .map(|entry| entry.path()).filter(|p| p.is_file() && p.file_name().and_then(|n| n.to_str())
                .and_then(|name| name.strip_prefix("libamdhip64.so."))
                .is_some_and(|s| s.contains(".") && s.split(".").all(|v| v.parse::<u32>().is_ok()))).collect();
        versions.sort();
        files.extend(versions);
    }
    files.into_iter()
}

#[cfg(target_os = "linux")]
fn load_runtime() -> Result<H, String> {
    let mut candidates = vec![];
    if let Some(p) = std::env::var_os("PYROCLAST_HIP").or_else(|| std::env::var_os("PYROCLAST_HIP_LIBRARY")) {
        candidates.push(PathBuf::from(p));
    }
    if let Some(rocm) = rocm_dir() { candidates.extend(hip_libraries(&rocm)); }
    candidates.extend(["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"].map(PathBuf::from));
    let mut errors = vec![];
    for path in candidates {
        use std::os::unix::ffi::OsStrExt;
        let name = CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
        unsafe {
            let m = dlopen(name.as_ptr(), 2); // RTLD_NOW | RTLD_LOCAL
            if !m.is_null() { return Ok(m); }
            let error = dlerror();
            let error = if error.is_null() { "unknown loader error".into() } else { CStr::from_ptr(error).to_string_lossy() };
            errors.push(format!("{}: {error}", path.display()));
        }
    }
    Err(format!("cannot load HIP runtime (set PYROCLAST_HIP or PYROCLAST_HIP_LIBRARY and check LD_LIBRARY_PATH):\n{}", errors.join("\n")))
}

pub fn init(want: Option<usize>) -> Result<(), String> {
    if API.get().is_some() { return Ok(()); }
    #[cfg(not(windows))] settle_queues();
    unsafe {
        let m = load_runtime()?;
        let a = Api::load(m)?;
        let _ = API.set(a);
        try_ck((api().hipInit)(0), "hipInit")?;
        let _ = GPU.set(choose(want, Gpu::all(), |chip| CODES.iter().any(|c| c.0 == chip))?);
        try_ck((api().hipSetDevice)(gpu().index), "hipSetDevice")?;
        (api().hipFree)(null_mut()); // warms up the context: the first hipMemGetInfo can fail without it
    }
    Ok(())
}

/// Every thread that calls HIP binds the device once.
pub fn bind_thread() { ck(unsafe { (api().hipSetDevice)(gpu().index) }, "hipSetDevice"); }

pub fn mem_info() -> (usize, usize) {
    let (mut f, mut t) = (0usize, 0usize);
    ck(unsafe { (api().hipMemGetInfo)(&mut f, &mut t) }, "hipMemGetInfo");
    (f, t)
}
pub fn try_malloc(n: usize) -> Result<Ptr, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipMalloc)(&mut p, n) }, "hipMalloc")?;
    Ok(p as Ptr)
}
pub fn malloc(n: usize) -> Ptr { try_malloc(n).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn free(p: Ptr) { ck(unsafe { (api().hipFree)(p as H) }, "hipFree"); }

/// The groups (tokens, weight rows) of a prompt's multiplication, and whether neighbouring groups go along the rows: then they share the
/// tokens they read, otherwise the weights. The shorter side goes first, so that the groups that run at once share both.
pub fn tiles(tokens: usize, rows: usize) -> ((u32, u32), bool) {
    let (t, r) = (tokens.div_ceil(128) as u32, rows.div_ceil(128) as u32);
    if r <= 2 * t { ((r, t), true) } else { ((t, r), false) }
}

/// Page-locked host memory. `coherent`: GPU and CPU see each other's writes while a kernel runs.
pub fn host_alloc(n: usize, coherent: bool) -> *mut u8 { try_host_alloc(n, coherent).unwrap_or_else(|e| panic!("{e} ({:.1} MiB)", n as f64 / 1048576.0)) }
pub fn try_host_alloc(n: usize, coherent: bool) -> Result<*mut u8, String> {
    let mut p = null_mut();
    try_ck(unsafe { (api().hipHostMalloc)(&mut p, n, if coherent { 0x4000_0000 } else { 0x8000_0000 }) }, "hipHostMalloc")?;
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, n) };
    Ok(p as *mut u8)
}
pub fn host_free(p: *mut u8) { ck(unsafe { (api().hipHostFree)(p as H) }, "hipHostFree"); }
pub fn host_register(p: *mut u8, n: usize) -> Result<Ptr, String> {
    try_ck(unsafe { (api().hipHostRegister)(p as H, n, 2) }, "hipHostRegister")?; // 2 = mapped
    let mut d = null_mut();
    if let Err(e) = try_ck(unsafe { (api().hipHostGetDevicePointer)(&mut d, p as H, 0) }, "hipHostGetDevicePointer") {
        host_unregister(p);
        return Err(e);
    }
    Ok(d as Ptr)
}
/// The address under which the GPU sees page-locked RAM.
pub fn device_ptr(p: *const u8) -> Result<Ptr, String> {
    let mut d: H = std::ptr::null_mut();
    try_ck(unsafe { (api().hipHostGetDevicePointer)(&mut d, p as H, 0) }, "hipHostGetDevicePointer")?;
    Ok(d as Ptr)
}
pub fn host_unregister(p: *mut u8) { ck(unsafe { (api().hipHostUnregister)(p as H) }, "hipHostUnregister"); }

/// The way into VRAM for RAM that Windows did not let us page-lock: piece by piece through a small page-locked ring.
/// Always for the same stream: a half of the ring is free again once that stream has passed the event at its end.
pub struct Ferry { ring: *mut u8, passed: [Event; 2], at: Cell<usize> }
impl Ferry {
    const PIECE: usize = 4 << 20;
    const HALF: usize = 4; // pieces
    pub fn new() -> Ferry { Ferry { ring: host_alloc(2 * Self::HALF * Self::PIECE, false), passed: [Event::new(), Event::new()], at: Cell::new(0) } }
    pub fn copy_h2d(&self, s: &Stream, dst: Ptr, src: *const u8, n: usize) {
        for from in (0..n).step_by(Self::PIECE) {
            let (i, n) = (self.at.get(), Self::PIECE.min(n - from));
            let half = i / Self::HALF;
            if i % Self::HALF == 0 { self.passed[half].wait(); } // returns at once the first time round
            let p = unsafe { self.ring.add(i * Self::PIECE) };
            unsafe { std::ptr::copy_nonoverlapping(src.add(from), p, n) };
            s.copy_h2d(dst + from as Ptr, p, n);
            if i % Self::HALF == Self::HALF - 1 { s.record(self.passed[half]); }
            self.at.set((i + 1) % (2 * Self::HALF));
        }
    }
}

#[derive(Clone, Copy)]
pub struct Stream(H);
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}
#[derive(Clone, Copy)]
pub struct Event(H);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
#[derive(Clone, Copy, PartialEq)]
pub struct Kernel(H);
unsafe impl Send for Kernel {}
unsafe impl Sync for Kernel {}

impl Event {
    pub fn new() -> Event {
        let mut e = null_mut();
        ck(unsafe { (api().hipEventCreateWithFlags)(&mut e, 2) }, "hipEventCreate"); // 2 = no timing
        Event(e)
    }
    pub fn done(&self) -> bool { unsafe { (api().hipEventQuery)(self.0) == 0 } }
    pub fn free(self) { ck(unsafe { (api().hipEventDestroy)(self.0) }, "hipEventDestroy"); }
    pub fn wait(&self) { ck(unsafe { (api().hipEventSynchronize)(self.0) }, "hipEventSynchronize"); }
}

/// An event that is recorded again and again while others still wait for it. On Linux several take turns, so that none is recorded again
/// while it is pending and `record` does not have to wait; on Windows it is a single one.
pub struct Relay { events: Vec<Event>, now: Cell<usize> }
impl Relay {
    const TURNS: usize = if cfg!(any(target_os = "linux", feature = "as-linux")) { 16 } else { 1 };
    pub fn new() -> Relay { Relay { events: (0..Self::TURNS).map(|_| Event::new()).collect(), now: Cell::new(0) } }
    pub fn record(&self, s: &Stream) {
        self.now.set((self.now.get() + 1) % Self::TURNS);
        s.record(self.events[self.now.get()]);
    }
    /// The one recorded last.
    pub fn last(&self) -> Event { self.events[self.now.get()] }
}

impl Stream {
    /// For code that takes a stream and will not use it.
    pub fn nowhere() -> Stream { Stream(std::ptr::null_mut()) }
    pub fn new() -> Stream {
        let mut s = null_mut();
        ck(unsafe { (api().hipStreamCreateWithFlags)(&mut s, 1) }, "hipStreamCreate");
        Stream(s)
    }
    pub fn sync(&self) { ck(unsafe { (api().hipStreamSynchronize)(self.0) }, "hipStreamSynchronize"); }
    /// Records `e`; on Windows this is also what hands the queued work to the GPU.
    pub fn record(&self, e: Event) {
        // HIP 7.1 leaves re-recording a pending event undefined. Synchronizing a
        // newly created event returns immediately.
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        e.wait();
        ck(unsafe { (api().hipEventRecord)(e.0, self.0) }, "hipEventRecord");
    }
    /// Hands the queued work to the GPU, by recording an event nobody waits for: `e` on Windows. On Linux one of 32 markers, so that the
    /// wait in `record` is for the marker of 32 calls ago and not for the one just queued.
    pub fn hand_over(&self, e: Event) {
        #[cfg(not(any(target_os = "linux", feature = "as-linux")))]
        self.record(e);
        #[cfg(any(target_os = "linux", feature = "as-linux"))]
        {
            static MARKS: OnceLock<[Event; 32]> = OnceLock::new();
            static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let _ = e;
            self.record(MARKS.get_or_init(|| std::array::from_fn(|_| Event::new()))[NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) % 32]);
        }
    }
    pub fn wait_event(&self, e: Event) { ck(unsafe { (api().hipStreamWaitEvent)(self.0, e.0, 0) }, "hipStreamWaitEvent"); }
    pub fn copy_h2d(&self, dst: Ptr, src: *const u8, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 1, self.0) }, "copy to GPU"); }
    pub fn copy_d2h(&self, dst: *mut u8, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 2, self.0) }, "copy from GPU"); }
    pub fn copy_d2d(&self, dst: Ptr, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 3, self.0) }, "copy on GPU"); }
    pub fn zero(&self, dst: Ptr, n: usize) { self.fill(dst, 0, n); }
    pub fn fill(&self, dst: Ptr, byte: u8, n: usize) { ck(unsafe { (api().hipMemsetAsync)(dst as H, byte as i32, n, self.0) }, "hipMemset"); }

    /// Launches `groups` workgroups of `local` threads. `args` is a #[repr(C)] struct laid out like the kernel's parameters.
    pub fn launch<A: Copy>(&self, k: Kernel, groups: (u32, u32), local: u32, args: &A) {
        if groups.0 == 0 || groups.1 == 0 { return; }
        let mut size = std::mem::size_of::<A>();
        // HIP_LAUNCH_PARAM_BUFFER_POINTER, ..._SIZE, END
        let mut extra: [*mut c_void; 5] = [1 as _, args as *const A as _, 2 as _, &mut size as *mut usize as _, 3 as _];
        ck(unsafe {
            (api().hipModuleLaunchKernel)(k.0, groups.0, groups.1, 1, local, 1, 1, 0, self.0, null_mut(), extra.as_mut_ptr())
        }, "kernel launch");
    }
}

pub struct Module(H);
unsafe impl Send for Module {}
unsafe impl Sync for Module {}
impl Module {
    pub fn load(code: &[u8]) -> Result<Module, String> {
        let mut m = null_mut();
        try_ck(unsafe { (api().hipModuleLoadData)(&mut m, code.as_ptr() as _) }, "hipModuleLoadData")?;
        Ok(Module(m))
    }
    pub fn get(&self, name: &str) -> Kernel {
        let c = CString::new(name).unwrap();
        let mut f = null_mut();
        ck(unsafe { (api().hipModuleGetFunction)(&mut f, self.0, c.as_ptr()) }, name);
        Kernel(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn g(index: i32, chip: &str, gib: usize, integrated: bool) -> Gpu { Gpu { index, siblings: 1, name: format!("card {index}"), chip: chip.into(), total: gib << 30, integrated, luid: 0, pci: String::new() } }
    #[test] fn picks_the_right_card() {
        // every chip of a full build, so that a build with PYROCLAST_CHIPS passes too
        let built = |c: &str| ["gfx103", "gfx11", "gfx12"].iter().any(|p| c.starts_with(p)) && c != "gfx1036";
        let pick = |want, all| choose(want, all, built).map(|g| g.index);
        assert_eq!(pick(None, vec![g(0, "gfx1100", 24, false)]), Ok(0));
        assert_eq!(pick(None, vec![g(0, "gfx1036", 48, true), g(1, "gfx1100", 16, false)]), Ok(1)); // a Ryzen's own graphics are RDNA 2
        assert_eq!(pick(None, vec![g(0, "gfx1103", 48, true), g(1, "gfx1102", 8, false), g(2, "gfx1100", 20, false)]), Ok(2));
        assert_eq!(pick(None, vec![g(0, "gfx1100", 24, false), g(1, "gfx1101", 24, false)]), Ok(0)); // equal: the first one
        assert_eq!(pick(Some(1), vec![g(0, "gfx1100", 24, false), g(1, "gfx1101", 16, false)]), Ok(1));
        assert!(pick(Some(5), vec![g(0, "gfx1100", 24, false)]).unwrap_err().contains("no such card"));
        assert_eq!(pick(None, vec![g(0, "gfx1036", 48, true), g(1, "gfx1030", 16, false)]), Ok(1));
        assert_eq!(pick(None, vec![g(0, "gfx1030", 16, false), g(1, "gfx1100", 24, false)]), Ok(1));
        assert!(pick(None, vec![g(0, "gfx1036", 48, true)]).unwrap_err().contains("not supported")); // never the small one by accident
        assert!(pick(None, vec![g(0, "gfx1012", 8, false)]).unwrap_err().contains("not supported"));
        assert!(pick(None, vec![]).unwrap_err().contains("no AMD card"));
    }
}
