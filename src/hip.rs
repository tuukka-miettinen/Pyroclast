#![allow(dead_code)]
// The slice of the HIP runtime Pyroclast uses, loaded from amdhip64_7.dll at run time (nothing is linked).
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
    hipDeviceGetName: fn(*mut c_char, i32, i32);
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
        panic!("HIP {what} failed: {s} ({r})");
    }
}
fn try_ck(r: i32, what: &str) -> Result<(), String> {
    if r == 0 { return Ok(()); }
    let s = unsafe { CStr::from_ptr((api().hipGetErrorString)(r)) }.to_string_lossy().into_owned();
    Err(format!("HIP {what}: {s} ({r})"))
}

/// Finds the ROCm folder: PYROCLAST_ROCM, or `rocm-10.2` beside any parent folder of the program.
pub fn rocm_dir() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("PYROCLAST_ROCM") { return Some(p.into()); }
    #[cfg(windows)]
    {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().map(|a| a.join("rocm-10.2")).find(|p| p.join("bin").join("amdhip64_7.dll").exists())
    }
    #[cfg(target_os = "linux")]
    { Some(PathBuf::from("/opt/rocm")) }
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
fn load_runtime() -> Result<H, String> {
    let mut candidates = vec![];
    if let Some(p) = std::env::var_os("PYROCLAST_HIP_LIBRARY") { candidates.push(PathBuf::from(p)); }
    if let Some(rocm) = rocm_dir() {
        for dir in ["lib", "lib64"] {
            for name in ["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"] { candidates.push(rocm.join(dir).join(name)); }
        }
    }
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
    Err(format!("cannot load HIP runtime (set PYROCLAST_HIP_LIBRARY and LD_LIBRARY_PATH):\n{}", errors.join("\n")))
}

pub fn init() -> Result<(), String> {
    if API.get().is_some() { return Ok(()); }
    unsafe {
        let m = load_runtime()?;
        let a = Api::load(m)?;
        let _ = API.set(a);
        try_ck((api().hipInit)(0), "hipInit")?;
        try_ck((api().hipSetDevice)(0), "hipSetDevice")?;
        (api().hipFree)(null_mut());
    }
    Ok(())
}

/// Every thread that calls HIP binds the device once.
pub fn bind_thread() { ck(unsafe { (api().hipSetDevice)(0) }, "hipSetDevice"); }

pub fn device_name() -> String {
    let mut b = [0 as c_char; 256];
    ck(unsafe { (api().hipDeviceGetName)(b.as_mut_ptr(), 256, 0) }, "hipDeviceGetName");
    unsafe { CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
}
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

/// Page-locked host memory. `coherent`: GPU and CPU see each other's writes while a kernel runs.
pub fn host_alloc(n: usize, coherent: bool) -> *mut u8 {
    let mut p = null_mut();
    ck(unsafe { (api().hipHostMalloc)(&mut p, n, if coherent { 0x4000_0000 } else { 0x8000_0000 }) }, "hipHostMalloc");
    unsafe { std::ptr::write_bytes(p as *mut u8, 0, n) };
    p as *mut u8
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
pub fn host_unregister(p: *mut u8) { ck(unsafe { (api().hipHostUnregister)(p as H) }, "hipHostUnregister"); }

#[derive(Clone, Copy)]
pub struct Stream(H);
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}
#[derive(Clone, Copy)]
pub struct Event(H);
unsafe impl Send for Event {}
unsafe impl Sync for Event {}
#[derive(Clone, Copy)]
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

impl Stream {
    pub fn new() -> Stream {
        let mut s = null_mut();
        ck(unsafe { (api().hipStreamCreateWithFlags)(&mut s, 1) }, "hipStreamCreate");
        Stream(s)
    }
    pub fn sync(&self) { ck(unsafe { (api().hipStreamSynchronize)(self.0) }, "hipStreamSynchronize"); }
    /// Records `e`; on Windows this is also what hands the queued work to the GPU.
    pub fn record(&self, e: Event) {
        // HIP 7.1 defines re-recording a still-recording event as undefined.
        // In particular, the submission marker is shared by many prefill flushes.
        #[cfg(target_os = "linux")]
        e.wait();
        ck(unsafe { (api().hipEventRecord)(e.0, self.0) }, "hipEventRecord");
    }
    pub fn wait_event(&self, e: Event) { ck(unsafe { (api().hipStreamWaitEvent)(self.0, e.0, 0) }, "hipStreamWaitEvent"); }
    pub fn copy_h2d(&self, dst: Ptr, src: *const u8, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 1, self.0) }, "copy to GPU"); }
    pub fn copy_d2h(&self, dst: *mut u8, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 2, self.0) }, "copy from GPU"); }
    pub fn copy_d2d(&self, dst: Ptr, src: Ptr, n: usize) { ck(unsafe { (api().hipMemcpyAsync)(dst as H, src as H, n, 3, self.0) }, "copy on GPU"); }
    pub fn zero(&self, dst: Ptr, n: usize) { ck(unsafe { (api().hipMemsetAsync)(dst as H, 0, n, self.0) }, "hipMemset"); }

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
