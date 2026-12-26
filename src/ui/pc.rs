// What the page needs from Windows or Linux: the graphics cards and their driver, RAM, room on a drive, a child process that never
// outlives us, the browser. Nothing here loads HIP or touches the card. And the setup check, which only looks and changes nothing.
use crate::json::q;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

/// `memory` in bytes. `chip`: such as gfx1100, where the system says so (Linux). `id`: how win::vram_in_use names it.
#[derive(Clone, Default, Debug)]
pub struct Card { pub name: String, pub amd: bool, pub memory: u64, pub chip: String, pub driver: String, pub luid: u64, pub id: String }

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::{ffi::OsStrExt, io::AsRawHandle, process::CommandExt};
    type H = *mut std::ffi::c_void;
    #[link(name = "dxgi")]
    extern "system" { fn CreateDXGIFactory(id: *const [u8; 16], f: *mut *mut *const usize) -> i32; }
    #[link(name = "advapi32")]
    extern "system" { fn RegGetValueW(root: isize, key: *const u16, name: *const u16, flags: u32, kind: *mut u32, to: *mut u8, size: *mut u32) -> i32; }
    #[link(name = "shell32")]
    extern "system" { fn ShellExecuteW(w: H, verb: *const u16, file: *const u16, args: *const u16, dir: *const u16, show: i32) -> isize; }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(dir: *const u16, mine: *mut u64, total: *mut u64, free: *mut u64) -> i32;
        fn GlobalMemoryStatusEx(s: *mut Status) -> i32;
        fn CreateJobObjectW(sec: H, name: *const u16) -> H;
        fn SetInformationJobObject(job: H, what: i32, info: *const u64, size: u32) -> i32;
        fn AssignProcessToJobObject(job: H, process: H) -> i32;
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> H;
        fn QueryFullProcessImageNameW(p: H, flags: u32, to: *mut u16, size: *mut u32) -> i32;
        fn TerminateProcess(p: H, code: u32) -> i32;
        fn WaitForSingleObject(h: H, ms: u32) -> u32;
        fn CloseHandle(h: H) -> i32;
    }
    /// MEMORYSTATUSEX
    #[repr(C)]
    struct Status { len: u32, load: u32, total: u64, free: u64, rest: [u64; 5] }
    fn wide(s: impl AsRef<std::ffi::OsStr>) -> Vec<u16> { s.as_ref().encode_wide().chain([0]).collect() }
    fn text(w: &[u16]) -> String { String::from_utf16_lossy(&w[..w.iter().position(|&c| c == 0).unwrap_or(w.len())]).trim().to_string() }

    /// DXGI_ADAPTER_DESC
    #[repr(C)]
    struct Desc { name: [u16; 128], vendor: u32, rest: [u32; 3], memory: usize, more: [usize; 2], luid: u64 }
    /// The adapters in this PC, as DXGI lists them. No device is made for that.
    pub fn cards() -> Vec<Card> {
        const FACTORY: [u8; 16] = [0xec, 0x66, 0x71, 0x7b, 0xc7, 0x21, 0xae, 0x44, 0xb2, 0x1a, 0xc9, 0xae, 0x32, 0x1a, 0xe3, 0x69]; // IDXGIFactory
        // the places of the functions in the tables of IDXGIFactory and IDXGIAdapter
        const RELEASE: usize = 2;
        const ENUM_ADAPTERS: usize = 7;
        const GET_DESC: usize = 8;
        let mut all: Vec<Card> = vec![];
        unsafe {
            let mut f: *mut *const usize = std::ptr::null_mut();
            if CreateDXGIFactory(&FACTORY, &mut f) != 0 || f.is_null() { return all; }
            let next: extern "system" fn(*mut *const usize, u32, *mut *mut *const usize) -> i32 = std::mem::transmute(*(*f).add(ENUM_ADAPTERS));
            for i in 0..32 {
                let mut a: *mut *const usize = std::ptr::null_mut();
                if next(f, i, &mut a) != 0 || a.is_null() { break; }
                let describe: extern "system" fn(*mut *const usize, *mut Desc) -> i32 = std::mem::transmute(*(*a).add(GET_DESC));
                let mut d: Desc = std::mem::zeroed();
                if describe(a, &mut d) == 0 && d.vendor != 0x1414 && !all.iter().any(|c| c.luid == d.luid) { // 0x1414: Microsoft's own, without a card
                    let name = text(&d.name);
                    all.push(Card { driver: driver(&name), name, amd: d.vendor == 0x1002, memory: d.memory as u64, luid: d.luid, ..Card::default() });
                }
                let release: extern "system" fn(*mut *const usize) -> u32 = std::mem::transmute(*(*a).add(RELEASE));
                release(a);
            }
            let release: extern "system" fn(*mut *const usize) -> u32 = std::mem::transmute(*(*f).add(RELEASE));
            release(f);
        }
        all
    }
    /// The driver's version, from the registry's list of display adapters.
    fn driver(card: &str) -> String {
        let read = |i: u32, name: &str| {
            let key = wide(format!("SYSTEM\\CurrentControlSet\\Control\\Class\\{{4d36e968-e325-11ce-bfc1-08002be10318}}\\{i:04}"));
            let (mut b, mut n) = ([0u16; 256], 512u32);
            // HKEY_LOCAL_MACHINE, RRF_RT_REG_SZ
            (unsafe { RegGetValueW(0x8000_0002u32 as i32 as isize, key.as_ptr(), wide(name).as_ptr(), 2, std::ptr::null_mut(), b.as_mut_ptr() as _, &mut n) } == 0).then(|| text(&b))
        };
        let Some(i) = (0..32).find(|&i| read(i, "DriverDesc").is_some_and(|d| d == card)) else { return String::new() };
        let (version, package) = (read(i, "DriverVersion").unwrap_or_default(), read(i, "RadeonSoftwareVersion").unwrap_or_default());
        if package.is_empty() { version } else { format!("{version} (AMD Software {package})") }
    }
    pub fn total_ram() -> Option<usize> {
        let mut s = Status { len: 64, load: 0, total: 0, free: 0, rest: [0; 5] };
        (unsafe { GlobalMemoryStatusEx(&mut s) } != 0).then_some(s.total as usize)
    }
    /// Bytes free for us on the drive with `dir`, and the size of the drive.
    pub fn room(dir: &Path) -> Option<(u64, u64)> {
        let (mut mine, mut total, mut free) = (0, 0, 0);
        (unsafe { GetDiskFreeSpaceExW(wide(dir).as_ptr(), &mut mine, &mut total, &mut free) } != 0).then_some((mine, total))
    }
    pub fn prepare(c: &mut Command) { c.creation_flags(0x0800_0000); } // CREATE_NO_WINDOW
    /// Windows ends the child when this program ends, however that happens: the last handle to the job closes with it.
    pub fn leash(c: &Child) {
        static JOB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        unsafe {
            let job = *JOB.get_or_init(|| {
                let j = CreateJobObjectW(std::ptr::null_mut(), std::ptr::null());
                let mut info = [0u64; 18]; // JOBOBJECT_EXTENDED_LIMIT_INFORMATION, 144 bytes
                info[2] = 0x2000; // LimitFlags: JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                SetInformationJobObject(j, 9, info.as_ptr(), 144);
                j as usize
            });
            AssignProcessToJobObject(job as H, c.as_raw_handle() as H);
        }
    }
    /// Does something with a process if it runs this very program. The number cannot pass to another process while it is open here.
    fn with_us<T>(pid: u32, access: u32, f: impl FnOnce(H) -> T) -> Option<T> {
        unsafe {
            let p = OpenProcess(0x1000 | access, 0, pid); // PROCESS_QUERY_LIMITED_INFORMATION
            if p.is_null() { return None; }
            let (mut b, mut n) = ([0u16; 1024], 1024u32);
            let same = QueryFullProcessImageNameW(p, 0, b.as_mut_ptr(), &mut n) != 0 && std::env::current_exe().is_ok_and(|e| e.to_string_lossy().eq_ignore_ascii_case(&String::from_utf16_lossy(&b[..n as usize])));
            let r = same.then(|| f(p));
            CloseHandle(p);
            r
        }
    }
    pub fn is_us(pid: u32) -> bool { with_us(pid, 0, |_| ()).is_some() }
    pub fn end(pid: u32) -> Result<(), String> {
        // PROCESS_TERMINATE and SYNCHRONIZE; Windows needs a moment to take back the RAM of a large model
        match with_us(pid, 0x10_0001, |p| unsafe { TerminateProcess(p, u32::MAX) != 0 && WaitForSingleObject(p, 30_000) == 0 }) { Some(true) => Ok(()), _ => Err("The running model could not be stopped.".into()) }
    }
    /// Whether another program ended it on purpose: PowerShell's Stop-Process leaves this code.
    pub fn sent_away(c: &std::process::ExitStatus) -> bool { c.code() == Some(-1) }
    pub fn open(url: &str) -> bool { unsafe { ShellExecuteW(std::ptr::null_mut(), wide("open").as_ptr(), wide(url).as_ptr(), std::ptr::null(), std::ptr::null(), 1) > 32 } }
    pub fn runtime() -> Option<PathBuf> { crate::hip::rocm_dir().map(|d| d.join("bin").join("amdhip64_7.dll")).filter(|p| p.exists()) }
    /// The one that comes with the graphics driver, which is taken if there is no ROCm folder.
    pub fn other_runtime() -> Option<PathBuf> { let p = Path::new(&std::env::var_os("SystemRoot")?).join("System32").join("amdhip64_7.dll"); p.exists().then_some(p) }
    pub fn may_use_card() -> Result<(), String> { Ok(()) }
}

#[cfg(not(windows))]
mod imp {
    use super::*;
    use std::os::unix::{ffi::OsStrExt, process::CommandExt};
    extern "C" {
        fn prctl(what: i32, a: usize, b: usize, c: usize, d: usize) -> i32;
        fn getppid() -> i32;
        fn kill(pid: i32, signal: i32) -> i32;
        fn statvfs(path: *const std::ffi::c_char, to: *mut [u64; 32]) -> i32;
    }
    fn read(p: PathBuf) -> String { std::fs::read_to_string(p).map_or(String::new(), |s| s.trim().to_string()) }
    /// Marketing names by device and revision, from libdrm's list: "744C,	C8,	AMD Radeon RX 7900 XTX".
    fn name_of(device: &str, revision: &str) -> Option<String> {
        let list = std::fs::read_to_string("/usr/share/libdrm/amdgpu.ids").ok()?;
        let hex = |s: &str| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok();
        let want = (hex(device)?, hex(revision)?);
        list.lines().find_map(|l| { let mut p = l.splitn(3, ','); ((hex(p.next()?)?, hex(p.next()?)?) == want).then(|| p.next().map(|n| n.trim().to_string()))? })
    }
    /// The amdgpu driver's cards from sysfs, with the chip from the list of compute devices.
    pub fn cards() -> Vec<Card> {
        let mut chips = vec![]; // PCI address, chip
        for n in std::fs::read_dir("/sys/class/kfd/kfd/topology/nodes").into_iter().flatten().flatten() {
            let text = read(n.path().join("properties"));
            let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(k)?.trim().parse::<u32>().ok()).unwrap_or(0);
            let (v, at) = (get("gfx_target_version "), get("location_id "));
            if v > 0 { chips.push((format!("{:04x}:{:02x}:{:02x}.{}", get("domain "), at >> 8 & 255, at >> 3 & 31, at & 7), format!("gfx{}{:x}{:x}", v / 10000, v / 100 % 100, v % 100))); }
        }
        let mut all: Vec<Card> = vec![];
        for e in std::fs::read_dir("/sys/class/drm").into_iter().flatten().flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if !n.starts_with("card") || n.contains('-') { continue; }
            let d = e.path().join("device");
            let amd = read(d.join("vendor")) == "0x1002";
            let id = std::fs::canonicalize(&d).ok().and_then(|d| Some(d.file_name()?.to_string_lossy().into_owned())).unwrap_or_default();
            let name = if amd { name_of(&read(d.join("device")), &read(d.join("revision"))).unwrap_or("an AMD card".into()) } else { "a card that is not from AMD".into() };
            let chip = chips.iter().find(|c| c.0 == id).map_or(String::new(), |c| c.1.clone());
            all.push(Card { name, amd, memory: read(d.join("mem_info_vram_total")).parse().unwrap_or(0), chip, driver: if amd { format!("amdgpu, Linux {}", read("/proc/sys/kernel/osrelease".into())) } else { String::new() }, luid: 0, id });
        }
        all
    }
    pub fn total_ram() -> Option<usize> { read("/proc/meminfo".into()).lines().find_map(|l| l.strip_prefix("MemTotal:"))?.trim().trim_end_matches(" kB").parse::<usize>().ok().map(|k| k * 1024) }
    pub fn room(dir: &Path) -> Option<(u64, u64)> {
        let c = std::ffi::CString::new(dir.as_os_str().as_bytes()).ok()?;
        let mut s = [0u64; 32]; // f_bsize, f_frsize, f_blocks, f_bfree, f_bavail
        (unsafe { statvfs(c.as_ptr(), &mut s) } == 0).then_some((s[4] * s[1], s[2] * s[1]))
    }
    /// The child gets a signal when the thread that started it ends: that thread lives as long as this program.
    pub fn prepare(c: &mut Command) {
        let me = std::process::id() as i32;
        unsafe { c.pre_exec(move || { prctl(1, 15, 0, 0, 0); if getppid() != me { return Err(std::io::ErrorKind::Other.into()); } Ok(()) }); } // PR_SET_PDEATHSIG, SIGTERM
    }
    pub fn leash(_: &Child) {}
    pub fn is_us(pid: u32) -> bool {
        // that is what Linux adds after a new build
        let bare = |p: PathBuf| p.to_string_lossy().trim_end_matches(" (deleted)").to_string();
        std::fs::read_link(format!("/proc/{pid}/exe")).ok().zip(std::env::current_exe().ok()).is_some_and(|(a, b)| bare(a) == bare(b))
    }
    pub fn end(pid: u32) -> Result<(), String> {
        for signal in [15, 9] { // SIGTERM, SIGKILL
            for i in 0..80 {
                if !is_us(pid) { return Ok(()); }
                if i == 0 { unsafe { kill(pid as i32, signal); } }
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        }
        Err("The running model could not be stopped.".into())
    }
    pub fn sent_away(c: &std::process::ExitStatus) -> bool { std::os::unix::process::ExitStatusExt::signal(c) == Some(15) }
    pub fn open(url: &str) -> bool {
        use std::process::Stdio;
        if std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none() { return false; }
        Command::new("xdg-open").arg(url).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null()).spawn().is_ok()
    }
    pub fn runtime() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("PYROCLAST_HIP") { return Some(PathBuf::from(p)).filter(|p| p.exists()); }
        let d = crate::hip::rocm_dir()?;
        ["lib", "bin"].iter().flat_map(|l| std::fs::read_dir(d.join(l)).into_iter().flatten().flatten()).map(|e| e.path()).find(|p| p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("libamdhip64.so")))
    }
    pub fn other_runtime() -> Option<PathBuf> { None }
    /// ROCm talks to the card through this file, which often belongs to a group of its own.
    pub fn may_use_card() -> Result<(), String> {
        match std::fs::OpenOptions::new().read(true).write(true).open("/dev/kfd") {
            Ok(_) => Ok(()),
            Err(e) if e.kind() == std::io::ErrorKind::PermissionDenied => Err("Your user may not use the card for calculations. Usually this helps, followed by a new login: sudo usermod -aG render,video $USER".into()),
            Err(_) => Err("/dev/kfd is missing: the amdgpu driver runs without its part for calculations. A newer kernel usually has it.".into()),
        }
    }
}
pub use imp::{end, is_us, leash, open, prepare, room, sent_away, total_ram};

const GIB: f64 = (1u64 << 30) as f64;

/// The card Pyroclast would most likely take: the largest one from AMD.
pub fn card() -> Option<Card> { imp::cards().into_iter().filter(|c| c.amd).max_by_key(|c| c.memory) }

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum State { Good, Look, Bad }
/// What docs/HARDWARE.md says about a card, by its name, or by its chip where that is all there is.
pub fn judge(name: &str, chip: &str) -> (State, &'static str) {
    use State::*;
    const UNTESTED: (State, &str) = (Good, "Should work, but nobody has reported trying it on this card yet.");
    const NEW: (State, &str) = (Look, "Experimental: RDNA 4 has its own code, and few people have tried it.");
    const OLD: (State, &str) = (Look, "Experimental: RDNA 2 has no matrix units, so prompts are read more slowly.");
    const INSIDE: (State, &str) = (Look, "Graphics inside a processor. RDNA 3 and 3.5 are experimental, older ones do not work.");
    const NO: (State, &str) = (Bad, "This card does not work with Pyroclast. It needs a Radeon RX 6600 or newer.");
    let n = name.to_uppercase().replace("(TM)", "");
    let words: Vec<&str> = n.split_whitespace().collect();
    let after = |w: &str| words.iter().position(|x| *x == w).and_then(|i| words.get(i + 1)).and_then(|x| x.parse::<u32>().ok());
    if let Some(x) = after("RX") {
        let tested = ["RX 7900 XTX", "RX 7900 XT", "RX 7800 XT", "RX 9070 XT", "RX 9060 XT", "RX 6800 XT"].iter().any(|t| n.ends_with(t));
        return match x { _ if tested => (Good, "Pyroclast has been run on this card."), 7000..=7999 => UNTESTED, 9000..=9999 => NEW, 6600..=6999 => OLD, _ => NO };
    }
    if let Some(w) = words.iter().find(|w| w.len() == 5 && w[1..].parse::<u32>().is_ok()) {
        match &w[..2] { "W7" => return UNTESTED, "R9" => return NEW, "W6" if *w == "W6800" => return OLD, _ => {} }
    }
    if words.last().is_some_and(|w| *w == "GRAPHICS" || w.strip_suffix(['M', 'S']).is_some_and(|x| x.parse::<u32>().is_ok())) { return INSIDE; }
    match chip {
        "gfx1100" | "gfx1101" | "gfx1102" => UNTESTED,
        "gfx1200" | "gfx1201" => NEW,
        "gfx1030" | "gfx1031" | "gfx1032" => OLD,
        "gfx1103" | "gfx1150" | "gfx1151" | "gfx1152" | "gfx1153" => INSIDE,
        "" => (Look, "This name says nothing about the chip. \"pyroclast probe\" tests the card itself; it needs no model."),
        _ => NO,
    }
}

/// One line of the setup check: what, how it is, what was found, what to do about it.
pub struct Check { pub name: &'static str, pub state: State, pub found: String, pub todo: String }
impl Check {
    fn new(name: &'static str, state: State, found: impl Into<String>, todo: impl Into<String>) -> Check { Check { name, state, found: found.into(), todo: todo.into() } }
    pub fn json(&self) -> String { format!("{{\"name\":{},\"state\":\"{}\",\"found\":{},\"todo\":{}}}", q(self.name), match self.state { State::Good => "ok", State::Look => "look", State::Bad => "problem" }, q(&self.found), q(&self.todo)) }
}

/// Looks at the PC. `folders`: where the models are. `store`: where downloads go, which need not exist yet.
pub fn checks(folders: &[PathBuf], store: &Path) -> Vec<Check> {
    use State::*;
    let mut out = vec![];
    let cards = imp::cards();
    match cards.iter().filter(|c| c.amd).max_by_key(|c| c.memory) {
        Some(c) => {
            let gib = c.memory as f64 / GIB;
            let (state, mut say) = { let (s, t) = judge(&c.name, &c.chip); (s, t.to_string()) };
            let tight = state != Bad && gib > 0.0 && gib < 9.0;
            if tight { say += " Its graphics memory is very tight: close other programs before you start a model."; }
            out.push(Check::new("Graphics card", if tight { Look } else { state }, format!("{}{}, {gib:.0} GiB", c.name, if c.chip.is_empty() { String::new() } else { format!(" ({})", c.chip) }), say));
            out.push(match imp::may_use_card() {
                Err(e) => Check::new("Graphics driver", Bad, c.driver.clone(), e),
                Ok(()) if c.driver.is_empty() => Check::new("Graphics driver", Look, "Its version could not be found out.", "If a model does not start, install the current driver from amd.com."),
                Ok(()) => Check::new("Graphics driver", Good, c.driver.clone(), ""),
            });
        }
        None => {
            let others = cards.iter().map(|c| c.name.clone()).collect::<Vec<_>>().join(", ");
            out.push(Check::new("Graphics card", Bad, if others.is_empty() { "No graphics card was found.".into() } else { format!("No AMD card. Found: {others}") }, "Pyroclast needs a Radeon RX 6600 or newer. If there is one in this PC, its driver is missing: install it from amd.com."));
        }
    }
    let wants = if cfg!(windows) { "They come with AMD's graphics driver: install the current one from amd.com." } else { "Install ROCm in /opt/rocm or in a folder rocm beside Pyroclast's folder, or name its folder in the environment variable PYROCLAST_ROCM." };
    out.push(match (imp::runtime(), imp::other_runtime()) {
        (Some(p), _) => {
            let at = p.parent().and_then(|p| p.parent()).unwrap_or(&p).to_path_buf();
            let version = std::fs::read_to_string(at.join(".info").join("version")).map_or(String::new(), |v| format!("ROCm {}, ", v.trim()));
            Check::new("ROCm libraries", Good, format!("{version}{}", at.display()), "")
        }
        (None, Some(p)) => Check::new("ROCm libraries", Good, format!("the graphics driver's own, {}", p.display()), ""),
        _ => Check::new("ROCm libraries", Bad, "They were not found.", wants),
    });
    // the same as cpu::choose, without choosing
    let old = !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c"));
    let cores = crate::cpu::cores().len();
    out.push(if old { Check::new("Processor", Bad, "It has no AVX2.", "Pyroclast needs a processor with AVX2, FMA and F16C.") } else { Check::new("Processor", Good, format!("{cores} cores, {}", crate::cpu::kind()), "") });
    out.push(match total_ram() {
        Some(n) => {
            let (gib, free) = (n as f64 / GIB, crate::win::free_ram().map_or(String::new(), |f| format!(", {:.0} GiB of it free now (a running model takes much of it)", f as f64 / GIB)));
            // 32 GB is what the smallest PC in docs/HARDWARE.md had; a little of it belongs to the system
            let small = gib < 30.0;
            Check::new("RAM", if small { Look } else { Good }, format!("{gib:.0} GiB{free}"), if small { "Nobody has reported a PC with less than 32 GB. Muse Glimmer needs the least RAM: it lies on the graphics card." } else { "" })
        }
        None => Check::new("RAM", Look, "Its size could not be found out.", ""),
    });
    let mut seen = vec![];
    for f in folders {
        let Some((free, total)) = room(f) else { continue };
        if seen.contains(&total) { continue; } // the same drive once more
        seen.push(total);
        let gib = free as f64 / GIB;
        let small = gib < 15.0; // the smallest model with its helpers, docs/MODELS.md
        out.push(Check::new("Room for models", if small { Look } else { Good }, format!("{gib:.0} GiB free of {:.0} GiB, {}", total as f64 / GIB, f.display()), if small { "The smallest model takes 15 GiB with its draft model and picture reader. Models that are there already are not affected." } else { "" }));
    }
    if folders.is_empty() {
        let free = super::hub::room(store).map_or(0.0, |r| r as f64 / GIB);
        out.push(Check::new("Room for models", if free < 15.0 { Look } else { Good }, format!("{free:.0} GiB free. Downloads go to {}", store.display()), "Another folder can be named on the Models page."));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{judge, State::*};
    #[test] fn knows_the_cards() {
        for (name, chip, want) in [("AMD Radeon RX 7900 XTX", "", Good), ("AMD Radeon RX 7600", "", Good), ("AMD Radeon RX 9070 XT", "", Good), ("AMD Radeon RX 9070", "", Look), ("AMD Radeon RX 6700 XT", "", Look), ("AMD Radeon RX 6500 XT", "", Bad),
            ("AMD Radeon RX 5700 XT", "", Bad), ("AMD Radeon RX 580", "", Bad), ("AMD Radeon PRO W7900", "", Good), ("AMD Radeon PRO W6800", "", Look), ("AMD Radeon PRO W6600", "gfx1032", Look), ("AMD Radeon AI PRO R9700", "", Look),
            ("AMD Radeon(TM) Graphics", "gfx1036", Look), ("AMD Radeon 780M", "", Look), ("AMD Radeon 780M Graphics", "", Look), ("an AMD card", "gfx1100", Good), ("an AMD card", "gfx906", Bad), ("an AMD card", "", Look)] {
            assert_eq!(judge(name, chip).0, want, "{name} {chip}");
        }
        assert!(judge("AMD Radeon RX 7900 XT", "").1.contains("has been run") && judge("AMD Radeon RX 7900 GRE", "").1.contains("nobody"));
    }
    #[test] fn looks_at_this_pc() {
        assert!(super::total_ram().unwrap() >= crate::win::free_ram().unwrap());
        let (free, total) = super::room(&std::env::temp_dir()).unwrap();
        assert!(free <= total && total > 1 << 30);
    }
}
