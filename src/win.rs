// VRAM held by other programs, the same total the Windows counter Task Manager shows. HIP's own numbers leave it out.
// On Linux amdgpu exposes it per card in sysfs; there the busiest adapter stands in for the Windows adapter name.

#[cfg(windows)]
mod imp {
    type H = *mut u8;
    #[link(name = "pdh")]
    extern "system" {
        fn PdhOpenQueryW(src: *const u16, user: usize, q: *mut H) -> u32;
        fn PdhAddEnglishCounterW(q: H, path: *const u16, user: usize, c: *mut H) -> u32;
        fn PdhCollectQueryData(q: H) -> u32;
        fn PdhGetFormattedCounterArrayW(c: H, fmt: u32, size: *mut u32, n: *mut u32, items: *mut Item) -> u32;
        fn PdhCloseQuery(q: H) -> u32;
    }
    #[link(name = "kernel32")]
    extern "system" { fn GetLocalTime(t: *mut [u16; 8]); }
    /// Year, month and day here.
    pub fn today() -> (u32, u32, u32) { let mut t = [0u16; 8]; unsafe { GetLocalTime(&mut t); } (t[0] as u32, t[1] as u32, t[3] as u32) }
    #[repr(C)]
    struct Status { len: u32, load: u32, total: u64, free: u64, rest: [u64; 5] }
    #[link(name = "kernel32")]
    extern "system" { fn GlobalMemoryStatusEx(s: *mut Status) -> i32; }
    /// Bytes of RAM that programs can still get without anything being moved to disk.
    pub fn free_ram() -> Option<usize> {
        let mut s = Status { len: std::mem::size_of::<Status>() as u32, load: 0, total: 0, free: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut s) } != 0 { Some(s.free as usize) } else { None }
    }
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Item { name: *mut u16, status: u32, value: i64 }

    /// GiB of dedicated GPU memory in use, for every adapter Windows knows, with the counter's name for it. Empty if there is no counter.
    pub fn vram_in_use() -> Vec<(String, f64)> {
        let w: Vec<u16> = "\\GPU Adapter Memory(*)\\Dedicated Usage\0".encode_utf16().collect();
        unsafe {
            let (mut q, mut c) = (std::ptr::null_mut(), std::ptr::null_mut());
            if PdhOpenQueryW(std::ptr::null(), 0, &mut q) != 0 { return vec![]; }
            let mut all = vec![];
            if PdhAddEnglishCounterW(q, w.as_ptr(), 0, &mut c) == 0 && PdhCollectQueryData(q) == 0 {
                let (mut size, mut n) = (0u32, 0u32);
                PdhGetFormattedCounterArrayW(c, 0x400, &mut size, &mut n, std::ptr::null_mut()); // 0x400 = 64-bit integers
                let mut buf = vec![0u64; size as usize / 8 + 1];
                if size > 0 && PdhGetFormattedCounterArrayW(c, 0x400, &mut size, &mut n, buf.as_mut_ptr() as *mut Item) == 0 {
                    let it = std::slice::from_raw_parts(buf.as_ptr() as *const Item, n as usize);
                    let text = |p: *const u16| { let n = (0..200).take_while(|&i| *p.add(i) != 0).count(); String::from_utf16_lossy(std::slice::from_raw_parts(p, n)).to_lowercase() };
                    all = it.iter().filter(|i| i.status <= 1).map(|i| (text(i.name), i.value as f64 / (1u64 << 30) as f64)).collect();
                }
            }
            PdhCloseQuery(q);
            all
        }
    }
}

#[cfg(not(windows))]
mod imp {
    extern "C" { fn time(t: *mut i64) -> i64; fn localtime_r(t: *const i64, to: *mut [i32; 16]) -> *mut u8; }
    /// Year, month and day here.
    pub fn today() -> (u32, u32, u32) { let mut t = [0i32; 16]; unsafe { let now = time(std::ptr::null_mut()); localtime_r(&now, &mut t); } (t[5] as u32 + 1900, t[4] as u32 + 1, t[3] as u32) }
    /// Bytes of RAM that programs can still get without anything being moved to disk.
    pub fn free_ram() -> Option<usize> {
        let s = std::fs::read_to_string("/proc/meminfo").ok()?;
        s.lines().find_map(|l| l.strip_prefix("MemAvailable:"))?.trim().trim_end_matches(" kB").parse::<usize>().ok().map(|k| k * 1024)
    }
    /// GiB of VRAM in use on every AMD DRM card, identified by PCI address when available.
    pub fn vram_in_use() -> Vec<(String, f64)> {
        let mut all = vec![];
        let Ok(dir) = std::fs::read_dir("/sys/class/drm") else { return all };
        for e in dir.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("card") || name.contains('-') { continue; }
            let device = e.path().join("device");
            if std::fs::read_to_string(device.join("vendor")).ok().is_none_or(|s| s.trim() != "0x1002") { continue; }
            // the card's PCI address, so that of_card finds the one in use among several
            let name = std::fs::canonicalize(&device).ok().and_then(|d| d.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| name.into_owned());
            let p = device.join("mem_info_vram_used");
            if let Ok(v) = std::fs::read_to_string(&p).and_then(|s| s.trim().parse::<u64>().map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))) {
                all.push((name, v as f64 / (1u64 << 30) as f64));
            }
        }
        all
    }
}

pub use imp::{free_ram, vram_in_use, today};

/// The entry of one card. Windows names adapters like "luid_0x00000000_0x0000d2b1_phys_0". If none fits, the busiest one.
/// Linux has no adapter LUIDs in sysfs; there the entries are named by PCI address.
pub fn of_card(all: &[(String, f64)], luid: u64, pci: &str) -> Option<f64> {
    if let Some(x) = all.iter().find(|x| x.0 == pci) { return Some(x.1); }
    let name = format!("luid_0x{:08x}_0x{:08x}", luid >> 32, luid as u32);
    let max = |v: &mut dyn Iterator<Item = f64>| v.fold(None, |a: Option<f64>, b| Some(a.map_or(b, |a| a.max(b))));
    max(&mut all.iter().filter(|x| x.0.starts_with(&name)).map(|x| x.1)).or_else(|| max(&mut all.iter().map(|x| x.1)))
}

#[cfg(test)]
mod tests {
    #[test] fn finds_the_card() {
        let all = vec![("luid_0x00000000_0x0000d2b1_phys_0".to_string(), 1.5), ("luid_0x00000001_0x0000d2b1_phys_0".to_string(), 3.0)];
        assert_eq!(super::of_card(&all, 0xd2b1, ""), Some(1.5));
        assert_eq!(super::of_card(&all, 0x1_0000_d2b1, ""), Some(3.0));
        assert_eq!(super::of_card(&all, 7, ""), Some(3.0));
        let two = vec![("0000:03:00.0".to_string(), 23.0), ("0000:07:00.0".to_string(), 0.5)];
        assert_eq!(super::of_card(&two, 0, "0000:07:00.0"), Some(0.5));
        assert_eq!(super::of_card(&[], 7, ""), None);
    }
}
