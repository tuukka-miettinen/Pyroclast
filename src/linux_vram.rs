/// Total dedicated VRAM in use on the busiest AMD adapter, in GiB.
pub fn vram_in_use() -> Option<f64> {
    std::fs::read_dir("/sys/class/drm").ok()?.filter_map(|e| e.ok()).filter_map(|e| {
        let name = e.file_name();
        let name = name.to_str()?;
        if !name.strip_prefix("card")?.chars().all(|c| c.is_ascii_digit()) { return None; }
        let dev = e.path().join("device");
        if std::fs::read_to_string(dev.join("vendor")).ok()?.trim() != "0x1002" { return None; }
        std::fs::read_to_string(dev.join("mem_info_vram_used")).ok()?.trim().parse::<u64>().ok()
    }).max().map(|bytes| bytes as f64 / (1u64 << 30) as f64)
}
