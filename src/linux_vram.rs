/// Total dedicated VRAM in use on the busiest AMD adapter, in GiB.
pub fn vram_in_use() -> Vec<(String, f64)> {
    std::fs::read_dir("/sys/class/drm").into_iter().flatten().filter_map(|e| e.ok()).filter_map(|e| {
        let name = e.file_name();
        let name = name.to_str()?;
        if !name.strip_prefix("card")?.chars().all(|c| c.is_ascii_digit()) { return None; }
        let dev = e.path().join("device");
        if std::fs::read_to_string(dev.join("vendor")).ok()?.trim() != "0x1002" { return None; }
        Some((name.to_owned(), std::fs::read_to_string(dev.join("mem_info_vram_used")).ok()?.trim().parse::<u64>().ok()? as f64 / (1u64 << 30) as f64))
    }).collect()
}

pub fn of_card(all: &[(String, f64)], _luid: u64) -> Option<f64> { all.iter().map(|x| x.1).max_by(f64::total_cmp) }
