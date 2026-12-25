//! Optional Linux temperature feedback for the single-card MoE engines.
//! Only reads hwmon. The driver remains responsible for fans, clocks and protection.
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

pub struct Pacer {
    sensor: PathBuf,
    target: f64,
    last: Instant,
    bias: f64,
    missing: bool,
}

fn sensor(dir: &Path) -> Option<PathBuf> {
    let hw = std::fs::read_dir(dir).ok()?.flatten().map(|x| x.path())
        .find(|p| std::fs::read_to_string(p.join("name")).is_ok_and(|s| s.trim() == "amdgpu"))?;
    (1..=3).find(|i| std::fs::read_to_string(hw.join(format!("temp{i}_label")))
        .is_ok_and(|s| s.trim() == "junction")).map(|i| hw.join(format!("temp{i}_input")))
}

fn read(path: &Path) -> Option<f64> {
    let t: i32 = std::fs::read_to_string(path).ok()?.trim().parse().ok()?;
    (1..=150_000).contains(&t).then_some(t as f64 / 1000.0)
}

fn target(value: &str) -> Result<f64, String> {
    value.parse::<u8>().ok().filter(|v| (70..=90).contains(v)).map(f64::from)
        .ok_or_else(|| "PYROCLAST_HOTSPOT_C must be an integer from 70 to 90".into())
}

// Fraction of the next interval spent idle. A short proportional response catches
// a burst, a bounded integral term accounts for a heat sink warming up over time.
fn control(bias: &mut f64, error: f64, seconds: f64) -> f64 {
    if seconds > 0.5 { *bias = 0.0; }
    *bias = (*bias + error * seconds.min(0.1) * 0.055).clamp(0.0, 0.30);
    (*bias + 0.026 * (error + 1.0)).clamp(0.0, 0.50)
}

// On sustained, large attention scans, even equal work and idle time
// can still heat the card. Allow up to three idle intervals per one
// of work. Keep the extra response local to the current reading.
fn long_control(bias: &mut f64, error: f64, seconds: f64) -> f64 {
    control(bias, error, seconds) + (0.035 * error).clamp(0.0, 0.25)
}

impl Pacer {
    pub fn from_env(pci: &str) -> Result<Option<Self>, String> {
        let Some(value) = std::env::var_os("PYROCLAST_HOTSPOT_C") else { return Ok(None) };
        let target = target(&value.to_string_lossy())?;
        let dir = Path::new("/sys/bus/pci/devices").join(pci).join("hwmon");
        let sensor = sensor(&dir).filter(|p| read(p).is_some())
            .ok_or_else(|| format!("no readable amdgpu junction sensor for GPU {pci}"))?;
        eprintln!("  hotspot pacing: {target} C using {}", sensor.display());
        Ok(Some(Self { sensor, target, last: Instant::now(), bias: 0.0, missing: false }))
    }

    /// Check only at layer or pass boundaries. Synchronize before sleeping so the
    /// queue cannot hide the pause. Never charge idle time to the next request.
    pub fn tick(&mut self, stream: crate::hip::Stream) {
        self.tick_at_most(stream, self.target);
    }

    /// Allow a graph to request a cooler interval without raising the
    /// configured target or carrying a new setting into the next request.
    pub fn tick_at_most(&mut self, stream: crate::hip::Stream, ceiling: f64) {
        self.pace(stream, ceiling, false);
    }

    /// Bounds the queue at a safe point in a long scan. Sample after
    /// the work completes so a wake-up sees the current temperature.
    pub fn tick_scan(&mut self, stream: crate::hip::Stream) {
        stream.sync();
        self.pace(stream, 70.0, true);
    }

    fn pace(&mut self, stream: crate::hip::Stream, ceiling: f64, scan: bool) {
        let elapsed = self.last.elapsed().as_secs_f64();
        let period = if scan { 0.008 } else { 0.020 };
        if elapsed < period { return; }
        let t = read(&self.sensor);
        if self.missing != t.is_none() {
            self.missing = t.is_none();
            if self.missing { eprintln!("  junction sensor unavailable, pacing conservatively"); }
            else { eprintln!("  junction sensor recovered"); }
        }
        let fraction = match t {
            None if scan => 0.75,
            None => 0.35,
            Some(c) if scan => long_control(&mut self.bias, c - self.target.min(ceiling), elapsed),
            Some(c) if c >= 92.0 => 0.60,
            Some(c) => control(&mut self.bias, c - self.target.min(ceiling), elapsed),
        };
        if fraction > 0.0 && elapsed < 0.5 {
            if !scan { stream.sync(); }
            let work = self.last.elapsed().as_secs_f64().min(0.100);
            std::thread::sleep(Duration::from_secs_f64(work * fraction / (1.0 - fraction)));
        }
        self.last = Instant::now();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_and_releases_when_cool() {
        let mut b = 0.0;
        assert_eq!(control(&mut b, -5.0, 0.05), 0.0);
        let first = control(&mut b, 3.0, 0.05);
        assert!(first > 0.0);
        assert!(control(&mut b, 3.0, 0.05) > first);
        for _ in 0..100 { assert!(control(&mut b, 17.0, 0.05) <= 0.50); }
        assert_eq!(control(&mut b, -5.0, 2.0), 0.0);
        assert_eq!(b, 0.0);
    }
    #[test]
    fn scan_pacing_has_headroom_and_returns_to_the_normal_limit() {
        let mut b = 0.0;
        assert_eq!(long_control(&mut b, -5.0, 0.01), 0.0);
        for _ in 0..100 { assert!(long_control(&mut b, 15.0, 0.01) <= 0.75); }
        assert_eq!(long_control(&mut b, 15.0, 0.01), 0.75);
        assert_eq!(control(&mut b, 15.0, 0.01), 0.50);
        assert_eq!(long_control(&mut b, -5.0, 1.0), 0.0);
        assert_eq!(b, 0.0);
    }
    #[test]
    fn settings_and_sensor() {
        assert!(target("91").is_err() && target("NaN").is_err() && target("69").is_err());
        assert_eq!(target("82"), Ok(82.0));
        let root = std::env::temp_dir().join(format!("pyroclast-hwmon-{}", std::process::id()));
        let hw = root.join("hwmon7");
        std::fs::create_dir_all(&hw).unwrap();
        std::fs::write(hw.join("name"), "amdgpu\n").unwrap();
        std::fs::write(hw.join("temp1_label"), "edge\n").unwrap();
        assert_eq!(sensor(&root), None);
        std::fs::write(hw.join("temp3_label"), "junction\n").unwrap();
        let path = sensor(&root).unwrap();
        assert_eq!(path, hw.join("temp3_input"));
        for bad in ["bad", "0", "-1000", "999999"] {
            std::fs::write(&path, bad).unwrap();
            assert_eq!(read(&path), None);
        }
        std::fs::write(&path, "81500\n").unwrap();
        assert_eq!(read(&path), Some(81.5));
        std::fs::remove_dir_all(root).unwrap();
    }
}
