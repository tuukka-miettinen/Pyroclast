// Experts that fit into neither VRAM nor RAM stay in the model file on the SSD. This brings them into RAM when one is needed, with the
// loader's own code, so the bytes are the same. The file is only ever read.
use crate::gguf::{Aligned, Gguf};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};

pub const THREADS: usize = 8;
/// Longest wait for the drive while the GPU waits too. Windows restarts the graphics driver after two seconds.
pub const PATIENCE: std::time::Duration = std::time::Duration::from_millis(1200);

/// Parts of experts to read: (expert, part).
#[derive(Default)]
pub struct Fetch { queue: Mutex<VecDeque<(u32, u8)>>, wake: Condvar, pub bad: AtomicBool, pub count: AtomicU64 }
impl Fetch {
    /// `first`: before everything else that waits.
    pub fn ask(&self, e: usize, parts: std::ops::Range<u8>, first: bool) {
        let mut q = self.queue.lock().unwrap();
        for p in parts { if first { q.push_front((e as u32, p)) } else { q.push_back((e as u32, p)) } }
        drop(q);
        self.count.fetch_add(1, Relaxed);
        self.wake.notify_all();
    }
    fn next(&self) -> (u32, u8) {
        let mut q = self.queue.lock().unwrap();
        loop { if let Some(x) = q.pop_front() { return x; } q = self.wake.wait(q).unwrap(); }
    }
    /// `read` loads one part of one expert.
    pub fn start(self: &Arc<Self>, g: &Gguf, read: Arc<dyn Fn(&Gguf, usize, usize, &mut Aligned) -> Result<(), String> + Send + Sync>) -> Result<(), String> {
        for i in 0..THREADS {
            let (me, g, read) = (self.clone(), g.twin()?, read.clone());
            std::thread::Builder::new().name(format!("experts from the SSD {i}")).spawn(move || {
                let mut buf = Aligned::new();
                loop {
                    let (e, p) = me.next();
                    let mut tries = 0;
                    while let Err(x) = read(&g, e as usize, p as usize, &mut buf) {
                        tries += 1;
                        if tries == 4 { eprintln!("  expert {e} from the SSD: {x}"); me.bad.store(true, Release); break; }
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                }
            }).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}
