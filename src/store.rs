// Where the experts are in RAM. With enough of it every expert has its place there, and VRAM holds copies of the busiest. With less,
// the experts in some VRAM slots (`Cache::lone`) have no copy in RAM: there are fewer places than experts, and who has which changes.
use crate::hip::{Ptr, Stream};
use crate::mem::{big_host, lock, ENGINE_PINS};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::*};
use std::sync::Mutex;

const NONE: u32 = u32::MAX;
/// Places more than experts that need one: for experts on their way out of VRAM, and for those the loader has read in part.
pub const SPARE: usize = 128;

pub struct Store { base: *mut u8, slot: usize, pub places: usize, pub locked: usize, place: Vec<AtomicU32>, free: Mutex<Vec<u32>>, left: Vec<AtomicU8>, direct: Vec<Ptr>, sums: Vec<AtomicU64> }
unsafe impl Send for Store {}
unsafe impl Sync for Store {}
impl Store {
    /// Before the experts are loaded.
    pub fn none() -> Store { Store { base: std::ptr::null_mut(), slot: 0, places: 0, locked: 0, place: vec![], free: Mutex::new(vec![]), left: vec![], direct: vec![], sums: vec![] } }
    /// `direct`: for each expert the VRAM slot it is loaded into and lives in alone, or 0. `parts`: jobs that load one expert.
    /// The first places are page-locked, `group` at a time, as far as Windows allows it.
    pub fn new(slot: usize, places: usize, group: usize, parts: u8, direct: Vec<Ptr>) -> Result<Store, String> {
        let all = direct.len();
        let full = places >= all;
        let places = if full { all } else { places };
        let base = big_host(places * slot)?;
        let locked = lock(base, places / group, group * slot, ENGINE_PINS) * group;
        Ok(Store {
            base, slot, places, locked, direct,
            place: (0..all).map(|e| AtomicU32::new(if full { e as u32 } else { NONE })).collect(),
            free: Mutex::new(if full { vec![] } else { (0..places as u32).rev().collect() }), // the page-locked ones first
            left: (0..all).map(|_| AtomicU8::new(parts)).collect(),
            sums: if std::env::var_os("PYROCLAST_SUMS").is_some() { (0..all).map(|_| AtomicU64::new(0)).collect() } else { vec![] },
        })
    }
    fn addr(&self, place: u32) -> *mut u8 { debug_assert!((place as usize) < self.places); unsafe { self.base.add(place as usize * self.slot) } }
    /// An expert's copy in RAM; it must have one.
    #[inline] pub fn at(&self, e: usize) -> *const u8 { self.addr(self.place[e].load(Acquire)) }
    pub fn has(&self, e: usize) -> bool { self.place[e].load(Acquire) != NONE }
    /// Its place in page-locked RAM, if it has one.
    pub fn locked_place(&self, e: usize) -> Option<u32> { self.place.get(e).map(|p| p.load(Acquire)).filter(|&p| (p as usize) < self.locked) }
    /// The address of the page-locked RAM for the GPU, if all of it is one piece there.
    pub fn for_gpu(&self) -> Option<Ptr> {
        let at = |p: usize| crate::hip::device_ptr(self.addr(p as u32)).ok();
        let base = if self.locked > 0 { at(0)? } else { return None };
        (0..self.locked).all(|p| at(p) == Some(base + (p * self.slot) as Ptr)).then_some(base)
    }
    /// Whether the GPU can fetch it by itself.
    pub fn is_locked(&self, e: usize) -> bool { (self.place[e].load(Acquire) as usize) < self.locked }

    /// Where the loader writes expert `e`.
    pub fn load_to(&self, e: usize) -> *mut u8 {
        let mut p = self.place[e].load(Acquire);
        if p == NONE {
            let mut free = self.free.lock().unwrap();
            p = self.place[e].load(Acquire); // another part of it may have come first
            if p == NONE { p = free.pop().expect("no place in RAM for an expert"); self.place[e].store(p, Release); }
        }
        self.addr(p)
    }
    /// One part of expert `e` is written. After the last one an expert that lives in VRAM alone goes there, through `stage`.
    pub fn loaded(&self, e: usize, size: usize, stage: *mut u8, s: &Stream) {
        if self.left[e].fetch_sub(1, AcqRel) != 1 { return; }
        if let Some(x) = self.sums.get(e) { x.store(sum(unsafe { std::slice::from_raw_parts(self.at(e), size) }), Release); }
        if self.direct[e] == 0 { return; }
        unsafe { std::ptr::copy_nonoverlapping(self.at(e), stage, self.slot) };
        s.copy_h2d(self.direct[e], stage, self.slot);
        s.sync();
        self.release(e);
    }
    /// For tests, with PYROCLAST_SUMS set: whether these are the bytes the file had for expert `e`.
    pub fn right(&self, e: usize, bytes: &[u8]) -> bool { self.sums[e].load(Acquire) == sum(bytes) }
    pub fn summed(&self) -> bool { !self.sums.is_empty() }
    /// A free place, for an expert that has to leave VRAM: its index, its address, and whether the GPU can write there by itself.
    pub fn take(&self) -> Option<(u32, *mut u8, bool)> { self.free.lock().unwrap().pop().map(|p| (p, self.addr(p), (p as usize) < self.locked)) }
    /// The copy of expert `e` is in this place now.
    pub fn put(&self, e: usize, place: u32) { self.place[e].store(place, Release); }
    /// Expert `e` is in VRAM, and nobody reads its copy any more.
    pub fn release(&self, e: usize) {
        let p = self.place[e].swap(NONE, AcqRel);
        if p != NONE { let mut f = self.free.lock().unwrap(); if (p as usize) < self.locked { f.push(p) } else { f.insert(0, p) } }
    }
}
fn sum(b: &[u8]) -> u64 { b.chunks_exact(8).fold(0xCBF2_9CE4_8422_2325, |h, x| (h ^ u64::from_le_bytes(x.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)) }
/// How many experts have to live in VRAM alone if RAM has `room` bytes for experts.
pub fn alone(all: usize, slot: usize, room: usize) -> usize { if all * slot <= room { 0 } else { all + SPARE - (room / slot).min(all) / 64 * 64 } }

#[cfg(test)]
mod tests {
    use super::*;
    fn store(all: usize, places: usize) -> Store {
        let mem = vec![0u8; all * 8].leak().as_mut_ptr();
        let full = places >= all;
        Store { base: mem, slot: 8, places, locked: 2, place: (0..all).map(|e| AtomicU32::new(if full { e as u32 } else { NONE })).collect(), free: Mutex::new(if full { vec![] } else { (0..places as u32).rev().collect() }), left: (0..all).map(|_| AtomicU8::new(1)).collect(), direct: vec![0; all], sums: vec![] }
    }
    #[test]
    fn places_are_never_shared() {
        let s = store(6, 4);
        for e in 0..4 { unsafe { *(s.load_to(e) as *mut u64) = 100 + e as u64 }; }
        assert!(s.take().is_none() && s.is_locked(0) && !s.is_locked(3));
        s.release(1); // expert 1 is alone in VRAM now
        assert!(!s.has(1));
        let (p, to, locked) = s.take().unwrap();
        assert!(locked && s.take().is_none());
        unsafe { *(to as *mut u64) = 104 };
        s.put(4, p);
        for e in [0, 2, 3, 4] { assert_eq!(unsafe { *(s.at(e) as *const u64) }, 100 + e as u64); }
        s.release(4); s.release(4); // the second time changes nothing
        assert!(s.take().is_some() && s.take().is_none());
    }
    #[test]
    fn enough_ram_means_nobody_is_alone() {
        assert_eq!(alone(1000, 10, 10_000), 0);
        assert_eq!(alone(1000, 10, 9_990), 1000 - 960 + SPARE);
        assert_eq!(alone(1000, 10, 6_450), 360 + SPARE);
    }
}
