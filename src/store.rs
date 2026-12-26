// Where the experts are in RAM. With enough of it every expert has its place there, and VRAM holds copies of the busiest. With less,
// the experts in some VRAM slots (`Cache::lone`) have no copy in RAM: there are fewer places than experts, and who has which changes.
use crate::hip::{Ptr, Stream};
use crate::mem::{big_host, lock, ENGINE_PINS};
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicU8, Ordering::*};
use std::sync::Mutex;

const NONE: u32 = u32::MAX;
const COMING: u32 = 1 << 31; // with a place: the bytes are still on their way there from the SSD
/// Places more than experts that need one: for experts on their way out of VRAM, and for those the loader has read in part.
const SPARE: usize = 128;

/// How large the places for experts are, in VRAM and in RAM. Usually all are alike. If the layers of a model differ much, there are a few
/// classes, and an expert only goes where one of its class was: places of all classes follow each other in a pattern that repeats, so
/// that any stretch of memory has its share of each.
#[derive(Clone)]
pub struct Sizes { /// places of the largest size before the pattern begins
    lead: usize, /// (class, offset) of the places of the pattern
    unit: Vec<(u8, usize)>, /// bytes of the pattern
    bytes: usize, /// bytes of a place, by class
    size: Vec<usize> }
impl Sizes {
    pub fn one(slot: usize) -> Sizes { Sizes { lead: 0, unit: vec![(0, 0)], bytes: slot, size: vec![slot] } }
    /// For layers whose experts take so many bytes: the class of each layer, and the sizes. The pattern has one place for each layer.
    pub fn of(layers: &[usize]) -> (Vec<u8>, Sizes) {
        const FEW: usize = 4; // classes with fewer layers than this join the next larger one
        let page = |n: usize| n.next_multiple_of(4096);
        let mut all: Vec<usize> = layers.iter().map(|&n| page(n)).collect();
        all.sort();
        let (mut size, mut n) = (vec![], 0);
        for (i, &s) in all.iter().enumerate() { n += 1; if i + 1 == all.len() || n >= FEW && all[i + 1] != s { size.push(s); n = 0; } }
        let class: Vec<u8> = layers.iter().map(|&n| size.iter().position(|&s| s >= page(n)).unwrap() as u8).collect();
        let share: Vec<usize> = (0..size.len()).map(|c| class.iter().filter(|&&x| x as usize == c).count()).collect();
        let (mut unit, mut at, mut had) = (vec![], 0, vec![0; size.len()]);
        for i in 0..layers.len() {
            // the class that is furthest behind its share
            let c = (0..size.len()).filter(|&c| had[c] < share[c]).max_by_key(|&c| (share[c] * (i + 1)) as i64 - (had[c] * layers.len()) as i64).unwrap();
            had[c] += 1;
            unit.push((c as u8, at));
            at += size[c];
        }
        (class, Sizes { lead: 0, unit, bytes: at, size })
    }
    /// The same with `n` places before the pattern that have room for any expert. Places that are all alike need none.
    pub fn after(self, n: usize) -> Sizes { Sizes { lead: if self.classes() == 1 { 0 } else { n }, ..self } }
    /// Where place `s` begins.
    #[inline] pub fn at(&self, s: usize) -> usize {
        if s < self.lead { return s * self.large(); }
        let (s, n) = (s - self.lead, self.unit.len());
        self.lead * self.large() + s / n * self.bytes + self.unit[s % n].1
    }
    #[inline] pub fn class(&self, s: usize) -> u8 { if s < self.lead { self.size.len() as u8 - 1 } else { self.unit[(s - self.lead) % self.unit.len()].0 } }
    pub fn classes(&self) -> usize { self.size.len() }
    /// Bytes of a place: of this class, of the largest, and on average.
    pub fn of_class(&self, class: u8) -> usize { self.size[class as usize] }
    pub fn large(&self) -> usize { *self.size.last().unwrap() }
    pub fn mean(&self) -> usize { self.bytes / self.unit.len() }
    /// What the GPU's table has for place `s`: its number, or for sizes that came from `of`, where it begins, in pages.
    pub fn number(&self, s: usize) -> i32 { if self.unit.len() == 1 { s as i32 } else { (self.at(s) / 4096) as i32 } }
    /// Places in so many bytes.
    pub fn fit(&self, bytes: usize) -> usize {
        let Some(bytes) = bytes.checked_sub(self.lead * self.large()) else { return bytes / self.large() };
        let (n, rest) = (bytes / self.bytes, bytes % self.bytes);
        self.lead + n * self.unit.len() + (0..self.unit.len()).take_while(|&i| self.unit[i].1 + self.size[self.unit[i].0 as usize] <= rest).count()
    }
    /// Places that are page-locked together: whole patterns.
    pub fn group(&self) -> usize { if self.classes() == 1 { 64 } else { self.unit.len() } }
    pub fn whole(&self, n: usize) -> usize { n / self.group() * self.group() }
    /// Spare places of a class, and in all.
    pub fn spare_of(&self) -> usize { if self.classes() == 1 { SPARE } else { SPARE / 4 } }
    pub fn spare(&self) -> usize { self.classes() * self.spare_of() }
    /// Places of a class among the first `n` of the pattern.
    pub fn count(&self, class: u8, n: usize) -> usize {
        let of = |n: usize| self.unit[..n].iter().filter(|x| x.0 == class).count();
        n / self.unit.len() * of(self.unit.len()) + of(n % self.unit.len())
    }
    /// How many experts have to live in VRAM alone if RAM has `room` bytes for experts.
    pub fn alone(&self, all: usize, room: usize) -> usize {
        let n = self.fit(room);
        if n >= all { return 0; }
        let places = self.whole(n);
        // enough for every class
        let lacks = |a: usize| (0..self.classes() as u8).any(|c| self.count(c, a) + self.count(c, places) < self.count(c, all) + self.spare_of());
        (all - places..).find(|&a| !lacks(a)).unwrap()
    }
}
pub struct Store { /// some experts are in neither VRAM nor RAM, but only in the model file
    pub on_ssd: bool, /// in how many pieces one of them is read: when it is needed at once, and when many are
    pub pieces: [u8; 2], pins: Vec<AtomicU8>, base: *mut u8, pub sizes: Sizes, class: Vec<u8>, pub places: usize, pub locked: usize, place: Vec<AtomicU32>, free: Mutex<Vec<Vec<u32>>>, left: Vec<AtomicU8>, direct: Vec<Ptr>, sums: Vec<AtomicU64>, /// by block: bits of its experts that always stay in VRAM, as the processor has them, and how many bytes of each expert
    pub apart: Vec<(*mut u8, usize)> }
unsafe impl Send for Store {}
unsafe impl Sync for Store {}
impl Store {
    /// Before the experts are loaded.
    pub fn none() -> Store { Store { on_ssd: false, pieces: [0; 2], pins: vec![], base: std::ptr::null_mut(), sizes: Sizes::one(1), class: vec![], places: 0, locked: 0, place: vec![], free: Mutex::new(vec![vec![]]), left: vec![], direct: vec![], sums: vec![], apart: vec![] } }
    /// `direct`: for each expert the VRAM slot it is loaded into and lives in alone, or 0. `parts`: jobs that load one expert.
    /// The first places are page-locked, `group` at a time, as far as Windows allows it.
    /// `on_ssd`: not every expert will be loaded.
    pub fn new(slot: usize, places: usize, group: usize, parts: u8, direct: Vec<Ptr>, on_ssd: bool) -> Result<Store, String> {
        Store::sized(Sizes::one(slot), vec![], places, group, parts, direct, on_ssd)
    }
    /// The same for experts of several classes; `class`: that of each expert.
    pub fn sized(sizes: Sizes, class: Vec<u8>, places: usize, group: usize, parts: u8, direct: Vec<Ptr>, on_ssd: bool) -> Result<Store, String> {
        Self::sized_with(sizes, class, places, group, parts, direct, on_ssd, |_| {})
    }
    /// Let the model prepare its empty mapping before HIP registers it.
    pub fn sized_with(sizes: Sizes, class: Vec<u8>, places: usize, group: usize, parts: u8, direct: Vec<Ptr>, on_ssd: bool, prepare: impl FnOnce(&mut [u8])) -> Result<Store, String> {
        let all = direct.len();
        let full = places >= all;
        let places = if full { all } else { places };
        let bytes = sizes.at(places);
        let base = big_host(bytes)?;
        // The fresh, zero-filled mapping belongs exclusively to this thread
        // until prepare returns. No expert has been read or published yet.
        prepare(unsafe { std::slice::from_raw_parts_mut(base, bytes) });
        let locked = lock(base, places / group, sizes.at(group), ENGINE_PINS) * group;
        // the page-locked ones first
        let mut free: Vec<Vec<u32>> = vec![vec![]; sizes.classes()];
        for p in (0..places as u32).rev() { free[sizes.class(p as usize) as usize].push(p); }
        let place = (0..all).map(|e| AtomicU32::new(if full { free[class.get(e).map_or(0, |&c| c as usize)].pop().expect("as many places of each class as experts") } else { NONE })).collect();
        Ok(Store {
            on_ssd, pieces: [parts; 2], pins: (0..all).map(|_| AtomicU8::new(0)).collect(), base, sizes, class, places, locked, direct, place,
            free: Mutex::new(free),
            left: (0..all).map(|_| AtomicU8::new(parts)).collect(),
            sums: if std::env::var_os("PYROCLAST_SUMS").is_some() { (0..all).map(|_| AtomicU64::new(0)).collect() } else { vec![] },
            apart: vec![],
        })
    }
    #[inline] pub fn class(&self, e: usize) -> u8 { self.class.get(e).copied().unwrap_or(0) }
    fn addr(&self, place: u32) -> *mut u8 { debug_assert!((place as usize) < self.places); unsafe { self.base.add(self.sizes.at(place as usize)) } }
    /// An expert's copy in RAM; it must have one.
    #[inline] pub fn at(&self, e: usize) -> *const u8 { self.addr(self.place[e].load(Acquire)) }
    /// The same if it has one, for a look at bytes that may be replaced meanwhile.
    pub fn seat(&self, e: usize) -> Option<*const u8> { Some(self.place[e].load(Acquire)).filter(|&p| p < COMING).map(|p| self.addr(p) as *const u8) }
    pub fn has(&self, e: usize) -> bool { self.place[e].load(Acquire) < COMING }
    /// On its way from the SSD.
    pub fn coming(&self, e: usize) -> bool { (COMING..NONE).contains(&self.place[e].load(Acquire)) }
    /// The bytes of `e` will come from the SSD into this place: `load_to` leads there, and after the last part `has` says so.
    pub fn begin(&self, e: usize, place: u32, pieces: u8) { self.left[e].store(pieces, Release); self.place[e].store(place | COMING, Release); }
    /// Spare places of a class that are not free.
    pub fn short(&self, class: u8) -> usize { self.sizes.spare_of().saturating_sub(self.free.lock().unwrap()[class as usize].len()) }
    /// The numbers of the large pieces; they follow those of the small ones if there are both.
    pub fn few(&self) -> std::ops::Range<u8> { let [a, b] = self.pieces; if a == b { 0..a } else { a..a + b } }
    /// Free places of a class besides the spare ones.
    pub fn room(&self, class: u8) -> usize { self.free.lock().unwrap()[class as usize].len().saturating_sub(self.sizes.spare_of()) }
    /// Gives up the copy of `e` for its place. Nobody may be reading it.
    pub fn evict(&self, e: usize) -> u32 { let p = self.place[e].swap(NONE, AcqRel); debug_assert!(p < COMING); p }
    /// While pinned, the copy in RAM is about to be read by the GPU's copy queue.
    pub fn pin(&self, e: usize, on: bool) { self.pins[e].store(on as u8, Release); }
    pub fn pinned(&self, e: usize) -> bool { self.pins[e].load(Acquire) != 0 }
    /// Its place in page-locked RAM, if it has one.
    pub fn locked_place(&self, e: usize) -> Option<u32> { self.place.get(e).map(|p| p.load(Acquire)).filter(|&p| (p as usize) < self.locked) }
    /// The address of the page-locked RAM for the GPU, if all of it is one piece there.
    pub fn for_gpu(&self) -> Option<Ptr> {
        let at = |p: usize| crate::hip::device_ptr(self.addr(p as u32)).ok();
        let base = if self.locked > 0 { at(0)? } else { return None };
        (0..self.locked).all(|p| at(p) == Some(base + self.sizes.at(p) as Ptr)).then_some(base)
    }
    /// Whether the GPU can fetch it by itself.
    pub fn is_locked(&self, e: usize) -> bool { (self.place[e].load(Acquire) as usize) < self.locked }

    /// Where the loader writes expert `e`.
    pub fn load_to(&self, e: usize) -> *mut u8 {
        let mut p = self.place[e].load(Acquire);
        if p == NONE {
            let mut free = self.free.lock().unwrap();
            p = self.place[e].load(Acquire); // another part of it may have come first
            if p == NONE { p = free[self.class(e) as usize].pop().expect("no place in RAM for an expert"); self.place[e].store(p, Release); }
        }
        self.addr(p & !COMING)
    }
    /// One part of expert `e` is written. After the last one an expert that lives in VRAM alone goes there, through `stage`.
    pub fn loaded(&self, e: usize, size: usize, stage: *mut u8, s: &Stream) {
        if self.left[e].fetch_sub(1, AcqRel) != 1 { return; }
        if self.coming(e) {
            let p = self.place[e].load(Acquire) & !COMING;
            if let Some(x) = self.sums.get(e) {
                let (is, was) = (sum(unsafe { std::slice::from_raw_parts(self.addr(p), size) }), x.load(Acquire));
                assert!(was == 0 || was == is, "expert {e}: other bytes from the SSD than before");
                x.store(is, Release);
            }
            self.place[e].store(p, Release);
            return;
        }
        if let Some(x) = self.sums.get(e) { x.store(sum(unsafe { std::slice::from_raw_parts(self.at(e), size) }), Release); }
        if self.direct[e] == 0 { return; }
        unsafe { std::ptr::copy_nonoverlapping(self.at(e), stage, size) };
        s.copy_h2d(self.direct[e], stage, size);
        s.sync();
        self.release(e);
    }
    /// For tests, with PYROCLAST_SUMS set: whether these are the bytes the file had for expert `e`.
    pub fn right(&self, e: usize, bytes: &[u8]) -> bool { self.sums[e].load(Acquire) == sum(bytes) }
    pub fn summed(&self) -> bool { !self.sums.is_empty() }
    /// A free place, for an expert of this class that has to leave VRAM: its index, its address, and whether the GPU can write there by itself.
    pub fn take(&self, class: u8) -> Option<(u32, *mut u8, bool)> { self.free.lock().unwrap()[class as usize].pop().map(|p| (p, self.addr(p), (p as usize) < self.locked)) }
    /// A place that was taken and is not needed after all.
    pub fn give_back(&self, class: u8, p: u32) { let f = &mut self.free.lock().unwrap()[class as usize]; if (p as usize) < self.locked { f.push(p) } else { f.insert(0, p) } }
    /// The copy of expert `e` is in this place now.
    pub fn put(&self, e: usize, place: u32) { self.place[e].store(place, Release); }
    /// Expert `e` is in VRAM, and nobody reads its copy any more.
    pub fn release(&self, e: usize) {
        if self.coming(e) { return; }
        let p = self.place[e].swap(NONE, AcqRel);
        if p != NONE { let f = &mut self.free.lock().unwrap()[self.class(e) as usize]; if (p as usize) < self.locked { f.push(p) } else { f.insert(0, p) } }
    }
}
fn sum(b: &[u8]) -> u64 { b.chunks_exact(8).fold(0xCBF2_9CE4_8422_2325, |h, x| (h ^ u64::from_le_bytes(x.try_into().unwrap())).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)) }

#[cfg(test)]
mod tests {
    use super::*;
    fn store(all: usize, places: usize) -> Store {
        let mem = vec![0u8; all * 8].leak().as_mut_ptr();
        let full = places >= all;
        Store { on_ssd: false, pieces: [1; 2], pins: (0..all).map(|_| AtomicU8::new(0)).collect(), base: mem, sizes: Sizes::one(8), class: vec![], places, locked: 2, place: (0..all).map(|e| AtomicU32::new(if full { e as u32 } else { NONE })).collect(), free: Mutex::new(vec![if full { vec![] } else { (0..places as u32).rev().collect() }]), left: (0..all).map(|_| AtomicU8::new(1)).collect(), direct: vec![0; all], sums: vec![], apart: vec![] }
    }
    #[test]
    fn places_are_never_shared() {
        let s = store(6, 4);
        for e in 0..4 { unsafe { *(s.load_to(e) as *mut u64) = 100 + e as u64 }; }
        assert!(s.take(0).is_none() && s.is_locked(0) && !s.is_locked(3));
        s.release(1); // expert 1 is alone in VRAM now
        assert!(!s.has(1));
        let (p, to, locked) = s.take(0).unwrap();
        assert!(locked && s.take(0).is_none());
        unsafe { *(to as *mut u64) = 104 };
        s.put(4, p);
        for e in [0, 2, 3, 4] { assert_eq!(unsafe { *(s.at(e) as *const u64) }, 100 + e as u64); }
        s.release(4); s.release(4); // the second time changes nothing
        assert!(s.take(0).is_some() && s.take(0).is_none());
    }
    #[test]
    fn an_expert_from_the_ssd_counts_only_when_it_is_whole() {
        let s = store(6, 4);
        for e in 0..4 { s.load_to(e); }
        assert!(!s.has(5) && !s.coming(5));
        let p = s.evict(2);
        s.begin(5, p, 2);
        assert!(!s.has(2) && !s.has(5) && s.coming(5) && s.locked_place(5).is_none() && !s.is_locked(5));
        unsafe { *(s.load_to(5) as *mut u64) = 7 };
        let none = Stream::nowhere();
        s.loaded(5, 8, std::ptr::null_mut(), &none);
        assert!(!s.has(5));
        s.loaded(5, 8, std::ptr::null_mut(), &none);
        assert!(s.has(5) && !s.coming(5) && unsafe { *(s.at(5) as *const u64) } == 7);
        s.release(5);
        assert!(s.take(0).is_some() && s.take(0).is_none());
    }
    #[test]
    fn enough_ram_means_nobody_is_alone() {
        let s = Sizes::one(10);
        assert_eq!(s.alone(1000, 10_000), 0);
        assert_eq!(s.alone(1000, 9_990), 1000 - 960 + SPARE);
        assert_eq!(s.alone(1000, 6_450), 360 + SPARE);
        for n in [0, 9, 10, 6_459] { assert_eq!((s.fit(n), s.at(n)), (n / 10, n * 10)); }
    }
    #[test]
    fn classes_have_their_share_everywhere() {
        // DeepSeek V4.1 Flash's layers, in KiB
        let layers: Vec<usize> = [(13, 8008), (10, 7557), (5, 9267), (4, 9990), (3, 8910), (3, 8370), (1, 9630), (1, 9180)].iter().flat_map(|&(n, k)| vec![k * 1024; n]).collect();
        let (class, s) = Sizes::of(&layers);
        assert_eq!((s.classes(), s.unit.len(), s.group(), s.spare()), (5, 40, 40, 160));
        assert_eq!((s.mean(), s.large()), (s.bytes / 40, 9992 << 10));
        for (l, &c) in layers.iter().zip(&class) { assert!(s.size[c as usize] >= *l && s.size[c as usize] - l < 700 << 10); }
        let count = |c: u8, n: usize| (0..n).filter(|&i| s.class(i) == c).count();
        for c in 0..5u8 {
            let of = class.iter().filter(|&&x| x == c).count();
            assert_eq!((count(c, 40), s.count(c, 40), s.count(c, 95)), (of, of, count(c, 95)));
            for n in 1..200 { assert!((count(c, n) as f64 - n as f64 * of as f64 / 40.0).abs() < 1.6, "class {c}, {n} places"); }
        }
        // places follow each other without gaps, begin at pages, and `fit` counts those that are whole
        for i in 0..200 { assert!(s.at(i) % 4096 == 0 && s.at(i + 1) - s.at(i) == s.size[s.class(i) as usize] && s.fit(s.at(i)) == i && s.fit(s.at(i + 1) - 1) == i); }
        assert_eq!(s.alone(40 * 384, s.at(40 * 384)), 0);
        let a = s.alone(40 * 384, s.at(40 * 300) + 5);
        let enough = |a: usize| (0..5).all(|c| s.count(c, a) + s.count(c, 40 * 300) >= s.count(c, 40 * 384) + 32);
        assert!(enough(a) && !enough(a - 1), "{a}");
        // with room for any expert at the beginning
        let l = s.clone().after(24);
        assert_eq!((l.at(24), l.class(23), l.class(24), l.fit(l.at(24) - 1), l.fit(l.at(70))), (24 * l.large(), 4, s.class(0), 23, 70));
        assert_eq!((l.at(70) - l.at(24), l.number(70), Sizes::one(7).after(24).at(3), Sizes::one(7).number(3)), (s.at(46), (l.at(70) / 4096) as i32, 21, 3));    }
}
