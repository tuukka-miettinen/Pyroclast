// The whole engine owns one fixed pool of host buffers. A fork shares
// immutable checkpoints with its parent. Only the last owner can put a
// buffer back on the free list. All copies finish before publication.
#[derive(Clone)]
struct Checkpoint {
    pos: usize,
    base: bool,
    image: Arc<CheckpointImage>,
}

struct CheckpointImage {
    addr: usize,
    parked: Mutex<Weak<Vec<u8>>>,
}

impl Checkpoint {
    fn new(pos: usize, base: bool, buf: *mut u8) -> Self {
        Self { pos, base, image: Arc::new(CheckpointImage {
            addr: buf as usize, parked: Mutex::new(Weak::new()),
        }) }
    }

    fn buf(&self) -> *mut u8 { self.image.addr as *mut u8 }

    fn parked(&self) -> Arc<Vec<u8>> {
        let mut saved = self.image.parked.lock().unwrap();
        if let Some(copy) = saved.upgrade() { return copy; }
        let copy = Arc::new(unsafe { std::slice::from_raw_parts(self.buf(), STATE) }.to_vec());
        *saved = Arc::downgrade(&copy);
        copy
    }

    fn release(self, spare: &mut Vec<*mut u8>) {
        if let Ok(image) = Arc::try_unwrap(self.image) { spare.push(image.addr as *mut u8); }
    }
}

// Evict an interior point with a small gap first. Protect shared branch
// points and each other slot's newest state. A buffer may have different
// neighbors in every sequence, so consider all owners before picking it.
fn victim<'a>(lists: impl Iterator<Item = (bool, &'a [Checkpoint])>) -> Option<usize> {
    let mut scores = Vec::<(usize, u8, usize)>::new();
    for (current, marks) in lists {
        for (i, m) in marks.iter().enumerate() {
            let recent = i + 1 == marks.len();
            let class = if recent && !current { 3 }
                else if m.base || Arc::strong_count(&m.image) > 1 { 2 }
                else if recent { 1 } else { 0 };
            let next = marks.get(i+1).map_or(m.pos, |p| p.pos);
            let gap = next - if i == 0 { 0 } else { marks[i-1].pos };
            if let Some(x) = scores.iter_mut().find(|x| x.0 == m.image.addr) {
                x.1 = x.1.max(class);
                x.2 += gap;
            } else {
                scores.push((m.image.addr, class, gap));
            }
        }
    }
    scores.into_iter().min_by_key(|x| (x.1, x.2)).map(|x| x.0)
}

impl Engine {
    fn trim_marks(&mut self, keep: usize) {
        while self.marks.last().is_some_and(|m| m.pos > keep) {
            self.marks.pop().unwrap().release(&mut self.spare);
        }
    }

    fn evict_mark(&mut self) {
        let peers = self.peers.iter().flatten().map(|p| (false, p.marks.as_slice()));
        let lists = std::iter::once((true, self.marks.as_slice())).chain(peers);
        let Some(addr) = victim(lists) else { return };
        let peers = self.peers.iter_mut().flatten().map(|p| &mut p.marks);
        for marks in std::iter::once(&mut self.marks).chain(peers) {
            if let Some(i) = marks.iter().position(|m| m.image.addr == addr) {
                marks.remove(i).release(&mut self.spare);
            }
        }
        debug_assert_eq!(self.spare.len(), 1);
    }
}

#[test]
fn shared_checkpoint_returns_once() {
    // No DMA in this test. Only identity and ownership matter.
    let mut spare = vec![];
    let root = Checkpoint::new(512, true, 1 as *mut u8);
    let sibling = root.clone();
    root.release(&mut spare);
    assert!(spare.is_empty());
    sibling.release(&mut spare);
    assert_eq!(spare, [1 as *mut u8]);
}

#[test]
fn checkpoint_victim_considers_all_branches() {
    let root = Checkpoint::new(2000, true, 1 as *mut u8);
    let a = [root.clone(), Checkpoint::new(3000, false, 2 as *mut u8), Checkpoint::new(4000, false, 3 as *mut u8)];
    let b = [root, Checkpoint::new(2064, false, 4 as *mut u8)];
    assert_eq!(victim([(true, a.as_slice()), (false, b.as_slice())].into_iter()), Some(2));
    assert_eq!(victim([(true, &a[..1]), (false, b.as_slice())].into_iter()), Some(1));
    assert!(victim(std::iter::empty()).is_none());
}
