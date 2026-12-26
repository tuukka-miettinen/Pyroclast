// The last arena address is the top of physical page zero. Higher page
// numbers grow toward expert storage. The reverse map keeps live pages
// contiguous when a slot is shortened, independent of the order of growth.
use std::sync::Weak;
struct Page {
    logical: usize,
    owners: u8,
    // Identity of this full page in RAM, if a parked conversation
    // still owns its immutable snapshot. Never keeps an eviction alive.
    saved: Weak<Vec<u8>>,
}
struct Pages {
    map: [Vec<usize>; MAX_SLOTS],
    live: Vec<Page>,
    table: Ptr,
    stride: usize,
}

impl Pages {
    fn new(table: Ptr, stride: usize) -> Self {
        let mut pages = Self { map: Default::default(), live: vec![], table, stride };
        pages.append(0);
        pages
    }

    fn append(&mut self, slot: usize) {
        let list = &mut self.map[slot];
        self.live.push(Page { logical: list.len(), owners: 1 << slot, saved: Weak::new() });
        list.push(self.live.len()-1);
    }
    fn shared(&self, slot: usize, logical: usize) -> bool {
        self.map[slot].get(logical).is_some_and(|&j| self.live[j].owners != 1 << slot)
    }
    fn trim(&mut self, slot: usize, keep: usize, moves: &mut Vec<(usize, usize)>) {
        while self.map[slot].len() > keep {
            let j = self.map[slot].pop().unwrap();
            self.live[j].owners &= !(1 << slot);
            if self.live[j].owners != 0 { continue; }
            self.live.swap_remove(j);
            if j < self.live.len() {
                let p = &self.live[j];
                for (s, map) in self.map.iter_mut().enumerate() {
                    if p.owners & (1 << s) != 0 { map[p.logical] = j; }
                }
                moves.push((self.live.len(), j));
            }
        }
    }

    // After branching off in the middle of a shared page, the first writer
    // needs just that page copied. Future pages from the old branch are dead.
    fn reserve(&mut self, slot: usize, n: usize, pos: usize) -> Vec<(usize, usize)> {
        let mut moves = Vec::new();
        let write = pos / KV_POS;
        self.trim(slot, n, &mut moves);
        // Keep private pages during run-ahead across a boundary. Later
        // shared pages, if any, belong to the branch before a rewind.
        if self.map[slot].iter().skip(write).any(|&j| self.live[j].owners != 1 << slot) {
            self.trim(slot, write + 1, &mut moves);
        }
        if self.shared(slot, write) {
            self.trim(slot, write + 1, &mut moves);
            let from = self.map[slot].pop().unwrap();
            self.live[from].owners &= !(1 << slot);
            if pos % KV_POS != 0 { moves.push((from, self.live.len())); }
        }
        for &j in self.map[slot].iter().skip(write) { self.live[j].saved = Weak::new(); }
        while self.map[slot].len() < n { self.append(slot); }
        moves
    }

    fn fork(&mut self, slot: usize, source: usize, count: usize) -> Vec<(usize, usize)> {
        assert_ne!(slot, source);
        let mut moves = Vec::new();
        self.trim(slot, 0, &mut moves);
        let full = count / KV_POS;
        for i in 0..full {
            let j = self.map[source][i];
            self.live[j].owners |= 1 << slot;
            self.map[slot].push(j);
        }
        if count % KV_POS != 0 {
            moves.push((self.map[source][full], self.live.len()));
            self.append(slot);
        }
        moves
    }

    // Install the page map before issuing any DMA. Only a pointer to the
    // same immutable image can establish equality, never token similarity.
    fn restore(&mut self, slot: usize, kv: &[Arc<Vec<u8>>], tokens: usize)
        -> (Vec<(usize,usize)>, Vec<usize>) {
        let mut moves = vec![];
        let mut upload = vec![];
        self.trim(slot, 0, &mut moves);
        for (i, image) in kv.iter().enumerate() {
            let full = i < tokens / KV_POS;
            let saved = Arc::downgrade(image);
            if full {
                if let Some(j) = self.live.iter().position(|p| p.logical == i && p.saved.ptr_eq(&saved)) {
                    self.live[j].owners |= 1 << slot;
                    self.map[slot].push(j);
                    continue;
                }
            }
            self.append(slot);
            if full { self.live.last_mut().unwrap().saved = saved; }
            upload.push(i);
        }
        if tokens % KV_POS == 0 { self.append(slot); }
        (moves, upload)
    }

    fn descriptor(&self, slot: usize) -> Ptr { self.table + (slot * self.stride * 8) as Ptr }
}

impl Engine {
    fn page_end(&self, page: usize) -> Ptr { self.arena + (self.arena_len - page * self.kvb) as Ptr }
    fn scratch_end(&self) -> Ptr {
        if self.opt.slots > 1 { self.floor() } else { self.page_end(self.pages.live.len()) }
    }
    fn page_ptr(&self, slot: usize, logical: usize) -> Ptr {
        self.page_end(self.pages.map[slot][logical]+1)
    }
    fn kv_top(&self, slot: usize) -> Ptr {
        let map = &self.pages.map[slot];
        let first = map.first().copied().unwrap_or(0);
        if map.iter().enumerate().all(|(i,&p)| p == first+i) {
            self.page_end(first)
        } else {
            // The low bit distinguishes an array of page addresses from
            // the usual aligned end pointer, including the draft's cache.
            self.pages.descriptor(slot) | 1
        }
    }
    fn publish_pages(&mut self, moves: &[(usize, usize)], extra: usize) {
        let need = self.pages.live.len() * self.kvb + extra;
        // The DMA sources stay valid until all moves finish. Leave shrinking
        // the page allocation (growing the expert arena) until afterwards.
        let n = self.protect_prompt(need);
        if n < self.n_slots { self.resize_slots(n); }
        if !moves.is_empty() {
            self.finish_swap();
            self.main.sync();
            for &(from, to) in moves {
                self.main.copy_d2d(self.page_end(to+1), self.page_end(from+1), self.kvb);
            }
            self.main.sync();
        }
        self.kv_end = self.kv_top(self.selected);
        if self.opt.parallel > 1 {
            for i in 0..self.opt.parallel {
                if self.kv_top(i) & 1 == 0 { continue; }
                let v: Vec<Ptr> = self.pages.map[i].iter().map(|&j| self.page_end(j+1)).collect();
                assert!(v.len() <= self.pages.stride);
                self.main.copy_h2d(self.pages.descriptor(i), v.as_ptr().cast(), v.len()*8);
                self.main.sync();
            }
        }
        self.resize_slots(n);
    }
    fn reserve_blocks(&mut self, blocks: usize, extra: usize) {
        let slot = self.selected;
        let write = self.tokens.len() / KV_POS;
        if blocks == self.pages.map[slot].len() && blocks <= write + 1 && !self.pages.shared(slot, write) {
            if let Some(&j) = self.pages.map[slot].get(write) { self.pages.live[j].saved = Weak::new(); }
            self.resize_cache(self.pages.live.len() * self.kvb + extra);
            return;
        }
        let moves = self.pages.reserve(slot, blocks, self.tokens.len());
        self.publish_pages(&moves, extra);
    }
    fn save_pages(&mut self) -> Vec<Arc<Vec<u8>>> {
        let count = self.tokens.len().div_ceil(KV_POS);
        let mut kv = Vec::with_capacity(count);
        // --slots places each chat in one contiguous range, with no page table.
        if self.opt.slots > 1 {
            for i in 0..count {
                let mut image = vec![0u8; self.kvb];
                self.main.copy_d2h(image.as_mut_ptr(), self.kv_end - ((i + 1) * self.kvb) as Ptr, self.kvb);
                kv.push(Arc::new(image));
            }
            self.main.sync();
            return kv;
        }
        // In both layouts kv[i] is the complete image of logical page i.
        // Streaming keeps index bytes in VRAM even after K/V moved to RAM.
        // Save them together so a branch can share a page without copying it.
        if self.win > 0 {
            for i in 0..count {
                let mut image = vec![0u8; self.kv_idxb + self.kvkvb];
                let (idx, data) = image.split_at_mut(self.kv_idxb);
                self.main.copy_d2h(idx.as_mut_ptr(), self.win_base - ((i + 1) * self.kv_idxb) as Ptr, idx.len());
                if i < self.first {
                    // set_aside synchronized both streams before taking the snapshot.
                    let src = unsafe { self.spill_host.add(i * self.kvkvb) };
                    data.copy_from_slice(unsafe { std::slice::from_raw_parts(src, data.len()) });
                } else {
                    let slot = self.win_base + ((i & self.win_mask as usize) * self.kvkvb) as Ptr;
                    self.main.copy_d2h(data.as_mut_ptr(), slot, data.len());
                }
                kv.push(Arc::new(image));
            }
            self.main.sync();
            return kv;
        }
        for i in 0..count {
            let j = self.pages.map[self.selected][i];
            let full = i < self.tokens.len() / KV_POS;
            if full {
                if let Some(saved) = self.pages.live[j].saved.upgrade() {
                    kv.push(saved);
                    continue;
                }
            }
            let mut image = vec![0u8; self.kvb];
            self.main.copy_d2h(image.as_mut_ptr(), self.page_ptr(self.selected,i), self.kvb);
            let image = Arc::new(image);
            if full { self.pages.live[j].saved = Arc::downgrade(&image); }
            kv.push(image);
        }
        self.main.sync();
        kv
    }
    fn load_pages(&mut self, kv: &[Arc<Vec<u8>>], tokens: usize) {
        if self.win > 0 {
            self.room((tokens + 1).min(self.max_ctx()), 0);
            let first = kv.len().saturating_sub(self.win);
            assert!(first <= self.spill_blocks);
            for (i, image) in kv.iter().enumerate() {
                let (idx, data) = image.split_at(self.kv_idxb);
                assert_eq!(data.len(), self.kvkvb);
                self.main.copy_h2d(self.win_base - ((i + 1) * self.kv_idxb) as Ptr, idx.as_ptr(), idx.len());
                if i < first {
                    let dst = unsafe { self.spill_host.add(i * self.kvkvb) };
                    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), dst, data.len()); }
                } else {
                    let slot = self.win_base + ((i & self.win_mask as usize) * self.kvkvb) as Ptr;
                    self.main.copy_h2d(slot, data.as_ptr(), data.len());
                }
            }
            self.first = first;
            self.stage = 0;
            self.stage_bufs = [0, 0];
            return;
        }
        if self.opt.slots > 1 {
            self.room((tokens + 1).min(self.limit()), 0);
            for (i, image) in kv.iter().enumerate() {
                self.main.copy_h2d(self.kv_end - ((i + 1) * self.kvb) as Ptr, image.as_ptr(), self.kvb);
            }
            return;
        }
        let (moves, upload) = self.pages.restore(self.selected, kv, tokens);
        self.publish_pages(&moves,0);
        for i in upload {
            self.main.copy_h2d(self.page_ptr(self.selected,i),kv[i].as_ptr(),self.kvb);
        }
    }
}

#[cfg(test)]
mod paging_tests {
    use super::*;
    fn apply(data: &mut [usize], moves: Vec<(usize,usize)>) {
        for (from,to) in moves { assert_ne!(from,to); data[to] = data[from]; }
    }
    fn validate(p: &Pages) {
        for (j,b) in p.live.iter().enumerate() {
            assert_ne!(b.owners,0);
            for (slot,m) in p.map.iter().enumerate() {
                assert_eq!(b.owners & (1 << slot) != 0, m.get(b.logical) == Some(&j));
            }
        }
        for (slot,m) in p.map.iter().enumerate() {
            for (i,&j) in m.iter().enumerate() {
                assert_eq!(p.live[j].logical,i);
                assert_ne!(p.live[j].owners & (1 << slot),0);
            }
        }
    }

    #[test]
    fn only_mutable_tails_are_copied() {
        let mut p = Pages::new(0,8);
        let mut data = [0;32];
        assert!(p.reserve(0,4,0).is_empty());
        data[..4].copy_from_slice(&[11,22,33,44]);
        let m = p.fork(1,0,3*KV_POS+1);
        assert_eq!(m.len(),1);
        apply(&mut data,m);
        assert_eq!(p.live.len(),5);
        assert_eq!(data[p.map[1][3]],44);
        assert!(p.fork(2,1,3*KV_POS).is_empty());
        apply(&mut data,p.reserve(0,2,KV_POS+5));
        assert_eq!(data[p.map[0][1]],22);
        data[p.map[0][1]] = 99;
        for slot in [1,2] { assert_eq!(data[p.map[slot][1]],22); }
        apply(&mut data,p.reserve(1,1,1));
        assert_eq!(data[p.map[2][2]],33);
        validate(&p);
    }

    #[test]
    fn restored_immutable_images() {
        let mut p = Pages::new(0,8);
        let a = Arc::new(vec![1]);
        let b = Arc::new(vec![2]);
        let kv = [a.clone(), b.clone()];
        let n = KV_POS + 1;
        assert_eq!(p.restore(0, &kv, n).1, [0,1]);
        assert_eq!(p.restore(1, &kv, n).1, [1]);
        assert!(p.shared(0,0) && !p.shared(1,1));
        assert_eq!(p.live.len(), 3);
        // Rewriting the prefix must detach it. The other owner keeps its
        // saved image and may still hand it to another slot.
        p.reserve(0,2,123);
        assert!(p.live[p.map[0][0]].saved.upgrade().is_none());
        assert_eq!(p.restore(2, &kv, n).1, [1]);
        assert!(p.shared(2,0) && !p.shared(0,0));
        p.reserve(2,1,1);
        p.reserve(1,1,2);
        assert_eq!(p.restore(3, &kv, n).1, [0,1]);
        validate(&p);
    }

    #[test]
    fn mixed_growth_rewinds_and_branches() {
        let mut pages = Pages::new(0,16);
        let mut data = vec![0;16*MAX_SLOTS];
        let mut model: [Vec<usize>;MAX_SLOTS] = Default::default();
        model[0].push(0);
        let mut seed = 12usize;
        for t in 1..4000 {
            let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
            let i = next()%MAX_SLOTS;
            let source = (i+1+next()%(MAX_SLOTS-1))%MAX_SLOTS;
            if next()%3 == 0 && !model[source].is_empty() {
                let n = 1+next()%model[source].len();
                let count = n*KV_POS - next()%KV_POS;
                apply(&mut data,pages.fork(i,source,count));
                model[i] = model[source][..n].to_vec();
            } else {
                let keep = next()%(model[i].len()+1);
                let n = keep + 1 + next()%(16-keep.min(15));
                let n = n.min(16);
                let pos = keep * KV_POS;
                apply(&mut data,pages.reserve(i,n,pos));
                model[i].truncate(keep);
                for k in keep..n {
                    data[pages.map[i][k]] = t;
                    model[i].push(t);
                }
            }
            validate(&pages);
            for (m,ids) in model.iter().zip(&pages.map) {
                assert_eq!(m.len(),ids.len());
                for (val,&j) in m.iter().zip(ids) { assert_eq!(*val,data[j]); }
            }
        }
    }
}
