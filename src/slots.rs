// A target pass packs consecutive rows from several independent requests.
// The engine fields belong to the selected slot. Each additional slot needs
// one persistent recurrent state, not its own speculative ring.
use crate::run::{Lane, Prefill, Reading, Slots, Turns, MAX_SLOTS};

// DeepSeek stores its three DSpark inputs per lane, even when the
// optional drafter is off. Other graphs keep a draft KV buffer instead.
const DSPARK: bool = DRAFT_TAPS != 0;

#[derive(Clone, Copy, Default)]
#[allow(dead_code)] // Not all model graphs run packed passes.
struct Span {
    slot: usize,
    offset: usize,
    len: usize,
    pos: usize,
    kv: Ptr,
    state: Ptr,
}

#[derive(Default)]
struct Proposal {
    lead: Option<u32>,
    text: Vec<u32>,
    ids: Vec<u32>,
    confidence: Vec<f32>,
}

// Reserve the real inputs first, including any leading template token.
// Spare verification rows are distributed in rounds. A higher priority
// request receives the first extra row when the division is uneven.
fn budgets(width: usize, needs: &[(usize, usize, i32)], turn: usize) -> [usize; MAX_SLOTS] {
    let mut left = width - needs.iter().map(|n| n.0).sum::<usize>();
    let mut result = [0; MAX_SLOTS];
    let mut order: Vec<_> = (0..needs.len()).collect();
    // Rotate ties so a fifth or seventh agent also gets to speculate.
    if !order.is_empty() { order.rotate_left(turn % needs.len()); }
    order.sort_by_key(|&i| std::cmp::Reverse(needs[i].2));
    while left > 0 {
        let before = left;
        for &i in &order {
            if left > 0 && result[i] < needs[i].1 {
                result[i] += 1;
                left -= 1;
            }
        }
        if left == before { break; }
    }
    result
}

// Exact target state at a chunk or decode boundary. Drafts are disposable. The
// scheduler retains the request, its grammar, and the next input token.
struct Suspended {
    context: Parked,
    cancel: Arc<AtomicBool>,
    look: Lookup,
    lead: Option<u32>,
    splits: Vec<usize>,
    continuation: Option<Option<Repeats>>,
}

// A single paused chunk, possibly holding several unrelated prompts.
// The old positions remain committed until the whole forward pass ends.
// No slot ever shares another request's partially computed state.
#[allow(dead_code)]
struct PendingRead {
    slot: usize,
    cancel: Arc<AtomicBool>,
    offset: usize,
    len: usize,
    state: usize, // byte offset of this request's mixer output in the image
}

#[allow(dead_code)]
struct PartialRead {
    parts: Vec<PendingRead>,
    block: usize,
    moe: usize,
    mixer: usize,
    ends: Option<Vec<usize>>, // only one reader can have extra tail steps
    image: PromptImage,
}

impl PartialRead {
    fn holds(&self, slot: usize) -> bool { self.parts.iter().any(|r| r.slot == slot) }
}

// Keep the residuals in their original scratch if the next prompt fits
// above them. The arena can always reclaim the space by spilling to RAM.
#[allow(dead_code)] // Only NemoChonk pauses a prompt.
enum PromptImage {
    Device { start: Ptr, bytes: usize, slots: usize },
    Host(Vec<u8>),
}

impl PromptImage {
    fn len(&self) -> usize {
        match self {
            Self::Device { bytes, .. } => *bytes,
            Self::Host(v) => v.len(),
        }
    }
}

// hipMemcpyAsync forbids overlapping ranges. A change in the number of KV
// pages can shift a resumed prompt by less than its own size. Copy from
// the far end of the source toward the overlap, in stream order.
#[allow(dead_code)]
fn move_residuals(dst: Ptr, src: Ptr, bytes: usize, mut copy: impl FnMut(Ptr, Ptr, usize)) {
    if dst == src { return; }
    let stride = dst.abs_diff(src) as usize;
    let mut left = bytes;
    while left != 0 {
        let n = left.min(stride);
        let at = if dst < src { bytes - left } else { left - n } as Ptr;
        copy(dst + at, src + at, n);
        left -= n;
    }
}

// Both the source and destination ranges are in ascending order.
// Right-moving segments go last-to-first. For left-moving segments
// the opposite order is safe, even if some requests were cancelled.
#[allow(dead_code)]
fn move_parts(parts: &[(Ptr, Ptr, usize)], mut copy: impl FnMut(Ptr, Ptr, usize)) {
    for &(to, from, n) in parts.iter().rev() {
        if to > from { move_residuals(to, from, n, &mut copy); }
    }
    for &(to, from, n) in parts {
        if to < from { move_residuals(to, from, n, &mut copy); }
    }
}

#[test]
fn compact_paused_prompts() {
    for mask in 1..256 {
        for at in 0..50 {
            let input: Vec<u8> = (0..100).collect();
            let (mut expected, mut actual) = (input.clone(), input.clone());
            let mut parts = vec![];
            let (mut from, mut to) = (16, at);
            for i in 0..8 {
                let n = 1 + (i*3%7);
                if mask >> i & 1 == 1 {
                    expected[to..to+n].copy_from_slice(&input[from..from+n]);
                    parts.push((to as Ptr, from as Ptr, n));
                    to += n;
                }
                from += n;
            }
            move_parts(&parts, |dst, src, n| {
                let (i, j) = (dst as usize, src as usize);
                assert!(i.abs_diff(j) >= n && n > 0);
                actual.copy_within(j..j+n, i);
            });
            assert_eq!(expected, actual);
        }
    }
}

#[test]
fn shift_paused_prompt() {
    for from in 0..15 {
        for to in 0..15 {
            for size in 0..=17 {
                let mut a: Vec<u8> = (0..32).collect();
                let mut b = a.clone();
                a.copy_within(from..from+size, to);
                move_residuals(to as Ptr, from as Ptr, size, |dst, src, n| {
                    let (i, j) = (dst as usize, src as usize);
                    assert!(i.abs_diff(j) >= n && n > 0);
                    b.copy_within(j..j+n, i);
                });
                assert_eq!(a,b);
            }
        }
    }
}

struct Peer {
    state: Ptr,
    xa: Ptr,
    dkv: Ptr,
    tokens: Vec<u32>,
    marks: Vec<Checkpoint>,
    splits: Vec<usize>,
    lead: Option<u32>,
    pictures: Vec<(usize, Arc<Picture>)>,
    cancel: Arc<AtomicBool>,
    pairs: usize,
    last_n: usize,
    last_h: Ptr,
    look: Lookup,
    continuation: Option<Option<Repeats>>,
}

impl Peer {
    fn new(v: &mut Vram, s: Stream) -> Self {
        let state = v.get(STATE);
        s.zero(state, STATE);
        Self {
            state, xa: v.get(VT * H * 4), dkv: v.get(if DSPARK { DRAFT_TAPS } else { KV_POS * 1280 }),
            tokens: vec![], marks: vec![], splits: vec![], lead: None,
            pictures: vec![], cancel: Arc::new(AtomicBool::new(false)),
            pairs: 0, last_n: 0, last_h: 0, look: Lookup::default(), continuation: None,
        }
    }
}

impl Engine {
    fn parking_left(&self) -> usize {
        self.opt.park - self.suspended.as_ref().map_or(0, |p| p.context.bytes())
            - self.in_progress.as_ref().map_or(0, |r| r.image.len())
    }

    fn new_repeats(&self, sp: &Sampling, lead: Option<u32>, first: u32) -> Option<Repeats> {
        let p = sp.penalty;
        if p.repeat == 1.0 && p.frequency == 0.0 && p.presence == 0.0 { return None; }
        // Only the recent prompt window affects repetition. Frequency and
        // presence count the answer alone.
        let skip = self.tokens.len().saturating_sub(p.window);
        Repeats::new(p, self.usual.clone(), self.tokens[skip..].iter().copied().chain(lead).chain([first]).collect())
    }

    fn span(&self, slot: usize, offset: usize, len: usize) -> Span {
        let (pos, state) = if slot == self.selected { (self.tokens.len(), self.state[self.ring]) }
            else { let p = self.peers[slot].as_ref().unwrap(); (p.tokens.len(), p.state) };
        Span { slot, offset, len, pos, kv: self.kv_top(slot), state }
    }

    // The first slot owns the scratch rows. Preserve the others before
    // a later forward pass can overwrite them on the compute stream.
    fn save_hidden_rows(&self) {
        // DeepSeek writes each lane's DSpark input directly to its own buffer.
        if DSPARK { return; }
        #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
        for r in &self.packed[1..] {
            let dst = self.peers[r.slot].as_ref().unwrap().xa;
            let src = self.sc.xa + (r.offset * H * 4) as Ptr;
            self.main.launch(self.k.d_copy, (((r.len * H * 4) / 4096) as u32, 1), 256, &Cp { dst, src });
        }
    }

    // Finish short tool replies in the same graph as a verification pass.
    // KV pages are already reserved for each slot by read(). Each pass
    // can finish several slots, but only its last one can continue.
    fn feed_packed_tail(&mut self, rows: &[u32], chunks: &[(usize, usize, bool)], prompts: &[Prefill]) {
        debug_assert!(self.packed.is_empty() && !self.batching && self.widest() == VT);
        assert!(rows.len() <= 64); // minimum size of h_ids
        self.service(true);
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), self.h_ids, rows.len()); }
        for (i, group) in rows.chunks(VT).enumerate() {
            let (at, ring) = (i * VT, self.ring);
            let mut more = false;
            for (r, &(off, n, _)) in prompts.iter().zip(chunks) {
                if let Some((start, len, continues)) = tail_slice(off, n, at, group.len()) {
                    if self.packed.is_empty() { self.select(r.slot); }
                    self.packed.push(self.span(r.slot, start, len));
                    more = continues;
                }
            }
            let host = p(self.h_ids) + (at * 4) as Ptr;
            if self.step_by_step() { self.now(group); }
            self.eager = true;
            self.pass(host, self.tokens.len(), group.len(), None, false);
            self.eager = false;
            self.save_hidden_rows();
            let mut spans = std::mem::take(&mut self.packed);
            for r in &spans {
                self.select(r.slot);
                self.ring = (ring + r.offset + r.len) % RING;
                self.last_h = if DSPARK { self.for_draft() } else { self.small.xa };
                self.last_n = r.len;
                self.tokens.extend_from_slice(&group[r.offset..r.offset+r.len]);
            }
            spans.clear();
            self.packed = spans;
            // Only a continued slot has a known next input. The others
            // pair their last states with their own next token in propose().
            if more && DSPARK {
                self.draft_catch_up(rows[at + group.len()]);
            } else if more {
                if let Some(d) = &self.m.draft {
                    let next = host + ((group.len() - self.last_n + 1) * 4) as Ptr;
                    self.draft_in(d, next, self.last_h, self.last_n, self.pairs);
                    self.pairs += self.last_n;
                }
            }
        }
        self.main.sync();
        self.wait_service();
        self.service(false);
    }

    fn commit_rows(&mut self, step: u64, span: Span, proposal: &Proposal, lane: &mut Lane) -> Stats {
        let skip = proposal.lead.is_some() as usize;
        let offset = span.offset + skip;
        let pos = span.pos + skip;
        let mut repeats = self.continuation.take().unwrap();
        if let Some(t) = proposal.lead { self.tokens.push(t); }
        let mut used = 0;
        let mut news = Vec::with_capacity(span.len);
        for (i, id) in std::iter::once(lane.input).chain(proposal.ids.iter().copied()).enumerate() {
            let drawn = self.drawn(step, offset + i);
            let tok = match drawn {
                Some(x) if lane.rules.as_mut().is_none_or(|r| r.allows(x)) => x,
                _ => self.redraw(self.sc.vocab + ((offset + i) * LOGITS * 4) as Ptr, lane.sp, lane.rules.as_deref_mut(),
                    uniform(if drawn.is_some() { lane.sp.seed ^ 0xA5A5_5A5A_C3C3_3C3C } else { lane.sp.seed }, pos + i)),
            };
            if let Some(r) = &mut lane.rules { r.take(tok); }
            if let Some(r) = &mut repeats { r.push(tok); }
            self.tokens.push(id);
            if self.opt.guess > 0 { self.look.push(tok); }
            news.push(tok);
            used += 1;
            lane.input = tok;
            lane.remaining -= 1;
            if !(lane.emit)(tok) { lane.remaining = 0; break; }
            if proposal.ids.get(i) != Some(&tok) { break; }
        }
        self.look.learn(&proposal.text, &news);
        for (i, &prob) in proposal.confidence.iter().take(used).enumerate() {
            let rate = &mut self.trust[i][bin(prob)];
            *rate += 0.03 * ((i + 1 < used) as u32 as f32 - *rate);
        }
        self.continuation = Some(repeats);
        self.last_h = if DSPARK { self.for_draft() } else { self.small.xa };
        self.last_n = used + skip;
        Stats { passes: 1, guesses: proposal.ids.len() as u64, right: (used - 1) as u64, ..Stats::default() }
    }

    fn keep_in(&self, slot: usize, ids: &[u32]) -> usize {
        match &self.peers[slot] {
            Some(p) => Self::keeps(&p.tokens, p.marks.iter().map(|m| m.pos), ids),
            None => Self::keeps(&self.tokens, self.marks.iter().map(|m| m.pos), ids),
        }
    }

    // Full pages stay shared until a slot rewinds into one. The recurrent
    // state is private, including when a peer continues to generate.
    fn share_prefix(&mut self, ids: &[u32], slot: usize, count: usize) {
        let prior = self.tokens.len();
        if count <= prior { return; }
        self.finish_swap();
        self.main.sync();
        let moves = self.pages.fork(self.selected, slot, count);
        self.publish_pages(&moves, 0);
        // Keep recurrent history paired with the exact KV pages from
        // its source. Identical token IDs alone do not prove state identity.
        self.trim_marks(0);
        let source = self.peers[slot].as_ref().unwrap();
        self.marks.extend(source.marks.iter().take_while(|m| m.pos <= count).cloned());
        if count == source.tokens.len() {
            self.main.copy_d2d(self.state[self.ring], source.state, STATE);
        } else {
            let mark = source.marks.iter().find(|m| m.pos == count).unwrap();
            self.main.copy_h2d(self.state[self.ring], mark.buf(), STATE);
        }
        self.main.sync();
        self.tokens.extend_from_slice(&ids[prior..count]);
        (self.pairs, self.last_n) = (0, 0);
        self.turned();
    }

    // A peer may have produced a checkpoint since this prompt was admitted.
    fn refresh_prefix(&mut self, ids: &[u32], plan: &mut Reading) {
        if plan.end < plan.pos + 256 { return; }
        let prefix = &ids[..=plan.end];
        if let Some((count, slot)) = (0..self.opt.parallel).filter(|&i| i != self.selected)
            .map(|s| (self.keep_in(s, prefix), s)).max().filter(|&(n,_)| n >= plan.pos + 256)
        {
            self.share_prefix(prefix, slot, count);
            self.mark(true);
            plan.cached += count-plan.pos;
            plan.pos = count;
        }
    }

    fn next_rows(&self, plan: &Reading, limit: usize) -> (usize, bool) {
        let at = self.tokens.len();
        debug_assert_eq!(plan.pos, at);
        let split = self.splits.iter().copied().filter(|&p| p >= at + 512 && p < plan.end).min();
        let end = (at + limit).min(split.unwrap_or(plan.end));
        (end - at, split == Some(end))
    }

    fn after_chunk(&mut self, plan: &mut Reading, split: bool) {
        plan.pos = self.tokens.len();
        if split || plan.pos == plan.end || plan.pos - self.marks.last().map_or(0, |m| m.pos) >= KV_POS {
            self.mark(split);
        }
        if plan.pos == plan.end { self.splits.clear(); }
    }

    // A generation turn may not grow or move a page under the prompt
    // scratch. Reserve all rows it could accept at every layer.
    fn reserve_turns(&mut self, turns: &Turns) {
        let reader = self.selected;
        for lane in &turns.lanes {
            self.select(lane.slot);
            let reserve = (lane.remaining + 1).min(self.interleaved_limit());
            self.fit_kv(self.tokens.len() + reserve);
        }
        self.select(reader);
    }

    // Keep host input, draft mail and sampling scratch separate for each lane.
    fn propose(&mut self, lanes: &[Lane]) -> Vec<Proposal> {
        let mut proposals = Vec::with_capacity(lanes.len());
        let mut needs = Vec::with_capacity(lanes.len());
        let draft = self.m.draft.is_some() || self.opt.dflash;
        for lane in lanes {
            self.select(lane.slot);
            let lead = self.lead.take();
            if self.continuation.is_none() {
                let r = self.new_repeats(lane.sp, lead, lane.input);
                if r.is_some() && self.h_adjust.is_null() { self.h_adjust = hip::host_alloc(VT * PENALIZED * 8, true) as _; }
                self.continuation = Some(r);
                if self.opt.guess > 0 {
                    self.look.start(&self.tokens, lead.unwrap_or(lane.input));
                    if lead.is_some() { self.look.push(lane.input); }
                }
            }
            let room = if lead.is_none() && self.opt.guess > 0 { (lane.remaining - 1).min(self.opt.copy.clamp(self.draft_limit(), VT-1)) } else { 0 };
            let text = if room > 0 { self.look.guess(room) } else { vec![] };
            let copy = !text.is_empty() && self.look.rate[self.look.class] > if draft { 0.8 } else { 0.4 };
            let wanted = if copy { text.len() } else if draft && self.last_n > 0 { room.min(self.draft_limit()) } else { 0 };
            needs.push((1 + lead.is_some() as usize, wanted, lane.priority));
            proposals.push(Proposal { lead, ids: if copy { text.clone() } else { vec![] }, text, confidence: vec![] });
        }
        let budget = budgets(VT, &needs, self.step as usize);
        for (i,q) in proposals.iter_mut().enumerate() { q.ids.truncate(budget[i]); }
        if self.draft_group(lanes, &mut proposals, &budget) { return proposals; }
        for (i, (lane, q)) in lanes.iter().zip(&mut proposals).enumerate() {
            self.select(lane.slot);
            let copy = !q.ids.is_empty();
            if draft && self.last_n > 0 && self.opt.guess > 0 {
                if !copy && budget[i] > 0 {
                    let pos = self.tokens.len() + q.lead.is_some() as usize;
                    let luck = draft_draws(lane.sp, pos);
                    for (token, prob) in self.draft(lane.input, budget[i], luck).1 {
                        q.ids.push(token);
                        if !self.opt.dflash { q.confidence.push(prob); }
                    }
                } else {
                    self.draft_catch_up(q.lead.unwrap_or(lane.input));
                    self.main.sync();
                }
            }
        }
        proposals
    }
}

impl Slots for Engine {
    fn suspend(&mut self, slot: usize) -> bool {
        let n = self.peers[slot].as_ref().map_or(self.tokens.len(), |p| p.tokens.len());
        let need = n.div_ceil(KV_POS) * self.kvb + STATE;
        if self.suspended.is_some() || need > self.parking_left() { return false; }
        self.end_batch();
        self.select(slot);
        self.finish_swap();
        self.main.sync();
        // An evicted reader restarts only its uncommitted chunk.
        // Its peers still have their exact intermediate activations.
        if let Some(p) = self.in_progress.as_mut() {
            p.parts.retain(|r| r.slot != slot);
            if p.parts.is_empty() { self.in_progress = None; }
        }
        self.trim_parked(self.parking_left() - need);
        let context = Parked {
            kv: self.save_pages(), state: self.save_state(),
            tokens: std::mem::take(&mut self.tokens), marks: vec![], used: 0,
        };
        self.suspended = Some(Suspended {
            context, cancel: self.cancel.clone(), look: std::mem::take(&mut self.look),
            lead: self.lead.take(), splits: std::mem::take(&mut self.splits),
            continuation: self.continuation.take(),
        });
        self.reset();
        true
    }

    fn resume(&mut self, slot: usize) {
        self.end_batch();
        self.select(slot);
        self.finish_swap();
        let p = self.suspended.take().unwrap();
        self.bring_back(p.context);
        self.turned();
        self.cancel = p.cancel;
        self.look = p.look;
        self.continuation = p.continuation;
        self.pictures.clear();
        self.splits = p.splits;
        self.lead = p.lead;
    }

    fn abandon(&mut self) { self.suspended = None; }

    fn capacity(&self) -> (usize, usize) { (self.page_budget(), KV_POS) }

    fn interleaved_limit(&self) -> usize {
        // Decode may evict a RAM expert that the pipelined SSD reader is
        // still copying. Alternate at chunk boundaries in that mode.
        if self.m.store.on_ssd || DSPARK { 0 } else { self.m.blocks.len() * VT }
    }

    // Idle slots may keep a useful prefix until an active request grows.
    fn reclaim(&mut self, free: &[usize], selected: usize, spare: usize) {
        let unused = || free.iter().copied().filter(|&i| i != selected);
        let mut n = unused().map(|i| self.pages.map[i].len()).sum::<usize>();
        if n <= spare { return; }
        self.end_batch();
        let mut idle = unused().collect::<Vec<_>>();
        idle.sort_by_key(|&i| self.pages.map[i].len());
        self.finish_swap();
        while n > spare {
            let slot = idle.pop().unwrap();
            self.select(slot);
            if self.tokens.len() >= 2048 { self.set_aside(); }
            self.reset();
            n -= self.pages.map[slot].len();
            let mut moves = vec![];
            self.pages.trim(slot, 0, &mut moves);
            self.publish_pages(&moves, 0);
        }
    }

    fn prompt_spills(&self) -> u64 { self.prompt_spills }
    fn kv_usage(&self) -> (usize,usize) {
        let pages = self.pages.live.len();
        let logical = self.pages.map.iter().map(Vec::len).sum::<usize>();
        (pages * self.kvb, (logical-pages) * self.kvb)
    }
    fn settle(&mut self) { self.end_batch(); self.finish_swap(); self.main.sync(); }

    fn end_batch(&mut self) {
        if let Some(p) = self.in_progress.as_mut() {
            p.parts.retain(|r| !r.cancel.load(Relaxed));
            if p.parts.is_empty() { self.in_progress = None; }
        }
        if self.batching {
            self.wait_service();
            self.finish_swap();
            self.service(false);
            self.batching = false;
        }
    }

    fn stream(&mut self, mut lane: Lane, active: &std::sync::atomic::AtomicUsize) -> bool {
        self.generate_until(lane.input, lane.remaining, lane.sp, lane.rules, &mut lane.emit, Some(active))
    }

    fn decode(&mut self, lanes: &mut [Lane]) -> [Stats; MAX_SLOTS] {
        // A fresh prompt may have two real inputs. Split that transition
        // at a lane boundary so a pass never exceeds the model's target rows.
        let mut count = 0;
        for (i, lane) in lanes.iter().enumerate() {
            let lead = self.peers[lane.slot].as_ref().map_or(self.lead, |p| p.lead);
            count += 1 + lead.is_some() as usize;
            if count > VT {
                let (left, right) = lanes.split_at_mut(i);
                let mut stats = self.decode(left);
                let rest = self.decode(right);
                for r in right { stats[r.slot] = rest[r.slot]; }
                return stats;
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(pacer) = &mut self.hotspot { pacer.tick(self.main); }
        let (step, ring) = (self.step, self.ring);
        if !self.batching {
            self.service(true);
            self.batching = true;
        }
        let proposals = self.propose(lanes);
        let mut rows = Vec::with_capacity(VT);
        let mut us = [0.0; VT];
        self.adjust = [0; VT];
        for (lane, q) in lanes.iter().zip(&proposals) {
            self.select(lane.slot);
            rows.extend(q.lead);
            let offset = rows.len();
            rows.push(lane.input);
            rows.extend(&q.ids);
            self.fit_kv(self.tokens.len() + 1 + q.lead.is_some() as usize + q.ids.len());
            for (i, u) in us[offset..rows.len()].iter_mut().enumerate() {
                *u = uniform(lane.sp.seed, self.tokens.len() + q.lead.is_some() as usize + i);
            }
            if let Some(Some(mut r)) = self.continuation.take() {
                self.penalize_at(&mut r, &q.ids, offset);
                self.continuation = Some(Some(r));
            } else { self.continuation = Some(None); }
        }
        self.select(lanes[0].slot);
        // KV growth can relocate any later slot. Record pointers only after all
        // reservations, then keep the layout fixed until the whole pass ends.
        let mut offset = 0;
        for (lane, q) in lanes.iter().zip(&proposals) {
            let len = 1 + q.lead.is_some() as usize + q.ids.len();
            self.packed.push(self.span(lane.slot, offset, len));
            offset += len;
        }
        let n = rows.len();
        assert!(n <= VT);
        // A catch-up pass may still be reading h_ids[0..VT].
        let target = unsafe { self.h_ids.add(VT) };
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), target, n); }
        if self.step_by_step() { self.now(&rows); }
        self.eager = true;
        self.pass(p(target), self.tokens.len(), n, None, true);
        self.eager = false;
        let first = lanes[0].sp;
        let same = lanes.iter().all(|l| {
            let p = l.sp;
            p.temp == first.temp && p.top_k == first.top_k && p.top_p == first.top_p &&
            p.min_p == first.min_p && p.penalty.repeat == first.penalty.repeat
        });
        self.save_hidden_rows();
        if same {
            self.draw(self.sc.vocab, step, n, first, &us);
        } else {
            for (r, l) in self.packed.iter().zip(lanes.iter()) {
                self.draw_at(self.sc.vocab + (r.offset * LOGITS * 4) as Ptr, step, r.offset,
                             r.len, l.sp, &us[r.offset..r.offset+r.len]);
            }
        }
        self.flush();
        self.swap_in(step+1, step, true);
        self.main.sync();
        self.wait_service();
        self.swap_in(step+1, step+1, false);
        let mut spans = std::mem::take(&mut self.packed);
        let mut stats = [Stats::default(); MAX_SLOTS];
        let mut accepted = 0;
        for ((lane, q), &r) in lanes.iter_mut().zip(&proposals).zip(&spans) {
            self.select(r.slot);
            let s = self.commit_rows(step, r, q, lane);
            self.ring = (ring + r.offset + self.last_n) % RING;
            stats[r.slot] = s;
            accepted += s.right;
        }
        spans.clear();
        self.packed = spans;
        let mut cache = self.svc.cache.lock().unwrap();
        cache.1.passes += 1;
        cache.1.guesses += stats.iter().map(|s| s.guesses).sum::<u64>();
        cache.1.right += accepted;
        stats
    }

    fn select(&mut self, slot: usize) {
        if self.selected == slot { return; }
        assert!(slot < self.opt.parallel && self.packed.is_empty());
        let mut p = self.peers[slot].take().unwrap();
        use std::mem::swap;
        swap(&mut self.state[self.ring], &mut p.state);
        swap(&mut self.small.xa, &mut p.xa);
        self.swap_draft_kv(&mut p);
        self.sc = self.small;
        swap(&mut self.tokens, &mut p.tokens);
        swap(&mut self.marks, &mut p.marks);
        swap(&mut self.splits, &mut p.splits);
        swap(&mut self.lead, &mut p.lead);
        swap(&mut self.pictures, &mut p.pictures);
        swap(&mut self.cancel, &mut p.cancel);
        swap(&mut self.pairs, &mut p.pairs);
        swap(&mut self.last_n, &mut p.last_n);
        swap(&mut self.last_h, &mut p.last_h);
        swap(&mut self.look, &mut p.look);
        swap(&mut self.continuation, &mut p.continuation);
        self.peers[self.selected] = Some(p);
        self.selected = slot;
        self.kv_end = self.kv_top(slot);
    }

    fn preferred(&self, ids: &[u32], free: &[usize], waiting: &[&[u32]],
                 recent_images: &[u8; MAX_SLOTS]) -> usize {
        if free.len() == 1 { return free[0]; }
        // Break ties by the cost to the other members of this burst.
        // Overwriting the shortest idle chat can destroy a cache hit
        // for the very next request, especially on an image follow-up.
        *free.iter().max_by_key(|&&s| {
            let n = self.peers[s].as_ref().map_or(self.tokens.len(), |p| p.tokens.len());
            let wanted = waiting.iter().map(|ids| self.keep_in(s, ids)).max().unwrap_or(0);
            let image = if n > 0 { recent_images[s] } else { 0 };
            (self.keep_in(s, ids), std::cmp::Reverse((wanted, image, n)), s == self.selected)
        }).unwrap()
    }

    fn sources_for(&mut self, slot: usize, texts: &[u32]) {
        let look = self.peers[slot].as_mut().map_or(&mut self.look, |p| &mut p.look);
        look.sources(texts);
    }

    fn begin(&mut self, ids: &[u32]) -> Reading {
        let plan = self.begin_prompt(ids);
        if self.pages.map[self.selected].len() > ids.len().div_ceil(KV_POS) {
            self.fit_kv(self.tokens.len() + 1);
        }
        plan
    }

    fn read(&mut self, prompts: &mut [Prefill], turns: &mut Turns) {
        let busy = !turns.lanes.is_empty();
        self.wait_service();
        self.finish_swap();
        let mut ready = false;
        for r in &mut *prompts {
            self.select(r.slot);
            if self.cancel.load(Relaxed) { return; }
            if r.plan.held.is_none() { self.refresh_prefix(r.ids, r.plan); }
            if r.plan.pos == r.plan.end {
                self.after_chunk(r.plan, false);
                ready = true;
            }
        }
        if ready { return; }
        self.make_ssd_room();
        let resume = prompts[0].plan.held.is_some();
        if resume {
            let p = self.in_progress.as_ref().unwrap();
            prompts.sort_by_key(|r| p.parts.iter().position(|q| q.slot == r.slot).unwrap());
        }
        let (a, others) = prompts.split_first_mut().unwrap();
        self.select(a.slot);
        let (ids, plan) = (a.ids, &mut *a.plan);
        let i = plan.pos;
        let can_yield = turns.arrivals.is_some() && self.in_progress.is_none()
            && self.parking_left() >= self.opt.chunk.min(plan.end-i) * 3 * H * 4 + STATE;
        let urgent = turns.lanes.iter().any(|l| l.priority > turns.priority);
        let chunk = if busy && self.m.store.on_ssd { ssd_turn(self.opt.chunk, urgent) } else { self.opt.chunk };
        let solo = if busy {
            mixed_limit(chunk, 1, urgent)
        } else if !can_yield && plan.pos == plan.cached && plan.end - plan.pos > 4096 {
            // Probe for arrivals before a large, uninterruptible read.
            self.opt.chunk.min(SUB)
        } else { self.opt.chunk };
        if busy && self.interleaved_limit() != 0 { self.reserve_turns(turns); }
        if !others.is_empty() {
            // Fork at the earliest substantial split. Two agents might
            // share a few more tokens than the rest of the group.
            let common: Vec<_> = if resume { vec![] } else { others.iter().map(|b| {
                if b.plan.pos > i { return 0; }
                crate::source::common(&ids[..plan.end], &b.ids[..b.plan.end])
            }).collect() };
            if let Some(fork) = first_fork(i, &common) {
                let (n, split) = self.next_rows(plan, (fork - i).min(solo));
                let rows = &ids[i..i+n];
                self.run_turns(rows, &ids[i+n..plan.end], n, Some(turns), None);
                if turns.interrupted {
                    self.yield_prompt();
                    if !self.cancel.load(Relaxed) { plan.held = Some((n, split || i+n == fork)); }
                    return;
                }
                self.last_n = 0;
                self.prompt_pairs(&ids[..plan.end], i, n);
                self.tokens.extend_from_slice(rows);
                self.end_chunks(n);
                self.after_chunk(plan, split || i+n == fork);
                for (b, len) in others.iter_mut().zip(common) {
                    if len < i+n { continue; }
                    self.select(b.slot);
                    self.share_prefix(b.ids, a.slot, i+n);
                    b.plan.cached += i+n-b.plan.pos;
                    self.after_chunk(b.plan, i+n == len);
                }
                return;
            }
            // Recurrent models need a free ring entry per step. DeepSeek
            // has a single private window per request for the entire chunk.
            let width = prompts.len();
            let limit = if busy { mixed_limit(chunk, width, urgent) }
                else if ONE_STATE { self.opt.chunk / width }
                else { (self.opt.chunk / width).min((RING - 1) / width * SUB) };
            let mut chunks = Vec::with_capacity(width);
            let mut rows = vec![];
            for r in &*prompts {
                self.select(r.slot);
                let (n, split) = r.plan.held.unwrap_or_else(|| self.next_rows(r.plan, limit));
                assert!(n > 0);
                self.fit_kv(r.plan.pos + n);
                chunks.push((rows.len(), n, split));
                rows.extend_from_slice(&r.ids[r.plan.pos..r.plan.pos+n]);
            }
            self.select(prompts[0].slot);
            if !resume && !busy && !self.batching && self.in_progress.is_none()
                && (!self.m.store.on_ssd || DSPARK) && self.widest() == VT && rows.len() <= packed_tail_limit(width)
                && prompts.iter().zip(&chunks).all(|(r, &(_, n, _))| {
                    r.plan.pos + n == r.plan.end && r.plan.end <= 65536
                }) && rows.iter().all(|&id| word(id) == id)
            {
                self.feed_packed_tail(&rows, &chunks, prompts);
                for r in prompts {
                    self.select(r.slot);
                    self.after_chunk(r.plan, false);
                }
                return;
            }
            for (r, &(offset, len, _)) in prompts.iter().zip(&chunks) {
                self.packed.push(self.span(r.slot, offset, len));
            }
            self.run_turns(&rows, &[], 0, Some(turns), None);
            if turns.interrupted {
                self.packed.clear();
                self.yield_prompt();
                for (r, (_, n, split)) in prompts.iter_mut().zip(chunks) { r.plan.held = Some((n, split)); }
                return;
            }
            self.prompt_pairs(&rows, 0, rows.len());
            self.packed.clear();
            for (r, &(offset, n, _)) in prompts.iter().zip(&chunks) {
                let tokens = if r.slot == self.selected { &mut self.tokens }
                    else { &mut self.peers[r.slot].as_mut().unwrap().tokens };
                tokens.extend_from_slice(&rows[offset..offset+n]);
            }
            self.end_chunks(rows.len());
            for (r, (_, _, split)) in prompts.iter_mut().zip(chunks) {
                r.plan.held = None;
                self.select(r.slot);
                self.after_chunk(r.plan, split);
            }
            return;
        }
        let (n, split) = plan.held.unwrap_or_else(|| self.next_rows(plan, solo));
        // A single, fresh tool prompt can keep the system state inside one
        // forward pass. Preserve the normal boundary for a shared fork,
        // a second split, an interruption or an interleaved decoder.
        let join = split && !resume && !busy && i == 0 && plan.same < plan.end
            && plan.end <= solo && !self.splits.iter().any(|&p| n < p && p < plan.end)
            && self.join_tool_read(&ids[..plan.end], n);
        let (n, split) = if join { (plan.end, false) } else { (n, split) };
        let rows = &ids[i..i+n];
        // For short turns, avoid staging prompt experts. Bound the number
        // of passes to keep other agents responsive and avoid repeated
        // attention scans over a long history.
        let direct = direct_rows(self.widest(), i, busy || self.m.store.on_ssd || DSPARK);
        if !resume && n <= direct && rows.iter().all(|&t| word(t) == t) {
            self.fit_kv(i + n + 1);
            if n > 0 { self.feed_rows(rows, n.min(self.widest()), None, true); }
        } else {
            // Pause only between complete model layers. No partial
            // prompt is published as cached text.
            self.run_turns(rows, &ids[i+n..plan.end], plan.same.saturating_sub(i).min(n), Some(turns), None);
            if turns.interrupted {
                self.yield_prompt();
                if !self.cancel.load(Relaxed) { plan.held = Some((n, split)); }
                return;
            }
            plan.held = None;
            self.last_n = 0;
            self.prompt_pairs(&ids[..plan.end], i, n);
            self.tokens.extend_from_slice(rows);
            if !busy && i+n < plan.end { self.release_prompt(); }
            else { self.end_chunks(n); }
        }
        self.after_chunk(plan, split);
    }
}

// Intersection of one prompt with this pass, relative to the pass.
fn tail_slice(off: usize, n: usize, at: usize, size: usize) -> Option<(usize, usize, bool)> {
    let start = off.max(at);
    let end = (off + n).min(at + size);
    (start < end).then(|| (start - at, end - start, end < off + n))
}

#[test]
fn packed_tail_boundaries() {
    // A long middle prompt crosses two passes between two short ones.
    let parts = [(0, 3), (3, 14), (17, 2)];
    let spans = |at, size| parts.iter().filter_map(|&(off, n)| tail_slice(off, n, at, size)).collect::<Vec<_>>();
    assert_eq!(spans(0, 8), [(0, 3, false), (3, 5, true)]);
    assert_eq!(spans(8, 8), [(0, 8, true)]);
    assert_eq!(spans(16, 3), [(0, 1, false), (1, 2, false)]);
    assert_eq!(tail_slice(8, 1, 0, 8), None);
    assert_eq!(tail_slice(0, 8, 8, 1), None);
    assert_eq!(tail_slice(0, 8, 0, 8), Some((0, 8, false)));
}

fn direct_rows(width: usize, pos: usize, busy: bool) -> usize {
    // At 64K the single-sequence index search switches kernels. Repeated
    // passes over a longer history can cost more than one staged prefill.
    if busy { 4.min(width) }
    else if pos < 65536 { 6 * width }
    else if pos < 524288 { 4 * width }
    else { width }
}

#[test]
fn short_prompt_pass_limits() {
    assert_eq!(direct_rows(8, 0, false), 48);
    assert_eq!(direct_rows(8, 65535, false), 48);
    assert_eq!(direct_rows(8, 65536, false), 32);
    assert_eq!(direct_rows(8, 524287, false), 32);
    assert_eq!(direct_rows(8, 524288, false), 8);
    assert_eq!(direct_rows(8, 0, true), 4);
    assert_eq!(direct_rows(8, 65536, true), 4);
    assert_eq!(direct_rows(4, 1024, true), 4);
}

fn first_fork(pos: usize, ends: &[usize]) -> Option<usize> {
    ends.iter().copied().filter(|&n| n >= pos + 512).min()
}

#[test]
fn shared_segment_ends_at_first_branch() {
    assert_eq!(first_fork(0, &[4063,4057,4059]), Some(4057));
    assert_eq!(first_fork(2048, &[0,4059,4063,4057]), Some(4057));
    assert_eq!(first_fork(4057, &[4063,4057,4059]), None);
}

// A DeepSeek prompt rereads experts from the SSD on each trip through
// the layers. Amortize those reads across more rows when a peer is
// decoding. Keep short turns for a higher-priority stream.
fn ssd_turn(chunk: usize, urgent: bool) -> usize {
    chunk.min(if DSPARK && !urgent { SUB } else { 512 })
}

// A single prompt can use more than one mixer step in its private
// scratch state. A group that lends the ring to decoding must finish
// each lane in one step. Bound the total more tightly for the main agent.
fn mixed_limit(chunk: usize, readers: usize, urgent: bool) -> usize {
    let steps = if urgent { 1 } else if readers == 1 { 2 } else { 3 };
    let per_reader = chunk.min(steps * SUB) / readers;
    if readers == 1 { per_reader } else { per_reader.min(SUB) }
}

#[test]
fn interleaved_prefill_budget() {
    assert_eq!(ssd_turn(4096, false), if DSPARK { 2048 } else { 512 });
    assert_eq!(ssd_turn(4096, true), 512);
    assert_eq!(ssd_turn(256, false), 256);
    assert_eq!(mixed_limit(16384, 1, false), 4096);
    assert_eq!(mixed_limit(16384, 3, false), SUB);
    for chunk in [SUB, 4096, 16384] {
        for n in 1..MAX_SLOTS {
            let quota = mixed_limit(chunk, n, false);
            assert!(n * quota <= chunk && (n == 1 || quota <= SUB));
            assert!(n * mixed_limit(chunk, n, true) <= SUB);
        }
    }
}

#[test]
fn draft_draws_follow_the_request() {
    let sp = Sampling { temp: 0.5, top_p: 1.0, min_p: 0.0, top_k: 0, seed: 57, penalty: Default::default() };
    let off = (0.0, [0.0; ROWS]);
    for s in [Sampling { temp: 0.0, ..sp }, Sampling { top_k: 16, ..sp }, Sampling { top_p: 0.8, ..sp }] {
        assert_eq!(draft_draws(&s, 4095), off);
    }
    let draws = draft_draws(&sp, 4095);
    if DSPARK {
        assert_eq!(draws.0, 2.0);
        for i in 0..ROWS { assert_eq!(draws.1[i], uniform(sp.seed, 4095 + i)); }
        assert_ne!(draws, draft_draws(&Sampling { seed: 58, ..sp }, 4095));
        assert_eq!(&draws.1[1..], &draft_draws(&sp, 4096).1[..ROWS - 1]);
    } else {
        assert_eq!(draws, off);
    }
}

#[test]
fn verification_row_budget() {
    assert_eq!(budgets(8, &[(1,3,0),(1,3,0)], 0)[..2], [3,3]);
    assert_eq!(budgets(8, &[(1,3,0),(1,3,1),(1,3,2)], 0)[..3], [1,2,2]);
    assert_eq!(budgets(8, &[(2,0,0),(2,0,0),(1,3,0),(1,3,0)], 0)[..4], [0,0,1,1]);
    assert_eq!(budgets(8, &[(2,0,0);4], 0), [0; MAX_SLOTS]);
    assert_eq!(budgets(8, &[(1,0,0),(1,1,0)], 0)[..2], [0,1]);
    assert_eq!(budgets(8, &[(1,3,0);7], 6)[..7], [0,0,0,0,0,0,1]);
    assert_eq!(budgets(8, &[(1,3,0);8], 7), [0; MAX_SLOTS]);
}
