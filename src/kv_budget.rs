//! Logical KV page reservations. A request can keep generating all the way
//! to its advertised limit without reserving that many pages at admission.
use crate::run::MAX_SLOTS;

#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Claim {
    turn: usize,
    limit: usize,
}

impl Claim {
    pub(super) fn new(prompt: usize, written: usize, max: usize, turn: usize, width: usize,
                      ctx: usize, page: usize) -> Self {
        let pages = |n: usize| (prompt - 1).saturating_add(n).saturating_add(width).min(ctx).div_ceil(page);
        Self { turn: pages(max.min(written.saturating_add(turn))), limit: pages(max) }
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Budget([Claim; MAX_SLOTS]);

impl Budget {
    // Charge every slot for its next turn and leave enough space for the
    // slot holding the most pages to run to completion. When that slot
    // grows the total cannot increase. Removing any slot can only reduce
    // the total. Thus a full pool always has a way to make progress.
    pub(super) fn reserved(&self) -> usize {
        let (mut sum, mut largest, mut limit) = (0, 0, 0);
        for c in self.0 {
            sum += c.turn;
            largest = largest.max(c.turn);
            limit = limit.max(c.limit);
        }
        sum - largest + limit
    }

    pub(super) fn current(&self) -> usize {
        self.0.iter().map(|c| c.turn).sum()
    }

    pub(super) fn with(mut self, slot: usize, claim: Claim) -> Self {
        self.0[slot] = claim;
        self
    }

    pub(super) fn grow(&mut self, slot: usize, claim: Claim, capacity: usize) -> bool {
        if self.0[slot].turn >= claim.turn { return true; }
        let next = self.with(slot, claim);
        if next.reserved() > capacity { return false; }
        *self = next;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_reservations() {
        let claim = |n, written, max| Claim::new(n, written, max, 512, 8, 262144, 4096);
        assert_eq!(claim(17, 0, 100).turn, 1);
        assert_eq!(claim(4090, 0, 1).turn, 2);
        let full = claim(32, 0, usize::MAX);
        assert_eq!((full.turn, full.limit), (1, 64));
        assert_eq!(claim(32, 4000, usize::MAX).turn, 2);
        assert_eq!(Claim::new(4000, 0, 512, 512, 8, 4097, 4096).turn, 2);
        let mut b = Budget::default();
        for i in 0..MAX_SLOTS { assert!(b.grow(i, full, 71)); }
        assert_eq!(b.reserved(), 71);
        assert_eq!(b.current(), 8);
        assert!(b.grow(5, claim(32, 4000, usize::MAX), 71));
        // A leader can consume the shared headroom without changing
        // the total reservation. Idle pages must still yield to it.
        assert_eq!(b.reserved(), 71);
        assert_eq!(b.current(), 9);
        assert!(!b.grow(3, claim(32, 4000, usize::MAX), 71));
        assert!(b.grow(5, claim(32, 261900, usize::MAX), 71));
        let mut b = b.with(5, Claim::default());
        assert!(b.grow(3, claim(32, 4000, usize::MAX), 71));
    }

    #[test]
    fn crowded_pool_finishes_every_request() {
        let mut state = 3919u32;
        let mut rnd = || { state = state.wrapping_mul(1664525).wrapping_add(1013904223); (state >> 16) as usize };
        for _ in 0..2000 {
            let mut b = Budget::default();
            for c in &mut b.0 {
                c.limit = 1 + rnd() % 64;
                c.turn = 1 + rnd() % c.limit;
            }
            let capacity = b.reserved();
            for _ in 0..=MAX_SLOTS * 64 {
                let mut progress = false;
                for i in 0..MAX_SLOTS {
                    let c = b.0[i];
                    if c.turn == 0 { continue; }
                    if c.turn == c.limit {
                        let old = b.reserved();
                        b = b.with(i, Claim::default());
                        assert!(b.reserved() <= old);
                        progress = true;
                    } else {
                        progress |= b.grow(i, Claim { turn: c.turn + 1, ..c }, capacity);
                    }
                }
                assert!(b.reserved() <= capacity);
                if b.reserved() == 0 { break; }
                assert!(progress);
            }
            assert_eq!(b.reserved(), 0);
        }
    }
}
