// DeepSeek V4.1 Flash on the GPU: its kernels, their buffers, and the order in which a pass (decode) and a chunk (prompt) launch them.
// Part of engine.rs, see mod.rs.
use super::args::*;
use super::table::{LAST, NONE as NO_WORD, ROWS as TABLE_ROWS};
use crate::rows::Batch as Fetched;

const KX: usize = 6;
/// Widths of a routed expert: input, middle, output.
const XI: usize = H;
const XM: usize = 2304;
const XO: usize = H;
const IMG: u32 = crate::tok::deepseek::IMG;
const LOGITS: usize = 1 << 18; // floats per row of logits, as the kernels that draw a token want it; those past the vocabulary are -inf
const AHEAD_TOKENS: usize = usize::MAX;
// A short batch of tool results can skip staging the prompt experts.
fn packed_tail_limit(_: usize) -> usize { 8 * VT }
impl Engine {
    fn swap_draft_kv(&mut self, peer: &mut Peer) {
        // All ring entries alias one state per request. select() exchanged
        // the current entry, so update the others before the ring advances.
        let state = self.state[self.ring];
        self.state.fill(state);
        std::mem::swap(&mut self.small.tap, &mut peer.dkv);
    }

    fn tap_for(&self, slot: usize) -> Ptr {
        self.peers[slot].as_ref().map_or(self.sc.tap, |p| p.dkv)
    }

    // Keep the original contiguous path for an ordinary, single request.
    fn spans(&self, pos: usize, n: usize) -> impl Iterator<Item = Span> + '_ {
        let solo = Span { slot: self.selected, offset: 0, len: n, pos, kv: self.kv_end, state: self.state[0] };
        self.packed.iter().copied().chain(self.packed.is_empty().then_some(solo))
    }

    fn join_tool_read(&self, _: &[u32], _: usize) -> bool { false }
    fn draft_group(&mut self, _: &[Lane], _: &mut [Proposal], _: &[usize; MAX_SLOTS]) -> bool { false }
    fn draft_in(&self, _: &Draft, _: Ptr, _: Ptr, _: usize, _: usize) { unreachable!("DeepSeek uses DSpark") }
}

/// The bytes that part `j` of an expert reads: of `maths::PARTS` in the first layer, then of `maths::PIECES` in the second.
fn lines(m: &Model, e: usize, j: usize) -> [(usize, usize); 2] {
    let k = m.blocks[e / EXPERTS].kind;
    let (u, d) = (k.up_at(), k.size() - k.down_at());
    let of = |n: usize, j: usize, parts: usize| (j * (n / parts), n / parts);
    if j < maths::PARTS { let (a, n) = of(u, j, maths::PARTS); [(a, n), (u + a, n)] } else { let (a, n) = of(d, j - maths::PARTS, maths::PIECES); [(k.down_at() + a, n), (0, 0)] }
}
/// Behind the table of experts: for every layer how much its gate's values usually differ from the guess, the guessed values of two
/// layers in turns.
const FORESEEN: usize = MOE * EXPERTS * 4 + 2 * VT * EXPERTS * 4;
const WARM: usize = 8; // experts of the next layer that come into the processor's caches ahead of time, at most
const WARMED: f32 = 1.0;
fn touch(m: &Model, e: usize, p: usize, j: usize) { for (a, n) in lines(m, e, j) { for i in (a..a + n).step_by(64) { unsafe { std::ptr::read_volatile((p + i) as *const u8) }; } } }
/// Bytes per token: numbers for mixing the streams, sums they are made of; all that the guess at the next layer needs.
const MIX: usize = 24 * 4;
const SUMS: usize = H / 256 * 32 * 4;
const EARLY: usize = MIX + SUMS + 2 * H * 4;
/// The threads calculate all experts of a layer in turns: some come from RAM, others from the caches, and so both are busy.
const TURNS: bool = true;
const HINT: usize = 20992; // where in a mail the guess at the next layer's experts is; 0: there is none
const SSD_CHUNK: usize = 16384; // the longest chunk of a prompt if some experts stay on the SSD
const MAX_PARTS: usize = 20; // of the staging ring while a prompt is read
const ABATCH: usize = 128; // prompt tokens per attention batch
const TOPN: usize = 2048; // tokens that a draw may choose from
const PICKS: usize = 512; // kept keys that a token attends to
const OFFER: usize = 2048 * 8; // keys in the blocks that layer 20 offers to later ones
const SHARES: bool = false;
const DRAFT_WORTH: f32 = 0.5; // a draft expert in VRAM only makes a guess better, a main one saves the CPU its work
const DRAFT_LEAVES: bool = false;
const VT: usize = 6; // most tokens in one decode pass: one real token and the guesses
const DRAFTS: usize = GT;
/// Tokens and milliseconds per pass, without and with guesses, until some have been timed; and the longest that one counts.
const PACE: [(f32, f32); 2] = [(1.0, 45.0), (2.0, 60.0)];
const SLOW: f32 = 400.0;
const RING: usize = VT + 1;
const FEW_STATES: usize = RING;
const ROOMY: usize = 0;
/// What a layer has to know of the tokens before lies in rings by position (see below): one state is enough, and going back a few tokens is free.
const ONE_STATE: bool = true;
const SHOWN: usize = 0;
const WRING: usize = 256; // positions in the ring of a layer's window; it sees 128
const PRING: usize = 16; // positions in the ring of what the compressor joins in pairs
const LAYERS: usize = BLOCKS + 3; // with the guesser's
const WINDOW: usize = WRING * HD * 2; // bytes per layer
const PAIRS: usize = PRING * 2 * HD * 4; // bytes per layer whose keys are made of pairs
const STATE: usize = LAYERS * WINDOW + 3 * PAIRS;
/// Prompt tokens that go through a half layer together, and the rings they use meanwhile: with room for them and the window before them.
const PSUB: usize = 512;
const TALL: usize = 384; // tokens from which some matrices are multiplied in groups of 256 rows
const PWIN: usize = 1024; // positions
const WINDOW_KEYS: usize = 128; // positions in the window
const DRAFT_TAPS: usize = WINDOW_KEYS * GUESS_LAYERS * H * 4;
/// Routed experts of a prompt: tokens per group and its threads, then the groups for the rows of the first and of the second layer.
const XT: (usize, u32) = (128, 256);
const XG: (u32, u32) = ((XM / 128) as u32, (H / 256) as u32);
/// Numbers per token that the query's matrices give: attention's, then the search's.
const QS: usize = 64 * HD + 32 * 128;
/// Bytes of a block of 4096 positions of context. The model itself keeps its keys in 4 bits: there is nothing to choose.
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::F16 { Ok(KV_BLOCK) } else { Err(format!("--kv {}: DeepSeek keeps its context in 4 bits by itself", kv.name())) } }
fn kv_kv_block(_: Kv) -> usize { 0 }
fn kv_kv_layer(_: Kv) -> usize { 0 }
fn kv_stage_layer(_: Kv) -> usize { 0 }
const KV_IDX_BLOCK: usize = 0;
struct SpillKernels;
impl SpillKernels { fn new(_: &Module) -> SpillKernels { SpillKernels } }

kernels! {
    d_table d_token d_copy d_flag d_stamp s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit m_sum m_pick
    d_embed d_wide d_fin d_engram d_near d_prep d_latent d_find_q d_score d_blocks k_row b_row d_attn d_route d_look d_ffn1 d_ffn2 d_merge
    g_tap g_norm g_qb g_outa g_outb g_attn g_gates g_route g_ffn1 g_meet g_ffn2 g_merge g_markov g_best
    p_wide p_fin p_near p_prep p_ring p_attn p_attn_mm p_mul_q8 p_mul_b p_mul_k p_outa p_mul_k_tall p_outa_tall p_route p_shared1 p_expert1 p_expert2 p_merge
}
batch_kernels! { g_main d_in d_qb d_outa d_mul_8192 d_mul_5120 d_mul_6144 d_gates }

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy, Default)]
struct Scratch {
    st: Ptr, u: Ptr, mix: Ptr, sums: Ptr, xr: Ptr, xa: Ptr, xs: Ptr, // the streams; a half layer's result; how streams mix; sums on the way to that; its input, normalized
    near: Ptr, nkv: Ptr, // the word table
    y: Ptr, qr: Ptr, q: Ptr, o: Ptr, oa: Ptr, // attention
    fq: Ptr, score: Ptr, bscore: Ptr, picks: Ptr, blocks: Ptr, // the search
    logits: Ptr, mid: Ptr, route: Ptr, y1: Ptr, part: Ptr, lat: Ptr, groups: Ptr, tasks: Ptr, // experts
    win: Ptr, pairs: Ptr, inter: Ptr, score_len: usize, // prompts: the rings, the experts' middle, room for scores
    list: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr, // drawing a token
    early: Ptr, // for the guess at the next layer's experts: how it mixes the streams, sums, its input
    tap: Ptr, // for the guesser: what the last three layers saw of the latest tokens, [token][3][H]
}
/// What each chat has of its own besides its state: nothing.
#[derive(Default)]
struct Own;
impl Own { fn new(_: &mut Vram) -> Own { Own } }
impl Engine {
    fn swap_own(&mut self, _: &mut Own) {}
    fn past(&self, _: &Own) -> Ptr { 0 }
}

impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram) -> Scratch {
        Scratch { route: v.get(VT * ROUTE), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(VT * 2048), vocab: v.get(VT * LOGITS * 4), token: v.get(256), list: v.get(VT * TOPN * 4), tap: v.get(DRAFT_TAPS), ..Scratch::default() }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        if c > VT {
            // Attention and experts take turns in the same memory. Their inputs are f16.
            let (sub, up) = (c.min(PSUB), |n: usize| n.next_multiple_of(4096));
            let ffn = [c * H * 2, c * EXPERTS * 4, c * XM * 2, TASKS.min(c * KX) * XM * 2, c * KX * H * 2].map(up);
            let att = [sub * H * 2, sub * 2848 * 4, sub * QR * 2, sub * QS * 4, sub * 64 * HD * 2, sub * 8192 * 2, sub * FIND_Q].map(up);
            let (a, f) = (att.iter().sum::<usize>(), ffn.iter().sum::<usize>());
            let (score, len) = (a, f.saturating_sub(a).max(80 << 20) / 36 * 8); // floats for the scores, and an eighth as many for those of blocks
            let work = get(f.max(a + (len + len / 8 + 4096) * 4));
            let place = |v: &[usize], i: usize| work + v[..i].iter().sum::<usize>() as Ptr;
            return Scratch {
                st: get(c * 4 * H * 4), u: get(c * H * 4), mix: get(c * 24 * 4), sums: get(sub * H / 256 * 32 * 4), xr: get(sub * H * 4), win: get(PWIN * HD * 2), pairs: get(PWIN * 2 * HD * 4),
                picks: get(c * PICKS * 4), blocks: get(c * 2048 * 4), groups: get(1 << 20), tasks: get(c * KX * 4 + 4096),
                lat: place(&ffn, 0), logits: place(&ffn, 1), mid: place(&ffn, 2), inter: place(&ffn, 3), part: place(&ffn, 4), xa: place(&ffn, 4),
                xs: place(&att, 0), y: place(&att, 1), qr: place(&att, 2), q: place(&att, 3), nkv: place(&att, 3), o: place(&att, 4), near: place(&att, 4), oa: place(&att, 5), fq: place(&att, 6),
                score: work + score as Ptr, bscore: work + (score + len * 4) as Ptr, score_len: len, ..self
            };
        }
        Scratch {
            st: get(c * 4 * H * 4), u: get(c * H * 4), mix: get(c * 24 * 4), sums: get(c * H / 256 * 32 * 4), xr: get(c * H * 4), xa: get(c * H * 4),
            near: get(c * 6144 * 4), nkv: get(c * 5 * H * 4),
            y: get(c * 2848 * 4), qr: get(c * QR * 4), q: get(c * QS * 4), o: get(c * 64 * HD * 4), oa: get(c * 8192 * 4),
            fq: get(c * FIND_Q), score: get(c * (ctx + 8) * 4), bscore: get(c * (ctx / 8 + 8) * 4), picks: get(c * PICKS * 4), blocks: get(c * 2048 * 4),
            logits: get(c * EXPERTS * 4), mid: get(c * XM * 4), y1: get(c * KX * XM * 4), part: get(c * KX * H * 4), early: get(EARLY * c), ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

/// The rows of the word table for the next pass or chunk. They are asked for as early as possible: a token's as soon as it is known.
const NEAR: usize = 32; // passes that may be queued at once: `feed` queues 16
const NEAR_BYTES: usize = 2 * TABLE_ROWS * 144; // per token
type Words = [u32; LAST];

fn word_history(history: &[u32], more: &[u32], i: usize, map: impl Fn(u32) -> u32) -> Words {
    std::array::from_fn(|k| {
        let Some(j) = (history.len() + i).checked_sub(k) else { return NO_WORD };
        let id = if j < history.len() { history[j] } else { more[j - history.len()] };
        map(word(id))
    })
}

#[test]
fn private_engram_history() {
    let rows = [11, 12, 21, 22, 23, 24];
    assert_eq!(word_history(&[1, 2, 3], &rows[..2], 1, |x| x), [12, 11, 3, 2]);
    assert_eq!(word_history(&[], &rows[2..], 0, |x| x), [21, NO_WORD, NO_WORD, NO_WORD]);
    assert_eq!(word_history(&[7], &rows[2..], 1, |x| x), [22, 21, 7, NO_WORD]);
    assert_eq!(word_history(&[7], &rows[2..], 3, |x| x), [24, 23, 22, 21]);
    assert_eq!(word_history(&[1 << 31], &rows[2..], 0, |x| x), [21, IMG, NO_WORD, NO_WORD]);
}

#[derive(Default)]
struct Near {
    ring: usize,                       // page-locked: rows of the last NEAR passes
    soon: Vec<(Words, Arc<Fetched>)>,  // tokens that may come
    now: Vec<Words>,                   // one lookback per row, private to its request
    big: usize,                        // page-locked: the rows of a prompt chunk, first those of the first layer for all tokens
    text: usize,                       // page-locked: whether a token of the chunk is text and not part of a picture
    more: Option<usize>,               // how many tokens follow the chunk before the state must be complete; None: every layer sees every token
    after: usize,                      // how many tokens of the chunk the layer after the present one sees
    holes: bool,                       // the last layers have not seen the newest tokens
    told: usize,                       // page-locked: the experts the guesser chose, [layer][token][3]
}
impl Near { fn new(_: &Model, chunk: usize) -> Near { Near { ring: hip::host_alloc(NEAR * VT * NEAR_BYTES, true) as usize, big: hip::host_alloc(chunk * NEAR_BYTES, true) as usize, text: hip::host_alloc(chunk * 4, true) as usize, told: hip::host_alloc(4096, true) as usize, ..Near::default() } } }
impl Engine {
    fn share_test(&self) -> Result<String, String> { Err("this model has no kernels that read experts from RAM".into()) }
    fn words(&self, history: &[u32], more: &[u32], i: usize) -> Words {
        word_history(history, more, i, |t| if t == IMG { NO_WORD } else { self.m.table.word(t) })
    }
    /// Fetch each Engram row from its own prompt, even for adjacent lanes.
    fn each_word(&self, ids: &[u32], mut f: impl FnMut(Words)) {
        for r in self.spans(self.tokens.len(), ids.len()) {
            let history = self.peers[r.slot].as_ref().map_or(&self.tokens, |p| &p.tokens);
            debug_assert_eq!(history.len(), r.pos);
            let more = &ids[r.offset..r.offset + r.len];
            for i in 0..r.len { f(self.words(history, more, i)); }
        }
    }
    /// Whether every token must be known before its pass is queued.
    fn step_by_step(&self) -> bool { true }
    /// These tokens probably follow: the rows of the last one are fetched already.
    fn soon(&mut self, more: &[u32]) { if !more.is_empty() { let w = self.words(&self.tokens, more, more.len() - 1); self.ask(w); } }
    fn ask(&mut self, w: Words) {
        if self.near.soon.iter().any(|x| x.0 == w) { return; }
        let b = self.m.rows.fetch(self.m.table.rows_of(w).as_flattened(), None);
        self.near.soon.push((w, b));
    }
    fn now_too(&mut self, _: &[u32]) {} // for `together`, see `shares`
    /// The tokens of the next pass.
    fn now(&mut self, ids: &[u32]) {
        let mut now = std::mem::take(&mut self.near.now);
        now.clear();
        self.each_word(ids, |w| now.push(w));
        for &w in &now { self.ask(w); }
        self.near.now = now;
    }
    /// Waits for the rows of a pass; where the GPU finds them: those of the first layer for all tokens, then those of the second.
    fn near_pass(&self, n: usize) -> Ptr {
        let to = self.near.ring + self.step as usize % NEAR * VT * NEAR_BYTES;
        assert!(self.near.now.len() == n);
        for i in 0..n {
            let w = self.near.now[i];
            let b = &self.near.soon.iter().find(|x| x.0 == w).expect("asked for in `now`").1;
            for (l, x) in b.own().chunks_exact(NEAR_BYTES / 2).enumerate() { unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), (to + (l * VT + i) * NEAR_BYTES / 2) as *mut u8, x.len()) }; }
        }
        to as Ptr
    }
    /// After a pass: what was asked for and did not come true is forgotten (the cache keeps the rows).
    fn near_over(&mut self) { let n = self.near.soon.len(); if n > 24 { self.near.soon.drain(..n - 12); } }
    fn near_next(&mut self, _: &[u32], more: Option<usize>) { self.near.more = more; }
    /// Whether the state has all that the next tokens need.
    fn complete(&self) -> bool { !self.near.holes }
    fn tokens_after(&self, _: usize) -> usize { self.near.after }
    /// Begins to fetch the rows of a chunk: those of the first layer, those of the second.
    fn near_chunk(&self, ids: &[u32]) -> [(Ptr, Arc<Fetched>); 2] {
        let n = ids.len();
        let mut rows: [Vec<u32>; 2] = [Vec::with_capacity(n * TABLE_ROWS), Vec::with_capacity(n * TABLE_ROWS)];
        self.each_word(ids, |w| {
            let r = self.m.table.rows_of(w);
            for l in 0..2 { rows[l].extend_from_slice(&r[l]); }
        });
        std::array::from_fn(|l| { let to = self.near.big + l * n * NEAR_BYTES / 2; (to as Ptr, self.m.rows.fetch(&rows[l], Some(to as *mut u8))) })
    }
}

impl Engine {
    fn run_experts(&self, layer: usize, b: &Batch, (_, th, first, second): (usize, u32, Kernel, Kernel)) {
        let (sc, n) = (&self.sc, (b.g1 - b.g0) as u32);
        let x = ExpertArgs { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, x: sc.lat, inter: sc.inter, part: sc.part, kind: self.m.blocks[layer].kind.number(), pad: 0 };
        self.main.launch(first, (XG.0, n), th, &x);
        self.main.launch(second, (XG.1, n), th, &x);
    }
    fn expert_shape(&self, _: usize) -> (usize, u32, Kernel, Kernel) { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    /// `n` rows of a matrix times the f16 inputs of `t` tokens; results are FP32, except those of p_outa.
    fn gemm(&self, kernel: Kernel, w: Ptr, (k, n): (usize, usize), x: Ptr, y: Ptr, t: usize, stride: usize) {
        if n == 0 { return; }
        // groups of 256 rows fetch the inputs half as often: faster for these two, on the chip it was measured on
        let tall = if t >= TALL && hip::gpu().chip == "gfx1100" && !hip::gpu().rdna4() && !hip::gpu().rdna2() { if kernel == self.k.p_mul_k && k == QR { Some(self.k.p_mul_k_tall) } else if kernel == self.k.p_outa { Some(self.k.p_outa_tall) } else { None } } else { None };
        let (g, rows) = hip::tiles(t, if tall.is_some() { n.div_ceil(2) } else { n });
        let (kernel, lanes) = tall.map_or((kernel, 128), |k| (k, 256));
        self.main.launch(kernel, g, lanes, &PMulArgs { w, x, y, t: t as i32, k: k as i32, n: n as i32, stride: stride as i32, rows: rows as i32, pad: 0 });
    }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let (k, th, stride) = match m.k { 5120 => (self.kt.d_mul_5120, 160, if m.n == VOCAB { LOGITS } else { m.n }), 6144 => (self.kt.d_mul_6144, 192, m.n), 8192 => (self.kt.d_mul_8192, 256, m.n), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, 4), 1), th, &MulArgs { w: m.w, x, y, n: m.n as i32, stride: stride as i32 });
    }
    /// The best tokens of `t` rows of logits, for a draw.
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(n0 + inc * (t - 1), 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }
    fn window(state: Ptr, layer: usize) -> Ptr { state + (layer * WINDOW) as Ptr }
    fn pairs_of(state: Ptr, source: usize) -> Ptr { state + (LAYERS * WINDOW + source * PAIRS) as Ptr }
    /// Where a pass leaves what a guesser wants to see of the model.
    fn for_draft(&self) -> Ptr { self.sc.tap }
    /// One pass serves one chat: several take turns.
    fn shares(&self) -> bool { false }
    /// Gives the last half layer's result to the streams, and leaves the next one's input in sc.xa. `how`: see WideArgs.
    fn half(&self, how: i32, n: usize, h: &Half) {
        let (s, sc, tn) = (self.main, &self.sc, n as u32);
        s.launch(self.k.d_wide, ((H / 256) as u32, tn), 256, &WideArgs { st: sc.st, u: sc.u, mix: sc.mix, func: h.func, x: sc.xr, part: sc.sums, how, t: n as i32 });
        s.launch(self.k.d_fin, (tn, 1), 256, &FinArgs { part: sc.sums, scale: h.scale, base: h.base, mix: sc.mix, x: sc.xr, norm: h.norm, y: sc.xa });
    }
    /// The 40 layers for `n` tokens; their final hidden states land in sc.xa.
    fn graph(&self, ids: Ptr, pos: usize, n: usize, _: Option<&Rows>) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, i, tn, end) = (self.step, n - 1, n as u32, pos + n);
        s.launch(k.d_embed, (tn, 1), 160, &EmbedArgs { table: m.embed_dev, ids, u: sc.u });
        let (mut how, mut near) = (1, 0);
        self.stamp("between passes");
        let mut chosen = [(0, 0); VT]; // each request keeps the results of its last search
        for (b, blk) in m.blocks.iter().enumerate() {
            // the GPU has nothing else to do: it gets the first layers at once, and works while the words are fetched
            if matches!(b, 1 | 4 | 12) { self.flush(); }
            if let Some((w, gate)) = &blk.table {
                if near == 0 { near = self.near_pass(n); }
                let at = TABLES.iter().position(|&t| t == b).unwrap();
                s.launch(k.d_near, (tn, 1), 192, &NearArgs { rows: near + (at * VT * NEAR_BYTES / 2) as Ptr, y: sc.near });
                self.gemv(w, sc.near, sc.nkv, n);
                s.launch(k.d_engram, (tn, 1), 256, &EngramArgs { st: sc.st, u: sc.u, mix: sc.mix, kv: sc.nkv, gate: *gate, on: 0, how, pad: 0 });
                how = 2;
                self.stamp("word table");
            }
            self.half(how, n, &blk.attn);
            if m.draft.is_some() && b >= BLOCKS - GUESS_LAYERS {
                for r in self.spans(pos, n) {
                    s.launch(k.g_tap, (r.len as u32, 1), 256, &TapArgs { st: sc.st + (r.offset * 4 * H * 4) as Ptr, y: self.tap_for(r.slot), at: (b + GUESS_LAYERS - BLOCKS) as i32, pad: 0 });
                }
            }
            how = 0;
            self.stamp("streams");
            self.attention(blk, b, pos, n, &mut chosen);
            self.stamp("attention");
            self.half(how, n, &blk.ffn);
            self.stamp("streams");
            s.launch(kt.d_gates[i], ((EXPERTS / 4 + XM / 2) as u32, 1), 160, &GateArgs { gate: blk.gate, w: blk.shared[0].w, x: sc.xa, logits: sc.logits, mid: sc.mid });
            let seq = seq_of(step, b);
            s.launch(k.d_route, (tn, 1), 32, &RouteArgs { logits: sc.logits, bias: blk.bias, x: sc.xa, table: self.table + (b * EXPERTS * 4) as Ptr, route: sc.route, mail: p(self.mails) + (b * VT * MAIL) as Ptr, seq, batch: tn });
            self.stamp("router");
            self.foresee(b, n, seq);
            self.stamp("look-ahead");
            let f = FfnArgs { arena: self.arena, route: sc.route, x: sc.xa, y: sc.y1, w: blk.shared[1].w, mid: sc.mid, u: sc.u, slot: 4096, kind: blk.kind.number(), t: n as i32 };
            s.launch(k.d_ffn1, (tn * (KX * XM / 2) as u32, 1), 160, &f);
            s.launch(k.d_ffn2, (tn * ((KX + 1) * H / 16) as u32, 1), 288, &FfnArgs { x: sc.y1, y: sc.part, ..f });
            self.stamp("experts in VRAM");
            s.launch(k.d_merge, (tn, 1), 256, &MergeArgs { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (b * 64) as Ptr, cpu: p(self.replies) + (b * VT * XO * 4) as Ptr, u: sc.u, seq, pad: 0 });
            self.stamp("waiting for the CPU");
        }
        let _ = end;
        self.half(how, n, &Half { func: 0, scale: 0, base: 0, norm: m.norm });
    }
    /// Which experts will the layer after `b` choose? Its gate looks at the streams as they are now, before `b`'s own experts and the next
    /// attention, mixed the way that layer mixes them, and what is still to come usually changes is added. Launched right after the letter
    /// to the processor, when the GPU would soon wait for it anyway.
    fn foresee(&self, b: usize, n: usize, seq: u32) {
        let (k, s, sc, m, tn) = (self.k, self.main, &self.sc, &self.m, n as u32);
        let Some(x) = m.blocks.get(b + 1) else { return };
        let at = |b: usize| { let at = self.table + (ALL * 4) as Ptr; (at + (b * EXPERTS * 4) as Ptr, at + ((MOE + b % 2 * VT) * EXPERTS * 4) as Ptr) };
        let ((diff, was), (next, now)) = (at(b), at(b + 1));
        let (mix, sums, raw) = (sc.early, sc.early + (VT * MIX) as Ptr, sc.early + (VT * (MIX + SUMS)) as Ptr);
        let xa = raw + (VT * H * 4) as Ptr;
        let w = WideArgs { st: sc.st, u: 0, mix: sc.mix, func: x.attn.func, x: raw, part: sums, how: 2, t: n as i32 };
        s.launch(k.d_wide, ((H / 256) as u32, tn), 256, &w);
        s.launch(k.d_fin, (tn, 1), 256, &FinArgs { part: sums, scale: x.attn.scale, base: x.attn.base, mix, x: raw, norm: x.attn.norm, y: xa });
        s.launch(k.d_wide, ((H / 256) as u32, tn), 256, &WideArgs { mix, func: 0, ..w });
        s.launch(k.d_fin, (tn, 1), 256, &FinArgs { part: sums, scale: 0, base: 0, mix, x: raw, norm: x.ffn.norm, y: xa });
        s.launch(self.kt.d_gates[n - 1], ((EXPERTS / 4) as u32, 1), 160, &GateArgs { gate: x.gate, w: 0, x: xa, logits: now, mid: 0 });
        s.launch(k.d_look, (tn, 1), 32, &LookArgs { logits: sc.logits, was: if b > 0 { was } else { 0 }, diff, now, next, bias: x.bias, mail: p(self.mails) + (b * VT * MAIL) as Ptr, seq, rate: 0.03 });
    }
    /// Attention of layer `b` for the `n` tokens whose inputs are in sc.xa; the result goes to sc.u.
    fn attention(&self, blk: &Block, b: usize, pos: usize, n: usize, chosen: &mut [(Ptr, Ptr); VT]) {
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let i = n - 1;
        let (turns, stride) = (self.m.turns[(b >= SOURCES[0].0) as usize], blk.stride as i32);
        let [a, more] = blk.first;
        s.launch(kt.d_in[i], (groups(a.n as usize, 4) + groups(more.n as usize, 4), 1), 160, &InArgs { a, b: more, x: sc.xa, y: sc.y, stride, pad: 0 });
        let own = blk.source.map(|x| (x, blk.keys.unwrap()));
        let div = blk.keys.map_or(1, |i| SOURCES[i].1);
        // Share the large projections. Run the position-dependent work
        // against the private window, page map and offsets of each lane.
        for r in self.spans(pos, n) {
            let (pos, tn, end) = (r.pos, r.len as u32, r.pos + r.len);
            let y = sc.y + (r.offset * blk.stride * 4) as Ptr;
            let qr = sc.qr + (r.offset * QR * 4) as Ptr;
            let win = Self::window(r.state, b);
            s.launch(k.d_prep, (tn, 1), 256, &PrepArgs { y, qn: blk.qn, kn: blk.kn, turns, qr, win, pairs: own.filter(|_| div == 2).map_or(0, |o| Self::pairs_of(r.state, o.1)), pos: pos as i32, stride, ring: WRING as i32 - 1, pring: PRING as i32 - 1 });
            if let Some((x, src)) = own {
                let first = pos / div; // the keys that these tokens complete
                if end / div > first { s.launch(k.d_latent, ((end / div - first) as u32, 1), 256, &LatentArgs { y, pairs: Self::pairs_of(r.state, src.min(2)), norm: x.norm, find: x.find, fnorm: x.fnorm, turns, end: r.kv, src: src as i32, first: first as i32, pos: pos as i32, stride, pring: PRING as i32 - 1, pad: 0 }); }
            }
        }
        let [a, more] = blk.query;
        s.launch(kt.d_qb[i], (groups(a.n as usize, 16) + groups(more.n as usize, 16), 1), 160, &InArgs { a, b: more, x: sc.qr, y: sc.q, stride: QS as i32, pad: 0 });
        for (r, chosen) in self.spans(pos, n).zip(chosen.iter_mut()) {
            let (pos, tn, end) = (r.pos, r.len as u32, r.pos + r.len);
            let win = Self::window(r.state, b);
            let y = sc.y + (r.offset * blk.stride * 4) as Ptr;
            let q = sc.q + (r.offset * QS * 4) as Ptr;
            let o = sc.o + (r.offset * 64 * HD * 4) as Ptr;
            let picks = sc.picks + (r.offset * PICKS * 4) as Ptr;
            let blocks = sc.blocks + (r.offset * 2048 * 4) as Ptr;
            let src = blk.keys.map_or(-1, |i| i as i32);
            let keys = if src < 0 { 0 } else { end / div };
            if blk.finds {
                *chosen = (0, 0);
                if keys > PICKS {
                    let later = b > OFFERS;
                    let row = if later { keys.min(OFFER) } else { keys }.next_multiple_of(8);
                    s.launch(k.d_find_q, (tn, 1), 256, &FindArgs { q: q + (64 * HD * 4) as Ptr, w: y + ((blk.stride - 32) * 4) as Ptr, turns, out: sc.fq, pos: pos as i32, stride: QS as i32, wstride: stride, pad: 0 });
                    let a = ScoreArgs { end: r.kv, q: sc.fq, blocks: if later { blocks } else { 0 }, score: sc.score, src, n0: pos as i32 + 1, div: div as i32, stride: row as i32 };
                    s.launch(k.d_score, (groups(row, 256), tn), 64, &a);
                    // among more blocks than there is room for, every row is full
                    let (n0, inc, level) = if later && keys > OFFER { (OFFER, 0, 1) } else { (pos + 1, 1, div) };
                    let t = Top { v: sc.score, hist: 0, meta: 0, cnt: 0, out: picks, stride: row as i32, n0: n0 as i32, inc, level: level as i32 };
                    s.launch(k.k_row, (tn, 1), 256, &t);
                    *chosen = (picks, a.blocks);
                    if b == OFFERS {
                        let nb = row / 8;
                        s.launch(k.d_blocks, (groups(nb, 256), tn), 256, &ScoreArgs { blocks: sc.bscore, ..a });
                        s.launch(k.b_row, (tn, 1), 256, &Top { v: sc.bscore, out: blocks, stride: nb as i32, n0: pos as i32 + 8, inc: 1, level: 8, ..t });
                    }
                }
            }
            s.launch(k.d_attn, (16, tn), 160, &AttnArgs { q, win, end: r.kv, list: if src < 0 { 0 } else { chosen.0 }, blocks: if src < 0 { 0 } else { chosen.1 }, sink: blk.sinks, turns, o, src, pos: pos as i32, n0: pos as i32 + 1, div: div as i32, stride: QS as i32, ring: WRING as i32 - 1 });
        }
        s.launch(kt.d_outa[i], (groups(blk.outa.n, 4), 1), 128, &MulArgs { w: blk.outa.w, x: sc.o, y: sc.oa, n: blk.outa.n as i32, stride: blk.outa.n as i32 });
        self.gemv(&blk.outb, sc.oa, sc.u, n);
    }
    /// What the guesser's layers keep of `n` tokens from position `pos` on, whose traces lie in sc.tap: a key each, for its windows.
    fn guesser_keys(&self, d: &Draft, n: usize, pos: usize, state: Ptr, tap: Ptr) {
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        for o in (0..n).step_by(VT) {
            let c = VT.min(n - o);
            s.launch(kt.g_main[c - 1], (groups(H, 4), 1), 480, &MulArgs { w: d.main, x: tap + (o * GUESS_LAYERS * H * 4) as Ptr, y: sc.near, n: H as i32, stride: H as i32 });
            s.launch(k.g_norm, (c as u32, 1), 256, &GNormArgs { x: sc.near, w: d.main_norm, y: sc.near });
            for (i, b) in d.blocks.iter().enumerate() {
                s.launch(kt.d_in[c - 1], (groups(HD, 4), 1), 160, &InArgs { a: Part::default(), b: b.first[1], x: sc.near, y: sc.y, stride: (QR + HD) as i32, pad: 0 });
                s.launch(k.d_prep, (c as u32, 1), 256, &PrepArgs { y: sc.y, qn: b.qn, kn: b.kn, turns: self.m.turns[0], qr: 0, win: Self::window(state, BLOCKS + i), pairs: 0, pos: (pos + o) as i32, stride: (QR + HD) as i32, ring: WRING as i32 - 1, pring: 0 });
            }
        }
    }
    /// Only NemoChonk's draft head keeps words of earlier chats.
    fn forget(&mut self) {}
    /// Before a pass with guesses from the text: the guesser still has to see the tokens of the last pass.
    fn draft_catch_up(&mut self, _: u32) {
        let m = self.m.clone();
        if let (Some(d), n @ 1..) = (&m.draft, self.last_n) { self.guesser_keys(d, n, self.tokens.len() - n, self.state[0], self.sc.tap); }
    }
    /// Guesses the tokens after `input`, all in one go, and keeps as many as are likely enough to be right together.
    /// Returns where the pass finds [input, guesses], and the guesses with the guesser's own confidence.
    /// `luck`: what one divides the scores by, or 0 if the model's own draw is another; and the random number of each position's draw.
    fn draft(&mut self, input: u32, most: usize, luck: (f32, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        let d = m.draft.as_ref().unwrap();
        self.stamp("drawing, and between passes");
        self.draft_catch_up(input);
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (pos, tn, gid) = (self.tokens.len(), GT as u32, sc.token + 64);
        s.launch(k.d_token, (1, 1), 1, &TokenA { token: gid, v: input });
        unsafe { for i in 0..GT { *self.h_ids.add(i) = if i == 0 { input } else { crate::tok::deepseek::SYSTEM }; } } // what stands for a word to be guessed
        s.launch(k.d_embed, (tn, 1), 160, &EmbedArgs { table: m.embed_dev, ids: p(self.h_ids), u: sc.u });
        for (i, b) in d.blocks.iter().enumerate() {
            self.half((i == 0) as i32, GT, &b.attn);
            let (stride, win) = ((QR + HD) as i32, Self::window(self.state[0], BLOCKS + i));
            let [first, key] = b.first;
            s.launch(kt.d_in[GT - 1], (groups(QR, 4) + groups(HD, 4), 1), 160, &InArgs { a: first, b: key, x: sc.xa, y: sc.y, stride, pad: 0 });
            s.launch(k.d_prep, (tn, 1), 256, &PrepArgs { y: sc.y, qn: b.qn, kn: b.kn, turns: m.turns[0], qr: sc.qr, win, pairs: 0, pos: pos as i32, stride, ring: WRING as i32 - 1, pring: 0 });
            s.launch(k.g_qb, (groups(64 * HD, 16), 1), 160, &MulArgs { w: b.query, x: sc.qr, y: sc.q, n: (64 * HD) as i32, stride: (64 * HD) as i32 });
            s.launch(k.g_attn, (16, tn), 128, &AttnArgs { q: sc.q, win, end: 0, list: 0, blocks: 0, sink: b.sinks, turns: m.turns[0], o: sc.o, src: -1, pos: pos as i32, n0: pos as i32 - WINDOW_KEYS as i32, div: 1, stride: (64 * HD) as i32, ring: WRING as i32 - 1 });
            s.launch(k.g_outa, (groups(8192, 4), 1), 128, &MulArgs { w: b.outa, x: sc.o, y: sc.oa, n: 8192, stride: 8192 });
            s.launch(k.g_outb, (groups(H, 4), 1), 256, &MulArgs { w: b.outb, x: sc.oa, y: sc.u, n: H as i32, stride: H as i32 });
            self.half(0, GT, &b.ffn);
            s.launch(k.g_gates, ((GE / 4 + XM / 2) as u32, 1), 160, &GateArgs { gate: b.gate, w: b.shared[0], x: sc.xa, logits: sc.logits, mid: sc.mid });
            s.launch(k.g_route, (tn, 1), 32, &GRouteArgs { logits: sc.logits, bias: b.bias, table: b.table, route: sc.route, told: (self.near.told + i * GT * GX * 4) as Ptr });
            let f = GFfnArgs { arena: d.experts, route: sc.route, x: sc.xa, y: sc.y1, w: b.shared[1], mid: sc.mid, u: sc.u };
            let all = GT * GX;
            s.launch(k.g_ffn1, ((all * XM / 2) as u32, 1), 32, &f);
            s.launch(k.g_meet, (all as u32, 1), 256, &GFfnArgs { x: sc.y1, y: sc.nkv, ..f });
            s.launch(k.g_ffn2, (((1 + all) * H / 16) as u32, 1), 288, &GFfnArgs { x: sc.nkv, y: sc.part, ..f });
            s.launch(k.g_merge, (tn, 1), 256, &GFfnArgs { x: sc.part, ..f });
        }
        self.half(0, GT, &Half { func: 0, scale: 0, base: 0, norm: d.norm });
        self.gemv(&m.head, sc.xa, sc.vocab, GT);
        for i in 0..most {
            let host = self.guess_at(i);
            unsafe { (*(host as *const AtomicU32)).store(u32::MAX, Release); }
            let a = MarkovArgs { logits: sc.vocab + (i * LOGITS * 4) as Ptr, w2: d.w2, w1: d.w1, conf: d.conf, x: sc.xr + (i * H * 4) as Ptr, token: gid + (i * 4) as Ptr, part: sc.red, host: p(host), inv_temp: luck.0, u: luck.1[i] };
            s.launch(k.g_markov, (groups(VOCAB, MROWS), 1), 256, &a);
            s.launch(k.g_best, (1, 1), 256, &a);
        }
        self.stamp("guesser");
        self.flush();
        let (mut out, mut all, mut on) = (vec![], 1.0, true);
        for i in 0..most {
            let host = unsafe { &*(self.guess_at(i) as *const [AtomicU32; 3]) };
            spin(|| host[0].load(Acquire) != u32::MAX);
            let (token, sure) = (host[0].load(Acquire), 1.0 / (1.0 + (-f32::from_bits(host[2].load(Acquire))).exp()));
            all *= self.trust[i][bin(sure)];
            on &= i == 0 || all >= self.opt.bar;
            if on { out.push((token, sure)); }
        }
        (gid, out)
    }
    fn prompt_pairs(&mut self, _: &[u32], _: usize, _: usize) {
        // A prefill already wrote the draft windows. Don't submit old
        // decode taps a second time when this lane resumes.
        self.last_n = 0;
        for r in self.packed.iter().skip(1) { self.peers[r.slot].as_mut().unwrap().last_n = 0; }
    }
    fn profile_decode(&mut self) { println!("no timings of single kernels for this model"); }
    pub fn profile_prefill(&mut self) {}
    pub fn verify_indexer(&self) -> Result<String, String> { Ok("see deepseek-test".into()) }
    fn restored(&self) {}
    fn turned(&mut self) {}
    /// After a chunk that every layer saw: the final hidden states of all its tokens go to sc.xa.
    fn hidden(&self, t: usize) {
        for o in (0..t).step_by(PSUB) { self.half_many(0, o, PSUB.min(t - o), &Half { func: 0, scale: 0, base: 0, norm: self.m.norm }, self.k.d_fin, self.sc.xa + (o * H * 4) as Ptr); }
    }
    /// `half` for the `n` tokens of a chunk from `o` on.
    fn half_many(&self, how: i32, o: usize, n: usize, h: &Half, fin: Kernel, y: Ptr) {
        let (s, sc) = (self.main, &self.sc);
        let mix = sc.mix + (o * 24 * 4) as Ptr;
        s.launch(self.k.p_wide, ((H / 256) as u32, groups(n, 16)), 256, &WideArgs { st: sc.st + (o * 4 * H * 4) as Ptr, u: sc.u + (o * H * 4) as Ptr, mix, func: h.func, x: sc.xr, part: sc.sums, how, t: n as i32 });
        s.launch(fin, (n as u32, 1), 256, &FinArgs { part: sc.sums, scale: h.scale, base: h.base, mix, x: sc.xr, norm: h.norm, y });
    }
    /// Puts what the picture reader saw where the words of the pictures' tokens would be, in a chunk from `pos` on. Returns which tokens are text,
    /// or 0 if all are: pictures take nothing from the word table, and choose their experts with a bias of their own.
    fn place_pictures(&self, ids: &[u32], pos: usize) -> Ptr {
        if !ids.iter().any(|t| t >> 31 == 1) { return 0; }
        for (i, t) in ids.iter().enumerate() { unsafe { *(self.near.text as *mut u32).add(i) = (t >> 31 == 0) as u32 }; }
        for (at, p) in &self.pictures {
            let (from, to) = (pos.max(*at), (pos + ids.len()).min(at + p.tokens()));
            if from < to { self.main.copy_h2d(self.sc.u + ((from - pos) * H * 4) as Ptr, p.seen().expect("read before the prompt")[(from - at) * H..].as_ptr() as _, (to - from) * H * 4); }
        }
        self.main.sync();
        self.near.text as Ptr
    }
    /// Reads a chunk. A layer from 21 on hands on nothing but the keys of its window, 128 positions; so all that the tokens after a chunk need
    /// of the last layers is a short piece of its end, the shorter the later the layer. The rest is not computed: nobody would ever see it.
    fn chunk(&mut self, ids: &[u32], _shared: usize, turns: Option<&mut Turns>) {
        let m = self.m.clone();
        let (t, pos, k, s) = (ids.len(), self.tokens.len(), self.k, self.main);
        let (host0, read0) = (Instant::now(), self.svc.fetch.count.load(Relaxed));
        // the first token that goes all the way through layer b; the layer after it sees the same ones
        // A single prompt in the slot scheduler needs the same final
        // windows as a standalone prompt. Some(0) keeps a complete state
        // at this boundary, so the slot can be paused or reused. A packed
        // prompt has several different ends. It still needs every row,
        // as do callers collecting the logits of earlier positions.
        let more = self.near.more.or_else(|| (turns.is_some() && self.packed.is_empty()).then_some(0));
        let whole = move |b: usize| match more { Some(r) if b >= OFFERS => (t + r).saturating_sub(WINDOW_KEYS * (BLOCKS - 1 - b)).min(t), _ => 0 };
        self.near.holes = more.is_some_and(|r| r > 0);
        let rows = self.near_chunk(ids);
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        s.launch(k.d_embed, (t as u32, 1), 160, &EmbedArgs { table: m.embed_dev, ids: p(self.h_ids), u: self.sc.u });
        let text = self.place_pictures(ids, pos);
        debug_assert!(self.packed.is_empty() || more.is_none() && text == 0);
        self.flush();
        let spans: Vec<_> = self.spans(pos, t).collect();
        #[cfg(target_os = "linux")]
        let sustained = t >= PSUB && spans.iter().any(|r| r.pos + r.len > 65536);
        #[cfg(target_os = "linux")]
        let scan = sustained && spans.iter().any(|r| r.pos + r.len > 262144);
        #[cfg(target_os = "linux")]
        let mut pacing = self.hotspot.take();
        let mut how = 1;
        for (b, blk) in m.blocks.iter().enumerate() {
            let (from, full) = (if b == 0 { 0 } else { whole(b - 1) }, whole(b));
            if from >= t { break; }
            let near = blk.table.map(|x| { let (at, f) = &rows[TABLES.iter().position(|&l| l == b).unwrap()]; f.wait(); (x, *at) });
            // Only the temporary ring is shared. Restore and write back the
            // correct lane around its attention, then route all rows together.
            for &r in &spans {
                if r.pos + from < WINDOW_KEYS {
                    s.zero(self.sc.win + ((PWIN - WINDOW_KEYS) * HD * 2) as Ptr, WINDOW_KEYS * HD * 2);
                }
                self.rings(b, blk, r.state, r.pos + from, true);
                for start in (from..r.len).step_by(PSUB) {
                    let o = r.offset + start;
                    let (n, sc) = (PSUB.min(r.len - start), &self.sc);
                    let mut how = how;
                    if let Some(((w, gate), at)) = near {
                        s.launch(k.p_near, (n as u32, 1), 192, &NearArgs { rows: at + (o * NEAR_BYTES / 2) as Ptr, y: sc.near });
                        self.gemm(k.p_mul_k, w.w, (w.k, w.n), sc.near, sc.nkv, n, w.n);
                        s.launch(k.d_engram, (n as u32, 1), 256, &EngramArgs { st: sc.st + (o * 4 * H * 4) as Ptr, u: sc.u + (o * H * 4) as Ptr, mix: sc.mix + (o * 24 * 4) as Ptr, kv: sc.nkv, gate, on: if text == 0 { 0 } else { text + (o * 4) as Ptr }, how, pad: 0 });
                        how = 2;
                    }
                    self.half_many(how, o, n, &blk.attn, k.p_fin, sc.xs);
                    self.stamp("streams");
                    self.look(blk, b, r, o, n, full.saturating_sub(start).min(n), || {
                        #[cfg(target_os = "linux")]
                        if scan {
                            if let Some(pacer) = &mut pacing { pacer.tick_scan(s); }
                        }
                    });
                    // Long contexts scan many more keys. A full layer can
                    // now outlast the controller's sampling interval. Bound
                    // queued attention work and measure after it runs.
                    #[cfg(target_os = "linux")]
                    if let Some(pacer) = &mut pacing {
                        if scan { pacer.tick_scan(s); }
                        else if sustained && (start + n == r.len || (start + n - from) % (2 * PSUB) == 0) {
                            s.sync();
                            pacer.tick_at_most(s, 70.0);
                        }
                    }
                }
                self.rings(b, blk, r.state, r.pos + r.len, false);
                if let (Some(d), Some(i)) = (&m.draft, (b + GUESS_LAYERS).checked_sub(BLOCKS)) {
                    // the guesser looks at the last 128 positions
                    let lo = whole(BLOCKS - 2).max(r.len.saturating_sub(WINDOW_KEYS));
                    if lo < r.len {
                        let tap = self.tap_for(r.slot);
                        s.launch(k.g_tap, ((r.len - lo) as u32, 1), 256, &TapArgs { st: self.sc.st + ((r.offset + lo) * 4 * H * 4) as Ptr, y: tap, at: i as i32, pad: 0 });
                        if b + 1 == BLOCKS { self.guesser_keys(d, r.len - lo, r.pos + lo, r.state, tap); }
                    }
                }
            }
            self.flush();
            how = 0;
            if full >= t { break; }
            let n = t - full;
            for o in (full..t).step_by(PSUB) { self.half_many(0, o, PSUB.min(t - o), &blk.ffn, k.p_fin, self.sc.lat + ((o - full) * H * 2) as Ptr); }
            self.stamp("streams");
            let sc = &self.sc;
            self.gemm(k.p_mul_b, blk.gate, (H, EXPERTS), sc.lat, sc.logits, n, EXPERTS);
            let mut o = 0;
            for run in ids[full..].chunk_by(|a, b| a >> 31 == b >> 31) {
                let (bias, at) = (if run[0] >> 31 == 1 { blk.bias_pictures } else { blk.bias }, (o * KX * 4) as Ptr);
                s.launch(k.p_route, (run.len() as u32, 1), 32, &PRouteArgs { logits: sc.logits + (o * EXPERTS * 4) as Ptr, bias, ids: p(self.h_route) + at, wts: p(self.h_wts) + at });
                o += run.len();
            }
            self.lat_to_ram(n);
            self.stamp("router, route");
            let seq = self.signal();
            self.flush();
            let (sc, u) = (&self.sc, self.sc.u + (full * H * 4) as Ptr);
            s.launch(k.p_shared1, ((XM / 64) as u32, groups(n, 128)), 128, &PSharedArgs { w: blk.shared[0].w, x: sc.lat, y: sc.mid, t: n as i32, pad: 0 });
            self.gemm(k.p_mul_k, blk.shared[1].w, (XM, H), sc.mid, u, n, H);
            self.stamp("shared expert");
            self.flush();
            self.near.after = t - whole(b);
            if b + 1 < BLOCKS { self.near.after = t - whole(b + 1); }
            let cpu = self.experts(b, n, seq);
            self.stamp("waiting for the CPU's experts");
            s.launch(k.p_merge, (n as u32, 1), 256, &PMergeArgs { wts: p(self.h_wts), on: p(self.h_on), part: self.sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, u });
            self.stamp("sum of the experts");
            #[cfg(target_os = "linux")]
            if let Some(pacer) = &mut pacing {
                if scan { pacer.tick_scan(s); }
                else if sustained { pacer.tick_at_most(s, 70.0); }
                else { pacer.tick(s); }
            }
        }
        #[cfg(target_os = "linux")]
        { self.hotspot = pacing; }
        s.sync();
        if stamps().is_some() { println!("{} experts from the SSD", self.svc.fetch.count.load(Relaxed) - read0); }
        self.report_stamps(t, host0.elapsed().as_secs_f64());
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }
    /// Before a chunk the end of a layer's rings goes into larger ones, and after it theirs comes back.
    fn rings(&self, b: usize, blk: &Block, state: Ptr, pos: usize, there: bool) {
        let own = blk.source.and(blk.keys).filter(|&i| SOURCES[i].1 == 2);
        for (small, big, len, bytes) in [(Some(Self::window(state, b)), self.sc.win, WRING, HD * 2), (own.map(|i| Self::pairs_of(state, i)), self.sc.pairs, PRING, 2 * HD * 4)] {
            let Some(small) = small else { continue };
            let n = len.min(pos);
            if n == 0 { continue; }
            let (from, to, fring, tring) = if there { (small, big, len, PWIN) } else { (big, small, PWIN, len) };
            self.main.launch(self.k.p_ring, (n as u32, (bytes / 1024) as u32), 256, &RingArgs { from, to, fring: fring as i32 - 1, tring: tring as i32 - 1, pos: (pos - n) as i32, words: (bytes / 4) as i32 });
        }
    }
    /// Attention for the `n` tokens of a chunk from `o` on, whose inputs are in sc.xs; the chunk begins at `pos`. The first `skip` only leave
    /// their keys, the results of the others go to sc.u.
    fn look(&self, blk: &Block, b: usize, r: Span, o: usize, n: usize, skip: usize, mut after_search: impl FnMut()) {
        let (k, s, sc) = (self.k, self.main, &self.sc);
        let at = r.pos + (o - r.offset);
        let end = at + n;
        let (turns, stride) = (self.m.turns[(b >= SOURCES[0].0) as usize], blk.stride);
        let ring = PWIN as i32 - 1;
        let [a, more] = blk.first;
        self.gemm(k.p_mul_q8, a.w, (H, a.n as usize), sc.xs, sc.y, n, stride);
        self.gemm(k.p_mul_b, more.w, (H, more.n as usize), sc.xs, sc.y + (more.at * 4) as Ptr, n, stride);
        let own = blk.source.map(|x| (x, blk.keys.unwrap()));
        let div = blk.keys.map_or(1, |i| SOURCES[i].1);
        s.launch(k.p_prep, (n as u32, 1), 256, &PrepArgs { y: sc.y, qn: blk.qn, kn: blk.kn, turns, qr: sc.qr, win: sc.win, pairs: if own.is_some() && div == 2 { sc.pairs } else { 0 }, pos: at as i32, stride: stride as i32, ring, pring: ring });
        if let Some((x, src)) = own {
            let first = at / div;
            if end / div > first { s.launch(k.d_latent, ((end / div - first) as u32, 1), 256, &LatentArgs { y: sc.y, pairs: sc.pairs, norm: x.norm, find: x.find, fnorm: x.fnorm, turns, end: r.kv, src: src as i32, first: first as i32, pos: at as i32, stride: stride as i32, pring: ring, pad: 0 }); }
        }
        self.stamp("attention, first matrices and keys");
        if skip >= n { return; }
        // from here on only the tokens that need a result
        let (t, o, at, y) = (n - skip, o + skip, at + skip, sc.y + (skip * stride * 4) as Ptr);
        let [a, more] = blk.query;
        let qr = sc.qr + (skip * QR * 2) as Ptr;
        self.gemm(k.p_mul_k, a.w, (QR, a.n as usize), qr, sc.q, t, QS);
        self.gemm(k.p_mul_b, more.w, (QR, more.n as usize), qr, sc.q + (more.at * 4) as Ptr, t, QS);
        self.stamp("attention, queries");
        let src = blk.keys.map_or(-1, |i| i as i32);
        let (picks, blocks) = (sc.picks + (o * PICKS * 4) as Ptr, sc.blocks + (o * 2048 * 4) as Ptr);
        let later = b >= FINDERS[4]; // chooses, or has what was chosen, among the blocks that layer 20 offers
        let search = src >= 0 && end / div > PICKS;
        if blk.finds && search {
            s.launch(k.d_find_q, (t as u32, 1), 256, &FindArgs { q: sc.q + (64 * HD * 4) as Ptr, w: y + ((stride - 32) * 4) as Ptr, turns, out: sc.fq, pos: at as i32, stride: QS as i32, wstride: stride as i32, pad: 0 });
            // tokens that see no more keys than they may use need no search
            let mut j = ((PICKS + 1) * div - 1).saturating_sub(at).min(t);
            while j < t {
                let most = |n: usize| { let keys = (at + j + n) / div; if later { keys.min(OFFER) } else { keys }.next_multiple_of(8) };
                let c = ABATCH.min(t - j).min((sc.score_len / most(ABATCH.min(t - j))).max(1));
                let (row, n0) = (most(c), at + j);
                let a = ScoreArgs { end: r.kv, q: sc.fq + (j * FIND_Q) as Ptr, blocks: if later { blocks + (j * 2048 * 4) as Ptr } else { 0 }, score: sc.score, src, n0: n0 as i32 + 1, div: div as i32, stride: row as i32 };
                s.launch(k.d_score, (groups(row, 256), c as u32), 64, &a);
                let (first, inc, level) = if later && (n0 + c) / div > OFFER { (OFFER, 0, 1) } else { (n0 + 1, 1, div) };
                let top = Top { v: sc.score, hist: 0, meta: 0, cnt: 0, out: picks + (j * PICKS * 4) as Ptr, stride: row as i32, n0: first as i32, inc, level: level as i32 };
                s.launch(k.k_row, (c as u32, 1), 256, &top);
                if b == OFFERS {
                    let nb = row / 8;
                    s.launch(k.d_blocks, (groups(nb, 256), c as u32), 256, &ScoreArgs { blocks: sc.bscore, ..a });
                    s.launch(k.b_row, (c as u32, 1), 256, &Top { v: sc.bscore, out: blocks + (j * 2048 * 4) as Ptr, stride: nb as i32, n0: n0 as i32 + 8, inc: 1, level: 8, ..top });
                }
                // At a million positions even one 512-row attention
                // pass can queue a long scan. Keep the same kernels and
                // query partitions, pausing between the largest scans.
                if row >= 65536 { after_search(); }
                j += c;
            }
            self.stamp("attention, search");
        }
        // the matrix units do it with fewer instructions
        let (kernel, wide, lanes) = if matrix_attention() { (k.p_attn_mm, 4, 320) } else { (k.p_attn, 16, 160) };
        s.launch(kernel, (wide, t as u32), lanes, &AttnArgs { q: sc.q, win: sc.win, end: r.kv, list: if search { picks } else { 0 }, blocks: if search && later { blocks } else { 0 }, sink: blk.sinks, turns, o: sc.o, src, pos: at as i32, n0: at as i32 + 1, div: div as i32, stride: QS as i32, ring });
        self.stamp("attention");
        self.gemm(k.p_outa, blk.outa.w, (4096, blk.outa.n), sc.o, sc.oa, t, blk.outa.n);
        self.stamp("attention, first of the last matrices");
        self.gemm(k.p_mul_k, blk.outb.w, (blk.outb.k, blk.outb.n), sc.oa, sc.u + (o * H * 4) as Ptr, t, H);
        self.stamp("attention, last matrices");
    }
}

/// Whether prompts do their attention on the matrix units: always on RDNA 3, where it was measured, never on RDNA 2, which has none. RDNA 4
/// has its own version, whose results are checked but whose speed nobody has measured yet: PYROCLAST_MATRIX_ATTN=1 switches it on there.
fn matrix_attention() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !hip::gpu().rdna2() && (!hip::gpu().rdna4() || std::env::var("PYROCLAST_MATRIX_ATTN").is_ok_and(|v| v == "1")))
}
