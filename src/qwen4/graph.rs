// Qwen4 on the GPU: its kernels, their buffers, and the order in which a pass (decode) and a chunk (prompt) launch them.
// Part of engine.rs, see mod.rs.
//
// A block: mix the four streams into one vector, linear attention or attention, add the result back to the streams, mix again,
// experts, add. Adding back and the next mixer's normalization are one kernel ("enter").

use super::kvq;
use super::model::{rows_of, NOTHING};
use crate::rows::Batch as Fetch;
use crate::picture::Places;
const LOW_SPLIT: usize = 8; // parts of its long rows; kernels know this number too
/// Widths of a routed expert: input, middle, output; and its GPU groups per 64 tokens.
const XI: usize = H;
const XM: usize = super::sizes::M;
const XO: usize = H;
const XG: (u32, u32) = ((2 * XM / 256) as u32, (XO / 256) as u32);
const XT: (usize, u32) = (128, 256); // tokens of one expert per GPU group, and its threads
const MAIL: usize = 16384; // bytes per mail
/// Threads and groups of kernels whose shape follows from the model's sizes; kernels/qwen4.cpp has the same numbers.
const GH: u32 = (H / 8) as u32; // threads of a group that goes over the whole width
const G_LOW: u32 = LOW as u32;
const G_OUT: u32 = (AH * 8) as u32; // that multiplies a matrix with a column for every output of an attention
const G_JOIN: u32 = (H / 16) as u32; // or two for every value of the width
const G_X: u32 = (XM / 4) as u32; // or one for every value of an expert's middle
const G_ROW: u32 = (PLE_W / 4) as u32; // that takes a row of the n-gram table
const NA: u32 = AH as u32;
const NV: u32 = HV as u32;
const N_PREP: u32 = NA + 7; // groups per token: queries, two keys with values, the indexer's
const N_ONE: u32 = (EXPERTS / 4 + XM / 4) as u32; // router and shared expert's first half; one more per token
const N_X1: u32 = (KX * 2 * XM / 64) as u32; // per token: the experts' first halves
const N_S2: u32 = (H / 64) as u32; // the shared expert's second half
const N_X2: u32 = (KX * H / 64) as u32; // per token: the experts' second halves
const N_CONV: u32 = (GCONV / 256) as u32;
const N_GDN: u32 = 32 + NV.div_ceil(32); // per token: queries, keys, decay and beta
const LOGITS: usize = 262144; // floats per row of logits; those past the vocabulary are never drawn
const IMG: u32 = crate::tok::qwen::IMG;
fn code() -> &'static [u8] { if NEXT { hip::gpu().qwen4f() } else { hip::gpu().qwen4() } }
const AHEAD_TOKENS: usize = if NEXT { usize::MAX } else { 40 }; // of a prompt for every expert that is fetched ahead: the GPU is busy with them in other parts of a layer for as long as the transfer takes; Qwen3.8-Flash-Next has slots of several sizes: there early_from_ram does it
/// Reads what part `j` of an expert needs into the caches: of `maths::PARTS` in the first layer, then of `maths::PIECES` in the second.
fn touch(m: &Model, e: usize, p: usize, j: usize) {
    use super::kq::{ext_at, sc_at, sup_at, tight_at, up_at, upper, KINDS, N1, N2};
    let kind = m.kinds[e / EXPERTS] as usize;
    let read = |at: usize, n: usize| for i in (at..at + n).step_by(64) { unsafe { std::ptr::read_volatile((p + i) as *const u8) }; };
    if j < maths::PARTS {
        let (rows, kb, base) = (2 * XM / maths::PARTS, H / 32, up_at(kind));
        let q = j * rows;
        let bits = upper(KINDS[kind].0, N1) * 32 / N1; // bytes per block of 32 weights
        for c in (0..kb).step_by(2) {
            let at = super::experts::place(q, c, kb);
            read(base + at * 16, rows * 32);
            read(base + sc_at(N1) + at * 2, rows * 4);
            if bits > 0 { read(base + ext_at(N1) + at * bits, rows * 2 * bits); }
        }
        read(base + sup_at(N1) + q * (kb / 8) * 4, rows * (kb / 8) * 4);
        return;
    }
    let (rows, kb, ty) = (H / maths::PIECES, XM / 32, KINDS[kind].1);
    let q = (j - maths::PARTS) * rows;
    let bits = upper(ty, N2) * 32 / N2;
    for q in (q..q + rows).step_by(32) {
        for c in (0..kb).step_by(2) {
            let at = super::experts::place(q, c, kb);
            read(at * 16, 32 * 32);
            read(sc_at(N2) + at * 2, 32 * 4);
            if ty == crate::gguf::Q5_1 { read(sup_at(N2) + at * 2, 32 * 4); }
            if bits > 0 { read(tight_at(ty, N2) + at * bits, 64 * bits); }
        }
    }
}
const WARM: usize = if NEXT { 8 } else { 0 }; // of them come into the processor's caches ahead of time, at most
/// What an expert from RAM costs the processor while writing, as a share of what `time_cpu` finds: more than half of them are in its caches by then.
const WARMED: f32 = if NEXT { 0.43 } else { 1.0 };
const TURNS: bool = false; // the threads calculate one expert after the other
/// Behind the table of experts: for every layer how much its router's values usually differ from the guess, the guessed values of two
/// layers in turns.
const FORESEEN: usize = if NEXT { MOE * EXPERTS * 4 + 2 * VT * EXPERTS * 4 } else { 0 };
const HINT: usize = if NEXT { 12288 } else { 0 }; // where in a mail the guess at the next layer's experts is; 0: there is none
const SSD_CHUNK: usize = 8192; // the longest chunk of a prompt if some experts stay on the SSD
const MAX_PARTS: usize = if NEXT { 20 } else { PARTS }; // of the staging ring while a prompt is read: few experts are missing per layer of the 35B, more parts only take slots away
fn packed_tail_limit(_: usize) -> usize { 0 }

impl Engine {
    fn swap_draft_kv(&mut self, peer: &mut Peer) { std::mem::swap(&mut self.small.dkv, &mut peer.dkv); }

    // Qwen4 saves its recurrent state only at ordinary chunk boundaries.
    fn join_tool_read(&self, _ids: &[u32], _base: usize) -> bool { false }
}
const ABATCH: usize = 128; // prompt tokens per attention batch
const FA_SPLIT: u32 = 8; // parts of the keys of a prompt token, each its own workgroups; kernels know this number too
const N_FLASH: u32 = 2 * NA.div_ceil(16) * FA_SPLIT; // a workgroup takes up to eight query heads of one key head
const BEST: usize = 512; // blocks of 4 positions a token attends to
const SCORED: usize = 16; // blocks a group scores in decode (128 in prompts, which fill the GPU anyway)
const DOTTED: i32 = 8; // keys a group multiplies in decode
const CHOOSE: usize = 32768; // blocks up to which decode's choice is a single kernel
const KEYS: usize = 2304; // room for their positions and the open block
const KV_LAYER: usize = KV_POS * 2 * (4 * 256 + 128 + 32); // keys and values as f16: the draft head's always are
const KV_BLOCK: usize = ATTN * KV_LAYER;
/// Bytes of a block of 4096 positions of the model's context.
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::K6v4 { return Err("--kv k6v4 is for Muse Glimmer; Qwen4 has int8, nvfp4 and q4_0".into()); } Ok(ATTN * KV_POS * kvq::per_position(kv)) }
/// Tokens of context that fit into so many bytes of VRAM.
pub fn context_in(n: usize, kv: Kv) -> Result<usize, String> { Ok(n / kv_block(kv)? * KV_POS) }
const SHARES: bool = true; // the GPU helps with experts that are not in VRAM
const DRAFT_WORTH: f32 = if NEXT { 2.0 } else { 0.5 }; // a draft expert in VRAM only makes a guess better, a main one saves the CPU its work - or, where the GPU reads it from RAM instead, waits for it
/// Whether the draft head's idle experts give way while many others are on the move. Flash-Next has 512 of them, 1.5 GiB: writing got 4% faster.
const DRAFT_LEAVES: bool = NEXT;
/// Streamed KV layout: finished indexer keys stay in VRAM and the K/V bytes use the window ring or host spill.
const KV_IDX_LAYER: usize = KV_POS * 64;
const KV_IDX_BLOCK: usize = ATTN * KV_IDX_LAYER;
fn kv_kv_layer(kv: Kv) -> usize { KV_POS * (kvq::per_position(kv) - 64) }
fn kv_kv_block(kv: Kv) -> usize { ATTN * kv_kv_layer(kv) }
/// Bytes of keys and values of one layer in one block, without the raw indexer keys that staging does not carry.
fn kv_stage_layer(kv: Kv) -> usize { KV_POS * (kvq::per_position(kv) - 64 - 256) }
const VT: usize = 6; // most tokens in one decode pass: one real token and the guesses; more would not fit into the registers
const DRAFTS: usize = 3; // guesses in a row from the draft head
const SEEN: usize = 2048; // pairs the draft head attends to; kernels know this number too
const SHORT: usize = 32768; // the draft head only proposes the most common tokens: the first rows of the output head
/// Tokens and milliseconds per pass, without and with guesses, until some have been timed; and the longest that one counts.
const PACE: [(f32, f32); 2] = [(1.0, 8.5), (1.6, 10.5)];
const SLOW: f32 = 40.0;
const RING: usize = VT + 1; // recurrent states: one before and one after every token of a pass; kernels know this number too
const FEW_STATES: usize = 5; // on cards under ROOMY: four tokens per pass, for 130 MB more of experts and context
const ROOMY: usize = 22 << 30;
const ONE_STATE: bool = false;
const DRAFT_TAPS: usize = 0;
const SHOWN: usize = WIDE * 4; // bytes per token of what the draft head sees of the model
const GDNS: usize = BLOCKS - ATTN;
const PREP: usize = 4096 + 2 * HV; // floats per token from p_gdn_prep; kernels know this number too
const BLOCK: usize = (98304 + HV * 3200) * 2; // bytes per 16 tokens from p_gdn_blocks; kernels know this number too
const CONV: usize = GCONV * 3 * 4;
const SSM: usize = HV * 128 * 128 * 4;
const PAST: usize = GDNS * (CONV + SSM); // where the nine tokens the n-gram convolution looks back on begin
const STATE: usize = PAST + 9 * WIDE * 4;

#[repr(C)] #[derive(Clone, Copy)] struct Mul { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct MulK { w: Ptr, x: Ptr, y: Ptr, rows: i32, n: i32, fmt: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Low { w: Ptr, s: Ptr, x: Ptr, y: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Lin { w: Ptr, bw: Ptr, bs: Ptr, x: Ptr, y: Ptr, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct MixA { w: Ptr, s: Ptr, lo: Ptr, xn: Ptr, y: Ptr, scale: f32 }
#[repr(C)] #[derive(Clone, Copy, Default)] struct EnterA { st: Ptr, u: Ptr, inj: Ptr, norm: Ptr, winj: Ptr, xn: Ptr, inj2: Ptr, eps: f32, pad: i32, route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, seq: u32, wts: Ptr, on_gpu: Ptr, x: Ptr, gate: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, st: Ptr, past: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PleRow { table: Ptr, past: Ptr, y: Ptr, pos: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PleA { st: Ptr, kv: Ptr, nk: Ptr, nq: Ptr, nc: Ptr, conv: Ptr, n: Ptr, from: Ptr, to: Ptr, t: i32, off: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PleStep { p: PleA, st: [Ptr; RING], off: u64, ring: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdnA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: [Ptr; RING], c: u64, s: u64, ring: i32, t: i32, eps: f32 }
/// The rows of several chats: `first[c]` is chat c's first row, `from` its state before that, `to` where the state after each row goes.
#[repr(C)] #[derive(Clone, Copy)] struct ChatsA { first: [i32; VT + 1], chats: i32, from: [Ptr; VT], to: [Ptr; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct GdnChats { g: GdnA, c: ChatsA }
#[repr(C)] #[derive(Clone, Copy)] struct Squeeze { w: Ptr, s: Ptr, x: Ptr, part: Ptr, y: Ptr, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGdn { x: Ptr, c: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, conv_in: Ptr, conv_out: Ptr, ssm_in: Ptr, ssm_out: Ptr, o: Ptr, prep: Ptr, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnAA { router: Ptr, sh: Ptr, gate: Ptr, x: Ptr, logits: Ptr, sy: Ptr, sg: Ptr, rscale: f32, sscale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct LookA { logits: Ptr, was: Ptr, bias: Ptr, now: Ptr, next: Ptr, mail: Ptr, seq: u32, rate: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { arena: Ptr, route: Ptr, x: Ptr, ey: Ptr, sh: Ptr, sy: Ptr, sg: Ptr, us: Ptr, part: Ptr, scale: f32, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct RouteShareA { r: RouteA, cpu: f32, gpu: f32, begin: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnBothA { f: FfnA, ram: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PMul { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, scale: f32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMulK { w: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, fmt: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PMix { w: Ptr, lo: Ptr, xn: Ptr, y: Ptr, t: i32, scale: f32, s: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PFirst { w: Ptr, x: Ptr, y: Ptr, t: i32, scale: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Join { table: Ptr, ids: Ptr, h: Ptr, ne: Ptr, nh: Ptr, y: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, lat: Ptr, inter: Ptr, part: Ptr, kind: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertMixedA { x: ExpertA, sh: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct AttnA { x: Ptr, kv: Ptr, q: Ptr, iq: Ptr, nq: Ptr, nk: Ptr, niq: Ptr, nik: Ptr, rot: Ptr, y: Ptr, score: Ptr, blocks: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32, placed: i32, shift: i32, place: Ptr }
/// An attention for rows of several chats: keys and values, position and turn of each row, and how many rows of its chat are before it.
#[repr(C)] #[derive(Clone, Copy)] struct AttnChats { a: AttnA, kv: [Ptr; VT], pos: [i32; VT], shift: [i32; VT], mine: [i32; VT] }
#[repr(C)] #[derive(Clone, Copy)] struct AttnAS { x: Ptr, kv: Ptr, q: Ptr, iq: Ptr, nq: Ptr, nk: Ptr, niq: Ptr, nik: Ptr, rot: Ptr, y: Ptr, score: Ptr, blocks: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32, placed: i32, shift: i32, place: Ptr, win_base: Ptr, spill: Ptr, win_mask: u32, first: u32, stage: Ptr }

kernels! {
    d_table d_token d_copy d_flag s_adjust s_max s_gum s_sum s_pick t_hist t_pick t_count t_emit b_hist b_pick b_count b_emit
    d_enter p_enter d_enter_moe p_enter_moe d_embed d_ple_rows p_ple_rows d_ple_here p_ple_here d_ple p_ple p_ple_conv d_gdn p_conv p_gdn_prep p_gdn p_gdn_blocks p_gdn_scan p_gdn_norm
    d_ple_rows_q8 p_ple_rows_q8 d_ple_here_q8 p_ple_here_q8 d_ple_rows_bf16 p_ple_rows_bf16 d_ple_here_bf16 p_ple_here_bf16
    d_route d_route_share d_look d_ffn1 d_ffn1_both p_mul_q8 p_low1 p_lowh1 p_low2 p_mul p_mix p_router p_route p_shared1 p_expert1 p_expert2
    d_attn_prep p_attn_prep p_idx_score a_list d_choose a_dot a_soft a_val d_attn_sum p_attn_sum p_flash p_flash_list p_flash_sum p_attn_exact
    p_find p_among p_rest p_find4 p_among4 p_rest4 p_find8 p_among8 p_rest8
    p_mix_q8 m_join m_join_many m_cast m_prep m_prep_many m_sum m_pick d_stamp v_put
    d_attn_prep_n p_attn_prep_n a_dot_n a_val_n p_flash_n p_flash_list_n p_attn_exact_n
    d_attn_prep_q p_attn_prep_q a_dot_q a_val_q p_flash_q p_flash_list_q p_attn_exact_q p_idx_score4
    d_attn_prep_i p_attn_prep_i a_dot_i a_val_i p_int8 p_int8_list p_int8_sum p_attn_exact_i p_idx_score8
    p_mul_k
    c_gdn c_attn_prep c_idx_score c_choose c_dot c_soft c_val c_attn_sum
}
/// The rows of the n-gram table for the next pass or chunk, if the table stays on the SSD. They are asked for as early as possible: a
/// token's as soon as it is known, a chunk's while the one before is read.
const NEAR: usize = 32; // passes that may be queued at once: `feed` queues 16
#[derive(Default)]
struct Near {
    on: bool,
    ring: usize,                             // page-locked: rows of the last NEAR passes
    big: [usize; 2],                         // page-locked: rows of two chunks, in turns
    asked: [Option<Asked>; 2],               // what is on its way into them
    turn: usize,
    soon: Vec<([u32; 3], Arc<Fetch>)>,       // tokens that may come
    now: Vec<[u32; 3]>,                      // the tokens of the next pass, each with the two before it
    next: Vec<u32>,                          // the tokens after the chunk that comes
    was: Vec<u32>,                           // the tokens the rows on their way are for
}
struct Asked { pos: usize, n: usize, job: std::thread::JoinHandle<Arc<Fetch>> }
impl Near {
    fn new(m: &Model, chunk: usize) -> Near {
        let Some(r) = &m.rows else { return Near::default() };
        let get = |n: usize| hip::host_alloc(n * 16 * r.row(), true) as usize;
        Near { on: true, ring: get(NEAR * VT), big: [get(chunk), get(chunk)], ..Near::default() }
    }
}
impl Engine {
    /// The token at position `i` of the sequence, or of `more` behind it.
    fn token_at(&self, more: &[u32], i: isize) -> u32 { if i < 0 { NOTHING } else { let (i, n) = (i as usize, self.tokens.len()); word(if i < n { self.tokens[i] } else { more[i - n] }) } }
    fn three(&self, more: &[u32], i: usize) -> [u32; 3] { std::array::from_fn(|k| self.token_at(more, i as isize - k as isize)) }
    /// Whether every token must be known before its pass is queued.
    fn step_by_step(&self) -> bool { self.near.on }
    /// These tokens probably follow: their rows are fetched already.
    fn soon(&mut self, more: &[u32]) {
        if !self.near.on || more.is_empty() { return; }
        let t = self.three(more, self.tokens.len() + more.len() - 1);
        self.ask(t);
    }
    fn ask(&mut self, t: [u32; 3]) -> Arc<Fetch> {
        if let Some(x) = self.near.soon.iter().find(|x| x.0 == t) { return x.1.clone(); }
        let b = self.m.rows.as_ref().unwrap().fetch(&rows_of(t), None);
        self.near.soon.push((t, b.clone()));
        b
    }
    /// The tokens of the next pass.
    fn now(&mut self, ids: &[u32]) {
        self.near.now.clear();
        self.now_too(ids);
    }
    /// More tokens of the next pass: those of the present chat, if several share it.
    fn now_too(&mut self, ids: &[u32]) {
        if !self.near.on { return; }
        for i in 0..ids.len() { let t = self.three(ids, self.tokens.len() + i); self.near.now.push(t); self.ask(t); }
    }
    /// Waits for the rows of a pass; where the GPU finds them.
    fn near_pass(&self, n: usize) -> Ptr {
        let bytes = 16 * self.m.rows.as_ref().unwrap().row();
        let to = self.near.ring + self.step as usize % NEAR * VT * bytes;
        assert!(self.near.now.len() == n);
        for i in 0..n {
            let t = self.near.now[i];
            let b = &self.near.soon.iter().find(|x| x.0 == t).expect("asked for in `now`").1;
            unsafe { std::ptr::copy_nonoverlapping(b.own().as_ptr(), (to + i * bytes) as *mut u8, bytes) };
        }
        to as Ptr
    }
    /// After a pass: what was asked for and did not come true is forgotten (the cache keeps the rows).
    fn near_over(&mut self) { let n = self.near.soon.len(); if n > 24 { self.near.soon.drain(..n - 12); } }
    /// The tokens after the chunk that is read next.
    fn complete(&self) -> bool { true }
    fn tokens_after(&self, t: usize) -> usize { t }
    fn near_next(&mut self, ids: &[u32], _: Option<usize>) { if self.near.on { self.near.next = ids[..ids.len().min(self.opt.chunk)].to_vec(); } }
    /// Begins to fetch the rows of the tokens `more`, `skip` of them left out. The other buffer keeps what the GPU reads now.
    fn near_ask(&mut self, more: &[u32], skip: usize) {
        self.near.turn ^= 1;
        let i = self.near.turn;
        if let Some(a) = self.near.asked[i].take() { a.job.join().unwrap().wait(); } // never written by two at once
        let pos = self.tokens.len() + skip;
        let all: Vec<u32> = (0..more.len() - skip + 2).map(|k| self.token_at(more, (pos + k) as isize - 2)).collect();
        let (m, to, n) = (self.m.clone(), self.near.big[i], more.len() - skip);
        let job = std::thread::spawn(move || {
            let rows: Vec<u32> = all.windows(3).flat_map(|w| rows_of([w[2], w[1], w[0]])).collect();
            m.rows.as_ref().unwrap().fetch(&rows, Some(to as *mut u8))
        });
        self.near.asked[i] = Some(Asked { pos, n, job });
    }
    /// Before a chunk: its rows are on their way, unless they are already.
    fn near_chunk(&mut self, ids: &[u32]) {
        if !self.near.on { return; }
        let i = self.near.turn;
        if self.near.asked[i].as_ref().is_some_and(|a| a.pos == self.tokens.len() && a.n >= ids.len()) && self.near.was.starts_with(ids) { return; }
        self.near_ask(ids, 0);
    }
    /// Waits for the rows of the chunk `ids`, and asks for those of the next one.
    fn near_ready(&mut self, ids: &[u32], next: Vec<u32>) -> Ptr {
        let i = self.near.turn;
        if let Some(a) = self.near.asked[i].take() { a.job.join().unwrap().wait(); }
        let at = self.near.big[i] as Ptr;
        if !next.is_empty() { let all = [ids, &next[..]].concat(); self.near_ask(&all, ids.len()); }
        self.near.was = next;
        at
    }
}
/// `pyroclast table-test`: the rows of the n-gram table from RAM, looked up by the GPU, and from the SSD, looked up by the CPU, for
/// made-up tokens: the same bits, or it says where not. The table alone, without the model.
pub fn table_test(g: &crate::gguf::Gguf) -> Result<(), String> {
    use super::model::Model;
    const T: usize = 4096;
    let (t, rows) = (g.tensor("per_layer_token_embd.weight")?, Model::table(g)?);
    let (four, nv, iq, kind) = Model::formats(g)?;
    let code = super::model::code(four, Model::sort(g), nv, iq);
    let scale = if Model::sort(g) == super::kq::Sort::Any { f32::from_bits(t.ty) } else { 0.37 };
    let end = match kind { PleKind::Native => "", PleKind::Q8 => "_q8", PleKind::Bf16 => "_bf16" };
    let (module, s) = (Module::load(code)?, Stream::new());
    let (host, table) = crate::mem::gpu_host(t.bytes_of(t.count()))?;
    let (step, next, at) = (128 * 65536, std::sync::atomic::AtomicUsize::new(0), host as usize);
    std::thread::scope(|sc| for _ in 0..8 { sc.spawn(|| { let mut b = crate::gguf::Aligned::new(); loop {
        let from = next.fetch_add(step, Relaxed);
        if from >= t.count() { break; }
        let x = g.read(t, from, step.min(t.count() - from), &mut b).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr(), (at + t.bytes_of(from)) as *mut u8, x.len()) };
    } }); });
    let mut x = 88172645463325252u64;
    let ids: Vec<u32> = (0..T).map(|_| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; if x % 7 == 0 { NOTHING } else { (x >> 20) as u32 % VOCAB as u32 } }).collect();
    let of = |i: usize| rows_of(std::array::from_fn(|k| if i >= k { ids[i - k] } else { NOTHING }));
    let near = hip::host_alloc(T * 16 * rows.row(), true);
    let t0 = Instant::now();
    let all: Vec<u32> = (0..T).flat_map(of).collect();
    let hashed = t0.elapsed();
    rows.fetch(&all, Some(near)).wait();
    println!("{} rows of {} bytes: looked up in {:.2} ms, read in {:.1} ms; the drive gave {:.0} random rows per second at the start", all.len(), rows.row(), hashed.as_secs_f64() * 1e3, (t0.elapsed() - hashed).as_secs_f64() * 1e3, rows.speed);
    let past = hip::malloc(T * 4);
    s.copy_h2d(past, ids.as_ptr() as _, T * 4);
    for (a, b, n, wide) in [("d_ple_rows", "d_ple_here", VT, 4), ("p_ple_rows", "p_ple_here", SUB, 2)] {
        let (a, b) = (&format!("{a}{end}"), &format!("{b}{end}"));
        let bytes = T * H * wide;
        let y = [hip::malloc(bytes), hip::malloc(bytes)];
        for pos in (0..T).step_by(n) {
            let (o, n) = (pos * H * wide, n.min(T - pos));
            s.launch(module.get(a), (16, n as u32), G_ROW, &PleRow { table, past, y: y[0] + o as Ptr, pos: pos as i32, scale });
            s.launch(module.get(b), (16, n as u32), G_ROW, &PleRow { table: near as Ptr + (pos * 16 * rows.row()) as Ptr, past, y: y[1] + o as Ptr, pos: pos as i32, scale });
        }
        s.sync();
        let got = y.map(|y| { let mut v = vec![0u8; bytes]; s.copy_d2h(v.as_mut_ptr(), y, bytes); s.sync(); v });
        let kinds = got[0].chunks(wide).collect::<std::collections::HashSet<_>>().len();
        if let Some(i) = (0..bytes).find(|&i| got[0][i] != got[1][i]) { return Err(format!("{b}: token {} differs", i / (H * wide))); }
        println!("{b}: {T} tokens, the same bits as {a} ({kinds} different values)");
        for y in y { hip::free(y); }
    }
    Ok(())
}
/// The attention kernels that read or write keys and values: one set for each way of keeping them (--kv). The draft head's own
/// are always f16.
#[derive(Clone, Copy)] struct Look { d_prep: Kernel, p_prep: Kernel, dot: Kernel, val: Kernel, flash: Kernel, flash_list: Kernel, flash_sum: Kernel, exact: Kernel, d_score: [Kernel; VT], p_score: Kernel, find: [Kernel; 3] }
/// Streamed kernel handles, loaded only when the streamed layout is on.
#[derive(Clone, Copy)] struct SpillKernels { d_prep: [Kernel; 4], p_prep: [Kernel; 4], dot: [Kernel; 4], val: [Kernel; 4], flash: [Kernel; 4], flash_list: [Kernel; 4], exact: [Kernel; 4], sum: [Kernel; 2], p_score: Kernel, d_score: [Kernel; VT], find: [Kernel; 3] }
#[derive(Clone, Copy)] struct LookSpill { d_prep: Kernel, p_prep: Kernel, dot: Kernel, val: Kernel, flash: Kernel, flash_list: Kernel, flash_sum: Kernel, exact: Kernel, d_score: [Kernel; VT], p_score: Kernel, find: [Kernel; 3] }
fn kv_ix(kv: Kv) -> usize { match kv { Kv::F16 => 0, Kv::Nvfp4 => 1, Kv::Q4 => 2, Kv::Int8 => 3, Kv::K6v4 => unreachable!("refused by kv_block") } }
impl SpillKernels {
    fn new(m: &Module) -> SpillKernels {
        let suf = ["", "n", "q", "i"];
        let arr = |f: &dyn Fn(&str) -> Kernel| std::array::from_fn(|i| f(suf[i]));
        let flash = std::array::from_fn(|i| if i == 3 { m.get("p_int8_s") } else { m.get(&format!("p_flash_s{}", suf[i])) });
        let flash_list = std::array::from_fn(|i| if i == 3 { m.get("p_int8_list_s") } else { m.get(&format!("p_flash_list_s{}", suf[i])) });
        SpillKernels {
            d_prep: arr(&|s| m.get(&format!("d_attn_prep_s{s}"))), p_prep: arr(&|s| m.get(&format!("p_attn_prep_s{s}"))),
            dot: arr(&|s| m.get(&format!("a_dot_s{s}"))), val: arr(&|s| m.get(&format!("a_val_s{s}"))),
            flash, flash_list, exact: arr(&|s| m.get(&format!("p_attn_exact_s{s}"))), sum: [m.get("p_flash_sum"), m.get("p_int8_sum")],
            p_score: m.get("p_idx_score_s"), d_score: std::array::from_fn(|i| m.get(&format!("d_idx_score_s_t{}", i + 1))),
            find: [m.get("p_find_s"), m.get("p_among_s"), m.get("p_rest_s")],
        }
    }
    fn look(&self, kv: Kv) -> LookSpill {
        let i = kv_ix(kv);
        LookSpill { d_prep: self.d_prep[i], p_prep: self.p_prep[i], dot: self.dot[i], val: self.val[i], flash: self.flash[i], flash_list: self.flash_list[i], flash_sum: self.sum[if kv == Kv::Int8 { 1 } else { 0 }], exact: self.exact[i], d_score: self.d_score, p_score: self.p_score, find: self.find }
    }
}
impl Engine {
    fn look(&self) -> Look {
        let (k, kt) = (self.k, self.kt);
        match self.opt.kv {
            Kv::F16 => Look { d_prep: k.d_attn_prep, p_prep: k.p_attn_prep, dot: k.a_dot, val: k.a_val, flash: k.p_flash, flash_list: k.p_flash_list, flash_sum: k.p_flash_sum, exact: k.p_attn_exact, d_score: kt.d_idx_score, p_score: k.p_idx_score, find: [k.p_find, k.p_among, k.p_rest] },
            Kv::Nvfp4 => Look { d_prep: k.d_attn_prep_n, p_prep: k.p_attn_prep_n, dot: k.a_dot_n, val: k.a_val_n, flash: k.p_flash_n, flash_list: k.p_flash_list_n, flash_sum: k.p_flash_sum, exact: k.p_attn_exact_n, d_score: kt.d_idx_score4, p_score: k.p_idx_score4, find: [k.p_find4, k.p_among4, k.p_rest4] },
            Kv::Q4 => Look { d_prep: k.d_attn_prep_q, p_prep: k.p_attn_prep_q, dot: k.a_dot_q, val: k.a_val_q, flash: k.p_flash_q, flash_list: k.p_flash_list_q, flash_sum: k.p_flash_sum, exact: k.p_attn_exact_q, d_score: kt.d_idx_score4, p_score: k.p_idx_score4, find: [k.p_find4, k.p_among4, k.p_rest4] },
            Kv::Int8 | Kv::K6v4 => Look { d_prep: k.d_attn_prep_i, p_prep: k.p_attn_prep_i, dot: k.a_dot_i, val: k.a_val_i, flash: k.p_int8, flash_list: k.p_int8_list, flash_sum: k.p_int8_sum, exact: k.p_attn_exact_i, d_score: kt.d_idx_score8, p_score: k.p_idx_score8, find: [k.p_find8, k.p_among8, k.p_rest8] },
        }
    }
}
/// `pyroclast attn-test [POS] [T] [chosen 0|1]`: the attention of a prompt alone, on made-up keys and values for T tokens from
/// position POS, without the model. The matrix-unit kernel (p_flash) and the FP32 kernels (a_dot, a_soft, a_val, p_attn_sum)
/// on the same data, both compared with f64 on the CPU. Never-written keys and values are NaN: they must never count.
/// Which kernels look up the keys and values of a prompt: PYROCLAST_PROMPT_ATTN = fp32 (a_dot, a_soft, a_val) or exact (f64,
/// slow) for measuring; otherwise the matrix units.
#[derive(Clone, Copy, PartialEq)]
enum PromptAttn { Flash, Fp32, Exact }
fn prompt_attn() -> PromptAttn {
    static P: std::sync::OnceLock<PromptAttn> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("PYROCLAST_PROMPT_ATTN").as_deref() {
        Ok("fp32") => { eprintln!("prompt attention: FP32 kernels"); PromptAttn::Fp32 }
        Ok("exact") => { eprintln!("prompt attention: exact (f64), slow"); PromptAttn::Exact }
        _ => PromptAttn::Flash,
    })
}
/// PYROCLAST_PROMPT_SEARCH = old: every block scored in FP32 and sorted, for measuring. RDNA 2 has no matrix units and always does that.
fn fast_search() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("PYROCLAST_PROMPT_SEARCH").as_deref() { Ok("old") => { eprintln!("a prompt's blocks: every one in FP32"); false } Ok("new") => true, _ => hip::gpu().family() != "RDNA 2" })
}
/// PYROCLAST_PROMPT_GDN = fp32: the token by token kernels of the linear attention, for measuring.
fn old_gdn() -> bool {
    static P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("PYROCLAST_PROMPT_GDN").is_ok_and(|v| v == "fp32") && { eprintln!("linear attention of prompts: FP32 kernels"); true })
}
pub fn attn_test(pos: usize, t: usize, chosen: bool, kind: Kv) -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const AD: usize = 256;
    if pos + t > KV_POS { return Err(format!("attn-test: positions up to {KV_POS}")); }
    let module = Module::load(code())?;
    // --kv int8, nvfp4 or q4_0: the kernels for keys and values at 8 or 4 bits, on what the made-up ones are rounded to (see kvq.rs)
    let of = ["", "_n", "_q", "_i"][kind as usize];
    let units = match (kind, chosen) { (Kv::Int8, true) => "p_int8_list", (Kv::Int8, false) => "p_int8", (_, true) => "p_flash_list", (_, false) => "p_flash" };
    let k: Vec<_> = [units, "a_dot", "", "a_val", "", "", "p_attn_exact"].iter().zip(["", "", "a_soft", "", "p_attn_sum", if kind == Kv::Int8 { "p_int8_sum" } else { "p_flash_sum" }, ""]).map(|(n, same)| module.get(&if n.is_empty() { same.to_string() } else if n.starts_with("p_int8") { n.to_string() } else { format!("{n}{of}") })).collect();
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    // one KV block, layer 0: keys [pos][2 x 256], values in groups of four positions [pos / 4][2 x 256][4]; the rest NaN
    let top = pos + t;
    let outliers = std::env::var_os("PYROCLAST_ATTN_OUTLIERS").is_some();
    let (per, kvb, head) = (kvq::per_position(kind), kv_block(kind)?, kvq::head(kind));
    let mut kv = vec![0x7E00u16; KV_POS * per / 2];
    if kind != Kv::F16 { kv.fill(0xFFFF); } // scales that are no numbers
    let (mut kk, mut vv) = (vec![0f32; top * 512], vec![0f32; top * 512]);
    for p in 0..top {
        for c in 0..512 {
            // a few outlier elements, as real keys and values have them (PYROCLAST_ATTN_OUTLIERS)
            let big = if outliers && [3, 77, 200, 259, 333].contains(&c) { 12.0 } else { 1.0 };
            let (a, b) = (f32_to_f16(rnd() * 2.0 * big), f32_to_f16(rnd() * 2.0 * big));
            (kk[p * 512 + c], vv[p * 512 + c]) = (f16_to_f32(a), f16_to_f32(b));
            if kind == Kv::F16 { kv[p * 512 + c] = a; kv[KV_POS * 512 + (p / 4) * 2048 + c * 4 + p % 4] = b; }
        }
        if kind != Kv::F16 {
            let bytes = unsafe { std::slice::from_raw_parts_mut(kv.as_mut_ptr() as *mut u8, kv.len() * 2) };
            let (keys, values) = bytes.split_at_mut(KV_POS * 2 * head);
            for h in 0..2 {
                let (x, k, v) = (p * 512 + h * AD, &mut keys[(p * 2 + h) * head..][..head], &mut values[(p / 4 * 2 + h) * 4 * head..][..4 * head]);
                kvq::put_key(kind, &kk[x..x + AD], k);
                kvq::put_values(kind, &vv[x..x + AD], v, p % 4);
                for e in 0..AD { (kk[x + e], vv[x + e]) = (kvq::key(kind, k, e), kvq::values(kind, v, e, p % 4)); }
            }
        }
    }
    let q: Vec<f32> = (0..t * AH * AD).map(|i| rnd() * [0.05f32, 1.0, 8.0][(i / AD) % 3] * if outliers && [3, 77, 200].contains(&(i % AD)) { 10.0 } else { 1.0 }).collect();
    let x: Vec<u16> = (0..t * ADIM).map(|_| f32_to_f16(rnd() * 3.0)).collect();
    // the keys of each token: every position, or the 512 chosen blocks of 4 and the open block
    let mut lists = vec![0i32; t * KEYS];
    let mut keys: Vec<Vec<usize>> = vec![];
    for tt in 0..t {
        let (n, nb) = (pos + tt + 1, (pos + tt + 1) / 4);
        let l: Vec<usize> = if !chosen || nb <= BEST { (0..n).collect() } else {
            let mut b: Vec<usize> = (0..nb).collect();
            for i in 0..BEST { let j = i + ((rnd() + 1.0) * 0.5 * (nb - i) as f32) as usize % (nb - i); b.swap(i, j); }
            let mut b = b[..BEST].to_vec(); b.sort();
            b.iter().flat_map(|&x| x * 4..x * 4 + 4).chain(nb * 4..n).collect()
        };
        for (i, &p) in l.iter().enumerate() { lists[tt * KEYS + i] = p as i32; }
        keys.push(l);
    }
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); p };
    let block = hip::malloc(kvb);
    s.copy_h2d(block, kv.as_ptr() as _, kv.len() * 2);
    let (dq, dx, dl) = (up(q.as_ptr() as _, q.len() * 4), up(x.as_ptr() as _, x.len() * 2), up(lists.as_ptr() as _, lists.len() * 4));
    let (dy, dy2, dots, part) = (hip::malloc(t * AH * AD * 2), hip::malloc(t * AH * AD * 2), hip::malloc(t * AH * KEYS * 4), hip::malloc(t * (KEYS / 64) * AH * AD * 4));
    let (dots2, part2) = (hip::malloc(t * AH * KEYS * 4), hip::malloc(t * (KEYS / 64) * AH * AD * 4)); // the old kernels' own
    let a = AttnA { x: dx, kv: block + kvb as Ptr, q: dq, iq: 0, nq: 0, nk: 0, niq: 0, nik: 0, rot: 0, y: dy, score: 0, blocks: 0, list: if chosen { dl } else { 0 }, dots, part, placed: 0, shift: 0, place: 0,
        layer: 0, pos: pos as i32, t: t as i32, chunk: 64, stride: 1, eps: 0.0 };
    let most = keys.iter().map(|l| l.len()).max().unwrap();
    let flash = || { s.launch(k[0], (N_FLASH, t as u32), 128, &a); s.launch(k[5], (NA, t as u32), 256, &a); };
    let old = || {
        let b = AttnA { y: dy2, dots: dots2, part: part2, ..a };
        s.launch(k[1], (groups(most, 64), t as u32), 32, &b);
        s.launch(k[2], (NA, t as u32), 256, &b);
        s.launch(k[3], (groups(most, 64), t as u32), 32, &b);
        s.launch(k[4], (NA, t as u32), 256, &b);
    };
    // the card at full clock first (0.2 s of both), then each 20 times, twice in turn: the better of the two
    let w0 = Instant::now();
    while w0.elapsed().as_secs_f64() < 0.2 { flash(); old(); s.sync(); }
    let time = |f: &dyn Fn()| { let t0 = Instant::now(); for _ in 0..20 { f(); } s.sync(); t0.elapsed().as_secs_f64() * 1e6 / 20.0 };
    let (n1, o1, n2, o2) = (time(&flash), time(&old), time(&flash), time(&old));
    let (us_new, us_old) = (n1.min(n2), o1.min(o2));
    let (mut y, mut y2) = (vec![0u16; t * AH * AD], vec![0u16; t * AH * AD]);
    s.copy_d2h(y.as_mut_ptr() as _, dy, y.len() * 2);
    s.copy_d2h(y2.as_mut_ptr() as _, dy2, y2.len() * 2);
    // the FP32 sums before the f16 output, joined here in f64: p_flash's parts (p_int8's maxima are powers of two), and the old
    // kernels' chunks of weights x values
    let chunks = KEYS / 64;
    let (mut ml, mut parts, mut old_parts) = (vec![0f32; t * FA_SPLIT as usize * AH * 2], vec![0f32; t * FA_SPLIT as usize * AH * AD], vec![0f32; t * chunks * AH * AD]);
    s.launch(k[0], (N_FLASH, t as u32), 128, &a);
    s.copy_d2h(ml.as_mut_ptr() as _, dots, ml.len() * 4);
    s.copy_d2h(parts.as_mut_ptr() as _, part, parts.len() * 4);
    { let b = AttnA { y: dy2, dots: dots2, part: part2, ..a }; s.launch(k[1], (groups(most, 64), t as u32), 32, &b); s.launch(k[2], (NA, t as u32), 256, &b); s.launch(k[3], (groups(most, 64), t as u32), 32, &b); }
    s.copy_d2h(old_parts.as_mut_ptr() as _, part2, old_parts.len() * 4);
    s.sync();
    let fs = FA_SPLIT as usize;
    let inner = |tt: usize, h: usize, d: usize| -> (f64, f64) {
        let mx = (0..fs).map(|p| ml[((tt * fs + p) * AH + h) * 2] as f64).fold(f64::MIN, f64::max);
        let (mut num, mut den) = (0f64, 0f64);
        for p in 0..fs { let i = (tt * fs + p) * AH + h; let w = if kind == Kv::Int8 { (ml[i * 2] as f64 - mx).exp2() } else { (ml[i * 2] as f64 - mx).exp() }; den += w * ml[i * 2 + 1] as f64; num += w * parts[i * AD + d] as f64; }
        let used = keys[tt].len().div_ceil(64);
        (num / 16384.0 / den, (0..used).map(|c| old_parts[((tt * chunks + c) * AH + h) * AD + d] as f64).sum())
    };
    // the f64 kernel, rounded once: nearly always the f16 nearest to the CPU's f64
    let dy3 = hip::malloc(t * AH * AD * 2);
    s.launch(k[6], (NA, t as u32), 256, &AttnA { y: dy3, ..a });
    let mut y3 = vec![0u16; t * AH * AD];
    s.copy_d2h(y3.as_mut_ptr() as _, dy3, y3.len() * 2);
    s.sync();
    for p in [block, dq, dx, dl, dy, dy2, dots, part, dots2, part2, dy3] { hip::free(p); }
    let (mut e_ex, mut far_ex) = (0f64, 0usize);
    // f64
    let (mut e_new, mut e_old, mut big, mut differ, mut bad) = (0f64, 0f64, 0f64, 0usize, false);
    let (mut i_new, mut i_old, mut big_i, mut s_new, mut s_old) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for tt in 0..t {
        let l = &keys[tt];
        for h in 0..16 {
            let g = h / (AH / 2);
            let qv = &q[(tt * AH + h) * AD..(tt * AH + h + 1) * AD];
            let sc: Vec<f64> = l.iter().map(|&p| (0..AD).map(|d| qv[d] as f64 * kk[p * 512 + g * AD + d] as f64).sum()).collect();
            let mx = sc.iter().fold(f64::MIN, |m, &v| m.max(v));
            let w: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
            let tot: f64 = w.iter().sum();
            for d in 0..AD {
                let o: f64 = l.iter().zip(&w).map(|(&p, &w)| w * vv[p * 512 + g * AD + d] as f64).sum::<f64>() / tot;
                let (a_in, b_in) = inner(tt, h, d);
                i_new = i_new.max((a_in - o).abs()); i_old = i_old.max((b_in - o).abs()); big_i = big_i.max(o.abs());
                s_new += (a_in - o).powi(2); s_old += (b_in - o).powi(2);
                let gate = f16_to_f32(x[tt * ADIM + h * 512 + 256 + d]) as f64;
                let want = o / (1.0 + (-gate).exp());
                let i = (tt * AH + h) * AD + d;
                let (a, b, c) = (f16_to_f32(y[i]) as f64, f16_to_f32(y2[i]) as f64, f16_to_f32(y3[i]) as f64);
                bad |= !c.is_finite();
                e_ex = e_ex.max((c - want).abs());
                // more than half an f16 step (plus a little) from f64: not the nearest
                let near = f32_to_f16(want as f32);
                let step = (f16_to_f32(near ^ 1) as f64 - f16_to_f32(near) as f64).abs();
                far_ex += ((c - want).abs() > step * 0.5001 + 1e-30) as usize;
                bad |= !a.is_finite() || !b.is_finite();
                e_new = e_new.max((a - want).abs()); e_old = e_old.max((b - want).abs()); big = big.max(want.abs());
                differ += (y[i] != y2[i]) as usize;
            }
        }
    }
    let (en, eo) = (e_new / big, e_old / big);
    let n_all = (t * AH * AD) as f64;
    println!("  exact kernel (f64): off by {:.1e} of the range; {far_ex} outputs further than half an f16 step from f64", e_ex / big);
    println!("  FP32 sums before the f16 output, against f64: matrix units worst {:.1e} rms {:.1e}, FP32 kernels worst {:.1e} rms {:.1e} (of the range)",
        i_new / big_i, (s_new / n_all).sqrt() / big_i, i_old / big_i, (s_old / n_all).sqrt() / big_i);
    if kind != Kv::F16 { println!("  keys and values as {}: the numbers they were rounded to, in all kernels and on the CPU", kind.name()); }
    println!("tokens {pos}..{}{}: matrix units {us_new:.0} us, FP32 kernels {us_old:.0} us; off by {en:.1e} and {eo:.1e} of the range (f16 output ~5e-4); {differ} of {} outputs differ{}",
        top - 1, if chosen { ", chosen blocks" } else { "" }, y.len(), if bad { "; NOT FINITE VALUES" } else { "" });
    if bad || en > 2e-3 || en > eo * 1.25 + 1e-6 || far_ex > 0 { return Err("attn-test: FAIL".into()); }
    println!("attn-test: PASS");
    Ok(())
}

/// `pyroclast chats-test`: the kernels of a pass for several chats (--slots), without the model: the same bits as the kernels for one chat.
pub fn chats_test() -> Result<(), String> {
    use crate::gguf::f32_to_f16;
    let module = Module::load(code())?;
    let k = |n: &str| module.get(n);
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / 8388608.0 - 1.0 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let floats: Vec<f32> = (0..1 << 20).map(|_| rnd()).collect();
    let below: Vec<f32> = floats.iter().take(HV).map(|v| -v.abs() - 0.1).collect();
    let keys: Vec<u16> = (0..2 * KV_BLOCK / 2).map(|_| f32_to_f16(rnd())).collect();
    let rot: Vec<f32> = (0..(1024 + 8) * 32).flat_map(|i| { let a = (i % 32 + 1) as f32 * 0.37 * (i / 32) as f32; [a.cos(), a.sin()] }).collect();
    let (df, db, drot) = (up(floats.as_ptr() as _, floats.len() * 4), up(below.as_ptr() as _, HV * 4), up(rot.as_ptr() as _, rot.len() * 4));
    const END: usize = 2 * KV_POS;
    const LONG: usize = 6000; // 1500 blocks, of which 512 are chosen; in the second part of the context
    let mut bad = vec![];
    // rows and positions of the chats, some about to finish a block of four, two around the point from which blocks are chosen
    let mixes: [&[(usize, usize)]; 6] = [&[(1, 5), (1, LONG)], &[(3, 5), (1, LONG), (2, 2050)], &[(1, LONG), (3, 100), (1, 0), (1, LONG + 7)], &[(3, 701), (3, LONG)], &[(1, 0), (1, 3), (1, 2047), (1, 2051), (1, LONG + 3), (1, 9)], &[(2, 40), (2, 1023)]];
    for chats in mixes {
        let n: usize = chats.iter().map(|c| c.0).sum();
        let first: Vec<usize> = std::iter::once(0).chain(chats.iter().scan(0, |a, c| { *a += c.0; Some(*a) })).collect();
        let end = chats.iter().map(|c| c.0 + c.1).max().unwrap();
        let mut all: [Vec<Vec<u32>>; 2] = [vec![], vec![]];
        for (together, out) in all.iter_mut().enumerate() {
            let state = CONV + SSM;
            let from: Vec<Ptr> = (0..chats.len()).map(|c| up(unsafe { floats.as_ptr().add(c * 1000) } as _, state)).collect();
            let kv: Vec<Ptr> = chats.iter().map(|_| up(keys.as_ptr() as _, 2 * KV_BLOCK)).collect();
            let row = AH * 256 * 4;
            // what is compared: states, recurrence, attention, lists; and in between: queries, indexer's queries, scores, blocks, dots, parts
            let sizes = [VT * state, VT * HV * 128 * 4, VT * row, VT * KEYS * 4, VT * row, VT * 512 * 4, VT * (END / 4) * 4, VT * BEST * 4, VT * AH * KEYS * 4, VT * KEYS.div_ceil(32) * row];
            let b: Vec<Ptr> = sizes.iter().map(|&n| { let p = hip::malloc(n); s.zero(p, n); p }).collect();
            let to: [Ptr; VT] = std::array::from_fn(|t| b[0] + (t * state) as Ptr);
            let g = GdnA { x: df, conv: df, a: db, dt: df, norm: df, out: b[1], st: [0; RING], c: 0, s: CONV as u64, ring: 0, t: n as i32, eps: 1e-6 };
            let a = AttnA { x: df, kv: 0, q: b[4], iq: b[5], nq: df, nk: df, niq: df, nik: df, rot: drot, y: b[2], score: b[6], blocks: b[7], list: 0, dots: b[8], part: b[9], layer: 3, pos: 0, t: n as i32, chunk: 32, stride: (END / 4) as i32, eps: 1e-6, placed: 0, shift: 0, place: 0 };
            // The indexer rotates a completed block from its first position.
            // A chat in the first block cannot have skipped any picture tokens.
            let turned = |c: usize| if chats[c].1 < 4 { 0 } else { (c * 5 % 3) as i32 };
            if together == 1 {
                let c = ChatsA { first: std::array::from_fn(|i| first.get(i).copied().unwrap_or(n) as i32), chats: chats.len() as i32, from: std::array::from_fn(|i| from.get(i).copied().unwrap_or(0)), to };
                s.launch(k("c_gdn"), (NV * chats.len() as u32, 1), 256, &GdnChats { g, c });
                let rows: Vec<(Ptr, i32, i32, i32)> = chats.iter().zip(&kv).enumerate().flat_map(|(i, (c, &v))| (0..c.0).map(move |t| (v + (2 * KV_BLOCK) as Ptr, (c.1 + t) as i32, turned(i), t as i32))).collect();
                let of = |f: &dyn Fn(&(Ptr, i32, i32, i32)) -> i32| std::array::from_fn(|i| rows.get(i).map_or(0, f));
                let mut c = AttnChats { a, kv: std::array::from_fn(|i| rows.get(i).map_or(0, |r| r.0)), pos: of(&|r| r.1), shift: of(&|r| r.2), mine: of(&|r| r.3) };
                s.launch(k("c_attn_prep"), (N_PREP, n as u32), 256, &c);
                let mut e = end;
                if end / 4 > BEST {
                    s.launch(k("c_idx_score"), (groups(end / 4, SCORED), n as u32), 32, &c);
                    c.a.list = b[3];
                    s.launch(k("c_choose"), (n as u32, 1), 256, &c);
                    e = BEST * 4 + 3;
                }
                s.launch(k("c_dot"), (groups(e, 8), n as u32), 32, &AttnChats { a: AttnA { chunk: DOTTED, ..c.a }, ..c });
                for (name, g, th) in [("c_soft", NA, 256), ("c_val", groups(e, 32), 32), ("c_attn_sum", NA, 256)] { s.launch(k(name), (g, n as u32), th, &c); }
            } else {
                for (i, &(t, pos)) in chats.iter().enumerate() {
                    let r = first[i];
                    let at = |p: Ptr, bytes: usize| p + (r * bytes) as Ptr;
                    s.launch(k("d_gdn"), (NV, 1), 256, &GdnA { x: at(df, GDIM * 4), out: at(g.out, HV * 128 * 4), st: std::array::from_fn(|j| if j == 0 { from[i] } else { to.get(r + j - 1).copied().unwrap_or(0) }), t: t as i32, ..g });
                    let mut a = AttnA { x: at(df, ADIM * 4), kv: kv[i] + (2 * KV_BLOCK) as Ptr, q: at(a.q, row), iq: at(a.iq, 2048), y: at(a.y, row), score: at(a.score, END), blocks: at(a.blocks, BEST * 4), dots: at(a.dots, AH * KEYS * 4), part: at(a.part, KEYS.div_ceil(32) * row), pos: pos as i32, t: t as i32, shift: turned(i), ..a };
                    s.launch(k("d_attn_prep"), (N_PREP, t as u32), 256, &a);
                    let mut e = pos + t;
                    if e / 4 > BEST {
                        s.launch(k(&format!("d_idx_score_t{t}")), (groups(e / 4, SCORED), 1), 32, &a);
                        a.list = at(b[3], KEYS * 4);
                        s.launch(k("d_choose"), (t as u32, 1), 256, &a);
                        e = BEST * 4 + 3;
                    }
                    s.launch(k("a_dot"), (groups(e, 8), t as u32), 32, &AttnA { chunk: DOTTED, ..a });
                    for (name, g, th) in [("a_soft", NA, 256), ("a_val", groups(e, 32), 32), ("d_attn_sum", NA, 256)] { s.launch(k(name), (g, t as u32), th, &a); }
                }
            }
            s.sync();
            // a short chat has a list only beside a long one, and then it holds every position: not compared
            let long: Vec<bool> = chats.iter().flat_map(|c| vec![(c.0 + c.1) / 4 > BEST; c.0]).collect();
            for (j, (&p, n)) in b.iter().zip(sizes).enumerate().take(4).map(|(j, x)| (j, x)).chain(from.iter().map(|p| (p, state)).chain(kv.iter().map(|p| (p, 2 * KV_BLOCK))).map(|x| (9, x))) {
                let mut v = vec![0u32; n / 4];
                s.copy_d2h(v.as_mut_ptr() as _, p, n);
                s.sync();
                if j == 3 { for (r, x) in v.chunks_mut(KEYS).enumerate() { if !long.get(r).copied().unwrap_or(false) { x.fill(0); } } }
                out.push(v);
            }
            for p in b.into_iter().chain(from).chain(kv) { hip::free(p); }
        }
        let names = ["states", "recurrence", "attention", "lists"];
        let differ: Vec<String> = all[0].iter().zip(&all[1]).enumerate().filter(|(_, (a, b))| a != b).map(|(i, _)| names.get(i).map_or(format!("state or context {i}"), |n| n.to_string())).collect();
        let usable = [0, 1, 2].iter().all(|&i| all[1][i].iter().any(|&v| v != 0) && all[1][i].iter().all(|&v| f32::from_bits(v).is_finite()));
        println!("{} chats, rows and positions {chats:?}: {}", chats.len(), if !usable { "NO USABLE NUMBERS".into() } else if differ.is_empty() { "same bits".into() } else { format!("DIFFERENT: {}", differ.join(", ")) });
        if !usable || !differ.is_empty() { bad.push(format!("{chats:?}")); }
    }
    for p in [df, db, drot] { hip::free(p); }
    if bad.is_empty() { println!("chats-test: PASS"); Ok(()) } else { Err(format!("chats-test: {}", bad.join(", "))) }
}

/// `pyroclast kv-test [T]`: what the kernels write as keys and values at 8 or 4 bits (--kv int8, nvfp4, q4_0), for T made-up tokens
/// without the model. It must be, to the last bit, what kvq.rs makes of the keys and values that the f16 kernels write for the same
/// tokens, with the indexer's keys the same and nothing else touched. Decode's kernel (FP32 in) and the prompts' (f16 in), in two
/// passes that split a group of four positions.
pub fn kv_test(t: usize) -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const AD: usize = 256;
    let pos = 1000; // the first of a group of four
    if t < 2 || pos + t > KV_POS { return Err(format!("kv-test: 2 to {} tokens", KV_POS - pos)); }
    let module = Module::load(code())?;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    // what the projection gives per token (queries and gates, keys, values, the indexer's): of several sizes, a few elements large
    let x: Vec<f32> = (0..t * ADIM).map(|i| rnd() * [1.0, 0.03, 6.0, 0.0004][(i / ADIM + i % ADIM / 64) % 4] * if i % 97 == 5 { 15.0 } else { 1.0 }).collect();
    let xh: Vec<u16> = x.iter().map(|&v| f32_to_f16(v)).collect();
    let weights: Vec<f32> = (0..2 * AD + 2 * 128).map(|_| 0.5 + rnd().abs() * 2.0).collect();
    let rot: Vec<f32> = (0..(1024 + 8) * 32).flat_map(|i| { let a = (i % 32 + 1) as f32 * 0.37 * (i / 32) as f32; [a.cos(), a.sin()] }).collect();
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); p };
    let (dx, dxh, dw, drot) = (up(x.as_ptr() as _, x.len() * 4), up(xh.as_ptr() as _, xh.len() * 2), up(weights.as_ptr() as _, weights.len() * 4), up(rot.as_ptr() as _, rot.len() * 4));
    let (dq, diq) = (hip::malloc(t * AH * AD * 4), hip::malloc(t * 4 * 128 * 4));
    let first = t / 2 | 1; // tokens of the first pass: it ends inside a group
    let mut failed = false;
    for (path, input, width) in [("decode", dx, 4), ("prompts", dxh, 2)] {
        // one layer's block as the kernel leaves it; what it does not write stays 0xA5
        let run = |kind: Kv| {
            let (per, kvb) = (kvq::per_position(kind), kv_block(kind).unwrap());
            let block = hip::malloc(kvb);
            let mut out = vec![0xA5u8; KV_POS * per];
            s.copy_h2d(block, out.as_ptr(), out.len());
            let k = module.get(&format!("{}_attn_prep{}", &path[..1], ["", "_n", "_q", "_i"][kind as usize]));
            for (from, n) in [(0, first), (first, t - first)] {
                s.launch(k, (N_PREP, n as u32), 256, &AttnA { x: input + (from * ADIM * width) as Ptr, kv: block + kvb as Ptr, q: dq, iq: diq, nq: dw, nk: dw + (AD * 4) as Ptr, niq: dw + (2 * AD * 4) as Ptr, nik: dw + ((2 * AD + 128) * 4) as Ptr, rot: drot,
                    y: 0, score: 0, blocks: 0, list: 0, dots: 0, part: 0, layer: 0, pos: (pos + from) as i32, t: n as i32, chunk: 32, stride: 1, eps: 1e-6, placed: 0, shift: 0, place: 0 });
            }
            s.copy_d2h(out.as_mut_ptr(), block, out.len());
            s.sync();
            hip::free(block);
            out
        };
        let f = run(Kv::F16);
        let half = |at: usize| f16_to_f32(u16::from_le_bytes([f[at], f[at + 1]]));
        for kind in [Kv::Int8, Kv::Nvfp4, Kv::Q4] {
            let (got, head) = (run(kind), kvq::head(kind));
            let mut want = vec![0xA5u8; got.len()];
            let (kv, idx) = want.split_at_mut(KV_POS * 4 * head);
            let (keys, values) = kv.split_at_mut(KV_POS * 2 * head);
            let (mut worst, mut size) = ([0f64; 2], [0f64; 2]);
            for p in pos..pos + t {
                for h in 0..2 {
                    let k: Vec<f32> = (0..AD).map(|e| half((p * 512 + h * AD + e) * 2)).collect();
                    let v: Vec<f32> = (0..AD).map(|e| half(KV_POS * 1024 + (p / 4 * 2048 + (h * AD + e) * 4 + p % 4) * 2)).collect();
                    let (kr, vr) = (&mut keys[(p * 2 + h) * head..][..head], &mut values[(p / 4 * 2 + h) * 4 * head..][..4 * head]);
                    kvq::put_key(kind, &k, kr);
                    kvq::put_values(kind, &v, vr, p % 4);
                    for e in 0..AD {
                        for (i, (a, b)) in [(k[e], kvq::key(kind, kr, e)), (v[e], kvq::values(kind, vr, e, p % 4))].into_iter().enumerate() { worst[i] += ((a - b) as f64).powi(2); size[i] += (a as f64).powi(2); }
                    }
                }
            }
            idx.copy_from_slice(&f[KV_POS * 2048..]); // the indexer's keys: the same bytes, in the same order
            let wrong = want.iter().zip(&got).filter(|(a, b)| a != b).count();
            let at = want.iter().zip(&got).position(|(a, b)| a != b);
            println!("  {path}, {}: {wrong} of {} bytes differ from kvq.rs{}; on these numbers keys are off by {:.1} %, values by {:.1} % of their size", kind.name(), got.len(),
                at.map_or(String::new(), |a| format!(" (the first at {a}: {:#04x}, not {:#04x})", got[a], want[a])), (worst[0] / size[0]).sqrt() * 100.0, (worst[1] / size[1]).sqrt() * 100.0);
            failed |= wrong > 0;
        }
    }
    for p in [dx, dxh, dw, drot, dq, diq] { hip::free(p); }
    if failed { return Err("kv-test: FAIL".into()); }
    println!("kv-test: PASS");
    Ok(())
}

/// `pyroclast ple-test`: Q8_0 and BF16 n-gram rows decoded by their own kernels, against a Rust reference and the old Q8
/// kernel. A small table covers the group-0 rows this test hashes to; launches use one group, as the other groups address
/// the table's later ranges.
pub fn ple_test() -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const ROWS: usize = 39;
    const SMALL: usize = PLE_W / 32 * 34; // bytes of a row in Q8_0
    let module = Module::load(code())?;
    let mut q8 = vec![0u8; ROWS * SMALL];
    for row in 0..ROWS {
        for blk in 0..PLE_W / 32 {
            let at = row * SMALL + blk * 34;
            let scale = 0.002f32 * (1 + ((row * 7 + blk * 5) % 19)) as f32;
            q8[at..at + 2].copy_from_slice(&f32_to_f16(scale).to_le_bytes());
            for i in 0..32 {
                let v = ((row * 37 + blk * 19 + i * 11) % 251) as i32 - 125;
                q8[at + 2 + i] = v as i8 as u8;
            }
        }
    }
    let mut bf = vec![0u8; ROWS * PLE_W * 2];
    for row in 0..ROWS {
        for i in 0..PLE_W {
            let x = ((row * 29 + i * 17) % 200) as f32 / 23.0 - 4.0 + (i % 7) as f32 * 0.125;
            let b = (x.to_bits() >> 16) as u16;
            bf[row * PLE_W * 2 + i * 2..row * PLE_W * 2 + i * 2 + 2].copy_from_slice(&b.to_le_bytes());
        }
    }
    let q8_ref = |row: usize| -> Vec<f32> {
        (0..PLE_W).map(|i| {
            let at = row * SMALL + i / 32 * 34;
            let sc = f16_to_f32(u16::from_le_bytes([q8[at], q8[at + 1]]));
            q8[at + 2 + i % 32] as i8 as f32 * sc
        }).collect()
    };
    let bf_ref = |row: usize| -> Vec<f32> {
        (0..PLE_W).map(|i| {
            let at = row * PLE_W * 2 + i * 2;
            let b = u16::from_le_bytes([bf[at], bf[at + 1]]);
            f32::from_bits((b as u32) << 16)
        }).collect()
    };
    let s = Stream::new();
    let up = |v: &[u8]| -> Ptr { let p = hip::malloc(v.len()); s.copy_h2d(p, v.as_ptr(), v.len()); p };
    let (dq8, dbf) = (up(&q8), up(&bf));
    let dpast = hip::malloc(8);
    let (dyf, dyh) = (hip::malloc(PLE_W * 4), hip::malloc(PLE_W * 2));
    let read = |p: Ptr, n: usize| -> Vec<u8> { let mut v = vec![0u8; n]; s.copy_d2h(v.as_mut_ptr(), p, n); s.sync(); v };
    let f32s = |v: Vec<u8>| -> Vec<f32> { v.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
    let u16s = |v: Vec<u8>| -> Vec<u16> { v.chunks_exact(2).map(|c| u16::from_le_bytes(c.try_into().unwrap())).collect() };
    let check_f32 = |what: &str, row: usize, got: &[f32], want: &[f32]| -> Result<(), String> {
        if got.len() != want.len() { return Err(format!("ple-test: {what} row {row}: {} values, expected {}", got.len(), want.len())); }
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            if a.to_bits() != b.to_bits() { return Err(format!("ple-test: {what} row {row} value {i}: got {a:?}, want {b:?}")); }
        }
        Ok(())
    };
    let check_f16 = |what: &str, row: usize, got: &[u16], want: &[u16]| -> Result<(), String> {
        if got.len() != want.len() { return Err(format!("ple-test: {what} row {row}: {} values, expected {}", got.len(), want.len())); }
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            if a != b { return Err(format!("ple-test: {what} row {row} value {i}: got {:#06x}, want {:#06x}", a, b)); }
        }
        Ok(())
    };
    let row_of = |t0: u32, t1: u32| -> usize { (((t0 as u64).wrapping_mul(23703573157769) ^ (t1 as u64).wrapping_mul(20109073645365)) % PLE_SIZE[0] as u64) as usize };
    let old_d = module.get("d_ple_rows");
    let old_p = module.get("p_ple_rows");
    // three made-up pairs of tokens whose rows are among the few of the made-up table
    let pairs: Vec<(u32, u32, usize)> = (0..64u32).flat_map(|t0| (0..VOCAB as u32).map(move |t1| (t0, t1))).map(|(a, b)| (a, b, row_of(a, b))).filter(|p| p.2 < ROWS).take(3).collect();
    if NEXT {
        // the format the file has: 4 bits
        let mut nl = vec![0u8; ROWS * PLE_W / 32 * 18];
        for (i, b) in nl.chunks_exact_mut(18).enumerate() { b[..2].copy_from_slice(&f32_to_f16(0.003 * (1 + i % 17) as f32).to_le_bytes()); for (j, x) in b[2..].iter_mut().enumerate() { *x = (i * 73 + j * 151 + i * j) as u8; } }
        let dnl = up(&nl);
        for &(t0, t1, row) in &pairs {
            s.copy_h2d(dpast, [t1, t0].as_ptr() as _, 8);
            let want: Vec<f32> = (0..PLE_W).map(|i| { let b = &nl[(row * PLE_W / 32 + i / 32) * 18..]; f16_to_f32(u16::from_le_bytes([b[0], b[1]])) * super::kq::STEPS[(b[2 + i % 16] >> (i % 32 / 16 * 4) & 15) as usize] as f32 }).collect();
            let a = PleRow { table: dnl, past: dpast, y: dyf, pos: 1, scale: 0.0 };
            s.launch(old_d, (1, 1), G_ROW, &a);
            check_f32("d_ple_rows (4 bits)", row, &f32s(read(dyf, PLE_W * 4)), &want)?;
            s.launch(old_p, (1, 1), G_ROW, &PleRow { y: dyh, ..a });
            check_f16("p_ple_rows (4 bits)", row, &u16s(read(dyh, PLE_W * 2)), &want.iter().map(|&v| f32_to_f16(v)).collect::<Vec<_>>())?;
            println!("  group 0 row {row}: 4 bits match the Rust reference");
        }
        hip::free(dnl);
    }
    for &(t0, t1, row) in &pairs {
        let past = [t1, t0];
        s.copy_h2d(dpast, past.as_ptr() as _, 8);
        s.sync();
        let (qwant, bwant) = (q8_ref(row), bf_ref(row));
        let qh_want: Vec<u16> = qwant.iter().map(|&v| f32_to_f16(v)).collect();
        let bh_want: Vec<u16> = bwant.iter().map(|&v| f32_to_f16(v)).collect();

        let a = PleRow { table: dq8, past: dpast, y: dyf, pos: 1, scale: 0.0 };
        s.launch(module.get("d_ple_rows_q8"), (1, 1), G_ROW, &a);
        let qgot = f32s(read(dyf, PLE_W * 4));
        check_f32("d_ple_rows_q8", row, &qgot, &qwant)?;
        s.launch(module.get("p_ple_rows_q8"), (1, 1), G_ROW, &PleRow { y: dyh, ..a });
        let qgoth = u16s(read(dyh, PLE_W * 2));
        check_f16("p_ple_rows_q8", row, &qgoth, &qh_want)?;
        if !NEXT { // there these kernels take Q8_0 too
        s.launch(old_d, (1, 1), G_ROW, &a);
        let oldf = f32s(read(dyf, PLE_W * 4));
        check_f32("d_ple_rows (Q8_0)", row, &oldf, &qwant)?;
        if oldf.iter().zip(&qgot).any(|(a, b)| a.to_bits() != b.to_bits()) { return Err(format!("ple-test: d_ple_rows and d_ple_rows_q8 differ at row {row}")); }
        s.launch(old_p, (1, 1), G_ROW, &PleRow { y: dyh, ..a });
        let oldh = u16s(read(dyh, PLE_W * 2));
        check_f16("p_ple_rows (Q8_0)", row, &oldh, &qh_want)?;
        if oldh != qgoth { return Err(format!("ple-test: p_ple_rows and p_ple_rows_q8 differ at row {row}")); }
        }

        let a = PleRow { table: dbf, past: dpast, y: dyf, pos: 1, scale: 0.0 };
        s.launch(module.get("d_ple_rows_bf16"), (1, 1), G_ROW, &a);
        check_f32("d_ple_rows_bf16", row, &f32s(read(dyf, PLE_W * 4)), &bwant)?;
        s.launch(module.get("p_ple_rows_bf16"), (1, 1), G_ROW, &PleRow { y: dyh, ..a });
        check_f16("p_ple_rows_bf16", row, &u16s(read(dyh, PLE_W * 2)), &bh_want)?;
        println!("  group 0 row {row}: Q8_0 and BF16 match the Rust reference{}", if NEXT { "" } else { "; Q8_0 matches the existing kernel" });
    }
    for p in [dq8, dbf, dpast, dyf, dyh] { hip::free(p); }
    println!("ple-test: PASS");
    Ok(())
}

/// `pyroclast low-test [T]`: the first half of a mixer on made-up data for T tokens, without the model, compared with f64.
pub fn low_test(t: usize) -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    let module = Module::load(code())?;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    let x: Vec<u16> = (0..t * WIDE).map(|_| f32_to_f16(rnd() * 1.7)).collect();
    let w: Vec<i8> = (0..LOW * WIDE).map(|_| (rnd() * 127.0) as i8).collect();
    let sc: Vec<u16> = (0..LOW * WIDE / 32).map(|_| f32_to_f16((rnd() + 1.2) * 2e-4)).collect();
    // the products as the kernels see them: weight times scale is rounded to f16
    let xf: Vec<f64> = x.iter().map(|&v| f16_to_f32(v) as f64).collect();
    let wf: Vec<f64> = w.iter().enumerate().map(|(i, &v)| f16_to_f32(f32_to_f16(v as f32 * f16_to_f32(sc[i / 32]))) as f64).collect();
    let silu = |v: f64| v / (1.0 + (-v).exp());
    let want: Vec<f64> = (0..t.min(64)).flat_map(|k| { let (xf, wf) = (&xf, &wf); (0..LOW).map(move |r| silu(0.25 * (0..WIDE).map(|i| xf[k * WIDE + i] * wf[r * WIDE + i]).sum::<f64>())) }).collect();
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); p };
    let (dx, dw, ds) = (up(x.as_ptr() as _, x.len() * 2), up(w.as_ptr() as _, w.len()), up(sc.as_ptr() as _, sc.len() * 2));
    let (part, y) = (hip::malloc(t * LOW_SPLIT * LOW * 4), hip::malloc(t * LOW * 2));
    let mut errors = vec![];
    for new in [false, true] {
        let mut ms = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            if new {
                let a = Squeeze { w: dw, s: ds, x: dx, part, y, t: t as i32, scale: 1.0 };
                s.launch(module.get("p_low1"), (groups(t, 128), LOW_SPLIT as u32), G_LOW, &a);
                s.launch(module.get("p_low2"), (t as u32, 1), G_LOW, &a);
            } else { s.launch(module.get("p_low"), (groups(t, 128), groups(LOW, 64)), 256, &PMul { w: dw, s: ds, x: dx, y, t: t as i32, k: WIDE as i32, n: LOW as i32, stride: LOW as i32, scale: 0.25, rows: 0 }); }
            s.sync();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let mut o = vec![0u16; t * LOW];
        s.copy_d2h(o.as_mut_ptr() as _, y, o.len() * 2);
        s.sync();
        let (mut e, mut b) = (0f64, 0f64);
        for (&g, r) in o.iter().zip(&want) { let g = f16_to_f32(g) as f64; e += (g - r) * (g - r); b += r * r; }
        let e = (e / b).sqrt();
        println!("{t} tokens, {}: {ms:.3} ms; off by {e:.3e} (rounding to f16 alone: ~2e-4)", if new { "in eighths " } else { "whole rows " });
        errors.push(e);
    }
    for p in [dx, dw, ds, part, y] { hip::free(p); }
    if !(errors[1] < errors[0] * 1.02 && errors[1] < 4e-4) { return Err("low-test: FAIL".into()); }
    println!("low-test: PASS");
    Ok(())
}

/// `pyroclast choose-test`: decode's choice of blocks in one kernel, alone on made-up scores, against a plain sort.
pub fn choose_test() -> Result<(), String> {
    let module = Module::load(code())?;
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / 16777216.0 };
    const T: usize = 4;
    const GUARD: usize = 1024;
    let (score, list, blocks) = (hip::malloc((CHOOSE + 1) * T * 4), hip::malloc((T * KEYS + GUARD) * 4), hip::malloc((T * BEST + GUARD) * 4));
    let mut bad = 0;
    for len in [3usize, 2045, 2049, 2052, 2801, 8190, 20001, 32771, 65535, CHOOSE * 4 - 1] {
        let (mut ms, mut wrong) = (f64::MAX, 0);
        for kind in 0..5 {
            let stride = (len + T) / 4;
            let v: Vec<f32> = (0..stride * T).map(|_| { let r = rnd(); match kind { 0 => r * 12.0, 1 => (r - 0.7).max(0.0), 2 => 0.0, 3 => (r * 6.0).floor(), _ => r * 1e-3 - 5e-4 } }).collect();
            let fill = vec![0xFFFF_FFFFu32; T * KEYS + GUARD];
            s.copy_h2d(score, v.as_ptr() as _, v.len() * 4);
            s.copy_h2d(list, fill.as_ptr() as _, fill.len() * 4);
            s.copy_h2d(blocks, fill.as_ptr() as _, (T * BEST + GUARD) * 4);
            s.sync();
            let a = AttnA { x: 0, kv: 0, q: 0, iq: 0, nq: 0, nk: 0, niq: 0, nik: 0, rot: 0, y: 0, score, blocks, list, dots: 0, part: 0, layer: 0, pos: len as i32 - 1, t: T as i32, chunk: 0, stride: stride as i32, eps: 0.0, placed: 0, shift: 0, place: 0 };
            let t0 = Instant::now();
            for _ in 0..50 { s.launch(module.get("d_choose"), (T as u32, 1), 256, &a); }
            s.sync();
            ms = ms.min(t0.elapsed().as_secs_f64() * 1000.0 / 50.0);
            let (mut l, mut b) = (vec![0u32; T * KEYS + GUARD], vec![0u32; T * BEST + GUARD]);
            s.copy_d2h(l.as_mut_ptr() as _, list, l.len() * 4);
            s.copy_d2h(b.as_mut_ptr() as _, blocks, b.len() * 4);
            s.sync();
            let (mut wl, mut wb) = (fill.clone(), fill[..T * BEST + GUARD].to_vec());
            for t in 0..T {
                let (len, row) = (len + t, &v[t * stride..]);
                let n = len / 4;
                let mut best: Vec<u32> = (0..n as u32).collect();
                best.sort_by(|&x, &y| row[y as usize].total_cmp(&row[x as usize]).then(x.cmp(&y)));
                best.truncate(BEST);
                best.sort();
                for (i, &x) in best.iter().enumerate() { wb[t * BEST + i] = x; for c in 0..4 { wl[t * KEYS + i * 4 + c] = x * 4 + c as u32; } }
                for i in 0..len % 4 { wl[t * KEYS + best.len() * 4 + i] = (n * 4 + i) as u32; }
            }
            wrong += l.iter().zip(&wl).chain(b.iter().zip(&wb)).filter(|(a, b)| a != b).count();
        }
        println!("{len:7} positions, {T} tokens: {:.1} us, {wrong} wrong", ms * 1000.0);
        bad += wrong;
    }
    for p in [score, list, blocks] { hip::free(p); }
    if bad > 0 { return Err("choose-test: FAIL".into()); }
    println!("choose-test: PASS");
    Ok(())
}

/// `pyroclast search-test [POS]`: how a prompt's tokens find their blocks among POS positions, alone on made-up keys and queries:
/// p_find, p_among and p_rest against p_idx_score and a sort of all scores. They must choose the same.
pub fn search_test(pos: usize, kind: Kv) -> Result<(), String> {
    use crate::gguf::f32_to_f16;
    const T: usize = ABATCH;
    const ID: usize = 128;
    const GUARD: usize = 1024;
    let module = Module::load(code())?;
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64 ^ pos as u64;
    let mut rnd = || { let mut n = 0f32; for _ in 0..4 { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; n += (seed >> 40) as f32 / 16777216.0 - 0.5; } n * 1.73 }; // about normal
    let (top, nb) = (pos + T, (pos + T) / 4);
    let (parts, block) = (top.div_ceil(KV_POS), kv_block(kind)?);
    let kv = hip::malloc(parts * block);
    let end = kv + (parts * block) as Ptr;
    let before_keys = KV_POS * (kvq::per_position(kind) - ID * 2 - ID / 2); // of a layer: keys, values; then the raw indexer keys and the finished ones
    let stride = top / 4;
    let (score, blocks, list) = (hip::malloc(stride * T * 4), hip::malloc((T * BEST + GUARD) * 4), hip::malloc((T * KEYS + GUARD) * 4));
    let (hist, meta, cnt, iq, nik, count) = (hip::malloc(T * 2048 * 4), hip::malloc(T * 16), hip::malloc(T * 1024), hip::malloc(T * 4 * ID * 4), hip::malloc(ID * 4), hip::malloc(T * 4));
    let k = |n: &str| module.get(n);
    let of = ["", "4", "4", "8"][kind as usize];
    let (old_score, new) = (k(&format!("p_idx_score{of}")), ["find", "among", "rest"].map(|n| k(&format!("p_{n}{of}"))));
    let mut bad = 0;
    let (mut told, mut us) = (String::new(), [f64::MAX; 5]);
    for data in 0..6 {
        // a finished key: normalized, weighted, its first 64 elements turned in pairs by its position
        let n: Vec<f32> = (0..ID).map(|_| if data == 1 { rnd().exp() } else { 1.0 + rnd() * 0.4 }).collect();
        let topics: Vec<f32> = (0..64 * ID).map(|_| rnd()).collect();
        let mut keys = vec![0x7E00u16; nb.next_multiple_of(1024) * ID]; // never written: NaN
        let mut x = [0f32; ID];
        for b in 0..nb {
            let to = b / 37 % 64;
            match data { 2 => if b < 100 { for v in &mut x { *v = rnd(); } } else { for i in 0..ID { x[i] = topics[b % 64 * ID + i]; } }, 3 => for i in 0..ID { x[i] = topics[i] + rnd() * 0.02; }, _ => for i in 0..ID { x[i] = topics[to * ID + i] * 0.6 + rnd() * 0.8; } }
            let r = (x.iter().map(|v| v * v).sum::<f32>() / ID as f32).sqrt();
            let turn = if data == 2 { 0.0 } else { b as f32 };
            for i in 0..ID {
                let y = |i: usize| x[i] / r * n[i];
                let (sin, cos) = (turn * 1e7f32.powf(-((i & 31) as f32) / 32.0)).sin_cos();
                keys[b * ID + i] = f32_to_f16(if i < 32 { y(i) * cos - y(i + 32) * sin } else if i < 64 { y(i - 32) * sin + y(i) * cos } else { y(i) });
            }
        }
        for p in 0..parts.min(keys.len() / ID / 1024) { s.copy_h2d(end - ((p + 1) * block) as Ptr + before_keys as Ptr + (KV_POS * ID * 2) as Ptr, keys[p * 1024 * ID..].as_ptr() as _, 1024 * ID * 2); }
        let q: Vec<f32> = (0..T * 4 * ID).map(|i| match data { 4 if i / ID / 4 % 2 == 0 => 0.0, 5 => (topics[(i / ID * 7 % 64) * ID + i % ID] * 0.5 + rnd()) * [1e-6, 0.09, 40.0, 3000.0][i / ID % 4], _ => (topics[(i / ID * 7 % 64) * ID + i % ID] * 0.5 + rnd()) * n[i % ID] * 0.088_388_35 }).collect();
        s.copy_h2d(iq, q.as_ptr() as _, q.len() * 4);
        s.copy_h2d(nik, n.as_ptr() as _, ID * 4);
        s.copy_h2d(hist, vec![0u8; T * 2048 * 4].as_ptr(), T * 2048 * 4);
        s.sync();
        let a = AttnA { x: 0, kv: end, q: 0, iq, nq: 0, nk: 0, niq: 0, nik, rot: 0, y: 0, score, blocks, list, dots: count, part: 0, layer: 0, pos: pos as i32, t: T as i32, chunk: -1, stride: stride as i32, eps: 0.0, placed: 0, shift: 0, place: 0 };
        let scores = || s.launch(old_score, (groups(nb, 128), T as u32), 32, &a);
        let choice = || {
            let mut o = Top { v: score, hist, meta, cnt, out: blocks, stride: stride as i32, n0: pos as i32 + 1, inc: 1, level: 0 };
            let g = (groups(nb, 8192), T as u32);
            for level in 0..3 { o.level = level; s.launch(k("b_hist"), g, 256, &o); s.launch(k("b_pick"), (1, T as u32), 32, &o); }
            s.launch(k("b_count"), g, 256, &o);
            s.launch(k("b_emit"), g, 256, &o);
            s.launch(k("a_list"), (T as u32, 1), 256, &a);
        };
        let find = || s.launch(new[0], (T as u32 / 4, groups(nb, 128)), 32, &a);
        let among = || s.launch(new[1], (T as u32, 1), 256, &a);
        let rest = || s.launch(new[2], (T as u32, 1), 256, &a);
        let get = |f: &dyn Fn()| {
            let fill = vec![0xFFFF_FFFEu32; T * KEYS + GUARD];
            s.copy_h2d(list, fill.as_ptr() as _, fill.len() * 4);
            s.copy_h2d(blocks, fill.as_ptr() as _, (T * BEST + GUARD) * 4);
            s.sync();
            f();
            let (mut l, mut b, mut c) = (vec![0u32; T * KEYS + GUARD], vec![0u32; T * BEST + GUARD], vec![0u32; T]);
            s.copy_d2h(l.as_mut_ptr() as _, list, l.len() * 4);
            s.copy_d2h(b.as_mut_ptr() as _, blocks, b.len() * 4);
            s.copy_d2h(c.as_mut_ptr() as _, count, T * 4);
            s.sync();
            l.extend(b);
            (l, c)
        };
        let (l0, _) = get(&|| { scores(); choice(); });
        let (l1, c) = get(&|| { find(); among(); rest(); });
        let wrong = l0.iter().zip(&l1).filter(|(a, b)| a != b).count();
        bad += wrong;
        told += &format!(" {}..{}{}", c.iter().min().unwrap(), c.iter().max().unwrap(), if wrong > 0 { format!(" ({wrong} WRONG)") } else { String::new() });
        if data == 0 {
            let time = |f: &dyn Fn()| { for _ in 0..16 { f(); } s.sync(); (0..3).map(|_| { let t0 = Instant::now(); for _ in 0..16 { f(); } s.sync(); t0.elapsed().as_secs_f64() * 1e6 / 16.0 }).fold(f64::MAX, f64::min) };
            us = [time(&scores), time(&choice), time(&|| { scores(); find(); }), time(&|| { find(); among(); rest(); }), time(&|| { find(); among(); })];
            us[2] -= us[0];
        }
    }
    // a chunk of 16384 tokens is 128 batches in each of the 10 attention layers
    println!("{pos:7} positions, {T} tokens: before {:.0} + {:.0} us, now {:.0} us (of that {:.0} for the scores, {:.0} for p_rest); per chunk of 16384 tokens {:.0} ms before, {:.0} now", us[0], us[1], us[3], us[2], us[3] - us[4], (us[0] + us[1]) * 1.28, us[3] * 1.28);
    println!("        scored again, for six kinds of data:{told}");
    for p in [kv, iq, nik, count, score, blocks, list, hist, meta, cnt] { hip::free(p); }
    if bad > 0 { return Err("search-test: FAIL".into()); }
    println!("search-test: PASS");
    Ok(())
}

/// `pyroclast kq-test`: the kernels for 4-bit and 3-bit files alone, on made-up weights and without the model, compared with f64.
pub fn kq_test() -> Result<(), String> {
    for &sort in super::kq::Sort::ALL { println!("kernels for {}", match sort { super::kq::Sort::Four => "4-bit files", super::kq::Sort::Three => "3-bit files", super::kq::Sort::Mixed => "files with mixed experts", super::kq::Sort::Next => "Qwen3.8-Flash-Next", super::kq::Sort::Any => unreachable!() }); kq_test_of(sort)?; }
    if NEXT { Ok(()) } else { any_test() }
}
/// The same for files of any common formats: every format in every place that can have it.
fn any_test() -> Result<(), String> {
    use super::{any, kq};
    use crate::gguf::{bf16_to_f32, f16_to_f32, f32_to_f16, BF16, F16, IQ4_NL, Q6_K, Q8_0};
    println!("kernels for files of any common formats");
    let module = Module::load(kq::Sort::Any.code())?;
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let floats = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let halves = |p: Ptr, n: usize| { let mut v = vec![0u16; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 2); s.sync(); v.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>() };
    let mut fail = false;
    let mut told = |what: &str, got: &[f32], want: &[f64], limit: f64| {
        let (e, b) = got.iter().zip(want).fold((0f64, 0f64), |(e, b), (g, w)| (e + (*g as f64 - w).powi(2), b + w * w));
        let e = if got.len() == want.len() { (e / b).sqrt() } else { f64::NAN };
        let good = e < limit;
        fail |= !good;
        println!("  {what:60} off by {e:.1e}{}", if good { "" } else { "  <-- FAIL" });
    };
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
    // a random matrix of n weights; where its blocks of 32 go; its values
    let mut fill = |ty: u32, n: usize, to: [*mut u8; 4], seat: &dyn Fn(usize) -> usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for i in 0..n / 256 {
            let mut b: Vec<u8> = (0..kq::bytes(ty)).map(|_| next() as u8).collect();
            for at in kq::halves_at(ty) { b[at..at + 2].copy_from_slice(&f32_to_f16(if ty == Q6_K { 1e-5 } else { 1e-4 } + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
            v.extend(kq::values(ty, &b));
            unsafe { kq::store(ty, &kq::read(ty, &b), to, i, |j| seat(i * 256 + j * 32)) };
        }
        v
    };
    let mut seed3 = 1234567u64;
    let mut rnd = || { seed3 ^= seed3 << 13; seed3 ^= seed3 >> 7; seed3 ^= seed3 << 17; ((seed3 >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    const N: usize = 100; // tokens of a prompt
    let xh: Vec<u16> = (0..N * 2 * H).map(|_| f32_to_f16(rnd())).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxf) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4));
    let of = |t: usize, k: usize| -> Vec<f64> { xf[t * k..(t + 1) * k].iter().map(|&v| v as f64).collect() };
    let dot = |w: &[f32], r: usize, x: &[f64]| w[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>();
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let (ey, part, us, sy, sg, inter, big) = (hip::malloc(VT * KX * XM * 4), hip::malloc(N * KX * H * 4), hip::malloc(N * H * 4), hip::malloc(N * XM * 4), up([1f32, 1.0, 1.0, 1.0, 1.0, 1.0].as_ptr() as _, 24), hip::malloc(N * KX * XM * 2), hip::malloc(VT * LOGITS * 4));
    let gate = up(xf.as_ptr() as _, H * 4);
    let drw = up(xh.as_ptr() as _, 2 * N * H * 2); // the router: whatever
    assert!(2 * N >= EXPERTS / 2);
    let router = hip::malloc(EXPERTS * H * 2);
    s.zero(router, EXPERTS * H * 2);
    let kinds = any::some();
    // the last three: shared experts with 16 bits per number
    for (i, &kind) in kinds.iter().chain(&kinds[..3]).enumerate() {
        let (size, t) = (any::used(kind).next_multiple_of(4096), any::types(kind));
        println!("experts with gate, up and down of types {t:?}");
        let mut slot = vec![0u8; 2 * size]; // the first one stays empty, so that a wrong slot size shows
        let e = unsafe { slot.as_mut_ptr().add(size) };
        let w: Vec<Vec<f32>> = (0..3).map(|which| fill(t[which], any::N, any::parts_of(e, kind, which), &|i| any::seat(which, i))).collect();
        // the shared expert: whole rows
        let ts = if i < kinds.len() { any::types(kinds[(i + 4) % kinds.len()]) } else { [[F16; 3], [BF16; 3], [Q8_0, BF16, F16]][i - kinds.len()] };
        let first = any::size(ts[0], any::N);
        let mut sh1 = vec![0u8; first + any::size(ts[1], any::N)];
        let mut sh2 = vec![0u8; any::size(ts[2], any::N)];
        let mut whole = |ty: u32, to: *mut u8| -> Vec<f32> {
            if ty != F16 && ty != BF16 { return fill(ty, any::N, kq::parts(to, any::N), &|i| i / 32); }
            (0..any::N).map(|i| {
                let v = f32_to_f16((i * 7919 % 2003) as f32 * 1e-5 - 0.01);
                let v = if ty == F16 { v } else { (f16_to_f32(v).to_bits() >> 16) as u16 };
                unsafe { (to as *mut u16).add(i).write_unaligned(v) };
                if ty == F16 { f16_to_f32(v) } else { bf16_to_f32(v) }
            }).collect()
        };
        let v = [whole(ts[0], sh1.as_mut_ptr()), whole(ts[1], unsafe { sh1.as_mut_ptr().add(first) }), whole(ts[2], sh2.as_mut_ptr())];
        let (dsh1, dsh2, arena) = (up(sh1.as_ptr(), sh1.len()), up(sh2.as_ptr(), sh2.len()), up(slot.as_ptr(), slot.len()));
        let (one, two) = (f32::from_bits(ts[0] | ts[1] << 5), f32::from_bits(ts[2]));
        let middle = |w: &[Vec<f32>], x: &[f64]| (0..XM).map(|r| silu(dot(&w[0], r, x)) * dot(&w[1], r, x)).collect::<Vec<f64>>();
        let mids: Vec<Vec<f64>> = (0..N).map(|t| middle(&w, &of(t, H))).collect();
        let outs: Vec<Vec<f64>> = mids[..4].iter().map(|m| (0..H).map(|r| dot(&w[2], r, m)).collect()).collect();
        // decode: token 0 has the expert at ranks 0 and 5
        let mut route = [0u32; 1 + 3 * KX];
        for i in 0..KX { route[1 + i] = 5; route[1 + 2 * KX + i] = if i == 0 || i == 5 { (size / 4096) as u32 } else { u32::MAX }; }
        let r = up(route.as_ptr() as _, route.len() * 4);
        let f = FfnA { arena, route: r, x: dxf, ey, sh: dsh2, sy, sg, us, part, scale: two, kind: kind as i32 };
        s.copy_h2d(sy, xf.as_ptr() as _, XM * 4);
        s.launch(module.get("d_ffn1"), (N_X1, 1), GH, &f);
        s.launch(module.get("d_ffn2_t1"), (N_S2 + N_X2, 1), G_X, &f);
        s.sync();
        for k in [0, 5] {
            told("decode, first half", &floats(ey + (k * XM * 4) as Ptr, XM), &mids[0], 1e-6);
            told("decode, second half", &floats(part + (k * H * 4) as Ptr, H), &outs[0], 2e-6);
        }
        let xs = &of(0, H)[..XM];
        told(&format!("decode, shared expert 2, type {}", ts[2]), &floats(us, H), &(0..H).map(|r| dot(&v[2], r, xs)).collect::<Vec<_>>(), 1e-6);
        s.launch(module.get("d_ffn_a_t1"), (N_ONE + 1, 1), HG, &FfnAA { router, sh: dsh1, gate, x: dxf, logits: big, sy, sg: big + (1 << 16), rscale: 1.0, sscale: one });
        told(&format!("decode, shared expert 1, types {}, {}", ts[0], ts[1]), &floats(sy, XM), &middle(&v, &of(0, H)), 1e-6);
        // prompt: 100 tokens, all of them with this expert at rank 3
        #[repr(C)] struct G { e: Ptr, off: u32, cnt: u32 }
        let (g, tasks) = (up(&G { e: arena + size as Ptr, off: 0, cnt: N as u32 } as *const G as _, 16), up((0..N as u32).map(|t| t * KX as u32 + 3).collect::<Vec<_>>().as_ptr() as _, N * 4));
        let a = ExpertA { groups: g, tasks, lat: dxh, inter, part, kind: kind as i32 };
        for (k, n) in [("p_expert1", XG.0), ("p_expert2", XG.1)] { s.launch(module.get(k), (n, 1), XT.1, &a); }
        s.sync();
        told("prompt, first half (f16 weights and results)", &halves(inter, N * XM), &mids.concat(), 6e-4);
        let y = floats(part, N * KX * H);
        told("prompt, second half", &(0..4).flat_map(|t| y[(t * KX + 3) * H..(t * KX + 4) * H].to_vec()).collect::<Vec<_>>(), &outs.concat(), 6e-4);
        s.launch(module.get("p_shared1"), (groups(2 * XM, 128), 1), 128, &PFirst { w: dsh1, x: dxh, y: inter, t: N as i32, scale: one });
        told("prompt, shared expert 1", &halves(inter, 8 * XM), &(0..8).flat_map(|t| middle(&v, &of(t, H))).collect::<Vec<_>>(), 6e-4);
        let mut one = vec![0f32; H];
        unsafe { super::maths::expert(super::maths::E::new(e, super::maths::ANY + kind), &[xf.as_ptr()], &[one.as_mut_ptr()], &mut vec![]) };
        told("processor", &one, &outs[0], 2e-6);
        for p in [arena, r, g, tasks, dsh1, dsh2] { hip::free(p); }
    }
    println!("matrices");
    for ty in any::LIST {
        for (k, th) in [(H, 64), (2 * H, 128)] {
            const ROWS: usize = 516; // more than whole tiles
            let mut b = vec![0u8; kq::size(ty, ROWS * k)];
            let v = fill(ty, ROWS * k, kq::parts(b.as_mut_ptr(), ROWS * k), &|i| i / 32);
            let w = up(b.as_ptr(), b.len());
            let fmt = super::model::Mat { kq: ty, ..Default::default() }.fmt();
            for t in [1, 3, VT] {
                s.launch(module.get(&format!("d_mulk_{k}_t{t}")), (groups(ROWS, 4), 1), th, &MulK { w, x: dxf, y: big, rows: 600, n: ROWS as i32, fmt });
                let y = floats(big, t * 600);
                told(&format!("decode, type {ty}, {k} columns, {t} tokens"), &(0..t).flat_map(|t| y[t * 600..t * 600 + ROWS].to_vec()).collect::<Vec<_>>(), &(0..t).flat_map(|t| { let x = of(t, k); (0..ROWS).map(|r| dot(&v, r, &x)).collect::<Vec<_>>() }).collect::<Vec<_>>(), 1e-6);
            }
            let (g, rows) = hip::tiles(N, ROWS);
            s.launch(module.get("p_mul_k"), g, 128, &PMulK { w, x: dxh, y: big, t: N as i32, k: k as i32, n: ROWS as i32, stride: 600, fmt, rows: rows as i32 });
            let y = halves(big, N * 600);
            told(&format!("prompt, type {ty}, {k} columns"), &(0..N).flat_map(|t| y[t * 600..t * 600 + ROWS].to_vec()).collect::<Vec<_>>(), &(0..N).flat_map(|t| { let x = of(t, k); (0..ROWS).map(|r| dot(&v, r, &x)).collect::<Vec<_>>() }).collect::<Vec<_>>(), 6e-4);
            hip::free(w);
        }
    }
    println!("words");
    let ids: [u32; 8] = [0, 1, 77, 4095, 4096, 131071, 200001, VOCAB as u32 - 1];
    let (all, table) = (VOCAB * H, hip::malloc(VOCAB * H * 2 + 4096));
    let table = table.next_multiple_of(4096);
    let (dids, st, past) = (up(ids.as_ptr() as _, 32), hip::malloc(8 * WIDE * 4), hip::malloc(64));
    for ty in any::LIST.into_iter().chain([IQ4_NL, BF16, F16]) {
        let mut want = vec![];
        for &id in &ids {
            let r = id as usize;
            if ty == BF16 || ty == F16 {
                let v = &xh[(r % 50) * H..][..H];
                s.copy_h2d(table + (r * H * 2) as Ptr, v.as_ptr() as _, H * 2);
                want.extend(v.iter().map(|&h| if ty == F16 { f16_to_f32(h) } else { bf16_to_f32(h) } as f64));
            } else {
                let mut b = vec![0u8; kq::size(ty, H)];
                want.extend(fill(ty, H, kq::parts(b.as_mut_ptr(), H), &|i| i / 32).into_iter().map(|v| v as f64));
                for (from, to, n) in [(0, r * H / 2, H / 2), (kq::sc_at(H), kq::sc_at(all) + r * H / 16, H / 16), (kq::sup_at(H), kq::sup_at(all) + r * H / 64, H / 64), (kq::ext_at(H), kq::ext_at(all) + r * kq::upper(ty, H), kq::upper(ty, H))] {
                    if n > 0 { s.copy_h2d(table + to as Ptr, b[from..].as_ptr(), n); s.sync(); }
                }
            }
            s.sync();
        }
        s.launch(module.get("d_embed"), (ids.len() as u32, 1), (H / 32) as u32, &Embed { table: table + ty as Ptr, ids: dids, st, past });
        let y = floats(st, 8 * WIDE);
        for stream in [0, 3] { told(&format!("type {ty}, stream {stream}"), &(0..8).flat_map(|t| y[t * WIDE + stream * H..][..H].to_vec()).collect::<Vec<_>>(), &want, 1e-6); }
    }
    let _ = drw;
    if fail { return Err("kq-test: FAIL".into()); }
    println!("any formats: PASS");
    Ok(())
}
fn kq_test_of(sort: super::kq::Sort) -> Result<(), String> {
    use super::experts::pair_row;
    use super::kq;
    use crate::gguf::{f16_to_f32, f32_to_f16, Q6_K};
    let module = Module::load(sort.code())?;
    let mixed = sort == kq::Sort::Mixed;
    let size = sort.slot().next_multiple_of(if NEXT { 4096 } else { 1 });
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mut fail = false;
    let mut told = |what: &str, got: &[f32], want: &[f64], limit: f64| {
        let (mut e, mut b, mut worst) = (0f64, 0f64, 0f64);
        for (g, w) in got.iter().zip(want) { let d = *g as f64 - w; e += d * d; b += w * w; worst = worst.max(d.abs()); }
        let e = if got.len() == want.len() { (e / b).sqrt() } else { f64::NAN };
        let good = e < limit;
        fail |= !good;
        println!("  {what:44} off by {e:.1e}{}", if good { "" } else { "  <-- FAIL" });
    };
    // a random matrix of so many blocks of 256 weights; where its parts go, and where blocks of 256 and of 32 weights go in them; its values
    let mut fill = |ty: u32, blocks: usize, to: [*mut u8; 4], sup: &dyn Fn(usize) -> usize, seat: &dyn Fn(usize) -> usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(blocks * 256);
        for i in 0..blocks {
            let mut b: Vec<u8> = (0..kq::bytes(ty)).map(|_| next() as u8).collect();
            for at in kq::halves_at(ty) { b[at..at + 2].copy_from_slice(&f32_to_f16(if ty == Q6_K { 1e-5 } else { 1e-4 } + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
            v.extend(kq::values(ty, &b));
            unsafe { kq::store(ty, &kq::read(ty, &b), to, sup(i * 256), |j| seat(i * 256 + j * 32)) };
        }
        v
    };
    let mut seed2 = 77u64;
    let mut rnd = || { seed2 ^= seed2 << 13; seed2 ^= seed2 >> 7; seed2 ^= seed2 << 17; ((seed2 >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    // a random Q8 matrix as the loader makes them: weights, then scales; its values
    let mut eight = |rows: usize, k: usize| -> (Vec<u8>, Vec<f32>) {
        let mut b: Vec<u8> = (0..rows * k).map(|_| (rnd() * 127.0) as i8 as u8).collect();
        let sc: Vec<u16> = (0..rows * k / 32).map(|_| f32_to_f16((rnd() + 1.2) * 4e-4)).collect();
        let v = b.iter().enumerate().map(|(i, &w)| w as i8 as f32 * f16_to_f32(sc[i / 32])).collect();
        b.extend(sc.iter().flat_map(|s| s.to_le_bytes()));
        (b, v)
    };
    let (sh1, v1) = eight(2 * XM, H);
    let (sh2, v2) = eight(H, XM);
    const ROWS: usize = AH * 512 + 1024; // queries, keys and values
    let (pq, vq) = eight(ROWS, H);
    let mut seed3 = 1234567u64;
    let mut rnd = || { seed3 ^= seed3 << 13; seed3 ^= seed3 >> 7; seed3 ^= seed3 << 17; ((seed3 >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    const N: usize = 100; // tokens of a prompt
    let xh: Vec<u16> = (0..N * H).map(|_| f32_to_f16(rnd())).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxf) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4));
    let dot = |w: &[f32], r: usize, x: &[f64]| w[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>();
    let token = |t: usize| -> Vec<f64> { xf[t * H..(t + 1) * H].iter().map(|&v| v as f64).collect() };
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let floats = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let halves = |p: Ptr, n: usize| { let mut v = vec![0u16; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 2); s.sync(); v.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>() };
    let dsh1 = up(sh1.as_ptr(), sh1.len());
    let (ey, part, us, sy, sg, inter, big) = (hip::malloc(VT * KX * XM * 4), hip::malloc(N * KX * H * 4), hip::malloc(N * H * 4), hip::malloc(N * XM * 4), up([1f32, 1.0, 1.0, 1.0].as_ptr() as _, 16), hip::malloc(N * KX * XM * 2), hip::malloc(VT * LOGITS * 4));
    for kind in sort.kinds() {
        let mut slot = vec![0u8; 2 * size]; // the first one stays empty, so that a wrong slot size shows
        let e = unsafe { slot.as_mut_ptr().add(size) };
        // what lies apart comes behind the shared expert's second matrix: here for the experts 0 to ID, the last one is the one
        const ID: usize = 5;
        let (gate_up, down_ty) = kq::KINDS[kind];
        let mut sh2 = sh2.clone();
        sh2.resize(sh2.len() + kq::apart(kind) * (ID + 1), 0);
        let more = if mixed { let end = sh2.len() - kq::apart(kind); sh2[end..].as_mut_ptr() } else { std::ptr::null_mut() };
        let up_to = kq::parts_of(e, more, kind, false);
        let both = [0, 1].map(|w| fill(gate_up, XM * H / 256, up_to, &|i| kq::pair(w, i), &|i| kq::seat(w, i))).concat(); // rows: gate, then up
        let down = fill(down_ty, H * XM / 256, kq::parts_of(e, more, kind, true), &|i| kq::pair(2, i), &|i| kq::seat(2, i));
        let dsh2 = up(sh2.as_ptr(), sh2.len());
        let arena = up(slot.as_ptr(), slot.len());
        println!("experts of kind {kind}");
        let mids: Vec<Vec<f64>> = (0..N).map(|t| { let x = token(t); (0..XM).map(|r| silu(dot(&both, r, &x)) * dot(&both, XM + r, &x)).collect() }).collect();
        let outs: Vec<Vec<f64>> = mids[..4].iter().map(|m| (0..H).map(|r| dot(&down, r, m)).collect()).collect();
        // decode: token 0 has the expert at ranks 0 and 5
        let mut route = [0u32; 1 + 3 * KX];
        for i in 0..KX { route[1 + i] = ID as u32; route[1 + 2 * KX + i] = if i == 0 || i == 5 { if NEXT { size as u32 / 4096 } else { 1 } } else { u32::MAX }; }
        let r = up(route.as_ptr() as _, route.len() * 4);
        let f = FfnA { arena, route: r, x: dxf, ey, sh: dsh2, sy, sg, us, part, scale: 1.0, kind: sort.number(kind) };
        let syv: Vec<f32> = (0..XM).map(|i| xf[i]).collect();
        s.copy_h2d(sy, syv.as_ptr() as _, XM * 4);
        s.launch(module.get("d_ffn1"), (N_X1, 1), GH, &f);
        s.launch(module.get("d_ffn2_t1"), (N_S2 + N_X2, 1), G_X, &f);
        s.sync();
        for k in [0, 5] {
            told("decode, first half", &floats(ey + (k * XM * 4) as Ptr, XM), &mids[0], 1e-6);
            told("decode, second half", &floats(part + (k * H * 4) as Ptr, H), &outs[0], 2e-6);
        }
        let xs: Vec<f64> = syv.iter().map(|&v| v as f64).collect();
        told("decode, shared expert 2", &floats(us, H), &(0..H).map(|r| dot(&v2, r, &xs)).collect::<Vec<_>>(), 1e-6);
        // prompt: 100 tokens, all of them with this expert at rank 3
        #[repr(C)] struct G { e: Ptr, off: u32, cnt: u32 }
        let (g, tasks) = (up(&G { e: arena + size as Ptr, off: 0, cnt: N as u32 | if mixed { (ID as u32) << 16 } else { 0 } } as *const G as _, 16), up((0..N as u32).map(|t| t * KX as u32 + 3).collect::<Vec<_>>().as_ptr() as _, N * 4));
        let a = ExpertA { groups: g, tasks, lat: dxh, inter, part, kind: sort.number(kind) };
        for (k, n) in [("p_expert1", XG.0), ("p_expert2", XG.1)] { if mixed { s.launch(module.get(k), (n, 1), XT.1, &ExpertMixedA { x: a, sh: dsh2 }); } else { s.launch(module.get(k), (n, 1), XT.1, &a); } }
        s.sync();
        let m = halves(inter, N * XM);
        told("prompt, first half (f16 weights and results)", &m, &mids.concat(), 6e-4);
        let y = floats(part, N * KX * H);
        let got: Vec<f32> = (0..4).flat_map(|t| y[(t * KX + 3) * H..(t * KX + 4) * H].to_vec()).collect();
        told("prompt, second half", &got, &outs.concat(), 6e-4);
        // the processor's kernels on the same expert
        let mut one = vec![0f32; H];
        unsafe { super::maths::expert(super::maths::E { p: e, kind: kind + 1, more }, &[xf.as_ptr()], &[one.as_mut_ptr()], &mut vec![]) };
        told("processor", &one, &outs[0], 2e-6);
        for p in [arena, r, g, tasks, dsh2] { hip::free(p); }
    }
    println!("8-bit weights that are f16 in the 8-bit file");
    let x = token(0);
    let gate = up(xf.as_ptr() as _, H * 4);
    let router = up(xh.as_ptr() as _, 1 << 18); // whatever: the rows need more
    let rw: Vec<u16> = (0..EXPERTS * H).map(|i| xh[i % (N * H)]).collect();
    let drw = up(rw.as_ptr() as _, rw.len() * 2);
    hip::free(router);
    s.launch(module.get("d_ffn_a_t1"), (N_ONE + 1, 1), HG, &FfnAA { router: drw, sh: dsh1, gate, x: dxf, logits: big, sy, sg: big + (1 << 16), rscale: 1.0, sscale: 1.0 });
    // the loader interleaves gate and up; here the rows are taken as they lie
    let mid = |x: &[f64]| (0..XM).map(|r| silu(dot(&v1, pair_row(0, r), x)) * dot(&v1, pair_row(1, r), x)).collect::<Vec<f64>>();
    told("decode, shared expert 1", &floats(sy, XM), &mid(&x), 1e-6);
    s.launch(module.get("p_shared1"), (groups(2 * XM, 128), 1), 128, &PFirst { w: dsh1, x: dxh, y: inter, t: N as i32, scale: 1.0 });
    told("prompt, shared expert 1", &halves(inter, 8 * XM), &(0..8).flat_map(|t| mid(&token(t))).collect::<Vec<_>>(), 6e-4);
    let (idxh, dpq) = (up(xh.as_ptr() as _, 0x10000), up(pq.as_ptr(), pq.len()));
    hip::free(idxh);
    let ih: Vec<u16> = (0..640 * H).map(|i| xh[(i * 7) % (N * H)]).collect();
    let didx = up(ih.as_ptr() as _, ih.len() * 2);
    let idx: Vec<f32> = ih.iter().map(|&h| f16_to_f32(h)).collect();
    for t in 1..=VT {
        s.launch(module.get(&format!("d_proj_t{t}")), (groups(ADIM, 4), 1), HG, &Lin { w: didx, bw: dpq, bs: dpq + (ROWS * H) as Ptr, x: dxf, y: big, scale: 0.5 });
        let x = token(t - 1);
        told(&format!("decode, attention's projection, token {t} of {t}"), &floats(big + ((t - 1) * ADIM * 4) as Ptr, ADIM), &(0..ROWS).map(|r| dot(&vq, r, &x)).chain((0..640).map(|r| 0.5 * dot(&idx, r, &x))).collect::<Vec<_>>(), 1e-6);
    }
    // the output head: 4,096 random rows over and over
    let mut few = vec![0u8; kq::size(Q6_K, 4096 * H)];
    let vh = fill(Q6_K, 4096 * H / 256, kq::parts(few.as_mut_ptr(), 4096 * H), &|i| i / 256, &|i| i / 32);
    let (n, m) = (VOCAB * H, 4096 * H);
    let head = hip::malloc(kq::size(Q6_K, n));
    for first in (0..VOCAB).step_by(4096) {
        let rows = 4096.min(VOCAB - first);
        for (from, to, per) in [(0, 0, 2), (kq::sc_at(m), kq::sc_at(n), 16), (kq::sup_at(m), kq::sup_at(n), 64), (kq::ext_at(m), kq::ext_at(n), 4)] { s.copy_h2d(head + (to + first * H / per) as Ptr, unsafe { few.as_ptr().add(from) }, rows * H / per); }
    }
    s.sync();
    for t in 1..=VT {
        let mut us = f64::MAX;
        for _ in 0..20 { let t0 = Instant::now(); s.launch(module.get(&format!("d_head6_t{t}")), (groups(VOCAB, 4), 1), HG, &Mul { w: head, s: 0, x: dxf, y: big, rows: LOGITS as i32, scale: 1.0 }); s.sync(); us = us.min(t0.elapsed().as_secs_f64() * 1e6); }
        let x = token(t - 1);
        let want: Vec<f64> = (0..4096).map(|r| dot(&vh, r, &x)).collect();
        told(&format!("output head, token {t} of {t} ({us:.0} us)"), &floats(big + ((t - 1) * LOGITS * 4) as Ptr, VOCAB), &(0..VOCAB).map(|r| want[r % 4096]).collect::<Vec<_>>(), 1e-6);
    }
    for p in [dxh, dxf, dsh1, ey, part, us, sy, sg, inter, big, gate, drw, dpq, didx, head] { hip::free(p); }
    if fail { return Err("kq-test: FAIL".into()); }
    println!("kq-test: PASS");
    Ok(())
}

/// `pyroclast nv-test`: the kernels for files with NVFP4 experts alone, on made-up weights and without the model, compared with f64.
pub fn nv_test() -> Result<(), String> {
    use super::experts::{pair_row, place};
    use super::nv;
    use crate::gguf::{f16_to_f32, f32_to_f16};
    let module = Module::load(hip::gpu().qwen4n())?;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed >> 16 };
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mut fail = false;
    let mut told = |what: &str, got: &[f32], want: &[f64], limit: f64| {
        let (mut e, mut b) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) { let d = *g as f64 - w; e += d * d; b += w * w; }
        let e = if got.len() == want.len() { (e / b).sqrt() } else { f64::NAN };
        let good = e < limit;
        fail |= !good;
        println!("  {what:44} off by {e:.1e}{}", if good { "" } else { "  <-- FAIL" });
    };
    // a random matrix of `rows` x `k` weights as the file has it, put where the loader puts it; its values, row by row
    let mut fill = |rows: usize, k: usize, to: *mut u8, row: &dyn Fn(usize) -> usize| -> Vec<f32> {
        let (n, mut v) = (rows * k, Vec::with_capacity(rows * k));
        for r in 0..rows { for c in (0..k / 32).step_by(2) {
            let mut b = [0u8; 36];
            for x in &mut b[4..] { *x = next() as u8; }
            for x in &mut b[..4] { *x = 16 + (next() % 28) as u8; }
            if next() % 97 == 0 { b[next() as usize % 4] = [0, 3, 0x7F, 0x80][next() as usize % 4]; } // no weight at all, and the very small ones
            let at = [place(row(r), c, k / 32), place(row(r), c + 1, k / 32)];
            unsafe { nv::store(&b, to, n, at); for i in 0..64 { v.push(nv::weight(to, n, at[i / 32], i % 32)); } }
        } }
        v
    };
    let mut slot = vec![0u8; 2 * nv::SLOT]; // the first one stays empty, so that a wrong slot size shows
    let e = unsafe { slot.as_mut_ptr().add(nv::SLOT) };
    let both = fill(2 * XM, H, e, &|r| pair_row(r / XM, r % XM)); // rows: gate, then up
    let down = fill(H, XM, unsafe { e.add(nv::DOWN_AT) }, &|r| r);
    let f = [0.21f32, 0.043, 0.017];
    unsafe { std::ptr::copy_nonoverlapping(f.as_ptr() as *const u8, e.add(nv::FACTORS_AT), 12) };
    let mut seed3 = 1234567u64;
    let mut rnd = || { seed3 ^= seed3 << 13; seed3 ^= seed3 >> 7; seed3 ^= seed3 << 17; ((seed3 >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    const N: usize = 100; // tokens of a prompt
    let xh: Vec<u16> = (0..N * H).map(|_| f32_to_f16(rnd())).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxf) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4));
    let dot = |w: &[f32], r: usize, x: &[f64]| w[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>();
    let token = |t: usize| -> Vec<f64> { xf[t * H..(t + 1) * H].iter().map(|&v| v as f64).collect() };
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let floats = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let halves = |p: Ptr, n: usize| { let mut v = vec![0u16; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 2); s.sync(); v.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>() };
    let (ey, part, us, sy, sg, inter) = (hip::malloc(VT * KX * XM * 4), hip::malloc(N * KX * H * 4), hip::malloc(N * H * 4), hip::malloc(N * XM * 4), up([1f32, 1.0, 1.0, 1.0].as_ptr() as _, 16), hip::malloc(N * 8 * XM * 2));
    // a shared expert's second half, 8 bits: d_ffn2 computes it too, whatever it is
    let sh2 = up(vec![0u8; H * XM / 32 * 34].as_ptr(), H * XM / 32 * 34);
    let arena = up(slot.as_ptr(), slot.len());
    println!("experts in NVFP4");
    let mids: Vec<Vec<f64>> = (0..N).map(|t| { let x = token(t); (0..XM).map(|r| silu(dot(&both, r, &x) * f[0] as f64) * (dot(&both, XM + r, &x) * f[1] as f64)).collect() }).collect();
    let outs: Vec<Vec<f64>> = mids[..4].iter().map(|m| (0..H).map(|r| dot(&down, r, m) * f[2] as f64).collect()).collect();
    // decode: token 0 has the expert at ranks 0 and 5
    let mut route = [0u32; 25];
    for i in 0..8 { route[17 + i] = if i == 0 || i == 5 { 1 } else { u32::MAX }; }
    let r = up(route.as_ptr() as _, 100);
    let fa = FfnA { arena, route: r, x: dxf, ey, sh: sh2, sy, sg, us, part, scale: 1.0, kind: 0 };
    s.launch(module.get("d_ffn1"), (128, 1), 256, &fa);
    s.launch(module.get("d_ffn2_t1"), (32 + 256, 1), 128, &fa);
    s.sync();
    for k in [0, 5] {
        told("decode, first half", &floats(ey + (k * XM * 4) as Ptr, XM), &mids[0], 1e-6);
        told("decode, second half", &floats(part + (k * H * 4) as Ptr, H), &outs[0], 2e-6);
    }
    // prompt: 100 tokens, all of them with this expert at rank 3
    #[repr(C)] struct G { e: Ptr, off: u32, cnt: u32 }
    let (g, tasks) = (up(&G { e: arena + nv::SLOT as Ptr, off: 0, cnt: N as u32 } as *const G as _, 16), up((0..N as u32).map(|t| t * 8 + 3).collect::<Vec<_>>().as_ptr() as _, N * 4));
    let a = ExpertA { groups: g, tasks, lat: dxh, inter, part, kind: 0 };
    s.launch(module.get("p_expert1"), (XG.0, 1), XT.1, &a);
    s.launch(module.get("p_expert2"), (XG.1, 1), XT.1, &a);
    s.sync();
    told("prompt, first half (f16 results)", &halves(inter, N * XM), &mids.concat(), 6e-4);
    let y = floats(part, N * KX * H);
    let got: Vec<f32> = (0..4).flat_map(|t| y[(t * KX + 3) * H..(t * KX + 4) * H].to_vec()).collect();
    told("prompt, second half", &got, &outs.concat(), 6e-4);
    // the processor's kernels on the same expert
    let mut one = vec![0f32; H];
    unsafe { super::maths::expert(super::maths::E::new(e, super::maths::NV), &[xf.as_ptr()], &[one.as_mut_ptr()], &mut vec![]) };
    told("processor", &one, &outs[0], 2e-6);
    let (mut m1, mut o1) = (vec![0f32; XM], vec![0f32; H]);
    unsafe { let x = super::maths::E::new(e, super::maths::NV); super::maths::layer1(x, xf.as_ptr(), 0, XM, m1.as_mut_ptr()); for q in 0..super::maths::PIECES { super::maths::layer2(x, m1.as_ptr(), q, o1.as_mut_ptr()); } }
    told("processor, a token alone", &o1, &outs[0], 2e-6);
    println!("a mixer's squeeze as f16");
    let wh: Vec<u16> = (0..LOW * WIDE).map(|_| f32_to_f16(rnd() * 3.0)).collect();
    let wf: Vec<f32> = wh.iter().map(|&h| f16_to_f32(h)).collect();
    let xnh: Vec<u16> = (0..N * WIDE).map(|_| f32_to_f16(rnd())).collect();
    let xnf: Vec<f32> = xnh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dw, dnh, dnf, lo) = (up(wh.as_ptr() as _, wh.len() * 2), up(xnh.as_ptr() as _, xnh.len() * 2), up(xnf.as_ptr() as _, xnf.len() * 4), hip::malloc(N * LOW * 4));
    let scale = 1.0 / 64.0;
    let want = |t: usize| -> Vec<f64> { let x: Vec<f64> = xnf[t * WIDE..(t + 1) * WIDE].iter().map(|&v| v as f64).collect(); (0..LOW).map(|r| silu(dot(&wf, r, &x) * scale as f64 * 0.25)).collect() };
    for t in 1..=VT {
        s.launch(module.get(&format!("d_lowh_t{t}")), (groups(LOW, 2), 1), 256, &Mul { w: dw, s: 0, x: dnf, y: lo, rows: 0, scale });
        told(&format!("decode, token {t} of {t}"), &floats(lo + ((t - 1) * LOW * 4) as Ptr, LOW), &want(t - 1), 1e-6);
    }
    let sq = Squeeze { w: dw, s: 0, x: dnh, part, y: lo, t: N as i32, scale };
    s.launch(module.get("p_lowh1"), (groups(N, 128), LOW_SPLIT as u32), 256, &sq);
    s.launch(module.get("p_low2"), (N as u32, 1), 256, &sq);
    told("prompt (f16 results)", &halves(lo, N * LOW), &(0..N).flat_map(want).collect::<Vec<_>>(), 6e-4);
    for p in [dxh, dxf, ey, part, us, sy, sg, inter, sh2, arena, r, g, tasks, dw, dnh, dnf, lo] { hip::free(p); }
    if fail { return Err("nv-test: FAIL".into()); }
    println!("nv-test: PASS");
    Ok(())
}

/// `pyroclast iq-test`: the kernels for files with experts in i-quants alone, on made-up weights and without the model, compared with f64.
pub fn iq_test() -> Result<(), String> {
    use super::experts::{pair_row, place};
    use super::{iq, kq};
    use crate::gguf::{f16_to_f32, f32_to_f16, IQ1_M, IQ2_S, IQ2_XS, IQ2_XXS, IQ3_S, IQ3_XXS, IQ4_XS, Q4_K, Q5_K, Q6_K};
    let module = Module::load(hip::gpu().qwen4i())?;
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 16) as u32 };
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let mut fail = false;
    let mut told = |what: &str, got: &[f32], want: &[f64], limit: f64| {
        let (mut e, mut b) = (0f64, 0f64);
        for (g, w) in got.iter().zip(want) { let d = *g as f64 - w; e += d * d; b += w * w; }
        let e = if got.len() == want.len() && b > 0.0 { (e / b).sqrt() } else { f64::NAN };
        let good = e < limit;
        fail |= !good;
        println!("  {what:52} off by {e:.1e}{}", if good { "" } else { "  <-- FAIL" });
    };
    let name = |ty: u32| match ty { IQ1_M => "IQ1_M", IQ2_XXS => "IQ2_XXS", IQ2_XS => "IQ2_XS", IQ2_S => "IQ2_S", IQ3_XXS => "IQ3_XXS", IQ3_S => "IQ3_S", IQ4_XS => "IQ4_XS", Q4_K => "Q4_K", Q5_K => "Q5_K", _ => "Q6_K" };
    // a random matrix of `rows` x `k` weights as the file has it in type `ty`, put where the loader puts it; its values, row by row
    let mut fill = |ty: u32, rows: usize, k: usize, to: *mut u8, row: &dyn Fn(usize) -> usize| -> Vec<f32> {
        let (n, mut v) = (rows * k, Vec::with_capacity(rows * k));
        for r in 0..rows { for c in 0..k / 256 {
            let b = iq::made_up(ty, &mut next);
            v.extend(iq::values(ty, &b));
            let q = row(r);
            unsafe { iq::store(&iq::read(ty, &b), iq::parts(to, n), q * (k / 256) + c, |j| place(q, c * 8 + j, k / 32)) };
        } }
        v
    };
    let mut seed3 = 1234567u64;
    let mut rnd = || { seed3 ^= seed3 << 13; seed3 ^= seed3 >> 7; seed3 ^= seed3 << 17; ((seed3 >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    const N: usize = 100; // tokens of a prompt
    let xh: Vec<u16> = (0..N * H).map(|_| f32_to_f16(rnd())).collect();
    let xf: Vec<f32> = xh.iter().map(|&h| f16_to_f32(h)).collect();
    let (dxh, dxf) = (up(xh.as_ptr() as _, xh.len() * 2), up(xf.as_ptr() as _, xf.len() * 4));
    // a shared expert's second half, 8 bits: weights, then scales
    let mut sh2: Vec<u8> = (0..H * XM).map(|_| (rnd() * 127.0) as i8 as u8).collect();
    let sc2: Vec<u16> = (0..H * XM / 32).map(|_| f32_to_f16((rnd() + 1.2) * 4e-4)).collect();
    let v2: Vec<f32> = sh2.iter().enumerate().map(|(i, &w)| w as i8 as f32 * f16_to_f32(sc2[i / 32])).collect();
    sh2.extend(sc2.iter().flat_map(|s| s.to_le_bytes()));
    let dot = |w: &[f32], r: usize, x: &[f64]| w[r * x.len()..(r + 1) * x.len()].iter().zip(x).map(|(a, b)| *a as f64 * b).sum::<f64>();
    let token = |t: usize, k: usize| -> Vec<f64> { xf[t * k..(t + 1) * k].iter().map(|&v| v as f64).collect() };
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let floats = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let halves = |p: Ptr, n: usize| { let mut v = vec![0u16; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 2); s.sync(); v.iter().map(|&h| f16_to_f32(h)).collect::<Vec<f32>>() };
    let (ey, part, us, sy, sg, inter, dsh2) = (hip::malloc(VT * KX * XM * 4), hip::malloc(N * KX * H * 4), hip::malloc(N * H * 4), hip::malloc(N * XM * 4), up([1f32, 1.0, 1.0, 1.0].as_ptr() as _, 16), hip::malloc(N * 8 * XM * 2), up(sh2.as_ptr(), sh2.len()));
    let syv: Vec<f32> = xf[..XM].to_vec();
    s.copy_h2d(sy, syv.as_ptr() as _, XM * 4);
    s.sync();
    // every way to read gate and up with every way to read down, and every type on either side
    for (a, d) in [(IQ1_M, IQ2_XXS), (IQ2_XXS, IQ3_S), (IQ2_XS, IQ3_XXS), (IQ3_S, IQ2_S), (IQ3_S, IQ3_S), (IQ3_S, IQ3_XXS), (IQ3_XXS, IQ1_M), (IQ3_XXS, IQ3_S), (IQ3_XXS, IQ3_XXS), (IQ2_S, IQ2_XS)] {
        let kind = iq::kind(iq::form(a).unwrap(), iq::form(d).unwrap()) as usize;
        let mut slot = vec![0u8; 2 * iq::SLOT]; // the first one stays empty, so that a wrong slot size shows
        let e = unsafe { slot.as_mut_ptr().add(iq::SLOT) };
        let both = fill(a, 2 * XM, H, e, &|r| pair_row(r / XM, r % XM)); // rows: gate, then up
        let down = fill(d, H, XM, unsafe { e.add(iq::DOWN_AT) }, &|r| r);
        let arena = up(slot.as_ptr(), slot.len());
        println!("experts: gate and up {}, down {} (kind {kind})", name(a), name(d));
        let mids: Vec<Vec<f64>> = (0..N).map(|t| { let x = token(t, H); (0..XM).map(|r| silu(dot(&both, r, &x)) * dot(&both, XM + r, &x)).collect() }).collect();
        let outs: Vec<Vec<f64>> = mids[..4].iter().map(|m| (0..H).map(|r| dot(&down, r, m)).collect()).collect();
        // decode: token 0 has the expert at ranks 0 and 5
        let mut route = [0u32; 25];
        for i in 0..8 { route[17 + i] = if i == 0 || i == 5 { 1 } else { u32::MAX }; }
        let r = up(route.as_ptr() as _, 100);
        let f = FfnA { arena, route: r, x: dxf, ey, sh: dsh2, sy, sg, us, part, scale: 1.0, kind: kind as i32 };
        s.launch(module.get("d_ffn1"), (128, 1), 256, &f);
        s.launch(module.get("d_ffn2_t1"), (32 + 256, 1), 128, &f);
        s.sync();
        for k in [0, 5] {
            told("decode, first half", &floats(ey + (k * XM * 4) as Ptr, XM), &mids[0], 1e-6);
            told("decode, second half", &floats(part + (k * H * 4) as Ptr, H), &outs[0], 2e-6);
        }
        let xs: Vec<f64> = syv.iter().map(|&v| v as f64).collect();
        told("decode, shared expert 2", &floats(us, H), &(0..H).map(|r| dot(&v2, r, &xs)).collect::<Vec<_>>(), 1e-6);
        // prompt: 100 tokens, all of them with this expert at rank 3
        #[repr(C)] struct G { e: Ptr, off: u32, cnt: u32 }
        let (g, tasks) = (up(&G { e: arena + iq::SLOT as Ptr, off: 0, cnt: N as u32 } as *const G as _, 16), up((0..N as u32).map(|t| t * 8 + 3).collect::<Vec<_>>().as_ptr() as _, N * 4));
        let x = ExpertA { groups: g, tasks, lat: dxh, inter, part, kind: kind as i32 };
        s.launch(module.get("p_expert1"), (XG.0, 1), XT.1, &x);
        s.launch(module.get("p_expert2"), (XG.1, 1), XT.1, &x);
        s.sync();
        told("prompt, first half (f16 weights and results)", &halves(inter, N * XM), &mids.concat(), 6e-4);
        let y = floats(part, N * KX * H);
        let got: Vec<f32> = (0..4).flat_map(|t| y[(t * KX + 3) * H..(t * KX + 4) * H].to_vec()).collect();
        told("prompt, second half", &got, &outs.concat(), 6e-4);
        // the processor's kernels on the same expert
        let w = super::maths::E::new(e, super::maths::IQ + kind);
        let mut one = vec![0f32; H];
        unsafe { super::maths::expert(w, &[xf.as_ptr()], &[one.as_mut_ptr()], &mut vec![]) };
        told("processor", &one, &outs[0], 2e-6);
        let (mut m1, mut o1) = (vec![0f32; XM], vec![0f32; H]);
        unsafe { super::maths::layer1(w, xf.as_ptr(), 0, XM, m1.as_mut_ptr()); for q in 0..super::maths::PIECES { super::maths::layer2(w, m1.as_ptr(), q, o1.as_mut_ptr()); } }
        told("processor, a token alone", &o1, &outs[0], 2e-6);
        for p in [arena, r, g, tasks] { hip::free(p); }
    }
    // the projections: a file's blocks one after the other, row by row
    let mut seed2 = 77u64;
    let mut bits = || { seed2 ^= seed2 << 13; seed2 ^= seed2 >> 7; seed2 ^= seed2 << 17; (seed2 >> 16) as u32 };
    let out = hip::malloc(N * 512 * 4);
    for (ty, k, rows) in [(Q4_K, 2048, 200), (Q5_K, 2048, 132), (IQ4_XS, 2048, 260), (Q4_K, 4096, 136), (Q5_K, 4096, 64), (Q6_K, 4096, 132), (IQ4_XS, 4096, 4)] {
        let (mut m, mut v) = (vec![0u8; kq::size(ty, rows * k)], Vec::with_capacity(rows * k));
        for i in 0..rows * k / 256 {
            let mut b: Vec<u8> = (0..kq::bytes(ty)).map(|_| bits() as u8).collect();
            for at in match ty { Q6_K => vec![208], IQ4_XS => vec![0], _ => vec![0, 2] } { b[at..at + 2].copy_from_slice(&f32_to_f16(if ty == Q6_K { 1e-5 } else { 1e-4 } + (bits() % 100) as f32 * 1e-6).to_le_bytes()); }
            v.extend(kq::values(ty, &b));
            unsafe { kq::store(ty, &kq::read(ty, &b), kq::parts(m.as_mut_ptr(), rows * k), i, |j| i * 8 + j) };
        }
        let mat = Mat { w: up(m.as_ptr(), m.len()), s: 0, k, n: rows, scale: 1.0, k6: false, kq: ty };
        println!("a projection in {}, {rows} rows of {k}", name(ty));
        let stride = rows + 12;
        for t in 1..=VT {
            s.launch(module.get(&format!("d_mulk_{k}_t{t}")), (groups(rows, 4), 1), if k == 2048 { 64 } else { 128 }, &MulK { w: mat.w, x: dxf, y: out, rows: stride as i32, n: rows as i32, fmt: mat.fmt() });
            let x = token(t - 1, k);
            told(&format!("decode, token {t} of {t}"), &floats(out + ((t - 1) * stride * 4) as Ptr, rows), &(0..rows).map(|r| dot(&v, r, &x)).collect::<Vec<_>>(), 2e-6);
        }
        let n = N * H / k;
        let want: Vec<f64> = (0..n).flat_map(|t| { let x = token(t, k); (0..rows).map(|r| dot(&v, r, &x)).collect::<Vec<_>>() }).collect();
        for along_rows in [false, true] { // both shapes of hip::tiles
            let g = if along_rows { (groups(rows, 128), groups(n, 128)) } else { (groups(n, 128), groups(rows, 128)) };
            s.launch(module.get("p_mul_k"), g, 128, &PMulK { w: mat.w, x: dxh, y: out, t: n as i32, k: k as i32, n: rows as i32, stride: stride as i32, fmt: mat.fmt(), rows: along_rows as i32 });
            let y = halves(out, n * stride);
            let got: Vec<f32> = (0..n).flat_map(|t| y[t * stride..t * stride + rows].to_vec()).collect();
            told(if along_rows { "prompt, groups along the rows" } else { "prompt (f16 weights and results)" }, &got, &want, 6e-4);
        }
        hip::free(mat.w);
    }
    // the words: bf16, 2048 numbers each, straight from the file's bytes
    println!("words as bf16");
    let table: Vec<u16> = (0..8 * H).map(|_| (f32::to_bits(rnd() * 0.1) >> 16) as u16).collect();
    let ids = [5u32, 0, 7, 2];
    let (dt, di, st, past) = (up(table.as_ptr() as _, table.len() * 2), up(ids.as_ptr() as _, 16), hip::malloc(4 * WIDE * 4), hip::malloc(64));
    s.launch(module.get("d_embed"), (4, 1), 64, &Embed { table: dt, ids: di, st, past });
    let want: Vec<f64> = ids.iter().flat_map(|&id| (0..WIDE).map(move |i| (id as usize, i))).map(|(id, i)| f32::from_bits((table[id * H + i % H] as u32) << 16) as f64).collect();
    told("a word in all four streams", &floats(st, 4 * WIDE), &want, 1e-9);
    for p in [dxh, dxf, ey, part, us, sy, sg, inter, dsh2, out, dt, di, st, past] { hip::free(p); }
    if fail { return Err("iq-test: FAIL".into()); }
    println!("iq-test: PASS");
    Ok(())
}

/// `pyroclast gdn-test [T]`: the prompt kernels of the linear attention alone, on made-up data for T tokens, without the model;
/// compared with the same recurrence in f64 on the CPU. For trying a changed kernel on the card with nothing else running.
pub fn gdn_test(t: usize) -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const D: usize = 128;
    let module = Module::load(code())?;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    // neighbouring tokens have similar keys, as in real text: the hard case for working on 16 at a time
    let like: Vec<f32> = (0..2048).map(|_| rnd() * 1.5).collect();
    let c: Vec<u16> = (0..t * GCONV).map(|i| f32_to_f16(match i % GCONV { k @ 2048..4096 => like[k - 2048] + rnd() * 0.6, _ => rnd() * 1.7 })).collect();
    let x: Vec<u16> = (0..t * GDIM).map(|_| f32_to_f16(rnd() * 3.0)).collect();
    let a_neg: Vec<f32> = (0..HV).map(|_| -(rnd() * 3.0 - 2.0).exp()).collect();
    let dt: Vec<f32> = (0..HV).map(|_| rnd()).collect();
    let ssm: Vec<f32> = (0..HV * D * D).map(|_| rnd() * 0.1).collect();
    // the recurrence in f64
    let mut sr: Vec<f64> = ssm.iter().map(|&v| v as f64).collect();
    let mut yr = vec![0f64; t * HV * D];
    let sp = |v: f64| if v > 20.0 { v } else { v.exp().ln_1p() };
    for tt in 0..t {
        let cv = |i: usize| f16_to_f32(c[tt * GCONV + i]) as f64;
        let xv = |i: usize| f16_to_f32(x[tt * GDIM + i]) as f64;
        for h in 0..HV {
            let hk = h % 16;
            let unit = |off: usize, by: f64| -> Vec<f64> { let v: Vec<f64> = (0..D).map(|i| cv(off + i)).collect(); let n = (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt().recip() * by; v.iter().map(|x| x * n).collect() };
            let (q, k) = (unit(hk * D, 0.08838834764831845), unit(2048 + hk * D, 1.0));
            let decay = (a_neg[h] as f64 * sp(xv(GCONV + HV * D + HV + h) + dt[h] as f64)).exp();
            let beta = 1.0 / (1.0 + (-xv(GCONV + HV * D + h)).exp());
            for r in 0..D {
                let row = &mut sr[(h * D + r) * D..(h * D + r + 1) * D];
                for v in row.iter_mut() { *v *= decay; }
                let mem: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                let u = (cv(4096 + h * D + r) - mem) * beta;
                for (s, k) in row.iter_mut().zip(&k) { *s += k * u; }
                yr[(tt * HV + h) * D + r] = row.iter().zip(&q).map(|(a, b)| a * b).sum();
            }
        }
    }
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); p };
    let (dc, dx, da, ddt, din) = (up(c.as_ptr() as _, c.len() * 2), up(x.as_ptr() as _, x.len() * 2), up(a_neg.as_ptr() as _, HV * 4), up(dt.as_ptr() as _, HV * 4), up(ssm.as_ptr() as _, ssm.len() * 4));
    let (dout, dprep, dco) = (hip::malloc(ssm.len() * 4), hip::malloc((t * PREP * 4).max(t.div_ceil(16) * BLOCK)), hip::malloc(t.next_multiple_of(16) * HV * D * 2));
    let a = PGdn { x: dx, c: dc, conv: 0, a: da, dt: ddt, norm: 0, conv_in: 0, conv_out: 0, ssm_in: din, ssm_out: dout, o: dco, prep: dprep, t: t as i32, eps: 1e-6 };
    let mut errors = vec![];
    for (what, first, grid1, second, grid2) in [("token by token, FP32", "p_gdn_prep", (N_GDN, t as u32), "p_gdn", (NV, 32)), ("matrix units", "p_gdn_blocks", (NV, groups(t, 16)), "p_gdn_scan", (NV, 8))] {
        let (k1, k2) = (module.get(first), module.get(second));
        let mut ms = [f64::MAX; 2];
        for _ in 0..5 {
            for (k, g, m) in [(k1, grid1, 0), (k2, grid2, 1)] { let t0 = Instant::now(); s.launch(k, g, 32, &a); s.sync(); ms[m] = ms[m].min(t0.elapsed().as_secs_f64() * 1000.0); }
        }
        let mut o = vec![0u16; t * HV * D];
        let mut st = vec![0f32; ssm.len()];
        s.copy_d2h(o.as_mut_ptr() as _, dco, o.len() * 2);
        s.copy_d2h(st.as_mut_ptr() as _, dout, st.len() * 4);
        s.sync();
        let off = |v: &mut dyn Iterator<Item = (f64, f64)>| { let (mut e, mut b) = (0.0, 0.0); for (g, r) in v { e += (g - r) * (g - r); b += r * r; } (e / b).sqrt() };
        let eo = off(&mut o.iter().zip(&yr).map(|(&g, &r)| (f16_to_f32(g) as f64, r)));
        let es = off(&mut st.iter().zip(&sr).map(|(&g, &r)| (g as f64, r)));
        println!("{t} tokens, {what:22}: {:.3} + {:.3} ms; output off by {eo:.2e} (rounding to f16 alone: ~2.1e-4), state by {es:.2e}", ms[0], ms[1]);
        errors.push((eo, es));
    }
    for p in [dc, dx, da, ddt, din, dout, dprep, dco] { hip::free(p); }
    // NaN fails too
    if !(errors[0].0 < 4e-4 && errors[0].1 < 1e-5 && errors[1].0 < errors[0].0 * 1.02 && errors[1].1 < 1e-6) { return Err("gdn-test: FAIL".into()); }
    println!("gdn-test: PASS");
    Ok(())
}

// Decode kernels that exist once per number of tokens in the pass; index with T - 1.
batch_kernels! { d_mul_2048 d_mul_4096 d_mulq_4096 d_head d_head6 d_low d_lowh d_lin d_proj d_mix d_mix_head d_ffn_a d_ffn2 d_ffn2_both d_idx_score d_idx_score4 d_idx_score8 d_mulk_2048 d_mulk_4096; d_join = JOIN }

fn spill_test_kind(module: &Module, kv: Kv) -> Result<(), String> {
    use crate::gguf::f32_to_f16;
    const AD: usize = 256;
    const AK: usize = 2;
    const ID: usize = 128;
    const IH: usize = 4;
    const ADIM: usize = 9856;
    const KEYS: usize = 2304;
    const FLASH_SPLIT: usize = 8;
    let k = |n: &str| module.get(n);
    let s = Stream::new();
    let (total_blocks, win, first, mask) = (3usize, 2usize, 1usize, 1u32);
    let (kvb, kv_layer) = (kv_block(kv)?, KV_POS * kvq::per_position(kv));
    let (kvk, kvkl) = (kv_kv_block(kv), kv_kv_layer(kv));
    let (idx_layer, idx_block) = (KV_IDX_LAYER, KV_IDX_BLOCK);
    debug_assert_eq!(kvkl + idx_layer, kv_layer);
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 8388608.0) - 1.0 };
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let read = |p: Ptr, n: usize| { let mut v = vec![0u8; n]; s.copy_d2h(v.as_mut_ptr(), p, n); v };
    let check = |name: &str, p0: Ptr, p1: Ptr, n: usize| -> Result<(), String> {
        let (a, b) = (read(p0, n), read(p1, n));
        if a == b { return Ok(()); }
        let at = a.iter().zip(&b).position(|(x, y)| x != y).unwrap_or(0);
        Err(format!("{name}: differs at byte {at} ({} vs {})", a[at], b[at]))
    };

    let nbytes = total_blocks * kvb;
    let mut norm_host = vec![0u16; nbytes / 2];
    for (i, v) in norm_host.iter_mut().enumerate() {
        let z = (i as u32).wrapping_mul(0x9E37_79B9) ^ ((i as u32) >> 7);
        *v = 0x3000 | ((z >> 15) & 0x07FF) as u16;
    }
    let raw = unsafe { std::slice::from_raw_parts(norm_host.as_ptr() as *const u8, nbytes) };
    let mut idx_host = vec![0u8; total_blocks * idx_block];
    let mut win_host = vec![0u8; win * kvk];
    let mut spill_host = vec![0u8; first * kvk];
    for b in 0..total_blocks {
        for l in 0..ATTN {
            let src = (total_blocks - 1 - b) * kvb + l * kv_layer;
            if b >= first {
                let d = (b & mask as usize) * kvk + l * kvkl;
                win_host[d..d + kvkl].copy_from_slice(&raw[src..src + kvkl]);
            } else {
                let d = b * kvk + l * kvkl;
                spill_host[d..d + kvkl].copy_from_slice(&raw[src..src + kvkl]);
            }
            let idst = (total_blocks - 1 - b) * idx_block + l * idx_layer;
            idx_host[idst..idst + idx_layer].copy_from_slice(&raw[src + kvkl..src + kv_layer]);
        }
    }
    let mut stream_host = Vec::with_capacity(idx_host.len() + win_host.len());
    stream_host.extend_from_slice(&idx_host);
    stream_host.extend_from_slice(&win_host);
    let norm_dev = up(norm_host.as_ptr() as _, nbytes);
    let stream_dev = up(stream_host.as_ptr(), stream_host.len());
    let spill_dev = up(spill_host.as_ptr(), spill_host.len());
    let stage_dev = hip::malloc(kv_stage_layer(kv));
    s.copy_h2d(stage_dev, unsafe { spill_host.as_ptr().add(kvkl) }, kv_stage_layer(kv));
    s.sync();
    let norm_end = norm_dev + nbytes as Ptr;
    let win_base = stream_dev + idx_host.len() as Ptr;
    let kbytes = if kv == Kv::F16 { AK * AD * 2 } else { AK * kvq::head(kv) };
    let vbytes = 4 * kbytes;
    let norm_layer = |b: usize, l: usize| norm_dev + ((total_blocks - 1 - b) * kvb + l * kv_layer) as Ptr;
    let stream_layer = |b: usize, l: usize| if b >= first { win_base + ((b & mask as usize) * kvk + l * kvkl) as Ptr } else { spill_dev + (b * kvk + l * kvkl) as Ptr };
    let norm_k = |pos: usize, l: usize| norm_layer(pos / KV_POS, l) + ((pos % KV_POS) * kbytes) as Ptr;
    let stream_k = |pos: usize, l: usize| stream_layer(pos / KV_POS, l) + ((pos % KV_POS) * kbytes) as Ptr;
    let norm_v = |pos: usize, l: usize| norm_layer(pos / KV_POS, l) + (KV_POS * kbytes + (pos % KV_POS / 4) * vbytes) as Ptr;
    let stream_v = |pos: usize, l: usize| stream_layer(pos / KV_POS, l) + (KV_POS * kbytes + (pos % KV_POS / 4) * vbytes) as Ptr;
    let norm_raw = |pos: usize, l: usize| norm_layer(pos / KV_POS, l) + (KV_POS * 2 * kbytes + (pos % KV_POS) * ID * 2) as Ptr;
    let stream_raw = |pos: usize, l: usize| stream_layer(pos / KV_POS, l) + (KV_POS * 2 * kbytes + (pos % KV_POS) * ID * 2) as Ptr;
    let norm_blk = |pos: usize, l: usize| norm_layer(pos / KV_POS, l) + (kvkl + (pos % KV_POS / 4) * ID * 2) as Ptr;
    let stream_blk = |pos: usize, l: usize| win_base - (((pos / KV_POS) + 1) * idx_block) as Ptr + (l * idx_layer + (pos % KV_POS / 4) * ID * 2) as Ptr;
    let same_pos = |pos: usize, l: usize| -> Result<(), String> {
        check(&format!("K {kv:?} pos {pos} layer {l}"), norm_k(pos, l), stream_k(pos, l), kbytes)?;
        check(&format!("V {kv:?} pos {pos} layer {l}"), norm_v(pos, l), stream_v(pos, l), vbytes)?;
        check(&format!("raw {kv:?} pos {pos} layer {l}"), norm_raw(pos, l), stream_raw(pos, l), ID * 2)?;
        check(&format!("blk {kv:?} pos {pos} layer {l}"), norm_blk(pos, l), stream_blk(pos, l), ID * 2)?;
        Ok(())
    };
    let normal_suf = match kv { Kv::F16 => "", Kv::Nvfp4 => "_n", Kv::Q4 => "_q", _ => "_i" };
    let stream_suf = match kv { Kv::F16 => "", Kv::Nvfp4 => "n", Kv::Q4 => "q", _ => "i" };
    let idx_norm = match kv { Kv::F16 => "", Kv::Int8 => "8", _ => "4" };

    let xf_host: Vec<f32> = (0..ADIM).map(|_| rnd()).collect();
    let x16_host: Vec<u16> = xf_host.iter().map(|&v| f32_to_f16(v)).collect();
    let (dxf, dx16) = (up(xf_host.as_ptr() as _, ADIM * 4), up(x16_host.as_ptr() as _, ADIM * 2));
    let (nq_h, nk_h): (Vec<f32>, Vec<f32>) = ((0..AD).map(|i| 0.7 + 0.01 * i as f32).collect(), (0..AD).map(|i| 0.8 + 0.005 * i as f32).collect());
    let (niq_h, nik_h): (Vec<f32>, Vec<f32>) = ((0..ID).map(|i| 0.7 + 0.01 * i as f32).collect(), (0..ID).map(|i| 0.8 + 0.005 * i as f32).collect());
    let rot_n = (1024 + (total_blocks * KV_POS >> 10) + 2) * 64;
    let rot_h: Vec<f32> = (0..rot_n).map(|_| rnd() * 0.5).collect();
    let (dnq, dnk, dniq, dnik, drot) = (up(nq_h.as_ptr() as _, AD * 4), up(nk_h.as_ptr() as _, AD * 4), up(niq_h.as_ptr() as _, ID * 4), up(nik_h.as_ptr() as _, ID * 4), up(rot_h.as_ptr() as _, rot_n * 4));
    let (dq, diq) = (hip::malloc(AH * AD * 4), hip::malloc(IH * ID * 4));
    for pos in [3usize, KV_POS + 3, 2 * KV_POS + 3] {
        let na = AttnA { x: dxf, kv: norm_end, q: dq, iq: diq, nq: dnq, nk: dnk, niq: dniq, nik: dnik, rot: drot, y: 0, score: 0, blocks: 0, list: 0, dots: 0, part: 0, layer: 3, pos: pos as i32, t: 1, chunk: 32, stride: 1, eps: 1e-6, placed: 0, shift: 0, place: 0 };
        let sa = AttnAS { x: dxf, kv: norm_end, q: dq, iq: diq, nq: dnq, nk: dnk, niq: dniq, nik: dnik, rot: drot, y: 0, score: 0, blocks: 0, list: 0, dots: 0, part: 0, layer: 3, pos: pos as i32, t: 1, chunk: 32, stride: 1, eps: 1e-6, placed: 0, shift: 0, place: 0, win_base, spill: spill_dev, win_mask: mask, first: first as u32, stage: 0 };
        s.launch(k(&format!("d_attn_prep{normal_suf}")), (N_PREP, 1), 256, &na);
        s.launch(k(&format!("d_attn_prep_s{stream_suf}")), (N_PREP, 1), 256, &sa);
        s.sync();
        same_pos(pos, 3)?;
        let pa = AttnA { x: dx16, ..na };
        let psa = AttnAS { x: dx16, ..sa };
        s.launch(k(&format!("p_attn_prep{normal_suf}")), (N_PREP, 1), 256, &pa);
        s.launch(k(&format!("p_attn_prep_s{stream_suf}")), (N_PREP, 1), 256, &psa);
        s.sync();
        same_pos(pos, 3)?;
    }

    let stride = total_blocks * KV_POS / 4;
    let tc = 2usize;
    let ipos = total_blocks * KV_POS - tc;
    let ip_host: Vec<f32> = (0..tc * IH * ID).map(|_| rnd()).collect();
    let dip = up(ip_host.as_ptr() as _, ip_host.len() * 4);
    let (psc0, psc1) = (hip::malloc(tc * stride * 4), hip::malloc(tc * stride * 4));
    s.zero(psc0, tc * stride * 4);
    s.zero(psc1, tc * stride * 4);
    let pna = AttnA { x: 0, kv: norm_end, q: 0, iq: dip, nq: 0, nk: 0, niq: 0, nik: 0, rot: 0, y: 0, score: psc0, blocks: 0, list: 0, dots: 0, part: 0, layer: 2, pos: ipos as i32, t: tc as i32, chunk: 64, stride: stride as i32, eps: 1e-6, placed: 0, shift: 0, place: 0 };
    let psa = AttnAS { x: pna.x, kv: pna.kv, q: pna.q, iq: pna.iq, nq: pna.nq, nk: pna.nk, niq: pna.niq, nik: pna.nik, rot: pna.rot, y: pna.y, score: psc1, blocks: pna.blocks, list: pna.list, dots: pna.dots, part: pna.part, layer: pna.layer, pos: pna.pos, t: pna.t, chunk: pna.chunk, stride: pna.stride, eps: pna.eps, placed: pna.placed, shift: pna.shift, place: pna.place, win_base, spill: spill_dev, win_mask: mask, first: first as u32, stage: 0 };
    s.launch(k(&format!("p_idx_score{idx_norm}")), (groups(stride, 128), tc as u32), 32, &pna);
    s.launch(k("p_idx_score_s"), (groups(stride, 128), tc as u32), 32, &psa);
    s.sync();
    check(&format!("p_idx_score {kv:?}"), psc0, psc1, tc * stride * 4)?;
    for batch in 1..=VT {
        let p = total_blocks * KV_POS - batch;
        let ih: Vec<f32> = (0..batch * IH * ID).map(|_| rnd()).collect();
        let di = up(ih.as_ptr() as _, ih.len() * 4);
        let (sc0, sc1) = (hip::malloc(batch * stride * 4), hip::malloc(batch * stride * 4));
        s.zero(sc0, batch * stride * 4);
        s.zero(sc1, batch * stride * 4);
        let na = AttnA { x: 0, kv: norm_end, q: 0, iq: di, nq: 0, nk: 0, niq: 0, nik: 0, rot: 0, y: 0, score: sc0, blocks: 0, list: 0, dots: 0, part: 0, layer: 2, pos: p as i32, t: batch as i32, chunk: 32, stride: stride as i32, eps: 1e-6, placed: 0, shift: 0, place: 0 };
        let sa = AttnAS { x: na.x, kv: na.kv, q: na.q, iq: na.iq, nq: na.nq, nk: na.nk, niq: na.niq, nik: na.nik, rot: na.rot, y: na.y, score: sc1, blocks: na.blocks, list: na.list, dots: na.dots, part: na.part, layer: na.layer, pos: na.pos, t: na.t, chunk: na.chunk, stride: na.stride, eps: na.eps, placed: na.placed, shift: na.shift, place: na.place, win_base, spill: spill_dev, win_mask: mask, first: first as u32, stage: 0 };
        s.launch(k(&format!("d_idx_score{idx_norm}_t{batch}")), (groups(stride, 16), 1), 32, &na);
        s.launch(k(&format!("d_idx_score_s_t{batch}")), (groups(stride, 16), 1), 32, &sa);
        s.sync();
        check(&format!("d_idx_score {kv:?} T{batch}"), sc0, sc1, batch * stride * 4)?;
    }

    let at = 2usize;
    let apos = total_blocks * KV_POS - at - 1;
    let chunk = 64usize;
    let any_keys = 512 * 4 + 3;
    let q_host: Vec<f32> = (0..at * AH * AD).map(|_| rnd() * 0.3).collect();
    let dq_a = up(q_host.as_ptr() as _, q_host.len() * 4);
    let xgate_host: Vec<u16> = (0..at * ADIM).map(|_| f32_to_f16(rnd() * 2.0)).collect();
    let dxgate = up(xgate_host.as_ptr() as _, xgate_host.len() * 2);
    let picks = [0usize, 1, 3, KV_POS - 1, KV_POS, KV_POS + 1, KV_POS + 3, 2 * KV_POS - 1, 2 * KV_POS, 2 * KV_POS + 1, total_blocks * KV_POS - 1];
    let list_host: Vec<i32> = (0..at * KEYS).map(|i| picks[(i + i / KEYS) % picks.len()] as i32).collect();
    let dl = up(list_host.as_ptr() as _, list_host.len() * 4);
    let w_host: Vec<f32> = (0..at * AH * KEYS).map(|_| rnd().abs() * 0.05 + 0.001).collect();
    let dw = up(w_host.as_ptr() as _, w_host.len() * 4);
    let chunks = KEYS / chunk;
    let (dots0, dots1) = (hip::malloc(at * AH * KEYS * 4), hip::malloc(at * AH * KEYS * 4));
    let (part0, part1) = (hip::malloc(at * chunks * AH * AD * 4), hip::malloc(at * chunks * AH * AD * 4));
    let (y0, y1) = (hip::malloc(at * AH * AD * 2), hip::malloc(at * AH * AD * 2));
    let mk_a = |dots: Ptr, part: Ptr, y: Ptr, list: Ptr| AttnA { x: dxgate, kv: norm_end, q: dq_a, iq: 0, nq: 0, nk: 0, niq: 0, nik: 0, rot: 0, y, score: 0, blocks: 0, list, dots, part, layer: 1, pos: apos as i32, t: at as i32, chunk: chunk as i32, stride: ((apos + at) / 4).max(1) as i32, eps: 1e-6, placed: 0, shift: 0, place: 0 };
    let mk_sa = |dots: Ptr, part: Ptr, y: Ptr, list: Ptr| { let a = mk_a(dots, part, y, list); AttnAS { x: a.x, kv: a.kv, q: a.q, iq: a.iq, nq: a.nq, nk: a.nk, niq: a.niq, nik: a.nik, rot: a.rot, y: a.y, score: a.score, blocks: a.blocks, list: a.list, dots: a.dots, part: a.part, layer: a.layer, pos: a.pos, t: a.t, chunk: a.chunk, stride: a.stride, eps: a.eps, placed: a.placed, shift: a.shift, place: a.place, win_base, spill: spill_dev, win_mask: mask, first: first as u32, stage: stage_dev } };
    let an = mk_a(dots0, part0, y0, dl);
    let as_ = mk_sa(dots1, part1, y1, dl);
    let g = (groups(any_keys, chunk), at as u32);
    s.zero(dots0, at * AH * KEYS * 4);
    s.zero(dots1, at * AH * KEYS * 4);
    s.launch(k(&format!("a_dot{normal_suf}")), g, 32, &an);
    s.launch(k(&format!("a_dot_s{stream_suf}")), g, 32, &as_);
    s.sync();
    check(&format!("a_dot {kv:?}"), dots0, dots1, at * AH * KEYS * 4)?;
    let anw = AttnA { dots: dw, ..an };
    let asw = AttnAS { dots: dw, ..as_ };
    s.zero(part0, at * chunks * AH * AD * 4);
    s.zero(part1, at * chunks * AH * AD * 4);
    s.launch(k(&format!("a_val{normal_suf}")), g, 32, &anw);
    s.launch(k(&format!("a_val_s{stream_suf}")), g, 32, &asw);
    s.sync();
    check(&format!("a_val {kv:?}"), part0, part1, at * chunks * AH * AD * 4)?;
    s.zero(y0, at * AH * AD * 2);
    s.zero(y1, at * AH * AD * 2);
    s.launch(k(&format!("p_attn_exact{normal_suf}")), (NA, at as u32), 256, &an);
    s.launch(k(&format!("p_attn_exact_s{stream_suf}")), (NA, at as u32), 256, &as_);
    s.sync();
    check(&format!("p_attn_exact {kv:?}"), y0, y1, at * AH * AD * 2)?;

    let fd_len = at * FLASH_SPLIT * AH * 2 * 4;
    let fp_len = at * FLASH_SPLIT * AH * AD * 4;
    let (fd0, fd1) = (hip::malloc(fd_len), hip::malloc(fd_len));
    let (fp0, fp1) = (hip::malloc(fp_len), hip::malloc(fp_len));
    let fan = mk_a(fd0, fp0, y0, dl);
    let fas = mk_sa(fd1, fp1, y1, dl);
    let (flash_n, flash_s, flash_plain_n, flash_plain_s) = if kv == Kv::Int8 {
        ("p_int8_list".to_string(), "p_int8_list_s".to_string(), "p_int8".to_string(), "p_int8_s".to_string())
    } else {
        (format!("p_flash_list{normal_suf}"), format!("p_flash_list_s{stream_suf}"), format!("p_flash{normal_suf}"), format!("p_flash_s{stream_suf}"))
    };
    s.zero(fd0, fd_len); s.zero(fd1, fd_len);
    s.zero(fp0, fp_len); s.zero(fp1, fp_len);
    s.launch(k(&flash_n), ((2 * FLASH_SPLIT) as u32, at as u32), 128, &fan);
    s.launch(k(&flash_s), ((2 * FLASH_SPLIT) as u32, at as u32), 128, &fas);
    s.sync();
    check(&format!("flash_list dots {kv:?}"), fd0, fd1, fd_len)?;
    check(&format!("flash_list part {kv:?}"), fp0, fp1, fp_len)?;
    let pshort = 2000usize;
    let mut an2 = AttnA { pos: pshort as i32, list: 0, dots: fd0, part: fp0, ..an };
    let mut as2 = AttnAS { pos: pshort as i32, list: 0, dots: fd1, part: fp1, ..as_ };
    an2.y = y0; as2.y = y1;
    s.zero(fd0, fd_len); s.zero(fd1, fd_len);
    s.zero(fp0, fp_len); s.zero(fp1, fp_len);
    s.launch(k(&flash_plain_n), ((2 * FLASH_SPLIT) as u32, at as u32), 128, &an2);
    s.launch(k(&flash_plain_s), ((2 * FLASH_SPLIT) as u32, at as u32), 128, &as2);
    s.sync();
    check(&format!("flash dots {kv:?}"), fd0, fd1, fd_len)?;
    check(&format!("flash part {kv:?}"), fp0, fp1, fp_len)?;

    // Streamed fast search chooses the same blocks as the normal kernels.
    let (st_t, st_pos, st_stride) = (4usize, total_blocks * KV_POS - 4, (total_blocks * KV_POS) / 4);
    let st_iq: Vec<f32> = (0..st_t * IH * ID).map(|_| rnd() * 0.2).collect();
    let st_nik: Vec<f32> = (0..ID).map(|i| 0.8 + 0.005 * i as f32).collect();
    let (st_diq, st_dnik) = (up(st_iq.as_ptr() as _, st_iq.len() * 4), up(st_nik.as_ptr() as _, ID * 4));
    let (st_sc0, st_sc1) = (hip::malloc(st_t * st_stride * 4), hip::malloc(st_t * st_stride * 4));
    let st_blocks = (hip::malloc(st_t * 512 * 4), hip::malloc(st_t * 512 * 4));
    let st_list = (hip::malloc(st_t * KEYS * 4), hip::malloc(st_t * KEYS * 4));
    let (st_dots, st_count) = (hip::malloc(st_t * 4), hip::malloc(st_t * 4));
    let st_an = AttnA { x: 0, kv: norm_end, q: 0, iq: st_diq, nq: 0, nk: 0, niq: 0, nik: st_dnik, rot: 0, y: 0, score: st_sc0, blocks: st_blocks.0, list: st_list.0, dots: st_dots, part: 0, layer: 2, pos: st_pos as i32, t: st_t as i32, chunk: -1, stride: st_stride as i32, eps: 0.0, placed: 0, shift: 0, place: 0 };
    let st_as = AttnAS { x: 0, kv: norm_end, q: 0, iq: st_diq, nq: 0, nk: 0, niq: 0, nik: st_dnik, rot: 0, y: 0, score: st_sc1, blocks: st_blocks.1, list: st_list.1, dots: st_dots, part: 0, layer: 2, pos: st_pos as i32, t: st_t as i32, chunk: -1, stride: st_stride as i32, eps: 0.0, placed: 0, shift: 0, place: 0, win_base, spill: spill_dev, win_mask: mask, first: first as u32, stage: 0 };
    let st_sent = vec![0xFFFF_FFFEu32; st_t * KEYS];
    for (sc, bl, li) in [(st_sc0, st_blocks.0, st_list.0), (st_sc1, st_blocks.1, st_list.1)] {
        s.copy_h2d(bl, st_sent.as_ptr() as _, st_t * 512 * 4);
        s.copy_h2d(li, st_sent.as_ptr() as _, st_t * KEYS * 4);
        s.copy_h2d(sc, vec![0u8; st_t * st_stride * 4].as_ptr(), st_t * st_stride * 4);
    }
    s.sync();
    let st_g = (st_t as u32 / 4, groups(st_stride, 128));
    let st_of = match kv { Kv::F16 => "", Kv::Int8 => "8", _ => "4" };
    let ([nf, na, nr], [sf, sa, sr]) = ([format!("p_find{st_of}"), format!("p_among{st_of}"), format!("p_rest{st_of}")].map(|n| k(&n)), ["p_find_s", "p_among_s", "p_rest_s"].map(k));
    s.launch(nf, st_g, 32, &st_an); s.launch(na, (st_t as u32, 1), 256, &st_an); s.launch(nr, (st_t as u32, 1), 256, &st_an);
    s.launch(sf, st_g, 32, &st_as); s.launch(sa, (st_t as u32, 1), 256, &st_as); s.launch(sr, (st_t as u32, 1), 256, &st_as);
    s.sync();
    check(&format!("p_find {kv:?}"), st_sc0, st_sc1, st_t * st_stride * 4)?;
    check(&format!("p_among blocks {kv:?}"), st_blocks.0, st_blocks.1, st_t * 512 * 4)?;
    check(&format!("p_rest blocks {kv:?}"), st_blocks.0, st_blocks.1, st_t * 512 * 4)?;
    check(&format!("p_among list {kv:?}"), st_list.0, st_list.1, st_t * KEYS * 4)?;
    let _ = st_count;
    for p in [st_diq, st_dnik, st_sc0, st_sc1, st_blocks.0, st_blocks.1, st_list.0, st_list.1, st_dots, st_count] { hip::free(p); }
    hip::free(stage_dev);
    Ok(())
}

pub fn spill_test() -> Result<(), String> {
    let module = Module::load(hip::gpu().qwen4())?;
    for kv in [Kv::F16, Kv::Nvfp4, Kv::Q4, Kv::Int8] {
        spill_test_kind(&module, kv)?;
        println!("spill-test (Qwen4 {}): PASS", kv.name());
    }
    Ok(())
}

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy, Default)]
struct Scratch {
    /// the four streams, normalized streams, a mixer's middle, how much of the next update each stream takes
    st: Ptr, xn: Ptr, lo: Ptr, inj: Ptr,
    /// inputs of the attentions and of the experts, results of the attentions and of the shared expert
    xa: Ptr, lat: Ptr, um: Ptr, us: Ptr,
    logits: Ptr, inter: Ptr, part: Ptr, proj: Ptr, conv: Ptr, o: Ptr, emb: Ptr, iq: Ptr, aq: Ptr, blocks: Ptr, list: Ptr, groups: Ptr, tasks: Ptr,
    score: Ptr, score_len: usize, dots: Ptr, apart: Ptr, abatch: usize,
    route: Ptr, sy: Ptr, ey: Ptr, sg: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, red: Ptr, vocab: Ptr, token: Ptr,
    past: Ptr, // every token of the sequence by position, for the n-grams
    place: Ptr, // positions of a chunk's tokens, with pictures
    join: Ptr, dst: Ptr, dkv: Ptr, // draft head: input, its own four streams, keys and values
}

/// What each chat has of its own besides its state: the draft head's keys and values, and the list of its tokens for the n-grams.
#[derive(Default)]
struct Own { dkv: Ptr, past: Ptr }
impl Own { fn new(v: &mut Vram) -> Own { Own { dkv: v.get((KV_POS + SEEN) * 1024), past: v.get((1 << 20) * 4 + 4096) } } }

impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram) -> Scratch {
        Scratch {
            route: v.get(2048), sy: v.get(VT * XM * 4), ey: v.get(VT * KX * XM * 4), sg: v.get(256), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024),
            red: v.get(VT * 2048), vocab: v.get(VT * LOGITS * 4), token: v.get(256), past: v.get((1 << 20) * 4 + 4096), place: v.get((16384 + 8) * 8),
            join: v.get(VT * 2 * WIDE * 4), dst: v.get(VT * WIDE * 4), dkv: v.get((KV_POS + SEEN) * 1024), ..Scratch::default()
        }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        let one = c <= VT; // decode: FP32 everywhere
        let (sub, abatch, f) = (c.min(SUB), c.min(ABATCH), if one { 4 } else { 2 });
        let (dots, apart) = (abatch * AH * KEYS * 4, abatch * KEYS.div_ceil(if one { 32 } else { 64 }) * AH * 256 * 4);
        let part = if one { (VT * KX * H * 4).max((VT + 1) * ctx) } else { (c * KX * H * 4).max(64 << 20) };
        let (partp, interp) = (get(part), get(if one { dots + apart } else { (TASKS.min(c * KX).max(c) * XM * 2).max(dots + apart).max(SUB * PREP * 4).max(SUB / 16 * BLOCK) }));
        Scratch {
            st: get(c * WIDE * 4), xn: get(sub * WIDE * f), lo: get(sub * LOW * f), inj: get(c * 16), xa: get(c * H * 4), lat: get(c * H * f), um: get(c * H * f), us: get(c * H * f),
            logits: get(c * EXPERTS * 4), inter: interp, part: partp, proj: get(sub * GDIM * f), conv: get(if one { 0 } else { sub * GCONV * 2 }), o: get(sub.next_multiple_of(16) * AH * 256 * f), emb: get(sub * H * f),
            iq: get(sub * 512 * 4), aq: get(sub * AH * 256 * 4), blocks: get(abatch * BEST * 4), list: get(abatch * KEYS * 4), groups: get(if one { 4096 } else { 1 << 20 }), tasks: get(c * KX * 4 + 4096),
            score: partp, score_len: part / 4, dots: interp, apart: interp + dots as Ptr, abatch, ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

impl Engine {
    fn spill_args(&self, a: AttnA) -> AttnAS { AttnAS { x: a.x, kv: a.kv, q: a.q, iq: a.iq, nq: a.nq, nk: a.nk, niq: a.niq, nik: a.nik, rot: a.rot, y: a.y, score: a.score, blocks: a.blocks, list: a.list, dots: a.dots, part: a.part, layer: a.layer, pos: a.pos, t: a.t, chunk: a.chunk, stride: a.stride, eps: a.eps, placed: a.placed, shift: a.shift, place: a.place, win_base: self.win_base, spill: self.spill_dev, win_mask: self.win_mask, first: self.first as u32, stage: self.stage } }
    fn run_experts(&self, layer: usize, b: &Batch, (_, th, first, second): (usize, u32, Kernel, Kernel)) {
        let (x, n) = (self.expert_args(layer, b), (b.g1 - b.g0) as u32);
        if self.m.mixed() {
            let x = ExpertMixedA { x, sh: self.m.blocks[layer].moe.s2.w };
            self.main.launch(first, (XG.0, n), th, &x);
            return self.main.launch(second, (XG.1, n), th, &x);
        }
        self.main.launch(first, (XG.0, n), th, &x);
        self.main.launch(second, (XG.1, n), th, &x);
    }
    fn expert_args(&self, layer: usize, b: &Batch) -> ExpertA { let sc = &self.sc; ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part, kind: if NEXT { super::kq::Sort::Next.number(self.m.kinds[layer] as usize) } else { self.m.kinds[layer] as i32 } } }
    /// The projections at the start of a linear attention and of an attention, for `n` tokens.
    /// How the experts of a prompt chunk run: tokens per group, threads per group, the two kernels.
    fn expert_shape(&self, _t: usize) -> (usize, u32, Kernel, Kernel) { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    fn lin(&self, g: &Gdn, n: usize) {
        let sc = &self.sc;
        if g.ba.w == 0 { return self.gemv(&g.proj, sc.xa, sc.proj, n); }
        if self.m.sort == super::kq::Sort::Any && !(g.proj.half() && g.ba.q8() && g.ba.n == 2 * HV) { return self.one_by_one([&g.proj, &g.ba].into_iter().chain(&g.rest), n, GDIM); }
        // 8 bits, then beta and alpha as f16: files with NVFP4 experts. A K format or IQ4_XS, then f16: files with experts in i-quants
        if g.proj.q8() || g.proj.kq != 0 || !g.ba.q8() { self.gemv_to(&g.proj, sc.xa, sc.proj, n, GDIM); return self.gemv_to(&g.ba, sc.xa, sc.proj + (g.proj.n * 4) as Ptr, n, GDIM); }
        self.main.launch(self.kt.d_lin[n - 1], (groups(GDIM, 4), 1), HG, &Lin { w: g.proj.w, bw: g.ba.w, bs: g.ba.s, x: sc.xa, y: sc.proj, scale: g.proj.scale });
    }
    fn lin_many(&self, g: &Gdn, n: usize) {
        let sc = &self.sc;
        self.gemm(&g.proj, sc.xa, sc.proj, n, GDIM);
        if g.ba.w != 0 { self.gemm(&g.ba, sc.xa, sc.proj + (g.proj.n * 2) as Ptr, n, GDIM); }
        self.more_rows(g.proj.n + g.ba.n, &g.rest, sc.xa, n, GDIM);
    }
    /// The rows of a projection whose tensors have different formats: what each matrix gives follows what the one before gave.
    fn one_by_one<'a>(&self, all: impl Iterator<Item = &'a Mat>, n: usize, stride: usize) {
        let mut at = 0;
        for m in all.filter(|m| m.w != 0) { self.gemv_to(m, self.sc.xa, self.sc.proj + (at * 4) as Ptr, n, stride); at += m.n; }
        debug_assert!(at == stride);
    }
    /// The same for a prompt, from row `at` on.
    fn more_rows(&self, mut at: usize, rest: &[Mat], x: Ptr, n: usize, stride: usize) {
        for m in rest.iter().filter(|m| m.w != 0) { self.gemm(m, x, self.sc.proj + (at * 2) as Ptr, n, stride); at += m.n; }
    }
    fn heads(&self, a: &Attn, n: usize) {
        let sc = &self.sc;
        if a.idx.w == 0 { return self.gemv(&a.proj, sc.xa, sc.proj, n); }
        if self.m.sort == super::kq::Sort::Any && !(a.proj.q8() && a.idx.half() && a.proj.n == AH * 512 + 1024) { return self.one_by_one([&a.proj, &a.idx].into_iter().chain(&a.rest), n, ADIM); }
        // the queries alone (a K format or IQ4_XS), then all other rows (f16): files with experts in i-quants
        if a.proj.n == AH * 512 { self.gemv_to(&a.proj, sc.xa, sc.proj, n, ADIM); return self.gemv_to(&a.idx, sc.xa, sc.proj + (a.proj.n * 4) as Ptr, n, ADIM); }
        self.main.launch(self.kt.d_proj[n - 1], (groups(ADIM, 4), 1), HG, &Lin { w: a.idx.w, bw: a.proj.w, bs: a.proj.s, x: sc.xa, y: sc.proj, scale: a.idx.scale });
    }
    fn heads_many(&self, a: &Attn, x: Ptr, n: usize) {
        self.gemm(&a.proj, x, self.sc.proj, n, ADIM);
        if a.idx.w != 0 { self.gemm(&a.idx, x, self.sc.proj + (a.proj.n * 2) as Ptr, n, ADIM); }
        self.more_rows(a.proj.n + a.idx.n, &a.rest, x, n, ADIM);
    }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) { self.gemv_to(m, x, y, t, if m.n == VOCAB { LOGITS } else { m.n }) }
    /// Rows of the result lie `stride` values apart.
    fn gemv_to(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, stride: usize) {
        if m.kq != 0 {
            assert!(!NEXT);
            let (k, th) = match m.k { 2048 => (self.kt.d_mulk_2048, 64), 4096 => (self.kt.d_mulk_4096, 128), _ => unreachable!() };
            // the draft head takes the first rows of the output head: where the parts of a matrix are depends on all of its rows
            let all = if m.k == H && m.n == SHORT { VOCAB } else { m.n };
            return self.main.launch(k[t - 1], (groups(m.n, 4), 1), th, &MulK { w: m.w, x, y, rows: stride as i32, n: all as i32, fmt: m.fmt() });
        }
        let (k, th) = if m.k6 { (self.kt.d_head6, HG) } else if m.k == H { (if m.q8() { self.kt.d_head } else { self.kt.d_mul_2048 }, HG) } else if m.k == AH * 256 { (if m.q8() { self.kt.d_mulq_4096 } else { self.kt.d_mul_4096 }, G_OUT) } else {
            assert!(m.k == 2 * H && m.q8());
            (self.kt.d_join, G_JOIN)
        };
        self.main.launch(k[t - 1], (groups(m.n, 4), 1), th, &Mul { w: m.w, s: m.s, x, y, rows: stride as i32, scale: m.scale });
    }
    /// Rows of the result lie `stride` values apart.
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, stride: usize) {
        let (g, rows) = hip::tiles(t, m.n);
        if m.kq != 0 { return self.main.launch(self.k.p_mul_k, g, 128, &PMulK { w: m.w, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, stride: stride as i32, fmt: m.fmt(), rows: rows as i32 }); }
        self.main.launch(if m.q8() { self.k.p_mul_q8 } else { self.k.p_mul }, g, 128, &PMul { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, stride: stride as i32, scale: m.scale, rows: rows as i32 });
    }
    fn squeeze(&self, m: &Mat, t: usize) {
        let a = Squeeze { w: m.w, s: m.s, x: self.sc.xn, part: self.sc.part, y: self.sc.lo, t: t as i32, scale: m.scale };
        self.main.launch(if m.q8() { self.k.p_low1 } else { self.k.p_lowh1 }, (groups(t, 128), LOW_SPLIT as u32), G_LOW, &a);
        self.main.launch(self.k.p_low2, (t as u32, 1), G_LOW, &a);
    }
    /// Adds an update to the streams of the tokens from `o` on (if there is one: `e.u`), then normalizes them for `next`.
    fn enter(&self, k: Kernel, o: usize, n: usize, next: Option<&Mix>, e: EnterA) {
        let (sc, at) = (&self.sc, (o * 16) as Ptr);
        let (norm, winj) = next.map_or((0, 0), |m| (m.norm, m.inject));
        self.main.launch(k, (n as u32, 1), GH, &EnterA { st: sc.st + (o * WIDE * 4) as Ptr, inj: if e.u != 0 { sc.inj + at } else { 0 }, norm, winj, xn: sc.xn, inj2: sc.inj + at, eps: self.m.eps, ..e });
    }
    /// The normalized streams of `n` tokens become one vector each, at `y`. FP32.
    fn mix(&self, m: &Mix, y: Ptr, n: usize) {
        let (s, sc) = (self.main, &self.sc);
        self.low(&m.down, n);
        s.launch(if m.up.q8() { self.kt.d_mix_head } else { self.kt.d_mix }[n - 1], (H as u32, 1), 32, &MixA { w: m.up.w, s: m.up.s, lo: sc.lo, xn: sc.xn, y, scale: m.up.scale });
    }
    /// A mixer's squeeze for `n` tokens, FP32: 8 bits, or f16 in files that have it as bf16.
    fn low(&self, m: &Mat, n: usize) {
        let sc = &self.sc;
        if m.q8() { self.main.launch(self.kt.d_low[n - 1], (groups(LOW, 2), 1), GH, &Low { w: m.w, s: m.s, x: sc.xn, y: sc.lo }); }
        else { self.main.launch(self.kt.d_lowh[n - 1], (groups(LOW, 2), 1), GH, &Mul { w: m.w, s: 0, x: sc.xn, y: sc.lo, rows: 0, scale: m.scale }); }
    }
    /// The same for many tokens, f16.
    fn mix_many(&self, m: &Mix, y: Ptr, n: usize) {
        let sc = &self.sc;
        self.squeeze(&m.down, n);
        self.main.launch(if m.up.q8() { self.k.p_mix_q8 } else { self.k.p_mix }, (groups(n, 128), groups(WIDE, 128)), 128, &PMix { w: m.up.w, lo: sc.lo, xn: sc.xn, y, t: n as i32, scale: m.up.scale, s: m.up.s });
    }
    /// Top-N lists for `t` rows: of logits (`top`, the best 2048) or of block scores (`top_blocks`, the best 512 of a quarter as many).
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) { self.top_n([self.k.t_hist, self.k.t_pick, self.k.t_count, self.k.t_emit], 1, v, out, stride, n0, inc, t) }
    fn top_blocks(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, t: usize) { self.top_n([self.k.b_hist, self.k.b_pick, self.k.b_count, self.k.b_emit], 4, v, out, stride, n0, 1, t) }
    #[allow(clippy::too_many_arguments)]
    fn top_n(&self, k: [Kernel; 4], div: usize, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups((n0 + inc * (t - 1)) / div, 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(k[0], g, 256, &a);
            self.main.launch(k[1], (1, t as u32), 32, &a);
        }
        self.main.launch(k[2], g, 256, &a);
        self.main.launch(k[3], g, 256, &a);
    }
    fn attn_args(&self, a: &Attn, pos: usize, n: usize, chunk: usize) -> AttnA {
        let sc = &self.sc;
        AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iq: sc.iq, nq: a.nq, nk: a.nk, niq: a.niq, nik: a.nik, rot: self.m.rot, y: sc.o, score: sc.score, blocks: sc.blocks, list: 0, dots: sc.dots, part: sc.apart,
            layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: chunk as i32, stride: ((pos + n) / 4).max(1) as i32, eps: self.m.eps, place: self.placed.0, placed: self.placed.1, shift: self.placed.2 }
    }
    /// Keys, softmax, values for the tokens of `t`, whose queries are ready; `score` computes the scores of the blocks, `per` in a group.
    fn look_up(&self, t: &mut AttnA, sum: Kernel, per: usize, score: impl Fn(&AttnA, u32)) {
        let (k, lk, s, n) = (self.k, self.look(), self.main, t.t as u32);
        let keys = self.choose(t, per, score);
        let g = (groups(keys, t.chunk as usize), n);
        let d = AttnA { chunk: if per == SCORED { DOTTED } else { t.chunk }, ..*t };
        if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) {
            let ts = self.spill_args(*t);
            let ds = self.spill_args(d);
            s.launch(sl.dot, (groups(keys, d.chunk as usize), n), 32, &ds);
            s.launch(k.a_soft, (NA, n), 256, t);
            s.launch(sl.val, g, 32, &ts);
            s.launch(sum, (NA, n), 256, t);
        } else {
            s.launch(lk.dot, (groups(keys, d.chunk as usize), n), 32, &d);
            s.launch(k.a_soft, (NA, n), 256, t);
            s.launch(lk.val, g, 32, t);
            s.launch(sum, (NA, n), 256, t);
        }
    }
    /// Keys, softmax and values of a prompt's tokens on the matrix units: per token, key head and part of the keys, then the parts joined.
    fn flash(&self, t: &AttnA) {
        let (lk, s, c) = (self.look(), self.main, t.t as u32);
        if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) {
            let ts = self.spill_args(*t);
            s.launch(if t.list != 0 { sl.flash_list } else { sl.flash }, (N_FLASH, c), 128, &ts);
            s.launch(sl.flash_sum, (NA, c), 256, t);
        } else {
            s.launch(if t.list != 0 { lk.flash_list } else { lk.flash }, (N_FLASH, c), 128, t);
            s.launch(lk.flash_sum, (NA, c), 256, t);
        }
    }
    /// The same choice for a prompt's tokens, from scores of the matrix units: see p_find in kernels/qwen4.cpp.
    fn search(&self, t: &mut AttnA) {
        let (s, n) = (self.main, t.t as u32);
        t.list = self.sc.list;
        let g = (n.div_ceil(4), groups((t.pos + t.t) as usize / 4, 128));
        if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) {
            let ts = self.spill_args(*t);
            s.launch(sl.find[0], g, 32, &ts);
            s.launch(sl.find[1], (n, 1), 256, &ts);
            s.launch(sl.find[2], (n, 1), 256, &ts);
        } else {
            let [find, among, rest] = self.look().find;
            s.launch(find, g, 32, t);
            s.launch(among, (n, 1), 256, t);
            s.launch(rest, (n, 1), 256, t);
        }
    }
    /// With more than BEST blocks behind them, the tokens of `t` choose theirs (positions to sc.list). Returns the most keys a token has.
    fn choose(&self, t: &mut AttnA, per: usize, score: impl Fn(&AttnA, u32)) -> usize {
        let end = (t.pos + t.t) as usize;
        if end / 4 <= BEST { return end; }
        score(t, groups(end / 4, per));
        if per == SCORED && end / 4 <= CHOOSE {
            t.list = self.sc.list;
            self.main.launch(self.k.d_choose, (t.t as u32, 1), 256, t);
            return BEST * 4 + 3;
        }
        self.top_blocks(t.score, t.blocks, t.stride as usize, t.pos as usize + 1, t.t as usize);
        t.list = self.sc.list;
        self.main.launch(self.k.a_list, (t.t as u32, 1), 256, t);
        BEST * 4 + 3
    }
    fn ple_args(&self, n: usize) -> PleA { let x = &self.m.ple; PleA { st: self.sc.st, kv: self.sc.proj, nk: x.nk, nq: x.nq, nc: x.nc, conv: x.conv, n: self.sc.part, from: 0, to: 0, t: n as i32, off: 0, eps: self.m.eps } }
    /// The kernels that take the n-gram table's rows, of a pass and of a prompt: for the table's format, and for where it is.
    fn ple_rows(&self) -> (Kernel, Kernel) {
        let k = &self.k;
        match (self.m.ple.kind, self.near.on) {
            (PleKind::Native, false) => (k.d_ple_rows, k.p_ple_rows),
            (PleKind::Native, true) => (k.d_ple_here, k.p_ple_here),
            (PleKind::Q8, false) => (k.d_ple_rows_q8, k.p_ple_rows_q8),
            (PleKind::Q8, true) => (k.d_ple_here_q8, k.p_ple_here_q8),
            (PleKind::Bf16, false) => (k.d_ple_rows_bf16, k.p_ple_rows_bf16),
            (PleKind::Bf16, true) => (k.d_ple_here_bf16, k.p_ple_here_bf16),
        }
    }

    fn swap_own(&mut self, o: &mut Own) {
        std::mem::swap(&mut self.small.dkv, &mut o.dkv);
        std::mem::swap(&mut self.small.past, &mut o.past);
        (self.sc.dkv, self.sc.past) = (self.small.dkv, self.small.past);
    }
    fn past(&self, o: &Own) -> Ptr { o.past }
    /// Where a pass leaves what the draft head wants to see of the model: the four streams after the last block.
    fn for_draft(&self) -> Ptr { self.sc.st }
    /// Whether one pass can serve several chats, see `Rows` in engine.rs. With a rounded chat memory they take turns.
    fn shares(&self) -> bool { self.sk.is_none() && self.opt.kv == Kv::F16 }
    /// Where the rows of every chat begin, and how many there are, with their first position.
    fn each(r: &Rows) -> impl Iterator<Item = (usize, usize, usize)> + '_ { (0..r.chats()).map(|c| (r.first[c], r.first[c + 1] - r.first[c], r.pos[r.first[c]])) }
    /// An attention for the rows of several chats, up to its result in sc.o.
    fn attend(&self, r: &Rows, a: &Attn) {
        let (k, s, sc, tn, end) = (self.k, self.main, &self.sc, r.n as u32, r.end());
        let t = AttnA { stride: (end / 4).max(1) as i32, place: 0, placed: 0, shift: 0, ..self.attn_args(a, 0, r.n, 32) };
        let mut c = AttnChats { a: t, kv: r.kv, pos: std::array::from_fn(|i| r.pos[i] as i32), shift: r.shift, mine: [0; VT] };
        for (o, n, _) in Self::each(r) { for i in 0..n { c.mine[o + i] = i as i32; } }
        s.launch(k.c_attn_prep, (N_PREP, tn), 256, &c);
        let mut keys = end;
        if end / 4 > BEST {
            s.launch(k.c_idx_score, (groups(end / 4, SCORED), tn), 32, &c);
            c.a.list = sc.list;
            s.launch(k.c_choose, (tn, 1), 256, &c);
            // very long chats: their choice takes several kernels
            for (o, n, pos) in Self::each(r).filter(|x| (x.2 + x.1) / 4 > CHOOSE) {
                let t = AttnA { score: t.score + (o * t.stride as usize * 4) as Ptr, blocks: t.blocks + (o * BEST * 4) as Ptr, list: sc.list + (o * KEYS * 4) as Ptr, pos: pos as i32, t: n as i32, ..t };
                self.top_blocks(t.score, t.blocks, t.stride as usize, pos + 1, n);
                s.launch(k.a_list, (n as u32, 1), 256, &t);
            }
            keys = BEST * 4 + 3;
        }
        s.launch(k.c_dot, (groups(keys, DOTTED as usize), tn), 32, &AttnChats { a: AttnA { chunk: DOTTED, ..c.a }, ..c });
        s.launch(k.c_soft, (NA, tn), 256, &c);
        s.launch(k.c_val, (groups(keys, 32), tn), 32, &c);
        s.launch(k.c_attn_sum, (NA, tn), 256, &c);
    }
    /// The 40 blocks for `n` tokens; their final hidden states land in sc.xa. With `rows` they belong to several chats, and `pos` means nothing.
    fn graph(&self, ids: Ptr, pos: usize, n: usize, rows: Option<&Rows>) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, eps, i, tn) = (self.step, m.eps, n - 1, n as u32);
        let (d_ple_rows, _) = self.ple_rows();
        // (first row, rows, position, list of tokens) of each chat
        let own: Vec<(usize, usize, usize, Ptr)> = rows.map_or(vec![(0, n, pos, sc.past)], |r| Self::each(r).map(|(o, n, pos)| (o, n, pos, r.past[o])).collect());
        let chats = rows.map(|r| ChatsA { first: std::array::from_fn(|i| r.first.get(i).copied().unwrap_or(n) as i32), chats: r.chats() as i32, from: std::array::from_fn(|i| r.from.get(i).copied().unwrap_or(0)), to: r.to });
        for &(o, n, pos, past) in &own { s.launch(k.d_embed, (n as u32, 1), (H / 32) as u32, &Embed { table: m.embed_dev, ids: ids + (o * 4) as Ptr, st: sc.st + (o * WIDE * 4) as Ptr, past: past + (pos * 4) as Ptr }); }
        self.enter(k.d_enter, 0, n, Some(&m.blocks[0].amix), EnterA::default());
        let mut gi = 0;
        for (b, blk) in m.blocks.iter().enumerate() {
            self.hand_over(b);
            self.mix(&blk.amix, sc.xa, n);
            match &blk.mixer {
                Mixer::Gdn(g) => {
                    self.lin(g, n);
                    let x = GdnA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.states_from_here(), c: (gi * CONV) as u64, s: (GDNS * CONV + gi * SSM) as u64, ring: 0, t: n as i32, eps };
                    if let Some(c) = chats { s.launch(k.c_gdn, (NV * c.chats as u32, 1), 256, &GdnChats { g: x, c }); } else { s.launch(k.d_gdn, (NV, 1), 256, &x); }
                    self.gemv(&g.out, sc.o, sc.um, n);
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    self.heads(a, n);
                    if let Some(r) = rows { self.attend(r, a); } else {
                    let mut t = self.attn_args(a, pos, n, 32);
                    let lk = self.look();
                    if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) {
                        s.launch(sl.d_prep, (N_PREP, tn), 256, &self.spill_args(t));
                        self.look_up(&mut t, k.d_attn_sum, SCORED, |t, g| s.launch(sl.d_score[i], (g, 1), 32, &self.spill_args(*t)));
                    } else {
                        s.launch(lk.d_prep, (N_PREP, tn), 256, &t);
                        self.look_up(&mut t, k.d_attn_sum, SCORED, |t, g| s.launch(lk.d_score[i], (g, 1), 32, t));
                    }
                    }
                    self.gemv(&a.out, sc.o, sc.um, n);
                }
            }
            self.enter(k.d_enter, 0, n, Some(&blk.fmix), EnterA { u: sc.um, ..EnterA::default() });
            self.mix(&blk.fmix, sc.lat, n);
            let q = &blk.moe;
            let seq = seq_of(step, b);
            s.launch(kt.d_ffn_a[i], (N_ONE + tn, 1), HG, &FfnAA { router: q.router.w, sh: q.s1.w, gate: q.gate, x: sc.lat, logits: sc.logits, sy: sc.sy, sg: sc.sg, rscale: q.router.scale, sscale: q.s1.scale });
            let r = RouteA { logits: sc.logits, x: sc.lat, table: self.table + (b * EXPERTS * 4) as Ptr, route: sc.route, mail: p(self.mails) + (b * VT * MAIL) as Ptr, seq, batch: tn };
            let f = self.ffn_args(q);
            if let Some(h) = self.share {
                s.launch(k.d_route_share, (tn, 1), 32, &RouteShareA { r, cpu: h.cpu, gpu: h.gpu, begin: h.begin });
                self.foresee(b, n, seq);
                let f = FfnBothA { f, ram: h.ram };
                s.launch(k.d_ffn1_both, (tn * N_X1, 1), GH, &f);
                s.launch(kt.d_ffn2_both[i], (N_S2 + tn * N_X2, 1), G_X, &f);
            } else {
                s.launch(k.d_route, (tn, 1), 32, &r);
                self.foresee(b, n, seq);
                s.launch(k.d_ffn1, (tn * N_X1, 1), GH, &f);
                s.launch(kt.d_ffn2[i], (N_S2 + tn * N_X2, 1), G_X, &f);
            }
            let e = EnterA { u: sc.us, route: sc.route, part: sc.part, flag: p(self.reply_flags) + (b * 64) as Ptr, cpu: p(self.replies) + (b * VT * XO * 4) as Ptr, seq, ..EnterA::default() };
            let next = m.blocks.get(b + 1).map_or(&m.head_mix, |x| &x.amix);
            if b == 0 {
                self.enter(k.d_enter_moe, 0, n, None, e);
                // from the SSD: the GPU has begun with the pass, and goes on when the rows are there
                let table = if self.near.on { self.flush(); self.near_pass(n) } else { m.ple.table };
                let per = if self.near.on { 16 * m.rows.as_ref().unwrap().row() } else { 0 }; // just the pass's rows, one token after another
                for &(o, n, pos, past) in &own { s.launch(d_ple_rows, (16, n as u32), G_ROW, &PleRow { table: table + (o * per) as Ptr, past, y: sc.emb + (o * H * 4) as Ptr, pos: pos as i32, scale: m.ple.scale }); }
                self.gemv_to(&m.ple.kv, sc.emb, sc.proj, n, WIDE + H);
                if m.ple.rest.w != 0 { self.gemv_to(&m.ple.rest, sc.emb, sc.proj + (m.ple.kv.n * 4) as Ptr, n, WIDE + H); }
                for (c, &(o, n, ..)) in own.iter().enumerate() {
                    let st = rows.map_or_else(|| self.states_from_here(), |r| std::array::from_fn(|j| if j == 0 { r.from[c] } else { r.to.get(o + j - 1).copied().unwrap_or(0) }));
                    let x = self.ple_args(n);
                    s.launch(k.d_ple, (4, 1), GH, &PleStep { p: PleA { st: x.st + (o * WIDE * 4) as Ptr, kv: x.kv + (o * (WIDE + H) * 4) as Ptr, ..x }, st, off: PAST as u64, ring: 0 });
                }
                self.enter(k.d_enter, 0, n, Some(next), EnterA::default());
            } else { self.enter(k.d_enter_moe, 0, n, Some(next), e); }
        }
        self.mix(&m.head_mix, sc.xa, n);
    }
    /// Of layer `b`: the usual difference and the guessed values.
    fn foreseen(&self, b: usize) -> (Ptr, Ptr) {
        let at = self.table + (ALL * 4) as Ptr;
        (at + (b * EXPERTS * 4) as Ptr, at + ((MOE + b % 2 * VT) * EXPERTS * 4) as Ptr)
    }
    /// Which experts will the layer after `b` choose? Its router looks at the streams as they are now, before `b`'s own experts and the next
    /// attention, and what that usually changes is added. Launched right after the mail, when the GPU would soon wait for the processor anyway.
    fn foresee(&self, b: usize, n: usize, seq: u32) {
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let Some(x) = self.m.blocks.get(b + 1).filter(|_| HINT > 0) else { return };
        let q = &x.moe;
        let ((bias, was), (next, now)) = (self.foreseen(b), self.foreseen(b + 1));
        s.launch(k.d_enter, (n as u32, 1), GH, &EnterA { st: sc.st, norm: x.fmix.norm, xn: sc.xn, eps: self.m.eps, ..EnterA::default() });
        self.mix(&x.fmix, sc.xa, n);
        s.launch(kt.d_ffn_a[n - 1], ((EXPERTS / 4) as u32, 1), HG, &FfnAA { router: q.router.w, sh: q.s1.w, gate: q.gate, x: sc.xa, logits: now, sy: sc.sy, sg: sc.sg, rscale: q.router.scale, sscale: q.s1.scale });
        s.launch(k.d_look, (n as u32, 1), 32, &LookA { logits: sc.logits, was: if b > 0 { was } else { 0 }, bias, now, next, mail: p(self.mails) + (b * VT * MAIL) as Ptr, seq, rate: 0.03 });
    }
    /// The kernels that read experts from page-locked RAM: the same bits as from VRAM, how long they take, and d_route_share's choice.
    fn share_test(&self) -> Result<String, String> {
        let (mut tried, mut bad) = (0, 0);
        let (k, kt, s, sc, m) = (self.k, self.kt, self.main, &self.sc, &self.m);
        let (route_bytes, sets) = (4 + KX * 12, 12);
        let buf = hip::malloc(sets * 4096);
        let to = hip::host_alloc(sets * 4096, false);
        let x: Vec<f32> = (0..VT * H).map(|i| ((i * 7919) % 2001) as f32 / 1000.0 - 1.0).collect();
        let xh = hip::host_alloc(VT * H * 4, false);
        unsafe { std::ptr::copy_nonoverlapping(x.as_ptr() as *const u8, xh, VT * H * 4) };
        s.copy_h2d(sc.lat, xh, VT * H * 4);
        s.sync();
        let out = hip::host_alloc(VT * KX * H * 4 * 2, false);
        for layer in [3usize, 20] {
            let all: Vec<usize> = (layer * EXPERTS..(layer + 1) * EXPERTS).filter(|&e| m.store.has(e) && m.store.is_locked(e)).collect();
            let at: Vec<Ptr> = all.iter().map(|&e| hip::device_ptr(m.expert(e)).unwrap()).collect();
            let slot = if m.paged() { 4096 } else { m.slot() as Ptr }; // what a slot's number counts
            let base = *at.iter().min().unwrap();
            let straight = at.iter().all(|a| (a - base) % slot == 0);
            println!("  layer {layer}, {} experts, device address = RAM address: {}, one grid: {straight}", all.len(), all.iter().zip(&at).all(|(&e, &a)| m.expert(e) as Ptr == a));
            if !straight { return Err("the page-locked RAM is not one piece for the GPU".into()); }
            let q = &m.blocks[layer].moe;
            // the first VRAM slots that have room for this layer's experts, beyond the staging area
            let own: Vec<usize> = if m.paged() { (0..).filter(|&s| self.sizes.of_class(self.sizes.class(s)) >= m.size(all[0])).take(2 * KX).collect() } else { (0..2 * KX).collect() };
            let mine: Vec<i32> = own.iter().map(|&s| self.sizes.number(s)).collect();
            let put = |set: usize, n: usize, slots: &[i32]| for t in 0..n { unsafe {
                let r = to.add(set * 4096 + t * route_bytes);
                std::ptr::write_bytes(r, 0, route_bytes);
                for j in 0..KX { (r.add(4 + KX * 8 + j * 4) as *mut i32).write_unaligned(slots.get(t * KX + j).copied().unwrap_or(-1)); }
            } };
            let go = |set: usize, n: usize, arena: Ptr| {
                let f = FfnA { arena, route: buf + (set * 4096) as Ptr, ..self.ffn_args(q) };
                s.launch(k.d_ffn1, (n as u32 * N_X1, 1), GH, &f);
                s.launch(kt.d_ffn2[n - 1], (N_S2 + n as u32 * N_X2, 1), G_X, &f);
            };
            for count in [1usize, 2, 4, 8, 16] {
                let n = count.div_ceil(KX);
                let mut line = format!("    {count:2} experts:");
                for host in [true, false, true] {
                    for set in 0..sets {
                        let slots: Vec<i32> = (0..count).map(|j| { let i = (set * count + j) * 13 % all.len(); if host { ((at[i] - base) / slot) as i32 } else { mine[j] } }).collect();
                        put(set, n, &slots);
                    }
                    s.copy_h2d(buf, to, sets * 4096);
                    s.sync();
                    let t = Instant::now();
                    for set in 0..sets { go(set, n, if host { base } else { self.arena }); }
                    s.sync();
                    line += &format!(" {} {:.1} us", if host { "RAM" } else { "VRAM" }, t.elapsed().as_secs_f64() * 1e6 / sets as f64);
                }
                println!("{line}");
            }
            // the same bits?
            let pick: Vec<usize> = (0..2 * KX).map(|j| j * 13 % all.len()).collect();
            for (j, &i) in pick.iter().enumerate() { self.bring(all[i], self.slot(own[j])); }
            self.copy.sync();
            put(0, 2, &pick.iter().map(|&i| ((at[i] - base) / slot) as i32).collect::<Vec<_>>());
            put(1, 2, &mine);
            s.copy_h2d(buf, to, sets * 4096);
            let bytes = 2 * KX * H * 4;
            // half of them from RAM, half from VRAM, in one launch
            put(2, 2, &pick.iter().enumerate().map(|(j, &i)| if j % 2 == 0 { FROM_RAM | ((at[i] - base) / slot) as i32 } else { mine[j] }).collect::<Vec<_>>());
            s.copy_h2d(buf, to, sets * 4096);
            let f = FfnBothA { f: FfnA { arena: self.arena, route: buf + 2 * 4096, ..self.ffn_args(q) }, ram: base };
            s.launch(k.d_ffn1_both, (2 * N_X1, 1), GH, &f);
            s.launch(kt.d_ffn2_both[1], (N_S2 + 2 * N_X2, 1), G_X, &f);
            s.copy_d2h(out, sc.part, bytes); s.sync();
            let mixed = unsafe { std::slice::from_raw_parts(out as *const u32, bytes / 4) }.to_vec();
            go(0, 2, base); s.copy_d2h(out, sc.part, bytes); s.sync();
            go(1, 2, self.arena); s.copy_d2h(unsafe { out.add(bytes) }, sc.part, bytes); s.sync();
            let (a, b) = unsafe { (std::slice::from_raw_parts(out as *const u32, bytes / 4), std::slice::from_raw_parts(out.add(bytes) as *const u32, bytes / 4)) };
            println!("    half from RAM, half from VRAM in one launch, same bits: {} of {}", mixed.iter().zip(b).filter(|(x, y)| x == y).count(), b.len());
            for (v, what) in [(a, "RAM"), (&mixed[..], "both")] { let _ = what; tried += b.len(); bad += v.iter().zip(b).filter(|(x, y)| x != y).count(); }
            if a.iter().all(|x| *x == 0) { return Err("all results are zero".into()); }
            println!("    same bits: {} of {}, not zero: {}", a.iter().zip(b).filter(|(x, y)| x == y).count(), a.len(), a.iter().filter(|x| **x != 0).count());
        }
        let split = self.route_test(&x);
        for h in [to, xh, out] { hip::host_free(h); }
        hip::free(buf);
        split?;
        if bad > 0 { return Err(format!("{bad} of {tried} values differ between RAM and VRAM")); }
        Ok(format!("{tried} values from RAM and from VRAM have the same bits, and d_route_share chooses as it should"))
    }
    /// d_route_share against the same rules written down here, for made-up tokens. `x`: what sc.lat holds.
    fn route_test(&self, x: &[f32]) -> Result<(), String> {
        let (s, bytes) = (self.main, 4 + KX * 12);
        let (mails, near, far) = (hip::host_alloc(VT * MAIL, true), hip::host_alloc(1 << 16, false), hip::malloc(1 << 16));
        let (table, logits, route) = (0usize, 4096usize, 32768usize); // where they are in both buffers
        let mut seed = 77u32;
        let mut next = |n: u32| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) % n };
        let (mut wrong, mut taken, mut missing) = (0, 0, 0);
        for round in 0..400u32 {
            let batch = 1 + round as usize % VT;
            let (cpu, gpu, begin) = ([20.0f32, 45.0, 90.0, 150.0][next(4) as usize], [40.0f32, 78.0, 160.0][next(3) as usize], [0.0f32, 12.0][next(2) as usize]);
            let share = next(101);
            let place: Vec<i32> = (0..EXPERTS as i32).map(|e| if next(100) < share { if next(8) == 0 { -1 } else { -2 - e * 3 } } else { e }).collect();
            let score: Vec<f32> = (0..batch * EXPERTS).map(|_| next(1 << 20) as f32 / 65536.0).collect();
            unsafe {
                std::ptr::copy_nonoverlapping(place.as_ptr(), near.add(table) as *mut i32, EXPERTS);
                std::ptr::copy_nonoverlapping(score.as_ptr(), near.add(logits) as *mut f32, score.len());
                std::ptr::write_bytes(mails, 0, VT * MAIL);
            }
            s.copy_h2d(far, near, 32768);
            let r = RouteA { logits: far + logits as Ptr, x: self.sc.lat, table: far + table as Ptr, route: far + route as Ptr, mail: p(mails), seq: round + 1, batch: batch as u32 };
            s.launch(self.k.d_route_share, (batch as u32, 1), 32, &RouteShareA { r, cpu, gpu, begin });
            s.copy_d2h(unsafe { near.add(route) }, far + route as Ptr, VT * bytes);
            s.sync();
            for t in 0..batch {
                let mine = &score[t * EXPERTS..(t + 1) * EXPERTS];
                let mut ids: Vec<usize> = (0..EXPERTS).collect();
                ids.sort_by(|&a, &b| mine[b].total_cmp(&mine[a]).then(a.cmp(&b)));
                ids.truncate(KX);
                let mut want: Vec<i32> = ids.iter().map(|&e| place[e]).collect();
                let (cold, can) = (want.iter().filter(|&&x| x < 0).count(), want.iter().filter(|&&x| x < -1).count());
                let mut g = 0;
                while g < can && begin + gpu * (g + 1) as f32 <= cpu * (cold - g) as f32 { g += 1; }
                for x in want.iter_mut().filter(|x| **x < -1).take(g) { *x = FROM_RAM | (-2 - *x); }
                taken += g; missing += cold;
                unsafe {
                    let (r, m) = (near.add(route + t * bytes), &*(mails.add(t * MAIL) as *const Mail));
                    let n = (cold - g) as u32;
                    let mut bad = m.seq.load(Acquire) != round + 1 || m.n_cold != n || (r as *const u32).read_unaligned() != n || m.batch != batch as u32;
                    for j in 0..KX { bad |= m.ids[j] as usize != ids[j] || m.slots[j] != want[j] || (r.add(4 + KX * 8 + j * 4) as *const i32).read_unaligned() != want[j]; }
                    if n > 0 { bad |= m.lat[..] != x[t * H..(t + 1) * H]; }
                    wrong += bad as u32;
                }
            }
        }
        println!("  d_route_share, 400 made-up passes: {wrong} tokens wrong; of {missing} missing experts the GPU took {taken}");
        hip::host_free(mails); hip::host_free(near); hip::free(far);
        if wrong > 0 { Err(format!("d_route_share: {wrong} wrong")) } else { Ok(()) }
    }
    fn ffn_args(&self, q: &Moe) -> FfnA { let sc = &self.sc; FfnA { arena: self.arena, route: sc.route, x: sc.lat, ey: sc.ey, sh: q.s2.w, sy: sc.sy, sg: sc.sg, us: sc.us, part: sc.part, scale: q.s2.scale, kind: q.kind } }

    // ------------------------------------------------------------ draft head
    /// Shows the draft head `n` new pairs: the tokens at `ids` and the model's streams (at `hs`) for the tokens before them.
    /// Leaves its own streams in sc.st. In all of these functions sc is the draft head's scratch, see `drafting`.
    fn draft_group(&mut self, _: &[Lane], _: &mut [Proposal], _: &[usize; MAX_SLOTS]) -> bool { false }
    fn draft_in(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize) {
        let (k, s, sc, tn) = (self.k, self.main, &self.sc, n as u32);
        s.launch(k.m_join, (tn, 1), GH, &Join { table: self.m.embed_dev, ids, h: hs, ne: d.ne, nh: d.nh, y: sc.join, eps: self.m.eps });
        for i in 0..n { self.gemv(&d.join, sc.join + (i * 2 * WIDE * 4) as Ptr, sc.st + (i * WIDE * 4) as Ptr, 4); }
        self.enter(k.d_enter, 0, n, Some(&d.amix), EnterA::default());
        self.mix(&d.amix, sc.xa, n);
        self.gemv_to(&d.attn.proj, sc.xa, sc.proj, n, ADIM);
        s.launch(k.m_prep, (NA + 2, tn), 256, &self.draft_attn(d, at, n));
    }
    fn draft_attn(&self, d: &Draft, at: usize, n: usize) -> AttnA { AttnA { kv: self.sc.dkv + KV_BLOCK as Ptr, ..self.attn_args(&d.attn, at, n, 32) } }
    /// One guess: takes in `n` pairs, then puts the most likely token after the last one at `out` and into `host`.
    /// Returns where the streams are that led to it. Nothing here touches the model's own state.
    #[allow(clippy::too_many_arguments)]
    fn draft_step(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize, out: Ptr, host: Ptr, mail: Ptr) -> Ptr {
        self.draft_in(d, ids, hs, n, at);
        let (k, kt, s, sc, o) = (self.k, self.kt, self.main, &self.sc, n - 1);
        let keys = (at + n).min(SEEN);
        let a = AttnA { q: sc.aq + (o * AH * 256 * 4) as Ptr, x: sc.proj + (o * ADIM * 4) as Ptr, pos: keys as i32 - 1, ..self.draft_attn(d, 0, 1) };
        let g = groups(keys, 32);
        s.launch(k.a_dot, (g, 1), 32, &a);
        s.launch(k.a_soft, (NA, 1), 256, &a);
        s.launch(k.a_val, (g, 1), 32, &a);
        s.launch(k.d_attn_sum, (NA, 1), 256, &a);
        self.gemv(&d.attn.out, sc.o, sc.um, 1);
        self.enter(k.d_enter, o, 1, Some(&d.fmix), EnterA { u: sc.um, ..EnterA::default() });
        self.mix(&d.fmix, sc.lat, 1);
        let q = &d.moe;
        s.launch(kt.d_ffn_a[0], (N_ONE + 1, 1), HG, &FfnAA { router: q.router.w, sh: q.s1.w, gate: q.gate, x: sc.lat, logits: sc.logits, sy: sc.sy, sg: sc.sg, rscale: q.router.scale, sscale: q.s1.scale });
        let r = RouteA { logits: sc.logits, x: sc.lat, table: self.table + (MOE * EXPERTS * 4) as Ptr, route: sc.route, mail, seq: 0, batch: 1 };
        let f = self.ffn_args(q);
        // Its experts that are not in VRAM: the GPU reads them from page-locked RAM, 0.1 ms each, so the idle ones need no room in VRAM.
        // Where it cannot, they are left out: the guess gets a little worse, the text does not change.
        if let Some(h) = self.share.filter(|_| NEXT) {
            s.launch(k.d_route_share, (1, 1), 32, &RouteShareA { r, cpu: 1e9, gpu: h.gpu, begin: 0.0 }); // the CPU never comes for them
            let f = FfnBothA { f, ram: h.ram };
            s.launch(k.d_ffn1_both, (N_X1, 1), GH, &f);
            s.launch(kt.d_ffn2_both[0], (N_S2 + N_X2, 1), G_X, &f);
        } else {
            s.launch(k.d_route, (1, 1), 32, &r);
            s.launch(k.d_ffn1, (N_X1, 1), GH, &f);
            s.launch(kt.d_ffn2[0], (N_S2 + N_X2, 1), G_X, &f);
        }
        self.enter(k.d_enter_moe, o, 1, Some(&d.head_mix), EnterA { u: sc.us, route: sc.route, part: sc.part, ..EnterA::default() });
        self.mix(&d.head_mix, sc.xa, 1);
        self.gemv_to(&Mat { n: SHORT, ..self.m.head }, sc.xa, sc.vocab, 1, LOGITS);
        s.launch(k.s_max, ((SHORT / 4096) as u32, 1), 256, &SampleA { logits: sc.vocab, red: sc.red, list: 0, token: 0, out: 0, seq: 0, mode: 1, top_k: 0, inv_temp: 1.0, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] });
        let ga = Guess { logits: sc.vocab, red: sc.red, token: out, host, n: (SHORT / 4096) as i32 };
        s.launch(k.m_sum, ((SHORT / 4096) as u32, 1), 256, &ga);
        s.launch(k.m_pick, (1, 1), 1, &ga);
        sc.st + (o * WIDE * 4) as Ptr
    }
    /// Runs `f` with the draft head's streams in place of the model's, which it needs as input.
    fn drafting<T>(&mut self, f: impl FnOnce(&Engine) -> T) -> T {
        let sc = std::mem::replace(&mut self.sc, Scratch { st: self.small.dst, ..self.small });
        let r = f(self);
        self.sc = sc;
        r
    }
    /// Guesses up to `most` tokens after `input`, going on while the chance that all of them are right is good enough.
    /// Returns where the pass finds [input, guesses], and the guesses with the draft head's own confidence.
    fn draft(&mut self, input: u32, most: usize, _: (f32, [f32; ROWS])) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        let d = m.draft.as_ref().unwrap();
        let c = self.new_pairs(input);
        let gid = self.sc.token + 64;
        self.main.launch(self.k.d_token, (1, 1), 1, &TokenA { token: gid, v: input });
        let (mut out, mut all) = (vec![], 1.0);
        let mut next = (self.pair_ids(), self.last_h, c, self.pairs);
        for i in 0..most {
            let host = unsafe { &*(self.guess_at(i) as *const [AtomicU32; 2]) };
            host[0].store(u32::MAX, Release);
            let (ids, hs, n, at) = next;
            let h = self.drafting(|e| e.draft_step(d, ids, hs, n, at, gid + (i * 4 + 4) as Ptr, p(e.guess_at(i)), p(e.mails) as Ptr + ((MOE * VT + i) * MAIL) as Ptr));
            next = (gid + (i * 4 + 4) as Ptr, h, 1, at + n);
            self.flush();
            spin(|| host[0].load(Acquire) != u32::MAX);
            let (tok, prob) = (host[0].load(Acquire), f32::from_bits(host[1].load(Acquire)));
            all *= self.trust[i][bin(prob)];
            if all < self.opt.bar && i > 0 { break; }
            out.push((tok, prob));
            if self.near.on { let more: Vec<u32> = std::iter::once(input).chain(out.iter().map(|x: &(u32, f32)| x.0)).collect(); self.soon(&more); }
            if all < self.opt.bar * 1.6 { break; } // the next one would hardly pass
        }
        self.pairs += c;
        (gid, out)
    }
    /// Only NemoChonk's draft head keeps words of earlier chats.
    fn forget(&mut self) {}
    /// Before a pass with guesses from the text: the draft head still has to see the pairs of the last pass.
    fn draft_catch_up(&mut self, input: u32) {
        if self.last_n == 0 { return; }
        let (m, c) = (self.m.clone(), self.new_pairs(input));
        let (ids, hs, at) = (self.pair_ids(), self.last_h, self.pairs);
        self.drafting(|e| e.draft_in(m.draft.as_ref().unwrap(), ids, hs, c, at));
        self.pairs += c;
    }
    /// After a chunk of the prompt: the draft head sees its last pairs, as far as it looks back. Only their keys and values count.
    fn prompt_pairs(&mut self, ids: &[u32], at: usize, t: usize) {
        let m = self.m.clone();
        let Some(d) = &m.draft else { return };
        let (k, s, big) = (self.k, self.main, self.sc);
        let st = ids.len().saturating_sub(SEEN).max(at) - at;
        const N: usize = 256;
        // the buffers of the routed experts are free now
        let (x, y) = (big.part, big.part + (N * 2 * WIDE * 2) as Ptr);
        self.sc.st = y + (N * WIDE * 2) as Ptr;
        let a = &d.attn.proj;
        let kv = Mat { w: a.w + (AH * 512 * H) as Ptr, s: a.s + (AH * 512 * H / 16) as Ptr, n: 1024, ..*a };
        for i in (st..t.saturating_sub(1)).step_by(N) {
            let n = N.min(t - 1 - i);
            s.launch(k.m_join_many, (n as u32, 1), GH, &Join { table: m.embed_dev, ids: p(self.h_ids) + (i * 4 + 4) as Ptr, h: big.st + (i * WIDE * 4) as Ptr, ne: d.ne, nh: d.nh, y: x, eps: m.eps });
            self.gemm(&d.join, x, y, n * 4, H);
            #[repr(C)] #[derive(Clone, Copy)] struct Cast { x: Ptr, y: Ptr }
            s.launch(k.m_cast, (n as u32 * 4, 1), GH, &Cast { x: y, y: self.sc.st });
            self.enter(k.p_enter, 0, n, Some(&d.amix), EnterA::default());
            self.mix_many(&d.amix, big.xa, n);
            self.gemm(&kv, big.xa, big.proj + (AH * 512 * 2) as Ptr, n, ADIM);
            s.launch(k.m_prep_many, (2, n as u32), 256, &AttnA { kv: big.dkv + KV_BLOCK as Ptr, ..self.attn_args(&d.attn, self.pairs, n, 32) });
            self.pairs += n;
        }
        self.sc = big;
        if at + t == ids.len() {
            #[repr(C)] #[derive(Clone, Copy)] struct Cp { dst: Ptr, src: Ptr }
            s.launch(k.d_copy, (groups(WIDE * 4, 4096), 1), 256, &Cp { dst: self.small.st, src: big.st + ((t - 1) * WIDE * 4) as Ptr });
            (self.last_h, self.last_n) = (self.small.st, 1);
        }
        s.sync();
    }
    /// Puts what the picture reader saw where the embeddings of the pictures' tokens would be, in a chunk from `pos` on.
    fn place_pictures(&self, pos: usize, t: usize) {
        let rows = self.scratch_rows(t) / 2; // fit into sc.um
        for (at, p) in &self.pictures {
            let (mut i, end) = (pos.max(*at), (pos + t).min(at + p.tokens()));
            while i < end {
                let n = rows.min(end - i);
                let seen = &p.seen().expect("read before the prompt")[(i - at) * H..];
                self.main.sync(); // the piece before has left sc.um
                self.main.copy_h2d(self.sc.um, seen.as_ptr() as _, n * H * 4);
                #[repr(C)] #[derive(Clone, Copy)] struct Put { x: Ptr, st: Ptr }
                self.main.launch(self.k.v_put, (n as u32, 1), GH, &Put { x: self.sc.um, st: self.sc.st + ((i - pos) * WIDE * 4) as Ptr });
                i += n;
            }
        }
    }
    /// Without a table: what all tokens behind the present ones are moved by.
    fn turned(&mut self) {
        let mut p = Places::default();
        if self.tokens.iter().any(|t| t >> 31 == 1) { for &t in &self.tokens { p.step(t); } self.placed = (0, 0, self.tokens.len() as i32 - p.next() as i32); } else { self.placed = (0, 0, 0); }
    }
    /// The positions of the chunk `ids` and of the three tokens before it, whose block it may complete.
    fn place_tokens(&mut self, ids: &[u32]) {
        if !self.tokens.iter().chain(ids).any(|t| t >> 31 == 1) { return; }
        let (pos, mut p) = (self.tokens.len(), Places::default());
        let from = pos.saturating_sub(3);
        for &t in &self.tokens[..from] { p.step(t); }
        let v: Vec<[u32; 2]> = self.tokens[from..].iter().chain(ids).map(|&t| p.step(t)).collect();
        self.main.copy_h2d(self.sc.place, v.as_ptr() as _, v.len() * 8);
        self.main.sync();
        self.placed = (self.sc.place.wrapping_sub((from * 8) as Ptr), (pos + ids.len()) as i32, (pos + ids.len()) as i32 - p.next() as i32);
    }

    /// After a conversation came back from RAM: the GPU's list of its tokens.
    fn restored(&self) {
        let v: Vec<u32> = self.tokens.iter().map(|&t| word(t)).collect();
        self.main.copy_h2d(self.sc.past, v.as_ptr() as _, v.len() * 4);
        self.main.sync();
    }

    fn chunk(&mut self, ids: &[u32], _shared: usize, _turns: Option<&mut Turns>) {
        let m = self.m.clone();
        let (t, pos, k, s, eps) = (ids.len(), self.tokens.len(), self.k, self.main, m.eps);
        let (_, p_ple_rows) = self.ple_rows();
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        s.launch(k.d_embed, (t as u32, 1), (H / 32) as u32, &Embed { table: m.embed_dev, ids: p(self.h_ids), st: self.sc.st, past: self.sc.past + (pos * 4) as Ptr });
        self.near_chunk(ids);
        let (mut table, mut next) = (m.ple.table, Some(std::mem::take(&mut self.near.next)));
        self.place_pictures(pos, t);
        self.place_tokens(ids);
        let ring0 = self.ring;
        let subs: Vec<(usize, usize)> = (0..t).step_by(SUB).map(|o| (o, SUB.min(t - o))).collect();
        let half = |p: Ptr, o: usize| p + (o * H * 2) as Ptr;
        let mut gi = 0;
        let host0 = Instant::now();
        let attn_layers: Vec<(usize, usize)> = m.blocks.iter().enumerate().filter_map(|(b, blk)| if let Mixer::Attn(a) = &blk.mixer { Some((b, a.layer)) } else { None }).collect();
        if let Some(&(_, l0)) = attn_layers.first() { self.prefetch_layer(l0, 0); }
        let mut attn_at = 0usize;
        for (b, blk) in m.blocks.iter().enumerate() {
            if b == 1 && self.near.on { table = self.near_ready(ids, next.take().unwrap()); }
            if attn_at < attn_layers.len() && attn_layers[attn_at].0 == b {
                let (cur, alt) = (attn_at & 1, (attn_at + 1) & 1);
                if self.stage_bufs[0] != 0 && self.first > 0 && self.kv_stage > 0 {
                    self.stage = self.stage_bufs[cur];
                    self.main.wait_event(self.stage_ready[cur].last());
                }
                if let Some(&(_, ln)) = attn_layers.get(attn_at + 1) { self.prefetch_layer(ln, alt); }
                attn_at += 1;
            }
            let sc = &self.sc;
            self.stamp("enter");
            for (j, &(o, n)) in subs.iter().enumerate() {
                let (from, to) = (self.state[(ring0 + j) % self.states], self.state[(ring0 + j + 1) % self.states]);
                if b == 1 {
                    let table = if self.near.on { table + (o * 16 * m.rows.as_ref().unwrap().row()) as Ptr } else { table };
                    s.launch(p_ple_rows, (16, n as u32), G_ROW, &PleRow { table, past: sc.past, y: sc.emb, pos: (pos + o) as i32, scale: m.ple.scale });
                    self.gemm(&m.ple.kv, sc.emb, sc.proj, n, WIDE + H);
                    self.more_rows(m.ple.kv.n, &[m.ple.rest], sc.emb, n, WIDE + H);
                    let a = PleA { st: sc.st + (o * WIDE * 4) as Ptr, from: from + PAST as Ptr, to: to + PAST as Ptr, ..self.ple_args(n) };
                    s.launch(k.p_ple, (4, n as u32), GH, &a);
                    s.launch(k.p_ple_conv, (32, n as u32), GH, &a);
                }
                self.enter(k.p_enter, o, n, Some(&blk.amix), EnterA::default());
                self.stamp("enter");
                let um = half(sc.um, o);
                self.mix_many(&blk.amix, sc.xa, n);
                self.stamp("mix");
                match &blk.mixer {
                    Mixer::Gdn(g) => {
                        self.lin_many(g, n);
                        self.stamp("linear attention, projection");
                        let (c, z) = ((gi * CONV) as Ptr, (GDNS * CONV + gi * SSM) as Ptr);
                        let a = PGdn { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: from + c, conv_out: to + c, ssm_in: from + z, ssm_out: to + z, o: sc.o, prep: sc.inter, t: n as i32, eps };
                        s.launch(k.p_conv, (N_CONV, groups(n, CONV_T)), 256, &a);
                        self.stamp("linear attention, convolution");
                        self.recurrence(n, &a);
                        self.stamp("linear attention, recurrence");
                        s.launch(k.p_gdn_norm, (NV, n as u32), 32, &a);
                        self.stamp("linear attention, norm");
                        self.gemm(&g.out, sc.o, um, n, H);
                        self.stamp("linear attention, output");
                    }
                    Mixer::Attn(a) => { self.attention(a, sc.xa, um, pos + o, n); self.stamp("attention, output"); }
                }
                self.enter(k.p_enter, o, n, Some(&blk.fmix), EnterA { u: um, ..EnterA::default() });
                self.stamp("enter");
                self.mix_many(&blk.fmix, half(sc.lat, o), n);
                self.stamp("mix");
            }
            if matches!(blk.mixer, Mixer::Gdn(_)) { gi += 1; }

            let q = &blk.moe;
            s.launch(k.p_router, (groups(EXPERTS, 128), groups(t, 128)), 128, &PFirst { w: q.router.w, x: sc.lat, y: sc.logits, t: t as i32, scale: q.router.scale });
            s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: sc.logits, ids: p(self.h_route), wts: p(self.h_wts) });
            self.lat_to_ram(t);
            self.stamp("router, route");
            let seq = self.signal();
            self.flush();
            let sc = &self.sc;
            s.launch(k.p_shared1, (groups(2 * XM, 128), groups(t, 128)), 128, &PFirst { w: q.s1.w, x: sc.lat, y: sc.inter, t: t as i32, scale: q.s1.scale });
            self.gemm(&q.s2, sc.inter, sc.us, t, H);
            self.stamp("shared expert");
            self.flush();
            let cpu = self.experts(b, t, seq);
            self.stamp("waiting for the CPU's experts");
            let sc = &self.sc;
            self.enter(k.p_enter_moe, 0, t, None, EnterA { u: sc.us, part: sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, wts: p(self.h_wts), on_gpu: p(self.h_on), x: sc.lat, gate: q.gate, ..EnterA::default() });
            self.stamp("enter after experts");
            if b % 8 == 7 { self.flush(); }
            #[cfg(target_os = "linux")]
            if let Some(pacer) = &mut self.hotspot { pacer.tick(s); }
        }
        self.ring = (ring0 + subs.len()) % self.states;
        (self.placed.0, self.placed.1) = (0, 0); // what follows is text
        let t1 = Instant::now();
        s.sync();
        self.times[4] += t1.elapsed().as_secs_f64();
        self.report_stamps(t, host0.elapsed().as_secs_f64());
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }
    /// The linear attention's recurrence over the `n` tokens of a prompt.
    fn recurrence(&self, n: usize, a: &PGdn) {
        let (k, s) = (self.k, self.main);
        if old_gdn() {
            s.launch(k.p_gdn_prep, (N_GDN, n as u32), 32, a);
            s.launch(k.p_gdn, (NV, 32), 32, a);
        } else {
            s.launch(k.p_gdn_blocks, (NV, groups(n, 16)), 32, a);
            s.launch(k.p_gdn_scan, (NV, 8), 32, a);
        }
    }
    fn attention(&self, a: &Attn, x: Ptr, um: Ptr, pos: usize, n: usize) {
        let (k, lk, s, sc) = (self.k, self.look(), self.main, &self.sc);
        self.heads_many(a, x, n);
        let base = self.attn_args(a, pos, n, 64);
        self.stamp("attention, projection");
        if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) { s.launch(sl.p_prep, (N_PREP, n as u32), 256, &self.spill_args(base)); }
        else { s.launch(lk.p_prep, (N_PREP, n as u32), 256, &base); }
        self.stamp("attention, prepare");
        let batch = sc.abatch.min(sc.score_len / base.stride as usize).max(1);
        for o in (0..n).step_by(batch) {
            let c = batch.min(n - o);
            let off = |b: Ptr, per: usize| b + (o * per) as Ptr;
            let mut t = AttnA { x: off(sc.proj, ADIM * 2), q: off(sc.aq, AH * 256 * 4), iq: off(sc.iq, 512 * 4), y: off(sc.o, AH * 256 * 2), pos: (pos + o) as i32, t: c as i32, ..base };
            let score = |t: &AttnA, g| if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) { s.launch(sl.p_score, (g, c as u32), 32, &self.spill_args(*t)); }
                else { s.launch(lk.p_score, (g, c as u32), 32, t); };
            match prompt_attn() {
                PromptAttn::Flash => { if fast_search() && t.pos as usize / 4 >= BEST { self.search(&mut t); } else { self.choose(&mut t, 128, score); } self.stamp("attention, search"); self.flash(&t); self.stamp("attention, look up"); }
                PromptAttn::Fp32 => self.look_up(&mut t, k.p_attn_sum, 128, score),
                PromptAttn::Exact => {
                    self.choose(&mut t, 128, score);
                    if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) { s.launch(sl.exact, (NA, c as u32), 256, &self.spill_args(t)); }
                    else { s.launch(lk.exact, (NA, c as u32), 256, &t); }
                }
            }
        }
        self.gemm(&a.out, sc.o, um, n, H);
    }
    /// The states with the current one first: kernels count round RING of them, the engine may have fewer.
    fn states_from_here(&self) -> [Ptr; RING] { std::array::from_fn(|j| self.state[(self.ring + j) % self.states]) }
    /// After a chunk of the prompt: the final hidden states of all its tokens go to sc.xa.
    fn hidden(&self, t: usize) {
        for o in (0..t).step_by(VT) {
            let n = VT.min(t - o);
            self.enter(self.k.d_enter, o, n, Some(&self.m.head_mix), EnterA::default());
            self.mix(&self.m.head_mix, self.sc.xa + (o * H * 4) as Ptr, n);
        }
    }

    /// Times every decode kernel: many launches back to back, so launch and barrier overhead is included once each.
    fn profile_decode(&mut self) {
        let m = self.m.clone();
        let (k, kt, lk, s, sc, eps) = (self.k, self.kt, self.look(), self.main, &self.sc, m.eps);
        let (d_ple_rows, _) = self.ple_rows();
        let (b0, b3) = (&m.blocks[0], &m.blocks[3]);
        let (Mixer::Gdn(g), Mixer::Attn(a), q) = (&b0.mixer, &b3.mixer, &b0.moe) else { unreachable!() };
        let mut route = [0u32; 1 + 3 * KX];
        { let c = self.svc.cache.lock().unwrap(); let have: Vec<u32> = (0..c.0.slots.len()).filter(|&x| c.0.slots[x] >= 0).map(|x| x as u32).collect(); for i in 0..KX { route[1 + 2 * KX + i] = self.sizes.number(have[(i + 1) * have.len() / (KX + 1)] as usize) as u32; } }
        s.copy_h2d(sc.route, route.as_ptr() as *const u8, route.len() * 4);
        s.sync();
        let mut total = 0.0;
        let mut t = |name: &str, per_token: usize, bytes: usize, f: &dyn Fn()| {
            let n = 300;
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..n { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / n as f64;
            total += us * per_token as f64;
            println!("{name:28} {us:8.1} us x {per_token:3} = {:7.0} us  {:5.0} GB/s", us * per_token as f64, bytes as f64 / us / 1000.0);
        };
        let e0 = EnterA::default();
        let f = self.ffn_args(q);
        t("enter", 41, 0, &|| self.enter(k.d_enter, 0, 1, Some(&b0.fmix), EnterA { u: sc.um, ..e0 }));
        t("mixer, squeeze", 81, b0.amix.down.bytes(), &|| self.low(&b0.amix.down, 1));
        t("mixer, gates", 81, b0.amix.up.bytes(), &|| s.launch(if b0.amix.up.q8() { kt.d_mix_head } else { kt.d_mix }[0], (H as u32, 1), 32, &MixA { w: b0.amix.up.w, s: b0.amix.up.s, lo: sc.lo, xn: sc.xn, y: sc.xa, scale: 1.0 }));
        t("linear attention, projection", 30, g.proj.bytes() + g.ba.bytes(), &|| self.lin(g, 1));
        t("linear attention, recurrence", 30, 2 * SSM, &|| s.launch(k.d_gdn, (NV, 1), 256, &GdnA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: 0, s: (GDNS * CONV) as u64, ring: 0, t: 1, eps }));
        t("linear attention, output", 30, g.out.bytes(), &|| self.gemv(&g.out, sc.o, sc.um, 1));
        t("router, shared expert 1", 40, q.router.bytes() + q.s1.bytes(), &|| s.launch(kt.d_ffn_a[0], (N_ONE + 1, 1), HG, &FfnAA { router: q.router.w, sh: q.s1.w, gate: q.gate, x: sc.lat, logits: sc.logits, sy: sc.sy, sg: sc.sg, rscale: 1.0, sscale: 1.0 }));
        t("route + mail", 40, 0, &|| s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, x: sc.lat, table: self.table, route: sc.route + 1024, mail: p(self.mails) + (MOE * VT * MAIL) as Ptr, seq: 0, batch: 1 }));
        t("experts 1", 40, m.experts_bytes(0).0, &|| s.launch(k.d_ffn1, (N_X1, 1), GH, &f));
        t("experts 2, shared expert 2", 40, m.experts_bytes(0).1 + q.s2.bytes(), &|| s.launch(kt.d_ffn2[0], (N_S2 + N_X2, 1), G_X, &f));
        t("enter after experts", 40, 0, &|| self.enter(k.d_enter_moe, 0, 1, Some(&b0.fmix), EnterA { u: sc.us, route: sc.route, part: sc.part, ..e0 }));
        if m.ple.table != 0 { t("n-grams, rows from RAM", 1, 0, &|| s.launch(d_ple_rows, (16, 1), G_ROW, &PleRow { table: m.ple.table, past: sc.past, y: sc.emb, pos: 2, scale: m.ple.scale })); }
        t("n-grams, key and value", 1, m.ple.kv.bytes(), &|| self.gemv(&m.ple.kv, sc.emb, sc.proj, 1));
        t("n-grams, gate, convolution", 1, 0, &|| s.launch(k.d_ple, (4, 1), GH, &PleStep { p: self.ple_args(1), st: self.state, off: PAST as u64, ring: 0 }));
        t("attention, projection", 10, a.proj.bytes() + a.idx.bytes(), &|| self.heads(a, 1));
        let at = self.attn_args(a, 4095, 1, 32);
        t("attention, queries and keys", 10, 0, &|| s.launch(lk.d_prep, (N_PREP, 1), 256, &at));
        t("attention, choose and look up", 10, 0, &|| self.look_up(&mut at.clone(), k.d_attn_sum, SCORED, |t, g| s.launch(lk.d_score[0], (g, 1), 32, t)));
        {
            // the parts of the look-up; `at` has 1,024 blocks behind it, so that 512 are chosen
            let x = AttnA { list: sc.list, ..at };
            let g = (groups(BEST * 4 + 3, 32), 1);
            t("  scores of the blocks", 0, 0, &|| s.launch(lk.d_score[0], (groups(1024, SCORED), 1), 32, &x));
            t("  choice", 0, 0, &|| s.launch(k.d_choose, (1, 1), 256, &x));
            for c in [32, 16, 8, 4] { t(&format!("  queries times keys, {c}"), 0, 0, &|| s.launch(lk.dot, (groups(BEST * 4 + 3, c), 1), 32, &AttnA { chunk: c as i32, ..x })); }
            t("  softmax", 0, 0, &|| s.launch(k.a_soft, (NA, 1), 256, &x));
            t("  weights times values", 0, 0, &|| s.launch(lk.val, g, 32, &x));
            t("  sum of the parts", 0, 0, &|| s.launch(k.d_attn_sum, (NA, 1), 256, &x));
        }
        t("attention, output", 10, a.out.bytes(), &|| self.gemv(&a.out, sc.o, sc.um, 1));
        t("output head", 1, m.head.bytes(), &|| self.gemv(&m.head, sc.xa, sc.vocab, 1));
        if let Some(d) = &m.draft { t("draft head, one guess", 0, 0, &|| { self.draft_step(d, p(self.h_ids), sc.xn, 1, 2048, sc.token + 68, p(self.guess_at(0)), p(self.mails) + (MOE * VT * MAIL) as Ptr); }); }
        println!("sum {:.2} ms per token", total / 1000.0);
        self.reset();
    }
    /// Times the prefill kernels on a full mixer pass of 2048 tokens; attention at position PYROCLAST_PROFILE_AT (2048).
    fn profile_prefill(&mut self) {
        self.reset();
        let at: usize = std::env::var("PYROCLAST_PROFILE_AT").ok().and_then(|v| v.parse().ok()).unwrap_or(SUB);
        self.prompt_room(at + SUB);
        let m = self.m.clone();
        let (k, lk, s, sc, eps, n) = (self.k, self.look(), self.main, &self.sc, m.eps, SUB);
        let (b0, b3) = (&m.blocks[0], &m.blocks[3]);
        let (Mixer::Gdn(g), Mixer::Attn(a), q) = (&b0.mixer, &b3.mixer, &b0.moe) else { unreachable!() };
        let mut total = 0.0;
        // `times`: passes of 2048 tokens for a 4096-token prompt
        let mut t = |name: &str, times: usize, macs: usize, f: &dyn Fn()| {
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..4 { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 4.0;
            total += us * times as f64;
            println!("{name:28} {us:8.0} us x {times:3} = {:7.1} ms  {:5.1} T mult-adds/s", us * times as f64 / 1000.0, (macs * n) as f64 / us / 1e6);
        };
        let mac = |m: &Mat| m.k * m.n;
        let e0 = EnterA::default();
        t("enter", 160, 0, &|| self.enter(k.p_enter, 0, n, Some(&b0.fmix), EnterA { u: sc.um, ..e0 }));
        t("mixer, squeeze", 160, mac(&b0.amix.down), &|| self.squeeze(&b0.amix.down, n));
        t("mixer, gates", 160, mac(&b0.amix.up), &|| s.launch(if b0.amix.up.q8() { k.p_mix_q8 } else { k.p_mix }, (groups(n, 128), groups(WIDE, 128)), 128, &PMix { w: b0.amix.up.w, lo: sc.lo, xn: sc.xn, y: sc.xa, t: n as i32, scale: b0.amix.up.scale, s: b0.amix.up.s }));
        t("linear attention, projection", 60, mac(&g.proj), &|| self.lin_many(g, n));
        let z = (GDNS * CONV) as Ptr;
        let x = PGdn { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: self.state[1], conv_out: self.state[2], ssm_in: self.state[1] + z, ssm_out: self.state[2] + z, o: sc.o, prep: sc.inter, t: n as i32, eps };
        t("linear attention, convolution", 60, 0, &|| s.launch(k.p_conv, (N_CONV, groups(n, CONV_T)), 256, &x));
        if old_gdn() {
            t("linear attention, q k decay beta", 60, 0, &|| s.launch(k.p_gdn_prep, (N_GDN, n as u32), 32, &x));
            t("linear attention, recurrence", 60, 0, &|| s.launch(k.p_gdn, (NV, 32), 32, &x));
        } else {
            t("linear attention, blocks", 60, 0, &|| s.launch(k.p_gdn_blocks, (NV, groups(n, 16)), 32, &x));
            t("linear attention, recurrence", 60, 0, &|| s.launch(k.p_gdn_scan, (NV, 8), 32, &x));
        }
        t("linear attention, norm", 60, 0, &|| s.launch(k.p_gdn_norm, (NV, n as u32), 32, &x));
        t("linear attention, output", 60, mac(&g.out), &|| self.gemm(&g.out, sc.o, sc.um, n, H));
        t("attention, all of it", 20, 0, &|| self.attention(a, sc.xa, sc.um, at, n));
        {
            t("  projection", 0, mac(&a.proj), &|| self.heads_many(a, sc.xa, n));
            let x = AttnA { t: ABATCH as i32, list: sc.list, ..self.attn_args(a, at + SUB - 1 - 128, 128, 64) };
            let (c, times) = (ABATCH as u32, SUB / ABATCH);
            let many = |f: &dyn Fn()| for _ in 0..times { f() };
            let keys = if (at + SUB) / 4 > BEST { BEST * 4 + 3 } else { at + SUB };
            t("  queries and keys", 0, 0, &|| s.launch(lk.p_prep, (N_PREP, n as u32), 256, &AttnA { pos: at as i32, t: n as i32, ..x }));
            t("  scores", 0, 0, &|| many(&|| s.launch(lk.p_score, (groups((at + SUB) / 4, 128), c), 32, &x)));
            t("  choice", 0, 0, &|| many(&|| { self.top_blocks(x.score, x.blocks, x.stride as usize, x.pos as usize + 1, ABATCH); s.launch(k.a_list, (c, 1), 256, &x); }));
            t("  keys, softmax, values", 0, keys * AH * 512, &|| many(&|| self.flash(&x)));
            t("  output", 0, mac(&a.out), &|| self.gemm(&a.out, sc.o, sc.um, n, H));
        }
        t("router", 80, mac(&q.router), &|| s.launch(k.p_router, (groups(EXPERTS, 128), groups(n, 128)), 128, &PFirst { w: q.router.w, x: sc.lat, y: sc.logits, t: n as i32, scale: 1.0 }));
        t("route", 80, 0, &|| s.launch(k.p_route, (n as u32, 1), 32, &PRoute { logits: sc.logits, ids: p(self.h_route), wts: p(self.h_wts) }));
        t("shared expert 1", 80, mac(&q.s1), &|| s.launch(k.p_shared1, (groups(2 * XM, 128), groups(n, 128)), 128, &PFirst { w: q.s1.w, x: sc.lat, y: sc.inter, t: n as i32, scale: 1.0 }));
        t("shared expert 2", 80, mac(&q.s2), &|| self.gemm(&q.s2, sc.inter, sc.us, n, H));
        // 128 experts with 128 tokens each = 16384 pairs = one chunk of 2048
        let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, limit: self.opt.chunk * KX, per: XT.0, mark: m.mark(), batches: vec![] };
        for e in 0..128u32 { let v: Vec<u32> = (0..128).map(|i| e * 128 + i).collect(); w.add(&v, self.slot(30 + e as usize * 7), e as usize, None); }
        w.close(None);
        s.copy_h2d(sc.groups, self.h_groups as *const u8, w.ng * 16);
        s.copy_h2d(sc.tasks, self.h_tasks as *const u8, w.nt * 4);
        s.sync();
        let x = |b: &Batch| ExpertMixedA { x: self.expert_args(0, b), sh: q.s2.w }; // files without mixed experts take the first part of it
        t("routed experts 1", 80, KX * 2 * XM * H, &|| for b in &w.batches { s.launch(k.p_expert1, (XG.0, (b.g1 - b.g0) as u32), XT.1, &x(b)); });
        t("routed experts 2", 80, KX * XM * H, &|| for b in &w.batches { s.launch(k.p_expert2, (XG.1, (b.g1 - b.g0) as u32), XT.1, &x(b)); });
        t("enter after experts", 80, 0, &|| self.enter(k.p_enter_moe, 0, n, None, EnterA { u: sc.us, part: sc.part, wts: p(self.h_wts), on_gpu: p(self.h_on), x: sc.lat, gate: q.gate, ..e0 }));
        println!("sum {:.2} s for 4096 tokens = {:.0} tok/s", total / 1e6, 4096.0 / total * 1e6);
        self.main.sync();
        self.sc = self.small;
        self.fit_kv(1);
        self.reset();
    }
    /// After `feed`: scores every block for the last attention layer again and compares the GPU's choice of 512 with a plain
    /// sort, and the scores with ones computed here from the cached keys.
    fn verify_indexer(&self) -> Result<String, String> {
        let (n, nb) = (self.tokens.len(), self.tokens.len() / 4);
        if nb <= BEST { return Ok("context too short for the indexer".into()); }
        let sc = &self.sc;
        let a = self.m.blocks.iter().rev().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(a) } else { None }).unwrap();
        self.main.sync();
        let mut t = self.attn_args(a, n - 1, 1, 32);
        if let Some(sl) = self.sk.map(|sk| sk.look(self.opt.kv)) {
            self.choose(&mut t, SCORED, |t, g| self.main.launch(sl.d_score[0], (g, 1), 32, &self.spill_args(*t)));
        } else {
            self.choose(&mut t, SCORED, |t, g| self.main.launch(self.look().d_score[0], (g, 1), 32, t));
        }
        self.main.sync();
        let get = |p: Ptr, bytes: usize| { let mut v = vec![0u32; bytes / 4]; self.main.copy_d2h(v.as_mut_ptr() as *mut u8, p, bytes); self.main.sync(); v };
        let f = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let score = f(get(sc.score, nb * 4));
        let list = get(sc.list, (BEST * 4 + n % 4) * 4);
        let mut best: Vec<u32> = (0..nb as u32).collect();
        best.sort_by(|&x, &y| score[y as usize].total_cmp(&score[x as usize]).then(x.cmp(&y)));
        best.truncate(BEST);
        best.sort();
        let want: Vec<u32> = best.iter().flat_map(|b| b * 4..b * 4 + 4).chain(nb as u32 * 4..n as u32).collect();
        if want != list { return Err(format!("the GPU's positions differ from a plain sort in {} places", want.iter().zip(&list).filter(|(a, b)| a != b).count())); }
        let q = f(get(sc.iq, 2048));
        let mut worst = 0f32;
        for j in (0..nb).step_by((nb / 400).max(1)) {
            let at = if self.win > 0 {
                self.win_base - ((j * 4 / KV_POS + 1) * self.kv_idxb) as Ptr + (a.layer * KV_IDX_LAYER + j % (KV_POS / 4) * 256) as Ptr
            } else {
                self.kv_end - ((j * 4 / KV_POS + 1) * self.kvb) as Ptr + (a.layer * (self.kvb / ATTN) + KV_POS * (kvq::per_position(self.opt.kv) - 64) + j % (KV_POS / 4) * 256) as Ptr
            };
            let k: Vec<f32> = get(at, 256).iter().flat_map(|&x| [x as u16, (x >> 16) as u16]).map(crate::gguf::f16_to_f32).collect();
            let s: f32 = (0..4).map(|h| (0..128).map(|i| q[h * 128 + i] * k[i]).sum::<f32>().max(0.0)).sum();
            worst = worst.max((s - score[j]).abs());
        }
        let top = score.iter().copied().fold(f32::MIN, f32::max);
        Ok(format!("the {BEST} chosen of {nb} blocks match a plain sort exactly (from {} to {}); scores recomputed on the CPU differ by at most {worst:.1e} (best score {top:.2})", best[0], best[BEST - 1]))
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    #[test] fn streamed_layout_sums_to_full_block() {
        for kv in [Kv::F16, Kv::Int8, Kv::Nvfp4, Kv::Q4] {
            assert_eq!(kv_kv_block(kv) + KV_IDX_BLOCK, kv_block(kv).unwrap(), "{kv:?}");
            assert_eq!(kv_kv_layer(kv) - kv_stage_layer(kv), KV_POS * 256, "{kv:?}");
        }
        assert_eq!((kv_kv_block(Kv::F16), KV_IDX_BLOCK), ((90 << 20) / 10 * ATTN, (5 << 19) / 10 * ATTN));
        assert_eq!((kv_kv_block(Kv::Int8), KV_IDX_BLOCK), (5_373_952 * ATTN, (5 << 19) / 10 * ATTN));
        assert_eq!((kv_kv_block(Kv::Nvfp4), KV_IDX_BLOCK), (3_407_872 * ATTN, (5 << 19) / 10 * ATTN));
        assert_eq!(kv_kv_block(Kv::Q4), kv_kv_block(Kv::Nvfp4));
    }
}
