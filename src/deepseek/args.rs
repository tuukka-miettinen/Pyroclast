// What the kernels of kernels/deepseek.cpp are called with, field for field.
#![allow(dead_code)]
use crate::hip::Ptr;
macro_rules! args { ($($(#[$m:meta])* $name:ident { $($f:ident: $t:ty),* $(,)? })*) => { $($(#[$m])* #[repr(C)] #[derive(Clone, Copy, Default)] pub struct $name { $(pub $f: $t),* })* } }
args! {
    EmbedArgs { table: Ptr, ids: Ptr, u: Ptr }
    /// how: 0 = u is the last half layer's result, 1 = u is a word, 2 = the streams are up to date.
    WideArgs { st: Ptr, u: Ptr, mix: Ptr, func: Ptr, x: Ptr, part: Ptr, how: i32, t: i32 }
    FinArgs { part: Ptr, scale: Ptr, base: Ptr, mix: Ptr, x: Ptr, norm: Ptr, y: Ptr }
    EngramArgs { st: Ptr, u: Ptr, mix: Ptr, kv: Ptr, gate: Ptr, on: Ptr, how: i32, pad: i32 }
    NearArgs { rows: Ptr, y: Ptr }
    Part { w: Ptr, n: i32, at: i32 }
    InArgs { a: Part, b: Part, x: Ptr, y: Ptr, stride: i32, pad: i32 }
    MulArgs { w: Ptr, x: Ptr, y: Ptr, n: i32, stride: i32 }
    GateArgs { gate: Ptr, w: Ptr, x: Ptr, logits: Ptr, mid: Ptr }
    PrepArgs { y: Ptr, qn: Ptr, kn: Ptr, turns: Ptr, qr: Ptr, win: Ptr, pairs: Ptr, pos: i32, stride: i32, ring: i32, pring: i32 }
    RingArgs { from: Ptr, to: Ptr, fring: i32, tring: i32, pos: i32, words: i32 }
    LatentArgs { y: Ptr, pairs: Ptr, norm: Ptr, find: Ptr, fnorm: Ptr, turns: Ptr, end: Ptr, src: i32, first: i32, pos: i32, stride: i32, pring: i32, pad: i32 }
    FindArgs { q: Ptr, w: Ptr, turns: Ptr, out: Ptr, pos: i32, stride: i32, wstride: i32, pad: i32 }
    /// Token t sees (n0 + t) / div keys.
    ScoreArgs { end: Ptr, q: Ptr, blocks: Ptr, score: Ptr, src: i32, n0: i32, div: i32, stride: i32 }
    AttnArgs { q: Ptr, win: Ptr, end: Ptr, list: Ptr, blocks: Ptr, sink: Ptr, turns: Ptr, o: Ptr, src: i32, pos: i32, n0: i32, div: i32, stride: i32, ring: i32 }
    RouteArgs { logits: Ptr, bias: Ptr, x: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
    LookArgs { logits: Ptr, was: Ptr, diff: Ptr, now: Ptr, next: Ptr, bias: Ptr, mail: Ptr, seq: u32, rate: f32 }
    FfnArgs { arena: Ptr, route: Ptr, x: Ptr, y: Ptr, w: Ptr, mid: Ptr, u: Ptr, slot: i64, kind: i32, t: i32 }
    PMulArgs { w: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, stride: i32, rows: i32, pad: i32 }
    PRouteArgs { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
    PSharedArgs { w: Ptr, x: Ptr, y: Ptr, t: i32, pad: i32 }
    ExpertArgs { groups: Ptr, tasks: Ptr, x: Ptr, inter: Ptr, part: Ptr, kind: i32, pad: i32 }
    PMergeArgs { wts: Ptr, on: Ptr, part: Ptr, cpu: Ptr, u: Ptr }
    MergeArgs { route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, u: Ptr, seq: u32, pad: u32 }
    // the guesser: deepguess.h
    TapArgs { st: Ptr, y: Ptr, at: i32, pad: i32 }
    GNormArgs { x: Ptr, w: Ptr, y: Ptr }
    GRouteArgs { logits: Ptr, bias: Ptr, table: Ptr, route: Ptr, told: Ptr }
    GFfnArgs { arena: Ptr, route: Ptr, x: Ptr, y: Ptr, w: Ptr, mid: Ptr, u: Ptr }
    MarkovArgs { logits: Ptr, w2: Ptr, w1: Ptr, conf: Ptr, x: Ptr, token: Ptr, part: Ptr, host: Ptr, inv_temp: f32, u: f32 }
}
/// The guesser: layers, tokens it guesses at once, experts per token, experts per layer, bytes of one and of a token's route.
pub const GUESS_LAYERS: usize = 3;
pub const GT: usize = 5;
pub const GX: usize = 3;
pub const GE: usize = 128;
pub const GSLOT: usize = 5120 * 2304 / 32 * 17 * 3;
pub const GROUTE: usize = GX * 12;
/// Scores that one group of g_markov looks at.
pub const MROWS: usize = 1024;
/// Bytes of the search's query per token, of a token's route, and of its letter to the CPU.
pub const FIND_Q: usize = 32 * 32 * 4 + 32 * 4 * 4 + 32 * 4 + 32 * 4;
pub const ROUTE: usize = 4 + 6 * 12;
pub const MAIL: usize = 24576;
/// The context's keys, per 4096 positions, one block before the other: 10240 keys of 356 bytes. See `key_at` in deepseek.cpp.
pub const KEY: usize = 356;
pub const KV_BLOCK: usize = 10240 * KEY;
