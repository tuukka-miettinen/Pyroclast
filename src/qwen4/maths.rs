// An expert that is not in VRAM, in whichever format the file has it: 8 bits (experts.rs) or 4 to 6 (kq.rs).
use super::{experts as q8, kq};
pub use super::experts::PIECES;

/// One expert's weights: kind 0 is Q8_0, kind k + 1 is kq::KINDS[k].
#[derive(Clone, Copy)]
pub struct E { pub p: *const u8, pub kind: usize }

/// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
pub unsafe fn layer1(e: E, x: *const f32, r0: usize, r1: usize, mid: *mut f32) { if e.kind == 0 { q8::layer1(e.p, x, r0, r1, mid) } else { kq::layer1(e.p, e.kind - 1, x, r0, r1, mid) } }
/// Piece `q` of the second layer.
pub unsafe fn layer2(e: E, mid: *const f32, q: usize, out: *mut f32) { if e.kind == 0 { q8::layer2(e.p, mid, q, out) } else { kq::layer2(e.p, e.kind - 1, mid, q, out) } }
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
pub unsafe fn expert(e: E, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) { if e.kind == 0 { q8::expert(e.p, x, out, tmp) } else { kq::expert(e.p, e.kind - 1, x, out, tmp) } }
