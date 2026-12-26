// An expert that is not in VRAM, in whichever format the file has it: 8 bits (experts.rs), 3 to 6 (kq.rs), NVFP4 (nv.rs), i-quants (iq.rs) or a format for each of its matrices (any.rs).
use super::{any, experts as q8, iq, kq, nv};
pub use super::experts::{PARTS, PIECES};

pub fn layer1_parts(_: usize) -> usize { PARTS }

/// The kind of an NVFP4 expert: the number after those of kq::KINDS.
pub const NV: usize = kq::KINDS.len() + 1;
/// The kinds of experts in i-quants: IQ + iq::kind().
pub const IQ: usize = NV + 1;
/// ANY + any::kind().
pub const ANY: usize = 1 << 16;
/// One expert's weights: kind 0 is Q8_0, kind k + 1 is kq::KINDS[k], kind NV is NVFP4, kind IQ + k is iq.rs's kind k, kind ANY + k any.rs's.
#[derive(Clone, Copy)]
pub struct E { pub p: *const u8, pub kind: usize, /// what lies apart of an expert in a file with mixed ones, see kq.rs
    pub more: *const u8 }
impl E { pub fn new(p: *const u8, kind: usize) -> E { E { p, kind, more: std::ptr::null() } } }

/// Values r0..r1 of silu(gate x) * (up x); both bounds are multiples of 32.
pub unsafe fn layer1(e: E, x: *const f32, r0: usize, r1: usize, mid: *mut f32) { match e.kind { 0 => q8::layer1(e.p, x, r0, r1, mid), NV => nv::layer1(e.p, x, r0, r1, mid), k if k >= ANY => any::layer1(e.p, k - ANY, x, r0, r1, mid), k if k >= IQ => iq::layer1(e.p, k - IQ, x, r0, r1, mid), k => kq::layer1(e.p, e.more, k - 1, x, r0, r1, mid) } }
/// Piece `q` of the second layer.
pub unsafe fn layer2(e: E, mid: *const f32, q: usize, out: *mut f32) { match e.kind { 0 => q8::layer2(e.p, mid, q, out), NV => nv::layer2(e.p, mid, q, out), k if k >= ANY => any::layer2(e.p, k - ANY, mid, q, out), k if k >= IQ => iq::layer2(e.p, k - IQ, mid, q, out), k => kq::layer2(e.p, e.more, k - 1, mid, q, out) } }
/// The same for the tokens that share an expert while writing, one after the other.
pub unsafe fn first(e: E, x: &[*const f32], r0: usize, r1: usize, mid: &[*mut f32]) { for (x, m) in x.iter().zip(mid) { layer1(e, *x, r0, r1, *m); } }
pub unsafe fn second(e: E, mid: &[*const f32], q: usize, out: &[*mut f32]) { for (m, o) in mid.iter().zip(out) { layer2(e, *m, q, *o); } }
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are 2048 floats each.
pub unsafe fn expert(e: E, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) { match e.kind { 0 => q8::expert(e.p, x, out, tmp), NV => nv::expert(e.p, x, out, tmp), k if k >= ANY => any::expert(e.p, k - ANY, x, out, tmp), k if k >= IQ => iq::expert(e.p, k - IQ, x, out, tmp), k => kq::expert(e.p, e.more, k - 1, x, out, tmp) } }
