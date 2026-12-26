// Keys and values with fewer bits (--kv int8, k6v4, q4_0), for the blocks that see the whole chat: how much room they take, and what the
// codes in kernels/kvq.h stand for. The other blocks keep 2048 tokens or so and stay f16.
use super::model::*;
use crate::gguf::f16_to_f32;
use crate::run::Kv;

const HEAD: usize = 128; // elements of a head of keys or values
const SHARE: usize = 32; // of them share a scale

/// Bytes of the keys, and of the values, of one position in one block.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Form { pub k: usize, pub v: usize }
impl Form {
    pub fn of(kv: Kv) -> Result<Form, String> {
        let bits = |k: usize, v: usize| { let size = |b: usize| KEYS * b / 8 + KEYS / SHARE * 2; Form { k: size(k), v: size(v) } };
        Ok(match kv {
            Kv::F16 => Form { k: KEYS * 2, v: KEYS * 2 },
            Kv::Int8 => bits(8, 8),
            Kv::K6v4 => bits(6, 4),
            Kv::Q4 => bits(4, 4),
            Kv::Nvfp4 => return Err("--kv nvfp4 is for Qwen4; Muse has int8, k6v4 and q4_0".into()),
        })
    }
    pub fn both(&self) -> usize { self.k + self.v }
}
fn half(b: &[u8], at: usize) -> f32 { f16_to_f32(u16::from_le_bytes([b[at], b[at + 1]])) }
fn worth(code: u8, bits: usize, scale: f32) -> f32 { (code as i32 - (1 << (bits - 1))) as f32 * scale }

/// The elements of one head of a key: 128, or NemoChonk's 256, whose values lie like that too.
pub fn key<const N: usize>(rec: &[u8], bits: usize) -> [f32; N] {
    std::array::from_fn(|e| {
        let (seg, n, scale) = (&rec[e / 16 * 2 * bits..], e % 16, half(rec, N * bits / 8 + e / SHARE * 2));
        if bits == 8 { return worth(seg[n], 8, scale); }
        let low = seg[n / 8 * 4 + n % 4] >> (n & 4) & 15;
        worth(if bits == 6 { low | (seg[8 + n % 4] >> (n / 4 * 2) & 3) << 4 } else { low }, bits, scale)
    })
}
/// Those of one head of a value; `rec` has the values of four positions, `p` is which.
pub fn value(rec: &[u8], bits: usize, p: usize) -> [f32; HEAD] {
    std::array::from_fn(|e| {
        let scale = half(rec, HEAD * bits / 2 + (e / SHARE * 4 + p) * 2);
        worth(if bits == 8 { rec[e * 4 + p] } else { rec[(e / 8 * 4 + e % 4) * 4 + p] >> (e & 4) & 15 }, bits, scale)
    })
}
/// Times the Hadamard matrix.
pub fn turn(x: &mut [f64]) {
    let mut half = 1;
    while half < x.len() {
        for i in 0..x.len() { if i & half == 0 { let (a, b) = (x[i], x[i + half]); x[i] = a + b; x[i + half] = a - b; } }
        half *= 2;
    }
}

#[test] fn turning_twice_changes_nothing() {
    let x: Vec<f64> = (0..HEAD).map(|i| ((i * 37) % 101) as f64 - 50.0).collect();
    let mut y = x.clone();
    turn(&mut y); turn(&mut y);
    assert!(x.iter().zip(&y).all(|(a, b)| a * HEAD as f64 == *b));
}
#[test] fn sizes() {
    let both = |kv| Form::of(kv).unwrap().both();
    assert_eq!((both(Kv::F16), both(Kv::Int8), both(Kv::K6v4), both(Kv::Q4)), (1024, 544, 352, 288));
    assert!(Form::of(Kv::Nvfp4).is_err());
}
