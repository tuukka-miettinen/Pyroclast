// Keys and values at 8.25 or 4.5 bits per element (--kv int8, --kv nvfp4, --kv q4_0): where the kernels of kernels/qwen4.cpp keep
// them, and their rounding once more in plain Rust, which the tests here, `kv-test` and `attn-test` hold the kernels against.
//
// This is the one place where Pyroclast gives up exactness, and only when asked to: an element is what the f16 KV would hold,
// rounded to one of 255 or 16 values times a scale that 64 (int8), 32 (Q4_0) or 16 (NVFP4) elements share. Decode and prompts
// read the same numbers, and the indexer's keys, which choose the blocks a token looks at, stay f16.
//   int8:  the scale d is an f16; an element is q d with q = -127 .. 127. The rule of Strata's int8 KV: d is the f16 nearest to
//          a 127th of the largest size, q the whole number nearest to the element in such scales (of two as near, the even
//          one). q d is exact in FP32 and no kernel rounds it. A byte per element, holding q + 128.
//   NVFP4: the scale is one byte (4 bits of exponent, 3 of mantissa, see nv.rs); an element is 0, 1, 2, 3, 4, 6, 8 or 12 times
//          half of it, with a sign. llama.cpp's and Ember's rule: the largest element of the 16 becomes 6 scales.
//   Q4_0:  the scale d is an f16; an element is (q - 8) d with q = 0 .. 15. llama.cpp's rule: the element of the largest size
//          becomes -8 d. d keeps 8 leading bits, so that every element is exactly an f16, which the matrix units need.
// 4 bits: eight elements lie in four bytes: byte j holds element j and, in its upper half, element j + 4.
//   A key, per head: 128 bytes of elements, then its scales (16 bytes).
//   The values of four positions, per head: [8 elements][byte j][position], then [scale][position].
// 8 bits: a key, per head: 256 bytes, then its 4 scales (8 bytes); the values: [element][position], then [scale][position].
use super::nv::{ue, VAL};
use crate::gguf::{f16_to_f32, f32_to_f16};
use crate::run::Kv;

/// Bytes of the elements of one head (256 elements) of a key, and of the head with its scales; of its values with three other
/// positions, four times that.
const fn elements(kv: Kv) -> usize { match kv { Kv::Int8 => 256, _ => 128 } }
pub const fn head(kv: Kv) -> usize { elements(kv) + match kv { Kv::Int8 => 8, _ => 16 } }
/// Bytes per position and attention layer: keys and values of two heads, the indexer's key of the position and a quarter of its block's.
pub const fn per_position(kv: Kv) -> usize { (match kv { Kv::F16 => 2048, _ => 4 * head(kv) }) + 256 + 64 }
const fn share(kv: Kv) -> usize { match kv { Kv::Int8 => 64, Kv::Nvfp4 => 16, _ => 32 } }

/// The code of the scale nearest to `s`.
fn to_ue(s: f32) -> u8 {
    if !(s > 0.0) { return 0; }
    if s >= 448.0 { return 0x7E; }
    if s < 0.015625 { return (s * 512.0).round_ties_even().clamp(1.0, 8.0) as u8; }
    let b = s.to_bits();
    let (mut e, mut m) = ((b >> 23) as i32 - 120, ((b & 0x7F_FFFF) as f32 * (1.0 / 1048576.0)).round_ties_even() as i32);
    if m == 8 { m = 0; e += 1; }
    let c = (e << 3 | m) as u32;
    if c >= 0x7F { 0x7E } else { c as u8 }
}
/// 16, 32 or 64 elements, as the f16 KV would hold them, to their 4 or 8 bits each; returns their scale as it is stored.
pub fn round(kv: Kv, x: &[f32], codes: &mut [u8]) -> u16 {
    match kv {
        Kv::Int8 => {
            // the largest size by its bits, as the kernel finds it
            let top = f32::from_bits(x.iter().map(|v| v.to_bits() & 0x7FFF_FFFF).max().unwrap());
            let h = f32_to_f16(top / 127.0);
            let d = f16_to_f32(h);
            for (q, &v) in codes.iter_mut().zip(x) { *q = (if d > 0.0 { ((v / d).round_ties_even() as i32).clamp(-127, 127) + 128 } else { 128 }) as u8; }
            h
        }
        Kv::Nvfp4 => {
            let c = to_ue(x.iter().fold(0f32, |a, v| a.max(v.abs())) / 6.0);
            let d = ue(c);
            for (q, &v) in codes.iter_mut().zip(x) {
                let r = if d > 0.0 { v.abs() / d } else { 0.0 };
                let m = [0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0].iter().filter(|&&t| r >= t).count() as u8;
                *q = if v < 0.0 && m > 0 { m | 8 } else { m };
            }
            c as u16
        }
        _ => {
            // of two elements as large, the negative one
            let top = x.iter().map(|v| v.to_bits() << 1 | v.to_bits() >> 31).max().unwrap();
            let d = f32::from_bits(top >> 1 | top << 31) * -0.125;
            let d = f32::from_bits(d.to_bits().wrapping_add(0x8000) & 0xFFFF_0000);
            let h = f32_to_f16(if d.abs() > 8160.0 { 8160f32.copysign(d) } else { d });
            let d = f16_to_f32(h);
            for (q, &v) in codes.iter_mut().zip(x) { *q = if d != 0.0 { ((v / d + 8.5) as i32).clamp(0, 15) as u8 } else { 8 }; }
            h
        }
    }
}
/// What an element reads as.
pub fn value(kv: Kv, scale: u16, code: u8) -> f32 {
    match kv {
        Kv::Int8 => (code as i32 - 128) as f32 * f16_to_f32(scale),
        Kv::Nvfp4 => VAL[code as usize] as f32 * ue(scale as u8),
        _ => (code as i32 - 8) as f32 * f16_to_f32(scale),
    }
}

fn codes(kv: Kv, x: &[f32], mut scale: impl FnMut(usize, u16)) -> [u8; 256] {
    let (n, mut c) = (share(kv), [0u8; 256]);
    for (b, part) in x.chunks(n).enumerate() { scale(b, round(kv, part, &mut c[b * n..(b + 1) * n])); }
    c
}
fn put_scale(kv: Kv, out: &mut [u8], i: usize, s: u16) { if kv == Kv::Nvfp4 { out[i] = s as u8; } else { out[i * 2..i * 2 + 2].copy_from_slice(&s.to_le_bytes()); } }
fn scale_at(kv: Kv, rec: &[u8], i: usize) -> u16 { if kv == Kv::Nvfp4 { rec[i] as u16 } else { u16::from_le_bytes([rec[i * 2], rec[i * 2 + 1]]) } }
/// Where the code of element `e` lies among a head's elements: its byte, and how far up in it.
fn place(kv: Kv, e: usize) -> (usize, usize) { if kv == Kv::Int8 { (e, 0) } else { (e / 8 * 4 + e % 4, e % 8 / 4 * 4) } }
/// One head of a key (256 elements) into its 144 or 264 bytes.
pub fn put_key(kv: Kv, x: &[f32], out: &mut [u8]) {
    let (el, sc) = out.split_at_mut(elements(kv));
    let c = codes(kv, x, |b, s| put_scale(kv, sc, b, s));
    el.fill(0);
    for e in 0..256 { let (j, up) = place(kv, e); el[j] |= c[e] << up; }
}
/// One head of the values of a position, the `p`th of its four, into the 576 or 1056 bytes of their group.
pub fn put_values(kv: Kv, x: &[f32], out: &mut [u8], p: usize) {
    let (el, sc) = out.split_at_mut(4 * elements(kv));
    let c = codes(kv, x, |b, s| put_scale(kv, sc, b * 4 + p, s));
    for j in 0..elements(kv) { el[j * 4 + p] = 0; }
    for e in 0..256 { let (j, up) = place(kv, e); el[j * 4 + p] |= c[e] << up; }
}
/// Element `e` of such a key, and of such values at position `p` of the four.
pub fn key(kv: Kv, rec: &[u8], e: usize) -> f32 {
    let ((j, up), mask) = (place(kv, e), if kv == Kv::Int8 { 255 } else { 15 });
    value(kv, scale_at(kv, &rec[elements(kv)..], e / share(kv)), rec[j] >> up & mask)
}
pub fn values(kv: Kv, rec: &[u8], e: usize, p: usize) -> f32 {
    let ((j, up), mask) = (place(kv, e), if kv == Kv::Int8 { 255 } else { 15 });
    value(kv, scale_at(kv, &rec[4 * elements(kv)..], e / share(kv) * 4 + p), rec[j * 4 + p] >> up & mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    const KINDS: [Kv; 3] = [Kv::Int8, Kv::Nvfp4, Kv::Q4];
    fn noise(seed: u64) -> impl FnMut() -> f32 {
        let mut s = seed;
        move || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / 16777216.0) * 2.0 - 1.0 }
    }
    /// 256 elements as an f16 KV holds them: of every size from next to nothing to more than attention ever has, some blocks all
    /// zero, some with one element far larger than the rest.
    fn sample(rnd: &mut impl FnMut() -> f32, i: usize) -> Vec<f32> {
        let size = [1.0f32, 1e-6, 3e-4, 0.02, 40.0, 3000.0, 60000.0][i % 7];
        (0..256).map(|e| {
            let v = rnd() * size * if i % 3 == 1 && e % 32 == 5 { 9.0 } else { 1.0 };
            f16_to_f32(f32_to_f16(if i % 5 == 4 && e / 32 == 3 { 0.0 } else { v.clamp(-65000.0, 65000.0) }))
        }).collect()
    }
    #[test]
    fn every_scale_has_its_code() {
        for c in 1..=0x7Eu8 { assert_eq!(to_ue(ue(c) * 2.0), c); }
        assert_eq!((to_ue(0.0), to_ue(-1.0), to_ue(1e9)), (0, 0, 0x7E));
        // between two scales: the nearer one
        for c in 1..0x7Eu8 {
            let (a, b) = (ue(c) * 2.0, ue(c + 1) * 2.0);
            assert_eq!(to_ue(a + (b - a) * 0.4), c);
            assert_eq!(to_ue(a + (b - a) * 0.6), c + 1);
        }
    }
    #[test]
    fn every_element_is_near_what_it_was() {
        let mut rnd = noise(0x9E37_79B9_7F4A_7C15);
        for kv in KINDS {
            let n = share(kv);
            let (mut sum, mut all) = (0f64, 0f64);
            for i in 0..700 {
                let x = sample(&mut rnd, i);
                for part in x.chunks(n) {
                    let mut c = [0u8; 64];
                    let s = round(kv, part, &mut c[..n]);
                    let top = part.iter().fold(0f32, |a, v| a.max(v.abs()));
                    for (&v, &q) in part.iter().zip(&c) {
                        let y = value(kv, s, q);
                        // 4 bits: exactly an f16, which the matrix units get; 8 bits: a whole number of scales, which they get
                        if kv == Kv::Int8 { assert!((1..=255).contains(&q) && y == (q as i32 - 128) as f32 * f16_to_f32(s)); }
                        else { assert_eq!(f16_to_f32(f32_to_f16(y)), y, "{kv:?}: {y} is no f16 (scale {s:#x}, code {q})"); }
                        // int8: half a step, or what the largest element is beyond 127 steps (the smallest scales are far apart);
                        // NVFP4: half the widest gap between two values (8 and 12 halves of a scale), or what the largest
                        // element is beyond 12; Q4_0: a whole step where the side without -8 ends (the scale may be 1/512 short)
                        let most = match kv {
                            Kv::Int8 => { let d = f16_to_f32(s); (0.5 * d).max(top - 127.0 * d) * 1.0001 }
                            Kv::Nvfp4 => { let d = ue(s as u8); (2.0 * d).max(top - 12.0 * d) * 1.0001 }
                            _ => top / 8.0 * 1.02 + 3e-7,
                        };
                        assert!((v - y).abs() <= most, "{kv:?}: {v} became {y}, the largest of its block is {top}");
                        // and the scale suits the largest element, wherever scales lie close enough (1/8 apart; all of f16 for int8)
                        if n == 16 && top > 0.1 && top < 2800.0 { let d = ue(s as u8) * 12.0; assert!(d > top / 1.07 && d < top * 1.07, "{top} has the scale {d}"); }
                        if kv == Kv::Int8 && top > 0.01 { let d = f16_to_f32(s) * 127.0; assert!((d / top - 1.0).abs() < 0.001, "{top} has the scale {d}"); }
                        if i % 21 == 0 { sum += ((v - y) as f64).powi(2); all += (v as f64).powi(2); }
                    }
                }
            }
            // numbers of one size, spread evenly: the error is about a tenth of the size, as 4 bits allow; with 8 bits, 5 thousandths
            let rel = (sum / all).sqrt();
            assert!(rel < match kv { Kv::Int8 => 0.007, Kv::Nvfp4 => 0.15, _ => 0.09 }, "{kv:?}: off by {rel:.4} of the size");
        }
    }
    #[test]
    fn keys_and_values_lie_where_the_kernels_look() {
        let mut rnd = noise(77);
        for kv in KINDS {
            let n = share(kv);
            let x: Vec<Vec<f32>> = (0..4).map(|i| sample(&mut rnd, i * 7)).collect();
            let want = |x: &[f32], e: usize| { let mut c = [0u8; 64]; let s = round(kv, &x[e / n * n..e / n * n + n], &mut c[..n]); value(kv, s, c[e % n]) };
            let (mut k, mut v) = (vec![0xA5u8; head(kv)], vec![0x5Au8; 4 * head(kv)]);
            put_key(kv, &x[0], &mut k);
            for e in 0..256 { assert_eq!(key(kv, &k, e), want(&x[0], e)); }
            // the four positions of a group one after the other, in any order: none disturbs another
            for p in [2, 0, 3, 1] { put_values(kv, &x[p], &mut v, p); }
            for p in 0..4 { for e in 0..256 { assert_eq!(values(kv, &v, e, p), want(&x[p], e), "{kv:?}: element {e} of position {p}"); } }
            put_values(kv, &x[0], &mut v, 3);
            for e in 0..256 { assert_eq!(values(kv, &v, e, 3), want(&x[0], e)); assert_eq!(values(kv, &v, e, 1), want(&x[1], e)); }
        }
    }
}
