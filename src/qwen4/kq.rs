// The "K" formats of 4-bit files (Q4_K, Q5_K, Q6_K) as the kernels want them, and the experts in them that are not in VRAM.
//
// The file has blocks of 256 weights. A weight is scale * q - low (Q4_K, Q5_K: one scale and one low per 32 weights) or
// scale * (q - 32) (Q6_K: one scale per 16), where scale and low are small whole numbers times one f16 each per 256 weights.
// Here the same numbers lie sorted by kind, nothing is rounded. A matrix of n weights, in blocks of 32:
//   low 4 bits of q, 16 bytes per block: byte j holds weight j and, in its upper half, weight j + 16
//   2 bytes per block: scale and low, or the two scales
//   4 bytes per 256 weights of a row, row by row: the two f16
//   the upper bits of q, 4 bytes per block and bit: weight i has bit 8 * (i % 4) + i % 16 / 4 + i / 16 * 4
// 3-bit files have two more formats. They lie the same way, with one scale per 32 weights and one f16 d per 256, again unrounded:
//   IQ3_S: a weight is d * scale * v, v one of -15, -13 .. 15. The file has groups of four v as 9 bits and four signs; here q = (v + 15) / 2.
//   IQ4_XS: a weight is d * scale * STEPS[q], the scale a number from -32 to 31.
// Files with mixed experts have two formats with one f16 per 32 weights. It takes the place of scale and low, the two f16 per 256 stay 0:
//   Q8_0: a weight is f16 * q, q a signed byte. Its upper 4 bits lie like the lower ones, 16 bytes per block.
//   Q4_0: a weight is f16 * (q - 8).
// Files of any common formats (any.rs) have three more:
//   Q3_K: a weight is scale * (q - 4), one scale per 16 as in Q6_K.
//   Q2_K: a weight is scale * q - low, a scale and a low per 16: 4 bits each, the lows in the upper halves of the two bytes per block.
//   Q5_0: a weight is f16 * (q - 16), its fifth bit as in Q5_K.
// Their words may be IQ4_NL: a weight is f16 * STEPS[q].
// Qwen3.8-Flash-Next has down in one of two formats with f16 per 32 weights, without anything per 256: its rows are no multiple of that.
//   Q5_1: a weight is scale * q + low, two f16. The lows of all blocks follow their scales, then the upper bits as in Q5_K.
//   Q8_0: as above, its upper bits right behind the scales.
// In such files the layers differ much (4 to 8 bits). So that one slot fits all, a slot has only the low bits and the scales. The upper bits
// lie apart, for each expert gate and up's, then down's, and all of them stay in VRAM for good; the processor has a copy.
use super::experts::{glu, pair_row, H, M, PIECES};
use super::{avx2, avx512};
use crate::cpu::wide;
use crate::gguf::{f16_to_f32, IQ3_S, IQ4_NL, IQ4_XS, Q2_0, Q2_K, Q3_K, Q4_0, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0};
use std::arch::x86_64::*;

/// Where the parts of a matrix of `n` weights begin (after the low bits, at 0), and its size.
pub const fn sc_at(n: usize) -> usize { n / 2 }
pub const fn sup_at(n: usize) -> usize { n / 2 + n / 16 }
pub const fn ext_at(n: usize) -> usize { n / 2 + n / 16 + n / 64 }
/// Bytes of the upper bits.
pub const fn upper(ty: u32, n: usize) -> usize { match ty { Q5_K | Q5_1 | Q5_0 => n / 8, Q6_K => n / 4, Q8_0 => n / 2, _ => 0 } }
pub const fn size(ty: u32, n: usize) -> usize { ext_at(n) + upper(ty, n) }
/// The same for Flash-Next's down: where the upper bits begin, and the size.
pub const fn tight_at(ty: u32, n: usize) -> usize { if ty == Q5_1 { n / 2 + n / 8 } else { n / 2 + n / 16 } }
pub const fn tight(ty: u32, n: usize) -> usize { tight_at(ty, n) + upper(ty, n) }

/// The kinds of experts: gate and up, down. The first four are those of UD-Q4_K_XL: gate and up 4 bits or (kind & 1) 5, down 5 bits or
/// (kind & 2) 6. The next three are those of UD-Q3_K_XL, then come those of files with mixed experts, and the last four are those of Flash-Next. Down comes first in a slot.
pub const KINDS: [(u32, u32); 17] = [(Q4_K, Q5_K), (Q5_K, Q5_K), (Q4_K, Q6_K), (Q5_K, Q6_K), (IQ3_S, Q4_K), (IQ4_XS, Q4_K), (Q4_K, Q4_K),
    (Q4_K, Q4_K), (Q4_K, Q6_K), (Q6_K, Q4_K), (Q6_K, Q6_K), (Q8_0, Q8_0), (Q4_0, Q4_0),
    (Q4_K, Q5_1), (Q5_K, Q5_1), (Q4_K, Q8_0), (Q5_K, Q8_0)];
const MIXED: usize = 7; // the first of them
pub const NEXT: usize = 13; // the first of Flash-Next's
const fn mixed(kind: usize) -> bool { kind >= MIXED && kind < NEXT }
/// The sorts of files, each with kernels of its own: 4 bits, 3 bits, mixed experts (the upper bits lie apart), Flash-Next, or anything
/// else in the common formats: see any.rs.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Sort { Four, Three, Mixed, Next, Any }
impl Sort {
    /// All but `Any`, whose experts are in any.rs.
    pub const ALL: &'static [Sort] = if super::sizes::NEXT { &[Sort::Next] } else { &[Sort::Four, Sort::Three, Sort::Mixed] };
    /// The kinds of experts such a file can have.
    pub const fn kinds(self) -> std::ops::Range<usize> { match self { Sort::Four => 0..4, Sort::Three => 4..MIXED, Sort::Mixed => MIXED..NEXT, Sort::Next => NEXT..KINDS.len(), Sort::Any => 0..0 } }
    pub const fn slot(self) -> usize { match self { Sort::Four => SLOT, Sort::Three => SLOT3, Sort::Mixed => used(MIXED), Sort::Next => used(KINDS.len() - 1), Sort::Any => 0 } }
    pub fn code(self) -> &'static [u8] { let g = crate::hip::gpu(); match self { Sort::Four => g.qwen4k(), Sort::Three => g.qwen4k3(), Sort::Mixed => g.qwen4km(), Sort::Next => g.qwen4f(), Sort::Any => g.qwen4a() } }
    pub fn find(self, up: u32, down: u32) -> Option<usize> { self.kinds().find(|&k| KINDS[k] == (up, down)) }
    /// What the kernels call a kind.
    pub const fn number(self, kind: usize) -> i32 { (if let Sort::Next = self { kind - NEXT } else { kind }) as i32 }
}
/// Microseconds a thread pool needs for one expert from RAM, and for one token of one expert.
pub const COST: (f64, f64) = super::sizes::KQ_COST;
/// What `time_cpu` finds on the same PC: microseconds per expert with 1 token and with 32. PYROCLAST_PACE=1 prints them.
pub const TIMED: (f64, f64) = super::sizes::KQ_TIMED;
pub const N1: usize = 2 * M * H;
pub const N2: usize = H * M;
/// Where gate and up begin.
pub const fn up_at(kind: usize) -> usize { if kind >= NEXT { tight(KINDS[kind].1, N2) } else if mixed(kind) { ext_at(N2) } else { size(KINDS[kind].1, N2) } }
/// Bytes of an expert; a slot has room for the largest kind in its file.
pub const fn used(kind: usize) -> usize { up_at(kind) + if mixed(kind) { ext_at(N1) } else { size(KINDS[kind].0, N1) } }
/// Bytes of an expert that lie apart: gate and up's upper bits, then down's.
pub const fn apart(kind: usize) -> usize { if mixed(kind) { upper(KINDS[kind].0, N1) + upper(KINDS[kind].1, N2) } else { 0 } }
pub const SLOT: usize = used(3);
pub const SLOT3: usize = used(4);

/// The numbers of IQ4_XS and of IQ4_NL.
pub const STEPS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
/// The same + 128, as the kernels look them up.
/// The numbers 0 to 15 or, for IQ4_XS, NL, as floats: 4 bits are looked up at once.
pub static FOUR: [[f32; 16]; 2] = { let (mut t, mut i) = ([[0.0; 16]; 2], 0); while i < 16 { t[0][i] = i as f32; t[1][i] = (STEPS[i] as i32 + 128) as f32; i += 1; } t };
pub static NL: [u8; 16] = { let (mut t, mut i) = ([0; 16], 0); while i < 16 { t[i] = (STEPS[i] as i32 + 128) as u8; i += 1; } t };
/// The groups of four that IQ3_S can have, (|v| - 1) / 2 in 3 bits each. From ggml (iq3s_grid), MIT License, Copyright (c) 2023-2026 The ggml authors.
#[rustfmt::skip]
const FOURS: [u16; 512] = [
    0, 1, 2, 5, 7, 8, 9, 10, 12, 14, 16, 17, 21, 27, 32, 34, 37, 39, 41, 43, 48, 50, 57, 60, 63, 64, 65, 66, 68, 72, 73, 77,
    80, 83, 87, 89, 93, 100, 113, 117, 122, 128, 129, 133, 135, 136, 139, 142, 145, 149, 152, 156, 162, 165, 167, 169, 171, 184, 187, 195, 201, 205, 208, 210,
    217, 219, 222, 228, 232, 234, 247, 249, 253, 256, 267, 271, 273, 276, 282, 288, 291, 297, 312, 322, 324, 336, 338, 342, 347, 353, 357, 359, 374, 379, 390, 393,
    395, 409, 426, 441, 448, 450, 452, 464, 466, 470, 475, 488, 492, 512, 513, 514, 516, 520, 521, 523, 525, 527, 528, 530, 537, 540, 542, 556, 558, 561, 570, 576,
    577, 579, 582, 584, 588, 593, 600, 603, 609, 616, 618, 632, 638, 640, 650, 653, 655, 656, 660, 666, 672, 675, 685, 688, 698, 705, 708, 711, 712, 715, 721, 727,
    728, 732, 737, 754, 760, 771, 773, 778, 780, 793, 795, 802, 806, 808, 812, 833, 840, 843, 849, 856, 858, 873, 912, 916, 919, 932, 934, 961, 963, 968, 970, 977,
    989, 993, 1010, 1016, 1024, 1025, 1027, 1029, 1031, 1032, 1034, 1036, 1038, 1041, 1043, 1047, 1048, 1050, 1057, 1059, 1061, 1064, 1066, 1079, 1080, 1083, 1085, 1088, 1090, 1096, 1099, 1103,
    1106, 1109, 1113, 1116, 1122, 1129, 1153, 1156, 1159, 1169, 1171, 1176, 1183, 1185, 1195, 1199, 1209, 1212, 1216, 1218, 1221, 1225, 1234, 1236, 1241, 1243, 1250, 1256, 1270, 1281, 1287, 1296,
    1299, 1306, 1309, 1313, 1338, 1341, 1348, 1353, 1362, 1375, 1376, 1387, 1400, 1408, 1410, 1415, 1425, 1453, 1457, 1477, 1481, 1494, 1496, 1507, 1512, 1538, 1545, 1547, 1549, 1551, 1554, 1561,
    1563, 1565, 1570, 1572, 1575, 1577, 1587, 1593, 1601, 1603, 1605, 1612, 1617, 1619, 1632, 1648, 1658, 1662, 1664, 1674, 1680, 1690, 1692, 1704, 1729, 1736, 1740, 1745, 1747, 1751, 1752, 1761,
    1763, 1767, 1773, 1787, 1795, 1801, 1806, 1810, 1817, 1834, 1840, 1844, 1857, 1864, 1866, 1877, 1882, 1892, 1902, 1915, 1934, 1953, 1985, 1987, 2000, 2002, 2013, 2048, 2052, 2058, 2064, 2068,
    2071, 2074, 2081, 2088, 2104, 2114, 2119, 2121, 2123, 2130, 2136, 2141, 2147, 2153, 2157, 2177, 2179, 2184, 2189, 2193, 2203, 2208, 2223, 2226, 2232, 2244, 2249, 2251, 2256, 2258, 2265, 2269,
    2304, 2306, 2324, 2335, 2336, 2361, 2373, 2375, 2385, 2418, 2443, 2460, 2480, 2504, 2509, 2520, 2531, 2537, 2562, 2568, 2572, 2578, 2592, 2596, 2599, 2602, 2614, 2620, 2625, 2627, 2629, 2634,
    2641, 2650, 2682, 2688, 2697, 2707, 2712, 2718, 2731, 2754, 2759, 2760, 2775, 2788, 2793, 2805, 2811, 2817, 2820, 2832, 2842, 2854, 2890, 2902, 2921, 2923, 2978, 3010, 3012, 3026, 3081, 3083,
    3085, 3097, 3099, 3120, 3136, 3152, 3159, 3188, 3210, 3228, 3234, 3245, 3250, 3256, 3264, 3276, 3281, 3296, 3349, 3363, 3378, 3392, 3395, 3420, 3440, 3461, 3488, 3529, 3531, 3584, 3588, 3591,
    3600, 3602, 3614, 3616, 3628, 3634, 3650, 3657, 3668, 3683, 3685, 3713, 3716, 3720, 3726, 3729, 3736, 3753, 3778, 3802, 3805, 3819, 3841, 3845, 3851, 3856, 3880, 3922, 3938, 3970, 3993, 4032,
];

/// 256 weights as the file has them: q, {scale, low} of every 32 (or the 16 scales), the two f16; Q5_1: what is added, an f16 per 32.
pub struct Block { pub q: [u8; 256], pub sc: [[u8; 2]; 8], pub sup: [u8; 4], pub low: [[u8; 2]; 8] }
pub fn bytes(ty: u32) -> usize { match ty { Q2_0 => 72, Q2_K => 84, Q3_K => 110, Q5_0 => 176, Q8_0 => 272, Q4_0 | IQ4_NL => 144, Q5_1 => 192, IQ3_S => 110, IQ4_XS => 136, Q4_K => 144, Q5_K => 176, Q6_K => 210, _ => unreachable!() } }
pub fn read(ty: u32, b: &[u8]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    if ty == Q5_1 {
        for (c, x) in b.chunks_exact(24).enumerate() {
            (r.sc[c], r.low[c]) = ([x[0], x[1]], [x[2], x[3]]);
            let high = u32::from_le_bytes([x[4], x[5], x[6], x[7]]);
            for i in 0..32 { r.q[c * 32 + i] = x[8 + i % 16] >> (i / 16 * 4) & 15 | ((high >> i & 1) as u8) << 4; }
        }
        return r;
    }
    if ty == Q5_0 {
        for (c, x) in b.chunks_exact(22).enumerate() {
            r.sc[c] = [x[0], x[1]];
            let high = u32::from_le_bytes([x[2], x[3], x[4], x[5]]);
            for i in 0..32 { r.q[c * 32 + i] = x[6 + i % 16] >> (i / 16 * 4) & 15 | ((high >> i & 1) as u8) << 4; }
        }
        return r;
    }
    if ty == Q2_0 { // 64 weights: an f16, then 2 bits each, 0 to 3 for -1 to 2. As Q4_0, whose 4 bits less 8 are the same numbers
        for (c, x) in b.chunks_exact(18).enumerate() {
            for h in 0..2 { r.sc[c * 2 + h] = [x[0], x[1]]; }
            for i in 0..64 { r.q[c * 64 + i] = (x[2 + i / 4] >> (i % 4 * 2) & 3) + 7; }
        }
        return r;
    }
    if ty == Q2_K || ty == Q3_K { // 64 bytes with 2 bits of each weight; Q3_K has 32 with the third before them
        let low = if ty == Q3_K { 32 } else { 16 };
        for i in 0..256 {
            let l = i % 128;
            r.q[i] = b[low + i / 128 * 32 + l % 32] >> (l / 32 * 2) & 3;
            if ty == Q3_K { r.q[i] |= (b[i % 32] >> (i / 32) & 1) << 2; }
        }
        for j in 0..16 { // Q3_K: scales of 6 bits, less 32: their lower 4, then the upper 2
            r.sc[j / 2][j % 2] = if ty == Q2_K { b[j] } else { ((b[96 + j % 8] >> (j / 8 * 4) & 15 | (b[104 + j % 4] >> (j / 4 * 2) & 3) << 4) as i8 - 32) as u8 };
        }
        if ty == Q2_K { r.sup.copy_from_slice(&b[80..84]); } else { r.sup[..2].copy_from_slice(&b[108..110]); }
        return r;
    }
    if ty == Q8_0 || ty == Q4_0 || ty == IQ4_NL { // per 32 weights: an f16, then a byte each, or 16 bytes with weight j and j + 16
        for (c, x) in b.chunks_exact(bytes(ty) / 8).enumerate() {
            r.sc[c] = [x[0], x[1]];
            for i in 0..32 { r.q[c * 32 + i] = if ty == Q8_0 { x[2 + i] } else { x[2 + i % 16] >> (i / 16 * 4) & 15 }; }
        }
        return r;
    }
    if ty == Q6_K {
        for i in 0..256 {
            let (part, l) = (i / 128, i % 128);
            let low = b[part * 64 + l % 64] >> (l / 64 * 4) & 15;
            r.q[i] = low | (b[128 + part * 32 + l % 32] >> (l / 32 * 2) & 3) << 4;
        }
        for i in 0..16 { r.sc[i / 2][i % 2] = b[192 + i]; }
        r.sup[..2].copy_from_slice(&b[208..210]);
        return r;
    }
    if ty == IQ3_S { // d, 64 bytes of numbers of groups, 8 with their ninth bits, 32 of signs, 4 of scales
        r.sup[..2].copy_from_slice(&b[..2]);
        for c in 0..8 { r.sc[c] = [(b[106 + c / 2] >> (c % 2 * 4) & 15) * 2 + 1, 0]; }
        for i in 0..256 {
            let four = FOURS[b[2 + i / 4] as usize | (b[66 + i / 32] as usize >> (i % 32 / 4) & 1) << 8];
            let v = (four >> (i % 4 * 3) & 7) as u8;
            r.q[i] = if b[74 + i / 8] >> (i % 8) & 1 != 0 { 7 - v } else { 8 + v };
        }
        return r;
    }
    if ty == IQ4_XS { // d, the upper 2 bits of 8 scales, their lower 4, then 4 bits per weight
        r.sup[..2].copy_from_slice(&b[..2]);
        let high = u16::from_le_bytes([b[2], b[3]]);
        for c in 0..8 { r.sc[c] = [((b[4 + c / 2] >> (c % 2 * 4) & 15) as i8 + (high >> (2 * c) & 3) as i8 * 16 - 32) as u8, 0]; }
        for i in 0..256 { r.q[i] = b[8 + i / 32 * 16 + i % 16] >> (i % 32 / 16 * 4) & 15; }
        return r;
    }
    // the two f16, then 12 bytes with 8 scales and 8 lows of 6 bits
    r.sup.copy_from_slice(&b[..4]);
    let s = &b[4..16];
    for j in 0..4 {
        r.sc[j] = [s[j] & 63, s[j + 4] & 63];
        r.sc[j + 4] = [s[j + 8] & 15 | s[j] >> 6 << 4, s[j + 8] >> 4 | s[j + 4] >> 6 << 4];
    }
    let low = if ty == Q5_K { 48 } else { 16 };
    for i in 0..256 {
        let (part, l) = (i / 64, i % 64);
        r.q[i] = b[low + part * 32 + l % 32] >> (l / 32 * 4) & 15;
        if ty == Q5_K { r.q[i] |= (b[16 + l % 32] >> (part * 2 + l / 32) & 1) << 4; }
    }
    r
}
/// The weights of a block of the file.
pub fn values(ty: u32, b: &[u8]) -> Vec<f32> {
    let k = read(ty, b);
    let half = |i: usize| f16_to_f32(u16::from_le_bytes([k.sup[i], k.sup[i + 1]]));
    let (d, l) = (half(0), if matches!(ty, Q4_K | Q5_K | Q2_K) { half(2) } else { 0.0 });
    if ty == Q5_1 { return (0..256).map(|i| f16_to_f32(u16::from_le_bytes(k.sc[i / 32])) * k.q[i] as f32 + f16_to_f32(u16::from_le_bytes(k.low[i / 32]))).collect(); }
    if matches!(ty, Q8_0 | Q4_0 | Q2_0) { return (0..256).map(|i| f16_to_f32(u16::from_le_bytes(k.sc[i / 32])) * if ty == Q8_0 { k.q[i] as i8 as f32 } else { k.q[i] as f32 - 8.0 }).collect(); }
    if ty == Q5_0 || ty == IQ4_NL { return (0..256).map(|i| f16_to_f32(u16::from_le_bytes(k.sc[i / 32])) * if ty == Q5_0 { k.q[i] as f32 - 16.0 } else { STEPS[k.q[i] as usize] as f32 }).collect(); }
    if ty == Q3_K { return (0..256).map(|i| d * k.sc[i / 32][i / 16 % 2] as i8 as f32 * (k.q[i] as f32 - 4.0)).collect(); }
    if ty == Q2_K { return (0..256).map(|i| { let s = k.sc[i / 32][i / 16 % 2]; d * (s & 15) as f32 * k.q[i] as f32 - l * (s >> 4) as f32 }).collect(); }
    if ty == IQ3_S { return (0..256).map(|i| d * k.sc[i / 32][0] as f32 * (k.q[i] as f32 * 2.0 - 15.0)).collect(); }
    if ty == IQ4_XS { return (0..256).map(|i| d * k.sc[i / 32][0] as i8 as f32 * STEPS[k.q[i] as usize] as f32).collect(); }
    (0..256).map(|i| if ty == Q6_K { d * k.sc[i / 32][i / 16 % 2] as i8 as f32 * (k.q[i] as f32 - 32.0) } else { d * k.sc[i / 32][0] as f32 * k.q[i] as f32 - l * k.sc[i / 32][1] as f32 }).collect()
}
/// 256 weights rounded to Q4_K, Q5_K or Q5_1. Only for the draft head, whose guesses are all checked.
pub fn round(ty: u32, w: &[f32; 256]) -> Block {
    let mut r = Block { q: [0; 256], sc: [[0; 2]; 8], sup: [0; 4], low: [[0; 2]; 8] };
    let top = if ty == Q4_K { 15.0f32 } else { 31.0 };
    // scale and what is added of every 32: from the smallest and the largest, then twice the best for the numbers they give
    let mut fit = [(0f32, 0f32); 8];
    for (f, x) in fit.iter_mut().zip(w.chunks_exact(32)) {
        let (lo, hi) = x.iter().fold((f32::MAX, f32::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let lo = if ty == Q5_1 { lo } else { lo.min(0.0) };
        if hi <= lo { *f = (0.0, lo); continue; }
        let off = |s: f32, l: f32| { let up = 1.0 / s; x.iter().map(|&v| { let q = ((v - l) * up).round_ties_even().clamp(0.0, top); let d = q * s + l - v; d * d }).sum::<f32>() };
        let mut best = ((hi - lo) / top, lo);
        let mut e = off(best.0, best.1);
        for _ in 0..2 {
            let up = 1.0 / best.0;
            let (mut a, mut b, mut c, mut d) = (0f32, 0f32, 0f32, 0f32); // sums of q, q q, v, q v
            for &v in x { let q = ((v - best.1) * up).round_ties_even().clamp(0.0, top); a += q; b += q * q; c += v; d += q * v; }
            let det = 32.0 * b - a * a;
            if det <= 0.0 { break; }
            let s = (32.0 * d - a * c) / det;
            let mut t = ((c - s * a) / 32.0, s);
            if ty != Q5_1 && t.0 > 0.0 { t = (0.0, d / b); }
            if t.1 <= 0.0 { break; }
            let e2 = off(t.1, t.0);
            if e2 >= e { break; }
            (best, e) = ((t.1, t.0), e2);
        }
        *f = best;
    }
    let mut have = fit;
    if ty == Q5_1 {
        for (c, f) in fit.iter().enumerate() {
            let (s, l) = (crate::gguf::f32_to_f16(f.0), crate::gguf::f32_to_f16(f.1));
            (r.sc[c], r.low[c]) = (s.to_le_bytes(), l.to_le_bytes());
            have[c] = (f16_to_f32(s), f16_to_f32(l));
        }
    } else {
        let (ds, dl) = fit.iter().fold((0f32, 0f32), |(a, b), f| (a.max(f.0), b.max(0.0 - f.1)));
        let (hs, hl) = (crate::gguf::f32_to_f16(ds / 63.0), crate::gguf::f32_to_f16(dl / 63.0));
        r.sup[..2].copy_from_slice(&hs.to_le_bytes());
        r.sup[2..].copy_from_slice(&hl.to_le_bytes());
        let (ds, dl) = (f16_to_f32(hs), f16_to_f32(hl));
        let six = |x: f32, d: f32| if d > 0.0 { (x / d).round().clamp(0.0, 63.0) as u8 } else { 0 };
        for (c, f) in fit.iter().enumerate() { r.sc[c] = [six(f.0, ds), six(-f.1, dl)]; have[c] = (ds * r.sc[c][0] as f32, -dl * r.sc[c][1] as f32); }
    }
    for (c, (s, l)) in have.into_iter().enumerate() {
        let up = if s > 0.0 { 1.0 / s } else { 0.0 };
        for i in c * 32..c * 32 + 32 { r.q[i] = ((w[i] - l) * up).round_ties_even().clamp(0.0, top) as u8; }
    }
    r
}
/// Puts block `c` / 8 of matrix row `q` in its place. `at(c)`: the number of the row's block of 32 weights `c`.
/// Low bits, scales, f16 pairs and upper bits may lie in different memory: `to` has the four beginnings.
pub unsafe fn store(ty: u32, b: &Block, to: [*mut u8; 4], sup: usize, at: impl Fn(usize) -> usize) {
    if ty != Q5_1 && !to[2].is_null() { std::ptr::copy_nonoverlapping(b.sup.as_ptr(), to[2].add(sup * 4), 4); }
    for c in 0..8 {
        let (w, k) = (&b.q[c * 32..c * 32 + 32], at(c));
        for j in 0..16 { *to[0].add(k * 16 + j) = w[j] & 15 | w[j + 16] << 4; }
        std::ptr::copy_nonoverlapping(b.sc[c].as_ptr(), to[1].add(k * 2), 2);
        if ty == Q5_1 { std::ptr::copy_nonoverlapping(b.low[c].as_ptr(), to[2].add(k * 2), 2); }
        let upper = |bit: u32| (0..32).fold(0u32, |a, i| a | (w[i] as u32 >> bit & 1) << (8 * (i % 4) + i % 16 / 4 + i / 16 * 4)).to_le_bytes();
        match ty {
            Q8_0 => for j in 0..16 { *to[3].add(k * 16 + j) = w[j] >> 4 | w[j + 16] & 0xF0; },
            Q5_K | Q5_1 | Q5_0 => std::ptr::copy_nonoverlapping(upper(4).as_ptr(), to[3].add(k * 4), 4),
            Q6_K => { std::ptr::copy_nonoverlapping(upper(4).as_ptr(), to[3].add(k * 8), 4); std::ptr::copy_nonoverlapping(upper(5).as_ptr(), to[3].add(k * 8 + 4), 4); }
            _ => {}
        }
    }
}
pub fn parts(m: *mut u8, n: usize) -> [*mut u8; 4] { unsafe { [m, m.add(sc_at(n)), m.add(sup_at(n)), m.add(ext_at(n))] } }
/// The same for an expert of `kind` at `e`: of gate and up, or of down. `more`: what lies apart of it, if anything does.
pub fn parts_of(e: *mut u8, more: *mut u8, kind: usize, down: bool) -> [*mut u8; 4] {
    let (m, n) = if down { (e, N2) } else { (unsafe { e.add(up_at(kind)) }, N1) };
    let mut to = parts(m, n);
    if mixed(kind) { to[3] = more.wrapping_add(if down { upper(KINDS[kind].0, N1) } else { 0 }); }
    if kind >= NEXT && down { to[3] = unsafe { m.add(tight_at(KINDS[kind].1, n)) }; if KINDS[kind].1 == Q8_0 { to[2] = std::ptr::null_mut(); } }
    to
}
/// Where the 32 weights from weight `i` of an expert's matrix on go: which = 0 gate, 1 up, 2 down.
#[inline] pub fn seat(which: usize, i: usize) -> usize {
    let k = if which < 2 { H } else { M };
    super::experts::place(if which < 2 { pair_row(which, i / k) } else { i / k }, i % k / 32, k / 32)
}
/// The number of the two f16 per 256 weights that weight `i` belongs to. Formats that have none may have rows of any length.
#[inline] pub fn pair(which: usize, i: usize) -> usize {
    let k = if which < 2 { H } else { M };
    if k % 256 == 0 { (if which < 2 { pair_row(which, i / k) } else { i / k }) * (k / 256) + i % k / 256 } else { 0 }
}

// ---------------------------------------------------------------- experts that are not in VRAM, FP32 sums
/// One expert's memory and which of KINDS it is.
#[derive(Clone, Copy)]
pub struct Matrix<const TY: u32> { pub m: *const u8, pub n: usize, /// the upper bits
    pub ext: *const u32 }

/// Whether the first and the second 16 weights of a block have scales of their own.
pub const fn by16(ty: u32) -> bool { matches!(ty, Q6_K | Q3_K | Q2_K) }
/// Per 32 weights: what the first and the second 16 are multiplied by, and what is taken off after that.
pub struct Scales { pub a: [f32; 64], pub b: [f32; 64], pub la: [f32; 64], pub lb: [f32; 64] }
impl Scales { pub fn new() -> Scales { Scales { a: [0.0; 64], b: [0.0; 64], la: [0.0; 64], lb: [0.0; 64] } } }
impl<const TY: u32> Matrix<TY> {
    /// For `rows` rows from `q` on, two blocks each from block `at` on, which begin at block `c` of their rows.
    #[inline(always)]
    pub unsafe fn scales(&self, q: usize, c: usize, kb: usize, at: usize, rows: usize, s: &mut Scales) {
        let sc = self.m.add(sc_at(self.n) + at * 2);
        let sup = self.m.add(sup_at(self.n));
        if TY == Q5_1 { // the f16 that is added lies like the scale
            for i in 0..rows * 2 {
                s.a[i] = f16_to_f32((sc as *const u16).add(i).read_unaligned());
                s.la[i] = -f16_to_f32((sup as *const u16).add(at + i).read_unaligned());
                (s.b[i], s.lb[i]) = (s.a[i], s.la[i]);
            }
            return;
        }
        for r in 0..rows {
            let p = sup.add(((q + r) * (kb / 8) + c / 8) * 4) as *const u16;
            let (d, l) = (f16_to_f32(p.read_unaligned()), f16_to_f32(p.add(1).read_unaligned()));
            for i in [r * 2, r * 2 + 1] {
                let (x, y) = (*sc.add(i * 2), *sc.add(i * 2 + 1));
                if TY == Q8_0 || TY == Q4_0 || TY == Q5_0 { s.a[i] = f16_to_f32(u16::from_le_bytes([x, y])); s.b[i] = s.a[i]; s.la[i] = if TY == Q4_0 { s.a[i] * 8.0 } else if TY == Q5_0 { s.a[i] * 16.0 } else { 0.0 }; s.lb[i] = s.la[i]; }
                else if TY == Q3_K { (s.a[i], s.b[i]) = (d * x as i8 as f32, d * y as i8 as f32); (s.la[i], s.lb[i]) = (s.a[i] * 4.0, s.b[i] * 4.0); }
                else if TY == Q2_K { (s.a[i], s.b[i]) = (d * (x & 15) as f32, d * (y & 15) as f32); (s.la[i], s.lb[i]) = (l * (x >> 4) as f32, l * (y >> 4) as f32); }
                else if TY == Q6_K { (s.a[i], s.b[i]) = (d * x as i8 as f32, d * y as i8 as f32); (s.la[i], s.lb[i]) = (s.a[i] * 32.0, s.b[i] * 32.0); }
                // a weight is a * q - la; IQ4_XS: with q = STEPS + 128, see k_block
                else { (s.a[i], s.la[i]) = match TY { IQ3_S => (d * (2 * x as i32) as f32, d * (15 * x as i32) as f32), IQ4_XS => (d * x as i8 as f32, d * (128 * x as i8 as i32) as f32), _ => (d * x as f32, l * y as f32) }; s.b[i] = s.a[i]; s.lb[i] = s.la[i]; }
            }
        }
    }
}
/// `Matrix::scales`, the same numbers eight at a time: they took 40% of the time of `rows32`.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn scales_of<const TY: u32>(m: &Matrix<TY>, q: usize, c: usize, kb: usize, at: usize, rows: usize, s: &mut Scales) {
    if TY == Q5_1 { return m.scales(q, c, kb, at, rows, s); }
    let sc = m.m.add(sc_at(m.n) + at * 2);
    let sup = m.m.add(sup_at(m.n));
    let one = |v: f32| _mm256_set1_ps(v);
    let whole = |v: __m256i| _mm256_cvtepi32_ps(v);
    for r in (0..rows).step_by(4) {
        let v = _mm_loadu_si128(sc.add(r * 4) as _);
        let (a, b, la, lb);
        if TY == Q8_0 || TY == Q4_0 || TY == Q5_0 {
            a = _mm256_cvtph_ps(v);
            la = match TY { Q4_0 => _mm256_mul_ps(a, one(8.0)), Q5_0 => _mm256_mul_ps(a, one(16.0)), _ => _mm256_setzero_ps() };
            (b, lb) = (a, la);
        } else {
            let two = |i: usize| (sup.add(((q + r + i) * (kb / 8) + c / 8) * 4) as *const i32).read_unaligned();
            let p = _mm_setr_epi32(two(0), two(1), two(2), two(3)); // d, l of four rows
            let p = _mm_shuffle_epi8(p, _mm_setr_epi8(0, 1, 0, 1, 4, 5, 4, 5, 8, 9, 8, 9, 12, 13, 12, 13));
            let d = _mm256_cvtph_ps(p);
            let l = || { let p = _mm_setr_epi32(two(0), two(1), two(2), two(3)); _mm256_cvtph_ps(_mm_shuffle_epi8(p, _mm_setr_epi8(2, 3, 2, 3, 6, 7, 6, 7, 10, 11, 10, 11, 14, 15, 14, 15))) };
            let w = _mm256_cvtepu16_epi32(v); // x | y << 8
            let (x, y) = (_mm256_and_si256(w, _mm256_set1_epi32(255)), _mm256_srli_epi32::<8>(w));
            let signed = |v: __m256i| _mm256_srai_epi32::<24>(_mm256_slli_epi32::<24>(v));
            match TY {
                Q3_K | Q6_K => {
                    (a, b) = (_mm256_mul_ps(d, whole(signed(x))), _mm256_mul_ps(d, whole(signed(y))));
                    let less = one(if TY == Q3_K { 4.0 } else { 32.0 });
                    (la, lb) = (_mm256_mul_ps(a, less), _mm256_mul_ps(b, less));
                }
                Q2_K => {
                    let (l, f) = (l(), _mm256_set1_epi32(15));
                    (a, b) = (_mm256_mul_ps(d, whole(_mm256_and_si256(x, f))), _mm256_mul_ps(d, whole(_mm256_and_si256(y, f))));
                    (la, lb) = (_mm256_mul_ps(l, whole(_mm256_srli_epi32::<4>(x))), _mm256_mul_ps(l, whole(_mm256_srli_epi32::<4>(y))));
                }
                IQ3_S => { a = _mm256_mul_ps(d, whole(_mm256_slli_epi32::<1>(x))); la = _mm256_mul_ps(d, whole(_mm256_mullo_epi32(x, _mm256_set1_epi32(15)))); (b, lb) = (a, la); }
                IQ4_XS => { let x = signed(x); a = _mm256_mul_ps(d, whole(x)); la = _mm256_mul_ps(d, whole(_mm256_slli_epi32::<7>(x))); (b, lb) = (a, la); }
                _ => { a = _mm256_mul_ps(d, whole(x)); la = _mm256_mul_ps(l(), whole(y)); (b, lb) = (a, la); }
            }
        }
        for (to, v) in [(&mut s.a, a), (&mut s.b, b), (&mut s.la, la), (&mut s.lb, lb)] { _mm256_storeu_ps(to.as_mut_ptr().add(r * 2), v); }
    }
}
/// What is taken off 32 rows for two blocks, `t` the sums of their inputs over every 16 columns.
#[inline]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn less<const TY: u32>(s: &Scales, t: &[f32], off: &mut [f32; 32]) {
    let one = |v: f32| _mm256_set1_ps(v);
    let mul = |a: __m256, b: __m256| _mm256_mul_ps(a, b);
    let add = |a: __m256, b: __m256| _mm256_add_ps(a, b);
    for r in (0..32).step_by(8) {
        // the first and the second blocks of eight rows; their order in both is 0 1 4 5 2 3 6 7
        let two = |v: &[f32; 64]| { let (a, b) = (_mm256_loadu_ps(v.as_ptr().add(r * 2)), _mm256_loadu_ps(v.as_ptr().add(r * 2 + 8))); (_mm256_shuffle_ps::<0x88>(a, b), _mm256_shuffle_ps::<0xDD>(a, b)) };
        let (i, j) = two(&s.la);
        let v = if by16(TY) { let (k, l) = two(&s.lb); add(add(add(mul(i, one(t[0])), mul(k, one(t[1]))), mul(j, one(t[2]))), mul(l, one(t[3]))) } else { add(mul(i, one(t[0] + t[1])), mul(j, one(t[2] + t[3]))) };
        let v = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(v)));
        _mm256_storeu_ps(off.as_mut_ptr().add(r), add(_mm256_loadu_ps(off.as_ptr().add(r)), v));
    }
}
/// 32 rows from row `q` on, times x. `sums`: the sums of x over every 16 columns.
pub unsafe fn rows32<const TY: u32, const KB: usize>(m: Matrix<TY>, q: usize, x: *const f32, sums: &[f32], out: &mut [f32; 32]) { if wide() { avx512::k_rows32::<TY, KB>(m, q, x, sums, out) } else { avx2::k_rows32::<TY, KB>(m, q, x, sums, out) } }
/// Y[t][r] = W[r] . X[t] for up to 32 tokens.
pub unsafe fn gemm<const TY: u32, const KB: usize>(m: Matrix<TY>, x: &[*const f32], rows: usize, y: &[*mut f32]) { if wide() { avx512::k_gemm::<TY, KB>(m, x, rows, y) } else { avx2::k_gemm::<TY, KB>(m, x, rows, y) } }
/// The sums of x over every 16 columns.
pub unsafe fn sums<const N: usize>(x: *const f32) -> [f32; N] { let mut s = [0.0; N]; if wide() { avx512::sums(x, &mut s) } else { avx2::sums(x, &mut s) }; s }
/// `more`: what lies apart, if anything does.
unsafe fn up<const TY: u32>(e: *const u8, more: *const u8, kind: usize) -> Matrix<TY> { let m = e.add(up_at(kind)); Matrix { m, n: N1, ext: if mixed(kind) { more } else { m.add(ext_at(N1)) } as _ } }
unsafe fn down<const TY: u32>(e: *const u8, more: *const u8, kind: usize) -> Matrix<TY> { Matrix { m: e, n: N2, ext: if mixed(kind) { more.wrapping_add(upper(KINDS[kind].0, N1)) } else if kind >= NEXT { e.add(tight_at(TY, N2)) } else { e.add(ext_at(N2)) } as _ } }
/// `$f` with a matrix of the first kind of `kind` (gate and up), or of the second (down).
macro_rules! first { ($f:ident, $e:expr, $m:expr, $kind:expr, $($a:expr),*) => { match KINDS[$kind].0 {
    Q4_K => $f::<Q4_K, { H / 32 }>(up($e, $m, $kind), $($a),*), Q5_K => $f::<Q5_K, { H / 32 }>(up($e, $m, $kind), $($a),*), IQ3_S => $f::<IQ3_S, { H / 32 }>(up($e, $m, $kind), $($a),*), IQ4_XS => $f::<IQ4_XS, { H / 32 }>(up($e, $m, $kind), $($a),*),
    Q6_K => $f::<Q6_K, { H / 32 }>(up($e, $m, $kind), $($a),*), Q8_0 => $f::<Q8_0, { H / 32 }>(up($e, $m, $kind), $($a),*), _ => $f::<Q4_0, { H / 32 }>(up($e, $m, $kind), $($a),*),
} } }
macro_rules! second { ($f:ident, $e:expr, $m:expr, $kind:expr, $($a:expr),*) => { match KINDS[$kind].1 {
    Q4_K => $f::<Q4_K, { M / 32 }>(down($e, $m, $kind), $($a),*), Q5_K => $f::<Q5_K, { M / 32 }>(down($e, $m, $kind), $($a),*), Q6_K => $f::<Q6_K, { M / 32 }>(down($e, $m, $kind), $($a),*),
    Q5_1 => $f::<Q5_1, { M / 32 }>(down($e, $m, $kind), $($a),*), Q8_0 => $f::<Q8_0, { M / 32 }>(down($e, $m, $kind), $($a),*), _ => $f::<Q4_0, { M / 32 }>(down($e, $m, $kind), $($a),*),
} } }

/// `more`: the bits of the expert that lie apart (`apart(kind)` bytes), if there are any.
pub unsafe fn layer1(e: *const u8, more: *const u8, kind: usize, x: *const f32, r0: usize, r1: usize, mid: *mut f32) {
    let t = sums::<{ H / 16 }>(x);
    let (mut g, mut u) = ([0f32; 32], [0f32; 32]);
    for b in (r0..r1).step_by(32) {
        for (up_, out) in [(0, &mut g), (1, &mut u)] {
            first!(rows32, e, more, kind, pair_row(up_, b), x, &t, out);
        }
        glu(g.as_ptr(), u.as_ptr(), mid.add(b), 32);
    }
}
pub unsafe fn layer2(e: *const u8, more: *const u8, kind: usize, mid: *const f32, q: usize, out: *mut f32) {
    let t = sums::<{ M / 16 }>(mid);
    for b in (q * H / PIECES..(q + 1) * H / PIECES).step_by(32) {
        let o = &mut *(out.add(b) as *mut [f32; 32]);
        second!(rows32, e, more, kind, b, mid, &t, o);
    }
}
/// One whole expert for up to 32 tokens. `x[t]` and `out[t]` are H floats each.
pub unsafe fn expert(e: *const u8, more: *const u8, kind: usize, x: &[*const f32], out: &[*mut f32], tmp: &mut Vec<f32>) {
    tmp.resize(x.len() * 3 * M, 0.0);
    let base = tmp.as_mut_ptr();
    let both: Vec<*mut f32> = (0..x.len()).map(|t| base.add(t * 3 * M)).collect(); // gate and up as they lie, then the product
    first!(gemm, e, more, kind, x, 2 * M, &both);
    let mid: Vec<*const f32> = both.iter().map(|&b| {
        for r in (0..M).step_by(32) { glu(b.add(pair_row(0, r)), b.add(pair_row(1, r)), b.add(2 * M + r), 32); }
        b.add(2 * M) as *const f32
    }).collect();
    second!(gemm, e, more, kind, &mid, H, out);
}

/// Where a block of the file has its f16, for tests that make up weights.
pub fn halves_at(ty: u32) -> Vec<usize> { match ty { Q6_K => vec![208], Q4_K | Q5_K => vec![0, 2], Q3_K => vec![108], Q2_K => vec![80, 82], Q8_0 | Q4_0 | Q5_0 | IQ4_NL => (0..8).map(|c| c * bytes(ty) / 8).collect(), Q5_1 => (0..16).map(|c| c / 2 * 24 + c % 2 * 2).collect(), _ => vec![0] } }

#[cfg(test)]
pub mod tests {
    use super::*;
    /// The weights of a block of the file, straight from the description of the format.
    pub fn plain(ty: u32, b: &[u8]) -> Vec<f64> {
        let half = |i: usize| f16_to_f32(u16::from_le_bytes([b[i], b[i + 1]])) as f64;
        if ty == Q8_0 { return (0..256).map(|i| half(i / 32 * 34) * b[i / 32 * 34 + 2 + i % 32] as i8 as f64).collect(); }
        if ty == Q5_1 { return (0..256).map(|i| { let (b, j) = (&b[i / 32 * 24..], i % 32); half(i / 32 * 24) * ((if j < 16 { b[8 + j] & 15 } else { b[8 + j - 16] >> 4 }) as u32 + 16 * (b[4 + j / 8] >> (j % 8) & 1) as u32) as f64 + half(i / 32 * 24 + 2) }).collect(); }
        if ty == Q5_0 { return (0..256).map(|i| { let (b, j) = (&b[i / 32 * 22..], i % 32); half(i / 32 * 22) * (((if j < 16 { b[6 + j] & 15 } else { b[6 + j - 16] >> 4 }) as u32 + 16 * (b[2 + j / 8] >> (j % 8) & 1) as u32) as f64 - 16.0) }).collect(); }
        if ty == IQ4_NL { return (0..256).map(|i| { let x = b[i / 32 * 18 + 2 + i % 16]; half(i / 32 * 18) * STEPS[if i % 32 < 16 { x & 15 } else { x >> 4 } as usize] as f64 }).collect(); }
        if ty == Q2_K || ty == Q3_K { // four weights per byte, 32 bytes after the first of them the next 128
            let two = |i: usize| { let x = b[if ty == Q2_K { 16 } else { 32 } + i / 128 * 32 + i % 32]; [x & 3, x >> 2 & 3, x >> 4 & 3, x >> 6][i % 128 / 32] as f64 };
            if ty == Q2_K { return (0..256).map(|i| half(80) * (b[i / 16] % 16) as f64 * two(i) - half(82) * (b[i / 16] / 16) as f64).collect(); }
            return (0..256).map(|i| {
                let (j, high) = (i / 16, b[i % 32] & 1 << (i / 32) != 0);
                let low = if j < 8 { b[96 + j] & 15 } else { b[96 + j - 8] >> 4 } as i32;
                let scale = (low | ((b[104 + j % 4] as i32 >> (2 * (j / 4))) & 3) << 4) - 32;
                half(108) * scale as f64 * (two(i) - if high { 0.0 } else { 4.0 })
            }).collect();
        }
        if ty == Q4_0 { return (0..256).map(|i| { let x = b[i / 32 * 18 + 2 + i % 16]; half(i / 32 * 18) * (if i % 32 < 16 { x & 15 } else { x >> 4 } as f64 - 8.0) }).collect(); }
        if ty == IQ3_S {
            let mut y = vec![];
            for ib in 0..8 { for l in 0..4 { for (n, shift) in [(0, 8 - 2 * l), (1, 7 - 2 * l)] {
                let g = FOURS[b[2 + ib * 8 + 2 * l + n] as usize | (b[66 + ib] as usize) << shift & 256];
                for j in 0..4 {
                    let v = (2 * (g >> (3 * j) & 7) + 1) as f64 * if b[74 + ib * 4 + l] & 1 << (j + 4 * n) != 0 { -1.0 } else { 1.0 };
                    y.push(half(0) * (1 + 2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 15)) as f64 * v);
                }
            } } }
            return y;
        }
        if ty == IQ4_XS {
            let mut y = vec![];
            for ib in 0..8 {
                let ls = (b[4 + ib / 2] >> (4 * (ib % 2)) & 15) as i32 | (u16::from_le_bytes([b[2], b[3]]) as i32 >> (2 * ib) & 3) << 4;
                for up in [0, 4] { for j in 0..16 { y.push(half(0) * (ls - 32) as f64 * STEPS[(b[8 + ib * 16 + j] >> up & 15) as usize] as f64); } }
            }
            return y;
        }
        (0..256).map(|i| {
            let (g64, g128) = (i / 64, i / 128);
            if ty == Q6_K {
                let (ql, qh) = (&b[g128 * 64..], &b[128 + g128 * 32..]);
                let l = i % 32;
                let q = match i % 128 / 32 { 0 => ql[l] & 15 | (qh[l] & 3) << 4, 1 => ql[l + 32] & 15 | (qh[l] >> 2 & 3) << 4, 2 => ql[l] >> 4 | (qh[l] >> 4 & 3) << 4, _ => ql[l + 32] >> 4 | (qh[l] >> 6) << 4 };
                return half(208) * b[192 + i / 16] as i8 as f64 * (q as f64 - 32.0);
            }
            // the 12 bytes hold 8 scales and 8 lows of 6 bits: as three little-endian words, unpacked as ggml does
            let mut u = [0u32; 4];
            for k in 0..3 { u[k] = u32::from_le_bytes(b[4 + k * 4..k * 4 + 8].try_into().unwrap()); }
            u[3] = (u[2] >> 4 & 0x0f0f0f0f) | (u[1] >> 6 & 0x03030303) << 4;
            let aux = u[1] & 0x3f3f3f3f;
            u[1] = (u[2] & 0x0f0f0f0f) | (u[0] >> 6 & 0x03030303) << 4;
            u[2] = aux;
            u[0] &= 0x3f3f3f3f;
            let six = |k: usize| (u[k / 4] >> (k % 4 * 8) & 255) as f64;
            let q0 = if ty == Q5_K { 48 } else { 16 };
            let (byte, l) = (b[q0 + g64 * 32 + i % 32], i % 32);
            let mut q = if i % 64 < 32 { byte & 15 } else { byte >> 4 };
            if ty == Q5_K && b[16 + l] & (if i % 64 < 32 { 1 } else { 2 }) << (2 * g64) != 0 { q += 16; }
            half(0) * six(i / 32) * q as f64 - half(2) * six(8 + i / 32)
        }).collect()
    }
    /// The formats as they really are: the same weights in the 4-bit or 3-bit and in the 8-bit file, side by side in the folder that
    /// PYROCLAST_QWEN4 names. `cargo test real_files -- --ignored`
    /// Eight at a time or one by one: the same bits.
    #[test] fn scales_of_all_formats() {
        fn one<const TY: u32>(next: &mut impl FnMut() -> u64) {
            const KB: usize = 24;
            let n = 256 * KB * 32;
            let mut m: Vec<u8> = (0..size(TY, n)).map(|_| next() as u8).collect();
            // f16 without infinities
            for at in (0..n / 16).step_by(2) { if matches!(TY, Q8_0 | Q4_0 | Q5_0) { m[sc_at(n) + at + 1] &= 0xBB; } }
            for at in (0..n / 64).step_by(2) { m[sup_at(n) + at + 1] &= 0xBB; }
            let m = Matrix::<TY> { m: m.as_ptr(), n, ext: std::ptr::null() };
            for (q, c, rows) in [(0, 0, 32), (32, 6, 32), (224, 22, 32), (8, 8, 8), (16, 10, 16)] {
                let at = crate::qwen4::experts::place(q, c, KB);
                let (mut a, mut b) = (Scales::new(), Scales::new());
                unsafe { m.scales(q, c, KB, at, rows, &mut a); scales_of(&m, q, c, KB, at, rows, &mut b); }
                for (x, y) in [(&a.a, &b.a), (&a.b, &b.b), (&a.la, &b.la), (&a.lb, &b.lb)] { crate::cpu::tests::same(x, y, "scales"); }
                if rows == 32 {
                    let t = [0.3f32, -1.7, 0.9, 2.1];
                    let (mut u, mut v) = ([0.5f32; 32], [0.5f32; 32]);
                    for r in 0..32 { let (i, j) = (r * 2, r * 2 + 1); u[r] += if by16(TY) { a.la[i] * t[0] + a.lb[i] * t[1] + a.la[j] * t[2] + a.lb[j] * t[3] } else { a.la[i] * (t[0] + t[1]) + a.la[j] * (t[2] + t[3]) }; }
                    unsafe { less::<TY>(&b, &t, &mut v) };
                    crate::cpu::tests::same(&u, &v, "less");
                }
            }
        }
        let mut x = 88172645463325252u64;
        let mut next = move || { x ^= x << 13; x ^= x >> 7; x ^= x << 17; x >> 16 };
        one::<Q4_K>(&mut next); one::<Q5_K>(&mut next); one::<Q6_K>(&mut next); one::<Q8_0>(&mut next); one::<Q4_0>(&mut next);
        one::<IQ4_XS>(&mut next); one::<IQ3_S>(&mut next); one::<Q3_K>(&mut next); one::<Q2_K>(&mut next); one::<Q5_0>(&mut next); one::<Q5_1>(&mut next);
    }
    #[test] #[ignore] fn real_files() {
        use crate::gguf::{Aligned, Gguf, Q8_0};
        let dir = std::path::PathBuf::from(std::env::var("PYROCLAST_QWEN4").expect("PYROCLAST_QWEN4 is not set"));
        let eight = Gguf::open(&dir.join("UD-Q8_K_XL")).unwrap();
        for few in ["UD-Q4_K_XL", "UD-Q3_K_XL"] { let Ok(four) = Gguf::open(&dir.join(few)) else { println!("{few} is not there"); continue }; println!("{few}"); for (name, first) in [("blk.0.ffn_gate_exps", 0), ("blk.0.ffn_down_exps", 77), ("blk.20.ffn_up_exps", 131), ("blk.20.ffn_down_exps", 5), ("blk.39.ffn_gate_exps", 255), ("blk.39.ffn_down_exps", 9), ("output", 40)] {
            let (n, name) = (1 << 20, format!("{name}.weight"));
            let (a, b) = (four.tensor(&name).unwrap(), eight.tensor(&name).unwrap());
            assert_eq!(b.ty, Q8_0);
            let (mut ba, mut bb) = (Aligned::new(), Aligned::new());
            let x: Vec<f32> = four.read(a, first * n, n, &mut ba).unwrap().chunks_exact(bytes(a.ty)).flat_map(|b| values(a.ty, b)).collect();
            let y: Vec<f32> = eight.read(b, first * n, n, &mut bb).unwrap().chunks_exact(34).flat_map(|c| { let s = f16_to_f32(u16::from_le_bytes([c[0], c[1]])); c[2..].iter().map(move |&q| q as i8 as f32 * s) }).collect();
            let (mut e, mut all) = (0f64, 0f64);
            for (x, y) in x.iter().zip(&y) { e += (*x as f64 - *y as f64).powi(2); all += (*y as f64).powi(2); }
            let off = (e / all).sqrt();
            println!("{name:28} type {:2}: {:.2}% off the 8-bit file", a.ty, off * 100.0);
            assert!(off < match a.ty { IQ3_S => 0.24, IQ4_XS | Q4_K => 0.12, Q5_K => 0.06, _ => 0.03 }, "{name}: {off}");
        } }
    }
    /// The draft head's weights, rounded: as near as the formats allow.
    #[test] fn rounding() {
        let mut seed = 11u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 8388608.0 - 1.0 };
        for (ty, limit) in [(Q4_K, 0.095), (Q5_K, 0.05), (Q5_1, 0.045)] {
            let (mut e, mut all) = (0f64, 0f64);
            for _ in 0..50 {
                let w: [f32; 256] = std::array::from_fn(|_| (next() + next() + next()) * 0.01);
                let b = round(ty, &w);
                let half = |x: [u8; 2]| f16_to_f32(u16::from_le_bytes(x));
                for i in 0..256 {
                    let (s, l) = if ty == Q5_1 { (half(b.sc[i / 32]), half(b.low[i / 32])) } else { (half([b.sup[0], b.sup[1]]) * b.sc[i / 32][0] as f32, -half([b.sup[2], b.sup[3]]) * b.sc[i / 32][1] as f32) };
                    e += ((s * b.q[i] as f32 + l - w[i]) as f64).powi(2);
                    all += (w[i] as f64).powi(2);
                }
            }
            let off = (e / all).sqrt();
            println!("type {ty}: {:.2}% off", off * 100.0);
            assert!(off < limit, "type {ty}: {off}");
        }
        let b = round(Q4_K, &[0.0; 256]);
        assert!(b.q.iter().all(|&q| q == 0) && b.sup == [0; 4]);
    }
    #[test] fn experts_of_all_kinds() {
        let mut seed = 7u32;
        let mut next = move || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 8 };
        for kind in Sort::ALL.iter().flat_map(|s| s.kinds()) {
            let mut e = vec![0u8; used(kind)];
            let mut more = vec![0u8; apart(kind)];
            let mut want: Vec<Vec<f64>> = vec![]; // gate, up, down as plain matrices
            for which in 0..3 {
                let (ty, k, rows) = if which < 2 { (KINDS[kind].0, H, M) } else { (KINDS[kind].1, M, H) };
                let mut w = vec![];
                {
                    for i in 0..rows * k / 256 {
                        let mut b: Vec<u8> = (0..bytes(ty)).map(|_| next() as u8).collect();
                        for at in halves_at(ty) { b[at..at + 2].copy_from_slice(&crate::gguf::f32_to_f16(1e-4 + (next() % 100) as f32 * 1e-6).to_le_bytes()); }
                        w.extend(plain(ty, &b));
                        unsafe { store(ty, &read(ty, &b), parts_of(e.as_mut_ptr(), more.as_mut_ptr(), kind, which == 2), pair(which, i * 256), |c| seat(which, i * 256 + c * 32)) };
                    }
                }
                want.push(w);
            }
            let xs: Vec<Vec<f32>> = (0..5).map(|_| (0..H).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect()).collect();
            let mut many = vec![vec![0f32; H]; 5];
            unsafe { expert(e.as_ptr(), more.as_ptr(), kind, &xs.iter().map(|x| x.as_ptr()).collect::<Vec<_>>(), &many.iter_mut().map(|y| y.as_mut_ptr()).collect::<Vec<_>>(), &mut vec![]) };
            for (x, y) in xs.iter().zip(&many) {
                let row = |w: &[f64], r: usize| (0..H).map(|i| w[r * H + i] * x[i] as f64).sum::<f64>();
                let mid: Vec<f64> = (0..M).map(|r| { let g = row(&want[0], r); g / (1.0 + (-g).exp()) * row(&want[1], r) }).collect();
                let out: Vec<f64> = (0..H).map(|r| (0..M).map(|i| want[2][r * M + i] * mid[i]).sum()).collect();
                let top = out.iter().fold(0f64, |a, b| a.max(b.abs()));
                let (mut m, mut one) = (vec![0f32; M], vec![0f32; H]);
                unsafe { for q in 0..M / 32 { layer1(e.as_ptr(), more.as_ptr(), kind, x.as_ptr(), q * 32, q * 32 + 32, m.as_mut_ptr()); } for q in 0..PIECES { layer2(e.as_ptr(), more.as_ptr(), kind, m.as_ptr(), q, one.as_mut_ptr()); } }
                for r in 0..H { assert!((out[r] - y[r] as f64).abs() < top * 4e-6 && (out[r] - one[r] as f64).abs() < top * 4e-6, "kind {kind}, {r}: {} {} {}", out[r], y[r], one[r]); }
            }
        }
    }
}
