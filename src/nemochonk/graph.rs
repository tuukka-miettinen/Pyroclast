// NemoChonk on the GPU: its kernels, their buffers, and the order in which a pass (decode) and a chunk (prompt) launch them.
// Part of engine.rs, see mod.rs.

const KX: usize = 10;
const L: usize = 768;
const I: usize = 4096;
/// Widths of a routed expert: input, middle, output; and its GPU groups per 64 tokens.
const XI: usize = L;
const XM: usize = I;
const XO: usize = L;
const XG: (u32, u32) = (16, 3);
const XT: (usize, u32) = (64, 128); // tokens of one expert per GPU group, and its threads
const XT_WIDE: (usize, u32) = (128, 256); // the same for long prompts, where most experts have that many
const WIDE_FROM: usize = 4096; // tokens of a chunk; with 2,000 it was no faster
const MAIL: usize = 4096; // bytes per mail
const LOGITS: usize = VOCAB; // floats per row of logits
const IMG: u32 = crate::tok::IMG;
const AHEAD_TOKENS: usize = usize::MAX; // off by default; --prefill-ahead enables it for medium chunks
const MAX_PARTS: usize = 12; // of the staging ring while a prompt is read
const ABATCH: usize = 128; // prompt tokens per attention batch
const SEEN: usize = 2048; // pairs the draft head attends to
const SHORT: usize = 32768; // the draft head only proposes the most common tokens: the first rows of the output head
const KV_BLOCK: usize = 8 * KV_POS * 1280;
/// Bytes of a block of 4096 positions of context. Keys and values at 4 bits are Qwen4's alone.
fn kv_block(kv: Kv) -> Result<usize, String> { if kv == Kv::F16 { Ok(KV_BLOCK) } else { Err(format!("--kv {}: NemoChonk keeps its keys and values as f16 only", kv.name())) } }
const TOPN: usize = 2048;
const SHARES: bool = false; // no kernels for it
const VT: usize = 8; // most tokens in one decode pass: one real token and the guesses
const DRAFTS: usize = 3; // guesses in a row from the draft head; text that was seen before may fill the whole pass
const RING: usize = 9; // recurrent states: one before and one after every token of a pass; kernels know this number too
const CONV: usize = 16896 * 3 * 4;
const SSM: usize = 24 * 64 * 128 * 4;
const STATE: usize = 32 * (CONV + SSM);

#[repr(C)] #[derive(Clone, Copy)] struct Gemv { w: Ptr, s: Ptr, x: Ptr, y: Ptr, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Wide { st: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, wr: [f32; 3], rt: [f32; 3], r1: [f32; 3], r2: [f32; 3], eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Embed { table: Ptr, ids: Ptr, st: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Router { gate: Ptr, dw: Ptr, ds: Ptr, x: Ptr, logits: Ptr, lat: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct RouteA { logits: Ptr, bias: Ptr, lat: Ptr, table: Ptr, route: Ptr, mail: Ptr, seq: u32, batch: u32 }
#[repr(C)] #[derive(Clone, Copy)] struct FfnA { sw: Ptr, ss: Ptr, sx: Ptr, sy: Ptr, arena: Ptr, route: Ptr, ex: Ptr, ey: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct Merge { route: Ptr, part: Ptr, flag: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, seq: u32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpA { x: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, out: Ptr, st: [Ptr; RING], c: Ptr, s: Ptr, ring: i32, t: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct GdpBeside { g: GdpA, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct PrepBeside { a: AttnA, f: FfnA }
#[repr(C)] #[derive(Clone, Copy)] struct Gemm { w: Ptr, s: Ptr, x: Ptr, y: Ptr, t: i32, k: i32, n: i32, rows: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct Gate { gate: Ptr, x: Ptr, y: Ptr, t: i32 }
#[repr(C)] #[derive(Clone, Copy)] struct PRoute { logits: Ptr, bias: Ptr, ids: Ptr, wts: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct ExpertA { groups: Ptr, tasks: Ptr, lat: Ptr, inter: Ptr, part: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct PMerge { wts: Ptr, on_gpu: Ptr, part: Ptr, cpu: Ptr, norm: Ptr, out: Ptr, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct PGdp { x: Ptr, c: Ptr, conv: Ptr, a: Ptr, dt: Ptr, norm: Ptr, conv_in: Ptr, conv_out: Ptr, ssm_in: Ptr, ssm_out: Ptr, o: Ptr, t: i32, eps: f32, prep: Ptr }
#[repr(C)] #[derive(Clone, Copy)] struct AttnA { x: Ptr, kv: Ptr, q: Ptr, iw: Ptr, nw: Ptr, nb: Ptr, y: Ptr, score: Ptr, list: Ptr, dots: Ptr, part: Ptr, layer: i32, pos: i32, t: i32, chunk: i32, stride: i32, eps: f32 }
#[repr(C)] #[derive(Clone, Copy)] struct Norm { x: Ptr, u1: Ptr, u2: Ptr, n1: Ptr, o1: Ptr, n2: Ptr, o2: Ptr, xs: i32, os: i32, eps: f32 }

kernels! {
    d_wide p_wide d_embed d_route d_table
    d_merge d_gdp p_gemm p_gemm_act p_gate p_route p_expert1 p_expert2 p_expert1_wide p_expert2_wide p_merge p_conv p_gdp p_gdp_blocks p_gdp_scan p_gdp_exact p_attn_exact p_gdp_norm d_attn_prep p_attn_prep d_idx_norm
    p_idx_norm p_idx_score p_idx_tiles p_dot_tiles t_row a_dot a_soft a_val d_attn_sum p_attn_sum t_hist t_pick t_count t_emit v_put s_adjust s_max s_gum s_sum s_pick d_token
    d_copy d_flag d_stamp m_norm m_norm_many m_norm_half m_sum m_pick
}

// Decode kernels that exist once per number of tokens in the pass; index with T - 1.
batch_kernels! { d_gemv_768 d_gemv_1536 d_gemv_3072 d_gemv_3072_act d_gemv_4096 d_gemv_6144 d_gemv_12288 d_router d_ffn1 d_ffn2 d_idx_score d_gdp_beside d_prep_beside }

/// How prompts are read: PYROCLAST_PROMPT = fp32 (token by token, without the matrix units) or exact (the recurrence and the
/// attention in f64, slow), both for measuring; otherwise the matrix units.
#[derive(Clone, Copy, PartialEq)]
enum Prompt { Tiles, Fp32, Exact }
fn prompt_kind() -> Prompt {
    static P: std::sync::OnceLock<Prompt> = std::sync::OnceLock::new();
    *P.get_or_init(|| match std::env::var("PYROCLAST_PROMPT").as_deref() {
        Ok("fp32") => { eprintln!("prompts: FP32 kernels"); Prompt::Fp32 }
        Ok("exact") => { eprintln!("prompts: linear attention and attention exact (f64), slow"); Prompt::Exact }
        _ => Prompt::Tiles,
    })
}
/// Bytes that `p_gdp_blocks` writes per 16 tokens.
const BLOCK: usize = 24 * 4768 * 2;

/// `pyroclast beside-test`: the experts' first layers inside the launches of the mixer, alone on made-up weights, against the
/// separate launches: the bits must be equal.
pub fn beside_test() -> Result<(), String> {
    let module = Module::load(hip::gpu().nemochonk())?;
    let s = Stream::new();
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
    const SLOTS: usize = 64;
    let (nib, scl) = (4096 * 768 / 2, 4096 * 768 / 32);
    let slot = 2 * (nib + scl);
    let mut arena = vec![0u8; SLOTS * slot];
    for (i, b) in arena.chunks_mut(8).enumerate() { let at = i * 8 % (nib + scl); let v = rnd().to_le_bytes(); for (x, v) in b.iter_mut().zip(v) { *x = if at < nib { v } else { 118 + v % 6 }; } }
    let floats: Vec<f32> = (0..1 << 21).map(|_| (rnd() >> 40) as f32 / 8388608.0 - 1.0).collect();
    let below: Vec<f32> = floats.iter().take(64).map(|v| -v.abs() - 0.1).collect();
    let (sw, ss): (Vec<u64>, Vec<u16>) = ((0..I * H / 8).map(|_| rnd()).collect(), (0..I * H / 32).map(|_| crate::gguf::f32_to_f16(1e-3)).collect());
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let (da, df, db, dw, ds) = (up(arena.as_ptr(), arena.len()), up(floats.as_ptr() as _, floats.len() * 4), up(below.as_ptr() as _, 256), up(sw.as_ptr() as _, I * H), up(ss.as_ptr() as _, ss.len() * 2));
    let routes: Vec<Ptr> = (0..6).map(|_| {
        let r: Vec<u32> = (0..VT).flat_map(|_| { let mut r = vec![0u32; 31]; for k in 0..KX { let v = rnd(); r[21 + k] = if v % 5 == 0 { u32::MAX } else { (v >> 8) as u32 % SLOTS as u32 }; } r }).collect();
        up(r.as_ptr() as _, r.len() * 4)
    }).collect();
    let st: [Ptr; RING] = std::array::from_fn(|_| up(floats.as_ptr() as _, CONV + SSM));
    let (ey, sy, o, kv, q, iw) = (hip::malloc(VT * KX * I * 4), hip::malloc(VT * I * 4), hip::malloc(VT * 4096 * 4), hip::malloc(KV_BLOCK), hip::malloc(VT * 4096 * 4), hip::malloc(VT * 16));
    let mut bad = vec![];
    for gdp in [true, false] {
        for t in 1..=VT {
            let kernel = |n: &str| module.get(&format!("{n}_t{t}"));
            let (mut want, mut line) = (vec![], format!("{} {t} token(s)", if gdp { "recurrence          " } else { "attention, prepare  " }));
            for new in [false, true] {
                let mut best = f64::MAX;
                let zero = |p: Ptr, n: usize| s.zero(p, n);
                zero(ey, VT * KX * I * 4); zero(sy, VT * I * 4); zero(o, VT * 4096 * 4); zero(kv, KV_BLOCK); zero(q, VT * 4096 * 4);
                for _ in 0..8 {
                    s.sync();
                    let (t0, rounds) = (Instant::now(), 24);
                    for r in 0..rounds {
                        let f = FfnA { sw: dw, ss: ds, sx: df, sy, arena: da, route: routes[r % routes.len()], ex: df, ey };
                        let g = GdpA { x: df, conv: df, a: db, dt: df, norm: df, out: o, st, c: 0, s: CONV as Ptr, ring: 0, t: t as i32, eps: 1e-6 };
                        let a = AttnA { x: df, kv: kv + KV_BLOCK as Ptr, /* its end: positions count down from there */ q, iw, nw: df, nb: df, y: o, score: 0, list: 0, dots: 0, part: 0, layer: 0, pos: 5, t: t as i32, chunk: 32, stride: 0, eps: 1e-6 };
                        let more = t as u32 * 80;
                        match (gdp, new) {
                            (true, false) => s.launch(module.get("d_gdp"), (24, 1), 256, &g),
                            (true, true) => s.launch(kernel("d_gdp_beside"), (24 + more, 1), 256, &GdpBeside { g, f }),
                            (false, false) => s.launch(module.get("d_attn_prep"), (t as u32, 1), 256, &a),
                            (false, true) => s.launch(kernel("d_prep_beside"), (t as u32 + more, 1), 256, &PrepBeside { a, f }),
                        }
                        s.launch(kernel("d_ffn1"), (if new { 1024 } else { 1024 + groups(t * 640, 3) }, 1), 96, &f);
                    }
                    s.sync();
                    best = best.min(t0.elapsed().as_secs_f64() * 1e6 / rounds as f64);
                }
                let mut all = vec![];
                let mut parts = vec![(ey, VT * KX * I), (sy, VT * I), (o, VT * 4096), (q, VT * 4096), (kv, KV_BLOCK / 4)];
                if gdp { parts.extend(st.iter().map(|p| (*p, (CONV + SSM) / 4))); }
                for (p, n) in parts { let mut v = vec![0u32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); all.extend(v); }
                if all[..I * KX].iter().all(|v| *v == 0) || all[..VT * KX * I].iter().any(|v| !f32::from_bits(*v).is_finite()) { bad.push(format!("{t} tokens: no usable numbers")); }
                line += &format!("  {} {best:5.1} us", if new { "together" } else { "apart" });
                if new { if want == all { line += "  same bits"; } else { line += "  DIFFERENT"; bad.push(format!("{t} tokens, recurrence {gdp}")); } } else { want = all; }
            }
            println!("{line}");
        }
    }
    if bad.is_empty() { println!("beside-test: PASS"); Ok(()) } else { Err(format!("beside-test: {}", bad.join(", "))) }
}

/// `pyroclast tiles-test`: the matrix-unit kernels of a prompt alone, on made-up data, without the model: against f64 on the CPU and
/// against the kernels that work token by token.
pub fn tiles_test() -> Result<(), String> {
    use crate::gguf::{f16_to_f32, f32_to_f16};
    const DK: usize = 128;
    const DV: usize = 64;
    let module = Module::load(hip::gpu().nemochonk())?;
    let k = |n: &str| module.get(n);
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / 16777216.0) * 2.0 - 1.0 };
    let s = Stream::new();
    let up = |v: *const u8, n: usize| { let p = hip::malloc(n); s.copy_h2d(p, v, n); s.sync(); p };
    let best = |f: &dyn Fn()| { let mut b = f64::MAX; for _ in 0..12 { let t0 = Instant::now(); f(); s.sync(); b = b.min(t0.elapsed().as_secs_f64() * 1e3); } b };
    let off = |v: &mut dyn Iterator<Item = (f64, f64)>| { let (mut e, mut b) = (0.0, 0.0); for (g, r) in v { e += (g - r) * (g - r); b += r * r; } (e / b).sqrt() };
    let mut bad = vec![];
    // the recurrence; neighbouring tokens have similar keys, as in real text: the hard case for working on 16 at a time
    for t in [2048usize, 37] {
        let like: Vec<f32> = (0..16896).map(|_| rnd() * 1.5).collect();
        let c: Vec<u16> = (0..t * 16896).map(|i| f32_to_f16(match i % 16896 { k @ 3072..12288 => like[k] + rnd() * 0.6, _ => rnd() * 1.7 })).collect();
        let x: Vec<u16> = (0..t * GDIM).map(|_| f32_to_f16(rnd() * 3.0)).collect();
        let a_neg: Vec<f32> = (0..24).map(|_| -(rnd() * 3.0 - 3.0).exp()).collect();
        let dt: Vec<f32> = (0..24).map(|_| rnd()).collect();
        let ssm: Vec<f32> = (0..SSM / 4).map(|_| rnd() * 0.1).collect();
        let mut sr: Vec<f64> = ssm.iter().map(|&v| v as f64).collect();
        let mut yr = vec![0f64; t * 24 * DV];
        let ys = yr.as_mut_ptr() as usize;
        std::thread::scope(|sc| for (h, st) in sr.chunks_mut(DK * DV).enumerate() {
            let (c, x, a_neg, dt) = (&c, &x, &a_neg, &dt);
            sc.spawn(move || for tt in 0..t {
                let xv = |i: usize| f16_to_f32(x[tt * GDIM + i]) as f64;
                let unit = |off: usize, by: f64| -> Vec<f64> { let v: Vec<f64> = (0..DK).map(|i| f16_to_f32(c[tt * 16896 + off + i]) as f64).collect(); let n = (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt().recip() * by; v.iter().map(|x| x * n).collect() };
                let z = xv(18432 + h) + dt[h] as f64;
                let decay = (a_neg[h] as f64 * z.exp().ln_1p()).exp();
                for v in st.iter_mut() { *v *= decay; }
                for u in 0..3 {
                    let (k, beta) = (unit(3072 + (u * 24 + h) * DK, 1.0), 1.0 / (1.0 + (-xv(18456 + u * 24 + h)).exp()));
                    for (r, row) in st.chunks_mut(DK).enumerate() {
                        let mem: f64 = row.iter().zip(&k).map(|(a, b)| a * b).sum();
                        let d = (f16_to_f32(c[tt * 16896 + 12288 + (u * 24 + h) * DV + r]) as f64 - mem) * beta;
                        for (s, k) in row.iter_mut().zip(&k) { *s += k * d; }
                    }
                }
                let q = unit(h * DK, 128f64.sqrt().recip());
                for (r, row) in st.chunks(DK).enumerate() { unsafe { *(ys as *mut f64).add((tt * 24 + h) * DV + r) = row.iter().zip(&q).map(|(a, b)| a * b).sum(); } }
            });
        });
        let (dc, dx, da, ddt, din) = (up(c.as_ptr() as _, c.len() * 2), up(x.as_ptr() as _, x.len() * 2), up(a_neg.as_ptr() as _, 96), up(dt.as_ptr() as _, 96), up(ssm.as_ptr() as _, SSM));
        let (dout, dprep, dco) = (hip::malloc(SSM), hip::malloc(t.div_ceil(16) * BLOCK), hip::malloc(t.next_multiple_of(16) * 24 * DV * 2));
        let a = PGdp { x: dx, c: dc, conv: 0, a: da, dt: ddt, norm: 0, conv_in: 0, conv_out: 0, ssm_in: din, ssm_out: dout, o: dco, t: t as i32, eps: 1e-6, prep: dprep };
        let read = || {
            let (mut o, mut st) = (vec![0u16; t * 24 * DV], vec![0f32; SSM / 4]);
            s.copy_d2h(o.as_mut_ptr() as _, dco, o.len() * 2);
            s.copy_d2h(st.as_mut_ptr() as _, dout, SSM);
            s.sync();
            (off(&mut o.iter().zip(&yr).map(|(&g, &r)| (f16_to_f32(g) as f64, r))), off(&mut st.iter().zip(&sr).map(|(&g, &r)| (g as f64, r))))
        };
        let (k0, k1, k2) = (k("p_gdp"), k("p_gdp_blocks"), k("p_gdp_scan"));
        let m0 = best(&|| s.launch(k0, (24, 16), 32, &a));
        let e0 = read();
        let m1 = best(&|| s.launch(k1, (24, groups(t, 16)), 64, &a));
        let m2 = best(&|| s.launch(k2, (24, 4), 128, &a));
        let e1 = read();
        println!("recurrence, {t} tokens: token by token {m0:.3} ms, output off by {:.2e}, state by {:.2e} | matrix units {m1:.3} + {m2:.3} ms, {:.2e}, {:.2e}", e0.0, e0.1, e1.0, e1.1);
        if !(e1.0 < e0.0 * 1.02 && e1.1 < 1e-6) { bad.push("recurrence"); }
        for p in [dc, dx, da, ddt, din, dout, dprep, dco] { hip::free(p); }
    }
    // scores of positions, and queries times keys
    let t = 128usize;
    let (n, blocks) = (32768usize, 8usize);
    let kv = hip::malloc(blocks * KV_BLOCK);
    let mut one = vec![0u16; KV_POS * 640];
    let mut keys = vec![0f32; n * 256];
    let mut ikeys = vec![0f32; n * 128];
    for b in 0..blocks {
        for v in one.iter_mut() { *v = f32_to_f16(rnd() * 2.0); }
        for p in 0..KV_POS {
            for c in 0..256 { keys[(b * KV_POS + p) * 256 + c] = f16_to_f32(one[p * 256 + c]); }
            for c in 0..128 { ikeys[(b * KV_POS + p) * 128 + c] = f16_to_f32(one[KV_POS * 512 + p * 128 + c]); }
        }
        s.copy_h2d(kv + ((blocks - 1 - b) * KV_BLOCK) as Ptr, one.as_ptr() as _, one.len() * 2);
        s.sync();
    }
    let iq: Vec<u16> = (0..t * 512).map(|_| f32_to_f16(rnd() * 2.0)).collect();
    let iw: Vec<f32> = (0..t * 4).map(|_| f16_to_f32(f32_to_f16(rnd() + 0.7)) * 0.044194173824159216).collect();
    let q: Vec<f32> = (0..t * 4096).map(|_| f16_to_f32(f32_to_f16(rnd() * 3.0)) / 16.0).collect();
    let list: Vec<i32> = (0..t * TOPN).map(|i| ((i % TOPN) * 16 + ((rnd() + 1.0) * 7.99) as usize) as i32).collect();
    let (diq, diw, dq, dl) = (up(iq.as_ptr() as _, iq.len() * 2), up(iw.as_ptr() as _, iw.len() * 4), up(q.as_ptr() as _, q.len() * 4), up(list.as_ptr() as _, list.len() * 4));
    let (score, dots) = (hip::malloc(t * n * 4), hip::malloc(t * 16 * TOPN * 4));
    let base = AttnA { x: diq, kv: kv + (blocks * KV_BLOCK) as Ptr, q: dq, iw: diw, nw: 0, nb: 0, y: 0, score, list: 0, dots, part: 0, layer: 0, pos: (n - t) as i32, t: t as i32, chunk: 64, stride: n as i32, eps: 1e-6 };
    let fetch = |p: Ptr, n: usize| { let mut v = vec![0f32; n]; s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v };
    let (k0, k1) = (k("p_idx_score"), k("p_idx_tiles"));
    let m0 = best(&|| s.launch(k0, (groups(n, 128), t as u32), 32, &base));
    let v0 = fetch(score, t * n);
    let m1 = best(&|| s.launch(k1, (groups(n, 16), 1), 32, &base));
    let v1 = fetch(score, t * n);
    let mut want = vec![0f64; t * n];
    std::thread::scope(|sc| for (tt, w) in want.chunks_mut(n).enumerate() {
        let (iq, iw, ikeys) = (&iq, &iw, &ikeys);
        sc.spawn(move || for (j, w) in w.iter_mut().enumerate().take(n - t + tt + 1) {
            *w = (0..4).map(|h| iw[tt * 4 + h] as f64 * (0..128).map(|i| f16_to_f32(iq[(tt * 4 + h) * 128 + i]) as f64 * ikeys[j * 128 + i] as f64).sum::<f64>().max(0.0)).sum();
        });
    });
    let seen = |i: usize| i % n < n - t + i / n + 1;
    let e = |v: &[f32]| off(&mut (0..t * n).filter(|&i| seen(i)).map(|i| (v[i] as f64, want[i])));
    let (e0, e1) = (e(&v0), e(&v1));
    println!("position scores, {t} tokens x {n}: one by one {m0:.3} ms, off by {e0:.2e} | matrix units {m1:.3} ms, {e1:.2e}");
    if !(e1 < 3e-7) { bad.push("scores"); }
    let (k0, k1) = (k("a_dot"), k("p_dot_tiles"));
    for (what, a) in [("chosen positions", AttnA { list: dl, ..base }), ("first positions", AttnA { pos: 1000, ..base })] {
        let last = (a.pos as usize + t).min(TOPN);
        let m0 = best(&|| s.launch(k0, (groups(last, 64), t as u32), 32, &a));
        let v0 = fetch(dots, t * 16 * TOPN);
        let m1 = best(&|| s.launch(k1, (groups(last, 64), t as u32), 32, &a));
        let v1 = fetch(dots, t * 16 * TOPN);
        let mut pairs = [vec![], vec![]];
        for tt in (0..t).step_by(9) { for h in 0..16 { for i in (0..(a.pos as usize + tt + 1).min(TOPN)).step_by(5).chain([(a.pos as usize + tt).min(TOPN - 1)]) {
            let p = if a.list != 0 { list[tt * TOPN + i] as usize } else { i };
            let w: f64 = (0..256).map(|d| q[(tt * 16 + h) * 256 + d] as f64 * keys[p * 256 + d] as f64).sum();
            pairs[0].push((v0[(tt * 16 + h) * TOPN + i] as f64, w)); pairs[1].push((v1[(tt * 16 + h) * TOPN + i] as f64, w));
        } } }
        let [p0, p1] = pairs;
        let (e0, e1) = (off(&mut p0.into_iter()), off(&mut p1.into_iter()));
        println!("queries x keys, {what}: one by one {m0:.3} ms, off by {e0:.2e} | matrix units {m1:.3} ms, {e1:.2e}");
        if !(e1 < 3e-7) { bad.push("queries x keys"); }
    }
    for p in [kv, diq, diw, dq, dl, score, dots] { hip::free(p); }
    // the best 2048, with many equal values
    let old = ["t_hist", "t_pick", "t_count", "t_emit"].map(k);
    let new = k("t_row");
    for (n, t) in [(2049usize, 128usize), (4096, 128), (32768, 128), (32768, 1), (131072, 64), (131072, 1), (262144, 32)] {
        let v: Vec<f32> = (0..n * t).map(|i| { let r = rnd(); if i / n % 2 == 1 { (r * 40.0).round() * 0.25 } else { r * r * r * 7.0 } }).collect();
        let dv = up(v.as_ptr() as _, v.len() * 4);
        let (hist, meta, cnt, out) = (up(vec![0u8; t * 8192].as_ptr(), t * 8192), hip::malloc(t * 16), hip::malloc(t * 1024), hip::malloc(t * TOPN * 4));
        let a = Top { v: dv, hist, meta, cnt, out, stride: n as i32, n0: (n + 1 - t) as i32, inc: 1, level: 0 };
        let g = (groups(n, 8192), t as u32);
        let m0 = best(&|| { for level in 0..3 { let a = Top { level, ..a }; s.launch(old[0], g, 256, &a); s.launch(old[1], (1, t as u32), 32, &a); } s.launch(old[2], g, 256, &a); s.launch(old[3], g, 256, &a); });
        let v0 = fetch(out, t * TOPN);
        s.copy_h2d(out, vec![0u8; t * TOPN * 4].as_ptr(), t * TOPN * 4);
        let m1 = best(&|| s.launch(new, (t as u32, 1), 256, &a));
        let v1 = fetch(out, t * TOPN);
        let same = (0..t).all(|r| { let u = (n + 1 - t + r).min(TOPN); (0..u).all(|i| v0[r * TOPN + i].to_bits() == v1[r * TOPN + i].to_bits()) });
        println!("best 2048 of {n}, {t} rows: eight launches {m0:.3} ms | one {m1:.3} ms, {}", if same { "the same lists" } else { "DIFFERENT LISTS" });
        if !same { bad.push("best 2048"); }
        for p in [dv, hist, meta, cnt, out] { hip::free(p); }
    }
    if !bad.is_empty() { return Err(format!("tiles-test: FAIL ({})", bad.join(", "))); }
    println!("tiles-test: PASS");
    Ok(())
}

/// VRAM scratch. The fixed one is just large enough for decode; while a prompt is read, a large one takes the place of
/// some experts (see `room`).
#[derive(Clone, Copy)]
struct Scratch {
    st: Ptr, xa: Ptr, xr: Ptr, um: Ptr, us: Ptr, uu: Ptr, logits: Ptr, lat: Ptr, inter: Ptr, part: Ptr, proj: Ptr, conv: Ptr, o: Ptr,
    iq: Ptr, aq: Ptr, aiw: Ptr, route: Ptr, hid: Ptr, hist: Ptr, meta: Ptr, cnt: Ptr, list: Ptr, red: Ptr, vocab: Ptr, token: Ptr, groups: Ptr, tasks: Ptr,
    join: Ptr, res: Ptr, na: Ptr, nb: Ptr, dh: Ptr, dkv: Ptr, // draft head
    score: Ptr, score_len: usize, dots: Ptr, apart: Ptr, abatch: usize,
}

impl Scratch {
    /// The buffers whose size is always the same.
    fn fixed(v: &mut Vram) -> Scratch {
        Scratch { st: 0, xa: 0, xr: 0, um: 0, us: 0, uu: 0, logits: 0, lat: 0, inter: 0, part: 0, proj: 0, conv: 0, o: 0, iq: 0, aq: 0, aiw: 0, list: 0, groups: 0, tasks: 0, score: 0, score_len: 0, dots: 0, apart: 0, abatch: 0,
            route: v.get(2048), hid: v.get(VT * (KX * I + 12288) * 4), hist: v.get(ABATCH * 2048 * 4), meta: v.get(ABATCH * 16), cnt: v.get(ABATCH * 1024), red: v.get(VT * 2048), vocab: v.get(VT * VOCAB * 4), token: v.get(256),
            join: v.get(VT * 2 * H * 4), res: v.get(VT * H * 4), na: v.get(VT * H * 4), nb: v.get(VT * H * 4), dh: v.get(H * 4), dkv: v.get(KV_POS * 1280),
        }
    }
    /// The same scratch with the buffers whose size depends on the number of tokens `c` in a chunk taken from `get`.
    fn sized(self, get: &mut dyn FnMut(usize) -> Ptr, c: usize, ctx: usize) -> Scratch {
        let sub = c.min(SUB);
        let abatch = c.min(ABATCH);
        let (dots, apart) = (abatch * 16 * TOPN * 4, abatch * 64 * 4096 * 4);
        let part = if c <= 8 { (VT * KX * L * 4).max((VT + 1) * ctx * 4) } else { (c * KX * L * 4).max(64 << 20) };
        let (partp, interp) = (get(part), get(if c <= 8 { dots + apart } else { (c.min(TASKS / KX + 1) * KX).clamp(sub, TASKS).max(TASKS.min(c * KX)) * I * 2 }.max(dots + apart)));
        Scratch {
            st: get(c * 3 * H * 4), xa: get(c * H * 4), xr: get(c * H * if c <= 8 { 4 } else { 2 }), um: get(c * H * if c <= 8 { 4 } else { 2 }), us: get(c * H * if c <= 8 { 4 } else { 2 }), uu: get(c * H * if c <= 8 { 4 } else { 2 }),
            logits: get(c * EXPERTS * 4), lat: get(c * L * 4), inter: interp, part: partp, proj: get(sub * GDIM * if c <= 8 { 4 } else { 2 }), conv: get(sub * 16896 * 2), o: get(sub * 4096 * if c <= 8 { 4 } else { 2 }),
            iq: get(sub * 512 * 4), aq: get(sub * 4096 * 4), aiw: get(sub * 16), list: get(abatch * TOPN * 4), groups: get(1 << 20), tasks: get(c * KX * 4 + 4096),
            score: partp, score_len: part / 4, dots: interp, apart: interp + dots as Ptr, abatch, ..self
        }
    }
    fn size(self, c: usize) -> usize { let mut at = 0usize; self.sized(&mut |n| { at += n.next_multiple_of(4096); 0 }, c, 0); at }
}

/// End positions of recurrent passes. Save the last one or two intermediate
/// states, keeping one buffer for the normal end checkpoint. Attention and
/// expert batches stay whole. All internal boundaries are 128-token aligned.
fn recurrent_steps(t: usize, spare: usize, shared: usize, pos: usize) -> (Vec<usize>, usize) {
    // When revising a long document, a cache hit can leave less than SUB to
    // process. Rebuild the tail checkpoints even on that shorter replay.
    let replay = pos >= SUB && shared > 0 && t >= 384;
    if spare < 2 || (t < SUB && !replay) {
        return ((SUB..t).step_by(SUB).chain([t]).collect(), 0);
    }
    let near = (t - 96) / 128 * 128;
    let mut ends: Vec<usize> = (SUB..near).step_by(SUB).chain([near, t]).collect();
    if spare < 3 { return (ends, 1); }

    let learned = shared / 128 * 128;
    let early = if learned >= 128 && learned < near && near - learned <= SUB {
        // A second edit at the same place can resume just before that edit.
        learned
    } else if near > SUB {
        // Reposition an existing boundary, without adding a recurrent pass.
        ((t - 1024) / 128 * 128).min((near - 1) / SUB * SUB)
    } else {
        return (ends, 1);
    };
    // Only borrow a slot if the whole chunk still fits in one turn of the ring.
    if early.div_ceil(SUB) + 2 > RING { return (ends, 1); }
    ends.retain(|&end| end < early);
    ends.extend([early, near, t]);
    (ends, 2)
}

#[test]
fn tail_boundaries() {
    assert_eq!(recurrent_steps(SUB - 1, 3, 0, 0).1, 0);
    assert_eq!(recurrent_steps(8192, 1, 0, 0).1, 0);
    assert_eq!(recurrent_steps(8192, 2, 0, 0).1, 1);
    assert_eq!(recurrent_steps(1240, 3, 818, 4096), (vec![768, 1024, 1240], 2));
    assert_eq!(recurrent_steps(1240, 3, 818, 0).1, 0);
    for t in 1usize..=16384 {
        for shared in [0, 128, t.saturating_sub(700), t.saturating_sub(129), t] {
            let (ends, save) = recurrent_steps(t, 3, shared, 4096);
            assert!(ends.len() <= RING && save < ends.len());
            assert_eq!(ends.last(), Some(&t));
            let mut from = 0;
            for &end in &ends {
                assert!(from < end && end - from <= SUB && from % 128 == 0);
                from = end;
            }
            if save > 0 { assert!((96..224).contains(&(t - ends[ends.len() - 2]))); }
            if shared == 0 && t > SUB + 223 {
                assert_eq!(save, 2);
                assert!((1024..=SUB + 223).contains(&(t - ends[ends.len() - 3])));
            }
        }
    }
}

/// NemoChonk has no table that could stay on the SSD (see qwen4/graph.rs).
#[derive(Default)]
struct Near;
impl Near { fn new(_: &Model, _: usize) -> Near { Near } }
impl Engine {
    fn share_test(&self) -> Result<String, String> { Err("this model has no kernels that read experts from RAM".into()) }
    fn step_by_step(&self) -> bool { false }
    fn soon(&mut self, _: &[u32]) {}
    fn now(&mut self, _: &[u32]) {}
    fn near_over(&mut self) {}
    fn near_next(&mut self, _: &[u32]) {}
}
impl Engine {
    fn expert_args(&self, _layer: usize, b: &Batch) -> ExpertA { let sc = &self.sc; ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part } }
    /// How the experts of a prompt chunk of `t` tokens run: tokens per group, threads per group, the two kernels.
    fn expert_shape(&self, t: usize) -> (usize, u32, Kernel, Kernel) {
        if t >= WIDE_FROM { (XT_WIDE.0, XT_WIDE.1, self.k.p_expert1_wide, self.k.p_expert2_wide) } else { (XT.0, XT.1, self.k.p_expert1, self.k.p_expert2) }
    }
    fn gemv(&self, m: &Mat, x: Ptr, y: Ptr, t: usize) {
        let (k, per, th) = match m.k { 768 => (self.kt.d_gemv_768, 16, 96), 1536 => (self.kt.d_gemv_1536, 8, 96), 3072 => (self.kt.d_gemv_3072, 4, 96), 4096 => (self.kt.d_gemv_4096, 4, 128), 6144 => (self.kt.d_gemv_6144, 4, 192), 12288 => (self.kt.d_gemv_12288, 4, 384), _ => unreachable!() };
        self.main.launch(k[t - 1], (groups(m.n, per), 1), th, &Gemv { w: m.w, s: m.s, x, y, rows: m.n as i32 });
    }
    fn gemm(&self, m: &Mat, x: Ptr, y: Ptr, t: usize, act: bool) {
        let (g, rows) = hip::tiles(t, m.n);
        self.main.launch(if act { self.k.p_gemm_act } else { self.k.p_gemm }, g, 128, &Gemm { w: m.w, s: m.s, x, y, t: t as i32, k: m.k as i32, n: m.n as i32, rows: rows as i32 });
    }
    /// Update the streams (if u1), then up to two normalized reads.
    fn wide(&self, k: Kernel, t: usize, up: Option<(Ptr, Ptr, &WriteOp)>, o1: Option<(Ptr, &ReadOp)>, o2: Option<(Ptr, &ReadOp)>) {
        let w = up.map_or(WriteOp::default(), |u| *u.2);
        let (a, b) = (o1.map_or(ReadOp::default(), |x| *x.1), o2.map_or(ReadOp::default(), |x| *x.1));
        self.main.launch(k, (t as u32, 1), 256, &Wide {
            st: self.sc.st, u1: up.map_or(0, |u| u.0), u2: up.map_or(0, |u| u.1), n1: a.norm, o1: o1.map_or(0, |x| x.0), n2: b.norm, o2: o2.map_or(0, |x| x.0),
            wr: w.wr, rt: w.rt, r1: a.r, r2: b.r, eps: self.m.eps,
        });
    }
    /// The reads block `b` starts with: mixer input into xa and, for MoE blocks, router input into xr. Past the end: head input.
    fn next_reads<'a>(&self, m: &'a Model, b: usize) -> (Option<(Ptr, &'a ReadOp)>, Option<(Ptr, &'a ReadOp)>) {
        let Some(x) = m.blocks.get(b) else { return (Some((self.sc.xa, &m.head_read)), None) };
        (Some((self.sc.xa, &x.aread)), if let Ffn::Moe(q) = &x.ffn { Some((self.sc.xr, &q.read)) } else { None })
    }
    /// Top-2048 indexer lists for `t` consecutive positions whose scores are in `score`.
    fn top(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, inc: usize, t: usize) {
        let nmax = n0 + inc * (t - 1);
        let mut a = Top { v, hist: self.sc.hist, meta: self.sc.meta, cnt: self.sc.cnt, out, stride: stride as i32, n0: n0 as i32, inc: inc as i32, level: 0 };
        let g = (groups(nmax, 8192), t as u32);
        for level in 0..3 {
            a.level = level;
            self.main.launch(self.k.t_hist, g, 256, &a);
            self.main.launch(self.k.t_pick, (1, t as u32), 32, &a);
        }
        self.main.launch(self.k.t_count, g, 256, &a);
        self.main.launch(self.k.t_emit, g, 256, &a);
    }

    /// The best positions of the `t` tokens of a pass. Up to so many positions, one group per token is quicker than eight launches.
    fn best(&self, v: Ptr, out: Ptr, stride: usize, n0: usize, t: usize) {
        if n0 + t > 32768 { return self.top(v, out, stride, n0, 1, t); }
        self.main.launch(self.k.t_row, (t as u32, 1), 256, &Top { v, hist: 0, meta: 0, cnt: 0, out, stride: stride as i32, n0: n0 as i32, inc: 1, level: 0 });
    }
    /// Where a pass leaves what the draft head wants to see of the model.
    fn for_draft(&self) -> Ptr { self.sc.xa }
    /// The 40 blocks for `n` tokens; their final hidden states land in sc.xa.
    fn graph(&self, ids: Ptr, pos: usize, n: usize) {
        let m = self.m.clone();
        let (k, kt, s, sc) = (self.k, self.kt, self.main, &self.sc);
        let (step, eps, i, tn) = (self.step, m.eps, n - 1, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: m.embed_dev, ids, st: sc.st });
        let (r1, r2) = self.next_reads(&m, 0);
        self.wide(k.d_wide, n, None, r1, r2);
        let mut gi = 0;
        // the routed experts' first layers run in the mixer's launches, see `beside` in nemochonk.cpp
        let beside = FfnA { sw: 0, ss: 0, sx: 0, sy: 0, arena: self.arena, route: sc.route, ex: sc.lat, ey: sc.hid + (VT * I * 4) as Ptr };
        for (b, blk) in m.blocks.iter().enumerate() {
            self.hand_over(b);
            let moe = matches!(blk.ffn, Ffn::Moe(_));
            if let Ffn::Moe(q) = &blk.ffn {
                s.launch(kt.d_router[i], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat });
                s.launch(k.d_route, (tn, 1), 32, &RouteA {
                    logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (q.mi * EXPERTS * 4) as Ptr, route: sc.route,
                    mail: p(self.mails) + (q.mi * VT * 4096) as Ptr, seq: seq_of(step, q.mi), batch: tn,
                });
            }
            match &blk.mixer {
                Mixer::Gdp(g) => {
                    self.gemv(&g.proj, sc.xa, sc.proj, n);
                    let x = GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: (gi * CONV) as Ptr, s: (32 * CONV + gi * SSM) as Ptr, ring: self.ring as i32, t: n as i32, eps };
                    if moe { s.launch(kt.d_gdp_beside[i], (24 + tn * 80, 1), 256, &GdpBeside { g: x, f: beside }); } else { s.launch(k.d_gdp, (24, 1), 256, &x); }
                    self.gemv(&g.out, sc.o, sc.um, n);
                    gi += 1;
                }
                Mixer::Attn(a) => {
                    self.gemv(&a.proj, sc.xa, sc.proj, n);
                    let end = pos + n;
                    let mut t = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 32, stride: end as i32, eps: 1e-6 };
                    if moe { s.launch(kt.d_prep_beside[i], (tn + tn * 80, 1), 256, &PrepBeside { a: t, f: beside }); } else { s.launch(k.d_attn_prep, (tn, 1), 256, &t); }
                    if end > TOPN {
                        s.launch(k.d_idx_norm, (tn, 1), 256, &AttnA { x: sc.xa, nw: a.qw, nb: a.qb_b, y: sc.us, ..t });
                        self.gemv(&a.qb, sc.us, sc.iq, n);
                        s.launch(kt.d_idx_score[i], (groups(end, 128), 1), 32, &AttnA { x: sc.iq, ..t });
                        self.best(sc.score, sc.list, end, pos + 1, n);
                        t.list = sc.list;
                    }
                    let g = groups(end.min(TOPN), 32);
                    s.launch(k.a_dot, (g, tn), 32, &t);
                    s.launch(k.a_soft, (16, tn), 256, &t);
                    s.launch(k.a_val, (g, tn), 32, &t);
                    s.launch(k.d_attn_sum, (16, tn), 256, &t);
                    self.gemv(&a.out, sc.o, sc.um, n);
                }
            }
            let (r1, r2) = self.next_reads(&m, b + 1);
            let xf = sc.xr;
            match &blk.ffn {
                Ffn::None => self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), r1, r2),
                Ffn::Dense(up, down) => {
                    self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    s.launch(kt.d_gemv_3072_act[i], (groups(up.n, 4), 1), 96, &Gemv { w: up.w, s: up.s, x: xf, y: sc.hid, rows: up.n as i32 });
                    self.gemv(down, sc.hid, sc.us, n);
                    self.wide(k.d_wide, n, Some((sc.us, 0, &blk.fwrite)), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.d_wide, n, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    let eh = sc.hid + (VT * I * 4) as Ptr;
                    let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: xf, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: eh };
                    s.launch(kt.d_ffn1[i], (if moe { 1024 } else { 1024 + groups(n * 640, 3) }, 1), 96, &f);
                    s.launch(kt.d_ffn2[i], (768 + tn * 60, 1), 128, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
                    let seq = seq_of(step, q.mi);
                    s.launch(k.d_merge, (tn, 1), 256, &Merge { route: sc.route, part: sc.part, flag: p(self.reply_flags) + (q.mi * 64) as Ptr, cpu: p(self.replies) + (q.mi * VT * L * 4) as Ptr, norm: q.norm, out: sc.conv, seq, eps });
                    self.gemv(&q.up, sc.conv, sc.uu, n);
                    self.wide(k.d_wide, n, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2);
                }
            }
        }
    }
    /// Shows the draft head `n` new pairs: the tokens at `ids` and the hidden states (at `hs`) of the tokens before them.
    /// Only writes its cache and leaves the block input in sc.res.
    fn draft_in(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize) {
        let (k, s, sc, eps, tn) = (self.k, self.main, &self.sc, self.m.eps, n as u32);
        s.launch(k.d_embed, (tn, 1), 96, &Embed { table: self.m.embed_dev, ids, st: sc.st });
        let nm = Norm { x: sc.st, u1: 0, u2: 0, n1: d.e_norm, o1: sc.join, n2: 0, o2: 0, xs: 3 * H as i32, os: 2 * H as i32, eps };
        s.launch(k.m_norm, (tn, 1), 256, &nm);
        s.launch(k.m_norm, (tn, 1), 256, &Norm { x: hs, n1: d.h_norm, o1: sc.join + (H * 4) as Ptr, xs: H as i32, ..nm });
        self.gemv(&d.join, sc.join, sc.res, n);
        s.launch(k.m_norm, (tn, 1), 256, &Norm { x: sc.res, n1: d.attn_norm, o1: sc.na, n2: d.moe.read.norm, o2: sc.nb, xs: H as i32, os: H as i32, ..nm });
        self.gemv(&d.attn.proj, sc.na, sc.proj, n);
        let a = self.draft_attn(d, at, n);
        s.launch(k.d_attn_prep, (tn, 1), 256, &a);
    }
    fn draft_attn(&self, d: &Draft, at: usize, n: usize) -> AttnA {
        let sc = &self.sc;
        AttnA { x: sc.proj, kv: sc.dkv + KV_BLOCK as Ptr, q: sc.aq, iw: sc.aiw, nw: d.attn.kw, nb: d.attn.kb, y: sc.o, score: 0, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: (at % SEEN) as i32, t: n as i32, chunk: 32, stride: 0, eps: 1e-6 }
    }
    /// One guess: takes in `n` pairs, then puts the most likely token after the last one at `out` and into `host`.
    /// The hidden state that led to it goes to sc.dh. Nothing here touches the model's own state.
    fn draft_step(&self, d: &Draft, ids: Ptr, hs: Ptr, n: usize, at: usize, out: Ptr, host: Ptr, mail: Ptr) {
        self.draft_in(d, ids, hs, n, at);
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, self.m.eps);
        let row = |p: Ptr, w: usize| p + ((n - 1) * w * 4) as Ptr;
        let keys = (at + n).min(SEEN);
        let a = AttnA { q: row(sc.aq, 4096), pos: keys as i32 - 1, t: 1, ..self.draft_attn(d, 0, 1) };
        let g = groups(keys, 32);
        s.launch(k.a_dot, (g, 1), 32, &a);
        s.launch(k.a_soft, (16, 1), 256, &a);
        s.launch(k.a_val, (g, 1), 32, &a);
        s.launch(k.d_attn_sum, (16, 1), 256, &a);
        self.gemv(&d.attn.out, sc.o, sc.um, 1);
        let q = &d.moe;
        s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: row(sc.nb, H), logits: sc.logits, lat: sc.lat });
        s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table + (MOE * EXPERTS * 4) as Ptr, route: sc.route, mail, seq: 0, batch: 1 });
        let nm = Norm { x: row(sc.res, H), u1: sc.um, u2: 0, n1: d.ffn_norm, o1: sc.na, n2: 0, o2: 0, xs: H as i32, os: H as i32, eps };
        s.launch(k.m_norm, (1, 1), 256, &nm);
        let eh = sc.hid + (VT * I * 4) as Ptr;
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.na, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: eh };
        s.launch(self.kt.d_ffn1[0], (1024 + groups(640, 3), 1), 96, &f);
        s.launch(self.kt.d_ffn2[0], (768 + 60, 1), 128, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: eh, ey: sc.part, ..f });
        s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps });
        self.gemv(&q.up, sc.conv, sc.uu, 1);
        s.launch(k.m_norm, (1, 1), 256, &Norm { u1: sc.us, u2: sc.uu, n1: d.norm, o1: sc.dh, ..nm });
        self.gemv(&Mat { n: SHORT, ..self.m.head }, sc.dh, sc.vocab, 1);
        s.launch(k.s_max, ((SHORT / 4096) as u32, 1), 256, &SampleA { logits: sc.vocab, red: sc.red, list: 0, token: 0, out: 0, seq: 0, mode: 1, top_k: 0, inv_temp: 1.0, top_p: 1.0, min_p: 0.0, u: [0.0; ROWS] });
        let ga = Guess { logits: sc.vocab, red: sc.red, token: out, host, n: (SHORT / 4096) as i32 };
        s.launch(k.m_sum, ((SHORT / 4096) as u32, 1), 256, &ga);
        s.launch(k.m_pick, (1, 1), 1, &ga);
    }
    /// Guesses up to `most` tokens after `input`, going on while the chance that all of them are right is good enough.
    /// Returns where the pass finds [input, guesses], and the guesses with the draft head's own confidence.
    fn draft(&mut self, input: u32, most: usize) -> (Ptr, Vec<(u32, f32)>) {
        let m = self.m.clone();
        let d = m.draft.as_ref().unwrap();
        let c = self.new_pairs(input);
        let gid = self.sc.token + 64;
        self.main.launch(self.k.d_token, (1, 1), 1, &TokenA { token: gid, v: input });
        let (mut out, mut all) = (vec![], 1.0);
        for i in 0..most {
            let (ids, hs, c, at) = if i == 0 { (p(self.h_ids), self.last_h, c, self.pairs) } else { (gid + (i * 4) as Ptr, self.sc.dh, 1, self.pairs + c + i - 1) };
            let host = unsafe { &*(self.guess_at(i) as *const [AtomicU32; 2]) };
            host[0].store(u32::MAX, Release);
            self.draft_step(d, ids, hs, c, at, gid + (i * 4 + 4) as Ptr, p(self.guess_at(i)), p(self.mails) + ((MOE * VT + i) * 4096) as Ptr);
            self.flush();
            spin(|| host[0].load(Acquire) != u32::MAX);
            let (tok, prob) = (host[0].load(Acquire), f32::from_bits(host[1].load(Acquire)));
            all *= self.trust[i][bin(prob)];
            if all < self.opt.bar && i > 0 { break; }
            out.push((tok, prob));
            if all < self.opt.bar * 1.6 { break; } // the next one would hardly pass
        }
        self.pairs += c;
        (gid, out)
    }
    /// Before a pass with guesses from the text: the draft head still has to see the pairs of the last pass.
    fn draft_catch_up(&mut self, input: u32) {
        if self.last_n == 0 { return; }
        let (m, c) = (self.m.clone(), self.new_pairs(input));
        self.draft_in(m.draft.as_ref().unwrap(), p(self.h_ids), self.last_h, c, self.pairs);
        self.pairs += c;
    }
    /// Times every decode kernel: many launches back to back, so launch and barrier overhead is included once each.
    fn profile_decode(&mut self) {
        let m = self.m.clone();
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, m.eps);
        let (g, gb) = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some((*g, b)) } else { None }).unwrap();
        let a = m.blocks.iter().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(*a) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(*q) } else { None }).unwrap();
        let (du, dd) = m.blocks.iter().find_map(|b| if let Ffn::Dense(u, d) = &b.ffn { Some((*u, *d)) } else { None }).unwrap();
        let route: [u32; 31] = std::array::from_fn(|i| if i == 0 || i >= 21 { 0 } else { 1 });
        let mut route = route;
        { let c = self.svc.cache.lock().unwrap(); let mut r = (0..c.0.slots.len()).filter(|&x| c.0.slots[x] >= 0); for x in &mut route[21..31] { *x = r.next().unwrap() as u32 * 37 % 4000 + 100; } }
        s.copy_h2d(sc.route, route.as_ptr() as *const u8, 124);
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
        let f = FfnA { sw: q.s1.w, ss: q.s1.s, sx: sc.xr, sy: sc.hid, arena: self.arena, route: sc.route, ex: sc.lat, ey: sc.hid + 16384 };
        let half = (maths::W_NIB + maths::W_SCL) * KX;
        let at = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: 0, pos: 4095, t: 1, chunk: 32, stride: 4096, eps: 1e-6 };
        t("wide", 69, 0, &|| self.wide(k.d_wide, 1, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("router (gate + down)", 28, q.down.bytes() + 512 * H * 4, &|| s.launch(self.kt.d_router[0], (128 + 192, 1), 96, &Router { gate: q.gate, dw: q.down.w, ds: q.down.s, x: sc.xr, logits: sc.logits, lat: sc.lat }));
        t("route + mail", 28, 0, &|| s.launch(k.d_route, (1, 1), 32, &RouteA { logits: sc.logits, bias: q.bias, lat: sc.lat, table: self.table, route: sc.route + 1024, mail: p(self.mails) + (MOE * VT * 4096 - 4096) as Ptr, seq: 0, batch: 1 }));
        t("GDP projection", 32, g.proj.bytes(), &|| self.gemv(&g.proj, sc.xa, sc.proj, 1));
        t("GDP recurrence", 32, 0, &|| s.launch(k.d_gdp, (24, 1), 256, &GdpA { x: sc.proj, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, out: sc.o, st: self.state, c: 0, s: (32 * CONV) as Ptr, ring: 0, t: 1, eps }));
        t("GDP output", 32, g.out.bytes(), &|| self.gemv(&g.out, sc.o, sc.um, 1));
        t("experts + shared, layer 1", 28, q.s1.bytes() + half, &|| s.launch(self.kt.d_ffn1[0], (1024 + 214, 1), 96, &f));
        t("experts + shared, layer 2", 28, q.s2.bytes() + half, &|| s.launch(self.kt.d_ffn2[0], (768 + 60, 1), 128, &FfnA { sw: q.s2.w, ss: q.s2.s, sx: sc.hid, sy: sc.us, ex: sc.hid + 16384, ey: sc.part, ..f }));
        t("merge", 28, 0, &|| s.launch(k.d_merge, (1, 1), 256, &Merge { route: sc.route, part: sc.part, flag: 0, cpu: 0, norm: q.norm, out: sc.conv, seq: 0, eps }));
        t("latent up", 28, q.up.bytes(), &|| self.gemv(&q.up, sc.conv, sc.uu, 1));
        t("attention projection", 8, a.proj.bytes(), &|| self.gemv(&a.proj, sc.xa, sc.proj, 1));
        t("attention output", 8, a.out.bytes(), &|| self.gemv(&a.out, sc.o, sc.um, 1));
        t("indexer score + top 2048", 8, 0, &|| { s.launch(self.kt.d_idx_score[0], (32, 1), 32, &AttnA { x: sc.iq, ..at }); self.top(sc.score, sc.list, 4096, 4096, 1, 1); });
        t("dot + softmax + values", 8, 0, &|| { s.launch(k.a_dot, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.a_soft, (16, 1), 256, &at); s.launch(k.a_val, (64, 1), 32, &AttnA { list: sc.list, ..at }); s.launch(k.d_attn_sum, (16, 1), 256, &at); });
        t("dense up", 4, du.bytes(), &|| s.launch(self.kt.d_gemv_3072_act[0], (groups(du.n, 4), 1), 96, &Gemv { w: du.w, s: du.s, x: sc.xr, y: sc.hid, rows: du.n as i32 }));
        t("dense down", 4, dd.bytes(), &|| self.gemv(&dd, sc.hid, sc.us, 1));
        t("output head", 1, m.head.bytes(), &|| self.gemv(&m.head, sc.xa, sc.vocab, 1));
        if let Some(d) = &m.draft { t("draft head, one guess", 0, 0, &|| self.draft_step(d, p(self.h_ids), sc.xa, 1, 2048, sc.token + 68, p(self.guess_at(0)), p(self.mails) + (MOE * VT * 4096) as Ptr)); }
        println!("sum {:.2} ms per token", total / 1000.0);
        self.bandwidth();
    }

    /// Times the prefill kernels on a full mixer pass (2048 tokens) or chunk.
    pub fn profile_prefill(&mut self) {
        self.reset();
        self.prompt_room(2 * SUB);
        let m = self.m.clone();
        let (k, s, sc, eps) = (self.k, self.main, &self.sc, m.eps);
        let (g, gb) = m.blocks.iter().find_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some((*g, b)) } else { None }).unwrap();
        let a = m.blocks.iter().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(*a) } else { None }).unwrap();
        let q = m.blocks.iter().find_map(|b| if let Ffn::Moe(q) = &b.ffn { Some(*q) } else { None }).unwrap();
        let (du, dd) = m.blocks.iter().find_map(|b| if let Ffn::Dense(u, d) = &b.ffn { Some((*u, *d)) } else { None }).unwrap();
        let n = SUB;
        let mut total = 0.0;
        // `times`: passes of 2048 tokens for a 4096-token prompt
        let mut t = |name: &str, times: usize, macs: f64, f: &dyn Fn()| {
            f(); s.sync();
            let t0 = Instant::now();
            for _ in 0..4 { f(); }
            s.sync();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 4.0;
            total += us * times as f64;
            println!("{name:28} {us:8.0} us x {times:3} = {:7.1} ms  {:5.1} T mult-adds/s", us * times as f64 / 1000.0, macs / us / 1e6);
        };
        let mac = |m: &Mat| (m.k * m.n * n) as f64;
        t("wide", 69 * 2, 0.0, &|| self.wide(k.p_wide, n, Some((sc.um, 0, &gb.awrite)), Some((sc.xa, &gb.aread)), Some((sc.xr, &gb.aread))));
        t("gate", 56, (n * 512 * H * 2) as f64, &|| s.launch(k.p_gate, (4, groups(n, 128)), 256, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: n as i32 }));
        t("latent down", 56, mac(&q.down), &|| self.gemm(&q.down, sc.xr, sc.lat, n, false));
        t("route", 56, 0.0, &|| s.launch(k.p_route, (n as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) }));
        t("GDP projection", 64, mac(&g.proj), &|| self.gemm(&g.proj, sc.xa, sc.proj, n, false));
        let z = (32 * CONV) as Ptr;
        let x = PGdp { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: self.state[1], conv_out: self.state[2], ssm_in: self.state[1] + z, ssm_out: self.state[2] + z, o: sc.o, t: n as i32, eps, prep: sc.inter };
        t("GDP convolution", 64, 0.0, &|| s.launch(k.p_conv, (66, groups(n, CONV_T)), 256, &x));
        t("GDP recurrence", 64, 0.0, &|| { s.launch(k.p_gdp_blocks, (24, groups(n, 16)), 64, &x); s.launch(k.p_gdp_scan, (24, 4), 128, &x); });
        t("GDP norm", 64, 0.0, &|| s.launch(k.p_gdp_norm, (24, n as u32), 32, &x));
        t("GDP output", 64, mac(&g.out), &|| self.gemm(&g.out, sc.o, sc.um, n, false));
        t("attention, all of it", 16, 0.0, &|| self.attention(&a, sc.xa, sc.um, 2048, n));
        t("shared expert 1", 56, mac(&q.s1), &|| self.gemm(&q.s1, sc.xr, sc.inter, n, true));
        t("shared expert 2", 56, mac(&q.s2), &|| self.gemm(&q.s2, sc.inter, sc.us, n, false));
        t("latent up", 56, mac(&q.up), &|| self.gemm(&q.up, sc.lat, sc.uu, n, false));
        t("dense up", 8, mac(&du), &|| self.gemm(&du, sc.xr, sc.inter, n, true));
        t("dense down", 8, mac(&dd), &|| self.gemm(&dd, sc.inter, sc.us, n, false));
        // 160 experts with 128 tokens each = 20480 pairs = one chunk of 2048
        for (name, wide, each) in [("routed experts, 128 each", false, 128), ("  128 tokens per group", true, 128), ("routed experts, 40 each", false, 40), ("  128 tokens per group", true, 40)] {
            let shape = self.expert_shape(if wide { usize::MAX } else { 0 });
            let mut w = Lists { hg: self.h_groups, ht: self.h_tasks, ng: 0, nt: 0, g0: 0, t0: 0, cap: TASKS, per: shape.0, batches: vec![] };
            let mut i = 0u32;
            for e in 0..160 { let v: Vec<u32> = (0..each).map(|_| { i += 1; (i - 1) % (n * KX) as u32 }).collect(); w.add(&v, self.slot(30 + e * 7), None); }
            w.close(None);
            s.copy_h2d(sc.groups, self.h_groups as *const u8, w.ng * 16);
            s.copy_h2d(sc.tasks, self.h_tasks as *const u8, w.nt * 4);
            s.sync();
            {
                t(name, if wide || each < 128 { 0 } else { 56 }, w.nt as f64 * (2 * I * L) as f64, &|| for b in &w.batches {
                    let x = ExpertA { groups: sc.groups + (b.g0 * 16) as Ptr, tasks: sc.tasks + (b.t0 * 4) as Ptr, lat: sc.lat, inter: sc.inter, part: sc.part };
                    s.launch(shape.2, (XG.0, (b.g1 - b.g0) as u32), shape.1, &x);
                    s.launch(shape.3, (XG.1, (b.g1 - b.g0) as u32), shape.1, &x);
                });
            }
        }
        t("merge", 56, 0.0, &|| s.launch(k.p_merge, (n as u32, 1), 256, &PMerge { wts: p(self.h_wts), on_gpu: p(self.h_on), part: sc.part, cpu: 0, norm: q.norm, out: sc.lat, eps }));
        println!("sum {:.2} s for 4096 tokens = {:.0} tok/s", total / 1e6, 4096.0 / total * 1e6);
        self.main.sync();
        self.sc = self.small;
        self.fit_kv(1);
        self.reset();
    }
    /// Streaming speed over weights that do not fit the GPU's cache.
    pub fn bandwidth(&self) {
        let s = self.main;
        let run = |name: &str, list: &[Mat]| {
            let bytes: usize = list.iter().map(|m| m.bytes()).sum();
            let mut best = f64::MAX;
            for _ in 0..6 {
                s.sync();
                let t = Instant::now();
                for m in list { self.gemv(m, self.sc.xa, self.sc.vocab, 1); }
                s.record(self.ev[7]);
                s.sync();
                best = best.min(t.elapsed().as_secs_f64());
            }
            println!("{name:44} {:6.0} MB {:6.0} GB/s", bytes as f64 / 1e6, bytes as f64 / best / 1e9);
        };
        let mats: Vec<Mat> = self.m.blocks.iter().filter_map(|b| if let Mixer::Gdp(g) = &b.mixer { Some(g.proj) } else { None }).collect();
        run("all GDP projections, one after another", &mats);
        run("output head", &[self.m.head]);
        let h = self.m.head;
        let cut = |base: Ptr, n: usize| -> Vec<Mat> { (0..n).map(|i| { let w = base + (i * 18432 * 3264) as Ptr; Mat { w, s: w + (18432 * 3072) as Ptr, k: 3072, n: 18432 } }).collect() };
        run("output head memory, as 14 matrices", &cut(h.w, 14));
        for g in [0, self.arena_len / 4, self.arena_len / 2] { run(&format!("expert arena at {:.1} GiB, as 14 matrices", g as f64 / (1u64 << 30) as f64), &cut(self.arena + g as Ptr, 14)); }
    }
    /// After `feed`: scores every position for the last attention layer again and compares the GPU's choice of 2048 with a
    /// plain sort, and the scores with ones computed here from the cached keys.
    pub fn verify_indexer(&self) -> Result<String, String> {
        let n = self.tokens.len();
        if n <= TOPN { return Ok("context too short for the indexer".into()); }
        let sc = &self.sc;
        let a = self.m.blocks.iter().rev().find_map(|b| if let Mixer::Attn(a) = &b.mixer { Some(a) } else { None }).unwrap();
        self.main.sync();
        self.main.launch(self.kt.d_idx_score[0], (groups(n, 128), 1), 32, &AttnA { x: sc.iq, kv: self.kv_end, q: 0, iw: sc.aiw, nw: 0, nb: 0, y: 0, score: sc.score, list: 0, dots: 0, part: 0, layer: a.layer as i32, pos: n as i32 - 1, t: 1, chunk: 32, stride: n as i32, eps: 1e-6 });
        self.best(sc.score, sc.list, n, n, 1);
        self.main.sync();
        let get = |p: Ptr, bytes: usize| { let mut v = vec![0u32; bytes / 4]; self.main.copy_d2h(v.as_mut_ptr() as *mut u8, p, bytes); self.main.sync(); v };
        let f = |v: Vec<u32>| v.into_iter().map(f32::from_bits).collect::<Vec<f32>>();
        let score = f(get(sc.score, n * 4));
        let list = get(sc.list, TOPN * 4);
        let mut want: Vec<u32> = (0..n as u32).collect();
        want.sort_by(|&x, &y| score[y as usize].total_cmp(&score[x as usize]).then(x.cmp(&y)));
        want.truncate(TOPN);
        want.sort();
        if want != list { return Err(format!("the GPU's 2048 positions differ from a plain sort in {} places", want.iter().zip(&list).filter(|(a, b)| a != b).count())); }
        let (q, w) = (f(get(sc.iq, 2048)), f(get(sc.aiw, 16)));
        let mut worst = 0f32;
        let step = (n / 400).max(1);
        for j in (0..n).step_by(step) {
            let at = self.kv_end - ((j / KV_POS + 1) * KV_BLOCK) as Ptr + (a.layer * KV_POS * 1280 + KV_POS * 1024 + j % KV_POS * 256) as Ptr;
            let k: Vec<f32> = get(at, 256).iter().flat_map(|&x| [x as u16, (x >> 16) as u16]).map(crate::gguf::f16_to_f32).collect();
            let s: f32 = (0..4).map(|h| w[h] * (0..128).map(|i| q[h * 128 + i] * k[i]).sum::<f32>().max(0.0)).sum();
            worst = worst.max((s - score[j]).abs());
        }
        let top = score.iter().copied().fold(f32::MIN, f32::max);
        Ok(format!("the 2048 chosen of {n} positions match a plain sort exactly (from {} to {}); scores recomputed on the CPU differ by at most {worst:.1e} (best score {top:.2})", list[0], list[TOPN - 1]))
    }

    /// Puts what the picture reader saw where the embeddings of the pictures' tokens would be, in a chunk from `pos` on.
    fn place_pictures(&self, pos: usize, t: usize) {
        let rows = t.next_multiple_of(SUB).min(self.opt.chunk) / 2; // fit into sc.um
        for (at, p) in &self.pictures {
            let (mut i, end) = (pos.max(*at), (pos + t).min(at + p.tokens()));
            while i < end {
                let n = rows.min(end - i);
                let seen = &p.seen().expect("read before the prompt")[(i - at) * H..];
                self.main.sync(); // the piece before has left sc.um
                self.main.copy_h2d(self.sc.um, seen.as_ptr() as _, n * H * 4);
                #[repr(C)] #[derive(Clone, Copy)] struct Put { x: Ptr, st: Ptr }
                self.main.launch(self.k.v_put, (n as u32, 1), 256, &Put { x: self.sc.um, st: self.sc.st + ((i - pos) * 3 * H * 4) as Ptr });
                i += n;
            }
        }
    }
    /// After a conversation came back from RAM: nothing more to do.
    fn restored(&self) {}
    /// Its positions simply count on, pictures or not.
    fn turned(&mut self) {}
    fn chunk(&mut self, ids: &[u32], shared: usize) {
        let m = self.m.clone();
        let t = ids.len();
        let pos = self.tokens.len();
        let k = self.k;
        let s = self.main;
        let eps = m.eps;
        for (i, &id) in ids.iter().enumerate() { unsafe { *self.h_ids.add(i) = word(id) }; }
        s.launch(k.d_embed, (t as u32, 1), 96, &Embed { table: m.embed_dev, ids: p(self.h_ids), st: self.sc.st });
        self.place_pictures(pos, t);
        let (r1, r2) = self.next_reads(&m, 0);
        self.wide(k.p_wide, t, None, r1, r2);
        let ring0 = self.ring;
        let spare = if self.opt.tail_checkpoint && self.last_chunk && self.pictures.is_empty() {
            self.spare.len()
        } else { 0 };
        let (ends, save) = recurrent_steps(t, spare, shared, pos);
        let recurrent = ends.len();
        // At most a full turn of the ring. Each layer has its own slice of
        // each state and reads its input before the last step can reuse it.
        debug_assert!(recurrent <= RING);
        let mut gi = 0;
        let host0 = Instant::now();
        self.stamp("");
        for (b, blk) in m.blocks.iter().enumerate() {
            let mut seq = 0;
            if let Ffn::Moe(q) = &blk.ffn {
                let sc = &self.sc;
                s.launch(k.p_gate, (4, groups(t, 128)), 256, &Gate { gate: q.gate, x: sc.xr, y: sc.logits, t: t as i32 });
                self.stamp("gate");
                self.gemm(&q.down, sc.xr, sc.lat, t, false);
                self.stamp("squeeze for the experts");
                s.launch(k.p_route, (t as u32, 1), 32, &PRoute { logits: sc.logits, bias: q.bias, ids: p(self.h_route), wts: p(self.h_wts) });
                self.stamp("route");
                self.lat_to_ram(t);
                self.stamp("lat_to_ram");
                seq = self.signal();
                self.flush();
            }
            let sc = &self.sc;
            let gdp = matches!(blk.mixer, Mixer::Gdp(_));
            let subs = if gdp { recurrent } else { t.div_ceil(SUB) };
            for j in 0..subs {
                let (o, n) = if gdp {
                    let start = if j == 0 { 0 } else { ends[j - 1] };
                    (start, ends[j] - start)
                } else { (j * SUB, SUB.min(t - j * SUB)) };
                let x = sc.xa + (o * H * 2) as Ptr;
                let um = sc.um + (o * H * 2) as Ptr;
                match &blk.mixer {
                    Mixer::Gdp(g) => {
                        self.gemm(&g.proj, x, sc.proj, n, false);
                        self.stamp("linear attention, projection");
                        let (from, to) = (self.state[(ring0 + j) % RING], self.state[(ring0 + j + 1) % RING]);
                        let (c, z) = ((gi * CONV) as Ptr, (32 * CONV + gi * SSM) as Ptr);
                        let a = PGdp { x: sc.proj, c: sc.conv, conv: g.conv, a: g.a, dt: g.dt, norm: g.norm, conv_in: from + c, conv_out: to + c, ssm_in: from + z, ssm_out: to + z, o: sc.o, t: n as i32, eps, prep: sc.inter };
                        s.launch(k.p_conv, (66, groups(n, CONV_T)), 256, &a);
                        self.stamp("linear attention, convolution");
                        match prompt_kind() {
                            Prompt::Tiles => { s.launch(k.p_gdp_blocks, (24, groups(n, 16)), 64, &a); s.launch(k.p_gdp_scan, (24, 4), 128, &a); }
                            Prompt::Fp32 => s.launch(k.p_gdp, (24, 16), 32, &a),
                            Prompt::Exact => s.launch(k.p_gdp_exact, (24, 64), 32, &a),
                        }
                        self.stamp("linear attention, recurrence");
                        s.launch(k.p_gdp_norm, (24, n as u32), 32, &a);
                        self.stamp("linear attention, norm");
                        self.gemm(&g.out, sc.o, um, n, false);
                        self.stamp("linear attention, output");
                    }
                    Mixer::Attn(a) => { self.attention(a, x, um, pos + o, n); self.stamp("attention"); }
                }
            }
            if gdp { gi += 1; }
            let (r1, r2) = self.next_reads(&m, b + 1);
            let sc = &self.sc;
            let xf = sc.xr;
            match &blk.ffn {
                Ffn::None => self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), r1, r2),
                Ffn::Dense(up, down) => {
                    self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    for o in (0..t).step_by(SUB) {
                        let n = SUB.min(t - o);
                        self.gemm(up, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.gemm(down, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.wide(k.p_wide, t, Some((sc.us, 0, &blk.fwrite)), r1, r2);
                }
                Ffn::Moe(q) => {
                    self.wide(k.p_wide, t, Some((sc.um, 0, &blk.awrite)), Some((xf, &blk.fread)), None);
                    self.stamp("wide");
                    for o in (0..t).step_by(TASKS) {
                        let n = TASKS.min(t - o);
                        self.gemm(&q.s1, xf + (o * H * 2) as Ptr, sc.inter, n, true);
                        self.stamp("shared expert, up");
                        self.gemm(&q.s2, sc.inter, sc.us + (o * H * 2) as Ptr, n, false);
                    }
                    self.stamp("shared expert, down");
                    self.flush();
                    let cpu = self.experts(q.mi, t, seq);
                    self.stamp("waiting for the CPU's experts");
                    let sc = &self.sc;
                    s.launch(k.p_merge, (t as u32, 1), 256, &PMerge { wts: p(self.h_wts), on_gpu: p(self.h_on), part: sc.part, cpu: if cpu { p(self.h_cpu) } else { 0 }, norm: q.norm, out: sc.lat, eps });
                    self.stamp("merge");
                    self.gemm(&q.up, sc.lat, sc.uu, t, false);
                    self.stamp("up from the experts");
                    self.wide(k.p_wide, t, Some((sc.us, sc.uu, &blk.fwrite)), r1, r2);
                }
            }
            self.stamp(if matches!(blk.ffn, Ffn::Dense(..)) { "dense" } else { "wide" });
            if b % 8 == 7 { self.flush(); }
            #[cfg(target_os = "linux")]
            if let Some(pacer) = &mut self.hotspot { pacer.tick(s); }
        }
        self.ring = (ring0 + recurrent) % RING;
        let t1 = Instant::now();
        s.sync();
        self.times[4] += t1.elapsed().as_secs_f64();
        // KV is already in place. Save in increasing order before decode reuses these slots.
        for j in recurrent - 1 - save..recurrent - 1 {
            self.mark_at(pos + ends[j], (ring0 + j + 1) % RING, false);
        }
        self.report_stamps(t, host0.elapsed().as_secs_f64());
        let svc = self.svc.clone();
        let g = svc.cache.lock().unwrap();
        self.push_table(&g.0);
    }

    fn attention(&self, a: &Attn, x: Ptr, um: Ptr, pos: usize, n: usize) {
        let (k, s, sc) = (self.k, self.main, &self.sc);
        self.gemm(&a.proj, x, sc.proj, n, false);
        let end = pos + n;
        let base = AttnA { x: sc.proj, kv: self.kv_end, q: sc.aq, iw: sc.aiw, nw: a.kw, nb: a.kb, y: sc.o, score: sc.score, list: 0, dots: sc.dots, part: sc.apart, layer: a.layer as i32, pos: pos as i32, t: n as i32, chunk: 64, stride: end as i32, eps: 1e-6 };
        s.launch(k.p_attn_prep, (n as u32, 1), 256, &base);
        if end > TOPN {
            s.launch(k.p_idx_norm, (n as u32, 1), 256, &AttnA { x, nw: a.qw, nb: a.qb_b, y: um, ..base }); // um is free until the output
            self.gemm(&a.qb, um, sc.iq, n, false);
        }
        self.stamp("attention, projections");
        let batch = sc.abatch.min(sc.score_len / end).max(1);
        let tiles = prompt_kind() == Prompt::Tiles;
        for o in (0..n).step_by(batch) {
            let c = batch.min(n - o);
            let last = pos + o + c;
            let off = |b: Ptr, per: usize| b + (o * per) as Ptr;
            let mut t = AttnA { q: off(sc.aq, 4096 * 4), iw: off(sc.aiw, 16), y: off(sc.o, 4096 * 2), pos: (pos + o) as i32, t: c as i32, ..base };
            if last > TOPN {
                let x = AttnA { x: off(sc.iq, 1024), ..t };
                if tiles {
                    s.launch(k.p_idx_tiles, (groups(last, 16), 1), 32, &x);
                    s.launch(k.t_row, (c as u32, 1), 256, &Top { v: sc.score, hist: 0, meta: 0, cnt: 0, out: sc.list, stride: end as i32, n0: (pos + o + 1) as i32, inc: 1, level: 0 });
                } else {
                    s.launch(k.p_idx_score, (groups(last, 128), c as u32), 32, &x);
                    self.top(sc.score, sc.list, end, pos + o + 1, 1, c);
                }
                t.list = sc.list;
                self.stamp("attention, search");
            }
            let g = (groups(last.min(TOPN), 64), c as u32);
            if prompt_kind() == Prompt::Exact { s.launch(k.p_attn_exact, (16, c as u32), 256, &t); continue; }
            s.launch(if tiles { k.p_dot_tiles } else { k.a_dot }, g, 32, &t);
            self.stamp("attention, keys");
            s.launch(k.a_soft, (16, c as u32), 256, &t);
            s.launch(k.a_val, g, 32, &t);
            s.launch(k.p_attn_sum, (16, c as u32), 256, &t);
            self.stamp("attention, softmax and values");
        }
        self.gemm(&a.out, sc.o, um, n, false);
    }

    /// After a chunk of the prompt (`ids[at..at + t]`): the final hidden states of all its tokens go to sc.xa.
    fn hidden(&self, t: usize) { self.wide(self.k.d_wide, t, None, Some((self.sc.xa, &self.m.head_read)), None); }
    /// Shows the draft head the pairs `from..to` of a chunk whose hidden states are in sc.xa, on the matrix units. Only their keys and
    /// values count. The buffers of the routed experts are free by then; rows of sc.st before `to` are overwritten.
    fn many_pairs(&mut self, d: &Draft, from: usize, to: usize) {
        #[repr(C)] #[derive(Clone, Copy)] struct Many { x: Ptr, w: Ptr, y: Ptr, xs: i32, ys: i32, eps: f32 }
        const N: usize = 256;
        let (k, s, sc, eps, h) = (self.k, self.main, self.sc, self.m.eps, H as i32);
        let (x, y) = (sc.part, sc.part + (N * 2 * H * 2) as Ptr);
        let z = y + (N * H * 2) as Ptr;
        let mut i = from;
        while i < to {
            let n = N.min(self.opt.chunk).min(to - i).min(SEEN - self.pairs % SEEN); // its cache is a ring of SEEN pairs
            s.launch(k.d_embed, (n as u32, 1), 96, &Embed { table: self.m.embed_dev, ids: p(self.h_ids) + (i * 4 + 4) as Ptr, st: sc.st });
            s.launch(k.m_norm_many, (n as u32, 1), 256, &Many { x: sc.st, w: d.e_norm, y: x, xs: 3 * h, ys: 2 * h, eps });
            s.launch(k.m_norm_many, (n as u32, 1), 256, &Many { x: sc.xa + (i * H * 4) as Ptr, w: d.h_norm, y: x + (H * 2) as Ptr, xs: h, ys: 2 * h, eps });
            self.gemm(&d.join, x, y, n, false);
            s.launch(k.m_norm_half, (n as u32, 1), 256, &Many { x: y, w: d.attn_norm, y: z, xs: h, ys: h, eps });
            self.gemm(&d.attn.proj, z, sc.proj, n, false);
            s.launch(k.p_attn_prep, (n as u32, 1), 256, &self.draft_attn(d, self.pairs, n));
            self.pairs += n;
            i += n;
        }
    }
    /// After a chunk of the prompt: the draft head sees its last pairs.
    fn prompt_pairs(&mut self, ids: &[u32], at: usize, t: usize) {
        if let Some(d) = &self.m.clone().draft {
            // the draft head sees the last SEEN pairs of the prompt
            self.wide(self.k.d_wide, t, None, Some((self.sc.xa, &self.m.head_read)), None);
            let st = ids.len().saturating_sub(SEEN).max(at) - at;
            self.many_pairs(d, st, t - 1);
            if at + t == ids.len() {
                let r = &self.m.head_read;
                self.main.launch(self.k.d_wide, (1, 1), 256, &Wide { st: self.sc.st + ((t - 1) * 3 * H * 4) as Ptr, u1: 0, u2: 0, n1: r.norm, o1: self.small.xa, n2: 0, o2: 0, wr: [0.0; 3], rt: [0.0; 3], r1: r.r, r2: [0.0; 3], eps: self.m.eps });
                (self.last_h, self.last_n) = (self.small.xa, 1);
            }
            self.main.sync();
        }
    }
}
