// Top-N, drawing tokens, and the small helpers of the engine.
#pragma once
#include "gemv.h"

// ================================================================ exact top-N of up to 1M floats, N <= 2048
// Radix select in three digit passes (11 + 11 + 10 bits), then an order-preserving emit: the list comes out sorted by
// index, with ties at the threshold going to the lower index, so it is the same every run.
// Row t has (n0 + t * inc) / DIV values. A row with at most N values emits 0..n-1.
struct TopArgs { const f32* v; u32* hist; u32* meta; u32* cnt; i32* out; i32 stride, n0, inc, level; };
#define TB 8192                                            // values per workgroup
DEV u32 okey(f32 f) { const u32 u = as_u32(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
DEV int lshift(int level) { return level == 0 ? 21 : level == 1 ? 10 : 0; }

template <int N, int DIV> DEV void t_hist_(const TopArgs& a) {
    LDS u32 hb[2048];
    const int t = gidy(), l = tid(), n = (a.n0 + t * a.inc) / DIV;
    const int j0 = gid() * TB;
    if (n <= N || j0 >= n) return;
    for (int i = l; i < 2048; i += 256) hb[i] = 0;
    barrier();
    const int sh = lshift(a.level);
    const u32 mask = a.level == 0 ? 0u : ~0u << lshift(a.level - 1), pre = a.level == 0 ? 0u : a.meta[t * 4];
    const u32 dm = a.level == 2 ? 1023 : 2047;
    const f32* v = a.v + (i64)t * a.stride + j0;
#pragma unroll 4
    for (int i = l; i < TB; i += 256) {
        if (j0 + i >= n) break;
        const u32 k = okey(v[i]);
        if ((k & mask) == pre) __atomic_fetch_add(&hb[(k >> sh) & dm], 1u, __ATOMIC_RELAXED);
    }
    barrier();
    u32* g = a.hist + (i64)t * 2048;
    for (int i = l; i < 2048; i += 256) if (hb[i]) __atomic_fetch_add(&g[i], hb[i], __ATOMIC_RELAXED);
}
// Finds the digit that holds the Nth largest value; clears the histogram for the next pass. meta = {prefix, remaining}
template <int N, int DIV> DEV void t_pick_(const TopArgs& a) {
    LDS u32 grp[32];
    LDS u32 sel[2];
    LDS u32 bins[64];
    const int t = gidy(), l = tid();
    if ((a.n0 + t * a.inc) / DIV <= N) return;
    u32* g = a.hist + (i64)t * 2048;
    u32 b[64], s = 0;                                      // lane l owns bins 2047 - 64 l downwards
#pragma unroll
    for (int i = 0; i < 64; ++i) { b[i] = g[2047 - l * 64 - i]; s += b[i]; }
#pragma unroll
    for (int i = 0; i < 64; ++i) g[2047 - l * 64 - i] = 0;
    grp[l] = s;
    barrier();
    if (l == 0) {
        u32 rem = a.level == 0 ? N : a.meta[t * 4 + 1];
        int i = 0;
        while (i < 31 && grp[i] < rem) rem -= grp[i++];
        sel[0] = i; sel[1] = rem;
    }
    barrier();
    if (l == (int)sel[0])
#pragma unroll
        for (int i = 0; i < 64; ++i) bins[i] = b[i];
    barrier();
    if (l == 0) {
        u32 rem = sel[1];
        int i = 0;
        while (i < 63 && bins[i] < rem) rem -= bins[i++];
        const u32 digit = 2047 - sel[0] * 64 - i;
        a.meta[t * 4] = (a.level == 0 ? 0u : a.meta[t * 4]) | digit << lshift(a.level);
        a.meta[t * 4 + 1] = rem;                           // after the last pass: how many ties to keep
    }
}
template <int N, int DIV> DEV void t_count_(const TopArgs& a) {
    LDS u32 r[8][2];
    const int t = gidy(), l = tid(), n = (a.n0 + t * a.inc) / DIV, j0 = gid() * TB;
    if (n <= N || j0 >= n) return;
    const u32 th = a.meta[t * 4];
    const f32* v = a.v + (i64)t * a.stride + j0;
    u32 gt = 0, eq = 0;
#pragma unroll 4
    for (int i = l; i < TB; i += 256) {
        if (j0 + i >= n) break;
        const u32 k = okey(v[i]);
        gt += k > th; eq += k == th;
    }
    gt += xmask<1>(gt); gt += xmask<2>(gt); gt += xmask<4>(gt); gt += xmask<8>(gt); gt += swap16(gt);
    eq += xmask<1>(eq); eq += xmask<2>(eq); eq += xmask<4>(eq); eq += xmask<8>(eq); eq += swap16(eq);
    if ((l & 31) == 0) { r[l >> 5][0] = gt; r[l >> 5][1] = eq; }
    barrier();
    if (l == 0) {
        gt = eq = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) { gt += r[i][0]; eq += r[i][1]; }
        a.cnt[((i64)t * 128 + gid()) * 2] = gt;
        a.cnt[((i64)t * 128 + gid()) * 2 + 1] = eq;
    }
}
template <int N, int DIV> DEV void t_emit_(const TopArgs& a) {
    LDS u32 c[256][2];
    const int t = gidy(), l = tid(), n = (a.n0 + t * a.inc) / DIV, g = gid(), j0 = g * TB;
    i32* out = a.out + (i64)t * N;
    if (n <= N) {
        if (g == 0) for (int i = l; i < n; i += 256) out[i] = i;
        return;
    }
    if (j0 >= n) return;
    const u32 th = a.meta[t * 4], ties = a.meta[t * 4 + 1];
    const f32* v = a.v + (i64)t * a.stride + j0 + l * (TB / 256);   // contiguous run per thread: keeps index order
    u32 gm = 0, em = 0;
#pragma unroll 8
    for (int i = 0; i < TB / 256; ++i) {
        if (j0 + l * (TB / 256) + i >= n) break;
        const u32 k = okey(v[i]);
        gm |= (u32)(k > th) << i; em |= (u32)(k == th) << i;
    }
    c[l][0] = __builtin_popcount(gm);
    c[l][1] = __builtin_popcount(em);
    barrier();
    u32 gt = 0, eq = 0;
    if (gm | em) {
        const u32* cnt = a.cnt + (i64)t * 256;
        for (int i = 0; i < g; ++i) { gt += cnt[i * 2]; eq += cnt[i * 2 + 1]; }
        for (int i = 0; i < l; ++i) { gt += c[i][0]; eq += c[i][1]; }
    }
    for (u32 m = gm | em; m; m &= m - 1) {
        const int i = __builtin_ctz(m);
        const u32 at = gt + (eq < ties ? eq : ties);
        if (gm >> i & 1) { out[at] = j0 + l * (TB / 256) + i; ++gt; }
        else { if (eq < ties) out[at] = j0 + l * (TB / 256) + i; ++eq; }
    }
}

// All of the above for one row in one group of 256 threads: the same list in one launch instead of eight.
DEV u32 before(u32& sum) {                                 // the sum over the lower lanes of the wave; `sum` becomes that of all 32
    const int lane = tid() & 31;
    u32 pre = 0, o;
    o = xmask<1>(sum); if (lane & 1) pre += o; sum += o;
    o = xmask<2>(sum); if (lane & 2) pre += o; sum += o;
    o = xmask<4>(sum); if (lane & 4) pre += o; sum += o;
    o = xmask<8>(sum); if (lane & 8) pre += o; sum += o;
    o = swap16(sum); if (lane & 16) pre += o; sum += o;
    return pre;
}
template <int N> DEV void top_row(const f32* v, i32* out, int n) {
    LDS u32 hb[2048];
    LDS u32 sel[2];
#ifdef NEMO_TOP_CACHE
    // At most 4096 consecutive positions per lane at 1M context.
    // A lane that fills up can still scan its original run below.
    LDS u32 saved[NEMO_TOP_CACHE][256];
    LDS u32 c[8][2];
    u32 count = 0, base = 0;
#else
    LDS u32 c[256][2];
#endif
    const int l = tid();
    if (n <= N) { for (int i = l; i < n; i += 256) out[i] = i; return; }
    const int run = ((n + 255) / 256 + 15) & ~15, i0 = l * run, i1 = i0 + run < n ? i0 + run : n;   // this thread's values, a contiguous run
    u32 pre = 0, rem = N;
#pragma unroll 1
    for (int level = 0; level < 3; ++level) {
#pragma unroll
        for (int i = l; i < 2048; i += 256) hb[i] = 0;
        barrier();
        const int sh = lshift(level);
        const u32 mask = level == 0 ? 0u : ~0u << lshift(level - 1), dm = level == 2 ? 1023 : 2047;
#ifdef NEMO_TOP_CACHE
        if (level == 2) {
            // Only the low ten bits remain. Bucket 1024 denotes any
            // key above this entire bin, so the exact rank within it
            // cannot matter. Preserve every candidate's original index.
            base = pre;
#pragma unroll 1
            for (int i = i0; i < i1; i += 16) {
                u32 k[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
                for (int j = 0; j < 16; ++j) if (i + j < n && k[j] >= base) {
                    const u32 digit = k[j] - base;
                    if (digit < 1024) __atomic_fetch_add(&hb[digit], 1u, __ATOMIC_RELAXED);
                    if (count < NEMO_TOP_CACHE)
                        saved[count][l] = ((digit < 1024 ? digit : 1024u) << 12) | (u32)(i + j - i0);
                    ++count;
                }
            }
        } else
#endif
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            u32 k[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
            for (int j = 0; j < 16; ++j) if (i + j < n && (k[j] & mask) == pre) __atomic_fetch_add(&hb[(k[j] >> sh) & dm], 1u, __ATOMIC_RELAXED);
        }
        barrier();
        if (l < 32) {                                      // the 64 bins, from the top, that hold the Nth largest value
            u32 s = 0;
#pragma unroll
            for (int i = 0; i < 64; ++i) s += hb[2047 - l * 64 - i];
            u32 all = s;
            const u32 p = before(all);
            if (p < rem && p + s >= rem) { sel[0] = l; sel[1] = rem - p; }
        }
        barrier();
        const u32 first = 2047 - sel[0] * 64, r = sel[1];
        barrier();
        if (l < 32) {                                      // the bin
            const u32 b0 = hb[first - 2 * l], b1 = hb[first - 2 * l - 1];
            u32 all = b0 + b1;
            const u32 p = before(all);
            if (p < r && p + b0 >= r) { sel[0] = first - 2 * l; sel[1] = r - p; }
            else if (p + b0 < r && p + b0 + b1 >= r) { sel[0] = first - 2 * l - 1; sel[1] = r - p - b0; }
        }
        barrier();
        pre |= sel[0] << sh; rem = sel[1];
        barrier();
    }
    // pre = the Nth largest value, rem = how many equal to it are kept
    u32 gt = 0, eq = 0;
#ifdef NEMO_TOP_CACHE
    const bool cached = count <= NEMO_TOP_CACHE && run <= 4096;
    const u32 cutoff = pre - base;
    if (cached) {
#pragma unroll 1
        for (u32 j = 0; j < count; ++j) {
            const u32 digit = saved[j][l] >> 12;
            gt += digit > cutoff; eq += digit == cutoff;
        }
    } else
#endif
#pragma unroll 1
    for (int i = i0; i < i1; i += 16) {
        u32 k[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
        for (int j = 0; j < 16; ++j) if (i + j < n) { gt += k[j] > pre; eq += k[j] == pre; }
    }
    u32 gw = gt, ew = eq;
    const u32 gp = before(gw), ep = before(ew);            // over the lower lanes; now the sums of the whole wave
    if ((l & 31) == 0) { c[l >> 5][0] = gw; c[l >> 5][1] = ew; }
    barrier();
    u32 g = gp, e = ep;
#pragma unroll
    for (int w = 0; w < 8; ++w) if (w < l >> 5) { g += c[w][0]; e += c[w][1]; }
#ifdef NEMO_TOP_CACHE
    if (cached) {
#pragma unroll 1
        for (u32 j = 0; j < count; ++j) {
            const u32 value = saved[j][l], digit = value >> 12, idx = i0 + (value & 4095u);
            if (digit > cutoff) { out[g + (e < rem ? e : rem)] = idx; ++g; }
            else if (digit == cutoff) { if (e < rem) out[g + e] = idx; ++e; }
        }
        return;
    }
#endif
    if (gt | eq)
#pragma unroll 1
        for (int i = i0; i < i1; i += 16) {
            u32 k[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) k[j] = okey(v[i + j < n ? i + j : n - 1]);
#pragma unroll
            for (int j = 0; j < 16; ++j) if (i + j < n) {
                if (k[j] > pre) { out[g + (e < rem ? e : rem)] = i + j; ++g; }
                else if (k[j] == pre) { if (e < rem) out[g + e] = i + j; ++e; }
            }
        }
}
KERNEL WG(256) void t_row(TopArgs a) { top_row<2048>(a.v + (i64)gid() * a.stride, a.out + (i64)gid() * 2048, a.n0 + (int)gid() * a.inc); }

#define TOP(p, N, DIV)                                                     \
    KERNEL WG(256) void p##_hist(TopArgs a) { t_hist_<N, DIV>(a); }        \
    KERNEL WG(32) void p##_pick(TopArgs a) { t_pick_<N, DIV>(a); }         \
    KERNEL WG(256) void p##_count(TopArgs a) { t_count_<N, DIV>(a); }      \
    KERNEL WG(256) void p##_emit(TopArgs a) { t_emit_<N, DIV>(a); }
TOP(t, 2048, 1)

// ================================================================ sampling
#define CAND 2048                                          // candidates of the sorted nucleus
struct Out { volatile u32 seq; u32 token; u32 overflow; f32 max_logit; };
// All tokens of a pass at once: row t of the launch draws the successor of token t.
#define VOCAB_ROW 262144                                   // LOGITS in graph.rs
struct SampleArgs {
    const f32* logits; f32* red; const i32* list; u32* token; Out* out;
    u32 seq; i32 mode, top_k; f32 inv_temp, top_p, min_p, u[8];
};
DEV void own_row(SampleArgs& a) {
    const int t = gidy();
    a.logits += (i64)t * VOCAB_ROW; a.red += t * 512; a.list += t * 2048; a.token += t;
    a.out = (Out*)((char*)a.out + t * 64);
    a.u[0] = a.u[t];
}
// Repetition penalties, before anything is drawn. Each entry: token (top bit: also divide by `rep`), amount to subtract.
// Row t has n[t] entries, ENTRIES apart.
#define ENTRIES 65536                                      // PENALIZED in engine.rs
struct AdjustArgs { f32* logits; const u32* list; i32 n[8]; f32 rep; };
KERNEL WG(64) void s_adjust(AdjustArgs a) {
    const int t = gidy(), i = gid() * 64 + tid();
    if (i >= a.n[t]) return;
    a.logits += (i64)t * VOCAB_ROW; a.list += (i64)t * ENTRIES * 2;
    const u32 e = a.list[i * 2];
    f32* l = a.logits + (e & 0x7FFFFFFFu);
    f32 v = *l;
    if (e >> 31) v = v > 0 ? v / a.rep : v * a.rep;
    *l = v - as_f32(a.list[i * 2 + 1]);
}
DEV void block_max(const f32* logits, f32* red) {
    LDS f32 r[8]; LDS u32 ri[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f; u32 mi = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const u32 j = g * 4096 + i * 256 + l; const f32 v = logits[j]; if (v > m) { m = v; mi = j; } }
    auto mg = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > m || (f == m && oi < mi)) { m = f; mi = oi; } };
    mg(xmask<1>(as_u32(m)), xmask<1>(mi)); mg(xmask<2>(as_u32(m)), xmask<2>(mi)); mg(xmask<4>(as_u32(m)), xmask<4>(mi));
    mg(xmask<8>(as_u32(m)), xmask<8>(mi)); mg(swap16(as_u32(m)), swap16(mi));
    if ((l & 31) == 0) { r[l >> 5] = m; ri[l >> 5] = mi; }
    barrier();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[i] > m || (r[i] == m && ri[i] < mi)) { m = r[i]; mi = ri[i]; }
        red[g * 4] = m;
        ((u32*)red)[g * 4 + 1] = mi;
    }
}
KERNEL WG(256) void s_max(SampleArgs a) {
    block_max(a.logits + (i64)gidy() * VOCAB_ROW, a.red + gidy() * 512);
}
DEV u32 rnd(u32 x, u32 y, u32 z) {                         // pcg3d hash
    x = x * 1664525u + 1013904223u; y = y * 1664525u + 1013904223u; z = z * 1664525u + 1013904223u;
    x += y * z; y += z * x; z += x * y;
    x ^= x >> 16; y ^= y >> 16; z ^= z >> 16;
    x += y * z; y += z * x; z += x * y;
    return x;
}
// Full-vocabulary sampling (no top-k, top-p = 1) by the Gumbel-max trick: exact, no sort. red[64 + g] = {key, token}
KERNEL WG(256) void s_gum(SampleArgs a) {
    own_row(a);
    LDS f32 r[8]; LDS u32 ri[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f;
    for (int i = 0; i < 64; ++i) m = a.red[i * 4] > m ? a.red[i * 4] : m;
    f32 b = -3.4e38f; u32 bi = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const u32 j = g * 4096 + i * 256 + l;
        const f32 z = (a.logits[j] - m) * a.inv_temp;
        const f32 w = ((f32)rnd(j, 0x9E3779B9u, as_u32(a.u[0])) + 0.5f) * 2.3283062e-10f;
        const f32 k = z - __ocml_log_f32(-__ocml_log1p_f32(w < 0.99999994f ? -w : -0.99999994f));
        if (__ocml_exp_f32(z) >= a.min_p && k > b) { b = k; bi = j; }
    }
    auto mg = [&](u32 o, u32 oi) { const f32 f = as_f32(o); if (f > b || (f == b && oi < bi)) { b = f; bi = oi; } };
    mg(xmask<1>(as_u32(b)), xmask<1>(bi)); mg(xmask<2>(as_u32(b)), xmask<2>(bi)); mg(xmask<4>(as_u32(b)), xmask<4>(bi));
    mg(xmask<8>(as_u32(b)), xmask<8>(bi)); mg(swap16(as_u32(b)), swap16(bi));
    if ((l & 31) == 0) { r[l >> 5] = b; ri[l >> 5] = bi; }
    barrier();
    if (l == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) if (r[i] > b) { b = r[i]; bi = ri[i]; }
        a.red[(64 + g) * 4] = b;
        ((u32*)a.red)[(64 + g) * 4 + 1] = bi;
    }
}
KERNEL WG(256) void s_sum(SampleArgs a) {                  // red[g].z = sum of exp((logit - max) / T)
    own_row(a);
    LDS f32 r[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f;
    for (int i = 0; i < 64; ++i) m = a.red[i * 4] > m ? a.red[i * 4] : m;
    f32 s = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) s += __ocml_exp_f32((a.logits[g * 4096 + i * 256 + l] - m) * a.inv_temp);
    s = lane_sum<32>(s);
    if ((l & 31) == 0) r[l >> 5] = s;
    barrier();
    if (l == 0) { s = 0; for (int i = 0; i < 8; ++i) s += r[i]; a.red[g * 4 + 2] = s; }
}
// Sorts the 2048 best logits, applies top-k / top-p / min-p and draws with the host-supplied uniform number u.
// If the nucleus is larger than 2048 tokens it says so (overflow) and the host redraws from the full logits.
KERNEL WG(256) void s_pick(SampleArgs a) {
    own_row(a);
    LDS f32 v[CAND]; LDS u32 id[CAND];
    const int l = tid();
    u32 tok = 0, over = 0;
    f32 m = -3.4e38f, z = 0;
    if (l == 0) for (int i = 0; i < 64; ++i) {
        if (a.red[i * 4] > m) { m = a.red[i * 4]; tok = ((const u32*)a.red)[i * 4 + 1]; }
        z += a.red[i * 4 + 2];
    }
    if (a.mode == 2 && l == 0) {
        f32 b = -3.4e38f;
        for (int i = 64; i < 128; ++i) if (a.red[i * 4] > b) { b = a.red[i * 4]; tok = ((const u32*)a.red)[i * 4 + 1]; }
    }
    if (a.mode == 0) {                                     // 0 = sorted nucleus, 1 = greedy, 2 = full vocabulary
#pragma unroll
        for (int i = 0; i < 8; ++i) { const u32 j = a.list[l + i * 256]; id[l + i * 256] = j; v[l + i * 256] = a.logits[j]; }
        barrier();
        for (int k = 2; k <= CAND; k <<= 1)                // bitonic, descending; equal logits: lower id first
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int q = l; q < CAND / 2; q += 256) {
                    const int x = (q & ~(j - 1)) * 2 + (q & (j - 1));
                    const int y = j == k >> 1 ? x ^ (k - 1) : x + j;
                    const f32 p = v[x], r = v[y];
                    const u32 pi = id[x], ri = id[y];
                    if (r > p || (r == p && ri < pi)) { v[x] = r; v[y] = p; id[x] = ri; id[y] = pi; }
                }
                barrier();
            }
        if (l == 0) {
            const int lim = a.top_k > 0 && a.top_k < CAND ? a.top_k : CAND;
            f32 cum = 0;
            int n = 0;
            bool cut = a.top_k > 0 && a.top_k <= CAND;
            while (n < lim) {
                const f32 p = __ocml_exp_f32((v[n] - m) * a.inv_temp);
                if (p < a.min_p) { cut = true; break; }
                cum += p; ++n;
                if (cum >= a.top_p * z) { cut = true; break; }
            }
            over = !cut;
            f32 r = a.u[0] * cum;
            int i = 0;
            for (; i < n - 1; ++i) { r -= __ocml_exp_f32((v[i] - m) * a.inv_temp); if (r < 0) break; }
            tok = id[i];
        }
    }
    if (l == 0) {
        *a.token = tok;
        a.out->token = tok; a.out->overflow = over; a.out->max_logit = m;
        __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
        host_store(&a.out->seq, a.seq);
    }
}
// Puts a host-chosen token where the next step reads it.
struct TokenArgs { u32* token; u32 v; };
KERNEL WG(1) void d_token(TokenArgs a) { *a.token = a.v; }

// Plain copy, n bytes (a multiple of 4096), e.g. page-locked host memory -> VRAM inside the main stream.
struct CopyArgs { void* dst; const void* src; };
KERNEL WG(256) void d_copy(CopyArgs a) {
    const u64 i = (u64)gid() * 256 + tid();
    ((u32x4*)a.dst)[i] = ((const u32x4*)a.src)[i];
}
struct FlagArgs { u32* flag; u32 v; };
struct StampArgs { u64* out; };
KERNEL WG(1) void d_stamp(StampArgs a) { *(volatile u64*)a.out = __builtin_readsteadycounter(); }
KERNEL WG(1) void d_flag(FlagArgs a) {
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.flag, a.v);
}
// In-stream update of the residency table, so every token sees one consistent table.
struct TableArgs { i32* table; u32 n; u32 pad; u32 idx[32]; i32 val[32]; };
KERNEL WG(32) void d_table(TableArgs a) {
    const u32 i = tid();
    if (i < a.n) a.table[a.idx[i]] = a.val[i];
}

// ================================================================ a draft head's guess: the best token and its probability
struct GuessArgs { const f32* logits; f32* red; u32* token; u32* host; i32 n; };
// Both the short MTP head and the full DFlash2 head have a compact
// stride of n groups of 4096 logits. Each row has its own reduction.
KERNEL WG(256) void m_max(GuessArgs a) {
    block_max(a.logits + gidy()*a.n*4096, a.red + gidy()*512);
}
KERNEL WG(256) void m_sum(GuessArgs a) {
    a.logits += gidy()*a.n*4096;
    a.red += gidy()*512;
    LDS f32 r[8];
    const int g = gid(), l = tid();
    f32 m = -3.4e38f, z = 0;
    for (int i = 0; i < a.n; ++i) m = a.red[i * 4] > m ? a.red[i * 4] : m;
#pragma unroll
    for (int i = 0; i < 16; ++i) z += __ocml_exp_f32(a.logits[g * 4096 + i * 256 + l] - m);
    z = lane_sum<32>(z);
    if ((l & 31) == 0) r[l >> 5] = z;
    barrier();
    if (l == 0) {
        z = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) z += r[i];
        a.red[g * 4 + 2] = z;
    }
}
// The best token: to the next draft step, and with its probability to the host.
KERNEL WG(1) void m_pick(GuessArgs a) {
    a.red += gidy()*512;
    a.token += gidy();
    a.host += gidy()*16;
    f32 m = -3.4e38f, z = 0; u32 tok = 0;
    for (int i = 0; i < a.n; ++i) { z += a.red[i * 4 + 2]; if (a.red[i * 4] > m) { m = a.red[i * 4]; tok = ((const u32*)a.red)[i * 4 + 1]; } }
    *a.token = tok;
    a.host[1] = as_u32(1.0f / z);
    __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "");
    host_store(a.host, tok);
}
