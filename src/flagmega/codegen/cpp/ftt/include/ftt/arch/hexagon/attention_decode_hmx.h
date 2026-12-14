/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Paged-attention decode partials of one token on HMX (Hexagon v73 / v79 / v81), for long contexts: per KV head,
// the G query heads that share it are the rows of small matrix products over the context, in chunks of CH keys:
//   S^T = K Q^T            K rows as HMX activation tiles (rows interleaved in pairs, no transpose), Q^T as weights
//   rows = transpose(S^T)  FP32 per-head score rows on HVX, then the online softmax in FP32
//   O_chunk = P V          P (FP16) as activation tiles, V rows as weight tiles
//   O = corr O + O_chunk   in FP32
// The result is paged_attention_partial's state of the whole context (one context shard):
//   max = max_t s_t,  sum = sum_t exp(s_t - max),  acc = sum_t exp(s_t - max) v_t,  s_t = (q . k_t) * scale.
// Q, P and the HMX accumulators are FP16 (as the prefill path); scores, softmax and O are FP32.
//
// On Hexagon v79/v81 (8 MB VTCM, 8 HVX contexts + dedicated HMX):
//   - Adaptive CH (up to 1024 for kv<=2, 512 for kv<=4) cuts pool barriers and O updates by 2x-4x.
//   - HVX-vectorized Q^T packing with pre-scaled Q*scale eliminates scalar setup overhead and per-chunk scaling.
//   - Single hmx_lock() held across the chunk loop (with volatile VTCM drain probe) eliminates per-chunk lock overhead.
//   - L2-bypass 2D UDMA (bypass=true) streams long KV histories directly DDR -> VTCM without thrashing L2.
//   - 4-vector batched hvx_exp_n<4> accelerates online softmax in phase_b.
#include <ftt/arch/hexagon/attention_hvx.h>
#include <ftt/arch/hexagon/attention_prefill_hmx.h>

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX)

namespace attention_decode {

constexpr unsigned MAX_GROUP = 32;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
constexpr unsigned DEPTH = 4;
#else
constexpr unsigned DEPTH = 3;
#endif
constexpr uint32_t TILE = hmx_tile_bytes;

template <unsigned CH> struct layout {
    static constexpr unsigned NG = CH / 32;
    uint32_t qt, kbuf, kslot, vbuf, vslot, sbuf, pbuf, obuf, rows, ostate, mstate, stage, stage_part, end;
    layout(unsigned head_dim, unsigned kv_heads, unsigned group) {
        const unsigned dt = head_dim / 32;
        qt = 0;                                         // [kv][dt] Q^T weight tiles
        kbuf = qt + kv_heads * dt * TILE;               // [slot][kv][NG][dt] K activation tiles
        kslot = kv_heads * NG * dt * TILE;
        vbuf = kbuf + 2 * kslot;                        // [slot][kv][dt][NG] V weight tiles
        vslot = kv_heads * dt * NG * TILE;
        sbuf = vbuf + 2 * vslot;                        // [kv][NG] S^T tiles
        pbuf = sbuf + kv_heads * NG * TILE;             // [kv][NG] P activation tiles
        obuf = pbuf + kv_heads * NG * TILE;             // [kv][dt] O_chunk tiles
        rows = obuf + kv_heads * dt * TILE;             // [kv][group][CH] FP32 score rows
        ostate = rows + kv_heads * group * CH * 4;      // [kv][group][head_dim] FP32 O
        mstate = ostate + kv_heads * group * head_dim * 4;  // 3 x [kv][group] vectors: m, l, corr
        stage = mstate + 3 * kv_heads * group * 128;    // per pool part: DEPTH x (32 K rows, 32 V rows)
        stage_part = DEPTH * 2 * 32 * head_dim * 2;
        end = stage + pool_parts * stage_part;
    }
};

template <int HeadDim, unsigned CH, class KeyRow> struct job {
    KeyRow key_row;  // key_row(kv_head, token): the key row (its value row at + value_offset)
    int64_t value_offset, length;
    unsigned kv_heads, group;
    float scale;
    bool prescaled;
    const float *head_scale;
    uint8_t *base, *work;
    uint32_t cfg;
    const layout<CH> *l;
    int64_t chunk, chunks;
    unsigned s_ready;
    alignas(64) unsigned stage0_done;
    alignas(64) unsigned s_done;
    alignas(64) unsigned tr_done;
    alignas(64) unsigned p_done;
    alignas(64) unsigned o_done;
    // Ring staging (v73): each chunk's K and V rows of a KV head in one 2D UDMA transfer each, into raw slot c % 2,
    // issued two chunks ahead by the part owning the head (kv % parts), so the transfers run under the other phases.
    bool ring = false;
    bool bypass = false;  // ring transfers past L2 (the call wrote the data cache back first)
    uint32_t raw = 0, raw_slot = 0;
};

// Zero-stack pruned 32x32 transpose for small GQA groups (group <= 2: Qwen3-1.7B; group <= 4: Qwen3.5-4B):
// drops unused upper head columns at each vshuff stage (31/36 shuffles vs 80, peak 16 regs, ZERO stack spills!).
inline void transpose_s_tile(const HVX_Vector *t, float *rows, unsigned group, unsigned ch_stride, unsigned g) {
    if (group <= 2) {
        HVX_Vector s0[16];
        for (unsigned p = 0; p < 8; ++p) {
            const HVX_VectorPair lo = Q6_Wsf_vcvt_Vhf(t[p]);
            const HVX_VectorPair hi = Q6_Wsf_vcvt_Vhf(t[p + 8]);
            s0[2 * p]     = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -4));
            s0[2 * p + 1] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(hi), Q6_V_hi_W(lo), -4));
        }
        HVX_Vector s1[8];
        for (unsigned i = 0; i < 8; ++i) s1[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(s0[i + 8], s0[i], -4));
        HVX_Vector s2[4];
        for (unsigned i = 0; i < 4; ++i) s2[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(s1[i + 4], s1[i], -4));
        HVX_Vector s3[2];
        for (unsigned i = 0; i < 2; ++i) s3[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(s2[i + 2], s2[i], -4));
        const HVX_VectorPair out = Q6_W_vshuff_VVR(s3[1], s3[0], -4);
        *reinterpret_cast<HVX_Vector *>(rows + 0 * ch_stride + g * 32) = Q6_V_lo_W(out);
        if (group > 1) *reinterpret_cast<HVX_Vector *>(rows + 1 * ch_stride + g * 32) = Q6_V_hi_W(out);
        return;
    }
    if (group <= 4) {
        HVX_Vector s0[16];
        for (unsigned p = 0; p < 8; ++p) {
            const HVX_VectorPair lo = Q6_Wsf_vcvt_Vhf(t[p]);
            const HVX_VectorPair hi = Q6_Wsf_vcvt_Vhf(t[p + 8]);
            s0[2 * p]     = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(hi), Q6_V_lo_W(lo), -4));
            s0[2 * p + 1] = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_hi_W(hi), Q6_V_hi_W(lo), -4));
        }
        HVX_Vector s1[8];
        for (unsigned i = 0; i < 8; ++i) s1[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(s0[i + 8], s0[i], -4));
        HVX_Vector s2[4];
        for (unsigned i = 0; i < 4; ++i) s2[i] = Q6_V_lo_W(Q6_W_vshuff_VVR(s1[i + 4], s1[i], -4));
        const HVX_VectorPair w0 = Q6_W_vshuff_VVR(s2[2], s2[0], -4);
        const HVX_VectorPair w1 = Q6_W_vshuff_VVR(s2[3], s2[1], -4);
        const HVX_VectorPair o01 = Q6_W_vshuff_VVR(Q6_V_lo_W(w1), Q6_V_lo_W(w0), -4);
        const HVX_VectorPair o23 = Q6_W_vshuff_VVR(Q6_V_hi_W(w1), Q6_V_hi_W(w0), -4);
        *reinterpret_cast<HVX_Vector *>(rows + 0 * ch_stride + g * 32) = Q6_V_lo_W(o01);
        *reinterpret_cast<HVX_Vector *>(rows + 1 * ch_stride + g * 32) = Q6_V_hi_W(o01);
        *reinterpret_cast<HVX_Vector *>(rows + 2 * ch_stride + g * 32) = Q6_V_lo_W(o23);
        if (group > 3) *reinterpret_cast<HVX_Vector *>(rows + 3 * ch_stride + g * 32) = Q6_V_hi_W(o23);
        return;
    }
    HVX_Vector r[32];
    for (unsigned p = 0; p < 16; ++p) {
        const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[p]);
        r[2 * p] = Q6_V_lo_W(w);
        r[2 * p + 1] = Q6_V_hi_W(w);
    }
    gdn_chunk::transpose32(r);
    for (unsigned h = 0; h < group; ++h) *reinterpret_cast<HVX_Vector *>(rows + h * ch_stride + g * 32) = r[h];
}

constexpr unsigned RING_HEADS = 8;  // KV heads per part at most (2 transfers each, 2 chunks in flight: 32 ring slots)
struct ring_pending {
    udma_descriptor *d[2][RING_HEADS][2];
};
alignas(128) inline ring_pending g_ring_pending[pool_parts];

inline udma_descriptor *stage_rows_n(udma_ring &r, const void *src, void *dst, unsigned row_bytes, unsigned src_stride,
                                     unsigned nrows, bool bypass) {
    if (!r.tail) r.tail = &r.descriptors[udma_ring_size - 1];
    udma_descriptor *x = &r.descriptors[r.next++ % udma_ring_size];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;  // 2D; past L2 only when the data cache was written back (KV rows are written by HVX stores)
    x->src_bypass = bypass ? 1 : 0;
    x->src = src;
    x->dst = dst;
    x->row_size = row_bytes;
    x->nrows = nrows;
    x->src_stride = src_stride;
    x->dst_stride = row_bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

// Chunk c's rows of the part's KV heads: one K and one V transfer per head into raw slot c % 2.
template <int HeadDim, unsigned CH, class KeyRow>
inline void ring_issue(const job<HeadDim, CH, KeyRow> &j, int64_t c, unsigned part, unsigned parts) {
    if (c >= j.chunks) return;
    constexpr unsigned row_bytes = HeadDim * 2;
    const int64_t c0 = c * CH, rows = j.length - c0 < int64_t(CH) ? j.length - c0 : int64_t(CH);
    udma_ring &ring = attention_prefill::g_attn_rings[part];
    for (unsigned kv = part, k = 0; kv < j.kv_heads; kv += parts, ++k) {
        const auto *r0 = reinterpret_cast<const char *>(j.key_row(kv, c0));
        const unsigned stride = rows > 1 ? unsigned(reinterpret_cast<const char *>(j.key_row(kv, c0 + 1)) - r0) : row_bytes;
        uint8_t *dst = j.work + j.raw + unsigned(c % 2) * j.raw_slot + kv * 2 * CH * row_bytes;
        g_ring_pending[part].d[c % 2][k][0] = stage_rows_n(ring, r0, dst, row_bytes, stride, unsigned(rows), j.bypass);
        g_ring_pending[part].d[c % 2][k][1] =
            stage_rows_n(ring, r0 + j.value_offset * 2, dst + CH * row_bytes, row_bytes, stride, unsigned(rows), j.bypass);
    }
}

// Chunk c's rows of the part's KV heads (raw slot c % 2) into tile slot c % 2, as stage_chunk writes them.
template <int HeadDim, unsigned CH, class KeyRow>
inline void ring_shuffle(const job<HeadDim, CH, KeyRow> &j, int64_t c, unsigned part, unsigned parts) {
    constexpr unsigned NG = CH / 32;
    constexpr unsigned V = HeadDim / 64, DT = HeadDim / 32, row_bytes = HeadDim * 2;
    const layout<CH> &L = *j.l;
    const unsigned slot = unsigned(c % 2);
    const int64_t c0 = c * CH;
    for (unsigned kv = part, k = 0; kv < j.kv_heads; kv += parts, ++k) {
        udma_wait(g_ring_pending[part].d[slot][k][0]);
        udma_wait(g_ring_pending[part].d[slot][k][1]);
        uint8_t *rk = j.work + j.raw + slot * j.raw_slot + kv * 2 * CH * row_bytes, *rv = rk + CH * row_bytes;
        for (unsigned g = 0; g < NG; ++g) {
            const int64_t t0 = c0 + 32 * g;
            if (t0 >= j.length) break;
            uint8_t *kb = rk + g * 32 * row_bytes, *vb = rv + g * 32 * row_bytes;
            if (t0 + 32 > j.length)  // rows past the context: zero, no NaN in the products
                for (int64_t t = j.length - t0; t < 32; ++t)
                    for (unsigned m = 0; m < V; ++m) {
                        reinterpret_cast<HVX_Vector *>(kb + t * row_bytes)[m] = Q6_V_vzero();
                        reinterpret_cast<HVX_Vector *>(vb + t * row_bytes)[m] = Q6_V_vzero();
                    }
            uint8_t *kd = j.work + L.kbuf + slot * L.kslot + (kv * NG + g) * DT * TILE;
            uint8_t *vd = j.work + L.vbuf + slot * L.vslot + kv * DT * NG * TILE;
            const HVX_Vector *kr = reinterpret_cast<const HVX_Vector *>(kb), *vr = reinterpret_cast<const HVX_Vector *>(vb);
            for (unsigned p = 0; p < 16; ++p)
                for (unsigned m = 0; m < V; ++m) {
                    const HVX_VectorPair wk = Q6_W_vshuff_VVR(kr[(2 * p + 1) * V + m], kr[2 * p * V + m], -2);
                    const HVX_VectorPair wv = Q6_W_vshuff_VVR(vr[(2 * p + 1) * V + m], vr[2 * p * V + m], -2);
                    reinterpret_cast<HVX_Vector *>(kd + (2 * m) * TILE)[p] = Q6_V_lo_W(wk);
                    reinterpret_cast<HVX_Vector *>(kd + (2 * m + 1) * TILE)[p] = Q6_V_hi_W(wk);
                    reinterpret_cast<HVX_Vector *>(vd + ((2 * m) * NG + g) * TILE)[p] = Q6_V_lo_W(wv);
                    reinterpret_cast<HVX_Vector *>(vd + ((2 * m + 1) * NG + g) * TILE)[p] = Q6_V_hi_W(wv);
                }
        }
    }
}

// Per pool part: UDMA transfers of the next chunk's first items issued at the end of the previous staging, so they
// run while the HMX products and the softmax do (chunk1: their chunk + 1, 0 none). Trivial and zero-initialized: the
// DSP library has no C++ runtime for guarded dynamic initialization.
struct pending {
    int64_t chunk1;
    unsigned issued;
    udma_descriptor *dk[DEPTH], *dv[DEPTH];
};
alignas(128) inline pending g_pending[pool_parts];

// Keys [CH c, CH (c + 1)) of every KV head into tile slot c % 2: per item (KV head, group of 32 keys) the K and V rows
// copied to the part's VTCM stage by UDMA (DEPTH items in flight), rows past the context zeroed, then each pair of
// rows interleaved into the tiles (element (p, col, r) of a tile: row 2 p + r, column col). Then the first items of
// chunk `prefetch` (if any) issued.
template <int HeadDim, unsigned CH, class KeyRow>
inline void stage_chunk(const job<HeadDim, CH, KeyRow> &j, int64_t c, int64_t prefetch, unsigned part, unsigned parts) {
    namespace ap = attention_prefill;
    constexpr unsigned NG = CH / 32;
    constexpr unsigned V = HeadDim / 64, DT = HeadDim / 32, row_bytes = HeadDim * 2, item_bytes = 2 * 32 * row_bytes;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    constexpr bool kv_bypass = true;
#else
    constexpr bool kv_bypass = false;
#endif
    const layout<CH> &L = *j.l;
    const unsigned items = j.kv_heads * NG, first = items * part / parts, last = items * (part + 1) / parts;
    uint8_t *stage = j.work + L.stage + part * L.stage_part;
    ap::attn_stage_ring &ring = ap::g_attn_rings[part];
    pending &pend = g_pending[part];
    auto issue = [&](int64_t chunk, unsigned it) {
        const unsigned kv = it / NG, g = it % NG;
        const unsigned slot_d = (it - first) % DEPTH;
        const int64_t t0 = chunk * int64_t(CH) + 32 * int64_t(g);
        if (t0 >= j.length) {
            pend.dk[slot_d] = nullptr;
            pend.dv[slot_d] = nullptr;
            return;
        }
        const auto *r0 = reinterpret_cast<const char *>(j.key_row(kv, t0));
        const int64_t stride = reinterpret_cast<const char *>(j.key_row(kv, t0 + 1)) - r0;
        uint8_t *buf = stage + slot_d * item_bytes;
        // Never bypass L2 on the newest 32-token group (just written dirty to L2 by qkv_rope_with_cache!)
        // or on short contexts (<= 1024) where KV stays L2-warm; keep L2-bypass for older long-context history.
        const bool use_bypass = kv_bypass && (j.length > 1024) && (t0 + 32 < j.length);
        pend.dk[slot_d] = ap::attn_stage_rows(ring, r0, buf, row_bytes, unsigned(stride), use_bypass);
        pend.dv[slot_d] = ap::attn_stage_rows(ring, r0 + j.value_offset * 2, buf + 32 * row_bytes, row_bytes, unsigned(stride), use_bypass);
    };
    const unsigned slot = unsigned(c % 2);
    const int64_t c0 = c * CH;
    unsigned issued = pend.chunk1 == c + 1 ? pend.issued : 0;
    for (unsigned it = first + issued; it < last && it < first + DEPTH; ++it, ++issued) issue(c, it);
    pend.chunk1 = 0;
    for (unsigned it = first; it < last; ++it) {
        const unsigned kv = it / NG, g = it % NG;
        const int64_t t0 = c0 + 32 * g;
        const unsigned slot_d = (it - first) % DEPTH;
        if (t0 < j.length) {
            udma_wait(pend.dk[slot_d]);
            udma_wait(pend.dv[slot_d]);
            uint8_t *buf = stage + slot_d * item_bytes;
            if (t0 + 32 > j.length)  // rows past the context: zero, no NaN in the products
                for (int64_t t = j.length - t0; t < 32; ++t)
                    for (unsigned m = 0; m < V; ++m) {
                        reinterpret_cast<HVX_Vector *>(buf + t * row_bytes)[m] = Q6_V_vzero();
                        reinterpret_cast<HVX_Vector *>(buf + (32 + t) * row_bytes)[m] = Q6_V_vzero();
                    }
            uint8_t *kd = j.work + L.kbuf + slot * L.kslot + (kv * NG + g) * DT * TILE;
            uint8_t *vd = j.work + L.vbuf + slot * L.vslot + kv * DT * NG * TILE;
            const HVX_Vector *kr = reinterpret_cast<const HVX_Vector *>(buf), *vr = reinterpret_cast<const HVX_Vector *>(buf + 32 * row_bytes);
            for (unsigned p = 0; p < 16; ++p)
                for (unsigned m = 0; m < V; ++m) {
                    const HVX_VectorPair wk = Q6_W_vshuff_VVR(kr[(2 * p + 1) * V + m], kr[2 * p * V + m], -2);
                    const HVX_VectorPair wv = Q6_W_vshuff_VVR(vr[(2 * p + 1) * V + m], vr[2 * p * V + m], -2);
                    reinterpret_cast<HVX_Vector *>(kd + (2 * m) * TILE)[p] = Q6_V_lo_W(wk);
                    reinterpret_cast<HVX_Vector *>(kd + (2 * m + 1) * TILE)[p] = Q6_V_hi_W(wk);
                    reinterpret_cast<HVX_Vector *>(vd + ((2 * m) * NG + g) * TILE)[p] = Q6_V_lo_W(wv);
                    reinterpret_cast<HVX_Vector *>(vd + ((2 * m + 1) * NG + g) * TILE)[p] = Q6_V_hi_W(wv);
                }
        }
        if (it + DEPTH < last) issue(c, it + DEPTH);
    }
    if (prefetch >= 0) {  // the next chunk's first items, in flight until its staging
        unsigned n = 0;
        for (unsigned it = first; it < last && it < first + DEPTH; ++it, ++n) issue(prefetch, it);
        pend.chunk1 = prefetch + 1;
        pend.issued = n;
    }
}

// Pool phase A (v79/v81 overlapped): part 0 computes HMX S^T(c) on slot c%2 while parts 1..parts-1
// concurrently stage chunk c+1 into slot (c+1)%2 via L2-bypass 2D UDMA! Then all parts transpose S^T(c).
template <int HeadDim, unsigned CH, class KeyRow> inline void phase_a_v81(void *opaque, unsigned part, unsigned parts) {
    auto &j = *static_cast<job<HeadDim, CH, KeyRow> *>(opaque);
    constexpr unsigned NG = CH / 32;
    constexpr unsigned DT = HeadDim / 32;
    const layout<CH> &L = *j.l;
    const unsigned slot = unsigned(j.chunk % 2);
    const int64_t valid = j.length - j.chunk * CH < int64_t(CH) ? j.length - j.chunk * CH : CH;
    const unsigned ng = unsigned((valid + 31) / 32);
    if (part == 0) {
        // Run HMX S^T = K Q^T while workers 1..parts-1 stage chunk c + 1 in parallel!
        uint32_t last_s_off = 0;
        for (unsigned kv = 0; kv < j.kv_heads; ++kv)
            for (unsigned g = 0; g < ng; ++g) {
                hexkl_micro_hmx_acc_clear_f16();
                gdn_chunk::mm(j.work + L.kbuf + slot * L.kslot + (kv * NG + g) * DT * TILE,
                              j.work + L.qt + kv * DT * TILE, DT);
                last_s_off = uint32_t(j.work + L.sbuf + (kv * NG + g) * TILE - j.base);
                if (hexkl_micro_hmx_acc_read_f16(j.base, j.cfg, last_s_off)) __builtin_trap();
            }
        { const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(j.base + last_s_off); (void)probe; }
        __atomic_store_n(&j.s_ready, 1u, __ATOMIC_RELEASE);
        if (parts == 1 && j.chunk + 1 < j.chunks)
            stage_chunk<HeadDim, CH>(j, j.chunk + 1, j.chunk + 2 < j.chunks ? j.chunk + 2 : -1, 0, 1);
    } else {
        if (j.chunk + 1 < j.chunks)
            stage_chunk<HeadDim, CH>(j, j.chunk + 1, j.chunk + 2 < j.chunks ? j.chunk + 2 : -1, part - 1, parts - 1);
        while (!__atomic_load_n(&j.s_ready, __ATOMIC_ACQUIRE)) hmx2_spin();
    }
    const unsigned items = j.kv_heads * ng;
    for (unsigned it = items * part / parts; it < items * (part + 1) / parts; ++it) {
        const unsigned kv = it / ng, g = it % ng;
        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(j.work + L.sbuf + (kv * NG + g) * TILE);
        float *rows = reinterpret_cast<float *>(j.work + L.rows) + kv * j.group * CH;
        transpose_s_tile(t, rows, j.group, CH, g);
    }
}

// Pool phase A: stage chunk + 1; the FP32 score rows of chunk (its S^T tiles transposed).
template <int HeadDim, unsigned CH, class KeyRow> inline void phase_a(void *opaque, unsigned part, unsigned parts) {
    const auto &j = *static_cast<const job<HeadDim, CH, KeyRow> *>(opaque);
    constexpr unsigned NG = CH / 32;
    const layout<CH> &L = *j.l;
    if (j.ring) {  // issue chunk + 2 (and chunk 0 at the start), then chunk + 1 into its tiles
        if (j.chunk < 0) ring_issue<HeadDim, CH>(j, 0, part, parts);
        ring_issue<HeadDim, CH>(j, j.chunk + 2, part, parts);
        if (j.chunk + 1 < j.chunks) ring_shuffle<HeadDim, CH>(j, j.chunk + 1, part, parts);
    } else if (j.chunk + 1 < j.chunks)
        stage_chunk<HeadDim, CH>(j, j.chunk + 1, j.chunk + 2 < j.chunks ? j.chunk + 2 : -1, part, parts);
    if (j.chunk < 0) return;
    const unsigned items = j.kv_heads * NG;
    for (unsigned it = items * part / parts; it < items * (part + 1) / parts; ++it) {
        const unsigned kv = it / NG, g = it % NG;
        if (int64_t(j.chunk) * CH + 32 * g >= j.length) continue;
        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(j.work + L.sbuf + (kv * NG + g) * TILE);
        HVX_Vector r[32];
        for (unsigned p = 0; p < 16; ++p) {
            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[p]);
            r[2 * p] = Q6_V_lo_W(w);
            r[2 * p + 1] = Q6_V_hi_W(w);
        }
        gdn_chunk::transpose32(r);  // r[h] = query head h over the group's 32 keys
        float *rows = reinterpret_cast<float *>(j.work + L.rows) + kv * j.group * CH;
        for (unsigned h = 0; h < j.group; ++h) *reinterpret_cast<HVX_Vector *>(rows + h * CH + g * 32) = r[h];
    }
}

// Pool phase B, per (KV head, pair of query heads): the previous chunk's O update, then this chunk's online softmax
// into P tiles (rows 2 pair, 2 pair + 1).
template <int HeadDim, unsigned CH, class KeyRow> inline void phase_b(void *opaque, unsigned part, unsigned parts) {
    const auto &j = *static_cast<const job<HeadDim, CH, KeyRow> *>(opaque);
    constexpr unsigned NG = CH / 32;
    constexpr unsigned DT = HeadDim / 32;
    const layout<CH> &L = *j.l;
    const unsigned pairs = (j.group + 1) / 2, items = j.kv_heads * pairs, slots = j.kv_heads * j.group;
    alignas(128) static const int32_t lane_b[32] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                                    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lane_b), lowest = hvx_f32(-1e30f),
                     vscale = hvx_f32(j.scale), floor_arg = hvx_f32(-87.0f);
    for (unsigned it = items * part / parts; it < items * (part + 1) / parts; ++it) {
        const unsigned kv = it / pairs, pr = it % pairs;
        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(j.work + L.mstate), *lv = mv + slots, *cv = lv + slots;
        float *ost = reinterpret_cast<float *>(j.work + L.ostate) + kv * j.group * HeadDim;
        const unsigned heads = 2 * pr + 1 < j.group ? 2 : 1;
        if (j.chunk > 0)  // O = corr O + P V of the previous chunk
            for (unsigned n = 0; n < DT; ++n) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(j.work + L.obuf + (kv * DT + n) * TILE)[pr]);
                for (unsigned r = 0; r < heads; ++r) {
                    const unsigned h = 2 * pr + r;
                    HVX_Vector *o = reinterpret_cast<HVX_Vector *>(ost + h * HeadDim + 32 * n);
                    *o = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(*o, cv[kv * j.group + h]), r ? Q6_V_hi_W(w) : Q6_V_lo_W(w));
                }
            }
        if (j.chunk >= j.chunks) continue;  // the final update only
        const int64_t valid = j.length - j.chunk * CH < int64_t(CH) ? j.length - j.chunk * CH : CH;
        const unsigned ng = unsigned((valid + 31) / 32);
        const float *rows = reinterpret_cast<const float *>(j.work + L.rows) + kv * j.group * CH;
        HVX_Vector *ptile = reinterpret_cast<HVX_Vector *>(j.work + L.pbuf + kv * NG * TILE);
        HVX_Vector prob[2][NG];
        for (unsigned r = 0; r < 2; ++r) {
            if (r >= heads) {
                for (unsigned g = 0; g < NG; ++g) prob[r][g] = Q6_V_vzero();
                continue;
            }
            const unsigned h = 2 * pr + r, slot = kv * j.group + h;
            const float hs = j.head_scale ? j.head_scale[slot] : j.scale;
            const bool need_scale = j.head_scale ? (hs != 1.0f) : (!j.prescaled);
            const HVX_Vector hscale = hvx_f32(hs);
            HVX_Vector x[NG], mx = lowest;
            if (valid == int64_t(CH)) {
                for (unsigned g = 0; g < NG; ++g) {
                    HVX_Vector v = *reinterpret_cast<const HVX_Vector *>(rows + h * CH + g * 32);
                    if (need_scale) v = Q6_Vsf_vmpy_VsfVsf(v, hscale);
                    x[g] = v;
                    mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                }
                for (int b = 64; b >= 4; b >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, b));
                const HVX_Vector m_new = Q6_Vsf_vmax_VsfVsf(mv[slot], mx);
                const HVX_Vector corr = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(mv[slot], m_new), floor_arg));
                HVX_Vector sum = Q6_V_vzero();
                unsigned g = 0;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                for (; g + 3 < NG; g += 4) {
                    HVX_Vector arg[4];
                    for (unsigned k = 0; k < 4; ++k)
                        arg[k] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[g + k], m_new), floor_arg);
                    hvx_exp_n<4>(arg);
                    for (unsigned k = 0; k < 4; ++k) {
                        prob[r][g + k] = arg[k];
                        sum = Q6_Vsf_vadd_VsfVsf(sum, arg[k]);
                    }
                }
#endif
                for (; g < NG; ++g) {
                    HVX_Vector p = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[g], m_new), floor_arg));
                    prob[r][g] = p;
                    sum = Q6_Vsf_vadd_VsfVsf(sum, p);
                }
                for (int b = 64; b >= 4; b >>= 1) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, b));
                if constexpr (CH >= 1024) sum = Q6_Vsf_vmpy_VsfVsf(sum, hvx_f32(0.0625f));
                lv[slot] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[slot], corr), sum);
                mv[slot] = m_new;
                cv[slot] = corr;
            } else {
                for (unsigned g = 0; g < ng; ++g) {
                    HVX_Vector v = *reinterpret_cast<const HVX_Vector *>(rows + h * CH + g * 32);
                    if (need_scale) v = Q6_Vsf_vmpy_VsfVsf(v, hscale);
                    const int64_t left = valid - 32 * int64_t(g);
                    if (left < 32) v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(int(left)), lanes), v, lowest);
                    x[g] = v;
                    mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                }
                for (int b = 64; b >= 4; b >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, b));
                const HVX_Vector m_new = Q6_Vsf_vmax_VsfVsf(mv[slot], mx);
                const HVX_Vector corr = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(mv[slot], m_new), floor_arg));
                HVX_Vector sum = Q6_V_vzero();
                for (unsigned g = 0; g < NG; ++g) {
                    if (g >= ng) { prob[r][g] = Q6_V_vzero(); continue; }
                    HVX_Vector p = hvx_exp(Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[g], m_new), floor_arg));
                    const int64_t left = valid - 32 * int64_t(g);
                    if (left < 32) p = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(Q6_V_vsplat_R(int(left)), lanes), p, Q6_V_vzero());
                    prob[r][g] = p;
                    sum = Q6_Vsf_vadd_VsfVsf(sum, p);
                }
                for (int b = 64; b >= 4; b >>= 1) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, b));
                if constexpr (CH >= 1024) sum = Q6_Vsf_vmpy_VsfVsf(sum, hvx_f32(0.0625f));
                lv[slot] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[slot], corr), sum);
                mv[slot] = m_new;
                cv[slot] = corr;
            }
        }
        if constexpr (CH >= 1024) {
            const HVX_Vector vps = hvx_f32(0.0625f);
            for (unsigned g = 0; g < NG; ++g)
                ptile[g * 16 + pr] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(prob[0][g], vps),
                                                        Q6_Vsf_vmpy_VsfVsf(prob[1][g], vps));
        } else {
            for (unsigned g = 0; g < NG; ++g) ptile[g * 16 + pr] = Q6_Vhf_vcvt_VsfVsf(prob[0][g], prob[1][g]);
        }
    }
}

}  // namespace attention_decode

#if defined(FTT_ATTN_DEC_PROFILE)
struct attn_dec_profile_t {
    uint64_t setup_us, hmx_s_us, phase_a_us, phase_b_us, hmx_o_us, finish_us;
};
inline attn_dec_profile_t g_attn_dec_prof;
#endif

template <int HeadDim, unsigned CH, class QueryRow, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_decode_hmx_impl(QueryRow query_row, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                      int64_t value_offset, int64_t length, int64_t q_heads, int64_t kv_heads, float scale) {
    namespace ad = attention_decode;
    constexpr unsigned NG = CH / 32;
    constexpr unsigned DT = HeadDim / 32;
    const unsigned group = unsigned(q_heads / kv_heads);
    const ad::layout<CH> L(HeadDim, unsigned(kv_heads), group);
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u, cfg = ad::TILE;
    if (ad::TILE + config + L.end > hmx_vtcm_bytes) return false;
    act_handoff_drop();  // this call uses the whole VTCM
    uint8_t *base = hmx_acquire();
    if (!base) return false;
    uint8_t *work = base + ad::TILE + config;
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
#if defined(FTT_ATTN_DEC_PROFILE)
    g_attn_dec_prof = {};
    uint64_t _tp0 = HAP_perf_get_time_us();
#endif
    // Q^T weight tiles (element (p, c, r) = query head c of the KV head, dimension 32 d + 2 p + r; columns past the
    // group zero), the P tiles' rows past the group zero, and the running state.
    // Per-head adaptive power-of-2 Q pre-scaling prevents FP16 HMX Q*K^T overflow on no-QK-norm models
    // (e.g., MiniCPM5-15B deep layers where |K| reaches ~840) without degrading precision of normal heads.
    const unsigned total_q = unsigned(q_heads);
    float q_pre_arr[256];
    float head_post_arr[256];
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    for (unsigned h = 0; h < total_q && h < 256; ++h) {
        const float *q = query_row(h);
        HVX_Vector vmx = Q6_V_vzero();
        for (unsigned d = 0; d < HeadDim; d += 32) {
            const HVX_Vector v = Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(q + d), abs_mask);
            vmx = Q6_Vsf_vmax_VsfVsf(vmx, v);
        }
        for (int s = 64; s >= 4; s >>= 1) vmx = Q6_Vsf_vmax_VsfVsf(vmx, Q6_V_vror_VR(vmx, s));
        const float q_max = attention_prefill::lane0(vmx);
        float qp = scale;
        float ps = 1.0f;
        while (q_max * qp > 0.25f && ps < 16384.0f) {
            qp *= 0.5f;
            ps *= 2.0f;
        }
        q_pre_arr[h] = qp;
        head_post_arr[h] = ps;
    }
    const bool prescaled = true;
    const float eff_scale = 1.0f;
#if (defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)) || !defined(FTT_ATTN_DEC_SCALAR_QT)
    // HVX-vectorized Q^T packing via vdeal + transpose32 with per-head overflow-safe pre-scaling.
    const HVX_Vector vz = Q6_V_vzero();
    for (unsigned kv = 0; kv < kv_heads; ++kv)
        for (unsigned m = 0; m < DT / 2; ++m) {
            HVX_Vector r[32];
            for (unsigned c = 0; c < group; ++c) {
                const unsigned h_idx = kv * group + c;
                const HVX_Vector vqpre = hvx_f32(h_idx < 256 ? q_pre_arr[h_idx] : scale);
                const float *q = query_row(h_idx) + 64 * m;
                const HVX_Vector q0 = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(q), vqpre);
                const HVX_Vector q1 = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(q + 32), vqpre);
                r[c] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(q0, q1));
            }
            for (unsigned c = group; c < 32; ++c) r[c] = vz;
            gdn_chunk::transpose32(r);
            auto *t0 = reinterpret_cast<HVX_Vector *>(work + L.qt + (kv * DT + 2 * m) * ad::TILE);
            auto *t1 = t0 + 16;
            for (unsigned p = 0; p < 16; ++p) { t0[p] = r[p]; t1[p] = r[16 + p]; }
        }
#else
    for (unsigned kv = 0; kv < kv_heads; ++kv)
        for (unsigned d = 0; d < DT; ++d) {
            _Float16 *tile = reinterpret_cast<_Float16 *>(work + L.qt + (kv * DT + d) * ad::TILE);
            for (unsigned c = 0; c < 32; ++c) {
                const unsigned h_idx = kv * group + c;
                const float qp = h_idx < 256 ? q_pre_arr[h_idx] : scale;
                const float *q = c < group ? query_row(h_idx) + 32 * d : nullptr;
                for (unsigned p = 0; p < 16; ++p)
                    for (unsigned r = 0; r < 2; ++r) tile[(p * 32 + c) * 2 + r] = q ? _Float16(q[2 * p + r] * qp) : _Float16(0.0f);
            }
        }
#endif
    for (unsigned i = 0; i < kv_heads * NG; ++i)
        for (unsigned p = (group + 1) / 2; p < 16; ++p) reinterpret_cast<HVX_Vector *>(work + L.pbuf + i * ad::TILE)[p] = Q6_V_vzero();
    for (unsigned i = 0; i < kv_heads * group * HeadDim / 32; ++i) reinterpret_cast<HVX_Vector *>(work + L.ostate)[i] = Q6_V_vzero();
    for (unsigned i = 0; i < kv_heads * group; ++i) {
        reinterpret_cast<HVX_Vector *>(work + L.mstate)[i] = hvx_f32(-1e30f);
        reinterpret_cast<HVX_Vector *>(work + L.mstate)[kv_heads * group + i] = Q6_V_vzero();
    }
    const int64_t chunks = (length + CH - 1) / CH;
    ad::job<HeadDim, CH, KeyRow> j{key_row, value_offset, length, unsigned(kv_heads), group, eff_scale, prescaled,
                                   total_q <= 256 ? head_post_arr : nullptr, base, work, cfg, &L, -1, chunks, 0u,
                                   0u, 0u, 0u, 0u, 0u};
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    // Persistent single parallel_parts + single hmx_lock across ALL chunks + final O update:
    // eliminates (2 * chunks + 2) pool futex barriers per layer (~950 barriers/token at 8K on Qwen3-1.7B)!
    if (pool_parts >= 2) {
        auto persistent_v81 = [&](unsigned part, unsigned parts) {
            const unsigned nw = parts - 1;
            if (part == 0) {
                if (!hmx_lock()) __builtin_trap();
                if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
                while (__atomic_load_n(&j.stage0_done, __ATOMIC_ACQUIRE) < nw) hmx2_spin();
                for (int64_t c = 0; c < chunks; ++c) {
                    const unsigned slot = unsigned(c % 2);
                    const int64_t valid = length - c * CH < int64_t(CH) ? length - c * CH : CH;
                    const unsigned ng = unsigned((valid + 31) / 32);
                    uint32_t last_s_off = 0;
                    for (unsigned kv = 0; kv < kv_heads; ++kv)
                        for (unsigned g = 0; g < ng; ++g) {
                            hexkl_micro_hmx_acc_clear_f16();
                            gdn_chunk::mm(work + L.kbuf + slot * L.kslot + (kv * NG + g) * DT * ad::TILE,
                                          work + L.qt + kv * DT * ad::TILE, DT);
                            last_s_off = uint32_t(work + L.sbuf + (kv * NG + g) * ad::TILE - base);
                            if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_s_off)) __builtin_trap();
                        }
                    { const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_s_off); (void)probe; }
                    __atomic_store_n(&j.s_done, unsigned(c + 1), __ATOMIC_RELEASE);
                    while (__atomic_load_n(&j.p_done, __ATOMIC_ACQUIRE) < unsigned(c + 1) * nw) hmx2_spin();
                    uint32_t last_o_off = 0;
                    for (unsigned kv = 0; kv < kv_heads; ++kv)
                        for (unsigned n = 0; n < DT; ++n) {
                            hexkl_micro_hmx_acc_clear_f16();
                            gdn_chunk::mm(work + L.pbuf + kv * NG * ad::TILE,
                                          work + L.vbuf + slot * L.vslot + (kv * DT + n) * NG * ad::TILE, ng);
                            last_o_off = uint32_t(work + L.obuf + (kv * DT + n) * ad::TILE - base);
                            if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_o_off)) __builtin_trap();
                        }
                    { const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_o_off); (void)probe; }
                    __atomic_store_n(&j.o_done, unsigned(c + 1), __ATOMIC_RELEASE);
                }
                hmx_unlock();
                return;
            }
            const unsigned w = part - 1;
            ad::stage_chunk<HeadDim, CH>(j, 0, chunks > 1 ? 1 : -1, w, nw);
            __atomic_fetch_add(&j.stage0_done, 1u, __ATOMIC_ACQ_REL);
            for (int64_t c = 0; c < chunks; ++c) {
                if (c + 1 < chunks) {
                    if (c > 0) {
                        while (__atomic_load_n(&j.o_done, __ATOMIC_ACQUIRE) < unsigned(c)) hmx2_spin();
                    }
                    ad::stage_chunk<HeadDim, CH>(j, c + 1, c + 2 < chunks ? c + 2 : -1, w, nw);
                }
                while (__atomic_load_n(&j.s_done, __ATOMIC_ACQUIRE) < unsigned(c + 1)) hmx2_spin();
                const int64_t valid = length - c * CH < int64_t(CH) ? length - c * CH : CH;
                const unsigned ng = unsigned((valid + 31) / 32);
                const unsigned tr_items = unsigned(kv_heads) * ng;
                for (unsigned it = tr_items * w / nw; it < tr_items * (w + 1) / nw; ++it) {
                    const unsigned kv = it / ng, g = it % ng;
                    const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(work + L.sbuf + (kv * NG + g) * ad::TILE);
                    float *rows = reinterpret_cast<float *>(work + L.rows) + kv * group * CH;
                    ad::transpose_s_tile(t, rows, group, CH, g);
                }
                __atomic_fetch_add(&j.tr_done, 1u, __ATOMIC_ACQ_REL);
                while (__atomic_load_n(&j.tr_done, __ATOMIC_ACQUIRE) < unsigned(c + 1) * nw) hmx2_spin();
                if (c > 0) {
                    while (__atomic_load_n(&j.o_done, __ATOMIC_ACQUIRE) < unsigned(c)) hmx2_spin();
                }
                ad::job<HeadDim, CH, KeyRow> jb = j;
                jb.chunk = c;
                ad::phase_b<HeadDim, CH, KeyRow>(&jb, w, nw);
                __atomic_fetch_add(&j.p_done, 1u, __ATOMIC_ACQ_REL);
            }
            while (__atomic_load_n(&j.o_done, __ATOMIC_ACQUIRE) < unsigned(chunks)) hmx2_spin();
            ad::job<HeadDim, CH, KeyRow> jb_last = j;
            jb_last.chunk = chunks;
            ad::phase_b<HeadDim, CH, KeyRow>(&jb_last, w, nw);
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(persistent_v81) *>(o))(p, ps); }, &persistent_v81);
    } else {
        ad::stage_chunk<HeadDim, CH>(j, 0, chunks > 1 ? 1 : -1, 0, 1);
        if (!hmx_lock()) __builtin_trap();
        if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
        for (int64_t c = 0; c < chunks; ++c) {
            const unsigned slot = unsigned(c % 2);
            const int64_t valid = length - c * CH < int64_t(CH) ? length - c * CH : CH;
            const unsigned ng = unsigned((valid + 31) / 32);
            j.chunk = c;
            j.s_ready = 0u;
            ad::phase_a_v81<HeadDim, CH, KeyRow>(&j, 0, 1);
            ad::phase_b<HeadDim, CH, KeyRow>(&j, 0, 1);
            uint32_t last_o_off = 0;
            for (unsigned kv = 0; kv < kv_heads; ++kv)
                for (unsigned n = 0; n < DT; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    gdn_chunk::mm(work + L.pbuf + kv * NG * ad::TILE, work + L.vbuf + slot * L.vslot + (kv * DT + n) * NG * ad::TILE, ng);
                    last_o_off = uint32_t(work + L.obuf + (kv * DT + n) * ad::TILE - base);
                    if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_o_off)) __builtin_trap();
                }
            { const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_o_off); (void)probe; }
        }
        hmx_unlock();
        j.chunk = chunks;
        ad::phase_b<HeadDim, CH, KeyRow>(&j, 0, 1);
    }
#else
#if !defined(FTT_ATTN_DEC_NO_RING)
    {  // ring staging when two raw chunk slots fit beside the layout and every chunk's rows are evenly strided
        const uint32_t raw_slot = uint32_t(kv_heads) * 2u * CH * HeadDim * 2u;
        bool ring = ad::TILE + config + L.end + 2 * raw_slot <= hmx_vtcm_bytes && unsigned(kv_heads) <= ad::RING_HEADS * pool_parts;
        for (unsigned kv = 0; ring && kv < unsigned(kv_heads); ++kv)
            for (int64_t c = 0; ring && c < chunks; ++c) {
                const int64_t c0 = c * CH, rows = length - c0 < int64_t(CH) ? length - c0 : int64_t(CH);
                if (rows < 2) continue;
                const auto *r0 = reinterpret_cast<const char *>(key_row(kv, c0));
                const int64_t stride = reinterpret_cast<const char *>(key_row(kv, c0 + 1)) - r0;
                ring = stride >= int64_t(HeadDim * 2) && stride <= 0xffff &&
                       reinterpret_cast<const char *>(key_row(kv, c0 + rows - 1)) == r0 + (rows - 1) * stride;
            }
        j.ring = ring;
#if !defined(FTT_ATTN_DEC_NO_BYPASS)
        // The KV rows are written by HVX stores (qkv_rope_with_cache, the prefill programs) and nothing writes them
        // back: one write-back of L1 and L2 now, then every row in memory is current and the transfers may bypass L2
        // (2D L2-coherent transfers of 512-byte rows ran at about half the bypassed rate). The flush covers this
        // cDSP's whole cache, other sessions' lines too (one attention call per layer: about 0.1 ms per decode token
        // on QCS9075 at 16K); FTT_ATTN_DEC_NO_BYPASS skips it.
        if (ring) j.bypass = qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE) == QURT_EOK;
#endif
        j.raw = L.end;
        j.raw_slot = raw_slot;
    }
#endif
    parallel_parts(ad::phase_a<HeadDim, CH, KeyRow>, &j);  // stage chunk 0
#if defined(FTT_ATTN_DEC_PROFILE)
    g_attn_dec_prof.setup_us += HAP_perf_get_time_us() - _tp0;
#endif
    auto with_hmx = [&](auto &&body) {
        if (!hmx_lock()) __builtin_trap();
        if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
        body();
        hmx_unlock();
    };
    for (int64_t c = 0; c < chunks; ++c) {
        const unsigned slot = unsigned(c % 2);
        const int64_t valid = length - c * CH < int64_t(CH) ? length - c * CH : CH;
        const unsigned ng = unsigned((valid + 31) / 32);
#if defined(FTT_ATTN_DEC_PROFILE)
        uint64_t _ts0 = HAP_perf_get_time_us();
#endif
        with_hmx([&] {  // S^T = K Q^T per group of 32 keys
            for (unsigned kv = 0; kv < kv_heads; ++kv)
                for (unsigned g = 0; g < ng; ++g) {
                    hexkl_micro_hmx_acc_clear_f16();
                    gdn_chunk::mm(work + L.kbuf + slot * L.kslot + (kv * NG + g) * DT * ad::TILE, work + L.qt + kv * DT * ad::TILE, DT);
                    if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(work + L.sbuf + (kv * NG + g) * ad::TILE - base)))
                        __builtin_trap();
                }
        });
#if defined(FTT_ATTN_DEC_PROFILE)
        uint64_t _ts1 = HAP_perf_get_time_us();
        g_attn_dec_prof.hmx_s_us += _ts1 - _ts0;
#endif
        j.chunk = c;
        parallel_parts(ad::phase_a<HeadDim, CH, KeyRow>, &j);  // stage c + 1, score rows of c
#if defined(FTT_ATTN_DEC_PROFILE)
        uint64_t _ts2 = HAP_perf_get_time_us();
        g_attn_dec_prof.phase_a_us += _ts2 - _ts1;
#endif
        parallel_parts(ad::phase_b<HeadDim, CH, KeyRow>, &j);  // O update of c - 1, P of c
#if defined(FTT_ATTN_DEC_PROFILE)
        uint64_t _ts3 = HAP_perf_get_time_us();
        g_attn_dec_prof.phase_b_us += _ts3 - _ts2;
#endif
        with_hmx([&] {  // O_chunk = P V per 32 output dimensions
            for (unsigned kv = 0; kv < kv_heads; ++kv)
                for (unsigned n = 0; n < DT; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    gdn_chunk::mm(work + L.pbuf + kv * NG * ad::TILE, work + L.vbuf + slot * L.vslot + (kv * DT + n) * NG * ad::TILE, ng);
                    if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(work + L.obuf + (kv * DT + n) * ad::TILE - base)))
                        __builtin_trap();
                }
        });
#if defined(FTT_ATTN_DEC_PROFILE)
        g_attn_dec_prof.hmx_o_us += HAP_perf_get_time_us() - _ts3;
#endif
    }
    j.chunk = chunks;
    parallel_parts(ad::phase_b<HeadDim, CH, KeyRow>, &j);  // the last O update
#endif
#if defined(FTT_ATTN_DEC_PROFILE)
    uint64_t _tf0 = HAP_perf_get_time_us();
#endif
    constexpr float p_shift_ln2 = (CH >= 1024) ? (4.0f * 0.6931471805599453f) : 0.0f;
    for (unsigned kv = 0; kv < kv_heads; ++kv)
        for (unsigned h = 0; h < group; ++h) {
            const unsigned slot = kv * group + h;
            const HVX_Vector *mv = reinterpret_cast<const HVX_Vector *>(work + L.mstate);
            *max_at(slot) = attention_prefill::lane0(mv[slot]) + p_shift_ln2;
            *sum_at(slot) = attention_prefill::lane0(mv[kv_heads * group + slot]);
            const float *o = reinterpret_cast<const float *>(work + L.ostate) + slot * HeadDim;
            float *acc = acc_at(slot);
            for (unsigned d = 0; d < HeadDim; d += 32)
                *reinterpret_cast<HVX_UVector *>(acc + d) = *reinterpret_cast<const HVX_Vector *>(o + d);
        }
#if defined(FTT_ATTN_DEC_PROFILE)
    g_attn_dec_prof.finish_us += HAP_perf_get_time_us() - _tf0;
#endif
    if (hvx_locked) qurt_hvx_unlock();
    hmx_release();
    return true;
}

// The partials of one decode token over keys [0, length): query_row(h) the FP32 query of head h (HeadDim contiguous);
// max_at(h), sum_at(h): one FP32 value; acc_at(h): HeadDim contiguous FP32; key_row(kv_head, token): the paged
// cache's key row, its value row at + value_offset. Returns false (nothing computed) when the geometry or VTCM does
// not fit, or HMX is unavailable.
template <int HeadDim, class QueryRow, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_decode_hmx(QueryRow query_row, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                 int64_t value_offset, int64_t length, int64_t q_heads, int64_t kv_heads, float scale) {
    namespace ad = attention_decode;
    if (HeadDim % 64 || length < 1 || kv_heads < 1 || q_heads % kv_heads) return false;
    const unsigned group = unsigned(q_heads / kv_heads);
    if (group > ad::MAX_GROUP) return false;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    if (length >= 8192 && ad::TILE + config + ad::layout<2048>(HeadDim, unsigned(kv_heads), group).end <= hmx_vtcm_bytes)
        return attention_decode_hmx_impl<HeadDim, 2048>(query_row, max_at, sum_at, acc_at, key_row, value_offset, length, q_heads, kv_heads, scale);
    if (length >= 4096 && ad::TILE + config + ad::layout<1024>(HeadDim, unsigned(kv_heads), group).end <= hmx_vtcm_bytes)
        return attention_decode_hmx_impl<HeadDim, 1024>(query_row, max_at, sum_at, acc_at, key_row, value_offset, length, q_heads, kv_heads, scale);
    if (length >= 2048 && ad::TILE + config + ad::layout<512>(HeadDim, unsigned(kv_heads), group).end <= hmx_vtcm_bytes)
        return attention_decode_hmx_impl<HeadDim, 512>(query_row, max_at, sum_at, acc_at, key_row, value_offset, length, q_heads, kv_heads, scale);
#endif
    return attention_decode_hmx_impl<HeadDim, 256>(query_row, max_at, sum_at, acc_at, key_row, value_offset, length, q_heads, kv_heads, scale);
}

#else

template <int HeadDim, class QueryRow, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_decode_hmx(QueryRow, MaxAt, SumAt, AccAt, KeyRow, int64_t, int64_t, int64_t, int64_t, float) {
    return false;
}

#endif

}  // namespace hexagon
}  // namespace ftt
