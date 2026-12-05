/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: MIT
 */
#pragma once
// Paged-attention partials of a prefill chunk on HMX (Hexagon v73): flash
// attention over the paged FP16 cache for every query row of the call, the
// I8 experiment kernel (q35_attn_hmx.c) in FlagMega's buffers.
//
// v73 (QCS9075) prefill path. On v73 the restructured kernel in
// attention_prefill_hmx.h is slower (Qwen3.5-4B W8A16 prefill on 9075: 370 vs
// 445 tok/s at 16K, 491 vs 526 at 4K), so v73 builds keep this kernel. It has no
// per-head Q pre-scaling: a model without QK-norm whose FP16 Q.K^T can overflow
// (MiniCPM5) builds with FTT_ATTN_PREFILL_PRESCALE to take the other kernel.
//
// Per KV head and group of 32 tokens, the rows R = 4 t + h are the group's
// tokens times four of the KV head's query heads (HEADS_PER_KV = 4 per pass;
// a KV head of 8, 12, ... query heads takes 2, 3, ... passes). Per block of 256
// keys: S = Q K^T on HMX (FP16 operands and accumulator), the online softmax
// in FP32 on HVX (causal: row t sees the keys up to position + t), P back in
// FP16 and O = diag(correction) O + P V on HMX, O kept in FP32. The result is
// paged_attention_partial's state of the whole context (one context shard):
//   max = max_t s_t,  sum = sum_t exp(s_t - max),  acc = sum_t exp(s_t - max) v_t
// with s_t = (q . k_t) * scale. SoftmaxF16 (probability_rounding online_fp16)
// selects llama.cpp's flash-attention form: per block the scores in base 2 and
// P = exp2(s - m) in FP16, the row sums, corrections and O in FP32.
//
// The cache is FlagMega's paged layout (a token's head row of HeadDim FP16
// values contiguous); the blocks are rearranged into HMX tiles as they are
// staged into VTCM:
//   K weight tile (j, d): element (p, c, r) = key 32 j + c, dimension 32 d + 2 p + r
//   V weight tile (j, n): element (p, c, r) = key 32 j + 2 p + r, dimension 32 n + c
// Tiles are 32 x 32 FP16 (2048 bytes); element (pair p, column c, parity r) at
// half (p * 32 + c) * 2 + r; an activation tile holds rows 2 p + r, columns c.
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/gdn_chunk_hmx.h>

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX)

namespace attention_prefill_v73 {

// 2^x in FP16 for x in [-24, 0] (llama.cpp ggml-hexagon hvx_vec_exp2_f16, MIT).
inline HVX_Vector hvx_exp2_f16_v73(HVX_Vector x_v) {
    const HVX_Vector zero_v = Q6_V_vzero(), half_hf_v = Q6_Vh_vsplat_R(0x3800);
    x_v = Q6_Vhf_vmax_VhfVhf(Q6_Vh_vsplat_R(0xCE00), x_v);  // -24
    HVX_Vector x_minus_half = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x_v, half_hf_v));
    HVX_Vector k_v = Q6_Vh_equals_Vhf(x_minus_half);
    HVX_Vector f_v = Q6_Vhf_equals_Vh(k_v);
    HVX_Vector x_qf16 = Q6_Vqf16_vsub_VhfVhf(x_v, f_v);
    HVX_Vector y = Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vh_vsplat_R(0x5082), x_qf16);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x157d));
    y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x20ed));
    y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x2b1b));
    y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x33b0));
    y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x398c));
    y = Q6_Vqf16_vmpy_Vqf16Vqf16(y, x_qf16);
    y = Q6_Vqf16_vadd_Vqf16Vhf(y, Q6_Vh_vsplat_R(0x3c00));
    y = Q6_Vhf_equals_Vqf16(y);
    HVX_Vector y_exp = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y, 1), 11);
    y_exp = Q6_Vh_vadd_VhVh(k_v, y_exp);
    HVX_VectorPred q_underflow = Q6_Q_vcmp_gt_VhVh(zero_v, y_exp);
    y = Q6_Vh_vaslacc_VhVhR(y, k_v, 10);
    return Q6_V_vmux_QVV(q_underflow, zero_v, y);
}

constexpr unsigned ROWS = 128, GROUP = 32, BC = 256, NKT = BC / 32, HEADS_PER_KV = 4;
constexpr uint32_t TILE = hmx_tile_bytes;
using gdn_chunk::mm;
using gdn_chunk::transpose32;

inline float lane0(HVX_Vector v) {
    const int32_t b = Q6_R_vextract_VR(v, 0);
    float x;
    memcpy(&x, &b, 4);
    return x;
}
inline HVX_Vector hmax(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, s));
    return v;
}
inline HVX_Vector hsum(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, s));
    return v;
}

// Keys [first, first + 32 * tiles) of one KV head into K tiles kdst[j][HeadDim / 32]
// and V tiles vdst[HeadDim / 32][NKT] (rows past `limit` are copied as they are:
// the softmax masks them).
template <int HeadDim, class KeyRow>
inline void stage_tiles(KeyRow key_row, int64_t value_offset, int64_t first, unsigned j_begin, unsigned j_end,
                        uint8_t *kdst, uint8_t *vdst) {
    constexpr unsigned DT = HeadDim / 32;
    for (unsigned j = j_begin; j < j_end; ++j) {
        const _Float16 *rows[32];
        for (unsigned c = 0; c < 32; ++c) rows[c] = key_row(first + 32 * j + c);
        for (unsigned m = 0; m < DT / 2; ++m) {  // 64 dimensions: tiles 2m and 2m + 1
            HVX_Vector r[32];
            for (unsigned c = 0; c < 32; ++c) r[c] = *reinterpret_cast<const HVX_UVector *>(rows[c] + 64 * m);
            transpose32(r);  // r[i] = dimension pair i (dimensions 64m + 2i, + 1) over the 32 keys
            HVX_Vector *k0 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m) * TILE);
            HVX_Vector *k1 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m + 1) * TILE);
            for (unsigned p = 0; p < 16; ++p) { k0[p] = r[p]; k1[p] = r[16 + p]; }
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m) * NKT + j) * TILE);
            HVX_Vector *v1 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m + 1) * NKT + j) * TILE);
            for (unsigned p = 0; p < 16; ++p) {
                const HVX_Vector a = *reinterpret_cast<const HVX_UVector *>(rows[2 * p] + value_offset + 64 * m);
                const HVX_Vector b = *reinterpret_cast<const HVX_UVector *>(rows[2 * p + 1] + value_offset + 64 * m);
                const HVX_VectorPair w = Q6_W_vshuff_VVR(b, a, -2);  // halves a0 b0 a1 b1 ...
                v0[p] = Q6_V_lo_W(w);
                v1[p] = Q6_V_hi_W(w);
            }
        }
    }
}

// UDMA for the staged key tiles: per pool part a ring (two transfers per tile, up to NKT tiles in flight).
struct attn_stage_ring_v73 {
    udma_descriptor d[2 * NKT + 2];
    udma_descriptor *tail;
    unsigned next;
};
alignas(128) inline attn_stage_ring_v73 g_attn_rings[pool_parts];
inline udma_descriptor *attn_stage_rows_v73(attn_stage_ring_v73 &r, const void *src, void *dst, unsigned row_bytes,
                                        unsigned src_stride) {
    constexpr unsigned n = 2 * NKT + 2;
    if (!r.tail) r.tail = &r.d[n - 1];
    udma_descriptor *x = &r.d[r.next++ % n];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;  // 2D through L2
    x->src = src;
    x->dst = dst;
    x->row_size = row_bytes;
    x->nrows = 32;
    x->src_stride = src_stride;
    x->dst_stride = row_bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

// stage_tiles with the evenly strided tiles' K and V rows brought into `stage` (2 x 32 rows of HeadDim
// halves per tile) by UDMA first; the same tiles written.
template <int HeadDim, class KeyRow>
inline void stage_tiles_dma_v73(KeyRow key_row, int64_t value_offset, int64_t first, unsigned j_begin, unsigned j_end,
                            uint8_t *kdst, uint8_t *vdst, uint8_t *stage, attn_stage_ring_v73 &ring) {
    constexpr unsigned DT = HeadDim / 32;
    constexpr unsigned row_bytes = HeadDim * 2;
    bool staged[NKT];
    udma_descriptor *dk[NKT], *dv[NKT];
    for (unsigned j = j_begin; j < j_end; ++j) {
        const auto *r0 = reinterpret_cast<const char *>(key_row(first + 32 * j));
        const int64_t stride = reinterpret_cast<const char *>(key_row(first + 32 * j + 1)) - r0;
        bool even = stride >= int64_t(row_bytes) && stride <= 0xffff
                    && value_offset * 2 + int64_t(row_bytes) <= stride + int64_t(value_offset * 2) ;
        for (unsigned c = 2; even && c < 32; ++c)
            even = reinterpret_cast<const char *>(key_row(first + 32 * j + c)) - r0 == int64_t(c) * stride;
        staged[j - j_begin] = even;
        if (!even) continue;
        uint8_t *buf = stage + (j - j_begin) * 2 * 32 * row_bytes;
        dk[j - j_begin] = attn_stage_rows_v73(ring, r0, buf, row_bytes, unsigned(stride));
        dv[j - j_begin] = attn_stage_rows_v73(ring, r0 + value_offset * 2, buf + 32 * row_bytes, row_bytes, unsigned(stride));
    }
    for (unsigned j = j_begin; j < j_end; ++j) {
        const _Float16 *rows[32], *vrows[32];
        if (staged[j - j_begin]) {
            udma_wait(dk[j - j_begin]);
            udma_wait(dv[j - j_begin]);
            const auto *buf = reinterpret_cast<const _Float16 *>(stage + (j - j_begin) * 2 * 32 * row_bytes);
            for (unsigned c = 0; c < 32; ++c) { rows[c] = buf + c * HeadDim; vrows[c] = buf + (32 + c) * HeadDim; }
        } else {
            for (unsigned c = 0; c < 32; ++c) { rows[c] = key_row(first + 32 * j + c); vrows[c] = rows[c] + value_offset; }
        }
        for (unsigned m = 0; m < DT / 2; ++m) {  // 64 dimensions: tiles 2m and 2m + 1
            HVX_Vector r[32];
            for (unsigned c = 0; c < 32; ++c) r[c] = *reinterpret_cast<const HVX_UVector *>(rows[c] + 64 * m);
            transpose32(r);  // r[i] = dimension pair i (dimensions 64m + 2i, + 1) over the 32 keys
            HVX_Vector *k0 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m) * TILE);
            HVX_Vector *k1 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m + 1) * TILE);
            for (unsigned q = 0; q < 16; ++q) { k0[q] = r[q]; k1[q] = r[16 + q]; }
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m) * NKT + j) * TILE);
            HVX_Vector *v1 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m + 1) * NKT + j) * TILE);
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_Vector a = *reinterpret_cast<const HVX_UVector *>(vrows[2 * q] + 64 * m);
                const HVX_Vector b = *reinterpret_cast<const HVX_UVector *>(vrows[2 * q + 1] + 64 * m);
                const HVX_VectorPair w = Q6_W_vshuff_VVR(b, a, -2);  // halves a0 b0 a1 b1 ...
                v0[q] = Q6_V_lo_W(w);
                v1[q] = Q6_V_hi_W(w);
            }
        }
    }
}

template <int HeadDim, class KeyRow>
inline void stage_block(KeyRow key_row, int64_t value_offset, int64_t first, unsigned tiles, uint8_t *kdst,
                        uint8_t *vdst) {
    stage_tiles<HeadDim>(key_row, value_offset, first, 0, tiles, kdst, vdst);
}

}  // namespace attention_prefill_v73

// The partials of `tokens` (a multiple of 32) query rows at positions
// position .. position + tokens - 1 of a chunk; state s = token * q_heads + head.
// query_at(s), acc_at(s): HeadDim contiguous FP32 values; max_at(s), sum_at(s):
// one FP32 value; key_row(kv_head, token): the paged cache's key row (its value
// row at + value_offset). Returns false when the geometry or VTCM does not fit.
template <int HeadDim, bool SoftmaxF16 = false, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx_v73(QueryAt query_at, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                  int64_t value_offset, int64_t position, int64_t tokens, int64_t q_heads,
                                  int64_t kv_heads, float scale) {
    using namespace attention_prefill_v73;
    constexpr unsigned DT = HeadDim / 32;
    if (HeadDim % 64 || tokens < 1 || q_heads % (kv_heads * HEADS_PER_KV)) return false;  // a partial last group padded
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    // [accumulator][config][K NKT x DT][V DT x NKT] then per group of the set:
    // [Q 4 x DT][S 4 x NKT][PV 4 x DT][O FP32][m, l, correction]. A set of query
    // groups shares each staged K/V block; per block the HMX products of the
    // set run here (HMX locked), staging, softmax and the output update over
    // the worker pool (HMX unlocked: no worker runs HVX under the HMX lock).
    constexpr uint32_t kv_slot = 2 * NKT * DT * TILE;  // a block's K tiles then its V tiles
#if !defined(FTT_ATTN_NO_PIPE)
    constexpr uint32_t kv_slots = 3;  // block b + 1 staged while b's S and b - 1's P V run
#else
    constexpr uint32_t kv_slots = 1;
#endif
    const uint32_t k_off = TILE + config, v_off = k_off + NKT * DT * TILE, g_off = k_off + kv_slots * kv_slot;
    const uint32_t q_part = 0, s_part = 4 * DT * TILE, pv_part = s_part + 4 * NKT * TILE,
                   o_part = pv_part + 4 * DT * TILE, m_part = o_part + 4 * DT * 32 * 128;
    const uint32_t group_bytes = m_part + 3 * ROWS * 128;
    const int64_t groups = (tokens + GROUP - 1) / GROUP;
    if (g_off + group_bytes > hmx_vtcm_bytes) return false;
    const int64_t set = (hmx_vtcm_bytes - g_off) / group_bytes < groups ? (hmx_vtcm_bytes - g_off) / group_bytes : groups;
    // Per pool part a stage of NKT key tiles' K and V rows at the top of VTCM (when it fits after the groups).
    const uint64_t stage_part = uint64_t(NKT) * 2 * 32 * HeadDim * 2;
    bool use_stage = false;
#if !defined(FTT_ATTN_NO_STAGE)
    use_stage = g_off + set * group_bytes + pool_parts * stage_part <= hmx_vtcm_bytes;
#endif
    act_handoff_drop();  // this call uses the whole VTCM
    uint8_t *base = hmx_acquire();
    if (!base) __builtin_trap();  // a configuration error, not a slow path
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    uint8_t *kbuf = base + k_off, *vbuf = base + v_off;
    auto group_at = [&](int64_t g) { return base + g_off + g * group_bytes; };
    const uint32_t cfg = TILE;
    auto with_hmx = [&](auto &&body) {
        if (!hmx_lock()) __builtin_trap();
        if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
        body();
        hmx_unlock();
    };
    const int64_t kvlen = position + tokens;
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b), vscale = hvx_f32(scale),
                     minus = hvx_f32(-1e30f), floor_arg = hvx_f32(-87.0f);
    auto visible = [&](int64_t g) {  // keys the group's last token sees, exclusive
        const int64_t hi = position + g * GROUP + GROUP;
        return hi > kvlen ? kvlen : hi;
    };
    // Pass vh: query heads 4 vh .. 4 vh + 3, all of KV head kh (q_heads / kv_heads query heads per KV head).
    for (int64_t vh = 0; vh < q_heads / HEADS_PER_KV; ++vh) {
        const int64_t kh = vh / (q_heads / kv_heads / HEADS_PER_KV);
        auto row_of = [&](int64_t token) { return key_row(kh, token); };
        for (int64_t g0 = 0; g0 < groups; g0 += set) {
            const int64_t g1 = g0 + set < groups ? g0 + set : groups, count = g1 - g0;
            // Q tiles (row R = 4 t + h: token t0 + t, head 4 vh + h) and the running state.
            parallel_for(count, [&](int64_t begin, int64_t end) {
                for (int64_t gi = begin; gi < end; ++gi) {
                    const int64_t t0 = (g0 + gi) * GROUP;
                    uint8_t *G = group_at(gi);
                    for (unsigned r = 0; r < 4; ++r)
                        for (unsigned d = 0; d < DT; ++d) {
                            HVX_Vector *tile = reinterpret_cast<HVX_Vector *>(G + q_part + (r * DT + d) * TILE);
                            for (unsigned p = 0; p < 16; ++p) {
                                const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                                auto row = [&](unsigned R) -> HVX_Vector {  // rows past the chunk: zero (not written back)
                                    if (t0 + R / 4 >= tokens) return Q6_V_vzero();
                                    return *reinterpret_cast<const HVX_UVector *>(query_at((t0 + R / 4) * q_heads + vh * 4 + R % 4) + d * 32);
                                };
                                tile[p] = Q6_Vhf_vcvt_VsfVsf(row(R0), row(R1));
                            }
                        }
                    HVX_Vector *o = reinterpret_cast<HVX_Vector *>(G + o_part), *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                    HVX_Vector *lv = mv + ROWS;
                    for (unsigned i = 0; i < 4 * DT * 32; ++i) o[i] = Q6_V_vzero();
                    for (unsigned i = 0; i < ROWS; ++i) { mv[i] = minus; lv[i] = Q6_V_vzero(); }
                }
            });
            const int64_t hi_set = visible(g1 - 1);
#if !defined(FTT_ATTN_NO_PIPE)
            const int64_t nblocks = (hi_set + BC - 1) / BC;
            auto nk_b = [&](int64_t b, int64_t g) -> unsigned {  // 0: the group sees none of block b
                const int64_t hi = visible(g), k0 = b * BC;
                if (k0 >= hi) return 0;
                return unsigned((hi - k0 + 31) / 32 < NKT ? (hi - k0 + 31) / 32 : NKT);
            };
            auto nkset_b = [&](int64_t b) -> unsigned {
                const int64_t k0 = b * BC;
                return unsigned((hi_set - k0 + 31) / 32 < NKT ? (hi_set - k0 + 31) / 32 : NKT);
            };
            auto kslot = [&](int64_t b) { return base + k_off + uint32_t(b % kv_slots) * kv_slot; };
            auto stage_b = [&](int64_t b, unsigned begin, unsigned end, unsigned part) {
                if (begin >= end) return;
                uint8_t *kd = kslot(b), *vd = kd + NKT * DT * TILE;
                if (use_stage)
                    stage_tiles_dma_v73<HeadDim>(row_of, value_offset, b * BC, begin, end, kd, vd,
                                             base + hmx_vtcm_bytes - (part + 1) * stage_part, g_attn_rings[part]);
                else
                    stage_tiles<HeadDim>(row_of, value_offset, b * BC, begin, end, kd, vd);
            };
            auto s_b = [&](int64_t b) {  // S = Q K^T of every group
                uint8_t *kd = kslot(b);
                with_hmx([&] {
                    for (int64_t gi = 0; gi < count; ++gi) {
                        const unsigned nk = nk_b(b, g0 + gi);
                        uint8_t *G = group_at(gi);
                        for (unsigned r = 0; r < 4; ++r)
                            for (unsigned j = 0; j < nk; ++j) {
                                hexkl_micro_hmx_acc_clear_f16();
                                mm(G + q_part + r * DT * TILE, kd + j * DT * TILE, DT);
                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(G + s_part + (r * NKT + j) * TILE - base)))
                                    __builtin_trap();
                            }
                    }
                });
            };
            auto pv_b = [&](int64_t b) {  // P V of every group
                uint8_t *vd = kslot(b) + NKT * DT * TILE;
                with_hmx([&] {
                    for (int64_t gi = 0; gi < count; ++gi) {
                        const unsigned nk = nk_b(b, g0 + gi);
                        if (!nk) continue;
                        uint8_t *G = group_at(gi);
                        for (unsigned r = 0; r < 4; ++r)
                            for (unsigned n = 0; n < DT; ++n) {
                                hexkl_micro_hmx_acc_clear_f16();
                                mm(G + s_part + r * NKT * TILE, vd + n * NKT * TILE, nk);
                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(G + pv_part + (r * DT + n) * TILE - base)))
                                    __builtin_trap();
                            }
                    }
                });
            };
            // SoftmaxF16: the FP16 online softmax (llama.cpp flash attention's form): the scores in base 2 as FP16, the
            // row maximum in FP16, P = exp2(s - m) by the FP16 polynomial straight into the tiles; the row
            // sums and the corrections in FP32. Both rows of a pair share one key limit (rows 4 t + h).
            auto sm_b = [&](int64_t sb, int64_t begin, int64_t end) {  // online softmax of block sb
                if constexpr (SoftmaxF16) {
                    const HVX_Vector scale2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(
                        Q6_Vhf_vcvt_VsfVsf(hvx_f32(scale * 1.44269504088896341f), hvx_f32(scale * 1.44269504088896341f)), Q6_V_vzero()));
                    const HVX_Vector minus_hf = Q6_Vh_vsplat_R(0xFBFF);  // -65504
                    alignas(128) int16_t lane_keys_b[64];
                    for (int k = 0; k < 64; ++k) lane_keys_b[k] = int16_t(k / 2);
                    const HVX_Vector lane_keys = *reinterpret_cast<const HVX_Vector *>(lane_keys_b);
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / 64;
                        const unsigned r = unsigned(item % 64) / 16, q = unsigned(item % 16);
                        const unsigned nk = nk_b(sb, g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = (g0 + gi) * GROUP;
                        uint8_t *G = group_at(gi);
                        uint8_t *stile = G + s_part;
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part), *lv = mv + ROWS, *cv = lv + ROWS;
                        const unsigned R0 = r * 32 + 2 * q;
                        int64_t lim = position + t0 + R0 / 4;
                        if (lim > kvlen - 1) lim = kvlen - 1;
                        HVX_Vector x[NKT];
                        HVX_Vector mx = minus_hf;
                        for (unsigned j = 0; j < nk; ++j) {
                            HVX_Vector v = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(
                                reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q], scale2));
                            const int rel = int(lim - (sb * BC + 32 * j));
                            if (rel < 31) v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_keys, Q6_Vh_vsplat_R(rel < -1 ? -1 : rel)), minus_hf, v);
                            x[j] = v;
                            mx = Q6_Vhf_vmax_VhfVhf(mx, v);
                        }
                        for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));  // per parity
                        // the row maxima (FP16 lanes 0 and 1) and the running state in FP32 (base 2)
                        const HVX_VectorPair mw = Q6_Wsf_vcvt_Vhf(mx);
                        const HVX_Vector m_new_row[2] = {Q6_Vsf_vmax_VsfVsf(mv[R0], Q6_V_lo_W(mw)), Q6_Vsf_vmax_VsfVsf(mv[R0 + 1], Q6_V_hi_W(mw))};
                        const HVX_Vector m_pair = Q6_Vhf_vcvt_VsfVsf(m_new_row[0], m_new_row[1]);  // lanes 2c + par
                        HVX_Vector sum[2] = {Q6_V_vzero(), Q6_V_vzero()};
                        for (unsigned j = 0; j < nk; ++j) {
                            const HVX_Vector p = hvx_exp2_f16_v73(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x[j], m_pair)));
                            reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] = p;
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(p);
                            sum[0] = Q6_Vsf_vadd_VsfVsf(sum[0], Q6_V_lo_W(w));
                            sum[1] = Q6_Vsf_vadd_VsfVsf(sum[1], Q6_V_hi_W(w));
                        }
                        HVX_Vector c2[2];
                        for (unsigned par = 0; par < 2; ++par) {
                            HVX_Vector s = sum[par];
                            for (int k = 64; k >= 4; k >>= 1) s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, k));
                            sum[par] = s;
                            // correction exp2(m_old - m_new) in FP32 (exp(x ln 2))
                            c2[par] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(mv[R0 + par], m_new_row[par]), hvx_f32(0.693147180559945f)), floor_arg);
                        }
                        hvx_exp_n(c2);
                        for (unsigned par = 0; par < 2; ++par) {
                            cv[R0 + par] = c2[par];
                            mv[R0 + par] = m_new_row[par];
                            lv[R0 + par] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[R0 + par], c2[par]), sum[par]);
                        }
                    }
                } else {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / 64;
                        const unsigned r = unsigned(item % 64) / 16, q = unsigned(item % 16);
                        const unsigned nk = nk_b(sb, g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = (g0 + gi) * GROUP;
                        uint8_t *G = group_at(gi);
                        uint8_t *stile = G + s_part;
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part), *lv = mv + ROWS, *cv = lv + ROWS;
                        HVX_Vector x[2][NKT];
                        for (unsigned j = 0; j < NKT; ++j) {
                            if (j < nk) {
                                const HVX_VectorPair w =
                                    Q6_Wsf_vcvt_Vhf(reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q]);
                                x[0][j] = Q6_V_lo_W(w);
                                x[1][j] = Q6_V_hi_W(w);
                            } else {
                                x[0][j] = x[1][j] = minus;
                            }
                        }
                        for (unsigned par = 0; par < 2; ++par) {
                            const unsigned R = r * 32 + 2 * q + par;
                            int64_t lim = position + t0 + R / 4;  // last visible key
                            if (lim > kvlen - 1) lim = kvlen - 1;
                            HVX_Vector mx = minus;
                            for (unsigned j = 0; j < nk; ++j) {
                                const int rel = int(lim - (sb * BC + 32 * j));  // lanes above rel are masked
                                HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], vscale);
                                v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(rel)), minus, v);
                                x[par][j] = v;
                                mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                            }
                            const HVX_Vector mold = mv[R], mnew = Q6_Vsf_vmax_VsfVsf(mold, hmax(mx));
                            HVX_Vector e[NKT + 1];
                            for (unsigned j = 0; j < NKT; ++j)
                                e[j] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[par][j], mnew), floor_arg);
                            e[NKT] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(mold, mnew), floor_arg);
                            hvx_exp_n(e);
                            HVX_Vector sum = Q6_V_vzero();
                            for (unsigned j = 0; j < nk; ++j) {
                                x[par][j] = e[j];
                                sum = Q6_Vsf_vadd_VsfVsf(sum, x[par][j]);
                            }
                            cv[R] = e[NKT];
                            mv[R] = mnew;
                            lv[R] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[R], e[NKT]), hsum(sum));
                        }
                        for (unsigned j = 0; j < nk; ++j)
                            reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] = Q6_Vhf_vcvt_VsfVsf(x[0][j], x[1][j]);
                    }
                }
            };
            auto ou_b = [&](int64_t ob, int64_t begin, int64_t end) {  // O = diag(c) O + P V of block ob
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / (4 * DT);
                        if (!nk_b(ob, g0 + gi)) continue;
                        const unsigned r = unsigned(item % (4 * DT)) / DT, n = unsigned(item % DT);
                        uint8_t *G = group_at(gi);
                        const HVX_Vector *cv = reinterpret_cast<const HVX_Vector *>(G + m_part) + 2 * ROWS;
                        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + pv_part + (r * DT + n) * TILE);
                        HVX_Vector *oo = reinterpret_cast<HVX_Vector *>(G + o_part) + (r * DT + n) * 32;
                        for (unsigned q = 0; q < 16; ++q) {
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                            const unsigned R = r * 32 + 2 * q;
                            oo[2 * q] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q], cv[R]), Q6_V_lo_W(w));
                            oo[2 * q + 1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q + 1], cv[R + 1]), Q6_V_hi_W(w));
                        }
                    }
            };
            {
                const unsigned n0 = nkset_b(0);
                parallel_for(n0, [&](int64_t begin, int64_t end) {
                    stage_b(0, unsigned(begin), unsigned(end), unsigned((begin * pool_parts + n0 - 1) / n0));
                });
            }
            const int64_t ou_items = count * 4 * DT;
            for (int64_t b = 0; b < nblocks; ++b) {
                unsigned pv_ready = 0;
                const unsigned nk_next = b + 1 < nblocks ? nkset_b(b + 1) : 0;
                auto job_a = [&](unsigned part) {
                    if (part == 0) {  // HMX: P V of the previous block, then this block's scores
                        if (b > 0) pv_b(b - 1);
                        __atomic_store_n(&pv_ready, 1u, __ATOMIC_RELEASE);
                        s_b(b);
                        return;
                    }
                    const unsigned w = part - 1, nw = pool_parts - 1;
                    stage_b(b + 1, nk_next * w / nw, nk_next * (w + 1) / nw, part);
                    if (b > 0) {
                        while (!__atomic_load_n(&pv_ready, __ATOMIC_ACQUIRE)) __asm__ __volatile__("pause(#8)" ::: "memory");
                        ou_b(b - 1, ou_items * w / nw, ou_items * (w + 1) / nw);
                    }
                };
                parallel_parts([](void *c, unsigned part, unsigned) { (*static_cast<decltype(job_a) *>(c))(part); }, &job_a);
                parallel_for(count * 64, [&](int64_t begin, int64_t end) { sm_b(b, begin, end); });
            }
            pv_b(nblocks - 1);
            parallel_for(ou_items, [&](int64_t begin, int64_t end) { ou_b(nblocks - 1, begin, end); });
#else
            static_assert(!SoftmaxF16, "the FP16 softmax is implemented in the pipelined form only");
            for (int64_t kb = 0; kb < hi_set; kb += BC) {
                const unsigned nk_set = unsigned((hi_set - kb + 31) / 32 < NKT ? (hi_set - kb + 31) / 32 : NKT);
                auto nk_of = [&](int64_t g) -> unsigned {  // 0: the group sees none of this block
                    const int64_t hi = visible(g);
                    if (kb >= hi) return 0;
                    return unsigned((hi - kb + 31) / 32 < NKT ? (hi - kb + 31) / 32 : NKT);
                };
                parallel_for(nk_set, [&](int64_t begin, int64_t end) {
                    if (use_stage) {
                        const int64_t part = (begin * pool_parts + nk_set - 1) / nk_set;
                        stage_tiles_dma_v73<HeadDim>(row_of, value_offset, kb, unsigned(begin), unsigned(end), kbuf, vbuf,
                                                 base + hmx_vtcm_bytes - (part + 1) * stage_part, g_attn_rings[part]);
                    } else {
                        stage_tiles<HeadDim>(row_of, value_offset, kb, unsigned(begin), unsigned(end), kbuf, vbuf);
                    }
                });
                // S = Q K^T of every group
                with_hmx([&] {
                    for (int64_t gi = 0; gi < count; ++gi) {
                        const unsigned nk = nk_of(g0 + gi);
                        uint8_t *G = group_at(gi);
                        for (unsigned r = 0; r < 4; ++r)
                            for (unsigned j = 0; j < nk; ++j) {
                                hexkl_micro_hmx_acc_clear_f16();
                                mm(G + q_part + r * DT * TILE, kbuf + j * DT * TILE, DT);
                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(G + s_part + (r * NKT + j) * TILE - base)))
                                    __builtin_trap();
                            }
                    }
                });
                // online softmax per row pair (group, r, q); P back into the S tiles (FP16)
                parallel_for(count * 64, [&](int64_t begin, int64_t end) {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / 64;
                        const unsigned r = unsigned(item % 64) / 16, q = unsigned(item % 16);
                        const unsigned nk = nk_of(g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = (g0 + gi) * GROUP;
                        uint8_t *G = group_at(gi);
                        uint8_t *stile = G + s_part;
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part), *lv = mv + ROWS, *cv = lv + ROWS;
                        HVX_Vector x[2][NKT];
                        for (unsigned j = 0; j < NKT; ++j) {
                            if (j < nk) {
                                const HVX_VectorPair w =
                                    Q6_Wsf_vcvt_Vhf(reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q]);
                                x[0][j] = Q6_V_lo_W(w);
                                x[1][j] = Q6_V_hi_W(w);
                            } else {
                                x[0][j] = x[1][j] = minus;
                            }
                        }
                        for (unsigned par = 0; par < 2; ++par) {
                            const unsigned R = r * 32 + 2 * q + par;
                            int64_t lim = position + t0 + R / 4;  // last visible key
                            if (lim > kvlen - 1) lim = kvlen - 1;
                            HVX_Vector mx = minus;
                            for (unsigned j = 0; j < nk; ++j) {
                                const int rel = int(lim - (kb + 32 * j));  // lanes above rel are masked
                                HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], vscale);
                                v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(rel)), minus, v);
                                x[par][j] = v;
                                mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                            }
                            const HVX_Vector mold = mv[R], mnew = Q6_Vsf_vmax_VsfVsf(mold, hmax(mx));
                            HVX_Vector e[NKT + 1];
                            for (unsigned j = 0; j < NKT; ++j)
                                e[j] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(x[par][j], mnew), floor_arg);
                            e[NKT] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vsub_VsfVsf(mold, mnew), floor_arg);
                            hvx_exp_n(e);
                            HVX_Vector sum = Q6_V_vzero();
                            for (unsigned j = 0; j < nk; ++j) {
                                x[par][j] = e[j];
                                sum = Q6_Vsf_vadd_VsfVsf(sum, x[par][j]);
                            }
                            cv[R] = e[NKT];
                            mv[R] = mnew;
                            lv[R] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(lv[R], e[NKT]), hsum(sum));
                        }
                        for (unsigned j = 0; j < nk; ++j)
                            reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] = Q6_Vhf_vcvt_VsfVsf(x[0][j], x[1][j]);
                    }
                });
                // P V of every group
                with_hmx([&] {
                    for (int64_t gi = 0; gi < count; ++gi) {
                        const unsigned nk = nk_of(g0 + gi);
                        if (!nk) continue;
                        uint8_t *G = group_at(gi);
                        for (unsigned r = 0; r < 4; ++r)
                            for (unsigned n = 0; n < DT; ++n) {
                                hexkl_micro_hmx_acc_clear_f16();
                                mm(G + s_part + r * NKT * TILE, vbuf + n * NKT * TILE, nk);
                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, uint32_t(G + pv_part + (r * DT + n) * TILE - base)))
                                    __builtin_trap();
                            }
                    }
                });
                // O = diag(c) O + P V
                parallel_for(count * 4 * DT, [&](int64_t begin, int64_t end) {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / (4 * DT);
                        if (!nk_of(g0 + gi)) continue;
                        const unsigned r = unsigned(item % (4 * DT)) / DT, n = unsigned(item % DT);
                        uint8_t *G = group_at(gi);
                        const HVX_Vector *cv = reinterpret_cast<const HVX_Vector *>(G + m_part) + 2 * ROWS;
                        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + pv_part + (r * DT + n) * TILE);
                        HVX_Vector *oo = reinterpret_cast<HVX_Vector *>(G + o_part) + (r * DT + n) * 32;
                        for (unsigned q = 0; q < 16; ++q) {
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                            const unsigned R = r * 32 + 2 * q;
                            oo[2 * q] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q], cv[R]), Q6_V_lo_W(w));
                            oo[2 * q + 1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q + 1], cv[R + 1]), Q6_V_hi_W(w));
                        }
                    }
                });
            }
#endif
            // The partial state of every row of the set's groups.
            parallel_for(count, [&](int64_t begin, int64_t end) {
                for (int64_t gi = begin; gi < end; ++gi) {
                    const int64_t t0 = (g0 + gi) * GROUP;
                    uint8_t *G = group_at(gi);
                    const HVX_Vector *o = reinterpret_cast<const HVX_Vector *>(G + o_part);
                    const HVX_Vector *mv = reinterpret_cast<const HVX_Vector *>(G + m_part), *lv = mv + ROWS;
                    for (unsigned r = 0; r < 4; ++r)
                        for (unsigned q = 0; q < 32; ++q) {
                            const unsigned R = r * 32 + q;
                            if (t0 + R / 4 >= tokens) continue;
                            const int64_t state = (t0 + R / 4) * q_heads + vh * 4 + R % 4;
                            // the FP16 form keeps the maximum in base 2: back to natural units
                            *max_at(state) = SoftmaxF16 ? lane0(mv[R]) * 0.693147180559945f : lane0(mv[R]);
                            *sum_at(state) = lane0(lv[R]);
                            float *acc = acc_at(state);
                            for (unsigned n = 0; n < DT; ++n)
                                *reinterpret_cast<HVX_UVector *>(acc + 32 * n) = o[(r * DT + n) * 32 + q];
                        }
                }
            });
        }
    }
    if (hvx_locked) qurt_hvx_unlock();
    hmx_release();
    return true;
}

#else

template <int HeadDim, bool SoftmaxF16 = false, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx_v73(QueryAt, MaxAt, SumAt, AccAt, KeyRow, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  float) { return false; }

#endif

}  // namespace hexagon
}  // namespace ftt
