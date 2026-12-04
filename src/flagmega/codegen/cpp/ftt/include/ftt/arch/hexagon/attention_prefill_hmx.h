/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Paged-attention partials of a prefill chunk on HMX (Hexagon v73): flash
// attention over the paged FP16 cache for every query row of the call, the
// I8 experiment kernel (q35_attn_hmx.c) in FlagMega's buffers.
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

namespace attention_prefill {

// 2^x in FP16 for x in [-24, 0] (llama.cpp ggml-hexagon hvx_vec_exp2_f16, MIT).
inline HVX_Vector hvx_exp2_f16(HVX_Vector x_v) {
    const HVX_Vector zero_v = Q6_V_vzero(), half_hf_v = Q6_Vh_vsplat_R(0x3800);
    x_v = Q6_Vhf_vmax_VhfVhf(Q6_Vh_vsplat_R(0xCE00), x_v);  // -24
    HVX_Vector x_minus_half = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x_v, half_hf_v));
    HVX_Vector k_v = Q6_Vh_equals_Vhf(x_minus_half);
    HVX_Vector f_v = Q6_Vhf_equals_Vh(k_v);
    HVX_Vector x_qf16 = Q6_Vqf16_vsub_VhfVhf(x_v, f_v);
    HVX_Vector y = Q6_Vqf16_vmpy_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x090c), zero_v), x_qf16);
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

using attn_stage_ring = udma_ring;
inline udma_ring (&g_attn_rings)[pool_parts] = g_udma_rings;

inline udma_descriptor *attn_stage_rows(udma_ring &r, const void *src, void *dst, unsigned row_bytes,
                                        unsigned src_stride, bool bypass = false) {
    if (!r.tail) r.tail = &r.descriptors[udma_ring_size - 1];
    udma_descriptor *x = &r.descriptors[r.next++ % udma_ring_size];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;  // 2D
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (bypass) {
        x->src_bypass = 1;
        x->dst_bypass = 1;
    }
#else
    (void)bypass;
#endif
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
inline void stage_tiles_dma(KeyRow key_row, int64_t value_offset, int64_t first, unsigned j_begin, unsigned j_end,
                            uint8_t *kdst, uint8_t *vdst, uint8_t *stage, udma_ring &ring, bool bypass = false) {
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
        dk[j - j_begin] = attn_stage_rows(ring, r0, buf, row_bytes, unsigned(stride), bypass);
        dv[j - j_begin] = attn_stage_rows(ring, r0 + value_offset * 2, buf + 32 * row_bytes, row_bytes, unsigned(stride), bypass);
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

}  // namespace attention_prefill

// The partials of `tokens` (a multiple of 32) query rows at positions
// position .. position + tokens - 1 of a chunk; state s = token * q_heads + head.
// query_at(s), acc_at(s): HeadDim contiguous FP32 values; max_at(s), sum_at(s):
// one FP32 value; key_row(kv_head, token): the paged cache's key row (its value
// row at + value_offset). Returns false when the geometry or VTCM does not fit.
template <int HeadDim, bool SoftmaxF16 = false, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx(QueryAt query_at, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                  int64_t value_offset, int64_t position, int64_t tokens, int64_t q_heads,
                                  int64_t kv_heads, float scale) {
    using namespace attention_prefill;
    constexpr unsigned DT = HeadDim / 32;
    if (HeadDim % 64 || tokens < 1 || kv_heads < 1 || q_heads % (kv_heads * 2)) return false;
    const unsigned hpk = (q_heads % (kv_heads * 4) == 0) ? 4u : 2u;
    const unsigned hpk_shift = (hpk == 4u) ? 2u : 1u;
    const unsigned hpk_mask = hpk - 1u;
    const unsigned group = ROWS >> hpk_shift;  // 32 tokens (hpk=4) or 64 tokens (hpk=2) per 128-row HMX group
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
    const int64_t groups = (tokens + group - 1) / group;
    const int64_t gqa_passes = (q_heads / kv_heads) >> hpk_shift;
    const int64_t total_groups = gqa_passes * groups;  // share staged KV blocks across all query heads of one KV head!
    if (g_off + group_bytes > hmx_vtcm_bytes) return false;
    // Per pool part a stage of NKT key tiles' K and V rows at the top of VTCM (when it fits after the groups).
    const uint64_t stage_part = uint64_t(NKT) * 2 * 32 * HeadDim * 2;
    int64_t set = (hmx_vtcm_bytes - g_off) / group_bytes < total_groups
        ? (hmx_vtcm_bytes - g_off) / group_bytes : total_groups;
    bool use_stage = false;
#if !defined(FTT_ATTN_NO_STAGE)
    // Reserve UDMA stage area whenever at least one full token-group pass fits alongside it.
    if (g_off + uint64_t(groups) * group_bytes + pool_parts * stage_part <= hmx_vtcm_bytes) {
        const int64_t set_with_stage = int64_t((hmx_vtcm_bytes - g_off - pool_parts * stage_part) / group_bytes);
        if (set > set_with_stage) set = set_with_stage;
        use_stage = true;
    } else {
        use_stage = g_off + uint64_t(set) * group_bytes + pool_parts * stage_part <= hmx_vtcm_bytes;
    }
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
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b),
                     minus = hvx_f32(-1e30f), floor_arg = hvx_f32(-87.0f);
    // Per-head adaptive power-of-2 Q pre-scaling prevents FP16 HMX Q*K^T overflow on no-QK-norm models
    // (e.g., MiniCPM5-15B deep layers where |K| reaches ~840) without degrading normal heads.
    float head_q_pre[256];
    float head_post_scale[256];
    bool any_downscaled = false;
    {
        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
        parallel_for(q_heads, [&](int64_t h_begin, int64_t h_end) {
            for (int64_t h = h_begin; h < h_end; ++h) {
                HVX_Vector vmx = Q6_V_vzero();
                for (int64_t t = 0; t < tokens; ++t) {
                    const float *qp = query_at(t * q_heads + h);
                    for (unsigned d = 0; d < DT; ++d) {
                        const HVX_Vector v = Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(qp + d * 32), abs_mask);
                        vmx = Q6_Vsf_vmax_VsfVsf(vmx, v);
                    }
                }
                for (int sh = 64; sh >= 4; sh >>= 1) vmx = Q6_Vsf_vmax_VsfVsf(vmx, Q6_V_vror_VR(vmx, sh));
                const float qm = lane0(vmx);
                float qp = scale;
                float ps = 1.0f;
                while (qm * qp > 0.25f && ps < 16384.0f) {
                    qp *= 0.5f;
                    ps *= 2.0f;
                }
                if (h < 256) {
                    head_q_pre[h] = qp;
                    head_post_scale[h] = ps;
                }
            }
        });
        for (int64_t h = 0; h < q_heads && h < 256; ++h)
            if (head_post_scale[h] != 1.0f) any_downscaled = true;
    }
    const bool use_f16_sm = SoftmaxF16 && !any_downscaled;
    const HVX_Vector vscale = hvx_f32(1.0f);
    auto visible = [&](int64_t g_idx) {  // keys the group's last token sees, exclusive
        const int64_t tg = g_idx % groups;
        const int64_t hi = position + tg * group + group;
        return hi > kvlen ? kvlen : hi;
    };
    // Loop over KV heads kh: pack all gqa_passes of kh into the same VTCM set so each KV block is staged ONCE!
    for (int64_t kh = 0; kh < kv_heads; ++kh) {
        auto row_of = [&](int64_t token) { return key_row(kh, token); };
        auto tg_of = [&](int64_t g_idx) { return g_idx % groups; };
        auto vh_of = [&](int64_t g_idx) { return kh * gqa_passes + (g_idx / groups); };
        for (int64_t g0 = 0; g0 < total_groups; g0 += set) {
            const int64_t g1 = g0 + set < total_groups ? g0 + set : total_groups, count = g1 - g0;
            // Q tiles (row R = hpk*t + h) and the running state, parallelized across (group, r) = count * 4
            // so all 8 HVX threads stay busy even when count == 4 (e.g. Qwen3-1.7B GQA=2).
            parallel_for(count * 4, [&](int64_t begin, int64_t end) {
                for (int64_t item = begin; item < end; ++item) {
                    const int64_t gi = item >> 2;
                    const unsigned r = unsigned(item & 3);
                    const int64_t t0 = tg_of(g0 + gi) * group;
                    const int64_t vh = vh_of(g0 + gi);
                    uint8_t *G = group_at(gi);
                    for (unsigned d = 0; d < DT; ++d) {
                        HVX_Vector *tile = reinterpret_cast<HVX_Vector *>(G + q_part + (r * DT + d) * TILE);
                        for (unsigned p = 0; p < 16; ++p) {
                            const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                            auto row = [&](unsigned R) -> HVX_Vector {  // rows past the chunk: zero (not written back)
                                if (t0 + (R >> hpk_shift) >= tokens) return Q6_V_vzero();
                                const int64_t h_idx = (vh << hpk_shift) + (R & hpk_mask);
                                const HVX_Vector vqp = hvx_f32(h_idx < 256 ? head_q_pre[h_idx] : scale);
                                return Q6_Vsf_vmpy_VsfVsf(
                                    *reinterpret_cast<const HVX_UVector *>(query_at((t0 + (R >> hpk_shift)) * q_heads + h_idx) + d * 32),
                                    vqp);
                            };
                            tile[p] = Q6_Vhf_vcvt_VsfVsf(row(R0), row(R1));
                        }
                    }
#if defined(FTT_ATTN_NO_PIPE)
                    HVX_Vector *o = reinterpret_cast<HVX_Vector *>(G + o_part) + r * DT * 32;
                    for (unsigned i = 0; i < DT * 32; ++i) o[i] = Q6_V_vzero();
#endif
                    HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part) + r * 32;
                    HVX_Vector *lv = reinterpret_cast<HVX_Vector *>(G + m_part) + ROWS + r * 32;
                    for (unsigned i = 0; i < 32; ++i) { mv[i] = minus; lv[i] = Q6_V_vzero(); }
                }
            });
            int64_t hi_set = 0;
            for (int64_t gi = 0; gi < count; ++gi) {
                const int64_t h = visible(g0 + gi);
                if (h > hi_set) hi_set = h;
            }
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
                // Older KV cache blocks (from earlier chunks) live in DDR: bypass L2;
                // the current chunk's freshly written blocks stay L2-coherent.
                const bool bypass = (b + 1) * BC <= position;
                if (use_stage)
                    stage_tiles_dma<HeadDim>(row_of, value_offset, b * BC, begin, end, kd, vd,
                                             base + hmx_vtcm_bytes - (part + 1) * stage_part, g_udma_rings[part], bypass);
                else
                    stage_tiles<HeadDim>(row_of, value_offset, b * BC, begin, end, kd, vd);
            };
            auto s_b_range = [&](int64_t b, int64_t gi_begin, int64_t gi_end) {
                uint8_t *kd = kslot(b);
                uint32_t last_off = ~0u;
                for (int64_t gi = gi_begin; gi < gi_end; ++gi) {
                    const unsigned nk = nk_b(b, g0 + gi);
                    uint8_t *G = group_at(gi);
                    for (unsigned r = 0; r < 4; ++r)
                        for (unsigned j = 0; j < nk; ++j) {
                            hexkl_micro_hmx_acc_clear_f16();
                            mm(G + q_part + r * DT * TILE, kd + j * DT * TILE, DT);
                            last_off = uint32_t(G + s_part + (r * NKT + j) * TILE - base);
                            if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_off))
                                __builtin_trap();
                        }
                }
                if (last_off != ~0u) {
                    const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_off);
                    (void)probe;
                }
            };
            auto pv_b_range = [&](int64_t b, int64_t gi_begin, int64_t gi_end) {
                uint8_t *vd = kslot(b) + NKT * DT * TILE;
                uint32_t last_off = ~0u;
                for (int64_t gi = gi_begin; gi < gi_end; ++gi) {
                    const unsigned nk = nk_b(b, g0 + gi);
                    if (!nk) continue;
                    uint8_t *G = group_at(gi);
                    for (unsigned r = 0; r < 4; ++r)
                        for (unsigned n = 0; n < DT; ++n) {
                            hexkl_micro_hmx_acc_clear_f16();
                            mm(G + s_part + r * NKT * TILE, vd + n * NKT * TILE, nk);
                            last_off = uint32_t(G + pv_part + (r * DT + n) * TILE - base);
                            if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_off))
                                __builtin_trap();
                        }
                }
                if (last_off != ~0u) {
                    const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_off);
                    (void)probe;
                }
            };
            auto s_b_locked = [&](int64_t b) { s_b_range(b, 0, count); };
            auto pv_b_locked = [&](int64_t b) { pv_b_range(b, 0, count); };
            auto pv_b = [&](int64_t b) { with_hmx([&] { pv_b_locked(b); }); };
            // SoftmaxF16: the FP16 online softmax (llama.cpp flash attention's form): the scores in base 2 as FP16, the
            // row maximum in FP16, P = exp2(s - m) by the FP16 polynomial straight into the tiles; the row
            // sums and the corrections in FP32. Both rows of a pair share one key limit (rows 4 t + h).
            auto sm_b = [&](int64_t sb, int64_t begin, int64_t end) {  // online softmax of block sb
                if (use_f16_sm) {
                    const HVX_Vector scale2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(
                        Q6_Vhf_vcvt_VsfVsf(hvx_f32(1.44269504088896341f), hvx_f32(1.44269504088896341f)), Q6_V_vzero()));
                    const HVX_Vector minus_hf = Q6_Vh_vsplat_R(0xFBFF);  // -65504
                    alignas(128) int16_t lane_keys_b[64];
                    for (int k = 0; k < 64; ++k) lane_keys_b[k] = int16_t(k / 2);
                    const HVX_Vector lane_keys = *reinterpret_cast<const HVX_Vector *>(lane_keys_b);
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / 64;
                        const unsigned r = unsigned(item % 64) / 16, q = unsigned(item % 16);
                        const unsigned nk = nk_b(sb, g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = tg_of(g0 + gi) * group;
                        uint8_t *G = group_at(gi);
                        uint8_t *stile = G + s_part;
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part), *lv = mv + ROWS, *cv = lv + ROWS;
                        const unsigned R0 = r * 32 + 2 * q;
                        int64_t lim = position + t0 + (R0 >> hpk_shift);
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
                            const HVX_Vector p = hvx_exp2_f16(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(x[j], m_pair)));
                            reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] = p;
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(p);
                            sum[0] = Q6_Vqf32_vadd_Vqf32Vsf(sum[0], Q6_V_lo_W(w));
                            sum[1] = Q6_Vqf32_vadd_Vqf32Vsf(sum[1], Q6_V_hi_W(w));
                        }
                        const HVX_Vector ln2_v = hvx_f32(0.693147180559945f);
                        HVX_Vector c2[2];
                        for (unsigned par = 0; par < 2; ++par) {
                            HVX_Vector s = Q6_Vsf_equals_Vqf32(sum[par]);
                            for (int k = 64; k >= 4; k >>= 1) s = Q6_Vsf_vadd_VsfVsf(s, Q6_V_vror_VR(s, k));
                            sum[par] = s;
                            // correction exp2(m_old - m_new) in FP32 (exp(x ln 2))
                            const HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(mv[R0 + par], m_new_row[par]));
                            c2[par] = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(diff, ln2_v)), floor_arg);
                        }
                        hvx_exp_n(c2);
                        for (unsigned par = 0; par < 2; ++par) {
                            cv[R0 + par] = c2[par];
                            mv[R0 + par] = m_new_row[par];
                            lv[R0 + par] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfVsf(lv[R0 + par], c2[par]), sum[par]));
                        }
                    }
                } else {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / 64;
                        const unsigned r = unsigned(item % 64) / 16, q = unsigned(item % 16);
                        const unsigned nk = nk_b(sb, g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = tg_of(g0 + gi) * group;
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
                            const int64_t h_idx = (vh_of(g0 + gi) << hpk_shift) + (R & hpk_mask);
                            const HVX_Vector hscale = hvx_f32(h_idx < 256 ? head_post_scale[h_idx] : 1.0f);
                            int64_t lim = position + t0 + (R >> hpk_shift);  // last visible key
                            if (lim > kvlen - 1) lim = kvlen - 1;
                            HVX_Vector mx = minus;
                            for (unsigned j = 0; j < nk; ++j) {
                                const int rel = int(lim - (sb * BC + 32 * j));  // lanes above rel are masked
                                HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], hscale);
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
                        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + pv_part + (r * DT + n) * TILE);
                        HVX_Vector *oo = reinterpret_cast<HVX_Vector *>(G + o_part) + (r * DT + n) * 32;
                        if (ob == 0) {
                            // First block overwrites O directly (eliminates 1 MB/layer zeroing + RMW!).
                            for (unsigned q = 0; q < 16; ++q) {
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                                oo[2 * q] = Q6_V_lo_W(w);
                                oo[2 * q + 1] = Q6_V_hi_W(w);
                            }
                        } else {
                            const HVX_Vector *cv = reinterpret_cast<const HVX_Vector *>(G + m_part) + 2 * ROWS;
                            for (unsigned q = 0; q < 16; ++q) {
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                                const unsigned R = r * 32 + 2 * q;
                                oo[2 * q] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                    Q6_Vqf32_vmpy_VsfVsf(oo[2 * q], cv[R]), Q6_V_lo_W(w)));
                                oo[2 * q + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                    Q6_Vqf32_vmpy_VsfVsf(oo[2 * q + 1], cv[R + 1]), Q6_V_hi_W(w)));
                            }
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
            if (count >= 2 && pool_parts >= 2) {
                // Single persistent parallel_parts + single with_hmx across ALL nblocks!
                // Use 4 slices whenever count >= 4 (e.g. Qwen3-1.7B count=4 -> 1 group/slice, GQA count=16 -> 4 groups/slice)
                // so HMX startup bubble stays minimal and slice 0 (small causal nk) feeds HVX workers immediately!
                const unsigned nslices = (count >= 4) ? 4u : 2u;
                int64_t sg_beg[4], sg_end[4], sm_beg[4], sm_end[4], ou_beg[4], ou_end[4];
                for (unsigned sl = 0; sl < nslices; ++sl) {
                    sg_beg[sl] = count * sl / nslices;
                    sg_end[sl] = count * (sl + 1) / nslices;
                    sm_beg[sl] = sg_beg[sl] * 64;
                    sm_end[sl] = sg_end[sl] * 64;
                    ou_beg[sl] = sg_beg[sl] * 4 * DT;
                    ou_end[sl] = sg_end[sl] * 4 * DT;
                }
                alignas(64) unsigned s_done[4] = {}, pv_done[4] = {};
                alignas(64) unsigned stage_cnt = 0, sm_cnt[4] = {}, ou_cnt[4] = {};
                auto job_pipe_all = [&](unsigned part) {
                    const unsigned nw = pool_parts - 1;
                    if (part == 0) {
                        with_hmx([&] {
                            for (int64_t b = 0; b < nblocks; ++b) {
                                const unsigned ub = unsigned(b);
                                if (b > 0) {
                                    while (__atomic_load_n(&stage_cnt, __ATOMIC_ACQUIRE) < ub * nw)
                                        __asm__ __volatile__("pause(#8)" ::: "memory");
                                }
                                // s_b_range writes G + s_part (100% disjoint from ou_b(b-1) reading G + pv_part!)
                                for (unsigned sl = 0; sl < nslices; ++sl) {
                                    s_b_range(b, sg_beg[sl], sg_end[sl]);
                                    __atomic_store_n(&s_done[sl], ub + 1u, __ATOMIC_RELEASE);
                                }
                                // pv(b, sl) needs sm(b, sl) AND ou(b-1, sl) finished!
                                for (unsigned sl = 0; sl < nslices; ++sl) {
                                    while (__atomic_load_n(&sm_cnt[sl], __ATOMIC_ACQUIRE) < (ub + 1u) * nw
                                           || __atomic_load_n(&ou_cnt[sl], __ATOMIC_ACQUIRE) < ub * nw)
                                        __asm__ __volatile__("pause(#8)" ::: "memory");
                                    pv_b_range(b, sg_beg[sl], sg_end[sl]);
                                    __atomic_store_n(&pv_done[sl], ub + 1u, __ATOMIC_RELEASE);
                                }
                            }
                        });
                        return;
                    }
                    const unsigned w = part - 1;
                    for (int64_t b = 0; b < nblocks; ++b) {
                        const unsigned ub = unsigned(b);
                        const unsigned nk_next = b + 1 < nblocks ? nkset_b(b + 1) : 0;
                        // kslot((b+1)%3) is guaranteed free since pv(b-2) completed before block b!
                        if (nk_next) stage_b(b + 1, nk_next * w / nw, nk_next * (w + 1) / nw, part);
                        __atomic_fetch_add(&stage_cnt, 1u, __ATOMIC_ACQ_REL);

                        for (unsigned sl = 0; sl < nslices; ++sl) {
                            while (__atomic_load_n(&s_done[sl], __ATOMIC_ACQUIRE) <= ub)
                                __asm__ __volatile__("pause(#8)" ::: "memory");
                            const int64_t len = sm_end[sl] - sm_beg[sl];
                            sm_b(b, sm_beg[sl] + len * w / nw, sm_beg[sl] + len * (w + 1) / nw);
                            __atomic_fetch_add(&sm_cnt[sl], 1u, __ATOMIC_ACQ_REL);
                        }
                        for (unsigned sl = 0; sl < nslices; ++sl) {
                            while (__atomic_load_n(&pv_done[sl], __ATOMIC_ACQUIRE) <= ub)
                                __asm__ __volatile__("pause(#8)" ::: "memory");
                            const int64_t len = ou_end[sl] - ou_beg[sl];
                            ou_b(b, ou_beg[sl] + len * w / nw, ou_beg[sl] + len * (w + 1) / nw);
                            __atomic_fetch_add(&ou_cnt[sl], 1u, __ATOMIC_ACQ_REL);
                        }
                    }
                };
                parallel_parts([](void *c, unsigned part, unsigned) { (*static_cast<decltype(job_pipe_all) *>(c))(part); }, &job_pipe_all);
            } else {
                for (int64_t b = 0; b < nblocks; ++b) {
                    unsigned pv_ready = 0;
                    const unsigned nk_next = b + 1 < nblocks ? nkset_b(b + 1) : 0;
                    auto job_a = [&](unsigned part) {
                        if (part == 0) {
                            with_hmx([&] {
                                if (b > 0) pv_b_locked(b - 1);
                                __atomic_store_n(&pv_ready, 1u, __ATOMIC_RELEASE);
                                s_b_locked(b);
                            });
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
            }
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
                        stage_tiles_dma<HeadDim>(row_of, value_offset, kb, unsigned(begin), unsigned(end), kbuf, vbuf,
                                                 base + hmx_vtcm_bytes - (part + 1) * stage_part, g_udma_rings[part]);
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
                        const int64_t t0 = tg_of(g0 + gi) * group;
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
                            const int64_t h_idx = (vh_of(g0 + gi) << hpk_shift) + (R & hpk_mask);
                            const HVX_Vector hscale = hvx_f32(h_idx < 256 ? head_post_scale[h_idx] : 1.0f);
                            int64_t lim = position + t0 + (R >> hpk_shift);  // last visible key
                            if (lim > kvlen - 1) lim = kvlen - 1;
                            HVX_Vector mx = minus;
                            for (unsigned j = 0; j < nk; ++j) {
                                const int rel = int(lim - (kb + 32 * j));  // lanes above rel are masked
                                HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], hscale);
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
            // The partial state of every row of the set's groups, parallelized across (group, r) = count * 4
            // so all 8 HVX threads stay busy when count == 4.
            parallel_for(count * 4, [&](int64_t begin, int64_t end) {
                for (int64_t item = begin; item < end; ++item) {
                    const int64_t gi = item >> 2;
                    const unsigned r = unsigned(item & 3);
                    const int64_t t0 = tg_of(g0 + gi) * group;
                    const int64_t vh = vh_of(g0 + gi);
                    uint8_t *G = group_at(gi);
                    const HVX_Vector *o = reinterpret_cast<const HVX_Vector *>(G + o_part);
                    const HVX_Vector *mv = reinterpret_cast<const HVX_Vector *>(G + m_part), *lv = mv + ROWS;
                    for (unsigned q = 0; q < 32; ++q) {
                        const unsigned R = r * 32 + q;
                        if (t0 + (R >> hpk_shift) >= tokens) continue;
                        const int64_t state = (t0 + (R >> hpk_shift)) * q_heads + (vh << hpk_shift) + (R & hpk_mask);
                        // the FP16 form keeps the maximum in base 2: back to natural units
                        *max_at(state) = use_f16_sm ? lane0(mv[R]) * 0.693147180559945f : lane0(mv[R]);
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
inline bool attention_prefill_hmx(QueryAt, MaxAt, SumAt, AccAt, KeyRow, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  float) { return false; }

#endif

}  // namespace hexagon
}  // namespace ftt
