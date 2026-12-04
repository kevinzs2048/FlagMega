/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Native Hexagon v79/v81 INT8 W8A8 HMX matrix multiply (Q8_0 panel weights x FP32 activations -> FP32 outputs).
// Uses Hexagon HMX fixed-point 64-column deep instructions (`activation.ub:deep:cm` x `weight.b:deep`,
// 64 rows x 64 cols x 32 K = 131,072 INT8 MACs = 262,144 OPS per tile step, 4x FP16-HMX peak throughput),
// UDMA weight streaming into VTCM, v81 fast FP32->FP16->UINT8 activation quantization, and lossless 2x8-bit readout.
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/math_hvx.h>

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)

namespace hmx_w8a8 {

constexpr uint32_t ACT_TILE_BYTES = 2048;   // 64 rows x 32 K uint8 (CM layout)
constexpr uint32_t WT_TILE_BYTES  = 1024;   // 32 K x 32 cols int8 (weight.b layout)
constexpr uint32_t BIAS_BANK_BYTES = 256;   // 2 HVX vectors: [0] exp/shift, [1] int32 bias
constexpr uint32_t KGROUP_TILES = 64;       // 2048 K elements per superblock
constexpr uint32_t KGROUP = KGROUP_TILES * 32;

struct w8a8_phase_stats {
    uint64_t act_us, prologue_us, pipe_us, epilogue_us, hmx_us;
};
inline w8a8_phase_stats g_w8a8_stats;

inline uint32_t act_sm_range(uint32_t n_tiles) { return 2048u * n_tiles - 1u; }
inline uint32_t wt_b_range(uint32_t n_bytes) { return ((n_bytes - 128u) & ~127u) | 0x7Fu; }
inline uint32_t out_cm_range() { return 0x3Fu << 5; }
inline uint32_t cvt_ctrl(uint32_t bank, uint32_t sat_mode, uint32_t retain_acc) {
    return (1u << 15) | ((bank & 3u) << 12) | ((sat_mode & 1u) << 1) | (retain_acc & 1u);
}
inline void load_bias_bank(const void *addr, uint32_t bank) {
    const uint32_t rs = (uint32_t(reinterpret_cast<uintptr_t>(addr)) & ~255u) | (bank & 3u);
    __asm__ __volatile__("bias = mxmem2(%0)\n" :: "r"(rs) : "memory");
}

// Dedicated 1D UDMA rings for W8A8 so 1D descriptors never mix with 2D descriptors on g_udma_rings.
inline udma_ring g_w8a8_udma_rings[pool_parts];

// 24-bit 1D UDMA transfer (v75+/v81, supports up to 16 MiB contiguous transfers with L2 bypass).
inline udma_descriptor *udma_push_contig_v81(udma_ring &ring, const void *src, void *dst, uint32_t bytes,
                                             bool src_bypass = true) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *d = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(d, 0, sizeof(*d));
    uint32_t w1 = (bytes & 0x00FFFFFFu) | (0u << 24) | (1u << 28) | ((src_bypass ? 1u : 0u) << 29);
    memcpy(reinterpret_cast<uint8_t *>(d) + 4, &w1, 4);
    d->src = src;
    d->dst = dst;
    __asm__ __volatile__(" release(%0):at" : : "r"(d));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
    ring.tail = d;
    return d;
}

// 2D L2-coherent UDMA transfer (src_bypass=0, dst_bypass=1) for strided activation rows into VTCM.
inline udma_descriptor *udma_push_2d_coherent(udma_ring &ring, const void *src, void *dst,
                                              uint32_t row_bytes, uint32_t nrows,
                                              uint32_t src_stride, uint32_t dst_stride) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *d = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(d, 0, sizeof(*d));
    d->desc_size = 1;   // 2D descriptor
    d->src_bypass = 0;  // L2-coherent read (safe when activations were just written by prior op)
    d->dst_bypass = 1;  // VTCM target
    d->src = src;
    d->dst = dst;
    d->row_size = row_bytes;
    d->nrows = nrows;
    d->src_stride = src_stride;
    d->dst_stride = dst_stride;
    __asm__ __volatile__(" release(%0):at" : : "r"(d));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
    ring.tail = d;
    return d;
}

inline HVX_Vector vmax_reduce_sf(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, s));
    return v;
}

inline HVX_Vector q8_panel_to_wb(HVX_Vector v) {
    return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v, 64), v, -2));
}

// Fast v81 quad-row activation quantization from 4 rows already staged contiguously in VTCM.
inline void quantize_act_quad_cm_rows(uint8_t *tile_row_base, float *d_a_out,
                                      const float *b0, const float *b1, const float *b2, const float *b3,
                                      uint32_t rg, uint32_t kt0, uint32_t n_kt, bool do_l2fetch) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
    if (do_l2fetch) {
        const uint32_t row_bytes = n_kt * 128;
        if (row_bytes <= 0xffff) {
            const uint64_t fcfg = (uint64_t(row_bytes) << 32) | (uint64_t(row_bytes) << 16) | 1u;
            Q6_l2fetch_AP(const_cast<float *>(b0), fcfg);
            Q6_l2fetch_AP(const_cast<float *>(b1), fcfg);
            Q6_l2fetch_AP(const_cast<float *>(b2), fcfg);
            Q6_l2fetch_AP(const_cast<float *>(b3), fcfg);
        }
    }
    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint32_t off = kt * 32;
        mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b0 + off), sign_mask));
        mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b1 + off), sign_mask));
        mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b2 + off), sign_mask));
        mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b3 + off), sign_mask));
    }
    mx0 = vmax_reduce_sf(mx0);
    mx1 = vmax_reduce_sf(mx1);
    mx2 = vmax_reduce_sf(mx2);
    mx3 = vmax_reduce_sf(mx3);
    auto lane0_f = [](HVX_Vector v) {
        const int32_t bits = Q6_R_vextract_VR(v, 0);
        float x;
        memcpy(&x, &bits, 4);
        return x;
    };
    const float a0 = lane0_f(mx0), a1 = lane0_f(mx1), a2 = lane0_f(mx2), a3 = lane0_f(mx3);
    d_a_out[0] = a0 * (1.0f / 127.0f);
    d_a_out[1] = a1 * (1.0f / 127.0f);
    d_a_out[2] = a2 * (1.0f / 127.0f);
    d_a_out[3] = a3 * (1.0f / 127.0f);
    const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
    const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
    const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
    const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
    uint8_t *dst_base = tile_row_base + size_t(kt0) * ACT_TILE_BYTES;
#if __HEXAGON_ARCH__ >= 81
    // v81 fast path: 2 K-tiles at once via Q6_Vhf_equals_Wqf32 + Q6_Vh_equals_Vhf_rnd + vdeal(-32)!
    const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
    for (uint32_t kt = 0; kt + 1 < n_kt; kt += 2) {
        const uint32_t off = kt * 32;
        HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b0 + off + 32), inv0),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b0 + off + 0), inv0))));
        HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b1 + off + 32), inv1),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b1 + off + 0), inv1))));
        HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b2 + off + 32), inv2),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b2 + off + 0), inv2))));
        HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b3 + off + 32), inv3),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b3 + off + 0), inv3))));
        HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
        HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
        HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 0) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 1) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
    }
#else
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector zp = Q6_V_vsplat_R(128), vmin = Q6_Vh_vsplat_R(1), vmax = Q6_Vh_vsplat_R(255);
    auto qrow = [&](const float *base, uint32_t off, HVX_Vector inv) -> HVX_Vector {
        const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(base + off);
        const HVX_Vector r = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v, inv), magic);
        return Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(r, magic_i), zp);
    };
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint32_t off = kt * 32;
        const HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(qrow(b1, off, inv1), qrow(b0, off, inv0)), vmin), vmax);
        const HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(qrow(b3, off, inv3), qrow(b2, off, inv2)), vmin), vmax);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt) * ACT_TILE_BYTES)[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
#endif
}

inline void quantize_activations_all(const float *A, uint8_t *vtcm, uint8_t *vtcm_act, float *vtcm_da,
                                     uint32_t act_bytes, uint32_t da_bytes,
                                     int64_t M, int64_t K, uint32_t n_row_tiles_64,
                                     uint32_t n_k_tiles, uint32_t n_groups,
                                     bool bypass_src = true, const float *const *row_sources = nullptr) {
    const uint32_t total_quads = n_row_tiles_64 * 16;
    if (row_sources) {
        // Check if row_sources is strictly contiguous with stride K; if so, take fast 1D UDMA path!
        bool contiguous = true;
        const float *base0 = row_sources[0];
        for (int64_t r = 1; r < M; ++r) {
            if (row_sources[r] != base0 + r * K) { contiguous = false; break; }
        }
        if (contiguous) {
            A = base0;
            row_sources = nullptr;
        }
    }
    const uint32_t quad_bytes = uint32_t(4 * K * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    const bool use_udma_1d = (!row_sources) && (quad_bytes <= 0x00ffffffu) && (act_bytes + da_bytes + stage_total <= hmx_vtcm_bytes);
    if (!use_udma_1d) {
        const uint32_t total_act_tasks = n_groups * total_quads;
        parallel_for(total_act_tasks, [&](int64_t begin, int64_t end) {
            for (int64_t task = begin; task < end; ++task) {
                const uint32_t g = uint32_t(task / total_quads);
                const uint32_t rem_t = uint32_t(task % total_quads);
                const uint32_t rt = rem_t / 16, rg = rem_t % 16;
                const uint32_t kt0 = g * KGROUP_TILES;
                const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                const int64_t r0 = int64_t(rt) * 64 + rg * 4;
                const uint32_t k0 = kt0 * 32;
                const float *p0 = row_sources ? row_sources[r0 + 0] + k0 : A + (r0 + 0) * K + k0;
                const float *p1 = row_sources ? row_sources[r0 + 1] + k0 : A + (r0 + 1) * K + k0;
                const float *p2 = row_sources ? row_sources[r0 + 2] + k0 : A + (r0 + 2) * K + k0;
                const float *p3 = row_sources ? row_sources[r0 + 3] + k0 : A + (r0 + 3) * K + k0;
                quantize_act_quad_cm_rows(
                    vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES,
                    vtcm_da + size_t(g) * M + r0,
                    p0, p1, p2, p3,
                    rg, kt0, n_kt, true);
            }
        });
        return;
    }
    uint8_t *stage_base = vtcm + hmx_vtcm_bytes - stage_total;
    const bool use_bypass = bypass_src && ((uint64_t(M) * uint64_t(K) * 4ull) > (1024ull * 1024ull));
    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = {
            stage_base + part * stage_per_part,
            stage_base + part * stage_per_part + quad_aligned,
        };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) -> udma_descriptor * {
            const int64_t r0 = int64_t(q) * 4;
            return udma_push_contig_v81(ring, A + r0 * K, sbuf[b], quad_bytes, use_bypass);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u);
            const int nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q / 16, rg = q % 16;
            const int64_t r0 = int64_t(q) * 4;
            const float *base = reinterpret_cast<const float *>(sbuf[cur]);
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint32_t kt0 = g * KGROUP_TILES;
                const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                const uint32_t k0 = kt0 * 32;
                quantize_act_quad_cm_rows(
                    tile_row_base,
                    vtcm_da + size_t(g) * M + r0,
                    base + 0 * K + k0, base + 1 * K + k0, base + 2 * K + k0, base + 3 * K + k0,
                    rg, kt0, n_kt, false);
            }
        }
    };
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        (*static_cast<decltype(worker) *>(opaque))(part, parts);
    }, &worker);
}

// Rescale one FlagMega Q8_0 panel superblock ALREADY STAGED IN VTCM (`panel_pairs`) into HMX `weight.b` tiles!
inline void rescale_q8_0_panel_superblock_vtcm(const unsigned char *panel_pairs, uint32_t n_pairs,
                                               uint8_t *dst_wt, size_t dst_tile_stride,
                                               float *dst_scales, HVX_Vector *bias_out) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max_d0 = Q6_V_vzero(), v_max_d1 = Q6_V_vzero();
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(panel_pairs + p * q8_0_pair_bytes + 2048));
        v_max_d0 = Q6_Vsf_vmax_VsfVsf(v_max_d0, Q6_V_vand_VV(Q6_V_lo_W(d), abs_mask));
        v_max_d1 = Q6_Vsf_vmax_VsfVsf(v_max_d1, Q6_V_vand_VV(Q6_V_hi_W(d), abs_mask));
    }
    const HVX_Vector v_max_sf = Q6_Vsf_vmax_VsfVsf(v_max_d0, v_max_d1);
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_max_sf, hvx_f32(1e-30f));
    const HVX_Vector v_inv127 = Q6_V_vmux_QVV(q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_max_sf), hvx_f32(127.0f)), Q6_V_vzero());

    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_neg1_h = Q6_Vh_vsplat_R(-1);
    const HVX_VectorPair vp_tie = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);

    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto scale_to_mb4 = [&](HVX_Vector d_sf) -> HVX_Vector {
        const HVX_Vector mi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, v_inv127), magic), magic_i);
        const HVX_Vector mh = Q6_Vh_vpacke_VwVw(mi, mi);
        return Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(mh, mh)));
    };

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const unsigned char *pair_ptr = panel_pairs + p * q8_0_pair_bytes;
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(pair_ptr + 2048));
        const HVX_Vector mb[2] = {scale_to_mb4(Q6_V_lo_W(d)), scale_to_mb4(Q6_V_hi_W(d))};
        for (int j = 0; j < 2; ++j) {
            const unsigned char *src_tile = pair_ptr + j * 1024;
            auto *dst_tile = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(2 * p + j) * dst_tile_stride);
            const HVX_Vector m_b4 = mb[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const HVX_Vector q0 = q8_panel_to_wb(*reinterpret_cast<const HVX_UVector *>(src_tile + (2 * i + 0) * 128));
                const HVX_Vector q1 = q8_panel_to_wb(*reinterpret_cast<const HVX_UVector *>(src_tile + (2 * i + 1) * 128));
                const HVX_VectorPair p01 = Q6_Wh_vmpy_VbVb(q0, m_b4);
                const HVX_VectorPair p23 = Q6_Wh_vmpyacc_WhVbVb(vp_tie, q1, m_b4);
                const HVX_Vector w0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p01), Q6_V_lo_W(p01), 7);
                const HVX_Vector w1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p23), Q6_V_lo_W(p23), 7);
                dst_tile[2 * i + 0] = w0;
                dst_tile[2 * i + 1] = w1;
                v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, w0, v_ones), w1, v_ones);
                v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(w0), v_ones), Q6_Vb_vabs_Vb(w1), v_ones);
            }
        }
    }

    const HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    const HVX_Vector v_p = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    const HVX_Vector v_rnd = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    const HVX_Vector v_ib = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd),
                                            Q6_Vw_vasl_VwR(v_sum_w, 7));
    const HVX_Vector v_pow2 = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *reinterpret_cast<HVX_Vector *>(dst_scales) =
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_max_sf, hvx_f32(128.0f / 127.0f)), v_pow2);

    const HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    const HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

inline bool q8_0_hmx_w8a8_gemm(const float *A, const unsigned char *W_panel, float *out,
                               int64_t M, int64_t N, int64_t K, int64_t out_stride) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t panel_bytes = uint32_t((K / 64) * q8_0_pair_bytes);
    const uint32_t max_grp_bytes = ((KGROUP_TILES / 2) * q8_0_pair_bytes + 2047u) & ~2047u;  // 70 KB

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    // Double-buffered UDMA staging per worker (2 * 70 KB = 140 KB * 8 = 1.12 MiB)
    const uint32_t dma_stage_per_part = 2 * max_grp_bytes;
    const uint32_t dma_stage_total = pool_parts * dma_stage_per_part;
    if (act_bytes + da_bytes + dma_stage_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dma_stage_total;
    const uint32_t per_pair_wt = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t per_pair_bias = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t per_pair_dw = 2 * n_groups * 128;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;
    const uint32_t per_pair_total = ((per_pair_wt + per_pair_bias + per_pair_dw + per_pair_out) + 2047u) & ~2047u;
    uint32_t c_pairs = (rem / 2) / per_pair_total;
    if (c_pairs == 0) return false;
    if (c_pairs > 16) c_pairs = 16;
    if (c_pairs > n_col_tiles / 2) c_pairs = n_col_tiles / 2;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dma_stage_base = vtcm + hmx_vtcm_bytes - dma_stage_total;
    const uint32_t slot_stride = (c_pairs * per_pair_total + 2047u) & ~2047u;
    uint8_t *slot_base[2] = { vtcm + act_bytes + da_bytes, vtcm + act_bytes + da_bytes + slot_stride };
    const uint32_t wt_off = 0;
    const uint32_t bias_off = (c_pairs * per_pair_wt + 2047u) & ~2047u;
    const uint32_t dw_off = (bias_off + c_pairs * per_pair_bias + 2047u) & ~2047u;
    const uint32_t out_off = (dw_off + c_pairs * per_pair_dw + 2047u) & ~2047u;

    uint64_t t_start = HAP_perf_get_time_us();
    quantize_activations_all(A, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                             M, K, n_row_tiles_64, n_k_tiles, n_groups);
    uint64_t t_act = HAP_perf_get_time_us();

    // UDMA double-buffered weight preparation into VTCM!
    auto prep_weights_slice = [&](uint32_t s, uint32_t cp0, uint32_t n_cp, unsigned w, unsigned nw, unsigned ring_part) {
        const uint32_t n_panels = n_cp * 2;
        const uint32_t total_tasks = n_panels * n_groups;
        const uint32_t t_begin = total_tasks * w / nw, t_end = total_tasks * (w + 1) / nw;
        if (t_begin >= t_end) return;
        uint8_t *wt_base = slot_base[s] + wt_off;
        uint8_t *bias_base = slot_base[s] + bias_off;
        float *dw_base = reinterpret_cast<float *>(slot_base[s] + dw_off);
        uint8_t *st_buf[2] = {
            dma_stage_base + ring_part * dma_stage_per_part,
            dma_stage_base + ring_part * dma_stage_per_part + max_grp_bytes,
        };
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        auto issue_task = [&](uint32_t task, int b) -> udma_descriptor * {
            const uint32_t lp = task / n_groups, g = task % n_groups;
            const uint32_t global_panel = cp0 * 2 + lp;
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            const unsigned char *src = W_panel + size_t(global_panel) * panel_bytes + size_t(kt0 / 2) * q8_0_pair_bytes;
            return udma_push_contig_v81(ring, src, st_buf[b], (n_kt / 2) * q8_0_pair_bytes);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue_task(t_begin, 0);
        for (uint32_t task = t_begin; task < t_end; ++task) {
            const int cur = int((task - t_begin) & 1u);
            const int nxt = cur ^ 1;
            if (task + 1 < t_end) pend[nxt] = issue_task(task + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t lp = task / n_groups, g = task % n_groups;
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            uint8_t *dst_wt = wt_base + (size_t(lp >> 1) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES) + (lp & 1) * WT_TILE_BYTES;
            auto *dst_bias = reinterpret_cast<HVX_Vector *>(bias_base + ((size_t(lp) * n_groups + g) * 2) * BIAS_BANK_BYTES);
            float *dst_dw = dw_base + (size_t(lp) * n_groups + g) * 32;
            rescale_q8_0_panel_superblock_vtcm(st_buf[cur], n_kt / 2, dst_wt, 2 * WT_TILE_BYTES, dst_dw, dst_bias);
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t cp0, uint32_t n_cp, unsigned w, unsigned nw) {
        const uint32_t n_panels = n_cp * 2;
        const uint32_t total_tasks = n_row_tiles_64 * n_panels;
        const uint32_t t_begin = total_tasks * w / nw, t_end = total_tasks * (w + 1) / nw;
        const uint8_t *out_base = slot_base[s] + out_off;
        const float *dw_base = reinterpret_cast<const float *>(slot_base[s] + dw_off);
        const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
        for (uint32_t task = t_begin; task < t_end; ++task) {
            const uint32_t rt = task / n_panels, lp = task % n_panels;
            const int64_t col0 = int64_t(cp0 * 2 + lp) * 32;
            for (uint32_t rg = 0; rg < 16; ++rg) {
                const int64_t r0 = int64_t(rt) * 64 + rg * 4;
                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + lp) * 2;
                    const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(
                        reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
                    const HVX_Vector v_lo_u8 =
                        reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                    const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                    const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                    const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(lp) * n_groups + g) * 32);
                    const float *da = vtcm_da + size_t(g) * M + r0;
                    int32_t d0, d1, d2, d3;
                    memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), d0), Q6_Vqf32_equals_Vsf(dw)));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), d1), Q6_Vqf32_equals_Vsf(dw)));
                    acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), d2), Q6_Vqf32_equals_Vsf(dw)));
                    acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), d3), Q6_Vqf32_equals_Vsf(dw)));
                }
                hmx2_store_row(out + (r0 + 0) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc0));
                hmx2_store_row(out + (r0 + 1) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc1));
                hmx2_store_row(out + (r0 + 2) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc2));
                hmx2_store_row(out + (r0 + 3) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc3));
            }
        }
    };

    uint64_t hmx_acc_us = 0;
    auto hmx_compute_slot = [&](uint32_t s, uint32_t n_cp) {
        uint64_t ht0 = HAP_perf_get_time_us();
        const uint32_t n_panels = n_cp * 2;
        const uint8_t *wt_base = slot_base[s] + wt_off;
        const uint8_t *bias_base = slot_base[s] + bias_off;
        uint8_t *out_base = slot_base[s] + out_off;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1);
        const uint32_t cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1);
        const uint32_t cvt_s_lo = cvt_ctrl(3, 1, 0);
        if (!hmx_lock()) __builtin_trap();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_cp; ++p) {
                const uint32_t j = p * 2;
                const uint8_t *wt_pair = wt_base + (size_t(p) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES);
                load_bias_bank(bias_base + ((size_t(j + 0) * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_base + ((size_t(j + 0) * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_base + ((size_t(j + 1) * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_base + ((size_t(j + 1) * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + j) * 2;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
                    __asm__ __volatile__(
                        "cvt.ub = acc(%0)\n"
                        "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n"
                        "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n"
                        "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n"
                        "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
        hmx_unlock();
        hmx_acc_us += HAP_perf_get_time_us() - ht0;
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) {
        const uint32_t left = total_pairs - c * c_pairs;
        return left < c_pairs ? left : c_pairs;
    };

    struct prep_ctx { decltype(prep_weights_slice) *fn; uint32_t s, cp0, n_cp; } p0{&prep_weights_slice, 0, chunk_cp0(0), chunk_ncp(0)};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &c = *static_cast<prep_ctx *>(opaque);
        (*c.fn)(c.s, c.cp0, c.n_cp, part, parts, part);
    }, &p0);
    uint64_t t_pro = HAP_perf_get_time_us();

    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
        const uint32_t cur_ncp = chunk_ncp(ch);
        auto pipe_step = [&](unsigned part, unsigned parts) {
            if (part == 0) {
                hmx_compute_slot(cur_s, cur_ncp);
                return;
            }
            const unsigned w = part - 1, nw = parts - 1;
            if (ch > 0) epilogue_slice(nxt_s, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw);
            if (ch + 1 < n_chunks) prep_weights_slice(nxt_s, chunk_cp0(ch + 1), chunk_ncp(ch + 1), w, nw, part);
        };
        if (pool_parts >= 2) {
            parallel_parts([](void *opaque, unsigned part, unsigned parts) {
                (*static_cast<decltype(pipe_step) *>(opaque))(part, parts);
            }, &pipe_step);
        } else {
            hmx_compute_slot(cur_s, cur_ncp);
            epilogue_slice(cur_s, chunk_cp0(ch), cur_ncp, 0, 1);
            if (ch + 1 < n_chunks) prep_weights_slice(nxt_s, chunk_cp0(ch + 1), chunk_ncp(ch + 1), 0, 1, 0);
        }
    }
    uint64_t t_pipe = HAP_perf_get_time_us();

    if (pool_parts >= 2) {
        const uint32_t last_s = (n_chunks - 1) & 1u;
        auto ep_last = [&](unsigned part, unsigned parts) {
            epilogue_slice(last_s, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts);
        };
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            (*static_cast<decltype(ep_last) *>(opaque))(part, parts);
        }, &ep_last);
    }
    uint64_t t_end = HAP_perf_get_time_us();

    g_w8a8_stats = {t_act - t_start, t_pro - t_act, t_pipe - t_pro, t_end - t_pipe, hmx_acc_us};
    hmx_release();
    return true;
}

// One-time in-place conversion of FlagMega `prepare_q8_0` panel weights into packed 64-col W8A8 pairs
// (wt + bias + dw) that fit inside the exact same `W_panel` buffer (64*K + 1280*n_groups <= 68*K bytes/pair).
inline bool prepare_q8_0_w8a8(unsigned char *W_panel, int64_t N, int64_t K) {
    if (N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t panel_bytes = uint32_t((K / 64) * q8_0_pair_bytes);
    const uint32_t pair_stride = 2 * panel_bytes;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t pair_packed_bytes = pair_wt_bytes + pair_bias_bytes + pair_dw_bytes;
    if (pair_packed_bytes > pair_stride) return false;

    const uint32_t scratch_per_part = (pair_packed_bytes + 2047u) & ~2047u;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;
    uint32_t max_workers = hmx_vtcm_bytes / scratch_per_part;
    if (max_workers == 0) { hmx_release(); return false; }
    if (max_workers > pool_parts) max_workers = pool_parts;

    const uint32_t total_pairs = uint32_t(N / 64);
    auto worker = [&](unsigned part, unsigned parts) {
        if (part >= max_workers) return;
        const unsigned eff = parts < max_workers ? parts : max_workers;
        const uint32_t p_begin = total_pairs * part / eff;
        const uint32_t p_end = total_pairs * (part + 1) / eff;
        uint8_t *scratch = vtcm + size_t(part) * scratch_per_part;
        uint8_t *dst_wt_base = scratch;
        uint8_t *dst_bias_base = scratch + pair_wt_bytes;
        float *dst_dw_base = reinterpret_cast<float *>(scratch + pair_wt_bytes + pair_bias_bytes);
        for (uint32_t p = p_begin; p < p_end; ++p) {
            unsigned char *pair_ptr = W_panel + size_t(p) * pair_stride;
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const unsigned char *src_panel = pair_ptr + size_t(sub) * panel_bytes;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t kt0 = g * KGROUP_TILES;
                    const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                    rescale_q8_0_panel_superblock_vtcm(
                        src_panel + size_t(kt0 / 2) * q8_0_pair_bytes,
                        n_kt / 2,
                        dst_wt_base + size_t(kt0) * (2 * WT_TILE_BYTES) + sub * WT_TILE_BYTES,
                        2 * WT_TILE_BYTES,
                        dst_dw_base + (size_t(sub) * n_groups + g) * 32,
                        reinterpret_cast<HVX_Vector *>(dst_bias_base + ((size_t(sub) * n_groups + g) * 2) * BIAS_BANK_BYTES));
                }
            }
            memcpy(pair_ptr, scratch, pair_packed_bytes);
        }
    };
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        (*static_cast<decltype(worker) *>(opaque))(part, parts);
    }, &worker);
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(W_panel),
                         size_t(total_pairs) * pair_stride,
                         QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    hmx_release();
    return true;
}

// One-time W8A8 preparation table (mirrors moe_i8_prepare; keeps q8_0_range::format == 0 so q8_0_plan keeps working).
inline const unsigned char *g_w8a8_prepared[1024];
inline bool prepare_q8_0_w8a8_once(const unsigned char *base, int64_t rows, int64_t K) {
    for (auto *p : g_w8a8_prepared) {
        if (p == base) return true;
        if (!p) break;
    }
    if (!prepare_q8_0(base, rows, K)) return false;
    if (!prepare_q8_0_w8a8(const_cast<unsigned char *>(base), rows, K)) return false;
    for (auto *&p : g_w8a8_prepared) {
        if (!p) { p = base; break; }
    }
    return true;
}

struct hvx_quad_sf {
    HVX_Vector v0, v1, v2, v3;
};

// Zero-spill 2-vector fast SiLU fallback for v79 (degree-5 exp + 2-step Newton reciprocal, rel error < 3e-6).
__attribute__((always_inline)) inline void hvx_silu_pair_fast(HVX_Vector &g0, HVX_Vector &g1) {
    const HVX_Vector sign_bit = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
    const HVX_Vector lo_c = hvx_f32(-87.0f), hi_c = hvx_f32(88.0f);
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector inv_ln2 = hvx_f32(1.44269504088896341f), ln2 = hvx_f32(0.6931471805599453f);
    HVX_Vector x0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_vxor_VV(g0, sign_bit), lo_c), hi_c);
    HVX_Vector x1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_vxor_VV(g1, sign_bit), lo_c), hi_c);
    const HVX_Vector sh0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, inv_ln2), magic);
    const HVX_Vector sh1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, inv_ln2), magic);
    const HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(sh0, magic), ln2));
    const HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(sh1, magic), ln2));
    HVX_Vector p0 = hvx_f32(1.0f / 120.0f), p1 = p0;
    const HVX_Vector c4 = hvx_f32(1.0f / 24.0f), c3 = hvx_f32(1.0f / 6.0f), c2 = hvx_f32(0.5f), one = hvx_f32(1.0f);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), c4);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), c4);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), c3);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), c3);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), c2);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), c2);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), one);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), one);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), one);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), one);
    const HVX_Vector bias127 = Q6_V_vsplat_R(127);
    const HVX_Vector s0 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(sh0, magic_i), bias127), 23);
    const HVX_Vector s1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(sh1, magic_i), bias127), 23);
    const HVX_Vector d0 = Q6_Vsf_vadd_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(p0, s0));
    const HVX_Vector d1 = Q6_Vsf_vadd_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(p1, s1));
    const HVX_Vector rcp_c = Q6_V_vsplat_R(0x7ef311c7), two = hvx_f32(2.0f);
    HVX_Vector y0 = Q6_Vw_vsub_VwVw(rcp_c, d0);
    HVX_Vector y1 = Q6_Vw_vsub_VwVw(rcp_c, d1);
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    g0 = Q6_Vsf_vmpy_VsfVsf(g0, y0);
    g1 = Q6_Vsf_vmpy_VsfVsf(g1, y1);
}

// Hexagon v81 native 64-wide FP16 HVX SiLU on 4 FP32 rows at once (128 elems in 2 Vhf vectors, ~11 insts/vec, zero spills!).
__attribute__((always_inline)) inline HVX_Vector hvx_f16_splat(float val) {
    _Float16 h = static_cast<_Float16>(val);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return Q6_Vh_vsplat_R(static_cast<int32_t>(bits));
}

__attribute__((always_inline)) inline void hvx_silu_quad_fast(HVX_Vector &g0, HVX_Vector &g1,
                                                              HVX_Vector &g2, HVX_Vector &g3) {
#if __HEXAGON_ARCH__ >= 81
    // Pack 4 FP32 rows -> 2 FP16 vectors (64 elements each); Q6_Wsf_vcvt_Vhf(Q6_Vhf_vcvt_VsfVsf(even, odd)) is exact inverse!
    const HVX_Vector h0 = Q6_Vhf_vcvt_VsfVsf(g0, g1);
    const HVX_Vector h1 = Q6_Vhf_vcvt_VsfVsf(g2, g3);
    const HVX_Vector sign_h = Q6_Vh_vsplat_R(static_cast<int32_t>(0x8000u));
    const HVX_Vector lo_c = hvx_f16_splat(-9.5f), hi_c = hvx_f16_splat(9.5f);
    const HVX_Vector inv_ln2 = hvx_f16_splat(1.44269504f), neg_ln2 = hvx_f16_splat(-0.69314718f);
    const HVX_Vector c3 = hvx_f16_splat(1.0f / 6.0f), c2 = hvx_f16_splat(0.5f), one = hvx_f16_splat(1.0f);
    const HVX_Vector two = hvx_f16_splat(2.0f);
    const HVX_Vector bias15 = Q6_Vh_vsplat_R(15), rcp_c = Q6_Vh_vsplat_R(0x77a4);

    // x = clamp(-h, -9.5, 9.5) -> exp(x) in [7.5e-5, 13360], zero FP16 subnormals/overflows!
    const HVX_Vector nh0 = Q6_V_vxor_VV(h0, sign_h), nh1 = Q6_V_vxor_VV(h1, sign_h);
    const HVX_VectorPred zero0 = Q6_Q_vcmp_gt_VhfVhf(nh0, hi_c);
    const HVX_VectorPred zero1 = Q6_Q_vcmp_gt_VhfVhf(nh1, hi_c);
    const HVX_Vector x0 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(nh0, lo_c), hi_c);
    const HVX_Vector x1 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(nh1, lo_c), hi_c);
    const HVX_Vector n0 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(x0, inv_ln2));
    const HVX_Vector n1 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(x1, inv_ln2));
    const HVX_Vector r0 = Q6_Vhf_vmpyacc_VhfVhfVhf(x0, Q6_Vhf_equals_Vh(n0), neg_ln2);
    const HVX_Vector r1 = Q6_Vhf_vmpyacc_VhfVhfVhf(x1, Q6_Vhf_equals_Vh(n1), neg_ln2);
    HVX_Vector p0 = Q6_Vhf_vmpyacc_VhfVhfVhf(c2, c3, r0);
    HVX_Vector p1 = Q6_Vhf_vmpyacc_VhfVhfVhf(c2, c3, r1);
    p0 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p0, r0);
    p1 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p1, r1);
    p0 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p0, r0);
    p1 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p1, r1);
    const HVX_Vector s0 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n0, bias15), 10);
    const HVX_Vector s1 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n1, bias15), 10);
    const HVX_Vector d0 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p0, s0);
    const HVX_Vector d1 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p1, s1);
    HVX_Vector y0 = Q6_Vh_vsub_VhVh(rcp_c, d0);
    HVX_Vector y1 = Q6_Vh_vsub_VhVh(rcp_c, d1);
    y0 = Q6_Vhf_vmpy_VhfVhf(y0, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d0, y0)));
    y1 = Q6_Vhf_vmpy_VhfVhf(y1, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d1, y1)));
    y0 = Q6_Vhf_vmpy_VhfVhf(y0, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d0, y0)));
    y1 = Q6_Vhf_vmpy_VhfVhf(y1, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d1, y1)));
    y0 = Q6_V_vmux_QVV(zero0, Q6_V_vzero(), y0);
    y1 = Q6_V_vmux_QVV(zero1, Q6_V_vzero(), y1);
    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(y0);
    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(y1);
    g0 = Q6_Vsf_vmpy_VsfVsf(g0, Q6_V_lo_W(w0));
    g1 = Q6_Vsf_vmpy_VsfVsf(g1, Q6_V_hi_W(w0));
    g2 = Q6_Vsf_vmpy_VsfVsf(g2, Q6_V_lo_W(w1));
    g3 = Q6_Vsf_vmpy_VsfVsf(g3, Q6_V_hi_W(w1));
#else
    hvx_silu_pair_fast(g0, g1);
    hvx_silu_pair_fast(g2, g3);
#endif
}

// Standalone helper (avoids hexagon-clang++ 21 nested-lambda codegen bug on Q6_Vsf_equals_Vqf32(acc0)).
__attribute__((always_inline)) inline hvx_quad_sf dequant_panel_quad(
    const uint8_t *out_base, const float *dw_base, const float *vtcm_da,
    int64_t M, uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_slot_panels,
    uint32_t sp, uint32_t rt, uint32_t rg, int64_t r0,
    const int32_t *d0_a, const int32_t *d1_a, const int32_t *d2_a, const int32_t *d3_a) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    for (uint32_t g = 0; g < n_groups; ++g) {
        const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_slot_panels + sp) * 2;
        const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(
            reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
        const HVX_Vector v_lo_u8 =
            reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
        const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
        const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
        const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
        const HVX_Vector dw_sf = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(sp) * n_groups + g) * 32);
        int32_t d0, d1, d2, d3;
        if (g < 8) {
            d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g];
        } else {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
        }
        const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d0));
        const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d1));
        const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d2));
        const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d3));
        const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
        const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
        const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
        const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
        if (g == 0) {
            acc0 = p0; acc1 = p1; acc2 = p2; acc3 = p3;
        } else {
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, p0);
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, p1);
            acc2 = Q6_Vsf_vadd_VsfVsf(acc2, p2);
            acc3 = Q6_Vsf_vadd_VsfVsf(acc3, p3);
        }
    }
    return hvx_quad_sf{acc0, acc1, acc2, acc3};
}

// High-throughput native v81 INT8 W8A8 HMX GEMM / fused GLU on `prepare_q8_0_w8a8` pre-packed weights:
// - Double-buffered 1D UDMA activation staging + v81 FP32->FP16->UINT8 quantizer
// - Zero-compute 1D UDMA weight+bias+dw streaming overlapped concurrently with epilogue & HMX (69 TOPS raw HMX!)
// - Optional `W_up != nullptr`: fused SiLU(x @ W_gate^T) * (x @ W_up^T) directly in HVX registers (zero DDR roundtrip!)
// - Optional `panel_out != nullptr`: per-32-col row-0 destination pointers (for QKV/split outputs)
__attribute__((noinline)) inline bool q8_0_hmx_w8a8_gemm_packed(const float *A, const unsigned char *W_w8a8, float *out,
                                      int64_t M, int64_t N, int64_t K, int64_t out_stride,
                                      const unsigned char *W_up = nullptr,
                                      float *const *panel_out = nullptr,
                                      const float *const *row_sources = nullptr,
                                      bool bypass_src = true) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    const uint32_t n_mats = W_up ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t pair_stride = 2 * uint32_t((K / 64) * q8_0_pair_bytes);
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_wt_bias_bytes = pair_wt_bytes + pair_bias_bytes;
    const uint32_t pair_wt_bias_aligned = (pair_wt_bias_bytes + 2047u) & ~2047u;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t max_hmx_pairs = 16u;
    const uint32_t max_dw_ring_slot = (max_hmx_pairs * pair_dw_bytes + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * max_dw_ring_slot;
    if (act_bytes + da_bytes + dw_ring_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total;
    const uint32_t per_logical_pair_slot = n_mats * (pair_wt_bias_aligned + per_pair_out);
    uint32_t c_pairs = (rem / 2) / per_logical_pair_slot;
    if (c_pairs == 0) return false;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > n_col_tiles / 2) c_pairs = n_col_tiles / 2;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dw_ring_base = vtcm + act_bytes + da_bytes;
    uint8_t *dw_ring[3] = {
        dw_ring_base,
        dw_ring_base + max_dw_ring_slot,
        dw_ring_base + 2 * max_dw_ring_slot,
    };
    const uint32_t slot_wt_bytes = (c_pairs * n_mats) * pair_wt_bias_aligned;
    const uint32_t slot_out_bytes = ((c_pairs * n_mats) * per_pair_out + 2047u) & ~2047u;
    const uint32_t slot_stride = slot_wt_bytes + slot_out_bytes;
    uint8_t *slot_base[2] = {
        dw_ring_base + dw_ring_total,
        dw_ring_base + dw_ring_total + slot_stride,
    };

    uint64_t t_start = HAP_perf_get_time_us();
    quantize_activations_all(A, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                             M, K, n_row_tiles_64, n_k_tiles, n_groups, bypass_src, row_sources);
    uint64_t t_act = HAP_perf_get_time_us();

    // Zero-compute UDMA weight enqueue (returns descriptors for worker to wait on after epilogue!).
    auto enqueue_weights_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                                     unsigned w, unsigned nw, unsigned ring_part,
                                     udma_descriptor **descs, uint32_t &n_descs) {
        const uint32_t p_begin = n_cp * w / nw;
        const uint32_t p_end = n_cp * (w + 1) / nw;
        n_descs = 0;
        if (p_begin >= p_end) return;
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        uint8_t *wt_dst_base = slot_base[s];
        uint8_t *dw_dst_base = dw_ring[dw_slot];
        for (uint32_t lp = p_begin; lp < p_end; ++lp) {
            const uint32_t sp0 = lp * n_mats;
            const unsigned char *src0 = W_w8a8 + size_t(cp0 + lp) * pair_stride;
            descs[n_descs++] = udma_push_contig_v81(
                ring, src0, wt_dst_base + size_t(sp0) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
            descs[n_descs++] = udma_push_contig_v81(
                ring, src0 + pair_wt_bias_bytes, dw_dst_base + size_t(sp0) * pair_dw_bytes, pair_dw_bytes, true);
            if (W_up) {
                const uint32_t sp1 = sp0 + 1u;
                const unsigned char *src1 = W_up + size_t(cp0 + lp) * pair_stride;
                descs[n_descs++] = udma_push_contig_v81(
                    ring, src1, wt_dst_base + size_t(sp1) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
                descs[n_descs++] = udma_push_contig_v81(
                    ring, src1 + pair_wt_bias_bytes, dw_dst_base + size_t(sp1) * pair_dw_bytes, pair_dw_bytes, true);
            }
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp, unsigned w, unsigned nw) {
        const uint32_t n_slot_panels = n_cp * n_mats * 2;
        const uint32_t n_out_panels = n_cp * 2;
        const uint32_t total_quads = n_row_tiles_64 * 16;
        const uint32_t q_begin = total_quads * w / nw, q_end = total_quads * (w + 1) / nw;
        const uint8_t *out_base = slot_base[s] + slot_wt_bytes;
        const float *dw_base = reinterpret_cast<const float *>(dw_ring[dw_slot]);
        const int64_t col_chunk = int64_t(cp0 * 2) * 32;
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const uint32_t rt = q / 16, rg = q % 16;
            const int64_t r0 = int64_t(q) * 4;
            int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
            const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
            for (uint32_t g = 0; g < g_lim; ++g) {
                const float *da = vtcm_da + size_t(g) * M + r0;
                memcpy(&d0_a[g], &da[0], 4);
                memcpy(&d1_a[g], &da[1], 4);
                memcpy(&d2_a[g], &da[2], 4);
                memcpy(&d3_a[g], &da[3], 4);
            }
            if (!W_up) {
                if (!panel_out) {
                    float *dst0 = out + (r0 + 0) * out_stride + col_chunk;
                    float *dst1 = out + (r0 + 1) * out_stride + col_chunk;
                    float *dst2 = out + (r0 + 2) * out_stride + col_chunk;
                    float *dst3 = out + (r0 + 3) * out_stride + col_chunk;
                    for (uint32_t lp = 0; lp < n_out_panels; ++lp) {
                        const hvx_quad_sf s = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        const int64_t coff = int64_t(lp) * 32;
                        hmx2_store_row(dst0 + coff, s.v0);
                        hmx2_store_row(dst1 + coff, s.v1);
                        hmx2_store_row(dst2 + coff, s.v2);
                        hmx2_store_row(dst3 + coff, s.v3);
                    }
                } else {
                    for (uint32_t lp = 0; lp < n_out_panels; ++lp) {
                        const hvx_quad_sf s = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        float *pbase = panel_out[cp0 * 2 + lp];
                        hmx2_store_row(pbase + (r0 + 0) * out_stride, s.v0);
                        hmx2_store_row(pbase + (r0 + 1) * out_stride, s.v1);
                        hmx2_store_row(pbase + (r0 + 2) * out_stride, s.v2);
                        hmx2_store_row(pbase + (r0 + 3) * out_stride, s.v3);
                    }
                }
            } else {
                float *dst0 = out + (r0 + 0) * out_stride + col_chunk;
                float *dst1 = out + (r0 + 1) * out_stride + col_chunk;
                float *dst2 = out + (r0 + 2) * out_stride + col_chunk;
                float *dst3 = out + (r0 + 3) * out_stride + col_chunk;
                for (uint32_t lp_pair = 0; lp_pair < n_cp; ++lp_pair) {
                    for (uint32_t sub = 0; sub < 2; ++sub) {
                        hvx_quad_sf gq = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp_pair * 4 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        hvx_silu_quad_fast(gq.v0, gq.v1, gq.v2, gq.v3);
                        const hvx_quad_sf uq = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp_pair * 4 + 2 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        const int64_t coff = int64_t(lp_pair * 2 + sub) * 32;
                        hmx2_store_row(dst0 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v0, uq.v0));
                        hmx2_store_row(dst1 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v1, uq.v1));
                        hmx2_store_row(dst2 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v2, uq.v2));
                        hmx2_store_row(dst3 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v3, uq.v3));
                    }
                }
            }
        }
    };

    uint64_t hmx_acc_us = 0;
    auto hmx_compute_slot = [&](uint32_t s, uint32_t n_cp) {
        uint64_t ht0 = HAP_perf_get_time_us();
        const uint32_t n_panels = n_cp * 2;
        const uint8_t *wt_slot_base = slot_base[s];
        uint8_t *out_base = slot_base[s] + slot_wt_bytes;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1);
        const uint32_t cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1);
        const uint32_t cvt_s_lo = cvt_ctrl(3, 1, 0);
        if (!hmx_lock()) __builtin_trap();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_cp; ++p) {
                const uint32_t j = p * 2;
                const uint8_t *pair_base = wt_slot_base + size_t(p) * pair_wt_bias_aligned;
                const uint8_t *wt_pair = pair_base + size_t(kt0) * (2 * WT_TILE_BYTES);
                const uint8_t *bias_pair = pair_base + pair_wt_bytes;
                load_bias_bank(bias_pair + ((0 * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_pair + ((0 * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_pair + ((1 * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_pair + ((1 * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + j) * 2;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
                    __asm__ __volatile__(
                        "cvt.ub = acc(%0)\n"
                        "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n"
                        "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n"
                        "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n"
                        "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
        hmx_unlock();
        hmx_acc_us += HAP_perf_get_time_us() - ht0;
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) {
        const uint32_t left = total_pairs - c * c_pairs;
        return left < c_pairs ? left : c_pairs;
    };

    // Prologue: stream chunk 0 via pure UDMA!
    auto pro_fn = [&](unsigned part, unsigned parts) {
        udma_descriptor *descs[64];
        uint32_t n_descs = 0;
        enqueue_weights_slice(0, 0, chunk_cp0(0), chunk_ncp(0), part, parts, part, descs, n_descs);
        for (uint32_t i = 0; i < n_descs; ++i) udma_wait(descs[i]);
    };
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        (*static_cast<decltype(pro_fn) *>(opaque))(part, parts);
    }, &pro_fn);
    uint64_t t_pro = HAP_perf_get_time_us();

    // Main 3-way overlapped pipeline: HMX(ch) || UDMA(ch+1) || Epilogue(ch-1)!
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
        const uint32_t cur_ncp = chunk_ncp(ch);
        auto pipe_step = [&](unsigned part, unsigned parts) {
            if (part == 0) {
                hmx_compute_slot(cur_s, cur_ncp * n_mats);
                return;
            }
            const unsigned w = part - 1, nw = parts - 1;
            udma_descriptor *descs[64];
            uint32_t n_descs = 0;
            if (ch + 1 < n_chunks) {
                enqueue_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1),
                                      w, nw, part, descs, n_descs);
            }
            if (ch > 0) {
                epilogue_slice(nxt_s, (ch - 1) % 3, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw);
            }
            for (uint32_t i = 0; i < n_descs; ++i) udma_wait(descs[i]);
        };
        if (pool_parts >= 2) {
            parallel_parts([](void *opaque, unsigned part, unsigned parts) {
                (*static_cast<decltype(pipe_step) *>(opaque))(part, parts);
            }, &pipe_step);
        } else {
            hmx_compute_slot(cur_s, cur_ncp * n_mats);
            epilogue_slice(cur_s, ch % 3, chunk_cp0(ch), cur_ncp, 0, 1);
            if (ch + 1 < n_chunks) {
                udma_descriptor *descs[64];
                uint32_t n_descs = 0;
                enqueue_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1),
                                      0, 1, 0, descs, n_descs);
                for (uint32_t i = 0; i < n_descs; ++i) udma_wait(descs[i]);
            }
        }
    }
    uint64_t t_pipe = HAP_perf_get_time_us();

    if (pool_parts >= 2) {
        const uint32_t last_s = (n_chunks - 1) & 1u;
        const uint32_t last_dw = (n_chunks - 1) % 3;
        auto ep_last = [&](unsigned part, unsigned parts) {
            epilogue_slice(last_s, last_dw, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts);
        };
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            (*static_cast<decltype(ep_last) *>(opaque))(part, parts);
        }, &ep_last);
    }
    uint64_t t_end = HAP_perf_get_time_us();

    g_w8a8_stats = {t_act - t_start, t_pro - t_act, t_pipe - t_pro, t_end - t_pipe, hmx_acc_us};
    hmx_release();
    return true;
}

inline bool w8a8_can_run(int64_t M, int64_t N, int64_t K, bool is_glu) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K < 320 || K % 64) return false;
    const uint32_t n_mats = is_glu ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_wt_bias_aligned = (pair_wt_bytes + pair_bias_bytes + 2047u) & ~2047u;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * ((16u * pair_dw_bytes + 2047u) & ~2047u);
    if (act_bytes + da_bytes + dw_ring_total + 512 * 1024 > hmx_vtcm_bytes) return false;
    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total;
    return (rem / 2) >= n_mats * (pair_wt_bias_aligned + per_pair_out);
}

template <int64_t K, int64_t M, class SourceAt>
inline bool q8_0_hmx_w8a8_rows(SourceAt source_at, const unsigned char *base, int64_t rows,
                               float *out, int64_t out_stride, float *const *panel_out) {
    if (!w8a8_can_run(M, rows, K, false)) return false;
    if (!prepare_q8_0_w8a8_once(base, rows, K)) return false;
    const float *sources[M];
    for (int64_t m = 0; m < M; ++m) sources[m] = source_at(m);
    g_act_handoff.valid = false;
    g_act_handoff.consume = false;
    g_act_handoff.produce = false;
    return q8_0_hmx_w8a8_gemm_packed(sources[0], base, out, M, rows, K, out_stride,
                                     nullptr, panel_out, sources, /*bypass_src=*/false);
}

template <int64_t K, int64_t M, class SourceAt>
inline bool q8_0_hmx_w8a8_glu(SourceAt source_at, const unsigned char *gate_base,
                              const unsigned char *up_base, int64_t rows,
                              float *out, int64_t out_stride) {
    if (!w8a8_can_run(M, rows, K, true)) return false;
    if (!prepare_q8_0_w8a8_once(gate_base, rows, K)) return false;
    if (!prepare_q8_0_w8a8_once(up_base, rows, K)) return false;
    const float *sources[M];
    for (int64_t m = 0; m < M; ++m) sources[m] = source_at(m);
    g_act_handoff.valid = false;
    g_act_handoff.consume = false;
    g_act_handoff.produce = false;
    return q8_0_hmx_w8a8_gemm_packed(sources[0], gate_base, out, M, rows, K, out_stride,
                                     up_base, nullptr, sources, /*bypass_src=*/false);
}

}  // namespace hmx_w8a8

#endif

}  // namespace hexagon
}  // namespace ftt
