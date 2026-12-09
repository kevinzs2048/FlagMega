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

extern "C" __attribute__((weak)) unsigned char *ftt_hexagon_w8a8_arena_alloc(size_t bytes, size_t align);
extern "C" __attribute__((weak)) unsigned char *ftt_hexagon_w8a8_arena_alloc_off(size_t bytes, size_t align,
                                                                                 unsigned int *slab_out, size_t *off_out);
extern "C" __attribute__((weak)) unsigned char *ftt_hexagon_w8a8_slab_base(unsigned int slab_idx);
extern "C" __attribute__((weak)) unsigned int ftt_hexagon_w8a8_arena_epoch;

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)

namespace hmx_w8a8 {

constexpr uint32_t ACT_TILE_BYTES = 2048;   // 64 rows x 32 K uint8 (CM layout)
constexpr uint32_t WT_TILE_BYTES  = 1024;   // 32 K x 32 cols int8 (weight.b layout)
constexpr uint32_t BIAS_BANK_BYTES = 256;   // 2 HVX vectors: [0] exp/shift, [1] int32 bias
#ifndef FTT_W8A8_KGROUP_TILES
#define FTT_W8A8_KGROUP_TILES 128
#endif
constexpr uint32_t KGROUP_TILES = FTT_W8A8_KGROUP_TILES;  // KGROUP = KGROUP_TILES * 32 (4096 default)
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
    const uint32_t total_pairs_cap = n_col_tiles / 2;
    const uint32_t pipe_cap = (total_pairs_cap >= 8u) ? (total_pairs_cap / 4u) : 2u;
    if (c_pairs > pipe_cap) c_pairs = pipe_cap;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > total_pairs_cap) c_pairs = total_pairs_cap;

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

// ============================================================================
// Native Hexagon v79/v81 K-Quant (Q4_K / Q5_K / Q6_K) INT8 W8A8 HMX Engine
// - Direct zero-inflation K-Quant panel -> W8A8 weight.b superblocks (2048 K/group)
// - Optional orthogonal Rudin-Shapiro FWHT-32 rotation (baked into pre-packed weights
//   for Q6_K and K>=4096 outlier-heavy layers like ffn_down / ssm_out)
// - Optional device-side pre-packed W8A8 cache arena (0xFFFE) with automatic
//   zero-RAM on-the-fly fallback when arena is absent or full (e.g. 15B/35B MoE)
// - Fused residual-add + lock-free per-thread row-stats epilogue & fast minimax GLU
// ============================================================================

static constexpr uint32_t k_kq_rs_xor_h_even[8] = {
    0x00000000u, 0xffff0000u, 0x00000000u, 0x0000ffffu,
    0x00000000u, 0xffff0000u, 0xffffffffu, 0xffff0000u,
};
static constexpr uint32_t k_kq_rs_xor_h_odd[8] = {
    0xffff0000u, 0x00000000u, 0xffff0000u, 0xffffffffu,
    0xffff0000u, 0x00000000u, 0x0000ffffu, 0x00000000u,
};
alignas(128) static constexpr float k_kq_rs_f32[32] = {
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,
};

__attribute__((always_inline)) inline void kq_fwht_stage_quad_qf(
    HVX_VectorPair &p01, HVX_VectorPair &p23, int32_t b) {
    HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), b);
    HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_lo_W(p23), b);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector d01 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    HVX_Vector d23 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    p01 = Q6_W_vshuff_VVR(d01, s01, b);
    p23 = Q6_W_vshuff_VVR(d23, s23, b);
}

__attribute__((always_inline)) inline void kq_fwht32_quad_qf(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    HVX_Vector &y0, HVX_Vector &y1, HVX_Vector &y2, HVX_Vector &y3) {
    HVX_VectorPair p01 = Q6_W_vcombine_VV(v1, v0);
    HVX_VectorPair p23 = Q6_W_vcombine_VV(v3, v2);
    kq_fwht_stage_quad_qf(p01, p23, 4);
    kq_fwht_stage_quad_qf(p01, p23, 8);
    kq_fwht_stage_quad_qf(p01, p23, 16);
    kq_fwht_stage_quad_qf(p01, p23, 32);
    kq_fwht_stage_quad_qf(p01, p23, 64);
    y0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p01));
    y1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p01));
    y2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p23));
    y3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p23));
}

__attribute__((always_inline)) inline void kq_fwht32_s12_from_i16(
    HVX_Vector lo, HVX_Vector hi, HVX_Vector &lo_o, HVX_Vector &hi_o) {
    HVX_Vector s1 = Q6_Vh_vadd_VhVh(lo, hi), d1 = Q6_Vh_vsub_VhVh(lo, hi);
    HVX_VectorPair p = Q6_W_vshuff_VVR(d1, s1, 2);
    HVX_Vector s2 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d2 = Q6_Vh_vsub_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vshuff_VVR(d2, s2, 2);
    lo_o = Q6_V_lo_W(q);
    hi_o = Q6_V_hi_W(q);
}

__attribute__((always_inline)) inline void kq_fwht32_s345_store(
    HVX_Vector lo[8], HVX_Vector hi[8], HVX_Vector *__restrict dst,
    HVX_Vector &v_sum_w, HVX_Vector &v_l1_w, int shift) {
    auto bfly = [](HVX_Vector &a, HVX_Vector &b) {
        HVX_Vector x = a, y = b;
        a = Q6_Vh_vadd_VhVh(x, y);
        b = Q6_Vh_vsub_VhVh(x, y);
    };
    auto f8 = [&](HVX_Vector v[8]) {
#pragma unroll
        for (int p = 0; p < 8; p += 2) bfly(v[p], v[p + 1]);
#pragma unroll
        for (int p = 0; p < 8; p += 4) { bfly(v[p], v[p + 2]); bfly(v[p + 1], v[p + 3]); }
#pragma unroll
        for (int p = 0; p < 4; ++p) bfly(v[p], v[p + 4]);
    };
    f8(lo);
    f8(hi);
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(1);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        HVX_Vector vh = (t & 1) ? Q6_Vh_vsub_VhVh(hi[t], v_one_h) : hi[t];
        HVX_Vector vl = (t & 1) ? Q6_Vh_vsub_VhVh(lo[t], v_one_h) : lo[t];
        HVX_Vector vw = Q6_Vb_vasr_VhVhR_rnd_sat(vh, vl, shift);
        dst[t] = vw;
        v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, vw, v_one_s8);
        v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(vw), v_one_s8);
    }
}

__attribute__((always_inline)) inline void kq_emit_scales_and_bias(
    HVX_Vector v_max_sf, float mult, HVX_Vector v_sum_w, HVX_Vector v_l1_w,
    float *dst_scales, HVX_Vector *bias_out) {
    const HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    const HVX_Vector v_p = Q6_Vw_vmax_VwVw(
        Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    const HVX_Vector v_rnd = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    const HVX_Vector v_ib = Q6_Vw_vsub_VwVw(
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd),
        Q6_Vw_vasl_VwR(v_sum_w, 7));
    const HVX_Vector v_pow2 = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *reinterpret_cast<HVX_Vector *>(dst_scales) =
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_max_sf, hvx_f32(mult)), v_pow2);
    const HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    const HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

template <bool UseFwht>
inline void kq_quantize_act_quad_vtcm(uint8_t *tile_row_base, float *d_a_out,
                                      float *b0, float *b1, float *b2, float *b3,
                                      uint32_t rg, uint32_t kt0, uint32_t n_kt) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
    if constexpr (UseFwht) {
        const HVX_Vector v_rs = *reinterpret_cast<const HVX_Vector *>(k_kq_rs_f32);
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            const uint32_t off = kt * 32;
            HVX_Vector y0, y1, y2, y3;
            kq_fwht32_quad_qf(
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b0 + off), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b1 + off), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b2 + off), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b3 + off), v_rs),
                y0, y1, y2, y3);
            mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(y0, sign_mask));
            mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(y1, sign_mask));
            mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(y2, sign_mask));
            mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(y3, sign_mask));
            *reinterpret_cast<HVX_Vector *>(b0 + off) = y0;
            *reinterpret_cast<HVX_Vector *>(b1 + off) = y1;
            *reinterpret_cast<HVX_Vector *>(b2 + off) = y2;
            *reinterpret_cast<HVX_Vector *>(b3 + off) = y3;
        }
    } else {
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            const uint32_t off = kt * 32;
            mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b0 + off), sign_mask));
            mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b1 + off), sign_mask));
            mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b2 + off), sign_mask));
            mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b3 + off), sign_mask));
        }
    }
    mx0 = vmax_reduce_sf(mx0); mx1 = vmax_reduce_sf(mx1); mx2 = vmax_reduce_sf(mx2); mx3 = vmax_reduce_sf(mx3);
    auto lane0_f = [](HVX_Vector v) { int32_t bits = Q6_R_vextract_VR(v, 0); float x; memcpy(&x, &bits, 4); return x; };
    const float a0 = lane0_f(mx0), a1 = lane0_f(mx1), a2 = lane0_f(mx2), a3 = lane0_f(mx3);
    d_a_out[0] = a0 * (1.0f / 127.0f); d_a_out[1] = a1 * (1.0f / 127.0f);
    d_a_out[2] = a2 * (1.0f / 127.0f); d_a_out[3] = a3 * (1.0f / 127.0f);
    const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
    const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
    const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
    const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
    uint8_t *dst_base = tile_row_base + size_t(kt0) * ACT_TILE_BYTES;
    const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
    for (uint32_t kt = 0; kt + 1 < n_kt; kt += 2) {
        const uint32_t off = kt * 32;
        HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b0 + off + 32), inv0),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b0 + off + 0), inv0))));
        HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b1 + off + 32), inv1),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b1 + off + 0), inv1))));
        HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b2 + off + 32), inv2),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b2 + off + 0), inv2))));
        HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b3 + off + 32), inv3),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b3 + off + 0), inv3))));
        HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
        HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
        HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 0) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 1) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
    }
}

template <bool UseFwht>
__attribute__((noinline)) inline void kq_quantize_activations_all(
    const float *const *sources, bool contiguous, uint8_t *vtcm, uint8_t *vtcm_act, float *vtcm_da,
    uint32_t act_bytes, uint32_t da_bytes, int64_t M, int64_t K,
    uint32_t n_row_tiles_64, uint32_t n_k_tiles, uint32_t n_groups) {
    const uint32_t total_quads = n_row_tiles_64 * 16;
    const uint32_t quad_bytes = uint32_t(4 * K * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    const bool use_udma = contiguous && (quad_bytes <= 0x00ffffffu)
                          && (act_bytes + da_bytes + stage_total <= hmx_vtcm_bytes);
    if (use_udma) {
        const float *A = sources[0];
        // For >= 2 MiB activations, a fixed ~10 us L2 FLUSH_ALL unlocks 100%-coherent 129 GB/s src_bypass=true UDMA
        // (2.3x faster than 30 GB/s L2-snooping UDMA on 5-18 MB prefill buffers!).
        const bool use_bypass = (uint64_t(M) * uint64_t(K) * 4u >= 2u * 1024u * 1024u);
        if (use_bypass)
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
        uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
        auto worker = [&](unsigned part, unsigned parts) {
            const uint32_t q_begin = total_quads * part / parts;
            const uint32_t q_end = total_quads * (part + 1) / parts;
            if (q_begin >= q_end) return;
            uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
            udma_ring &ring = g_w8a8_udma_rings[part];
            auto issue = [&](uint32_t q, int b) {
                return udma_push_contig_v81(ring, A + int64_t(q) * 4 * K, sbuf[b], quad_bytes, use_bypass);
            };
            udma_descriptor *pend[2] = {nullptr, nullptr};
            pend[0] = issue(q_begin, 0);
            for (uint32_t q = q_begin; q < q_end; ++q) {
                const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
                if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
                udma_wait(pend[cur]);
                const uint32_t rt = q >> 4, rg = q & 15;
                const int64_t r0 = int64_t(q) * 4;
                float *base = reinterpret_cast<float *>(sbuf[cur]);
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t kt0 = g * KGROUP_TILES;
                    const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                    const uint32_t k0 = kt0 * 32;
                    kq_quantize_act_quad_vtcm<UseFwht>(tile_row_base, vtcm_da + size_t(g) * M + r0,
                        base + 0 * K + k0, base + 1 * K + k0, base + 2 * K + k0, base + 3 * K + k0,
                        rg, kt0, n_kt);
                }
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    } else {
        // Large-K or non-contiguous fallback: stage one group (<= 32 KB) per quad into VTCM (100% L2-coherent).
        const uint32_t grp_quad_aligned = (4 * KGROUP * 4 + 2047u) & ~2047u;
        uint8_t *sbase = vtcm + hmx_vtcm_bytes - pool_parts * grp_quad_aligned;
        auto worker = [&](unsigned part, unsigned parts) {
            const uint32_t q_begin = total_quads * part / parts;
            const uint32_t q_end = total_quads * (part + 1) / parts;
            float *sb = reinterpret_cast<float *>(sbase + part * grp_quad_aligned);
            for (uint32_t q = q_begin; q < q_end; ++q) {
                const uint32_t rt = q >> 4, rg = q & 15;
                const int64_t r0 = int64_t(q) * 4;
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t kt0 = g * KGROUP_TILES;
                    const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                    const uint32_t k0 = kt0 * 32;
                    const uint32_t k_cnt = n_kt * 32;
                    for (int r = 0; r < 4; ++r) memcpy(sb + r * k_cnt, sources[r0 + r] + k0, k_cnt * 4);
                    kq_quantize_act_quad_vtcm<UseFwht>(tile_row_base, vtcm_da + size_t(g) * M + r0,
                        sb + 0 * k_cnt, sb + 1 * k_cnt, sb + 2 * k_cnt, sb + 3 * k_cnt,
                        rg, kt0, n_kt);
                }
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    }
}

struct kq_w8a8_act_cache_t {
    uint64_t gen;
    const float *src0;
    int64_t M, K;
    bool fwht;
    uint32_t sig;
    bool valid;
};
inline kq_w8a8_act_cache_t g_kq_act_cache = {};

inline uint32_t kq_act_quick_sig(const float *const *sources, int64_t M, int64_t K) {
    uint32_t h = 2166136261u;
    auto mix = [&](float f) {
        uint32_t b;
        memcpy(&b, &f, 4);
        h = (h ^ b) * 16777619u;
    };
    const int64_t r1 = M >> 1, r2 = M - 1;
    mix(sources[0][0]); mix(sources[0][K >> 1]); mix(sources[0][K - 1]);
    mix(sources[r1][0]); mix(sources[r1][K >> 1]); mix(sources[r1][K - 1]);
    mix(sources[r2][0]); mix(sources[r2][K >> 1]); mix(sources[r2][K - 1]);
    return h;
}

template <bool UseFwht>
__attribute__((always_inline)) inline void kq_asym_q6_emit_vec(
    HVX_Vector q_u8, HVX_Vector alpha_h, HVX_Vector beta_h, int v,
    HVX_Vector *__restrict dst, HVX_Vector &v_sum_w, HVX_Vector &v_l1_w,
    HVX_Vector fwht_lo[8], HVX_Vector fwht_hi[8]) {
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    const HVX_VectorPair vp = Q6_Wh_vmpy_VbVb(q_u8, v_one_s8);
    const HVX_Vector pe = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(vp), alpha_h);
    const HVX_Vector po = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(vp), alpha_h);
    if constexpr (!UseFwht) {
        const HVX_Vector vw = Q6_Vb_vasr_VhVhR_rnd_sat(po, pe, 6);
        dst[v] = vw;
        v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, vw, v_one_s8);
        v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(vw), v_one_s8);
    } else {
        const HVX_Vector vr = Q6_Vh_vsplat_R((v & 1) ? 3 : 4);
        const HVX_Vector xe = Q6_V_vsplat_R(k_kq_rs_xor_h_even[v]);
        const HVX_Vector xo = Q6_V_vsplat_R(k_kq_rs_xor_h_odd[v]);
        HVX_Vector lo = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(pe, vr), 3);
        HVX_Vector hi = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(po, vr), 3);
        lo = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(lo, xe), xe);
        hi = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(hi, xo), xo);
        kq_fwht32_s12_from_i16(lo, hi, fwht_lo[v], fwht_hi[v]);
    }
}

template <kq_encoding F, bool UseFwht>
__attribute__((noinline)) inline void rescale_q45k_superblock_vtcm(
    const unsigned char *__restrict panel_units, uint32_t n_units,
    uint8_t *__restrict dst_wt, size_t dst_tile_stride,
    float *__restrict dst_scales, HVX_Vector *__restrict bias_out) {
    using fmt = kq_format<F>;
    constexpr float qmax_val = (F == kq_encoding::q5_k) ? 31.0f : 15.0f;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_qmax = hvx_f32(qmax_val);
    HVX_Vector v_wmax = Q6_V_vzero();
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *hdr = panel_units + size_t(u) * fmt::unit_bytes + fmt::header;
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_load(hdr));
        const HVX_Vector d_sf = Q6_V_lo_W(dm), dmin_sf = Q6_V_hi_W(dm);
        const kq_scale_bytes sb = kq_scales(hdr);
        HVX_Vector sc[4], mn[4];
        for (int half = 0; half < 2; ++half) {
            kq_bytes_to_words(half ? sb.sc_hi : sb.sc_lo, sc);
            kq_bytes_to_words(half ? sb.m_hi : sb.m_lo, mn);
            for (int g = 0; g < 4; ++g) {
                const HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[g]));
                const HVX_Vector o = Q6_Vsf_vmpy_VsfVsf(dmin_sf, Q6_Vsf_equals_Vw(mn[g]));
                const HVX_Vector hi = Q6_V_vand_VV(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s, v_qmax), o), abs_mask);
                const HVX_Vector lo = Q6_V_vand_VV(o, abs_mask);
                v_wmax = Q6_Vsf_vmax_VsfVsf(v_wmax, Q6_Vsf_vmax_VsfVsf(lo, hi));
            }
        }
    }
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_wmax, hvx_f32(1e-30f));
    const HVX_Vector v_scale_q6 = Q6_V_vmux_QVV(
        q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_wmax), hvx_f32(8128.0f)), Q6_V_vzero());
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector sign_bit = Q6_V_vsplat_R(int32_t(0x80000000u));
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15), bit16 = Q6_Vb_vsplat_R(16);
    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto to_dup_h = [&](HVX_Vector x_sf) -> HVX_Vector {
        const HVX_Vector wi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(x_sf, magic), magic_i);
        return Q6_Vh_vshuffe_VhVh(wi, wi);
    };
#pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *unit = panel_units + size_t(u) * fmt::unit_bytes;
        const unsigned char *hdr = unit + fmt::header;
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_load(hdr));
        const HVX_Vector d_q6 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(dm), v_scale_q6));
        const HVX_Vector ndmin_q6 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_vxor_VV(Q6_V_hi_W(dm), sign_bit), v_scale_q6));
        const kq_scale_bytes sb = kq_scales(hdr);
        for (int half = 0; half < 2; ++half) {
            HVX_Vector sc[4], mn[4];
            kq_bytes_to_words(half ? sb.sc_hi : sb.sc_lo, sc);
            kq_bytes_to_words(half ? sb.m_hi : sb.m_lo, mn);
            for (int lt = 0; lt < 2; ++lt) {
                const int pair_idx = half * 2 + lt;
                const HVX_Vector aa = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_q6, Q6_Vsf_equals_Vw(sc[2 * lt + 0]))));
                const HVX_Vector ba = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ndmin_q6, Q6_Vsf_equals_Vw(mn[2 * lt + 0]))));
                const HVX_Vector ab = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_q6, Q6_Vsf_equals_Vw(sc[2 * lt + 1]))));
                const HVX_Vector bb = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ndmin_q6, Q6_Vsf_equals_Vw(mn[2 * lt + 1]))));
                const auto *src = reinterpret_cast<const HVX_UVector *>(unit + pair_idx * 1024);
                const auto *qh_src = reinterpret_cast<const HVX_UVector *>(unit + 4096 + pair_idx * 256);
                auto *dst_a = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 8 + pair_idx * 2 + 0) * dst_tile_stride);
                auto *dst_b = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 8 + pair_idx * 2 + 1) * dst_tile_stride);
                HVX_Vector fa_lo[8], fa_hi[8], fb_lo[8], fb_hi[8];
                HVX_Vector qh_cur = Q6_V_vzero();
                for (int v = 0; v < 8; ++v) {
                    const HVX_Vector n = q8_panel_to_wb(src[v]);
                    HVX_Vector lo_b = Q6_V_vand_VV(n, m15);
                    HVX_Vector hi_b = Q6_Vub_vlsr_VubR(n, 4);
                    if constexpr (F == kq_encoding::q5_k) {
                        if ((v & 3) == 0) qh_cur = q8_panel_to_wb(qh_src[v >> 2]);
                        const int sh = 2 * (v & 3);
                        const HVX_Vector qh_s = (sh == 0) ? qh_cur : Q6_Vub_vlsr_VubR(qh_cur, sh);
                        lo_b = Q6_V_vor_VV(lo_b, Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_s, 4), bit16));
                        hi_b = Q6_V_vor_VV(hi_b, Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_s, 3), bit16));
                    }
                    kq_asym_q6_emit_vec<UseFwht>(lo_b, aa, ba, v, dst_a, v_sum_w, v_l1_w, fa_lo, fa_hi);
                    kq_asym_q6_emit_vec<UseFwht>(hi_b, ab, bb, v, dst_b, v_sum_w, v_l1_w, fb_lo, fb_hi);
                }
                if constexpr (UseFwht) {
                    kq_fwht32_s345_store(fa_lo, fa_hi, dst_a, v_sum_w, v_l1_w, 6);
                    kq_fwht32_s345_store(fb_lo, fb_hi, dst_b, v_sum_w, v_l1_w, 6);
                }
            }
        }
    }
    kq_emit_scales_and_bias(v_wmax, UseFwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}

template <bool UseFwht>
__attribute__((noinline)) inline void rescale_q6k_superblock_vtcm(
    const unsigned char *__restrict panel_units, uint32_t n_units,
    uint8_t *__restrict dst_wt, size_t dst_tile_stride,
    float *__restrict dst_scales, HVX_Vector *__restrict bias_out) {
    using fmt = kq_format<kq_encoding::q6_k>;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max_dsc = Q6_V_vzero();
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *unit = panel_units + size_t(u) * fmt::unit_bytes;
        const HVX_VectorPair d_pair = Q6_Wsf_vcvt_Vhf(kq_load(unit + 13312));
        for (int b = 0; b < 2; ++b) {
            const HVX_Vector d_sf = b ? Q6_V_hi_W(d_pair) : Q6_V_lo_W(d_pair);
            const unsigned char *block = unit + b * 6656;
            for (int t = 0; t < 4; ++t) {
                HVX_Vector sc[4];
                kq_sbytes_to_words(kq_load(block + 6144 + t * 128), sc);
                for (int j = 0; j < 4; ++j) {
                    const HVX_Vector dsc = Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[j])), abs_mask);
                    v_max_dsc = Q6_Vsf_vmax_VsfVsf(v_max_dsc, dsc);
                }
            }
        }
    }
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_max_dsc, hvx_f32(1e-30f));
    const HVX_Vector v_inv127 = Q6_V_vmux_QVV(
        q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_max_dsc), hvx_f32(127.0f)), Q6_V_vzero());
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15), m48 = Q6_Vb_vsplat_R(48), sign80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1), v_neg1_h = Q6_Vh_vsplat_R(-1);
    const HVX_VectorPair vp_tie = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto to_mb4 = [&](HVX_Vector dsc_sf) -> HVX_Vector {
        const HVX_Vector mi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(dsc_sf, v_inv127), magic), magic_i);
        const HVX_Vector mh = Q6_Vh_vpacke_VwVw(mi, mi);
        return Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(mh, mh)));
    };
#pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *unit = panel_units + size_t(u) * fmt::unit_bytes;
        const HVX_VectorPair d_pair = Q6_Wsf_vcvt_Vhf(kq_load(unit + 13312));
        for (int b = 0; b < 2; ++b) {
            const HVX_Vector d_sf = b ? Q6_V_hi_W(d_pair) : Q6_V_lo_W(d_pair);
            const unsigned char *block = unit + b * 6656;
            for (int t = 0; t < 4; ++t) {
                HVX_Vector sc[4];
                kq_sbytes_to_words(kq_load(block + 6144 + t * 128), sc);
                const HVX_Vector mb0 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[0])));
                const HVX_Vector mb1 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[1])));
                const HVX_Vector mb2 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[2])));
                const HVX_Vector mb3 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[3])));
                const auto *ql = reinterpret_cast<const HVX_UVector *>(block + t * 1024);
                const auto *qh = reinterpret_cast<const HVX_UVector *>(block + 4096 + t * 512);
                auto *dst_a = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 16 + b * 8 + 2 * t + 0) * dst_tile_stride);
                auto *dst_b = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 16 + b * 8 + 2 * t + 1) * dst_tile_stride);
                HVX_Vector fa_lo[8], fa_hi[8], fb_lo[8], fb_hi[8];
                HVX_Vector qh_cur = Q6_V_vzero();
                for (int v = 0; v < 8; ++v) {
                    if ((v & 1) == 0) qh_cur = q8_panel_to_wb(qh[v >> 1]);
                    const HVX_Vector n = q8_panel_to_wb(ql[v]);
                    HVX_Vector q_lo, q_hi;
                    if ((v & 1) == 0) {
                        q_lo = Q6_V_vor_VV(Q6_V_vand_VV(n, m15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_cur, 4), m48));
                        q_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_cur, 2), m48));
                    } else {
                        q_lo = Q6_V_vor_VV(Q6_V_vand_VV(n, m15), Q6_V_vand_VV(qh_cur, m48));
                        q_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh_cur, 2), m48));
                    }
                    const HVX_Vector qs0 = Q6_V_vxor_VV(Q6_Vh_vasl_VhR(q_lo, 2), sign80);
                    const HVX_Vector qs1 = Q6_V_vxor_VV(Q6_Vh_vasl_VhR(q_hi, 2), sign80);
                    const HVX_Vector ma = (v < 4) ? mb0 : mb1;
                    const HVX_Vector mb = (v < 4) ? mb2 : mb3;
                    const HVX_VectorPair p0 = (v & 1) ? Q6_Wh_vmpyacc_WhVbVb(vp_tie, qs0, ma) : Q6_Wh_vmpy_VbVb(qs0, ma);
                    const HVX_VectorPair p1 = (v & 1) ? Q6_Wh_vmpyacc_WhVbVb(vp_tie, qs1, mb) : Q6_Wh_vmpy_VbVb(qs1, mb);
                    if constexpr (!UseFwht) {
                        const HVX_Vector w0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p0), Q6_V_lo_W(p0), 7);
                        const HVX_Vector w1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p1), Q6_V_lo_W(p1), 7);
                        dst_a[v] = w0;
                        dst_b[v] = w1;
                        v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, w0, v_ones), w1, v_ones);
                        v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(w0), v_ones), Q6_Vb_vabs_Vb(w1), v_ones);
                    } else {
                        const HVX_Vector vr = Q6_Vh_vsplat_R((v & 1) ? 7 : 8);
                        const HVX_Vector xe = Q6_V_vsplat_R(k_kq_rs_xor_h_even[v]);
                        const HVX_Vector xo = Q6_V_vsplat_R(k_kq_rs_xor_h_odd[v]);
                        HVX_Vector l0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(p0), vr), 4);
                        HVX_Vector h0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(p0), vr), 4);
                        l0 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(l0, xe), xe);
                        h0 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(h0, xo), xo);
                        kq_fwht32_s12_from_i16(l0, h0, fa_lo[v], fa_hi[v]);
                        HVX_Vector l1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(p1), vr), 4);
                        HVX_Vector h1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(p1), vr), 4);
                        l1 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(l1, xe), xe);
                        h1 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(h1, xo), xo);
                        kq_fwht32_s12_from_i16(l1, h1, fb_lo[v], fb_hi[v]);
                    }
                }
                if constexpr (UseFwht) {
                    kq_fwht32_s345_store(fa_lo, fa_hi, dst_a, v_sum_w, v_l1_w, 6);
                    kq_fwht32_s345_store(fb_lo, fb_hi, dst_b, v_sum_w, v_l1_w, 6);
                }
            }
        }
    }
    kq_emit_scales_and_bias(v_max_dsc, UseFwht ? (8.0f / 127.0f) : (32.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}

// Hoisted-constant v81 minimax FP16 sigmoid (64 elems = 2 FP32 rows, ZERO Newton-Raphson).
struct kq_minimax_sig_consts {
    HVX_Vector m7fff, clamp, scale, frac, g1, g0, base, last, nhalf, c4, c3, c2, c1, c0, zero;
    int32_t g2p;
    kq_minimax_sig_consts()
        : m7fff(Q6_Vh_vsplat_R(0x7FFF)), clamp(Q6_Vh_vsplat_R(0x4C50)), scale(Q6_Vh_vsplat_R(0x65C5)),
          frac(Q6_Vh_vsplat_R(0x03FF)), g1(Q6_Vh_vsplat_R(15210)), g0(Q6_Vh_vsplat_R(-12573)),
          base(Q6_Vh_vsplat_R(0x6400)), last(Q6_Vh_vsplat_R(0x1400)), nhalf(Q6_Vh_vsplat_R(0xB800)),
          c4(Q6_Vh_vsplat_R(0x3113)), c3(Q6_Vh_vsplat_R(0xB365)), c2(Q6_Vh_vsplat_R(0x34AF)),
          c1(Q6_Vh_vsplat_R(0xB711)), c0(Q6_Vh_vsplat_R(0x3956)), zero(Q6_V_vzero()),
          g2p(int32_t(uint32_t(uint16_t(-2645)) * 0x00010001u)) {}
    __attribute__((always_inline)) HVX_Vector eval(HVX_Vector x_v) const {
        const HVX_Vector z   = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x_v, m7fff), clamp);
        const HVX_Vector t   = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z, scale)));
        const HVX_Vector rho = Q6_V_vand_VV(t, frac);
        const HVX_Vector r15 = Q6_Vh_vasl_VhR(rho, 5);
        HVX_Vector rp = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15, g2p), g1);
        rp            = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp, r15), g0);
        const HVX_Vector b  = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(base, t), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp, rho));
        const HVX_Vector e  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b, last));
        const HVX_Vector tc = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(e, nhalf));
        HVX_Vector p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc, c4), c3);
        p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, tc), c2);
        p = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, tc), c1);
        const HVX_Vector r_q = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p, tc), c0);
        const HVX_Vector r   = Q6_Vhf_equals_Vqf16(r_q);
        const HVX_Vector er  = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(r_q, e));
        return Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x_v), er, r);
    }
};

template <uint32_t NG>
__attribute__((noinline)) inline void kq_epilogue_glu_chunk(
    const uint8_t *__restrict out_base, const float *__restrict dw_base, const float *__restrict vtcm_da,
    float *__restrict out, int64_t M, int64_t out_stride, int64_t col_chunk,
    uint32_t n_groups_rt, uint32_t n_row_tiles_64, uint32_t n_cp, uint32_t q_begin, uint32_t q_end,
    bool use_nt) {
    const uint32_t n_groups = (NG != 0) ? NG : n_groups_rt;
    const uint32_t n_slot_panels = n_cp * 4;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const kq_minimax_sig_consts sc;
    const HVX_VectorPred q_all = hvx_pred_all_true();
    auto deq_sp = [&](uint32_t sp, uint32_t rt, uint32_t rg, int64_t r0,
                      const int32_t *d0_a, const int32_t *d1_a, const int32_t *d2_a, const int32_t *d3_a)
                      __attribute__((always_inline)) {
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_slot_panels + sp) * 2;
            const HVX_Vector v_hi = Q6_V_vxor_VV(
                reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
            const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
            const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
            const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
            const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
            const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(sp) * n_groups + g) * 32);
            int32_t d0, d1, d2, d3;
            if (g < 8) { d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g]; }
            else {
                const float *da = vtcm_da + size_t(g) * M + r0;
                memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
            }
            const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d0));
            const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d1));
            const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d2));
            const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d3));
            const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
            const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
            const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
            const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
            if (g == 0) { a0 = p0; a1 = p1; a2 = p2; a3 = p3; }
            else {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, p0); a1 = Q6_Vsf_vadd_VsfVsf(a1, p1);
                a2 = Q6_Vsf_vadd_VsfVsf(a2, p2); a3 = Q6_Vsf_vadd_VsfVsf(a3, p3);
            }
        }
        return hvx_quad_sf{a0, a1, a2, a3};
    };
    for (uint32_t q = q_begin; q < q_end; ++q) {
        const uint32_t rt = q >> 4, rg = q & 15;
        const int64_t r0 = int64_t(q) * 4;
        int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
        const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
        for (uint32_t g = 0; g < g_lim; ++g) {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0_a[g], &da[0], 4); memcpy(&d1_a[g], &da[1], 4);
            memcpy(&d2_a[g], &da[2], 4); memcpy(&d3_a[g], &da[3], 4);
        }
        float *dst0 = out + (r0 + 0) * out_stride + col_chunk;
        float *dst1 = out + (r0 + 1) * out_stride + col_chunk;
        float *dst2 = out + (r0 + 2) * out_stride + col_chunk;
        float *dst3 = out + (r0 + 3) * out_stride + col_chunk;
        for (uint32_t lp_pair = 0; lp_pair < n_cp; ++lp_pair) {
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const hvx_quad_sf gq = deq_sp(lp_pair * 4 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                const hvx_quad_sf uq = deq_sp(lp_pair * 4 + 2 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(sc.eval(Q6_Vhf_vcvt_VsfVsf(gq.v0, gq.v1)));
                const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(sc.eval(Q6_Vhf_vcvt_VsfVsf(gq.v2, gq.v3)));
                const HVX_Vector r0v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v0, Q6_V_lo_W(w0)), uq.v0);
                const HVX_Vector r1v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v1, Q6_V_hi_W(w0)), uq.v1);
                const HVX_Vector r2v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v2, Q6_V_lo_W(w1)), uq.v2);
                const HVX_Vector r3v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v3, Q6_V_hi_W(w1)), uq.v3);
                const int64_t coff = int64_t(lp_pair * 2 + sub) * 32;
                if (use_nt) {
                    hvx_store_nt_aligned(dst0 + coff, r0v, q_all);
                    hvx_store_nt_aligned(dst1 + coff, r1v, q_all);
                    hvx_store_nt_aligned(dst2 + coff, r2v, q_all);
                    hvx_store_nt_aligned(dst3 + coff, r3v, q_all);
                } else {
                    hmx2_store_row(dst0 + coff, r0v); hmx2_store_row(dst1 + coff, r1v);
                    hmx2_store_row(dst2 + coff, r2v); hmx2_store_row(dst3 + coff, r3v);
                }
            }
        }
    }
}

template <bool HasEp, bool EpStats>
__attribute__((noinline)) inline void kq_epilogue_gemm_chunk(
    const uint8_t *__restrict out_base, const float *__restrict dw_base, const float *__restrict vtcm_da,
    float *__restrict out, const float *__restrict ep_res, float *__restrict ep_dst,
    float *const *panel_out, HVX_Vector *__restrict psq,
    int64_t M, int64_t out_stride, uint32_t cp0,
    uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_cp,
    uint32_t q_begin, uint32_t q_end, bool use_nt) {
    const uint32_t n_panels = n_cp * 2;
    const int64_t col_chunk = int64_t(cp0 * 2) * 32;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_VectorPred q_all = hvx_pred_all_true();
    const uint32_t res_row_b = n_panels * 128u;
    const uint32_t res_stride_b = uint32_t(out_stride * 4);
    const bool pf_res_ok = HasEp && res_row_b <= 0xffffu && res_stride_b <= 0xffffu;
    const uint64_t pf_res_cfg = (uint64_t(res_stride_b) << 32) | (uint64_t(res_row_b) << 16) | 4u;
    auto pf_res = [&](uint32_t qq) {
        if constexpr (HasEp) {
            if (pf_res_ok && qq < q_end)
                Q6_l2fetch_AP(const_cast<float *>(ep_res + int64_t(qq) * 4 * out_stride + col_chunk), pf_res_cfg);
        }
    };
    pf_res(q_begin);
    pf_res(q_begin + 1);
    for (uint32_t q = q_begin; q < q_end; ++q) {
        pf_res(q + 2);
        const uint32_t rt = q >> 4, rg = q & 15;
        const int64_t r0 = int64_t(q) * 4;
        int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
        const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
        for (uint32_t g = 0; g < g_lim; ++g) {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0_a[g], &da[0], 4); memcpy(&d1_a[g], &da[1], 4);
            memcpy(&d2_a[g], &da[2], 4); memcpy(&d3_a[g], &da[3], 4);
        }
        float *dst0 = (HasEp ? ep_dst : out) + (r0 + 0) * out_stride + col_chunk;
        float *dst1 = dst0 + out_stride, *dst2 = dst1 + out_stride, *dst3 = dst2 + out_stride;
        const float *res0 = HasEp ? (ep_res + (r0 + 0) * out_stride + col_chunk) : nullptr;
        const float *res1 = HasEp ? (res0 + out_stride) : nullptr;
        const float *res2 = HasEp ? (res1 + out_stride) : nullptr;
        const float *res3 = HasEp ? (res2 + out_stride) : nullptr;
        HVX_Vector sq0, sq1, sq2, sq3;
        if constexpr (EpStats) {
            sq0 = psq[r0 + 0]; sq1 = psq[r0 + 1]; sq2 = psq[r0 + 2]; sq3 = psq[r0 + 3];
        }
        for (uint32_t lp = 0; lp < n_panels; ++lp) {
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
            for (uint32_t g = 0; g < n_groups; ++g) {
                const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + lp) * 2;
                const HVX_Vector v_hi = Q6_V_vxor_VV(
                    reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
                const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
                const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
                const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(lp) * n_groups + g) * 32);
                int32_t d0, d1, d2, d3;
                if (g < 8) { d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g]; }
                else {
                    const float *da = vtcm_da + size_t(g) * M + r0;
                    memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
                }
                const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d0));
                const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d1));
                const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d2));
                const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d3));
                const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
                const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
                const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
                const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
                a0 = Q6_Vsf_vadd_VsfVsf(a0, p0);
                a1 = Q6_Vsf_vadd_VsfVsf(a1, p1);
                a2 = Q6_Vsf_vadd_VsfVsf(a2, p2);
                a3 = Q6_Vsf_vadd_VsfVsf(a3, p3);
            }
            const int64_t coff = int64_t(lp) * 32;
            if constexpr (HasEp) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, *reinterpret_cast<const HVX_UVector *>(res0 + coff));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, *reinterpret_cast<const HVX_UVector *>(res1 + coff));
                a2 = Q6_Vsf_vadd_VsfVsf(a2, *reinterpret_cast<const HVX_UVector *>(res2 + coff));
                a3 = Q6_Vsf_vadd_VsfVsf(a3, *reinterpret_cast<const HVX_UVector *>(res3 + coff));
                if constexpr (EpStats) {
                    sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
                    sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(a1, a1));
                    sq2 = Q6_Vqf32_vadd_Vqf32Vqf32(sq2, Q6_Vqf32_vmpy_VsfVsf(a2, a2));
                    sq3 = Q6_Vqf32_vadd_Vqf32Vqf32(sq3, Q6_Vqf32_vmpy_VsfVsf(a3, a3));
                }
                if (use_nt) {
                    hvx_store_nt_aligned(dst0 + coff, a0, q_all);
                    hvx_store_nt_aligned(dst1 + coff, a1, q_all);
                    hvx_store_nt_aligned(dst2 + coff, a2, q_all);
                    hvx_store_nt_aligned(dst3 + coff, a3, q_all);
                } else {
                    hmx2_store_row(dst0 + coff, a0); hmx2_store_row(dst1 + coff, a1);
                    hmx2_store_row(dst2 + coff, a2); hmx2_store_row(dst3 + coff, a3);
                }
            } else if (!panel_out) {
                if (use_nt) {
                    hvx_store_nt_aligned(dst0 + coff, a0, q_all);
                    hvx_store_nt_aligned(dst1 + coff, a1, q_all);
                    hvx_store_nt_aligned(dst2 + coff, a2, q_all);
                    hvx_store_nt_aligned(dst3 + coff, a3, q_all);
                } else {
                    hmx2_store_row(dst0 + coff, a0); hmx2_store_row(dst1 + coff, a1);
                    hmx2_store_row(dst2 + coff, a2); hmx2_store_row(dst3 + coff, a3);
                }
            } else {
                float *pbase = panel_out[cp0 * 2 + lp];
                hmx2_store_row(pbase + (r0 + 0) * out_stride, a0);
                hmx2_store_row(pbase + (r0 + 1) * out_stride, a1);
                hmx2_store_row(pbase + (r0 + 2) * out_stride, a2);
                hmx2_store_row(pbase + (r0 + 3) * out_stride, a3);
            }
        }
        if constexpr (EpStats) {
            psq[r0 + 0] = sq0; psq[r0 + 1] = sq1; psq[r0 + 2] = sq2; psq[r0 + 3] = sq3;
        }
    }
}

inline void kq_dispatch_epilogue(
    bool is_glu, bool use_ep, bool ep_stats,
    const uint8_t *out_base, const float *dw_base, const float *vtcm_da,
    float *out, const float *ep_res, float *ep_dst, float *const *panel_out,
    HVX_Vector *psq, int64_t M, int64_t out_stride, uint32_t cp0,
    uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_cp,
    uint32_t q_begin, uint32_t q_end, bool use_nt) {
    if (is_glu) {
        const int64_t col_chunk = int64_t(cp0 * 2) * 32;
        if (n_groups == 1)
            kq_epilogue_glu_chunk<1>(out_base, dw_base, vtcm_da, out, M, out_stride, col_chunk, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
        else if (n_groups == 2)
            kq_epilogue_glu_chunk<2>(out_base, dw_base, vtcm_da, out, M, out_stride, col_chunk, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
        else
            kq_epilogue_glu_chunk<0>(out_base, dw_base, vtcm_da, out, M, out_stride, col_chunk, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
        return;
    }
    if (!use_ep)
        kq_epilogue_gemm_chunk<false, false>(out_base, dw_base, vtcm_da, out, ep_res, ep_dst, panel_out, psq, M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
    else if (!ep_stats)
        kq_epilogue_gemm_chunk<true, false>(out_base, dw_base, vtcm_da, out, ep_res, ep_dst, panel_out, psq, M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
    else
        kq_epilogue_gemm_chunk<true, true>(out_base, dw_base, vtcm_da, out, ep_res, ep_dst, panel_out, psq, M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
}

// Pre-packed W8A8 cache table (arena-backed, position-independent across delayed HAP_mmap VAs
// for BOTH source rdata AND per-program delayed W8A8 arena slabs!).
struct kq_w8a8_cache_entry {
    unsigned int tag;
    uintptr_t rel;
    int64_t N, K;
    uint32_t fmt_id;
    uint32_t fwht;
    uint32_t slab_idx;
    size_t slab_off;
    unsigned char *packed;
};
inline kq_w8a8_cache_entry g_kq_w8a8_cache[512];
inline uint32_t g_kq_w8a8_cache_count = 0;
inline unsigned int g_kq_w8a8_epoch = 0;

using kq_rescale_fn_t = void (*)(const unsigned char *__restrict, uint32_t, uint8_t *__restrict, size_t,
                                 float *__restrict, HVX_Vector *__restrict);

template <kq_encoding F, bool UseFwht>
inline kq_rescale_fn_t kq_rescale_fn() {
    if constexpr (F == kq_encoding::q6_k) return &rescale_q6k_superblock_vtcm<UseFwht>;
    else return &rescale_q45k_superblock_vtcm<F, UseFwht>;
}

__attribute__((noinline)) inline const unsigned char *kq_w8a8_get_or_pack_impl(
    const unsigned char *W_panel, int64_t N, int64_t K,
    uint32_t fid, uint32_t fw, uint32_t unit_k, uint32_t unit_bytes, kq_rescale_fn_t rescale_fn) {
    const bool has_off = (&ftt_hexagon_w8a8_arena_alloc_off != nullptr) && (&ftt_hexagon_w8a8_slab_base != nullptr);
    if (!has_off && &ftt_hexagon_w8a8_arena_alloc == nullptr) return nullptr;
    const unsigned int cur_epoch = (&ftt_hexagon_w8a8_arena_epoch != nullptr) ? ftt_hexagon_w8a8_arena_epoch : 0u;
    if (cur_epoch != g_kq_w8a8_epoch) {
        g_kq_w8a8_cache_count = 0;
        g_kq_w8a8_epoch = cur_epoch;
    }
    const unsigned int tag = ftt_hexagon_panel_tag;
    const uintptr_t rel = reinterpret_cast<uintptr_t>(W_panel) - ftt_hexagon_panel_base;
    for (uint32_t i = 0; i < g_kq_w8a8_cache_count; ++i) {
        const auto &e = g_kq_w8a8_cache[i];
        if (e.tag == tag && e.rel == rel && e.N == N && e.K == K && e.fmt_id == fid && e.fwht == fw) {
            if (has_off) {
                unsigned char *sb = ftt_hexagon_w8a8_slab_base(e.slab_idx);
                return sb ? (sb + e.slab_off) : nullptr;
            }
            return e.packed;
        }
    }
    if (g_kq_w8a8_cache_count >= 512u) return nullptr;
    const uint32_t kg_units = KGROUP / unit_k;
    if (N <= 0 || N % 64 || K <= 0 || K % unit_k) return nullptr;
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_units_total = uint32_t(K / unit_k);
    const uint32_t n_groups = (n_units_total + kg_units - 1) / kg_units;
    const uint32_t panel_bytes = n_units_total * unit_bytes;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t pair_stride = (pair_wt_bytes + pair_bias_bytes + pair_dw_bytes + 127u) & ~127u;
    const uint32_t total_pairs = uint32_t(N / 64);
    const size_t total_bytes = size_t(total_pairs) * pair_stride;

    unsigned int slab_idx = 0;
    size_t slab_off = 0;
    unsigned char *dst_mem = has_off
        ? ftt_hexagon_w8a8_arena_alloc_off(total_bytes, 256, &slab_idx, &slab_off)
        : ftt_hexagon_w8a8_arena_alloc(total_bytes, 256);
    if (!dst_mem) return nullptr;

    const uint32_t max_grp_bytes = (kg_units * unit_bytes + 2047u) & ~2047u;
    const uint32_t scratch_per_part = ((pair_stride + max_grp_bytes) + 2047u) & ~2047u;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return nullptr;
    uint32_t max_workers = hmx_vtcm_bytes / scratch_per_part;
    if (max_workers == 0) { hmx_release(); return nullptr; }
    if (max_workers > pool_parts) max_workers = pool_parts;

    auto worker = [&](unsigned part, unsigned parts) {
        if (part >= max_workers) return;
        const unsigned eff = parts < max_workers ? parts : max_workers;
        const uint32_t p_begin = total_pairs * part / eff;
        const uint32_t p_end = total_pairs * (part + 1) / eff;
        uint8_t *scratch = vtcm + size_t(part) * scratch_per_part;
        uint8_t *dst_wt_base = scratch;
        uint8_t *dst_bias_base = scratch + pair_wt_bytes;
        float *dst_dw_base = reinterpret_cast<float *>(scratch + pair_wt_bytes + pair_bias_bytes);
        uint8_t *st_buf = scratch + pair_stride;
        for (uint32_t p = p_begin; p < p_end; ++p) {
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const unsigned char *src_panel = W_panel + size_t(p * 2 + sub) * panel_bytes;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t u0 = g * kg_units;
                    const uint32_t n_u = (u0 + kg_units <= n_units_total) ? kg_units : (n_units_total - u0);
                    const uint32_t kt0 = g * KGROUP_TILES;
                    memcpy(st_buf, src_panel + size_t(u0) * unit_bytes, size_t(n_u) * unit_bytes);
                    uint8_t *dst_wt = dst_wt_base + size_t(kt0) * (2 * WT_TILE_BYTES) + sub * WT_TILE_BYTES;
                    auto *dst_bias = reinterpret_cast<HVX_Vector *>(
                        dst_bias_base + ((size_t(sub) * n_groups + g) * 2) * BIAS_BANK_BYTES);
                    float *dst_dw = dst_dw_base + (size_t(sub) * n_groups + g) * 32;
                    rescale_fn(st_buf, n_u, dst_wt, 2 * WT_TILE_BYTES, dst_dw, dst_bias);
                }
            }
            memcpy(dst_mem + size_t(p) * pair_stride, scratch, pair_stride);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(dst_mem), total_bytes,
                         QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    hmx_release();
    g_kq_w8a8_cache[g_kq_w8a8_cache_count++] = {tag, rel, N, K, fid, fw, slab_idx, slab_off, dst_mem};
    return dst_mem;
}

__attribute__((noinline)) inline bool kq_hmx_w8a8_gemm_packed_impl(
    const float *const *sources, bool contiguous,
    const unsigned char *W_w8a8, const unsigned char *W_up,
    float *out, int64_t M, int64_t N, int64_t K, int64_t out_stride,
    float *const *panel_out, bool use_ep, const float *ep_res, float *ep_dst, bool ep_stats, bool use_fwht) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    const uint32_t n_mats = W_up ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_wt_bias_bytes = pair_wt_bytes + pair_bias_bytes;
    const uint32_t pair_wt_bias_aligned = (pair_wt_bias_bytes + 2047u) & ~2047u;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t pair_stride = (pair_wt_bias_bytes + pair_dw_bytes + 127u) & ~127u;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t max_hmx_pairs = 16u;
    const uint32_t max_dw_ring_slot = (max_hmx_pairs * pair_dw_bytes + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * max_dw_ring_slot;
    if (act_bytes + da_bytes + dw_ring_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total;
    const uint32_t per_logical_pair = n_mats * (pair_wt_bias_aligned + per_pair_out);
    uint32_t c_pairs = (rem / 2) / per_logical_pair;
    if (c_pairs == 0) return false;
    const uint32_t total_pairs_cap = n_col_tiles / 2;
    const uint32_t pipe_cap = (total_pairs_cap >= 8u) ? (total_pairs_cap / 4u) : 2u;
    if (c_pairs > pipe_cap) c_pairs = pipe_cap;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > total_pairs_cap) c_pairs = total_pairs_cap;

    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dw_ring_base = vtcm + act_bytes + da_bytes;
    uint8_t *dw_ring[3] = { dw_ring_base, dw_ring_base + max_dw_ring_slot, dw_ring_base + 2 * max_dw_ring_slot };
    const uint32_t slot_wt_bytes = (c_pairs * n_mats) * pair_wt_bias_aligned;
    const uint32_t slot_out_bytes = ((c_pairs * n_mats) * per_pair_out + 2047u) & ~2047u;
    const uint32_t slot_stride = slot_wt_bytes + slot_out_bytes;
    uint8_t *slot_base[2] = { dw_ring_base + dw_ring_total, dw_ring_base + dw_ring_total + slot_stride };

    if (ep_stats) {
        auto zero_sq = [&](unsigned part, unsigned) {
            HVX_Vector *psq = g_hmx2_part_sq[part];
            for (int64_t r = 0; r < M; ++r) psq[r] = Q6_V_vzero();
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(zero_sq) *>(o))(p, ps); }, &zero_sq);
    }

    const uint32_t act_sig = contiguous ? kq_act_quick_sig(sources, M, K) : 0u;
    const bool hit_act = contiguous && g_kq_act_cache.valid && g_kq_act_cache.gen == pre_gen
                         && g_kq_act_cache.src0 == sources[0] && g_kq_act_cache.M == M && g_kq_act_cache.K == K
                         && g_kq_act_cache.fwht == use_fwht && g_kq_act_cache.sig == act_sig;
    if (!hit_act) {
        if (use_fwht)
            kq_quantize_activations_all<true>(
                sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                M, K, n_row_tiles_64, n_k_tiles, n_groups);
        else
            kq_quantize_activations_all<false>(
                sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                M, K, n_row_tiles_64, n_k_tiles, n_groups);
    }

    const float *nt_target = use_ep ? ep_dst : out;
    const bool aligned_dst = !panel_out && !((reinterpret_cast<uintptr_t>(nt_target) | (out_stride * 4)) & 127);
    const bool use_nt = aligned_dst && (!use_ep || ep_dst != ep_res)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);

    auto enqueue_weights = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                               unsigned w, unsigned nw, unsigned ring_part,
                               udma_descriptor **descs, uint32_t &n_descs) {
        const uint32_t p_begin = n_cp * w / nw, p_end = n_cp * (w + 1) / nw;
        n_descs = 0;
        if (p_begin >= p_end) return;
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        uint8_t *wt_dst_base = slot_base[s];
        uint8_t *dw_dst_base = dw_ring[dw_slot];
        for (uint32_t lp = p_begin; lp < p_end; ++lp) {
            const uint32_t sp0 = lp * n_mats;
            const unsigned char *src0 = W_w8a8 + size_t(cp0 + lp) * pair_stride;
            descs[n_descs++] = udma_push_contig_v81(ring, src0, wt_dst_base + size_t(sp0) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
            descs[n_descs++] = udma_push_contig_v81(ring, src0 + pair_wt_bias_bytes, dw_dst_base + size_t(sp0) * pair_dw_bytes, pair_dw_bytes, true);
            if (W_up) {
                const uint32_t sp1 = sp0 + 1u;
                const unsigned char *src1 = W_up + size_t(cp0 + lp) * pair_stride;
                descs[n_descs++] = udma_push_contig_v81(ring, src1, wt_dst_base + size_t(sp1) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
                descs[n_descs++] = udma_push_contig_v81(ring, src1 + pair_wt_bias_bytes, dw_dst_base + size_t(sp1) * pair_dw_bytes, pair_dw_bytes, true);
            }
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                              unsigned w, unsigned nw, unsigned part_id) {
        const uint32_t total_quads = n_row_tiles_64 * 16;
        const uint32_t q_begin = total_quads * w / nw, q_end = total_quads * (w + 1) / nw;
        if (q_begin >= q_end) return;
        kq_dispatch_epilogue(
            W_up != nullptr, use_ep, ep_stats,
            slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
            out, ep_res, ep_dst, panel_out, g_hmx2_part_sq[part_id],
            M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
    };

    auto hmx_compute_slot = [&](uint32_t s, uint32_t n_hmx_pairs) {
        const uint32_t n_panels = n_hmx_pairs * 2;
        const uint8_t *wt_slot_base = slot_base[s];
        uint8_t *out_base = slot_base[s] + slot_wt_bytes;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1), cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1), cvt_s_lo = cvt_ctrl(3, 1, 0);
        if (!hmx_lock()) __builtin_trap();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_hmx_pairs; ++p) {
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
                        "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
        hmx_unlock();
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) { const uint32_t left = total_pairs - c * c_pairs; return left < c_pairs ? left : c_pairs; };

    auto pro_fn = [&](unsigned part, unsigned parts) {
        udma_descriptor *descs[64]; uint32_t nd = 0;
        enqueue_weights(0, 0, chunk_cp0(0), chunk_ncp(0), part, parts, part, descs, nd);
        for (uint32_t i = 0; i < nd; ++i) udma_wait(descs[i]);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pro_fn) *>(o))(p, ps); }, &pro_fn);

    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
        const uint32_t cur_ncp = chunk_ncp(ch);
        auto pipe_step = [&](unsigned part, unsigned parts) {
            if (part == 0) { hmx_compute_slot(cur_s, cur_ncp * n_mats); return; }
            const unsigned w = part - 1, nw = parts - 1;
            udma_descriptor *descs[64]; uint32_t nd = 0;
            if (ch + 1 < n_chunks)
                enqueue_weights(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), w, nw, part, descs, nd);
            if (ch > 0)
                epilogue_slice(nxt_s, (ch - 1) % 3, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw, part);
            for (uint32_t i = 0; i < nd; ++i) udma_wait(descs[i]);
        };
        if (pool_parts >= 2) {
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pipe_step) *>(o))(p, ps); }, &pipe_step);
        } else {
            hmx_compute_slot(cur_s, cur_ncp * n_mats);
            epilogue_slice(cur_s, ch % 3, chunk_cp0(ch), cur_ncp, 0, 1, 0);
            if (ch + 1 < n_chunks) {
                udma_descriptor *descs[64]; uint32_t nd = 0;
                enqueue_weights(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), 0, 1, 0, descs, nd);
                for (uint32_t i = 0; i < nd; ++i) udma_wait(descs[i]);
            }
        }
    }

    if (pool_parts >= 2) {
        const uint32_t last_s = (n_chunks - 1) & 1u;
        const uint32_t last_dw = (n_chunks - 1) % 3;
        auto ep_last = [&](unsigned part, unsigned parts) {
            epilogue_slice(last_s, last_dw, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts, part);
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(ep_last) *>(o))(p, ps); }, &ep_last);
    }

    if (ep_stats) {
        auto red_sq = [&](unsigned part, unsigned parts) {
            const int64_t r0 = M * part / parts, r1 = M * (part + 1) / parts;
            for (int64_t r = r0; r < r1; ++r) {
                HVX_Vector acc = g_hmx2_part_sq[0][r];
                for (unsigned p = 1; p < parts; ++p)
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, g_hmx2_part_sq[p][r]);
                g_row_stats[r] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(acc));
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(red_sq) *>(o))(p, ps); }, &red_sq);
    }

    const bool can_cache_act = contiguous && (out != sources[0]) && (!use_ep || ep_dst != sources[0]);
    g_kq_act_cache = {g_hmx_acquire_gen, sources[0], M, K, use_fwht, act_sig, can_cache_act};
    hmx_release();
    return true;
}

__attribute__((noinline)) inline bool kq_hmx_w8a8_gemm_otf_impl(
    const float *const *sources, bool contiguous,
    const unsigned char *W_panel, const unsigned char *W_up,
    float *out, int64_t M, int64_t N, int64_t K, int64_t out_stride,
    float *const *panel_out, bool use_ep, const float *ep_res, float *ep_dst, bool ep_stats,
    uint32_t unit_k, uint32_t unit_bytes, bool use_fwht, kq_rescale_fn_t rescale_fn) {
    const uint32_t kg_units = KGROUP / unit_k;
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % unit_k) return false;

    const uint32_t n_mats = W_up ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_units_total = uint32_t(K / unit_k);
    const uint32_t n_groups = (n_units_total + kg_units - 1) / kg_units;
    const uint32_t panel_bytes = n_units_total * unit_bytes;
    const uint32_t max_grp_bytes = (kg_units * unit_bytes + 2047u) & ~2047u;

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t max_hmx_pairs = 16u;
    const uint32_t per_pair_dw = 2 * n_groups * 128;
    const uint32_t max_dw_ring_slot = (max_hmx_pairs * per_pair_dw + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * max_dw_ring_slot;
    const uint32_t dma_stage_per_part = 2 * max_grp_bytes;
    const uint32_t dma_stage_total = pool_parts * dma_stage_per_part;
    if (act_bytes + da_bytes + dw_ring_total + dma_stage_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total - dma_stage_total;
    const uint32_t per_pair_wt = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t per_pair_bias = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;
    const uint32_t per_logical_pair = n_mats * (((per_pair_wt + per_pair_bias + per_pair_out) + 2047u) & ~2047u);
    uint32_t c_pairs = (rem / 2) / per_logical_pair;
    if (c_pairs == 0) return false;
    const uint32_t total_pairs_cap = n_col_tiles / 2;
    const uint32_t pipe_cap = (total_pairs_cap >= 8u) ? (total_pairs_cap / 4u) : 2u;
    if (c_pairs > pipe_cap) c_pairs = pipe_cap;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > total_pairs_cap) c_pairs = total_pairs_cap;

    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dw_ring_base = vtcm + act_bytes + da_bytes;
    uint8_t *dw_ring[3] = { dw_ring_base, dw_ring_base + max_dw_ring_slot, dw_ring_base + 2 * max_dw_ring_slot };
    uint8_t *dma_stage_base = vtcm + hmx_vtcm_bytes - dma_stage_total;
    const uint32_t wt_off = 0;
    const uint32_t bias_off = (c_pairs * n_mats * per_pair_wt + 2047u) & ~2047u;
    const uint32_t out_off = (bias_off + c_pairs * n_mats * per_pair_bias + 2047u) & ~2047u;
    const uint32_t slot_stride = (out_off + c_pairs * n_mats * per_pair_out + 2047u) & ~2047u;
    uint8_t *slot_base[2] = { dw_ring_base + dw_ring_total, dw_ring_base + dw_ring_total + slot_stride };

    if (ep_stats) {
        auto zero_sq = [&](unsigned part, unsigned) {
            HVX_Vector *psq = g_hmx2_part_sq[part];
            for (int64_t r = 0; r < M; ++r) psq[r] = Q6_V_vzero();
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(zero_sq) *>(o))(p, ps); }, &zero_sq);
    }

    const uint32_t act_sig = contiguous ? kq_act_quick_sig(sources, M, K) : 0u;
    const bool hit_act = contiguous && g_kq_act_cache.valid && g_kq_act_cache.gen == pre_gen
                         && g_kq_act_cache.src0 == sources[0] && g_kq_act_cache.M == M && g_kq_act_cache.K == K
                         && g_kq_act_cache.fwht == use_fwht && g_kq_act_cache.sig == act_sig;
    if (!hit_act) {
        if (use_fwht)
            kq_quantize_activations_all<true>(
                sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                M, K, n_row_tiles_64, n_k_tiles, n_groups);
        else
            kq_quantize_activations_all<false>(
                sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                M, K, n_row_tiles_64, n_k_tiles, n_groups);
    }

    const float *nt_target = use_ep ? ep_dst : out;
    const bool aligned_dst = !panel_out && !((reinterpret_cast<uintptr_t>(nt_target) | (out_stride * 4)) & 127);
    const bool use_nt = aligned_dst && (!use_ep || ep_dst != ep_res)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);

    auto prep_weights_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                                  unsigned w, unsigned nw, unsigned ring_part) {
        const uint32_t n_slot_panels = n_cp * n_mats * 2;
        const uint32_t total_tasks = n_slot_panels * n_groups;
        const uint32_t t_begin = total_tasks * w / nw, t_end = total_tasks * (w + 1) / nw;
        if (t_begin >= t_end) return;
        uint8_t *wt_base = slot_base[s] + wt_off;
        uint8_t *bias_base = slot_base[s] + bias_off;
        float *dw_base = reinterpret_cast<float *>(dw_ring[dw_slot]);
        uint8_t *st_buf[2] = {
            dma_stage_base + ring_part * dma_stage_per_part,
            dma_stage_base + ring_part * dma_stage_per_part + max_grp_bytes,
        };
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        auto issue_task = [&](uint32_t task, int b) -> udma_descriptor * {
            const uint32_t sp = task / n_groups, g = task % n_groups;
            const uint32_t pair_slot = sp >> 1, sub = sp & 1;
            const uint32_t lp = W_up ? (pair_slot >> 1) : pair_slot;
            const bool is_up = W_up && ((pair_slot & 1) != 0);
            const unsigned char *W_cur = is_up ? W_up : W_panel;
            const uint32_t global_panel = (cp0 + lp) * 2 + sub;
            const uint32_t u0 = g * kg_units;
            const uint32_t n_u = (u0 + kg_units <= n_units_total) ? kg_units : (n_units_total - u0);
            const unsigned char *src = W_cur + size_t(global_panel) * panel_bytes + size_t(u0) * unit_bytes;
            return udma_push_contig_v81(ring, src, st_buf[b], n_u * unit_bytes, true);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue_task(t_begin, 0);
        for (uint32_t task = t_begin; task < t_end; ++task) {
            const int cur = int((task - t_begin) & 1u), nxt = cur ^ 1;
            if (task + 1 < t_end) pend[nxt] = issue_task(task + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t sp = task / n_groups, g = task % n_groups;
            const uint32_t u0 = g * kg_units;
            const uint32_t n_u = (u0 + kg_units <= n_units_total) ? kg_units : (n_units_total - u0);
            const uint32_t kt0 = g * KGROUP_TILES;
            uint8_t *dst_wt = wt_base + (size_t(sp >> 1) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES) + (sp & 1) * WT_TILE_BYTES;
            auto *dst_bias = reinterpret_cast<HVX_Vector *>(bias_base + ((size_t(sp) * n_groups + g) * 2) * BIAS_BANK_BYTES);
            float *dst_dw = dw_base + (size_t(sp) * n_groups + g) * 32;
            rescale_fn(st_buf[cur], n_u, dst_wt, 2 * WT_TILE_BYTES, dst_dw, dst_bias);
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                              unsigned w, unsigned nw, unsigned part_id) {
        const uint32_t total_quads = n_row_tiles_64 * 16;
        const uint32_t q_begin = total_quads * w / nw, q_end = total_quads * (w + 1) / nw;
        if (q_begin >= q_end) return;
        kq_dispatch_epilogue(
            W_up != nullptr, use_ep, ep_stats,
            slot_base[s] + out_off, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
            out, ep_res, ep_dst, panel_out, g_hmx2_part_sq[part_id],
            M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
    };

    auto hmx_compute_slot = [&](uint32_t s, uint32_t n_hmx_pairs) {
        const uint32_t n_panels = n_hmx_pairs * 2;
        const uint8_t *wt_base = slot_base[s] + wt_off;
        const uint8_t *bias_base = slot_base[s] + bias_off;
        uint8_t *out_base = slot_base[s] + out_off;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1), cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1), cvt_s_lo = cvt_ctrl(3, 1, 0);
        if (!hmx_lock()) __builtin_trap();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_hmx_pairs; ++p) {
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
                        "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
        hmx_unlock();
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) { const uint32_t left = total_pairs - c * c_pairs; return left < c_pairs ? left : c_pairs; };

    auto pro_fn = [&](unsigned part, unsigned parts) {
        prep_weights_slice(0, 0, chunk_cp0(0), chunk_ncp(0), part, parts, part);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pro_fn) *>(o))(p, ps); }, &pro_fn);

    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
        const uint32_t cur_ncp = chunk_ncp(ch);
        auto pipe_step = [&](unsigned part, unsigned parts) {
            if (part == 0) { hmx_compute_slot(cur_s, cur_ncp * n_mats); return; }
            const unsigned w = part - 1, nw = parts - 1;
            if (ch > 0)
                epilogue_slice(nxt_s, (ch - 1) % 3, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw, part);
            if (ch + 1 < n_chunks)
                prep_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), w, nw, part);
        };
        if (pool_parts >= 2) {
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pipe_step) *>(o))(p, ps); }, &pipe_step);
        } else {
            hmx_compute_slot(cur_s, cur_ncp * n_mats);
            epilogue_slice(cur_s, ch % 3, chunk_cp0(ch), cur_ncp, 0, 1, 0);
            if (ch + 1 < n_chunks)
                prep_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), 0, 1, 0);
        }
    }

    if (pool_parts >= 2) {
        const uint32_t last_s = (n_chunks - 1) & 1u;
        const uint32_t last_dw = (n_chunks - 1) % 3;
        auto ep_last = [&](unsigned part, unsigned parts) {
            epilogue_slice(last_s, last_dw, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts, part);
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(ep_last) *>(o))(p, ps); }, &ep_last);
    }

    if (ep_stats) {
        auto red_sq = [&](unsigned part, unsigned parts) {
            const int64_t r0 = M * part / parts, r1 = M * (part + 1) / parts;
            for (int64_t r = r0; r < r1; ++r) {
                HVX_Vector acc = g_hmx2_part_sq[0][r];
                for (unsigned p = 1; p < parts; ++p)
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, g_hmx2_part_sq[p][r]);
                g_row_stats[r] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(acc));
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(red_sq) *>(o))(p, ps); }, &red_sq);
    }

    const bool can_cache_act = contiguous && (out != sources[0]) && (!use_ep || ep_dst != sources[0]);
    g_kq_act_cache = {g_hmx_acquire_gen, sources[0], M, K, use_fwht, act_sig, can_cache_act};
    hmx_release();
    return true;
}

__attribute__((noinline)) inline bool q8_0_w8a8_pair_32_impl(
    const float *const *sources, bool contiguous, const unsigned char *panel_a, const unsigned char *panel_b,
    int64_t M, int64_t K, float *out_a, float *out_b) {
    if (M < 128 || (M % 64) != 0 || K <= 0 || (K % 64) != 0) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_pairs_total = uint32_t(K / 64);
    const uint32_t kg_pairs = KGROUP / 64;
    const uint32_t n_groups = (n_pairs_total + kg_pairs - 1) / kg_pairs;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t wt_bytes = (n_k_tiles * 2 * WT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t bias_bytes = (2 * n_groups * 2 * BIAS_BANK_BYTES + 2047u) & ~2047u;
    const uint32_t dw_bytes = (2 * n_groups * 128 + 2047u) & ~2047u;
    const uint32_t out_bytes = (n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t max_grp_bytes = (kg_pairs * q8_0_pair_bytes + 2047u) & ~2047u;
    const uint32_t st_total = 2 * n_groups * max_grp_bytes;
    if (act_bytes + da_bytes + wt_bytes + bias_bytes + dw_bytes + out_bytes + st_total > hmx_vtcm_bytes)
        return false;

    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *wt_base = vtcm + act_bytes + da_bytes;
    uint8_t *bias_base = wt_base + wt_bytes;
    float *dw_base = reinterpret_cast<float *>(bias_base + bias_bytes);
    uint8_t *out_base = reinterpret_cast<uint8_t *>(dw_base) + dw_bytes;
    uint8_t *st_base = out_base + out_bytes;

    const uint32_t act_sig = contiguous ? kq_act_quick_sig(sources, M, K) : 0u;
    const bool hit_act = contiguous && g_kq_act_cache.valid && g_kq_act_cache.gen == pre_gen
                         && g_kq_act_cache.src0 == sources[0] && g_kq_act_cache.M == M && g_kq_act_cache.K == K
                         && !g_kq_act_cache.fwht && g_kq_act_cache.sig == act_sig;
    if (!hit_act) {
        kq_quantize_activations_all<false>(
            sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
            M, K, n_row_tiles_64, n_k_tiles, n_groups);
    }

    const uint32_t total_tasks = 2 * n_groups;
    auto prep_w = [&](unsigned part, unsigned parts) {
        for (uint32_t t = part; t < total_tasks; t += parts) {
            const uint32_t sub = t / n_groups, g = t % n_groups;
            const unsigned char *src_p = sub ? panel_b : panel_a;
            const uint32_t p0 = g * kg_pairs;
            const uint32_t np = (p0 + kg_pairs <= n_pairs_total) ? kg_pairs : (n_pairs_total - p0);
            uint8_t *sb = st_base + size_t(t) * max_grp_bytes;
            memcpy(sb, src_p + size_t(p0) * q8_0_pair_bytes, size_t(np) * q8_0_pair_bytes);
            const uint32_t kt0 = g * KGROUP_TILES;
            rescale_q8_0_panel_superblock_vtcm(
                sb, np, wt_base + size_t(kt0) * (2 * WT_TILE_BYTES) + sub * WT_TILE_BYTES, 2 * WT_TILE_BYTES,
                dw_base + (size_t(sub) * n_groups + g) * 32,
                reinterpret_cast<HVX_Vector *>(bias_base + ((size_t(sub) * n_groups + g) * 2) * BIAS_BANK_BYTES));
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(prep_w) *>(o))(p, ps); }, &prep_w);

    const uint32_t cm_rng = out_cm_range();
    const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1), cvt_p_lo = cvt_ctrl(1, 1, 0);
    const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1), cvt_s_lo = cvt_ctrl(3, 1, 0);
    if (!hmx_lock()) __builtin_trap();
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt0 = g * KGROUP_TILES;
        const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
        const uint8_t *wt_pair = wt_base + size_t(kt0) * (2 * WT_TILE_BYTES);
        load_bias_bank(bias_base + ((0u * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
        load_bias_bank(bias_base + ((0u * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
        load_bias_bank(bias_base + ((1u * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
        load_bias_bank(bias_base + ((1u * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
        for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
            const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
            const size_t oidx = (size_t(g) * n_row_tiles_64 + rt) * 4;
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
                "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                   "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
        }
    }
    hmx_unlock();

    float *pout[2] = {out_a, out_b};
    const uint32_t total_quads = n_row_tiles_64 * 16;
    auto ep_fn = [&](unsigned part, unsigned parts) {
        const uint32_t qb = total_quads * part / parts, qe = total_quads * (part + 1) / parts;
        if (qb < qe)
            kq_epilogue_gemm_chunk<false, false>(
                out_base, dw_base, vtcm_da, nullptr, nullptr, nullptr, pout, nullptr,
                M, 32, 0, n_groups, n_row_tiles_64, 1, qb, qe, false);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(ep_fn) *>(o))(p, ps); }, &ep_fn);

    g_kq_act_cache = {g_hmx_acquire_gen, sources[0], M, K, false, act_sig, contiguous};
    hmx_release();
    return true;
}

template <int64_t K, int64_t M, class SourceAt>
inline bool q8_0_hmx_w8a8_pair_run(SourceAt source_at, const unsigned char *base_a, const unsigned char *base_b,
                                   int64_t rows, float *out_a, float *out_b) {
    if constexpr (M < 128 || (M % 64) != 0 || (K % 64) != 0) {
        (void)source_at; (void)base_a; (void)base_b; (void)rows; (void)out_a; (void)out_b;
        return false;
    } else {
        if (rows != 32) return false;
        if (!prepare_q8_0(base_a, rows, K) || !prepare_q8_0(base_b, rows, K)) return false;
        const float *sources[M];
        bool contiguous = true;
        for (int64_t m = 0; m < M; ++m) {
            sources[m] = source_at(m);
            if (m > 0 && sources[m] != sources[0] + m * K) contiguous = false;
        }
        return q8_0_w8a8_pair_32_impl(sources, contiguous, base_a, base_b, M, K, out_a, out_b);
    }
}

__attribute__((noinline)) inline bool kq_hmx_w8a8_dispatch(
    const float *const *sources, bool contiguous, const unsigned char *base, const unsigned char *base_b,
    int64_t M, int64_t rows, int64_t K, float *out, int64_t out_stride, float *const *panel_out,
    uint32_t fid, uint32_t unit_k, uint32_t unit_bytes, bool use_fwht, kq_rescale_fn_t rfn) {
    const uint32_t fw = use_fwht ? 1u : 0u;
    const unsigned char *pk_a = kq_w8a8_get_or_pack_impl(base, rows, K, fid, fw, unit_k, unit_bytes, rfn);
    const unsigned char *pk_b = base_b ? kq_w8a8_get_or_pack_impl(base_b, rows, K, fid, fw, unit_k, unit_bytes, rfn) : nullptr;
    const bool use_packed = (pk_a != nullptr) && (!base_b || pk_b != nullptr);

    hmx_epilogue_t &ep = g_hmx_epilogue;
    const bool use_ep = ep.armed && !base_b && !panel_out && ep.mm_out == out && ep.rows == M
                        && ep.cols == rows && out_stride == rows
                        && (!ep.row_stats || (M <= 512 && rows / q8_0_panel_rows <= 256));
    const float *const ep_res = use_ep ? ep.residual : nullptr;
    float *const ep_dst = use_ep ? ep.dst : nullptr;
    const bool ep_stats = use_ep && ep.row_stats;

    auto run_once = [&](const float *const *srcs, bool contig, int64_t cur_M,
                        float *cur_out, const float *cur_res, float *cur_dst, bool cur_stats) -> bool {
        if (use_packed)
            return kq_hmx_w8a8_gemm_packed_impl(
                srcs, contig, pk_a, pk_b, cur_out, cur_M, rows, K, out_stride,
                panel_out, use_ep, cur_res, cur_dst, cur_stats, use_fwht);
        return kq_hmx_w8a8_gemm_otf_impl(
            srcs, contig, base, base_b, cur_out, cur_M, rows, K, out_stride,
            panel_out, use_ep, cur_res, cur_dst, cur_stats, unit_k, unit_bytes, use_fwht, rfn);
    };

    bool ok = run_once(sources, contiguous, M, out, ep_res, ep_dst, ep_stats);
    if (!ok && M > 256 && !panel_out) {
        const int64_t M0 = (M / 128) * 64;
        const int64_t M1 = M - M0;
        float stats0[512];
        if (M0 <= 512 && run_once(sources, contiguous, M0, out, ep_res, ep_dst, ep_stats)) {
            if (use_ep && ep_stats)
                for (int64_t r = 0; r < M0; ++r) stats0[r] = g_row_stats[r];
            if (run_once(sources + M0, contiguous, M1, out + M0 * out_stride,
                         use_ep ? ep_res + M0 * out_stride : nullptr,
                         use_ep ? ep_dst + M0 * out_stride : nullptr, ep_stats)) {
                if (use_ep && ep_stats) {
                    for (int64_t r = M1 - 1; r >= 0; --r) g_row_stats[M0 + r] = g_row_stats[r];
                    for (int64_t r = 0; r < M0; ++r) g_row_stats[r] = stats0[r];
                }
                ok = true;
            }
        }
    }
    if (!ok) return false;
    g_act_handoff.valid = false;
    g_act_handoff.consume = false;
    g_act_handoff.produce = false;
    ep.armed = false;
    ep.consumed = false;
    if (use_ep) {
        if (ep_stats) g_row_stats_board = {ep_dst, M, rows};
        ep.dst = ep_dst;
        ep.consumed = true;
    }
    return true;
}

template <kq_encoding F, int64_t K, int64_t M, class SourceAt>
inline bool kq_hmx_w8a8_run(SourceAt source_at, const unsigned char *base, const unsigned char *base_b,
                            int64_t rows, float *out, int64_t out_stride, float *const *panel_out) {
    if constexpr (M < 128 || (M % 64) != 0 || (K % (32 * kq_format<F>::unit_tiles)) != 0
                  || (F != kq_encoding::q4_k && F != kq_encoding::q5_k && F != kq_encoding::q6_k)) {
        (void)source_at; (void)base; (void)base_b; (void)rows; (void)out; (void)out_stride; (void)panel_out;
        return false;
    } else {
        if (rows <= 0 || (rows % 64) != 0) return false;
        if (!prepare_kq<F>(base, rows, K)) return false;
        if (base_b && !prepare_kq<F>(base_b, rows, K)) return false;
        constexpr bool use_fwht =
#if defined(FTT_W8A8_FWHT_ALL)
            true;
#else
            (F == kq_encoding::q6_k) || (K > 4096);
#endif
        const float *sources[M];
        bool contiguous = true;
        for (int64_t m = 0; m < M; ++m) {
            sources[m] = source_at(m);
            if (m > 0 && sources[m] != sources[0] + m * K) contiguous = false;
        }
        using fmt = kq_format<F>;
        return kq_hmx_w8a8_dispatch(
            sources, contiguous, base, base_b, M, rows, K, out, out_stride, panel_out,
            static_cast<uint32_t>(F), uint32_t(32 * fmt::unit_tiles), uint32_t(fmt::unit_bytes),
            use_fwht, kq_rescale_fn<F, use_fwht>());
    }
}

// Fused 129 GB/s UDMA RMSNorm + NT FP32 write + direct VTCM W8A8 activation quantization handoff:
// eliminates L2-cached 30 GB/s norm reads AND skips kq_quantize_activations_all on immediate W8A8 consumers!
__attribute__((noinline)) inline bool norm_apply_w8a8_handoff_impl(
    const float *src, const float *scale, const float *bias, float *dst, const float *inv_std,
    int64_t M, int64_t N) {
    if (M < 128 || (M % 64) != 0 || N <= 0 || (N % 64) != 0 || N > int64_t(KGROUP)) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(M * 4) + 2047u) & ~2047u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    const uint32_t wb_bytes = (uint32_t(2 * N * 4) + 2047u) & ~2047u;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + wb_bytes + stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    float *vtcm_sc = reinterpret_cast<float *>(vtcm + act_bytes + da_bytes);
    float *vtcm_bi = vtcm_sc + N;
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    memcpy(vtcm_sc, scale, size_t(N) * 4);
    memcpy(vtcm_bi, bias, size_t(N) * 4);

    const bool use_bypass = (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (N * 4)) & 127)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u)
                        && (dst != src);
    const uint32_t total_quads = n_row_tiles_64 * 16;

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) {
            return udma_push_contig_v81(ring, src + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector *__restrict wv = reinterpret_cast<const HVX_Vector *>(vtcm_sc);
        const HVX_Vector *__restrict bv = reinterpret_cast<const HVX_Vector *>(vtcm_bi);
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *b0 = reinterpret_cast<float *>(sbuf[cur]);
            float *b1 = b0 + N, *b2 = b1 + N, *b3 = b2 + N;
            float *d0 = dst + (r0 + 0) * N, *d1 = d0 + N, *d2 = d1 + N, *d3 = d2 + N;
            const HVX_Vector iv0 = hvx_f32(inv_std[r0 + 0]), iv1 = hvx_f32(inv_std[r0 + 1]);
            const HVX_Vector iv2 = hvx_f32(inv_std[r0 + 2]), iv3 = hvx_f32(inv_std[r0 + 3]);
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(b0), *v1 = reinterpret_cast<HVX_Vector *>(b1);
            HVX_Vector *v2 = reinterpret_cast<HVX_Vector *>(b2), *v3 = reinterpret_cast<HVX_Vector *>(b3);
            for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
                const HVX_Vector w = wv[kt], b = bv[kt];
                const HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0[kt], iv0), w), b);
                const HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1[kt], iv1), w), b);
                const HVX_Vector y2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2[kt], iv2), w), b);
                const HVX_Vector y3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v3[kt], iv3), w), b);
                v0[kt] = y0; v1[kt] = y1; v2[kt] = y2; v3[kt] = y3;
                const int64_t off = int64_t(kt) * 32;
                if (use_nt) {
                    hvx_store_nt_aligned(d0 + off, y0, q_all);
                    hvx_store_nt_aligned(d1 + off, y1, q_all);
                    hvx_store_nt_aligned(d2 + off, y2, q_all);
                    hvx_store_nt_aligned(d3 + off, y3, q_all);
                } else {
                    hmx2_store_row(d0 + off, y0); hmx2_store_row(d1 + off, y1);
                    hmx2_store_row(d2 + off, y2); hmx2_store_row(d3 + off, y3);
                }
            }
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            kq_quantize_act_quad_vtcm<false>(tile_row_base, vtcm_da + r0, b0, b1, b2, b3, rg, 0, n_k_tiles);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    // Compute quick signature directly from dst (for g_kq_act_cache verification on downstream W8A8 GEMMs).
    const float *s_ptrs[3] = { dst, dst + (M >> 1) * N, dst + (M - 1) * N };
    uint32_t h = 2166136261u;
    auto mix = [&](float f) { uint32_t b; memcpy(&b, &f, 4); h = (h ^ b) * 16777619u; };
    for (int i = 0; i < 3; ++i) { mix(s_ptrs[i][0]); mix(s_ptrs[i][N >> 1]); mix(s_ptrs[i][N - 1]); }
    g_kq_act_cache = {g_hmx_acquire_gen, dst, M, N, false, h, true};
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

inline uint32_t kq_quick_sig_contig(const float *dst, int64_t M, int64_t N) {
    const float *s_ptrs[3] = { dst, dst + (M >> 1) * N, dst + (M - 1) * N };
    uint32_t h = 2166136261u;
    auto mix = [&](float f) { uint32_t b; memcpy(&b, &f, 4); h = (h ^ b) * 16777619u; };
    for (int i = 0; i < 3; ++i) { mix(s_ptrs[i][0]); mix(s_ptrs[i][N >> 1]); mix(s_ptrs[i][N - 1]); }
    return h;
}

// Fused 129 GB/s UDMA paged_attention_combine (+ optional direct VTCM W8A8 handoff to attn_o):
// replaces L2-cached 30 GB/s HVX loads and eliminates attn_o's 4 MB DDR activation read on 1.7B!
__attribute__((noinline)) inline bool paged_attention_combine_w8a8_handoff_impl(
    const float *acc, const float *sum, float *dst,
    int64_t M, int64_t N, int64_t head_dim, bool do_w8a8_handoff) {
    if (M < 128 || (M % 64) != 0 || N <= 0 || (N % 64) != 0
        || head_dim <= 0 || (head_dim % 32) != 0 || (N % head_dim) != 0)
        return false;
    if (do_w8a8_handoff && N > int64_t(KGROUP)) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t act_bytes = do_w8a8_handoff ? ((n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u) : 0u;
    const uint32_t da_bytes = do_w8a8_handoff ? ((uint32_t(M * 4) + 2047u) & ~2047u) : 0u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;

    const bool use_bypass = (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (N * 4)) & 127)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);
    const uint32_t total_quads = n_row_tiles_64 * 16;
    const int64_t n_heads = N / head_dim;
    const uint32_t head_v = uint32_t(head_dim / 32);

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) {
            return udma_push_contig_v81(ring, acc + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *b0 = reinterpret_cast<float *>(sbuf[cur]);
            float *b1 = b0 + N, *b2 = b1 + N, *b3 = b2 + N;
            float *d0 = dst + (r0 + 0) * N, *d1 = d0 + N, *d2 = d1 + N, *d3 = d2 + N;
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(b0), *v1 = reinterpret_cast<HVX_Vector *>(b1);
            HVX_Vector *v2 = reinterpret_cast<HVX_Vector *>(b2), *v3 = reinterpret_cast<HVX_Vector *>(b3);
            for (int64_t h = 0; h < n_heads; ++h) {
                const HVX_Vector iv0 = hvx_f32(1.0f / sum[(r0 + 0) * n_heads + h]);
                const HVX_Vector iv1 = hvx_f32(1.0f / sum[(r0 + 1) * n_heads + h]);
                const HVX_Vector iv2 = hvx_f32(1.0f / sum[(r0 + 2) * n_heads + h]);
                const HVX_Vector iv3 = hvx_f32(1.0f / sum[(r0 + 3) * n_heads + h]);
                const uint32_t kt_base = uint32_t(h) * head_v;
                for (uint32_t k = 0; k < head_v; ++k) {
                    const uint32_t kt = kt_base + k;
                    const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(v0[kt], iv0);
                    const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(v1[kt], iv1);
                    const HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(v2[kt], iv2);
                    const HVX_Vector y3 = Q6_Vsf_vmpy_VsfVsf(v3[kt], iv3);
                    if (do_w8a8_handoff) { v0[kt] = y0; v1[kt] = y1; v2[kt] = y2; v3[kt] = y3; }
                    const int64_t off = int64_t(kt) * 32;
                    if (use_nt) {
                        hvx_store_nt_aligned(d0 + off, y0, q_all);
                        hvx_store_nt_aligned(d1 + off, y1, q_all);
                        hvx_store_nt_aligned(d2 + off, y2, q_all);
                        hvx_store_nt_aligned(d3 + off, y3, q_all);
                    } else {
                        hmx2_store_row(d0 + off, y0); hmx2_store_row(d1 + off, y1);
                        hmx2_store_row(d2 + off, y2); hmx2_store_row(d3 + off, y3);
                    }
                }
            }
            if (do_w8a8_handoff) {
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                kq_quantize_act_quad_vtcm<false>(tile_row_base, vtcm_da + r0, b0, b1, b2, b3, rg, 0, n_k_tiles);
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (do_w8a8_handoff) {
        g_kq_act_cache = {g_hmx_acquire_gen, dst, M, N, false, kq_quick_sig_contig(dst, M, N), true};
    } else {
        g_kq_act_cache.valid = false;
    }
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Fused 129 GB/s UDMA lhs * sigmoid(rhs) + minimax FP16 sigmoid + direct VTCM W8A8 handoff to attn_o:
// eliminates L2-cached 30 GB/s reads, 40-op FP32 sigmoid, unused FP16 VTCM writes, and attn_o's 8 MB DDR read!
__attribute__((noinline)) inline bool elementwise_gate_w8a8_handoff_impl(
    const float *lhs, const float *rhs, float *dst, int64_t M, int64_t N) {
    if (M < 128 || (M % 64) != 0 || N <= 0 || (N % 64) != 0 || N > int64_t(KGROUP)) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(M * 4) + 2047u) & ~2047u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t slot_bytes = 2 * quad_aligned;  // lhs + rhs per buffer
    const uint32_t stage_per_part = 2 * slot_bytes;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;

    const bool use_bypass = (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (N * 4)) & 127)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);
    const uint32_t total_quads = n_row_tiles_64 * 16;

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + slot_bytes };
        udma_ring &ring = g_w8a8_udma_rings[part];
        udma_descriptor *pend[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
        auto issue = [&](uint32_t q, int b) {
            pend[b][0] = udma_push_contig_v81(ring, lhs + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
            pend[b][1] = udma_push_contig_v81(ring, rhs + int64_t(q) * 4 * N, sbuf[b] + quad_aligned, quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) issue(q + 1, nxt);
            udma_wait(pend[cur][0]);
            udma_wait(pend[cur][1]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *lb0 = reinterpret_cast<float *>(sbuf[cur]);
            float *rb0 = reinterpret_cast<float *>(sbuf[cur] + quad_aligned);
            for (int r = 0; r < 4; ++r) {
                HVX_Vector *lv = reinterpret_cast<HVX_Vector *>(lb0 + r * N);
                const HVX_Vector *rv = reinterpret_cast<const HVX_Vector *>(rb0 + r * N);
                float *dr = dst + (r0 + r) * N;
                uint32_t kt = 0;
                for (; kt + 4 <= n_k_tiles; kt += 4) {
                    HVX_Vector sg[4] = {rv[kt], rv[kt + 1], rv[kt + 2], rv[kt + 3]};
                    hvx_sigmoid_n(sg);
                    for (int i = 0; i < 4; ++i) {
                        const HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(lv[kt + i], sg[i]);
                        lv[kt + i] = y;
                        if (use_nt) hvx_store_nt_aligned(dr + int64_t(kt + i) * 32, y, q_all);
                        else hmx2_store_row(dr + int64_t(kt + i) * 32, y);
                    }
                }
                for (; kt < n_k_tiles; ++kt) {
                    HVX_Vector sg[1] = {rv[kt]};
                    hvx_sigmoid_n(sg);
                    const HVX_Vector y = Q6_Vsf_vmpy_VsfVsf(lv[kt], sg[0]);
                    lv[kt] = y;
                    if (use_nt) hvx_store_nt_aligned(dr + int64_t(kt) * 32, y, q_all);
                    else hmx2_store_row(dr + int64_t(kt) * 32, y);
                }
            }
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            kq_quantize_act_quad_vtcm<false>(tile_row_base, vtcm_da + r0,
                lb0, lb0 + N, lb0 + 2 * N, lb0 + 3 * N, rg, 0, n_k_tiles);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_kq_act_cache = {g_hmx_acquire_gen, dst, M, N, false, kq_quick_sig_contig(dst, M, N), true};
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Fused 129 GB/s UDMA GDN output RMSNorm + SiLU/Sigmoid gate + direct VTCM W8A8 handoff to ssm_out:
// eliminates ssm_out's 8 MB DDR activation read and quantization across all 24 GDN layers!
template <int ValueDim>
__attribute__((noinline)) inline bool gdn_norm_gate_w8a8_handoff_impl(
    float *rows, const float *z, const float *weight,
    int64_t tokens, int64_t heads, float epsilon, bool sigmoid_gate) {
    if constexpr (ValueDim % 64 != 0) {
        (void)rows; (void)z; (void)weight; (void)tokens; (void)heads; (void)epsilon; (void)sigmoid_gate;
        return false;
    } else {
    const int64_t N = heads * ValueDim;
    if (tokens < 128 || (tokens % 64) != 0 || N <= 0 || (N % 64) != 0 || N > int64_t(KGROUP)) return false;
    const uint32_t n_row_tiles_64 = uint32_t(tokens / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(tokens * 4) + 2047u) & ~2047u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t slot_bytes = 2 * quad_aligned;  // x + z per buffer
    const uint32_t stage_per_part = 2 * slot_bytes;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;

    const bool use_bypass = (uint64_t(tokens) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(rows) | (N * 4)) & 127)
                        && (uint64_t(tokens) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    const uint32_t total_quads = n_row_tiles_64 * 16;
    constexpr int vectors = ValueDim / 32;

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + slot_bytes };
        udma_ring &ring = g_w8a8_udma_rings[part];
        udma_descriptor *pend[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
        auto issue = [&](uint32_t q, int b) {
            pend[b][0] = udma_push_contig_v81(ring, rows + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
            pend[b][1] = udma_push_contig_v81(ring, z + int64_t(q) * 4 * N, sbuf[b] + quad_aligned, quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        HVX_Vector w_v[vectors];
        for (int k = 0; k < vectors; ++k) w_v[k] = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
        const hvx_minimax_sig_v81 sig_v81;
        issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) issue(q + 1, nxt);
            udma_wait(pend[cur][0]);
            udma_wait(pend[cur][1]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *xb0 = reinterpret_cast<float *>(sbuf[cur]);
            float *zb0 = reinterpret_cast<float *>(sbuf[cur] + quad_aligned);
            for (int r = 0; r < 4; ++r) {
                HVX_Vector *xv_row = reinterpret_cast<HVX_Vector *>(xb0 + r * N);
                const HVX_Vector *zv_row = reinterpret_cast<const HVX_Vector *>(zb0 + r * N);
                float *dr = rows + (r0 + r) * N;
                for (int64_t h = 0; h < heads; ++h) {
                    const uint32_t kb = uint32_t(h) * vectors;
                    HVX_Vector xh[vectors];
                    HVX_Vector sq = Q6_V_vzero();
                    for (int k = 0; k < vectors; ++k) {
                        xh[k] = xv_row[kb + k];
                        sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(xh[k], xh[k]));
                    }
                    const HVX_Vector inv = hvx_f32(ftt::rsqrt(hmx_hsum_sf(Q6_Vsf_equals_Vqf32(sq)) / float(ValueDim) + epsilon));
                    for (int k = 0; k < vectors; k += 2) {
                        const HVX_Vector z0 = zv_row[kb + k], z1 = zv_row[kb + k + 1];
                        const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(sig_v81.eval(Q6_Vhf_vcvt_VsfVsf(z0, z1)));
                        const HVX_Vector g0 = sigmoid_gate ? Q6_V_lo_W(sw) : Q6_Vsf_vmpy_VsfVsf(z0, Q6_V_lo_W(sw));
                        const HVX_Vector g1 = sigmoid_gate ? Q6_V_hi_W(sw) : Q6_Vsf_vmpy_VsfVsf(z1, Q6_V_hi_W(sw));
                        const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[k], inv), w_v[k]), g0);
                        const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[k + 1], inv), w_v[k + 1]), g1);
                        xv_row[kb + k] = y0;
                        xv_row[kb + k + 1] = y1;
                        const int64_t off = int64_t(kb + k) * 32;
                        if (use_nt) {
                            hvx_store_nt_aligned(dr + off, y0, q_all);
                            hvx_store_nt_aligned(dr + off + 32, y1, q_all);
                        } else {
                            hmx2_store_row(dr + off, y0);
                            hmx2_store_row(dr + off + 32, y1);
                        }
                    }
                }
            }
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            kq_quantize_act_quad_vtcm<false>(tile_row_base, vtcm_da + r0,
                xb0, xb0 + N, xb0 + 2 * N, xb0 + 3 * N, rg, 0, n_k_tiles);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_kq_act_cache = {g_hmx_acquire_gen, rows, tokens, N, false, kq_quick_sig_contig(rows, tokens, N), true};
    g_act_handoff.valid = false;
    hmx_release();
    return true;
    }
}

// Fused 129 GB/s UDMA Q-norm + RoPE + inline q_norm_stats + per-head max|Q_rot| publish (g_q_max_board).
template <int HeadDim, int RotDim>
__attribute__((noinline)) inline bool qkv_rope_udma_q_impl(
    const float *src, const float *stats, const float *scale, const float *bias,
    const float *cos_tbl, const float *sin_tbl, float *dst,
    int64_t outer_rows, int64_t q_heads, int64_t cos_step, float eps,
    bool has_bias, bool inline_sq) {
    if constexpr (HeadDim % 64 != 0 || RotDim % 64 != 0 || RotDim > HeadDim) {
        (void)src; (void)stats; (void)scale; (void)bias; (void)cos_tbl; (void)sin_tbl; (void)dst;
        (void)outer_rows; (void)q_heads; (void)cos_step; (void)eps; (void)has_bias; (void)inline_sq;
        return false;
    } else {
    if (q_heads <= 0 || q_heads > 256 || (outer_rows % q_heads) != 0) return false;
    const int64_t tokens = outer_rows / q_heads;
    const uint64_t total_bytes = uint64_t(outer_rows) * uint64_t(HeadDim) * 4u;
    if (tokens < 64 || total_bytes < 1024u * 1024u) return false;
    const uint32_t tok_bytes = uint32_t(q_heads * HeadDim * 4);
    const uint32_t tok_aligned = (tok_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * tok_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (tok_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (HeadDim * 4)) & 127)
                        && (total_bytes > 2u * 1024u * 1024u);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    alignas(64) float part_qm[pool_parts][256];
    constexpr int NV = HeadDim / 32;
    constexpr int NR = RotDim / 32;
    constexpr int HALF = RotDim / 64;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t t_beg = tokens * part / parts;
        const int64_t t_end = tokens * (part + 1) / parts;
        for (int64_t h = 0; h < q_heads; ++h) part_qm[part][h] = 0.0f;
        if (t_beg >= t_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + tok_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](int64_t t, int b) {
            return udma_push_contig_v81(ring, src + t * q_heads * HeadDim, sbuf[b], tok_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
        HVX_Vector scale_v[NV], bias_v[NV];
        for (int i = 0; i < NV; ++i) {
            scale_v[i] = *reinterpret_cast<const HVX_UVector *>(scale + 32 * i);
            if (has_bias) bias_v[i] = *reinterpret_cast<const HVX_UVector *>(bias + 32 * i);
        }
        HVX_Vector vmx[64];
        const int64_t qh_reg = q_heads < 64 ? q_heads : 64;
        for (int64_t h = 0; h < qh_reg; ++h) vmx[h] = Q6_V_vzero();

        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(t_beg, 0);
        for (int64_t t = t_beg; t < t_end; ++t) {
            const int cur = int((t - t_beg) & 1), nxt = cur ^ 1;
            if (t + 1 < t_end) pend[nxt] = issue(t + 1, nxt);
            udma_wait(pend[cur]);
            HVX_Vector cs_v[NR], sn_v[NR];
            const float *cs = cos_tbl + t * cos_step;
            const float *sn = sin_tbl + t * cos_step;
            for (int i = 0; i < NR; ++i) {
                cs_v[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                sn_v[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
            }
            const HVX_Vector *tok_src = reinterpret_cast<const HVX_Vector *>(sbuf[cur]);
            float *tok_dst = dst + t * q_heads * HeadDim;
            for (int64_t h = 0; h < q_heads; ++h) {
                const HVX_Vector *xh = tok_src + h * NV;
                float sq_sum;
                if (inline_sq) {
                    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                    for (int i = 0; i < NV; i += 2) {
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xh[i], xh[i]));
                        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(xh[i + 1], xh[i + 1]));
                    }
                    sq_sum = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                } else {
                    sq_sum = stats[t * q_heads + h];
                }
                const HVX_Vector inv = hvx_f32(ftt::rsqrt(ftt::max(sq_sum / float(HeadDim), 0.0f) + eps));
                HVX_Vector n[NV];
                for (int i = 0; i < NV; ++i) {
                    const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[i], inv), scale_v[i]);
                    n[i] = has_bias ? Q6_Vsf_vadd_VsfVsf(sc, bias_v[i]) : sc;
                }
                float *hdst = tok_dst + h * HeadDim;
                HVX_Vector hm = (h < qh_reg) ? vmx[h] : Q6_V_vzero();
                for (int i = 0; i < NV; ++i) {
                    HVX_Vector r = n[i];
                    if (i < NR) {
                        const HVX_Vector rot = (i < HALF) ? Q6_V_vxor_VV(n[i + HALF], sign_mask) : n[i - HALF];
                        r = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i], cs_v[i]), Q6_Vsf_vmpy_VsfVsf(rot, sn_v[i]));
                    }
                    hm = Q6_Vsf_vmax_VsfVsf(hm, Q6_V_vand_VV(r, abs_mask));
                    if (use_nt) hvx_store_nt_aligned(hdst + 32 * i, r, q_all);
                    else hmx2_store_row(hdst + 32 * i, r);
                }
                if (h < qh_reg) vmx[h] = hm;
                else {
                    hm = vmax_reduce_sf(hm);
                    int32_t bits = Q6_R_vextract_VR(hm, 0);
                    float f; memcpy(&f, &bits, 4);
                    if (f > part_qm[part][h]) part_qm[part][h] = f;
                }
            }
        }
        for (int64_t h = 0; h < qh_reg; ++h) {
            HVX_Vector hm = vmax_reduce_sf(vmx[h]);
            int32_t bits = Q6_R_vextract_VR(hm, 0);
            float f; memcpy(&f, &bits, 4);
            part_qm[part][h] = f;
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_q_max_board.q_ptr = dst;
    g_q_max_board.tokens = tokens;
    g_q_max_board.q_heads = q_heads;
    g_q_max_board.head_dim = HeadDim;
    for (int64_t h = 0; h < q_heads; ++h) {
        float m = 0.0f;
        for (unsigned p = 0; p < pool_parts; ++p) if (part_qm[p][h] > m) m = part_qm[p][h];
        g_q_max_board.head_max[h] = m;
    }
    g_q_max_board.sig = q_max_quick_sig(dst, outer_rows * HeadDim);
    g_q_max_board.valid = true;
    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
    }
}

// Fused 129 GB/s UDMA K-norm + RoPE + inline k_norm_stats + NT FP16 Head-Major KV cache write.
template <int HeadDim, int RotDim>
__attribute__((noinline)) inline bool qkv_rope_udma_k_impl(
    const float *src, const float *stats, const float *scale, const float *bias,
    const float *cos_tbl, const float *sin_tbl, _Float16 *kv_cache,
    const int *block_table, int64_t seq_pos, int64_t layer_id, int64_t num_layers,
    int64_t num_kv_heads, int64_t block_size,
    int64_t outer_rows, int64_t cos_step, float eps,
    bool has_bias, bool inline_sq, bool need_flush) {
    static_assert(HeadDim % 64 == 0 && RotDim % 64 == 0 && RotDim <= HeadDim);
    if (num_kv_heads <= 0 || (outer_rows % num_kv_heads) != 0) return false;
    const int64_t tokens = outer_rows / num_kv_heads;
    const uint64_t total_bytes = uint64_t(outer_rows) * uint64_t(HeadDim) * 4u;
    if (tokens < 64 || total_bytes < 512u * 1024u) return false;
    const uint32_t tok_bytes = uint32_t(num_kv_heads * HeadDim * 4);
    const uint32_t tok_aligned = (tok_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * tok_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (tok_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    if (need_flush)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(kv_cache) | (HeadDim * 2)) & 127);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    constexpr int NV = HeadDim / 32;
    constexpr int NR = RotDim / 32;
    constexpr int HALF = RotDim / 64;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t t_beg = tokens * part / parts;
        const int64_t t_end = tokens * (part + 1) / parts;
        if (t_beg >= t_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + tok_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](int64_t t, int b) {
            return udma_push_contig_v81(ring, src + t * num_kv_heads * HeadDim, sbuf[b], tok_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        HVX_Vector scale_v[NV], bias_v[NV];
        for (int i = 0; i < NV; ++i) {
            scale_v[i] = *reinterpret_cast<const HVX_UVector *>(scale + 32 * i);
            if (has_bias) bias_v[i] = *reinterpret_cast<const HVX_UVector *>(bias + 32 * i);
        }
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(t_beg, 0);
        for (int64_t t = t_beg; t < t_end; ++t) {
            const int cur = int((t - t_beg) & 1), nxt = cur ^ 1;
            if (t + 1 < t_end) pend[nxt] = issue(t + 1, nxt);
            udma_wait(pend[cur]);
            HVX_Vector cs_v[NR], sn_v[NR];
            const float *cs = cos_tbl + t * cos_step;
            const float *sn = sin_tbl + t * cos_step;
            for (int i = 0; i < NR; ++i) {
                cs_v[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                sn_v[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
            }
            const int64_t pos = seq_pos + t;
            const int64_t phys_blk = static_cast<int64_t>(block_table[pos / block_size]);
            const int64_t blk_off = pos % block_size;
            const int64_t k_blk_base = (phys_blk * num_layers + layer_id) * 2 * num_kv_heads;
            const HVX_Vector *tok_src = reinterpret_cast<const HVX_Vector *>(sbuf[cur]);
            for (int64_t h = 0; h < num_kv_heads; ++h) {
                const HVX_Vector *xh = tok_src + h * NV;
                float sq_sum;
                if (inline_sq) {
                    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                    for (int i = 0; i < NV; i += 2) {
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xh[i], xh[i]));
                        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(xh[i + 1], xh[i + 1]));
                    }
                    sq_sum = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                } else {
                    sq_sum = stats[t * num_kv_heads + h];
                }
                const HVX_Vector inv = hvx_f32(ftt::rsqrt(ftt::max(sq_sum / float(HeadDim), 0.0f) + eps));
                HVX_Vector n[NV];
                for (int i = 0; i < NV; ++i) {
                    const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[i], inv), scale_v[i]);
                    n[i] = has_bias ? Q6_Vsf_vadd_VsfVsf(sc, bias_v[i]) : sc;
                }
                _Float16 *dst = kv_cache + ((k_blk_base + h) * block_size + blk_off) * HeadDim;
                for (int i = 0; i < NV; i += 2) {
                    HVX_Vector r0 = n[i], r1 = n[i + 1];
                    if (i < NR) {
                        const HVX_Vector rot0 = (i < HALF) ? Q6_V_vxor_VV(n[i + HALF], sign_mask) : n[i - HALF];
                        r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i], cs_v[i]), Q6_Vsf_vmpy_VsfVsf(rot0, sn_v[i]));
                    }
                    if (i + 1 < NR) {
                        const HVX_Vector rot1 = (i + 1 < HALF) ? Q6_V_vxor_VV(n[i + 1 + HALF], sign_mask) : n[i + 1 - HALF];
                        r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i + 1], cs_v[i + 1]), Q6_Vsf_vmpy_VsfVsf(rot1, sn_v[i + 1]));
                    }
                    const HVX_VectorPair split = Q6_W_vdeal_VVR(r1, r0, -4);
                    const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
                    if (use_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(dst + 32 * i), hf, q_all);
                    else *reinterpret_cast<HVX_UVector *>(dst + 32 * i) = hf;
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Fused 129 GB/s UDMA V-copy -> NT FP16 Head-Major KV cache write.
template <int HeadDim>
__attribute__((noinline)) inline bool qkv_rope_udma_v_impl(
    const float *src, _Float16 *kv_cache, const int *block_table,
    int64_t seq_pos, int64_t layer_id, int64_t num_layers,
    int64_t num_kv_heads, int64_t block_size, int64_t tokens, bool need_flush) {
    static_assert(HeadDim % 64 == 0);
    const uint64_t total_bytes = uint64_t(tokens) * uint64_t(num_kv_heads) * uint64_t(HeadDim) * 4u;
    if (tokens < 64 || total_bytes < 512u * 1024u) return false;
    const uint32_t tok_bytes = uint32_t(num_kv_heads * HeadDim * 4);
    const uint32_t tok_aligned = (tok_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * tok_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (tok_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    if (need_flush)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(kv_cache) | (HeadDim * 2)) & 127);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    constexpr int NV = HeadDim / 32;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t t_beg = tokens * part / parts;
        const int64_t t_end = tokens * (part + 1) / parts;
        if (t_beg >= t_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + tok_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](int64_t t, int b) {
            return udma_push_contig_v81(ring, src + t * num_kv_heads * HeadDim, sbuf[b], tok_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(t_beg, 0);
        for (int64_t t = t_beg; t < t_end; ++t) {
            const int cur = int((t - t_beg) & 1), nxt = cur ^ 1;
            if (t + 1 < t_end) pend[nxt] = issue(t + 1, nxt);
            udma_wait(pend[cur]);
            const int64_t pos = seq_pos + t;
            const int64_t phys_blk = static_cast<int64_t>(block_table[pos / block_size]);
            const int64_t blk_off = pos % block_size;
            const int64_t v_blk_base = ((phys_blk * num_layers + layer_id) * 2 + 1) * num_kv_heads;
            const HVX_Vector *tok_src = reinterpret_cast<const HVX_Vector *>(sbuf[cur]);
            for (int64_t h = 0; h < num_kv_heads; ++h) {
                const HVX_Vector *xh = tok_src + h * NV;
                _Float16 *dst = kv_cache + ((v_blk_base + h) * block_size + blk_off) * HeadDim;
                for (int i = 0; i < NV; i += 2) {
                    const HVX_VectorPair split = Q6_W_vdeal_VVR(xh[i + 1], xh[i], -4);
                    const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
                    if (use_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(dst + 32 * i), hf, q_all);
                    else *reinterpret_cast<HVX_UVector *>(dst + 32 * i) = hf;
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

}  // namespace hmx_w8a8

#endif

}  // namespace hexagon
}  // namespace ftt
