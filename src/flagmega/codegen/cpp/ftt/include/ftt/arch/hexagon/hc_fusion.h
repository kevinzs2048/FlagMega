/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Runtime-board HVX kernel fusions for Hyper-Connections (HC=4) subgraphs on Hexagon:
//   1. broadcast_to(tile) + elementwise/mul            -> single-pass L1-tile mul (saves 8 MB/call)
//   2. sigmoid(up) + mul(norm, gate) + reduce_sum + scale -> single-pass fused mix (saves 18 MB/call)
//   3. broadcast_to(inj) + broadcast_to(blk) + mul + add  -> single-pass fused inject+add (+ optional RMS row_stats) (saves 24 MB/call)
// Every fusion verifies exact pointer & size agreement at runtime and falls back cleanly if anything disagrees.

#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#include <ftt/arch/hexagon/hmx_w8a8.h>
#endif
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace ftt {
namespace hexagon {

inline udma_descriptor *hc_udma_push(udma_ring &ring, const void *src, void *dst, unsigned bytes, bool bypass) {
    return bypass ? udma_push(ring, src, dst, bytes) : udma_push_l2(ring, src, dst, bytes);
}

inline bool hc_overlap(const void *a, size_t na, const void *b, size_t nb) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    return a0 < b0 + nb && b0 < a0 + na;
}

// ---- Fusion 1 (+ optional Fusion 4: norm_stats + norm_apply + tile_mul) ----
struct hc_norm_stats_board {
    const float *src;
    const float *stats_dst;
    int64_t rows;
    int64_t cols;
};
struct hc_norm_apply_board {
    const float *src;
    const float *scale;
    const float *bias;
    const float *stats;
    const float *normed;
    int64_t rows;
    int64_t cols;
    float eps;
    bool need_stats;
};
inline hc_norm_stats_board g_hc_norm_stats = {};
inline hc_norm_apply_board g_hc_norm_apply = {};

struct hc_bcast_mul_board {
    const float *dst;
    const float *src;
    int64_t width;
    int64_t total;
};
inline hc_bcast_mul_board g_hc_bcast_mul = {};

inline bool hc_try_tile_mul(const float *lhs, const float *rhs, float *res, int64_t total) {
    if (!g_hc_bcast_mul.dst || g_hc_bcast_mul.total != total) return false;
    const float *in = nullptr;
    if (g_hc_bcast_mul.dst == rhs) in = lhs;
    else if (g_hc_bcast_mul.dst == lhs) in = rhs;
    else return false;
    const float *const tile = g_hc_bcast_mul.src;
    const int64_t W = g_hc_bcast_mul.width;
    g_hc_bcast_mul.dst = nullptr;
    if (W <= 0 || (W % 32) != 0 || (total % W) != 0) return false;

    // Fusion 4: (optional norm_stats) + norm_apply + broadcast_to(tile) + mul in a single L1-hot pass!
    if (g_hc_norm_apply.normed == in
        && g_hc_norm_apply.rows * g_hc_norm_apply.cols == total
        && g_hc_norm_apply.cols > 0
        && (g_hc_norm_apply.cols % 32) == 0
        && (W % g_hc_norm_apply.cols) == 0) {
        const float *const src = g_hc_norm_apply.src;
        const float *const sc = g_hc_norm_apply.scale;
        const float *const bi = g_hc_norm_apply.bias;
        const float *const stats = g_hc_norm_apply.stats;
        const int64_t rows = g_hc_norm_apply.rows;
        const int64_t cols = g_hc_norm_apply.cols;
        const float eps = g_hc_norm_apply.eps;
        const bool need_stats = g_hc_norm_apply.need_stats;
        g_hc_norm_apply.normed = nullptr;
        const int64_t nv = cols / 32;
        const float inv_n = 1.0f / static_cast<float>(cols);
        const uint64_t row_bytes = uint64_t(cols) * sizeof(float);
        const int64_t tiles_per_W = W / cols;
        const bool batch_w = (tiles_per_W > 1) && ((rows % tiles_per_W) == 0)
            && (uint64_t(W) * sizeof(float) <= 0xffffu);
        const int64_t grp_rows = batch_w ? tiles_per_W : 1;
        const int64_t n_grps = rows / grp_rows;
        const uint64_t grp_bytes = uint64_t(grp_rows) * row_bytes;
        const uint64_t const_bytes = (2ull * row_bytes + uint64_t(W) * sizeof(float) + 127ull) & ~127ull;
        constexpr unsigned nbuf = 3;
        const bool can_udma = (rows >= 64) && (grp_bytes <= 0xffffu)
            && (res == src || !hc_overlap(res, size_t(total) * 4u, src, size_t(total) * 4u))
            && (const_bytes + uint64_t(pool_parts) * nbuf * grp_bytes <= q8_0_vtcm_bytes);
        unsigned char *const vtcm = can_udma ? q8_0_vtcm() : nullptr;
        if (vtcm) {
            // Stage sc, bi, tile once into VTCM (48 KB), then 3-buffer in-place UDMA ring
            // batched across full W (e.g. 4 rows = 32 KB per descriptor on HC=4 for 4x larger DDR bursts)!
            const uint64_t tot_bytes = uint64_t(total) * sizeof(float);
            bool use_bypass = false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            if (tot_bytes >= 2u * 1024u * 1024u) {
                hmx_w8a8::ddr_bypass_flush_if_needed(src, tot_bytes);
                if (res != src) hmx_w8a8::ddr_bypass_prepare_dst(res, tot_bytes);
                use_bypass = true;
            }
#endif
            float *const sc_v = reinterpret_cast<float *>(vtcm);
            float *const bi_v = reinterpret_cast<float *>(vtcm + row_bytes);
            float *const tile_v = reinterpret_cast<float *>(vtcm + 2ull * row_bytes);
            memcpy(sc_v, sc, size_t(row_bytes));
            memcpy(bi_v, bi, size_t(row_bytes));
            memcpy(tile_v, tile, size_t(W) * sizeof(float));
            unsigned char *const ring_base = vtcm + const_bytes;
            auto udma_fn = [&](unsigned part, unsigned parts) {
                const int64_t g0 = n_grps * part / parts, g1 = n_grps * (part + 1) / parts;
                if (g0 >= g1) return;
                unsigned char *const area = ring_base + uint64_t(part) * nbuf * grp_bytes;
                float *const buf[nbuf] = {
                    reinterpret_cast<float *>(area + 0 * grp_bytes),
                    reinterpret_cast<float *>(area + 1 * grp_bytes),
                    reinterpret_cast<float *>(area + 2 * grp_bytes),
                };
                udma_ring &ring = g_udma_rings[part];
                udma_descriptor *in_dma[nbuf] = {nullptr, nullptr, nullptr};
                udma_descriptor *out_dma[nbuf] = {nullptr, nullptr, nullptr};
                in_dma[0] = hc_udma_push(ring, src + g0 * grp_rows * cols, buf[0], unsigned(grp_bytes), use_bypass);
                const HVX_Vector *const __restrict wvv = reinterpret_cast<const HVX_Vector *>(sc_v);
                const HVX_Vector *const __restrict bvv = reinterpret_cast<const HVX_Vector *>(bi_v);
                unsigned b = 0;
                for (int64_t g = g0; g < g1; ++g, b = (b + 1 == nbuf ? 0u : b + 1u)) {
                    const unsigned b_next = (b + 1 == nbuf ? 0u : b + 1u);
                    if (g + 1 < g1) {
                        if (out_dma[b_next]) { udma_wait(out_dma[b_next]); out_dma[b_next] = nullptr; }
                        in_dma[b_next] = hc_udma_push(ring, src + (g + 1) * grp_rows * cols, buf[b_next], unsigned(grp_bytes), use_bypass);
                    }
                    udma_wait(in_dma[b]);
                    in_dma[b] = nullptr;
                    for (int64_t gr = 0; gr < grp_rows; ++gr) {
                        const int64_t r = g * grp_rows + gr;
                        HVX_Vector *const __restrict xv = reinterpret_cast<HVX_Vector *>(buf[b] + gr * cols);
                        float sq;
                        if (need_stats) {
                            HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                            int64_t v = 0;
                            for (; v + 2 <= nv; v += 2) {
                                const HVX_Vector a0 = xv[v + 0], a1 = xv[v + 1];
                                sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
                                sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(a1, a1));
                            }
                            if (v < nv) sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xv[v], xv[v]));
                            sq = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                        } else {
                            sq = stats[r];
                        }
                        float var = sq * inv_n;
                        if (var < 0.0f) var = 0.0f;
                        const HVX_Vector vinv = hvx_f32(1.0f / sqrtf(var + eps));
                        const HVX_Vector *const __restrict tvv = reinterpret_cast<const HVX_Vector *>(tile_v + (r % tiles_per_W) * cols);
                        for (int64_t v = 0; v < nv; ++v) {
                            const HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv[v], vinv)), wvv[v]), bvv[v]));
                            xv[v] = Q6_Vsf_vmpy_VsfVsf(yn, tvv[v]);
                        }
                    }
                    out_dma[b] = hc_udma_push(ring, buf[b], res + g * grp_rows * cols, unsigned(grp_bytes), use_bypass);
                }
                for (unsigned i = 0; i < nbuf; ++i)
                    if (out_dma[i]) udma_wait(out_dma[i]);
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(udma_fn) *>(o))(p, ps); }, &udma_fn);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            if (use_bypass) hmx_w8a8::ddr_bypass_mark_clean(res, tot_bytes);
            else hmx_w8a8::ddr_bypass_drop_overlap(res, tot_bytes);
#endif
            return true;
        }
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        hmx_w8a8::ddr_bypass_ensure_hvx_readable(src, uint64_t(total) * sizeof(float));
#endif
        parallel_for(rows, [&](int64_t r0, int64_t r1) {
            const uint64_t row_bytes = uint64_t(cols) * 4ull;
            auto fetch = [&](int64_t r) {
                if (r < r1 && row_bytes <= 0xffffull)
                    Q6_l2fetch_AP(const_cast<float *>(src + r * cols), (row_bytes << 32) | (row_bytes << 16) | 1ull);
            };
            fetch(r0);
            fetch(r0 + 1);
            for (int64_t r = r0; r < r1; ++r) {
                fetch(r + 2);
                const float *const xp = src + r * cols;
                float sq;
                if (need_stats) {
                    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                    int64_t v = 0;
                    for (; v + 2 <= nv; v += 2) {
                        const HVX_Vector a0 = *reinterpret_cast<const HVX_UVector *>(xp + 32 * (v + 0));
                        const HVX_Vector a1 = *reinterpret_cast<const HVX_UVector *>(xp + 32 * (v + 1));
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
                        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(a1, a1));
                    }
                    if (v < nv) {
                        const HVX_Vector a0 = *reinterpret_cast<const HVX_UVector *>(xp + 32 * v);
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
                    }
                    sq = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                } else {
                    sq = stats[r];
                }
                float var = sq * inv_n;
                if (var < 0.0f) var = 0.0f;
                const HVX_Vector vinv = hvx_f32(1.0f / sqrtf(var + eps));
                const float *const tp = tile + ((r * cols) % W);
                float *const op = res + r * cols;
                int64_t v = 0;
                for (; v + 4 <= nv; v += 4) {
                    for (int j = 0; j < 4; ++j) {
                        const int64_t off = 32 * (v + j);
                        const HVX_Vector xv = *reinterpret_cast<const HVX_UVector *>(xp + off);
                        const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(sc + off);
                        const HVX_Vector bv = *reinterpret_cast<const HVX_UVector *>(bi + off);
                        const HVX_Vector tv = *reinterpret_cast<const HVX_UVector *>(tp + off);
                        const HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, vinv)), wv), bv));
                        *reinterpret_cast<HVX_UVector *>(op + off) = Q6_Vsf_vmpy_VsfVsf(yn, tv);
                    }
                }
                for (; v < nv; ++v) {
                    const int64_t off = 32 * v;
                    const HVX_Vector xv = *reinterpret_cast<const HVX_UVector *>(xp + off);
                    const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(sc + off);
                    const HVX_Vector bv = *reinterpret_cast<const HVX_UVector *>(bi + off);
                    const HVX_Vector tv = *reinterpret_cast<const HVX_UVector *>(tp + off);
                    const HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, vinv)), wv), bv));
                    *reinterpret_cast<HVX_UVector *>(op + off) = Q6_Vsf_vmpy_VsfVsf(yn, tv);
                }
            }
        });
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        hmx_w8a8::ddr_bypass_drop_overlap(res, uint64_t(total) * sizeof(float));
#endif
        return true;
    }

#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    hmx_w8a8::ddr_bypass_ensure_hvx_readable(in, uint64_t(total) * sizeof(float));
#endif
    const int64_t T = total / W;
    const int64_t nv = W / 32;
    parallel_for(T, [&](int64_t t0, int64_t t1) {
        const uint64_t row_bytes = uint64_t(W) * 4ull;
        auto fetch = [&](int64_t t) {
            if (t < t1 && row_bytes <= 0xffffull)
                Q6_l2fetch_AP(const_cast<float *>(in + t * W), (row_bytes << 32) | (row_bytes << 16) | 1ull);
        };
        fetch(t0);
        fetch(t0 + 1);
        for (int64_t t = t0; t < t1; ++t) {
            fetch(t + 2);
            const float *const ip = in + t * W;
            float *const op = res + t * W;
            for (int64_t v = 0; v < nv; ++v) {
                const HVX_Vector a = *reinterpret_cast<const HVX_UVector *>(ip + 32 * v);
                const HVX_Vector b = *reinterpret_cast<const HVX_UVector *>(tile + 32 * v);
                *reinterpret_cast<HVX_UVector *>(op + 32 * v) = Q6_Vsf_vmpy_VsfVsf(a, b);
            }
        }
    });
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    hmx_w8a8::ddr_bypass_drop_overlap(res, uint64_t(total) * sizeof(float));
#endif
    return true;
}

// ---- Fusion 2: sigmoid(up) -> mul(norm, gate) -> reduce_sum -> scale ----
struct hc_mix_board {
    const float *up;
    float *gate;
    const float *norm;
    const float *weighted;
    const float *mixed;
    int64_t n_full;
    int64_t T, K, D;
    int stage;  // 0=empty, 1=after sig, 2=after mul, 3=after reduce
};
inline hc_mix_board g_hc_mix = {};

inline bool hc_try_mix_scale(const float *lhs, float *res, float scale, int64_t total) {
    if (g_hc_mix.stage != 3 || g_hc_mix.mixed != lhs || g_hc_mix.T * g_hc_mix.D != total) return false;
    const float *const up = g_hc_mix.up;
    const float *const norm = g_hc_mix.norm;
    float *const scratch = g_hc_mix.gate;
    const int64_t T = g_hc_mix.T, K = g_hc_mix.K, D = g_hc_mix.D;
    g_hc_mix.stage = 0;
    if (D <= 0 || (D % 32) != 0 || K < 1) return false;
    const size_t full_bytes = size_t(T * K * D) * sizeof(float);
    const size_t out_bytes = size_t(T * D) * sizeof(float);
    bool up_fp16 = false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    up_fp16 = hmx_w8a8::fp16_buf_consume(up, T, K * D);
#endif
    const size_t up_bytes = up_fp16 ? (full_bytes >> 1) : full_bytes;
    const bool need_tmp = hc_overlap(res, out_bytes, up, up_bytes) || hc_overlap(res, out_bytes, norm, full_bytes);
    float *const dst = need_tmp ? scratch : res;
    const int64_t nv = D / 32;
    {
        const uint64_t kd_bytes = uint64_t(K * D) * sizeof(float);
        const uint64_t up_kd_bytes = up_fp16 ? (kd_bytes >> 1) : kd_bytes;
        const uint64_t d_bytes = uint64_t(D) * sizeof(float);
        constexpr unsigned nbuf = 2;
        const uint64_t slot_bytes = up_kd_bytes + kd_bytes + d_bytes;
        const uint64_t ring_bytes = (uint64_t(pool_parts) * nbuf * slot_bytes + 127ull) & ~127ull;
        constexpr uint64_t sig_tbl_bytes = 65536ull * 4ull;
        const uint64_t sig_gbuf_bytes = (uint64_t(pool_parts) * 4ull * 128ull + 127ull) & ~127ull;
        const uint64_t lut_extra = up_fp16 ? (sig_tbl_bytes + sig_gbuf_bytes) : 0ull;
        if (T >= 32 && kd_bytes <= 0xffffu && d_bytes <= 0xffffu && ring_bytes <= q8_0_vtcm_bytes) {
            unsigned char *vtcm = nullptr;
            bool out_in_vtcm = false;
            bool use_sig_lut = false;
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            {
                unsigned char *hvtcm = hmx_vtcm_if_held();
                if (hvtcm) {
                    const uint64_t need_all = ring_bytes + lut_extra + (need_tmp ? out_bytes : 0ull);
                    if (need_all <= hmx_vtcm_bytes) {
                        vtcm = hvtcm;
                        out_in_vtcm = need_tmp;
                        use_sig_lut = up_fp16;
                    } else if (need_tmp && ring_bytes + out_bytes <= hmx_vtcm_bytes) {
                        vtcm = hvtcm;
                        out_in_vtcm = true;
                    }
                }
            }
#endif
            if (!vtcm) {
                vtcm = q8_0_vtcm();
                if (vtcm && up_fp16 && ring_bytes + lut_extra <= q8_0_vtcm_bytes) use_sig_lut = true;
            }
            if (vtcm) {
                bool use_bypass_in = false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                if (full_bytes >= 2u * 1024u * 1024u) {
                    hmx_w8a8::ddr_bypass_flush_if_needed2(up, up_bytes, norm, full_bytes);
                    use_bypass_in = true;
                }
#endif
                uint64_t cur_off = ring_bytes;
                unsigned char *sig_tbl_vtcm = nullptr;
                unsigned char *sig_gbuf_vtcm = nullptr;
                if (use_sig_lut) {
                    alignas(128) static float s_hc_fp16_sig[65536];
                    static int s_hc_fp16_sig_ready = 0;
                    if (!s_hc_fp16_sig_ready) {
                        parallel_for(65536 / 64, [](int64_t begin, int64_t end) {
                            alignas(128) int16_t lanes_b[64];
                            for (int i = 0; i < 64; ++i) lanes_b[i] = int16_t(i);
                            const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b);
                            for (int64_t g = begin; g < end; ++g) {
                                const HVX_Vector h = Q6_Vh_vadd_VhVh(lanes, Q6_Vh_vsplat_R(int32_t(64 * g)));
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h);
                                HVX_Vector v[4] = {Q6_V_lo_W(w), Q6_V_hi_W(w), Q6_V_lo_W(w), Q6_V_hi_W(w)};
                                hvx_sigmoid_n(v);
                                const HVX_VectorPair back = Q6_W_vshuff_VVR(v[1], v[0], -4);
                                reinterpret_cast<HVX_Vector *>(s_hc_fp16_sig + 64 * g)[0] = Q6_V_lo_W(back);
                                reinterpret_cast<HVX_Vector *>(s_hc_fp16_sig + 64 * g)[1] = Q6_V_hi_W(back);
                            }
                        });
                        s_hc_fp16_sig_ready = 1;
                    }
                    sig_tbl_vtcm = vtcm + cur_off;
                    cur_off += sig_tbl_bytes;
                    sig_gbuf_vtcm = vtcm + cur_off;
                    cur_off += sig_gbuf_bytes;
                    HVX_Vector *const tbl_dst = reinterpret_cast<HVX_Vector *>(sig_tbl_vtcm);
                    auto cp_lut = [&](unsigned part, unsigned parts) {
                        const uint32_t n_v = uint32_t(sig_tbl_bytes / 128ull);
                        const uint32_t v0 = n_v * part / parts, v1 = n_v * (part + 1u) / parts;
                        const HVX_Vector *const tbl_src = reinterpret_cast<const HVX_Vector *>(s_hc_fp16_sig);
                        for (uint32_t vi = v0; vi < v1; ++vi) tbl_dst[vi] = tbl_src[vi];
                    };
                    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(cp_lut) *>(o))(p, ps); }, &cp_lut);
                }
                float *const out_vtcm = out_in_vtcm ? reinterpret_cast<float *>(vtcm + cur_off) : nullptr;
                const uint8_t *const up_u8 = reinterpret_cast<const uint8_t *>(up);
                auto udma_fn = [&](unsigned part, unsigned parts) {
                    const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                    if (t0 >= t1) return;
                    unsigned char *const area = vtcm + uint64_t(part) * nbuf * slot_bytes;
                    uint8_t *const ubuf[nbuf] = {
                        area + 0 * slot_bytes,
                        area + 1 * slot_bytes,
                    };
                    float *const nbuf_p[nbuf] = {
                        reinterpret_cast<float *>(area + 0 * slot_bytes + up_kd_bytes),
                        reinterpret_cast<float *>(area + 1 * slot_bytes + up_kd_bytes),
                    };
                    float *const obuf[nbuf] = {
                        reinterpret_cast<float *>(area + 0 * slot_bytes + up_kd_bytes + kd_bytes),
                        reinterpret_cast<float *>(area + 1 * slot_bytes + up_kd_bytes + kd_bytes),
                    };
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *in_u[nbuf] = {nullptr, nullptr};
                    udma_descriptor *in_n[nbuf] = {nullptr, nullptr};
                    udma_descriptor *out_d[nbuf] = {nullptr, nullptr};
                    in_u[0] = hc_udma_push(ring, up_u8 + size_t(t0) * up_kd_bytes, ubuf[0], unsigned(up_kd_bytes), use_bypass_in);
                    in_n[0] = hc_udma_push(ring, norm + t0 * K * D, nbuf_p[0], unsigned(kd_bytes), use_bypass_in);
                    const HVX_Vector vsc = hvx_f32(scale);
                    const HVX_Vector mask16 = Q6_V_vsplat_R(0x0000ffff);
                    HVX_Vector *const gbuf = use_sig_lut ? (reinterpret_cast<HVX_Vector *>(sig_gbuf_vtcm) + part * 4u) : nullptr;
                    const uint32_t sig_base = use_sig_lut ? static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sig_tbl_vtcm)) : 0u;
                    unsigned b = 0;
                    for (int64_t t = t0; t < t1; ++t, b ^= 1u) {
                        const unsigned bn = b ^ 1u;
                        if (t + 1 < t1) {
                            in_u[bn] = hc_udma_push(ring, up_u8 + size_t(t + 1) * up_kd_bytes, ubuf[bn], unsigned(up_kd_bytes), use_bypass_in);
                            in_n[bn] = hc_udma_push(ring, norm + (t + 1) * K * D, nbuf_p[bn], unsigned(kd_bytes), use_bypass_in);
                        }
                        udma_wait(in_u[b]);
                        udma_wait(in_n[b]);
                        if (!out_in_vtcm && out_d[b]) { udma_wait(out_d[b]); out_d[b] = nullptr; }
                        const HVX_Vector *const __restrict nt = reinterpret_cast<const HVX_Vector *>(nbuf_p[b]);
                        HVX_Vector *const __restrict ot = reinterpret_cast<HVX_Vector *>(out_in_vtcm ? (out_vtcm + t * D) : obuf[b]);
                        if (use_sig_lut) {
                            const HVX_Vector *const __restrict ut_h = reinterpret_cast<const HVX_Vector *>(ubuf[b]);
                            const int64_t nv_h = nv >> 1;
                            for (int64_t vh = 0; vh < nv_h; ++vh) {
                                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
                                auto launch_g = [&](int64_t kk, unsigned sl) __attribute__((always_inline)) {
                                    const HVX_Vector uh = ut_h[kk * nv_h + vh];
                                    const HVX_Vector idx0 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(uh, mask16), 2);
                                    const HVX_Vector idx1 = Q6_Vw_vasl_VwR(Q6_Vuw_vlsr_VuwR(uh, 16), 2);
                                    Q6_vgather_ARMVw(gbuf + sl * 2u + 0u, sig_base, uint32_t(sig_tbl_bytes - 1ull), idx0);
                                    Q6_vgather_ARMVw(gbuf + sl * 2u + 1u, sig_base, uint32_t(sig_tbl_bytes - 1ull), idx1);
                                };
                                launch_g(0, 0);
                                unsigned sl = 0;
                                for (int64_t k = 0; k < K; ++k, sl ^= 1u) {
                                    if (k + 1 < K) launch_g(k + 1, sl ^ 1u);
                                    const HVX_VectorPair sg = Q6_W_vshuff_VVR(gbuf[sl * 2u + 1u], gbuf[sl * 2u + 0u], -4);
                                    const HVX_Vector *const __restrict nk = nt + k * nv + vh * 2;
                                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(nk[0], Q6_V_lo_W(sg)));
                                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vmpy_VsfVsf(nk[1], Q6_V_hi_W(sg)));
                                }
                                ot[vh * 2 + 0] = Q6_Vsf_vmpy_VsfVsf(acc0, vsc);
                                ot[vh * 2 + 1] = Q6_Vsf_vmpy_VsfVsf(acc1, vsc);
                            }
                        } else if (up_fp16) {
                            const HVX_Vector *const __restrict ut_h = reinterpret_cast<const HVX_Vector *>(ubuf[b]);
                            const int64_t nv_h = nv >> 1;
                            int64_t vh = 0;
                            for (; vh + 2 <= nv_h; vh += 2) {
                                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
                                for (int64_t k = 0; k < K; ++k) {
                                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(ut_h[k * nv_h + vh + 0]);
                                    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(ut_h[k * nv_h + vh + 1]);
                                    const HVX_VectorPair u0 = Q6_W_vshuff_VVR(Q6_V_hi_W(w0), Q6_V_lo_W(w0), -4);
                                    const HVX_VectorPair u1 = Q6_W_vshuff_VVR(Q6_V_hi_W(w1), Q6_V_lo_W(w1), -4);
                                    HVX_Vector sv[4] = {Q6_V_lo_W(u0), Q6_V_hi_W(u0), Q6_V_lo_W(u1), Q6_V_hi_W(u1)};
                                    hvx_sigmoid_n(sv);
                                    const HVX_Vector *const __restrict nk = nt + k * nv + vh * 2;
                                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(nk[0], sv[0]));
                                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vmpy_VsfVsf(nk[1], sv[1]));
                                    acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vmpy_VsfVsf(nk[2], sv[2]));
                                    acc3 = Q6_Vsf_vadd_VsfVsf(acc3, Q6_Vsf_vmpy_VsfVsf(nk[3], sv[3]));
                                }
                                ot[vh * 2 + 0] = Q6_Vsf_vmpy_VsfVsf(acc0, vsc);
                                ot[vh * 2 + 1] = Q6_Vsf_vmpy_VsfVsf(acc1, vsc);
                                ot[vh * 2 + 2] = Q6_Vsf_vmpy_VsfVsf(acc2, vsc);
                                ot[vh * 2 + 3] = Q6_Vsf_vmpy_VsfVsf(acc3, vsc);
                            }
                            for (; vh < nv_h; ++vh) {
                                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
                                for (int64_t k = 0; k < K; ++k) {
                                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(ut_h[k * nv_h + vh]);
                                    const HVX_VectorPair u0 = Q6_W_vshuff_VVR(Q6_V_hi_W(w0), Q6_V_lo_W(w0), -4);
                                    HVX_Vector sv[4] = {Q6_V_lo_W(u0), Q6_V_hi_W(u0), Q6_V_lo_W(u0), Q6_V_hi_W(u0)};
                                    hvx_sigmoid_n(sv);
                                    const HVX_Vector *const __restrict nk = nt + k * nv + vh * 2;
                                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(nk[0], sv[0]));
                                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vmpy_VsfVsf(nk[1], sv[1]));
                                }
                                ot[vh * 2 + 0] = Q6_Vsf_vmpy_VsfVsf(acc0, vsc);
                                ot[vh * 2 + 1] = Q6_Vsf_vmpy_VsfVsf(acc1, vsc);
                            }
                        } else {
                            const HVX_Vector *const __restrict ut = reinterpret_cast<const HVX_Vector *>(ubuf[b]);
                            int64_t v = 0;
                            for (; v + 4 <= nv; v += 4) {
                                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
                                for (int64_t k = 0; k < K; ++k) {
                                    const HVX_Vector *const __restrict uk = ut + k * nv + v;
                                    const HVX_Vector *const __restrict nk = nt + k * nv + v;
                                    HVX_Vector sv[4] = {uk[0], uk[1], uk[2], uk[3]};
                                    hvx_sigmoid_n(sv);
                                    acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vmpy_VsfVsf(nk[0], sv[0]));
                                    acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vmpy_VsfVsf(nk[1], sv[1]));
                                    acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vmpy_VsfVsf(nk[2], sv[2]));
                                    acc3 = Q6_Vsf_vadd_VsfVsf(acc3, Q6_Vsf_vmpy_VsfVsf(nk[3], sv[3]));
                                }
                                ot[v + 0] = Q6_Vsf_vmpy_VsfVsf(acc0, vsc);
                                ot[v + 1] = Q6_Vsf_vmpy_VsfVsf(acc1, vsc);
                                ot[v + 2] = Q6_Vsf_vmpy_VsfVsf(acc2, vsc);
                                ot[v + 3] = Q6_Vsf_vmpy_VsfVsf(acc3, vsc);
                            }
                            for (; v < nv; ++v) {
                                HVX_Vector acc = Q6_V_vzero();
                                for (int64_t k = 0; k < K; ++k) {
                                    HVX_Vector sv[4];
                                    sv[0] = sv[1] = sv[2] = sv[3] = ut[k * nv + v];
                                    hvx_sigmoid_n(sv);
                                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(nt[k * nv + v], sv[0]));
                                }
                                ot[v] = Q6_Vsf_vmpy_VsfVsf(acc, vsc);
                            }
                        }
                        if (!out_in_vtcm)
                            out_d[b] = udma_push_l2(ring, obuf[b], dst + t * D, unsigned(d_bytes));
                    }
                    if (!out_in_vtcm) {
                        for (unsigned i = 0; i < nbuf; ++i)
                            if (out_d[i]) udma_wait(out_d[i]);
                    }
                };
                parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(udma_fn) *>(o))(p, ps); }, &udma_fn);
                if (out_in_vtcm) {
                    // All threads finished reading up & norm -> drain out_vtcm directly to res via UDMA (zero scratch copy!)
                    auto drain_fn = [&](unsigned part, unsigned parts) {
                        const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                        if (t0 >= t1) return;
                        udma_ring &ring = g_udma_rings[part];
                        udma_descriptor *pend[4] = {};
                        int64_t pushed = 0;
                        // Push 4 rows (32 KB) per descriptor when contiguous
                        for (int64_t t = t0; t < t1; t += 4) {
                            const int64_t cnt = (t + 4 <= t1) ? 4 : (t1 - t);
                            if (pushed >= 4) udma_wait(pend[pushed & 3]);
                            pend[pushed & 3] = udma_push_l2(ring, out_vtcm + t * D, res + t * D, unsigned(cnt * d_bytes));
                            ++pushed;
                        }
                        for (int64_t i = (pushed > 4 ? pushed - 4 : 0); i < pushed; ++i)
                            udma_wait(pend[i & 3]);
                    };
                    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(drain_fn) *>(o))(p, ps); }, &drain_fn);
                } else if (need_tmp) {
                    const int64_t total_v = total / 32;
                    parallel_for(total_v, [&](int64_t b0, int64_t b1) {
                        for (int64_t v = b0; v < b1; ++v)
                            *reinterpret_cast<HVX_UVector *>(res + 32 * v) = *reinterpret_cast<const HVX_UVector *>(dst + 32 * v);
                    });
                }
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                hmx_w8a8::ddr_bypass_drop_overlap(res, out_bytes);
#endif
                return true;
            }
        }
    }
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    hmx_w8a8::ddr_bypass_ensure_hvx_readable(up, up_bytes);
    hmx_w8a8::ddr_bypass_ensure_hvx_readable(norm, full_bytes);
#endif
    parallel_for(T, [&](int64_t t0, int64_t t1) {
        const HVX_Vector vsc = hvx_f32(scale);
        const uint64_t row_bytes = uint64_t(K * D) * 4ull;
        auto fetch = [&](int64_t t) {
            if (t < t1 && row_bytes <= 0xffffull) {
                Q6_l2fetch_AP(const_cast<float *>(up + t * K * D), (row_bytes << 32) | (row_bytes << 16) | 1ull);
                Q6_l2fetch_AP(const_cast<float *>(norm + t * K * D), (row_bytes << 32) | (row_bytes << 16) | 1ull);
            }
        };
        fetch(t0);
        fetch(t0 + 1);
        for (int64_t t = t0; t < t1; ++t) {
            fetch(t + 2);
            const float *const ut = up + t * K * D;
            const float *const nt = norm + t * K * D;
            float *const ot = dst + t * D;
            int64_t v = 0;
            for (; v + 4 <= nv; v += 4) {
                HVX_Vector acc[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                for (int64_t k = 0; k < K; ++k) {
                    const float *const uk = ut + k * D + 32 * v;
                    const float *const nk = nt + k * D + 32 * v;
                    HVX_Vector sv[4] = {
                        *reinterpret_cast<const HVX_UVector *>(uk + 0),
                        *reinterpret_cast<const HVX_UVector *>(uk + 32),
                        *reinterpret_cast<const HVX_UVector *>(uk + 64),
                        *reinterpret_cast<const HVX_UVector *>(uk + 96),
                    };
                    hvx_sigmoid_n(sv);
                    for (int i = 0; i < 4; ++i) {
                        const HVX_Vector nv_i = *reinterpret_cast<const HVX_UVector *>(nk + 32 * i);
                        acc[i] = Q6_Vsf_vadd_VsfVsf(acc[i], Q6_Vsf_vmpy_VsfVsf(nv_i, sv[i]));
                    }
                }
                for (int i = 0; i < 4; ++i)
                    *reinterpret_cast<HVX_UVector *>(ot + 32 * (v + i)) = Q6_Vsf_vmpy_VsfVsf(acc[i], vsc);
            }
            for (; v < nv; ++v) {
                HVX_Vector acc = Q6_V_vzero();
                for (int64_t k = 0; k < K; ++k) {
                    HVX_Vector sv[4];
                    sv[0] = sv[1] = sv[2] = sv[3] = *reinterpret_cast<const HVX_UVector *>(ut + k * D + 32 * v);
                    hvx_sigmoid_n(sv);
                    const HVX_Vector nv_i = *reinterpret_cast<const HVX_UVector *>(nt + k * D + 32 * v);
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(nv_i, sv[0]));
                }
                *reinterpret_cast<HVX_UVector *>(ot + 32 * v) = Q6_Vsf_vmpy_VsfVsf(acc, vsc);
            }
        }
    });
    if (need_tmp) {
        const int64_t total_v = total / 32;
        parallel_for(total_v, [&](int64_t b0, int64_t b1) {
            for (int64_t v = b0; v < b1; ++v)
                *reinterpret_cast<HVX_UVector *>(res + 32 * v) = *reinterpret_cast<const HVX_UVector *>(dst + 32 * v);
        });
    }
    return true;
}

// ---- Fusion 3: broadcast_to(inj, mode1) + broadcast_to(blk, mode2) -> mul -> add (+ optional RMS row_stats) ----
constexpr int64_t hc_max_inj_vals = 4096;
alignas(128) inline float g_hc_inj_vals[hc_max_inj_vals];

struct hc_bcast_m1_board {
    const float *dst;
    int64_t nb;
    int64_t width;
    int64_t total;
};
struct hc_bcast_m2_board {
    const float *dst;
    const float *src;
    int64_t width;
    int64_t rep;
    int64_t stride;
    int64_t total;
};
struct hc_inj_add_board {
    float *delta;
    const float *blk;
    const float *inj;
    int64_t T;
    int64_t R;
    int64_t W;
    int64_t total;
};
inline hc_bcast_m1_board g_hc_m1 = {};
inline hc_bcast_m2_board g_hc_m2 = {};
inline hc_inj_add_board g_hc_inj_add = {};

inline bool hc_try_defer_inj_mul(const float *lhs, const float *rhs, float *res, int64_t total) {
    if (!g_hc_m1.dst || !g_hc_m2.dst || g_hc_m1.total != total || g_hc_m2.total != total) return false;
    const bool match = (lhs == g_hc_m1.dst && rhs == g_hc_m2.dst) || (rhs == g_hc_m1.dst && lhs == g_hc_m2.dst);
    if (!match) return false;
    if (g_hc_m1.width != g_hc_m2.width
        || (g_hc_m2.stride != g_hc_m2.width && g_hc_m2.total != g_hc_m2.rep * g_hc_m2.width))
        return false;
    const int64_t W = g_hc_m2.width;
    const int64_t R = g_hc_m2.rep;
    if (W <= 0 || R <= 0 || (total % (R * W)) != 0 || g_hc_m1.nb != total / W) return false;
    g_hc_inj_add = {res, g_hc_m2.src, g_hc_inj_vals, total / (R * W), R, W, total};
    g_hc_m1.dst = nullptr;
    g_hc_m2.dst = nullptr;
    return true;
}

template <bool WithRowStats>
inline bool hc_try_inj_add(const float *lhs, const float *rhs, float *res, int64_t total,
                           int64_t rs_rows = 0, int64_t rs_cols = 0) {
    if (!g_hc_inj_add.delta || g_hc_inj_add.total != total) return false;
    const float *streams = nullptr;
    if (rhs == g_hc_inj_add.delta) streams = lhs;
    else if (lhs == g_hc_inj_add.delta) streams = rhs;
    else return false;
    float *const delta_scratch = g_hc_inj_add.delta;
    const float *blk = g_hc_inj_add.blk;
    const float *const inj = g_hc_inj_add.inj;
    const int64_t T = g_hc_inj_add.T, R = g_hc_inj_add.R, W = g_hc_inj_add.W;
    g_hc_inj_add.delta = nullptr;
    if (W <= 0 || (W % 32) != 0) return false;
    if constexpr (WithRowStats) {
        if (rs_cols != W || rs_rows != T * R) return false;
    }
    const size_t blk_bytes = size_t(T * W) * sizeof(float);
    const size_t out_bytes = size_t(total) * sizeof(float);
    const int64_t nv = W / 32;
    {
        const uint64_t s_bytes = uint64_t(R * W) * sizeof(float);
        const uint64_t b_bytes = uint64_t(W) * sizeof(float);
        constexpr unsigned nbuf = 3;
        const bool safe_streams = (res == streams) || !hc_overlap(res, out_bytes, streams, out_bytes);
        const bool blk_overlaps = hc_overlap(res, out_bytes, blk, blk_bytes);
        const uint64_t slot_bytes = s_bytes + (blk_overlaps ? 0ull : b_bytes);
        const uint64_t ring_bytes = (uint64_t(pool_parts) * nbuf * slot_bytes + 127ull) & ~127ull;
        if (T >= 32 && safe_streams && s_bytes <= 0xffffu && b_bytes <= 0xffffu && ring_bytes <= q8_0_vtcm_bytes) {
            unsigned char *vtcm = nullptr;
            bool blk_in_vtcm = false;
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            if (blk_overlaps) {
                unsigned char *hvtcm = hmx_vtcm_if_held();
                if (hvtcm && ring_bytes + blk_bytes <= hmx_vtcm_bytes) {
                    vtcm = hvtcm;
                    blk_in_vtcm = true;
                }
            }
#endif
            if (!blk_overlaps) vtcm = q8_0_vtcm();
            if (vtcm) {
                bool use_bypass_s = false;
                bool use_bypass_b = false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                if (out_bytes >= 2u * 1024u * 1024u) {
                    hmx_w8a8::ddr_bypass_flush_if_needed(streams, out_bytes);
                    if (res != streams) hmx_w8a8::ddr_bypass_prepare_dst(res, out_bytes);
                    use_bypass_s = true;
                }
                use_bypass_b = hmx_w8a8::ddr_bypass_is_clean(blk, blk_bytes);
#endif
                float *blk_vtcm = nullptr;
                if (blk_in_vtcm) {
                    blk_vtcm = reinterpret_cast<float *>(vtcm + ring_bytes);
                    auto stage_blk = [&](unsigned part, unsigned parts) {
                        const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                        if (t0 >= t1) return;
                        udma_ring &ring = g_udma_rings[part];
                        udma_descriptor *pend[4] = {};
                        int64_t pushed = 0;
                        for (int64_t t = t0; t < t1; t += 4) {
                            const int64_t cnt = (t + 4 <= t1) ? 4 : (t1 - t);
                            if (pushed >= 4) udma_wait(pend[pushed & 3]);
                            pend[pushed & 3] = hc_udma_push(ring, blk + t * W, blk_vtcm + t * W, unsigned(cnt * b_bytes), use_bypass_b);
                            ++pushed;
                        }
                        for (int64_t i = (pushed > 4 ? pushed - 4 : 0); i < pushed; ++i)
                            udma_wait(pend[i & 3]);
                    };
                    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(stage_blk) *>(o))(p, ps); }, &stage_blk);
                }
                auto udma_fn = [&](unsigned part, unsigned parts) {
                    const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                    if (t0 >= t1) return;
                    unsigned char *const area = vtcm + uint64_t(part) * nbuf * slot_bytes;
                    float *sbuf[nbuf], *bbuf[nbuf];
                    for (unsigned i = 0; i < nbuf; ++i) {
                        sbuf[i] = reinterpret_cast<float *>(area + i * slot_bytes);
                        bbuf[i] = blk_in_vtcm ? nullptr : reinterpret_cast<float *>(area + i * slot_bytes + s_bytes);
                    }
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *in_s[nbuf] = {nullptr, nullptr, nullptr};
                    udma_descriptor *in_b[nbuf] = {nullptr, nullptr, nullptr};
                    udma_descriptor *out_s[nbuf] = {nullptr, nullptr, nullptr};
                    in_s[0] = hc_udma_push(ring, streams + t0 * R * W, sbuf[0], unsigned(s_bytes), use_bypass_s);
                    if (!blk_in_vtcm) in_b[0] = hc_udma_push(ring, blk + t0 * W, bbuf[0], unsigned(b_bytes), use_bypass_b);
                    unsigned b = 0;
                    for (int64_t t = t0; t < t1; ++t, b = (b + 1 == nbuf ? 0u : b + 1u)) {
                        const unsigned bn = (b + 1 == nbuf ? 0u : b + 1u);
                        if (t + 1 < t1) {
                            if (out_s[bn]) { udma_wait(out_s[bn]); out_s[bn] = nullptr; }
                            in_s[bn] = hc_udma_push(ring, streams + (t + 1) * R * W, sbuf[bn], unsigned(s_bytes), use_bypass_s);
                            if (!blk_in_vtcm) in_b[bn] = hc_udma_push(ring, blk + (t + 1) * W, bbuf[bn], unsigned(b_bytes), use_bypass_b);
                        }
                        udma_wait(in_s[b]);
                        if (!blk_in_vtcm) udma_wait(in_b[b]);
                        const HVX_Vector *const __restrict btv = reinterpret_cast<const HVX_Vector *>(
                            blk_in_vtcm ? (blk_vtcm + t * W) : bbuf[b]);
                        for (int64_t c = 0; c < R; ++c) {
                            const int64_t row = t * R + c;
                            const HVX_Vector sv = hvx_f32(inj[row]);
                            HVX_Vector *const __restrict spv = reinterpret_cast<HVX_Vector *>(sbuf[b] + c * W);
                            if constexpr (WithRowStats) {
                                HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                                int64_t v = 0;
                                for (; v + 2 <= nv; v += 2) {
                                    const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(spv[v + 0], Q6_Vsf_vmpy_VsfVsf(sv, btv[v + 0]));
                                    const HVX_Vector v1 = Q6_Vsf_vadd_VsfVsf(spv[v + 1], Q6_Vsf_vmpy_VsfVsf(sv, btv[v + 1]));
                                    spv[v + 0] = v0;
                                    spv[v + 1] = v1;
                                    sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                                    sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
                                }
                                if (v < nv) {
                                    const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(spv[v], Q6_Vsf_vmpy_VsfVsf(sv, btv[v]));
                                    spv[v] = v0;
                                    sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                                }
                                g_row_stats[row] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                            } else {
                                for (int64_t v = 0; v < nv; ++v)
                                    spv[v] = Q6_Vsf_vadd_VsfVsf(spv[v], Q6_Vsf_vmpy_VsfVsf(sv, btv[v]));
                            }
                        }
                        out_s[b] = hc_udma_push(ring, sbuf[b], res + t * R * W, unsigned(s_bytes), use_bypass_s);
                    }
                    for (unsigned i = 0; i < nbuf; ++i)
                        if (out_s[i]) udma_wait(out_s[i]);
                };
                parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(udma_fn) *>(o))(p, ps); }, &udma_fn);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                if (use_bypass_s) hmx_w8a8::ddr_bypass_mark_clean(res, out_bytes);
                else hmx_w8a8::ddr_bypass_drop_overlap(res, out_bytes);
#endif
                if constexpr (WithRowStats) {
                    g_row_stats_board = {res, rs_rows, rs_cols};
                }
                return true;
            }
        }
    }
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    hmx_w8a8::ddr_bypass_ensure_hvx_readable(streams, out_bytes);
    hmx_w8a8::ddr_bypass_ensure_hvx_readable(blk, blk_bytes);
#endif
    if (hc_overlap(res, out_bytes, blk, blk_bytes)) {
        if (hc_overlap(delta_scratch, blk_bytes, res, out_bytes)
            || hc_overlap(delta_scratch, blk_bytes, streams, out_bytes)
            || hc_overlap(delta_scratch, blk_bytes, blk, blk_bytes))
            return false;
        const int64_t blk_v = (T * W) / 32;
        parallel_for(blk_v, [&](int64_t b0, int64_t b1) {
            for (int64_t v = b0; v < b1; ++v)
                *reinterpret_cast<HVX_UVector *>(delta_scratch + 32 * v) =
                    *reinterpret_cast<const HVX_UVector *>(blk + 32 * v);
        });
        blk = delta_scratch;
    }
    parallel_for(T, [&](int64_t t0, int64_t t1) {
        const uint64_t s_bytes = uint64_t(R * W) * 4ull;
        const uint64_t b_bytes = uint64_t(W) * 4ull;
        auto fetch = [&](int64_t t) {
            if (t < t1) {
                if (s_bytes <= 0xffffull)
                    Q6_l2fetch_AP(const_cast<float *>(streams + t * R * W), (s_bytes << 32) | (s_bytes << 16) | 1ull);
                if (b_bytes <= 0xffffull)
                    Q6_l2fetch_AP(const_cast<float *>(blk + t * W), (b_bytes << 32) | (b_bytes << 16) | 1ull);
            }
        };
        fetch(t0);
        for (int64_t t = t0; t < t1; ++t) {
            fetch(t + 1);
            const float *const bt = blk + t * W;
            for (int64_t c = 0; c < R; ++c) {
                const int64_t row = t * R + c;
                const HVX_Vector sv = hvx_f32(inj[row]);
                const float *const sp = streams + row * W;
                float *const dp = res + row * W;
                if constexpr (WithRowStats) {
                    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                    int64_t v = 0;
                    for (; v + 2 <= nv; v += 2) {
                        const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(
                            *reinterpret_cast<const HVX_UVector *>(sp + 32 * (v + 0)),
                            Q6_Vsf_vmpy_VsfVsf(sv, *reinterpret_cast<const HVX_UVector *>(bt + 32 * (v + 0))));
                        const HVX_Vector v1 = Q6_Vsf_vadd_VsfVsf(
                            *reinterpret_cast<const HVX_UVector *>(sp + 32 * (v + 1)),
                            Q6_Vsf_vmpy_VsfVsf(sv, *reinterpret_cast<const HVX_UVector *>(bt + 32 * (v + 1))));
                        *reinterpret_cast<HVX_UVector *>(dp + 32 * (v + 0)) = v0;
                        *reinterpret_cast<HVX_UVector *>(dp + 32 * (v + 1)) = v1;
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
                    }
                    if (v < nv) {
                        const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(
                            *reinterpret_cast<const HVX_UVector *>(sp + 32 * v),
                            Q6_Vsf_vmpy_VsfVsf(sv, *reinterpret_cast<const HVX_UVector *>(bt + 32 * v)));
                        *reinterpret_cast<HVX_UVector *>(dp + 32 * v) = v0;
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                    }
                    g_row_stats[row] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                } else {
                    for (int64_t v = 0; v < nv; ++v) {
                        const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(
                            *reinterpret_cast<const HVX_UVector *>(sp + 32 * v),
                            Q6_Vsf_vmpy_VsfVsf(sv, *reinterpret_cast<const HVX_UVector *>(bt + 32 * v)));
                        *reinterpret_cast<HVX_UVector *>(dp + 32 * v) = v0;
                    }
                }
            }
        }
    });
    if constexpr (WithRowStats) {
        g_row_stats_board = {res, rs_rows, rs_cols};
    }
    return true;
}

// Bit-exact UDMA-VTCM double-buffered residual add + row square-sum (g_row_stats_board) for large
// tensors (>= 2 MB, e.g. T=512, H=2048 -> 4 MB where L2-allocating HVX stores thrash 4 MB L2 with RFO).
inline bool elem_add_row_stats_udma(const float *lhs, const float *rhs, float *res,
                                    int64_t rows, int64_t cols) {
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (rows < 64 || cols <= 0 || (cols & 63) != 0) return false;
    const uint64_t row_bytes = uint64_t(cols) * sizeof(float);
    const uint64_t total_bytes = uint64_t(rows) * row_bytes;
    if (total_bytes < 2ull * 1024ull * 1024ull || row_bytes > 0xffffu) return false;
    unsigned char *vtcm = hmx_vtcm_if_held();
    uint64_t vtcm_cap = hmx_vtcm_bytes;
    if (!vtcm) {
        vtcm = q8_0_vtcm();
        vtcm_cap = q8_0_vtcm_bytes;
    }
    if (!vtcm) return false;
    int64_t chunk_rows = 4;
    while (chunk_rows > 1
           && (uint64_t(chunk_rows) * row_bytes > 0xffffu
               || uint64_t(pool_parts) * 2ull * 3ull * uint64_t(chunk_rows) * row_bytes > vtcm_cap)) {
        chunk_rows >>= 1;
    }
    const uint64_t chunk_bytes = uint64_t(chunk_rows) * row_bytes;
    const uint64_t slot_bytes = 3ull * chunk_bytes;
    if (chunk_bytes > 0xffffu || uint64_t(pool_parts) * 2ull * slot_bytes > vtcm_cap) return false;
    const bool l_byp = hmx_w8a8::ddr_bypass_is_clean(lhs, total_bytes);
    const bool r_byp = hmx_w8a8::ddr_bypass_is_clean(rhs, total_bytes);
    const int n_vec = int(cols / 32);
    auto fn = [&](unsigned part, unsigned parts) {
        const int64_t r0 = rows * part / parts, r1 = rows * (part + 1u) / parts;
        if (r0 >= r1) return;
        unsigned char *const area = vtcm + uint64_t(part) * 2ull * slot_bytes;
        float *const lbuf[2] = {
            reinterpret_cast<float *>(area + 0 * slot_bytes),
            reinterpret_cast<float *>(area + 1 * slot_bytes),
        };
        float *const rbuf[2] = {
            reinterpret_cast<float *>(area + 0 * slot_bytes + chunk_bytes),
            reinterpret_cast<float *>(area + 1 * slot_bytes + chunk_bytes),
        };
        float *const obuf[2] = {
            reinterpret_cast<float *>(area + 0 * slot_bytes + 2 * chunk_bytes),
            reinterpret_cast<float *>(area + 1 * slot_bytes + 2 * chunk_bytes),
        };
        udma_ring &ring = g_udma_rings[part];
        udma_descriptor *in_l[2] = {nullptr, nullptr};
        udma_descriptor *in_r[2] = {nullptr, nullptr};
        udma_descriptor *out_d[2] = {nullptr, nullptr};
        auto push_in = [&](int64_t rr, unsigned b) {
            const int64_t cnt = (rr + chunk_rows <= r1) ? chunk_rows : (r1 - rr);
            const unsigned nb = unsigned(uint64_t(cnt) * row_bytes);
            in_l[b] = l_byp ? udma_push(ring, lhs + rr * cols, lbuf[b], nb)
                            : udma_push_l2(ring, lhs + rr * cols, lbuf[b], nb);
            in_r[b] = r_byp ? udma_push(ring, rhs + rr * cols, rbuf[b], nb)
                            : udma_push_l2(ring, rhs + rr * cols, rbuf[b], nb);
        };
        push_in(r0, 0);
        unsigned b = 0;
        for (int64_t rr = r0; rr < r1; rr += chunk_rows, b ^= 1u) {
            const unsigned bn = b ^ 1u;
            if (rr + chunk_rows < r1) push_in(rr + chunk_rows, bn);
            udma_wait(in_l[b]);
            udma_wait(in_r[b]);
            if (out_d[b]) { udma_wait(out_d[b]); out_d[b] = nullptr; }
            const int64_t cnt = (rr + chunk_rows <= r1) ? chunk_rows : (r1 - rr);
            for (int64_t i = 0; i < cnt; ++i) {
                const HVX_Vector *__restrict lp = reinterpret_cast<const HVX_Vector *>(lbuf[b] + i * cols);
                const HVX_Vector *__restrict rp = reinterpret_cast<const HVX_Vector *>(rbuf[b] + i * cols);
                HVX_Vector *__restrict dp = reinterpret_cast<HVX_Vector *>(obuf[b] + i * cols);
                HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                for (int k = 0; k < n_vec; k += 2) {
                    const HVX_Vector v0 = Q6_Vsf_vadd_VsfVsf(lp[k + 0], rp[k + 0]);
                    const HVX_Vector v1 = Q6_Vsf_vadd_VsfVsf(lp[k + 1], rp[k + 1]);
                    dp[k + 0] = v0;
                    dp[k + 1] = v1;
                    sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(v0, v0));
                    sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(v1, v1));
                }
                g_row_stats[rr + i] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
            }
            out_d[b] = udma_push_l2(ring, obuf[b], res + rr * cols, unsigned(uint64_t(cnt) * row_bytes));
        }
        if (out_d[0]) udma_wait(out_d[0]);
        if (out_d[1]) udma_wait(out_d[1]);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(fn) *>(o))(p, ps); }, &fn);
    g_row_stats_board = {res, rows, cols};
    hmx_w8a8::ddr_bypass_drop_overlap(res, total_bytes);
    hmx_w8a8::fp16_buf_drop(res);
    return true;
#else
    (void)lhs; (void)rhs; (void)res; (void)rows; (void)cols;
    return false;
#endif
}

// Bit-exact UDMA-VTCM double-buffered elementwise binary add/mul for large dense tensors (>= 2 MB).
template <bool IsMul>
inline bool elem_binary_udma(const float *lhs, const float *rhs, float *res, int64_t total) {
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (total <= 0 || (total & 63) != 0) return false;
    const uint64_t total_bytes = uint64_t(total) * sizeof(float);
    if (total_bytes < 2ull * 1024ull * 1024ull) return false;
    unsigned char *vtcm = hmx_vtcm_if_held();
    uint64_t vtcm_cap = hmx_vtcm_bytes;
    if (!vtcm) {
        vtcm = q8_0_vtcm();
        vtcm_cap = q8_0_vtcm_bytes;
    }
    if (!vtcm) return false;
    constexpr uint64_t chunk_bytes = 32768ull;  // 8192 floats = 256 HVX vectors
    constexpr uint64_t chunk_elems = chunk_bytes / sizeof(float);
    constexpr uint64_t slot_bytes = 3ull * chunk_bytes;
    if (uint64_t(pool_parts) * 2ull * slot_bytes > vtcm_cap) return false;
    const bool l_byp = hmx_w8a8::ddr_bypass_is_clean(lhs, total_bytes);
    const bool r_byp = hmx_w8a8::ddr_bypass_is_clean(rhs, total_bytes);
    const int64_t n_vec_total = total / 32;
    auto fn = [&](unsigned part, unsigned parts) {
        const int64_t v0 = n_vec_total * part / parts;
        const int64_t v1 = n_vec_total * (part + 1u) / parts;
        if (v0 >= v1) return;
        const int64_t e0 = v0 * 32, e1 = v1 * 32;
        unsigned char *const area = vtcm + uint64_t(part) * 2ull * slot_bytes;
        float *const lbuf[2] = {
            reinterpret_cast<float *>(area + 0 * slot_bytes),
            reinterpret_cast<float *>(area + 1 * slot_bytes),
        };
        float *const rbuf[2] = {
            reinterpret_cast<float *>(area + 0 * slot_bytes + chunk_bytes),
            reinterpret_cast<float *>(area + 1 * slot_bytes + chunk_bytes),
        };
        float *const obuf[2] = {
            reinterpret_cast<float *>(area + 0 * slot_bytes + 2 * chunk_bytes),
            reinterpret_cast<float *>(area + 1 * slot_bytes + 2 * chunk_bytes),
        };
        udma_ring &ring = g_udma_rings[part];
        udma_descriptor *in_l[2] = {nullptr, nullptr};
        udma_descriptor *in_r[2] = {nullptr, nullptr};
        udma_descriptor *out_d[2] = {nullptr, nullptr};
        auto push_in = [&](int64_t ee, unsigned b) {
            const int64_t cnt = (ee + int64_t(chunk_elems) <= e1) ? int64_t(chunk_elems) : (e1 - ee);
            const unsigned nb = unsigned(uint64_t(cnt) * sizeof(float));
            in_l[b] = l_byp ? udma_push(ring, lhs + ee, lbuf[b], nb)
                            : udma_push_l2(ring, lhs + ee, lbuf[b], nb);
            in_r[b] = r_byp ? udma_push(ring, rhs + ee, rbuf[b], nb)
                            : udma_push_l2(ring, rhs + ee, rbuf[b], nb);
        };
        push_in(e0, 0);
        unsigned b = 0;
        for (int64_t ee = e0; ee < e1; ee += int64_t(chunk_elems), b ^= 1u) {
            const unsigned bn = b ^ 1u;
            if (ee + int64_t(chunk_elems) < e1) push_in(ee + int64_t(chunk_elems), bn);
            udma_wait(in_l[b]);
            udma_wait(in_r[b]);
            if (out_d[b]) { udma_wait(out_d[b]); out_d[b] = nullptr; }
            const int64_t cnt = (ee + int64_t(chunk_elems) <= e1) ? int64_t(chunk_elems) : (e1 - ee);
            const int nv = int(cnt / 32);
            const HVX_Vector *__restrict lp = reinterpret_cast<const HVX_Vector *>(lbuf[b]);
            const HVX_Vector *__restrict rp = reinterpret_cast<const HVX_Vector *>(rbuf[b]);
            HVX_Vector *__restrict dp = reinterpret_cast<HVX_Vector *>(obuf[b]);
            for (int k = 0; k < nv; ++k) {
                if constexpr (IsMul) dp[k] = Q6_Vsf_vmpy_VsfVsf(lp[k], rp[k]);
                else dp[k] = Q6_Vsf_vadd_VsfVsf(lp[k], rp[k]);
            }
            out_d[b] = udma_push_l2(ring, obuf[b], res + ee, unsigned(uint64_t(cnt) * sizeof(float)));
        }
        if (out_d[0]) udma_wait(out_d[0]);
        if (out_d[1]) udma_wait(out_d[1]);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(fn) *>(o))(p, ps); }, &fn);
    hmx_w8a8::ddr_bypass_drop_overlap(res, total_bytes);
    hmx_w8a8::fp16_buf_drop(res);
    return true;
#else
    (void)lhs; (void)rhs; (void)res; (void)total;
    return false;
#endif
}

}  // namespace hexagon
}  // namespace ftt
