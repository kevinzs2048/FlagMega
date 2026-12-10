/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// GDN causal convolution, one decode token, on HVX: per channel c
//   acc = x[c] * w[c][H] (current first) + sum_h round(state[c][h] * w[c][h])
// (with the template's rounding flags), out = silu(acc), and the state
// shifted by one with x[c] appended. The state layout is the template's
// [c / 8][h][c % 8]; 32 channels (four groups of 8) are gathered per vector.
// Products, bf16 roundings and sums follow the scalar order (bit-identical);
// silu uses the HVX exp (a few ulp from libm).
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/gdn_spec_hvx.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#ifndef FTT_CONV_SILU_TABLE_OFF
#define FTT_CONV_SILU_TABLE_OFF 0
#endif
namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX) && !defined(FTT_CONV_NO_DMA)
// A 2D UDMA through L2 (coherent with HVX loads and stores): rows of row_bytes, the given strides.
inline udma_descriptor *udma_push_2d_l2(udma_ring &ring, const void *source, void *target, unsigned row_bytes,
                                       unsigned rows, unsigned src_stride, unsigned dst_stride,
                                       bool src_bypass = false, bool dst_bypass = false) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *descriptor = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;
    descriptor->src_bypass = src_bypass ? 1u : 0u;
    descriptor->dst_bypass = dst_bypass ? 1u : 0u;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = row_bytes;
    descriptor->nrows = rows;
    descriptor->src_stride = src_stride;
    descriptor->dst_stride = dst_stride;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor));
    ring.tail = descriptor;
    return descriptor;
}

// The multi-token column path with its blocks of CB channels staged in VTCM using a 3-buffer
// in-place ring (buf[0..2]: compute in-place on buf[b] while in_dma fills buf[b+1] and out_dma
// drains buf[b+2]). Uses 3*block_bytes per thread instead of 4*block_bytes, so CB=256 (1024 B rows,
// half the 2D UDMA row transfers!) fits alongside the 256 KiB BF16 SiLU LUT in 8 MiB VTCM on 8-thread v81!
template <int64_t CB, int History, bool CurrentFirst, bool RoundProducts, bool RoundBeforeActivation>
inline bool gdn_conv_dma_cb(const float *x, float *state, const float *weight, float *result, int64_t channels,
                            int64_t channel_stride, int64_t tap_stride, int64_t tokens, int64_t x_stride, int64_t r_stride) {
    constexpr int V = 4;
    constexpr unsigned nbuf = 3;
    const uint64_t block_bytes = uint64_t(tokens) * CB * 4;
    if (channels % CB || CB * 4 > 0xffff || tokens > 0xffff || x_stride * 4 > 0xffff || r_stride * 4 > 0xffff
        || nbuf * block_bytes * pool_parts > hmx_vtcm_bytes)
        return false;
    constexpr uint64_t silu_table_bytes = 65536 * 4, silu_gather_bytes = 4 * 128;
    const uint64_t silu_at = nbuf * block_bytes * pool_parts;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const bool silu_table = false;
#else
    const bool silu_table = RoundBeforeActivation && !FTT_CONV_SILU_TABLE_OFF
        && silu_at + silu_table_bytes + pool_parts * silu_gather_bytes <= hmx_vtcm_bytes;
    // If CB=256 would disable the SiLU LUT while RoundBeforeActivation is true, let caller fall back to CB=128.
    if (CB > 128 && RoundBeforeActivation && !FTT_CONV_SILU_TABLE_OFF && !silu_table)
        return false;
#endif
    // If this VTCM footprint reaches into an active act_handoff region at the top of VTCM
    // (e.g. Qwen3.5-4B PF512 where input_norm hands off 2.5 MB at 5.50 MB..8.00 MB for in_proj_z),
    // drop the handoff before overwriting it so downstream projections pack cleanly from memory.
    const uint64_t vtcm_end = silu_table ? (silu_at + silu_table_bytes + pool_parts * silu_gather_bytes) : silu_at;
    if (g_act_handoff.valid && vtcm_end > g_act_handoff.offset) act_handoff_drop();
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;
    alignas(128) static float s_bf16_silu[65536];
    static int s_bf16_silu_ready = 0;
    if (silu_table) {
        if (!s_bf16_silu_ready) {
            parallel_for(65536 / 128, [](int64_t begin, int64_t end) {
                alignas(128) int32_t lanes_b[32];
                for (int i = 0; i < 32; ++i) lanes_b[i] = i << 16;
                const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b);
                for (int64_t g = begin; g < end; ++g) {  // entries [128 g, 128 g + 128): four vectors
                    HVX_Vector v[4];
                    for (int k = 0; k < 4; ++k) v[k] = Q6_Vw_vadd_VwVw(lanes, Q6_V_vsplat_R(int32_t((128 * g + 32 * k) << 16)));
                    hvx_silu_n(v);
                    for (int k = 0; k < 4; ++k) reinterpret_cast<HVX_Vector *>(s_bf16_silu + 128 * g)[k] = v[k];
                }
            });
            s_bf16_silu_ready = 1;
        }
        HVX_Vector *dst_tbl = reinterpret_cast<HVX_Vector *>(vtcm + silu_at);
        const HVX_Vector *src_tbl = reinterpret_cast<const HVX_Vector *>(s_bf16_silu);
        parallel_for(65536 / 32, [dst_tbl, src_tbl](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) dst_tbl[i] = src_tbl[i];
        });
    }
    const bool use_bypass = (uint64_t(tokens) * uint64_t(channels) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    struct job_t {
        const float *x;
        float *state;
        const float *weight;
        float *result;
        int64_t channel_stride, tap_stride, tokens, x_stride, r_stride, blocks;
        unsigned char *vtcm;
        uint64_t block_bytes;
        uint64_t silu_at;  // 0: no table
        bool use_bypass;
    } job{x, state, weight, result, channel_stride, tap_stride, tokens, x_stride, r_stride, channels / CB, vtcm,
          block_bytes, silu_table ? silu_at : 0, use_bypass};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const job_t &job = *static_cast<const job_t *>(opaque);
        udma_ring &ring = g_udma_rings[part];
        unsigned char *const area = job.vtcm + part * nbuf * job.block_bytes;
        float *const buf[nbuf] = {
            reinterpret_cast<float *>(area),
            reinterpret_cast<float *>(area + job.block_bytes),
            reinterpret_cast<float *>(area + 2 * job.block_bytes)
        };
        udma_descriptor *in_dma[nbuf] = {nullptr, nullptr, nullptr};
        udma_descriptor *out_dma[nbuf] = {nullptr, nullptr, nullptr};
        auto fetch = [&](int64_t block, unsigned b) {
            in_dma[b] = udma_push_2d_l2(ring, job.x + block * CB, buf[b], unsigned(CB * 4), unsigned(job.tokens),
                                        unsigned(job.x_stride * 4), unsigned(CB * 4), job.use_bypass, false);
        };
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        const hvx_minimax_sig_v81 sig_v81;
#endif
        int64_t first = part;
        if (first < job.blocks) fetch(first, 0);
        const int tokens_i = int(job.tokens);
        unsigned b = 0;
        for (int64_t block = first; block < job.blocks; block += parts, b = (b + 1 == nbuf ? 0 : b + 1)) {
            const unsigned b_next = (b + 1 == nbuf ? 0 : b + 1);
            const int64_t next = block + parts;
            if (next < job.blocks) {
                if (out_dma[b_next]) { udma_wait(out_dma[b_next]); out_dma[b_next] = nullptr; }
                fetch(next, b_next);
            }
            udma_wait(in_dma[b]);
            in_dma[b] = nullptr;
            for (int64_t sub = 0; sub < CB / 128; ++sub) {
            const int64_t base = block * CB + sub * 128;
            alignas(128) float history[History][32 * V];
            alignas(128) float taps[History + 1][32 * V];
            for (int g = 0; g < 4 * V; ++g)
                for (int h = 0; h < History; ++h)
                    memcpy(&history[h][8 * g], job.state + ((base / 8 + g) * History + h) * 8, 32);
            for (int c = 0; c < 32 * V; ++c)
                for (int t = 0; t <= History; ++t)
                    taps[t][c] = job.weight[(base + c) * job.channel_stride + t * job.tap_stride];
            HVX_Vector tap[History + 1][V], past[History][V];
            for (int v = 0; v < V; ++v) {
                for (int t = 0; t <= History; ++t) tap[t][v] = *reinterpret_cast<const HVX_Vector *>(&taps[t][32 * v]);
                for (int h = 0; h < History; ++h) past[h][v] = *reinterpret_cast<const HVX_Vector *>(&history[h][32 * v]);
            }
            float *__restrict xio = buf[b] + sub * 128;
            const uint32_t table_base = job.silu_at ? uint32_t(reinterpret_cast<uintptr_t>(job.vtcm + job.silu_at)) : 0u;
            const HVX_Vector gather_mask = Q6_V_vsplat_R(0x3fffc);
            for (int token = 0; token < tokens_i; ++token) {
                HVX_Vector current[V], acc[V];
                HVX_Vector *__restrict row_v = reinterpret_cast<HVX_Vector *>(xio + token * CB);
                for (int v = 0; v < V; ++v) current[v] = row_v[v];
                if constexpr (!RoundProducts) {
                    // Exact 23-bit qf32 4-tap convolution (cuts 8 HVX FP32 ops -> 5 ops, zero precision loss!)
                    HVX_Vector qacc[V];
                    if constexpr (CurrentFirst) {
                        for (int v = 0; v < V; ++v) qacc[v] = Q6_Vqf32_vmpy_VsfVsf(current[v], tap[History][v]);
                        for (int h = 0; h < History; ++h)
                            for (int v = 0; v < V; ++v) qacc[v] = Q6_Vqf32_vadd_Vqf32Vqf32(qacc[v], Q6_Vqf32_vmpy_VsfVsf(past[h][v], tap[h][v]));
                    } else {
                        for (int v = 0; v < V; ++v) qacc[v] = Q6_Vqf32_vmpy_VsfVsf(past[0][v], tap[0][v]);
                        for (int h = 1; h < History; ++h)
                            for (int v = 0; v < V; ++v) qacc[v] = Q6_Vqf32_vadd_Vqf32Vqf32(qacc[v], Q6_Vqf32_vmpy_VsfVsf(past[h][v], tap[h][v]));
                        for (int v = 0; v < V; ++v) qacc[v] = Q6_Vqf32_vadd_Vqf32Vqf32(qacc[v], Q6_Vqf32_vmpy_VsfVsf(current[v], tap[History][v]));
                    }
                    for (int v = 0; v < V; ++v) {
                        acc[v] = Q6_Vsf_equals_Vqf32(qacc[v]);
                        if constexpr (RoundBeforeActivation) acc[v] = hvx_round_bf16(acc[v]);
                    }
                } else {
                    auto term = [&](HVX_Vector value, const HVX_Vector &w) {
                        return hvx_round_bf16(Q6_Vsf_vmpy_VsfVsf(value, w));
                    };
                    for (int v = 0; v < V; ++v) acc[v] = CurrentFirst ? term(current[v], tap[History][v]) : Q6_V_vzero();
                    for (int h = 0; h < History; ++h)
                        for (int v = 0; v < V; ++v) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], term(past[h][v], tap[h][v]));
                    for (int v = 0; v < V; ++v) {
                        if constexpr (!CurrentFirst) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], term(current[v], tap[History][v]));
                        if constexpr (RoundBeforeActivation) acc[v] = hvx_round_bf16(acc[v]);
                    }
                }
                if (job.silu_at) {  // acc is bf16-rounded: gather directly in-place into VTCM row_v (zero intermediate load/store!)
                    for (int v = 0; v < V; ++v)
                        Q6_vgather_ARMVw(row_v + v, table_base, 65536 * 4 - 1,
                                         Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(acc[v], 14), gather_mask));
                } else {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(sig_v81.eval(Q6_Vhf_vcvt_VsfVsf(acc[0], acc[1])));
                    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(sig_v81.eval(Q6_Vhf_vcvt_VsfVsf(acc[2], acc[3])));
                    row_v[0] = Q6_Vsf_vmpy_VsfVsf(acc[0], Q6_V_lo_W(w0));
                    row_v[1] = Q6_Vsf_vmpy_VsfVsf(acc[1], Q6_V_hi_W(w0));
                    row_v[2] = Q6_Vsf_vmpy_VsfVsf(acc[2], Q6_V_lo_W(w1));
                    row_v[3] = Q6_Vsf_vmpy_VsfVsf(acc[3], Q6_V_hi_W(w1));
#else
                    hvx_silu_n(acc);
                    for (int v = 0; v < V; ++v) row_v[v] = acc[v];
#endif
                }
                for (int v = 0; v < V; ++v) {
                    for (int h = 0; h + 1 < History; ++h) past[h][v] = past[h + 1][v];
                    past[History - 1][v] = current[v];
                }
            }
            if (job.silu_at && tokens_i > 0) {
                const HVX_Vector _grel = *reinterpret_cast<const volatile HVX_Vector *>(xio + (tokens_i - 1) * CB);
                (void)_grel;
            }
            if (!gdn_spec_verify_active()) {
                for (int v = 0; v < V; ++v)
                    for (int h = 0; h < History; ++h) *reinterpret_cast<HVX_Vector *>(&history[h][32 * v]) = past[h][v];
                for (int g = 0; g < 4 * V; ++g) {
                    float *group = job.state + (base / 8 + g) * History * 8;
                    for (int h = 0; h < History; ++h) memcpy(group + h * 8, &history[h][8 * g], 32);
                }
            }
            }
            out_dma[b] = udma_push_2d_l2(ring, buf[b], job.result + block * CB, unsigned(CB * 4), unsigned(job.tokens),
                                         unsigned(CB * 4), unsigned(job.r_stride * 4), false, job.use_bypass);
        }
        for (unsigned i = 0; i < nbuf; ++i)
            if (out_dma[i]) udma_wait(out_dma[i]);
        for (unsigned i = 0; i < nbuf; ++i)
            if (in_dma[i] && !in_dma[i]->done) udma_wait(in_dma[i]);
    }, &job);
    hmx_release();
    return true;
}

template <int History, bool CurrentFirst, bool RoundProducts, bool RoundBeforeActivation>
inline bool gdn_conv_dma(const float *x, float *state, const float *weight, float *result, int64_t channels,
                         int64_t channel_stride, int64_t tap_stride, int64_t tokens, int64_t x_stride, int64_t r_stride) {
#ifdef FTT_CONV_DMA_CB
    return gdn_conv_dma_cb<FTT_CONV_DMA_CB, History, CurrentFirst, RoundProducts, RoundBeforeActivation>(
        x, state, weight, result, channels, channel_stride, tap_stride, tokens, x_stride, r_stride);
#else
    if (gdn_conv_dma_cb<256, History, CurrentFirst, RoundProducts, RoundBeforeActivation>(
            x, state, weight, result, channels, channel_stride, tap_stride, tokens, x_stride, r_stride))
        return true;
    // For tokens > 256 (e.g. PF512 / PF1024), chunking into <=256-token slices lets CB=256 (1024 B
    // 2D UDMA rows instead of 512 B) fit in 8 MiB VTCM while carrying conv state bit-exactly across slices!
    if (tokens > 256 && !gdn_spec_verify_active() && (channels % 256) == 0 && (x_stride * 4 <= 0xffff)
        && (r_stride * 4 <= 0xffff)) {
        constexpr int64_t t_chunk = 256;
        if (uint64_t(3) * uint64_t(t_chunk) * 256ull * 4ull * uint64_t(pool_parts) <= hmx_vtcm_bytes) {
            bool ok = true;
            for (int64_t t0 = 0; t0 < tokens; t0 += t_chunk) {
                const int64_t cnt = (tokens - t0 < t_chunk) ? (tokens - t0) : t_chunk;
                if (!gdn_conv_dma_cb<256, History, CurrentFirst, RoundProducts, RoundBeforeActivation>(
                        x + t0 * x_stride, state, weight, result + t0 * r_stride, channels,
                        channel_stride, tap_stride, cnt, x_stride, r_stride)) {
                    ok = false;
                    break;
                }
            }
            if (ok) return true;
        }
    }
    return gdn_conv_dma_cb<128, History, CurrentFirst, RoundProducts, RoundBeforeActivation>(
        x, state, weight, result, channels, channel_stride, tap_stride, tokens, x_stride, r_stride);
#endif
}
#endif

// Chunks (8 lanes) 0-3 of the result from a, b, c, d (chunk k from the k-th argument).
inline HVX_Vector hvx_pick_chunks(HVX_Vector a, HVX_Vector b, HVX_Vector c, HVX_Vector d) {
    HVX_Vector out = Q6_V_vmux_QVV(Q6_Q_vsetq_R(96), c, d);
    out = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), b, out);
    return Q6_V_vmux_QVV(Q6_Q_vsetq_R(32), a, out);
}
// v rotated down by k chunks: chunk j of the result is chunk (j + k) % 4 of v.
inline HVX_Vector hvx_chunks_down(HVX_Vector v, int k) { return k ? Q6_V_vror_VR(v, 32 * k) : v; }

// History 3, 32 channels: the [c / 8][h][c % 8] state (three vectors x, chunk 3 g + h = group g, slot h)
// as one vector per slot (h[s], channel order), and back. Data movement only.
inline void conv_state3_split(const HVX_Vector (&x)[3], HVX_Vector (&h)[3]) {
    h[0] = hvx_pick_chunks(x[0], hvx_chunks_down(x[0], 2), x[1], hvx_chunks_down(x[2], 2));
    h[1] = hvx_pick_chunks(hvx_chunks_down(x[0], 1), hvx_chunks_down(x[1], 3), hvx_chunks_down(x[1], 1),
                           hvx_chunks_down(x[2], 3));
    h[2] = hvx_pick_chunks(hvx_chunks_down(x[0], 2), x[1], hvx_chunks_down(x[2], 2), x[2]);
}
inline void conv_state3_join(const HVX_Vector (&h)[3], HVX_Vector (&x)[3]) {
    x[0] = hvx_pick_chunks(h[0], hvx_chunks_down(h[1], 3), hvx_chunks_down(h[2], 2), hvx_chunks_down(h[0], 2));
    x[1] = hvx_pick_chunks(hvx_chunks_down(h[1], 1), h[2], h[0], hvx_chunks_down(h[1], 3));
    x[2] = hvx_pick_chunks(hvx_chunks_down(h[2], 2), hvx_chunks_down(h[0], 2), hvx_chunks_down(h[1], 1), h[2]);
}
// Four taps per channel, contiguous (weight[c][t]), 32 channels: tap t of every channel as one vector
// (two word deals of the four weight vectors). Data movement only.
inline void conv_taps4_split(const float *weight, HVX_Vector (&tap)[4]) {
    const auto *w = reinterpret_cast<const HVX_UVector *>(weight);
    const HVX_VectorPair low = Q6_W_vdeal_VVR(w[1], w[0], -4), high = Q6_W_vdeal_VVR(w[3], w[2], -4);
    const HVX_VectorPair even = Q6_W_vdeal_VVR(Q6_V_lo_W(high), Q6_V_lo_W(low), -4);
    const HVX_VectorPair odd = Q6_W_vdeal_VVR(Q6_V_hi_W(high), Q6_V_hi_W(low), -4);
    tap[0] = Q6_V_lo_W(even);
    tap[1] = Q6_V_lo_W(odd);
    tap[2] = Q6_V_hi_W(even);
    tap[3] = Q6_V_hi_W(odd);
}

template <int History, bool CurrentFirst, bool RoundProducts, bool RoundBeforeActivation, class X, class S, class W,
          class R>
inline bool gdn_conv_decode(const X *x_any, S *state_any, const W *weight_any, R *result_any, int64_t channels,
                            int64_t channel_stride, int64_t tap_stride, int64_t tokens = 1, int64_t x_token_stride = 0,
                            int64_t result_token_stride = 0) {
    using x_t = std::remove_cv_t<X>;
    using s_t = std::remove_cv_t<S>;
    using w_t = std::remove_cv_t<W>;
    using r_t = std::remove_cv_t<R>;
    if constexpr (!(std::is_same_v<x_t, float> && std::is_same_v<s_t, float> && std::is_same_v<w_t, float>
                    && std::is_same_v<r_t, float> && History > 0)) {
        return false;
    } else {
        if (channels % 32) return false;
        if (gdn_spec_verify_active() && tokens > 1) {
            gdn_spec_record_conv(x_any, state_any, channels, History, tokens, x_token_stride);
        }
#if defined(FTT_HEXAGON_HMX) && !defined(FTT_CONV_NO_DMA)
        if (tokens > 1 && channels % 128 == 0
            && gdn_conv_dma<History, CurrentFirst, RoundProducts, RoundBeforeActivation>(
                x_any, state_any, weight_any, result_any, channels, channel_stride, tap_stride, tokens, x_token_stride,
                result_token_stride))
            return true;
#endif
        struct job_t {
            const float *x;
            float *state;
            const float *weight;
            float *result;
            int64_t channel_stride, tap_stride, tokens, x_stride, r_stride;
            bool packed;  // taps [c][History + 1] contiguous: the permute path (History 3)
        } job{x_any, state_any, weight_any, result_any, channel_stride, tap_stride, tokens, x_token_stride,
              result_token_stride, History == 3 && channel_stride == History + 1 && tap_stride == 1};
        // Jobs of V 32-channel vectors (four when the channels allow): per
        // token the V chains are independent and interleave.
        auto run = [&job](auto width, int64_t begin, int64_t end) {
            constexpr int V = decltype(width)::value;
            for (int64_t block = begin; block < end; ++block) {
                const int64_t base = block * 32 * V;
                HVX_Vector tap[History + 1][V], past[History][V];
                if (gdn_spec_verify_active()) continue;
                if constexpr (History == 3) {
                    if (job.packed) {  // the state and the [c][4] taps by vector permutes
                        for (int v = 0; v < V; ++v) {
                            HVX_Vector x[3], h[3], t[4];
                            const auto *s = reinterpret_cast<const HVX_UVector *>(job.state + (base + 32 * v) * 3);
                            for (int i = 0; i < 3; ++i) x[i] = s[i];
                            conv_state3_split(x, h);
                            conv_taps4_split(job.weight + (base + 32 * v) * 4, t);
                            for (int i = 0; i < 3; ++i) past[i][v] = h[i];
                            for (int i = 0; i < 4; ++i) tap[i][v] = t[i];
                        }
                    }
                }
                if (!(History == 3 && job.packed)) {
                alignas(128) float history[History][32 * V];
                alignas(128) float taps[History + 1][32 * V];
                for (int g = 0; g < 4 * V; ++g)
                    for (int h = 0; h < History; ++h)
                        memcpy(&history[h][8 * g], job.state + ((base / 8 + g) * History + h) * 8, 32);
                for (int c = 0; c < 32 * V; ++c)
                    for (int t = 0; t <= History; ++t)
                        taps[t][c] = job.weight[(base + c) * job.channel_stride + t * job.tap_stride];
                for (int v = 0; v < V; ++v) {
                    for (int t = 0; t <= History; ++t) tap[t][v] = *reinterpret_cast<const HVX_Vector *>(&taps[t][32 * v]);
                    for (int h = 0; h < History; ++h) past[h][v] = *reinterpret_cast<const HVX_Vector *>(&history[h][32 * v]);
                }
                }
                for (int64_t token = 0; token < job.tokens; ++token) {
                    const float *const x = job.x + token * job.x_stride + base;
                    HVX_Vector current[V], acc[V];
                    for (int v = 0; v < V; ++v) current[v] = *reinterpret_cast<const HVX_UVector *>(x + 32 * v);
                    auto term = [&](HVX_Vector value, const HVX_Vector &weight) {
                        const HVX_Vector product = Q6_Vsf_vmpy_VsfVsf(value, weight);
                        return RoundProducts ? hvx_round_bf16(product) : product;
                    };
                    for (int v = 0; v < V; ++v) acc[v] = CurrentFirst ? term(current[v], tap[History][v]) : Q6_V_vzero();
                    for (int h = 0; h < History; ++h)
                        for (int v = 0; v < V; ++v) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], term(past[h][v], tap[h][v]));
                    for (int v = 0; v < V; ++v) {
                        if constexpr (!CurrentFirst) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], term(current[v], tap[History][v]));
                        if constexpr (RoundBeforeActivation) acc[v] = hvx_round_bf16(acc[v]);
                    }
                    hvx_silu_n(acc);
                    float *const out = job.result + token * job.r_stride + base;
                    for (int v = 0; v < V; ++v) *reinterpret_cast<HVX_UVector *>(out + 32 * v) = acc[v];
                    for (int v = 0; v < V; ++v) {
                        for (int h = 0; h + 1 < History; ++h) past[h][v] = past[h + 1][v];
                        past[History - 1][v] = current[v];
                    }
                }
                if (gdn_spec_verify_active()) continue;
                if constexpr (History == 3) {
                    if (job.packed) {
                        for (int v = 0; v < V; ++v) {
                            HVX_Vector x[3];
                            const HVX_Vector h[3] = {past[0][v], past[1][v], past[2][v]};
                            conv_state3_join(h, x);
                            auto *s = reinterpret_cast<HVX_UVector *>(job.state + (base + 32 * v) * 3);
                            for (int i = 0; i < 3; ++i) s[i] = x[i];
                        }
                        continue;
                    }
                }
                alignas(128) float history[History][32 * V];
                for (int v = 0; v < V; ++v)
                    for (int h = 0; h < History; ++h) *reinterpret_cast<HVX_Vector *>(&history[h][32 * v]) = past[h][v];
                for (int g = 0; g < 4 * V; ++g) {
                    float *group = job.state + (base / 8 + g) * History * 8;
                    for (int h = 0; h < History; ++h) memcpy(group + h * 8, &history[h][8 * g], 32);
                }
            }
        };
        if ((job.tokens > 1 || job.packed) && channels % 128 == 0)
            parallel_for(channels / 128, [&run](int64_t begin, int64_t end) { run(std::integral_constant<int, 4>{}, begin, end); });
        else
            parallel_for(channels / 32, [&run](int64_t begin, int64_t end) { run(std::integral_constant<int, 1>{}, begin, end); });
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
