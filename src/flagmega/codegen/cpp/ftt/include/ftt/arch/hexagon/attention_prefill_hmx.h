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

#if defined(FTT_ATTN_PROFILE)
struct attn_prof_stats {
    uint64_t qpack_us, s_us, pv_us, hmx_wait_us;
    uint64_t stage_us, sm_us, ou_us, wrk_wait_us, out_us;
};
inline attn_prof_stats g_attn_prof;
#endif

inline HVX_Vector hvx_sub_hf(HVX_Vector a, HVX_Vector b) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    return Q6_Vhf_vsub_VhfVhf(a, b);
#else
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_VhfVhf(a, b));
#endif
}

inline HVX_Vector hvx_add_hf(HVX_Vector a, HVX_Vector b) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    return Q6_Vhf_vadd_VhfVhf(a, b);
#else
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(a, b));
#endif
}

inline HVX_Vector hvx_mul_hf(HVX_Vector a, HVX_Vector b) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    return Q6_Vhf_vmpy_VhfVhf(a, b);
#else
    return Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(a, b));
#endif
}

// 2^x * 2^(-p_shift) in FP16 for x <= 0 (llama.cpp ggml-hexagon hvx_vec_exp2_neg_f16, MIT).
// On Hexagon v81, uses 10 fixed-point integer HVX ops (~2.6x faster than the 26-op Vqf16 polynomial!).
// Non-zero p_shift (e.g. 4 for kvlen > 2048) scales P & O by 2^(-p_shift) at zero extra instruction cost,
// preventing FP16 HMX O overflow at 8K-32K+ context while canceling identically in O / sum!
inline HVX_Vector hvx_exp2_f16(HVX_Vector x_v, int p_shift = 0) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    constexpr int16_t G0 = -12573, G1 = 15210, G2 = -2645;
    constexpr int32_t G2_PAIR = int32_t(uint32_t(uint16_t(G2)) * 0x00010001u);
    const HVX_Vector z   = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x_v, Q6_Vh_vsplat_R(0x7FFF)), Q6_Vh_vsplat_R(0x4E40));
    const HVX_Vector t   = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z, Q6_Vh_vsplat_R(0x2800)));
    const HVX_Vector rho = Q6_V_vand_VV(t, Q6_Vh_vsplat_R(0x03FF));
    const HVX_Vector r15 = Q6_Vh_vasl_VhR(rho, 5);
    HVX_Vector       r   = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15, G2_PAIR), Q6_Vh_vsplat_R(G1));
    r                    = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r, r15), Q6_Vh_vsplat_R(G0));
    const HVX_Vector b   = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(Q6_Vh_vsplat_R(0x6400), t), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r, rho));
    const HVX_Vector csc = Q6_Vh_vsplat_R(0x1400 - (p_shift << 10));
    return Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b, csc));
#else
    const HVX_Vector zero_v = Q6_V_vzero(), half_hf_v = Q6_Vh_vsplat_R(0x3800);
    x_v = Q6_Vhf_vmax_VhfVhf(Q6_Vh_vsplat_R(0xCE00), x_v);  // -24
    HVX_Vector x_minus_half = hvx_sub_hf(x_v, half_hf_v);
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
    const HVX_Vector ks = p_shift ? Q6_Vh_vsub_VhVh(k_v, Q6_Vh_vsplat_R(p_shift)) : k_v;
    HVX_Vector y_exp = Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y, 1), 11);
    y_exp = Q6_Vh_vadd_VhVh(ks, y_exp);
    HVX_VectorPred q_underflow = Q6_Q_vcmp_gt_VhVh(zero_v, y_exp);
    y = Q6_Vh_vaslacc_VhVhR(y, ks, 10);
    return Q6_V_vmux_QVV(q_underflow, zero_v, y);
#endif
}

// 4-vector lockstep 2^x * 2^(-p_shift) in FP16 for x <= 0: hides 100% of pipeline latency!
inline void hvx_exp2_f16_x4(HVX_Vector &x0, HVX_Vector &x1, HVX_Vector &x2, HVX_Vector &x3, int p_shift = 0) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    constexpr int16_t G0 = -12573, G1 = 15210, G2 = -2645;
    constexpr int32_t G2_PAIR = int32_t(uint32_t(uint16_t(G2)) * 0x00010001u);
    const HVX_Vector abs_m = Q6_Vh_vsplat_R(0x7FFF), cap = Q6_Vh_vsplat_R(0x4E40);
    const HVX_Vector c2800 = Q6_Vh_vsplat_R(0x2800), m3ff = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector vg1 = Q6_Vh_vsplat_R(G1), vg0 = Q6_Vh_vsplat_R(G0);
    const HVX_Vector c6400 = Q6_Vh_vsplat_R(0x6400);
    const HVX_Vector csc = Q6_Vh_vsplat_R(0x1400 - (p_shift << 10));
    const HVX_Vector z0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x0, abs_m), cap);
    const HVX_Vector z1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x1, abs_m), cap);
    const HVX_Vector z2 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x2, abs_m), cap);
    const HVX_Vector z3 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x3, abs_m), cap);
    const HVX_Vector t0 = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z0, c2800));
    const HVX_Vector t1 = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z1, c2800));
    const HVX_Vector t2 = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z2, c2800));
    const HVX_Vector t3 = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z3, c2800));
    const HVX_Vector rho0 = Q6_V_vand_VV(t0, m3ff), rho1 = Q6_V_vand_VV(t1, m3ff);
    const HVX_Vector rho2 = Q6_V_vand_VV(t2, m3ff), rho3 = Q6_V_vand_VV(t3, m3ff);
    const HVX_Vector r15_0 = Q6_Vh_vasl_VhR(rho0, 5), r15_1 = Q6_Vh_vasl_VhR(rho1, 5);
    const HVX_Vector r15_2 = Q6_Vh_vasl_VhR(rho2, 5), r15_3 = Q6_Vh_vasl_VhR(rho3, 5);
    HVX_Vector r0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_0, G2_PAIR), vg1);
    HVX_Vector r1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_1, G2_PAIR), vg1);
    HVX_Vector r2 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_2, G2_PAIR), vg1);
    HVX_Vector r3 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_3, G2_PAIR), vg1);
    r0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r0, r15_0), vg0);
    r1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r1, r15_1), vg0);
    r2 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r2, r15_2), vg0);
    r3 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r3, r15_3), vg0);
    const HVX_Vector b0 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(c6400, t0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r0, rho0));
    const HVX_Vector b1 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(c6400, t1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r1, rho1));
    const HVX_Vector b2 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(c6400, t2), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r2, rho2));
    const HVX_Vector b3 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(c6400, t3), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r3, rho3));
    x0 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b0, csc));
    x1 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b1, csc));
    x2 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b2, csc));
    x3 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b3, csc));
#else
    const HVX_Vector zero_v = Q6_V_vzero(), half_hf_v = Q6_Vh_vsplat_R(0x3800);
    const HVX_Vector m24 = Q6_Vh_vsplat_R(0xCE00);
    const HVX_Vector c0 = Q6_Vqf16_vadd_VhfVhf(Q6_Vh_vsplat_R(0x090c), zero_v);
    const HVX_Vector c1 = Q6_Vh_vsplat_R(0x157d), c2 = Q6_Vh_vsplat_R(0x20ed),
                     c3 = Q6_Vh_vsplat_R(0x2b1b), c4 = Q6_Vh_vsplat_R(0x33b0),
                     c5 = Q6_Vh_vsplat_R(0x398c), c6 = Q6_Vh_vsplat_R(0x3c00);
    x0 = Q6_Vhf_vmax_VhfVhf(m24, x0); x1 = Q6_Vhf_vmax_VhfVhf(m24, x1);
    x2 = Q6_Vhf_vmax_VhfVhf(m24, x2); x3 = Q6_Vhf_vmax_VhfVhf(m24, x3);
    const HVX_Vector k0 = Q6_Vh_equals_Vhf(hvx_sub_hf(x0, half_hf_v));
    const HVX_Vector k1 = Q6_Vh_equals_Vhf(hvx_sub_hf(x1, half_hf_v));
    const HVX_Vector k2 = Q6_Vh_equals_Vhf(hvx_sub_hf(x2, half_hf_v));
    const HVX_Vector k3 = Q6_Vh_equals_Vhf(hvx_sub_hf(x3, half_hf_v));
    const HVX_Vector q0 = Q6_Vqf16_vsub_VhfVhf(x0, Q6_Vhf_equals_Vh(k0));
    const HVX_Vector q1 = Q6_Vqf16_vsub_VhfVhf(x1, Q6_Vhf_equals_Vh(k1));
    const HVX_Vector q2 = Q6_Vqf16_vsub_VhfVhf(x2, Q6_Vhf_equals_Vh(k2));
    const HVX_Vector q3 = Q6_Vqf16_vsub_VhfVhf(x3, Q6_Vhf_equals_Vh(k3));
    HVX_Vector y0 = Q6_Vqf16_vmpy_Vqf16Vqf16(c0, q0), y1 = Q6_Vqf16_vmpy_Vqf16Vqf16(c0, q1);
    HVX_Vector y2 = Q6_Vqf16_vmpy_Vqf16Vqf16(c0, q2), y3 = Q6_Vqf16_vmpy_Vqf16Vqf16(c0, q3);
    y0 = Q6_Vqf16_vadd_Vqf16Vhf(y0, c1); y1 = Q6_Vqf16_vadd_Vqf16Vhf(y1, c1);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(y2, c1); y3 = Q6_Vqf16_vadd_Vqf16Vhf(y3, c1);
    y0 = Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0); y1 = Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1);
    y2 = Q6_Vqf16_vmpy_Vqf16Vqf16(y2, q2); y3 = Q6_Vqf16_vmpy_Vqf16Vqf16(y3, q3);
    y0 = Q6_Vqf16_vadd_Vqf16Vhf(y0, c2); y1 = Q6_Vqf16_vadd_Vqf16Vhf(y1, c2);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(y2, c2); y3 = Q6_Vqf16_vadd_Vqf16Vhf(y3, c2);
    y0 = Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0); y1 = Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1);
    y2 = Q6_Vqf16_vmpy_Vqf16Vqf16(y2, q2); y3 = Q6_Vqf16_vmpy_Vqf16Vqf16(y3, q3);
    y0 = Q6_Vqf16_vadd_Vqf16Vhf(y0, c3); y1 = Q6_Vqf16_vadd_Vqf16Vhf(y1, c3);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(y2, c3); y3 = Q6_Vqf16_vadd_Vqf16Vhf(y3, c3);
    y0 = Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0); y1 = Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1);
    y2 = Q6_Vqf16_vmpy_Vqf16Vqf16(y2, q2); y3 = Q6_Vqf16_vmpy_Vqf16Vqf16(y3, q3);
    y0 = Q6_Vqf16_vadd_Vqf16Vhf(y0, c4); y1 = Q6_Vqf16_vadd_Vqf16Vhf(y1, c4);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(y2, c4); y3 = Q6_Vqf16_vadd_Vqf16Vhf(y3, c4);
    y0 = Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0); y1 = Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1);
    y2 = Q6_Vqf16_vmpy_Vqf16Vqf16(y2, q2); y3 = Q6_Vqf16_vmpy_Vqf16Vqf16(y3, q3);
    y0 = Q6_Vqf16_vadd_Vqf16Vhf(y0, c5); y1 = Q6_Vqf16_vadd_Vqf16Vhf(y1, c5);
    y2 = Q6_Vqf16_vadd_Vqf16Vhf(y2, c5); y3 = Q6_Vqf16_vadd_Vqf16Vhf(y3, c5);
    y0 = Q6_Vqf16_vmpy_Vqf16Vqf16(y0, q0); y1 = Q6_Vqf16_vmpy_Vqf16Vqf16(y1, q1);
    y2 = Q6_Vqf16_vmpy_Vqf16Vqf16(y2, q2); y3 = Q6_Vqf16_vmpy_Vqf16Vqf16(y3, q3);
    y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(y0, c6));
    y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(y1, c6));
    y2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(y2, c6));
    y3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vhf(y3, c6));
    const HVX_Vector sh = Q6_Vh_vsplat_R(p_shift);
    const HVX_Vector ks0 = p_shift ? Q6_Vh_vsub_VhVh(k0, sh) : k0;
    const HVX_Vector ks1 = p_shift ? Q6_Vh_vsub_VhVh(k1, sh) : k1;
    const HVX_Vector ks2 = p_shift ? Q6_Vh_vsub_VhVh(k2, sh) : k2;
    const HVX_Vector ks3 = p_shift ? Q6_Vh_vsub_VhVh(k3, sh) : k3;
    const HVX_Vector e0 = Q6_Vh_vadd_VhVh(ks0, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y0, 1), 11));
    const HVX_Vector e1 = Q6_Vh_vadd_VhVh(ks1, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y1, 1), 11));
    const HVX_Vector e2 = Q6_Vh_vadd_VhVh(ks2, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y2, 1), 11));
    const HVX_Vector e3 = Q6_Vh_vadd_VhVh(ks3, Q6_Vuh_vlsr_VuhR(Q6_Vh_vasl_VhR(y3, 1), 11));
    x0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, e0), zero_v, Q6_Vh_vaslacc_VhVhR(y0, ks0, 10));
    x1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, e1), zero_v, Q6_Vh_vaslacc_VhVhR(y1, ks1, 10));
    x2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, e2), zero_v, Q6_Vh_vaslacc_VhVhR(y2, ks2, 10));
    x3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero_v, e3), zero_v, Q6_Vh_vaslacc_VhVhR(y3, ks3, 10));
#endif
}

// 2-vector lockstep 2^x * 2^(-p_shift) in FP16 for x <= 0 (used for NKT=14 / NKT=7 tail tiles).
inline void hvx_exp2_f16_x2(HVX_Vector &x0, HVX_Vector &x1, int p_shift = 0) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
    constexpr int16_t G0 = -12573, G1 = 15210, G2 = -2645;
    constexpr int32_t G2_PAIR = int32_t(uint32_t(uint16_t(G2)) * 0x00010001u);
    const HVX_Vector abs_m = Q6_Vh_vsplat_R(0x7FFF), cap = Q6_Vh_vsplat_R(0x4E40);
    const HVX_Vector c2800 = Q6_Vh_vsplat_R(0x2800), m3ff = Q6_Vh_vsplat_R(0x03FF);
    const HVX_Vector vg1 = Q6_Vh_vsplat_R(G1), vg0 = Q6_Vh_vsplat_R(G0);
    const HVX_Vector c6400 = Q6_Vh_vsplat_R(0x6400);
    const HVX_Vector csc = Q6_Vh_vsplat_R(0x1400 - (p_shift << 10));
    const HVX_Vector z0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x0, abs_m), cap);
    const HVX_Vector z1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x1, abs_m), cap);
    const HVX_Vector t0 = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z0, c2800));
    const HVX_Vector t1 = Q6_Vh_equals_Vhf_rnd(Q6_Vh_vadd_VhVh(z1, c2800));
    const HVX_Vector rho0 = Q6_V_vand_VV(t0, m3ff), rho1 = Q6_V_vand_VV(t1, m3ff);
    const HVX_Vector r15_0 = Q6_Vh_vasl_VhR(rho0, 5), r15_1 = Q6_Vh_vasl_VhR(rho1, 5);
    HVX_Vector r0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_0, G2_PAIR), vg1);
    HVX_Vector r1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_1, G2_PAIR), vg1);
    r0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r0, r15_0), vg0);
    r1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(r1, r15_1), vg0);
    const HVX_Vector b0 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(c6400, t0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r0, rho0));
    const HVX_Vector b1 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(c6400, t1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(r1, rho1));
    x0 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b0, csc));
    x1 = Q6_Vhf_equals_Wqf32(Q6_Wqf32_vmpy_VhfVhf(b1, csc));
#else
    x0 = hvx_exp2_f16(x0, p_shift);
    x1 = hvx_exp2_f16(x1, p_shift);
#endif
}

// vdelta control to replicate bytes 0..3 (one 32-bit word = two interleaved FP16 halves) across all 32 words.
alignas(128) inline constexpr uint8_t k_repl4_tbl[128] = {
    0x00,0x00,0x00,0x00, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x10,0x10,0x10,0x10, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x20,0x20,0x20,0x20, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x10,0x10,0x10,0x10, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x40,0x40,0x40,0x40, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x10,0x10,0x10,0x10, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x20,0x20,0x20,0x20, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
    0x10,0x10,0x10,0x10, 0x04,0x04,0x04,0x04, 0x08,0x08,0x08,0x08, 0x04,0x04,0x04,0x04,
};

// Pure-HVX Q6_vscatter_QRMVhV diagonal offsets for a 32x32 FP16 interleaved HMX tile:
// row 2i -> byte 136*i, row 2i+1 -> byte 136*i + 6 (zero scalar VTCM writes, 100% HMX-coherent!).
alignas(128) inline constexpr int16_t k_diag_scatter_off[64] = {
     0 * 136,  0 * 136 + 6,  1 * 136,  1 * 136 + 6,  2 * 136,  2 * 136 + 6,  3 * 136,  3 * 136 + 6,
     4 * 136,  4 * 136 + 6,  5 * 136,  5 * 136 + 6,  6 * 136,  6 * 136 + 6,  7 * 136,  7 * 136 + 6,
     8 * 136,  8 * 136 + 6,  9 * 136,  9 * 136 + 6, 10 * 136, 10 * 136 + 6, 11 * 136, 11 * 136 + 6,
    12 * 136, 12 * 136 + 6, 13 * 136, 13 * 136 + 6, 14 * 136, 14 * 136 + 6, 15 * 136, 15 * 136 + 6,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
};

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

// Zero-stack 5-stage register-resident transpose of 32 x 64 FP16 rows into two contiguous 32 x 32 HMX K tiles.
// Processes 8 rows at a time in 8 HVX registers (-4, -8, -16 -> k0/k1), then combines in-place (-32, -64):
// eliminates the 8 KB stack frame and ~320 stack spill/reload ops per tile of transpose32(r)!
template <class RowPtr>
inline void transpose32_k_pair(RowPtr row_ptr, HVX_Vector *__restrict k0, HVX_Vector *__restrict k1) {
    for (unsigned g = 0; g < 4; ++g) {
        const unsigned base = 8 * g;
        HVX_Vector r0 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 0));
        HVX_Vector r1 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 1));
        HVX_Vector r2 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 2));
        HVX_Vector r3 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 3));
        HVX_Vector r4 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 4));
        HVX_Vector r5 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 5));
        HVX_Vector r6 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 6));
        HVX_Vector r7 = *reinterpret_cast<const HVX_UVector *>(row_ptr(base + 7));

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
        HVX_VectorPair p45 = Q6_W_vshuff_VVR(r5, r4, -4);
        HVX_VectorPair p67 = Q6_W_vshuff_VVR(r7, r6, -4);
        r0 = Q6_V_lo_W(p01); r1 = Q6_V_hi_W(p01);
        r2 = Q6_V_lo_W(p23); r3 = Q6_V_hi_W(p23);
        r4 = Q6_V_lo_W(p45); r5 = Q6_V_hi_W(p45);
        r6 = Q6_V_lo_W(p67); r7 = Q6_V_hi_W(p67);

        HVX_VectorPair p02 = Q6_W_vshuff_VVR(r2, r0, -8);
        HVX_VectorPair p13 = Q6_W_vshuff_VVR(r3, r1, -8);
        HVX_VectorPair p46 = Q6_W_vshuff_VVR(r6, r4, -8);
        HVX_VectorPair p57 = Q6_W_vshuff_VVR(r7, r5, -8);
        r0 = Q6_V_lo_W(p02); r2 = Q6_V_hi_W(p02);
        r1 = Q6_V_lo_W(p13); r3 = Q6_V_hi_W(p13);
        r4 = Q6_V_lo_W(p46); r6 = Q6_V_hi_W(p46);
        r5 = Q6_V_lo_W(p57); r7 = Q6_V_hi_W(p57);

        HVX_VectorPair p04 = Q6_W_vshuff_VVR(r4, r0, -16);
        HVX_VectorPair p15 = Q6_W_vshuff_VVR(r5, r1, -16);
        HVX_VectorPair p26 = Q6_W_vshuff_VVR(r6, r2, -16);
        HVX_VectorPair p37 = Q6_W_vshuff_VVR(r7, r3, -16);

        k0[0 + g] = Q6_V_lo_W(p04); k0[4 + g] = Q6_V_hi_W(p04);
        k1[0 + g] = Q6_V_lo_W(p15); k1[4 + g] = Q6_V_hi_W(p15);
        k0[8 + g] = Q6_V_lo_W(p26); k0[12 + g] = Q6_V_hi_W(p26);
        k1[8 + g] = Q6_V_lo_W(p37); k1[12 + g] = Q6_V_hi_W(p37);
    }
    for (unsigned t = 0; t < 2; ++t) {
        HVX_Vector *__restrict dst = t ? k1 : k0;
        for (unsigned p0 = 0; p0 < 16; p0 += 4) {
            const HVX_Vector a = dst[p0 + 0], b = dst[p0 + 1], c = dst[p0 + 2], d = dst[p0 + 3];
            const HVX_VectorPair pab = Q6_W_vshuff_VVR(b, a, -32);
            const HVX_VectorPair pcd = Q6_W_vshuff_VVR(d, c, -32);
            const HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
            const HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
            dst[p0 + 0] = Q6_V_lo_W(out0);
            dst[p0 + 1] = Q6_V_hi_W(out0);
            dst[p0 + 2] = Q6_V_lo_W(out1);
            dst[p0 + 3] = Q6_V_hi_W(out1);
        }
    }
}

// Keys [first, first + 32 * tiles) of one KV head into K tiles kdst[j][HeadDim / 32]
// and V tiles vdst[HeadDim / 32][NKT] (rows past `limit` are copied as they are:
// the softmax masks them).
template <int HeadDim, unsigned NKT_V = NKT, class KeyRow>
inline void stage_tiles(KeyRow key_row, int64_t value_offset, int64_t first, unsigned j_begin, unsigned j_end,
                        uint8_t *kdst, uint8_t *vdst) {
    constexpr unsigned DT = HeadDim / 32;
    for (unsigned j = j_begin; j < j_end; ++j) {
        const _Float16 *rows[32];
        for (unsigned c = 0; c < 32; ++c) rows[c] = key_row(first + 32 * j + c);
        for (unsigned m = 0; m < DT / 2; ++m) {  // 64 dimensions: tiles 2m and 2m + 1
            HVX_Vector *k0 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m) * TILE);
            HVX_Vector *k1 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m + 1) * TILE);
            transpose32_k_pair([&](unsigned c) { return rows[c] + 64 * m; }, k0, k1);
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m) * NKT_V + j) * TILE);
            HVX_Vector *v1 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m + 1) * NKT_V + j) * TILE);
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
                                        unsigned src_stride, bool bypass = false, unsigned nrows = 32u) {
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
    if (src_stride == row_bytes && nrows * row_bytes <= 0xffffu) {
        // Contiguous 1D linear UDMA burst (8 KB / 16 KB) under Head-Major paged KV layout!
        const unsigned total_bytes = nrows * row_bytes;
        x->row_size = total_bytes;
        x->nrows = 1;
        x->src_stride = total_bytes;
        x->dst_stride = total_bytes;
    } else {
        x->row_size = row_bytes;
        x->nrows = nrows;
        x->src_stride = src_stride;
        x->dst_stride = row_bytes;
    }
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

// stage_tiles with the evenly strided tiles' K and V rows brought into `stage` (2 x 32 rows of HeadDim
// halves per tile) by UDMA first; the same tiles written.
template <int HeadDim, unsigned NKT_V = NKT, class KeyRow>
inline void stage_tiles_dma(KeyRow key_row, int64_t value_offset, int64_t first, unsigned j_begin, unsigned j_end,
                            uint8_t *kdst, uint8_t *vdst, uint8_t *stage, udma_ring &ring, bool bypass = false) {
    constexpr unsigned DT = HeadDim / 32;
    constexpr unsigned row_bytes = HeadDim * 2;
    bool staged[NKT_V];
    udma_descriptor *dk[NKT_V], *dv[NKT_V];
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
            HVX_Vector *k0 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m) * TILE);
            HVX_Vector *k1 = reinterpret_cast<HVX_Vector *>(kdst + (j * DT + 2 * m + 1) * TILE);
            transpose32_k_pair([&](unsigned c) { return rows[c] + 64 * m; }, k0, k1);
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m) * NKT_V + j) * TILE);
            HVX_Vector *v1 = reinterpret_cast<HVX_Vector *>(vdst + ((2 * m + 1) * NKT_V + j) * TILE);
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
template <int HeadDim, bool SoftmaxF16 = false, unsigned NKT_V = attention_prefill::NKT,
          class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx_impl(QueryAt query_at, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                       int64_t value_offset, int64_t position, int64_t tokens, int64_t q_heads,
                                       int64_t kv_heads, float scale) {
    using namespace attention_prefill;
    constexpr unsigned NKT = NKT_V;
    constexpr unsigned BC = NKT * 32;
    constexpr unsigned DT = HeadDim / 32;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const hmx_w8a8::attn_combine_arm_t combine_arm_saved = hmx_w8a8::g_attn_combine_arm;
    hmx_w8a8::g_attn_combine_arm.armed = false;
    hmx_w8a8::g_attn_combine_arm.consumed = false;
#endif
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
    const uint32_t q_part = 0, s_part = 4 * DT * TILE;
    // SoftmaxF16 (pipelined): pure-HVX Q6_vscatter_QRMVhV + HMX-fused O = diag(c) * O_prev + P * V in FP16 ping-pong!
    //   [Q 4*DT][S 4*NKT][O_ping 4*DT FP16][O_pong 4*DT FP16][D_diag 4 FP16][m_vec[4] l_vec[4] c_vec[4] 2KB]
    //   (D=128: 170 KB vs 240 KB; D=256: 266 KB vs 448 KB; ZERO ou_b HVX kernel; ZERO scalar VTCM accesses!)
    // Non-SoftmaxF16: [Q 4*DT][S 4*NKT][PV 4*DT FP16][O 4*DT FP32][m_vec[4] l_vec[4] c_vec[4] 2KB]
#if !defined(FTT_ATTN_NO_PIPE)
    constexpr bool fused_hmx_o = SoftmaxF16;
#else
    constexpr bool fused_hmx_o = false;
#endif
    const uint32_t pv_part = s_part + 4 * NKT * TILE;  // also O_ping when fused_hmx_o
    const uint32_t o_part = pv_part + 4 * DT * TILE;   // O_pong (FP16) when fused_hmx_o, else O (FP32)
    const uint32_t d_part = o_part + (fused_hmx_o ? (4 * DT * TILE) : (4 * DT * 32 * 128));
    const uint32_t m_part = d_part + (fused_hmx_o ? (4 * TILE) : 0u);
    // 12 HVX vectors (m_vec[4], l_vec[4], c_vec[4]) = 1536 B rounded to 2 KB: 100% pure-HVX VTCM (ZERO scalar L1D hazard!)
    const uint32_t m_part_bytes = 2048u;
    const uint32_t group_bytes = m_part + m_part_bytes;
    const int64_t groups = (tokens + group - 1) / group;
    const int64_t gqa_passes = (q_heads / kv_heads) >> hpk_shift;
    const int64_t total_groups = gqa_passes * groups;  // share staged KV blocks across all query heads of one KV head!
    if (g_off + group_bytes > hmx_vtcm_bytes) return false;
    // Per pool part a stage of ceil(NKT / max(1, pool_parts - 1)) key tiles' K and V rows at the top of VTCM.
    const unsigned max_stage_tiles = (pool_parts > 1) ? ((NKT + pool_parts - 2) / (pool_parts - 1)) : NKT;
    const uint64_t stage_part = uint64_t(max_stage_tiles) * 2 * 32 * HeadDim * 2;
    bool fuse_combine = false;
    bool fuse_combine_fp16_ddr = false;
    float *combine_dst = nullptr;
    uint32_t eff_vtcm_bytes = hmx_vtcm_bytes;
    uint32_t o_fp16_off = hmx_vtcm_bytes;
    bool q_rot_in_vtcm = false;
    uint32_t q_rot_vtcm_off = 0u;
    const float *const q_base0 = (tokens > 0 && q_heads > 0) ? query_at(0) : nullptr;
    const bool q_contig = q_base0
        && (tokens * q_heads <= 1 || query_at(1) == q_base0 + HeadDim)
        && (tokens * q_heads <= 1 || query_at(tokens * q_heads - 1) == q_base0 + (tokens * q_heads - 1) * HeadDim);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const uint64_t pre_gen_qrot = g_hmx_acquire_gen;
    if constexpr (fused_hmx_o) {
        if (combine_arm_saved.armed) {
            const int64_t cols = q_heads * HeadDim;
            if (combine_arm_saved.write_fp16_ddr) {
                if (combine_arm_saved.rows == tokens && combine_arm_saved.cols == cols
                    && tokens >= 128 && (tokens % 64) == 0 && cols >= 64 && (cols % 64) == 0) {
                    fuse_combine_fp16_ddr = true;
                    combine_dst = combine_arm_saved.dst;
                }
            } else {
                const uint32_t o_bytes = (uint32_t(uint64_t(tokens) * uint64_t(cols) * 2ull) + 2047u) & ~2047u;
                const uint32_t act_b = (uint32_t(tokens / 64) * uint32_t(cols / 32) * hmx_w8a8::ACT_TILE_BYTES + 2047u) & ~2047u;
                const uint32_t da_b = (uint32_t(tokens * 4) + 2047u) & ~2047u;
                if (combine_arm_saved.skip_ddr_write && !combine_arm_saved.use_fwht
                    && combine_arm_saved.rows == tokens && combine_arm_saved.cols == cols
                    && tokens >= 128 && (tokens % 64) == 0 && cols >= 64 && (cols % 64) == 0
                    && cols <= int64_t(hmx_w8a8::KGROUP)
                    && o_bytes < hmx_vtcm_bytes
                    && (hmx_vtcm_bytes - o_bytes) >= act_b + da_b
                    && g_off + uint64_t(groups) * group_bytes + pool_parts * stage_part <= (hmx_vtcm_bytes - o_bytes)) {
                    fuse_combine = true;
                    combine_dst = combine_arm_saved.dst;
                    o_fp16_off = hmx_vtcm_bytes - o_bytes;
                    eff_vtcm_bytes = o_fp16_off;
                }
            }
        }
    }
    if (q_contig && hmx_w8a8::g_q_rot_vtcm.valid && hmx_w8a8::g_q_rot_vtcm.gen == pre_gen_qrot
        && hmx_w8a8::g_q_rot_vtcm.q_ptr == q_base0
        && hmx_w8a8::g_q_rot_vtcm.tokens == tokens && hmx_w8a8::g_q_rot_vtcm.cols == q_heads * HeadDim
        && hmx_w8a8::g_q_rot_vtcm.vtcm_off <= eff_vtcm_bytes
        && g_off + uint64_t(groups) * group_bytes + pool_parts * stage_part <= hmx_w8a8::g_q_rot_vtcm.vtcm_off) {
        q_rot_in_vtcm = true;
        q_rot_vtcm_off = hmx_w8a8::g_q_rot_vtcm.vtcm_off;
        eff_vtcm_bytes = q_rot_vtcm_off;
    }
    hmx_w8a8::g_q_rot_vtcm.valid = false;
#endif
    int64_t set = (eff_vtcm_bytes - g_off) / group_bytes < total_groups
        ? (eff_vtcm_bytes - g_off) / group_bytes : total_groups;
    bool use_stage = false;
#if !defined(FTT_ATTN_NO_STAGE)
    // Reserve UDMA stage area whenever at least one full token-group pass fits alongside it.
    if (g_off + uint64_t(groups) * group_bytes + pool_parts * stage_part <= eff_vtcm_bytes) {
        const int64_t set_with_stage = int64_t((eff_vtcm_bytes - g_off - pool_parts * stage_part) / group_bytes);
        if (set > set_with_stage) set = set_with_stage;
        use_stage = true;
    } else {
        use_stage = g_off + uint64_t(set) * group_bytes + pool_parts * stage_part <= eff_vtcm_bytes;
    }
#endif
    if (set < total_groups && set > 0) {
        const int64_t n_passes = (total_groups + set - 1) / set;
        set = (total_groups + n_passes - 1) / n_passes;  // balance multi-pass VTCM sets evenly
    }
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
    const int p_shift = (fused_hmx_o && kvlen > 2048) ? 4 : 0;  // 16x FP16 O headroom at 4K-32K+ context!
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b),
                     minus = hvx_f32(-1e30f), floor_arg = hvx_f32(-87.0f);
    // Per-head adaptive power-of-2 Q pre-scaling prevents FP16 HMX Q*K^T overflow on no-QK-norm models
    // (e.g., MiniCPM5-15B deep layers where |K| reaches ~840) without degrading normal heads.
    // Under SoftmaxF16, pre-multiply Q by log2(e) so S = Q*K^T is already in base-2 (eliminates 8 vmpy/row-pair in sm_b!).
    constexpr float kLog2E = 1.44269504088896341f;
    constexpr float kLn2 = 0.69314718055994531f;
    const bool use_f16_sm = SoftmaxF16;
    float head_q_pre[256];
    float head_post_scale[256];
    bool any_downscaled = false;
    // Token-major parallel scan of Q for per-head max|Q| — or O(1) handoff from qkv_rope_with_cache!
    const bool q_in_fp16 =
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        q_rot_in_vtcm || (q_contig && hmx_w8a8::fp16_buf_consume(q_base0, tokens, q_heads * HeadDim));
#else
        false;
#endif
    const uint64_t q_total_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * (q_in_fp16 ? 2ull : 4ull);
    {
        const float q_base = use_f16_sm ? (scale * kLog2E) : scale;
        const float q_thresh = use_f16_sm ? (0.25f * kLog2E) : 0.25f;
        const int64_t qh_cap = q_heads < 256 ? q_heads : 256;
        const bool q_udma_clean =
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            q_rot_in_vtcm || (q_contig && hmx_w8a8::ddr_bypass_is_clean(q_base0, q_total_bytes));
#else
            false;
#endif
        const bool hit_qmax = q_contig && g_q_max_board.valid
            && g_q_max_board.q_ptr == q_base0 && g_q_max_board.tokens == tokens
            && g_q_max_board.q_heads == q_heads && g_q_max_board.head_dim == HeadDim
            && (q_udma_clean || (!q_in_fp16 && g_q_max_board.sig == q_max_quick_sig(q_base0, tokens * q_heads * HeadDim)));
        g_q_max_board.valid = false;
        if (hit_qmax) {
            for (int64_t h = 0; h < qh_cap; ++h) {
                float qm = g_q_max_board.head_max[h];
                float qp = q_base, ps = 1.0f;
                while (qm * qp > q_thresh && ps < 16384.0f) { qp *= 0.5f; ps *= 2.0f; }
                head_q_pre[h] = qp;
                head_post_scale[h] = ps;
                if (ps != 1.0f) any_downscaled = true;
            }
        } else {
            const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
            const HVX_Vector abs_hf = Q6_Vh_vsplat_R(0x7fff);
            alignas(64) float part_qm[pool_parts][256];
            auto scan_q = [&](unsigned part, unsigned parts) {
                const int64_t t_beg = tokens * part / parts;
                const int64_t t_end = tokens * (part + 1) / parts;
                HVX_Vector vmx[64];  // up to 64 heads in registers (Qwen3-1.7B=16, Qwen3.5-4B=16, MiniCPM5=32!)
                const int64_t qh_reg = qh_cap < 64 ? qh_cap : 64;
                for (int64_t h = 0; h < qh_reg; ++h) vmx[h] = Q6_V_vzero();
                if (q_in_fp16) {
                    const _Float16 *qh_base = reinterpret_cast<const _Float16 *>(q_base0);
                    for (int64_t t = t_beg; t < t_end; ++t) {
                        const int64_t base_s = t * q_heads;
                        for (int64_t h = 0; h < qh_reg; ++h) {
                            const _Float16 *qp = qh_base + (base_s + h) * HeadDim;
                            HVX_Vector m = vmx[h];
                            for (unsigned d = 0; d < DT / 2; ++d)
                                m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(qp + d * 64), abs_hf));
                            vmx[h] = m;
                        }
                    }
                    for (int64_t h = 0; h < qh_reg; ++h) {
                        HVX_Vector m = vmx[h];
                        for (int sh = 64; sh >= 2; sh >>= 1) m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, sh));
                        uint16_t h16 = uint16_t(Q6_R_vextract_VR(m, 0) & 0xffff);
                        _Float16 hf; memcpy(&hf, &h16, 2);
                        part_qm[part][h] = float(hf);
                    }
                    for (int64_t h = qh_reg; h < qh_cap; ++h) {
                        HVX_Vector m = Q6_V_vzero();
                        for (int64_t t = t_beg; t < t_end; ++t) {
                            const _Float16 *qp = qh_base + (t * q_heads + h) * HeadDim;
                            for (unsigned d = 0; d < DT / 2; ++d)
                                m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(qp + d * 64), abs_hf));
                        }
                        for (int sh = 64; sh >= 2; sh >>= 1) m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, sh));
                        uint16_t h16 = uint16_t(Q6_R_vextract_VR(m, 0) & 0xffff);
                        _Float16 hf; memcpy(&hf, &h16, 2);
                        part_qm[part][h] = float(hf);
                    }
                    return;
                }
                const uint64_t tok_bytes = uint64_t(q_heads) * HeadDim * 4;
                for (int64_t t = t_beg; t < t_end; ++t) {
                    if (t + 2 < t_end && tok_bytes <= 0xffff) {
                        Q6_l2fetch_AP(const_cast<float *>(query_at((t + 2) * q_heads)), (tok_bytes << 32) | (tok_bytes << 16) | 1u);
                    }
                    const int64_t base_s = t * q_heads;
                    for (int64_t h = 0; h < qh_reg; ++h) {
                        const float *qp = query_at(base_s + h);
                        HVX_Vector m = vmx[h];
                        for (unsigned d = 0; d < DT; ++d)
                            m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(qp + d * 32), abs_mask));
                        vmx[h] = m;
                    }
                }
                for (int64_t h = 0; h < qh_reg; ++h) {
                    HVX_Vector m = vmx[h];
                    for (int sh = 64; sh >= 4; sh >>= 1) m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, sh));
                    part_qm[part][h] = lane0(m);
                }
                for (int64_t h = qh_reg; h < qh_cap; ++h) {
                    HVX_Vector m = Q6_V_vzero();
                    for (int64_t t = t_beg; t < t_end; ++t) {
                        const float *qp = query_at(t * q_heads + h);
                        for (unsigned d = 0; d < DT; ++d)
                            m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(qp + d * 32), abs_mask));
                    }
                    for (int sh = 64; sh >= 4; sh >>= 1) m = Q6_Vsf_vmax_VsfVsf(m, Q6_V_vror_VR(m, sh));
                    part_qm[part][h] = lane0(m);
                }
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(scan_q) *>(o))(p, ps); }, &scan_q);
            for (int64_t h = 0; h < qh_cap; ++h) {
                float qm = 0.0f;
                for (unsigned p = 0; p < pool_parts; ++p)
                    if (part_qm[p][h] > qm) qm = part_qm[p][h];
                float qp = q_base;
                float ps = 1.0f;
                while (qm * qp > q_thresh && ps < 16384.0f) {
                    qp *= 0.5f;
                    ps *= 2.0f;
                }
                head_q_pre[h] = qp;
                head_post_scale[h] = ps;
                if (ps != 1.0f) any_downscaled = true;
            }
        }
    }
    const HVX_Vector vscale = hvx_f32(1.0f);
    // Flush L2 only if Q or KV cache isn't already clean in DDR from UDMA dst_bypass=1!
    const bool use_stage_bypass = use_stage
        && (uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 4ull >= 1024ull * 1024ull);
    if (use_stage_bypass) {
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        const bool q_clean = q_rot_in_vtcm || (q_contig && hmx_w8a8::ddr_bypass_is_clean(q_base0, q_total_bytes));
        if (!(q_clean && hmx_w8a8::g_kv_udma_clean)) {
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
            hmx_w8a8::l2_dirty_clear_all();
            if (q_contig && !q_rot_in_vtcm)
                hmx_w8a8::ddr_bypass_mark_clean(q_base0, q_total_bytes);
        }
#else
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
#endif
    }
    const uint32_t q_tile_bytes = uint32_t(32u * HeadDim * (q_in_fp16 ? 2u : 4u));
    const bool use_q_udma = !q_rot_in_vtcm && use_stage_bypass && q_contig
        && (uint64_t(q_heads) * HeadDim * (q_in_fp16 ? 2ull : 4ull) <= 0xffffull)
        && (uint64_t(pool_parts) * 2ull * q_tile_bytes <= uint64_t(kv_slots) * kv_slot);
    auto visible = [&](int64_t g_idx) {  // keys the group's last token sees, exclusive
        const int64_t tg = g_idx % groups;
        const int64_t hi = position + tg * group + group;
        return hi > kvlen ? kvlen : hi;
    };
    bool ran_persistent_kh = false;
#if !defined(FTT_ATTN_NO_PIPE)
    if constexpr (fused_hmx_o) {
        int64_t hi_all = 0;
        for (int64_t gi = 0; gi < total_groups; ++gi) {
            const int64_t h = visible(gi);
            if (h > hi_all) hi_all = h;
        }
        const int64_t nblocks_all = (hi_all + BC - 1) / BC;
        const unsigned total_tiles_all = unsigned(total_groups * 4);
        if (set >= total_groups && total_groups >= 2 && pool_parts >= 2
            && total_tiles_all <= 256u && nblocks_all >= 1 && nblocks_all <= 256 && use_f16_sm) {
            // Persistent single parallel_parts + single hmx_lock across ALL kv_heads (eliminates 31 pool wakeups
            // and 7 hmx_lock/unlock calls per layer on 1.7B, and 15 pool wakeups + 3 locks per layer on 4B!).
            ran_persistent_kh = true;
            const bool acc_use_nt = (uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 4ull > 2ull * 1024ull * 1024ull);
            auto tg_of = [&](int64_t g_idx) { return g_idx % groups; };
            auto nk_b = [&](int64_t b, int64_t g) -> unsigned {
                const int64_t hi = visible(g), k0 = b * BC;
                if (k0 >= hi) return 0;
                return unsigned((hi - k0 + 31) / 32 < NKT ? (hi - k0 + 31) / 32 : NKT);
            };
            auto nkset_b = [&](int64_t b) -> unsigned {
                const int64_t k0 = b * BC;
                return unsigned((hi_all - k0 + 31) / 32 < NKT ? (hi_all - k0 + 31) / 32 : NKT);
            };
            auto kslot = [&](int64_t b) { return base + k_off + uint32_t(b % kv_slots) * kv_slot; };
            struct {
                alignas(64) uint32_t arrived;
                alignas(64) uint32_t sense;
            } bar{0u, 0u};
            auto bar_wait = [&](unsigned parts, uint32_t &local_sense) {
                if (parts <= 1u) return;
                const uint32_t target = local_sense ^ 1u;
                local_sense = target;
                if (__atomic_fetch_add(&bar.arrived, 1u, __ATOMIC_ACQ_REL) + 1u == parts) {
                    __atomic_store_n(&bar.arrived, 0u, __ATOMIC_RELAXED);
                    __atomic_store_n(&bar.sense, target, __ATOMIC_RELEASE);
                } else {
                    while (__atomic_load_n(&bar.sense, __ATOMIC_ACQUIRE) != target)
                        __asm__ __volatile__("pause(#4)" ::: "memory");
                }
            };
            alignas(64) unsigned s_done_tiles = 0;
            alignas(64) unsigned pv_done_blk = 0;
            alignas(64) unsigned stage_cnt = 0;
            alignas(64) unsigned sm_next_b[256] = {};
            alignas(64) unsigned sm_done_flag[256] = {};
            const HVX_Vector zero_v = Q6_V_vzero();
            const HVX_Vector minus_hf = Q6_Vh_vsplat_R(0xFBFF);
            const HVX_Vector minus_hf_sf = hvx_f32(-65504.0f);
            const HVX_Vector m24_sf = hvx_f32(-24.0f);
            const HVX_Vector repl4 = *reinterpret_cast<const HVX_Vector *>(k_repl4_tbl);
            const HVX_Vector d_offsets = *reinterpret_cast<const HVX_Vector *>(k_diag_scatter_off);
            const HVX_VectorPred q32 = Q6_Q_vsetq_R(32 * 2);
            alignas(128) int16_t lane_keys_b[64];
            for (int k = 0; k < 64; ++k) lane_keys_b[k] = int16_t(k / 2);
            const HVX_Vector lane_keys = *reinterpret_cast<const HVX_Vector *>(lane_keys_b);

            auto pkh_worker = [&](unsigned part, unsigned parts) {
                uint32_t ls = 0u;
                const unsigned nw = parts - 1u;
                const int64_t item_beg = int64_t(total_tiles_all) * part / parts;
                const int64_t item_end = int64_t(total_tiles_all) * (part + 1u) / parts;
                const HVX_VectorPred q_all = hvx_pred_all_true();
                const unsigned n0 = nkset_b(0);
                const unsigned st0_beg = n0 * part / parts;
                const unsigned st0_end = n0 * (part + 1u) / parts;
                if (part == 0) {
                    if (!hmx_lock()) __builtin_trap();
                    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg)) __builtin_trap();
                    hexkl_micro_hmx_acc_clear_f16();
                }
                for (int64_t kh = 0; kh < kv_heads; ++kh) {
                    auto row_of = [&](int64_t token) { return key_row(kh, token); };
                    auto vh_of = [&](int64_t g_idx) { return kh * gqa_passes + (g_idx / groups); };
                    auto stage_b = [&](int64_t b, unsigned begin, unsigned end) {
                        if (begin >= end) return;
                        uint8_t *kd = kslot(b), *vd = kd + NKT * DT * TILE;
                        const bool bypass = use_stage_bypass || ((b + 1) * BC <= position);
                        if (use_stage)
                            stage_tiles_dma<HeadDim, NKT>(row_of, value_offset, b * BC, begin, end, kd, vd,
                                                          base + eff_vtcm_bytes - (part + 1) * stage_part, g_udma_rings[part], bypass);
                        else
                            stage_tiles<HeadDim, NKT>(row_of, value_offset, b * BC, begin, end, kd, vd);
                    };
                    // 1. Q pack across all 8 threads
                    if (use_q_udma && item_beg < item_end) {
                        const unsigned q_elem_b = q_in_fp16 ? 2u : 4u;
                        const unsigned q_row_bytes = unsigned(hpk * HeadDim * q_elem_b);
                        const unsigned q_src_stride = unsigned(q_heads * HeadDim * q_elem_b);
                        const unsigned q_nrows_max = unsigned(32u >> hpk_shift);
                        uint8_t *sbuf[2] = {
                            kbuf + size_t(part * 2u) * q_tile_bytes,
                            kbuf + size_t(part * 2u + 1u) * q_tile_bytes
                        };
                        udma_ring &ring = g_udma_rings[part];
                        auto issue_q = [&](int64_t item, int b) -> udma_descriptor * {
                            const int64_t gi = item >> 2;
                            const unsigned r = unsigned(item & 3);
                            const int64_t t_start = tg_of(gi) * group + ((r * 32) >> hpk_shift);
                            if (t_start >= tokens) return nullptr;
                            const unsigned nrows = unsigned((tokens - t_start) < q_nrows_max ? (tokens - t_start) : q_nrows_max);
                            const int64_t h_base = vh_of(gi) << hpk_shift;
                            const uint8_t *q_src_p = reinterpret_cast<const uint8_t *>(q_base0)
                                + uint64_t(t_start * q_heads + h_base) * uint64_t(HeadDim) * q_elem_b;
                            return attn_stage_rows(ring, q_src_p, sbuf[b], q_row_bytes, q_src_stride, true, nrows);
                        };
                        udma_descriptor *pend[2] = {nullptr, nullptr};
                        pend[0] = issue_q(item_beg, 0);
                        for (int64_t item = item_beg; item < item_end; ++item) {
                            const int cur = int((item - item_beg) & 1), nxt = cur ^ 1;
                            if (item + 1 < item_end) pend[nxt] = issue_q(item + 1, nxt);
                            if (pend[cur]) udma_wait(pend[cur]);
                            const int64_t gi = item >> 2;
                            const unsigned r = unsigned(item & 3);
                            const int64_t t_start = tg_of(gi) * group + ((r * 32) >> hpk_shift);
                            const unsigned nrows = (t_start < tokens)
                                ? unsigned((tokens - t_start) < q_nrows_max ? (tokens - t_start) : q_nrows_max) : 0u;
                            const unsigned valid_R = nrows * hpk;
                            const int64_t h_base = vh_of(gi) << hpk_shift;
                            uint8_t *G = group_at(gi);
                            uint8_t *const q_base_ptr = G + q_part + r * DT * TILE;
                            HVX_Vector vqp[4];
                            for (unsigned hh = 0; hh < hpk; ++hh) {
                                const int64_t hi = h_base + hh;
                                vqp[hh] = hvx_f32(hi < 256 ? head_q_pre[hi] : scale);
                            }
                            if (q_in_fp16) {
                                const _Float16 *const sb_h = reinterpret_cast<const _Float16 *>(sbuf[cur]);
                                for (unsigned p = 0; p < 16; ++p) {
                                    const unsigned R0 = 2 * p, R1 = R0 + 1;
                                    const HVX_Vector *q0 = (R0 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb_h + R0 * HeadDim) : nullptr;
                                    const HVX_Vector *q1 = (R1 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb_h + R1 * HeadDim) : nullptr;
                                    const HVX_Vector vqp0 = vqp[R0 & hpk_mask], vqp1 = vqp[R1 & hpk_mask];
                                    for (unsigned d = 0; d < DT; d += 2) {
                                        HVX_Vector a0_0 = zero_v, a0_1 = zero_v, a1_0 = zero_v, a1_1 = zero_v;
                                        if (q0) {
                                            const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(q0[d >> 1]));
                                            a0_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w0), vqp0);
                                            a0_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w0), vqp0);
                                        }
                                        if (q1) {
                                            const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(q1[d >> 1]));
                                            a1_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w1), vqp1);
                                            a1_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w1), vqp1);
                                        }
                                        reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 0) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_0, a1_0);
                                        reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 1) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_1, a1_1);
                                    }
                                }
                            } else {
                                const float *const sb = reinterpret_cast<const float *>(sbuf[cur]);
                                for (unsigned p = 0; p < 16; ++p) {
                                    const unsigned R0 = 2 * p, R1 = R0 + 1;
                                    const HVX_Vector *q0 = (R0 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb + R0 * HeadDim) : nullptr;
                                    const HVX_Vector *q1 = (R1 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb + R1 * HeadDim) : nullptr;
                                    const HVX_Vector vqp0 = vqp[R0 & hpk_mask], vqp1 = vqp[R1 & hpk_mask];
                                    for (unsigned d = 0; d < DT; ++d) {
                                        const HVX_Vector a0 = q0 ? Q6_Vsf_vmpy_VsfVsf(q0[d], vqp0) : zero_v;
                                        const HVX_Vector a1 = q1 ? Q6_Vsf_vmpy_VsfVsf(q1[d], vqp1) : zero_v;
                                        reinterpret_cast<HVX_Vector *>(q_base_ptr + d * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0, a1);
                                    }
                                }
                            }
                            HVX_Vector *dt_v = reinterpret_cast<HVX_Vector *>(G + d_part + r * TILE);
                            for (unsigned i = 0; i < 16; ++i) dt_v[i] = zero_v;
                            HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                            mv[r] = minus; mv[4 + r] = zero_v; mv[8 + r] = zero_v;
                        }
                    } else if (!use_q_udma && item_beg < item_end) {
                        const _Float16 *const qh_base = q_rot_in_vtcm
                            ? reinterpret_cast<const _Float16 *>(base + q_rot_vtcm_off)
                            : (q_in_fp16 ? reinterpret_cast<const _Float16 *>(q_base0) : nullptr);
                        for (int64_t item = item_beg; item < item_end; ++item) {
                            const int64_t gi = item >> 2;
                            const unsigned r = unsigned(item & 3);
                            const int64_t t0 = tg_of(gi) * group;
                            const int64_t vh = vh_of(gi);
                            uint8_t *G = group_at(gi);
                            uint8_t *const q_base_ptr = G + q_part + r * DT * TILE;
                            if (q_in_fp16) {
                                for (unsigned p = 0; p < 16; ++p) {
                                    const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                                    const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                    const bool ok1 = (t0 + (R1 >> hpk_shift)) < tokens;
                                    const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                    const int64_t h1 = (vh << hpk_shift) + (R1 & hpk_mask);
                                    const _Float16 *q0 = ok0 ? (qh_base + ((t0 + (R0 >> hpk_shift)) * q_heads + h0) * HeadDim) : nullptr;
                                    const _Float16 *q1 = ok1 ? (qh_base + ((t0 + (R1 >> hpk_shift)) * q_heads + h1) * HeadDim) : nullptr;
                                    const HVX_Vector vqp0 = hvx_f32(h0 < 256 ? head_q_pre[h0] : scale);
                                    const HVX_Vector vqp1 = hvx_f32(h1 < 256 ? head_q_pre[h1] : scale);
                                    for (unsigned d = 0; d < DT; d += 2) {
                                        HVX_Vector a0_0 = zero_v, a0_1 = zero_v, a1_0 = zero_v, a1_1 = zero_v;
                                        if (q0) {
                                            const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(*reinterpret_cast<const HVX_UVector *>(q0 + d * 32)));
                                            a0_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w0), vqp0);
                                            a0_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w0), vqp0);
                                        }
                                        if (q1) {
                                            const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(*reinterpret_cast<const HVX_UVector *>(q1 + d * 32)));
                                            a1_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w1), vqp1);
                                            a1_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w1), vqp1);
                                        }
                                        reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 0) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_0, a1_0);
                                        reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 1) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_1, a1_1);
                                    }
                                }
                            } else {
                                for (unsigned p = 0; p < 16; ++p) {
                                    const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                                    const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                    const bool ok1 = (t0 + (R1 >> hpk_shift)) < tokens;
                                    const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                    const int64_t h1 = (vh << hpk_shift) + (R1 & hpk_mask);
                                    const float *q0 = ok0 ? query_at((t0 + (R0 >> hpk_shift)) * q_heads + h0) : nullptr;
                                    const float *q1 = ok1 ? query_at((t0 + (R1 >> hpk_shift)) * q_heads + h1) : nullptr;
                                    const HVX_Vector vqp0 = hvx_f32(h0 < 256 ? head_q_pre[h0] : scale);
                                    const HVX_Vector vqp1 = hvx_f32(h1 < 256 ? head_q_pre[h1] : scale);
                                    for (unsigned d = 0; d < DT; ++d) {
                                        const HVX_Vector a0 = q0 ? Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(q0 + d * 32), vqp0) : zero_v;
                                        const HVX_Vector a1 = q1 ? Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(q1 + d * 32), vqp1) : zero_v;
                                        reinterpret_cast<HVX_Vector *>(q_base_ptr + d * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0, a1);
                                    }
                                }
                            }
                            HVX_Vector *dt_v = reinterpret_cast<HVX_Vector *>(G + d_part + r * TILE);
                            for (unsigned i = 0; i < 16; ++i) dt_v[i] = zero_v;
                            HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                            mv[r] = minus; mv[4 + r] = zero_v; mv[8 + r] = zero_v;
                        }
                    }
                    if (use_q_udma) bar_wait(parts, ls);
                    // 2. Stage block 0 across all 8 threads + reset streaming counters on part 0
                    stage_b(0, st0_beg, st0_end);
                    if (part == 0) {
                        s_done_tiles = 0; pv_done_blk = 0; stage_cnt = 0;
                        for (int64_t b = 0; b < nblocks_all; ++b) sm_next_b[b] = 0;
                        for (unsigned it = 0; it < total_tiles_all; ++it) sm_done_flag[it] = 0;
                    }
                    bar_wait(parts, ls);

                    // 3. Pipelined streaming HMX (part 0) + dynamic-stealing HVX Softmax + stage_b(b+1) (parts 1..7)
                    if (part == 0) {
                        for (int64_t b = 0; b < nblocks_all; ++b) {
                            const unsigned ub = unsigned(b);
                            if (b > 0) {
                                while (__atomic_load_n(&stage_cnt, __ATOMIC_ACQUIRE) < ub * nw)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
                            }
                            uint8_t *kd = kslot(b);
                            for (unsigned item = 0; item < total_tiles_all; ++item) {
                                const int64_t gi = item >> 2;
                                const unsigned r = item & 3u;
                                const unsigned nk = nk_b(b, gi);
                                uint32_t last_off = ~0u;
                                if (nk) {
                                    uint8_t *G = group_at(gi);
                                    for (unsigned j = 0; j < nk; ++j) {
                                        mm(G + q_part + r * DT * TILE, kd + j * DT * TILE, DT);
                                        last_off = uint32_t(G + s_part + (r * NKT + j) * TILE - base);
                                        if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_off)) __builtin_trap();
                                    }
                                }
                                const bool do_pub = (item < 8u) || ((item & 1u) == 1u) || (item + 1u == total_tiles_all);
                                if (do_pub) {
                                    if (last_off != ~0u) {
                                        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_off);
                                        (void)probe;
                                    }
                                    __atomic_store_n(&s_done_tiles, ub * total_tiles_all + item + 1u, __ATOMIC_RELEASE);
                                }
                            }
                            uint8_t *vd = kslot(b) + NKT * DT * TILE;
                            const uint32_t o_dst_base = (b & 1) ? o_part : pv_part;
                            const uint32_t o_src_base = (b & 1) ? pv_part : o_part;
                            uint32_t pv_last_off = ~0u;
                            for (unsigned item = 0; item < total_tiles_all; ++item) {
                                while (__atomic_load_n(&sm_done_flag[item], __ATOMIC_ACQUIRE) <= ub)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
                                const int64_t gi = item >> 2;
                                const unsigned r = item & 3u;
                                const unsigned nk = nk_b(b, gi);
                                if (nk) {
                                    uint8_t *G = group_at(gi);
                                    uint8_t *d_tile = G + d_part + r * TILE;
                                    uint8_t *p_tile = G + s_part + r * NKT * TILE;
                                    for (unsigned n = 0; n < DT; ++n) {
                                        if (b > 0) mm(d_tile, G + o_src_base + (r * DT + n) * TILE, 1);
                                        mm(p_tile, vd + n * NKT * TILE, nk);
                                        pv_last_off = uint32_t(G + o_dst_base + (r * DT + n) * TILE - base);
                                        if (hexkl_micro_hmx_acc_read_f16(base, cfg, pv_last_off)) __builtin_trap();
                                    }
                                }
                            }
                            if (pv_last_off != ~0u) {
                                const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + pv_last_off);
                                (void)probe;
                            }
                            __atomic_store_n(&pv_done_blk, ub + 1u, __ATOMIC_RELEASE);
                        }
                    } else {
                        const unsigned w = part - 1u;
                        for (int64_t b = 0; b < nblocks_all; ++b) {
                            const unsigned ub = unsigned(b);
                            const unsigned nk_next = b + 1 < nblocks_all ? nkset_b(b + 1) : 0;
                            if (b >= 2 && nk_next) {
                                while (__atomic_load_n(&pv_done_blk, __ATOMIC_ACQUIRE) < ub - 1u)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
                            }
                            if (nk_next) stage_b(b + 1, nk_next * w / nw, nk_next * (w + 1) / nw);
                            __atomic_fetch_add(&stage_cnt, 1u, __ATOMIC_ACQ_REL);
                            const int64_t sb_end_key = b * BC + BC - 1;
                            for (;;) {
                                const unsigned item = __atomic_fetch_add(&sm_next_b[ub], 1u, __ATOMIC_RELAXED);
                                if (item >= total_tiles_all) break;
                                while (__atomic_load_n(&s_done_tiles, __ATOMIC_ACQUIRE) <= ub * total_tiles_all + item)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
                                const int64_t gi = item >> 2;
                                const unsigned r = item & 3u;
                                const unsigned nk = nk_b(b, gi);
                                if (nk) {
                                    const int64_t t0 = tg_of(gi) * group;
                                    uint8_t *G = group_at(gi);
                                    HVX_Vector *__restrict s_tile = reinterpret_cast<HVX_Vector *>(G + s_part + r * NKT * TILE);
                                    HVX_Vector *__restrict mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                                    const HVX_Vector m_prev_sf = mv[r];
                                    const HVX_Vector l_prev_sf = mv[4 + r];
                                    const HVX_Vector m_prev_cl = Q6_Vsf_vmax_VsfVsf(m_prev_sf, minus_hf_sf);
                                    const HVX_Vector m_prev_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(m_prev_cl, m_prev_cl));
                                    HVX_Vector ps_tile_sf = zero_v;
                                    HVX_Vector ps_hf[2] = {};
                                    if (any_downscaled) {
                                        alignas(128) float ps_buf[32];
                                        const int64_t h_base = vh_of(gi) << hpk_shift;
                                        for (unsigned i = 0; i < 32; ++i) {
                                            const int64_t hi = h_base + (i & hpk_mask);
                                            ps_buf[i] = (hi < 256) ? head_post_scale[hi] : 1.0f;
                                        }
                                        ps_tile_sf = *reinterpret_cast<const HVX_Vector *>(ps_buf);
                                        const float p0 = (h_base + 0 < 256) ? head_post_scale[h_base + 0] : 1.0f;
                                        const float p1 = (h_base + 1 < 256) ? head_post_scale[h_base + 1] : 1.0f;
                                        ps_hf[0] = Q6_Vhf_vcvt_VsfVsf(hvx_f32(p0), hvx_f32(p1));
                                        if (hpk == 4u) {
                                            const float p2 = (h_base + 2 < 256) ? head_post_scale[h_base + 2] : 1.0f;
                                            const float p3 = (h_base + 3 < 256) ? head_post_scale[h_base + 3] : 1.0f;
                                            ps_hf[1] = Q6_Vhf_vcvt_VsfVsf(hvx_f32(p2), hvx_f32(p3));
                                        } else {
                                            ps_hf[1] = ps_hf[0];
                                        }
                                    }
                                    HVX_Vector m_new_hf = zero_v;
                                    HVX_Vector sum_sf = zero_v;
                                    int64_t lim_tile_min = position + t0 + ((r * 32) >> hpk_shift);
                                    if (lim_tile_min > kvlen - 1) lim_tile_min = kvlen - 1;
                                    if (nk == NKT && lim_tile_min >= sb_end_key) {
                                        HVX_Vector sum_new_hf = zero_v;
                                        if constexpr (NKT == 8) {
                                            if (!any_downscaled) {
                                                for (unsigned q = 0; q < 16; ++q) {
                                                    HVX_Vector *__restrict s_row = s_tile + q;
                                                    HVX_Vector v0 = s_row[0 * 16], v1 = s_row[1 * 16], v2 = s_row[2 * 16], v3 = s_row[3 * 16];
                                                    HVX_Vector v4 = s_row[4 * 16], v5 = s_row[5 * 16], v6 = s_row[6 * 16], v7 = s_row[7 * 16];
                                                    HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(
                                                        Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v0, v1), Q6_Vhf_vmax_VhfVhf(v2, v3)),
                                                        Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v4, v5), Q6_Vhf_vmax_VhfVhf(v6, v7)));
                                                    for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                                    const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                                    const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                                    const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                                    m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                                    v0 = hvx_sub_hf(v0, m_pair); v1 = hvx_sub_hf(v1, m_pair);
                                                    v2 = hvx_sub_hf(v2, m_pair); v3 = hvx_sub_hf(v3, m_pair);
                                                    hvx_exp2_f16_x4(v0, v1, v2, v3, p_shift);
                                                    s_row[0 * 16] = v0; s_row[1 * 16] = v1; s_row[2 * 16] = v2; s_row[3 * 16] = v3;
                                                    const HVX_Vector sum03 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1), Q6_Vqf16_vadd_VhfVhf(v2, v3));
                                                    v4 = hvx_sub_hf(v4, m_pair); v5 = hvx_sub_hf(v5, m_pair);
                                                    v6 = hvx_sub_hf(v6, m_pair); v7 = hvx_sub_hf(v7, m_pair);
                                                    hvx_exp2_f16_x4(v4, v5, v6, v7, p_shift);
                                                    s_row[4 * 16] = v4; s_row[5 * 16] = v5; s_row[6 * 16] = v6; s_row[7 * 16] = v7;
                                                    const HVX_Vector sum47 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v4, v5), Q6_Vqf16_vadd_VhfVhf(v6, v7));
                                                    HVX_Vector sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum03, sum47);
                                                    for (int s = 64; s >= 4; s >>= 1) sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_V_vror_VR(sum_qf, s));
                                                    sum_new_hf = Q6_V_vmux_QVV(p_w, Q6_Vhf_equals_Vqf16(sum_qf), sum_new_hf);
                                                }
                                            } else {
                                                for (unsigned q = 0; q < 16; ++q) {
                                                    HVX_Vector *__restrict s_row = s_tile + q;
                                                    const HVX_Vector ps_p = ps_hf[q & 1];
                                                    HVX_Vector v0 = s_row[0 * 16], v1 = s_row[1 * 16], v2 = s_row[2 * 16], v3 = s_row[3 * 16];
                                                    HVX_Vector v4 = s_row[4 * 16], v5 = s_row[5 * 16], v6 = s_row[6 * 16], v7 = s_row[7 * 16];
                                                    HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(
                                                        Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v0, v1), Q6_Vhf_vmax_VhfVhf(v2, v3)),
                                                        Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v4, v5), Q6_Vhf_vmax_VhfVhf(v6, v7)));
                                                    for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                                    const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                                    const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                                    const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                                    m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                                    v0 = hvx_mul_hf(hvx_sub_hf(v0, m_pair), ps_p); v1 = hvx_mul_hf(hvx_sub_hf(v1, m_pair), ps_p);
                                                    v2 = hvx_mul_hf(hvx_sub_hf(v2, m_pair), ps_p); v3 = hvx_mul_hf(hvx_sub_hf(v3, m_pair), ps_p);
                                                    hvx_exp2_f16_x4(v0, v1, v2, v3, p_shift);
                                                    s_row[0 * 16] = v0; s_row[1 * 16] = v1; s_row[2 * 16] = v2; s_row[3 * 16] = v3;
                                                    const HVX_Vector sum03 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1), Q6_Vqf16_vadd_VhfVhf(v2, v3));
                                                    v4 = hvx_mul_hf(hvx_sub_hf(v4, m_pair), ps_p); v5 = hvx_mul_hf(hvx_sub_hf(v5, m_pair), ps_p);
                                                    v6 = hvx_mul_hf(hvx_sub_hf(v6, m_pair), ps_p); v7 = hvx_mul_hf(hvx_sub_hf(v7, m_pair), ps_p);
                                                    hvx_exp2_f16_x4(v4, v5, v6, v7, p_shift);
                                                    s_row[4 * 16] = v4; s_row[5 * 16] = v5; s_row[6 * 16] = v6; s_row[7 * 16] = v7;
                                                    const HVX_Vector sum47 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v4, v5), Q6_Vqf16_vadd_VhfVhf(v6, v7));
                                                    HVX_Vector sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum03, sum47);
                                                    for (int s = 64; s >= 4; s >>= 1) sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_V_vror_VR(sum_qf, s));
                                                    sum_new_hf = Q6_V_vmux_QVV(p_w, Q6_Vhf_equals_Vqf16(sum_qf), sum_new_hf);
                                                }
                                            }
                                        } else {
                                            for (unsigned q = 0; q < 16; ++q) {
                                                HVX_Vector *__restrict s_row = s_tile + q;
                                                HVX_Vector mx = s_row[0];
                                                for (unsigned j = 1; j < NKT; ++j) mx = Q6_Vhf_vmax_VhfVhf(mx, s_row[j * 16]);
                                                for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                                const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                                const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                                const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                                m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                                HVX_Vector sum_qf = Q6_Vqf16_vadd_VhfVhf(zero_v, zero_v);
                                                if (!any_downscaled) {
                                                    unsigned j = 0;
                                                    for (; j + 3 < NKT; j += 4) {
                                                        HVX_Vector p0 = hvx_sub_hf(s_row[(j + 0) * 16], m_pair), p1 = hvx_sub_hf(s_row[(j + 1) * 16], m_pair);
                                                        HVX_Vector p2 = hvx_sub_hf(s_row[(j + 2) * 16], m_pair), p3 = hvx_sub_hf(s_row[(j + 3) * 16], m_pair);
                                                        hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                                        s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1; s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(p0, p1), Q6_Vqf16_vadd_VhfVhf(p2, p3)));
                                                    }
                                                    for (; j + 1 < NKT; j += 2) {
                                                        HVX_Vector p0 = hvx_sub_hf(s_row[(j + 0) * 16], m_pair), p1 = hvx_sub_hf(s_row[(j + 1) * 16], m_pair);
                                                        hvx_exp2_f16_x2(p0, p1, p_shift);
                                                        s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_VhfVhf(p0, p1));
                                                    }
                                                    for (; j < NKT; ++j) {
                                                        HVX_Vector p = hvx_exp2_f16(hvx_sub_hf(s_row[j * 16], m_pair), p_shift);
                                                        s_row[j * 16] = p;
                                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf, p);
                                                    }
                                                } else {
                                                    const HVX_Vector ps_p = ps_hf[q & 1];
                                                    unsigned j = 0;
                                                    for (; j + 3 < NKT; j += 4) {
                                                        HVX_Vector p0 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 0) * 16], m_pair), ps_p), p1 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 1) * 16], m_pair), ps_p);
                                                        HVX_Vector p2 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 2) * 16], m_pair), ps_p), p3 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 3) * 16], m_pair), ps_p);
                                                        hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                                        s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1; s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(p0, p1), Q6_Vqf16_vadd_VhfVhf(p2, p3)));
                                                    }
                                                    for (; j + 1 < NKT; j += 2) {
                                                        HVX_Vector p0 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 0) * 16], m_pair), ps_p), p1 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 1) * 16], m_pair), ps_p);
                                                        hvx_exp2_f16_x2(p0, p1, p_shift);
                                                        s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_VhfVhf(p0, p1));
                                                    }
                                                    for (; j < NKT; ++j) {
                                                        HVX_Vector p = hvx_exp2_f16(hvx_mul_hf(hvx_sub_hf(s_row[j * 16], m_pair), ps_p), p_shift);
                                                        s_row[j * 16] = p;
                                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf, p);
                                                    }
                                                }
                                                for (int s = 64; s >= 4; s >>= 1) sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_V_vror_VR(sum_qf, s));
                                                sum_new_hf = Q6_V_vmux_QVV(p_w, Q6_Vhf_equals_Vqf16(sum_qf), sum_new_hf);
                                            }
                                        }
                                        sum_sf = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(sum_new_hf)));
                                    } else {
                                        for (unsigned q = 0; q < 16; ++q) {
                                            HVX_Vector *__restrict s_row = s_tile + q;
                                            const unsigned R0 = r * 32 + 2 * q;
                                            int64_t lim = position + t0 + (R0 >> hpk_shift);
                                            if (lim > kvlen - 1) lim = kvlen - 1;
                                            HVX_Vector x[NKT];
                                            HVX_Vector mx = minus_hf;
                                            for (unsigned j = 0; j < nk; ++j) {
                                                HVX_Vector v = s_row[j * 16];
                                                const int rel = int(lim - (b * BC + 32 * j));
                                                if (rel < 31)
                                                    v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_keys, Q6_Vh_vsplat_R(rel < -1 ? -1 : rel)), minus_hf, v);
                                                x[j] = v;
                                                mx = Q6_Vhf_vmax_VhfVhf(mx, v);
                                            }
                                            for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                            const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                            const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                            const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                            m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                            HVX_Vector sum_hf = zero_v;
                                            unsigned j = 0;
                                            if (!any_downscaled) {
                                                for (; j + 3 < nk; j += 4) {
                                                    HVX_Vector p0 = hvx_sub_hf(x[j + 0], m_pair), p1 = hvx_sub_hf(x[j + 1], m_pair);
                                                    HVX_Vector p2 = hvx_sub_hf(x[j + 2], m_pair), p3 = hvx_sub_hf(x[j + 3], m_pair);
                                                    hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                                    s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1; s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                                    sum_hf = hvx_add_hf(sum_hf, hvx_add_hf(hvx_add_hf(p0, p1), hvx_add_hf(p2, p3)));
                                                }
                                                for (; j < nk; ++j) {
                                                    const HVX_Vector p = hvx_exp2_f16(hvx_sub_hf(x[j], m_pair), p_shift);
                                                    s_row[j * 16] = p;
                                                    sum_hf = hvx_add_hf(sum_hf, p);
                                                }
                                            } else {
                                                const HVX_Vector ps_p = ps_hf[q & 1];
                                                for (; j + 3 < nk; j += 4) {
                                                    HVX_Vector p0 = hvx_mul_hf(hvx_sub_hf(x[j + 0], m_pair), ps_p), p1 = hvx_mul_hf(hvx_sub_hf(x[j + 1], m_pair), ps_p);
                                                    HVX_Vector p2 = hvx_mul_hf(hvx_sub_hf(x[j + 2], m_pair), ps_p), p3 = hvx_mul_hf(hvx_sub_hf(x[j + 3], m_pair), ps_p);
                                                    hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                                    s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1; s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                                    sum_hf = hvx_add_hf(sum_hf, hvx_add_hf(hvx_add_hf(p0, p1), hvx_add_hf(p2, p3)));
                                                }
                                                for (; j < nk; ++j) {
                                                    const HVX_Vector p = hvx_exp2_f16(hvx_mul_hf(hvx_sub_hf(x[j], m_pair), ps_p), p_shift);
                                                    s_row[j * 16] = p;
                                                    sum_hf = hvx_add_hf(sum_hf, p);
                                                }
                                            }
                                            const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(sum_hf);
                                            HVX_Vector rs0 = Q6_V_lo_W(sw), rs1 = Q6_V_hi_W(sw);
                                            for (int k = 64; k >= 4; k >>= 1) {
                                                rs0 = Q6_Vsf_vadd_VsfVsf(rs0, Q6_V_vror_VR(rs0, k));
                                                rs1 = Q6_Vsf_vadd_VsfVsf(rs1, Q6_V_vror_VR(rs1, k));
                                            }
                                            const HVX_Vector sum_pair = Q6_V_lo_W(Q6_W_vshuff_VVR(rs1, rs0, -4));
                                            const HVX_VectorPred p_sf = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8 * (q + 1)), Q6_Q_vsetq_R(8 * q));
                                            sum_sf = Q6_V_vmux_QVV(p_sf, sum_pair, sum_sf);
                                        }
                                    }
                                    const HVX_Vector m_new_sf = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(m_new_hf)));
                                    HVX_Vector c_hf, c_sf;
                                    if (b == 0) {
                                        c_hf = zero_v; c_sf = zero_v;
                                    } else {
                                        HVX_Vector diff_sf = Q6_Vsf_vsub_VsfVsf(m_prev_sf, m_new_sf);
                                        if (any_downscaled) diff_sf = Q6_Vsf_vmpy_VsfVsf(diff_sf, ps_tile_sf);
                                        diff_sf = Q6_Vsf_vmax_VsfVsf(diff_sf, m24_sf);
                                        const HVX_Vector diff_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(diff_sf, diff_sf));
                                        c_hf = hvx_exp2_f16(diff_hf);
                                        c_sf = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(c_hf)));
                                    }
                                    mv[r] = m_new_sf;
                                    mv[4 + r] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(l_prev_sf, c_sf), sum_sf);
                                    if (b > 0) {
                                        uint8_t *d_tile = G + d_part + r * TILE;
                                        Q6_vscatter_QRMVhV(q32, reinterpret_cast<uintptr_t>(d_tile), TILE - 1, d_offsets, c_hf);
                                        const HVX_Vector rel = *reinterpret_cast<const volatile HVX_Vector *>(d_tile);
                                        (void)rel;
                                    }
                                }
                                __atomic_store_n(&sm_done_flag[item], ub + 1u, __ATOMIC_RELEASE);
                            }
                        }
                    }
                    bar_wait(parts, ls);

                    // 4. O writeback across all 8 threads
                    for (int64_t item = item_beg; item < item_end; ++item) {
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const int64_t t0 = tg_of(gi) * group;
                        const int64_t vh = vh_of(gi);
                        uint8_t *G = group_at(gi);
                        const HVX_Vector *mv = reinterpret_cast<const HVX_Vector *>(G + m_part);
                        alignas(128) float m_tmp[32], l_tmp[32];
                        *reinterpret_cast<HVX_Vector *>(m_tmp) = mv[r];
                        *reinterpret_cast<HVX_Vector *>(l_tmp) = mv[4 + r];
                        const int64_t last_b = (visible(gi) + BC - 1) / BC - 1;
                        const uint32_t o_final = (last_b & 1) ? o_part : pv_part;
                        if (fuse_combine || fuse_combine_fp16_ddr) {
                            _Float16 *const o_fp16_base = fuse_combine
                                ? reinterpret_cast<_Float16 *>(base + o_fp16_off)
                                : reinterpret_cast<_Float16 *>(combine_dst);
                            const bool use_nt_h = fuse_combine_fp16_ddr
                                && !((reinterpret_cast<uintptr_t>(o_fp16_base) | (HeadDim * 2)) & 127)
                                && (uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 2ull >= 2ull * 1024ull * 1024ull);
                            for (unsigned q = 0; q < 16; ++q) {
                                const unsigned R0 = r * 32 + 2 * q;
                                const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                const bool ok1 = (t0 + ((R0 + 1) >> hpk_shift)) < tokens;
                                const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                const int64_t h1 = (vh << hpk_shift) + ((R0 + 1) & hpk_mask);
                                const int64_t st0 = (t0 + (R0 >> hpk_shift)) * q_heads + h0;
                                const int64_t st1 = (t0 + ((R0 + 1) >> hpk_shift)) * q_heads + h1;
                                const HVX_Vector inv0 = ok0 ? hvx_f32(1.0f / l_tmp[2 * q]) : zero_v;
                                const HVX_Vector inv1 = ok1 ? hvx_f32(1.0f / l_tmp[2 * q + 1]) : zero_v;
                                _Float16 *const d0 = ok0 ? (o_fp16_base + st0 * HeadDim) : nullptr;
                                _Float16 *const d1 = ok1 ? (o_fp16_base + st1 * HeadDim) : nullptr;
                                for (unsigned n = 0; n < DT; n += 2) {
                                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(G + o_final + (r * DT + n + 0) * TILE)[q]);
                                    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(G + o_final + (r * DT + n + 1) * TILE)[q]);
                                    if (d0) {
                                        const HVX_Vector y0a = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w0), inv0);
                                        const HVX_Vector y0b = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w1), inv0);
                                        const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(y0a, y0b));
                                        if (use_nt_h) hvx_store_nt_aligned(reinterpret_cast<float *>(d0 + 32 * n), hf0, q_all);
                                        else if (fuse_combine) *reinterpret_cast<HVX_Vector *>(d0 + 32 * n) = hf0;
                                        else *reinterpret_cast<HVX_UVector *>(d0 + 32 * n) = hf0;
                                    }
                                    if (d1) {
                                        const HVX_Vector y1a = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w0), inv1);
                                        const HVX_Vector y1b = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w1), inv1);
                                        const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(y1a, y1b));
                                        if (use_nt_h) hvx_store_nt_aligned(reinterpret_cast<float *>(d1 + 32 * n), hf1, q_all);
                                        else if (fuse_combine) *reinterpret_cast<HVX_Vector *>(d1 + 32 * n) = hf1;
                                        else *reinterpret_cast<HVX_UVector *>(d1 + 32 * n) = hf1;
                                    }
                                }
                            }
                        } else {
                            for (unsigned q = 0; q < 16; ++q) {
                                const unsigned R0 = r * 32 + 2 * q;
                                const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                const bool ok1 = (t0 + ((R0 + 1) >> hpk_shift)) < tokens;
                                const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                const int64_t h1 = (vh << hpk_shift) + ((R0 + 1) & hpk_mask);
                                const int64_t st0 = (t0 + (R0 >> hpk_shift)) * q_heads + h0;
                                const int64_t st1 = (t0 + ((R0 + 1) >> hpk_shift)) * q_heads + h1;
                                if (ok0) {
                                    const float ps0 = (any_downscaled && h0 < 256) ? head_post_scale[h0] : 1.0f;
                                    *max_at(st0) = m_tmp[2 * q] * (kLn2 * ps0) + float(p_shift) * kLn2;
                                    *sum_at(st0) = l_tmp[2 * q];
                                }
                                if (ok1) {
                                    const float ps1 = (any_downscaled && h1 < 256) ? head_post_scale[h1] : 1.0f;
                                    *max_at(st1) = m_tmp[2 * q + 1] * (kLn2 * ps1) + float(p_shift) * kLn2;
                                    *sum_at(st1) = l_tmp[2 * q + 1];
                                }
                                float *acc0 = ok0 ? acc_at(st0) : nullptr;
                                float *acc1 = ok1 ? acc_at(st1) : nullptr;
                                const bool nt0 = acc_use_nt && acc0 && !(reinterpret_cast<uintptr_t>(acc0) & 127);
                                const bool nt1 = acc_use_nt && acc1 && !(reinterpret_cast<uintptr_t>(acc1) & 127);
                                for (unsigned n = 0; n < DT; ++n) {
                                    const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + o_final + (r * DT + n) * TILE);
                                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                                    if (nt0) hvx_store_nt_aligned(acc0 + 32 * n, Q6_V_lo_W(w), q_all);
                                    else if (acc0) *reinterpret_cast<HVX_UVector *>(acc0 + 32 * n) = Q6_V_lo_W(w);
                                    if (nt1) hvx_store_nt_aligned(acc1 + 32 * n, Q6_V_hi_W(w), q_all);
                                    else if (acc1) *reinterpret_cast<HVX_UVector *>(acc1 + 32 * n) = Q6_V_hi_W(w);
                                }
                            }
                        }
                    }
                    if (kh + 1 < kv_heads) bar_wait(parts, ls);
                }
                if (part == 0) hmx_unlock();
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pkh_worker) *>(o))(p, ps); }, &pkh_worker);
        }
    }
#endif
    // Loop over KV heads kh: pack all gqa_passes of kh into the same VTCM set so each KV block is staged ONCE!
    for (int64_t kh = ran_persistent_kh ? kv_heads : 0; kh < kv_heads; ++kh) {
        auto row_of = [&](int64_t token) { return key_row(kh, token); };
        auto tg_of = [&](int64_t g_idx) { return g_idx % groups; };
        auto vh_of = [&](int64_t g_idx) { return kh * gqa_passes + (g_idx / groups); };
        for (int64_t g0 = 0; g0 < total_groups; g0 += set) {
            const int64_t g1 = g0 + set < total_groups ? g0 + set : total_groups, count = g1 - g0;
            // Q tiles (row R = hpk*t + h) and the running state, parallelized across (group, r) = count * 4
            // so all 8 HVX threads stay busy even when count == 4 (e.g. Qwen3-1.7B GQA=2).
            if (use_q_udma) {
                const int64_t total_items = count * 4;
                const unsigned q_elem_b = q_in_fp16 ? 2u : 4u;
                const unsigned q_row_bytes = unsigned(hpk * HeadDim * q_elem_b);
                const unsigned q_src_stride = unsigned(q_heads * HeadDim * q_elem_b);
                const unsigned q_nrows_max = unsigned(32u >> hpk_shift);
                auto qpack_worker = [&](unsigned part, unsigned parts) {
                    const int64_t item_beg = total_items * part / parts;
                    const int64_t item_end = total_items * (part + 1) / parts;
                    if (item_beg >= item_end) return;
                    uint8_t *sbuf[2] = {
                        kbuf + size_t(part * 2u) * q_tile_bytes,
                        kbuf + size_t(part * 2u + 1u) * q_tile_bytes
                    };
                    udma_ring &ring = g_udma_rings[part];
                    auto issue_q = [&](int64_t item, int b) -> udma_descriptor * {
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const int64_t t_start = tg_of(g0 + gi) * group + ((r * 32) >> hpk_shift);
                        if (t_start >= tokens) return nullptr;
                        const unsigned nrows = unsigned((tokens - t_start) < q_nrows_max ? (tokens - t_start) : q_nrows_max);
                        const int64_t h_base = vh_of(g0 + gi) << hpk_shift;
                        const uint8_t *q_src_p = reinterpret_cast<const uint8_t *>(q_base0)
                            + uint64_t(t_start * q_heads + h_base) * uint64_t(HeadDim) * q_elem_b;
                        return attn_stage_rows(ring, q_src_p, sbuf[b], q_row_bytes, q_src_stride, true, nrows);
                    };
                    udma_descriptor *pend[2] = {nullptr, nullptr};
                    pend[0] = issue_q(item_beg, 0);
                    for (int64_t item = item_beg; item < item_end; ++item) {
                        const int cur = int((item - item_beg) & 1), nxt = cur ^ 1;
                        if (item + 1 < item_end) pend[nxt] = issue_q(item + 1, nxt);
                        if (pend[cur]) udma_wait(pend[cur]);
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const int64_t t_start = tg_of(g0 + gi) * group + ((r * 32) >> hpk_shift);
                        const unsigned nrows = (t_start < tokens)
                            ? unsigned((tokens - t_start) < q_nrows_max ? (tokens - t_start) : q_nrows_max) : 0u;
                        const unsigned valid_R = nrows * hpk;
                        const int64_t h_base = vh_of(g0 + gi) << hpk_shift;
                        uint8_t *G = group_at(gi);
                        uint8_t *const q_base_ptr = G + q_part + r * DT * TILE;
                        HVX_Vector vqp[4];
                        for (unsigned hh = 0; hh < hpk; ++hh) {
                            const int64_t hi = h_base + hh;
                            vqp[hh] = hvx_f32(hi < 256 ? head_q_pre[hi] : scale);
                        }
                        if (q_in_fp16) {
                            const _Float16 *const sb_h = reinterpret_cast<const _Float16 *>(sbuf[cur]);
                            for (unsigned p = 0; p < 16; ++p) {
                                const unsigned R0 = 2 * p, R1 = R0 + 1;
                                const HVX_Vector *q0 = (R0 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb_h + R0 * HeadDim) : nullptr;
                                const HVX_Vector *q1 = (R1 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb_h + R1 * HeadDim) : nullptr;
                                const HVX_Vector vqp0 = vqp[R0 & hpk_mask];
                                const HVX_Vector vqp1 = vqp[R1 & hpk_mask];
                                for (unsigned d = 0; d < DT; d += 2) {
                                    HVX_Vector a0_0 = Q6_V_vzero(), a0_1 = Q6_V_vzero();
                                    HVX_Vector a1_0 = Q6_V_vzero(), a1_1 = Q6_V_vzero();
                                    if (q0) {
                                        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(q0[d >> 1]));
                                        a0_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w0), vqp0);
                                        a0_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w0), vqp0);
                                    }
                                    if (q1) {
                                        const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(q1[d >> 1]));
                                        a1_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w1), vqp1);
                                        a1_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w1), vqp1);
                                    }
                                    reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 0) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_0, a1_0);
                                    reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 1) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_1, a1_1);
                                }
                            }
                        } else {
                            const float *const sb = reinterpret_cast<const float *>(sbuf[cur]);
                            for (unsigned p = 0; p < 16; ++p) {
                                const unsigned R0 = 2 * p, R1 = R0 + 1;
                                const HVX_Vector *q0 = (R0 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb + R0 * HeadDim) : nullptr;
                                const HVX_Vector *q1 = (R1 < valid_R) ? reinterpret_cast<const HVX_Vector *>(sb + R1 * HeadDim) : nullptr;
                                const HVX_Vector vqp0 = vqp[R0 & hpk_mask];
                                const HVX_Vector vqp1 = vqp[R1 & hpk_mask];
                                for (unsigned d = 0; d < DT; ++d) {
                                    const HVX_Vector a0 = q0 ? Q6_Vsf_vmpy_VsfVsf(q0[d], vqp0) : Q6_V_vzero();
                                    const HVX_Vector a1 = q1 ? Q6_Vsf_vmpy_VsfVsf(q1[d], vqp1) : Q6_V_vzero();
                                    reinterpret_cast<HVX_Vector *>(q_base_ptr + d * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0, a1);
                                }
                            }
                        }
#if defined(FTT_ATTN_NO_PIPE)
                        HVX_Vector *o = reinterpret_cast<HVX_Vector *>(G + o_part) + r * DT * 32;
                        for (unsigned i = 0; i < DT * 32; ++i) o[i] = Q6_V_vzero();
#endif
                        if constexpr (fused_hmx_o) {
                            HVX_Vector *dt = reinterpret_cast<HVX_Vector *>(G + d_part + r * TILE);
                            for (unsigned i = 0; i < 16; ++i) dt[i] = Q6_V_vzero();
                        }
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                        mv[r] = minus;
                        mv[4 + r] = Q6_V_vzero();
                        mv[8 + r] = Q6_V_vzero();
                    }
                };
                parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(qpack_worker) *>(o))(p, ps); }, &qpack_worker);
            } else {
                parallel_for(count * 4, [&](int64_t begin, int64_t end) {
                    const _Float16 *const qh_base = q_rot_in_vtcm
                        ? reinterpret_cast<const _Float16 *>(base + q_rot_vtcm_off)
                        : (q_in_fp16 ? reinterpret_cast<const _Float16 *>(q_base0) : nullptr);
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const int64_t t0 = tg_of(g0 + gi) * group;
                        const int64_t vh = vh_of(g0 + gi);
                        uint8_t *G = group_at(gi);
                        uint8_t *const q_base_ptr = G + q_part + r * DT * TILE;
                        if (q_in_fp16) {
                            for (unsigned p = 0; p < 16; ++p) {
                                const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                                const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                const bool ok1 = (t0 + (R1 >> hpk_shift)) < tokens;
                                const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                const int64_t h1 = (vh << hpk_shift) + (R1 & hpk_mask);
                                const _Float16 *q0 = ok0 ? (qh_base + ((t0 + (R0 >> hpk_shift)) * q_heads + h0) * HeadDim) : nullptr;
                                const _Float16 *q1 = ok1 ? (qh_base + ((t0 + (R1 >> hpk_shift)) * q_heads + h1) * HeadDim) : nullptr;
                                const HVX_Vector vqp0 = hvx_f32(h0 < 256 ? head_q_pre[h0] : scale);
                                const HVX_Vector vqp1 = hvx_f32(h1 < 256 ? head_q_pre[h1] : scale);
                                for (unsigned d = 0; d < DT; d += 2) {
                                    HVX_Vector a0_0 = Q6_V_vzero(), a0_1 = Q6_V_vzero();
                                    HVX_Vector a1_0 = Q6_V_vzero(), a1_1 = Q6_V_vzero();
                                    if (q0) {
                                        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(*reinterpret_cast<const HVX_UVector *>(q0 + d * 32)));
                                        a0_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w0), vqp0);
                                        a0_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w0), vqp0);
                                    }
                                    if (q1) {
                                        const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(*reinterpret_cast<const HVX_UVector *>(q1 + d * 32)));
                                        a1_0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w1), vqp1);
                                        a1_1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w1), vqp1);
                                    }
                                    reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 0) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_0, a1_0);
                                    reinterpret_cast<HVX_Vector *>(q_base_ptr + (d + 1) * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0_1, a1_1);
                                }
                            }
                        } else {
                            const uint64_t q_row_b = uint64_t(HeadDim) * 4ull;
                            const uint64_t q_pair_b = q_row_b * 2ull;
                            auto fetch_qp = [&](unsigned pp) {
                                if (pp >= 16u) return;
                                const unsigned R0f = r * 32 + 2 * pp;
                                if ((t0 + (R0f >> hpk_shift)) < tokens) {
                                    const int64_t h0f = (vh << hpk_shift) + (R0f & hpk_mask);
                                    Q6_l2fetch_AP(const_cast<float *>(query_at((t0 + (R0f >> hpk_shift)) * q_heads + h0f)),
                                                  (q_pair_b << 32) | (q_pair_b << 16) | 1u);
                                }
                            };
                            fetch_qp(0); fetch_qp(1);
                            for (unsigned p = 0; p < 16; ++p) {
                                fetch_qp(p + 2);
                                const unsigned R0 = r * 32 + 2 * p, R1 = R0 + 1;
                                const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                const bool ok1 = (t0 + (R1 >> hpk_shift)) < tokens;
                                const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                const int64_t h1 = (vh << hpk_shift) + (R1 & hpk_mask);
                                const float *q0 = ok0 ? query_at((t0 + (R0 >> hpk_shift)) * q_heads + h0) : nullptr;
                                const float *q1 = ok1 ? query_at((t0 + (R1 >> hpk_shift)) * q_heads + h1) : nullptr;
                                const HVX_Vector vqp0 = hvx_f32(h0 < 256 ? head_q_pre[h0] : scale);
                                const HVX_Vector vqp1 = hvx_f32(h1 < 256 ? head_q_pre[h1] : scale);
                                for (unsigned d = 0; d < DT; ++d) {
                                    const HVX_Vector a0 = q0 ? Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(q0 + d * 32), vqp0) : Q6_V_vzero();
                                    const HVX_Vector a1 = q1 ? Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(q1 + d * 32), vqp1) : Q6_V_vzero();
                                    reinterpret_cast<HVX_Vector *>(q_base_ptr + d * TILE)[p] = Q6_Vhf_vcvt_VsfVsf(a0, a1);
                                }
                            }
                        }
#if defined(FTT_ATTN_NO_PIPE)
                        HVX_Vector *o = reinterpret_cast<HVX_Vector *>(G + o_part) + r * DT * 32;
                        for (unsigned i = 0; i < DT * 32; ++i) o[i] = Q6_V_vzero();
#endif
                        if constexpr (fused_hmx_o) {
                            HVX_Vector *dt = reinterpret_cast<HVX_Vector *>(G + d_part + r * TILE);
                            for (unsigned i = 0; i < 16; ++i) dt[i] = Q6_V_vzero();
                        }
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                        mv[r] = minus;
                        mv[4 + r] = Q6_V_vzero();
                        mv[8 + r] = Q6_V_vzero();
                    }
                });
            }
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
                const bool bypass = use_stage_bypass || ((b + 1) * BC <= position);
                if (use_stage)
                    stage_tiles_dma<HeadDim, NKT>(row_of, value_offset, b * BC, begin, end, kd, vd,
                                                  base + eff_vtcm_bytes - (part + 1) * stage_part, g_udma_rings[part], bypass);
                else
                    stage_tiles<HeadDim, NKT>(row_of, value_offset, b * BC, begin, end, kd, vd);
            };
            auto s_b_range = [&](int64_t b, int64_t gi_begin, int64_t gi_end) {
                uint8_t *kd = kslot(b);
                uint32_t last_off = ~0u;
                for (int64_t gi = gi_begin; gi < gi_end; ++gi) {
                    const unsigned nk = nk_b(b, g0 + gi);
                    uint8_t *G = group_at(gi);
                    for (unsigned r = 0; r < 4; ++r)
                        for (unsigned j = 0; j < nk; ++j) {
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
                if constexpr (fused_hmx_o) {
                    const uint32_t o_dst_base = (b & 1) ? o_part : pv_part;
                    const uint32_t o_src_base = (b & 1) ? pv_part : o_part;
                    for (int64_t gi = gi_begin; gi < gi_end; ++gi) {
                        const unsigned nk = nk_b(b, g0 + gi);
                        if (!nk) continue;
                        uint8_t *G = group_at(gi);
                        for (unsigned r = 0; r < 4; ++r) {
                            uint8_t *d_tile = G + d_part + r * TILE;
                            uint8_t *p_tile = G + s_part + r * NKT * TILE;
                            for (unsigned n = 0; n < DT; ++n) {
                                if (b > 0) mm(d_tile, G + o_src_base + (r * DT + n) * TILE, 1);
                                mm(p_tile, vd + n * NKT * TILE, nk);
                                last_off = uint32_t(G + o_dst_base + (r * DT + n) * TILE - base);
                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_off))
                                    __builtin_trap();
                            }
                        }
                    }
                } else {
                    for (int64_t gi = gi_begin; gi < gi_end; ++gi) {
                        const unsigned nk = nk_b(b, g0 + gi);
                        if (!nk) continue;
                        uint8_t *G = group_at(gi);
                        for (unsigned r = 0; r < 4; ++r)
                            for (unsigned n = 0; n < DT; ++n) {
                                mm(G + s_part + r * NKT * TILE, vd + n * NKT * TILE, nk);
                                last_off = uint32_t(G + pv_part + (r * DT + n) * TILE - base);
                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_off))
                                    __builtin_trap();
                            }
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
            // SoftmaxF16 (Iter 4): 100% pure-HVX 32-row tile online softmax — ZERO lane0()/hvx_f32()/expf(),
            // ZERO scalar VTCM accesses, log2(e) pre-baked into Q, 1 hvx_exp2_f16 per 32 rows for c, and
            // 1 Q6_vscatter_QRMVhV per 32 rows writing D = diag(c) directly to VTCM for HMX-fused O!
            auto sm_b = [&](int64_t sb, int64_t begin, int64_t end) {  // item = gi * 4 + r (32 rows per item)
                if (use_f16_sm) {
                    const HVX_Vector zero_v = Q6_V_vzero();
                    const HVX_Vector minus_hf = Q6_Vh_vsplat_R(0xFBFF);  // -65504
                    const HVX_Vector minus_hf_sf = hvx_f32(-65504.0f);
                    const HVX_Vector m24_sf = hvx_f32(-24.0f);
                    const HVX_Vector repl4 = *reinterpret_cast<const HVX_Vector *>(k_repl4_tbl);
                    const HVX_Vector d_offsets = *reinterpret_cast<const HVX_Vector *>(k_diag_scatter_off);
                    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32 * 2);
                    alignas(128) int16_t lane_keys_b[64];
                    for (int k = 0; k < 64; ++k) lane_keys_b[k] = int16_t(k / 2);
                    const HVX_Vector lane_keys = *reinterpret_cast<const HVX_Vector *>(lane_keys_b);
                    const int64_t sb_end_key = sb * BC + BC - 1;
                    uint8_t *last_d_tile = nullptr;
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const unsigned nk = nk_b(sb, g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = tg_of(g0 + gi) * group;
                        uint8_t *G = group_at(gi);
                        HVX_Vector *__restrict s_tile = reinterpret_cast<HVX_Vector *>(G + s_part + r * NKT * TILE);
                        HVX_Vector *__restrict mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                        const HVX_Vector m_prev_sf = mv[r];
                        const HVX_Vector l_prev_sf = mv[4 + r];
                        const HVX_Vector m_prev_cl = Q6_Vsf_vmax_VsfVsf(m_prev_sf, minus_hf_sf);
                        const HVX_Vector m_prev_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(m_prev_cl, m_prev_cl));
                        HVX_Vector ps_tile_sf = zero_v;
                        HVX_Vector ps_hf[2] = {};
                        if (any_downscaled) {
                            alignas(128) float ps_buf[32];
                            const int64_t h_base = vh_of(g0 + gi) << hpk_shift;
                            for (unsigned i = 0; i < 32; ++i) {
                                const int64_t hi = h_base + (i & hpk_mask);
                                ps_buf[i] = (hi < 256) ? head_post_scale[hi] : 1.0f;
                            }
                            ps_tile_sf = *reinterpret_cast<const HVX_Vector *>(ps_buf);
                            const float p0 = (h_base + 0 < 256) ? head_post_scale[h_base + 0] : 1.0f;
                            const float p1 = (h_base + 1 < 256) ? head_post_scale[h_base + 1] : 1.0f;
                            ps_hf[0] = Q6_Vhf_vcvt_VsfVsf(hvx_f32(p0), hvx_f32(p1));
                            if (hpk == 4u) {
                                const float p2 = (h_base + 2 < 256) ? head_post_scale[h_base + 2] : 1.0f;
                                const float p3 = (h_base + 3 < 256) ? head_post_scale[h_base + 3] : 1.0f;
                                ps_hf[1] = Q6_Vhf_vcvt_VsfVsf(hvx_f32(p2), hvx_f32(p3));
                            } else {
                                ps_hf[1] = ps_hf[0];
                            }
                        }
                        HVX_Vector m_new_hf = zero_v;
                        HVX_Vector sum_sf = zero_v;
                        int64_t lim_tile_min = position + t0 + ((r * 32) >> hpk_shift);
                        if (lim_tile_min > kvlen - 1) lim_tile_min = kvlen - 1;
                        if (nk == NKT && lim_tile_min >= sb_end_key) {
                            // 97%+ of 4K/8K tiles: ALL 16 row-pairs fully unmasked, ZERO branches, ZERO stack spills, ZERO scalar!
                            // Reduce sum in qf16 (5 ops instead of 10 FP32 ops + Wsf_vcvt + vshuff) and convert ONCE after loop!
                            HVX_Vector sum_new_hf = zero_v;
                            if constexpr (NKT == 8) {
                                if (!any_downscaled) {
                                    for (unsigned q = 0; q < 16; ++q) {
                                        HVX_Vector *__restrict s_row = s_tile + q;
                                        HVX_Vector v0 = s_row[0 * 16], v1 = s_row[1 * 16], v2 = s_row[2 * 16], v3 = s_row[3 * 16];
                                        HVX_Vector v4 = s_row[4 * 16], v5 = s_row[5 * 16], v6 = s_row[6 * 16], v7 = s_row[7 * 16];
                                        HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(
                                            Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v0, v1), Q6_Vhf_vmax_VhfVhf(v2, v3)),
                                            Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v4, v5), Q6_Vhf_vmax_VhfVhf(v6, v7)));
                                        for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                        const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                        const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                        const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                        m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                        v0 = hvx_sub_hf(v0, m_pair); v1 = hvx_sub_hf(v1, m_pair);
                                        v2 = hvx_sub_hf(v2, m_pair); v3 = hvx_sub_hf(v3, m_pair);
                                        hvx_exp2_f16_x4(v0, v1, v2, v3, p_shift);
                                        s_row[0 * 16] = v0; s_row[1 * 16] = v1; s_row[2 * 16] = v2; s_row[3 * 16] = v3;
                                        const HVX_Vector sum03 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1), Q6_Vqf16_vadd_VhfVhf(v2, v3));
                                        v4 = hvx_sub_hf(v4, m_pair); v5 = hvx_sub_hf(v5, m_pair);
                                        v6 = hvx_sub_hf(v6, m_pair); v7 = hvx_sub_hf(v7, m_pair);
                                        hvx_exp2_f16_x4(v4, v5, v6, v7, p_shift);
                                        s_row[4 * 16] = v4; s_row[5 * 16] = v5; s_row[6 * 16] = v6; s_row[7 * 16] = v7;
                                        const HVX_Vector sum47 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v4, v5), Q6_Vqf16_vadd_VhfVhf(v6, v7));
                                        HVX_Vector sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum03, sum47);
                                        for (int s = 64; s >= 4; s >>= 1)
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_V_vror_VR(sum_qf, s));
                                        sum_new_hf = Q6_V_vmux_QVV(p_w, Q6_Vhf_equals_Vqf16(sum_qf), sum_new_hf);
                                    }
                                } else {
                                    for (unsigned q = 0; q < 16; ++q) {
                                        HVX_Vector *__restrict s_row = s_tile + q;
                                        const HVX_Vector ps_p = ps_hf[q & 1];
                                        HVX_Vector v0 = s_row[0 * 16], v1 = s_row[1 * 16], v2 = s_row[2 * 16], v3 = s_row[3 * 16];
                                        HVX_Vector v4 = s_row[4 * 16], v5 = s_row[5 * 16], v6 = s_row[6 * 16], v7 = s_row[7 * 16];
                                        HVX_Vector mx = Q6_Vhf_vmax_VhfVhf(
                                            Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v0, v1), Q6_Vhf_vmax_VhfVhf(v2, v3)),
                                            Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(v4, v5), Q6_Vhf_vmax_VhfVhf(v6, v7)));
                                        for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                        const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                        const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                        const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                        m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                        v0 = hvx_mul_hf(hvx_sub_hf(v0, m_pair), ps_p);
                                        v1 = hvx_mul_hf(hvx_sub_hf(v1, m_pair), ps_p);
                                        v2 = hvx_mul_hf(hvx_sub_hf(v2, m_pair), ps_p);
                                        v3 = hvx_mul_hf(hvx_sub_hf(v3, m_pair), ps_p);
                                        hvx_exp2_f16_x4(v0, v1, v2, v3, p_shift);
                                        s_row[0 * 16] = v0; s_row[1 * 16] = v1; s_row[2 * 16] = v2; s_row[3 * 16] = v3;
                                        const HVX_Vector sum03 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v0, v1), Q6_Vqf16_vadd_VhfVhf(v2, v3));
                                        v4 = hvx_mul_hf(hvx_sub_hf(v4, m_pair), ps_p);
                                        v5 = hvx_mul_hf(hvx_sub_hf(v5, m_pair), ps_p);
                                        v6 = hvx_mul_hf(hvx_sub_hf(v6, m_pair), ps_p);
                                        v7 = hvx_mul_hf(hvx_sub_hf(v7, m_pair), ps_p);
                                        hvx_exp2_f16_x4(v4, v5, v6, v7, p_shift);
                                        s_row[4 * 16] = v4; s_row[5 * 16] = v5; s_row[6 * 16] = v6; s_row[7 * 16] = v7;
                                        const HVX_Vector sum47 = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(v4, v5), Q6_Vqf16_vadd_VhfVhf(v6, v7));
                                        HVX_Vector sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum03, sum47);
                                        for (int s = 64; s >= 4; s >>= 1)
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_V_vror_VR(sum_qf, s));
                                        sum_new_hf = Q6_V_vmux_QVV(p_w, Q6_Vhf_equals_Vqf16(sum_qf), sum_new_hf);
                                    }
                                }
                            } else {
                                // Generic zero-spill unmasked fast path for any NKT (e.g. NKT=14 or NKT=7 = 0% stage imbalance!)
                                for (unsigned q = 0; q < 16; ++q) {
                                    HVX_Vector *__restrict s_row = s_tile + q;
                                    HVX_Vector mx = s_row[0];
                                    for (unsigned j = 1; j < NKT; ++j) mx = Q6_Vhf_vmax_VhfVhf(mx, s_row[j * 16]);
                                    for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                    const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                    const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                    const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                    m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                    HVX_Vector sum_qf = Q6_Vqf16_vadd_VhfVhf(zero_v, zero_v);
                                    if (!any_downscaled) {
                                        unsigned j = 0;
                                        for (; j + 3 < NKT; j += 4) {
                                            HVX_Vector p0 = hvx_sub_hf(s_row[(j + 0) * 16], m_pair);
                                            HVX_Vector p1 = hvx_sub_hf(s_row[(j + 1) * 16], m_pair);
                                            HVX_Vector p2 = hvx_sub_hf(s_row[(j + 2) * 16], m_pair);
                                            HVX_Vector p3 = hvx_sub_hf(s_row[(j + 3) * 16], m_pair);
                                            hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                            s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                            s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(p0, p1), Q6_Vqf16_vadd_VhfVhf(p2, p3)));
                                        }
                                        for (; j + 1 < NKT; j += 2) {
                                            HVX_Vector p0 = hvx_sub_hf(s_row[(j + 0) * 16], m_pair);
                                            HVX_Vector p1 = hvx_sub_hf(s_row[(j + 1) * 16], m_pair);
                                            hvx_exp2_f16_x2(p0, p1, p_shift);
                                            s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_VhfVhf(p0, p1));
                                        }
                                        for (; j < NKT; ++j) {
                                            HVX_Vector p = hvx_exp2_f16(hvx_sub_hf(s_row[j * 16], m_pair), p_shift);
                                            s_row[j * 16] = p;
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf, p);
                                        }
                                    } else {
                                        const HVX_Vector ps_p = ps_hf[q & 1];
                                        unsigned j = 0;
                                        for (; j + 3 < NKT; j += 4) {
                                            HVX_Vector p0 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 0) * 16], m_pair), ps_p);
                                            HVX_Vector p1 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 1) * 16], m_pair), ps_p);
                                            HVX_Vector p2 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 2) * 16], m_pair), ps_p);
                                            HVX_Vector p3 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 3) * 16], m_pair), ps_p);
                                            hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                            s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                            s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vadd_VhfVhf(p0, p1), Q6_Vqf16_vadd_VhfVhf(p2, p3)));
                                        }
                                        for (; j + 1 < NKT; j += 2) {
                                            HVX_Vector p0 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 0) * 16], m_pair), ps_p);
                                            HVX_Vector p1 = hvx_mul_hf(hvx_sub_hf(s_row[(j + 1) * 16], m_pair), ps_p);
                                            hvx_exp2_f16_x2(p0, p1, p_shift);
                                            s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_Vqf16_vadd_VhfVhf(p0, p1));
                                        }
                                        for (; j < NKT; ++j) {
                                            HVX_Vector p = hvx_exp2_f16(hvx_mul_hf(hvx_sub_hf(s_row[j * 16], m_pair), ps_p), p_shift);
                                            s_row[j * 16] = p;
                                            sum_qf = Q6_Vqf16_vadd_Vqf16Vhf(sum_qf, p);
                                        }
                                    }
                                    for (int s = 64; s >= 4; s >>= 1)
                                        sum_qf = Q6_Vqf16_vadd_Vqf16Vqf16(sum_qf, Q6_V_vror_VR(sum_qf, s));
                                    sum_new_hf = Q6_V_vmux_QVV(p_w, Q6_Vhf_equals_Vqf16(sum_qf), sum_new_hf);
                                }
                            }
                            sum_sf = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(sum_new_hf)));
                        } else {
                            for (unsigned q = 0; q < 16; ++q) {
                                HVX_Vector *__restrict s_row = s_tile + q;
                                const unsigned R0 = r * 32 + 2 * q;
                                int64_t lim = position + t0 + (R0 >> hpk_shift);
                                if (lim > kvlen - 1) lim = kvlen - 1;
                                HVX_Vector x[NKT];
                                HVX_Vector mx = minus_hf;
                                for (unsigned j = 0; j < nk; ++j) {
                                    HVX_Vector v = s_row[j * 16];
                                    const int rel = int(lim - (sb * BC + 32 * j));
                                    if (rel < 31)
                                        v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_keys, Q6_Vh_vsplat_R(rel < -1 ? -1 : rel)), minus_hf, v);
                                    x[j] = v;
                                    mx = Q6_Vhf_vmax_VhfVhf(mx, v);
                                }
                                for (int s = 64; s >= 4; s >>= 1) mx = Q6_Vhf_vmax_VhfVhf(mx, Q6_V_vror_VR(mx, s));
                                const HVX_Vector m_old_pair = Q6_V_vdelta_VV(Q6_V_vror_VR(m_prev_hf, 4 * q), repl4);
                                const HVX_Vector m_pair = Q6_Vhf_vmax_VhfVhf(m_old_pair, mx);
                                const HVX_VectorPred p_w = Q6_Q_and_QQn(Q6_Q_vsetq_R(4 * (q + 1)), Q6_Q_vsetq_R(4 * q));
                                m_new_hf = Q6_V_vmux_QVV(p_w, m_pair, m_new_hf);
                                HVX_Vector sum_hf = zero_v;
                                unsigned j = 0;
                                if (!any_downscaled) {
                                    for (; j + 3 < nk; j += 4) {
                                        HVX_Vector p0 = hvx_sub_hf(x[j + 0], m_pair), p1 = hvx_sub_hf(x[j + 1], m_pair);
                                        HVX_Vector p2 = hvx_sub_hf(x[j + 2], m_pair), p3 = hvx_sub_hf(x[j + 3], m_pair);
                                        hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                        s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                        s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                        sum_hf = hvx_add_hf(sum_hf, hvx_add_hf(hvx_add_hf(p0, p1), hvx_add_hf(p2, p3)));
                                    }
                                    for (; j < nk; ++j) {
                                        const HVX_Vector p = hvx_exp2_f16(hvx_sub_hf(x[j], m_pair), p_shift);
                                        s_row[j * 16] = p;
                                        sum_hf = hvx_add_hf(sum_hf, p);
                                    }
                                } else {
                                    const HVX_Vector ps_p = ps_hf[q & 1];
                                    for (; j + 3 < nk; j += 4) {
                                        HVX_Vector p0 = hvx_mul_hf(hvx_sub_hf(x[j + 0], m_pair), ps_p);
                                        HVX_Vector p1 = hvx_mul_hf(hvx_sub_hf(x[j + 1], m_pair), ps_p);
                                        HVX_Vector p2 = hvx_mul_hf(hvx_sub_hf(x[j + 2], m_pair), ps_p);
                                        HVX_Vector p3 = hvx_mul_hf(hvx_sub_hf(x[j + 3], m_pair), ps_p);
                                        hvx_exp2_f16_x4(p0, p1, p2, p3, p_shift);
                                        s_row[(j + 0) * 16] = p0; s_row[(j + 1) * 16] = p1;
                                        s_row[(j + 2) * 16] = p2; s_row[(j + 3) * 16] = p3;
                                        sum_hf = hvx_add_hf(sum_hf, hvx_add_hf(hvx_add_hf(p0, p1), hvx_add_hf(p2, p3)));
                                    }
                                    for (; j < nk; ++j) {
                                        const HVX_Vector p = hvx_exp2_f16(hvx_mul_hf(hvx_sub_hf(x[j], m_pair), ps_p), p_shift);
                                        s_row[j * 16] = p;
                                        sum_hf = hvx_add_hf(sum_hf, p);
                                    }
                                }
                                const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(sum_hf);
                                HVX_Vector rs0 = Q6_V_lo_W(sw), rs1 = Q6_V_hi_W(sw);
                                for (int k = 64; k >= 4; k >>= 1) {
                                    rs0 = Q6_Vsf_vadd_VsfVsf(rs0, Q6_V_vror_VR(rs0, k));
                                    rs1 = Q6_Vsf_vadd_VsfVsf(rs1, Q6_V_vror_VR(rs1, k));
                                }
                                const HVX_Vector sum_pair = Q6_V_lo_W(Q6_W_vshuff_VVR(rs1, rs0, -4));
                                const HVX_VectorPred p_sf = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8 * (q + 1)), Q6_Q_vsetq_R(8 * q));
                                sum_sf = Q6_V_vmux_QVV(p_sf, sum_pair, sum_sf);
                            }
                        }
                        // All 32 rows of tile (gi, r) updated in pure HVX: 1 single hvx_exp2_f16 + 1 Q6_vscatter_QRMVhV!
                        const HVX_Vector m_new_sf = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(m_new_hf)));
                        HVX_Vector c_hf, c_sf;
                        if (sb == 0) {
                            c_hf = zero_v;
                            c_sf = zero_v;
                        } else {
                            HVX_Vector diff_sf = Q6_Vsf_vsub_VsfVsf(m_prev_sf, m_new_sf);
                            if (any_downscaled) diff_sf = Q6_Vsf_vmpy_VsfVsf(diff_sf, ps_tile_sf);
                            diff_sf = Q6_Vsf_vmax_VsfVsf(diff_sf, m24_sf);
                            const HVX_Vector diff_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(diff_sf, diff_sf));
                            c_hf = hvx_exp2_f16(diff_hf);
                            c_sf = Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(c_hf)));
                        }
                        mv[r] = m_new_sf;
                        mv[4 + r] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(l_prev_sf, c_sf), sum_sf);
                        if constexpr (fused_hmx_o) {
                            if (sb > 0) {
                                uint8_t *d_tile = G + d_part + r * TILE;
                                Q6_vscatter_QRMVhV(q32, reinterpret_cast<uintptr_t>(d_tile), TILE - 1, d_offsets, c_hf);
                                last_d_tile = d_tile;
                            }
                        } else {
                            mv[8 + r] = c_sf;
                        }
                    }
                    if constexpr (fused_hmx_o) {
                        if (last_d_tile) {
                            const HVX_Vector rel = *reinterpret_cast<const volatile HVX_Vector *>(last_d_tile);
                            (void)rel;
                        }
                    }
                } else {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const unsigned nk = nk_b(sb, g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = tg_of(g0 + gi) * group;
                        uint8_t *G = group_at(gi);
                        uint8_t *stile = G + s_part;
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                        alignas(128) float m_buf[32], l_buf[32], c_buf[32];
                        *reinterpret_cast<HVX_Vector *>(m_buf) = mv[r];
                        *reinterpret_cast<HVX_Vector *>(l_buf) = mv[4 + r];
                        for (unsigned q = 0; q < 16; ++q) {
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
                                const unsigned local_r = 2 * q + par;
                                const unsigned R = r * 32 + local_r;
                                const int64_t h_idx = (vh_of(g0 + gi) << hpk_shift) + (R & hpk_mask);
                                const HVX_Vector hscale = hvx_f32(h_idx < 256 ? head_post_scale[h_idx] : 1.0f);
                                int64_t lim = position + t0 + (R >> hpk_shift);
                                if (lim > kvlen - 1) lim = kvlen - 1;
                                HVX_Vector mx = minus;
                                for (unsigned j = 0; j < nk; ++j) {
                                    const int rel = int(lim - (sb * BC + 32 * j));
                                    HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], hscale);
                                    v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(rel)), minus, v);
                                    x[par][j] = v;
                                    mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                                }
                                const HVX_Vector mold = hvx_f32(m_buf[local_r]), mnew = Q6_Vsf_vmax_VsfVsf(mold, hmax(mx));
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
                                const float c_val = lane0(e[NKT]);
                                c_buf[local_r] = c_val;
                                m_buf[local_r] = lane0(mnew);
                                l_buf[local_r] = l_buf[local_r] * c_val + lane0(hsum(sum));
                            }
                            for (unsigned j = 0; j < nk; ++j)
                                reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] = Q6_Vhf_vcvt_VsfVsf(x[0][j], x[1][j]);
                        }
                        mv[r] = *reinterpret_cast<const HVX_Vector *>(m_buf);
                        mv[4 + r] = *reinterpret_cast<const HVX_Vector *>(l_buf);
                        mv[8 + r] = *reinterpret_cast<const HVX_Vector *>(c_buf);
                    }
                }
            };
            auto ou_b = [&](int64_t ob, int64_t begin, int64_t end) {  // O = diag(c) O + P V of block ob (only !fused_hmx_o)
                if constexpr (!fused_hmx_o) {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item / (4 * DT);
                        if (!nk_b(ob, g0 + gi)) continue;
                        const unsigned r = unsigned(item % (4 * DT)) / DT, n = unsigned(item % DT);
                        uint8_t *G = group_at(gi);
                        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + pv_part + (r * DT + n) * TILE);
                        HVX_Vector *oo = reinterpret_cast<HVX_Vector *>(G + o_part) + (r * DT + n) * 32;
                        if (ob == 0) {
                            for (unsigned q = 0; q < 16; ++q) {
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                                oo[2 * q] = Q6_V_lo_W(w);
                                oo[2 * q + 1] = Q6_V_hi_W(w);
                            }
                        } else {
                            // Pure-HVX load of c_vec[r] from VTCM into private stack (ZERO scalar VTCM reads!)
                            alignas(128) float cf[32];
                            *reinterpret_cast<HVX_Vector *>(cf) = reinterpret_cast<const HVX_Vector *>(G + m_part)[8 + r];
                            for (unsigned q = 0; q < 16; q += 2) {
                                const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(t[q + 0]);
                                const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(t[q + 1]);
                                const float f0 = cf[2 * q + 0], f1 = cf[2 * q + 1], f2 = cf[2 * q + 2], f3 = cf[2 * q + 3];
                                if (f0 == 1.0f && f1 == 1.0f && f2 == 1.0f && f3 == 1.0f) {
                                    oo[2 * q + 0] = Q6_Vsf_vadd_VsfVsf(oo[2 * q + 0], Q6_V_lo_W(w0));
                                    oo[2 * q + 1] = Q6_Vsf_vadd_VsfVsf(oo[2 * q + 1], Q6_V_hi_W(w0));
                                    oo[2 * q + 2] = Q6_Vsf_vadd_VsfVsf(oo[2 * q + 2], Q6_V_lo_W(w1));
                                    oo[2 * q + 3] = Q6_Vsf_vadd_VsfVsf(oo[2 * q + 3], Q6_V_hi_W(w1));
                                } else {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                                    int32_t b0, b1, b2, b3;
                                    memcpy(&b0, &f0, 4); memcpy(&b1, &f1, 4); memcpy(&b2, &f2, 4); memcpy(&b3, &f3, 4);
                                    const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfRsf(oo[2 * q + 0], b0);
                                    const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfRsf(oo[2 * q + 1], b1);
                                    const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfRsf(oo[2 * q + 2], b2);
                                    const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfRsf(oo[2 * q + 3], b3);
#else
                                    const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(oo[2 * q + 0], hvx_f32(f0));
                                    const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(oo[2 * q + 1], hvx_f32(f1));
                                    const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(oo[2 * q + 2], hvx_f32(f2));
                                    const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(oo[2 * q + 3], hvx_f32(f3));
#endif
                                    oo[2 * q + 0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, Q6_V_lo_W(w0)));
                                    oo[2 * q + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, Q6_V_hi_W(w0)));
                                    oo[2 * q + 2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p2, Q6_V_lo_W(w1)));
                                    oo[2 * q + 3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p3, Q6_V_hi_W(w1)));
                                }
                            }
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
            const unsigned total_tiles = unsigned(count * 4);
            if constexpr (fused_hmx_o) {
                if (count >= 2 && pool_parts >= 2 && total_tiles <= 256u && nblocks <= 256) {
                    // Per-tile streaming HMX + dynamic work-stealing across all total_tiles (0% sm_b imbalance!):
                    // Workers wake after the first S tile (~1 us) instead of waiting for 16 tiles, steal all total_tiles
                    // dynamically (32/7 = 4.57 waves vs 6 waves = -24% sm_b!), and workers finishing 4 tiles immediately
                    // overlap stage_b(b+2) with the remaining workers' 5th tile!
                    alignas(64) unsigned s_done_tiles = 0;
                    alignas(64) unsigned pv_done_blk = 0;
                    alignas(64) unsigned stage_cnt = 0;
                    alignas(64) unsigned sm_next_b[256] = {};
                    alignas(64) unsigned sm_done_flag[256] = {};
                    auto job_stream = [&](unsigned part) {
                        const unsigned nw = pool_parts - 1;
                        if (part == 0) {
                            with_hmx([&] {
                                hexkl_micro_hmx_acc_clear_f16();
                                for (int64_t b = 0; b < nblocks; ++b) {
                                    const unsigned ub = unsigned(b);
#if defined(FTT_ATTN_PROFILE)
                                    uint64_t _tw0 = HAP_perf_get_time_us();
#endif
                                    if (b > 0) {
                                        while (__atomic_load_n(&stage_cnt, __ATOMIC_ACQUIRE) < ub * nw)
                                            __asm__ __volatile__("pause(#8)" ::: "memory");
                                    }
#if defined(FTT_ATTN_PROFILE)
                                    g_attn_prof.hmx_wait_us += HAP_perf_get_time_us() - _tw0;
#endif
                                    uint8_t *kd = kslot(b);
                                    for (unsigned item = 0; item < total_tiles; ++item) {
#if defined(FTT_ATTN_PROFILE)
                                        uint64_t _ts0 = HAP_perf_get_time_us();
#endif
                                        const int64_t gi = item >> 2;
                                        const unsigned r = item & 3u;
                                        const unsigned nk = nk_b(b, g0 + gi);
                                        uint32_t last_off = ~0u;
                                        if (nk) {
                                            uint8_t *G = group_at(gi);
                                            for (unsigned j = 0; j < nk; ++j) {
                                                mm(G + q_part + r * DT * TILE, kd + j * DT * TILE, DT);
                                                last_off = uint32_t(G + s_part + (r * NKT + j) * TILE - base);
                                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, last_off)) __builtin_trap();
                                            }
                                        }
                                        // Release every tile for first 8 tiles (instant worker wakeup), then every 2 tiles!
                                        const bool do_pub = (item < 8u) || ((item & 1u) == 1u) || (item + 1u == total_tiles);
                                        if (do_pub) {
                                            if (last_off != ~0u) {
                                                const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + last_off);
                                                (void)probe;
                                            }
                                            __atomic_store_n(&s_done_tiles, ub * total_tiles + item + 1u, __ATOMIC_RELEASE);
                                        }
#if defined(FTT_ATTN_PROFILE)
                                        g_attn_prof.s_us += HAP_perf_get_time_us() - _ts0;
#endif
                                    }
                                    uint8_t *vd = kslot(b) + NKT * DT * TILE;
                                    const uint32_t o_dst_base = (b & 1) ? o_part : pv_part;
                                    const uint32_t o_src_base = (b & 1) ? pv_part : o_part;
                                    uint32_t pv_last_off = ~0u;
                                    for (unsigned item = 0; item < total_tiles; ++item) {
#if defined(FTT_ATTN_PROFILE)
                                        uint64_t _tw1 = HAP_perf_get_time_us();
#endif
                                        while (__atomic_load_n(&sm_done_flag[item], __ATOMIC_ACQUIRE) <= ub)
                                            __asm__ __volatile__("pause(#8)" ::: "memory");
#if defined(FTT_ATTN_PROFILE)
                                        uint64_t _tp0 = HAP_perf_get_time_us();
                                        g_attn_prof.hmx_wait_us += _tp0 - _tw1;
#endif
                                        const int64_t gi = item >> 2;
                                        const unsigned r = item & 3u;
                                        const unsigned nk = nk_b(b, g0 + gi);
                                        if (nk) {
                                            uint8_t *G = group_at(gi);
                                            uint8_t *d_tile = G + d_part + r * TILE;
                                            uint8_t *p_tile = G + s_part + r * NKT * TILE;
                                            for (unsigned n = 0; n < DT; ++n) {
                                                if (b > 0) mm(d_tile, G + o_src_base + (r * DT + n) * TILE, 1);
                                                mm(p_tile, vd + n * NKT * TILE, nk);
                                                pv_last_off = uint32_t(G + o_dst_base + (r * DT + n) * TILE - base);
                                                if (hexkl_micro_hmx_acc_read_f16(base, cfg, pv_last_off)) __builtin_trap();
                                            }
                                        }
#if defined(FTT_ATTN_PROFILE)
                                        g_attn_prof.pv_us += HAP_perf_get_time_us() - _tp0;
#endif
                                    }
                                    if (pv_last_off != ~0u) {
                                        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(base + pv_last_off);
                                        (void)probe;
                                    }
                                    __atomic_store_n(&pv_done_blk, ub + 1u, __ATOMIC_RELEASE);
                                }
                            });
                            return;
                        }
                        const unsigned w = part - 1;
                        for (int64_t b = 0; b < nblocks; ++b) {
                            const unsigned ub = unsigned(b);
                            const unsigned nk_next = b + 1 < nblocks ? nkset_b(b + 1) : 0;
                            if (b >= 2 && nk_next) {
                                // Ensure kslot((b+1)%3) == kslot((b-2)%3) is free (pv(b-2) done)!
                                while (__atomic_load_n(&pv_done_blk, __ATOMIC_ACQUIRE) < ub - 1u)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
                            }
#if defined(FTT_ATTN_PROFILE)
                            uint64_t _t0 = (w == 0) ? HAP_perf_get_time_us() : 0;
#endif
                            if (nk_next) stage_b(b + 1, nk_next * w / nw, nk_next * (w + 1) / nw, part);
#if defined(FTT_ATTN_PROFILE)
                            if (w == 0) g_attn_prof.stage_us += HAP_perf_get_time_us() - _t0;
#endif
                            __atomic_fetch_add(&stage_cnt, 1u, __ATOMIC_ACQ_REL);
                            for (;;) {
                                const unsigned item = __atomic_fetch_add(&sm_next_b[ub], 1u, __ATOMIC_RELAXED);
                                if (item >= total_tiles) break;
#if defined(FTT_ATTN_PROFILE)
                                uint64_t _tw = (w == 0) ? HAP_perf_get_time_us() : 0;
#endif
                                while (__atomic_load_n(&s_done_tiles, __ATOMIC_ACQUIRE) <= ub * total_tiles + item)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
#if defined(FTT_ATTN_PROFILE)
                                uint64_t _tsm = (w == 0) ? HAP_perf_get_time_us() : 0;
                                if (w == 0) g_attn_prof.wrk_wait_us += _tsm - _tw;
#endif
                                sm_b(b, item, item + 1);
#if defined(FTT_ATTN_PROFILE)
                                if (w == 0) g_attn_prof.sm_us += HAP_perf_get_time_us() - _tsm;
#endif
                                __atomic_store_n(&sm_done_flag[item], ub + 1u, __ATOMIC_RELEASE);
                            }
                        }
                    };
                    parallel_parts([](void *c, unsigned part, unsigned) { (*static_cast<decltype(job_stream) *>(c))(part); }, &job_stream);
                } else if (count >= 2 && pool_parts >= 2) {
                // Single persistent parallel_parts + single with_hmx across ALL nblocks!
                // With 32-row tile sm_b (count * 4 items), 2 slices keeps >= 32 tiles/slice across 7 workers (< 9% imbalance)
                // while still overlapping HMX s_b(slice 1) with HVX sm_b(slice 0); 4 slices when count >= 24 (e.g. MiniCPM5 32)!
                const unsigned nslices = (count >= 24) ? 4u : 2u;
                int64_t sg_beg[4], sg_end[4], sm_beg[4], sm_end[4], ou_beg[4], ou_end[4];
                for (unsigned sl = 0; sl < nslices; ++sl) {
                    sg_beg[sl] = count * sl / nslices;
                    sg_end[sl] = count * (sl + 1) / nslices;
                    sm_beg[sl] = sg_beg[sl] * 4;
                    sm_end[sl] = sg_end[sl] * 4;
                    ou_beg[sl] = sg_beg[sl] * 4 * DT;
                    ou_end[sl] = sg_end[sl] * 4 * DT;
                }
                alignas(64) unsigned s_done[4] = {}, pv_done[4] = {};
                alignas(64) unsigned stage_cnt = 0, sm_cnt[4] = {}, ou_cnt[4] = {};
                auto job_pipe_all = [&](unsigned part) {
                    const unsigned nw = pool_parts - 1;
                    if (part == 0) {
                        with_hmx([&] {
                            hexkl_micro_hmx_acc_clear_f16();
                            for (int64_t b = 0; b < nblocks; ++b) {
                                const unsigned ub = unsigned(b);
#if defined(FTT_ATTN_PROFILE)
                                uint64_t _tw0 = HAP_perf_get_time_us();
#endif
                                if (b > 0) {
                                    while (__atomic_load_n(&stage_cnt, __ATOMIC_ACQUIRE) < ub * nw)
                                        __asm__ __volatile__("pause(#8)" ::: "memory");
                                }
#if defined(FTT_ATTN_PROFILE)
                                g_attn_prof.hmx_wait_us += HAP_perf_get_time_us() - _tw0;
#endif
                                // s_b_range writes G + s_part (100% disjoint from ou_b(b-1) reading G + pv_part!)
                                for (unsigned sl = 0; sl < nslices; ++sl) {
#if defined(FTT_ATTN_PROFILE)
                                    uint64_t _ts0 = HAP_perf_get_time_us();
#endif
                                    s_b_range(b, sg_beg[sl], sg_end[sl]);
#if defined(FTT_ATTN_PROFILE)
                                    g_attn_prof.s_us += HAP_perf_get_time_us() - _ts0;
#endif
                                    __atomic_store_n(&s_done[sl], ub + 1u, __ATOMIC_RELEASE);
                                }
                                // pv(b, sl) needs sm(b, sl) (and ou(b-1, sl) when !fused_hmx_o) finished!
                                for (unsigned sl = 0; sl < nslices; ++sl) {
#if defined(FTT_ATTN_PROFILE)
                                    uint64_t _tw1 = HAP_perf_get_time_us();
#endif
                                    if constexpr (fused_hmx_o) {
                                        while (__atomic_load_n(&sm_cnt[sl], __ATOMIC_ACQUIRE) < (ub + 1u) * nw)
                                            __asm__ __volatile__("pause(#8)" ::: "memory");
#if defined(FTT_ATTN_PROFILE)
                                        uint64_t _tp0 = HAP_perf_get_time_us();
                                        g_attn_prof.hmx_wait_us += _tp0 - _tw1;
#endif
                                        pv_b_range(b, sg_beg[sl], sg_end[sl]);
#if defined(FTT_ATTN_PROFILE)
                                        g_attn_prof.pv_us += HAP_perf_get_time_us() - _tp0;
#endif
                                    } else {
                                        while (__atomic_load_n(&sm_cnt[sl], __ATOMIC_ACQUIRE) < (ub + 1u) * nw
                                               || __atomic_load_n(&ou_cnt[sl], __ATOMIC_ACQUIRE) < ub * nw)
                                            __asm__ __volatile__("pause(#8)" ::: "memory");
#if defined(FTT_ATTN_PROFILE)
                                        uint64_t _tp0 = HAP_perf_get_time_us();
                                        g_attn_prof.hmx_wait_us += _tp0 - _tw1;
#endif
                                        pv_b_range(b, sg_beg[sl], sg_end[sl]);
#if defined(FTT_ATTN_PROFILE)
                                        g_attn_prof.pv_us += HAP_perf_get_time_us() - _tp0;
#endif
                                        __atomic_store_n(&pv_done[sl], ub + 1u, __ATOMIC_RELEASE);
                                    }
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
#if defined(FTT_ATTN_PROFILE)
                        uint64_t _t0 = (w == 0) ? HAP_perf_get_time_us() : 0;
#endif
                        if (nk_next) stage_b(b + 1, nk_next * w / nw, nk_next * (w + 1) / nw, part);
#if defined(FTT_ATTN_PROFILE)
                        if (w == 0) g_attn_prof.stage_us += HAP_perf_get_time_us() - _t0;
#endif
                        __atomic_fetch_add(&stage_cnt, 1u, __ATOMIC_ACQ_REL);

                        for (unsigned sl = 0; sl < nslices; ++sl) {
#if defined(FTT_ATTN_PROFILE)
                            uint64_t _tw = (w == 0) ? HAP_perf_get_time_us() : 0;
#endif
                            while (__atomic_load_n(&s_done[sl], __ATOMIC_ACQUIRE) <= ub)
                                __asm__ __volatile__("pause(#8)" ::: "memory");
#if defined(FTT_ATTN_PROFILE)
                            uint64_t _tsm = (w == 0) ? HAP_perf_get_time_us() : 0;
                            if (w == 0) g_attn_prof.wrk_wait_us += _tsm - _tw;
#endif
                            const int64_t len = sm_end[sl] - sm_beg[sl];
                            sm_b(b, sm_beg[sl] + len * w / nw, sm_beg[sl] + len * (w + 1) / nw);
#if defined(FTT_ATTN_PROFILE)
                            if (w == 0) g_attn_prof.sm_us += HAP_perf_get_time_us() - _tsm;
#endif
                            __atomic_fetch_add(&sm_cnt[sl], 1u, __ATOMIC_ACQ_REL);
                        }
                        if constexpr (!fused_hmx_o) {
                            for (unsigned sl = 0; sl < nslices; ++sl) {
#if defined(FTT_ATTN_PROFILE)
                                uint64_t _tw = (w == 0) ? HAP_perf_get_time_us() : 0;
#endif
                                while (__atomic_load_n(&pv_done[sl], __ATOMIC_ACQUIRE) <= ub)
                                    __asm__ __volatile__("pause(#8)" ::: "memory");
#if defined(FTT_ATTN_PROFILE)
                                uint64_t _tou = (w == 0) ? HAP_perf_get_time_us() : 0;
                                if (w == 0) g_attn_prof.wrk_wait_us += _tou - _tw;
#endif
                                const int64_t len = ou_end[sl] - ou_beg[sl];
                                ou_b(b, ou_beg[sl] + len * w / nw, ou_beg[sl] + len * (w + 1) / nw);
#if defined(FTT_ATTN_PROFILE)
                                if (w == 0) g_attn_prof.ou_us += HAP_perf_get_time_us() - _tou;
#endif
                                __atomic_fetch_add(&ou_cnt[sl], 1u, __ATOMIC_ACQ_REL);
                            }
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
                                hexkl_micro_hmx_acc_clear_f16();
                                if (b > 0) pv_b_locked(b - 1);
                                __atomic_store_n(&pv_ready, 1u, __ATOMIC_RELEASE);
                                s_b_locked(b);
                            });
                            return;
                        }
                        const unsigned w = part - 1, nw = pool_parts - 1;
                        stage_b(b + 1, nk_next * w / nw, nk_next * (w + 1) / nw, part);
                        if constexpr (!fused_hmx_o) {
                            if (b > 0) {
                                while (!__atomic_load_n(&pv_ready, __ATOMIC_ACQUIRE)) __asm__ __volatile__("pause(#8)" ::: "memory");
                                ou_b(b - 1, ou_items * w / nw, ou_items * (w + 1) / nw);
                            }
                        }
                    };
                    parallel_parts([](void *c, unsigned part, unsigned) { (*static_cast<decltype(job_a) *>(c))(part); }, &job_a);
                    parallel_for(count * 4, [&](int64_t begin, int64_t end) { sm_b(b, begin, end); });
                }
                with_hmx([&] { hexkl_micro_hmx_acc_clear_f16(); pv_b_locked(nblocks - 1); });
                if constexpr (!fused_hmx_o) {
                    parallel_for(ou_items, [&](int64_t begin, int64_t end) { ou_b(nblocks - 1, begin, end); });
                }
            }
            } else if (count >= 2 && pool_parts >= 2) {
                const unsigned nslices = (count >= 24) ? 4u : 2u;
                int64_t sg_beg[4], sg_end[4], sm_beg[4], sm_end[4], ou_beg[4], ou_end[4];
                for (unsigned sl = 0; sl < nslices; ++sl) {
                    sg_beg[sl] = count * sl / nslices;
                    sg_end[sl] = count * (sl + 1) / nslices;
                    sm_beg[sl] = sg_beg[sl] * 4;
                    sm_end[sl] = sg_end[sl] * 4;
                    ou_beg[sl] = sg_beg[sl] * 4 * DT;
                    ou_end[sl] = sg_end[sl] * 4 * DT;
                }
                alignas(64) unsigned s_done[4] = {}, pv_done[4] = {};
                alignas(64) unsigned stage_cnt = 0, sm_cnt[4] = {}, ou_cnt[4] = {};
                auto job_pipe_nf = [&](unsigned part) {
                    const unsigned nw = pool_parts - 1;
                    if (part == 0) {
                        with_hmx([&] {
                            hexkl_micro_hmx_acc_clear_f16();
                            for (int64_t b = 0; b < nblocks; ++b) {
                                const unsigned ub = unsigned(b);
                                if (b > 0) {
                                    while (__atomic_load_n(&stage_cnt, __ATOMIC_ACQUIRE) < ub * nw)
                                        __asm__ __volatile__("pause(#8)" ::: "memory");
                                }
                                for (unsigned sl = 0; sl < nslices; ++sl) {
                                    s_b_range(b, sg_beg[sl], sg_end[sl]);
                                    __atomic_store_n(&s_done[sl], ub + 1u, __ATOMIC_RELEASE);
                                }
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
                parallel_parts([](void *c, unsigned part, unsigned) { (*static_cast<decltype(job_pipe_nf) *>(c))(part); }, &job_pipe_nf);
            } else {
                for (int64_t b = 0; b < nblocks; ++b) {
                    unsigned pv_ready = 0;
                    const unsigned nk_next = b + 1 < nblocks ? nkset_b(b + 1) : 0;
                    auto job_a = [&](unsigned part) {
                        if (part == 0) {
                            with_hmx([&] {
                                hexkl_micro_hmx_acc_clear_f16();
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
                    parallel_for(count * 4, [&](int64_t begin, int64_t end) { sm_b(b, begin, end); });
                }
                with_hmx([&] { hexkl_micro_hmx_acc_clear_f16(); pv_b_locked(nblocks - 1); });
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
                        stage_tiles_dma<HeadDim, NKT>(row_of, value_offset, kb, unsigned(begin), unsigned(end), kbuf, vbuf,
                                                      base + eff_vtcm_bytes - (part + 1) * stage_part, g_udma_rings[part]);
                    } else {
                        stage_tiles<HeadDim, NKT>(row_of, value_offset, kb, unsigned(begin), unsigned(end), kbuf, vbuf);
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
                // online softmax per tile (group, r); P back into the S tiles (FP16); pure-HVX m_part!
                parallel_for(count * 4, [&](int64_t begin, int64_t end) {
                    for (int64_t item = begin; item < end; ++item) {
                        const int64_t gi = item >> 2;
                        const unsigned r = unsigned(item & 3);
                        const unsigned nk = nk_of(g0 + gi);
                        if (!nk) continue;
                        const int64_t t0 = tg_of(g0 + gi) * group;
                        uint8_t *G = group_at(gi);
                        uint8_t *stile = G + s_part;
                        HVX_Vector *mv = reinterpret_cast<HVX_Vector *>(G + m_part);
                        alignas(128) float m_buf[32], l_buf[32], c_buf[32];
                        *reinterpret_cast<HVX_Vector *>(m_buf) = mv[r];
                        *reinterpret_cast<HVX_Vector *>(l_buf) = mv[4 + r];
                        for (unsigned q = 0; q < 16; ++q) {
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
                                const unsigned local_r = 2 * q + par;
                                const unsigned R = r * 32 + local_r;
                                const int64_t h_idx = (vh_of(g0 + gi) << hpk_shift) + (R & hpk_mask);
                                const HVX_Vector hscale = hvx_f32(h_idx < 256 ? head_post_scale[h_idx] : 1.0f);
                                int64_t lim = position + t0 + (R >> hpk_shift);
                                if (lim > kvlen - 1) lim = kvlen - 1;
                                HVX_Vector mx = minus;
                                for (unsigned j = 0; j < nk; ++j) {
                                    const int rel = int(lim - (kb + 32 * j));
                                    HVX_Vector v = Q6_Vsf_vmpy_VsfVsf(x[par][j], hscale);
                                    v = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(rel)), minus, v);
                                    x[par][j] = v;
                                    mx = Q6_Vsf_vmax_VsfVsf(mx, v);
                                }
                                const HVX_Vector mold = hvx_f32(m_buf[local_r]), mnew = Q6_Vsf_vmax_VsfVsf(mold, hmax(mx));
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
                                const float c_val = lane0(e[NKT]);
                                c_buf[local_r] = c_val;
                                m_buf[local_r] = lane0(mnew);
                                l_buf[local_r] = l_buf[local_r] * c_val + lane0(hsum(sum));
                            }
                            for (unsigned j = 0; j < nk; ++j)
                                reinterpret_cast<HVX_Vector *>(stile + (r * NKT + j) * TILE)[q] = Q6_Vhf_vcvt_VsfVsf(x[0][j], x[1][j]);
                        }
                        mv[r] = *reinterpret_cast<const HVX_Vector *>(m_buf);
                        mv[4 + r] = *reinterpret_cast<const HVX_Vector *>(l_buf);
                        mv[8 + r] = *reinterpret_cast<const HVX_Vector *>(c_buf);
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
                        alignas(128) float cf[32];
                        *reinterpret_cast<HVX_Vector *>(cf) = reinterpret_cast<const HVX_Vector *>(G + m_part)[8 + r];
                        const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + pv_part + (r * DT + n) * TILE);
                        HVX_Vector *oo = reinterpret_cast<HVX_Vector *>(G + o_part) + (r * DT + n) * 32;
                        for (unsigned q = 0; q < 16; ++q) {
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                            oo[2 * q] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q], hvx_f32(cf[2 * q])), Q6_V_lo_W(w));
                            oo[2 * q + 1] = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(oo[2 * q + 1], hvx_f32(cf[2 * q + 1])), Q6_V_hi_W(w));
                        }
                    }
                });
            }
#endif
            // The partial state of every row of the set's groups, parallelized across (group, r) = count * 4
            // Pure-HVX load of m_vec[r]/l_vec[r] from VTCM into private stack (ZERO scalar VTCM reads!).
            // Size-aware NT stores (> 2 MB acc buffer) avoid 4 MB L2 RFO thrashing on PF512!
            const bool acc_use_nt = (uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 4ull > 2ull * 1024ull * 1024ull);
            parallel_for(count * 4, [&](int64_t begin, int64_t end) {
                const HVX_VectorPred q_all = hvx_pred_all_true();
                for (int64_t item = begin; item < end; ++item) {
                    const int64_t gi = item >> 2;
                    const unsigned r = unsigned(item & 3);
                    const int64_t t0 = tg_of(g0 + gi) * group;
                    const int64_t vh = vh_of(g0 + gi);
                    uint8_t *G = group_at(gi);
                    const HVX_Vector *mv = reinterpret_cast<const HVX_Vector *>(G + m_part);
                    alignas(128) float m_tmp[32], l_tmp[32];
                    *reinterpret_cast<HVX_Vector *>(m_tmp) = mv[r];
                    *reinterpret_cast<HVX_Vector *>(l_tmp) = mv[4 + r];
                    if constexpr (fused_hmx_o) {
                        const int64_t last_b = (visible(g0 + gi) + BC - 1) / BC - 1;
                        const uint32_t o_final = (last_b & 1) ? o_part : pv_part;
                        if (fuse_combine || fuse_combine_fp16_ddr) {
                            _Float16 *const o_fp16_base = fuse_combine
                                ? reinterpret_cast<_Float16 *>(base + o_fp16_off)
                                : reinterpret_cast<_Float16 *>(combine_dst);
                            const bool use_nt_h = fuse_combine_fp16_ddr
                                && !((reinterpret_cast<uintptr_t>(o_fp16_base) | (HeadDim * 2)) & 127)
                                && (uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 2ull >= 2ull * 1024ull * 1024ull);
                            for (unsigned q = 0; q < 16; ++q) {
                                const unsigned R0 = r * 32 + 2 * q;
                                const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                const bool ok1 = (t0 + ((R0 + 1) >> hpk_shift)) < tokens;
                                const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                const int64_t h1 = (vh << hpk_shift) + ((R0 + 1) & hpk_mask);
                                const int64_t st0 = (t0 + (R0 >> hpk_shift)) * q_heads + h0;
                                const int64_t st1 = (t0 + ((R0 + 1) >> hpk_shift)) * q_heads + h1;
                                const HVX_Vector inv0 = ok0 ? hvx_f32(1.0f / l_tmp[2 * q]) : Q6_V_vzero();
                                const HVX_Vector inv1 = ok1 ? hvx_f32(1.0f / l_tmp[2 * q + 1]) : Q6_V_vzero();
                                _Float16 *const d0 = ok0 ? (o_fp16_base + st0 * HeadDim) : nullptr;
                                _Float16 *const d1 = ok1 ? (o_fp16_base + st1 * HeadDim) : nullptr;
                                for (unsigned n = 0; n < DT; n += 2) {
                                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(G + o_final + (r * DT + n + 0) * TILE)[q]);
                                    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(G + o_final + (r * DT + n + 1) * TILE)[q]);
                                    if (d0) {
                                        const HVX_Vector y0a = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w0), inv0);
                                        const HVX_Vector y0b = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(w1), inv0);
                                        const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(y0a, y0b));
                                        if (use_nt_h) hvx_store_nt_aligned(reinterpret_cast<float *>(d0 + 32 * n), hf0, q_all);
                                        else if (fuse_combine) *reinterpret_cast<HVX_Vector *>(d0 + 32 * n) = hf0;
                                        else *reinterpret_cast<HVX_UVector *>(d0 + 32 * n) = hf0;
                                    }
                                    if (d1) {
                                        const HVX_Vector y1a = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w0), inv1);
                                        const HVX_Vector y1b = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(w1), inv1);
                                        const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(y1a, y1b));
                                        if (use_nt_h) hvx_store_nt_aligned(reinterpret_cast<float *>(d1 + 32 * n), hf1, q_all);
                                        else if (fuse_combine) *reinterpret_cast<HVX_Vector *>(d1 + 32 * n) = hf1;
                                        else *reinterpret_cast<HVX_UVector *>(d1 + 32 * n) = hf1;
                                    }
                                }
                            }
                        } else {
                            for (unsigned q = 0; q < 16; ++q) {
                                const unsigned R0 = r * 32 + 2 * q;
                                const bool ok0 = (t0 + (R0 >> hpk_shift)) < tokens;
                                const bool ok1 = (t0 + ((R0 + 1) >> hpk_shift)) < tokens;
                                const int64_t h0 = (vh << hpk_shift) + (R0 & hpk_mask);
                                const int64_t h1 = (vh << hpk_shift) + ((R0 + 1) & hpk_mask);
                                const int64_t st0 = (t0 + (R0 >> hpk_shift)) * q_heads + h0;
                                const int64_t st1 = (t0 + ((R0 + 1) >> hpk_shift)) * q_heads + h1;
                                if (ok0) {
                                    const float ps0 = (any_downscaled && h0 < 256) ? head_post_scale[h0] : 1.0f;
                                    *max_at(st0) = m_tmp[2 * q] * (kLn2 * ps0) + float(p_shift) * kLn2;
                                    *sum_at(st0) = l_tmp[2 * q];
                                }
                                if (ok1) {
                                    const float ps1 = (any_downscaled && h1 < 256) ? head_post_scale[h1] : 1.0f;
                                    *max_at(st1) = m_tmp[2 * q + 1] * (kLn2 * ps1) + float(p_shift) * kLn2;
                                    *sum_at(st1) = l_tmp[2 * q + 1];
                                }
                                float *acc0 = ok0 ? acc_at(st0) : nullptr;
                                float *acc1 = ok1 ? acc_at(st1) : nullptr;
                                const bool nt0 = acc_use_nt && acc0 && !(reinterpret_cast<uintptr_t>(acc0) & 127);
                                const bool nt1 = acc_use_nt && acc1 && !(reinterpret_cast<uintptr_t>(acc1) & 127);
                                for (unsigned n = 0; n < DT; ++n) {
                                    const HVX_Vector *t = reinterpret_cast<const HVX_Vector *>(G + o_final + (r * DT + n) * TILE);
                                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(t[q]);
                                    if (nt0) hvx_store_nt_aligned(acc0 + 32 * n, Q6_V_lo_W(w), q_all);
                                    else if (acc0) *reinterpret_cast<HVX_UVector *>(acc0 + 32 * n) = Q6_V_lo_W(w);
                                    if (nt1) hvx_store_nt_aligned(acc1 + 32 * n, Q6_V_hi_W(w), q_all);
                                    else if (acc1) *reinterpret_cast<HVX_UVector *>(acc1 + 32 * n) = Q6_V_hi_W(w);
                                }
                            }
                        }
                    } else {
                        const HVX_Vector *o = reinterpret_cast<const HVX_Vector *>(G + o_part);
                        for (unsigned q = 0; q < 32; ++q) {
                            const unsigned R = r * 32 + q;
                            if (t0 + (R >> hpk_shift) >= tokens) continue;
                            const int64_t h_idx = (vh << hpk_shift) + (R & hpk_mask);
                            const int64_t state = (t0 + (R >> hpk_shift)) * q_heads + h_idx;
                            const float ps = (any_downscaled && h_idx < 256) ? head_post_scale[h_idx] : 1.0f;
                            *max_at(state) = use_f16_sm ? (m_tmp[q] * (kLn2 * ps)) : m_tmp[q];
                            *sum_at(state) = l_tmp[q];
                            float *acc = acc_at(state);
                            for (unsigned n = 0; n < DT; ++n)
                                *reinterpret_cast<HVX_UVector *>(acc + 32 * n) = o[(r * DT + n) * 32 + q];
                        }
                    }
                }
            });
        }
    }
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (fuse_combine) {
        const int64_t cols = q_heads * HeadDim;
        const uint32_t act_b = (uint32_t(tokens / 64) * uint32_t(cols / 32) * hmx_w8a8::ACT_TILE_BYTES + 2047u) & ~2047u;
        const _Float16 *vtcm_o_fp16 = reinterpret_cast<const _Float16 *>(base + o_fp16_off);
        hmx_w8a8::kq_quantize_vtcm_fp16_to_w8a8(
            vtcm_o_fp16, combine_dst, base, reinterpret_cast<float *>(base + act_b), tokens, cols);
        hmx_w8a8::g_kq_act_cache = {
            g_hmx_acquire_gen, combine_dst, tokens, cols, false,
            hmx_w8a8::kq_quick_sig_contig(combine_dst, tokens, cols), true
        };
        hmx_w8a8::g_attn_combine_arm.dst = combine_dst;
        hmx_w8a8::g_attn_combine_arm.consumed = true;
    } else if (fuse_combine_fp16_ddr) {
        const int64_t cols = q_heads * HeadDim;
        hmx_w8a8::ddr_bypass_drop_overlap(combine_dst, uint64_t(tokens) * uint64_t(cols) * 2ull);
        hmx_w8a8::fp16_buf_mark(combine_dst, tokens, cols);
        hmx_w8a8::g_attn_combine_arm.dst = combine_dst;
        hmx_w8a8::g_attn_combine_arm.consumed = true;
    } else if (tokens > 0 && q_heads > 0) {
        hmx_w8a8::ddr_bypass_drop_overlap(acc_at(0), uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 4ull);
        hmx_w8a8::ddr_bypass_drop_overlap(max_at(0), uint64_t(tokens) * uint64_t(q_heads) * 4ull);
        hmx_w8a8::ddr_bypass_drop_overlap(sum_at(0), uint64_t(tokens) * uint64_t(q_heads) * 4ull);
    }
#endif
    if (hvx_locked) qurt_hvx_unlock();
    hmx_release();
    return true;
}

template <int HeadDim, bool SoftmaxF16 = false, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx(QueryAt query_at, MaxAt max_at, SumAt sum_at, AccAt acc_at, KeyRow key_row,
                                  int64_t value_offset, int64_t position, int64_t tokens, int64_t q_heads,
                                  int64_t kv_heads, float scale) {
#if !defined(FTT_ATTN_NO_PIPE) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    // On 8-thread v79/v81 (7 workers), NKT=14 (BC=448 = 2 tiles/worker, -43% blocks) or NKT=7 (BC=224 = 1 tile/worker)
    // eliminates the 2.0x stage_b imbalance of NKT=8 across 7 workers! Use NKT=14 when all groups fit in 1 pass.
    if constexpr (SoftmaxF16) {
        const int64_t kvlen = position + tokens;
        if (kvlen >= 1536 && HeadDim % 64 == 0 && tokens >= 1 && kv_heads >= 1 && q_heads % (kv_heads * 2) == 0) {
            const unsigned hpk = (q_heads % (kv_heads * 4) == 0) ? 4u : 2u;
            const unsigned group = attention_prefill::ROWS >> (hpk == 4u ? 2u : 1u);
            const int64_t total_groups = ((q_heads / kv_heads) / hpk) * ((tokens + group - 1) / group);
            constexpr uint32_t dt = HeadDim / 32;
            const uint32_t grp14 = (12 * dt + 4 * 14 + 4) * attention_prefill::TILE + 2048u;
            const uint32_t kv14 = 3 * 2 * 14 * dt * attention_prefill::TILE;
            const uint32_t stg14 = pool_parts * 2 * 2 * 32 * HeadDim * 2;
            uint32_t eff_vtcm = hmx_vtcm_bytes;
#if defined(FTT_HEXAGON_W8A8_HMX)
            if (hmx_w8a8::g_attn_combine_arm.armed && !hmx_w8a8::g_attn_combine_arm.write_fp16_ddr
                && hmx_w8a8::g_attn_combine_arm.rows == tokens
                && hmx_w8a8::g_attn_combine_arm.cols == q_heads * HeadDim) {
                const uint32_t o_bytes = (uint32_t(uint64_t(tokens) * uint64_t(q_heads * HeadDim) * 2ull) + 2047u) & ~2047u;
                if (o_bytes < eff_vtcm) eff_vtcm -= o_bytes;
            }
#endif
            if (uint64_t(4096u) + kv14 + uint64_t(total_groups) * grp14 + stg14 <= eff_vtcm)
                return attention_prefill_hmx_impl<HeadDim, true, 14>(
                    query_at, max_at, sum_at, acc_at, key_row, value_offset, position, tokens, q_heads, kv_heads, scale);
            return attention_prefill_hmx_impl<HeadDim, true, 7>(
                query_at, max_at, sum_at, acc_at, key_row, value_offset, position, tokens, q_heads, kv_heads, scale);
        }
    }
#endif
    return attention_prefill_hmx_impl<HeadDim, SoftmaxF16, attention_prefill::NKT>(
        query_at, max_at, sum_at, acc_at, key_row, value_offset, position, tokens, q_heads, kv_heads, scale);
}

#else

template <int HeadDim, bool SoftmaxF16 = false, class QueryAt, class MaxAt, class SumAt, class AccAt, class KeyRow>
inline bool attention_prefill_hmx(QueryAt, MaxAt, SumAt, AccAt, KeyRow, int64_t, int64_t, int64_t, int64_t, int64_t,
                                  float) { return false; }

#endif

}  // namespace hexagon
}  // namespace ftt
