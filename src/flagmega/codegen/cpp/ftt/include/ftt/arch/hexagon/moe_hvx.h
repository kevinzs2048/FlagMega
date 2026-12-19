/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// nn.routed_experts on Hexagon v73 HVX, one token row at a time (Qwen3.5/3.6 MoE):
//   logits = router x (FP32, the rows streamed through VTCM by UDMA), p = softmax(logits), the top_k experts
//   by p (renormalized), and out = sum_k w_k down_k(silu(gate_k x) * up_k x) + sigmoid(shared_gate . x) shared,
// gate/up/down being the selected experts' slices of native K-quant stacks [E][rows][row bytes]. Every
// projection is the int16_block32 matrix-vector product of the dense K-quant path (kquant_hvx.h: the panel
// layout, kq_unit_dot): the selected experts' 32-row panels form one gathered list split over the pool, each
// panel's units streamed through the part's VTCM slot. silu(g) * u on HVX (math_hvx.h); sums in FP32.
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/gdn_hvx.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace ftt {
namespace hexagon {


// ---- int8_block32 activations on vrmpy for Q4_K expert stacks (activation_quantization int8_block32) --------------------------------
// The prepared Q4_K units of an expert stack get their code bytes rearranged once (moe_i8_relayout) so word lane i
// of a code vector holds row i's four k values (the bytes 2i, 2i + 1, 64 + 2i, 65 + 2i of the int16 layout, which
// that path pairs with activation codes 4v .. 4v + 3): a vector's low/high nibbles then multiply four int8
// activation codes per lane in one vrmpy, without unpacking.
struct kq_matvec_job8 {
    const uint32_t *words;  // int8 codes, four per word
    const float *scales, *sums;
};

// Units [0, units) of a prepared Q4_K region (unit_bytes each): their 32 code vectors rearranged in place.
inline void moe_i8_relayout_units(unsigned char *base, int64_t units) {
    using fmt = kq_format<kq_encoding::q4_k>;
    for (int64_t u = 0; u < units; ++u)
        for (int64_t v = 0; v < fmt::header / 128; ++v) {
            HVX_Vector *p = reinterpret_cast<HVX_Vector *>(base + u * fmt::unit_bytes + v * 128);
            *p = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(*p, 64), *p, -2));
        }
}

template <bool Aligned = true>
__attribute__((always_inline)) inline HVX_Vector kq_unit_dot_q4k_i8(const kq_matvec_job8 &job, const unsigned char *unit,
                                                                   int64_t index, HVX_Vector acc) {
    using fmt = kq_format<kq_encoding::q4_k>;
    const int64_t block0 = index * fmt::unit_tiles;
    const unsigned char *header = unit + fmt::header;
    const HVX_Vector dm_hf = kq_vload<Aligned>(header);
#if !(defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(dm_hf);
#endif
    const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256),
                     c = kq_vload<Aligned>(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    HVX_Vector pos_qf = Q6_V_vzero(), neg_qf = Q6_V_vzero();
#endif
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const HVX_Vector scb = half ? Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top))
                                    : Q6_V_vand_VV(a, six);
        const HVX_Vector mnb = half ? Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top))
                                    : Q6_V_vand_VV(b, six);
        HVX_Vector sc[4], mn[4];
        kq_bytes_to_words(scb, sc);
        kq_bytes_to_words(mnb, mn);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * half + p;
            const int64_t ba = block0 + 2 * t, bb = ba + 1;
            const uint32_t *wa = job.words + ba * 8, *wb = job.words + bb * 8;
            HVX_Vector da0 = Q6_V_vzero(), db0 = Q6_V_vzero(), da1 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
            for (int v = 0; v < 8; v += 2) {
                HVX_Vector l0, h0, l1, h1;
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v, l0, h0);
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v + 1, l1, h1);
                da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, l0, static_cast<int>(wa[v]));
                db0 = Q6_Vw_vrmpyacc_VwVubRb(db0, h0, static_cast<int>(wb[v]));
                da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, l1, static_cast<int>(wa[v + 1]));
                db1 = Q6_Vw_vrmpyacc_VwVubRb(db1, h1, static_cast<int>(wb[v + 1]));
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int g = 2 * p + e;
                const int64_t blk = e ? bb : ba;
                const HVX_Vector dot = e ? Q6_Vw_vadd_VwVw(db0, db1) : Q6_Vw_vadd_VwVw(da0, da1);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                const HVX_Vector sc_a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(sc[g]), f32_bits(job.scales[blk])));
                pos_qf = Q6_Vqf32_vadd_Vqf32Vqf32(pos_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), sc_a));
                neg_qf = Q6_Vqf32_vadd_Vqf32Vqf32(neg_qf, Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(mn[g]), f32_bits(job.sums[blk])));
#else
                const HVX_Vector ds = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[g]));
                const HVX_Vector dmn = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[g]));
                const HVX_Vector term = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot),
                                                           Q6_Vsf_vmpy_VsfVsf(ds, hvx_f32(job.scales[blk])));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vsub_VsfVsf(term, Q6_Vsf_vmpy_VsfVsf(dmn, hvx_f32(job.sums[blk]))));
#endif
            }
        }
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(dm_hf);
    const HVX_Vector u_pos = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vqf32(pos_qf));
    const HVX_Vector u_neg = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vqf32(neg_qf));
    acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vsub_Vqf32Vqf32(u_pos, u_neg), acc));
#endif
    return acc;
}

// int8_block32 codes (nearest, ties to even, |code| <= 127) in natural order, per-block scales and
// scale * sum(codes); n % 128 == 0.
inline void quantize_int8_block32(const float *x, int64_t n, int8_t *codes, float *scales, float *sums,
                                  int32_t *bias16 = nullptr) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff), magic = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector high = Q6_V_vsplat_R(127), low = Q6_V_vsplat_R(-127);
    for (int64_t base = 0; base < n; base += 128) {
        HVX_Vector words[4];
        for (int j = 0; j < 4; ++j) {
            const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(x + base + 32 * j);
            HVX_Vector m = Q6_V_vand_VV(v, magnitude);
            for (int bytes = 64; bytes >= 4; bytes >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, bytes));
            const int32_t amax_bits = hvx_lane0_bits(m);
            float amax;
            memcpy(&amax, &amax_bits, 4);
            const float scale = amax / 127.0f, inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            int32_t inverse_bits;
            memcpy(&inverse_bits, &inverse, 4);
            const HVX_Vector rounded = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v, Q6_V_vsplat_R(inverse_bits)), magic);
            words[j] = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(rounded, magic), high), low);
            HVX_Vector s = words[j];
            for (int bytes = 32; bytes >= 4; bytes >>= 1) s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, bytes));
            const int32_t s_lo16 = Q6_R_vextract_VR(s, 0);
            const int32_t s_hi16 = Q6_R_vextract_VR(s, 64);
            const int64_t blk = (base + 32 * j) / 32;
            scales[blk] = scale;
            if (sums) sums[blk] = scale * float(s_lo16 + s_hi16);
            if (bias16) {
                bias16[2 * blk + 0] = 32 * s_lo16;
                bias16[2 * blk + 1] = 32 * s_hi16;
            }
        }
        const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(words[1], words[0]), h23 = Q6_Vh_vpacke_VwVw(words[3], words[2]);
        *reinterpret_cast<HVX_UVector *>(codes + base) = Q6_Vb_vpacke_VhVh(h23, h01);
    }
}

// 4-token batched Q4_K int8 vrmpy unit dot: amortizes header, scale/min, and nibble unpacking 4x across 4 rows.
template <bool Aligned = true>
__attribute__((always_inline)) inline void kq_unit_dot_q4k_i8_4x(
    const kq_matvec_job8 &j0, const kq_matvec_job8 &j1, const kq_matvec_job8 &j2, const kq_matvec_job8 &j3,
    const unsigned char *unit, int64_t index,
    HVX_Vector &acc0, HVX_Vector &acc1, HVX_Vector &acc2, HVX_Vector &acc3) {
    using fmt = kq_format<kq_encoding::q4_k>;
    const int64_t block0 = index * fmt::unit_tiles;
    const unsigned char *header = unit + fmt::header;
    const HVX_Vector dm_hf = kq_vload<Aligned>(header);
#if !(defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(dm_hf);
#endif
    const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256),
                     c = kq_vload<Aligned>(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    HVX_Vector p0_qf = Q6_V_vzero(), p1_qf = Q6_V_vzero(), p2_qf = Q6_V_vzero(), p3_qf = Q6_V_vzero();
    HVX_Vector n0_qf = Q6_V_vzero(), n1_qf = Q6_V_vzero(), n2_qf = Q6_V_vzero(), n3_qf = Q6_V_vzero();
#endif
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const HVX_Vector scb = half ? Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top))
                                    : Q6_V_vand_VV(a, six);
        const HVX_Vector mnb = half ? Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top))
                                    : Q6_V_vand_VV(b, six);
        HVX_Vector sc[4], mn[4];
        kq_bytes_to_words(scb, sc);
        kq_bytes_to_words(mnb, mn);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * half + p;
            const int64_t ba = block0 + 2 * t, bb = ba + 1;
            const uint32_t *wa0 = j0.words + ba * 8, *wb0 = j0.words + bb * 8;
            const uint32_t *wa1 = j1.words + ba * 8, *wb1 = j1.words + bb * 8;
            const uint32_t *wa2 = j2.words + ba * 8, *wb2 = j2.words + bb * 8;
            const uint32_t *wa3 = j3.words + ba * 8, *wb3 = j3.words + bb * 8;
            HVX_Vector da0 = Q6_V_vzero(), da1 = Q6_V_vzero(), da2 = Q6_V_vzero(), da3 = Q6_V_vzero();
            HVX_Vector db0 = Q6_V_vzero(), db1 = Q6_V_vzero(), db2 = Q6_V_vzero(), db3 = Q6_V_vzero();
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                HVX_Vector l0, h0;
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v, l0, h0);
                da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, l0, static_cast<int>(wa0[v]));
                da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, l0, static_cast<int>(wa1[v]));
                da2 = Q6_Vw_vrmpyacc_VwVubRb(da2, l0, static_cast<int>(wa2[v]));
                da3 = Q6_Vw_vrmpyacc_VwVubRb(da3, l0, static_cast<int>(wa3[v]));
                db0 = Q6_Vw_vrmpyacc_VwVubRb(db0, h0, static_cast<int>(wb0[v]));
                db1 = Q6_Vw_vrmpyacc_VwVubRb(db1, h0, static_cast<int>(wb1[v]));
                db2 = Q6_Vw_vrmpyacc_VwVubRb(db2, h0, static_cast<int>(wb2[v]));
                db3 = Q6_Vw_vrmpyacc_VwVubRb(db3, h0, static_cast<int>(wb3[v]));
            }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            const HVX_Vector sca_sf = Q6_Vsf_equals_Vw(sc[2 * p + 0]);
            const HVX_Vector mna_sf = Q6_Vsf_equals_Vw(mn[2 * p + 0]);
            p0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p0_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da0), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(sca_sf, f32_bits(j0.scales[ba])))));
            p1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p1_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da1), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(sca_sf, f32_bits(j1.scales[ba])))));
            p2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p2_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da2), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(sca_sf, f32_bits(j2.scales[ba])))));
            p3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p3_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da3), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(sca_sf, f32_bits(j3.scales[ba])))));
            n0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n0_qf, Q6_Vqf32_vmpy_VsfRsf(mna_sf, f32_bits(j0.sums[ba])));
            n1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n1_qf, Q6_Vqf32_vmpy_VsfRsf(mna_sf, f32_bits(j1.sums[ba])));
            n2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n2_qf, Q6_Vqf32_vmpy_VsfRsf(mna_sf, f32_bits(j2.sums[ba])));
            n3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n3_qf, Q6_Vqf32_vmpy_VsfRsf(mna_sf, f32_bits(j3.sums[ba])));

            const HVX_Vector scb_sf = Q6_Vsf_equals_Vw(sc[2 * p + 1]);
            const HVX_Vector mnb_sf = Q6_Vsf_equals_Vw(mn[2 * p + 1]);
            p0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p0_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db0), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(scb_sf, f32_bits(j0.scales[bb])))));
            p1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p1_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db1), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(scb_sf, f32_bits(j1.scales[bb])))));
            p2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p2_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db2), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(scb_sf, f32_bits(j2.scales[bb])))));
            p3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(p3_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db3), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(scb_sf, f32_bits(j3.scales[bb])))));
            n0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n0_qf, Q6_Vqf32_vmpy_VsfRsf(mnb_sf, f32_bits(j0.sums[bb])));
            n1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n1_qf, Q6_Vqf32_vmpy_VsfRsf(mnb_sf, f32_bits(j1.sums[bb])));
            n2_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n2_qf, Q6_Vqf32_vmpy_VsfRsf(mnb_sf, f32_bits(j2.sums[bb])));
            n3_qf = Q6_Vqf32_vadd_Vqf32Vqf32(n3_qf, Q6_Vqf32_vmpy_VsfRsf(mnb_sf, f32_bits(j3.sums[bb])));
#else
            const HVX_Vector dsa = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[2 * p + 0]));
            const HVX_Vector dmna = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[2 * p + 0]));
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da0), Q6_Vsf_vmpy_VsfVsf(dsa, hvx_f32(j0.scales[ba]))),
                Q6_Vsf_vmpy_VsfVsf(dmna, hvx_f32(j0.sums[ba]))));
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da1), Q6_Vsf_vmpy_VsfVsf(dsa, hvx_f32(j1.scales[ba]))),
                Q6_Vsf_vmpy_VsfVsf(dmna, hvx_f32(j1.sums[ba]))));
            acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da2), Q6_Vsf_vmpy_VsfVsf(dsa, hvx_f32(j2.scales[ba]))),
                Q6_Vsf_vmpy_VsfVsf(dmna, hvx_f32(j2.sums[ba]))));
            acc3 = Q6_Vsf_vadd_VsfVsf(acc3, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da3), Q6_Vsf_vmpy_VsfVsf(dsa, hvx_f32(j3.scales[ba]))),
                Q6_Vsf_vmpy_VsfVsf(dmna, hvx_f32(j3.sums[ba]))));

            const HVX_Vector dsb = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[2 * p + 1]));
            const HVX_Vector dmnb = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[2 * p + 1]));
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db0), Q6_Vsf_vmpy_VsfVsf(dsb, hvx_f32(j0.scales[bb]))),
                Q6_Vsf_vmpy_VsfVsf(dmnb, hvx_f32(j0.sums[bb]))));
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db1), Q6_Vsf_vmpy_VsfVsf(dsb, hvx_f32(j1.scales[bb]))),
                Q6_Vsf_vmpy_VsfVsf(dmnb, hvx_f32(j1.sums[bb]))));
            acc2 = Q6_Vsf_vadd_VsfVsf(acc2, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db2), Q6_Vsf_vmpy_VsfVsf(dsb, hvx_f32(j2.scales[bb]))),
                Q6_Vsf_vmpy_VsfVsf(dmnb, hvx_f32(j2.sums[bb]))));
            acc3 = Q6_Vsf_vadd_VsfVsf(acc3, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db3), Q6_Vsf_vmpy_VsfVsf(dsb, hvx_f32(j3.scales[bb]))),
                Q6_Vsf_vmpy_VsfVsf(dmnb, hvx_f32(j3.sums[bb]))));
#endif
        }
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(dm_hf);
    const HVX_Vector d_v = Q6_V_lo_W(dm), dm_v = Q6_V_hi_W(dm);
    acc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_v, Q6_Vsf_equals_Vqf32(p0_qf)), Q6_Vqf32_vmpy_VsfVsf(dm_v, Q6_Vsf_equals_Vqf32(n0_qf))), acc0));
    acc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_v, Q6_Vsf_equals_Vqf32(p1_qf)), Q6_Vqf32_vmpy_VsfVsf(dm_v, Q6_Vsf_equals_Vqf32(n1_qf))), acc1));
    acc2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_v, Q6_Vsf_equals_Vqf32(p2_qf)), Q6_Vqf32_vmpy_VsfVsf(dm_v, Q6_Vsf_equals_Vqf32(n2_qf))), acc2));
    acc3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_v, Q6_Vsf_equals_Vqf32(p3_qf)), Q6_Vqf32_vmpy_VsfVsf(dm_v, Q6_Vsf_equals_Vqf32(n3_qf))), acc3));
#endif
}

// Each prepared Q4_K expert stack rearranged once per library (decode and prefill programs share it).
inline panel_set g_moe_i8_set;
inline void moe_i8_prepare(const unsigned char *stack, int64_t rows, int64_t k) {
    if (!g_moe_i8_set.add(stack)) return;
    moe_i8_relayout_units(const_cast<unsigned char *>(stack), rows / 32 * (k / 256));
    const size_t bytes = size_t(rows) * static_cast<size_t>(kq_row_bytes<kq_encoding::q4_k>(k));
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(stack), bytes, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}

// The experts' unit product: int16_block32 codes on vdmpy, or (I8: activation_quantization int8_block32,
// or FTT_HEXAGON_Q4K_VRMPY on v81+) Q4_K / Q6_K stacks with int8_block32 codes on vrmpy.
template <kq_encoding F, bool I8>
__attribute__((always_inline)) inline HVX_Vector moe_dot(const kq_matvec_job &mj, const unsigned char *unit, int64_t u,
                                                         HVX_Vector acc) {
#if defined(FTT_HEXAGON_Q4K_VRMPY)
    constexpr bool use_i8_q4k = (F == kq_encoding::q4_k);
#else
    constexpr bool use_i8_q4k = (I8 && F == kq_encoding::q4_k);
#endif
    if constexpr (use_i8_q4k)
        return kq_unit_dot_q4k_i8<true>(kq_matvec_job8{mj.words, mj.scales, mj.sums}, unit, u, acc);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if constexpr (I8 && F == kq_encoding::q6_k)
        return kq_unit_dot_q6k_i8<true>(mj, unit, u, acc);
#endif
    return kq_unit_dot<F, true>(mj, unit, u, acc);
}
template <kq_encoding F, bool I8>
__attribute__((noinline)) inline HVX_Vector moe_dot_panel(const kq_matvec_job &mj, const unsigned char *__restrict buf,
                                                          int64_t units) {
    using fmt = kq_format<F>;
    HVX_Vector acc = Q6_V_vzero();
    for (int64_t u = 0; u < units; ++u)
        acc = moe_dot<F, I8>(mj, buf + u * fmt::unit_bytes, u, acc);
    return acc;
}

template <kq_encoding F, bool I8> inline bool moe_prepare(const unsigned char *stack, int64_t rows, int64_t k) {
    if (!prepare_kq<F>(stack, rows, k)) return false;
#if !defined(FTT_HEXAGON_Q4K_VRMPY)
    if constexpr (I8 && F == kq_encoding::q4_k) moe_i8_prepare(stack, rows, k);
#endif
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if constexpr (I8 && F == kq_encoding::q6_k) kq_q6k_i8_prepare(stack, rows, k);
#endif
    return true;
}

constexpr int moe_max_top_k = 16;
constexpr int64_t moe_max_ff = 1024, moe_max_hidden = 8192, moe_max_experts = 512;

struct moe_panel_task {
    const unsigned char *w;
    const uint32_t *words;
    const float *scales, *sums;
    float *out;
    const int32_t *bias16;
};

template <kq_encoding F, bool I8> struct moe_gather_job {
    const moe_panel_task *tasks;
    int64_t n, units;
    unsigned char *vtcm;
};

// Panels [first, last) of the list per part, each one DMA'd whole into the part's VTCM slot (up to three in
// flight) and reduced as in kq_matvec_part.
template <kq_encoding F, bool I8> inline void moe_gather_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_gather_job<F, I8> *>(opaque);
    using fmt = kq_format<F>;
    const int64_t first = job.n * part / parts, last = job.n * (part + 1) / parts;
    if (first >= last) return;
    const unsigned panel_bytes = unsigned(job.units * fmt::unit_bytes);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    int in_flight = int(q8_0_slot_bytes / panel_bytes);
    if (in_flight > 8) in_flight = 8;
    if (in_flight < 1) __builtin_trap();
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[8] = {};
    for (int i = 0; i < in_flight && first + i < last; ++i)
        pending[i] = udma_push(ring, job.tasks[first + i].w, slots + i * panel_bytes, panel_bytes);
    for (int64_t t = first; t < last; ++t) {
        const int b = int((t - first) % in_flight);
        udma_wait(pending[b]);
        const moe_panel_task &task = job.tasks[t];
        const kq_matvec_job mj{nullptr, 0, 0, task.words, task.scales, task.sums, nullptr, nullptr, task.bias16};
        HVX_Vector acc = Q6_V_vzero();
        for (int64_t u = 0; u < job.units; ++u)
            acc = moe_dot<F, I8>(mj, slots + b * panel_bytes + u * fmt::unit_bytes, u, acc);
        *reinterpret_cast<HVX_UVector *>(task.out) = acc;
        if (t + in_flight < last)
            pending[b] = udma_push(ring, job.tasks[t + in_flight].w, slots + b * panel_bytes, panel_bytes);
    }
}

template <kq_encoding F, bool I8> inline void moe_run_gather(const moe_panel_task *tasks, int64_t n, int64_t k) {
    moe_gather_job<F, I8> job{tasks, n, k / kq_unit_k<F>(), q8_0_vtcm()};
    if (!job.vtcm) __builtin_trap();
    parallel_parts(moe_gather_part<F, I8>, &job);
}

// int16_block32 codes, scales, scale * sum(codes), and optional Q6_K bias16 of n values (n % 64 == 0).
inline void moe_quantize(const float *x, int64_t n, int16_t *codes, float *scales, float *sums,
                         int32_t *bias16 = nullptr) {
    quantize_int16_block32_hvx_range(x, codes, scales, 0, n, sums, bias16);
}

// The codes a stack of encoding F reduces against: int8 for Q4_K (when I8 or FTT_HEXAGON_Q4K_VRMPY)
// and Q6_K (when I8 on v79+), else int16_block32 (+ bias16 for Q6_K on v79+).
// NOTE: `elem0` is an element offset into `codes_base` (1 byte/elem for int8, 2 bytes/elem for int16).
template <kq_encoding F, bool I8>
inline void moe_quantize_for_at(const float *x, int64_t elem0, int64_t n, int16_t *codes_base, float *scales_base,
                                float *sums_base, int32_t *bias16_base = nullptr) {
    const int64_t blk0 = elem0 / 32;
#if defined(FTT_HEXAGON_Q4K_VRMPY)
    constexpr bool use_i8_q4k = (F == kq_encoding::q4_k);
#else
    constexpr bool use_i8_q4k = (I8 && F == kq_encoding::q4_k);
#endif
    if constexpr (use_i8_q4k) {
        quantize_int8_block32(x + elem0, n, reinterpret_cast<int8_t *>(codes_base) + elem0, scales_base + blk0,
                              sums_base + blk0, bias16_base ? bias16_base + blk0 * 2 : nullptr);
        return;
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if constexpr (F == kq_encoding::q6_k) {
        if constexpr (I8) {
            quantize_int8_block32(x + elem0, n, reinterpret_cast<int8_t *>(codes_base) + elem0, scales_base + blk0,
                                  sums_base + blk0, bias16_base ? bias16_base + blk0 * 2 : nullptr);
            return;
        }
        moe_quantize(x + elem0, n, codes_base + elem0, scales_base + blk0, sums_base + blk0,
                     bias16_base ? bias16_base + blk0 * 2 : nullptr);
        return;
    }
#endif
    moe_quantize(x + elem0, n, codes_base + elem0, scales_base + blk0, sums_base + blk0,
                 bias16_base ? bias16_base + blk0 * 2 : nullptr);
}

template <kq_encoding F, bool I8>
inline void moe_quantize_for(const float *x, int64_t n, int16_t *codes, float *scales, float *sums,
                             int32_t *bias16 = nullptr) {
    moe_quantize_for_at<F, I8>(x, 0, n, codes, scales, sums, bias16);
}

template <kq_encoding Fd, bool I8>
__attribute__((noinline)) inline void moe_silu_mul_quant_128(
    const float *__restrict g_ptr, const float *__restrict u_ptr,
    float *__restrict act_base, int16_t *__restrict codes, float *__restrict scales,
    float *__restrict sums, int32_t *__restrict bias16, int64_t off) {
    HVX_Vector g4[4], u4[4], v4[4];
    for (int q = 0; q < 4; ++q) {
        g4[q] = *reinterpret_cast<const HVX_Vector *>(g_ptr + q * 32);
        u4[q] = *reinterpret_cast<const HVX_Vector *>(u_ptr + q * 32);
    }
    hvx_sigmoid_gate_n(v4, g4, g4);
    for (int q = 0; q < 4; ++q)
        *reinterpret_cast<HVX_Vector *>(act_base + off + q * 32) = Q6_Vsf_vmpy_VsfVsf(v4[q], u4[q]);
    moe_quantize_for_at<Fd, I8>(act_base, off, 128, codes, scales, sums, bias16);
}

struct moe_router_job {
    const float *w, *x, *shared_gate;
    float *logits, *shared_weight_out;
    int64_t rows, h;
    unsigned char *vtcm;
    bool ahead = false;  // g_ahead holds each part's first chunks
};
// Router rows through the part's VTCM slot (UDMA), exact 23-bit qf32 FP32 dots on HVX,
// plus part 0 computes shared_weight in the same barrier (zero extra sync).
inline void moe_router_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_router_job *>(opaque);
    const int64_t first = job.rows * part / parts, last = job.rows * (part + 1) / parts;
    if (first < last) {
        const int64_t row_bytes = job.h * 4;
        // Prefer 4-row chunks (32 KB for H=2048 -> 5 UDMAs in flight) so 4 router rows share x[i] loads & 1 hvx_sum_rows_sf<4>!
        int64_t rows_per_chunk = (4 * row_bytes <= 0xffff && int64_t(q8_0_slot_bytes) >= 4 * 4 * row_bytes)
            ? 4 : int64_t(q8_0_slot_bytes / 3) / row_bytes;
        if (rows_per_chunk < 1) __builtin_trap();
        if (rows_per_chunk > 8) rows_per_chunk = 8;
        const unsigned chunk_bytes = unsigned(rows_per_chunk * row_bytes);
        int in_flight = int(q8_0_slot_bytes / chunk_bytes);
        if (in_flight > 5) in_flight = 5;
        if (in_flight < 1) __builtin_trap();
        unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
        udma_ring &ring = g_udma_rings[part];
        udma_descriptor *pending[5] = {};
        const int64_t chunks = (last - first + rows_per_chunk - 1) / rows_per_chunk;
        auto rows_of = [&](int64_t c) { return first + (c + 1) * rows_per_chunk <= last ? rows_per_chunk : last - first - c * rows_per_chunk; };
        const int64_t ahead = job.ahead ? int64_t(g_ahead.count[part]) : 0;
        if (ahead && chunk_bytes != ahead_rows_chunk) __builtin_trap();
        for (int64_t i = ahead; i < ahead + in_flight && i < chunks; ++i)
            pending[i % in_flight] = udma_push(ring, job.w + (first + i * rows_per_chunk) * job.h, slots + (i % in_flight) * chunk_bytes,
                                               unsigned(rows_of(i) * row_bytes));
        // Overlap shared_gate dot + sigmoid on part 0 behind the initial router UDMA burst (zero stall)
        if (part == 0 && job.shared_gate && job.shared_weight_out) {
            const HVX_Vector *__restrict xv = reinterpret_cast<const HVX_Vector *>(job.x);
            const HVX_UVector *__restrict sg = reinterpret_cast<const HVX_UVector *>(job.shared_gate);
            const int nv_sg = int(job.h / 32);
            HVX_Vector g0 = Q6_Vqf32_vmpy_VsfVsf(sg[0], xv[0]);
            HVX_Vector g1 = nv_sg > 1 ? Q6_Vqf32_vmpy_VsfVsf(sg[1], xv[1]) : Q6_V_vzero();
            for (int i = 2; i < nv_sg; i += 2) {
                g0 = Q6_Vqf32_vadd_Vqf32Vqf32(g0, Q6_Vqf32_vmpy_VsfVsf(sg[i + 0], xv[i + 0]));
                g1 = Q6_Vqf32_vadd_Vqf32Vqf32(g1, Q6_Vqf32_vmpy_VsfVsf(sg[i + 1], xv[i + 1]));
            }
            const float gsum = hvx_sum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(g0, g1)));
            *job.shared_weight_out = 1.0f / (1.0f + hexagon_libm_expf(-gsum));
        }
        const HVX_Vector *__restrict x = reinterpret_cast<const HVX_Vector *>(job.x);
        const int n_vec = int(job.h / 32);
        auto extract_f32 = [](HVX_Vector v, int lane) __attribute__((always_inline)) -> float {
            int32_t bits = Q6_R_vextract_VR(v, lane * 4);
            float out;
            memcpy(&out, &bits, 4);
            return out;
        };
        for (int64_t c = 0; c < chunks; ++c) {
            const int b = int(c % in_flight);
            const unsigned char *const chunk = c < ahead ? g_ahead.stash + part * ahead_slot_bytes + c * chunk_bytes : slots + b * chunk_bytes;
            udma_wait(c < ahead ? &g_ahead.descriptors[g_ahead.bank][part][c] : pending[b]);
            const int64_t r0 = first + c * rows_per_chunk, rows = rows_of(c);
            int64_t r = 0;
            for (; r + 3 < rows; r += 4) {
                const HVX_Vector *__restrict w0 = reinterpret_cast<const HVX_Vector *>(chunk + (r + 0) * row_bytes);
                const HVX_Vector *__restrict w1 = reinterpret_cast<const HVX_Vector *>(chunk + (r + 1) * row_bytes);
                const HVX_Vector *__restrict w2 = reinterpret_cast<const HVX_Vector *>(chunk + (r + 2) * row_bytes);
                const HVX_Vector *__restrict w3 = reinterpret_cast<const HVX_Vector *>(chunk + (r + 3) * row_bytes);
                const HVX_Vector *__restrict xp = x;
                HVX_Vector vx = *xp++;
                HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(*w0++, vx);
                HVX_Vector a1 = Q6_Vqf32_vmpy_VsfVsf(*w1++, vx);
                HVX_Vector a2 = Q6_Vqf32_vmpy_VsfVsf(*w2++, vx);
                HVX_Vector a3 = Q6_Vqf32_vmpy_VsfVsf(*w3++, vx);
                for (int i = 1; i < n_vec; ++i) {
                    vx = *xp++;
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(*w0++, vx));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(*w1++, vx));
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(*w2++, vx));
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(*w3++, vx));
                }
                HVX_Vector rr[4] = {Q6_Vsf_equals_Vqf32(a0), Q6_Vsf_equals_Vqf32(a1),
                                    Q6_Vsf_equals_Vqf32(a2), Q6_Vsf_equals_Vqf32(a3)};
                const HVX_Vector sum = hvx_sum_rows_sf<4>(rr);
                job.logits[r0 + r + 0] = extract_f32(sum, gdn_row_lane<4>(0));
                job.logits[r0 + r + 1] = extract_f32(sum, gdn_row_lane<4>(1));
                job.logits[r0 + r + 2] = extract_f32(sum, gdn_row_lane<4>(2));
                job.logits[r0 + r + 3] = extract_f32(sum, gdn_row_lane<4>(3));
            }
            for (; r < rows; ++r) {
                const HVX_Vector *__restrict w = reinterpret_cast<const HVX_Vector *>(chunk + r * row_bytes);
                HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(w[0], x[0]);
                for (int i = 1; i < n_vec; ++i)
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(w[i], x[i]));
                job.logits[r0 + r] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(a0));
            }
            if (c + in_flight < chunks)
                pending[b] = udma_push(ring, job.w + (first + (c + in_flight) * rows_per_chunk) * job.h, slots + b * chunk_bytes,
                                       unsigned(rows_of(c + in_flight) * row_bytes));
        }
    } else if (part == 0 && job.shared_gate && job.shared_weight_out) {
        const HVX_Vector *xv = reinterpret_cast<const HVX_Vector *>(job.x);
        const HVX_UVector *sg = reinterpret_cast<const HVX_UVector *>(job.shared_gate);
        HVX_Vector g = Q6_Vqf32_vmpy_VsfVsf(sg[0], xv[0]);
        for (int64_t i = 1; i < job.h / 32; ++i)
            g = Q6_Vqf32_vadd_Vqf32Vqf32(g, Q6_Vqf32_vmpy_VsfVsf(sg[i], xv[i]));
        *job.shared_weight_out = 1.0f / (1.0f + hexagon_libm_expf(-hvx_sum_sf(Q6_Vsf_equals_Vqf32(g))));
    }
}

struct moe_scratch {
    alignas(128) float x[moe_max_hidden];
    alignas(128) int16_t x_codes[moe_max_hidden];
    alignas(128) float x_scales[moe_max_hidden / 32], x_sums[moe_max_hidden / 32];
    alignas(128) int32_t x_bias16[moe_max_hidden / 16];
    alignas(128) float logits[moe_max_experts];
    alignas(128) float gate[moe_max_top_k][moe_max_ff], up[moe_max_top_k][moe_max_ff], act[moe_max_top_k][moe_max_ff];
    alignas(128) int16_t act_codes[moe_max_top_k][moe_max_ff];
    alignas(128) float act_scales[moe_max_top_k][moe_max_ff / 32], act_sums[moe_max_top_k][moe_max_ff / 32];
    alignas(128) int32_t act_bias16[moe_max_top_k][moe_max_ff / 16];
    alignas(128) float down[moe_max_top_k][moe_max_hidden];
    moe_panel_task tasks[moe_max_top_k * 2 * (moe_max_hidden / 32)];
};
inline moe_scratch g_moe;

inline void moe_select(const float *logits, int64_t E, int K, bool normalize, int *ids, float *weights,
                       bool scoring_sigmoid = false, const float *router_bias = nullptr, float routed_scale = 1.0f);

// One token row. x, shared and out: hidden floats; router: [E][H] FP32; *_stack: native K-quant/Q8_0 stacks.
// The down panels a part already loads behind its last gate/up panel (the experts are known by then).
struct moe_down_ahead {
    udma_descriptor *pending[8];
    int n;
};
inline moe_down_ahead g_moe_down_ahead[pool_parts];

template <kq_encoding Fg, kq_encoding Fu, kq_encoding Fd, bool I8 = false>
inline void routed_experts_token(const float *x_in, const float *router, const unsigned char *gate_stack,
                                 const unsigned char *up_stack, const unsigned char *down_stack, const float *shared,
                                 const float *shared_gate, float *out, int64_t H, int64_t E, int64_t F, int K,
                                 bool normalize, bool scoring_sigmoid = false, const float *router_bias = nullptr,
                                 float routed_scale = 1.0f) {
    if (H > moe_max_hidden || H % 128 || F > moe_max_ff || F % 64 || K > moe_max_top_k || E > moe_max_experts)
        __builtin_trap();
    moe_scratch &s = g_moe;
    const int64_t g_row = kq_row_bytes<Fg>(H), u_row = kq_row_bytes<Fu>(H), down_row = kq_row_bytes<Fd>(F);
    if (!moe_prepare<Fg, I8>(gate_stack, E * F, H) || !moe_prepare<Fu, I8>(up_stack, E * F, H) || !moe_prepare<Fd, I8>(down_stack, E * H, F))
        __builtin_trap();
    // Barrier 1: Router logits (exact 23-bit qf32) + parallel s.x block32 quantization + shared_gate weight.
    // Reuse norm_apply -> shared_gate_up int16_block32 quantization when already cached for x_in.
#if defined(FTT_HEXAGON_Q4K_VRMPY)
    constexpr bool tok_use_i8_g = (Fg == kq_encoding::q4_k);
    constexpr bool tok_use_i8_u = (Fu == kq_encoding::q4_k);
#else
    constexpr bool tok_use_i8_g = (I8 && Fg == kq_encoding::q4_k);
    constexpr bool tok_use_i8_u = (I8 && Fu == kq_encoding::q4_k);
#endif
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    constexpr bool tok_custom_g = tok_use_i8_g || (I8 && Fg == kq_encoding::q6_k);
    constexpr bool tok_custom_u = tok_use_i8_u || (I8 && Fu == kq_encoding::q6_k);
#else
    constexpr bool tok_custom_g = tok_use_i8_g;
    constexpr bool tok_custom_u = tok_use_i8_u;
#endif
    const bool reuse_x_i16 = (!tok_custom_g) && g_norm_i16_act.ready
        && (g_norm_i16_act.source == x_in) && (g_norm_i16_act.k == H);
    const float *x_aligned = x_in;
    if (!reuse_x_i16 || (reinterpret_cast<uintptr_t>(x_in) & 127)) {
        const int n_vec = int(H / 32);
        for (int i = 0; i < n_vec; ++i)
            reinterpret_cast<HVX_Vector *>(s.x)[i] = reinterpret_cast<const HVX_UVector *>(x_in)[i];
        x_aligned = s.x;
    }
    const int16_t *const x_codes_use = reuse_x_i16 ? g_norm_i16_act.codes : s.x_codes;
    const float *const x_scales_use = reuse_x_i16 ? g_norm_i16_act.scales : s.x_scales;
    const float *const x_sums_use = reuse_x_i16 ? g_norm_i16_act.sums : s.x_sums;
    const int32_t *const x_bias16_use = reuse_x_i16 ? g_norm_i16_act.bias16 : s.x_bias16;
    unsigned char *const vtcm = q8_0_vtcm();
    if (!vtcm) __builtin_trap();
    float shared_weight = shared_gate ? 0.0f : 1.0f;
    struct step1_job {
        moe_router_job rj;
        int64_t h;
        bool need_quant;
    } s1j{{router, x_aligned, shared_gate, s.logits, &shared_weight, E, H, vtcm}, H, !reuse_x_i16};
    if (g_ahead.base) {
        s1j.rj.ahead = g_ahead.rows && g_ahead.base == reinterpret_cast<const unsigned char *>(router) && H * 16 == ahead_rows_chunk
            && g_ahead.panels == E && E % (4 * int64_t(pool_parts)) == 0;
        if (!s1j.rj.ahead) weights_ahead_drop();
    }
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &j = *static_cast<step1_job *>(opaque);
        moe_router_part(&j.rj, part, parts);
        if (!j.need_quant) return;
        // Parallel block32 quantization of s.x in 128-element chunks (zero extra barrier;
        // 128-element granularity guarantees quantize_int8_block32 never overlaps adjacent parts).
        const int64_t n128 = j.h / 128;
        const int64_t c0 = n128 * part / parts, c1 = n128 * (part + 1) / parts;
        if (c0 < c1) {
            const int64_t elem0 = c0 * 128, elem_n = (c1 - c0) * 128;
            moe_scratch &sc = g_moe;
            moe_quantize_for_at<Fg, I8>(sc.x, elem0, elem_n, sc.x_codes, sc.x_scales, sc.x_sums, sc.x_bias16);
        }
    }, &s1j);
    if (s1j.rj.ahead) g_ahead.base = nullptr;
    int ids[moe_max_top_k];
    float weights[moe_max_top_k];
    moe_select(s.logits, E, K, normalize, ids, weights, scoring_sigmoid, router_bias, routed_scale);

    // Barrier 2 (FUSED Gate + Up + SiLU*up + Quantize(act) per expert -> eliminates Barrier 3 & L2 traffic.
    // Supports both homogeneous (Fg == Fu) and mixed-quant (Fg != Fu, e.g. Q4_K gate + Q6_K up) when input quant matches.)
    const int64_t g_panel_bytes = (H / kq_unit_k<Fg>()) * int64_t(kq_format<Fg>::unit_bytes);
    const int64_t u_panel_bytes = (H / kq_unit_k<Fu>()) * int64_t(kq_format<Fu>::unit_bytes);
    const int64_t gu_max_bytes = g_panel_bytes > u_panel_bytes ? g_panel_bytes : u_panel_bytes;
    const int64_t gu_slot_stride = (gu_max_bytes + 127) & ~int64_t(127);
    bool fused_gu_done = false;
    if constexpr (tok_custom_g == tok_custom_u) {
    if ((K % int(pool_parts)) == 0 && (F % 128) == 0 && gu_max_bytes <= 0xffff && gu_slot_stride <= int64_t(q8_0_slot_bytes)) {
        fused_gu_done = true;
        struct fused_gu_job {
            const unsigned char *gate_stack, *up_stack;
            const int *ids;
            const int16_t *x_codes;
            const float *x_scales, *x_sums;
            const int32_t *x_bias16;
            int K;
            int64_t H, F, g_row, u_row, g_units, u_units;
            unsigned g_bytes, u_bytes, slot_stride;
            unsigned char *vtcm;
            const unsigned char *down_stack;
            int64_t down_row, down_panel;
        } guj{gate_stack, up_stack, ids, x_codes_use, x_scales_use, x_sums_use, x_bias16_use, K, H, F, g_row, u_row,
              H / kq_unit_k<Fg>(), H / kq_unit_k<Fu>(), unsigned(g_panel_bytes), unsigned(u_panel_bytes),
              unsigned(gu_slot_stride), vtcm, down_stack, down_row,
              F / kq_unit_k<Fd>() * int64_t(kq_format<Fd>::unit_bytes)};
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            const auto &j = *static_cast<const fused_gu_job *>(opaque);
            using gfmt = kq_format<Fg>;
            using ufmt = kq_format<Fu>;
            moe_scratch &sc = g_moe;
            const unsigned stride = j.slot_stride;
            unsigned char *const slots = j.vtcm + part * q8_0_slot_bytes;
            int in_flight = int(q8_0_slot_bytes / stride);
            if (in_flight > 8) in_flight = 8;
            if (in_flight < 1) __builtin_trap();
            udma_ring &ring = g_udma_rings[part];
            const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(j.x_codes), j.x_scales, j.x_sums, nullptr, nullptr, j.x_bias16};
            const int64_t n_panels = j.F / 32;
            // The down phase's first bursts take the slots the last gate/up panels leave, when both use the same slots.
            const int64_t down_p0 = j.H / 32 * part / parts, down_np = j.H / 32 * (part + 1) / parts - down_p0;
            moe_down_ahead &ahead = g_moe_down_ahead[part];
            ahead.n = 0;
            const bool down_ahead = down_np > 0 && down_np <= 16 && down_np % 4 == 0 && 4 * j.down_panel == int64_t(stride)
                && in_flight <= 6 && n_panels * 2 % in_flight == 0 && in_flight <= j.K * (down_np / 4);
            for (int k = int(part); k < j.K; k += int(parts)) {
                const int64_t exp_base = int64_t(j.ids[k]) * j.F;
                const int64_t total_p = n_panels * 2;
                // Stream 4 contiguous gate panels (147 KB seq) then 4 contiguous up panels (147 KB seq) -> 4x fewer DRAM row jumps.
                auto ptr_of = [&](int64_t idx) -> const unsigned char * {
                    const int64_t grp = idx >> 3;           // group of 4 panels (8 total: 4 gate then 4 up)
                    const int64_t is_up = (idx >> 2) & 1;
                    const int64_t p = (grp << 2) + (idx & 3);
                    const unsigned char *stk = is_up ? j.up_stack : j.gate_stack;
                    const int64_t row_b = is_up ? j.u_row : j.g_row;
                    return stk + (exp_base + p * 32) * row_b;
                };
                auto bytes_of = [&](int64_t idx) -> unsigned {
                    return ((idx >> 2) & 1) ? j.u_bytes : j.g_bytes;
                };
                udma_descriptor *pending[8] = {};
                for (int i = 0; i < in_flight && i < total_p; ++i)
                    pending[i] = udma_push(ring, ptr_of(i), slots + i * stride, bytes_of(i));
                for (int64_t idx = 0; idx < total_p; ++idx) {
                    const int b = int(idx % in_flight);
                    udma_wait(pending[b]);
                    const int64_t is_up = (idx >> 2) & 1;
                    const unsigned char *buf = slots + b * stride;
                    const HVX_Vector acc = !is_up
                        ? moe_dot_panel<Fg, I8>(mj, buf, j.g_units)
                        : moe_dot_panel<Fu, I8>(mj, buf, j.u_units);
                    if (idx + in_flight < total_p)
                        pending[b] = udma_push(ring, ptr_of(idx + in_flight), const_cast<unsigned char *>(buf), bytes_of(idx + in_flight));
                    else if (down_ahead && k + int(parts) >= j.K) {
                        const int64_t bursts = down_np / 4;
                        const int64_t p = down_p0 + (b % bursts) * 4;
                        ahead.pending[b] = udma_push(ring, j.down_stack + (int64_t(j.ids[b / bursts]) * j.H + p * 32) * j.down_row,
                                                     const_cast<unsigned char *>(buf), stride);
                        ahead.n = b + 1;
                    }
                    const int64_t off = (idx >> 3) * 128;
                    const int64_t sub = idx & 3;
                    if (!is_up) {
                        *reinterpret_cast<HVX_Vector *>(sc.gate[k] + off + sub * 32) = acc;
                    } else {
                        *reinterpret_cast<HVX_Vector *>(sc.up[k] + off + sub * 32) = acc;
                        if (sub == 3) {
                            moe_silu_mul_quant_128<Fd, I8>(
                                sc.gate[k] + off, sc.up[k] + off, sc.act[k],
                                sc.act_codes[k], sc.act_scales[k], sc.act_sums[k], sc.act_bias16[k], off);
                        }
                    }
                }
            }
        }, &guj);
    }
    }
    if (!fused_gu_done) {
    if constexpr (Fg == Fu) {
        int64_t n = 0;
        auto add = [&](const unsigned char *w, float *o, const int16_t *codes, const float *scales, const float *sums) {
            s.tasks[n++] = moe_panel_task{w, reinterpret_cast<const uint32_t *>(codes), scales, sums, o, x_bias16_use};
        };
        for (int k = 0; k < K; ++k)
            for (int64_t p = 0; p < F / 32; ++p) {
                const int64_t row = int64_t(ids[k]) * F + p * 32;
                add(gate_stack + row * g_row, s.gate[k] + p * 32, x_codes_use, x_scales_use, x_sums_use);
                add(up_stack + row * u_row, s.up[k] + p * 32, x_codes_use, x_scales_use, x_sums_use);
            }
        moe_run_gather<Fg, I8>(s.tasks, n, H);
        struct act_job { int k; int64_t f; } aj{K, F};
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            const auto &j = *static_cast<const act_job *>(opaque);
            moe_scratch &sc = g_moe;
            for (int64_t k = int64_t(j.k) * part / parts; k < int64_t(j.k) * (part + 1) / parts; ++k) {
                for (int64_t i = 0; i < j.f; i += 128) {
                    HVX_Vector g[4], u[4], v[4];
                    for (int q = 0; q < 4; ++q) {
                        g[q] = *reinterpret_cast<const HVX_Vector *>(sc.gate[k] + i + 32 * q);
                        u[q] = *reinterpret_cast<const HVX_Vector *>(sc.up[k] + i + 32 * q);
                    }
                    hvx_sigmoid_gate_n(v, g, g);
                    for (int q = 0; q < 4; ++q)
                        *reinterpret_cast<HVX_Vector *>(sc.act[k] + i + 32 * q) = Q6_Vsf_vmpy_VsfVsf(v[q], u[q]);
                }
                moe_quantize_for<Fd, I8>(sc.act[k], j.f, sc.act_codes[k], sc.act_scales[k], sc.act_sums[k], sc.act_bias16[k]);
            }
        }, &aj);
    } else {
        int64_t ng = 0;
        for (int k = 0; k < K; ++k)
            for (int64_t p = 0; p < F / 32; ++p) {
                const int64_t row = int64_t(ids[k]) * F + p * 32;
                s.tasks[ng++] = moe_panel_task{gate_stack + row * g_row, reinterpret_cast<const uint32_t *>(x_codes_use),
                                               x_scales_use, x_sums_use, s.gate[k] + p * 32, x_bias16_use};
            }
        moe_run_gather<Fg, I8>(s.tasks, ng, H);
        const int16_t *u_codes_use = x_codes_use;
        const float *u_scales_use = x_scales_use, *u_sums_use = x_sums_use;
        const int32_t *u_bias16_use = x_bias16_use;
        constexpr bool tok_need_re_u = (tok_custom_g != tok_custom_u);
        if constexpr (tok_need_re_u) {
            alignas(128) static int16_t s_u_codes[moe_max_hidden];
            alignas(128) static float s_u_scales[moe_max_hidden / 32], s_u_sums[moe_max_hidden / 32];
            alignas(128) static int32_t s_u_bias16[moe_max_hidden / 16];
            moe_quantize_for<Fu, I8>(x_aligned, H, s_u_codes, s_u_scales, s_u_sums, s_u_bias16);
            u_codes_use = s_u_codes;
            u_scales_use = s_u_scales;
            u_sums_use = s_u_sums;
            u_bias16_use = s_u_bias16;
        }
        int64_t nu = 0;
        for (int k = 0; k < K; ++k)
            for (int64_t p = 0; p < F / 32; ++p) {
                const int64_t row = int64_t(ids[k]) * F + p * 32;
                s.tasks[nu++] = moe_panel_task{up_stack + row * u_row, reinterpret_cast<const uint32_t *>(u_codes_use),
                                               u_scales_use, u_sums_use, s.up[k] + p * 32, u_bias16_use};
            }
        moe_run_gather<Fu, I8>(s.tasks, nu, H);
        struct act_job { int k; int64_t f; } aj{K, F};
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            const auto &j = *static_cast<const act_job *>(opaque);
            moe_scratch &sc = g_moe;
            for (int64_t k = int64_t(j.k) * part / parts; k < int64_t(j.k) * (part + 1) / parts; ++k) {
                for (int64_t i = 0; i < j.f; i += 128) {
                    HVX_Vector g[4], u[4], v[4];
                    for (int q = 0; q < 4; ++q) {
                        g[q] = *reinterpret_cast<const HVX_Vector *>(sc.gate[k] + i + 32 * q);
                        u[q] = *reinterpret_cast<const HVX_Vector *>(sc.up[k] + i + 32 * q);
                    }
                    hvx_sigmoid_gate_n(v, g, g);
                    for (int q = 0; q < 4; ++q)
                        *reinterpret_cast<HVX_Vector *>(sc.act[k] + i + 32 * q) = Q6_Vsf_vmpy_VsfVsf(v[q], u[q]);
                }
                moe_quantize_for<Fd, I8>(sc.act[k], j.f, sc.act_codes[k], sc.act_scales[k], sc.act_sums[k], sc.act_bias16[k]);
            }
        }, &aj);
    }
    }

    // Barrier 3 (FUSED Down + WeightedSum + SharedAdd -> out directly. Zero s.down traffic, bit-exact FP32 order)
    struct fused_dn_job {
        const unsigned char *down_stack;
        const float *shared;
        float *out;
        const int *ids;
        const float *weights;
        float shared_weight;
        int K;
        int64_t H, F, down_row, units;
        unsigned char *vtcm;
    } dnj{down_stack, shared, out, ids, weights, shared_weight, K, H, F, down_row, F / kq_unit_k<Fd>(), vtcm};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const fused_dn_job *>(opaque);
        using fmt = kq_format<Fd>;
        moe_scratch &sc = g_moe;
        const int64_t n_panels = j.H / 32;
        const int64_t p0 = n_panels * part / parts, p1 = n_panels * (part + 1) / parts;
        const int64_t np = p1 - p0;
        if (np <= 0) return;
        const unsigned panel_bytes = unsigned(j.units * fmt::unit_bytes);
        unsigned char *const slots = j.vtcm + part * q8_0_slot_bytes;
        udma_ring &ring = g_udma_rings[part];
        const HVX_Vector ws = hvx_splat_sf(j.shared_weight);
        // Fast path: k outer, p inner with multi-panel contiguous UDMA bursts (e.g. 4 x 9 KB = 36 KB seq).
        // Accumulates directly into L2-resident j.out (avoiding dynamic-indexed HVX_Vector stack arrays) with
        // exact k=0..K-1 FP32 accumulation order (0-bit precision diff) and 4x fewer UDMAs / DRAM page jumps.
        if (np <= 16) {
            int64_t bp = 4;
            while (bp > 1 && (np % bp != 0 || unsigned(bp) * panel_bytes > 0xffffu || unsigned(bp) * panel_bytes * 2u > q8_0_slot_bytes))
                bp >>= 1;
            const unsigned burst_bytes = unsigned(bp) * panel_bytes;
            int in_flight = int(q8_0_slot_bytes / burst_bytes);
            if (in_flight > 6) in_flight = 6;
            if (in_flight < 1) __builtin_trap();
            const int64_t bursts_per_k = np / bp;
            const int64_t total_b = int64_t(j.K) * bursts_per_k;
            auto bptr_of = [&](int64_t bi) -> const unsigned char * {
                const int k = int(bi / bursts_per_k);
                const int64_t p = p0 + (bi % bursts_per_k) * bp;
                return j.down_stack + (int64_t(j.ids[k]) * j.H + p * 32) * j.down_row;
            };
            udma_descriptor *pending[6] = {};
            moe_down_ahead &ahead = g_moe_down_ahead[part];
            const int started = ahead.n;
            ahead.n = 0;
            for (int i = 0; i < in_flight && i < total_b; ++i)
                pending[i] = i < started ? ahead.pending[i] : udma_push(ring, bptr_of(i), slots + i * burst_bytes, burst_bytes);
            for (int64_t i = 0; i < np; ++i)
                *reinterpret_cast<HVX_UVector *>(j.out + (p0 + i) * 32) =
                    Q6_Vsf_vmpy_VsfVsf(ws, *reinterpret_cast<const HVX_UVector *>(j.shared + (p0 + i) * 32));
            for (int64_t bi = 0; bi < total_b; ++bi) {
                const int b = int(bi % in_flight);
                udma_wait(pending[b]);
                const int k = int(bi / bursts_per_k);
                const int64_t lp0 = (bi % bursts_per_k) * bp;
                const HVX_Vector wk_v = hvx_splat_sf(j.weights[k]);
                const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(sc.act_codes[k]), sc.act_scales[k], sc.act_sums[k], nullptr, nullptr, sc.act_bias16[k]};
                const unsigned char *buf = slots + b * burst_bytes;
                for (int64_t sub = 0; sub < bp; ++sub) {
                    const unsigned char *pbuf = buf + sub * panel_bytes;
                    const HVX_Vector acc = moe_dot_panel<Fd, I8>(mj, pbuf, j.units);
                    HVX_UVector *dst = reinterpret_cast<HVX_UVector *>(j.out + (p0 + lp0 + sub) * 32);
                    *dst = Q6_Vsf_vadd_VsfVsf(*dst, Q6_Vsf_vmpy_VsfVsf(wk_v, acc));
                }
                if (bi + in_flight < total_b)
                    pending[b] = udma_push(ring, bptr_of(bi + in_flight), const_cast<unsigned char *>(buf), burst_bytes);
            }
            return;
        }
        int in_flight = int(q8_0_slot_bytes / panel_bytes);
        if (in_flight > 8) in_flight = 8;
        if (in_flight < 1) __builtin_trap();
        const int64_t total = np * j.K;
        auto ptr_of = [&](int64_t idx) -> const unsigned char * {
            const int64_t p = p0 + idx / j.K;
            const int k = int(idx % j.K);
            return j.down_stack + (int64_t(j.ids[k]) * j.H + p * 32) * j.down_row;
        };
        udma_descriptor *pending[8] = {};
        for (int i = 0; i < in_flight && i < total; ++i)
            pending[i] = udma_push(ring, ptr_of(i), slots + i * panel_bytes, panel_bytes);
        HVX_Vector out_v = Q6_V_vzero();
        for (int64_t idx = 0; idx < total; ++idx) {
            const int b = int(idx % in_flight);
            udma_wait(pending[b]);
            const int64_t p = p0 + idx / j.K;
            const int k = int(idx % j.K);
            if (k == 0)
                out_v = Q6_Vsf_vmpy_VsfVsf(ws, *reinterpret_cast<const HVX_UVector *>(j.shared + p * 32));
            const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(sc.act_codes[k]), sc.act_scales[k], sc.act_sums[k], nullptr, nullptr, sc.act_bias16[k]};
            HVX_Vector acc = Q6_V_vzero();
            const unsigned char *buf = slots + b * panel_bytes;
            for (int64_t u = 0; u < j.units; ++u)
                acc = moe_dot<Fd, I8>(mj, buf + u * fmt::unit_bytes, u, acc);
            if (idx + in_flight < total)
                pending[b] = udma_push(ring, ptr_of(idx + in_flight), const_cast<unsigned char *>(buf), panel_bytes);
            out_v = Q6_Vsf_vadd_VsfVsf(out_v, Q6_Vsf_vmpy_VsfVsf(hvx_splat_sf(j.weights[k]), acc));
            if (k + 1 == j.K)
                *reinterpret_cast<HVX_UVector *>(j.out + p * 32) = out_v;
        }
    }, &dnj);
}


// ---- Several token rows per call (prefill): every selected expert's panels stream once per call ----------------
// The rows are routed together (router rows through VTCM once per group of up to 8 token rows), grouped by
// expert, and each gate/up/down panel is DMA'd once and reduced against every row that selected it. Per row the
// router logits, the selection, the gate/up/down values and the activation quantization are those of
// routed_experts_token (the same reductions in the same order); only the final sum adds the experts in expert
// order instead of selection order.
constexpr int64_t moe_max_rows = 2048;

// One panel list entry: a gate (then its up) or a down panel of one expert, against that expert's slots.
struct moe_rows_task {
    const unsigned char *w;
    int32_t expert, panel;
};

struct moe_rows_scratch {
    int64_t rows = 0, hidden = 0, ff = 0, top_k = 0, experts = 0;
    unsigned char *memory = nullptr;
    float *x = nullptr, *x_scales = nullptr, *x_sums = nullptr, *logits = nullptr;
    int16_t *x_codes = nullptr, *act_codes = nullptr;
    float *act = nullptr, *act_scales = nullptr, *act_sums = nullptr;
    int32_t *x_bias16 = nullptr, *act_bias16 = nullptr;
    int32_t *slot_expert = nullptr, *expert_start = nullptr, *expert_slots = nullptr;
    float *slot_weight = nullptr, *shared_weight = nullptr;
    float *gate_tmp = nullptr;  // per part: rows x 32 gate values of the panel being reduced
    float *shared = nullptr;    // the rows' shared-expert outputs (FP32)
    struct moe_rows_task *tasks = nullptr;
    int64_t act_bytes = 0;
    const float *x_src = nullptr, *shared_src = nullptr;  // optional zero-copy caller buffers (reset after each call)
    bool x_hf_ready = false;    // true when moe_rows_router_vtcm_fp32 already populated linear FP16 x_hf in x_codes
    inline const float *x_in() const { return x_src ? x_src : x; }
    inline const float *shared_in() const { return shared_src ? shared_src : shared; }
};
inline moe_rows_scratch g_moe_rows;

inline bool moe_rows_reserve(int64_t T, int64_t H, int64_t F, int64_t K, int64_t E) {
    moe_rows_scratch &s = g_moe_rows;
    if (s.memory && T <= s.rows && H == s.hidden && F == s.ff && K == s.top_k && E == s.experts) return true;
    free(s.memory);
    s.memory = nullptr;
    int64_t at = 0;
    auto take = [&](int64_t bytes) { const int64_t here = at; at += (bytes + 127) / 128 * 128; return here; };
    const int64_t act_fp32_bytes = T * K * F * 4;
    const int64_t act_tile_bytes = (E + (T * K) / 32 + 1) * F * 64;
    // For T > 512 (PF1024/PF2048), HMX prefill is always active: allocate pre-packed FP16 tile s.act and skip
    // HVX-only scratch (act_codes/act_scales/act_sums/act_bias16/gate_tmp) to halve cDSP heap footprint.
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const bool hmx_compact = (T > 512 && (H % 256) == 0 && (F % 256) == 0);
#if defined(FTT_HEXAGON_W8A8_HMX)
#ifndef FTT_MOE_W8A8_MIN_TOKS_PER_EXP
#define FTT_MOE_W8A8_MIN_TOKS_PER_EXP 256
#endif
    const bool need_w8a8_moe = hmx_compact && (T >= 64) && (T * K >= E * int64_t(FTT_MOE_W8A8_MIN_TOKS_PER_EXP));
#else
    const bool need_w8a8_moe = false;
#endif
#else
    const bool hmx_compact = false;
    const bool need_w8a8_moe = false;
#endif
    const int64_t act_alloc_bytes = (hmx_compact && !need_w8a8_moe) ? act_tile_bytes : (act_fp32_bytes > act_tile_bytes ? act_fp32_bytes : act_tile_bytes);
    const int64_t ox = take(T * H * 4), oxc = take(T * H * 2),
                  oxs = hmx_compact ? (need_w8a8_moe ? take(T * 4) : -1) : take(T * H / 32 * 4),
                  oxu = hmx_compact ? -1 : take(T * H / 32 * 4),
                  oxb = hmx_compact ? -1 : take(T * H / 16 * 4),
                  ol = take(T * E * 4), oa = take(act_alloc_bytes),
                  oac = hmx_compact ? (need_w8a8_moe ? take(T * K * F) : -1) : take(T * K * F * 2),
                  oas = hmx_compact ? (need_w8a8_moe ? take(T * K * 4) : -1) : take(T * K * F / 32 * 4),
                  oau = hmx_compact ? -1 : take(T * K * F / 32 * 4),
                  oab = hmx_compact ? -1 : take(T * K * F / 16 * 4),
                  ose = take(T * K * 4),
                  oes = take((E + 1) * 4), oel = take(T * K * 4), osw = take(T * K * 4), osh = take(T * 4),
                  ogt = hmx_compact ? -1 : take(int64_t(pool_parts) * T * 32 * 4), osr = take(T * H * 4),
                  otk = take(E * (2 * F / 32 > H / 32 ? 2 * F / 32 : H / 32) * int64_t(sizeof(moe_rows_task)));
    unsigned char *raw = static_cast<unsigned char *>(malloc(size_t(at + 128)));
    if (!raw) return false;
    unsigned char *base = reinterpret_cast<unsigned char *>((reinterpret_cast<uintptr_t>(raw) + 127) & ~uintptr_t(127));
    s = moe_rows_scratch{T, H, F, K, E, raw,
                         reinterpret_cast<float *>(base + ox),
                         oxs >= 0 ? reinterpret_cast<float *>(base + oxs) : nullptr,
                         oxu >= 0 ? reinterpret_cast<float *>(base + oxu) : nullptr,
                         reinterpret_cast<float *>(base + ol),
                         reinterpret_cast<int16_t *>(base + oxc),
                         oac >= 0 ? reinterpret_cast<int16_t *>(base + oac) : nullptr,
                         reinterpret_cast<float *>(base + oa),
                         oas >= 0 ? reinterpret_cast<float *>(base + oas) : nullptr,
                         oau >= 0 ? reinterpret_cast<float *>(base + oau) : nullptr,
                         oxb >= 0 ? reinterpret_cast<int32_t *>(base + oxb) : nullptr,
                         oab >= 0 ? reinterpret_cast<int32_t *>(base + oab) : nullptr,
                         reinterpret_cast<int32_t *>(base + ose),
                         reinterpret_cast<int32_t *>(base + oes), reinterpret_cast<int32_t *>(base + oel),
                         reinterpret_cast<float *>(base + osw), reinterpret_cast<float *>(base + osh),
                         ogt >= 0 ? reinterpret_cast<float *>(base + ogt) : nullptr,
                         reinterpret_cast<float *>(base + osr),
                         reinterpret_cast<moe_rows_task *>(base + otk), act_alloc_bytes};
    return true;
}

#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
// 3-pass 14-bit x 14-bit exact W8A8 INT8 HMX router (X_hi*W_hi [24-bit readout] + X_hi*W_lo + X_lo*W_hi):
// Achieves ~22-bit FP32 precision (cos = 1.0000000, exact Top-K routing) at ~10x the speed of FP32 HVX
// (~175 us vs ~1,650-2,000 us per layer on 512x256x2048), while fusing x_hf (Phase 1) and shared_gate dot.
__attribute__((noinline)) inline bool moe_rows_router_vtcm_hmx_range(const float *router, int64_t t_off, int64_t T, int64_t H, int64_t E, unsigned char *vtcm,
                                     const float *shared_gate) {
    if (T < 64 || (H & 127) != 0 || (E & 31) != 0 || H > 4096 || E > 512) return false;
    const uint32_t n_rt64 = uint32_t((T + 63) / 64);
    const uint32_t n_k_tiles = uint32_t(H / 32);
    const uint32_t n_panels = uint32_t(E / 32);
    const uint32_t n_pairs = (n_panels + 1u) / 2u;
    const uint32_t n_panels_pad = n_pairs * 2u;
    const uint32_t e_pad = n_panels_pad * 32u;
    auto a2k = [](uint32_t x) { return (x + 2047u) & ~2047u; };
    const uint32_t x_bytes = a2k(n_rt64 * n_k_tiles * hmx_w8a8::ACT_TILE_BYTES);
    const uint32_t w_bytes = a2k(n_pairs * n_k_tiles * (2u * hmx_w8a8::WT_TILE_BYTES));
    const uint32_t b_hh_bytes = a2k(n_panels_pad * 3u * hmx_w8a8::BIAS_BANK_BYTES);
    const uint32_t b_2_bytes  = a2k(n_panels_pad * 2u * hmx_w8a8::BIAS_BANK_BYTES);
    const uint32_t out_hh_bytes = a2k(n_rt64 * n_panels_pad * 3u * hmx_w8a8::ACT_TILE_BYTES);
    const uint32_t out_2_bytes  = a2k(n_rt64 * n_panels_pad * 2u * hmx_w8a8::ACT_TILE_BYTES);
    const uint32_t meta_bytes = a2k((n_rt64 * 64u + 3u * e_pad + 128u) * 4u);
    const uint32_t row_bytes = uint32_t(H) * 4u;
    const uint32_t quad_bytes = 4u * row_bytes;  // 32 KB for H=2048 (fits in 16-bit 64KB UDMA when H<=4096)
    const uint32_t stage_per_part = a2k(2u * quad_bytes);  // double-buffered 4-row UDMA stage per thread.
    const uint32_t total_vtcm = 2u * x_bytes + 2u * w_bytes + b_hh_bytes + 2u * b_2_bytes
                                + out_hh_bytes + 2u * out_2_bytes + meta_bytes + uint32_t(pool_parts) * stage_per_part;
    if (quad_bytes > 0xffffu || total_vtcm > hmx_vtcm_bytes) return false;

    uint32_t off = 0;
    uint8_t *const x_hi_base = vtcm + off; off += x_bytes;
    uint8_t *const x_lo_base = vtcm + off; off += x_bytes;
    uint8_t *const w_hi_base = vtcm + off; off += w_bytes;
    uint8_t *const w_lo_base = vtcm + off; off += w_bytes;
    uint8_t *const bias_hh_base = vtcm + off; off += b_hh_bytes;
    uint8_t *const bias_hl_base = vtcm + off; off += b_2_bytes;
    uint8_t *const bias_lh_base = vtcm + off; off += b_2_bytes;
    uint8_t *const out_hh_base = vtcm + off; off += out_hh_bytes;
    uint8_t *const out_hl_base = vtcm + off; off += out_2_bytes;
    uint8_t *const out_lh_base = vtcm + off; off += out_2_bytes;
    float *const sx_vtcm = reinterpret_cast<float *>(vtcm + off);
    float *const dw_hh_vtcm = sx_vtcm + n_rt64 * 64u;
    float *const dw_hl_vtcm = dw_hh_vtcm + e_pad;
    float *const dw_lh_vtcm = dw_hl_vtcm + e_pad;
    off += meta_bytes;
    uint8_t *const stage_base = vtcm + off;

    moe_rows_scratch &s = g_moe_rows;
    const float *const x_base = s.x_in() + t_off * H;
    uint16_t *const x_hf = s.x_codes ? (reinterpret_cast<uint16_t *>(s.x_codes) + t_off * H) : nullptr;
    float *const logits_out = s.logits + t_off * E;
    float *const shw_out = s.shared_weight + t_off;
    const bool build_hf = (x_hf != nullptr);

    // Per-expert reduction arrays for parallel 4-row W quantization (all 8 threads active even for E=128)
    alignas(128) float sw_all[512];
    alignas(128) int32_t sum_hi_all[512], l1_hi_all[512], sum_lo_all[512], l1_lo_all[512];

    // Step 1: Parallel 14-bit quantization of X (4-row UDMA + fused x_hf & shared_gate + single-pass CM pack)
    // and W (4-row UDMA + 4x32 HVX word-transpose -> zero scalar lane bottlenecks, all 8 threads active)
    auto prep_fn = [&](unsigned part, unsigned parts) {
        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector magic = Q6_V_vsplat_R(0x4b400000);
        const HVX_Vector c_hi = Q6_V_vsplat_R(16319), c_lo = Q6_V_vsplat_R(-16319);
        const HVX_Vector c64 = Q6_V_vsplat_R(64);
        const HVX_Vector v_zp = Q6_Vb_vsplat_R(0x80);
        const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
        const int n_vec32 = int(H / 32);
        const int n_vec128 = int(H / 128);
        auto lane0_f = [](HVX_Vector v) __attribute__((always_inline)) -> float {
            int32_t b = Q6_R_vextract_VR(v, 0);
            float f; memcpy(&f, &b, 4);
            return f;
        };
        float *const stg[2] = {
            reinterpret_cast<float *>(stage_base + part * stage_per_part),
            reinterpret_cast<float *>(stage_base + part * stage_per_part + quad_bytes),
        };
        udma_ring &ring = g_udma_rings[part];

        // 1a) Quantize X row-quads with double-buffered 32KB UDMA into VTCM + fused x_hf + shared_gate + direct CM pack.
        const uint32_t total_quads = n_rt64 * 16u;
        const uint32_t q0 = total_quads * part / parts, q1 = total_quads * (part + 1u) / parts;
        const HVX_UVector *const sg = shared_gate ? reinterpret_cast<const HVX_UVector *>(shared_gate) : nullptr;
        const bool x_bypass = hmx_w8a8::ddr_bypass_is_clean(x_base, uint64_t(T) * uint64_t(H) * 4ull);
        auto push_x_quad = [&](uint32_t qi, int b) -> udma_descriptor * {
            const int64_t r_base = int64_t(qi) * 4;
            if (r_base >= T) return nullptr;
            const int64_t cnt = (r_base + 4 <= T) ? 4 : (T - r_base);
            return x_bypass ? udma_push(ring, x_base + r_base * H, stg[b], unsigned(cnt * row_bytes))
                            : udma_push_l2(ring, x_base + r_base * H, stg[b], unsigned(cnt * row_bytes));
        };
        if (q0 < q1) {
            udma_descriptor *pend[2] = {push_x_quad(q0, 0), nullptr};
            for (uint32_t qi = q0; qi < q1; ++qi) {
                const int cur = int((qi - q0) & 1u), nxt = cur ^ 1;
                if (qi + 1u < q1) pend[nxt] = push_x_quad(qi + 1u, nxt);
                if (pend[cur]) udma_wait(pend[cur]);
                const uint32_t rt = qi >> 4, rg = qi & 15u;
                const int64_t r_base = int64_t(rt) * 64 + int64_t(rg) * 4;
                HVX_Vector v_inv[4];
                bool valid_r[4];
                for (int r = 0; r < 4; ++r) {
                    const int64_t t = r_base + r;
                    valid_r[r] = (t < T);
                    if (!valid_r[r]) {
                        sx_vtcm[t] = 0.0f;
                        v_inv[r] = Q6_V_vzero();
                        continue;
                    }
                    const HVX_Vector *__restrict src = reinterpret_cast<const HVX_Vector *>(stg[cur] + r * H);
                    HVX_Vector *__restrict hf_dst = build_hf ? reinterpret_cast<HVX_Vector *>(x_hf + t * H) : nullptr;
                    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero();
                    if (sg) {
                        HVX_Vector g0 = Q6_V_vzero(), g1 = Q6_V_vzero();
                        for (int i = 0; i < n_vec32; i += 2) {
                            const HVX_Vector v0 = src[i + 0], v1 = src[i + 1];
                            mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(v0, abs_mask));
                            mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(v1, abs_mask));
                            g0 = Q6_Vqf32_vadd_Vqf32Vqf32(g0, Q6_Vqf32_vmpy_VsfVsf(sg[i + 0], v0));
                            g1 = Q6_Vqf32_vadd_Vqf32Vqf32(g1, Q6_Vqf32_vmpy_VsfVsf(sg[i + 1], v1));
                            if (hf_dst) hf_dst[i >> 1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
                        }
                        shw_out[t] = 1.0f / (1.0f + hexagon_libm_expf(-hvx_sum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(g0, g1)))));
                    } else {
                        for (int i = 0; i < n_vec32; i += 2) {
                            const HVX_Vector v0 = src[i + 0], v1 = src[i + 1];
                            mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(v0, abs_mask));
                            mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(v1, abs_mask));
                            if (hf_dst) hf_dst[i >> 1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
                        }
                        shw_out[t] = 1.0f;
                    }
                    const float amax = lane0_f(hmx_w8a8::vmax_reduce_sf(Q6_Vsf_vmax_VsfVsf(mx0, mx1)));
                    sx_vtcm[t] = amax * (1.0f / 16319.0f);
                    v_inv[r] = hvx_f32((amax > 1e-30f) ? (16319.0f / amax) : 0.0f);
                }
                // Direct 4-row VTCM -> CM tile quantization & transpose (zero intermediate buffer)
                uint8_t *const rt_hi = x_hi_base + size_t(rt) * n_k_tiles * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *const rt_lo = x_lo_base + size_t(rt) * n_k_tiles * hmx_w8a8::ACT_TILE_BYTES;
                const HVX_Vector *const sr[4] = {
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 0 * H),
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 1 * H),
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 2 * H),
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 3 * H),
                };
                for (int k4 = 0; k4 < n_vec128; ++k4) {
                    HVX_Vector bh[4], bl[4];
                    for (int r = 0; r < 4; ++r) {
                        if (!valid_r[r]) { bh[r] = v_zp; bl[r] = v_zp; continue; }
                        HVX_Vector wh[4], wl[4];
                        const HVX_Vector inv_r = v_inv[r];
                        const HVX_Vector *const sp = sr[r] + k4 * 4;
                        for (int j = 0; j < 4; ++j) {
                            const HVX_Vector rounded = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sp[j], inv_r), magic);
                            const HVX_Vector q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(rounded, magic), c_hi), c_lo);
                            wh[j] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(q, c64), 7);
                            wl[j] = Q6_Vw_vsub_VwVw(q, Q6_Vw_vasl_VwR(wh[j], 7));
                        }
                        const HVX_Vector hh01 = Q6_Vh_vpacke_VwVw(wh[1], wh[0]), hh23 = Q6_Vh_vpacke_VwVw(wh[3], wh[2]);
                        const HVX_Vector hl01 = Q6_Vh_vpacke_VwVw(wl[1], wl[0]), hl23 = Q6_Vh_vpacke_VwVw(wl[3], wl[2]);
                        bh[r] = Q6_V_vxor_VV(Q6_Vb_vpacke_VhVh(hh23, hh01), v_zp);
                        bl[r] = Q6_V_vxor_VV(Q6_Vb_vpacke_VhVh(hl23, hl01), v_zp);
                    }
                    const size_t kt = size_t(k4 * 4);
                    {
                        const HVX_VectorPair t01 = Q6_W_vdeal_VVR(bh[1], bh[0], -32);
                        const HVX_VectorPair t23 = Q6_W_vdeal_VVR(bh[3], bh[2], -32);
                        const HVX_VectorPair r02 = Q6_W_vdeal_VVR(Q6_V_lo_W(t23), Q6_V_lo_W(t01), -32);
                        const HVX_VectorPair r13 = Q6_W_vdeal_VVR(Q6_V_hi_W(t23), Q6_V_hi_W(t01), -32);
                        reinterpret_cast<HVX_Vector *>(rt_hi + (kt + 0) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_lo_W(r02);
                        reinterpret_cast<HVX_Vector *>(rt_hi + (kt + 1) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_lo_W(r13);
                        reinterpret_cast<HVX_Vector *>(rt_hi + (kt + 2) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_hi_W(r02);
                        reinterpret_cast<HVX_Vector *>(rt_hi + (kt + 3) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_hi_W(r13);
                    }
                    {
                        const HVX_VectorPair t01 = Q6_W_vdeal_VVR(bl[1], bl[0], -32);
                        const HVX_VectorPair t23 = Q6_W_vdeal_VVR(bl[3], bl[2], -32);
                        const HVX_VectorPair r02 = Q6_W_vdeal_VVR(Q6_V_lo_W(t23), Q6_V_lo_W(t01), -32);
                        const HVX_VectorPair r13 = Q6_W_vdeal_VVR(Q6_V_hi_W(t23), Q6_V_hi_W(t01), -32);
                        reinterpret_cast<HVX_Vector *>(rt_lo + (kt + 0) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_lo_W(r02);
                        reinterpret_cast<HVX_Vector *>(rt_lo + (kt + 1) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_lo_W(r13);
                        reinterpret_cast<HVX_Vector *>(rt_lo + (kt + 2) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_hi_W(r02);
                        reinterpret_cast<HVX_Vector *>(rt_lo + (kt + 3) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_hi_W(r13);
                    }
                }
            }
        }

        // 1b) Quantize W in 4-row quads across ALL 8 threads (32KB double-buffered UDMA + 4x32 HVX word transpose)
        const uint32_t total_wquads = uint32_t(E / 4);
        const uint32_t wq0 = total_wquads * part / parts, wq1 = total_wquads * (part + 1u) / parts;
        if (wq0 < wq1) {
            udma_descriptor *pend[2] = {udma_push(ring, router + int64_t(wq0 * 4u) * H, stg[0], quad_bytes), nullptr};
            for (uint32_t wq = wq0; wq < wq1; ++wq) {
                const int cur = int((wq - wq0) & 1u), nxt = cur ^ 1;
                if (wq + 1u < wq1)
                    pend[nxt] = udma_push(ring, router + int64_t((wq + 1u) * 4u) * H, stg[nxt], quad_bytes);
                udma_wait(pend[cur]);
                const uint32_t e_base = wq * 4u;
                const uint32_t panel = e_base >> 5, c0 = e_base & 31u;
                const uint32_t pair = panel >> 1, sub = panel & 1u;
                uint8_t *const wh_panel = w_hi_base + size_t(pair) * n_k_tiles * (2u * hmx_w8a8::WT_TILE_BYTES) + sub * hmx_w8a8::WT_TILE_BYTES;
                uint8_t *const wl_panel = w_lo_base + size_t(pair) * n_k_tiles * (2u * hmx_w8a8::WT_TILE_BYTES) + sub * hmx_w8a8::WT_TILE_BYTES;
                HVX_Vector v_inv[4];
                const HVX_Vector *const wr[4] = {
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 0 * H),
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 1 * H),
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 2 * H),
                    reinterpret_cast<const HVX_Vector *>(stg[cur] + 3 * H),
                };
                for (int r = 0; r < 4; ++r) {
                    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero();
                    for (int i = 0; i < n_vec32; i += 2) {
                        mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(wr[r][i + 0], abs_mask));
                        mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(wr[r][i + 1], abs_mask));
                    }
                    const float amax = lane0_f(hmx_w8a8::vmax_reduce_sf(Q6_Vsf_vmax_VsfVsf(mx0, mx1)));
                    sw_all[e_base + uint32_t(r)] = amax * (1.0f / 16319.0f);
                    v_inv[r] = hvx_f32(amax > 1e-30f ? (16319.0f / amax) : 0.0f);
                }
                HVX_Vector vs_hi[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                HVX_Vector vl_hi[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                HVX_Vector vs_lo[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                HVX_Vector vl_lo[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                alignas(128) uint64_t th_q[4][16], tl_q[4][16];
                for (int k4 = 0; k4 < n_vec128; ++k4) {
                    HVX_Vector bh[4], bl[4];
                    for (int r = 0; r < 4; ++r) {
                        HVX_Vector wh[4], wl[4];
                        const HVX_Vector inv_r = v_inv[r];
                        const HVX_Vector *const wp = wr[r] + k4 * 4;
                        for (int j = 0; j < 4; ++j) {
                            const HVX_Vector rounded = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(wp[j], inv_r), magic);
                            const HVX_Vector q = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(rounded, magic), c_hi), c_lo);
                            wh[j] = Q6_Vw_vasr_VwR(Q6_Vw_vadd_VwVw(q, c64), 7);
                            wl[j] = Q6_Vw_vsub_VwVw(q, Q6_Vw_vasl_VwR(wh[j], 7));
                        }
                        const HVX_Vector hh01 = Q6_Vh_vpacke_VwVw(wh[1], wh[0]), hh23 = Q6_Vh_vpacke_VwVw(wh[3], wh[2]);
                        const HVX_Vector hl01 = Q6_Vh_vpacke_VwVw(wl[1], wl[0]), hl23 = Q6_Vh_vpacke_VwVw(wl[3], wl[2]);
                        bh[r] = Q6_Vb_vpacke_VhVh(hh23, hh01);
                        bl[r] = Q6_Vb_vpacke_VhVh(hl23, hl01);
                        vs_hi[r] = Q6_Vw_vrmpyacc_VwVbVb(vs_hi[r], bh[r], v_one_s8);
                        vl_hi[r] = Q6_Vw_vrmpyacc_VwVubVb(vl_hi[r], Q6_Vb_vabs_Vb(bh[r]), v_one_s8);
                        vs_lo[r] = Q6_Vw_vrmpyacc_VwVbVb(vs_lo[r], bl[r], v_one_s8);
                        vl_lo[r] = Q6_Vw_vrmpyacc_VwVubVb(vl_lo[r], Q6_Vb_vabs_Vb(bl[r]), v_one_s8);
                    }
                    // 4x32 HVX word transpose: packs 4 rows per v into contiguous 16B (2x uint64_t) -> 4x fewer VTCM stores.
                    auto xpose4_store = [&](HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
                                            uint64_t (&tq)[4][16], uint8_t *w_panel) __attribute__((always_inline)) {
                        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(v1, v0, -4);
                        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(v3, v2, -4);
                        const HVX_VectorPair u0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
                        const HVX_VectorPair u1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
                        *reinterpret_cast<HVX_Vector *>(tq[0]) = Q6_V_lo_W(u0);
                        *reinterpret_cast<HVX_Vector *>(tq[1]) = Q6_V_hi_W(u0);
                        *reinterpret_cast<HVX_Vector *>(tq[2]) = Q6_V_lo_W(u1);
                        *reinterpret_cast<HVX_Vector *>(tq[3]) = Q6_V_hi_W(u1);
                        for (uint32_t sub_k = 0; sub_k < 4u; ++sub_k) {
                            uint8_t *dt = w_panel + size_t(uint32_t(k4 * 4) + sub_k) * (2u * hmx_w8a8::WT_TILE_BYTES) + c0 * 4u;
                            const uint64_t *sq = tq[sub_k];
                            for (uint32_t v = 0; v < 8u; ++v) {
                                uint64_t *d64 = reinterpret_cast<uint64_t *>(dt + v * 128u);
                                d64[0] = sq[2u * v + 0u];
                                d64[1] = sq[2u * v + 1u];
                            }
                        }
                    };
                    xpose4_store(bh[0], bh[1], bh[2], bh[3], th_q, wh_panel);
                    xpose4_store(bl[0], bl[1], bl[2], bl[3], tl_q, wl_panel);
                }
                auto sum_i32 = [](HVX_Vector v) __attribute__((always_inline)) -> int32_t {
                    for (int sh = 64; sh >= 4; sh >>= 1) v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, sh));
                    return Q6_R_vextract_VR(v, 0);
                };
                for (int r = 0; r < 4; ++r) {
                    sum_hi_all[e_base + uint32_t(r)] = sum_i32(vs_hi[r]);
                    l1_hi_all[e_base + uint32_t(r)]  = sum_i32(vl_hi[r]);
                    sum_lo_all[e_base + uint32_t(r)] = sum_i32(vs_lo[r]);
                    l1_lo_all[e_base + uint32_t(r)]  = sum_i32(vl_lo[r]);
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(prep_fn) *>(o))(p, ps); }, &prep_fn);
    // Emit 3x8b/2x8b bias banks for all n_panels (and zero-pad the dummy odd panel if n_panels is odd, e.g. E=160)
    {
        bool hvx_locked = false;
        if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
        for (uint32_t panel = 0; panel < n_panels; ++panel) {
            const HVX_Vector v_sw = *reinterpret_cast<const HVX_Vector *>(sw_all + panel * 32u);
            const HVX_Vector v_sum_hi = *reinterpret_cast<const HVX_Vector *>(sum_hi_all + panel * 32u);
            const HVX_Vector v_l1_hi  = *reinterpret_cast<const HVX_Vector *>(l1_hi_all + panel * 32u);
            const HVX_Vector v_sum_lo = *reinterpret_cast<const HVX_Vector *>(sum_lo_all + panel * 32u);
            const HVX_Vector v_l1_lo  = *reinterpret_cast<const HVX_Vector *>(l1_lo_all + panel * 32u);
            {
                const HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_hi, 7);
                const HVX_Vector v_p = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(9), Q6_Vuw_vcl0_Vuw(v_max_mag)));
                const HVX_Vector v_rnd = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
                const HVX_Vector v_ib = Q6_Vw_vsub_VwVw(
                    Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(8388608), v_p), v_rnd),
                    Q6_Vw_vasl_VwR(v_sum_hi, 7));
                const HVX_Vector v_pow2 = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
                *reinterpret_cast<HVX_Vector *>(dw_hh_vtcm + panel * 32u) =
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_sw, hvx_f32(16384.0f)), v_pow2);
                auto *b_out = reinterpret_cast<HVX_Vector *>(bias_hh_base + size_t(panel) * 3u * hmx_w8a8::BIAS_BANK_BYTES);
                b_out[0] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(8),  v_p), 10);
                b_out[1] = v_ib;
                b_out[2] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p), 10);
                b_out[3] = v_ib;
                b_out[4] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p), 10);
                b_out[5] = v_ib;
            }
            hmx_w8a8::kq_emit_scales_and_bias(
                v_sw, 128.0f, v_sum_lo, v_l1_lo, dw_hl_vtcm + panel * 32u,
                reinterpret_cast<HVX_Vector *>(bias_hl_base + size_t(panel) * 2u * hmx_w8a8::BIAS_BANK_BYTES));
            hmx_w8a8::kq_emit_scales_and_bias(
                v_sw, 128.0f, v_sum_hi, v_l1_hi, dw_lh_vtcm + panel * 32u,
                reinterpret_cast<HVX_Vector *>(bias_lh_base + size_t(panel) * 2u * hmx_w8a8::BIAS_BANK_BYTES));
        }
        if (n_panels < n_panels_pad) {
            const HVX_Vector zv = Q6_V_vzero();
            auto *bhh = reinterpret_cast<HVX_Vector *>(bias_hh_base + size_t(n_panels) * 3u * hmx_w8a8::BIAS_BANK_BYTES);
            for (int i = 0; i < 6; ++i) bhh[i] = zv;
            auto *bhl = reinterpret_cast<HVX_Vector *>(bias_hl_base + size_t(n_panels) * 2u * hmx_w8a8::BIAS_BANK_BYTES);
            auto *blh = reinterpret_cast<HVX_Vector *>(bias_lh_base + size_t(n_panels) * 2u * hmx_w8a8::BIAS_BANK_BYTES);
            for (int i = 0; i < 4; ++i) { bhl[i] = zv; blh[i] = zv; }
        }
        if (hvx_locked) qurt_hvx_unlock();
    }
    if (build_hf) s.x_hf_ready = true;

    // Step 2: 3-pass W8A8 INT8 HMX (hh [3x8b], hl [2x8b], lh [2x8b]) on thread 0 (~50 us total)
    {
        bool hvx_locked = false;
        if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (!hmx_lock()) __builtin_trap();
        const uint32_t cm_rng = hmx_w8a8::out_cm_range();
        const uint32_t cvt_p_hi_ret = hmx_w8a8::cvt_ctrl(0, 0, 1);
        const uint32_t cvt_p_mid_ret = hmx_w8a8::cvt_ctrl(1, 1, 1);
        const uint32_t cvt_s_hi_ret = hmx_w8a8::cvt_ctrl(2, 0, 1);
        const uint32_t cvt_s_mid_ret = hmx_w8a8::cvt_ctrl(3, 1, 1);
        const uint32_t cvt_p_lo_clr = hmx_w8a8::cvt_ctrl(0, 1, 0);
        const uint32_t cvt_s_lo_clr = hmx_w8a8::cvt_ctrl(2, 1, 0);
        const uint32_t cvt_p_hi = hmx_w8a8::cvt_ctrl(0, 0, 1);
        const uint32_t cvt_p_lo = hmx_w8a8::cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = hmx_w8a8::cvt_ctrl(2, 0, 1);
        const uint32_t cvt_s_lo = hmx_w8a8::cvt_ctrl(3, 1, 0);

        auto deep_mm_w8 = [&](const uint8_t *act_base, const uint8_t *wt_pair) __attribute__((always_inline)) {
            __asm__ __volatile__("mxclracc\n" ::: "memory");
            for (uint32_t kt = 0; kt < n_k_tiles; kt += 32u) {
                const uint32_t n_kt = (n_k_tiles - kt < 32u) ? (n_k_tiles - kt) : 32u;
                const uint32_t a_r = hmx_w8a8::act_sm_range(n_kt);
                const uint32_t w_r = hmx_w8a8::wt_b_range(n_kt * (2u * hmx_w8a8::WT_TILE_BYTES));
                const uint8_t *a_ptr = act_base + size_t(kt) * hmx_w8a8::ACT_TILE_BYTES;
                const uint8_t *w_ptr = wt_pair + size_t(kt) * (2u * hmx_w8a8::WT_TILE_BYTES);
                __asm__ __volatile__(
                    "{\n"
                    "    activation.ub = mxmem(%0, %1):deep:cm\n"
                    "    weight.b = mxmem(%2, %3):deep\n"
                    "}\n"
                    :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
            }
        };

        for (uint32_t p = 0; p < n_pairs; ++p) {
            const uint32_t j = p * 2u;
            const uint8_t *wh_pair = w_hi_base + size_t(p) * n_k_tiles * (2u * hmx_w8a8::WT_TILE_BYTES);
            const uint8_t *wl_pair = w_lo_base + size_t(p) * n_k_tiles * (2u * hmx_w8a8::WT_TILE_BYTES);

            // Pass 1: X_hi * W_hi -> 3x8-bit exact 24-bit readout
            const uint8_t *bh0 = bias_hh_base + size_t(j + 0) * 3u * hmx_w8a8::BIAS_BANK_BYTES;
            const uint8_t *bh1 = bias_hh_base + size_t(j + 1) * 3u * hmx_w8a8::BIAS_BANK_BYTES;
            for (uint32_t rt = 0; rt < n_rt64; ++rt) {
                hmx_w8a8::load_bias_bank(bh0 + 0u * hmx_w8a8::BIAS_BANK_BYTES, 0);
                hmx_w8a8::load_bias_bank(bh0 + 1u * hmx_w8a8::BIAS_BANK_BYTES, 1);
                hmx_w8a8::load_bias_bank(bh1 + 0u * hmx_w8a8::BIAS_BANK_BYTES, 2);
                hmx_w8a8::load_bias_bank(bh1 + 1u * hmx_w8a8::BIAS_BANK_BYTES, 3);
                deep_mm_w8(x_hi_base + size_t(rt) * n_k_tiles * hmx_w8a8::ACT_TILE_BYTES, wh_pair);
                const size_t oidx = (size_t(rt) * n_panels_pad + j) * 3u;
                uint8_t *op2 = out_hh_base + (oidx + 0u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *op1 = out_hh_base + (oidx + 1u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *op0 = out_hh_base + (oidx + 2u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *os2 = out_hh_base + (oidx + 3u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *os1 = out_hh_base + (oidx + 4u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *os0 = out_hh_base + (oidx + 5u) * hmx_w8a8::ACT_TILE_BYTES;
                __asm__ __volatile__(
                    "cvt.ub = acc(%0)\n" "mxmem(%2, %4):cm = cvt\n"
                    "cvt.ub = acc(%1)\n" "mxmem(%3, %4):cm = cvt\n"
                    :: "r"(cvt_p_hi_ret), "r"(cvt_p_mid_ret), "r"(op2), "r"(op1), "r"(cm_rng) : "memory");
                hmx_w8a8::load_bias_bank(bh0 + 2u * hmx_w8a8::BIAS_BANK_BYTES, 0);
                __asm__ __volatile__(
                    "cvt.ub = acc(%0)\n" "mxmem(%1, %2):cm = cvt\n"
                    :: "r"(cvt_p_lo_clr), "r"(op0), "r"(cm_rng) : "memory");
                __asm__ __volatile__(
                    "cvt.ub = acc(%0)\n" "mxmem(%2, %4):cm = cvt\n"
                    "cvt.ub = acc(%1)\n" "mxmem(%3, %4):cm = cvt\n"
                    :: "r"(cvt_s_hi_ret), "r"(cvt_s_mid_ret), "r"(os2), "r"(os1), "r"(cm_rng) : "memory");
                hmx_w8a8::load_bias_bank(bh1 + 2u * hmx_w8a8::BIAS_BANK_BYTES, 2);
                __asm__ __volatile__(
                    "cvt.ub = acc(%0)\n" "mxmem(%1, %2):cm = cvt\n"
                    :: "r"(cvt_s_lo_clr), "r"(os0), "r"(cm_rng) : "memory");
            }

            // Pass 2: X_hi * W_lo -> 2x8-bit readout
            hmx_w8a8::load_bias_bank(bias_hl_base + (size_t(j + 0) * 2u + 0u) * hmx_w8a8::BIAS_BANK_BYTES, 0);
            hmx_w8a8::load_bias_bank(bias_hl_base + (size_t(j + 0) * 2u + 1u) * hmx_w8a8::BIAS_BANK_BYTES, 1);
            hmx_w8a8::load_bias_bank(bias_hl_base + (size_t(j + 1) * 2u + 0u) * hmx_w8a8::BIAS_BANK_BYTES, 2);
            hmx_w8a8::load_bias_bank(bias_hl_base + (size_t(j + 1) * 2u + 1u) * hmx_w8a8::BIAS_BANK_BYTES, 3);
            for (uint32_t rt = 0; rt < n_rt64; ++rt) {
                deep_mm_w8(x_hi_base + size_t(rt) * n_k_tiles * hmx_w8a8::ACT_TILE_BYTES, wl_pair);
                const size_t oidx = (size_t(rt) * n_panels_pad + j) * 2u;
                uint8_t *o0 = out_hl_base + (oidx + 0u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *o1 = out_hl_base + (oidx + 1u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *o2 = out_hl_base + (oidx + 2u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *o3 = out_hl_base + (oidx + 3u) * hmx_w8a8::ACT_TILE_BYTES;
                __asm__ __volatile__(
                    "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                    "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                    "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                    "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                    :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                       "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
            }

            // Pass 3: X_lo * W_hi -> 2x8-bit readout
            hmx_w8a8::load_bias_bank(bias_lh_base + (size_t(j + 0) * 2u + 0u) * hmx_w8a8::BIAS_BANK_BYTES, 0);
            hmx_w8a8::load_bias_bank(bias_lh_base + (size_t(j + 0) * 2u + 1u) * hmx_w8a8::BIAS_BANK_BYTES, 1);
            hmx_w8a8::load_bias_bank(bias_lh_base + (size_t(j + 1) * 2u + 0u) * hmx_w8a8::BIAS_BANK_BYTES, 2);
            hmx_w8a8::load_bias_bank(bias_lh_base + (size_t(j + 1) * 2u + 1u) * hmx_w8a8::BIAS_BANK_BYTES, 3);
            for (uint32_t rt = 0; rt < n_rt64; ++rt) {
                deep_mm_w8(x_lo_base + size_t(rt) * n_k_tiles * hmx_w8a8::ACT_TILE_BYTES, wh_pair);
                const size_t oidx = (size_t(rt) * n_panels_pad + j) * 2u;
                uint8_t *o0 = out_lh_base + (oidx + 0u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *o1 = out_lh_base + (oidx + 1u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *o2 = out_lh_base + (oidx + 2u) * hmx_w8a8::ACT_TILE_BYTES;
                uint8_t *o3 = out_lh_base + (oidx + 3u) * hmx_w8a8::ACT_TILE_BYTES;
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
        if (hvx_locked) qurt_hvx_unlock();
    }

    // Step 3: Parallel HVX epilogue reconstructing 24-bit hh + 16-bit hl + 16-bit lh -> s.logits[T x E] FP32.
    auto epi_fn = [&](unsigned part, unsigned parts) {
        const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
        const uint32_t total_tasks = n_rt64 * n_panels;
        const uint32_t t0 = total_tasks * part / parts, t1 = total_tasks * (part + 1u) / parts;
        for (uint32_t task = t0; task < t1; ++task) {
            const uint32_t rt = task / n_panels, lp = task % n_panels;
            const int64_t col0 = int64_t(lp) * 32;
            const HVX_Vector dw_hh = *reinterpret_cast<const HVX_Vector *>(dw_hh_vtcm + col0);
            const HVX_Vector dw_hl = *reinterpret_cast<const HVX_Vector *>(dw_hl_vtcm + col0);
            const HVX_Vector dw_lh = *reinterpret_cast<const HVX_Vector *>(dw_lh_vtcm + col0);
            const size_t o3 = (size_t(rt) * n_panels_pad + lp) * 3u;
            const size_t o2 = (size_t(rt) * n_panels_pad + lp) * 2u;
            const HVX_Vector *hh2 = reinterpret_cast<const HVX_Vector *>(out_hh_base + (o3 + 0u) * hmx_w8a8::ACT_TILE_BYTES);
            const HVX_Vector *hh1 = reinterpret_cast<const HVX_Vector *>(out_hh_base + (o3 + 1u) * hmx_w8a8::ACT_TILE_BYTES);
            const HVX_Vector *hh0 = reinterpret_cast<const HVX_Vector *>(out_hh_base + (o3 + 2u) * hmx_w8a8::ACT_TILE_BYTES);
            const HVX_Vector *hl1 = reinterpret_cast<const HVX_Vector *>(out_hl_base + (o2 + 0u) * hmx_w8a8::ACT_TILE_BYTES);
            const HVX_Vector *hl0 = reinterpret_cast<const HVX_Vector *>(out_hl_base + (o2 + 1u) * hmx_w8a8::ACT_TILE_BYTES);
            const HVX_Vector *lh1 = reinterpret_cast<const HVX_Vector *>(out_lh_base + (o2 + 0u) * hmx_w8a8::ACT_TILE_BYTES);
            const HVX_Vector *lh0 = reinterpret_cast<const HVX_Vector *>(out_lh_base + (o2 + 1u) * hmx_w8a8::ACT_TILE_BYTES);
            for (uint32_t rg = 0; rg < 16u; ++rg) {
                const int64_t r0 = int64_t(rt) * 64 + int64_t(rg) * 4;
                if (r0 >= T) break;
                // Reconstruct 24-bit signed hh
                const HVX_VectorPair hh_i16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(hh2[rg], sign_80), hh1[rg], -1);
                const HVX_VectorPair hh_h01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hh_i16));
                const HVX_VectorPair hh_h23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hh_i16));
                const HVX_VectorPair hh_u16 = Q6_Wuh_vunpack_Vub(hh0[rg]);
                const HVX_VectorPair hh_l01 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(hh_u16));
                const HVX_VectorPair hh_l23 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(hh_u16));
                const HVX_Vector dhh[4] = {
                    Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_lo_W(hh_h01), 8), Q6_V_lo_W(hh_l01)),
                    Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_hi_W(hh_h01), 8), Q6_V_hi_W(hh_l01)),
                    Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_lo_W(hh_h23), 8), Q6_V_lo_W(hh_l23)),
                    Q6_V_vor_VV(Q6_Vw_vasl_VwR(Q6_V_hi_W(hh_h23), 8), Q6_V_hi_W(hh_l23)),
                };
                // Reconstruct 16-bit signed hl & lh
                const HVX_VectorPair hl_i16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(hl1[rg], sign_80), hl0[rg], -1);
                const HVX_VectorPair hl_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(hl_i16));
                const HVX_VectorPair hl_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(hl_i16));
                const HVX_Vector dhl[4] = {Q6_V_lo_W(hl_01), Q6_V_hi_W(hl_01), Q6_V_lo_W(hl_23), Q6_V_hi_W(hl_23)};

                const HVX_VectorPair lh_i16 = Q6_W_vshuff_VVR(Q6_V_vxor_VV(lh1[rg], sign_80), lh0[rg], -1);
                const HVX_VectorPair lh_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(lh_i16));
                const HVX_VectorPair lh_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(lh_i16));
                const HVX_Vector dlh[4] = {Q6_V_lo_W(lh_01), Q6_V_hi_W(lh_01), Q6_V_lo_W(lh_23), Q6_V_hi_W(lh_23)};

                for (int r = 0; r < 4; ++r) {
                    if (r0 + r >= T) break;
                    const HVX_Vector sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dhh[r]), dw_hh),
                        Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dhl[r]), dw_hl),
                            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dlh[r]), dw_lh)));
                    const HVX_Vector out_v = Q6_Vsf_equals_Vqf32(
                        Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vqf32(sum_qf), f32_bits(sx_vtcm[r0 + r])));
                    *reinterpret_cast<HVX_UVector *>(logits_out + (r0 + r) * E + col0) = out_v;
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(epi_fn) *>(o))(p, ps); }, &epi_fn);
    return true;
}

inline bool moe_rows_router_vtcm_hmx(const float *router, int64_t T, int64_t H, int64_t E, unsigned char *vtcm,
                                     const float *shared_gate) {
    if (moe_rows_router_vtcm_hmx_range(router, 0, T, H, E, vtcm, shared_gate)) return true;
    if (T <= 512) return false;
    const int64_t chunk = (T > 1024) ? 1024 : 512;
    for (int64_t t0 = 0; t0 < T; t0 += chunk) {
        const int64_t cur = (t0 + chunk <= T) ? chunk : (T - t0);
        if (!moe_rows_router_vtcm_hmx_range(router, t0, cur, H, E, vtcm, shared_gate)) return false;
    }
    return true;
}
#endif

// VTCM-resident exact IEEE FP32 HVX router: stages entire s.x (HVX L2-coherent copy, padded stride H+32
// to eliminate VTCM bank conflicts, fusing shared_gate dot) and router (UDMA) into 8 MB VTCM ONCE,
// then runs 4-expert x 4-token qf32 (23-bit IEEE mantissa) staggered VTCM-to-VTCM dot products ->
// 1.79x faster than 2x4 (901 us vs 1616 us on 35B T=256,H=2048,E=256), bit-exact FP32 zero precision loss.
inline bool moe_rows_router_vtcm_fp32(const float *router, int64_t T, int64_t H, int64_t E, unsigned char *vtcm,
                                      const float *shared_gate = nullptr) {
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (moe_rows_router_vtcm_hmx(router, T, H, E, vtcm, shared_gate)) return true;
#endif
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const int64_t x_stride = H + 32;  // odd multiple of 128B -> zero VTCM bank conflict across tokens/threads.
    const int64_t w_stride = H + 32;  // pad w_vtcm too (via fast 1D row UDMAs) -> eliminates 4-way w0..w3 bank conflict.
    const uint64_t x_bytes = (uint64_t(T) * uint64_t(x_stride) * 4u + 2047u) & ~uint64_t(2047u);
    const uint64_t w_bytes = (uint64_t(E) * uint64_t(w_stride) * 4u + 2047u) & ~uint64_t(2047u);
    if (x_bytes + w_bytes > hmx_vtcm_bytes) return false;
    moe_rows_scratch &s = g_moe_rows;
    float *const x_vtcm = reinterpret_cast<float *>(vtcm);
    float *const w_vtcm = reinterpret_cast<float *>(vtcm + x_bytes);
    const int64_t n_vec = H / 32;

    // Step 1: Start router 1D padded UDMAs FIRST, then overlap HVX x->x_vtcm + shared_gate + x_hf (with l2fetch) behind UDMA.
    const float *const x_base = s.x_in();
    uint16_t *const x_hf = reinterpret_cast<uint16_t *>(s.x_codes);
    const bool build_hf = (H % 64 == 0) && (x_hf != nullptr);
    auto stage_fn = [&](unsigned part, unsigned parts) {
        const int64_t e0 = E * part / parts, e1 = E * (part + 1) / parts;
        udma_ring &ring = g_udma_rings[part];
        udma_descriptor *pend[16] = {};
        int64_t pushed = 0;
        const unsigned row_bytes = unsigned(H * 4);
        // Kick off first 16 router row UDMAs immediately so DDR streaming overlaps with HVX x staging.
        int64_t e_cur = e0;
        for (; e_cur < e1 && pushed < 16; ++e_cur, ++pushed)
            pend[pushed & 15] = udma_push(ring, router + e_cur * H, w_vtcm + e_cur * w_stride, row_bytes);

        const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
        const HVX_UVector *sg = shared_gate ? reinterpret_cast<const HVX_UVector *>(shared_gate) : nullptr;
        const uint64_t x_fcfg = (uint64_t(row_bytes) << 32) | (uint64_t(row_bytes) << 16) | 1u;
        if (t0 < t1 && row_bytes <= 0xffff) Q6_l2fetch_AP(const_cast<float *>(x_base + t0 * H), x_fcfg);
        if (t0 + 1 < t1 && row_bytes <= 0xffff) Q6_l2fetch_AP(const_cast<float *>(x_base + (t0 + 1) * H), x_fcfg);
        const int n_vec_i = int(n_vec);
        for (int64_t t = t0; t < t1; ++t) {
            if (t + 2 < t1 && row_bytes <= 0xffff) Q6_l2fetch_AP(const_cast<float *>(x_base + (t + 2) * H), x_fcfg);
            // Drip-feed remaining router row UDMAs while processing x rows
            if (e_cur < e1) {
                udma_wait(pend[pushed & 15]);
                pend[pushed & 15] = udma_push(ring, router + e_cur * H, w_vtcm + e_cur * w_stride, row_bytes);
                ++e_cur;
                ++pushed;
            }
            const HVX_UVector *__restrict src = reinterpret_cast<const HVX_UVector *>(x_base + t * H);
            HVX_Vector *__restrict dst = reinterpret_cast<HVX_Vector *>(x_vtcm + t * x_stride);
            HVX_Vector *__restrict hf_dst = build_hf ? reinterpret_cast<HVX_Vector *>(x_hf + t * H) : nullptr;
            if (sg) {
                HVX_Vector g0 = Q6_V_vzero(), g1 = Q6_V_vzero();
                for (int i = 0; i < n_vec_i; i += 2) {
                    const HVX_Vector v0 = src[i + 0];
                    const HVX_Vector v1 = src[i + 1];
                    dst[i + 0] = v0;
                    dst[i + 1] = v1;
                    g0 = Q6_Vqf32_vadd_Vqf32Vqf32(g0, Q6_Vqf32_vmpy_VsfVsf(sg[i + 0], v0));
                    g1 = Q6_Vqf32_vadd_Vqf32Vqf32(g1, Q6_Vqf32_vmpy_VsfVsf(sg[i + 1], v1));
                    if (hf_dst) hf_dst[i >> 1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
                }
                s.shared_weight[t] = 1.0f / (1.0f + hexagon_libm_expf(-hvx_sum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(g0, g1)))));
            } else {
                for (int i = 0; i < n_vec_i; i += 2) {
                    const HVX_Vector v0 = src[i + 0];
                    const HVX_Vector v1 = src[i + 1];
                    dst[i + 0] = v0;
                    dst[i + 1] = v1;
                    if (hf_dst) hf_dst[i >> 1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
                }
                s.shared_weight[t] = 1.0f;
            }
        }
        for (; e_cur < e1; ++e_cur, ++pushed) {
            if (pushed >= 16) udma_wait(pend[pushed & 15]);
            pend[pushed & 15] = udma_push(ring, router + e_cur * H, w_vtcm + e_cur * w_stride, row_bytes);
        }
        if (pushed > 0) udma_wait(pend[(pushed - 1) & 15]);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(stage_fn) *>(o))(p, ps); }, &stage_fn);
    if (build_hf) s.x_hf_ready = true;

    // Step 2: 100% VTCM-to-VTCM exact FP32 (qf32 23-bit mantissa) 4-expert x 4-token staggered dot products.
    // Uses 32-bit int loop + __restrict pointers so Clang emits zero-overhead hardware loop0 (16 pkt/iter, zero spills).
    auto gemm_fn = [&](unsigned part, unsigned parts) {
        const int64_t e0 = E * part / parts, e1 = E * (part + 1) / parts;
        const int t_blocks = int(T / 4);
        const int t_stagger = t_blocks > 0 ? int((int64_t(t_blocks) * part) / parts) : 0;
        const int n_vec_i = int(n_vec);
        auto extract_f32 = [](HVX_Vector v, int lane) __attribute__((always_inline)) -> float {
            int32_t bits = Q6_R_vextract_VR(v, lane * 4);
            float out;
            memcpy(&out, &bits, 4);
            return out;
        };
        auto store4 = [&](HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, float *__restrict dst) __attribute__((always_inline)) {
            HVX_Vector rr[4] = {Q6_Vsf_equals_Vqf32(v0), Q6_Vsf_equals_Vqf32(v1),
                                Q6_Vsf_equals_Vqf32(v2), Q6_Vsf_equals_Vqf32(v3)};
            const HVX_Vector sum = hvx_sum_rows_sf<4>(rr);
            dst[0] = extract_f32(sum, gdn_row_lane<4>(0));
            dst[1] = extract_f32(sum, gdn_row_lane<4>(1));
            dst[2] = extract_f32(sum, gdn_row_lane<4>(2));
            dst[3] = extract_f32(sum, gdn_row_lane<4>(3));
        };
        int64_t e = e0;
        for (; e + 3 < e1; e += 4) {
            const HVX_Vector *__restrict w0_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 0) * w_stride);
            const HVX_Vector *__restrict w1_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 1) * w_stride);
            const HVX_Vector *__restrict w2_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 2) * w_stride);
            const HVX_Vector *__restrict w3_base = reinterpret_cast<const HVX_Vector *>(w_vtcm + (e + 3) * w_stride);
            for (int tb_i = 0; tb_i < t_blocks; ++tb_i) {
                int tb = tb_i + t_stagger;
                if (tb >= t_blocks) tb -= t_blocks;
                const int64_t t = int64_t(tb) * 4;
                const HVX_Vector *__restrict w0 = w0_base;
                const HVX_Vector *__restrict w1 = w1_base;
                const HVX_Vector *__restrict w2 = w2_base;
                const HVX_Vector *__restrict w3 = w3_base;
                const HVX_Vector *__restrict x0 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 0) * x_stride);
                const HVX_Vector *__restrict x1 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 1) * x_stride);
                const HVX_Vector *__restrict x2 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 2) * x_stride);
                const HVX_Vector *__restrict x3 = reinterpret_cast<const HVX_Vector *>(x_vtcm + (t + 3) * x_stride);
                HVX_Vector vw0 = *w0++, vw1 = *w1++, vw2 = *w2++, vw3 = *w3++;
                HVX_Vector vx0 = *x0++, vx1 = *x1++, vx2 = *x2++, vx3 = *x3++;
                HVX_Vector a00 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw0), a01 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw1);
                HVX_Vector a02 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw2), a03 = Q6_Vqf32_vmpy_VsfVsf(vx0, vw3);
                HVX_Vector a10 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw0), a11 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw1);
                HVX_Vector a12 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw2), a13 = Q6_Vqf32_vmpy_VsfVsf(vx1, vw3);
                HVX_Vector a20 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw0), a21 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw1);
                HVX_Vector a22 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw2), a23 = Q6_Vqf32_vmpy_VsfVsf(vx2, vw3);
                HVX_Vector a30 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw0), a31 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw1);
                HVX_Vector a32 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw2), a33 = Q6_Vqf32_vmpy_VsfVsf(vx3, vw3);
                for (int i = 1; i < n_vec_i; ++i) {
                    vw0 = *w0++; vw1 = *w1++; vw2 = *w2++; vw3 = *w3++;
                    vx0 = *x0++; vx1 = *x1++; vx2 = *x2++; vx3 = *x3++;
                    a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(vx0, vw0));
                    a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(vx0, vw1));
                    a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(vx0, vw2));
                    a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(vx0, vw3));
                    a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(vx1, vw0));
                    a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(vx1, vw1));
                    a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(vx1, vw2));
                    a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(vx1, vw3));
                    a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(vx2, vw0));
                    a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(vx2, vw1));
                    a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(vx2, vw2));
                    a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(vx2, vw3));
                    a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(vx3, vw0));
                    a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(vx3, vw1));
                    a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(vx3, vw2));
                    a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(vx3, vw3));
                }
                store4(a00, a01, a02, a03, s.logits + (t + 0) * E + e);
                store4(a10, a11, a12, a13, s.logits + (t + 1) * E + e);
                store4(a20, a21, a22, a23, s.logits + (t + 2) * E + e);
                store4(a30, a31, a32, a33, s.logits + (t + 3) * E + e);
            }
            for (int64_t t = int64_t(t_blocks) * 4; t < T; ++t) {
                const HVX_Vector *x0 = reinterpret_cast<const HVX_Vector *>(x_vtcm + t * x_stride);
                HVX_Vector vx = x0[0];
                HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(vx, w0_base[0]), a1 = Q6_Vqf32_vmpy_VsfVsf(vx, w1_base[0]);
                HVX_Vector a2 = Q6_Vqf32_vmpy_VsfVsf(vx, w2_base[0]), a3 = Q6_Vqf32_vmpy_VsfVsf(vx, w3_base[0]);
                for (int i = 1; i < n_vec_i; ++i) {
                    vx = x0[i];
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx, w0_base[i]));
                    a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx, w1_base[i]));
                    a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx, w2_base[i]));
                    a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx, w3_base[i]));
                }
                s.logits[t * E + e + 0] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(a0));
                s.logits[t * E + e + 1] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(a1));
                s.logits[t * E + e + 2] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(a2));
                s.logits[t * E + e + 3] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(a3));
            }
        }
        for (; e < e1; ++e) {
            const HVX_Vector *w0 = reinterpret_cast<const HVX_Vector *>(w_vtcm + e * w_stride);
            for (int64_t t = 0; t < T; ++t) {
                const HVX_Vector *x0 = reinterpret_cast<const HVX_Vector *>(x_vtcm + t * x_stride);
                HVX_Vector a0 = Q6_Vqf32_vmpy_VsfVsf(x0[0], w0[0]);
                for (int64_t i = 1; i < n_vec; ++i)
                    a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(x0[i], w0[i]));
                s.logits[t * E + e] = hvx_sum_sf(Q6_Vsf_equals_Vqf32(a0));
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(gemm_fn) *>(o))(p, ps); }, &gemm_fn);
    return true;
#else
    (void)router; (void)T; (void)H; (void)E; (void)vtcm; (void)shared_gate;
    return false;
#endif
}

// Router logits of every row: each part owns a disjoint slice of experts [e0, e1) and streams its
// experts in 2-row chunks through VTCM ONCE for all T tokens (2 experts x 4 tokens FP32 HVX register
// blocking -> 8 accumulators = zero vector spills, 100% exact IEEE FP32 precision, 1x router DMA).
struct moe_rows_router_job {
    const float *w;
    int64_t rows, h, experts;
    unsigned char *vtcm;
};
inline void moe_rows_router_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_rows_router_job *>(opaque);
    moe_rows_scratch &s = g_moe_rows;
    const int64_t e0 = job.experts * part / parts, e1 = job.experts * (part + 1) / parts;
    if (e0 >= e1) return;
    const int64_t n_vec = job.h / 32;
    const int64_t row_bytes = job.h * 4;
    const int64_t chunk_e = 2;
    const unsigned chunk_bytes = unsigned(chunk_e * row_bytes);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    const int64_t my_e = e1 - e0;
    const int64_t chunks = (my_e + chunk_e - 1) / chunk_e;
    auto cnt_of = [&](int64_t c) -> int64_t {
        const int64_t rem = my_e - c * chunk_e;
        return rem < chunk_e ? rem : chunk_e;
    };
    const int n_buf = (q8_0_slot_bytes / chunk_bytes) >= 3 ? 3 : 2;
    udma_descriptor *pending[3] = {};
    for (int i = 0; i < n_buf && i < chunks; ++i)
        pending[i] = udma_push(ring, job.w + (e0 + i * chunk_e) * job.h, slots + i * chunk_bytes,
                               unsigned(cnt_of(i) * row_bytes));
    for (int64_t c = 0; c < chunks; ++c) {
        const int b = int(c % n_buf);
        udma_wait(pending[b]);
        const int64_t cnt = cnt_of(c);
        const int64_t eb = e0 + c * chunk_e;
        const HVX_Vector *w0 = reinterpret_cast<const HVX_Vector *>(slots + b * chunk_bytes + 0 * row_bytes);
        const HVX_Vector *w1 = reinterpret_cast<const HVX_Vector *>(slots + b * chunk_bytes + (cnt > 1 ? 1 : 0) * row_bytes);
        const float *const x_base = s.x_in();
        int64_t t = 0;
        for (; t + 3 < job.rows; t += 4) {
            const HVX_UVector *x0 = reinterpret_cast<const HVX_UVector *>(x_base + (t + 0) * job.h);
            const HVX_UVector *x1 = reinterpret_cast<const HVX_UVector *>(x_base + (t + 1) * job.h);
            const HVX_UVector *x2 = reinterpret_cast<const HVX_UVector *>(x_base + (t + 2) * job.h);
            const HVX_UVector *x3 = reinterpret_cast<const HVX_UVector *>(x_base + (t + 3) * job.h);
            HVX_Vector a00 = Q6_V_vzero(), a01 = Q6_V_vzero();
            HVX_Vector a10 = Q6_V_vzero(), a11 = Q6_V_vzero();
            HVX_Vector a20 = Q6_V_vzero(), a21 = Q6_V_vzero();
            HVX_Vector a30 = Q6_V_vzero(), a31 = Q6_V_vzero();
            for (int64_t i = 0; i < n_vec; ++i) {
                const HVX_Vector vw0 = w0[i], vw1 = w1[i];
                const HVX_Vector vx0 = x0[i], vx1 = x1[i], vx2 = x2[i], vx3 = x3[i];
                a00 = Q6_Vsf_vadd_VsfVsf(a00, Q6_Vsf_vmpy_VsfVsf(vx0, vw0));
                a01 = Q6_Vsf_vadd_VsfVsf(a01, Q6_Vsf_vmpy_VsfVsf(vx0, vw1));
                a10 = Q6_Vsf_vadd_VsfVsf(a10, Q6_Vsf_vmpy_VsfVsf(vx1, vw0));
                a11 = Q6_Vsf_vadd_VsfVsf(a11, Q6_Vsf_vmpy_VsfVsf(vx1, vw1));
                a20 = Q6_Vsf_vadd_VsfVsf(a20, Q6_Vsf_vmpy_VsfVsf(vx2, vw0));
                a21 = Q6_Vsf_vadd_VsfVsf(a21, Q6_Vsf_vmpy_VsfVsf(vx2, vw1));
                a30 = Q6_Vsf_vadd_VsfVsf(a30, Q6_Vsf_vmpy_VsfVsf(vx3, vw0));
                a31 = Q6_Vsf_vadd_VsfVsf(a31, Q6_Vsf_vmpy_VsfVsf(vx3, vw1));
            }
            float *l0 = s.logits + (t + 0) * job.experts + eb;
            float *l1 = s.logits + (t + 1) * job.experts + eb;
            float *l2 = s.logits + (t + 2) * job.experts + eb;
            float *l3 = s.logits + (t + 3) * job.experts + eb;
            l0[0] = hvx_sum_sf(a00); l1[0] = hvx_sum_sf(a10); l2[0] = hvx_sum_sf(a20); l3[0] = hvx_sum_sf(a30);
            if (cnt > 1) { l0[1] = hvx_sum_sf(a01); l1[1] = hvx_sum_sf(a11); l2[1] = hvx_sum_sf(a21); l3[1] = hvx_sum_sf(a31); }
        }
        for (; t < job.rows; ++t) {
            const HVX_UVector *x0 = reinterpret_cast<const HVX_UVector *>(x_base + t * job.h);
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
            for (int64_t i = 0; i < n_vec; ++i) {
                const HVX_Vector vx = x0[i];
                a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(vx, w0[i]));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(vx, w1[i]));
            }
            float *l0 = s.logits + t * job.experts + eb;
            l0[0] = hvx_sum_sf(a0);
            if (cnt > 1) l0[1] = hvx_sum_sf(a1);
        }
        if (c + n_buf < chunks)
            pending[b] = udma_push(ring, job.w + (e0 + (c + n_buf) * chunk_e) * job.h, slots + b * chunk_bytes,
                                   unsigned(cnt_of(c + n_buf) * row_bytes));
    }
}


template <kq_encoding Fg, kq_encoding Fd, bool I8> struct moe_rows_job {
    const moe_rows_task *tasks;
    const int64_t *bounds;  // part p takes tasks [bounds[p], bounds[p + 1])
    int64_t h, f, k;
    unsigned char *vtcm;
    bool down;
    float *const *out_rows;
};

// Panels of this part: each DMA'd whole into the part's VTCM slot (up to three in flight). A gate panel's
// values wait in the part's gate_tmp for the up panel that follows it, which writes silu(gate) * up; a down
// panel adds weight * value into the rows' outputs (the part owns those 32 columns of every row).
template <kq_encoding Fg, kq_encoding Fd, bool I8> inline void moe_rows_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_rows_job<Fg, Fd, I8> *>(opaque);
    moe_rows_scratch &s = g_moe_rows;
    const int64_t first = job.bounds[part], last = job.bounds[part + 1];
    if (first >= last) return;
    const int64_t units = job.down ? job.f / kq_unit_k<Fd>() : job.h / kq_unit_k<Fg>();
    const unsigned panel_bytes = unsigned(units * (job.down ? kq_format<Fd>::unit_bytes : kq_format<Fg>::unit_bytes));
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    int in_flight = int(q8_0_slot_bytes / panel_bytes);
    if (in_flight > 8) in_flight = 8;
    if (in_flight < 1) __builtin_trap();
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[8] = {};
    for (int i = 0; i < in_flight && first + i < last; ++i)
        pending[i] = udma_push(ring, job.tasks[first + i].w, slots + i * panel_bytes, panel_bytes);
    float *const gate_tmp = s.gate_tmp + int64_t(part) * s.rows * 32;
#if defined(FTT_HEXAGON_Q4K_VRMPY)
    constexpr bool use_q4k_i8_g = (Fg == kq_encoding::q4_k);
    constexpr bool use_q4k_i8_d = (Fd == kq_encoding::q4_k);
#else
    constexpr bool use_q4k_i8_g = (I8 && Fg == kq_encoding::q4_k);
    constexpr bool use_q4k_i8_d = (I8 && Fd == kq_encoding::q4_k);
#endif
    for (int64_t t = first; t < last; ++t) {
        const int b = int((t - first) % in_flight);
        udma_wait(pending[b]);
        const moe_rows_task &task = job.tasks[t];
        const unsigned char *panel = slots + b * panel_bytes;
        const int32_t *slot = s.expert_slots + s.expert_start[task.expert];
        const int64_t n = s.expert_start[task.expert + 1] - s.expert_start[task.expert];
        // Gate and up panels alternate (gate first) in a gate/up list.
        const bool is_up = !job.down && (t - first) % 2 == 1;
        int64_t i = 0;
        if (job.down) {
            if constexpr (use_q4k_i8_d) {
                for (; i + 3 < n; i += 4) {
                    const int64_t sl0 = slot[i], sl1 = slot[i + 1], sl2 = slot[i + 2], sl3 = slot[i + 3];
                    const kq_matvec_job8 j0{reinterpret_cast<const uint32_t *>(s.act_codes + sl0 * job.f), s.act_scales + sl0 * (job.f / 32), s.act_sums + sl0 * (job.f / 32)};
                    const kq_matvec_job8 j1{reinterpret_cast<const uint32_t *>(s.act_codes + sl1 * job.f), s.act_scales + sl1 * (job.f / 32), s.act_sums + sl1 * (job.f / 32)};
                    const kq_matvec_job8 j2{reinterpret_cast<const uint32_t *>(s.act_codes + sl2 * job.f), s.act_scales + sl2 * (job.f / 32), s.act_sums + sl2 * (job.f / 32)};
                    const kq_matvec_job8 j3{reinterpret_cast<const uint32_t *>(s.act_codes + sl3 * job.f), s.act_scales + sl3 * (job.f / 32), s.act_sums + sl3 * (job.f / 32)};
                    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                    for (int64_t u = 0; u < units; ++u)
                        kq_unit_dot_q4k_i8_4x<true>(j0, j1, j2, j3, panel + u * kq_format<Fd>::unit_bytes, u, a0, a1, a2, a3);
                    const HVX_Vector av[4] = {a0, a1, a2, a3};
                    const int64_t sls[4] = {sl0, sl1, sl2, sl3};
                    for (int q = 0; q < 4; ++q) {
                        const int64_t row = sls[q] / job.k;
                        HVX_UVector *o = reinterpret_cast<HVX_UVector *>(job.out_rows[row] + int64_t(task.panel) * 32);
                        *o = Q6_Vsf_vadd_VsfVsf(*o, Q6_Vsf_vmpy_VsfVsf(hvx_splat_sf(s.slot_weight[sls[q]]), av[q]));
                    }
                }
            }
            for (; i < n; ++i) {
                const int64_t sl = slot[i], row = sl / job.k;
                HVX_Vector acc = Q6_V_vzero();
                const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(s.act_codes + sl * job.f),
                                       s.act_scales + sl * (job.f / 32), s.act_sums + sl * (job.f / 32), nullptr, nullptr,
                                       s.act_bias16 + sl * (job.f / 16)};
                for (int64_t u = 0; u < units; ++u)
                    acc = moe_dot<Fd, I8>(mj, panel + u * kq_format<Fd>::unit_bytes, u, acc);
                HVX_UVector *o = reinterpret_cast<HVX_UVector *>(job.out_rows[row] + int64_t(task.panel) * 32);
                *o = Q6_Vsf_vadd_VsfVsf(*o, Q6_Vsf_vmpy_VsfVsf(hvx_splat_sf(s.slot_weight[sl]), acc));
            }
        } else {
            if constexpr (use_q4k_i8_g) {
                for (; i + 3 < n; i += 4) {
                    const int64_t sl0 = slot[i], sl1 = slot[i + 1], sl2 = slot[i + 2], sl3 = slot[i + 3];
                    const int64_t r0 = sl0 / job.k, r1 = sl1 / job.k, r2 = sl2 / job.k, r3 = sl3 / job.k;
                    const kq_matvec_job8 j0{reinterpret_cast<const uint32_t *>(s.x_codes + r0 * job.h), s.x_scales + r0 * (job.h / 32), s.x_sums + r0 * (job.h / 32)};
                    const kq_matvec_job8 j1{reinterpret_cast<const uint32_t *>(s.x_codes + r1 * job.h), s.x_scales + r1 * (job.h / 32), s.x_sums + r1 * (job.h / 32)};
                    const kq_matvec_job8 j2{reinterpret_cast<const uint32_t *>(s.x_codes + r2 * job.h), s.x_scales + r2 * (job.h / 32), s.x_sums + r2 * (job.h / 32)};
                    const kq_matvec_job8 j3{reinterpret_cast<const uint32_t *>(s.x_codes + r3 * job.h), s.x_scales + r3 * (job.h / 32), s.x_sums + r3 * (job.h / 32)};
                    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                    for (int64_t u = 0; u < units; ++u)
                        kq_unit_dot_q4k_i8_4x<true>(j0, j1, j2, j3, panel + u * kq_format<Fg>::unit_bytes, u, a0, a1, a2, a3);
                    if (!is_up) {
                        reinterpret_cast<HVX_Vector *>(gate_tmp)[i + 0] = a0;
                        reinterpret_cast<HVX_Vector *>(gate_tmp)[i + 1] = a1;
                        reinterpret_cast<HVX_Vector *>(gate_tmp)[i + 2] = a2;
                        reinterpret_cast<HVX_Vector *>(gate_tmp)[i + 3] = a3;
                    } else {
                        HVX_Vector g[4] = {
                            reinterpret_cast<const HVX_Vector *>(gate_tmp)[i + 0],
                            reinterpret_cast<const HVX_Vector *>(gate_tmp)[i + 1],
                            reinterpret_cast<const HVX_Vector *>(gate_tmp)[i + 2],
                            reinterpret_cast<const HVX_Vector *>(gate_tmp)[i + 3],
                        }, v[4];
                        hvx_sigmoid_gate_n(v, g, g);
                        *reinterpret_cast<HVX_Vector *>(s.act + sl0 * job.f + int64_t(task.panel) * 32) = Q6_Vsf_vmpy_VsfVsf(v[0], a0);
                        *reinterpret_cast<HVX_Vector *>(s.act + sl1 * job.f + int64_t(task.panel) * 32) = Q6_Vsf_vmpy_VsfVsf(v[1], a1);
                        *reinterpret_cast<HVX_Vector *>(s.act + sl2 * job.f + int64_t(task.panel) * 32) = Q6_Vsf_vmpy_VsfVsf(v[2], a2);
                        *reinterpret_cast<HVX_Vector *>(s.act + sl3 * job.f + int64_t(task.panel) * 32) = Q6_Vsf_vmpy_VsfVsf(v[3], a3);
                    }
                }
            }
            for (; i < n; ++i) {
                const int64_t sl = slot[i], row = sl / job.k;
                HVX_Vector acc = Q6_V_vzero();
                const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(s.x_codes + row * job.h),
                                       s.x_scales + row * (job.h / 32), s.x_sums + row * (job.h / 32), nullptr, nullptr,
                                       s.x_bias16 + row * (job.h / 16)};
                for (int64_t u = 0; u < units; ++u)
                    acc = moe_dot<Fg, I8>(mj, panel + u * kq_format<Fg>::unit_bytes, u, acc);
                if (!is_up) {
                    reinterpret_cast<HVX_Vector *>(gate_tmp)[i] = acc;
                } else {
                    HVX_Vector g[1] = {reinterpret_cast<const HVX_Vector *>(gate_tmp)[i]}, v[1];
                    hvx_sigmoid_gate_n(v, g, g);  // g * sigmoid(g)
                    *reinterpret_cast<HVX_Vector *>(s.act + sl * job.f + int64_t(task.panel) * 32) = Q6_Vsf_vmpy_VsfVsf(v[0], acc);
                }
            }
        }
        if (t + in_flight < last)
            pending[b] = udma_push(ring, job.tasks[t + in_flight].w, slots + b * panel_bytes, panel_bytes);
    }
}

// Selection of one row's experts from its logits: routed_experts_token's softmax, top-k and renormalization.
// Uses bit-exact register-only HVX top-K for E == 256 (and general E % 32 == 0, E <= 512) -> 5-10x faster, 0-bit diff.
inline void moe_select(const float *logits, int64_t E, int K, bool normalize, int *ids, float *weights,
                       bool scoring_sigmoid, const float *router_bias, float routed_scale) {
    if (scoring_sigmoid) {
        if ((E & 31) == 0 && E > 0 && E <= 512) {
            alignas(128) static constexpr int32_t k_lanes[32] = {
                0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
            };
            const HVX_Vector base_idx = *reinterpret_cast<const HVX_Vector *>(k_lanes);
            const HVX_Vector step32 = Q6_V_vsplat_R(32);
            const HVX_Vector neg_inf = Q6_V_vsplat_R(static_cast<int32_t>(0xff800000u));
            const HVX_Vector big_idx = Q6_V_vsplat_R(0x7fffffff);
            const HVX_UVector *__restrict src = reinterpret_cast<const HVX_UVector *>(logits);
            const HVX_UVector *__restrict bsrc = router_bias ? reinterpret_cast<const HVX_UVector *>(router_bias) : nullptr;
            alignas(128) float probs[moe_max_experts];
            if (E == 128) {
                HVX_Vector pv[4] = {src[0], src[1], src[2], src[3]};
                hvx_sigmoid_n(pv);
                for (int g = 0; g < 4; ++g) *reinterpret_cast<HVX_Vector *>(probs + 32 * g) = pv[g];
                HVX_Vector v0 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv[0], bsrc[0]) : pv[0];
                HVX_Vector v1 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv[1], bsrc[1]) : pv[1];
                HVX_Vector v2 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv[2], bsrc[2]) : pv[2];
                HVX_Vector v3 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv[3], bsrc[3]) : pv[3];
                const HVX_Vector i0 = base_idx;
                const HVX_Vector i1 = Q6_Vw_vadd_VwVw(i0, step32);
                const HVX_Vector i2 = Q6_Vw_vadd_VwVw(i1, step32);
                const HVX_Vector i3 = Q6_Vw_vadd_VwVw(i2, step32);
                for (int k = 0; k < K; ++k) {
                    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3));
                    for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
                    auto pick = [&](HVX_Vector vv, HVX_Vector ii) __attribute__((always_inline)) {
                        return Q6_V_vmux_QVV(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(mx, vv)), ii, big_idx);
                    };
                    HVX_Vector bi = Q6_Vw_vmin_VwVw(
                        Q6_Vw_vmin_VwVw(pick(v0, i0), pick(v1, i1)),
                        Q6_Vw_vmin_VwVw(pick(v2, i2), pick(v3, i3)));
                    for (int sh = 64; sh >= 4; sh >>= 1) bi = Q6_Vw_vmin_VwVw(bi, Q6_V_vror_VR(bi, sh));
                    const int best = Q6_R_vextract_VR(bi, 0);
                    ids[k] = best;
                    const HVX_Vector bv = Q6_V_vsplat_R(best);
                    v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i0, bv), neg_inf, v0);
                    v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i1, bv), neg_inf, v1);
                    v2 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i2, bv), neg_inf, v2);
                    v3 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i3, bv), neg_inf, v3);
                }
            } else if (E == 160) {
                HVX_Vector pv0[4] = {src[0], src[1], src[2], src[3]};
                HVX_Vector pv1[1] = {src[4]};
                hvx_sigmoid_n(pv0);
                hvx_sigmoid_n(pv1);
                for (int g = 0; g < 4; ++g) *reinterpret_cast<HVX_Vector *>(probs + 32 * g) = pv0[g];
                *reinterpret_cast<HVX_Vector *>(probs + 128) = pv1[0];
                HVX_Vector v0 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv0[0], bsrc[0]) : pv0[0];
                HVX_Vector v1 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv0[1], bsrc[1]) : pv0[1];
                HVX_Vector v2 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv0[2], bsrc[2]) : pv0[2];
                HVX_Vector v3 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv0[3], bsrc[3]) : pv0[3];
                HVX_Vector v4 = bsrc ? Q6_Vsf_vadd_VsfVsf(pv1[0], bsrc[4]) : pv1[0];
                const HVX_Vector i0 = base_idx;
                const HVX_Vector i1 = Q6_Vw_vadd_VwVw(i0, step32);
                const HVX_Vector i2 = Q6_Vw_vadd_VwVw(i1, step32);
                const HVX_Vector i3 = Q6_Vw_vadd_VwVw(i2, step32);
                const HVX_Vector i4 = Q6_Vw_vadd_VwVw(i3, step32);
                for (int k = 0; k < K; ++k) {
                    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(
                        Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)), v4);
                    for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
                    auto pick = [&](HVX_Vector vv, HVX_Vector ii) __attribute__((always_inline)) {
                        return Q6_V_vmux_QVV(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(mx, vv)), ii, big_idx);
                    };
                    HVX_Vector bi = Q6_Vw_vmin_VwVw(
                        Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(pick(v0, i0), pick(v1, i1)),
                                        Q6_Vw_vmin_VwVw(pick(v2, i2), pick(v3, i3))),
                        pick(v4, i4));
                    for (int sh = 64; sh >= 4; sh >>= 1) bi = Q6_Vw_vmin_VwVw(bi, Q6_V_vror_VR(bi, sh));
                    const int best = Q6_R_vextract_VR(bi, 0);
                    ids[k] = best;
                    const HVX_Vector bv = Q6_V_vsplat_R(best);
                    v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i0, bv), neg_inf, v0);
                    v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i1, bv), neg_inf, v1);
                    v2 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i2, bv), neg_inf, v2);
                    v3 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i3, bv), neg_inf, v3);
                    v4 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i4, bv), neg_inf, v4);
                }
            } else {
                const int nv = int(E >> 5);
                HVX_Vector v[16];
                int g = 0;
                for (; g + 4 <= nv; g += 4) {
                    HVX_Vector pv[4] = {src[g], src[g + 1], src[g + 2], src[g + 3]};
                    hvx_sigmoid_n(pv);
                    for (int j = 0; j < 4; ++j) {
                        *reinterpret_cast<HVX_Vector *>(probs + 32 * (g + j)) = pv[j];
                        v[g + j] = bsrc ? Q6_Vsf_vadd_VsfVsf(pv[j], bsrc[g + j]) : pv[j];
                    }
                }
                for (; g < nv; ++g) {
                    HVX_Vector pv[1] = {src[g]};
                    hvx_sigmoid_n(pv);
                    *reinterpret_cast<HVX_Vector *>(probs + 32 * g) = pv[0];
                    v[g] = bsrc ? Q6_Vsf_vadd_VsfVsf(pv[0], bsrc[g]) : pv[0];
                }
                for (int k = 0; k < K; ++k) {
                    HVX_Vector mx = v[0];
                    for (int i = 1; i < nv; ++i) mx = Q6_Vsf_vmax_VsfVsf(mx, v[i]);
                    for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
                    HVX_Vector best_i = big_idx, cur_idx = base_idx;
                    for (int i = 0; i < nv; ++i) {
                        const HVX_VectorPred eq = Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(mx, v[i]));
                        best_i = Q6_Vw_vmin_VwVw(best_i, Q6_V_vmux_QVV(eq, cur_idx, big_idx));
                        cur_idx = Q6_Vw_vadd_VwVw(cur_idx, step32);
                    }
                    for (int sh = 64; sh >= 4; sh >>= 1) best_i = Q6_Vw_vmin_VwVw(best_i, Q6_V_vror_VR(best_i, sh));
                    const int best = Q6_R_vextract_VR(best_i, 0);
                    ids[k] = best;
                    const HVX_Vector bv = Q6_V_vsplat_R(best);
                    HVX_Vector ci = base_idx;
                    for (int i = 0; i < nv; ++i) {
                        v[i] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ci, bv), neg_inf, v[i]);
                        ci = Q6_Vw_vadd_VwVw(ci, step32);
                    }
                }
            }
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) {
                weights[k] = probs[ids[k]];
                wsum += weights[k];
            }
            if (normalize) {
                const float denom = wsum > 6.103515625e-5f ? wsum : 6.103515625e-5f;
                const float scale = routed_scale / denom;
                for (int k = 0; k < K; ++k) weights[k] *= scale;
            } else if (routed_scale != 1.0f) {
                for (int k = 0; k < K; ++k) weights[k] *= routed_scale;
            }
            return;
        }
        float probs[moe_max_experts];
        float vals[moe_max_top_k];
        int cnt = 0;
        for (int64_t e = 0; e < E; ++e) {
            const float p = 1.0f / (1.0f + hexagon_libm_expf(-logits[e]));
            probs[e] = p;
            const float v = router_bias ? (p + router_bias[e]) : p;
            if (cnt == K && !(v > vals[K - 1])) continue;
            int pos = cnt < K ? cnt++ : K - 1;
            while (pos > 0 && v > vals[pos - 1]) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            vals[pos] = v;
            ids[pos] = int(e);
        }
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            weights[k] = probs[ids[k]];
            wsum += weights[k];
        }
        if (normalize) {
            const float denom = wsum > 6.103515625e-5f ? wsum : 6.103515625e-5f;
            const float scale = routed_scale / denom;
            for (int k = 0; k < K; ++k) weights[k] *= scale;
        } else if (routed_scale != 1.0f) {
            for (int k = 0; k < K; ++k) weights[k] *= routed_scale;
        }
        return;
    }
    if (normalize) {
        if ((E & 31) == 0 && E > 0 && E <= 512) {
            alignas(128) static constexpr int32_t k_lanes[32] = {
                0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
            };
            const HVX_Vector base_idx = *reinterpret_cast<const HVX_Vector *>(k_lanes);
            const HVX_Vector step32 = Q6_V_vsplat_R(32);
            const HVX_Vector neg_inf = Q6_V_vsplat_R(static_cast<int32_t>(0xff800000u));
            const HVX_Vector big_idx = Q6_V_vsplat_R(0x7fffffff);
            const HVX_UVector *__restrict src = reinterpret_cast<const HVX_UVector *>(logits);
            float vals[moe_max_top_k];
            if (E == 256) {
                // Zero-spill 8-register specialization for E=256 (35B MoE): ~10x faster than scalar, 100% bit-exact.
                HVX_Vector v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
                HVX_Vector v4 = src[4], v5 = src[5], v6 = src[6], v7 = src[7];
                const HVX_Vector i0 = base_idx;
                const HVX_Vector i1 = Q6_Vw_vadd_VwVw(i0, step32);
                const HVX_Vector i2 = Q6_Vw_vadd_VwVw(i1, step32);
                const HVX_Vector i3 = Q6_Vw_vadd_VwVw(i2, step32);
                const HVX_Vector i4 = Q6_Vw_vadd_VwVw(i3, step32);
                const HVX_Vector i5 = Q6_Vw_vadd_VwVw(i4, step32);
                const HVX_Vector i6 = Q6_Vw_vadd_VwVw(i5, step32);
                const HVX_Vector i7 = Q6_Vw_vadd_VwVw(i6, step32);
                for (int k = 0; k < K; ++k) {
                    HVX_Vector mx = Q6_Vsf_vmax_VsfVsf(
                        Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v0, v1), Q6_Vsf_vmax_VsfVsf(v2, v3)),
                        Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(v4, v5), Q6_Vsf_vmax_VsfVsf(v6, v7)));
                    for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
                    auto pick = [&](HVX_Vector vv, HVX_Vector ii) __attribute__((always_inline)) {
                        return Q6_V_vmux_QVV(Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(mx, vv)), ii, big_idx);
                    };
                    HVX_Vector bi = Q6_Vw_vmin_VwVw(
                        Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(pick(v0, i0), pick(v1, i1)), Q6_Vw_vmin_VwVw(pick(v2, i2), pick(v3, i3))),
                        Q6_Vw_vmin_VwVw(Q6_Vw_vmin_VwVw(pick(v4, i4), pick(v5, i5)), Q6_Vw_vmin_VwVw(pick(v6, i6), pick(v7, i7))));
                    for (int sh = 64; sh >= 4; sh >>= 1) bi = Q6_Vw_vmin_VwVw(bi, Q6_V_vror_VR(bi, sh));
                    const int best = Q6_R_vextract_VR(bi, 0);
                    const int32_t mx_bits = Q6_R_vextract_VR(mx, 0);
                    float mv; memcpy(&mv, &mx_bits, 4);
                    ids[k] = best;
                    vals[k] = mv;
                    const HVX_Vector bv = Q6_V_vsplat_R(best);
                    v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i0, bv), neg_inf, v0);
                    v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i1, bv), neg_inf, v1);
                    v2 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i2, bv), neg_inf, v2);
                    v3 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i3, bv), neg_inf, v3);
                    v4 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i4, bv), neg_inf, v4);
                    v5 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i5, bv), neg_inf, v5);
                    v6 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i6, bv), neg_inf, v6);
                    v7 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(i7, bv), neg_inf, v7);
                }
            } else {
                const int nv = int(E >> 5);
                HVX_Vector v[16];
                for (int g = 0; g < nv; ++g) v[g] = src[g];
                for (int k = 0; k < K; ++k) {
                    HVX_Vector mx = v[0];
                    for (int g = 1; g < nv; ++g) mx = Q6_Vsf_vmax_VsfVsf(mx, v[g]);
                    for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
                    HVX_Vector best_i = big_idx, cur_idx = base_idx;
                    for (int g = 0; g < nv; ++g) {
                        const HVX_VectorPred eq = Q6_Q_not_Q(Q6_Q_vcmp_gt_VsfVsf(mx, v[g]));
                        best_i = Q6_Vw_vmin_VwVw(best_i, Q6_V_vmux_QVV(eq, cur_idx, big_idx));
                        cur_idx = Q6_Vw_vadd_VwVw(cur_idx, step32);
                    }
                    for (int sh = 64; sh >= 4; sh >>= 1) best_i = Q6_Vw_vmin_VwVw(best_i, Q6_V_vror_VR(best_i, sh));
                    const int best = Q6_R_vextract_VR(best_i, 0);
                    const int32_t mx_bits = Q6_R_vextract_VR(mx, 0);
                    float mv; memcpy(&mv, &mx_bits, 4);
                    ids[k] = best;
                    vals[k] = mv;
                    const HVX_Vector bv = Q6_V_vsplat_R(best);
                    HVX_Vector ci = base_idx;
                    for (int g = 0; g < nv; ++g) {
                        v[g] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(ci, bv), neg_inf, v[g]);
                        ci = Q6_Vw_vadd_VwVw(ci, step32);
                    }
                }
            }
            const float m_top = vals[0];
            float wsum = 0.0f;
            for (int k = 0; k < K; ++k) { weights[k] = hexagon_libm_expf(vals[k] - m_top); wsum += weights[k]; }
            const float inv_wsum = 1.0f / wsum;
            for (int k = 0; k < K; ++k) weights[k] *= inv_wsum;
            return;
        }
        // Single-pass exact top-K insertion fallback (non-multiple-of-32 E).
        float vals[moe_max_top_k];
        int cnt = 0;
        for (int64_t e = 0; e < E; ++e) {
            const float v = logits[e];
            if (cnt == K && !(v > vals[K - 1])) continue;
            int pos = cnt < K ? cnt++ : K - 1;
            while (pos > 0 && v > vals[pos - 1]) {
                vals[pos] = vals[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            vals[pos] = v;
            ids[pos] = int(e);
        }
        const float m_top = vals[0];
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) { weights[k] = expf(vals[k] - m_top); wsum += weights[k]; }
        const float inv_wsum = 1.0f / wsum;
        for (int k = 0; k < K; ++k) weights[k] *= inv_wsum;
        return;
    }
    float m = logits[0];
    for (int64_t e = 1; e < E; ++e) m = logits[e] > m ? logits[e] : m;
    float probs[moe_max_experts], total = 0.0f;
    for (int64_t e = 0; e < E; ++e) { probs[e] = expf(logits[e] - m); total += probs[e]; }
    for (int64_t e = 0; e < E; ++e) probs[e] /= total;
    bool taken[moe_max_experts] = {};
    for (int k = 0; k < K; ++k) {
        int best = -1;
        for (int64_t e = 0; e < E; ++e)
            if (!taken[e] && (best < 0 || probs[e] > probs[best])) best = int(e);
        taken[best] = true;
        ids[k] = best;
        weights[k] = probs[best];
    }
}

// ---- HMX-accelerated Q4_K MoE prefill (Hexagon v79/v81): streams expert panels through HMX instead of HVX ----
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)

template <bool I8Layout>
__attribute__((always_inline)) inline void moe_dequant_q4k_pair_hmx(
    const HVX_Vector *__restrict src, HVX_Vector *__restrict a, HVX_Vector *__restrict h,
    HVX_Vector sa, HVX_Vector oa, HVX_Vector sh, HVX_Vector oh, HVX_Vector lut, unsigned v_off = 0) {
    // Prevent LLVM from fully unrolling 8x4=32 iterations into one basic block (which blew 32 HVX regs
    // and caused 2.8 KB stack spilling + 0 hardware loops). Stagger v by worker id -> 0 VTCM bank conflicts.
    int v = int(v_off & 7u);
    HVX_Vector n_cur = Q6_Vb_vshuff_Vb(I8Layout ? Q6_Vh_vdeal_Vh(src[v]) : src[v]);
    HVX_VectorPair l_cur = Q6_Wh_vlut16_VbVhR_nomatch(n_cur, lut, 0);
    HVX_VectorPair w_cur = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(n_cur, 4), lut, 0);
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 7; ++k) {
        const int vn = (v + 1) & 7;
        const HVX_Vector f0 = Q6_V_lo_W(l_cur);
        const HVX_Vector f1 = Q6_V_hi_W(l_cur);
        const HVX_Vector f2 = Q6_V_lo_W(w_cur);
        const HVX_Vector f3 = Q6_V_hi_W(w_cur);
        n_cur = Q6_Vb_vshuff_Vb(I8Layout ? Q6_Vh_vdeal_Vh(src[vn]) : src[vn]);
        l_cur = Q6_Wh_vlut16_VbVhR_nomatch(n_cur, lut, 0);
        w_cur = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(n_cur, 4), lut, 0);
        const HVX_Vector p0 = Q6_Vqf16_vmpy_VhfVhf(f0, sa);
        const HVX_Vector p1 = Q6_Vqf16_vmpy_VhfVhf(f1, sa);
        const HVX_Vector p2 = Q6_Vqf16_vmpy_VhfVhf(f2, sh);
        const HVX_Vector p3 = Q6_Vqf16_vmpy_VhfVhf(f3, sh);
        a[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p0, oa));
        a[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p1, oa));
        h[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p2, oh));
        h[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p3, oh));
        v = vn;
    }
    const HVX_Vector f0 = Q6_V_lo_W(l_cur);
    const HVX_Vector f1 = Q6_V_hi_W(l_cur);
    const HVX_Vector f2 = Q6_V_lo_W(w_cur);
    const HVX_Vector f3 = Q6_V_hi_W(w_cur);
    a[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, sa), oa));
    a[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, sa), oa));
    h[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, sh), oh));
    h[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, sh), oh));
}

// Dequantize `count` Q4_K units (32 cols x 256 K each, i8 or standard layout) into `count * 8` FP16 HMX tiles.
// Zero-spill pair kernel + vlut16 bit-exact nibble->FP16 + 128B-aligned VTCM loads (bit-exact FP16).
inline udma_descriptor *moe_udma_push_2d_l2(udma_ring &ring, const void *source, void *target, unsigned row_bytes,
                                           unsigned rows, unsigned src_stride, unsigned dst_stride,
                                           bool bypass = false) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *descriptor = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;
    descriptor->src_bypass = bypass ? 1 : 0;
    descriptor->dst_bypass = bypass ? 1 : 0;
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

template <bool I8Layout>
__attribute__((noinline)) inline void moe_dequant_q4k_units_hmx(const unsigned char *__restrict units, int64_t count,
                                      unsigned char *__restrict target, unsigned bank_stagger = 0) {
    using fmt = kq_format<kq_encoding::q4_k>;
    alignas(128) static constexpr uint16_t k_q4_fp16_lut[64] = {
        0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
        0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
        0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
        0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
        0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
        0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
        0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
        0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
    };
    const HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(k_q4_fp16_lut);
    auto *__restrict dst = reinterpret_cast<HVX_Vector *>(target);
    if (count <= 0) return;
    int64_t u = int64_t(bank_stagger % unsigned(count));
    for (int64_t ui = 0; ui < count; ++ui, u = (u + 1 == count ? 0 : u + 1)) {
        const unsigned char *__restrict unit = units + u * fmt::unit_bytes;
        HVX_Vector *__restrict tiles = dst + u * fmt::unit_tiles * 16;
        const HVX_Vector *__restrict hdr = reinterpret_cast<const HVX_Vector *>(unit + fmt::header);
        {
            const HVX_Vector six = Q6_Vb_vsplat_R(63);
            const HVX_Vector h0 = hdr[0], ha = hdr[1], hb = hdr[2];
            const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
            HVX_Vector s0[4], o0[4];
            kq_bytes_to_hf_dup<false>(Q6_V_vand_VV(ha, six), s0);
            kq_bytes_to_hf_dup<false>(Q6_V_vand_VV(hb, six), o0);
            for (int g = 0; g < 4; ++g) {
                s0[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s0[g], d));
                o0[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(o0[g], dmin));
            }
            moe_dequant_q4k_pair_hmx<I8Layout>(reinterpret_cast<const HVX_Vector *>(unit + 0 * 1024), tiles + 0 * 16, tiles + 1 * 16, s0[0], o0[0], s0[1], o0[1], lut, bank_stagger);
            moe_dequant_q4k_pair_hmx<I8Layout>(reinterpret_cast<const HVX_Vector *>(unit + 1 * 1024), tiles + 2 * 16, tiles + 3 * 16, s0[2], o0[2], s0[3], o0[3], lut, bank_stagger);
        }
        {
            const HVX_Vector four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
            const HVX_Vector h0 = hdr[0], ha = hdr[1], hb = hdr[2], hc = hdr[3];
            const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
            const HVX_Vector sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(hc, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(ha, 2), top));
            const HVX_Vector m_hi  = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(hc, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hb, 2), top));
            HVX_Vector s1[4], o1[4];
            kq_bytes_to_hf_dup<false>(sc_hi, s1);
            kq_bytes_to_hf_dup<false>(m_hi, o1);
            for (int g = 0; g < 4; ++g) {
                s1[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s1[g], d));
                o1[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(o1[g], dmin));
            }
            moe_dequant_q4k_pair_hmx<I8Layout>(reinterpret_cast<const HVX_Vector *>(unit + 2 * 1024), tiles + 4 * 16, tiles + 5 * 16, s1[0], o1[0], s1[1], o1[1], lut, bank_stagger);
            moe_dequant_q4k_pair_hmx<I8Layout>(reinterpret_cast<const HVX_Vector *>(unit + 3 * 1024), tiles + 6 * 16, tiles + 7 * 16, s1[2], o1[2], s1[3], o1[3], lut, bank_stagger);
        }
    }
}

__attribute__((always_inline)) inline HVX_Vector moe_f16_splat(float val) {
    _Float16 h = static_cast<_Float16>(val);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return Q6_Vh_vsplat_R(static_cast<int32_t>(bits));
}

// Compute sigmoid(g_hf) in [0, 1] directly on 64-wide FP16 HVX (never overflows; caller multiplies gate*sig*up in FP32).
__attribute__((always_inline)) inline HVX_Vector moe_sigmoid_hf(HVX_Vector g_hf) {
#if __HEXAGON_ARCH__ >= 81
    const HVX_Vector sign_h = Q6_Vh_vsplat_R(static_cast<int32_t>(0x8000u));
    const HVX_Vector lo_c = moe_f16_splat(-9.5f), hi_c = moe_f16_splat(9.5f);
    const HVX_Vector inv_ln2 = moe_f16_splat(1.44269504f), neg_ln2 = moe_f16_splat(-0.69314718f);
    const HVX_Vector c3 = moe_f16_splat(1.0f / 6.0f), c2 = moe_f16_splat(0.5f), one = moe_f16_splat(1.0f);
    const HVX_Vector two = moe_f16_splat(2.0f);
    const HVX_Vector bias15 = Q6_Vh_vsplat_R(15), rcp_c = Q6_Vh_vsplat_R(0x77a4);
    const HVX_Vector nh = Q6_V_vxor_VV(g_hf, sign_h);
    const HVX_VectorPred is_zero = Q6_Q_vcmp_gt_VhfVhf(nh, hi_c);
    const HVX_Vector x = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(nh, lo_c), hi_c);
    const HVX_Vector n = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(x, inv_ln2));
    const HVX_Vector r = Q6_Vhf_vmpyacc_VhfVhfVhf(x, Q6_Vhf_equals_Vh(n), neg_ln2);
    HVX_Vector p = Q6_Vhf_vmpyacc_VhfVhfVhf(c2, c3, r);
    p = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p, r);
    p = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p, r);
    const HVX_Vector sc = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n, bias15), 10);
    const HVX_Vector d = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p, sc);
    HVX_Vector y = Q6_Vh_vsub_VhVh(rcp_c, d);
    y = Q6_Vhf_vmpy_VhfVhf(y, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d, y)));
    y = Q6_Vhf_vmpy_VhfVhf(y, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d, y)));
    return Q6_V_vmux_QVV(is_zero, Q6_V_vzero(), y);
#else
    const HVX_VectorPair gp = Q6_Wsf_vcvt_Vhf(g_hf);
    const HVX_Vector one = hvx_f32(1.0f);
    const HVX_Vector sign_f = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
    const HVX_Vector s0 = hvx_reciprocal(Q6_Vsf_vadd_VsfVsf(one, hvx_exp(Q6_V_vxor_VV(Q6_V_lo_W(gp), sign_f))));
    const HVX_Vector s1 = hvx_reciprocal(Q6_Vsf_vadd_VsfVsf(one, hvx_exp(Q6_V_vxor_VV(Q6_V_hi_W(gp), sign_f))));
    return Q6_Vhf_vcvt_VsfVsf(s0, s1);
#endif
}

struct moe_hmx_phase_stats {
    uint64_t vtcm_us, pack_gu_us, gu_us, init_us, pack_dn_us, dn_us;
};
inline moe_hmx_phase_stats g_moe_hmx_stats;
#define MOE_TR_PC() (0ULL)

struct moe_hmx_batch_exp {
    int32_t expert, n_rows, rt0, n_rt, g_rt0, slot_off;
};

struct alignas(64) moe_hmx_prod_state {
    unsigned produced, consumed;
};

struct alignas(64) moe_hmx_gu_slot {
    int32_t expert, panel, rt, g_rt;
    unsigned busy;
};

struct moe_hmx_dn_item {
    int32_t expert, panel, rt;
};

constexpr unsigned moe_hmx_gu_ring_sz = 32;
constexpr unsigned moe_hmx_dn_q_sz = 64;

struct alignas(64) moe_hmx_dn_queue {
    unsigned head, tail, busy;
    moe_hmx_dn_item items[moe_hmx_dn_q_sz];
};

// Full HMX MoE prefill: Gate+Up (arbitrary Fg/Fu k-quant + exact FP32 SiLU*up) + Down (arbitrary Fd,
// per-worker disjoint panel ownership, VTCM-resident out_rows, dedicated HMX dispatcher + 7 dequant workers).
// Caller may pass an already-acquired hmx_acquire() VTCM buffer (vtcm_in != nullptr) to avoid VTCM ping-pong.
template <bool I8Layout, kq_encoding Fg = kq_encoding::q4_k, kq_encoding Fu = kq_encoding::q4_k, kq_encoding Fd = kq_encoding::q4_k>
__attribute__((noinline)) inline bool moe_hmx_q4k_prefill(
    int64_t T, const unsigned char *gate_stack, const unsigned char *up_stack,
    const unsigned char *down_stack, float *const *out_rows,
    int64_t H, int64_t E, int64_t F, int K, unsigned char *vtcm_in = nullptr) {
    if (pool_parts < 2 || H % kq_unit_k<Fg>() != 0 || H % kq_unit_k<Fu>() != 0 || H % 256 != 0
        || F % kq_unit_k<Fd>() != 0 || F % 256 != 0) return false;
    constexpr unsigned n_prods = pool_workers;
    moe_rows_scratch &s = g_moe_rows;

    // Collect active experts and assign contiguous global row-tile indices for pre-packed FP16 HMX tile s.act.
    // Split any degenerate/overloaded expert (e.g. all-zero fm_warm routing all T tokens to the same 8 experts)
    // into sub-entries of <= max_split_rows so every entry is guaranteed <= max_batch_rt in BOTH Phase 1 and Phase 2
    // with ZERO extra s.act bytes (non-final splits are multiples of 32 rows) and ZERO overhead on normal prompts.
    const int32_t max_split_rt = (H >= 4096) ? 8 : 16;
    const int32_t max_split_rows = max_split_rt * 32;
    moe_hmx_batch_exp active[moe_max_experts + 256];
    int n_active = 0;
    int32_t total_rt_all = 0;
    for (int64_t e = 0; e < E; ++e) {
        const int32_t nr = s.expert_start[e + 1] - s.expert_start[e];
        for (int32_t so = 0; so < nr; so += max_split_rows) {
            if (n_active >= moe_max_experts + 256) return false;
            const int32_t sub_nr = (nr - so > max_split_rows) ? max_split_rows : (nr - so);
            const int32_t n_rt_e = (sub_nr + 31) / 32;
            active[n_active++] = {int32_t(e), sub_nr, 0, n_rt_e, total_rt_all, so};
            total_rt_all += n_rt_e;
        }
    }
    if (n_active == 0) return true;
    if (uint64_t(total_rt_all) * uint64_t(F) * 64ull > uint64_t(s.act_bytes)) return false;

    unsigned char *vtcm = vtcm_in;
    bool owned_vtcm = false;
    uint64_t ts0 = HAP_perf_get_time_us();
    if (!vtcm) {
        act_handoff_drop();
        q8_0_matvec_vtcm_release();
        vtcm = hmx_acquire();
        if (!vtcm) return false;
        owned_vtcm = true;
    }
    auto release_vtcm = [&]() { if (owned_vtcm) hmx_release(); };
    g_moe_hmx_stats = {};
    g_moe_hmx_stats.vtcm_us = HAP_perf_get_time_us() - ts0;

    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;

    // ============ PHASE 1: GATE + UP (fused SiLU(gate) * up -> s.act) ============
    {
        using gfmt = kq_format<Fg>;
        using ufmt = kq_format<Fu>;
        const int64_t k_tiles = H / 32;            // 64 for H=2048
        const int64_t gu_panels = F / 32;          // 16 for F=512
        constexpr int64_t lcm_tiles = (gfmt::unit_tiles > ufmt::unit_tiles) ? gfmt::unit_tiles : ufmt::unit_tiles;
        constexpr int64_t g_lcm_bytes = (lcm_tiles / gfmt::unit_tiles) * gfmt::unit_bytes;
        constexpr int64_t u_lcm_bytes = (lcm_tiles / ufmt::unit_tiles) * ufmt::unit_bytes;
        constexpr int64_t max_lcm_bytes = (g_lcm_bytes > u_lcm_bytes) ? g_lcm_bytes : u_lcm_bytes;
        // Pick largest power-of-2 chunk_tiles <= 64 dividing k_tiles with both gate & up UDMA <= 65,535 B.
        int64_t chunk_tiles = lcm_tiles;
        while (chunk_tiles * 2 <= 64 && (k_tiles % (chunk_tiles * 2)) == 0
               && ((chunk_tiles * 2) / lcm_tiles) * max_lcm_bytes <= 0xffff) {
            chunk_tiles *= 2;
        }
        const int64_t chunks_panel = k_tiles / chunk_tiles;             // 1 for Q4K/Q4K & Q4K/Q6K, 2 for Q6K/Q8_0 (H=2048)
        if (chunks_panel > 8) { release_vtcm(); return false; }
        const int64_t g_chunk_units = chunk_tiles / gfmt::unit_tiles;
        const int64_t u_chunk_units = chunk_tiles / ufmt::unit_tiles;
        const uint32_t chunk_bytes = uint32_t(chunk_tiles * hmx_tile_bytes);
        const uint32_t g_udma_bytes = uint32_t(g_chunk_units * gfmt::unit_bytes);
        const uint32_t u_udma_bytes = uint32_t(u_chunk_units * ufmt::unit_bytes);
        const uint32_t udma_unit = ((g_udma_bytes > u_udma_bytes ? g_udma_bytes : u_udma_bytes) + 127u) & ~127u;
        const int64_t g_row = kq_row_bytes<Fg>(H);
        const int64_t u_row = kq_row_bytes<Fu>(H);

        unsigned buffers = (chunk_tiles >= 64) ? 3u : 6u;
        unsigned u_inflight = (chunk_tiles >= 64 || udma_unit > 24576u) ? 4u : 6u;
        constexpr uint32_t silu_tbl_bytes = 32768u * 2u;                                  // 64 KB FP16 sigmoid(fp16) LUT (1x vgather_ARMVh per 64 elems)
        constexpr uint32_t silu_gbuf_bytes = ((pool_parts * 2u * 128u) + 2047u) & ~2047u; // 2 KB per-thread ping-pong gather target
        const uint32_t ring_bytes = moe_hmx_gu_ring_sz * 2 * hmx_tile_bytes;  // 128 KB (gate + up tile pairs)
        int32_t max_e_rt_p1 = 1;
        for (int i = 0; i < n_active; ++i)
            if (active[i].n_rt > max_e_rt_p1) max_e_rt_p1 = active[i].n_rt;
        auto p1_fixed = [&](unsigned b, unsigned u) -> uint32_t {
            const uint32_t wb = n_prods * b * chunk_bytes;
            const uint32_t ub = (n_prods * u * udma_unit + 2047u) & ~2047u;
            return config + ring_bytes + wb + ub + silu_tbl_bytes + silu_gbuf_bytes + 4096u;
        };
        uint32_t fixed_non_act = p1_fixed(buffers, u_inflight);
        const uint32_t min_p1_act = uint32_t(max_e_rt_p1) * uint32_t(k_tiles) * hmx_tile_bytes;
        if (fixed_non_act + min_p1_act > hmx_vtcm_bytes) {
            if (buffers > 2u && p1_fixed(2u, u_inflight) + min_p1_act <= hmx_vtcm_bytes) {
                buffers = 2u;
                fixed_non_act = p1_fixed(buffers, u_inflight);
            } else if (p1_fixed(2u, 2u) + min_p1_act <= hmx_vtcm_bytes) {
                buffers = 2u;
                u_inflight = 2u;
                fixed_non_act = p1_fixed(buffers, u_inflight);
            }
        }
        const uint32_t wt_bytes = n_prods * buffers * chunk_bytes;
        const uint32_t udma_bytes = (n_prods * u_inflight * udma_unit + 2047u) & ~2047u;
        if (fixed_non_act + uint32_t(k_tiles * hmx_tile_bytes) > hmx_vtcm_bytes) {
            release_vtcm();
            return false;
        }
        int32_t max_batch_rt = int32_t((hmx_vtcm_bytes - fixed_non_act) / uint32_t(k_tiles * hmx_tile_bytes));
        if (max_batch_rt > 48) max_batch_rt = 48;

        uint32_t off = config;
        const uint32_t act_off = off; off += uint32_t(max_batch_rt) * uint32_t(k_tiles) * hmx_tile_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t ring_off = off; off += ring_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t wt_off = off; off += wt_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t udma_off = off; off += udma_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t silu_tbl_off = off; off += silu_tbl_bytes;
        const uint32_t silu_gbuf_off = off;

        // Precompute FP16 sigmoid(float(fp16_bits & ~1)) once for all 32,768 even FP16 bit patterns (64 KB LUT -> 1x vgather_ARMVh per 64 elems)
        alignas(128) static uint16_t s_moe_fp16_sig_hf[32768];
        static int s_moe_fp16_sig_ready = 0;
        if (!s_moe_fp16_sig_ready) {
            parallel_for(32768 / 64, [](int64_t begin, int64_t end) {
                for (int64_t g = begin; g < end; ++g) {
                    for (int i = 0; i < 64; ++i) {
                        const uint16_t bits = uint16_t((g * 64 + i) * 2);
                        const int exp = (bits >> 10) & 0x1f;
                        float sv;
                        if (exp == 31) {
                            sv = (bits & 0x8000u) ? 0.0f : 1.0f;
                        } else {
                            _Float16 h;
                            memcpy(&h, &bits, 2);
                            const float xf = static_cast<float>(h);
                            sv = 1.0f / (1.0f + hexagon_libm_expf(-xf));
                        }
                        const _Float16 sh = static_cast<_Float16>(sv);
                        uint16_t out_b;
                        memcpy(&out_b, &sh, 2);
                        s_moe_fp16_sig_hf[g * 64 + i] = out_b;
                    }
                }
            });
            s_moe_fp16_sig_ready = 1;
        }
        // Stage 64 KB LUT into VTCM once per Phase 1 (~0.5 us across 8 HVX threads)
        {
            HVX_Vector *const tbl_dst = reinterpret_cast<HVX_Vector *>(vtcm + silu_tbl_off);
            auto cp_lut = [&](unsigned part, unsigned parts) {
                const HVX_Vector *src = reinterpret_cast<const HVX_Vector *>(s_moe_fp16_sig_hf);
                const int64_t n_v = 32768 / 64;
                for (int64_t i = n_v * part / parts; i < n_v * (part + 1) / parts; ++i) tbl_dst[i] = src[i];
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(cp_lut) *>(o))(p, ps); }, &cp_lut);
        }
        const uint32_t silu_base = uint32_t(reinterpret_cast<uintptr_t>(vtcm + silu_tbl_off));

        // Pre-convert x (T x H FP32) -> linear FP16 in s.x_codes (1 MB, L2-resident) if router didn't already fuse it.
        uint16_t *const x_hf = reinterpret_cast<uint16_t *>(s.x_codes);
        if (!s.x_hf_ready) {
            const float *const x_base = s.x_in();
            const int64_t n_vec64 = H / 64;
            auto cvt_x = [&](unsigned part, unsigned parts) {
                const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                for (int64_t t = t0; t < t1; ++t) {
                    const HVX_UVector *src = reinterpret_cast<const HVX_UVector *>(x_base + t * H);
                    HVX_Vector *dst = reinterpret_cast<HVX_Vector *>(x_hf + t * H);
                    for (int64_t k2 = 0; k2 < n_vec64; ++k2)
                        dst[k2] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(src[2 * k2], src[2 * k2 + 1]));
                }
            };
            uint64_t tp_c0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(cvt_x) *>(o))(p, ps); }, &cvt_x);
            g_moe_hmx_stats.pack_gu_us += HAP_perf_get_time_us() - tp_c0;
        }
        // Flush x_hf once to DDR so pack_gu streams at 131 GB/s (src_bypass=1) instead of 30 GB/s L2-coherent UDMA.
        bool pack_gu_bypass = false;
        if (T >= 64) {
            uint64_t tf0 = HAP_perf_get_time_us();
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
#if defined(FTT_HEXAGON_W8A8_HMX)
            hmx_w8a8::l2_dirty_clear_all();
            hmx_w8a8::g_ddr_bypass_n = 0u;
#endif
            pack_gu_bypass = true;
            g_moe_hmx_stats.pack_gu_us += HAP_perf_get_time_us() - tf0;
        }

        const bool k_p2_gu = (K > 0) && ((K & (K - 1)) == 0);
        const int k_sh_gu = k_p2_gu ? __builtin_ctz(unsigned(K)) : 0;

        for (int b0 = 0; b0 < n_active;) {
            int b1 = b0, tot_rt = 0;
            while (b1 < n_active) {
                if (tot_rt > 0 && tot_rt + active[b1].n_rt > max_batch_rt) break;
                if (active[b1].n_rt > max_batch_rt) { release_vtcm(); return false; }
                active[b1].rt0 = tot_rt;
                tot_rt += active[b1].n_rt;
                ++b1;
            }
            const int b_cnt = b1 - b0;
            const int64_t total_pairs = int64_t(b_cnt) * gu_panels;
            const int64_t total_chunks = total_pairs * 2 * chunks_panel;
            int64_t total_out_tasks = 0;
            for (int bi = b0; bi < b1; ++bi) total_out_tasks += int64_t(active[bi].n_rt) * gu_panels;

            // Step 1a: Unit-stride VTCM activation packing (k2 outer, p inner -> 100% bank-conflict-free)
            // When wt_off has >= 64 KB/part scratch (unused during pack_gu), stream x_hf rows via 2-deep
            // L2-coherent UDMA (8 rows = 32 KB per chunk) into VTCM instead of strided Q6_l2fetch_AP.
            const uint64_t hf_row_bytes = uint64_t(H) * 2ull;
            const bool pack_gu_udma = (T >= 64) && (hf_row_bytes <= 0xffffu)
                && (uint64_t(pool_parts) * 2ull * 8ull * hf_row_bytes <= uint64_t(wt_bytes));
            auto pack_fn = [&](unsigned part, unsigned parts) {
                const int n_vec64 = int(H / 64);
                const uint64_t row_fcfg = (uint64_t(H * 2) << 32) | (uint64_t(H * 2) << 16) | 1u;
                const HVX_Vector zero = Q6_V_vzero();
                auto tok_of = [&](int32_t sl_v) -> int64_t {
                    return k_p2_gu ? int64_t(uint32_t(sl_v) >> k_sh_gu) : int64_t(sl_v / K);
                };
                const int64_t rt0 = int64_t(tot_rt) * part / parts;
                const int64_t rt1 = int64_t(tot_rt) * (part + 1) / parts;
                int cur_bi = b0;
                if (pack_gu_udma && rt0 < rt1) {
                    const uint64_t grp_bytes = 8ull * hf_row_bytes;
                    unsigned char *const stg_base = vtcm + wt_off + uint64_t(part) * 2ull * grp_bytes;
                    uint16_t *const stg[2] = {
                        reinterpret_cast<uint16_t *>(stg_base),
                        reinterpret_cast<uint16_t *>(stg_base + grp_bytes),
                    };
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *pend[2][8] = {};
                    int pend_n[2] = {0, 0};
                    auto push_grp = [&](const int32_t *slots_e, int r_start, int nr, unsigned b) {
                        int cnt = nr - r_start;
                        if (cnt > 8) cnt = 8;
                        if (cnt < 0) cnt = 0;
                        pend_n[b] = cnt;
                        for (int i = 0; i < cnt; ++i) {
                            const uint16_t *rp = x_hf + tok_of(slots_e[r_start + i]) * H;
                            pend[b][i] = pack_gu_bypass
                                ? udma_push(ring, rp, stg[b] + i * H, unsigned(hf_row_bytes))
                                : udma_push_l2(ring, rp, stg[b] + i * H, unsigned(hf_row_bytes));
                        }
                    };
                    for (int64_t grt = rt0; grt < rt1; ++grt) {
                        while (cur_bi + 1 < b1 && active[cur_bi + 1].rt0 <= grt) ++cur_bi;
                        while (cur_bi > b0 && active[cur_bi].rt0 > grt) --cur_bi;
                        const auto &ae = active[cur_bi];
                        const int32_t lrt = int32_t(grt) - ae.rt0;
                        const int32_t row_base = lrt * 32;
                        const int32_t nr = ae.n_rows - row_base < 32 ? (ae.n_rows - row_base) : 32;
                        const int32_t *slots_e = s.expert_slots + s.expert_start[ae.expert] + ae.slot_off + row_base;
                        HVX_Vector *__restrict rt_base = reinterpret_cast<HVX_Vector *>(
                            vtcm + act_off + size_t(grt) * size_t(k_tiles) * hmx_tile_bytes);
                        const int n_grps = (nr + 7) >> 3;
                        if (n_grps > 0) push_grp(slots_e, 0, nr, 0);
                        unsigned b = 0;
                        for (int g = 0; g < n_grps; ++g, b ^= 1u) {
                            if (g + 1 < n_grps) push_grp(slots_e, (g + 1) * 8, nr, b ^ 1u);
                            for (int i = 0; i < pend_n[b]; ++i) udma_wait(pend[b][i]);
                            const int r_cnt = pend_n[b];
                            const int fp = r_cnt >> 1;
                            const bool odd = (r_cnt & 1) != 0;
                            const int p_off = g * 4;
                            const HVX_Vector *sr[8];
                            for (int i = 0; i < r_cnt; ++i) sr[i] = reinterpret_cast<const HVX_Vector *>(stg[b] + i * H);
                            for (int k2 = 0; k2 < n_vec64; ++k2) {
                                HVX_Vector *__restrict t0 = rt_base + (2 * k2 + 0) * 16 + p_off;
                                HVX_Vector *__restrict t1 = rt_base + (2 * k2 + 1) * 16 + p_off;
                                for (int p = 0; p < fp; ++p) {
                                    const HVX_VectorPair w = Q6_W_vshuff_VVR(sr[2 * p + 1][k2], sr[2 * p][k2], -2);
                                    t0[p] = Q6_V_lo_W(w);
                                    t1[p] = Q6_V_hi_W(w);
                                }
                                if (odd) {
                                    const HVX_VectorPair w = Q6_W_vshuff_VVR(zero, sr[r_cnt - 1][k2], -2);
                                    t0[fp] = Q6_V_lo_W(w);
                                    t1[fp] = Q6_V_hi_W(w);
                                }
                            }
                        }
                        const int zero_start = (nr + 1) >> 1;
                        if (zero_start < 16) {
                            for (int k2 = 0; k2 < n_vec64; ++k2) {
                                HVX_Vector *__restrict t0 = rt_base + (2 * k2 + 0) * 16;
                                HVX_Vector *__restrict t1 = rt_base + (2 * k2 + 1) * 16;
                                for (int p = zero_start; p < 16; ++p) {
                                    t0[p] = zero;
                                    t1[p] = zero;
                                }
                            }
                        }
                    }
                    return;
                }
                for (int64_t grt = rt0; grt < rt1; ++grt) {
                    while (cur_bi + 1 < b1 && active[cur_bi + 1].rt0 <= grt) ++cur_bi;
                    while (cur_bi > b0 && active[cur_bi].rt0 > grt) --cur_bi;
                    const auto &ae = active[cur_bi];
                    const int32_t lrt = int32_t(grt) - ae.rt0;
                    const int32_t row_base = lrt * 32;
                    const int32_t nr = ae.n_rows - row_base < 32 ? (ae.n_rows - row_base) : 32;
                    const int32_t *slots_e = s.expert_slots + s.expert_start[ae.expert] + ae.slot_off + row_base;
                    const HVX_Vector *src_rows[32];
                    for (int r = 0; r < nr; ++r) {
                        uint16_t *rp = x_hf + tok_of(slots_e[r]) * H;
                        src_rows[r] = reinterpret_cast<const HVX_Vector *>(rp);
                        if (H * 2 <= 0xffff) Q6_l2fetch_AP(rp, row_fcfg);
                    }
                    const int full_pairs = nr >> 1;
                    const bool has_odd = (nr & 1) != 0;
                    const int zero_start = (nr + 1) >> 1;
                    HVX_Vector *__restrict rt_base = reinterpret_cast<HVX_Vector *>(
                        vtcm + act_off + size_t(grt) * size_t(k_tiles) * hmx_tile_bytes);
                    for (int k2 = 0; k2 < n_vec64; ++k2) {
                        HVX_Vector *__restrict t0 = rt_base + (2 * k2 + 0) * 16;
                        HVX_Vector *__restrict t1 = rt_base + (2 * k2 + 1) * 16;
                        for (int p = 0; p < full_pairs; ++p) {
                            const HVX_VectorPair w = Q6_W_vshuff_VVR(src_rows[2 * p + 1][k2], src_rows[2 * p][k2], -2);
                            t0[p] = Q6_V_lo_W(w);
                            t1[p] = Q6_V_hi_W(w);
                        }
                        if (has_odd) {
                            const HVX_VectorPair w = Q6_W_vshuff_VVR(zero, src_rows[nr - 1][k2], -2);
                            t0[full_pairs] = Q6_V_lo_W(w);
                            t1[full_pairs] = Q6_V_hi_W(w);
                        }
                        for (int p = zero_start; p < 16; ++p) {
                            t0[p] = zero;
                            t1[p] = zero;
                        }
                    }
                }
            };
            uint64_t tp0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pack_fn) *>(o))(p, ps); }, &pack_fn);
            g_moe_hmx_stats.pack_gu_us += HAP_perf_get_time_us() - tp0;

            // Step 1b: Producer-consumer HMX Gate+Up over all experts in batch
            moe_hmx_prod_state prods[n_prods] = {};
            moe_hmx_gu_slot rslots[moe_hmx_gu_ring_sz] = {};
            unsigned ready = 0, claim = 0, stored = 0;

            const bool cp1 = (chunks_panel == 1);
            const bool gup_pow2 = (gu_panels > 0) && ((gu_panels & (gu_panels - 1)) == 0);
            const unsigned gup_shift = gup_pow2 ? unsigned(__builtin_ctz(unsigned(gu_panels))) : 0u;
            const unsigned gup_mask = unsigned(gu_panels - 1);
            auto chunk_is_up = [&](int64_t g) -> bool {
                return cp1 ? ((unsigned(g) & 1u) != 0u) : (((g / chunks_panel) & 1) != 0);
            };
            auto chunk_bytes_udma = [&](int64_t g) -> uint32_t {
                return chunk_is_up(g) ? u_udma_bytes : g_udma_bytes;
            };
            auto chunk_src = [&](int64_t g) -> const unsigned char * {
                const int64_t ck = cp1 ? 0 : (g % chunks_panel);
                const bool p_is_up = chunk_is_up(g);
                const uint32_t pair_idx = cp1 ? (uint32_t(g) >> 1) : uint32_t(g / (2 * chunks_panel));
                const int bi = b0 + int(gup_pow2 ? (pair_idx >> gup_shift) : (pair_idx / uint32_t(gu_panels)));
                const int64_t p = int64_t(gup_pow2 ? (pair_idx & gup_mask) : (pair_idx % uint32_t(gu_panels)));
                const int64_t row = int64_t(active[bi].expert) * F + p * 32;
                return p_is_up ? (up_stack + row * u_row + ck * u_udma_bytes)
                               : (gate_stack + row * g_row + ck * g_udma_bytes);
            };

            auto help_store = [&](unsigned part) -> bool {
                unsigned t = __atomic_load_n(&claim, __ATOMIC_ACQUIRE);
                if (t >= __atomic_load_n(&ready, __ATOMIC_ACQUIRE)) return false;
                if (!__atomic_compare_exchange_n(&claim, &t, t + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return true;
                const unsigned sl = t % moe_hmx_gu_ring_sz;
                const moe_hmx_gu_slot info = rslots[sl];
                const auto *gt = reinterpret_cast<const HVX_Vector *>(vtcm + ring_off + (sl * 2 + 0) * hmx_tile_bytes);
                const auto *ut = reinterpret_cast<const HVX_Vector *>(vtcm + ring_off + (sl * 2 + 1) * hmx_tile_bytes);
                HVX_Vector *gbuf = reinterpret_cast<HVX_Vector *>(vtcm + silu_gbuf_off + part * 2u * 128u);
                const HVX_Vector mask_even = Q6_Vh_vsplat_R(static_cast<int32_t>(0xfffeu));
                const int32_t nr = s.expert_start[info.expert + 1] - s.expert_start[info.expert];
                const int64_t tile_idx = int64_t(info.g_rt) * gu_panels + int64_t(info.panel);
                float *__restrict dst_tile = reinterpret_cast<float *>(
                    reinterpret_cast<unsigned char *>(s.act) + tile_idx * hmx_tile_bytes);
                const HVX_VectorPred q_all = hvx_pred_all_true();
                const HVX_Vector c_hi_hf = moe_f16_splat(65000.0f), c_lo_hf = moe_f16_splat(-65000.0f);
                const HVX_Vector lo_half_mask = Q6_V_vsplat_R(0x0000ffff);
                const int32_t rem = nr - info.rt * 32;
                const int n_v = rem >= 32 ? 16 : (rem > 0 ? ((rem + 1) >> 1) : 0);
                if (n_v > 0) {
                    // 1x Q6_vgather_ARMVh (64 KB sigmoid LUT) + pure FP16 qf16 SiLU*up -> 2.4x fewer HVX ops.
                    auto launch_gather = [&](int vi, int slot) __attribute__((always_inline)) {
                        const HVX_Vector idx = Q6_V_vand_VV(gt[vi], mask_even);
                        Q6_vgather_ARMVh(gbuf + slot, silu_base, silu_tbl_bytes - 1u, idx);
                    };
                    const int n_full = rem >= 32 ? 16 : (rem >> 1);
                    launch_gather(0, 0);
                    int cur = 0;
                    for (int v = 0; v < n_full; ++v, cur ^= 1) {
                        if (v + 1 < n_v) launch_gather(v + 1, cur ^ 1);
                        const HVX_Vector silu_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(gt[v], gbuf[cur]));
                        const HVX_Vector prod_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(silu_hf, ut[v]));
                        const HVX_Vector res_hf = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(prod_hf, c_lo_hf), c_hi_hf);
                        hvx_store_nt_aligned(dst_tile + v * 32, res_hf, q_all);
                    }
                    if (n_full < n_v) {
                        const HVX_Vector silu_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(gt[n_full], gbuf[cur]));
                        const HVX_Vector prod_hf = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(silu_hf, ut[n_full]));
                        const HVX_Vector res_hf = Q6_V_vand_VV(
                            Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(prod_hf, c_lo_hf), c_hi_hf), lo_half_mask);
                        hvx_store_nt_aligned(dst_tile + n_full * 32, res_hf, q_all);
                    }
                }
                __atomic_store_n(&rslots[sl].busy, 0u, __ATOMIC_RELEASE);
                __atomic_fetch_add(&stored, 1u, __ATOMIC_ACQ_REL);
                return true;
            };

            auto run_fn = [&](unsigned part, unsigned) {
                if (part == 0) {
                    const uint64_t tr_t0 = MOE_TR_PC();
                    bool hvx_locked = false;
                    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
                    if (!hmx_lock()) __builtin_trap();
                    if (hexkl_micro_hmx_setup_acc_read_f16(vtcm, 0)) __builtin_trap();
                    uint32_t w_gate[8], w_up[8];
                    int64_t g = 0;
                    unsigned out_t = 0;
                    // Software-pipeline HMX acc_read probe by 1 task -> eliminates serial HMX pipeline drain per panel.
                    bool has_prev = false;
                    uint32_t prev_probe_dst = 0;
                    unsigned prev_sl = 0, prev_out_t = 0;
                    int32_t prev_exp = 0, prev_p = 0, prev_rt = 0, prev_g_rt = 0;
                    int64_t prev_g0 = 0, prev_g1 = 0;
                    bool has_prev_g = false;
                    auto flush_prev_out = [&]() {
                        if (!has_prev) return;
                        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(vtcm + prev_probe_dst);
                        (void)probe;
                        rslots[prev_sl].expert = prev_exp;
                        rslots[prev_sl].panel = prev_p;
                        rslots[prev_sl].rt = prev_rt;
                        rslots[prev_sl].g_rt = prev_g_rt;
                        __atomic_store_n(&rslots[prev_sl].busy, 1u, __ATOMIC_RELAXED);
                        __atomic_store_n(&ready, prev_out_t, __ATOMIC_RELEASE);
                        has_prev = false;
                    };
                    auto release_prev_chunks = [&]() {
                        if (!has_prev_g) return;
                        for (int64_t gg = prev_g0; gg < prev_g1; ++gg)
                            __atomic_fetch_add(&prods[unsigned(gg % n_prods)].consumed, 1u, __ATOMIC_RELEASE);
                        has_prev_g = false;
                    };
                    for (int bi = b0; bi < b1; ++bi) {
                        const auto &ae = active[bi];
                        for (int64_t p = 0; p < gu_panels; ++p) {
                            for (int64_t ck = 0; ck < chunks_panel; ++ck, ++g) {
                                const unsigned w = unsigned(g % n_prods), idx = unsigned(g / n_prods);
                                if (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                    const uint64_t tw0 = MOE_TR_PC();
                                    while (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                        flush_prev_out();
                                        release_prev_chunks();
                                        const uint64_t th0 = MOE_TR_PC();
                                        const bool hs = help_store(0);
                                        if (!hs) hmx2_spin();
                                    }
                                }
                                w_gate[ck] = wt_off + (w * buffers + (idx % buffers)) * chunk_bytes;
                            }
                            for (int64_t ck = 0; ck < chunks_panel; ++ck, ++g) {
                                const unsigned w = unsigned(g % n_prods), idx = unsigned(g / n_prods);
                                if (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                    const uint64_t tw0 = MOE_TR_PC();
                                    while (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                        flush_prev_out();
                                        release_prev_chunks();
                                        const uint64_t th0 = MOE_TR_PC();
                                        const bool hs = help_store(0);
                                        if (!hs) hmx2_spin();
                                    }
                                }
                                w_up[ck] = wt_off + (w * buffers + (idx % buffers)) * chunk_bytes;
                            }
                            for (int32_t rt = 0; rt < ae.n_rt; ++rt) {
                                const unsigned sl = out_t % moe_hmx_gu_ring_sz;
                                if (has_prev && prev_sl == sl) flush_prev_out();
                                if (__atomic_load_n(&rslots[sl].busy, __ATOMIC_ACQUIRE)) {
                                    const uint64_t trs0 = MOE_TR_PC();
                                    while (__atomic_load_n(&rslots[sl].busy, __ATOMIC_ACQUIRE)) {
                                        flush_prev_out();
                                        const uint64_t th0 = MOE_TR_PC();
                                        const bool hs = help_store(0);
                                        if (!hs) hmx2_spin();
                                    }
                                }
                                const uint32_t x_off = act_off + uint32_t((ae.rt0 + rt) * k_tiles) * hmx_tile_bytes;
                                hexkl_micro_hmx_acc_clear_f16();
                                for (int64_t ck = 0; ck < chunks_panel; ++ck)
                                    for (int64_t dt = 0; dt < chunk_tiles; dt += hmx_deep_tiles) {
                                        const unsigned nt = unsigned(chunk_tiles - dt < hmx_deep_tiles ? (chunk_tiles - dt) : hmx_deep_tiles);
                                        hmx_deep_mm(vtcm + x_off + ck * chunk_bytes + dt * hmx_tile_bytes,
                                                    vtcm + w_gate[ck] + dt * hmx_tile_bytes, nt);
                                    }
                                const uint32_t g_dst = ring_off + (sl * 2 + 0) * hmx_tile_bytes;
                                hexkl_micro_hmx_acc_read_f16(vtcm, 0, g_dst);

                                hexkl_micro_hmx_acc_clear_f16();
                                for (int64_t ck = 0; ck < chunks_panel; ++ck)
                                    for (int64_t dt = 0; dt < chunk_tiles; dt += hmx_deep_tiles) {
                                        const unsigned nt = unsigned(chunk_tiles - dt < hmx_deep_tiles ? (chunk_tiles - dt) : hmx_deep_tiles);
                                        hmx_deep_mm(vtcm + x_off + ck * chunk_bytes + dt * hmx_tile_bytes,
                                                    vtcm + w_up[ck] + dt * hmx_tile_bytes, nt);
                                    }
                                const uint32_t u_dst = ring_off + (sl * 2 + 1) * hmx_tile_bytes;
                                hexkl_micro_hmx_acc_read_f16(vtcm, 0, u_dst);

                                // Previous task is now guaranteed drained behind the new HMX ops -> 0-stall probe.
                                flush_prev_out();
                                if (rt == 0) release_prev_chunks();
                                prev_probe_dst = u_dst;
                                prev_sl = sl;
                                prev_out_t = ++out_t;
                                prev_exp = ae.expert;
                                prev_p = int32_t(p);
                                prev_rt = (ae.slot_off >> 5) + rt;
                                prev_g_rt = ae.g_rt0 + rt;
                                has_prev = true;
                            }
                            release_prev_chunks();
                            prev_g0 = g - 2 * chunks_panel;
                            prev_g1 = g;
                            has_prev_g = true;
                        }
                    }
                    flush_prev_out();
                    release_prev_chunks();
                    hmx_unlock();
                    const uint64_t tt0 = MOE_TR_PC();
                    while (__atomic_load_n(&stored, __ATOMIC_ACQUIRE) < unsigned(total_out_tasks))
                        if (!help_store(0)) hmx2_spin();
                    if (hvx_locked) qurt_hvx_unlock();
                    return;
                }
                const uint64_t tw_t0 = MOE_TR_PC();
                const unsigned w = part - 1;
                udma_ring &ring = g_udma_rings[part];
                unsigned char *stage = vtcm + udma_off + w * u_inflight * udma_unit;
                const int64_t n_my = int64_t(w) < total_chunks ? (total_chunks - int64_t(w) + n_prods - 1) / n_prods : 0;
                udma_descriptor *pend[6] = {};
                for (int64_t i = 0; i < n_my && i < int64_t(u_inflight); ++i) {
                    const int64_t gi = w + i * n_prods;
                    pend[i] = udma_push(ring, chunk_src(gi), stage + i * udma_unit, chunk_bytes_udma(gi));
                }
                for (int64_t i = 0; i < n_my; ++i) {
                    const unsigned idx = unsigned(i);
                    if (idx >= __atomic_load_n(&prods[w].consumed, __ATOMIC_ACQUIRE) + buffers) {
                        const uint64_t tc0 = MOE_TR_PC();
                        while (idx >= __atomic_load_n(&prods[w].consumed, __ATOMIC_ACQUIRE) + buffers) {
                            const uint64_t th0 = MOE_TR_PC();
                            const bool hs = help_store(part);
                            if (!hs) hmx2_spin();
                        }
                    }
                    unsigned char *buf = stage + (i % u_inflight) * udma_unit;
                    const uint64_t tu0 = MOE_TR_PC();
                    udma_wait(pend[i % u_inflight]);
                    const uint64_t td0 = MOE_TR_PC();
                    const int64_t gi = w + i * n_prods;
                    unsigned char *wt_dst = vtcm + wt_off + (w * buffers + (idx % buffers)) * chunk_bytes;
                    if (!chunk_is_up(gi)) {
                        if constexpr (Fg == kq_encoding::q4_k) {
                            moe_dequant_q4k_units_hmx<I8Layout>(buf, g_chunk_units, wt_dst, w);
                        } else {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                            kq_dequantize_units<Fg, I8Layout>(buf, g_chunk_units, wt_dst);
#else
                            kq_dequantize_units<Fg, false>(buf, g_chunk_units, wt_dst);
#endif
                        }
                    } else {
                        if constexpr (Fu == kq_encoding::q4_k) {
                            moe_dequant_q4k_units_hmx<I8Layout>(buf, u_chunk_units, wt_dst, w);
                        } else {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                            kq_dequantize_units<Fu, I8Layout>(buf, u_chunk_units, wt_dst);
#else
                            kq_dequantize_units<Fu, false>(buf, u_chunk_units, wt_dst);
#endif
                        }
                    }
                    if (i + u_inflight < n_my) {
                        const int64_t gn = w + (i + u_inflight) * n_prods;
                        pend[i % u_inflight] = udma_push(ring, chunk_src(gn), buf, chunk_bytes_udma(gn));
                    }
                    __atomic_store_n(&prods[w].produced, idx + 1, __ATOMIC_RELEASE);
                }
                const uint64_t ttail0 = MOE_TR_PC();
                while (__atomic_load_n(&stored, __ATOMIC_ACQUIRE) < unsigned(total_out_tasks))
                    if (!help_store(part)) hmx2_spin();
            };
            uint64_t tgu0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(run_fn) *>(o))(p, ps); }, &run_fn);
            g_moe_hmx_stats.gu_us += HAP_perf_get_time_us() - tgu0;
            b0 = b1;
        }
    }

    // ============ PHASE 2: DOWN (multi-panel UDMA batching + 4-deep delayed HMX probe + VTCM-resident out_rows) ============
    {
        // Flush Phase 1 s.act + invalidate any stale out_rows lines once so init_out / pack_dn / copy_out
        // all stream at 131/111 GB/s (bypass=1) instead of 30 GB/s L2-coherent UDMA.
        bool p2_bypass = false;
        if (T >= 64) {
            uint64_t tf2 = HAP_perf_get_time_us();
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
#if defined(FTT_HEXAGON_W8A8_HMX)
            hmx_w8a8::l2_dirty_clear_all();
            hmx_w8a8::g_ddr_bypass_n = 0u;
#endif
            p2_bypass = true;
            g_moe_hmx_stats.pack_dn_us += HAP_perf_get_time_us() - tf2;
        }
        using dfmt = kq_format<Fd>;
        const int64_t k_tiles = F / 32;                   // 16 for F=512
        const int64_t units_panel = F / kq_unit_k<Fd>();  // 2 for Q4_K/Q5_K, 1 for Q6_K (F=512)
        const int64_t dn_panels = H / 32;                 // 64 for H=2048
        const int64_t chunk_units = units_panel > 4 ? 4 : units_panel;
        const int64_t chunks_panel = units_panel / chunk_units;         // 1 chunk/panel.
        // Batch 4 contiguous panels (36 KB Q4_K / 53.7 KB Q6_K <= 64 KB UDMA) when chunks_panel == 1.
        const int64_t panel_batch = (chunks_panel == 1 && (dn_panels & 3) == 0 && units_panel <= 2 && 4 * chunk_units * dfmt::unit_bytes <= 0xffff)
            ? 4 : ((chunks_panel == 1 && (dn_panels & 1) == 0 && units_panel <= 2 && 2 * chunk_units * dfmt::unit_bytes <= 0xffff) ? 2 : 1);
        const int64_t batch_units = chunk_units * panel_batch;
        const int64_t chunk_tiles = chunk_units * dfmt::unit_tiles;     // 16 tiles per panel (F=512)
        const uint32_t panel_vtcm_bytes = uint32_t(chunk_tiles * hmx_tile_bytes);
        const uint32_t chunk_bytes = uint32_t(batch_units * dfmt::unit_tiles * hmx_tile_bytes);
        const uint32_t udma_unit = uint32_t(batch_units * dfmt::unit_bytes);
        const int64_t down_row = kq_row_bytes<Fd>(F);

        const unsigned def_buffers = (panel_batch == 4) ? 3u : ((panel_batch == 2) ? 4u : 6u);
        const unsigned def_u_inflight = (panel_batch == 4) ? 4u : 6u;
        const unsigned def_dn_q_sz = moe_hmx_dn_q_sz;
        unsigned buffers = def_buffers;
        unsigned u_inflight = def_u_inflight;
        unsigned dn_q_sz = def_dn_q_sz;
        constexpr unsigned n_dn_owners = pool_parts;  // 8 disjoint column-group queues + lock-free dynamic stealing across all workers.
        const int64_t total_dn_groups = dn_panels / panel_batch;
        int32_t max_e_rt = 1;
        for (int i = 0; i < n_active; ++i)
            if (active[i].n_rt > max_e_rt) max_e_rt = active[i].n_rt;
        const uint64_t min_act_pref = uint64_t(max_e_rt > 32 ? max_e_rt : 32) * uint64_t(k_tiles) * hmx_tile_bytes;
        const uint64_t min_act_need = uint64_t(max_e_rt > 16 ? max_e_rt : 16) * uint64_t(k_tiles) * hmx_tile_bytes;
        auto calc_fixed = [&](unsigned b, unsigned u, unsigned qsz) -> uint32_t {
            const uint32_t qb = n_dn_owners * qsz * hmx_tile_bytes;
            const uint32_t wb = n_prods * b * chunk_bytes;
            const uint32_t ub = (n_prods * u * udma_unit + 2047u) & ~2047u;
            return config + qb + wb + ub + 4096u;
        };
        const uint32_t def_fixed = calc_fixed(def_buffers, def_u_inflight, def_dn_q_sz);
        const uint32_t fixed_u4 = calc_fixed(2u, 4u, 32u);
        const uint32_t fixed_u2 = calc_fixed(2u, 2u, 32u);
        // Column-slice Phase 2 along H (n_h_slices = 1, 2, 4, 8) whenever T*H*4 exceeds VTCM (e.g. PF1024/PF2048):
        // keeps out_vtcm 100% FP32 in VTCM (0 DDR scatter-add) while reading down_stack weights strictly ONCE.
        int64_t n_h_slices = 1;
        bool out_in_vtcm = false;
        uint32_t base_fixed = def_fixed;
        uint32_t out_bytes = uint32_t((uint64_t(T) * uint64_t(H) * 4u + 2047u) & ~uint64_t(2047u));
        for (int64_t ns = 1; ns <= 8 && !out_in_vtcm; ns <<= 1) {
            if (ns > 1 && (total_dn_groups % ns) != 0) continue;
            const int64_t sh = H / ns;
            const uint32_t sob = uint32_t((uint64_t(T) * uint64_t(sh) * 4u + 2047u) & ~uint64_t(2047u));
            if (uint64_t(def_fixed) + uint64_t(sob) + min_act_pref <= hmx_vtcm_bytes) {
                n_h_slices = ns; out_bytes = sob;
                buffers = def_buffers; u_inflight = def_u_inflight; dn_q_sz = def_dn_q_sz; base_fixed = def_fixed;
                out_in_vtcm = true;
            } else if (32u >= unsigned(panel_batch) * 8u
                       && uint64_t(fixed_u4) + uint64_t(sob) + min_act_need <= hmx_vtcm_bytes) {
                n_h_slices = ns; out_bytes = sob;
                buffers = 2u; u_inflight = 4u; dn_q_sz = 32u; base_fixed = fixed_u4;
                out_in_vtcm = true;
            } else if (32u >= unsigned(panel_batch) * 8u
                       && uint64_t(fixed_u2) + uint64_t(sob) + min_act_need <= hmx_vtcm_bytes) {
                n_h_slices = ns; out_bytes = sob;
                buffers = 2u; u_inflight = 2u; dn_q_sz = 32u; base_fixed = fixed_u2;
                out_in_vtcm = true;
            }
        }
        const uint32_t q_bytes = n_dn_owners * dn_q_sz * hmx_tile_bytes;
        const uint32_t wt_bytes = n_prods * buffers * chunk_bytes;
        const uint32_t udma_bytes = (n_prods * u_inflight * udma_unit + 2047u) & ~2047u;
        const uint32_t fixed_non_act = base_fixed + (out_in_vtcm ? out_bytes : 0u);
        if (fixed_non_act + uint32_t(k_tiles * hmx_tile_bytes) > hmx_vtcm_bytes) {
            release_vtcm();
            return false;
        }
        int32_t max_batch_rt = int32_t((hmx_vtcm_bytes - fixed_non_act) / uint32_t(k_tiles * hmx_tile_bytes));
        if (max_batch_rt > 64) max_batch_rt = 64;

        uint32_t off = config;
        const uint32_t act_off = off; off += uint32_t(max_batch_rt) * uint32_t(k_tiles) * hmx_tile_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t q_off = off; off += q_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t wt_off = off; off += wt_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t udma_off = off; off += udma_bytes;
        off = (off + 2047u) & ~2047u;
        float *const out_vtcm = out_in_vtcm ? reinterpret_cast<float *>(vtcm + off) : nullptr;
        const int64_t slice_dn_groups = total_dn_groups / n_h_slices;
        const int64_t slice_H = H / n_h_slices;
        bool contig_out_any = out_in_vtcm && (T >= 64) && (uint64_t(H) * 4ull <= 0xffffu);
        if (contig_out_any) {
            for (int64_t t = 1; t < T; ++t) {
                if (out_rows[t] != out_rows[0] + t * H) { contig_out_any = false; break; }
            }
        }
        const bool contig_out = contig_out_any && (n_h_slices == 1) && (uint64_t(H) * 4ull * 4ull <= 0xffffu);
        alignas(64) static uint32_t s_dn_inv_pair[1024 * 16];

        for (int64_t hs = 0; hs < n_h_slices; ++hs) {
            const int64_t grp_start = hs * slice_dn_groups;
            const int64_t col_base = hs * slice_H;
        // Initialize output accumulator (in VTCM if out_in_vtcm, else directly in out_rows) with gated shared expert
        {
            const float *const shared_base = s.shared_in();
            const uint64_t sh_row_bytes = uint64_t(slice_H) * 4u;
            const bool init_udma = out_in_vtcm && (T >= 64) && (uint64_t(H) * 4ull <= 0xffffu)
                && (4ull * sh_row_bytes <= 0xffffu)
                && (uint64_t(pool_parts) * 2ull * 4ull * sh_row_bytes <= uint64_t(wt_bytes));
            auto init_fn = [&](unsigned part, unsigned parts) {
                const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                if (t0 >= t1) return;
                const int nv = int(slice_H / 32);
                if (init_udma) {
                    const uint64_t blk_bytes = 4ull * sh_row_bytes;
                    unsigned char *const stg_base = vtcm + wt_off + uint64_t(part) * 2ull * blk_bytes;
                    float *const stg[2] = {
                        reinterpret_cast<float *>(stg_base),
                        reinterpret_cast<float *>(stg_base + blk_bytes),
                    };
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *pend[2] = {nullptr, nullptr};
                    auto push_blk = [&](int64_t tb, unsigned b) {
                        const int64_t cnt = (tb + 4 <= t1) ? 4 : (t1 - tb);
                        if (n_h_slices == 1)
                            pend[b] = p2_bypass
                                ? udma_push(ring, shared_base + tb * H, stg[b], unsigned(cnt * sh_row_bytes))
                                : udma_push_l2(ring, shared_base + tb * H, stg[b], unsigned(cnt * sh_row_bytes));
                        else
                            pend[b] = moe_udma_push_2d_l2(ring, shared_base + tb * H + col_base, stg[b],
                                                          unsigned(sh_row_bytes), unsigned(cnt),
                                                          unsigned(H * 4), unsigned(sh_row_bytes), p2_bypass);
                    };
                    push_blk(t0, 0);
                    unsigned b = 0;
                    for (int64_t tb = t0; tb < t1; tb += 4, b ^= 1u) {
                        if (tb + 4 < t1) push_blk(tb + 4, b ^ 1u);
                        udma_wait(pend[b]);
                        const int64_t cnt = (tb + 4 <= t1) ? 4 : (t1 - tb);
                        for (int64_t r = 0; r < cnt; ++r) {
                            const HVX_Vector ws = hvx_splat_sf(s.shared_weight[tb + r]);
                            const HVX_Vector *__restrict sv = reinterpret_cast<const HVX_Vector *>(stg[b] + r * slice_H);
                            HVX_Vector *__restrict dv = reinterpret_cast<HVX_Vector *>(out_vtcm + (tb + r) * slice_H);
                            for (int i = 0; i < nv; i += 2) {
                                dv[i + 0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws, sv[i + 0]));
                                dv[i + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws, sv[i + 1]));
                            }
                        }
                    }
                    return;
                }
                const uint64_t rbytes = uint64_t(slice_H) * 4u;
                const uint64_t fcfg = (rbytes << 32) | (rbytes << 16) | 1u;
                if (t0 < t1 && rbytes <= 0xffff) Q6_l2fetch_AP(const_cast<float *>(shared_base + t0 * H + col_base), fcfg);
                if (t0 + 1 < t1 && rbytes <= 0xffff) Q6_l2fetch_AP(const_cast<float *>(shared_base + (t0 + 1) * H + col_base), fcfg);
                for (int64_t t = t0; t < t1; ++t) {
                    if (t + 2 < t1 && rbytes <= 0xffff) Q6_l2fetch_AP(const_cast<float *>(shared_base + (t + 2) * H + col_base), fcfg);
                    const HVX_Vector ws = hvx_splat_sf(s.shared_weight[t]);
                    float *__restrict dst = out_in_vtcm ? (out_vtcm + t * slice_H) : (out_rows[t] + col_base);
                    const float *__restrict src = shared_base + t * H + col_base;
                    if (!((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 127)) {
                        const HVX_Vector *__restrict sv = reinterpret_cast<const HVX_Vector *>(src);
                        HVX_Vector *__restrict dv = reinterpret_cast<HVX_Vector *>(dst);
                        for (int i = 0; i < nv; i += 2) {
                            dv[i + 0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws, sv[i + 0]));
                            dv[i + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws, sv[i + 1]));
                        }
                    } else {
                        for (int i = 0; i < nv; ++i)
                            *reinterpret_cast<HVX_UVector *>(dst + i * 32) =
                                Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws, *reinterpret_cast<const HVX_UVector *>(src + i * 32)));
                    }
                }
            };
            uint64_t ti0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(init_fn) *>(o))(p, ps); }, &init_fn);
            g_moe_hmx_stats.init_us += HAP_perf_get_time_us() - ti0;
        }

        static unsigned s_act_ready[4096];
        const bool stream = total_rt_all <= 4096 && max_e_rt <= max_batch_rt;
        const int64_t act_cap = max_batch_rt;  // row tiles of the activation ring
        for (int b0 = 0; b0 < n_active;) {
            int b1 = b0, tot_rt = 0;
            if (stream) {
                for (; b1 < n_active; ++b1) active[b1].rt0 = active[b1].g_rt0;
                tot_rt = total_rt_all;
                memset(s_act_ready, 0, size_t(total_rt_all) * sizeof(s_act_ready[0]));
            } else while (b1 < n_active) {
                if (tot_rt > 0 && tot_rt + active[b1].n_rt > max_batch_rt) break;
                if (active[b1].n_rt > max_batch_rt) { release_vtcm(); return false; }
                active[b1].rt0 = tot_rt;
                tot_rt += active[b1].n_rt;
                ++b1;
            }
            const int b_cnt = b1 - b0;
            const int64_t dn_groups = slice_dn_groups;
            const int64_t total_chunks = int64_t(b_cnt) * dn_groups * chunks_panel;

            // Step 2a: Direct 4-deep 32 KB linear UDMA of pre-packed FP16 HMX tiles straight into vtcm + act_off,
            // followed by ultra-fast in-place VTCM FP16 row_amax & conditional scaling (only when |act| > 16.0).
            const uint64_t rt_bytes = uint64_t(k_tiles) * hmx_tile_bytes;  // 32 KB for F=512
            const unsigned char *const batch_act_src =
                reinterpret_cast<const unsigned char *>(s.act) + size_t(active[b0].g_rt0) * size_t(rt_bytes);
                auto push_rt = [&](udma_ring &ring, int64_t grt) -> udma_descriptor * {
                    const unsigned char *src = batch_act_src + size_t(grt) * size_t(rt_bytes);
                    unsigned char *dst = vtcm + act_off + size_t(grt % act_cap) * size_t(rt_bytes);
                    if (rt_bytes <= 0xffffu)
                        return p2_bypass ? udma_push(ring, src, dst, unsigned(rt_bytes))
                                         : udma_push_l2(ring, src, dst, unsigned(rt_bytes));
                    udma_descriptor *last = nullptr;
                    for (uint64_t off_b = 0; off_b < rt_bytes; off_b += 32768u) {
                        const uint64_t sz = (rt_bytes - off_b < 32768u) ? (rt_bytes - off_b) : 32768u;
                        last = p2_bypass ? udma_push(ring, src + off_b, dst + off_b, unsigned(sz))
                                         : udma_push_l2(ring, src + off_b, dst + off_b, unsigned(sz));
                    }
                    return last;
                };
            const HVX_Vector abs16 = Q6_Vh_vsplat_R(0x7fff);
            const int kt_n = int(k_tiles);
            // Row tile grt is in VTCM: scale the rows whose |act| would overflow FP16.
            auto finish_rt = [&](int64_t grt, int &cur_bi) {
                    while (cur_bi + 1 < b1 && active[cur_bi + 1].rt0 <= grt) ++cur_bi;
                    while (cur_bi > b0 && active[cur_bi].rt0 > grt) --cur_bi;
                    const auto &ae = active[cur_bi];
                    const int32_t row_base = int32_t(grt - ae.rt0) * 32;
                    const int32_t nr = (ae.n_rows - row_base < 32) ? (ae.n_rows - row_base) : 32;
                    const int32_t *slots_e = s.expert_slots + s.expert_start[ae.expert] + ae.slot_off + row_base;
                    HVX_Vector *__restrict grt_base = reinterpret_cast<HVX_Vector *>(
                        vtcm + act_off + size_t(grt % act_cap) * size_t(rt_bytes));
                    const int n_pairs = (nr + 1) >> 1;
                    if (n_pairs < 16) {
                        const HVX_Vector zv = Q6_V_vzero();
                        for (int kt_z = 0; kt_z < kt_n; ++kt_z) {
                            HVX_Vector *__restrict tz = grt_base + kt_z * 16;
                            for (int pz = n_pairs; pz < 16; ++pz) tz[pz] = zv;
                        }
                    }
                    const int64_t g_rt = int64_t(ae.g_rt0) + (grt - ae.rt0);
                    const bool use_cached_inv = (n_h_slices > 1) && (g_rt < 1024);
                    if (hs > 0 && use_cached_inv) {
                        const uint32_t *inv_row = s_dn_inv_pair + g_rt * 16;
                        for (int p = 0; p < n_pairs; ++p) {
                            const uint32_t inv_u32 = inv_row[p];
                            if (inv_u32) {
                                HVX_Vector *__restrict dst_base = grt_base + p;
                                const HVX_Vector inv_v = Q6_V_vsplat_R(int32_t(inv_u32));
                                for (int kt_s = 0; kt_s < kt_n; ++kt_s)
                                    dst_base[kt_s * 16] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(dst_base[kt_s * 16], inv_v));
                            }
                        }
                        return;
                    }
                    for (int p = 0; p < n_pairs; ++p) {
                        HVX_Vector *__restrict dst_base = grt_base + p;
                        HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero();
                        int kt = 0;
                        for (; kt + 1 < kt_n; kt += 2) {
                            mx0 = Q6_Vh_vmax_VhVh(mx0, Q6_V_vand_VV(dst_base[(kt + 0) * 16], abs16));
                            mx1 = Q6_Vh_vmax_VhVh(mx1, Q6_V_vand_VV(dst_base[(kt + 1) * 16], abs16));
                        }
                        if (kt < kt_n) mx0 = Q6_Vh_vmax_VhVh(mx0, Q6_V_vand_VV(dst_base[kt * 16], abs16));
                        HVX_Vector mx = Q6_Vh_vmax_VhVh(mx0, mx1);
                        for (int sh = 64; sh >= 4; sh >>= 1) mx = Q6_Vh_vmax_VhVh(mx, Q6_V_vror_VR(mx, sh));
                        const uint32_t pair_bits = uint32_t(Q6_R_vextract_VR(mx, 0));
                        const uint16_t h0_bits = uint16_t(pair_bits & 0xffffu);
                        const uint16_t h1_bits = uint16_t(pair_bits >> 16);
                        const bool scale0 = (h0_bits > 0x4c00u);
                        const bool scale1 = (2 * p + 1 < nr) && (h1_bits > 0x4c00u);
                        uint32_t inv_u32 = 0u;
                        if (scale0 || scale1) {
                            uint16_t inv0_u = 0x3c00u, inv1_u = 0x3c00u;
                            if (scale0) {
                                _Float16 h0; memcpy(&h0, &h0_bits, 2);
                                const float sc0 = float(h0) * (1.0f / 16.0f);
                                if (hs == 0) s.slot_weight[slots_e[2 * p + 0]] *= sc0;
                                const _Float16 ih0 = static_cast<_Float16>(1.0f / sc0);
                                memcpy(&inv0_u, &ih0, 2);
                            }
                            if (scale1) {
                                _Float16 h1; memcpy(&h1, &h1_bits, 2);
                                const float sc1 = float(h1) * (1.0f / 16.0f);
                                if (hs == 0) s.slot_weight[slots_e[2 * p + 1]] *= sc1;
                                const _Float16 ih1 = static_cast<_Float16>(1.0f / sc1);
                                memcpy(&inv1_u, &ih1, 2);
                            }
                            inv_u32 = uint32_t(inv0_u) | (uint32_t(inv1_u) << 16);
                            const HVX_Vector inv_v = Q6_V_vsplat_R(int32_t(inv_u32));
                            for (int kt_s = 0; kt_s < kt_n; ++kt_s)
                                dst_base[kt_s * 16] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(dst_base[kt_s * 16], inv_v));
                        }
                        if (hs == 0 && use_cached_inv) s_dn_inv_pair[g_rt * 16 + p] = inv_u32;
                    }
            };
            auto pack_fn = [&](unsigned part, unsigned parts) {
                const int64_t rt0 = int64_t(tot_rt) * part / parts;
                const int64_t rt1 = int64_t(tot_rt) * (part + 1) / parts;
                udma_ring &ring = g_udma_rings[part];
                constexpr int64_t U_DEEP = 4;
                udma_descriptor *pend[U_DEEP] = {};
                for (int64_t i = 0; i < U_DEEP && rt0 + i < rt1; ++i) pend[i] = push_rt(ring, rt0 + i);
                int cur_bi = b0;
                for (int64_t grt = rt0; grt < rt1; ++grt) {
                    const unsigned slot = unsigned((grt - rt0) & (U_DEEP - 1));
                    udma_wait(pend[slot]);
                    if (grt + U_DEEP < rt1) pend[slot] = push_rt(ring, grt + U_DEEP);
                    finish_rt(grt, cur_bi);
                }
            };
            // The stream's loads: a worker claims the next row tile once its ring slot is free (act_free: every tile
            // below it has been multiplied) and keeps one more transfer in flight.
            unsigned act_claim = 0, act_free = 0;
            struct act_worker { int64_t grt[2]; udma_descriptor *d[2]; int n, bi; } act_w[pool_parts] = {};
            auto load_act = [&](unsigned part) -> bool {
                act_worker &a = act_w[part];
                while (a.n < 2) {
                    unsigned c = __atomic_load_n(&act_claim, __ATOMIC_ACQUIRE);
                    if (c >= unsigned(tot_rt) || c >= __atomic_load_n(&act_free, __ATOMIC_ACQUIRE) + unsigned(act_cap)) break;
                    if (!__atomic_compare_exchange_n(&act_claim, &c, c + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
                    a.grt[a.n] = c;
                    a.d[a.n++] = push_rt(g_udma_rings[part], c);
                }
                if (a.n == 0) return false;
                udma_wait(a.d[0]);
                const int64_t grt = a.grt[0];
                finish_rt(grt, a.bi);
                __atomic_store_n(&s_act_ready[grt], 1u, __ATOMIC_RELEASE);
                a.grt[0] = a.grt[1]; a.d[0] = a.d[1]; --a.n;
                return true;
            };
            uint64_t tp0 = HAP_perf_get_time_us();
            if (!stream) parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pack_fn) *>(o))(p, ps); }, &pack_fn);
            g_moe_hmx_stats.pack_dn_us += HAP_perf_get_time_us() - tp0;

            moe_hmx_prod_state prods[n_prods] = {};
            moe_hmx_dn_queue queues[n_dn_owners] = {};
            unsigned hmx_done = 0;

            const bool dn_cp1 = (chunks_panel == 1);
            const bool dng_pow2 = (dn_groups > 0) && ((dn_groups & (dn_groups - 1)) == 0);
            const unsigned dng_shift = dng_pow2 ? unsigned(__builtin_ctz(unsigned(dn_groups))) : 0u;
            const unsigned dng_mask = unsigned(dn_groups - 1);
            auto chunk_src = [&](int64_t g) -> const unsigned char * {
                const int64_t ck = dn_cp1 ? 0 : (g % chunks_panel);
                const uint32_t grp = dn_cp1 ? uint32_t(g) : uint32_t(g / chunks_panel);
                const int bi = b0 + int(dng_pow2 ? (grp >> dng_shift) : (grp / uint32_t(dn_groups)));
                const int64_t p = (grp_start + int64_t(dng_pow2 ? (grp & dng_mask) : (grp % uint32_t(dn_groups)))) * panel_batch;
                return down_stack + (int64_t(active[bi].expert) * H + p * 32) * down_row + ck * udma_unit;
            };

            // Fast token lookup from slot index: avoids 131,072 software __divdi3 calls per layer.
            const bool k_is_pow2 = (K > 0) && ((K & (K - 1)) == 0);
            const int k_shift = k_is_pow2 ? __builtin_ctz(unsigned(K)) : 0;
            auto slot_tok = [&](int32_t sl_idx) -> int64_t {
                return k_is_pow2 ? int64_t(uint32_t(sl_idx) >> k_shift) : int64_t(sl_idx / K);
            };
            auto f32_bits = [](float v) -> int32_t { int32_t b; memcpy(&b, &v, 4); return b; };
            const unsigned q_cap = dn_q_sz / unsigned(panel_batch);
            auto acc_pair_vtcm = [](HVX_Vector *__restrict o, HVX_Vector x0, HVX_Vector x1, float w_val, int32_t w_bits) __attribute__((always_inline)) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                (void)w_val;
                const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfRsf(x0, w_bits);
                const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfRsf(x1, w_bits);
#else
                (void)w_bits;
                const HVX_Vector wv = hvx_f32(w_val);
                const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(x0, wv);
                const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(x1, wv);
#endif
                o[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, o[0]));
                o[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, o[1]));
            };
            auto acc_quad_vtcm = [](HVX_Vector *__restrict o, HVX_Vector x0, HVX_Vector x1, HVX_Vector x2, HVX_Vector x3, float w_val, int32_t w_bits) __attribute__((always_inline)) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                (void)w_val;
                const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfRsf(x0, w_bits);
                const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfRsf(x1, w_bits);
                const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfRsf(x2, w_bits);
                const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfRsf(x3, w_bits);
#else
                (void)w_bits;
                const HVX_Vector wv = hvx_f32(w_val);
                const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(x0, wv);
                const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(x1, wv);
                const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(x2, wv);
                const HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(x3, wv);
#endif
                o[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p0, o[0]));
                o[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p1, o[1]));
                o[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p2, o[2]));
                o[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(p3, o[3]));
            };
            auto drain_one = [&](unsigned w) -> bool {
                moe_hmx_dn_queue &q = queues[w];
                const unsigned tail = q.tail;
                if (tail >= __atomic_load_n(&q.head, __ATOMIC_ACQUIRE)) return false;
                const unsigned sl = tail % q_cap;
                const moe_hmx_dn_item it = q.items[sl];
                const auto *__restrict tile0 = reinterpret_cast<const HVX_Vector *>(
                    vtcm + q_off + (w * dn_q_sz + sl * unsigned(panel_batch)) * hmx_tile_bytes);
                const int32_t *__restrict slots_e = s.expert_slots + s.expert_start[it.expert];
                const int32_t nr = s.expert_start[it.expert + 1] - s.expert_start[it.expert];
                const int64_t col_off = int64_t(it.panel) * 32;
                const int64_t col_off_vtcm = col_off - col_base;
                if (panel_batch == 4) {
                    const auto *__restrict tile1 = tile0 + 16;
                    const auto *__restrict tile2 = tile0 + 32;
                    const auto *__restrict tile3 = tile0 + 48;
                    if (out_in_vtcm) {
                        float *const base_o = out_vtcm + col_off_vtcm;
                        for (int v = 0; v < 16; ++v) {
                            const int32_t r0 = it.rt * 32 + 2 * v;
                            if (r0 >= nr) break;
                            const HVX_VectorPair sf0 = Q6_Wsf_vcvt_Vhf(tile0[v]);
                            const HVX_VectorPair sf1 = Q6_Wsf_vcvt_Vhf(tile1[v]);
                            const HVX_VectorPair sf2 = Q6_Wsf_vcvt_Vhf(tile2[v]);
                            const HVX_VectorPair sf3 = Q6_Wsf_vcvt_Vhf(tile3[v]);
                            {
                                const int32_t sl0 = slots_e[r0];
                                const float w0 = s.slot_weight[sl0];
                                HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base_o + slot_tok(sl0) * slice_H);
                                acc_quad_vtcm(o, Q6_V_lo_W(sf0), Q6_V_lo_W(sf1), Q6_V_lo_W(sf2), Q6_V_lo_W(sf3), w0, f32_bits(w0));
                            }
                            if (r0 + 1 < nr) {
                                const int32_t sl1 = slots_e[r0 + 1];
                                const float w1 = s.slot_weight[sl1];
                                HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base_o + slot_tok(sl1) * slice_H);
                                acc_quad_vtcm(o, Q6_V_hi_W(sf0), Q6_V_hi_W(sf1), Q6_V_hi_W(sf2), Q6_V_hi_W(sf3), w1, f32_bits(w1));
                            }
                        }
                    } else {
                        for (int v = 0; v < 16; ++v) {
                            const int32_t r0 = it.rt * 32 + 2 * v;
                            if (r0 >= nr) break;
                            const HVX_VectorPair sf0 = Q6_Wsf_vcvt_Vhf(tile0[v]);
                            const HVX_VectorPair sf1 = Q6_Wsf_vcvt_Vhf(tile1[v]);
                            const HVX_VectorPair sf2 = Q6_Wsf_vcvt_Vhf(tile2[v]);
                            const HVX_VectorPair sf3 = Q6_Wsf_vcvt_Vhf(tile3[v]);
                            {
                                const int32_t sl0 = slots_e[r0];
                                const HVX_Vector wv = hvx_f32(s.slot_weight[sl0]);
                                HVX_UVector *o = reinterpret_cast<HVX_UVector *>(out_rows[slot_tok(sl0)] + col_off);
                                o[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf0), wv), o[0]));
                                o[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf1), wv), o[1]));
                                o[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf2), wv), o[2]));
                                o[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf3), wv), o[3]));
                            }
                            if (r0 + 1 < nr) {
                                const int32_t sl1 = slots_e[r0 + 1];
                                const HVX_Vector wv = hvx_f32(s.slot_weight[sl1]);
                                HVX_UVector *o = reinterpret_cast<HVX_UVector *>(out_rows[slot_tok(sl1)] + col_off);
                                o[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf0), wv), o[0]));
                                o[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf1), wv), o[1]));
                                o[2] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf2), wv), o[2]));
                                o[3] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf3), wv), o[3]));
                            }
                        }
                    }
                } else if (panel_batch == 2) {
                    const auto *__restrict tile1 = tile0 + 16;
                    if (out_in_vtcm) {
                        float *const base_o = out_vtcm + col_off_vtcm;
                        for (int v = 0; v < 16; ++v) {
                            const int32_t r0 = it.rt * 32 + 2 * v;
                            if (r0 >= nr) break;
                            const HVX_VectorPair sf0 = Q6_Wsf_vcvt_Vhf(tile0[v]);
                            const HVX_VectorPair sf1 = Q6_Wsf_vcvt_Vhf(tile1[v]);
                            {
                                const int32_t sl0 = slots_e[r0];
                                const float w0 = s.slot_weight[sl0];
                                HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base_o + slot_tok(sl0) * slice_H);
                                acc_pair_vtcm(o, Q6_V_lo_W(sf0), Q6_V_lo_W(sf1), w0, f32_bits(w0));
                            }
                            if (r0 + 1 < nr) {
                                const int32_t sl1 = slots_e[r0 + 1];
                                const float w1 = s.slot_weight[sl1];
                                HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base_o + slot_tok(sl1) * slice_H);
                                acc_pair_vtcm(o, Q6_V_hi_W(sf0), Q6_V_hi_W(sf1), w1, f32_bits(w1));
                            }
                        }
                    } else {
                        for (int v = 0; v < 16; ++v) {
                            const int32_t r0 = it.rt * 32 + 2 * v;
                            if (r0 >= nr) break;
                            const HVX_VectorPair sf0 = Q6_Wsf_vcvt_Vhf(tile0[v]);
                            const HVX_VectorPair sf1 = Q6_Wsf_vcvt_Vhf(tile1[v]);
                            {
                                const int32_t sl0 = slots_e[r0];
                                const float w0 = s.slot_weight[sl0];
                                HVX_UVector *o = reinterpret_cast<HVX_UVector *>(out_rows[slot_tok(sl0)] + col_off);
                                const HVX_Vector wv = hvx_f32(w0);
                                o[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf0), wv), o[0]));
                                o[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf1), wv), o[1]));
                            }
                            if (r0 + 1 < nr) {
                                const int32_t sl1 = slots_e[r0 + 1];
                                const float w1 = s.slot_weight[sl1];
                                HVX_UVector *o = reinterpret_cast<HVX_UVector *>(out_rows[slot_tok(sl1)] + col_off);
                                const HVX_Vector wv = hvx_f32(w1);
                                o[0] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf0), wv), o[0]));
                                o[1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf1), wv), o[1]));
                            }
                        }
                    }
                } else if (out_in_vtcm) {
                    float *const base_o = out_vtcm + col_off_vtcm;
                    for (int v = 0; v < 16; ++v) {
                        const int32_t r0 = it.rt * 32 + 2 * v;
                        if (r0 >= nr) break;
                        const HVX_VectorPair sf = Q6_Wsf_vcvt_Vhf(tile0[v]);
                        {
                            const int32_t sl0 = slots_e[r0];
                            HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base_o + slot_tok(sl0) * slice_H);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                            *o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(sf), f32_bits(s.slot_weight[sl0])), *o));
#else
                            *o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf), hvx_f32(s.slot_weight[sl0])), *o));
#endif
                        }
                        if (r0 + 1 < nr) {
                            const int32_t sl1 = slots_e[r0 + 1];
                            HVX_Vector *o = reinterpret_cast<HVX_Vector *>(base_o + slot_tok(sl1) * slice_H);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                            *o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfRsf(Q6_V_hi_W(sf), f32_bits(s.slot_weight[sl1])), *o));
#else
                            *o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf), hvx_f32(s.slot_weight[sl1])), *o));
#endif
                        }
                    }
                } else {
                    for (int v = 0; v < 16; ++v) {
                        const int32_t r0 = it.rt * 32 + 2 * v;
                        if (r0 >= nr) break;
                        const HVX_VectorPair sf = Q6_Wsf_vcvt_Vhf(tile0[v]);
                        {
                            const int32_t sl0 = slots_e[r0];
                            HVX_UVector *o = reinterpret_cast<HVX_UVector *>(out_rows[slot_tok(sl0)] + col_off);
                            *o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(sf), hvx_f32(s.slot_weight[sl0])), *o));
                        }
                        if (r0 + 1 < nr) {
                            const int32_t sl1 = slots_e[r0 + 1];
                            HVX_UVector *o = reinterpret_cast<HVX_UVector *>(out_rows[slot_tok(sl1)] + col_off);
                            *o = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                                Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(sf), hvx_f32(s.slot_weight[sl1])), *o));
                        }
                    }
                }
                __atomic_store_n(&q.tail, tail + 1, __ATOMIC_RELEASE);
                return true;
            };

            auto drain_any = [&](unsigned pref) -> bool {
                for (unsigned k = 0; k < n_dn_owners; ++k) {
                    const unsigned qi = (pref + k) % n_dn_owners;
                    moe_hmx_dn_queue &q = queues[qi];
                    if (__atomic_load_n(&q.tail, __ATOMIC_ACQUIRE) >= __atomic_load_n(&q.head, __ATOMIC_ACQUIRE)) continue;
                    unsigned zero_u = 0u;
                    if (!__atomic_compare_exchange_n(&q.busy, &zero_u, 1u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) continue;
                    const bool did = drain_one(qi);
                    __atomic_store_n(&q.busy, 0u, __ATOMIC_RELEASE);
                    if (did) return true;
                }
                return false;
            };
            auto any_q_pending = [&]() -> bool {
                for (unsigned qi = 0; qi < n_dn_owners; ++qi)
                    if (__atomic_load_n(&queues[qi].tail, __ATOMIC_ACQUIRE) < __atomic_load_n(&queues[qi].head, __ATOMIC_ACQUIRE))
                        return true;
                return false;
            };

            auto run_fn = [&](unsigned part, unsigned) {
                if (part == 0) {
                    const uint64_t tr_t0 = MOE_TR_PC();
                    bool hvx_locked = false;
                    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
                    if (!hmx_lock()) __builtin_trap();
                    if (hexkl_micro_hmx_setup_acc_read_f16(vtcm, 0)) __builtin_trap();
                    uint32_t w_off[8];
                    int64_t g = 0;
                    // 4-slot delayed HMX probe FIFO + paired-panel ownership: halves probes & queue atomics.
                    constexpr unsigned DN_DELAY = 4;
                    struct dn_pend_entry {
                        uint32_t dst;
                        unsigned ow, sl, head_next;
                        moe_hmx_dn_item item;
                        int64_t rel_g0, rel_g1;
                        unsigned act_rel;  // row tiles below it are no longer read
                    };
                    dn_pend_entry pfifo[DN_DELAY] = {};
                    unsigned pf_head = 0, pf_tail = 0;
                    unsigned local_head[n_dn_owners] = {};
                    auto pop_one_dn = [&]() {
                        if (pf_tail >= pf_head) return;
                        const dn_pend_entry &e = pfifo[pf_tail++ % DN_DELAY];
                        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(vtcm + e.dst);
                        (void)probe;
                        queues[e.ow].items[e.sl] = e.item;
                        __atomic_store_n(&queues[e.ow].head, e.head_next, __ATOMIC_RELEASE);
                        for (int64_t gg = e.rel_g0; gg < e.rel_g1; ++gg)
                            __atomic_fetch_add(&prods[unsigned(gg % n_prods)].consumed, 1u, __ATOMIC_RELEASE);
                        if (e.act_rel) __atomic_store_n(&act_free, e.act_rel, __ATOMIC_RELEASE);
                    };
                    auto drain_all_dn = [&]() { while (pf_tail < pf_head) pop_one_dn(); };
                    for (int bi = b0; bi < b1; ++bi) {
                        const auto &ae = active[bi];
                        if (stream)
                            for (int32_t rt = 0; rt < ae.n_rt; ++rt)
                                while (!__atomic_load_n(&s_act_ready[ae.g_rt0 + rt], __ATOMIC_ACQUIRE)) {
                                    if (pf_tail < pf_head) pop_one_dn();
                                    else hmx2_spin();
                                }
                        for (int64_t grp = 0; grp < dn_groups; ++grp) {
                            const int64_t g0_cur = g;
                            for (int64_t ck = 0; ck < chunks_panel; ++ck, ++g) {
                                const unsigned w = unsigned(g % n_prods), idx = unsigned(g / n_prods);
                                if (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                    const uint64_t tw0 = MOE_TR_PC();
                                    while (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                        if (pf_tail < pf_head) pop_one_dn();
                                        else hmx2_spin();
                                    }
                                }
                                w_off[ck] = wt_off + (w * buffers + (idx % buffers)) * chunk_bytes;
                            }
                            const int64_t g1_cur = g;
                            const int64_t p0 = (grp_start + grp) * panel_batch;
                            const unsigned ow = unsigned(grp % n_dn_owners);
                            moe_hmx_dn_queue &q = queues[ow];
                            for (int32_t rt = 0; rt < ae.n_rt; ++rt) {
                                const unsigned head = local_head[ow];
                                if (head - __atomic_load_n(&q.tail, __ATOMIC_ACQUIRE) >= q_cap) {
                                    const uint64_t tq0 = MOE_TR_PC();
                                    drain_all_dn();
                                    while (head - __atomic_load_n(&q.tail, __ATOMIC_ACQUIRE) >= q_cap) {
                                        hmx2_spin();
                                    }
                                }
                                const unsigned sl = head % q_cap;
                                const uint32_t x_off = act_off + uint32_t(((ae.rt0 + rt) % act_cap) * k_tiles) * hmx_tile_bytes;
                                const uint32_t dst_base = q_off + (ow * dn_q_sz + sl * unsigned(panel_batch)) * hmx_tile_bytes;
                                uint32_t last_dst = dst_base;
                                for (int64_t pb = 0; pb < panel_batch; ++pb) {
                                    const uint32_t pb_off = uint32_t(pb) * panel_vtcm_bytes;
                                    hexkl_micro_hmx_acc_clear_f16();
                                    for (int64_t ck = 0; ck < chunks_panel; ++ck)
                                        hmx_deep_mm(vtcm + x_off + ck * panel_vtcm_bytes, vtcm + w_off[ck] + pb_off, unsigned(chunk_tiles));
                                    last_dst = dst_base + uint32_t(pb) * hmx_tile_bytes;
                                    hexkl_micro_hmx_acc_read_f16(vtcm, 0, last_dst);
                                }
                                const bool is_last_of_grp = (rt + 1 == ae.n_rt);
                                if (pf_head - pf_tail == DN_DELAY) pop_one_dn();
                                pfifo[pf_head++ % DN_DELAY] = {
                                    last_dst, ow, sl, head + 1, {ae.expert, int32_t(p0), (ae.slot_off >> 5) + rt},
                                    is_last_of_grp ? g0_cur : 0, is_last_of_grp ? g1_cur : 0,
                                    is_last_of_grp && grp + 1 == dn_groups ? unsigned(ae.rt0 + ae.n_rt) : 0u
                                };
                                local_head[ow] = head + 1;
                            }
                        }
                    }
                    const uint64_t tf0 = MOE_TR_PC();
                    drain_all_dn();
                    hmx_unlock();
                    __atomic_store_n(&hmx_done, 1u, __ATOMIC_RELEASE);
                    if (hvx_locked) qurt_hvx_unlock();
                    return;
                }
                const uint64_t tw_t0 = MOE_TR_PC();
                const unsigned w = part - 1;
                udma_ring &ring = g_udma_rings[part];
                unsigned char *stage = vtcm + udma_off + w * u_inflight * udma_unit;
                const int64_t n_my = int64_t(w) < total_chunks ? (total_chunks - int64_t(w) + n_prods - 1) / n_prods : 0;
                udma_descriptor *pend[6] = {};
                for (int64_t i = 0; i < n_my && i < int64_t(u_inflight); ++i)
                    pend[i] = udma_push(ring, chunk_src(w + i * n_prods), stage + i * udma_unit, udma_unit);
                for (int64_t i = 0; i < n_my; ++i) {
                    const unsigned idx = unsigned(i);
                    if (stream) load_act(part);
                    if (idx >= __atomic_load_n(&prods[w].consumed, __ATOMIC_ACQUIRE) + buffers) {
                        const uint64_t tc0 = MOE_TR_PC();
                        while (idx >= __atomic_load_n(&prods[w].consumed, __ATOMIC_ACQUIRE) + buffers) {
                            const uint64_t td1 = MOE_TR_PC();
                            const bool dr = (stream && load_act(part)) || drain_any(w);
                            if (!dr) hmx2_spin();
                        }
                    }
                    unsigned char *buf = stage + (i % u_inflight) * udma_unit;
                    const uint64_t tu0 = MOE_TR_PC();
                    udma_wait(pend[i % u_inflight]);
                    const uint64_t td0 = MOE_TR_PC();
                    if constexpr (Fd == kq_encoding::q4_k) {
                        moe_dequant_q4k_units_hmx<I8Layout>(
                            buf, batch_units, vtcm + wt_off + (w * buffers + (idx % buffers)) * chunk_bytes, w);
                    } else {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                        kq_dequantize_units<Fd, I8Layout>(
                            buf, batch_units, vtcm + wt_off + (w * buffers + (idx % buffers)) * chunk_bytes, w);
#else
                        kq_dequantize_units<Fd, false>(
                            buf, batch_units, vtcm + wt_off + (w * buffers + (idx % buffers)) * chunk_bytes, w);
#endif
                    }
                    if (i + u_inflight < n_my)
                        pend[i % u_inflight] = udma_push(ring, chunk_src(w + (i + u_inflight) * n_prods), buf, udma_unit);
                    __atomic_store_n(&prods[w].produced, idx + 1, __ATOMIC_RELEASE);
                }
                const uint64_t ttail0 = MOE_TR_PC();
                while (!__atomic_load_n(&hmx_done, __ATOMIC_ACQUIRE) || any_q_pending()) {
                    const uint64_t td1 = MOE_TR_PC();
                    const bool dr = (stream && load_act(part)) || drain_any(w);
                    if (!dr) hmx2_spin();
                }
            };
            uint64_t tdn0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(run_fn) *>(o))(p, ps); }, &run_fn);
            g_moe_hmx_stats.dn_us += HAP_perf_get_time_us() - tdn0;
            b0 = b1;
        }

        // Stream final FP32 outputs from VTCM to out_rows once in parallel (UDMA when contiguous & single-slice, else plain HVX stores)
        if (out_in_vtcm) {
            auto copy_out = [&](unsigned part, unsigned parts) {
                const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                if (t0 >= t1) return;
                if (contig_out) {
                    const uint64_t rbytes = uint64_t(H) * 4ull;
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *pend[4] = {};
                    int64_t pushed = 0;
                    for (int64_t t = t0; t < t1; t += 4) {
                        const int64_t cnt = (t + 4 <= t1) ? 4 : (t1 - t);
                        if (pushed >= 4) udma_wait(pend[pushed & 3]);
                        pend[pushed & 3] = p2_bypass
                            ? udma_push(ring, out_vtcm + t * H, out_rows[0] + t * H, unsigned(cnt * rbytes))
                            : udma_push_l2(ring, out_vtcm + t * H, out_rows[0] + t * H, unsigned(cnt * rbytes));
                        ++pushed;
                    }
                    for (int64_t i = (pushed > 4 ? pushed - 4 : 0); i < pushed; ++i)
                        udma_wait(pend[i & 3]);
                    return;
                }
                if (contig_out_any) {
                    const uint64_t srbytes = uint64_t(slice_H) * 4ull;
                    const uint64_t hrbytes = uint64_t(H) * 4ull;
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *pend[4] = {};
                    int64_t pushed = 0;
                    for (int64_t t = t0; t < t1; t += 4) {
                        const int64_t cnt = (t + 4 <= t1) ? 4 : (t1 - t);
                        if (pushed >= 4) udma_wait(pend[pushed & 3]);
                        pend[pushed & 3] = moe_udma_push_2d_l2(ring, out_vtcm + t * slice_H, out_rows[0] + t * H + col_base,
                                                              unsigned(srbytes), unsigned(cnt),
                                                              unsigned(srbytes), unsigned(hrbytes), p2_bypass);
                        ++pushed;
                    }
                    for (int64_t i = (pushed > 4 ? pushed - 4 : 0); i < pushed; ++i)
                        udma_wait(pend[i & 3]);
                    return;
                }
                const int nv = int(slice_H / 32);
                for (int64_t t = t0; t < t1; ++t) {
                    const HVX_Vector *__restrict src = reinterpret_cast<const HVX_Vector *>(out_vtcm + t * slice_H);
                    float *__restrict dst = out_rows[t] + col_base;
                    if (!(reinterpret_cast<uintptr_t>(dst) & 127)) {
                        HVX_Vector *__restrict d = reinterpret_cast<HVX_Vector *>(dst);
                        for (int i = 0; i < nv; ++i) d[i] = src[i];
                    } else {
                        for (int i = 0; i < nv; ++i) *reinterpret_cast<HVX_UVector *>(dst + i * 32) = src[i];
                    }
                }
            };
            uint64_t tc0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(copy_out) *>(o))(p, ps); }, &copy_out);
            g_moe_hmx_stats.init_us += HAP_perf_get_time_us() - tc0;
        }
        }
#if defined(FTT_HEXAGON_W8A8_HMX)
        if (out_in_vtcm && p2_bypass && (contig_out || contig_out_any)) {
            hmx_w8a8::ddr_bypass_mark_clean(out_rows[0], uint64_t(T) * uint64_t(H) * sizeof(float));
        } else if (out_rows[0]) {
            hmx_w8a8::ddr_bypass_drop_overlap(out_rows[0], uint64_t(T) * uint64_t(H) * sizeof(float));
        }
#endif
    }

    release_vtcm();
    return true;
}

#if defined(FTT_HEXAGON_W8A8_HMX)

template <kq_encoding F, bool UseFwht, bool I8Layout>
__attribute__((always_inline)) inline void moe_w8a8_rescale_panel(
    const unsigned char *__restrict src_units, uint32_t n_units,
    uint8_t *__restrict dst_wt, size_t dst_tile_stride,
    float *__restrict dst_dw, HVX_Vector *__restrict dst_bias) {
    if constexpr (F == kq_encoding::q6_k) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        hmx_w8a8::rescale_q6k_superblock_vtcm<UseFwht, I8Layout>(src_units, n_units, dst_wt, dst_tile_stride, dst_dw, dst_bias);
#else
        hmx_w8a8::rescale_q6k_superblock_vtcm<UseFwht, false>(src_units, n_units, dst_wt, dst_tile_stride, dst_dw, dst_bias);
#endif
    } else {
        hmx_w8a8::rescale_q45k_superblock_vtcm<F, UseFwht, I8Layout>(src_units, n_units, dst_wt, dst_tile_stride, dst_dw, dst_bias);
    }
}

// Quantize one contiguous FP32 row [0..K) (K % 128 == 0) into sequential uint8 [0..K) + scale da.
// When UseFwht is true, `work` must point to K floats (may alias `src` for in-place FWHT).
template <bool UseFwht>
__attribute__((always_inline)) inline void moe_w8a8_quantize_row_u8(
    const float *__restrict src, float *__restrict work, uint8_t *__restrict dst_u8,
    float &da_out, int64_t K) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
    const int64_t n_vec32 = K / 32;
    HVX_Vector mx = Q6_V_vzero();
    const float *qsrc = src;
    if constexpr (UseFwht) {
        const HVX_Vector v_rs = *reinterpret_cast<const HVX_Vector *>(hmx_w8a8::k_kq_rs_f32);
        for (int64_t kt = 0; kt < n_vec32; kt += 4) {
            HVX_Vector y0, y1, y2, y3;
            hmx_w8a8::kq_fwht32_quad_qf(
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(src + (kt + 0) * 32), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(src + (kt + 1) * 32), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(src + (kt + 2) * 32), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(src + (kt + 3) * 32), v_rs),
                y0, y1, y2, y3);
            mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vand_VV(y0, sign_mask));
            mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vand_VV(y1, sign_mask));
            mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vand_VV(y2, sign_mask));
            mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vand_VV(y3, sign_mask));
            *reinterpret_cast<HVX_Vector *>(work + (kt + 0) * 32) = y0;
            *reinterpret_cast<HVX_Vector *>(work + (kt + 1) * 32) = y1;
            *reinterpret_cast<HVX_Vector *>(work + (kt + 2) * 32) = y2;
            *reinterpret_cast<HVX_Vector *>(work + (kt + 3) * 32) = y3;
        }
        qsrc = work;
    } else {
        for (int64_t kt = 0; kt < n_vec32; ++kt) {
            mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(src + kt * 32), sign_mask));
        }
    }
    mx = hmx_w8a8::vmax_reduce_sf(mx);
    const int32_t bits = Q6_R_vextract_VR(mx, 0);
    float amax;
    memcpy(&amax, &bits, 4);
    da_out = amax * (1.0f / 127.0f);
    const HVX_Vector inv = hvx_f32(amax > 1e-30f ? 127.0f / amax : 0.0f);
    const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
    auto *dst_v = reinterpret_cast<HVX_Vector *>(dst_u8);
    const int64_t n_vec128 = K / 128;
    for (int64_t k4 = 0; k4 < n_vec128; ++k4) {
        const int64_t off = k4 * 128;
        const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(qsrc + off + 32), inv),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(qsrc + off +  0), inv))));
        const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(qsrc + off + 96), inv),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(qsrc + off + 64), inv))));
        const HVX_Vector vb = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
        dst_v[k4] = Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(vb, v_zp_u8), v_min_u8);
    }
}

// Pack 4 sequential uint8 rows [0..K) into 1 quad (rg) of an rt64 CM activation block (k_tiles * 2048 B).
__attribute__((always_inline)) inline void moe_w8a8_pack_quad_cm(
    uint8_t *__restrict rt_base, uint32_t rg, int64_t K,
    const uint8_t *p0, const uint8_t *p1, const uint8_t *p2, const uint8_t *p3) {
    const int64_t n_vec128 = K / 128;
    const HVX_Vector *v0 = reinterpret_cast<const HVX_Vector *>(p0);
    const HVX_Vector *v1 = reinterpret_cast<const HVX_Vector *>(p1);
    const HVX_Vector *v2 = reinterpret_cast<const HVX_Vector *>(p2);
    const HVX_Vector *v3 = reinterpret_cast<const HVX_Vector *>(p3);
    for (int64_t k4 = 0; k4 < n_vec128; ++k4) {
        const HVX_VectorPair t01 = Q6_W_vdeal_VVR(v1[k4], v0[k4], -32);
        const HVX_VectorPair t23 = Q6_W_vdeal_VVR(v3[k4], v2[k4], -32);
        const HVX_VectorPair r02 = Q6_W_vdeal_VVR(Q6_V_lo_W(t23), Q6_V_lo_W(t01), -32);
        const HVX_VectorPair r13 = Q6_W_vdeal_VVR(Q6_V_hi_W(t23), Q6_V_hi_W(t01), -32);
        const size_t kt = size_t(k4 * 4);
        reinterpret_cast<HVX_Vector *>(rt_base + (kt + 0) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_lo_W(r02);
        reinterpret_cast<HVX_Vector *>(rt_base + (kt + 1) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_lo_W(r13);
        reinterpret_cast<HVX_Vector *>(rt_base + (kt + 2) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_hi_W(r02);
        reinterpret_cast<HVX_Vector *>(rt_base + (kt + 3) * hmx_w8a8::ACT_TILE_BYTES)[rg] = Q6_V_hi_W(r13);
    }
}

struct alignas(64) moe_w8_gu_slot {
    int32_t expert, pair_p, rt;
    unsigned busy;
};

struct alignas(64) moe_w8_dn_item {
    int32_t expert, pair_p, rt;
};

constexpr unsigned moe_w8_gu_ring_sz = 16;
constexpr unsigned moe_w8_dn_q_sz = 32;

struct alignas(64) moe_w8_dn_queue {
    unsigned head, tail;
    moe_w8_dn_item items[moe_w8_dn_q_sz];
};

// Zero-extra-DDR-RAM VTCM On-The-Fly INT8 W8A8 HMX MoE prefill (Hexagon v79/v81):
// - Streams existing K-quant expert stacks (Q4_K / Q5_K / Q6_K, I8Layout aware) via 1D UDMA into VTCM
// - Rescales pairs of 32-col panels into 64-col HMX `weight.b` tiles + bias + dw (FWHT-32 on Q6_K)
// - Runs 64x64 INT8 deep HMX (4x FP16 MAC throughput, 2x smaller weight VTCM footprint, 1-group K<=2048)
// - Phase 1 (Gate+Up): fused minimax SiLU(gate)*up -> s.act (FP32)
// - Phase 2 (Down): VTCM-resident FP32 out_vtcm accumulator with disjoint per-worker pair ownership
template <bool I8Layout, kq_encoding Fg = kq_encoding::q4_k, kq_encoding Fu = kq_encoding::q4_k, kq_encoding Fd = kq_encoding::q4_k>
__attribute__((noinline)) inline bool moe_hmx_w8a8_prefill(
    int64_t T, const unsigned char *gate_stack, const unsigned char *up_stack,
    const unsigned char *down_stack, float *const *out_rows,
    int64_t H, int64_t E, int64_t F, int K, unsigned char *vtcm_in = nullptr) {
    if constexpr ((Fg != kq_encoding::q4_k && Fg != kq_encoding::q5_k && Fg != kq_encoding::q6_k)
                  || (Fu != kq_encoding::q4_k && Fu != kq_encoding::q5_k && Fu != kq_encoding::q6_k)
                  || (Fd != kq_encoding::q4_k && Fd != kq_encoding::q5_k && Fd != kq_encoding::q6_k)) {
        (void)T; (void)gate_stack; (void)up_stack; (void)down_stack; (void)out_rows;
        (void)H; (void)E; (void)F; (void)K; (void)vtcm_in;
        return false;
    } else {
    if (pool_parts < 2 || H <= 0 || H % 128 != 0 || H % kq_unit_k<Fg>() != 0 || H % kq_unit_k<Fu>() != 0
        || F <= 0 || F % 128 != 0 || F % kq_unit_k<Fd>() != 0
        || H > int64_t(hmx_w8a8::KGROUP) || F > int64_t(hmx_w8a8::KGROUP)) return false;

    constexpr unsigned n_prods = pool_workers;
    constexpr bool fwht_gu = (Fg == kq_encoding::q6_k) || (Fu == kq_encoding::q6_k);
    constexpr bool fwht_dn = (Fd == kq_encoding::q6_k);
    moe_rows_scratch &s = g_moe_rows;
    if (!s.x_scales || !s.act_codes) return false;

    // Collect active experts (64-row tiles)
    moe_hmx_batch_exp active[moe_max_experts];
    int n_active = 0;
    for (int64_t e = 0; e < E; ++e) {
        const int32_t nr = s.expert_start[e + 1] - s.expert_start[e];
        if (nr > 0) active[n_active++] = {int32_t(e), nr, 0, (nr + 63) / 64, 0, 0};
    }
    if (n_active == 0) return true;

    unsigned char *vtcm = vtcm_in;
    bool owned_vtcm = false;
    if (!vtcm) {
        act_handoff_drop();
        q8_0_matvec_vtcm_release();
        vtcm = hmx_acquire();
        if (!vtcm) return false;
        owned_vtcm = true;
    }
    auto release_vtcm = [&]() { if (owned_vtcm) hmx_release(); };

    // Constant 0x80 zero-point row for padding inactive rows in 64-row tiles.
    alignas(128) static uint8_t s_zp_row[4096];
    static int s_zp_ready = 0;
    if (!s_zp_ready) {
        memset(s_zp_row, 0x80, sizeof(s_zp_row));
        s_zp_ready = 1;
    }
    if (H > 4096 || F > 4096) { release_vtcm(); return false; }

    g_moe_hmx_stats = {};
    const uint32_t cm_rng = hmx_w8a8::out_cm_range();
    const uint32_t cvt_p_hi = hmx_w8a8::cvt_ctrl(0, 0, 1);
    const uint32_t cvt_p_lo = hmx_w8a8::cvt_ctrl(1, 1, 0);
    const uint32_t cvt_s_hi = hmx_w8a8::cvt_ctrl(2, 0, 1);
    const uint32_t cvt_s_lo = hmx_w8a8::cvt_ctrl(3, 1, 0);

    // ============ PHASE 1: GATE + UP (64x64 INT8 HMX + fused minimax SiLU*up -> s.act) ============
    {
        using gfmt = kq_format<Fg>;
        using ufmt = kq_format<Fu>;
        const uint32_t k_tiles = uint32_t(H / 32);
        const int64_t gu_pairs = F / 64;
        const uint32_t g_units = uint32_t(H / kq_unit_k<Fg>());
        const uint32_t u_units = uint32_t(H / kq_unit_k<Fu>());
        const uint32_t g_panel_bytes = g_units * uint32_t(gfmt::unit_bytes);
        const uint32_t u_panel_bytes = u_units * uint32_t(ufmt::unit_bytes);
        const uint32_t g_pair_udma = 2u * g_panel_bytes;
        const uint32_t u_pair_udma = 2u * u_panel_bytes;
        const uint32_t udma_unit = ((g_pair_udma > u_pair_udma ? g_pair_udma : u_pair_udma) + 2047u) & ~2047u;
        const int64_t g_row = kq_row_bytes<Fg>(H);
        const int64_t u_row = kq_row_bytes<Fu>(H);

        const uint32_t pair_wt_bytes = k_tiles * 2u * hmx_w8a8::WT_TILE_BYTES;  // 128 KB for H=2048
        const uint32_t pair_bias_bytes = 4u * hmx_w8a8::BIAS_BANK_BYTES;       // 1 KB
        const uint32_t pair_dw_bytes = 2u * 128u;                              // 256 B
        const uint32_t slot_wt_stride = (pair_wt_bytes + pair_bias_bytes + pair_dw_bytes + 2047u) & ~2047u;
        const unsigned buffers = 2u;
        const unsigned u_inflight = 2u;
        const uint32_t rt_act_bytes = k_tiles * hmx_w8a8::ACT_TILE_BYTES;      // 128 KB per 64-row tile.

        const uint32_t wt_bytes = n_prods * buffers * slot_wt_stride;          // ~1.84 MB
        const uint32_t udma_bytes = n_prods * u_inflight * udma_unit;          // ~1.04 MB
        // Ring holds 8 ACT_TILE_BYTES (4 gate + 4 up) + 512 B (dw_g[2] + dw_u[2]) per slot
        const uint32_t ring_slot_stride = (8u * hmx_w8a8::ACT_TILE_BYTES + 512u + 2047u) & ~2047u;  // 18 KB
        const uint32_t ring_bytes = moe_w8_gu_ring_sz * ring_slot_stride;      // 288 KB
        const uint32_t fixed_non_act = wt_bytes + udma_bytes + ring_bytes + 4096u;
        if (fixed_non_act + rt_act_bytes > hmx_vtcm_bytes) {
            release_vtcm();
            return false;
        }
        int32_t max_batch_rt = int32_t((hmx_vtcm_bytes - fixed_non_act) / rt_act_bytes);
        if (max_batch_rt > 36) max_batch_rt = 36;

        uint32_t off = 0u;
        const uint32_t act_off = off; off += uint32_t(max_batch_rt) * rt_act_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t ring_off = off; off += ring_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t wt_off = off; off += wt_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t udma_off = off;

        // Quantize all T input rows ONCE into s.x_codes (uint8[T * H]) + s.x_scales (float[T]).
        uint8_t *const x_u8 = reinterpret_cast<uint8_t *>(s.x_codes);
        float *const x_da = s.x_scales;
        {
            const float *const x_base = s.x_in();
            const uint32_t fw_row_stride = (uint32_t(H * 4) + 127u) & ~127u;
            auto quant_x = [&](unsigned part, unsigned parts) {
                const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                float *work = reinterpret_cast<float *>(vtcm + size_t(part) * fw_row_stride);
                for (int64_t t = t0; t < t1; ++t) {
                    moe_w8a8_quantize_row_u8<fwht_gu>(x_base + t * H, work, x_u8 + t * H, x_da[t], H);
                }
            };
            uint64_t tq0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(quant_x) *>(o))(p, ps); }, &quant_x);
            g_moe_hmx_stats.pack_gu_us += HAP_perf_get_time_us() - tq0;
        }

        const bool k_pow2 = (K & (K - 1)) == 0;
        const int k_shift = k_pow2 ? __builtin_ctz(K) : 0;
        auto tok_of = [&](int32_t sl) -> int64_t { return k_pow2 ? (int64_t(sl) >> k_shift) : (int64_t(sl) / K); };

        for (int b0 = 0; b0 < n_active; ) {
            int b1 = b0, batch_rt = 0;
            while (b1 < n_active && (batch_rt == 0 || batch_rt + active[b1].n_rt <= max_batch_rt)) {
                active[b1].rt0 = batch_rt;
                batch_rt += active[b1].n_rt;
                ++b1;
            }
            if (batch_rt > max_batch_rt) { release_vtcm(); return false; }
            const int n_exp_b = b1 - b0;
            const int64_t total_pairs = int64_t(n_exp_b) * gu_pairs;
            const int64_t total_items = total_pairs * 2;  // Gate pair then Up pair
            const int64_t total_out_tasks = int64_t(batch_rt) * gu_pairs;

            // Step 1a: Pack 64-row CM uint8 activation tiles into VTCM
            auto pack_fn = [&](unsigned part, unsigned parts) {
                const int64_t rt0 = int64_t(batch_rt) * part / parts;
                const int64_t rt1 = int64_t(batch_rt) * (part + 1) / parts;
                if (rt0 >= rt1) return;
                const HVX_Vector v_zp = Q6_Vb_vsplat_R(0x80);
                int cur_bi = b0;
                for (int64_t grt = rt0; grt < rt1; ++grt) {
                    while (cur_bi + 1 < b1 && active[cur_bi + 1].rt0 <= grt) ++cur_bi;
                    while (cur_bi > b0 && active[cur_bi].rt0 > grt) --cur_bi;
                    const auto &ae = active[cur_bi];
                    const int32_t lrt = int32_t(grt) - ae.rt0;
                    const int32_t row_base = lrt * 64;
                    const int32_t nr = ae.n_rows - row_base < 64 ? (ae.n_rows - row_base) : 64;
                    const int32_t *slots_e = s.expert_slots + s.expert_start[ae.expert] + row_base;
                    uint8_t *rt_base = vtcm + act_off + size_t(grt) * rt_act_bytes;
                    for (uint32_t rg = 0; rg < 16u; ++rg) {
                        const int32_t r0 = int32_t(rg * 4u);
                        if (r0 >= nr) {
                            for (uint32_t kt = 0; kt < k_tiles; ++kt)
                                reinterpret_cast<HVX_Vector *>(rt_base + size_t(kt) * hmx_w8a8::ACT_TILE_BYTES)[rg] = v_zp;
                            continue;
                        }
                        const uint8_t *p0 = x_u8 + tok_of(slots_e[r0 + 0]) * H;
                        const uint8_t *p1 = (r0 + 1 < nr) ? (x_u8 + tok_of(slots_e[r0 + 1]) * H) : s_zp_row;
                        const uint8_t *p2 = (r0 + 2 < nr) ? (x_u8 + tok_of(slots_e[r0 + 2]) * H) : s_zp_row;
                        const uint8_t *p3 = (r0 + 3 < nr) ? (x_u8 + tok_of(slots_e[r0 + 3]) * H) : s_zp_row;
                        moe_w8a8_pack_quad_cm(rt_base, rg, H, p0, p1, p2, p3);
                    }
                }
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pack_fn) *>(o))(p, ps); }, &pack_fn);

            // Step 1b: Producer-consumer 64x64 INT8 HMX Gate+Up
            moe_hmx_prod_state prods[n_prods] = {};
            moe_w8_gu_slot rslots[moe_w8_gu_ring_sz] = {};
            unsigned ready = 0, claim = 0, stored = 0;

            auto item_is_up = [&](int64_t g) -> bool { return (g & 1) != 0; };
            auto item_udma_bytes = [&](int64_t g) -> uint32_t { return item_is_up(g) ? u_pair_udma : g_pair_udma; };
            auto item_src = [&](int64_t g) -> const unsigned char * {
                const bool is_up = item_is_up(g);
                const int64_t pair_idx = g >> 1;
                const int bi = b0 + int(pair_idx / gu_pairs);
                const int64_t p = pair_idx % gu_pairs;
                const int64_t row = int64_t(active[bi].expert) * F + p * 64;
                return is_up ? (up_stack + row * u_row) : (gate_stack + row * g_row);
            };

            auto help_store = [&]() -> bool {
                unsigned t = __atomic_load_n(&claim, __ATOMIC_ACQUIRE);
                if (t >= __atomic_load_n(&ready, __ATOMIC_ACQUIRE)) return false;
                if (!__atomic_compare_exchange_n(&claim, &t, t + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return true;
                const unsigned sl = t % moe_w8_gu_ring_sz;
                const moe_w8_gu_slot info = rslots[sl];
                const uint8_t *slot_p = vtcm + ring_off + size_t(sl) * ring_slot_stride;
                const float *dw_g = reinterpret_cast<const float *>(slot_p + 8u * hmx_w8a8::ACT_TILE_BYTES);
                const float *dw_u = dw_g + 64;
                const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
                const HVX_VectorPred q_all = hvx_pred_all_true();
                const hmx_w8a8::kq_minimax_sig_consts sc;
                const int32_t *slots_e = s.expert_slots + s.expert_start[info.expert];
                const int32_t nr = s.expert_start[info.expert + 1] - s.expert_start[info.expert];
                const int32_t base_r = info.rt * 64;
                for (uint32_t rg = 0; rg < 16u; ++rg) {
                    const int32_t r0 = base_r + int32_t(rg * 4u);
                    if (r0 >= nr) break;
                    const int32_t nv = (nr - r0 < 4) ? (nr - r0) : 4;
                    const int32_t sl0 = slots_e[r0 + 0];
                    const int32_t sl1 = (nv > 1) ? slots_e[r0 + 1] : sl0;
                    const int32_t sl2 = (nv > 2) ? slots_e[r0 + 2] : sl0;
                    const int32_t sl3 = (nv > 3) ? slots_e[r0 + 3] : sl0;
                    const HVX_Vector da0 = hvx_f32(x_da[tok_of(sl0)]);
                    const HVX_Vector da1 = hvx_f32(x_da[tok_of(sl1)]);
                    const HVX_Vector da2 = hvx_f32(x_da[tok_of(sl2)]);
                    const HVX_Vector da3 = hvx_f32(x_da[tok_of(sl3)]);
                    for (uint32_t sub = 0; sub < 2u; ++sub) {
                        const HVX_Vector dwg = *reinterpret_cast<const HVX_Vector *>(dw_g + sub * 32u);
                        const HVX_Vector dwu = *reinterpret_cast<const HVX_Vector *>(dw_u + sub * 32u);
                        const HVX_Vector ghi = Q6_V_vxor_VV(
                            reinterpret_cast<const HVX_Vector *>(slot_p + (sub * 2 + 0) * hmx_w8a8::ACT_TILE_BYTES)[rg], sign_80);
                        const HVX_Vector glo =
                            reinterpret_cast<const HVX_Vector *>(slot_p + (sub * 2 + 1) * hmx_w8a8::ACT_TILE_BYTES)[rg];
                        const HVX_VectorPair g16 = Q6_W_vshuff_VVR(ghi, glo, -1);
                        const HVX_VectorPair g01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(g16));
                        const HVX_VectorPair g23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(g16));
                        const HVX_Vector gv0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(g01)), Q6_Vsf_vmpy_VsfVsf(dwg, da0));
                        const HVX_Vector gv1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(g01)), Q6_Vsf_vmpy_VsfVsf(dwg, da1));
                        const HVX_Vector gv2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(g23)), Q6_Vsf_vmpy_VsfVsf(dwg, da2));
                        const HVX_Vector gv3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(g23)), Q6_Vsf_vmpy_VsfVsf(dwg, da3));

                        const HVX_Vector uhi = Q6_V_vxor_VV(
                            reinterpret_cast<const HVX_Vector *>(slot_p + (4 + sub * 2 + 0) * hmx_w8a8::ACT_TILE_BYTES)[rg], sign_80);
                        const HVX_Vector ulo =
                            reinterpret_cast<const HVX_Vector *>(slot_p + (4 + sub * 2 + 1) * hmx_w8a8::ACT_TILE_BYTES)[rg];
                        const HVX_VectorPair u16 = Q6_W_vshuff_VVR(uhi, ulo, -1);
                        const HVX_VectorPair u01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(u16));
                        const HVX_VectorPair u23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(u16));
                        const HVX_Vector uv0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(u01)), Q6_Vsf_vmpy_VsfVsf(dwu, da0));
                        const HVX_Vector uv1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(u01)), Q6_Vsf_vmpy_VsfVsf(dwu, da1));
                        const HVX_Vector uv2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(u23)), Q6_Vsf_vmpy_VsfVsf(dwu, da2));
                        const HVX_Vector uv3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(u23)), Q6_Vsf_vmpy_VsfVsf(dwu, da3));

                        const HVX_VectorPair sw0 = Q6_Wsf_vcvt_Vhf(sc.eval(Q6_Vhf_vcvt_VsfVsf(gv0, gv1)));
                        const int64_t col_off = int64_t(info.pair_p * 2 + int32_t(sub)) * 32;
                        hvx_store_nt_aligned(s.act + int64_t(sl0) * F + col_off,
                            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gv0, Q6_V_lo_W(sw0)), uv0), q_all);
                        if (nv > 1)
                            hvx_store_nt_aligned(s.act + int64_t(sl1) * F + col_off,
                                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gv1, Q6_V_hi_W(sw0)), uv1), q_all);
                        if (nv > 2) {
                            const HVX_VectorPair sw1 = Q6_Wsf_vcvt_Vhf(sc.eval(Q6_Vhf_vcvt_VsfVsf(gv2, gv3)));
                            hvx_store_nt_aligned(s.act + int64_t(sl2) * F + col_off,
                                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gv2, Q6_V_lo_W(sw1)), uv2), q_all);
                            if (nv > 3)
                                hvx_store_nt_aligned(s.act + int64_t(sl3) * F + col_off,
                                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gv3, Q6_V_hi_W(sw1)), uv3), q_all);
                        }
                    }
                }
                __atomic_store_n(&rslots[sl].busy, 0u, __ATOMIC_RELEASE);
                __atomic_fetch_add(&stored, 1u, __ATOMIC_ACQ_REL);
                return true;
            };

            auto run_fn = [&](unsigned part, unsigned) {
                if (part == 0) {
                    bool hvx_locked = false;
                    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
                    if (!hmx_lock()) __builtin_trap();
                    int64_t g = 0;
                    unsigned out_t = 0;
                    bool has_prev = false;
                    uint8_t *prev_probe_ptr = nullptr;
                    unsigned prev_sl = 0, prev_out_t = 0;
                    int32_t prev_exp = 0, prev_p = 0, prev_rt = 0;
                    int64_t prev_g0 = 0, prev_g1 = 0;
                    bool has_prev_g = false;
                    auto flush_prev_out = [&]() {
                        if (!has_prev) return;
                        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(prev_probe_ptr);
                        (void)probe;
                        rslots[prev_sl].expert = prev_exp;
                        rslots[prev_sl].pair_p = prev_p;
                        rslots[prev_sl].rt = prev_rt;
                        __atomic_store_n(&rslots[prev_sl].busy, 1u, __ATOMIC_RELAXED);
                        __atomic_store_n(&ready, prev_out_t, __ATOMIC_RELEASE);
                        has_prev = false;
                    };
                    auto release_prev_g = [&]() {
                        if (!has_prev_g) return;
                        for (int64_t gg = prev_g0; gg < prev_g1; ++gg)
                            __atomic_fetch_add(&prods[unsigned(gg % n_prods)].consumed, 1u, __ATOMIC_RELEASE);
                        has_prev_g = false;
                    };
                    for (int bi = b0; bi < b1; ++bi) {
                        const auto &ae = active[bi];
                        for (int64_t p = 0; p < gu_pairs; ++p) {
                            const int64_t g_gate = g++, g_up = g++;
                            const unsigned wg = unsigned(g_gate % n_prods), ig = unsigned(g_gate / n_prods);
                            while (__atomic_load_n(&prods[wg].produced, __ATOMIC_ACQUIRE) <= ig) {
                                flush_prev_out(); release_prev_g();
                                if (!help_store()) hmx2_spin();
                            }
                            const unsigned wu = unsigned(g_up % n_prods), iu = unsigned(g_up / n_prods);
                            while (__atomic_load_n(&prods[wu].produced, __ATOMIC_ACQUIRE) <= iu) {
                                flush_prev_out(); release_prev_g();
                                if (!help_store()) hmx2_spin();
                            }
                            const uint8_t *gate_slot = vtcm + wt_off + (wg * buffers + (ig % buffers)) * slot_wt_stride;
                            const uint8_t *up_slot   = vtcm + wt_off + (wu * buffers + (iu % buffers)) * slot_wt_stride;
                            const uint8_t *g_bias = gate_slot + pair_wt_bytes;
                            const uint8_t *u_bias = up_slot   + pair_wt_bytes;
                            const uint8_t *g_dw   = g_bias + pair_bias_bytes;
                            const uint8_t *u_dw   = u_bias + pair_bias_bytes;

                            for (int32_t rt = 0; rt < ae.n_rt; ++rt) {
                                const unsigned sl = out_t % moe_w8_gu_ring_sz;
                                if (has_prev && prev_sl == sl) flush_prev_out();
                                while (__atomic_load_n(&rslots[sl].busy, __ATOMIC_ACQUIRE)) {
                                    flush_prev_out();
                                    if (!help_store()) hmx2_spin();
                                }
                                uint8_t *out_slot = vtcm + ring_off + size_t(sl) * ring_slot_stride;
                                // Copy dw_g (256 B) and dw_u (256 B) into ring slot (2 HVX vectors each)
                                auto *dw_dst = reinterpret_cast<HVX_Vector *>(out_slot + 8u * hmx_w8a8::ACT_TILE_BYTES);
                                dw_dst[0] = reinterpret_cast<const HVX_Vector *>(g_dw)[0];
                                dw_dst[1] = reinterpret_cast<const HVX_Vector *>(g_dw)[1];
                                dw_dst[2] = reinterpret_cast<const HVX_Vector *>(u_dw)[0];
                                dw_dst[3] = reinterpret_cast<const HVX_Vector *>(u_dw)[1];

                                const uint8_t *act_base = vtcm + act_off + size_t(ae.rt0 + rt) * rt_act_bytes;
                                // Gate 64x64 INT8 HMX
                                hmx_w8a8::load_bias_bank(g_bias + 0 * hmx_w8a8::BIAS_BANK_BYTES, 0);
                                hmx_w8a8::load_bias_bank(g_bias + 1 * hmx_w8a8::BIAS_BANK_BYTES, 1);
                                hmx_w8a8::load_bias_bank(g_bias + 2 * hmx_w8a8::BIAS_BANK_BYTES, 2);
                                hmx_w8a8::load_bias_bank(g_bias + 3 * hmx_w8a8::BIAS_BANK_BYTES, 3);
                                __asm__ __volatile__("mxclracc\n" ::: "memory");
                                for (uint32_t kt = 0; kt < k_tiles; kt += 32u) {
                                    const uint32_t n_kt = (k_tiles - kt < 32u) ? (k_tiles - kt) : 32u;
                                    const uint32_t a_r = hmx_w8a8::act_sm_range(n_kt);
                                    const uint32_t w_r = hmx_w8a8::wt_b_range(n_kt * (2u * hmx_w8a8::WT_TILE_BYTES));
                                    __asm__ __volatile__(
                                        "{\n"
                                        "    activation.ub = mxmem(%0, %1):deep:cm\n"
                                        "    weight.b = mxmem(%2, %3):deep\n"
                                        "}\n"
                                        :: "r"(act_base + size_t(kt) * hmx_w8a8::ACT_TILE_BYTES), "r"(a_r),
                                           "r"(gate_slot + size_t(kt) * (2u * hmx_w8a8::WT_TILE_BYTES)), "r"(w_r) : "memory");
                                }
                                __asm__ __volatile__(
                                    "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                                    "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                                    "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                                    "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                                    :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                                       "r"(out_slot + 0 * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 1 * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 2 * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 3 * hmx_w8a8::ACT_TILE_BYTES), "r"(cm_rng) : "memory");

                                // Up 64x64 INT8 HMX
                                hmx_w8a8::load_bias_bank(u_bias + 0 * hmx_w8a8::BIAS_BANK_BYTES, 0);
                                hmx_w8a8::load_bias_bank(u_bias + 1 * hmx_w8a8::BIAS_BANK_BYTES, 1);
                                hmx_w8a8::load_bias_bank(u_bias + 2 * hmx_w8a8::BIAS_BANK_BYTES, 2);
                                hmx_w8a8::load_bias_bank(u_bias + 3 * hmx_w8a8::BIAS_BANK_BYTES, 3);
                                __asm__ __volatile__("mxclracc\n" ::: "memory");
                                for (uint32_t kt = 0; kt < k_tiles; kt += 32u) {
                                    const uint32_t n_kt = (k_tiles - kt < 32u) ? (k_tiles - kt) : 32u;
                                    const uint32_t a_r = hmx_w8a8::act_sm_range(n_kt);
                                    const uint32_t w_r = hmx_w8a8::wt_b_range(n_kt * (2u * hmx_w8a8::WT_TILE_BYTES));
                                    __asm__ __volatile__(
                                        "{\n"
                                        "    activation.ub = mxmem(%0, %1):deep:cm\n"
                                        "    weight.b = mxmem(%2, %3):deep\n"
                                        "}\n"
                                        :: "r"(act_base + size_t(kt) * hmx_w8a8::ACT_TILE_BYTES), "r"(a_r),
                                           "r"(up_slot + size_t(kt) * (2u * hmx_w8a8::WT_TILE_BYTES)), "r"(w_r) : "memory");
                                }
                                uint8_t *u_last = out_slot + 7 * hmx_w8a8::ACT_TILE_BYTES;
                                __asm__ __volatile__(
                                    "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                                    "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                                    "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                                    "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                                    :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                                       "r"(out_slot + 4 * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 5 * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 6 * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(u_last), "r"(cm_rng) : "memory");

                                flush_prev_out();
                                if (rt == 0) release_prev_g();
                                prev_probe_ptr = u_last;
                                prev_sl = sl;
                                prev_out_t = ++out_t;
                                prev_exp = ae.expert;
                                prev_p = int32_t(p);
                                prev_rt = rt;
                                has_prev = true;
                            }
                            release_prev_g();
                            prev_g0 = g_gate;
                            prev_g1 = g;
                            has_prev_g = true;
                        }
                    }
                    flush_prev_out();
                    release_prev_g();
                    hmx_unlock();
                    while (__atomic_load_n(&stored, __ATOMIC_ACQUIRE) < unsigned(total_out_tasks))
                        if (!help_store()) hmx2_spin();
                    if (hvx_locked) qurt_hvx_unlock();
                    return;
                }
                const unsigned w = part - 1;
                udma_ring &ring = hmx_w8a8::g_w8a8_udma_rings[part];
                uint8_t *stage = vtcm + udma_off + size_t(w) * u_inflight * udma_unit;
                const int64_t n_my = int64_t(w) < total_items ? (total_items - int64_t(w) + n_prods - 1) / n_prods : 0;
                udma_descriptor *pend[2] = {};
                for (int64_t i = 0; i < n_my && i < int64_t(u_inflight); ++i) {
                    const int64_t gi = w + i * n_prods;
                    pend[i] = hmx_w8a8::udma_push_contig_v81(ring, item_src(gi), stage + size_t(i) * udma_unit, item_udma_bytes(gi), true);
                }
                for (int64_t i = 0; i < n_my; ++i) {
                    const unsigned idx = unsigned(i);
                    while (idx >= __atomic_load_n(&prods[w].consumed, __ATOMIC_ACQUIRE) + buffers)
                        if (!help_store()) hmx2_spin();
                    uint8_t *buf = stage + size_t(i % u_inflight) * udma_unit;
                    udma_wait(pend[i % u_inflight]);
                    const int64_t gi = w + i * n_prods;
                    uint8_t *dst_slot = vtcm + wt_off + size_t(w * buffers + (idx % buffers)) * slot_wt_stride;
                    uint8_t *dst_bias = dst_slot + pair_wt_bytes;
                    float *dst_dw = reinterpret_cast<float *>(dst_bias + pair_bias_bytes);
                    if (!item_is_up(gi)) {
                        for (uint32_t sub = 0; sub < 2u; ++sub)
                            moe_w8a8_rescale_panel<Fg, fwht_gu, I8Layout>(
                                buf + size_t(sub) * g_panel_bytes, g_units,
                                dst_slot + sub * hmx_w8a8::WT_TILE_BYTES, 2u * hmx_w8a8::WT_TILE_BYTES,
                                dst_dw + sub * 32u,
                                reinterpret_cast<HVX_Vector *>(dst_bias + (sub * 2u) * hmx_w8a8::BIAS_BANK_BYTES));
                    } else {
                        for (uint32_t sub = 0; sub < 2u; ++sub)
                            moe_w8a8_rescale_panel<Fu, fwht_gu, I8Layout>(
                                buf + size_t(sub) * u_panel_bytes, u_units,
                                dst_slot + sub * hmx_w8a8::WT_TILE_BYTES, 2u * hmx_w8a8::WT_TILE_BYTES,
                                dst_dw + sub * 32u,
                                reinterpret_cast<HVX_Vector *>(dst_bias + (sub * 2u) * hmx_w8a8::BIAS_BANK_BYTES));
                    }
                    if (i + u_inflight < n_my) {
                        const int64_t gn = w + (i + u_inflight) * n_prods;
                        pend[i % u_inflight] = hmx_w8a8::udma_push_contig_v81(ring, item_src(gn), buf, item_udma_bytes(gn), true);
                    }
                    __atomic_store_n(&prods[w].produced, idx + 1, __ATOMIC_RELEASE);
                }
                while (__atomic_load_n(&stored, __ATOMIC_ACQUIRE) < unsigned(total_out_tasks))
                    if (!help_store()) hmx2_spin();
            };
            uint64_t tgu0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(run_fn) *>(o))(p, ps); }, &run_fn);
            g_moe_hmx_stats.gu_us += HAP_perf_get_time_us() - tgu0;
            b0 = b1;
        }
    }

    // ============ PHASE 2: DOWN (64x64 INT8 HMX + H-sliced VTCM-resident FP32 out_vtcm accumulator) ============
    {
        using dfmt = kq_format<Fd>;
        const uint32_t k_tiles = uint32_t(F / 32);
        const int64_t dn_pairs = H / 64;
        const uint32_t d_units = uint32_t(F / kq_unit_k<Fd>());
        const uint32_t d_panel_bytes = d_units * uint32_t(dfmt::unit_bytes);
        const uint32_t d_pair_udma = 2u * d_panel_bytes;
        const int64_t down_row = kq_row_bytes<Fd>(F);

        const uint32_t pair_wt_bytes = k_tiles * 2u * hmx_w8a8::WT_TILE_BYTES;  // 32 KB for F=512.
        const uint32_t pair_bias_bytes = 4u * hmx_w8a8::BIAS_BANK_BYTES;       // 1 KB
        const uint32_t pair_dw_bytes = 2u * 128u;                              // 256 B
        const uint32_t slot_wt_stride = (pair_wt_bytes + pair_bias_bytes + pair_dw_bytes + 2047u) & ~2047u;  // 34 KB
        const uint32_t udma_unit = (d_pair_udma + 2047u) & ~2047u;
        const unsigned buffers = 2u;
        const unsigned u_inflight = 2u;
        constexpr unsigned n_dn_owners = n_prods;
        const unsigned q_cap = 8u;
        const uint32_t q_slot_stride = (4u * hmx_w8a8::ACT_TILE_BYTES + 256u + 2047u) & ~2047u;  // 10 KB
        const uint32_t q_bytes = n_dn_owners * q_cap * q_slot_stride;          // 560 KB
        const uint32_t wt_bytes = n_prods * buffers * slot_wt_stride;          // 476 KB
        const uint32_t udma_bytes = n_prods * u_inflight * udma_unit;          // 280-392 KB
        const uint32_t rt_act_bytes = k_tiles * hmx_w8a8::ACT_TILE_BYTES;      // 32 KB per 64-row tile.

        const uint32_t non_act_base = q_bytes + wt_bytes + udma_bytes + 4096u;
        int64_t n_h_slices = 1;
        bool out_in_vtcm = false;
        uint32_t out_vtcm_bytes = 0u;
        for (int64_t ns = 1; ns <= 4 && !out_in_vtcm; ns <<= 1) {
            if (ns > 1 && (dn_pairs % ns) != 0) continue;
            const uint32_t sob = (uint32_t(T * (H / ns) * 4) + 2047u) & ~2047u;
            if (non_act_base + sob + 16u * rt_act_bytes <= hmx_vtcm_bytes) {
                n_h_slices = ns;
                out_vtcm_bytes = sob;
                out_in_vtcm = true;
            }
        }
        const uint32_t fixed_non_act = non_act_base + out_vtcm_bytes;
        if (fixed_non_act + rt_act_bytes > hmx_vtcm_bytes) {
            release_vtcm();
            return false;
        }
        int32_t max_batch_rt = int32_t((hmx_vtcm_bytes - fixed_non_act) / rt_act_bytes);
        if (max_batch_rt > 64) max_batch_rt = 64;

        uint32_t off = 0u;
        const uint32_t out_off = off; off += out_vtcm_bytes;
        const uint32_t act_off = off; off += uint32_t(max_batch_rt) * rt_act_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t q_off = off; off += q_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t wt_off = off; off += wt_bytes;
        off = (off + 2047u) & ~2047u;
        const uint32_t udma_off = off;
        float *const out_vtcm = out_in_vtcm ? reinterpret_cast<float *>(vtcm + out_off) : nullptr;
        const int64_t slice_pairs = dn_pairs / n_h_slices;
        const int64_t slice_H = H / n_h_slices;
        bool contig_out_any = out_in_vtcm && (T >= 64) && (uint64_t(H) * 4ull <= 0xffffu);
        if (contig_out_any) {
            for (int64_t t = 1; t < T; ++t) {
                if (out_rows[t] != out_rows[0] + t * H) { contig_out_any = false; break; }
            }
        }
        const bool contig_out = contig_out_any && (n_h_slices == 1) && (uint64_t(H) * 4ull * 4ull <= 0xffffu);

        // Quantize all T*K rows of s.act -> s.act_codes (uint8[T*K*F]) + s.act_scales (float[T*K]) ONCE.
        uint8_t *const act_u8 = reinterpret_cast<uint8_t *>(s.act_codes);
        float *const act_da = s.act_scales;
        {
            const int64_t total_slots = T * K;
            auto quant_act = [&](unsigned part, unsigned parts) {
                const int64_t sl0 = total_slots * part / parts, sl1 = total_slots * (part + 1) / parts;
                for (int64_t sl = sl0; sl < sl1; ++sl) {
                    float *row = s.act + sl * F;
                    moe_w8a8_quantize_row_u8<fwht_dn>(row, row, act_u8 + sl * F, act_da[sl], F);
                }
            };
            uint64_t tqa0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(quant_act) *>(o))(p, ps); }, &quant_act);
            g_moe_hmx_stats.pack_dn_us += HAP_perf_get_time_us() - tqa0;
        }
        bool p2_bypass = false;
        if (T >= 64) {
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
            hmx_w8a8::l2_dirty_clear_all();
            hmx_w8a8::g_ddr_bypass_n = 0u;
            p2_bypass = true;
        }

        const bool k_pow2 = (K & (K - 1)) == 0;
        const int k_shift = k_pow2 ? __builtin_ctz(K) : 0;
        auto slot_tok = [&](int32_t sl) -> int64_t { return k_pow2 ? (int64_t(sl) >> k_shift) : (int64_t(sl) / K); };

        for (int64_t hs = 0; hs < n_h_slices; ++hs) {
            const int64_t pair_start = hs * slice_pairs;
            const int64_t col_base = hs * slice_H;
            {
                const float *const sb = s.shared_in();
                const int nv_h = int(slice_H / 32);
                auto init_out = [&](unsigned part, unsigned parts) {
                    const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                    for (int64_t t = t0; t < t1; ++t) {
                        const HVX_Vector ws = hvx_splat_sf(s.shared_weight[t]);
                        const HVX_UVector *src = reinterpret_cast<const HVX_UVector *>(sb + t * H + col_base);
                        if (out_in_vtcm) {
                            HVX_Vector *dst = reinterpret_cast<HVX_Vector *>(out_vtcm + t * slice_H);
                            for (int i = 0; i < nv_h; ++i) dst[i] = Q6_Vsf_vmpy_VsfVsf(ws, src[i]);
                        } else {
                            float *dst = out_rows[t] + col_base;
                            for (int i = 0; i < nv_h; ++i)
                                *reinterpret_cast<HVX_UVector *>(dst + i * 32) = Q6_Vsf_vmpy_VsfVsf(ws, src[i]);
                        }
                    }
                };
                uint64_t ti0 = HAP_perf_get_time_us();
                parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(init_out) *>(o))(p, ps); }, &init_out);
                g_moe_hmx_stats.init_us += HAP_perf_get_time_us() - ti0;
            }

        for (int b0 = 0; b0 < n_active; ) {
            int b1 = b0, batch_rt = 0;
            while (b1 < n_active && (batch_rt == 0 || batch_rt + active[b1].n_rt <= max_batch_rt)) {
                active[b1].rt0 = batch_rt;
                batch_rt += active[b1].n_rt;
                ++b1;
            }
            if (batch_rt > max_batch_rt) { release_vtcm(); return false; }
            const int n_exp_b = b1 - b0;
            const int64_t total_items = int64_t(n_exp_b) * slice_pairs;

            // Step 2a: Pack 64-row CM uint8 tiles of s.act into VTCM
            auto pack_dn = [&](unsigned part, unsigned parts) {
                const int64_t rt0 = int64_t(batch_rt) * part / parts;
                const int64_t rt1 = int64_t(batch_rt) * (part + 1) / parts;
                if (rt0 >= rt1) return;
                const HVX_Vector v_zp = Q6_Vb_vsplat_R(0x80);
                int cur_bi = b0;
                for (int64_t grt = rt0; grt < rt1; ++grt) {
                    while (cur_bi + 1 < b1 && active[cur_bi + 1].rt0 <= grt) ++cur_bi;
                    while (cur_bi > b0 && active[cur_bi].rt0 > grt) --cur_bi;
                    const auto &ae = active[cur_bi];
                    const int32_t lrt = int32_t(grt) - ae.rt0;
                    const int32_t row_base = lrt * 64;
                    const int32_t nr = ae.n_rows - row_base < 64 ? (ae.n_rows - row_base) : 64;
                    const int32_t *slots_e = s.expert_slots + s.expert_start[ae.expert] + row_base;
                    uint8_t *rt_base = vtcm + act_off + size_t(grt) * rt_act_bytes;
                    for (uint32_t rg = 0; rg < 16u; ++rg) {
                        const int32_t r0 = int32_t(rg * 4u);
                        if (r0 >= nr) {
                            for (uint32_t kt = 0; kt < k_tiles; ++kt)
                                reinterpret_cast<HVX_Vector *>(rt_base + size_t(kt) * hmx_w8a8::ACT_TILE_BYTES)[rg] = v_zp;
                            continue;
                        }
                        const uint8_t *p0 = act_u8 + int64_t(slots_e[r0 + 0]) * F;
                        const uint8_t *p1 = (r0 + 1 < nr) ? (act_u8 + int64_t(slots_e[r0 + 1]) * F) : s_zp_row;
                        const uint8_t *p2 = (r0 + 2 < nr) ? (act_u8 + int64_t(slots_e[r0 + 2]) * F) : s_zp_row;
                        const uint8_t *p3 = (r0 + 3 < nr) ? (act_u8 + int64_t(slots_e[r0 + 3]) * F) : s_zp_row;
                        moe_w8a8_pack_quad_cm(rt_base, rg, F, p0, p1, p2, p3);
                    }
                }
            };
            uint64_t tp0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pack_dn) *>(o))(p, ps); }, &pack_dn);
            g_moe_hmx_stats.pack_dn_us += HAP_perf_get_time_us() - tp0;

            // Step 2b: Producer-consumer 64x64 INT8 HMX Down with disjoint per-worker pair ownership.
            moe_hmx_prod_state prods[n_prods] = {};
            moe_w8_dn_queue queues[n_dn_owners] = {};
            unsigned hmx_done = 0;

            auto item_src = [&](int64_t g) -> const unsigned char * {
                const int bi = b0 + int(g / slice_pairs);
                const int64_t p = pair_start + (g % slice_pairs);
                return down_stack + (int64_t(active[bi].expert) * H + p * 64) * down_row;
            };

            auto drain_one = [&](unsigned ow) -> bool {
                moe_w8_dn_queue &q = queues[ow];
                const unsigned tail = q.tail;
                if (tail >= __atomic_load_n(&q.head, __ATOMIC_ACQUIRE)) return false;
                const unsigned sl = tail % q_cap;
                const moe_w8_dn_item it = q.items[sl];
                const uint8_t *slot_p = vtcm + q_off + size_t(ow * q_cap + sl) * q_slot_stride;
                const float *dw_p = reinterpret_cast<const float *>(slot_p + 4u * hmx_w8a8::ACT_TILE_BYTES);
                const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
                const int32_t *slots_e = s.expert_slots + s.expert_start[it.expert];
                const int32_t nr = s.expert_start[it.expert + 1] - s.expert_start[it.expert];
                const int32_t base_r = it.rt * 64;
                for (uint32_t rg = 0; rg < 16u; ++rg) {
                    const int32_t r0 = base_r + int32_t(rg * 4u);
                    if (r0 >= nr) break;
                    const int32_t nv = (nr - r0 < 4) ? (nr - r0) : 4;
                    const int32_t sl0 = slots_e[r0 + 0];
                    const int32_t sl1 = (nv > 1) ? slots_e[r0 + 1] : sl0;
                    const int32_t sl2 = (nv > 2) ? slots_e[r0 + 2] : sl0;
                    const int32_t sl3 = (nv > 3) ? slots_e[r0 + 3] : sl0;
                    const HVX_Vector d0 = hvx_f32(act_da[sl0] * s.slot_weight[sl0]);
                    const HVX_Vector d1 = hvx_f32(act_da[sl1] * s.slot_weight[sl1]);
                    const HVX_Vector d2 = hvx_f32(act_da[sl2] * s.slot_weight[sl2]);
                    const HVX_Vector d3 = hvx_f32(act_da[sl3] * s.slot_weight[sl3]);
                    const int64_t t0 = slot_tok(sl0), t1 = slot_tok(sl1), t2 = slot_tok(sl2), t3 = slot_tok(sl3);
                    for (uint32_t sub = 0; sub < 2u; ++sub) {
                        const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_p + sub * 32u);
                        const HVX_Vector hi = Q6_V_vxor_VV(
                            reinterpret_cast<const HVX_Vector *>(slot_p + (sub * 2 + 0) * hmx_w8a8::ACT_TILE_BYTES)[rg], sign_80);
                        const HVX_Vector lo =
                            reinterpret_cast<const HVX_Vector *>(slot_p + (sub * 2 + 1) * hmx_w8a8::ACT_TILE_BYTES)[rg];
                        const HVX_VectorPair p16 = Q6_W_vshuff_VVR(hi, lo, -1);
                        const HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(p16));
                        const HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(p16));
                        const HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p01)), Q6_Vsf_vmpy_VsfVsf(dw, d0));
                        const HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p01)), Q6_Vsf_vmpy_VsfVsf(dw, d1));
                        const HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(p23)), Q6_Vsf_vmpy_VsfVsf(dw, d2));
                        const HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(p23)), Q6_Vsf_vmpy_VsfVsf(dw, d3));
                        const int64_t col_off = int64_t(it.pair_p * 2 + int32_t(sub)) * 32;
                        if (out_in_vtcm) {
                            const int64_t col_vtcm = col_off - col_base;
                            auto *o0 = reinterpret_cast<HVX_Vector *>(out_vtcm + t0 * slice_H + col_vtcm);
                            *o0 = Q6_Vsf_vadd_VsfVsf(*o0, v0);
                            if (nv > 1) { auto *o1 = reinterpret_cast<HVX_Vector *>(out_vtcm + t1 * slice_H + col_vtcm); *o1 = Q6_Vsf_vadd_VsfVsf(*o1, v1); }
                            if (nv > 2) { auto *o2 = reinterpret_cast<HVX_Vector *>(out_vtcm + t2 * slice_H + col_vtcm); *o2 = Q6_Vsf_vadd_VsfVsf(*o2, v2); }
                            if (nv > 3) { auto *o3 = reinterpret_cast<HVX_Vector *>(out_vtcm + t3 * slice_H + col_vtcm); *o3 = Q6_Vsf_vadd_VsfVsf(*o3, v3); }
                        } else {
                            auto *o0 = reinterpret_cast<HVX_UVector *>(out_rows[t0] + col_off);
                            *o0 = Q6_Vsf_vadd_VsfVsf(*o0, v0);
                            if (nv > 1) { auto *o1 = reinterpret_cast<HVX_UVector *>(out_rows[t1] + col_off); *o1 = Q6_Vsf_vadd_VsfVsf(*o1, v1); }
                            if (nv > 2) { auto *o2 = reinterpret_cast<HVX_UVector *>(out_rows[t2] + col_off); *o2 = Q6_Vsf_vadd_VsfVsf(*o2, v2); }
                            if (nv > 3) { auto *o3 = reinterpret_cast<HVX_UVector *>(out_rows[t3] + col_off); *o3 = Q6_Vsf_vadd_VsfVsf(*o3, v3); }
                        }
                    }
                }
                __atomic_store_n(&q.tail, tail + 1, __ATOMIC_RELEASE);
                return true;
            };

            auto run_fn = [&](unsigned part, unsigned) {
                if (part == 0) {
                    bool hvx_locked = false;
                    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
                    if (!hmx_lock()) __builtin_trap();
                    constexpr unsigned DN_DELAY = 4;
                    struct dn_pend_t {
                        uint8_t *probe_ptr;
                        unsigned ow, sl, head_next;
                        moe_w8_dn_item item;
                        int64_t rel_g;  // -1 if none
                    };
                    dn_pend_t pfifo[DN_DELAY] = {};
                    unsigned pf_head = 0, pf_tail = 0;
                    unsigned local_head[n_dn_owners] = {};
                    auto pop_one = [&]() {
                        if (pf_tail >= pf_head) return;
                        const dn_pend_t &e = pfifo[pf_tail++ % DN_DELAY];
                        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(e.probe_ptr);
                        (void)probe;
                        queues[e.ow].items[e.sl] = e.item;
                        __atomic_store_n(&queues[e.ow].head, e.head_next, __ATOMIC_RELEASE);
                        if (e.rel_g >= 0)
                            __atomic_fetch_add(&prods[unsigned(e.rel_g % n_prods)].consumed, 1u, __ATOMIC_RELEASE);
                    };
                    auto drain_all = [&]() { while (pf_tail < pf_head) pop_one(); };

                    int64_t g = 0;
                    for (int bi = b0; bi < b1; ++bi) {
                        const auto &ae = active[bi];
                        for (int64_t lp = 0; lp < slice_pairs; ++lp, ++g) {
                            const int64_t p = pair_start + lp;
                            const unsigned w = unsigned(g % n_prods), idx = unsigned(g / n_prods);
                            while (__atomic_load_n(&prods[w].produced, __ATOMIC_ACQUIRE) <= idx) {
                                if (pf_tail < pf_head) pop_one();
                                else hmx2_spin();
                            }
                            const uint8_t *wt_slot = vtcm + wt_off + size_t(w * buffers + (idx % buffers)) * slot_wt_stride;
                            const uint8_t *bias_p = wt_slot + pair_wt_bytes;
                            const uint8_t *dw_src = bias_p + pair_bias_bytes;
                            const unsigned ow = unsigned(lp % n_dn_owners);
                            moe_w8_dn_queue &q = queues[ow];
                            hmx_w8a8::load_bias_bank(bias_p + 0 * hmx_w8a8::BIAS_BANK_BYTES, 0);
                            hmx_w8a8::load_bias_bank(bias_p + 1 * hmx_w8a8::BIAS_BANK_BYTES, 1);
                            hmx_w8a8::load_bias_bank(bias_p + 2 * hmx_w8a8::BIAS_BANK_BYTES, 2);
                            hmx_w8a8::load_bias_bank(bias_p + 3 * hmx_w8a8::BIAS_BANK_BYTES, 3);
                            for (int32_t rt = 0; rt < ae.n_rt; ++rt) {
                                const unsigned head = local_head[ow];
                                if (head - __atomic_load_n(&q.tail, __ATOMIC_ACQUIRE) >= q_cap) {
                                    drain_all();
                                    while (head - __atomic_load_n(&q.tail, __ATOMIC_ACQUIRE) >= q_cap) hmx2_spin();
                                }
                                const unsigned sl = head % q_cap;
                                uint8_t *out_slot = vtcm + q_off + size_t(ow * q_cap + sl) * q_slot_stride;
                                auto *dw_dst = reinterpret_cast<HVX_Vector *>(out_slot + 4u * hmx_w8a8::ACT_TILE_BYTES);
                                dw_dst[0] = reinterpret_cast<const HVX_Vector *>(dw_src)[0];
                                dw_dst[1] = reinterpret_cast<const HVX_Vector *>(dw_src)[1];

                                const uint8_t *act_base = vtcm + act_off + size_t(ae.rt0 + rt) * rt_act_bytes;
                                __asm__ __volatile__("mxclracc\n" ::: "memory");
                                for (uint32_t kt = 0; kt < k_tiles; kt += 32u) {
                                    const uint32_t n_kt = (k_tiles - kt < 32u) ? (k_tiles - kt) : 32u;
                                    const uint32_t a_r = hmx_w8a8::act_sm_range(n_kt);
                                    const uint32_t w_r = hmx_w8a8::wt_b_range(n_kt * (2u * hmx_w8a8::WT_TILE_BYTES));
                                    __asm__ __volatile__(
                                        "{\n"
                                        "    activation.ub = mxmem(%0, %1):deep:cm\n"
                                        "    weight.b = mxmem(%2, %3):deep\n"
                                        "}\n"
                                        :: "r"(act_base + size_t(kt) * hmx_w8a8::ACT_TILE_BYTES), "r"(a_r),
                                           "r"(wt_slot + size_t(kt) * (2u * hmx_w8a8::WT_TILE_BYTES)), "r"(w_r) : "memory");
                                }
                                uint8_t *o3 = out_slot + 3u * hmx_w8a8::ACT_TILE_BYTES;
                                __asm__ __volatile__(
                                    "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                                    "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                                    "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                                    "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                                    :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                                       "r"(out_slot + 0u * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 1u * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(out_slot + 2u * hmx_w8a8::ACT_TILE_BYTES),
                                       "r"(o3), "r"(cm_rng) : "memory");

                                if (pf_head - pf_tail == DN_DELAY) pop_one();
                                pfifo[pf_head++ % DN_DELAY] = {
                                    o3, ow, sl, head + 1, {ae.expert, int32_t(p), rt},
                                    (rt + 1 == ae.n_rt) ? g : -1LL
                                };
                                local_head[ow] = head + 1;
                            }
                        }
                    }
                    drain_all();
                    hmx_unlock();
                    __atomic_store_n(&hmx_done, 1u, __ATOMIC_RELEASE);
                    if (hvx_locked) qurt_hvx_unlock();
                    return;
                }
                const unsigned w = part - 1;
                udma_ring &ring = hmx_w8a8::g_w8a8_udma_rings[part];
                uint8_t *stage = vtcm + udma_off + size_t(w) * u_inflight * udma_unit;
                const int64_t n_my = int64_t(w) < total_items ? (total_items - int64_t(w) + n_prods - 1) / n_prods : 0;
                udma_descriptor *pend[2] = {};
                for (int64_t i = 0; i < n_my && i < int64_t(u_inflight); ++i)
                    pend[i] = hmx_w8a8::udma_push_contig_v81(ring, item_src(w + i * n_prods), stage + size_t(i) * udma_unit, d_pair_udma, true);
                for (int64_t i = 0; i < n_my; ++i) {
                    const unsigned idx = unsigned(i);
                    while (idx >= __atomic_load_n(&prods[w].consumed, __ATOMIC_ACQUIRE) + buffers)
                        if (!drain_one(w)) hmx2_spin();
                    uint8_t *buf = stage + size_t(i % u_inflight) * udma_unit;
                    udma_wait(pend[i % u_inflight]);
                    uint8_t *dst_slot = vtcm + wt_off + size_t(w * buffers + (idx % buffers)) * slot_wt_stride;
                    uint8_t *dst_bias = dst_slot + pair_wt_bytes;
                    float *dst_dw = reinterpret_cast<float *>(dst_bias + pair_bias_bytes);
                    for (uint32_t sub = 0; sub < 2u; ++sub)
                        moe_w8a8_rescale_panel<Fd, fwht_dn, I8Layout>(
                            buf + size_t(sub) * d_panel_bytes, d_units,
                            dst_slot + sub * hmx_w8a8::WT_TILE_BYTES, 2u * hmx_w8a8::WT_TILE_BYTES,
                            dst_dw + sub * 32u,
                            reinterpret_cast<HVX_Vector *>(dst_bias + (sub * 2u) * hmx_w8a8::BIAS_BANK_BYTES));
                    if (i + u_inflight < n_my)
                        pend[i % u_inflight] = hmx_w8a8::udma_push_contig_v81(ring, item_src(w + (i + u_inflight) * n_prods), buf, d_pair_udma, true);
                    __atomic_store_n(&prods[w].produced, idx + 1, __ATOMIC_RELEASE);
                }
                while (!__atomic_load_n(&hmx_done, __ATOMIC_ACQUIRE)
                       || queues[w].tail < __atomic_load_n(&queues[w].head, __ATOMIC_ACQUIRE))
                    if (!drain_one(w)) hmx2_spin();
            };
            uint64_t tdn0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(run_fn) *>(o))(p, ps); }, &run_fn);
            g_moe_hmx_stats.dn_us += HAP_perf_get_time_us() - tdn0;
            b0 = b1;
        }

        // Stream final FP32 slice outputs from VTCM -> out_rows (bypass=1 UDMA when contiguous)
        if (out_in_vtcm) {
            auto copy_out = [&](unsigned part, unsigned parts) {
                const int64_t t0 = T * part / parts, t1 = T * (part + 1) / parts;
                if (t0 >= t1) return;
                if (contig_out) {
                    const uint64_t rbytes = uint64_t(H) * 4ull;
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *pend[4] = {};
                    int64_t pushed = 0;
                    for (int64_t t = t0; t < t1; t += 4) {
                        const int64_t cnt = (t + 4 <= t1) ? 4 : (t1 - t);
                        if (pushed >= 4) udma_wait(pend[pushed & 3]);
                        pend[pushed & 3] = p2_bypass
                            ? udma_push(ring, out_vtcm + t * H, out_rows[0] + t * H, unsigned(cnt * rbytes))
                            : udma_push_l2(ring, out_vtcm + t * H, out_rows[0] + t * H, unsigned(cnt * rbytes));
                        ++pushed;
                    }
                    for (int64_t i = (pushed > 4 ? pushed - 4 : 0); i < pushed; ++i)
                        udma_wait(pend[i & 3]);
                    return;
                }
                if (contig_out_any) {
                    const uint64_t srbytes = uint64_t(slice_H) * 4ull;
                    const uint64_t hrbytes = uint64_t(H) * 4ull;
                    udma_ring &ring = g_udma_rings[part];
                    udma_descriptor *pend[4] = {};
                    int64_t pushed = 0;
                    for (int64_t t = t0; t < t1; t += 4) {
                        const int64_t cnt = (t + 4 <= t1) ? 4 : (t1 - t);
                        if (pushed >= 4) udma_wait(pend[pushed & 3]);
                        pend[pushed & 3] = moe_udma_push_2d_l2(ring, out_vtcm + t * slice_H, out_rows[0] + t * H + col_base,
                                                              unsigned(srbytes), unsigned(cnt),
                                                              unsigned(srbytes), unsigned(hrbytes), p2_bypass);
                        ++pushed;
                    }
                    for (int64_t i = (pushed > 4 ? pushed - 4 : 0); i < pushed; ++i)
                        udma_wait(pend[i & 3]);
                    return;
                }
                const int nv = int(slice_H / 32);
                for (int64_t t = t0; t < t1; ++t) {
                    const HVX_Vector *__restrict src = reinterpret_cast<const HVX_Vector *>(out_vtcm + t * slice_H);
                    float *__restrict dst = out_rows[t] + col_base;
                    if (!(reinterpret_cast<uintptr_t>(dst) & 127)) {
                        HVX_Vector *__restrict d = reinterpret_cast<HVX_Vector *>(dst);
                        for (int i = 0; i < nv; ++i) d[i] = src[i];
                    } else {
                        for (int i = 0; i < nv; ++i) *reinterpret_cast<HVX_UVector *>(dst + i * 32) = src[i];
                    }
                }
            };
            uint64_t tc0 = HAP_perf_get_time_us();
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(copy_out) *>(o))(p, ps); }, &copy_out);
            g_moe_hmx_stats.init_us += HAP_perf_get_time_us() - tc0;
        }
        }
        if (out_in_vtcm && p2_bypass && (contig_out || contig_out_any)) {
            hmx_w8a8::ddr_bypass_mark_clean(out_rows[0], uint64_t(T) * uint64_t(H) * sizeof(float));
        } else if (out_rows[0]) {
            hmx_w8a8::ddr_bypass_drop_overlap(out_rows[0], uint64_t(T) * uint64_t(H) * sizeof(float));
        }
    }

    release_vtcm();
    return true;
    }
}

#endif  // FTT_HEXAGON_W8A8_HMX

#endif

// Single-format gate-only (writes silu(gate) to s.act) or up-only (multiplies s.act *= up) for mixed Fg != Fu prefill.
template <kq_encoding Fw, bool IsUp, bool I8> struct moe_rows_single_job {
    const moe_rows_task *tasks;
    const int64_t *bounds;
    int64_t h, f, k;
    unsigned char *vtcm;
};

template <kq_encoding Fw, bool IsUp, bool I8> inline void moe_rows_single_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const moe_rows_single_job<Fw, IsUp, I8> *>(opaque);
    (void)parts;
    moe_rows_scratch &s = g_moe_rows;
    const int64_t first = job.bounds[part], last = job.bounds[part + 1];
    if (first >= last) return;
    const int64_t units = job.h / kq_unit_k<Fw>();
    const unsigned panel_bytes = unsigned(units * kq_format<Fw>::unit_bytes);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    int in_flight = int(q8_0_slot_bytes / panel_bytes);
    if (in_flight > 8) in_flight = 8;
    if (in_flight < 1) __builtin_trap();
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[8] = {};
    for (int i = 0; i < in_flight && first + i < last; ++i)
        pending[i] = udma_push(ring, job.tasks[first + i].w, slots + i * panel_bytes, panel_bytes);
    for (int64_t t = first; t < last; ++t) {
        const int b = int((t - first) % in_flight);
        udma_wait(pending[b]);
        const moe_rows_task &task = job.tasks[t];
        const unsigned char *panel = slots + b * panel_bytes;
        const int32_t *slot = s.expert_slots + s.expert_start[task.expert];
        const int64_t n = s.expert_start[task.expert + 1] - s.expert_start[task.expert];
        for (int64_t i = 0; i < n; ++i) {
            const int64_t sl = slot[i], row = sl / job.k;
            HVX_Vector acc = Q6_V_vzero();
            const kq_matvec_job mj{nullptr, 0, 0, reinterpret_cast<const uint32_t *>(s.x_codes + row * job.h),
                                   s.x_scales + row * (job.h / 32), s.x_sums + row * (job.h / 32), nullptr, nullptr,
                                   s.x_bias16 + row * (job.h / 16)};
            for (int64_t u = 0; u < units; ++u)
                acc = moe_dot<Fw, I8>(mj, panel + u * kq_format<Fw>::unit_bytes, u, acc);
            HVX_Vector *dst = reinterpret_cast<HVX_Vector *>(s.act + sl * job.f + int64_t(task.panel) * 32);
            if constexpr (!IsUp) {
                HVX_Vector g[1] = {acc}, v[1];
                hvx_sigmoid_gate_n(v, g, g);
                *dst = v[0];
            } else {
                *dst = Q6_Vsf_vmpy_VsfVsf(*dst, acc);
            }
        }
        if (t + in_flight < last)
            pending[b] = udma_push(ring, job.tasks[t + in_flight].w, slots + b * panel_bytes, panel_bytes);
    }
}

// T token rows, after moe_rows_reserve: the caller has written the rows' FP32 values to g_moe_rows.x and their
// shared-expert outputs to g_moe_rows.shared (T x H each); out_rows: the T result rows.
template <kq_encoding Fg, kq_encoding Fu, kq_encoding Fd, bool I8 = false>
inline void routed_experts_rows(int64_t T, const float *router, const unsigned char *gate_stack,
                                const unsigned char *up_stack, const unsigned char *down_stack,
                                const float *shared_gate, float *const *out_rows, int64_t H, int64_t E, int64_t F,
                                int K, bool normalize, bool scoring_sigmoid = false,
                                const float *router_bias = nullptr, float routed_scale = 1.0f) {
    moe_rows_scratch &s = g_moe_rows;
    struct reset_zero_copy_guard {
        moe_rows_scratch &sc;
        ~reset_zero_copy_guard() { sc.x_src = nullptr; sc.shared_src = nullptr; sc.x_hf_ready = false; }
    } _zc_guard{s};
    s.x_hf_ready = false;
    if (H > moe_max_hidden || H % 128 || F > moe_max_ff || F % 64 || K > moe_max_top_k || E > moe_max_experts || T > s.rows)
        __builtin_trap();
    const int64_t g_row = kq_row_bytes<Fg>(H), u_row = kq_row_bytes<Fu>(H), down_row = kq_row_bytes<Fd>(F);
    if (!moe_prepare<Fg, I8>(gate_stack, E * F, H) || !moe_prepare<Fu, I8>(up_stack, E * F, H) || !moe_prepare<Fd, I8>(down_stack, E * H, F))
        __builtin_trap();
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const bool try_hmx = (T >= 32 && H % kq_unit_k<Fg>() == 0 && H % kq_unit_k<Fu>() == 0
                          && H % 256 == 0 && F % kq_unit_k<Fd>() == 0 && F % 256 == 0 && pool_parts >= 2);
#else
    const bool try_hmx = false;
#endif
    unsigned char *hmx_vtcm = nullptr;
    unsigned char *vtcm = nullptr;
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (try_hmx) {
        act_handoff_drop();
        q8_0_matvec_vtcm_release();
        hmx_vtcm = hmx_acquire();
        vtcm = hmx_vtcm;
    }
#endif
    if (!vtcm) {
        vtcm = q8_0_vtcm();
        if (!vtcm) __builtin_trap();
    }
    // Router logits of every row: VTCM-resident exact IEEE FP32 HVX (fuses shared_gate dot), else streaming FP32 HVX.
    const bool router_vtcm_ok = hmx_vtcm && moe_rows_router_vtcm_fp32(router, T, H, E, hmx_vtcm, shared_gate);
    if (!router_vtcm_ok) {
        moe_rows_router_job rj{router, T, H, E, vtcm};
        parallel_parts(moe_rows_router_part, &rj);
    }
    struct rows_job {
        int64_t t, h, e;
        int k;
        bool normalize, scoring_sigmoid;
        const float *shared_gate, *router_bias;
        float routed_scale;
        bool skip_quant, skip_shared_gate;
    } qj{T, H, E, K, normalize, scoring_sigmoid, shared_gate, router_bias, routed_scale, hmx_vtcm != nullptr, router_vtcm_ok};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const rows_job *>(opaque);
        moe_rows_scratch &s = g_moe_rows;
        const float *const x_base = s.x_in();
        for (int64_t t = j.t * part / parts; t < j.t * (part + 1) / parts; ++t) {
            if (!j.skip_quant)
                moe_quantize_for<Fg, I8>(x_base + t * j.h, j.h, s.x_codes + t * j.h, s.x_scales + t * (j.h / 32),
                                         s.x_sums + t * (j.h / 32), s.x_bias16 + t * (j.h / 16));
            if (!j.skip_shared_gate) {
                if (j.shared_gate) {
                    const HVX_UVector *xv = reinterpret_cast<const HVX_UVector *>(x_base + t * j.h);
                    HVX_Vector g = Q6_V_vzero();
                    for (int64_t i = 0; i < j.h / 32; ++i)
                        g = Q6_Vsf_vadd_VsfVsf(g, Q6_Vsf_vmpy_VsfVsf(reinterpret_cast<const HVX_UVector *>(j.shared_gate)[i], xv[i]));
                    s.shared_weight[t] = 1.0f / (1.0f + expf(-hvx_sum_sf(g)));
                } else {
                    s.shared_weight[t] = 1.0f;
                }
            }
            int ids[moe_max_top_k];
            float weights[moe_max_top_k];
            moe_select(s.logits + t * j.e, j.e, j.k, j.normalize, ids, weights,
                       j.scoring_sigmoid, j.router_bias, j.routed_scale);
            for (int k = 0; k < j.k; ++k) {
                s.slot_expert[t * j.k + k] = ids[k];
                s.slot_weight[t * j.k + k] = weights[k];
            }
        }
    }, &qj);
    // Group slots (row * K + k) by expert (counting sort, rows ascending). A padded call's rows after the valid ones
    // go to no expert (their result is the shared expert's alone): as copies of one row they would all load the same
    // K experts. They are the last rows, so the valid rows keep their places in the experts' tiles.
    const int64_t routed_slots = valid_rows(T) * K;
    for (int64_t e = 0; e <= E; ++e) s.expert_start[e] = 0;
    for (int64_t sl = 0; sl < routed_slots; ++sl) ++s.expert_start[s.slot_expert[sl] + 1];
    for (int64_t e = 0; e < E; ++e) s.expert_start[e + 1] += s.expert_start[e];
    {
        int32_t fill[moe_max_experts];
        for (int64_t e = 0; e < E; ++e) fill[e] = s.expert_start[e];
        for (int64_t sl = 0; sl < routed_slots; ++sl) s.expert_slots[fill[s.slot_expert[sl]]++] = int32_t(sl);
    }
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (hmx_vtcm) {
#if defined(FTT_HEXAGON_Q4K_VRMPY)
        constexpr bool i8_layout = true;
#else
        constexpr bool i8_layout = I8;
#endif
        bool ok = false;
#if defined(FTT_HEXAGON_W8A8_HMX)
#ifndef FTT_MOE_W8A8_MIN_TOKS_PER_EXP
#define FTT_MOE_W8A8_MIN_TOKS_PER_EXP 256
#endif
        // OTF W8A8 MoE wins when average routed tokens per expert >= threshold (HMX-MAC bound);
        // for fine-grained 128E/256E MoE at T<=512 (16 tok/expert), 1-pass vlut16 FP16 HMX is faster.
        if (T >= 64 && T * int64_t(K) >= E * int64_t(FTT_MOE_W8A8_MIN_TOKS_PER_EXP)) {
            ok = moe_hmx_w8a8_prefill<i8_layout, Fg, Fu, Fd>(T, gate_stack, up_stack, down_stack, out_rows, H, E, F, K, hmx_vtcm);
        }
#endif
        if (!ok) {
            ok = moe_hmx_q4k_prefill<i8_layout, Fg, Fu, Fd>(T, gate_stack, up_stack, down_stack, out_rows, H, E, F, K, hmx_vtcm);
        }
        hmx_release();
        if (ok) return;
        vtcm = q8_0_vtcm();
        if (!vtcm) __builtin_trap();
        struct qx_job { int64_t t, h; } qxj{T, H};
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            const auto &j = *static_cast<const qx_job *>(opaque);
            moe_rows_scratch &s = g_moe_rows;
            const float *const x_base = s.x_in();
            for (int64_t t = j.t * part / parts; t < j.t * (part + 1) / parts; ++t)
                moe_quantize_for<Fg, I8>(x_base + t * j.h, j.h, s.x_codes + t * j.h, s.x_scales + t * (j.h / 32),
                                         s.x_sums + t * (j.h / 32), s.x_bias16 + t * (j.h / 16));
        }, &qxj);
    }
#endif
    // Gate/up panel list (gate then up of each panel), split over the parts by rows reduced, pairs kept whole.
    moe_rows_task *const tasks = s.tasks;
    int64_t bounds[pool_parts + 1];
    int64_t n = 0, work = 0;
    if constexpr (Fg == Fu) {
        for (int64_t e = 0; e < E; ++e) {
            const int64_t rows = s.expert_start[e + 1] - s.expert_start[e];
            if (!rows) continue;
            for (int64_t p = 0; p < F / 32; ++p) {
                const int64_t row = e * F + p * 32;
                tasks[n++] = moe_rows_task{gate_stack + row * g_row, int32_t(e), int32_t(p)};
                tasks[n++] = moe_rows_task{up_stack + row * u_row, int32_t(e), int32_t(p)};
                work += 2 * (rows + 4);  // the reductions and a panel's DMA
            }
        }
        {
            int64_t done = 0, at = 0;
            bounds[0] = 0;
            for (unsigned part = 1; part < pool_parts; ++part) {
                const int64_t target = work * part / pool_parts;
                while (at < n && done < target) {
                    done += 2 * (s.expert_start[tasks[at].expert + 1] - s.expert_start[tasks[at].expert] + 4);
                    at += 2;
                }
                bounds[part] = at;
            }
            bounds[pool_parts] = n;
        }
        moe_rows_job<Fg, Fd, I8> gj{tasks, bounds, H, F, K, vtcm, false, out_rows};
        parallel_parts(moe_rows_part<Fg, Fd, I8>, &gj);
    } else {
        auto build_single = [&](const unsigned char *stack, int64_t row_bytes) {
            n = 0;
            work = 0;
            for (int64_t e = 0; e < E; ++e) {
                const int64_t rows = s.expert_start[e + 1] - s.expert_start[e];
                if (!rows) continue;
                for (int64_t p = 0; p < F / 32; ++p) {
                    const int64_t row = e * F + p * 32;
                    tasks[n++] = moe_rows_task{stack + row * row_bytes, int32_t(e), int32_t(p)};
                    work += rows + 4;
                }
            }
            int64_t done = 0, at = 0;
            bounds[0] = 0;
            for (unsigned part = 1; part < pool_parts; ++part) {
                const int64_t target = work * part / pool_parts;
                while (at < n && done < target) {
                    done += s.expert_start[tasks[at].expert + 1] - s.expert_start[tasks[at].expert] + 4;
                    ++at;
                }
                bounds[part] = at;
            }
            bounds[pool_parts] = n;
        };
        build_single(gate_stack, g_row);
        moe_rows_single_job<Fg, false, I8> gj{tasks, bounds, H, F, K, vtcm};
        parallel_parts(moe_rows_single_part<Fg, false, I8>, &gj);
#if defined(FTT_HEXAGON_Q4K_VRMPY)
        constexpr bool rows_use_i8_g = (Fg == kq_encoding::q4_k);
        constexpr bool rows_use_i8_u = (Fu == kq_encoding::q4_k);
#else
        constexpr bool rows_use_i8_g = (I8 && Fg == kq_encoding::q4_k);
        constexpr bool rows_use_i8_u = (I8 && Fu == kq_encoding::q4_k);
#endif
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        constexpr bool rows_need_re_u = ((rows_use_i8_g || (I8 && Fg == kq_encoding::q6_k))
                                         != (rows_use_i8_u || (I8 && Fu == kq_encoding::q6_k)));
#else
        constexpr bool rows_need_re_u = (rows_use_i8_g != rows_use_i8_u);
#endif
        if constexpr (rows_need_re_u) {
            struct qu_job { int64_t t, h; } quj{T, H};
            parallel_parts([](void *opaque, unsigned part, unsigned parts) {
                const auto &j = *static_cast<const qu_job *>(opaque);
                moe_rows_scratch &sc = g_moe_rows;
                const float *const x_base = sc.x_in();
                for (int64_t t = j.t * part / parts; t < j.t * (part + 1) / parts; ++t)
                    moe_quantize_for<Fu, I8>(x_base + t * j.h, j.h, sc.x_codes + t * j.h, sc.x_scales + t * (j.h / 32),
                                             sc.x_sums + t * (j.h / 32), sc.x_bias16 + t * (j.h / 16));
            }, &quj);
        }
        build_single(up_stack, u_row);
        moe_rows_single_job<Fu, true, I8> uj{tasks, bounds, H, F, K, vtcm};
        parallel_parts(moe_rows_single_part<Fu, true, I8>, &uj);
    }
    // Quantized activations per slot; each row's output starts as its gated shared expert.
    struct act_job { int64_t slots, f, t, h; float *const *out; } aj{T * K, F, T, H, out_rows};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const act_job *>(opaque);
        moe_rows_scratch &s = g_moe_rows;
        for (int64_t sl = j.slots * part / parts; sl < j.slots * (part + 1) / parts; ++sl)
            moe_quantize_for<Fd, I8>(s.act + sl * j.f, j.f, s.act_codes + sl * j.f, s.act_scales + sl * (j.f / 32),
                                     s.act_sums + sl * (j.f / 32), s.act_bias16 + sl * (j.f / 16));
        const float *const sb = s.shared_in();
        for (int64_t t = j.t * part / parts; t < j.t * (part + 1) / parts; ++t) {
            const HVX_Vector ws = hvx_splat_sf(s.shared_weight[t]);
            for (int64_t i = 0; i < j.h; i += 32)
                *reinterpret_cast<HVX_UVector *>(j.out[t] + i) =
                    Q6_Vsf_vmpy_VsfVsf(ws, *reinterpret_cast<const HVX_UVector *>(sb + t * j.h + i));
        }
    }, &aj);
    // Down panels by output column: part p owns columns [H * p / parts, ...) of every row.
    n = 0;
    bounds[0] = 0;
    for (unsigned part = 0; part < pool_parts; ++part) {
        for (int64_t p = (H / 32) * part / pool_parts; p < (H / 32) * (part + 1) / pool_parts; ++p)
            for (int64_t e = 0; e < E; ++e)
                if (s.expert_start[e + 1] > s.expert_start[e])
                    tasks[n++] = moe_rows_task{down_stack + (e * H + p * 32) * down_row, int32_t(e), int32_t(p)};
        bounds[part + 1] = n;
    }
    moe_rows_job<Fg, Fd, I8> dj{tasks, bounds, H, F, K, vtcm, true, out_rows};
    parallel_parts(moe_rows_part<Fg, Fd, I8>, &dj);
}

}  // namespace hexagon
}  // namespace ftt
