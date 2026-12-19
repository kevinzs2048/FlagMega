/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// IEEE FP32 vector math on HVX (-mhvx-ieee-fp), 32 lanes per vector.
//   exp: x = n ln2 + r (Cody-Waite, |r| <= ln2 / 2), e^r by its degree-7
//        Taylor polynomial (relative truncation < 6e-9), 2^n in the exponent
//        field; x clamped to [-87, 88].
//   reciprocal: bit-pattern estimate refined by three Newton steps, for
//        d in [1, 2^126].
//   silu(x) = x / (1 + exp(-x)) as x * reciprocal(1 + exp(-x)).
//   bf16 rounding: round-to-nearest-even on the low half, the integer rule of
//        ftt::to_bfloat16 (bit-identical to it).
// exp and silu agree with the scalar libm forms to a few ulp, not bitwise.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <stdint.h>
#include <string.h>

namespace ftt {
namespace hexagon {

// Row square sums an add kernel published for the norm_stats call right
// after it (the C++ renderer pairs the two calls): source is the add's
// result, rows x columns its dense shape.
struct row_stats_board {
    const float *source;
    long long rows, columns;
};
inline row_stats_board g_row_stats_board;
// Rows of one program (2048) times the four hyper-connection streams; HEXAGON_STREAM_ROWS in hexagon_fusion.py.
constexpr int64_t stream_rows_max = 8192;
alignas(128) inline float g_row_stats[stream_rows_max];

inline int32_t hvx_f32_bits(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return bits;
}

inline HVX_Vector hvx_f32(float value) {
    return Q6_V_vsplat_R(hvx_f32_bits(value));
}

inline HVX_Vector hvx_vmpy_qf32_scalar(HVX_Vector a, float s) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    return Q6_Vqf32_vmpy_VsfRsf(a, hvx_f32_bits(s));
#else
    return Q6_Vqf32_vmpy_VsfVsf(a, hvx_f32(s));
#endif
}

// qf32 / qf16 values outside qfloat arithmetic. From v79 a qfloat register holds bits that its 128-byte image
// lacks, and a store, a permute (vror, valign, vshuff), vmux or a plain register copy keeps only the image: after a
// cancellation the result can be off by orders of magnitude. hvx_pack_* gives the form that survives all of these
// (IEEE from v79, the qfloat itself before), hvx_add_* / hvx_sub_* take packed operands and return a qfloat, and
// hvx_unpack_* turns a packed value into IEEE.
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
inline HVX_Vector hvx_pack_qf32(HVX_Vector q) { return Q6_Vsf_equals_Vqf32(q); }
inline HVX_Vector hvx_pack_qf16(HVX_Vector q) { return Q6_Vhf_equals_Vqf16(q); }
inline HVX_Vector hvx_unpack_qf32(HVX_Vector p) { return p; }
inline HVX_Vector hvx_unpack_qf16(HVX_Vector p) { return p; }
inline HVX_Vector hvx_add_packed_qf32(HVX_Vector a, HVX_Vector b) { return Q6_Vqf32_vadd_VsfVsf(a, b); }
inline HVX_Vector hvx_sub_packed_qf32(HVX_Vector a, HVX_Vector b) { return Q6_Vqf32_vsub_VsfVsf(a, b); }
inline HVX_Vector hvx_add_packed_qf16(HVX_Vector a, HVX_Vector b) { return Q6_Vqf16_vadd_VhfVhf(a, b); }
inline HVX_Vector hvx_sub_packed_qf16(HVX_Vector a, HVX_Vector b) { return Q6_Vqf16_vsub_VhfVhf(a, b); }
#else
inline HVX_Vector hvx_pack_qf32(HVX_Vector q) { return q; }
inline HVX_Vector hvx_pack_qf16(HVX_Vector q) { return q; }
inline HVX_Vector hvx_unpack_qf32(HVX_Vector p) { return Q6_Vsf_equals_Vqf32(p); }
inline HVX_Vector hvx_unpack_qf16(HVX_Vector p) { return Q6_Vhf_equals_Vqf16(p); }
inline HVX_Vector hvx_add_packed_qf32(HVX_Vector a, HVX_Vector b) { return Q6_Vqf32_vadd_Vqf32Vqf32(a, b); }
inline HVX_Vector hvx_sub_packed_qf32(HVX_Vector a, HVX_Vector b) { return Q6_Vqf32_vsub_Vqf32Vqf32(a, b); }
inline HVX_Vector hvx_add_packed_qf16(HVX_Vector a, HVX_Vector b) { return Q6_Vqf16_vadd_Vqf16Vqf16(a, b); }
inline HVX_Vector hvx_sub_packed_qf16(HVX_Vector a, HVX_Vector b) { return Q6_Vqf16_vsub_Vqf16Vqf16(a, b); }
#endif

// The sum of all 64 lanes of a qf16 vector in lanes 0 and 1 (even and odd lanes apart), as FP16.
inline HVX_Vector hvx_hsum_pairs_qf16(HVX_Vector q) {
    HVX_Vector p = hvx_pack_qf16(q);
    for (int s = 64; s >= 4; s >>= 1) p = hvx_pack_qf16(hvx_add_packed_qf16(p, Q6_V_vror_VR(p, s)));
    return hvx_unpack_qf16(p);
}

// sum + x * x for a running FP32 sum that is kept in memory.
inline HVX_Vector hvx_add_square(HVX_Vector sum, HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(x, x), sum));
}

inline HVX_Vector hvx_exp(HVX_Vector x) {
    x = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(x, hvx_f32(-87.0f)), hvx_f32(87.0f));
    const HVX_Vector magic = hvx_f32(12582912.0f);  // 1.5 * 2^23
    const HVX_Vector shifted = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(hvx_vmpy_qf32_scalar(x, 1.44269504088896341f), magic));
    const HVX_Vector n = Q6_Vsf_vsub_VsfVsf(shifted, magic);                   // round(x / ln2), exact
    const HVX_Vector n_int = Q6_Vw_vsub_VwVw(shifted, Q6_V_vsplat_R(0x4b400000));
    HVX_Vector r = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(hvx_vmpy_qf32_scalar(n, -0.693145751953125f), x));
    r = Q6_Vsf_equals_Vqf32(
        Q6_Vqf32_vadd_Vqf32Vsf(hvx_vmpy_qf32_scalar(n, -1.428606765330187045e-06f), r));
    HVX_Vector p = hvx_f32(1.0f / 5040.0f);
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 720.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 120.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 24.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(1.0f / 6.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(0.5f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(1.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), hvx_f32(1.0f)));
    const HVX_Vector scale = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n_int, Q6_V_vsplat_R(127)), 23);  // 2^n
    return Q6_Vsf_vmpy_VsfVsf(p, scale);
}

inline HVX_Vector hvx_reciprocal(HVX_Vector d) {
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7ef311c7), d);
    const HVX_Vector nd = Q6_V_vxor_VV(d, Q6_V_vsplat_R(static_cast<int>(0x80000000u)));
    const HVX_Vector two = hvx_f32(2.0f);
    for (int step = 0; step < 3; ++step) {
        const HVX_Vector t = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(nd, y), two));
        y = Q6_Vsf_vmpy_VsfVsf(y, t);
    }
    return y;
}

inline HVX_Vector hvx_silu(HVX_Vector x) {
    const HVX_Vector negated = Q6_V_vxor_VV(x, Q6_V_vsplat_R(static_cast<int>(0x80000000u)));
    return Q6_Vsf_vmpy_VsfVsf(x, hvx_reciprocal(Q6_Vsf_vadd_VsfVsf(hvx_f32(1.0f), hvx_exp(negated))));
}

// The forms above, N vectors at a time using exact 23-bit qf32 fused multiply-adds:
// eliminates redundant qf32->sf conversions and keeps register pressure <= 20 HVX regs
// so Clang interleaves all N independent chains instead of serializing them.
template <int N>
inline void hvx_exp_n(HVX_Vector (&v)[N]) {
    const HVX_Vector lo = hvx_f32(-87.0f), hi = hvx_f32(87.0f);
    const HVX_Vector magic = hvx_f32(12582912.0f);  // 1.5 * 2^23
    HVX_Vector shifted[N], n[N], r[N], p[N], q[N];
    for (int i = 0; i < N; ++i) v[i] = Q6_Vsf_vmax_VsfVsf(v[i], lo);
    for (int i = 0; i < N; ++i) v[i] = Q6_Vsf_vmin_VsfVsf(v[i], hi);
    for (int i = 0; i < N; ++i) q[i] = hvx_vmpy_qf32_scalar(v[i], 1.44269504088896341f);
    for (int i = 0; i < N; ++i) q[i] = Q6_Vqf32_vadd_Vqf32Vsf(q[i], magic);
    for (int i = 0; i < N; ++i) shifted[i] = Q6_Vsf_equals_Vqf32(q[i]);
    for (int i = 0; i < N; ++i) n[i] = Q6_Vsf_vsub_VsfVsf(shifted[i], magic);
    for (int i = 0; i < N; ++i) q[i] = hvx_vmpy_qf32_scalar(n[i], -0.693145751953125f);
    for (int i = 0; i < N; ++i) q[i] = Q6_Vqf32_vadd_Vqf32Vsf(q[i], v[i]);
    for (int i = 0; i < N; ++i) r[i] = Q6_Vsf_equals_Vqf32(q[i]);
    for (int i = 0; i < N; ++i) q[i] = hvx_vmpy_qf32_scalar(n[i], -1.428606765330187045e-06f);
    for (int i = 0; i < N; ++i) q[i] = Q6_Vqf32_vadd_Vqf32Vsf(q[i], r[i]);
    for (int i = 0; i < N; ++i) r[i] = Q6_Vsf_equals_Vqf32(q[i]);
    const HVX_Vector c0 = hvx_f32(1.0f / 5040.0f);
    for (int i = 0; i < N; ++i) p[i] = c0;
    static constexpr float c[7] = {1.0f / 720.0f, 1.0f / 120.0f, 1.0f / 24.0f, 1.0f / 6.0f, 0.5f, 1.0f, 1.0f};
    for (int k = 0; k < 7; ++k) {
        const HVX_Vector ck = hvx_f32(c[k]);
        for (int i = 0; i < N; ++i) q[i] = Q6_Vqf32_vmpy_VsfVsf(p[i], r[i]);
        for (int i = 0; i < N; ++i) q[i] = Q6_Vqf32_vadd_Vqf32Vsf(q[i], ck);
        for (int i = 0; i < N; ++i) p[i] = Q6_Vsf_equals_Vqf32(q[i]);
    }
    const HVX_Vector bias_sub = Q6_V_vsplat_R(0x4b400000 - 127);
    for (int i = 0; i < N; ++i) q[i] = Q6_Vw_vasl_VwR(Q6_Vw_vsub_VwVw(shifted[i], bias_sub), 23);
    for (int i = 0; i < N; ++i) v[i] = Q6_Vsf_vmpy_VsfVsf(p[i], q[i]);
}

template <int N>
inline void hvx_reciprocal_n(HVX_Vector (&d)[N]) {
    const HVX_Vector rcp_c = Q6_V_vsplat_R(0x7ef311c7);
    const HVX_Vector sign_b = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
    const HVX_Vector two = hvx_f32(2.0f);
    HVX_Vector y[N], nd[N], t[N];
    for (int i = 0; i < N; ++i) y[i] = Q6_Vw_vsub_VwVw(rcp_c, d[i]);
    for (int i = 0; i < N; ++i) nd[i] = Q6_V_vxor_VV(d[i], sign_b);
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < N; ++i) t[i] = Q6_Vqf32_vmpy_VsfVsf(nd[i], y[i]);
        for (int i = 0; i < N; ++i) t[i] = Q6_Vqf32_vadd_Vqf32Vsf(t[i], two);
        for (int i = 0; i < N; ++i) t[i] = Q6_Vsf_equals_Vqf32(t[i]);
        for (int i = 0; i < N; ++i) y[i] = Q6_Vqf32_vmpy_VsfVsf(y[i], t[i]);
        for (int i = 0; i < N; ++i) y[i] = Q6_Vsf_equals_Vqf32(y[i]);
    }
    for (int i = 0; i < N; ++i) d[i] = y[i];
}

// 1 / sqrt(x) for positive finite x: bit-pattern estimate refined by three Newton steps
// y = y * (1.5 - 0.5 * x * y^2) in exact 23-bit qf32 (within 0-1 ulp of 1.0f / sqrtf(x)).
template <int N>
inline void hvx_rsqrt_n(HVX_Vector (&x)[N]) {
    const HVX_Vector magic = Q6_V_vsplat_R(0x5f3759df);
    const HVX_Vector three_half = hvx_f32(1.5f);
    HVX_Vector y[N], nh[N], y2[N], t[N];
    for (int i = 0; i < N; ++i) {
        y[i] = Q6_Vw_vsub_VwVw(magic, Q6_Vuw_vlsr_VuwR(x[i], 1));
        nh[i] = Q6_Vsf_equals_Vqf32(hvx_vmpy_qf32_scalar(x[i], -0.5f));
    }
    for (int step = 0; step < 3; ++step) {
        for (int i = 0; i < N; ++i) y2[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y[i], y[i]));
        for (int i = 0; i < N; ++i) t[i] = Q6_Vqf32_vmpy_VsfVsf(nh[i], y2[i]);
        for (int i = 0; i < N; ++i) t[i] = Q6_Vqf32_vadd_Vqf32Vsf(t[i], three_half);
        for (int i = 0; i < N; ++i) t[i] = Q6_Vsf_equals_Vqf32(t[i]);
        for (int i = 0; i < N; ++i) y[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y[i], t[i]));
    }
    for (int i = 0; i < N; ++i) x[i] = y[i];
}

// v[i] = factor[i] * 1 / (1 + exp(-x[i])) (hvx_silu with factor = x).
template <int N>
inline void hvx_sigmoid_gate_n(HVX_Vector (&v)[N], const HVX_Vector (&factor)[N], const HVX_Vector (&x)[N]) {
    const HVX_Vector sign_b = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
    const HVX_Vector one = hvx_f32(1.0f);
    HVX_Vector e[N];
    for (int i = 0; i < N; ++i) e[i] = Q6_V_vxor_VV(x[i], sign_b);
    hvx_exp_n(e);
    for (int i = 0; i < N; ++i) e[i] = Q6_Vsf_vadd_VsfVsf(one, e[i]);
    hvx_reciprocal_n(e);
    for (int i = 0; i < N; ++i) v[i] = Q6_Vsf_vmpy_VsfVsf(factor[i], e[i]);
}

template <int N>
inline void hvx_silu_n(HVX_Vector (&v)[N]) {
    const HVX_Vector (&x)[N] = v;
    HVX_Vector copy[N];
    for (int i = 0; i < N; ++i) copy[i] = x[i];
    hvx_sigmoid_gate_n(v, copy, copy);
}

// dst[i] = (_Float16)src[i] for i < count (a multiple of 64), round to
// nearest even as the scalar conversion; any alignment.
inline void hvx_store_f16(const float *src, _Float16 *dst, long count) {
    for (long i = 0; i < count; i += 64) {
        const HVX_Vector low = *reinterpret_cast<const HVX_UVector *>(src + i);
        const HVX_Vector high = *reinterpret_cast<const HVX_UVector *>(src + i + 32);
        const HVX_VectorPair split = Q6_W_vdeal_VVR(high, low, -4);  // even elements, odd elements
        *reinterpret_cast<HVX_UVector *>(dst + i) = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
    }
}

// log(y) for finite y >= 1: y = 2^e m with m in [sqrt(1/2), sqrt(2)),
// log m = 2 atanh(s), s = (m - 1) / (m + 1) (|s| <= 0.1716; reciprocal as
// hvx_reciprocal), atanh by its odd series to s^11 (next term < 1e-11
// relative). A few ulp from libm.
inline HVX_Vector hvx_log_ge1(HVX_Vector y) {
    const HVX_Vector one = hvx_f32(1.0f), two = hvx_f32(2.0f);
    HVX_Vector e = Q6_Vw_vsub_VwVw(Q6_Vuw_vlsr_VuwR(y, 23), Q6_V_vsplat_R(127));
    HVX_Vector m = Q6_V_vor_VV(Q6_V_vand_VV(y, Q6_V_vsplat_R(0x007FFFFF)), Q6_V_vsplat_R(0x3F800000));  // [1, 2)
    const HVX_VectorPred big = Q6_Q_vcmp_gt_VsfVsf(m, hvx_f32(1.41421356f));
    m = Q6_V_vmux_QVV(big, Q6_Vsf_vmpy_VsfVsf(m, hvx_f32(0.5f)), m);
    e = Q6_V_vmux_QVV(big, Q6_Vw_vadd_VwVw(e, Q6_V_vsplat_R(1)), e);
    const HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(m, one), hvx_reciprocal(Q6_Vsf_vadd_VsfVsf(m, one)));
    const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(s, s);
    HVX_Vector p = hvx_f32(1.0f / 11.0f);
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 9.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 7.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 5.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), hvx_f32(1.0f / 3.0f));
    p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p, s2), one);
    const HVX_Vector ln_m = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(two, s), p);
    return Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(e), hvx_f32(0.693147180559945f)), ln_m);
}

// All-true 128-byte HVX predicate (note: Q6_Q_vsetq_R(128) wraps mod 128 to all-false).
inline HVX_VectorPred hvx_pred_all_true() {
    const HVX_Vector z = Q6_V_vzero();
    return Q6_Q_vcmp_eq_VbVb(z, z);
}

// *dst = v: a non-temporal whole-line store when dst is 128-byte aligned
// (output rows written once, read by a later call), a plain store otherwise.
inline void hvx_store_nt_aligned(float *dst, HVX_Vector v, HVX_VectorPred q_all) {
    Q6_vmem_QRIV_nt(q_all, dst, v);
}

inline void hvx_store_nt(float *dst, HVX_Vector v) {
    if (!(reinterpret_cast<uintptr_t>(dst) & 127))
        Q6_vmem_QRIV_nt(hvx_pred_all_true(), dst, v);
    else
        *reinterpret_cast<HVX_UVector *>(dst) = v;
}

template <int N>
inline void hvx_sigmoid_n(HVX_Vector (&v)[N]) {
    const HVX_Vector sign_b = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
    const HVX_Vector one = hvx_f32(1.0f);
    for (int i = 0; i < N; ++i) v[i] = Q6_V_vxor_VV(v[i], sign_b);
    hvx_exp_n(v);
    for (int i = 0; i < N; ++i) v[i] = Q6_Vsf_vadd_VsfVsf(one, v[i]);
    hvx_reciprocal_n(v);
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
// Hoisted-constant v79/v81 minimax FP16 sigmoid (64 elems = 2 FP32 vectors per 16-inst eval, ZERO Newton-Raphson).
struct hvx_minimax_sig_v81 {
    HVX_Vector m7fff, clamp, scale, frac, g1, g0, base, last, nhalf, c4, c3, c2, c1, c0, zero;
    int32_t g2p;
    hvx_minimax_sig_v81()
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
    // Zero-spill 4-way lockstep minimax FP16 sigmoid: bit-identical to eval() on each lane,
    // materializes each scalar constant on demand (0 hoisted HVX regs -> eliminates stack spills)
    // and interleaves all 4 vectors to hide 100% of 6-cycle Vqf16 pipeline latency.
    __attribute__((always_inline)) static void eval4(
        HVX_Vector &x0, HVX_Vector &x1, HVX_Vector &x2, HVX_Vector &x3) {
        const HVX_Vector v_m7 = Q6_Vh_vsplat_R(0x7FFF);
        const HVX_Vector v_cl = Q6_Vh_vsplat_R(0x4C50);
        HVX_Vector z0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x0, v_m7), v_cl);
        HVX_Vector z1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x1, v_m7), v_cl);
        HVX_Vector z2 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x2, v_m7), v_cl);
        HVX_Vector z3 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x3, v_m7), v_cl);
        const HVX_Vector v_sc = Q6_Vh_vsplat_R(0x65C5);
        HVX_Vector t0 = Q6_Vqf16_vmpy_VhfVhf(z0, v_sc);
        HVX_Vector t1 = Q6_Vqf16_vmpy_VhfVhf(z1, v_sc);
        HVX_Vector t2 = Q6_Vqf16_vmpy_VhfVhf(z2, v_sc);
        HVX_Vector t3 = Q6_Vqf16_vmpy_VhfVhf(z3, v_sc);
        t0 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_equals_Vqf16(t0));
        t1 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_equals_Vqf16(t1));
        t2 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_equals_Vqf16(t2));
        t3 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_equals_Vqf16(t3));
        const HVX_Vector v_fr = Q6_Vh_vsplat_R(0x03FF);
        const HVX_Vector rho0 = Q6_V_vand_VV(t0, v_fr), rho1 = Q6_V_vand_VV(t1, v_fr);
        const HVX_Vector rho2 = Q6_V_vand_VV(t2, v_fr), rho3 = Q6_V_vand_VV(t3, v_fr);
        const HVX_Vector r15_0 = Q6_Vh_vasl_VhR(rho0, 5), r15_1 = Q6_Vh_vasl_VhR(rho1, 5);
        const HVX_Vector r15_2 = Q6_Vh_vasl_VhR(rho2, 5), r15_3 = Q6_Vh_vasl_VhR(rho3, 5);
        const int32_t g2p_c = int32_t(uint32_t(uint16_t(-2645)) * 0x00010001u);
        const HVX_Vector v_g1 = Q6_Vh_vsplat_R(15210), v_g0 = Q6_Vh_vsplat_R(-12573);
        HVX_Vector rp0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_0, g2p_c), v_g1);
        HVX_Vector rp1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_1, g2p_c), v_g1);
        HVX_Vector rp2 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_2, g2p_c), v_g1);
        HVX_Vector rp3 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_3, g2p_c), v_g1);
        rp0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, r15_0), v_g0);
        rp1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, r15_1), v_g0);
        rp2 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp2, r15_2), v_g0);
        rp3 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp3, r15_3), v_g0);
        const HVX_Vector v_bs = Q6_Vh_vsplat_R(0x6400), v_ls = Q6_Vh_vsplat_R(0x1400);
        const HVX_Vector b0 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_bs, t0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, rho0));
        const HVX_Vector b1 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_bs, t1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, rho1));
        const HVX_Vector b2 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_bs, t2), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp2, rho2));
        const HVX_Vector b3 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(v_bs, t3), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp3, rho3));
        const HVX_Vector e0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b0, v_ls));
        const HVX_Vector e1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b1, v_ls));
        const HVX_Vector e2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b2, v_ls));
        const HVX_Vector e3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b3, v_ls));
        const HVX_Vector v_nh = Q6_Vh_vsplat_R(0xB800);
        const HVX_Vector tc0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(e0, v_nh));
        const HVX_Vector tc1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(e1, v_nh));
        const HVX_Vector tc2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(e2, v_nh));
        const HVX_Vector tc3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(e3, v_nh));
        const HVX_Vector v_c4 = Q6_Vh_vsplat_R(0x3113), v_c3 = Q6_Vh_vsplat_R(0xB365);
        HVX_Vector p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc0, v_c4), v_c3);
        HVX_Vector p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc1, v_c4), v_c3);
        HVX_Vector p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc2, v_c4), v_c3);
        HVX_Vector p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc3, v_c4), v_c3);
        const HVX_Vector v_c2 = Q6_Vh_vsplat_R(0x34AF);
        p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, tc0), v_c2);
        p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, tc1), v_c2);
        p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p2, tc2), v_c2);
        p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p3, tc3), v_c2);
        const HVX_Vector v_c1 = Q6_Vh_vsplat_R(0xB711);
        p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, tc0), v_c1);
        p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, tc1), v_c1);
        p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p2, tc2), v_c1);
        p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p3, tc3), v_c1);
        const HVX_Vector v_c0 = Q6_Vh_vsplat_R(0x3956);
        const HVX_Vector rq0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, tc0), v_c0);
        const HVX_Vector rq1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, tc1), v_c0);
        const HVX_Vector rq2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p2, tc2), v_c0);
        const HVX_Vector rq3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p3, tc3), v_c0);
        const HVX_Vector r0 = Q6_Vhf_equals_Vqf16(rq0), r1 = Q6_Vhf_equals_Vqf16(rq1);
        const HVX_Vector r2 = Q6_Vhf_equals_Vqf16(rq2), r3 = Q6_Vhf_equals_Vqf16(rq3);
        const HVX_Vector er0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(rq0, e0));
        const HVX_Vector er1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(rq1, e1));
        const HVX_Vector er2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(rq2, e2));
        const HVX_Vector er3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(rq3, e3));
        const HVX_Vector vz = Q6_V_vzero();
        x0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(vz, x0), er0, r0);
        x1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(vz, x1), er1, r1);
        x2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(vz, x2), er2, r2);
        x3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(vz, x3), er3, r3);
    }
};
#endif

// ftt::to_float(ftt::to_bfloat16(x)) per lane.
inline HVX_Vector hvx_round_bf16(HVX_Vector x) {
    const HVX_Vector odd = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(x, 16), Q6_V_vsplat_R(1));
    const HVX_Vector rounded = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(x, Q6_V_vsplat_R(0x7fff)), odd);
    return Q6_V_vand_VV(rounded, Q6_V_vsplat_R(static_cast<int>(0xffff0000u)));
}

// Single-row Decode norm_apply -> projection int16_block32 activation cache:
// norm_apply (rows == 1) publishes its output pointer and clears ready; the first
// downstream projection (e.g. in_proj_qkv, q.packed, shared_gate_up) populates
// codes/scales/sums once and subsequent sibling projections (in_proj_z, in_proj_a/b,
// k.packed, v.packed, routed_experts) reuse them bit-identically with zero extra barriers.
struct norm_i16_act_cache {
    const float *source;
    int64_t k;
    bool ready;
    alignas(128) int16_t codes[8192];
    alignas(128) float scales[8192 / 32];
    alignas(128) float sums[8192 / 32];
    alignas(128) int32_t bias16[8192 / 16];
};
inline norm_i16_act_cache g_norm_i16_act;

inline void norm_i16_act_publish(const float *ptr, int64_t n) {
    g_norm_i16_act.source = (n > 0 && n <= 8192 && (n % 64) == 0) ? ptr : nullptr;
    g_norm_i16_act.k = n;
    g_norm_i16_act.ready = false;
}

inline void norm_i16_act_invalidate() {
    g_norm_i16_act.source = nullptr;
    g_norm_i16_act.ready = false;
}

// 32 x 32 FP32 words in place: r[i] becomes column i.
inline void hvx_transpose32_sf(HVX_Vector *r) {
    HVX_Vector t[32];
    for (unsigned g = 0; g < 4; ++g) {
        const unsigned b = 8 * g;
        HVX_Vector r0 = r[b + 0], r1 = r[b + 1], r2 = r[b + 2], r3 = r[b + 3];
        HVX_Vector r4 = r[b + 4], r5 = r[b + 5], r6 = r[b + 6], r7 = r[b + 7];
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
        const HVX_VectorPair p45 = Q6_W_vshuff_VVR(r5, r4, -4);
        const HVX_VectorPair p67 = Q6_W_vshuff_VVR(r7, r6, -4);
        const HVX_VectorPair q0 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
        const HVX_VectorPair q1 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
        const HVX_VectorPair q2 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        const HVX_VectorPair q3 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        const HVX_VectorPair u0 = Q6_W_vshuff_VVR(Q6_V_lo_W(q2), Q6_V_lo_W(q0), -16);
        const HVX_VectorPair u1 = Q6_W_vshuff_VVR(Q6_V_hi_W(q2), Q6_V_hi_W(q0), -16);
        const HVX_VectorPair u2 = Q6_W_vshuff_VVR(Q6_V_lo_W(q3), Q6_V_lo_W(q1), -16);
        const HVX_VectorPair u3 = Q6_W_vshuff_VVR(Q6_V_hi_W(q3), Q6_V_hi_W(q1), -16);
        t[0 * 4 + g] = Q6_V_lo_W(u0); t[1 * 4 + g] = Q6_V_hi_W(u0);
        t[2 * 4 + g] = Q6_V_lo_W(u1); t[3 * 4 + g] = Q6_V_hi_W(u1);
        t[4 * 4 + g] = Q6_V_lo_W(u2); t[5 * 4 + g] = Q6_V_hi_W(u2);
        t[6 * 4 + g] = Q6_V_lo_W(u3); t[7 * 4 + g] = Q6_V_hi_W(u3);
    }
    for (unsigned cg = 0; cg < 8; ++cg) {
        const unsigned p0 = 4 * cg;
        const HVX_VectorPair pab = Q6_W_vshuff_VVR(t[p0 + 1], t[p0 + 0], -32);
        const HVX_VectorPair pcd = Q6_W_vshuff_VVR(t[p0 + 3], t[p0 + 2], -32);
        const HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
        const HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
        r[p0 + 0] = Q6_V_lo_W(out0);
        r[p0 + 1] = Q6_V_hi_W(out0);
        r[p0 + 2] = Q6_V_lo_W(out1);
        r[p0 + 3] = Q6_V_hi_W(out1);
    }
}

// The sums of ``rows`` (<= 32) rows of ``terms`` (a multiple of 32) values, one lane per row. Each lane adds its row
// from the first value to the last, as the scalar loop does: the same bits.
inline HVX_Vector hvx_row_sums_in_order_sf(const float *src, int64_t stride, int rows, int64_t terms) {
    HVX_Vector acc = Q6_V_vzero(), block[32];
    for (int64_t k = 0; k < terms; k += 32) {
        if ((k & 255) == 0 && k + 256 < terms && stride * 4 <= 0xffff)  // the next 1 KB of every row
            Q6_l2fetch_AP(const_cast<float *>(src + k + 256), (uint64_t(stride * 4) << 32) | (uint64_t(1024) << 16) | uint64_t(rows));
        for (int r = 0; r < 32; ++r)
            block[r] = r < rows ? *reinterpret_cast<const HVX_UVector *>(src + r * stride + k) : Q6_V_vzero();
        hvx_transpose32_sf(block);
        for (int i = 0; i < 32; ++i) acc = Q6_Vsf_vadd_VsfVsf(acc, block[i]);
    }
    return acc;
}

} // namespace hexagon
} // namespace ftt
