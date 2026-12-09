/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// norm_apply over one dense FP32 row on HVX: out = (x - mean) * inverse_std *
// scale + bias, with the row statistics computed once by the caller (the
// generic loop recomputes them per element). IEEE FP32 lanes; the scalar
// form may fuse the final multiply-add, so results can differ by one ulp.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

namespace ftt {
namespace hexagon {

inline HVX_Vector hvx_splat_f32(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return Q6_V_vsplat_R(bits);
}

template <int64_t N, class Src, class Scale, class Bias, class Res>
inline bool norm_apply_row(const Src *source, const Scale *scale, const Bias *bias, Res *result, float mean,
                           float inverse_std) {
    using s = std::remove_cv_t<Src>;
    using w = std::remove_cv_t<Scale>;
    using b = std::remove_cv_t<Bias>;
    using r = std::remove_cv_t<Res>;
    if constexpr (!(std::is_same_v<s, float> && std::is_same_v<w, float> && std::is_same_v<b, float>
                    && std::is_same_v<r, float> && N % 32 == 0)) {
        return false;
    } else {
        const float *__restrict src = source;
        const float *__restrict sc = scale;
        const float *__restrict bi = bias;
        float *__restrict res = result;
        const HVX_Vector m = hvx_splat_f32(mean), inv = hvx_splat_f32(inverse_std);
        const bool zero_mean = (mean == 0.0f);
        // Four vectors per step: loads, arithmetic, then stores (result may
        // alias source; per lane the same operations).
        constexpr int G = (N % 128 == 0) ? 4 : 1;
        constexpr int nv = int(N / 32);
        const bool aligned = !((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(sc)
                                | reinterpret_cast<uintptr_t>(bi) | reinterpret_cast<uintptr_t>(res)) & 127);
        if (zero_mean && aligned) {
            const HVX_Vector *__restrict sv = reinterpret_cast<const HVX_Vector *>(src);
            const HVX_Vector *__restrict wv = reinterpret_cast<const HVX_Vector *>(sc);
            const HVX_Vector *__restrict bv = reinterpret_cast<const HVX_Vector *>(bi);
            HVX_Vector *__restrict rv = reinterpret_cast<HVX_Vector *>(res);
            for (int i = 0; i < nv; i += G) {
                HVX_Vector x[G], w[G], b[G];
                for (int j = 0; j < G; ++j) { x[j] = sv[i + j]; w[j] = wv[i + j]; b[j] = bv[i + j]; }
                for (int j = 0; j < G; ++j)
                    x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x[j], inv)), w[j]), b[j]));
                for (int j = 0; j < G; ++j) rv[i + j] = x[j];
            }
        } else if (zero_mean) {
            for (int i = 0; i < nv; i += G) {
                HVX_Vector x[G], w[G], b[G];
                for (int j = 0; j < G; ++j) {
                    x[j] = *reinterpret_cast<const HVX_UVector *>(src + (i + j) * 32);
                    w[j] = *reinterpret_cast<const HVX_UVector *>(sc + (i + j) * 32);
                    b[j] = *reinterpret_cast<const HVX_UVector *>(bi + (i + j) * 32);
                }
                for (int j = 0; j < G; ++j)
                    x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x[j], inv)), w[j]), b[j]));
                for (int j = 0; j < G; ++j) *reinterpret_cast<HVX_UVector *>(res + (i + j) * 32) = x[j];
            }
        } else {
            for (int i = 0; i < nv; i += G) {
                HVX_Vector x[G], w[G], b[G];
                for (int j = 0; j < G; ++j) {
                    x[j] = *reinterpret_cast<const HVX_UVector *>(src + (i + j) * 32);
                    w[j] = *reinterpret_cast<const HVX_UVector *>(sc + (i + j) * 32);
                    b[j] = *reinterpret_cast<const HVX_UVector *>(bi + (i + j) * 32);
                }
                for (int j = 0; j < G; ++j)
                    x[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x[j], m)), inv)), w[j]), b[j]));
                for (int j = 0; j < G; ++j) *reinterpret_cast<HVX_UVector *>(res + (i + j) * 32) = x[j];
            }
        }
        return true;
    }
}

// Fused norm_apply + HMX FP16 VTCM handoff for a row pair (r0, r0+1):
// loads scale/bias ONCE for both rows, writes result with non-temporal stores (eliminating DDR RFO on Prefill!),
// and packs Q6_Vhf_vcvt_VsfVsf(y0, y1) directly from HVX registers into VTCM (zero result read-back!).
template <int64_t N, bool NtStore = false, class Src, class Scale, class Bias, class Res>
inline bool norm_apply_pair_handoff(const Src *source0, const Scale *scale, const Bias *bias, Res *result0,
                                    float mean0, float inv0, float mean1, float inv1,
                                    unsigned char *ho_vtcm, uint32_t ho_offset, int64_t row0) {
    using s = std::remove_cv_t<Src>;
    using w = std::remove_cv_t<Scale>;
    using b = std::remove_cv_t<Bias>;
    using r = std::remove_cv_t<Res>;
    if constexpr (!(std::is_same_v<s, float> && std::is_same_v<w, float> && std::is_same_v<b, float>
                    && std::is_same_v<r, float> && N % 32 == 0)) {
        return false;
    } else {
        const float *__restrict src0 = source0;
        const float *__restrict src1 = source0 + N;
        const float *__restrict sc = scale;
        const float *__restrict bi = bias;
        float *__restrict res0 = result0;
        float *__restrict res1 = result0 + N;
        const HVX_Vector m0 = hvx_splat_f32(mean0), iv0 = hvx_splat_f32(inv0);
        const HVX_Vector m1 = hvx_splat_f32(mean1), iv1 = hvx_splat_f32(inv1);
        const bool zero_mean = (mean0 == 0.0f && mean1 == 0.0f);
        const int64_t rt = row0 / 32, p = (row0 % 32) / 2, k_tiles = N / 32;
        HVX_Vector *__restrict const tile_base = reinterpret_cast<HVX_Vector *>(ho_vtcm + ho_offset + rt * k_tiles * 2048) + p;
        const int kt_n = int(k_tiles);
        // Hexagon v81 4 MB L2 Store Law: keep <= 2 MB outputs (e.g. N=2048 @ pp256) L2-hot via plain aligned stores
        // for immediate consumers; use NT stores when FP32 output > 2 MB (e.g. N=2048 @ pp512 = 4 MB, or N > 2048)!
        const bool aligned_io = !((reinterpret_cast<uintptr_t>(src0) | reinterpret_cast<uintptr_t>(sc)
                                   | reinterpret_cast<uintptr_t>(bi) | reinterpret_cast<uintptr_t>(res0)
                                   | (N * 4)) & 127);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        constexpr uint64_t ho_vtcm_sz = 8ull * 1024ull * 1024ull;
#else
        constexpr uint64_t ho_vtcm_sz = 4ull * 1024ull * 1024ull;
#endif
        const bool large_out = (N > 2048) || (ho_offset < ho_vtcm_sz && (ho_vtcm_sz - ho_offset) * 2ull > 2ull * 1024ull * 1024ull);
        const bool nt_ok = NtStore && large_out && !((reinterpret_cast<uintptr_t>(res0) | (N * 4)) & 127);
        const HVX_VectorPred q_all = hvx_pred_all_true();
        if (zero_mean) {
            if (nt_ok) {
                for (int kt = 0; kt < kt_n; ++kt) {
                    const int64_t off = int64_t(kt) * 32;
                    const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(src0 + off);
                    const HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(src1 + off);
                    const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(sc + off);
                    const HVX_Vector bv = *reinterpret_cast<const HVX_UVector *>(bi + off);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    const HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, iv0), wv), bv);
                    const HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, iv1), wv), bv);
#else
                    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, iv0)), wv), bv));
                    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, iv1)), wv), bv));
#endif
                    hvx_store_nt_aligned(res0 + off, y0, q_all);
                    hvx_store_nt_aligned(res1 + off, y1, q_all);
#if !(defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
                    tile_base[kt * 16] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
#endif
                }
            } else if (aligned_io) {
                const HVX_Vector *__restrict s0v = reinterpret_cast<const HVX_Vector *>(src0);
                const HVX_Vector *__restrict s1v = reinterpret_cast<const HVX_Vector *>(src1);
                const HVX_Vector *__restrict wvv = reinterpret_cast<const HVX_Vector *>(sc);
                const HVX_Vector *__restrict bvv = reinterpret_cast<const HVX_Vector *>(bi);
                HVX_Vector *__restrict r0v = reinterpret_cast<HVX_Vector *>(res0);
                HVX_Vector *__restrict r1v = reinterpret_cast<HVX_Vector *>(res1);
                for (int kt = 0; kt < kt_n; ++kt) {
                    const HVX_Vector x0 = s0v[kt];
                    const HVX_Vector x1 = s1v[kt];
                    const HVX_Vector wv = wvv[kt];
                    const HVX_Vector bv = bvv[kt];
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    const HVX_Vector y0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, iv0), wv), bv);
                    const HVX_Vector y1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, iv1), wv), bv);
#else
                    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, iv0)), wv), bv));
                    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, iv1)), wv), bv));
#endif
                    r0v[kt] = y0;
                    r1v[kt] = y1;
#if !(defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
                    tile_base[kt * 16] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
#endif
                }
            } else {
                for (int kt = 0; kt < kt_n; ++kt) {
                    const int64_t off = int64_t(kt) * 32;
                    const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(src0 + off);
                    const HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(src1 + off);
                    const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(sc + off);
                    const HVX_Vector bv = *reinterpret_cast<const HVX_UVector *>(bi + off);
                    const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, iv0)), wv), bv));
                    const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, iv1)), wv), bv));
                    *reinterpret_cast<HVX_UVector *>(res0 + off) = y0;
                    *reinterpret_cast<HVX_UVector *>(res1 + off) = y1;
#if !(defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
                    tile_base[kt * 16] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
#endif
                }
            }
        } else {
            for (int kt = 0; kt < kt_n; ++kt) {
                const int64_t off = int64_t(kt) * 32;
                const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(src0 + off);
                const HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(src1 + off);
                const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(sc + off);
                const HVX_Vector bv = *reinterpret_cast<const HVX_UVector *>(bi + off);
                const HVX_Vector y0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x0, m0), iv0), wv), bv));
                const HVX_Vector y1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(x1, m1), iv1), wv), bv));
                if (nt_ok) {
                    hvx_store_nt_aligned(res0 + off, y0, q_all);
                    hvx_store_nt_aligned(res1 + off, y1, q_all);
                } else {
                    *reinterpret_cast<HVX_UVector *>(res0 + off) = y0;
                    *reinterpret_cast<HVX_UVector *>(res1 + off) = y1;
                }
#if !(defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
                tile_base[kt * 16] = Q6_Vhf_vcvt_VsfVsf(y0, y1);
#endif
            }
        }
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
