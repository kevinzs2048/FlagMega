/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Greedy argmax over one dense FP32 logit row on HVX, with ftt::argmax_combine's
// result: NaN ranks above every number, ties take the lowest index. Each pool
// part scans its range with strict greater-than lanes (a lane keeps its
// earliest maximum), seeded from its first vector; lanes and parts are then
// folded in index order with argmax_combine. A part that meets a NaN rescans
// its range with argmax_combine.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <ftt/arch/hexagon/pool.h>
#include <stdint.h>
#include <type_traits>

namespace ftt {
namespace hexagon {

struct argmax_job {
    const float *x;
    int64_t n;
    float best[pool_parts];
    int64_t index[pool_parts];
};

inline void argmax_part(void *opaque, unsigned part, unsigned parts) {
    auto &job = *static_cast<argmax_job *>(opaque);
    const int64_t begin = job.n * part / parts, end = job.n * (part + 1) / parts;
    float best = -__builtin_inff();
    int64_t index = job.n;
    int64_t i = begin;
    if (end - begin >= 32) {
        HVX_Vector best_v = *reinterpret_cast<const HVX_UVector *>(job.x + begin);
        int32_t lanes_init[32] __attribute__((aligned(128)));
        for (int lane = 0; lane < 32; ++lane) lanes_init[lane] = static_cast<int32_t>(begin) + lane;
        HVX_Vector current = *reinterpret_cast<const HVX_Vector *>(lanes_init);
        HVX_Vector index_v = current;
        const HVX_Vector step = Q6_V_vsplat_R(32), magnitude = Q6_V_vsplat_R(0x7fffffff),
                         infinity = Q6_V_vsplat_R(0x7f800000);
        HVX_VectorPred nan = Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(best_v, magnitude), infinity);
        for (i = begin + 32; i + 32 <= end; i += 32) {
            const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(job.x + i);
            current = Q6_Vw_vadd_VwVw(current, step);
            const HVX_VectorPred greater = Q6_Q_vcmp_gt_VsfVsf(v, best_v);
            best_v = Q6_V_vmux_QVV(greater, v, best_v);
            index_v = Q6_V_vmux_QVV(greater, current, index_v);
            nan = Q6_Q_or_QQ(nan, Q6_Q_vcmp_gt_VwVw(Q6_V_vand_VV(v, magnitude), infinity));
        }
        int32_t nan_lanes[32] __attribute__((aligned(128)));
        *reinterpret_cast<HVX_Vector *>(nan_lanes) = Q6_V_vmux_QVV(nan, Q6_V_vsplat_R(1), Q6_V_vzero());
        bool any_nan = false;
        for (int lane = 0; lane < 32; ++lane) any_nan |= nan_lanes[lane] != 0;
        if (any_nan) {
            i = begin;  // rescan with the exact combine
        } else {
            float values[32] __attribute__((aligned(128)));
            int32_t indices[32] __attribute__((aligned(128)));
            *reinterpret_cast<HVX_Vector *>(values) = best_v;
            *reinterpret_cast<HVX_Vector *>(indices) = index_v;
            for (int lane = 0; lane < 32; ++lane) ::ftt::argmax_combine(best, index, values[lane], indices[lane]);
        }
    }
    for (; i < end; ++i) ::ftt::argmax_combine(best, index, job.x[i], i);
    job.best[part] = best;
    job.index[part] = index;
}

// argmax_combine of (best, index) with every element of a row whose active
// elements are exactly [0, N), stored contiguously as FP32, element v having
// logical index v. Returns false (changing nothing) when the row is not that.
template <int64_t N, class Active, class At, class Logical, class TIndex>
inline bool argmax_dense(Active active, At at, Logical logical, float &best, TIndex &index) {
    using element = std::remove_cv_t<std::remove_pointer_t<decltype(at(0))>>;
    if constexpr (!std::is_same_v<element, float>) {
        return false;
    } else {
        static const float *validated;
        static int state;  // 1 dense at `validated`, -1 not dense there
        const float *base = at(0);
        if (!state || base != validated) {
            bool dense = true;
            for (int64_t v = 0; v < N && dense; ++v)
                dense = active(v) && at(v) == base + v && static_cast<int64_t>(logical(v)) == v;
            validated = base;
            state = dense ? 1 : -1;
        }
        if (state < 0) return false;
        argmax_job job;
        job.x = base;
        job.n = N;
        parallel_parts(argmax_part, &job);
        for (unsigned part = 0; part < pool_parts; ++part)
            if (job.index[part] < N) ::ftt::argmax_combine(best, index, job.best[part], job.index[part]);
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
