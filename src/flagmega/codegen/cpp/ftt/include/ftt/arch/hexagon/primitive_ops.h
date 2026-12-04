/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"

// Single-thread forms of the SIMT primitives (see arch_types.h).
namespace ftt {
namespace arch {

FTT_DEVICE_INLINE int lane_id() { return 0; }
FTT_DEVICE_INLINE int thread_id() { return 0; }
FTT_DEVICE_INLINE int warp_id() { return 0; }
FTT_DEVICE_INLINE int block_id() { return 0; }
FTT_DEVICE_INLINE void cta_sync() {}
FTT_DEVICE_INLINE void cta_sync_alu() {}
FTT_DEVICE_INLINE void warp_sync() {}
FTT_DEVICE_INLINE void release_fence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
FTT_DEVICE_INLINE float shuffle(float value, int) { return value; }
FTT_DEVICE_INLINE float warp_reduce_sum(float value) { return value; }
FTT_DEVICE_INLINE float warp_reduce_max(float value) { return value; }
template <int Width> FTT_DEVICE_INLINE float lane_group_reduce_sum(float value) { return value; }

template <int Axis, class... Extents>
FTT_DEVICE_INLINE dim_t mesh_shard_id(Extents... extents) {
    constexpr int rank = sizeof...(Extents);
    static_assert(Axis >= 0 && Axis < rank, "Mesh axis is outside the mesh rank.");
    return 0;
}

// One participant: every grid barrier is already satisfied.
FTT_DEVICE_INLINE void grid_barrier(unsigned int *, int) { release_fence(); }

} // namespace arch
} // namespace ftt
