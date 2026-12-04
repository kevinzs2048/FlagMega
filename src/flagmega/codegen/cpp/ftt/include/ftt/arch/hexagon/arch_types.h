/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include "../../compiler_defs.h"

// Qualcomm Hexagon v73 (cDSP). The generated entry runs on one DSP software
// thread: a "CTA" is the whole entry and a "warp" is one lane, so the SIMT
// primitives below degenerate to their single-thread forms. Kernels that use
// the HVX/HMX units do so inside their own implementation (thread pool,
// HMX dispatch), not through these primitives.
//
// FTT_DEVICE_PASS is never defined here: the shared layers take their
// portable paths (bit-level bf16 conversion, builtin sqrt/exp).

// CUDA spellings that some kernel templates use directly. With one thread
// per entry, CTA-shared arrays are ordinary function-local arrays, a device
// global is a normal global, and the fast sin/cos intrinsics are the libm
// functions (the reference evaluator uses exact sin/cos).
#include <math.h>
#define __shared__
#define __device__
static inline float __sinf(float x) { return sinf(x); }
static inline float __cosf(float x) { return cosf(x); }

namespace ftt {
namespace arch {

struct hexagon_v73 {
    static constexpr const char *name = "hexagon-v73";
    static constexpr int warp_size = 1;
    static constexpr int hvx_vector_bytes = 128;
    static constexpr long long vtcm_bytes = 8ll << 20;
    static constexpr bool has_flat_sme_count_wait = false;
};
using current = hexagon_v73;

} // namespace arch

// HMX has no BF16 operand; BF16 is a storage format here (top 16 bits of fp32).
struct bfloat16_t {
    unsigned short bits;
};
using float32_t = float;
using int32_t_ = int;

} // namespace ftt
