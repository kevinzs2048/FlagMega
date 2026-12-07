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
#include <math.h>
#include <stdint.h>
#include <string.h>

namespace ftt {
namespace hexagon {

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
        return true;
    }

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
    const bool need_tmp = hc_overlap(res, out_bytes, up, full_bytes) || hc_overlap(res, out_bytes, norm, full_bytes);
    float *const dst = need_tmp ? scratch : res;
    const int64_t nv = D / 32;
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
    const int64_t nv = W / 32;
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

}  // namespace hexagon
}  // namespace ftt
