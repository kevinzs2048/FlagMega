/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Paged-attention decode partial for one query head on HVX (Hexagon target):
// the paged_attention_partial state of a context range [begin, end), i.e.
//   max = max_t s_t,  sum = sum_t exp(s_t - max),  acc = sum_t exp(s_t - max) v_t
// with s_t = (q . k_t) * scale, FP16 keys/values from the paged cache. Two
// passes (scores, then exponentials and values) replace the template's tiled
// online rescaling; both describe the same state up to FP32 rounding.
//
// HVX lanes: a 128-byte vector holds 64 FP16 head dimensions; converting it to
// FP32 yields the even dimensions in the low vector and the odd ones in the
// high vector, so the query is kept split the same way and the value
// accumulators are split even/odd until they are stored.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <ftt/arch/hexagon/gdn_hvx.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <stdint.h>
#include <string.h>
#include <type_traits>

#if defined(FTT_KV_LLAMA_LAYOUT) && !defined(FTT_HEXAGON_KV_TOKEN_MAJOR)
#define FTT_HEXAGON_KV_TOKEN_MAJOR 1
#endif

namespace ftt {
namespace hexagon {

template <int HeadDim, int BlockSize, int KvHeads, int Layers, int Blocks, int MaxContext>
struct attention_geometry {
    static_assert(HeadDim % 64 == 0, "head_dim must fill FP16 HVX vectors");
    static constexpr int vectors = HeadDim / 64;
#if defined(FTT_KV_LLAMA_LAYOUT)
    // llama.cpp layout: per layer a K tensor then a V tensor of all cells ([layer][K/V][block][cell][kv][d]).
    static constexpr int64_t value_offset = int64_t(Blocks) * BlockSize * KvHeads * HeadDim;
#else
    static constexpr int64_t value_offset = int64_t(BlockSize) * KvHeads * HeadDim;
#endif

    // The key row of `token` (clamped physical block, as the template clamps it).
    static const _Float16 *key(const _Float16 *cache, const int *block_table, int64_t layer, int64_t kv_head,
                               int64_t token) {
        int64_t physical = block_table[token / BlockSize];
        physical = physical < 0 ? 0 : (physical > Blocks - 1 ? Blocks - 1 : physical);
#if defined(FTT_KV_LLAMA_LAYOUT)
        return cache + ((((layer * 2) * Blocks + physical) * BlockSize + token % BlockSize) * KvHeads + kv_head)
                           * HeadDim;
#elif !defined(FTT_HEXAGON_KV_TOKEN_MAJOR)
        return cache + ((((physical * Layers + layer) * 2) * KvHeads + kv_head) * BlockSize + token % BlockSize)
                           * HeadDim;
#else
        return cache + ((((physical * Layers + layer) * 2) * BlockSize + token % BlockSize) * KvHeads + kv_head)
                           * HeadDim;
#endif
    }

    // L2 prefetch of the key (value: + value_offset) rows of tokens [token, token + count) within token's block:
    // 1D contiguous burst under page-internal Head-Major layout, or 2D box under legacy Token-Major layout.
    static void prefetch(const _Float16 *cache, const int *block_table, int64_t layer, int64_t kv_head, int64_t token,
                         int64_t count, int64_t offset) {
        const int64_t in_block = BlockSize - token % BlockSize;
        const int64_t rows = count < in_block ? count : in_block;
        if (rows <= 0) return;
#if !defined(FTT_HEXAGON_KV_TOKEN_MAJOR)
        const uint64_t width = uint64_t(HeadDim) * 2;
        const uint64_t total_bytes = width * uint64_t(rows);
        if (total_bytes <= 0xffff) {
            Q6_l2fetch_AP(const_cast<_Float16 *>(key(cache, block_table, layer, kv_head, token) + offset),
                          (total_bytes << 32) | (total_bytes << 16) | 1u);
        } else {
            Q6_l2fetch_AP(const_cast<_Float16 *>(key(cache, block_table, layer, kv_head, token) + offset),
                          (width << 32) | (width << 16) | uint64_t(rows));
        }
#else
        const uint64_t stride = uint64_t(KvHeads) * HeadDim * 2, width = uint64_t(HeadDim) * 2;
        Q6_l2fetch_AP(const_cast<_Float16 *>(key(cache, block_table, layer, kv_head, token) + offset),
                      (stride << 32) | (width << 16) | uint64_t(rows));
#endif
    }
};

// True when the call's buffers are the FP32 query/partials and FP16 cache this
// path computes with.
template <class Q, class KV, class M, class B>
constexpr bool attention_hvx_types() {
    using q = std::remove_cv_t<std::remove_pointer_t<Q>>;
    using kv = std::remove_cv_t<std::remove_pointer_t<KV>>;
    using m = std::remove_cv_t<std::remove_pointer_t<M>>;
    using b = std::remove_cv_t<std::remove_pointer_t<B>>;
    return std::is_same_v<q, float> && std::is_same_v<kv, _Float16> && std::is_same_v<m, float>
           && std::is_same_v<b, int>;
}

// `query_at(d)` / `accumulator_at(d)` locate head dimension d of the query
// and of the partial accumulator. Returns false (computing nothing) unless
// the buffers have the types above. The per-token scores live on the worker
// stack (64 KiB) up to attention_stack_scores tokens; a longer MaxContext
// needs `scores` (MaxContext floats owned by this head, e.g. a static per-head
// buffer of the call site).
constexpr int attention_stack_scores = 4096;
template <int HeadDim, int BlockSize, int KvHeads, int Layers, int Blocks, int MaxContext, class QueryAt, class KV,
          class M, class B, class AccumulatorAt>
inline bool attention_partial_head(QueryAt query_at, const KV *cache_any, const B *block_table_any, int64_t layer,
                                   int64_t kv_head, int64_t begin, int64_t end, float scale, M *partial_max,
                                   M *partial_sum, AccumulatorAt accumulator_at, float *scores_buffer = nullptr) {
    using query_type = decltype(query_at(0));
    if constexpr (!attention_hvx_types<query_type, const KV *, M *, const B *>()) {
        return false;
    } else {
        using geometry = attention_geometry<HeadDim, BlockSize, KvHeads, Layers, Blocks, MaxContext>;
        constexpr int vectors = geometry::vectors;
        const _Float16 *cache = cache_any;
        const int *block_table = block_table_any;
        if (end - begin > MaxContext) __builtin_trap();
        float even[vectors][32] __attribute__((aligned(128))), odd[vectors][32] __attribute__((aligned(128)));
        for (int j = 0; j < vectors; ++j)
            for (int c = 0; c < 32; ++c) {
                even[j][c] = *query_at(64 * j + 2 * c) * scale;
                odd[j][c] = *query_at(64 * j + 2 * c + 1) * scale;
            }
        constexpr int stack_scores = MaxContext <= attention_stack_scores ? MaxContext : 1;
        float stack_buffer[stack_scores] __attribute__((aligned(128)));
        float *const scores = MaxContext <= attention_stack_scores ? stack_buffer : scores_buffer;
        if (!scores) __builtin_trap();  // a long context without the caller's buffer
        float maximum = -__builtin_inff();
        constexpr int64_t ahead = 32;  // tokens prefetched per step, one step ahead
        geometry::prefetch(cache, block_table, layer, kv_head, begin, end - begin < 2 * ahead ? end - begin : 2 * ahead, 0);
        for (int64_t token = begin; token < end; ++token) {
            if ((token - begin) % ahead == 0 && token + 2 * ahead <= end + ahead)
                geometry::prefetch(cache, block_table, layer, kv_head, token + ahead,
                                   end - token - ahead < ahead ? end - token - ahead : ahead, 0);
            const auto *key = reinterpret_cast<const HVX_UVector *>(
                geometry::key(cache, block_table, layer, kv_head, token));
            HVX_Vector dot = Q6_V_vzero();
            for (int j = 0; j < vectors; ++j) {
                const HVX_VectorPair k = Q6_Wsf_vcvt_Vhf(key[j]);
                dot = Q6_Vsf_vadd_VsfVsf(dot, Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(k), *reinterpret_cast<const HVX_Vector *>(even[j])));
                dot = Q6_Vsf_vadd_VsfVsf(dot, Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(k), *reinterpret_cast<const HVX_Vector *>(odd[j])));
            }
            const float score = hvx_sum_sf(dot);
            scores[token - begin] = score;
            maximum = score > maximum ? score : maximum;
        }
        const int64_t count = end - begin;
        const HVX_Vector vmax = hvx_f32(maximum);
        HVX_Vector vsum = Q6_V_vzero();
        int64_t sidx = 0;
        for (; sidx + 32 <= count; sidx += 32) {
            HVX_Vector s;
            memcpy(&s, scores + sidx, sizeof(s));
            const HVX_Vector p = hvx_exp(Q6_Vsf_vsub_VsfVsf(s, vmax));
            memcpy(scores + sidx, &p, sizeof(p));
            vsum = Q6_Vsf_vadd_VsfVsf(vsum, p);
        }
        float sum = hvx_sum_sf(vsum);
        if (sidx < count) {
            const int64_t rem = count - sidx;
            float tail[32] __attribute__((aligned(128)));
            for (int64_t r = 0; r < rem; ++r) tail[r] = scores[sidx + r] - maximum;
            for (int64_t r = rem; r < 32; ++r) tail[r] = -87.0f;
            HVX_Vector tv;
            memcpy(&tv, tail, sizeof(tv));
            tv = hvx_exp(tv);
            memcpy(tail, &tv, sizeof(tv));
            for (int64_t r = 0; r < rem; ++r) {
                scores[sidx + r] = tail[r];
                sum += tail[r];
            }
        }
        HVX_Vector value_even[vectors], value_odd[vectors];
        for (int j = 0; j < vectors; ++j) value_even[j] = value_odd[j] = Q6_V_vzero();
        geometry::prefetch(cache, block_table, layer, kv_head, begin, end - begin < 2 * ahead ? end - begin : 2 * ahead,
                           geometry::value_offset);
        for (int64_t token = begin; token < end; ++token) {
            if ((token - begin) % ahead == 0 && token + 2 * ahead <= end + ahead)
                geometry::prefetch(cache, block_table, layer, kv_head, token + ahead,
                                   end - token - ahead < ahead ? end - token - ahead : ahead, geometry::value_offset);
            const HVX_Vector p = hvx_splat_sf(scores[token - begin]);
            const auto *value = reinterpret_cast<const HVX_UVector *>(
                geometry::key(cache, block_table, layer, kv_head, token) + geometry::value_offset);
            for (int j = 0; j < vectors; ++j) {
                const HVX_VectorPair v = Q6_Wsf_vcvt_Vhf(value[j]);
                value_even[j] = Q6_Vsf_vadd_VsfVsf(value_even[j], Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(v), p));
                value_odd[j] = Q6_Vsf_vadd_VsfVsf(value_odd[j], Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(v), p));
            }
        }
        for (int j = 0; j < vectors; ++j) {
            *reinterpret_cast<HVX_Vector *>(even[j]) = value_even[j];
            *reinterpret_cast<HVX_Vector *>(odd[j]) = value_odd[j];
            for (int c = 0; c < 32; ++c) {
                *accumulator_at(64 * j + 2 * c) = even[j][c];
                *accumulator_at(64 * j + 2 * c + 1) = odd[j][c];
            }
        }
        *partial_max = maximum;
        *partial_sum = sum;
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
