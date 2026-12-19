/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Gated DeltaNet decode (one token) on HVX for the Hexagon target: the
// gdn_recurrent/persistent core with its per-value-head gates precomputed.
//
// For value head h (key head kh = tiled ? h % key_heads : h / repeats) and
// each value row v of its key_dim x value_dim FP32 state S (rows contiguous,
// state[(h * value_dim + v) * key_dim + k]):
//   kn = key[kh] / max(|key[kh]|, eps)            (or / sqrt(|.|^2 + eps))
//   qn = query[kh] / max(|query[kh]|, eps) * query_scale
//   t = S[v] * decay;  recalled = t . kn;  delta = (value[h, v] - recalled) * beta
//   S[v] = t + kn * delta;  core[h, v] = S[v] . qn
// the arithmetic of the generic template, computed once per key head instead
// of once per value, with FP32 lanes (summation order differs).
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <hexagon_protos.h>
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <math.h>
#include <type_traits>
#include <stdint.h>
#include <string.h>

namespace ftt {
namespace hexagon {

inline float hvx_sum_sf(HVX_Vector value) {
    for (int bytes = 64; bytes >= 4; bytes >>= 1) value = Q6_Vsf_vadd_VsfVsf(value, Q6_V_vror_VR(value, bytes));
    const int32_t bits = Q6_R_vextract_VR(value, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

inline HVX_Vector hvx_splat_sf(float value) {
    int32_t bits;
    memcpy(&bits, &value, 4);
    return Q6_V_vsplat_R(bits);
}

// R row sums at once: rows[r] reduced lane by lane in hvx_sum_sf's order (pairs 16, 8, 4, 2, 1 lanes
// apart), the R reductions sharing their vectors. Row r's sum lands in lane bit_reverse(r) * (32 / R)
// (gdn_row_lane). Each combine step deals two vectors' groups of 2d lanes into halves and adds them: per
// row the additions of hvx_sum_sf (bitwise the same sums).
template <int R>
inline HVX_Vector hvx_sum_rows_sf(HVX_Vector (&rows)[R]) {
    static_assert(R >= 1 && R <= 32 && (R & (R - 1)) == 0, "R: a power of two up to 32");
    int lanes = 16;
    for (int n = R; n > 1; n >>= 1, lanes >>= 1)
        for (int i = 0; i < n / 2; ++i) {
            const HVX_VectorPair dealt = Q6_W_vdeal_VVR(rows[2 * i + 1], rows[2 * i], 4 * lanes);
            rows[i] = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(dealt), Q6_V_hi_W(dealt));
        }
    HVX_Vector sum = rows[0];
    for (; lanes >= 1; lanes >>= 1) sum = Q6_Vsf_vadd_VsfVsf(sum, Q6_V_vror_VR(sum, 4 * lanes));
    return sum;
}

template <int R>
constexpr int gdn_row_lane(int r) {
    int reversed = 0;
    for (int bit = 1, top = R >> 1; bit < R; bit <<= 1, top >>= 1)
        if (r & bit) reversed |= top;
    return reversed * (32 / R);
}

// The GDN output norm and gate of a decode token, done per head by the part that computed the head's
// core values (gdn_delta_rule's optional last argument): per head h, over its value_dim values
//   result = ((core * rsqrt(sum(core^2) / value_dim + epsilon)) * weight[v]) * silu(z)
// with the scalar operations of the template's norm phase in its order (bitwise its results). Dense FP32.
#define FTT_GDN_T() 0ull
#define FTT_GDN_PHASE(i, t0) do { (void)(t0); } while (0)

struct gdn_output_norm {
    const float *z, *weight;
    float *result;
    float epsilon;
    bool accurate;  // silu as gate / (1 + expf(-gate)) (else ftt::silu: the same expression here)
    bool sigmoid_gate = false;  // true (Qwen4): sigmoid(z); false (Qwen3.5): silu(z)
};

struct gdn_delta_job {
    const float *qkv;
    float *state, *core;
    const float *gates;  // beta, decay per value head
    int64_t value_heads, key_heads, repeats, key_dim, value_dim;
    bool tiled, norm_add;
    float epsilon, query_scale;
    const gdn_output_norm *norm;  // null: the norm phase runs after the core
    unsigned char *vtcm;          // pool_parts slots of q8_0_slot_bytes (the state rows stream through), or null
    // Optional: head h's beta and decay computed by the part that runs the head (else gates[2h], gates[2h + 1]).
    void (*gate)(void *context, int64_t head, float *beta, float *decay);
    void *gate_context;
    bool bypass = false;  // v73 decode: the state transfers past L2 (the call wrote the data cache back first)
};

#if defined(FTT_HEXAGON_HMX)
// The state rows of a part by UDMA through L2 (coherent with the HVX loads and stores of the other GDN
// kernels): chunks of gdn_dma_rows rows into four VTCM buffers, two reads ahead, written back after use.
constexpr int64_t gdn_dma_rows = 32;
constexpr int gdn_dma_buffers = 4;
inline udma_descriptor *gdn_dma_push(udma_ring &ring, const void *source, void *target, unsigned row_bytes,
                                     unsigned rows, bool order = false, bool bypass = false) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *x = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;  // 2D through L2, or past it (the call wrote the data cache back first)
    x->order = order ? 1u : 0u;
    x->src_bypass = bypass ? 1u : 0u;
    x->dst_bypass = bypass ? 1u : 0u;
    x->src = source;
    x->dst = target;
    x->row_size = row_bytes;
    x->nrows = rows;
    x->src_stride = row_bytes;
    x->dst_stride = row_bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(x));
    ring.tail = x;
    return x;
}
#endif

// expf of the Hexagon C library (h_expf: the tools and the cDSP fastrpc shell), operation for operation:
// n = round(x log2 e); r = (x - n c1) - n c2 (fused); a degree-5 polynomial by fused multiply-adds;
// (r + r^2 p) + 1 with n added to the exponent field. Out of range: 0 below -88.03 (and NaN), the
// library's constant above +88.03. Inline so that several run interleaved (no call).
__attribute__((always_inline)) inline float hexagon_libm_expf(float x) {
    auto f = [](uint32_t b) { float v; memcpy(&v, &b, 4); return v; };
    if (!(x > f(0xc2b00f34u))) return 0.0f;
    if (x > f(0x42b00f34u)) return f(0x3fd9c7dcu);
    const int32_t n = Q6_R_convert_sf2w_R(x * f(0x3fb8aa3bu));
    const float nf = Q6_R_convert_w2sf_R(n);
    float r = Q6_R_sfmpynac_RR(x, nf, f(0x3f318000u));  // r -= nf c (fused), as the library
    r = Q6_R_sfmpynac_RR(r, nf, f(0xb95e8083u));
    const float r2 = r * r;
    float p = Q6_R_sfmpyacc_RR(f(0x3ab743ceu), f(0x39506967u), r);  // p += a r (fused)
    p = Q6_R_sfmpyacc_RR(f(0x3c088908u), p, r);
    p = Q6_R_sfmpyacc_RR(f(0x3d2aa9c1u), p, r);
    p = Q6_R_sfmpyacc_RR(f(0x3e2aaaaau), p, r);
    p = Q6_R_sfmpyacc_RR(0.5f, p, r);
    const float s = Q6_R_sfmpyacc_RR(r, r2, p) + 1.0f;
    uint32_t bits;
    memcpy(&bits, &s, 4);
    bits += uint32_t(n) << 23;
    return f(bits);
}

inline float gdn_norm_silu(float gate, bool accurate) {
    if (accurate) return gate / (1.0f + expf(-gate));
    return ftt::silu(gate);
}

// silu of n values as the norm phase computes it, gate / (1 + expf(-gate)) (both of its forms on this
// target), eight at a time: the library expf inline (hexagon_libm_expf, the same operations), so the
// eight evaluations and divisions interleave instead of waiting on one call at a time.
inline void gdn_silu_values(const float *gate, float *out, int64_t n) {
    constexpr int U = 8;
    int64_t i = 0;
    for (; i + U <= n; i += U) {
        float d[U];
#pragma unroll
        for (int j = 0; j < U; ++j) d[j] = 1.0f + hexagon_libm_expf(-gate[i + j]);
        float r[U];
#pragma unroll
        for (int j = 0; j < U; ++j) r[j] = gate[i + j] / d[j];
#pragma unroll
        for (int j = 0; j < U; ++j) out[i + j] = r[j];
    }
    for (; i < n; ++i) out[i] = gate[i] / (1.0f + hexagon_libm_expf(-gate[i]));
}

inline void gdn_sigmoid_values(const float *gate, float *out, int64_t n) {
    constexpr int U = 8;
    int64_t i = 0;
    for (; i + U <= n; i += U) {
        float d[U];
#pragma unroll
        for (int j = 0; j < U; ++j) d[j] = 1.0f + hexagon_libm_expf(-gate[i + j]);
        float r[U];
#pragma unroll
        for (int j = 0; j < U; ++j) r[j] = 1.0f / d[j];
#pragma unroll
        for (int j = 0; j < U; ++j) out[i + j] = r[j];
    }
    for (; i < n; ++i) out[i] = 1.0f / (1.0f + hexagon_libm_expf(-gate[i]));
}

// kn[KeyDim] then qn[KeyDim] of one key head (the scalar operations of the generic template).
template <int KeyDim>
inline void gdn_normalize_head(const gdn_delta_job &job, int64_t key_head, float *kn) {
    const float *query = job.qkv + key_head * KeyDim;
    const float *key = job.qkv + job.key_heads * KeyDim + key_head * KeyDim;
    float query_square_sum = 0.0f, key_square_sum = 0.0f;
    for (int k = 0; k < KeyDim; ++k) {
        query_square_sum += query[k] * query[k];
        key_square_sum += key[k] * key[k];
    }
    float query_norm, key_norm;
    if (job.norm_add) {
        query_norm = sqrtf(query_square_sum + job.epsilon);
        key_norm = sqrtf(key_square_sum + job.epsilon);
    } else {
        query_norm = sqrtf(query_square_sum);
        key_norm = sqrtf(key_square_sum);
        query_norm = query_norm > job.epsilon ? query_norm : job.epsilon;
        key_norm = key_norm > job.epsilon ? key_norm : job.epsilon;
    }
    float *qn = kn + KeyDim;
    static_assert(KeyDim % 8 == 0, "eight divisions at a time");
    for (int k = 0; k < KeyDim; k += 8) {  // eight independent divisions per step (they interleave)
        float a[8], b[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a[j] = key[k + j] / key_norm;
            b[j] = (query[k + j] / query_norm) * job.query_scale;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            kn[k + j] = a[j];
            qn[k + j] = b[j];
        }
    }
}

#ifndef FTT_GDN_DELTA_ROWS
#define FTT_GDN_DELTA_ROWS 4
#endif
// ---- the scalar work of a decode call beside its rows ---------------------------------------------
// Per value head h: the normalized q and k of its key head (once per key head) and its silu(z)
// ("prep", before its rows), and its output norm ("out", after them). The tasks are taken in the order the
// parts consume the heads, from two counters, by the side threads (pool.h) and by every part that waits for
// its next head or is done with its rows: they complete without the side threads too, and each one runs
// the operations of the serial form (bitwise its results).
constexpr int64_t gdn_max_heads = 128, gdn_max_key_heads = 64, gdn_max_act = 16384;
struct gdn_flow {
    unsigned epoch;  // this call's value of the ready stamps
    unsigned next_norm, next_silu, outs_done;
    int64_t key_count;
    int64_t key_order[gdn_max_key_heads];       // key heads in the order the parts need them
    int64_t heads;
    int64_t order[gdn_max_heads];               // heads in the order the parts reach them
    unsigned act_ready[gdn_max_heads], key_ready[gdn_max_key_heads], core_ready[gdn_max_heads];
    unsigned out_claim[gdn_max_heads];          // == epoch once some thread runs the head's out task
};
alignas(128) inline gdn_flow g_gdn_flow;
alignas(128) inline float g_gdn_act[gdn_max_act];  // silu(z) of every value
template <int KeyDim> inline float *gdn_normalized() {  // kn[KeyDim] then qn[KeyDim] per key head
    alignas(128) static float buffer[gdn_max_key_heads * 2 * KeyDim];
    return buffer;
}
inline int64_t gdn_key_head(const gdn_delta_job &job, int64_t head) {
    return job.tiled ? head % job.key_heads : head / job.repeats;
}

// Normalization tasks (one per key head, in the order the parts need them) come first, then the silu tasks
// (one per value head): the rows wait only for the former.
template <int KeyDim> inline bool gdn_take_norm(const gdn_delta_job &job, gdn_flow &flow) {
    const int64_t i = __atomic_fetch_add(&flow.next_norm, 1u, __ATOMIC_ACQ_REL);
    if (i >= flow.key_count) return false;
    const int64_t key_head = flow.key_order[i];
    gdn_normalize_head<KeyDim>(job, key_head, gdn_normalized<KeyDim>() + key_head * 2 * KeyDim);
    __atomic_store_n(&flow.key_ready[key_head], flow.epoch, __ATOMIC_RELEASE);
    return true;
}
inline bool gdn_take_silu(const gdn_delta_job &job, gdn_flow &flow) {
    if (!job.norm) return false;
    const int64_t i = __atomic_fetch_add(&flow.next_silu, 1u, __ATOMIC_ACQ_REL);
    if (i >= flow.heads) return false;
    const int64_t head = flow.order[i];
    if (job.norm->sigmoid_gate)
        gdn_sigmoid_values(job.norm->z + head * job.value_dim, g_gdn_act + head * job.value_dim, job.value_dim);
    else
        gdn_silu_values(job.norm->z + head * job.value_dim, g_gdn_act + head * job.value_dim, job.value_dim);
    __atomic_store_n(&flow.act_ready[head], flow.epoch, __ATOMIC_RELEASE);
    return true;
}
template <int KeyDim> inline bool gdn_take_prep(const gdn_delta_job &job, gdn_flow &flow) {
    return gdn_take_norm<KeyDim>(job, flow) || gdn_take_silu(job, flow);
}

// The norm phase's per-head loop (its operations and order) for a head whose core values are in, by the
// first thread to claim it: the head's part right after its rows when the silu is in (Vector: the three
// products on HVX, the IEEE products of the scalar form), else a side thread (scalar) or the part at its end.
template <bool Vector = false>
inline bool gdn_out(const gdn_delta_job &job, gdn_flow &flow, int64_t head) {
    if (__atomic_exchange_n(&flow.out_claim[head], flow.epoch, __ATOMIC_ACQ_REL) == flow.epoch) return false;
    while (__atomic_load_n(&flow.act_ready[head], __ATOMIC_ACQUIRE) != flow.epoch)
        __asm__ __volatile__("pause(#8)" ::: "memory");
    const gdn_output_norm *const norm = job.norm;
    const float *const core = job.core + head * job.value_dim;
    const float *const act = g_gdn_act + head * job.value_dim;
    float square_sum = 0.0f;
    FTT_NO_UNROLL
    for (int64_t i = 0; i < job.value_dim; ++i) {
        const float value = core[i];
        square_sum += value * value;
    }
    const float inverse_rms = ftt::rsqrt(square_sum / float(job.value_dim) + norm->epsilon);
    float *const out = norm->result + head * job.value_dim;
    int64_t i = 0;
    if constexpr (Vector) {
        const HVX_Vector r = hvx_splat_sf(inverse_rms);
        for (; i + 32 <= job.value_dim; i += 32)
            *reinterpret_cast<HVX_UVector *>(out + i) = Q6_Vsf_vmpy_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(core + i), r),
                                   *reinterpret_cast<const HVX_UVector *>(norm->weight + i)),
                *reinterpret_cast<const HVX_UVector *>(act + i));
    }
    // Scalar (the side threads run no HVX).
#pragma clang loop vectorize(disable) interleave(disable)
    for (; i < job.value_dim; ++i)
        out[i] = ((core[i] * inverse_rms) * norm->weight[i]) * act[i];
    __atomic_fetch_add(&flow.outs_done, 1u, __ATOMIC_RELEASE);
    return true;
}

// A side thread's share: prep tasks in order, then out tasks.
template <int KeyDim> inline void gdn_side_part(void *opaque, unsigned, unsigned) {
    const auto &job = *static_cast<const gdn_delta_job *>(opaque);
    gdn_flow &flow = g_gdn_flow;
    while (gdn_take_prep<KeyDim>(job, flow)) {}
    if (!job.norm) return;
    for (int64_t i = 0; i < flow.heads; ++i) {  // out tasks as the heads complete, in order
        const int64_t head = flow.order[i];
        while (__atomic_load_n(&flow.core_ready[head], __ATOMIC_ACQUIRE) != flow.epoch)
            __asm__ __volatile__("pause(#8)" ::: "memory");
        gdn_out(job, flow, head);
    }
}

template <int KeyDim>
inline void gdn_delta_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const gdn_delta_job *>(opaque);
    constexpr int vectors = KeyDim / 32;
    constexpr int R = FTT_GDN_DELTA_ROWS;  // rows per step: their two reductions shared (hvx_sum_rows_sf)
    gdn_flow &flow = g_gdn_flow;
    const gdn_output_norm *const norm = job.norm;
    const int64_t first = job.value_heads * part / parts, last = job.value_heads * (part + 1) / parts;
#if defined(FTT_HEXAGON_HMX)
    // Chunk c of the part's rows: read into buffer c % 4 two chunks ahead, written back from it after its rows.
    constexpr unsigned chunk_bytes = unsigned(gdn_dma_rows * KeyDim * 4);
    static_assert(gdn_dma_buffers * chunk_bytes <= q8_0_slot_bytes, "GDN state chunks in a VTCM slot");
    const int64_t part_rows = (last - first) * job.value_dim;
    const bool dma = job.vtcm && first < last && job.value_dim % gdn_dma_rows == 0 && job.value_dim % R == 0;
    udma_ring &ring = g_udma_rings[part];
    unsigned char *const slots = job.vtcm ? job.vtcm + part * q8_0_slot_bytes : nullptr;
    float *const part_state = job.state + first * job.value_dim * KeyDim;
    const int64_t chunks = part_rows / gdn_dma_rows;
    udma_descriptor *reads[gdn_dma_buffers] = {}, *writes[gdn_dma_buffers] = {};
    int64_t chunk = -1;  // the chunk being computed
    float *dma_rows = nullptr;
    auto buffer_of = [&](int64_t c) { return slots + (c % gdn_dma_buffers) * chunk_bytes; };
    auto read = [&](int64_t c) {
        reads[c % gdn_dma_buffers] = gdn_dma_push(ring, part_state + c * gdn_dma_rows * KeyDim, buffer_of(c),
                                                  unsigned(KeyDim * 4), unsigned(gdn_dma_rows), false, job.bypass);
    };
    auto dma_next_chunk = [&]() {
        if (chunk >= 0) {  // the computed chunk back to DDR
            __asm__ __volatile__(" syncht" ::: "memory");
            writes[chunk % gdn_dma_buffers] = gdn_dma_push(ring, buffer_of(chunk), part_state + chunk * gdn_dma_rows * KeyDim,
                                                           unsigned(KeyDim * 4), unsigned(gdn_dma_rows), true, job.bypass);
            const int64_t ahead_chunk = chunk + 2;
            if (ahead_chunk < chunks) {
                udma_descriptor *&w = writes[ahead_chunk % gdn_dma_buffers];
                if (w) { udma_wait(w); w = nullptr; }  // its buffer's last chunk is back in DDR
                read(ahead_chunk);
            }
        }
        ++chunk;
        udma_wait(reads[chunk % gdn_dma_buffers]);
        dma_rows = reinterpret_cast<float *>(buffer_of(chunk));
    };
    if (dma) {
        read(0);
        if (chunks > 1) read(1);
    }
#endif
    for (int64_t head = first; head < last; ++head) {
        const int64_t key_head = gdn_key_head(job, head);
        // This head's gates, key-head normalization and silu (prep tasks): help with the next ones
        // until they are done.
        while (__atomic_load_n(&flow.key_ready[key_head], __ATOMIC_ACQUIRE) != flow.epoch)
            if (!gdn_take_norm<KeyDim>(job, flow)) __asm__ __volatile__("pause(#8)" ::: "memory");
        const auto *kn = reinterpret_cast<const HVX_Vector *>(gdn_normalized<KeyDim>() + key_head * 2 * KeyDim);
        const auto *qn = kn + vectors;
        // The gates by the head's own part (the template's callback may hold HVX code; side threads run none).
        float beta, decay;
        if (job.gate) {
            job.gate(job.gate_context, head, &beta, &decay);
        } else {
            beta = job.gates[2 * head];
            decay = job.gates[2 * head + 1];
        }
        const HVX_Vector decay_v = hvx_splat_sf(decay);
        // The state streams from DDR once per token: prefetch 16 rows ahead.
        constexpr int64_t ahead = 16;
        const uint64_t fetch = (uint64_t(KeyDim * 4) << 32) | (uint64_t(KeyDim * 4) << 16) | uint64_t(ahead);
        const float *const targets = job.qkv + 2 * job.key_heads * KeyDim;
        const bool state_aligned = (reinterpret_cast<uintptr_t>(job.state) & 127) == 0 && KeyDim % 32 == 0;
        int64_t v = 0;
        // One step of R rows (their vectors aligned or not): the recall of every row, its delta, the
        // update and the core value; the two reductions shared (hvx_sum_rows_sf).
        auto rows_step = [&](auto vector_tag, float *const (&rows)[R], int64_t value) __attribute__((always_inline)) {
            using V = decltype(vector_tag);
            V *row[R];
            for (int r = 0; r < R; ++r) row[r] = reinterpret_cast<V *>(rows[r]);
            HVX_Vector recall[R];
            for (int r = 0; r < R; ++r) {
                recall[r] = Q6_V_vzero();
                for (int i = 0; i < vectors; ++i) {
                    const HVX_Vector decayed = Q6_Vsf_vmpy_VsfVsf(row[r][i], decay_v);
                    recall[r] = Q6_Vsf_vadd_VsfVsf(recall[r], Q6_Vsf_vmpy_VsfVsf(decayed, kn[i]));
                }
            }
            alignas(128) float lanes[32];
            *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<R>(recall);
            HVX_Vector core[R];
            for (int r = 0; r < R; ++r) {
                const float recalled = lanes[gdn_row_lane<R>(r)];
                const HVX_Vector delta = hvx_splat_sf((targets[value + r] - recalled) * beta);
                core[r] = Q6_V_vzero();
                for (int i = 0; i < vectors; ++i) {
                    const HVX_Vector decayed = Q6_Vsf_vmpy_VsfVsf(row[r][i], decay_v);
                    const HVX_Vector updated = Q6_Vsf_vadd_VsfVsf(decayed, Q6_Vsf_vmpy_VsfVsf(kn[i], delta));
                    row[r][i] = updated;
                    core[r] = Q6_Vsf_vadd_VsfVsf(core[r], Q6_Vsf_vmpy_VsfVsf(updated, qn[i]));
                }
            }
            *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<R>(core);
            for (int r = 0; r < R; ++r) job.core[value + r] = lanes[gdn_row_lane<R>(r)];
        };
        const unsigned long long t_r = FTT_GDN_T();
        for (; v + R <= job.value_dim; v += R) {
            const int64_t value = head * job.value_dim + v;
            float *rows[R];
#if defined(FTT_HEXAGON_HMX)
            if (dma) {  // VTCM buffers: aligned rows
                const int64_t in_chunk = (value - first * job.value_dim) % gdn_dma_rows;
                if (in_chunk == 0) dma_next_chunk();
                for (int r = 0; r < R; ++r) rows[r] = dma_rows + (in_chunk + r) * KeyDim;
                rows_step(HVX_Vector{}, rows, value);
                continue;
            }
#endif
            for (int r = 0; r < R; ++r)
                if ((v + r) % ahead == 0 && (head + 1 < last || v + r + ahead < job.value_dim))
                    Q6_l2fetch_AP(job.state + (value + r + ahead) * KeyDim, fetch);
            for (int r = 0; r < R; ++r) rows[r] = job.state + (value + r) * KeyDim;
            if (state_aligned)
                rows_step(HVX_Vector{}, rows, value);
            else
                rows_step(HVX_UVector{}, rows, value);
        }
        for (; v < job.value_dim; ++v) {  // rows past the last whole step: one at a time
            const int64_t value = head * job.value_dim + v;
            auto *row = reinterpret_cast<HVX_UVector *>(job.state + value * KeyDim);
            HVX_Vector decayed[vectors];
            HVX_Vector recall = Q6_V_vzero();
            for (int i = 0; i < vectors; ++i) {
                decayed[i] = Q6_Vsf_vmpy_VsfVsf(row[i], decay_v);
                recall = Q6_Vsf_vadd_VsfVsf(recall, Q6_Vsf_vmpy_VsfVsf(decayed[i], kn[i]));
            }
            const float recalled = hvx_sum_sf(recall);
            const HVX_Vector delta = hvx_splat_sf((targets[value] - recalled) * beta);
            HVX_Vector core = Q6_V_vzero();
            for (int i = 0; i < vectors; ++i) {
                const HVX_Vector updated = Q6_Vsf_vadd_VsfVsf(decayed[i], Q6_Vsf_vmpy_VsfVsf(kn[i], delta));
                row[i] = updated;
                core = Q6_Vsf_vadd_VsfVsf(core, Q6_Vsf_vmpy_VsfVsf(updated, qn[i]));
            }
            job.core[value] = hvx_sum_sf(core);
        }
        if (part == 0) FTT_GDN_PHASE(2, t_r);
        if (norm) {
            __atomic_store_n(&flow.core_ready[head], flow.epoch, __ATOMIC_RELEASE);  // its out task may run
            if (__atomic_load_n(&flow.act_ready[head], __ATOMIC_ACQUIRE) == flow.epoch) gdn_out<true>(job, flow, head);
        }
    }
#if defined(FTT_HEXAGON_HMX)
    if (dma && chunk >= 0) {  // the last chunk back, then every write done before the part returns
        __asm__ __volatile__(" syncht" ::: "memory");
        writes[chunk % gdn_dma_buffers] = gdn_dma_push(ring, buffer_of(chunk), part_state + chunk * gdn_dma_rows * KeyDim,
                                                       unsigned(KeyDim * 4), unsigned(gdn_dma_rows), true, job.bypass);
        for (int b = 0; b < gdn_dma_buffers; ++b)
            if (writes[b]) udma_wait(writes[b]);
        for (int b = 0; b < gdn_dma_buffers; ++b)
            if (reads[b] && !reads[b]->done) udma_wait(reads[b]);
    }
#endif
    while (gdn_take_prep<KeyDim>(job, flow)) {}  // (a part with no heads)
    if (norm)  // this part's heads whose out task no side thread took yet
        for (int64_t head = first; head < last; ++head) gdn_out<true>(job, flow, head);
}

// True when the call's q/k/v, state and core buffers are FP32 (the HVX path).
template <class Q, class S, class C>
constexpr bool gdn_hvx_types() {
    using q = std::remove_cv_t<std::remove_pointer_t<Q>>;
    using s = std::remove_cv_t<std::remove_pointer_t<S>>;
    using c = std::remove_cv_t<std::remove_pointer_t<C>>;
    return std::is_same_v<q, float> && std::is_same_v<s, float> && std::is_same_v<c, float>;
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && defined(FTT_HEXAGON_HMX)
// Hexagon v79/v81 fused HVX GDN decode (KeyDim=128, ValueDim%32==0):
// - Register-resident decayed[4][4] eliminates 50% of VTCM loads & vmpy
// - Exact 23-bit qf32 dot products (max_err ~6e-8 vs FP32 reference)
// - All-HVX key/query norm + exact FP32 hvx_sigmoid_gate_n + RMSNorm (zero side-thread overhead)
// - UDMA L2-bypass under FastRPC (state is cache-clean at entry; avoids thrashing L2 with 6 MB state)
// Zero-spill hand-packed Hexagon v81 VLIW/HVX 32-row chunk recurrence kernel for KeyDim == 128 (4 HVX vectors/row):
// Processes all 32 rows of a VTCM chunk in ONE call (eliminating 8x function call + knd/kn/qn reload overhead)
// with algebraic knd = kn * decay pre-scaling and hand-packed VLIW packets ({ v_load; v_mpy; v_add }).
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
__attribute__((noinline)) inline void gdn_delta_chunk32_k128_v81_asm(
    float *__restrict chunk_p, const HVX_Vector *__restrict knd_p,
    const HVX_Vector *__restrict kn_p, const HVX_Vector *__restrict qn_p,
    float decay, float beta, const float *__restrict tgt_base, float *__restrict core_base, int64_t n_rows) {
    const HVX_Vector decay_v = hvx_splat_sf(decay);
    // All recalls, then all updates, then the results: a scalar load right behind the vector store it reads stalls.
    alignas(128) float recalls[8][32], cores[8][32];
    for (int64_t r = 0; r < n_rows; r += 4) {
        HVX_Vector rec0, rec1, rec2, rec3;
        float *r0_p = chunk_p + (r + 0) * 128;
        float *r1_p = chunk_p + (r + 1) * 128;
        float *r2_p = chunk_p + (r + 2) * 128;
        float *r3_p = chunk_p + (r + 3) * 128;
        __asm__ __volatile__(
            "{\n\t v0 = vmem(%[knd]+#0)\n}\n"
            "{\n\t v1 = vmem(%[knd]+#1)\n}\n"
            "{\n\t v2 = vmem(%[knd]+#2)\n}\n"
            "{\n\t v3 = vmem(%[knd]+#3)\n}\n"
            "{\n\t v4 = vmem(%[r0]+#0)\n}\n"
            "{\n\t v5 = vmem(%[r1]+#0)\n\t %[rec0].qf32 = vmpy(v4.sf, v0.sf)\n}\n"
            "{\n\t v6 = vmem(%[r2]+#0)\n\t %[rec1].qf32 = vmpy(v5.sf, v0.sf)\n}\n"
            "{\n\t v7 = vmem(%[r3]+#0)\n\t %[rec2].qf32 = vmpy(v6.sf, v0.sf)\n}\n"
            "{\n\t v4 = vmem(%[r0]+#1)\n\t %[rec3].qf32 = vmpy(v7.sf, v0.sf)\n}\n"
            "{\n\t v5 = vmem(%[r1]+#1)\n\t v8.qf32 = vmpy(v4.sf, v1.sf)\n}\n"
            "{\n\t v6 = vmem(%[r2]+#1)\n\t v9.qf32 = vmpy(v5.sf, v1.sf)\n}\n"
            "{\n\t v7 = vmem(%[r3]+#1)\n\t v10.qf32 = vmpy(v6.sf, v1.sf)\n}\n"
            "{\n\t v4 = vmem(%[r0]+#2)\n\t v11.qf32 = vmpy(v7.sf, v1.sf)\n\t %[rec0].qf32 = vadd(%[rec0].qf32, v8.qf32)\n}\n"
            "{\n\t v5 = vmem(%[r1]+#2)\n\t v8.qf32 = vmpy(v4.sf, v2.sf)\n\t %[rec1].qf32 = vadd(%[rec1].qf32, v9.qf32)\n}\n"
            "{\n\t v6 = vmem(%[r2]+#2)\n\t v9.qf32 = vmpy(v5.sf, v2.sf)\n\t %[rec2].qf32 = vadd(%[rec2].qf32, v10.qf32)\n}\n"
            "{\n\t v7 = vmem(%[r3]+#2)\n\t v10.qf32 = vmpy(v6.sf, v2.sf)\n\t %[rec3].qf32 = vadd(%[rec3].qf32, v11.qf32)\n}\n"
            "{\n\t v4 = vmem(%[r0]+#3)\n\t v11.qf32 = vmpy(v7.sf, v2.sf)\n\t %[rec0].qf32 = vadd(%[rec0].qf32, v8.qf32)\n}\n"
            "{\n\t v5 = vmem(%[r1]+#3)\n\t v8.qf32 = vmpy(v4.sf, v3.sf)\n\t %[rec1].qf32 = vadd(%[rec1].qf32, v9.qf32)\n}\n"
            "{\n\t v6 = vmem(%[r2]+#3)\n\t v9.qf32 = vmpy(v5.sf, v3.sf)\n\t %[rec2].qf32 = vadd(%[rec2].qf32, v10.qf32)\n}\n"
            "{\n\t v7 = vmem(%[r3]+#3)\n\t v10.qf32 = vmpy(v6.sf, v3.sf)\n\t %[rec3].qf32 = vadd(%[rec3].qf32, v11.qf32)\n}\n"
            "{\n\t v11.qf32 = vmpy(v7.sf, v3.sf)\n\t %[rec0].qf32 = vadd(%[rec0].qf32, v8.qf32)\n}\n"
            "{\n\t %[rec1].qf32 = vadd(%[rec1].qf32, v9.qf32)\n}\n"
            "{\n\t %[rec2].qf32 = vadd(%[rec2].qf32, v10.qf32)\n}\n"
            "{\n\t %[rec3].qf32 = vadd(%[rec3].qf32, v11.qf32)\n}\n"
            "{\n\t %[rec0].sf = %[rec0].qf32\n}\n"
            "{\n\t %[rec1].sf = %[rec1].qf32\n}\n"
            "{\n\t %[rec2].sf = %[rec2].qf32\n}\n"
            "{\n\t %[rec3].sf = %[rec3].qf32\n}\n"
            : [rec0] "=&v"(rec0), [rec1] "=&v"(rec1), [rec2] "=&v"(rec2), [rec3] "=&v"(rec3)
            : [r0] "r"(r0_p), [r1] "r"(r1_p), [r2] "r"(r2_p), [r3] "r"(r3_p), [knd] "r"(knd_p)
            : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "memory"
        );
        HVX_Vector rec_arr[4] = {rec0, rec1, rec2, rec3};
        *reinterpret_cast<HVX_Vector *>(recalls[r / 4]) = hvx_sum_rows_sf<4>(rec_arr);
    }
    for (int64_t r = 0; r < n_rows; r += 4) {
        float *r0_p = chunk_p + (r + 0) * 128;
        float *r1_p = chunk_p + (r + 1) * 128;
        float *r2_p = chunk_p + (r + 2) * 128;
        float *r3_p = chunk_p + (r + 3) * 128;
        const float *const lanes = recalls[r / 4];
        const float *tgt = tgt_base + r;
        const HVX_Vector dl0 = hvx_splat_sf((tgt[0] - lanes[gdn_row_lane<4>(0)]) * beta);
        const HVX_Vector dl1 = hvx_splat_sf((tgt[1] - lanes[gdn_row_lane<4>(1)]) * beta);
        const HVX_Vector dl2 = hvx_splat_sf((tgt[2] - lanes[gdn_row_lane<4>(2)]) * beta);
        const HVX_Vector dl3 = hvx_splat_sf((tgt[3] - lanes[gdn_row_lane<4>(3)]) * beta);
        HVX_Vector *const __restrict v_r0 = reinterpret_cast<HVX_Vector *>(r0_p);
        HVX_Vector *const __restrict v_r1 = reinterpret_cast<HVX_Vector *>(r1_p);
        HVX_Vector *const __restrict v_r2 = reinterpret_cast<HVX_Vector *>(r2_p);
        HVX_Vector *const __restrict v_r3 = reinterpret_cast<HVX_Vector *>(r3_p);
        HVX_Vector c0 = Q6_V_vzero(), c1 = Q6_V_vzero(), c2 = Q6_V_vzero(), c3 = Q6_V_vzero();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const HVX_Vector ki = kn_p[i], qi = qn_p[i];
            const HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v_r0[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(ki, dl0)));
            const HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v_r1[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(ki, dl1)));
            const HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v_r2[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(ki, dl2)));
            const HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(v_r3[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(ki, dl3)));
            v_r0[i] = u0; v_r1[i] = u1; v_r2[i] = u2; v_r3[i] = u3;
            c0 = Q6_Vqf32_vadd_Vqf32Vqf32(c0, Q6_Vqf32_vmpy_VsfVsf(u0, qi));
            c1 = Q6_Vqf32_vadd_Vqf32Vqf32(c1, Q6_Vqf32_vmpy_VsfVsf(u1, qi));
            c2 = Q6_Vqf32_vadd_Vqf32Vqf32(c2, Q6_Vqf32_vmpy_VsfVsf(u2, qi));
            c3 = Q6_Vqf32_vadd_Vqf32Vqf32(c3, Q6_Vqf32_vmpy_VsfVsf(u3, qi));
        }
        HVX_Vector core_arr[4] = {Q6_Vsf_equals_Vqf32(c0), Q6_Vsf_equals_Vqf32(c1),
                                  Q6_Vsf_equals_Vqf32(c2), Q6_Vsf_equals_Vqf32(c3)};
        *reinterpret_cast<HVX_Vector *>(cores[r / 4]) = hvx_sum_rows_sf<4>(core_arr);
    }
    for (int64_t r = 0; r < n_rows; r += 4) {
        const float *const lanes = cores[r / 4];
        float *core_out = core_base + r;
        core_out[0] = lanes[gdn_row_lane<4>(0)];
        core_out[1] = lanes[gdn_row_lane<4>(1)];
        core_out[2] = lanes[gdn_row_lane<4>(2)];
        core_out[3] = lanes[gdn_row_lane<4>(3)];
    }
}
#endif

// The gates' FP32 rows (in_proj_b, in_proj_a) of each part's heads, loaded into the stash behind the product before the
// recurrence (weights_next_rows): the generated gate reads them through gdn_gate_row.
struct gdn_gate_rows_state {
    const float *b;  // null: read the weights where they are
    int64_t heads, width;
};
inline gdn_gate_rows_state g_gdn_gate_rows;
inline const float *gdn_gate_row(const float *weight, int64_t head, int64_t width) {
    const gdn_gate_rows_state &g = g_gdn_gate_rows;
    if (!g.b) return weight + head * width;
    const int64_t share = g.heads / pool_parts, part = head / share;
    const float *const at = reinterpret_cast<const float *>(g_ahead.stash + part * ahead_slot_bytes);
    return at + ((weight == g.b ? 0 : share) + head % share) * width;
}

template <int KeyDim>
inline void gdn_delta_part_v81(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const gdn_delta_job *>(opaque);
    constexpr int NV = KeyDim / 32;
    const int64_t first = job.value_heads * part / parts, last = job.value_heads * (part + 1) / parts;
    if (first >= last) return;
    constexpr int64_t dma_rows = 32;
    constexpr unsigned chunk_bytes = unsigned(dma_rows * KeyDim * 4);
    // Chunks a part reads ahead, and its buffers: the reads ahead, the chunk in work and the write-backs under way.
#if !defined(FTT_GDN_DEPTH)
#define FTT_GDN_DEPTH 5
#endif
    constexpr int depth = FTT_GDN_DEPTH, nbuf = int(q8_0_slot_bytes / chunk_bytes) < 2 * depth ? int(q8_0_slot_bytes / chunk_bytes) : 2 * depth;
    static_assert(nbuf > depth, "a slot holds the reads ahead and a write-back");
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    float *const part_state = job.state + first * job.value_dim * KeyDim;
    const int64_t chunks = (last - first) * job.value_dim / dma_rows;
    udma_ring &ring = g_udma_rings[part];
#if defined(FTT_HEXAGON_FASTRPC)
    constexpr unsigned bypass = 1u;
#else
    constexpr unsigned bypass = 0u;
#endif
    auto push_dma = [&](const void *src, void *dst, bool order) -> udma_descriptor * {
        if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
        udma_descriptor *x = &ring.descriptors[ring.next++ % udma_ring_size];
        memset(x, 0, sizeof(*x));
        x->desc_size = 1;
        x->src_bypass = bypass;
        x->dst_bypass = bypass;
        x->order = order ? 1u : 0u;
        x->src = src; x->dst = dst;
        x->row_size = chunk_bytes; x->nrows = 1;
        x->src_stride = chunk_bytes; x->dst_stride = chunk_bytes;
        __asm__ __volatile__(" release(%0):at" : : "r"(x) : "memory");
        __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(x) : "memory");
        ring.tail = x;
        return x;
    };
    udma_descriptor *reads[nbuf] = {}, *writes[nbuf] = {};
    auto buf_of = [&](int64_t c) { return slots + (c % nbuf) * chunk_bytes; };
    auto do_read = [&](int64_t c) {
        reads[c % nbuf] = push_dma(part_state + c * dma_rows * KeyDim, buf_of(c), false);
    };
    for (int64_t c = 0; c < depth && c < chunks; ++c) do_read(c);
    int64_t chunk = -1;
    float *dma_ptr = nullptr;
    auto next_chunk = [&]() {
        if (chunk >= 0) {
            __asm__ __volatile__(" syncht" ::: "memory");
            writes[chunk % nbuf] = push_dma(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, false);
            const int64_t ahead = chunk + depth;
            if (ahead < chunks) {
                if (writes[ahead % nbuf]) { udma_wait(writes[ahead % nbuf]); writes[ahead % nbuf] = nullptr; }
                do_read(ahead);
            }
        }
        ++chunk;
        udma_wait(reads[chunk % nbuf]);
        dma_ptr = reinterpret_cast<float *>(buf_of(chunk));
    };

    const float *const targets = job.qkv + 2 * job.key_heads * KeyDim;
    const gdn_output_norm *const norm = job.norm;
    int64_t cached_kh = -1;
    alignas(128) HVX_Vector kn[NV], qn[NV], knd[NV];
    if (g_gdn_gate_rows.b)
        for (unsigned u = 0; u < g_ahead.count[part]; ++u) udma_wait(&g_ahead.descriptors[g_ahead.bank][part][u]);
    for (int64_t head = first; head < last; ++head) {
        const int64_t kh = gdn_key_head(job, head);
        if (kh != cached_kh) {
            cached_kh = kh;
            const float *qp = job.qkv + kh * KeyDim;
            const float *kp = job.qkv + job.key_heads * KeyDim + kh * KeyDim;
            HVX_Vector qv[NV], kv[NV];
            qv[0] = *reinterpret_cast<const HVX_UVector *>(qp);
            kv[0] = *reinterpret_cast<const HVX_UVector *>(kp);
            HVX_Vector qss = Q6_Vqf32_vmpy_VsfVsf(qv[0], qv[0]);
            HVX_Vector kss = Q6_Vqf32_vmpy_VsfVsf(kv[0], kv[0]);
            for (int i = 1; i < NV; ++i) {
                qv[i] = *reinterpret_cast<const HVX_UVector *>(qp + 32 * i);
                kv[i] = *reinterpret_cast<const HVX_UVector *>(kp + 32 * i);
                qss = Q6_Vqf32_vadd_Vqf32Vqf32(qss, Q6_Vqf32_vmpy_VsfVsf(qv[i], qv[i]));
                kss = Q6_Vqf32_vadd_Vqf32Vqf32(kss, Q6_Vqf32_vmpy_VsfVsf(kv[i], kv[i]));
            }
            const float qs_val = hvx_sum_sf(Q6_Vsf_equals_Vqf32(qss));
            const float ks_val = hvx_sum_sf(Q6_Vsf_equals_Vqf32(kss));
            float qnorm, knorm;
            if (job.norm_add) {
                qnorm = sqrtf(qs_val + job.epsilon);
                knorm = sqrtf(ks_val + job.epsilon);
            } else {
                qnorm = sqrtf(qs_val); knorm = sqrtf(ks_val);
                if (qnorm < job.epsilon) qnorm = job.epsilon;
                if (knorm < job.epsilon) knorm = job.epsilon;
            }
            const HVX_Vector qinv = hvx_splat_sf(job.query_scale / qnorm);
            const HVX_Vector kinv = hvx_splat_sf(1.0f / knorm);
            for (int i = 0; i < NV; ++i) {
                qn[i] = Q6_Vsf_vmpy_VsfVsf(qv[i], qinv);
                kn[i] = Q6_Vsf_vmpy_VsfVsf(kv[i], kinv);
            }
        }
        float beta, decay;
        if (job.gate) job.gate(job.gate_context, head, &beta, &decay);
        else { beta = job.gates[2 * head]; decay = job.gates[2 * head + 1]; }
        const HVX_Vector decay_v = hvx_splat_sf(decay);
        for (int i = 0; i < NV; ++i) knd[i] = Q6_Vsf_vmpy_VsfVsf(kn[i], decay_v);
        float *const head_core = job.core + head * job.value_dim;
        for (int64_t v = 0; v < job.value_dim; v += 4) {
            const int64_t value = head * job.value_dim + v;
            const int64_t in_chunk = (value - first * job.value_dim) % dma_rows;
            if (in_chunk == 0) next_chunk();
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            if constexpr (KeyDim == 128) {
                const int64_t rem_chunk = dma_rows - in_chunk;
                const int64_t rem_head = job.value_dim - v;
                const int64_t step = rem_chunk < rem_head ? rem_chunk : rem_head;
                gdn_delta_chunk32_k128_v81_asm(dma_ptr + in_chunk * KeyDim, knd, kn, qn, decay, beta,
                                               targets + value, head_core + v, step);
                v += step - 4;
                continue;
            }
#endif
            HVX_Vector *r0 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 0) * KeyDim);
            HVX_Vector *r1 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 1) * KeyDim);
            HVX_Vector *r2 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 2) * KeyDim);
            HVX_Vector *r3 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 3) * KeyDim);
            HVX_Vector rec0 = Q6_Vqf32_vmpy_VsfVsf(r0[0], knd[0]);
            HVX_Vector rec1 = Q6_Vqf32_vmpy_VsfVsf(r1[0], knd[0]);
            HVX_Vector rec2 = Q6_Vqf32_vmpy_VsfVsf(r2[0], knd[0]);
            HVX_Vector rec3 = Q6_Vqf32_vmpy_VsfVsf(r3[0], knd[0]);
#pragma unroll
            for (int i = 1; i < NV; ++i) {
                rec0 = Q6_Vqf32_vadd_Vqf32Vqf32(rec0, Q6_Vqf32_vmpy_VsfVsf(r0[i], knd[i]));
                rec1 = Q6_Vqf32_vadd_Vqf32Vqf32(rec1, Q6_Vqf32_vmpy_VsfVsf(r1[i], knd[i]));
                rec2 = Q6_Vqf32_vadd_Vqf32Vqf32(rec2, Q6_Vqf32_vmpy_VsfVsf(r2[i], knd[i]));
                rec3 = Q6_Vqf32_vadd_Vqf32Vqf32(rec3, Q6_Vqf32_vmpy_VsfVsf(r3[i], knd[i]));
            }
            HVX_Vector rec_arr[4] = {Q6_Vsf_equals_Vqf32(rec0), Q6_Vsf_equals_Vqf32(rec1),
                                     Q6_Vsf_equals_Vqf32(rec2), Q6_Vsf_equals_Vqf32(rec3)};
            alignas(128) float lanes[32];
            *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<4>(rec_arr);
            const HVX_Vector dl0 = hvx_splat_sf((targets[value + 0] - lanes[gdn_row_lane<4>(0)]) * beta);
            const HVX_Vector dl1 = hvx_splat_sf((targets[value + 1] - lanes[gdn_row_lane<4>(1)]) * beta);
            const HVX_Vector dl2 = hvx_splat_sf((targets[value + 2] - lanes[gdn_row_lane<4>(2)]) * beta);
            const HVX_Vector dl3 = hvx_splat_sf((targets[value + 3] - lanes[gdn_row_lane<4>(3)]) * beta);
            HVX_Vector c0 = Q6_V_vzero(), c1 = Q6_V_vzero(), c2 = Q6_V_vzero(), c3 = Q6_V_vzero();
#pragma unroll
            for (int i = 0; i < NV; ++i) {
                const HVX_Vector u0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(kn[i], dl0)));
                const HVX_Vector u1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(kn[i], dl1)));
                const HVX_Vector u2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(kn[i], dl2)));
                const HVX_Vector u3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3[i], decay_v), Q6_Vqf32_vmpy_VsfVsf(kn[i], dl3)));
                r0[i] = u0; r1[i] = u1; r2[i] = u2; r3[i] = u3;
                c0 = Q6_Vqf32_vadd_Vqf32Vqf32(c0, Q6_Vqf32_vmpy_VsfVsf(u0, qn[i]));
                c1 = Q6_Vqf32_vadd_Vqf32Vqf32(c1, Q6_Vqf32_vmpy_VsfVsf(u1, qn[i]));
                c2 = Q6_Vqf32_vadd_Vqf32Vqf32(c2, Q6_Vqf32_vmpy_VsfVsf(u2, qn[i]));
                c3 = Q6_Vqf32_vadd_Vqf32Vqf32(c3, Q6_Vqf32_vmpy_VsfVsf(u3, qn[i]));
            }
            HVX_Vector core_arr[4] = {Q6_Vsf_equals_Vqf32(c0), Q6_Vsf_equals_Vqf32(c1),
                                      Q6_Vsf_equals_Vqf32(c2), Q6_Vsf_equals_Vqf32(c3)};
            *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<4>(core_arr);
            head_core[v + 0] = lanes[gdn_row_lane<4>(0)];
            head_core[v + 1] = lanes[gdn_row_lane<4>(1)];
            head_core[v + 2] = lanes[gdn_row_lane<4>(2)];
            head_core[v + 3] = lanes[gdn_row_lane<4>(3)];
        }
        if (norm) {
            const HVX_Vector c0v = *reinterpret_cast<const HVX_UVector *>(head_core);
            HVX_Vector ss = Q6_Vqf32_vmpy_VsfVsf(c0v, c0v);
            for (int64_t i = 32; i < job.value_dim; i += 32) {
                const HVX_Vector cv = *reinterpret_cast<const HVX_UVector *>(head_core + i);
                ss = Q6_Vqf32_vadd_Vqf32Vqf32(ss, Q6_Vqf32_vmpy_VsfVsf(cv, cv));
            }
            const HVX_Vector r = hvx_splat_sf(ftt::rsqrt(hvx_sum_sf(Q6_Vsf_equals_Vqf32(ss)) / float(job.value_dim) + norm->epsilon));
            float *const dst = norm->result + head * job.value_dim;
            const float *const zp = norm->z + head * job.value_dim;
            int64_t i = 0;
            for (; i + 128 <= job.value_dim; i += 128) {
                HVX_Vector zv[4], act[4];
                for (int q = 0; q < 4; ++q) zv[q] = *reinterpret_cast<const HVX_UVector *>(zp + i + 32 * q);
                if (norm->sigmoid_gate) {
                    for (int q = 0; q < 4; ++q) act[q] = zv[q];
                    hvx_sigmoid_n(act);
                } else {
                    hvx_sigmoid_gate_n(act, zv, zv);
                }
                for (int q = 0; q < 4; ++q) {
                    const HVX_Vector cv = *reinterpret_cast<const HVX_UVector *>(head_core + i + 32 * q);
                    const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(norm->weight + i + 32 * q);
                    *reinterpret_cast<HVX_UVector *>(dst + i + 32 * q) =
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cv, r), wv), act[q]);
                }
            }
            for (; i < job.value_dim; i += 32) {
                HVX_Vector zv[1] = {*reinterpret_cast<const HVX_UVector *>(zp + i)}, act[1];
                if (norm->sigmoid_gate) {
                    act[0] = zv[0];
                    hvx_sigmoid_n(act);
                } else {
                    hvx_sigmoid_gate_n(act, zv, zv);
                }
                const HVX_Vector cv = *reinterpret_cast<const HVX_UVector *>(head_core + i);
                const HVX_Vector wv = *reinterpret_cast<const HVX_UVector *>(norm->weight + i);
                *reinterpret_cast<HVX_UVector *>(dst + i) =
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(cv, r), wv), act[0]);
            }
        }
    }
    if (chunk >= 0) {
        __asm__ __volatile__(" syncht" ::: "memory");
        writes[chunk % nbuf] = push_dma(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, false);
        weights_tail(part, parts);  // the output projection's first chunks
        for (int b = 0; b < nbuf; ++b) if (writes[b]) udma_wait(writes[b]);
        for (int b = 0; b < nbuf; ++b) if (reads[b] && !reads[b]->done) udma_wait(reads[b]);
    }
}

struct gdn_spec_commit_job {
    const float *qkv;
    int64_t qkv_stride;
    float *state;
    const float *gates;
    int64_t tokens, value_heads, key_heads, repeats, value_dim;
    bool tiled, norm_add;
    float epsilon;
    unsigned char *vtcm;
};
alignas(128) inline HVX_Vector g_gdn_commit_kn[pool_parts][16][4];

// Single-pass UDMA-HVX exact FP32 GDN state commit for speculative decoding (1 <= tokens <= 16):
// Streams each layer's S matrix through VTCM ONCE (zero transpose, zero HMX overhead, exact FP32 sequential rule).
template <int KeyDim>
inline void gdn_spec_commit_part_v81(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const gdn_spec_commit_job *>(opaque);
    constexpr int NV = KeyDim / 32;
    const int64_t first = job.value_heads * part / parts, last = job.value_heads * (part + 1) / parts;
    if (first >= last) return;
    constexpr int64_t dma_rows = 32;
    constexpr int nbuf = 4;
    constexpr unsigned chunk_bytes = unsigned(dma_rows * KeyDim * 4);
    unsigned char *const slots = job.vtcm + part * q8_0_slot_bytes;
    float *const part_state = job.state + first * job.value_dim * KeyDim;
    const int64_t chunks = (last - first) * job.value_dim / dma_rows;
    udma_ring &ring = g_udma_rings[part];
#if defined(FTT_HEXAGON_FASTRPC)
    constexpr unsigned bypass = 1u;
#else
    constexpr unsigned bypass = 0u;
#endif
    auto push_dma = [&](const void *src, void *dst, bool order) -> udma_descriptor * {
        if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
        udma_descriptor *x = &ring.descriptors[ring.next++ % udma_ring_size];
        memset(x, 0, sizeof(*x));
        x->desc_size = 1;
        x->src_bypass = bypass;
        x->dst_bypass = bypass;
        x->order = order ? 1u : 0u;
        x->src = src; x->dst = dst;
        x->row_size = unsigned(KeyDim * 4); x->nrows = unsigned(dma_rows);
        x->src_stride = unsigned(KeyDim * 4); x->dst_stride = unsigned(KeyDim * 4);
        __asm__ __volatile__(" release(%0):at" : : "r"(x));
        __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(x));
        ring.tail = x;
        return x;
    };
    udma_descriptor *reads[nbuf] = {}, *writes[nbuf] = {};
    auto buf_of = [&](int64_t c) { return slots + (c % nbuf) * chunk_bytes; };
    auto do_read = [&](int64_t c) {
        reads[c % nbuf] = push_dma(part_state + c * dma_rows * KeyDim, buf_of(c), false);
    };
    do_read(0);
    if (chunks > 1) do_read(1);
    int64_t chunk = -1;
    float *dma_ptr = nullptr;
    auto next_chunk = [&]() {
        if (chunk >= 0) {
            __asm__ __volatile__(" syncht" ::: "memory");
            writes[chunk % nbuf] = push_dma(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
            const int64_t ahead = chunk + 2;
            if (ahead < chunks) {
                if (writes[ahead % nbuf]) { udma_wait(writes[ahead % nbuf]); writes[ahead % nbuf] = nullptr; }
                do_read(ahead);
            }
        }
        ++chunk;
        udma_wait(reads[chunk % nbuf]);
        dma_ptr = reinterpret_cast<float *>(buf_of(chunk));
    };

    const int64_t K = job.tokens;
    int64_t cached_kh = -1;
    HVX_Vector (*kn_buf)[4] = g_gdn_commit_kn[part];
    for (int64_t head = first; head < last; ++head) {
        const int64_t kh = job.tiled ? head % job.key_heads : head / job.repeats;
        if (kh != cached_kh) {
            cached_kh = kh;
            for (int64_t t = 0; t < K; ++t) {
                const float *kp = job.qkv + t * job.qkv_stride + job.key_heads * KeyDim + kh * KeyDim;
                HVX_Vector kv[NV];
                kv[0] = *reinterpret_cast<const HVX_UVector *>(kp);
                HVX_Vector kss = Q6_Vqf32_vmpy_VsfVsf(kv[0], kv[0]);
                for (int i = 1; i < NV; ++i) {
                    kv[i] = *reinterpret_cast<const HVX_UVector *>(kp + 32 * i);
                    kss = Q6_Vqf32_vadd_Vqf32Vqf32(kss, Q6_Vqf32_vmpy_VsfVsf(kv[i], kv[i]));
                }
                const float ks_val = hvx_sum_sf(Q6_Vsf_equals_Vqf32(kss));
                float knorm;
                if (job.norm_add) {
                    knorm = sqrtf(ks_val + job.epsilon);
                } else {
                    knorm = sqrtf(ks_val);
                    if (knorm < job.epsilon) knorm = job.epsilon;
                }
                const HVX_Vector kinv = hvx_splat_sf(1.0f / knorm);
                for (int i = 0; i < NV; ++i) kn_buf[t][i] = Q6_Vsf_vmpy_VsfVsf(kv[i], kinv);
            }
        }
        float beta_arr[16], decay_arr[16];
        int32_t decay_bits[16];
        const float *val_ptrs[16];
        for (int64_t t = 0; t < K; ++t) {
            const float *gp = job.gates + t * 2 * job.value_heads + 2 * head;
            beta_arr[t] = gp[0];
            decay_arr[t] = hexagon_libm_expf(gp[1]);
            memcpy(&decay_bits[t], &decay_arr[t], 4);
            val_ptrs[t] = job.qkv + t * job.qkv_stride + 2 * job.key_heads * KeyDim + head * job.value_dim;
        }
        auto f32_bits = [](float x) __attribute__((always_inline)) -> int32_t {
            int32_t b; memcpy(&b, &x, 4); return b;
        };
        for (int64_t v = 0; v < job.value_dim; v += 4) {
            const int64_t value = head * job.value_dim + v;
            const int64_t in_chunk = (value - first * job.value_dim) % dma_rows;
            if (in_chunk == 0) next_chunk();
            HVX_Vector *r0 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 0) * KeyDim);
            HVX_Vector *r1 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 1) * KeyDim);
            HVX_Vector *r2 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 2) * KeyDim);
            HVX_Vector *r3 = reinterpret_cast<HVX_Vector *>(dma_ptr + (in_chunk + 3) * KeyDim);
            HVX_Vector s0[NV], s1[NV], s2[NV], s3[NV];
#pragma unroll
            for (int i = 0; i < NV; ++i) { s0[i] = r0[i]; s1[i] = r1[i]; s2[i] = r2[i]; s3[i] = r3[i]; }
            for (int64_t t = 0; t < K; ++t) {
                const float dt = decay_arr[t];
                const int32_t db = decay_bits[t];
                const HVX_Vector *knt = kn_buf[t];
                HVX_Vector rec0 = Q6_Vqf32_vmpy_VsfVsf(s0[0], knt[0]);
                HVX_Vector rec1 = Q6_Vqf32_vmpy_VsfVsf(s1[0], knt[0]);
                HVX_Vector rec2 = Q6_Vqf32_vmpy_VsfVsf(s2[0], knt[0]);
                HVX_Vector rec3 = Q6_Vqf32_vmpy_VsfVsf(s3[0], knt[0]);
#pragma unroll
                for (int i = 1; i < NV; ++i) {
                    rec0 = Q6_Vqf32_vadd_Vqf32Vqf32(rec0, Q6_Vqf32_vmpy_VsfVsf(s0[i], knt[i]));
                    rec1 = Q6_Vqf32_vadd_Vqf32Vqf32(rec1, Q6_Vqf32_vmpy_VsfVsf(s1[i], knt[i]));
                    rec2 = Q6_Vqf32_vadd_Vqf32Vqf32(rec2, Q6_Vqf32_vmpy_VsfVsf(s2[i], knt[i]));
                    rec3 = Q6_Vqf32_vadd_Vqf32Vqf32(rec3, Q6_Vqf32_vmpy_VsfVsf(s3[i], knt[i]));
                }
                HVX_Vector rec_arr[4] = {Q6_Vsf_equals_Vqf32(rec0), Q6_Vsf_equals_Vqf32(rec1),
                                         Q6_Vsf_equals_Vqf32(rec2), Q6_Vsf_equals_Vqf32(rec3)};
                alignas(128) float lanes[32];
                *reinterpret_cast<HVX_Vector *>(lanes) = hvx_sum_rows_sf<4>(rec_arr);
                const float *tv = val_ptrs[t] + v;
                const float bt = beta_arr[t];
                const int32_t dl0 = f32_bits((tv[0] - dt * lanes[gdn_row_lane<4>(0)]) * bt);
                const int32_t dl1 = f32_bits((tv[1] - dt * lanes[gdn_row_lane<4>(1)]) * bt);
                const int32_t dl2 = f32_bits((tv[2] - dt * lanes[gdn_row_lane<4>(2)]) * bt);
                const int32_t dl3 = f32_bits((tv[3] - dt * lanes[gdn_row_lane<4>(3)]) * bt);
#pragma unroll
                for (int i = 0; i < NV; ++i) {
                    s0[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(s0[i], db), Q6_Vqf32_vmpy_VsfRsf(knt[i], dl0)));
                    s1[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(s1[i], db), Q6_Vqf32_vmpy_VsfRsf(knt[i], dl1)));
                    s2[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(s2[i], db), Q6_Vqf32_vmpy_VsfRsf(knt[i], dl2)));
                    s3[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(s3[i], db), Q6_Vqf32_vmpy_VsfRsf(knt[i], dl3)));
                }
            }
#pragma unroll
            for (int i = 0; i < NV; ++i) { r0[i] = s0[i]; r1[i] = s1[i]; r2[i] = s2[i]; r3[i] = s3[i]; }
        }
    }
    if (chunk >= 0) {
        __asm__ __volatile__(" syncht" ::: "memory");
        writes[chunk % nbuf] = push_dma(buf_of(chunk), part_state + chunk * dma_rows * KeyDim, true);
        for (int b = 0; b < nbuf; ++b) if (writes[b]) udma_wait(writes[b]);
        for (int b = 0; b < nbuf; ++b) if (reads[b] && !reads[b]->done) udma_wait(reads[b]);
    }
}

template <int KeyDim>
inline bool gdn_spec_replay_state_v81(const float *qkv, int64_t qkv_stride, float *state, const float *gates,
                                      int64_t tokens, int64_t value_heads, int64_t key_heads, int64_t repeats,
                                      int64_t value_dim, bool tiled, float epsilon, bool norm_add) {
    if constexpr (KeyDim != 128) return false;
    if (tokens < 1 || tokens > 16 || value_dim <= 0 || (value_dim % 32) != 0) return false;
    unsigned char *vtcm = q8_0_vtcm();
    if (!vtcm) return false;
    gdn_spec_commit_job job{qkv, qkv_stride, state, gates, tokens, value_heads, key_heads, repeats,
                            value_dim, tiled, norm_add, epsilon, vtcm};
    parallel_parts(gdn_spec_commit_part_v81<KeyDim>, &job);
    return true;
}
#else
template <int KeyDim>
inline bool gdn_spec_replay_state_v81(const float *, int64_t, float *, const float *, int64_t, int64_t,
                                      int64_t, int64_t, int64_t, bool, float, bool) { return false; }
#endif

// The decode delta rule over all value heads; gates[2h], gates[2h + 1] are
// head h's beta and decay. KeyDim % 32 == 0. Instantiated for any buffer
// types, it runs only for FP32 ones (gdn_hvx_types) and returns whether it ran.
template <int KeyDim, class Q, class S, class C>
inline bool gdn_delta_rule(const Q *qkv_any, S *state_any, C *core_any, const float *gates, int64_t value_heads,
                           int64_t key_heads, int64_t repeats, int64_t value_dim, bool tiled, float epsilon,
                           bool norm_add, float query_scale, const gdn_output_norm *norm = nullptr,
                           void (*gate)(void *, int64_t, float *, float *) = nullptr, void *gate_context = nullptr,
                           bool *norm_fused = nullptr) {
    static_assert(KeyDim % 32 == 0, "key_dim must fill HVX vectors");
    if constexpr (!gdn_hvx_types<const Q *, S *, C *>()) {
        return false;
    } else {
    unsigned char *vtcm = nullptr;
#if defined(FTT_HEXAGON_HMX)
    vtcm = q8_0_vtcm();
#endif
    if (value_heads > gdn_max_heads || key_heads > gdn_max_key_heads) __builtin_trap();
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && defined(FTT_HEXAGON_HMX)
    if constexpr (KeyDim == 128) {
        if (vtcm && (value_dim % 32 == 0) && (value_dim > 0)) {
            if (norm_fused) *norm_fused = norm != nullptr;
            gdn_delta_job job{qkv_any, state_any, core_any, gates, value_heads, key_heads, repeats, KeyDim, value_dim,
                              tiled, norm_add, epsilon, query_scale, norm, vtcm, gate, gate_context};
            if (value_heads < int64_t(pool_parts)) g_next.base = nullptr;
            // The rows behind the previous product are the gates' (gdn_gate_row); anything else in the stash is dropped.
            if (g_ahead.base && g_ahead.rows && g_ahead.panels == value_heads && value_heads % pool_parts == 0
                && value_heads / pool_parts * g_ahead.k == ahead_rows_chunk && g_ahead.count[0] == 2)
                g_gdn_gate_rows = {reinterpret_cast<const float *>(g_ahead.base), value_heads, g_ahead.k / 4};
            else
                weights_ahead_drop();
            parallel_parts(gdn_delta_part_v81<KeyDim>, &job);
            if (g_gdn_gate_rows.b) g_ahead.base = nullptr;
            g_gdn_gate_rows.b = nullptr;
            weights_next_started();
            return true;
        }
    }
#endif
    if (norm && value_heads * value_dim > gdn_max_act) norm = nullptr;  // the norm phase runs after the core
    if (norm_fused) *norm_fused = norm != nullptr;
    gdn_delta_job job{qkv_any, state_any, core_any, gates, value_heads, key_heads, repeats, KeyDim, value_dim,
                      tiled, norm_add, epsilon, query_scale, norm, vtcm, gate, gate_context};
    // The heads in the order the parts reach them (their t-th heads, part by part); the first head of each
    // key head in that order normalizes it.
    gdn_flow &flow = g_gdn_flow;
    flow.epoch += 1;
    if (!flow.epoch) flow.epoch = 1;  // 0 is never ready
    flow.next_norm = flow.next_silu = flow.outs_done = 0;
    flow.key_count = 0;
    flow.heads = value_heads;
    bool seen[gdn_max_key_heads] = {};
    int64_t n = 0;
    for (int64_t t = 0; n < value_heads; ++t)
        for (unsigned p = 0; p < pool_parts; ++p) {
            const int64_t first = value_heads * p / pool_parts, last = value_heads * (p + 1) / pool_parts;
            if (first + t >= last) continue;
            const int64_t head = first + t, key_head = gdn_key_head(job, head);
            flow.order[n] = head;
            if (!seen[key_head]) flow.key_order[flow.key_count++] = key_head;
            seen[key_head] = true;
            ++n;
        }
    // The state is also written by the prefill programs (stores through the cache): one write-back of L1 and L2,
    // then every state row in memory is current and the decode transfers (reads, write-backs) may bypass L2. The
    // flush covers this cDSP's whole cache, other sessions' lines too.
    if (vtcm) job.bypass = qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE) == QURT_EOK;
    const unsigned long long t_p = FTT_GDN_T();
    parallel_parts_side(gdn_delta_part<KeyDim>, &job, gdn_side_part<KeyDim>, &job);
    if (norm)
        while (__atomic_load_n(&flow.outs_done, __ATOMIC_ACQUIRE) < unsigned(value_heads))
            __asm__ __volatile__("pause(#8)" ::: "memory");
    FTT_GDN_PHASE(4, t_p);
    return true;
    }
}

#if defined(FTT_HEXAGON_HMX)
// gdn_norm_gate_rows with its rows handed to the next projection: groups of 4 rows as 2 tokens x 2 heads
// (each row's operations those of gdn_norm_gate_rows), the head's two token rows written into the packed
// activation tile (hmx_pack_tile's vector) at vtcm + offset right away (see act_handoff_region).
// Per pool part: UDMA descriptors for the staged token-pair rows (x and z of a pair, two pairs in flight).
inline udma_descriptor *norm_stage_rows(udma_ring &r, const float *src, float *dst, unsigned row_bytes,
                                        unsigned src_stride, bool src_bypass = false) {
    if (!r.tail) r.tail = &r.descriptors[udma_ring_size - 1];
    udma_descriptor *x = &r.descriptors[r.next++ % udma_ring_size];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;
    x->src_bypass = src_bypass ? 1u : 0u;
    x->src = src;
    x->dst = dst;
    x->row_size = row_bytes;
    x->nrows = 2;
    x->src_stride = src_stride;
    x->dst_stride = row_bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

template <int ValueDim>
inline void gdn_norm_gate_pairs(float *rows, const float *z, const float *weight, int64_t stride, int64_t tokens,
                                int64_t heads, float epsilon, unsigned char *vtcm, uint32_t offset,
                                bool sigmoid_gate = false) {
    constexpr int vectors = ValueDim / 32;
    constexpr int R = 4;
    const int64_t head_pairs = (heads + 1) / 2, k_tiles = heads * vectors;
    // The stage: per part two buffers of a token pair's x and z rows (2 x 2 x width floats), under the tiles.
    const uint64_t width_bytes = uint64_t(heads * ValueDim * 4), pair_bytes = 4 * width_bytes;
    unsigned char *stage = nullptr;
    if (width_bytes <= 0xffff && stride * 4 <= 0xffff && uint64_t(pool_parts) * 2 * pair_bytes + 2048 <= offset)
        stage = vtcm + ((offset - uint64_t(pool_parts) * 2 * pair_bytes) & ~uint64_t(2047));
    // silu of an FP16 value by table at the bottom of VTCM: silu_table[h] = hvx_silu_n(float(h)) for every FP16
    // bit pattern h (the same operations: the same results). z rows from an HMX projection hold FP16 values;
    // each group of z vectors is checked (FP32 -> FP16 -> FP32 exact) and computed as before otherwise.
    constexpr uint64_t silu_table_bytes = 65536 * 4, silu_gather_bytes = 16 * 128;
    float *silu_table = nullptr;
#if !(defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
    if (silu_table_bytes + pool_parts * silu_gather_bytes <= uint64_t(stage ? stage - vtcm : offset)) {
        alignas(128) static float s_fp16_silu[65536];
        static int s_fp16_silu_ready = 0;
        alignas(128) static float s_fp16_sigmoid[65536];
        static int s_fp16_sigmoid_ready = 0;
        float *const host_tbl = sigmoid_gate ? s_fp16_sigmoid : s_fp16_silu;
        int &host_ready = sigmoid_gate ? s_fp16_sigmoid_ready : s_fp16_silu_ready;
        silu_table = reinterpret_cast<float *>(vtcm);
        if (!host_ready) {
            parallel_for(65536 / 64, [host_tbl, sigmoid_gate](int64_t begin, int64_t end) {
                alignas(128) int16_t lanes_b[64];
                for (int i = 0; i < 64; ++i) lanes_b[i] = int16_t(i);
                const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b);
                for (int64_t g = begin; g < end; ++g) {  // FP16 patterns [64 g, 64 g + 64) as FP32, then silu/sigmoid
                    const HVX_Vector h = Q6_Vh_vadd_VhVh(lanes, Q6_Vh_vsplat_R(int32_t(64 * g)));
                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(h);  // lo: even lanes (patterns 64 g + 2 i), hi: odd
                    HVX_Vector v[2] = {Q6_V_lo_W(w), Q6_V_hi_W(w)};
                    if (sigmoid_gate) hvx_sigmoid_n(v);
                    else hvx_silu_n(v);
                    const HVX_VectorPair back = Q6_W_vshuff_VVR(v[1], v[0], -4);  // words in pattern order
                    reinterpret_cast<HVX_Vector *>(host_tbl + 64 * g)[0] = Q6_V_lo_W(back);
                    reinterpret_cast<HVX_Vector *>(host_tbl + 64 * g)[1] = Q6_V_hi_W(back);
                }
            });
            host_ready = 1;
        }
        parallel_for(65536 / 32, [silu_table, host_tbl](int64_t begin, int64_t end) {
            const auto *src = reinterpret_cast<const HVX_Vector *>(host_tbl);
            auto *dst = reinterpret_cast<HVX_Vector *>(silu_table);
            for (int64_t i = begin; i < end; ++i) dst[i] = src[i];
        });
    }
#endif
    const bool use_bypass = stage && (uint64_t(tokens) * width_bytes >= 2u * 1024u * 1024u);
    if (use_bypass)
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
    const bool use_nt = (uint64_t(tokens) * width_bytes >= 2u * 1024u * 1024u)
                        && !((reinterpret_cast<uintptr_t>(rows) | (stride * 4)) & 127);
    parallel_for((tokens / 2) * head_pairs, [&](int64_t begin, int64_t end) {
        const int64_t part = (begin * pool_parts + (tokens / 2) * head_pairs - 1) / ((tokens / 2) * head_pairs);
        float *const buf[2] = {stage ? reinterpret_cast<float *>(stage + (part * 2) * pair_bytes) : nullptr,
                               stage ? reinterpret_cast<float *>(stage + (part * 2 + 1) * pair_bytes) : nullptr};
        udma_descriptor *pend[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
        const int64_t tp_first = begin / head_pairs, tp_last = (end - 1) / head_pairs;
        auto issue = [&](int64_t tp) {
            const int b = int((tp - tp_first) & 1);
            pend[b][0] = norm_stage_rows(g_udma_rings[part], rows + 2 * tp * stride, buf[b], unsigned(width_bytes),
                                         unsigned(stride * 4), use_bypass);
            pend[b][1] = norm_stage_rows(g_udma_rings[part], z + 2 * tp * stride, buf[b] + 2 * heads * ValueDim,
                                         unsigned(width_bytes), unsigned(stride * 4), use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        HVX_Vector w_v[vectors];
        for (int k = 0; k < vectors; ++k) w_v[k] = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        const hvx_minimax_sig_v81 sig_v81;
#endif
        if (stage) {
            issue(tp_first);
            if (tp_first + 1 <= tp_last) issue(tp_first + 1);
        }
        int64_t staged_tp = -1;
        const uint64_t piece = uint64_t(heads * ValueDim * 4);
        auto fetch = [&](int64_t pair) {  // the x and z rows of a token pair into L2
            if (2 * pair >= tokens || piece > 0xffff || stride * 4 > 0xffff) return;
            Q6_l2fetch_AP(rows + 2 * pair * stride, (uint64_t(stride * 4) << 32) | (piece << 16) | 2u);
            Q6_l2fetch_AP(const_cast<float *>(z + 2 * pair * stride), (uint64_t(stride * 4) << 32) | (piece << 16) | 2u);
        };
        int64_t fetched = begin / head_pairs;
        if (!stage) {
            fetch(fetched);
            fetch(++fetched);
        }
        for (int64_t u = begin; u < end; ++u) {
            const int64_t tp = u / head_pairs, h0 = 2 * (u % head_pairs), t0 = 2 * tp;
            const int bsel = int((tp - tp_first) & 1);
            if (stage && tp != staged_tp) {  // this pair's rows: wait for them, then ask for the pair after next
                udma_wait(pend[bsel][0]);
                udma_wait(pend[bsel][1]);
                staged_tp = tp;
                if (tp > tp_first && tp + 1 <= tp_last) issue(tp + 1);
            }
            if (!stage) while (fetched < tp + 2) fetch(++fetched);
            const int count = h0 + 1 < heads ? 4 : 2;
            float *x[R];
            const float *g[R];
            const float *xs[R];
            for (int r = 0; r < R; ++r) {  // r: token t0 + (r & 1), head h0 + (r >> 1)
                const int rr = r < count ? r : 0;
                const int64_t t = t0 + (rr & 1), h = h0 + (rr >> 1);
                x[r] = rows + t * stride + h * ValueDim;
                g[r] = stage ? buf[bsel] + 2 * heads * ValueDim + (rr & 1) * heads * ValueDim + h * ValueDim
                             : z + t * stride + h * ValueDim;
                xs[r] = stage ? buf[bsel] + (rr & 1) * heads * ValueDim + h * ValueDim : x[r];
            }
            HVX_Vector value[R][vectors], squares[R];
            for (int r = 0; r < R; ++r) {
                HVX_Vector sq = Q6_V_vzero();
                for (int k = 0; k < vectors; ++k) {
                    value[r][k] = *reinterpret_cast<const HVX_UVector *>(xs[r] + 32 * k);
                    sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(value[r][k], value[r][k]));
                }
                squares[r] = Q6_Vsf_equals_Vqf32(sq);
            }
            float sums[R];
            for (int r = 0; r < R; ++r) sums[r] = hvx_sum_sf(squares[r]);
            HVX_Vector inverse_rms[R];
            for (int r = 0; r < R; ++r) inverse_rms[r] = hvx_splat_sf(ftt::rsqrt(sums[r] / float(ValueDim) + epsilon));
            HVX_Vector gate[R * vectors];
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < vectors; ++k) gate[r * vectors + k] = *reinterpret_cast<const HVX_UVector *>(g[r] + 32 * k);
            bool gate_done = false;
            if (silu_table) {
                HVX_Vector idx[R * vectors], miss = Q6_V_vzero();
                for (int i = 0; i < R * vectors; ++i) {
                    const HVX_Vector h2 = Q6_Vhf_vcvt_VsfVsf(gate[i], gate[i]);  // word j: two copies of h(gate[j])
                    miss = Q6_V_vor_VV(miss, Q6_V_vxor_VV(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(h2)), gate[i]));
                    idx[i] = Q6_Vw_vasl_VwR(Q6_V_vand_VV(h2, Q6_V_vsplat_R(0xffff)), 2);
                }
                alignas(128) int32_t miss_b[32];
                *reinterpret_cast<HVX_Vector *>(miss_b) = miss;
                int32_t any = 0;
                for (int i = 0; i < 32; ++i) any |= miss_b[i];
                if (!any) {
                    HVX_Vector *gathered = reinterpret_cast<HVX_Vector *>(
                        reinterpret_cast<unsigned char *>(silu_table) + 65536 * 4 + part * 16 * 128);
                    const uint32_t base = uint32_t(reinterpret_cast<uintptr_t>(silu_table));
                    for (int i = 0; i < R * vectors; ++i) Q6_vgather_ARMVw(gathered + i, base, 65536 * 4 - 1, idx[i]);
                    for (int i = 0; i < R * vectors; ++i) gate[i] = gathered[i];
                    gate_done = true;
                }
            }
            if (!gate_done) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                for (int i = 0; i < R * vectors; i += 2) {
                    const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(sig_v81.eval(Q6_Vhf_vcvt_VsfVsf(gate[i], gate[i + 1])));
                    if (sigmoid_gate) {
                        gate[i] = Q6_V_lo_W(sw);
                        gate[i + 1] = Q6_V_hi_W(sw);
                    } else {
                        gate[i] = Q6_Vsf_vmpy_VsfVsf(gate[i], Q6_V_lo_W(sw));
                        gate[i + 1] = Q6_Vsf_vmpy_VsfVsf(gate[i + 1], Q6_V_hi_W(sw));
                    }
                }
#else
                if (sigmoid_gate) hvx_sigmoid_n(gate);
                else hvx_silu_n(gate);
#endif
            }
            HVX_Vector result[R][vectors];
            for (int r = 0; r < count; ++r)
                for (int k = 0; k < vectors; ++k) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    const HVX_Vector vw = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(value[r][k], inverse_rms[r]), w_v[k]);
                    result[r][k] = Q6_Vsf_vmpy_VsfVsf(vw, gate[r * vectors + k]);
#else
                    const HVX_Vector vw = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
                        Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(value[r][k], inverse_rms[r])), w_v[k]));
                    result[r][k] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw, gate[r * vectors + k]));
#endif
                    if (use_nt) hvx_store_nt_aligned(x[r] + 32 * k, result[r][k], q_all);
                    else hmx2_store_row(x[r] + 32 * k, result[r][k]);
                }
#if !(defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
            const int64_t rt = t0 / 32, p = (t0 % 32) / 2;
            for (int hh = 0; hh < count / 2; ++hh)
                for (int k = 0; k < vectors; ++k) {
                    const int64_t kt = (h0 + hh) * vectors + k;
                    reinterpret_cast<HVX_Vector *>(vtcm + offset + (rt * k_tiles + kt) * hmx_tile_bytes)[p] =
                        Q6_Vhf_vcvt_VsfVsf(result[2 * hh][k], result[2 * hh + 1][k]);
                }
#endif
        }
        for (int b = 0; b < 2; ++b)
            for (int k = 0; k < 2; ++k)
                if (pend[b][k] && !pend[b][k]->done) udma_wait(pend[b][k]);
    });
}
#endif

// The GDN output norm of prefill rows on HVX, in place: per token t and value
// head h over x = rows + t * stride + h * ValueDim,
//   x = ((x * rsqrt(mean(x^2) + epsilon)) * weight) * silu(z)
// with z at the same offsets from `z` (the template's arithmetic; summation
// order and the exponential differ by FP32 rounding).
template <int ValueDim>
inline void gdn_norm_gate_rows(float *rows, const float *z, const float *weight, int64_t stride, int64_t tokens,
                               int64_t heads, float epsilon, bool accurate_silu, bool handoff = false,
                               bool sigmoid_gate = false, bool w8a8_skip_ddr = false, bool w8a8_fwht = false) {
    static_assert(ValueDim % 32 == 0, "value_dim must fill HVX vectors");
    (void)accurate_silu;  // both forms are x / (1 + exp(-x)) here
    (void)w8a8_skip_ddr; (void)w8a8_fwht;
    constexpr int vectors = ValueDim / 32;
#if defined(FTT_HEXAGON_HMX)
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (handoff && stride == heads * ValueDim
        && hmx_w8a8::gdn_norm_gate_w8a8_handoff_impl<ValueDim>(
            rows, z, weight, tokens, heads, epsilon, sigmoid_gate, w8a8_skip_ddr, w8a8_fwht)) {
        return;
    }
#endif
    if (handoff && tokens % 2 == 0 && (heads * ValueDim) % 32 == 0) {  // the out projection may take the rows packed
        uint32_t offset = 0;
        unsigned char *vtcm = act_handoff_region(tokens, heads * ValueDim, offset);
        if (vtcm) {
            gdn_norm_gate_pairs<ValueDim>(rows, z, weight, stride, tokens, heads, epsilon, vtcm, offset, sigmoid_gate);
            act_handoff_publish(rows, tokens, heads * ValueDim, offset, stride);
            return;
        }
    }
#else
    (void)handoff;
#endif
    // Rows in groups of R: per row the operations of the single-row form, the
    // R chains independent (interleaved by the compiler).
    constexpr int R = 4;
    parallel_for(tokens * heads, [&](int64_t begin, int64_t end) {
        // The x and z pieces of a token (heads x ValueDim floats) into L2 two tokens ahead.
        const uint64_t piece = uint64_t(heads * ValueDim * 4);
        auto fetch = [&](int64_t t) {
            if (t >= tokens || piece > 0xffff) return;
            Q6_l2fetch_AP(rows + t * stride, (piece << 32) | (piece << 16) | 1u);
            Q6_l2fetch_AP(const_cast<float *>(z + t * stride), (piece << 32) | (piece << 16) | 1u);
        };
        int64_t fetched = begin / heads;
        fetch(fetched);
        fetch(++fetched);
        for (int64_t i0 = begin; i0 < end; i0 += R) {
            while (fetched < i0 / heads + 2) fetch(++fetched);
            const int count = end - i0 < R ? int(end - i0) : R;
            float *x[R];
            const float *g[R];
            for (int r = 0; r < R; ++r) {
                const int64_t i = i0 + (r < count ? r : 0), t = i / heads, h = i % heads;
                x[r] = rows + t * stride + h * ValueDim;
                g[r] = z + t * stride + h * ValueDim;
            }
            HVX_Vector value[R][vectors], squares[R];
            for (int r = 0; r < R; ++r) {
                squares[r] = Q6_V_vzero();
                for (int k = 0; k < vectors; ++k) {
                    value[r][k] = *reinterpret_cast<const HVX_UVector *>(x[r] + 32 * k);
                    squares[r] = Q6_Vsf_vadd_VsfVsf(squares[r], Q6_Vsf_vmpy_VsfVsf(value[r][k], value[r][k]));
                }
            }
            float sums[R];
            for (int r = 0; r < R; ++r) sums[r] = hvx_sum_sf(squares[r]);
            HVX_Vector inverse_rms[R];
            for (int r = 0; r < R; ++r) inverse_rms[r] = hvx_splat_sf(ftt::rsqrt(sums[r] / float(ValueDim) + epsilon));
            HVX_Vector gate[R * vectors];
            for (int r = 0; r < R; ++r)
                for (int k = 0; k < vectors; ++k) gate[r * vectors + k] = *reinterpret_cast<const HVX_UVector *>(g[r] + 32 * k);
            if (sigmoid_gate) hvx_sigmoid_n(gate);
            else hvx_silu_n(gate);
            for (int r = 0; r < count; ++r)
                for (int k = 0; k < vectors; ++k) {
                    const HVX_Vector w = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
                    *reinterpret_cast<HVX_UVector *>(x[r] + 32 * k) = Q6_Vsf_vmpy_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(value[r][k], inverse_rms[r]), w), gate[r * vectors + k]);
                }
        }
    });
}

// Exact FP32 HVX dot product for unquantized (F32) GDN gate weights (in_proj_a / in_proj_b).
template <class W, class X>
inline float gdn_f32_dot(const W *w_row, const X *x, int64_t K) {
    if constexpr (std::is_same_v<std::remove_cv_t<W>, float> && std::is_same_v<std::remove_cv_t<X>, float>) {
        if ((K & 31) == 0) {
            HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
            int64_t k = 0;
            for (; k + 64 <= K; k += 64) {
                const HVX_Vector w0 = *reinterpret_cast<const HVX_UVector *>(w_row + k);
                const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(x + k);
                const HVX_Vector w1 = *reinterpret_cast<const HVX_UVector *>(w_row + k + 32);
                const HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(x + k + 32);
                acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(w0, x0));
                acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfVsf(w1, x1));
            }
            if (k < K) {
                const HVX_Vector w0 = *reinterpret_cast<const HVX_UVector *>(w_row + k);
                const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(x + k);
                acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfVsf(w0, x0));
            }
            return hvx_sum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1)));
        }
    }
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) acc += ::ftt::to_float(w_row[k]) * ::ftt::to_float(x[k]);
    return acc;
}

// Exact FP32 HVX batched gate projection for prefill chunks (T x K activations against H_v x K FP32 b/a weights):
// parallelizes over 4-token blocks and tiles K in 512-float L1D-hot slices across all heads so x is read ONCE
// from DDR (2 MB instead of 64 MB for 32 heads) while wb/wa stay shared in L2 across all threads.
inline void gdn_transpose32_sf(HVX_Vector *r) {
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

template <int64_t K, int64_t T, class RowAt, class W>
inline bool gdn_f32_gate_rows_pair(RowAt x_at, const W *wb, const W *wa, int64_t heads, float *out_b, float *out_a) {
    using X = std::remove_cv_t<std::remove_pointer_t<decltype(x_at(0))>>;
    if constexpr (!std::is_same_v<std::remove_cv_t<W>, float> || !std::is_same_v<X, float> || (K & 31) != 0) {
        return false;
    } else {
#if defined(FTT_HEXAGON_HMX)
        if (T >= 64 && (T % 32) == 0 && heads > 0 && heads <= 32) {
            const int64_t row_tiles = T / 32;
            const int64_t k_tiles = K / 32;
            const uint32_t cfg_off = 0u;
            const uint32_t act_off = 2048u;
            const uint32_t act_bytes = uint32_t(row_tiles * k_tiles) * hmx_tile_bytes;
            const uint32_t wt_bytes = uint32_t(k_tiles) * hmx_tile_bytes;
            const uint32_t wt_b_off = act_off + act_bytes;
            const uint32_t wt_a_off = wt_b_off + wt_bytes;
            const uint32_t out_off = wt_a_off + wt_bytes;
            const uint32_t out_bytes = uint32_t(2 * row_tiles) * hmx_tile_bytes;
            const uint32_t stg_row_bytes = uint32_t(K * sizeof(float));
            const uint32_t stg_off = (out_off + out_bytes + 2047u) & ~2047u;
            const uint32_t stg_bytes = uint32_t(pool_parts) * 2u * 2u * stg_row_bytes; // 2 ping-pong x 2 rows/worker = 256 KB
            if (out_off + out_bytes <= hmx_vtcm_bytes) {
                unsigned char *const vtcm = hmx_acquire();
                if (vtcm) {
                    const bool contig_x = (x_at(T - 1) == x_at(0) + (T - 1) * K);
                    const bool can_udma_x = contig_x && (2u * stg_row_bytes <= 0xffffu) && (stg_off + stg_bytes <= hmx_vtcm_bytes);
                    bool use_bypass_x = false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    if (can_udma_x) {
                        const uint64_t x_tot = uint64_t(T) * uint64_t(K) * sizeof(float);
                        if (hmx_w8a8::ddr_bypass_is_clean(x_at(0), x_tot) || hmx_w8a8::ddr_bypass_not_l2_dirty(x_at(0), x_tot))
                            use_bypass_x = true;
                    } else {
                        hmx_w8a8::ddr_bypass_ensure_hvx_readable(x_at(0), uint64_t(T) * uint64_t(K) * sizeof(float));
                    }
#endif
                    alignas(128) float row_scale[T];
                    alignas(128) float inv_row_scale[T];
                    alignas(128) float wb_scale[32];
                    alignas(128) float inv_wb_scale[32];
                    alignas(128) float wa_scale[32];
                    alignas(128) float inv_wa_scale[32];
                    auto hmax_sf = [](HVX_Vector v) -> float {
                        for (int bytes = 64; bytes >= 4; bytes >>= 1)
                            v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, bytes));
                        const int32_t bits = Q6_R_vextract_VR(v, 0);
                        float out;
                        memcpy(&out, &bits, 4);
                        return out;
                    };
                    // 1. Single-pass UDMA-streamed row max + FP16 HMX tile pack (eliminates 2nd DDR read & 8KB L1 thrashing)
                    if (can_udma_x) {
                        const float *const x_base = x_at(0);
                        auto pack_x_fn = [&](unsigned part, unsigned parts) {
                            const int64_t rt0 = row_tiles * part / parts, rt1 = row_tiles * (part + 1) / parts;
                            if (rt0 >= rt1) return;
                            const int64_t np0 = rt0 * 16, np1 = rt1 * 16;
                            const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
                            udma_ring &ring = g_udma_rings[part];
                            float *const stg[2] = {
                                reinterpret_cast<float *>(vtcm + stg_off + (part * 2u + 0u) * 2u * stg_row_bytes),
                                reinterpret_cast<float *>(vtcm + stg_off + (part * 2u + 1u) * 2u * stg_row_bytes),
                            };
                            udma_descriptor *pend[2] = {nullptr, nullptr};
                            auto push_pair = [&](int64_t gp, unsigned b) {
                                const float *src = x_base + (gp * 2) * K;
                                pend[b] = use_bypass_x
                                    ? udma_push(ring, src, stg[b], 2u * stg_row_bytes)
                                    : udma_push_l2(ring, src, stg[b], 2u * stg_row_bytes);
                            };
                            push_pair(np0, 0u);
                            unsigned b = 0u;
                            for (int64_t gp = np0; gp < np1; ++gp, b ^= 1u) {
                                if (gp + 1 < np1) push_pair(gp + 1, b ^ 1u);
                                udma_wait(pend[b]);
                                const HVX_Vector *__restrict vr0 = reinterpret_cast<const HVX_Vector *>(stg[b]);
                                const HVX_Vector *__restrict vr1 = vr0 + k_tiles;
                                HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero();
                                for (int64_t kt = 0; kt < k_tiles; ++kt) {
                                    mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(vr0[kt], abs_mask));
                                    mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(vr1[kt], abs_mask));
                                }
                                const float f0 = hmax_sf(mx0), f1 = hmax_sf(mx1);
                                const float inv0 = (f0 > 1e-6f) ? (16.0f / f0) : 1.0f;
                                const float inv1 = (f1 > 1e-6f) ? (16.0f / f1) : 1.0f;
                                const int64_t r0 = gp * 2;
                                row_scale[r0] = (f0 > 1e-6f) ? (f0 * (1.0f / 16.0f)) : 1.0f;
                                row_scale[r0 + 1] = (f1 > 1e-6f) ? (f1 * (1.0f / 16.0f)) : 1.0f;
                                const HVX_Vector vi0 = hvx_f32(inv0), vi1 = hvx_f32(inv1);
                                const int64_t rt = gp >> 4;
                                const int p = int(gp & 15);
                                unsigned char *const rt_base = vtcm + act_off + rt * k_tiles * hmx_tile_bytes + p * 128;
                                for (int64_t kt = 0; kt < k_tiles; ++kt) {
                                    const HVX_Vector a = Q6_Vsf_vmpy_VsfVsf(vr0[kt], vi0);
                                    const HVX_Vector bv = Q6_Vsf_vmpy_VsfVsf(vr1[kt], vi1);
                                    *reinterpret_cast<HVX_Vector *>(rt_base + kt * hmx_tile_bytes) = Q6_Vhf_vcvt_VsfVsf(a, bv);
                                }
                            }
                        };
                        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pack_x_fn) *>(o))(p, ps); }, &pack_x_fn);
                    } else {
                        parallel_for(row_tiles, [&](int64_t rt0, int64_t rt1) {
                            const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
                            for (int64_t rt = rt0; rt < rt1; ++rt) {
                                for (int64_t r = rt * 32; r < rt * 32 + 32; ++r) {
                                    const float *const xr = x_at(r);
                                    HVX_Vector vmax = Q6_V_vzero();
                                    for (int64_t kt = 0; kt < k_tiles; ++kt) {
                                        const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(xr + kt * 32);
                                        vmax = Q6_Vsf_vmax_VsfVsf(vmax, Q6_V_vand_VV(v, abs_mask));
                                    }
                                    const float mx = hmax_sf(vmax);
                                    const float inv = (mx > 1e-6f) ? (16.0f / mx) : 1.0f;
                                    inv_row_scale[r] = inv;
                                    row_scale[r] = (mx > 1e-6f) ? (mx * (1.0f / 16.0f)) : 1.0f;
                                }
                                for (int64_t kt = 0; kt < k_tiles; ++kt) {
                                    HVX_Vector *const dst = reinterpret_cast<HVX_Vector *>(
                                        vtcm + act_off + (rt * k_tiles + kt) * hmx_tile_bytes);
                                    for (int p = 0; p < 16; ++p) {
                                        const int64_t r0 = rt * 32 + 2 * p, r1 = r0 + 1;
                                        const HVX_Vector a = Q6_Vsf_vmpy_VsfVsf(
                                            *reinterpret_cast<const HVX_UVector *>(x_at(r0) + kt * 32), hvx_f32(inv_row_scale[r0]));
                                        const HVX_Vector b = Q6_Vsf_vmpy_VsfVsf(
                                            *reinterpret_cast<const HVX_UVector *>(x_at(r1) + kt * 32), hvx_f32(inv_row_scale[r1]));
                                        dst[p] = Q6_Vhf_vcvt_VsfVsf(a, b);
                                    }
                                }
                            }
                        });
                    }
                    // 2. Compute per-head scales for wb & wa, then transpose-pack into FP16 HMX weight tiles.
                    parallel_for(32, [&](int64_t h0, int64_t h1) {
                        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
                        for (int64_t h = h0; h < h1; ++h) {
                            if (h < heads) {
                                HVX_Vector mxb = Q6_V_vzero(), mxa = Q6_V_vzero();
                                for (int64_t kt = 0; kt < k_tiles; ++kt) {
                                    mxb = Q6_Vsf_vmax_VsfVsf(mxb, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(wb + h * K + kt * 32), abs_mask));
                                    mxa = Q6_Vsf_vmax_VsfVsf(mxa, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(wa + h * K + kt * 32), abs_mask));
                                }
                                const float fb = hmax_sf(mxb), fa = hmax_sf(mxa);
                                inv_wb_scale[h] = (fb > 1e-6f) ? (16.0f / fb) : 1.0f;
                                wb_scale[h] = (fb > 1e-6f) ? (fb * (1.0f / 16.0f)) : 1.0f;
                                inv_wa_scale[h] = (fa > 1e-6f) ? (16.0f / fa) : 1.0f;
                                wa_scale[h] = (fa > 1e-6f) ? (fa * (1.0f / 16.0f)) : 1.0f;
                            } else {
                                inv_wb_scale[h] = 0.0f; wb_scale[h] = 0.0f;
                                inv_wa_scale[h] = 0.0f; wa_scale[h] = 0.0f;
                            }
                        }
                    });
                    parallel_for(k_tiles, [&](int64_t kt0, int64_t kt1) {
                        for (int64_t kt = kt0; kt < kt1; ++kt) {
                            HVX_Vector rb[32], ra[32];
                            for (int64_t h = 0; h < 32; ++h) {
                                if (h < heads) {
                                    rb[h] = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(wb + h * K + kt * 32), hvx_f32(inv_wb_scale[h]));
                                    ra[h] = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(wa + h * K + kt * 32), hvx_f32(inv_wa_scale[h]));
                                } else {
                                    rb[h] = Q6_V_vzero();
                                    ra[h] = Q6_V_vzero();
                                }
                            }
                            gdn_transpose32_sf(rb);
                            gdn_transpose32_sf(ra);
                            HVX_Vector *const db = reinterpret_cast<HVX_Vector *>(vtcm + wt_b_off + kt * hmx_tile_bytes);
                            HVX_Vector *const da = reinterpret_cast<HVX_Vector *>(vtcm + wt_a_off + kt * hmx_tile_bytes);
                            for (int p = 0; p < 16; ++p) {
                                db[p] = Q6_Vhf_vcvt_VsfVsf(rb[2 * p], rb[2 * p + 1]);
                                da[p] = Q6_Vhf_vcvt_VsfVsf(ra[2 * p], ra[2 * p + 1]);
                            }
                        }
                    });
                    // 3. HMX FP16 matmul: [T, K] x [K, 32] for both wb and wa (~25 us total).
                    if (!hmx_lock()) __builtin_trap();
                    hexkl_micro_hmx_setup_acc_read_f16(vtcm, cfg_off);
                    for (int64_t rt = 0; rt < row_tiles; ++rt) {
                        const unsigned char *const act_rt = vtcm + act_off + rt * k_tiles * hmx_tile_bytes;
                        hexkl_micro_hmx_acc_clear_f16();
                        for (int64_t kt = 0; kt < k_tiles; kt += hmx_deep_tiles) {
                            const unsigned cnt = unsigned(k_tiles - kt < hmx_deep_tiles ? k_tiles - kt : hmx_deep_tiles);
                            hmx_deep_mm(act_rt + kt * hmx_tile_bytes, vtcm + wt_b_off + kt * hmx_tile_bytes, cnt);
                        }
                        if (hexkl_micro_hmx_acc_read_f16(vtcm, cfg_off, out_off + uint32_t(rt) * hmx_tile_bytes))
                            __builtin_trap();

                        hexkl_micro_hmx_acc_clear_f16();
                        for (int64_t kt = 0; kt < k_tiles; kt += hmx_deep_tiles) {
                            const unsigned cnt = unsigned(k_tiles - kt < hmx_deep_tiles ? k_tiles - kt : hmx_deep_tiles);
                            hmx_deep_mm(act_rt + kt * hmx_tile_bytes, vtcm + wt_a_off + kt * hmx_tile_bytes, cnt);
                        }
                        if (hexkl_micro_hmx_acc_read_f16(vtcm, cfg_off, out_off + uint32_t(row_tiles + rt) * hmx_tile_bytes))
                            __builtin_trap();
                    }
                    hmx_unlock();
                    // 4. Unpack FP16 output tiles, restore row & head scales, store to out_b / out_a.
                    parallel_for(row_tiles, [&](int64_t rt0, int64_t rt1) {
                        const HVX_Vector vswb = *reinterpret_cast<const HVX_Vector *>(wb_scale);
                        const HVX_Vector vswa = *reinterpret_cast<const HVX_Vector *>(wa_scale);
                        for (int64_t rt = rt0; rt < rt1; ++rt) {
                            const HVX_Vector *const tb = reinterpret_cast<const HVX_Vector *>(vtcm + out_off + rt * hmx_tile_bytes);
                            const HVX_Vector *const ta = reinterpret_cast<const HVX_Vector *>(vtcm + out_off + (row_tiles + rt) * hmx_tile_bytes);
                            for (int p = 0; p < 16; ++p) {
                                const int64_t r0 = rt * 32 + 2 * p, r1 = r0 + 1;
                                const HVX_VectorPair pb = Q6_Wsf_vcvt_Vhf(tb[p]);
                                const HVX_VectorPair pa = Q6_Wsf_vcvt_Vhf(ta[p]);
                                const HVX_Vector s0b = Q6_Vsf_vmpy_VsfVsf(hvx_f32(row_scale[r0]), vswb);
                                const HVX_Vector s1b = Q6_Vsf_vmpy_VsfVsf(hvx_f32(row_scale[r1]), vswb);
                                const HVX_Vector s0a = Q6_Vsf_vmpy_VsfVsf(hvx_f32(row_scale[r0]), vswa);
                                const HVX_Vector s1a = Q6_Vsf_vmpy_VsfVsf(hvx_f32(row_scale[r1]), vswa);
                                const HVX_Vector ob0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pb), s0b);
                                const HVX_Vector ob1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pb), s1b);
                                const HVX_Vector oa0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(pa), s0a);
                                const HVX_Vector oa1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(pa), s1a);
                                if (heads == 32) {
                                    *reinterpret_cast<HVX_UVector *>(out_b + r0 * 32) = ob0;
                                    *reinterpret_cast<HVX_UVector *>(out_b + r1 * 32) = ob1;
                                    *reinterpret_cast<HVX_UVector *>(out_a + r0 * 32) = oa0;
                                    *reinterpret_cast<HVX_UVector *>(out_a + r1 * 32) = oa1;
                                } else {
                                    alignas(128) float tmp[32];
                                    *reinterpret_cast<HVX_Vector *>(tmp) = ob0; memcpy(out_b + r0 * heads, tmp, size_t(heads) * 4);
                                    *reinterpret_cast<HVX_Vector *>(tmp) = ob1; memcpy(out_b + r1 * heads, tmp, size_t(heads) * 4);
                                    *reinterpret_cast<HVX_Vector *>(tmp) = oa0; memcpy(out_a + r0 * heads, tmp, size_t(heads) * 4);
                                    *reinterpret_cast<HVX_Vector *>(tmp) = oa1; memcpy(out_a + r1 * heads, tmp, size_t(heads) * 4);
                                }
                            }
                        }
                    });
                    hmx_release();
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    hmx_w8a8::ddr_bypass_drop_overlap(out_b, uint64_t(T) * uint64_t(heads) * sizeof(float));
                    hmx_w8a8::ddr_bypass_drop_overlap(out_a, uint64_t(T) * uint64_t(heads) * sizeof(float));
#endif
                    return true;
                }
            }
        }
#endif
        const int64_t n_tb = (T + 3) / 4;
        parallel_for(n_tb, [&](int64_t tb0, int64_t tb1) {
            constexpr int64_t k_tile = 512;
            for (int64_t tb = tb0; tb < tb1; ++tb) {
                const int64_t t0 = tb * 4;
                const int cnt = int(T - t0 < 4 ? T - t0 : 4);
                const float *x0 = x_at(t0);
                const float *x1 = cnt > 1 ? x_at(t0 + 1) : x0;
                const float *x2 = cnt > 2 ? x_at(t0 + 2) : x0;
                const float *x3 = cnt > 3 ? x_at(t0 + 3) : x0;
                for (int c = 0; c < cnt; ++c) {
                    float *ob = out_b + (t0 + c) * heads;
                    float *oa = out_a + (t0 + c) * heads;
                    for (int64_t h = 0; h < heads; ++h) {
                        ob[h] = 0.0f;
                        oa[h] = 0.0f;
                    }
                }
                for (int64_t kb = 0; kb < K; kb += k_tile) {
                    const int64_t ke = (kb + k_tile < K) ? (kb + k_tile) : K;
                    const uint64_t slice_bytes = uint64_t(ke - kb) * 4ull;
                    if (slice_bytes <= 0xffffull) {
                        const uint64_t fcfg = (slice_bytes << 32) | (slice_bytes << 16) | 1ull;
                        Q6_l2fetch_AP(const_cast<float *>(x0 + kb), fcfg);
                        if (cnt > 1) Q6_l2fetch_AP(const_cast<float *>(x1 + kb), fcfg);
                        if (cnt > 2) Q6_l2fetch_AP(const_cast<float *>(x2 + kb), fcfg);
                        if (cnt > 3) Q6_l2fetch_AP(const_cast<float *>(x3 + kb), fcfg);
                    }
                    for (int64_t h = 0; h < heads; ++h) {
                        if (h + 1 < heads && slice_bytes <= 0xffffull) {
                            const uint64_t fcfg = (slice_bytes << 32) | (slice_bytes << 16) | 1ull;
                            Q6_l2fetch_AP(const_cast<float *>(wb + (h + 1) * K + kb), fcfg);
                            Q6_l2fetch_AP(const_cast<float *>(wa + (h + 1) * K + kb), fcfg);
                        }
                        const float *const wr_b = wb + h * K;
                        const float *const wr_a = wa + h * K;
                        HVX_Vector ab0 = Q6_V_vzero(), ab1 = Q6_V_vzero(), ab2 = Q6_V_vzero(), ab3 = Q6_V_vzero();
                        HVX_Vector aa0 = Q6_V_vzero(), aa1 = Q6_V_vzero(), aa2 = Q6_V_vzero(), aa3 = Q6_V_vzero();
                        for (int64_t k = kb; k < ke; k += 32) {
                            const HVX_Vector wvb = *reinterpret_cast<const HVX_UVector *>(wr_b + k);
                            const HVX_Vector wva = *reinterpret_cast<const HVX_UVector *>(wr_a + k);
                            const HVX_Vector vx0 = *reinterpret_cast<const HVX_UVector *>(x0 + k);
                            const HVX_Vector vx1 = *reinterpret_cast<const HVX_UVector *>(x1 + k);
                            const HVX_Vector vx2 = *reinterpret_cast<const HVX_UVector *>(x2 + k);
                            const HVX_Vector vx3 = *reinterpret_cast<const HVX_UVector *>(x3 + k);
                            ab0 = Q6_Vqf32_vadd_Vqf32Vqf32(ab0, Q6_Vqf32_vmpy_VsfVsf(wvb, vx0));
                            ab1 = Q6_Vqf32_vadd_Vqf32Vqf32(ab1, Q6_Vqf32_vmpy_VsfVsf(wvb, vx1));
                            ab2 = Q6_Vqf32_vadd_Vqf32Vqf32(ab2, Q6_Vqf32_vmpy_VsfVsf(wvb, vx2));
                            ab3 = Q6_Vqf32_vadd_Vqf32Vqf32(ab3, Q6_Vqf32_vmpy_VsfVsf(wvb, vx3));
                            aa0 = Q6_Vqf32_vadd_Vqf32Vqf32(aa0, Q6_Vqf32_vmpy_VsfVsf(wva, vx0));
                            aa1 = Q6_Vqf32_vadd_Vqf32Vqf32(aa1, Q6_Vqf32_vmpy_VsfVsf(wva, vx1));
                            aa2 = Q6_Vqf32_vadd_Vqf32Vqf32(aa2, Q6_Vqf32_vmpy_VsfVsf(wva, vx2));
                            aa3 = Q6_Vqf32_vadd_Vqf32Vqf32(aa3, Q6_Vqf32_vmpy_VsfVsf(wva, vx3));
                        }
                        const float rb[4] = {
                            hvx_sum_sf(Q6_Vsf_equals_Vqf32(ab0)), hvx_sum_sf(Q6_Vsf_equals_Vqf32(ab1)),
                            hvx_sum_sf(Q6_Vsf_equals_Vqf32(ab2)), hvx_sum_sf(Q6_Vsf_equals_Vqf32(ab3)),
                        };
                        const float ra[4] = {
                            hvx_sum_sf(Q6_Vsf_equals_Vqf32(aa0)), hvx_sum_sf(Q6_Vsf_equals_Vqf32(aa1)),
                            hvx_sum_sf(Q6_Vsf_equals_Vqf32(aa2)), hvx_sum_sf(Q6_Vsf_equals_Vqf32(aa3)),
                        };
                        for (int c = 0; c < cnt; ++c) {
                            out_b[(t0 + c) * heads + h] += rb[c];
                            out_a[(t0 + c) * heads + h] += ra[c];
                        }
                    }
                }
            }
        });
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
