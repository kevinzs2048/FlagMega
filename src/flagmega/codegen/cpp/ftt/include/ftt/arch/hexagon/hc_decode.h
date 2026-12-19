// The hyper-connection block of a decode step (1 or 2 tokens, 4 streams x 2048 each) as one job on the pool.
//
// As separate operators the block is a dozen fork-joins over a few KB each, with the DMA idle between its two
// matrices. Here every part streams its share of both matrices from the first instruction on, and works through
//   1. (streams + gate * block) -> RMS norm * weight * tile, its int16 codes, its share of the block-inject product
//   2. down projection (256 rows) * 1/4 -> SiLU -> int16 codes
//   3. up projection (8192 rows) -> sigmoid * normed, summed over the streams, * 1/4
// with a spin barrier after 1 and 2. Two tokens share one pass over the matrices. Every value is computed by the operators' own arithmetic in their order
// (hc_fusion.h, q8_0_hvx.h), so the results are theirs bit for bit.
#pragma once
#include <ftt/arch/hexagon/hc_fusion.h>

namespace ftt::hexagon {
#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && !defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
constexpr int64_t hcd_tokens = 2;  // at most
constexpr int64_t hcd_streams = 4, hcd_width = 2048, hcd_full = hcd_streams * hcd_width, hcd_rank = 256;
constexpr unsigned hcd_chunk = 16 * q8_0_pair_bytes;                           // 16 tile pairs
constexpr unsigned hcd_down_chunks = unsigned(hcd_full / 64 / 16);             // one panel of the down matrix
constexpr unsigned hcd_up_chunks = unsigned(hcd_width / pool_parts / 128) * 4; // 4 panels each, of every stream
constexpr unsigned hcd_small_bytes = 4096;                                    // the norm's scale, bias, tile: half a stream
constexpr unsigned hcd_inject_floats = unsigned(hcd_full / pool_parts);       // of each of the 4 block-inject rows
constexpr unsigned hcd_inject_bytes = unsigned(hcd_streams) * hcd_inject_floats * 4;
constexpr unsigned hcd_part_bytes = (hcd_down_chunks + hcd_up_chunks) * hcd_chunk + 3 * hcd_small_bytes + hcd_inject_bytes;
constexpr unsigned hcd_vtcm_at = q8_0_vtcm_bytes + pool_parts * ahead_slot_bytes;  // above the slots and the weight stash
static_assert(hcd_vtcm_at + pool_parts * hcd_part_bytes <= 8u * 1024 * 1024, "VTCM of one lease");

struct hc_decode_args {
    const float *streams;  // [tokens][4][2048]
    const float *block;    // optional: normalize after = streams + gates[s] * block instead
    const float *gates;
    float *after;
    const float *scale, *bias, *tile;
    float eps;
    const unsigned char *inject, *down, *up;
    float *mixed;          // [tokens][2048]
    int64_t tokens;
};
struct hc_decode_state {
    hc_decode_args a;
    unsigned char *vtcm;
    const float *inject;  // hcd_inject_rows
    unsigned arrived[2];
    float gates[hcd_tokens * hcd_streams];  // 2 * sigmoid(inject product / 4), the next residual's
    alignas(128) float normed[hcd_tokens][hcd_full];
    alignas(128) int16_t codes[hcd_tokens][hcd_full];
    alignas(128) float scales[hcd_tokens][hcd_full / 32];
    alignas(128) int16_t mid_codes[hcd_tokens][hcd_rank];
    alignas(128) float mid_scales[hcd_tokens][hcd_rank / 32];
    alignas(128) float partials[pool_parts][hcd_tokens][4];
    alignas(64) udma_descriptor descriptors[pool_parts][4 + hcd_down_chunks + hcd_up_chunks];
};
static_assert(std::is_trivially_default_constructible_v<hc_decode_state>, "the DSP loader runs no global initializers");
inline hc_decode_state g_hcd;

inline void hcd_barrier(unsigned &arrived, unsigned parts) {
    __atomic_fetch_add(&arrived, 1u, __ATOMIC_ACQ_REL);
    while (__atomic_load_n(&arrived, __ATOMIC_ACQUIRE) < parts) __asm__ __volatile__("pause(#4)" ::: "memory");
}

// The phases stay functions of their own: merged, they exceed the vector registers, and a spilled qf32 value loses bits.
// Sum of squares of a stream (+ g * block), with the accumulators of the row-statistics kernels.
template <bool Add>
__attribute__((noinline)) inline float hcd_square_sum(const float *sp, const float *bp, float g) {
    const HVX_Vector gate = hvx_f32(g);
    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
#pragma clang loop unroll(disable)
    for (int64_t v = 0; v < hcd_width / 32; v += 2) {
        HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(sp + 32 * (v + 0));
        HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(sp + 32 * (v + 1));
        if constexpr (Add) {
            x0 = Q6_Vsf_vadd_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(gate, *reinterpret_cast<const HVX_UVector *>(bp + 32 * (v + 0))));
            x1 = Q6_Vsf_vadd_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(gate, *reinterpret_cast<const HVX_UVector *>(bp + 32 * (v + 1))));
        }
        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(x0, x0));
        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(x1, x1));
    }
    return hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
}

// Phase 1 of one part: half a stream (the row statistics need the whole one).
__attribute__((noinline)) inline void hcd_norm(const hc_decode_args &a, int64_t token, unsigned part, const udma_descriptor *d, const unsigned char *small) {
    const int64_t s = part / 2, half = part % 2, nv = hcd_width / 32;
    const float *const sp = a.streams + token * hcd_full + s * hcd_width;
    const float *const bp = a.block ? a.block + token * hcd_width : nullptr;
    float *const ap = a.block ? a.after + token * hcd_full + s * hcd_width : nullptr;
    const float g = a.block ? a.gates[token * hcd_streams + s] : 0.0f;
    const HVX_Vector gate = hvx_f32(g);
    const int64_t v0 = half * (nv / 2), v1 = v0 + nv / 2;
    const float sq = a.block ? hcd_square_sum<true>(sp, bp, g) : hcd_square_sum<false>(sp, nullptr, 0.0f);
    float var = sq * (1.0f / static_cast<float>(hcd_width));
    if (var < 0.0f) var = 0.0f;
    const HVX_Vector vinv = hvx_f32(1.0f / sqrtf(var + a.eps));
    for (int i = 0; i < 3; ++i) udma_wait(&d[i]);
    const HVX_Vector *const wp = reinterpret_cast<const HVX_Vector *>(small) - v0;
    const HVX_Vector *const bp2 = reinterpret_cast<const HVX_Vector *>(small + hcd_small_bytes) - v0;
    const HVX_Vector *const tp = reinterpret_cast<const HVX_Vector *>(small + 2 * hcd_small_bytes) - v0;
    float *const op = g_hcd.normed[token] + s * hcd_width;
#pragma clang loop unroll(disable)
    for (int64_t v = v0; v < v1; ++v) {
        const int64_t off = 32 * v;
        HVX_Vector xv = *reinterpret_cast<const HVX_UVector *>(sp + off);
        if (a.block) {
            xv = Q6_Vsf_vadd_VsfVsf(xv, Q6_Vsf_vmpy_VsfVsf(gate, *reinterpret_cast<const HVX_UVector *>(bp + off)));
            *reinterpret_cast<HVX_UVector *>(ap + off) = xv;
        }
        const HVX_Vector wv = wp[v], bv = bp2[v], tv = tp[v];
        const HVX_Vector yn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(xv, vinv)), wv), bv));
        *reinterpret_cast<HVX_Vector *>(op + off) = Q6_Vsf_vmpy_VsfVsf(yn, tv);
    }
}

// The block-inject rows as FP32 (what q8_0_rows_small computes from them in every product), by part, then row: made
// once per matrix. A program reserves the memory of its matrices before it maps its weights: an allocation beside
// mapped weights stays there, and splits the address space that later mappings need.
constexpr size_t hcd_inject_matrix_bytes = size_t(hcd_streams * hcd_full) * 4;
struct hcd_inject_memory {  // of one program
    unsigned char *at;
    unsigned left;
    bool reserved;
};
inline hcd_inject_memory *g_hcd_memory = nullptr;  // the running program's
inline void hcd_inject_reserve(hcd_inject_memory &memory, unsigned matrices) {
    g_hcd_memory = &memory;
    if (memory.reserved) return;
    memory.reserved = true;
    memory.at = static_cast<unsigned char *>(memalign(128, matrices * hcd_inject_matrix_bytes));
    memory.left = memory.at ? matrices : 0;
}
inline float *hcd_inject_take() {
    if (!g_hcd_memory || !g_hcd_memory->left) return nullptr;
    --g_hcd_memory->left;
    g_hcd_memory->at += hcd_inject_matrix_bytes;
    return reinterpret_cast<float *>(g_hcd_memory->at - hcd_inject_matrix_bytes);
}
struct hcd_inject_entry {
    uintptr_t rel;
    unsigned int tag;
    float *rows;
};
inline hcd_inject_entry g_hcd_inject[panel_hint_count];
inline const float *hcd_inject_rows(const unsigned char *matrix) {
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(matrix, rel, tag);
    const unsigned home = panel_hint_slot(rel, tag);
    for (unsigned i = 0; i < panel_hint_count; ++i) {
        hcd_inject_entry &e = g_hcd_inject[(home + i) % panel_hint_count];
        if (e.rows && e.rel == rel && e.tag == tag) return e.rows;
        if (e.rows) continue;
        constexpr size_t bytes = hcd_inject_matrix_bytes;
        float *const rows = hcd_inject_take();
        if (!rows) return nullptr;
        for (int64_t r = 0; r < hcd_streams; ++r)
            for (int64_t c = 0; c < hcd_full; ++c) {
                const unsigned char *const block = matrix + r * q8_0_row_bytes(hcd_full) + c / 32 * 34;
                _Float16 d;
                memcpy(&d, block, 2);
                const int64_t part = c / hcd_inject_floats;
                rows[(part * hcd_streams + r) * hcd_inject_floats + c % hcd_inject_floats] =
                    static_cast<float>(static_cast<signed char>(block[2 + c % 32])) * static_cast<float>(d);
            }
        qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(rows), bytes, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        e = {rel, tag, rows};
        return rows;
    }
    return nullptr;
}

// The part's columns of the 4-row block-inject product (q8_0_rows_small's chunk).
__attribute__((noinline)) inline void hcd_inject(const float *rows, int64_t token, unsigned part) {
    const HVX_Vector *const x = reinterpret_cast<const HVX_Vector *>(g_hcd.normed[token] + part * hcd_inject_floats);
    const HVX_Vector *const w = reinterpret_cast<const HVX_Vector *>(rows);
    constexpr int64_t nv = hcd_inject_floats / 32;
    HVX_Vector acc[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
#pragma clang loop unroll(disable)
    for (int64_t v = 0; v < nv; v += 4)
        for (int64_t r = 0; r < 4; ++r) {
            const HVX_Vector *const wr = w + r * nv + v;
            HVX_Vector sum = Q6_Vqf32_vmpy_VsfVsf(x[v], wr[0]);
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(x[v + 1], wr[1]));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(x[v + 2], wr[2]));
            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(x[v + 3], wr[3]));
            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_equals_Vqf32(sum));
        }
    for (int64_t r = 0; r < 4; ++r) g_hcd.partials[part][token][r] = hmx_hsum_sf(acc[r]);
}

// One chunk of the part's panel of the down matrix.
__attribute__((noinline)) inline HVX_Vector hcd_down_chunk(const q8_0_matvec_job &job, const unsigned char *tiles, int64_t pair, HVX_Vector acc) {
    for (unsigned p = 0; p < 16; ++p) acc = q8_0_pair<true>(job, tiles + p * q8_0_pair_bytes, pair + p, acc);
    return acc;
}
// Phase 2: the part's panel of the down matrix (its chunks in `down`), and its block of the activation after it.
__attribute__((noinline)) inline void hcd_down(hc_decode_state &g, unsigned part, const udma_descriptor *dd, const unsigned char *down) {
    HVX_Vector acc[hcd_tokens];
    for (int64_t t = 0; t < g.a.tokens; ++t) acc[t] = Q6_V_vzero();
    for (unsigned u = 0; u < hcd_down_chunks; ++u) {
        udma_wait(&dd[u]);
        for (int64_t t = 0; t < g.a.tokens; ++t) {
            const q8_0_matvec_job job{g.a.down, pool_parts, hcd_full, reinterpret_cast<const uint32_t *>(g.codes[t]), g.scales[t], nullptr, nullptr};
            acc[t] = hcd_down_chunk(job, down + u * hcd_chunk, int64_t(u) * 16, acc[t]);
        }
    }
    for (int64_t t = 0; t < g.a.tokens; ++t) {
        // quantize_int16_block32_hvx_range works on two blocks: the second is a copy whose codes are dropped.
        alignas(128) float both[64];
        alignas(128) int16_t codes[64];
        float scales[2];
        HVX_Vector x[1] = {Q6_Vsf_vmpy_VsfVsf(acc[t], hvx_f32(0.25f))}, y[1];
        hvx_sigmoid_gate_n(y, x, x);
        reinterpret_cast<HVX_Vector *>(both)[0] = y[0];
        reinterpret_cast<HVX_Vector *>(both)[1] = y[0];
        quantize_int16_block32_hvx_range(both, codes, scales, 0, 64);
        memcpy(g.mid_codes[t] + 32 * part, codes, 64);
        g.mid_scales[t][part] = scales[0];
    }
}

// Four panels of one stream: 128 gate logits.
__attribute__((noinline)) inline void hcd_up(const q8_0_matvec_job &job, const unsigned char *tiles, HVX_Vector *out) {
    constexpr unsigned pairs = unsigned(hcd_rank / 64);
    for (unsigned p = 0; p < 4; ++p) {
        HVX_Vector acc = Q6_V_vzero();
        for (unsigned k = 0; k < pairs; ++k) acc = q8_0_pair<true>(job, tiles + (p * pairs + k) * q8_0_pair_bytes, k, acc);
        out[p] = acc;
    }
}
// sums += sigmoid(logits) * normed
__attribute__((noinline)) inline void hcd_gate(const HVX_Vector *logits, const HVX_Vector *normed, HVX_Vector *sums) {
    HVX_Vector sv[4];
    for (int i = 0; i < 4; ++i) sv[i] = logits[i];
    hvx_sigmoid_n(sv);
    for (int i = 0; i < 4; ++i) sums[i] = Q6_Vsf_vadd_VsfVsf(sums[i], Q6_Vsf_vmpy_VsfVsf(normed[i], sv[i]));
}

inline void hc_decode_part(void *, unsigned part, unsigned parts) {
    hc_decode_state &g = g_hcd;
    const hc_decode_args &a = g.a;
    udma_ring &ring = g_udma_rings[part];
    unsigned char *const down = g.vtcm + part * hcd_part_bytes, *const up = down + hcd_down_chunks * hcd_chunk;
    unsigned char *const small = up + hcd_up_chunks * hcd_chunk;
    udma_descriptor *const sd = g.descriptors[part], *const dd = sd + 4, *const ud = dd + hcd_down_chunks;
    const unsigned char *const down_at = a.down + int64_t(part) * hcd_down_chunks * hcd_chunk;
    // Chunk u of the up matrix: panels of channels [first + 128 * (u / 4), +128) of stream u % 4.
    const int64_t first = hcd_width * part / parts;
    auto up_at = [&](unsigned u) {
        return a.up + ((int64_t(u % 4) * hcd_width + first) / 32 + int64_t(u / 4) * 4) * (hcd_rank / 64 * q8_0_pair_bytes);
    };
    const int64_t half = part % 2 * (hcd_width / 2);
    udma_push_at(ring, &sd[0], a.scale + half, small, hcd_small_bytes);
    udma_push_at(ring, &sd[1], a.bias + half, small + hcd_small_bytes, hcd_small_bytes);
    udma_push_at(ring, &sd[2], a.tile + part / 2 * hcd_width + half, small + 2 * hcd_small_bytes, hcd_small_bytes);
    udma_push_at(ring, &sd[3], g.inject + part * hcd_streams * hcd_inject_floats, small + 3 * hcd_small_bytes, hcd_inject_bytes);
    udma_push_chain(ring, dd, hcd_down_chunks, down_at, down, hcd_chunk);
    for (unsigned u = 0; u < hcd_up_chunks; ++u) udma_push_at(ring, &ud[u], up_at(u), up + u * hcd_chunk, hcd_chunk);
    weights_tail(part, parts);

    for (int64_t t = 0; t < a.tokens; ++t) {
        hcd_norm(a, t, part, sd, small);
        quantize_int16_block32_hvx_range(g.normed[t], g.codes[t], g.scales[t], hcd_full * part / parts, hcd_full * (part + 1) / parts);
    }
    udma_wait(&sd[3]);
    for (int64_t t = 0; t < a.tokens; ++t) hcd_inject(reinterpret_cast<const float *>(small + 3 * hcd_small_bytes), t, part);
    hcd_barrier(g.arrived[0], parts);
    hcd_down(g, part, dd, down);
    hcd_barrier(g.arrived[1], parts);

    for (unsigned q = 0; q < hcd_up_chunks / 4; ++q) {
        alignas(128) HVX_Vector sums[hcd_tokens][4], logits[4];
        for (int64_t t = 0; t < a.tokens; ++t)
            for (int i = 0; i < 4; ++i) sums[t][i] = Q6_V_vzero();
        for (unsigned s = 0; s < 4; ++s) {
            const unsigned u = 4 * q + s;
            udma_wait(&ud[u]);
            for (int64_t t = 0; t < a.tokens; ++t) {
                const q8_0_matvec_job job{a.up, 0, hcd_rank, reinterpret_cast<const uint32_t *>(g.mid_codes[t]), g.mid_scales[t], nullptr, nullptr};
                hcd_up(job, up + u * hcd_chunk, logits);
                hcd_gate(logits, reinterpret_cast<const HVX_Vector *>(g.normed[t] + int64_t(s) * hcd_width + first + 128 * q), sums[t]);
            }
        }
        for (int64_t t = 0; t < a.tokens; ++t)
            for (int i = 0; i < 4; ++i)
                *reinterpret_cast<HVX_UVector *>(a.mixed + t * hcd_width + first + 128 * q + 32 * i) = Q6_Vsf_vmpy_VsfVsf(sums[t][i], hvx_f32(0.25f));
    }
}

// False (nothing written) when the block cannot run this way: the caller then runs its operators.
inline bool hc_decode(const hc_decode_args &args) {
    if constexpr (pool_parts != 8) return false;
    if (args.tokens < 1 || args.tokens > hcd_tokens) return false;
    if (!pool_start()) return false;
    // The whole VTCM for the rest of the call (hmx_drop at its end): the block is the first operator of a layer.
    unsigned char *vtcm = hmx_vtcm_if_held();
    if (!vtcm) vtcm = hmx_acquire();
    if (!vtcm) return false;
    if (!prepare_q8_0(args.down, hcd_rank, hcd_full)) return false;
    if (!prepare_q8_0(args.up, hcd_full, hcd_rank)) return false;
    if (!pin_q8_0_gguf(args.inject, hcd_streams, hcd_full)) return false;
    hc_decode_state &g = g_hcd;
    g.a = args;
    g.inject = hcd_inject_rows(args.inject);
    if (!g.inject) return false;
    g.vtcm = vtcm + hcd_vtcm_at;
    g.arrived[0] = g.arrived[1] = 0;
    const size_t full_bytes = size_t(args.tokens * hcd_full) * 4, width_bytes = size_t(args.tokens * hcd_width) * 4;
#if defined(FTT_HEXAGON_W8A8_HMX)
    hmx_w8a8::ddr_bypass_ensure_hvx_readable(args.streams, full_bytes);
    if (args.block) hmx_w8a8::ddr_bypass_ensure_hvx_readable(args.block, width_bytes);
#endif
    alignas(128) static float block[hcd_tokens * hcd_width];
    float gates[hcd_tokens * hcd_streams];
    if (args.block) {
        memcpy(gates, args.gates, sizeof(gates));
        g.a.gates = gates;
        if (hc_overlap(args.after, full_bytes, args.block, width_bytes)) {
            for (int64_t v = 0; v < args.tokens * hcd_width / 32; ++v)
                reinterpret_cast<HVX_Vector *>(block)[v] = reinterpret_cast<const HVX_UVector *>(args.block)[v];
            g.a.block = block;
        }
    }
    weights_ahead_drop();
    parallel_parts(hc_decode_part, nullptr);
    weights_next_started();
    // gates = 2 sigmoid(product / 4)
    alignas(128) float lanes[32] = {};
    const int count = int(args.tokens * hcd_streams);
    for (int r = 0; r < count; ++r) {
        float s = 0.0f;
        for (unsigned c = 0; c < pool_parts; ++c) s += g.partials[c][r / hcd_streams][r % hcd_streams];
        lanes[r] = s * 0.25f;
    }
    HVX_Vector v[1] = {*reinterpret_cast<HVX_Vector *>(lanes)};
    hvx_sigmoid_n(v);
    *reinterpret_cast<HVX_Vector *>(lanes) = v[0];
    for (int r = 0; r < count; ++r) g.gates[r] = lanes[r] * 2.0f;
#if defined(FTT_HEXAGON_W8A8_HMX)
    hmx_w8a8::ddr_bypass_drop_overlap(args.mixed, width_bytes);
    hmx_w8a8::fp16_buf_drop(args.mixed);
    if (args.block) {
        hmx_w8a8::ddr_bypass_drop_overlap(args.after, full_bytes);
        hmx_w8a8::fp16_buf_drop(args.after);
    }
#endif
    return true;
}
// The gates of the last hc_decode as the broadcast operand of the residual's product at `dst` (hc_try_defer_inj_mul).
inline void hc_decode_gates(const float *dst, const float *gates, int64_t tokens = 1) {
    memcpy(g_hc_inj_vals, gates, sizeof(float) * tokens * hcd_streams);
    g_hc_m1 = {dst, tokens * hcd_streams, hcd_width, tokens * hcd_full};
}
#else
struct hc_decode_args {
    const float *streams, *block, *gates;
    float *after;
    const float *scale, *bias, *tile;
    float eps;
    const unsigned char *inject, *down, *up;
    float *mixed;
    int64_t tokens;
};
inline bool hc_decode(const hc_decode_args &) { return false; }
inline void hc_decode_gates(const float *, const float *, int64_t = 1) {}
struct hc_decode_state { float gates[8]; };
inline hc_decode_state g_hcd;
#endif
}  // namespace ftt::hexagon
