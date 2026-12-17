/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Native Hexagon v79/v81 INT8 W8A8 HMX matrix multiply (Q8_0 panel weights x FP32 activations -> FP32 outputs).
// Uses Hexagon HMX fixed-point 64-column deep instructions (`activation.ub:deep:cm` x `weight.b:deep`,
// 64 rows x 64 cols x 32 K = 131,072 INT8 MACs = 262,144 OPS per tile step, 4x FP16-HMX peak throughput),
// UDMA weight streaming into VTCM, v81 fast FP32->FP16->UINT8 activation quantization, and lossless 2x8-bit readout.
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/math_hvx.h>

extern "C" __attribute__((weak)) unsigned char *ftt_hexagon_w8a8_arena_alloc(size_t bytes, size_t align);
extern "C" __attribute__((weak)) unsigned char *ftt_hexagon_w8a8_arena_alloc_off(size_t bytes, size_t align,
                                                                                 unsigned int *slab_out, size_t *off_out);
extern "C" __attribute__((weak)) unsigned char *ftt_hexagon_w8a8_slab_base(unsigned int slab_idx);
extern "C" __attribute__((weak)) unsigned int ftt_hexagon_w8a8_arena_epoch;

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)

namespace hmx_w8a8 {

constexpr uint32_t ACT_TILE_BYTES = 2048;   // 64 rows x 32 K uint8 (CM layout)
constexpr uint32_t WT_TILE_BYTES  = 1024;   // 32 K x 32 cols int8 (weight.b layout)
constexpr uint32_t BIAS_BANK_BYTES = 256;   // 2 HVX vectors: [0] exp/shift, [1] int32 bias
#ifndef FTT_W8A8_KGROUP_TILES
#define FTT_W8A8_KGROUP_TILES 320
#endif
constexpr uint32_t KGROUP_TILES = FTT_W8A8_KGROUP_TILES;  // KGROUP = KGROUP_TILES * 32 (10240 default: 1-group mlp_down!)
constexpr uint32_t KGROUP = KGROUP_TILES * 32;

struct w8a8_phase_stats {
    uint64_t act_us, prologue_us, pipe_us, epilogue_us, hmx_us;
};
inline w8a8_phase_stats g_w8a8_stats;

inline uint32_t act_sm_range(uint32_t n_tiles) { return 2048u * n_tiles - 1u; }
inline uint32_t wt_b_range(uint32_t n_bytes) { return ((n_bytes - 128u) & ~127u) | 0x7Fu; }
inline uint32_t out_cm_range() { return 0x3Fu << 5; }
inline uint32_t cvt_ctrl(uint32_t bank, uint32_t sat_mode, uint32_t retain_acc) {
    return (1u << 15) | ((bank & 3u) << 12) | ((sat_mode & 1u) << 1) | (retain_acc & 1u);
}
inline void load_bias_bank(const void *addr, uint32_t bank) {
    const uint32_t rs = (uint32_t(reinterpret_cast<uintptr_t>(addr)) & ~255u) | (bank & 3u);
    __asm__ __volatile__("bias = mxmem2(%0)\n" :: "r"(rs) : "memory");
}

// Dedicated 1D UDMA rings for W8A8 so 1D descriptors never mix with 2D descriptors on g_udma_rings.
inline udma_ring g_w8a8_udma_rings[pool_parts];

// 24-bit 1D UDMA transfer (v75+/v81, supports up to 16 MiB contiguous transfers with L2 bypass).
inline udma_descriptor *udma_push_contig_v81(udma_ring &ring, const void *src, void *dst, uint32_t bytes,
                                             bool src_bypass = true) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *d = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(d, 0, sizeof(*d));
    uint32_t w1 = (bytes & 0x00FFFFFFu) | (0u << 24) | (1u << 28) | ((src_bypass ? 1u : 0u) << 29);
    memcpy(reinterpret_cast<uint8_t *>(d) + 4, &w1, 4);
    d->src = src;
    d->dst = dst;
    __asm__ __volatile__(" release(%0):at" : : "r"(d));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
    ring.tail = d;
    return d;
}

// 2D UDMA transfer with configurable L2 bypass on src/dst (e.g. VTCM -> DDR dst_bypass=1 output writeback).
inline udma_descriptor *udma_push_2d_v81(udma_ring &ring, const void *src, void *dst,
                                         uint32_t row_bytes, uint32_t nrows,
                                         uint32_t src_stride, uint32_t dst_stride,
                                         bool src_bypass, bool dst_bypass) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *d = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(d, 0, sizeof(*d));
    d->desc_size = 1;
    d->src_bypass = src_bypass ? 1u : 0u;
    d->dst_bypass = dst_bypass ? 1u : 0u;
    d->src = src;
    d->dst = dst;
    d->row_size = row_bytes;
    d->nrows = nrows;
    d->src_stride = src_stride;
    d->dst_stride = dst_stride;
    __asm__ __volatile__(" release(%0):at" : : "r"(d));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
    ring.tail = d;
    return d;
}

// Track buffers written directly to DDR via dst_bypass=1 UDMA since the last L2 clean+invalidate,
// eliminating ~100+ redundant QURT_MEM_CACHE_FLUSH_ALL calls per prefill pass.
struct ddr_bypass_rec_t {
    uintptr_t base;
    uint64_t bytes;
};
constexpr uint32_t k_max_ddr_bypass_recs = 32u;
inline ddr_bypass_rec_t g_ddr_bypass_recs[k_max_ddr_bypass_recs];
inline uint32_t g_ddr_bypass_n = 0;
inline ddr_bypass_rec_t g_l2_dirty_recs[16];
inline uint32_t g_l2_dirty_n = 0;
inline bool g_l2_dirty_all = true;

inline void l2_dirty_clear_all() {
    g_l2_dirty_all = false;
    g_l2_dirty_n = 0;
}

inline void l2_dirty_mark(const void *p, uint64_t bytes) {
    if (!p || bytes == 0 || g_l2_dirty_all) return;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p), a1 = a0 + bytes;
    for (uint32_t i = 0; i < g_l2_dirty_n; ++i) {
        const uintptr_t b0 = g_l2_dirty_recs[i].base, b1 = b0 + g_l2_dirty_recs[i].bytes;
        if (!(a1 < b0 || b1 < a0)) {
            const uintptr_t lo = a0 < b0 ? a0 : b0;
            const uintptr_t hi = a1 > b1 ? a1 : b1;
            g_l2_dirty_recs[i] = {lo, uint64_t(hi - lo)};
            return;
        }
    }
    if (g_l2_dirty_n >= 16u) {
        g_l2_dirty_all = true;
        return;
    }
    g_l2_dirty_recs[g_l2_dirty_n++] = {a0, bytes};
}

inline bool ddr_bypass_is_clean(const void *p, uint64_t bytes) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    for (uint32_t i = 0; i < g_ddr_bypass_n; ++i) {
        if (a >= g_ddr_bypass_recs[i].base && (a + bytes) <= (g_ddr_bypass_recs[i].base + g_ddr_bypass_recs[i].bytes))
            return true;
    }
    return false;
}

inline void ddr_bypass_drop_overlap_only(const void *p, uint64_t bytes) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p), a1 = a0 + bytes;
    uint32_t w = 0;
    for (uint32_t i = 0; i < g_ddr_bypass_n; ++i) {
        const uintptr_t b0 = g_ddr_bypass_recs[i].base, b1 = b0 + g_ddr_bypass_recs[i].bytes;
        if (a1 <= b0 || b1 <= a0) g_ddr_bypass_recs[w++] = g_ddr_bypass_recs[i];
    }
    g_ddr_bypass_n = w;
}

inline void ddr_bypass_drop_overlap(const void *p, uint64_t bytes) {
    ddr_bypass_drop_overlap_only(p, bytes);
    l2_dirty_mark(p, bytes);
}

inline void ddr_bypass_mark_clean(const void *p, uint64_t bytes) {
    ddr_bypass_drop_overlap_only(p, bytes);
    if (g_ddr_bypass_n >= k_max_ddr_bypass_recs) {
        // Never silently evict a dst_bypass=1 record while stale clean L2 lines may exist for it!
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        l2_dirty_clear_all();
        g_ddr_bypass_n = 0u;
    }
    g_ddr_bypass_recs[g_ddr_bypass_n++] = {reinterpret_cast<uintptr_t>(p), bytes};
}

inline bool g_kv_udma_clean = false;

// Compact FP16 intermediate handoff board (e.g. in_proj_qkv -> gdn_conv -> gdn_chunk_c64 -> gdn_norm_gate
// and in_proj_z -> gdn_norm_gate): halves 1.15 GB/pass of LPDDR5X traffic on 4B GDN layers!
struct fp16_buf_rec_t {
    const void *ptr;
    int64_t rows;
    int64_t cols;
};
inline fp16_buf_rec_t g_fp16_bufs[8];
inline uint32_t g_fp16_buf_n = 0;
inline bool g_fp16_out_arm = false;
inline bool g_gdn_conv_fp16_out_arm = false;
inline bool g_gdn_core_fp16_arm = false;

// Fused paged_attention_partial + paged_attention_combine -> VTCM W8A8 act-cache (or compact FP16 DDR for gated mul) board.
struct attn_combine_arm_t {
    float *dst;
    int64_t rows;
    int64_t cols;
    bool skip_ddr_write;
    bool use_fwht;
    bool write_fp16_ddr;
    bool armed;
    bool consumed;
};
inline attn_combine_arm_t g_attn_combine_arm = {};

struct q_rot_vtcm_t {
    uint64_t gen;
    const float *q_ptr;
    uint32_t vtcm_off;
    int64_t tokens;
    int64_t cols;
    bool valid;
};
inline q_rot_vtcm_t g_q_rot_vtcm = {};

inline void fp16_buf_reset() {
    g_fp16_buf_n = 0;
    g_fp16_out_arm = false;
    g_gdn_conv_fp16_out_arm = false;
    g_gdn_core_fp16_arm = false;
    g_attn_combine_arm = {};
    g_q_rot_vtcm.valid = false;
}

inline void fp16_buf_drop(const void *p) {
    uint32_t w = 0;
    for (uint32_t i = 0; i < g_fp16_buf_n; ++i)
        if (g_fp16_bufs[i].ptr != p) g_fp16_bufs[w++] = g_fp16_bufs[i];
    g_fp16_buf_n = w;
}

inline void fp16_buf_mark(const void *p, int64_t rows, int64_t cols) {
    fp16_buf_drop(p);
    if (g_fp16_buf_n >= 8u) {
        for (uint32_t i = 1; i < 8u; ++i) g_fp16_bufs[i - 1] = g_fp16_bufs[i];
        g_fp16_buf_n = 7u;
    }
    g_fp16_bufs[g_fp16_buf_n++] = {p, rows, cols};
}

inline bool fp16_buf_consume(const void *p, int64_t rows, int64_t cols) {
    for (uint32_t i = 0; i < g_fp16_buf_n; ++i) {
        if (g_fp16_bufs[i].ptr == p && g_fp16_bufs[i].rows == rows && g_fp16_bufs[i].cols == cols) {
            for (uint32_t j = i + 1; j < g_fp16_buf_n; ++j) g_fp16_bufs[j - 1] = g_fp16_bufs[j];
            --g_fp16_buf_n;
            return true;
        }
    }
    return false;
}

inline bool fp16_buf_is(const void *p, int64_t rows, int64_t cols) {
    for (uint32_t i = 0; i < g_fp16_buf_n; ++i) {
        if (g_fp16_bufs[i].ptr == p && g_fp16_bufs[i].rows == rows && g_fp16_bufs[i].cols == cols)
            return true;
    }
    return false;
}

inline bool fp16_buf_is_prefix(const void *p, int64_t rows, int64_t cols) {
    for (uint32_t i = 0; i < g_fp16_buf_n; ++i) {
        if (g_fp16_bufs[i].ptr == p && g_fp16_bufs[i].rows >= rows && g_fp16_bufs[i].cols == cols)
            return true;
    }
    return false;
}

inline bool fp16_buf_is_flat(const void *p, int64_t total) {
    for (uint32_t i = 0; i < g_fp16_buf_n; ++i) {
        if (g_fp16_bufs[i].ptr == p && g_fp16_bufs[i].rows * g_fp16_bufs[i].cols == total)
            return true;
    }
    return false;
}

inline void ddr_bypass_drop_panel_or_out(const void *out, float *const *panel_out, int64_t M, int64_t N, int64_t out_stride) {
    if (panel_out) {
        const uint32_t n_panels = uint32_t(N / 32);
        uintptr_t lo = ~uintptr_t(0), hi = 0;
        for (uint32_t p = 0; p < n_panels; ++p) {
            if (!panel_out[p]) continue;
            const uintptr_t a = reinterpret_cast<uintptr_t>(panel_out[p]);
            if (a < lo) lo = a;
            if (a > hi) hi = a;
            fp16_buf_drop(panel_out[p]);
        }
        if (lo <= hi) {
            const uint64_t span = uint64_t(hi - lo) + uint64_t(M) * uint64_t(out_stride) * 4u;
            ddr_bypass_drop_overlap(reinterpret_cast<const void *>(lo), span);
        }
    } else if (out) {
        ddr_bypass_drop_overlap(out, uint64_t(M) * uint64_t(out_stride) * 4u);
        fp16_buf_drop(out);
    }
}

inline void ddr_bypass_clean_line(const void *p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63u);
    qurt_mem_cache_clean(static_cast<qurt_addr_t>(a), 64u, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
}

inline void ddr_bypass_prepare_dst(const void *p, uint64_t bytes) {
    if (!p || bytes == 0) return;
    // Smart L2 coherency before UDMA dst_bypass=1 write:
    // - If L2 state is unknown (start of launch), flush+invalidate all ONCE (~0.4 ms).
    // - Else clean+invalidate ONLY the exact overlapping tracked L2-dirty sub-ranges
    //   (e.g. 2 KiB from norm_stats = 0.2 us instead of cleaning an entire 8 MiB workspace!).
    // - Plus clean+invalidate the 3 potential quick-sig cache lines (~0.05 us).
    if (g_l2_dirty_all) {
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        l2_dirty_clear_all();
        g_ddr_bypass_n = 0u;
        return;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p), a1 = a0 + bytes;
    uint32_t w = 0;
    bool cleaned_any = false;
    for (uint32_t i = 0; i < g_l2_dirty_n; ++i) {
        const uintptr_t b0 = g_l2_dirty_recs[i].base, b1 = b0 + g_l2_dirty_recs[i].bytes;
        if (a1 <= b0 || b1 <= a0) {
            g_l2_dirty_recs[w++] = g_l2_dirty_recs[i];
            continue;
        }
        const uintptr_t lo = (a0 > b0 ? a0 : b0) & ~uintptr_t(63u);
        const uintptr_t hi = ((a1 < b1 ? a1 : b1) + 63u) & ~uintptr_t(63u);
        const uint64_t cl_bytes = uint64_t(hi - lo);
        if (cl_bytes >= 256u * 1024u) {
            struct cl_job_t { uintptr_t base; uint64_t bytes; } job{lo, cl_bytes};
            parallel_parts([](void *o, unsigned part, unsigned parts) {
                const cl_job_t &j = *static_cast<const cl_job_t *>(o);
                const uint64_t s0 = ((j.bytes * part / parts) & ~uint64_t(63u));
                const uint64_t s1 = (part + 1u == parts) ? j.bytes : ((j.bytes * (part + 1u) / parts) & ~uint64_t(63u));
                if (s1 > s0)
                    qurt_mem_cache_clean(static_cast<qurt_addr_t>(j.base + s0), static_cast<qurt_size_t>(s1 - s0),
                                         QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
            }, &job);
        } else if (cl_bytes > 0u) {
            qurt_mem_cache_clean(static_cast<qurt_addr_t>(lo), static_cast<qurt_size_t>(cl_bytes),
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        }
        cleaned_any = true;
        // Trim cleaned portion out of g_l2_dirty_recs[i]:
        if (b0 < a0 && b1 > a1) {
            g_l2_dirty_recs[w++] = {b0, uint64_t(a0 - b0)};
            if (w < 16u) g_l2_dirty_recs[w++] = {a1, uint64_t(b1 - a1)};
            else g_l2_dirty_all = true;
        } else if (b0 < a0) {
            g_l2_dirty_recs[w++] = {b0, uint64_t(a0 - b0)};
        } else if (b1 > a1) {
            g_l2_dirty_recs[w++] = {a1, uint64_t(b1 - a1)};
        }
    }
    g_l2_dirty_n = w;
    // Always clean+invalidate the first min(bytes, 256 KiB) (~8 us) plus mid/end lines so small
    // HVX/scalar scratch writes (norm_stats / reduce_sum / pad0 / scale <= 64 KiB reused near the
    // start of large block_local_data / workspace slots) can never evict dirty lines onto dst_bypass=1 output!
    (void)cleaned_any;
    {
        const uintptr_t h0 = a0 & ~uintptr_t(63u);
        const uint64_t head_cap = bytes < (256ull * 1024ull) ? bytes : (256ull * 1024ull);
        const uintptr_t h1 = (a0 + head_cap + 63u) & ~uintptr_t(63u);
        if (h1 > h0)
            qurt_mem_cache_clean(static_cast<qurt_addr_t>(h0), static_cast<qurt_size_t>(h1 - h0),
                                 QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        if (bytes > 128u) ddr_bypass_clean_line(reinterpret_cast<const uint8_t *>(p) + (bytes >> 1));
        if (bytes > 64u) ddr_bypass_clean_line(reinterpret_cast<const uint8_t *>(p) + bytes - 64u);
    }
}

inline void ddr_bypass_reset() {
    // Clean + invalidate DSP L2 at chain start so host-updated inputs (input_embeds, ple_rows,
    // paged_state_*) never hit stale clean L2 lines left over from a previous launch.
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    g_ddr_bypass_n = 0u;
    g_l2_dirty_n = 0u;
    g_l2_dirty_all = true;
    fp16_buf_reset();
}

inline bool ddr_bypass_not_l2_dirty(const void *p, uint64_t bytes) {
    if (g_l2_dirty_all || !p || bytes == 0) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p), a1 = a0 + bytes;
    for (uint32_t i = 0; i < g_l2_dirty_n; ++i) {
        const uintptr_t b0 = g_l2_dirty_recs[i].base, b1 = b0 + g_l2_dirty_recs[i].bytes;
        if (!(a1 <= b0 || b1 <= a0)) return false;
    }
    return true;
}

inline void ddr_bypass_flush_if_needed(const void *p, uint64_t bytes) {
    if (ddr_bypass_is_clean(p, bytes) || ddr_bypass_not_l2_dirty(p, bytes)) return;
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    l2_dirty_clear_all();
    g_ddr_bypass_n = 0u;
}

inline void ddr_bypass_flush_if_needed2(const void *p0, uint64_t b0, const void *p1, uint64_t b1) {
    const bool c0 = ddr_bypass_is_clean(p0, b0) || ddr_bypass_not_l2_dirty(p0, b0);
    const bool c1 = ddr_bypass_is_clean(p1, b1) || ddr_bypass_not_l2_dirty(p1, b1);
    if (c0 && c1) return;
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    l2_dirty_clear_all();
    g_ddr_bypass_n = 0u;
}

inline void ddr_bypass_flush_if_needed3(const void *p0, uint64_t b0, const void *p1, uint64_t b1,
                                        const void *p2, uint64_t b2) {
    const bool c0 = ddr_bypass_is_clean(p0, b0) || ddr_bypass_not_l2_dirty(p0, b0);
    const bool c1 = ddr_bypass_is_clean(p1, b1) || ddr_bypass_not_l2_dirty(p1, b1);
    const bool c2 = ddr_bypass_is_clean(p2, b2) || ddr_bypass_not_l2_dirty(p2, b2);
    if (c0 && c1 && c2) return;
    qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    l2_dirty_clear_all();
    g_ddr_bypass_n = 0u;
}

inline void ddr_bypass_ensure_hvx_readable(const void *p, uint64_t bytes) {
    if (g_ddr_bypass_n == 0u) return;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(p), a1 = a0 + bytes;
    for (uint32_t i = 0; i < g_ddr_bypass_n; ++i) {
        const uintptr_t b0 = g_ddr_bypass_recs[i].base, b1 = b0 + g_ddr_bypass_recs[i].bytes;
        if (!(a1 <= b0 || b1 <= a0)) {
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
            l2_dirty_clear_all();
            g_ddr_bypass_n = 0;
            return;
        }
    }
}

// Compact FP16 + pre-FWHT handoff board from mlp_gate_up -> mlp_down (cuts 672-1152 MB DDR traffic in half
// and eliminates all mlp_down FWHT-32 & FP32->FP16 work!).
struct kq_glu_fp16_fwht_t {
    const float *ptr;
    int64_t M, K;
    bool valid;
};
inline kq_glu_fp16_fwht_t g_glu_fp16_fwht = {};

// 2D L2-coherent UDMA transfer (src_bypass=0, dst_bypass=1) for strided activation rows into VTCM.
inline udma_descriptor *udma_push_2d_coherent(udma_ring &ring, const void *src, void *dst,
                                              uint32_t row_bytes, uint32_t nrows,
                                              uint32_t src_stride, uint32_t dst_stride) {
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *d = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(d, 0, sizeof(*d));
    d->desc_size = 1;   // 2D descriptor
    d->src_bypass = 0;  // L2-coherent read (safe when activations were just written by prior op)
    d->dst_bypass = 1;  // VTCM target
    d->src = src;
    d->dst = dst;
    d->row_size = row_bytes;
    d->nrows = nrows;
    d->src_stride = src_stride;
    d->dst_stride = dst_stride;
    __asm__ __volatile__(" release(%0):at" : : "r"(d));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
    ring.tail = d;
    return d;
}

inline HVX_Vector vmax_reduce_sf(HVX_Vector v) {
    for (int s = 64; s >= 4; s >>= 1) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, s));
    return v;
}

// 32-wide IEEE-754 exact 1/sqrt(x) in 12 HVX ops (2 Newton-Raphson iterations -> < 1 ULP).
inline HVX_Vector hvx_rsqrt_sf(HVX_Vector x) {
    const HVX_Vector magic = Q6_V_vsplat_R(0x5f3759df);
    const HVX_Vector half = hvx_f32(0.5f);
    const HVX_Vector three_half = hvx_f32(1.5f);
    const HVX_Vector x_half = Q6_Vsf_vmpy_VsfVsf(x, half);
    HVX_Vector y = Q6_Vw_vsub_VwVw(magic, Q6_Vw_vasr_VwR(x, 1));
    for (int it = 0; it < 2; ++it) {
        const HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(y, y);
        y = Q6_Vsf_vmpy_VsfVsf(y, Q6_Vsf_vsub_VsfVsf(three_half, Q6_Vsf_vmpy_VsfVsf(x_half, y2)));
    }
    return y;
}

inline HVX_Vector q8_panel_to_wb(HVX_Vector v) {
    return Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(v, 64), v, -2));
}

// Fast v81 quad-row activation quantization from 4 rows already staged contiguously in VTCM.
inline void quantize_act_quad_cm_rows(uint8_t *tile_row_base, float *d_a_out,
                                      const float *b0, const float *b1, const float *b2, const float *b3,
                                      uint32_t rg, uint32_t kt0, uint32_t n_kt, bool do_l2fetch) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
    if (do_l2fetch) {
        const uint32_t row_bytes = n_kt * 128;
        if (row_bytes <= 0xffff) {
            const uint64_t fcfg = (uint64_t(row_bytes) << 32) | (uint64_t(row_bytes) << 16) | 1u;
            Q6_l2fetch_AP(const_cast<float *>(b0), fcfg);
            Q6_l2fetch_AP(const_cast<float *>(b1), fcfg);
            Q6_l2fetch_AP(const_cast<float *>(b2), fcfg);
            Q6_l2fetch_AP(const_cast<float *>(b3), fcfg);
        }
    }
    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint32_t off = kt * 32;
        mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b0 + off), sign_mask));
        mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b1 + off), sign_mask));
        mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b2 + off), sign_mask));
        mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(*reinterpret_cast<const HVX_UVector *>(b3 + off), sign_mask));
    }
    mx0 = vmax_reduce_sf(mx0);
    mx1 = vmax_reduce_sf(mx1);
    mx2 = vmax_reduce_sf(mx2);
    mx3 = vmax_reduce_sf(mx3);
    auto lane0_f = [](HVX_Vector v) {
        const int32_t bits = Q6_R_vextract_VR(v, 0);
        float x;
        memcpy(&x, &bits, 4);
        return x;
    };
    const float a0 = lane0_f(mx0), a1 = lane0_f(mx1), a2 = lane0_f(mx2), a3 = lane0_f(mx3);
    d_a_out[0] = a0 * (1.0f / 127.0f);
    d_a_out[1] = a1 * (1.0f / 127.0f);
    d_a_out[2] = a2 * (1.0f / 127.0f);
    d_a_out[3] = a3 * (1.0f / 127.0f);
    const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
    const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
    const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
    const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
    uint8_t *dst_base = tile_row_base + size_t(kt0) * ACT_TILE_BYTES;
#if __HEXAGON_ARCH__ >= 81
    // v81 fast path: 2 K-tiles at once via Q6_Vhf_equals_Wqf32 + Q6_Vh_equals_Vhf_rnd + vdeal(-32)!
    const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
    for (uint32_t kt = 0; kt + 1 < n_kt; kt += 2) {
        const uint32_t off = kt * 32;
        HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b0 + off + 32), inv0),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b0 + off + 0), inv0))));
        HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b1 + off + 32), inv1),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b1 + off + 0), inv1))));
        HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b2 + off + 32), inv2),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b2 + off + 0), inv2))));
        HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b3 + off + 32), inv3),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(b3 + off + 0), inv3))));
        HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
        HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
        HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 0) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 1) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
    }
#else
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector zp = Q6_V_vsplat_R(128), vmin = Q6_Vh_vsplat_R(1), vmax = Q6_Vh_vsplat_R(255);
    auto qrow = [&](const float *base, uint32_t off, HVX_Vector inv) -> HVX_Vector {
        const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(base + off);
        const HVX_Vector r = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v, inv), magic);
        return Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(r, magic_i), zp);
    };
    for (uint32_t kt = 0; kt < n_kt; ++kt) {
        const uint32_t off = kt * 32;
        const HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(qrow(b1, off, inv1), qrow(b0, off, inv0)), vmin), vmax);
        const HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(qrow(b3, off, inv3), qrow(b2, off, inv2)), vmin), vmax);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt) * ACT_TILE_BYTES)[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
#endif
}

inline void quantize_activations_all(const float *A, uint8_t *vtcm, uint8_t *vtcm_act, float *vtcm_da,
                                     uint32_t act_bytes, uint32_t da_bytes,
                                     int64_t M, int64_t K, uint32_t n_row_tiles_64,
                                     uint32_t n_k_tiles, uint32_t n_groups,
                                     bool bypass_src = true, const float *const *row_sources = nullptr) {
    const uint32_t total_quads = n_row_tiles_64 * 16;
    if (row_sources) {
        // Check if row_sources is strictly contiguous with stride K; if so, take fast 1D UDMA path!
        bool contiguous = true;
        const float *base0 = row_sources[0];
        for (int64_t r = 1; r < M; ++r) {
            if (row_sources[r] != base0 + r * K) { contiguous = false; break; }
        }
        if (contiguous) {
            A = base0;
            row_sources = nullptr;
        }
    }
    const uint32_t quad_bytes = uint32_t(4 * K * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    const bool use_udma_1d = (!row_sources) && (quad_bytes <= 0x00ffffffu) && (act_bytes + da_bytes + stage_total <= hmx_vtcm_bytes);
    if (!use_udma_1d) {
        const uint32_t total_act_tasks = n_groups * total_quads;
        parallel_for(total_act_tasks, [&](int64_t begin, int64_t end) {
            for (int64_t task = begin; task < end; ++task) {
                const uint32_t g = uint32_t(task / total_quads);
                const uint32_t rem_t = uint32_t(task % total_quads);
                const uint32_t rt = rem_t / 16, rg = rem_t % 16;
                const uint32_t kt0 = g * KGROUP_TILES;
                const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                const int64_t r0 = int64_t(rt) * 64 + rg * 4;
                const uint32_t k0 = kt0 * 32;
                const float *p0 = row_sources ? row_sources[r0 + 0] + k0 : A + (r0 + 0) * K + k0;
                const float *p1 = row_sources ? row_sources[r0 + 1] + k0 : A + (r0 + 1) * K + k0;
                const float *p2 = row_sources ? row_sources[r0 + 2] + k0 : A + (r0 + 2) * K + k0;
                const float *p3 = row_sources ? row_sources[r0 + 3] + k0 : A + (r0 + 3) * K + k0;
                quantize_act_quad_cm_rows(
                    vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES,
                    vtcm_da + size_t(g) * M + r0,
                    p0, p1, p2, p3,
                    rg, kt0, n_kt, true);
            }
        });
        return;
    }
    uint8_t *stage_base = vtcm + hmx_vtcm_bytes - stage_total;
    const bool use_bypass = bypass_src && ((uint64_t(M) * uint64_t(K) * 4ull) > (1024ull * 1024ull));
    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = {
            stage_base + part * stage_per_part,
            stage_base + part * stage_per_part + quad_aligned,
        };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) -> udma_descriptor * {
            const int64_t r0 = int64_t(q) * 4;
            return udma_push_contig_v81(ring, A + r0 * K, sbuf[b], quad_bytes, use_bypass);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u);
            const int nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q / 16, rg = q % 16;
            const int64_t r0 = int64_t(q) * 4;
            const float *base = reinterpret_cast<const float *>(sbuf[cur]);
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint32_t kt0 = g * KGROUP_TILES;
                const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                const uint32_t k0 = kt0 * 32;
                quantize_act_quad_cm_rows(
                    tile_row_base,
                    vtcm_da + size_t(g) * M + r0,
                    base + 0 * K + k0, base + 1 * K + k0, base + 2 * K + k0, base + 3 * K + k0,
                    rg, kt0, n_kt, false);
            }
        }
    };
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        (*static_cast<decltype(worker) *>(opaque))(part, parts);
    }, &worker);
}

// Rescale one FlagMega Q8_0 panel superblock ALREADY STAGED IN VTCM (`panel_pairs`) into HMX `weight.b` tiles!
inline void rescale_q8_0_panel_superblock_vtcm(const unsigned char *panel_pairs, uint32_t n_pairs,
                                               uint8_t *dst_wt, size_t dst_tile_stride,
                                               float *dst_scales, HVX_Vector *bias_out) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max_d0 = Q6_V_vzero(), v_max_d1 = Q6_V_vzero();
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(panel_pairs + p * q8_0_pair_bytes + 2048));
        v_max_d0 = Q6_Vsf_vmax_VsfVsf(v_max_d0, Q6_V_vand_VV(Q6_V_lo_W(d), abs_mask));
        v_max_d1 = Q6_Vsf_vmax_VsfVsf(v_max_d1, Q6_V_vand_VV(Q6_V_hi_W(d), abs_mask));
    }
    const HVX_Vector v_max_sf = Q6_Vsf_vmax_VsfVsf(v_max_d0, v_max_d1);
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_max_sf, hvx_f32(1e-30f));
    const HVX_Vector v_inv127 = Q6_V_vmux_QVV(q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_max_sf), hvx_f32(127.0f)), Q6_V_vzero());

    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_neg1_h = Q6_Vh_vsplat_R(-1);
    const HVX_VectorPair vp_tie = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);

    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto scale_to_mb4 = [&](HVX_Vector d_sf) -> HVX_Vector {
        const HVX_Vector mi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, v_inv127), magic), magic_i);
        const HVX_Vector mh = Q6_Vh_vpacke_VwVw(mi, mi);
        return Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(mh, mh)));
    };

    for (uint32_t p = 0; p < n_pairs; ++p) {
        const unsigned char *pair_ptr = panel_pairs + p * q8_0_pair_bytes;
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(pair_ptr + 2048));
        const HVX_Vector mb[2] = {scale_to_mb4(Q6_V_lo_W(d)), scale_to_mb4(Q6_V_hi_W(d))};
        for (int j = 0; j < 2; ++j) {
            const unsigned char *src_tile = pair_ptr + j * 1024;
            auto *dst_tile = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(2 * p + j) * dst_tile_stride);
            const HVX_Vector m_b4 = mb[j];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const HVX_Vector q0 = q8_panel_to_wb(*reinterpret_cast<const HVX_UVector *>(src_tile + (2 * i + 0) * 128));
                const HVX_Vector q1 = q8_panel_to_wb(*reinterpret_cast<const HVX_UVector *>(src_tile + (2 * i + 1) * 128));
                const HVX_VectorPair p01 = Q6_Wh_vmpy_VbVb(q0, m_b4);
                const HVX_VectorPair p23 = Q6_Wh_vmpyacc_WhVbVb(vp_tie, q1, m_b4);
                const HVX_Vector w0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p01), Q6_V_lo_W(p01), 7);
                const HVX_Vector w1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p23), Q6_V_lo_W(p23), 7);
                dst_tile[2 * i + 0] = w0;
                dst_tile[2 * i + 1] = w1;
                v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, w0, v_ones), w1, v_ones);
                v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(w0), v_ones), Q6_Vb_vabs_Vb(w1), v_ones);
            }
        }
    }

    const HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    const HVX_Vector v_p = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    const HVX_Vector v_rnd = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    const HVX_Vector v_ib = Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd),
                                            Q6_Vw_vasl_VwR(v_sum_w, 7));
    const HVX_Vector v_pow2 = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *reinterpret_cast<HVX_Vector *>(dst_scales) =
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_max_sf, hvx_f32(128.0f / 127.0f)), v_pow2);

    const HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    const HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

inline bool q8_0_hmx_w8a8_gemm(const float *A, const unsigned char *W_panel, float *out,
                               int64_t M, int64_t N, int64_t K, int64_t out_stride) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t panel_bytes = uint32_t((K / 64) * q8_0_pair_bytes);
    const uint32_t max_grp_bytes = ((KGROUP_TILES / 2) * q8_0_pair_bytes + 2047u) & ~2047u;  // 70 KB

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    // Double-buffered UDMA staging per worker (2 * 70 KB = 140 KB * 8 = 1.12 MiB)
    const uint32_t dma_stage_per_part = 2 * max_grp_bytes;
    const uint32_t dma_stage_total = pool_parts * dma_stage_per_part;
    if (act_bytes + da_bytes + dma_stage_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dma_stage_total;
    const uint32_t per_pair_wt = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t per_pair_bias = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t per_pair_dw = 2 * n_groups * 128;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;
    const uint32_t per_pair_total = ((per_pair_wt + per_pair_bias + per_pair_dw + per_pair_out) + 2047u) & ~2047u;
    uint32_t c_pairs = (rem / 2) / per_pair_total;
    if (c_pairs == 0) return false;
    if (c_pairs > 16) c_pairs = 16;
    if (c_pairs > n_col_tiles / 2) c_pairs = n_col_tiles / 2;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dma_stage_base = vtcm + hmx_vtcm_bytes - dma_stage_total;
    const uint32_t slot_stride = (c_pairs * per_pair_total + 2047u) & ~2047u;
    uint8_t *slot_base[2] = { vtcm + act_bytes + da_bytes, vtcm + act_bytes + da_bytes + slot_stride };
    const uint32_t wt_off = 0;
    const uint32_t bias_off = (c_pairs * per_pair_wt + 2047u) & ~2047u;
    const uint32_t dw_off = (bias_off + c_pairs * per_pair_bias + 2047u) & ~2047u;
    const uint32_t out_off = (dw_off + c_pairs * per_pair_dw + 2047u) & ~2047u;

    uint64_t t_start = HAP_perf_get_time_us();
    quantize_activations_all(A, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                             M, K, n_row_tiles_64, n_k_tiles, n_groups);
    uint64_t t_act = HAP_perf_get_time_us();

    // UDMA double-buffered weight preparation into VTCM!
    auto prep_weights_slice = [&](uint32_t s, uint32_t cp0, uint32_t n_cp, unsigned w, unsigned nw, unsigned ring_part) {
        const uint32_t n_panels = n_cp * 2;
        const uint32_t total_tasks = n_panels * n_groups;
        const uint32_t t_begin = total_tasks * w / nw, t_end = total_tasks * (w + 1) / nw;
        if (t_begin >= t_end) return;
        uint8_t *wt_base = slot_base[s] + wt_off;
        uint8_t *bias_base = slot_base[s] + bias_off;
        float *dw_base = reinterpret_cast<float *>(slot_base[s] + dw_off);
        uint8_t *st_buf[2] = {
            dma_stage_base + ring_part * dma_stage_per_part,
            dma_stage_base + ring_part * dma_stage_per_part + max_grp_bytes,
        };
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        auto issue_task = [&](uint32_t task, int b) -> udma_descriptor * {
            const uint32_t lp = task / n_groups, g = task % n_groups;
            const uint32_t global_panel = cp0 * 2 + lp;
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            const unsigned char *src = W_panel + size_t(global_panel) * panel_bytes + size_t(kt0 / 2) * q8_0_pair_bytes;
            return udma_push_contig_v81(ring, src, st_buf[b], (n_kt / 2) * q8_0_pair_bytes);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue_task(t_begin, 0);
        for (uint32_t task = t_begin; task < t_end; ++task) {
            const int cur = int((task - t_begin) & 1u);
            const int nxt = cur ^ 1;
            if (task + 1 < t_end) pend[nxt] = issue_task(task + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t lp = task / n_groups, g = task % n_groups;
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            uint8_t *dst_wt = wt_base + (size_t(lp >> 1) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES) + (lp & 1) * WT_TILE_BYTES;
            auto *dst_bias = reinterpret_cast<HVX_Vector *>(bias_base + ((size_t(lp) * n_groups + g) * 2) * BIAS_BANK_BYTES);
            float *dst_dw = dw_base + (size_t(lp) * n_groups + g) * 32;
            rescale_q8_0_panel_superblock_vtcm(st_buf[cur], n_kt / 2, dst_wt, 2 * WT_TILE_BYTES, dst_dw, dst_bias);
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t cp0, uint32_t n_cp, unsigned w, unsigned nw) {
        const uint32_t n_panels = n_cp * 2;
        const uint32_t total_tasks = n_row_tiles_64 * n_panels;
        const uint32_t t_begin = total_tasks * w / nw, t_end = total_tasks * (w + 1) / nw;
        const uint8_t *out_base = slot_base[s] + out_off;
        const float *dw_base = reinterpret_cast<const float *>(slot_base[s] + dw_off);
        const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
        for (uint32_t task = t_begin; task < t_end; ++task) {
            const uint32_t rt = task / n_panels, lp = task % n_panels;
            const int64_t col0 = int64_t(cp0 * 2 + lp) * 32;
            for (uint32_t rg = 0; rg < 16; ++rg) {
                const int64_t r0 = int64_t(rt) * 64 + rg * 4;
                HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + lp) * 2;
                    const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(
                        reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
                    const HVX_Vector v_lo_u8 =
                        reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
                    const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                    const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                    const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(lp) * n_groups + g) * 32);
                    const float *da = vtcm_da + size_t(g) * M + r0;
                    int32_t d0, d1, d2, d3;
                    memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
                    acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), d0), Q6_Vqf32_equals_Vsf(dw)));
                    acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), d1), Q6_Vqf32_equals_Vsf(dw)));
                    acc2 = Q6_Vqf32_vadd_Vqf32Vqf32(acc2, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), d2), Q6_Vqf32_equals_Vsf(dw)));
                    acc3 = Q6_Vqf32_vadd_Vqf32Vqf32(acc3, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), d3), Q6_Vqf32_equals_Vsf(dw)));
                }
                hmx2_store_row(out + (r0 + 0) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc0));
                hmx2_store_row(out + (r0 + 1) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc1));
                hmx2_store_row(out + (r0 + 2) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc2));
                hmx2_store_row(out + (r0 + 3) * out_stride + col0, Q6_Vsf_equals_Vqf32(acc3));
            }
        }
    };

    uint64_t hmx_acc_us = 0;
    auto hmx_compute_slot = [&](uint32_t s, uint32_t n_cp) {
        uint64_t ht0 = HAP_perf_get_time_us();
        const uint32_t n_panels = n_cp * 2;
        const uint8_t *wt_base = slot_base[s] + wt_off;
        const uint8_t *bias_base = slot_base[s] + bias_off;
        uint8_t *out_base = slot_base[s] + out_off;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1);
        const uint32_t cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1);
        const uint32_t cvt_s_lo = cvt_ctrl(3, 1, 0);
        if (!hmx_lock()) __builtin_trap();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_cp; ++p) {
                const uint32_t j = p * 2;
                const uint8_t *wt_pair = wt_base + (size_t(p) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES);
                load_bias_bank(bias_base + ((size_t(j + 0) * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_base + ((size_t(j + 0) * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_base + ((size_t(j + 1) * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_base + ((size_t(j + 1) * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + j) * 2;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
                    __asm__ __volatile__(
                        "cvt.ub = acc(%0)\n"
                        "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n"
                        "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n"
                        "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n"
                        "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
        hmx_unlock();
        hmx_acc_us += HAP_perf_get_time_us() - ht0;
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) {
        const uint32_t left = total_pairs - c * c_pairs;
        return left < c_pairs ? left : c_pairs;
    };

    struct prep_ctx { decltype(prep_weights_slice) *fn; uint32_t s, cp0, n_cp; } p0{&prep_weights_slice, 0, chunk_cp0(0), chunk_ncp(0)};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &c = *static_cast<prep_ctx *>(opaque);
        (*c.fn)(c.s, c.cp0, c.n_cp, part, parts, part);
    }, &p0);
    uint64_t t_pro = HAP_perf_get_time_us();

    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
        const uint32_t cur_ncp = chunk_ncp(ch);
        auto pipe_step = [&](unsigned part, unsigned parts) {
            if (part == 0) {
                hmx_compute_slot(cur_s, cur_ncp);
                return;
            }
            const unsigned w = part - 1, nw = parts - 1;
            if (ch > 0) epilogue_slice(nxt_s, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw);
            if (ch + 1 < n_chunks) prep_weights_slice(nxt_s, chunk_cp0(ch + 1), chunk_ncp(ch + 1), w, nw, part);
        };
        if (pool_parts >= 2) {
            parallel_parts([](void *opaque, unsigned part, unsigned parts) {
                (*static_cast<decltype(pipe_step) *>(opaque))(part, parts);
            }, &pipe_step);
        } else {
            hmx_compute_slot(cur_s, cur_ncp);
            epilogue_slice(cur_s, chunk_cp0(ch), cur_ncp, 0, 1);
            if (ch + 1 < n_chunks) prep_weights_slice(nxt_s, chunk_cp0(ch + 1), chunk_ncp(ch + 1), 0, 1, 0);
        }
    }
    uint64_t t_pipe = HAP_perf_get_time_us();

    if (pool_parts >= 2) {
        const uint32_t last_s = (n_chunks - 1) & 1u;
        auto ep_last = [&](unsigned part, unsigned parts) {
            epilogue_slice(last_s, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts);
        };
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            (*static_cast<decltype(ep_last) *>(opaque))(part, parts);
        }, &ep_last);
    }
    uint64_t t_end = HAP_perf_get_time_us();

    ddr_bypass_drop_panel_or_out(out, nullptr, M, N, out_stride);
    g_w8a8_stats = {t_act - t_start, t_pro - t_act, t_pipe - t_pro, t_end - t_pipe, hmx_acc_us};
    hmx_release();
    return true;
}

// One-time in-place conversion of FlagMega `prepare_q8_0` panel weights into packed 64-col W8A8 pairs
// (wt + bias + dw) that fit inside the exact same `W_panel` buffer (64*K + 1280*n_groups <= 68*K bytes/pair).
inline bool prepare_q8_0_w8a8(unsigned char *W_panel, int64_t N, int64_t K) {
    if (N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t panel_bytes = uint32_t((K / 64) * q8_0_pair_bytes);
    const uint32_t pair_stride = 2 * panel_bytes;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t pair_packed_bytes = pair_wt_bytes + pair_bias_bytes + pair_dw_bytes;
    if (pair_packed_bytes > pair_stride) return false;

    const uint32_t scratch_per_part = (pair_packed_bytes + 2047u) & ~2047u;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;
    uint32_t max_workers = hmx_vtcm_bytes / scratch_per_part;
    if (max_workers == 0) { hmx_release(); return false; }
    if (max_workers > pool_parts) max_workers = pool_parts;

    const uint32_t total_pairs = uint32_t(N / 64);
    auto worker = [&](unsigned part, unsigned parts) {
        if (part >= max_workers) return;
        const unsigned eff = parts < max_workers ? parts : max_workers;
        const uint32_t p_begin = total_pairs * part / eff;
        const uint32_t p_end = total_pairs * (part + 1) / eff;
        uint8_t *scratch = vtcm + size_t(part) * scratch_per_part;
        uint8_t *dst_wt_base = scratch;
        uint8_t *dst_bias_base = scratch + pair_wt_bytes;
        float *dst_dw_base = reinterpret_cast<float *>(scratch + pair_wt_bytes + pair_bias_bytes);
        for (uint32_t p = p_begin; p < p_end; ++p) {
            unsigned char *pair_ptr = W_panel + size_t(p) * pair_stride;
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const unsigned char *src_panel = pair_ptr + size_t(sub) * panel_bytes;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t kt0 = g * KGROUP_TILES;
                    const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                    rescale_q8_0_panel_superblock_vtcm(
                        src_panel + size_t(kt0 / 2) * q8_0_pair_bytes,
                        n_kt / 2,
                        dst_wt_base + size_t(kt0) * (2 * WT_TILE_BYTES) + sub * WT_TILE_BYTES,
                        2 * WT_TILE_BYTES,
                        dst_dw_base + (size_t(sub) * n_groups + g) * 32,
                        reinterpret_cast<HVX_Vector *>(dst_bias_base + ((size_t(sub) * n_groups + g) * 2) * BIAS_BANK_BYTES));
                }
            }
            memcpy(pair_ptr, scratch, pair_packed_bytes);
        }
    };
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        (*static_cast<decltype(worker) *>(opaque))(part, parts);
    }, &worker);
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(W_panel),
                         size_t(total_pairs) * pair_stride,
                         QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    hmx_release();
    return true;
}

// One-time W8A8 preparation table (mirrors moe_i8_prepare; keeps q8_0_range::format == 0 so q8_0_plan keeps working).
inline const unsigned char *g_w8a8_prepared[1024];
inline bool prepare_q8_0_w8a8_once(const unsigned char *base, int64_t rows, int64_t K) {
    for (auto *p : g_w8a8_prepared) {
        if (p == base) return true;
        if (!p) break;
    }
    if (!prepare_q8_0(base, rows, K)) return false;
    if (!prepare_q8_0_w8a8(const_cast<unsigned char *>(base), rows, K)) return false;
    for (auto *&p : g_w8a8_prepared) {
        if (!p) { p = base; break; }
    }
    return true;
}

struct hvx_quad_sf {
    HVX_Vector v0, v1, v2, v3;
};

// Zero-spill 2-vector fast SiLU fallback for v79 (degree-5 exp + 2-step Newton reciprocal, rel error < 3e-6).
__attribute__((always_inline)) inline void hvx_silu_pair_fast(HVX_Vector &g0, HVX_Vector &g1) {
    const HVX_Vector sign_bit = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
    const HVX_Vector lo_c = hvx_f32(-87.0f), hi_c = hvx_f32(88.0f);
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector inv_ln2 = hvx_f32(1.44269504088896341f), ln2 = hvx_f32(0.6931471805599453f);
    HVX_Vector x0 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_vxor_VV(g0, sign_bit), lo_c), hi_c);
    HVX_Vector x1 = Q6_Vsf_vmin_VsfVsf(Q6_Vsf_vmax_VsfVsf(Q6_V_vxor_VV(g1, sign_bit), lo_c), hi_c);
    const HVX_Vector sh0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, inv_ln2), magic);
    const HVX_Vector sh1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, inv_ln2), magic);
    const HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(x0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(sh0, magic), ln2));
    const HVX_Vector r1 = Q6_Vsf_vsub_VsfVsf(x1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vsub_VsfVsf(sh1, magic), ln2));
    HVX_Vector p0 = hvx_f32(1.0f / 120.0f), p1 = p0;
    const HVX_Vector c4 = hvx_f32(1.0f / 24.0f), c3 = hvx_f32(1.0f / 6.0f), c2 = hvx_f32(0.5f), one = hvx_f32(1.0f);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), c4);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), c4);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), c3);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), c3);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), c2);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), c2);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), one);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), one);
    p0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p0, r0), one);
    p1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(p1, r1), one);
    const HVX_Vector bias127 = Q6_V_vsplat_R(127);
    const HVX_Vector s0 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(sh0, magic_i), bias127), 23);
    const HVX_Vector s1 = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(Q6_Vw_vsub_VwVw(sh1, magic_i), bias127), 23);
    const HVX_Vector d0 = Q6_Vsf_vadd_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(p0, s0));
    const HVX_Vector d1 = Q6_Vsf_vadd_VsfVsf(one, Q6_Vsf_vmpy_VsfVsf(p1, s1));
    const HVX_Vector rcp_c = Q6_V_vsplat_R(0x7ef311c7), two = hvx_f32(2.0f);
    HVX_Vector y0 = Q6_Vw_vsub_VwVw(rcp_c, d0);
    HVX_Vector y1 = Q6_Vw_vsub_VwVw(rcp_c, d1);
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    y0 = Q6_Vsf_vmpy_VsfVsf(y0, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d0, y0)));
    y1 = Q6_Vsf_vmpy_VsfVsf(y1, Q6_Vsf_vsub_VsfVsf(two, Q6_Vsf_vmpy_VsfVsf(d1, y1)));
    g0 = Q6_Vsf_vmpy_VsfVsf(g0, y0);
    g1 = Q6_Vsf_vmpy_VsfVsf(g1, y1);
}

// Hexagon v81 native 64-wide FP16 HVX SiLU on 4 FP32 rows at once (128 elems in 2 Vhf vectors, ~11 insts/vec, zero spills!).
__attribute__((always_inline)) inline HVX_Vector hvx_f16_splat(float val) {
    _Float16 h = static_cast<_Float16>(val);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return Q6_Vh_vsplat_R(static_cast<int32_t>(bits));
}

__attribute__((always_inline)) inline void hvx_silu_quad_fast(HVX_Vector &g0, HVX_Vector &g1,
                                                              HVX_Vector &g2, HVX_Vector &g3) {
#if __HEXAGON_ARCH__ >= 81
    // Pack 4 FP32 rows -> 2 FP16 vectors (64 elements each); Q6_Wsf_vcvt_Vhf(Q6_Vhf_vcvt_VsfVsf(even, odd)) is exact inverse!
    const HVX_Vector h0 = Q6_Vhf_vcvt_VsfVsf(g0, g1);
    const HVX_Vector h1 = Q6_Vhf_vcvt_VsfVsf(g2, g3);
    const HVX_Vector sign_h = Q6_Vh_vsplat_R(static_cast<int32_t>(0x8000u));
    const HVX_Vector lo_c = hvx_f16_splat(-9.5f), hi_c = hvx_f16_splat(9.5f);
    const HVX_Vector inv_ln2 = hvx_f16_splat(1.44269504f), neg_ln2 = hvx_f16_splat(-0.69314718f);
    const HVX_Vector c3 = hvx_f16_splat(1.0f / 6.0f), c2 = hvx_f16_splat(0.5f), one = hvx_f16_splat(1.0f);
    const HVX_Vector two = hvx_f16_splat(2.0f);
    const HVX_Vector bias15 = Q6_Vh_vsplat_R(15), rcp_c = Q6_Vh_vsplat_R(0x77a4);

    // x = clamp(-h, -9.5, 9.5) -> exp(x) in [7.5e-5, 13360], zero FP16 subnormals/overflows!
    const HVX_Vector nh0 = Q6_V_vxor_VV(h0, sign_h), nh1 = Q6_V_vxor_VV(h1, sign_h);
    const HVX_VectorPred zero0 = Q6_Q_vcmp_gt_VhfVhf(nh0, hi_c);
    const HVX_VectorPred zero1 = Q6_Q_vcmp_gt_VhfVhf(nh1, hi_c);
    const HVX_Vector x0 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(nh0, lo_c), hi_c);
    const HVX_Vector x1 = Q6_Vhf_vmin_VhfVhf(Q6_Vhf_vmax_VhfVhf(nh1, lo_c), hi_c);
    const HVX_Vector n0 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(x0, inv_ln2));
    const HVX_Vector n1 = Q6_Vh_equals_Vhf_rnd(Q6_Vhf_vmpy_VhfVhf(x1, inv_ln2));
    const HVX_Vector r0 = Q6_Vhf_vmpyacc_VhfVhfVhf(x0, Q6_Vhf_equals_Vh(n0), neg_ln2);
    const HVX_Vector r1 = Q6_Vhf_vmpyacc_VhfVhfVhf(x1, Q6_Vhf_equals_Vh(n1), neg_ln2);
    HVX_Vector p0 = Q6_Vhf_vmpyacc_VhfVhfVhf(c2, c3, r0);
    HVX_Vector p1 = Q6_Vhf_vmpyacc_VhfVhfVhf(c2, c3, r1);
    p0 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p0, r0);
    p1 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p1, r1);
    p0 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p0, r0);
    p1 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p1, r1);
    const HVX_Vector s0 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n0, bias15), 10);
    const HVX_Vector s1 = Q6_Vh_vasl_VhR(Q6_Vh_vadd_VhVh(n1, bias15), 10);
    const HVX_Vector d0 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p0, s0);
    const HVX_Vector d1 = Q6_Vhf_vmpyacc_VhfVhfVhf(one, p1, s1);
    HVX_Vector y0 = Q6_Vh_vsub_VhVh(rcp_c, d0);
    HVX_Vector y1 = Q6_Vh_vsub_VhVh(rcp_c, d1);
    y0 = Q6_Vhf_vmpy_VhfVhf(y0, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d0, y0)));
    y1 = Q6_Vhf_vmpy_VhfVhf(y1, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d1, y1)));
    y0 = Q6_Vhf_vmpy_VhfVhf(y0, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d0, y0)));
    y1 = Q6_Vhf_vmpy_VhfVhf(y1, Q6_Vhf_vsub_VhfVhf(two, Q6_Vhf_vmpy_VhfVhf(d1, y1)));
    y0 = Q6_V_vmux_QVV(zero0, Q6_V_vzero(), y0);
    y1 = Q6_V_vmux_QVV(zero1, Q6_V_vzero(), y1);
    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(y0);
    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(y1);
    g0 = Q6_Vsf_vmpy_VsfVsf(g0, Q6_V_lo_W(w0));
    g1 = Q6_Vsf_vmpy_VsfVsf(g1, Q6_V_hi_W(w0));
    g2 = Q6_Vsf_vmpy_VsfVsf(g2, Q6_V_lo_W(w1));
    g3 = Q6_Vsf_vmpy_VsfVsf(g3, Q6_V_hi_W(w1));
#else
    hvx_silu_pair_fast(g0, g1);
    hvx_silu_pair_fast(g2, g3);
#endif
}

// Standalone helper (avoids hexagon-clang++ 21 nested-lambda codegen bug on Q6_Vsf_equals_Vqf32(acc0)).
__attribute__((always_inline)) inline hvx_quad_sf dequant_panel_quad(
    const uint8_t *out_base, const float *dw_base, const float *vtcm_da,
    int64_t M, uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_slot_panels,
    uint32_t sp, uint32_t rt, uint32_t rg, int64_t r0,
    const int32_t *d0_a, const int32_t *d1_a, const int32_t *d2_a, const int32_t *d3_a) {
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    for (uint32_t g = 0; g < n_groups; ++g) {
        const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_slot_panels + sp) * 2;
        const HVX_Vector v_hi_s8 = Q6_V_vxor_VV(
            reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
        const HVX_Vector v_lo_u8 =
            reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
        const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi_s8, v_lo_u8, -1);
        const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
        const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
        const HVX_Vector dw_sf = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(sp) * n_groups + g) * 32);
        int32_t d0, d1, d2, d3;
        if (g < 8) {
            d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g];
        } else {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
        }
        const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d0));
        const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d1));
        const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d2));
        const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw_sf, Q6_V_vsplat_R(d3));
        const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
        const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
        const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
        const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
        if (g == 0) {
            acc0 = p0; acc1 = p1; acc2 = p2; acc3 = p3;
        } else {
            acc0 = Q6_Vsf_vadd_VsfVsf(acc0, p0);
            acc1 = Q6_Vsf_vadd_VsfVsf(acc1, p1);
            acc2 = Q6_Vsf_vadd_VsfVsf(acc2, p2);
            acc3 = Q6_Vsf_vadd_VsfVsf(acc3, p3);
        }
    }
    return hvx_quad_sf{acc0, acc1, acc2, acc3};
}

// High-throughput native v81 INT8 W8A8 HMX GEMM / fused GLU on `prepare_q8_0_w8a8` pre-packed weights:
// - Double-buffered 1D UDMA activation staging + v81 FP32->FP16->UINT8 quantizer
// - Zero-compute 1D UDMA weight+bias+dw streaming overlapped concurrently with epilogue & HMX (69 TOPS raw HMX!)
// - Optional `W_up != nullptr`: fused SiLU(x @ W_gate^T) * (x @ W_up^T) directly in HVX registers (zero DDR roundtrip!)
// - Optional `panel_out != nullptr`: per-32-col row-0 destination pointers (for QKV/split outputs)
__attribute__((noinline)) inline bool q8_0_hmx_w8a8_gemm_packed(const float *A, const unsigned char *W_w8a8, float *out,
                                      int64_t M, int64_t N, int64_t K, int64_t out_stride,
                                      const unsigned char *W_up = nullptr,
                                      float *const *panel_out = nullptr,
                                      const float *const *row_sources = nullptr,
                                      bool bypass_src = true) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    constexpr uint32_t local_kg_tiles = KGROUP_TILES;
    const uint32_t n_mats = W_up ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t pair_stride = 2 * uint32_t((K / 64) * q8_0_pair_bytes);
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_wt_bias_bytes = pair_wt_bytes + pair_bias_bytes;
    const uint32_t pair_wt_bias_aligned = (pair_wt_bias_bytes + 2047u) & ~2047u;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t max_hmx_pairs = 16u;
    const uint32_t max_dw_ring_slot = (max_hmx_pairs * pair_dw_bytes + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * max_dw_ring_slot;
    if (act_bytes + da_bytes + dw_ring_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total;
    const uint32_t per_logical_pair_slot = n_mats * (pair_wt_bias_aligned + per_pair_out);
    uint32_t c_pairs = (rem / 2) / per_logical_pair_slot;
    if (c_pairs == 0) return false;
    const uint32_t total_pairs_cap = n_col_tiles / 2;
    const uint32_t pipe_cap = (total_pairs_cap >= 16u) ? (total_pairs_cap / 8u)
                              : ((total_pairs_cap >= 8u) ? (total_pairs_cap / 4u) : 2u);
    if (c_pairs > pipe_cap) c_pairs = pipe_cap;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > total_pairs_cap) c_pairs = total_pairs_cap;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dw_ring_base = vtcm + act_bytes + da_bytes;
    uint8_t *dw_ring[3] = {
        dw_ring_base,
        dw_ring_base + max_dw_ring_slot,
        dw_ring_base + 2 * max_dw_ring_slot,
    };
    const uint32_t slot_wt_bytes = (c_pairs * n_mats) * pair_wt_bias_aligned;
    const uint32_t slot_out_bytes = ((c_pairs * n_mats) * per_pair_out + 2047u) & ~2047u;
    const uint32_t slot_stride = slot_wt_bytes + slot_out_bytes;
    uint8_t *slot_base[2] = {
        dw_ring_base + dw_ring_total,
        dw_ring_base + dw_ring_total + slot_stride,
    };

    uint64_t t_start = HAP_perf_get_time_us();
    quantize_activations_all(A, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                             M, K, n_row_tiles_64, n_k_tiles, n_groups, bypass_src, row_sources);
    uint64_t t_act = HAP_perf_get_time_us();

    // Zero-compute UDMA weight enqueue (returns descriptors for worker to wait on after epilogue!).
    auto enqueue_weights_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                                     unsigned w, unsigned nw, unsigned ring_part,
                                     udma_descriptor **descs, uint32_t &n_descs) {
        const uint32_t p_begin = n_cp * w / nw;
        const uint32_t p_end = n_cp * (w + 1) / nw;
        n_descs = 0;
        if (p_begin >= p_end) return;
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        uint8_t *wt_dst_base = slot_base[s];
        uint8_t *dw_dst_base = dw_ring[dw_slot];
        for (uint32_t lp = p_begin; lp < p_end; ++lp) {
            const uint32_t sp0 = lp * n_mats;
            const unsigned char *src0 = W_w8a8 + size_t(cp0 + lp) * pair_stride;
            descs[n_descs++] = udma_push_contig_v81(
                ring, src0, wt_dst_base + size_t(sp0) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
            descs[n_descs++] = udma_push_contig_v81(
                ring, src0 + pair_wt_bias_bytes, dw_dst_base + size_t(sp0) * pair_dw_bytes, pair_dw_bytes, true);
            if (W_up) {
                const uint32_t sp1 = sp0 + 1u;
                const unsigned char *src1 = W_up + size_t(cp0 + lp) * pair_stride;
                descs[n_descs++] = udma_push_contig_v81(
                    ring, src1, wt_dst_base + size_t(sp1) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
                descs[n_descs++] = udma_push_contig_v81(
                    ring, src1 + pair_wt_bias_bytes, dw_dst_base + size_t(sp1) * pair_dw_bytes, pair_dw_bytes, true);
            }
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp, unsigned w, unsigned nw) {
        const uint32_t n_slot_panels = n_cp * n_mats * 2;
        const uint32_t n_out_panels = n_cp * 2;
        const uint32_t total_quads = n_row_tiles_64 * 16;
        const uint32_t q_begin = total_quads * w / nw, q_end = total_quads * (w + 1) / nw;
        const uint8_t *out_base = slot_base[s] + slot_wt_bytes;
        const float *dw_base = reinterpret_cast<const float *>(dw_ring[dw_slot]);
        const int64_t col_chunk = int64_t(cp0 * 2) * 32;
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const uint32_t rt = q / 16, rg = q % 16;
            const int64_t r0 = int64_t(q) * 4;
            int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
            const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
            for (uint32_t g = 0; g < g_lim; ++g) {
                const float *da = vtcm_da + size_t(g) * M + r0;
                memcpy(&d0_a[g], &da[0], 4);
                memcpy(&d1_a[g], &da[1], 4);
                memcpy(&d2_a[g], &da[2], 4);
                memcpy(&d3_a[g], &da[3], 4);
            }
            if (!W_up) {
                if (!panel_out) {
                    float *dst0 = out + (r0 + 0) * out_stride + col_chunk;
                    float *dst1 = out + (r0 + 1) * out_stride + col_chunk;
                    float *dst2 = out + (r0 + 2) * out_stride + col_chunk;
                    float *dst3 = out + (r0 + 3) * out_stride + col_chunk;
                    for (uint32_t lp = 0; lp < n_out_panels; ++lp) {
                        const hvx_quad_sf s = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        const int64_t coff = int64_t(lp) * 32;
                        hmx2_store_row(dst0 + coff, s.v0);
                        hmx2_store_row(dst1 + coff, s.v1);
                        hmx2_store_row(dst2 + coff, s.v2);
                        hmx2_store_row(dst3 + coff, s.v3);
                    }
                } else {
                    for (uint32_t lp = 0; lp < n_out_panels; ++lp) {
                        const hvx_quad_sf s = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        float *pbase = panel_out[cp0 * 2 + lp];
                        hmx2_store_row(pbase + (r0 + 0) * out_stride, s.v0);
                        hmx2_store_row(pbase + (r0 + 1) * out_stride, s.v1);
                        hmx2_store_row(pbase + (r0 + 2) * out_stride, s.v2);
                        hmx2_store_row(pbase + (r0 + 3) * out_stride, s.v3);
                    }
                }
            } else {
                float *dst0 = out + (r0 + 0) * out_stride + col_chunk;
                float *dst1 = out + (r0 + 1) * out_stride + col_chunk;
                float *dst2 = out + (r0 + 2) * out_stride + col_chunk;
                float *dst3 = out + (r0 + 3) * out_stride + col_chunk;
                for (uint32_t lp_pair = 0; lp_pair < n_cp; ++lp_pair) {
                    for (uint32_t sub = 0; sub < 2; ++sub) {
                        hvx_quad_sf gq = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp_pair * 4 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        hvx_silu_quad_fast(gq.v0, gq.v1, gq.v2, gq.v3);
                        const hvx_quad_sf uq = dequant_panel_quad(
                            out_base, dw_base, vtcm_da, M, n_groups, n_row_tiles_64, n_slot_panels,
                            lp_pair * 4 + 2 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                        const int64_t coff = int64_t(lp_pair * 2 + sub) * 32;
                        hmx2_store_row(dst0 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v0, uq.v0));
                        hmx2_store_row(dst1 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v1, uq.v1));
                        hmx2_store_row(dst2 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v2, uq.v2));
                        hmx2_store_row(dst3 + coff, Q6_Vsf_vmpy_VsfVsf(gq.v3, uq.v3));
                    }
                }
            }
        }
    };

    uint64_t hmx_acc_us = 0;
    auto hmx_compute_slot = [&](uint32_t s, uint32_t n_cp) {
        uint64_t ht0 = HAP_perf_get_time_us();
        const uint32_t n_panels = n_cp * 2;
        const uint8_t *wt_slot_base = slot_base[s];
        uint8_t *out_base = slot_base[s] + slot_wt_bytes;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1);
        const uint32_t cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1);
        const uint32_t cvt_s_lo = cvt_ctrl(3, 1, 0);
        if (!hmx_lock()) __builtin_trap();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_cp; ++p) {
                const uint32_t j = p * 2;
                const uint8_t *pair_base = wt_slot_base + size_t(p) * pair_wt_bias_aligned;
                const uint8_t *wt_pair = pair_base + size_t(kt0) * (2 * WT_TILE_BYTES);
                const uint8_t *bias_pair = pair_base + pair_wt_bytes;
                load_bias_bank(bias_pair + ((0 * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_pair + ((0 * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_pair + ((1 * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_pair + ((1 * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + j) * 2;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
                    __asm__ __volatile__(
                        "cvt.ub = acc(%0)\n"
                        "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n"
                        "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n"
                        "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n"
                        "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
        hmx_unlock();
        hmx_acc_us += HAP_perf_get_time_us() - ht0;
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) {
        const uint32_t left = total_pairs - c * c_pairs;
        return left < c_pairs ? left : c_pairs;
    };

    // Prologue: stream chunk 0 via pure UDMA!
    auto pro_fn = [&](unsigned part, unsigned parts) {
        udma_descriptor *descs[64];
        uint32_t n_descs = 0;
        enqueue_weights_slice(0, 0, chunk_cp0(0), chunk_ncp(0), part, parts, part, descs, n_descs);
        for (uint32_t i = 0; i < n_descs; ++i) udma_wait(descs[i]);
    };
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        (*static_cast<decltype(pro_fn) *>(opaque))(part, parts);
    }, &pro_fn);
    uint64_t t_pro = HAP_perf_get_time_us();

    // Main 3-way overlapped pipeline: HMX(ch) || UDMA(ch+1) || Epilogue(ch-1)!
    for (uint32_t ch = 0; ch < n_chunks; ++ch) {
        const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
        const uint32_t cur_ncp = chunk_ncp(ch);
        auto pipe_step = [&](unsigned part, unsigned parts) {
            if (part == 0) {
                hmx_compute_slot(cur_s, cur_ncp * n_mats);
                return;
            }
            const unsigned w = part - 1, nw = parts - 1;
            udma_descriptor *descs[64];
            uint32_t n_descs = 0;
            if (ch + 1 < n_chunks) {
                enqueue_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1),
                                      w, nw, part, descs, n_descs);
            }
            if (ch > 0) {
                epilogue_slice(nxt_s, (ch - 1) % 3, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw);
            }
            for (uint32_t i = 0; i < n_descs; ++i) udma_wait(descs[i]);
        };
        if (pool_parts >= 2) {
            parallel_parts([](void *opaque, unsigned part, unsigned parts) {
                (*static_cast<decltype(pipe_step) *>(opaque))(part, parts);
            }, &pipe_step);
        } else {
            hmx_compute_slot(cur_s, cur_ncp * n_mats);
            epilogue_slice(cur_s, ch % 3, chunk_cp0(ch), cur_ncp, 0, 1);
            if (ch + 1 < n_chunks) {
                udma_descriptor *descs[64];
                uint32_t n_descs = 0;
                enqueue_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1),
                                      0, 1, 0, descs, n_descs);
                for (uint32_t i = 0; i < n_descs; ++i) udma_wait(descs[i]);
            }
        }
    }
    uint64_t t_pipe = HAP_perf_get_time_us();

    if (pool_parts >= 2) {
        const uint32_t last_s = (n_chunks - 1) & 1u;
        const uint32_t last_dw = (n_chunks - 1) % 3;
        auto ep_last = [&](unsigned part, unsigned parts) {
            epilogue_slice(last_s, last_dw, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts);
        };
        parallel_parts([](void *opaque, unsigned part, unsigned parts) {
            (*static_cast<decltype(ep_last) *>(opaque))(part, parts);
        }, &ep_last);
    }
    uint64_t t_end = HAP_perf_get_time_us();

    ddr_bypass_drop_panel_or_out(out, panel_out, M, N, out_stride);
    g_w8a8_stats = {t_act - t_start, t_pro - t_act, t_pipe - t_pro, t_end - t_pipe, hmx_acc_us};
    hmx_release();
    return true;
}

inline bool w8a8_can_run(int64_t M, int64_t N, int64_t K, bool is_glu) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K < 320 || K % 64) return false;
    const uint32_t n_mats = is_glu ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_wt_bias_aligned = (pair_wt_bytes + pair_bias_bytes + 2047u) & ~2047u;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * ((16u * pair_dw_bytes + 2047u) & ~2047u);
    if (act_bytes + da_bytes + dw_ring_total + 512 * 1024 > hmx_vtcm_bytes) return false;
    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total;
    return (rem / 2) >= n_mats * (pair_wt_bias_aligned + per_pair_out);
}

// Note: `q8_0_hmx_w8a8_rows` and `q8_0_hmx_w8a8_glu` are defined below `kq_hmx_w8a8_dispatch`
// so they reuse the non-destructive arena/OTF W8A8 engine with FWHT-32 (never mutating Decode rdata!).

// ============================================================================
// Native Hexagon v79/v81 K-Quant (Q4_K / Q5_K / Q6_K) INT8 W8A8 HMX Engine
// - Direct zero-inflation K-Quant panel -> W8A8 weight.b superblocks (2048 K/group)
// - Optional orthogonal Rudin-Shapiro FWHT-32 rotation (baked into pre-packed weights
//   for Q6_K and K>=4096 outlier-heavy layers like ffn_down / ssm_out)
// - Optional device-side pre-packed W8A8 cache arena (0xFFFE) with automatic
//   zero-RAM on-the-fly fallback when arena is absent or full (e.g. 15B/35B MoE)
// - Fused residual-add + lock-free per-thread row-stats epilogue & fast minimax GLU
// ============================================================================

static constexpr uint32_t k_kq_rs_xor_h_even[8] = {
    0x00000000u, 0xffff0000u, 0x00000000u, 0x0000ffffu,
    0x00000000u, 0xffff0000u, 0xffffffffu, 0xffff0000u,
};
static constexpr uint32_t k_kq_rs_xor_h_odd[8] = {
    0xffff0000u, 0x00000000u, 0xffff0000u, 0xffffffffu,
    0xffff0000u, 0x00000000u, 0x0000ffffu, 0x00000000u,
};
alignas(128) static constexpr float k_kq_rs_f32[32] = {
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
     1.f,  1.f,  1.f, -1.f, -1.f, -1.f,  1.f, -1.f,
     1.f,  1.f,  1.f, -1.f,  1.f,  1.f, -1.f,  1.f,
    -1.f, -1.f, -1.f,  1.f,  1.f,  1.f, -1.f,  1.f,
};

__attribute__((always_inline)) inline void kq_fwht_stage_quad_qf(
    HVX_VectorPair &p01, HVX_VectorPair &p23, int32_t b) {
    HVX_VectorPair t01 = Q6_W_vshuff_VVR(Q6_V_hi_W(p01), Q6_V_lo_W(p01), b);
    HVX_VectorPair t23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_lo_W(p23), b);
    HVX_Vector s01 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector d01 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t01), Q6_V_hi_W(t01));
    HVX_Vector s23 = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    HVX_Vector d23 = Q6_Vqf32_vsub_Vqf32Vqf32(Q6_V_lo_W(t23), Q6_V_hi_W(t23));
    p01 = Q6_W_vshuff_VVR(d01, s01, b);
    p23 = Q6_W_vshuff_VVR(d23, s23, b);
}

__attribute__((always_inline)) inline void kq_fwht32_quad_qf(
    HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3,
    HVX_Vector &y0, HVX_Vector &y1, HVX_Vector &y2, HVX_Vector &y3) {
    HVX_VectorPair p01 = Q6_W_vcombine_VV(v1, v0);
    HVX_VectorPair p23 = Q6_W_vcombine_VV(v3, v2);
    kq_fwht_stage_quad_qf(p01, p23, 4);
    kq_fwht_stage_quad_qf(p01, p23, 8);
    kq_fwht_stage_quad_qf(p01, p23, 16);
    kq_fwht_stage_quad_qf(p01, p23, 32);
    kq_fwht_stage_quad_qf(p01, p23, 64);
    y0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p01));
    y1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p01));
    y2 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p23));
    y3 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p23));
}

__attribute__((always_inline)) inline void kq_fwht32_s12_from_i16(
    HVX_Vector lo, HVX_Vector hi, HVX_Vector &lo_o, HVX_Vector &hi_o) {
    HVX_Vector s1 = Q6_Vh_vadd_VhVh(lo, hi), d1 = Q6_Vh_vsub_VhVh(lo, hi);
    HVX_VectorPair p = Q6_W_vshuff_VVR(d1, s1, 2);
    HVX_Vector s2 = Q6_Vh_vadd_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_Vector d2 = Q6_Vh_vsub_VhVh(Q6_V_lo_W(p), Q6_V_hi_W(p));
    HVX_VectorPair q = Q6_W_vshuff_VVR(d2, s2, 2);
    lo_o = Q6_V_lo_W(q);
    hi_o = Q6_V_hi_W(q);
}

__attribute__((always_inline)) inline void kq_fwht32_s345_store(
    HVX_Vector lo[8], HVX_Vector hi[8], HVX_Vector *__restrict dst,
    HVX_Vector &v_sum_w, HVX_Vector &v_l1_w, int shift) {
    auto bfly = [](HVX_Vector &a, HVX_Vector &b) {
        HVX_Vector x = a, y = b;
        a = Q6_Vh_vadd_VhVh(x, y);
        b = Q6_Vh_vsub_VhVh(x, y);
    };
    auto f8 = [&](HVX_Vector v[8]) {
#pragma unroll
        for (int p = 0; p < 8; p += 2) bfly(v[p], v[p + 1]);
#pragma unroll
        for (int p = 0; p < 8; p += 4) { bfly(v[p], v[p + 2]); bfly(v[p + 1], v[p + 3]); }
#pragma unroll
        for (int p = 0; p < 4; ++p) bfly(v[p], v[p + 4]);
    };
    f8(lo);
    f8(hi);
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_one_h = Q6_Vh_vsplat_R(1);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        HVX_Vector vh = (t & 1) ? Q6_Vh_vsub_VhVh(hi[t], v_one_h) : hi[t];
        HVX_Vector vl = (t & 1) ? Q6_Vh_vsub_VhVh(lo[t], v_one_h) : lo[t];
        HVX_Vector vw = Q6_Vb_vasr_VhVhR_rnd_sat(vh, vl, shift);
        dst[t] = vw;
        v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, vw, v_one_s8);
        v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(vw), v_one_s8);
    }
}

__attribute__((always_inline)) inline void kq_emit_scales_and_bias(
    HVX_Vector v_max_sf, float mult, HVX_Vector v_sum_w, HVX_Vector v_l1_w,
    float *dst_scales, HVX_Vector *bias_out) {
    const HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    const HVX_Vector v_p = Q6_Vw_vmax_VwVw(
        Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    const HVX_Vector v_rnd = Q6_Vw_vasr_VwR(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p), 1);
    const HVX_Vector v_ib = Q6_Vw_vsub_VwVw(
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd),
        Q6_Vw_vasl_VwR(v_sum_w, 7));
    const HVX_Vector v_pow2 = Q6_Vsf_equals_Vw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p));
    *reinterpret_cast<HVX_Vector *>(dst_scales) =
        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v_max_sf, hvx_f32(mult)), v_pow2);
    const HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    const HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

__attribute__((always_inline)) inline void kq_quantize_act_quad_finish(
    uint8_t *tile_row_base, float *d_a_out,
    const float *b0, const float *b1, const float *b2, const float *b3,
    uint32_t rg, uint32_t kt0, uint32_t n_kt,
    HVX_Vector mx0, HVX_Vector mx1, HVX_Vector mx2, HVX_Vector mx3) {
    mx0 = vmax_reduce_sf(mx0); mx1 = vmax_reduce_sf(mx1); mx2 = vmax_reduce_sf(mx2); mx3 = vmax_reduce_sf(mx3);
    auto lane0_f = [](HVX_Vector v) { int32_t bits = Q6_R_vextract_VR(v, 0); float x; memcpy(&x, &bits, 4); return x; };
    const float a0 = lane0_f(mx0), a1 = lane0_f(mx1), a2 = lane0_f(mx2), a3 = lane0_f(mx3);
    d_a_out[0] = a0 * (1.0f / 127.0f); d_a_out[1] = a1 * (1.0f / 127.0f);
    d_a_out[2] = a2 * (1.0f / 127.0f); d_a_out[3] = a3 * (1.0f / 127.0f);
    const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
    const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
    const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
    const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
    uint8_t *dst_base = tile_row_base + size_t(kt0) * ACT_TILE_BYTES;
    const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
    for (uint32_t kt = 0; kt + 1 < n_kt; kt += 2) {
        const uint32_t off = kt * 32;
        HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b0 + off + 32), inv0),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b0 + off + 0), inv0))));
        HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b1 + off + 32), inv1),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b1 + off + 0), inv1))));
        HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b2 + off + 32), inv2),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b2 + off + 0), inv2))));
        HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b3 + off + 32), inv3),
            Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b3 + off + 0), inv3))));
        HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
        HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
        HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 0) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
        reinterpret_cast<HVX_Vector *>(dst_base + size_t(kt + 1) * ACT_TILE_BYTES)[rg] =
            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
    }
}

template <bool UseFwht>
inline void kq_quantize_act_quad_vtcm(uint8_t *tile_row_base, float *d_a_out,
                                      float *b0, float *b1, float *b2, float *b3,
                                      uint32_t rg, uint32_t kt0, uint32_t n_kt) {
    const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
    if constexpr (UseFwht) {
        const HVX_Vector v_rs = *reinterpret_cast<const HVX_Vector *>(k_kq_rs_f32);
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            const uint32_t off = kt * 32;
            HVX_Vector y0, y1, y2, y3;
            kq_fwht32_quad_qf(
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b0 + off), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b1 + off), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b2 + off), v_rs),
                Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(b3 + off), v_rs),
                y0, y1, y2, y3);
            mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(y0, sign_mask));
            mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(y1, sign_mask));
            mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(y2, sign_mask));
            mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(y3, sign_mask));
            *reinterpret_cast<HVX_Vector *>(b0 + off) = y0;
            *reinterpret_cast<HVX_Vector *>(b1 + off) = y1;
            *reinterpret_cast<HVX_Vector *>(b2 + off) = y2;
            *reinterpret_cast<HVX_Vector *>(b3 + off) = y3;
        }
    } else {
        for (uint32_t kt = 0; kt < n_kt; ++kt) {
            const uint32_t off = kt * 32;
            mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b0 + off), sign_mask));
            mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b1 + off), sign_mask));
            mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b2 + off), sign_mask));
            mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(*reinterpret_cast<const HVX_Vector *>(b3 + off), sign_mask));
        }
    }
    kq_quantize_act_quad_finish(tile_row_base, d_a_out, b0, b1, b2, b3, rg, kt0, n_kt, mx0, mx1, mx2, mx3);
}

template <bool UseFwht>
__attribute__((noinline)) inline void kq_quantize_activations_all(
    const float *const *sources, bool contiguous, uint8_t *vtcm, uint8_t *vtcm_act, float *vtcm_da,
    uint32_t act_bytes, uint32_t da_bytes, int64_t M, int64_t K,
    uint32_t n_row_tiles_64, uint32_t n_k_tiles, uint32_t n_groups,
    uint32_t kg_tiles = KGROUP_TILES, bool src_fp16 = false) {
    const uint32_t kgroup_elems = kg_tiles * 32u;
    const uint32_t total_quads = n_row_tiles_64 * 16;
    // Fast direct FP16 UDMA path when src_fp16==true: 2x smaller UDMA & VTCM staging,
    // zero separate FP16->FP32 widen pass. For UseFwht==true, widens on-the-fly in registers
    // for exact 23-bit Vqf32 FWHT-32 + FP32 quantize (zero 10-bit Vqf16 cancellation on outliers);
    // for UseFwht==false, runs pure 64-wide FP16 amax + Vqf16->UINT8 quantize.
    if (src_fp16 && contiguous && ((n_k_tiles & 1u) == 0u) && ((kg_tiles & 1u) == 0u)) {
        const uint32_t quad_hf_bytes = uint32_t(4 * K * 2);
        const uint32_t quad_hf_aligned = (quad_hf_bytes + 2047u) & ~2047u;
        const uint32_t fgrp_bytes = UseFwht ? ((uint32_t(4 * kgroup_elems * 4) + 2047u) & ~2047u) : 0u;
        const uint32_t stage_hf_per_part = 2u * quad_hf_aligned + fgrp_bytes;
        const uint32_t stage_hf_total = pool_parts * stage_hf_per_part;
        if (quad_hf_bytes <= 0x00ffffffu && act_bytes + da_bytes + stage_hf_total <= hmx_vtcm_bytes) {
            const _Float16 *A_hf = reinterpret_cast<const _Float16 *>(sources[0]);
            const uint64_t total_in_bytes = uint64_t(M) * uint64_t(K) * 2u;
            const bool use_bypass = (total_in_bytes >= 2u * 1024u * 1024u) || ddr_bypass_is_clean(A_hf, total_in_bytes);
            if (use_bypass) ddr_bypass_flush_if_needed(A_hf, total_in_bytes);
            uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_hf_total;
            auto worker_hf = [&](unsigned part, unsigned parts) {
                const uint32_t q_begin = total_quads * part / parts;
                const uint32_t q_end = total_quads * (part + 1) / parts;
                if (q_begin >= q_end) return;
                uint8_t *sbuf[2] = { sbase + part * stage_hf_per_part, sbase + part * stage_hf_per_part + quad_hf_aligned };
                float *fbuf = reinterpret_cast<float *>(sbuf[1] + quad_hf_aligned);
                (void)fbuf;
                udma_ring &ring = g_w8a8_udma_rings[part];
                auto issue = [&](uint32_t q, int b) {
                    return udma_push_contig_v81(ring, A_hf + int64_t(q) * 4 * K, sbuf[b], quad_hf_bytes, use_bypass);
                };
                const HVX_Vector v_abs_hf = Q6_Vh_vsplat_R(0x7fff);
                const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
                const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
                const HVX_Vector v_rs = *reinterpret_cast<const HVX_Vector *>(k_kq_rs_f32);
                (void)v_abs_hf; (void)v_zp_u8; (void)v_min_u8; (void)sign_mask; (void)v_rs;
                auto hmax_hf = [](HVX_Vector v) __attribute__((always_inline)) -> float {
                    for (int s = 64; s >= 2; s >>= 1) v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, s));
                    const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(v)), 0);
                    float f; memcpy(&f, &bits, 4);
                    return f;
                };
                auto splat_hf = [](float x) __attribute__((always_inline)) -> HVX_Vector {
                    const HVX_Vector vf = hvx_f32(x);
                    return Q6_Vhf_vcvt_VsfVsf(vf, vf);
                };
                udma_descriptor *pend[2] = {nullptr, nullptr};
                pend[0] = issue(q_begin, 0);
                for (uint32_t q = q_begin; q < q_end; ++q) {
                    const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
                    if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
                    udma_wait(pend[cur]);
                    const uint32_t rt = q >> 4, rg = q & 15;
                    const int64_t r0 = int64_t(q) * 4;
                    _Float16 *base = reinterpret_cast<_Float16 *>(sbuf[cur]);
                    uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                    for (uint32_t g = 0; g < n_groups; ++g) {
                        const uint32_t kt0 = g * kg_tiles;
                        const uint32_t n_kt = (kt0 + kg_tiles <= n_k_tiles) ? kg_tiles : (n_k_tiles - kt0);
                        const uint32_t n_vec64 = n_kt >> 1;
                        const uint32_t k0 = kt0 * 32;
                        const HVX_Vector *b0 = reinterpret_cast<const HVX_Vector *>(base + 0 * K + k0);
                        const HVX_Vector *b1 = reinterpret_cast<const HVX_Vector *>(base + 1 * K + k0);
                        const HVX_Vector *b2 = reinterpret_cast<const HVX_Vector *>(base + 2 * K + k0);
                        const HVX_Vector *b3 = reinterpret_cast<const HVX_Vector *>(base + 3 * K + k0);
                        if constexpr (UseFwht) {
                            float *f0 = fbuf + 0u * kgroup_elems;
                            float *f1 = fbuf + 1u * kgroup_elems;
                            float *f2 = fbuf + 2u * kgroup_elems;
                            float *f3 = fbuf + 3u * kgroup_elems;
                            HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
                            for (uint32_t v = 0; v < n_vec64; ++v) {
                                const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b0[v]));
                                const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b1[v]));
                                const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b2[v]));
                                const HVX_VectorPair w3 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b3[v]));
                                const uint32_t off0 = (2u * v) * 32u, off1 = off0 + 32u;
                                HVX_Vector y0, y1, y2, y3;
                                kq_fwht32_quad_qf(
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w0), v_rs),
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w1), v_rs),
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w2), v_rs),
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w3), v_rs),
                                    y0, y1, y2, y3);
                                mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(y0, sign_mask));
                                mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(y1, sign_mask));
                                mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(y2, sign_mask));
                                mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(y3, sign_mask));
                                *reinterpret_cast<HVX_Vector *>(f0 + off0) = y0;
                                *reinterpret_cast<HVX_Vector *>(f1 + off0) = y1;
                                *reinterpret_cast<HVX_Vector *>(f2 + off0) = y2;
                                *reinterpret_cast<HVX_Vector *>(f3 + off0) = y3;
                                kq_fwht32_quad_qf(
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w0), v_rs),
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w1), v_rs),
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w2), v_rs),
                                    Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w3), v_rs),
                                    y0, y1, y2, y3);
                                mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(y0, sign_mask));
                                mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(y1, sign_mask));
                                mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(y2, sign_mask));
                                mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(y3, sign_mask));
                                *reinterpret_cast<HVX_Vector *>(f0 + off1) = y0;
                                *reinterpret_cast<HVX_Vector *>(f1 + off1) = y1;
                                *reinterpret_cast<HVX_Vector *>(f2 + off1) = y2;
                                *reinterpret_cast<HVX_Vector *>(f3 + off1) = y3;
                            }
                            kq_quantize_act_quad_finish(tile_row_base, vtcm_da + size_t(g) * M + r0,
                                                        f0, f1, f2, f3, rg, kt0, n_kt, mx0, mx1, mx2, mx3);
                        } else {
                            HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
                            for (uint32_t v = 0; v < n_vec64; ++v) {
                                mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b0[v], v_abs_hf));
                                mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b1[v], v_abs_hf));
                                mx2 = Q6_Vhf_vmax_VhfVhf(mx2, Q6_V_vand_VV(b2[v], v_abs_hf));
                                mx3 = Q6_Vhf_vmax_VhfVhf(mx3, Q6_V_vand_VV(b3[v], v_abs_hf));
                            }
                            const float a0 = hmax_hf(mx0), a1 = hmax_hf(mx1), a2 = hmax_hf(mx2), a3 = hmax_hf(mx3);
                            constexpr float da_mult = 1.0f / 127.0f;
                            float *da = vtcm_da + size_t(g) * M + r0;
                            da[0] = a0 * da_mult; da[1] = a1 * da_mult;
                            da[2] = a2 * da_mult; da[3] = a3 * da_mult;
                            uint8_t *dst_base = tile_row_base + size_t(kt0) * ACT_TILE_BYTES;
                            if (a0 >= 0.01f && a1 >= 0.01f && a2 >= 0.01f && a3 >= 0.01f) {
                                const HVX_Vector iv0 = splat_hf(127.0f / a0), iv1 = splat_hf(127.0f / a1);
                                const HVX_Vector iv2 = splat_hf(127.0f / a2), iv3 = splat_hf(127.0f / a3);
                                for (uint32_t v = 0; v < n_vec64; ++v) {
                                    const HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b0[v], iv0));
                                    const HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b1[v], iv1));
                                    const HVX_Vector hf2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b2[v], iv2));
                                    const HVX_Vector hf3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b3[v], iv3));
                                    const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                                    const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                                    const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                                }
                            } else {
                                const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
                                const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
                                const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
                                const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
                                for (uint32_t v = 0; v < n_vec64; ++v) {
                                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b0[v]));
                                    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b1[v]));
                                    const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b2[v]));
                                    const HVX_VectorPair w3 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b3[v]));
                                    const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w0), inv0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w0), inv0))));
                                    const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w1), inv1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w1), inv1))));
                                    const HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w2), inv2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w2), inv2))));
                                    const HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w3), inv3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w3), inv3))));
                                    const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                                    const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                                    const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                                }
                            }
                        }
                    }
                }
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker_hf) *>(o))(p, ps); }, &worker_hf);
            return;
        }
    }
    const uint32_t quad_bytes = uint32_t(4 * K * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    const bool use_udma = contiguous && (quad_bytes <= 0x00ffffffu)
                          && (act_bytes + da_bytes + stage_total <= hmx_vtcm_bytes);
    if (use_udma) {
        const float *A = sources[0];
        const uint32_t quad_in_bytes = src_fp16 ? (quad_bytes >> 1) : quad_bytes;
        const uint64_t total_in_bytes = uint64_t(M) * uint64_t(K) * (src_fp16 ? 2u : 4u);
        // For >= 2 MiB activations (or clean FP16 DDR-bypass producers), unlock 129 GB/s src_bypass=true UDMA.
        const bool use_bypass = (total_in_bytes >= 2u * 1024u * 1024u)
                                || (src_fp16 && ddr_bypass_is_clean(A, total_in_bytes));
        if (use_bypass)
            ddr_bypass_flush_if_needed(A, total_in_bytes);
        uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
        const uint8_t *A_u8 = reinterpret_cast<const uint8_t *>(A);
        const uint32_t stage_in_off = src_fp16 ? quad_in_bytes : 0u;
        const uint32_t n_vh = uint32_t((4 * K) / 64);
        auto worker = [&](unsigned part, unsigned parts) {
            const uint32_t q_begin = total_quads * part / parts;
            const uint32_t q_end = total_quads * (part + 1) / parts;
            if (q_begin >= q_end) return;
            uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
            udma_ring &ring = g_w8a8_udma_rings[part];
            auto issue = [&](uint32_t q, int b) {
                return udma_push_contig_v81(ring, A_u8 + size_t(q) * quad_in_bytes, sbuf[b] + stage_in_off, quad_in_bytes, use_bypass);
            };
            udma_descriptor *pend[2] = {nullptr, nullptr};
            pend[0] = issue(q_begin, 0);
            for (uint32_t q = q_begin; q < q_end; ++q) {
                const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
                if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
                udma_wait(pend[cur]);
                if (src_fp16) {
                    const HVX_Vector *h_in = reinterpret_cast<const HVX_Vector *>(sbuf[cur] + stage_in_off);
                    HVX_Vector *f_out = reinterpret_cast<HVX_Vector *>(sbuf[cur]);
                    for (uint32_t i = 0; i < n_vh; ++i) {
                        const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(h_in[i]));
                        f_out[2 * i + 0] = Q6_V_lo_W(w);
                        f_out[2 * i + 1] = Q6_V_hi_W(w);
                    }
                }
                const uint32_t rt = q >> 4, rg = q & 15;
                const int64_t r0 = int64_t(q) * 4;
                float *base = reinterpret_cast<float *>(sbuf[cur]);
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t kt0 = g * kg_tiles;
                    const uint32_t n_kt = (kt0 + kg_tiles <= n_k_tiles) ? kg_tiles : (n_k_tiles - kt0);
                    const uint32_t k0 = kt0 * 32;
                    kq_quantize_act_quad_vtcm<UseFwht>(tile_row_base, vtcm_da + size_t(g) * M + r0,
                        base + 0 * K + k0, base + 1 * K + k0, base + 2 * K + k0, base + 3 * K + k0,
                        rg, kt0, n_kt);
                }
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    } else {
        // Large-K or non-contiguous fallback: stage one group (<= min(K, kgroup_elems)) per quad into VTCM (100% L2-coherent).
        if (src_fp16 && contiguous)
            ddr_bypass_ensure_hvx_readable(sources[0], uint64_t(M) * uint64_t(K) * 2u);
        const uint32_t max_grp_k = uint32_t(K < int64_t(kgroup_elems) ? K : int64_t(kgroup_elems));
        const uint32_t grp_quad_aligned = (4 * max_grp_k * 4 + 2047u) & ~2047u;
        uint8_t *sbase = vtcm + hmx_vtcm_bytes - pool_parts * grp_quad_aligned;
        const _Float16 *A_hf = reinterpret_cast<const _Float16 *>(sources[0]);
        auto worker = [&](unsigned part, unsigned parts) {
            const uint32_t q_begin = total_quads * part / parts;
            const uint32_t q_end = total_quads * (part + 1) / parts;
            float *sb = reinterpret_cast<float *>(sbase + part * grp_quad_aligned);
            for (uint32_t q = q_begin; q < q_end; ++q) {
                const uint32_t rt = q >> 4, rg = q & 15;
                const int64_t r0 = int64_t(q) * 4;
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t kt0 = g * kg_tiles;
                    const uint32_t n_kt = (kt0 + kg_tiles <= n_k_tiles) ? kg_tiles : (n_k_tiles - kt0);
                    const uint32_t k0 = kt0 * 32;
                    const uint32_t k_cnt = n_kt * 32;
                    if (src_fp16 && contiguous) {
                        for (int r = 0; r < 4; ++r) {
                            const HVX_UVector *hs = reinterpret_cast<const HVX_UVector *>(A_hf + (r0 + r) * K + k0);
                            HVX_Vector *fd = reinterpret_cast<HVX_Vector *>(sb + r * k_cnt);
                            for (uint32_t i = 0; i < k_cnt / 64; ++i) {
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(hs[i]));
                                fd[2 * i + 0] = Q6_V_lo_W(w);
                                fd[2 * i + 1] = Q6_V_hi_W(w);
                            }
                        }
                    } else {
                        for (int r = 0; r < 4; ++r) memcpy(sb + r * k_cnt, sources[r0 + r] + k0, k_cnt * 4);
                    }
                    kq_quantize_act_quad_vtcm<UseFwht>(tile_row_base, vtcm_da + size_t(g) * M + r0,
                        sb + 0 * k_cnt, sb + 1 * k_cnt, sb + 2 * k_cnt, sb + 3 * k_cnt,
                        rg, kt0, n_kt);
                }
            }
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    }
}

// Fast FP16 pre-FWHT activation quantizer (consumes mlp_gate_up's compact FP16+FWHT DDR buffer):
// 2x smaller 1D UDMA reads (dst_bypass=1 clean -> 0 FLUSH_ALL!), 64-wide FP16 absmax, zero FWHT!
__attribute__((noinline)) inline bool kq_quantize_activations_fp16_prefwht(
    const _Float16 *A_hf, uint8_t *vtcm, uint8_t *vtcm_act, float *vtcm_da,
    uint32_t act_bytes, uint32_t da_bytes, int64_t M, int64_t K,
    uint32_t n_row_tiles_64, uint32_t n_k_tiles, uint32_t n_groups) {
    const uint32_t total_quads = n_row_tiles_64 * 16;
    const uint32_t quad_bytes = uint32_t(4 * K * 2);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + stage_total > hmx_vtcm_bytes)
        return false;
    ddr_bypass_flush_if_needed(A_hf, uint64_t(M) * uint64_t(K) * 2u);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) {
            return udma_push_contig_v81(ring, A_hf + int64_t(q) * 4 * K, sbuf[b], quad_bytes, true);
        };
        const HVX_Vector v_abs_hf = Q6_Vh_vsplat_R(0x7fff);
        const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
        auto hmax_hf = [](HVX_Vector v) -> float {
            for (int s = 64; s >= 2; s >>= 1) v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, s));
            const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(v)), 0);
            float f; memcpy(&f, &bits, 4);
            return f;
        };
        auto splat_hf = [](float x) -> HVX_Vector {
            const HVX_Vector vf = hvx_f32(x);
            return Q6_Vhf_vcvt_VsfVsf(vf, vf);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            const _Float16 *base = reinterpret_cast<const _Float16 *>(sbuf[cur]);
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint32_t kt0 = g * KGROUP_TILES;
                const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                const uint32_t n_vec64 = n_kt >> 1;
                const uint32_t k0 = kt0 * 32;
                const HVX_Vector *b0 = reinterpret_cast<const HVX_Vector *>(base + 0 * K + k0);
                const HVX_Vector *b1 = reinterpret_cast<const HVX_Vector *>(base + 1 * K + k0);
                const HVX_Vector *b2 = reinterpret_cast<const HVX_Vector *>(base + 2 * K + k0);
                const HVX_Vector *b3 = reinterpret_cast<const HVX_Vector *>(base + 3 * K + k0);
                HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
                for (uint32_t v = 0; v < n_vec64; ++v) {
                    mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b0[v], v_abs_hf));
                    mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b1[v], v_abs_hf));
                    mx2 = Q6_Vhf_vmax_VhfVhf(mx2, Q6_V_vand_VV(b2[v], v_abs_hf));
                    mx3 = Q6_Vhf_vmax_VhfVhf(mx3, Q6_V_vand_VV(b3[v], v_abs_hf));
                }
                const float a0 = hmax_hf(mx0), a1 = hmax_hf(mx1), a2 = hmax_hf(mx2), a3 = hmax_hf(mx3);
                float *da = vtcm_da + size_t(g) * M + r0;
                da[0] = a0 * (4.0f / 127.0f); da[1] = a1 * (4.0f / 127.0f);
                da[2] = a2 * (4.0f / 127.0f); da[3] = a3 * (4.0f / 127.0f);
                uint8_t *dst_base = tile_row_base + size_t(kt0) * ACT_TILE_BYTES;
                if (a0 >= 0.01f && a1 >= 0.01f && a2 >= 0.01f && a3 >= 0.01f) {
                    const HVX_Vector iv0 = splat_hf(127.0f / a0), iv1 = splat_hf(127.0f / a1);
                    const HVX_Vector iv2 = splat_hf(127.0f / a2), iv3 = splat_hf(127.0f / a3);
                    for (uint32_t v = 0; v < n_vec64; ++v) {
                        const HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b0[v], iv0));
                        const HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b1[v], iv1));
                        const HVX_Vector hf2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b2[v], iv2));
                        const HVX_Vector hf3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b3[v], iv3));
                        const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                        const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                        const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                    }
                } else {
                    const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
                    const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
                    const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
                    const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
                    for (uint32_t v = 0; v < n_vec64; ++v) {
                        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b0[v]));
                        const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b1[v]));
                        const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b2[v]));
                        const HVX_VectorPair w3 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b3[v]));
                        const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w0), inv0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w0), inv0))));
                        const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w1), inv1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w1), inv1))));
                        const HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w2), inv2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w2), inv2))));
                        const HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w3), inv3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w3), inv3))));
                        const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                        const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                        const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                    }
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    return true;
}

struct kq_w8a8_act_cache_t {
    uint64_t gen;
    const float *src0;
    int64_t M, K;
    bool fwht;
    uint32_t sig;
    bool valid;
};
inline kq_w8a8_act_cache_t g_kq_act_cache = {};

inline uint32_t kq_act_quick_sig(const float *const *sources, int64_t M, int64_t K) {
    uint32_t h = 2166136261u;
    auto mix = [&](float f) {
        uint32_t b;
        memcpy(&b, &f, 4);
        h = (h ^ b) * 16777619u;
    };
    const int64_t r1 = M >> 1, r2 = M - 1;
    mix(sources[0][0]); mix(sources[0][K >> 1]); mix(sources[0][K - 1]);
    mix(sources[r1][0]); mix(sources[r1][K >> 1]); mix(sources[r1][K - 1]);
    mix(sources[r2][0]); mix(sources[r2][K >> 1]); mix(sources[r2][K - 1]);
    return h;
}

template <bool UseFwht>
__attribute__((always_inline)) inline void kq_asym_q6_emit_vec(
    HVX_Vector q_u8, HVX_Vector alpha_h, HVX_Vector beta_h, int v,
    HVX_Vector *__restrict dst, HVX_Vector &v_sum_w, HVX_Vector &v_l1_w,
    HVX_Vector fwht_lo[8], HVX_Vector fwht_hi[8]) {
    const HVX_Vector v_one_s8 = Q6_Vb_vsplat_R(1);
    const HVX_VectorPair vp = Q6_Wh_vmpy_VbVb(q_u8, v_one_s8);
    const HVX_Vector pe = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_lo_W(vp), alpha_h);
    const HVX_Vector po = Q6_Vh_vmpyiacc_VhVhVh(beta_h, Q6_V_hi_W(vp), alpha_h);
    if constexpr (!UseFwht) {
        const HVX_Vector vw = Q6_Vb_vasr_VhVhR_rnd_sat(po, pe, 6);
        dst[v] = vw;
        v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, vw, v_one_s8);
        v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(vw), v_one_s8);
    } else {
        const HVX_Vector vr = Q6_Vh_vsplat_R((v & 1) ? 3 : 4);
        const HVX_Vector xe = Q6_V_vsplat_R(k_kq_rs_xor_h_even[v]);
        const HVX_Vector xo = Q6_V_vsplat_R(k_kq_rs_xor_h_odd[v]);
        HVX_Vector lo = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(pe, vr), 3);
        HVX_Vector hi = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(po, vr), 3);
        lo = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(lo, xe), xe);
        hi = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(hi, xo), xo);
        kq_fwht32_s12_from_i16(lo, hi, fwht_lo[v], fwht_hi[v]);
    }
}

template <kq_encoding F, bool UseFwht, bool I8Layout = false>
__attribute__((noinline)) inline void rescale_q45k_superblock_vtcm(
    const unsigned char *__restrict panel_units, uint32_t n_units,
    uint8_t *__restrict dst_wt, size_t dst_tile_stride,
    float *__restrict dst_scales, HVX_Vector *__restrict bias_out) {
    using fmt = kq_format<F>;
    constexpr float qmax_val = (F == kq_encoding::q5_k) ? 31.0f : 15.0f;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    const HVX_Vector v_qmax = hvx_f32(qmax_val);
    HVX_Vector v_wmax = Q6_V_vzero();
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *hdr = panel_units + size_t(u) * fmt::unit_bytes + fmt::header;
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_load(hdr));
        const HVX_Vector d_sf = Q6_V_lo_W(dm), dmin_sf = Q6_V_hi_W(dm);
        const kq_scale_bytes sb = kq_scales(hdr);
        HVX_Vector sc[4], mn[4];
        for (int half = 0; half < 2; ++half) {
            kq_bytes_to_words(half ? sb.sc_hi : sb.sc_lo, sc);
            kq_bytes_to_words(half ? sb.m_hi : sb.m_lo, mn);
            for (int g = 0; g < 4; ++g) {
                const HVX_Vector s = Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[g]));
                const HVX_Vector o = Q6_Vsf_vmpy_VsfVsf(dmin_sf, Q6_Vsf_equals_Vw(mn[g]));
                const HVX_Vector hi = Q6_V_vand_VV(Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(s, v_qmax), o), abs_mask);
                const HVX_Vector lo = Q6_V_vand_VV(o, abs_mask);
                v_wmax = Q6_Vsf_vmax_VsfVsf(v_wmax, Q6_Vsf_vmax_VsfVsf(lo, hi));
            }
        }
    }
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_wmax, hvx_f32(1e-30f));
    const HVX_Vector v_scale_q6 = Q6_V_vmux_QVV(
        q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_wmax), hvx_f32(8128.0f)), Q6_V_vzero());
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector sign_bit = Q6_V_vsplat_R(int32_t(0x80000000u));
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15), bit16 = Q6_Vb_vsplat_R(16);
    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto to_dup_h = [&](HVX_Vector x_sf) -> HVX_Vector {
        const HVX_Vector wi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(x_sf, magic), magic_i);
        return Q6_Vh_vshuffe_VhVh(wi, wi);
    };
#pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *unit = panel_units + size_t(u) * fmt::unit_bytes;
        const unsigned char *hdr = unit + fmt::header;
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_load(hdr));
        const HVX_Vector d_q6 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(dm), v_scale_q6));
        const HVX_Vector ndmin_q6 = Q6_Vsf_equals_Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_vxor_VV(Q6_V_hi_W(dm), sign_bit), v_scale_q6));
        const kq_scale_bytes sb = kq_scales(hdr);
        for (int half = 0; half < 2; ++half) {
            HVX_Vector sc[4], mn[4];
            kq_bytes_to_words(half ? sb.sc_hi : sb.sc_lo, sc);
            kq_bytes_to_words(half ? sb.m_hi : sb.m_lo, mn);
            for (int lt = 0; lt < 2; ++lt) {
                const int pair_idx = half * 2 + lt;
                const HVX_Vector aa = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_q6, Q6_Vsf_equals_Vw(sc[2 * lt + 0]))));
                const HVX_Vector ba = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ndmin_q6, Q6_Vsf_equals_Vw(mn[2 * lt + 0]))));
                const HVX_Vector ab = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(d_q6, Q6_Vsf_equals_Vw(sc[2 * lt + 1]))));
                const HVX_Vector bb = to_dup_h(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ndmin_q6, Q6_Vsf_equals_Vw(mn[2 * lt + 1]))));
                const auto *src = reinterpret_cast<const HVX_UVector *>(unit + pair_idx * 1024);
                const auto *qh_src = reinterpret_cast<const HVX_UVector *>(unit + 4096 + pair_idx * 256);
                auto *dst_a = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 8 + pair_idx * 2 + 0) * dst_tile_stride);
                auto *dst_b = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 8 + pair_idx * 2 + 1) * dst_tile_stride);
                HVX_Vector fa_lo[8], fa_hi[8], fb_lo[8], fb_hi[8];
                HVX_Vector qh_cur = Q6_V_vzero();
                for (int v = 0; v < 8; ++v) {
                    const HVX_Vector n = (I8Layout && F == kq_encoding::q4_k) ? src[v] : q8_panel_to_wb(src[v]);
                    HVX_Vector lo_b = Q6_V_vand_VV(n, m15);
                    HVX_Vector hi_b = Q6_Vub_vlsr_VubR(n, 4);
                    if constexpr (F == kq_encoding::q5_k) {
                        if ((v & 3) == 0) qh_cur = q8_panel_to_wb(qh_src[v >> 2]);
                        const int sh = 2 * (v & 3);
                        const HVX_Vector qh_s = (sh == 0) ? qh_cur : Q6_Vub_vlsr_VubR(qh_cur, sh);
                        lo_b = Q6_V_vor_VV(lo_b, Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_s, 4), bit16));
                        hi_b = Q6_V_vor_VV(hi_b, Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_s, 3), bit16));
                    }
                    kq_asym_q6_emit_vec<UseFwht>(lo_b, aa, ba, v, dst_a, v_sum_w, v_l1_w, fa_lo, fa_hi);
                    kq_asym_q6_emit_vec<UseFwht>(hi_b, ab, bb, v, dst_b, v_sum_w, v_l1_w, fb_lo, fb_hi);
                }
                if constexpr (UseFwht) {
                    kq_fwht32_s345_store(fa_lo, fa_hi, dst_a, v_sum_w, v_l1_w, 6);
                    kq_fwht32_s345_store(fb_lo, fb_hi, dst_b, v_sum_w, v_l1_w, 6);
                }
            }
        }
    }
    kq_emit_scales_and_bias(v_wmax, UseFwht ? (0.25f / 127.0f) : (1.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}

template <bool UseFwht, bool I8Layout = false>
__attribute__((noinline)) inline void rescale_q6k_superblock_vtcm(
    const unsigned char *__restrict panel_units, uint32_t n_units,
    uint8_t *__restrict dst_wt, size_t dst_tile_stride,
    float *__restrict dst_scales, HVX_Vector *__restrict bias_out) {
    using fmt = kq_format<kq_encoding::q6_k>;
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max_dsc = Q6_V_vzero();
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *unit = panel_units + size_t(u) * fmt::unit_bytes;
        const HVX_VectorPair d_pair = Q6_Wsf_vcvt_Vhf(kq_load(unit + 13312));
        for (int b = 0; b < 2; ++b) {
            const HVX_Vector d_sf = b ? Q6_V_hi_W(d_pair) : Q6_V_lo_W(d_pair);
            const unsigned char *block = unit + b * 6656;
            for (int t = 0; t < 4; ++t) {
                HVX_Vector sc[4];
                kq_sbytes_to_words(kq_load(block + 6144 + t * 128), sc);
                for (int j = 0; j < 4; ++j) {
                    const HVX_Vector dsc = Q6_V_vand_VV(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[j])), abs_mask);
                    v_max_dsc = Q6_Vsf_vmax_VsfVsf(v_max_dsc, dsc);
                }
            }
        }
    }
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_max_dsc, hvx_f32(1e-30f));
    const HVX_Vector v_inv127 = Q6_V_vmux_QVV(
        q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_max_dsc), hvx_f32(127.0f)), Q6_V_vzero());
    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15), m48 = Q6_Vb_vsplat_R(48), sign80 = Q6_Vb_vsplat_R(0x80);
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1), v_neg1_h = Q6_Vh_vsplat_R(-1);
    const HVX_VectorPair vp_tie = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);
    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto to_mb4 = [&](HVX_Vector dsc_sf) -> HVX_Vector {
        const HVX_Vector mi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(dsc_sf, v_inv127), magic), magic_i);
        const HVX_Vector mh = Q6_Vh_vpacke_VwVw(mi, mi);
        return Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(mh, mh)));
    };
#pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t u = 0; u < n_units; ++u) {
        const unsigned char *unit = panel_units + size_t(u) * fmt::unit_bytes;
        const HVX_VectorPair d_pair = Q6_Wsf_vcvt_Vhf(kq_load(unit + 13312));
        for (int b = 0; b < 2; ++b) {
            const HVX_Vector d_sf = b ? Q6_V_hi_W(d_pair) : Q6_V_lo_W(d_pair);
            const unsigned char *block = unit + b * 6656;
            for (int t = 0; t < 4; ++t) {
                HVX_Vector sc[4];
                kq_sbytes_to_words(kq_load(block + 6144 + t * 128), sc);
                const HVX_Vector mb0 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[0])));
                const HVX_Vector mb1 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[1])));
                const HVX_Vector mb2 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[2])));
                const HVX_Vector mb3 = to_mb4(Q6_Vsf_vmpy_VsfVsf(d_sf, Q6_Vsf_equals_Vw(sc[3])));
                const auto *ql = reinterpret_cast<const HVX_UVector *>(block + t * 1024);
                const auto *qh = reinterpret_cast<const HVX_UVector *>(block + 4096 + t * 512);
                auto *dst_a = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 16 + b * 8 + 2 * t + 0) * dst_tile_stride);
                auto *dst_b = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(u * 16 + b * 8 + 2 * t + 1) * dst_tile_stride);
                HVX_Vector fa_lo[8], fa_hi[8], fb_lo[8], fb_hi[8];
                HVX_Vector qh_cur = Q6_V_vzero();
                for (int v = 0; v < 8; ++v) {
                    if ((v & 1) == 0) qh_cur = I8Layout ? qh[v >> 1] : q8_panel_to_wb(qh[v >> 1]);
                    const HVX_Vector n = I8Layout ? ql[v] : q8_panel_to_wb(ql[v]);
                    HVX_Vector q_lo, q_hi;
                    if ((v & 1) == 0) {
                        q_lo = Q6_V_vor_VV(Q6_V_vand_VV(n, m15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_cur, 4), m48));
                        q_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(qh_cur, 2), m48));
                    } else {
                        q_lo = Q6_V_vor_VV(Q6_V_vand_VV(n, m15), Q6_V_vand_VV(qh_cur, m48));
                        q_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh_cur, 2), m48));
                    }
                    const HVX_Vector qs0 = Q6_V_vxor_VV(Q6_Vh_vasl_VhR(q_lo, 2), sign80);
                    const HVX_Vector qs1 = Q6_V_vxor_VV(Q6_Vh_vasl_VhR(q_hi, 2), sign80);
                    const HVX_Vector ma = (v < 4) ? mb0 : mb1;
                    const HVX_Vector mb = (v < 4) ? mb2 : mb3;
                    const HVX_VectorPair p0 = (v & 1) ? Q6_Wh_vmpyacc_WhVbVb(vp_tie, qs0, ma) : Q6_Wh_vmpy_VbVb(qs0, ma);
                    const HVX_VectorPair p1 = (v & 1) ? Q6_Wh_vmpyacc_WhVbVb(vp_tie, qs1, mb) : Q6_Wh_vmpy_VbVb(qs1, mb);
                    if constexpr (!UseFwht) {
                        const HVX_Vector w0 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p0), Q6_V_lo_W(p0), 7);
                        const HVX_Vector w1 = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(p1), Q6_V_lo_W(p1), 7);
                        dst_a[v] = w0;
                        dst_b[v] = w1;
                        v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, w0, v_ones), w1, v_ones);
                        v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(w0), v_ones), Q6_Vb_vabs_Vb(w1), v_ones);
                    } else {
                        const HVX_Vector vr = Q6_Vh_vsplat_R((v & 1) ? 7 : 8);
                        const HVX_Vector xe = Q6_V_vsplat_R(k_kq_rs_xor_h_even[v]);
                        const HVX_Vector xo = Q6_V_vsplat_R(k_kq_rs_xor_h_odd[v]);
                        HVX_Vector l0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(p0), vr), 4);
                        HVX_Vector h0 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(p0), vr), 4);
                        l0 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(l0, xe), xe);
                        h0 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(h0, xo), xo);
                        kq_fwht32_s12_from_i16(l0, h0, fa_lo[v], fa_hi[v]);
                        HVX_Vector l1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(p1), vr), 4);
                        HVX_Vector h1 = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(p1), vr), 4);
                        l1 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(l1, xe), xe);
                        h1 = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(h1, xo), xo);
                        kq_fwht32_s12_from_i16(l1, h1, fb_lo[v], fb_hi[v]);
                    }
                }
                if constexpr (UseFwht) {
                    kq_fwht32_s345_store(fa_lo, fa_hi, dst_a, v_sum_w, v_l1_w, 6);
                    kq_fwht32_s345_store(fb_lo, fb_hi, dst_b, v_sum_w, v_l1_w, 6);
                }
            }
        }
    }
    kq_emit_scales_and_bias(v_max_dsc, UseFwht ? (8.0f / 127.0f) : (32.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}

template <bool UseFwht>
__attribute__((noinline)) inline void rescale_q8_0_superblock_vtcm(
    const unsigned char *__restrict panel_pairs, uint32_t n_pairs,
    uint8_t *__restrict dst_wt, size_t dst_tile_stride,
    float *__restrict dst_scales, HVX_Vector *__restrict bias_out) {
    const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
    HVX_Vector v_max_d0 = Q6_V_vzero(), v_max_d1 = Q6_V_vzero();
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(panel_pairs + p * q8_0_pair_bytes + 2048));
        v_max_d0 = Q6_Vsf_vmax_VsfVsf(v_max_d0, Q6_V_vand_VV(Q6_V_lo_W(d), abs_mask));
        v_max_d1 = Q6_Vsf_vmax_VsfVsf(v_max_d1, Q6_V_vand_VV(Q6_V_hi_W(d), abs_mask));
    }
    const HVX_Vector v_max_sf = Q6_Vsf_vmax_VsfVsf(v_max_d0, v_max_d1);
    const HVX_VectorPred q_pos = Q6_Q_vcmp_gt_VsfVsf(v_max_sf, hvx_f32(1e-30f));
    const HVX_Vector v_inv127 = Q6_V_vmux_QVV(q_pos, Q6_Vsf_vmpy_VsfVsf(hvx_reciprocal(v_max_sf), hvx_f32(127.0f)), Q6_V_vzero());

    const HVX_Vector magic = hvx_f32(12582912.0f), magic_i = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1), v_neg1_h = Q6_Vh_vsplat_R(-1);
    const HVX_VectorPair vp_tie = Q6_W_vcombine_VV(v_neg1_h, v_neg1_h);

    HVX_Vector v_sum_w = Q6_V_vzero(), v_l1_w = Q6_V_vzero();
    auto scale_to_mb4 = [&](HVX_Vector d_sf) -> HVX_Vector {
        const HVX_Vector mi = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d_sf, v_inv127), magic), magic_i);
        const HVX_Vector mh = Q6_Vh_vpacke_VwVw(mi, mi);
        return Q6_Vh_vshuff_Vh(Q6_Vb_vshuff_Vb(Q6_Vb_vpacke_VhVh(mh, mh)));
    };

#pragma clang loop pipeline(disable) unroll(disable)
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const unsigned char *pair_ptr = panel_pairs + p * q8_0_pair_bytes;
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(*reinterpret_cast<const HVX_UVector *>(pair_ptr + 2048));
        const HVX_Vector mb[2] = {scale_to_mb4(Q6_V_lo_W(d)), scale_to_mb4(Q6_V_hi_W(d))};
        for (int j = 0; j < 2; ++j) {
            const unsigned char *src_tile = pair_ptr + j * 1024;
            auto *dst_tile = reinterpret_cast<HVX_Vector *>(dst_wt + size_t(2 * p + j) * dst_tile_stride);
            const HVX_Vector m_b4 = mb[j];
            HVX_Vector f_lo[8], f_hi[8];
            for (int v = 0; v < 8; ++v) {
                const HVX_Vector q = q8_panel_to_wb(*reinterpret_cast<const HVX_UVector *>(src_tile + v * 128));
                const HVX_VectorPair pr = (v & 1) ? Q6_Wh_vmpyacc_WhVbVb(vp_tie, q, m_b4) : Q6_Wh_vmpy_VbVb(q, m_b4);
                if constexpr (!UseFwht) {
                    const HVX_Vector w = Q6_Vb_vasr_VhVhR_rnd_sat(Q6_V_hi_W(pr), Q6_V_lo_W(pr), 7);
                    dst_tile[v] = w;
                    v_sum_w = Q6_Vw_vrmpyacc_VwVbVb(v_sum_w, w, v_ones);
                    v_l1_w  = Q6_Vw_vrmpyacc_VwVubVb(v_l1_w, Q6_Vb_vabs_Vb(w), v_ones);
                } else {
                    const HVX_Vector vr = Q6_Vh_vsplat_R((v & 1) ? 7 : 8);
                    const HVX_Vector xe = Q6_V_vsplat_R(k_kq_rs_xor_h_even[v]);
                    const HVX_Vector xo = Q6_V_vsplat_R(k_kq_rs_xor_h_odd[v]);
                    HVX_Vector l = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(pr), vr), 4);
                    HVX_Vector h = Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(pr), vr), 4);
                    l = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(l, xe), xe);
                    h = Q6_Vh_vsub_VhVh(Q6_V_vxor_VV(h, xo), xo);
                    kq_fwht32_s12_from_i16(l, h, f_lo[v], f_hi[v]);
                }
            }
            if constexpr (UseFwht) {
                kq_fwht32_s345_store(f_lo, f_hi, dst_tile, v_sum_w, v_l1_w, 6);
            }
        }
    }
    kq_emit_scales_and_bias(v_max_sf, UseFwht ? (32.0f / 127.0f) : (128.0f / 127.0f), v_sum_w, v_l1_w, dst_scales, bias_out);
}

// Hoisted-constant v81 minimax FP16 sigmoid (64 elems = 2 FP32 rows, ZERO Newton-Raphson).
struct kq_minimax_sig_consts {
    HVX_Vector m7fff, clamp, scale, frac, g1, g0, base, last, nhalf, c4, c3, c2, c1, c0, zero;
    int32_t g2p;
    kq_minimax_sig_consts()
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
    __attribute__((always_inline)) static void eval4(
        HVX_Vector &v0, HVX_Vector &v1, HVX_Vector &v2, HVX_Vector &v3) {
        // Zero-spill 4-way interleaved v81 minimax FP16 sigmoid: each constant is splatted ONCE
        // across all 4 vectors (peak ~14 HVX regs -> ZERO stack spills!) and hides 100% of Vqf16 latency!
        const HVX_Vector x0 = v0, x1 = v1, x2 = v2, x3 = v3;
        HVX_Vector z0, z1, z2, z3;
        {
            const HVX_Vector m7fff = Q6_Vh_vsplat_R(0x7FFF);
            const HVX_Vector clamp = Q6_Vh_vsplat_R(0x4C50);
            z0 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x0, m7fff), clamp);
            z1 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x1, m7fff), clamp);
            z2 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x2, m7fff), clamp);
            z3 = Q6_Vuh_vmin_VuhVuh(Q6_V_vand_VV(x3, m7fff), clamp);
        }
        HVX_Vector t0, t1, t2, t3;
        {
            const HVX_Vector scale = Q6_Vh_vsplat_R(0x65C5);
            t0 = Q6_Vqf16_vmpy_VhfVhf(z0, scale);
            t1 = Q6_Vqf16_vmpy_VhfVhf(z1, scale);
            t2 = Q6_Vqf16_vmpy_VhfVhf(z2, scale);
            t3 = Q6_Vqf16_vmpy_VhfVhf(z3, scale);
            t0 = Q6_Vhf_equals_Vqf16(t0); t1 = Q6_Vhf_equals_Vqf16(t1);
            t2 = Q6_Vhf_equals_Vqf16(t2); t3 = Q6_Vhf_equals_Vqf16(t3);
            t0 = Q6_Vh_equals_Vhf_rnd(t0); t1 = Q6_Vh_equals_Vhf_rnd(t1);
            t2 = Q6_Vh_equals_Vhf_rnd(t2); t3 = Q6_Vh_equals_Vhf_rnd(t3);
        }
        HVX_Vector rho0, rho1, rho2, rho3;
        {
            const HVX_Vector frac = Q6_Vh_vsplat_R(0x03FF);
            rho0 = Q6_V_vand_VV(t0, frac); rho1 = Q6_V_vand_VV(t1, frac);
            rho2 = Q6_V_vand_VV(t2, frac); rho3 = Q6_V_vand_VV(t3, frac);
        }
        HVX_Vector r15_0 = Q6_Vh_vasl_VhR(rho0, 5), r15_1 = Q6_Vh_vasl_VhR(rho1, 5);
        HVX_Vector r15_2 = Q6_Vh_vasl_VhR(rho2, 5), r15_3 = Q6_Vh_vasl_VhR(rho3, 5);
        HVX_Vector rp0, rp1, rp2, rp3;
        {
            const int32_t g2p = int32_t(uint32_t(uint16_t(-2645)) * 0x00010001u);
            const HVX_Vector g1 = Q6_Vh_vsplat_R(15210);
            rp0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_0, g2p), g1);
            rp1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_1, g2p), g1);
            rp2 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_2, g2p), g1);
            rp3 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhRh_s1_rnd_sat(r15_3, g2p), g1);
            const HVX_Vector g0 = Q6_Vh_vsplat_R(-12573);
            rp0 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, r15_0), g0);
            rp1 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, r15_1), g0);
            rp2 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp2, r15_2), g0);
            rp3 = Q6_Vh_vadd_VhVh(Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp3, r15_3), g0);
        }
        HVX_Vector e0, e1, e2, e3;
        {
            const HVX_Vector base = Q6_Vh_vsplat_R(0x6400);
            const HVX_Vector b0 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(base, t0), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp0, rho0));
            const HVX_Vector b1 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(base, t1), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp1, rho1));
            const HVX_Vector b2 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(base, t2), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp2, rho2));
            const HVX_Vector b3 = Q6_Vh_vadd_VhVh(Q6_Vh_vsub_VhVh(base, t3), Q6_Vh_vmpy_VhVh_s1_rnd_sat(rp3, rho3));
            const HVX_Vector last = Q6_Vh_vsplat_R(0x1400);
            e0 = Q6_Vqf16_vmpy_VhfVhf(b0, last); e1 = Q6_Vqf16_vmpy_VhfVhf(b1, last);
            e2 = Q6_Vqf16_vmpy_VhfVhf(b2, last); e3 = Q6_Vqf16_vmpy_VhfVhf(b3, last);
            e0 = Q6_Vhf_equals_Vqf16(e0); e1 = Q6_Vhf_equals_Vqf16(e1);
            e2 = Q6_Vhf_equals_Vqf16(e2); e3 = Q6_Vhf_equals_Vqf16(e3);
        }
        HVX_Vector tc0, tc1, tc2, tc3;
        {
            const HVX_Vector nhalf = Q6_Vh_vsplat_R(0xB800);
            tc0 = Q6_Vqf16_vadd_VhfVhf(e0, nhalf); tc1 = Q6_Vqf16_vadd_VhfVhf(e1, nhalf);
            tc2 = Q6_Vqf16_vadd_VhfVhf(e2, nhalf); tc3 = Q6_Vqf16_vadd_VhfVhf(e3, nhalf);
            tc0 = Q6_Vhf_equals_Vqf16(tc0); tc1 = Q6_Vhf_equals_Vqf16(tc1);
            tc2 = Q6_Vhf_equals_Vqf16(tc2); tc3 = Q6_Vhf_equals_Vqf16(tc3);
        }
        HVX_Vector p0, p1, p2, p3;
        {
            const HVX_Vector c4 = Q6_Vh_vsplat_R(0x3113), c3 = Q6_Vh_vsplat_R(0xB365);
            p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc0, c4), c3);
            p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc1, c4), c3);
            p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc2, c4), c3);
            p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(tc3, c4), c3);
            const HVX_Vector c2 = Q6_Vh_vsplat_R(0x34AF);
            p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, tc0), c2);
            p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, tc1), c2);
            p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p2, tc2), c2);
            p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p3, tc3), c2);
            const HVX_Vector c1 = Q6_Vh_vsplat_R(0xB711);
            p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, tc0), c1);
            p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, tc1), c1);
            p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p2, tc2), c1);
            p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p3, tc3), c1);
            const HVX_Vector c0 = Q6_Vh_vsplat_R(0x3956);
            p0 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p0, tc0), c0);
            p1 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p1, tc1), c0);
            p2 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p2, tc2), c0);
            p3 = Q6_Vqf16_vadd_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(p3, tc3), c0);
        }
        const HVX_Vector zero = Q6_V_vzero();
        const HVX_Vector er0 = Q6_Vqf16_vmpy_Vqf16Vhf(p0, e0), er1 = Q6_Vqf16_vmpy_Vqf16Vhf(p1, e1);
        const HVX_Vector er2 = Q6_Vqf16_vmpy_Vqf16Vhf(p2, e2), er3 = Q6_Vqf16_vmpy_Vqf16Vhf(p3, e3);
        v0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x0), Q6_Vhf_equals_Vqf16(er0), Q6_Vhf_equals_Vqf16(p0));
        v1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x1), Q6_Vhf_equals_Vqf16(er1), Q6_Vhf_equals_Vqf16(p1));
        v2 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x2), Q6_Vhf_equals_Vqf16(er2), Q6_Vhf_equals_Vqf16(p2));
        v3 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(zero, x3), Q6_Vhf_equals_Vqf16(er3), Q6_Vhf_equals_Vqf16(p3));
    }
};

template <uint32_t NG>
__attribute__((noinline)) inline void kq_epilogue_glu_chunk(
    const uint8_t *__restrict out_base, const float *__restrict dw_base, const float *__restrict vtcm_da,
    float *__restrict out, int64_t M, int64_t out_stride, int64_t col_chunk,
    uint32_t n_groups_rt, uint32_t n_row_tiles_64, uint32_t n_cp, uint32_t q_begin, uint32_t q_end,
    bool use_nt) {
    const uint32_t n_groups = (NG != 0) ? NG : n_groups_rt;
    const uint32_t n_slot_panels = n_cp * 4;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const kq_minimax_sig_consts sc;
    const HVX_VectorPred q_all = hvx_pred_all_true();
    auto deq_sp = [&](uint32_t sp, uint32_t rt, uint32_t rg, int64_t r0,
                      const int32_t *d0_a, const int32_t *d1_a, const int32_t *d2_a, const int32_t *d3_a)
                      __attribute__((always_inline)) {
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_slot_panels + sp) * 2;
            const HVX_Vector v_hi = Q6_V_vxor_VV(
                reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
            const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
            const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
            const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
            const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
            const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(sp) * n_groups + g) * 32);
            int32_t d0, d1, d2, d3;
            if (g < 8) { d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g]; }
            else {
                const float *da = vtcm_da + size_t(g) * M + r0;
                memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
            }
            const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d0));
            const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d1));
            const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d2));
            const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d3));
            const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
            const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
            const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
            const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
            if (g == 0) { a0 = p0; a1 = p1; a2 = p2; a3 = p3; }
            else {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, p0); a1 = Q6_Vsf_vadd_VsfVsf(a1, p1);
                a2 = Q6_Vsf_vadd_VsfVsf(a2, p2); a3 = Q6_Vsf_vadd_VsfVsf(a3, p3);
            }
        }
        return hvx_quad_sf{a0, a1, a2, a3};
    };
    for (uint32_t q = q_begin; q < q_end; ++q) {
        const uint32_t rt = q >> 4, rg = q & 15;
        const int64_t r0 = int64_t(q) * 4;
        int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
        const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
        for (uint32_t g = 0; g < g_lim; ++g) {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0_a[g], &da[0], 4); memcpy(&d1_a[g], &da[1], 4);
            memcpy(&d2_a[g], &da[2], 4); memcpy(&d3_a[g], &da[3], 4);
        }
        float *dst0 = out + (r0 + 0) * out_stride + col_chunk;
        float *dst1 = out + (r0 + 1) * out_stride + col_chunk;
        float *dst2 = out + (r0 + 2) * out_stride + col_chunk;
        float *dst3 = out + (r0 + 3) * out_stride + col_chunk;
        for (uint32_t lp_pair = 0; lp_pair < n_cp; ++lp_pair) {
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const hvx_quad_sf gq = deq_sp(lp_pair * 4 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                const hvx_quad_sf uq = deq_sp(lp_pair * 4 + 2 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(sc.eval(Q6_Vhf_vcvt_VsfVsf(gq.v0, gq.v1)));
                const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(sc.eval(Q6_Vhf_vcvt_VsfVsf(gq.v2, gq.v3)));
                const HVX_Vector r0v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v0, Q6_V_lo_W(w0)), uq.v0);
                const HVX_Vector r1v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v1, Q6_V_hi_W(w0)), uq.v1);
                const HVX_Vector r2v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v2, Q6_V_lo_W(w1)), uq.v2);
                const HVX_Vector r3v = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(gq.v3, Q6_V_hi_W(w1)), uq.v3);
                const int64_t coff = int64_t(lp_pair * 2 + sub) * 32;
                if (use_nt) {
                    hvx_store_nt_aligned(dst0 + coff, r0v, q_all);
                    hvx_store_nt_aligned(dst1 + coff, r1v, q_all);
                    hvx_store_nt_aligned(dst2 + coff, r2v, q_all);
                    hvx_store_nt_aligned(dst3 + coff, r3v, q_all);
                } else {
                    hmx2_store_row(dst0 + coff, r0v); hmx2_store_row(dst1 + coff, r1v);
                    hmx2_store_row(dst2 + coff, r2v); hmx2_store_row(dst3 + coff, r3v);
                }
            }
        }
    }
}

template <int NG>
__attribute__((noinline)) inline void kq_epilogue_glu_chunk_fp16_fwht(
    const uint8_t *__restrict out_base, const float *__restrict dw_base, const float *__restrict vtcm_da,
    _Float16 *__restrict out_vtcm, int64_t M, uint32_t n_groups_rt, uint32_t n_row_tiles_64,
    uint32_t n_cp, uint32_t q_begin, uint32_t q_end, int64_t stage_stride) {
    const uint32_t n_groups = (NG > 0) ? uint32_t(NG) : n_groups_rt;
    const uint32_t n_slot_panels = n_cp * 4;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    // Scale by 0.25f before FP16 storage (4x extra headroom up to |x|=262K, exact binary shift;
    // compensated by 4.0f/127.0f in kq_quantize_activations_fp16_prefwht).
    // 64-wide Vqf16 FWHT-32 processes 4 rows in ONE HVX_VectorPair (2.6x faster than FP32 FWHT)!
    const HVX_Vector v_rs = Q6_Vsf_vmpy_VsfVsf(*reinterpret_cast<const HVX_Vector *>(k_kq_rs_f32), hvx_f32(0.25f));
    const HVX_Vector v_rs_hf = Q6_Vhf_vcvt_VsfVsf(v_rs, v_rs);
    const int64_t row_elems = stage_stride;
    auto fwht_qf16_s = [](HVX_VectorPair &p, int32_t b) __attribute__((always_inline)) {
        HVX_VectorPair t = Q6_W_vshuff_VVR(Q6_V_hi_W(p), Q6_V_lo_W(p), b);
        HVX_Vector s = Q6_Vqf16_vadd_Vqf16Vqf16(Q6_V_lo_W(t), Q6_V_hi_W(t));
        HVX_Vector d = Q6_Vqf16_vsub_Vqf16Vqf16(Q6_V_lo_W(t), Q6_V_hi_W(t));
        p = Q6_W_vshuff_VVR(d, s, b);
    };
    if constexpr (NG == 1) {
        if (n_slot_panels <= 32u) {
            // Zero-spill 4-way interleaved Vqf16 int16->FP16 dequant + eval4 sigmoid + pre-folded Rademacher*0.25!
            // Eliminates ALL 21 HVX stack spills and hides 100% of 6-cycle Vqf16 latency!
            HVX_Vector dw_hf[32];
            for (uint32_t sp = 0; sp < n_slot_panels; ++sp) {
                const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + size_t(sp) * 32);
                const HVX_Vector dwh = Q6_Vhf_vcvt_VsfVsf(dw, dw);
                dw_hf[sp] = ((sp & 2u) != 0u) ? Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(dwh, v_rs_hf)) : dwh;
            }
            for (uint32_t q = q_begin; q < q_end; ++q) {
                const uint32_t rt = q >> 4, rg = q & 15;
                const int64_t r0 = int64_t(q) * 4;
                const float *da = vtcm_da + r0;
                const HVX_Vector d01_hf = Q6_Vhf_vcvt_VsfVsf(hvx_f32(da[0]), hvx_f32(da[1]));
                const HVX_Vector d23_hf = Q6_Vhf_vcvt_VsfVsf(hvx_f32(da[2]), hvx_f32(da[3]));
                HVX_Vector *dst0 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 0) * row_elems);
                HVX_Vector *dst1 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 1) * row_elems);
                HVX_Vector *dst2 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 2) * row_elems);
                HVX_Vector *dst3 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 3) * row_elems);
                const size_t rt_base = size_t(rt) * n_slot_panels;
                for (uint32_t lp_pair = 0; lp_pair < n_cp; ++lp_pair) {
                    const uint32_t sp_g0 = lp_pair * 4 + 0, sp_g1 = lp_pair * 4 + 1;
                    const uint32_t sp_u0 = lp_pair * 4 + 2, sp_u1 = lp_pair * 4 + 3;
                    // 1) Dequantize BOTH gate sub-panels (4 vectors: g01_0, g23_0, g01_1, g23_1)
                    const size_t og0 = (rt_base + sp_g0) * 2, og1 = (rt_base + sp_g1) * 2;
                    const HVX_VectorPair gi0 = Q6_W_vshuff_VVR(
                        Q6_V_vxor_VV(reinterpret_cast<const HVX_Vector *>(out_base + (og0 + 0) * ACT_TILE_BYTES)[rg], sign_80),
                        reinterpret_cast<const HVX_Vector *>(out_base + (og0 + 1) * ACT_TILE_BYTES)[rg], -1);
                    const HVX_VectorPair gi1 = Q6_W_vshuff_VVR(
                        Q6_V_vxor_VV(reinterpret_cast<const HVX_Vector *>(out_base + (og1 + 0) * ACT_TILE_BYTES)[rg], sign_80),
                        reinterpret_cast<const HVX_Vector *>(out_base + (og1 + 1) * ACT_TILE_BYTES)[rg], -1);
                    const HVX_Vector dwg0 = dw_hf[sp_g0], dwg1 = dw_hf[sp_g1];
                    const HVX_Vector g01_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwg0, d01_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_lo_W(gi0)))));
                    const HVX_Vector g23_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwg0, d23_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_hi_W(gi0)))));
                    const HVX_Vector g01_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwg1, d01_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_lo_W(gi1)))));
                    const HVX_Vector g23_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwg1, d23_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_hi_W(gi1)))));
                    // 2) Zero-spill 4-way interleaved sigmoid across ALL 4 vectors!
                    HVX_Vector s0 = g01_0, s1 = g23_0, s2 = g01_1, s3 = g23_1;
                    kq_minimax_sig_consts::eval4(s0, s1, s2, s3);
                    const HVX_Vector gs01_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g01_0, s0));
                    const HVX_Vector gs23_0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g23_0, s1));
                    const HVX_Vector gs01_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g01_1, s2));
                    const HVX_Vector gs23_1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g23_1, s3));
                    // 3) Dequantize BOTH up sub-panels (with pre-folded Rademacher*0.25) -> 2x interleaved FWHT-32!
                    const size_t ou0 = (rt_base + sp_u0) * 2, ou1 = (rt_base + sp_u1) * 2;
                    const HVX_VectorPair ui0 = Q6_W_vshuff_VVR(
                        Q6_V_vxor_VV(reinterpret_cast<const HVX_Vector *>(out_base + (ou0 + 0) * ACT_TILE_BYTES)[rg], sign_80),
                        reinterpret_cast<const HVX_Vector *>(out_base + (ou0 + 1) * ACT_TILE_BYTES)[rg], -1);
                    const HVX_VectorPair ui1 = Q6_W_vshuff_VVR(
                        Q6_V_vxor_VV(reinterpret_cast<const HVX_Vector *>(out_base + (ou1 + 0) * ACT_TILE_BYTES)[rg], sign_80),
                        reinterpret_cast<const HVX_Vector *>(out_base + (ou1 + 1) * ACT_TILE_BYTES)[rg], -1);
                    const HVX_Vector dwu0 = dw_hf[sp_u0], dwu1 = dw_hf[sp_u1];
                    HVX_VectorPair p0 = Q6_W_vcombine_VV(
                        Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwu0, d23_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_hi_W(ui0)))), gs23_0),
                        Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwu0, d01_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_lo_W(ui0)))), gs01_0));
                    HVX_VectorPair p1 = Q6_W_vcombine_VV(
                        Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwu1, d23_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_hi_W(ui1)))), gs23_1),
                        Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(dwu1, d01_hf), Q6_Vhf_vcvt_Vh(Q6_Vh_vshuff_Vh(Q6_V_lo_W(ui1)))), gs01_1));
                    fwht_qf16_s(p0, 4);  fwht_qf16_s(p1, 4);
                    fwht_qf16_s(p0, 8);  fwht_qf16_s(p1, 8);
                    fwht_qf16_s(p0, 16); fwht_qf16_s(p1, 16);
                    fwht_qf16_s(p0, 32); fwht_qf16_s(p1, 32);
                    fwht_qf16_s(p0, 64); fwht_qf16_s(p1, 64);
                    const HVX_VectorPair d01 = Q6_W_vdeal_VVR(Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p1)), Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p0)), -2);
                    const HVX_VectorPair d23 = Q6_W_vdeal_VVR(Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p1)), Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p0)), -2);
                    dst0[lp_pair] = Q6_V_lo_W(d01);
                    dst1[lp_pair] = Q6_V_hi_W(d01);
                    dst2[lp_pair] = Q6_V_lo_W(d23);
                    dst3[lp_pair] = Q6_V_hi_W(d23);
                }
            }
            return;
        }
    }
    const kq_minimax_sig_consts sc;
    auto deq_sp = [&](uint32_t sp, uint32_t rt, uint32_t rg, int64_t r0,
                      const int32_t *d0_a, const int32_t *d1_a, const int32_t *d2_a, const int32_t *d3_a) __attribute__((always_inline)) {
        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
        for (uint32_t g = 0; g < n_groups; ++g) {
            const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_slot_panels + sp) * 2;
            const HVX_Vector v_hi = Q6_V_vxor_VV(
                reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
            const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
            const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
            const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
            const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
            const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(sp) * n_groups + g) * 32);
            int32_t d0, d1, d2, d3;
            if (g < 8) { d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g]; }
            else {
                const float *da = vtcm_da + size_t(g) * M + r0;
                memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
            }
            const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d0));
            const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d1));
            const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d2));
            const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d3));
            const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
            const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
            const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
            const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
            if constexpr (NG == 1) {
                return hvx_quad_sf{p0, p1, p2, p3};
            } else {
                if (g == 0) { a0 = p0; a1 = p1; a2 = p2; a3 = p3; }
                else {
                    a0 = Q6_Vsf_vadd_VsfVsf(a0, p0); a1 = Q6_Vsf_vadd_VsfVsf(a1, p1);
                    a2 = Q6_Vsf_vadd_VsfVsf(a2, p2); a3 = Q6_Vsf_vadd_VsfVsf(a3, p3);
                }
            }
        }
        return hvx_quad_sf{a0, a1, a2, a3};
    };
    for (uint32_t q = q_begin; q < q_end; ++q) {
        const uint32_t rt = q >> 4, rg = q & 15;
        const int64_t r0 = int64_t(q) * 4;
        int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
        const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
        for (uint32_t g = 0; g < g_lim; ++g) {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0_a[g], &da[0], 4); memcpy(&d1_a[g], &da[1], 4);
            memcpy(&d2_a[g], &da[2], 4); memcpy(&d3_a[g], &da[3], 4);
        }
        HVX_Vector *dst0 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 0) * row_elems);
        HVX_Vector *dst1 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 1) * row_elems);
        HVX_Vector *dst2 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 2) * row_elems);
        HVX_Vector *dst3 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 3) * row_elems);
        for (uint32_t lp_pair = 0; lp_pair < n_cp; ++lp_pair) {
            HVX_Vector y01[2], y23[2];
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const hvx_quad_sf gq = deq_sp(lp_pair * 4 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                const hvx_quad_sf uq = deq_sp(lp_pair * 4 + 2 + sub, rt, rg, r0, d0_a, d1_a, d2_a, d3_a);
                // Direct 64-wide Vqf16 SiLU*Up*Rademacher (eliminates 2 Wsf_vcvt + 8 Vsf_vmpy per sub-panel!)
                const HVX_Vector g01 = Q6_Vhf_vcvt_VsfVsf(gq.v0, gq.v1);
                const HVX_Vector g23 = Q6_Vhf_vcvt_VsfVsf(gq.v2, gq.v3);
                const HVX_Vector u01 = Q6_Vhf_vcvt_VsfVsf(uq.v0, uq.v1);
                const HVX_Vector u23 = Q6_Vhf_vcvt_VsfVsf(uq.v2, uq.v3);
                const HVX_Vector gs01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g01, sc.eval(g01)));
                const HVX_Vector gs23 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(g23, sc.eval(g23)));
                const HVX_Vector ur01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u01, v_rs_hf));
                const HVX_Vector ur23 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(u23, v_rs_hf));
                HVX_VectorPair p = Q6_W_vcombine_VV(
                    Q6_Vqf16_vmpy_VhfVhf(gs23, ur23),
                    Q6_Vqf16_vmpy_VhfVhf(gs01, ur01));
                fwht_qf16_s(p, 4);
                fwht_qf16_s(p, 8);
                fwht_qf16_s(p, 16);
                fwht_qf16_s(p, 32);
                fwht_qf16_s(p, 64);
                y01[sub] = Q6_Vhf_equals_Vqf16(Q6_V_lo_W(p));
                y23[sub] = Q6_Vhf_equals_Vqf16(Q6_V_hi_W(p));
            }
            const HVX_VectorPair d01 = Q6_W_vdeal_VVR(y01[1], y01[0], -2);
            const HVX_VectorPair d23 = Q6_W_vdeal_VVR(y23[1], y23[0], -2);
            dst0[lp_pair] = Q6_V_lo_W(d01);
            dst1[lp_pair] = Q6_V_hi_W(d01);
            dst2[lp_pair] = Q6_V_lo_W(d23);
            dst3[lp_pair] = Q6_V_hi_W(d23);
        }
    }
}

template <bool HasEp, bool EpStats>
__attribute__((noinline)) inline void kq_epilogue_gemm_chunk(
    const uint8_t *__restrict out_base, const float *__restrict dw_base, const float *__restrict vtcm_da,
    float *__restrict out, const float *__restrict ep_res, float *__restrict ep_dst,
    float *const *panel_out, HVX_Vector *__restrict psq,
    int64_t M, int64_t out_stride, uint32_t cp0,
    uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_cp,
    uint32_t q_begin, uint32_t q_end, bool use_nt, bool vtcm_stage = false) {
    const uint32_t n_panels = n_cp * 2;
    const int64_t col_chunk = vtcm_stage ? 0LL : int64_t(cp0 * 2) * 32;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const HVX_VectorPred q_all = hvx_pred_all_true();
    const uint32_t res_row_b = n_panels * 128u;
    const uint32_t res_stride_b = uint32_t(out_stride * 4);
    const bool pf_res_ok = HasEp && !vtcm_stage && res_row_b <= 0xffffu && res_stride_b <= 0xffffu;
    const uint64_t pf_res_cfg = (uint64_t(res_stride_b) << 32) | (uint64_t(res_row_b) << 16) | 4u;
    auto pf_res = [&](uint32_t qq) {
        if constexpr (HasEp) {
            if (pf_res_ok && qq < q_end)
                Q6_l2fetch_AP(const_cast<float *>(ep_res + int64_t(qq) * 4 * out_stride + col_chunk), pf_res_cfg);
        }
    };
    pf_res(q_begin);
    pf_res(q_begin + 1);
    for (uint32_t q = q_begin; q < q_end; ++q) {
        pf_res(q + 2);
        const uint32_t rt = q >> 4, rg = q & 15;
        const int64_t r0 = int64_t(q) * 4;
        int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
        const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
        for (uint32_t g = 0; g < g_lim; ++g) {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0_a[g], &da[0], 4); memcpy(&d1_a[g], &da[1], 4);
            memcpy(&d2_a[g], &da[2], 4); memcpy(&d3_a[g], &da[3], 4);
        }
        float *dst0 = (HasEp ? ep_dst : out) + (r0 + 0) * out_stride + col_chunk;
        float *dst1 = dst0 + out_stride, *dst2 = dst1 + out_stride, *dst3 = dst2 + out_stride;
        const float *res0 = HasEp ? (ep_res + (r0 + 0) * out_stride + col_chunk) : nullptr;
        const float *res1 = HasEp ? (res0 + out_stride) : nullptr;
        const float *res2 = HasEp ? (res1 + out_stride) : nullptr;
        const float *res3 = HasEp ? (res2 + out_stride) : nullptr;
        HVX_Vector sq0, sq1, sq2, sq3;
        if constexpr (EpStats) {
            sq0 = psq[r0 + 0]; sq1 = psq[r0 + 1]; sq2 = psq[r0 + 2]; sq3 = psq[r0 + 3];
        }
        for (uint32_t lp = 0; lp < n_panels; ++lp) {
            HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
            for (uint32_t g = 0; g < n_groups; ++g) {
                const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + lp) * 2;
                const HVX_Vector v_hi = Q6_V_vxor_VV(
                    reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
                const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
                const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
                const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(lp) * n_groups + g) * 32);
                int32_t d0, d1, d2, d3;
                if (g < 8) { d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g]; }
                else {
                    const float *da = vtcm_da + size_t(g) * M + r0;
                    memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
                }
                const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d0));
                const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d1));
                const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d2));
                const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d3));
                const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
                const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
                const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
                const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
                a0 = Q6_Vsf_vadd_VsfVsf(a0, p0);
                a1 = Q6_Vsf_vadd_VsfVsf(a1, p1);
                a2 = Q6_Vsf_vadd_VsfVsf(a2, p2);
                a3 = Q6_Vsf_vadd_VsfVsf(a3, p3);
            }
            const int64_t coff = int64_t(lp) * 32;
            if constexpr (HasEp) {
                a0 = Q6_Vsf_vadd_VsfVsf(a0, *reinterpret_cast<const HVX_UVector *>(res0 + coff));
                a1 = Q6_Vsf_vadd_VsfVsf(a1, *reinterpret_cast<const HVX_UVector *>(res1 + coff));
                a2 = Q6_Vsf_vadd_VsfVsf(a2, *reinterpret_cast<const HVX_UVector *>(res2 + coff));
                a3 = Q6_Vsf_vadd_VsfVsf(a3, *reinterpret_cast<const HVX_UVector *>(res3 + coff));
                if constexpr (EpStats) {
                    sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(a0, a0));
                    sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(a1, a1));
                    sq2 = Q6_Vqf32_vadd_Vqf32Vqf32(sq2, Q6_Vqf32_vmpy_VsfVsf(a2, a2));
                    sq3 = Q6_Vqf32_vadd_Vqf32Vqf32(sq3, Q6_Vqf32_vmpy_VsfVsf(a3, a3));
                }
                if (use_nt) {
                    hvx_store_nt_aligned(dst0 + coff, a0, q_all);
                    hvx_store_nt_aligned(dst1 + coff, a1, q_all);
                    hvx_store_nt_aligned(dst2 + coff, a2, q_all);
                    hvx_store_nt_aligned(dst3 + coff, a3, q_all);
                } else {
                    hmx2_store_row(dst0 + coff, a0); hmx2_store_row(dst1 + coff, a1);
                    hmx2_store_row(dst2 + coff, a2); hmx2_store_row(dst3 + coff, a3);
                }
            } else if (!panel_out) {
                if (use_nt) {
                    hvx_store_nt_aligned(dst0 + coff, a0, q_all);
                    hvx_store_nt_aligned(dst1 + coff, a1, q_all);
                    hvx_store_nt_aligned(dst2 + coff, a2, q_all);
                    hvx_store_nt_aligned(dst3 + coff, a3, q_all);
                } else {
                    hmx2_store_row(dst0 + coff, a0); hmx2_store_row(dst1 + coff, a1);
                    hmx2_store_row(dst2 + coff, a2); hmx2_store_row(dst3 + coff, a3);
                }
            } else {
                float *pbase = panel_out[cp0 * 2 + lp];
                hmx2_store_row(pbase + (r0 + 0) * out_stride, a0);
                hmx2_store_row(pbase + (r0 + 1) * out_stride, a1);
                hmx2_store_row(pbase + (r0 + 2) * out_stride, a2);
                hmx2_store_row(pbase + (r0 + 3) * out_stride, a3);
            }
        }
        if constexpr (EpStats) {
            psq[r0 + 0] = sq0; psq[r0 + 1] = sq1; psq[r0 + 2] = sq2; psq[r0 + 3] = sq3;
        }
    }
}

__attribute__((noinline)) inline void kq_epilogue_gemm_chunk_fp16(
    const uint8_t *__restrict out_base, const float *__restrict dw_base, const float *__restrict vtcm_da,
    _Float16 *__restrict out_vtcm, int64_t M, int64_t stage_stride,
    uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_cp,
    uint32_t q_begin, uint32_t q_end) {
    const uint32_t n_panels = n_cp * 2;
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    if (n_groups == 1u && n_panels <= 32u) {
        // Pure 64-wide Vqf16 int16->FP16 dequant (2.5x fewer HVX ops for in_proj_qkv/z/k/v!).
        // vp_i16 lo/hi hold [row0[0..31], row1[0..31]] and [row2[0..31], row3[0..31]] (contiguous 32-elem halves!).
        HVX_Vector dw_hf[32];
        for (uint32_t lp = 0; lp < n_panels; ++lp) {
            const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + size_t(lp) * 32);
            dw_hf[lp] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(dw, dw));  // [dw[0..31], dw[0..31]]
        }
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            const float *da = vtcm_da + r0;
            const HVX_Vector d01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(hvx_f32(da[0]), hvx_f32(da[1])));
            const HVX_Vector d23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(hvx_f32(da[2]), hvx_f32(da[3])));
            HVX_Vector *dst0 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 0) * stage_stride);
            HVX_Vector *dst1 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 1) * stage_stride);
            HVX_Vector *dst2 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 2) * stage_stride);
            HVX_Vector *dst3 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 3) * stage_stride);
            const size_t rt_base = size_t(rt) * n_panels;
            for (uint32_t cp = 0; cp < n_cp; ++cp) {
                HVX_Vector y01[2], y23[2];
                for (uint32_t sub = 0; sub < 2; ++sub) {
                    const uint32_t lp = cp * 2 + sub;
                    const size_t oidx = (rt_base + lp) * 2;
                    const HVX_Vector v_hi = Q6_V_vxor_VV(
                        reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
                    const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
                    y01[sub] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                        Q6_Vqf16_vmpy_VhfVhf(dw_hf[lp], d01_hf), Q6_Vhf_vcvt_Vh(Q6_V_lo_W(vp_i16))));
                    y23[sub] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(
                        Q6_Vqf16_vmpy_VhfVhf(dw_hf[lp], d23_hf), Q6_Vhf_vcvt_Vh(Q6_V_hi_W(vp_i16))));
                }
                const HVX_VectorPair d01 = Q6_W_vshuff_VVR(y01[1], y01[0], 64);
                const HVX_VectorPair d23 = Q6_W_vshuff_VVR(y23[1], y23[0], 64);
                dst0[cp] = Q6_V_lo_W(d01);
                dst1[cp] = Q6_V_hi_W(d01);
                dst2[cp] = Q6_V_lo_W(d23);
                dst3[cp] = Q6_V_hi_W(d23);
            }
        }
        return;
    }
    for (uint32_t q = q_begin; q < q_end; ++q) {
        const uint32_t rt = q >> 4, rg = q & 15;
        const int64_t r0 = int64_t(q) * 4;
        int32_t d0_a[8], d1_a[8], d2_a[8], d3_a[8];
        const uint32_t g_lim = n_groups < 8 ? n_groups : 8;
        for (uint32_t g = 0; g < g_lim; ++g) {
            const float *da = vtcm_da + size_t(g) * M + r0;
            memcpy(&d0_a[g], &da[0], 4); memcpy(&d1_a[g], &da[1], 4);
            memcpy(&d2_a[g], &da[2], 4); memcpy(&d3_a[g], &da[3], 4);
        }
        HVX_Vector *dst0 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 0) * stage_stride);
        HVX_Vector *dst1 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 1) * stage_stride);
        HVX_Vector *dst2 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 2) * stage_stride);
        HVX_Vector *dst3 = reinterpret_cast<HVX_Vector *>(out_vtcm + (r0 + 3) * stage_stride);
        for (uint32_t cp = 0; cp < n_cp; ++cp) {
            HVX_Vector r0_s[2], r1_s[2], r2_s[2], r3_s[2];
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const uint32_t lp = cp * 2 + sub;
                HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + lp) * 2;
                    const HVX_Vector v_hi = Q6_V_vxor_VV(
                        reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 0) * ACT_TILE_BYTES)[rg], sign_80);
                    const HVX_Vector v_lo = reinterpret_cast<const HVX_Vector *>(out_base + (oidx + 1) * ACT_TILE_BYTES)[rg];
                    const HVX_VectorPair vp_i16 = Q6_W_vshuff_VVR(v_hi, v_lo, -1);
                    const HVX_VectorPair vp_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vp_i16));
                    const HVX_VectorPair vp_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vp_i16));
                    const HVX_Vector dw = *reinterpret_cast<const HVX_Vector *>(dw_base + (size_t(lp) * n_groups + g) * 32);
                    int32_t d0, d1, d2, d3;
                    if (g < 8) { d0 = d0_a[g]; d1 = d1_a[g]; d2 = d2_a[g]; d3 = d3_a[g]; }
                    else {
                        const float *da = vtcm_da + size_t(g) * M + r0;
                        memcpy(&d0, &da[0], 4); memcpy(&d1, &da[1], 4); memcpy(&d2, &da[2], 4); memcpy(&d3, &da[3], 4);
                    }
                    const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d0));
                    const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d1));
                    const HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d2));
                    const HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(dw, Q6_V_vsplat_R(d3));
                    const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_01)), s0);
                    const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_01)), s1);
                    const HVX_Vector p2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vp_23)), s2);
                    const HVX_Vector p3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vp_23)), s3);
                    if (g == 0) { a0 = p0; a1 = p1; a2 = p2; a3 = p3; }
                    else {
                        a0 = Q6_Vsf_vadd_VsfVsf(a0, p0); a1 = Q6_Vsf_vadd_VsfVsf(a1, p1);
                        a2 = Q6_Vsf_vadd_VsfVsf(a2, p2); a3 = Q6_Vsf_vadd_VsfVsf(a3, p3);
                    }
                }
                r0_s[sub] = a0; r1_s[sub] = a1; r2_s[sub] = a2; r3_s[sub] = a3;
            }
            dst0[cp] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r0_s[0], r0_s[1]));
            dst1[cp] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r1_s[0], r1_s[1]));
            dst2[cp] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r2_s[0], r2_s[1]));
            dst3[cp] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r3_s[0], r3_s[1]));
        }
    }
}

inline void kq_dispatch_epilogue(
    bool is_glu, bool use_ep, bool ep_stats,
    const uint8_t *out_base, const float *dw_base, const float *vtcm_da,
    float *out, const float *ep_res, float *ep_dst, float *const *panel_out,
    HVX_Vector *psq, int64_t M, int64_t out_stride, uint32_t cp0,
    uint32_t n_groups, uint32_t n_row_tiles_64, uint32_t n_cp,
    uint32_t q_begin, uint32_t q_end, bool use_nt, bool vtcm_stage = false) {
    if (is_glu) {
        const int64_t col_chunk = vtcm_stage ? 0LL : int64_t(cp0 * 2) * 32;
        if (n_groups == 1)
            kq_epilogue_glu_chunk<1>(out_base, dw_base, vtcm_da, out, M, out_stride, col_chunk, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
        else if (n_groups == 2)
            kq_epilogue_glu_chunk<2>(out_base, dw_base, vtcm_da, out, M, out_stride, col_chunk, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
        else
            kq_epilogue_glu_chunk<0>(out_base, dw_base, vtcm_da, out, M, out_stride, col_chunk, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
        return;
    }
    if (!use_ep)
        kq_epilogue_gemm_chunk<false, false>(out_base, dw_base, vtcm_da, out, ep_res, ep_dst, panel_out, psq, M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt, vtcm_stage);
    else if (!ep_stats)
        kq_epilogue_gemm_chunk<true, false>(out_base, dw_base, vtcm_da, out, ep_res, ep_dst, panel_out, psq, M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt, vtcm_stage);
    else
        kq_epilogue_gemm_chunk<true, true>(out_base, dw_base, vtcm_da, out, ep_res, ep_dst, panel_out, psq, M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt, vtcm_stage);
}

// Pre-packed W8A8 cache table (arena-backed, position-independent across delayed HAP_mmap VAs
// for BOTH source rdata AND per-program delayed W8A8 arena slabs!).
struct kq_w8a8_cache_entry {
    unsigned int tag;
    uintptr_t rel;
    int64_t N, K;
    uint32_t fmt_id;
    uint32_t fwht;
    uint32_t slab_idx;
    size_t slab_off;
    unsigned char *packed;
};
inline kq_w8a8_cache_entry g_kq_w8a8_cache[1024];
inline uint32_t g_kq_w8a8_cache_count = 0;
inline unsigned int g_kq_w8a8_epoch = 0;

using kq_rescale_fn_t = void (*)(const unsigned char *__restrict, uint32_t, uint8_t *__restrict, size_t,
                                 float *__restrict, HVX_Vector *__restrict);

template <kq_encoding F, bool UseFwht>
inline kq_rescale_fn_t kq_rescale_fn() {
    if constexpr (F == kq_encoding::q6_k) return &rescale_q6k_superblock_vtcm<UseFwht>;
    else return &rescale_q45k_superblock_vtcm<F, UseFwht>;
}

__attribute__((noinline)) inline const unsigned char *kq_w8a8_get_or_pack_impl(
    const unsigned char *W_panel, int64_t N, int64_t K,
    uint32_t fid, uint32_t fw, uint32_t unit_k, uint32_t unit_bytes, kq_rescale_fn_t rescale_fn) {
    const bool has_off = (&ftt_hexagon_w8a8_arena_alloc_off != nullptr) && (&ftt_hexagon_w8a8_slab_base != nullptr);
    if (!has_off && &ftt_hexagon_w8a8_arena_alloc == nullptr) return nullptr;
    const unsigned int cur_epoch = (&ftt_hexagon_w8a8_arena_epoch != nullptr) ? ftt_hexagon_w8a8_arena_epoch : 0u;
    if (cur_epoch != g_kq_w8a8_epoch) {
        g_kq_w8a8_cache_count = 0;
        g_kq_w8a8_epoch = cur_epoch;
    }
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(W_panel, rel, tag);
    for (uint32_t i = 0; i < g_kq_w8a8_cache_count; ++i) {
        const auto &e = g_kq_w8a8_cache[i];
        if (e.tag == tag && e.rel == rel && e.N == N && e.K == K && e.fmt_id == fid && e.fwht == fw) {
            if (has_off) {
                unsigned char *sb = ftt_hexagon_w8a8_slab_base(e.slab_idx);
                if (sb) return sb + e.slab_off;
                continue;
            }
            return e.packed;
        }
    }
    if (g_kq_w8a8_cache_count >= 1024u) return nullptr;
    const uint32_t kg_units = KGROUP / unit_k;
    if (N <= 0 || N % 64 || K <= 0 || K % unit_k) return nullptr;
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_units_total = uint32_t(K / unit_k);
    const uint32_t n_groups = (n_units_total + kg_units - 1) / kg_units;
    const uint32_t panel_bytes = n_units_total * unit_bytes;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t pair_stride = (pair_wt_bytes + pair_bias_bytes + pair_dw_bytes + 127u) & ~127u;
    const uint32_t total_pairs = uint32_t(N / 64);
    const size_t total_bytes = size_t(total_pairs) * pair_stride;

    unsigned int slab_idx = 0;
    size_t slab_off = 0;
    unsigned char *dst_mem = has_off
        ? ftt_hexagon_w8a8_arena_alloc_off(total_bytes, 256, &slab_idx, &slab_off)
        : ftt_hexagon_w8a8_arena_alloc(total_bytes, 256);
    if (!dst_mem) return nullptr;

    const uint32_t eff_kg_units = (n_units_total < kg_units) ? n_units_total : kg_units;
    const uint32_t max_grp_bytes = (eff_kg_units * unit_bytes + 2047u) & ~2047u;
    const uint32_t scratch_per_part = ((pair_stride + max_grp_bytes) + 2047u) & ~2047u;
    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return nullptr;
    // Preserve live VTCM g_kq_act_cache at [0 .. keep_bytes) across cold W8A8 packing
    // so skip_ddr_write handoff ops (norm_apply/gdn_norm_gate/attn_combine) never read stale DDR on run0!
    uint32_t pack_off = 0u;
    if (g_kq_act_cache.valid && g_kq_act_cache.gen == pre_gen) {
        const uint32_t a_b = (uint32_t(g_kq_act_cache.M / 64) * uint32_t(g_kq_act_cache.K / 32) * ACT_TILE_BYTES + 2047u) & ~2047u;
        const uint32_t g_ng = (uint32_t(g_kq_act_cache.K / 32) + KGROUP_TILES - 1u) / KGROUP_TILES;
        const uint32_t d_b = (uint32_t(g_ng * g_kq_act_cache.M * 4) + 2047u) & ~2047u;
        if (a_b + d_b + scratch_per_part <= hmx_vtcm_bytes) {
            pack_off = a_b + d_b;
            g_kq_act_cache.gen = g_hmx_acquire_gen;
        }
    }
    uint32_t max_workers = (hmx_vtcm_bytes - pack_off) / scratch_per_part;
    if (max_workers == 0) { hmx_release(); return nullptr; }
    if (max_workers > pool_parts) max_workers = pool_parts;

    auto worker = [&](unsigned part, unsigned parts) {
        if (part >= max_workers) return;
        const unsigned eff = parts < max_workers ? parts : max_workers;
        const uint32_t p_begin = total_pairs * part / eff;
        const uint32_t p_end = total_pairs * (part + 1) / eff;
        uint8_t *scratch = vtcm + pack_off + size_t(part) * scratch_per_part;
        uint8_t *dst_wt_base = scratch;
        uint8_t *dst_bias_base = scratch + pair_wt_bytes;
        float *dst_dw_base = reinterpret_cast<float *>(scratch + pair_wt_bytes + pair_bias_bytes);
        uint8_t *st_buf = scratch + pair_stride;
        for (uint32_t p = p_begin; p < p_end; ++p) {
            for (uint32_t sub = 0; sub < 2; ++sub) {
                const unsigned char *src_panel = W_panel + size_t(p * 2 + sub) * panel_bytes;
                for (uint32_t g = 0; g < n_groups; ++g) {
                    const uint32_t u0 = g * kg_units;
                    const uint32_t n_u = (u0 + kg_units <= n_units_total) ? kg_units : (n_units_total - u0);
                    const uint32_t kt0 = g * KGROUP_TILES;
                    memcpy(st_buf, src_panel + size_t(u0) * unit_bytes, size_t(n_u) * unit_bytes);
                    uint8_t *dst_wt = dst_wt_base + size_t(kt0) * (2 * WT_TILE_BYTES) + sub * WT_TILE_BYTES;
                    auto *dst_bias = reinterpret_cast<HVX_Vector *>(
                        dst_bias_base + ((size_t(sub) * n_groups + g) * 2) * BIAS_BANK_BYTES);
                    float *dst_dw = dst_dw_base + (size_t(sub) * n_groups + g) * 32;
                    rescale_fn(st_buf, n_u, dst_wt, 2 * WT_TILE_BYTES, dst_dw, dst_bias);
                }
            }
            memcpy(dst_mem + size_t(p) * pair_stride, scratch, pair_stride);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(dst_mem), total_bytes,
                         QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    g_l2_dirty_all = true;
    hmx_release();
    g_kq_w8a8_cache[g_kq_w8a8_cache_count++] = {tag, rel, N, K, fid, fw, slab_idx, slab_off, dst_mem};
    return dst_mem;
}

__attribute__((noinline)) inline bool kq_hmx_w8a8_gemm_packed_impl(
    const float *const *sources, bool contiguous,
    const unsigned char *W_w8a8, const unsigned char *W_up,
    float *out, int64_t M, int64_t N, int64_t K, int64_t out_stride,
    float *const *panel_out, bool use_ep, const float *ep_res, float *ep_dst, bool ep_stats, bool use_fwht,
    bool src_fp16 = false) {
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % 64) return false;
    constexpr uint32_t local_kg_tiles = KGROUP_TILES;
    const uint32_t n_mats = W_up ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1) / KGROUP_TILES;
    const uint32_t pair_wt_bytes = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t pair_bias_bytes = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t pair_wt_bias_bytes = pair_wt_bytes + pair_bias_bytes;
    const uint32_t pair_wt_bias_aligned = (pair_wt_bias_bytes + 2047u) & ~2047u;
    const uint32_t pair_dw_bytes = 2 * n_groups * 128;
    const uint32_t pair_stride = (pair_wt_bias_bytes + pair_dw_bytes + 127u) & ~127u;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t max_hmx_pairs = 16u;
    const uint32_t max_dw_ring_slot = (max_hmx_pairs * pair_dw_bytes + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * max_dw_ring_slot;
    if (act_bytes + da_bytes + dw_ring_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total;
    const uint32_t per_logical_pair = n_mats * (pair_wt_bias_aligned + per_pair_out);
    const uint32_t total_pairs_cap = n_col_tiles / 2;
    const uint32_t pipe_cap = (total_pairs_cap >= 16u) ? (total_pairs_cap / 8u)
                              : ((total_pairs_cap >= 8u) ? (total_pairs_cap / 4u) : 2u);

    bool glu_fp16_out = (W_up != nullptr) && g_act_handoff.produce && !panel_out && !use_ep
                        && (out_stride == N) && (N > 4096) && (N <= 10240)
                        && (M <= 512) && (uint64_t(M) * uint64_t(N) <= 512ull * 10240ull);
    const bool plain_fp16_req = g_fp16_out_arm;
    g_fp16_out_arm = false;
    bool plain_fp16_out = plain_fp16_req && (W_up == nullptr) && !panel_out && !use_ep
                          && (out_stride == N) && (N % 64 == 0) && (uint64_t(M) * uint64_t(N) * 2u >= 1024u * 1024u);
    uint32_t out_elem_b = (glu_fp16_out || plain_fp16_out) ? 2u : 4u;
    uint32_t out_stride_b = uint32_t(out_stride * out_elem_b);
    const uint64_t total_out_b = uint64_t(M) * uint64_t(N) * uint64_t(out_elem_b);
    const bool can_udma_out_cand = !panel_out && (out_stride_b <= 0xffffu)
                                   && (glu_fp16_out || plain_fp16_out || total_out_b >= 1024u * 1024u);
    uint32_t per_pair_stage = uint32_t(M) * 64u * out_elem_b;
    const uint32_t half_rem = (rem > 8192u) ? ((rem - 8192u) / 2u) : (rem / 2u);
    uint32_t c_pairs_stage = can_udma_out_cand ? (half_rem / (per_logical_pair + per_pair_stage)) : 0u;
    bool can_udma_out = can_udma_out_cand && (c_pairs_stage >= 1u);
    uint32_t c_pairs = 0u;
    if (can_udma_out) {
        c_pairs = c_pairs_stage;
    } else {
        if (glu_fp16_out || plain_fp16_out) {
            glu_fp16_out = false;
            plain_fp16_out = false;
            out_elem_b = 4u;
            out_stride_b = uint32_t(out_stride * 4u);
            per_pair_stage = uint32_t(M) * 64u * 4u;
        }
        c_pairs = half_rem / per_logical_pair;
    }
    if (c_pairs == 0) return false;
    if (c_pairs > pipe_cap) c_pairs = pipe_cap;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > total_pairs_cap) c_pairs = total_pairs_cap;

    const uint32_t slot_wt_bytes = (c_pairs * n_mats) * pair_wt_bias_aligned;
    const uint32_t slot_out_bytes = ((c_pairs * n_mats) * per_pair_out + 2047u) & ~2047u;
    const uint32_t slot_stage_bytes = can_udma_out ? ((c_pairs * per_pair_stage + 2047u) & ~2047u) : 0u;
    const uint32_t slot_stride = slot_wt_bytes + slot_out_bytes + slot_stage_bytes;
    if (act_bytes + da_bytes + dw_ring_total + 2u * slot_stride > hmx_vtcm_bytes) return false;

    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dw_ring_base = vtcm + act_bytes + da_bytes;
    uint8_t *dw_ring[3] = { dw_ring_base, dw_ring_base + max_dw_ring_slot, dw_ring_base + 2 * max_dw_ring_slot };
    uint8_t *slot_base[2] = { dw_ring_base + dw_ring_total, dw_ring_base + dw_ring_total + slot_stride };
    uint8_t *slot_stage[2] = { slot_base[0] + slot_wt_bytes + slot_out_bytes,
                               slot_base[1] + slot_wt_bytes + slot_out_bytes };
    const int64_t stage_row_elems = int64_t(c_pairs) * 64;

    const bool use_glu_fp16 = (W_up == nullptr) && use_fwht && contiguous && (local_kg_tiles == KGROUP_TILES)
                              && g_glu_fp16_fwht.valid && g_glu_fp16_fwht.ptr == sources[0]
                              && g_glu_fp16_fwht.M == M && g_glu_fp16_fwht.K == K;
    bool hit_act = false;
    uint32_t act_sig = 0u;
    if (use_glu_fp16) {
        g_glu_fp16_fwht.valid = false;
        if (!kq_quantize_activations_fp16_prefwht(
                reinterpret_cast<const _Float16 *>(sources[0]), vtcm, vtcm_act, vtcm_da,
                act_bytes, da_bytes, M, K, n_row_tiles_64, n_k_tiles, n_groups)) {
            hmx_release();
            return false;
        }
    } else {
        const bool act_cand = !src_fp16 && contiguous && (local_kg_tiles == KGROUP_TILES) && g_kq_act_cache.valid
                              && g_kq_act_cache.gen == pre_gen
                              && g_kq_act_cache.src0 == sources[0] && g_kq_act_cache.M == M && g_kq_act_cache.K == K
                              && g_kq_act_cache.fwht == use_fwht;
        if (act_cand) {
            act_sig = kq_act_quick_sig(sources, M, K);
            hit_act = (g_kq_act_cache.sig == act_sig);
        }
        if (!hit_act) {
            if (use_fwht)
                kq_quantize_activations_all<true>(
                    sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                    M, K, n_row_tiles_64, n_k_tiles, n_groups, local_kg_tiles, src_fp16);
            else
                kq_quantize_activations_all<false>(
                    sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                    M, K, n_row_tiles_64, n_k_tiles, n_groups, local_kg_tiles, src_fp16);
        }
    }

    if (use_ep) {
        if (can_udma_out)
            ddr_bypass_flush_if_needed(ep_res, uint64_t(M) * uint64_t(N) * 4u);
        else
            ddr_bypass_ensure_hvx_readable(ep_res, uint64_t(M) * uint64_t(N) * 4u);
    }
    if (can_udma_out) {
        ddr_bypass_prepare_dst(use_ep ? ep_dst : out, total_out_b);
    }

    const float *nt_target = use_ep ? ep_dst : out;
    const bool aligned_dst = !panel_out && !((reinterpret_cast<uintptr_t>(nt_target) | (out_stride * 4)) & 127);
    const bool use_nt = aligned_dst && (!use_ep || ep_dst != ep_res)
                        && (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);

    auto enqueue_weights = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                               unsigned w, unsigned nw, unsigned ring_part,
                               udma_descriptor **descs, uint32_t &n_descs) {
        n_descs = 0;
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        uint8_t *wt_dst_base = slot_base[s];
        uint8_t *dw_dst_base = dw_ring[dw_slot];
        const uint32_t total_m = n_cp * n_mats;
        // Exact equal-byte slicing across ALL nw UDMA engines whenever total_m is not a multiple of nw
        // (eliminates idle worker on 4B mlp_gate_up c_pairs=6 total_m=12 and saturates 7 engines on mlp_down!).
        if ((total_m % nw) != 0u && pair_wt_bias_bytes >= 16384u) {
            const uint64_t mat_b = uint64_t(pair_wt_bias_bytes);
            const uint64_t tot_b = uint64_t(total_m) * mat_b;
            const uint64_t b0 = (w == 0u) ? 0ull : (((tot_b * w / nw) + 127ull) & ~127ull);
            const uint64_t b1 = (w + 1u == nw) ? tot_b : (((tot_b * (w + 1u) / nw) + 127ull) & ~127ull);
            if (b0 >= b1) return;
            uint32_t m = uint32_t(b0 / mat_b);
            uint64_t cur = b0;
            while (cur < b1 && m < total_m) {
                const uint64_t m_start = uint64_t(m) * mat_b;
                const uint64_t m_end = m_start + mat_b;
                const uint64_t seg_end = (b1 < m_end) ? b1 : m_end;
                const uint32_t off = uint32_t(cur - m_start);
                const uint32_t len = uint32_t(seg_end - cur);
                const uint32_t lp = m / n_mats, is_up = (W_up != nullptr) ? (m % n_mats) : 0u;
                const unsigned char *src = (is_up ? W_up : W_w8a8) + size_t(cp0 + lp) * pair_stride;
                uint8_t *wt_dst = wt_dst_base + size_t(m) * pair_wt_bias_aligned;
                if (len > 0u)
                    descs[n_descs++] = udma_push_contig_v81(ring, src + off, wt_dst + off, len, true);
                if (off == 0u)
                    descs[n_descs++] = udma_push_contig_v81(ring, src + pair_wt_bias_bytes, dw_dst_base + size_t(m) * pair_dw_bytes, pair_dw_bytes, true);
                cur = seg_end;
                ++m;
            }
            return;
        }
        const uint32_t p_begin = n_cp * w / nw, p_end = n_cp * (w + 1) / nw;
        if (p_begin >= p_end) return;
        for (uint32_t lp = p_begin; lp < p_end; ++lp) {
            const uint32_t sp0 = lp * n_mats;
            const unsigned char *src0 = W_w8a8 + size_t(cp0 + lp) * pair_stride;
            descs[n_descs++] = udma_push_contig_v81(ring, src0, wt_dst_base + size_t(sp0) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
            descs[n_descs++] = udma_push_contig_v81(ring, src0 + pair_wt_bias_bytes, dw_dst_base + size_t(sp0) * pair_dw_bytes, pair_dw_bytes, true);
            if (W_up) {
                const uint32_t sp1 = sp0 + 1u;
                const unsigned char *src1 = W_up + size_t(cp0 + lp) * pair_stride;
                descs[n_descs++] = udma_push_contig_v81(ring, src1, wt_dst_base + size_t(sp1) * pair_wt_bias_aligned, pair_wt_bias_bytes, true);
                descs[n_descs++] = udma_push_contig_v81(ring, src1 + pair_wt_bias_bytes, dw_dst_base + size_t(sp1) * pair_dw_bytes, pair_dw_bytes, true);
            }
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                              unsigned w, unsigned nw, unsigned part_id, udma_descriptor *&slot_out_dma,
                              udma_descriptor *pre_res_dma = nullptr) {
        const uint32_t total_quads = n_row_tiles_64 * 16;
        const uint32_t q_begin = total_quads * w / nw, q_end = total_quads * (w + 1) / nw;
        if (q_begin >= q_end) return;
        if (!can_udma_out) {
            kq_dispatch_epilogue(
                W_up != nullptr, use_ep, ep_stats,
                slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
                out, ep_res, ep_dst, panel_out, g_hmx2_part_sq[part_id],
                M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt, false);
            return;
        }
        if (slot_out_dma) {
            udma_wait(slot_out_dma);
            slot_out_dma = nullptr;
        }
        const int64_t r_beg = int64_t(q_begin) * 4;
        const uint32_t nrows = (q_end - q_begin) * 4u;
        // CRITICAL: MUST share g_w8a8_udma_rings[part_id] with enqueue_weights! Each HW thread has ONE UDMA engine;
        // dmlink() on a second ring while weight 1D descriptors are in flight on g_w8a8_udma_rings deadlocks!
        udma_ring &ring2d = g_w8a8_udma_rings[part_id];
        if (glu_fp16_out) {
            _Float16 *st_hf = reinterpret_cast<_Float16 *>(slot_stage[s]);
            if (n_groups == 1)
                kq_epilogue_glu_chunk_fp16_fwht<1>(
                    slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
                    st_hf, M, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, stage_row_elems);
            else if (n_groups == 2)
                kq_epilogue_glu_chunk_fp16_fwht<2>(
                    slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
                    st_hf, M, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, stage_row_elems);
            else
                kq_epilogue_glu_chunk_fp16_fwht<0>(
                    slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
                    st_hf, M, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, stage_row_elems);
            slot_out_dma = udma_push_2d_v81(
                ring2d, st_hf + r_beg * stage_row_elems,
                reinterpret_cast<_Float16 *>(out) + r_beg * out_stride + int64_t(cp0) * 64,
                n_cp * 128u, nrows, uint32_t(stage_row_elems * 2), out_stride_b, true, true);
        } else if (plain_fp16_out) {
            _Float16 *st_hf = reinterpret_cast<_Float16 *>(slot_stage[s]);
            kq_epilogue_gemm_chunk_fp16(
                slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
                st_hf, M, stage_row_elems, n_groups, n_row_tiles_64, n_cp, q_begin, q_end);
            slot_out_dma = udma_push_2d_v81(
                ring2d, st_hf + r_beg * stage_row_elems,
                reinterpret_cast<_Float16 *>(out) + r_beg * out_stride + int64_t(cp0) * 64,
                n_cp * 128u, nrows, uint32_t(stage_row_elems * 2), out_stride_b, true, true);
        } else {
            float *st_f = reinterpret_cast<float *>(slot_stage[s]);
            if (use_ep) {
                if (pre_res_dma) {
                    udma_wait(pre_res_dma);
                } else {
                    udma_descriptor *rd = udma_push_2d_v81(
                        ring2d, ep_res + r_beg * out_stride + int64_t(cp0) * 64,
                        st_f + r_beg * stage_row_elems,
                        n_cp * 256u, nrows, out_stride_b, uint32_t(stage_row_elems * 4), true, true);
                    udma_wait(rd);
                }
            }
            kq_dispatch_epilogue(
                W_up != nullptr, use_ep, ep_stats,
                slot_base[s] + slot_wt_bytes, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
                st_f, st_f, st_f, nullptr, g_hmx2_part_sq[part_id],
                M, stage_row_elems, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, false, true);
            float *dst_ptr = use_ep ? ep_dst : out;
            slot_out_dma = udma_push_2d_v81(
                ring2d, st_f + r_beg * stage_row_elems,
                dst_ptr + r_beg * out_stride + int64_t(cp0) * 64,
                n_cp * 256u, nrows, uint32_t(stage_row_elems * 4), out_stride_b, true, true);
        }
    };

    auto hmx_compute_slot_locked = [&](uint32_t s, uint32_t n_hmx_pairs) {
        const uint32_t n_panels = n_hmx_pairs * 2;
        const uint8_t *wt_slot_base = slot_base[s];
        uint8_t *out_base = slot_base[s] + slot_wt_bytes;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1), cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1), cvt_s_lo = cvt_ctrl(3, 1, 0);
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * KGROUP_TILES;
            const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_hmx_pairs; ++p) {
                const uint32_t j = p * 2;
                const uint8_t *pair_base = wt_slot_base + size_t(p) * pair_wt_bias_aligned;
                const uint8_t *wt_pair = pair_base + size_t(kt0) * (2 * WT_TILE_BYTES);
                const uint8_t *bias_pair = pair_base + pair_wt_bytes;
                load_bias_bank(bias_pair + ((0 * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_pair + ((0 * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_pair + ((1 * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_pair + ((1 * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + j) * 2;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
                    __asm__ __volatile__(
                        "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) { const uint32_t left = total_pairs - c * c_pairs; return left < c_pairs ? left : c_pairs; };

    // Persistent single parallel_parts + single hmx_lock across all chunks with a lock-free atomic barrier:
    // eliminates ~2,000 pool wakeups and ~1,600 hmx_lock/unlock calls per prefill pass!
    struct {
        alignas(64) uint32_t arrived;
        alignas(64) uint32_t sense;
    } bar{0u, 0u};
    auto bar_wait = [&](unsigned parts, uint32_t &local_sense) {
        if (parts <= 1u) return;
        const uint32_t target = local_sense ^ 1u;
        local_sense = target;
        if (__atomic_fetch_add(&bar.arrived, 1u, __ATOMIC_ACQ_REL) + 1u == parts) {
            __atomic_store_n(&bar.arrived, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&bar.sense, target, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&bar.sense, __ATOMIC_ACQUIRE) != target) {
                __asm__ __volatile__("pause(#4)" ::: "memory");
            }
        }
    };

    auto persistent_fn = [&](unsigned part, unsigned parts) {
        uint32_t ls = 0u;
        udma_descriptor *descs[64];
        udma_descriptor *out_dma[2] = {nullptr, nullptr};
        uint32_t nd = 0;
        enqueue_weights(0, 0, chunk_cp0(0), chunk_ncp(0), part, parts, part, descs, nd);
        if (ep_stats) {
            HVX_Vector *psq = g_hmx2_part_sq[part];
            for (int64_t r = 0; r < M; ++r) psq[r] = Q6_V_vzero();
        }
        for (uint32_t i = 0; i < nd; ++i) udma_wait(descs[i]);
        bar_wait(parts, ls);

        if (part == 0) {
            if (!hmx_lock()) __builtin_trap();
        }
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
            const uint32_t cur_ncp = chunk_ncp(ch);
            if (parts >= 2u) {
                if (part == 0) {
                    hmx_compute_slot_locked(cur_s, cur_ncp * n_mats);
                } else {
                    const unsigned w = part - 1, nw = parts - 1;
                    nd = 0;
                    // Push small ep_res 2D UDMA FIRST (BEFORE next chunk's weight prefetch!) so HVX epilogue
                    // runs immediately in parallel with weight UDMA instead of stalling behind 400 KiB of weights!
                    udma_descriptor *pre_rd = nullptr;
                    if (ch > 0 && can_udma_out && use_ep) {
                        const uint32_t total_quads = n_row_tiles_64 * 16;
                        const uint32_t q_b = total_quads * w / nw, q_e = total_quads * (w + 1) / nw;
                        if (q_b < q_e) {
                            if (out_dma[nxt_s]) { udma_wait(out_dma[nxt_s]); out_dma[nxt_s] = nullptr; }
                            const uint32_t prev_cp0 = chunk_cp0(ch - 1), prev_ncp = chunk_ncp(ch - 1);
                            float *st_f = reinterpret_cast<float *>(slot_stage[nxt_s]);
                            pre_rd = udma_push_2d_v81(
                                g_w8a8_udma_rings[part],
                                ep_res + int64_t(q_b) * 4 * out_stride + int64_t(prev_cp0) * 64,
                                st_f + int64_t(q_b) * 4 * stage_row_elems,
                                prev_ncp * 256u, (q_e - q_b) * 4u, out_stride_b, uint32_t(stage_row_elems * 4), true, true);
                        }
                    }
                    if (ch + 1 < n_chunks)
                        enqueue_weights(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), w, nw, part, descs, nd);
                    if (ch > 0)
                        epilogue_slice(nxt_s, (ch - 1) % 3, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw, part, out_dma[nxt_s], pre_rd);
                    for (uint32_t i = 0; i < nd; ++i) udma_wait(descs[i]);
                }
                bar_wait(parts, ls);
            } else {
                hmx_compute_slot_locked(cur_s, cur_ncp * n_mats);
                epilogue_slice(cur_s, ch % 3, chunk_cp0(ch), cur_ncp, 0, 1, 0, out_dma[cur_s]);
                if (ch + 1 < n_chunks) {
                    nd = 0;
                    enqueue_weights(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), 0, 1, 0, descs, nd);
                    for (uint32_t i = 0; i < nd; ++i) udma_wait(descs[i]);
                }
            }
        }
        if (part == 0) {
            hmx_unlock();
        }
        if (can_udma_out) {
            if (out_dma[0]) { udma_wait(out_dma[0]); out_dma[0] = nullptr; }
            if (out_dma[1]) { udma_wait(out_dma[1]); out_dma[1] = nullptr; }
            if (parts >= 2u) bar_wait(parts, ls);
        }
        if (parts >= 2u) {
            const uint32_t last_s = (n_chunks - 1) & 1u;
            const uint32_t last_dw = (n_chunks - 1) % 3;
            epilogue_slice(last_s, last_dw, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts, part, out_dma[last_s]);
            if (out_dma[last_s]) { udma_wait(out_dma[last_s]); out_dma[last_s] = nullptr; }
        }
        if (ep_stats) {
            bar_wait(parts, ls);
            const int64_t r0 = M * part / parts, r1 = M * (part + 1) / parts;
            for (int64_t r = r0; r < r1; ++r) {
                HVX_Vector acc = g_hmx2_part_sq[0][r];
                for (unsigned p = 1; p < parts; ++p)
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, g_hmx2_part_sq[p][r]);
                g_row_stats[r] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(acc));
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(persistent_fn) *>(o))(p, ps); }, &persistent_fn);

    if (glu_fp16_out) {
        ddr_bypass_mark_clean(out, uint64_t(M) * uint64_t(N) * 2u);
        g_glu_fp16_fwht = {out, M, N, true};
    } else if (plain_fp16_out) {
        ddr_bypass_mark_clean(out, uint64_t(M) * uint64_t(N) * 2u);
        fp16_buf_mark(out, M, N);
    } else if (can_udma_out) {
        ddr_bypass_mark_clean(use_ep ? ep_dst : out, uint64_t(M) * uint64_t(N) * 4u);
        fp16_buf_drop(use_ep ? ep_dst : out);
    } else {
        ddr_bypass_drop_panel_or_out(use_ep ? ep_dst : out, panel_out, M, N, out_stride);
    }

    const bool can_cache_act = !use_glu_fp16 && !src_fp16 && (local_kg_tiles == KGROUP_TILES) && contiguous && (out != sources[0]) && (!use_ep || ep_dst != sources[0]);
    if (can_cache_act && (hit_act || !ddr_bypass_is_clean(sources[0], uint64_t(M) * uint64_t(K) * 4u))) {
        if (!hit_act) act_sig = kq_act_quick_sig(sources, M, K);
        g_kq_act_cache = {g_hmx_acquire_gen, sources[0], M, K, use_fwht, act_sig, true};
    } else {
        g_kq_act_cache.valid = false;
    }
    hmx_release();
    return true;
}

__attribute__((noinline)) inline bool kq_hmx_w8a8_gemm_otf_impl(
    const float *const *sources, bool contiguous,
    const unsigned char *W_panel, const unsigned char *W_up,
    float *out, int64_t M, int64_t N, int64_t K, int64_t out_stride,
    float *const *panel_out, bool use_ep, const float *ep_res, float *ep_dst, bool ep_stats,
    uint32_t unit_k, uint32_t unit_bytes, bool use_fwht, kq_rescale_fn_t rescale_fn,
    bool src_fp16 = false) {
    // For large-K (>4096) OTF projections (e.g. K=8192 Q8_0/Q6_K), use 2048-elem K-groups (64 tiles):
    // shrinks per-worker UDMA staging 4x (4.28 MB -> 1.12 MB) so M=512 fits in 1 pass + higher precision!
    const uint32_t local_kg_tiles = (K > 4096 && KGROUP_TILES > 64u && (2048u % unit_k) == 0u) ? 64u : KGROUP_TILES;
    const uint32_t local_kgroup = local_kg_tiles * 32u;
    const uint32_t kg_units = local_kgroup / unit_k;
    if (M <= 0 || M % 64 || N <= 0 || N % 64 || K <= 0 || K % unit_k) return false;

    const uint32_t n_mats = W_up ? 2u : 1u;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_col_tiles = uint32_t(N / 32);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_units_total = uint32_t(K / unit_k);
    const uint32_t n_groups = (n_units_total + kg_units - 1) / kg_units;
    const uint32_t panel_bytes = n_units_total * unit_bytes;
    const uint32_t eff_kg_units = (n_units_total < kg_units) ? n_units_total : kg_units;
    const uint32_t max_grp_bytes = (eff_kg_units * unit_bytes + 2047u) & ~2047u;

    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t max_hmx_pairs = 16u;
    const uint32_t per_pair_dw = 2 * n_groups * 128;
    const uint32_t max_dw_ring_slot = (max_hmx_pairs * per_pair_dw + 2047u) & ~2047u;
    const uint32_t dw_ring_total = 3 * max_dw_ring_slot;
    const uint32_t dma_stage_per_part = 2 * max_grp_bytes;
    const uint32_t dma_stage_total = pool_parts * dma_stage_per_part;
    if (act_bytes + da_bytes + dw_ring_total + dma_stage_total + 512 * 1024 > hmx_vtcm_bytes) return false;

    const uint32_t rem = hmx_vtcm_bytes - act_bytes - da_bytes - dw_ring_total - dma_stage_total;
    const uint32_t per_pair_wt = n_k_tiles * 2 * WT_TILE_BYTES;
    const uint32_t per_pair_bias = 2 * n_groups * 2 * BIAS_BANK_BYTES;
    const uint32_t per_pair_out = n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES;
    const uint32_t per_logical_pair = n_mats * (((per_pair_wt + per_pair_bias + per_pair_out) + 2047u) & ~2047u);
    uint32_t c_pairs = (rem / 2) / per_logical_pair;
    if (c_pairs == 0) return false;
    const uint32_t total_pairs_cap = n_col_tiles / 2;
    const uint32_t pipe_cap = (total_pairs_cap >= 16u) ? (total_pairs_cap / 8u)
                              : ((total_pairs_cap >= 8u) ? (total_pairs_cap / 4u) : 2u);
    if (c_pairs > pipe_cap) c_pairs = pipe_cap;
    if (c_pairs > max_hmx_pairs / n_mats) c_pairs = max_hmx_pairs / n_mats;
    if (c_pairs > total_pairs_cap) c_pairs = total_pairs_cap;

    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *dw_ring_base = vtcm + act_bytes + da_bytes;
    uint8_t *dw_ring[3] = { dw_ring_base, dw_ring_base + max_dw_ring_slot, dw_ring_base + 2 * max_dw_ring_slot };
    uint8_t *dma_stage_base = vtcm + hmx_vtcm_bytes - dma_stage_total;
    const uint32_t wt_off = 0;
    const uint32_t bias_off = (c_pairs * n_mats * per_pair_wt + 2047u) & ~2047u;
    const uint32_t out_off = (bias_off + c_pairs * n_mats * per_pair_bias + 2047u) & ~2047u;
    const uint32_t slot_stride = (out_off + c_pairs * n_mats * per_pair_out + 2047u) & ~2047u;
    uint8_t *slot_base[2] = { dw_ring_base + dw_ring_total, dw_ring_base + dw_ring_total + slot_stride };

    if (ep_stats) {
        auto zero_sq = [&](unsigned part, unsigned) {
            HVX_Vector *psq = g_hmx2_part_sq[part];
            for (int64_t r = 0; r < M; ++r) psq[r] = Q6_V_vzero();
        };
        parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(zero_sq) *>(o))(p, ps); }, &zero_sq);
    }

    const bool use_glu_fp16 = (W_up == nullptr) && use_fwht && contiguous && (local_kg_tiles == KGROUP_TILES)
                              && g_glu_fp16_fwht.valid && g_glu_fp16_fwht.ptr == sources[0]
                              && g_glu_fp16_fwht.M == M && g_glu_fp16_fwht.K == K;
    bool hit_act = false;
    uint32_t act_sig = 0u;
    if (use_glu_fp16) {
        g_glu_fp16_fwht.valid = false;
        if (!kq_quantize_activations_fp16_prefwht(
                reinterpret_cast<const _Float16 *>(sources[0]), vtcm, vtcm_act, vtcm_da,
                act_bytes, da_bytes, M, K, n_row_tiles_64, n_k_tiles, n_groups)) {
            hmx_release();
            return false;
        }
    } else {
        const bool act_cand = !src_fp16 && contiguous && (local_kg_tiles == KGROUP_TILES) && g_kq_act_cache.valid
                              && g_kq_act_cache.gen == pre_gen
                              && g_kq_act_cache.src0 == sources[0] && g_kq_act_cache.M == M && g_kq_act_cache.K == K
                              && g_kq_act_cache.fwht == use_fwht;
        if (act_cand) {
            act_sig = kq_act_quick_sig(sources, M, K);
            hit_act = (g_kq_act_cache.sig == act_sig);
        }
        if (!hit_act) {
            if (use_fwht)
                kq_quantize_activations_all<true>(
                    sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                    M, K, n_row_tiles_64, n_k_tiles, n_groups, local_kg_tiles, src_fp16);
            else
                kq_quantize_activations_all<false>(
                    sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
                    M, K, n_row_tiles_64, n_k_tiles, n_groups, local_kg_tiles, src_fp16);
        }
    }
    if (use_ep) ddr_bypass_ensure_hvx_readable(ep_res, uint64_t(M) * uint64_t(N) * 4u);

    const float *nt_target = use_ep ? ep_dst : out;
    const bool aligned_dst = !panel_out && !((reinterpret_cast<uintptr_t>(nt_target) | (out_stride * 4)) & 127);
    const bool use_nt = aligned_dst && (!use_ep || ep_dst != ep_res)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);

    auto prep_weights_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                                  unsigned w, unsigned nw, unsigned ring_part) {
        const uint32_t n_slot_panels = n_cp * n_mats * 2;
        const uint32_t total_tasks = n_slot_panels * n_groups;
        const uint32_t t_begin = total_tasks * w / nw, t_end = total_tasks * (w + 1) / nw;
        if (t_begin >= t_end) return;
        uint8_t *wt_base = slot_base[s] + wt_off;
        uint8_t *bias_base = slot_base[s] + bias_off;
        float *dw_base = reinterpret_cast<float *>(dw_ring[dw_slot]);
        uint8_t *st_buf[2] = {
            dma_stage_base + ring_part * dma_stage_per_part,
            dma_stage_base + ring_part * dma_stage_per_part + max_grp_bytes,
        };
        udma_ring &ring = g_w8a8_udma_rings[ring_part];
        auto issue_task = [&](uint32_t task, int b) -> udma_descriptor * {
            const uint32_t sp = task / n_groups, g = task % n_groups;
            const uint32_t pair_slot = sp >> 1, sub = sp & 1;
            const uint32_t lp = W_up ? (pair_slot >> 1) : pair_slot;
            const bool is_up = W_up && ((pair_slot & 1) != 0);
            const unsigned char *W_cur = is_up ? W_up : W_panel;
            const uint32_t global_panel = (cp0 + lp) * 2 + sub;
            const uint32_t u0 = g * kg_units;
            const uint32_t n_u = (u0 + kg_units <= n_units_total) ? kg_units : (n_units_total - u0);
            const unsigned char *src = W_cur + size_t(global_panel) * panel_bytes + size_t(u0) * unit_bytes;
            return udma_push_contig_v81(ring, src, st_buf[b], n_u * unit_bytes, true);
        };
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue_task(t_begin, 0);
        for (uint32_t task = t_begin; task < t_end; ++task) {
            const int cur = int((task - t_begin) & 1u), nxt = cur ^ 1;
            if (task + 1 < t_end) pend[nxt] = issue_task(task + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t sp = task / n_groups, g = task % n_groups;
            const uint32_t u0 = g * kg_units;
            const uint32_t n_u = (u0 + kg_units <= n_units_total) ? kg_units : (n_units_total - u0);
            const uint32_t kt0 = g * local_kg_tiles;
            uint8_t *dst_wt = wt_base + (size_t(sp >> 1) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES) + (sp & 1) * WT_TILE_BYTES;
            auto *dst_bias = reinterpret_cast<HVX_Vector *>(bias_base + ((size_t(sp) * n_groups + g) * 2) * BIAS_BANK_BYTES);
            float *dst_dw = dw_base + (size_t(sp) * n_groups + g) * 32;
            rescale_fn(st_buf[cur], n_u, dst_wt, 2 * WT_TILE_BYTES, dst_dw, dst_bias);
        }
    };

    auto epilogue_slice = [&](uint32_t s, uint32_t dw_slot, uint32_t cp0, uint32_t n_cp,
                              unsigned w, unsigned nw, unsigned part_id) {
        const uint32_t total_quads = n_row_tiles_64 * 16;
        const uint32_t q_begin = total_quads * w / nw, q_end = total_quads * (w + 1) / nw;
        if (q_begin >= q_end) return;
        kq_dispatch_epilogue(
            W_up != nullptr, use_ep, ep_stats,
            slot_base[s] + out_off, reinterpret_cast<const float *>(dw_ring[dw_slot]), vtcm_da,
            out, ep_res, ep_dst, panel_out, g_hmx2_part_sq[part_id],
            M, out_stride, cp0, n_groups, n_row_tiles_64, n_cp, q_begin, q_end, use_nt);
    };

    auto hmx_compute_slot_locked = [&](uint32_t s, uint32_t n_hmx_pairs) {
        const uint32_t n_panels = n_hmx_pairs * 2;
        const uint8_t *wt_base = slot_base[s] + wt_off;
        const uint8_t *bias_base = slot_base[s] + bias_off;
        uint8_t *out_base = slot_base[s] + out_off;
        const uint32_t cm_rng = out_cm_range();
        const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1), cvt_p_lo = cvt_ctrl(1, 1, 0);
        const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1), cvt_s_lo = cvt_ctrl(3, 1, 0);
        for (uint32_t g = 0; g < n_groups; ++g) {
            const uint32_t kt0 = g * local_kg_tiles;
            const uint32_t tiles_in_g = (kt0 + local_kg_tiles <= n_k_tiles) ? local_kg_tiles : (n_k_tiles - kt0);
            for (uint32_t p = 0; p < n_hmx_pairs; ++p) {
                const uint32_t j = p * 2;
                const uint8_t *wt_pair = wt_base + (size_t(p) * n_k_tiles + kt0) * (2 * WT_TILE_BYTES);
                load_bias_bank(bias_base + ((size_t(j + 0) * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_base + ((size_t(j + 0) * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_base + ((size_t(j + 1) * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_base + ((size_t(j + 1) * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = ((size_t(g) * n_row_tiles_64 + rt) * n_panels + j) * 2;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
                    __asm__ __volatile__(
                        "cvt.ub = acc(%0)\n" "mxmem(%4, %8):cm = cvt\n"
                        "cvt.ub = acc(%1)\n" "mxmem(%5, %8):cm = cvt\n"
                        "cvt.ub = acc(%2)\n" "mxmem(%6, %8):cm = cvt\n"
                        "cvt.ub = acc(%3)\n" "mxmem(%7, %8):cm = cvt\n"
                        :: "r"(cvt_p_hi), "r"(cvt_p_lo), "r"(cvt_s_hi), "r"(cvt_s_lo),
                           "r"(o0), "r"(o1), "r"(o2), "r"(o3), "r"(cm_rng) : "memory");
                }
            }
        }
    };

    const uint32_t total_pairs = n_col_tiles / 2;
    const uint32_t n_chunks = (total_pairs + c_pairs - 1) / c_pairs;
    auto chunk_cp0 = [&](uint32_t c) { return c * c_pairs; };
    auto chunk_ncp = [&](uint32_t c) { const uint32_t left = total_pairs - c * c_pairs; return left < c_pairs ? left : c_pairs; };

    struct {
        alignas(64) uint32_t arrived;
        alignas(64) uint32_t sense;
    } bar{0u, 0u};
    auto bar_wait = [&](unsigned parts, uint32_t &local_sense) {
        if (parts <= 1u) return;
        const uint32_t target = local_sense ^ 1u;
        local_sense = target;
        if (__atomic_fetch_add(&bar.arrived, 1u, __ATOMIC_ACQ_REL) + 1u == parts) {
            __atomic_store_n(&bar.arrived, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&bar.sense, target, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&bar.sense, __ATOMIC_ACQUIRE) != target)
                __asm__ __volatile__("pause(#4)" ::: "memory");
        }
    };

    // Single persistent parallel_parts + single hmx_lock across all OTF chunks (cuts 72 wakeups + 56 locks on 4B q_proj!).
    auto persistent_otf = [&](unsigned part, unsigned parts) {
        uint32_t ls = 0u;
        prep_weights_slice(0, 0, chunk_cp0(0), chunk_ncp(0), part, parts, part);
        bar_wait(parts, ls);
        if (part == 0) {
            if (!hmx_lock()) __builtin_trap();
        }
        for (uint32_t ch = 0; ch < n_chunks; ++ch) {
            const uint32_t cur_s = ch & 1u, nxt_s = cur_s ^ 1u;
            const uint32_t cur_ncp = chunk_ncp(ch);
            if (parts >= 2u) {
                if (part == 0) {
                    hmx_compute_slot_locked(cur_s, cur_ncp * n_mats);
                } else {
                    const unsigned w = part - 1, nw = parts - 1;
                    if (ch > 0)
                        epilogue_slice(nxt_s, (ch - 1) % 3, chunk_cp0(ch - 1), chunk_ncp(ch - 1), w, nw, part);
                    if (ch + 1 < n_chunks)
                        prep_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), w, nw, part);
                }
                bar_wait(parts, ls);
            } else {
                hmx_compute_slot_locked(cur_s, cur_ncp * n_mats);
                epilogue_slice(cur_s, ch % 3, chunk_cp0(ch), cur_ncp, 0, 1, 0);
                if (ch + 1 < n_chunks)
                    prep_weights_slice(nxt_s, (ch + 1) % 3, chunk_cp0(ch + 1), chunk_ncp(ch + 1), 0, 1, 0);
            }
        }
        if (part == 0) hmx_unlock();
        if (parts >= 2u) {
            const uint32_t last_s = (n_chunks - 1) & 1u;
            const uint32_t last_dw = (n_chunks - 1) % 3;
            epilogue_slice(last_s, last_dw, chunk_cp0(n_chunks - 1), chunk_ncp(n_chunks - 1), part, parts, part);
        }
        if (ep_stats) {
            bar_wait(parts, ls);
            const int64_t r0 = M * part / parts, r1 = M * (part + 1) / parts;
            for (int64_t r = r0; r < r1; ++r) {
                HVX_Vector acc = g_hmx2_part_sq[0][r];
                for (unsigned p = 1; p < parts; ++p)
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, g_hmx2_part_sq[p][r]);
                g_row_stats[r] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(acc));
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(persistent_otf) *>(o))(p, ps); }, &persistent_otf);

    ddr_bypass_drop_panel_or_out(use_ep ? ep_dst : out, panel_out, M, N, out_stride);
    const bool can_cache_act = !use_glu_fp16 && !src_fp16 && (local_kg_tiles == KGROUP_TILES) && contiguous && (out != sources[0]) && (!use_ep || ep_dst != sources[0]);
    if (can_cache_act && (hit_act || !ddr_bypass_is_clean(sources[0], uint64_t(M) * uint64_t(K) * 4u))) {
        if (!hit_act) act_sig = kq_act_quick_sig(sources, M, K);
        g_kq_act_cache = {g_hmx_acquire_gen, sources[0], M, K, use_fwht, act_sig, true};
    } else {
        g_kq_act_cache.valid = false;
    }
    hmx_release();
    return true;
}

__attribute__((noinline)) inline bool q8_0_w8a8_pair_32_impl(
    const float *const *sources, bool contiguous, const unsigned char *panel_a, const unsigned char *panel_b,
    int64_t M, int64_t K, float *out_a, float *out_b) {
    if (M < 128 || (M % 64) != 0 || K <= 0 || (K % 64) != 0) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(K / 32);
    const uint32_t n_pairs_total = uint32_t(K / 64);
    const uint32_t kg_pairs = KGROUP / 64;
    const uint32_t n_groups = (n_pairs_total + kg_pairs - 1) / kg_pairs;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t wt_bytes = (n_k_tiles * 2 * WT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t bias_bytes = (2 * n_groups * 2 * BIAS_BANK_BYTES + 2047u) & ~2047u;
    const uint32_t dw_bytes = (2 * n_groups * 128 + 2047u) & ~2047u;
    const uint32_t out_bytes = (n_groups * n_row_tiles_64 * 4 * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t max_grp_bytes = (kg_pairs * q8_0_pair_bytes + 2047u) & ~2047u;
    const uint32_t st_total = 2 * n_groups * max_grp_bytes;
    if (act_bytes + da_bytes + wt_bytes + bias_bytes + dw_bytes + out_bytes + st_total > hmx_vtcm_bytes)
        return false;

    const uint64_t pre_gen = g_hmx_acquire_gen;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *wt_base = vtcm + act_bytes + da_bytes;
    uint8_t *bias_base = wt_base + wt_bytes;
    float *dw_base = reinterpret_cast<float *>(bias_base + bias_bytes);
    uint8_t *out_base = reinterpret_cast<uint8_t *>(dw_base) + dw_bytes;
    uint8_t *st_base = out_base + out_bytes;

    const uint32_t act_sig = contiguous ? kq_act_quick_sig(sources, M, K) : 0u;
    const bool hit_act = contiguous && g_kq_act_cache.valid && g_kq_act_cache.gen == pre_gen
                         && g_kq_act_cache.src0 == sources[0] && g_kq_act_cache.M == M && g_kq_act_cache.K == K
                         && g_kq_act_cache.fwht && g_kq_act_cache.sig == act_sig;
    if (!hit_act) {
        kq_quantize_activations_all<true>(
            sources, contiguous, vtcm, vtcm_act, vtcm_da, act_bytes, da_bytes,
            M, K, n_row_tiles_64, n_k_tiles, n_groups);
    }

    const uint32_t total_tasks = 2 * n_groups;
    float *pout[2] = {out_a, out_b};
    const uint32_t total_quads = n_row_tiles_64 * 16;
    struct {
        alignas(64) uint32_t arrived;
        alignas(64) uint32_t sense;
    } bar{0u, 0u};
    auto bar_wait = [&](unsigned parts, uint32_t &local_sense) {
        if (parts <= 1u) return;
        const uint32_t target = local_sense ^ 1u;
        local_sense = target;
        if (__atomic_fetch_add(&bar.arrived, 1u, __ATOMIC_ACQ_REL) + 1u == parts) {
            __atomic_store_n(&bar.arrived, 0u, __ATOMIC_RELAXED);
            __atomic_store_n(&bar.sense, target, __ATOMIC_RELEASE);
        } else {
            while (__atomic_load_n(&bar.sense, __ATOMIC_ACQUIRE) != target)
                __asm__ __volatile__("pause(#4)" ::: "memory");
        }
    };
    auto pair_fn = [&](unsigned part, unsigned parts) {
        uint32_t ls = 0u;
        for (uint32_t t = part; t < total_tasks; t += parts) {
            const uint32_t sub = t / n_groups, g = t % n_groups;
            const unsigned char *src_p = sub ? panel_b : panel_a;
            const uint32_t p0 = g * kg_pairs;
            const uint32_t np = (p0 + kg_pairs <= n_pairs_total) ? kg_pairs : (n_pairs_total - p0);
            uint8_t *sb = st_base + size_t(t) * max_grp_bytes;
            memcpy(sb, src_p + size_t(p0) * q8_0_pair_bytes, size_t(np) * q8_0_pair_bytes);
            const uint32_t kt0 = g * KGROUP_TILES;
            rescale_q8_0_superblock_vtcm<true>(
                sb, np, wt_base + size_t(kt0) * (2 * WT_TILE_BYTES) + sub * WT_TILE_BYTES, 2 * WT_TILE_BYTES,
                dw_base + (size_t(sub) * n_groups + g) * 32,
                reinterpret_cast<HVX_Vector *>(bias_base + ((size_t(sub) * n_groups + g) * 2) * BIAS_BANK_BYTES));
        }
        bar_wait(parts, ls);
        if (part == 0) {
            const uint32_t cm_rng = out_cm_range();
            const uint32_t cvt_p_hi = cvt_ctrl(0, 0, 1), cvt_p_lo = cvt_ctrl(1, 1, 0);
            const uint32_t cvt_s_hi = cvt_ctrl(2, 0, 1), cvt_s_lo = cvt_ctrl(3, 1, 0);
            if (!hmx_lock()) __builtin_trap();
            for (uint32_t g = 0; g < n_groups; ++g) {
                const uint32_t kt0 = g * KGROUP_TILES;
                const uint32_t tiles_in_g = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
                const uint8_t *wt_pair = wt_base + size_t(kt0) * (2 * WT_TILE_BYTES);
                load_bias_bank(bias_base + ((0u * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 0);
                load_bias_bank(bias_base + ((0u * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 1);
                load_bias_bank(bias_base + ((1u * n_groups + g) * 2 + 0) * BIAS_BANK_BYTES, 2);
                load_bias_bank(bias_base + ((1u * n_groups + g) * 2 + 1) * BIAS_BANK_BYTES, 3);
                for (uint32_t rt = 0; rt < n_row_tiles_64; ++rt) {
                    const uint8_t *act_base = vtcm_act + (size_t(rt) * n_k_tiles + kt0) * ACT_TILE_BYTES;
                    const size_t oidx = (size_t(g) * n_row_tiles_64 + rt) * 4;
                    uint8_t *o0 = out_base + (oidx + 0) * ACT_TILE_BYTES;
                    uint8_t *o1 = out_base + (oidx + 1) * ACT_TILE_BYTES;
                    uint8_t *o2 = out_base + (oidx + 2) * ACT_TILE_BYTES;
                    uint8_t *o3 = out_base + (oidx + 3) * ACT_TILE_BYTES;
                    __asm__ __volatile__("mxclracc\n" ::: "memory");
                    for (uint32_t kt = 0; kt < tiles_in_g; kt += 32u) {
                        const uint32_t n_kt = (tiles_in_g - kt < 32u) ? (tiles_in_g - kt) : 32u;
                        const uint32_t a_r = act_sm_range(n_kt);
                        const uint32_t w_r = wt_b_range(n_kt * (2 * WT_TILE_BYTES));
                        const uint8_t *a_ptr = act_base + size_t(kt) * ACT_TILE_BYTES;
                        const uint8_t *w_ptr = wt_pair + size_t(kt) * (2 * WT_TILE_BYTES);
                        __asm__ __volatile__(
                            "{\n"
                            "    activation.ub = mxmem(%0, %1):deep:cm\n"
                            "    weight.b = mxmem(%2, %3):deep\n"
                            "}\n"
                            :: "r"(a_ptr), "r"(a_r), "r"(w_ptr), "r"(w_r) : "memory");
                    }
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
        }
        bar_wait(parts, ls);
        const uint32_t qb = total_quads * part / parts, qe = total_quads * (part + 1) / parts;
        if (qb < qe)
            kq_epilogue_gemm_chunk<false, false>(
                out_base, dw_base, vtcm_da, nullptr, nullptr, nullptr, pout, nullptr,
                M, 32, 0, n_groups, n_row_tiles_64, 1, qb, qe, false);
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(pair_fn) *>(o))(p, ps); }, &pair_fn);

    ddr_bypass_drop_overlap(out_a, uint64_t(M) * 32u * 4u);
    ddr_bypass_drop_overlap(out_b, uint64_t(M) * 32u * 4u);
    g_kq_act_cache = {g_hmx_acquire_gen, sources[0], M, K, true, act_sig, contiguous};
    hmx_release();
    return true;
}

template <int64_t K, int64_t M, class SourceAt>
inline bool q8_0_hmx_w8a8_pair_run(SourceAt source_at, const unsigned char *base_a, const unsigned char *base_b,
                                   int64_t rows, float *out_a, float *out_b) {
    if constexpr (M < 128 || (M % 64) != 0 || (K % 64) != 0) {
        (void)source_at; (void)base_a; (void)base_b; (void)rows; (void)out_a; (void)out_b;
        return false;
    } else {
        if (rows != 32) return false;
        if (!prepare_q8_0(base_a, rows, K) || !prepare_q8_0(base_b, rows, K)) return false;
        const float *sources[M];
        bool contiguous = true;
        for (int64_t m = 0; m < M; ++m) {
            sources[m] = source_at(m);
            if (m > 0 && sources[m] != sources[0] + m * K) contiguous = false;
        }
        return q8_0_w8a8_pair_32_impl(sources, contiguous, base_a, base_b, M, K, out_a, out_b);
    }
}

__attribute__((noinline)) inline bool kq_hmx_w8a8_dispatch(
    const float *const *sources, bool contiguous, const unsigned char *base, const unsigned char *base_b,
    int64_t M, int64_t rows, int64_t K, float *out, int64_t out_stride, float *const *panel_out,
    uint32_t fid, uint32_t unit_k, uint32_t unit_bytes, bool use_fwht, kq_rescale_fn_t rfn) {
    const uint32_t fw = use_fwht ? 1u : 0u;
    // Skip pre-packing interleaved panel_out projections (e.g. 4B q_proj: 82 MB across 4 layers)
    // so all 16 layers' hot dense & MLP projections fit 100% inside 1,664 MB per-part delayed arenas!
    const bool try_pack = (panel_out == nullptr);
    const unsigned char *pk_a = try_pack ? kq_w8a8_get_or_pack_impl(base, rows, K, fid, fw, unit_k, unit_bytes, rfn) : nullptr;
    const unsigned char *pk_b = (try_pack && base_b) ? kq_w8a8_get_or_pack_impl(base_b, rows, K, fid, fw, unit_k, unit_bytes, rfn) : nullptr;
    const bool use_packed = (pk_a != nullptr) && (!base_b || pk_b != nullptr);

    hmx_epilogue_t &ep = g_hmx_epilogue;
    const bool use_ep = ep.armed && !base_b && !panel_out && ep.mm_out == out && ep.rows == M
                        && ep.cols == rows && out_stride == rows
                        && (!ep.row_stats || (M <= 2048 && rows / q8_0_panel_rows <= 256));
    const float *const ep_res = use_ep ? ep.residual : nullptr;
    float *const ep_dst = use_ep ? ep.dst : nullptr;
    const bool ep_stats = use_ep && ep.row_stats;

    const bool is_plain_fp16_in = (!base_b) && contiguous && fp16_buf_is(sources[0], M, K);
    auto run_once = [&](const float *const *srcs, bool contig, int64_t cur_M,
                        float *cur_out, const float *cur_res, float *cur_dst, bool cur_stats) -> bool {
        if (use_packed)
            return kq_hmx_w8a8_gemm_packed_impl(
                srcs, contig, pk_a, pk_b, cur_out, cur_M, rows, K, out_stride,
                panel_out, use_ep, cur_res, cur_dst, cur_stats, use_fwht, is_plain_fp16_in);
        return kq_hmx_w8a8_gemm_otf_impl(
            srcs, contig, base, base_b, cur_out, cur_M, rows, K, out_stride,
            panel_out, use_ep, cur_res, cur_dst, cur_stats, unit_k, unit_bytes, use_fwht, rfn, is_plain_fp16_in);
    };

    if (!use_packed) g_fp16_out_arm = false;
    const kq_glu_fp16_fwht_t saved_glu = g_glu_fp16_fwht;
    bool ok = run_once(sources, contiguous, M, out, ep_res, ep_dst, ep_stats);
    if (!ok && M > 256 && !panel_out) {
        g_act_handoff.produce = false;
        g_fp16_out_arm = false;
        const bool is_glu_fp16_in = (!base_b) && use_fwht && contiguous && saved_glu.valid
                                    && saved_glu.ptr == sources[0] && saved_glu.M == M && saved_glu.K == K;
        // Split M into power-of-2 / 64-aligned pieces (e.g. 2048 -> 4x512 or 2x1024) until VTCM fits.
        for (int64_t chunk = (M / 128) * 64; chunk >= 64 && !ok; chunk = (chunk / 128) * 64) {
            if (M % chunk != 0) continue;
            alignas(64) static float s_split_stats[2048];
            bool all_ok = true;
            for (int64_t off = 0; off < M; off += chunk) {
                const float *m_fp16_ptr = reinterpret_cast<const float *>(reinterpret_cast<const _Float16 *>(sources[0]) + off * K);
                const float *const *m_srcs = (is_glu_fp16_in || is_plain_fp16_in) ? &m_fp16_ptr : (sources + off);
                if (is_glu_fp16_in) g_glu_fp16_fwht = {m_fp16_ptr, chunk, K, true};
                else g_glu_fp16_fwht.valid = false;
                if (!run_once(m_srcs, contiguous, chunk, out + off * out_stride,
                              use_ep ? ep_res + off * out_stride : nullptr,
                              use_ep ? ep_dst + off * out_stride : nullptr, ep_stats)) {
                    all_ok = false;
                    break;
                }
                if (use_ep && ep_stats)
                    for (int64_t r = 0; r < chunk; ++r) s_split_stats[off + r] = g_row_stats[r];
            }
            if (all_ok) {
                if (use_ep && ep_stats)
                    for (int64_t r = 0; r < M; ++r) g_row_stats[r] = s_split_stats[r];
                ok = true;
            }
        }
    }
    g_fp16_out_arm = false;
    if (!ok) return false;
    g_act_handoff.valid = false;
    g_act_handoff.consume = false;
    g_act_handoff.produce = false;
    ep.armed = false;
    ep.consumed = false;
    if (use_ep) {
        if (ep_stats) g_row_stats_board = {ep_dst, M, rows};
        ep.dst = ep_dst;
        ep.consumed = true;
    }
    return true;
}

template <kq_encoding F, int64_t K, int64_t M, class SourceAt>
inline bool kq_hmx_w8a8_run(SourceAt source_at, const unsigned char *base, const unsigned char *base_b,
                            int64_t rows, float *out, int64_t out_stride, float *const *panel_out) {
    if constexpr (M < 128 || (M % 64) != 0 || (K % (32 * kq_format<F>::unit_tiles)) != 0
                  || (F != kq_encoding::q4_k && F != kq_encoding::q5_k && F != kq_encoding::q6_k)) {
        (void)source_at; (void)base; (void)base_b; (void)rows; (void)out; (void)out_stride; (void)panel_out;
        g_fp16_out_arm = false;
        return false;
    } else {
        if (rows <= 0 || (rows % 64) != 0) { g_fp16_out_arm = false; return false; }
        if (!prepare_kq<F>(base, rows, K)) { g_fp16_out_arm = false; return false; }
        if (base_b && !prepare_kq<F>(base_b, rows, K)) { g_fp16_out_arm = false; return false; }
        constexpr bool use_fwht =
#if defined(FTT_W8A8_FWHT_ALL)
            true;
#else
            (K > 4096) || (F == kq_encoding::q6_k);
#endif
        const float *sources[M];
        bool contiguous = true;
        for (int64_t m = 0; m < M; ++m) {
            sources[m] = source_at(m);
            if (m > 0 && sources[m] != sources[0] + m * K) contiguous = false;
        }
        using fmt = kq_format<F>;
        return kq_hmx_w8a8_dispatch(
            sources, contiguous, base, base_b, M, rows, K, out, out_stride, panel_out,
            static_cast<uint32_t>(F), uint32_t(32 * fmt::unit_tiles), uint32_t(fmt::unit_bytes),
            use_fwht, kq_rescale_fn<F, use_fwht>());
    }
}

template <int64_t K, int64_t M, class SourceAt>
inline bool q8_0_hmx_w8a8_rows(SourceAt source_at, const unsigned char *base, int64_t rows,
                               float *out, int64_t out_stride, float *const *panel_out) {
    if constexpr (M < 128 || (M % 64) != 0 || K <= 0 || (K % 64) != 0) {
        (void)source_at; (void)base; (void)rows; (void)out; (void)out_stride; (void)panel_out;
        g_fp16_out_arm = false;
        return false;
    } else {
        if (rows <= 0 || (rows % 64) != 0) { g_fp16_out_arm = false; return false; }
        if (!prepare_q8_0(base, rows, K)) { g_fp16_out_arm = false; return false; }
        const float *sources[M];
        bool contiguous = true;
        for (int64_t m = 0; m < M; ++m) {
            sources[m] = source_at(m);
            if (m > 0 && sources[m] != sources[0] + m * K) contiguous = false;
        }
        return kq_hmx_w8a8_dispatch(
            sources, contiguous, base, nullptr, M, rows, K, out, out_stride, panel_out,
            static_cast<uint32_t>(kq_encoding::q8_0), 64u, uint32_t(q8_0_pair_bytes),
            /*use_fwht=*/true, &rescale_q8_0_superblock_vtcm<true>);
    }
}

template <int64_t K, int64_t M, class SourceAt>
inline bool q8_0_hmx_w8a8_glu(SourceAt source_at, const unsigned char *gate_base,
                              const unsigned char *up_base, int64_t rows,
                              float *out, int64_t out_stride) {
    if constexpr (M < 128 || (M % 64) != 0 || K <= 0 || (K % 64) != 0) {
        (void)source_at; (void)gate_base; (void)up_base; (void)rows; (void)out; (void)out_stride;
        g_fp16_out_arm = false;
        return false;
    } else {
        if (rows <= 0 || (rows % 64) != 0) { g_fp16_out_arm = false; return false; }
        if (!prepare_q8_0(gate_base, rows, K) || !prepare_q8_0(up_base, rows, K)) {
            g_fp16_out_arm = false;
            return false;
        }
        const float *sources[M];
        bool contiguous = true;
        for (int64_t m = 0; m < M; ++m) {
            sources[m] = source_at(m);
            if (m > 0 && sources[m] != sources[0] + m * K) contiguous = false;
        }
        return kq_hmx_w8a8_dispatch(
            sources, contiguous, gate_base, up_base, M, rows, K, out, out_stride, nullptr,
            static_cast<uint32_t>(kq_encoding::q8_0), 64u, uint32_t(q8_0_pair_bytes),
            /*use_fwht=*/true, &rescale_q8_0_superblock_vtcm<true>);
    }
}

__attribute__((always_inline)) inline void kq_quantize_act_quad_groups(
    uint8_t *tile_row_base, float *vtcm_da, int64_t M, int64_t r0,
    float *b0, float *b1, float *b2, float *b3,
    uint32_t rg, uint32_t n_k_tiles, uint32_t n_groups, bool use_fwht,
    bool has_mx, HVX_Vector mx0, HVX_Vector mx1, HVX_Vector mx2, HVX_Vector mx3) {
    if (n_groups == 1u) {
        if (use_fwht)
            kq_quantize_act_quad_vtcm<true>(tile_row_base, vtcm_da + r0, b0, b1, b2, b3, rg, 0, n_k_tiles);
        else if (has_mx)
            kq_quantize_act_quad_finish(tile_row_base, vtcm_da + r0, b0, b1, b2, b3, rg, 0, n_k_tiles, mx0, mx1, mx2, mx3);
        else
            kq_quantize_act_quad_vtcm<false>(tile_row_base, vtcm_da + r0, b0, b1, b2, b3, rg, 0, n_k_tiles);
        return;
    }
    for (uint32_t g = 0; g < n_groups; ++g) {
        const uint32_t kt0 = g * KGROUP_TILES;
        const uint32_t n_kt = (kt0 + KGROUP_TILES <= n_k_tiles) ? KGROUP_TILES : (n_k_tiles - kt0);
        const uint32_t k0 = kt0 * 32;
        if (use_fwht)
            kq_quantize_act_quad_vtcm<true>(tile_row_base, vtcm_da + size_t(g) * M + r0,
                b0 + k0, b1 + k0, b2 + k0, b3 + k0, rg, kt0, n_kt);
        else
            kq_quantize_act_quad_vtcm<false>(tile_row_base, vtcm_da + size_t(g) * M + r0,
                b0 + k0, b1 + k0, b2 + k0, b3 + k0, rg, kt0, n_kt);
    }
}

// Helper: publish only the 9 signature floats of rows {0, M/2, M-1} when bulk DDR write is skipped,
// and immediately clean+invalidate those 3 cache lines so no dirty L2 lines survive into later dst_bypass=1 writes.
inline void kq_write_sig_quad_rows(float *dst, int64_t M, int64_t N, uint32_t q, uint32_t total_quads,
                                   const float *b0, const float *b3) {
    auto clean_row_sig = [&](float *r) {
        ddr_bypass_clean_line(&r[0]);
        ddr_bypass_clean_line(&r[N >> 1]);
        ddr_bypass_clean_line(&r[N - 1]);
    };
    if (q == 0) {
        dst[0] = b0[0]; dst[N >> 1] = b0[N >> 1]; dst[N - 1] = b0[N - 1];
        clean_row_sig(dst);
    } else if (q == uint32_t(M >> 3)) {
        float *dm = dst + (M >> 1) * N;
        dm[0] = b0[0]; dm[N >> 1] = b0[N >> 1]; dm[N - 1] = b0[N - 1];
        clean_row_sig(dm);
    }
    if (q == total_quads - 1u) {
        float *de = dst + (M - 1) * N;
        de[0] = b3[0]; de[N >> 1] = b3[N >> 1]; de[N - 1] = b3[N - 1];
        clean_row_sig(de);
    }
}

// Single-pass VTCM FP16 -> W8A8 activation quantization (for fused paged_attention_combine inside attention_prefill_hmx):
// zero DDR traffic, 64-wide FP16 absmax & quantization directly from top-of-VTCM FP16 O/sum into VTCM[0..act_bytes)!
__attribute__((noinline)) inline void kq_quantize_vtcm_fp16_to_w8a8(
    const _Float16 *src_vtcm, float *sig_dst, uint8_t *vtcm_act, float *vtcm_da,
    int64_t M, int64_t N) {
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t n_vec64 = n_k_tiles >> 1;
    const uint32_t total_quads = n_row_tiles_64 * 16;
    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        const HVX_Vector v_abs_hf = Q6_Vh_vsplat_R(0x7fff);
        const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
        auto hmax_hf = [](HVX_Vector v) -> float {
            for (int s = 64; s >= 2; s >>= 1) v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, s));
            const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(v)), 0);
            float f; memcpy(&f, &bits, 4);
            return f;
        };
        auto splat_hf = [](float x) -> HVX_Vector {
            const HVX_Vector vf = hvx_f32(x);
            return Q6_Vhf_vcvt_VsfVsf(vf, vf);
        };
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            const _Float16 *h0 = src_vtcm + (r0 + 0) * N;
            const _Float16 *h1 = src_vtcm + (r0 + 1) * N;
            const _Float16 *h2 = src_vtcm + (r0 + 2) * N;
            const _Float16 *h3 = src_vtcm + (r0 + 3) * N;
            if (q == 0) {
                sig_dst[0] = float(h0[0]); sig_dst[N >> 1] = float(h0[N >> 1]); sig_dst[N - 1] = float(h0[N - 1]);
                ddr_bypass_clean_line(&sig_dst[0]); ddr_bypass_clean_line(&sig_dst[N >> 1]); ddr_bypass_clean_line(&sig_dst[N - 1]);
            } else if (q == uint32_t(M >> 3)) {
                float *dm = sig_dst + (M >> 1) * N;
                dm[0] = float(h0[0]); dm[N >> 1] = float(h0[N >> 1]); dm[N - 1] = float(h0[N - 1]);
                ddr_bypass_clean_line(&dm[0]); ddr_bypass_clean_line(&dm[N >> 1]); ddr_bypass_clean_line(&dm[N - 1]);
            }
            if (q == total_quads - 1u) {
                float *de = sig_dst + (M - 1) * N;
                de[0] = float(h3[0]); de[N >> 1] = float(h3[N >> 1]); de[N - 1] = float(h3[N - 1]);
                ddr_bypass_clean_line(&de[0]); ddr_bypass_clean_line(&de[N >> 1]); ddr_bypass_clean_line(&de[N - 1]);
            }
            const HVX_Vector *b0 = reinterpret_cast<const HVX_Vector *>(h0);
            const HVX_Vector *b1 = reinterpret_cast<const HVX_Vector *>(h1);
            const HVX_Vector *b2 = reinterpret_cast<const HVX_Vector *>(h2);
            const HVX_Vector *b3 = reinterpret_cast<const HVX_Vector *>(h3);
            HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
            for (uint32_t v = 0; v < n_vec64; ++v) {
                mx0 = Q6_Vhf_vmax_VhfVhf(mx0, Q6_V_vand_VV(b0[v], v_abs_hf));
                mx1 = Q6_Vhf_vmax_VhfVhf(mx1, Q6_V_vand_VV(b1[v], v_abs_hf));
                mx2 = Q6_Vhf_vmax_VhfVhf(mx2, Q6_V_vand_VV(b2[v], v_abs_hf));
                mx3 = Q6_Vhf_vmax_VhfVhf(mx3, Q6_V_vand_VV(b3[v], v_abs_hf));
            }
            const float a0 = hmax_hf(mx0), a1 = hmax_hf(mx1), a2 = hmax_hf(mx2), a3 = hmax_hf(mx3);
            vtcm_da[r0 + 0] = a0 * (1.0f / 127.0f);
            vtcm_da[r0 + 1] = a1 * (1.0f / 127.0f);
            vtcm_da[r0 + 2] = a2 * (1.0f / 127.0f);
            vtcm_da[r0 + 3] = a3 * (1.0f / 127.0f);
            uint8_t *dst_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            if (a0 >= 0.01f && a1 >= 0.01f && a2 >= 0.01f && a3 >= 0.01f) {
                const HVX_Vector iv0 = splat_hf(127.0f / a0), iv1 = splat_hf(127.0f / a1);
                const HVX_Vector iv2 = splat_hf(127.0f / a2), iv3 = splat_hf(127.0f / a3);
                for (uint32_t v = 0; v < n_vec64; ++v) {
                    const HVX_Vector hf0 = Q6_Vhf_vmpy_VhfVhf(b0[v], iv0);
                    const HVX_Vector hf1 = Q6_Vhf_vmpy_VhfVhf(b1[v], iv1);
                    const HVX_Vector hf2 = Q6_Vhf_vmpy_VhfVhf(b2[v], iv2);
                    const HVX_Vector hf3 = Q6_Vhf_vmpy_VhfVhf(b3[v], iv3);
                    const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                    const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                    const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                }
            } else {
                const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
                const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
                const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
                const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
                for (uint32_t v = 0; v < n_vec64; ++v) {
                    const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b0[v]));
                    const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b1[v]));
                    const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b2[v]));
                    const HVX_VectorPair w3 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b3[v]));
                    const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w0), inv0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w0), inv0))));
                    const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w1), inv1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w1), inv1))));
                    const HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w2), inv2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w2), inv2))));
                    const HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                        Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w3), inv3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w3), inv3))));
                    const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                    const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                    const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                    reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                        Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);
}

// Fused 129 GB/s UDMA RMSNorm + optional NT FP32 write + direct VTCM W8A8 activation quantization handoff:
// eliminates L2-cached 30 GB/s norm reads, dead DDR writes (when skip_ddr_write=true), and downstream quantize!
__attribute__((noinline)) inline bool norm_apply_w8a8_handoff_impl(
    const float *src, const float *scale, const float *bias, float *dst, const float *inv_std,
    int64_t M, int64_t N, bool skip_ddr_write = false, bool use_fwht = false) {
    if (M < 128 || (M % 64) != 0 || N <= 0 || (N % 64) != 0 || N > 4096) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1u) / KGROUP_TILES;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    const uint32_t wb_bytes = (uint32_t(2 * N * 4) + 2047u) & ~2047u;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + wb_bytes + stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    float *vtcm_sc = reinterpret_cast<float *>(vtcm + act_bytes + da_bytes);
    float *vtcm_bi = vtcm_sc + N;
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    {
        HVX_Vector *sc_dst = reinterpret_cast<HVX_Vector *>(vtcm_sc);
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt)
            sc_dst[kt] = *reinterpret_cast<const HVX_UVector *>(scale + 32 * kt);
    }
    bool has_bias = false;
    {
        HVX_Vector nz = Q6_V_vzero();
        for (uint32_t kt = 0; kt < n_k_tiles; ++kt)
            nz = Q6_V_vor_VV(nz, *reinterpret_cast<const HVX_UVector *>(bias + 32 * kt));
        for (int s = 64; s >= 4; s >>= 1) nz = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, s));
        has_bias = (Q6_R_vextract_VR(nz, 0) != 0);
        if (has_bias) {
            HVX_Vector *bi_dst = reinterpret_cast<HVX_Vector *>(vtcm_bi);
            for (uint32_t kt = 0; kt < n_k_tiles; ++kt)
                bi_dst[kt] = *reinterpret_cast<const HVX_UVector *>(bias + 32 * kt);
        }
    }

    const bool use_bypass = (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        ddr_bypass_flush_if_needed(src, uint64_t(M) * uint64_t(N) * 4u);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (N * 4)) & 127)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u)
                        && (dst != src);
    const uint32_t total_quads = n_row_tiles_64 * 16;

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) {
            return udma_push_contig_v81(ring, src + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector *__restrict wv = reinterpret_cast<const HVX_Vector *>(vtcm_sc);
        const HVX_Vector *__restrict bv = reinterpret_cast<const HVX_Vector *>(vtcm_bi);
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *b0 = reinterpret_cast<float *>(sbuf[cur]);
            float *b1 = b0 + N, *b2 = b1 + N, *b3 = b2 + N;
            float *d0 = dst + (r0 + 0) * N, *d1 = d0 + N, *d2 = d1 + N, *d3 = d2 + N;
            const HVX_Vector iv0 = hvx_f32(inv_std[r0 + 0]), iv1 = hvx_f32(inv_std[r0 + 1]);
            const HVX_Vector iv2 = hvx_f32(inv_std[r0 + 2]), iv3 = hvx_f32(inv_std[r0 + 3]);
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(b0), *v1 = reinterpret_cast<HVX_Vector *>(b1);
            HVX_Vector *v2 = reinterpret_cast<HVX_Vector *>(b2), *v3 = reinterpret_cast<HVX_Vector *>(b3);
            HVX_Vector mx0 = Q6_V_vzero(), mx1 = Q6_V_vzero(), mx2 = Q6_V_vzero(), mx3 = Q6_V_vzero();
            if (!has_bias && skip_ddr_write) {
                // Fast fused RMSNorm + amax tracking (zero bias load/add, zero second amax scan!)
                for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
                    const HVX_Vector w = wv[kt];
                    const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0[kt], iv0), w);
                    const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1[kt], iv1), w);
                    const HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2[kt], iv2), w);
                    const HVX_Vector y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v3[kt], iv3), w);
                    mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(y0, sign_mask));
                    mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(y1, sign_mask));
                    mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(y2, sign_mask));
                    mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(y3, sign_mask));
                    v0[kt] = y0; v1[kt] = y1; v2[kt] = y2; v3[kt] = y3;
                }
            } else {
                for (uint32_t kt = 0; kt < n_k_tiles; ++kt) {
                    const HVX_Vector w = wv[kt];
                    HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v0[kt], iv0), w);
                    HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v1[kt], iv1), w);
                    HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v2[kt], iv2), w);
                    HVX_Vector y3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v3[kt], iv3), w);
                    if (has_bias) {
                        const HVX_Vector b = bv[kt];
                        y0 = Q6_Vsf_vadd_VsfVsf(y0, b); y1 = Q6_Vsf_vadd_VsfVsf(y1, b);
                        y2 = Q6_Vsf_vadd_VsfVsf(y2, b); y3 = Q6_Vsf_vadd_VsfVsf(y3, b);
                    }
                    mx0 = Q6_Vsf_vmax_VsfVsf(mx0, Q6_V_vand_VV(y0, sign_mask));
                    mx1 = Q6_Vsf_vmax_VsfVsf(mx1, Q6_V_vand_VV(y1, sign_mask));
                    mx2 = Q6_Vsf_vmax_VsfVsf(mx2, Q6_V_vand_VV(y2, sign_mask));
                    mx3 = Q6_Vsf_vmax_VsfVsf(mx3, Q6_V_vand_VV(y3, sign_mask));
                    v0[kt] = y0; v1[kt] = y1; v2[kt] = y2; v3[kt] = y3;
                    if (!skip_ddr_write) {
                        const int64_t off = int64_t(kt) * 32;
                        if (use_nt) {
                            hvx_store_nt_aligned(d0 + off, y0, q_all);
                            hvx_store_nt_aligned(d1 + off, y1, q_all);
                            hvx_store_nt_aligned(d2 + off, y2, q_all);
                            hvx_store_nt_aligned(d3 + off, y3, q_all);
                        } else {
                            hmx2_store_row(d0 + off, y0); hmx2_store_row(d1 + off, y1);
                            hmx2_store_row(d2 + off, y2); hmx2_store_row(d3 + off, y3);
                        }
                    }
                }
            }
            if (skip_ddr_write) kq_write_sig_quad_rows(dst, M, N, q, total_quads, b0, b3);
            uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
            kq_quantize_act_quad_groups(tile_row_base, vtcm_da, M, r0, b0, b1, b2, b3,
                rg, n_k_tiles, n_groups, use_fwht, true, mx0, mx1, mx2, mx3);
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (!skip_ddr_write) ddr_bypass_drop_overlap(dst, uint64_t(M) * uint64_t(N) * 4u);
    // Compute quick signature directly from dst (for g_kq_act_cache verification on downstream W8A8 GEMMs).
    const float *s_ptrs[3] = { dst, dst + (M >> 1) * N, dst + (M - 1) * N };
    uint32_t h = 2166136261u;
    auto mix = [&](float f) { uint32_t b; memcpy(&b, &f, 4); h = (h ^ b) * 16777619u; };
    for (int i = 0; i < 3; ++i) { mix(s_ptrs[i][0]); mix(s_ptrs[i][N >> 1]); mix(s_ptrs[i][N - 1]); }
    g_kq_act_cache = {g_hmx_acquire_gen, dst, M, N, use_fwht, h, true};
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

inline uint32_t kq_quick_sig_contig(const float *dst, int64_t M, int64_t N) {
    const float *s_ptrs[3] = { dst, dst + (M >> 1) * N, dst + (M - 1) * N };
    uint32_t h = 2166136261u;
    auto mix = [&](float f) { uint32_t b; memcpy(&b, &f, 4); h = (h ^ b) * 16777619u; };
    for (int i = 0; i < 3; ++i) { mix(s_ptrs[i][0]); mix(s_ptrs[i][N >> 1]); mix(s_ptrs[i][N - 1]); }
    return h;
}

// Fused 129 GB/s UDMA paged_attention_combine (+ optional direct VTCM W8A8 handoff to attn_o):
// replaces L2-cached 30 GB/s HVX loads and eliminates attn_o's 4 MB DDR activation read/write on 1.7B!
__attribute__((noinline)) inline bool paged_attention_combine_w8a8_handoff_impl(
    const float *acc, const float *sum, float *dst,
    int64_t M, int64_t N, int64_t head_dim, bool do_w8a8_handoff,
    bool skip_ddr_write = false, bool use_fwht = false) {
    if (M < 128 || (M % 64) != 0 || N <= 0 || (N % 64) != 0
        || head_dim <= 0 || (head_dim % 32) != 0 || (N % head_dim) != 0)
        return false;
    if (do_w8a8_handoff && N > 4096) return false;
    const bool skip_ddr = do_w8a8_handoff && skip_ddr_write;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1u) / KGROUP_TILES;
    const uint32_t act_bytes = do_w8a8_handoff ? ((n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u) : 0u;
    const uint32_t da_bytes = do_w8a8_handoff ? ((uint32_t(n_groups * M * 4) + 2047u) & ~2047u) : 0u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * quad_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || act_bytes + da_bytes + stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;

    const bool use_bypass = (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass)
        ddr_bypass_flush_if_needed(acc, uint64_t(M) * uint64_t(N) * 4u);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (N * 4)) & 127)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);
    const uint32_t total_quads = n_row_tiles_64 * 16;
    const int64_t n_heads = N / head_dim;
    const uint32_t head_v = uint32_t(head_dim / 32);

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + quad_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](uint32_t q, int b) {
            return udma_push_contig_v81(ring, acc + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) pend[nxt] = issue(q + 1, nxt);
            udma_wait(pend[cur]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *b0 = reinterpret_cast<float *>(sbuf[cur]);
            float *b1 = b0 + N, *b2 = b1 + N, *b3 = b2 + N;
            float *d0 = dst + (r0 + 0) * N, *d1 = d0 + N, *d2 = d1 + N, *d3 = d2 + N;
            HVX_Vector *v0 = reinterpret_cast<HVX_Vector *>(b0), *v1 = reinterpret_cast<HVX_Vector *>(b1);
            HVX_Vector *v2 = reinterpret_cast<HVX_Vector *>(b2), *v3 = reinterpret_cast<HVX_Vector *>(b3);
            for (int64_t h = 0; h < n_heads; ++h) {
                const HVX_Vector iv0 = hvx_f32(1.0f / sum[(r0 + 0) * n_heads + h]);
                const HVX_Vector iv1 = hvx_f32(1.0f / sum[(r0 + 1) * n_heads + h]);
                const HVX_Vector iv2 = hvx_f32(1.0f / sum[(r0 + 2) * n_heads + h]);
                const HVX_Vector iv3 = hvx_f32(1.0f / sum[(r0 + 3) * n_heads + h]);
                const uint32_t kt_base = uint32_t(h) * head_v;
                for (uint32_t k = 0; k < head_v; ++k) {
                    const uint32_t kt = kt_base + k;
                    const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(v0[kt], iv0);
                    const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(v1[kt], iv1);
                    const HVX_Vector y2 = Q6_Vsf_vmpy_VsfVsf(v2[kt], iv2);
                    const HVX_Vector y3 = Q6_Vsf_vmpy_VsfVsf(v3[kt], iv3);
                    if (do_w8a8_handoff) { v0[kt] = y0; v1[kt] = y1; v2[kt] = y2; v3[kt] = y3; }
                    if (!skip_ddr) {
                        const int64_t off = int64_t(kt) * 32;
                        if (use_nt) {
                            hvx_store_nt_aligned(d0 + off, y0, q_all);
                            hvx_store_nt_aligned(d1 + off, y1, q_all);
                            hvx_store_nt_aligned(d2 + off, y2, q_all);
                            hvx_store_nt_aligned(d3 + off, y3, q_all);
                        } else {
                            hmx2_store_row(d0 + off, y0); hmx2_store_row(d1 + off, y1);
                            hmx2_store_row(d2 + off, y2); hmx2_store_row(d3 + off, y3);
                        }
                    }
                }
            }
            if (do_w8a8_handoff) {
                if (skip_ddr) kq_write_sig_quad_rows(dst, M, N, q, total_quads, b0, b3);
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                const HVX_Vector vz = Q6_V_vzero();
                kq_quantize_act_quad_groups(tile_row_base, vtcm_da, M, r0, b0, b1, b2, b3,
                    rg, n_k_tiles, n_groups, use_fwht, false, vz, vz, vz, vz);
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (!skip_ddr) ddr_bypass_drop_overlap(dst, uint64_t(M) * uint64_t(N) * 4u);
    if (do_w8a8_handoff) {
        if (!skip_ddr_write) ddr_bypass_drop_overlap(dst, uint64_t(M) * uint64_t(N) * 4u);
    g_kq_act_cache = {g_hmx_acquire_gen, dst, M, N, use_fwht, kq_quick_sig_contig(dst, M, N), true};
    } else {
        g_kq_act_cache.valid = false;
    }
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Fused 129 GB/s UDMA lhs * sigmoid(rhs) + minimax FP16 sigmoid + direct VTCM W8A8 handoff to attn_o:
// eliminates L2-cached 30 GB/s reads, 40-op FP32 sigmoid, dead 8 MB DDR writes, and attn_o's 8 MB DDR read!
__attribute__((noinline)) inline bool elementwise_gate_w8a8_handoff_impl(
    const float *lhs, const float *rhs, float *dst, int64_t M, int64_t N,
    bool skip_ddr_write = false, bool use_fwht = false) {
    if (M < 128 || (M % 64) != 0 || N <= 0 || (N % 64) != 0 || N > 4096) return false;
    const uint32_t n_row_tiles_64 = uint32_t(M / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1u) / KGROUP_TILES;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * M * 4) + 2047u) & ~2047u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t slot_bytes = 2 * quad_aligned;  // lhs + rhs per buffer
    const uint32_t stage_per_part = 2 * slot_bytes;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes)
        return false;
    const bool do_w8a8 = (act_bytes + da_bytes + stage_total <= hmx_vtcm_bytes);
    const bool do_skip_ddr = skip_ddr_write && do_w8a8;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;

    const bool lhs_fp16 = fp16_buf_consume(lhs, M, N);
    const uint32_t lhs_quad_bytes = uint32_t(4 * N * (lhs_fp16 ? 2 : 4));
    const uint32_t lhs_stage_off = lhs_fp16 ? (quad_bytes / 2u) : 0u;
    const uint64_t lhs_total_bytes = uint64_t(M) * uint64_t(N) * (lhs_fp16 ? 2u : 4u);
    const bool use_bypass = (uint64_t(M) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    const void *lhs_src = lhs;
    bool use_bypass_lhs = use_bypass;
    if (lhs_fp16 && !do_skip_ddr && lhs == dst) {
        // Avoid parallel in-place FP16->FP32 expansion overwriting unread FP16 rows.
        ddr_bypass_ensure_hvx_readable(lhs, lhs_total_bytes);
        unsigned char *snap = reinterpret_cast<unsigned char *>(row_scratch(0, (lhs_total_bytes + 3u) / 4u));
        parallel_for(M, [&](int64_t r0, int64_t r1) {
            memcpy(snap + uint64_t(r0) * uint64_t(N) * 2u,
                   reinterpret_cast<const unsigned char *>(lhs) + uint64_t(r0) * uint64_t(N) * 2u,
                   uint64_t(r1 - r0) * uint64_t(N) * 2u);
        });
        lhs_src = snap;
        use_bypass_lhs = false;
    }
    if (use_bypass) {
        if (use_bypass_lhs)
            ddr_bypass_flush_if_needed2(lhs_src, lhs_total_bytes, rhs, uint64_t(M) * uint64_t(N) * 4u);
        else
            ddr_bypass_flush_if_needed(rhs, uint64_t(M) * uint64_t(N) * 4u);
    }
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (N * 4)) & 127)
                        && (uint64_t(M) * uint64_t(N) * 4u > 2u * 1024u * 1024u);
    const uint32_t total_quads = n_row_tiles_64 * 16;

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + slot_bytes };
        udma_ring &ring = g_w8a8_udma_rings[part];
        udma_descriptor *pend[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
        auto issue = [&](uint32_t q, int b) {
            const uint8_t *ls_p = reinterpret_cast<const uint8_t *>(lhs_src) + uint64_t(q) * lhs_quad_bytes;
            pend[b][0] = udma_push_contig_v81(ring, ls_p, sbuf[b] + lhs_stage_off, lhs_quad_bytes, use_bypass_lhs);
            pend[b][1] = udma_push_contig_v81(ring, rhs + int64_t(q) * 4 * N, sbuf[b] + quad_aligned, quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) issue(q + 1, nxt);
            udma_wait(pend[cur][0]);
            udma_wait(pend[cur][1]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            float *lb0 = reinterpret_cast<float *>(sbuf[cur]);
            const _Float16 *lh0 = reinterpret_cast<const _Float16 *>(sbuf[cur] + lhs_stage_off);
            float *rb0 = reinterpret_cast<float *>(sbuf[cur] + quad_aligned);
            const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
            HVX_Vector mx[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
            for (int r = 0; r < 4; ++r) {
                HVX_Vector *lv = reinterpret_cast<HVX_Vector *>(lb0 + r * N);
                const HVX_Vector *lhv = reinterpret_cast<const HVX_Vector *>(lh0 + r * N);
                const HVX_Vector *rv = reinterpret_cast<const HVX_Vector *>(rb0 + r * N);
                float *dr = dst + (r0 + r) * N;
                HVX_Vector mr = Q6_V_vzero();
                uint32_t kt = 0;
                for (; kt + 7 < n_k_tiles; kt += 8) {
                    HVX_Vector s0 = Q6_Vhf_vcvt_VsfVsf(rv[kt + 0], rv[kt + 1]);
                    HVX_Vector s1 = Q6_Vhf_vcvt_VsfVsf(rv[kt + 2], rv[kt + 3]);
                    HVX_Vector s2 = Q6_Vhf_vcvt_VsfVsf(rv[kt + 4], rv[kt + 5]);
                    HVX_Vector s3 = Q6_Vhf_vcvt_VsfVsf(rv[kt + 6], rv[kt + 7]);
                    hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                    const HVX_Vector sv[4] = {s0, s1, s2, s3};
                    for (int u = 0; u < 4; ++u) {
                        const uint32_t k = kt + uint32_t(2 * u);
                        HVX_Vector l0, l1;
                        if (lhs_fp16) {
                            const HVX_VectorPair lw = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(lhv[k >> 1]));
                            l0 = Q6_V_lo_W(lw); l1 = Q6_V_hi_W(lw);
                        } else {
                            l0 = lv[k + 0]; l1 = lv[k + 1];
                        }
                        const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(sv[u]);
                        const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(l0, Q6_V_lo_W(sw));
                        const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(l1, Q6_V_hi_W(sw));
                        mr = Q6_Vsf_vmax_VsfVsf(mr, Q6_V_vand_VV(y0, sign_mask));
                        mr = Q6_Vsf_vmax_VsfVsf(mr, Q6_V_vand_VV(y1, sign_mask));
                        lv[k + 0] = y0;
                        lv[k + 1] = y1;
                        if (!do_skip_ddr) {
                            const int64_t off = int64_t(k) * 32;
                            if (use_nt) {
                                hvx_store_nt_aligned(dr + off, y0, q_all);
                                hvx_store_nt_aligned(dr + off + 32, y1, q_all);
                            } else {
                                hmx2_store_row(dr + off, y0);
                                hmx2_store_row(dr + off + 32, y1);
                            }
                        }
                    }
                }
                for (; kt < n_k_tiles; kt += 2) {
                    HVX_Vector l0, l1;
                    if (lhs_fp16) {
                        const HVX_VectorPair lw = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(lhv[kt >> 1]));
                        l0 = Q6_V_lo_W(lw); l1 = Q6_V_hi_W(lw);
                    } else {
                        l0 = lv[kt + 0]; l1 = lv[kt + 1];
                    }
                    HVX_Vector s0 = Q6_Vhf_vcvt_VsfVsf(rv[kt], rv[kt + 1]);
                    HVX_Vector s1 = s0, s2 = s0, s3 = s0;
                    hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                    const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(s0);
                    const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(l0, Q6_V_lo_W(sw));
                    const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(l1, Q6_V_hi_W(sw));
                    mr = Q6_Vsf_vmax_VsfVsf(mr, Q6_V_vand_VV(y0, sign_mask));
                    mr = Q6_Vsf_vmax_VsfVsf(mr, Q6_V_vand_VV(y1, sign_mask));
                    lv[kt + 0] = y0;
                    lv[kt + 1] = y1;
                    if (!do_skip_ddr) {
                        const int64_t off = int64_t(kt) * 32;
                        if (use_nt) {
                            hvx_store_nt_aligned(dr + off, y0, q_all);
                            hvx_store_nt_aligned(dr + off + 32, y1, q_all);
                        } else {
                            hmx2_store_row(dr + off, y0);
                            hmx2_store_row(dr + off + 32, y1);
                        }
                    }
                }
                mx[r] = mr;
            }
            if (do_skip_ddr) kq_write_sig_quad_rows(dst, M, N, q, total_quads, lb0, lb0 + 3 * N);
            if (do_w8a8) {
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                kq_quantize_act_quad_groups(tile_row_base, vtcm_da, M, r0,
                    lb0, lb0 + N, lb0 + 2 * N, lb0 + 3 * N,
                    rg, n_k_tiles, n_groups, use_fwht, true, mx[0], mx[1], mx[2], mx[3]);
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (!do_skip_ddr) ddr_bypass_drop_overlap(dst, uint64_t(M) * uint64_t(N) * 4u);
    if (do_w8a8)
        g_kq_act_cache = {g_hmx_acquire_gen, dst, M, N, use_fwht, kq_quick_sig_contig(dst, M, N), true};
    else
        g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Fused 129 GB/s UDMA GDN output RMSNorm + SiLU/Sigmoid gate + direct VTCM W8A8 handoff to ssm_out:
// eliminates ssm_out's 8 MB DDR activation read/write and quantization across all 24 GDN layers!
template <int ValueDim>
__attribute__((noinline)) inline bool gdn_norm_gate_w8a8_handoff_impl(
    float *rows, const float *z, const float *weight,
    int64_t tokens, int64_t heads, float epsilon, bool sigmoid_gate,
    bool skip_ddr_write = false, bool use_fwht = false) {
    if constexpr (ValueDim % 64 != 0) {
        (void)rows; (void)z; (void)weight; (void)tokens; (void)heads; (void)epsilon; (void)sigmoid_gate;
        (void)skip_ddr_write; (void)use_fwht;
        return false;
    } else {
    const int64_t N = heads * ValueDim;
    if (tokens < 128 || (tokens % 64) != 0 || N <= 0 || (N % 64) != 0 || N > 4096) return false;
    const uint32_t n_row_tiles_64 = uint32_t(tokens / 64);
    const uint32_t n_k_tiles = uint32_t(N / 32);
    const uint32_t n_groups = (n_k_tiles + KGROUP_TILES - 1u) / KGROUP_TILES;
    const uint32_t act_bytes = (n_row_tiles_64 * n_k_tiles * ACT_TILE_BYTES + 2047u) & ~2047u;
    const uint32_t da_bytes = (uint32_t(n_groups * tokens * 4) + 2047u) & ~2047u;
    const uint32_t quad_bytes = uint32_t(4 * N * 4);
    const uint32_t quad_aligned = (quad_bytes + 2047u) & ~2047u;
    const uint32_t slot_bytes = 2 * quad_aligned;  // x + z per buffer
    const uint32_t stage_per_part = 2 * slot_bytes;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (quad_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes)
        return false;
    const bool do_w8a8 = (act_bytes + da_bytes + stage_total <= hmx_vtcm_bytes);
    const bool do_skip_ddr = skip_ddr_write && do_w8a8;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    const bool x_fp16 = fp16_buf_consume(rows, tokens, N);
    const bool z_fp16 = fp16_buf_consume(z, tokens, N);
    const uint32_t x_quad_bytes = x_fp16 ? uint32_t(4 * N * 2) : quad_bytes;
    const uint32_t z_quad_bytes = z_fp16 ? uint32_t(4 * N * 2) : quad_bytes;
    const uint64_t x_total_bytes = uint64_t(tokens) * uint64_t(N) * (x_fp16 ? 2u : 4u);
    const uint64_t z_total_bytes = uint64_t(tokens) * uint64_t(N) * (z_fp16 ? 2u : 4u);

    // Ultra-fast in-place compact FP16 UDMA path when both core & z are compact FP16 and DDR writeback
    // is required (e.g. Qwen4 GDN where hc_attn_inject runs between gdn_recurrent and out_proj):
    // eliminates full L2 flush, 8 MB row_scratch memcpy, dead vtcm_act quantize, and halves DDR traffic (48 -> 24 MB)!
    if (x_fp16 && z_fp16 && !do_skip_ddr && (heads <= 32)
        && (x_total_bytes >= 2u * 1024u * 1024u)) {
        const uint32_t qh_aligned = (x_quad_bytes + 2047u) & ~2047u;
        const uint32_t fslot = 3u * qh_aligned;  // [y_out | x_in | z_in]
        const uint32_t fper_part = 2u * fslot;
        const uint32_t ftotal = pool_parts * fper_part;
        if (ftotal <= hmx_vtcm_bytes) {
            qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
            l2_dirty_clear_all();
            g_ddr_bypass_n = 0u;
            ddr_bypass_mark_clean(rows, x_total_bytes);
            uint8_t *fbase = vtcm;
            const uint32_t total_quads = n_row_tiles_64 * 16;
            constexpr int vectors = ValueDim / 32;
            constexpr int vectors_h = ValueDim / 64;
            _Float16 *const rows_hf = reinterpret_cast<_Float16 *>(rows);
            const _Float16 *const z_hf = reinterpret_cast<const _Float16 *>(z);
            auto worker_fp16_io = [&](unsigned part, unsigned parts) {
                const uint32_t q_begin = total_quads * part / parts;
                const uint32_t q_end = total_quads * (part + 1) / parts;
                if (q_begin >= q_end) return;
                uint8_t *sb[2] = { fbase + part * fper_part, fbase + part * fper_part + fslot };
                udma_ring &ring = g_w8a8_udma_rings[part];
                udma_descriptor *in_d[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
                udma_descriptor *out_d[2] = {nullptr, nullptr};
                auto issue_in = [&](uint32_t q, int b) {
                    in_d[b][0] = udma_push_contig_v81(ring, rows_hf + int64_t(q) * 4 * N, sb[b] + qh_aligned, x_quad_bytes, true);
                    in_d[b][1] = udma_push_contig_v81(ring, z_hf + int64_t(q) * 4 * N, sb[b] + 2u * qh_aligned, z_quad_bytes, true);
                };
                HVX_Vector w_v[vectors], w_hf[vectors_h];
                for (int k = 0; k < vectors; ++k) w_v[k] = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
                for (int k = 0; k < vectors_h; ++k) w_hf[k] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(w_v[2 * k], w_v[2 * k + 1]));
                const HVX_Vector inv_vd_v = hvx_f32(1.0f / float(ValueDim));
                const HVX_Vector eps_v = hvx_f32(epsilon);
                issue_in(q_begin, 0);
                for (uint32_t q = q_begin; q < q_end; ++q) {
                    const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
                    if (out_d[nxt]) { udma_wait(out_d[nxt]); out_d[nxt] = nullptr; }
                    if (q + 1 < q_end) issue_in(q + 1, nxt);
                    udma_wait(in_d[cur][0]);
                    udma_wait(in_d[cur][1]);
                    _Float16 *yb0 = reinterpret_cast<_Float16 *>(sb[cur]);
                    const _Float16 *xh0 = reinterpret_cast<const _Float16 *>(sb[cur] + qh_aligned);
                    const _Float16 *zh0 = reinterpret_cast<const _Float16 *>(sb[cur] + 2u * qh_aligned);
                    for (int r = 0; r < 4; ++r) {
                        HVX_Vector *yh_row = reinterpret_cast<HVX_Vector *>(yb0 + r * N);
                        const HVX_Vector *xh_row = reinterpret_cast<const HVX_Vector *>(xh0 + r * N);
                        const HVX_Vector *zh_row = reinterpret_cast<const HVX_Vector *>(zh0 + r * N);
                        alignas(128) float sq_buf[32];
                        for (int h = 0; h < 32; ++h) sq_buf[h] = 0.0f;
                        for (int64_t h = 0; h < heads; ++h) {
                            const uint32_t hb = uint32_t(h) * vectors_h;
                            HVX_Vector sq_lo = Q6_V_vzero(), sq_hi = Q6_V_vzero();
                            for (int k = 0; k < vectors_h; ++k) {
                                const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(xh_row[hb + k], xh_row[hb + k]);
                                sq_lo = Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, Q6_V_lo_W(p));
                                sq_hi = Q6_Vqf32_vadd_Vqf32Vqf32(sq_hi, Q6_V_hi_W(p));
                            }
                            sq_buf[h] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, sq_hi)));
                        }
                        const HVX_Vector vsq = *reinterpret_cast<const HVX_Vector *>(sq_buf);
                        const HVX_Vector vinv = hvx_rsqrt_sf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsq, inv_vd_v), eps_v));
                        alignas(128) uint16_t inv_h_arr[64];
                        *reinterpret_cast<HVX_Vector *>(inv_h_arr) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vinv, vinv));
                        if constexpr (vectors_h == 2) {
                            int64_t h = 0;
                            for (; h + 1 < heads; h += 2) {
                                const uint32_t hb0 = uint32_t(h) * 2u, hb1 = hb0 + 2u;
                                const HVX_Vector inv0 = Q6_Vh_vsplat_R(inv_h_arr[h]);
                                const HVX_Vector inv1 = Q6_Vh_vsplat_R(inv_h_arr[h + 1]);
                                const HVX_Vector ws0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[0], inv0));
                                const HVX_Vector ws1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[1], inv0));
                                const HVX_Vector ws2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[0], inv1));
                                const HVX_Vector ws3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[1], inv1));
                                const HVX_Vector xn0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb0 + 0], ws0));
                                const HVX_Vector xn1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb0 + 1], ws1));
                                const HVX_Vector xn2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb1 + 0], ws2));
                                const HVX_Vector xn3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb1 + 1], ws3));
                                const HVX_Vector z0 = zh_row[hb0 + 0], z1 = zh_row[hb0 + 1];
                                const HVX_Vector z2 = zh_row[hb1 + 0], z3 = zh_row[hb1 + 1];
                                HVX_Vector s0 = z0, s1 = z1, s2 = z2, s3 = z3;
                                hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                                if (!sigmoid_gate) {
                                    s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z0, s0));
                                    s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z1, s1));
                                    s2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z2, s2));
                                    s3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z3, s3));
                                }
                                yh_row[hb0 + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn0, s0));
                                yh_row[hb0 + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn1, s1));
                                yh_row[hb1 + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn2, s2));
                                yh_row[hb1 + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn3, s3));
                            }
                            if (h < heads) {
                                const uint32_t hb = uint32_t(h) * 2u;
                                const HVX_Vector inv_h = Q6_Vh_vsplat_R(inv_h_arr[h]);
                                const HVX_Vector ws0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[0], inv_h));
                                const HVX_Vector ws1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[1], inv_h));
                                const HVX_Vector xn0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb + 0], ws0));
                                const HVX_Vector xn1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb + 1], ws1));
                                const HVX_Vector z0 = zh_row[hb + 0], z1 = zh_row[hb + 1];
                                HVX_Vector s0 = z0, s1 = z1, s2 = z0, s3 = z1;
                                hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                                if (!sigmoid_gate) {
                                    s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z0, s0));
                                    s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z1, s1));
                                }
                                yh_row[hb + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn0, s0));
                                yh_row[hb + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn1, s1));
                            }
                        } else {
                            for (int64_t h = 0; h < heads; ++h) {
                                const uint32_t hb = uint32_t(h) * vectors_h;
                                const HVX_Vector inv_h = Q6_Vh_vsplat_R(inv_h_arr[h]);
                                for (int k = 0; k < vectors_h; ++k) {
                                    const HVX_Vector ws = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[k], inv_h));
                                    const HVX_Vector xn = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb + k], ws));
                                    const HVX_Vector zv = zh_row[hb + k];
                                    HVX_Vector s0 = zv, s1 = zv, s2 = zv, s3 = zv;
                                    hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                                    const HVX_Vector gv = sigmoid_gate ? s0 : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(zv, s0));
                                    yh_row[hb + k] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn, gv));
                                }
                            }
                        }
                    }
                    out_d[cur] = udma_push_contig_v81(ring, sb[cur], rows_hf + int64_t(q) * 4 * N, x_quad_bytes, true);
                }
                if (out_d[0]) udma_wait(out_d[0]);
                if (out_d[1]) udma_wait(out_d[1]);
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker_fp16_io) *>(o))(p, ps); }, &worker_fp16_io);
            ddr_bypass_mark_clean(rows, x_total_bytes);
            fp16_buf_mark(rows, tokens, N);
            g_kq_act_cache.valid = false;
            g_act_handoff.valid = false;
            hmx_release();
            return true;
        }
    }

    uint8_t *vtcm_act = vtcm;
    float *vtcm_da = reinterpret_cast<float *>(vtcm + act_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;

    const bool use_bypass = (x_total_bytes >= 2u * 1024u * 1024u) || (z_total_bytes >= 2u * 1024u * 1024u);
    const void *x_src = rows;
    bool use_bypass_x = use_bypass;
    if (x_fp16 && !do_skip_ddr) {
        // Parallel in-place FP16->FP32 expansion into `rows` would overwrite unread FP16 rows across threads.
        ddr_bypass_ensure_hvx_readable(rows, x_total_bytes);
        unsigned char *snap = reinterpret_cast<unsigned char *>(row_scratch(0, (x_total_bytes + 3u) / 4u));
        parallel_for(tokens, [&](int64_t r0, int64_t r1) {
            memcpy(snap + uint64_t(r0) * uint64_t(N) * 2u,
                   reinterpret_cast<const unsigned char *>(rows) + uint64_t(r0) * uint64_t(N) * 2u,
                   uint64_t(r1 - r0) * uint64_t(N) * 2u);
        });
        x_src = snap;
        use_bypass_x = false;
    }
    if (use_bypass) {
        if (use_bypass_x)
            ddr_bypass_flush_if_needed2(x_src, x_total_bytes, z, z_total_bytes);
        else
            ddr_bypass_flush_if_needed(z, z_total_bytes);
    }
    const bool use_nt = !((reinterpret_cast<uintptr_t>(rows) | (N * 4)) & 127)
                        && (uint64_t(tokens) * uint64_t(N) * 4u >= 2u * 1024u * 1024u);
    const uint32_t total_quads = n_row_tiles_64 * 16;
    constexpr int vectors = ValueDim / 32;
    constexpr int vectors_h = ValueDim / 64;
    const bool fast_fp16 = x_fp16 && z_fp16 && !use_fwht && do_skip_ddr && (heads <= 32) && (n_groups == 1u);

    auto worker = [&](unsigned part, unsigned parts) {
        const uint32_t q_begin = total_quads * part / parts;
        const uint32_t q_end = total_quads * (part + 1) / parts;
        if (q_begin >= q_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + slot_bytes };
        udma_ring &ring = g_w8a8_udma_rings[part];
        udma_descriptor *pend[2][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
        auto issue = [&](uint32_t q, int b) {
            if (x_fp16)
                pend[b][0] = udma_push_contig_v81(ring, reinterpret_cast<const _Float16 *>(x_src) + int64_t(q) * 4 * N,
                                                  sbuf[b] + x_quad_bytes, x_quad_bytes, use_bypass_x);
            else
                pend[b][0] = udma_push_contig_v81(ring, rows + int64_t(q) * 4 * N, sbuf[b], quad_bytes, use_bypass);
            if (z_fp16)
                pend[b][1] = udma_push_contig_v81(ring, reinterpret_cast<const _Float16 *>(z) + int64_t(q) * 4 * N,
                                                  sbuf[b] + quad_aligned, z_quad_bytes, use_bypass);
            else
                pend[b][1] = udma_push_contig_v81(ring, z + int64_t(q) * 4 * N, sbuf[b] + quad_aligned, quad_bytes, use_bypass);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        HVX_Vector w_v[vectors], w_hf[vectors_h];
        for (int k = 0; k < vectors; ++k) w_v[k] = *reinterpret_cast<const HVX_UVector *>(weight + 32 * k);
        for (int k = 0; k < vectors_h; ++k) w_hf[k] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(w_v[2 * k], w_v[2 * k + 1]));
        const HVX_Vector v_abs_hf = Q6_Vh_vsplat_R(0x7fff);
        const HVX_Vector v_zp_u8 = Q6_Vb_vsplat_R(0x80), v_min_u8 = Q6_Vb_vsplat_R(1);
        const HVX_Vector inv_vd_v = hvx_f32(1.0f / float(ValueDim));
        const HVX_Vector eps_v = hvx_f32(epsilon);
        auto hmax_hf = [](HVX_Vector v) -> float {
            for (int s = 64; s >= 2; s >>= 1) v = Q6_Vhf_vmax_VhfVhf(v, Q6_V_vror_VR(v, s));
            const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(v)), 0);
            float f; memcpy(&f, &bits, 4);
            return f;
        };
        auto splat_hf = [](float x) -> HVX_Vector {
            const HVX_Vector vf = hvx_f32(x);
            return Q6_Vhf_vcvt_VsfVsf(vf, vf);
        };
        issue(q_begin, 0);
        for (uint32_t q = q_begin; q < q_end; ++q) {
            const int cur = int((q - q_begin) & 1u), nxt = cur ^ 1;
            if (q + 1 < q_end) issue(q + 1, nxt);
            udma_wait(pend[cur][0]);
            udma_wait(pend[cur][1]);
            const uint32_t rt = q >> 4, rg = q & 15;
            const int64_t r0 = int64_t(q) * 4;
            if (fast_fp16) {
                // Pure 64-wide Vqf16 + batched 32-head hvx_rsqrt_sf -> direct INT8 VTCM quantization (2.5x faster!).
                _Float16 *yb0 = reinterpret_cast<_Float16 *>(sbuf[cur]);
                const _Float16 *xh0 = reinterpret_cast<const _Float16 *>(sbuf[cur] + x_quad_bytes);
                const _Float16 *zh0 = reinterpret_cast<const _Float16 *>(sbuf[cur] + quad_aligned);
                float amax_r[4];
                for (int r = 0; r < 4; ++r) {
                    HVX_Vector *yh_row = reinterpret_cast<HVX_Vector *>(yb0 + r * N);
                    const HVX_Vector *xh_row = reinterpret_cast<const HVX_Vector *>(xh0 + r * N);
                    const HVX_Vector *zh_row = reinterpret_cast<const HVX_Vector *>(zh0 + r * N);
                    alignas(128) float sq_buf[32];
                    for (int h = 0; h < 32; ++h) sq_buf[h] = 0.0f;
                    for (int64_t h = 0; h < heads; ++h) {
                        const uint32_t hb = uint32_t(h) * vectors_h;
                        HVX_Vector sq_lo = Q6_V_vzero(), sq_hi = Q6_V_vzero();
                        for (int k = 0; k < vectors_h; ++k) {
                            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(xh_row[hb + k], xh_row[hb + k]);
                            sq_lo = Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, Q6_V_lo_W(p));
                            sq_hi = Q6_Vqf32_vadd_Vqf32Vqf32(sq_hi, Q6_V_hi_W(p));
                        }
                        sq_buf[h] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, sq_hi)));
                    }
                    const HVX_Vector vsq = *reinterpret_cast<const HVX_Vector *>(sq_buf);
                    const HVX_Vector vinv = hvx_rsqrt_sf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsq, inv_vd_v), eps_v));
                    alignas(128) uint16_t inv_h_arr[64];
                    *reinterpret_cast<HVX_Vector *>(inv_h_arr) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vinv, vinv));
                    HVX_Vector mr_hf = Q6_V_vzero();
                    if constexpr (vectors_h == 2) {
                        int64_t h = 0;
                        for (; h + 1 < heads; h += 2) {
                            const uint32_t hb0 = uint32_t(h) * 2u, hb1 = hb0 + 2u;
                            const HVX_Vector inv0 = Q6_Vh_vsplat_R(inv_h_arr[h]);
                            const HVX_Vector inv1 = Q6_Vh_vsplat_R(inv_h_arr[h + 1]);
                            const HVX_Vector ws0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[0], inv0));
                            const HVX_Vector ws1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[1], inv0));
                            const HVX_Vector ws2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[0], inv1));
                            const HVX_Vector ws3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[1], inv1));
                            const HVX_Vector xn0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb0 + 0], ws0));
                            const HVX_Vector xn1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb0 + 1], ws1));
                            const HVX_Vector xn2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb1 + 0], ws2));
                            const HVX_Vector xn3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb1 + 1], ws3));
                            const HVX_Vector z0 = zh_row[hb0 + 0], z1 = zh_row[hb0 + 1];
                            const HVX_Vector z2 = zh_row[hb1 + 0], z3 = zh_row[hb1 + 1];
                            HVX_Vector s0 = z0, s1 = z1, s2 = z2, s3 = z3;
                            hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                            if (!sigmoid_gate) {
                                s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z0, s0));
                                s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z1, s1));
                                s2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z2, s2));
                                s3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z3, s3));
                            }
                            const HVX_Vector y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn0, s0));
                            const HVX_Vector y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn1, s1));
                            const HVX_Vector y2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn2, s2));
                            const HVX_Vector y3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn3, s3));
                            mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(y0, v_abs_hf));
                            mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(y1, v_abs_hf));
                            mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(y2, v_abs_hf));
                            mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(y3, v_abs_hf));
                            yh_row[hb0 + 0] = y0; yh_row[hb0 + 1] = y1;
                            yh_row[hb1 + 0] = y2; yh_row[hb1 + 1] = y3;
                        }
                        if (h < heads) {
                            const uint32_t hb = uint32_t(h) * 2u;
                            const HVX_Vector inv_h = Q6_Vh_vsplat_R(inv_h_arr[h]);
                            const HVX_Vector ws0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[0], inv_h));
                            const HVX_Vector ws1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[1], inv_h));
                            const HVX_Vector xn0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb + 0], ws0));
                            const HVX_Vector xn1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb + 1], ws1));
                            const HVX_Vector z0 = zh_row[hb + 0], z1 = zh_row[hb + 1];
                            HVX_Vector s0 = z0, s1 = z1, s2 = z0, s3 = z1;
                            hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                            if (!sigmoid_gate) {
                                s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z0, s0));
                                s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z1, s1));
                            }
                            const HVX_Vector y0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn0, s0));
                            const HVX_Vector y1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn1, s1));
                            mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(y0, v_abs_hf));
                            mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(y1, v_abs_hf));
                            yh_row[hb + 0] = y0; yh_row[hb + 1] = y1;
                        }
                    } else {
                        for (int64_t h = 0; h < heads; ++h) {
                            const uint32_t hb = uint32_t(h) * vectors_h;
                            const HVX_Vector inv_h = Q6_Vh_vsplat_R(inv_h_arr[h]);
                            for (int k = 0; k < vectors_h; ++k) {
                                const HVX_Vector ws = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(w_hf[k], inv_h));
                                const HVX_Vector xn = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xh_row[hb + k], ws));
                                const HVX_Vector zv = zh_row[hb + k];
                                HVX_Vector s0 = zv, s1 = zv, s2 = zv, s3 = zv;
                                hvx_minimax_sig_v81::eval4(s0, s1, s2, s3);
                                const HVX_Vector gv = sigmoid_gate ? s0 : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(zv, s0));
                                const HVX_Vector yv = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(xn, gv));
                                mr_hf = Q6_Vhf_vmax_VhfVhf(mr_hf, Q6_V_vand_VV(yv, v_abs_hf));
                                yh_row[hb + k] = yv;
                            }
                        }
                    }
                    amax_r[r] = hmax_hf(mr_hf);
                }
                auto hf_to_f32 = [](_Float16 h) -> float {
                    uint16_t u; memcpy(&u, &h, 2);
                    const HVX_Vector vh = Q6_Vh_vsplat_R(u);
                    const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(vh)), 0);
                    float f; memcpy(&f, &bits, 4);
                    return f;
                };
                if (q == 0) {
                    rows[0] = hf_to_f32(yb0[0]); rows[N >> 1] = hf_to_f32(yb0[N >> 1]); rows[N - 1] = hf_to_f32(yb0[N - 1]);
                    ddr_bypass_clean_line(&rows[0]); ddr_bypass_clean_line(&rows[N >> 1]); ddr_bypass_clean_line(&rows[N - 1]);
                } else if (q == uint32_t(tokens >> 3)) {
                    float *dm = rows + (tokens >> 1) * N;
                    dm[0] = hf_to_f32(yb0[0]); dm[N >> 1] = hf_to_f32(yb0[N >> 1]); dm[N - 1] = hf_to_f32(yb0[N - 1]);
                    ddr_bypass_clean_line(&dm[0]); ddr_bypass_clean_line(&dm[N >> 1]); ddr_bypass_clean_line(&dm[N - 1]);
                }
                if (q == total_quads - 1u) {
                    float *de = rows + (tokens - 1) * N;
                    const _Float16 *y3 = yb0 + 3 * N;
                    de[0] = hf_to_f32(y3[0]); de[N >> 1] = hf_to_f32(y3[N >> 1]); de[N - 1] = hf_to_f32(y3[N - 1]);
                    ddr_bypass_clean_line(&de[0]); ddr_bypass_clean_line(&de[N >> 1]); ddr_bypass_clean_line(&de[N - 1]);
                }
                const float a0 = amax_r[0], a1 = amax_r[1], a2 = amax_r[2], a3 = amax_r[3];
                vtcm_da[r0 + 0] = a0 * (1.0f / 127.0f); vtcm_da[r0 + 1] = a1 * (1.0f / 127.0f);
                vtcm_da[r0 + 2] = a2 * (1.0f / 127.0f); vtcm_da[r0 + 3] = a3 * (1.0f / 127.0f);
                uint8_t *dst_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                const uint32_t n_vec64 = n_k_tiles >> 1;
                const HVX_Vector *b0 = reinterpret_cast<const HVX_Vector *>(yb0 + 0 * N);
                const HVX_Vector *b1 = reinterpret_cast<const HVX_Vector *>(yb0 + 1 * N);
                const HVX_Vector *b2 = reinterpret_cast<const HVX_Vector *>(yb0 + 2 * N);
                const HVX_Vector *b3 = reinterpret_cast<const HVX_Vector *>(yb0 + 3 * N);
                if (a0 >= 0.01f && a1 >= 0.01f && a2 >= 0.01f && a3 >= 0.01f) {
                    const HVX_Vector iv0 = splat_hf(127.0f / a0), iv1 = splat_hf(127.0f / a1);
                    const HVX_Vector iv2 = splat_hf(127.0f / a2), iv3 = splat_hf(127.0f / a3);
                    for (uint32_t v = 0; v < n_vec64; ++v) {
                        const HVX_Vector hf0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b0[v], iv0));
                        const HVX_Vector hf1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b1[v], iv1));
                        const HVX_Vector hf2 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b2[v], iv2));
                        const HVX_Vector hf3 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(b3[v], iv3));
                        const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                        const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                        const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                    }
                } else {
                    const HVX_Vector inv0 = hvx_f32(a0 > 1e-30f ? 127.0f / a0 : 0.0f);
                    const HVX_Vector inv1 = hvx_f32(a1 > 1e-30f ? 127.0f / a1 : 0.0f);
                    const HVX_Vector inv2 = hvx_f32(a2 > 1e-30f ? 127.0f / a2 : 0.0f);
                    const HVX_Vector inv3 = hvx_f32(a3 > 1e-30f ? 127.0f / a3 : 0.0f);
                    for (uint32_t v = 0; v < n_vec64; ++v) {
                        const HVX_VectorPair w0 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b0[v]));
                        const HVX_VectorPair w1 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b1[v]));
                        const HVX_VectorPair w2 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b2[v]));
                        const HVX_VectorPair w3 = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(b3[v]));
                        const HVX_Vector hf0 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w0), inv0), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w0), inv0))));
                        const HVX_Vector hf1 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w1), inv1), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w1), inv1))));
                        const HVX_Vector hf2 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w2), inv2), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w2), inv2))));
                        const HVX_Vector hf3 = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(w3), inv3), Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(w3), inv3))));
                        const HVX_Vector vb01 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf1), Q6_Vh_equals_Vhf_rnd(hf0));
                        const HVX_Vector vb23 = Q6_Vb_vpack_VhVh_sat(Q6_Vh_equals_Vhf_rnd(hf3), Q6_Vh_equals_Vhf_rnd(hf2));
                        const HVX_VectorPair w_u8 = Q6_W_vdeal_VVR(vb23, vb01, -32);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 0) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_lo_W(w_u8), v_zp_u8), v_min_u8);
                        reinterpret_cast<HVX_Vector *>(dst_base + size_t(2 * v + 1) * ACT_TILE_BYTES)[rg] =
                            Q6_Vub_vmax_VubVub(Q6_V_vxor_VV(Q6_V_hi_W(w_u8), v_zp_u8), v_min_u8);
                    }
                }
                continue;
            }
            const hvx_minimax_sig_v81 sig_v81;
            float *xb0 = reinterpret_cast<float *>(sbuf[cur]);
            const _Float16 *xh0 = reinterpret_cast<const _Float16 *>(sbuf[cur] + x_quad_bytes);
            float *zb0 = reinterpret_cast<float *>(sbuf[cur] + quad_aligned);
            const _Float16 *zh0 = reinterpret_cast<const _Float16 *>(sbuf[cur] + quad_aligned);
            const HVX_Vector sign_mask = Q6_V_vsplat_R(0x7fffffff);
            HVX_Vector mx[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
            for (int r = 0; r < 4; ++r) {
                HVX_Vector *xv_row = reinterpret_cast<HVX_Vector *>(xb0 + r * N);
                const HVX_Vector *xh_row = reinterpret_cast<const HVX_Vector *>(xh0 + r * N);
                const HVX_Vector *zv_row = reinterpret_cast<const HVX_Vector *>(zb0 + r * N);
                const HVX_Vector *zh_row = reinterpret_cast<const HVX_Vector *>(zh0 + r * N);
                float *dr = rows + (r0 + r) * N;
                HVX_Vector mr = Q6_V_vzero();
                for (int64_t h = 0; h < heads; ++h) {
                    const uint32_t kb = uint32_t(h) * vectors;
                    HVX_Vector xh[vectors];
                    HVX_Vector sq = Q6_V_vzero();
                    if (x_fp16) {
                        for (int k = 0; k < vectors; k += 2) {
                            const HVX_VectorPair xw = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(xh_row[(kb + k) >> 1]));
                            xh[k] = Q6_V_lo_W(xw);
                            xh[k + 1] = Q6_V_hi_W(xw);
                            sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(xh[k], xh[k]));
                            sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(xh[k + 1], xh[k + 1]));
                        }
                    } else {
                        for (int k = 0; k < vectors; ++k) {
                            xh[k] = xv_row[kb + k];
                            sq = Q6_Vqf32_vadd_Vqf32Vqf32(sq, Q6_Vqf32_vmpy_VsfVsf(xh[k], xh[k]));
                        }
                    }
                    const HVX_Vector inv = hvx_f32(ftt::rsqrt(hmx_hsum_sf(Q6_Vsf_equals_Vqf32(sq)) / float(ValueDim) + epsilon));
                    for (int k = 0; k < vectors; k += 2) {
                        HVX_Vector g0, g1;
                        if (z_fp16) {
                            const HVX_Vector z_sh = Q6_Vh_vshuff_Vh(zh_row[(kb + k) >> 1]);
                            const HVX_Vector sig_h = sig_v81.eval(z_sh);
                            const HVX_VectorPair gw = Q6_Wsf_vcvt_Vhf(
                                sigmoid_gate ? sig_h : Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(z_sh, sig_h)));
                            g0 = Q6_V_lo_W(gw); g1 = Q6_V_hi_W(gw);
                        } else {
                            const HVX_Vector z0 = zv_row[kb + k], z1 = zv_row[kb + k + 1];
                            const HVX_VectorPair sw = Q6_Wsf_vcvt_Vhf(sig_v81.eval(Q6_Vhf_vcvt_VsfVsf(z0, z1)));
                            g0 = sigmoid_gate ? Q6_V_lo_W(sw) : Q6_Vsf_vmpy_VsfVsf(z0, Q6_V_lo_W(sw));
                            g1 = sigmoid_gate ? Q6_V_hi_W(sw) : Q6_Vsf_vmpy_VsfVsf(z1, Q6_V_hi_W(sw));
                        }
                        const HVX_Vector y0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[k], inv), w_v[k]), g0);
                        const HVX_Vector y1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[k + 1], inv), w_v[k + 1]), g1);
                        mr = Q6_Vsf_vmax_VsfVsf(mr, Q6_V_vand_VV(y0, sign_mask));
                        mr = Q6_Vsf_vmax_VsfVsf(mr, Q6_V_vand_VV(y1, sign_mask));
                        xv_row[kb + k] = y0;
                        xv_row[kb + k + 1] = y1;
                        if (!do_skip_ddr) {
                            const int64_t off = int64_t(kb + k) * 32;
                            if (use_nt) {
                                hvx_store_nt_aligned(dr + off, y0, q_all);
                                hvx_store_nt_aligned(dr + off + 32, y1, q_all);
                            } else {
                                hmx2_store_row(dr + off, y0);
                                hmx2_store_row(dr + off + 32, y1);
                            }
                        }
                    }
                }
                mx[r] = mr;
            }
            if (do_skip_ddr) kq_write_sig_quad_rows(rows, tokens, N, q, total_quads, xb0, xb0 + 3 * N);
            if (do_w8a8) {
                uint8_t *tile_row_base = vtcm_act + size_t(rt) * n_k_tiles * ACT_TILE_BYTES;
                kq_quantize_act_quad_groups(tile_row_base, vtcm_da, tokens, r0,
                    xb0, xb0 + N, xb0 + 2 * N, xb0 + 3 * N,
                    rg, n_k_tiles, n_groups, use_fwht, true, mx[0], mx[1], mx[2], mx[3]);
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (!do_skip_ddr) ddr_bypass_drop_overlap(rows, uint64_t(tokens) * uint64_t(N) * 4u);
    if (do_w8a8)
        g_kq_act_cache = {g_hmx_acquire_gen, rows, tokens, N, use_fwht, kq_quick_sig_contig(rows, tokens, N), true};
    else
        g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
    }
}

// Fused 129 GB/s UDMA Q-norm + RoPE + inline q_norm_stats + per-head max|Q_rot| publish (g_q_max_board).
template <int HeadDim, int RotDim>
__attribute__((noinline)) inline bool qkv_rope_udma_q_impl(
    const float *src, const float *stats, const float *scale, const float *bias,
    const float *cos_tbl, const float *sin_tbl, float *dst,
    int64_t outer_rows, int64_t q_heads, int64_t cos_step, float eps,
    bool has_bias, bool inline_sq) {
    if constexpr (HeadDim % 64 != 0 || RotDim % 64 != 0 || RotDim > HeadDim) {
        (void)src; (void)stats; (void)scale; (void)bias; (void)cos_tbl; (void)sin_tbl; (void)dst;
        (void)outer_rows; (void)q_heads; (void)cos_step; (void)eps; (void)has_bias; (void)inline_sq;
        return false;
    } else {
    if (q_heads <= 0 || q_heads > 256 || (outer_rows % q_heads) != 0) return false;
    const int64_t tokens = outer_rows / q_heads;
    const uint64_t total_bytes = uint64_t(outer_rows) * uint64_t(HeadDim) * 4u;
    if (tokens < 64 || total_bytes < 1024u * 1024u) return false;
    const uint32_t tok_bytes = uint32_t(q_heads * HeadDim * 4);
    const uint32_t tok_aligned = (tok_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * tok_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (tok_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    ddr_bypass_flush_if_needed(src, total_bytes);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(dst) | (HeadDim * 4)) & 127)
                        && (total_bytes > 2u * 1024u * 1024u);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    alignas(64) float part_qm[pool_parts][256];
    constexpr int NV = HeadDim / 32;
    constexpr int NR = RotDim / 32;
    constexpr int HALF = RotDim / 64;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t t_beg = tokens * part / parts;
        const int64_t t_end = tokens * (part + 1) / parts;
        for (int64_t h = 0; h < q_heads; ++h) part_qm[part][h] = 0.0f;
        if (t_beg >= t_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + tok_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](int64_t t, int b) {
            return udma_push_contig_v81(ring, src + t * q_heads * HeadDim, sbuf[b], tok_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
        HVX_Vector scale_v[NV], bias_v[NV];
        for (int i = 0; i < NV; ++i) {
            scale_v[i] = *reinterpret_cast<const HVX_UVector *>(scale + 32 * i);
            if (has_bias) bias_v[i] = *reinterpret_cast<const HVX_UVector *>(bias + 32 * i);
        }
        HVX_Vector vmx[64];
        const int64_t qh_reg = q_heads < 64 ? q_heads : 64;
        for (int64_t h = 0; h < qh_reg; ++h) vmx[h] = Q6_V_vzero();

        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(t_beg, 0);
        for (int64_t t = t_beg; t < t_end; ++t) {
            const int cur = int((t - t_beg) & 1), nxt = cur ^ 1;
            if (t + 1 < t_end) pend[nxt] = issue(t + 1, nxt);
            udma_wait(pend[cur]);
            HVX_Vector cs_v[NR], sn_v[NR];
            const float *cs = cos_tbl + t * cos_step;
            const float *sn = sin_tbl + t * cos_step;
            for (int i = 0; i < NR; ++i) {
                cs_v[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                sn_v[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
            }
            const HVX_Vector *tok_src = reinterpret_cast<const HVX_Vector *>(sbuf[cur]);
            float *tok_dst = dst + t * q_heads * HeadDim;
            for (int64_t h = 0; h < q_heads; ++h) {
                const HVX_Vector *xh = tok_src + h * NV;
                float sq_sum;
                if (inline_sq) {
                    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                    for (int i = 0; i < NV; i += 2) {
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xh[i], xh[i]));
                        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(xh[i + 1], xh[i + 1]));
                    }
                    sq_sum = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                } else {
                    sq_sum = stats[t * q_heads + h];
                }
                const HVX_Vector inv = hvx_f32(ftt::rsqrt(ftt::max(sq_sum / float(HeadDim), 0.0f) + eps));
                HVX_Vector n[NV];
                for (int i = 0; i < NV; ++i) {
                    const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[i], inv), scale_v[i]);
                    n[i] = has_bias ? Q6_Vsf_vadd_VsfVsf(sc, bias_v[i]) : sc;
                }
                float *hdst = tok_dst + h * HeadDim;
                HVX_Vector hm = (h < qh_reg) ? vmx[h] : Q6_V_vzero();
                for (int i = 0; i < NV; ++i) {
                    HVX_Vector r = n[i];
                    if (i < NR) {
                        const HVX_Vector rot = (i < HALF) ? Q6_V_vxor_VV(n[i + HALF], sign_mask) : n[i - HALF];
                        r = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i], cs_v[i]), Q6_Vsf_vmpy_VsfVsf(rot, sn_v[i]));
                    }
                    hm = Q6_Vsf_vmax_VsfVsf(hm, Q6_V_vand_VV(r, abs_mask));
                    if (use_nt) hvx_store_nt_aligned(hdst + 32 * i, r, q_all);
                    else hmx2_store_row(hdst + 32 * i, r);
                }
                if (h < qh_reg) vmx[h] = hm;
                else {
                    hm = vmax_reduce_sf(hm);
                    int32_t bits = Q6_R_vextract_VR(hm, 0);
                    float f; memcpy(&f, &bits, 4);
                    if (f > part_qm[part][h]) part_qm[part][h] = f;
                }
            }
        }
        for (int64_t h = 0; h < qh_reg; ++h) {
            HVX_Vector hm = vmax_reduce_sf(vmx[h]);
            int32_t bits = Q6_R_vextract_VR(hm, 0);
            float f; memcpy(&f, &bits, 4);
            part_qm[part][h] = f;
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_q_max_board.q_ptr = dst;
    g_q_max_board.tokens = tokens;
    g_q_max_board.q_heads = q_heads;
    g_q_max_board.head_dim = HeadDim;
    for (int64_t h = 0; h < q_heads; ++h) {
        float m = 0.0f;
        for (unsigned p = 0; p < pool_parts; ++p) if (part_qm[p][h] > m) m = part_qm[p][h];
        g_q_max_board.head_max[h] = m;
    }
    g_q_max_board.sig = q_max_quick_sig(dst, outer_rows * HeadDim);
    g_q_max_board.valid = true;
    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
    }
}

// Fused 129 GB/s UDMA K-norm + RoPE + inline k_norm_stats + NT FP16 Head-Major KV cache write.
template <int HeadDim, int RotDim>
__attribute__((noinline)) inline bool qkv_rope_udma_k_impl(
    const float *src, const float *stats, const float *scale, const float *bias,
    const float *cos_tbl, const float *sin_tbl, _Float16 *kv_cache,
    const int *block_table, int64_t seq_pos, int64_t layer_id, int64_t num_layers,
    int64_t num_kv_heads, int64_t block_size,
    int64_t outer_rows, int64_t cos_step, float eps,
    bool has_bias, bool inline_sq, bool need_flush) {
    static_assert(HeadDim % 64 == 0 && RotDim % 64 == 0 && RotDim <= HeadDim);
    if (num_kv_heads <= 0 || (outer_rows % num_kv_heads) != 0) return false;
    const int64_t tokens = outer_rows / num_kv_heads;
    const uint64_t total_bytes = uint64_t(outer_rows) * uint64_t(HeadDim) * 4u;
    if (tokens < 64 || total_bytes < 512u * 1024u) return false;
    const uint32_t tok_bytes = uint32_t(num_kv_heads * HeadDim * 4);
    const uint32_t tok_aligned = (tok_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * tok_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (tok_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    if (need_flush)
        ddr_bypass_flush_if_needed(src, total_bytes);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(kv_cache) | (HeadDim * 2)) & 127);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    constexpr int NV = HeadDim / 32;
    constexpr int NR = RotDim / 32;
    constexpr int HALF = RotDim / 64;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t t_beg = tokens * part / parts;
        const int64_t t_end = tokens * (part + 1) / parts;
        if (t_beg >= t_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + tok_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](int64_t t, int b) {
            return udma_push_contig_v81(ring, src + t * num_kv_heads * HeadDim, sbuf[b], tok_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        HVX_Vector scale_v[NV], bias_v[NV];
        for (int i = 0; i < NV; ++i) {
            scale_v[i] = *reinterpret_cast<const HVX_UVector *>(scale + 32 * i);
            if (has_bias) bias_v[i] = *reinterpret_cast<const HVX_UVector *>(bias + 32 * i);
        }
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(t_beg, 0);
        for (int64_t t = t_beg; t < t_end; ++t) {
            const int cur = int((t - t_beg) & 1), nxt = cur ^ 1;
            if (t + 1 < t_end) pend[nxt] = issue(t + 1, nxt);
            udma_wait(pend[cur]);
            HVX_Vector cs_v[NR], sn_v[NR];
            const float *cs = cos_tbl + t * cos_step;
            const float *sn = sin_tbl + t * cos_step;
            for (int i = 0; i < NR; ++i) {
                cs_v[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                sn_v[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
            }
            const int64_t pos = seq_pos + t;
            const int64_t phys_blk = static_cast<int64_t>(block_table[pos / block_size]);
            const int64_t blk_off = pos % block_size;
            const int64_t k_blk_base = (phys_blk * num_layers + layer_id) * 2 * num_kv_heads;
            const HVX_Vector *tok_src = reinterpret_cast<const HVX_Vector *>(sbuf[cur]);
            for (int64_t h = 0; h < num_kv_heads; ++h) {
                const HVX_Vector *xh = tok_src + h * NV;
                float sq_sum;
                if (inline_sq) {
                    HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                    for (int i = 0; i < NV; i += 2) {
                        sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xh[i], xh[i]));
                        sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(xh[i + 1], xh[i + 1]));
                    }
                    sq_sum = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                } else {
                    sq_sum = stats[t * num_kv_heads + h];
                }
                const HVX_Vector inv = hvx_f32(ftt::rsqrt(ftt::max(sq_sum / float(HeadDim), 0.0f) + eps));
                HVX_Vector n[NV];
                for (int i = 0; i < NV; ++i) {
                    const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[i], inv), scale_v[i]);
                    n[i] = has_bias ? Q6_Vsf_vadd_VsfVsf(sc, bias_v[i]) : sc;
                }
                _Float16 *dst = kv_cache + ((k_blk_base + h) * block_size + blk_off) * HeadDim;
                for (int i = 0; i < NV; i += 2) {
                    HVX_Vector r0 = n[i], r1 = n[i + 1];
                    if (i < NR) {
                        const HVX_Vector rot0 = (i < HALF) ? Q6_V_vxor_VV(n[i + HALF], sign_mask) : n[i - HALF];
                        r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i], cs_v[i]), Q6_Vsf_vmpy_VsfVsf(rot0, sn_v[i]));
                    }
                    if (i + 1 < NR) {
                        const HVX_Vector rot1 = (i + 1 < HALF) ? Q6_V_vxor_VV(n[i + 1 + HALF], sign_mask) : n[i + 1 - HALF];
                        r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i + 1], cs_v[i + 1]), Q6_Vsf_vmpy_VsfVsf(rot1, sn_v[i + 1]));
                    }
                    const HVX_VectorPair split = Q6_W_vdeal_VVR(r1, r0, -4);
                    const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
                    if (use_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(dst + 32 * i), hf, q_all);
                    else *reinterpret_cast<HVX_UVector *>(dst + 32 * i) = hf;
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Fused 129 GB/s UDMA V-copy -> NT FP16 Head-Major KV cache write.
template <int HeadDim>
__attribute__((noinline)) inline bool qkv_rope_udma_v_impl(
    const float *src, _Float16 *kv_cache, const int *block_table,
    int64_t seq_pos, int64_t layer_id, int64_t num_layers,
    int64_t num_kv_heads, int64_t block_size, int64_t tokens, bool need_flush) {
    static_assert(HeadDim % 64 == 0);
    const uint64_t total_bytes = uint64_t(tokens) * uint64_t(num_kv_heads) * uint64_t(HeadDim) * 4u;
    if (tokens < 64 || total_bytes < 512u * 1024u) return false;
    const uint32_t tok_bytes = uint32_t(num_kv_heads * HeadDim * 4);
    const uint32_t tok_aligned = (tok_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2 * tok_aligned;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (tok_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    if (need_flush)
        ddr_bypass_flush_if_needed(src, total_bytes);
    const bool use_nt = !((reinterpret_cast<uintptr_t>(kv_cache) | (HeadDim * 2)) & 127);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    constexpr int NV = HeadDim / 32;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t t_beg = tokens * part / parts;
        const int64_t t_end = tokens * (part + 1) / parts;
        if (t_beg >= t_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + tok_aligned };
        udma_ring &ring = g_w8a8_udma_rings[part];
        auto issue = [&](int64_t t, int b) {
            return udma_push_contig_v81(ring, src + t * num_kv_heads * HeadDim, sbuf[b], tok_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        udma_descriptor *pend[2] = {nullptr, nullptr};
        pend[0] = issue(t_beg, 0);
        for (int64_t t = t_beg; t < t_end; ++t) {
            const int cur = int((t - t_beg) & 1), nxt = cur ^ 1;
            if (t + 1 < t_end) pend[nxt] = issue(t + 1, nxt);
            udma_wait(pend[cur]);
            const int64_t pos = seq_pos + t;
            const int64_t phys_blk = static_cast<int64_t>(block_table[pos / block_size]);
            const int64_t blk_off = pos % block_size;
            const int64_t v_blk_base = ((phys_blk * num_layers + layer_id) * 2 + 1) * num_kv_heads;
            const HVX_Vector *tok_src = reinterpret_cast<const HVX_Vector *>(sbuf[cur]);
            for (int64_t h = 0; h < num_kv_heads; ++h) {
                const HVX_Vector *xh = tok_src + h * NV;
                _Float16 *dst = kv_cache + ((v_blk_base + h) * block_size + blk_off) * HeadDim;
                for (int i = 0; i < NV; i += 2) {
                    const HVX_VectorPair split = Q6_W_vdeal_VVR(xh[i + 1], xh[i], -4);
                    const HVX_Vector hf = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(split), Q6_V_hi_W(split));
                    if (use_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(dst + 32 * i), hf, q_all);
                    else *reinterpret_cast<HVX_UVector *>(dst + 32 * i) = hf;
                }
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
}

// Single-pass fused UDMA Q-norm+RoPE + K-norm+RoPE->KV + V->KV (1 hmx_acquire, 1 FLUSH_ALL, 1 parallel_parts,
// 4-token batched UDMA transfers, shared cos/sin loads for Q & K): cuts qkv_rope_with_cache latency ~2x!
template <int HeadDim, int RotDim>
__attribute__((noinline)) inline bool qkv_rope_udma_qkv_impl(
    const float *q_src, const float *q_stats, const float *q_scale, const float *q_bias, float *q_dst,
    int64_t q_heads, float q_eps, bool q_has_bias, bool q_inline_sq,
    const float *k_src, const float *k_stats, const float *k_scale, const float *k_bias,
    int64_t kv_heads, float k_eps, bool k_has_bias, bool k_inline_sq,
    const float *v_src,
    const float *cos_tbl, const float *sin_tbl, int64_t cos_step,
    _Float16 *kv_cache, const int *block_table,
    int64_t seq_pos, int64_t layer_id, int64_t num_layers, int64_t block_size,
    int64_t tokens, bool want_q_fp16_out = false) {
    if constexpr (HeadDim % 64 != 0 || RotDim % 64 != 0 || RotDim > HeadDim) {
        (void)q_src; (void)q_stats; (void)q_scale; (void)q_bias; (void)q_dst;
        (void)q_heads; (void)q_eps; (void)q_has_bias; (void)q_inline_sq;
        (void)k_src; (void)k_stats; (void)k_scale; (void)k_bias;
        (void)kv_heads; (void)k_eps; (void)k_has_bias; (void)k_inline_sq;
        (void)v_src; (void)cos_tbl; (void)sin_tbl; (void)cos_step;
        (void)kv_cache; (void)block_table; (void)seq_pos; (void)layer_id; (void)num_layers; (void)block_size;
        (void)tokens; (void)want_q_fp16_out;
        return false;
    } else {
    if (tokens < 64 || (tokens % 8) != 0 || q_heads <= 0 || q_heads > 256 || kv_heads <= 0) return false;
    const uint64_t q_fp32_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 4u;
    if (q_fp32_bytes < 1024u * 1024u) return false;
    const bool q_in_fp16 = fp16_buf_consume(q_src, tokens, q_heads * HeadDim);
    const bool k_in_fp16 = fp16_buf_consume(k_src, tokens, kv_heads * HeadDim);
    const bool v_in_fp16 = fp16_buf_consume(v_src, tokens, kv_heads * HeadDim);
    const bool q_out_fp16 = want_q_fp16_out && (tokens >= 128) && ((tokens % 64) == 0);
    constexpr int64_t B = 8;
    const uint32_t q_grp_in_bytes = uint32_t(B * q_heads * HeadDim * (q_in_fp16 ? 2 : 4));
    const uint32_t q_grp_out_bytes = uint32_t(B * q_heads * HeadDim * (q_out_fp16 ? 2 : 4));
    const uint32_t q_grp_max_bytes = q_grp_in_bytes > q_grp_out_bytes ? q_grp_in_bytes : q_grp_out_bytes;
    const uint32_t k_grp_in_bytes = uint32_t(B * kv_heads * HeadDim * (k_in_fp16 ? 2 : 4));
    const uint32_t v_grp_in_bytes = uint32_t(B * kv_heads * HeadDim * (v_in_fp16 ? 2 : 4));
    const uint32_t kv_out_bytes = uint32_t(2 * kv_heads * B * HeadDim * 2);
    const uint32_t q_grp_al = (q_grp_max_bytes + 2047u) & ~2047u;
    const uint32_t k_grp_al = (k_grp_in_bytes + 2047u) & ~2047u;
    const uint32_t v_grp_al = (v_grp_in_bytes + 2047u) & ~2047u;
    const uint32_t kv_out_al = (kv_out_bytes + 2047u) & ~2047u;
    const uint32_t slot_bytes = q_grp_al + k_grp_al + v_grp_al + kv_out_al;
    const uint32_t stage_per_part = 2u * slot_bytes;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (q_grp_max_bytes > 0x00ffffffu || k_grp_in_bytes > 0x00ffffffu || v_grp_in_bytes > 0x00ffffffu
        || stage_total > hmx_vtcm_bytes)
        return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    const uint64_t q_in_total_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * (q_in_fp16 ? 2u : 4u);
    const uint64_t k_in_total_bytes = uint64_t(tokens) * uint64_t(kv_heads) * uint64_t(HeadDim) * (k_in_fp16 ? 2u : 4u);
    const uint64_t v_in_total_bytes = uint64_t(tokens) * uint64_t(kv_heads) * uint64_t(HeadDim) * (v_in_fp16 ? 2u : 4u);
    const uint64_t q_out_total_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * (q_out_fp16 ? 2u : 4u);
    constexpr uint32_t q_vtcm_off = 4u * 1024u * 1024u;
    const bool q_to_vtcm = q_out_fp16 && (q_out_total_bytes <= 2u * 1024u * 1024u)
                           && (uint64_t(q_vtcm_off) + q_out_total_bytes + stage_total <= hmx_vtcm_bytes);
    ddr_bypass_flush_if_needed3(q_src, q_in_total_bytes, k_src, k_in_total_bytes, v_src, v_in_total_bytes);
    if (!q_to_vtcm) ddr_bypass_prepare_dst(q_dst, q_out_total_bytes);
    const bool use_kv_nt = !((reinterpret_cast<uintptr_t>(kv_cache) | (HeadDim * 2)) & 127);
    const bool can_kv_udma = (kv_heads <= 12) && (block_size >= B) && ((block_size % B) == 0);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    alignas(64) float part_qm[pool_parts][256];
    alignas(64) float q_sig_vals[3] = {0.0f, 0.0f, 0.0f};
    bool all_kv_udma = can_kv_udma;
    constexpr int NV = HeadDim / 32;
    constexpr int NVH = HeadDim / 64;
    constexpr int NR = RotDim / 32;
    constexpr int HALF = RotDim / 64;
    const int64_t n_groups = tokens / B;
    const uint32_t q_in_stage_off = (q_in_fp16 && !q_out_fp16) ? (q_grp_out_bytes / 2u) : 0u;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t g_beg = n_groups * part / parts;
        const int64_t g_end = n_groups * (part + 1) / parts;
        for (int64_t h = 0; h < q_heads; ++h) part_qm[part][h] = 0.0f;
        if (g_beg >= g_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + slot_bytes };
        udma_ring &ring = g_w8a8_udma_rings[part];
        udma_descriptor *pend[2][3] = {{nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr}};
        udma_descriptor *out_last[2] = {nullptr, nullptr};
        auto issue = [&](int64_t g, int b) {
            const uint8_t *qs_b = reinterpret_cast<const uint8_t *>(q_src) + uint64_t(g) * q_grp_in_bytes;
            const uint8_t *ks_b = reinterpret_cast<const uint8_t *>(k_src) + uint64_t(g) * k_grp_in_bytes;
            const uint8_t *vs_b = reinterpret_cast<const uint8_t *>(v_src) + uint64_t(g) * v_grp_in_bytes;
            pend[b][0] = udma_push_contig_v81(ring, qs_b, sbuf[b] + q_in_stage_off, q_grp_in_bytes, true);
            pend[b][1] = udma_push_contig_v81(ring, ks_b, sbuf[b] + q_grp_al, k_grp_in_bytes, true);
            pend[b][2] = udma_push_contig_v81(ring, vs_b, sbuf[b] + q_grp_al + k_grp_al, v_grp_in_bytes, true);
        };
        const HVX_VectorPred q_all = hvx_pred_all_true();
        const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
        const HVX_Vector abs_hf = Q6_Vh_vsplat_R(0x7fff);
        const HVX_Vector half_sign_hf = Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_Vh_vsplat_R(static_cast<int>(0x8000u)), Q6_V_vzero());
        const HVX_Vector inv_hd_v = hvx_f32(1.0f / float(HeadDim));
        const HVX_Vector q_eps_v = hvx_f32(q_eps);
        const HVX_Vector k_eps_v = hvx_f32(k_eps);
        constexpr int NRH = RotDim / 64;
        constexpr int HALF_H = (RotDim == HeadDim) ? (NVH / 2) : 0;
        const bool q_fast_fp16 = q_in_fp16 && q_out_fp16 && q_inline_sq && !q_has_bias && (q_heads <= 32)
                                 && ((RotDim == HeadDim) || (RotDim == 64 && HeadDim == 256));
        const bool k_fast_fp16 = k_in_fp16 && k_inline_sq && !k_has_bias && (kv_heads <= 32)
                                 && ((RotDim == HeadDim) || (RotDim == 64 && HeadDim == 256));
        HVX_Vector q_sc[NV], q_bi[NV], k_sc[NV], k_bi[NV];
        HVX_Vector q_sc_hf[NVH], k_sc_hf[NVH];
        for (int i = 0; i < NV; ++i) {
            q_sc[i] = *reinterpret_cast<const HVX_UVector *>(q_scale + 32 * i);
            k_sc[i] = *reinterpret_cast<const HVX_UVector *>(k_scale + 32 * i);
            if (q_has_bias) q_bi[i] = *reinterpret_cast<const HVX_UVector *>(q_bias + 32 * i);
            if (k_has_bias) k_bi[i] = *reinterpret_cast<const HVX_UVector *>(k_bias + 32 * i);
        }
        for (int i = 0; i < NVH; ++i) {
            q_sc_hf[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(q_sc[2 * i], q_sc[2 * i + 1]));
            k_sc_hf[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(k_sc[2 * i], k_sc[2 * i + 1]));
        }
        HVX_Vector vmx[64];
        const int64_t qh_reg = q_heads < 64 ? q_heads : 64;
        for (int64_t h = 0; h < qh_reg; ++h) vmx[h] = Q6_V_vzero();
        const uint32_t kv_head_bytes = uint32_t(B * HeadDim * 2);

        issue(g_beg, 0);
        for (int64_t g = g_beg; g < g_end; ++g) {
            const int cur = int((g - g_beg) & 1), nxt = cur ^ 1;
            // Always drain previous output UDMA on nxt slot BEFORE pushing next input (prevents >32 ring wrap on last iter!).
            if (out_last[nxt]) { udma_wait(out_last[nxt]); out_last[nxt] = nullptr; }
            if (g + 1 < g_end) issue(g + 1, nxt);
            udma_wait(pend[cur][0]);
            udma_wait(pend[cur][1]);
            udma_wait(pend[cur][2]);
            HVX_Vector *q_blk = reinterpret_cast<HVX_Vector *>(sbuf[cur]);
            const HVX_Vector *q_in_blk = reinterpret_cast<const HVX_Vector *>(sbuf[cur] + q_in_stage_off);
            const HVX_Vector *k_blk = reinterpret_cast<const HVX_Vector *>(sbuf[cur] + q_grp_al);
            const HVX_Vector *v_blk = reinterpret_cast<const HVX_Vector *>(sbuf[cur] + q_grp_al + k_grp_al);
            _Float16 *k_out_vtcm = reinterpret_cast<_Float16 *>(sbuf[cur] + q_grp_al + k_grp_al + v_grp_al);
            _Float16 *v_out_vtcm = k_out_vtcm + kv_heads * B * HeadDim;
            const int64_t pos0 = seq_pos + g * B;
            const bool grp_kv_udma = can_kv_udma && ((pos0 % block_size) + B <= block_size);
            if (!grp_kv_udma) all_kv_udma = false;

            for (int64_t dt = 0; dt < B; ++dt) {
                const int64_t t = g * B + dt;
                HVX_Vector cs_v[NR], sn_v[NR];
                HVX_Vector cs_hf[NRH], sn_hf[NRH];
                const float *cs = cos_tbl + t * cos_step;
                const float *sn = sin_tbl + t * cos_step;
                for (int i = 0; i < NR; ++i) {
                    cs_v[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                    sn_v[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
                }
                if (q_fast_fp16 || k_fast_fp16) {
                    for (int i = 0; i < NRH; ++i) {
                        cs_hf[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(cs_v[2 * i], cs_v[2 * i + 1]));
                        sn_hf[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(sn_v[2 * i], sn_v[2 * i + 1]));
                    }
                }
                // Q norm + RoPE + max (written directly to VTCM [4 MiB..6 MiB) when q_to_vtcm, else in-place into sbuf for UDMA!)
                const HVX_Vector *q_tok_in = q_in_blk + dt * q_heads * (q_in_fp16 ? NVH : NV);
                HVX_Vector *q_tok_out = q_to_vtcm
                    ? (reinterpret_cast<HVX_Vector *>(vtcm + q_vtcm_off) + t * q_heads * NVH)
                    : (q_blk + dt * q_heads * (q_out_fp16 ? NVH : NV));
                if (q_fast_fp16) {
                    alignas(128) float sq_buf[32];
                    for (int h = 0; h < 32; ++h) sq_buf[h] = 0.0f;
                    for (int64_t h = 0; h < q_heads; ++h) {
                        const HVX_Vector *qh = q_tok_in + h * NVH;
                        HVX_Vector sq_lo = Q6_V_vzero(), sq_hi = Q6_V_vzero();
                        for (int i = 0; i < NVH; ++i) {
                            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(qh[i], qh[i]);
                            sq_lo = Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, Q6_V_lo_W(p));
                            sq_hi = Q6_Vqf32_vadd_Vqf32Vqf32(sq_hi, Q6_V_hi_W(p));
                        }
                        sq_buf[h] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, sq_hi)));
                    }
                    const HVX_Vector vsq = *reinterpret_cast<const HVX_Vector *>(sq_buf);
                    const HVX_Vector vinv = hvx_rsqrt_sf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsq, inv_hd_v), q_eps_v));
                    alignas(128) uint16_t inv_h_arr[64];
                    *reinterpret_cast<HVX_Vector *>(inv_h_arr) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vinv, vinv));
                    for (int64_t h = 0; h < q_heads; ++h) {
                        const HVX_Vector *qh = q_tok_in + h * NVH;
                        HVX_Vector *oh = q_tok_out + h * NVH;
                        const HVX_Vector inv_h = Q6_Vh_vsplat_R(inv_h_arr[h]);
                        HVX_Vector n_h[NVH];
                        for (int i = 0; i < NVH; ++i) {
                            const HVX_Vector sc_h = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(q_sc_hf[i], inv_h));
                            n_h[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qh[i], sc_h));
                        }
                        HVX_Vector hm = vmx[h];
                        if constexpr (RotDim == HeadDim) {
                            for (int i = 0; i < HALF_H; ++i) {
                                const HVX_Vector r_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i], cs_hf[i]),
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i + HALF_H], sn_hf[i])));
                                const HVX_Vector r_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i + HALF_H], cs_hf[i + HALF_H]),
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i], sn_hf[i + HALF_H])));
                                oh[i] = r_lo;
                                oh[i + HALF_H] = r_hi;
                                hm = Q6_Vhf_vmax_VhfVhf(hm, Q6_V_vand_VV(r_lo, abs_hf));
                                hm = Q6_Vhf_vmax_VhfVhf(hm, Q6_V_vand_VV(r_hi, abs_hf));
                            }
                        } else {
                            // RotDim == 64 && HeadDim == 256: rotate within n_h[0], pass through n_h[1..3]!
                            const HVX_Vector rot0 = Q6_V_vxor_VV(Q6_V_vror_VR(n_h[0], 64), half_sign_hf);
                            const HVX_Vector r0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                                Q6_Vqf16_vmpy_VhfVhf(n_h[0], cs_hf[0]),
                                Q6_Vqf16_vmpy_VhfVhf(rot0, sn_hf[0])));
                            oh[0] = r0;
                            hm = Q6_Vhf_vmax_VhfVhf(hm, Q6_V_vand_VV(r0, abs_hf));
                            for (int i = 1; i < NVH; ++i) {
                                oh[i] = n_h[i];
                                hm = Q6_Vhf_vmax_VhfVhf(hm, Q6_V_vand_VV(n_h[i], abs_hf));
                            }
                        }
                        vmx[h] = hm;
                        if (h == 0 && (t == 0 || t == (tokens >> 1))) {
                            const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(oh[0]))), 0);
                            float f; memcpy(&f, &bits, 4);
                            if (t == 0) q_sig_vals[0] = f; else q_sig_vals[1] = f;
                        }
                        if (h == q_heads - 1 && t == tokens - 1) {
                            const int32_t bits = Q6_R_vextract_VR(Q6_V_hi_W(Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(oh[NVH - 1]))), 124);
                            float f; memcpy(&f, &bits, 4);
                            q_sig_vals[2] = f;
                        }
                    }
                } else {
                    for (int64_t h = 0; h < q_heads; ++h) {
                        HVX_Vector xh[NV];
                        if (q_in_fp16) {
                            const HVX_Vector *qh = q_tok_in + h * NVH;
                            for (int i = 0; i < NVH; ++i) {
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qh[i]));
                                xh[2 * i + 0] = Q6_V_lo_W(w);
                                xh[2 * i + 1] = Q6_V_hi_W(w);
                            }
                        } else {
                            const HVX_Vector *qf = q_tok_in + h * NV;
                            for (int i = 0; i < NV; ++i) xh[i] = qf[i];
                        }
                        float sq_sum;
                        if (q_inline_sq) {
                            HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                            for (int i = 0; i < NV; i += 2) {
                                sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xh[i], xh[i]));
                                sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(xh[i + 1], xh[i + 1]));
                            }
                            sq_sum = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                        } else {
                            sq_sum = q_stats[t * q_heads + h];
                        }
                        const HVX_Vector inv = hvx_f32(ftt::rsqrt(ftt::max(sq_sum / float(HeadDim), 0.0f) + q_eps));
                        HVX_Vector n[NV];
                        for (int i = 0; i < NV; ++i) {
                            const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[i], inv), q_sc[i]);
                            n[i] = q_has_bias ? Q6_Vsf_vadd_VsfVsf(sc, q_bi[i]) : sc;
                        }
                        HVX_Vector hm = (h < qh_reg) ? vmx[h] : Q6_V_vzero();
                        HVX_Vector r_arr[NV];
                        for (int i = 0; i < NV; ++i) {
                            HVX_Vector r = n[i];
                            if (i < NR) {
                                const HVX_Vector rot = (i < HALF) ? Q6_V_vxor_VV(n[i + HALF], sign_mask) : n[i - HALF];
                                r = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i], cs_v[i]), Q6_Vsf_vmpy_VsfVsf(rot, sn_v[i]));
                            }
                            hm = Q6_Vsf_vmax_VsfVsf(hm, Q6_V_vand_VV(r, abs_mask));
                            r_arr[i] = r;
                        }
                        if (q_out_fp16) {
                            HVX_Vector *oh = q_tok_out + h * NVH;
                            for (int i = 0; i < NVH; ++i)
                                oh[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r_arr[2 * i], r_arr[2 * i + 1]));
                        } else {
                            HVX_Vector *of = q_tok_out + h * NV;
                            for (int i = 0; i < NV; ++i) of[i] = r_arr[i];
                        }
                        if (h == 0 && (t == 0 || t == (tokens >> 1))) {
                            int32_t bits = Q6_R_vextract_VR(r_arr[0], 0);
                            float f; memcpy(&f, &bits, 4);
                            if (t == 0) q_sig_vals[0] = f; else q_sig_vals[1] = f;
                        }
                        if (h == q_heads - 1 && t == tokens - 1) {
                            int32_t bits = Q6_R_vextract_VR(r_arr[NV - 1], 124);
                            float f; memcpy(&f, &bits, 4);
                            q_sig_vals[2] = f;
                        }
                        if (h < qh_reg) vmx[h] = hm;
                        else {
                            hm = vmax_reduce_sf(hm);
                            int32_t bits = Q6_R_vextract_VR(hm, 0);
                            float f; memcpy(&f, &bits, 4);
                            if (f > part_qm[part][h]) part_qm[part][h] = f;
                        }
                    }
                }

                // K norm + RoPE and V -> head-major VTCM buffer (or fallback direct HVX store)
                const int64_t pos = seq_pos + t;
                const int64_t phys_blk = grp_kv_udma ? 0 : static_cast<int64_t>(block_table[pos / block_size]);
                const int64_t blk_off = grp_kv_udma ? 0 : (pos % block_size);
                const int64_t k_blk_base = (phys_blk * num_layers + layer_id) * 2 * kv_heads;
                const int64_t v_blk_base = k_blk_base + kv_heads;
                const HVX_Vector *k_tok = k_blk + dt * kv_heads * (k_in_fp16 ? NVH : NV);
                const HVX_Vector *v_tok = v_blk + dt * kv_heads * (v_in_fp16 ? NVH : NV);
                alignas(128) uint16_t k_inv_h_arr[64];
                if (k_fast_fp16) {
                    alignas(128) float ksq_buf[32];
                    for (int h = 0; h < 32; ++h) ksq_buf[h] = 0.0f;
                    for (int64_t h = 0; h < kv_heads; ++h) {
                        const HVX_Vector *kh = k_tok + h * NVH;
                        HVX_Vector sq_lo = Q6_V_vzero(), sq_hi = Q6_V_vzero();
                        for (int i = 0; i < NVH; ++i) {
                            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(kh[i], kh[i]);
                            sq_lo = Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, Q6_V_lo_W(p));
                            sq_hi = Q6_Vqf32_vadd_Vqf32Vqf32(sq_hi, Q6_V_hi_W(p));
                        }
                        ksq_buf[h] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq_lo, sq_hi)));
                    }
                    const HVX_Vector vsq = *reinterpret_cast<const HVX_Vector *>(ksq_buf);
                    const HVX_Vector vinv = hvx_rsqrt_sf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vsq, inv_hd_v), k_eps_v));
                    *reinterpret_cast<HVX_Vector *>(k_inv_h_arr) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vinv, vinv));
                }
                for (int64_t h = 0; h < kv_heads; ++h) {
                    _Float16 *kdst = grp_kv_udma ? (k_out_vtcm + (h * B + dt) * HeadDim)
                                                 : (kv_cache + ((k_blk_base + h) * block_size + blk_off) * HeadDim);
                    if (k_fast_fp16) {
                        const HVX_Vector *kh = k_tok + h * NVH;
                        const HVX_Vector inv_h = Q6_Vh_vsplat_R(k_inv_h_arr[h]);
                        HVX_Vector n_h[NVH];
                        for (int i = 0; i < NVH; ++i) {
                            const HVX_Vector sc_h = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(k_sc_hf[i], inv_h));
                            n_h[i] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kh[i], sc_h));
                        }
                        auto store_kh = [&](int idx, HVX_Vector hf) {
                            if (grp_kv_udma) *reinterpret_cast<HVX_Vector *>(kdst + 64 * idx) = hf;
                            else if (use_kv_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(kdst + 64 * idx), hf, q_all);
                            else *reinterpret_cast<HVX_UVector *>(kdst + 64 * idx) = hf;
                        };
                        if constexpr (RotDim == HeadDim) {
                            for (int i = 0; i < HALF_H; ++i) {
                                store_kh(i, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vqf16(
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i], cs_hf[i]),
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i + HALF_H], sn_hf[i]))));
                                store_kh(i + HALF_H, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i + HALF_H], cs_hf[i + HALF_H]),
                                    Q6_Vqf16_vmpy_VhfVhf(n_h[i], sn_hf[i + HALF_H]))));
                            }
                        } else {
                            const HVX_Vector rot0 = Q6_V_vxor_VV(Q6_V_vror_VR(n_h[0], 64), half_sign_hf);
                            store_kh(0, Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(
                                Q6_Vqf16_vmpy_VhfVhf(n_h[0], cs_hf[0]),
                                Q6_Vqf16_vmpy_VhfVhf(rot0, sn_hf[0]))));
                            for (int i = 1; i < NVH; ++i) store_kh(i, n_h[i]);
                        }
                    } else {
                        HVX_Vector xh[NV];
                        if (k_in_fp16) {
                            const HVX_Vector *kh = k_tok + h * NVH;
                            for (int i = 0; i < NVH; ++i) {
                                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(kh[i]));
                                xh[2 * i + 0] = Q6_V_lo_W(w);
                                xh[2 * i + 1] = Q6_V_hi_W(w);
                            }
                        } else {
                            const HVX_Vector *kf = k_tok + h * NV;
                            for (int i = 0; i < NV; ++i) xh[i] = kf[i];
                        }
                        float sq_sum;
                        if (k_inline_sq) {
                            HVX_Vector sq0 = Q6_V_vzero(), sq1 = Q6_V_vzero();
                            for (int i = 0; i < NV; i += 2) {
                                sq0 = Q6_Vqf32_vadd_Vqf32Vqf32(sq0, Q6_Vqf32_vmpy_VsfVsf(xh[i], xh[i]));
                                sq1 = Q6_Vqf32_vadd_Vqf32Vqf32(sq1, Q6_Vqf32_vmpy_VsfVsf(xh[i + 1], xh[i + 1]));
                            }
                            sq_sum = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(sq0, sq1)));
                        } else {
                            sq_sum = k_stats[t * kv_heads + h];
                        }
                        const HVX_Vector inv = hvx_f32(ftt::rsqrt(ftt::max(sq_sum / float(HeadDim), 0.0f) + k_eps));
                        HVX_Vector n[NV];
                        for (int i = 0; i < NV; ++i) {
                            const HVX_Vector sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vmpy_VsfVsf(xh[i], inv), k_sc[i]);
                            n[i] = k_has_bias ? Q6_Vsf_vadd_VsfVsf(sc, k_bi[i]) : sc;
                        }
                        for (int i = 0; i < NV; i += 2) {
                            HVX_Vector r0 = n[i], r1 = n[i + 1];
                            if (i < NR) {
                                const HVX_Vector rot0 = (i < HALF) ? Q6_V_vxor_VV(n[i + HALF], sign_mask) : n[i - HALF];
                                r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i], cs_v[i]), Q6_Vsf_vmpy_VsfVsf(rot0, sn_v[i]));
                            }
                            if (i + 1 < NR) {
                                const HVX_Vector rot1 = (i + 1 < HALF) ? Q6_V_vxor_VV(n[i + 1 + HALF], sign_mask) : n[i + 1 - HALF];
                                r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(n[i + 1], cs_v[i + 1]), Q6_Vsf_vmpy_VsfVsf(rot1, sn_v[i + 1]));
                            }
                            const HVX_Vector hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r0, r1));
                            if (grp_kv_udma) *reinterpret_cast<HVX_Vector *>(kdst + 32 * i) = hf;
                            else if (use_kv_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(kdst + 32 * i), hf, q_all);
                            else *reinterpret_cast<HVX_UVector *>(kdst + 32 * i) = hf;
                        }
                    }
                    _Float16 *vdst = grp_kv_udma ? (v_out_vtcm + (h * B + dt) * HeadDim)
                                                 : (kv_cache + ((v_blk_base + h) * block_size + blk_off) * HeadDim);
                    if (v_in_fp16) {
                        const HVX_Vector *vh = v_tok + h * NVH;
                        for (int i = 0; i < NVH; ++i) {
                            const HVX_Vector hf = vh[i];
                            if (grp_kv_udma) *reinterpret_cast<HVX_Vector *>(vdst + 64 * i) = hf;
                            else if (use_kv_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(vdst + 64 * i), hf, q_all);
                            else *reinterpret_cast<HVX_UVector *>(vdst + 64 * i) = hf;
                        }
                    } else {
                        const HVX_Vector *vh = v_tok + h * NV;
                        for (int i = 0; i < NV; i += 2) {
                            const HVX_Vector hf = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vh[i], vh[i + 1]));
                            if (grp_kv_udma) *reinterpret_cast<HVX_Vector *>(vdst + 32 * i) = hf;
                            else if (use_kv_nt) hvx_store_nt_aligned(reinterpret_cast<float *>(vdst + 32 * i), hf, q_all);
                            else *reinterpret_cast<HVX_UVector *>(vdst + 32 * i) = hf;
                        }
                    }
                }
            }
            // Push contiguous 1D UDMA dst_bypass=1 for Q (skipped when q_to_vtcm!) and per-head K/V (2-4 KB each)!
            if (!q_to_vtcm) {
                out_last[cur] = udma_push_contig_v81(
                    ring, sbuf[cur], reinterpret_cast<uint8_t *>(q_dst) + uint64_t(g) * q_grp_out_bytes, q_grp_out_bytes, true);
            }
            if (grp_kv_udma) {
                const int64_t phys_blk = static_cast<int64_t>(block_table[pos0 / block_size]);
                const int64_t blk_off = pos0 % block_size;
                const int64_t k_blk_base = (phys_blk * num_layers + layer_id) * 2 * kv_heads;
                const int64_t v_blk_base = k_blk_base + kv_heads;
                for (int64_t h = 0; h < kv_heads; ++h) {
                    udma_push_contig_v81(ring, k_out_vtcm + h * B * HeadDim,
                                         kv_cache + ((k_blk_base + h) * block_size + blk_off) * HeadDim, kv_head_bytes, true);
                    out_last[cur] = udma_push_contig_v81(ring, v_out_vtcm + h * B * HeadDim,
                                                         kv_cache + ((v_blk_base + h) * block_size + blk_off) * HeadDim, kv_head_bytes, true);
                }
            }
        }
        if (out_last[0]) udma_wait(out_last[0]);
        if (out_last[1]) udma_wait(out_last[1]);
        for (int64_t h = 0; h < qh_reg; ++h) {
            if (q_fast_fp16) {
                HVX_Vector hm = vmx[h];
                for (int s = 64; s >= 2; s >>= 1) hm = Q6_Vhf_vmax_VhfVhf(hm, Q6_V_vror_VR(hm, s));
                const int32_t bits = Q6_R_vextract_VR(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(hm)), 0);
                float f; memcpy(&f, &bits, 4);
                part_qm[part][h] = f;
            } else {
                HVX_Vector hm = vmax_reduce_sf(vmx[h]);
                int32_t bits = Q6_R_vextract_VR(hm, 0);
                float f; memcpy(&f, &bits, 4);
                part_qm[part][h] = f;
            }
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (q_to_vtcm) {
        g_q_rot_vtcm = {g_hmx_acquire_gen, q_dst, q_vtcm_off, tokens, q_heads * HeadDim, true};
        fp16_buf_drop(q_dst);
    } else {
        g_q_rot_vtcm.valid = false;
        ddr_bypass_mark_clean(q_dst, q_out_total_bytes);
        if (q_out_fp16) fp16_buf_mark(q_dst, tokens, q_heads * HeadDim);
        else fp16_buf_drop(q_dst);
    }
    if (all_kv_udma) {
        if (seq_pos == 0) g_kv_udma_clean = true;
    } else {
        g_kv_udma_clean = false;
    }
    g_q_max_board.q_ptr = q_dst;
    g_q_max_board.tokens = tokens;
    g_q_max_board.q_heads = q_heads;
    g_q_max_board.head_dim = HeadDim;
    for (int64_t h = 0; h < q_heads; ++h) {
        float m = 0.0f;
        for (unsigned p = 0; p < pool_parts; ++p) if (part_qm[p][h] > m) m = part_qm[p][h];
        g_q_max_board.head_max[h] = m;
    }
    uint32_t qsig = 2166136261u;
    for (int i = 0; i < 3; ++i) {
        uint32_t b; memcpy(&b, &q_sig_vals[i], 4);
        qsig = (qsig ^ b) * 16777619u;
    }
    g_q_max_board.sig = qsig;
    g_q_max_board.valid = true;
    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
    }
}

// Fused 153 GB/s UDMA standalone RoPE (no-QK-Norm models such as MiniCPM5-15B):
// - Streams FP16 or FP32 Q via 1D UDMA src_bypass=1 (zero L2 flush after W8A8 q_proj)
// - Rotates in exact FP32 HVX and computes per-head max|Q_rot| -> publishes g_q_max_board (eliminates scan_q!)
// - Writes compact FP16 Q_rot directly to VTCM (<= 2 MiB) or via 1D UDMA dst_bypass=1 (zero L2 flush in Attention!)
template <int HeadDim, int RotDim>
__attribute__((noinline)) inline bool rope_udma_q_v81_impl(
    const float *q_src, const float *cos_tbl, const float *sin_tbl, float *q_dst,
    int64_t tokens, int64_t q_heads, int64_t cos_step, bool want_q_fp16_out = false) {
    if constexpr (HeadDim % 64 != 0 || RotDim % 64 != 0 || RotDim > HeadDim) {
        (void)q_src; (void)cos_tbl; (void)sin_tbl; (void)q_dst;
        (void)tokens; (void)q_heads; (void)cos_step; (void)want_q_fp16_out;
        return false;
    } else {
    if (tokens < 128 || (tokens % 8) != 0 || q_heads <= 0 || q_heads > 256) return false;
    const uint64_t q_fp32_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * 4u;
    if (q_fp32_bytes < 1024u * 1024u) return false;
    const bool q_in_fp16 = fp16_buf_consume(q_src, tokens, q_heads * HeadDim);
    const bool q_out_fp16 = want_q_fp16_out && ((tokens % 64) == 0) && (q_src != q_dst || q_in_fp16);
    constexpr int64_t B = 8;
    const uint32_t q_grp_in_bytes = uint32_t(B * q_heads * HeadDim * (q_in_fp16 ? 2 : 4));
    const uint32_t q_grp_out_bytes = uint32_t(B * q_heads * HeadDim * (q_out_fp16 ? 2 : 4));
    const uint32_t q_grp_max_bytes = q_grp_in_bytes > q_grp_out_bytes ? q_grp_in_bytes : q_grp_out_bytes;
    const uint32_t slot_bytes = (q_grp_max_bytes + 2047u) & ~2047u;
    const uint32_t stage_per_part = 2u * slot_bytes;
    const uint32_t stage_total = pool_parts * stage_per_part;
    if (q_grp_max_bytes > 0x00ffffffu || stage_total > hmx_vtcm_bytes) return false;

    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return false;

    const uint64_t q_in_total_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * (q_in_fp16 ? 2u : 4u);
    const uint64_t q_out_total_bytes = uint64_t(tokens) * uint64_t(q_heads) * uint64_t(HeadDim) * (q_out_fp16 ? 2u : 4u);
    constexpr uint32_t q_vtcm_off = 4u * 1024u * 1024u;
    const bool q_to_vtcm = q_out_fp16 && (q_out_total_bytes <= 2u * 1024u * 1024u)
                           && (uint64_t(q_vtcm_off) + q_out_total_bytes + stage_total <= hmx_vtcm_bytes);
    ddr_bypass_flush_if_needed(q_src, q_in_total_bytes);
    if (!q_to_vtcm) ddr_bypass_prepare_dst(q_dst, q_out_total_bytes);
    uint8_t *sbase = vtcm + hmx_vtcm_bytes - stage_total;
    alignas(64) float part_qm[pool_parts][256];
    alignas(64) float q_sig_vals[3] = {0.0f, 0.0f, 0.0f};
    constexpr int NV = HeadDim / 32;
    constexpr int NVH = HeadDim / 64;
    constexpr int NR = RotDim / 32;
    constexpr int HALF = RotDim / 64;
    const int64_t n_groups = tokens / B;
    const uint32_t q_in_stage_off = (q_in_fp16 && !q_out_fp16) ? (q_grp_out_bytes / 2u) : 0u;

    auto worker = [&](unsigned part, unsigned parts) {
        const int64_t g_beg = n_groups * part / parts;
        const int64_t g_end = n_groups * (part + 1) / parts;
        for (int64_t h = 0; h < q_heads; ++h) part_qm[part][h] = 0.0f;
        if (g_beg >= g_end) return;
        uint8_t *sbuf[2] = { sbase + part * stage_per_part, sbase + part * stage_per_part + slot_bytes };
        udma_ring &ring = g_w8a8_udma_rings[part];
        udma_descriptor *pend[2] = {nullptr, nullptr};
        udma_descriptor *out_last[2] = {nullptr, nullptr};
        auto issue = [&](int64_t g, int b) {
            const uint8_t *qs_b = reinterpret_cast<const uint8_t *>(q_src) + uint64_t(g) * q_grp_in_bytes;
            pend[b] = udma_push_contig_v81(ring, qs_b, sbuf[b] + q_in_stage_off, q_grp_in_bytes, true);
        };
        const HVX_Vector sign_mask = Q6_V_vsplat_R(static_cast<int>(0x80000000u));
        const HVX_Vector abs_mask = Q6_V_vsplat_R(0x7fffffff);
        HVX_Vector vmx[64];
        const int64_t qh_reg = q_heads < 64 ? q_heads : 64;
        for (int64_t h = 0; h < qh_reg; ++h) vmx[h] = Q6_V_vzero();

        issue(g_beg, 0);
        for (int64_t g = g_beg; g < g_end; ++g) {
            const int cur = int((g - g_beg) & 1), nxt = cur ^ 1;
            if (out_last[nxt]) { udma_wait(out_last[nxt]); out_last[nxt] = nullptr; }
            if (g + 1 < g_end) issue(g + 1, nxt);
            udma_wait(pend[cur]);
            HVX_Vector *q_blk = reinterpret_cast<HVX_Vector *>(sbuf[cur]);
            const HVX_Vector *q_in_blk = reinterpret_cast<const HVX_Vector *>(sbuf[cur] + q_in_stage_off);
            for (int64_t dt = 0; dt < B; ++dt) {
                const int64_t t = g * B + dt;
                HVX_Vector cs_v[NR], sn_v[NR];
                const float *cs = cos_tbl + t * cos_step;
                const float *sn = sin_tbl + t * cos_step;
                for (int i = 0; i < NR; ++i) {
                    cs_v[i] = *reinterpret_cast<const HVX_UVector *>(cs + 32 * i);
                    sn_v[i] = *reinterpret_cast<const HVX_UVector *>(sn + 32 * i);
                }
                const HVX_Vector *q_tok_in = q_in_blk + dt * q_heads * (q_in_fp16 ? NVH : NV);
                HVX_Vector *q_tok_out = q_to_vtcm
                    ? (reinterpret_cast<HVX_Vector *>(vtcm + q_vtcm_off) + t * q_heads * NVH)
                    : (q_blk + dt * q_heads * (q_out_fp16 ? NVH : NV));
                for (int64_t h = 0; h < q_heads; ++h) {
                    HVX_Vector xh[NV];
                    if (q_in_fp16) {
                        const HVX_Vector *qh = q_tok_in + h * NVH;
                        for (int i = 0; i < NVH; ++i) {
                            const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(qh[i]));
                            xh[2 * i + 0] = Q6_V_lo_W(w);
                            xh[2 * i + 1] = Q6_V_hi_W(w);
                        }
                    } else {
                        const HVX_Vector *qf = q_tok_in + h * NV;
                        for (int i = 0; i < NV; ++i) xh[i] = qf[i];
                    }
                    HVX_Vector hm = (h < qh_reg) ? vmx[h] : Q6_V_vzero();
                    HVX_Vector r_arr[NV];
                    for (int i = 0; i < NV; ++i) {
                        HVX_Vector r = xh[i];
                        if (i < NR) {
                            const HVX_Vector rot = (i < HALF) ? Q6_V_vxor_VV(xh[i + HALF], sign_mask) : xh[i - HALF];
                            r = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                                Q6_Vqf32_vmpy_VsfVsf(xh[i], cs_v[i]),
                                Q6_Vqf32_vmpy_VsfVsf(rot, sn_v[i])));
                        }
                        hm = Q6_Vsf_vmax_VsfVsf(hm, Q6_V_vand_VV(r, abs_mask));
                        r_arr[i] = r;
                    }
                    if (q_out_fp16) {
                        HVX_Vector *oh = q_tok_out + h * NVH;
                        for (int i = 0; i < NVH; ++i)
                            oh[i] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(r_arr[2 * i], r_arr[2 * i + 1]));
                    } else {
                        HVX_Vector *of = q_tok_out + h * NV;
                        for (int i = 0; i < NV; ++i) of[i] = r_arr[i];
                    }
                    if (h == 0 && (t == 0 || t == (tokens >> 1))) {
                        int32_t bits = Q6_R_vextract_VR(r_arr[0], 0);
                        float f; memcpy(&f, &bits, 4);
                        if (t == 0) q_sig_vals[0] = f; else q_sig_vals[1] = f;
                    }
                    if (h == q_heads - 1 && t == tokens - 1) {
                        int32_t bits = Q6_R_vextract_VR(r_arr[NV - 1], 124);
                        float f; memcpy(&f, &bits, 4);
                        q_sig_vals[2] = f;
                    }
                    if (h < qh_reg) vmx[h] = hm;
                    else {
                        hm = vmax_reduce_sf(hm);
                        int32_t bits = Q6_R_vextract_VR(hm, 0);
                        float f; memcpy(&f, &bits, 4);
                        if (f > part_qm[part][h]) part_qm[part][h] = f;
                    }
                }
            }
            if (!q_to_vtcm) {
                out_last[cur] = udma_push_contig_v81(
                    ring, sbuf[cur], reinterpret_cast<uint8_t *>(q_dst) + uint64_t(g) * q_grp_out_bytes, q_grp_out_bytes, true);
            }
        }
        if (out_last[0]) udma_wait(out_last[0]);
        if (out_last[1]) udma_wait(out_last[1]);
        for (int64_t h = 0; h < qh_reg; ++h) {
            HVX_Vector hm = vmax_reduce_sf(vmx[h]);
            int32_t bits = Q6_R_vextract_VR(hm, 0);
            float f; memcpy(&f, &bits, 4);
            part_qm[part][h] = f;
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(worker) *>(o))(p, ps); }, &worker);

    if (q_to_vtcm) {
        g_q_rot_vtcm = {g_hmx_acquire_gen, q_dst, q_vtcm_off, tokens, q_heads * HeadDim, true};
        fp16_buf_drop(q_dst);
    } else {
        g_q_rot_vtcm.valid = false;
        ddr_bypass_mark_clean(q_dst, q_out_total_bytes);
        if (q_out_fp16) fp16_buf_mark(q_dst, tokens, q_heads * HeadDim);
        else fp16_buf_drop(q_dst);
    }
    g_q_max_board.q_ptr = q_dst;
    g_q_max_board.tokens = tokens;
    g_q_max_board.q_heads = q_heads;
    g_q_max_board.head_dim = HeadDim;
    for (int64_t h = 0; h < q_heads; ++h) {
        float m = 0.0f;
        for (unsigned p = 0; p < pool_parts; ++p) if (part_qm[p][h] > m) m = part_qm[p][h];
        g_q_max_board.head_max[h] = m;
    }
    uint32_t qsig = 2166136261u;
    for (int i = 0; i < 3; ++i) {
        uint32_t b; memcpy(&b, &q_sig_vals[i], 4);
        qsig = (qsig ^ b) * 16777619u;
    }
    g_q_max_board.sig = qsig;
    g_q_max_board.valid = true;
    g_kq_act_cache.valid = false;
    g_act_handoff.valid = false;
    hmx_release();
    return true;
    }
}

}  // namespace hmx_w8a8

#endif

}  // namespace hexagon
}  // namespace ftt

#if defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
extern "C" __attribute__((weak)) void ftt_hexagon_ddr_bypass_reset(void) {
    ftt::hexagon::hmx_w8a8::ddr_bypass_reset();
}
#endif
