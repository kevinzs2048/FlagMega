/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Q8_0 weight x int16_block32 activation matrix-vector products on HVX (v73),
// for the decode projections and the LM head of the Hexagon target.
//
// Panel layout. A Q8_0 matrix with N % 32 == 0 rows and K % 64 == 0 columns
// is rearranged in place, once, into panels of 32 rows. A panel holds K / 64
// tile pairs of 2176 bytes (exactly the 64 GGUF blocks they replace, so the
// matrix keeps its size and offsets):
//   [1024 B quants of tile 2t][1024 B quants of tile 2t + 1][128 B scales]
// Tile kt covers columns [32 kt, 32 kt + 32). Its quants are in row-pair
// order, byte p * 64 + 2 c + r = q[row c][32 kt + 2 p + r], so vector g of a
// tile widens (vunpack) to (q[c][4g], q[c][4g + 1]) in halfword pair c of its
// low half and (q[c][4g + 2], q[c][4g + 3]) in its high half. The scale
// vector holds the FP16 block scale d[c] of tile 2t in halfword lane 2c and
// that of tile 2t + 1 in lane 2c + 1, so one FP16 -> FP32 conversion yields
// both tiles' 32 scales (even lanes in the low vector, odd in the high).
//
// Arithmetic. The activation is rounded exactly as int16_block32 defines it
// (math._block_scaled): per 32-value block, scale s = amax / 32767 (FP32),
// code = round-half-even(x / s) clamped to +-32767. Each 32 x 32 tile dot is
// an exact int32 sum (|dot| <= 32 * 127 * 32767), scaled by d[c] * s in FP32
// and accumulated over K in FP32: sum_kt (d * s) * dot. The scalar reference
// rounds each product instead, so results differ only by FP32 rounding.
//
// Execution. Panels are split over four parts: the calling thread and three
// resident QuRT worker threads that sleep on a futex between jobs. Each part
// streams its contiguous panel range into its own VTCM slots by UDMA
// (bypassing L2, three chunks in flight) and computes from VTCM; without VTCM
// it reads the panels directly with L2 prefetch.
//
// Ownership. A matrix is either in panel layout (prepare_q8_0 succeeded:
// every reader must use the panel helpers) or pinned to the GGUF layout by a
// reader that cannot use panels (pin_q8_0_gguf); prepare refuses a pinned or
// partially overlapping range, so a shared (tied) matrix is never read in the
// wrong layout. Both tables live for the life of the loaded library, which is
// the life of its rdata buffer.
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#include <ftt/arch/hexagon/pool.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include "HAP_compute_res.h"
#include <stdint.h>
#include <stdlib.h>
#include <stdlib.h>
#include <string.h>
#include <type_traits>

#ifndef FTT_HEXAGON_PANEL_REGION_DEFINED
#define FTT_HEXAGON_PANEL_REGION_DEFINED
struct ftt_hexagon_panel_region {
    uintptr_t base;
    uintptr_t end;
    unsigned int tag;
};
#endif
extern "C" __attribute__((weak)) unsigned int ftt_hexagon_panel_tag;
extern "C" __attribute__((weak)) uintptr_t ftt_hexagon_panel_base;
extern "C" __attribute__((weak)) ftt_hexagon_panel_region ftt_hexagon_panel_regions[16];
extern "C" __attribute__((weak)) unsigned int ftt_hexagon_panel_region_count;

namespace ftt {
namespace hexagon {

inline void panel_identity(const void *ptr, uintptr_t &rel, unsigned int &tag) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if (&ftt_hexagon_panel_region_count != nullptr && &ftt_hexagon_panel_regions != nullptr) {
        const unsigned int n = ftt_hexagon_panel_region_count;
        if (n > 0u) {
            for (unsigned int i = 0; i < n; ++i) {
                if (addr >= ftt_hexagon_panel_regions[i].base && addr < ftt_hexagon_panel_regions[i].end) {
                    rel = addr - ftt_hexagon_panel_regions[i].base;
                    tag = ftt_hexagon_panel_regions[i].tag;
                    return;
                }
            }
            rel = addr;
            tag = 0u;
            return;
        }
    }
    rel = addr - ftt_hexagon_panel_base;
    tag = ftt_hexagon_panel_tag;
}

constexpr unsigned q8_0_panel_rows = 32;
constexpr unsigned q8_0_pair_bytes = 2176;   // 64 GGUF blocks of 34 bytes
constexpr unsigned q8_0_tile_bytes = 1024;

// ---- layout ownership --------------------------------------------------------
struct q8_0_range {
    uintptr_t rel;  // ptr - ftt_hexagon_panel_base (position-independent across delayed HAP_mmap VAs)
    int64_t rows, k;
    bool panels;  // true: panel layout; false: pinned to GGUF rows
    int64_t bytes;
    int format;   // 0: Q8_0; else a K-quant panel layout (kquant_hvx.h)
    unsigned int tag;  // delayed-mmap region identity (0 for pinned buffers)
};
constexpr unsigned q8_0_max_ranges = 4096;
inline q8_0_range g_q8_0_ranges[q8_0_max_ranges];
inline unsigned g_q8_0_range_count = 0;
constexpr unsigned panel_hint_count = 1024;
inline uint16_t g_panel_hints[panel_hint_count];
inline unsigned panel_hint_slot(uintptr_t rel, unsigned tag) {
    return ((rel >> 7) ^ (rel >> 16) ^ (tag * 2654435761u >> 20)) % panel_hint_count;
}

// Matrices with a further rearrangement done once, by identity.
struct panel_set {
    struct entry {
        uintptr_t rel;
        unsigned int tag;
        bool valid;
    } entries[panel_hint_count];
    // The matrix's entry, or the free one it would take; null when the set is full.
    entry *find(const void *base, uintptr_t &rel, unsigned int &tag) {
        panel_identity(base, rel, tag);
        const unsigned home = panel_hint_slot(rel, tag);
        for (unsigned i = 0; i < panel_hint_count; ++i) {
            entry &e = entries[(home + i) % panel_hint_count];
            if (!e.valid || (e.rel == rel && e.tag == tag)) return &e;
        }
        return nullptr;
    }
    bool has(const void *base) {
        uintptr_t rel = 0;
        unsigned int tag = 0;
        const entry *e = find(base, rel, tag);
        return e && e->valid;
    }
    // False when it was there already. A full set cannot remember the rearrangement: stop rather than do it twice.
    bool add(const void *base) {
        uintptr_t rel = 0;
        unsigned int tag = 0;
        entry *e = find(base, rel, tag);
        if (!e) __builtin_trap();
        if (e->valid) return false;
        *e = {rel, tag, true};
        return true;
    }
};

inline int64_t q8_0_row_bytes(int64_t k) { return k / 32 * 34; }

// The registered range overlapping [base, base + bytes), or null.
inline q8_0_range *panel_find(const unsigned char *base, int64_t bytes) {
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    const uintptr_t end = rel + static_cast<uintptr_t>(bytes);
    const auto overlaps = [&](const q8_0_range &range) {
        return range.tag == tag && rel < range.rel + static_cast<uintptr_t>(range.bytes) && range.rel < end;
    };
    // Every product looks its weights up, and the ranges of a whole model fill hundreds of cache lines: start at the
    // range this address had last time (ranges never overlap each other, so any hit is the one).
    uint16_t &hint = g_panel_hints[panel_hint_slot(rel, tag)];
    const unsigned at = __atomic_load_n(&hint, __ATOMIC_RELAXED);
    if (at < g_q8_0_range_count && overlaps(g_q8_0_ranges[at])) return &g_q8_0_ranges[at];
    for (unsigned i = 0; i < g_q8_0_range_count; ++i) {
        if (!overlaps(g_q8_0_ranges[i])) continue;
        __atomic_store_n(&hint, static_cast<uint16_t>(i), __ATOMIC_RELAXED);
        return &g_q8_0_ranges[i];
    }
    return nullptr;
}

inline bool panel_register(const unsigned char *base, int64_t rows, int64_t k, int64_t bytes, int format, bool panels) {
    if (g_q8_0_range_count == q8_0_max_ranges) return false;
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    g_q8_0_ranges[g_q8_0_range_count++] = {rel, rows, k, panels, bytes, format, tag};
    return true;
}

// The registered range overlapping [base, base + rows * row_bytes), or null.
inline q8_0_range *q8_0_find(const unsigned char *base, int64_t rows, int64_t k) {
    return panel_find(base, rows * q8_0_row_bytes(k));
}

inline bool q8_0_register(const unsigned char *base, int64_t rows, int64_t k, bool panels) {
    return panel_register(base, rows, k, rows * q8_0_row_bytes(k), 0, panels);
}

#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
// ---- op-library weights (ggml single ops; off unless the library build defines it) ----
// A ggml op's src0 belongs to the caller: it is never rewritten, it may hold new
// bytes at the same address on the next launch (test-backend-ops), and the same
// bytes may be launched again. So no matrix is laid out in place or remembered
// by address: prepare_q8_0/prepare_kq refuse everything but a staging copy,
// pins record nothing, and a product that wants panels copies the GGUF rows to
// a heap buffer, lays the copy out (the in-place code, on the copy), runs, and
// frees it and forgets its range before returning. Every launch reads src0 as
// GGUF bytes.
inline bool g_oplib_preparing = false;
inline void panel_forget(const unsigned char *base, int64_t bytes) {
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    const uintptr_t end = rel + static_cast<uintptr_t>(bytes);
    for (unsigned i = 0; i < g_q8_0_range_count;) {
        const q8_0_range &range = g_q8_0_ranges[i];
        if (range.tag == tag && rel < range.rel + static_cast<uintptr_t>(range.bytes) && range.rel < end)
            g_q8_0_ranges[i] = g_q8_0_ranges[--g_q8_0_range_count];
        else
            ++i;
    }
}
// The staged, laid-out copy of `bytes` GGUF bytes at `source` (prepare(copy) lays it out), or null.
template <class Prepare> inline unsigned char *oplib_stage(const unsigned char *source, int64_t bytes, Prepare prepare) {
    auto *copy = static_cast<unsigned char *>(memalign(128, static_cast<size_t>((bytes + 127) & ~int64_t(127))));
    if (!copy) return nullptr;
    panel_forget(copy, bytes);  // a range left by an earlier copy at this address
    memcpy(copy, source, static_cast<size_t>(bytes));
    g_oplib_preparing = true;
    const bool ok = prepare(copy);
    g_oplib_preparing = false;
    if (!ok) {
        panel_forget(copy, bytes);
        free(copy);
        return nullptr;
    }
    return copy;
}
inline void oplib_unstage(unsigned char *copy, int64_t bytes) {
    if (!copy) return;
    panel_forget(copy, bytes);
    free(copy);
}
#endif

// Keep a matrix in GGUF row layout (a reader without panel support). False
// when it is already in panel layout: the caller must then not read it.
inline bool pin_q8_0_gguf(const unsigned char *base, int64_t rows, int64_t k) {
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    (void)base, (void)rows, (void)k;
    return true;  // nothing is ever laid out in place
#endif
    q8_0_range *range = q8_0_find(base, rows, k);
    if (range) return !range->panels;
    return q8_0_register(base, rows, k, false);
}

struct q8_0_prepare_job {
    unsigned char *base;
    int64_t panels, k;
    int failed;
};

inline void q8_0_prepare_part(void *opaque, unsigned part, unsigned parts) {
    auto &job = *static_cast<q8_0_prepare_job *>(opaque);
    const int64_t row_bytes = q8_0_row_bytes(job.k), panel_bytes = row_bytes * q8_0_panel_rows;
    auto *scratch = static_cast<unsigned char *>(malloc(static_cast<size_t>(panel_bytes)));
    if (!scratch) {
        __atomic_store_n(&job.failed, 1, __ATOMIC_RELAXED);
        return;
    }
    const int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    for (int64_t panel = first; panel < last; ++panel) {
        unsigned char *target = job.base + panel * panel_bytes;
        memcpy(scratch, target, static_cast<size_t>(panel_bytes));
        for (int64_t pair = 0; pair < job.k / 64; ++pair) {
            unsigned char *tiles = target + pair * q8_0_pair_bytes;
            for (unsigned j = 0; j < 2; ++j) {
                const int64_t block = 2 * pair + j;
                for (unsigned c = 0; c < q8_0_panel_rows; ++c) {
                    const unsigned char *source = scratch + c * row_bytes + block * 34;
                    for (unsigned k = 0; k < 32; ++k)
                        tiles[j * q8_0_tile_bytes + (k / 2) * 64 + 2 * c + (k % 2)] = source[2 + k];
                    memcpy(tiles + 2 * q8_0_tile_bytes + (2 * c + j) * 2, source, 2);
                }
            }
        }
    }
    free(scratch);
}

// Rearrange a GGUF Q8_0 matrix into panel layout in place (once). False when
// the shape has no panel layout or the range is pinned or overlaps another.
inline bool prepare_q8_0(const unsigned char *base, int64_t rows, int64_t k) {
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    if (!g_oplib_preparing) return false;  // only a staging copy is laid out
#endif
    if (rows <= 0 || rows % q8_0_panel_rows || k <= 0 || k % 64) return false;
    if (q8_0_range *range = q8_0_find(base, rows, k)) {
        uintptr_t rel = 0;
        unsigned int tag = 0;
        panel_identity(base, rel, tag);
        return range->panels && !range->format && range->rel == rel && range->rows == rows && range->k == k;
    }
    q8_0_prepare_job job{const_cast<unsigned char *>(base), rows / q8_0_panel_rows, k, 0};
    parallel_parts(q8_0_prepare_part, &job);
    if (job.failed) __builtin_trap();  // partly rearranged: the matrix is unusable
    // UDMA reads past the data cache: write the rearranged bytes back.
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(base), static_cast<qurt_size_t>(rows * q8_0_row_bytes(k)),
                         QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    return q8_0_register(base, rows, k, true);
}

// One weight of a panel-layout matrix, decoded as decode<q8_0> decodes it.
inline float q8_0_panel_value(const unsigned char *base, int64_t k, int64_t row, int64_t feature) {
    const unsigned char *panel = base + (row / 32) * q8_0_row_bytes(k) * 32;
    const int64_t block = feature / 32, lane = feature % 32, column = row % 32;
    const unsigned char *tiles = panel + (block / 2) * q8_0_pair_bytes;
    const signed char q = static_cast<signed char>(
        tiles[(block % 2) * q8_0_tile_bytes + (lane / 2) * 64 + 2 * column + (lane % 2)]);
    _Float16 d;
    memcpy(&d, tiles + 2 * q8_0_tile_bytes + (2 * column + block % 2) * 2, 2);
    return static_cast<float>(d) * static_cast<float>(q);
}

// One row (or block subrange [b0, b1)) of a panel-layout matrix into out[b0*32..b1*32):
// 4-block ping-pong HVX decode (Q6_Wh_vunpack_Vb -> Q6_Ww_vunpack_Vh -> Q6_Vsf_equals_Vw) eliminates
// both scalar int8->float conversions and store-to-load forwarding stalls, with 1-pair-ahead L2 prefetch
// instead of 70 KB panel-wide thrashing. Bit-exact with q8_0_panel_value.
inline void q8_0_panel_row_range(const unsigned char *base, int64_t k, int64_t row, float *out,
                                 int64_t b0, int64_t b1) {
    const int64_t panel_bytes = q8_0_row_bytes(k) * q8_0_panel_rows, column = row % q8_0_panel_rows;
    const unsigned char *panel = base + (row / q8_0_panel_rows) * panel_bytes;
    const int64_t n_blocks = b1 - b0;
    if (n_blocks >= 4 && ((b0 | b1) & 3) == 0) {
        alignas(128) uint16_t raw[2][64];
        float sc[2][4];
        auto gather4 = [&](int64_t blk, int slot) __attribute__((always_inline)) {
            if (blk + 4 < b1) {
                const unsigned char *nxt = panel + ((blk + 4) / 2) * q8_0_pair_bytes;
                constexpr uint64_t pb = uint64_t(q8_0_pair_bytes) * 2u;
                Q6_l2fetch_AP(const_cast<unsigned char *>(nxt), (pb << 32) | (pb << 16) | 1u);
            }
            for (int sb = 0; sb < 4; ++sb) {
                const int64_t b = blk + sb;
                const unsigned char *tiles = panel + (b >> 1) * q8_0_pair_bytes;
                const unsigned char *q = tiles + (b & 1) * q8_0_tile_bytes + 2 * column;
                _Float16 d;
                memcpy(&d, tiles + 2 * q8_0_tile_bytes + (2 * column + (b & 1)) * 2, 2);
                sc[slot][sb] = static_cast<float>(d);
                uint16_t *dst = raw[slot] + sb * 16;
                for (int p = 0; p < 16; ++p)
                    memcpy(dst + p, q + p * 64, 2);
            }
        };
        auto emit4 = [&](int64_t blk, int slot) __attribute__((always_inline)) {
            const HVX_Vector v8 = *reinterpret_cast<const HVX_Vector *>(raw[slot]);
            const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(v8);
            const HVX_VectorPair w32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(w16));
            const HVX_VectorPair w32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(w16));
            float *o = out + blk * 32;
            *reinterpret_cast<HVX_UVector *>(o +  0) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_01)), hvx_f32(sc[slot][0]));
            *reinterpret_cast<HVX_UVector *>(o + 32) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_01)), hvx_f32(sc[slot][1]));
            *reinterpret_cast<HVX_UVector *>(o + 64) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_23)), hvx_f32(sc[slot][2]));
            *reinterpret_cast<HVX_UVector *>(o + 96) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_23)), hvx_f32(sc[slot][3]));
        };
        gather4(b0, 0);
        int cur = 0;
        for (int64_t blk = b0; blk + 4 < b1; blk += 4, cur ^= 1) {
            gather4(blk + 4, cur ^ 1);
            emit4(blk, cur);
        }
        emit4(b1 - 4, cur);
        return;
    }
    for (int64_t block = b0; block < b1; ++block) {
        const unsigned char *tiles = panel + (block / 2) * q8_0_pair_bytes;
        const unsigned char *q = tiles + (block % 2) * q8_0_tile_bytes + 2 * column;
        _Float16 d;
        memcpy(&d, tiles + 2 * q8_0_tile_bytes + (2 * column + block % 2) * 2, 2);
        const float scale = static_cast<float>(d);
        float *o = out + block * 32;
        for (int p = 0; p < 16; ++p) {
            const unsigned char *qp = q + p * 64;
            o[2 * p]     = scale * static_cast<float>(static_cast<signed char>(qp[0]));
            o[2 * p + 1] = scale * static_cast<float>(static_cast<signed char>(qp[1]));
        }
    }
}

inline void q8_0_panel_row(const unsigned char *base, int64_t k, int64_t row, float *out) {
    q8_0_panel_row_range(base, k, row, out, 0, k / 32);
}

inline void q8_0_panel_row_pool(const unsigned char *base, int64_t k, int64_t row, float *out) {
    if (k >= 1024 && (k % 128) == 0) {
        parallel_for(k / 128, [&](int64_t g0, int64_t g1) {
            q8_0_panel_row_range(base, k, row, out, g0 * 4, g1 * 4);
        });
        return;
    }
    q8_0_panel_row(base, k, row, out);
}

// ---- UDMA streaming into VTCM ----------------------------------------------
struct alignas(64) udma_descriptor {  // v73 2D UDMA descriptor (16-bit fields)
    void *next;
    uint32_t reserved0 : 24, desc_size : 2, dst_comp : 1, src_comp : 1, dst_bypass : 1, src_bypass : 1, order : 1,
        done : 1;
    const void *src;
    void *dst;
    uint32_t desc_type : 8, reserved1 : 24;
    uint32_t row_size : 16, nrows : 16;
    uint32_t src_stride : 16, dst_stride : 16;
    uint32_t src_offset : 16, dst_offset : 16;
};
static_assert(sizeof(udma_descriptor) == 64, "UDMA descriptor");
#ifndef FTT_HEXAGON_UDMA_IN_FLIGHT
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#define FTT_HEXAGON_UDMA_IN_FLIGHT 5
#else
#define FTT_HEXAGON_UDMA_IN_FLIGHT 3
#endif
#endif
#ifndef FTT_HEXAGON_CHUNK_PAIRS
#define FTT_HEXAGON_CHUNK_PAIRS 16
#endif
constexpr unsigned udma_in_flight = FTT_HEXAGON_UDMA_IN_FLIGHT;
constexpr unsigned udma_ring_size = udma_in_flight + 1 < 32 ? 32 : udma_in_flight + 1;  // shared across kernels on one HW thread
constexpr unsigned q8_0_chunk_pairs_max = FTT_HEXAGON_CHUNK_PAIRS;  // tile pairs per UDMA chunk at most
static_assert(q8_0_chunk_pairs_max * q8_0_pair_bytes <= 0xffff, "one UDMA row (16-bit row_size)");
constexpr unsigned q8_0_slot_bytes = udma_in_flight * q8_0_chunk_pairs_max * q8_0_pair_bytes;
constexpr unsigned q8_0_vtcm_bytes = (pool_parts * q8_0_slot_bytes + 65535) / 65536 * 65536;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
static_assert(q8_0_vtcm_bytes <= 4 * 1024 * 1024, "VTCM slots of one session");
#else
static_assert(q8_0_vtcm_bytes <= 2 * 1024 * 1024, "VTCM slots of one session");
#endif

struct alignas(128) udma_ring {
    udma_descriptor descriptors[udma_ring_size];
    udma_descriptor *tail;  // null: the ring starts at its last (zero) descriptor
    unsigned next;
};
inline udma_ring g_udma_rings[pool_parts];

inline udma_descriptor *udma_push(udma_ring &ring, const void *source, void *target, unsigned bytes) {
    unsigned nrows = 1, row_size = bytes;
    while (row_size > 0xffffu) {
        if (row_size & 1u) __builtin_trap();
        row_size >>= 1;
        nrows <<= 1;
    }
    if (nrows > 0xffffu) __builtin_trap();
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *descriptor = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;  // 2D transfer (nrows=1 when bytes <= 0xffff)
    descriptor->src_bypass = 1; // stream past L2
    descriptor->dst_bypass = 1;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = row_size;
    descriptor->nrows = nrows;
    descriptor->src_stride = row_size;
    descriptor->dst_stride = row_size;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor) : "memory");
    ring.tail = descriptor;
    return descriptor;
}

// n transfers of `bytes` consecutive bytes through descriptors of the caller's, which outlive the ring's reuse of its
// own, linked as one chain.
inline void udma_push_chain(udma_ring &ring, udma_descriptor *d, unsigned n, const unsigned char *source,
                            unsigned char *target, unsigned bytes) {
    if (bytes > 0xffffu) __builtin_trap();
    if (!n) return;
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    for (unsigned i = 0; i < n; ++i) {
        memset(&d[i], 0, sizeof(d[i]));
        d[i].next = i + 1 < n ? &d[i + 1] : nullptr;
        d[i].desc_size = 1;
        d[i].src_bypass = 1;
        d[i].dst_bypass = 1;
        d[i].src = source + i * bytes;
        d[i].dst = target + i * bytes;
        d[i].row_size = bytes;
        d[i].nrows = 1;
        d[i].src_stride = bytes;
        d[i].dst_stride = bytes;
    }
    __asm__ __volatile__(" release(%0):at" : : "r"(d) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d) : "memory");
    ring.tail = &d[n - 1];
}
// One transfer through a descriptor of the caller's: `rows` rows of `bytes` bytes, packed at the target.
__attribute__((always_inline)) inline void udma_push_at(udma_ring &ring, udma_descriptor *descriptor, const void *source, void *target, unsigned bytes,
                                                        unsigned rows = 1, unsigned source_stride = 0) {
    if (bytes > 0xffffu) __builtin_trap();
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;
    descriptor->src_bypass = 1;
    descriptor->dst_bypass = 1;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = bytes;
    descriptor->nrows = rows;
    descriptor->src_stride = rows > 1 ? source_stride : bytes;
    descriptor->dst_stride = bytes;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor) : "memory");
    ring.tail = descriptor;
}

// L2-coherent UDMA transfer (src_bypass=0, dst_bypass=0): safe for activations recently written by HVX/HMX.
inline udma_descriptor *udma_push_l2(udma_ring &ring, const void *source, void *target, unsigned bytes) {
    unsigned nrows = 1, row_size = bytes;
    while (row_size > 0xffffu) {
        if (row_size & 1u) __builtin_trap();
        row_size >>= 1;
        nrows <<= 1;
    }
    if (nrows > 0xffffu) __builtin_trap();
    if (!ring.tail) ring.tail = &ring.descriptors[udma_ring_size - 1];
    udma_descriptor *descriptor = &ring.descriptors[ring.next++ % udma_ring_size];
    memset(descriptor, 0, sizeof(*descriptor));
    descriptor->desc_size = 1;
    descriptor->src_bypass = 0;
    descriptor->dst_bypass = 0;
    descriptor->src = source;
    descriptor->dst = target;
    descriptor->row_size = row_size;
    descriptor->nrows = nrows;
    descriptor->src_stride = row_size;
    descriptor->dst_stride = row_size;
    __asm__ __volatile__(" release(%0):at" : : "r"(descriptor) : "memory");
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(descriptor) : "memory");
    ring.tail = descriptor;
    return descriptor;
}

inline void udma_wait(const udma_descriptor *descriptor) {
    while (!static_cast<const volatile udma_descriptor *>(descriptor)->done) {
        unsigned status;
        __asm__ __volatile__(" %0 = dmpoll" : "=r"(status) : : "memory");
        (void)status;
    }
}

// This session's VTCM for the matrix-vector slots (acquired on first use in a
// call, released at the end of the call by q8_0_vtcm_release so the other
// sessions of the DSP can lease the whole VTCM), or null when it cannot be
// had: the products then read DDR directly.
struct q8_0_vtcm_lease {
    unsigned context;
    int state;  // 0 not tried, 1 acquired, -1 unavailable
};
inline q8_0_vtcm_lease g_q8_0_vtcm;

// Release the lease when the library is unloaded (see hmx_q8_0.h).
__attribute__((destructor, used)) static void q8_0_vtcm_unload() {
    if (g_q8_0_vtcm.state > 0) HAP_compute_res_release(g_q8_0_vtcm.context);
    g_q8_0_vtcm.state = 0;
}

#define FTT_HEXAGON_Q8_0_VTCM_LEASE 1
// Scratch rows for the fallback paths of the multi-row projection templates:
// two slots (one call may need two buffers), shared by every call site and
// program of the library (one launch runs at a time), allocated when a
// fallback first runs and grown on demand. Traps when the heap cannot supply it.
inline float *row_scratch(unsigned slot, size_t floats) {
    static float *buffers[2];
    static size_t capacity[2];
    if (slot > 1) __builtin_trap();
    if (floats > capacity[slot]) {
        free(buffers[slot]);
        void *block = nullptr;
        if (posix_memalign(&block, 128, floats * sizeof(float))) __builtin_trap();
        buffers[slot] = static_cast<float *>(block);
        capacity[slot] = floats;
    }
    return buffers[slot];
}

// The matrix-vector lease only.
inline void q8_0_matvec_vtcm_release() {
    if (g_q8_0_vtcm.state > 0) HAP_compute_res_release(g_q8_0_vtcm.context);
    g_q8_0_vtcm.state = 0;
}

// A lease another kernel family keeps for the rest of the call (the HMX
// kernels' whole VTCM, hmx_q8_0.h), dropped with this one at the end of the
// call. On v79/v81 (8 MB VTCM), q8_0_vtcm() shares the bottom of that 8 MB
// lease directly instead of dropping and re-acquiring VTCM between kernels.
inline void (*g_vtcm_call_lease_drop)() = nullptr;
inline unsigned char *(*g_vtcm_call_lease_ptr)() = nullptr;
inline unsigned char *(*g_vtcm_call_lease_acquire)() = nullptr;

inline void q8_0_vtcm_release() {
    norm_i16_act_invalidate();
    q8_0_matvec_vtcm_release();
    if (g_vtcm_call_lease_drop) g_vtcm_call_lease_drop();
}

inline unsigned char *q8_0_vtcm() {
    if (g_vtcm_call_lease_ptr) {
        if (unsigned char *shared = g_vtcm_call_lease_ptr()) return shared;
    }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (g_q8_0_vtcm.state == 0 && g_vtcm_call_lease_acquire) {
        if (unsigned char *shared = g_vtcm_call_lease_acquire()) return shared;
    }
#endif
    static compute_res_attr_t attributes;
    unsigned &context = g_q8_0_vtcm.context;
    static unsigned char *vtcm;
    int &state = g_q8_0_vtcm.state;
    if (state == 0) {
        if (g_vtcm_call_lease_drop) g_vtcm_call_lease_drop();
        state = -1;
        HAP_compute_res_attr_init(&attributes);
        HAP_compute_res_attr_set_vtcm_param(&attributes, q8_0_vtcm_bytes, 1);
        context = HAP_compute_res_acquire(&attributes, 100000);
        if (context) {
            vtcm = static_cast<unsigned char *>(HAP_compute_res_attr_get_vtcm_ptr(&attributes));
            if (vtcm) state = 1;
        }
    }
    return state > 0 ? vtcm : nullptr;
}

// ---- matrix-vector product ---------------------------------------------------
template <bool Aligned = false>
__attribute__((always_inline)) inline HVX_Vector q8_0_vload(const void *p) {
    if constexpr (Aligned) return *reinterpret_cast<const HVX_Vector *>(p);
    else return *reinterpret_cast<const HVX_UVector *>(p);
}

__attribute__((always_inline)) inline int32_t f32_bits(float v) {
    int32_t b;
    memcpy(&b, &v, 4);
    return b;
}

template <bool Aligned = false>
__attribute__((always_inline)) inline HVX_Vector q8_0_tile_dot(const unsigned char *quants, const uint32_t *words) {
    HVX_Vector dot = Q6_V_vzero();
#pragma unroll
    for (unsigned g = 0; g < 8; ++g) {
        const HVX_VectorPair wide = Q6_Wh_vunpack_Vb(q8_0_vload<Aligned>(quants + g * 128));
        dot = Q6_Vw_vdmpyacc_VwVhRh_sat(dot, Q6_V_lo_W(wide), static_cast<int>(words[2 * g]));
        dot = Q6_Vw_vdmpyacc_VwVhRh_sat(dot, Q6_V_hi_W(wide), static_cast<int>(words[2 * g + 1]));
    }
    return dot;
}

struct q8_0_matvec_job {
    const unsigned char *base;
    int64_t panels, k;
    const uint32_t *words;  // int16 codes, two per word
    const float *scales;    // activation scale per 32-block
    float *out;
    unsigned char *vtcm;    // pool_parts slots of q8_0_slot_bytes, or null
    bool ahead = false;     // g_ahead holds this matrix's first chunks
    bool tail = false;      // start the transfers of g_next behind this matrix's
    int64_t steps = 1;      // activation rows sharing the pass: k codes, k / 32 scales, out_stride results apart
    int64_t out_stride = 0;
};
constexpr int64_t q8_0_steps_max = 4;

// acc += tile pair `pair` of a panel (the pair's 2176 bytes at `vectors`).
template <bool Aligned = false>
__attribute__((always_inline)) inline HVX_Vector q8_0_pair(const q8_0_matvec_job &job, const void *vectors,
                                                           int64_t pair, HVX_Vector acc) {
    const unsigned char *base = static_cast<const unsigned char *>(vectors);
    const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(q8_0_vload<Aligned>(base + 16 * 128));
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    const int64_t b0 = 2 * pair, b1 = b0 + 1;
    const HVX_Vector dot0 = q8_0_tile_dot<Aligned>(base, job.words + b0 * 16);
    const HVX_Vector dot1 = q8_0_tile_dot<Aligned>(base + 8 * 128, job.words + b1 * 16);
    const HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_lo_W(d), f32_bits(job.scales[b0])));
    const HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_V_hi_W(d), f32_bits(job.scales[b1])));
    const HVX_Vector t0 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot0), s0);
    const HVX_Vector t1 = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot1), s1);
    return Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t0, t1)));
#else
    for (unsigned j = 0; j < 2; ++j) {
        const int64_t block = 2 * pair + j;
        const HVX_Vector dot = q8_0_tile_dot<Aligned>(base + 8 * j * 128, job.words + block * 16);
        float s = job.scales[block];
        int32_t s_bits;
        memcpy(&s_bits, &s, 4);
        const HVX_Vector scale = Q6_Vsf_vmpy_VsfVsf(j ? Q6_V_hi_W(d) : Q6_V_lo_W(d), Q6_V_vsplat_R(s_bits));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), scale));
    }
    return acc;
#endif
}

// ---- weights ahead ------------------------------------------------------------
// The generated code names the matrix after the next product (weights_next). That product's parts start its first
// transfers behind their own last one (weights_tail), into a stash of the 8 MB VTCM lease above the streaming slots,
// and the matrix's product begins on them instead of on an idle DMA. Only the order of loads changes, never the
// arithmetic.
#ifndef FTT_HEXAGON_AHEAD_SLOT_CHUNKS
#define FTT_HEXAGON_AHEAD_SLOT_CHUNKS 8
#endif
constexpr unsigned ahead_chunks_max = 32;  // transfers of one part
constexpr unsigned ahead_slot_bytes = FTT_HEXAGON_AHEAD_SLOT_CHUNKS * q8_0_chunk_pairs_max * q8_0_pair_bytes;
struct weights_ahead_state {
    const unsigned char *base;  // the matrix whose first chunks are in the stash; null: none
    int64_t panels, k;
    unsigned char *stash;
    bool rows;  // FP32 rows (weights_next_rows): `panels` rows of `k` bytes
    unsigned count[pool_parts];
    // Two sets in turn: the ring's tail may be the last descriptor of one, and linking it to itself breaks the chain.
    unsigned bank;
    alignas(64) udma_descriptor descriptors[2][pool_parts][ahead_chunks_max];
};
inline weights_ahead_state g_ahead;

inline unsigned q8_0_chunk_pairs_of(int64_t pairs) {  // the largest chunk of whole tile pairs dividing a panel
    unsigned chunk_pairs = q8_0_chunk_pairs_max;
    while (pairs % chunk_pairs) --chunk_pairs;
    return chunk_pairs;
}

inline void weights_ahead_wait_part(void *, unsigned part, unsigned) {
    for (unsigned u = 0; u < g_ahead.count[part]; ++u) udma_wait(&g_ahead.descriptors[g_ahead.bank][part][u]);
    g_ahead.count[part] = 0;
}

// Forget the stash; its transfers must have landed before the memory or the descriptors are used again.
inline void weights_ahead_drop() {
    if (!g_ahead.base) return;
    parallel_parts(weights_ahead_wait_part, nullptr);
    g_ahead.base = nullptr;
}

struct weights_next_state {
    const unsigned char *base;
    int64_t panels, k;
    unsigned char *stash;
    bool rows;  // FP32 rows: `panels` rows of `k` bytes
    const unsigned char *second;  // rows: another matrix of the same shape, each part's share behind the first's
};
constexpr unsigned ahead_rows_chunk = 32768;
inline weights_next_state g_next;
inline void weights_tail(unsigned part, unsigned parts) {
    if (!g_next.base) return;
    const int64_t first = g_next.panels * part / parts, last = g_next.panels * (part + 1) / parts;
    if (g_next.rows) {
        unsigned n = unsigned((last - first) * g_next.k / ahead_rows_chunk);
        if (n > ahead_slot_bytes / ahead_rows_chunk) n = ahead_slot_bytes / ahead_rows_chunk;
        udma_descriptor *const d = g_ahead.descriptors[g_ahead.bank ^ 1][part];
        unsigned char *const to = g_next.stash + part * ahead_slot_bytes;
        udma_push_chain(g_udma_rings[part], d, n, g_next.base + first * g_next.k, to, ahead_rows_chunk);
        if (g_next.second) {
            udma_push_chain(g_udma_rings[part], d + n, n, g_next.second + first * g_next.k, to + n * ahead_rows_chunk, ahead_rows_chunk);
            n *= 2;
        }
        g_ahead.count[part] = n;
        return;
    }
    const unsigned chunk_pairs = q8_0_chunk_pairs_of(g_next.k / 64), chunk_bytes = chunk_pairs * q8_0_pair_bytes;
    const int64_t units = (last - first) * (g_next.k / 64) / chunk_pairs;
    unsigned n = ahead_slot_bytes / chunk_bytes;
    if (n > ahead_chunks_max) n = ahead_chunks_max;
    if (units < int64_t(n)) n = unsigned(units);
    udma_push_chain(g_udma_rings[part], g_ahead.descriptors[g_ahead.bank ^ 1][part], n, g_next.base + first * q8_0_row_bytes(g_next.k) * 32,
                    g_next.stash + part * ahead_slot_bytes, chunk_bytes);
    g_ahead.count[part] = n;
}
inline void weights_next_started() {  // after the join of the parts that ran weights_tail
    if (!g_next.base) return;
    g_ahead.base = g_next.base;
    g_ahead.panels = g_next.panels;
    g_ahead.k = g_next.k;
    g_ahead.stash = g_next.stash;
    g_ahead.rows = g_next.rows;
    g_ahead.bank ^= 1;
    g_next.base = nullptr;
}

// One part's panels streamed through its VTCM slots.
inline void q8_0_matvec_stream(const q8_0_matvec_job &job, unsigned part, int64_t first, int64_t last) {
    const int64_t pairs = job.k / 64, panel_bytes = q8_0_row_bytes(job.k) * 32;
    const unsigned chunk_pairs = q8_0_chunk_pairs_of(pairs);
    const unsigned chunk_bytes = chunk_pairs * q8_0_pair_bytes;
    const unsigned char *source = job.base + first * panel_bytes;
    int64_t units = (last - first) * pairs / chunk_pairs;
    unsigned char *slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[udma_in_flight] = {};
    const unsigned ahead = job.ahead ? g_ahead.count[part] : 0;  // the first chunks, already on their way
    units -= ahead;
    source += ahead * chunk_bytes;
    for (int64_t u = 0; u < udma_in_flight && u < units; ++u)
        pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
    bool tail = job.tail;
    HVX_Vector acc = Q6_V_vzero();
    int64_t panel = first, pair = 0;
    for (unsigned a = 0; a < ahead; ++a) {
        const unsigned char *buffer = g_ahead.stash + part * ahead_slot_bytes + a * chunk_bytes;
        udma_wait(&g_ahead.descriptors[g_ahead.bank][part][a]);
        for (unsigned p = 0; p < chunk_pairs; ++p, ++pair)
            acc = q8_0_pair<true>(job, buffer + p * q8_0_pair_bytes, pair, acc);
        if (pair == pairs) {
            *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
            acc = Q6_V_vzero();
            ++panel;
            pair = 0;
        }
    }
    for (int64_t u = 0; u < units; ++u) {
        unsigned char *buffer = slots + (u % udma_in_flight) * chunk_bytes;
        udma_wait(pending[u % udma_in_flight]);
        for (unsigned p = 0; p < chunk_pairs; ++p, ++pair)
            acc = q8_0_pair<true>(job, buffer + p * q8_0_pair_bytes, pair, acc);
        if (u + udma_in_flight < units)  // the chunk was consumed: refill its slot
            pending[u % udma_in_flight] = udma_push(ring, source + (u + udma_in_flight) * chunk_bytes, buffer, chunk_bytes);
        if (pair == pairs) {
            *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
            // Between two panels only: a call with `acc` live spills it without its qfloat bits.
            if (tail && u + udma_in_flight + 1 >= units) {
                weights_tail(part, pool_parts);
                tail = false;
            }
            acc = Q6_V_vzero();
            ++panel;
            pair = 0;
        }
    }
    if (tail) weights_tail(part, pool_parts);  // the whole share was in the stash
}

__attribute__((noinline)) inline HVX_Vector q8_0_chunk(const q8_0_matvec_job &job, const unsigned char *buffer,
                                                       unsigned chunk_pairs, int64_t pair, HVX_Vector acc) {
    for (unsigned p = 0; p < chunk_pairs; ++p) acc = q8_0_pair<true>(job, buffer + p * q8_0_pair_bytes, pair + p, acc);
    return acc;
}
// q8_0_matvec_stream for a few rows: one pass over the weights, each row's sums those of its own product.
inline void q8_0_matvec_stream_steps(const q8_0_matvec_job &job, unsigned part, int64_t first, int64_t last) {
    const int64_t pairs = job.k / 64, panel_bytes = q8_0_row_bytes(job.k) * 32;
    const unsigned chunk_pairs = q8_0_chunk_pairs_of(pairs), chunk_bytes = chunk_pairs * q8_0_pair_bytes;
    const unsigned char *source = job.base + first * panel_bytes;
    unsigned char *slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[udma_in_flight] = {};
    const int64_t ahead = job.ahead ? g_ahead.count[part] : 0, units = (last - first) * pairs / chunk_pairs - ahead;
    source += ahead * chunk_bytes;
    for (int64_t u = 0; u < udma_in_flight && u < units; ++u)
        pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
    bool tail = job.tail;
    q8_0_matvec_job row[q8_0_steps_max];
    HVX_Vector acc[q8_0_steps_max];
    for (int64_t t = 0; t < job.steps; ++t) {
        row[t] = job;
        row[t].words += t * job.k / 2;
        row[t].scales += t * job.k / 32;
        row[t].out += t * job.out_stride;
        acc[t] = Q6_V_vzero();
    }
    int64_t panel = first, pair = 0;
    for (int64_t u = -ahead; u < units; ++u) {
        const unsigned char *buffer;
        if (u < 0) {
            buffer = g_ahead.stash + part * ahead_slot_bytes + (u + ahead) * chunk_bytes;
            udma_wait(&g_ahead.descriptors[g_ahead.bank][part][u + ahead]);
        } else {
            buffer = slots + (u % udma_in_flight) * chunk_bytes;
            udma_wait(pending[u % udma_in_flight]);
        }
        for (int64_t t = 0; t < job.steps; ++t) acc[t] = q8_0_chunk(row[t], buffer, chunk_pairs, pair, acc[t]);
        pair += chunk_pairs;
        if (u >= 0 && u + udma_in_flight < units)
            pending[u % udma_in_flight] = udma_push(ring, source + (u + udma_in_flight) * chunk_bytes, slots + (u % udma_in_flight) * chunk_bytes, chunk_bytes);
        if (tail && u >= -1 && u + udma_in_flight + 1 >= units) {  // the stash is read: the next loads may fill it
            weights_tail(part, pool_parts);
            tail = false;
        }
        if (pair == pairs) {
            for (int64_t t = 0; t < job.steps; ++t) {
                *reinterpret_cast<HVX_UVector *>(row[t].out + panel * 32) = acc[t];
                acc[t] = Q6_V_vzero();
            }
            ++panel;
            pair = 0;
        }
    }
    if (tail) weights_tail(part, pool_parts);
}

inline void q8_0_matvec_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const q8_0_matvec_job *>(opaque);
    const int64_t panel_bytes = q8_0_row_bytes(job.k) * 32, pairs = job.k / 64;
    const int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    if (job.vtcm) {
        if (first < last && job.steps > 1) q8_0_matvec_stream_steps(job, part, first, last);
        else if (first < last) q8_0_matvec_stream(job, part, first, last);
        else if (job.tail) weights_tail(part, parts);
        return;
    }
    const uint64_t fetch = (uint64_t(q8_0_pair_bytes) << 32) | (uint64_t(q8_0_pair_bytes) << 16) | uint64_t(pairs);
    if (first < last) Q6_l2fetch_AP(const_cast<unsigned char *>(job.base + first * panel_bytes), fetch);
    for (int64_t panel = first; panel < last; ++panel) {
        const unsigned char *tiles = job.base + panel * panel_bytes;
        if (panel + 1 < last) Q6_l2fetch_AP(const_cast<unsigned char *>(tiles + panel_bytes), fetch);
        HVX_Vector acc = Q6_V_vzero();
        for (int64_t pair = 0; pair < pairs; ++pair)
            acc = q8_0_pair(job, reinterpret_cast<const HVX_UVector *>(tiles + pair * q8_0_pair_bytes), pair, acc);
        *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
    }
}

// The int16_block32 rounding of one activation row (the reference's rule).
// FP32 rows on HVX, two blocks per step, with the scalar rule's exact result:
// amax as the integer maximum of |x| bit patterns (non-negative floats order
// as integers), s = amax / 32767 and 1 / s on the scalar unit, x * (1 / s) in
// IEEE FP32 and round-half-even by adding 1.5 * 2^23, whose bit pattern then
// holds 0x4b400000 + code (|code| <= 32767 < 2^22).
inline int32_t hvx_lane0_bits(HVX_Vector value) {
    return Q6_R_vextract_VR(value, 0);
}

// Columns [begin, end) (multiples of 64) of quantize_int16_block32_hvx: blocks are independent.
// When `sums != nullptr`, computes bit-exact scale * sum(codes) in-register on HVX (zero scalar sum loop).
// When `bias16 != nullptr`, also writes 32 * sum(codes[0..15 / 16..31]) for zero-vsub unsigned Q6_K dot.
inline void quantize_int16_block32_hvx_range(const float *source, int16_t *codes, float *scales, int64_t begin,
                                             int64_t end, float *sums = nullptr, int32_t *bias16 = nullptr) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff), magic = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector high = Q6_V_vsplat_R(32767), low = Q6_V_vsplat_R(-32767);
    for (int64_t base = begin; base < end; base += 64) {
        HVX_Vector words[2];
        for (int j = 0; j < 2; ++j) {
            const HVX_Vector x = *reinterpret_cast<const HVX_UVector *>(source + base + 32 * j);
            HVX_Vector m = Q6_V_vand_VV(x, magnitude);
            for (int bytes = 64; bytes >= 4; bytes >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, bytes));
            const int32_t amax_bits = hvx_lane0_bits(m);
            float amax;
            memcpy(&amax, &amax_bits, 4);
            const float scale = amax * (1.0f / 32767.0f);
            const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            const int64_t blk = (base + 32 * j) / 32;
            scales[blk] = scale;
            int32_t inverse_bits;
            memcpy(&inverse_bits, &inverse, 4);
            const HVX_Vector rounded = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x, Q6_V_vsplat_R(inverse_bits)), magic);
            HVX_Vector code = Q6_Vw_vsub_VwVw(rounded, magic);
            words[j] = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(code, high), low);
            if (sums || bias16) {
                HVX_Vector s = words[j];
                for (int bytes = 32; bytes >= 4; bytes >>= 1) s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, bytes));
                const int32_t s_lo16 = Q6_R_vextract_VR(s, 0);
                const int32_t s_hi16 = Q6_R_vextract_VR(s, 64);
                if (sums) sums[blk] = scale * static_cast<float>(s_lo16 + s_hi16);
                if (bias16) {
                    bias16[2 * blk + 0] = 32 * s_lo16;
                    bias16[2 * blk + 1] = 32 * s_hi16;
                }
            }
        }
        // Even halfwords (the low halves of the words): block 0 then block 1.
        *reinterpret_cast<HVX_UVector *>(codes + base) = Q6_Vh_vpacke_VwVw(words[1], words[0]);
    }
}

template <int64_t K>
inline void quantize_int16_block32_hvx(const float *source, int16_t *codes, float *scales, float *sums = nullptr) {
    static_assert(K % 64 == 0, "two blocks per step");
    quantize_int16_block32_hvx_range(source, codes, scales, 0, K, sums);
}

template <int64_t K, class T>
inline void quantize_int16_block32(const T *source, int16_t *codes, float *scales) {
    if constexpr (std::is_same_v<std::remove_cv_t<T>, float> && K % 64 == 0) {
        quantize_int16_block32_hvx<K>(source, codes, scales);
        return;
    }
    for (int64_t base = 0; base < K; base += 32) {
        float amax = 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            const float magnitude = __builtin_fabsf(::ftt::to_float(source[base + lane]));
            amax = magnitude > amax ? magnitude : amax;
        }
        const float scale = amax / 32767.0f;
        const float inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
        for (int lane = 0; lane < 32; ++lane) {
            float code = __builtin_rintf(::ftt::to_float(source[base + lane]) * inverse);
            code = code > 32767.0f ? 32767.0f : (code < -32767.0f ? -32767.0f : code);
            codes[base + lane] = static_cast<int16_t>(code);
        }
        scales[base / 32] = scale;
    }
}

// quantize_int16_block32 of a decode activation on the pool (blocks split across 8 threads to parallelize
// per-block scalar reciprocal) with bit-exact in-register HVX sums (eliminates scalar sum loop).
template <int64_t K, class T>
inline void quantize_int16_block32_pool(const T *source, int16_t *codes, float *scales, float *sums,
                                        int32_t *bias16 = nullptr) {
    if constexpr (std::is_same_v<std::remove_cv_t<T>, float> && K % 64 == 0 && K >= 1024) {
        const float *x = source;
        parallel_for(K / 64, [&](int64_t begin, int64_t end) {
            quantize_int16_block32_hvx_range(x, codes, scales, 64 * begin, 64 * end, sums, bias16);
        });
        return;
    }
    if constexpr (std::is_same_v<std::remove_cv_t<T>, float> && K % 64 == 0) {
        quantize_int16_block32_hvx_range(source, codes, scales, 0, K, sums, bias16);
        return;
    }
    quantize_int16_block32<K>(source, codes, scales);
    if (sums || bias16) {
        for (int64_t b = 0; b < K / 32; ++b) {
            int32_t s0 = 0, s1 = 0;
            for (int i = 0; i < 16; ++i) s0 += codes[b * 32 + i];
            for (int i = 16; i < 32; ++i) s1 += codes[b * 32 + i];
            if (sums) sums[b] = scales[b] * static_cast<float>(s0 + s1);
            if (bias16) {
                bias16[2 * b + 0] = 32 * s0;
                bias16[2 * b + 1] = 32 * s1;
            }
        }
    }
}


// out[n] = row n . source for the rows of one kernel call, on HVX, when its
// rows are a dense prefix [0, rows) of the call's capacity, laid out as one
// contiguous GGUF Q8_0 matrix that can take (or has) the panel layout.
// Returns false without writing anything otherwise: the caller then runs its
// scalar path.
#define FTT_ROWS_MARK(phase) do { } while (0)
#define FTT_ROWS_TICK(var) do { } while (0)
#define FTT_ROWS_ADD(phase, since) do { } while (0)

// The panel-layout matrix behind a call's rows, or null: rows must be a
// dense prefix [0, rows) of the capacity, rows % 32 == 0, laid out as one
// contiguous GGUF Q8_0 matrix that can take (or has) the panel layout.
inline bool q8_0_can_prepare(const unsigned char *base, int64_t rows, int64_t k) {
    if (rows <= 0 || rows % q8_0_panel_rows || k <= 0 || k % 64) return false;
    const q8_0_range *range = q8_0_find(base, rows, k);
    if (!range) return true;
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    return range->panels && !range->format && range->rel == rel && range->rows == rows && range->k == k;
}

// The row structure (active prefix, row stride) is a function of compile-time
// expressions only, so each call site (its lambda types) checks it once; per
// call only the matrix base and its layout ownership are looked up.
template <int64_t K, class RowAt, class Active>
inline const unsigned char *q8_0_plan(RowAt row_at, Active active, int64_t capacity, int64_t &rows) {
    if (K % 64) return nullptr;
    static int64_t planned_rows;  // 0 unchecked, -1 no panel rows, else the dense row count
    if (planned_rows == 0) {
        int64_t count = 0;
        while (count < capacity && active(count)) ++count;
        bool dense = count > 0 && count % q8_0_panel_rows == 0;
        for (int64_t n = count; dense && n < capacity; ++n) dense = !active(n);
        const unsigned char *first = row_at(0);
        for (int64_t n = 1; dense && n < count; ++n) dense = row_at(n) == first + n * q8_0_row_bytes(K);
        planned_rows = dense ? count : -1;
    }
    if (planned_rows < 0) return nullptr;
    rows = planned_rows;
    const unsigned char *base = row_at(0);
    return q8_0_can_prepare(base, rows, K) ? base : nullptr;
}

// True when a call writes result[n] for exactly the rows [0, rows) of its
// plan, densely and as FP32: the HVX product can then be written in place.
template <class Res, class Destination>
inline bool q8_0_direct_output(Destination destination, int64_t rows, int64_t capacity) {
    if constexpr (!std::is_same_v<std::remove_cv_t<Res>, float>) {
        return false;
    } else {
        static int state;  // 0 unchecked, 1 direct, -1 not
        if (!state) {
            bool direct = rows == capacity;
            for (int64_t n = 0; direct && n < rows; ++n) direct = destination(n) == n;
            state = direct ? 1 : -1;
        }
        return state > 0;
    }
}

template <int64_t K, class T>
inline void q8_0_activation(const T *source, const uint32_t *&words, const float *&scales_out) {
    if constexpr (std::is_same_v<std::remove_cv_t<T>, float> && K <= 8192 && (K % 64) == 0) {
        if (g_norm_i16_act.source == source && g_norm_i16_act.k == K) {
            if (!g_norm_i16_act.ready) {
                quantize_int16_block32_pool<K>(source, g_norm_i16_act.codes, g_norm_i16_act.scales,
                                               g_norm_i16_act.sums, g_norm_i16_act.bias16);
                g_norm_i16_act.ready = true;
            }
            words = reinterpret_cast<const uint32_t *>(g_norm_i16_act.codes);
            scales_out = g_norm_i16_act.scales;
            return;
        }
    }
    alignas(128) static int16_t codes[K];
    alignas(128) static float scales[K / 32];
    quantize_int16_block32_pool<K>(source, codes, scales, nullptr);
    words = reinterpret_cast<const uint32_t *>(codes);
    scales_out = scales;
}

// Fast HVX path for small-N Q8_0 GEMV (1 <= rows < 32, K % 128 == 0, e.g. Qwen4 hc_*_inject 4x8192):
// avoids scalar int16_block32_activation<8192> and scalar GGUF Q8_0 dot without repacking.
template <int64_t K, class T, class RowAt, class Active>
inline bool q8_0_rows_small(const T *source, RowAt row_at, Active active, int64_t capacity, float *out) {
    if constexpr (!std::is_same_v<std::remove_cv_t<T>, float> || (K % 128) != 0) {
        return false;
    } else {
        if (capacity <= 0 || capacity >= q8_0_panel_rows) return false;
        static int64_t small_rows;
        if (small_rows == 0) {
            int64_t count = 0;
            while (count < capacity && active(count)) ++count;
            bool ok = count > 0 && count < q8_0_panel_rows;
            for (int64_t n = count; ok && n < capacity; ++n) ok = !active(n);
            const unsigned char *first = row_at(0);
            for (int64_t n = 1; ok && n < count; ++n) ok = row_at(n) == first + n * q8_0_row_bytes(K);
            small_rows = ok ? count : -1;
        }
        if (small_rows < 0) return false;
        const unsigned char *base = row_at(0);
        if (!pin_q8_0_gguf(base, small_rows, K)) return false;
        const int64_t row_bytes = q8_0_row_bytes(K);
        const int64_t n_blocks = K / 32;
        if (small_rows <= 4 && n_blocks >= 64) {
            // Fast K-split 8-thread direct FP32 dot: skips q8_0_activation quantize and inner vror reductions.
            constexpr int64_t n_chunks = 8;
            alignas(128) float partials[n_chunks][4] = {};
            const int64_t b_per_chunk = (n_blocks + n_chunks - 1) / n_chunks;
            const int64_t b_step = (b_per_chunk + 3) & ~int64_t(3);
            parallel_for(n_chunks, [&](int64_t c0, int64_t c1) {
                const HVX_VectorPred p32 = Q6_Q_vsetq_R(32);
                const HVX_VectorPred p64 = Q6_Q_vsetq_R(64);
                const HVX_VectorPred p96 = Q6_Q_vsetq_R(96);
                for (int64_t c = c0; c < c1; ++c) {
                    const int64_t b_start = c * b_step;
                    const int64_t b_end = (b_start + b_step < n_blocks) ? (b_start + b_step) : n_blocks;
                    if (b_start >= b_end) continue;
                    const uint64_t x_bytes = uint64_t((b_end - b_start) * 128);
                    Q6_l2fetch_AP(const_cast<float *>(source + b_start * 32), (x_bytes << 32) | (x_bytes << 16) | 1u);
                    const uint64_t w_bytes = uint64_t((b_end - b_start) * 34);
                    for (int64_t r = 0; r < small_rows; ++r)
                        Q6_l2fetch_AP(const_cast<unsigned char *>(base + r * row_bytes + b_start * 34),
                                      (w_bytes << 32) | (w_bytes << 16) | 1u);
                    HVX_Vector acc[4] = {Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                    for (int64_t b = b_start; b < b_end; b += 4) {
                        const HVX_Vector x0 = *reinterpret_cast<const HVX_UVector *>(source + (b + 0) * 32);
                        const HVX_Vector x1 = *reinterpret_cast<const HVX_UVector *>(source + (b + 1) * 32);
                        const HVX_Vector x2 = *reinterpret_cast<const HVX_UVector *>(source + (b + 2) * 32);
                        const HVX_Vector x3 = *reinterpret_cast<const HVX_UVector *>(source + (b + 3) * 32);
                        for (int64_t r = 0; r < small_rows; ++r) {
                            const unsigned char *const p0 = base + r * row_bytes + b * 34;
                            // Pure-HVX 4-block Q8_0 extract from p0[0..135] (zero scalar-to-HVX stack stalls):
                            // v0=p0[0..127], v1=p0[8..135]; q0=v0[2..33], q1=v0[36..67], q2=v0[70..101], q3=v1[96..127].
                            const HVX_Vector v0 = *reinterpret_cast<const HVX_UVector *>(p0);
                            const HVX_Vector v1 = *reinterpret_cast<const HVX_UVector *>(p0 + 8);
                            const HVX_Vector q01 = Q6_V_vmux_QVV(p32, Q6_V_vror_VR(v0, 2), Q6_V_vror_VR(v0, 4));
                            const HVX_Vector q23 = Q6_V_vmux_QVV(p96, Q6_V_vror_VR(v0, 6), v1);
                            const HVX_Vector qall = Q6_V_vmux_QVV(p64, q01, q23);
                            _Float16 h0, h1, h2, h3;
                            memcpy(&h0, p0 +   0, 2);
                            memcpy(&h1, p0 +  34, 2);
                            memcpy(&h2, p0 +  68, 2);
                            memcpy(&h3, p0 + 102, 2);
                            const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(qall);
                            const HVX_VectorPair w32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(w16));
                            const HVX_VectorPair w32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(w16));
                            const HVX_Vector w0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_01)), hvx_f32(static_cast<float>(h0)));
                            const HVX_Vector w1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_01)), hvx_f32(static_cast<float>(h1)));
                            const HVX_Vector w2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_23)), hvx_f32(static_cast<float>(h2)));
                            const HVX_Vector w3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_23)), hvx_f32(static_cast<float>(h3)));
                            // acc[r] lives in memory, so it is FP32 (see hvx_add_square).
                            HVX_Vector sum = Q6_Vqf32_vmpy_VsfVsf(x0, w0);
                            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(x1, w1));
                            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(x2, w2));
                            sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vmpy_VsfVsf(x3, w3));
                            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_equals_Vqf32(sum));
                        }
                    }
                    for (int64_t r = 0; r < small_rows; ++r) {
                        HVX_Vector v = acc[r];
                        v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
                        v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 32));
                        v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 16));
                        v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 8));
                        v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, 4));
                        const int32_t bits = Q6_R_vextract_VR(v, 0);
                        float val;
                        memcpy(&val, &bits, 4);
                        partials[c][r] = val;
                    }
                }
            });
            for (int64_t r = 0; r < small_rows; ++r) {
                float s = 0.0f;
                for (int64_t c = 0; c < n_chunks; ++c) s += partials[c][r];
                out[r] = s;
            }
            return true;
        }
        const uint32_t *words;
        const float *scales;
        q8_0_activation<K>(source, words, scales);
        const int16_t *const act_i16 = reinterpret_cast<const int16_t *>(words);
        auto dot_range = [&](const unsigned char *row, int64_t b0, int64_t b1) -> float {
            alignas(128) unsigned char qbuf[128];
            float acc = 0.0f;
            for (int64_t b = b0; b < b1; b += 4) {
                float d0, d1, d2, d3;
                _Float16 h0, h1, h2, h3;
                const unsigned char *p0 = row + (b + 0) * 34;
                const unsigned char *p1 = row + (b + 1) * 34;
                const unsigned char *p2 = row + (b + 2) * 34;
                const unsigned char *p3 = row + (b + 3) * 34;
                memcpy(&h0, p0, 2); memcpy(qbuf +  0, p0 + 2, 32);
                memcpy(&h1, p1, 2); memcpy(qbuf + 32, p1 + 2, 32);
                memcpy(&h2, p2, 2); memcpy(qbuf + 64, p2 + 2, 32);
                memcpy(&h3, p3, 2); memcpy(qbuf + 96, p3 + 2, 32);
                d0 = static_cast<float>(h0) * scales[b + 0];
                d1 = static_cast<float>(h1) * scales[b + 1];
                d2 = static_cast<float>(h2) * scales[b + 2];
                d3 = static_cast<float>(h3) * scales[b + 3];
                const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(*reinterpret_cast<const HVX_Vector *>(qbuf));
                const HVX_Vector a01 = *reinterpret_cast<const HVX_UVector *>(act_i16 + b * 32);
                const HVX_Vector a23 = *reinterpret_cast<const HVX_UVector *>(act_i16 + (b + 2) * 32);
                HVX_Vector m01 = Q6_Vw_vdmpy_VhVh_sat(Q6_V_lo_W(w16), a01);
                HVX_Vector m23 = Q6_Vw_vdmpy_VhVh_sat(Q6_V_hi_W(w16), a23);
                // Reduce each 16-word half (64 bytes) independently -> lane 0 = block 0/2, lane 16 = block 1/3.
                for (int rot = 32; rot >= 4; rot >>= 1) {
                    m01 = Q6_Vw_vadd_VwVw(m01, Q6_V_vror_VR(m01, rot));
                    m23 = Q6_Vw_vadd_VwVw(m23, Q6_V_vror_VR(m23, rot));
                }
                const int32_t s0 = Q6_R_vextract_VR(m01, 0);
                const int32_t s1 = Q6_R_vextract_VR(m01, 64);
                const int32_t s2 = Q6_R_vextract_VR(m23, 0);
                const int32_t s3 = Q6_R_vextract_VR(m23, 64);
                acc += (static_cast<float>(s0) * d0 + static_cast<float>(s1) * d1)
                     + (static_cast<float>(s2) * d2 + static_cast<float>(s3) * d3);
            }
            return acc;
        };
        parallel_for(small_rows, [&](int64_t r0, int64_t r1) {
            for (int64_t r = r0; r < r1; ++r)
                out[r] = dot_range(base + r * row_bytes, 0, n_blocks);
        });
        return true;
    }
}

// out[n] = row n . source for the rows of one kernel call, on HVX, when
// q8_0_plan accepts them. Returns false without writing anything otherwise:
// the caller then runs its scalar path.
template <int64_t K, class T, class RowAt, class Active>
inline bool q8_0_rows(const T *source, RowAt row_at, Active active, int64_t capacity, float *out) {
    int64_t rows;
    const unsigned char *base = q8_0_plan<K>(row_at, active, capacity, rows);
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    if (!base) return false;
    const int64_t staged_bytes = rows * q8_0_row_bytes(K);
    unsigned char *staged = oplib_stage(base, staged_bytes, [&](const unsigned char *c) { return prepare_q8_0(c, rows, K); });
    if (!staged) return false;
    base = staged;
#else
    if (!base || !prepare_q8_0(base, rows, K)) return q8_0_rows_small<K>(source, row_at, active, capacity, out);
#endif
    FTT_ROWS_MARK(0);
    const uint32_t *words;
    const float *scales;
    q8_0_activation<K>(source, words, scales);
    FTT_ROWS_MARK(1);
    q8_0_matvec_job job{base, rows / q8_0_panel_rows, K, words, scales, out, q8_0_vtcm()};
    if (g_ahead.base) {
        job.ahead = job.vtcm && !g_ahead.rows && g_ahead.base == base && g_ahead.panels == job.panels && g_ahead.k == K;
        if (!job.ahead) weights_ahead_drop();
    }
    if (g_next.base == base || !job.vtcm) g_next.base = nullptr;
    job.tail = g_next.base != nullptr;
    parallel_parts(q8_0_matvec_part, &job);
    if (job.ahead) g_ahead.base = nullptr;
    weights_next_started();
    FTT_ROWS_MARK(2);
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    oplib_unstage(staged, staged_bytes);
#endif
    return true;
}

// The product after the next one (q8_0_rows<K> or hc_decode) multiplies the `rows` x K matrix at `weight`.
template <int64_t K>
inline void weights_next(const unsigned char *weight, int64_t rows) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && !defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    static_assert(K % 64 == 0, "whole tile pairs");
    g_next.base = nullptr;
    if (rows < q8_0_panel_rows || rows % q8_0_panel_rows || !prepare_q8_0(weight, rows, K)) return;
    unsigned char *const vtcm = q8_0_vtcm();
    if (!vtcm || !g_vtcm_call_lease_ptr || g_vtcm_call_lease_ptr() != vtcm) return;
    g_next = {weight, rows / q8_0_panel_rows, K, vtcm + q8_0_vtcm_bytes, false, nullptr};
#else
    (void)weight;
    (void)rows;
#endif
}

// The same for FP32 rows (the experts' router).
inline void weights_next_rows(const float *weight, int64_t rows, int64_t width, const float *second = nullptr) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && !defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    g_next.base = nullptr;
    unsigned char *const vtcm = q8_0_vtcm();
    if (!vtcm || !g_vtcm_call_lease_ptr || g_vtcm_call_lease_ptr() != vtcm) return;
    g_next = {reinterpret_cast<const unsigned char *>(weight), rows, width * 4, vtcm + q8_0_vtcm_bytes, true, reinterpret_cast<const unsigned char *>(second)};
#else
    (void)weight;
    (void)rows;
    (void)width;
    (void)second;
#endif
}

struct q8_0_matvec_pair_job {
    q8_0_matvec_job first, second;
};

inline void q8_0_matvec_pair_part(void *opaque, unsigned part, unsigned parts) {
    auto &job = *static_cast<q8_0_matvec_pair_job *>(opaque);
    q8_0_matvec_part(&job.first, part, parts);
    q8_0_matvec_part(&job.second, part, parts);
}

// Single-panel pair K-split across all pool_parts (e.g. GDN 32-row in_proj_a/b on 8 threads instead of 1 thread).
struct q8_0_matvec_pair_ksplit_job {
    q8_0_matvec_job first, second;
    alignas(128) float partial[pool_parts][32];
};

inline void q8_0_matvec_pair_ksplit_part(void *opaque, unsigned part, unsigned parts) {
    auto &job = *static_cast<q8_0_matvec_pair_ksplit_job *>(opaque);
    const unsigned half = parts / 2;
    const bool is_second = (part >= half);
    const q8_0_matvec_job &mj = is_second ? job.second : job.first;
    const unsigned sub = is_second ? (part - half) : part;
    const unsigned sub_n = is_second ? (parts - half) : half;
    const int64_t pairs = mj.k / 64;
    const int64_t p0 = pairs * sub / sub_n, p1 = pairs * (sub + 1) / sub_n;
    HVX_Vector acc = Q6_V_vzero();
    if (p0 < p1) {
        if (mj.vtcm) {
            unsigned char *slot = mj.vtcm + part * q8_0_slot_bytes;
            udma_ring &ring = g_udma_rings[part];
            int64_t cur = p0;
            while (cur < p1) {
                int64_t cnt = p1 - cur;
                if (cnt > q8_0_chunk_pairs_max) cnt = q8_0_chunk_pairs_max;
                udma_descriptor *d = udma_push(ring, mj.base + cur * q8_0_pair_bytes, slot, unsigned(cnt * q8_0_pair_bytes));
                udma_wait(d);
                for (int64_t i = 0; i < cnt; ++i)
                    acc = q8_0_pair(mj, reinterpret_cast<const HVX_UVector *>(slot + i * q8_0_pair_bytes), cur + i, acc);
                cur += cnt;
            }
        } else {
            for (int64_t pair = p0; pair < p1; ++pair)
                acc = q8_0_pair(mj, reinterpret_cast<const HVX_UVector *>(mj.base + pair * q8_0_pair_bytes), pair, acc);
        }
    }
    *reinterpret_cast<HVX_Vector *>(job.partial[part]) = acc;
}

// Two equal-shape matrices against one activation (a GLU's gate and up), in
// one pool job with the activation rounded once. Both take the panel layout
// or neither does (false: nothing written, nothing rearranged).
template <int64_t K, class T, class RowAtA, class RowAtB, class Active>
inline bool q8_0_rows_pair(const T *source, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity, float *out_a,
                           float *out_b) {
    int64_t rows_a, rows_b;
    const unsigned char *a = q8_0_plan<K>(a_at, active, capacity, rows_a);
    const unsigned char *b = q8_0_plan<K>(b_at, active, capacity, rows_b);
    if (!a || !b || rows_a != rows_b || a == b) return false;
    if (!prepare_q8_0(a, rows_a, K) || !prepare_q8_0(b, rows_b, K)) __builtin_trap();  // planned as preparable
    FTT_ROWS_MARK(0);
    const uint32_t *words;
    const float *scales;
    q8_0_activation<K>(source, words, scales);
    FTT_ROWS_MARK(1);
    unsigned char *vtcm = q8_0_vtcm();
    const int64_t panels = rows_a / q8_0_panel_rows;
    if (panels == 1 && pool_parts >= 2 && (K / 64) >= int64_t(pool_parts / 2)) {
        q8_0_matvec_pair_ksplit_job kjob{{a, 1, K, words, scales, out_a, vtcm},
                                         {b, 1, K, words, scales, out_b, vtcm}, {}};
        parallel_parts(q8_0_matvec_pair_ksplit_part, &kjob);
        const unsigned half = pool_parts / 2;
        HVX_Vector acc_a = *reinterpret_cast<const HVX_Vector *>(kjob.partial[0]);
        for (unsigned i = 1; i < half; ++i)
            acc_a = Q6_Vsf_vadd_VsfVsf(acc_a, *reinterpret_cast<const HVX_Vector *>(kjob.partial[i]));
        HVX_Vector acc_b = *reinterpret_cast<const HVX_Vector *>(kjob.partial[half]);
        for (unsigned i = half + 1; i < pool_parts; ++i)
            acc_b = Q6_Vsf_vadd_VsfVsf(acc_b, *reinterpret_cast<const HVX_Vector *>(kjob.partial[i]));
        *reinterpret_cast<HVX_UVector *>(out_a) = acc_a;
        *reinterpret_cast<HVX_UVector *>(out_b) = acc_b;
    } else {
        q8_0_matvec_pair_job job{{a, panels, K, words, scales, out_a, vtcm},
                                 {b, panels, K, words, scales, out_b, vtcm}};
        if (g_ahead.base) {
            job.first.ahead = vtcm && !g_ahead.rows && g_ahead.base == a && g_ahead.panels == panels && g_ahead.k == K;
            if (!job.first.ahead) weights_ahead_drop();
        }
        if (!vtcm) g_next.base = nullptr;
        job.second.tail = g_next.base != nullptr;
        parallel_parts(q8_0_matvec_pair_part, &job);
        if (job.first.ahead) g_ahead.base = nullptr;
        weights_next_started();
    }
    FTT_ROWS_MARK(2);
    return true;
}

// ---- several activation rows (a prefill chunk) ------------------------------
// out[m * stride + n] = row n . source_m for M activation rows: the weights
// stream once (UDMA into VTCM) and every chunk is applied to the rows eight at
// a time; per-panel FP32 accumulators carry across a panel's chunks.
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
constexpr int q8_0_row_group = 4;
#else
constexpr int q8_0_row_group = 8;
#endif

struct q8_0_matmul_job {
    const unsigned char *base;
    int64_t panels, k, rows, out_stride;
    const int16_t *codes;   // rows x k int16 codes
    const float *scales;    // rows x k / 32 activation scales
    float *out;
    unsigned char *vtcm;
};

// acc[r] += the tile pair at `vectors` for rows [m0, m0 + group).
template <int Group>
__attribute__((always_inline)) inline void q8_0_pair_rows(const q8_0_matmul_job &job, const HVX_Vector *vectors,
                                                          int64_t pair, int64_t m0, HVX_Vector *acc) {
    const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(vectors[16]);
    const int64_t k_blocks = job.k / 32;
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
        const int64_t block = 2 * pair + j;
        HVX_Vector dot[Group];
        const uint32_t *wptr[Group];
#pragma unroll
        for (int r = 0; r < Group; ++r) {
            dot[r] = Q6_V_vzero();
            wptr[r] = reinterpret_cast<const uint32_t *>(job.codes + (m0 + r) * job.k) + block * 16;
        }
#pragma unroll
        for (unsigned g = 0; g < 8; ++g) {
            const HVX_VectorPair wide = Q6_Wh_vunpack_Vb(vectors[8 * j + g]);
            const HVX_Vector wlo = Q6_V_lo_W(wide), whi = Q6_V_hi_W(wide);
#pragma unroll
            for (int r = 0; r < Group; ++r) {
                dot[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[r], wlo, static_cast<int>(wptr[r][2 * g]));
                dot[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[r], whi, static_cast<int>(wptr[r][2 * g + 1]));
            }
        }
        const HVX_Vector weight_scale = j ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
#pragma unroll
        for (int r = 0; r < Group; ++r) {
            const float as = job.scales[(m0 + r) * k_blocks + block];
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            const HVX_Vector scale = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(weight_scale, f32_bits(as)));
            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot[r]), scale)));
#else
            const HVX_Vector scale = Q6_Vsf_vmpy_VsfVsf(weight_scale, hvx_f32(as));
            acc[r] = Q6_Vsf_vadd_VsfVsf(acc[r], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot[r]), scale));
#endif
        }
    }
}

template <int Group>
__attribute__((noinline)) inline void q8_0_chunk_rows(const q8_0_matmul_job &job, const unsigned char *buffer,
                                                      unsigned chunk_pairs, int64_t pair, int64_t m0,
                                                      float *panel_acc, bool fresh) {
    HVX_Vector acc[Group];
#pragma unroll
    for (int r = 0; r < Group; ++r)
        acc[r] = fresh ? Q6_V_vzero() : *reinterpret_cast<const HVX_Vector *>(panel_acc + (m0 + r) * 32);
    for (unsigned p = 0; p < chunk_pairs; ++p)
        q8_0_pair_rows<Group>(job, reinterpret_cast<const HVX_Vector *>(buffer + p * q8_0_pair_bytes), pair + p, m0, acc);
#pragma unroll
    for (int r = 0; r < Group; ++r) *reinterpret_cast<HVX_Vector *>(panel_acc + (m0 + r) * 32) = acc[r];
}

inline void q8_0_matmul_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const q8_0_matmul_job *>(opaque);
    int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    int64_t m_begin = 0, m_end = job.rows;
    if (job.panels < int64_t(parts)) {  // few panels (e.g. GDN gates): each part takes every panel, some rows
        first = 0;
        last = job.panels;
        m_begin = job.rows * part / parts;
        m_end = job.rows * (part + 1) / parts;
        if (m_begin >= m_end) return;
    }
    if (first >= last) return;
    const int64_t pairs = job.k / 64, panel_bytes = q8_0_row_bytes(job.k) * 32;
    unsigned chunk_pairs = q8_0_chunk_pairs_max;
    while (pairs % chunk_pairs) chunk_pairs >>= 1;
    const unsigned chunk_bytes = chunk_pairs * q8_0_pair_bytes;
    const unsigned char *source = job.base + first * panel_bytes;
    const int64_t units = (last - first) * pairs / chunk_pairs;
    unsigned char *slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[udma_in_flight] = {};
    for (int64_t u = 0; u < udma_in_flight && u < units; ++u)
        pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
    alignas(128) float panel_acc[64 * 32];
    int64_t panel = first, pair = 0;
    for (int64_t u = 0; u < units; ++u) {
        unsigned char *buffer = slots + (u % udma_in_flight) * chunk_bytes;
        udma_wait(pending[u % udma_in_flight]);
        int64_t m0 = m_begin;
        for (; m0 + q8_0_row_group <= m_end; m0 += q8_0_row_group)
            q8_0_chunk_rows<q8_0_row_group>(job, buffer, chunk_pairs, pair, m0, panel_acc, pair == 0);
        for (; m0 + 4 <= m_end; m0 += 4)
            q8_0_chunk_rows<4>(job, buffer, chunk_pairs, pair, m0, panel_acc, pair == 0);
        for (; m0 + 2 <= m_end; m0 += 2)
            q8_0_chunk_rows<2>(job, buffer, chunk_pairs, pair, m0, panel_acc, pair == 0);
        for (; m0 < m_end; ++m0) q8_0_chunk_rows<1>(job, buffer, chunk_pairs, pair, m0, panel_acc, pair == 0);
        pair += chunk_pairs;
        if (u + udma_in_flight < units)
            pending[u % udma_in_flight] = udma_push(ring, source + (u + udma_in_flight) * chunk_bytes, buffer, chunk_bytes);
        if (pair == pairs) {
            for (int64_t m = m_begin; m < m_end; ++m)
                *reinterpret_cast<HVX_UVector *>(job.out + m * job.out_stride + panel * 32) =
                    *reinterpret_cast<const HVX_Vector *>(panel_acc + m * 32);
            ++panel;
            pair = 0;
        }
    }
}

template <int64_t K, int64_t M>
inline void q8_0_activation_rows(const int16_t *&codes_out, const float *&scales_out) {
    alignas(128) static int16_t codes[M * K];
    alignas(128) static float scales[M * (K / 32)];
    codes_out = codes;
    scales_out = scales;
}

// Whether g_ahead holds the first chunks of the job's matrix (else it is dropped), and whether g_next follows `last`.
inline void q8_0_join_chain(q8_0_matvec_job &first, q8_0_matvec_job &last) {
    if (g_ahead.base) {
        first.ahead = !g_ahead.rows && g_ahead.base == first.base && g_ahead.panels == first.panels && g_ahead.k == first.k;
        if (!first.ahead) weights_ahead_drop();
    }
    if (g_next.base == first.base || g_next.base == last.base) g_next.base = nullptr;
    last.tail = g_next.base != nullptr;
}
template <int64_t K, int64_t M, class SourceAt>
inline void q8_0_step_codes(SourceAt source_at, const int16_t *&codes, const float *&scales) {
    q8_0_activation_rows<K, M>(codes, scales);
    for (int64_t m = 0; m < M; ++m)
        quantize_int16_block32_pool<K>(source_at(m), const_cast<int16_t *>(codes) + m * K, const_cast<float *>(scales) + m * (K / 32), nullptr);
}

// M activation rows (SourceAt(m) -> row m) against one call's weight rows.
// out[m * capacity + n]; false (nothing written or rearranged) as q8_0_rows.
template <int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool q8_0_rows_m(SourceAt source_at, RowAt row_at, Active active, int64_t capacity, float *out) {
    static_assert(M >= 1 && M <= 64, "rows of one call");
    if (capacity < q8_0_panel_rows) {  // less than a panel: each row as the one-row product computes it
        for (int64_t m = 0; m < M; ++m)
            if (!q8_0_rows_small<K>(source_at(m), row_at, active, capacity, out + m * capacity)) return false;
        return true;
    }
    int64_t rows;
    const unsigned char *base = q8_0_plan<K>(row_at, active, capacity, rows);
    unsigned char *vtcm = q8_0_vtcm();  // the row form streams through VTCM only
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    if (!base || !vtcm) return false;
    const int64_t staged_bytes = rows * q8_0_row_bytes(K);
    unsigned char *staged = oplib_stage(base, staged_bytes, [&](const unsigned char *c) { return prepare_q8_0(c, rows, K); });
    if (!staged) return false;
    base = staged;
#else
    if (!base || !vtcm || !prepare_q8_0(base, rows, K)) return false;
#endif
    const int16_t *codes;
    const float *scales;
    if constexpr (M <= q8_0_steps_max && K <= 8192) {  // a decode step of M tokens: the arithmetic of q8_0_rows
        if (rows / q8_0_panel_rows >= int64_t(pool_parts)) {
            q8_0_step_codes<K, M>(source_at, codes, scales);
            q8_0_matvec_job step{base, rows / q8_0_panel_rows, K, reinterpret_cast<const uint32_t *>(codes), scales, out, vtcm, false, false, M, capacity};
            q8_0_join_chain(step, step);
            parallel_parts(q8_0_matvec_part, &step);
            if (step.ahead) g_ahead.base = nullptr;
            weights_next_started();
            return true;
        }
    }
    g_next.base = nullptr;
    weights_ahead_drop();
    q8_0_activation_rows<K, M>(codes, scales);
    parallel_for(M, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m)
            quantize_int16_block32<K>(source_at(m), const_cast<int16_t *>(codes) + m * K,
                                      const_cast<float *>(scales) + m * (K / 32));
    });
    q8_0_matmul_job job{base, rows / q8_0_panel_rows, K, M, capacity, codes, scales, out, vtcm};
    parallel_parts(q8_0_matmul_part, &job);
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    oplib_unstage(staged, staged_bytes);
#endif
    return true;
}

// Gate and up of a GLU for M rows in one pool job (both or neither).
template <int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool q8_0_rows_pair_m(SourceAt source_at, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity,
                             float *out_a, float *out_b) {
    int64_t rows_a, rows_b;
    const unsigned char *a = q8_0_plan<K>(a_at, active, capacity, rows_a);
    const unsigned char *b = q8_0_plan<K>(b_at, active, capacity, rows_b);
    unsigned char *vtcm = q8_0_vtcm();
    if (!a || !b || rows_a != rows_b || a == b || !vtcm) return false;
    if (!prepare_q8_0(a, rows_a, K) || !prepare_q8_0(b, rows_b, K)) __builtin_trap();
    const int16_t *codes;
    const float *scales;
    if constexpr (M <= q8_0_steps_max && K <= 8192) {  // as q8_0_rows_pair
        if (rows_a / q8_0_panel_rows >= int64_t(pool_parts)) {
            q8_0_step_codes<K, M>(source_at, codes, scales);
            const uint32_t *const words = reinterpret_cast<const uint32_t *>(codes);
            q8_0_matvec_pair_job step{{a, rows_a / q8_0_panel_rows, K, words, scales, out_a, vtcm, false, false, M, capacity},
                                      {b, rows_b / q8_0_panel_rows, K, words, scales, out_b, vtcm, false, false, M, capacity}};
            q8_0_join_chain(step.first, step.second);
            parallel_parts(q8_0_matvec_pair_part, &step);
            if (step.first.ahead) g_ahead.base = nullptr;
            weights_next_started();
            return true;
        }
    }
    g_next.base = nullptr;
    weights_ahead_drop();
    q8_0_activation_rows<K, M>(codes, scales);
    parallel_for(M, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m)
            quantize_int16_block32<K>(source_at(m), const_cast<int16_t *>(codes) + m * K,
                                      const_cast<float *>(scales) + m * (K / 32));
    });
    struct pair_job {
        q8_0_matmul_job first, second;
    } job{{a, rows_a / q8_0_panel_rows, K, M, capacity, codes, scales, out_a, vtcm},
          {b, rows_b / q8_0_panel_rows, K, M, capacity, codes, scales, out_b, vtcm}};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &pair = *static_cast<pair_job *>(opaque);
        q8_0_matmul_part(&pair.first, part, parts);
        q8_0_matmul_part(&pair.second, part, parts);
    }, &job);
    return true;
}

// out[n] = silu(gate[n]) * up[n] over [0, n) on HVX (a fused GLU's combine;
// silu with the HVX exp, a few ulp from the scalar form). n % 32 == 0.
inline void glu_combine(const float *gate, const float *up, float *out, int64_t n) {
    parallel_for(n / 32, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin * 32; i < end * 32; i += 32) {
            const HVX_Vector g = *reinterpret_cast<const HVX_UVector *>(gate + i);
            const HVX_Vector u = *reinterpret_cast<const HVX_UVector *>(up + i);
            *reinterpret_cast<HVX_UVector *>(out + i) = Q6_Vsf_vmpy_VsfVsf(hvx_silu(g), u);
        }
    });
}

} // namespace hexagon
} // namespace ftt

// The K-quant panel layouts share this file's layout table and UDMA streaming.
#include <ftt/arch/hexagon/kquant_hvx.h>
