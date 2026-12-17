/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Q8_0 weight x FP16 activation products for several activation rows (a
// prefill chunk) on HMX (v73), through the HexKL micro API (QTI Hexagon KL
// add-on, linked from HEXKL_ROOT at build time; not part of this tree).
//
// Arithmetic (the llama.cpp / I8 HMX form): activations rounded to FP16,
// weights dequantized on HVX to FP16 as fp16(fp16(q) * d), HMX accumulating
// over K in 32 x 32 tiles, the FP16 accumulator read back and widened to
// FP32.
//
// Execution per call: one cached compute resource (VTCM + HMX) leased for
// the call; activation tiles packed by the pool; weight panels (the in-place
// panel layout of q8_0_hvx.h) dequantized by the pool in groups into VTCM
// panel buffers; the calling thread holds the HMX lock and multiplies each
// group's panels for every 32-row activation tile.
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/arch/hexagon/kquant_hvx.h>
#include <ftt/arch/hexagon/math_hvx.h>
#if __has_include("hexkl_micro.h")
#define FTT_HEXAGON_HMX 1
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include "hexkl_micro.h"
#include <qurt_hvx.h>
#elif defined(FTT_HEXAGON_NATIVE_HMX)
// Native inline-asm HMX shim for Hexagon v73/v75/v79/v81 (no external HexKL library needed).
// Uses the exact FP16 HMX instructions from Hexagon SDK qhl_hmx / llama.cpp hmx-utils.h.
#define FTT_HEXAGON_HMX 1
#include "HAP_compute_res.h"
#include "HAP_power.h"
#include <qurt_hvx.h>

static inline uint32_t hexkl_micro_hmx_config_size(void) { return 256u; }

static inline int hexkl_micro_hmx_setup_acc_read_f16(uint8_t *vtcm_base, uint32_t cfg_offset) {
    uint8_t *scales = vtcm_base + cfg_offset;
    volatile HVX_Vector *pv = reinterpret_cast<volatile HVX_Vector *>(scales);
    // Low fp16 halfword = 1.0 (0x3c00) scale, high fp16 halfword = 0.0 bias; second vector = 0.
    pv[0] = Q6_V_vsplat_R(0x00003c00);
    pv[1] = Q6_V_vzero();
    __asm__ __volatile__("bias = mxmem2(%0)\n" :: "r"(scales) : "memory");
    return 0;
}

static inline void hexkl_micro_hmx_acc_clear_f16(void) {
    __asm__ __volatile__("mxclracc.hf\n" ::: "memory");
}

static inline int hexkl_micro_hmx_acc_read_f16(uint8_t *vtcm_base, uint32_t cfg_offset, uint32_t dst_offset) {
    (void)cfg_offset;
    uint8_t *dst = vtcm_base + dst_offset;
    __asm__ __volatile__("mxmem(%0, %1):after.hf = acc\n" :: "r"(dst), "r"(0u) : "memory");
    return 0;
}
#endif

namespace ftt {
namespace hexagon {

// A GLU projection's output handed to the next projection as packed FP16 activation tiles in VTCM (see
// hmx2_rows_run): produce/consume are armed by the two call sites, the rest is registered by the GLU run.
struct act_handoff_t {
    bool produce = false, consume = false, valid = false;
    const float *out = nullptr;
    int64_t out_stride = 0, rows = 0, width = 0;
    uint32_t offset = 0;
};
inline act_handoff_t g_act_handoff;

// Fused MatMul + Residual Add (+ optional RMS row square-sums) epilogue for hmx2_rows_run:
// armed right before a dense block_fp8/simt call by the immediately-following elementwise/add;
// hmx2_store adds `residual` directly in HVX registers, writes once to `dst`, and optionally
// publishes exact per-row square sums for the next norm_stats call (zero precision loss!).
struct hmx_epilogue_t {
    bool armed = false;
    bool consumed = false;
    bool row_stats = false;
    const float *mm_out = nullptr;
    const float *residual = nullptr;
    float *dst = nullptr;
    int64_t rows = 0, cols = 0;
};
inline hmx_epilogue_t g_hmx_epilogue;

inline bool hmx_epilogue_consume(const float *expected_dst) {
    hmx_epilogue_t &ep = g_hmx_epilogue;
    const bool ok = ep.consumed && ep.dst == expected_dst;
    ep.armed = false;
    ep.consumed = false;
    return ok;
}

inline float hmx_hsum_sf(HVX_Vector v) {
    for (int bytes = 64; bytes >= 4; bytes >>= 1) v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vror_VR(v, bytes));
    const int32_t bits = Q6_R_vextract_VR(v, 0);
    float out;
    memcpy(&out, &bits, 4);
    return out;
}

#if defined(FTT_HEXAGON_HMX)

#ifndef FTT_HEXAGON_HMX_VTCM_BYTES
// The whole v73 VTCM in one page: the decode sessions hold none between
// calls (q8_0_vtcm_release), and one page has no HMX page-end hazard.
#define FTT_HEXAGON_HMX_VTCM_BYTES (8 * 1024 * 1024)
#endif
constexpr unsigned hmx_vtcm_bytes = FTT_HEXAGON_HMX_VTCM_BYTES;
// The HMX kernels keep their VTCM lease from the first one in a call to the
// end of the call (FTT_HMX_PER_KERNEL_LEASE: each kernel acquires and releases).
#if !defined(FTT_HMX_PER_KERNEL_LEASE) && !defined(FTT_HMX_CALL_LEASE)
#define FTT_HMX_CALL_LEASE 1
#endif
// Projection outputs: non-temporal on v79+ (avoids L2 write-allocate traffic), plain on v73.
#if !defined(FTT_HMX2_NT_STORE) && !defined(FTT_HMX2_PLAIN_STORE)
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#define FTT_HMX2_NT_STORE 1
#else
#define FTT_HMX2_PLAIN_STORE 1
#endif
#endif
constexpr unsigned hmx_tile_bytes = 2048;  // 32 x 32 FP16
constexpr unsigned hmx_deep_tiles = 32;    // tile pairs of one deep instruction pair at most

// activation x weight tile pairs [0, tiles) (tiles <= hmx_deep_tiles, both
// runs contiguous in VTCM) accumulated by one deep instruction pair.
inline void hmx_deep_mm(const unsigned char *activation, const unsigned char *weight, unsigned tiles) {
    const uint32_t range = hmx_tile_bytes * tiles - 1;
    __asm__ __volatile__("{ activation.hf = mxmem(%0, %1):deep\nweight.hf = mxmem(%2, %3) }\n"
                         :: "r"(activation), "r"(range), "r"(weight), "r"(range) : "memory");
}

#if defined(FTT_HEXAGON_HMX_DEBUG)
inline int g_hmx_debug_stop;  // measurement builds: return after this phase (0: run all)
#define FTT_HMX_PHASE(n) do { if (g_hmx_debug_stop == (n)) { if ((n) >= 6) hmx_unlock(); if (hvx_locked) qurt_hvx_unlock(); hmx_release(); return true; } } while (0)
#else
#define FTT_HMX_PHASE(n) do { } while (0)
#endif

struct hmx_state {
    unsigned resource;
    unsigned char *vtcm;
    int state;  // 0 untried, 1 ready, -1 unavailable
    int powered;
    unsigned power_client;
};
inline hmx_state g_hmx;
inline uint64_t g_hmx_acquire_gen = 0;

// Deferred Q/K head-RMS norm_stats -> qkv_rope_with_cache fusion (eliminates 6-12 MB DDR re-read per layer).
struct qkv_defer_stats_entry {
    const float *src;
    float *stats_dst;
    int64_t rows;
    int64_t cols;
};
inline qkv_defer_stats_entry g_qkv_defer_stats[2] = {};

// Per-head max|Q_rot| published by qkv_rope_with_cache -> attention_prefill_hmx (eliminates 4-8 MB scan_q DDR pass).
struct q_max_board_t {
    const float *q_ptr;
    int64_t tokens;
    int64_t q_heads;
    int64_t head_dim;
    uint32_t sig;
    float head_max[256];
    bool valid;
};
inline q_max_board_t g_q_max_board = {};

inline uint32_t q_max_quick_sig(const float *q, int64_t total_elems) {
    uint32_t h = 2166136261u;
    auto mix = [&](float f) {
        uint32_t b;
        memcpy(&b, &f, 4);
        h = (h ^ b) * 16777619u;
    };
    if (total_elems > 0) {
        mix(q[0]);
        mix(q[total_elems >> 1]);
        mix(q[total_elems - 1]);
    }
    return h;
}

#if defined(FTT_HEXAGON_HMX_SIM)
// hexagon-sim (no compute resource manager): the HexKL test hooks.
inline unsigned char *hmx_acquire() {
    ++g_hmx_acquire_gen;
    if (g_hmx.state == 0) {
        unsigned char *base = nullptr;
        uint32_t size = 0;
        g_hmx.state = (!hexkl_micro_hw_init(&base, &size) && size >= hmx_vtcm_bytes) ? 1 : -1;
        g_hmx.vtcm = base;
    }
    return g_hmx.state > 0 ? g_hmx.vtcm : nullptr;
}
inline void hmx_release() {}
inline bool hmx_lock() { return !hexkl_micro_hmx_lock(); }
inline void hmx_unlock() { hexkl_micro_hmx_unlock(); }
#else
// Lease VTCM (and the right to lock HMX) for one call, released at its end
// (null: unavailable): several sessions share the DSP's VTCM, so none keeps
// this lease between calls. The HMX unit is locked separately (hmx_lock),
// only while no pool worker runs: HVX work of the workers under an HMX lock
// hung the DSP.
inline void hmx_drop() {
    if (g_hmx.resource) {
        HAP_compute_res_release(g_hmx.resource);
        ++g_hmx_acquire_gen;
    }
    g_hmx.resource = 0;
}

inline unsigned char *hmx_vtcm_if_held() {
    if (!g_hmx.resource) return nullptr;
    if (g_act_handoff.valid && q8_0_vtcm_bytes > g_act_handoff.offset) return nullptr;
    // Callers borrowing the leased VTCM (e.g. hc_fusion, elem_binary_udma, q8_0_vtcm)
    // overwrite VTCM[0..], so bump the generation to invalidate VTCM-resident caches
    // (g_kq_act_cache, g_q_rot_vtcm) cleanly!
    ++g_hmx_acquire_gen;
    return g_hmx.vtcm;
}

inline unsigned char *hmx_acquire() {
    ++g_hmx_acquire_gen;
    if (g_hmx.state < 0) return nullptr;
#if defined(FTT_HMX_CALL_LEASE)
    // Kept from the first HMX kernel of a call to its end (q8_0_vtcm_release
    // in the entry point): one acquire and release per call, not per kernel.
    if (g_hmx.resource) return g_hmx.vtcm;
    g_vtcm_call_lease_drop = &hmx_drop;
    g_vtcm_call_lease_ptr = &hmx_vtcm_if_held;
#endif
    // The whole VTCM in one page: give back this session's matrix-vector
    // lease first (q8_0_vtcm acquires it again when next used).
    q8_0_matvec_vtcm_release();
    if (!g_hmx.powered) {
        // The HMX unit must be powered up before any HMX instruction (as the
        // Hexagon runtime does): unpowered, the matrix instructions hung the DSP.
        // On Hexagon v75+ (v75/v79/v81), HMX has its own clock/voltage domain
        // that must be voted via HAP_power_set_HMX_v2; otherwise HMX runs at min SVS clock.
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 75) && defined(HAP_POWER_SET_HMX_V2_DEFINED)
        request.type = HAP_power_set_HMX_v2;
        request.hmx_v2.set_power = TRUE;
        request.hmx_v2.power_up = TRUE;
        request.hmx_v2.set_clock = TRUE;
        request.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        request.hmx_v2.min_corner = HAP_DCVS_EXP_VCORNER_MAX;
        request.hmx_v2.max_corner = HAP_DCVS_EXP_VCORNER_MAX;
        request.hmx_v2.perf_mode = HAP_CLK_PERF_HIGH;
        if (HAP_power_set(&g_hmx.power_client, &request)) {
            memset(&request, 0, sizeof(request));
            request.type = HAP_power_set_HMX;
            request.hmx.power_up = TRUE;
            if (HAP_power_set(&g_hmx.power_client, &request)) {
                g_hmx.state = -1;
                return nullptr;
            }
        }
#else
        request.type = HAP_power_set_HMX;
        request.hmx.power_up = TRUE;
        if (HAP_power_set(&g_hmx.power_client, &request)) {
            g_hmx.state = -1;
            return nullptr;
        }
#endif
        g_hmx.powered = 1;
    }
    compute_res_attr_t attributes;
    if (HAP_compute_res_attr_init(&attributes) || HAP_compute_res_attr_set_serialize(&attributes, 0)
        || HAP_compute_res_attr_set_hmx_param(&attributes, 1)
        || HAP_compute_res_attr_set_vtcm_param_v2(&attributes, hmx_vtcm_bytes, hmx_vtcm_bytes, hmx_vtcm_bytes)) {
        g_hmx.state = -1;
        return nullptr;
    }
    g_hmx.resource = HAP_compute_res_acquire(&attributes, 100000);
    if (!g_hmx.resource) return nullptr;
    void *base = nullptr;
    unsigned size = 0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attributes, &base, &size) || !base || size < hmx_vtcm_bytes) {
        HAP_compute_res_release(g_hmx.resource);
        g_hmx.resource = 0;
        return nullptr;
    }
    g_hmx.state = 1;
    g_hmx.vtcm = static_cast<unsigned char *>(base);
    return g_hmx.vtcm;
}

inline void hmx_release() {
#if !defined(FTT_HMX_CALL_LEASE)
    hmx_drop();
#endif
}
inline bool hmx_lock() { return !HAP_compute_res_hmx_lock(g_hmx.resource); }
inline void hmx_unlock() { HAP_compute_res_hmx_unlock(g_hmx.resource); }

// Power the HMX unit down when the library is unloaded; on v79/v81 register unified 8 MB VTCM hook at load.
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && defined(FTT_HMX_CALL_LEASE)
__attribute__((constructor, used)) static void hmx_register_unified_vtcm() {
    g_vtcm_call_lease_ptr = &hmx_vtcm_if_held;
    g_vtcm_call_lease_acquire = &hmx_acquire;
    g_vtcm_call_lease_drop = &hmx_drop;
}
#endif
__attribute__((destructor, used)) static void hmx_unload() {
    hmx_drop();
    if (g_hmx.powered) {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));
        request.type = HAP_power_set_HMX;
        request.hmx.power_up = FALSE;
        HAP_power_set(&g_hmx.power_client, &request);
        g_hmx.powered = 0;
    }
}

#endif

struct hmx_call {
    const unsigned char *base;  // panel-layout Q8_0 matrix
    int64_t panels, k, k_tiles, rows, row_tiles, out_stride;
    const float *const *row_source;  // rows pointers
    float *out;
    unsigned char *vtcm;
    uint32_t activation_offset, weight_offset;  // from vtcm
    int64_t group_first, group_count;
    // A fused GLU: panels alternate gate (base) and up (base_b) of one column
    // block; the gate rows wait in glu_gate, out takes silu(gate) * up.
    const unsigned char *base_b = nullptr;
    float *glu_gate = nullptr;
    // Per column block (32 columns), the destination of row 0 (null: out + column).
    float *const *panel_out = nullptr;
    // The weight format (hmx2 pipeline): K tiles and bytes per unit, the panel
    // bytes, and the dequantizer of whole units (null: Q8_0 tile pairs).
    int64_t unit_tiles = 2, unit_bytes = q8_0_pair_bytes, panel_bytes = 0;
    void (*dequantize)(const unsigned char *units, int64_t count, unsigned char *target) = nullptr;
};

inline const unsigned char *hmx_panel_source(const hmx_call &c, int64_t panel) {
    const int64_t bytes = c.panel_bytes ? c.panel_bytes : int64_t(q8_0_row_bytes(c.k)) * 32;
    return c.base_b ? ((panel & 1) ? c.base_b : c.base) + (panel >> 1) * bytes : c.base + panel * bytes;
}

// Activation tile (row tile rt, K tile kt): row pairs interleaved as FP16.
inline void hmx_pack_tile(const hmx_call &c, int64_t rt, int64_t kt, unsigned char *target) {
    auto *tile = reinterpret_cast<HVX_Vector *>(target);
    for (int p = 0; p < 16; ++p) {
        const int64_t r0 = rt * 32 + 2 * p, r1 = r0 + 1;
        const HVX_Vector a = r0 < c.rows ? *reinterpret_cast<const HVX_UVector *>(c.row_source[r0] + kt * 32) : Q6_V_vzero();
        const HVX_Vector b = r1 < c.rows ? *reinterpret_cast<const HVX_UVector *>(c.row_source[r1] + kt * 32) : Q6_V_vzero();
        tile[p] = Q6_Vhf_vcvt_VsfVsf(a, b);
    }
}

// Panel `panel` (K tiles) -> FP16 HMX weight tiles at `target`.
// Tile pairs [first, first + count) of a panel, read from `pairs` (pair
// `first` at its start), into the panel's FP16 weight tiles at `target`.
// Zero-spill software-pipelined Q8_0 32x32 tile -> FP16 HMX tile (exact IEEE FP16 via qf16).
__attribute__((noinline)) inline void hmx_dequant_q8_0_tile(
    const HVX_UVector *__restrict src, HVX_Vector *__restrict out, HVX_Vector scale) {
    HVX_VectorPair h_cur = Q6_Wh_vunpack_Vb(src[0]);
    HVX_Vector f0_cur = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(h_cur));
    HVX_Vector f1_cur = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(h_cur));
    for (int i = 0; i < 7; ++i) {
        const HVX_Vector p0 = Q6_Vqf16_vmpy_VhfVhf(f0_cur, scale);
        const HVX_Vector p1 = Q6_Vqf16_vmpy_VhfVhf(f1_cur, scale);
        h_cur = Q6_Wh_vunpack_Vb(src[i + 1]);
        f0_cur = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(h_cur));
        f1_cur = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(h_cur));
        out[2 * i]     = Q6_Vhf_equals_Vqf16(p0);
        out[2 * i + 1] = Q6_Vhf_equals_Vqf16(p1);
    }
    out[14] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(f0_cur, scale));
    out[15] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(f1_cur, scale));
}

inline void hmx_dequantize_pairs(const unsigned char *pairs, int64_t first, int64_t count, unsigned char *target) {
    auto *dst = reinterpret_cast<HVX_Vector *>(target);
    for (int64_t pair = first; pair < first + count; ++pair) {
        const auto *vectors = reinterpret_cast<const HVX_UVector *>(pairs + (pair - first) * q8_0_pair_bytes);
        const HVX_Vector scales = vectors[16];
        // Lanes (2c, 2c + 1) both d[c] of this tile.
        hmx_dequant_q8_0_tile(vectors + 0, dst + (2 * pair + 0) * 16, Q6_Vh_vshuffe_VhVh(scales, scales));
        hmx_dequant_q8_0_tile(vectors + 8, dst + (2 * pair + 1) * 16, Q6_Vh_vshuffo_VhVh(scales, scales));
    }
}

inline void hmx_dequantize_panel(const hmx_call &c, int64_t panel, unsigned char *target) {
    hmx_dequantize_pairs(hmx_panel_source(c, panel), 0, c.k_tiles / 2, target);
}

// Tile pairs per UDMA unit: the largest divisor of the panel's pairs up to
// q8_0_chunk_pairs_max (one 16-bit UDMA row).
inline unsigned hmx_chunk_pairs(int64_t k_tiles) {
    unsigned chunk = q8_0_chunk_pairs_max;
    while ((k_tiles / 2) % chunk) --chunk;
    return chunk;
}

// Producer/consumer per call (the Hexagon runtime's HMX pipeline): pool part 0
// is the calling thread, which holds HVX and HMX and multiplies the panels in
// order; parts 1..3 each dequantize every third panel into their own ring of
// VTCM slots, `slots` deep, published and released through two counters.
struct hmx_pipeline {
    hmx_call *call;
    int64_t slots;  // ring depth per producer
    uint32_t slot_offset[pool_workers];
    uint32_t stage_offset[pool_workers];  // per producer: udma_in_flight UDMA units
    unsigned chunk_pairs;
    alignas(64) unsigned produced[pool_workers];
    alignas(64) unsigned consumed[pool_workers];
    // Output ring: accumulator copies (FP16 tiles) the consumer publishes and the
    // producers write out; ring_step[s] = step + 1 while slot s holds that step.
    uint32_t ring_offset;
    unsigned ring_slots;
    alignas(64) unsigned ring_step[64];  // | hmx_claimed while a thread writes it
    alignas(64) unsigned published;      // steps published so far (in order)
};
constexpr unsigned hmx_claimed = 0x80000000u;

// The output of `step` (panel-major over row tiles): converted, combined (a
// GLU's up tile with its gate tile) and stored by the producer owning its block.
inline unsigned hmx_writer_of(const hmx_call &c, int64_t step) {
    const int64_t panel = step / c.row_tiles;
    return unsigned((c.base_b ? panel >> 1 : panel) % pool_workers);
}

inline void hmx_write_tile(const hmx_pipeline &pipe, int64_t step) {
    const hmx_call &c = *pipe.call;
    const int64_t panel = step / c.row_tiles, rt = step % c.row_tiles;
    const int64_t block = c.base_b ? panel >> 1 : panel;
    float *const row0 = c.panel_out ? c.panel_out[block] : c.out + block * 32;
    const auto *tile = reinterpret_cast<const HVX_Vector *>(c.vtcm + pipe.ring_offset + (step % pipe.ring_slots) * hmx_tile_bytes);
    const HVX_Vector *gate_tile = nullptr;
    if (c.base_b)  // the gate tile of the same rows: step - row_tiles
        gate_tile = reinterpret_cast<const HVX_Vector *>(c.vtcm + pipe.ring_offset + ((step - c.row_tiles) % pipe.ring_slots) * hmx_tile_bytes);
    for (int q = 0; q < 16; q += 2) {
        HVX_Vector value[4], gate[4];
        for (int j = 0; j < 2; ++j) {
            const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[q + j]);  // even lanes row 2q, odd 2q + 1
            value[2 * j] = Q6_V_lo_W(pair);
            value[2 * j + 1] = Q6_V_hi_W(pair);
            if (gate_tile) {
                const HVX_VectorPair gates = Q6_Wsf_vcvt_Vhf(gate_tile[q + j]);
                gate[2 * j] = Q6_V_lo_W(gates);
                gate[2 * j + 1] = Q6_V_hi_W(gates);
            }
        }
        if (gate_tile) {  // glu_combine's arithmetic: silu(gate) * up
            hvx_silu_n(gate);
            for (int i = 0; i < 4; ++i) value[i] = Q6_Vsf_vmpy_VsfVsf(gate[i], value[i]);
        }
        for (int i = 0; i < 4; ++i) {
            const int64_t row = rt * 32 + 2 * q + i;
            if (row < c.rows) hvx_store_nt(row0 + row * c.out_stride, value[i]);
        }
    }
}

// Claim published step `step` (not a GLU gate tile) and write it out; false
// when it is not published, or written or claimed by another thread.
inline bool hmx_try_write(hmx_pipeline &pipe, int64_t step) {
    const hmx_call &c = *pipe.call;
    const unsigned slot = unsigned(step % pipe.ring_slots);
    unsigned expected = unsigned(step + 1);
    if (!__atomic_compare_exchange_n(&pipe.ring_step[slot], &expected, expected | hmx_claimed, false, __ATOMIC_ACQ_REL,
                                     __ATOMIC_ACQUIRE))
        return false;
    hmx_write_tile(pipe, step);
    if (c.base_b) __atomic_store_n(&pipe.ring_step[(step - c.row_tiles) % pipe.ring_slots], 0u, __ATOMIC_RELEASE);
    __atomic_store_n(&pipe.ring_step[slot], 0u, __ATOMIC_RELEASE);
    return true;
}

inline bool hmx_is_gate(const hmx_call &c, int64_t step) { return c.base_b && !((step / c.row_tiles) & 1); }

// Producer `worker`: its published tiles from *next on (the ones another
// thread took are skipped), without waiting (block = false) or until all of
// them are out.
inline void hmx_drain(hmx_pipeline &pipe, unsigned worker, int64_t &next, bool block) {
    const hmx_call &c = *pipe.call;
    const int64_t steps = c.panels * c.row_tiles;
    while (next < steps) {
        if (hmx_writer_of(c, next) != worker || hmx_is_gate(c, next)) { ++next; continue; }  // gate tiles: with their up tile
        if (next >= int64_t(__atomic_load_n(&pipe.published, __ATOMIC_ACQUIRE))) {
            if (!block) return;
            __asm__ __volatile__("pause(#16)" ::: "memory");
            continue;
        }
        hmx_try_write(pipe, next);  // false: another thread has it
        ++next;
    }
}

// The consumer, instead of waiting: one published tile from *cursor on.
inline bool hmx_help(hmx_pipeline &pipe, int64_t &cursor) {
    const hmx_call &c = *pipe.call;
    const int64_t published = int64_t(__atomic_load_n(&pipe.published, __ATOMIC_ACQUIRE));
    for (; cursor < published; ++cursor) {
        if (hmx_is_gate(c, cursor)) continue;
        const unsigned v = __atomic_load_n(&pipe.ring_step[cursor % pipe.ring_slots], __ATOMIC_ACQUIRE);
        if (v != unsigned(cursor + 1)) continue;  // written, or being written
        if (hmx_try_write(pipe, cursor++)) return true;
    }
    return false;
}

inline void hmx_wait_at_least(const unsigned *counter, unsigned value) {
    while (__atomic_load_n(counter, __ATOMIC_ACQUIRE) < value) __asm__ __volatile__("pause(#16)" ::: "memory");
}

// Producer `worker` (pool part worker + 1): its panels (worker, worker +
// pool_workers, ...) stream from DDR into its VTCM stage by UDMA, in units of
// chunk_pairs tile pairs with udma_in_flight units in flight (past L2, as the
// decode matvec), and are dequantized from there into its ring of slots.
inline void hmx_produce(hmx_pipeline &pipe, unsigned worker) {
    hmx_call &c = *pipe.call;
    if (worker >= c.panels) { int64_t written = 0; hmx_drain(pipe, worker, written, true); return; }
    const uint64_t panel_bytes = uint64_t(c.k_tiles) * hmx_tile_bytes;
    const unsigned chunk = pipe.chunk_pairs;
    const uint32_t chunk_bytes = chunk * q8_0_pair_bytes;
    const int64_t units_per_panel = (c.k_tiles / 2) / chunk;
    const int64_t panels = (c.panels - worker + pool_workers - 1) / pool_workers;
    const int64_t total = panels * units_per_panel;
    udma_ring &ring = g_udma_rings[worker + 1];
    unsigned char *const stage = c.vtcm + pipe.stage_offset[worker];
    auto source_of = [&](int64_t unit) {
        const int64_t panel = worker + (unit / units_per_panel) * pool_workers;
        return hmx_panel_source(c, panel) + (unit % units_per_panel) * chunk_bytes;
    };
    int64_t written = 0;  // the next output step to look at (hmx_drain)
    udma_descriptor *pending[udma_in_flight];
    for (int64_t u = 0; u < total && u < int64_t(udma_in_flight); ++u)
        pending[u] = udma_push(ring, source_of(u), stage + u * chunk_bytes, chunk_bytes);
    for (int64_t u = 0; u < total; ++u) {
        const unsigned index = unsigned(u / units_per_panel);
        const int64_t part = u % units_per_panel;
        if (part == 0 && index >= pipe.slots)
            while (__atomic_load_n(&pipe.consumed[worker], __ATOMIC_ACQUIRE) < index - unsigned(pipe.slots) + 1) {
                hmx_drain(pipe, worker, written, false);
                __asm__ __volatile__("pause(#16)" ::: "memory");
            }
        unsigned char *const buffer = stage + (u % udma_in_flight) * chunk_bytes;
        udma_wait(pending[u % udma_in_flight]);
#if !defined(FTT_HMX_ABLATE) || (FTT_HMX_ABLATE != 1 && FTT_HMX_ABLATE != 3)
        FTT_ROWS_TICK(_dq_t);
        hmx_dequantize_pairs(buffer, part * chunk, chunk,
                             c.vtcm + pipe.slot_offset[worker] + (index % pipe.slots) * panel_bytes);
        FTT_ROWS_ADD(7, _dq_t);
#endif
        if (u + udma_in_flight < total)
            pending[u % udma_in_flight] = udma_push(ring, source_of(u + udma_in_flight), buffer, chunk_bytes);
        if (part == units_per_panel - 1) __atomic_store_n(&pipe.produced[worker], index + 1, __ATOMIC_RELEASE);
    }
    hmx_drain(pipe, worker, written, true);
}

inline void hmx_consume(hmx_pipeline &pipe) {
    hmx_call &c = *pipe.call;
    const uint64_t panel_bytes = uint64_t(c.k_tiles) * hmx_tile_bytes;
    const uint32_t acc = c.weight_offset;  // two accumulator copies (see q8_0_hmx_rows)
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (!hmx_lock()) __builtin_trap();
    if (hexkl_micro_hmx_setup_acc_read_f16(c.vtcm, 0)) __builtin_trap();
    // Software pipeline over (panel, row tile) steps: step i's products are
    // issued, then step i - 1's accumulator copy is converted while HMX works.
    const int64_t steps = c.panels * c.row_tiles;
    int64_t pending = -1;  // the step whose accumulator copy waits for conversion
    int64_t help_cursor = 0;  // hmx_help: the next published tile to look at
    auto convert = [&](int64_t step) {  // publish: the copy is complete once this thread can read it
        FTT_ROWS_TICK(_out_t);
        const unsigned slot = unsigned(step % pipe.ring_slots);
        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(c.vtcm + pipe.ring_offset + slot * hmx_tile_bytes);
        (void)probe;
        const int64_t panel = step / c.row_tiles, rt = step % c.row_tiles;
        if (rt + 1 == c.row_tiles)  // HMX has now finished reading this weight slot
            __atomic_store_n(&pipe.consumed[unsigned(panel % pool_workers)], unsigned(panel / pool_workers) + 1, __ATOMIC_RELEASE);
        __atomic_store_n(&pipe.ring_step[slot], unsigned(step + 1), __ATOMIC_RELEASE);
        __atomic_store_n(&pipe.published, unsigned(step + 1), __ATOMIC_RELEASE);
        FTT_ROWS_ADD(6, _out_t);
    };
    auto issue = [&](int64_t step) {
        const int64_t panel = step / c.row_tiles, rt = step % c.row_tiles;
        const unsigned worker = unsigned(panel % pool_workers), index = unsigned(panel / pool_workers);
        if (rt == 0) {
#if defined(FTT_HEXAGON_ROWS_PROFILE)
            const unsigned long long _wait_t = HAP_perf_get_qtimer_count();
#endif
            while (__atomic_load_n(&pipe.produced[worker], __ATOMIC_ACQUIRE) < index + 1) {
                if (pending >= 0) { convert(pending); pending = -1; }
                if (!hmx_help(pipe, help_cursor)) __asm__ __volatile__("pause(#16)" ::: "memory");
            }
#if defined(FTT_HEXAGON_ROWS_PROFILE)
            g_rows_profile[3][0] += HAP_perf_get_qtimer_count() - _wait_t;
            g_rows_profile[3][1] += 1;
#endif
        }
        const uint32_t weights = pipe.slot_offset[worker] + uint32_t((index % pipe.slots) * panel_bytes);
        hexkl_micro_hmx_acc_clear_f16();
        for (int64_t kt = 0; kt < c.k_tiles; kt += hmx_deep_tiles) {
            const unsigned tiles = unsigned(c.k_tiles - kt < hmx_deep_tiles ? c.k_tiles - kt : hmx_deep_tiles);
            hmx_deep_mm(c.vtcm + c.activation_offset + (rt * c.k_tiles + kt) * hmx_tile_bytes,
                        c.vtcm + weights + kt * hmx_tile_bytes, tiles);
        }
    };
    auto read = [&](int64_t step) {
        const unsigned slot = unsigned(step % pipe.ring_slots);
        for (;;) {
            const unsigned v = __atomic_load_n(&pipe.ring_step[slot], __ATOMIC_ACQUIRE);
            if (!v) break;
            if (!(v & hmx_claimed)) {  // write the occupant (its up tile when it is a gate tile)
                int64_t occupant = int64_t(v) - 1;
                if (hmx_is_gate(c, occupant)) occupant += c.row_tiles;
                if (occupant < int64_t(__atomic_load_n(&pipe.published, __ATOMIC_ACQUIRE)) && hmx_try_write(pipe, occupant))
                    continue;
            }
            if (!hmx_help(pipe, help_cursor)) __asm__ __volatile__("pause(#16)" ::: "memory");
        }
        if (hexkl_micro_hmx_acc_read_f16(c.vtcm, 0, pipe.ring_offset + slot * hmx_tile_bytes)) __builtin_trap();
    };
    for (int64_t step = 0; step < steps; ++step) {
        issue(step);
        if (pending >= 0) convert(pending);
        read(step);
        pending = step;
    }
    if (pending >= 0) convert(pending);
    hmx_unlock();
    if (hvx_locked) qurt_hvx_unlock();
}

// The products of M activation rows with `rows` planned matrix rows (base; and
// as many of base_b for a fused GLU) on HMX; see hmx_call for the outputs.
template <int64_t K, int64_t M, class SourceAt>
inline bool hmx_rows_run(SourceAt source_at, const unsigned char *base, const unsigned char *base_b, int64_t rows,
                         float *out, int64_t out_stride, float *const *panel_out) {
    static_assert(K % 64 == 0, "panel tile pairs");
#if defined(FTT_HEXAGON_ROWS_PROFILE)
    unsigned long long _rows_t = HAP_perf_get_qtimer_count();
#endif
    constexpr int64_t k_tiles = K / 32, row_tiles = (M + 31) / 32;
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    const uint64_t activation_bytes = uint64_t(row_tiles) * k_tiles * hmx_tile_bytes;
    const uint64_t panel_bytes = uint64_t(k_tiles) * hmx_tile_bytes;
    const unsigned chunk_pairs = hmx_chunk_pairs(k_tiles);
    const uint64_t stage_bytes = uint64_t(udma_in_flight) * chunk_pairs * q8_0_pair_bytes;
    // [config][activation tiles][accumulator][UDMA stages][producer rings]
    const unsigned ring_slots = unsigned(4 * row_tiles + 8 < 64 ? 4 * row_tiles + 8 : 64);
    const uint64_t ring_offset = (config + activation_bytes + 2 * hmx_tile_bytes + pool_workers * stage_bytes + 2047) & ~uint64_t(2047);
    const uint64_t fixed = ring_offset + uint64_t(ring_slots) * hmx_tile_bytes;
    if (fixed + pool_workers * panel_bytes > hmx_vtcm_bytes) return false;
    int64_t slots = int64_t((hmx_vtcm_bytes - fixed) / (pool_workers * panel_bytes));
    slots = slots > 4 ? 4 : slots;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) __builtin_trap();  // a configuration error, not a slow path: no scalar fallback
    if (!prepare_q8_0(base, rows, K) || (base_b && !prepare_q8_0(base_b, rows, K))) { hmx_release(); return false; }
    FTT_ROWS_MARK(0);
    const float *sources[M];
    for (int64_t m = 0; m < M; ++m) sources[m] = source_at(m);
    alignas(128) static float glu_gate[row_tiles * 32 * 32];
    hmx_call c{base, (base_b ? 2 : 1) * rows / q8_0_panel_rows, K, k_tiles, M, row_tiles, out_stride, sources, out, vtcm,
               config, uint32_t(config + activation_bytes), 0, 0, base_b, base_b ? glu_gate : nullptr, panel_out};
    parallel_for(row_tiles * k_tiles, [&c](int64_t begin, int64_t end) {
        for (int64_t t = begin; t < end; ++t) {
            if (((t - begin) & 7) == 0 && t + 8 < end) {  // the row pieces of the next eight tiles into L2
                const int64_t ahead = t + 8, rt = ahead / c.k_tiles, kt = ahead % c.k_tiles;
                const int64_t r0 = rt * 32, rows = c.rows - r0 < 32 ? c.rows - r0 : 32;
                const int64_t width = (c.k_tiles - kt < 8 ? c.k_tiles - kt : 8) * 128;
                if (rows > 1) {
                    const auto *first = reinterpret_cast<const char *>(c.row_source[r0]);
                    const int64_t stride = reinterpret_cast<const char *>(c.row_source[r0 + 1]) - first;
                    bool even = stride > 0;
                    for (int64_t r = 2; even && r < rows; ++r)
                        even = reinterpret_cast<const char *>(c.row_source[r0 + r]) - first == r * stride;
                    if (even)
                        Q6_l2fetch_AP(const_cast<float *>(c.row_source[r0] + kt * 32),
                                      (uint64_t(stride) << 32) | (uint64_t(width) << 16) | uint64_t(rows));
                }
            }
            hmx_pack_tile(c, t / c.k_tiles, t % c.k_tiles, c.vtcm + c.activation_offset + t * hmx_tile_bytes);
        }
    });
    FTT_ROWS_MARK(1);
    hmx_pipeline pipe{&c, slots, {}, {}, chunk_pairs, {}, {},
                      uint32_t(ring_offset), ring_slots, {}};
    for (unsigned w = 0; w < pool_workers; ++w)
        pipe.stage_offset[w] = uint32_t(config + activation_bytes + 2 * hmx_tile_bytes + w * stage_bytes);
    for (unsigned w = 0; w < pool_workers; ++w)
        pipe.slot_offset[w] = uint32_t(fixed + w * slots * panel_bytes);
    parallel_parts([](void *opaque, unsigned part, unsigned) {
        auto &pipe = *static_cast<hmx_pipeline *>(opaque);
        if (part == 0) hmx_consume(pipe);
        else hmx_produce(pipe, part - 1);
    }, &pipe);
    FTT_ROWS_MARK(2);
    hmx_release();
    return true;
}

#if !defined(FTT_HMX_V1)
// ---- FTT_HMX_V2: the I8 (q35_rows_hmx.cpp) pipeline structure over the in-place panel layout ----
// Weight chunks (panel, K part; K split into equal parts of <= 32 tiles) are dealt round-robin to the three
// producers, which dequantize them from DDR (l2fetch ahead) into small rings of VTCM buffers; the consumer
// (pool part 0, holding HMX) multiplies every panel against every row tile and only reads accumulators into
// an output ring; every other thread stores ring tiles in order (split store), the GLU's gate tiles through
// a SiLU stage buffer. The consumer does no HVX store work.
constexpr unsigned hmx2_producers = pool_workers;
constexpr unsigned hmx2_max_row_tiles = 64;
#ifndef FTT_HMX2_RING_PANELS
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#define FTT_HMX2_RING_PANELS 4
#else
#define FTT_HMX2_RING_PANELS 2
#endif
#endif
// Output ring: FTT_HMX2_RING_PANELS panels of accumulator tiles; a GLU stages
// SiLU(gate) for as many pairs (hmx2_stage_pairs).
constexpr unsigned hmx2_ring_panels = FTT_HMX2_RING_PANELS;
constexpr unsigned hmx2_stage_pairs = hmx2_ring_panels < 2 ? 2 : hmx2_ring_panels;
constexpr unsigned hmx2_ring_max = hmx2_ring_panels * hmx2_max_row_tiles;

struct alignas(64) hmx2_producer {
    unsigned produced, consumed;
};

struct hmx2_call {
    hmx_call *c;  // the pack inputs and the outputs
    int64_t chunks, chunk, buffers, total;  // chunks per panel, tiles per chunk, buffers per producer
    unsigned ring_tiles, tasks;
    uint32_t ring_offset, slot_offset[hmx2_producers];
    uint32_t udma_offset[hmx2_producers];  // per producer: its UDMA stage (udma: small chunks)
    unsigned u_inflight;                   // adaptive UDMA descriptors per producer (<= udma_in_flight)
    bool udma;
    bool external_act;        // the activation tiles were handed over (no packing)
    uint32_t handoff_offset;  // GLU: where the output tiles go (0: not handed off)
    int64_t handoff_k_tiles;  // GLU: the output width in tiles
    const float *epilogue_res;  // fused residual add input (nullptr: disabled)
    float *epilogue_dst;        // fused residual add destination
    bool epilogue_stats;        // also accumulate per-row square sums into g_hmx2_epilogue_sq
    float *stage;  // GLU: [2][row tiles][32 x 32] SiLU(gate)
    alignas(64) unsigned packed;
    alignas(64) unsigned stats_done;
    hmx2_producer producers[hmx2_producers];
    alignas(64) unsigned ready;
    alignas(64) unsigned claim;
    alignas(64) unsigned stored;
    alignas(64) unsigned char busy[hmx2_ring_max];
    alignas(64) unsigned gate_gen[hmx2_stage_pairs][hmx2_max_row_tiles];
    alignas(64) unsigned up_gen[hmx2_stage_pairs][hmx2_max_row_tiles];
};

inline hmx2_call g_hmx2;
alignas(128) inline float g_hmx2_stage[hmx2_stage_pairs * hmx2_max_row_tiles * 1024];
// Per-thread lock-free qf32 partial square-sum vectors (zero false sharing, zero horizontal reductions in hmx2_store!).
alignas(128) inline HVX_Vector g_hmx2_part_sq[pool_parts][2048];

inline void hmx2_store_row(float *dst, HVX_Vector v) {
#if defined(FTT_HMX2_PLAIN_STORE)
    *reinterpret_cast<HVX_UVector *>(dst) = v;
#else
    hvx_store_nt(dst, v);
#endif
}

inline void hmx2_spin() { __asm__ __volatile__("pause(#32)" ::: "memory"); }

inline const unsigned char *hmx2_chunk_source(const hmx2_call &h, int64_t g) {
    return hmx_panel_source(*h.c, g / h.chunks) + (g % h.chunks) * (h.chunk / h.c->unit_tiles) * h.c->unit_bytes;
}

// `units` weight units at `source` -> FP16 tiles at `target` (Q8_0: tile pairs).
inline void hmx2_dequantize(const hmx_call &c, const unsigned char *source, int64_t units, unsigned char *target) {
    if (c.dequantize) c.dequantize(source, units, target);
    else hmx_dequantize_pairs(source, 0, units, target);
}

// Ring tile t (panel-major over row tiles) -> outputs.
__attribute__((noinline)) inline void hmx2_store(hmx2_call &h, unsigned t, unsigned part) {
    const hmx_call &c = *h.c;
    const int64_t panel = t / c.row_tiles, rt = t % c.row_tiles;
    const auto *tile = reinterpret_cast<const HVX_Vector *>(c.vtcm + h.ring_offset + (t % h.ring_tiles) * hmx_tile_bytes);
    if (c.base_b) {
        const unsigned q = unsigned(panel >> 1), b = q % hmx2_stage_pairs;
        float *stage = h.stage + (size_t(b) * hmx2_max_row_tiles + rt) * 1024;
        if (!(panel & 1)) {  // gate: SiLU into the stage once the up tile of the pair before it in this slot has read it
            while (__atomic_load_n(&h.up_gen[b][rt], __ATOMIC_ACQUIRE) + hmx2_stage_pairs < q + 1) hmx2_spin();
            const int64_t g_rem = c.rows - rt * 32;
            const int gate_v = g_rem >= 32 ? 16 : (g_rem > 0 ? int((g_rem + 1) >> 1) : 0);
            for (int v = 0; v < gate_v; v += 2) {
                HVX_Vector gate[4];
                for (int j = 0; j < 2; ++j) {
                    const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v + j]);
                    gate[2 * j] = Q6_V_lo_W(pair);
                    gate[2 * j + 1] = Q6_V_hi_W(pair);
                }
                hvx_silu_n(gate);
                for (int i = 0; i < 4; ++i) reinterpret_cast<HVX_Vector *>(stage)[2 * v + i] = gate[i];
            }
            __atomic_store_n(&h.gate_gen[b][rt], q + 1, __ATOMIC_RELEASE);
            return;
        }
        while (__atomic_load_n(&h.gate_gen[b][rt], __ATOMIC_ACQUIRE) < q + 1) hmx2_spin();
        float *const row0 = c.out + int64_t(q) * 32;
        HVX_Vector *const handoff = h.handoff_offset
            ? reinterpret_cast<HVX_Vector *>(c.vtcm + h.handoff_offset + (rt * h.handoff_k_tiles + q) * hmx_tile_bytes)
            : nullptr;
        const bool aligned_ok = !((reinterpret_cast<uintptr_t>(row0) | (c.out_stride * 4)) & 127);
        const int64_t r_base = rt * 32;
        const int64_t rem = c.rows - r_base;
        const int full_v = rem >= 32 ? 16 : (rem > 0 ? int(rem >> 1) : 0);
        const HVX_Vector *__restrict stg_v = reinterpret_cast<const HVX_Vector *>(stage);
#if !defined(FTT_HMX2_PLAIN_STORE)
        const bool use_nt = aligned_ok && (uint64_t(c.rows) * uint64_t(c.panels >> 1) * 128u > 2u * 1024u * 1024u);
        const HVX_VectorPred q_all = hvx_pred_all_true();
#else
        constexpr bool use_nt = false;
#endif
        for (int v = 0; v < full_v; ++v) {
            const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
            const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(stg_v[2 * v + 0], Q6_V_lo_W(pair));
            const HVX_Vector p1 = Q6_Vsf_vmpy_VsfVsf(stg_v[2 * v + 1], Q6_V_hi_W(pair));
            float *d0 = row0 + (r_base + 2 * v) * c.out_stride;
            float *d1 = d0 + c.out_stride;
            if (use_nt) {
#if !defined(FTT_HMX2_PLAIN_STORE)
                hvx_store_nt_aligned(d0, p0, q_all);
                hvx_store_nt_aligned(d1, p1, q_all);
#endif
            } else if (aligned_ok) {
                *reinterpret_cast<HVX_Vector *>(d0) = p0;
                *reinterpret_cast<HVX_Vector *>(d1) = p1;
            } else {
                *reinterpret_cast<HVX_UVector *>(d0) = p0;
                *reinterpret_cast<HVX_UVector *>(d1) = p1;
            }
            if (handoff) handoff[v] = Q6_Vhf_vcvt_VsfVsf(p0, p1);
        }
        if (rem > 0 && rem < 32 && (rem & 1)) {
            const int v = full_v;
            const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
            const HVX_Vector p0 = Q6_Vsf_vmpy_VsfVsf(stg_v[2 * v + 0], Q6_V_lo_W(pair));
            *reinterpret_cast<HVX_UVector *>(row0 + (r_base + 2 * v) * c.out_stride) = p0;
            if (handoff) handoff[v] = Q6_Vhf_vcvt_VsfVsf(p0, Q6_V_vzero());
        }
        if (handoff && rem < 32) {
            const int z0 = rem > 0 ? int((rem + 1) >> 1) : 0;
            for (int v = z0; v < 16; ++v) handoff[v] = Q6_V_vzero();
        }
        __atomic_store_n(&h.up_gen[b][rt], q + 1, __ATOMIC_RELEASE);
        return;
    }
    const int64_t r_base = rt * 32;
    const int64_t rem = c.rows - r_base;
    const int full_v = rem >= 32 ? 16 : (rem > 0 ? int(rem >> 1) : 0);
    if (h.epilogue_dst) {
        // Fused MatMul + Residual Add (+ optional lock-free per-thread qf32 row square sums):
        // 2D l2fetch prefetches all 32 rows of this panel's residual; per-thread HVX_Vector accumulation
        // avoids 100% of false sharing and eliminates 64x redundant horizontal reductions!
        const float *__restrict const r_row0 = h.epilogue_res + panel * 32;
        float *__restrict const d_row0 = h.epilogue_dst + panel * 32;
        const bool aligned_ep = !((reinterpret_cast<uintptr_t>(r_row0) | reinterpret_cast<uintptr_t>(d_row0)
                                   | (c.out_stride * 4)) & 127);
        const bool do_stats = h.epilogue_stats;
        HVX_Vector *__restrict psq = g_hmx2_part_sq[part];
        if (aligned_ep) {
#if !defined(FTT_HMX2_PLAIN_STORE)
            const bool ep_nt = (h.epilogue_dst != h.epilogue_res)
                               && (uint64_t(c.rows) * uint64_t(c.panels) * 128u > 2u * 1024u * 1024u);
            if (ep_nt) {
                const HVX_VectorPred q_all = hvx_pred_all_true();
                for (int v = 0; v < full_v; ++v) {
                    const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
                    const int64_t r0 = r_base + 2 * v;
                    const float *__restrict rp0 = r_row0 + r0 * c.out_stride;
                    float *__restrict dp0 = d_row0 + r0 * c.out_stride;
                    const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pair), *reinterpret_cast<const HVX_Vector *>(rp0));
                    const HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(pair), *reinterpret_cast<const HVX_Vector *>(rp0 + c.out_stride));
                    hvx_store_nt_aligned(dp0, s0, q_all);
                    hvx_store_nt_aligned(dp0 + c.out_stride, s1, q_all);
                    if (do_stats) {
                        psq[r0] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0], Q6_Vqf32_vmpy_VsfVsf(s0, s0));
                        psq[r0 + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0 + 1], Q6_Vqf32_vmpy_VsfVsf(s1, s1));
                    }
                }
                if (rem > 0 && rem < 32 && (rem & 1)) {
                    const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[full_v]);
                    const int64_t r0 = r_base + 2 * full_v;
                    const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pair), *reinterpret_cast<const HVX_Vector *>(r_row0 + r0 * c.out_stride));
                    hvx_store_nt_aligned(d_row0 + r0 * c.out_stride, s0, q_all);
                    if (do_stats) psq[r0] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0], Q6_Vqf32_vmpy_VsfVsf(s0, s0));
                }
                return;
            }
#endif
            for (int v = 0; v < full_v; ++v) {
                const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
                const int64_t r0 = r_base + 2 * v;
                const float *__restrict rp0 = r_row0 + r0 * c.out_stride;
                float *__restrict dp0 = d_row0 + r0 * c.out_stride;
                const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pair), *reinterpret_cast<const HVX_Vector *>(rp0));
                const HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(pair), *reinterpret_cast<const HVX_Vector *>(rp0 + c.out_stride));
                *reinterpret_cast<HVX_Vector *>(dp0) = s0;
                *reinterpret_cast<HVX_Vector *>(dp0 + c.out_stride) = s1;
                if (do_stats) {
                    psq[r0] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0], Q6_Vqf32_vmpy_VsfVsf(s0, s0));
                    psq[r0 + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0 + 1], Q6_Vqf32_vmpy_VsfVsf(s1, s1));
                }
            }
            if (rem > 0 && rem < 32 && (rem & 1)) {
                const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[full_v]);
                const int64_t r0 = r_base + 2 * full_v;
                const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pair), *reinterpret_cast<const HVX_Vector *>(r_row0 + r0 * c.out_stride));
                *reinterpret_cast<HVX_Vector *>(d_row0 + r0 * c.out_stride) = s0;
                if (do_stats) psq[r0] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0], Q6_Vqf32_vmpy_VsfVsf(s0, s0));
            }
        } else {
            for (int v = 0; v < full_v; ++v) {
                const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
                const int64_t r0 = r_base + 2 * v;
                const float *__restrict rp0 = r_row0 + r0 * c.out_stride;
                float *__restrict dp0 = d_row0 + r0 * c.out_stride;
                const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pair), *reinterpret_cast<const HVX_UVector *>(rp0));
                const HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_V_hi_W(pair), *reinterpret_cast<const HVX_UVector *>(rp0 + c.out_stride));
                *reinterpret_cast<HVX_UVector *>(dp0) = s0;
                *reinterpret_cast<HVX_UVector *>(dp0 + c.out_stride) = s1;
                if (do_stats) {
                    psq[r0] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0], Q6_Vqf32_vmpy_VsfVsf(s0, s0));
                    psq[r0 + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0 + 1], Q6_Vqf32_vmpy_VsfVsf(s1, s1));
                }
            }
            if (rem > 0 && rem < 32 && (rem & 1)) {
                const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[full_v]);
                const int64_t r0 = r_base + 2 * full_v;
                const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(pair), *reinterpret_cast<const HVX_UVector *>(r_row0 + r0 * c.out_stride));
                *reinterpret_cast<HVX_UVector *>(d_row0 + r0 * c.out_stride) = s0;
                if (do_stats) psq[r0] = Q6_Vqf32_vadd_Vqf32Vqf32(psq[r0], Q6_Vqf32_vmpy_VsfVsf(s0, s0));
            }
        }
        return;
    }
    float *const row0 = c.panel_out ? c.panel_out[panel] : c.out + panel * 32;
    // Size-aware aligned stores: <= 2 MB outputs (proj_out, shared_down) stay L2-hot via plain aligned stores;
    // > 2 MB outputs (proj_qkv, proj_gdn_gates_z) use NT stores to avoid 4-8 MB DDR RFO thrashing L2!
    const bool aligned_ok = !((reinterpret_cast<uintptr_t>(row0) | (c.out_stride * 4)) & 127);
    if (aligned_ok) {
#if !defined(FTT_HMX2_PLAIN_STORE)
        const bool use_nt = (uint64_t(c.rows) * uint64_t(c.panels) * 128u > 2u * 1024u * 1024u);
        if (use_nt) {
            const HVX_VectorPred q_all = hvx_pred_all_true();
            for (int v = 0; v < full_v; ++v) {
                const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
                float *d0 = row0 + (r_base + 2 * v) * c.out_stride;
                hvx_store_nt_aligned(d0, Q6_V_lo_W(pair), q_all);
                hvx_store_nt_aligned(d0 + c.out_stride, Q6_V_hi_W(pair), q_all);
            }
            if (rem > 0 && rem < 32 && (rem & 1)) {
                const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[full_v]);
                hvx_store_nt_aligned(row0 + (r_base + 2 * full_v) * c.out_stride, Q6_V_lo_W(pair), q_all);
            }
            return;
        }
#endif
        for (int v = 0; v < full_v; ++v) {
            const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
            float *d0 = row0 + (r_base + 2 * v) * c.out_stride;
            *reinterpret_cast<HVX_Vector *>(d0) = Q6_V_lo_W(pair);
            *reinterpret_cast<HVX_Vector *>(d0 + c.out_stride) = Q6_V_hi_W(pair);
        }
        if (rem > 0 && rem < 32 && (rem & 1)) {
            const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[full_v]);
            *reinterpret_cast<HVX_Vector *>(row0 + (r_base + 2 * full_v) * c.out_stride) = Q6_V_lo_W(pair);
        }
        return;
    }
    for (int v = 0; v < full_v; ++v) {
        const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[v]);
        float *d0 = row0 + (r_base + 2 * v) * c.out_stride;
        *reinterpret_cast<HVX_UVector *>(d0) = Q6_V_lo_W(pair);
        *reinterpret_cast<HVX_UVector *>(d0 + c.out_stride) = Q6_V_hi_W(pair);
    }
    if (rem > 0 && rem < 32 && (rem & 1)) {
        const HVX_VectorPair pair = Q6_Wsf_vcvt_Vhf(tile[full_v]);
        *reinterpret_cast<HVX_UVector *>(row0 + (r_base + 2 * full_v) * c.out_stride) = Q6_V_lo_W(pair);
    }
}

// Store the next ring tile if one is waiting; whether there was work.
__attribute__((noinline)) inline bool hmx2_help(hmx2_call &h, unsigned part) {
    unsigned t = __atomic_load_n(&h.claim, __ATOMIC_ACQUIRE);
    if (t >= __atomic_load_n(&h.ready, __ATOMIC_ACQUIRE)) return false;
    if (!__atomic_compare_exchange_n(&h.claim, &t, t + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return true;
    FTT_ROWS_TICK(_out_t);
    hmx2_store(h, t, part);
    FTT_ROWS_ADD(6, _out_t);
    __atomic_store_n(&h.busy[t % h.ring_tiles], 0, __ATOMIC_RELEASE);
    __atomic_fetch_add(&h.stored, 1u, __ATOMIC_ACQ_REL);
    return true;
}
inline void hmx2_drain(hmx2_call &h, unsigned part) {
    while (__atomic_load_n(&h.stored, __ATOMIC_ACQUIRE) < h.tasks)
        if (!hmx2_help(h, part)) hmx2_spin();
}

// Activation tiles [begin, end) of row_tiles x k_tiles (part `part` of pool_parts contiguous ranges).
// When M >= 128 and exclusive per-part VTCM scratch fits a 2-deep row-pair UDMA buffer, streams FP32
// activation rows via L2-coherent UDMA (140+ GB/s) instead of strided L2fetch (~30 GB/s), bit-exact!
inline void hmx2_pack(hmx2_call &h, unsigned part) {
    const hmx_call &c = *h.c;
    const uint64_t row_bytes = uint64_t(c.k) * sizeof(float);
    if (c.rows >= 128 && (c.rows & 31) == 0 && c.k >= 1024 && (row_bytes & 127u) == 0) {
        const uint64_t chunk_bytes_w = uint64_t(h.chunk) * hmx_tile_bytes;
        unsigned char *const stage = (part == 0)
            ? (c.vtcm + h.ring_offset)
            : (c.vtcm + h.slot_offset[part - 1]);
        const uint64_t stage_bytes = (part == 0)
            ? (uint64_t(h.ring_tiles) * hmx_tile_bytes)
            : (uint64_t(h.buffers) * chunk_bytes_w);
        // Find largest k_chunk (in floats, multiple of 32) such that 2 buffers * 2 rows * k_chunk*4 <= stage_bytes
        // and k_chunk*4 <= 0xffff and c.k % k_chunk == 0.
        int64_t k_chunk = c.k;
        while ((uint64_t(k_chunk) * 4ull > 0xffffu || uint64_t(k_chunk) * 16ull > stage_bytes) && (k_chunk % 64) == 0)
            k_chunk >>= 1;
        if (k_chunk >= 256 && (c.k % k_chunk) == 0 && uint64_t(k_chunk) * 4ull <= 0xffffu
            && uint64_t(k_chunk) * 16ull <= stage_bytes) {
            const int64_t n_pairs = c.rows / 2;
            const int64_t p0 = n_pairs * part / pool_parts, p1 = n_pairs * (part + 1) / pool_parts;
            const int64_t k_splits = c.k / k_chunk;
            const int64_t total_items = (p1 - p0) * k_splits;
            if (total_items > 0) {
                const uint64_t kb = uint64_t(k_chunk) * sizeof(float);
                const int kt_chunk = int(k_chunk / 32);
                unsigned char *const buf_a[2] = {stage, stage + 2ull * kb};
                unsigned char *const buf_b[2] = {stage + kb, stage + 3ull * kb};
                udma_ring &ring = g_udma_rings[part];
                udma_descriptor *da[2] = {nullptr, nullptr};
                udma_descriptor *db[2] = {nullptr, nullptr};
                auto push_item = [&](int64_t item, unsigned b) {
                    const int64_t pr = p0 + item / k_splits;
                    const int64_t ks = item % k_splits;
                    const int64_t k_off = ks * k_chunk;
                    da[b] = udma_push_l2(ring, c.row_source[2 * pr] + k_off, buf_a[b], unsigned(kb));
                    db[b] = udma_push_l2(ring, c.row_source[2 * pr + 1] + k_off, buf_b[b], unsigned(kb));
                };
                push_item(0, 0);
                unsigned b = 0;
                for (int64_t item = 0; item < total_items; ++item, b ^= 1u) {
                    if (item + 1 < total_items) push_item(item + 1, b ^ 1u);
                    udma_wait(da[b]);
                    udma_wait(db[b]);
                    const int64_t pr = p0 + item / k_splits;
                    const int64_t ks = item % k_splits;
                    const int64_t rt = pr >> 4;
                    const int pp = int(pr & 15);
                    const int64_t kt0 = ks * kt_chunk;
                    const HVX_Vector *const __restrict va = reinterpret_cast<const HVX_Vector *>(buf_a[b]);
                    const HVX_Vector *const __restrict vb = reinterpret_cast<const HVX_Vector *>(buf_b[b]);
                    unsigned char *tile_base = c.vtcm + c.activation_offset
                        + (rt * c.k_tiles + kt0) * hmx_tile_bytes + size_t(pp) * 128u;
                    for (int kt = 0; kt < kt_chunk; ++kt) {
                        *reinterpret_cast<HVX_Vector *>(tile_base + size_t(kt) * hmx_tile_bytes) =
                            Q6_Vhf_vcvt_VsfVsf(va[kt], vb[kt]);
                    }
                }
            }
            __atomic_fetch_add(&h.packed, 1u, __ATOMIC_ACQ_REL);
            return;
        }
    }
    const int64_t n = c.row_tiles * c.k_tiles, begin = n * part / pool_parts, end = n * (part + 1) / pool_parts;
    int64_t t = begin;
    while (t < end) {
        const int64_t rt = t / c.k_tiles, kt = t % c.k_tiles;
        const int64_t r0 = rt * 32, rows = c.rows - r0 < 32 ? c.rows - r0 : 32;
        if (((t - begin) & 7) == 0 && t + 8 < end) {  // prefetch next eight tiles into L2
            const int64_t ahead = t + 8, art = ahead / c.k_tiles, akt = ahead % c.k_tiles;
            const int64_t ar0 = art * 32, arows = c.rows - ar0 < 32 ? c.rows - ar0 : 32;
            const int64_t awidth = (c.k_tiles - akt < 8 ? c.k_tiles - akt : 8) * 128;
            if (arows > 1) {
                const auto *first = reinterpret_cast<const char *>(c.row_source[ar0]);
                const int64_t stride = reinterpret_cast<const char *>(c.row_source[ar0 + 1]) - first;
                if (stride > 0 && stride <= 0xffff && awidth <= 0xffff
                    && reinterpret_cast<const char *>(c.row_source[ar0 + arows - 1]) - first == (arows - 1) * stride)
                    Q6_l2fetch_AP(const_cast<float *>(c.row_source[ar0] + akt * 32),
                                  (uint64_t(stride) << 32) | (uint64_t(awidth) << 16) | uint64_t(arows));
            }
        }
        if (rows == 32 && kt + 4 <= c.k_tiles && t + 4 <= end) {
            auto *t0 = reinterpret_cast<HVX_Vector *>(c.vtcm + c.activation_offset + (t + 0) * hmx_tile_bytes);
            auto *t1 = reinterpret_cast<HVX_Vector *>(c.vtcm + c.activation_offset + (t + 1) * hmx_tile_bytes);
            auto *t2 = reinterpret_cast<HVX_Vector *>(c.vtcm + c.activation_offset + (t + 2) * hmx_tile_bytes);
            auto *t3 = reinterpret_cast<HVX_Vector *>(c.vtcm + c.activation_offset + (t + 3) * hmx_tile_bytes);
            const int64_t base_k = kt * 32;
            for (int p = 0; p < 16; ++p) {
                const float *__restrict sa = c.row_source[r0 + 2 * p] + base_k;
                const float *__restrict sb = c.row_source[r0 + 2 * p + 1] + base_k;
                t0[p] = Q6_Vhf_vcvt_VsfVsf(*reinterpret_cast<const HVX_UVector *>(sa + 0),  *reinterpret_cast<const HVX_UVector *>(sb + 0));
                t1[p] = Q6_Vhf_vcvt_VsfVsf(*reinterpret_cast<const HVX_UVector *>(sa + 32), *reinterpret_cast<const HVX_UVector *>(sb + 32));
                t2[p] = Q6_Vhf_vcvt_VsfVsf(*reinterpret_cast<const HVX_UVector *>(sa + 64), *reinterpret_cast<const HVX_UVector *>(sb + 64));
                t3[p] = Q6_Vhf_vcvt_VsfVsf(*reinterpret_cast<const HVX_UVector *>(sa + 96), *reinterpret_cast<const HVX_UVector *>(sb + 96));
            }
            t += 4;
            continue;
        }
        hmx_pack_tile(c, rt, kt, c.vtcm + c.activation_offset + t * hmx_tile_bytes);
        ++t;
    }
    __atomic_fetch_add(&h.packed, 1u, __ATOMIC_ACQ_REL);
}

inline void hmx2_produce(hmx2_call &h, unsigned w) {
    if (!h.external_act) hmx2_pack(h, w + 1);
    hmx2_producer &self = h.producers[w];
    const uint64_t chunk_bytes = uint64_t(h.chunk) * hmx_tile_bytes;
    const uint32_t pair_rows = uint32_t(h.chunk / h.c->unit_tiles);  // weight units per chunk
    const uint64_t pair_bytes = uint64_t(h.c->unit_bytes);
#if !defined(FTT_HMX2_NO_UDMA)
    if (h.udma) {  // chunks w, w + producers, ... by UDMA into the stage, dequantized from VTCM
        udma_ring &ring = g_udma_rings[w + 1];
        unsigned char *const stage = h.c->vtcm + h.udma_offset[w];
        const uint32_t unit_bytes = uint32_t(pair_rows * pair_bytes);
        const int64_t n = w < h.total ? (h.total - w + hmx2_producers - 1) / hmx2_producers : 0;
        const unsigned inf = h.u_inflight;
        udma_descriptor *pending[udma_in_flight];
        for (int64_t i = 0; i < n && i < int64_t(inf); ++i)
            pending[i] = udma_push(ring, hmx2_chunk_source(h, w + i * hmx2_producers), stage + i * unit_bytes, unit_bytes);
        for (int64_t i = 0; i < n; ++i) {
            const unsigned index = unsigned(i);
            while (index >= __atomic_load_n(&self.consumed, __ATOMIC_ACQUIRE) + h.buffers)
                if (!hmx2_help(h, w + 1)) hmx2_spin();
            unsigned char *const buffer = stage + (i % inf) * unit_bytes;
            udma_wait(pending[i % inf]);
            FTT_ROWS_TICK(_dq_t);
            hmx2_dequantize(*h.c, buffer, pair_rows, h.c->vtcm + h.slot_offset[w] + (index % h.buffers) * chunk_bytes);
            FTT_ROWS_ADD(7, _dq_t);
            if (i + int64_t(inf) < n)
                pending[i % inf] =
                    udma_push(ring, hmx2_chunk_source(h, w + (i + int64_t(inf)) * hmx2_producers), buffer, unit_bytes);
            __atomic_store_n(&self.produced, index + 1, __ATOMIC_RELEASE);
        }
        hmx2_drain(h, w + 1);
        return;
    }
#endif
    unsigned index = 0;
    if (w < h.total) {
        const unsigned char *first = hmx2_chunk_source(h, w);
        Q6_l2fetch_AP(const_cast<unsigned char *>(first), (pair_bytes << 32) | (pair_bytes << 16) | pair_rows);
    }
    for (int64_t g = w; g < h.total; g += hmx2_producers, ++index) {
        if (g + hmx2_producers < h.total)
            Q6_l2fetch_AP(const_cast<unsigned char *>(hmx2_chunk_source(h, g + hmx2_producers)),
                          (pair_bytes << 32) | (pair_bytes << 16) | pair_rows);
        while (index >= __atomic_load_n(&self.consumed, __ATOMIC_ACQUIRE) + h.buffers)
            if (!hmx2_help(h, w + 1)) hmx2_spin();
#if !defined(FTT_HMX_ABLATE) || (FTT_HMX_ABLATE != 1 && FTT_HMX_ABLATE != 3)
        FTT_ROWS_TICK(_dq_t);
        hmx2_dequantize(*h.c, hmx2_chunk_source(h, g), pair_rows,
                        h.c->vtcm + h.slot_offset[w] + (index % h.buffers) * chunk_bytes);
        FTT_ROWS_ADD(7, _dq_t);
#endif
        __atomic_store_n(&self.produced, index + 1, __ATOMIC_RELEASE);
    }
    hmx2_drain(h, w + 1);
}

inline void hmx2_consume(hmx2_call &h) {
    hmx_call &c = *h.c;
    if (!h.external_act) hmx2_pack(h, 0);
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    while (!h.external_act && __atomic_load_n(&h.packed, __ATOMIC_ACQUIRE) < pool_parts) hmx2_spin();
    if (!hmx_lock()) __builtin_trap();
    if (hexkl_micro_hmx_setup_acc_read_f16(c.vtcm, 0)) __builtin_trap();
    const uint64_t chunk_bytes = uint64_t(h.chunk) * hmx_tile_bytes;
    uint32_t weights[hmx2_max_row_tiles > 16 ? hmx2_max_row_tiles : 16];
    int64_t pending = -1;  // the ring tile read last, published after the next products are issued
    int64_t pending_rel_g0 = 0, pending_rel_g1 = 0;  // weight chunks released once pending's probe completes
    auto publish = [&](int64_t t) {
        const unsigned slot = unsigned(t % h.ring_tiles);
        const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(c.vtcm + h.ring_offset + slot * hmx_tile_bytes);
        (void)probe;
        if (pending_rel_g0 < pending_rel_g1) {
            for (int64_t k = pending_rel_g0; k < pending_rel_g1; ++k)
                __atomic_store_n(&h.producers[k % hmx2_producers].consumed, unsigned(k / hmx2_producers) + 1, __ATOMIC_RELEASE);
            pending_rel_g0 = pending_rel_g1 = 0;
        }
        __atomic_store_n(&h.busy[slot], 1, __ATOMIC_RELAXED);
        __atomic_store_n(&h.ready, unsigned(t + 1), __ATOMIC_RELEASE);
    };
    int64_t g = 0;
    for (int64_t p = 0; p < c.panels; ++p) {
        for (int64_t rt = 0; rt < c.row_tiles; ++rt) {
            // Overlap epilogue residual prefetch with HMX compute (up to 255 rows per 2D l2fetch!) so
            // hmx2_store hits L2 instead of stalling on 32 cold DDR page opens per tile.
            if (h.epilogue_dst && (rt & 7) == 0 && c.out_stride * 4 <= 0xffff) {
                const int64_t r_pf = rt * 32;
                int64_t n_pf = c.rows - r_pf;
                if (n_pf > 255) n_pf = 255;
                if (n_pf > 0)
                    Q6_l2fetch_AP(const_cast<float *>(h.epilogue_res + p * 32 + r_pf * c.out_stride),
                                  (uint64_t(c.out_stride * 4) << 32) | (128ull << 16) | uint64_t(n_pf));
            }
            hexkl_micro_hmx_acc_clear_f16();
            const uint32_t x = c.activation_offset + uint32_t(rt * c.k_tiles) * hmx_tile_bytes;
            for (int64_t j = 0; j < h.chunks; ++j) {
                if (rt == 0) {
                    const unsigned w = unsigned(g % hmx2_producers), index = unsigned(g / hmx2_producers);
#if defined(FTT_HEXAGON_ROWS_PROFILE)
                    const unsigned long long _wait_t = HAP_perf_get_qtimer_count();
#endif
                    while (__atomic_load_n(&h.producers[w].produced, __ATOMIC_ACQUIRE) <= index) {
                        if (pending >= 0) { publish(pending); pending = -1; }
                        if (!c.base_b) {
                            if (!hmx2_help(h, 0)) hmx2_spin();
                        } else {
                            hmx2_spin();
                        }
                    }
#if defined(FTT_HEXAGON_ROWS_PROFILE)
                    g_rows_profile[3][0] += HAP_perf_get_qtimer_count() - _wait_t;
                    g_rows_profile[3][1] += 1;
#endif
                    weights[j] = h.slot_offset[w] + uint32_t((index % h.buffers) * chunk_bytes);
                    ++g;
                }
                hmx_deep_mm(c.vtcm + x + uint32_t(j * h.chunk) * hmx_tile_bytes, c.vtcm + weights[j], unsigned(h.chunk));
            }
            if (pending >= 0) { publish(pending); pending = -1; }
            const int64_t t = p * c.row_tiles + rt;
            const unsigned slot = unsigned(t % h.ring_tiles);
            while (__atomic_load_n(&h.busy[slot], __ATOMIC_ACQUIRE)) {
                if (!c.base_b) {
                    if (pending >= 0) { publish(pending); pending = -1; }
                    if (!hmx2_help(h, 0)) hmx2_spin();
                } else {
                    hmx2_spin();
                }
            }
            if (hexkl_micro_hmx_acc_read_f16(c.vtcm, 0, h.ring_offset + slot * hmx_tile_bytes)) __builtin_trap();
            if (rt + 1 == c.row_tiles) {  // release after pending tile's HVX probe guarantees HMX finished reading weights
                pending_rel_g0 = g - h.chunks;
                pending_rel_g1 = g;
            }
            pending = t;
        }
    }
    if (pending >= 0) { publish(pending); pending = -1; }
    hmx_unlock();
    hmx2_drain(h, 0);
    if (hvx_locked) qurt_hvx_unlock();
}

template <int64_t K, int64_t M, int Format = 0, class SourceAt>
inline bool hmx2_rows_run(SourceAt source_at, const unsigned char *base, const unsigned char *base_b, int64_t rows,
                          float *out, int64_t out_stride, float *const *panel_out) {
    // Format 0: Q8_0 tile pairs; else 1 + a K-quant encoding (kquant_hvx.h units).
    constexpr kq_encoding kq_f = Format ? static_cast<kq_encoding>(Format - 1) : kq_encoding::q4_k;
    constexpr int64_t unit_tiles = Format ? kq_format<kq_f>::unit_tiles : 2;
    constexpr int64_t unit_bytes = Format ? kq_format<kq_f>::unit_bytes : q8_0_pair_bytes;
    static_assert(K % (32 * unit_tiles) == 0, "panel weight units");
#if defined(FTT_HEXAGON_ROWS_PROFILE)
    unsigned long long _rows_t = HAP_perf_get_qtimer_count();
#endif
    constexpr int64_t k_tiles = K / 32, row_tiles = (M + 31) / 32;
    static_assert(row_tiles <= hmx2_max_row_tiles, "row tiles");
    // K in equal chunks of <= 32 tiles, whole weight units each (Q8_0 pairs: 80 tiles are 4 x 20).
    constexpr int64_t chunks = [] {
        int64_t n = (k_tiles + 31) / 32;
        while (k_tiles % n || (k_tiles / n) % unit_tiles) ++n;
        return n;
    }();
    constexpr int64_t chunk = k_tiles / chunks;
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    // A GLU output handed over (this run consumes it) or to hand over (this GLU run produces it).
    act_handoff_t &ho = g_act_handoff;
    const bool consume_armed = ho.consume, produce_armed = ho.produce;
    ho.consume = ho.produce = false;
    hmx_epilogue_t &ep = g_hmx_epilogue;
    const bool use_ep = ep.armed && !base_b && !panel_out && ep.mm_out == out && ep.rows == M && ep.cols == rows
                        && out_stride == rows && (!ep.row_stats || (M <= 2048 && rows / q8_0_panel_rows <= 256));
    const float *const ep_res = use_ep ? ep.residual : nullptr;
    float *const ep_dst = use_ep ? ep.dst : nullptr;
    // Row square sums in the epilogue are accumulated per pool part, and tiles go to parts by a CAS race
    // (hmx2_help), so the fp32 summation order changed from launch to launch: prefill was not run-to-run
    // deterministic. By default the norm computes its own sums (one thread per row, fixed order) instead;
    // measured cost on v73 (Qwen3.5-4B, 256 rows) is within noise. FTT_HMX2_FUSED_ROW_STATS restores fusion.
#if defined(FTT_HMX2_FUSED_ROW_STATS)
    const bool ep_stats = use_ep && ep.row_stats;
#else
    const bool ep_stats = false;
#endif
    ep.armed = false;
    ep.consumed = false;
    bool external = false;
#if !defined(FTT_NO_ACT_HANDOFF)
    if (consume_armed && ho.valid && ho.rows == M && ho.width == K && M > 64) {
        external = true;
        for (int64_t m = 0; external && m < M; ++m) external = source_at(m) == ho.out + m * ho.out_stride;
    }
#endif
    const uint32_t external_offset = external ? ho.offset : 0;
    if (!external) ho.valid = false;  // this run's VTCM layout covers it (a consumer stays below it)
    const uint64_t activation_bytes = external ? 0 : uint64_t(row_tiles) * k_tiles * hmx_tile_bytes;
    const unsigned ring_tiles = unsigned(hmx2_ring_panels * row_tiles);
    const uint64_t ring_offset = config + activation_bytes;
    const uint64_t fixed = (ring_offset + uint64_t(ring_tiles) * hmx_tile_bytes + 2047) & ~uint64_t(2047);
    const uint64_t chunk_bytes = uint64_t(chunk) * hmx_tile_bytes;
    const uint64_t min_need_bufs = uint64_t((chunks + hmx2_producers - 1 + hmx2_producers - 1) / hmx2_producers);
    if (fixed + hmx2_producers * chunk_bytes * (min_need_bufs < 2 ? 2 : min_need_bufs) > hmx_vtcm_bytes) {
        if constexpr (M > 256) {
            if (!panel_out) {
                constexpr int64_t M0 = M / 2;
                constexpr int64_t M1 = M - M0;
                float stats0[M0];
                if (use_ep) {
                    ep = {true, false, ep_stats, out, ep_res, ep_dst, M0, rows};
                }
                if (!hmx2_rows_run<K, M0, Format>(source_at, base, base_b, rows, out, out_stride, nullptr))
                    return false;
                if (use_ep && ep_stats) {
                    for (int64_t r = 0; r < M0; ++r) stats0[r] = g_row_stats[r];
                }
                if (use_ep) {
                    ep = {true, false, ep_stats, out + M0 * out_stride, ep_res + M0 * out_stride, ep_dst + M0 * out_stride, M1, rows};
                }
                auto src1 = [&](int64_t m) { return source_at(M0 + m); };
                if (!hmx2_rows_run<K, M1, Format>(src1, base, base_b, rows, out + M0 * out_stride, out_stride, nullptr))
                    return false;
                if (use_ep) {
                    if (ep_stats) {
                        for (int64_t r = M1 - 1; r >= 0; --r) g_row_stats[M0 + r] = g_row_stats[r];
                        for (int64_t r = 0; r < M0; ++r) g_row_stats[r] = stats0[r];
                        g_row_stats_board = {ep_dst, M, rows};
                    }
                    ep.dst = ep_dst;
                    ep.consumed = true;
                }
                ho.valid = false;
                return true;
            }
        }
        return false;
    }
#ifndef FTT_HMX2_UDMA_ROWS
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
// On v79/v81, UDMA streams DDR weights at ~129 GB/s vs ~31 GB/s via L2 cache: keep UDMA active up to M=512.
#define FTT_HMX2_UDMA_ROWS 2048
#else
#define FTT_HMX2_UDMA_ROWS 64
#endif
#endif
    // Small chunks: a UDMA stage per producer below any handed-over activation tiles at the top of VTCM.
    // Adaptively step down u_inflight (udma_in_flight -> 2) when VTCM is tight under external activation handoff
    // (e.g. Qwen3.5-4B mlp_down K=9216 M=256) so both external handoff and UDMA succeed with enough ring buffers!
    const uint64_t vtcm_avail = external ? external_offset : hmx_vtcm_bytes;
    const uint64_t udma_unit = uint64_t(chunk / unit_tiles) * unit_bytes;
    const uint64_t min_ring_bufs = uint64_t((chunks + hmx2_producers - 1 + hmx2_producers - 1) / hmx2_producers);
    const uint64_t min_ring_bytes = hmx2_producers * chunk_bytes * (min_ring_bufs < 2 ? 2 : min_ring_bufs);
    unsigned u_inflight = 0;
    uint64_t udma_bytes = 0;
    bool udma = false;
#if !defined(FTT_HMX2_NO_UDMA)
    if (M <= FTT_HMX2_UDMA_ROWS && udma_unit <= 0xffff) {
        for (unsigned inf = udma_in_flight; inf >= 2; --inf) {
            const uint64_t ub = (uint64_t(hmx2_producers) * inf * udma_unit + 2047) & ~uint64_t(2047);
            if (fixed + ub + min_ring_bytes <= vtcm_avail) {
                u_inflight = inf;
                udma_bytes = ub;
                udma = true;
                break;
            }
        }
    }
#endif
    // The top of available VTCM: below external activations (if any) and below UDMA staging (if any).
    uint64_t top = vtcm_avail - (udma ? udma_bytes : 0);
    uint32_t handoff_offset = 0;
    int64_t handoff_k_tiles = 0;
#if !defined(FTT_NO_ACT_HANDOFF)
    if (produce_armed && base_b && !panel_out && rows % 32 == 0) {
        handoff_k_tiles = rows / 32;
        const uint64_t bytes = uint64_t(row_tiles) * handoff_k_tiles * hmx_tile_bytes;
        const uint64_t at = (top - bytes) & ~uint64_t(2047);
        const uint64_t min_bufs = uint64_t((chunks + hmx2_producers - 1 + hmx2_producers - 1) / hmx2_producers);
        const uint64_t need_bufs = min_bufs < 2 ? 2 : min_bufs;
        if (bytes < top && at >= fixed + hmx2_producers * need_bufs * chunk_bytes) {
            handoff_offset = uint32_t(at);
            top = at;
        }
    }
#endif
    if (fixed + hmx2_producers * chunk_bytes * ((chunks + hmx2_producers - 1) / hmx2_producers) > top) return false;
    int64_t buffers = int64_t((top - fixed) / (hmx2_producers * chunk_bytes));
#ifndef FTT_HMX2_BUFFERS
#define FTT_HMX2_BUFFERS 8
#endif
    if (buffers > FTT_HMX2_BUFFERS) buffers = FTT_HMX2_BUFFERS;
    if (buffers * int64_t(hmx2_producers) < chunks + hmx2_producers - 1) return false;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) __builtin_trap();
    bool prepared;
    if constexpr (Format == 0) prepared = prepare_q8_0(base, rows, K) && (!base_b || prepare_q8_0(base_b, rows, K));
    else prepared = prepare_kq<kq_f>(base, rows, K) && (!base_b || prepare_kq<kq_f>(base_b, rows, K));
    if (!prepared) { hmx_release(); return false; }
    FTT_ROWS_MARK(0);
    const float *sources[M];
    for (int64_t m = 0; m < M; ++m) sources[m] = source_at(m);
    hmx_call c{base, (base_b ? 2 : 1) * rows / q8_0_panel_rows, K, k_tiles, M, row_tiles, out_stride, sources, out, vtcm,
               external ? external_offset : config, uint32_t(ring_offset), 0, 0, base_b, nullptr, panel_out};
    if constexpr (Format != 0) {
        c.unit_tiles = unit_tiles;
        c.unit_bytes = unit_bytes;
        c.panel_bytes = kq_row_bytes<kq_f>(K) * 32;
        c.dequantize = &kq_dequantize_entry<kq_f>;
    }
    hmx2_call &h = g_hmx2;  // one call at a time (the pool serializes)
    memset(&h, 0, sizeof(h));
    h.external_act = external;
    h.handoff_offset = handoff_offset;
    h.handoff_k_tiles = handoff_k_tiles;
    h.epilogue_res = ep_res;
    h.epilogue_dst = ep_dst;
    h.epilogue_stats = ep_stats;
    h.c = &c;
    h.chunks = chunks;
    h.chunk = chunk;
    h.buffers = buffers;
    h.total = c.panels * chunks;
    h.ring_tiles = ring_tiles;
    h.tasks = unsigned(c.panels * row_tiles);
    h.ring_offset = uint32_t(ring_offset);
    for (unsigned w = 0; w < hmx2_producers; ++w) h.slot_offset[w] = uint32_t(fixed + w * buffers * chunk_bytes);
    h.udma = udma;
    h.u_inflight = u_inflight;
    for (unsigned w = 0; w < hmx2_producers; ++w)
        h.udma_offset[w] = uint32_t(vtcm_avail - udma_bytes + w * u_inflight * udma_unit);
    h.stage = g_hmx2_stage;
    FTT_ROWS_MARK(1);
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &h = *static_cast<hmx2_call *>(opaque);
        if (h.epilogue_stats) {
            HVX_Vector *__restrict psq = g_hmx2_part_sq[part];
            const int64_t m = h.c->rows;
            for (int64_t r = 0; r < m; ++r) psq[r] = Q6_V_vzero();
        }
        if (part == 0) hmx2_consume(h);
        else hmx2_produce(h, part - 1);
        if (h.epilogue_stats) {
            __atomic_fetch_add(&h.stats_done, 1u, __ATOMIC_ACQ_REL);
            while (__atomic_load_n(&h.stats_done, __ATOMIC_ACQUIRE) < parts) hmx2_spin();
            const int64_t m = h.c->rows;
            const int64_t r0 = m * part / parts, r1 = m * (part + 1) / parts;
            for (int64_t r = r0; r < r1; ++r) {
                HVX_Vector acc = g_hmx2_part_sq[0][r];
                for (unsigned p = 1; p < parts; ++p)
                    acc = Q6_Vqf32_vadd_Vqf32Vqf32(acc, g_hmx2_part_sq[p][r]);
                g_row_stats[r] = hmx_hsum_sf(Q6_Vsf_equals_Vqf32(acc));
            }
        }
    }, &h);
    FTT_ROWS_MARK(2);
    if (use_ep) {
        if (ep_stats) {
            g_row_stats_board = {ep_dst, M, rows};
        }
        ep.dst = ep_dst;
        ep.consumed = true;
    }
    if (handoff_offset) {  // the output tiles are in VTCM for the next projection
        ho.valid = true;
        ho.out = out;
        ho.out_stride = out_stride;
        ho.rows = M;
        ho.width = rows;
        ho.offset = handoff_offset;
    }
    hmx_release();
    return true;
}
#endif

#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
}  // namespace hexagon
}  // namespace ftt
#include <ftt/arch/hexagon/hmx_w8a8.h>
namespace ftt {
namespace hexagon {
#endif

// Fast HVX batch path for small-N Q8_0 GEMM (1 <= rows < 32, K % 128 == 0, e.g. Qwen4 hc_*_inject 4x8192):
// decodes the tiny weight matrix (e.g. 128 KiB) once on HVX into L2-resident FP32, then streams M rows across
// all 8 HVX threads with 4-way register-blocked qf32 FMAs (eliminating 80x/chunk scalar dot_fp16_hmx).
inline float q8_0_hvx_reduce_qf32(HVX_Vector a) {
    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 64));
    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 32));
    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 16));
    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 8));
    a = Q6_Vqf32_vadd_Vqf32Vqf32(a, Q6_V_vror_VR(a, 4));
    const int32_t bits = Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(a), 0);
    float res;
    memcpy(&res, &bits, 4);
    return res;
}

template <int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool q8_0_hvx_rows_small(SourceAt source_at, RowAt row_at, Active active, int64_t capacity, float *out,
                                int64_t stride, float *const *panel_out) {
    if constexpr (!std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(source_at(0))>>, float>
                  || (K % 128) != 0) {
        (void)source_at; (void)row_at; (void)active; (void)capacity; (void)out; (void)stride; (void)panel_out;
        return false;
    } else {
        if (panel_out || capacity <= 0 || capacity >= q8_0_panel_rows) return false;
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
        if constexpr (M == 1) {
            if (small_rows == 4) {
                const float *const x = source_at(0);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                hmx_w8a8::ddr_bypass_ensure_hvx_readable(x, uint64_t(K) * sizeof(float));
#endif
                g_act_handoff.consume = false;
                const int64_t row_bytes = q8_0_row_bytes(K);
                const int64_t n_blocks = K / 32;
                const int64_t mid_b = (n_blocks / 2) & ~int64_t(3);
                alignas(64) float part_acc[4][2] = {};
                auto dec_fn = [&](unsigned part, unsigned parts) {
                    alignas(128) unsigned char qbuf[128];
                    auto dot_range = [&](int64_t r, int64_t b0, int64_t b1) -> float {
                        const unsigned char *const row = base + r * row_bytes;
                        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
                        for (int64_t b = b0; b < b1; b += 4) {
                            _Float16 h0, h1, h2, h3;
                            const unsigned char *p0 = row + (b + 0) * 34;
                            const unsigned char *p1 = row + (b + 1) * 34;
                            const unsigned char *p2 = row + (b + 2) * 34;
                            const unsigned char *p3 = row + (b + 3) * 34;
                            memcpy(&h0, p0, 2); memcpy(qbuf +  0, p0 + 2, 32);
                            memcpy(&h1, p1, 2); memcpy(qbuf + 32, p1 + 2, 32);
                            memcpy(&h2, p2, 2); memcpy(qbuf + 64, p2 + 2, 32);
                            memcpy(&h3, p3, 2); memcpy(qbuf + 96, p3 + 2, 32);
                            const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(*reinterpret_cast<const HVX_Vector *>(qbuf));
                            const HVX_VectorPair w32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(w16));
                            const HVX_VectorPair w32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(w16));
                            const float *const xb = x + b * 32;
                            const HVX_Vector w0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_01)), hvx_f32(static_cast<float>(h0)));
                            const HVX_Vector w1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_01)), hvx_f32(static_cast<float>(h1)));
                            const HVX_Vector w2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_23)), hvx_f32(static_cast<float>(h2)));
                            const HVX_Vector w3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_23)), hvx_f32(static_cast<float>(h3)));
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(xb +  0), w0));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(xb + 32), w1));
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(xb + 64), w2));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(*reinterpret_cast<const HVX_UVector *>(xb + 96), w3));
                        }
                        return q8_0_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1));
                    };
                    if (parts >= 8u) {
                        if (part >= 8u) return;
                        const int64_t r = part >> 1;
                        const int64_t h = part & 1;
                        part_acc[r][h] = dot_range(r, h ? mid_b : 0, h ? n_blocks : mid_b);
                    } else {
                        const int64_t r0 = 4 * part / parts, r1 = 4 * (part + 1) / parts;
                        for (int64_t r = r0; r < r1; ++r) {
                            part_acc[r][0] = dot_range(r, 0, n_blocks);
                            part_acc[r][1] = 0.0f;
                        }
                    }
                };
                parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(dec_fn) *>(o))(p, ps); }, &dec_fn);
                out[0] = part_acc[0][0] + part_acc[0][1];
                out[1] = part_acc[1][0] + part_acc[1][1];
                out[2] = part_acc[2][0] + part_acc[2][1];
                out[3] = part_acc[3][0] + part_acc[3][1];
                return true;
            }
        }
        bool x_fp16 = false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        {
            const float *const s0 = source_at(0);
            if (M >= 32 && source_at(M - 1) == s0 + (M - 1) * K && hmx_w8a8::fp16_buf_is(s0, M, K))
                x_fp16 = true;
        }
#endif
        const uint64_t w_bytes = uint64_t(small_rows) * uint64_t(K) * sizeof(float);
        const uint64_t x_row_bytes = uint64_t(K) * (x_fp16 ? sizeof(_Float16) : sizeof(float));
        constexpr unsigned n_udma_buf = 3;
        unsigned char *const vtcm = (small_rows == 4 && M >= 32 && x_row_bytes <= 0xffffu
            && w_bytes + uint64_t(pool_parts) * n_udma_buf * x_row_bytes <= q8_0_vtcm_bytes)
            ? q8_0_vtcm() : nullptr;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
        const bool use_v81_hf_dot = (vtcm != nullptr) && (small_rows == 4) && x_fp16;
#else
        constexpr bool use_v81_hf_dot = false;
#endif
        float *w_f32 = nullptr;
        alignas(64) float w_row_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        if (vtcm) {
            w_f32 = reinterpret_cast<float *>(vtcm);
        } else {
            static unsigned char *w_raw = nullptr;
            static int64_t w_cap = 0;
            const int64_t need = small_rows * K;
            if (need > w_cap) {
                unsigned char *p = static_cast<unsigned char *>(malloc(static_cast<size_t>(need) * sizeof(float) + 128));
                if (!p) return false;
                free(w_raw);
                w_raw = p;
                w_cap = need;
            }
            w_f32 = reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(w_raw) + 127u) & ~uintptr_t(127u));
        }
        const int64_t row_bytes = q8_0_row_bytes(K);
        const int64_t n_blocks = K / 32;
        if (use_v81_hf_dot) {
            // Per-row normalized FP16 weights in VTCM (64 KB total, zero subnormal underflow even for w ~ 1e-4)
            // -> enables 4x-faster v81 Q6_Wsf_vmpyacc_WsfVhfVhf dot directly on FP16 activations!
            _Float16 *const w_hf = reinterpret_cast<_Float16 *>(vtcm);
            parallel_for(small_rows, [&](int64_t r0, int64_t r1) {
                alignas(128) unsigned char qbuf[128];
                for (int64_t r = r0; r < r1; ++r) {
                    const unsigned char *row = base + r * row_bytes;
                    float max_d = 0.0f;
                    for (int64_t b = 0; b < n_blocks; ++b) {
                        _Float16 hd;
                        memcpy(&hd, row + b * 34, 2);
                        const float ad = fabsf(static_cast<float>(hd));
                        if (ad > max_d) max_d = ad;
                    }
                    const float row_sc = max_d * 127.0f;
                    const float inv_sc = (row_sc > 1e-30f) ? (1.0f / row_sc) : 0.0f;
                    w_row_scale[r] = row_sc;
                    HVX_Vector *const dst_h = reinterpret_cast<HVX_Vector *>(w_hf + r * K);
                    for (int64_t b = 0; b < n_blocks; b += 4) {
                        _Float16 h0, h1, h2, h3;
                        const unsigned char *p0 = row + (b + 0) * 34;
                        const unsigned char *p1 = row + (b + 1) * 34;
                        const unsigned char *p2 = row + (b + 2) * 34;
                        const unsigned char *p3 = row + (b + 3) * 34;
                        memcpy(&h0, p0, 2); memcpy(qbuf +  0, p0 + 2, 32);
                        memcpy(&h1, p1, 2); memcpy(qbuf + 32, p1 + 2, 32);
                        memcpy(&h2, p2, 2); memcpy(qbuf + 64, p2 + 2, 32);
                        memcpy(&h3, p3, 2); memcpy(qbuf + 96, p3 + 2, 32);
                        const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(*reinterpret_cast<const HVX_Vector *>(qbuf));
                        const HVX_VectorPair w32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(w16));
                        const HVX_VectorPair w32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(w16));
                        const HVX_Vector v0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_01)), hvx_f32(static_cast<float>(h0) * inv_sc));
                        const HVX_Vector v1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_01)), hvx_f32(static_cast<float>(h1) * inv_sc));
                        const HVX_Vector v2 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_23)), hvx_f32(static_cast<float>(h2) * inv_sc));
                        const HVX_Vector v3 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_23)), hvx_f32(static_cast<float>(h3) * inv_sc));
                        dst_h[(b >> 1) + 0] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v0, v1));
                        dst_h[(b >> 1) + 1] = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(v2, v3));
                    }
                }
            });
        } else {
            parallel_for(small_rows, [&](int64_t r0, int64_t r1) {
                alignas(128) unsigned char qbuf[128];
                for (int64_t r = r0; r < r1; ++r) {
                    const unsigned char *row = base + r * row_bytes;
                    float *dst = w_f32 + r * K;
                    for (int64_t b = 0; b < n_blocks; b += 4) {
                        _Float16 h0, h1, h2, h3;
                        const unsigned char *p0 = row + (b + 0) * 34;
                        const unsigned char *p1 = row + (b + 1) * 34;
                        const unsigned char *p2 = row + (b + 2) * 34;
                        const unsigned char *p3 = row + (b + 3) * 34;
                        memcpy(&h0, p0, 2); memcpy(qbuf +  0, p0 + 2, 32);
                        memcpy(&h1, p1, 2); memcpy(qbuf + 32, p1 + 2, 32);
                        memcpy(&h2, p2, 2); memcpy(qbuf + 64, p2 + 2, 32);
                        memcpy(&h3, p3, 2); memcpy(qbuf + 96, p3 + 2, 32);
                        const HVX_VectorPair w16 = Q6_Wh_vunpack_Vb(*reinterpret_cast<const HVX_Vector *>(qbuf));
                        const HVX_VectorPair w32_01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(w16));
                        const HVX_VectorPair w32_23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(w16));
                        float *o = dst + b * 32;
                        *reinterpret_cast<HVX_Vector *>(o +  0) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_01)), hvx_f32(static_cast<float>(h0)));
                        *reinterpret_cast<HVX_Vector *>(o + 32) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_01)), hvx_f32(static_cast<float>(h1)));
                        *reinterpret_cast<HVX_Vector *>(o + 64) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(w32_23)), hvx_f32(static_cast<float>(h2)));
                        *reinterpret_cast<HVX_Vector *>(o + 96) = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(w32_23)), hvx_f32(static_cast<float>(h3)));
                    }
                }
            });
        }
        g_act_handoff.consume = false;
        if (vtcm && small_rows == 4) {
            // VTCM-resident w0..w3 + 3-deep UDMA streaming of activation rows (FP32 or compact FP16) at full UDMA bandwidth!
            bool use_bypass = false;
            const uint8_t *const s0_u8 = reinterpret_cast<const uint8_t *>(source_at(0));
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            {
                const float *const s0 = source_at(0);
                const uint64_t tot_bytes = uint64_t(M) * x_row_bytes;
                if ((tot_bytes >= 2u * 1024u * 1024u || x_fp16) && source_at(M - 1) == s0 + (M - 1) * K
                    && (hmx_w8a8::ddr_bypass_is_clean(s0, tot_bytes) || hmx_w8a8::ddr_bypass_not_l2_dirty(s0, tot_bytes))) {
                    use_bypass = true;
                }
            }
#endif
            auto udma_fn = [&](unsigned part, unsigned parts) {
                const int64_t m0 = M * part / parts, m1 = M * (part + 1) / parts;
                if (m0 >= m1) return;
                unsigned char *const slots = vtcm + w_bytes + uint64_t(part) * n_udma_buf * x_row_bytes;
                udma_ring &ring = g_udma_rings[part];
                udma_descriptor *pend[n_udma_buf] = {};
                const int64_t n_rows = m1 - m0;
                auto row_src = [&](int64_t m) -> const void * {
                    return x_fp16 ? static_cast<const void *>(s0_u8 + size_t(m) * x_row_bytes)
                                  : static_cast<const void *>(source_at(m));
                };
                for (int64_t i = 0; i < n_udma_buf && i < n_rows; ++i)
                    pend[i] = use_bypass
                        ? udma_push(ring, row_src(m0 + i), slots + i * x_row_bytes, unsigned(x_row_bytes))
                        : udma_push_l2(ring, row_src(m0 + i), slots + i * x_row_bytes, unsigned(x_row_bytes));
                const HVX_Vector *const __restrict w0v = reinterpret_cast<const HVX_Vector *>(w_f32 + 0 * K);
                const HVX_Vector *const __restrict w1v = reinterpret_cast<const HVX_Vector *>(w_f32 + 1 * K);
                const HVX_Vector *const __restrict w2v = reinterpret_cast<const HVX_Vector *>(w_f32 + 2 * K);
                const HVX_Vector *const __restrict w3v = reinterpret_cast<const HVX_Vector *>(w_f32 + 3 * K);
                const _Float16 *const w_hf_b = reinterpret_cast<const _Float16 *>(vtcm);
                const HVX_Vector *const __restrict w0h = reinterpret_cast<const HVX_Vector *>(w_hf_b + 0 * K);
                const HVX_Vector *const __restrict w1h = reinterpret_cast<const HVX_Vector *>(w_hf_b + 1 * K);
                const HVX_Vector *const __restrict w2h = reinterpret_cast<const HVX_Vector *>(w_hf_b + 2 * K);
                const HVX_Vector *const __restrict w3h = reinterpret_cast<const HVX_Vector *>(w_hf_b + 3 * K);
                const int nv = int(K / 32);
                for (int64_t i = 0; i < n_rows; ++i) {
                    const unsigned b = unsigned(i % n_udma_buf);
                    udma_wait(pend[b]);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
                    if (use_v81_hf_dot) {
                        const HVX_Vector *const __restrict xh = reinterpret_cast<const HVX_Vector *>(slots + b * x_row_bytes);
                        const int nvh = nv >> 1;
                        HVX_VectorPair wa0 = Q6_Wsf_vmpy_VhfVhf(xh[0], w0h[0]);
                        HVX_VectorPair wa1 = Q6_Wsf_vmpy_VhfVhf(xh[0], w1h[0]);
                        HVX_VectorPair wa2 = Q6_Wsf_vmpy_VhfVhf(xh[0], w2h[0]);
                        HVX_VectorPair wa3 = Q6_Wsf_vmpy_VhfVhf(xh[0], w3h[0]);
                        for (int vh = 1; vh < nvh; ++vh) {
                            const HVX_Vector vx = xh[vh];
                            wa0 = Q6_Wsf_vmpyacc_WsfVhfVhf(wa0, vx, w0h[vh]);
                            wa1 = Q6_Wsf_vmpyacc_WsfVhfVhf(wa1, vx, w1h[vh]);
                            wa2 = Q6_Wsf_vmpyacc_WsfVhfVhf(wa2, vx, w2h[vh]);
                            wa3 = Q6_Wsf_vmpyacc_WsfVhfVhf(wa3, vx, w3h[vh]);
                        }
                        if (i + n_udma_buf < n_rows)
                            pend[b] = use_bypass
                                ? udma_push(ring, row_src(m0 + i + n_udma_buf), slots + b * x_row_bytes, unsigned(x_row_bytes))
                                : udma_push_l2(ring, row_src(m0 + i + n_udma_buf), slots + b * x_row_bytes, unsigned(x_row_bytes));
                        float *const dst = out + (m0 + i) * stride;
                        dst[0] = hmx_hsum_sf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wa0), Q6_V_hi_W(wa0))) * w_row_scale[0];
                        dst[1] = hmx_hsum_sf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wa1), Q6_V_hi_W(wa1))) * w_row_scale[1];
                        dst[2] = hmx_hsum_sf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wa2), Q6_V_hi_W(wa2))) * w_row_scale[2];
                        dst[3] = hmx_hsum_sf(Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(wa3), Q6_V_hi_W(wa3))) * w_row_scale[3];
                        continue;
                    }
#endif
                    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                    HVX_Vector b0 = Q6_V_vzero(), b1 = Q6_V_vzero(), b2 = Q6_V_vzero(), b3 = Q6_V_vzero();
                    if (x_fp16) {
                        const HVX_Vector *const __restrict xh = reinterpret_cast<const HVX_Vector *>(slots + b * x_row_bytes);
                        const int nvh = nv >> 1;
                        for (int vh = 0; vh < nvh; ++vh) {
                            const HVX_VectorPair wx = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(xh[vh]));
                            const HVX_Vector vx0 = Q6_V_lo_W(wx);
                            const HVX_Vector vx1 = Q6_V_hi_W(wx);
                            const int v = vh * 2;
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx0, w0v[v + 0]));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx0, w1v[v + 0]));
                            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx0, w2v[v + 0]));
                            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx0, w3v[v + 0]));
                            b0 = Q6_Vqf32_vadd_Vqf32Vqf32(b0, Q6_Vqf32_vmpy_VsfVsf(vx1, w0v[v + 1]));
                            b1 = Q6_Vqf32_vadd_Vqf32Vqf32(b1, Q6_Vqf32_vmpy_VsfVsf(vx1, w1v[v + 1]));
                            b2 = Q6_Vqf32_vadd_Vqf32Vqf32(b2, Q6_Vqf32_vmpy_VsfVsf(vx1, w2v[v + 1]));
                            b3 = Q6_Vqf32_vadd_Vqf32Vqf32(b3, Q6_Vqf32_vmpy_VsfVsf(vx1, w3v[v + 1]));
                        }
                    } else {
                        const HVX_Vector *const __restrict xv = reinterpret_cast<const HVX_Vector *>(slots + b * x_row_bytes);
                        int v = 0;
                        for (; v + 2 <= nv; v += 2) {
                            const HVX_Vector vx0 = xv[v + 0];
                            const HVX_Vector vx1 = xv[v + 1];
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx0, w0v[v + 0]));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx0, w1v[v + 0]));
                            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx0, w2v[v + 0]));
                            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx0, w3v[v + 0]));
                            b0 = Q6_Vqf32_vadd_Vqf32Vqf32(b0, Q6_Vqf32_vmpy_VsfVsf(vx1, w0v[v + 1]));
                            b1 = Q6_Vqf32_vadd_Vqf32Vqf32(b1, Q6_Vqf32_vmpy_VsfVsf(vx1, w1v[v + 1]));
                            b2 = Q6_Vqf32_vadd_Vqf32Vqf32(b2, Q6_Vqf32_vmpy_VsfVsf(vx1, w2v[v + 1]));
                            b3 = Q6_Vqf32_vadd_Vqf32Vqf32(b3, Q6_Vqf32_vmpy_VsfVsf(vx1, w3v[v + 1]));
                        }
                        if (v < nv) {
                            const HVX_Vector vx = xv[v];
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx, w0v[v]));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx, w1v[v]));
                            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx, w2v[v]));
                            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx, w3v[v]));
                        }
                    }
                    if (i + n_udma_buf < n_rows)
                        pend[b] = use_bypass
                            ? udma_push(ring, row_src(m0 + i + n_udma_buf), slots + b * x_row_bytes, unsigned(x_row_bytes))
                            : udma_push_l2(ring, row_src(m0 + i + n_udma_buf), slots + b * x_row_bytes, unsigned(x_row_bytes));
                    float *const dst = out + (m0 + i) * stride;
                    dst[0] = q8_0_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, b0));
                    dst[1] = q8_0_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(a1, b1));
                    dst[2] = q8_0_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(a2, b2));
                    dst[3] = q8_0_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(a3, b3));
                }
            };
            parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(udma_fn) *>(o))(p, ps); }, &udma_fn);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            hmx_w8a8::ddr_bypass_drop_overlap(out, uint64_t(M) * uint64_t(stride) * sizeof(float));
#endif
            return true;
        }
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        {
            const float *const s0 = source_at(0);
            const uint64_t tot_bytes = uint64_t(M) * x_row_bytes;
            if (source_at(M - 1) == s0 + (M - 1) * K)
                hmx_w8a8::ddr_bypass_ensure_hvx_readable(s0, tot_bytes);
        }
#endif
        const _Float16 *const s0_hf = reinterpret_cast<const _Float16 *>(source_at(0));
        parallel_for(M, [&](int64_t m0, int64_t m1) {
            if (small_rows == 4 && x_fp16) {
                const float *const w0 = w_f32 + 0 * K;
                const float *const w1 = w_f32 + 1 * K;
                const float *const w2 = w_f32 + 2 * K;
                const float *const w3 = w_f32 + 3 * K;
                for (int64_t m = m0; m < m1; ++m) {
                    const _Float16 *const xh = s0_hf + m * K;
                    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                    for (int64_t k = 0; k < K; k += 64) {
                        const HVX_VectorPair wx = Q6_Wsf_vcvt_Vhf(Q6_Vh_vshuff_Vh(*reinterpret_cast<const HVX_UVector *>(xh + k)));
                        const HVX_Vector vx0 = Q6_V_lo_W(wx), vx1 = Q6_V_hi_W(wx);
                        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx0, *reinterpret_cast<const HVX_Vector *>(w0 + k)));
                        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx0, *reinterpret_cast<const HVX_Vector *>(w1 + k)));
                        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx0, *reinterpret_cast<const HVX_Vector *>(w2 + k)));
                        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx0, *reinterpret_cast<const HVX_Vector *>(w3 + k)));
                        a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(vx1, *reinterpret_cast<const HVX_Vector *>(w0 + k + 32)));
                        a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(vx1, *reinterpret_cast<const HVX_Vector *>(w1 + k + 32)));
                        a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(vx1, *reinterpret_cast<const HVX_Vector *>(w2 + k + 32)));
                        a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(vx1, *reinterpret_cast<const HVX_Vector *>(w3 + k + 32)));
                    }
                    float *const dst = out + m * stride;
                    dst[0] = q8_0_hvx_reduce_qf32(a0);
                    dst[1] = q8_0_hvx_reduce_qf32(a1);
                    dst[2] = q8_0_hvx_reduce_qf32(a2);
                    dst[3] = q8_0_hvx_reduce_qf32(a3);
                }
            } else if (small_rows == 4) {
                // Tile K in 1024-float chunks (4 * 4 KB = 16 KB of w0..w3 stays 100% L1D-hot across all rows m0..m1!)
                // with Q6_l2fetch_AP prefetching the next token's 4 KB K-slice into L2.
                constexpr int64_t k_tile = 1024;
                const int64_t n_m = m1 - m0;
                for (int64_t m = m0; m < m1; ++m) {
                    float *const dst = out + m * stride;
                    dst[0] = 0.0f; dst[1] = 0.0f; dst[2] = 0.0f; dst[3] = 0.0f;
                }
                const float *const w0 = w_f32 + 0 * K;
                const float *const w1 = w_f32 + 1 * K;
                const float *const w2 = w_f32 + 2 * K;
                const float *const w3 = w_f32 + 3 * K;
                for (int64_t kb = 0; kb < K; kb += k_tile) {
                    const int64_t ke = (kb + k_tile < K) ? (kb + k_tile) : K;
                    const uint64_t fetch_bytes = uint64_t(ke - kb) * 4ull;
                    auto fetch_x = [&](int64_t m) {
                        if (m < m1 && fetch_bytes <= 0xffffull)
                            Q6_l2fetch_AP(const_cast<float *>(source_at(m) + kb), (fetch_bytes << 32) | (fetch_bytes << 16) | 1ull);
                    };
                    fetch_x(m0);
                    fetch_x(m0 + 1);
                    for (int64_t m = m0; m < m1; ++m) {
                        fetch_x(m + 2);
                        const float *const x = source_at(m);
                        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
                        for (int64_t k = kb; k < ke; k += 32) {
                            const HVX_Vector xv = *reinterpret_cast<const HVX_UVector *>(x + k);
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(xv, *reinterpret_cast<const HVX_Vector *>(w0 + k)));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(xv, *reinterpret_cast<const HVX_Vector *>(w1 + k)));
                            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(xv, *reinterpret_cast<const HVX_Vector *>(w2 + k)));
                            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(xv, *reinterpret_cast<const HVX_Vector *>(w3 + k)));
                        }
                        float *const dst = out + m * stride;
                        dst[0] += q8_0_hvx_reduce_qf32(a0);
                        dst[1] += q8_0_hvx_reduce_qf32(a1);
                        dst[2] += q8_0_hvx_reduce_qf32(a2);
                        dst[3] += q8_0_hvx_reduce_qf32(a3);
                    }
                }
                (void)n_m;
            } else {
                for (int64_t m = m0; m < m1; ++m) {
                    const float *const x = source_at(m);
                    float *const dst = out + m * stride;
                    for (int64_t r = 0; r < small_rows; ++r) {
                        const float *const wr = w_f32 + r * K;
                        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
                        for (int64_t k = 0; k < K; k += 64) {
                            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(
                                *reinterpret_cast<const HVX_UVector *>(x + k), *reinterpret_cast<const HVX_Vector *>(wr + k)));
                            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(
                                *reinterpret_cast<const HVX_UVector *>(x + k + 32), *reinterpret_cast<const HVX_Vector *>(wr + k + 32)));
                        }
                        dst[r] = q8_0_hvx_reduce_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(a0, a1));
                    }
                }
            }
        });
        return true;
    }
}

// out: row m of the product at out + m * out_stride (default: capacity).
// panel_out: per block of 32 columns, its row-0 destination instead.
template <int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool q8_0_hmx_rows(SourceAt source_at, RowAt row_at, Active active, int64_t capacity, float *out,
                          int64_t out_stride = -1, float *const *panel_out = nullptr) {
    if constexpr (K % 64 != 0) {
        (void)source_at; (void)row_at; (void)active; (void)capacity; (void)out; (void)out_stride; (void)panel_out;
        return false;
    } else {
#if defined(FTT_HMX_NO_PANEL_OUT)
        if (panel_out) return false;
#endif
        const int64_t stride = out_stride < 0 ? capacity : out_stride;
        int64_t rows;
        const unsigned char *base = q8_0_plan<K>(row_at, active, capacity, rows);
        if (!base) return q8_0_hvx_rows_small<K, M>(source_at, row_at, active, capacity, out, stride, panel_out);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        if (hmx_w8a8::q8_0_hmx_w8a8_rows<K, M>(source_at, base, rows, out, stride, panel_out)) return true;
#endif
#if !defined(FTT_HMX_V1)
        const bool ok_fb = hmx2_rows_run<K, M>(source_at, base, nullptr, rows, out, stride, panel_out);
#else
        const bool ok_fb = hmx_rows_run<K, M>(source_at, base, nullptr, rows, out, stride, panel_out);
#endif
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        if (ok_fb) hmx_w8a8::ddr_bypass_drop_panel_or_out(out, panel_out, M, rows, stride);
#endif
        return ok_fb;
    }
}

// A GLU on HMX: out row m = silu(x_m gate^T) * (x_m up^T) at out + m * out_stride;
// both matrices stream once, gate and up panels alternating.
template <int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool q8_0_hmx_rows_glu(SourceAt source_at, RowAtA gate_at, RowAtB up_at, Active active, int64_t capacity,
                              float *out, int64_t out_stride) {
    if constexpr (K % 64 != 0) {
        (void)source_at; (void)gate_at; (void)up_at; (void)active; (void)capacity; (void)out; (void)out_stride;
        return false;
    } else {
#if defined(FTT_HMX_NO_GLU)
        return false;
#endif
        int64_t rows_a, rows_b;
        const unsigned char *a = q8_0_plan<K>(gate_at, active, capacity, rows_a);
        const unsigned char *b = q8_0_plan<K>(up_at, active, capacity, rows_b);
        if (!a || !b || a == b || rows_a != rows_b) return false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        if (hmx_w8a8::q8_0_hmx_w8a8_glu<K, M>(source_at, a, b, rows_a, out, out_stride)) return true;
#endif
#if !defined(FTT_HMX_V1)
        const bool ok_fb = hmx2_rows_run<K, M>(source_at, a, b, rows_a, out, out_stride, nullptr);
#else
        const bool ok_fb = hmx_rows_run<K, M>(source_at, a, b, rows_a, out, out_stride, nullptr);
#endif
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        if (ok_fb) hmx_w8a8::ddr_bypass_drop_panel_or_out(out, nullptr, M, rows_a, out_stride);
#endif
        return ok_fb;
    }
}

// A GLU's gate and up rows on HMX: both or neither.
template <int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool q8_0_hmx_rows_pair(SourceAt source_at, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity,
                               float *out_a, float *out_b) {
    int64_t rows_a, rows_b;
    const unsigned char *a = q8_0_plan<K>(a_at, active, capacity, rows_a);
    const unsigned char *b = q8_0_plan<K>(b_at, active, capacity, rows_b);
    if (!a || !b || a == b || rows_a != rows_b) return false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (hmx_w8a8::q8_0_hmx_w8a8_pair_run<K, M>(source_at, a, b, rows_a, out_a, out_b)) return true;
#endif
    if (!q8_0_hmx_rows<K, M>(source_at, a_at, active, capacity, out_a)) return false;
    if (!q8_0_hmx_rows<K, M>(source_at, b_at, active, capacity, out_b)) __builtin_trap();  // planned as a
    return true;
}

// K-quant weights (kquant_hvx.h) on HMX: as q8_0_hmx_rows / _glu / _pair.
template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool kq_hmx_rows(SourceAt source_at, RowAt row_at, Active active, int64_t capacity, float *out,
                        int64_t out_stride = -1, float *const *panel_out = nullptr) {
    int64_t aligned_rows = 0, total_rows = 0;
    const unsigned char *base = kq_plan_tail<F, K>(row_at, active, capacity, aligned_rows, total_rows);
    if (!base) return false;
    if (panel_out && total_rows != aligned_rows) return false;
    const int64_t stride = out_stride < 0 ? capacity : out_stride;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (!hmx_w8a8::kq_hmx_w8a8_run<F, K, M>(source_at, base, nullptr, aligned_rows, out, stride, panel_out)) {
        if (!hmx2_rows_run<K, M, kq_format_id<F>()>(source_at, base, nullptr, aligned_rows, out, stride, panel_out))
            return false;
        hmx_w8a8::ddr_bypass_drop_panel_or_out(out, panel_out, M, aligned_rows, stride);
    }
#else
    if (!hmx2_rows_run<K, M, kq_format_id<F>()>(source_at, base, nullptr, aligned_rows, out, stride, panel_out))
        return false;
#endif
    if (total_rows > aligned_rows) {
        const int64_t row_bytes = kq_row_bytes<F>(K);
        for (int64_t m = 0; m < M; ++m) {
            const ftt::quantized::int16_block32_activation<K> act_tail(source_at(m));
            float *dst = out + m * stride;
            for (int64_t r = aligned_rows; r < total_rows; ++r)
                dst[r] = ftt::quantized::dot<F>(act_tail.values, base + r * row_bytes, K);
        }
    }
    return true;
}

template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool kq_hmx_rows_glu(SourceAt source_at, RowAtA gate_at, RowAtB up_at, Active active, int64_t capacity,
                            float *out, int64_t out_stride) {
    int64_t rows_a, rows_b;
    const unsigned char *a = kq_plan<F, K>(gate_at, active, capacity, rows_a);
    const unsigned char *b = kq_plan<F, K>(up_at, active, capacity, rows_b);
    if (!a || !b || a == b || rows_a != rows_b) return false;
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (hmx_w8a8::kq_hmx_w8a8_run<F, K, M>(source_at, a, b, rows_a, out, out_stride, nullptr)) return true;
    const bool ok_fb = hmx2_rows_run<K, M, kq_format_id<F>()>(source_at, a, b, rows_a, out, out_stride, nullptr);
    if (ok_fb) hmx_w8a8::ddr_bypass_drop_panel_or_out(out, nullptr, M, rows_a, out_stride);
    return ok_fb;
#else
    return hmx2_rows_run<K, M, kq_format_id<F>()>(source_at, a, b, rows_a, out, out_stride, nullptr);
#endif
}

template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool kq_hmx_rows_pair(SourceAt source_at, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity,
                             float *out_a, float *out_b) {
    int64_t rows_a, rows_b;
    const unsigned char *a = kq_plan<F, K>(a_at, active, capacity, rows_a);
    const unsigned char *b = kq_plan<F, K>(b_at, active, capacity, rows_b);
    if (!a || !b || a == b || rows_a != rows_b) return false;
    if (!kq_hmx_rows<F, K, M>(source_at, a_at, active, capacity, out_a)) return false;
    if (!kq_hmx_rows<F, K, M>(source_at, b_at, active, capacity, out_b)) __builtin_trap();
    return true;
}

// An HVX producer's rows (rows x n FP32, row r at out + r * n) as packed activation tiles at the top of
// VTCM for the projections after it (see hmx2_rows_run): the region (null when it does not fit), one
// row pair (r even) at a time, then the registration.
inline unsigned char *act_handoff_region(int64_t rows, int64_t n, uint32_t &offset) {
#if defined(FTT_NO_ACT_HANDOFF)
    return nullptr;
#endif
    g_act_handoff.valid = false;
    if (rows <= 64 || rows % 32 || n % 32) return nullptr;
    const uint64_t bytes = uint64_t(rows / 32) * (n / 32) * hmx_tile_bytes;
    if (bytes * 2 > hmx_vtcm_bytes) return nullptr;
    unsigned char *vtcm = hmx_acquire();
    if (!vtcm) return nullptr;
    offset = uint32_t((hmx_vtcm_bytes - bytes) & ~uint64_t(2047));
    return vtcm;
}
inline void act_handoff_pair(unsigned char *vtcm, uint32_t offset, const float *row, int64_t n, int64_t r) {
    const int64_t rt = r / 32, p = (r % 32) / 2, k_tiles = n / 32;
    for (int64_t kt = 0; kt < k_tiles; ++kt) {
        HVX_Vector *tile = reinterpret_cast<HVX_Vector *>(vtcm + offset + (rt * k_tiles + kt) * hmx_tile_bytes);
        tile[p] = Q6_Vhf_vcvt_VsfVsf(*reinterpret_cast<const HVX_UVector *>(row + kt * 32),
                                     *reinterpret_cast<const HVX_UVector *>(row + n + kt * 32));
    }
}
inline void act_handoff_publish(const float *out, int64_t rows, int64_t n, uint32_t offset, int64_t stride = -1) {
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    // norm_apply_pair_handoff skips the unused FP16 VTCM tile write under W8A8; never publish invalid VTCM tiles
    // so any fallback FP16-HMX kernel (e.g. Q8_0 / N%64!=0) packs cleanly from the FP32 output buffer.
    (void)out; (void)rows; (void)n; (void)offset; (void)stride;
    g_act_handoff.valid = false;
    hmx_release();
#else
    act_handoff_t &ho = g_act_handoff;
    ho.valid = true;
    ho.out = out;
    ho.out_stride = stride < 0 ? n : stride;
    ho.rows = rows;
    ho.width = n;
    ho.offset = offset;
    hmx_release();
#endif
}
inline void act_handoff_drop() { g_act_handoff.valid = false; }
inline void act_handoff_abort() { g_act_handoff.valid = false; hmx_release(); }

#else  // no HexKL at build time: the callers take their scalar fp16_hmx path
inline unsigned char *act_handoff_region(int64_t, int64_t, uint32_t &) { return nullptr; }
inline void act_handoff_pair(unsigned char *, uint32_t, const float *, int64_t, int64_t) {}
inline void act_handoff_publish(const float *, int64_t, int64_t, uint32_t, int64_t = -1) {}
inline void act_handoff_drop() {}
inline void act_handoff_abort() {}

template <int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool q8_0_hmx_rows(SourceAt, RowAt, Active, int64_t, float *, int64_t = -1, float *const * = nullptr) { return false; }
template <int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool q8_0_hmx_rows_glu(SourceAt, RowAtA, RowAtB, Active, int64_t, float *, int64_t) { return false; }
template <int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool q8_0_hmx_rows_pair(SourceAt, RowAtA, RowAtB, Active, int64_t, float *, float *) { return false; }
template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool kq_hmx_rows(SourceAt, RowAt, Active, int64_t, float *, int64_t = -1, float *const * = nullptr) { return false; }
template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool kq_hmx_rows_glu(SourceAt, RowAtA, RowAtB, Active, int64_t, float *, int64_t) { return false; }
template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool kq_hmx_rows_pair(SourceAt, RowAtA, RowAtB, Active, int64_t, float *, float *) { return false; }

#endif

} // namespace hexagon
} // namespace ftt
