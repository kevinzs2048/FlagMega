/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Exact DSP-side GDN speculative verification trace & state commit/rollback.
//
// When a multi-token verify program (M = 4 or M = 8) runs with
// FTT_SPEC_VERIFY_FLAG (bit 14 = 0x4000) in ftt_hexagon_launch_flags:
//   - gdn_conv_decode and gdn_chunk_rule compute all M outputs WITHOUT
//     modifying persistent gdn_state_0 (conv_state) or gdn_state_1 (S).
//   - Instead, they record each GDN layer's (state_fd, state_offset) together
//     with the M-token inputs (conv x, post-conv qkv, gates) into a reusable
//     DSP trace arena (~12 MB for 24L M=8).
//
// After the Host checks draft tokens and determines `accepted` (1 <= accepted <= M),
// it invokes the same verify chain with FTT_SPEC_COMMIT_FLAG (bit 15 = 0x8000)
// and `accepted` in the valid_rows bits (4..13). The entrypoint skips weight
// mapping and flagmega_launch, and calls gdn_spec_commit_segment() which:
//   1. Shifts each layer's conv_state by exactly `accepted` steps using x[0..accepted-1].
//   2. Updates each layer's S from S_0 -> S_{accepted} via gdn_chunk_rule<128>
//      with core=nullptr (zero weight reads, bit-exact to valid_rows=accepted).
#include <ftt/arch/hexagon/pool.h>
#include <hexagon_types.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace ftt {
namespace hexagon {

constexpr int FTT_SPEC_VERIFY_FLAG = (1 << 14);
constexpr int FTT_SPEC_COMMIT_FLAG = (1 << 15);

inline bool gdn_spec_verify_active() {
    return (ftt_hexagon_launch_flags & FTT_SPEC_VERIFY_FLAG) != 0;
}

constexpr unsigned GDN_SPEC_MAX_LAYERS = 64;
constexpr unsigned GDN_SPEC_MAX_ARGS = 64;

struct gdn_spec_conv_entry {
    int state_fd;
    unsigned arg_idx;
    size_t state_off;
    int64_t channels;
    int64_t history;
    int64_t tokens;
    size_t x_off;  // offset into arena (tokens * channels floats)
    bool committed;
};

struct gdn_spec_rec_entry {
    int state_fd;
    unsigned arg_idx;
    size_t state_off;
    int64_t qkv_cols;
    int64_t tokens;
    int64_t value_heads;
    int64_t key_heads;
    int64_t repeats;
    int64_t value_dim;
    bool tiled;
    bool norm_add;
    float epsilon;
    float query_scale;
    size_t qkv_off;    // offset into arena (tokens * qkv_cols floats)
    size_t gates_off;  // offset into arena (tokens * 2 * value_heads floats)
    bool committed;
};

struct gdn_spec_state {
    // Active segment argument table (set by hexagon_forward_buffers before flagmega_launch)
    int arg_fds[GDN_SPEC_MAX_ARGS];
    uintptr_t arg_bases[GDN_SPEC_MAX_ARGS];
    unsigned arg_count;

    // Reusable trace arena (allocated once, grown lazily)
    unsigned char *arena;
    size_t arena_cap;
    size_t arena_used;

    gdn_spec_conv_entry convs[GDN_SPEC_MAX_LAYERS];
    unsigned conv_count;
    gdn_spec_rec_entry recs[GDN_SPEC_MAX_LAYERS];
    unsigned rec_count;
    bool overflow;
};

inline gdn_spec_state g_gdn_spec;

inline void gdn_spec_begin_segment(const int *fds, void *const *bases, unsigned count, bool first_segment) {
    gdn_spec_state &s = g_gdn_spec;
    if (first_segment) {
        s.arena_used = 0;
        s.conv_count = 0;
        s.rec_count = 0;
        s.overflow = false;
    }
    s.arg_count = count < GDN_SPEC_MAX_ARGS ? count : GDN_SPEC_MAX_ARGS;
    for (unsigned i = 0; i < s.arg_count; ++i) {
        s.arg_fds[i] = fds[i];
        s.arg_bases[i] = reinterpret_cast<uintptr_t>(bases[i]);
    }
}

inline bool gdn_spec_find_fd(const void *ptr, int &fd_out, unsigned &idx_out, size_t &off_out) {
    const gdn_spec_state &s = g_gdn_spec;
    const uintptr_t p = reinterpret_cast<uintptr_t>(ptr);
    int best_fd = -1;
    unsigned best_idx = 0;
    size_t best_off = ~size_t(0);
    for (unsigned i = 0; i < s.arg_count; ++i) {
        if (s.arg_fds[i] < 0 || s.arg_bases[i] == 0) continue;
        if (p >= s.arg_bases[i]) {
            const size_t diff = size_t(p - s.arg_bases[i]);
            if (diff < best_off && diff < (size_t(512) << 20)) {
                best_off = diff;
                best_fd = s.arg_fds[i];
                best_idx = i;
            }
        }
    }
    if (best_fd < 0) return false;
    fd_out = best_fd;
    idx_out = best_idx;
    off_out = best_off;
    return true;
}

inline size_t gdn_spec_arena_alloc(size_t bytes) {
    gdn_spec_state &s = g_gdn_spec;
    const size_t aligned_used = (s.arena_used + 127u) & ~size_t(127u);
    const size_t need = aligned_used + bytes;
    if (need > s.arena_cap) {
        size_t new_cap = (need + (size_t(1) << 20) - 1u) & ~((size_t(1) << 20) - 1u);
        unsigned char *next = static_cast<unsigned char *>(realloc(s.arena, new_cap));
        if (!next) {
            s.overflow = true;
            return ~size_t(0);
        }
        s.arena = next;
        s.arena_cap = new_cap;
    }
    s.arena_used = need;
    return aligned_used;
}

inline void gdn_spec_copy_rows_hvx(float *dst, const float *src, int64_t tokens, int64_t cols, int64_t src_stride) {
    if ((cols & 31) == 0) {
        const int64_t vecs_per_row = cols >> 5;
        const int64_t total_vecs = tokens * vecs_per_row;
        parallel_for(total_vecs, [&](int64_t begin, int64_t end) {
            for (int64_t v = begin; v < end; ++v) {
                const int64_t t = v / vecs_per_row;
                const int64_t k = (v % vecs_per_row) << 5;
                *reinterpret_cast<HVX_UVector *>(dst + t * cols + k) =
                    *reinterpret_cast<const HVX_UVector *>(src + t * src_stride + k);
            }
        });
    } else {
        for (int64_t t = 0; t < tokens; ++t) {
            memcpy(dst + t * cols, src + t * src_stride, size_t(cols) * sizeof(float));
        }
    }
}

inline void gdn_spec_record_conv(const float *x, float *state, int64_t channels, int64_t history,
                                 int64_t tokens, int64_t x_stride) {
    gdn_spec_state &s = g_gdn_spec;
    if (s.overflow || s.conv_count >= GDN_SPEC_MAX_LAYERS || tokens < 1 || tokens > 32) {
        s.overflow = true;
        return;
    }
    int fd = -1;
    unsigned idx = 0;
    size_t off = 0;
    if (!gdn_spec_find_fd(state, fd, idx, off)) {
        s.overflow = true;
        return;
    }
    const size_t bytes = size_t(tokens) * size_t(channels) * sizeof(float);
    const size_t x_off = gdn_spec_arena_alloc(bytes);
    if (x_off == ~size_t(0)) return;
    float *dst = reinterpret_cast<float *>(s.arena + x_off);
    gdn_spec_copy_rows_hvx(dst, x, tokens, channels, x_stride);
    s.convs[s.conv_count++] = gdn_spec_conv_entry{fd, idx, off, channels, history, tokens, x_off, false};
}

inline void gdn_spec_record_rec(const float *qkv, int64_t qkv_stride, float *state, const float *gates,
                                int64_t tokens, int64_t value_heads, int64_t key_heads, int64_t repeats,
                                int64_t value_dim, bool tiled, float epsilon, bool norm_add, float query_scale) {
    gdn_spec_state &s = g_gdn_spec;
    if (s.overflow || s.rec_count >= GDN_SPEC_MAX_LAYERS || tokens < 1 || tokens > 32) {
        s.overflow = true;
        return;
    }
    int fd = -1;
    unsigned idx = 0;
    size_t off = 0;
    if (!gdn_spec_find_fd(state, fd, idx, off)) {
        s.overflow = true;
        return;
    }
    const int64_t qkv_cols = (2 * key_heads + value_heads) * 128;
    const size_t qkv_bytes = size_t(tokens) * size_t(qkv_cols) * sizeof(float);
    const size_t gates_bytes = size_t(tokens) * size_t(2 * value_heads) * sizeof(float);
    const size_t qkv_off = gdn_spec_arena_alloc(qkv_bytes);
    const size_t gates_off = gdn_spec_arena_alloc(gates_bytes);
    if (qkv_off == ~size_t(0) || gates_off == ~size_t(0)) return;
    float *qdst = reinterpret_cast<float *>(s.arena + qkv_off);
    gdn_spec_copy_rows_hvx(qdst, qkv, tokens, qkv_cols, qkv_stride);
    memcpy(s.arena + gates_off, gates, gates_bytes);
    s.recs[s.rec_count++] = gdn_spec_rec_entry{
        fd, idx, off, qkv_cols, tokens, value_heads, key_heads, repeats, value_dim,
        tiled, norm_add, epsilon, query_scale, qkv_off, gates_off, false
    };
}

inline float *gdn_spec_resolve_ptr(int fd, unsigned arg_idx, size_t off, const int *fds, void *const *bases, unsigned count) {
    if (arg_idx < count && fds[arg_idx] == fd && bases[arg_idx] != nullptr) {
        return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(bases[arg_idx]) + off);
    }
    for (unsigned i = 0; i < count; ++i) {
        if (fds[i] == fd && bases[i] != nullptr) {
            return reinterpret_cast<float *>(reinterpret_cast<unsigned char *>(bases[i]) + off);
        }
    }
    return nullptr;
}

inline void gdn_spec_commit_conv_entry(const gdn_spec_conv_entry &e, float *state, int64_t accepted) {
    const int64_t k = accepted < e.tokens ? accepted : e.tokens;
    if (k <= 0) return;
    const float *x_saved = reinterpret_cast<const float *>(g_gdn_spec.arena + e.x_off);
    const int64_t H = e.history;
    const int64_t groups = e.channels / 8;
    parallel_for(groups, [&](int64_t begin, int64_t end) {
        for (int64_t g = begin; g < end; ++g) {
            float *st = state + g * H * 8;
            // Shift old history slots left by k (in ascending h order: safe in-place since k >= 1).
            for (int64_t h = 0; h < H; ++h) {
                const int64_t src_idx = k + h;
                if (src_idx < H) {
                    memcpy(st + h * 8, st + src_idx * 8, 8 * sizeof(float));
                } else {
                    const int64_t tok = src_idx - H;
                    memcpy(st + h * 8, x_saved + tok * e.channels + g * 8, 8 * sizeof(float));
                }
            }
        }
    });
}

// Forward declaration implemented in gdn_chunk_hmx.h (or invoked via callback registered by gdn_chunk_rule).
using gdn_spec_replay_fn = bool (*)(const float *qkv, int64_t qkv_stride, float *state, const float *gates,
                                    int64_t tokens, int64_t value_heads, int64_t key_heads, int64_t repeats,
                                    int64_t value_dim, bool tiled, float epsilon, bool norm_add, float query_scale);
inline gdn_spec_replay_fn g_gdn_spec_replay_fn = nullptr;

inline int gdn_spec_commit_segment(int accepted, const int *fds, void *const *bases, unsigned count) {
    gdn_spec_state &s = g_gdn_spec;
    if (s.overflow) return 94;
    if (accepted <= 0) return 0;
    for (unsigned i = 0; i < s.conv_count; ++i) {
        if (s.convs[i].committed) continue;
        float *st = gdn_spec_resolve_ptr(s.convs[i].state_fd, s.convs[i].arg_idx, s.convs[i].state_off, fds, bases, count);
        if (st) {
            gdn_spec_commit_conv_entry(s.convs[i], st, accepted);
            s.convs[i].committed = true;
        }
    }
    if (s.rec_count > 0 && !g_gdn_spec_replay_fn) return 95;
    for (unsigned i = 0; i < s.rec_count; ++i) {
        gdn_spec_rec_entry &e = s.recs[i];
        if (e.committed) continue;
        float *st = gdn_spec_resolve_ptr(e.state_fd, e.arg_idx, e.state_off, fds, bases, count);
        if (!st) continue;
        const int64_t k = accepted < e.tokens ? accepted : e.tokens;
        const float *qkv = reinterpret_cast<const float *>(s.arena + e.qkv_off);
        const float *gates = reinterpret_cast<const float *>(s.arena + e.gates_off);
        if (!g_gdn_spec_replay_fn(qkv, e.qkv_cols, st, gates, k, e.value_heads, e.key_heads, e.repeats,
                                  e.value_dim, e.tiled, e.epsilon, e.norm_add, e.query_scale)) {
            return 95;
        }
        e.committed = true;
    }
    return 0;
}

}  // namespace hexagon
}  // namespace ftt
