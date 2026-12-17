/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Gated DeltaNet over a prefill chunk on HMX: blocks of 32 tokens in chunked
// (WY) form, the I8 kernel (q35_delta_hmx.c) in FlagMega's buffers.
//
// Per value head, with S0 its state before a block (S[i][v]: key i, value v)
// and per token t: decay d_t, beta b_t, g_t = sum_{u<=t} log d_u,
// gamma_t = exp(g_t). The per-token rule
//   delta_t = b_t (v_t - d_t S_{t-1}^T k_t), out_t = S_t^T q_t,
//   S_t = d_t S_{t-1} + k_t delta_t^T
// over a block is, with A[t][j] = b_t exp(g_t - g_j) k_t.k_j (j < t) and
// M[t][j] = exp(g_t - g_j) (j <= t):
//   E     = V - diag(gamma) K S0                (one deep product [I | -gamma K] x [V ; S0])
//   Delta = (I + A)^-1 diag(b) E                (forward substitution on HVX, product on HMX)
//   O     = diag(gamma) Q S0 + (M . Q K^T) Delta (one deep product [gamma Q | M.QK^T] x [S0 ; Delta])
//   S1    = gamma_31 S0 + K^T diag(exp(g_31 - g_j)) Delta
// HMX operands are FP16 and its accumulator is read back as FP16; the solve
// and the state update are FP32 on HVX. Every head's state stays FP32 in VTCM
// for the call (2 MB for 32 heads of 128 x 128). FlagMega's state rows are
// value rows (state[(h * value_dim + v) * key_dim + k]): they are transposed
// on the way in and out.
//
// Tiles are 32 x 32 FP16 (2048 bytes); element (pair p, column c, parity r)
// at half (p * 32 + c) * 2 + r. An activation tile holds rows 2p + r and
// columns c (as the accumulator read-back); a weight tile holds reduction
// index 2p + r and output column c. So a row-major X with pairs of rows
// interleaved is X as an activation and X as a weight.
#include <ftt/arch/hexagon/hmx_q8_0.h>
#include <ftt/arch/hexagon/math_hvx.h>
#include <ftt/arch/hexagon/gdn_hvx.h>
#include <ftt/arch/hexagon/gdn_spec_hvx.h>
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(FTT_HEXAGON_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
#include <ftt/arch/hexagon/hmx_w8a8.h>
#endif

namespace ftt {
namespace hexagon {

#if defined(FTT_HEXAGON_HMX)

namespace gdn_chunk {

constexpr unsigned C = 32, HD = 128, NV = HD / 32, MAX_HEADS = 32;
constexpr uint32_t TILE = hmx_tile_bytes;

inline HVX_Vector vmul(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vmpy_VsfVsf(a, b); }
inline HVX_Vector vadd(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vadd_VsfVsf(a, b); }
inline HVX_Vector vsub(HVX_Vector a, HVX_Vector b) { return Q6_Vsf_vsub_VsfVsf(a, b); }
inline HVX_Vector pack(HVX_Vector row0, HVX_Vector row1) { return Q6_Vhf_vcvt_VsfVsf(row0, row1); }
inline HVX_Vector ld(const float *p) { return *reinterpret_cast<const HVX_UVector *>(p); }
inline void st(float *p, HVX_Vector v) { *reinterpret_cast<HVX_UVector *>(p) = v; }

// Zero-stack-spill 5-stage register-resident transpose of 32 x 32 FP32 words: r[i] = column i.
// Processes 8 rows at a time in 8 HVX registers (-4, -8, -16), then combines 4 vectors at a time (-32, -64).
inline void transpose32(HVX_Vector *r) {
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

// One deep product over `tiles` activation/weight tile pairs into the accumulator.
inline void mm(const uint8_t *activation, const uint8_t *weight, unsigned tiles) { hmx_deep_mm(activation, weight, tiles); }

// A block's inputs, head-major: k, q (normalized, q scaled) and v [head][token][128],
// log decay and beta [head][token].
struct block {
    alignas(128) float k[MAX_HEADS * C * HD];
    alignas(128) float q[MAX_HEADS * C * HD];
    alignas(128) float v[MAX_HEADS * C * HD];
    alignas(128) float log_decay[MAX_HEADS * C];
    alignas(128) float beta[MAX_HEADS * C];
};
inline block g_block;

// Where each head's prepared k, q and v rows ([token][128]) are: g_block, or
// (phased form) the VTCM scratch of the pool part preparing it.
struct head_rows {
    float *k[MAX_HEADS], *q[MAX_HEADS], *v[MAX_HEADS];
};
inline head_rows g_rows;
inline void rows_in_block(int64_t h) {
    g_rows.k[h] = g_block.k + h * C * HD;
    g_rows.q[h] = g_block.q + h * C * HD;
    g_rows.v[h] = g_block.v + h * C * HD;
}
constexpr uint32_t SCRATCH_PART = 3 * C * HD * 4;  // one part's k, q, v rows

// The VTCM working area: [accumulator][config][states][work tiles].
constexpr uint32_t STATES = MAX_HEADS * HD * HD * 4;
constexpr uint32_t WORK_TILES = 58;
inline uint32_t area_bytes(uint32_t config) { return TILE + config + STATES + WORK_TILES * TILE; }

// FlagMega state (value rows) <-> VTCM state (key rows), one head — zero-stack direct-to-VTCM transpose!
inline void load_state(const float *flagmega, HVX_Vector *S) {
    constexpr uint64_t fetch_cfg = (uint64_t(HD * 4) << 32) | (uint64_t(HD * 4) << 16) | 32u;
    Q6_l2fetch_AP(const_cast<float *>(flagmega), fetch_cfg);
    for (unsigned n = 0; n < NV; ++n) {  // value block (contiguous 32 rows -> prefetch next value block!)
        if (n + 1 < NV) Q6_l2fetch_AP(const_cast<float *>(flagmega + 32 * (n + 1) * HD), fetch_cfg);
        for (unsigned d = 0; d < NV; ++d) {  // key block: stage 1..3 straight into S[(32*d+i)*NV + n]
            for (unsigned g = 0; g < 4; ++g) {
                const float *row0 = flagmega + (32 * n + 8 * g) * HD + 32 * d;
                const HVX_Vector r0 = ld(row0 + 0 * HD), r1 = ld(row0 + 1 * HD);
                const HVX_Vector r2 = ld(row0 + 2 * HD), r3 = ld(row0 + 3 * HD);
                const HVX_Vector r4 = ld(row0 + 4 * HD), r5 = ld(row0 + 5 * HD);
                const HVX_Vector r6 = ld(row0 + 6 * HD), r7 = ld(row0 + 7 * HD);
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
                S[(32 * d + 0 * 4 + g) * NV + n] = Q6_V_lo_W(u0);
                S[(32 * d + 1 * 4 + g) * NV + n] = Q6_V_hi_W(u0);
                S[(32 * d + 2 * 4 + g) * NV + n] = Q6_V_lo_W(u1);
                S[(32 * d + 3 * 4 + g) * NV + n] = Q6_V_hi_W(u1);
                S[(32 * d + 4 * 4 + g) * NV + n] = Q6_V_lo_W(u2);
                S[(32 * d + 5 * 4 + g) * NV + n] = Q6_V_hi_W(u2);
                S[(32 * d + 6 * 4 + g) * NV + n] = Q6_V_lo_W(u3);
                S[(32 * d + 7 * 4 + g) * NV + n] = Q6_V_hi_W(u3);
            }
            for (unsigned cg = 0; cg < 8; ++cg) {
                const unsigned p0 = 32 * d + 4 * cg;
                const HVX_Vector a = S[(p0 + 0) * NV + n], b = S[(p0 + 1) * NV + n];
                const HVX_Vector c = S[(p0 + 2) * NV + n], e = S[(p0 + 3) * NV + n];
                const HVX_VectorPair pab = Q6_W_vshuff_VVR(b, a, -32);
                const HVX_VectorPair pcd = Q6_W_vshuff_VVR(e, c, -32);
                const HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
                const HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
                S[(p0 + 0) * NV + n] = Q6_V_lo_W(out0);
                S[(p0 + 1) * NV + n] = Q6_V_hi_W(out0);
                S[(p0 + 2) * NV + n] = Q6_V_lo_W(out1);
                S[(p0 + 3) * NV + n] = Q6_V_hi_W(out1);
            }
        }
    }
}
inline void store_state(const HVX_Vector *S, float *flagmega) {
    const bool nt_ok = !((reinterpret_cast<uintptr_t>(flagmega) | (HD * 4)) & 127);
    const HVX_VectorPred q_all = hvx_pred_all_true();
    for (unsigned n = 0; n < NV; ++n)
        for (unsigned d = 0; d < NV; ++d) {
            HVX_Vector r[32];
            for (unsigned i = 0; i < 32; ++i) r[i] = S[(32 * d + i) * NV + n];
            transpose32(r);  // r[c] = value 32n + c over keys 32d..
            if (nt_ok) {
                for (unsigned c = 0; c < 32; ++c) hvx_store_nt_aligned(flagmega + (32 * n + c) * HD + 32 * d, r[c], q_all);
            } else {
                for (unsigned c = 0; c < 32; ++c) st(flagmega + (32 * n + c) * HD + 32 * d, r[c]);
            }
        }
}

// The inputs of one block for one value head: k, q (normalized, q scaled), v
// [token][128] at g_rows (g_block or the VTCM rows of the part), its gates into g_block.
struct prep_args {
    const float *qkv;
    int64_t qkv_stride;
    const float *gates;
    int64_t start, tokens, value_heads, key_heads, repeats;
    bool tiled, norm_add;
    float epsilon, query_scale;
};
inline prep_args g_prep;

// The rows of value head h's q, k and v pieces for the block into L2.
inline void prep_prefetch(const prep_args &p, int64_t h) {
    if (h >= p.value_heads) return;
    const int64_t kh = p.tiled ? h % p.key_heads : h / p.repeats;
    const int64_t rows = p.tokens - p.start < int64_t(C) ? p.tokens - p.start : int64_t(C);
    if (rows <= 0) return;
    const uint64_t control = (uint64_t(p.qkv_stride * 4) << 32) | (uint64_t(HD * 4) << 16) | uint64_t(rows);
    const float *row = p.qkv + p.start * p.qkv_stride;
    Q6_l2fetch_AP(const_cast<float *>(row + kh * HD), control);
    Q6_l2fetch_AP(const_cast<float *>(row + p.key_heads * HD + kh * HD), control);
    Q6_l2fetch_AP(const_cast<float *>(row + 2 * p.key_heads * HD + h * HD), control);
}

// hvx_sum_sf of 32 vectors at once: r[t] -> lane t of the result, with
// hvx_sum_sf's additions in its order (lane i + lane i + 16, then + 8, ... + 1).
inline HVX_Vector lane_sums32(HVX_Vector *r) {
    transpose32(r);  // r[j] = lane j over the 32 vectors
    for (unsigned half = 16; half >= 1; half >>= 1)
        for (unsigned j = 0; j < half; ++j) r[j] = vadd(r[j], r[j + half]);
    return r[0];
}

inline void prep_head(const prep_args &p, int64_t h, bool kq_ready = false, const float *sq = nullptr,
                      const float *sk = nullptr, const float *sv = nullptr) {
    block &b = g_block;
    if (kq_ready) {  // k and q rows already prepared by the previous head of this key head (same rows)
        const int64_t start = p.start, value_heads = p.value_heads, key_heads = p.key_heads;
        const int64_t rows = p.tokens - start < int64_t(C) ? p.tokens - start : int64_t(C);
        for (unsigned t = 0; t < C; ++t) {
            float *vdst = g_rows.v[h] + t * HD;
            if (int64_t(t) >= rows) {
                for (unsigned i = 0; i < NV; ++i) st(vdst + 32 * i, Q6_V_vzero());
                b.beta[h * C + t] = 0.0f;
                b.log_decay[h * C + t] = 0.0f;
                continue;
            }
            const float *value = sv ? sv + t * HD : p.qkv + (start + t) * p.qkv_stride + 2 * key_heads * HD + h * HD;
            for (unsigned i = 0; i < NV; ++i) st(vdst + 32 * i, ld(value + 32 * i));
            const float *gate = p.gates + (start + t) * 2 * value_heads + 2 * h;
            b.beta[h * C + t] = gate[0];
            b.log_decay[h * C + t] = gate[1];
        }
        return;
    }
    const int64_t start = p.start, key_heads = p.key_heads, value_heads = p.value_heads;
    const int64_t kh = p.tiled ? h % key_heads : h / p.repeats;
    const int64_t rows = p.tokens - start < int64_t(C) ? p.tokens - start : int64_t(C);
    const float *qkv = p.qkv;
    const int64_t qkv_stride = p.qkv_stride;
    alignas(128) HVX_Vector qsq[C], ksq[C];
    for (unsigned t = 0; t < C; ++t) {
        if (int64_t(t) >= rows) { qsq[t] = Q6_V_vzero(); ksq[t] = Q6_V_vzero(); continue; }
        const float *row = qkv + (start + t) * qkv_stride;
        const float *query = sq ? sq + t * HD : row + kh * HD, *key = sk ? sk + t * HD : row + key_heads * HD + kh * HD;
        float *kdst = g_rows.k[h] + t * HD, *qdst = g_rows.q[h] + t * HD, *vdst = g_rows.v[h] + t * HD;
        const float *value = sv ? sv + t * HD : row + 2 * key_heads * HD + h * HD;
        const HVX_Vector qv0 = ld(query), kv0 = ld(key);
        HVX_Vector qs = Q6_Vqf32_vmpy_VsfVsf(qv0, qv0), ks = Q6_Vqf32_vmpy_VsfVsf(kv0, kv0);
        st(qdst, qv0);
        st(kdst, kv0);
        st(vdst, ld(value));
        for (unsigned i = 1; i < NV; ++i) {
            const HVX_Vector qv = ld(query + 32 * i), kv = ld(key + 32 * i);
            qs = Q6_Vqf32_vadd_Vqf32Vqf32(qs, Q6_Vqf32_vmpy_VsfVsf(qv, qv));
            ks = Q6_Vqf32_vadd_Vqf32Vqf32(ks, Q6_Vqf32_vmpy_VsfVsf(kv, kv));
            st(qdst + 32 * i, qv);  // raw rows: scaled in place below
            st(kdst + 32 * i, kv);
            st(vdst + 32 * i, ld(value + 32 * i));
        }
        qsq[t] = Q6_Vsf_equals_Vqf32(qs);
        ksq[t] = Q6_Vsf_equals_Vqf32(ks);
    }
    alignas(128) float qscale[C], kscale[C];
    const float epsilon = p.epsilon, query_scale = p.query_scale;
    // Vectorized 32-token rsqrt (exact 23-bit qf32, 3 Newton steps): eliminates 64 scalar sqrtf + 64 fdiv per head-block!
    HVX_Vector rs[2] = {lane_sums32(qsq), lane_sums32(ksq)};
    if (p.norm_add) {
        const HVX_Vector veps = hvx_f32(epsilon);
        rs[0] = Q6_Vsf_vadd_VsfVsf(rs[0], veps);
        rs[1] = Q6_Vsf_vadd_VsfVsf(rs[1], veps);
    } else {
        const HVX_Vector veps2 = hvx_f32(epsilon * epsilon);
        rs[0] = Q6_Vsf_vmax_VsfVsf(rs[0], veps2);
        rs[1] = Q6_Vsf_vmax_VsfVsf(rs[1], veps2);
    }
    hvx_rsqrt_n(rs);
    *reinterpret_cast<HVX_Vector *>(qscale) = Q6_Vsf_equals_Vqf32(hvx_vmpy_qf32_scalar(rs[0], query_scale));
    *reinterpret_cast<HVX_Vector *>(kscale) = rs[1];
    for (unsigned t = 0; t < C; ++t) {
        float *kdst = g_rows.k[h] + t * HD, *qdst = g_rows.q[h] + t * HD, *vdst = g_rows.v[h] + t * HD;
        if (int64_t(t) >= rows) {  // padding: zero rows, beta 0, log decay 0
            for (unsigned i = 0; i < NV; ++i) {
                st(kdst + 32 * i, Q6_V_vzero());
                st(qdst + 32 * i, Q6_V_vzero());
                st(vdst + 32 * i, Q6_V_vzero());
            }
            b.beta[h * C + t] = 0.0f;
            b.log_decay[h * C + t] = 0.0f;
            continue;
        }
        const HVX_Vector qs = hvx_f32(qscale[t]), ks = hvx_f32(kscale[t]);
        for (unsigned i = 0; i < NV; ++i) {
            st(kdst + 32 * i, vmul(ld(kdst + 32 * i), ks));
            st(qdst + 32 * i, vmul(ld(qdst + 32 * i), qs));
        }
        const float *gate = p.gates + (start + t) * 2 * value_heads + 2 * h;
        b.beta[h * C + t] = gate[0];
        b.log_decay[h * C + t] = gate[1];
    }
}

struct run_args {
    uint8_t *area;
    uint32_t config;
    unsigned heads;
    float *state;               // FlagMega layout, `heads` x 128 x 128
    float *out;                 // core rows: out + t * out_stride + h * 128
    int64_t out_stride;
    bool first, last;           // first block of the call: load the states; last: store them
    unsigned rows = C;          // the block's real tokens (the rest padded: no effect on the state)
    uint8_t *scratch = nullptr; // phased form: pool_parts x SCRATCH_PART bytes of VTCM for the prepared rows
    uint8_t *stage = nullptr;   // phased form: pool_parts x 2 x SCRATCH_PART bytes of VTCM for the raw rows (UDMA)
};

// One block of every head (the calling thread holds HVX and HMX).
inline void run(const run_args &a) {
    const block &b = g_block;
    uint8_t *base = a.area, *cfg = base + TILE;
    uint8_t *sarea = cfg + a.config;
    uint8_t *wb = sarea + STATES;                     // per output tile n: [V_n, S_0n..S_3n, Delta_n]
    uint8_t *ae = wb + 24 * TILE;                     // activation [I | -gamma K_0..3]
    uint8_t *ao = ae + 5 * TILE;                      // activation [gamma Q_0..3 | M.QK^T]
    uint8_t *pk = ao + 5 * TILE, *pq = pk + 4 * TILE; // K, Q as activations
    uint8_t *pkt = pq + 4 * TILE;                     // K^T as weights
    uint8_t *pktr = pkt + 4 * TILE;                   // K^T diag(exp(g_31 - g_j)) as activations
    uint8_t *ptb = pktr + 4 * TILE;                   // (I + A)^-1 diag(b)
    uint8_t *pe = ptb + TILE;                         // E as weights [4 n]
    uint8_t *qko = pe + 4 * TILE, *kko = qko + TILE, *tmp = kko + TILE;
    static_assert(24 + 5 + 5 + 4 + 4 + 4 + 4 + 1 + 4 + 3 == WORK_TILES, "work tiles");
    const uint32_t cfg_offset = uint32_t(cfg - base);
    alignas(128) float am[C * C];
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
    // The identity activation tile (VTCM keeps nothing between leases).
    alignas(128) static uint16_t identity[TILE / 2];
    static bool identity_ready;
    if (!identity_ready) {
        for (unsigned p = 0; p < 16; ++p)
            for (unsigned c = 0; c < 32; ++c)
                for (unsigned r = 0; r < 2; ++r) identity[(p * 32 + c) * 2 + r] = (c == 2 * p + r) ? 0x3C00 : 0;
        identity_ready = true;
    }
    for (unsigned i = 0; i < TILE / 128; ++i)
        reinterpret_cast<HVX_Vector *>(ae)[i] = reinterpret_cast<const HVX_Vector *>(identity)[i];
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b), zero = Q6_V_vzero(),
                     one = hvx_f32(1.0f), floor_arg = hvx_f32(-87.0f);
    for (unsigned h = 0; h < a.heads; ++h) {
        const float *K = b.k + size_t(h) * C * HD, *Q = b.q + size_t(h) * C * HD, *V = b.v + size_t(h) * C * HD;
        const float *lg = b.log_decay + h * C, *bet = b.beta + h * C;
        if (h + 1 < a.heads) {  // the next head's rows into L2
            const uint64_t ctl = (uint64_t(HD * 4) << 32) | (uint64_t(HD * 4) << 16) | C;
            Q6_l2fetch_AP(const_cast<float *>(K + C * HD), ctl);
            Q6_l2fetch_AP(const_cast<float *>(Q + C * HD), ctl);
            Q6_l2fetch_AP(const_cast<float *>(V + C * HD), ctl);
        }
        HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(h) * HD * HD * 4);
        if (a.first) load_state(a.state + size_t(h) * HD * HD, S);
        // gates: g (log of the cumulative decay), gamma, exp(g_31 - g_j), b
        alignas(128) float g[C], gam[C], bb[C];
        float sum = 0.0f;
        for (unsigned t = 0; t < C; ++t) { sum += lg[t]; g[t] = sum; bb[t] = bet[t]; }
        const HVX_Vector G = *reinterpret_cast<const HVX_Vector *>(g), Bv = *reinterpret_cast<const HVX_Vector *>(bb);
        *reinterpret_cast<HVX_Vector *>(gam) = hvx_exp(Q6_Vsf_vmax_VsfVsf(G, floor_arg));
        const HVX_Vector Rv = hvx_exp(Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(g[C - 1]), G), floor_arg));
        const float glast = gam[C - 1];
        // packs
        for (unsigned d = 0; d < 4; ++d)
            for (unsigned p = 0; p < 16; ++p) {
                const unsigned t0 = 2 * p, t1 = t0 + 1;
                const HVX_Vector k0 = ld(K + t0 * HD + 32 * d), k1 = ld(K + t1 * HD + 32 * d);
                const HVX_Vector q0 = ld(Q + t0 * HD + 32 * d), q1 = ld(Q + t1 * HD + 32 * d);
                reinterpret_cast<HVX_Vector *>(pk + d * TILE)[p] = pack(k0, k1);
                reinterpret_cast<HVX_Vector *>(pq + d * TILE)[p] = pack(q0, q1);
                reinterpret_cast<HVX_Vector *>(ae + (1 + d) * TILE)[p] =
                    pack(vmul(k0, hvx_f32(-gam[t0])), vmul(k1, hvx_f32(-gam[t1])));
                reinterpret_cast<HVX_Vector *>(ao + d * TILE)[p] =
                    pack(vmul(q0, hvx_f32(gam[t0])), vmul(q1, hvx_f32(gam[t1])));
            }
        for (unsigned n = 0; n < 4; ++n)
            for (unsigned p = 0; p < 16; ++p) {
                HVX_Vector *w = reinterpret_cast<HVX_Vector *>(wb + n * 6 * TILE);
                w[p] = pack(ld(V + (2 * p) * HD + 32 * n), ld(V + (2 * p + 1) * HD + 32 * n));
                for (unsigned d = 0; d < 4; ++d) {
                    const unsigned i0 = 32 * d + 2 * p;
                    w[(1 + d) * 16 + p] = pack(S[i0 * NV + n], S[(i0 + 1) * NV + n]);
                }
            }
        for (unsigned d = 0; d < 4; ++d) {
            HVX_Vector r[32];  // block d of K, transposed: r[i] = column 32d + i over the tokens
            for (unsigned c = 0; c < C; ++c) r[c] = ld(K + c * HD + 32 * d);
            transpose32(r);
            for (unsigned p = 0; p < 16; ++p) {
                reinterpret_cast<HVX_Vector *>(pkt + d * TILE)[p] = pack(r[2 * p], r[2 * p + 1]);
                reinterpret_cast<HVX_Vector *>(pktr + d * TILE)[p] = pack(vmul(r[2 * p], Rv), vmul(r[2 * p + 1], Rv));
            }
        }
        // Q K^T and K K^T
        hexkl_micro_hmx_acc_clear_f16();
        mm(pq, pkt, 4);
        if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(qko - base))) __builtin_trap();
        hexkl_micro_hmx_acc_clear_f16();
        mm(pk, pkt, 4);
        if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(kko - base))) __builtin_trap();
        // rows: M . QK^T (packed into ao[4]) and A (FP32)
        for (unsigned q = 0; q < 16; ++q) {
            const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(qko)[q]);
            const HVX_VectorPair wk = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(kko)[q]);
            HVX_Vector mq[2];
            for (unsigned par = 0; par < 2; ++par) {
                const unsigned t = 2 * q + par;
                const HVX_Vector x = Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(g[t]), G), floor_arg);
                const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t)), zero, hvx_exp(x));
                mq[par] = vmul(m, par ? Q6_V_hi_W(wq) : Q6_V_lo_W(wq));
                const HVX_Vector arow = vmul(vmul(m, par ? Q6_V_hi_W(wk) : Q6_V_lo_W(wk)), hvx_f32(bb[t]));
                *reinterpret_cast<HVX_Vector *>(am + t * C) =
                    Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t) - 1)), zero, arow);
            }
            reinterpret_cast<HVX_Vector *>(ao + 4 * TILE)[q] = pack(mq[0], mq[1]);
        }
        // T = (I + A)^-1 by forward substitution, columns scaled by b
        HVX_Vector tv[C];
        for (unsigned t = 0; t < C; ++t) {
            HVX_Vector r = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(lanes, Q6_V_vsplat_R(t)), one, zero);
            for (unsigned j = 0; j < t; ++j) r = vsub(r, vmul(hvx_f32(am[t * C + j]), tv[j]));
            tv[t] = r;
        }
        for (unsigned q = 0; q < 16; ++q)
            reinterpret_cast<HVX_Vector *>(ptb)[q] = pack(vmul(tv[2 * q], Bv), vmul(tv[2 * q + 1], Bv));
        // E, Delta, O
        for (unsigned n = 0; n < 4; ++n) {
            hexkl_micro_hmx_acc_clear_f16();
            mm(ae, wb + n * 6 * TILE, 5);
            if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(pe + n * TILE - base))) __builtin_trap();
        }
        for (unsigned n = 0; n < 4; ++n) {
            hexkl_micro_hmx_acc_clear_f16();
            mm(ptb, pe + n * TILE, 1);
            if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(wb + (n * 6 + 5) * TILE - base))) __builtin_trap();
        }
        if (a.out) {
            for (unsigned n = 0; n < 4; ++n) {
                hexkl_micro_hmx_acc_clear_f16();
                mm(ao, wb + (n * 6 + 1) * TILE, 5);
                if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(tmp - base))) __builtin_trap();
                for (unsigned q = 0; q < 16; ++q) {
                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(tmp)[q]);
                    st(a.out + (2 * q) * a.out_stride + h * HD + 32 * n, Q6_V_lo_W(w));
                    st(a.out + (2 * q + 1) * a.out_stride + h * HD + 32 * n, Q6_V_hi_W(w));
                }
            }
        }
        // S = gamma_31 S + K^T diag(r) Delta
        const HVX_Vector gl = hvx_f32(glast);
        for (unsigned it = 0; it < 4; ++it)
            for (unsigned n = 0; n < 4; ++n) {
                hexkl_micro_hmx_acc_clear_f16();
                mm(pktr + it * TILE, wb + (n * 6 + 5) * TILE, 1);
                if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(tmp - base))) __builtin_trap();
                for (unsigned q = 0; q < 16; ++q) {
                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(tmp)[q]);
                    const unsigned i0 = 32 * it + 2 * q;
                    S[i0 * NV + n] = vadd(vmul(S[i0 * NV + n], gl), Q6_V_lo_W(w));
                    S[(i0 + 1) * NV + n] = vadd(vmul(S[(i0 + 1) * NV + n], gl), Q6_V_hi_W(w));
                }
            }
        if (a.last && !gdn_spec_verify_active()) store_state(S, a.state + size_t(h) * HD * HD);
    }
}


// ---- phased form: the same per-head operations, HVX phases over the pool ----
// Per head a VTCM area of HEAD_TILES tiles: [wb 24 | ae 5 | ao 5 | pk 4 | pq 4 |
// pkt 4 | pktr 4 | ptb 1 | pe 4 | qko 1 | kko 1 | o 4 | supd 16].
constexpr uint32_t HEAD_TILES = 77;
inline uint32_t phased_area_bytes(uint32_t config, unsigned heads) {
    return TILE + config + STATES + heads * HEAD_TILES * TILE;
}
struct head_tiles {
    uint8_t *wb, *ae, *ao, *pk, *pq, *pkt, *pktr, *ptb, *pe, *qko, *kko, *o, *supd;
};
inline head_tiles tiles_of(uint8_t *work, unsigned h) {
    uint8_t *t = work + size_t(h) * HEAD_TILES * TILE;
    head_tiles r;
    r.wb = t; t += 24 * TILE;
    r.ae = t; t += 5 * TILE;
    r.ao = t; t += 5 * TILE;
    r.pk = t; t += 4 * TILE;
    r.pq = t; t += 4 * TILE;
    r.pkt = t; t += 4 * TILE;
    r.pktr = t; t += 4 * TILE;
    r.ptb = t; t += TILE;
    r.pe = t; t += 4 * TILE;
    r.qko = t; t += TILE;
    r.kko = t; t += TILE;
    r.o = t; t += 4 * TILE;
    r.supd = t;
    return r;
}
// Per head values carried between phases.
struct head_gates {
    alignas(128) float g[C];
    alignas(128) float bb[C];
    float glast;
};
inline head_gates g_head_gates[MAX_HEADS];

inline const uint16_t *identity_tile() {
    alignas(128) static uint16_t identity[TILE / 2];
    static bool ready;
    if (!ready) {
        for (unsigned p = 0; p < 16; ++p)
            for (unsigned c = 0; c < 32; ++c)
                for (unsigned r = 0; r < 2; ++r) identity[(p * 32 + c) * 2 + r] = (c == 2 * p + r) ? 0x3C00 : 0;
        ready = true;
    }
    return identity;
}

// Phase A, head h: gates, the state load (first block), packs and transposes.
inline void phase_gates_packs(const run_args &a, uint8_t *sarea, uint8_t *work, unsigned h, bool share = false,
                              unsigned prev = 0, int64_t next = -1, const float *const *staged = nullptr,
                              const prep_args *pa_in = nullptr) {
    const prep_args &pa = pa_in ? *pa_in : g_prep;
    // The head's block inputs (into the part's VTCM rows); the next head's rows into L2 (unless staged).
    if (!staged) prep_prefetch(pa, next < 0 ? int64_t(h) + 1 : next);
    if (staged) prep_head(pa, h, share, staged[0], staged[1], staged[2]);
    else prep_head(pa, h, share);
    const block &b = g_block;
    const head_tiles T = tiles_of(work, h);
    head_gates &hg = g_head_gates[h];
    const float *K = g_rows.k[h], *Q = g_rows.q[h], *V = g_rows.v[h];
    const float *lg = b.log_decay + h * C, *bet = b.beta + h * C;
    const HVX_Vector floor_arg = hvx_f32(-87.0f);
    HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(h) * HD * HD * 4);
    if (a.first) load_state(a.state + size_t(h) * HD * HD, S);
    const uint16_t *identity = identity_tile();
    for (unsigned i = 0; i < TILE / 128; ++i)
        reinterpret_cast<HVX_Vector *>(T.ae)[i] = reinterpret_cast<const HVX_Vector *>(identity)[i];
    alignas(128) float gam[C];
    float sum = 0.0f;
    for (unsigned t = 0; t < C; ++t) { sum += lg[t]; hg.g[t] = sum; hg.bb[t] = bet[t]; }
    const HVX_Vector G = *reinterpret_cast<const HVX_Vector *>(hg.g);
    HVX_Vector gr_exp[2] = {
        Q6_Vsf_vmax_VsfVsf(G, floor_arg),
        Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[C - 1]), G), floor_arg),
    };
    hvx_exp_n(gr_exp);
    *reinterpret_cast<HVX_Vector *>(gam) = gr_exp[0];
    const HVX_Vector Rv = gr_exp[1];
    hg.glast = gam[C - 1];
    if (share) {  // pk, pq and pkt of the previous head (same key head): the same tiles
        const head_tiles P = tiles_of(work, prev);
        for (unsigned i = 0; i < 4 * TILE / 128; ++i) {
            reinterpret_cast<HVX_Vector *>(T.pk)[i] = reinterpret_cast<const HVX_Vector *>(P.pk)[i];
            reinterpret_cast<HVX_Vector *>(T.pq)[i] = reinterpret_cast<const HVX_Vector *>(P.pq)[i];
            reinterpret_cast<HVX_Vector *>(T.pkt)[i] = reinterpret_cast<const HVX_Vector *>(P.pkt)[i];
        }
    }
#if __HEXAGON_ARCH__ >= 81
    // v81 fast path: scale packed FP16 tiles directly with pipelined 64-wide Vqf16 (avoids slow -mhvx-ieee-fp Vhf_vmpy!).
    auto f16_pair_splat = [](float even_v, float odd_v) __attribute__((always_inline)) -> HVX_Vector {
        _Float16 he = static_cast<_Float16>(even_v), ho = static_cast<_Float16>(odd_v);
        uint16_t be, bo;
        memcpy(&be, &he, 2); memcpy(&bo, &ho, 2);
        return Q6_V_vsplat_R(static_cast<int32_t>((uint32_t(bo) << 16) | uint32_t(be)));
    };
    HVX_Vector neg_gam_pair[16], pos_gam_pair[16];
    for (unsigned p = 0; p < 16; ++p) {
        neg_gam_pair[p] = f16_pair_splat(-gam[2 * p], -gam[2 * p + 1]);
        pos_gam_pair[p] = f16_pair_splat(gam[2 * p], gam[2 * p + 1]);
    }
    if (!share) {
        for (unsigned d = 0; d < 4; ++d) {
            for (unsigned p = 0; p < 16; ++p) {
                const unsigned t0 = 2 * p, t1 = t0 + 1;
                const HVX_Vector pk_p = pack(ld(K + t0 * HD + 32 * d), ld(K + t1 * HD + 32 * d));
                const HVX_Vector pq_p = pack(ld(Q + t0 * HD + 32 * d), ld(Q + t1 * HD + 32 * d));
                reinterpret_cast<HVX_Vector *>(T.pk + d * TILE)[p] = pk_p;
                reinterpret_cast<HVX_Vector *>(T.pq + d * TILE)[p] = pq_p;
                reinterpret_cast<HVX_Vector *>(T.ae + (1 + d) * TILE)[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk_p, neg_gam_pair[p]));
                reinterpret_cast<HVX_Vector *>(T.ao + d * TILE)[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq_p, pos_gam_pair[p]));
            }
        }
    } else {
        for (unsigned d = 0; d < 4; ++d) {
            const auto *pk_src = reinterpret_cast<const HVX_Vector *>(T.pk + d * TILE);
            const auto *pq_src = reinterpret_cast<const HVX_Vector *>(T.pq + d * TILE);
            auto *ae_dst = reinterpret_cast<HVX_Vector *>(T.ae + (1 + d) * TILE);
            auto *ao_dst = reinterpret_cast<HVX_Vector *>(T.ao + d * TILE);
            for (unsigned p = 0; p < 16; ++p) {
                ae_dst[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk_src[p], neg_gam_pair[p]));
                ao_dst[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq_src[p], pos_gam_pair[p]));
            }
        }
    }
    for (unsigned n = 0; n < 4; ++n)
        for (unsigned p = 0; p < 16; ++p) {
            HVX_Vector *w = reinterpret_cast<HVX_Vector *>(T.wb + n * 6 * TILE);
            w[p] = pack(ld(V + (2 * p) * HD + 32 * n), ld(V + (2 * p + 1) * HD + 32 * n));
            for (unsigned d = 0; d < 4; ++d) {
                const unsigned i0 = 32 * d + 2 * p;
                w[(1 + d) * 16 + p] = pack(S[i0 * NV + n], S[(i0 + 1) * NV + n]);
            }
        }
    const HVX_Vector rv_hf = pack(Rv, Rv);
    if (!share) {
        for (unsigned d = 0; d < 4; ++d) {
            HVX_Vector r[32];
            for (unsigned c = 0; c < C; ++c) r[c] = ld(K + c * HD + 32 * d);
            transpose32(r);
            for (unsigned p = 0; p < 16; ++p) {
                const HVX_Vector kt_p = pack(r[2 * p], r[2 * p + 1]);
                reinterpret_cast<HVX_Vector *>(T.pkt + d * TILE)[p] = kt_p;
                reinterpret_cast<HVX_Vector *>(T.pktr + d * TILE)[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kt_p, rv_hf));
            }
        }
    } else {
        for (unsigned d = 0; d < 4; ++d) {
            const auto *pkt_src = reinterpret_cast<const HVX_Vector *>(T.pkt + d * TILE);
            auto *pktr_dst = reinterpret_cast<HVX_Vector *>(T.pktr + d * TILE);
            for (unsigned p = 0; p < 16; ++p) pktr_dst[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pkt_src[p], rv_hf));
        }
    }
#else
    for (unsigned d = 0; d < 4; ++d)
        for (unsigned p = 0; p < 16; ++p) {
            const unsigned t0 = 2 * p, t1 = t0 + 1;
            const HVX_Vector k0 = ld(K + t0 * HD + 32 * d), k1 = ld(K + t1 * HD + 32 * d);
            const HVX_Vector q0 = ld(Q + t0 * HD + 32 * d), q1 = ld(Q + t1 * HD + 32 * d);
            if (!share) {
                reinterpret_cast<HVX_Vector *>(T.pk + d * TILE)[p] = pack(k0, k1);
                reinterpret_cast<HVX_Vector *>(T.pq + d * TILE)[p] = pack(q0, q1);
            }
            reinterpret_cast<HVX_Vector *>(T.ae + (1 + d) * TILE)[p] =
                pack(vmul(k0, hvx_f32(-gam[t0])), vmul(k1, hvx_f32(-gam[t1])));
            reinterpret_cast<HVX_Vector *>(T.ao + d * TILE)[p] =
                pack(vmul(q0, hvx_f32(gam[t0])), vmul(q1, hvx_f32(gam[t1])));
        }
    for (unsigned n = 0; n < 4; ++n)
        for (unsigned p = 0; p < 16; ++p) {
            HVX_Vector *w = reinterpret_cast<HVX_Vector *>(T.wb + n * 6 * TILE);
            w[p] = pack(ld(V + (2 * p) * HD + 32 * n), ld(V + (2 * p + 1) * HD + 32 * n));
            for (unsigned d = 0; d < 4; ++d) {
                const unsigned i0 = 32 * d + 2 * p;
                w[(1 + d) * 16 + p] = pack(S[i0 * NV + n], S[(i0 + 1) * NV + n]);
            }
        }
    for (unsigned d = 0; d < 4; ++d) {
        HVX_Vector r[32];
        for (unsigned c = 0; c < C; ++c) r[c] = ld(K + c * HD + 32 * d);
        transpose32(r);
        for (unsigned p = 0; p < 16; ++p) {
            if (!share) reinterpret_cast<HVX_Vector *>(T.pkt + d * TILE)[p] = pack(r[2 * p], r[2 * p + 1]);
            reinterpret_cast<HVX_Vector *>(T.pktr + d * TILE)[p] = pack(vmul(r[2 * p], Rv), vmul(r[2 * p + 1], Rv));
        }
    }
#endif
}

// Phase C, head h: M . QK^T, A, the forward substitution and diag(b).
inline void phase_solve(uint8_t *work, unsigned h) {
    const head_tiles T = tiles_of(work, h);
    const head_gates &hg = g_head_gates[h];
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b), zero = Q6_V_vzero(),
                     one = hvx_f32(1.0f), floor_arg = hvx_f32(-87.0f);
    const HVX_Vector G = *reinterpret_cast<const HVX_Vector *>(hg.g), Bv = *reinterpret_cast<const HVX_Vector *>(hg.bb);
    alignas(128) float am[C * C];
    // Batch 4 rows at a time through hvx_exp_n<4> (4x pipeline overlap vs scalar 1-vector hvx_exp!).
    for (unsigned q = 0; q < 16; q += 2) {
        const HVX_VectorPair wq0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.qko)[q]);
        const HVX_VectorPair wk0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.kko)[q]);
        const HVX_VectorPair wq1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.qko)[q + 1]);
        const HVX_VectorPair wk1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(T.kko)[q + 1]);
        const unsigned t0 = 2 * q;
        HVX_Vector ex[4] = {
            Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[t0 + 0]), G), floor_arg),
            Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[t0 + 1]), G), floor_arg),
            Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[t0 + 2]), G), floor_arg),
            Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[t0 + 3]), G), floor_arg),
        };
        hvx_exp_n(ex);
        const HVX_Vector qv[4] = {Q6_V_lo_W(wq0), Q6_V_hi_W(wq0), Q6_V_lo_W(wq1), Q6_V_hi_W(wq1)};
        const HVX_Vector kv[4] = {Q6_V_lo_W(wk0), Q6_V_hi_W(wk0), Q6_V_lo_W(wk1), Q6_V_hi_W(wk1)};
        HVX_Vector mq[4];
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned t = t0 + k;
            const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t)), zero, ex[k]);
            mq[k] = vmul(m, qv[k]);
            const HVX_Vector arow = vmul(vmul(m, kv[k]), hvx_f32(hg.bb[t]));
            *reinterpret_cast<HVX_Vector *>(am + t * C) =
                Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t) - 1)), zero, arow);
        }
        reinterpret_cast<HVX_Vector *>(T.ao + 4 * TILE)[q] = pack(mq[0], mq[1]);
        reinterpret_cast<HVX_Vector *>(T.ao + 4 * TILE)[q + 1] = pack(mq[2], mq[3]);
    }
    HVX_Vector tv[C];
    tv[0] = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(lanes, Q6_V_vsplat_R(0)), one, zero);
    for (unsigned t = 1; t < C; ++t) {
        const float *__restrict ar = am + t * C;
        HVX_Vector base = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VwVw(lanes, Q6_V_vsplat_R(int(t))), one, zero);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        // Exact 23-bit qf32 forward substitution with scalar-broadcast Q6_Vqf32_vmpy_VsfRsf (no vsplat, 2 ops/iter!)
        auto f32b = [](float x) __attribute__((always_inline)) -> int32_t { int32_t b; memcpy(&b, &x, 4); return b; };
        HVX_Vector acc0 = Q6_Vqf32_vmpy_VsfRsf(tv[0], f32b(ar[0]));
        if (t > 1) {
            HVX_Vector acc1 = Q6_Vqf32_vmpy_VsfRsf(tv[1], f32b(ar[1]));
            unsigned j = 2;
            for (; j + 1 < t; j += 2) {
                acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfRsf(tv[j], f32b(ar[j])));
                acc1 = Q6_Vqf32_vadd_Vqf32Vqf32(acc1, Q6_Vqf32_vmpy_VsfRsf(tv[j + 1], f32b(ar[j + 1])));
            }
            if (j < t) acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, Q6_Vqf32_vmpy_VsfRsf(tv[j], f32b(ar[j])));
            acc0 = Q6_Vqf32_vadd_Vqf32Vqf32(acc0, acc1);
        }
        tv[t] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(base, Q6_Vsf_equals_Vqf32(acc0)));
#else
        HVX_Vector r0 = base, r1 = zero;
        unsigned j = 0;
        for (; j + 1 < t; j += 2) {
            r0 = vsub(r0, vmul(hvx_f32(ar[j]), tv[j]));
            r1 = vsub(r1, vmul(hvx_f32(ar[j + 1]), tv[j + 1]));
        }
        if (j < t) r0 = vsub(r0, vmul(hvx_f32(ar[j]), tv[j]));
        tv[t] = vadd(r0, r1);
#endif
    }
    for (unsigned q = 0; q < 16; ++q)
        reinterpret_cast<HVX_Vector *>(T.ptb)[q] = pack(vmul(tv[2 * q], Bv), vmul(tv[2 * q + 1], Bv));
}

// Phase E, head h: the output rows and the state update (state store on the last block).
inline void phase_outputs(const run_args &a, uint8_t *sarea, uint8_t *work, unsigned h) {
    const head_tiles T = tiles_of(work, h);
    HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(h) * HD * HD * 4);
    if (a.out) {
        // Non-temporal aligned stores avoid 4 MB DDR RFO thrashing L2 on a.out!
        const bool nt_ok = !((reinterpret_cast<uintptr_t>(a.out + h * HD) | (a.out_stride * 4)) & 127);
        const HVX_VectorPred q_all = hvx_pred_all_true();
        for (unsigned n = 0; n < 4; ++n) {
            const auto *o_tile = reinterpret_cast<const HVX_Vector *>(T.o + n * TILE);
            float *const dst_col = a.out + h * HD + 32 * n;
            if (nt_ok) {
                for (unsigned q = 0; q < 16 && 2 * q < a.rows; ++q) {
                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(o_tile[q]);
                    hvx_store_nt_aligned(dst_col + (2 * q) * a.out_stride, Q6_V_lo_W(w), q_all);
                    if (2 * q + 1 < a.rows) hvx_store_nt_aligned(dst_col + (2 * q + 1) * a.out_stride, Q6_V_hi_W(w), q_all);
                }
            } else {
                for (unsigned q = 0; q < 16 && 2 * q < a.rows; ++q) {
                    const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(o_tile[q]);
                    st(dst_col + (2 * q) * a.out_stride, Q6_V_lo_W(w));
                    if (2 * q + 1 < a.rows) st(dst_col + (2 * q + 1) * a.out_stride, Q6_V_hi_W(w));
                }
            }
        }
    }
    const float gl_f = g_head_gates[h].glast;
    int32_t gl_bits;
    memcpy(&gl_bits, &gl_f, 4);
    const HVX_Vector gl = Q6_V_vsplat_R(gl_bits);
    (void)gl;
    for (unsigned it = 0; it < 4; ++it)
        for (unsigned n = 0; n < 4; ++n) {
            const auto *supd_v = reinterpret_cast<const HVX_Vector *>(T.supd + (it * 4 + n) * TILE);
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(supd_v[q]);
                const unsigned i0 = 32 * it + 2 * q;
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                S[i0 * NV + n] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfRsf(S[i0 * NV + n], gl_bits), Q6_V_lo_W(w)));
                S[(i0 + 1) * NV + n] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(
                    Q6_Vqf32_vmpy_VsfRsf(S[(i0 + 1) * NV + n], gl_bits), Q6_V_hi_W(w)));
#else
                S[i0 * NV + n] = vadd(vmul(S[i0 * NV + n], gl), Q6_V_lo_W(w));
                S[(i0 + 1) * NV + n] = vadd(vmul(S[(i0 + 1) * NV + n], gl), Q6_V_hi_W(w));
#endif
            }
        }
    if (a.last && !gdn_spec_verify_active()) store_state(S, a.state + size_t(h) * HD * HD);
}

// HMX phases on the calling thread (HVX and HMX locked meanwhile).
template <class Body>
inline void with_hmx(uint8_t *base, uint32_t cfg_offset, Body &&body) {
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (!hmx_lock()) __builtin_trap();
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
    body();
    hmx_unlock();
    if (hvx_locked) qurt_hvx_unlock();
}

inline void acc_to(uint8_t *base, uint32_t cfg_offset, uint8_t *dst) {
    if (hexkl_micro_hmx_acc_read_f16(base, cfg_offset, uint32_t(dst - base))) __builtin_trap();
}

// One block of every head: HVX phases over the pool, HMX phases here.
// Per pool part: a ring of UDMA descriptors for the staged rows (a head stages up to three transfers and the
// next head's are issued before the current ones are waited for).
struct stage_ring {
    udma_descriptor d[64];
    udma_descriptor *tail;
    unsigned next;
};
alignas(128) inline stage_ring g_stage_rings[pool_parts];
inline udma_descriptor *stage_rows(stage_ring &r, const float *src, float *dst, unsigned rows, int64_t src_stride,
                                   bool src_bypass = false) {
    if (!r.tail) r.tail = &r.d[63];
    udma_descriptor *x = &r.d[r.next++ % 64];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;
    x->src_bypass = src_bypass ? 1u : 0u;
    x->src = src;
    x->dst = dst;
    x->row_size = HD * 4;
    x->nrows = rows;
    x->src_stride = unsigned(src_stride * 4);
    x->dst_stride = HD * 4;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

inline udma_descriptor *stage_rows_fp16(stage_ring &r, const _Float16 *src, _Float16 *dst, unsigned rows,
                                        int64_t src_stride, bool src_bypass = false) {
    if (!r.tail) r.tail = &r.d[63];
    udma_descriptor *x = &r.d[r.next++ % 64];
    memset(x, 0, sizeof(*x));
    x->desc_size = 1;
    x->src_bypass = src_bypass ? 1u : 0u;
    x->src = src;
    x->dst = dst;
    x->row_size = HD * 2;
    x->nrows = rows;
    x->src_stride = unsigned(src_stride * 2);
    x->dst_stride = HD * 2;
    __asm__ __volatile__(" release(%0):at" : : "r"(x));
    __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(r.tail), "r"(x));
    r.tail = x;
    return x;
}

// ---- the dataflow form of run_phased (default; FTT_GDN_SERIAL_PHASES: the serial phases) ----
struct gdn_flow_item {
    uint16_t h, b;
};
constexpr unsigned GDN_FLOW_Q_SZ = 64;  // >= 2 * MAX_HEADS -> never wraps (at most MAX_HEADS heads in flight)
struct gdn_flow {
    unsigned heads;
    alignas(64) unsigned a_done[MAX_HEADS];       // monotonic 0..nblocks: phase A of head h written
    alignas(64) unsigned c_done[MAX_HEADS];       // monotonic 0..nblocks: phase C (solve) of head h written
    alignas(64) unsigned e_done_head[MAX_HEADS];  // monotonic 0..nblocks: phase E (outputs+state) of head h written
    alignas(64) unsigned q1[MAX_HEADS];           // legacy single-block queue
    alignas(64) gdn_flow_item q1_all[GDN_FLOW_Q_SZ];
    alignas(64) unsigned q1_pub, q1_claim;
    alignas(64) unsigned q2[MAX_HEADS];           // legacy single-block queue
    alignas(64) gdn_flow_item q2_all[GDN_FLOW_Q_SZ];
    alignas(64) unsigned q2_pub, q2_claim;
    alignas(64) unsigned e_done;                  // total head-blocks whose outputs and state are written
};
inline gdn_flow g_flow;
inline void flow_reset(unsigned heads) {
    gdn_flow &f = g_flow;
    for (unsigned h = 0; h < heads; ++h) f.a_done[h] = f.c_done[h] = f.e_done_head[h] = 0;
    f.q1_pub = f.q1_claim = f.q2_pub = f.q2_claim = f.e_done = 0;
}
inline void flow_spin() { __asm__ __volatile__("pause(#8)" ::: "memory"); }
// Claim the next published entry of a queue (false: none waiting).
inline bool flow_claim(unsigned *claim, const unsigned *pub, unsigned &index) {
    unsigned c = __atomic_load_n(claim, __ATOMIC_RELAXED);
    while (c < __atomic_load_n(pub, __ATOMIC_ACQUIRE))
        if (__atomic_compare_exchange_n(claim, &c, c + 1, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
            index = c;
            return true;
        }
    return false;
}
// One HVX phase if one is ready: a head's outputs first (they end the block), else a solve.
inline bool flow_hvx_one(const run_args &a, uint8_t *sarea, uint8_t *work) {
    gdn_flow &f = g_flow;
    unsigned i;
    if (flow_claim(&f.q2_claim, &f.q2_pub, i)) {
        phase_outputs(a, sarea, work, f.q2[i]);
        __atomic_fetch_add(&f.e_done, 1u, __ATOMIC_RELEASE);
        return true;
    }
    if (flow_claim(&f.q1_claim, &f.q1_pub, i)) {
        const unsigned h = f.q1[i];
        phase_solve(work, h);
        __atomic_store_n(&f.c_done[h], 1u, __ATOMIC_RELEASE);
        return true;
    }
    return false;
}
inline void flow_hvx(const run_args &a, uint8_t *sarea, uint8_t *work) {
    gdn_flow &f = g_flow;
    while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < f.heads)
        if (!flow_hvx_one(a, sarea, work)) flow_spin();
}
// A read of the tile HMX wrote last before its readers are told (as hmx2_consume's publish).
inline void flow_probe(const uint8_t *tile) {
    const HVX_Vector probe = *reinterpret_cast<const volatile HVX_Vector *>(tile);
    (void)probe;
}
inline void flow_hmx(const run_args &a, uint8_t *base, uint32_t cfg_offset, uint8_t *sarea, uint8_t *work) {
    gdn_flow &f = g_flow;
    const unsigned heads = f.heads;
    bool h1[MAX_HEADS] = {}, h2[MAX_HEADS] = {};
    unsigned n1 = 0, n2 = 0;
    bool hvx_locked = false;
    if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
    if (!hmx_lock()) __builtin_trap();
    if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
    // 1-head delayed HMX probe: overlaps previous head's HMX acc_read drain with the next head's mm()!
    bool has_p1 = false, has_p2 = false;
    unsigned p1_h = 0, p2_h = 0;
    const uint8_t *p1_tile = nullptr, *p2_tile = nullptr;
    auto flush_pending = [&]() {
        if (has_p1) {
            flow_probe(p1_tile);
            f.q1[n1] = p1_h;
            __atomic_store_n(&f.q1_pub, ++n1, __ATOMIC_RELEASE);
            has_p1 = false;
        }
        if (has_p2) {
            flow_probe(p2_tile);
            f.q2[n2] = p2_h;
            __atomic_store_n(&f.q2_pub, ++n2, __ATOMIC_RELEASE);
            has_p2 = false;
        }
    };
    while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < heads) {
        bool issued = false;
        for (unsigned h = 0; n1 + unsigned(has_p1) < heads && h < heads && !issued; ++h) {  // QK^T and KK^T of a prepared head
            if (h1[h] || !__atomic_load_n(&f.a_done[h], __ATOMIC_ACQUIRE)) continue;
            const head_tiles T = tiles_of(work, h);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pq, T.pkt, 4);
            acc_to(base, cfg_offset, T.qko);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pk, T.pkt, 4);
            acc_to(base, cfg_offset, T.kko);
            flush_pending();
            h1[h] = true;
            p1_h = h;
            p1_tile = T.kko;
            has_p1 = true;
            issued = true;
        }
        for (unsigned h = 0; n2 + unsigned(has_p2) < heads && h < heads && !issued; ++h) {  // the block products of a solved head
            if (h2[h] || !__atomic_load_n(&f.c_done[h], __ATOMIC_ACQUIRE)) continue;
            const head_tiles T = tiles_of(work, h);
            for (unsigned n = 0; n < 4; ++n) {  // E
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ae, T.wb + n * 6 * TILE, 5);
                acc_to(base, cfg_offset, T.pe + n * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // Delta
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ptb, T.pe + n * TILE, 1);
                acc_to(base, cfg_offset, T.wb + (n * 6 + 5) * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // O
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ao, T.wb + (n * 6 + 1) * TILE, 5);
                acc_to(base, cfg_offset, T.o + n * TILE);
            }
            for (unsigned it = 0; it < 4; ++it)  // K^T diag(r) Delta
                for (unsigned n = 0; n < 4; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    mm(T.pktr + it * TILE, T.wb + (n * 6 + 5) * TILE, 1);
                    acc_to(base, cfg_offset, T.supd + (it * 4 + n) * TILE);
                }
            flush_pending();
            h2[h] = true;
            p2_h = h;
            p2_tile = T.supd + 15 * TILE;
            has_p2 = true;
            issued = true;
        }
        if (!issued) {
            if (has_p1 || has_p2) {
                flush_pending();
            } else if (!flow_hvx_one(a, sarea, work)) {
                flow_spin();
            }
        }
    }
    flush_pending();
    hmx_unlock();
    if (hvx_locked) qurt_hvx_unlock();
}

inline void run_phased(const run_args &a) {
    uint8_t *base = a.area, *cfg = base + TILE;
    uint8_t *sarea = cfg + a.config, *work = sarea + STATES;
    const uint32_t cfg_offset = uint32_t(cfg - base);
    const unsigned heads = a.heads;
    // Visiting order of phase A: tiled key heads in value-head pairs (h, h + key_heads), so both value
    // heads of a key head fall on one part one after the other.
    const prep_args &gp = g_prep;
    const bool pairs = gp.tiled && gp.key_heads * 2 == int64_t(heads);
    auto order = [&](int64_t i) -> int64_t { return pairs ? (i >> 1) + (i & 1) * gp.key_heads : i; };
#if defined(FTT_GDN_SERIAL_PHASES)
    parallel_for(heads, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t h = order(i);
            if (i == begin) prep_prefetch(g_prep, h);
            if (a.scratch) {  // this part's VTCM rows (part = the range starting at begin)
                const int64_t part = (begin * pool_parts + heads - 1) / heads;
                float *rows = reinterpret_cast<float *>(a.scratch + part * SCRATCH_PART);
                g_rows.k[h] = rows;
                g_rows.q[h] = rows + C * HD;
                g_rows.v[h] = rows + 2 * C * HD;
            }
#if !defined(FTT_GDN_NO_STAGE)
            // The raw rows of head h are in this part's stage buffer (i - begin) % 2 (issued one head ahead).
            const float *staged[3] = {nullptr, nullptr, nullptr};
            const int64_t part_s = (begin * pool_parts + heads - 1) / heads;
            const prep_args &pa = g_prep;
            const int64_t rows_s = pa.tokens - pa.start < int64_t(C) ? pa.tokens - pa.start : int64_t(C);
            const bool staging = a.stage && rows_s > 0 && pa.qkv_stride * 4 <= 0xffff;
            auto shared_of = [&](int64_t idx) {  // whether visit idx reuses the previous head's k/q
#if defined(FTT_GDN_NO_SHARE)
                return false;
#endif
                if (idx <= begin || !a.scratch) return false;
                const int64_t hh = order(idx), hq = order(idx - 1);
                return (pa.tiled ? hh % pa.key_heads : hh / pa.repeats) == (pa.tiled ? hq % pa.key_heads : hq / pa.repeats);
            };
            udma_descriptor *const *pending = nullptr;
            static udma_descriptor *g_pending[pool_parts][2][3];
            auto issue = [&](int64_t idx) {
                const int64_t hh = order(idx), kk = pa.tiled ? hh % pa.key_heads : hh / pa.repeats;
                float *buf = reinterpret_cast<float *>(a.stage + (part_s * 2 + (idx - begin) % 2) * SCRATCH_PART);
                const float *row = pa.qkv + pa.start * pa.qkv_stride;
                udma_descriptor **slot = g_pending[part_s][(idx - begin) % 2];
                const bool sh = shared_of(idx);
                slot[0] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + kk * HD, buf, unsigned(rows_s), pa.qkv_stride);
                slot[1] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + pa.key_heads * HD + kk * HD, buf + C * HD, unsigned(rows_s), pa.qkv_stride);
                slot[2] = stage_rows(g_stage_rings[part_s], row + 2 * pa.key_heads * HD + hh * HD, buf + 2 * C * HD, unsigned(rows_s), pa.qkv_stride);
            };
            if (staging) {
                if (i == begin) issue(i);
                if (i + 1 < end) issue(i + 1);
                udma_descriptor **slot = g_pending[part_s][(i - begin) % 2];
                for (int k = 0; k < 3; ++k) if (slot[k]) udma_wait(slot[k]);
                const float *buf = reinterpret_cast<const float *>(a.stage + (part_s * 2 + (i - begin) % 2) * SCRATCH_PART);
                staged[0] = buf; staged[1] = buf + C * HD; staged[2] = buf + 2 * C * HD;
            }
            (void)pending;
#endif
            bool share = false;
            const int64_t hp = i > begin ? order(i - 1) : -1;
#if !defined(FTT_GDN_NO_SHARE)
            if (a.scratch && hp >= 0) {
                const prep_args &p = g_prep;
                const int64_t kh = p.tiled ? h % p.key_heads : h / p.repeats;
                const int64_t kp = p.tiled ? hp % p.key_heads : hp / p.repeats;
                share = kh == kp && g_rows.k[h] == g_rows.k[hp] && g_rows.q[h] == g_rows.q[hp];
            }
#endif
#if !defined(FTT_GDN_NO_STAGE)
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads), staged[2] ? staged : nullptr);
#else
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads));
#endif
        }
    });
    with_hmx(base, cfg_offset, [&] {
        for (unsigned h = 0; h < heads; ++h) {
            const head_tiles T = tiles_of(work, h);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pq, T.pkt, 4);
            acc_to(base, cfg_offset, T.qko);
            hexkl_micro_hmx_acc_clear_f16();
            mm(T.pk, T.pkt, 4);
            acc_to(base, cfg_offset, T.kko);
        }
    });
    parallel_for(heads, [&](int64_t begin, int64_t end) {
        for (int64_t h = begin; h < end; ++h) phase_solve(work, unsigned(h));
    });
    with_hmx(base, cfg_offset, [&] {
        for (unsigned h = 0; h < heads; ++h) {
            const head_tiles T = tiles_of(work, h);
            for (unsigned n = 0; n < 4; ++n) {  // E
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ae, T.wb + n * 6 * TILE, 5);
                acc_to(base, cfg_offset, T.pe + n * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // Delta
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ptb, T.pe + n * TILE, 1);
                acc_to(base, cfg_offset, T.wb + (n * 6 + 5) * TILE);
            }
            for (unsigned n = 0; n < 4; ++n) {  // O
                hexkl_micro_hmx_acc_clear_f16();
                mm(T.ao, T.wb + (n * 6 + 1) * TILE, 5);
                acc_to(base, cfg_offset, T.o + n * TILE);
            }
            for (unsigned it = 0; it < 4; ++it)  // K^T diag(r) Delta
                for (unsigned n = 0; n < 4; ++n) {
                    hexkl_micro_hmx_acc_clear_f16();
                    mm(T.pktr + it * TILE, T.wb + (n * 6 + 5) * TILE, 1);
                    acc_to(base, cfg_offset, T.supd + (it * 4 + n) * TILE);
                }
        }
    });
    parallel_for(heads, [&](int64_t begin, int64_t end) {
        for (int64_t h = begin; h < end; ++h) phase_outputs(a, sarea, work, unsigned(h));
    });
#else
    // Phase A of the visits [begin, end): one pool part's contiguous range, as in the serial form
    // (its k/q sharing and staging run one head ahead within the range).
    auto phase_a = [&](int64_t begin, int64_t end, unsigned part_s) {
        for (int64_t i = begin; i < end; ++i) {
            const int64_t h = order(i);
            if (i == begin) prep_prefetch(g_prep, h);
            if (a.scratch) {  // this part's VTCM rows
                float *rows = reinterpret_cast<float *>(a.scratch + part_s * SCRATCH_PART);
                g_rows.k[h] = rows;
                g_rows.q[h] = rows + C * HD;
                g_rows.v[h] = rows + 2 * C * HD;
            }
#if !defined(FTT_GDN_NO_STAGE)
            // The raw rows of head h are in this part's stage buffer (i - begin) % 2 (issued one head ahead).
            const float *staged[3] = {nullptr, nullptr, nullptr};
            const prep_args &pa = g_prep;
            const int64_t rows_s = pa.tokens - pa.start < int64_t(C) ? pa.tokens - pa.start : int64_t(C);
            const bool staging = a.stage && rows_s > 0 && pa.qkv_stride * 4 <= 0xffff;
            auto shared_of = [&](int64_t idx) {  // whether visit idx reuses the previous head's k/q
#if defined(FTT_GDN_NO_SHARE)
                return false;
#endif
                if (idx <= begin || !a.scratch) return false;
                const int64_t hh = order(idx), hq = order(idx - 1);
                return (pa.tiled ? hh % pa.key_heads : hh / pa.repeats) == (pa.tiled ? hq % pa.key_heads : hq / pa.repeats);
            };
            udma_descriptor *const *pending = nullptr;
            static udma_descriptor *g_pending[pool_parts][2][3];
            auto issue = [&](int64_t idx) {
                const int64_t hh = order(idx), kk = pa.tiled ? hh % pa.key_heads : hh / pa.repeats;
                float *buf = reinterpret_cast<float *>(a.stage + (part_s * 2 + (idx - begin) % 2) * SCRATCH_PART);
                const float *row = pa.qkv + pa.start * pa.qkv_stride;
                udma_descriptor **slot = g_pending[part_s][(idx - begin) % 2];
                const bool sh = shared_of(idx);
                slot[0] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + kk * HD, buf, unsigned(rows_s), pa.qkv_stride);
                slot[1] = sh ? nullptr : stage_rows(g_stage_rings[part_s], row + pa.key_heads * HD + kk * HD, buf + C * HD, unsigned(rows_s), pa.qkv_stride);
                slot[2] = stage_rows(g_stage_rings[part_s], row + 2 * pa.key_heads * HD + hh * HD, buf + 2 * C * HD, unsigned(rows_s), pa.qkv_stride);
            };
            if (staging) {
                if (i == begin) issue(i);
                if (i + 1 < end) issue(i + 1);
                udma_descriptor **slot = g_pending[part_s][(i - begin) % 2];
                for (int k = 0; k < 3; ++k) if (slot[k]) udma_wait(slot[k]);
                const float *buf = reinterpret_cast<const float *>(a.stage + (part_s * 2 + (i - begin) % 2) * SCRATCH_PART);
                staged[0] = buf; staged[1] = buf + C * HD; staged[2] = buf + 2 * C * HD;
            }
            (void)pending;
#endif
            bool share = false;
            const int64_t hp = i > begin ? order(i - 1) : -1;
#if !defined(FTT_GDN_NO_SHARE)
            if (a.scratch && hp >= 0) {
                const prep_args &p = g_prep;
                const int64_t kh = p.tiled ? h % p.key_heads : h / p.repeats;
                const int64_t kp = p.tiled ? hp % p.key_heads : hp / p.repeats;
                share = kh == kp && g_rows.k[h] == g_rows.k[hp] && g_rows.q[h] == g_rows.q[hp];
            }
#endif
#if !defined(FTT_GDN_NO_STAGE)
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads), staged[2] ? staged : nullptr);
#else
            phase_gates_packs(a, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                              i + 1 < end ? order(i + 1) : int64_t(heads));
#endif
            __atomic_store_n(&g_flow.a_done[h], 1u, __ATOMIC_RELEASE);  // its tiles are written
        }
    };
    // Then a dataflow over the heads instead of four pool-wide phases: per head the same operations
    // in the same order (so the same results). Part 0 immediately enters flow_hmx (zero HMX idle wait!)
    // while parts 1..parts-1 run phase A in key-head pairs and then join flow_hvx.
    gdn_flow &f = g_flow;
    f.heads = heads;
    if (!pool_start()) {  // no workers (jobs run serially): phase A of every head, then the rest here
        phase_a(0, heads, 0);
        flow_hmx(a, base, cfg_offset, sarea, work);
        flow_reset(heads);
        return;
    }
    const bool keep_pairs = pairs || (!gp.tiled && gp.repeats == 2 && (heads % 2 == 0));
    struct job_t {
        decltype(phase_a) *pa;
        const run_args *a;
        uint8_t *base, *sarea, *work;
        uint32_t cfg_offset;
        bool keep_pairs;
    } job{&phase_a, &a, base, sarea, work, cfg_offset, keep_pairs};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &j = *static_cast<job_t *>(opaque);
        if (part == 0) {
            if (parts == 1) (*j.pa)(0, g_flow.heads, 0);
            flow_hmx(*j.a, j.base, j.cfg_offset, j.sarea, j.work);
            return;
        }
        const unsigned w = part - 1, nw = parts - 1;
        const int64_t n = g_flow.heads;
        int64_t b0, b1;
        if (j.keep_pairs) {
            const int64_t np = n / 2;
            b0 = 2 * (np * w / nw);
            b1 = 2 * (np * (w + 1) / nw);
        } else {
            b0 = n * w / nw;
            b1 = n * (w + 1) / nw;
        }
        (*j.pa)(b0, b1, part);
        flow_hvx(*j.a, j.sarea, j.work);
    }, &job);
    flow_reset(heads);
#endif
}
// Persistent cross-block dataflow across ALL nblocks: ONE parallel_parts + ONE hmx_lock,
// per-head monotonic a_done/c_done/e_done_head counters -> eliminates (nblocks-1) barriers,
// hmx_lock/unlock calls, and all inter-block HMX/HVX pipeline drain/cold-start bubbles!
inline void run_phased_all(uint8_t *area, uint32_t config, unsigned heads, float *state, float *core,
                           int64_t core_stride, int64_t tokens, uint8_t *scratch, uint8_t *stage,
                           const prep_args &gp_base) {
#if defined(FTT_GDN_SERIAL_PHASES)
    for (int64_t start = 0; start < tokens; start += C) {
        g_prep = gp_base;
        g_prep.start = start;
        for (int64_t h = 0; h < int64_t(heads); ++h) rows_in_block(h);
        const run_args args{area, config, heads, state, core + start * core_stride, core_stride,
                            start == 0, start + C >= tokens,
                            unsigned(tokens - start < int64_t(C) ? tokens - start : int64_t(C)), scratch, stage};
        run_phased(args);
    }
#else
    if (!pool_start()) {
        for (int64_t start = 0; start < tokens; start += C) {
            g_prep = gp_base;
            g_prep.start = start;
            for (int64_t h = 0; h < int64_t(heads); ++h) rows_in_block(h);
            const run_args args{area, config, heads, state, core + start * core_stride, core_stride,
                                start == 0, start + C >= tokens,
                                unsigned(tokens - start < int64_t(C) ? tokens - start : int64_t(C)), scratch, stage};
            run_phased(args);
        }
        return;
    }
    (void)identity_tile();  // initialize once before parallel_parts
    const bool use_bypass = stage && (uint64_t(tokens) * uint64_t(gp_base.qkv_stride) * 4u >= 2u * 1024u * 1024u);
    if (use_bypass) {
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        hmx_w8a8::ddr_bypass_flush_if_needed(gp_base.qkv, uint64_t(tokens) * uint64_t(gp_base.qkv_stride) * 4u);
#else
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
#endif
    }
    for (int64_t h = 0; h < int64_t(heads); ++h) rows_in_block(h);
    uint8_t *base = area, *cfg = base + TILE;
    uint8_t *sarea = cfg + config, *work = sarea + STATES;
    const uint32_t cfg_offset = uint32_t(cfg - base);
    const unsigned nblocks = unsigned((tokens + C - 1) / C);
    const unsigned total_items = nblocks * heads;
    const bool pairs = gp_base.tiled && gp_base.key_heads * 2 == int64_t(heads);
    const bool keep_pairs = pairs || (!gp_base.tiled && gp_base.repeats == 2 && (heads % 2 == 0));
    auto order = [&](int64_t i) -> int64_t { return pairs ? (i >> 1) + (i & 1) * gp_base.key_heads : i; };
    auto make_blk_args = [&](unsigned b) -> run_args {
        const int64_t start = int64_t(b) * C;
        return run_args{area, config, heads, state, core ? core + start * core_stride : nullptr, core_stride,
                        b == 0, b + 1 == nblocks,
                        unsigned(tokens - start < int64_t(C) ? tokens - start : int64_t(C)), scratch, stage};
    };
    auto hvx_one_all = [&]() -> bool {
        gdn_flow &f = g_flow;
        unsigned idx;
        if (flow_claim(&f.q2_claim, &f.q2_pub, idx)) {
            const gdn_flow_item it = f.q2_all[idx & (GDN_FLOW_Q_SZ - 1)];
            const run_args ab = make_blk_args(it.b);
            phase_outputs(ab, sarea, work, it.h);
            __atomic_store_n(&f.e_done_head[it.h], unsigned(it.b) + 1u, __ATOMIC_RELEASE);
            __atomic_fetch_add(&f.e_done, 1u, __ATOMIC_RELEASE);
            return true;
        }
        if (flow_claim(&f.q1_claim, &f.q1_pub, idx)) {
            const gdn_flow_item it = f.q1_all[idx & (GDN_FLOW_Q_SZ - 1)];
            phase_solve(work, it.h);
            __atomic_store_n(&f.c_done[it.h], unsigned(it.b) + 1u, __ATOMIC_RELEASE);
            return true;
        }
        return false;
    };

    gdn_flow &f = g_flow;
    f.heads = heads;
    auto body = [&](unsigned part, unsigned parts) {
        if (part == 0) {
            unsigned h1_done[MAX_HEADS] = {}, h2_done[MAX_HEADS] = {};
            unsigned n1 = 0, n2 = 0;
            bool hvx_locked = false;
            if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
            if (!hmx_lock()) __builtin_trap();
            if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
            bool has_p1 = false, has_p2 = false;
            gdn_flow_item p1_it = {}, p2_it = {};
            const uint8_t *p1_tile = nullptr, *p2_tile = nullptr;
            auto flush_pending = [&]() {
                if (has_p1) {
                    flow_probe(p1_tile);
                    f.q1_all[n1 & (GDN_FLOW_Q_SZ - 1)] = p1_it;
                    __atomic_store_n(&f.q1_pub, ++n1, __ATOMIC_RELEASE);
                    has_p1 = false;
                }
                if (has_p2) {
                    flow_probe(p2_tile);
                    f.q2_all[n2 & (GDN_FLOW_Q_SZ - 1)] = p2_it;
                    __atomic_store_n(&f.q2_pub, ++n2, __ATOMIC_RELEASE);
                    has_p2 = false;
                }
            };
            while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < total_items) {
                bool issued = false;
                for (unsigned h = 0; n1 + unsigned(has_p1) < total_items && h < heads && !issued; ++h) {
                    const unsigned b = h1_done[h];
                    if (b >= nblocks || __atomic_load_n(&f.a_done[h], __ATOMIC_ACQUIRE) <= b) continue;
                    const head_tiles T = tiles_of(work, h);
                    hexkl_micro_hmx_acc_clear_f16();
                    mm(T.pq, T.pkt, 4);
                    acc_to(base, cfg_offset, T.qko);
                    hexkl_micro_hmx_acc_clear_f16();
                    mm(T.pk, T.pkt, 4);
                    acc_to(base, cfg_offset, T.kko);
                    flush_pending();
                    h1_done[h] = b + 1u;
                    p1_it = {uint16_t(h), uint16_t(b)};
                    p1_tile = T.kko;
                    has_p1 = true;
                    issued = true;
                }
                for (unsigned h = 0; n2 + unsigned(has_p2) < total_items && h < heads && !issued; ++h) {
                    const unsigned b = h2_done[h];
                    if (b >= nblocks || __atomic_load_n(&f.c_done[h], __ATOMIC_ACQUIRE) <= b) continue;
                    const head_tiles T = tiles_of(work, h);
                    for (unsigned n = 0; n < 4; ++n) {  // E
                        hexkl_micro_hmx_acc_clear_f16();
                        mm(T.ae, T.wb + n * 6 * TILE, 5);
                        acc_to(base, cfg_offset, T.pe + n * TILE);
                    }
                    for (unsigned n = 0; n < 4; ++n) {  // Delta
                        hexkl_micro_hmx_acc_clear_f16();
                        mm(T.ptb, T.pe + n * TILE, 1);
                        acc_to(base, cfg_offset, T.wb + (n * 6 + 5) * TILE);
                    }
                    if (core) {
                        for (unsigned n = 0; n < 4; ++n) {  // O
                            hexkl_micro_hmx_acc_clear_f16();
                            mm(T.ao, T.wb + (n * 6 + 1) * TILE, 5);
                            acc_to(base, cfg_offset, T.o + n * TILE);
                        }
                    }
                    for (unsigned it = 0; it < 4; ++it)  // K^T diag(r) Delta
                        for (unsigned n = 0; n < 4; ++n) {
                            hexkl_micro_hmx_acc_clear_f16();
                            mm(T.pktr + it * TILE, T.wb + (n * 6 + 5) * TILE, 1);
                            acc_to(base, cfg_offset, T.supd + (it * 4 + n) * TILE);
                        }
                    flush_pending();
                    h2_done[h] = b + 1u;
                    p2_it = {uint16_t(h), uint16_t(b)};
                    p2_tile = T.supd + 15 * TILE;
                    has_p2 = true;
                    issued = true;
                }
                if (!issued) {
                    if (has_p1 || has_p2) {
                        flush_pending();
                    } else if (!hvx_one_all()) {
                        flow_spin();
                    }
                }
            }
            flush_pending();
            hmx_unlock();
            if (hvx_locked) qurt_hvx_unlock();
            return;
        }
        const unsigned w = part - 1, nw = parts - 1;
        const int64_t n = int64_t(heads);
        int64_t b0, b1;
        if (keep_pairs) {
            const int64_t np = n / 2;
            b0 = 2 * (np * w / nw);
            b1 = 2 * (np * (w + 1) / nw);
        } else {
            b0 = n * w / nw;
            b1 = n * (w + 1) / nw;
        }
        static udma_descriptor *g_pend_all[pool_parts][2][3];
        for (unsigned b = 0; b < nblocks; ++b) {
            prep_args pa = gp_base;
            pa.start = int64_t(b) * C;
            const run_args ab = make_blk_args(b);
            const int64_t rows_s = pa.tokens - pa.start < int64_t(C) ? pa.tokens - pa.start : int64_t(C);
            const bool staging = stage && rows_s > 0 && pa.qkv_stride * 4 <= 0xffff;
            auto shared_of = [&](int64_t idx) {
#if defined(FTT_GDN_NO_SHARE)
                return false;
#endif
                if (idx <= b0 || !scratch) return false;
                const int64_t hh = order(idx), hq = order(idx - 1);
                return (pa.tiled ? hh % pa.key_heads : hh / pa.repeats) == (pa.tiled ? hq % pa.key_heads : hq / pa.repeats);
            };
            auto issue = [&](int64_t idx) {
                const int64_t hh = order(idx), kk = pa.tiled ? hh % pa.key_heads : hh / pa.repeats;
                float *buf = reinterpret_cast<float *>(stage + (part * 2 + (idx - b0) % 2) * SCRATCH_PART);
                const float *row = pa.qkv + pa.start * pa.qkv_stride;
                udma_descriptor **slot = g_pend_all[part][(idx - b0) % 2];
                const bool sh = shared_of(idx);
                slot[0] = sh ? nullptr : stage_rows(g_stage_rings[part], row + kk * HD, buf, unsigned(rows_s), pa.qkv_stride, use_bypass);
                slot[1] = sh ? nullptr : stage_rows(g_stage_rings[part], row + pa.key_heads * HD + kk * HD, buf + C * HD, unsigned(rows_s), pa.qkv_stride, use_bypass);
                slot[2] = stage_rows(g_stage_rings[part], row + 2 * pa.key_heads * HD + hh * HD, buf + 2 * C * HD, unsigned(rows_s), pa.qkv_stride, use_bypass);
            };
            for (int64_t i = b0; i < b1; ++i) {
                const int64_t h = order(i);
                const float *staged[3] = {nullptr, nullptr, nullptr};
#if !defined(FTT_GDN_NO_STAGE)
                if (staging) {
                    if (i == b0) issue(i);
                    if (i + 1 < b1) issue(i + 1);
                }
#endif
                // Wait for head h's previous block phase_outputs to finish (helping drain q2/q1 meanwhile!)
                if (b > 0) {
                    while (__atomic_load_n(&f.e_done_head[h], __ATOMIC_ACQUIRE) < b)
                        if (!hvx_one_all()) flow_spin();
                }
                if (scratch) {
                    float *rows = reinterpret_cast<float *>(scratch + part * SCRATCH_PART);
                    g_rows.k[h] = rows;
                    g_rows.q[h] = rows + C * HD;
                    g_rows.v[h] = rows + 2 * C * HD;
                }
#if !defined(FTT_GDN_NO_STAGE)
                if (staging) {
                    udma_descriptor **slot = g_pend_all[part][(i - b0) % 2];
                    for (int k = 0; k < 3; ++k) if (slot[k]) udma_wait(slot[k]);
                    const float *buf = reinterpret_cast<const float *>(stage + (part * 2 + (i - b0) % 2) * SCRATCH_PART);
                    staged[0] = buf; staged[1] = buf + C * HD; staged[2] = buf + 2 * C * HD;
                }
#endif
                bool share = false;
                const int64_t hp = i > b0 ? order(i - 1) : -1;
#if !defined(FTT_GDN_NO_SHARE)
                if (scratch && hp >= 0) {
                    const int64_t kh = pa.tiled ? h % pa.key_heads : h / pa.repeats;
                    const int64_t kp = pa.tiled ? hp % pa.key_heads : hp / pa.repeats;
                    share = kh == kp && g_rows.k[h] == g_rows.k[hp] && g_rows.q[h] == g_rows.q[hp];
                }
#endif
                phase_gates_packs(ab, sarea, work, unsigned(h), share, unsigned(hp < 0 ? 0 : hp),
                                  i + 1 < b1 ? order(i + 1) : int64_t(heads), staged[2] ? staged : nullptr, &pa);
                __atomic_store_n(&f.a_done[h], b + 1u, __ATOMIC_RELEASE);
            }
        }
        while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < total_items)
            if (!hvx_one_all()) flow_spin();
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(body) *>(o))(p, ps); }, &body);
    flow_reset(heads);
#if defined(FTT_HEXAGON_W8A8_HMX) && defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
    if (core) hmx_w8a8::ddr_bypass_drop_overlap(core, uint64_t(tokens) * uint64_t(core_stride) * 4u);
#endif
#endif
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
// ============================================================================
// v81 C=64 Chunked WY GDN Kernel (2x fewer state packs/updates, block-2x2
// triangular inversion, zero mxclracc.hf, zero stage->scratch copy, batched
// HMX probes, and 2D UDMA dst_bypass=1 output writeback hidden behind S update)
// ============================================================================
constexpr unsigned C64 = 64;
constexpr unsigned C64_GRP = 16;          // 16 head-slots per group (fits 5.9 MiB <= 8 MiB VTCM)
constexpr uint32_t C64_HEAD_TILES = 94;   // 16(wb_s/supd) + 8*6(pq,pk,pkt,pktr,gk/o,gq/d) + 3+3 + 8(ks/vp)+8(qs) + 3(mq)+5(T)
constexpr uint32_t C64_VBUF_BYTES = C64 * HD * 2;       // 16 KiB per head-slot (compact FP16 V!)
constexpr uint32_t C64_STAGE_SLOT = 3 * C64 * HD * 4;   // 96 KiB per ping-pong stage buffer (Q, K, V)
constexpr uint32_t C64_OUT_SLOT   = C64 * HD * 4;       // 32 KiB per worker output staging buffer

struct head_tiles_c64 {
    uint8_t *wb_s;    // 16 tiles (H1: S0[4n+d]; H2: reused as supd[4it+n])
    uint8_t *pq;      // 8 tiles  (pq0[4], pq1[4])
    uint8_t *pk;      // 8 tiles  (pk0[4], pk1[4])
    uint8_t *pkt;     // 8 tiles  (pkt0[4], pkt1[4])
    uint8_t *pktr;    // 8 tiles  (per it=0..3: [Kr0^T(it), Kr1^T(it)] contiguous for K=2 mm!)
    uint8_t *gk;      // 8 tiles  (H1: gk0[4], gk1[4]; H2: reused as o_intra[2*n + 0/1])
    uint8_t *gq;      // 8 tiles  (H1: gq0[4], gq1[4]; H2: reused as delta[2*n + 0/1])
    uint8_t *qko;     // 3 tiles  (QK_00, QK_10, QK_11)
    uint8_t *kko;     // 3 tiles  (KK_00, KK_10, KK_11)
    uint8_t *ks;      // 8 tiles  (H1: ks[2*n + 0/1]; Phase C: overwritten in-place by vp[2*n + 0/1]!)
    uint8_t *qs;      // 8 tiles  (H1: qs[2*n + 0/1])
    uint8_t *mq;      // 3 tiles  (mq_00, mq_10, mq_11 — mq_10 & mq_11 contiguous for K=2 mm!)
    uint8_t *Tmat;    // 5 tiles  (T_00, T_10, T_11, negA_10, tmp — T_10 & T_11 contiguous for K=2 mm!)
};

inline head_tiles_c64 tiles_of_c64(uint8_t *work, unsigned s) {
    uint8_t *t = work + size_t(s) * C64_HEAD_TILES * TILE;
    head_tiles_c64 r;
    r.wb_s = t; t += 16 * TILE;
    r.pq   = t; t += 8 * TILE;
    r.pk   = t; t += 8 * TILE;
    r.pkt  = t; t += 8 * TILE;
    r.pktr = t; t += 8 * TILE;
    r.gk   = t; t += 8 * TILE;
    r.gq   = t; t += 8 * TILE;
    r.qko  = t; t += 3 * TILE;
    r.kko  = t; t += 3 * TILE;
    r.ks   = t; t += 8 * TILE;
    r.qs   = t; t += 8 * TILE;
    r.mq   = t; t += 3 * TILE;
    r.Tmat = t;
    return r;
}

struct head_gates_c64 {
    alignas(128) float g[C64];
    alignas(128) float bb[C64];
    float glast;
};
inline head_gates_c64 g_head_gates_c64[C64_GRP];

inline uint32_t c64_vtcm_bytes(uint32_t config, unsigned g_cnt) {
    uint32_t off = TILE + config;
    off += g_cnt * HD * HD * 4u;                   // states (g_cnt x 64 KiB)
    off += g_cnt * C64_HEAD_TILES * TILE;          // work tiles (g_cnt x 188 KiB)
    off = (off + 2047u) & ~2047u;
    off += g_cnt * C64_VBUF_BYTES;                 // per-slot FP32 V (g_cnt x 32 KiB)
    off += pool_parts * 2u * C64_STAGE_SLOT;       // ping-pong Q/K/V UDMA stage
    off += pool_parts * 2u * C64_OUT_SLOT;         // ping-pong per-worker O 2D UDMA writeback stage
    return off;
}

// Fast exact-qf32 2-row-pair FP16 triangular inversion of (I + A) -> HMX FP16 tile (4.1x fewer steps, 0 spills!).
inline void solve_tri32_c64_hf(const uint16_t *__restrict a_hf, uint8_t *__restrict dst_tile) {
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_one_f16 = Q6_Vh_vsplat_R(0x3C00);
    auto *dst = reinterpret_cast<HVX_Vector *>(dst_tile);
    alignas(128) HVX_Vector a_l1[16];
    {
        const HVX_Vector a0 = Q6_V_vmux_QVV(Q6_Q_vsetq2_R(2), v_one_f16, v_zero);
        const HVX_Vector neg_l1 = Q6_Vh_vsplat_R(int32_t(a_hf[32u] ^ 0x8000u));
        const HVX_VectorPred q1_0 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(4), Q6_Q_vsetq2_R(2));
        const HVX_VectorPred q1_1 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8), Q6_Q_vsetq2_R(6));
        HVX_Vector t0_out = Q6_V_vmux_QVV(q1_0, neg_l1, a0);
        t0_out = Q6_V_vmux_QVV(q1_1, v_one_f16, t0_out);
        a_l1[0] = t0_out;
        dst[0] = t0_out;
    }
    for (unsigned r = 1u; r < 16u; ++r) {
        const unsigned t0 = 2u * r, t1 = t0 + 1u;
        const uint32_t *__restrict l0_u32 = reinterpret_cast<const uint32_t *>(a_hf + t0 * 32u);
        const uint32_t *__restrict l1_u32 = reinterpret_cast<const uint32_t *>(a_hf + t1 * 32u);
        HVX_Vector inv0_lo = v_zero, inv0_hi = v_zero;
        HVX_Vector inv1_lo = v_zero, inv1_hi = v_zero;
        for (unsigned k2 = 0u; k2 < r; ++k2) {
            const HVX_Vector ak = a_l1[k2];
            const HVX_Vector w0 = Q6_V_vsplat_R(int32_t(l0_u32[k2]));
            const HVX_Vector w1 = Q6_V_vsplat_R(int32_t(l1_u32[k2]));
            const HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(w0, ak);
            const HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(w1, ak);
            inv0_lo = Q6_Vqf32_vsub_Vqf32Vqf32(inv0_lo, Q6_V_lo_W(p0));
            inv0_hi = Q6_Vqf32_vsub_Vqf32Vqf32(inv0_hi, Q6_V_hi_W(p0));
            inv1_lo = Q6_Vqf32_vsub_Vqf32Vqf32(inv1_lo, Q6_V_lo_W(p1));
            inv1_hi = Q6_Vqf32_vsub_Vqf32Vqf32(inv1_hi, Q6_V_hi_W(p1));
        }
        const HVX_Vector v_inv0_qf = Q6_Vqf32_vadd_Vqf32Vqf32(inv0_lo, inv0_hi);
        const HVX_Vector v_row0 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_zero, v_inv0_qf));
        const HVX_VectorPred q_diag0 = Q6_Q_and_QQn(Q6_Q_vsetq2_R(8u * r + 2u), Q6_Q_vsetq2_R(8u * r));
        const HVX_Vector a_even = Q6_V_vmux_QVV(q_diag0, v_one_f16, v_row0);

        const HVX_Vector lk_diag = Q6_Vh_vsplat_R(int32_t(a_hf[t1 * 32u + t0]));
        HVX_Vector v_inv1_qf = Q6_Vqf32_vadd_Vqf32Vqf32(inv1_lo, inv1_hi);
        v_inv1_qf = Q6_Vqf32_vsub_Vqf32Vqf32(v_inv1_qf, Q6_V_lo_W(Q6_Wqf32_vmpy_VhfVhf(lk_diag, a_even)));
        const HVX_Vector v_row1 = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(v_inv1_qf, v_zero));
        const HVX_VectorPred q_diag1 = (r == 15u)
            ? Q6_Q_not_Q(Q6_Q_vsetq2_R(126))
            : Q6_Q_and_QQn(Q6_Q_vsetq2_R(8u * r + 8u), Q6_Q_vsetq2_R(8u * r + 6u));
        const HVX_Vector t_out = Q6_V_vmux_QVV(q_diag1, v_one_f16, Q6_V_vor_VV(a_even, v_row1));
        a_l1[r] = t_out;
        dst[r] = t_out;
    }
}

// Fast 5-stage vshuff transpose of a 32x64 linear FP16 block into TWO contiguous 32x32 HMX FP16 tiles!
inline void transpose_fp16_pair_tiles(HVX_Vector *__restrict dst_tile0, HVX_Vector *__restrict dst_tile1,
                                      const uint8_t *__restrict src_base, size_t row_byte_stride) {
    for (unsigned g = 0; g < 4; ++g) {
        const uint8_t *p = src_base + size_t(8 * g) * row_byte_stride;
        HVX_Vector r0 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r1 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r2 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r3 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r4 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r5 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r6 = *reinterpret_cast<const HVX_Vector *>(p); p += row_byte_stride;
        HVX_Vector r7 = *reinterpret_cast<const HVX_Vector *>(p);
        const HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, -4);
        const HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, -4);
        const HVX_VectorPair p45 = Q6_W_vshuff_VVR(r5, r4, -4);
        const HVX_VectorPair p67 = Q6_W_vshuff_VVR(r7, r6, -4);
        const HVX_VectorPair p02 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -8);
        const HVX_VectorPair p13 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -8);
        const HVX_VectorPair p46 = Q6_W_vshuff_VVR(Q6_V_lo_W(p67), Q6_V_lo_W(p45), -8);
        const HVX_VectorPair p57 = Q6_W_vshuff_VVR(Q6_V_hi_W(p67), Q6_V_hi_W(p45), -8);
        const HVX_VectorPair p04 = Q6_W_vshuff_VVR(Q6_V_lo_W(p46), Q6_V_lo_W(p02), -16);
        const HVX_VectorPair p15 = Q6_W_vshuff_VVR(Q6_V_lo_W(p57), Q6_V_lo_W(p13), -16);
        const HVX_VectorPair p26 = Q6_W_vshuff_VVR(Q6_V_hi_W(p46), Q6_V_hi_W(p02), -16);
        const HVX_VectorPair p37 = Q6_W_vshuff_VVR(Q6_V_hi_W(p57), Q6_V_hi_W(p13), -16);
        dst_tile0[0 + g]  = Q6_V_lo_W(p04); dst_tile0[4 + g]  = Q6_V_hi_W(p04);
        dst_tile1[0 + g]  = Q6_V_lo_W(p15); dst_tile1[4 + g]  = Q6_V_hi_W(p15);
        dst_tile0[8 + g]  = Q6_V_lo_W(p26); dst_tile0[12 + g] = Q6_V_hi_W(p26);
        dst_tile1[8 + g]  = Q6_V_lo_W(p37); dst_tile1[12 + g] = Q6_V_hi_W(p37);
    }
    for (unsigned t = 0; t < 2; ++t) {
        HVX_Vector *dst = t ? dst_tile1 : dst_tile0;
        for (unsigned p0 = 0; p0 < 16; p0 += 4) {
            const HVX_VectorPair pab = Q6_W_vshuff_VVR(dst[p0 + 1], dst[p0 + 0], -32);
            const HVX_VectorPair pcd = Q6_W_vshuff_VVR(dst[p0 + 3], dst[p0 + 2], -32);
            const HVX_VectorPair out0 = Q6_W_vshuff_VVR(Q6_V_lo_W(pcd), Q6_V_lo_W(pab), -64);
            const HVX_VectorPair out1 = Q6_W_vshuff_VVR(Q6_V_hi_W(pcd), Q6_V_hi_W(pab), -64);
            dst[p0 + 0] = Q6_V_lo_W(out0); dst[p0 + 1] = Q6_V_hi_W(out0);
            dst[p0 + 2] = Q6_V_lo_W(out1); dst[p0 + 3] = Q6_V_hi_W(out1);
        }
    }
}

#if defined(FTT_GDN_C64_PROF)
struct gdn_c64_prof_t {
    uint64_t h1_us, h2_us, hmx_wait_us, hmx_steal_us;
    uint64_t a_us[8], a_b0_us[8], a_vg_us[8], a_qk_us[8], a_sib_us[8], c_us[8], e_us[8];
};
inline gdn_c64_prof_t g_gdn_c64_prof = {};
#endif

inline void phase_a_c64(const prep_args &pa, float *state_base, uint8_t *sarea, uint8_t *work, uint8_t *vbuf_base,
                        unsigned s, unsigned real_h, bool first_blk, bool share, unsigned prev_s,
                        float *q_st, float *k_st, const float *v_st, bool qkv_fp16 = false,
                        head_gates_c64 *hg_base = nullptr, const float *pre_bb = nullptr, const float *pre_ld = nullptr,
                        bool state_staged = false, unsigned prof_part = 0) {
    (void)prof_part;
    const int64_t rows = pa.tokens - pa.start < int64_t(C64) ? pa.tokens - pa.start : int64_t(C64);
    const head_tiles_c64 T = tiles_of_c64(work, s);
    head_gates_c64 &hg = hg_base ? hg_base[s] : g_head_gates_c64[s];
    HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(s) * HD * HD * 4);
#if defined(FTT_GDN_C64_PROF)
    const uint64_t _p0 = HAP_perf_get_time_us();
#endif
    bool state_is_zero = false;
    if (first_blk) {
        const float *st_src = state_staged ? reinterpret_cast<const float *>(T.pq) : (state_base + size_t(real_h) * HD * HD);
        const HVX_Vector *sv = reinterpret_cast<const HVX_Vector *>(st_src);
        HVX_Vector nz = Q6_V_vzero();
        for (unsigned i = 0; i < HD * NV; ++i) nz = Q6_V_vor_VV(nz, sv[i]);
        nz = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, 64));
        nz = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, 32));
        nz = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, 16));
        nz = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, 8));
        nz = Q6_V_vor_VV(nz, Q6_V_vror_VR(nz, 4));
        state_is_zero = (Q6_R_vextract_VR(nz, 0) == 0);
        if (state_is_zero) {
            const HVX_Vector z = Q6_V_vzero();
            for (unsigned i = 0; i < HD * NV; ++i) S[i] = z;
            HVX_Vector *wbs = reinterpret_cast<HVX_Vector *>(T.wb_s);
            for (unsigned i = 0; i < 16 * 16; ++i) wbs[i] = z;
        } else {
            load_state(st_src, S);
        }
    }
#if defined(FTT_GDN_C64_PROF)
    const uint64_t _p1 = HAP_perf_get_time_us();
    if (first_blk) g_gdn_c64_prof.a_b0_us[prof_part] += _p1 - _p0;
#endif

    // Store compact linear FP16 V into per-slot VTCM v_buf (16 KiB, zero widen on qkv_fp16!) and load gates.
    _Float16 *vdst_h = reinterpret_cast<_Float16 *>(vbuf_base + size_t(s) * C64_VBUF_BYTES);
    const _Float16 *vh_base = reinterpret_cast<const _Float16 *>(v_st) + C64 * HD;
    if (pre_bb && pre_ld && rows == int64_t(C64)) {
        if (qkv_fp16) {
            const HVX_Vector *__restrict vsrc = reinterpret_cast<const HVX_Vector *>(vh_base);
            HVX_Vector *__restrict vdst = reinterpret_cast<HVX_Vector *>(vdst_h);
            for (unsigned i = 0; i < C64 * 2; ++i) vdst[i] = vsrc[i];
        } else {
            for (unsigned t = 0; t < C64; ++t) {
                const HVX_Vector *vs = reinterpret_cast<const HVX_Vector *>(v_st + t * HD);
                HVX_Vector *vd = reinterpret_cast<HVX_Vector *>(vdst_h + t * HD);
                vd[0] = Q6_Vh_vdeal_Vh(pack(vs[0], vs[1]));
                vd[1] = Q6_Vh_vdeal_Vh(pack(vs[2], vs[3]));
            }
        }
        const float *bb_src = pre_bb + size_t(s) * size_t(pa.tokens) + size_t(pa.start);
        const float *ld_src = pre_ld + size_t(s) * size_t(pa.tokens) + size_t(pa.start);
        *reinterpret_cast<HVX_Vector *>(hg.bb) = *reinterpret_cast<const HVX_UVector *>(bb_src);
        *reinterpret_cast<HVX_Vector *>(hg.bb + 32) = *reinterpret_cast<const HVX_UVector *>(bb_src + 32);
        const HVX_Vector vzero = Q6_V_vzero();
        auto prefix32 = [&](HVX_Vector v) __attribute__((always_inline)) -> HVX_Vector {
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, vzero, 4));
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, vzero, 8));
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, vzero, 16));
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, vzero, 32));
            v = Q6_Vsf_vadd_VsfVsf(v, Q6_V_vlalign_VVR(v, vzero, 64));
            return v;
        };
        const HVX_Vector g0 = prefix32(*reinterpret_cast<const HVX_UVector *>(ld_src));
        const HVX_Vector g1_loc = prefix32(*reinterpret_cast<const HVX_UVector *>(ld_src + 32));
        const HVX_Vector g0_last = Q6_V_vsplat_R(Q6_R_vextract_VR(g0, 124));
        const HVX_Vector g1 = Q6_Vsf_vadd_VsfVsf(g1_loc, g0_last);
        *reinterpret_cast<HVX_Vector *>(hg.g) = g0;
        *reinterpret_cast<HVX_Vector *>(hg.g + 32) = g1;
    } else {
        float sum = 0.0f;
        for (unsigned t = 0; t < C64; ++t) {
            HVX_Vector *vd = reinterpret_cast<HVX_Vector *>(vdst_h + t * HD);
            if (int64_t(t) < rows) {
                if (qkv_fp16) {
                    const HVX_Vector *vh = reinterpret_cast<const HVX_Vector *>(vh_base + t * HD);
                    vd[0] = vh[0]; vd[1] = vh[1];
                } else {
                    const HVX_Vector *vs = reinterpret_cast<const HVX_Vector *>(v_st + t * HD);
                    vd[0] = Q6_Vh_vdeal_Vh(pack(vs[0], vs[1]));
                    vd[1] = Q6_Vh_vdeal_Vh(pack(vs[2], vs[3]));
                }
                const float *gate = pa.gates + (pa.start + t) * 2 * pa.value_heads + 2 * real_h;
                hg.bb[t] = gate[0];
                sum += gate[1];
                hg.g[t] = sum;
            } else {
                vd[0] = Q6_V_vzero(); vd[1] = Q6_V_vzero();
                hg.bb[t] = 0.0f;
                hg.g[t] = sum;
            }
        }
    }

    const HVX_Vector floor_arg = hvx_f32(-87.0f);
    const HVX_Vector G0 = *reinterpret_cast<const HVX_Vector *>(hg.g);
    const HVX_Vector G1 = *reinterpret_cast<const HVX_Vector *>(hg.g + 32);
    const HVX_Vector gl_v = hvx_f32(hg.g[C64 - 1]);
    HVX_Vector gr_exp[4] = {
        Q6_Vsf_vmax_VsfVsf(G0, floor_arg),
        Q6_Vsf_vmax_VsfVsf(G1, floor_arg),
        Q6_Vsf_vmax_VsfVsf(vsub(gl_v, G0), floor_arg),
        Q6_Vsf_vmax_VsfVsf(vsub(gl_v, G1), floor_arg),
    };
    hvx_exp_n(gr_exp);
    alignas(128) float gam[C64];
    *reinterpret_cast<HVX_Vector *>(gam) = gr_exp[0];
    *reinterpret_cast<HVX_Vector *>(gam + 32) = gr_exp[1];
    const HVX_Vector Rv0 = gr_exp[2], Rv1 = gr_exp[3];
    hg.glast = gam[C64 - 1];

    // Vectorized FP32->FP16 conversion for gam[0..63]: 2 HVX ops instead of 64 scalar soft-float calls!
    alignas(128) int32_t gam_h32[32];
    *reinterpret_cast<HVX_Vector *>(gam_h32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(gr_exp[0], gr_exp[1]));
    HVX_Vector gam_pair[32];
    for (unsigned p = 0; p < 32; ++p) gam_pair[p] = Q6_V_vsplat_R(gam_h32[p]);
#if defined(FTT_GDN_C64_PROF)
    const uint64_t _p2 = HAP_perf_get_time_us();
    g_gdn_c64_prof.a_vg_us[prof_part] += _p2 - _p1;
#endif

    if (!share) {
        if (qkv_fp16) {
            // Pure-FP16 fast path: zero FP32 VTCM staging, 64-wide Q6_Wqf32_vmpy_VhfVhf L2 norm + 64-wide qf16 scale + vshuff pack!
            const _Float16 *qh_base = reinterpret_cast<const _Float16 *>(q_st) + C64 * HD;
            const _Float16 *kh_base = reinterpret_cast<const _Float16 *>(k_st) + C64 * HD;
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned t_off = half * 32;
                alignas(128) HVX_Vector qsq[32], ksq[32];
                for (unsigned tl = 0; tl < 32; ++tl) {
                    const unsigned t = t_off + tl;
                    if (int64_t(t) >= rows) { qsq[tl] = Q6_V_vzero(); ksq[tl] = Q6_V_vzero(); continue; }
                    const HVX_Vector *qh = reinterpret_cast<const HVX_Vector *>(qh_base + t * HD);
                    const HVX_Vector *kh = reinterpret_cast<const HVX_Vector *>(kh_base + t * HD);
                    const HVX_VectorPair q0 = Q6_Wqf32_vmpy_VhfVhf(qh[0], qh[0]);
                    const HVX_VectorPair q1 = Q6_Wqf32_vmpy_VhfVhf(qh[1], qh[1]);
                    const HVX_VectorPair k0 = Q6_Wqf32_vmpy_VhfVhf(kh[0], kh[0]);
                    const HVX_VectorPair k1 = Q6_Wqf32_vmpy_VhfVhf(kh[1], kh[1]);
                    qsq[tl] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q0), Q6_V_hi_W(q0)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q1), Q6_V_hi_W(q1))));
                    ksq[tl] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(k0), Q6_V_hi_W(k0)),
                        Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(k1), Q6_V_hi_W(k1))));
                }
                HVX_Vector rs[2] = {lane_sums32(qsq), lane_sums32(ksq)};
                if (pa.norm_add) {
                    const HVX_Vector veps = hvx_f32(pa.epsilon);
                    rs[0] = Q6_Vsf_vadd_VsfVsf(rs[0], veps);
                    rs[1] = Q6_Vsf_vadd_VsfVsf(rs[1], veps);
                } else {
                    const HVX_Vector veps2 = hvx_f32(pa.epsilon * pa.epsilon);
                    rs[0] = Q6_Vsf_vmax_VsfVsf(rs[0], veps2);
                    rs[1] = Q6_Vsf_vmax_VsfVsf(rs[1], veps2);
                }
                hvx_rsqrt_n(rs);
                const HVX_Vector vqsc = Q6_Vsf_equals_Vqf32(hvx_vmpy_qf32_scalar(rs[0], pa.query_scale));
                alignas(128) uint16_t qk_sc_h[64];  // [0..31] = qsc_h, [32..63] = ksc_h
                *reinterpret_cast<HVX_Vector *>(qk_sc_h) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(vqsc, rs[1]));
                _Float16 *k_hf = reinterpret_cast<_Float16 *>(T.ks);
                auto *pk_v0 = reinterpret_cast<HVX_Vector *>(T.pk + (half * 4 + 0) * TILE);
                auto *pk_v1 = reinterpret_cast<HVX_Vector *>(T.pk + (half * 4 + 1) * TILE);
                auto *pk_v2 = reinterpret_cast<HVX_Vector *>(T.pk + (half * 4 + 2) * TILE);
                auto *pk_v3 = reinterpret_cast<HVX_Vector *>(T.pk + (half * 4 + 3) * TILE);
                auto *pq_v0 = reinterpret_cast<HVX_Vector *>(T.pq + (half * 4 + 0) * TILE);
                auto *pq_v1 = reinterpret_cast<HVX_Vector *>(T.pq + (half * 4 + 1) * TILE);
                auto *pq_v2 = reinterpret_cast<HVX_Vector *>(T.pq + (half * 4 + 2) * TILE);
                auto *pq_v3 = reinterpret_cast<HVX_Vector *>(T.pq + (half * 4 + 3) * TILE);
                auto *gk_v0 = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + 0) * TILE);
                auto *gk_v1 = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + 1) * TILE);
                auto *gk_v2 = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + 2) * TILE);
                auto *gk_v3 = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + 3) * TILE);
                auto *gq_v0 = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + 0) * TILE);
                auto *gq_v1 = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + 1) * TILE);
                auto *gq_v2 = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + 2) * TILE);
                auto *gq_v3 = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + 3) * TILE);
                for (unsigned p = 0; p < 16; ++p) {
                    const unsigned tl0 = 2 * p, tl1 = tl0 + 1;
                    const unsigned t0 = t_off + tl0, t1 = t_off + tl1;
                    const HVX_Vector gp = gam_pair[half * 16 + p];
                    HVX_Vector q0_lo = Q6_V_vzero(), q0_hi = Q6_V_vzero(), q1_lo = Q6_V_vzero(), q1_hi = Q6_V_vzero();
                    HVX_Vector k0_lo = Q6_V_vzero(), k0_hi = Q6_V_vzero(), k1_lo = Q6_V_vzero(), k1_hi = Q6_V_vzero();
                    if (int64_t(t0) < rows) {
                        const HVX_Vector qs0 = Q6_Vh_vsplat_R(int16_t(qk_sc_h[tl0]));
                        const HVX_Vector ks0 = Q6_Vh_vsplat_R(int16_t(qk_sc_h[32 + tl0]));
                        const HVX_Vector *qh0 = reinterpret_cast<const HVX_Vector *>(qh_base + t0 * HD);
                        const HVX_Vector *kh0 = reinterpret_cast<const HVX_Vector *>(kh_base + t0 * HD);
                        q0_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qh0[0], qs0));
                        q0_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qh0[1], qs0));
                        k0_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kh0[0], ks0));
                        k0_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kh0[1], ks0));
                    }
                    if (int64_t(t1) < rows) {
                        const HVX_Vector qs1 = Q6_Vh_vsplat_R(int16_t(qk_sc_h[tl1]));
                        const HVX_Vector ks1 = Q6_Vh_vsplat_R(int16_t(qk_sc_h[32 + tl1]));
                        const HVX_Vector *qh1 = reinterpret_cast<const HVX_Vector *>(qh_base + t1 * HD);
                        const HVX_Vector *kh1 = reinterpret_cast<const HVX_Vector *>(kh_base + t1 * HD);
                        q1_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qh1[0], qs1));
                        q1_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(qh1[1], qs1));
                        k1_lo = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kh1[0], ks1));
                        k1_hi = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(kh1[1], ks1));
                    }
                    HVX_Vector *khf0 = reinterpret_cast<HVX_Vector *>(k_hf + tl0 * HD);
                    HVX_Vector *khf1 = reinterpret_cast<HVX_Vector *>(k_hf + tl1 * HD);
                    khf0[0] = k0_lo; khf0[1] = k0_hi;
                    khf1[0] = k1_lo; khf1[1] = k1_hi;
                    const HVX_VectorPair pk_lo = Q6_W_vshuff_VVR(k1_lo, k0_lo, -2);
                    const HVX_VectorPair pk_hi = Q6_W_vshuff_VVR(k1_hi, k0_hi, -2);
                    const HVX_VectorPair pq_lo = Q6_W_vshuff_VVR(q1_lo, q0_lo, -2);
                    const HVX_VectorPair pq_hi = Q6_W_vshuff_VVR(q1_hi, q0_hi, -2);
                    const HVX_Vector pk0 = Q6_V_lo_W(pk_lo), pk1 = Q6_V_hi_W(pk_lo);
                    const HVX_Vector pk2 = Q6_V_lo_W(pk_hi), pk3 = Q6_V_hi_W(pk_hi);
                    const HVX_Vector pq0 = Q6_V_lo_W(pq_lo), pq1 = Q6_V_hi_W(pq_lo);
                    const HVX_Vector pq2 = Q6_V_lo_W(pq_hi), pq3 = Q6_V_hi_W(pq_hi);
                    pk_v0[p] = pk0; pk_v1[p] = pk1; pk_v2[p] = pk2; pk_v3[p] = pk3;
                    pq_v0[p] = pq0; pq_v1[p] = pq1; pq_v2[p] = pq2; pq_v3[p] = pq3;
                    gk_v0[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk0, gp));
                    gk_v1[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk1, gp));
                    gk_v2[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk2, gp));
                    gk_v3[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk3, gp));
                    gq_v0[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq0, gp));
                    gq_v1[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq1, gp));
                    gq_v2[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq2, gp));
                    gq_v3[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq3, gp));
                }
                const HVX_Vector rv_hf = (half == 0) ? pack(Rv0, Rv0) : pack(Rv1, Rv1);
                for (unsigned d = 0; d < 4; d += 2) {
                    auto *pkt_d0 = reinterpret_cast<HVX_Vector *>(T.pkt + (half * 4 + d + 0) * TILE);
                    auto *pkt_d1 = reinterpret_cast<HVX_Vector *>(T.pkt + (half * 4 + d + 1) * TILE);
                    transpose_fp16_pair_tiles(pkt_d0, pkt_d1, reinterpret_cast<const uint8_t *>(k_hf + 32 * d), HD * 2u);
                    auto *pktr_d0 = reinterpret_cast<HVX_Vector *>(T.pktr + ((d + 0) * 2 + half) * TILE);
                    auto *pktr_d1 = reinterpret_cast<HVX_Vector *>(T.pktr + ((d + 1) * 2 + half) * TILE);
                    for (unsigned p = 0; p < 16; ++p) {
                        pktr_d0[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pkt_d0[p], rv_hf));
                        pktr_d1[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pkt_d1[p], rv_hf));
                    }
                }
            }
        } else {
        // FP32 stage path
        for (unsigned half = 0; half < 2; ++half) {
            const unsigned t_off = half * 32;
            alignas(128) HVX_Vector qsq[32], ksq[32];
            for (unsigned tl = 0; tl < 32; ++tl) {
                const unsigned t = t_off + tl;
                if (int64_t(t) >= rows) { qsq[tl] = Q6_V_vzero(); ksq[tl] = Q6_V_vzero(); continue; }
                HVX_Vector *qv = reinterpret_cast<HVX_Vector *>(q_st + t * HD);
                HVX_Vector *kv = reinterpret_cast<HVX_Vector *>(k_st + t * HD);
                HVX_Vector ql[NV], kl[NV];
                for (unsigned i = 0; i < NV; ++i) { ql[i] = qv[i]; kl[i] = kv[i]; }
                HVX_Vector qs = Q6_Vqf32_vmpy_VsfVsf(ql[0], ql[0]);
                HVX_Vector ks = Q6_Vqf32_vmpy_VsfVsf(kl[0], kl[0]);
                for (unsigned i = 1; i < NV; ++i) {
                    qs = Q6_Vqf32_vadd_Vqf32Vqf32(qs, Q6_Vqf32_vmpy_VsfVsf(ql[i], ql[i]));
                    ks = Q6_Vqf32_vadd_Vqf32Vqf32(ks, Q6_Vqf32_vmpy_VsfVsf(kl[i], kl[i]));
                }
                qsq[tl] = Q6_Vsf_equals_Vqf32(qs);
                ksq[tl] = Q6_Vsf_equals_Vqf32(ks);
            }
            HVX_Vector rs[2] = {lane_sums32(qsq), lane_sums32(ksq)};
            if (pa.norm_add) {
                const HVX_Vector veps = hvx_f32(pa.epsilon);
                rs[0] = Q6_Vsf_vadd_VsfVsf(rs[0], veps);
                rs[1] = Q6_Vsf_vadd_VsfVsf(rs[1], veps);
            } else {
                const HVX_Vector veps2 = hvx_f32(pa.epsilon * pa.epsilon);
                rs[0] = Q6_Vsf_vmax_VsfVsf(rs[0], veps2);
                rs[1] = Q6_Vsf_vmax_VsfVsf(rs[1], veps2);
            }
            hvx_rsqrt_n(rs);
            alignas(128) float qsc[32], ksc[32];
            *reinterpret_cast<HVX_Vector *>(qsc) = Q6_Vsf_equals_Vqf32(hvx_vmpy_qf32_scalar(rs[0], pa.query_scale));
            *reinterpret_cast<HVX_Vector *>(ksc) = rs[1];
            for (unsigned tl = 0; tl < 32; ++tl) {
                const unsigned t = t_off + tl;
                HVX_Vector *qv = reinterpret_cast<HVX_Vector *>(q_st + t * HD);
                HVX_Vector *kv = reinterpret_cast<HVX_Vector *>(k_st + t * HD);
                if (int64_t(t) >= rows) {
                    for (unsigned i = 0; i < NV; ++i) { qv[i] = Q6_V_vzero(); kv[i] = Q6_V_vzero(); }
                } else {
                    const HVX_Vector qs = hvx_f32(qsc[tl]), ks = hvx_f32(ksc[tl]);
                    for (unsigned i = 0; i < NV; ++i) { qv[i] = vmul(qv[i], qs); kv[i] = vmul(kv[i], ks); }
                }
            }
            _Float16 *k_hf = reinterpret_cast<_Float16 *>(T.ks);
            for (unsigned d = 0; d < 4; d += 2) {
                auto *pk_d0 = reinterpret_cast<HVX_Vector *>(T.pk + (half * 4 + d + 0) * TILE);
                auto *pk_d1 = reinterpret_cast<HVX_Vector *>(T.pk + (half * 4 + d + 1) * TILE);
                auto *pq_d0 = reinterpret_cast<HVX_Vector *>(T.pq + (half * 4 + d + 0) * TILE);
                auto *pq_d1 = reinterpret_cast<HVX_Vector *>(T.pq + (half * 4 + d + 1) * TILE);
                auto *gk_d0 = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + d + 0) * TILE);
                auto *gk_d1 = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + d + 1) * TILE);
                auto *gq_d0 = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + d + 0) * TILE);
                auto *gq_d1 = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + d + 1) * TILE);
                for (unsigned p = 0; p < 16; ++p) {
                    const unsigned t0 = t_off + 2 * p, t1 = t0 + 1;
                    const HVX_Vector gp = gam_pair[half * 16 + p];
                    const HVX_Vector pk0 = pack(ld(k_st + t0 * HD + 32 * (d + 0)), ld(k_st + t1 * HD + 32 * (d + 0)));
                    const HVX_Vector pk1 = pack(ld(k_st + t0 * HD + 32 * (d + 1)), ld(k_st + t1 * HD + 32 * (d + 1)));
                    const HVX_Vector pq0 = pack(ld(q_st + t0 * HD + 32 * (d + 0)), ld(q_st + t1 * HD + 32 * (d + 0)));
                    const HVX_Vector pq1 = pack(ld(q_st + t0 * HD + 32 * (d + 1)), ld(q_st + t1 * HD + 32 * (d + 1)));
                    pk_d0[p] = pk0; pk_d1[p] = pk1;
                    pq_d0[p] = pq0; pq_d1[p] = pq1;
                    gk_d0[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk0, gp));
                    gk_d1[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk1, gp));
                    gq_d0[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq0, gp));
                    gq_d1[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq1, gp));
                    const HVX_VectorPair kh_pair = Q6_W_vdeal_VVR(pk1, pk0, -2);
                    *reinterpret_cast<HVX_Vector *>(k_hf + (2 * p + 0) * HD + 32 * d) = Q6_V_lo_W(kh_pair);
                    *reinterpret_cast<HVX_Vector *>(k_hf + (2 * p + 1) * HD + 32 * d) = Q6_V_hi_W(kh_pair);
                }
            }
            const HVX_Vector rv_hf = (half == 0) ? pack(Rv0, Rv0) : pack(Rv1, Rv1);
            for (unsigned d = 0; d < 4; d += 2) {
                auto *pkt_d0 = reinterpret_cast<HVX_Vector *>(T.pkt + (half * 4 + d + 0) * TILE);
                auto *pkt_d1 = reinterpret_cast<HVX_Vector *>(T.pkt + (half * 4 + d + 1) * TILE);
                transpose_fp16_pair_tiles(pkt_d0, pkt_d1, reinterpret_cast<const uint8_t *>(k_hf + 32 * d), HD * 2u);
                auto *pktr_d0 = reinterpret_cast<HVX_Vector *>(T.pktr + ((d + 0) * 2 + half) * TILE);
                auto *pktr_d1 = reinterpret_cast<HVX_Vector *>(T.pktr + ((d + 1) * 2 + half) * TILE);
                for (unsigned p = 0; p < 16; ++p) {
                    pktr_d0[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pkt_d0[p], rv_hf));
                    pktr_d1[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pkt_d1[p], rv_hf));
                }
            }
        }
        }
    } else {
        // Zero-copy sibling reuse: read P.pk/P.pq/P.pkt directly (saves 48 KiB VTCM copy/head-block!).
        const head_tiles_c64 P = tiles_of_c64(work, prev_s);
        for (unsigned half = 0; half < 2; ++half) {
            const HVX_Vector rv_hf = (half == 0) ? pack(Rv0, Rv0) : pack(Rv1, Rv1);
            for (unsigned d = 0; d < 4; ++d) {
                const auto *pk_s = reinterpret_cast<const HVX_Vector *>(P.pk + (half * 4 + d) * TILE);
                const auto *pq_s = reinterpret_cast<const HVX_Vector *>(P.pq + (half * 4 + d) * TILE);
                const auto *pkt_s = reinterpret_cast<const HVX_Vector *>(P.pkt + (half * 4 + d) * TILE);
                auto *gk_d = reinterpret_cast<HVX_Vector *>(T.gk + (half * 4 + d) * TILE);
                auto *gq_d = reinterpret_cast<HVX_Vector *>(T.gq + (half * 4 + d) * TILE);
                auto *pktr_d = reinterpret_cast<HVX_Vector *>(T.pktr + (d * 2 + half) * TILE);
                for (unsigned p = 0; p < 16; ++p) {
                    gk_d[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pk_s[p], gam_pair[half * 16 + p]));
                    gq_d[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pq_s[p], gam_pair[half * 16 + p]));
                    pktr_d[p] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(pkt_s[p], rv_hf));
                }
            }
        }
    }

    // Pack S0 into wb_s[n * 4 + d] ONLY on block 0; blocks b >= 1 are repacked in-place by phase_e_c64!
#if defined(FTT_GDN_C64_PROF)
    const uint64_t _p3 = HAP_perf_get_time_us();
    if (!share) g_gdn_c64_prof.a_qk_us[prof_part] += _p3 - _p2;
    else g_gdn_c64_prof.a_sib_us[prof_part] += _p3 - _p2;
#endif
    if (first_blk && !state_is_zero) {
        for (unsigned n = 0; n < 4; ++n) {
            for (unsigned d = 0; d < 4; ++d) {
                auto *w = reinterpret_cast<HVX_Vector *>(T.wb_s + (n * 4 + d) * TILE);
                for (unsigned p = 0; p < 16; ++p) {
                    const unsigned i0 = 32 * d + 2 * p;
                    w[p] = pack(S[i0 * NV + n], S[(i0 + 1) * NV + n]);
                }
            }
        }
    }
}

__attribute__((noinline)) inline void phase_c_c64_fp32_fallback(
    const head_tiles_c64 &T, const head_tiles_c64 &QK, const head_gates_c64 &hg,
    bool rank1_ok, const float *e_pos, HVX_Vector e_neg0, HVX_Vector e_neg1,
    HVX_Vector G0, HVX_Vector G1, uint16_t *a_hf) {
    alignas(128) int32_t lanes_b[32];
    for (int i = 0; i < 32; ++i) lanes_b[i] = i;
    const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b);
    const HVX_Vector zero = Q6_V_vzero(), floor_arg = hvx_f32(-87.0f);
    auto *a_hf_v = reinterpret_cast<HVX_Vector *>(a_hf);
    // 1) Block (0,0): mq_00 + A_00 -> T_00
    for (unsigned q = 0; q < 16; q += 2) {
        const HVX_VectorPair wq0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko)[q]);
        const HVX_VectorPair wk0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko)[q]);
        const HVX_VectorPair wq1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko)[q + 1]);
        const HVX_VectorPair wk1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko)[q + 1]);
        const unsigned t0 = 2 * q;
        HVX_Vector ex[4];
        if (rank1_ok) {
            for (unsigned k = 0; k < 4; ++k) ex[k] = vmul(e_neg0, hvx_f32(e_pos[t0 + k]));
        } else {
            for (unsigned k = 0; k < 4; ++k) ex[k] = Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[t0 + k]), G0), floor_arg);
            hvx_exp_n(ex);
        }
        const HVX_Vector qv[4] = {Q6_V_lo_W(wq0), Q6_V_hi_W(wq0), Q6_V_lo_W(wq1), Q6_V_hi_W(wq1)};
        const HVX_Vector kv[4] = {Q6_V_lo_W(wk0), Q6_V_hi_W(wk0), Q6_V_lo_W(wk1), Q6_V_hi_W(wk1)};
        HVX_Vector mq[4], ar[4];
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned t = t0 + k;
            const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t)), zero, ex[k]);
            mq[k] = vmul(m, qv[k]);
            const HVX_Vector arow = vmul(vmul(m, kv[k]), hvx_f32(hg.bb[t]));
            ar[k] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t) - 1)), zero, arow);
        }
        reinterpret_cast<HVX_Vector *>(T.mq)[q] = pack(mq[0], mq[1]);
        reinterpret_cast<HVX_Vector *>(T.mq)[q + 1] = pack(mq[2], mq[3]);
        a_hf_v[q] = Q6_Vh_vdeal_Vh(pack(ar[0], ar[1]));
        a_hf_v[q + 1] = Q6_Vh_vdeal_Vh(pack(ar[2], ar[3]));
    }
    solve_tri32_c64_hf(a_hf, T.Tmat + 0 * TILE);

    // 2) Block (1,1): mq_11 + A_11 -> T_11
    for (unsigned q = 0; q < 16; q += 2) {
        const HVX_VectorPair wq0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko + 2 * TILE)[q]);
        const HVX_VectorPair wk0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko + 2 * TILE)[q]);
        const HVX_VectorPair wq1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko + 2 * TILE)[q + 1]);
        const HVX_VectorPair wk1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko + 2 * TILE)[q + 1]);
        const unsigned tl0 = 2 * q;
        HVX_Vector ex[4];
        if (rank1_ok) {
            for (unsigned k = 0; k < 4; ++k) ex[k] = vmul(e_neg1, hvx_f32(e_pos[32 + tl0 + k]));
        } else {
            for (unsigned k = 0; k < 4; ++k) ex[k] = Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[32 + tl0 + k]), G1), floor_arg);
            hvx_exp_n(ex);
        }
        const HVX_Vector qv[4] = {Q6_V_lo_W(wq0), Q6_V_hi_W(wq0), Q6_V_lo_W(wq1), Q6_V_hi_W(wq1)};
        const HVX_Vector kv[4] = {Q6_V_lo_W(wk0), Q6_V_hi_W(wk0), Q6_V_lo_W(wk1), Q6_V_hi_W(wk1)};
        HVX_Vector mq[4], ar[4];
        for (unsigned k = 0; k < 4; ++k) {
            const unsigned tl = tl0 + k;
            const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(tl)), zero, ex[k]);
            mq[k] = vmul(m, qv[k]);
            const HVX_Vector arow = vmul(vmul(m, kv[k]), hvx_f32(hg.bb[32 + tl]));
            ar[k] = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(tl) - 1)), zero, arow);
        }
        reinterpret_cast<HVX_Vector *>(T.mq + 2 * TILE)[q] = pack(mq[0], mq[1]);
        reinterpret_cast<HVX_Vector *>(T.mq + 2 * TILE)[q + 1] = pack(mq[2], mq[3]);
        a_hf_v[q] = Q6_Vh_vdeal_Vh(pack(ar[0], ar[1]));
        a_hf_v[q + 1] = Q6_Vh_vdeal_Vh(pack(ar[2], ar[3]));
    }
    solve_tri32_c64_hf(a_hf, T.Tmat + 2 * TILE);

    // 3) Block (1,0): strictly lower -> mq_10 & -A_10
    for (unsigned q = 0; q < 16; q += 2) {
        const HVX_VectorPair wq0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko + 1 * TILE)[q]);
        const HVX_VectorPair wk0 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko + 1 * TILE)[q]);
        const HVX_VectorPair wq1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko + 1 * TILE)[q + 1]);
        const HVX_VectorPair wk1 = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko + 1 * TILE)[q + 1]);
        const unsigned tl0 = 2 * q;
        HVX_Vector ex[4];
        if (rank1_ok) {
            for (unsigned k = 0; k < 4; ++k) ex[k] = vmul(e_neg0, hvx_f32(e_pos[32 + tl0 + k]));
        } else {
            for (unsigned k = 0; k < 4; ++k) ex[k] = Q6_Vsf_vmax_VsfVsf(vsub(hvx_f32(hg.g[32 + tl0 + k]), G0), floor_arg);
            hvx_exp_n(ex);
        }
        const HVX_Vector qv[4] = {Q6_V_lo_W(wq0), Q6_V_hi_W(wq0), Q6_V_lo_W(wq1), Q6_V_hi_W(wq1)};
        const HVX_Vector kv[4] = {Q6_V_lo_W(wk0), Q6_V_hi_W(wk0), Q6_V_lo_W(wk1), Q6_V_hi_W(wk1)};
        HVX_Vector mq[4], na[4];
        for (unsigned k = 0; k < 4; ++k) {
            mq[k] = vmul(ex[k], qv[k]);
            na[k] = vmul(vmul(ex[k], kv[k]), hvx_f32(-hg.bb[32 + tl0 + k]));
        }
        reinterpret_cast<HVX_Vector *>(T.mq + 1 * TILE)[q] = pack(mq[0], mq[1]);
        reinterpret_cast<HVX_Vector *>(T.mq + 1 * TILE)[q + 1] = pack(mq[2], mq[3]);
        reinterpret_cast<HVX_Vector *>(T.Tmat + 3 * TILE)[q] = pack(na[0], na[1]);
        reinterpret_cast<HVX_Vector *>(T.Tmat + 3 * TILE)[q + 1] = pack(na[2], na[3]);
    }
}

inline void phase_c_c64(uint8_t *work, uint8_t *vbuf_base, unsigned s, unsigned qk_s,
                        const head_gates_c64 *hg_base = nullptr) {
    const head_tiles_c64 T = tiles_of_c64(work, s);
    const head_tiles_c64 QK = (qk_s == s) ? T : tiles_of_c64(work, qk_s);
    const head_gates_c64 &hg = hg_base ? hg_base[s] : g_head_gates_c64[s];
    const HVX_Vector zero = Q6_V_vzero();
    const HVX_Vector G0 = *reinterpret_cast<const HVX_Vector *>(hg.g);
    const HVX_Vector G1 = *reinterpret_cast<const HVX_Vector *>(hg.g + 32);

    // Per-half exact rank-1 factorization:
    //  - Block (0,0) uses g_mid0 = 0.5*(g0_max+g0_min): FP16 up to span0<=14 (span64~28), FP32 rank-1 up to span0<=120!
    //  - Block (1,1) uses g_mid1 = 0.5*(g1_max+g1_min): FP16 up to span1<=14 (span64~28), FP32 rank-1 up to span1<=120!
    //  - Block (1,0) ALWAYS uses boundary g[31]: exp(g[t]-g[31]) in (0,1] and exp(g[31]-g[j]) in (0,1] ->
    //    ALWAYS exact zero-overflow rank-1 FP16 for ANY decay span (even span=10,000), eliminating 100% of (1,0) exp fallback!
    auto hmaxmin_sf = [](HVX_Vector v, float &mx_o, float &mn_o) __attribute__((always_inline)) {
        HVX_Vector mx = v, mn = v;
        for (int sh = 64; sh >= 4; sh >>= 1) {
            mx = Q6_Vsf_vmax_VsfVsf(mx, Q6_V_vror_VR(mx, sh));
            mn = Q6_Vsf_vmin_VsfVsf(mn, Q6_V_vror_VR(mn, sh));
        }
        int32_t b0 = Q6_R_vextract_VR(mx, 0), b1 = Q6_R_vextract_VR(mn, 0);
        memcpy(&mx_o, &b0, 4); memcpy(&mn_o, &b1, 4);
    };
    float g0_max, g0_min, g1_max, g1_min;
    hmaxmin_sf(G0, g0_max, g0_min);
    hmaxmin_sf(G1, g1_max, g1_min);
    const float span0 = g0_max - g0_min, span1 = g1_max - g1_min;
    const bool r0_hf = (span0 <= 14.0f), r1_hf = (span1 <= 14.0f);
    const bool r0_ok = (span0 <= 120.0f), r1_ok = (span1 <= 120.0f);
    const float g_max_f = g0_max > g1_max ? g0_max : g1_max;
    const float g_min_f = g0_min < g1_min ? g0_min : g1_min;
    const bool rank1_hf_ok = r0_hf && r1_hf && ((g_max_f - g_min_f) <= 14.0f);

    alignas(128) uint16_t a_hf[32 * 32];
    auto *a_hf_v = reinterpret_cast<HVX_Vector *>(a_hf);
    alignas(128) int16_t lane_k_b[64];
    for (int c = 0; c < 32; ++c) { lane_k_b[2 * c] = int16_t(c); lane_k_b[2 * c + 1] = int16_t(c); }
    const HVX_Vector lane_k = *reinterpret_cast<const HVX_Vector *>(lane_k_b);

    if (rank1_hf_ok) {
        alignas(128) float e_pos[C64];
        const HVX_Vector g_mid = hvx_f32(0.5f * (g_max_f + g_min_f));
        HVX_Vector er[4] = { vsub(G0, g_mid), vsub(G1, g_mid), vsub(g_mid, G0), vsub(g_mid, G1) };
        hvx_exp_n(er);
        *reinterpret_cast<HVX_Vector *>(e_pos) = er[0];
        *reinterpret_cast<HVX_Vector *>(e_pos + 32) = er[1];
        const HVX_Vector e_neg0_hf = pack(er[2], er[2]);
        const HVX_Vector e_neg1_hf = pack(er[3], er[3]);
        const HVX_Vector ep0_v = er[0], ep1_v = er[1];
        const HVX_Vector bb0_v = *reinterpret_cast<const HVX_Vector *>(hg.bb);
        const HVX_Vector bb1_v = *reinterpret_cast<const HVX_Vector *>(hg.bb + 32);
        const HVX_Vector eb0_v = vmul(ep0_v, bb0_v);
        const HVX_Vector eb1_v = vmul(ep1_v, bb1_v);
        const HVX_Vector neb1_v = vsub(zero, eb1_v);
        alignas(128) int32_t ep32[32], eb32[32], neb32[32];
        *reinterpret_cast<HVX_Vector *>(ep32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(ep0_v, ep1_v));
        *reinterpret_cast<HVX_Vector *>(eb32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(eb0_v, eb1_v));
        *reinterpret_cast<HVX_Vector *>(neb32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(neb1_v, neb1_v));
        const auto *qk0_v = reinterpret_cast<const HVX_Vector *>(QK.qko);
        const auto *kk0_v = reinterpret_cast<const HVX_Vector *>(QK.kko);
        auto *mq0_v = reinterpret_cast<HVX_Vector *>(T.mq);
        for (unsigned q = 0; q < 16; ++q) {
            const unsigned t0 = 2 * q, t1 = t0 + 1;
            const HVX_Vector ep = Q6_V_vsplat_R(ep32[q]);
            const HVX_Vector eb = Q6_V_vsplat_R(eb32[q]);
            const HVX_Vector tp = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(t1)) << 16) | uint32_t(uint16_t(t0))));
            const HVX_Vector ts = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(int16_t(t1) - 1)) << 16) | uint32_t(uint16_t(int16_t(t0) - 1))));
            const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, tp), zero,
                                               Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e_neg0_hf, ep)));
            mq0_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(m, qk0_v[q]));
            const HVX_Vector ab = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, ts), zero,
                                                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e_neg0_hf, eb)));
            a_hf_v[q] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ab, kk0_v[q])));
        }
        solve_tri32_c64_hf(a_hf, T.Tmat + 0 * TILE);

        const auto *qk2_v = reinterpret_cast<const HVX_Vector *>(QK.qko + 2 * TILE);
        const auto *kk2_v = reinterpret_cast<const HVX_Vector *>(QK.kko + 2 * TILE);
        auto *mq2_v = reinterpret_cast<HVX_Vector *>(T.mq + 2 * TILE);
        for (unsigned q = 0; q < 16; ++q) {
            const unsigned t0 = 2 * q, t1 = t0 + 1;
            const HVX_Vector ep = Q6_V_vsplat_R(ep32[16 + q]);
            const HVX_Vector eb = Q6_V_vsplat_R(eb32[16 + q]);
            const HVX_Vector tp = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(t1)) << 16) | uint32_t(uint16_t(t0))));
            const HVX_Vector ts = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(int16_t(t1) - 1)) << 16) | uint32_t(uint16_t(int16_t(t0) - 1))));
            const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, tp), zero,
                                               Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e_neg1_hf, ep)));
            mq2_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(m, qk2_v[q]));
            const HVX_Vector ab = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, ts), zero,
                                                Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(e_neg1_hf, eb)));
            a_hf_v[q] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ab, kk2_v[q])));
        }
        solve_tri32_c64_hf(a_hf, T.Tmat + 2 * TILE);

        const auto *qk1_v = reinterpret_cast<const HVX_Vector *>(QK.qko + 1 * TILE);
        const auto *kk1_v = reinterpret_cast<const HVX_Vector *>(QK.kko + 1 * TILE);
        auto *mq1_v = reinterpret_cast<HVX_Vector *>(T.mq + 1 * TILE);
        auto *na1_v = reinterpret_cast<HVX_Vector *>(T.Tmat + 3 * TILE);
        for (unsigned q = 0; q < 16; ++q) {
            const HVX_Vector ep = Q6_V_vsplat_R(ep32[16 + q]);
            const HVX_Vector neb = Q6_V_vsplat_R(neb32[q]);
            mq1_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(e_neg0_hf, ep), qk1_v[q]));
            na1_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(e_neg0_hf, neb), kk1_v[q]));
        }
    } else if (r0_ok && r1_ok) {
        // Fast per-half rank-1 path (works up to span0<=120 & span1<=120 -> span64<=240, ZERO 24x exp fallback!):
        // Compute all 6 needed exp vectors in ONE 6-vector batch:
        //   er[0]=exp(G0-m0), er[1]=exp(m0-G0), er[2]=exp(G1-m1), er[3]=exp(m1-G1),
        //   er[4]=exp(G1-g[31]) in (0,1], er[5]=exp(g[31]-G0) in (0,1] (for exact zero-overflow Block (1,0)!)
        const HVX_Vector m0_v = hvx_f32(0.5f * (g0_max + g0_min));
        const HVX_Vector m1_v = hvx_f32(0.5f * (g1_max + g1_min));
        const HVX_Vector g31_v = hvx_f32(hg.g[31]);
        const HVX_Vector floor_arg = hvx_f32(-87.0f);
        HVX_Vector er0[4] = {
            vsub(G0, m0_v), vsub(m0_v, G0),
            vsub(G1, m1_v), vsub(m1_v, G1),
        };
        hvx_exp_n(er0);
        HVX_Vector er_b[2] = {
            Q6_Vsf_vmax_VsfVsf(vsub(G1, g31_v), floor_arg),
            Q6_Vsf_vmax_VsfVsf(vsub(g31_v, G0), floor_arg),
        };
        hvx_exp_n(er_b);
        alignas(128) float ep0_f[32], ep1_f[32];
        *reinterpret_cast<HVX_Vector *>(ep0_f) = er0[0];
        *reinterpret_cast<HVX_Vector *>(ep1_f) = er0[2];
        alignas(128) int32_t lanes_b[32];
        for (int i = 0; i < 32; ++i) lanes_b[i] = i;
        const HVX_Vector lanes = *reinterpret_cast<const HVX_Vector *>(lanes_b);

        // Block (0,0)
        if (r0_hf) {
            const HVX_Vector en0_hf = pack(er0[1], er0[1]);
            const HVX_Vector eb0_v = vmul(er0[0], *reinterpret_cast<const HVX_Vector *>(hg.bb));
            alignas(128) int32_t ep32[32], eb32[32];
            *reinterpret_cast<HVX_Vector *>(ep32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(er0[0], er0[0]));
            *reinterpret_cast<HVX_Vector *>(eb32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(eb0_v, eb0_v));
            const auto *qk0_v = reinterpret_cast<const HVX_Vector *>(QK.qko);
            const auto *kk0_v = reinterpret_cast<const HVX_Vector *>(QK.kko);
            auto *mq0_v = reinterpret_cast<HVX_Vector *>(T.mq);
            for (unsigned q = 0; q < 16; ++q) {
                const unsigned t0 = 2 * q, t1 = t0 + 1;
                const HVX_Vector ep = Q6_V_vsplat_R(ep32[q]);
                const HVX_Vector eb = Q6_V_vsplat_R(eb32[q]);
                const HVX_Vector tp = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(t1)) << 16) | uint32_t(uint16_t(t0))));
                const HVX_Vector ts = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(int16_t(t1) - 1)) << 16) | uint32_t(uint16_t(int16_t(t0) - 1))));
                const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, tp), zero,
                                                   Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(en0_hf, ep)));
                mq0_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(m, qk0_v[q]));
                const HVX_Vector ab = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, ts), zero,
                                                    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(en0_hf, eb)));
                a_hf_v[q] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ab, kk0_v[q])));
            }
        } else {
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko)[q]);
                const HVX_VectorPair wk = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko)[q]);
                const unsigned t0 = 2 * q, t1 = t0 + 1;
                const HVX_Vector m0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t0)), zero, vmul(er0[1], hvx_f32(ep0_f[t0])));
                const HVX_Vector m1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(t1)), zero, vmul(er0[1], hvx_f32(ep0_f[t1])));
                reinterpret_cast<HVX_Vector *>(T.mq)[q] = pack(vmul(m0, Q6_V_lo_W(wq)), vmul(m1, Q6_V_hi_W(wq)));
                const HVX_Vector a0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t0) - 1)), zero, vmul(vmul(m0, Q6_V_lo_W(wk)), hvx_f32(hg.bb[t0])));
                const HVX_Vector a1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(t1) - 1)), zero, vmul(vmul(m1, Q6_V_hi_W(wk)), hvx_f32(hg.bb[t1])));
                a_hf_v[q] = Q6_Vh_vdeal_Vh(pack(a0, a1));
            }
        }
        solve_tri32_c64_hf(a_hf, T.Tmat + 0 * TILE);

        // Block (1,1)
        if (r1_hf) {
            const HVX_Vector en1_hf = pack(er0[3], er0[3]);
            const HVX_Vector eb1_v = vmul(er0[2], *reinterpret_cast<const HVX_Vector *>(hg.bb + 32));
            alignas(128) int32_t ep32[32], eb32[32];
            *reinterpret_cast<HVX_Vector *>(ep32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(er0[2], er0[2]));
            *reinterpret_cast<HVX_Vector *>(eb32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(eb1_v, eb1_v));
            const auto *qk2_v = reinterpret_cast<const HVX_Vector *>(QK.qko + 2 * TILE);
            const auto *kk2_v = reinterpret_cast<const HVX_Vector *>(QK.kko + 2 * TILE);
            auto *mq2_v = reinterpret_cast<HVX_Vector *>(T.mq + 2 * TILE);
            for (unsigned q = 0; q < 16; ++q) {
                const unsigned t0 = 2 * q, t1 = t0 + 1;
                const HVX_Vector ep = Q6_V_vsplat_R(ep32[q]);
                const HVX_Vector eb = Q6_V_vsplat_R(eb32[q]);
                const HVX_Vector tp = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(t1)) << 16) | uint32_t(uint16_t(t0))));
                const HVX_Vector ts = Q6_V_vsplat_R(int32_t((uint32_t(uint16_t(int16_t(t1) - 1)) << 16) | uint32_t(uint16_t(int16_t(t0) - 1))));
                const HVX_Vector m = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, tp), zero,
                                                   Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(en1_hf, ep)));
                mq2_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(m, qk2_v[q]));
                const HVX_Vector ab = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh(lane_k, ts), zero,
                                                    Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(en1_hf, eb)));
                a_hf_v[q] = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ab, kk2_v[q])));
            }
        } else {
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.qko + 2 * TILE)[q]);
                const HVX_VectorPair wk = Q6_Wsf_vcvt_Vhf(reinterpret_cast<const HVX_Vector *>(QK.kko + 2 * TILE)[q]);
                const unsigned tl0 = 2 * q, tl1 = tl0 + 1;
                const HVX_Vector m0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(tl0)), zero, vmul(er0[3], hvx_f32(ep1_f[tl0])));
                const HVX_Vector m1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(tl1)), zero, vmul(er0[3], hvx_f32(ep1_f[tl1])));
                reinterpret_cast<HVX_Vector *>(T.mq + 2 * TILE)[q] = pack(vmul(m0, Q6_V_lo_W(wq)), vmul(m1, Q6_V_hi_W(wq)));
                const HVX_Vector a0 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(tl0) - 1)), zero, vmul(vmul(m0, Q6_V_lo_W(wk)), hvx_f32(hg.bb[32 + tl0])));
                const HVX_Vector a1 = Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw(lanes, Q6_V_vsplat_R(int(tl1) - 1)), zero, vmul(vmul(m1, Q6_V_hi_W(wk)), hvx_f32(hg.bb[32 + tl1])));
                a_hf_v[q] = Q6_Vh_vdeal_Vh(pack(a0, a1));
            }
        }
        solve_tri32_c64_hf(a_hf, T.Tmat + 2 * TILE);

        // Block (1,0): ALWAYS exact zero-overflow [0,1]x[0,1] boundary factorization in FP16!
        const HVX_Vector b_neg0_hf = pack(er_b[1], er_b[1]);
        const HVX_Vector neb1_b = vsub(zero, vmul(er_b[0], *reinterpret_cast<const HVX_Vector *>(hg.bb + 32)));
        alignas(128) int32_t bep32[32], bneb32[32];
        *reinterpret_cast<HVX_Vector *>(bep32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(er_b[0], er_b[0]));
        *reinterpret_cast<HVX_Vector *>(bneb32) = Q6_Vh_vdeal_Vh(Q6_Vhf_vcvt_VsfVsf(neb1_b, neb1_b));
        const auto *qk1_v = reinterpret_cast<const HVX_Vector *>(QK.qko + 1 * TILE);
        const auto *kk1_v = reinterpret_cast<const HVX_Vector *>(QK.kko + 1 * TILE);
        auto *mq1_v = reinterpret_cast<HVX_Vector *>(T.mq + 1 * TILE);
        auto *na1_v = reinterpret_cast<HVX_Vector *>(T.Tmat + 3 * TILE);
        for (unsigned q = 0; q < 16; ++q) {
            const HVX_Vector ep = Q6_V_vsplat_R(bep32[q]);
            const HVX_Vector neb = Q6_V_vsplat_R(bneb32[q]);
            mq1_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(b_neg0_hf, ep), qk1_v[q]));
            na1_v[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(b_neg0_hf, neb), kk1_v[q]));
        }
    } else {
        alignas(128) float e_pos[C64];
        phase_c_c64_fp32_fallback(T, QK, hg, false, e_pos, zero, zero, G0, G1, a_hf);
    }  // end !rank1_hf_ok

    // 4) v_prime = diag(beta) * (V - ks), computed directly in qf16 from compact FP16 V (5.6x fewer HVX ops!)
    const _Float16 *Vh = reinterpret_cast<const _Float16 *>(vbuf_base + size_t(s) * C64_VBUF_BYTES);
    alignas(128) uint32_t bb_pairs[32];
    *reinterpret_cast<HVX_Vector *>(bb_pairs) = Q6_Vh_vdeal_Vh(pack(
        *reinterpret_cast<const HVX_Vector *>(hg.bb),
        *reinterpret_cast<const HVX_Vector *>(hg.bb + 32)));
    for (unsigned n = 0; n < 4; n += 2) {
        for (unsigned half = 0; half < 2; ++half) {
            auto *ks0 = reinterpret_cast<HVX_Vector *>(T.ks + (2 * (n + 0) + half) * TILE);
            auto *ks1 = reinterpret_cast<HVX_Vector *>(T.ks + (2 * (n + 1) + half) * TILE);
            const unsigned t_off = half * 32;
            const uint32_t *bp = bb_pairs + half * 16;
            for (unsigned q = 0; q < 16; ++q) {
                const unsigned t0 = t_off + 2 * q, t1 = t0 + 1;
                const HVX_Vector b_v = Q6_V_vsplat_R(int32_t(bp[q]));
                const HVX_Vector v0 = *reinterpret_cast<const HVX_Vector *>(Vh + t0 * HD + 32 * n);
                const HVX_Vector v1 = *reinterpret_cast<const HVX_Vector *>(Vh + t1 * HD + 32 * n);
                const HVX_VectorPair vp = Q6_W_vshuff_VVR(v1, v0, -2);
                ks0[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_lo_W(vp), ks0[q]), b_v));
                ks1[q] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_Vqf16Vhf(Q6_Vqf16_vsub_VhfVhf(Q6_V_hi_W(vp), ks1[q]), b_v));
            }
        }
    }
}

inline void phase_e_c64(float *state_base, float *core_blk, int64_t core_stride, unsigned rows,
                        bool last_blk, bool use_o_udma, bool core_fp16, uint8_t *sarea, uint8_t *work,
                        float *out_stage, udma_descriptor *&slot_dma, unsigned part, unsigned s, unsigned real_h,
                        const head_gates_c64 *hg_base = nullptr) {
    const head_tiles_c64 T = tiles_of_c64(work, s);
    HVX_Vector *S = reinterpret_cast<HVX_Vector *>(sarea + size_t(s) * HD * HD * 4);
    if (core_blk) {
        if (use_o_udma && core_fp16) {
            if (slot_dma) { udma_wait(slot_dma); slot_dma = nullptr; }
            _Float16 *out_h = reinterpret_cast<_Float16 *>(out_stage);
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned t_off = half * 32;
                if (t_off >= rows) break;
                for (unsigned n = 0; n < 4; n += 2) {
                    const auto *qs0 = reinterpret_cast<const HVX_Vector *>(T.qs + (2 * (n + 0) + half) * TILE);
                    const auto *oi0 = reinterpret_cast<const HVX_Vector *>(T.gk + (2 * (n + 0) + half) * TILE);
                    const auto *qs1 = reinterpret_cast<const HVX_Vector *>(T.qs + (2 * (n + 1) + half) * TILE);
                    const auto *oi1 = reinterpret_cast<const HVX_Vector *>(T.gk + (2 * (n + 1) + half) * TILE);
                    for (unsigned q = 0; q < 16 && t_off + 2 * q < rows; ++q) {
                        const HVX_Vector s0 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(qs0[q], oi0[q]));
                        const HVX_Vector s1 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_VhfVhf(qs1[q], oi1[q]));
                        const HVX_VectorPair d = Q6_W_vdeal_VVR(s1, s0, -2);
                        const unsigned t0 = t_off + 2 * q;
                        *reinterpret_cast<HVX_Vector *>(out_h + t0 * HD + 32 * n) = Q6_V_lo_W(d);
                        if (t0 + 1 < rows)
                            *reinterpret_cast<HVX_Vector *>(out_h + (t0 + 1) * HD + 32 * n) = Q6_V_hi_W(d);
                    }
                }
            }
            stage_ring &ring = g_stage_rings[part];
            if (!ring.tail) ring.tail = &ring.d[63];
            udma_descriptor *d = &ring.d[ring.next++ % 64];
            memset(d, 0, sizeof(*d));
            d->desc_size = 1;
            d->src_bypass = 1;
            d->dst_bypass = 1;
            d->src = out_h;
            d->dst = reinterpret_cast<_Float16 *>(core_blk) + size_t(real_h) * HD;
            d->row_size = HD * 2u;
            d->nrows = rows;
            d->src_stride = HD * 2u;
            d->dst_stride = unsigned(core_stride * 2);
            __asm__ __volatile__(" release(%0):at" : : "r"(d));
            __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
            ring.tail = d;
            slot_dma = d;
        } else if (use_o_udma) {
            if (slot_dma) { udma_wait(slot_dma); slot_dma = nullptr; }
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned t_off = half * 32;
                if (t_off >= rows) break;
                for (unsigned n = 0; n < 4; ++n) {
                    const auto *qs_v = reinterpret_cast<const HVX_Vector *>(T.qs + (2 * n + half) * TILE);
                    const auto *oi_v = reinterpret_cast<const HVX_Vector *>(T.gk + (2 * n + half) * TILE);
                    for (unsigned q = 0; q < 16 && t_off + 2 * q < rows; ++q) {
                        const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(qs_v[q]);
                        const HVX_VectorPair wo = Q6_Wsf_vcvt_Vhf(oi_v[q]);
                        const unsigned t0 = t_off + 2 * q;
                        *reinterpret_cast<HVX_Vector *>(out_stage + t0 * HD + 32 * n) = vadd(Q6_V_lo_W(wq), Q6_V_lo_W(wo));
                        if (t0 + 1 < rows)
                            *reinterpret_cast<HVX_Vector *>(out_stage + (t0 + 1) * HD + 32 * n) = vadd(Q6_V_hi_W(wq), Q6_V_hi_W(wo));
                    }
                }
            }
            // Async ping-pong 2D UDMA VTCM->DDR dst_bypass=1 on g_stage_rings[part] (overlapped with S update & next work!).
            stage_ring &ring = g_stage_rings[part];
            if (!ring.tail) ring.tail = &ring.d[63];
            udma_descriptor *d = &ring.d[ring.next++ % 64];
            memset(d, 0, sizeof(*d));
            d->desc_size = 1;
            d->src_bypass = 1;
            d->dst_bypass = 1;
            d->src = out_stage;
            d->dst = core_blk + size_t(real_h) * HD;
            d->row_size = HD * 4u;
            d->nrows = rows;
            d->src_stride = HD * 4u;
            d->dst_stride = unsigned(core_stride * 4);
            __asm__ __volatile__(" release(%0):at" : : "r"(d));
            __asm__ __volatile__(" dmlink(%0, %1)" : : "r"(ring.tail), "r"(d));
            ring.tail = d;
            slot_dma = d;
        } else {
            const bool nt_ok = !((reinterpret_cast<uintptr_t>(core_blk + size_t(real_h) * HD) | (core_stride * 4)) & 127);
            const HVX_VectorPred q_all = hvx_pred_all_true();
            for (unsigned half = 0; half < 2; ++half) {
                const unsigned t_off = half * 32;
                if (t_off >= rows) break;
                for (unsigned n = 0; n < 4; ++n) {
                    const auto *qs_v = reinterpret_cast<const HVX_Vector *>(T.qs + (2 * n + half) * TILE);
                    const auto *oi_v = reinterpret_cast<const HVX_Vector *>(T.gk + (2 * n + half) * TILE);
                    float *const dst_col = core_blk + size_t(real_h) * HD + 32 * n;
                    for (unsigned q = 0; q < 16 && t_off + 2 * q < rows; ++q) {
                        const HVX_VectorPair wq = Q6_Wsf_vcvt_Vhf(qs_v[q]);
                        const HVX_VectorPair wo = Q6_Wsf_vcvt_Vhf(oi_v[q]);
                        const HVX_Vector y0 = vadd(Q6_V_lo_W(wq), Q6_V_lo_W(wo));
                        const HVX_Vector y1 = vadd(Q6_V_hi_W(wq), Q6_V_hi_W(wo));
                        const unsigned t0 = t_off + 2 * q;
                        if (nt_ok) {
                            hvx_store_nt_aligned(dst_col + t0 * core_stride, y0, q_all);
                            if (t0 + 1 < rows) hvx_store_nt_aligned(dst_col + (t0 + 1) * core_stride, y1, q_all);
                        } else {
                            st(dst_col + t0 * core_stride, y0);
                            if (t0 + 1 < rows) st(dst_col + (t0 + 1) * core_stride, y1);
                        }
                    }
                }
            }
        }
    }
    const HVX_Vector gl_v = hvx_f32((hg_base ? hg_base[s] : g_head_gates_c64[s]).glast);
    // Fuse S update + in-place FP16 repack into T.wb_s[n * 4 + it] using native v79/v81 FP32 vmpy/vadd (zero qf32 cvt!).
    for (unsigned n = 0; n < 4; ++n) {
        for (unsigned it = 0; it < 4; ++it) {
            auto *supd_v = reinterpret_cast<HVX_Vector *>(T.wb_s + (n * 4 + it) * TILE);
            for (unsigned q = 0; q < 16; ++q) {
                const HVX_VectorPair w = Q6_Wsf_vcvt_Vhf(supd_v[q]);
                const unsigned i0 = 32 * it + 2 * q;
                const HVX_Vector s0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(S[i0 * NV + n], gl_v), Q6_V_lo_W(w));
                const HVX_Vector s1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(S[(i0 + 1) * NV + n], gl_v), Q6_V_hi_W(w));
                S[i0 * NV + n] = s0;
                S[(i0 + 1) * NV + n] = s1;
                if (!last_blk) supd_v[q] = pack(s0, s1);
            }
        }
    }
    if (last_blk && !gdn_spec_verify_active()) store_state(S, state_base + size_t(real_h) * HD * HD);
}

inline bool run_phased_all_c64(uint8_t *area, uint32_t config, unsigned heads, float *state, float *core,
                               int64_t core_stride, int64_t tokens, const prep_args &gp_base) {
    if (!pool_start() || heads == 0 || heads > MAX_HEADS || tokens < int64_t(C64)) return false;
    if (gp_base.qkv_stride * 4 > 0xffff) return false;
    const unsigned g_max = heads < C64_GRP ? heads : C64_GRP;
    if (c64_vtcm_bytes(config, g_max) > hmx_vtcm_bytes) return false;

#if defined(FTT_HEXAGON_W8A8_HMX)
    const bool qkv_fp16 = hmx_w8a8::fp16_buf_consume(gp_base.qkv, tokens, gp_base.qkv_stride);
    const bool want_core_fp16 = hmx_w8a8::g_gdn_core_fp16_arm;
    hmx_w8a8::g_gdn_core_fp16_arm = false;
#else
    const bool qkv_fp16 = false;
    const bool want_core_fp16 = false;
#endif
    const uint64_t qkv_bytes = uint64_t(tokens) * uint64_t(gp_base.qkv_stride) * (qkv_fp16 ? 2u : 4u);
    const bool use_bypass = (qkv_bytes >= 2u * 1024u * 1024u);
    if (use_bypass) {
#if defined(FTT_HEXAGON_W8A8_HMX)
        hmx_w8a8::ddr_bypass_flush_if_needed(gp_base.qkv, qkv_bytes);
#else
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
#endif
    }
    const bool use_o_udma = core && (core_stride * 4 <= 0xffff)
                            && (uint64_t(tokens) * uint64_t(core_stride) * 4u >= 2u * 1024u * 1024u);
    const bool core_fp16 = want_core_fp16 && use_o_udma && (uint64_t(tokens) * uint64_t(core_stride) * 2u >= 2u * 1024u * 1024u);
#if defined(FTT_HEXAGON_W8A8_HMX)
    if (use_o_udma)
        hmx_w8a8::ddr_bypass_prepare_dst(core, uint64_t(tokens) * uint64_t(core_stride) * (core_fp16 ? 2u : 4u));
#endif

    const unsigned nblocks = unsigned((tokens + C64 - 1) / C64);
    const bool pairs = gp_base.tiled && gp_base.key_heads * 2 == int64_t(heads);
    const bool keep_pairs = pairs || (!gp_base.tiled && gp_base.repeats == 2 && (heads % 2 == 0));
    auto order = [&](unsigned i) -> unsigned { return pairs ? (i >> 1) + (i & 1) * unsigned(gp_base.key_heads) : i; };

    uint8_t *base = area, *cfg = base + TILE;
    const uint32_t cfg_offset = uint32_t(cfg - base);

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

    alignas(64) unsigned a_next_blk[64] = {};
    // Single persistent parallel_parts + single hmx_lock across ALL head groups & gate transposes
    // (eliminates 3 pool wakeups + 1 hmx_lock/unlock per GDN layer = 72 wakeups + 24 locks on 4B!).
    auto body_all = [&](unsigned part, unsigned parts) {
        uint32_t ls = 0u;
        udma_descriptor *o_dma[2] = {nullptr, nullptr};
        unsigned o_ping = 0u;
        bool hvx_locked = false;
        if (part == 0) {
            if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
            if (!hmx_lock()) __builtin_trap();
            if (hexkl_micro_hmx_setup_acc_read_f16(base, cfg_offset)) __builtin_trap();
            hexkl_micro_hmx_acc_clear_f16();  // ONCE! acc_to (:after.hf = acc) auto-clears every readout!
        }

        for (unsigned g_beg = 0; g_beg < heads; g_beg += C64_GRP) {
            const unsigned g_cnt = (heads - g_beg < C64_GRP) ? (heads - g_beg) : C64_GRP;
            const unsigned total_items = nblocks * g_cnt;
            uint8_t *sarea = cfg + config;
            uint8_t *work = sarea + size_t(g_cnt) * HD * HD * 4u;
            uint32_t v_off = uint32_t(((work + size_t(g_cnt) * C64_HEAD_TILES * TILE) - area + 2047u) & ~2047u);
            uint8_t *vbuf_base = area + v_off;
            uint8_t *stage_base = vbuf_base + size_t(g_cnt) * C64_VBUF_BYTES;
            uint8_t *out_stage_base = stage_base + size_t(pool_parts) * 2u * C64_STAGE_SLOT;
            uint8_t *extra_vtcm = out_stage_base + size_t(pool_parts) * 2u * C64_OUT_SLOT;
            const size_t hg_bytes = (size_t(g_cnt) * sizeof(head_gates_c64) + 127u) & ~size_t(127u);
            const size_t pre_g_bytes = (size_t(g_cnt) * size_t(tokens) * 4u + 127u) & ~size_t(127u);
            const bool use_vtcm_gates = (size_t(extra_vtcm - area) + hg_bytes + 2u * pre_g_bytes <= hmx_vtcm_bytes);
            head_gates_c64 *hg_vtcm = use_vtcm_gates ? reinterpret_cast<head_gates_c64 *>(extra_vtcm) : nullptr;
            float *pre_bb = use_vtcm_gates ? reinterpret_cast<float *>(extra_vtcm + hg_bytes) : nullptr;
            float *pre_ld = use_vtcm_gates ? reinterpret_cast<float *>(extra_vtcm + hg_bytes + pre_g_bytes) : nullptr;

            unsigned real_head[C64_GRP];
            bool is_sib[C64_GRP];
            for (unsigned s = 0; s < g_cnt; ++s) {
                real_head[s] = order(g_beg + s);
                if (keep_pairs && (s & 1u) == 1u) {
                    const int64_t kh = gp_base.tiled ? int64_t(real_head[s]) % gp_base.key_heads : int64_t(real_head[s]) / gp_base.repeats;
                    const int64_t kp = gp_base.tiled ? int64_t(real_head[s - 1]) % gp_base.key_heads : int64_t(real_head[s - 1]) / gp_base.repeats;
                    is_sib[s] = (kh == kp);
                } else {
                    is_sib[s] = false;
                }
            }
            if (use_vtcm_gates) {
                const int64_t t_beg = tokens * part / parts;
                const int64_t t_end = tokens * (part + 1) / parts;
                const int64_t stride_g = 2 * gp_base.value_heads;
                for (int64_t t = t_beg; t < t_end; ++t) {
                    const float *row = gp_base.gates + t * stride_g;
                    for (unsigned s = 0; s < g_cnt; ++s) {
                        const unsigned rh = real_head[s];
                        pre_bb[size_t(s) * size_t(tokens) + size_t(t)] = row[2 * rh];
                        pre_ld[size_t(s) * size_t(tokens) + size_t(t)] = row[2 * rh + 1];
                    }
                }
            }
            gdn_flow &f = g_flow;
            if (part == 0) {
                flow_reset(g_cnt);
                f.heads = g_cnt;
                for (unsigned b = 0; b < 64u && b < nblocks; ++b) a_next_blk[b] = 0u;
            }
            bar_wait(parts, ls);

            const bool use_pair_units = keep_pairs && ((g_cnt % 2u) == 0u);
            const unsigned n_units_a = use_pair_units ? (g_cnt / 2u) : g_cnt;

            auto hvx_one_c64 = [&](unsigned p_id) -> bool {
                unsigned idx;
                if (flow_claim(&f.q2_claim, &f.q2_pub, idx)) {
                    const gdn_flow_item it = f.q2_all[idx & (GDN_FLOW_Q_SZ - 1)];
                    const int64_t start = int64_t(it.b) * C64;
                    const unsigned rows = unsigned(tokens - start < int64_t(C64) ? tokens - start : int64_t(C64));
                    float *ost = reinterpret_cast<float *>(out_stage_base + (size_t(p_id) * 2u + o_ping) * C64_OUT_SLOT);
                    float *c_blk = nullptr;
                    if (core) {
                        c_blk = core_fp16 ? reinterpret_cast<float *>(reinterpret_cast<_Float16 *>(core) + start * core_stride)
                                          : (core + start * core_stride);
                    }
#if defined(FTT_GDN_C64_PROF)
                    const uint64_t _te0 = HAP_perf_get_time_us();
#endif
                    phase_e_c64(state, c_blk, core_stride, rows,
                                it.b + 1u == nblocks, use_o_udma, core_fp16, sarea, work, ost, o_dma[o_ping], p_id, it.h, real_head[it.h], hg_vtcm);
#if defined(FTT_GDN_C64_PROF)
                    g_gdn_c64_prof.e_us[p_id] += HAP_perf_get_time_us() - _te0;
#endif
                    o_ping ^= 1u;
                    __atomic_store_n(&f.e_done_head[it.h], unsigned(it.b) + 1u, __ATOMIC_RELEASE);
                    __atomic_fetch_add(&f.e_done, 1u, __ATOMIC_RELEASE);
                    return true;
                }
                if (flow_claim(&f.q1_claim, &f.q1_pub, idx)) {
                    const gdn_flow_item it = f.q1_all[idx & (GDN_FLOW_Q_SZ - 1)];
#if defined(FTT_GDN_C64_PROF)
                    const uint64_t _tc0 = HAP_perf_get_time_us();
#endif
                    phase_c_c64(work, vbuf_base, it.h, is_sib[it.h] ? (it.h - 1u) : it.h, hg_vtcm);
#if defined(FTT_GDN_C64_PROF)
                    g_gdn_c64_prof.c_us[p_id] += HAP_perf_get_time_us() - _tc0;
#endif
                    __atomic_store_n(&f.c_done[it.h], unsigned(it.b) + 1u, __ATOMIC_RELEASE);
                    return true;
                }
                return false;
            };

            if (part == 0) {
                unsigned h1_done[C64_GRP] = {}, h2_done[C64_GRP] = {};
                unsigned n1 = 0, n2 = 0;
                bool has_p1 = false, has_p2 = false;
                gdn_flow_item p1_it = {}, p2_it = {};
                const uint8_t *p1_tile = nullptr, *p2_tile = nullptr;
                auto flush_pending = [&]() {
                    if (has_p1) {
                        flow_probe(p1_tile);
                        f.q1_all[n1 & (GDN_FLOW_Q_SZ - 1)] = p1_it;
                        __atomic_store_n(&f.q1_pub, ++n1, __ATOMIC_RELEASE);
                        has_p1 = false;
                    }
                    if (has_p2) {
                        flow_probe(p2_tile);
                        f.q2_all[n2 & (GDN_FLOW_Q_SZ - 1)] = p2_it;
                        __atomic_store_n(&f.q2_pub, ++n2, __ATOMIC_RELEASE);
                        has_p2 = false;
                    }
                };

                while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < total_items) {
                    bool issued = false;
                    for (unsigned s = 0; n2 + unsigned(has_p2) < total_items && s < g_cnt && !issued; ++s) {
                        const unsigned b = h2_done[s];
                        if (b >= nblocks || __atomic_load_n(&f.c_done[s], __ATOMIC_ACQUIRE) <= b) continue;
#if defined(FTT_GDN_C64_PROF)
                        const uint64_t _th2 = HAP_perf_get_time_us();
#endif
                        const head_tiles_c64 T = tiles_of_c64(work, s);
                        mm(T.Tmat + 3 * TILE, T.Tmat + 0 * TILE, 1); acc_to(base, cfg_offset, T.Tmat + 4 * TILE);
                        mm(T.Tmat + 2 * TILE, T.Tmat + 4 * TILE, 1); acc_to(base, cfg_offset, T.Tmat + 1 * TILE);
                        for (unsigned n = 0; n < 4; ++n) {
                            mm(T.Tmat + 0 * TILE, T.ks + (2 * n) * TILE, 1); acc_to(base, cfg_offset, T.gq + (2 * n + 0) * TILE);
                            mm(T.Tmat + 1 * TILE, T.ks + (2 * n) * TILE, 2); acc_to(base, cfg_offset, T.gq + (2 * n + 1) * TILE);
                        }
                        if (core) {
                            for (unsigned n = 0; n < 4; ++n) {
                                mm(T.mq + 0 * TILE, T.gq + (2 * n) * TILE, 1); acc_to(base, cfg_offset, T.gk + (2 * n + 0) * TILE);
                                mm(T.mq + 1 * TILE, T.gq + (2 * n) * TILE, 2); acc_to(base, cfg_offset, T.gk + (2 * n + 1) * TILE);
                            }
                        }
                        for (unsigned n = 0; n < 4; ++n) {
                            for (unsigned it = 0; it < 4; ++it) {
                                mm(T.pktr + (it * 2) * TILE, T.gq + (2 * n) * TILE, 2);
                                acc_to(base, cfg_offset, T.wb_s + (n * 4 + it) * TILE);
                            }
                        }
                        flush_pending();
#if defined(FTT_GDN_C64_PROF)
                        g_gdn_c64_prof.h2_us += HAP_perf_get_time_us() - _th2;
#endif
                        h2_done[s] = b + 1u;
                        p2_it = {uint16_t(s), uint16_t(b)};
                        p2_tile = T.wb_s + 15 * TILE;
                        has_p2 = true;
                        issued = true;
                    }
                    for (unsigned s = 0; n1 + unsigned(has_p1) < total_items && s < g_cnt && !issued; ++s) {
                        const unsigned b = h1_done[s];
                        if (b >= nblocks || __atomic_load_n(&f.a_done[s], __ATOMIC_ACQUIRE) <= b) continue;
                        if (is_sib[s]) {
                            if (h1_done[s - 1u] <= b) continue;
                        } else if (b > 0 && s + 1u < g_cnt && is_sib[s + 1u]) {
                            if (__atomic_load_n(&f.c_done[s + 1u], __ATOMIC_ACQUIRE) < b) continue;
                        }
                        const head_tiles_c64 T = tiles_of_c64(work, s);
#if defined(FTT_GDN_C64_PROF)
                        const uint64_t _th1 = HAP_perf_get_time_us();
#endif
                        if (!is_sib[s]) {
                            mm(T.pq + 0 * TILE, T.pkt + 0 * TILE, 4); acc_to(base, cfg_offset, T.qko + 0 * TILE);
                            mm(T.pq + 4 * TILE, T.pkt + 0 * TILE, 4); acc_to(base, cfg_offset, T.qko + 1 * TILE);
                            mm(T.pq + 4 * TILE, T.pkt + 4 * TILE, 4); acc_to(base, cfg_offset, T.qko + 2 * TILE);
                            mm(T.pk + 0 * TILE, T.pkt + 0 * TILE, 4); acc_to(base, cfg_offset, T.kko + 0 * TILE);
                            mm(T.pk + 4 * TILE, T.pkt + 0 * TILE, 4); acc_to(base, cfg_offset, T.kko + 1 * TILE);
                            mm(T.pk + 4 * TILE, T.pkt + 4 * TILE, 4); acc_to(base, cfg_offset, T.kko + 2 * TILE);
                        }
                        for (unsigned n = 0; n < 4; ++n) {
                            const uint8_t *sn = T.wb_s + n * 4 * TILE;
                            mm(T.gk + 0 * TILE, sn, 4); acc_to(base, cfg_offset, T.ks + (2 * n + 0) * TILE);
                            mm(T.gk + 4 * TILE, sn, 4); acc_to(base, cfg_offset, T.ks + (2 * n + 1) * TILE);
                            mm(T.gq + 0 * TILE, sn, 4); acc_to(base, cfg_offset, T.qs + (2 * n + 0) * TILE);
                            mm(T.gq + 4 * TILE, sn, 4); acc_to(base, cfg_offset, T.qs + (2 * n + 1) * TILE);
                        }
                        flush_pending();
#if defined(FTT_GDN_C64_PROF)
                        g_gdn_c64_prof.h1_us += HAP_perf_get_time_us() - _th1;
#endif
                        h1_done[s] = b + 1u;
                        p1_it = {uint16_t(s), uint16_t(b)};
                        p1_tile = T.qs + 7 * TILE;
                        has_p1 = true;
                        issued = true;
                    }
                    if (!issued) {
                        if (has_p1 || has_p2) {
                            flush_pending();
                        } else if (!hvx_one_c64(0)) {
#if defined(FTT_GDN_C64_PROF)
                            const uint64_t _tw0 = HAP_perf_get_time_us();
#endif
                            flow_spin();
#if defined(FTT_GDN_C64_PROF)
                            g_gdn_c64_prof.hmx_wait_us += HAP_perf_get_time_us() - _tw0;
#endif
                        }
                    }
                }
                flush_pending();
            } else {
                udma_descriptor *pend[2][4] = {{nullptr, nullptr, nullptr, nullptr}, {nullptr, nullptr, nullptr, nullptr}};
                for (unsigned b = 0; b < nblocks; ++b) {
                    prep_args pa = gp_base;
                    pa.start = int64_t(b) * C64;
                    const int64_t rows_s = pa.tokens - pa.start < int64_t(C64) ? pa.tokens - pa.start : int64_t(C64);
                    auto issue_head = [&](unsigned s, unsigned ping) {
                        const unsigned hh = real_head[s];
                        const int64_t kk = pa.tiled ? int64_t(hh) % pa.key_heads : int64_t(hh) / pa.repeats;
                        float *buf = reinterpret_cast<float *>(stage_base + (size_t(part) * 2u + ping) * C64_STAGE_SLOT);
                        const bool sh = is_sib[s];
                        if (qkv_fp16) {
                            const _Float16 *row_h = reinterpret_cast<const _Float16 *>(pa.qkv) + pa.start * pa.qkv_stride;
                            _Float16 *q_h = reinterpret_cast<_Float16 *>(buf) + C64 * HD;
                            _Float16 *k_h = reinterpret_cast<_Float16 *>(buf + C64 * HD) + C64 * HD;
                            _Float16 *v_h = reinterpret_cast<_Float16 *>(buf + 2 * C64 * HD) + C64 * HD;
                            pend[ping][0] = sh ? nullptr : stage_rows_fp16(g_stage_rings[part], row_h + kk * HD, q_h, unsigned(rows_s), pa.qkv_stride, use_bypass);
                            pend[ping][1] = sh ? nullptr : stage_rows_fp16(g_stage_rings[part], row_h + pa.key_heads * HD + kk * HD, k_h, unsigned(rows_s), pa.qkv_stride, use_bypass);
                            pend[ping][2] = stage_rows_fp16(g_stage_rings[part], row_h + 2 * pa.key_heads * HD + int64_t(hh) * HD, v_h, unsigned(rows_s), pa.qkv_stride, use_bypass);
                        } else {
                            const float *row = pa.qkv + pa.start * pa.qkv_stride;
                            pend[ping][0] = sh ? nullptr : stage_rows(g_stage_rings[part], row + kk * HD, buf, unsigned(rows_s), pa.qkv_stride, use_bypass);
                            pend[ping][1] = sh ? nullptr : stage_rows(g_stage_rings[part], row + pa.key_heads * HD + kk * HD, buf + C64 * HD, unsigned(rows_s), pa.qkv_stride, use_bypass);
                            pend[ping][2] = stage_rows(g_stage_rings[part], row + 2 * pa.key_heads * HD + int64_t(hh) * HD, buf + 2 * C64 * HD, unsigned(rows_s), pa.qkv_stride, use_bypass);
                        }
                        if (b == 0) {
                            const head_tiles_c64 Ts = tiles_of_c64(work, s);
                            pend[ping][3] = stage_rows(g_stage_rings[part], state + size_t(hh) * HD * HD,
                                                       reinterpret_cast<float *>(Ts.pq), HD, HD, false);
                        } else {
                            pend[ping][3] = nullptr;
                        }
                    };
                    for (;;) {
                        const unsigned u = __atomic_fetch_add(&a_next_blk[b < 64u ? b : 63u], 1u, __ATOMIC_RELAXED);
                        if (u >= n_units_a) break;
                        const unsigned s_beg = use_pair_units ? (2u * u) : u;
                        const unsigned s_end = use_pair_units ? (2u * u + 2u) : (u + 1u);
                        for (unsigned s = s_beg; s < s_end; ++s) {
                            const unsigned ping = (s - s_beg) & 1u;
                            if (s == s_beg) issue_head(s, ping);
                            if (s + 1u < s_end) issue_head(s + 1u, ping ^ 1u);
                            if (b > 0) {
                                while (__atomic_load_n(&f.e_done_head[s], __ATOMIC_ACQUIRE) < b
                                       || (!is_sib[s] && s + 1u < g_cnt && is_sib[s + 1u]
                                           && __atomic_load_n(&f.a_done[s + 1u], __ATOMIC_ACQUIRE) < b))
                                    if (!hvx_one_c64(part)) flow_spin();
                            }
                            for (int k = 0; k < 4; ++k) if (pend[ping][k]) { udma_wait(pend[ping][k]); pend[ping][k] = nullptr; }
                            float *buf = reinterpret_cast<float *>(stage_base + (size_t(part) * 2u + ping) * C64_STAGE_SLOT);
                            const bool sh = is_sib[s];
#if defined(FTT_GDN_C64_PROF)
                            const uint64_t _ta0 = HAP_perf_get_time_us();
#endif
                            phase_a_c64(pa, state, sarea, work, vbuf_base, s, real_head[s], b == 0, sh, sh ? (s - 1u) : 0u,
                                        buf, buf + C64 * HD, buf + 2 * C64 * HD, qkv_fp16, hg_vtcm, pre_bb, pre_ld, b == 0, part);
#if defined(FTT_GDN_C64_PROF)
                            g_gdn_c64_prof.a_us[part] += HAP_perf_get_time_us() - _ta0;
#endif
                            __atomic_store_n(&f.a_done[s], b + 1u, __ATOMIC_RELEASE);
                        }
                    }
                }
                while (__atomic_load_n(&f.e_done, __ATOMIC_ACQUIRE) < total_items)
                    if (!hvx_one_c64(part)) flow_spin();
            }
            if (o_dma[0]) { udma_wait(o_dma[0]); o_dma[0] = nullptr; }
            if (o_dma[1]) { udma_wait(o_dma[1]); o_dma[1] = nullptr; }
            if (g_beg + C64_GRP < heads) bar_wait(parts, ls);
        }
        if (part == 0) {
            hmx_unlock();
            if (hvx_locked) qurt_hvx_unlock();
        }
    };
    parallel_parts([](void *o, unsigned p, unsigned ps) { (*static_cast<decltype(body_all) *>(o))(p, ps); }, &body_all);
    flow_reset(g_max);

#if defined(FTT_HEXAGON_W8A8_HMX)
    if (core) {
        if (core_fp16) {
            hmx_w8a8::ddr_bypass_mark_clean(core, uint64_t(tokens) * uint64_t(core_stride) * 2u);
            hmx_w8a8::fp16_buf_mark(core, tokens, core_stride);
        } else if (use_o_udma) {
            hmx_w8a8::ddr_bypass_mark_clean(core, uint64_t(tokens) * uint64_t(core_stride) * 4u);
            hmx_w8a8::fp16_buf_drop(core);
        } else {
            hmx_w8a8::ddr_bypass_drop_overlap(core, uint64_t(tokens) * uint64_t(core_stride) * 4u);
            hmx_w8a8::fp16_buf_drop(core);
        }
    }
#endif
    return true;
}
#endif

}  // namespace gdn_chunk

// The recurrence over `tokens` (a multiple of 32) prefill tokens of a 128 x 128
// head geometry on HMX. qkv row t (q of the key heads, k of the key heads, v of
// the value heads) at qkv + t * qkv_stride; gates[t * 2 * value_heads + 2h]
// beta and log decay of head h at token t; core row t at core + t * core_stride.
// Returns false (nothing done) when the geometry or VTCM does not fit.
template <int KeyDim>
inline bool gdn_chunk_rule(const float *qkv, int64_t qkv_stride, float *state, float *core, int64_t core_stride,
                           const float *gates, int64_t tokens, int64_t value_heads, int64_t key_heads,
                           int64_t repeats, int64_t value_dim, bool tiled, float epsilon, bool norm_add,
                           float query_scale) {
    using namespace gdn_chunk;
    if (KeyDim != int(HD) || value_dim != HD || tokens < 1 || value_heads > MAX_HEADS) return false;
    if constexpr (KeyDim == int(HD)) {
        g_gdn_spec_replay_fn = [](const float *qkv_r, int64_t qkv_s, float *st_r, const float *g_r,
                                  int64_t tok_r, int64_t vh_r, int64_t kh_r, int64_t rep_r, int64_t vd_r,
                                  bool til_r, float eps_r, bool na_r, float qs_r) -> bool {
            if (gdn_spec_replay_state_v81<128>(qkv_r, qkv_s, st_r, g_r, tok_r, vh_r, kh_r, rep_r,
                                               vd_r, til_r, eps_r, na_r)) {
                return true;
            }
            return gdn_chunk_rule<128>(qkv_r, qkv_s, st_r, nullptr, 0, g_r, tok_r, vh_r, kh_r, rep_r,
                                       vd_r, til_r, eps_r, na_r, qs_r);
        };
        if (gdn_spec_verify_active() && tokens <= 32) {
            gdn_spec_record_rec(qkv, qkv_stride, state, gates, tokens, value_heads, key_heads, repeats,
                                value_dim, tiled, epsilon, norm_add, query_scale);
        }
    }
    const uint32_t config = (hexkl_micro_hmx_config_size() + 2047u) & ~2047u;
    const bool phased = phased_area_bytes(config, unsigned(value_heads)) <= hmx_vtcm_bytes;
    if (!phased && (tokens % C || area_bytes(config) > hmx_vtcm_bytes)) return false;  // padding: phased only
    act_handoff_drop();  // this call uses the whole VTCM
    // One lease for the call: the states stay in VTCM from the first block to the last.
    uint8_t *area = hmx_acquire();
    if (!area) __builtin_trap();  // a configuration error, not a slow path: fail loudly
    uint8_t *scratch = nullptr, *stage = nullptr;
    {  // phased form: the prepared rows in VTCM after the work tiles when they fit (else g_block)
        const uint32_t used = (phased_area_bytes(config, unsigned(value_heads)) + 2047u) & ~2047u;
        if (phased && used + pool_parts * SCRATCH_PART <= hmx_vtcm_bytes) scratch = area + used;
#if !defined(FTT_GDN_NO_STAGE)
        if (scratch && used + pool_parts * 3 * SCRATCH_PART <= hmx_vtcm_bytes) stage = area + used + pool_parts * SCRATCH_PART;
#endif
    }
    if (phased) {
        const prep_args gp_base{qkv, qkv_stride, gates, 0, tokens, value_heads, key_heads, repeats,
                                tiled, norm_add, epsilon, query_scale};
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79) && !defined(FTT_GDN_SERIAL_PHASES)
        if (run_phased_all_c64(area, config, unsigned(value_heads), state, core, core_stride, tokens, gp_base)) {
            hmx_release();
            return true;
        }
#endif
        run_phased_all(area, config, unsigned(value_heads), state, core, core_stride, tokens, scratch, stage, gp_base);
        hmx_release();
        return true;
    }
    for (int64_t start = 0; start < tokens; start += C) {
        FTT_ROWS_TICK(_prep_t);
        g_prep = prep_args{qkv, qkv_stride, gates, start, tokens, value_heads, key_heads, repeats,
                           tiled, norm_add, epsilon, query_scale};
        for (int64_t h = 0; h < value_heads; ++h) rows_in_block(h);
        parallel_for(value_heads, [&](int64_t begin, int64_t end) {
            for (int64_t h = begin; h < end; ++h) prep_head(g_prep, h);
        });
        FTT_ROWS_ADD(8, _prep_t);
        FTT_ROWS_TICK(_wy_t);
        const run_args args{area, config, unsigned(value_heads), state, core + start * core_stride, core_stride,
                            start == 0, start + C >= tokens,
                            unsigned(tokens - start < int64_t(C) ? tokens - start : int64_t(C)), scratch, stage};
        bool hvx_locked = false;
        if (qurt_hvx_get_lock_val() != QURT_HVX_LOCKED) hvx_locked = !qurt_hvx_lock(QURT_HVX_MODE_128B);
        if (!hmx_lock()) __builtin_trap();
        run(args);
        hmx_unlock();
        if (hvx_locked) qurt_hvx_unlock();
        FTT_ROWS_ADD(9, _wy_t);
    }
    hmx_release();
    return true;
}

#else

template <int KeyDim>
inline bool gdn_chunk_rule(const float *, int64_t, float *, float *, int64_t, const float *, int64_t, int64_t, int64_t,
                           int64_t, int64_t, bool, float, bool, float) { return false; }

#endif

}  // namespace hexagon
}  // namespace ftt
