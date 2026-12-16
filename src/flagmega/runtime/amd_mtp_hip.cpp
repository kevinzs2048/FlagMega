// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Native RDNA3.5 (gfx1151) DP4A (v_dot4_i32_i8) multi-token (T=1..4) kernels
// for MTP speculative draft (1-layer) and batched target verification (T=2..4),
// plus load-time Q6_K -> Q4_0 draft-only LM head conversion.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

typedef int32_t v4i __attribute__((ext_vector_type(4)));
typedef float   v4f __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// ---------------------------------------------------------------------------
// 1. Fast Q8_1 Activation Quantizer for small T (T=1..16, K multiple of 32)
//    Output layout:
//      qi:    [T, K/4] int32 (packed 4x int8)
//      sc:    [T, K/32] float
//      sum16: [T, K/16] float
// ---------------------------------------------------------------------------
__global__ void mt_quant_q8_1_kernel(
    const float* __restrict__ x,
    int32_t*     __restrict__ qi,
    float*       __restrict__ sc_out,
    float*       __restrict__ sum16_out,
    int T, int K
) {
    const int g = blockIdx.x;    // 0 .. K/32 - 1
    const int t = blockIdx.y;    // 0 .. T - 1
    const int lane = threadIdx.x; // 0..31
    if (t >= T) return;

    const int64_t base = (int64_t)t * K + g * 32;
    float v = x[base + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor(amax, s, 32));
    float sc = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_sc)));

    // Pack 4 contiguous lanes into int32 via shuffle!
    int q0 = __shfl(q, (lane & ~3) + 0, 32) & 0xFF;
    int q1 = __shfl(q, (lane & ~3) + 1, 32) & 0xFF;
    int q2 = __shfl(q, (lane & ~3) + 2, 32) & 0xFF;
    int q3 = __shfl(q, (lane & ~3) + 3, 32) & 0xFF;
    if ((lane & 3) == 0) {
        qi[((int64_t)t * (K >> 2)) + g * 8 + (lane >> 2)] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    // 16-element sum for Q4_K / Q6_K offset term
    int s16 = q;
    #pragma unroll
    for (int s = 8; s >= 1; s >>= 1) s16 += __shfl_xor(s16, s, 16);
    if (lane == 0) {
        sc_out[(int64_t)t * (K >> 5) + g] = sc;
        sum16_out[(int64_t)t * (K >> 4) + g * 2] = float(s16) * sc;
    } else if (lane == 16) {
        sum16_out[(int64_t)t * (K >> 4) + g * 2 + 1] = float(s16) * sc;
    }
}

// ---------------------------------------------------------------------------
// 2. Multi-Token Q4_K DP4A GEMV (T = 1..4, 1 Wave per Row, Dual-Nibble, ZERO LDS!)
//    128 threads = 4 independent waves = 4 rows/CTA.
//    Each lane handles 1 pair of 64 elems (lo4 + hi4) -> reads Q4_K bytes ONCE (2x less L1/L2 traffic!),
//    zero __syncthreads(), bit-identical across T=1..4!
//    Supports K in {512, 2048, 4096} (any multiple of 256).
// ---------------------------------------------------------------------------
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void mt_q4k_dp4a_kernel(
    const int32_t* __restrict__ qi,     // [T, K/4]
    const float*   __restrict__ asc,    // [T, K/32]
    const float*   __restrict__ asum16, // [T, K/16]
    const uint8_t* __restrict__ w,      // [N, row_bytes]
    float*         __restrict__ out,    // [T, N]
    int T, int N, int K
) {
    const int wid  = threadIdx.x >> 5;  // 0..3 -> 4 rows/CTA
    const int lane = threadIdx.x & 31;  // 0..31 -> 32 pairs of 64 = 2048 elems/pass!
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;

    const int n_blks  = K >> 8;
    const int n_pairs = K >> 6;         // 8 (K=512), 32 (K=2048), 64 (K=4096)
    const int g_total = K >> 5;
    const int64_t row_bytes = (int64_t)n_blks * 144;
    const uint8_t* row_ptr  = w + (int64_t)nr * row_bytes;

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int p = lane; p < n_pairs; p += 32) {
        const int blk  = p >> 2;
        const int pair = p & 3;
        const uint8_t* bp = row_ptr + (int64_t)blk * 144;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
        uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        uint16_t d_bits  = uint16_t(h0 & 0xFFFFu);
        uint16_t dm_bits = uint16_t(h0 >> 16);
        float d    = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));

        // Decode BOTH even (lo4) and odd (hi4) sub-block scales & mins from 1 header load!
        const int sub_e = pair * 2;
        const int j_e   = sub_e & 3;
        const int j_o   = j_e + 1;
        uint32_t s0e = (h1 >> (j_e * 8)) & 0xFFu, s1e = (h2 >> (j_e * 8)) & 0xFFu;
        uint32_t s0o = (h1 >> (j_o * 8)) & 0xFFu, s1o = (h2 >> (j_o * 8)) & 0xFFu;
        uint32_t sce, mne, sco, mno;
        if (sub_e < 4) {
            sce = s0e & 63u; mne = s1e & 63u;
            sco = s0o & 63u; mno = s1o & 63u;
        } else {
            uint32_t s2e = (h3 >> (j_e * 8)) & 0xFFu;
            uint32_t s2o = (h3 >> (j_o * 8)) & 0xFFu;
            sce = (s2e & 0xFu) | ((s0e >> 2) & 0x30u);
            mne = (s2e >> 4)   | ((s1e >> 2) & 0x30u);
            sco = (s2o & 0xFu) | ((s0o >> 2) & 0x30u);
            mno = (s2o >> 4)   | ((s1o >> 2) & 0x30u);
        }
        float dsc_e = d * float(sce), dmn_e = dmin * float(mne);
        float dsc_o = d * float(sco), dmn_o = dmin * float(mno);

        // Load 32 bytes ONCE for both low and high nibbles!
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32);
        v4i w0 = *reinterpret_cast<const v4i*>(wp);
        v4i w1 = *reinterpret_cast<const v4i*>(wp + 4);

        const int g_e = p * 2;
        const int g_o = g_e + 1;
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const int32_t* qp = qi + (int64_t)t * (K >> 2) + g_e * 8;
                v4i a0 = *reinterpret_cast<const v4i*>(qp);
                v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
                int32_t de = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    de = sdot4(int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu), a0[i], de);
                    de = sdot4(int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu), a1[i], de);
                }
                float sc_e  = asc[(int64_t)t * g_total + g_e];
                float sum_e = asum16[(int64_t)t * (g_total * 2) + g_e * 2]
                            + asum16[(int64_t)t * (g_total * 2) + g_e * 2 + 1];

                v4i b0 = *reinterpret_cast<const v4i*>(qp + 8);
                v4i b1 = *reinterpret_cast<const v4i*>(qp + 12);
                int32_t do_ = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    do_ = sdot4(int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], do_);
                    do_ = sdot4(int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], do_);
                }
                float sc_o  = asc[(int64_t)t * g_total + g_o];
                float sum_o = asum16[(int64_t)t * (g_total * 2) + g_o * 2]
                            + asum16[(int64_t)t * (g_total * 2) + g_o * 2 + 1];

                acc[t] += (float(de) * (dsc_e * sc_e) - dmn_e * sum_e)
                        + (float(do_) * (dsc_o * sc_o) - dmn_o * sum_o);
            }
        }
    }

    // 1-wave warp shuffle reduction (ZERO LDS, ZERO __syncthreads()!)
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = acc[t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
            if (lane == 0) out[(int64_t)t * N + nr] = v;
        }
    }
}

// Fast 8-lane-per-row Q4_K DP4A GEMV for K=512 (shared_down!): 4 rows/wave = 16 rows/CTA (128 threads), 100% lane util!
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void mt_q4k_k512_dp4a_kernel(
    const int32_t* __restrict__ qi,     // [T, 128]
    const float*   __restrict__ asc,    // [T, 16]
    const float*   __restrict__ asum16, // [T, 32]
    const uint8_t* __restrict__ w,      // [N, 288]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int tid   = threadIdx.x; // 0..127 -> 16 rows x 8 pairs (8 pairs * 64 = 512!)
    const int r_loc = tid >> 3;    // 0..15
    const int p     = tid & 7;     // 0..7
    const int nr    = blockIdx.x * 16 + r_loc;
    if (nr >= N) return;

    const int blk   = p >> 2;      // 0 or 1
    const int pair  = p & 3;       // 0..3
    const int sub_e = pair * 2;
    const int j_e   = sub_e & 3;
    const int j_o   = j_e + 1;

    const uint8_t* bp = w + (int64_t)nr * 288 + (int64_t)blk * 144;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
    uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
    uint16_t d_bits  = uint16_t(h0 & 0xFFFFu);
    uint16_t dm_bits = uint16_t(h0 >> 16);
    float d    = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));
    uint32_t s0e = (h1 >> (j_e * 8)) & 0xFFu, s1e = (h2 >> (j_e * 8)) & 0xFFu;
    uint32_t s0o = (h1 >> (j_o * 8)) & 0xFFu, s1o = (h2 >> (j_o * 8)) & 0xFFu;
    uint32_t sce, mne, sco, mno;
    if (sub_e < 4) { sce = s0e & 63u; mne = s1e & 63u; sco = s0o & 63u; mno = s1o & 63u; }
    else {
        uint32_t s2e = (h3 >> (j_e * 8)) & 0xFFu, s2o = (h3 >> (j_o * 8)) & 0xFFu;
        sce = (s2e & 0xFu) | ((s0e >> 2) & 0x30u); mne = (s2e >> 4) | ((s1e >> 2) & 0x30u);
        sco = (s2o & 0xFu) | ((s0o >> 2) & 0x30u); mno = (s2o >> 4) | ((s1o >> 2) & 0x30u);
    }
    float dsc_e = d * float(sce), dmn_e = dmin * float(mne);
    float dsc_o = d * float(sco), dmn_o = dmin * float(mno);

    const uint32_t* wp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32);
    v4i w0 = *reinterpret_cast<const v4i*>(wp);
    v4i w1 = *reinterpret_cast<const v4i*>(wp + 4);

    const int g_e = p * 2, g_o = g_e + 1;
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + (int64_t)t * 128 + g_e * 8;
            v4i a0 = *reinterpret_cast<const v4i*>(qp);
            v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
            int32_t de = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                de = sdot4(int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu), a0[i], de);
                de = sdot4(int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu), a1[i], de);
            }
            float sc_e  = asc[(int64_t)t * 16 + g_e];
            float sum_e = asum16[(int64_t)t * 32 + g_e * 2] + asum16[(int64_t)t * 32 + g_e * 2 + 1];

            v4i b0 = *reinterpret_cast<const v4i*>(qp + 8);
            v4i b1 = *reinterpret_cast<const v4i*>(qp + 12);
            int32_t do_ = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                do_ = sdot4(int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], do_);
                do_ = sdot4(int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], do_);
            }
            float sc_o  = asc[(int64_t)t * 16 + g_o];
            float sum_o = asum16[(int64_t)t * 32 + g_o * 2] + asum16[(int64_t)t * 32 + g_o * 2 + 1];

            float v = (float(de) * (dsc_e * sc_e) - dmn_e * sum_e)
                    + (float(do_) * (dsc_o * sc_o) - dmn_o * sum_o);
            v += __shfl_xor(v, 4, 8);
            v += __shfl_xor(v, 2, 8);
            v += __shfl_xor(v, 1, 8);
            if (p == 0) out[(int64_t)t * N + nr] = v;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Multi-Token Q6_K DP4A GEMV (T = 1..4, 64 threads = 2 warps per CTA)
//    Used for Q6_K dense projections AND exact Q6_K lm_head (all T tokens in 1 pass!)
//    Vectorized 32-bit memcpy loads + fixed ROWS_PER_CTA=2 for bit-exactness across T=1..4!
// ---------------------------------------------------------------------------
template <int T_MAX, int ROWS_PER_CTA>
__global__ __launch_bounds__(64, 4)
void mt_q6k_dp4a_kernel(
    const int32_t* __restrict__ qi,     // [T, K/4]
    const float*   __restrict__ asc,    // [T, K/32]
    const float*   __restrict__ asum16, // [T, K/16]
    const uint8_t* __restrict__ w,      // [N, row_bytes]
    float*         __restrict__ out,    // [T, N]
    int T, int N, int K
) {
    const int tid  = threadIdx.x; // 0..63 -> 1 group of 32 per 2048-K pass
    const int row0 = blockIdx.x * ROWS_PER_CTA;
    const int n_blks = K >> 8;
    const int64_t row_bytes = (int64_t)n_blks * 210;
    const int g_total = K >> 5;

    float acc[ROWS_PER_CTA][T_MAX];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r)
        for (int t = 0; t < T_MAX; ++t) acc[r][t] = 0.0f;

    #pragma unroll 1
    for (int g = tid; g < g_total; g += 64) {
        const int blk = g >> 3;
        const int sub = g & 7;      // 0..7 -> hf = sub>>2, qtr = sub&3
        const int hf  = sub >> 2;
        const int qtr = sub & 3;
        const int ql_off = hf * 64 + (qtr & 1) * 32;
        const int qh_off = 128 + hf * 32;
        const int ql_sh  = (qtr >> 1) * 4;
        const int qh_sh  = qtr * 2;
        const int sc_off = 192 + hf * 8 + qtr * 2;

        int32_t ax[T_MAX][8];
        float sc_a[T_MAX], sum0[T_MAX], sum1[T_MAX];
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const int32_t* qp = qi + (int64_t)t * (K >> 2) + g * 8;
                *reinterpret_cast<v4i*>(&ax[t][0]) = *reinterpret_cast<const v4i*>(qp);
                *reinterpret_cast<v4i*>(&ax[t][4]) = *reinterpret_cast<const v4i*>(qp + 4);
                sc_a[t] = asc[(int64_t)t * g_total + g];
                sum0[t] = asum16[(int64_t)t * (g_total * 2) + g * 2 + 0];
                sum1[t] = asum16[(int64_t)t * (g_total * 2) + g * 2 + 1];
            }
        }

        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) {
            int nr = row0 + r;
            if (nr < N) {
                const uint8_t* bp = w + (int64_t)nr * row_bytes + (int64_t)blk * 210;
                const uint16_t* p16 = reinterpret_cast<const uint16_t*>(bp);
                uint16_t d_bits  = p16[104];
                uint16_t sc_pair = p16[sc_off >> 1];
                float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
                float ds0 = d * float(int8_t(sc_pair & 0xFFu));
                float ds1 = d * float(int8_t(sc_pair >> 8));

                int32_t wv[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t ql_w, qh_w;
                    __builtin_memcpy(&ql_w, bp + ql_off + i * 4, 4);
                    __builtin_memcpy(&qh_w, bp + qh_off + i * 4, 4);
                    uint32_t lo = (ql_w >> ql_sh) & 0x0F0F0F0Fu;
                    uint32_t hi = ((qh_w >> qh_sh) & 0x03030303u) << 4;
                    wv[i] = int32_t(lo | hi);
                }

                #pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) {
                        int32_t d0 = 0, d1 = 0;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            d0 = sdot4(wv[i],     ax[t][i],     d0);
                            d1 = sdot4(wv[i + 4], ax[t][i + 4], d1);
                        }
                        acc[r][t] += float(d0) * (ds0 * sc_a[t]) - 32.0f * ds0 * sum0[t]
                                   + float(d1) * (ds1 * sc_a[t]) - 32.0f * ds1 * sum1[t];
                    }
                }
            }
        }
    }

    __shared__ float s_red[ROWS_PER_CTA][T_MAX][2];
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    #pragma unroll
    for (int r = 0; r < ROWS_PER_CTA; ++r) {
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float v = acc[r][t];
                #pragma unroll
                for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
                if (lane == 0) s_red[r][t][wid] = v;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_CTA; ++r) {
            int nr = row0 + r;
            if (nr < N) {
                #pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    if (t < T) out[(int64_t)t * N + nr] = s_red[r][t][0] + s_red[r][t][1];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Load-Time Q6_K -> Q4_0 Draft-Only LM Head Converter + Fast Q4_0 DP4A GEMV
//    Q4_0 block (18 bytes / 32 elems): fp16 d + 16 bytes (lo4=elems 0..15, hi4=elems 16..31)
//    Used ONLY for MTP draft proposal (1.35 ms vs 2.05 ms -> ZERO impact on verified output!)
// ---------------------------------------------------------------------------
__global__ void convert_q6k_to_q4_0_kernel(
    const uint8_t* __restrict__ w_q6k,  // [N, (K/256)*210]
    uint8_t*       __restrict__ w_q4_0, // [N, (K/32)*18]
    int N, int K
) {
    const int row = blockIdx.x;
    const int g   = threadIdx.x; // 0 .. K/32 - 1 (64 for K=2048)
    if (row >= N) return;

    const int n_blks = K >> 8;
    const int blk = g >> 3;
    const int sub = g & 7;
    const int hf  = sub >> 2;
    const int qtr = sub & 3;
    const int ql_off = hf * 64 + (qtr & 1) * 32;
    const int qh_off = 128 + hf * 32;
    const int ql_sh  = (qtr >> 1) * 4;
    const int qh_sh  = qtr * 2;
    const int sc_off = 192 + hf * 8 + qtr * 2;

    const uint8_t* bp = w_q6k + (int64_t)row * n_blks * 210 + (int64_t)blk * 210;
    uint16_t d_bits = uint16_t(bp[208]) | (uint16_t(bp[209]) << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float ds0 = d * float(int8_t(bp[sc_off + 0]));
    float ds1 = d * float(int8_t(bp[sc_off + 1]));

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = int((bp[ql_off + i] >> ql_sh) & 15u) | (int((bp[qh_off + i] >> qh_sh) & 3u) << 4);
        int q1 = int((bp[ql_off + 16 + i] >> ql_sh) & 15u) | (int((bp[qh_off + 16 + i] >> qh_sh) & 3u) << 4);
        vals[i]      = float(q0 - 32) * ds0;
        vals[16 + i] = float(q1 - 32) * ds1;
        amax = fmaxf(amax, fmaxf(fabsf(vals[i]), fabsf(vals[16 + i])));
    }
    float dq = amax * (1.0f / 7.5f);
    float idq = (amax > 0.0f) ? (7.5f / amax) : 0.0f;
    __half dh = __float2half(dq);
    uint16_t dh_bits = *reinterpret_cast<const uint16_t*>(&dh);

    uint8_t* dst = w_q4_0 + ((int64_t)row * (K >> 5) + g) * 18;
    dst[0] = uint8_t(dh_bits & 0xFFu);
    dst[1] = uint8_t(dh_bits >> 8);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int c0 = max(0, min(15, __float2int_rn(vals[i] * idq + 8.0f)));
        int c1 = max(0, min(15, __float2int_rn(vals[16 + i] * idq + 8.0f)));
        dst[2 + i] = uint8_t(c0 | (c1 << 4));
    }
}

// 1-Wave Zero-LDS Q4_0 DP4A GEMV (4 rows/CTA = 128 threads, 2 groups of 32 per lane = full K=2048!)
__global__ __launch_bounds__(128, 4)
void q4_0_gemv_1tok_dp4a_kernel(
    const int32_t* __restrict__ qi,     // [1, K/4]
    const float*   __restrict__ asc,    // [1, K/32]
    const float*   __restrict__ asum16, // [1, K/16]
    const uint8_t* __restrict__ w_q4_0, // [N, (K/32)*18]
    float*         __restrict__ out,    // [N]
    int N, int K
) {
    const int wid  = threadIdx.x >> 5;  // 0..3 -> 4 rows/CTA
    const int lane = threadIdx.x & 31;  // 0..31 -> 2 groups/lane = 64 groups = K=2048!
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;
    const int g_total = K >> 5;
    const int64_t row_bytes = (int64_t)g_total * 18;
    const uint8_t* row_ptr = w_q4_0 + (int64_t)nr * row_bytes;

    float acc = 0.0f;
    #pragma unroll 1
    for (int g = lane; g < g_total; g += 32) {
        const int32_t* qp = qi + g * 8;
        v4i a0 = *reinterpret_cast<const v4i*>(qp);
        v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
        float sc_a  = asc[g];
        float sum_a = asum16[g * 2] + asum16[g * 2 + 1];

        const uint8_t* bp = row_ptr + (int64_t)g * 18;
        uint16_t d_bits;
        __builtin_memcpy(&d_bits, bp, 2);
        float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        int32_t dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t packed;
            __builtin_memcpy(&packed, bp + 2 + i * 4, 4);
            dot = sdot4(int32_t(packed & 0x0F0F0F0Fu),        a0[i], dot);
            dot = sdot4(int32_t((packed >> 4) & 0x0F0F0F0Fu), a1[i], dot);
        }
        acc += float(dot) * (d * sc_a) - 8.0f * d * sum_a;
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor(acc, sh, 32);
    if (lane == 0) out[nr] = acc;
}

// Draft-only Q6_K -> Q3_0_32 converter & 1-Wave Zero-LDS DP4A GEMV (14 bytes / 32 weights = 222 MB -> ~0.95 ms!)
__global__ void convert_q6k_to_q3_0_kernel(
    const uint8_t* __restrict__ w_q6k,  // [N, (K/256)*210]
    uint8_t*       __restrict__ w_q3_0, // [N, (K/32)*14]
    int N, int K
) {
    const int row = blockIdx.x;
    const int g   = threadIdx.x; // 0 .. K/32 - 1
    if (row >= N) return;

    const int n_blks = K >> 8;
    const int blk = g >> 3, sub = g & 7, hf = sub >> 2, qtr = sub & 3;
    const int ql_off = hf * 64 + (qtr & 1) * 32;
    const int qh_off = 128 + hf * 32;
    const int ql_sh  = (qtr >> 1) * 4;
    const int qh_sh  = qtr * 2;
    const int sc_off = 192 + hf * 8 + qtr * 2;

    const uint8_t* bp = w_q6k + (int64_t)row * n_blks * 210 + (int64_t)blk * 210;
    uint16_t d_bits = uint16_t(bp[208]) | (uint16_t(bp[209]) << 8);
    float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float ds0 = d * float(int8_t(bp[sc_off + 0]));
    float ds1 = d * float(int8_t(bp[sc_off + 1]));

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int q0 = int((bp[ql_off + i] >> ql_sh) & 15u) | (int((bp[qh_off + i] >> qh_sh) & 3u) << 4);
        int q1 = int((bp[ql_off + 16 + i] >> ql_sh) & 15u) | (int((bp[qh_off + 16 + i] >> qh_sh) & 3u) << 4);
        vals[i]      = float(q0 - 32) * ds0;
        vals[16 + i] = float(q1 - 32) * ds1;
        amax = fmaxf(amax, fmaxf(fabsf(vals[i]), fabsf(vals[16 + i])));
    }
    float dq = amax * (1.0f / 3.5f);
    float idq = (amax > 0.0f) ? (3.5f / amax) : 0.0f;
    __half dh = __float2half(dq);
    uint16_t dh_bits = *reinterpret_cast<const uint16_t*>(&dh);

    int c[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) c[i] = max(0, min(7, __float2int_rn(vals[i] * idq + 4.0f)));

    uint32_t ql0 = 0, ql1 = 0, qh = 0;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        uint32_t b_ql0 = (c[b] & 3) | ((c[b + 8] & 3) << 2) | ((c[b + 16] & 3) << 4) | ((c[b + 24] & 3) << 6);
        uint32_t b_ql1 = (c[b + 4] & 3) | ((c[b + 12] & 3) << 2) | ((c[b + 20] & 3) << 4) | ((c[b + 28] & 3) << 6);
        uint32_t b_qh  = ((c[b] >> 2) & 1) | (((c[b + 4] >> 2) & 1) << 1)
                       | (((c[b + 8] >> 2) & 1) << 2) | (((c[b + 12] >> 2) & 1) << 3)
                       | (((c[b + 16] >> 2) & 1) << 4) | (((c[b + 20] >> 2) & 1) << 5)
                       | (((c[b + 24] >> 2) & 1) << 6) | (((c[b + 28] >> 2) & 1) << 7);
        ql0 |= b_ql0 << (b * 8);
        ql1 |= b_ql1 << (b * 8);
        qh  |= b_qh  << (b * 8);
    }

    uint8_t* dst = w_q3_0 + ((int64_t)row * (K >> 5) + g) * 14;
    __builtin_memcpy(dst,      &dh_bits, 2);
    __builtin_memcpy(dst + 2,  &ql0,     4);
    __builtin_memcpy(dst + 6,  &ql1,     4);
    __builtin_memcpy(dst + 10, &qh,      4);
}

__global__ __launch_bounds__(128, 4)
void q3_0_gemv_1tok_dp4a_kernel(
    const int32_t* __restrict__ qi,     // [1, K/4]
    const float*   __restrict__ asc,    // [1, K/32]
    const float*   __restrict__ asum16, // [1, K/16]
    const uint8_t* __restrict__ w_q3_0, // [N, (K/32)*14]
    float*         __restrict__ out,    // [N]
    int N, int K
) {
    const int wid  = threadIdx.x >> 5;  // 0..3 -> 4 rows/CTA
    const int lane = threadIdx.x & 31;  // 0..31 -> 2 groups/lane
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;
    const int g_total = K >> 5;
    const int64_t row_bytes = (int64_t)g_total * 14;
    const uint8_t* row_ptr = w_q3_0 + (int64_t)nr * row_bytes;

    float acc = 0.0f;
    #pragma unroll 1
    for (int g = lane; g < g_total; g += 32) {
        const int32_t* qp = qi + g * 8;
        v4i a0 = *reinterpret_cast<const v4i*>(qp);
        v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
        float sc_a  = asc[g];
        float sum_a = asum16[g * 2] + asum16[g * 2 + 1];

        const uint8_t* bp = row_ptr + (int64_t)g * 14;
        uint16_t d_bits; uint32_t ql0, ql1, qh;
        __builtin_memcpy(&d_bits, bp,      2);
        __builtin_memcpy(&ql0,    bp + 2,  4);
        __builtin_memcpy(&ql1,    bp + 6,  4);
        __builtin_memcpy(&qh,     bp + 10, 4);
        float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));

        int32_t dot = 0;
        dot = sdot4(int32_t((ql0 & 0x03030303u) | ((qh & 0x01010101u) << 2)),              a0[0], dot);
        dot = sdot4(int32_t((ql1 & 0x03030303u) | (((qh >> 1) & 0x01010101u) << 2)),       a0[1], dot);
        dot = sdot4(int32_t(((ql0 >> 2) & 0x03030303u) | (((qh >> 2) & 0x01010101u) << 2)),a0[2], dot);
        dot = sdot4(int32_t(((ql1 >> 2) & 0x03030303u) | (((qh >> 3) & 0x01010101u) << 2)),a0[3], dot);
        dot = sdot4(int32_t(((ql0 >> 4) & 0x03030303u) | (((qh >> 4) & 0x01010101u) << 2)),a1[0], dot);
        dot = sdot4(int32_t(((ql1 >> 4) & 0x03030303u) | (((qh >> 5) & 0x01010101u) << 2)),a1[1], dot);
        dot = sdot4(int32_t(((ql0 >> 6) & 0x03030303u) | (((qh >> 6) & 0x01010101u) << 2)),a1[2], dot);
        dot = sdot4(int32_t(((ql1 >> 6) & 0x03030303u) | (((qh >> 7) & 0x01010101u) << 2)),a1[3], dot);
        acc += float(dot) * (d * sc_a) - 4.0f * d * sum_a;
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) acc += __shfl_xor(acc, sh, 32);
    if (lane == 0) out[nr] = acc;
}

// ---------------------------------------------------------------------------
// 5. Multi-Token Deduplicated MoE DP4A Kernels (T=1..4, up to 32 unique experts!)
//    1-Wave Dual-Nibble (32 threads = full K=2048!), 4 rows/CTA (128 threads),
//    reads each Q4_K gate/up weight byte ONCE (2x less L1/L2 traffic!), ZERO LDS!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 4)
void mt_moe_gate_up_silu_q4k_dp4a_kernel(
    const int32_t* __restrict__ qi,          // [T, K/4]
    const float*   __restrict__ asc,         // [T, K/32]
    const float*   __restrict__ asum16,      // [T, K/16]
    const uint8_t* __restrict__ wg,          // [256, 512, 1152]
    const uint8_t* __restrict__ wu,          // [256, 512, 1152]
    float*         __restrict__ out_mid,     // [T*8, 512]
    const int32_t* __restrict__ u_exp,       // [n_unique]
    const int32_t* __restrict__ u_cnt,       // [n_unique] (1..4)
    const int32_t* __restrict__ u_toks,      // [n_unique, 4]
    const int32_t* __restrict__ u_slots,     // [n_unique, 4] (route index 0..T*8-1)
    const int32_t* __restrict__ d_n_unique,  // [1]
    int N, int K
) {
    const int uid = blockIdx.y;
    if (uid >= d_n_unique[0]) return;
    const int wid  = threadIdx.x >> 5;  // 0..3 -> 4 rows/CTA
    const int lane = threadIdx.x & 31;  // 0..31 -> 32 pairs of 64 = full K=2048!
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;

    const int exp = u_exp[uid];
    const int cnt = u_cnt[uid]; // 1..4
    const int64_t row_bytes = (int64_t)(K >> 8) * 144;
    const int64_t row_off   = ((int64_t)exp * N + nr) * row_bytes;
    const int g_total = K >> 5;

    const int blk   = lane >> 2;  // 0..7
    const int pair  = lane & 3;   // 0..3
    const int sub_e = pair * 2;
    const int j_e   = sub_e & 3;
    const int j_o   = j_e + 1;

    auto load_pair = [&](const uint8_t* wbase, v4i& w0, v4i& w1, float& dsc_e, float& dmn_e, float& dsc_o, float& dmn_o) {
        const uint8_t* bp = wbase + row_off + (int64_t)blk * 144;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
        uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        uint16_t d_bits  = uint16_t(h0 & 0xFFFFu);
        uint16_t dm_bits = uint16_t(h0 >> 16);
        float d    = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));
        uint32_t s0e = (h1 >> (j_e * 8)) & 0xFFu, s1e = (h2 >> (j_e * 8)) & 0xFFu;
        uint32_t s0o = (h1 >> (j_o * 8)) & 0xFFu, s1o = (h2 >> (j_o * 8)) & 0xFFu;
        uint32_t sce, mne, sco, mno;
        if (sub_e < 4) {
            sce = s0e & 63u; mne = s1e & 63u;
            sco = s0o & 63u; mno = s1o & 63u;
        } else {
            uint32_t s2e = (h3 >> (j_e * 8)) & 0xFFu;
            uint32_t s2o = (h3 >> (j_o * 8)) & 0xFFu;
            sce = (s2e & 0xFu) | ((s0e >> 2) & 0x30u);
            mne = (s2e >> 4)   | ((s1e >> 2) & 0x30u);
            sco = (s2o & 0xFu) | ((s0o >> 2) & 0x30u);
            mno = (s2o >> 4)   | ((s1o >> 2) & 0x30u);
        }
        dsc_e = d * float(sce); dmn_e = dmin * float(mne);
        dsc_o = d * float(sco); dmn_o = dmin * float(mno);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32);
        w0 = *reinterpret_cast<const v4i*>(wp);
        w1 = *reinterpret_cast<const v4i*>(wp + 4);
    };

    v4i wg0, wg1, wu0, wu1;
    float g_dsce, g_dmne, g_dsco, g_dmno;
    float u_dsce, u_dmne, u_dsco, u_dmno;
    load_pair(wg, wg0, wg1, g_dsce, g_dmne, g_dsco, g_dmno);
    load_pair(wu, wu0, wu1, u_dsce, u_dmne, u_dsco, u_dmno);

    const int g_e = lane * 2;
    const int g_o = g_e + 1;
    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        int tok = u_toks[uid * 4 + k];
        const int32_t* qp = qi + (int64_t)tok * (K >> 2) + g_e * 8;
        v4i a0 = *reinterpret_cast<const v4i*>(qp);
        v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
        int32_t dge = 0, due = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dge = sdot4(int32_t(uint32_t(wg0[i]) & 0x0F0F0F0Fu), a0[i], dge);
            dge = sdot4(int32_t(uint32_t(wg1[i]) & 0x0F0F0F0Fu), a1[i], dge);
            due = sdot4(int32_t(uint32_t(wu0[i]) & 0x0F0F0F0Fu), a0[i], due);
            due = sdot4(int32_t(uint32_t(wu1[i]) & 0x0F0F0F0Fu), a1[i], due);
        }
        float sc_e  = asc[(int64_t)tok * g_total + g_e];
        float sum_e = asum16[(int64_t)tok * (g_total * 2) + g_e * 2]
                    + asum16[(int64_t)tok * (g_total * 2) + g_e * 2 + 1];

        v4i b0 = *reinterpret_cast<const v4i*>(qp + 8);
        v4i b1 = *reinterpret_cast<const v4i*>(qp + 12);
        int32_t dgo = 0, duo = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dgo = sdot4(int32_t((uint32_t(wg0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], dgo);
            dgo = sdot4(int32_t((uint32_t(wg1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], dgo);
            duo = sdot4(int32_t((uint32_t(wu0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], duo);
            duo = sdot4(int32_t((uint32_t(wu1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], duo);
        }
        float sc_o  = asc[(int64_t)tok * g_total + g_o];
        float sum_o = asum16[(int64_t)tok * (g_total * 2) + g_o * 2]
                    + asum16[(int64_t)tok * (g_total * 2) + g_o * 2 + 1];

        float vg = (float(dge) * (g_dsce * sc_e) - g_dmne * sum_e)
                 + (float(dgo) * (g_dsco * sc_o) - g_dmno * sum_o);
        float vu = (float(due) * (u_dsce * sc_e) - u_dmne * sum_e)
                 + (float(duo) * (u_dsco * sc_o) - u_dmno * sum_o);

        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            vg += __shfl_xor(vg, sh, 32);
            vu += __shfl_xor(vu, sh, 32);
        }
        if (lane == 0) {
            int slot = u_slots[uid * 4 + k];
            out_mid[(int64_t)slot * N + nr] = (vg / (1.0f + __expf(-vg))) * vu;
        }
    }
}

// MoE Down Q4_K (K=512): Dual-Nibble 8-lane/row, 16 rows/CTA (128 threads), 2x fewer weight loads, ZERO LDS!
__global__ __launch_bounds__(128, 4)
void mt_moe_down_q4k_dp4a_kernel(
    const int32_t* __restrict__ qi,          // [T*8, 128]
    const float*   __restrict__ asc,         // [T*8, 16]
    const float*   __restrict__ asum16,      // [T*8, 32]
    const uint8_t* __restrict__ w,           // [256, 2048, 288]
    float*         __restrict__ out_routes,  // [T*8, 2048]
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ u_slots,     // [n_unique, 4]
    const float*   __restrict__ u_weights,   // [n_unique, 4]
    const int32_t* __restrict__ d_n_unique,
    int N
) {
    const int uid = blockIdx.y;
    if (uid >= d_n_unique[0]) return;
    const int tid   = threadIdx.x; // 0..127 -> 16 rows x 8 pairs = K=512!
    const int r_loc = tid >> 3;    // 0..15
    const int p     = tid & 7;     // 0..7
    const int nr    = blockIdx.x * 16 + r_loc;
    if (nr >= N) return;

    const int exp = u_exp[uid];
    const int cnt = u_cnt[uid];
    const int blk   = p >> 2;      // 0 or 1
    const int pair  = p & 3;       // 0..3
    const int sub_e = pair * 2;
    const int j_e   = sub_e & 3;
    const int j_o   = j_e + 1;

    const uint8_t* bp = w + ((int64_t)exp * N + nr) * 288 + (int64_t)blk * 144;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
    uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
    uint16_t d_bits  = uint16_t(h0 & 0xFFFFu);
    uint16_t dm_bits = uint16_t(h0 >> 16);
    float d    = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));
    uint32_t s0e = (h1 >> (j_e * 8)) & 0xFFu, s1e = (h2 >> (j_e * 8)) & 0xFFu;
    uint32_t s0o = (h1 >> (j_o * 8)) & 0xFFu, s1o = (h2 >> (j_o * 8)) & 0xFFu;
    uint32_t sce, mne, sco, mno;
    if (sub_e < 4) { sce = s0e & 63u; mne = s1e & 63u; sco = s0o & 63u; mno = s1o & 63u; }
    else {
        uint32_t s2e = (h3 >> (j_e * 8)) & 0xFFu, s2o = (h3 >> (j_o * 8)) & 0xFFu;
        sce = (s2e & 0xFu) | ((s0e >> 2) & 0x30u); mne = (s2e >> 4) | ((s1e >> 2) & 0x30u);
        sco = (s2o & 0xFu) | ((s0o >> 2) & 0x30u); mno = (s2o >> 4) | ((s1o >> 2) & 0x30u);
    }
    float dsc_e = d * float(sce), dmn_e = dmin * float(mne);
    float dsc_o = d * float(sco), dmn_o = dmin * float(mno);

    const uint32_t* wp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32);
    v4i w0 = *reinterpret_cast<const v4i*>(wp);
    v4i w1 = *reinterpret_cast<const v4i*>(wp + 4);

    const int g_e = p * 2, g_o = g_e + 1;
    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        int slot = u_slots[uid * 4 + k];
        const int32_t* qp = qi + (int64_t)slot * 128 + g_e * 8;
        v4i a0 = *reinterpret_cast<const v4i*>(qp);
        v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
        int32_t de = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            de = sdot4(int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu), a0[i], de);
            de = sdot4(int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu), a1[i], de);
        }
        float sc_e  = asc[(int64_t)slot * 16 + g_e];
        float sum_e = asum16[(int64_t)slot * 32 + g_e * 2] + asum16[(int64_t)slot * 32 + g_e * 2 + 1];

        v4i b0 = *reinterpret_cast<const v4i*>(qp + 8);
        v4i b1 = *reinterpret_cast<const v4i*>(qp + 12);
        int32_t do_ = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            do_ = sdot4(int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], do_);
            do_ = sdot4(int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], do_);
        }
        float sc_o  = asc[(int64_t)slot * 16 + g_o];
        float sum_o = asum16[(int64_t)slot * 32 + g_o * 2] + asum16[(int64_t)slot * 32 + g_o * 2 + 1];

        float val = (float(de) * (dsc_e * sc_e) - dmn_e * sum_e)
                  + (float(do_) * (dsc_o * sc_o) - dmn_o * sum_o);
        val += __shfl_xor(val, 4, 8);
        val += __shfl_xor(val, 2, 8);
        val += __shfl_xor(val, 1, 8);
        if (p == 0) {
            out_routes[(int64_t)slot * N + nr] = val * u_weights[uid * 4 + k];
        }
    }
}

// MoE Down K=512 (16 groups of 32 -> 1 wave of 32 threads handles 2 rows simultaneously! Zero LDS needed!)
template <bool IS_Q6K>
__global__ __launch_bounds__(64, 4)
void mt_moe_down_dp4a_kernel(
    const int32_t* __restrict__ qi,          // [T*8, 512/4]
    const float*   __restrict__ asc,         // [T*8, 16]
    const float*   __restrict__ asum16,      // [T*8, 32]
    const uint8_t* __restrict__ w,           // [256, 2048, 288 or 420]
    float*         __restrict__ out_routes,  // [T*8, 2048]
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ u_slots,     // [n_unique, 4]
    const float*   __restrict__ u_weights,   // [n_unique, 4]
    const int32_t* __restrict__ d_n_unique,
    int N
) {
    const int uid = blockIdx.y;
    if (uid >= d_n_unique[0]) return;
    const int tid = threadIdx.x;  // 0..63 -> 4 rows x 16 groups (each group = 32 elems, K=512!)
    const int r_loc = tid >> 4;   // 0..3
    const int g     = tid & 15;   // 0..15 (group of 32 in K=512)
    const int nr    = blockIdx.x * 4 + r_loc;
    if (nr >= N) return;

    const int exp = u_exp[uid];
    const int cnt = u_cnt[uid];
    constexpr int BLK_BYTES = IS_Q6K ? 210 : 144;
    const int64_t row_bytes = 2 * BLK_BYTES;
    const int blk = g >> 3;       // 0 or 1
    const int sub = g & 7;
    const uint8_t* bp = w + ((int64_t)exp * N + nr) * row_bytes + (int64_t)blk * BLK_BYTES;

    int32_t wv[8];
    float ds0, ds1, dmn = 0.0f;
    if constexpr (!IS_Q6K) {
        const int pair = sub >> 1;
        const int shift = (sub & 1) * 4;
        const int j = sub & 3;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
        uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        uint16_t d_bits  = uint16_t(h0 & 0xFFFFu);
        uint16_t dm_bits = uint16_t(h0 >> 16);
        float d    = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));
        uint32_t s0 = (h1 >> (j * 8)) & 0xFFu;
        uint32_t s1 = (h2 >> (j * 8)) & 0xFFu;
        uint32_t sc_q, mn_q;
        if (sub < 4) { sc_q = s0 & 63u; mn_q = s1 & 63u; }
        else {
            uint32_t s2 = (h3 >> (j * 8)) & 0xFFu;
            sc_q = (s2 & 0xFu) | ((s0 >> 2) & 0x30u);
            mn_q = (s2 >> 4)   | ((s1 >> 2) & 0x30u);
        }
        ds0 = d * float(sc_q);
        ds1 = ds0;
        dmn = dmin * float(mn_q);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32);
        v4i w0 = *reinterpret_cast<const v4i*>(wp);
        v4i w1 = *reinterpret_cast<const v4i*>(wp + 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            wv[i]     = (int32_t)((uint32_t(w0[i]) >> shift) & 0x0F0F0F0Fu);
            wv[i + 4] = (int32_t)((uint32_t(w1[i]) >> shift) & 0x0F0F0F0Fu);
        }
    } else {
        const int hf  = sub >> 2;
        const int qtr = sub & 3;
        const int ql_off = hf * 64 + (qtr & 1) * 32;
        const int qh_off = 128 + hf * 32;
        const int ql_sh  = (qtr >> 1) * 4;
        const int qh_sh  = qtr * 2;
        const int sc_off = 192 + hf * 8 + qtr * 2;
        const uint16_t* p16 = reinterpret_cast<const uint16_t*>(bp);
        uint16_t d_bits  = p16[104];
        uint16_t sc_pair = p16[sc_off >> 1];
        float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        ds0 = d * float(int8_t(sc_pair & 0xFFu));
        ds1 = d * float(int8_t(sc_pair >> 8));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t ql_w, qh_w;
            __builtin_memcpy(&ql_w, bp + ql_off + i * 4, 4);
            __builtin_memcpy(&qh_w, bp + qh_off + i * 4, 4);
            wv[i] = int32_t(((ql_w >> ql_sh) & 0x0F0F0F0Fu) | (((qh_w >> qh_sh) & 0x03030303u) << 4));
        }
    }

    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        int slot = u_slots[uid * 4 + k];
        const int32_t* qp = qi + (int64_t)slot * 128 + g * 8;
        int32_t ax[8];
        *reinterpret_cast<v4i*>(&ax[0]) = *reinterpret_cast<const v4i*>(qp);
        *reinterpret_cast<v4i*>(&ax[4]) = *reinterpret_cast<const v4i*>(qp + 4);
        float sc_a = asc[(int64_t)slot * 16 + g];
        float sum0 = asum16[(int64_t)slot * 32 + g * 2 + 0];
        float sum1 = asum16[(int64_t)slot * 32 + g * 2 + 1];
        float val;
        if constexpr (!IS_Q6K) {
            int32_t dot = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = sdot4(wv[i], ax[i], dot);
            val = float(dot) * (ds0 * sc_a) - dmn * (sum0 + sum1);
        } else {
            int32_t d0 = 0, d1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = sdot4(wv[i], ax[i], d0);
                d1 = sdot4(wv[i + 4], ax[i + 4], d1);
            }
            val = float(d0) * (ds0 * sc_a) - 32.0f * ds0 * sum0
                + float(d1) * (ds1 * sc_a) - 32.0f * ds1 * sum1;
        }
        // Reduce across 16 lanes (within half-warp, ZERO LDS!)
        #pragma unroll
        for (int sh = 8; sh >= 1; sh >>= 1) val += __shfl_xor(val, sh, 16);
        if (g == 0) {
            out_routes[(int64_t)slot * N + nr] = val * u_weights[uid * 4 + k];
        }
    }
}

// Parallel 1-warp-per-token register softmax + top-8 + dedup for T=1..4!
// block=(T * 32) -> ALL T tokens run top-8 in parallel with ZERO __syncthreads() during softmax/top-8!
__global__ void mt_moe_route_dedup_kernel(
    const float* __restrict__ logits,  // [T, 256]
    int32_t*     __restrict__ u_exp,   // [32]
    int32_t*     __restrict__ u_cnt,   // [32]
    int32_t*     __restrict__ u_toks,  // [32, 4]
    int32_t*     __restrict__ u_slots, // [32, 4]
    float*       __restrict__ u_w,     // [32, 4]
    int32_t*     __restrict__ d_n_unique, // [1]
    int T
) {
    const int wid  = threadIdx.x >> 5; // 0..T-1
    const int lane = threadIdx.x & 31;
    __shared__ int32_t s_top_e[4][8];
    __shared__ float   s_top_w[4][8];

    if (wid < T) {
        const float* row = logits + (int64_t)wid * 256;
        float v[8];
        float mx = -1e30f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = row[i * 32 + lane];
            mx = fmaxf(mx, v[i]);
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 32));

        float sm = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[i] = __expf(v[i] - mx);
            sm += v[i];
        }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
        float inv_sm = 1.0f / sm;
        #pragma unroll
        for (int i = 0; i < 8; ++i) v[i] *= inv_sm;

        float ws = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < 8; ++k) {
            float bv = -2.0f;
            int bi = 256;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int idx = i * 32 + lane;
                if (v[i] > bv || (v[i] == bv && idx < bi)) { bv = v[i]; bi = idx; }
            }
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                float ov = __shfl_xor(bv, s, 32);
                int oi   = __shfl_xor(bi, s, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_top_e[wid][k] = bi; s_top_w[wid][k] = bv; }
            ws += bv;
            if ((bi & 31) == lane) {
                int wi = bi >> 5;
                #pragma unroll
                for (int i = 0; i < 8; ++i) if (i == wi) v[i] = -2.0f;
            }
        }
        if (lane < 8) s_top_w[wid][lane] /= ws;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __shared__ int32_t s_u_exp[32];
        __shared__ int32_t s_u_cnt[32];
        int nu = 0;
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < 8; ++k) {
                int e = s_top_e[t][k];
                float w = s_top_w[t][k];
                int slot = t * 8 + k;
                int found = -1;
                for (int u = 0; u < nu; ++u) {
                    if (s_u_exp[u] == e) { found = u; break; }
                }
                if (found < 0) {
                    found = nu++;
                    s_u_exp[found] = e;
                    s_u_cnt[found] = 0;
                }
                int c = s_u_cnt[found]++;
                u_toks[found * 4 + c]  = t;
                u_slots[found * 4 + c] = slot;
                u_w[found * 4 + c]     = w;
            }
        }
        d_n_unique[0] = nu;
        for (int u = 0; u < nu; ++u) {
            u_exp[u] = s_u_exp[u];
            u_cnt[u] = s_u_cnt[u];
        }
    }
}

// ---------------------------------------------------------------------------
// 5b. Fused Multi-Token (T=1..4) HC, GDN (Zero-Copy Rollback!), QSA, MoE & Argmax
// ---------------------------------------------------------------------------

static __device__ __forceinline__ float dot8_bf16_hw(v4i a, v4i b, float acc) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t ua = uint32_t(a[i]), ub = uint32_t(b[i]);
        asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(ua), "v"(ub));
    }
    return acc;
}

__global__ __launch_bounds__(128, 4)
void mt_hc_inject_norm_kernel(
    float*       __restrict__ streams,
    const float* __restrict__ delta,
    const float* __restrict__ inj,
    const float* __restrict__ w,
    uint16_t*    __restrict__ norm_bf,
    int T, int add_one
) {
    const int s     = blockIdx.x;
    const int tid_t = blockIdx.y;
    const int tx    = threadIdx.x;
    const int wid   = tx >> 5;
    const int lane  = tx & 31;

    float* sp = streams + ((int64_t)tid_t * 4 + s) * 2048;
    const float* wp = w + (int64_t)s * 2048;
    uint16_t* np = norm_bf + ((int64_t)tid_t * 4 + s) * 2048;

    v4f xv[4];
    float ss = 0.0f;
    if (delta != nullptr) {
        float g = inj[(int64_t)tid_t * 4 + s];
        const float* dp = delta + (int64_t)tid_t * 2048;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int off = (i * 128 + tx) * 4;
            v4f a = *reinterpret_cast<const v4f*>(sp + off);
            v4f d = *reinterpret_cast<const v4f*>(dp + off);
            v4f x = {a[0] + d[0]*g, a[1] + d[1]*g, a[2] + d[2]*g, a[3] + d[3]*g};
            *reinterpret_cast<v4f*>(sp + off) = x;
            xv[i] = x;
            ss += x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int off = (i * 128 + tx) * 4;
            v4f x = *reinterpret_cast<const v4f*>(sp + off);
            xv[i] = x;
            ss += x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
        }
    }

    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float s_sum[4];
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 4) ? s_sum[lane] : 0.0f;
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (lane == 0) s_sum[0] = rsqrtf(v * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();
    float inv = s_sum[0];
    float bias = add_one ? 1.0f : 0.0f;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int off = (i * 128 + tx) * 4;
        v4f wv = *reinterpret_cast<const v4f*>(wp + off);
        uint64_t packed = uint64_t(f32_to_bf16_bits(xv[i][0] * inv * (wv[0] + bias)))
                        | (uint64_t(f32_to_bf16_bits(xv[i][1] * inv * (wv[1] + bias))) << 16)
                        | (uint64_t(f32_to_bf16_bits(xv[i][2] * inv * (wv[2] + bias))) << 32)
                        | (uint64_t(f32_to_bf16_bits(xv[i][3] * inv * (wv[3] + bias))) << 48);
        *reinterpret_cast<uint64_t*>(np + off) = packed;
    }
}

// Ultra-fast 16-warp coalesced HC down+gate with native RDNA3.5 v_dot2_f32_bf16!
template <int T_MAX>
__global__ __launch_bounds__(512, 2)
void mt_hc_down_gate_bf16_kernel(
    const uint16_t* __restrict__ norm_bf,
    const uint16_t* __restrict__ down_w,
    uint16_t*       __restrict__ down_act,
    float*          __restrict__ inj_out,
    int T, int N
) {
    const int nr   = blockIdx.x;
    const int tid  = threadIdx.x; // 0..511 -> 16 BF16/thread (2 coalesced v4i loads = 8192!)
    const int wid  = tid >> 5;    // 0..15
    const int lane = tid & 31;

    const v4i* w_row = reinterpret_cast<const v4i*>(down_w + (int64_t)nr * 8192);
    v4i w0 = w_row[tid];
    v4i w1 = w_row[tid + 512];

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const v4i* x_row = reinterpret_cast<const v4i*>(norm_bf + (int64_t)t * 8192);
            float a = dot8_bf16_hw(w0, x_row[tid], 0.0f);
            acc[t]  = dot8_bf16_hw(w1, x_row[tid + 512], a);
        } else {
            acc[t] = 0.0f;
        }
    }

    __shared__ float s_red[T_MAX][16];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = acc[t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
            if (lane == 0) s_red[t][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < 16) {
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float sum = s_red[t][lane];
                #pragma unroll
                for (int sh = 8; sh >= 1; sh >>= 1) sum += __shfl_xor(sum, sh, 16);
                if (lane == 0) {
                    float v = sum * 0.25f;
                    if (nr < 256) {
                        down_act[(int64_t)t * 256 + nr] = f32_to_bf16_bits(v / (1.0f + __expf(-v)));
                    } else if (inj_out != nullptr) {
                        inj_out[(int64_t)t * 4 + (nr - 256)] = (1.0f / (1.0f + __expf(-v))) * 2.0f;
                    }
                }
            }
        }
    }
}

// Ultra-fast 1-warp-per-(col,stream) HC up+collapse with native RDNA3.5 v_dot2_f32_bf16!
// grid=(1024), block=(256 = 8 warps = 2 cols x 4 streams) -> 8192 waves, ~22 VGPRs, max occupancy!
template <int T_MAX>
__global__ __launch_bounds__(256, 4)
void mt_hc_up_collapse_bf16_kernel(
    const uint16_t* __restrict__ down_act,
    const uint16_t* __restrict__ up_w,
    const uint16_t* __restrict__ norm_bf,
    float*          __restrict__ mixed_out,
    int T
) {
    const int wid   = threadIdx.x >> 5; // 0..7
    const int lane  = threadIdx.x & 31; // 0..31 -> 8 BF16/lane = 256!
    const int c_loc = wid >> 2;         // 0..1
    const int s     = wid & 3;          // 0..3
    const int col   = blockIdx.x * 2 + c_loc;

    v4i wv = *reinterpret_cast<const v4i*>(up_w + ((int64_t)s * 2048 + col) * 256 + lane * 8);

    __shared__ float s_mix[2][T_MAX][4];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            v4i xv = *reinterpret_cast<const v4i*>(down_act + (int64_t)t * 256 + lane * 8);
            float u = dot8_bf16_hw(wv, xv, 0.0f);
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) u += __shfl_xor(u, sh, 32);
            if (lane == 0) {
                float nv = bf16_to_f32(norm_bf[((int64_t)t * 4 + s) * 2048 + col]);
                s_mix[c_loc][t][s] = nv * (1.0f / (1.0f + __expf(-u)));
            }
        }
    }
    __syncthreads();
    if (s == 0 && lane < T) {
        float sum = s_mix[c_loc][lane][0] + s_mix[c_loc][lane][1]
                  + s_mix[c_loc][lane][2] + s_mix[c_loc][lane][3];
        mixed_out[(int64_t)lane * 2048 + col] = sum * 0.25f;
    }
}

// Fused GDN deferred-commit conv1d + SiLU + Q/K L2 norm for T=1..4!
// grid=(64 heads), block=(128 dims). Zero-copy rollback via conv_prev_qkvz[4, 8192]!
__global__ __launch_bounds__(128, 4)
void mt_gdn_conv_qk_commit_verify_kernel(
    const float*   __restrict__ qkvz,       // [T, 12288]
    float*         __restrict__ conv_state, // [1024, 3, 8]
    float*         __restrict__ conv_hist,  // [4, 8192] (previous round's qkvz[:, :8192])
    const int32_t* __restrict__ d_prev_n,   // [1] (0..4 steps to commit from prev round)
    const float*   __restrict__ cw,         // [8192, 4]
    float*         __restrict__ q_out,      // [T, 16, 128]
    float*         __restrict__ k_out,      // [T, 16, 128]
    float*         __restrict__ v_out,      // [T, 32, 128]
    int T, int commit_now
) {
    const int head = blockIdx.x;
    const int d    = threadIdx.x;
    const int ch   = head * 128 + d;
    const int cs_grp = (ch >> 3) * 24 + (ch & 7);

    float c0 = conv_state[cs_grp + 0];
    float c1 = conv_state[cs_grp + 8];
    float c2 = conv_state[cs_grp + 16];

    // Phase A: Deferred exact commit of previous round's accepted tokens into conv_state!
    int n_prev = (d_prev_n != nullptr) ? d_prev_n[0] : 0;
    if (n_prev > 0) {
        for (int t = 0; t < n_prev; ++t) {
            float xn = conv_hist[(int64_t)t * 8192 + ch];
            c0 = c1; c1 = c2; c2 = xn;
        }
        conv_state[cs_grp + 0]  = c0;
        conv_state[cs_grp + 8]  = c1;
        conv_state[cs_grp + 16] = c2;
    }

    // Phase B: Run T verify tokens & save current qkvz[:, :8192] into conv_hist!
    v4f wv = *reinterpret_cast<const v4f*>(cw + (int64_t)ch * 4);
    const int wid  = d >> 5;
    const int lane = d & 31;
    __shared__ float s_red[4];

    for (int t = 0; t < T; ++t) {
        float x3 = qkvz[(int64_t)t * 12288 + ch];
        if (!commit_now && conv_hist != nullptr) {
            conv_hist[(int64_t)t * 8192 + ch] = x3;
        }
        float y = c0 * wv[0] + c1 * wv[1] + c2 * wv[2] + x3 * wv[3];
        y = y / (1.0f + __expf(-y));
        c0 = c1; c1 = c2; c2 = x3;

        if (head < 32) {
            float ss = y * y;
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
            if (lane == 0) s_red[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 4) ? s_red[lane] : 0.0f;
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 1, 32);
                if (lane == 0) {
                    float inv = rsqrtf(s + 1e-6f);
                    if (head < 16) inv *= 0.08838834764831845f;
                    s_red[0] = inv;
                }
            }
            __syncthreads();
            float yn = y * s_red[0];
            if (head < 16) q_out[((int64_t)t * 16 + head) * 128 + d] = yn;
            else           k_out[((int64_t)t * 16 + (head - 16)) * 128 + d] = yn;
        } else {
            v_out[((int64_t)t * 32 + (head - 32)) * 128 + d] = y;
        }
    }

    if (commit_now) {
        conv_state[cs_grp + 0]  = c0;
        conv_state[cs_grp + 8]  = c1;
        conv_state[cs_grp + 16] = c2;
    }
}

// Fused in_proj_a/b [32, 2048] BF16 + beta + g for T=1..4 in 1 single kernel!
// grid=(32 heads), block=(256 threads -> 8 elems/thread = 2048)
template <int T_MAX>
__global__ __launch_bounds__(256, 4)
void mt_gdn_ab_beta_g_kernel(
    const float*    __restrict__ x,      // [T, 2048]
    const uint16_t* __restrict__ w_b,    // [32, 2048] bf16
    const uint16_t* __restrict__ w_a,    // [32, 2048] bf16
    const float*    __restrict__ A_log,  // [32]
    const float*    __restrict__ dt_bias,// [32]
    float*          __restrict__ beta,   // [T, 32]
    float*          __restrict__ g_out,  // [T, 32]
    int T
) {
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255 -> 8 elems
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    v4i wb_p = *reinterpret_cast<const v4i*>(w_b + (int64_t)h * 2048 + tid * 8);
    v4i wa_p = *reinterpret_cast<const v4i*>(w_a + (int64_t)h * 2048 + tid * 8);
    float wb[8], wa[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wb[i * 2 + 0] = bf16_to_f32(uint16_t(wb_p[i]));
        wb[i * 2 + 1] = bf16_to_f32(uint16_t(uint32_t(wb_p[i]) >> 16));
        wa[i * 2 + 0] = bf16_to_f32(uint16_t(wa_p[i]));
        wa[i * 2 + 1] = bf16_to_f32(uint16_t(uint32_t(wa_p[i]) >> 16));
    }

    float ab[T_MAX], aa[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float* xp = x + (int64_t)t * 2048 + tid * 8;
            v4f x0 = *reinterpret_cast<const v4f*>(xp);
            v4f x1 = *reinterpret_cast<const v4f*>(xp + 4);
            ab[t] = x0[0]*wb[0] + x0[1]*wb[1] + x0[2]*wb[2] + x0[3]*wb[3]
                  + x1[0]*wb[4] + x1[1]*wb[5] + x1[2]*wb[6] + x1[3]*wb[7];
            aa[t] = x0[0]*wa[0] + x0[1]*wa[1] + x0[2]*wa[2] + x0[3]*wa[3]
                  + x1[0]*wa[4] + x1[1]*wa[5] + x1[2]*wa[6] + x1[3]*wa[7];
        }
    }

    __shared__ float sb[T_MAX][8], sa[T_MAX][8];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float vb = ab[t], va = aa[t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
                vb += __shfl_xor(vb, sh, 32);
                va += __shfl_xor(va, sh, 32);
            }
            if (lane == 0) { sb[t][wid] = vb; sa[t][wid] = va; }
        }
    }
    __syncthreads();
    if (wid == 0 && lane < T) {
        float b_raw = sb[lane][0]+sb[lane][1]+sb[lane][2]+sb[lane][3]+sb[lane][4]+sb[lane][5]+sb[lane][6]+sb[lane][7];
        float a_raw = sa[lane][0]+sa[lane][1]+sa[lane][2]+sa[lane][3]+sa[lane][4]+sa[lane][5]+sa[lane][6]+sa[lane][7];
        beta[lane * 32 + h] = 1.0f / (1.0f + __expf(-b_raw));
        float xv = a_raw + dt_bias[h];
        float sp = (xv > 20.0f) ? xv : __logf(1.0f + __expf(xv));
        g_out[lane * 32 + h] = -__expf(A_log[h]) * sp;
    }
}

// Zero-copy deferred-commit + T-step verify GDN recurrent kernel (37 VGPRs, 0 B spill!)
__global__ __launch_bounds__(128, 4)
void mt_gdn_commit_verify_kernel(
    float*         __restrict__ rec_state,
    const float*   __restrict__ k_prev,
    const float*   __restrict__ v_prev,
    const float*   __restrict__ beta_prev,
    const float*   __restrict__ g_prev,
    const int32_t* __restrict__ d_prev_n,
    const float*   __restrict__ q_cur,
    const float*   __restrict__ k_cur,
    const float*   __restrict__ v_cur,
    const float*   __restrict__ beta_cur,
    const float*   __restrict__ g_cur,
    float*         __restrict__ core_out,
    int T, int commit_now
) {
    const int h    = blockIdx.x;
    const int vb   = blockIdx.y;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kh   = h & 15;

    const int v0 = vb * 8 + wid * 2;
    const int v1 = v0 + 1;
    const int k0 = lane * 4;

    float* sp0 = rec_state + ((int64_t)h * 128 + v0) * 128 + k0;
    float* sp1 = rec_state + ((int64_t)h * 128 + v1) * 128 + k0;
    v4f s0 = *reinterpret_cast<const v4f*>(sp0);
    v4f s1 = *reinterpret_cast<const v4f*>(sp1);

    auto apply_step = [&](const float* kp, const float* vp, float b, float d_exp, bool want_out, const float* qp, float& o0, float& o1) {
        s0[0] *= d_exp; s0[1] *= d_exp; s0[2] *= d_exp; s0[3] *= d_exp;
        s1[0] *= d_exp; s1[1] *= d_exp; s1[2] *= d_exp; s1[3] *= d_exp;
        v4f kv = *reinterpret_cast<const v4f*>(kp + k0);
        float r0 = s0[0]*kv[0] + s0[1]*kv[1] + s0[2]*kv[2] + s0[3]*kv[3];
        float r1 = s1[0]*kv[0] + s1[1]*kv[1] + s1[2]*kv[2] + s1[3]*kv[3];
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            r0 += __shfl_xor(r0, sh, 32);
            r1 += __shfl_xor(r1, sh, 32);
        }
        float dv0 = (vp[v0] - r0) * b;
        float dv1 = (vp[v1] - r1) * b;
        s0[0] += dv0 * kv[0]; s0[1] += dv0 * kv[1]; s0[2] += dv0 * kv[2]; s0[3] += dv0 * kv[3];
        s1[0] += dv1 * kv[0]; s1[1] += dv1 * kv[1]; s1[2] += dv1 * kv[2]; s1[3] += dv1 * kv[3];
        if (want_out) {
            v4f qv = *reinterpret_cast<const v4f*>(qp + k0);
            float a0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
            float a1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
                a0 += __shfl_xor(a0, sh, 32);
                a1 += __shfl_xor(a1, sh, 32);
            }
            o0 = a0; o1 = a1;
        }
    };

    int n_prev = (d_prev_n != nullptr) ? d_prev_n[0] : 0;
    if (n_prev > 0) {
        for (int t = 0; t < n_prev; ++t) {
            float d0, d1;
            apply_step(
                k_prev + ((int64_t)t * 16 + kh) * 128,
                v_prev + ((int64_t)t * 32 + h) * 128,
                beta_prev[t * 32 + h], __expf(g_prev[t * 32 + h]),
                false, nullptr, d0, d1
            );
        }
        *reinterpret_cast<v4f*>(sp0) = s0;
        *reinterpret_cast<v4f*>(sp1) = s1;
    }

    for (int t = 0; t < T; ++t) {
        float o0 = 0.0f, o1 = 0.0f;
        apply_step(
            k_cur + ((int64_t)t * 16 + kh) * 128,
            v_cur + ((int64_t)t * 32 + h) * 128,
            beta_cur[t * 32 + h], __expf(g_cur[t * 32 + h]),
            true, q_cur + ((int64_t)t * 16 + kh) * 128, o0, o1
        );
        if (lane == 0) {
            float* op = core_out + ((int64_t)t * 32 + h) * 128;
            op[v0] = o0;
            op[v1] = o1;
        }
    }

    if (commit_now) {
        *reinterpret_cast<v4f*>(sp0) = s0;
        *reinterpret_cast<v4f*>(sp1) = s1;
    }
}

__global__ __launch_bounds__(128, 4)
void mt_gdn_out_norm_gate_kernel(
    const float* __restrict__ core,
    const float* __restrict__ qkvz,
    const float* __restrict__ norm_w,
    float*       __restrict__ out_f32,
    int T
) {
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int d   = threadIdx.x;
    const int wid = d >> 5;
    const int lane = d & 31;
    float x = core[((int64_t)t * 32 + h) * 128 + d];
    float ss = x * x;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[4];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sr[lane] : 0.0f;
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (lane == 0) sr[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();
    float z = qkvz[(int64_t)t * 12288 + 8192 + h * 128 + d];
    out_f32[((int64_t)t * 32 + h) * 128 + d] = x * sr[0] * norm_w[d] * (1.0f / (1.0f + __expf(-z)));
}

__global__ __launch_bounds__(256, 4)
void mt_qsa_out_gate_kernel(
    const float* __restrict__ out_attn,
    const float* __restrict__ qg,
    float*       __restrict__ gated_f32,
    int T
) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int d = threadIdx.x;
    float o = out_attn[((int64_t)t * 16 + h) * 256 + d];
    float g = qg[((int64_t)t * 32 + h * 2 + 1) * 256 + d];
    gated_f32[((int64_t)t * 16 + h) * 256 + d] = o * (1.0f / (1.0f + __expf(-g)));
}

// Fused shared expert gate + up + silu Q4_K DP4A for T=1..4 (1-Wave Dual-Nibble, 4 rows/CTA, ZERO LDS!)
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void mt_shared_gate_up_silu_q4k_kernel(
    const int32_t* __restrict__ qi,
    const float*   __restrict__ asc,
    const float*   __restrict__ asum16,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    float*         __restrict__ out_mid,
    int T, int N, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;

    const int64_t row_bytes = (int64_t)(K >> 8) * 144;
    const int g_total = K >> 5;
    const int blk = lane >> 2, pair = lane & 3, sub_e = pair * 2, j_e = sub_e & 3, j_o = j_e + 1;

    auto load_pair = [&](const uint8_t* wbase, v4i& w0, v4i& w1, float& dsc_e, float& dmn_e, float& dsc_o, float& dmn_o) {
        const uint8_t* bp = wbase + (int64_t)nr * row_bytes + (int64_t)blk * 144;
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
        uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
        uint16_t d_bits = uint16_t(h0 & 0xFFFFu), dm_bits = uint16_t(h0 >> 16);
        float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
        float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));
        uint32_t s0e = (h1 >> (j_e * 8)) & 0xFFu, s1e = (h2 >> (j_e * 8)) & 0xFFu;
        uint32_t s0o = (h1 >> (j_o * 8)) & 0xFFu, s1o = (h2 >> (j_o * 8)) & 0xFFu;
        uint32_t sce, mne, sco, mno;
        if (sub_e < 4) { sce = s0e & 63u; mne = s1e & 63u; sco = s0o & 63u; mno = s1o & 63u; }
        else {
            uint32_t s2e = (h3 >> (j_e * 8)) & 0xFFu, s2o = (h3 >> (j_o * 8)) & 0xFFu;
            sce = (s2e & 0xFu) | ((s0e >> 2) & 0x30u); mne = (s2e >> 4) | ((s1e >> 2) & 0x30u);
            sco = (s2o & 0xFu) | ((s0o >> 2) & 0x30u); mno = (s2o >> 4) | ((s1o >> 2) & 0x30u);
        }
        dsc_e = d * float(sce); dmn_e = dmin * float(mne);
        dsc_o = d * float(sco); dmn_o = dmin * float(mno);
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(bp + 16 + pair * 32);
        w0 = *reinterpret_cast<const v4i*>(wp);
        w1 = *reinterpret_cast<const v4i*>(wp + 4);
    };

    v4i wg0, wg1, wu0, wu1;
    float g_dsce, g_dmne, g_dsco, g_dmno, u_dsce, u_dmne, u_dsco, u_dmno;
    load_pair(wg, wg0, wg1, g_dsce, g_dmne, g_dsco, g_dmno);
    load_pair(wu, wu0, wu1, u_dsce, u_dmne, u_dsco, u_dmno);

    const int g_e = lane * 2, g_o = g_e + 1;
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + (int64_t)t * (K >> 2) + g_e * 8;
            v4i a0 = *reinterpret_cast<const v4i*>(qp);
            v4i a1 = *reinterpret_cast<const v4i*>(qp + 4);
            int32_t dge = 0, due = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dge = sdot4(int32_t(uint32_t(wg0[i]) & 0x0F0F0F0Fu), a0[i], dge);
                dge = sdot4(int32_t(uint32_t(wg1[i]) & 0x0F0F0F0Fu), a1[i], dge);
                due = sdot4(int32_t(uint32_t(wu0[i]) & 0x0F0F0F0Fu), a0[i], due);
                due = sdot4(int32_t(uint32_t(wu1[i]) & 0x0F0F0F0Fu), a1[i], due);
            }
            float sc_e  = asc[(int64_t)t * g_total + g_e];
            float sum_e = asum16[(int64_t)t * (g_total * 2) + g_e * 2]
                        + asum16[(int64_t)t * (g_total * 2) + g_e * 2 + 1];

            v4i b0 = *reinterpret_cast<const v4i*>(qp + 8);
            v4i b1 = *reinterpret_cast<const v4i*>(qp + 12);
            int32_t dgo = 0, duo = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dgo = sdot4(int32_t((uint32_t(wg0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], dgo);
                dgo = sdot4(int32_t((uint32_t(wg1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], dgo);
                duo = sdot4(int32_t((uint32_t(wu0[i]) >> 4) & 0x0F0F0F0Fu), b0[i], duo);
                duo = sdot4(int32_t((uint32_t(wu1[i]) >> 4) & 0x0F0F0F0Fu), b1[i], duo);
            }
            float sc_o  = asc[(int64_t)t * g_total + g_o];
            float sum_o = asum16[(int64_t)t * (g_total * 2) + g_o * 2]
                        + asum16[(int64_t)t * (g_total * 2) + g_o * 2 + 1];

            float vg = (float(dge) * (g_dsce * sc_e) - g_dmne * sum_e)
                     + (float(dgo) * (g_dsco * sc_o) - g_dmno * sum_o);
            float vu = (float(due) * (u_dsce * sc_e) - u_dmne * sum_e)
                     + (float(duo) * (u_dsco * sc_o) - u_dmno * sum_o);
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) { vg += __shfl_xor(vg, sh, 32); vu += __shfl_xor(vu, sh, 32); }
            if (lane == 0) out_mid[(int64_t)t * N + nr] = (vg / (1.0f + __expf(-vg))) * vu;
        }
    }
}

// Multi-CTA Fused MoE 8-route sum + shared_down * sigmoid(x @ sg_w) for T=1..4!
// grid=(8, T), block=(256) -> 8x CU parallelism across 2048 cols!
__global__ __launch_bounds__(256, 4)
void mt_moe_sum8_shared_kernel(
    const float* __restrict__ routes,    // [T*8, 2048]
    const float* __restrict__ sh_down,   // [T, 2048]
    const float* __restrict__ x,         // [T, 2048]
    const float* __restrict__ sg_w,      // [2048]
    float*       __restrict__ out,       // [T, 2048]
    int T
) {
    const int blk = blockIdx.x;  // 0..7 -> 256 cols/CTA!
    const int t   = blockIdx.y;  // 0..T-1
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Compute dot(x[t], sg_w) using coalesced v4f loads (8 KB total -> 100% L1 hit!)
    const v4f* xp = reinterpret_cast<const v4f*>(x + (int64_t)t * 2048);
    const v4f* wp = reinterpret_cast<const v4f*>(sg_w);
    v4f x0 = xp[tid], x1 = xp[tid + 256];
    v4f w0 = wp[tid], w1 = wp[tid + 256];
    float d_sg = x0[0]*w0[0] + x0[1]*w0[1] + x0[2]*w0[2] + x0[3]*w0[3]
               + x1[0]*w1[0] + x1[1]*w1[1] + x1[2]*w1[2] + x1[3]*w1[3];
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) d_sg += __shfl_xor(d_sg, sh, 32);
    __shared__ float s_sg[8];
    if (lane == 0) s_sg[wid] = d_sg;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? s_sg[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) s += __shfl_xor(s, sh, 32);
        if (lane == 0) s_sg[0] = 1.0f / (1.0f + __expf(-s));
    }
    __syncthreads();
    float sg = s_sg[0];

    const int c = blk * 256 + tid;
    const float* rb = routes + (int64_t)(t * 8) * 2048 + c;
    float acc = rb[0 * 2048] + rb[1 * 2048] + rb[2 * 2048] + rb[3 * 2048]
              + rb[4 * 2048] + rb[5 * 2048] + rb[6 * 2048] + rb[7 * 2048];
    out[(int64_t)t * 2048 + c] = acc + sh_down[(int64_t)t * 2048 + c] * sg;
}

// Fast 8-warp 100%-coalesced FP32 router GEMV [256, 2048] for T=1..4 (grid=(256,), block=(256,), ZERO loop!)
template <int T_MAX>
__global__ __launch_bounds__(256, 4)
void mt_router_gemv_f32_kernel(
    const float* __restrict__ x,      // [T, 2048]
    const float* __restrict__ w,      // [256, 2048]
    float*       __restrict__ logits, // [T, 256]
    int T
) {
    const int nr   = blockIdx.x;
    const int tid  = threadIdx.x; // 0..255 -> 2 coalesced v4f loads = 8 floats/thread = 2048!
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const v4f* w_row = reinterpret_cast<const v4f*>(w + (int64_t)nr * 2048);
    v4f w0 = w_row[tid];
    v4f w1 = w_row[tid + 256];

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const v4f* x_row = reinterpret_cast<const v4f*>(x + (int64_t)t * 2048);
            v4f x0 = x_row[tid];
            v4f x1 = x_row[tid + 256];
            acc[t] = x0[0]*w0[0] + x0[1]*w0[1] + x0[2]*w0[2] + x0[3]*w0[3]
                   + x1[0]*w1[0] + x1[1]*w1[1] + x1[2]*w1[2] + x1[3]*w1[3];
        } else {
            acc[t] = 0.0f;
        }
    }
    __shared__ float sr[T_MAX][8];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = acc[t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
            if (lane == 0) sr[t][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < 8) {
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                float s = sr[t][lane];
                s += __shfl_xor(s, 4, 8);
                s += __shfl_xor(s, 2, 8);
                s += __shfl_xor(s, 1, 8);
                if (lane == 0) logits[(int64_t)t * 256 + nr] = s;
            }
        }
    }
}

// Fast 1-step MTP enorm + hnorm + concat -> [4, 4096] (grid=(4 streams), block=(128))
__global__ __launch_bounds__(128, 4)
void mt_mtp_enorm_hnorm_concat_kernel(
    const float* __restrict__ e_raw,    // [2048]
    const float* __restrict__ h_prev,   // [4, 2048]
    const float* __restrict__ enorm_w,  // [2048]
    const float* __restrict__ hnorm_w,  // [4, 2048]
    float*       __restrict__ cat_out   // [4, 4096]
) {
    const int s   = blockIdx.x;
    const int tx  = threadIdx.x;
    const int wid = tx >> 5, lane = tx & 31;
    const float* hp = h_prev + (int64_t)s * 2048;
    const float* hw = hnorm_w + (int64_t)s * 2048;

    v4f ev[4], hv[4];
    float se = 0.0f, sh = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int off = (i * 128 + tx) * 4;
        ev[i] = *reinterpret_cast<const v4f*>(e_raw + off);
        hv[i] = *reinterpret_cast<const v4f*>(hp + off);
        se += ev[i][0]*ev[i][0] + ev[i][1]*ev[i][1] + ev[i][2]*ev[i][2] + ev[i][3]*ev[i][3];
        sh += hv[i][0]*hv[i][0] + hv[i][1]*hv[i][1] + hv[i][2]*hv[i][2] + hv[i][3]*hv[i][3];
    }
    #pragma unroll
    for (int k = 16; k >= 1; k >>= 1) {
        se += __shfl_xor(se, k, 32);
        sh += __shfl_xor(sh, k, 32);
    }
    __shared__ float s_e[4], s_h[4];
    if (lane == 0) { s_e[wid] = se; s_h[wid] = sh; }
    __syncthreads();
    if (wid == 0) {
        float ve = (lane < 4) ? s_e[lane] : 0.0f;
        float vh = (lane < 4) ? s_h[lane] : 0.0f;
        ve += __shfl_xor(ve, 2, 32); ve += __shfl_xor(ve, 1, 32);
        vh += __shfl_xor(vh, 2, 32); vh += __shfl_xor(vh, 1, 32);
        if (lane == 0) {
            s_e[0] = rsqrtf(ve * (1.0f / 2048.0f) + 1e-6f);
            s_h[0] = rsqrtf(vh * (1.0f / 2048.0f) + 1e-6f);
        }
    }
    __syncthreads();
    float ie = s_e[0], ih = s_h[0];
    float* cp = cat_out + (int64_t)s * 4096;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int off = (i * 128 + tx) * 4;
        v4f ew = *reinterpret_cast<const v4f*>(enorm_w + off);
        v4f h_w = *reinterpret_cast<const v4f*>(hw + off);
        v4f eo = {ev[i][0]*ie*ew[0], ev[i][1]*ie*ew[1], ev[i][2]*ie*ew[2], ev[i][3]*ie*ew[3]};
        v4f ho = {hv[i][0]*ih*h_w[0], hv[i][1]*ih*h_w[1], hv[i][2]*ih*h_w[2], hv[i][3]*ih*h_w[3]};
        *reinterpret_cast<v4f*>(cp + off)        = eo;
        *reinterpret_cast<v4f*>(cp + 2048 + off) = ho;
    }
}

// Fast GPU 2-stage argmax for T=1..4 over V=248320 (HIP-Graph safe!)
__global__ void mt_argmax_stage1_kernel(
    const float* __restrict__ logits, // [T, V]
    float*       __restrict__ p_val,  // [T, 256]
    int32_t*     __restrict__ p_idx,  // [T, 256]
    int V
) {
    const int blk = blockIdx.x; // 0..255
    const int t   = blockIdx.y; // 0..T-1
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    const float* row = logits + (int64_t)t * V;

    float bv = -1e30f;
    int bi = 0;
    for (int i = blk * 256 + tid; i < V; i += 256 * 256) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor(bv, s, 32);
        int oi = __shfl_xor(bi, s, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? sv[lane] : -1e30f;
        int wi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) {
            float ov = __shfl_xor(wv, s, 32);
            int oi = __shfl_xor(wi, s, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { p_val[t * 256 + blk] = wv; p_idx[t * 256 + blk] = wi; }
    }
}

__global__ void mt_argmax_stage2_kernel(
    const float*   __restrict__ p_val,
    const int32_t* __restrict__ p_idx,
    int32_t*       __restrict__ out_tok
) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int wid = tid >> 5, lane = tid & 31;
    float bv = p_val[t * 256 + tid];
    int bi = p_idx[t * 256 + tid];
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor(bv, s, 32);
        int oi = __shfl_xor(bi, s, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? sv[lane] : -1e30f;
        int wi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) {
            float ov = __shfl_xor(wv, s, 32);
            int oi = __shfl_xor(wi, s, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) out_tok[t] = wi;
    }
}

// ---------------------------------------------------------------------------
// 5c. Device-pos0 HIP-Graph-Safe Embed, QSA Norm+RoPE, KV Write, & Causal Attention
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(128, 4)
void mt_q4k_embed_kernel(
    const int32_t* __restrict__ tok_ids, // [T]
    const uint8_t* __restrict__ w,       // [V, 8*144]
    float*         __restrict__ out_4s,  // [T, 4, 2048] (or [T, 2048] if replicate_4==0)
    int T, int replicate_4
) {
    const int t   = blockIdx.x;
    const int blk = blockIdx.y; // 0..7 (8 blocks of 256 = 2048)
    const int tid = threadIdx.x; // 0..127 (each thread decodes 2 elems: lo4 & hi4!)
    if (t >= T) return;
    int64_t tok = int64_t(tok_ids[t]);
    const uint8_t* bp = w + tok * (8 * 144) + blk * 144;
    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
    uint32_t h0 = hp[0], h1 = hp[1], h2 = hp[2], h3 = hp[3];
    uint16_t d_bits = uint16_t(h0 & 0xFFFFu), dm_bits = uint16_t(h0 >> 16);
    float d = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));

    int pair = tid >> 5;  // 0..3
    int b    = tid & 31;  // 0..31
    int sub_e = pair * 2, sub_o = pair * 2 + 1;
    auto get_sm = [&](int sub, float& dsc, float& dmn) {
        int j = sub & 3;
        uint32_t s0 = (h1 >> (j * 8)) & 0xFFu, s1 = (h2 >> (j * 8)) & 0xFFu;
        uint32_t sc_q, mn_q;
        if (sub < 4) { sc_q = s0 & 63u; mn_q = s1 & 63u; }
        else { uint32_t s2 = (h3 >> (j * 8)) & 0xFFu; sc_q = (s2 & 0xFu) | ((s0 >> 2) & 0x30u); mn_q = (s2 >> 4) | ((s1 >> 2) & 0x30u); }
        dsc = d * float(sc_q); dmn = dmin * float(mn_q);
    };
    float dsc_e, dmn_e, dsc_o, dmn_o;
    get_sm(sub_e, dsc_e, dmn_e);
    get_sm(sub_o, dsc_o, dmn_o);

    uint8_t qb = bp[16 + pair * 32 + b];
    float lo = bf16_to_f32(f32_to_bf16_bits(float(qb & 15u) * dsc_e - dmn_e));
    float hi = bf16_to_f32(f32_to_bf16_bits(float((qb >> 4) & 15u) * dsc_o - dmn_o));
    int c_lo = blk * 256 + pair * 64 + b;
    int c_hi = c_lo + 32;
    if (replicate_4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            out_4s[((int64_t)t * 4 + s) * 2048 + c_lo] = lo;
            out_4s[((int64_t)t * 4 + s) * 2048 + c_hi] = hi;
        }
    } else {
        out_4s[(int64_t)t * 2048 + c_lo] = lo;
        out_4s[(int64_t)t * 2048 + c_hi] = hi;
    }
}

__global__ __launch_bounds__(256, 4)
void mt_qsa_norm_rope_dpos_kernel(
    const float*   __restrict__ x,
    const float*   __restrict__ w,
    const float*   __restrict__ inv_freq,
    __half*        __restrict__ out_f16,
    const int32_t* __restrict__ d_pos0,
    int T, int NH, int STRIDE_H
) {
    const int h   = blockIdx.x;
    const int t   = blockIdx.y;
    const int d   = threadIdx.x; // 0..255
    const int wid = d >> 5, lane = d & 31;
    const int pos = d_pos0[0] + t;

    const float* xp = x + (int64_t)t * (NH * STRIDE_H) + (int64_t)h * STRIDE_H;
    float xv = xp[d];
    float ss = xv * xv;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[8];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? sr[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) s += __shfl_xor(s, sh, 32);
        if (lane == 0) sr[0] = rsqrtf(s * (1.0f / 256.0f) + 1e-6f);
    }
    __syncthreads();
    float inv = sr[0];
    float y = xv * inv * w[d];

    __half* op = out_f16 + ((int64_t)t * NH + h) * 256;
    if (d < 32) {
        float y2 = xp[d + 32] * inv * w[d + 32];
        float ang = float(pos) * inv_freq[d];
        float cs = __cosf(ang), sn = __sinf(ang);
        op[d]      = __float2half(y * cs - y2 * sn);
        op[d + 32] = __float2half(y2 * cs + y * sn);
    } else if (d >= 64) {
        op[d] = __float2half(y);
    }
}

__global__ __launch_bounds__(256, 4)
void mt_qsa_write_paged_kv_dpos_kernel(
    const __half*   __restrict__ k_f16,
    const float*    __restrict__ v_f32,
    const uint16_t* __restrict__ raw_k_bf16,
    __half*         __restrict__ kv_caches,
    uint16_t*       __restrict__ idx_caches,
    const int32_t*  __restrict__ bt_paged,
    const int32_t*  __restrict__ bt_index,
    const int32_t*  __restrict__ d_pos0,
    int T, int lid
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int gpos = d_pos0[0] + t;
    const int lblk = gpos >> 8;
    const int boff = gpos & 255;
    const int pblk = bt_paged[lblk];
    const int iblk = bt_index[lblk];

    const int64_t kv_base = (((int64_t)pblk * 10 + lid) * 2 * 256) * 512;
    const int64_t k_dst = kv_base + (int64_t)boff * 512;
    const int64_t v_dst = kv_base + ((int64_t)256 + boff) * 512;
    const __half* k_src = k_f16 + (int64_t)t * 512;
    const float*  v_src = v_f32 + (int64_t)t * 512;
    kv_caches[k_dst + tid]       = k_src[tid];
    kv_caches[k_dst + tid + 256] = k_src[tid + 256];
    kv_caches[v_dst + tid]       = __float2half(v_src[tid]);
    kv_caches[v_dst + tid + 256] = __float2half(v_src[tid + 256]);
    if (tid < 128 && raw_k_bf16 != nullptr) {
        const int64_t idx_dst = (((int64_t)iblk * 10 + lid) * 2 * 256 + boff) * 128;
        idx_caches[idx_dst + tid] = raw_k_bf16[(int64_t)t * 128 + tid];
    }
}

__global__ __launch_bounds__(256, 4)
void mt_qsa_write_dense_kv_dpos_kernel(
    const __half*  __restrict__ k_f16,
    const float*   __restrict__ v_f32,
    __half*        __restrict__ k_cache,
    __half*        __restrict__ v_cache,
    const int32_t* __restrict__ d_pos0,
    int T
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int gpos = d_pos0[0] + t;
    const __half* ks = k_f16 + (int64_t)t * 512;
    const float*  vs = v_f32 + (int64_t)t * 512;
    __half* kd = k_cache + (int64_t)gpos * 512;
    __half* vd = v_cache + (int64_t)gpos * 512;
    kd[tid]       = ks[tid];
    kd[tid + 256] = ks[tid + 256];
    vd[tid]       = __float2half(vs[tid]);
    vd[tid + 256] = __float2half(vs[tid + 256]);
}

// Ultra-fast 1-Wave Vectorized causal attention (paged OR dense) for T=1..4 with device d_pos0!
// grid=(16 Q-heads, T), block=(32 threads = 1 wave! 8 dims/lane = 16-byte v4i FP16 loads! ZERO LDS, ZERO __syncthreads()!)
template <bool IS_PAGED>
__global__ __launch_bounds__(32, 8)
void mt_qsa_attn_dpos_kernel(
    const __half*  __restrict__ q_f16,       // [T, 16, 256]
    const __half*  __restrict__ k_or_kv,     // paged: [blocks, 10, 2, 256, 2, 256] | dense: [max_len, 2, 256]
    const __half*  __restrict__ v_dense,     // dense only: [max_len, 2, 256]
    const int32_t* __restrict__ bt_paged,    // paged only
    float*         __restrict__ out_f32,     // [T, 16, 256]
    const int32_t* __restrict__ d_pos0,
    int lid
) {
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x; // 0..31 -> 8 contiguous dims = 256 head_dim!
    const int d0   = lane * 8;
    const int hkv  = hq >> 3;
    const int kv_len = d_pos0[0] + t + 1;
    const float scale = 0.0625f; // 256^-0.5

    auto unpack8_f16 = [](v4i v, float (&out)[8], float s) {
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h2[i]);
            out[i * 2 + 0] = f.x * s;
            out[i * 2 + 1] = f.y * s;
        }
    };

    v4i q_raw = *reinterpret_cast<const v4i*>(q_f16 + ((int64_t)t * 16 + hq) * 256 + d0);
    float qv[8];
    unpack8_f16(q_raw, qv, scale);

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll 1
    for (int p = 0; p < kv_len; ++p) {
        v4i k_raw, v_raw;
        if constexpr (IS_PAGED) {
            int pblk = bt_paged[p >> 8];
            int boff = p & 255;
            int64_t base = ((int64_t)pblk * 10 + lid) * 262144 + (int64_t)boff * 512 + hkv * 256 + d0;
            k_raw = *reinterpret_cast<const v4i*>(k_or_kv + base);
            v_raw = *reinterpret_cast<const v4i*>(k_or_kv + base + 131072);
        } else {
            int64_t base = (int64_t)p * 512 + hkv * 256 + d0;
            k_raw = *reinterpret_cast<const v4i*>(k_or_kv + base);
            v_raw = *reinterpret_cast<const v4i*>(v_dense + base);
        }
        const __half2* kh2 = reinterpret_cast<const __half2*>(&k_raw);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __half22float2(kh2[i]);
            dot += qv[i * 2 + 0] * kf.x + qv[i * 2 + 1] * kf.y;
        }
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) dot += __shfl_xor(dot, sh, 32);

        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float prob  = __expf(dot - m_new);
        l_i = l_i * alpha + prob;
        m_i = m_new;

        const __half2* vh2 = reinterpret_cast<const __half2*>(&v_raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 vf = __half22float2(vh2[i]);
            acc[i * 2 + 0] = acc[i * 2 + 0] * alpha + prob * vf.x;
            acc[i * 2 + 1] = acc[i * 2 + 1] * alpha + prob * vf.y;
        }
    }

    float inv_l = 1.0f / fmaxf(l_i, 1e-20f);
    float* op = out_f32 + ((int64_t)t * 16 + hq) * 256 + d0;
    v4f o0 = {acc[0]*inv_l, acc[1]*inv_l, acc[2]*inv_l, acc[3]*inv_l};
    v4f o1 = {acc[4]*inv_l, acc[5]*inv_l, acc[6]*inv_l, acc[7]*inv_l};
    *reinterpret_cast<v4f*>(op)     = o0;
    *reinterpret_cast<v4f*>(op + 4) = o1;
}

// Tiny BF16 GEMV [128, 2048] for indexer_k_proj (T=1..4, grid=(128,), block=(256,))
template <int T_MAX>
__global__ __launch_bounds__(256, 4)
void mt_idx_k_proj_bf16_kernel(
    const float*    __restrict__ x,      // [T, 2048]
    const uint16_t* __restrict__ w_bf16, // [128, 2048]
    uint16_t*       __restrict__ out_bf, // [T, 128]
    int T
) {
    const int nr = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    v4i wp = *reinterpret_cast<const v4i*>(w_bf16 + (int64_t)nr * 2048 + tid * 8);
    float wv[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wv[i * 2 + 0] = bf16_to_f32(uint16_t(wp[i]));
        wv[i * 2 + 1] = bf16_to_f32(uint16_t(uint32_t(wp[i]) >> 16));
    }
    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float* xp = x + (int64_t)t * 2048 + tid * 8;
            v4f x0 = *reinterpret_cast<const v4f*>(xp), x1 = *reinterpret_cast<const v4f*>(xp + 4);
            acc[t] = x0[0]*wv[0]+x0[1]*wv[1]+x0[2]*wv[2]+x0[3]*wv[3]
                   + x1[0]*wv[4]+x1[1]*wv[5]+x1[2]*wv[6]+x1[3]*wv[7];
        }
    }
    __shared__ float sr[T_MAX][8];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = acc[t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
            if (lane == 0) sr[t][wid] = v;
        }
    }
    __syncthreads();
    if (wid == 0 && lane < T) {
        float sum = sr[lane][0]+sr[lane][1]+sr[lane][2]+sr[lane][3]
                  + sr[lane][4]+sr[lane][5]+sr[lane][6]+sr[lane][7];
        out_bf[(int64_t)lane * 128 + nr] = f32_to_bf16_bits(sum);
    }
}

// Fused deferred-commit PLE conv + add (for T=1..4, zero-copy rollback of 9-step history!)
__global__ __launch_bounds__(256, 4)
void mt_ple_conv_commit_verify_kernel(
    float*         __restrict__ streams,    // [T, 8192]
    const float*   __restrict__ raw,        // [T, 8192]
    const float*   __restrict__ normed,     // [T, 8192]
    float*         __restrict__ hist,       // [9, 8192]
    float*         __restrict__ hist_prev,  // [4, 8192]
    const int32_t* __restrict__ d_prev_n,   // [1]
    const float*   __restrict__ cw,         // [8192, 4]
    int T, int commit_now
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h[13];
    #pragma unroll
    for (int i = 0; i < 9; ++i) h[i] = hist[(int64_t)i * 8192 + ch];

    int n_prev = (d_prev_n != nullptr) ? d_prev_n[0] : 0;
    if (n_prev > 0) {
        for (int t = 0; t < n_prev; ++t) h[9 + t] = hist_prev[(int64_t)t * 8192 + ch];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            h[i] = h[i + n_prev];
            hist[(int64_t)i * 8192 + ch] = h[i];
        }
    }

    v4f wv = *reinterpret_cast<const v4f*>(cw + (int64_t)ch * 4);
    for (int t = 0; t < T; ++t) {
        float x3 = normed[(int64_t)t * 8192 + ch];
        if (!commit_now && hist_prev != nullptr) hist_prev[(int64_t)t * 8192 + ch] = x3;
        h[9 + t] = x3;
        float y = h[t] * wv[0] + h[3 + t] * wv[1] + h[6 + t] * wv[2] + x3 * wv[3];
        y = y / (1.0f + __expf(-y));
        streams[(int64_t)t * 8192 + ch] += raw[(int64_t)t * 8192 + ch] + y;
    }

    if (commit_now) {
        #pragma unroll
        for (int i = 0; i < 9; ++i) hist[(int64_t)i * 8192 + ch] = h[i + T];
    }
}

// Fast streams += delta * inj in-place (for Layer 0->1 PLE boundary & final layer 39)
__global__ __launch_bounds__(256, 4)
void mt_hyper_inject_only_kernel(
    float*       __restrict__ streams, // [T, 4, 2048]
    const float* __restrict__ delta,   // [T, 2048]
    const float* __restrict__ inj,     // [T, 4]
    int T
) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> 8 floats/thread
    float g = inj[(int64_t)t * 4 + s];
    float* sp = streams + ((int64_t)t * 4 + s) * 2048;
    const float* dp = delta + (int64_t)t * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = i * 256 + tid;
        sp[c] += dp[c] * g;
    }
}

// ---------------------------------------------------------------------------
// 6. C Entrypoints
// ---------------------------------------------------------------------------
extern "C" {

void launch_mt_quant_q8_1(const void* x, void* qi, void* sc, void* sum16, int T, int K, void* stream) {
    hipLaunchKernelGGL(mt_quant_q8_1_kernel, dim3(K / 32, T), dim3(32), 0, (hipStream_t)stream,
        (const float*)x, (int32_t*)qi, (float*)sc, (float*)sum16, T, K);
}

void launch_mt_q4k_dp4a(const void* qi, const void* asc, const void* asum16, const void* w, void* out, int T, int N, int K, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (K == 512) {
        dim3 g((N + 15) / 16);
        if (T == 1) {
            hipLaunchKernelGGL((mt_q4k_k512_dp4a_kernel<1>), g, dim3(128), 0, s,
                (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, 1, N);
        } else if (T == 2) {
            hipLaunchKernelGGL((mt_q4k_k512_dp4a_kernel<2>), g, dim3(128), 0, s,
                (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, 2, N);
        } else {
            hipLaunchKernelGGL((mt_q4k_k512_dp4a_kernel<4>), g, dim3(128), 0, s,
                (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, T, N);
        }
        return;
    }
    dim3 g((N + 3) / 4);
    if (T == 1) {
        hipLaunchKernelGGL((mt_q4k_dp4a_kernel<1>), g, dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, 1, N, K);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_q4k_dp4a_kernel<2>), g, dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, 2, N, K);
    } else {
        hipLaunchKernelGGL((mt_q4k_dp4a_kernel<4>), g, dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, T, N, K);
    }
}

void launch_mt_q6k_dp4a(const void* qi, const void* asc, const void* asum16, const void* w, void* out, int T, int N, int K, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    dim3 g((N + 1) / 2);
    if (T == 1) {
        hipLaunchKernelGGL((mt_q6k_dp4a_kernel<1, 2>), g, dim3(64), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, 1, N, K);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_q6k_dp4a_kernel<2, 2>), g, dim3(64), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, 2, N, K);
    } else {
        hipLaunchKernelGGL((mt_q6k_dp4a_kernel<4, 2>), g, dim3(64), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out, T, N, K);
    }
}

void launch_convert_q6k_to_q4_0(const void* w_q6k, void* w_q4_0, int N, int K, void* stream) {
    hipLaunchKernelGGL(convert_q6k_to_q4_0_kernel, dim3(N), dim3(K / 32), 0, (hipStream_t)stream,
        (const uint8_t*)w_q6k, (uint8_t*)w_q4_0, N, K);
}

void launch_q4_0_gemv_1tok(const void* qi, const void* asc, const void* asum16, const void* w_q4_0, void* out, int N, int K, void* stream) {
    hipLaunchKernelGGL(q4_0_gemv_1tok_dp4a_kernel, dim3((N + 3) / 4), dim3(128), 0, (hipStream_t)stream,
        (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w_q4_0, (float*)out, N, K);
}

void launch_convert_q6k_to_q3_0(const void* w_q6k, void* w_q3_0, int N, int K, void* stream) {
    hipLaunchKernelGGL(convert_q6k_to_q3_0_kernel, dim3(N), dim3(K / 32), 0, (hipStream_t)stream,
        (const uint8_t*)w_q6k, (uint8_t*)w_q3_0, N, K);
}

void launch_q3_0_gemv_1tok(const void* qi, const void* asc, const void* asum16, const void* w_q3_0, void* out, int N, int K, void* stream) {
    hipLaunchKernelGGL(q3_0_gemv_1tok_dp4a_kernel, dim3((N + 3) / 4), dim3(128), 0, (hipStream_t)stream,
        (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w_q3_0, (float*)out, N, K);
}

void launch_mt_moe_route_dedup(
    const void* logits, void* u_exp, void* u_cnt, void* u_toks, void* u_slots, void* u_w, void* d_nu, int T, void* stream
) {
    hipLaunchKernelGGL(mt_moe_route_dedup_kernel, dim3(1), dim3(T * 32), 0, (hipStream_t)stream,
        (const float*)logits, (int32_t*)u_exp, (int32_t*)u_cnt, (int32_t*)u_toks,
        (int32_t*)u_slots, (float*)u_w, (int32_t*)d_nu, T);
}

void launch_mt_moe_gate_up_silu(
    const void* qi, const void* asc, const void* asum16, const void* wg, const void* wu, void* out_mid,
    const void* u_exp, const void* u_cnt, const void* u_toks, const void* u_slots, const void* d_nu,
    int max_u, int N, int K, void* stream
) {
    hipLaunchKernelGGL(mt_moe_gate_up_silu_q4k_dp4a_kernel, dim3((N + 3) / 4, max_u), dim3(128), 0, (hipStream_t)stream,
        (const int32_t*)qi, (const float*)asc, (const float*)asum16,
        (const uint8_t*)wg, (const uint8_t*)wu, (float*)out_mid,
        (const int32_t*)u_exp, (const int32_t*)u_cnt, (const int32_t*)u_toks,
        (const int32_t*)u_slots, (const int32_t*)d_nu, N, K);
}

void launch_mt_moe_down(
    const void* qi, const void* asc, const void* asum16, const void* w, void* out_routes,
    const void* u_exp, const void* u_cnt, const void* u_slots, const void* u_w, const void* d_nu,
    int max_u, int N, int is_q6k, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (is_q6k) {
        hipLaunchKernelGGL((mt_moe_down_dp4a_kernel<true>), dim3((N + 3) / 4, max_u), dim3(64), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out_routes,
            (const int32_t*)u_exp, (const int32_t*)u_cnt, (const int32_t*)u_slots, (const float*)u_w, (const int32_t*)d_nu, N);
    } else {
        hipLaunchKernelGGL(mt_moe_down_q4k_dp4a_kernel, dim3((N + 15) / 16, max_u), dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)w, (float*)out_routes,
            (const int32_t*)u_exp, (const int32_t*)u_cnt, (const int32_t*)u_slots, (const float*)u_w, (const int32_t*)d_nu, N);
    }
}

void launch_mt_hc_inject_norm(
    void* streams, const void* delta, const void* inj, const void* w, void* norm_bf,
    int T, int add_one, void* stream
) {
    hipLaunchKernelGGL(mt_hc_inject_norm_kernel, dim3(4, T), dim3(128), 0, (hipStream_t)stream,
        (float*)streams, (const float*)delta, (const float*)inj, (const float*)w, (uint16_t*)norm_bf, T, add_one);
}

void launch_mt_hc_down_gate(
    const void* norm_bf, const void* down_w, void* down_act, void* inj_out,
    int T, int N, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1) {
        hipLaunchKernelGGL((mt_hc_down_gate_bf16_kernel<1>), dim3(N), dim3(512), 0, s,
            (const uint16_t*)norm_bf, (const uint16_t*)down_w, (uint16_t*)down_act, (float*)inj_out, 1, N);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_hc_down_gate_bf16_kernel<2>), dim3(N), dim3(512), 0, s,
            (const uint16_t*)norm_bf, (const uint16_t*)down_w, (uint16_t*)down_act, (float*)inj_out, 2, N);
    } else {
        hipLaunchKernelGGL((mt_hc_down_gate_bf16_kernel<4>), dim3(N), dim3(512), 0, s,
            (const uint16_t*)norm_bf, (const uint16_t*)down_w, (uint16_t*)down_act, (float*)inj_out, T, N);
    }
}

void launch_mt_hc_up_collapse(
    const void* down_act, const void* up_w, const void* norm_bf, void* mixed_out,
    int T, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1) {
        hipLaunchKernelGGL((mt_hc_up_collapse_bf16_kernel<1>), dim3(2048 / 2), dim3(256), 0, s,
            (const uint16_t*)down_act, (const uint16_t*)up_w, (const uint16_t*)norm_bf, (float*)mixed_out, 1);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_hc_up_collapse_bf16_kernel<2>), dim3(2048 / 2), dim3(256), 0, s,
            (const uint16_t*)down_act, (const uint16_t*)up_w, (const uint16_t*)norm_bf, (float*)mixed_out, 2);
    } else {
        hipLaunchKernelGGL((mt_hc_up_collapse_bf16_kernel<4>), dim3(2048 / 2), dim3(256), 0, s,
            (const uint16_t*)down_act, (const uint16_t*)up_w, (const uint16_t*)norm_bf, (float*)mixed_out, T);
    }
}

void launch_mt_gdn_conv_qk(
    const void* qkvz, void* conv_state, void* conv_hist, const void* d_prev_n, const void* cw,
    void* q_out, void* k_out, void* v_out, int T, int commit_now, void* stream
) {
    hipLaunchKernelGGL(mt_gdn_conv_qk_commit_verify_kernel, dim3(64), dim3(128), 0, (hipStream_t)stream,
        (const float*)qkvz, (float*)conv_state, (float*)conv_hist, (const int32_t*)d_prev_n,
        (const float*)cw, (float*)q_out, (float*)k_out, (float*)v_out, T, commit_now);
}

void launch_mt_gdn_ab_beta_g(
    const void* x, const void* w_b, const void* w_a, const void* A_log, const void* dt_bias,
    void* beta, void* g_out, int T, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1) {
        hipLaunchKernelGGL((mt_gdn_ab_beta_g_kernel<1>), dim3(32), dim3(256), 0, s,
            (const float*)x, (const uint16_t*)w_b, (const uint16_t*)w_a, (const float*)A_log,
            (const float*)dt_bias, (float*)beta, (float*)g_out, 1);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_gdn_ab_beta_g_kernel<2>), dim3(32), dim3(256), 0, s,
            (const float*)x, (const uint16_t*)w_b, (const uint16_t*)w_a, (const float*)A_log,
            (const float*)dt_bias, (float*)beta, (float*)g_out, 2);
    } else {
        hipLaunchKernelGGL((mt_gdn_ab_beta_g_kernel<4>), dim3(32), dim3(256), 0, s,
            (const float*)x, (const uint16_t*)w_b, (const uint16_t*)w_a, (const float*)A_log,
            (const float*)dt_bias, (float*)beta, (float*)g_out, T);
    }
}

void launch_mt_gdn_commit_verify(
    void* rec_state, const void* k_prev, const void* v_prev, const void* beta_prev, const void* g_prev,
    const void* d_prev_n, const void* q_cur, const void* k_cur, const void* v_cur, const void* beta_cur,
    const void* g_cur, void* core_out, int T, int commit_now, void* stream
) {
    hipLaunchKernelGGL(mt_gdn_commit_verify_kernel, dim3(32, 16), dim3(128), 0, (hipStream_t)stream,
        (float*)rec_state, (const float*)k_prev, (const float*)v_prev, (const float*)beta_prev,
        (const float*)g_prev, (const int32_t*)d_prev_n, (const float*)q_cur, (const float*)k_cur,
        (const float*)v_cur, (const float*)beta_cur, (const float*)g_cur, (float*)core_out, T, commit_now);
}

void launch_mt_gdn_out_norm_gate(
    const void* core, const void* qkvz, const void* norm_w, void* out_f32, int T, void* stream
) {
    hipLaunchKernelGGL(mt_gdn_out_norm_gate_kernel, dim3(32, T), dim3(128), 0, (hipStream_t)stream,
        (const float*)core, (const float*)qkvz, (const float*)norm_w, (float*)out_f32, T);
}

void launch_mt_qsa_out_gate(
    const void* out_attn, const void* qg, void* gated_f32, int T, void* stream
) {
    hipLaunchKernelGGL(mt_qsa_out_gate_kernel, dim3(16, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)out_attn, (const float*)qg, (float*)gated_f32, T);
}

void launch_mt_shared_gate_up_silu(
    const void* qi, const void* asc, const void* asum16, const void* wg, const void* wu,
    void* out_mid, int T, int N, int K, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    dim3 g((N + 3) / 4);
    if (T == 1) {
        hipLaunchKernelGGL((mt_shared_gate_up_silu_q4k_kernel<1>), g, dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)wg, (const uint8_t*)wu, (float*)out_mid, 1, N, K);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_shared_gate_up_silu_q4k_kernel<2>), g, dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)wg, (const uint8_t*)wu, (float*)out_mid, 2, N, K);
    } else {
        hipLaunchKernelGGL((mt_shared_gate_up_silu_q4k_kernel<4>), g, dim3(128), 0, s,
            (const int32_t*)qi, (const float*)asc, (const float*)asum16, (const uint8_t*)wg, (const uint8_t*)wu, (float*)out_mid, T, N, K);
    }
}

void launch_mt_moe_sum8_shared(
    const void* routes, const void* sh_down, const void* x, const void* sg_w, void* out, int T, void* stream
) {
    hipLaunchKernelGGL(mt_moe_sum8_shared_kernel, dim3(8, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)routes, (const float*)sh_down, (const float*)x, (const float*)sg_w, (float*)out, T);
}

void launch_mt_router_gemv_f32(const void* x, const void* w, void* logits, int T, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1) {
        hipLaunchKernelGGL((mt_router_gemv_f32_kernel<1>), dim3(256), dim3(256), 0, s, (const float*)x, (const float*)w, (float*)logits, 1);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_router_gemv_f32_kernel<2>), dim3(256), dim3(256), 0, s, (const float*)x, (const float*)w, (float*)logits, 2);
    } else {
        hipLaunchKernelGGL((mt_router_gemv_f32_kernel<4>), dim3(256), dim3(256), 0, s, (const float*)x, (const float*)w, (float*)logits, T);
    }
}

void launch_mt_mtp_enorm_hnorm_concat(
    const void* e_raw, const void* h_prev, const void* enorm_w, const void* hnorm_w, void* cat_out, void* stream
) {
    hipLaunchKernelGGL(mt_mtp_enorm_hnorm_concat_kernel, dim3(4), dim3(128), 0, (hipStream_t)stream,
        (const float*)e_raw, (const float*)h_prev, (const float*)enorm_w, (const float*)hnorm_w, (float*)cat_out);
}

void launch_mt_argmax(const void* logits, void* p_val, void* p_idx, void* out_tok, int T, int V, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(mt_argmax_stage1_kernel, dim3(256, T), dim3(256), 0, s,
        (const float*)logits, (float*)p_val, (int32_t*)p_idx, V);
    hipLaunchKernelGGL(mt_argmax_stage2_kernel, dim3(T), dim3(256), 0, s,
        (const float*)p_val, (const int32_t*)p_idx, (int32_t*)out_tok);
}

void launch_mt_q4k_embed(const void* tok_ids, const void* w, void* out_4s, int T, int replicate_4, void* stream) {
    hipLaunchKernelGGL(mt_q4k_embed_kernel, dim3(T, 8), dim3(128), 0, (hipStream_t)stream,
        (const int32_t*)tok_ids, (const uint8_t*)w, (float*)out_4s, T, replicate_4);
}

void launch_mt_qsa_norm_rope_dpos(
    const void* x, const void* w, const void* inv_freq, void* out_f16, const void* d_pos0,
    int T, int NH, int STRIDE_H, void* stream
) {
    hipLaunchKernelGGL(mt_qsa_norm_rope_dpos_kernel, dim3(NH, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)x, (const float*)w, (const float*)inv_freq, (__half*)out_f16, (const int32_t*)d_pos0, T, NH, STRIDE_H);
}

void launch_mt_qsa_write_paged_kv_dpos(
    const void* k_f16, const void* v_f32, const void* raw_k_bf16,
    void* kv_caches, void* idx_caches, const void* bt_paged, const void* bt_index,
    const void* d_pos0, int T, int lid, void* stream
) {
    hipLaunchKernelGGL(mt_qsa_write_paged_kv_dpos_kernel, dim3(T), dim3(256), 0, (hipStream_t)stream,
        (const __half*)k_f16, (const float*)v_f32, (const uint16_t*)raw_k_bf16,
        (__half*)kv_caches, (uint16_t*)idx_caches, (const int32_t*)bt_paged, (const int32_t*)bt_index,
        (const int32_t*)d_pos0, T, lid);
}

void launch_mt_qsa_write_dense_kv_dpos(
    const void* k_f16, const void* v_f32, void* k_cache, void* v_cache, const void* d_pos0, int T, void* stream
) {
    hipLaunchKernelGGL(mt_qsa_write_dense_kv_dpos_kernel, dim3(T), dim3(256), 0, (hipStream_t)stream,
        (const __half*)k_f16, (const float*)v_f32, (__half*)k_cache, (__half*)v_cache, (const int32_t*)d_pos0, T);
}

void launch_mt_qsa_attn_paged_dpos(
    const void* q_f16, const void* kv_caches, const void* bt_paged, void* out_f32,
    const void* d_pos0, int T, int lid, void* stream
) {
    hipLaunchKernelGGL((mt_qsa_attn_dpos_kernel<true>), dim3(16, T), dim3(32), 0, (hipStream_t)stream,
        (const __half*)q_f16, (const __half*)kv_caches, nullptr, (const int32_t*)bt_paged,
        (float*)out_f32, (const int32_t*)d_pos0, lid);
}

void launch_mt_qsa_attn_dense_dpos(
    const void* q_f16, const void* k_cache, const void* v_cache, void* out_f32,
    const void* d_pos0, int T, void* stream
) {
    hipLaunchKernelGGL((mt_qsa_attn_dpos_kernel<false>), dim3(16, T), dim3(32), 0, (hipStream_t)stream,
        (const __half*)q_f16, (const __half*)k_cache, (const __half*)v_cache, nullptr,
        (float*)out_f32, (const int32_t*)d_pos0, 0);
}

void launch_mt_idx_k_proj_bf16(const void* x, const void* w_bf16, void* out_bf, int T, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1) {
        hipLaunchKernelGGL((mt_idx_k_proj_bf16_kernel<1>), dim3(128), dim3(256), 0, s, (const float*)x, (const uint16_t*)w_bf16, (uint16_t*)out_bf, 1);
    } else if (T == 2) {
        hipLaunchKernelGGL((mt_idx_k_proj_bf16_kernel<2>), dim3(128), dim3(256), 0, s, (const float*)x, (const uint16_t*)w_bf16, (uint16_t*)out_bf, 2);
    } else {
        hipLaunchKernelGGL((mt_idx_k_proj_bf16_kernel<4>), dim3(128), dim3(256), 0, s, (const float*)x, (const uint16_t*)w_bf16, (uint16_t*)out_bf, T);
    }
}

void launch_mt_ple_conv_commit_verify(
    void* streams, const void* raw, const void* normed, void* hist, void* hist_prev,
    const void* d_prev_n, const void* cw, int T, int commit_now, void* stream
) {
    hipLaunchKernelGGL(mt_ple_conv_commit_verify_kernel, dim3(32), dim3(256), 0, (hipStream_t)stream,
        (float*)streams, (const float*)raw, (const float*)normed, (float*)hist, (float*)hist_prev,
        (const int32_t*)d_prev_n, (const float*)cw, T, commit_now);
}

void launch_mt_hyper_inject_only(void* streams, const void* delta, const void* inj, int T, void* stream) {
    hipLaunchKernelGGL(mt_hyper_inject_only_kernel, dim3(4, T), dim3(256), 0, (hipStream_t)stream,
        (float*)streams, (const float*)delta, (const float*)inj, T);
}

}  // extern "C"
