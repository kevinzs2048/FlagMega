// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Zero-spill, bank-conflict-free Native RDNA3.5 (gfx1151) FP16 WMMA
// software-pipelined kernels for Q4_K / Q6_K dense GEMM, shared expert, and
// token-grouped MoE prefill, plus zero-sync GPU MoE routing/sorting/tiling.

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

typedef _Float16 v16h  __attribute__((ext_vector_type(16)));
typedef __bf16   v16bf __attribute__((ext_vector_type(16)));
typedef float    v8f   __attribute__((ext_vector_type(8)));
typedef int32_t  v4i   __attribute__((ext_vector_type(4)));
typedef float    v4f   __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(uint32_t(bits) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float x) {
    uint32_t u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

static __device__ __forceinline__ __bf16 f2bf(float x) {
    uint16_t b = f32_to_bf16_bits(x);
    return *reinterpret_cast<const __bf16*>(&b);
}

// ---------------------------------------------------------------------------
// 0. Q4_K & Q6_K Fast Inline Helpers (Zero Scratch Spill)
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void decode_q4k_one(
    uint32_t h0, uint32_t h1, uint32_t h2, uint32_t h3, int g,
    _Float16& sc_h, _Float16& neg_mn_h
) {
    uint16_t d_bits  = uint16_t(h0 & 0xFFFFu);
    uint16_t dm_bits = uint16_t(h0 >> 16);
    float d    = __half2float(*reinterpret_cast<const __half*>(&d_bits));
    float dmin = __half2float(*reinterpret_cast<const __half*>(&dm_bits));
    int j = g & 3;
    uint32_t s0 = (h1 >> (j * 8)) & 0xFFu;
    uint32_t s1 = (h2 >> (j * 8)) & 0xFFu;
    uint32_t sc, mn;
    if (g < 4) {
        sc = s0 & 63u;
        mn = s1 & 63u;
    } else {
        uint32_t s2 = (h3 >> (j * 8)) & 0xFFu;
        sc = (s2 & 0xFu) | ((s0 >> 2) & 0x30u);
        mn = (s2 >> 4)   | ((s1 >> 2) & 0x30u);
    }
    sc_h     = (_Float16)(d * float(sc));
    neg_mn_h = (_Float16)(-dmin * float(mn));
}

static __device__ __forceinline__ void dequant_q4k_32(
    const uint32_t* q32, int shift, _Float16 sc_h, _Float16 neg_mn_h, _Float16* dst
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t w = q32[i] >> shift;
        dst[i * 4 + 0] = (_Float16)(w & 15u)         * sc_h + neg_mn_h;
        dst[i * 4 + 1] = (_Float16)((w >> 8)  & 15u) * sc_h + neg_mn_h;
        dst[i * 4 + 2] = (_Float16)((w >> 16) & 15u) * sc_h + neg_mn_h;
        dst[i * 4 + 3] = (_Float16)((w >> 24) & 15u) * sc_h + neg_mn_h;
    }
}

struct Q6KSlice32 {
    uint16_t ql[16];
    uint16_t qh[16];
    uint16_t sc_pair;
    uint16_t d_bits;
};

static __device__ __forceinline__ void load_q6k_32(const uint8_t* blk_p, int k_in_256, Q6KSlice32& out) {
    int hf  = k_in_256 >> 7;
    int qtr = (k_in_256 >> 5) & 3;
    int ql_u16 = (hf * 64 + (qtr & 1) * 32) >> 1;
    int qh_u16 = (128 + hf * 32) >> 1;
    int sc_u16 = (192 + hf * 8 + qtr * 2) >> 1;
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(blk_p);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out.ql[i] = p16[ql_u16 + i];
        out.qh[i] = p16[qh_u16 + i];
    }
    out.sc_pair = p16[sc_u16];
    out.d_bits  = p16[104];
}

static __device__ __forceinline__ void dequant_q6k_32_reg(const Q6KSlice32& s, int k_in_256, _Float16* dst) {
    int qtr   = (k_in_256 >> 5) & 3;
    int ql_sh = (qtr >> 1) * 4;
    int qh_sh = qtr * 2;
    float d = __half2float(*reinterpret_cast<const __half*>(&s.d_bits));
    _Float16 sc0 = (_Float16)(d * float(int8_t(s.sc_pair & 0xFFu)));
    _Float16 sc1 = (_Float16)(d * float(int8_t(s.sc_pair >> 8)));
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t qlv = s.ql[i], qhv = s.qh[i];
        int q0 = int((qlv >> ql_sh) & 15u) | (int((qhv >> qh_sh) & 3u) << 4);
        int q1 = int((qlv >> (8 + ql_sh)) & 15u) | (int((qhv >> (8 + qh_sh)) & 3u) << 4);
        dst[i * 2 + 0] = (_Float16)(q0 - 32) * sc0;
        dst[i * 2 + 1] = (_Float16)(q1 - 32) * sc0;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t qlv = s.ql[8 + i], qhv = s.qh[8 + i];
        int q0 = int((qlv >> ql_sh) & 15u) | (int((qhv >> qh_sh) & 3u) << 4);
        int q1 = int((qlv >> (8 + ql_sh)) & 15u) | (int((qhv >> (8 + qh_sh)) & 3u) << 4);
        dst[16 + i * 2 + 0] = (_Float16)(q0 - 32) * sc1;
        dst[16 + i * 2 + 1] = (_Float16)(q1 - 32) * sc1;
    }
}

// ---------------------------------------------------------------------------
// 1. Zero-Sync Native HIP MoE Router TopK-8 + Counting-Sort + Tile Builder
//    Parameterized tile_bm (32 or 64).
// ---------------------------------------------------------------------------
__global__ void moe_topk8_count_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_w,
    int32_t* __restrict__ counts,
    int T
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float v = logits[(int64_t)t * 256 + tid];
    float mx = v;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 32));
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) s_val[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float wmx = (lane < 8) ? s_val[lane] : -1e30f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) wmx = fmaxf(wmx, __shfl_xor(wmx, s, 32));
        if (lane == 0) s_val[0] = wmx;
    }
    __syncthreads();
    float max_v = s_val[0];

    float p = __expf(v - max_v);
    float sm = p;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
    if (lane == 0) s_val[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float wsm = (lane < 8) ? s_val[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) wsm += __shfl_xor(wsm, s, 32);
        if (lane == 0) s_val[0] = 1.0f / wsm;
    }
    __syncthreads();
    p *= s_val[0];

    __shared__ float s_top_w[8];
    __shared__ int32_t s_top_e[8];

    #pragma unroll 1
    for (int k = 0; k < 8; ++k) {
        float bv = p;
        int bi = tid;
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) {
            float ov = __shfl_xor(bv, s, 32);
            int oi = __shfl_xor(bi, s, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_val[lane] : -2.0f;
            int wi = (lane < 8) ? s_idx[lane] : 256;
            #pragma unroll
            for (int s = 4; s >= 1; s >>= 1) {
                float ov = __shfl_xor(wv, s, 32);
                int oi = __shfl_xor(wi, s, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) { s_top_w[k] = wv; s_top_e[k] = wi; }
        }
        __syncthreads();
        if (tid == s_top_e[k]) p = -2.0f;
    }

    if (tid < 8) {
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) wsum += s_top_w[k];
        int exp = s_top_e[tid];
        topk_ids[t * 8 + tid] = exp;
        topk_w[t * 8 + tid] = s_top_w[tid] / wsum;
        atomicAdd(&counts[exp], 1);
    }
}

__global__ void moe_prefix_tiles_kernel(
    int32_t* __restrict__ counts,
    int32_t* __restrict__ write_cursor,
    int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_off,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_num_tiles,
    int tile_bm
) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    int cnt = counts[tid];
    counts[tid] = 0;
    int tpe = (cnt + tile_bm - 1) / tile_bm;

    int sc = cnt, st = tpe;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int vc = __shfl_up(sc, d, 32);
        int vt = __shfl_up(st, d, 32);
        if (lane >= d) { sc += vc; st += vt; }
    }
    __shared__ int32_t s_wc[8], s_wt[8];
    if (lane == 31) { s_wc[wid] = sc; s_wt[wid] = st; }
    __syncthreads();
    if (wid == 0) {
        int wc = (lane < 8) ? s_wc[lane] : 0;
        int wt = (lane < 8) ? s_wt[lane] : 0;
        #pragma unroll
        for (int d = 1; d < 8; d <<= 1) {
            int vc = __shfl_up(wc, d, 32);
            int vt = __shfl_up(wt, d, 32);
            if (lane >= d) { wc += vc; wt += vt; }
        }
        if (lane < 8) { s_wc[lane] = wc; s_wt[lane] = wt; }
    }
    __syncthreads();
    int base_c = (wid > 0) ? s_wc[wid - 1] : 0;
    int base_t = (wid > 0) ? s_wt[wid - 1] : 0;
    int off = base_c + sc - cnt;
    int t_start = base_t + st - tpe;

    write_cursor[tid] = off;
    if (tid == 255) d_num_tiles[0] = base_t + st;
    for (int i = 0; i < tpe; ++i) {
        tile_exp[t_start + i] = tid;
        tile_off[t_start + i] = off + i * tile_bm;
        tile_len[t_start + i] = min(tile_bm, cnt - i * tile_bm);
    }
}

__global__ void moe_scatter_routes_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    int32_t* __restrict__ write_cursor,
    int32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    int32_t* __restrict__ inv_order,
    int total_routes
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_routes) return;
    int exp = topk_ids[r];
    int pos = atomicAdd(&write_cursor[exp], 1);
    sorted_tok[pos] = r >> 3;
    sorted_w[pos] = topk_w[r];
    inv_order[r] = pos;
}

// ---------------------------------------------------------------------------
// 2. Software-Pipelined Dense Q4_K / Q6_K FP16 WMMA
//    BM=128 or 256, BN=128, BK=64, 8 warps (4M x 2N), 0 B scratch spill!
//    Swapped grid (N/128, ceil(M/BM)) for L2/MALL X reuse!
// ---------------------------------------------------------------------------
template <int BM, bool IS_Q6K>
__global__ __launch_bounds__(256, 1)
void dense_quant_f16_wmma_kernel(
    const _Float16* __restrict__ X,
    const uint8_t*  __restrict__ W,
    float*          __restrict__ Y,
    int M, int N, int K
) {
    constexpr int WM = BM / 4;
    constexpr int M_SUB = WM / 16;
    constexpr int N_SUB = 4;
    constexpr int BLK_BYTES = IS_Q6K ? 210 : 144;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 1;
    const int wn   = wid & 1;
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int n_cta = blockIdx.x * 128;
    const int m_cta = blockIdx.y * BM;
    const int64_t row_bytes = (int64_t)(K >> 8) * BLK_BYTES;

    __shared__ _Float16 sA[BM][72];
    __shared__ _Float16 sW[128][72];

    v8f acc[M_SUB][N_SUB];
    #pragma unroll
    for (int im = 0; im < M_SUB; ++im)
        for (int in = 0; in < N_SUB; ++in)
            acc[im][in] = {0,0,0,0,0,0,0,0};

    const int a_row0 = tid >> 1;
    const int a_col  = (tid & 1) * 32;
    const int mr0 = min(m_cta + a_row0, M - 1);
    const int mr1 = (BM == 256) ? min(m_cta + a_row0 + 128, M - 1) : mr0;

    const int w_row = tid >> 1;
    const int w_hf  = tid & 1;
    const uint8_t* w_row_ptr = W + (int64_t)(n_cta + w_row) * row_bytes;

    const int m_base = wm * WM;
    const int n_base = wn * 64;
    const int k_steps = K >> 6;

    v4i x0_0 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + a_col + 0);
    v4i x0_1 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + a_col + 8);
    v4i x0_2 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + a_col + 16);
    v4i x0_3 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + a_col + 24);
    v4i x1_0, x1_1, x1_2, x1_3;
    if constexpr (BM == 256) {
        x1_0 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + a_col + 0);
        x1_1 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + a_col + 8);
        x1_2 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + a_col + 16);
        x1_3 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + a_col + 24);
    }

    uint32_t wh0, wh1, wh2, wh3;
    uint32_t wq[8];
    Q6KSlice32 q6s;
    if constexpr (!IS_Q6K) {
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(w_row_ptr);
        wh0 = hp[0]; wh1 = hp[1]; wh2 = hp[2]; wh3 = hp[3];
        const v4i* qp = reinterpret_cast<const v4i*>(w_row_ptr + 16);
        *reinterpret_cast<v4i*>(&wq[0]) = qp[0];
        *reinterpret_cast<v4i*>(&wq[4]) = qp[1];
    } else {
        load_q6k_32(w_row_ptr, w_hf * 32, q6s);
    }

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        *reinterpret_cast<v4i*>(&sA[a_row0][a_col + 0])  = x0_0;
        *reinterpret_cast<v4i*>(&sA[a_row0][a_col + 8])  = x0_1;
        *reinterpret_cast<v4i*>(&sA[a_row0][a_col + 16]) = x0_2;
        *reinterpret_cast<v4i*>(&sA[a_row0][a_col + 24]) = x0_3;
        if constexpr (BM == 256) {
            *reinterpret_cast<v4i*>(&sA[a_row0 + 128][a_col + 0])  = x1_0;
            *reinterpret_cast<v4i*>(&sA[a_row0 + 128][a_col + 8])  = x1_1;
            *reinterpret_cast<v4i*>(&sA[a_row0 + 128][a_col + 16]) = x1_2;
            *reinterpret_cast<v4i*>(&sA[a_row0 + 128][a_col + 24]) = x1_3;
        }

        _Float16 tmp[32];
        if constexpr (!IS_Q6K) {
            int page = ks & 3;
            int g = page * 2 + w_hf;
            _Float16 sc_h, neg_mn_h;
            decode_q4k_one(wh0, wh1, wh2, wh3, g, sc_h, neg_mn_h);
            dequant_q4k_32(wq, w_hf * 4, sc_h, neg_mn_h, tmp);
        } else {
            dequant_q6k_32_reg(q6s, (ks & 3) * 64 + w_hf * 32, tmp);
        }
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 0])  = *reinterpret_cast<const v4i*>(&tmp[0]);
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 8])  = *reinterpret_cast<const v4i*>(&tmp[8]);
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 16]) = *reinterpret_cast<const v4i*>(&tmp[16]);
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 24]) = *reinterpret_cast<const v4i*>(&tmp[24]);
        __syncthreads();

        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 64;
            x0_0 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + kn + a_col + 0);
            x0_1 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + kn + a_col + 8);
            x0_2 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + kn + a_col + 16);
            x0_3 = *reinterpret_cast<const v4i*>(X + (int64_t)mr0 * K + kn + a_col + 24);
            if constexpr (BM == 256) {
                x1_0 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + kn + a_col + 0);
                x1_1 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + kn + a_col + 8);
                x1_2 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + kn + a_col + 16);
                x1_3 = *reinterpret_cast<const v4i*>(X + (int64_t)mr1 * K + kn + a_col + 24);
            }
            int nblk = (ks + 1) >> 2;
            int npage = (ks + 1) & 3;
            if constexpr (!IS_Q6K) {
                const uint8_t* bp = w_row_ptr + (int64_t)nblk * 144;
                if (npage == 0) {
                    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
                    wh0 = hp[0]; wh1 = hp[1]; wh2 = hp[2]; wh3 = hp[3];
                }
                const v4i* qp = reinterpret_cast<const v4i*>(bp + 16 + npage * 32);
                *reinterpret_cast<v4i*>(&wq[0]) = qp[0];
                *reinterpret_cast<v4i*>(&wq[4]) = qp[1];
            } else {
                load_q6k_32(w_row_ptr + (int64_t)nblk * 210, npage * 64 + w_hf * 32, q6s);
            }
        }

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            v16h bf[N_SUB];
            #pragma unroll
            for (int in = 0; in < N_SUB; ++in) {
                bf[in] = *reinterpret_cast<const v16h*>(&sW[n_base + in * 16 + r][kk]);
            }
            #pragma unroll
            for (int im = 0; im < M_SUB; ++im) {
                v16h af = *reinterpret_cast<const v16h*>(&sA[m_base + im * 16 + r][kk]);
                #pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf[in], acc[im][in]);
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int mr = m_cta + m_base + im * 16 + e * 2 + half;
            if (mr < M) {
                #pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    int nc = n_cta + n_base + in * 16 + r;
                    Y[(int64_t)mr * N + nc] = acc[im][in][e];
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Pipelined Dense Q4_K Gate + Up + SiLU FP16 WMMA (Shared Expert: N=512, K=2048)
//    BM=128, BN=64, BK=64, 8 warps (4M x 2N -> 2M x 2N per warp)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 1)
void dense_q4k_gate_up_silu_f16_wmma_kernel(
    const _Float16* __restrict__ X,
    const uint8_t*  __restrict__ Wg,
    const uint8_t*  __restrict__ Wu,
    __half*         __restrict__ Out,
    int M, int N, int K
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 1;  // 0..3 -> 32M/warp (2 x 16)
    const int wn   = wid & 1;   // 0..1 -> 32N/warp (2 x 16)
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int n_cta = blockIdx.x * 64;
    const int m_cta = blockIdx.y * 128;
    const int64_t row_bytes = (int64_t)(K >> 8) * 144;
    const uint8_t* wg_cta = Wg + (int64_t)n_cta * row_bytes;
    const uint8_t* wu_cta = Wu + (int64_t)n_cta * row_bytes;

    __shared__ _Float16 sA[128][72];
    __shared__ _Float16 sWg[64][72];
    __shared__ _Float16 sWu[64][72];

    v8f acc_g[2][2], acc_u[2][2];
    #pragma unroll
    for (int im = 0; im < 2; ++im)
        for (int in = 0; in < 2; ++in) {
            acc_g[im][in] = {0,0,0,0,0,0,0,0};
            acc_u[im][in] = {0,0,0,0,0,0,0,0};
        }

    const int a_row  = tid >> 1;
    const int a_col  = (tid & 1) * 32;
    const int mr     = min(m_cta + a_row, M - 1);
    const int w_is_u = tid >> 7;
    const int w_row  = (tid >> 1) & 63;
    const int w_hf   = tid & 1;
    const uint8_t* w_ptr = (w_is_u ? wu_cta : wg_cta) + (int64_t)w_row * row_bytes;

    const int m_base = wm * 32;
    const int n_base = wn * 32;
    const int k_steps = K >> 6;

    v4i x0 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + a_col + 0);
    v4i x1 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + a_col + 8);
    v4i x2 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + a_col + 16);
    v4i x3 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + a_col + 24);
    const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(w_ptr);
    uint32_t wh0 = hp0[0], wh1 = hp0[1], wh2 = hp0[2], wh3 = hp0[3];
    uint32_t wq[8];
    *reinterpret_cast<v4i*>(&wq[0]) = *reinterpret_cast<const v4i*>(w_ptr + 16);
    *reinterpret_cast<v4i*>(&wq[4]) = *reinterpret_cast<const v4i*>(w_ptr + 32);

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        *reinterpret_cast<v4i*>(&sA[a_row][a_col + 0])  = x0;
        *reinterpret_cast<v4i*>(&sA[a_row][a_col + 8])  = x1;
        *reinterpret_cast<v4i*>(&sA[a_row][a_col + 16]) = x2;
        *reinterpret_cast<v4i*>(&sA[a_row][a_col + 24]) = x3;

        int page = ks & 3;
        int g = page * 2 + w_hf;
        _Float16 sc_h, neg_mn_h;
        decode_q4k_one(wh0, wh1, wh2, wh3, g, sc_h, neg_mn_h);
        _Float16 tmp[32];
        dequant_q4k_32(wq, w_hf * 4, sc_h, neg_mn_h, tmp);
        _Float16* dst_w = w_is_u ? &sWu[w_row][w_hf * 32] : &sWg[w_row][w_hf * 32];
        *reinterpret_cast<v4i*>(dst_w + 0)  = *reinterpret_cast<const v4i*>(&tmp[0]);
        *reinterpret_cast<v4i*>(dst_w + 8)  = *reinterpret_cast<const v4i*>(&tmp[8]);
        *reinterpret_cast<v4i*>(dst_w + 16) = *reinterpret_cast<const v4i*>(&tmp[16]);
        *reinterpret_cast<v4i*>(dst_w + 24) = *reinterpret_cast<const v4i*>(&tmp[24]);
        __syncthreads();

        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 64;
            x0 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + kn + a_col + 0);
            x1 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + kn + a_col + 8);
            x2 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + kn + a_col + 16);
            x3 = *reinterpret_cast<const v4i*>(X + (int64_t)mr * K + kn + a_col + 24);
            int nblk = (ks + 1) >> 2;
            int npage = (ks + 1) & 3;
            const uint8_t* bp = w_ptr + (int64_t)nblk * 144;
            if (npage == 0) {
                const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
                wh0 = hp[0]; wh1 = hp[1]; wh2 = hp[2]; wh3 = hp[3];
            }
            *reinterpret_cast<v4i*>(&wq[0]) = *reinterpret_cast<const v4i*>(bp + 16 + npage * 32);
            *reinterpret_cast<v4i*>(&wq[4]) = *reinterpret_cast<const v4i*>(bp + 32 + npage * 32);
        }

        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            v16h bg0 = *reinterpret_cast<const v16h*>(&sWg[n_base + 0  + r][kk]);
            v16h bg1 = *reinterpret_cast<const v16h*>(&sWg[n_base + 16 + r][kk]);
            v16h bu0 = *reinterpret_cast<const v16h*>(&sWu[n_base + 0  + r][kk]);
            v16h bu1 = *reinterpret_cast<const v16h*>(&sWu[n_base + 16 + r][kk]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                v16h af = *reinterpret_cast<const v16h*>(&sA[m_base + im * 16 + r][kk]);
                acc_g[im][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bg0, acc_g[im][0]);
                acc_g[im][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bg1, acc_g[im][1]);
                acc_u[im][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bu0, acc_u[im][0]);
                acc_u[im][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bu1, acc_u[im][1]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int mr_o = m_cta + m_base + im * 16 + e * 2 + half;
            if (mr_o < M) {
                #pragma unroll
                for (int in = 0; in < 2; ++in) {
                    float gv = acc_g[im][in][e];
                    Out[(int64_t)mr_o * N + n_cta + n_base + in * 16 + r] =
                        __float2half((gv / (1.0f + __expf(-gv))) * acc_u[im][in][e]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Swapped-Grid Pipelined MoE Q4_K Gate + Up + SiLU FP16 WMMA (BM=32 or 64)
// ---------------------------------------------------------------------------
template <int BM>
__global__ __launch_bounds__(256, 2)
void moe_gate_up_q4k_f16_wmma_kernel(
    const _Float16* __restrict__ X,
    const uint8_t*  __restrict__ Wg,
    const uint8_t*  __restrict__ Wu,
    __half*         __restrict__ Out,
    const int32_t*  __restrict__ sorted_tok,
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_num_tiles,
    int N, int K
) {
    const int pid_t = blockIdx.y;
    if (d_num_tiles != nullptr && pid_t >= d_num_tiles[0]) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (BM == 64) ? (wid >> 1) : (wid >> 2);
    const int wn   = (BM == 64) ? (wid & 1)  : (wid & 3);
    constexpr int N_SUB = (BM == 64) ? 2 : 1;
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int exp   = tile_exp[pid_t];
    const int t_off = tile_off[pid_t];
    const int t_len = tile_len[pid_t];
    const int n_cta = blockIdx.x * 64;
    const int64_t row_bytes = (int64_t)(K >> 8) * 144;
    const int64_t exp_off   = ((int64_t)exp * N + n_cta) * row_bytes;
    const uint8_t* wg_cta = Wg + exp_off;
    const uint8_t* wu_cta = Wu + exp_off;

    __shared__ int32_t s_tok[BM];
    __shared__ _Float16 sA[BM][72];
    __shared__ _Float16 sWg[64][72];
    __shared__ _Float16 sWu[64][72];

    if (tid < BM) s_tok[tid] = (tid < t_len) ? sorted_tok[t_off + tid] : 0;
    __syncthreads();

    const bool active_m = (wm * 16 < t_len);
    v8f acc_g[N_SUB], acc_u[N_SUB];
    #pragma unroll
    for (int in = 0; in < N_SUB; ++in) {
        acc_g[in] = {0,0,0,0,0,0,0,0};
        acc_u[in] = {0,0,0,0,0,0,0,0};
    }

    const int a_row  = (BM == 64) ? (tid >> 2) : (tid >> 3);
    const int a_col  = (BM == 64) ? ((tid & 3) * 16) : ((tid & 7) * 8);
    const int a_tok  = s_tok[a_row];
    const int w_is_u = tid >> 7;
    const int w_row  = (tid >> 1) & 63;
    const int w_hf   = tid & 1;
    const uint8_t* w_ptr = (w_is_u ? wu_cta : wg_cta) + (int64_t)w_row * row_bytes;

    const int m_base = wm * 16;
    const int n_base = wn * (N_SUB * 16);
    const int k_steps = K >> 6;

    v4i xa0 = *reinterpret_cast<const v4i*>(X + (int64_t)a_tok * K + a_col);
    v4i xa1;
    if constexpr (BM == 64) xa1 = *reinterpret_cast<const v4i*>(X + (int64_t)a_tok * K + a_col + 8);
    const uint32_t* hp0 = reinterpret_cast<const uint32_t*>(w_ptr);
    uint32_t wh0 = hp0[0], wh1 = hp0[1], wh2 = hp0[2], wh3 = hp0[3];
    uint32_t wq[8];
    *reinterpret_cast<v4i*>(&wq[0]) = *reinterpret_cast<const v4i*>(w_ptr + 16);
    *reinterpret_cast<v4i*>(&wq[4]) = *reinterpret_cast<const v4i*>(w_ptr + 32);

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        *reinterpret_cast<v4i*>(&sA[a_row][a_col]) = xa0;
        if constexpr (BM == 64) *reinterpret_cast<v4i*>(&sA[a_row][a_col + 8]) = xa1;

        int page = ks & 3;
        int g = page * 2 + w_hf;
        _Float16 sc_h, neg_mn_h;
        decode_q4k_one(wh0, wh1, wh2, wh3, g, sc_h, neg_mn_h);
        _Float16 tmp[32];
        dequant_q4k_32(wq, w_hf * 4, sc_h, neg_mn_h, tmp);
        _Float16* dst_w = w_is_u ? &sWu[w_row][w_hf * 32] : &sWg[w_row][w_hf * 32];
        *reinterpret_cast<v4i*>(dst_w + 0)  = *reinterpret_cast<const v4i*>(&tmp[0]);
        *reinterpret_cast<v4i*>(dst_w + 8)  = *reinterpret_cast<const v4i*>(&tmp[8]);
        *reinterpret_cast<v4i*>(dst_w + 16) = *reinterpret_cast<const v4i*>(&tmp[16]);
        *reinterpret_cast<v4i*>(dst_w + 24) = *reinterpret_cast<const v4i*>(&tmp[24]);
        __syncthreads();

        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 64;
            xa0 = *reinterpret_cast<const v4i*>(X + (int64_t)a_tok * K + kn + a_col);
            if constexpr (BM == 64) xa1 = *reinterpret_cast<const v4i*>(X + (int64_t)a_tok * K + kn + a_col + 8);
            int nblk = (ks + 1) >> 2;
            int npage = (ks + 1) & 3;
            const uint8_t* bp = w_ptr + (int64_t)nblk * 144;
            if (npage == 0) {
                const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
                wh0 = hp[0]; wh1 = hp[1]; wh2 = hp[2]; wh3 = hp[3];
            }
            *reinterpret_cast<v4i*>(&wq[0]) = *reinterpret_cast<const v4i*>(bp + 16 + npage * 32);
            *reinterpret_cast<v4i*>(&wq[4]) = *reinterpret_cast<const v4i*>(bp + 32 + npage * 32);
        }

        if (active_m) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                v16h af = *reinterpret_cast<const v16h*>(&sA[m_base + r][kk]);
                #pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    v16h bg = *reinterpret_cast<const v16h*>(&sWg[n_base + in * 16 + r][kk]);
                    v16h bu = *reinterpret_cast<const v16h*>(&sWu[n_base + in * 16 + r][kk]);
                    acc_g[in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bg, acc_g[in]);
                    acc_u[in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bu, acc_u[in]);
                }
            }
        }
        __syncthreads();
    }

    if (active_m) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = m_base + e * 2 + half;
            if (rl < t_len) {
                #pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    float gv = acc_g[in][e];
                    Out[(int64_t)(t_off + rl) * N + n_cta + n_base + in * 16 + r] =
                        __float2half((gv / (1.0f + __expf(-gv))) * acc_u[in][e]);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Swapped-Grid Pipelined MoE Down Q4_K / Q6_K FP16 WMMA (BM=32 or 64, BN=128)
// ---------------------------------------------------------------------------
template <int BM, bool IS_Q6K>
__global__ __launch_bounds__(256, 2)
void moe_down_quant_f16_wmma_kernel(
    const _Float16* __restrict__ X,
    const uint8_t*  __restrict__ W,
    __half*         __restrict__ Out,
    const float*    __restrict__ sorted_w,
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_num_tiles,
    int M_tot, int N, int K
) {
    const int pid_t = blockIdx.y;
    if (d_num_tiles != nullptr && pid_t >= d_num_tiles[0]) return;
    constexpr int BLK_BYTES = IS_Q6K ? 210 : 144;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (BM == 64) ? (wid >> 1) : (wid >> 2);
    const int wn   = (BM == 64) ? (wid & 1)  : (wid & 3);
    constexpr int N_SUB = (BM == 64) ? 4 : 2;
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int exp   = tile_exp[pid_t];
    const int t_off = tile_off[pid_t];
    const int t_len = tile_len[pid_t];
    const int n_cta = blockIdx.x * 128;
    const int64_t row_bytes = (int64_t)(K >> 8) * BLK_BYTES;
    const uint8_t* w_cta = W + ((int64_t)exp * N + n_cta) * row_bytes;

    __shared__ _Float16 sA[BM][72];
    __shared__ _Float16 sW[128][72];

    const bool active_m = (wm * 16 < t_len);
    v8f acc[N_SUB];
    #pragma unroll
    for (int in = 0; in < N_SUB; ++in) acc[in] = {0,0,0,0,0,0,0,0};

    const int a_row = (BM == 64) ? (tid >> 2) : (tid >> 3);
    const int a_col = (BM == 64) ? ((tid & 3) * 16) : ((tid & 7) * 8);
    const int a_mr  = min(t_off + a_row, M_tot - 1);

    const int w_row = tid >> 1;
    const int w_hf  = tid & 1;
    const uint8_t* w_row_ptr = w_cta + (int64_t)w_row * row_bytes;

    const int m_base = wm * 16;
    const int n_base = wn * (N_SUB * 16);
    const int k_steps = K >> 6;

    v4i xa0 = *reinterpret_cast<const v4i*>(X + (int64_t)a_mr * K + a_col);
    v4i xa1;
    if constexpr (BM == 64) xa1 = *reinterpret_cast<const v4i*>(X + (int64_t)a_mr * K + a_col + 8);

    uint32_t wh0, wh1, wh2, wh3;
    uint32_t wq[8];
    Q6KSlice32 q6s;
    if constexpr (!IS_Q6K) {
        const uint32_t* hp = reinterpret_cast<const uint32_t*>(w_row_ptr);
        wh0 = hp[0]; wh1 = hp[1]; wh2 = hp[2]; wh3 = hp[3];
        *reinterpret_cast<v4i*>(&wq[0]) = *reinterpret_cast<const v4i*>(w_row_ptr + 16);
        *reinterpret_cast<v4i*>(&wq[4]) = *reinterpret_cast<const v4i*>(w_row_ptr + 32);
    } else {
        load_q6k_32(w_row_ptr, w_hf * 32, q6s);
    }

    #pragma unroll 1
    for (int ks = 0; ks < k_steps; ++ks) {
        *reinterpret_cast<v4i*>(&sA[a_row][a_col]) = xa0;
        if constexpr (BM == 64) *reinterpret_cast<v4i*>(&sA[a_row][a_col + 8]) = xa1;

        _Float16 tmp[32];
        if constexpr (!IS_Q6K) {
            int page = ks & 3;
            int g = page * 2 + w_hf;
            _Float16 sc_h, neg_mn_h;
            decode_q4k_one(wh0, wh1, wh2, wh3, g, sc_h, neg_mn_h);
            dequant_q4k_32(wq, w_hf * 4, sc_h, neg_mn_h, tmp);
        } else {
            dequant_q6k_32_reg(q6s, (ks & 3) * 64 + w_hf * 32, tmp);
        }
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 0])  = *reinterpret_cast<const v4i*>(&tmp[0]);
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 8])  = *reinterpret_cast<const v4i*>(&tmp[8]);
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 16]) = *reinterpret_cast<const v4i*>(&tmp[16]);
        *reinterpret_cast<v4i*>(&sW[w_row][w_hf * 32 + 24]) = *reinterpret_cast<const v4i*>(&tmp[24]);
        __syncthreads();

        if (ks + 1 < k_steps) {
            int kn = (ks + 1) * 64;
            xa0 = *reinterpret_cast<const v4i*>(X + (int64_t)a_mr * K + kn + a_col);
            if constexpr (BM == 64) xa1 = *reinterpret_cast<const v4i*>(X + (int64_t)a_mr * K + kn + a_col + 8);
            int nblk = (ks + 1) >> 2;
            int npage = (ks + 1) & 3;
            if constexpr (!IS_Q6K) {
                const uint8_t* bp = w_row_ptr + (int64_t)nblk * 144;
                if (npage == 0) {
                    const uint32_t* hp = reinterpret_cast<const uint32_t*>(bp);
                    wh0 = hp[0]; wh1 = hp[1]; wh2 = hp[2]; wh3 = hp[3];
                }
                *reinterpret_cast<v4i*>(&wq[0]) = *reinterpret_cast<const v4i*>(bp + 16 + npage * 32);
                *reinterpret_cast<v4i*>(&wq[4]) = *reinterpret_cast<const v4i*>(bp + 32 + npage * 32);
            } else {
                load_q6k_32(w_row_ptr + (int64_t)nblk * 210, npage * 64 + w_hf * 32, q6s);
            }
        }

        if (active_m) {
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                v16h af = *reinterpret_cast<const v16h*>(&sA[m_base + r][kk]);
                #pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    v16h bf = *reinterpret_cast<const v16h*>(&sW[n_base + in * 16 + r][kk]);
                    acc[in] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc[in]);
                }
            }
        }
        __syncthreads();
    }

    if (active_m) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = m_base + e * 2 + half;
            if (rl < t_len) {
                float rw = sorted_w[t_off + rl];
                #pragma unroll
                for (int in = 0; in < N_SUB; ++in) {
                    Out[(int64_t)(t_off + rl) * N + n_cta + n_base + in * 16 + r] =
                        __float2half(acc[in][e] * rw);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5b. Fused Hyper-Connections, GDN WY Prep, Sliding Conv1d, & Paged KV Scatter
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(128, 4)
void hc_inject_norm_hip_kernel(
    float*       __restrict__ streams,
    const float* __restrict__ delta,
    const float* __restrict__ inj,
    const float* __restrict__ w,
    uint16_t*    __restrict__ norm_bf,
    int T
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

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int off = (i * 128 + tx) * 4;
        v4f wv = *reinterpret_cast<const v4f*>(wp + off);
        uint16_t b0 = f32_to_bf16_bits(xv[i][0] * inv * (wv[0] + 1.0f));
        uint16_t b1 = f32_to_bf16_bits(xv[i][1] * inv * (wv[1] + 1.0f));
        uint16_t b2 = f32_to_bf16_bits(xv[i][2] * inv * (wv[2] + 1.0f));
        uint16_t b3 = f32_to_bf16_bits(xv[i][3] * inv * (wv[3] + 1.0f));
        uint64_t packed = uint64_t(b0) | (uint64_t(b1) << 16) | (uint64_t(b2) << 32) | (uint64_t(b3) << 48);
        *reinterpret_cast<uint64_t*>(np + off) = packed;
    }
}

__global__ __launch_bounds__(128, 4)
void hc_inject_norm_bf16_hip_kernel(
    uint16_t*    __restrict__ streams_bf,
    const float* __restrict__ delta,
    const float* __restrict__ inj,
    const float* __restrict__ w,
    uint16_t*    __restrict__ norm_bf,
    int T
) {
    const int s     = blockIdx.x;
    const int tid_t = blockIdx.y;
    const int tx    = threadIdx.x;
    const int wid   = tx >> 5;
    const int lane  = tx & 31;

    uint16_t* sp = streams_bf + ((int64_t)tid_t * 4 + s) * 2048;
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
            uint64_t sb = *reinterpret_cast<const uint64_t*>(sp + off);
            v4f d = *reinterpret_cast<const v4f*>(dp + off);
            v4f x = {
                bf16_to_f32(uint16_t(sb))       + d[0] * g,
                bf16_to_f32(uint16_t(sb >> 16)) + d[1] * g,
                bf16_to_f32(uint16_t(sb >> 32)) + d[2] * g,
                bf16_to_f32(uint16_t(sb >> 48)) + d[3] * g,
            };
            uint64_t out_s = uint64_t(f32_to_bf16_bits(x[0]))
                           | (uint64_t(f32_to_bf16_bits(x[1])) << 16)
                           | (uint64_t(f32_to_bf16_bits(x[2])) << 32)
                           | (uint64_t(f32_to_bf16_bits(x[3])) << 48);
            *reinterpret_cast<uint64_t*>(sp + off) = out_s;
            xv[i] = x;
            ss += x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int off = (i * 128 + tx) * 4;
            uint64_t sb = *reinterpret_cast<const uint64_t*>(sp + off);
            v4f x = {
                bf16_to_f32(uint16_t(sb)),
                bf16_to_f32(uint16_t(sb >> 16)),
                bf16_to_f32(uint16_t(sb >> 32)),
                bf16_to_f32(uint16_t(sb >> 48)),
            };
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

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int off = (i * 128 + tx) * 4;
        v4f wv = *reinterpret_cast<const v4f*>(wp + off);
        uint64_t packed = uint64_t(f32_to_bf16_bits(xv[i][0] * inv * (wv[0] + 1.0f)))
                        | (uint64_t(f32_to_bf16_bits(xv[i][1] * inv * (wv[1] + 1.0f))) << 16)
                        | (uint64_t(f32_to_bf16_bits(xv[i][2] * inv * (wv[2] + 1.0f))) << 32)
                        | (uint64_t(f32_to_bf16_bits(xv[i][3] * inv * (wv[3] + 1.0f))) << 48);
        *reinterpret_cast<uint64_t*>(np + off) = packed;
    }
}

// High-reuse BM=256 (or 128), BN=64, BK=64 fused HC Up + Sigmoid*Norm + 4-Stream Collapse!
// Reads up_w 4x fewer times than BM=64 (16 MB vs 64 MB at T=1024)!
template <int BM>
__global__ __launch_bounds__(256, 1)
void hc_up_collapse_bf16_wmma_big_kernel(
    const __bf16*   __restrict__ down_act,
    const __bf16*   __restrict__ up_w,
    const uint16_t* __restrict__ norm_bf,
    float*          __restrict__ out_f32,
    __half*         __restrict__ out_f16,
    uint16_t*       __restrict__ out_bf16,
    int T
) {
    constexpr int WM = BM / 4;      // 64 (BM=256) or 32 (BM=128)
    constexpr int M_SUB = WM / 16;  // 4 or 2
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 1;      // 0..3
    const int wn   = wid & 1;       // 0..1
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int n_cta = blockIdx.x * 64;
    const int m_cta = blockIdx.y * BM;

    __shared__ __bf16 sDown[BM][72]; // 36.8 KB (BM=256) or 18.4 KB (BM=128)
    __shared__ __bf16 sUp[64][72];   // 9.2 KB -> Total 46 KB (BM=256) or 27.6 KB (BM=128)!

    float mixed[M_SUB][2][8];
    #pragma unroll
    for (int im = 0; im < M_SUB; ++im)
        for (int in = 0; in < 2; ++in)
            for (int e = 0; e < 8; ++e) mixed[im][in][e] = 0.0f;

    const int m_base = wm * WM;
    const int n_base = wn * 32;
    const int d_row0 = tid >> 1;       // 0..127
    const int d_col  = (tid & 1) * 32; // 0 or 32 (4 x v4i = 64B)
    const int mr0    = min(m_cta + d_row0, T - 1);
    const int mr1    = (BM == 256) ? min(m_cta + d_row0 + 128, T - 1) : mr0;

    const int u_row = tid >> 2;        // 0..63
    const int u_col = (tid & 3) * 16;  // 0, 16, 32, 48 (2 x v4i = 32B)

    // Outer loop over K=256 in 4 chunks of 64: load sDown ONCE per k-chunk and reuse for ALL 4 streams!
    // Wait: we need full u[s] before sigmoid, so loop over s=0..3 outer, k=0..3 inner (down_act is tiny: 0.5 MB -> 100% L2/MALL resident!)
    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const __bf16* up_s = up_w + ((int64_t)s * 2048 + n_cta + u_row) * 256;
        v8f u[M_SUB][2];
        #pragma unroll
        for (int im = 0; im < M_SUB; ++im) {
            u[im][0] = {0,0,0,0,0,0,0,0};
            u[im][1] = {0,0,0,0,0,0,0,0};
        }

        #pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            int k0 = ks * 64;
            const v4i* ds0 = reinterpret_cast<const v4i*>(down_act + (int64_t)mr0 * 256 + k0 + d_col);
            v4i* dd0 = reinterpret_cast<v4i*>(&sDown[d_row0][d_col]);
            dd0[0] = ds0[0]; dd0[1] = ds0[1]; dd0[2] = ds0[2]; dd0[3] = ds0[3];
            if constexpr (BM == 256) {
                const v4i* ds1 = reinterpret_cast<const v4i*>(down_act + (int64_t)mr1 * 256 + k0 + d_col);
                v4i* dd1 = reinterpret_cast<v4i*>(&sDown[d_row0 + 128][d_col]);
                dd1[0] = ds1[0]; dd1[1] = ds1[1]; dd1[2] = ds1[2]; dd1[3] = ds1[3];
            }
            const v4i* us = reinterpret_cast<const v4i*>(up_s + k0 + u_col);
            v4i* ud = reinterpret_cast<v4i*>(&sUp[u_row][u_col]);
            ud[0] = us[0]; ud[1] = us[1];
            __syncthreads();

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                v16bf bf0 = *reinterpret_cast<const v16bf*>(&sUp[n_base + 0  + r][kk]);
                v16bf bf1 = *reinterpret_cast<const v16bf*>(&sUp[n_base + 16 + r][kk]);
                #pragma unroll
                for (int im = 0; im < M_SUB; ++im) {
                    v16bf af = *reinterpret_cast<const v16bf*>(&sDown[m_base + im * 16 + r][kk]);
                    u[im][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf0, u[im][0]);
                    u[im][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf1, u[im][1]);
                }
            }
            __syncthreads();
        }

        const int nc0 = n_cta + n_base + 0 + r;
        const int nc1 = n_cta + n_base + 16 + r;
        #pragma unroll
        for (int im = 0; im < M_SUB; ++im) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int mr = m_cta + m_base + im * 16 + e * 2 + half;
                if (mr < T) {
                    int64_t nb = ((int64_t)mr * 4 + s) * 2048;
                    float n0 = bf16_to_f32(norm_bf[nb + nc0]);
                    float n1 = bf16_to_f32(norm_bf[nb + nc1]);
                    mixed[im][0][e] += n0 * (1.0f / (1.0f + __expf(-u[im][0][e])));
                    mixed[im][1][e] += n1 * (1.0f / (1.0f + __expf(-u[im][1][e])));
                }
            }
        }
    }

    const int nc0 = n_cta + n_base + 0 + r;
    const int nc1 = n_cta + n_base + 16 + r;
    #pragma unroll
    for (int im = 0; im < M_SUB; ++im) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int mr = m_cta + m_base + im * 16 + e * 2 + half;
            if (mr < T) {
                float y0 = mixed[im][0][e] * 0.25f;
                float y1 = mixed[im][1][e] * 0.25f;
                int64_t o0 = (int64_t)mr * 2048 + nc0;
                int64_t o1 = (int64_t)mr * 2048 + nc1;
                out_f16[o0] = __float2half(y0);
                out_f16[o1] = __float2half(y1);
                if (out_f32 != nullptr) {
                    out_f32[o0] = y0;
                    out_f32[o1] = y1;
                }
                if (out_bf16 != nullptr) {
                    out_bf16[o0] = f32_to_bf16_bits(y0);
                    out_bf16[o1] = f32_to_bf16_bits(y1);
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 1)
void hc_up_collapse_bf16_wmma_kernel(
    const __bf16*   __restrict__ down_act,
    const __bf16*   __restrict__ up_w,
    const uint16_t* __restrict__ norm_bf,
    float*          __restrict__ out_f32,
    __half*         __restrict__ out_f16,
    uint16_t*       __restrict__ out_bf16,
    int T
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wm   = wid >> 1;
    const int wn   = wid & 1;
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int n_cta = blockIdx.x * 64;
    const int m_cta = blockIdx.y * 64;

    __shared__ __bf16 sDown[64][264];
    __shared__ __bf16 sUp[64][136];

    {
        int dr = tid >> 2;
        int dc = (tid & 3) * 64;
        int mr = min(m_cta + dr, T - 1);
        const v4i* src = reinterpret_cast<const v4i*>(down_act + (int64_t)mr * 256 + dc);
        v4i* dst = reinterpret_cast<v4i*>(&sDown[dr][dc]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[i] = src[i];
    }

    float mixed[2][8];
    #pragma unroll
    for (int in = 0; in < 2; ++in)
        for (int e = 0; e < 8; ++e) mixed[in][e] = 0.0f;

    const int m_base = wm * 16;
    const int n_base = wn * 32;
    const int ur = tid >> 2;
    const int uc = (tid & 3) * 32;

    #pragma unroll 1
    for (int s = 0; s < 4; ++s) {
        const __bf16* up_s = up_w + ((int64_t)s * 2048 + n_cta + ur) * 256;
        v8f u0 = {0,0,0,0,0,0,0,0};
        v8f u1 = {0,0,0,0,0,0,0,0};

        #pragma unroll 1
        for (int kh = 0; kh < 2; ++kh) {
            const v4i* src = reinterpret_cast<const v4i*>(up_s + kh * 128 + uc);
            v4i* dst = reinterpret_cast<v4i*>(&sUp[ur][uc]);
            dst[0] = src[0]; dst[1] = src[1]; dst[2] = src[2]; dst[3] = src[3];
            __syncthreads();

            int k0 = kh * 128;
            #pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                v16bf af  = *reinterpret_cast<const v16bf*>(&sDown[m_base + r][k0 + kk]);
                v16bf bf0 = *reinterpret_cast<const v16bf*>(&sUp[n_base + 0  + r][kk]);
                v16bf bf1 = *reinterpret_cast<const v16bf*>(&sUp[n_base + 16 + r][kk]);
                u0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf0, u0);
                u1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af, bf1, u1);
            }
            __syncthreads();
        }

        const int nc0 = n_cta + n_base + 0 + r;
        const int nc1 = n_cta + n_base + 16 + r;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int mr = m_cta + m_base + e * 2 + half;
            if (mr < T) {
                int64_t nb = ((int64_t)mr * 4 + s) * 2048;
                float n0 = bf16_to_f32(norm_bf[nb + nc0]);
                float n1 = bf16_to_f32(norm_bf[nb + nc1]);
                mixed[0][e] += n0 * (1.0f / (1.0f + __expf(-u0[e])));
                mixed[1][e] += n1 * (1.0f / (1.0f + __expf(-u1[e])));
            }
        }
    }

    const int nc0 = n_cta + n_base + 0 + r;
    const int nc1 = n_cta + n_base + 16 + r;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int mr = m_cta + m_base + e * 2 + half;
        if (mr < T) {
            float y0 = mixed[0][e] * 0.25f;
            float y1 = mixed[1][e] * 0.25f;
            int64_t o0 = (int64_t)mr * 2048 + nc0;
            int64_t o1 = (int64_t)mr * 2048 + nc1;
            out_f16[o0] = __float2half(y0);
            out_f16[o1] = __float2half(y1);
            if (out_f32 != nullptr) {
                out_f32[o0] = y0;
                out_f32[o1] = y1;
            }
            if (out_bf16 != nullptr) {
                out_bf16[o0] = f32_to_bf16_bits(y0);
                out_bf16[o1] = f32_to_bf16_bits(y1);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void qsa_write_paged_kv_hip_kernel(
    const __half*   __restrict__ k_f16,
    const float*    __restrict__ v_f32,
    const uint16_t* __restrict__ raw_k_bf16,
    __half*         __restrict__ kv_caches,
    uint16_t*       __restrict__ idx_caches,
    const int32_t*  __restrict__ bt_paged,
    const int32_t*  __restrict__ bt_index,
    int T, int pos0, int lid
) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int gpos = pos0 + t;
    const int lblk = gpos >> 8;
    const int boff = gpos & 255;
    const int pblk = bt_paged[lblk];
    const int iblk = bt_index[lblk];

    // kv_caches: [num_blocks, 10, 2, 256, 2, 256] fp16 -> 512 halfs per token
    const int64_t kv_base = (((int64_t)pblk * 10 + lid) * 2 * 256) * 512;
    const int64_t k_dst = kv_base + (int64_t)boff * 512;
    const int64_t v_dst = kv_base + ((int64_t)256 + boff) * 512;
    const __half* k_src = k_f16 + (int64_t)t * 512;
    const float*  v_src = v_f32 + (int64_t)t * 512;
    kv_caches[k_dst + tid]       = k_src[tid];
    kv_caches[k_dst + tid + 256] = k_src[tid + 256];
    kv_caches[v_dst + tid]       = __float2half(v_src[tid]);
    kv_caches[v_dst + tid + 256] = __float2half(v_src[tid + 256]);

    // idx_caches: [num_blocks, 10, 2, 256, 1, 128] bf16 -> 128 u16 per token
    if (tid < 128) {
        const int64_t idx_dst = (((int64_t)iblk * 10 + lid) * 2 * 256 + boff) * 128;
        idx_caches[idx_dst + tid] = raw_k_bf16[(int64_t)t * 128 + tid];
    }
}

// ---------------------------------------------------------------------------
// 6. C Entrypoints
// ---------------------------------------------------------------------------
extern "C" {

void launch_moe_route_sort_tiles(
    const void* logits, void* topk_ids, void* topk_w,
    void* counts, void* write_cursor,
    void* sorted_tok, void* sorted_w, void* inv_order,
    void* tile_exp, void* tile_off, void* tile_len, void* d_num_tiles,
    int T, int tile_bm, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(moe_topk8_count_kernel, dim3(T), dim3(256), 0, s,
        (const float*)logits, (int32_t*)topk_ids, (float*)topk_w, (int32_t*)counts, T);
    hipLaunchKernelGGL(moe_prefix_tiles_kernel, dim3(1), dim3(256), 0, s,
        (int32_t*)counts, (int32_t*)write_cursor, (int32_t*)tile_exp, (int32_t*)tile_off,
        (int32_t*)tile_len, (int32_t*)d_num_tiles, tile_bm);
    int total_routes = T * 8;
    hipLaunchKernelGGL(moe_scatter_routes_kernel, dim3((total_routes + 255) / 256), dim3(256), 0, s,
        (const int32_t*)topk_ids, (const float*)topk_w, (int32_t*)write_cursor,
        (int32_t*)sorted_tok, (float*)sorted_w, (int32_t*)inv_order, total_routes);
}

void launch_dense_q4k_f16_wmma(
    const void* X, const void* W, void* Y, int M, int N, int K, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (M >= 512 && N >= 4096) {
        dim3 g(N / 128, (M + 255) / 256);
        hipLaunchKernelGGL((dense_quant_f16_wmma_kernel<256, false>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (float*)Y, M, N, K);
    } else {
        dim3 g(N / 128, (M + 127) / 128);
        hipLaunchKernelGGL((dense_quant_f16_wmma_kernel<128, false>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (float*)Y, M, N, K);
    }
}

void launch_dense_q6k_f16_wmma(
    const void* X, const void* W, void* Y, int M, int N, int K, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (M >= 512 && N >= 4096) {
        dim3 g(N / 128, (M + 255) / 256);
        hipLaunchKernelGGL((dense_quant_f16_wmma_kernel<256, true>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (float*)Y, M, N, K);
    } else {
        dim3 g(N / 128, (M + 127) / 128);
        hipLaunchKernelGGL((dense_quant_f16_wmma_kernel<128, true>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (float*)Y, M, N, K);
    }
}

void launch_dense_q4k_gate_up_silu_f16_wmma(
    const void* X, const void* Wg, const void* Wu, void* Out,
    int M, int N, int K, void* stream
) {
    dim3 g(N / 64, (M + 127) / 128);
    hipLaunchKernelGGL(dense_q4k_gate_up_silu_f16_wmma_kernel, g, dim3(256), 0, (hipStream_t)stream,
        (const _Float16*)X, (const uint8_t*)Wg, (const uint8_t*)Wu, (__half*)Out, M, N, K);
}

void launch_moe_gate_up_q4k_f16_wmma(
    const void* X, const void* Wg, const void* Wu, void* Out,
    const void* sorted_tok, const void* tile_exp, const void* tile_off,
    const void* tile_len, const void* d_num_tiles,
    int max_tiles, int tile_bm, int N, int K, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    dim3 g(N / 64, max_tiles);
    if (tile_bm == 64) {
        hipLaunchKernelGGL((moe_gate_up_q4k_f16_wmma_kernel<64>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)Wg, (const uint8_t*)Wu, (__half*)Out,
            (const int32_t*)sorted_tok, (const int32_t*)tile_exp, (const int32_t*)tile_off,
            (const int32_t*)tile_len, (const int32_t*)d_num_tiles, N, K);
    } else {
        hipLaunchKernelGGL((moe_gate_up_q4k_f16_wmma_kernel<32>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)Wg, (const uint8_t*)Wu, (__half*)Out,
            (const int32_t*)sorted_tok, (const int32_t*)tile_exp, (const int32_t*)tile_off,
            (const int32_t*)tile_len, (const int32_t*)d_num_tiles, N, K);
    }
}

void launch_moe_down_q4k_f16_wmma(
    const void* X, const void* W, void* Out, const void* sorted_w,
    const void* tile_exp, const void* tile_off, const void* tile_len,
    const void* d_num_tiles,
    int max_tiles, int tile_bm, int M_tot, int N, int K, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    dim3 g(N / 128, max_tiles);
    if (tile_bm == 64) {
        hipLaunchKernelGGL((moe_down_quant_f16_wmma_kernel<64, false>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (__half*)Out, (const float*)sorted_w,
            (const int32_t*)tile_exp, (const int32_t*)tile_off, (const int32_t*)tile_len,
            (const int32_t*)d_num_tiles, M_tot, N, K);
    } else {
        hipLaunchKernelGGL((moe_down_quant_f16_wmma_kernel<32, false>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (__half*)Out, (const float*)sorted_w,
            (const int32_t*)tile_exp, (const int32_t*)tile_off, (const int32_t*)tile_len,
            (const int32_t*)d_num_tiles, M_tot, N, K);
    }
}

void launch_moe_down_q6k_f16_wmma(
    const void* X, const void* W, void* Out, const void* sorted_w,
    const void* tile_exp, const void* tile_off, const void* tile_len,
    const void* d_num_tiles,
    int max_tiles, int tile_bm, int M_tot, int N, int K, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    dim3 g(N / 128, max_tiles);
    if (tile_bm == 64) {
        hipLaunchKernelGGL((moe_down_quant_f16_wmma_kernel<64, true>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (__half*)Out, (const float*)sorted_w,
            (const int32_t*)tile_exp, (const int32_t*)tile_off, (const int32_t*)tile_len,
            (const int32_t*)d_num_tiles, M_tot, N, K);
    } else {
        hipLaunchKernelGGL((moe_down_quant_f16_wmma_kernel<32, true>), g, dim3(256), 0, s,
            (const _Float16*)X, (const uint8_t*)W, (__half*)Out, (const float*)sorted_w,
            (const int32_t*)tile_exp, (const int32_t*)tile_off, (const int32_t*)tile_len,
            (const int32_t*)d_num_tiles, M_tot, N, K);
    }
}

void launch_hc_inject_norm_hip(
    void* streams, const void* delta, const void* inj, const void* w, void* norm_bf,
    int T, void* stream
) {
    hipLaunchKernelGGL(hc_inject_norm_hip_kernel, dim3(4, T), dim3(128), 0, (hipStream_t)stream,
        (float*)streams, (const float*)delta, (const float*)inj, (const float*)w, (uint16_t*)norm_bf, T);
}

void launch_hc_inject_norm_bf16_hip(
    void* streams_bf, const void* delta, const void* inj, const void* w, void* norm_bf,
    int T, void* stream
) {
    hipLaunchKernelGGL(hc_inject_norm_bf16_hip_kernel, dim3(4, T), dim3(128), 0, (hipStream_t)stream,
        (uint16_t*)streams_bf, (const float*)delta, (const float*)inj, (const float*)w, (uint16_t*)norm_bf, T);
}

void launch_hc_up_collapse_bf16_wmma(
    const void* down_act, const void* up_w, const void* norm_bf,
    void* out_f32, void* out_f16, void* out_bf16, int T, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (T >= 512) {
        dim3 g(2048 / 64, (T + 255) / 256);
        hipLaunchKernelGGL((hc_up_collapse_bf16_wmma_big_kernel<256>), g, dim3(256), 0, s,
            (const __bf16*)down_act, (const __bf16*)up_w, (const uint16_t*)norm_bf,
            (float*)out_f32, (__half*)out_f16, (uint16_t*)out_bf16, T);
    } else if (T >= 128) {
        dim3 g(2048 / 64, (T + 127) / 128);
        hipLaunchKernelGGL((hc_up_collapse_bf16_wmma_big_kernel<128>), g, dim3(256), 0, s,
            (const __bf16*)down_act, (const __bf16*)up_w, (const uint16_t*)norm_bf,
            (float*)out_f32, (__half*)out_f16, (uint16_t*)out_bf16, T);
    } else {
        dim3 g(2048 / 64, (T + 63) / 64);
        hipLaunchKernelGGL(hc_up_collapse_bf16_wmma_kernel, g, dim3(256), 0, s,
            (const __bf16*)down_act, (const __bf16*)up_w, (const uint16_t*)norm_bf,
            (float*)out_f32, (__half*)out_f16, (uint16_t*)out_bf16, T);
    }
}

void launch_qsa_write_paged_kv_hip(
    const void* k_f16, const void* v_f32, const void* raw_k_bf16,
    void* kv_caches, void* idx_caches, const void* bt_paged, const void* bt_index,
    int T, int pos0, int lid, void* stream
) {
    hipLaunchKernelGGL(qsa_write_paged_kv_hip_kernel, dim3(T), dim3(256), 0, (hipStream_t)stream,
        (const __half*)k_f16, (const float*)v_f32, (const uint16_t*)raw_k_bf16,
        (__half*)kv_caches, (uint16_t*)idx_caches, (const int32_t*)bt_paged, (const int32_t*)bt_index,
        T, pos0, lid);
}

}  // extern "C"
