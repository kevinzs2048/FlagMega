// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
// Native RDNA3.5 (gfx1151) INT4-gs32 (symmetric zp=8, block=32, FP16 scale)
// DP4A multi-token (T=1..4) decode / speculative verify / MTP kernels
// + FP16 WMMA prefill kernels (0 B scratch spills across all kernels).

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cmath>

typedef int32_t v4i __attribute__((ext_vector_type(4)));
typedef float   v4f __attribute__((ext_vector_type(4)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef __bf16   bf16x16 __attribute__((ext_vector_type(16)));
typedef float    float8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ __bf16 f2bf(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    uint16_t h = uint16_t(u >> 16);
    __bf16 out;
    __builtin_memcpy(&out, &h, 2);
    return out;
}
static __device__ __forceinline__ float bf2f(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

static __device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

// Reusable 1-warp (32-lane) interleaved even/odd Q8_1 quantizer (ALL 32 lanes active for __shfl!)
static __device__ __forceinline__ void i4_warp_quant32(
    float v, int32_t* qi_dst, float* sc_dst, float* sm_dst, int lane
) {
    float amax = fabsf(v);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor(amax, s, 32));
    float sc     = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_sc)));

    int is_odd = (lane & 7) >> 2;
    int base_l = (lane & 3) * 8 + is_odd;
    int q0 = __shfl(q, base_l + 0, 32) & 0xFF;
    int q1 = __shfl(q, base_l + 2, 32) & 0xFF;
    int q2 = __shfl(q, base_l + 4, 32) & 0xFF;
    int q3 = __shfl(q, base_l + 6, 32) & 0xFF;
    if (lane < 8) {
        qi_dst[lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    int sm = q;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
    if (lane == 0) {
        *sc_dst = sc;
        *sm_dst = float(sm) * sc;
    }
}

// Ultra-fast bit-exact IEEE-754 FP16 Magic Bit-Trick INT4-gs32 -> FP16 LDS writer!
// For any q in 0..15: uint16(0x6400 | q) == FP16(1024.0 + q) EXACTLY (ULP at 1024 == 1.0)!
// Subtract 1032.0h in FP16 -> exact (q - 8), multiply by sw_h2 in FP16 -> 4.5x fewer VALU ops!
static __device__ __forceinline__ void i4_dequant32_to_lds_v4i(v4i wv, __half sw_h, _Float16* dst) {
    const __half2 c_bias = __floats2half2_rn(-1032.0f, -1032.0f);
    const __half2 sw2    = __halves2half2(sw_h, sw_h);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t u = uint32_t(wv[i]);
        __half2 h[4];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t byte = (u >> (b * 8)) & 0xFFu;
            uint32_t p = (0x6400u | (byte & 15u)) | ((0x6400u | ((byte >> 4) & 15u)) << 16);
            __half2 hp;
            __builtin_memcpy(&hp, &p, 4);
            h[b] = __hmul2(__hadd2(hp, c_bias), sw2);
        }
        *reinterpret_cast<v4i*>(dst + i * 8) = *reinterpret_cast<const v4i*>(h);
    }
}

// ---------------------------------------------------------------------------
// 1. Interleaved Even/Odd Q8_1 Quantizer for INT4-gs32 (low nibble=even, high=odd)
//    Output layout per 32-elem group g of token t:
//      qi[t, g, 0..3]: 16 even int8s (cols 0,2,4,...,30) packed into 4 int32s
//      qi[t, g, 4..7]: 16 odd  int8s (cols 1,3,5,...,31) packed into 4 int32s
//      sc[t, g]:       float scale = amax / 127.0f
//      sum32[t, g]:    float sum(q[0..31]) * sc
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(32, 8)
void i4_quant_q8_1_kernel(
    const float* __restrict__ x,      // [T, K]
    int32_t*     __restrict__ qi,     // [T, K/32 * 8]
    float*       __restrict__ sc_out, // [T, K/32]
    float*       __restrict__ sum_out,// [T, K/32]
    int T, int K
) {
    const int g    = blockIdx.x;  // 0 .. K/32 - 1
    const int t    = blockIdx.y;  // 0 .. T - 1
    const int lane = threadIdx.x; // 0..31
    if (t >= T) return;

    const int ng = K >> 5;
    float v = x[(int64_t)t * K + g * 32 + lane];
    float amax = fabsf(v);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor(amax, s, 32));
    float sc     = amax * (1.0f / 127.0f);
    float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = max(-127, min(127, __float2int_rn(v * inv_sc)));

    // Pack 4 even lanes (0,2,4,6), (8,10,12,14), (16,18,20,22), (24,26,28,30)
    // and  4 odd  lanes (1,3,5,7), (9,11,13,15), (17,19,21,23), (25,27,29,31)!
    // NOTE: All 32 lanes MUST execute __shfl unconditionally on RDNA3 (ds_bpermute reads active EXEC lanes only!)
    int is_odd = (lane & 7) >> 2;        // 0 = even, 1 = odd
    int base_l = (lane & 3) * 8 + is_odd;
    int q0 = __shfl(q, base_l + 0, 32) & 0xFF;
    int q1 = __shfl(q, base_l + 2, 32) & 0xFF;
    int q2 = __shfl(q, base_l + 4, 32) & 0xFF;
    int q3 = __shfl(q, base_l + 6, 32) & 0xFF;
    if (lane < 8) {
        qi[((int64_t)t * ng + g) * 8 + lane] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }

    int sm = q;
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
    if (lane == 0) {
        sc_out[(int64_t)t * ng + g]  = sc;
        sum_out[(int64_t)t * ng + g] = float(sm) * sc;
    }
}

// ---------------------------------------------------------------------------
// 2. INT4-gs32 Multi-Token DP4A GEMV Family (T=1..4, ZERO LDS, 100% 16-byte coalesced!)
// ---------------------------------------------------------------------------

// General K multiple of 1024 (K=6144, 10240, etc.): 1 wave (32 threads) per row, 4 rows/CTA, ZERO LDS!
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void i4_gemv_1wave_kernel(
    const int32_t* __restrict__ qi,     // [T, (K/32)*8]
    const float*   __restrict__ asc,    // [T, K/32]
    const float*   __restrict__ asum,   // [T, K/32]
    const uint8_t* __restrict__ w_q4,   // [N, K/2] (16 bytes per 32-elem group)
    const __half*  __restrict__ w_sc,   // [N, K/32]
    float*         __restrict__ out,    // [T, N]
    int T, int N, int K
) {
    const int wid  = threadIdx.x >> 5;  // 0..3 -> 4 rows/CTA
    const int lane = threadIdx.x & 31;  // 0..31
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;

    const int ng = K >> 5;
    const v4i*    w_row = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * (K >> 1));
    const __half* s_row = w_sc + (int64_t)nr * ng;

    float acc[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    #pragma unroll 1
    for (int g = lane; g < ng; g += 32) {
        v4i   wv = w_row[g];
        float sw = __half2float(s_row[g]);
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const int32_t* qp = qi + ((int64_t)t * ng + g) * 8;
                v4i ae = *reinterpret_cast<const v4i*>(qp);
                v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
                int32_t dot = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = sdot4(int32_t(uint32_t(wv[i]) & 0x0F0F0F0Fu),        ae[i], dot);
                    dot = sdot4(int32_t((uint32_t(wv[i]) >> 4) & 0x0F0F0F0Fu), ao[i], dot);
                }
                float sa = asc[(int64_t)t * ng + g];
                float sm = asum[(int64_t)t * ng + g];
                acc[t] += float(dot) * (sw * sa) - 8.0f * sw * sm;
            }
        }
    }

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

// Specialized Prefetched K=2048 (64 groups): issues BOTH v4i loads up front, hides w1 latency behind w0 DP4A,
// and hoists nibble unpacking out of the T loop (zero extra VGPRs, 4x-8x fewer VALU ops for T=4..8)!
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void i4_gemv_k2048_kernel(
    const int32_t* __restrict__ qi,     // [T, 64*8]
    const float*   __restrict__ asc,    // [T, 64]
    const float*   __restrict__ asum,   // [T, 64]
    const uint8_t* __restrict__ w_q4,   // [N, 1024]
    const __half*  __restrict__ w_sc,   // [N, 64]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= N) return;

    const v4i*    w_row = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 1024);
    const __half* s_row = w_sc + (int64_t)nr * 64;
    // Issue both 128-bit weight loads & scales simultaneously before DP4A!
    v4i   w0  = w_row[lane];
    v4i   w1  = w_row[lane + 32];
    float sw0 = __half2float(s_row[lane]);
    float sw1 = __half2float(s_row[lane + 32]);

    float acc[T_MAX];
    // Phase 0: unpack w0 ONCE and compute across all T tokens (hides w1 DRAM latency!)
    int32_t lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu);
        hi[i] = int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu);
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp0 = qi + ((int64_t)t * 64 + lane) * 8;
            v4i ae0 = *reinterpret_cast<const v4i*>(qp0);
            v4i ao0 = *reinterpret_cast<const v4i*>(qp0 + 4);
            int32_t d0 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = sdot4(lo[i], ae0[i], d0);
                d0 = sdot4(hi[i], ao0[i], d0);
            }
            acc[t] = float(d0) * (sw0 * asc[(int64_t)t * 64 + lane]) - 8.0f * sw0 * asum[(int64_t)t * 64 + lane];
        }
    }
    // Phase 1: unpack w1 ONCE (reusing lo/hi regs!) and accumulate + warp-reduce!
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu);
        hi[i] = int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu);
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp1 = qi + ((int64_t)t * 64 + lane + 32) * 8;
            v4i ae1 = *reinterpret_cast<const v4i*>(qp1);
            v4i ao1 = *reinterpret_cast<const v4i*>(qp1 + 4);
            int32_t d1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d1 = sdot4(lo[i], ae1[i], d1);
                d1 = sdot4(hi[i], ao1[i], d1);
            }
            float v = acc[t] + float(d1) * (sw1 * asc[(int64_t)t * 64 + lane + 32]) - 8.0f * sw1 * asum[(int64_t)t * 64 + lane + 32];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
            if (lane == 0) out[(int64_t)t * N + nr] = v;
        }
    }
}

// Specialized K=4096 2-rows/CTA (4-wave Split-K, 0 loop, 2x fewer L2 act reads at T>=7, bit-exact!)
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void i4_gemv_k4096_2r_kernel(
    const int32_t* __restrict__ qi,     // [T, 128*8]
    const float*   __restrict__ asc,    // [T, 128]
    const float*   __restrict__ asum,   // [T, 128]
    const uint8_t* __restrict__ w_q4,   // [N, 2048]
    const __half*  __restrict__ w_sc,   // [N, 128]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int nr0 = blockIdx.x * 2;
    if (nr0 >= N) return;
    const int nr1 = (nr0 + 1 < N) ? (nr0 + 1) : (N - 1);
    const int g = threadIdx.x, wid = g >> 5, lane = g & 31;

    v4i w0 = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr0 * 2048)[g];
    v4i w1 = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr1 * 2048)[g];
    float sw0 = __half2float(w_sc[(int64_t)nr0 * 128 + g]);
    float sw1 = __half2float(w_sc[(int64_t)nr1 * 128 + g]);
    int32_t lo0[4], hi0[4], lo1[4], hi1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo0[i] = int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu); hi0[i] = int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu);
        lo1[i] = int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu); hi1[i] = int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu);
    }

    __shared__ float sr[2][T_MAX][4];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + ((int64_t)t * 128 + g) * 8;
            v4i ae = *reinterpret_cast<const v4i*>(qp);
            v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
            float sa = asc[(int64_t)t * 128 + g], sm = asum[(int64_t)t * 128 + g];
            int32_t d0 = 0, d1 = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                d0 = sdot4(lo0[i], ae[i], d0); d0 = sdot4(hi0[i], ao[i], d0);
                d1 = sdot4(lo1[i], ae[i], d1); d1 = sdot4(hi1[i], ao[i], d1);
            }
            float v0 = float(d0) * (sw0 * sa) - 8.0f * sw0 * sm;
            float v1 = float(d1) * (sw1 * sa) - 8.0f * sw1 * sm;
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) { v0 += __shfl_xor(v0, sh, 32); v1 += __shfl_xor(v1, sh, 32); }
            if (lane == 0) { sr[0][t][wid] = v0; sr[1][t][wid] = v1; }
        }
    }
    __syncthreads();
    if (g < T) {
        out[(int64_t)g * N + nr0] = sr[0][g][0] + sr[0][g][1] + sr[0][g][2] + sr[0][g][3];
        if (nr0 + 1 < N) out[(int64_t)g * N + nr0 + 1] = sr[1][g][0] + sr[1][g][1] + sr[1][g][2] + sr[1][g][3];
    }
}

// LDS-half (8 KB LDS!) + 2 rows/warp = 16 rows/CTA for K=2048 at T>=5 (16x fewer L2 activation reads, bit-exact!)
template <int T_MAX>
__global__ __launch_bounds__(256, 2)
void i4_gemv_k2048_lds16_kernel(
    const int32_t* __restrict__ qi,     // [T, 64*8]
    const float*   __restrict__ asc,    // [T, 64]
    const float*   __restrict__ asum,   // [T, 64]
    const uint8_t* __restrict__ w_q4,   // [N, 1024]
    const __half*  __restrict__ w_sc,   // [N, 64]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int nr0  = blockIdx.x * 16 + wid * 2;

    __shared__ int32_t s_qi[T_MAX][32][8]; // 8 KB max at T=8
    __shared__ float   s_sc[T_MAX][32];
    __shared__ float   s_sm[T_MAX][32];

    for (int idx = tid; idx < T * 32; idx += 256) {
        int t = idx >> 5, g = idx & 31;
        const int32_t* qp = qi + ((int64_t)t * 64 + g) * 8;
        *reinterpret_cast<v4i*>(s_qi[t][g])     = *reinterpret_cast<const v4i*>(qp);
        *reinterpret_cast<v4i*>(s_qi[t][g] + 4) = *reinterpret_cast<const v4i*>(qp + 4);
        s_sc[t][g] = asc[(int64_t)t * 64 + g];
        s_sm[t][g] = asum[(int64_t)t * 64 + g];
    }

    v4i w0[2], w1[2];
    float sw0[2], sw1[2];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int nr = (nr0 + r < N) ? (nr0 + r) : (N - 1);
        const v4i* wr = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 1024);
        const __half* sr = w_sc + (int64_t)nr * 64;
        w0[r]  = wr[lane];
        w1[r]  = wr[lane + 32];
        sw0[r] = __half2float(sr[lane]);
        sw1[r] = __half2float(sr[lane + 32]);
    }
    __syncthreads();

    float acc[2][T_MAX];
    int32_t lo[2][4], hi[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[r][i] = int32_t(uint32_t(w0[r][i]) & 0x0F0F0F0Fu);
            hi[r][i] = int32_t((uint32_t(w0[r][i]) >> 4) & 0x0F0F0F0Fu);
        }
    }
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            v4i ae = *reinterpret_cast<const v4i*>(s_qi[t][lane]);
            v4i ao = *reinterpret_cast<const v4i*>(s_qi[t][lane] + 4);
            float sa = s_sc[t][lane], sm = s_sm[t][lane];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int32_t d = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { d = sdot4(lo[r][i], ae[i], d); d = sdot4(hi[r][i], ao[i], d); }
                acc[r][t] = float(d) * (sw0[r] * sa) - 8.0f * sw0[r] * sm;
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < T * 32; idx += 256) {
        int t = idx >> 5, g = idx & 31;
        const int32_t* qp = qi + ((int64_t)t * 64 + g + 32) * 8;
        *reinterpret_cast<v4i*>(s_qi[t][g])     = *reinterpret_cast<const v4i*>(qp);
        *reinterpret_cast<v4i*>(s_qi[t][g] + 4) = *reinterpret_cast<const v4i*>(qp + 4);
        s_sc[t][g] = asc[(int64_t)t * 64 + g + 32];
        s_sm[t][g] = asum[(int64_t)t * 64 + g + 32];
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo[r][i] = int32_t(uint32_t(w1[r][i]) & 0x0F0F0F0Fu);
            hi[r][i] = int32_t((uint32_t(w1[r][i]) >> 4) & 0x0F0F0F0Fu);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            v4i ae = *reinterpret_cast<const v4i*>(s_qi[t][lane]);
            v4i ao = *reinterpret_cast<const v4i*>(s_qi[t][lane] + 4);
            float sa = s_sc[t][lane], sm = s_sm[t][lane];
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int32_t d = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) { d = sdot4(lo[r][i], ae[i], d); d = sdot4(hi[r][i], ao[i], d); }
                float v = acc[r][t] + float(d) * (sw1[r] * sa) - 8.0f * sw1[r] * sm;
                #pragma unroll
                for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
                if (lane == 0 && nr0 + r < N) out[(int64_t)t * N + nr0 + r] = v;
            }
        }
    }
}

// Specialized 6-stage LDS-32 + 2 rows/warp = 16 rows/CTA for K=6144 at T>=5 (16x fewer L2 activation reads + weight prefetch!)
template <int T_MAX>
__global__ __launch_bounds__(256, 2)
void i4_gemv_k6144_lds16_kernel(
    const int32_t* __restrict__ qi,     // [T, 192*8]
    const float*   __restrict__ asc,    // [T, 192]
    const float*   __restrict__ asum,   // [T, 192]
    const uint8_t* __restrict__ w_q4,   // [N, 3072]
    const __half*  __restrict__ w_sc,   // [N, 192]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int nr0  = blockIdx.x * 16 + wid * 2;
    const int n0   = (nr0 < N) ? nr0 : (N - 1);
    const int n1   = (nr0 + 1 < N) ? (nr0 + 1) : (N - 1);
    const v4i*    wr0 = reinterpret_cast<const v4i*>(w_q4 + (int64_t)n0 * 3072);
    const v4i*    wr1 = reinterpret_cast<const v4i*>(w_q4 + (int64_t)n1 * 3072);
    const __half* sr0 = w_sc + (int64_t)n0 * 192;
    const __half* sr1 = w_sc + (int64_t)n1 * 192;

    __shared__ int32_t s_qi[T_MAX][32][8]; // 8 KB max at T=8
    __shared__ float   s_sc[T_MAX][32];
    __shared__ float   s_sm[T_MAX][32];

    float acc[2][T_MAX];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) acc[r][t] = 0.0f;

    v4i w_cur0 = wr0[lane], w_cur1 = wr1[lane];
    float sw_cur0 = __half2float(sr0[lane]), sw_cur1 = __half2float(sr1[lane]);

    #pragma unroll 1
    for (int c = 0; c < 6; ++c) {
        int gbase = c * 32;
        for (int idx = tid; idx < T * 32; idx += 256) {
            int t = idx >> 5, g = idx & 31;
            const int32_t* qp = qi + ((int64_t)t * 192 + gbase + g) * 8;
            *reinterpret_cast<v4i*>(s_qi[t][g])     = *reinterpret_cast<const v4i*>(qp);
            *reinterpret_cast<v4i*>(s_qi[t][g] + 4) = *reinterpret_cast<const v4i*>(qp + 4);
            s_sc[t][g] = asc[(int64_t)t * 192 + gbase + g];
            s_sm[t][g] = asum[(int64_t)t * 192 + gbase + g];
        }
        __syncthreads();

        // Prefetch next chunk's weights while computing current chunk from LDS
        v4i w_nxt0, w_nxt1;
        float sw_nxt0 = 0.0f, sw_nxt1 = 0.0f;
        if (c < 5) {
            int ng = gbase + 32 + lane;
            w_nxt0  = wr0[ng];
            w_nxt1  = wr1[ng];
            sw_nxt0 = __half2float(sr0[ng]);
            sw_nxt1 = __half2float(sr1[ng]);
        }

        int32_t lo0[4], hi0[4], lo1[4], hi1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            lo0[i] = int32_t(uint32_t(w_cur0[i]) & 0x0F0F0F0Fu);
            hi0[i] = int32_t((uint32_t(w_cur0[i]) >> 4) & 0x0F0F0F0Fu);
            lo1[i] = int32_t(uint32_t(w_cur1[i]) & 0x0F0F0F0Fu);
            hi1[i] = int32_t((uint32_t(w_cur1[i]) >> 4) & 0x0F0F0F0Fu);
        }
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            if (t < T) {
                v4i ae = *reinterpret_cast<const v4i*>(s_qi[t][lane]);
                v4i ao = *reinterpret_cast<const v4i*>(s_qi[t][lane] + 4);
                float sa = s_sc[t][lane], sm = s_sm[t][lane];
                int32_t d0 = 0, d1 = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d0 = sdot4(lo0[i], ae[i], d0); d0 = sdot4(hi0[i], ao[i], d0);
                    d1 = sdot4(lo1[i], ae[i], d1); d1 = sdot4(hi1[i], ao[i], d1);
                }
                acc[0][t] += float(d0) * (sw_cur0 * sa) - 8.0f * sw_cur0 * sm;
                acc[1][t] += float(d1) * (sw_cur1 * sa) - 8.0f * sw_cur1 * sm;
            }
        }
        if (c < 5) {
            __syncthreads();
            w_cur0 = w_nxt0; w_cur1 = w_nxt1;
            sw_cur0 = sw_nxt0; sw_cur1 = sw_nxt1;
        }
    }

    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v0 = acc[0][t], v1 = acc[1][t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) {
                v0 += __shfl_xor(v0, sh, 32);
                v1 += __shfl_xor(v1, sh, 32);
            }
            if (lane == 0) {
                if (nr0 < N)     out[(int64_t)t * N + nr0]     = v0;
                if (nr0 + 1 < N) out[(int64_t)t * N + nr0 + 1] = v1;
            }
        }
    }
}

// Specialized 4-Wave Split-K K=4096 (128 groups): 128 threads = 1 row (1 group/thread, ZERO loop, hoisted unpack!)
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void i4_gemv_k4096_kernel(
    const int32_t* __restrict__ qi,     // [T, 128*8]
    const float*   __restrict__ asc,    // [T, 128]
    const float*   __restrict__ asum,   // [T, 128]
    const uint8_t* __restrict__ w_q4,   // [N, 2048]
    const __half*  __restrict__ w_sc,   // [N, 128]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int nr   = blockIdx.x;
    if (nr >= N) return;
    const int g    = threadIdx.x; // 0..127
    const int wid  = g >> 5;      // 0..3
    const int lane = g & 31;

    v4i   wv = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 2048)[g];
    float sw = __half2float(w_sc[(int64_t)nr * 128 + g]);
    int32_t lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = int32_t(uint32_t(wv[i]) & 0x0F0F0F0Fu);
        hi[i] = int32_t((uint32_t(wv[i]) >> 4) & 0x0F0F0F0Fu);
    }

    __shared__ float sr[T_MAX][4];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + ((int64_t)t * 128 + g) * 8;
            v4i ae = *reinterpret_cast<const v4i*>(qp);
            v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
            int32_t dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = sdot4(lo[i], ae[i], dot);
                dot = sdot4(hi[i], ao[i], dot);
            }
            float val = float(dot) * (sw * asc[(int64_t)t * 128 + g]) - 8.0f * sw * asum[(int64_t)t * 128 + g];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) val += __shfl_xor(val, sh, 32);
            if (lane == 0) sr[t][wid] = val;
        }
    }
    __syncthreads();
    if (g < T) {
        out[(int64_t)g * N + nr] = sr[g][0] + sr[g][1] + sr[g][2] + sr[g][3];
    }
}

// Specialized 6-Wave Split-K K=6144 (192 groups): 192 threads = 1 row (1 group/thread, ZERO loop, hoisted unpack!)
template <int T_MAX>
__global__ __launch_bounds__(192, 2)
void i4_gemv_k6144_kernel(
    const int32_t* __restrict__ qi,     // [T, 192*8]
    const float*   __restrict__ asc,    // [T, 192]
    const float*   __restrict__ asum,   // [T, 192]
    const uint8_t* __restrict__ w_q4,   // [N, 3072]
    const __half*  __restrict__ w_sc,   // [N, 192]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int nr   = blockIdx.x;
    if (nr >= N) return;
    const int g    = threadIdx.x; // 0..191
    const int wid  = g >> 5;      // 0..5
    const int lane = g & 31;

    v4i   wv = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 3072)[g];
    float sw = __half2float(w_sc[(int64_t)nr * 192 + g]);
    int32_t lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = int32_t(uint32_t(wv[i]) & 0x0F0F0F0Fu);
        hi[i] = int32_t((uint32_t(wv[i]) >> 4) & 0x0F0F0F0Fu);
    }

    __shared__ float sr[T_MAX][6];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + ((int64_t)t * 192 + g) * 8;
            v4i ae = *reinterpret_cast<const v4i*>(qp);
            v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
            int32_t dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = sdot4(lo[i], ae[i], dot);
                dot = sdot4(hi[i], ao[i], dot);
            }
            float val = float(dot) * (sw * asc[(int64_t)t * 192 + g]) - 8.0f * sw * asum[(int64_t)t * 192 + g];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) val += __shfl_xor(val, sh, 32);
            if (lane == 0) sr[t][wid] = val;
        }
    }
    __syncthreads();
    if (g < T) {
        out[(int64_t)g * N + nr] = sr[g][0] + sr[g][1] + sr[g][2] + sr[g][3] + sr[g][4] + sr[g][5];
    }
}

// Specialized K=512 (16 groups): 16 lanes/row -> 2 rows/wave = 8 rows/CTA (128 threads), ZERO LDS!
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void i4_gemv_k512_kernel(
    const int32_t* __restrict__ qi,     // [T, 16*8]
    const float*   __restrict__ asc,    // [T, 16]
    const float*   __restrict__ asum,   // [T, 16]
    const uint8_t* __restrict__ w_q4,   // [N, 256]
    const __half*  __restrict__ w_sc,   // [N, 16]
    float*         __restrict__ out,    // [T, N]
    int T, int N
) {
    const int tid   = threadIdx.x;
    const int r_loc = tid >> 4; // 0..7
    const int g     = tid & 15; // 0..15
    const int nr    = blockIdx.x * 8 + r_loc;
    if (nr >= N) return;

    v4i   wv = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 256)[g];
    float sw = __half2float(w_sc[(int64_t)nr * 16 + g]);

    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + ((int64_t)t * 16 + g) * 8;
            v4i ae = *reinterpret_cast<const v4i*>(qp);
            v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
            int32_t dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = sdot4(int32_t(uint32_t(wv[i]) & 0x0F0F0F0Fu),        ae[i], dot);
                dot = sdot4(int32_t((uint32_t(wv[i]) >> 4) & 0x0F0F0F0Fu), ao[i], dot);
            }
            float val = float(dot) * (sw * asc[(int64_t)t * 16 + g]) - 8.0f * sw * asum[(int64_t)t * 16 + g];
            #pragma unroll
            for (int sh = 8; sh >= 1; sh >>= 1) val += __shfl_xor(val, sh, 16);
            if (g == 0) out[(int64_t)t * N + nr] = val;
        }
    }
}

// Specialized N=256, K=2048 Router GEMV: 256 CTAs x 64 threads (1 group/thread, 100% coalesced, ZERO loop!)
template <int T_MAX>
__global__ __launch_bounds__(64, 4)
void i4_router_gemv_kernel(
    const int32_t* __restrict__ qi,     // [T, 64*8]
    const float*   __restrict__ asc,    // [T, 64]
    const float*   __restrict__ asum,   // [T, 64]
    const uint8_t* __restrict__ w_q4,   // [256, 1024]
    const __half*  __restrict__ w_sc,   // [256, 64]
    float*         __restrict__ logits, // [T, 256]
    int T
) {
    const int nr   = blockIdx.x; // 0..255
    const int g    = threadIdx.x;// 0..63
    const int wid  = g >> 5;
    const int lane = g & 31;

    v4i   wv = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 1024)[g];
    float sw = __half2float(w_sc[(int64_t)nr * 64 + g]);

    __shared__ float sr[T_MAX][2];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const int32_t* qp = qi + ((int64_t)t * 64 + g) * 8;
            v4i ae = *reinterpret_cast<const v4i*>(qp);
            v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
            int32_t dot = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dot = sdot4(int32_t(uint32_t(wv[i]) & 0x0F0F0F0Fu),        ae[i], dot);
                dot = sdot4(int32_t((uint32_t(wv[i]) >> 4) & 0x0F0F0F0Fu), ao[i], dot);
            }
            float val = float(dot) * (sw * asc[(int64_t)t * 64 + g]) - 8.0f * sw * asum[(int64_t)t * 64 + g];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) val += __shfl_xor(val, sh, 32);
            if (lane == 0) sr[t][wid] = val;
        }
    }
    __syncthreads();
    if (g < T) {
        logits[(int64_t)g * 256 + nr] = sr[g][0] + sr[g][1];
    }
}

// ---------------------------------------------------------------------------
// 3. Fused INT4-gs32 Hyper-Connection (HC) Kernels (81x -> ~1.0 ms total!)
//    a) i4_hc_inject_norm_quant_kernel:
//       streams += prev_delta * prev_inj; norm = rms(streams) * w_f16 -> writes BOTH norm_f32[T, 4, 2048]
//       AND directly produces Q8_1 (qi, sc, sum32) for K=8192 in 1 SINGLE KERNEL (eliminates separate quant!)
//    b) i4_hc_down_gate_quant_kernel:
//       INT4-gs32 [260, 8192] GEMV + SiLU(x*0.25) -> down_act[T, 256] + Sigmoid(inj*0.25)*2 -> inj_out[T, 4]
//    c) i4_hc_up_collapse_kernel:
//       INT4-gs32 [8192, 256] GEMV (8 lanes/stream, 4 streams = 1 wave = ZERO LDS!) + Sigmoid(up)*norm -> mixed[T, 2048]
// ---------------------------------------------------------------------------
// Fused HC inject + BranchwiseRMSNorm + Q8_1 Quantize (eliminates 81 quant_q8_1(8192) launches!)
// grid=(4 streams, T), block=(512 = 16 warps -> each warp handles only 4 contiguous 32-elem groups!)
__global__ __launch_bounds__(512, 2)
void i4_hc_inject_norm_q8_kernel(
    float*        __restrict__ streams,  // [T, 4, 2048]
    const float*  __restrict__ delta,    // [T, 2048] or nullptr
    const float*  __restrict__ inj,      // [T, 4] or nullptr
    const __half* __restrict__ w_f16,    // [4, 2048] (already +1.0 baked in!)
    float*        __restrict__ norm_f32, // [T, 4, 2048]
    int32_t*      __restrict__ qi_8k,    // [T, 256, 8]
    float*        __restrict__ sc_8k,    // [T, 256]
    float*        __restrict__ sm_8k,    // [T, 256]
    int T
) {
    const int s     = blockIdx.x;  // 0..3
    const int tid_t = blockIdx.y;  // 0..T-1
    const int tx    = threadIdx.x; // 0..511
    const int wid   = tx >> 5;     // 0..15
    const int lane  = tx & 31;     // 0..31

    float*        sp = streams  + ((int64_t)tid_t * 4 + s) * 2048;
    const __half* wp = w_f16    + (int64_t)s * 2048;
    float*        np = norm_f32 + ((int64_t)tid_t * 4 + s) * 2048;

    float xv[4];
    float ss = 0.0f;
    if (delta != nullptr) {
        float g = inj[(int64_t)tid_t * 4 + s];
        const float* dp = delta + (int64_t)tid_t * 2048;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int col = (wid + i * 16) * 32 + lane;
            float x = sp[col] + dp[col] * g;
            sp[col] = x;
            xv[i] = x;
            ss += x * x;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int col = (wid + i * 16) * 32 + lane;
            float x = sp[col];
            xv[i] = x;
            ss += x * x;
        }
    }

    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float s_sum[16];
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 16) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int sh = 8; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
        if (lane == 0) s_sum[0] = rsqrtf(v * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();
    float inv = s_sum[0];

    const int64_t g_tok_base = (int64_t)tid_t * 256 + (int64_t)s * 64;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int g_loc = wid + i * 16; // 0..63
        int col   = g_loc * 32 + lane;
        float y   = xv[i] * inv * __half2float(wp[col]);
        np[col]   = y;
        int64_t g_idx = g_tok_base + g_loc;
        i4_warp_quant32(y, qi_8k + g_idx * 8, sc_8k + g_idx, sm_8k + g_idx, lane);
    }
}

// Legacy inject_norm kept for compatibility
// Fused HC down+inject [260 or 256, 8192] INT4-gs32 GEMV + ScaledSiLU(0.25) + Sigmoid(0.25)*2!
// grid=(N), block=(256 = 256 groups of 32 = full K=8192! ZERO loop, 100% coalesced!)
// 2-rows/CTA HC down_gate for T>=3 (2x fewer L2 activation reads, bit-exact!)
// Fused HC up+collapse [2048, 4, 128] (transposed per-col contiguous!) + in-CTA Q8_1(256) + Q8_1(2048)!
// Prefetches all 4 512B weight rows BEFORE down_act quantization (100% DRAM latency overlap!).
// grid=(64 col-groups of 32 cols = 2048), block=(256 = 8 warps)!
template <int T_MAX>
__global__ __launch_bounds__(256, 2)
void i4_hc_up_collapse_q8_kernel(
    const float*   __restrict__ down_act,  // [T, 256] fp32
    const uint8_t* __restrict__ up_q4,     // [2048, 4, 128] transposed contiguous!
    const __half*  __restrict__ up_sc,     // [2048, 4, 8] transposed contiguous!
    const float*   __restrict__ norm_f32,  // [T, 4, 2048]
    float*         __restrict__ mixed_out, // [T, 2048]
    int32_t*       __restrict__ qi_2k,     // [T, 64, 8]
    float*         __restrict__ sc_2k,     // [T, 64]
    float*         __restrict__ sm_2k,     // [T, 64]
    int T
) {
    const int cg   = blockIdx.x;  // 0..63 -> 32 contiguous cols
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 -> 8 warps
    const int lane = tid & 31;    // 0..31
    const int s    = lane >> 3;   // 0..3 (stream)
    const int g    = lane & 7;    // 0..7 (group of 32 within K=256)

    // Step 0: Issue ALL 4 contiguous 512B weight + 64B scale fetches BEFORE quantizing down_act!
    v4i   wv[4];
    float sw[4];
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        const int col = cg * 32 + wid * 4 + sub;
        wv[sub] = reinterpret_cast<const v4i*>(up_q4 + (int64_t)col * 512)[lane];
        sw[sub] = __half2float(up_sc[(int64_t)col * 32 + lane]);
    }

    // Step 1: All 8 warps quantize down_act[t, 0..255] into LDS while weights arrive from DRAM!
    __shared__ int32_t s_qi[T_MAX][8][8];
    __shared__ float   s_sc[T_MAX][8];
    __shared__ float   s_sm[T_MAX][8];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float v = down_act[(int64_t)t * 256 + wid * 32 + lane];
            i4_warp_quant32(v, s_qi[t][wid], &s_sc[t][wid], &s_sm[t][wid], lane);
        }
    }
    __syncthreads();

    // Step 2: Outer t-loop shares s_qi[t][g] across all 4 cols (4x fewer LDS loads, low VGPRs!)
    __shared__ float s_mix[T_MAX][32];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            v4i   ae = *reinterpret_cast<const v4i*>(s_qi[t][g]);
            v4i   ao = *reinterpret_cast<const v4i*>(s_qi[t][g] + 4);
            float sa = s_sc[t][g];
            float sm = s_sm[t][g];
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int c_loc = wid * 4 + sub;
                const int col   = cg * 32 + c_loc;
                int32_t dot = 0;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    dot = sdot4(int32_t(uint32_t(wv[sub][i]) & 0x0F0F0F0Fu),        ae[i], dot);
                    dot = sdot4(int32_t((uint32_t(wv[sub][i]) >> 4) & 0x0F0F0F0Fu), ao[i], dot);
                }
                float u = float(dot) * (sw[sub] * sa) - 8.0f * sw[sub] * sm;
                u += __shfl_xor(u, 4, 8);
                u += __shfl_xor(u, 2, 8);
                u += __shfl_xor(u, 1, 8);
                float contrib = (g == 0) ? (norm_f32[((int64_t)t * 4 + s) * 2048 + col] * (1.0f / (1.0f + __expf(-u)))) : 0.0f;
                contrib += __shfl_xor(contrib, 16, 32);
                contrib += __shfl_xor(contrib, 8, 32);
                if (lane == 0) {
                    float m = contrib * 0.25f;
                    mixed_out[(int64_t)t * 2048 + col] = m;
                    s_mix[t][c_loc] = m;
                }
            }
        }
    }
    __syncthreads();

    // Step 3: Warps 0..T-1 quantize the 32 contiguous cols of mixed_out into qi_2k/sc_2k/sm_2k!
    if (wid < T) {
        int64_t g_idx = (int64_t)wid * 64 + cg;
        i4_warp_quant32(s_mix[wid][lane], qi_2k + g_idx * 8, sc_2k + g_idx, sm_2k + g_idx, lane);
    }
}

// Legacy up_collapse kept for compatibility
// ---------------------------------------------------------------------------
// 4. Deduplicated INT4-gs32 MoE Kernels (T=1..4, ZERO LDS!)
//    a) i4_moe_gate_up_silu_interleaved_kernel:
//       gate_up_proj [256, 1024, 1024] with row 2*r = gate, row 2*r+1 = up!
//       1 wave/output-row, 4 rows/CTA (128 threads), ZERO LDS, reads each unique expert ONCE!
//    b) i4_moe_down_kernel:
//       down_proj [256, 2048, 256] (K=512 = 16 groups): 16 lanes/row, 8 rows/CTA (128 threads), ZERO LDS!
//    c) i4_shared_gate_up_silu_kernel:
//       mlp.gate_up_proj [1024, 64, 16] (split: 0..511=gate, 512..1023=up): 1 wave/row, 4 rows/CTA, ZERO LDS!
// ---------------------------------------------------------------------------
// Fused MoE gate_up_silu + Q8_1(512) quantizer (eliminates 40 quant_q8_1(512) launches + moe_mid global traffic!)
// grid=(16 groups of 32 rows = 512, max_u), block=(256 = 8 warps, each warp computes 4 consecutive rows!)
// Merged MoE + Shared Expert gate_up_silu (grid=(128, max_u+1), block=128):
// blockIdx.y < nu runs routed expert (interleaved gate/up), blockIdx.y == max_u runs Shared expert (split 0..511 / 512..1023)
// into out_mid[T*8 .. T*9-1] IN PARALLEL -> eliminates 40 sh_gu + 40 quant_sh launches & hides 45 MB Shared behind MoE tail!
__global__ __launch_bounds__(128, 4)
void i4_moe_gate_up_silu_with_shared_kernel(
    const int32_t* __restrict__ qi,         // [T, 64*8]
    const float*   __restrict__ asc,        // [T, 64]
    const float*   __restrict__ asum,       // [T, 64]
    const uint8_t* __restrict__ w_q4,       // [256, 1024, 1024]
    const __half*  __restrict__ w_sc,       // [256, 1024, 64]
    const uint8_t* __restrict__ sh_q4,      // [1024, 1024]
    const __half*  __restrict__ sh_sc,      // [1024, 64]
    float*         __restrict__ out_mid,    // [T*9, 512] (0..T*8-1 = MoE, T*8..T*9-1 = Shared)
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ u_toks,
    const int32_t* __restrict__ u_slots,
    const int32_t* __restrict__ d_n_unique,
    int max_u, int T
) {
    const int uid  = blockIdx.y;
    const bool is_sh = (uid == max_u);
    if (!is_sh && uid >= d_n_unique[0]) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nr   = blockIdx.x * 4 + wid;
    if (nr >= 512) return;

    const v4i* wg_row;
    const v4i* wu_row;
    const __half* sg_row;
    const __half* su_row;
    int cnt;
    if (is_sh) {
        wg_row = reinterpret_cast<const v4i*>(sh_q4 + (int64_t)nr * 1024);
        wu_row = reinterpret_cast<const v4i*>(sh_q4 + (int64_t)(nr + 512) * 1024);
        sg_row = sh_sc + (int64_t)nr * 64;
        su_row = sh_sc + (int64_t)(nr + 512) * 64;
        cnt = T;
    } else {
        int exp = u_exp[uid];
        int64_t rg = (int64_t)exp * 1024 + (int64_t)nr * 2;
        wg_row = reinterpret_cast<const v4i*>(w_q4 + rg * 1024);
        wu_row = reinterpret_cast<const v4i*>(w_q4 + (rg + 1) * 1024);
        sg_row = w_sc + rg * 64;
        su_row = w_sc + (rg + 1) * 64;
        cnt = u_cnt[uid];
    }

    // Issue all 4 128-bit weight loads simultaneously up front!
    v4i   wg0 = wg_row[lane], wg1 = wg_row[lane + 32];
    v4i   wu0 = wu_row[lane], wu1 = wu_row[lane + 32];
    float sg0 = __half2float(sg_row[lane]), sg1 = __half2float(sg_row[lane + 32]);
    float su0 = __half2float(su_row[lane]), su1 = __half2float(su_row[lane + 32]);

    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        int tok  = is_sh ? k : u_toks[uid * 8 + k];
        int slot = is_sh ? (T * 8 + k) : u_slots[uid * 8 + k];

        const int32_t* qp0 = qi + ((int64_t)tok * 64 + lane) * 8;
        v4i ae0 = *reinterpret_cast<const v4i*>(qp0), ao0 = *reinterpret_cast<const v4i*>(qp0 + 4);
        int32_t dg0 = 0, du0 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dg0 = sdot4(int32_t(uint32_t(wg0[i]) & 0x0F0F0F0Fu),        ae0[i], dg0);
            dg0 = sdot4(int32_t((uint32_t(wg0[i]) >> 4) & 0x0F0F0F0Fu), ao0[i], dg0);
            du0 = sdot4(int32_t(uint32_t(wu0[i]) & 0x0F0F0F0Fu),        ae0[i], du0);
            du0 = sdot4(int32_t((uint32_t(wu0[i]) >> 4) & 0x0F0F0F0Fu), ao0[i], du0);
        }
        float sa0 = asc[(int64_t)tok * 64 + lane], sm0 = asum[(int64_t)tok * 64 + lane];

        const int32_t* qp1 = qi + ((int64_t)tok * 64 + lane + 32) * 8;
        v4i ae1 = *reinterpret_cast<const v4i*>(qp1), ao1 = *reinterpret_cast<const v4i*>(qp1 + 4);
        int32_t dg1 = 0, du1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dg1 = sdot4(int32_t(uint32_t(wg1[i]) & 0x0F0F0F0Fu),        ae1[i], dg1);
            dg1 = sdot4(int32_t((uint32_t(wg1[i]) >> 4) & 0x0F0F0F0Fu), ao1[i], dg1);
            du1 = sdot4(int32_t(uint32_t(wu1[i]) & 0x0F0F0F0Fu),        ae1[i], du1);
            du1 = sdot4(int32_t((uint32_t(wu1[i]) >> 4) & 0x0F0F0F0Fu), ao1[i], du1);
        }
        float sa1 = asc[(int64_t)tok * 64 + lane + 32], sm1 = asum[(int64_t)tok * 64 + lane + 32];

        float vg = (float(dg0) * (sg0 * sa0) - 8.0f * sg0 * sm0)
                 + (float(dg1) * (sg1 * sa1) - 8.0f * sg1 * sm1);
        float vu = (float(du0) * (su0 * sa0) - 8.0f * su0 * sm0)
                 + (float(du1) * (su1 * sa1) - 8.0f * su1 * sm1);
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) { vg += __shfl_xor(vg, sh, 32); vu += __shfl_xor(vu, sh, 32); }
        if (lane == 0) out_mid[(int64_t)slot * 512 + nr] = (vg / (1.0f + __expf(-vg))) * vu;
    }
}

// Merged MoE + Shared Expert down_proj (grid=(256, max_u+1), block=128):
// blockIdx.y < nu runs routed expert down, blockIdx.y == max_u runs Shared down IN PARALLEL (eliminates 40 sh_dn launches!)
__global__ __launch_bounds__(128, 4)
void i4_moe_down_with_shared_kernel(
    const int32_t* __restrict__ qi,         // [T*9, 16*8]
    const float*   __restrict__ asc,        // [T*9, 16]
    const float*   __restrict__ asum,       // [T*9, 16]
    const uint8_t* __restrict__ w_q4,       // [256, 2048, 256]
    const __half*  __restrict__ w_sc,       // [256, 2048, 16]
    const uint8_t* __restrict__ sh_q4,      // [2048, 256]
    const __half*  __restrict__ sh_sc,      // [2048, 16]
    float*         __restrict__ out_routes, // [T*8, 2048]
    float*         __restrict__ out_shared, // [T, 2048]
    const int32_t* __restrict__ u_exp,
    const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ u_slots,
    const float*   __restrict__ u_weights,
    const int32_t* __restrict__ d_n_unique,
    int max_u, int T
) {
    const int uid   = blockIdx.y;
    const bool is_sh = (uid == max_u);
    if (!is_sh && uid >= d_n_unique[0]) return;
    const int tid   = threadIdx.x;
    const int r_loc = tid >> 4;
    const int g     = tid & 15;
    const int nr    = blockIdx.x * 8 + r_loc;
    if (nr >= 2048) return;

    v4i wv;
    float sw;
    int cnt;
    if (is_sh) {
        wv = reinterpret_cast<const v4i*>(sh_q4 + (int64_t)nr * 256)[g];
        sw = __half2float(sh_sc[(int64_t)nr * 16 + g]);
        cnt = T;
    } else {
        int64_t row_id = (int64_t)u_exp[uid] * 2048 + nr;
        wv = reinterpret_cast<const v4i*>(w_q4 + row_id * 256)[g];
        sw = __half2float(w_sc[row_id * 16 + g]);
        cnt = u_cnt[uid];
    }
    int32_t lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = int32_t(uint32_t(wv[i]) & 0x0F0F0F0Fu);
        hi[i] = int32_t((uint32_t(wv[i]) >> 4) & 0x0F0F0F0Fu);
    }

    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        int slot = is_sh ? (T * 8 + k) : u_slots[uid * 8 + k];
        const int32_t* qp = qi + ((int64_t)slot * 16 + g) * 8;
        v4i ae = *reinterpret_cast<const v4i*>(qp);
        v4i ao = *reinterpret_cast<const v4i*>(qp + 4);
        int32_t dot = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = sdot4(lo[i], ae[i], dot);
            dot = sdot4(hi[i], ao[i], dot);
        }
        float val = float(dot) * (sw * asc[(int64_t)slot * 16 + g]) - 8.0f * sw * asum[(int64_t)slot * 16 + g];
        #pragma unroll
        for (int sh = 8; sh >= 1; sh >>= 1) val += __shfl_xor(val, sh, 16);
        if (g == 0) {
            if (is_sh) out_shared[(int64_t)k * 2048 + nr] = val;
            else       out_routes[(int64_t)slot * 2048 + nr] = val * u_weights[uid * 8 + k];
        }
    }
}

// Fused Shared gate_up_silu + Q8_1(512) quantizer (eliminates 40 quant_q8_1(512) launches!)
// Shared expert gate_up [1024, 64, 16] (split: 0..511=gate, 512..1023=up), 1 wave/row, 4 rows/CTA, ZERO LDS!
// ---------------------------------------------------------------------------
// 5. FP16 Embed, FP8 E4M3FN Engram, GDN (with FP16 a_b_proj + conv bias + zero-copy rollback),
//    QSA (separate gate + cos/sin cache), Route Dedup, Sum8, MTP fc_emb+fc_hid, & v64k Argmax+Prob
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4)
void i4_fp16_embed_kernel(
    const int32_t* __restrict__ tok_ids, // [T]
    const __half*  __restrict__ emb_w,   // [V, 2048] fp16
    float*         __restrict__ out_f32, // [T, 4, 2048] or [T, 2048]
    int T, int replicate_4
) {
    const int t   = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 -> 8 halves/thread = 2048!
    if (t >= T) return;
    int64_t tok = int64_t(tok_ids[t]);
    v4i raw = reinterpret_cast<const v4i*>(emb_w + tok * 2048)[tid];
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
    float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
    v4f v0 = {f0.x, f0.y, f1.x, f1.y};
    v4f v1 = {f2.x, f2.y, f3.x, f3.y};
    int off = tid * 8;
    if (replicate_4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            float* dst = out_f32 + ((int64_t)t * 4 + s) * 2048 + off;
            *reinterpret_cast<v4f*>(dst)     = v0;
            *reinterpret_cast<v4f*>(dst + 4) = v1;
        }
    } else {
        float* dst = out_f32 + (int64_t)t * 2048 + off;
        *reinterpret_cast<v4f*>(dst)     = v0;
        *reinterpret_cast<v4f*>(dst + 4) = v1;
    }
}

// Exact IEEE FP8 E4M3FN -> FP32 dequantize (using 256-entry LUT in global/L1 -> bit-exact!)
__global__ __launch_bounds__(256, 4)
void i4_fp8_engram_dequant_kernel(
    const uint8_t* __restrict__ raw_fp8,  // [T, 2048]
    const float*   __restrict__ lut256,   // [256] pre-scaled by weight_scale!
    float*         __restrict__ out_f32,  // [T, 2048]
    int T
) {
    const int t   = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (t >= T || col >= 2048) return;
    out_f32[(int64_t)t * 2048 + col] = lut256[raw_fp8[(int64_t)t * 2048 + col]];
}

// Fused EngramGate (key/query RMSNorm + signed-sqrt gate + conv-input RMSNorm), grid=(4, T), block=(256)
__global__ __launch_bounds__(256, 4)
void i4_engram_gate_norm_kernel(
    const float*  __restrict__ key,       // [T, 4, 2048]
    const float*  __restrict__ streams,   // [T, 4, 2048]
    const float*  __restrict__ val,       // [T, 2048]
    const __half* __restrict__ wk,        // [4, 2048]
    const __half* __restrict__ wq,        // [4, 2048]
    const __half* __restrict__ wc,        // [4, 2048]
    float*        __restrict__ raw_out,   // [T, 4, 2048]
    float*        __restrict__ normed_out,// [T, 4, 2048]
    int T
) {
    const int s   = blockIdx.x;
    const int t   = blockIdx.y;
    const int tid = threadIdx.x; // 0..255 -> 8 elems/thread
    const int wid = tid >> 5, lane = tid & 31;
    if (t >= T) return;

    const float* kp = key     + ((int64_t)t * 4 + s) * 2048;
    const float* qp = streams + ((int64_t)t * 4 + s) * 2048;
    const float* vp = val     + (int64_t)t * 2048;
    const __half* wkp = wk + (int64_t)s * 2048;
    const __half* wqp = wq + (int64_t)s * 2048;
    const __half* wcp = wc + (int64_t)s * 2048;

    float kv[8], qv[8];
    float sk = 0.0f, sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = i * 256 + tid;
        kv[i] = kp[c]; qv[i] = qp[c];
        sk += kv[i]*kv[i]; sq += qv[i]*qv[i];
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) { sk += __shfl_xor(sk, sh, 32); sq += __shfl_xor(sq, sh, 32); }
    __shared__ float s_k[8], s_q[8];
    if (lane == 0) { s_k[wid] = sk; s_q[wid] = sq; }
    __syncthreads();
    if (wid == 0) {
        float vk = (lane < 8) ? s_k[lane] : 0.0f;
        float vq = (lane < 8) ? s_q[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) { vk += __shfl_xor(vk, sh, 32); vq += __shfl_xor(vq, sh, 32); }
        if (lane == 0) {
            s_k[0] = rsqrtf(vk * (1.0f / 2048.0f) + 1e-6f);
            s_q[0] = rsqrtf(vq * (1.0f / 2048.0f) + 1e-6f);
        }
    }
    __syncthreads();
    float ik = s_k[0], iq = s_q[0];

    float dot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = i * 256 + tid;
        float kn = kv[i] * ik * __half2float(wkp[c]);
        float qn = qv[i] * iq * __half2float(wqp[c]);
        dot += kn * qn;
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) dot += __shfl_xor(dot, sh, 32);
    if (lane == 0) s_k[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float vd = (lane < 8) ? s_k[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) vd += __shfl_xor(vd, sh, 32);
        if (lane == 0) {
            float d_sc = vd * 0.02209708691207961f; // 2048^-0.5
            float root = sqrtf(fmaxf(fabsf(d_sc), 1e-6f));
            float sgn  = (d_sc > 0.0f) ? root : ((d_sc < 0.0f) ? -root : 0.0f);
            s_k[0] = 1.0f / (1.0f + __expf(-sgn));
        }
    }
    __syncthreads();
    float gate = s_k[0];

    float rv[8], sr = 0.0f;
    float* rop = raw_out    + ((int64_t)t * 4 + s) * 2048;
    float* nop = normed_out + ((int64_t)t * 4 + s) * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = i * 256 + tid;
        rv[i] = gate * vp[c];
        rop[c] = rv[i];
        sr += rv[i] * rv[i];
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) sr += __shfl_xor(sr, sh, 32);
    if (lane == 0) s_k[wid] = sr;
    __syncthreads();
    if (wid == 0) {
        float vr = (lane < 8) ? s_k[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) vr += __shfl_xor(vr, sh, 32);
        if (lane == 0) s_k[0] = rsqrtf(vr * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();
    float ir = s_k[0];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int c = i * 256 + tid;
        nop[c] = rv[i] * ir * __half2float(wcp[c]);
    }
}

// Fused deferred-commit PLE dilation=3 conv1d + add (zero-copy rollback!)
__global__ __launch_bounds__(256, 4)
void i4_ple_conv_commit_verify_kernel(
    float*         __restrict__ streams,   // [T, 8192]
    const float*   __restrict__ raw,       // [T, 8192]
    const float*   __restrict__ normed,    // [T, 8192]
    float*         __restrict__ hist,      // [9, 8192]
    float*         __restrict__ hist_prev, // [4, 8192]
    const int32_t* __restrict__ d_prev_n,  // [1]
    const float*   __restrict__ cw,        // [8192, 4]
    int T, int commit_now
) {
    const int ch = blockIdx.x * 256 + threadIdx.x;
    if (ch >= 8192) return;
    float h[17];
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

// Fused GDN deferred-commit conv1d (with optional bias!) + SiLU + Q/K L2 norm for T=1..4!
__global__ __launch_bounds__(128, 4)
void i4_gdn_conv_qk_commit_verify_kernel(
    const float*   __restrict__ qkvz,       // [T, 12288]
    float*         __restrict__ conv_state, // [3, 8192]
    float*         __restrict__ conv_hist,  // [4, 8192]
    const int32_t* __restrict__ d_prev_n,   // [1]
    const float*   __restrict__ cw,         // [8192, 4]
    const float*   __restrict__ cb,         // [8192] or nullptr
    float*         __restrict__ q_out,      // [T, 16, 128]
    float*         __restrict__ k_out,      // [T, 16, 128]
    float*         __restrict__ v_out,      // [T, 32, 128]
    int T, int commit_now
) {
    const int head = blockIdx.x;
    const int d    = threadIdx.x;
    const int ch   = head * 128 + d;

    float c0 = conv_state[0 * 8192 + ch];
    float c1 = conv_state[1 * 8192 + ch];
    float c2 = conv_state[2 * 8192 + ch];

    int n_prev = (d_prev_n != nullptr) ? d_prev_n[0] : 0;
    if (n_prev > 0) {
        for (int t = 0; t < n_prev; ++t) {
            float xn = conv_hist[(int64_t)t * 8192 + ch];
            c0 = c1; c1 = c2; c2 = xn;
        }
        conv_state[0 * 8192 + ch] = c0;
        conv_state[1 * 8192 + ch] = c1;
        conv_state[2 * 8192 + ch] = c2;
    }

    v4f wv = *reinterpret_cast<const v4f*>(cw + (int64_t)ch * 4);
    float bv = (cb != nullptr) ? cb[ch] : 0.0f;
    const int wid = d >> 5, lane = d & 31;
    __shared__ float s_red[4];

    for (int t = 0; t < T; ++t) {
        float x3 = qkvz[(int64_t)t * 12288 + ch];
        if (!commit_now && conv_hist != nullptr) conv_hist[(int64_t)t * 8192 + ch] = x3;
        float y = c0 * wv[0] + c1 * wv[1] + c2 * wv[2] + x3 * wv[3] + bv;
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
        conv_state[0 * 8192 + ch] = c0;
        conv_state[1 * 8192 + ch] = c1;
        conv_state[2 * 8192 + ch] = c2;
    }
}

// Fused FP16 a_b_proj [64, 2048] (0..31=a, 32..63=b) + beta + g for T=1..4!
template <int T_MAX>
__global__ __launch_bounds__(256, 4)
void i4_gdn_ab_beta_g_fp16_kernel(
    const float*  __restrict__ x,       // [T, 2048]
    const __half* __restrict__ w_ab_t,  // [64, 2048] fp16 (0..31=a, 32..63=b)
    const float*  __restrict__ A_log,   // [32]
    const float*  __restrict__ dt_bias, // [32]
    float*        __restrict__ beta,    // [T, 32]
    float*        __restrict__ g_out,   // [T, 32]
    int T
) {
    const int h    = blockIdx.x;  // 0..31
    const int tid  = threadIdx.x; // 0..255 -> 8 elems
    const int wid  = tid >> 5, lane = tid & 31;

    v4i wa_p = reinterpret_cast<const v4i*>(w_ab_t + (int64_t)h * 2048)[tid];
    v4i wb_p = reinterpret_cast<const v4i*>(w_ab_t + (int64_t)(h + 32) * 2048)[tid];
    const __half2* ha = reinterpret_cast<const __half2*>(&wa_p);
    const __half2* hb = reinterpret_cast<const __half2*>(&wb_p);
    float wa[8], wb[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __half22float2(ha[i]), fb = __half22float2(hb[i]);
        wa[i*2+0] = fa.x; wa[i*2+1] = fa.y;
        wb[i*2+0] = fb.x; wb[i*2+1] = fb.y;
    }

    float aa[T_MAX], ab[T_MAX];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float* xp = x + (int64_t)t * 2048 + tid * 8;
            v4f x0 = *reinterpret_cast<const v4f*>(xp), x1 = *reinterpret_cast<const v4f*>(xp + 4);
            aa[t] = x0[0]*wa[0]+x0[1]*wa[1]+x0[2]*wa[2]+x0[3]*wa[3] + x1[0]*wa[4]+x1[1]*wa[5]+x1[2]*wa[6]+x1[3]*wa[7];
            ab[t] = x0[0]*wb[0]+x0[1]*wb[1]+x0[2]*wb[2]+x0[3]*wb[3] + x1[0]*wb[4]+x1[1]*wb[5]+x1[2]*wb[6]+x1[3]*wb[7];
        }
    }

    __shared__ float sa[T_MAX][8], sb[T_MAX][8];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) {
        if (t < T) {
            float va = aa[t], vb = ab[t];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) { va += __shfl_xor(va, sh, 32); vb += __shfl_xor(vb, sh, 32); }
            if (lane == 0) { sa[t][wid] = va; sb[t][wid] = vb; }
        }
    }
    __syncthreads();
    if (wid == 0 && lane < T) {
        float a_raw = sa[lane][0]+sa[lane][1]+sa[lane][2]+sa[lane][3]+sa[lane][4]+sa[lane][5]+sa[lane][6]+sa[lane][7];
        float b_raw = sb[lane][0]+sb[lane][1]+sb[lane][2]+sb[lane][3]+sb[lane][4]+sb[lane][5]+sb[lane][6]+sb[lane][7];
        beta[lane * 32 + h] = 1.0f / (1.0f + __expf(-b_raw));
        float xv = a_raw + dt_bias[h];
        float sp = (xv > 20.0f) ? xv : __logf(1.0f + __expf(xv));
        g_out[lane * 32 + h] = -__expf(A_log[h]) * sp;
    }
}

// Zero-copy deferred-commit + T-step verify GDN recurrent kernel (37 VGPRs, 0 B spill!)
__global__ __launch_bounds__(128, 4)
void i4_gdn_commit_verify_kernel(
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
    const int kh   = h >> 1;
    const int v0   = vb * 8 + wid * 2;
    const int v1   = v0 + 1;
    const int k0   = lane * 4;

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
        for (int sh = 16; sh >= 1; sh >>= 1) { r0 += __shfl_xor(r0, sh, 32); r1 += __shfl_xor(r1, sh, 32); }
        float dv0 = (vp[v0] - r0) * b;
        float dv1 = (vp[v1] - r1) * b;
        s0[0] += dv0 * kv[0]; s0[1] += dv0 * kv[1]; s0[2] += dv0 * kv[2]; s0[3] += dv0 * kv[3];
        s1[0] += dv1 * kv[0]; s1[1] += dv1 * kv[1]; s1[2] += dv1 * kv[2]; s1[3] += dv1 * kv[3];
        if (want_out) {
            v4f qv = *reinterpret_cast<const v4f*>(qp + k0);
            float a0 = s0[0]*qv[0] + s0[1]*qv[1] + s0[2]*qv[2] + s0[3]*qv[3];
            float a1 = s1[0]*qv[0] + s1[1]*qv[1] + s1[2]*qv[2] + s1[3]*qv[3];
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) { a0 += __shfl_xor(a0, sh, 32); a1 += __shfl_xor(a1, sh, 32); }
            o0 = a0; o1 = a1;
        }
    };

    int n_prev = (d_prev_n != nullptr) ? d_prev_n[0] : 0;
    if (n_prev > 0) {
        for (int t = 0; t < n_prev; ++t) {
            float d0, d1;
            apply_step(
                k_prev + ((int64_t)t * 16 + kh) * 128, v_prev + ((int64_t)t * 32 + h) * 128,
                beta_prev[t * 32 + h], __expf(g_prev[t * 32 + h]), false, nullptr, d0, d1
            );
        }
        *reinterpret_cast<v4f*>(sp0) = s0;
        *reinterpret_cast<v4f*>(sp1) = s1;
    }

    for (int t = 0; t < T; ++t) {
        float o0 = 0.0f, o1 = 0.0f;
        apply_step(
            k_cur + ((int64_t)t * 16 + kh) * 128, v_cur + ((int64_t)t * 32 + h) * 128,
            beta_cur[t * 32 + h], __expf(g_cur[t * 32 + h]),
            true, q_cur + ((int64_t)t * 16 + kh) * 128, o0, o1
        );
        if (lane == 0) {
            float* op = core_out + ((int64_t)t * 32 + h) * 128;
            op[v0] = o0; op[v1] = o1;
        }
    }
    if (commit_now) {
        *reinterpret_cast<v4f*>(sp0) = s0;
        *reinterpret_cast<v4f*>(sp1) = s1;
    }
}

// Fused GDN out_norm_gate + Q8_1(4096) quantizer (eliminates 30 quant_q8_1(4096) launches!)
__global__ __launch_bounds__(128, 4)
void i4_gdn_out_norm_gate_q8_kernel(
    const float*  __restrict__ core,    // [T, 32, 128]
    const float*  __restrict__ qkvz,    // [T, 12288]
    const __half* __restrict__ norm_w,  // [128] fp16
    int32_t*      __restrict__ qi_4k,   // [T, 128, 8]
    float*        __restrict__ sc_4k,   // [T, 128]
    float*        __restrict__ sm_4k,   // [T, 128]
    int T
) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    float x = core[((int64_t)t * 32 + h) * 128 + d];
    float ss = x * x;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[4];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sr[lane] : 0.0f;
        s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
        if (lane == 0) sr[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();
    float z = qkvz[(int64_t)t * 12288 + 8192 + h * 128 + d];
    float y = x * sr[0] * __half2float(norm_w[d]) * (1.0f / (1.0f + __expf(-z)));
    int64_t g_idx = (int64_t)t * 128 + h * 4 + wid;
    i4_warp_quant32(y, qi_4k + g_idx * 8, sc_4k + g_idx, sm_4k + g_idx, lane);
}

// QSA fused norm + partial RoPE (first 64 dims) + direct dense K/V cache write from qkv_proj [T, 5120]!
// grid=(18 heads: 0..15=Q, 16..17=K, T), block=(256)
__global__ __launch_bounds__(256, 4)
void i4_qsa_norm_rope_write_kv_kernel(
    const float*   __restrict__ qkv,       // [T, 5120] = [Q(4096), K(512), V(512)]
    const __half*  __restrict__ q_norm_w,  // [256] fp16
    const __half*  __restrict__ k_norm_w,  // [256] fp16
    const __half*  __restrict__ cos_cache, // [max_len, 32] fp16
    const __half*  __restrict__ sin_cache, // [max_len, 32] fp16
    __half*        __restrict__ q_out_f16, // [T, 16, 256]
    __half*        __restrict__ k_cache,   // [max_seq, 2, 256]
    __half*        __restrict__ v_cache,   // [max_seq, 2, 256]
    const int32_t* __restrict__ d_pos0,    // [1]
    int T, int qkv_stride
) {
    const int hb   = blockIdx.x;  // 0..15 = Q, 16..17 = K (+ write V!)
    const int t    = blockIdx.y;
    const int d    = threadIdx.x; // 0..255
    const int wid  = d >> 5, lane = d & 31;
    const int pos  = d_pos0[0] + t;
    const bool is_k = (hb >= 16);
    const int h = is_k ? (hb - 16) : hb;

    const float*  xp = qkv + (int64_t)t * qkv_stride + (is_k ? (4096 + h * 256) : (h * 256));
    const __half* wp = is_k ? k_norm_w : q_norm_w;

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
    float y = xv * inv * __half2float(wp[d]);

    __half* op = is_k ? (k_cache + ((int64_t)pos * 2 + h) * 256)
                      : (q_out_f16 + ((int64_t)t * 16 + h) * 256);
    if (d < 32) {
        float y2 = xp[d + 32] * inv * __half2float(wp[d + 32]);
        float cs = __half2float(cos_cache[(int64_t)pos * 32 + d]);
        float sn = __half2float(sin_cache[(int64_t)pos * 32 + d]);
        op[d]      = __float2half(y * cs - y2 * sn);
        op[d + 32] = __float2half(y2 * cs + y * sn);
    } else if (d >= 64) {
        op[d] = __float2half(y);
    }
    if (is_k) {
        float vv = qkv[(int64_t)t * qkv_stride + 4608 + h * 256 + d];
        v_cache[((int64_t)pos * 2 + h) * 256 + d] = __float2half(vv);
    }
}

// 8-Way Split-KV FlashDecoding + Fused Sigmoid Gate + Direct Q8_1(4096) Quantizer!
// grid=(16 Q-heads, T), block=(256 = 8 warps): 8x Split-KV parallelism + eliminates 10x quant_q8_1(4096)!
__global__ __launch_bounds__(256, 2)
void i4_qsa_attn_gate_q8_dpos_kernel(
    const __half*  __restrict__ q_f16,     // [T, 16, 256]
    const __half*  __restrict__ k_cache,   // [max_seq, 2, 256]
    const __half*  __restrict__ v_cache,   // [max_seq, 2, 256]
    const float*   __restrict__ gate_f32,  // [T, gate_stride]
    int32_t*       __restrict__ qi_4k,     // [T, 128, 8]
    float*         __restrict__ sc_4k,     // [T, 128]
    float*         __restrict__ sm_4k,     // [T, 128]
    const int32_t* __restrict__ d_pos0,    // [1]
    int gate_stride, int gate_off
) {
    const int hq   = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 (8 KV splits!)
    const int lane = tid & 31;    // 0..31 (8 dims/lane = 256!)
    const int d0   = lane * 8;
    const int hkv  = hq >> 3;
    const int kv_len = d_pos0[0] + t + 1;
    const float scale = 0.0625f;

    v4i q_raw = *reinterpret_cast<const v4i*>(q_f16 + ((int64_t)t * 16 + hq) * 256 + d0);
    const __half2* qh2 = reinterpret_cast<const __half2*>(&q_raw);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(qh2[i]);
        qv[i*2+0] = f.x * scale; qv[i*2+1] = f.y * scale;
    }

    float m_i = -1e30f, l_i = 0.0f;
    float acc[8] = {0,0,0,0,0,0,0,0};

    #pragma unroll 1
    for (int p = wid; p < kv_len; p += 8) {
        int64_t base = (int64_t)p * 512 + hkv * 256 + d0;
        v4i k_raw = *reinterpret_cast<const v4i*>(k_cache + base);
        v4i v_raw = *reinterpret_cast<const v4i*>(v_cache + base);
        const __half2* kh2 = reinterpret_cast<const __half2*>(&k_raw);
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 kf = __half22float2(kh2[i]);
            dot += qv[i*2+0] * kf.x + qv[i*2+1] * kf.y;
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
            acc[i*2+0] = acc[i*2+0] * alpha + prob * vf.x;
            acc[i*2+1] = acc[i*2+1] * alpha + prob * vf.y;
        }
    }

    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][264]; // padded to avoid bank conflicts
    if (lane == 0) { s_m[wid] = m_i; s_l[wid] = l_i; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_acc[wid][d0 + i] = acc[i];
    __syncthreads();

    // Warp `wid` owns contiguous 32-element group d = wid * 32 + lane -> direct Q8_1 quantize!
    const int d = wid * 32 + lane;
    float m_all = -1e30f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);

    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        float lw = s_l[w];
        if (lw > 0.0f) {
            float fac = __expf(s_m[w] - m_all);
            num += s_acc[w][d] * fac;
            den += lw * fac;
        }
    }
    float gval = gate_f32[(int64_t)t * gate_stride + gate_off + hq * 256 + d];
    float y = (num / fmaxf(den, 1e-20f)) / (1.0f + __expf(-gval));
    int64_t g_idx = (int64_t)t * 128 + hq * 8 + wid;
    i4_warp_quant32(y, qi_4k + g_idx * 8, sc_4k + g_idx, sm_4k + g_idx, lane);
}

// 1-Wave Vectorized Causal Attention + Fused Separate Sigmoid Gate!
// grid=(16 Q-heads, T), block=(32 = 1 wave, 8 dims/lane = 16-byte v4i loads! ZERO LDS, ZERO __syncthreads()!)
// 100%-Parallel 2-Barrier Softmax + Top-8 + Expert Dedup for ALL T=1..8!
// Phase 1: 1 warp per token (all T tokens in parallel, ZERO barriers, exact same 32-lane tree for T=1 and T=2..8 -> bit-exact!)
// Phase 2: 256 threads (1 thread/expert) parallel ballot+popcount dedup (eliminates 168 barriers & serial O(T*8*nu) scan!).
__global__ __launch_bounds__(256, 4)
void i4_moe_route_dedup_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ u_exp,
    int32_t*     __restrict__ u_cnt,
    int32_t*     __restrict__ u_toks,
    int32_t*     __restrict__ u_slots,
    float*       __restrict__ u_w,
    int32_t*     __restrict__ d_n_unique,
    int T
) {
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7 -> 1 warp per token t = wid!
    const int lane = tid & 31;    // 0..31 -> 8 experts/lane = 256 experts!

    __shared__ int32_t s_top_e[64];
    __shared__ float   s_top_w[64];
    __shared__ int32_t s_wcnt[8];

    // Phase 1: Parallel warp-per-token softmax + lazy-rescan top-8 (ZERO barriers!)
    if (wid < T) {
        const float* row = logits + (int64_t)wid * 256;
        float4 f0 = *reinterpret_cast<const float4*>(row + lane * 4);
        float4 f1 = *reinterpret_cast<const float4*>(row + 128 + lane * 4);
        float v[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
        int32_t id[8] = {
            lane * 4, lane * 4 + 1, lane * 4 + 2, lane * 4 + 3,
            128 + lane * 4, 128 + lane * 4 + 1, 128 + lane * 4 + 2, 128 + lane * 4 + 3
        };

        float mx = v[0];
        #pragma unroll
        for (int j = 1; j < 8; ++j) mx = fmaxf(mx, v[j]);
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 32));

        float sm = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) { v[j] = __expf(v[j] - mx); sm += v[j]; }
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
        float inv_sm = 1.0f / sm;

        float tv = -2.0f; int32_t ti = 256; int tj = -1;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] *= inv_sm;
            if (v[j] > tv || (v[j] == tv && id[j] < ti)) { tv = v[j]; ti = id[j]; tj = j; }
        }

        float ws = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float bv = tv; int32_t bi = ti;
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) {
                float ov = __shfl_xor(bv, s, 32); int32_t oi = __shfl_xor(bi, s, 32);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { s_top_e[wid * 8 + k] = bi; s_top_w[wid * 8 + k] = bv; }
            ws += bv;
            if (ti == bi && tj >= 0) {
                v[tj] = -2.0f;
                tv = -2.0f; ti = 256; tj = -1;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (v[j] > tv || (v[j] == tv && id[j] < ti)) { tv = v[j]; ti = id[j]; tj = j; }
                }
            }
        }
        if (lane < 8) s_top_w[wid * 8 + lane] /= ws;
    }
    __syncthreads();

    if (T == 1) {
        if (tid < 8) {
            u_exp[tid]       = s_top_e[tid];
            u_cnt[tid]       = 1;
            u_toks[tid * 8]  = 0;
            u_slots[tid * 8] = tid;
            u_w[tid * 8]     = s_top_w[tid];
            if (tid == 0) d_n_unique[0] = 8;
        }
        return;
    }

    // Phase 2: 256 threads (1 thread/expert) parallel dedup with warp ballot + popcount!
    const int n_slots = T * 8;
    int cnt = 0;
    int32_t my_toks[8], my_slots[8];
    float   my_ws[8];
    #pragma unroll 1
    for (int idx = 0; idx < n_slots; ++idx) {
        if (s_top_e[idx] == tid) {
            my_toks[cnt]  = idx >> 3;
            my_slots[cnt] = idx;
            my_ws[cnt]    = s_top_w[idx];
            ++cnt;
        }
    }
    uint64_t mask = __ballot(cnt > 0);
    int in_warp = __popcll(mask & ((1ULL << lane) - 1ULL));
    if (lane == 0) s_wcnt[wid] = __popcll(mask);
    __syncthreads();

    if (tid == 0) {
        d_n_unique[0] = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3]
                      + s_wcnt[4] + s_wcnt[5] + s_wcnt[6] + s_wcnt[7];
    }
    if (cnt > 0) {
        int base = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < wid) base += s_wcnt[w];
        int uid = base + in_warp;
        u_exp[uid] = tid;
        u_cnt[uid] = cnt;
        for (int k = 0; k < cnt; ++k) {
            u_toks[uid * 8 + k]  = my_toks[k];
            u_slots[uid * 8 + k] = my_slots[k];
            u_w[uid * 8 + k]     = my_ws[k];
        }
    }
}

// Compute 4-HC-stream mean [T, 2048] fp16 into tap_dst[t, tap_idx * 2048 + col] for DFlash2 taps!
__global__ __launch_bounds__(256, 4)
void i4_streams_mean4_tap_kernel(
    const float* __restrict__ streams, // [T, 4, 2048]
    __half*      __restrict__ tap_dst, // [T, n_taps * 2048] fp16
    int T, int tap_idx, int n_taps
) {
    const int col = blockIdx.x * 256 + threadIdx.x;
    const int t   = blockIdx.y;
    if (col >= 2048 || t >= T) return;
    const float* sp = streams + (int64_t)t * 8192 + col;
    float m = (sp[0] + sp[2048] + sp[4096] + sp[6144]) * 0.25f;
    tap_dst[(int64_t)t * (n_taps * 2048) + tap_idx * 2048 + col] = __float2half(m);
}

// Multi-CTA 8-route sum + shared_down * sigmoid(x @ sg_w), grid=(8, T), block=(256)
__global__ __launch_bounds__(256, 4)
void i4_moe_sum8_shared_kernel(
    const float* __restrict__ routes,  // [T*8, 2048]
    const float* __restrict__ sh_down, // [T, 2048]
    const float* __restrict__ x,       // [T, 2048]
    const float* __restrict__ sg_w,    // [2048] (pre-dequantized FP32)
    float*       __restrict__ out,     // [T, 2048]
    int T
) {
    const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const v4f* xp = reinterpret_cast<const v4f*>(x + (int64_t)t * 2048);
    const v4f* wp = reinterpret_cast<const v4f*>(sg_w);
    v4f x0 = xp[tid], x1 = xp[tid + 256], w0 = wp[tid], w1 = wp[tid + 256];
    float d_sg = x0[0]*w0[0]+x0[1]*w0[1]+x0[2]*w0[2]+x0[3]*w0[3]
               + x1[0]*w1[0]+x1[1]*w1[1]+x1[2]*w1[2]+x1[3]*w1[3];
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
    float acc = rb[0*2048]+rb[1*2048]+rb[2*2048]+rb[3*2048]+rb[4*2048]+rb[5*2048]+rb[6*2048]+rb[7*2048];
    out[(int64_t)t * 2048 + c] = acc + sh_down[(int64_t)t * 2048 + c] * sg;
}

__global__ __launch_bounds__(256, 4)
void i4_hyper_inject_only_kernel(float* __restrict__ streams, const float* __restrict__ delta, const float* __restrict__ inj, int T) {
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    float g = inj[(int64_t)t * 4 + s];
    float* sp = streams + ((int64_t)t * 4 + s) * 2048;
    const float* dp = delta + (int64_t)t * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { int c = i * 256 + tid; sp[c] += dp[c] * g; }
}

// MTP pre_fc_norm_embedding [2048] + pre_fc_norm_hidden [8192] (single 8192-dim RMSNorm!) -> out_5x [5, 2048]
// grid=(2: 0=emb[2048], 1=h_prev[8192]), block=(256)
__global__ __launch_bounds__(256, 4)
void i4_mtp_pre_fc_norm_kernel(
    const float*  __restrict__ e_raw,    // [2048]
    const float*  __restrict__ h_prev,   // [8192]
    const __half* __restrict__ enorm_w,  // [2048] fp16
    const __half* __restrict__ hnorm_w,  // [8192] fp16
    float*        __restrict__ out_5x,   // [5, 2048] (row 0=e_norm, rows 1..4=h_norm)
    int _unused
) {
    const int b   = blockIdx.x; // 0=emb(2048), 1=hidden(8192)
    const int tx  = threadIdx.x;
    const int wid = tx >> 5, lane = tx & 31;
    const float*  src = (b == 0) ? e_raw   : h_prev;
    const __half* wp  = (b == 0) ? enorm_w : hnorm_w;
    float*        dst = (b == 0) ? out_5x  : (out_5x + 2048);
    const int n_vec4  = (b == 0) ? 2 : 8; // 256*4*2=2048 or 256*4*8=8192
    const float inv_d = (b == 0) ? (1.0f / 2048.0f) : (1.0f / 8192.0f);

    float ss = 0.0f;
    for (int i = 0; i < n_vec4; ++i) {
        int off = (i * 256 + tx) * 4;
        v4f xv = *reinterpret_cast<const v4f*>(src + off);
        ss += xv[0]*xv[0] + xv[1]*xv[1] + xv[2]*xv[2] + xv[3]*xv[3];
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[8];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sr[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
        if (lane == 0) sr[0] = rsqrtf(v * inv_d + 1e-6f);
    }
    __syncthreads();
    float inv = sr[0];
    for (int i = 0; i < n_vec4; ++i) {
        int off = (i * 256 + tx) * 4;
        v4f xv = *reinterpret_cast<const v4f*>(src + off);
        const __half2* wh = reinterpret_cast<const __half2*>(wp + off);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        v4f ov = {xv[0]*inv*w0.x, xv[1]*inv*w0.y, xv[2]*inv*w1.x, xv[3]*inv*w1.y};
        *reinterpret_cast<v4f*>(dst + off) = ov;
    }
}

// Broadcast-add e_proj [2048] onto h_proj [4, 2048] -> mtp_streams [4, 2048]
__global__ __launch_bounds__(256, 4)
void i4_mtp_add_eh_kernel(const float* __restrict__ e_proj, float* __restrict__ h_proj) {
    const int s = blockIdx.x, tid = threadIdx.x;
    float* hp = h_proj + (int64_t)s * 2048;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { int c = i * 256 + tid; hp[c] += e_proj[c]; }
}

// 2-stage Argmax (+ optional exact softmax probability & d2t vocab remap for v64k draft head!)
__global__ void i4_argmax_stage1_kernel(
    const float* __restrict__ logits, float* __restrict__ p_val, int32_t* __restrict__ p_idx, int V
) {
    const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    const float* row = logits + (int64_t)t * V;
    float bv = -1e30f; int bi = 0;
    for (int i = blk * 256 + tid; i < V; i += 256 * 256) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor(bv, s, 32); int oi = __shfl_xor(bi, s, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? sv[lane] : -1e30f; int wi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) {
            float ov = __shfl_xor(wv, s, 32); int oi = __shfl_xor(wi, s, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { p_val[t * 256 + blk] = wv; p_idx[t * 256 + blk] = wi; }
    }
}

__global__ void i4_argmax_stage2_kernel(
    const float* __restrict__ p_val, const int32_t* __restrict__ p_idx,
    const int64_t* __restrict__ d2t, int32_t* __restrict__ out_tok, float* __restrict__ out_max
) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31;
    float bv = p_val[t * 256 + tid]; int bi = p_idx[t * 256 + tid];
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) {
        float ov = __shfl_xor(bv, s, 32); int oi = __shfl_xor(bi, s, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    __shared__ float sv[8]; __shared__ int32_t si[8];
    if (lane == 0) { sv[wid] = bv; si[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? sv[lane] : -1e30f; int wi = (lane < 8) ? si[lane] : 0;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) {
            float ov = __shfl_xor(wv, s, 32); int oi = __shfl_xor(wi, s, 32);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) {
            out_tok[t] = (d2t != nullptr) ? int32_t(d2t[wi]) : wi;
            if (out_max != nullptr) out_max[t] = wv;
        }
    }
}

// Compute exact top-1 softmax probability over v64k logits (1-pass sum_exp -> prob = 1 / sum(exp(l - max)))
__global__ void i4_top1_prob_stage1_kernel(
    const float* __restrict__ logits, const float* __restrict__ d_max, float* __restrict__ p_sum, int V
) {
    const int blk = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float mx = d_max[0];
    float sm = 0.0f;
    for (int i = blk * 256 + tid; i < V; i += 256 * 256) sm += __expf(logits[i] - mx);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
    __shared__ float ss[8];
    if (lane == 0) ss[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor(v, s, 32);
        if (lane == 0) p_sum[blk] = v;
    }
}

__global__ void i4_top1_prob_stage2_kernel(const float* __restrict__ p_sum, float* __restrict__ out_prob) {
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    float sm = p_sum[tid];
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) sm += __shfl_xor(sm, s, 32);
    __shared__ float ss[8];
    if (lane == 0) ss[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? ss[lane] : 0.0f;
        #pragma unroll
        for (int s = 4; s >= 1; s >>= 1) v += __shfl_xor(v, s, 32);
        if (lane == 0) out_prob[0] = 1.0f / fmaxf(v, 1.0f);
    }
}

// ---------------------------------------------------------------------------
// 6. Native RDNA3.5 FP16 WMMA Prefill Kernels for INT4-gs32 (0 B spills!)
//    a) i4_wmma_dense_gemm_kernel<BM=128, BN=128, BK=64> (software-pipelined!)
//    b) i4_wmma_moe_gate_up_interleaved_kernel<BM=32/64, BN=64>
//    c) i4_wmma_moe_down_kernel<BM=32/64, BN=128>
// ---------------------------------------------------------------------------
static __device__ __forceinline__ float8 wmma_f16(half16 a, half16 b, float8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// Software-pipelined FP16 WMMA Dense INT4-gs32 GEMM: C[M, N] = A[M, K] @ W_q4[N, K/2]^T
// Block: 128 threads = 4 warps (2x2 warp grid of 64x64 each -> BM=128, BN=128, BK=64!)
template <int BM, int BN, typename OutT = float>
__global__ __launch_bounds__(128, 2)
void i4_wmma_dense_gemm_kernel(
    const _Float16* __restrict__ A,    // [M, K] fp16
    const uint8_t*  __restrict__ w_q4, // [N, K/2]
    const __half*   __restrict__ w_sc, // [N, K/32]
    OutT*           __restrict__ C,    // [M, N] fp32 or fp16
    int M, int N, int K
) {
    constexpr int BK = 64;
    constexpr int WM = BM / 2; // 64
    constexpr int WN = BN / 2; // 64
    constexpr int TM = WM / 16; // 4
    constexpr int TN = WN / 16; // 4
    constexpr int A_STRIDE = BK + 8; // 72 halves -> zero bank conflicts
    constexpr int B_STRIDE = BK + 8;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;
    const int tid  = threadIdx.x; // 0..127
    const int wid  = tid >> 5;    // 0..3
    const int lane = tid & 31;
    const int wy   = wid >> 1;    // 0..1
    const int wx   = wid & 1;     // 0..1
    const int ng   = K >> 5;

    __shared__ _Float16 sA[BM * A_STRIDE];
    __shared__ _Float16 sB[BN * B_STRIDE];

    float8 acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = {0,0,0,0,0,0,0,0};

    auto load_tile = [&](int k0) {
        // Load A [BM, 64] fp16: 128 threads x 8 halves/iter -> BM/16 iters!
        const int a_row_off = tid >> 3;      // 0..15
        const int a_col_off = (tid & 7) * 8; // 0..56
        #pragma unroll
        for (int r = 0; r < BM; r += 16) {
            int mr = bm + r + a_row_off;
            _Float16* dst = sA + (r + a_row_off) * A_STRIDE + a_col_off;
            if (mr < M) {
                *reinterpret_cast<v4i*>(dst) = *reinterpret_cast<const v4i*>(A + (int64_t)mr * K + k0 + a_col_off);
            } else {
                v4i z = {0,0,0,0};
                *reinterpret_cast<v4i*>(dst) = z;
            }
        }
        // Load & dequant W [BN, 64] INT4-gs32 -> fp16: 128 threads -> 2 groups of 32 per row, 64 rows/iter!
        const int b_row_off = tid >> 1;      // 0..63
        const int b_grp_loc = tid & 1;       // 0 or 1 (32 weights each = 64!)
        const int g_global  = (k0 >> 5) + b_grp_loc;
        #pragma unroll
        for (int r = 0; r < BN; r += 64) {
            int nr = bn + r + b_row_off;
            _Float16* dst = sB + (r + b_row_off) * B_STRIDE + b_grp_loc * 32;
            if (nr < N) {
                v4i wv = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * (K >> 1))[g_global];
                i4_dequant32_to_lds_v4i(wv, w_sc[(int64_t)nr * ng + g_global], dst);
            } else {
                v4i z = {0,0,0,0};
                #pragma unroll
                for (int i = 0; i < 4; ++i) *reinterpret_cast<v4i*>(dst + i * 8) = z;
            }
        }
    };

    const int n_tiles = K / BK;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4; // 0 or 1

    #pragma unroll 1
    for (int kt = 0; kt < n_tiles; ++kt) {
        load_tile(kt * BK);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            half16 bf[TN];
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int c = wx * WN + j * 16 + lane_r;
                bf[j] = *reinterpret_cast<const half16*>(sB + c * B_STRIDE + kk);
            }
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                int r = wy * WM + i * 16 + lane_r;
                half16 af = *reinterpret_cast<const half16*>(sA + r * A_STRIDE + kk);
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = wmma_f16(af, bf[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    // Store C [M, N] fp32 (RDNA3 wmma_f32_16x16x16_f16_w32 output layout: row = e*2 + lane_h, col = lane_r)
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int col = bn + wx * WN + j * 16 + lane_r;
            if (col < N) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int row = bm + wy * WM + i * 16 + e * 2 + lane_h;
                    if (row < M) C[(int64_t)row * N + col] = (OutT)acc[i][j][e];
                }
            }
        }
    }
}

// Swapped-grid FP16 WMMA MoE gate+up+silu (interleaved rows 2*r=gate, 2*r+1=up!) for INT4-gs32!
// grid=(512 / BN, max_tiles), block=(128 = 4 warps), BM in {32, 64}, BN=32 (so 64 raw rows = 32 gate + 32 up!)
template <int BM>
__global__ __launch_bounds__(128, 2)
void i4_wmma_moe_gate_up_silu_kernel(
    const _Float16* __restrict__ A,        // [T, 2048] fp16
    const uint8_t*  __restrict__ w_q4,     // [256, 1024, 1024]
    const __half*   __restrict__ w_sc,     // [256, 1024, 64]
    _Float16*       __restrict__ out_f16,  // [T*8, 512] fp16
    const int32_t*  __restrict__ tok_ids,  // [T*8]
    const int32_t*  __restrict__ tile_exp, // [num_tiles]
    const int32_t*  __restrict__ tile_off, // [num_tiles]
    const int32_t*  __restrict__ tile_len, // [num_tiles]
    const int32_t*  __restrict__ d_ntiles  // [1]
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= d_ntiles[0]) return;
    constexpr int BN_OUT = 32; // 32 output cols -> 64 interleaved gate/up rows!
    constexpr int BK = 64;
    constexpr int A_STRIDE = BK + 8;
    constexpr int B_STRIDE = BK + 8;
    constexpr int TM = BM / 16; // 2 (BM=32) or 4 (BM=64)

    const int exp  = tile_exp[tid_tile];
    const int toff = tile_off[tid_tile];
    const int tlen = tile_len[tid_tile];
    const int bn_o = blockIdx.x * BN_OUT; // 0, 32, ..., 480
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5; // 0..3: wid 0,1 -> gate cols 0..31; wid 2,3 -> up cols 0..31!
    const int lane = tid & 31;
    const int is_up = wid >> 1;      // 0 = gate, 1 = up
    const int c_blk = (wid & 1) * 16;// 0 or 16 within BN_OUT=32

    __shared__ _Float16 sA[2][BM * A_STRIDE];
    __shared__ _Float16 sG[2][BN_OUT * B_STRIDE];
    __shared__ _Float16 sU[2][BN_OUT * B_STRIDE];

    float8 acc[TM];
    #pragma unroll
    for (int i = 0; i < TM; ++i) acc[i] = {0,0,0,0,0,0,0,0};

    // Pre-fetch token indices for this tile
    __shared__ int32_t s_toks[BM];
    if (tid < BM) s_toks[tid] = (tid < tlen) ? tok_ids[toff + tid] : -1;
    __syncthreads();

    auto load_tile = [&](int k0, int buf) {
        const int a_r = tid >> 3, a_c = (tid & 7) * 8;
        #pragma unroll
        for (int r = 0; r < BM; r += 16) {
            int tk = s_toks[r + a_r];
            _Float16* dst = sA[buf] + (r + a_r) * A_STRIDE + a_c;
            if (tk >= 0) *reinterpret_cast<v4i*>(dst) = *reinterpret_cast<const v4i*>(A + (int64_t)tk * 2048 + k0 + a_c);
            else { v4i z = {0,0,0,0}; *reinterpret_cast<v4i*>(dst) = z; }
        }
        // 128 threads -> 64 interleaved rows x 2 groups of 32 = 128 tasks (1 per thread!)
        const int raw_r = tid >> 1; // 0..63 (even = gate, odd = up!)
        const int g_loc = tid & 1;  // 0 or 1
        const int g_glb = (k0 >> 5) + g_loc;
        const int64_t row_id = (int64_t)exp * 1024 + (bn_o * 2 + raw_r);
        v4i wv = reinterpret_cast<const v4i*>(w_q4 + row_id * 1024)[g_glb];
        _Float16* dst = ((raw_r & 1) ? sU[buf] : sG[buf]) + (raw_r >> 1) * B_STRIDE + g_loc * 32;
        i4_dequant32_to_lds_v4i(wv, w_sc[row_id * 64 + g_glb], dst);
    };

    load_tile(0, 0);
    __syncthreads();
    const int lane_r = lane & 15, lane_h = lane >> 4;
    _Float16 (*sB_ptr)[BN_OUT * B_STRIDE] = is_up ? sU : sG;

    #pragma unroll 1
    for (int kt = 0; kt < 2048 / BK; ++kt) {
        int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < 2048 / BK) load_tile((kt + 1) * BK, nxt);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            half16 bf = *reinterpret_cast<const half16*>(sB_ptr[cur] + (c_blk + lane_r) * B_STRIDE + kk);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                half16 af = *reinterpret_cast<const half16*>(sA[cur] + (i * 16 + lane_r) * A_STRIDE + kk);
                acc[i] = wmma_f16(af, bf, acc[i]);
            }
        }
        __syncthreads();
    }

    // Exchange gate & up via LDS to compute silu(gate) * up!
    __shared__ float s_gate[BM * BN_OUT];
    if (!is_up) {
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int e = 0; e < 8; ++e)
                s_gate[(i * 16 + e * 2 + lane_h) * BN_OUT + c_blk + lane_r] = acc[i][e];
    }
    __syncthreads();
    if (is_up) {
        int col = bn_o + c_blk + lane_r;
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r_loc = i * 16 + e * 2 + lane_h;
                if (r_loc < tlen) {
                    float gv = s_gate[r_loc * BN_OUT + c_blk + lane_r];
                    float uv = acc[i][e];
                    out_f16[(int64_t)(toff + r_loc) * 512 + col] = (_Float16)((gv / (1.0f + __expf(-gv))) * uv);
                }
            }
        }
    }
}

// Swapped-grid FP16 WMMA MoE down [256, 2048, 256] (K=512) for INT4-gs32!
// grid=(2048 / 128, max_tiles), block=(128 = 4 warps -> 4x32 N-cols = BN=128!), BM in {32, 64}
template <int BM>
__global__ __launch_bounds__(128, 2)
void i4_wmma_moe_down_kernel(
    const _Float16* __restrict__ A,        // [T*8, 512] fp16
    const uint8_t*  __restrict__ w_q4,     // [256, 2048, 256]
    const __half*   __restrict__ w_sc,     // [256, 2048, 16]
    _Float16*       __restrict__ out_f16,  // [T*8, 2048] fp16 (scaled by routing weight!)
    const float*    __restrict__ sorted_w, // [T*8]
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_ntiles
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= d_ntiles[0]) return;
    constexpr int BN = 128, BK = 64, A_STRIDE = BK + 8, B_STRIDE = BK + 8;
    constexpr int TM = BM / 16;

    const int exp  = tile_exp[tid_tile];
    const int toff = tile_off[tid_tile];
    const int tlen = tile_len[tid_tile];
    const int bn   = blockIdx.x * BN;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;  // 0..3 -> 32 cols each (TN=2)!
    const int lane = tid & 31;

    __shared__ _Float16 sA[2][BM * A_STRIDE];
    __shared__ _Float16 sB[2][BN * B_STRIDE];
    __shared__ float s_rw[BM];
    if (tid < BM) s_rw[tid] = (tid < tlen) ? sorted_w[toff + tid] : 0.0f;

    float8 acc[TM][2];
    #pragma unroll
    for (int i = 0; i < TM; ++i) { acc[i][0] = {0,0,0,0,0,0,0,0}; acc[i][1] = {0,0,0,0,0,0,0,0}; }

    auto load_tile = [&](int k0, int buf) {
        const int a_r = tid >> 3, a_c = (tid & 7) * 8;
        #pragma unroll
        for (int r = 0; r < BM; r += 16) {
            int rl = r + a_r;
            _Float16* dst = sA[buf] + rl * A_STRIDE + a_c;
            if (rl < tlen) *reinterpret_cast<v4i*>(dst) = *reinterpret_cast<const v4i*>(A + (int64_t)(toff + rl) * 512 + k0 + a_c);
            else { v4i z = {0,0,0,0}; *reinterpret_cast<v4i*>(dst) = z; }
        }
        const int b_r = tid >> 1, b_g = tid & 1;
        const int g_glb = (k0 >> 5) + b_g;
        #pragma unroll
        for (int r = 0; r < BN; r += 64) {
            int nr = bn + r + b_r;
            int64_t row_id = (int64_t)exp * 2048 + nr;
            v4i wv = reinterpret_cast<const v4i*>(w_q4 + row_id * 256)[g_glb];
            _Float16* dst = sB[buf] + (r + b_r) * B_STRIDE + b_g * 32;
            i4_dequant32_to_lds_v4i(wv, w_sc[row_id * 16 + g_glb], dst);
        }
    };

    load_tile(0, 0);
    __syncthreads();
    const int lane_r = lane & 15, lane_h = lane >> 4;

    #pragma unroll 1
    for (int kt = 0; kt < 512 / BK; ++kt) {
        int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < 512 / BK) load_tile((kt + 1) * BK, nxt);
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            half16 bf0 = *reinterpret_cast<const half16*>(sB[cur] + (wid * 32 + 0  + lane_r) * B_STRIDE + kk);
            half16 bf1 = *reinterpret_cast<const half16*>(sB[cur] + (wid * 32 + 16 + lane_r) * B_STRIDE + kk);
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                half16 af = *reinterpret_cast<const half16*>(sA[cur] + (i * 16 + lane_r) * A_STRIDE + kk);
                acc[i][0] = wmma_f16(af, bf0, acc[i][0]);
                acc[i][1] = wmma_f16(af, bf1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    const int col0 = bn + wid * 32 + lane_r;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = i * 16 + e * 2 + lane_h;
            if (rl < tlen) {
                float rw = s_rw[rl];
                out_f16[(int64_t)(toff + rl) * 2048 + col0] = (_Float16)(acc[i][0][e] * rw);
                out_f16[(int64_t)(toff + rl) * 2048 + col1] = (_Float16)(acc[i][1][e] * rw);
            }
        }
    }
}

// Single-launch GDN deferred-commit prev-state copier (replaces 4 PyTorch .copy_() calls per layer!)
__global__ __launch_bounds__(256, 4)
void i4_gdn_save_prev_kernel(
    const float* __restrict__ k_cur, const float* __restrict__ v_cur,
    const float* __restrict__ b_cur, const float* __restrict__ g_cur,
    float* __restrict__ k_prev, float* __restrict__ v_prev,
    float* __restrict__ b_prev, float* __restrict__ g_prev,
    int T
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int nk = T * 16 * 128;
    const int nv = T * 32 * 128;
    const int nb = T * 32;
    if (idx < nv) v_prev[idx] = v_cur[idx];
    if (idx < nk) k_prev[idx] = k_cur[idx];
    if (idx < nb) { b_prev[idx] = b_cur[idx]; g_prev[idx] = g_cur[idx]; }
}

// High-throughput BM=128, BN=128, BK=64, 256-thread (8 warps = 4x2) INT4-gs32 WMMA Dense GEMM!
// Swapped grid=(ceil(N/128), ceil(M/128)), 36.8 KB single-buffered LDS, 1 group/thread ZERO dequant loop!
template <typename OutT = float>
__global__ __launch_bounds__(256, 2)
void i4_wmma_dense_gemm_128x128_kernel(
    const _Float16* __restrict__ A,    // [M, K] fp16
    const uint8_t*  __restrict__ w_q4, // [N, K/2]
    const __half*   __restrict__ w_sc, // [N, K/32]
    OutT*           __restrict__ C,    // [M, N] fp32 or fp16
    int M, int N, int K
) {
    constexpr int BM = 128, BN = 128, BK = 64;
    constexpr int WM = 32, WN = 64; // 4x2 warps -> TM=2, TN=4 -> only 8 accumulators (~110 VGPRs)!
    constexpr int TM = 2, TN = 4;
    constexpr int A_STRIDE = BK + 8; // 72 halves (144 B = 9 * 16 B -> 16B aligned for half16!)
    constexpr int B_STRIDE = BK + 8;

    const int bn = blockIdx.x * BN;
    const int bm = blockIdx.y * BM;
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;
    const int wy   = wid >> 1;    // 0..3
    const int wx   = wid & 1;     // 0..1
    const int ng   = K >> 5;

    __shared__ _Float16 sA[BM * A_STRIDE];
    __shared__ _Float16 sB[BN * B_STRIDE];

    float8 acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            acc[i][j] = {0,0,0,0,0,0,0,0};

    const int a_row_off = tid >> 3;      // 0..31 (32 rows/iter -> 4 iters for 128 rows!)
    const int a_col_off = (tid & 7) * 8; // 0..56
    const int b_row_off = tid >> 1;      // 0..127 (ALL 128 rows in 1 shot, ZERO loop!)
    const int b_grp_loc = tid & 1;       // 0 or 1
    const int nr = bn + b_row_off;
    const bool b_valid = (nr < N);
    const v4i*    w_row = b_valid ? reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * (K >> 1)) : nullptr;
    const __half* s_row = b_valid ? (w_sc + (int64_t)nr * ng) : nullptr;
    _Float16* b_dst = sB + b_row_off * B_STRIDE + b_grp_loc * 32;

    const int n_tiles = K / BK;
    const int lane_r = lane & 15;
    const int lane_h = lane >> 4;

    // Preload tile 0 into registers (0 extra LDS, overlaps DRAM fetch of kt+1 with 32 WMMAs of kt!)
    v4i a_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int mr = bm + r * 32 + a_row_off;
        a_reg[r] = (mr < M) ? *reinterpret_cast<const v4i*>(A + (int64_t)mr * K + a_col_off) : v4i{0,0,0,0};
    }
    v4i w_reg = b_valid ? w_row[b_grp_loc] : v4i{0,0,0,0};
    __half s_reg = b_valid ? s_row[b_grp_loc] : __float2half(0.0f);

    #pragma unroll 1
    for (int kt = 0; kt < n_tiles; ++kt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            *reinterpret_cast<v4i*>(sA + (r * 32 + a_row_off) * A_STRIDE + a_col_off) = a_reg[r];
        }
        if (b_valid) {
            i4_dequant32_to_lds_v4i(w_reg, s_reg, b_dst);
        } else {
            v4i z = {0,0,0,0};
            #pragma unroll
            for (int i = 0; i < 4; ++i) *reinterpret_cast<v4i*>(b_dst + i * 8) = z;
        }
        __syncthreads();

        if (kt + 1 < n_tiles) {
            int k_nxt = (kt + 1) * BK;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int mr = bm + r * 32 + a_row_off;
                a_reg[r] = (mr < M) ? *reinterpret_cast<const v4i*>(A + (int64_t)mr * K + k_nxt + a_col_off) : v4i{0,0,0,0};
            }
            if (b_valid) {
                int gn = (k_nxt >> 5) + b_grp_loc;
                w_reg = w_row[gn];
                s_reg = s_row[gn];
            }
        }

        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * WM + 0  + lane_r) * A_STRIDE + kk);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * WM + 16 + lane_r) * A_STRIDE + kk);
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                half16 bf = *reinterpret_cast<const half16*>(sB + (wx * WN + j * 16 + lane_r) * B_STRIDE + kk);
                acc[0][j] = wmma_f16(af0, bf, acc[0][j]);
                acc[1][j] = wmma_f16(af1, bf, acc[1][j]);
            }
        }
        if (kt + 1 < n_tiles) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int col = bn + wx * WN + j * 16 + lane_r;
            if (col < N) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    int row = bm + wy * WM + i * 16 + e * 2 + lane_h;
                    if (row < M) C[(int64_t)row * N + col] = (OutT)acc[i][j][e];
                }
            }
        }
    }
}

// Dedicated Fused WMMA HC down+gate (BM=128, BN=64 -> 27.6 KB LDS = 2 CTAs/WGP, full prefetch + fuses SiLU/Sigmoid!)
__global__ __launch_bounds__(256, 2)
void i4_wmma_hc_down_gate_f16_kernel(
    const _Float16* __restrict__ norm_f16,     // [M, 8192] fp16
    const uint8_t*  __restrict__ w_q4,         // [N, 4096]
    const __half*   __restrict__ w_sc,         // [N, 256]
    _Float16*       __restrict__ down_act_f16, // [M, 256] fp16
    float*          __restrict__ inj_out,      // [M, 4] fp32 or nullptr
    int M, int N
) {
    constexpr int BM = 128, BN = 64, BK = 64, A_STRIDE = 72, B_STRIDE = 72;
    const int bn = blockIdx.x * BN, bm = blockIdx.y * BM;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wy = wid >> 1, wx = wid & 1;

    __shared__ _Float16 sA[BM * A_STRIDE]; // 18.4 KB
    __shared__ _Float16 sB[BN * B_STRIDE]; // 9.2 KB -> 27.6 KB (2 CTAs/WGP!)

    float8 acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const int b_r = tid >> 1, b_g = tid & 1;
    const int nr = bn + b_r;
    const bool b_valid = (tid < 128) && (nr < N);
    const v4i* w_row = b_valid ? reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 4096) : nullptr;
    const __half* s_row = b_valid ? (w_sc + (int64_t)nr * 256) : nullptr;
    _Float16* b_dst = sB + b_r * B_STRIDE + b_g * 32;
    const int lane_r = lane & 15, lane_h = lane >> 4;

    v4i a_reg[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        int mr = bm + r * 32 + a_r;
        a_reg[r] = (mr < M) ? *reinterpret_cast<const v4i*>(norm_f16 + (int64_t)mr * 8192 + a_c) : v4i{0,0,0,0};
    }
    v4i w_reg = b_valid ? w_row[b_g] : v4i{0,0,0,0};
    __half s_reg = b_valid ? s_row[b_g] : __float2half(0.0f);

    #pragma unroll 1
    for (int kt = 0; kt < 8192 / BK; ++kt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            *reinterpret_cast<v4i*>(sA + (r * 32 + a_r) * A_STRIDE + a_c) = a_reg[r];
        if (tid < 128) {
            if (b_valid) i4_dequant32_to_lds_v4i(w_reg, s_reg, b_dst);
            else { v4i z={0,0,0,0}; for (int i=0;i<4;++i) *reinterpret_cast<v4i*>(b_dst + i*8) = z; }
        }
        __syncthreads();

        if (kt + 1 < 8192 / BK) {
            int kn = (kt + 1) * BK;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                int mr = bm + r * 32 + a_r;
                a_reg[r] = (mr < M) ? *reinterpret_cast<const v4i*>(norm_f16 + (int64_t)mr * 8192 + kn + a_c) : v4i{0,0,0,0};
            }
            if (b_valid) {
                int gn = (kn >> 5) + b_g;
                w_reg = w_row[gn]; s_reg = s_row[gn];
            }
        }

        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 0  + lane_r) * A_STRIDE + kk);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 16 + lane_r) * A_STRIDE + kk);
            half16 bf0 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 0  + lane_r) * B_STRIDE + kk);
            half16 bf1 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 16 + lane_r) * B_STRIDE + kk);
            acc[0][0] = wmma_f16(af0, bf0, acc[0][0]); acc[0][1] = wmma_f16(af0, bf1, acc[0][1]);
            acc[1][0] = wmma_f16(af1, bf0, acc[1][0]); acc[1][1] = wmma_f16(af1, bf1, acc[1][1]);
        }
        if (kt + 1 < 8192 / BK) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) {
        int col = bn + wx * 32 + j * 16 + lane_r;
        if (col < N) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = bm + wy * 32 + i * 16 + e * 2 + lane_h;
                if (row < M) {
                    float v = acc[i][j][e] * 0.25f;
                    if (col < 256) down_act_f16[(int64_t)row * 256 + col] = (_Float16)(v / (1.0f + __expf(-v)));
                    else if (inj_out != nullptr) inj_out[(int64_t)row * 4 + (col - 256)] = (1.0f / (1.0f + __expf(-v))) * 2.0f;
                }
            }
        }
    }
}

// Low-LDS (18.4 KB = 2-3 CTAs/WGP!) kt-outer WMMA HC up+collapse (transposed [2048, 4, 128]!)
__global__ __launch_bounds__(256, 2)
void i4_wmma_hc_up_collapse_kernel(
    const _Float16* __restrict__ down_act_f16, // [T, 256] fp16
    const uint8_t*  __restrict__ up_q4,        // [2048, 4, 128] transposed
    const __half*   __restrict__ up_sc,        // [2048, 4, 8] transposed
    const _Float16* __restrict__ norm_f16,     // [T, 4, 2048] fp16
    _Float16*       __restrict__ mixed_f16,    // [T, 2048] fp16
    int T
) {
    constexpr int BM = 64, BN = 64, BK = 64, A_STRIDE = 72, B_STRIDE = 72;
    const int bn = blockIdx.x * BN, bm = blockIdx.y * BM;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wy = wid >> 1, wx = wid & 1;
    const int lane_r = lane & 15, lane_h = lane >> 4;

    __shared__ _Float16 sA[BM * A_STRIDE]; // 9.2 KB
    __shared__ _Float16 sB[BN * B_STRIDE]; // 9.2 KB -> TOTAL = 18.4 KB!

    float8 acc[4][2];
    #pragma unroll
    for (int s = 0; s < 4; ++s) { acc[s][0] = {0,0,0,0,0,0,0,0}; acc[s][1] = {0,0,0,0,0,0,0,0}; }

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const int b_row = tid >> 1, b_grp = tid & 1;

    #pragma unroll 1
    for (int kt = 0; kt < 4; ++kt) {
        int k0 = kt * 64;
        #pragma unroll
        for (int r = 0; r < BM; r += 32) {
            int mr = bm + r + a_r;
            *reinterpret_cast<v4i*>(sA + (r + a_r) * A_STRIDE + a_c) = (mr < T) ? *reinterpret_cast<const v4i*>(down_act_f16 + (int64_t)mr * 256 + k0 + a_c) : v4i{0,0,0,0};
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (tid < 128) {
                int64_t rid = (int64_t)(bn + b_row) * 4 + s;
                int g_glb = kt * 2 + b_grp;
                v4i wv = reinterpret_cast<const v4i*>(up_q4 + rid * 128)[g_glb];
                i4_dequant32_to_lds_v4i(wv, up_sc[rid * 8 + g_glb], sB + b_row * B_STRIDE + b_grp * 32);
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                half16 af  = *reinterpret_cast<const half16*>(sA + (wy * 16 + lane_r) * A_STRIDE + kk);
                half16 bf0 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 0  + lane_r) * B_STRIDE + kk);
                half16 bf1 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 16 + lane_r) * B_STRIDE + kk);
                acc[s][0] = wmma_f16(af, bf0, acc[s][0]);
                acc[s][1] = wmma_f16(af, bf1, acc[s][1]);
            }
            __syncthreads();
        }
    }

    int col0 = bn + wx * 32 + lane_r, col1 = col0 + 16;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int row = bm + wy * 16 + e * 2 + lane_h;
        if (row < T) {
            float m0 = 0.0f, m1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int64_t nb = ((int64_t)row * 4 + s) * 2048;
                m0 += (1.0f / (1.0f + __expf(-acc[s][0][e]))) * float(norm_f16[nb + col0]);
                m1 += (1.0f / (1.0f + __expf(-acc[s][1][e]))) * float(norm_f16[nb + col1]);
            }
            mixed_f16[(int64_t)row * 2048 + col0] = (_Float16)(m0 * 0.25f);
            mixed_f16[(int64_t)row * 2048 + col1] = (_Float16)(m1 * 0.25f);
        }
    }
}

// BM=128, BN_OUT=64 MoE gate+up+silu with dynamic tlen<=64 skip + full register prefetch!
// Cuts MoE n_tiles from 384 -> ~256 at T=2048 (reads EVERY expert's weights ONLY ONCE!)
__global__ __launch_bounds__(256, 2)
void i4_wmma_moe_gate_up_silu_128x64_kernel(
    const _Float16* __restrict__ A,        // [T, 2048] fp16
    const uint8_t*  __restrict__ w_q4,     // [256, 1024, 1024]
    const __half*   __restrict__ w_sc,     // [256, 1024, 64]
    _Float16*       __restrict__ out_f16,  // [T*8, 512] fp16
    const int32_t*  __restrict__ tok_ids,  // [T*8]
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_ntiles
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= d_ntiles[0]) return;
    constexpr int BM = 128, BN_OUT = 64, BK = 64, A_STRIDE = 72, B_STRIDE = 72;

    const int exp = tile_exp[tid_tile], toff = tile_off[tid_tile], tlen = tile_len[tid_tile];
    const bool has_hi = (tlen > 64);
    const int bn_o = blockIdx.x * BN_OUT;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int is_up = wid >> 2, wy = (wid & 3) >> 1, wx = wid & 1;

    __shared__ _Float16 sA[BM * A_STRIDE];
    __shared__ _Float16 sG[BN_OUT * B_STRIDE];
    __shared__ _Float16 sU[BN_OUT * B_STRIDE];
    __shared__ int32_t  s_toks[BM];
    if (tid < BM) s_toks[tid] = (tid < tlen) ? tok_ids[toff + tid] : -1;
    __syncthreads();

    float8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) { acc[i][0] = {0,0,0,0,0,0,0,0}; acc[i][1] = {0,0,0,0,0,0,0,0}; }

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const int raw_r = tid >> 1, g_loc = tid & 1;
    const int64_t row_id = (int64_t)exp * 1024 + (bn_o * 2 + raw_r);
    const v4i* w_row = reinterpret_cast<const v4i*>(w_q4 + row_id * 1024);
    const __half* s_row = w_sc + row_id * 64;
    _Float16* b_dst = ((raw_r & 1) ? sU : sG) + (raw_r >> 1) * B_STRIDE + g_loc * 32;

    const _Float16* sB_ptr = is_up ? sU : sG;
    const int lane_r = lane & 15, lane_h = lane >> 4;
    const int tk0 = s_toks[a_r], tk1 = s_toks[32 + a_r];
    const int tk2 = has_hi ? s_toks[64 + a_r] : -1, tk3 = has_hi ? s_toks[96 + a_r] : -1;

    v4i ar0 = (tk0 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk0 * 2048 + a_c) : v4i{0,0,0,0};
    v4i ar1 = (tk1 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk1 * 2048 + a_c) : v4i{0,0,0,0};
    v4i ar2 = (tk2 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk2 * 2048 + a_c) : v4i{0,0,0,0};
    v4i ar3 = (tk3 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk3 * 2048 + a_c) : v4i{0,0,0,0};
    v4i w_reg = w_row[g_loc];
    __half s_reg = s_row[g_loc];

    #pragma unroll 1
    for (int kt = 0; kt < 2048 / BK; ++kt) {
        *reinterpret_cast<v4i*>(sA + (0  + a_r) * A_STRIDE + a_c) = ar0;
        *reinterpret_cast<v4i*>(sA + (32 + a_r) * A_STRIDE + a_c) = ar1;
        if (has_hi) {
            *reinterpret_cast<v4i*>(sA + (64 + a_r) * A_STRIDE + a_c) = ar2;
            *reinterpret_cast<v4i*>(sA + (96 + a_r) * A_STRIDE + a_c) = ar3;
        }
        i4_dequant32_to_lds_v4i(w_reg, s_reg, b_dst);
        __syncthreads();

        if (kt + 1 < 2048 / BK) {
            int kn = (kt + 1) * BK;
            ar0 = (tk0 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk0 * 2048 + kn + a_c) : v4i{0,0,0,0};
            ar1 = (tk1 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk1 * 2048 + kn + a_c) : v4i{0,0,0,0};
            if (has_hi) {
                ar2 = (tk2 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk2 * 2048 + kn + a_c) : v4i{0,0,0,0};
                ar3 = (tk3 >= 0) ? *reinterpret_cast<const v4i*>(A + (int64_t)tk3 * 2048 + kn + a_c) : v4i{0,0,0,0};
            }
            int gn = (kn >> 5) + g_loc;
            w_reg = w_row[gn]; s_reg = s_row[gn];
        }

        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            half16 bf0 = *reinterpret_cast<const half16*>(sB_ptr + (wx * 32 + 0  + lane_r) * B_STRIDE + kk);
            half16 bf1 = *reinterpret_cast<const half16*>(sB_ptr + (wx * 32 + 16 + lane_r) * B_STRIDE + kk);
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 0  + lane_r) * A_STRIDE + kk);
            acc[0][0] = wmma_f16(af0, bf0, acc[0][0]); acc[0][1] = wmma_f16(af0, bf1, acc[0][1]);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 16 + lane_r) * A_STRIDE + kk);
            acc[1][0] = wmma_f16(af1, bf0, acc[1][0]); acc[1][1] = wmma_f16(af1, bf1, acc[1][1]);
            if (has_hi) {
                half16 af2 = *reinterpret_cast<const half16*>(sA + (64 + wy * 32 + 0  + lane_r) * A_STRIDE + kk);
                acc[2][0] = wmma_f16(af2, bf0, acc[2][0]); acc[2][1] = wmma_f16(af2, bf1, acc[2][1]);
                half16 af3 = *reinterpret_cast<const half16*>(sA + (64 + wy * 32 + 16 + lane_r) * A_STRIDE + kk);
                acc[3][0] = wmma_f16(af3, bf0, acc[3][0]); acc[3][1] = wmma_f16(af3, bf1, acc[3][1]);
            }
        }
        if (kt + 1 < 2048 / BK) __syncthreads();
    }

    __syncthreads();
    float* s_gate = reinterpret_cast<float*>(sA);
    int col0 = bn_o + wx * 32 + lane_r, col1 = col0 + 16;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1 && !has_hi) break;
        if (!is_up) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) for (int e = 0; e < 8; ++e) {
                int rl = wy * 32 + i * 16 + e * 2 + lane_h;
                s_gate[rl * BN_OUT + wx * 32 + 0  + lane_r] = acc[pass * 2 + i][0][e];
                s_gate[rl * BN_OUT + wx * 32 + 16 + lane_r] = acc[pass * 2 + i][1][e];
            }
        }
        __syncthreads();
        if (is_up) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) for (int e = 0; e < 8; ++e) {
                int rl_loc = wy * 32 + i * 16 + e * 2 + lane_h;
                int rl = pass * 64 + rl_loc;
                if (rl < tlen) {
                    float g0 = s_gate[rl_loc * BN_OUT + wx * 32 + 0  + lane_r];
                    float g1 = s_gate[rl_loc * BN_OUT + wx * 32 + 16 + lane_r];
                    out_f16[(int64_t)(toff + rl) * 512 + col0] = (_Float16)((g0 / (1.0f + __expf(-g0))) * acc[pass * 2 + i][0][e]);
                    out_f16[(int64_t)(toff + rl) * 512 + col1] = (_Float16)((g1 / (1.0f + __expf(-g1))) * acc[pass * 2 + i][1][e]);
                }
            }
        }
        if (pass == 0 && has_hi) __syncthreads();
    }
}

// Initialize prefill delta[T, 2048] = sh_down[T, 2048] * sigmoid(mixed_f16[T, 2048] @ sh_gate_f32[2048])!
// Eliminates mixed_f16.float() cast (320 MB) + _moe_gather_sum8_shared_kernel + inv_order!
// BM=128, BN=128 MoE down with full register prefetch + DIRECT FP32 atomicAdd into delta_out[tok, col]!
// High-occupancy v2 WMMA MoE gate+up+silu: BM=64, BN_OUT=64 (128 interleaved rows), block=256 (8 warps)!
// 27.6 KB single-buffered LDS, ~95 VGPRs -> 2 CTAs/WGP, 1 group/thread ZERO dequant loop!
__global__ __launch_bounds__(256, 2)
void i4_wmma_moe_gate_up_silu_64x64_kernel(
    const _Float16* __restrict__ A,        // [T, 2048] fp16
    const uint8_t*  __restrict__ w_q4,     // [256, 1024, 1024]
    const __half*   __restrict__ w_sc,     // [256, 1024, 64]
    _Float16*       __restrict__ out_f16,  // [T*8, 512] fp16
    const int32_t*  __restrict__ tok_ids,  // [T*8]
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_ntiles
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= d_ntiles[0]) return;
    constexpr int BM = 64, BN_OUT = 64, BK = 64, A_STRIDE = 72, B_STRIDE = 72;

    const int exp  = tile_exp[tid_tile];
    const int toff = tile_off[tid_tile];
    const int tlen = tile_len[tid_tile];
    const int bn_o = blockIdx.x * BN_OUT; // 0, 64, ..., 448 (grid.x = 8!)
    const int tid  = threadIdx.x;         // 0..255
    const int wid  = tid >> 5;            // 0..7: 0..3=gate, 4..7=up!
    const int lane = tid & 31;
    const int is_up = wid >> 2;           // 0 or 1
    const int wy    = (wid & 3) >> 1;     // 0 or 1 (32 rows each, TM=2)
    const int wx    = wid & 1;            // 0 or 1 (32 cols each, TN=2)

    __shared__ _Float16 sA[BM * A_STRIDE];      // 9.2 KB
    __shared__ _Float16 sG[BN_OUT * B_STRIDE];  // 9.2 KB
    __shared__ _Float16 sU[BN_OUT * B_STRIDE];  // 9.2 KB  (total = 27.6 KB -> 2 CTAs/WGP!)
    __shared__ int32_t  s_toks[BM];
    if (tid < BM) s_toks[tid] = (tid < tlen) ? tok_ids[toff + tid] : -1;
    __syncthreads();

    float8 acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    const int a_r = tid >> 3, a_c = (tid & 7) * 8; // 32 rows/iter -> 2 iters = 64 rows!
    const int raw_r = tid >> 1; // 0..127 (even=gate, odd=up -> ALL 128 rows in 1 shot, ZERO loop!)
    const int g_loc = tid & 1;
    const int64_t row_id = (int64_t)exp * 1024 + (bn_o * 2 + raw_r);
    const v4i*    w_row = reinterpret_cast<const v4i*>(w_q4 + row_id * 1024);
    const __half* s_row = w_sc + row_id * 64;
    _Float16* b_dst = ((raw_r & 1) ? sU : sG) + (raw_r >> 1) * B_STRIDE + g_loc * 32;

    const _Float16* sB_ptr = is_up ? sU : sG;
    const int lane_r = lane & 15, lane_h = lane >> 4;

    #pragma unroll 1
    for (int kt = 0; kt < 2048 / BK; ++kt) {
        int k0 = kt * BK;
        #pragma unroll
        for (int r = 0; r < BM; r += 32) {
            int tk = s_toks[r + a_r];
            _Float16* dst = sA + (r + a_r) * A_STRIDE + a_c;
            if (tk >= 0) *reinterpret_cast<v4i*>(dst) = *reinterpret_cast<const v4i*>(A + (int64_t)tk * 2048 + k0 + a_c);
            else { v4i z = {0,0,0,0}; *reinterpret_cast<v4i*>(dst) = z; }
        }
        int g_glb = (k0 >> 5) + g_loc;
        i4_dequant32_to_lds_v4i(w_row[g_glb], s_row[g_glb], b_dst);
        __syncthreads();

        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            half16 bf0 = *reinterpret_cast<const half16*>(sB_ptr + (wx * 32 + 0  + lane_r) * B_STRIDE + kk);
            half16 bf1 = *reinterpret_cast<const half16*>(sB_ptr + (wx * 32 + 16 + lane_r) * B_STRIDE + kk);
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 0  + lane_r) * A_STRIDE + kk);
            acc[0][0] = wmma_f16(af0, bf0, acc[0][0]);
            acc[0][1] = wmma_f16(af0, bf1, acc[0][1]);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 16 + lane_r) * A_STRIDE + kk);
            acc[1][0] = wmma_f16(af1, bf0, acc[1][0]);
            acc[1][1] = wmma_f16(af1, bf1, acc[1][1]);
        }
        __syncthreads();
    }

    // Reuse sA+sG memory (via float* reinterpret) for gate exchange -> 0 extra LDS!
    float* s_gate = reinterpret_cast<float*>(sA); // 64*64*4 = 16 KB < 18.4 KB (sA+sG)!
    if (!is_up) {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int rl = wy * 32 + i * 16 + e * 2 + lane_h;
                s_gate[rl * BN_OUT + wx * 32 + 0  + lane_r] = acc[i][0][e];
                s_gate[rl * BN_OUT + wx * 32 + 16 + lane_r] = acc[i][1][e];
            }
    }
    __syncthreads();
    if (is_up) {
        int col0 = bn_o + wx * 32 + lane_r;
        int col1 = col0 + 16;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int rl = wy * 32 + i * 16 + e * 2 + lane_h;
                if (rl < tlen) {
                    float g0 = s_gate[rl * BN_OUT + wx * 32 + 0  + lane_r];
                    float g1 = s_gate[rl * BN_OUT + wx * 32 + 16 + lane_r];
                    out_f16[(int64_t)(toff + rl) * 512 + col0] = (_Float16)((g0 / (1.0f + __expf(-g0))) * acc[i][0][e]);
                    out_f16[(int64_t)(toff + rl) * 512 + col1] = (_Float16)((g1 / (1.0f + __expf(-g1))) * acc[i][1][e]);
                }
            }
    }
}

// High-occupancy v2 WMMA MoE down: BM=64, BN=128, BK=64, block=256 (8 warps = 2x4 -> TM=2, TN=2)!
// 27.6 KB single-buffered LDS, ~95 VGPRs -> 2 CTAs/WGP, 1 group/thread ZERO dequant loop!
__global__ __launch_bounds__(256, 2)
void i4_wmma_moe_down_64x128_kernel(
    const _Float16* __restrict__ A,        // [T*8, 512] fp16
    const uint8_t*  __restrict__ w_q4,     // [256, 2048, 256]
    const __half*   __restrict__ w_sc,     // [256, 2048, 16]
    _Float16*       __restrict__ out_f16,  // [T*8, 2048] fp16
    const float*    __restrict__ sorted_w, // [T*8]
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_ntiles
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= d_ntiles[0]) return;
    constexpr int BM = 64, BN = 128, BK = 64, A_STRIDE = 72, B_STRIDE = 72;

    const int exp  = tile_exp[tid_tile];
    const int toff = tile_off[tid_tile];
    const int tlen = tile_len[tid_tile];
    const int bn   = blockIdx.x * BN; // grid.x = 16
    const int tid  = threadIdx.x;     // 0..255
    const int wid  = tid >> 5;        // 0..7
    const int lane = tid & 31;
    const int wy   = wid >> 2;        // 0..1 -> 32 rows (TM=2)
    const int wx   = wid & 3;         // 0..3 -> 32 cols (TN=2)

    __shared__ _Float16 sA[BM * A_STRIDE]; // 9.2 KB
    __shared__ _Float16 sB[BN * B_STRIDE]; // 18.4 KB (total = 27.6 KB -> 2 CTAs/WGP!)
    __shared__ float    s_rw[BM];
    if (tid < BM) s_rw[tid] = (tid < tlen) ? sorted_w[toff + tid] : 0.0f;

    float8 acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const int b_r = tid >> 1, b_g = tid & 1; // ALL 128 rows in 1 shot, ZERO loop!
    const int64_t row_id = (int64_t)exp * 2048 + (bn + b_r);
    const v4i*    w_row = reinterpret_cast<const v4i*>(w_q4 + row_id * 256);
    const __half* s_row = w_sc + row_id * 16;
    _Float16* b_dst = sB + b_r * B_STRIDE + b_g * 32;

    const int lane_r = lane & 15, lane_h = lane >> 4;

    #pragma unroll 1
    for (int kt = 0; kt < 512 / BK; ++kt) {
        int k0 = kt * BK;
        #pragma unroll
        for (int r = 0; r < BM; r += 32) {
            int rl = r + a_r;
            _Float16* dst = sA + rl * A_STRIDE + a_c;
            if (rl < tlen) *reinterpret_cast<v4i*>(dst) = *reinterpret_cast<const v4i*>(A + (int64_t)(toff + rl) * 512 + k0 + a_c);
            else { v4i z = {0,0,0,0}; *reinterpret_cast<v4i*>(dst) = z; }
        }
        int g_glb = (k0 >> 5) + b_g;
        i4_dequant32_to_lds_v4i(w_row[g_glb], s_row[g_glb], b_dst);
        __syncthreads();

        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            half16 bf0 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 0  + lane_r) * B_STRIDE + kk);
            half16 bf1 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 16 + lane_r) * B_STRIDE + kk);
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 0  + lane_r) * A_STRIDE + kk);
            acc[0][0] = wmma_f16(af0, bf0, acc[0][0]);
            acc[0][1] = wmma_f16(af0, bf1, acc[0][1]);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 16 + lane_r) * A_STRIDE + kk);
            acc[1][0] = wmma_f16(af1, bf0, acc[1][0]);
            acc[1][1] = wmma_f16(af1, bf1, acc[1][1]);
        }
        __syncthreads();
    }

    const int col0 = bn + wx * 32 + lane_r;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = wy * 32 + i * 16 + e * 2 + lane_h;
            if (rl < tlen) {
                float rw = s_rw[rl];
                out_f16[(int64_t)(toff + rl) * 2048 + col0] = (_Float16)(acc[i][0][e] * rw);
                out_f16[(int64_t)(toff + rl) * 2048 + col1] = (_Float16)(acc[i][1][e] * rw);
            }
        }
}

// Native 128-bit v4f HIP HC inject + BranchwiseRMSNorm -> FP16 (replaces 72 ms Triton -> ~22 ms!)
// grid=(4, T), block=(128 -> 16 floats/thread = 2048!)
// Prefill Fused HC inject + BranchwiseRMSNorm -> FP16 (block=256, 2x v4f/thread -> 2x occupancy!)
__global__ __launch_bounds__(256, 4)
void i4_prefill_hc_inject_norm_f16_kernel(
    float*        __restrict__ streams,  // [T, 4, 2048]
    const float*  __restrict__ delta,    // [T, 2048] or nullptr
    const float*  __restrict__ inj,      // [T, 4] or nullptr
    const __half* __restrict__ w_f16,    // [4, 2048]
    __half*       __restrict__ norm_f16, // [T, 4, 2048]
    int T
) {
    const int s     = blockIdx.x;
    const int tid_t = blockIdx.y;
    const int tx    = threadIdx.x; // 0..255 -> 2x v4f = 8 floats/thread = 2048
    const int wid   = tx >> 5;     // 0..7
    const int lane  = tx & 31;

    float*        sp = streams  + ((int64_t)tid_t * 4 + s) * 2048;
    const __half* wp = w_f16    + (int64_t)s * 2048;
    __half*       np = norm_f16 + ((int64_t)tid_t * 4 + s) * 2048;

    v4f xv[2];
    float ss = 0.0f;
    if (delta != nullptr) {
        float g = inj[(int64_t)tid_t * 4 + s];
        const float* dp = delta + (int64_t)tid_t * 2048;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int off = (i * 256 + tx) * 4;
            v4f a = *reinterpret_cast<const v4f*>(sp + off);
            v4f d = *reinterpret_cast<const v4f*>(dp + off);
            v4f x = {a[0] + d[0]*g, a[1] + d[1]*g, a[2] + d[2]*g, a[3] + d[3]*g};
            *reinterpret_cast<v4f*>(sp + off) = x;
            xv[i] = x;
            ss += x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int off = (i * 256 + tx) * 4;
            v4f x = *reinterpret_cast<const v4f*>(sp + off);
            xv[i] = x;
            ss += x[0]*x[0] + x[1]*x[1] + x[2]*x[2] + x[3]*x[3];
        }
    }

    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        v += __shfl_xor(v, 4, 8);
        v += __shfl_xor(v, 2, 8);
        v += __shfl_xor(v, 1, 8);
        if (lane == 0) s_sum[0] = rsqrtf(v * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();
    float inv = s_sum[0];

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int off = (i * 256 + tx) * 4;
        const __half2* wh = reinterpret_cast<const __half2*>(wp + off);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        __half2 out[2];
        out[0] = __floats2half2_rn(xv[i][0] * inv * w0.x, xv[i][1] * inv * w0.y);
        out[1] = __floats2half2_rn(xv[i][2] * inv * w1.x, xv[i][3] * inv * w1.y);
        __builtin_nontemporal_store(*reinterpret_cast<const uint64_t*>(out), reinterpret_cast<uint64_t*>(np + off));
    }
}

// ---------------------------------------------------------------------------
// R8 Kernels:
//  1) i4_hc_down_gate_b128_kernel: 128-thread (2 groups/thread) HC down+gate (wins T=1..8!)
//  2) i4_moe_down_with_shared_2r_kernel: 2 rows/half-warp MoE down+shared (wins T>=6!)
//  3) i4_prefill_gdn_conv_tiled_kernel + update_conv_state: 32-tok register-shifted 4-tap conv1d!
//  4) i4_prefill_qsa_idx_norm_rope_kernel + pool_k/q: fuses 15 PyTorch QSA indexer ops!
//  5) i4_prefill_moe_route_topk8_count + prefix_tiles + scatter: fuses 10 PyTorch MoE sort ops!
// ---------------------------------------------------------------------------
template <int T_MAX>
__global__ __launch_bounds__(128, 4)
void i4_hc_down_gate_b128_kernel(
    const int32_t* __restrict__ qi, const float* __restrict__ asc, const float* __restrict__ asum,
    const uint8_t* __restrict__ w_q4, const __half* __restrict__ w_sc,
    float* __restrict__ down_act, float* __restrict__ inj_out, int T, int N
) {
    const int nr = blockIdx.x;
    const int g0 = threadIdx.x; // 0..127 -> groups g0 and g0+128
    const int wid = g0 >> 5, lane = g0 & 31;
    const v4i* wr = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 4096);
    const __half* sr = w_sc + (int64_t)nr * 256;
    v4i w0 = wr[g0], w1 = wr[g0 + 128];
    float sw0 = __half2float(sr[g0]), sw1 = __half2float(sr[g0 + 128]);
    int32_t lo0[4], hi0[4], lo1[4], hi1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo0[i] = int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu); hi0[i] = int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu);
        lo1[i] = int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu); hi1[i] = int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu);
    }
    __shared__ float s_red[T_MAX][4];
    #pragma unroll
    for (int t = 0; t < T_MAX; ++t) if (t < T) {
        const int32_t* qp0 = qi + ((int64_t)t * 256 + g0) * 8;
        v4i ae0 = *reinterpret_cast<const v4i*>(qp0), ao0 = *reinterpret_cast<const v4i*>(qp0 + 4);
        int32_t d0 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { d0 = sdot4(lo0[i], ae0[i], d0); d0 = sdot4(hi0[i], ao0[i], d0); }
        float v = float(d0) * (sw0 * asc[(int64_t)t * 256 + g0]) - 8.0f * sw0 * asum[(int64_t)t * 256 + g0];

        const int32_t* qp1 = qi + ((int64_t)t * 256 + g0 + 128) * 8;
        v4i ae1 = *reinterpret_cast<const v4i*>(qp1), ao1 = *reinterpret_cast<const v4i*>(qp1 + 4);
        int32_t d1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) { d1 = sdot4(lo1[i], ae1[i], d1); d1 = sdot4(hi1[i], ao1[i], d1); }
        v += float(d1) * (sw1 * asc[(int64_t)t * 256 + g0 + 128]) - 8.0f * sw1 * asum[(int64_t)t * 256 + g0 + 128];

        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
        if (lane == 0) s_red[t][wid] = v;
    }
    __syncthreads();
    if (g0 < T) {
        float v = (s_red[g0][0] + s_red[g0][1] + s_red[g0][2] + s_red[g0][3]) * 0.25f;
        if (nr < 256) down_act[(int64_t)g0 * 256 + nr] = v / (1.0f + __expf(-v));
        else if (inj_out) inj_out[(int64_t)g0 * 4 + (nr - 256)] = (1.0f / (1.0f + __expf(-v))) * 2.0f;
    }
}

__global__ __launch_bounds__(128, 4)
void i4_moe_down_with_shared_2r_kernel(
    const int32_t* __restrict__ qi, const float* __restrict__ asc, const float* __restrict__ asum,
    const uint8_t* __restrict__ w_q4, const __half* __restrict__ w_sc,
    const uint8_t* __restrict__ sh_q4, const __half* __restrict__ sh_sc,
    float* __restrict__ out_routes, float* __restrict__ out_shared,
    const int32_t* __restrict__ u_exp, const int32_t* __restrict__ u_cnt,
    const int32_t* __restrict__ u_slots, const float* __restrict__ u_weights,
    const int32_t* __restrict__ d_n_unique, int max_u, int T
) {
    const int uid = blockIdx.y;
    const bool is_sh = (uid == max_u);
    if (!is_sh && uid >= d_n_unique[0]) return;
    const int tid = threadIdx.x, r_loc = tid >> 4, g = tid & 15;
    const int nr0 = blockIdx.x * 16 + r_loc * 2;
    const int nr1 = nr0 + 1;

    v4i w0, w1; float sw0, sw1; int cnt;
    if (is_sh) {
        w0 = reinterpret_cast<const v4i*>(sh_q4 + (int64_t)nr0 * 256)[g];
        w1 = reinterpret_cast<const v4i*>(sh_q4 + (int64_t)nr1 * 256)[g];
        sw0 = __half2float(sh_sc[(int64_t)nr0 * 16 + g]);
        sw1 = __half2float(sh_sc[(int64_t)nr1 * 16 + g]);
        cnt = T;
    } else {
        int64_t r0 = (int64_t)u_exp[uid] * 2048 + nr0;
        w0 = reinterpret_cast<const v4i*>(w_q4 + r0 * 256)[g];
        w1 = reinterpret_cast<const v4i*>(w_q4 + (r0 + 1) * 256)[g];
        sw0 = __half2float(w_sc[r0 * 16 + g]);
        sw1 = __half2float(w_sc[(r0 + 1) * 16 + g]);
        cnt = u_cnt[uid];
    }
    int32_t lo0[4], hi0[4], lo1[4], hi1[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo0[i] = int32_t(uint32_t(w0[i]) & 0x0F0F0F0Fu); hi0[i] = int32_t((uint32_t(w0[i]) >> 4) & 0x0F0F0F0Fu);
        lo1[i] = int32_t(uint32_t(w1[i]) & 0x0F0F0F0Fu); hi1[i] = int32_t((uint32_t(w1[i]) >> 4) & 0x0F0F0F0Fu);
    }
    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        int slot = is_sh ? (T * 8 + k) : u_slots[uid * 8 + k];
        const int32_t* qp = qi + ((int64_t)slot * 16 + g) * 8;
        v4i ae = *reinterpret_cast<const v4i*>(qp), ao = *reinterpret_cast<const v4i*>(qp + 4);
        float sa = asc[(int64_t)slot * 16 + g], sm = asum[(int64_t)slot * 16 + g];
        int32_t d0 = 0, d1 = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            d0 = sdot4(lo0[i], ae[i], d0); d0 = sdot4(hi0[i], ao[i], d0);
            d1 = sdot4(lo1[i], ae[i], d1); d1 = sdot4(hi1[i], ao[i], d1);
        }
        float v0 = float(d0) * (sw0 * sa) - 8.0f * sw0 * sm;
        float v1 = float(d1) * (sw1 * sa) - 8.0f * sw1 * sm;
        #pragma unroll
        for (int sh = 8; sh >= 1; sh >>= 1) { v0 += __shfl_xor(v0, sh, 16); v1 += __shfl_xor(v1, sh, 16); }
        if (g == 0) {
            if (is_sh) {
                out_shared[(int64_t)k * 2048 + nr0] = v0;
                out_shared[(int64_t)k * 2048 + nr1] = v1;
            } else {
                float rw = u_weights[uid * 8 + k];
                out_routes[(int64_t)slot * 2048 + nr0] = v0 * rw;
                out_routes[(int64_t)slot * 2048 + nr1] = v1 * rw;
            }
        }
    }
}

// Tiled Prefill GDN Conv1d + SiLU + Q/K L2-norm (32 tokens/CTA, 4x fewer qkvz reads!)
__global__ __launch_bounds__(128, 4)
void i4_prefill_gdn_conv_tiled_kernel(
    const __half* __restrict__ qkvz,       // [T, 12288] fp16
    const float*  __restrict__ conv_state, // [3, 8192] fp32
    const float*  __restrict__ cw,         // [8192, 4] fp32
    float*        __restrict__ q_out,      // [T, 16, 128]
    float*        __restrict__ k_out,      // [T, 16, 128]
    float*        __restrict__ v_out,      // [T, 32, 128]
    int T
) {
    const int head = blockIdx.x;    // 0..63
    const int t0   = blockIdx.y * 32;
    const int d    = threadIdx.x;   // 0..127
    const int wid  = d >> 5, lane = d & 31;
    const int ch   = head * 128 + d;
    v4f w = *reinterpret_cast<const v4f*>(cw + (int64_t)ch * 4);

    float x0 = (t0 >= 3) ? __half2float(qkvz[(int64_t)(t0 - 3) * 12288 + ch]) : conv_state[t0 * 8192 + ch];
    float x1 = (t0 >= 2) ? __half2float(qkvz[(int64_t)(t0 - 2) * 12288 + ch]) : conv_state[(1 + t0) * 8192 + ch];
    float x2 = (t0 >= 1) ? __half2float(qkvz[(int64_t)(t0 - 1) * 12288 + ch]) : conv_state[2 * 8192 + ch];

    __shared__ float sr[4];
    const int t_end = min(T, t0 + 32);
    #pragma unroll 1
    for (int t = t0; t < t_end; ++t) {
        float x3 = __half2float(qkvz[(int64_t)t * 12288 + ch]);
        float y = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
        y = y / (1.0f + __expf(-y));
        x0 = x1; x1 = x2; x2 = x3;
        if (head < 32) {
            float ss = y * y;
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
            if (lane == 0) sr[wid] = ss;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 4) ? sr[lane] : 0.0f;
                s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
                if (lane == 0) sr[0] = rsqrtf(s + 1e-6f);
            }
            __syncthreads();
            float yn = y * sr[0];
            if (head < 16) q_out[((int64_t)t * 16 + head) * 128 + d] = yn * 0.08838834764831845f;
            else           k_out[((int64_t)t * 16 + (head - 16)) * 128 + d] = yn;
        } else {
            v_out[((int64_t)t * 32 + (head - 32)) * 128 + d] = y;
        }
    }
}

__global__ __launch_bounds__(256, 4)
void i4_prefill_gdn_update_conv_state_kernel(
    const __half* __restrict__ qkvz,       // [T, 12288] fp16
    float*        __restrict__ conv_state, // [3, 8192] fp32
    int T
) {
    const int ch = blockIdx.x * 256 + threadIdx.x; // 0..8191
    float s0, s1, s2;
    if (T >= 3) {
        s0 = __half2float(qkvz[(int64_t)(T - 3) * 12288 + ch]);
        s1 = __half2float(qkvz[(int64_t)(T - 2) * 12288 + ch]);
        s2 = __half2float(qkvz[(int64_t)(T - 1) * 12288 + ch]);
    } else if (T == 2) {
        s0 = conv_state[2 * 8192 + ch];
        s1 = __half2float(qkvz[(int64_t)0 * 12288 + ch]);
        s2 = __half2float(qkvz[(int64_t)1 * 12288 + ch]);
    } else {
        s0 = conv_state[1 * 8192 + ch];
        s1 = conv_state[2 * 8192 + ch];
        s2 = __half2float(qkvz[(int64_t)0 * 12288 + ch]);
    }
    conv_state[0 * 8192 + ch] = s0;
    conv_state[1 * 8192 + ch] = s1;
    conv_state[2 * 8192 + ch] = s2;
}

// Fused QSA Indexer RMSNorm + RoPE (grid=(5, T), block=128) -> idx_q_f16[T, 4, 128] & idx_k_cache[pos0+t, 128]
__global__ __launch_bounds__(128, 4)
void i4_prefill_qsa_idx_norm_rope_kernel(
    const float*  __restrict__ idx_qk,      // [T, 640] fp32
    const __half* __restrict__ iq_norm,     // [128] fp16
    const __half* __restrict__ ik_norm,     // [128] fp16
    const __half* __restrict__ cos_cache,   // [max_seq, 32] fp16
    const __half* __restrict__ sin_cache,   // [max_seq, 32] fp16
    __half*       __restrict__ idx_q_f16,   // [T, 4, 128] fp16
    __half*       __restrict__ idx_k_cache, // [max_seq, 128] fp16
    int T, int pos0
) {
    const int h = blockIdx.x; // 0..3=Q, 4=K
    const int t = blockIdx.y; // 0..T-1
    const int d = threadIdx.x; // 0..127
    const int wid = d >> 5, lane = d & 31;

    float x = idx_qk[(int64_t)t * 640 + h * 128 + d];
    float ss = x * x;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[4];
    __shared__ float sx[64];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sr[lane] : 0.0f;
        s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
        if (lane == 0) sr[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();
    float w = __half2float((h < 4) ? iq_norm[d] : ik_norm[d]);
    float xn = x * sr[0] * w;
    if (d < 64) sx[d] = xn;
    __syncthreads();
    float out_v = xn;
    if (d < 32) {
        float cs = __half2float(cos_cache[(int64_t)(pos0 + t) * 32 + d]);
        float sn = __half2float(sin_cache[(int64_t)(pos0 + t) * 32 + d]);
        out_v = sx[d] * cs - sx[d + 32] * sn;
    } else if (d < 64) {
        int j = d - 32;
        float cs = __half2float(cos_cache[(int64_t)(pos0 + t) * 32 + j]);
        float sn = __half2float(sin_cache[(int64_t)(pos0 + t) * 32 + j]);
        out_v = sx[d] * cs + sx[j] * sn;
    }
    if (h < 4) idx_q_f16[((int64_t)t * 4 + h) * 128 + d] = __float2half(out_v);
    else       idx_k_cache[(int64_t)(pos0 + t) * 128 + d] = __float2half(out_v);
}

// Pool K groups (4 tokens -> 1 group, grid=(n_kgrp_new), block=128)
__global__ __launch_bounds__(128, 4)
void i4_prefill_qsa_idx_pool_k_kernel(
    const __half* __restrict__ idx_k_cache, // [max_seq, 128]
    __half*       __restrict__ idx_k_grp,   // [max_seq/4, 128]
    int g0, int kv_len
) {
    const int g = g0 + blockIdx.x;
    const int d = threadIdx.x;
    const int base = g * 4;
    float s = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (base + k < kv_len) s += __half2float(idx_k_cache[(int64_t)(base + k) * 128 + d]);
    }
    idx_k_grp[(int64_t)g * 128 + d] = __float2half(s * 0.25f);
}

// Pool Q blocks (32 tokens -> 1 query block, grid=(4, n_qb), block=128)
__global__ __launch_bounds__(128, 4)
void i4_prefill_qsa_idx_pool_q_kernel(
    const __half* __restrict__ idx_q_f16, // [T, 4, 128]
    __half*       __restrict__ q_blk,     // [n_qb, 4, 128]
    int T
) {
    const int h  = blockIdx.x; // 0..3
    const int qb = blockIdx.y; // 0..n_qb-1
    const int d  = threadIdx.x;
    const int t0 = qb * 32;
    const int te = min(T, t0 + 32);
    float s = 0.0f;
    for (int t = t0; t < te; ++t) {
        s += __half2float(idx_q_f16[((int64_t)t * 4 + h) * 128 + d]);
    }
    q_blk[((int64_t)qb * 4 + h) * 128 + d] = __float2half(s * (1.0f / 32.0f));
}

// Fused MoE Router Softmax + TopK-8 + Normalize + Histogram (grid=T, block=256)
__global__ __launch_bounds__(256, 4)
void i4_prefill_moe_route_topk8_count_kernel(
    const float* __restrict__ logits,  // [T, 256]
    int32_t*     __restrict__ top_exp, // [T, 8]
    float*       __restrict__ top_w,   // [T, 8]
    int32_t*     __restrict__ counts,  // [256] pre-zeroed!
    int T
) {
    const int t = blockIdx.x;
    const int e = threadIdx.x; // 0..255
    const int wid = e >> 5, lane = e & 31;

    float z = logits[(int64_t)t * 256 + e];
    float mx = z;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) mx = fmaxf(mx, __shfl_xor(mx, sh, 32));
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) s_val[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e30f;
        v = fmaxf(v, __shfl_xor(v, 4, 8));
        v = fmaxf(v, __shfl_xor(v, 2, 8));
        v = fmaxf(v, __shfl_xor(v, 1, 8));
        if (lane == 0) s_val[0] = v;
    }
    __syncthreads();
    float ex = __expf(z - s_val[0]);
    float sm = ex;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) sm += __shfl_xor(sm, sh, 32);
    if (lane == 0) s_val[wid] = sm;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : 0.0f;
        v += __shfl_xor(v, 4, 8); v += __shfl_xor(v, 2, 8); v += __shfl_xor(v, 1, 8);
        if (lane == 0) s_val[0] = 1.0f / v;
    }
    __syncthreads();
    float p = ex * s_val[0];

    __shared__ int32_t sel_e[8];
    __shared__ float   sel_w[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float bv = p; int32_t bi = e;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            float ov = __shfl_xor(bv, sh, 32);
            int32_t oi = __shfl_xor(bi, sh, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? s_val[lane] : -1.0f;
            int32_t i = (lane < 8) ? s_idx[lane] : 999;
            #pragma unroll
            for (int sh = 4; sh >= 1; sh >>= 1) {
                float ov = __shfl_xor(v, sh, 8);
                int32_t oi = __shfl_xor(i, sh, 8);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0) { sel_e[k] = i; sel_w[k] = v; }
        }
        __syncthreads();
        if (e == sel_e[k]) p = -1.0f;
    }

    if (e < 8) {
        float wsum = sel_w[0] + sel_w[1] + sel_w[2] + sel_w[3] + sel_w[4] + sel_w[5] + sel_w[6] + sel_w[7];
        int32_t ex_id = sel_e[e];
        top_exp[(int64_t)t * 8 + e] = ex_id;
        top_w[(int64_t)t * 8 + e]   = sel_w[e] / wsum;
        atomicAdd(&counts[ex_id], 1);
    }
}

// Prefix-sum counts -> offsets + build tiles + reset counts & cursor to 0! (grid=1, block=256)
__global__ void i4_prefill_moe_prefix_tiles_kernel(
    int32_t* __restrict__ counts,   // [256] -> zeroed at exit!
    int32_t* __restrict__ offsets,  // [256]
    int32_t* __restrict__ cursor,   // [256] -> zeroed!
    int32_t* __restrict__ tile_exp,
    int32_t* __restrict__ tile_off,
    int32_t* __restrict__ tile_len,
    int32_t* __restrict__ d_ntiles,
    int bm
) {
    const int e = threadIdx.x;
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[256];
    __shared__ int32_t s_nt[256];
    __shared__ int32_t s_toff[256];
    int32_t c = counts[e];
    s_cnt[e] = c;
    counts[e] = 0;
    cursor[e] = 0;
    s_nt[e] = (c + bm - 1) / bm;
    __syncthreads();
    if (e == 0) {
        int32_t off = 0, toff = 0;
        for (int i = 0; i < 256; ++i) {
            s_off[i] = off;
            s_toff[i] = toff;
            off += s_cnt[i];
            toff += s_nt[i];
        }
        d_ntiles[0] = toff;
    }
    __syncthreads();
    offsets[e] = s_off[e];
    int nt = s_nt[e];
    int tb = s_toff[e];
    int ob = s_off[e];
    for (int k = 0; k < nt; ++k) {
        tile_exp[tb + k] = e;
        tile_off[tb + k] = ob + k * bm;
        int rem = c - k * bm;
        tile_len[tb + k] = (rem < bm) ? rem : bm;
    }
}

// Scatter (tok, w) into expert buckets (grid=ceil(T*8/256), block=256)
__global__ __launch_bounds__(256, 4)
void i4_prefill_moe_scatter_kernel(
    const int32_t* __restrict__ top_exp,    // [T*8]
    const float*   __restrict__ top_w,      // [T*8]
    const int32_t* __restrict__ offsets,    // [256]
    int32_t*       __restrict__ cursor,     // [256]
    int32_t*       __restrict__ sorted_tok, // [T*8]
    float*         __restrict__ sorted_w,   // [T*8]
    int total
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total) return;
    int32_t e = top_exp[idx];
    int32_t pos = offsets[e] + atomicAdd(&cursor[e], 1);
    sorted_tok[pos] = idx >> 3;
    sorted_w[pos] = top_w[idx];
}

// ---------------------------------------------------------------------------
// R9 Prefill Kernels:
//  1) i4_wmma_hc_down_gate_1pass_64x260_kernel: 1-pass HC down+gate for M>2048 (5x fewer norm_f16 DRAM reads!)
//  2) i4_wmma_moe_down_64x128_atomic_kernel: BM=64 half-tile MoE down atomic (96 VGPRs, 28 KB LDS, 8 waves/SIMD!)
//  3) i4_prefill_shared_gate_vec_kernel + i4_wmma_dense_gemm_128x128_scaled_kernel: fuses sh_dn * sg -> delta_out!
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2)
void i4_wmma_hc_down_gate_1pass_64x260_kernel(
    const _Float16* __restrict__ A,        // [M, 8192] fp16
    const uint8_t*  __restrict__ w_q4,     // [N, 4096] (N=260 or 256)
    const __half*   __restrict__ w_sc,     // [N, 256]
    _Float16*       __restrict__ down_act, // [M, 256] fp16
    float*          __restrict__ inj_out,  // [M, 4] fp32 or nullptr
    int M, int N
) {
    constexpr int BM = 64, A_STRIDE = 72, B_STRIDE = 72;
    const int bm   = blockIdx.y * BM;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wy   = wid >> 2;
    const int wx   = wid & 3;
    const int lane_r = lane & 15, lane_h = lane >> 4;
    const bool has_inj = (N > 256 && inj_out != nullptr);

    __shared__ _Float16 sA[BM * A_STRIDE];
    __shared__ _Float16 sB[256 * B_STRIDE];
    __shared__ _Float16 sB_inj[16 * B_STRIDE];
    if (tid < 128) {
        *reinterpret_cast<v4i*>(sB_inj + (tid >> 3) * B_STRIDE + (tid & 7) * 8) = v4i{0,0,0,0};
    }

    float8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = {0,0,0,0,0,0,0,0};
    float8 acc_inj[2];
    acc_inj[0] = {0,0,0,0,0,0,0,0};
    acc_inj[1] = {0,0,0,0,0,0,0,0};

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const v4i* w_row = reinterpret_cast<const v4i*>(w_q4 + (int64_t)tid * 4096);
    const __half* s_row = w_sc + (int64_t)tid * 256;
    _Float16* b_dst0 = sB + tid * B_STRIDE;
    _Float16* b_dst1 = b_dst0 + 32;

    const bool is_inj_ld = (has_inj && tid < 8);
    const int inj_r = tid >> 1, inj_g = tid & 1;
    const v4i* wi_row = is_inj_ld ? reinterpret_cast<const v4i*>(w_q4 + (int64_t)(256 + inj_r) * 4096) : nullptr;
    const __half* si_row = is_inj_ld ? (w_sc + (int64_t)(256 + inj_r) * 256) : nullptr;

    v4i ar0 = (bm + a_r < M)      ? *reinterpret_cast<const v4i*>(A + (int64_t)(bm + a_r) * 8192 + a_c) : v4i{0,0,0,0};
    v4i ar1 = (bm + 32 + a_r < M) ? *reinterpret_cast<const v4i*>(A + (int64_t)(bm + 32 + a_r) * 8192 + a_c) : v4i{0,0,0,0};
    v4i wr0 = w_row[0], wr1 = w_row[1];
    __half sr0 = s_row[0], sr1 = s_row[1];
    v4i wi_reg = is_inj_ld ? wi_row[inj_g] : v4i{0,0,0,0};
    __half si_reg = is_inj_ld ? si_row[inj_g] : __float2half(0.0f);

    #pragma unroll 1
    for (int kt = 0; kt < 128; ++kt) {
        *reinterpret_cast<v4i*>(sA + (0  + a_r) * A_STRIDE + a_c) = ar0;
        *reinterpret_cast<v4i*>(sA + (32 + a_r) * A_STRIDE + a_c) = ar1;
        i4_dequant32_to_lds_v4i(wr0, sr0, b_dst0);
        i4_dequant32_to_lds_v4i(wr1, sr1, b_dst1);
        if (is_inj_ld) i4_dequant32_to_lds_v4i(wi_reg, si_reg, sB_inj + inj_r * B_STRIDE + inj_g * 32);
        __syncthreads();

        if (kt + 1 < 128) {
            int kn = (kt + 1) * 64;
            ar0 = (bm + a_r < M)      ? *reinterpret_cast<const v4i*>(A + (int64_t)(bm + a_r) * 8192 + kn + a_c) : v4i{0,0,0,0};
            ar1 = (bm + 32 + a_r < M) ? *reinterpret_cast<const v4i*>(A + (int64_t)(bm + 32 + a_r) * 8192 + kn + a_c) : v4i{0,0,0,0};
            int gn = (kt + 1) * 2;
            wr0 = w_row[gn]; wr1 = w_row[gn + 1];
            sr0 = s_row[gn]; sr1 = s_row[gn + 1];
            if (is_inj_ld) { wi_reg = wi_row[gn + inj_g]; si_reg = si_row[gn + inj_g]; }
        }

        #pragma unroll 1
        for (int kk = 0; kk < 64; kk += 16) {
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 0  + lane_r) * A_STRIDE + kk);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 16 + lane_r) * A_STRIDE + kk);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half16 bf = *reinterpret_cast<const half16*>(sB + (wx * 64 + j * 16 + lane_r) * B_STRIDE + kk);
                acc[0][j] = wmma_f16(af0, bf, acc[0][j]);
                acc[1][j] = wmma_f16(af1, bf, acc[1][j]);
            }
            if (has_inj && wx == 0) {
                half16 bfi = *reinterpret_cast<const half16*>(sB_inj + lane_r * B_STRIDE + kk);
                acc_inj[0] = wmma_f16(af0, bfi, acc_inj[0]);
                acc_inj[1] = wmma_f16(af1, bfi, acc_inj[1]);
            }
        }
        if (kt + 1 < 128) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = wx * 64 + j * 16 + lane_r;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = bm + wy * 32 + i * 16 + e * 2 + lane_h;
                if (row < M) {
                    float v = acc[i][j][e] * 0.25f;
                    down_act[(int64_t)row * 256 + col] = (_Float16)(v / (1.0f + __expf(-v)));
                }
            }
        }
        if (has_inj && wx == 0 && lane_r < 4) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = bm + wy * 32 + i * 16 + e * 2 + lane_h;
                if (row < M) {
                    float v = acc_inj[i][e] * 0.25f;
                    inj_out[(int64_t)row * 4 + lane_r] = (1.0f / (1.0f + __expf(-v))) * 2.0f;
                }
            }
        }
    }
}

// High-occupancy BM=64 half-tile MoE down atomic (96 VGPRs, 28 KB LDS -> 8 waves/SIMD, zero extra tile builder!)
// grid=(16, max_tiles, 2): blockIdx.z=0 handles rows [0..63], blockIdx.z=1 handles rows [64..127] (skips if tlen<=64!)
__global__ __launch_bounds__(256, 2)
void i4_wmma_moe_down_64x128_atomic_kernel(
    const _Float16* __restrict__ A,         // [T*8, 512] fp16
    const uint8_t*  __restrict__ w_q4,      // [256, 2048, 256]
    const __half*   __restrict__ w_sc,      // [256, 2048, 16]
    float*          __restrict__ delta_out, // [T, 2048] fp32
    const int32_t*  __restrict__ tok_ids,
    const float*    __restrict__ sorted_w,
    const int32_t*  __restrict__ tile_exp,
    const int32_t*  __restrict__ tile_off,
    const int32_t*  __restrict__ tile_len,
    const int32_t*  __restrict__ d_ntiles
) {
    const int tid_tile = blockIdx.y;
    if (tid_tile >= d_ntiles[0]) return;
    const int tlen_full = tile_len[tid_tile];
    const int half_id = blockIdx.z; // 0 or 1
    const int r_start = half_id * 64;
    if (r_start >= tlen_full) return;
    const int tlen = min(64, tlen_full - r_start);
    const int toff = tile_off[tid_tile] + r_start;
    const int exp  = tile_exp[tid_tile];

    constexpr int BM = 64, BN = 128, A_STRIDE = 72, B_STRIDE = 72;
    const int bn = blockIdx.x * BN;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wy = wid >> 2, wx = wid & 3;
    const int lane_r = lane & 15, lane_h = lane >> 4;

    __shared__ _Float16 sA[BM * A_STRIDE];
    __shared__ _Float16 sB[BN * B_STRIDE];
    __shared__ float    s_rw[BM];
    __shared__ int32_t  s_tk[BM];
    if (tid < BM) {
        s_rw[tid] = (tid < tlen) ? sorted_w[toff + tid] : 0.0f;
        s_tk[tid] = (tid < tlen) ? tok_ids[toff + tid] : -1;
    }

    float8 acc[2][2];
    acc[0][0] = {0,0,0,0,0,0,0,0}; acc[0][1] = {0,0,0,0,0,0,0,0};
    acc[1][0] = {0,0,0,0,0,0,0,0}; acc[1][1] = {0,0,0,0,0,0,0,0};

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const int b_r = tid >> 1, b_g = tid & 1;
    const int64_t row_id = (int64_t)exp * 2048 + (bn + b_r);
    const v4i* w_row = reinterpret_cast<const v4i*>(w_q4 + row_id * 256);
    const __half* s_row = w_sc + row_id * 16;
    _Float16* b_dst = sB + b_r * B_STRIDE + b_g * 32;

    v4i ar0 = (a_r < tlen)      ? *reinterpret_cast<const v4i*>(A + (int64_t)(toff + a_r) * 512 + a_c) : v4i{0,0,0,0};
    v4i ar1 = (32 + a_r < tlen) ? *reinterpret_cast<const v4i*>(A + (int64_t)(toff + 32 + a_r) * 512 + a_c) : v4i{0,0,0,0};
    v4i w_reg = w_row[b_g]; __half s_reg = s_row[b_g];

    #pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        *reinterpret_cast<v4i*>(sA + (0  + a_r) * A_STRIDE + a_c) = ar0;
        *reinterpret_cast<v4i*>(sA + (32 + a_r) * A_STRIDE + a_c) = ar1;
        i4_dequant32_to_lds_v4i(w_reg, s_reg, b_dst);
        __syncthreads();
        if (kt + 1 < 8) {
            int kn = (kt + 1) * 64;
            ar0 = (a_r < tlen)      ? *reinterpret_cast<const v4i*>(A + (int64_t)(toff + a_r) * 512 + kn + a_c) : v4i{0,0,0,0};
            ar1 = (32 + a_r < tlen) ? *reinterpret_cast<const v4i*>(A + (int64_t)(toff + 32 + a_r) * 512 + kn + a_c) : v4i{0,0,0,0};
            int gn = (kn >> 5) + b_g;
            w_reg = w_row[gn]; s_reg = s_row[gn];
        }
        #pragma unroll 1
        for (int kk = 0; kk < 64; kk += 16) {
            half16 bf0 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 0  + lane_r) * B_STRIDE + kk);
            half16 bf1 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 16 + lane_r) * B_STRIDE + kk);
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 0  + lane_r) * A_STRIDE + kk);
            acc[0][0] = wmma_f16(af0, bf0, acc[0][0]); acc[0][1] = wmma_f16(af0, bf1, acc[0][1]);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy * 32 + 16 + lane_r) * A_STRIDE + kk);
            acc[1][0] = wmma_f16(af1, bf0, acc[1][0]); acc[1][1] = wmma_f16(af1, bf1, acc[1][1]);
        }
        if (kt + 1 < 8) __syncthreads();
    }

    const int col0 = bn + wx * 32 + lane_r, col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r_base = wy * 32 + i * 16;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = r_base + e * 2 + lane_h;
            if (rl < tlen) {
                int tk = s_tk[rl];
                float rw = s_rw[rl];
                atomicAdd(&delta_out[(int64_t)tk * 2048 + col0], acc[i][0][e] * rw);
                atomicAdd(&delta_out[(int64_t)tk * 2048 + col1], acc[i][1][e] * rw);
            }
        }
    }
}

// Compute sg[t] = sigmoid(dot(mixed_f16[t], sh_gate)) -> [T] fp32 (eliminates 67 MB sh_down_out R+W!)
__global__ __launch_bounds__(256, 4)
void i4_prefill_shared_gate_vec_kernel(
    const __half* __restrict__ mixed_f16, // [T, 2048]
    const float*  __restrict__ sh_gate,   // [2048]
    float*        __restrict__ sg_out,    // [T]
    int T
) {
    const int t = blockIdx.x;
    const int tx = threadIdx.x; // 0..255 -> 8 elems/thread = 2048
    const int wid = tx >> 5, lane = tx & 31;
    const __half* mp = mixed_f16 + (int64_t)t * 2048;
    float s = 0.0f;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int off = (i * 256 + tx) * 4;
        const __half2* mh = reinterpret_cast<const __half2*>(mp + off);
        float2 m0 = __half22float2(mh[0]), m1 = __half22float2(mh[1]);
        v4f gv = *reinterpret_cast<const v4f*>(sh_gate + off);
        s += m0.x * gv[0] + m0.y * gv[1] + m1.x * gv[2] + m1.y * gv[3];
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) s += __shfl_xor(s, sh, 32);
    __shared__ float sr[8];
    if (lane == 0) sr[wid] = s;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sr[lane] : 0.0f;
        v += __shfl_xor(v, 4, 8); v += __shfl_xor(v, 2, 8); v += __shfl_xor(v, 1, 8);
        if (lane == 0) sg_out[t] = 1.0f / (1.0f + __expf(-v));
    }
}

// Fused WMMA Shared Down [M, 512] x [512, 2048] * sg[row] -> delta_out[M, 2048] fp32 directly!
__global__ __launch_bounds__(256, 2)
void i4_wmma_shared_down_scaled_128x128_kernel(
    const _Float16* __restrict__ A,        // [M, 512] fp16
    const uint8_t*  __restrict__ w_q4,     // [2048, 256]
    const __half*   __restrict__ w_sc,     // [2048, 16]
    const float*    __restrict__ sg_vec,   // [M] fp32
    float*          __restrict__ delta_out,// [M, 2048] fp32
    int M
) {
    constexpr int BM = 128, BN = 128, BK = 64, A_STRIDE = 72, B_STRIDE = 72;
    const int bn = blockIdx.x * BN, bm = blockIdx.y * BM;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wy = wid >> 1, wx = wid & 1;
    const int lane_r = lane & 15, lane_h = lane >> 4;

    __shared__ _Float16 sA[BM * A_STRIDE];
    __shared__ _Float16 sB[BN * B_STRIDE];
    __shared__ float s_sg[BM];
    if (tid < BM) s_sg[tid] = (bm + tid < M) ? sg_vec[bm + tid] : 0.0f;

    float8 acc[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j) acc[i][j] = {0,0,0,0,0,0,0,0};

    const int a_r = tid >> 3, a_c = (tid & 7) * 8;
    const int b_r = tid >> 1, b_g = tid & 1;
    const int nr = bn + b_r;
    const v4i* w_row = reinterpret_cast<const v4i*>(w_q4 + (int64_t)nr * 256);
    const __half* s_row = w_sc + (int64_t)nr * 16;
    _Float16* b_dst = sB + b_r * B_STRIDE + b_g * 32;

    v4i ar[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) { int mr = bm + r*32 + a_r; ar[r] = (mr < M) ? *reinterpret_cast<const v4i*>(A + (int64_t)mr*512 + a_c) : v4i{0,0,0,0}; }
    v4i wr = w_row[b_g]; __half sr = s_row[b_g];

    #pragma unroll 1
    for (int kt = 0; kt < 8; ++kt) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) *reinterpret_cast<v4i*>(sA + (r*32 + a_r)*A_STRIDE + a_c) = ar[r];
        i4_dequant32_to_lds_v4i(wr, sr, b_dst);
        __syncthreads();
        if (kt + 1 < 8) {
            int kn = (kt + 1) * BK;
            #pragma unroll
            for (int r = 0; r < 4; ++r) { int mr = bm + r*32 + a_r; ar[r] = (mr < M) ? *reinterpret_cast<const v4i*>(A + (int64_t)mr*512 + kn + a_c) : v4i{0,0,0,0}; }
            int gn = (kn >> 5) + b_g;
            wr = w_row[gn]; sr = s_row[gn];
        }
        #pragma unroll 1
        for (int kk = 0; kk < BK; kk += 16) {
            half16 af0 = *reinterpret_cast<const half16*>(sA + (wy*32 + 0  + lane_r)*A_STRIDE + kk);
            half16 af1 = *reinterpret_cast<const half16*>(sA + (wy*32 + 16 + lane_r)*A_STRIDE + kk);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                half16 bf = *reinterpret_cast<const half16*>(sB + (wx*64 + j*16 + lane_r)*B_STRIDE + kk);
                acc[0][j] = wmma_f16(af0, bf, acc[0][j]);
                acc[1][j] = wmma_f16(af1, bf, acc[1][j]);
            }
        }
        if (kt + 1 < 8) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int col = bn + wx*64 + j*16 + lane_r;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int r_loc = wy*32 + i*16 + e*2 + lane_h;
                int row = bm + r_loc;
                if (row < M) delta_out[(int64_t)row * 2048 + col] = acc[i][j][e] * s_sg[r_loc];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// R10 Kernels:
//  1) GQA-8 Split-KV Flash-Decoding for Target QSA (T=1 scalar 4.17x + T=2..8 WMMA 3.38x @ 32K!)
//  2) GQA-8 Split-KV WMMA Flash-Decoding for DFlash2 Draft Attention (15x faster @ 32K!)
//  3) Fused Prefill GDN ab_beta_g WMMA (1.84x faster, eliminates matmul+contiguous+Triton!)
// ---------------------------------------------------------------------------
constexpr int I4_SPLITKV_S = 32;

__global__ __launch_bounds__(256, 4)
void i4_qsa_gqa8_splitkv_t1_s1_kernel(
    const __half*  __restrict__ q_f16,
    const __half*  __restrict__ k_cache,
    const __half*  __restrict__ v_cache,
    const int32_t* __restrict__ d_pos0,
    float*         __restrict__ part_o,
    float*         __restrict__ part_ml
) {
    const int hkv = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int h   = hkv * 8 + wid;
    const int kv_len = d_pos0[0] + 1;

    const int chunk = max(4, ((kv_len + I4_SPLITKV_S - 1) / I4_SPLITKV_S + 3) & ~3);
    const int p0 = sp * chunk;
    const int p1 = min(kv_len, p0 + chunk);
    const int64_t ml_off = ((int64_t)h * I4_SPLITKV_S + sp) * 2;
    if (p0 >= p1) {
        if (lane == 0) { part_ml[ml_off] = -1e30f; part_ml[ml_off + 1] = 0.0f; }
        return;
    }

    const __half* qp = q_f16 + (int64_t)h * 256 + lane * 8;
    v4i qv_raw = *reinterpret_cast<const v4i*>(qp);
    const __half2* qh2 = reinterpret_cast<const __half2*>(&qv_raw);
    float qr[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(qh2[i]);
        qr[2*i] = f.x * 0.0625f; qr[2*i + 1] = f.y * 0.0625f;
    }

    float acc[8] = {0,0,0,0,0,0,0,0};
    float m_i = -1e30f, l_i = 0.0f;
    __shared__ __half sK[4][256];
    __shared__ __half sV[4][256];
    const int ld_tok = tid >> 5, ld_col = (tid & 31) * 8;
    const bool ld_is_v = (ld_tok >= 4);
    const int ld_dt = ld_tok & 3;

    #pragma unroll 1
    for (int p = p0; p < p1; p += 4) {
        int pk = p + ld_dt;
        if (pk < p1) {
            const __half* src = (ld_is_v ? v_cache : k_cache) + ((int64_t)pk * 2 + hkv) * 256 + ld_col;
            v4i tmp = *reinterpret_cast<const v4i*>(src);
            if (ld_is_v) *reinterpret_cast<v4i*>(&sV[ld_dt][ld_col]) = tmp;
            else         *reinterpret_cast<v4i*>(&sK[ld_dt][ld_col]) = tmp;
        }
        __syncthreads();
        int n_cur = min(4, p1 - p);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b >= n_cur) break;
            v4i kv = *reinterpret_cast<const v4i*>(&sK[b][lane * 8]);
            const __half2* kh2 = reinterpret_cast<const __half2*>(&kv);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 kf = __half22float2(kh2[i]);
                dot += qr[2*i] * kf.x + qr[2*i + 1] * kf.y;
            }
            #pragma unroll
            for (int sh = 16; sh >= 1; sh >>= 1) dot += __shfl_xor(dot, sh, 32);
            float m_new = fmaxf(m_i, dot);
            float alpha = __expf(m_i - m_new);
            float w = __expf(dot - m_new);
            l_i = l_i * alpha + w;
            m_i = m_new;
            v4i vv = *reinterpret_cast<const v4i*>(&sV[b][lane * 8]);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 vf = __half22float2(vh2[i]);
                acc[2*i]     = acc[2*i]     * alpha + w * vf.x;
                acc[2*i + 1] = acc[2*i + 1] * alpha + w * vf.y;
            }
        }
        __syncthreads();
    }
    float* po = part_o + ((int64_t)h * I4_SPLITKV_S + sp) * 256 + lane * 8;
    *reinterpret_cast<v4f*>(po)     = v4f{acc[0], acc[1], acc[2], acc[3]};
    *reinterpret_cast<v4f*>(po + 4) = v4f{acc[4], acc[5], acc[6], acc[7]};
    if (lane == 0) { part_ml[ml_off] = m_i; part_ml[ml_off + 1] = l_i; }
}

__global__ __launch_bounds__(128, 2)
void i4_qsa_gqa8_splitkv_wmma_s1_kernel(
    const _Float16* __restrict__ q_f16,
    const _Float16* __restrict__ k_cache,
    const _Float16* __restrict__ v_cache,
    const int32_t*  __restrict__ d_pos0,
    float*          __restrict__ part_o,
    float*          __restrict__ part_ml,
    int T
) {
    const int hkv = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int lane_r = lane & 15, lane_h = lane >> 4;
    const int pos0 = d_pos0[0];
    const int max_kv = pos0 + T;
    const int n_rows = T * 8;

    const int chunk = max(16, ((max_kv + I4_SPLITKV_S - 1) / I4_SPLITKV_S + 15) & ~15);
    const int p0 = sp * chunk;
    const int p1 = min(max_kv, p0 + chunk);

    const int r_warp0 = wid * 16;
    if (p0 >= p1) {
        if (lane < 16 && r_warp0 + lane < n_rows) {
            int r = r_warp0 + lane;
            int t = r >> 3, h = hkv * 8 + (r & 7);
            int64_t ml_off = (((int64_t)t * 16 + h) * I4_SPLITKV_S + sp) * 2;
            part_ml[ml_off] = -1e30f; part_ml[ml_off + 1] = 0.0f;
        }
        return;
    }

    constexpr int K_STR = 264, V_STR = 24;
    __shared__ _Float16 sK[16 * K_STR];
    __shared__ _Float16 sVt[256 * V_STR];
    __shared__ _Float16 sP[4][16 * V_STR];
    __shared__ float    s_m[4][16];
    __shared__ float    s_l[4][16];
    __shared__ float    s_alpha[4][16];

    if (lane < 16) { s_m[wid][lane] = -1e30f; s_l[wid][lane] = 0.0f; }

    float8 acc[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) acc[j] = {0,0,0,0,0,0,0,0};

    const int my_r = r_warp0 + lane_r;
    const bool my_r_valid = (my_r < n_rows);
    const int my_t = my_r >> 3;
    const int my_h = hkv * 8 + (my_r & 7);
    const _Float16* q_row = my_r_valid ? (q_f16 + ((int64_t)my_t * 16 + my_h) * 256) : nullptr;
    const int ld_t = tid >> 5, ld_c = (tid & 31) * 8;

    #pragma unroll 1
    for (int p = p0; p < p1; p += 16) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int dt = it * 4 + ld_t;
            int pk = p + dt;
            if (pk < p1) {
                v4i kv = *reinterpret_cast<const v4i*>(k_cache + ((int64_t)pk * 2 + hkv) * 256 + ld_c);
                *reinterpret_cast<v4i*>(sK + dt * K_STR + ld_c) = kv;
                v4i vv = *reinterpret_cast<const v4i*>(v_cache + ((int64_t)pk * 2 + hkv) * 256 + ld_c);
                const _Float16* vp = reinterpret_cast<const _Float16*>(&vv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sVt[(ld_c + j) * V_STR + dt] = vp[j];
            } else {
                *reinterpret_cast<v4i*>(sK + dt * K_STR + ld_c) = v4i{0,0,0,0};
                #pragma unroll
                for (int j = 0; j < 8; ++j) sVt[(ld_c + j) * V_STR + dt] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        if (r_warp0 < n_rows) {
            float8 sc = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kk = 0; kk < 256; kk += 16) {
                half16 af = my_r_valid ? *reinterpret_cast<const half16*>(q_row + kk) : half16{0};
                half16 bf = *reinterpret_cast<const half16*>(sK + lane_r * K_STR + kk);
                sc = wmma_f16(af, bf, sc);
            }
            int kv_pos = p + lane_r;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int rl = e * 2 + lane_h;
                int rg = r_warp0 + rl;
                int rt = rg >> 3;
                bool valid = (rg < n_rows) && (kv_pos < p1) && (kv_pos <= pos0 + rt);
                float v = valid ? (sc[e] * 0.0625f) : -1e30f;
                float rmax = v;
                #pragma unroll
                for (int sh = 8; sh >= 1; sh >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, sh, 16));
                float m_old = s_m[wid][rl];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_new > -1e29f && m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                float pv = (valid && m_new > -1e29f) ? __expf(v - m_new) : 0.0f;
                float psum = pv;
                #pragma unroll
                for (int sh = 8; sh >= 1; sh >>= 1) psum += __shfl_xor(psum, sh, 16);
                if (lane_r == 0) {
                    s_m[wid][rl] = m_new;
                    s_l[wid][rl] = s_l[wid][rl] * alpha + psum;
                    s_alpha[wid][rl] = alpha;
                }
                sP[wid][rl * V_STR + lane_r] = (_Float16)pv;
            }
            half16 pf = *reinterpret_cast<const half16*>(&sP[wid][lane_r * V_STR]);
            float a_reg[8];
            #pragma unroll
            for (int e = 0; e < 8; ++e) a_reg[e] = s_alpha[wid][e * 2 + lane_h];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) acc[j][e] *= a_reg[e];
                half16 vf = *reinterpret_cast<const half16*>(sVt + (j * 16 + lane_r) * V_STR);
                acc[j] = wmma_f16(pf, vf, acc[j]);
            }
        }
        __syncthreads();
    }

    if (r_warp0 < n_rows) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = e * 2 + lane_h;
            int rg = r_warp0 + rl;
            if (rg < n_rows) {
                int rt = rg >> 3, rh = hkv * 8 + (rg & 7);
                float* po = part_o + (((int64_t)rt * 16 + rh) * I4_SPLITKV_S + sp) * 256;
                #pragma unroll
                for (int j = 0; j < 16; ++j) po[j * 16 + lane_r] = acc[j][e];
                if (lane_r == 0) {
                    int64_t ml_off = (((int64_t)rt * 16 + rh) * I4_SPLITKV_S + sp) * 2;
                    part_ml[ml_off] = s_m[wid][rl];
                    part_ml[ml_off + 1] = s_l[wid][rl];
                }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void i4_qsa_gqa8_splitkv_stage2_kernel(
    const float* __restrict__ part_o, const float* __restrict__ part_ml, const float* __restrict__ gate_buf,
    int32_t* __restrict__ qi_4k, float* __restrict__ sc_4k, float* __restrict__ sm_4k,
    int T, int gate_stride, int gate_off
) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x;
    const int wid = d >> 5, lane = d & 31;
    __shared__ float sm[I4_SPLITKV_S], sl[I4_SPLITKV_S], s_w[I4_SPLITKV_S];
    const float* ml_base = part_ml + ((int64_t)t * 16 + h) * I4_SPLITKV_S * 2;
    if (d < I4_SPLITKV_S) { sm[d] = ml_base[d * 2]; sl[d] = ml_base[d * 2 + 1]; }
    __syncthreads();
    if (wid == 0) {
        float m = sm[lane], l = sl[lane];
        float mx = m;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) mx = fmaxf(mx, __shfl_xor(mx, sh, 32));
        float ew = (l > 0.0f) ? __expf(m - mx) : 0.0f;
        float tot_l = ew * l;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) tot_l += __shfl_xor(tot_l, sh, 32);
        s_w[lane] = (tot_l > 0.0f) ? (ew / tot_l) : 0.0f;
    }
    __syncthreads();
    const float* po_base = part_o + ((int64_t)t * 16 + h) * I4_SPLITKV_S * 256;
    float out_v = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < I4_SPLITKV_S; ++s) {
        float w = s_w[s];
        if (w > 0.0f) out_v += po_base[(int64_t)s * 256 + d] * w;
    }
    float g = gate_buf[(int64_t)t * gate_stride + gate_off + h * 256 + d];
    float y = out_v * (1.0f / (1.0f + __expf(-g)));
    int64_t goff = (int64_t)t * 128 + h * 8 + wid;
    i4_warp_quant32(y, qi_4k + goff * 8, sc_4k + goff, sm_4k + goff, lane);
}

// DFlash2 GQA-8 Split-KV WMMA Flash-Decoding (HD=128, B=8 -> 64 rows, 15x faster @ 32K!)
__global__ __launch_bounds__(128, 4)
void i4_dfl_attn_gqa8_splitkv_wmma_s1_kernel(
    const _Float16* __restrict__ qb,           // [8, 16, 128]
    const _Float16* __restrict__ ctx_k,        // [max_seq, 2, 128]
    const _Float16* __restrict__ ctx_v,        // [max_seq, 2, 128]
    const _Float16* __restrict__ blk_k,        // [8, 2, 128]
    const _Float16* __restrict__ blk_v,        // [8, 2, 128]
    const int32_t*  __restrict__ d_anchor_pos, // [1] (= P)
    float*          __restrict__ part_o,       // [8, 16, I4_SPLITKV_S, 128]
    float*          __restrict__ part_ml       // [8, 16, I4_SPLITKV_S, 2]
) {
    const int hkv = blockIdx.x, sp = blockIdx.y;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int lane_r = lane & 15, lane_h = lane >> 4;
    const int P = d_anchor_pos[0];
    const int max_kv = P + 8;

    const int chunk = max(16, ((max_kv + I4_SPLITKV_S - 1) / I4_SPLITKV_S + 15) & ~15);
    const int p0 = sp * chunk;
    const int p1 = min(max_kv, p0 + chunk);
    const int r_warp0 = wid * 16;
    if (p0 >= p1) {
        if (lane < 16) {
            int r = r_warp0 + lane;
            int b = r >> 3, h = hkv * 8 + (r & 7);
            int64_t ml_off = (((int64_t)b * 16 + h) * I4_SPLITKV_S + sp) * 2;
            part_ml[ml_off] = -1e30f; part_ml[ml_off + 1] = 0.0f;
        }
        return;
    }

    constexpr int K_STR = 136, V_STR = 24;
    __shared__ _Float16 sK[16 * K_STR];   // 4,352 B
    __shared__ _Float16 sVt[128 * V_STR]; // 6,144 B
    __shared__ _Float16 sP[4][16 * V_STR];// 3,072 B -> Total 13.8 KB!
    __shared__ float    s_m[4][16], s_l[4][16], s_alpha[4][16];
    if (lane < 16) { s_m[wid][lane] = -1e30f; s_l[wid][lane] = 0.0f; }

    float8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = {0,0,0,0,0,0,0,0};

    const int my_r = r_warp0 + lane_r;
    const int my_b = my_r >> 3, my_h = hkv * 8 + (my_r & 7);
    const _Float16* q_row = qb + ((int64_t)my_b * 16 + my_h) * 128;

    // 128 threads load 16 tokens x 128 halves = 2,048 halves = 2 v4i/thread!
    // 1 token = 16 v4i -> 128 threads load 8 tokens/iter -> 2 iters for 16 tokens!
    const int ld_t = tid >> 4;       // 0..7
    const int ld_c = (tid & 15) * 8; // 0..120
    const float scale = 0.08838834764831845f;

    #pragma unroll 1
    for (int p = p0; p < p1; p += 16) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int dt = it * 8 + ld_t;
            int pk = p + dt;
            if (pk < p1) {
                const _Float16* kp = (pk < P) ? (ctx_k + ((int64_t)pk * 2 + hkv) * 128 + ld_c)
                                              : (blk_k + ((int64_t)(pk - P) * 2 + hkv) * 128 + ld_c);
                const _Float16* vp = (pk < P) ? (ctx_v + ((int64_t)pk * 2 + hkv) * 128 + ld_c)
                                              : (blk_v + ((int64_t)(pk - P) * 2 + hkv) * 128 + ld_c);
                *reinterpret_cast<v4i*>(sK + dt * K_STR + ld_c) = *reinterpret_cast<const v4i*>(kp);
                v4i vv = *reinterpret_cast<const v4i*>(vp);
                const _Float16* v_ptr = reinterpret_cast<const _Float16*>(&vv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sVt[(ld_c + j) * V_STR + dt] = v_ptr[j];
            } else {
                *reinterpret_cast<v4i*>(sK + dt * K_STR + ld_c) = v4i{0,0,0,0};
                #pragma unroll
                for (int j = 0; j < 8; ++j) sVt[(ld_c + j) * V_STR + dt] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        float8 sc = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            half16 af = *reinterpret_cast<const half16*>(q_row + kk);
            half16 bf = *reinterpret_cast<const half16*>(sK + lane_r * K_STR + kk);
            sc = wmma_f16(af, bf, sc);
        }
        int kv_pos = p + lane_r;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int rl = e * 2 + lane_h;
            int rb = (r_warp0 + rl) >> 3;
            bool valid = (kv_pos < p1) && (kv_pos <= P + rb);
            float v = valid ? (sc[e] * scale) : -1e30f;
            float rmax = v;
            #pragma unroll
            for (int sh = 8; sh >= 1; sh >>= 1) rmax = fmaxf(rmax, __shfl_xor(rmax, sh, 16));
            float m_old = s_m[wid][rl];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_new > -1e29f && m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
            float pv = (valid && m_new > -1e29f) ? __expf(v - m_new) : 0.0f;
            float psum = pv;
            #pragma unroll
            for (int sh = 8; sh >= 1; sh >>= 1) psum += __shfl_xor(psum, sh, 16);
            if (lane_r == 0) {
                s_m[wid][rl] = m_new;
                s_l[wid][rl] = s_l[wid][rl] * alpha + psum;
                s_alpha[wid][rl] = alpha;
            }
            sP[wid][rl * V_STR + lane_r] = (_Float16)pv;
        }
        half16 pf = *reinterpret_cast<const half16*>(&sP[wid][lane_r * V_STR]);
        float a_reg[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) a_reg[e] = s_alpha[wid][e * 2 + lane_h];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) acc[j][e] *= a_reg[e];
            half16 vf = *reinterpret_cast<const half16*>(sVt + (j * 16 + lane_r) * V_STR);
            acc[j] = wmma_f16(pf, vf, acc[j]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        int rl = e * 2 + lane_h;
        int rg = r_warp0 + rl;
        int rb = rg >> 3, rh = hkv * 8 + (rg & 7);
        float* po = part_o + (((int64_t)rb * 16 + rh) * I4_SPLITKV_S + sp) * 128;
        #pragma unroll
        for (int j = 0; j < 8; ++j) po[j * 16 + lane_r] = acc[j][e];
        if (lane_r == 0) {
            int64_t ml_off = (((int64_t)rb * 16 + rh) * I4_SPLITKV_S + sp) * 2;
            part_ml[ml_off] = s_m[wid][rl];
            part_ml[ml_off + 1] = s_l[wid][rl];
        }
    }
}

__global__ __launch_bounds__(128, 4)
void i4_dfl_attn_gqa8_splitkv_stage2_kernel(
    const float* __restrict__ part_o,  // [8, 16, I4_SPLITKV_S, 128]
    const float* __restrict__ part_ml, // [8, 16, I4_SPLITKV_S, 2]
    int32_t*     __restrict__ qi_2k,   // [8, 64, 8]
    float*       __restrict__ sc_2k,   // [8, 64]
    float*       __restrict__ sm_2k    // [8, 64]
) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x; // 0..127 -> 4 warps = 4 Q8_1 groups!
    const int wid = d >> 5, lane = d & 31;
    __shared__ float sm[I4_SPLITKV_S], sl[I4_SPLITKV_S], s_w[I4_SPLITKV_S];
    const float* ml_base = part_ml + ((int64_t)b * 16 + h) * I4_SPLITKV_S * 2;
    if (d < I4_SPLITKV_S) { sm[d] = ml_base[d * 2]; sl[d] = ml_base[d * 2 + 1]; }
    __syncthreads();
    if (wid == 0) {
        float m = sm[lane], l = sl[lane];
        float mx = m;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) mx = fmaxf(mx, __shfl_xor(mx, sh, 32));
        float ew = (l > 0.0f) ? __expf(m - mx) : 0.0f;
        float tot_l = ew * l;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) tot_l += __shfl_xor(tot_l, sh, 32);
        s_w[lane] = (tot_l > 0.0f) ? (ew / tot_l) : 0.0f;
    }
    __syncthreads();
    const float* po_base = part_o + ((int64_t)b * 16 + h) * I4_SPLITKV_S * 128;
    float out_v = 0.0f;
    #pragma unroll 4
    for (int s = 0; s < I4_SPLITKV_S; ++s) {
        float w = s_w[s];
        if (w > 0.0f) out_v += po_base[(int64_t)s * 128 + d] * w;
    }
    int64_t goff = (int64_t)b * 64 + h * 4 + wid;
    i4_warp_quant32(out_v, qi_2k + goff * 8, sc_2k + goff, sm_2k + goff, lane);
}

// Fused Prefill GDN ab_raw + beta/g WMMA (1.84x faster than PyTorch matmul + 2 contiguous + Triton!)
__global__ __launch_bounds__(256, 2)
void i4_prefill_gdn_ab_beta_g_wmma_kernel(
    const _Float16* __restrict__ mixed_f16,
    const _Float16* __restrict__ ab_f16_t,
    const float*    __restrict__ A_log,
    const float*    __restrict__ dt_bias,
    float*          __restrict__ beta_out,
    float*          __restrict__ g_out,
    int T
) {
    constexpr int BM = 64, BN = 64, A_STR = 72, B_STR = 72;
    const int bm = blockIdx.x * BM;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int wy = wid >> 1, wx = wid & 1;
    const int lane_r = lane & 15, lane_h = lane >> 4;

    __shared__ _Float16 sA[BM * A_STR];
    __shared__ _Float16 sB[BN * B_STR];
    float8 acc[2];
    acc[0] = {0,0,0,0,0,0,0,0}; acc[1] = {0,0,0,0,0,0,0,0};

    const int r0 = tid >> 3, c0 = (tid & 7) * 8;
    #pragma unroll 1
    for (int kt = 0; kt < 32; ++kt) {
        int k_off = kt * 64 + c0;
        *reinterpret_cast<v4i*>(sA + (0  + r0) * A_STR + c0) = (bm + r0 < T)      ? *reinterpret_cast<const v4i*>(mixed_f16 + (int64_t)(bm + r0) * 2048 + k_off) : v4i{0,0,0,0};
        *reinterpret_cast<v4i*>(sA + (32 + r0) * A_STR + c0) = (bm + 32 + r0 < T) ? *reinterpret_cast<const v4i*>(mixed_f16 + (int64_t)(bm + 32 + r0) * 2048 + k_off) : v4i{0,0,0,0};
        *reinterpret_cast<v4i*>(sB + (0  + r0) * B_STR + c0) = *reinterpret_cast<const v4i*>(ab_f16_t + (int64_t)(0  + r0) * 2048 + k_off);
        *reinterpret_cast<v4i*>(sB + (32 + r0) * B_STR + c0) = *reinterpret_cast<const v4i*>(ab_f16_t + (int64_t)(32 + r0) * 2048 + k_off);
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < 64; kk += 16) {
            half16 af = *reinterpret_cast<const half16*>(sA + (wy * 16 + lane_r) * A_STR + kk);
            half16 b0 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 0  + lane_r) * B_STR + kk);
            half16 b1 = *reinterpret_cast<const half16*>(sB + (wx * 32 + 16 + lane_r) * B_STR + kk);
            acc[0] = wmma_f16(af, b0, acc[0]);
            acc[1] = wmma_f16(af, b1, acc[1]);
        }
        if (kt + 1 < 32) __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int h = j * 16 + lane_r;
        float al = (wx == 0) ? -__expf(A_log[h]) : 0.0f;
        float dtb = (wx == 0) ? dt_bias[h] : 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int row = bm + wy * 16 + e * 2 + lane_h;
            if (row < T) {
                float v = acc[j][e];
                if (wx == 0) {
                    float x = v + dtb;
                    float sp = (x > 20.0f) ? x : log1pf(__expf(x));
                    g_out[(int64_t)row * 32 + h] = al * sp;
                } else {
                    beta_out[(int64_t)row * 32 + h] = 1.0f / (1.0f + __expf(-v));
                }
            }
        }
    }
}

// Native HIP BF16 WMMA GDN WY Prep v2 (C=32, coalesced v4f loads, 29.9 KB LDS < 32 KB -> 25.2 ms vs 48.3 ms Triton!)
__global__ __launch_bounds__(128, 2)
void i4_gdn_wy_prep_c32_kernel(
    const float* __restrict__ q_ptr,
    const float* __restrict__ k_ptr,
    const float* __restrict__ v_ptr,
    const float* __restrict__ beta_ptr,
    const float* __restrict__ g_ptr,
    __bf16*      __restrict__ W_ptr,
    __bf16*      __restrict__ U_ptr,
    __bf16*      __restrict__ Qdec_ptr,
    __bf16*      __restrict__ Kscl_ptr,
    __bf16*      __restrict__ QK_ptr,
    float*       __restrict__ gl_exp_ptr,
    int T, int NC, int STRIDE_H
) {
    const int h    = blockIdx.x;
    const int c    = blockIdx.y;
    const int kh   = h >> 1; // ONNX repeat_interleave(2)!
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = lane & 15;
    const int half = lane >> 4;

    const int t0 = c * 32;
    const int c_last = min(31, T - t0 - 1);
    const int64_t hc_idx = (int64_t)h * STRIDE_H + c;
    const int64_t out_base = hc_idx * 32 * 128;

    __shared__ float  s_beta[32], s_gcum[32], s_eg[32], s_kscl[32];
    __shared__ __bf16 sK[32][136];
    __shared__ union { __bf16 sQ[32][136]; float sInvF[32][33]; __bf16 sKT[128][36]; } u1;
    __shared__ union { float sA[32][33];   __bf16 sVT[128][36]; } u2;
    __shared__ __bf16 sInv[32][36];

    if (wid == 0) {
        int ti = t0 + lane;
        float b = (ti < T) ? beta_ptr[(int64_t)ti * 32 + h] : 0.0f;
        float g = (ti < T) ? g_ptr[(int64_t)ti * 32 + h] : 0.0f;
        float gc = g;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            float vg = __shfl_up(gc, d, 32);
            if (lane >= d) gc += vg;
        }
        float g_last = __shfl(gc, c_last, 32);
        s_beta[lane] = b; s_gcum[lane] = gc;
        s_eg[lane]   = __expf(gc);
        s_kscl[lane] = (ti < T) ? __expf(g_last - gc) : 0.0f;
        if (lane == 0) gl_exp_ptr[hc_idx] = __expf(g_last);
    }
    __syncthreads();

    const int col0 = lane * 4;
    #pragma unroll
    for (int row = wid; row < 32; row += 4) {
        int ti = t0 + row;
        float eg = s_eg[row], ks = s_kscl[row];
        __bf16* qd_out = Qdec_ptr + out_base + row * 128 + col0;
        __bf16* ks_out = Kscl_ptr + out_base + row * 128 + col0;
        if (ti < T) {
            v4f kv = *reinterpret_cast<const v4f*>(k_ptr + ((int64_t)ti * 16 + kh) * 128 + col0);
            v4f qv = *reinterpret_cast<const v4f*>(q_ptr + ((int64_t)ti * 16 + kh) * 128 + col0);
            __bf16 kb[4]  = {f2bf(kv[0]), f2bf(kv[1]), f2bf(kv[2]), f2bf(kv[3])};
            __bf16 qb[4]  = {f2bf(qv[0]), f2bf(qv[1]), f2bf(qv[2]), f2bf(qv[3])};
            __bf16 qd[4]  = {f2bf(qv[0]*eg), f2bf(qv[1]*eg), f2bf(qv[2]*eg), f2bf(qv[3]*eg)};
            __bf16 ksb[4] = {f2bf(kv[0]*ks), f2bf(kv[1]*ks), f2bf(kv[2]*ks), f2bf(kv[3]*ks)};
            *reinterpret_cast<uint64_t*>(&sK[row][col0])    = *reinterpret_cast<const uint64_t*>(kb);
            *reinterpret_cast<uint64_t*>(&u1.sQ[row][col0]) = *reinterpret_cast<const uint64_t*>(qb);
            *reinterpret_cast<uint64_t*>(qd_out)            = *reinterpret_cast<const uint64_t*>(qd);
            *reinterpret_cast<uint64_t*>(ks_out)            = *reinterpret_cast<const uint64_t*>(ksb);
        } else {
            uint64_t z = 0;
            *reinterpret_cast<uint64_t*>(&sK[row][col0])    = z;
            *reinterpret_cast<uint64_t*>(&u1.sQ[row][col0]) = z;
            *reinterpret_cast<uint64_t*>(qd_out)            = z;
            *reinterpret_cast<uint64_t*>(ks_out)            = z;
        }
    }
    __syncthreads();

    {
        int wm = (wid >> 1) * 16, wn = (wid & 1) * 16;
        float8 c_kk = {0,0,0,0,0,0,0,0}, c_qk = {0,0,0,0,0,0,0,0};
        #pragma unroll
        for (int kk = 0; kk < 128; kk += 16) {
            bf16x16 k_m = *reinterpret_cast<const bf16x16*>(&sK[wm + r][kk]);
            bf16x16 q_m = *reinterpret_cast<const bf16x16*>(&u1.sQ[wm + r][kk]);
            bf16x16 k_n = *reinterpret_cast<const bf16x16*>(&sK[wn + r][kk]);
            c_kk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(k_m, k_n, c_kk);
            c_qk = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_m, k_n, c_qk);
        }
        int col = wn + r;
        float gc_col = s_gcum[col];
        __bf16* qk_out = QK_ptr + hc_idx * 1024;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            int row = wm + e * 2 + half;
            float diff = s_gcum[row] - gc_col;
            u2.sA[row][col] = (row > col) ? (s_beta[row] * __expf(diff) * c_kk[e]) : 0.0f;
            qk_out[row * 32 + col] = f2bf((row >= col) ? (c_qk[e] * __expf(diff)) : 0.0f);
        }
    }
    __syncthreads();

    if (wid == 0) {
        #pragma unroll
        for (int i = 0; i < 32; ++i) u1.sInvF[i][lane] = (i == lane) ? 1.0f : 0.0f;
        #pragma unroll 1
        for (int i = 1; i < 32; ++i) {
            if (lane < i) {
                float sum = 0.0f;
                for (int j = lane; j < i; ++j) sum += u2.sA[i][j] * u1.sInvF[j][lane];
                u1.sInvF[i][lane] = -sum;
            }
        }
        #pragma unroll
        for (int i = 0; i < 32; ++i) sInv[i][lane] = f2bf(u1.sInvF[i][lane]);
    }
    __syncthreads();

    #pragma unroll
    for (int row = wid; row < 32; row += 4) {
        int ti = t0 + row;
        float b = s_beta[row], beg = b * s_eg[row];
        if (ti < T) {
            v4f vv = *reinterpret_cast<const v4f*>(v_ptr + ((int64_t)ti * 32 + h) * 128 + col0);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                u1.sKT[col0 + j][row] = f2bf(float(sK[row][col0 + j]) * beg);
                u2.sVT[col0 + j][row] = f2bf(vv[j] * b);
            }
        } else {
            __bf16 z = f2bf(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) { u1.sKT[col0 + j][row] = z; u2.sVT[col0 + j][row] = z; }
        }
    }
    __syncthreads();

    const int n_base = wid * 32;
    #pragma unroll
    for (int m_blk = 0; m_blk < 32; m_blk += 16) {
        #pragma unroll
        for (int n_off = 0; n_off < 32; n_off += 16) {
            int n_col = n_base + n_off;
            float8 c_w = {0,0,0,0,0,0,0,0}, c_u = {0,0,0,0,0,0,0,0};
            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                bf16x16 im = *reinterpret_cast<const bf16x16*>(&sInv[m_blk + r][kk]);
                bf16x16 kn = *reinterpret_cast<const bf16x16*>(&u1.sKT[n_col + r][kk]);
                bf16x16 vn = *reinterpret_cast<const bf16x16*>(&u2.sVT[n_col + r][kk]);
                c_w = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(im, kn, c_w);
                c_u = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(im, vn, c_u);
            }
            int col = n_col + r;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                int row = m_blk + e * 2 + half;
                W_ptr[out_base + row * 128 + col] = f2bf(c_w[e]);
                U_ptr[out_base + row * 128 + col] = f2bf(c_u[e]);
            }
        }
    }
}

// Zero-sync 1-block GPU MoE tile builder (eliminates 40 counts.cpu() syncs per prefill chunk!)
__global__ void i4_build_moe_tiles_kernel(
    const int32_t* __restrict__ counts,   // [256]
    int32_t*       __restrict__ tile_exp,
    int32_t*       __restrict__ tile_off,
    int32_t*       __restrict__ tile_len,
    int32_t*       __restrict__ d_ntiles,
    int bm
) {
    if (threadIdx.x != 0) return;
    int off = 0, nt = 0;
    for (int e = 0; e < 256; ++e) {
        int c = counts[e];
        if (c > 0) {
            int p = 0;
            while (p < c) {
                int ln = (c - p < bm) ? (c - p) : bm;
                tile_exp[nt] = e;
                tile_off[nt] = off + p;
                tile_len[nt] = ln;
                ++nt;
                p += ln;
            }
            off += c;
        }
    }
    d_ntiles[0] = nt;
}

// ---------------------------------------------------------------------------
// 6b. Native HIP-Graph Block-Diffusion Drafter Kernels (DFlash2 v64k)
// ---------------------------------------------------------------------------

// Build block_embeds[8, 2048] fp32 on GPU: row 0 = emb[anchor_id[0]], rows 1..7 = emb[mask_id]
__global__ __launch_bounds__(256, 4)
void i4_dfl_build_block_embed_kernel(
    const int32_t* __restrict__ d_anchor_id,
    const __half*  __restrict__ emb_w,       // [V, 2048] fp16
    float*         __restrict__ blk_out,     // [8, 2048] fp32
    int mask_id
) {
    const int b   = blockIdx.x; // 0..7
    const int tid = threadIdx.x; // 0..255 -> 8 halves/thread = 2048
    int64_t tok = (b == 0) ? int64_t(d_anchor_id[0]) : int64_t(mask_id);
    v4i raw = reinterpret_cast<const v4i*>(emb_w + tok * 2048)[tid];
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    float2 f0 = __half22float2(h2[0]), f1 = __half22float2(h2[1]);
    float2 f2 = __half22float2(h2[2]), f3 = __half22float2(h2[3]);
    float* dst = blk_out + (int64_t)b * 2048 + tid * 8;
    *reinterpret_cast<v4f*>(dst)     = v4f{f0.x, f0.y, f1.x, f1.y};
    *reinterpret_cast<v4f*>(dst + 4) = v4f{f2.x, f2.y, f3.x, f3.y};
}

// Quantize FP16 [T, K] directly to Q8_1 (used for ctx_taps [c, 10240] -> fc!)
__global__ __launch_bounds__(32, 8)
void i4_quant_f16_q8_1_kernel(
    const __half* __restrict__ x,      // [T, K] fp16
    int32_t*      __restrict__ qi,     // [T, (K/32)*8]
    float*        __restrict__ sc_out, // [T, K/32]
    float*        __restrict__ sm_out, // [T, K/32]
    int T, int K
) {
    const int g    = blockIdx.x;
    const int t    = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= T) return;
    const int ng = K >> 5;
    float v = __half2float(x[(int64_t)t * K + g * 32 + lane]);
    int64_t g_idx = (int64_t)t * ng + g;
    i4_warp_quant32(v, qi + g_idx * 8, sc_out + g_idx, sm_out + g_idx, lane);
}

// FP32 RMSNorm (H=2048, eps=1e-6, FP32 weight, NO +1) + optional FP32 output + direct Q8_1 output!
// grid=(T), block=(256 = 8 warps -> 8 groups/warp)
__global__ __launch_bounds__(256, 4)
void i4_dfl_rmsnorm_q8_kernel(
    const float* __restrict__ x,        // [T, 2048]
    const float* __restrict__ w_f32,    // [2048]
    float*       __restrict__ out_f32,  // [T, 2048] or nullptr
    int32_t*     __restrict__ qi,       // [T, 64, 8]
    float*       __restrict__ sc,       // [T, 64]
    float*       __restrict__ sm,       // [T, 64]
    int row_off, int T
) {
    const int t    = blockIdx.x;
    if (t >= T) return;
    const int tx   = threadIdx.x;
    const int wid  = tx >> 5;
    const int lane = tx & 31;
    const float* xp = x + (int64_t)(t + row_off) * 2048;

    float xv[8];
    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int col = (wid + i * 8) * 32 + lane;
        float v = xp[col];
        xv[i] = v;
        ss += v * v;
    }
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float s_sum[8];
    if (lane == 0) s_sum[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_sum[lane] : 0.0f;
        #pragma unroll
        for (int sh = 4; sh >= 1; sh >>= 1) v += __shfl_xor(v, sh, 32);
        if (lane == 0) s_sum[0] = rsqrtf(v * (1.0f / 2048.0f) + 1e-6f);
    }
    __syncthreads();
    float inv = s_sum[0];

    float* op = (out_f32 != nullptr) ? (out_f32 + (int64_t)t * 2048) : nullptr;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int g_loc = wid + i * 8;
        int col   = g_loc * 32 + lane;
        float y   = xv[i] * inv * w_f32[col];
        if (op != nullptr) op[col] = y;
        int64_t g_idx = (int64_t)t * 64 + g_loc;
        i4_warp_quant32(y, qi + g_idx * 8, sc + g_idx, sm + g_idx, lane);
    }
}

// DFlash2 Context K/V headnorm + Full NeoX RoPE (HD=128, cos/sin [max_seq, 64]) -> write KV cache!
// grid=(2 kv_heads, C), block=(128)
__global__ __launch_bounds__(128, 4)
void i4_dfl_ctx_kv_norm_rope_kernel(
    const float*   __restrict__ kv_raw,    // [C, 512] = [K(256), V(256)]
    const __half*  __restrict__ k_norm_w,  // [128] fp16
    const __half*  __restrict__ cos_cache, // [max_seq, 64] fp16
    const __half*  __restrict__ sin_cache, // [max_seq, 64] fp16
    __half*        __restrict__ k_cache,   // [max_seq, 2, 128] fp16
    __half*        __restrict__ v_cache,   // [max_seq, 2, 128] fp16
    const int32_t* __restrict__ d_pos0,    // [1]
    int C
) {
    const int h   = blockIdx.x;  // 0..1
    const int t   = blockIdx.y;  // 0..C-1
    if (t >= C) return;
    const int d   = threadIdx.x; // 0..127
    const int wid = d >> 5, lane = d & 31;
    const int pos = d_pos0[0] + t;

    const float* kp = kv_raw + (int64_t)t * 512 + h * 128;
    float x = kp[d];
    float ss = x * x;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[4];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sr[lane] : 0.0f;
        s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
        if (lane == 0) sr[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();
    float inv = sr[0];
    __shared__ float sk[128];
    sk[d] = x * inv * __half2float(k_norm_w[d]);
    __syncthreads();

    __half* k_dst = k_cache + ((int64_t)pos * 2 + h) * 128;
    if (d < 64) {
        float y0 = sk[d], y1 = sk[d + 64];
        float cs = __half2float(cos_cache[(int64_t)pos * 64 + d]);
        float sn = __half2float(sin_cache[(int64_t)pos * 64 + d]);
        k_dst[d]      = __float2half(y0 * cs - y1 * sn);
        k_dst[d + 64] = __float2half(y1 * cs + y0 * sn);
    }
    float vv = kv_raw[(int64_t)t * 512 + 256 + h * 128 + d];
    v_cache[((int64_t)pos * 2 + h) * 128 + d] = __float2half(vv);
}

// GroupedDynamicCausalConv (kernel 2, 128 groups of 16) on B=8 rows:
//   is_finish==0 (prepare): writes Q8_1 directly (qi, sc, sm)!
//   is_finish==1 (finish):  adds conv output directly into res_x[B, 2048]!
// dyn_all layout: [B, 512] = [B, 2(pre=0,fin=1), 2(off=0,1), 128(groups)]
// grid=(B=8), block=(256 = 8 warps)
__global__ __launch_bounds__(256, 4)
void i4_dfl_dyn_conv_kernel(
    const float* __restrict__ in_f32,   // [8, 2048]
    const float* __restrict__ dyn_all,  // [8, 512]
    const float* __restrict__ base0,    // [2048]
    const float* __restrict__ base1,    // [2048]
    float*       __restrict__ res_x,    // [8, 2048] (if is_finish==1)
    int32_t*     __restrict__ qi,       // [8, 64, 8] (if is_finish==0)
    float*       __restrict__ sc,       // [8, 64]
    float*       __restrict__ sm,       // [8, 64]
    int is_finish
) {
    const int b    = blockIdx.x;  // 0..7
    const int blk_g = blockIdx.y; // 0..7 -> 8 groups per CTA (64 CTAs total across 40 CUs, 0 loop!)
    const int tx   = threadIdx.x; // 0..255
    const int wid  = tx >> 5;     // 0..7
    const int lane = tx & 31;     // 0..31

    const float* d0_ptr = dyn_all + (int64_t)b * 512 + (is_finish ? 256 : 0);
    const float* d1_ptr = d0_ptr + 128;
    const float* x0_ptr = in_f32 + (int64_t)b * 2048;
    const float* x1_ptr = (b > 0) ? (in_f32 + (int64_t)(b - 1) * 2048) : nullptr;

    const int g_loc = blk_g * 8 + wid;
    const int col   = g_loc * 32 + lane;
    const int grp   = col >> 4; // 0..127 (group size = 16)
    float v0  = x0_ptr[col];
    float v1  = (x1_ptr != nullptr) ? x1_ptr[col] : 0.0f;
    float y   = v0 * (base0[col] + d0_ptr[grp]) + v1 * (base1[col] + d1_ptr[grp]);
    if (is_finish) {
        res_x[(int64_t)b * 2048 + col] += y;
    } else {
        int64_t g_idx = (int64_t)b * 64 + g_loc;
        i4_warp_quant32(y, qi + g_idx * 8, sc + g_idx, sm + g_idx, lane);
    }
}

// DFlash2 Block Q/K headnorm + Full NeoX RoPE (HD=128) + V -> fp16 [8, 16, 128] / [8, 2, 128]
// grid=(18: 0..15=Q, 16..17=K+V, B=8), block=(128)
__global__ __launch_bounds__(128, 4)
void i4_dfl_blk_qkv_norm_rope_kernel(
    const float*   __restrict__ qkv,       // [8, 2560] = [Q(2048), K(256), V(256)]
    const __half*  __restrict__ q_norm_w,  // [128] fp16
    const __half*  __restrict__ k_norm_w,  // [128] fp16
    const __half*  __restrict__ cos_cache, // [max_seq, 64] fp16
    const __half*  __restrict__ sin_cache, // [max_seq, 64] fp16
    __half*        __restrict__ qb_out,    // [8, 16, 128] fp16
    __half*        __restrict__ kb_out,    // [8, 2, 128] fp16
    __half*        __restrict__ vb_out,    // [8, 2, 128] fp16
    const int32_t* __restrict__ d_anchor_pos
) {
    const int hb   = blockIdx.x;
    const int b    = blockIdx.y; // 0..7
    const int d    = threadIdx.x;
    const int wid  = d >> 5, lane = d & 31;
    const int pos  = d_anchor_pos[0] + b;
    const bool is_k = (hb >= 16);
    const int h = is_k ? (hb - 16) : hb;

    const float* xp  = qkv + (int64_t)b * 2560 + (is_k ? (2048 + h * 128) : (h * 128));
    const __half* wp = is_k ? k_norm_w : q_norm_w;

    float x = xp[d];
    float ss = x * x;
    #pragma unroll
    for (int sh = 16; sh >= 1; sh >>= 1) ss += __shfl_xor(ss, sh, 32);
    __shared__ float sr[4];
    if (lane == 0) sr[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 4) ? sr[lane] : 0.0f;
        s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 1, 32);
        if (lane == 0) sr[0] = rsqrtf(s * (1.0f / 128.0f) + 1e-6f);
    }
    __syncthreads();
    __shared__ float sy[128];
    sy[d] = x * sr[0] * __half2float(wp[d]);
    __syncthreads();

    __half* dst = is_k ? (kb_out + ((int64_t)b * 2 + h) * 128) : (qb_out + ((int64_t)b * 16 + h) * 128);
    if (d < 64) {
        float y0 = sy[d], y1 = sy[d + 64];
        float cs = __half2float(cos_cache[(int64_t)pos * 64 + d]);
        float sn = __half2float(sin_cache[(int64_t)pos * 64 + d]);
        dst[d]      = __float2half(y0 * cs - y1 * sn);
        dst[d + 64] = __float2half(y1 * cs + y0 * sn);
    }
    if (is_k) {
        vb_out[((int64_t)b * 2 + h) * 128 + d] = __float2half(qkv[(int64_t)b * 2560 + 2304 + h * 128 + d]);
    }
}

// DFlash2 Causal Block+Context Attention + Direct Q8_1(2048) Quantizer!
// Attends over ctx_kv[0 .. P-1] (P = d_anchor_pos[0]) AND blk_kv[0 .. b] (causal inside block!).
// grid=(16 Q-heads, B=8), block=(128 = 4 warps -> 4-way Split-KV + 4 exact Q8_1 groups of 32 = HD 128!)
__global__ __launch_bounds__(128, 4)
void i4_dfl_attn_q8_kernel(
    const __half*  __restrict__ qb,           // [8, 16, 128]
    const __half*  __restrict__ ctx_k,        // [max_seq, 2, 128]
    const __half*  __restrict__ ctx_v,        // [max_seq, 2, 128]
    const __half*  __restrict__ blk_k,        // [8, 2, 128]
    const __half*  __restrict__ blk_v,        // [8, 2, 128]
    int32_t*       __restrict__ qi_2k,        // [8, 64, 8]
    float*         __restrict__ sc_2k,        // [8, 64]
    float*         __restrict__ sm_2k,        // [8, 64]
    const int32_t* __restrict__ d_anchor_pos  // [1] (= P = context len)
) {
    const int hq   = blockIdx.x;
    const int b    = blockIdx.y; // 0..7
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3
    const int lane = tid & 31;   // 0..31 -> 4 dims/lane = 128 dims!
    const int d0   = lane * 4;
    const int hkv  = hq >> 3;
    const int P    = d_anchor_pos[0];
    const int tot  = P + b + 1;
    const float scale = 0.08838834764831845f; // 128^-0.5

    const __half2* qp = reinterpret_cast<const __half2*>(qb + ((int64_t)b * 16 + hq) * 128 + d0);
    float2 qf0 = __half22float2(qp[0]), qf1 = __half22float2(qp[1]);
    float q0 = qf0.x * scale, q1 = qf0.y * scale, q2 = qf1.x * scale, q3 = qf1.y * scale;

    float m_i = -1e30f, l_i = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    #pragma unroll 1
    for (int idx = wid; idx < tot; idx += 4) {
        const __half* kp;
        const __half* vp;
        if (idx < P) {
            int64_t off = ((int64_t)idx * 2 + hkv) * 128 + d0;
            kp = ctx_k + off;
            vp = ctx_v + off;
        } else {
            int64_t off = ((int64_t)(idx - P) * 2 + hkv) * 128 + d0;
            kp = blk_k + off;
            vp = blk_v + off;
        }
        const __half2* kh = reinterpret_cast<const __half2*>(kp);
        const __half2* vh = reinterpret_cast<const __half2*>(vp);
        float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) dot += __shfl_xor(dot, sh, 32);

        float m_new = fmaxf(m_i, dot);
        float alpha = (l_i > 0.0f) ? __expf(m_i - m_new) : 0.0f;
        float prob  = __expf(dot - m_new);
        l_i = l_i * alpha + prob;
        m_i = m_new;

        float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);
        a0 = a0 * alpha + prob * vf0.x;
        a1 = a1 * alpha + prob * vf0.y;
        a2 = a2 * alpha + prob * vf1.x;
        a3 = a3 * alpha + prob * vf1.y;
    }

    __shared__ float s_m[4], s_l[4];
    __shared__ float s_acc[4][136];
    if (lane == 0) { s_m[wid] = m_i; s_l[wid] = l_i; }
    s_acc[wid][d0 + 0] = a0; s_acc[wid][d0 + 1] = a1;
    s_acc[wid][d0 + 2] = a2; s_acc[wid][d0 + 3] = a3;
    __syncthreads();

    // Warp `wid` (0..3) owns contiguous 32-element group d = wid * 32 + lane -> direct Q8_1!
    const int d = wid * 32 + lane;
    float m_all = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) if (s_l[w] > 0.0f) m_all = fmaxf(m_all, s_m[w]);
    float num = 0.0f, den = 0.0f;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_l[w] > 0.0f) {
            float fac = __expf(s_m[w] - m_all);
            num += s_acc[w][d] * fac;
            den += s_l[w] * fac;
        }
    }
    float y = num / fmaxf(den, 1e-20f);
    int64_t g_idx = (int64_t)b * 64 + hq * 4 + wid;
    i4_warp_quant32(y, qi_2k + g_idx * 8, sc_2k + g_idx, sm_2k + g_idx, lane);
}

// DFlash2 MLP SiLU(gate) * up + Direct Q8_1(6144) Quantizer!
// grid=(192 groups, B=8), block=(32)
__global__ __launch_bounds__(32, 8)
void i4_dfl_silu_mul_q8_kernel(
    const float* __restrict__ gu,     // [8, 12288] (0..6143=gate, 6144..12287=up)
    int32_t*     __restrict__ qi_6k,  // [8, 192, 8]
    float*       __restrict__ sc_6k,  // [8, 192]
    float*       __restrict__ sm_6k   // [8, 192]
) {
    const int g    = blockIdx.x;  // 0..191
    const int b    = blockIdx.y;  // 0..7
    const int lane = threadIdx.x; // 0..31
    int col = g * 32 + lane;
    const float* row = gu + (int64_t)b * 12288;
    float gv = row[col];
    float uv = row[6144 + col];
    float y  = (gv / (1.0f + __expf(-gv))) * uv;
    int64_t g_idx = (int64_t)b * 192 + g;
    i4_warp_quant32(y, qi_6k + g_idx * 8, sc_6k + g_idx, sm_6k + g_idx, lane);
}

// Exact 2-Stage Top-16 over [S=7, V] FP32 logits with coalesced float4 loads + lazy-rescan!
// Stage1: n_blk = ceil(V / 2048) chunks of 2048 (32 chunks for V=65536; 8 floats/thread = 2x float4)
// Only the single winning thread rescans its 8 regs each iter (255/256 threads do ZERO rescan!).
__global__ __launch_bounds__(256, 4)
void i4_dfl_topk16_stage1_kernel(
    const float* __restrict__ logits, // [7, V]
    float*       __restrict__ v1,     // [7, n_blk, 16]
    int32_t*     __restrict__ i1,     // [7, n_blk, 16]
    int V, int n_blk
) {
    const int blk  = blockIdx.x;  // 0..n_blk-1
    const int s    = blockIdx.y;  // 0..6
    const int tid  = threadIdx.x; // 0..255
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float   lv[8];
    int32_t li[8];
    const float* row = logits + (int64_t)s * V;
    int base0 = blk * 2048 + tid * 4;
    int base1 = base0 + 1024;
    if (base0 + 3 < V) {
        float4 f0 = *reinterpret_cast<const float4*>(row + base0);
        lv[0] = f0.x; lv[1] = f0.y; lv[2] = f0.z; lv[3] = f0.w;
        li[0] = base0; li[1] = base0 + 1; li[2] = base0 + 2; li[3] = base0 + 3;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = base0 + j;
            lv[j] = (c < V) ? row[c] : -1e30f;
            li[j] = c;
        }
    }
    if (base1 + 3 < V) {
        float4 f1 = *reinterpret_cast<const float4*>(row + base1);
        lv[4] = f1.x; lv[5] = f1.y; lv[6] = f1.z; lv[7] = f1.w;
        li[4] = base1; li[5] = base1 + 1; li[6] = base1 + 2; li[7] = base1 + 3;
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int c = base1 + j;
            lv[4 + j] = (c < V) ? row[c] : -1e30f;
            li[4 + j] = c;
        }
    }

    // One-time initial local max across 8 regs
    float tv = -1e30f; int32_t ti = V; int tj = -1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (lv[j] > tv || (lv[j] == tv && li[j] < ti)) { tv = lv[j]; ti = li[j]; tj = j; }
    }

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_chosen;

    #pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        float bv = tv; int32_t bi = ti;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            float ov = __shfl_xor(bv, sh, 32); int32_t oi = __shfl_xor(bi, sh, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t wi = (lane < 8) ? s_wi[lane] : V;
            #pragma unroll
            for (int sh = 4; sh >= 1; sh >>= 1) {
                float ov = __shfl_xor(wv, sh, 32); int32_t oi = __shfl_xor(wi, sh, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                v1[((int64_t)s * n_blk + blk) * 16 + k] = wv;
                i1[((int64_t)s * n_blk + blk) * 16 + k] = wi;
                s_chosen = wi;
            }
        }
        __syncthreads();
        if (ti == s_chosen && tj >= 0) {
            lv[tj] = -1e30f;
            tv = -1e30f; ti = V; tj = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lv[j] > tv || (lv[j] == tv && li[j] < ti)) { tv = lv[j]; ti = li[j]; tj = j; }
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void i4_dfl_topk16_stage2_kernel(
    const float*   __restrict__ v1,    // [7, n_blk * 16]
    const int32_t* __restrict__ i1,    // [7, n_blk * 16]
    const int64_t* __restrict__ d2t,   // [V] or nullptr
    float*         __restrict__ unary, // [7, 16]
    int32_t*       __restrict__ cand,  // [7, 16] (remapped target IDs!)
    int n_blk
) {
    const int s     = blockIdx.x;  // 0..6
    const int tid   = threadIdx.x; // 0..255
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int total = n_blk * 16;  // 512 for V=65536 (2/thread), 1952 for V=248320 (8/thread)

    float   lv[8];
    int32_t li[8];
    const float*   vp = v1 + (int64_t)s * total;
    const int32_t* ip = i1 + (int64_t)s * total;
    float tv = -1e30f; int32_t ti = 1 << 30; int tj = -1;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int idx = tid + j * 256;
        if (idx < total) {
            lv[j] = vp[idx];
            li[j] = ip[idx];
        } else {
            lv[j] = -1e30f;
            li[j] = 1 << 30;
        }
        if (lv[j] > tv || (lv[j] == tv && li[j] < ti)) { tv = lv[j]; ti = li[j]; tj = j; }
    }

    __shared__ float   s_wv[8];
    __shared__ int32_t s_wi[8];
    __shared__ int32_t s_chosen;

    #pragma unroll 1
    for (int k = 0; k < 16; ++k) {
        float bv = tv; int32_t bi = ti;
        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) {
            float ov = __shfl_xor(bv, sh, 32); int32_t oi = __shfl_xor(bi, sh, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wv[wid] = bv; s_wi[wid] = bi; }
        __syncthreads();
        if (wid == 0) {
            float wv = (lane < 8) ? s_wv[lane] : -1e30f;
            int32_t wi = (lane < 8) ? s_wi[lane] : (1 << 30);
            #pragma unroll
            for (int sh = 4; sh >= 1; sh >>= 1) {
                float ov = __shfl_xor(wv, sh, 32); int32_t oi = __shfl_xor(wi, sh, 32);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
            }
            if (lane == 0) {
                unary[s * 16 + k] = wv;
                cand[s * 16 + k]  = (d2t != nullptr) ? int32_t(d2t[wi]) : wi;
                s_chosen = wi;
            }
        }
        __syncthreads();
        if (ti == s_chosen && tj >= 0) {
            lv[tj] = -1e30f;
            tv = -1e30f; ti = 1 << 30; tj = -1;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (lv[j] > tv || (lv[j] == tv && li[j] < ti)) { tv = lv[j]; ti = li[j]; tj = j; }
            }
        }
    }
}

// DFlash2 CandidateSelector 7-step greedy lattice walk in 1 single CTA (512 threads = 16 warps, 1 warp per candidate!)
// 128-bit vectorized FP16 codebook loads + only 14 barriers total (16x fewer than serial loop).
__global__ __launch_bounds__(512, 2)
void i4_dfl_selector_walk_kernel(
    const float*   __restrict__ unary,     // [7, 16] fp32
    const int32_t* __restrict__ cand,      // [7, 16] int32 (target IDs)
    const float*   __restrict__ hp,        // [7, 256] fp32
    const __half*  __restrict__ pred_cb,   // [V, 256] fp16
    const __half*  __restrict__ succ_cb,   // [V, 256] fp16
    const int32_t* __restrict__ d_anchor,  // [1] int32
    int32_t*       __restrict__ draft_ids, // [7] int32
    float*         __restrict__ conf_out   // [7] fp32
) {
    const int tid  = threadIdx.x; // 0..511
    const int c    = tid >> 5;    // 0..15 (1 warp per candidate!)
    const int lane = tid & 31;    // 0..31 -> 8 dims/lane = 256 dims!
    const int d0   = lane * 8;

    __shared__ int32_t s_prev;
    __shared__ float   s_sc[16];
    if (tid == 0) s_prev = d_anchor[0];
    __syncthreads();

    #pragma unroll 1
    for (int j = 0; j < 7; ++j) {
        int64_t prev_id = int64_t(s_prev);
        int64_t cid     = int64_t(cand[j * 16 + c]);

        // Vectorized 128-bit loads of 8 FP16 codebook entries + 8 FP32 hp values
        const __half2* pp = reinterpret_cast<const __half2*>(pred_cb + prev_id * 256 + d0);
        const __half2* sp = reinterpret_cast<const __half2*>(succ_cb + cid * 256 + d0);
        float4 h0 = *reinterpret_cast<const float4*>(hp + j * 256 + d0);
        float4 h1 = *reinterpret_cast<const float4*>(hp + j * 256 + d0 + 4);

        float2 p0 = __half22float2(pp[0]), p1 = __half22float2(pp[1]);
        float2 p2 = __half22float2(pp[2]), p3 = __half22float2(pp[3]);
        float2 q0 = __half22float2(sp[0]), q1 = __half22float2(sp[1]);
        float2 q2 = __half22float2(sp[2]), q3 = __half22float2(sp[3]);

        float prod = (p0.x * h0.x) * q0.x + (p0.y * h0.y) * q0.y
                   + (p1.x * h0.z) * q1.x + (p1.y * h0.w) * q1.y
                   + (p2.x * h1.x) * q2.x + (p2.y * h1.y) * q2.y
                   + (p3.x * h1.z) * q3.x + (p3.y * h1.w) * q3.y;

        #pragma unroll
        for (int sh = 16; sh >= 1; sh >>= 1) prod += __shfl_xor(prod, sh, 32);
        if (lane == 0) s_sc[c] = unary[j * 16 + c] + prod;
        __syncthreads();

        if (tid == 0) {
            int best_c = 0;
            float best_v = s_sc[0];
            for (int i = 1; i < 16; ++i) {
                if (s_sc[i] > best_v) { best_v = s_sc[i]; best_c = i; }
            }
            float z = 0.0f;
            for (int i = 0; i < 16; ++i) z += __expf(s_sc[i] - best_v);
            int32_t chosen = cand[j * 16 + best_c];
            draft_ids[j] = chosen;
            conf_out[j]  = 1.0f / fmaxf(z, 1.0f);
            s_prev = chosen;
        }
        if (j < 6) __syncthreads();
    }
}

// On-GPU Fused Engram N-gram Hash + Gather from 20 GB VRAM Table + FP8->FP32 Dequant + Direct Q8_1 or FP16!
// Eliminates 100% of CPU mmap gather, SSD page faults, H2D transfers, and quant_q8_1 launch!
// grid=(16 heads, T tokens), block=(128 = 4 warps = 128 bytes/head = 4 Q8_1 groups of 32!)
__global__ __launch_bounds__(128, 4)
void i4_gpu_engram_gather_dequant_kernel(
    const uint8_t* __restrict__ table_gpu, // [num_rows, 128] uint8 FP8 E4M3FN
    const float*   __restrict__ lut256,    // [256] fp32 pre-scaled by weight_scale
    const int32_t* __restrict__ tok_ids,   // [T] int32
    const int32_t* __restrict__ d_ctx,     // [2] int32 = [ctx0, ctx1] immediately before tok_ids[0]
    int64_t eos, int64_t m0, int64_t m1, int64_t m2,
    const int64_t* __restrict__ d_sizes,   // [16] int64
    const int64_t* __restrict__ d_offsets, // [16] int64
    __half*        __restrict__ out_f16,   // [T, 2048] fp16 (prefill) or nullptr
    int32_t*       __restrict__ qi_2k,     // [T, 64, 8] int32 (decode) or nullptr
    float*         __restrict__ sc_2k,     // [T, 64] fp32
    float*         __restrict__ sm_2k,     // [T, 64] fp32
    int T
) {
    const int h    = blockIdx.x;  // 0..15
    const int t    = blockIdx.y;  // 0..T-1
    const int d    = threadIdx.x; // 0..127
    if (t >= T) return;

    int64_t tok = int64_t(tok_ids[t]);
    int64_t c1  = (t >= 1) ? int64_t(tok_ids[t - 1]) : int64_t(d_ctx[1]);
    int64_t c0  = (t >= 2) ? int64_t(tok_ids[t - 2]) : ((t == 1) ? int64_t(d_ctx[1]) : int64_t(d_ctx[0]));

    int64_t mixed = (int64_t)((uint64_t)tok * (uint64_t)m0);
    bool b1 = (c1 == eos);
    int64_t p1 = b1 ? eos : c1;
    mixed ^= (int64_t)((uint64_t)p1 * (uint64_t)m1);
    if (h >= 8) {
        bool b2 = b1 || (c0 == eos);
        int64_t p2 = b2 ? eos : c0;
        mixed ^= (int64_t)((uint64_t)p2 * (uint64_t)m2);
    }
    int64_t s = d_sizes[h];
    int64_t r = mixed % s;
    if (r < 0) r += s;
    int64_t row = r + d_offsets[h];

    uint8_t byte = table_gpu[row * 128 + d];
    float y = lut256[byte];

    if (out_f16 != nullptr) {
        out_f16[(int64_t)t * 2048 + h * 128 + d] = __float2half(y);
    }
    if (qi_2k != nullptr) {
        int64_t g_idx = (int64_t)t * 64 + h * 4 + (d >> 5);
        i4_warp_quant32(y, qi_2k + g_idx * 8, sc_2k + g_idx, sm_2k + g_idx, d & 31);
    }
}

// ---------------------------------------------------------------------------
// 7. C Entrypoints
// ---------------------------------------------------------------------------
extern "C" {

void launch_i4_hc_inject_norm_q8(void* streams, const void* delta, const void* inj, const void* w_f16, void* norm_f32, void* qi, void* sc, void* sm, int T, void* stream) {
    hipLaunchKernelGGL(i4_hc_inject_norm_q8_kernel, dim3(4, T), dim3(512), 0, (hipStream_t)stream,
        (float*)streams, (const float*)delta, (const float*)inj, (const __half*)w_f16, (float*)norm_f32,
        (int32_t*)qi, (float*)sc, (float*)sm, T);
}

void launch_i4_hc_up_collapse_q8(const void* down_act, const void* wq, const void* ws, const void* norm_f32, void* mixed, void* qi, void* sc, void* sm, int T, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1)      hipLaunchKernelGGL((i4_hc_up_collapse_q8_kernel<1>), dim3(64), dim3(256), 0, s, (const float*)down_act, (const uint8_t*)wq, (const __half*)ws, (const float*)norm_f32, (float*)mixed, (int32_t*)qi, (float*)sc, (float*)sm, 1);
    else if (T == 2) hipLaunchKernelGGL((i4_hc_up_collapse_q8_kernel<2>), dim3(64), dim3(256), 0, s, (const float*)down_act, (const uint8_t*)wq, (const __half*)ws, (const float*)norm_f32, (float*)mixed, (int32_t*)qi, (float*)sc, (float*)sm, 2);
    else if (T <= 4) hipLaunchKernelGGL((i4_hc_up_collapse_q8_kernel<4>), dim3(64), dim3(256), 0, s, (const float*)down_act, (const uint8_t*)wq, (const __half*)ws, (const float*)norm_f32, (float*)mixed, (int32_t*)qi, (float*)sc, (float*)sm, T);
    else             hipLaunchKernelGGL((i4_hc_up_collapse_q8_kernel<8>), dim3(64), dim3(256), 0, s, (const float*)down_act, (const uint8_t*)wq, (const __half*)ws, (const float*)norm_f32, (float*)mixed, (int32_t*)qi, (float*)sc, (float*)sm, T);
}

void launch_i4_gdn_out_norm_gate_q8(const void* core, const void* qkvz, const void* norm_w, void* qi_4k, void* sc_4k, void* sm_4k, int T, void* stream) {
    hipLaunchKernelGGL(i4_gdn_out_norm_gate_q8_kernel, dim3(32, T), dim3(128), 0, (hipStream_t)stream,
        (const float*)core, (const float*)qkvz, (const __half*)norm_w, (int32_t*)qi_4k, (float*)sc_4k, (float*)sm_4k, T);
}

void launch_i4_build_moe_tiles(const void* counts, void* te, void* to, void* tl, void* d_nt, int bm, void* stream) {
    hipLaunchKernelGGL(i4_build_moe_tiles_kernel, dim3(1), dim3(32), 0, (hipStream_t)stream,
        (const int32_t*)counts, (int32_t*)te, (int32_t*)to, (int32_t*)tl, (int32_t*)d_nt, bm);
}

void launch_i4_quant_q8_1(const void* x, void* qi, void* sc, void* sm, int T, int K, void* stream) {
    hipLaunchKernelGGL(i4_quant_q8_1_kernel, dim3(K / 32, T), dim3(32), 0, (hipStream_t)stream,
        (const float*)x, (int32_t*)qi, (float*)sc, (float*)sm, T, K);
}

void launch_i4_gemv(const void* qi, const void* asc, const void* asum, const void* wq, const void* ws, void* out, int T, int N, int K, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (K == 512) {
        dim3 g((N + 7) / 8);
        if (T == 1)      hipLaunchKernelGGL((i4_gemv_k512_kernel<1>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 1, N);
        else if (T == 2) hipLaunchKernelGGL((i4_gemv_k512_kernel<2>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 2, N);
        else if (T <= 4) hipLaunchKernelGGL((i4_gemv_k512_kernel<4>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        else             hipLaunchKernelGGL((i4_gemv_k512_kernel<8>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        return;
    }
    if (K == 2048) {
        if (T >= 5 && N >= 2048) {
            dim3 g((N + 15) / 16);
            if (T <= 6) hipLaunchKernelGGL((i4_gemv_k2048_lds16_kernel<6>), g, dim3(256), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
            else        hipLaunchKernelGGL((i4_gemv_k2048_lds16_kernel<8>), g, dim3(256), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
            return;
        }
        dim3 g((N + 3) / 4);
        if (T == 1)      hipLaunchKernelGGL((i4_gemv_k2048_kernel<1>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 1, N);
        else if (T == 2) hipLaunchKernelGGL((i4_gemv_k2048_kernel<2>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 2, N);
        else if (T == 3) hipLaunchKernelGGL((i4_gemv_k2048_kernel<3>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 3, N);
        else if (T == 4) hipLaunchKernelGGL((i4_gemv_k2048_kernel<4>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 4, N);
        else if (T <= 6) hipLaunchKernelGGL((i4_gemv_k2048_kernel<6>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        else             hipLaunchKernelGGL((i4_gemv_k2048_kernel<8>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        return;
    }
    if (K == 4096) {
        if (T >= 7 && N >= 256) {
            dim3 g((N + 1) / 2);
            hipLaunchKernelGGL((i4_gemv_k4096_2r_kernel<8>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
            return;
        }
        dim3 g(N);
        if (T == 1)      hipLaunchKernelGGL((i4_gemv_k4096_kernel<1>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 1, N);
        else if (T == 2) hipLaunchKernelGGL((i4_gemv_k4096_kernel<2>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 2, N);
        else if (T == 3) hipLaunchKernelGGL((i4_gemv_k4096_kernel<3>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 3, N);
        else if (T == 4) hipLaunchKernelGGL((i4_gemv_k4096_kernel<4>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 4, N);
        else if (T <= 6) hipLaunchKernelGGL((i4_gemv_k4096_kernel<6>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        else             hipLaunchKernelGGL((i4_gemv_k4096_kernel<8>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        return;
    }
    if (K == 6144) {
        if (T >= 5 && N >= 256) {
            dim3 g((N + 15) / 16);
            if (T <= 6) hipLaunchKernelGGL((i4_gemv_k6144_lds16_kernel<6>), g, dim3(256), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
            else        hipLaunchKernelGGL((i4_gemv_k6144_lds16_kernel<8>), g, dim3(256), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
            return;
        }
        dim3 g(N);
        if (T == 1)      hipLaunchKernelGGL((i4_gemv_k6144_kernel<1>), g, dim3(192), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 1, N);
        else if (T == 2) hipLaunchKernelGGL((i4_gemv_k6144_kernel<2>), g, dim3(192), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 2, N);
        else if (T <= 4) hipLaunchKernelGGL((i4_gemv_k6144_kernel<4>), g, dim3(192), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        else             hipLaunchKernelGGL((i4_gemv_k6144_kernel<8>), g, dim3(192), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N);
        return;
    }
    dim3 g((N + 3) / 4);
    if (T == 1)      hipLaunchKernelGGL((i4_gemv_1wave_kernel<1>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 1, N, K);
    else if (T == 2) hipLaunchKernelGGL((i4_gemv_1wave_kernel<2>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, 2, N, K);
    else if (T <= 4) hipLaunchKernelGGL((i4_gemv_1wave_kernel<4>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N, K);
    else             hipLaunchKernelGGL((i4_gemv_1wave_kernel<8>), g, dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)out, T, N, K);
}

void launch_i4_router_gemv(const void* qi, const void* asc, const void* asum, const void* wq, const void* ws, void* logits, int T, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1)      hipLaunchKernelGGL((i4_router_gemv_kernel<1>), dim3(256), dim3(64), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)logits, 1);
    else if (T == 2) hipLaunchKernelGGL((i4_router_gemv_kernel<2>), dim3(256), dim3(64), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)logits, 2);
    else if (T <= 4) hipLaunchKernelGGL((i4_router_gemv_kernel<4>), dim3(256), dim3(64), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)logits, T);
    else             hipLaunchKernelGGL((i4_router_gemv_kernel<8>), dim3(256), dim3(64), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)logits, T);
}

void launch_i4_hc_down_gate(const void* qi, const void* asc, const void* asum, const void* wq, const void* ws, void* down_act, void* inj_out, int T, int N, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1)      hipLaunchKernelGGL((i4_hc_down_gate_b128_kernel<1>), dim3(N), dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)down_act, (float*)inj_out, 1, N);
    else if (T == 2) hipLaunchKernelGGL((i4_hc_down_gate_b128_kernel<2>), dim3(N), dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)down_act, (float*)inj_out, 2, N);
    else if (T <= 4) hipLaunchKernelGGL((i4_hc_down_gate_b128_kernel<4>), dim3(N), dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)down_act, (float*)inj_out, T, N);
    else             hipLaunchKernelGGL((i4_hc_down_gate_b128_kernel<8>), dim3(N), dim3(128), 0, s, (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws, (float*)down_act, (float*)inj_out, T, N);
}

void launch_i4_moe_route_dedup(const void* logits, void* u_exp, void* u_cnt, void* u_toks, void* u_slots, void* u_w, void* d_nu, int T, void* stream) {
    hipLaunchKernelGGL(i4_moe_route_dedup_kernel, dim3(1), dim3(256), 0, (hipStream_t)stream,
        (const float*)logits, (int32_t*)u_exp, (int32_t*)u_cnt, (int32_t*)u_toks, (int32_t*)u_slots, (float*)u_w, (int32_t*)d_nu, T);
}

void launch_i4_streams_mean4_tap(const void* streams, void* tap_dst, int T, int tap_idx, int n_taps, void* stream) {
    hipLaunchKernelGGL(i4_streams_mean4_tap_kernel, dim3(8, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)streams, (__half*)tap_dst, T, tap_idx, n_taps);
}

void launch_i4_moe_gate_up_silu_with_shared(const void* qi, const void* asc, const void* asum, const void* wq, const void* ws, const void* sh_q4, const void* sh_sc, void* out_mid, const void* u_exp, const void* u_cnt, const void* u_toks, const void* u_slots, const void* d_nu, int max_u, int T, void* stream) {
    hipLaunchKernelGGL(i4_moe_gate_up_silu_with_shared_kernel, dim3(128, max_u + 1), dim3(128), 0, (hipStream_t)stream,
        (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws,
        (const uint8_t*)sh_q4, (const __half*)sh_sc, (float*)out_mid,
        (const int32_t*)u_exp, (const int32_t*)u_cnt, (const int32_t*)u_toks, (const int32_t*)u_slots, (const int32_t*)d_nu,
        max_u, T);
}

void launch_i4_moe_down_with_shared(const void* qi, const void* asc, const void* asum, const void* wq, const void* ws, const void* sh_q4, const void* sh_sc, void* out_routes, void* out_shared, const void* u_exp, const void* u_cnt, const void* u_slots, const void* u_w, const void* d_nu, int max_u, int T, void* stream) {
    if (T >= 6) {
        hipLaunchKernelGGL(i4_moe_down_with_shared_2r_kernel, dim3(128, max_u + 1), dim3(128), 0, (hipStream_t)stream,
            (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws,
            (const uint8_t*)sh_q4, (const __half*)sh_sc, (float*)out_routes, (float*)out_shared,
            (const int32_t*)u_exp, (const int32_t*)u_cnt, (const int32_t*)u_slots, (const float*)u_w, (const int32_t*)d_nu,
            max_u, T);
    } else {
        hipLaunchKernelGGL(i4_moe_down_with_shared_kernel, dim3(256, max_u + 1), dim3(128), 0, (hipStream_t)stream,
            (const int32_t*)qi, (const float*)asc, (const float*)asum, (const uint8_t*)wq, (const __half*)ws,
            (const uint8_t*)sh_q4, (const __half*)sh_sc, (float*)out_routes, (float*)out_shared,
            (const int32_t*)u_exp, (const int32_t*)u_cnt, (const int32_t*)u_slots, (const float*)u_w, (const int32_t*)d_nu,
            max_u, T);
    }
}

void launch_i4_moe_sum8_shared(const void* routes, const void* sh_down, const void* x, const void* sg_w, void* out, int T, void* stream) {
    hipLaunchKernelGGL(i4_moe_sum8_shared_kernel, dim3(8, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)routes, (const float*)sh_down, (const float*)x, (const float*)sg_w, (float*)out, T);
}

void launch_i4_fp16_embed(const void* tok_ids, const void* emb_w, void* out_f32, int T, int replicate_4, void* stream) {
    hipLaunchKernelGGL(i4_fp16_embed_kernel, dim3(T), dim3(256), 0, (hipStream_t)stream,
        (const int32_t*)tok_ids, (const __half*)emb_w, (float*)out_f32, T, replicate_4);
}

void launch_i4_fp8_engram_dequant(const void* raw_fp8, const void* lut256, void* out_f32, int T, void* stream) {
    hipLaunchKernelGGL(i4_fp8_engram_dequant_kernel, dim3(8, T), dim3(256), 0, (hipStream_t)stream,
        (const uint8_t*)raw_fp8, (const float*)lut256, (float*)out_f32, T);
}

void launch_i4_engram_gate_norm(const void* key, const void* streams, const void* val, const void* wk, const void* wq, const void* wc, void* raw_out, void* normed_out, int T, void* stream) {
    hipLaunchKernelGGL(i4_engram_gate_norm_kernel, dim3(4, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)key, (const float*)streams, (const float*)val, (const __half*)wk, (const __half*)wq, (const __half*)wc,
        (float*)raw_out, (float*)normed_out, T);
}

void launch_i4_ple_conv_commit_verify(void* streams, const void* raw, const void* normed, void* hist, void* hist_prev, const void* d_prev_n, const void* cw, int T, int commit_now, void* stream) {
    hipLaunchKernelGGL(i4_ple_conv_commit_verify_kernel, dim3(32), dim3(256), 0, (hipStream_t)stream,
        (float*)streams, (const float*)raw, (const float*)normed, (float*)hist, (float*)hist_prev,
        (const int32_t*)d_prev_n, (const float*)cw, T, commit_now);
}

void launch_i4_gdn_conv_qk(const void* qkvz, void* conv_state, void* conv_hist, const void* d_prev_n, const void* cw, const void* cb, void* q_out, void* k_out, void* v_out, int T, int commit_now, void* stream) {
    hipLaunchKernelGGL(i4_gdn_conv_qk_commit_verify_kernel, dim3(64), dim3(128), 0, (hipStream_t)stream,
        (const float*)qkvz, (float*)conv_state, (float*)conv_hist, (const int32_t*)d_prev_n,
        (const float*)cw, (const float*)cb, (float*)q_out, (float*)k_out, (float*)v_out, T, commit_now);
}

void launch_i4_gdn_ab_beta_g(const void* x, const void* w_ab_t, const void* A_log, const void* dt_bias, void* beta, void* g_out, int T, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1)      hipLaunchKernelGGL((i4_gdn_ab_beta_g_fp16_kernel<1>), dim3(32), dim3(256), 0, s, (const float*)x, (const __half*)w_ab_t, (const float*)A_log, (const float*)dt_bias, (float*)beta, (float*)g_out, 1);
    else if (T == 2) hipLaunchKernelGGL((i4_gdn_ab_beta_g_fp16_kernel<2>), dim3(32), dim3(256), 0, s, (const float*)x, (const __half*)w_ab_t, (const float*)A_log, (const float*)dt_bias, (float*)beta, (float*)g_out, 2);
    else if (T <= 4) hipLaunchKernelGGL((i4_gdn_ab_beta_g_fp16_kernel<4>), dim3(32), dim3(256), 0, s, (const float*)x, (const __half*)w_ab_t, (const float*)A_log, (const float*)dt_bias, (float*)beta, (float*)g_out, T);
    else             hipLaunchKernelGGL((i4_gdn_ab_beta_g_fp16_kernel<8>), dim3(32), dim3(256), 0, s, (const float*)x, (const __half*)w_ab_t, (const float*)A_log, (const float*)dt_bias, (float*)beta, (float*)g_out, T);
}

void launch_i4_gdn_commit_verify(void* rec_state, const void* kp, const void* vp, const void* bp, const void* gp, const void* d_prev_n, const void* qc, const void* kc, const void* vc, const void* bc, const void* gc, void* core_out, int T, int commit_now, void* stream) {
    hipLaunchKernelGGL(i4_gdn_commit_verify_kernel, dim3(32, 16), dim3(128), 0, (hipStream_t)stream,
        (float*)rec_state, (const float*)kp, (const float*)vp, (const float*)bp, (const float*)gp, (const int32_t*)d_prev_n,
        (const float*)qc, (const float*)kc, (const float*)vc, (const float*)bc, (const float*)gc, (float*)core_out, T, commit_now);
}

void launch_i4_qsa_norm_rope_write_kv(const void* qkv, const void* qw, const void* kw, const void* cc, const void* sc, void* qf16, void* kc, void* vc, const void* d_pos0, int T, int qkv_stride, void* stream) {
    hipLaunchKernelGGL(i4_qsa_norm_rope_write_kv_kernel, dim3(18, T), dim3(256), 0, (hipStream_t)stream,
        (const float*)qkv, (const __half*)qw, (const __half*)kw, (const __half*)cc, (const __half*)sc,
        (__half*)qf16, (__half*)kc, (__half*)vc, (const int32_t*)d_pos0, T, qkv_stride);
}

void launch_i4_qsa_attn_gate_q8(const void* qf16, const void* kc, const void* vc, const void* gate, void* qi_4k, void* sc_4k, void* sm_4k, const void* d_pos0, int T, int gate_stride, int gate_off, void* stream) {
    hipLaunchKernelGGL(i4_qsa_attn_gate_q8_dpos_kernel, dim3(16, T), dim3(256), 0, (hipStream_t)stream,
        (const __half*)qf16, (const __half*)kc, (const __half*)vc, (const float*)gate,
        (int32_t*)qi_4k, (float*)sc_4k, (float*)sm_4k, (const int32_t*)d_pos0, gate_stride, gate_off);
}

void launch_i4_hyper_inject_only(void* streams, const void* delta, const void* inj, int T, void* stream) {
    hipLaunchKernelGGL(i4_hyper_inject_only_kernel, dim3(4, T), dim3(256), 0, (hipStream_t)stream,
        (float*)streams, (const float*)delta, (const float*)inj, T);
}

void launch_i4_mtp_pre_fc_norm(const void* e_raw, const void* h_prev, const void* ew, const void* hw, void* out_5x, void* stream) {
    hipLaunchKernelGGL(i4_mtp_pre_fc_norm_kernel, dim3(2), dim3(256), 0, (hipStream_t)stream,
        (const float*)e_raw, (const float*)h_prev, (const __half*)ew, (const __half*)hw, (float*)out_5x, 0);
}

void launch_i4_mtp_add_eh(const void* e_proj, void* h_proj, void* stream) {
    hipLaunchKernelGGL(i4_mtp_add_eh_kernel, dim3(4), dim3(256), 0, (hipStream_t)stream,
        (const float*)e_proj, (float*)h_proj);
}

void launch_i4_argmax(const void* logits, void* p_val, void* p_idx, const void* d2t, void* out_tok, void* out_max, int T, int V, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_argmax_stage1_kernel, dim3(256, T), dim3(256), 0, s, (const float*)logits, (float*)p_val, (int32_t*)p_idx, V);
    hipLaunchKernelGGL(i4_argmax_stage2_kernel, dim3(T), dim3(256), 0, s, (const float*)p_val, (const int32_t*)p_idx, (const int64_t*)d2t, (int32_t*)out_tok, (float*)out_max);
}

void launch_i4_top1_prob(const void* logits, const void* d_max, void* p_sum, void* out_prob, int V, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_top1_prob_stage1_kernel, dim3(256), dim3(256), 0, s, (const float*)logits, (const float*)d_max, (float*)p_sum, V);
    hipLaunchKernelGGL(i4_top1_prob_stage2_kernel, dim3(1), dim3(256), 0, s, (const float*)p_sum, (float*)out_prob);
}

void launch_i4_prefill_hc_inject_norm_f16(void* streams, const void* delta, const void* inj, const void* w_f16, void* norm_f16, int T, void* stream) {
    hipLaunchKernelGGL(i4_prefill_hc_inject_norm_f16_kernel, dim3(4, T), dim3(256), 0, (hipStream_t)stream,
        (float*)streams, (const float*)delta, (const float*)inj, (const __half*)w_f16, (__half*)norm_f16, T);
}

void launch_i4_gdn_wy_prep_c32(const void* q, const void* k, const void* v, const void* beta, const void* g, void* W, void* U, void* Qd, void* Ks, void* QK, void* gl_exp, int T, int NC, int STRIDE_H, void* stream) {
    hipLaunchKernelGGL(i4_gdn_wy_prep_c32_kernel, dim3(32, NC), dim3(128), 0, (hipStream_t)stream,
        (const float*)q, (const float*)k, (const float*)v, (const float*)beta, (const float*)g,
        (__bf16*)W, (__bf16*)U, (__bf16*)Qd, (__bf16*)Ks, (__bf16*)QK, (float*)gl_exp, T, NC, STRIDE_H);
}

// Fast C host Engram gather (eliminates 55 ms Python loop + 32,768 madvise syscalls in pp2048 -> ~1.5 ms!)
void i4_gather_engram_host_c(
    const uint8_t* table_base,
    const int64_t* tokens,
    int64_t ctx0, int64_t ctx1, int64_t eos,
    const int64_t* mults, const int64_t* sizes, const int64_t* offsets,
    uint8_t* dst,
    int T
) {
    int64_t c0 = ctx0, c1 = ctx1;
    const int64_t m0 = mults[0], m1 = mults[1], m2 = mults[2];
    for (int t = 0; t < T; ++t) {
        int64_t tok = tokens[t];
        // Python-exact signed int64 hash with mathematical non-negative modulo!
        int64_t mixed = (int64_t)((uint64_t)tok * (uint64_t)m0);
        // Position 1: previous = c1
        bool b1 = (c1 == eos);
        int64_t p1 = b1 ? eos : c1;
        mixed ^= (int64_t)((uint64_t)p1 * (uint64_t)m1);
        uint8_t* out_row = dst + (int64_t)t * 2048;
        for (int i = 0; i < 8; ++i) {
            int64_t s = sizes[i];
            int64_t r = mixed % s;
            if (r < 0) r += s;
            int64_t row = r + offsets[i];
            __builtin_memcpy(out_row + i * 128, table_base + row * 128, 128);
        }
        // Position 2: previous = c0
        bool b2 = b1 || (c0 == eos);
        int64_t p2 = b2 ? eos : c0;
        mixed ^= (int64_t)((uint64_t)p2 * (uint64_t)m2);
        for (int i = 8; i < 16; ++i) {
            int64_t s = sizes[i];
            int64_t r = mixed % s;
            if (r < 0) r += s;
            int64_t row = r + offsets[i];
            __builtin_memcpy(out_row + i * 128, table_base + row * 128, 128);
        }
        c0 = c1; c1 = tok;
    }
}

void launch_i4_gdn_save_prev(const void* kc, const void* vc, const void* bc, const void* gc, void* kp, void* vp, void* bp, void* gp, int T, void* stream) {
    int nv = T * 32 * 128;
    hipLaunchKernelGGL(i4_gdn_save_prev_kernel, dim3((nv + 255) / 256), dim3(256), 0, (hipStream_t)stream,
        (const float*)kc, (const float*)vc, (const float*)bc, (const float*)gc,
        (float*)kp, (float*)vp, (float*)bp, (float*)gp, T);
}

void launch_i4_wmma_hc_down_gate_f16(const void* norm_f16, const void* wq, const void* ws, void* down_act_f16, void* inj_out, int M, int N, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (M > 2048) {
        // 1-pass 64x260: reads 134 MB norm_f16 ONCE instead of 5x when norm_f16 overflows L2!
        hipLaunchKernelGGL(i4_wmma_hc_down_gate_1pass_64x260_kernel, dim3(1, (M + 63) / 64), dim3(256), 0, s,
            (const _Float16*)norm_f16, (const uint8_t*)wq, (const __half*)ws, (_Float16*)down_act_f16, (float*)inj_out, M, N);
    } else {
        hipLaunchKernelGGL(i4_wmma_hc_down_gate_f16_kernel, dim3((N + 63) / 64, (M + 127) / 128), dim3(256), 0, s,
            (const _Float16*)norm_f16, (const uint8_t*)wq, (const __half*)ws, (_Float16*)down_act_f16, (float*)inj_out, M, N);
    }
}

void launch_i4_prefill_shared_down_gated(const void* mixed_f16, const void* sh_gate, const void* sh_mid_f16, const void* sh_dn_q4, const void* sh_dn_sc, void* sg_vec, void* delta_out, int T, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_prefill_shared_gate_vec_kernel, dim3(T), dim3(256), 0, s,
        (const __half*)mixed_f16, (const float*)sh_gate, (float*)sg_vec, T);
    hipLaunchKernelGGL(i4_wmma_shared_down_scaled_128x128_kernel, dim3(16, (T + 127) / 128), dim3(256), 0, s,
        (const _Float16*)sh_mid_f16, (const uint8_t*)sh_dn_q4, (const __half*)sh_dn_sc, (const float*)sg_vec, (float*)delta_out, T);
}

void launch_i4_wmma_hc_up_collapse(const void* down_act_f16, const void* wq, const void* ws, const void* norm_f16, void* mixed_f16, int T, void* stream) {
    hipLaunchKernelGGL(i4_wmma_hc_up_collapse_kernel, dim3(32, (T + 63) / 64), dim3(256), 0, (hipStream_t)stream,
        (const _Float16*)down_act_f16, (const uint8_t*)wq, (const __half*)ws, (const _Float16*)norm_f16, (_Float16*)mixed_f16, T);
}

void launch_i4_wmma_dense_gemm(const void* A, const void* wq, const void* ws, void* C, int M, int N, int K, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (M >= 128) {
        hipLaunchKernelGGL((i4_wmma_dense_gemm_128x128_kernel<float>), dim3((N + 127) / 128, (M + 127) / 128), dim3(256), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (float*)C, M, N, K);
    } else {
        hipLaunchKernelGGL((i4_wmma_dense_gemm_kernel<64, 128, float>), dim3((M + 63) / 64, (N + 127) / 128), dim3(128), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (float*)C, M, N, K);
    }
}

void launch_i4_wmma_dense_gemm_f16(const void* A, const void* wq, const void* ws, void* C, int M, int N, int K, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (M >= 128) {
        hipLaunchKernelGGL((i4_wmma_dense_gemm_128x128_kernel<_Float16>), dim3((N + 127) / 128, (M + 127) / 128), dim3(256), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)C, M, N, K);
    } else {
        hipLaunchKernelGGL((i4_wmma_dense_gemm_kernel<64, 128, _Float16>), dim3((M + 63) / 64, (N + 127) / 128), dim3(128), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)C, M, N, K);
    }
}

void launch_i4_wmma_moe_gate_up_silu(const void* A, const void* wq, const void* ws, void* out_f16, const void* tok_ids, const void* te, const void* to, const void* tl, const void* d_nt, int max_tiles, int bm, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (bm <= 32) {
        hipLaunchKernelGGL((i4_wmma_moe_gate_up_silu_kernel<32>), dim3(16, max_tiles), dim3(128), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)out_f16,
            (const int32_t*)tok_ids, (const int32_t*)te, (const int32_t*)to, (const int32_t*)tl, (const int32_t*)d_nt);
    } else if (bm <= 64) {
        hipLaunchKernelGGL(i4_wmma_moe_gate_up_silu_64x64_kernel, dim3(8, max_tiles), dim3(256), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)out_f16,
            (const int32_t*)tok_ids, (const int32_t*)te, (const int32_t*)to, (const int32_t*)tl, (const int32_t*)d_nt);
    } else {
        hipLaunchKernelGGL(i4_wmma_moe_gate_up_silu_128x64_kernel, dim3(8, max_tiles), dim3(256), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)out_f16,
            (const int32_t*)tok_ids, (const int32_t*)te, (const int32_t*)to, (const int32_t*)tl, (const int32_t*)d_nt);
    }
}

void launch_i4_wmma_moe_down_atomic(const void* A, const void* wq, const void* ws, void* delta_out, const void* tok_ids, const void* sw, const void* te, const void* to, const void* tl, const void* d_nt, int max_tiles, void* stream) {
    hipLaunchKernelGGL(i4_wmma_moe_down_64x128_atomic_kernel, dim3(16, max_tiles, 2), dim3(256), 0, (hipStream_t)stream,
        (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (float*)delta_out,
        (const int32_t*)tok_ids, (const float*)sw, (const int32_t*)te, (const int32_t*)to, (const int32_t*)tl, (const int32_t*)d_nt);
}

void launch_i4_wmma_moe_down(const void* A, const void* wq, const void* ws, void* out_f16, const void* sw, const void* te, const void* to, const void* tl, const void* d_nt, int max_tiles, int bm, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    if (bm <= 32) {
        hipLaunchKernelGGL((i4_wmma_moe_down_kernel<32>), dim3(16, max_tiles), dim3(128), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)out_f16, (const float*)sw,
            (const int32_t*)te, (const int32_t*)to, (const int32_t*)tl, (const int32_t*)d_nt);
    } else {
        hipLaunchKernelGGL(i4_wmma_moe_down_64x128_kernel, dim3(16, max_tiles), dim3(256), 0, s,
            (const _Float16*)A, (const uint8_t*)wq, (const __half*)ws, (_Float16*)out_f16, (const float*)sw,
            (const int32_t*)te, (const int32_t*)to, (const int32_t*)tl, (const int32_t*)d_nt);
    }
}

void launch_i4_dfl_build_block_embed(const void* d_anchor_id, const void* emb_w, void* blk_out, int mask_id, void* stream) {
    hipLaunchKernelGGL(i4_dfl_build_block_embed_kernel, dim3(8), dim3(256), 0, (hipStream_t)stream,
        (const int32_t*)d_anchor_id, (const __half*)emb_w, (float*)blk_out, mask_id);
}

void launch_i4_quant_f16_q8_1(const void* x, void* qi, void* sc, void* sm, int T, int K, void* stream) {
    hipLaunchKernelGGL(i4_quant_f16_q8_1_kernel, dim3(K / 32, T), dim3(32), 0, (hipStream_t)stream,
        (const __half*)x, (int32_t*)qi, (float*)sc, (float*)sm, T, K);
}

void launch_i4_dfl_rmsnorm_q8(const void* x, const void* w_f32, void* out_f32, void* qi, void* sc, void* sm, int row_off, int T, void* stream) {
    hipLaunchKernelGGL(i4_dfl_rmsnorm_q8_kernel, dim3(T), dim3(256), 0, (hipStream_t)stream,
        (const float*)x, (const float*)w_f32, (float*)out_f32, (int32_t*)qi, (float*)sc, (float*)sm, row_off, T);
}

void launch_i4_dfl_ctx_kv_norm_rope(const void* kv_raw, const void* k_norm_w, const void* cc, const void* sc, void* kc, void* vc, const void* d_pos0, int C, void* stream) {
    hipLaunchKernelGGL(i4_dfl_ctx_kv_norm_rope_kernel, dim3(2, C), dim3(128), 0, (hipStream_t)stream,
        (const float*)kv_raw, (const __half*)k_norm_w, (const __half*)cc, (const __half*)sc,
        (__half*)kc, (__half*)vc, (const int32_t*)d_pos0, C);
}

void launch_i4_dfl_dyn_conv(const void* in_f32, const void* dyn_all, const void* base0, const void* base1, void* res_x, void* qi, void* sc, void* sm, int is_finish, void* stream) {
    hipLaunchKernelGGL(i4_dfl_dyn_conv_kernel, dim3(8, 8), dim3(256), 0, (hipStream_t)stream,
        (const float*)in_f32, (const float*)dyn_all, (const float*)base0, (const float*)base1,
        (float*)res_x, (int32_t*)qi, (float*)sc, (float*)sm, is_finish);
}

void launch_i4_dfl_blk_qkv_norm_rope(const void* qkv, const void* qw, const void* kw, const void* cc, const void* sc, void* qb, void* kb, void* vb, const void* d_anchor_pos, void* stream) {
    hipLaunchKernelGGL(i4_dfl_blk_qkv_norm_rope_kernel, dim3(18, 8), dim3(128), 0, (hipStream_t)stream,
        (const float*)qkv, (const __half*)qw, (const __half*)kw, (const __half*)cc, (const __half*)sc,
        (__half*)qb, (__half*)kb, (__half*)vb, (const int32_t*)d_anchor_pos);
}

void launch_i4_dfl_attn_q8(const void* qb, const void* ctx_k, const void* ctx_v, const void* blk_k, const void* blk_v, void* qi_2k, void* sc_2k, void* sm_2k, const void* d_anchor_pos, void* stream) {
    hipLaunchKernelGGL(i4_dfl_attn_q8_kernel, dim3(16, 8), dim3(128), 0, (hipStream_t)stream,
        (const __half*)qb, (const __half*)ctx_k, (const __half*)ctx_v, (const __half*)blk_k, (const __half*)blk_v,
        (int32_t*)qi_2k, (float*)sc_2k, (float*)sm_2k, (const int32_t*)d_anchor_pos);
}

void launch_i4_dfl_silu_mul_q8(const void* gu, void* qi_6k, void* sc_6k, void* sm_6k, void* stream) {
    hipLaunchKernelGGL(i4_dfl_silu_mul_q8_kernel, dim3(192, 8), dim3(32), 0, (hipStream_t)stream,
        (const float*)gu, (int32_t*)qi_6k, (float*)sc_6k, (float*)sm_6k);
}

void launch_i4_dfl_topk16(const void* logits, void* v1, void* i1, const void* d2t, void* unary, void* cand, int V, void* stream) {
    hipStream_t s = (hipStream_t)stream;
    int n_blk = (V + 2047) / 2048;
    hipLaunchKernelGGL(i4_dfl_topk16_stage1_kernel, dim3(n_blk, 7), dim3(256), 0, s, (const float*)logits, (float*)v1, (int32_t*)i1, V, n_blk);
    hipLaunchKernelGGL(i4_dfl_topk16_stage2_kernel, dim3(7), dim3(256), 0, s, (const float*)v1, (const int32_t*)i1, (const int64_t*)d2t, (float*)unary, (int32_t*)cand, n_blk);
}

void launch_i4_gpu_engram_gather_dequant(
    const void* table_gpu, const void* lut256, const void* tok_ids, const void* d_ctx,
    int64_t eos, int64_t m0, int64_t m1, int64_t m2,
    const void* d_sizes, const void* d_offsets,
    void* out_f16, void* qi_2k, void* sc_2k, void* sm_2k, int T, void* stream
) {
    hipLaunchKernelGGL(i4_gpu_engram_gather_dequant_kernel, dim3(16, T), dim3(128), 0, (hipStream_t)stream,
        (const uint8_t*)table_gpu, (const float*)lut256, (const int32_t*)tok_ids, (const int32_t*)d_ctx,
        eos, m0, m1, m2, (const int64_t*)d_sizes, (const int64_t*)d_offsets,
        (__half*)out_f16, (int32_t*)qi_2k, (float*)sc_2k, (float*)sm_2k, T);
}

void launch_i4_dfl_selector_walk(const void* unary, const void* cand, const void* hp, const void* pred_cb, const void* succ_cb, const void* d_anchor, void* draft_ids, void* conf_out, void* stream) {
    hipLaunchKernelGGL(i4_dfl_selector_walk_kernel, dim3(1), dim3(512), 0, (hipStream_t)stream,
        (const float*)unary, (const int32_t*)cand, (const float*)hp, (const __half*)pred_cb, (const __half*)succ_cb,
        (const int32_t*)d_anchor, (int32_t*)draft_ids, (float*)conf_out);
}

void launch_i4_prefill_gdn_conv_tiled(
    const void* qkvz, void* conv_state, const void* cw,
    void* q_out, void* k_out, void* v_out, int T, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_prefill_gdn_conv_tiled_kernel, dim3(64, (T + 31) / 32), dim3(128), 0, s,
        (const __half*)qkvz, (const float*)conv_state, (const float*)cw,
        (float*)q_out, (float*)k_out, (float*)v_out, T);
    hipLaunchKernelGGL(i4_prefill_gdn_update_conv_state_kernel, dim3(32), dim3(256), 0, s,
        (const __half*)qkvz, (float*)conv_state, T);
}

void launch_i4_prefill_qsa_idx_norm_rope_pool(
    const void* idx_qk, const void* iq_norm, const void* ik_norm,
    const void* cos_cache, const void* sin_cache,
    void* idx_q_f16, void* idx_k_cache, void* idx_k_grp, void* q_blk,
    int T, int pos0, int do_pool_q, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_prefill_qsa_idx_norm_rope_kernel, dim3(5, T), dim3(128), 0, s,
        (const float*)idx_qk, (const __half*)iq_norm, (const __half*)ik_norm,
        (const __half*)cos_cache, (const __half*)sin_cache,
        (__half*)idx_q_f16, (__half*)idx_k_cache, T, pos0);
    int g0 = pos0 / 4;
    int kv_len = pos0 + T;
    int n_kgrp_new = (kv_len + 3) / 4 - g0;
    if (n_kgrp_new > 0) {
        hipLaunchKernelGGL(i4_prefill_qsa_idx_pool_k_kernel, dim3(n_kgrp_new), dim3(128), 0, s,
            (const __half*)idx_k_cache, (__half*)idx_k_grp, g0, kv_len);
    }
    if (do_pool_q) {
        int n_qb = (T + 31) / 32;
        hipLaunchKernelGGL(i4_prefill_qsa_idx_pool_q_kernel, dim3(4, n_qb), dim3(128), 0, s,
            (const __half*)idx_q_f16, (__half*)q_blk, T);
    }
}

void launch_i4_prefill_moe_route_sort(
    const void* logits, void* top_exp, void* top_w,
    void* counts, void* offsets, void* cursor,
    void* sorted_tok, void* sorted_w,
    void* tile_exp, void* tile_off, void* tile_len, void* d_ntiles,
    int T, int bm, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_prefill_moe_route_topk8_count_kernel, dim3(T), dim3(256), 0, s,
        (const float*)logits, (int32_t*)top_exp, (float*)top_w, (int32_t*)counts, T);
    hipLaunchKernelGGL(i4_prefill_moe_prefix_tiles_kernel, dim3(1), dim3(256), 0, s,
        (int32_t*)counts, (int32_t*)offsets, (int32_t*)cursor,
        (int32_t*)tile_exp, (int32_t*)tile_off, (int32_t*)tile_len, (int32_t*)d_ntiles, bm);
    int total = T * 8;
    hipLaunchKernelGGL(i4_prefill_moe_scatter_kernel, dim3((total + 255) / 256), dim3(256), 0, s,
        (const int32_t*)top_exp, (const float*)top_w, (const int32_t*)offsets, (int32_t*)cursor,
        (int32_t*)sorted_tok, (float*)sorted_w, total);
}

void launch_i4_qsa_attn_gate_q8_splitkv(
    const void* q, const void* kc, const void* vc, const void* gb,
    void* po, void* pml, void* qi, void* sc, void* sm,
    const void* dpos, int T, int gs, int go, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    if (T == 1) {
        hipLaunchKernelGGL(i4_qsa_gqa8_splitkv_t1_s1_kernel, dim3(2, I4_SPLITKV_S), dim3(256), 0, s,
            (const __half*)q, (const __half*)kc, (const __half*)vc, (const int32_t*)dpos, (float*)po, (float*)pml);
    } else {
        hipLaunchKernelGGL(i4_qsa_gqa8_splitkv_wmma_s1_kernel, dim3(2, I4_SPLITKV_S), dim3(128), 0, s,
            (const _Float16*)q, (const _Float16*)kc, (const _Float16*)vc, (const int32_t*)dpos, (float*)po, (float*)pml, T);
    }
    hipLaunchKernelGGL(i4_qsa_gqa8_splitkv_stage2_kernel, dim3(16, T), dim3(256), 0, s,
        (const float*)po, (const float*)pml, (const float*)gb, (int32_t*)qi, (float*)sc, (float*)sm, T, gs, go);
}

void launch_i4_dfl_attn_q8_splitkv(
    const void* qb, const void* ctx_k, const void* ctx_v, const void* blk_k, const void* blk_v,
    void* po, void* pml, void* qi_2k, void* sc_2k, void* sm_2k, const void* d_anchor_pos, void* stream
) {
    hipStream_t s = (hipStream_t)stream;
    hipLaunchKernelGGL(i4_dfl_attn_gqa8_splitkv_wmma_s1_kernel, dim3(2, I4_SPLITKV_S), dim3(128), 0, s,
        (const _Float16*)qb, (const _Float16*)ctx_k, (const _Float16*)ctx_v, (const _Float16*)blk_k, (const _Float16*)blk_v,
        (const int32_t*)d_anchor_pos, (float*)po, (float*)pml);
    hipLaunchKernelGGL(i4_dfl_attn_gqa8_splitkv_stage2_kernel, dim3(16, 8), dim3(128), 0, s,
        (const float*)po, (const float*)pml, (int32_t*)qi_2k, (float*)sc_2k, (float*)sm_2k);
}

void launch_i4_prefill_gdn_ab_beta_g(
    const void* mixed_f16, const void* ab_f16_t, const void* A_log, const void* dt_bias,
    void* beta_out, void* g_out, int T, void* stream
) {
    hipLaunchKernelGGL(i4_prefill_gdn_ab_beta_g_wmma_kernel, dim3((T + 63) / 64), dim3(256), 0, (hipStream_t)stream,
        (const _Float16*)mixed_f16, (const _Float16*)ab_f16_t, (const float*)A_log, (const float*)dt_bias,
        (float*)beta_out, (float*)g_out, T);
}

}  // extern "C"
