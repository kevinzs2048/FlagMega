/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
// Q4_K / Q5_K / Q6_K weights on HVX (v73): the decode matrix-vector products
// (int16_block32 activations, as q8_0_hvx.h) and the FP16 weight tiles of the
// HMX prefill products (hmx_q8_0.h), over one in-place panel layout.
//
// Panel layout. A matrix with N % 32 == 0 rows is rearranged in place, once,
// into panels of 32 rows; a panel is a run of units, a unit the 32 rows'
// blocks over 256 columns (Q4_K, Q5_K: one block per row) or 512 columns
// (Q6_K: two blocks per row), so the matrix keeps its size and offsets:
//   Q4_K (4608 B): [4 x 1024 B nibbles][512 B header]
//   Q5_K (5632 B): [4 x 1024 B nibbles][4 x 256 B fifth bits][512 B header]
//   Q6_K (13440 B): per block [4 x 1024 B nibbles][4 x 512 B high pairs]
//                   [512 B int8 scales], then [128 B FP16 d of both blocks]
// Tile pair t of a block covers its columns [64 t, 64 t + 64): tile 2t is
// [64 t, 64 t + 32), tile 2t + 1 the next 32. Nibble byte p * 64 + 2 c + r
// of pair t holds row c's column 2p + r of tile 2t (low nibble) and of tile
// 2t + 1 (high nibble), so vector v of a pair, split into nibbles, is vector
// v of each tile in the Q8_0 tile order (q8_0_hvx.h): it widens (vunpack)
// to the 32 x 2 halfword pairs of vdmpy and of an HMX FP16 weight tile.
// Q5_K fifth bits: byte i of vector w of pair t, bits 2u and 2u + 1, belong
// to nibble byte i of vector 4w + u (low and high nibble). Q6_K high pairs:
// byte i of vector w, bits 4u..4u+1 and 4u+2..4u+3, to nibble byte i of
// vector 2w + u. Header (Q4_K, Q5_K): halfword lanes 2c, 2c + 1 of vector 0
// are d[c] and dmin[c]; vectors 1..3 hold the 12 GGUF scale bytes as planes:
// byte 32 i + c of the planes is row c's scale byte i. Q6_K scales: byte
// 32 j + c is row c's sub-block (16 columns) j scale; the d vector holds
// d[c] of block b of the unit in halfword lane 2c + b.
//
// Arithmetic. Decode: each 32-column block's exact int32 dot of codes and
// int16 activation codes, scaled in FP32: Q4_K/Q5_K  s * (d sc) dot - (dmin m)
// * (s * sum codes); Q6_K s * (d sc) dot per 16 columns (code - 32), summed
// in FP32 over K (math._block_scaled int16_block32; results differ from the
// scalar reference only by FP32 rounding). HMX tiles (fp16_hmx for these
// encodings, math._quantized.decode_native_rows_fp16_hmx): the sub-block
// scale and offset rounded to FP16 first, S = fp16(d sc), B = fp16(dmin m),
// weight fp16(fp16(code S) - B) (Q6_K fp16((code - 32) S)).
#include <ftt/arch/hexagon/q8_0_hvx.h>
#include <ftt/quantized_ops.h>

namespace ftt {
namespace hexagon {

using kq_encoding = ::ftt::quantized::encoding;

template <kq_encoding F> struct kq_format;
template <> struct kq_format<kq_encoding::q4_k> {
    static constexpr int64_t block_bytes = 144, unit_blocks = 1, unit_tiles = 8, unit_bytes = 4608, header = 4096;
};
template <> struct kq_format<kq_encoding::q5_k> {
    static constexpr int64_t block_bytes = 176, unit_blocks = 1, unit_tiles = 8, unit_bytes = 5632, header = 5120;
};
template <> struct kq_format<kq_encoding::q6_k> {
    static constexpr int64_t block_bytes = 210, unit_blocks = 2, unit_tiles = 16, unit_bytes = 13440, header = 0;
};
template <> struct kq_format<kq_encoding::q8_0> {
    static constexpr int64_t block_bytes = 272, unit_blocks = 1, unit_tiles = 8, unit_bytes = 8704, header = 0;
};
static_assert(kq_format<kq_encoding::q4_k>::unit_bytes == 32 * 144, "Q4_K unit");
static_assert(kq_format<kq_encoding::q5_k>::unit_bytes == 32 * 176, "Q5_K unit");
static_assert(kq_format<kq_encoding::q6_k>::unit_bytes == 64 * 210, "Q6_K unit");
static_assert(kq_format<kq_encoding::q8_0>::unit_bytes == 4 * q8_0_pair_bytes, "Q8_0 unit");

template <kq_encoding F> constexpr int kq_format_id() { return 1 + static_cast<int>(F); }
template <kq_encoding F> constexpr int64_t kq_row_bytes(int64_t k) { return k / 256 * kq_format<F>::block_bytes; }
template <kq_encoding F> constexpr int64_t kq_unit_k() { return 256 * kq_format<F>::unit_blocks; }
template <kq_encoding F> constexpr bool kq_shape(int64_t rows, int64_t k) {
    return rows > 0 && rows % 32 == 0 && k > 0 && k % kq_unit_k<F>() == 0;
}

// ---- layout ownership (the q8_0_hvx.h table, by byte range and format) ----
template <kq_encoding F> inline bool kq_can_prepare(const unsigned char *base, int64_t rows, int64_t k) {
    if (!kq_shape<F>(rows, k)) return false;
    const int64_t bytes = rows * kq_row_bytes<F>(k);
    const q8_0_range *range = panel_find(base, bytes);
    if (!range) return true;
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    return range->panels && range->format == kq_format_id<F>() && range->rel == rel && range->bytes == bytes;
}

template <kq_encoding F> inline bool pin_kq_gguf(const unsigned char *base, int64_t rows, int64_t k) {
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    (void)base, (void)rows, (void)k;
    return true;  // nothing is ever laid out in place (q8_0_hvx.h, op-library weights)
#endif
    const int64_t bytes = rows * kq_row_bytes<F>(k);
    if (q8_0_range *range = panel_find(base, bytes)) return !range->panels;
    return panel_register(base, rows, k, bytes, kq_format_id<F>(), false);
}

// One unit (`unit` of a panel) from the panel's 32 GGUF rows (`rows`).
template <kq_encoding F>
inline void kq_repack_unit(const unsigned char *rows, int64_t row_bytes, int64_t unit, unsigned char *target) {
    using fmt = kq_format<F>;
    memset(target, 0, fmt::unit_bytes);
    for (int c = 0; c < 32; ++c) {
        const unsigned char *row = rows + c * row_bytes;
        if constexpr (F == kq_encoding::q8_0) {
            for (int pair = 0; pair < 4; ++pair) {
                unsigned char *tiles = target + pair * q8_0_pair_bytes;
                for (unsigned j = 0; j < 2; ++j) {
                    const int64_t block = unit * 8 + 2 * pair + j;
                    const unsigned char *source = row + block * 34;
                    for (unsigned k = 0; k < 32; ++k)
                        tiles[j * q8_0_tile_bytes + (k / 2) * 64 + 2 * c + (k % 2)] = source[2 + k];
                    memcpy(tiles + 2 * q8_0_tile_bytes + (2 * c + j) * 2, source, 2);
                }
            }
        } else if constexpr (F == kq_encoding::q6_k) {
            for (int b = 0; b < 2; ++b) {
                const unsigned char *block = row + (2 * unit + b) * fmt::block_bytes;
                unsigned char *out = target + b * 6656;
                auto code = [&](int column) -> unsigned {  // the 6-bit code (0..63) of a column of the block
                    const int g = column / 32, l = column % 32;
                    const unsigned low = (block[(g / 4) * 64 + (g % 2) * 32 + l] >> (4 * ((g / 2) % 2))) & 15;
                    const unsigned high = (block[128 + (g / 4) * 32 + l] >> (2 * (g % 4))) & 3;
                    return low | (high << 4);
                };
                for (int t = 0; t < 4; ++t)
                    for (int j = 0; j < 32; ++j) {
                        const unsigned a = code(64 * t + j), h = code(64 * t + 32 + j);
                        const int p = j / 2, r = j % 2, v = p / 2, lane = (p % 2) * 64 + 2 * c + r;
                        out[t * 1024 + v * 128 + lane] = static_cast<unsigned char>((a & 15) | ((h & 15) << 4));
                        out[4096 + t * 512 + (v / 2) * 128 + lane] |=
                            static_cast<unsigned char>(((a >> 4) | ((h >> 4) << 2)) << (4 * (v % 2)));
                    }
                for (int j = 0; j < 16; ++j) out[6144 + j * 32 + c] = block[192 + j];
                target[13312 + (2 * c + b) * 2] = block[208];
                target[13312 + (2 * c + b) * 2 + 1] = block[209];
            }
        } else {
            const unsigned char *block = row + unit * fmt::block_bytes;
            const unsigned char *qs = block + (F == kq_encoding::q5_k ? 48 : 16);
            for (int t = 0; t < 4; ++t)
                for (int j = 0; j < 32; ++j) {
                    const int p = j / 2, r = j % 2, v = p / 2, lane = (p % 2) * 64 + 2 * c + r;
                    // GGUF byte qs[32 t + j]: low nibble column j of group 2t, high of group 2t + 1.
                    target[t * 1024 + v * 128 + lane] = qs[t * 32 + j];
                    if constexpr (F == kq_encoding::q5_k) {
                        const unsigned bits = block[16 + j];
                        target[4096 + t * 256 + (v / 4) * 128 + lane] |= static_cast<unsigned char>(
                            (((bits >> (2 * t)) & 1) | (((bits >> (2 * t + 1)) & 1) << 1)) << (2 * (v % 4)));
                    }
                }
            for (int i = 0; i < 4; ++i) target[fmt::header + 4 * c + i] = block[i];
            for (int i = 0; i < 12; ++i) target[fmt::header + 128 + i * 32 + c] = block[4 + i];
        }
    }
}

template <kq_encoding F> struct kq_prepare_job {
    unsigned char *base;
    int64_t panels, k;
    int failed;
};

template <kq_encoding F> inline void kq_prepare_part(void *opaque, unsigned part, unsigned parts) {
    auto &job = *static_cast<kq_prepare_job<F> *>(opaque);
    const int64_t row_bytes = kq_row_bytes<F>(job.k), panel_bytes = row_bytes * 32;
    auto *scratch = static_cast<unsigned char *>(malloc(static_cast<size_t>(panel_bytes)));
    if (!scratch) {
        __atomic_store_n(&job.failed, 1, __ATOMIC_RELAXED);
        return;
    }
    const int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    const int64_t units = job.k / kq_unit_k<F>();
    for (int64_t panel = first; panel < last; ++panel) {
        unsigned char *target = job.base + panel * panel_bytes;
        memcpy(scratch, target, static_cast<size_t>(panel_bytes));
        for (int64_t unit = 0; unit < units; ++unit) {
            unsigned char *uptr = target + unit * kq_format<F>::unit_bytes;
            kq_repack_unit<F>(scratch, row_bytes, unit, uptr);
#if defined(FTT_HEXAGON_Q4K_VRMPY)
            if constexpr (F == kq_encoding::q4_k) {
                for (int64_t v = 0; v < kq_format<kq_encoding::q4_k>::header / 128; ++v) {
                    auto *p = reinterpret_cast<HVX_UVector *>(uptr + v * 128);
                    const HVX_Vector cur = *p;
                    *p = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(cur, 64), cur, -2));
                }
            }
#endif
        }
    }
    free(scratch);
}

// Rearrange a GGUF matrix into panel layout in place (once). False when the
// shape has no panel layout or the range is pinned or overlaps another.
template <kq_encoding F> inline bool prepare_kq(const unsigned char *base, int64_t rows, int64_t k) {
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    if (!g_oplib_preparing) return false;  // only a staging copy is laid out
#endif
    if (!kq_shape<F>(rows, k)) return false;
    const int64_t bytes = rows * kq_row_bytes<F>(k);
    if (q8_0_range *range = panel_find(base, bytes)) {
        uintptr_t rel = 0;
        unsigned int tag = 0;
        panel_identity(base, rel, tag);
        return range->panels && range->format == kq_format_id<F>() && range->rel == rel && range->bytes == bytes;
    }
    kq_prepare_job<F> job{const_cast<unsigned char *>(base), rows / 32, k, 0};
    parallel_parts(kq_prepare_part<F>, &job);
    if (job.failed) __builtin_trap();
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(base), static_cast<qurt_size_t>(bytes), QURT_MEM_CACHE_FLUSH,
                         QURT_MEM_DCACHE);
    return panel_register(base, rows, k, bytes, kq_format_id<F>(), true);
}

// ---- unit decoding helpers ------------------------------------------------------
inline HVX_Vector kq_load(const unsigned char *p) { return *reinterpret_cast<const HVX_UVector *>(p); }


// Bytes 32 g + c (g = 0..3) -> four word vectors, lane c of vector g.
inline void kq_bytes_to_words(HVX_Vector bytes, HVX_Vector *words) {
    const HVX_VectorPair h = Q6_Wuh_vunpack_Vub(bytes);
    const HVX_VectorPair lo = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(h)), hi = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(h));
    words[0] = Q6_V_lo_W(lo);
    words[1] = Q6_V_hi_W(lo);
    words[2] = Q6_V_lo_W(hi);
    words[3] = Q6_V_hi_W(hi);
}
inline void kq_sbytes_to_words(HVX_Vector bytes, HVX_Vector *words) {  // signed
    const HVX_VectorPair h = Q6_Wh_vunpack_Vb(bytes);
    const HVX_VectorPair lo = Q6_Ww_vunpack_Vh(Q6_V_lo_W(h)), hi = Q6_Ww_vunpack_Vh(Q6_V_hi_W(h));
    words[0] = Q6_V_lo_W(lo);
    words[1] = Q6_V_hi_W(lo);
    words[2] = Q6_V_lo_W(hi);
    words[3] = Q6_V_hi_W(hi);
}
// Halfwords 32 g + c (g = 0, 1 of `half`) -> two halfword vectors, lanes 2c and 2c + 1 of vector g.
inline void kq_dup_halves(HVX_Vector half, HVX_Vector *out) {
    const HVX_VectorPair d = Q6_W_vshuff_VVR(half, half, -2);
    out[0] = Q6_V_lo_W(d);
    out[1] = Q6_V_hi_W(d);
}
// Bytes 32 g + c (g = 0..3) -> four HF vectors, lanes 2c, 2c + 1 of vector g (unsigned or signed bytes).
template <bool Signed> inline void kq_bytes_to_hf_dup(HVX_Vector bytes, HVX_Vector *out) {
    const HVX_VectorPair h = Signed ? Q6_Wh_vunpack_Vb(bytes) : Q6_Wuh_vunpack_Vub(bytes);
    kq_dup_halves(Q6_V_lo_W(h), out);
    kq_dup_halves(Q6_V_hi_W(h), out + 2);
    for (int i = 0; i < 4; ++i) out[i] = Q6_Vhf_vcvt_Vh(out[i]);
}

// Q4_K/Q5_K: the four scale/min byte vectors of a unit header (groups 0-3, 4-7).
struct kq_scale_bytes {
    HVX_Vector sc_lo, sc_hi, m_lo, m_hi;
};
inline kq_scale_bytes kq_scales(const unsigned char *header) {
    const HVX_Vector a = kq_load(header + 128), b = kq_load(header + 256), c = kq_load(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
    kq_scale_bytes s;
    s.sc_lo = Q6_V_vand_VV(a, six);
    s.m_lo = Q6_V_vand_VV(b, six);
    s.sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top));
    s.m_hi = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top));
    return s;
}

// Byte shift of every lane left by s (s < 0: right by -s); only bits that do
// not cross a byte are read afterwards (the caller masks them).
inline HVX_Vector kq_shift(HVX_Vector v, int s) {
    return s >= 0 ? Q6_Vh_vasl_VhR(v, s) : Q6_Vub_vlsr_VubR(v, -s);
}

// Nibble vector `v` of pair `t` of a unit block, split into the codes of tile
// 2t (low) and 2t + 1 (high) as bytes (Q6_K: code - 32, signed).
template <bool Aligned> __attribute__((always_inline)) inline HVX_Vector kq_vload(const unsigned char *p) {
    if constexpr (Aligned) return *reinterpret_cast<const HVX_Vector *>(p);
    else return *reinterpret_cast<const HVX_UVector *>(p);
}

// Nibble vector `v` of pair `t` of a unit block, split into the codes of tile
// 2t (low) and 2t + 1 (high) as bytes (Q6_K: code - 32, signed). Aligned: the
// block is 128-byte aligned (VTCM stream buffers).
template <kq_encoding F, bool Aligned = false>
__attribute__((always_inline)) inline void kq_codes(const unsigned char *block, int t, int v, HVX_Vector &low,
                                                    HVX_Vector &high) {
    const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v * 128);
    low = Q6_V_vand_VV(n, Q6_Vb_vsplat_R(15));
    high = Q6_Vub_vlsr_VubR(n, 4);
    if constexpr (F == kq_encoding::q5_k) {
        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 256 + (v / 4) * 128), bit = Q6_Vb_vsplat_R(16);
        const int u = v % 4;
        low = Q6_V_vor_VV(low, Q6_V_vand_VV(kq_shift(x, 4 - 2 * u), bit));
        high = Q6_V_vor_VV(high, Q6_V_vand_VV(kq_shift(x, 3 - 2 * u), bit));
    } else if constexpr (F == kq_encoding::q6_k) {
        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + (v / 2) * 128), bits = Q6_Vb_vsplat_R(48);
        const int u = v % 2;
        low = Q6_V_vor_VV(low, Q6_V_vand_VV(kq_shift(x, 4 - 4 * u), bits));
        high = Q6_V_vor_VV(high, Q6_V_vand_VV(kq_shift(x, 2 - 4 * u), bits));
        low = Q6_Vb_vsub_VbVb(low, Q6_Vb_vsplat_R(32));
        high = Q6_Vb_vsub_VbVb(high, Q6_Vb_vsplat_R(32));
    }
}

// ---- matrix-vector product (int16_block32 activations) ---------------------------
struct kq_matvec_job {
    const unsigned char *base;
    int64_t panels, k;
    const uint32_t *words;  // int16 codes, two per word (or int8 for Q4_K/Q6_K I8 vrmpy)
    const float *scales;    // activation scale per 32-block
    const float *sums;      // scale * sum of codes per 32-block
    float *out;
    unsigned char *vtcm;    // pool_parts slots of q8_0_slot_bytes, or null
    const int32_t *bias16;  // Q6_K v79+: 32 * sum(codes) per 16-col sub-block
};

// The int32 dot of 32 rows x 32 columns of one tile, as four independent
// vdmpy chains (the vector multiply latency, not its throughput, bounds one chain).
struct kq_dots {
    HVX_Vector a0, a1, b0, b1;
};

#if defined(FTT_HEXAGON_Q4K_VRMPY)
inline void kq_quantize_int8_block32_range(const float *x, int64_t begin, int64_t end, int8_t *codes, float *scales,
                                           float *sums) {
    const HVX_Vector magnitude = Q6_V_vsplat_R(0x7fffffff), magic = Q6_V_vsplat_R(0x4b400000);
    const HVX_Vector high = Q6_V_vsplat_R(127), low = Q6_V_vsplat_R(-127);
    for (int64_t base = begin; base < end; base += 128) {
        HVX_Vector words[4];
        for (int j = 0; j < 4; ++j) {
            const HVX_Vector v = *reinterpret_cast<const HVX_UVector *>(x + base + 32 * j);
            HVX_Vector m = Q6_V_vand_VV(v, magnitude);
            for (int bytes = 64; bytes >= 4; bytes >>= 1) m = Q6_Vw_vmax_VwVw(m, Q6_V_vror_VR(m, bytes));
            const int32_t amax_bits = hvx_lane0_bits(m);
            float amax;
            memcpy(&amax, &amax_bits, 4);
            const float scale = amax / 127.0f, inverse = scale > 0.0f ? 1.0f / scale : 0.0f;
            int32_t inverse_bits;
            memcpy(&inverse_bits, &inverse, 4);
            const HVX_Vector rounded = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(v, Q6_V_vsplat_R(inverse_bits)), magic);
            words[j] = Q6_Vw_vmax_VwVw(Q6_Vw_vmin_VwVw(Q6_Vw_vsub_VwVw(rounded, magic), high), low);
            HVX_Vector s = words[j];
            for (int bytes = 64; bytes >= 4; bytes >>= 1) s = Q6_Vw_vadd_VwVw(s, Q6_V_vror_VR(s, bytes));
            const int32_t total = hvx_lane0_bits(s);
            scales[(base + 32 * j) / 32] = scale;
            sums[(base + 32 * j) / 32] = scale * float(total);
        }
        const HVX_Vector h01 = Q6_Vh_vpacke_VwVw(words[1], words[0]), h23 = Q6_Vh_vpacke_VwVw(words[3], words[2]);
        *reinterpret_cast<HVX_UVector *>(codes + base) = Q6_Vb_vpacke_VhVh(h23, h01);
    }
}

template <int64_t K>
inline void kq_quantize_int8_block32(const float *x, int8_t *codes, float *scales, float *sums) {
    if constexpr (K >= 1024) {
        parallel_for(K / 128, [&](int64_t begin, int64_t end) {
            kq_quantize_int8_block32_range(x, begin * 128, end * 128, codes, scales, sums);
        });
    } else {
        kq_quantize_int8_block32_range(x, 0, K, codes, scales, sums);
    }
}

template <bool Aligned = false>
__attribute__((always_inline)) inline HVX_Vector kq_unit_dot_q4k_vrmpy(const kq_matvec_job &job,
                                                                       const unsigned char *unit, int64_t index,
                                                                       HVX_Vector acc) {
    using fmt = kq_format<kq_encoding::q4_k>;
    const int64_t block0 = index * fmt::unit_tiles;
    const unsigned char *header = unit + fmt::header;
    const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(header));
    const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256),
                     c = kq_vload<Aligned>(header + 384);
    const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const HVX_Vector scb = half ? Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top))
                                    : Q6_V_vand_VV(a, six);
        const HVX_Vector mnb = half ? Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top))
                                    : Q6_V_vand_VV(b, six);
        HVX_Vector sc[4], mn[4];
        kq_bytes_to_words(scb, sc);
        kq_bytes_to_words(mnb, mn);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int t = 2 * half + p;
            const int64_t ba = block0 + 2 * t, bb = ba + 1;
            const uint32_t *wa = job.words + ba * 8, *wb = job.words + bb * 8;
            HVX_Vector da0 = Q6_V_vzero(), db0 = Q6_V_vzero(), da1 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
            for (int v = 0; v < 8; v += 2) {
                HVX_Vector l0, h0, l1, h1;
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v, l0, h0);
                kq_codes<kq_encoding::q4_k, Aligned>(unit, t, v + 1, l1, h1);
                da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, l0, static_cast<int>(wa[v]));
                db0 = Q6_Vw_vrmpyacc_VwVubRb(db0, h0, static_cast<int>(wb[v]));
                da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, l1, static_cast<int>(wa[v + 1]));
                db1 = Q6_Vw_vrmpyacc_VwVubRb(db1, h1, static_cast<int>(wb[v + 1]));
            }
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int g = 2 * p + e;
                const int64_t blk = e ? bb : ba;
                const HVX_Vector ds = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[g]));
                const HVX_Vector dmn = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[g]));
                const HVX_Vector dot = e ? Q6_Vw_vadd_VwVw(db0, db1) : Q6_Vw_vadd_VwVw(da0, da1);
                const HVX_Vector term = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot),
                                                           Q6_Vsf_vmpy_VsfVsf(ds, hvx_f32(job.scales[blk])));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vsub_VsfVsf(term, Q6_Vsf_vmpy_VsfVsf(dmn, hvx_f32(job.sums[blk]))));
            }
        }
    }
    return acc;
}
#endif

// acc += one unit (columns [unit * unit_k, ...)) of a panel against the activation.
template <kq_encoding F, bool Aligned = false>
__attribute__((always_inline)) inline HVX_Vector kq_unit_dot(const kq_matvec_job &job, const unsigned char *unit,
                                                            int64_t index, HVX_Vector acc) {
#if defined(FTT_HEXAGON_Q4K_VRMPY)
    if constexpr (F == kq_encoding::q4_k) return kq_unit_dot_q4k_vrmpy<Aligned>(job, unit, index, acc);
#endif
    using fmt = kq_format<F>;
    const int64_t block0 = index * fmt::unit_tiles;  // the unit's first 32-column block
    if constexpr (F == kq_encoding::q8_0) {
        const q8_0_matvec_job qj{nullptr, 0, 0, job.words, job.scales, nullptr, nullptr};
#pragma unroll
        for (int p = 0; p < 4; ++p)
            acc = q8_0_pair<Aligned>(qj, unit + p * q8_0_pair_bytes, index * 4 + p, acc);
        return acc;
    } else if constexpr (F == kq_encoding::q6_k) {
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        // Zero-vsub, zero-spill unsigned Q6_K int16 vdmpy unit dot on v79+:
        // Eliminates 128 Q6_Vb_vsub_VbVb(32) per unit via bias16, halves code size via FTT_NO_UNROLL on b,
        // and defers ds[4] decode until after the v-loops so live HVX regs stay <= 12 (zero spills)!
        const HVX_Vector mask15 = Q6_Vb_vsplat_R(15), bits48 = Q6_Vb_vsplat_R(48);
        FTT_NO_UNROLL
        for (int b = 0; b < 2; ++b) {
            const unsigned char *block = unit + b * 6656;
            HVX_Vector block_sf = Q6_V_vzero();
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int64_t ba = block0 + b * 8 + 2 * t, bb = ba + 1;
                const uint64_t *wa = reinterpret_cast<const uint64_t *>(job.words + ba * 16);
                const uint64_t *wb = reinterpret_cast<const uint64_t *>(job.words + bb * 16);
                // Half 0 (v = 0..3)
                HVX_Vector s0_h0, s1_h0;
                {
                    HVX_Vector da0 = Q6_V_vzero(), da1 = Q6_V_vzero();
                    HVX_Vector db0 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int v0 = p * 2, v1 = v0 + 1;
                        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + p * 128);
                        {
                            const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v0 * 128);
                            const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 4), bits48));
                            const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 2), bits48));
                            const HVX_VectorPair l = Q6_Wuh_vunpack_Vub(low), w = Q6_Wuh_vunpack_Vub(high);
                            const uint64_t xa = wa[v0], xb = wb[v0];
                            da0 = Q6_Vw_vdmpyacc_VwVhRh_sat(da0, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                            db0 = Q6_Vw_vdmpyacc_VwVhRh_sat(db0, Q6_V_lo_W(w), static_cast<int>(uint32_t(xb)));
                            da0 = Q6_Vw_vdmpyacc_VwVhRh_sat(da0, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                            db0 = Q6_Vw_vdmpyacc_VwVhRh_sat(db0, Q6_V_hi_W(w), static_cast<int>(uint32_t(xb >> 32)));
                        }
                        {
                            const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v1 * 128);
                            const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(x, bits48));
                            const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 2), bits48));
                            const HVX_VectorPair l = Q6_Wuh_vunpack_Vub(low), w = Q6_Wuh_vunpack_Vub(high);
                            const uint64_t xa = wa[v1], xb = wb[v1];
                            da1 = Q6_Vw_vdmpyacc_VwVhRh_sat(da1, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                            db1 = Q6_Vw_vdmpyacc_VwVhRh_sat(db1, Q6_V_lo_W(w), static_cast<int>(uint32_t(xb)));
                            da1 = Q6_Vw_vdmpyacc_VwVhRh_sat(da1, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                            db1 = Q6_Vw_vdmpyacc_VwVhRh_sat(db1, Q6_V_hi_W(w), static_cast<int>(uint32_t(xb >> 32)));
                        }
                    }
                    s0_h0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(da0, da1), Q6_V_vsplat_R(job.bias16[2 * ba + 0])));
                    s1_h0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(db0, db1), Q6_V_vsplat_R(job.bias16[2 * bb + 0])));
                }
                // Half 1 (v = 4..7)
                HVX_Vector s0_h1, s1_h1;
                {
                    HVX_Vector da0 = Q6_V_vzero(), da1 = Q6_V_vzero();
                    HVX_Vector db0 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int v0 = 4 + p * 2, v1 = v0 + 1;
                        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + (2 + p) * 128);
                        {
                            const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v0 * 128);
                            const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 4), bits48));
                            const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 2), bits48));
                            const HVX_VectorPair l = Q6_Wuh_vunpack_Vub(low), w = Q6_Wuh_vunpack_Vub(high);
                            const uint64_t xa = wa[v0], xb = wb[v0];
                            da0 = Q6_Vw_vdmpyacc_VwVhRh_sat(da0, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                            db0 = Q6_Vw_vdmpyacc_VwVhRh_sat(db0, Q6_V_lo_W(w), static_cast<int>(uint32_t(xb)));
                            da0 = Q6_Vw_vdmpyacc_VwVhRh_sat(da0, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                            db0 = Q6_Vw_vdmpyacc_VwVhRh_sat(db0, Q6_V_hi_W(w), static_cast<int>(uint32_t(xb >> 32)));
                        }
                        {
                            const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v1 * 128);
                            const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(x, bits48));
                            const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 2), bits48));
                            const HVX_VectorPair l = Q6_Wuh_vunpack_Vub(low), w = Q6_Wuh_vunpack_Vub(high);
                            const uint64_t xa = wa[v1], xb = wb[v1];
                            da1 = Q6_Vw_vdmpyacc_VwVhRh_sat(da1, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                            db1 = Q6_Vw_vdmpyacc_VwVhRh_sat(db1, Q6_V_lo_W(w), static_cast<int>(uint32_t(xb)));
                            da1 = Q6_Vw_vdmpyacc_VwVhRh_sat(da1, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                            db1 = Q6_Vw_vdmpyacc_VwVhRh_sat(db1, Q6_V_hi_W(w), static_cast<int>(uint32_t(xb >> 32)));
                        }
                    }
                    s0_h1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(da0, da1), Q6_V_vsplat_R(job.bias16[2 * ba + 1])));
                    s1_h1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(db0, db1), Q6_V_vsplat_R(job.bias16[2 * bb + 1])));
                }
                HVX_Vector ds[4];
                kq_sbytes_to_words(kq_vload<Aligned>(block + 6144 + t * 128), ds);
                const int32_t sa_b = f32_bits(job.scales[ba]), sb_b = f32_bits(job.scales[bb]);
                const HVX_Vector t_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(s0_h0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[0]), sa_b))),
                        Q6_Vqf32_vmpy_VsfVsf(s0_h1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[1]), sa_b)))),
                    Q6_Vqf32_vadd_Vqf32Vqf32(
                        Q6_Vqf32_vmpy_VsfVsf(s1_h0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[2]), sb_b))),
                        Q6_Vqf32_vmpy_VsfVsf(s1_h1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[3]), sb_b)))));
                block_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t_qf, block_sf));
            }
            const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(unit + 13312));
            const HVX_Vector db = b ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
            acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(block_sf, db), acc));
        }
        return acc;
#else
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(unit + 13312));
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const unsigned char *block = unit + b * 6656;
            const HVX_Vector db = b ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
#pragma unroll
            for (int q = 0; q < 4; ++q) {  // pair t = q: sub-blocks 4q .. 4q + 3 (tiles 2q, 2q + 1)
                HVX_Vector ds[4];
                kq_sbytes_to_words(kq_vload<Aligned>(block + 6144 + q * 128), ds);
                const int t = q;
                HVX_Vector dot[2][2][2];  // tile, 16-column half, chain
#pragma unroll
                for (int e = 0; e < 2; ++e)
#pragma unroll
                    for (int h = 0; h < 2; ++h) dot[e][h][0] = dot[e][h][1] = Q6_V_vzero();
                const int64_t ba = block0 + b * 8 + 2 * t, bb = ba + 1;
                const uint64_t *wa = reinterpret_cast<const uint64_t *>(job.words + ba * 16);
                const uint64_t *wb = reinterpret_cast<const uint64_t *>(job.words + bb * 16);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    HVX_Vector low, high;
                    kq_codes<F, Aligned>(block, t, v, low, high);
                    const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), w = Q6_Wh_vunpack_Vb(high);
                    const int half = v / 4, c = v % 2;
                    const uint64_t xa = wa[v], xb = wb[v];
                    dot[0][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[0][half][c], Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                    dot[1][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[1][half][c], Q6_V_lo_W(w), static_cast<int>(uint32_t(xb)));
                    dot[0][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[0][half][c], Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                    dot[1][half][c] = Q6_Vw_vdmpyacc_VwVhRh_sat(dot[1][half][c], Q6_V_hi_W(w), static_cast<int>(uint32_t(xb >> 32)));
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(db, Q6_Vsf_equals_Vw(ds[2 * e]));
                    const HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(db, Q6_Vsf_equals_Vw(ds[2 * e + 1]));
                    const HVX_Vector lo = Q6_Vw_vadd_VwVw(dot[e][0][0], dot[e][0][1]);
                    const HVX_Vector hi = Q6_Vw_vadd_VwVw(dot[e][1][0], dot[e][1][1]);
                    const HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(lo), s0),
                                                              Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(hi), s1));
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(sum, hvx_f32(job.scales[e ? bb : ba])));
                }
            }
        }
        return acc;
#endif
    } else {
        const unsigned char *header = unit + fmt::header;
        const HVX_Vector dm_hf = kq_vload<Aligned>(header);
#if !(defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79))
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(dm_hf);  // lo: d[c], hi: dmin[c]
#endif
        const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256),
                         c = kq_vload<Aligned>(header + 384);
        const HVX_Vector six = Q6_Vb_vsplat_R(63), four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        HVX_Vector pos_qf = Q6_V_vzero(), neg_qf = Q6_V_vzero();
#endif
#pragma unroll
        for (int half = 0; half < 2; ++half) {  // groups 0-3 (pairs 0, 1), then 4-7 (pairs 2, 3)
            const HVX_Vector scb = half ? Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top))
                                        : Q6_V_vand_VV(a, six);
            const HVX_Vector mnb = half ? Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top))
                                        : Q6_V_vand_VV(b, six);
            HVX_Vector sc[4], mn[4];
            kq_bytes_to_words(scb, sc);
            kq_bytes_to_words(mnb, mn);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = 2 * half + p;
                kq_dots dots{Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero()};
                const int64_t ba = block0 + 2 * t, bb = ba + 1;
                // Activation code pairs two words at a time (8-byte aligned: 64-byte blocks).
                const uint64_t *wa = reinterpret_cast<const uint64_t *>(job.words + ba * 16);
                const uint64_t *wb = reinterpret_cast<const uint64_t *>(job.words + bb * 16);
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    HVX_Vector low, high;
                    kq_codes<F, Aligned>(unit, t, v, low, high);
                    const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), h = Q6_Wh_vunpack_Vb(high);
                    const uint64_t xa = wa[v], xb = wb[v];
                    dots.a0 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.a0, Q6_V_lo_W(l), static_cast<int>(uint32_t(xa)));
                    dots.b0 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.b0, Q6_V_lo_W(h), static_cast<int>(uint32_t(xb)));
                    dots.a1 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.a1, Q6_V_hi_W(l), static_cast<int>(uint32_t(xa >> 32)));
                    dots.b1 = Q6_Vw_vdmpyacc_VwVhRh_sat(dots.b1, Q6_V_hi_W(h), static_cast<int>(uint32_t(xb >> 32)));
                }
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int g = 2 * p + e;  // group within this half
                    const int64_t blk = e ? bb : ba;
                    const HVX_Vector dot = e ? Q6_Vw_vadd_VwVw(dots.b0, dots.b1) : Q6_Vw_vadd_VwVw(dots.a0, dots.a1);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                    const HVX_Vector sc_a = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(sc[g]), f32_bits(job.scales[blk])));
                    pos_qf = Q6_Vqf32_vadd_Vqf32Vqf32(pos_qf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot), sc_a));
                    neg_qf = Q6_Vqf32_vadd_Vqf32Vqf32(neg_qf, Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(mn[g]), f32_bits(job.sums[blk])));
#else
                    const HVX_Vector ds = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vw(sc[g]));
                    const HVX_Vector dmn = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vw(mn[g]));
                    const HVX_Vector term = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(dot),
                                                               Q6_Vsf_vmpy_VsfVsf(ds, hvx_f32(job.scales[blk])));
                    acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vsub_VsfVsf(term, Q6_Vsf_vmpy_VsfVsf(dmn, hvx_f32(job.sums[blk]))));
#endif
                }
            }
        }
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(dm_hf);  // lo: d[c], hi: dmin[c]
        const HVX_Vector unit_qf = Q6_Vqf32_vsub_Vqf32Vqf32(
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(dm), Q6_Vsf_equals_Vqf32(pos_qf)),
            Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(dm), Q6_Vsf_equals_Vqf32(neg_qf)));
        acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_equals_Vqf32(unit_qf));
#endif
        return acc;
    }
}

// Units of one UDMA chunk: the largest divisor of a panel's units within a
// Q8_0 chunk's bytes (udma_in_flight chunks fill one part's VTCM slot).
template <kq_encoding F> inline int64_t kq_chunk_units(int64_t units) {
    int64_t chunk = int64_t(q8_0_chunk_pairs_max * q8_0_pair_bytes) / kq_format<F>::unit_bytes;
    if (chunk < 1) chunk = 1;
    while (units % chunk) --chunk;
    return chunk;
}

template <kq_encoding F> inline void kq_matvec_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const kq_matvec_job *>(opaque);
    using fmt = kq_format<F>;
    const int64_t units = job.k / kq_unit_k<F>(), panel_bytes = kq_row_bytes<F>(job.k) * 32;
    const int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    if (first >= last) return;
    if (job.vtcm) {  // the part's panels streamed by UDMA through its VTCM slot (q8_0_matvec_stream)
        const int64_t chunk_units = kq_chunk_units<F>(units);
        const unsigned chunk_bytes = unsigned(chunk_units * fmt::unit_bytes);
        const unsigned char *source = job.base + first * panel_bytes;
        const int64_t chunks = (last - first) * units / chunk_units;
        unsigned char *slots = job.vtcm + part * q8_0_slot_bytes;
        udma_ring &ring = g_udma_rings[part];
        udma_descriptor *pending[udma_in_flight] = {};
        for (int64_t u = 0; u < udma_in_flight && u < chunks; ++u)
            pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
        HVX_Vector acc = Q6_V_vzero();
        int64_t panel = first, unit = 0;
        for (int64_t u = 0; u < chunks; ++u) {
            unsigned char *buffer = slots + (u % udma_in_flight) * chunk_bytes;
            udma_wait(pending[u % udma_in_flight]);
#if defined(FTT_KQ_DMA_ONLY)
            unit += chunk_units;  // measurement builds only: weight streaming without arithmetic
#else
            for (int64_t i = 0; i < chunk_units; ++i, ++unit)
                acc = kq_unit_dot<F, true>(job, buffer + i * fmt::unit_bytes, unit, acc);
#endif
            if (u + udma_in_flight < chunks)  // the chunk was consumed: refill its slot
                pending[u % udma_in_flight] =
                    udma_push(ring, source + (u + udma_in_flight) * chunk_bytes, buffer, chunk_bytes);
            if (unit == units) {
                *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
                acc = Q6_V_vzero();
                ++panel;
                unit = 0;
            }
        }
        return;
    }
    const uint64_t fetch = (uint64_t(fmt::unit_bytes) << 32) | (uint64_t(fmt::unit_bytes) << 16) | uint64_t(units);
    Q6_l2fetch_AP(const_cast<unsigned char *>(job.base + first * panel_bytes), fetch);
    for (int64_t panel = first; panel < last; ++panel) {
        const unsigned char *units_at = job.base + panel * panel_bytes;
        if (panel + 1 < last) Q6_l2fetch_AP(const_cast<unsigned char *>(units_at + panel_bytes), fetch);
        HVX_Vector acc = Q6_V_vzero();
        for (int64_t unit = 0; unit < units; ++unit)
            acc = kq_unit_dot<F>(job, units_at + unit * fmt::unit_bytes, unit, acc);
        *reinterpret_cast<HVX_UVector *>(job.out + panel * 32) = acc;
    }
}

// The int16_block32 (or int8_block32 for Q4_K vrmpy) activation and, per block, scale * sum of codes (+ bias16 for Q6_K).
template <kq_encoding F, int64_t K, class T>
inline void kq_activation(const T *source, const uint32_t *&words, const float *&scales_out, const float *&sums_out,
                          const int32_t *&bias16_out) {
    bias16_out = nullptr;
#if defined(FTT_HEXAGON_Q4K_VRMPY)
    if constexpr (F == kq_encoding::q4_k && std::is_same_v<std::remove_cv_t<T>, float> && (K % 128 == 0)) {
        alignas(128) static int8_t codes8[K];
        alignas(128) static float scales8[K / 32];
        alignas(128) static float sums8[K / 32];
        kq_quantize_int8_block32<K>(source, codes8, scales8, sums8);
        words = reinterpret_cast<const uint32_t *>(codes8);
        scales_out = scales8;
        sums_out = sums8;
        return;
    }
#endif
    if constexpr (std::is_same_v<std::remove_cv_t<T>, float> && K <= 8192 && (K % 64) == 0) {
        if (g_norm_i16_act.source == source && g_norm_i16_act.k == K) {
            if (!g_norm_i16_act.ready) {
                quantize_int16_block32_pool<K>(source, g_norm_i16_act.codes, g_norm_i16_act.scales,
                                               g_norm_i16_act.sums, g_norm_i16_act.bias16);
                g_norm_i16_act.ready = true;
            }
            words = reinterpret_cast<const uint32_t *>(g_norm_i16_act.codes);
            scales_out = g_norm_i16_act.scales;
            sums_out = g_norm_i16_act.sums;
            bias16_out = g_norm_i16_act.bias16;
            return;
        }
    }
    alignas(128) static int16_t codes[K];
    alignas(128) static float scales[K / 32];
    alignas(128) static float sums[K / 32];
    alignas(128) static int32_t bias16[K / 16];
    quantize_int16_block32_pool<K>(source, codes, scales, sums,
                                   F == kq_encoding::q6_k ? bias16 : nullptr);
    words = reinterpret_cast<const uint32_t *>(codes);
    scales_out = scales;
    sums_out = sums;
    bias16_out = bias16;
}

// The dense rows of a call (q8_0_plan's rule, K-quant row bytes), or null.
template <kq_encoding F, int64_t K, class RowAt, class Active>
inline const unsigned char *kq_plan(RowAt row_at, Active active, int64_t capacity, int64_t &rows) {
    if (K % kq_unit_k<F>()) return nullptr;
    static int64_t planned_rows;  // 0 unchecked, -1 no panel rows, else the dense row count
    if (planned_rows == 0) {
        int64_t count = 0;
        while (count < capacity && active(count)) ++count;
        bool dense = count > 0 && count % 32 == 0;
        for (int64_t n = count; dense && n < capacity; ++n) dense = !active(n);
        const unsigned char *first = row_at(0);
        for (int64_t n = 1; dense && n < count; ++n) dense = row_at(n) == first + n * kq_row_bytes<F>(K);
        planned_rows = dense ? count : -1;
    }
    if (planned_rows < 0) return nullptr;
    rows = planned_rows;
    const unsigned char *base = row_at(0);
    return kq_can_prepare<F>(base, rows, K) ? base : nullptr;
}

// The dense rows of a call (like kq_plan, but allows non-multiple-of-32 row counts >= 32 such as
// MiniCPM-V vocab=248,144): repacks the aligned 32-row prefix in place and leaves the 1..31 tail
// rows untouched in GGUF layout for exact scalar tail evaluation.
template <kq_encoding F, int64_t K, class RowAt, class Active>
inline const unsigned char *kq_plan_tail(RowAt row_at, Active active, int64_t capacity,
                                         int64_t &aligned_rows, int64_t &total_rows) {
    if (K % kq_unit_k<F>()) return nullptr;
    static int64_t planned_rows;  // 0 unchecked, -1 no panel rows, else the dense row count
    if (planned_rows == 0) {
        int64_t count = 0;
        while (count < capacity && active(count)) ++count;
        bool dense = count >= 32;
        for (int64_t n = count; dense && n < capacity; ++n) dense = !active(n);
        const unsigned char *first = row_at(0);
        for (int64_t n = 1; dense && n < count; ++n) dense = row_at(n) == first + n * kq_row_bytes<F>(K);
        planned_rows = dense ? count : -1;
    }
    if (planned_rows < 0) return nullptr;
    total_rows = planned_rows;
    aligned_rows = planned_rows & ~int64_t(31);
    const unsigned char *base = row_at(0);
    return kq_can_prepare<F>(base, aligned_rows, K) ? base : nullptr;
}

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
// ---- Q6_K int8_block32 vrmpy path (v79+): shared by MoE I8 stacks and large Q6_K LM heads (>=32K rows) ----
// Matches llama.cpp Q6_K (Q8_K) activation precision with 8x finer block32 granularity while eliminating
// vunpack and -32 vsub (3x fewer VMPY/VPERM ops -> saturates 151 GB/s DDR bandwidth!).
struct kq_q6k_i8_entry {
    uintptr_t rel;
    unsigned int tag;
    bool valid;
};
inline kq_q6k_i8_entry g_kq_q6k_i8_mats[1024];

inline bool kq_q6k_is_i8(const unsigned char *base) {
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    for (const auto &e : g_kq_q6k_i8_mats) {
        if (!e.valid) break;
        if (e.rel == rel && e.tag == tag) return true;
    }
    return false;
}

inline void kq_q6k_relayout_i8_units(unsigned char *base, int64_t u0, int64_t u1) {
    using fmt = kq_format<kq_encoding::q6_k>;
    for (int64_t u = u0; u < u1; ++u) {
        unsigned char *unit = base + u * fmt::unit_bytes;
        for (int b = 0; b < 2; ++b) {
            unsigned char *block = unit + b * 6656;
            for (int v = 0; v < 48; ++v) {
                HVX_UVector *p = reinterpret_cast<HVX_UVector *>(block + v * 128);
                const HVX_Vector cur = *p;
                *p = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_vror_VR(cur, 64), cur, -2));
            }
        }
    }
}

inline void kq_q6k_i8_prepare(const unsigned char *base, int64_t rows, int64_t k) {
    if (kq_q6k_is_i8(base)) return;
    uintptr_t rel = 0;
    unsigned int tag = 0;
    panel_identity(base, rel, tag);
    for (auto &e : g_kq_q6k_i8_mats)
        if (!e.valid) { e = {rel, tag, true}; break; }
    const int64_t total_units = (rows / 32) * (k / 512);
    struct rel_job { unsigned char *base; int64_t units; } rj{const_cast<unsigned char *>(base), total_units};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        const auto &j = *static_cast<const rel_job *>(opaque);
        kq_q6k_relayout_i8_units(j.base, j.units * part / parts, j.units * (part + 1) / parts);
    }, &rj);
    const size_t bytes = size_t(rows) * static_cast<size_t>(kq_row_bytes<kq_encoding::q6_k>(k));
    qurt_mem_cache_clean(reinterpret_cast<qurt_addr_t>(base), bytes, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}

template <bool Aligned = true>
__attribute__((always_inline)) inline HVX_Vector kq_unit_dot_q6k_i8(const kq_matvec_job &job, const unsigned char *unit,
                                                                    int64_t index, HVX_Vector acc) {
    const int64_t block0 = index * kq_format<kq_encoding::q6_k>::unit_tiles;
    const HVX_Vector mask15 = Q6_Vb_vsplat_R(15), bits48 = Q6_Vb_vsplat_R(48);
    FTT_NO_UNROLL
    for (int b = 0; b < 2; ++b) {
        const unsigned char *block = unit + b * 6656;
        HVX_Vector block_sf = Q6_V_vzero();
        FTT_NO_UNROLL
        for (int t = 0; t < 4; ++t) {
            const int64_t ba = block0 + b * 8 + 2 * t, bb = ba + 1;
            const uint32_t *wa = job.words + ba * 8, *wb = job.words + bb * 8;
            const float sa = job.scales[ba], sb = job.scales[bb];
            HVX_Vector s0_h0, s1_h0;
            {
                HVX_Vector da0 = Q6_V_vzero(), db0 = Q6_V_vzero();
                HVX_Vector da1 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int v0 = p * 2, v1 = v0 + 1;
                    const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + p * 128);
                    {
                        const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v0 * 128);
                        const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 4), bits48));
                        const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 2), bits48));
                        da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, low,  static_cast<int>(wa[v0]));
                        db0 = Q6_Vw_vrmpyacc_VwVubRb(db0, high, static_cast<int>(wb[v0]));
                    }
                    {
                        const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v1 * 128);
                        const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(x, bits48));
                        const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 2), bits48));
                        da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, low,  static_cast<int>(wa[v1]));
                        db1 = Q6_Vw_vrmpyacc_VwVubRb(db1, high, static_cast<int>(wb[v1]));
                    }
                }
                s0_h0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(da0, da1), Q6_V_vsplat_R(job.bias16[2 * ba + 0])));
                s1_h0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(db0, db1), Q6_V_vsplat_R(job.bias16[2 * bb + 0])));
            }
            HVX_Vector s0_h1, s1_h1;
            {
                HVX_Vector da0 = Q6_V_vzero(), db0 = Q6_V_vzero();
                HVX_Vector da1 = Q6_V_vzero(), db1 = Q6_V_vzero();
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int v0 = 4 + p * 2, v1 = v0 + 1;
                    const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + (2 + p) * 128);
                    {
                        const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v0 * 128);
                        const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 4), bits48));
                        const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 2), bits48));
                        da0 = Q6_Vw_vrmpyacc_VwVubRb(da0, low,  static_cast<int>(wa[v0]));
                        db0 = Q6_Vw_vrmpyacc_VwVubRb(db0, high, static_cast<int>(wb[v0]));
                    }
                    {
                        const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v1 * 128);
                        const HVX_Vector low = Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(x, bits48));
                        const HVX_Vector high = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 2), bits48));
                        da1 = Q6_Vw_vrmpyacc_VwVubRb(da1, low,  static_cast<int>(wa[v1]));
                        db1 = Q6_Vw_vrmpyacc_VwVubRb(db1, high, static_cast<int>(wb[v1]));
                    }
                }
                s0_h1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(da0, da1), Q6_V_vsplat_R(job.bias16[2 * ba + 1])));
                s1_h1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(db0, db1), Q6_V_vsplat_R(job.bias16[2 * bb + 1])));
            }
            HVX_Vector ds[4];
            kq_sbytes_to_words(kq_vload<Aligned>(block + 6144 + t * 128), ds);
            const int32_t sa_b = f32_bits(sa), sb_b = f32_bits(sb);
            const HVX_Vector t_qf = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(s0_h0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[0]), sa_b))),
                    Q6_Vqf32_vmpy_VsfVsf(s0_h1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[1]), sa_b)))),
                Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(s1_h0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[2]), sb_b))),
                    Q6_Vqf32_vmpy_VsfVsf(s1_h1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(Q6_Vsf_equals_Vw(ds[3]), sb_b)))));
            block_sf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t_qf, block_sf));
        }
        const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(unit + 13312));
        const HVX_Vector db = b ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
        acc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(block_sf, db), acc));
    }
    return acc;
}
#endif

// out[n] = row n . source on HVX (q8_0_rows for K-quant weights); false: nothing written.
template <kq_encoding F, int64_t K, class T, class RowAt, class Active>
inline bool kq_rows(const T *source, RowAt row_at, Active active, int64_t capacity, float *out) {
    int64_t aligned_rows = 0, total_rows = 0;
    const unsigned char *base = kq_plan_tail<F, K>(row_at, active, capacity, aligned_rows, total_rows);
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    if (!base) return false;
    const int64_t staged_bytes = total_rows * kq_row_bytes<F>(K);  // the GGUF tail rows are read from the copy too
    unsigned char *staged = oplib_stage(base, staged_bytes, [&](const unsigned char *c) { return prepare_kq<F>(c, aligned_rows, K); });
    if (!staged) return false;
    base = staged;
#else
    if (!base || !prepare_kq<F>(base, aligned_rows, K)) return false;
#endif
    const uint32_t *words;
    const float *scales, *sums;
    const int32_t *bias16;
    kq_activation<F, K>(source, words, scales, sums, bias16);
    kq_matvec_job job{base, aligned_rows / 32, K, words, scales, sums, out, q8_0_vtcm(), bias16};
    parallel_parts(kq_matvec_part<F>, &job);
    if (total_rows > aligned_rows) {
        const ftt::quantized::int16_block32_activation<K> act_tail(source);
        const int64_t row_bytes = kq_row_bytes<F>(K);
        for (int64_t r = aligned_rows; r < total_rows; ++r)
            out[r] = ftt::quantized::dot<F>(act_tail.values, base + r * row_bytes, K);
    }
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    oplib_unstage(staged, staged_bytes);
#endif
    return true;
}

// A GLU's gate and up (both K-quant of format F) against one activation (q8_0_rows_pair).
template <kq_encoding F, int64_t K, class T, class RowAtA, class RowAtB, class Active>
inline bool kq_rows_pair(const T *source, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity, float *out_a,
                         float *out_b) {
    int64_t rows_a, rows_b;
    const unsigned char *a = kq_plan<F, K>(a_at, active, capacity, rows_a);
    const unsigned char *b = kq_plan<F, K>(b_at, active, capacity, rows_b);
    if (!a || !b || rows_a != rows_b || a == b) return false;
    if (!prepare_kq<F>(a, rows_a, K) || !prepare_kq<F>(b, rows_b, K)) __builtin_trap();
    const uint32_t *words;
    const float *scales, *sums;
    const int32_t *bias16;
    kq_activation<F, K>(source, words, scales, sums, bias16);
    unsigned char *vtcm = q8_0_vtcm();
    struct pair_job {
        kq_matvec_job first, second;
    } job{{a, rows_a / 32, K, words, scales, sums, out_a, vtcm, bias16},
          {b, rows_b / 32, K, words, scales, sums, out_b, vtcm, bias16}};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &pair = *static_cast<pair_job *>(opaque);
        kq_matvec_part<F>(&pair.first, part, parts);
        kq_matvec_part<F>(&pair.second, part, parts);
    }, &job);
    return true;
}

// ---- several activation rows (multi-token decode / speculative verify M=2..64) ----
// Streams each K-quant weight panel ONCE via UDMA into VTCM, unpacks every weight vector ONCE,
// and computes dot products against Group=4 activation rows simultaneously in HVX registers.
struct kq_matmul_job {
    const unsigned char *base;
    int64_t panels, k, rows, out_stride;
    const int16_t *codes;   // rows x k int16 codes
    const float *scales;    // rows x (k / 32) activation scales
    const float *sums;      // rows x (k / 32) activation scale * sum(codes)
    float *out;
    unsigned char *vtcm;
};

template <kq_encoding F, int Group, bool Aligned = true>
__attribute__((noinline)) inline void kq_unit_dot_rows(const kq_matmul_job &job, const unsigned char *unit,
                                                       int64_t index, int64_t m0, float *panel_acc_m0, bool fresh_unit) {
    using fmt = kq_format<F>;
    const int64_t block0 = index * fmt::unit_tiles;
    const int64_t k_blocks = job.k / 32;
    if constexpr (F == kq_encoding::q6_k) {
        const HVX_Vector mask15 = Q6_Vb_vsplat_R(15), bits48 = Q6_Vb_vsplat_R(48), bias32 = Q6_Vb_vsplat_R(32);
        alignas(128) float acc_local[Group * 32];
        for (int r = 0; r < Group; ++r)
            *reinterpret_cast<HVX_Vector *>(acc_local + r * 32) =
                fresh_unit ? Q6_V_vzero() : *reinterpret_cast<const HVX_Vector *>(panel_acc_m0 + r * 32);
        for (int b = 0; b < 2; ++b) {
            const unsigned char *block = unit + b * 6656;
            alignas(128) float bacc[Group * 32];
            for (int r = 0; r < Group; ++r) *reinterpret_cast<HVX_Vector *>(bacc + r * 32) = Q6_V_vzero();
            for (int q = 0; q < 4; ++q) {
                const int t = q;
                const int64_t ba = block0 + b * 8 + 2 * t, bb = ba + 1;
                const uint64_t *wa[Group], *wb[Group];
#pragma unroll
                for (int r = 0; r < Group; ++r) {
                    const uint32_t *rw = reinterpret_cast<const uint32_t *>(job.codes + (m0 + r) * job.k);
                    wa[r] = reinterpret_cast<const uint64_t *>(rw + ba * 16);
                    wb[r] = reinterpret_cast<const uint64_t *>(rw + bb * 16);
                }
                for (int half = 0; half < 2; ++half) {
                    HVX_Vector d0[Group], d1[Group];
#pragma unroll
                    for (int r = 0; r < Group; ++r) { d0[r] = Q6_V_vzero(); d1[r] = Q6_V_vzero(); }
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int v0 = half * 4 + p * 2;
                        const HVX_Vector x = kq_vload<Aligned>(block + 4096 + t * 512 + (v0 / 2) * 128);
                        {
                            const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v0 * 128);
                            const HVX_Vector low = Q6_Vb_vsub_VbVb(
                                Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(kq_shift(x, 4), bits48)), bias32);
                            const HVX_Vector high = Q6_Vb_vsub_VbVb(
                                Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(kq_shift(x, 2), bits48)), bias32);
                            const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), w = Q6_Wh_vunpack_Vb(high);
                            const HVX_Vector ll = Q6_V_lo_W(l), lh = Q6_V_hi_W(l);
                            const HVX_Vector wl = Q6_V_lo_W(w), wh = Q6_V_hi_W(w);
#pragma unroll
                            for (int r = 0; r < Group; ++r) {
                                const uint64_t xa = wa[r][v0], xb = wb[r][v0];
                                d0[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d0[r], ll, static_cast<int>(uint32_t(xa)));
                                d1[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d1[r], wl, static_cast<int>(uint32_t(xb)));
                                d0[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d0[r], lh, static_cast<int>(uint32_t(xa >> 32)));
                                d1[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d1[r], wh, static_cast<int>(uint32_t(xb >> 32)));
                            }
                        }
                        {
                            const int v1 = v0 + 1;
                            const HVX_Vector n = kq_vload<Aligned>(block + t * 1024 + v1 * 128);
                            const HVX_Vector low = Q6_Vb_vsub_VbVb(
                                Q6_V_vor_VV(Q6_V_vand_VV(n, mask15), Q6_V_vand_VV(x, bits48)), bias32);
                            const HVX_Vector high = Q6_Vb_vsub_VbVb(
                                Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 2), bits48)), bias32);
                            const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), w = Q6_Wh_vunpack_Vb(high);
                            const HVX_Vector ll = Q6_V_lo_W(l), lh = Q6_V_hi_W(l);
                            const HVX_Vector wl = Q6_V_lo_W(w), wh = Q6_V_hi_W(w);
#pragma unroll
                            for (int r = 0; r < Group; ++r) {
                                const uint64_t xa = wa[r][v1], xb = wb[r][v1];
                                d0[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d0[r], ll, static_cast<int>(uint32_t(xa)));
                                d1[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d1[r], wl, static_cast<int>(uint32_t(xb)));
                                d0[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d0[r], lh, static_cast<int>(uint32_t(xa >> 32)));
                                d1[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(d1[r], wh, static_cast<int>(uint32_t(xb >> 32)));
                            }
                        }
                    }
                    // Decode scales ONLY after inner v-loop so d0/d1/l/w never spill!
                    HVX_Vector ds[4];
                    kq_sbytes_to_words(kq_vload<Aligned>(block + 6144 + q * 128), ds);
                    const HVX_Vector dsa = Q6_Vsf_equals_Vw(ds[half]);
                    const HVX_Vector dsb = Q6_Vsf_equals_Vw(ds[2 + half]);
#pragma unroll
                    for (int r = 0; r < Group; ++r) {
                        const float sa = job.scales[(m0 + r) * k_blocks + ba];
                        const float sb = job.scales[(m0 + r) * k_blocks + bb];
                        HVX_Vector cur = *reinterpret_cast<const HVX_Vector *>(bacc + r * 32);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                        const HVX_Vector sc0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(dsa, f32_bits(sa)));
                        const HVX_Vector sc1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(dsb, f32_bits(sb)));
                        const HVX_Vector addv = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0[r]), sc0),
                            Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1[r]), sc1)));
                        cur = Q6_Vsf_vadd_VsfVsf(cur, addv);
#else
                        const HVX_Vector sc0 = Q6_Vsf_vmpy_VsfVsf(dsa, hvx_f32(sa));
                        const HVX_Vector sc1 = Q6_Vsf_vmpy_VsfVsf(dsb, hvx_f32(sb));
                        cur = Q6_Vsf_vadd_VsfVsf(cur, Q6_Vsf_vadd_VsfVsf(
                            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0[r]), sc0),
                            Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1[r]), sc1)));
#endif
                        *reinterpret_cast<HVX_Vector *>(bacc + r * 32) = cur;
                    }
                }
            }
            const HVX_VectorPair d = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(unit + 13312));
            const HVX_Vector db = b ? Q6_V_hi_W(d) : Q6_V_lo_W(d);
#pragma unroll
            for (int r = 0; r < Group; ++r) {
                HVX_Vector a_r = *reinterpret_cast<const HVX_Vector *>(acc_local + r * 32);
                const HVX_Vector bv = *reinterpret_cast<const HVX_Vector *>(bacc + r * 32);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                a_r = Q6_Vsf_vadd_VsfVsf(a_r, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(bv, db)));
#else
                a_r = Q6_Vsf_vadd_VsfVsf(a_r, Q6_Vsf_vmpy_VsfVsf(bv, db));
#endif
                *reinterpret_cast<HVX_Vector *>(acc_local + r * 32) = a_r;
            }
        }
        for (int r = 0; r < Group; ++r)
            *reinterpret_cast<HVX_Vector *>(panel_acc_m0 + r * 32) = *reinterpret_cast<const HVX_Vector *>(acc_local + r * 32);
    } else {
        // Zero-spill Q4_K / Q5_K: keep ONLY da[Group], db_dot[Group] (~13 HVX regs) live in inner v=0..7 loop!
        alignas(128) float pos_buf[Group * 32], neg_buf[Group * 32];
        for (int r = 0; r < Group; ++r) {
            *reinterpret_cast<HVX_Vector *>(pos_buf + r * 32) = Q6_V_vzero();
            *reinterpret_cast<HVX_Vector *>(neg_buf + r * 32) = Q6_V_vzero();
        }
        const unsigned char *header = unit + fmt::header;
        for (int t = 0; t < 4; ++t) {
            const int64_t ba = block0 + 2 * t, bb = ba + 1;
            HVX_Vector da[Group], db_dot[Group];
            const uint64_t *wa[Group], *wb[Group];
#pragma unroll
            for (int r = 0; r < Group; ++r) {
                da[r] = Q6_V_vzero();
                db_dot[r] = Q6_V_vzero();
                const uint32_t *rw = reinterpret_cast<const uint32_t *>(job.codes + (m0 + r) * job.k);
                wa[r] = reinterpret_cast<const uint64_t *>(rw + ba * 16);
                wb[r] = reinterpret_cast<const uint64_t *>(rw + bb * 16);
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                HVX_Vector low, high;
                kq_codes<F, Aligned>(unit, t, v, low, high);
                const HVX_VectorPair l = Q6_Wh_vunpack_Vb(low), h = Q6_Wh_vunpack_Vb(high);
                const HVX_Vector ll = Q6_V_lo_W(l), lh = Q6_V_hi_W(l);
                const HVX_Vector hl = Q6_V_lo_W(h), hh = Q6_V_hi_W(h);
#pragma unroll
                for (int r = 0; r < Group; ++r) {
                    const uint64_t xa = wa[r][v], xb = wb[r][v];
                    da[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(da[r], ll, static_cast<int>(uint32_t(xa)));
                    db_dot[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(db_dot[r], hl, static_cast<int>(uint32_t(xb)));
                    da[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(da[r], lh, static_cast<int>(uint32_t(xa >> 32)));
                    db_dot[r] = Q6_Vw_vdmpyacc_VwVhRh_sat(db_dot[r], hh, static_cast<int>(uint32_t(xb >> 32)));
                }
            }
            // Decode scale/min bytes AFTER inner v-loop (13 live regs -> ZERO stack spill!)
            const int half = t >> 1, p = t & 1;
            const HVX_Vector a = kq_vload<Aligned>(header + 128), b = kq_vload<Aligned>(header + 256);
            HVX_Vector scb, mnb;
            if (half) {
                const HVX_Vector c = kq_vload<Aligned>(header + 384);
                const HVX_Vector four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
                scb = Q6_V_vor_VV(Q6_V_vand_VV(c, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(a, 2), top));
                mnb = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(c, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(b, 2), top));
            } else {
                const HVX_Vector six = Q6_Vb_vsplat_R(63);
                scb = Q6_V_vand_VV(a, six);
                mnb = Q6_V_vand_VV(b, six);
            }
            HVX_Vector sc[4], mn[4];
            kq_bytes_to_words(scb, sc);
            kq_bytes_to_words(mnb, mn);
            const HVX_Vector sc0_sf = Q6_Vsf_equals_Vw(sc[2 * p]);
            const HVX_Vector sc1_sf = Q6_Vsf_equals_Vw(sc[2 * p + 1]);
            const HVX_Vector mn0_sf = Q6_Vsf_equals_Vw(mn[2 * p]);
            const HVX_Vector mn1_sf = Q6_Vsf_equals_Vw(mn[2 * p + 1]);
#pragma unroll
            for (int r = 0; r < Group; ++r) {
                const int64_t row_blk = (m0 + r) * k_blocks;
                const float s_a = job.scales[row_blk + ba], s_b = job.scales[row_blk + bb];
                const float sm_a = job.sums[row_blk + ba], sm_b = job.sums[row_blk + bb];
                HVX_Vector pv = *reinterpret_cast<const HVX_Vector *>(pos_buf + r * 32);
                HVX_Vector nv = *reinterpret_cast<const HVX_Vector *>(neg_buf + r * 32);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
                const HVX_Vector sca = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(sc0_sf, f32_bits(s_a)));
                const HVX_Vector scb_v = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfRsf(sc1_sf, f32_bits(s_b)));
                const HVX_Vector dp = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da[r]), sca),
                    Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db_dot[r]), scb_v)));
                const HVX_Vector dn = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vmpy_VsfRsf(mn0_sf, f32_bits(sm_a)),
                    Q6_Vqf32_vmpy_VsfRsf(mn1_sf, f32_bits(sm_b))));
                pv = Q6_Vsf_vadd_VsfVsf(pv, dp);
                nv = Q6_Vsf_vadd_VsfVsf(nv, dn);
#else
                pv = Q6_Vsf_vadd_VsfVsf(pv, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(da[r]), Q6_Vsf_vmpy_VsfVsf(sc0_sf, hvx_f32(s_a))));
                pv = Q6_Vsf_vadd_VsfVsf(pv, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(db_dot[r]), Q6_Vsf_vmpy_VsfVsf(sc1_sf, hvx_f32(s_b))));
                nv = Q6_Vsf_vadd_VsfVsf(nv, Q6_Vsf_vmpy_VsfVsf(mn0_sf, hvx_f32(sm_a)));
                nv = Q6_Vsf_vadd_VsfVsf(nv, Q6_Vsf_vmpy_VsfVsf(mn1_sf, hvx_f32(sm_b)));
#endif
                *reinterpret_cast<HVX_Vector *>(pos_buf + r * 32) = pv;
                *reinterpret_cast<HVX_Vector *>(neg_buf + r * 32) = nv;
            }
        }
        const HVX_VectorPair dm = Q6_Wsf_vcvt_Vhf(kq_vload<Aligned>(header));
#pragma unroll
        for (int r = 0; r < Group; ++r) {
            HVX_Vector acc_r = fresh_unit ? Q6_V_vzero() : *reinterpret_cast<const HVX_Vector *>(panel_acc_m0 + r * 32);
            const HVX_Vector pv = *reinterpret_cast<const HVX_Vector *>(pos_buf + r * 32);
            const HVX_Vector nv = *reinterpret_cast<const HVX_Vector *>(neg_buf + r * 32);
#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 79)
            const HVX_Vector unit_qf = Q6_Vqf32_vsub_Vqf32Vqf32(
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(dm), pv),
                Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(dm), nv));
            acc_r = Q6_Vsf_vadd_VsfVsf(acc_r, Q6_Vsf_equals_Vqf32(unit_qf));
#else
            acc_r = Q6_Vsf_vadd_VsfVsf(acc_r, Q6_Vsf_vsub_VsfVsf(
                Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(dm), pv),
                Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(dm), nv)));
#endif
            *reinterpret_cast<HVX_Vector *>(panel_acc_m0 + r * 32) = acc_r;
        }
    }
}

template <kq_encoding F, int Group>
inline void kq_chunk_rows(const kq_matmul_job &job, const unsigned char *buffer, int64_t chunk_units,
                          int64_t unit0, int64_t m0, float *panel_acc, bool fresh) {
    using fmt = kq_format<F>;
    for (int64_t i = 0; i < chunk_units; ++i)
        kq_unit_dot_rows<F, Group, true>(job, buffer + i * fmt::unit_bytes, unit0 + i, m0, panel_acc + m0 * 32,
                                         fresh && i == 0);
}

template <kq_encoding F>
inline void kq_matmul_part(void *opaque, unsigned part, unsigned parts) {
    const auto &job = *static_cast<const kq_matmul_job *>(opaque);
    using fmt = kq_format<F>;
    int64_t first = job.panels * part / parts, last = job.panels * (part + 1) / parts;
    int64_t m_begin = 0, m_end = job.rows;
    if (job.panels < int64_t(parts)) {
        first = 0;
        last = job.panels;
        m_begin = job.rows * part / parts;
        m_end = job.rows * (part + 1) / parts;
        if (m_begin >= m_end) return;
    }
    if (first >= last) return;
    const int64_t units = job.k / kq_unit_k<F>(), panel_bytes = kq_row_bytes<F>(job.k) * 32;
    const int64_t chunk_units = kq_chunk_units<F>(units);
    const unsigned chunk_bytes = unsigned(chunk_units * fmt::unit_bytes);
    const unsigned char *source = job.base + first * panel_bytes;
    const int64_t chunks = (last - first) * units / chunk_units;
    unsigned char *slots = job.vtcm + part * q8_0_slot_bytes;
    udma_ring &ring = g_udma_rings[part];
    udma_descriptor *pending[udma_in_flight] = {};
    for (int64_t u = 0; u < udma_in_flight && u < chunks; ++u)
        pending[u] = udma_push(ring, source + u * chunk_bytes, slots + u * chunk_bytes, chunk_bytes);
    alignas(128) float panel_acc[64 * 32];
    int64_t panel = first, unit = 0;
    for (int64_t u = 0; u < chunks; ++u) {
        unsigned char *buffer = slots + (u % udma_in_flight) * chunk_bytes;
        udma_wait(pending[u % udma_in_flight]);
        int64_t m0 = m_begin;
        for (; m0 + 4 <= m_end; m0 += 4)
            kq_chunk_rows<F, 4>(job, buffer, chunk_units, unit, m0, panel_acc, unit == 0);
        for (; m0 + 2 <= m_end; m0 += 2)
            kq_chunk_rows<F, 2>(job, buffer, chunk_units, unit, m0, panel_acc, unit == 0);
        for (; m0 < m_end; ++m0)
            kq_chunk_rows<F, 1>(job, buffer, chunk_units, unit, m0, panel_acc, unit == 0);
        unit += chunk_units;
        if (u + udma_in_flight < chunks)
            pending[u % udma_in_flight] =
                udma_push(ring, source + (u + udma_in_flight) * chunk_bytes, buffer, chunk_bytes);
        if (unit == units) {
            for (int64_t m = m_begin; m < m_end; ++m)
                *reinterpret_cast<HVX_UVector *>(job.out + m * job.out_stride + panel * 32) =
                    *reinterpret_cast<const HVX_Vector *>(panel_acc + m * 32);
            ++panel;
            unit = 0;
        }
    }
}

template <int64_t K, int64_t M>
inline void kq_activation_rows(const int16_t *&codes_out, const float *&scales_out, const float *&sums_out) {
    alignas(128) static int16_t codes[M * K];
    alignas(128) static float scales[M * (K / 32)];
    alignas(128) static float sums[M * (K / 32)];
    codes_out = codes;
    scales_out = scales;
    sums_out = sums;
}

template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAt, class Active>
inline bool kq_rows_m(SourceAt source_at, RowAt row_at, Active active, int64_t capacity, float *out) {
    static_assert(M >= 1 && M <= 64, "rows of one call");
    int64_t aligned_rows = 0, total_rows = 0;
    const unsigned char *base = kq_plan_tail<F, K>(row_at, active, capacity, aligned_rows, total_rows);
    unsigned char *vtcm = q8_0_vtcm();
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    if (!base || !vtcm) return false;
    const int64_t staged_bytes = total_rows * kq_row_bytes<F>(K);  // the GGUF tail rows are read from the copy too
    unsigned char *staged = oplib_stage(base, staged_bytes, [&](const unsigned char *c) { return prepare_kq<F>(c, aligned_rows, K); });
    if (!staged) return false;
    base = staged;
#else
    if (!base || !vtcm || !prepare_kq<F>(base, aligned_rows, K)) return false;
#endif
    const int16_t *codes;
    const float *scales, *sums;
    kq_activation_rows<K, M>(codes, scales, sums);
    parallel_for(M, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
            if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(source_at(m))>>, float> && (K % 64) == 0)
                quantize_int16_block32_hvx_range(source_at(m), const_cast<int16_t *>(codes) + m * K,
                                                 const_cast<float *>(scales) + m * (K / 32), 0, K,
                                                 const_cast<float *>(sums) + m * (K / 32));
            else {
                quantize_int16_block32<K>(source_at(m), const_cast<int16_t *>(codes) + m * K,
                                          const_cast<float *>(scales) + m * (K / 32));
                for (int64_t b = 0; b < K / 32; ++b) {
                    int32_t total = 0;
                    for (int i = 0; i < 32; ++i) total += codes[m * K + b * 32 + i];
                    const_cast<float *>(sums)[m * (K / 32) + b] = scales[m * (K / 32) + b] * static_cast<float>(total);
                }
            }
        }
    });
    kq_matmul_job job{base, aligned_rows / 32, K, M, capacity, codes, scales, sums, out, vtcm};
    parallel_parts(kq_matmul_part<F>, &job);
    if (total_rows > aligned_rows) {
        const int64_t row_bytes = kq_row_bytes<F>(K);
        for (int64_t m = 0; m < M; ++m) {
            const ftt::quantized::int16_block32_activation<K> act_tail(source_at(m));
            float *dst = out + m * capacity;
            for (int64_t r = aligned_rows; r < total_rows; ++r)
                dst[r] = ftt::quantized::dot<F>(act_tail.values, base + r * row_bytes, K);
        }
    }
#if defined(FTT_HEXAGON_OPLIB_STAGE_WEIGHTS)
    oplib_unstage(staged, staged_bytes);
#endif
    return true;
}

template <kq_encoding F, int64_t K, int64_t M, class SourceAt, class RowAtA, class RowAtB, class Active>
inline bool kq_rows_pair_m(SourceAt source_at, RowAtA a_at, RowAtB b_at, Active active, int64_t capacity,
                           float *out_a, float *out_b) {
    static_assert(M >= 1 && M <= 64, "rows of one call");
    int64_t rows_a, rows_b;
    const unsigned char *a = kq_plan<F, K>(a_at, active, capacity, rows_a);
    const unsigned char *b = kq_plan<F, K>(b_at, active, capacity, rows_b);
    unsigned char *vtcm = q8_0_vtcm();
    if (!a || !b || !vtcm || rows_a != rows_b || a == b) return false;
    if (!prepare_kq<F>(a, rows_a, K) || !prepare_kq<F>(b, rows_b, K)) __builtin_trap();
    const int16_t *codes;
    const float *scales, *sums;
    kq_activation_rows<K, M>(codes, scales, sums);
    parallel_for(M, [&](int64_t begin, int64_t end) {
        for (int64_t m = begin; m < end; ++m) {
            if constexpr (std::is_same_v<std::remove_cv_t<std::remove_pointer_t<decltype(source_at(m))>>, float> && (K % 64) == 0)
                quantize_int16_block32_hvx_range(source_at(m), const_cast<int16_t *>(codes) + m * K,
                                                 const_cast<float *>(scales) + m * (K / 32), 0, K,
                                                 const_cast<float *>(sums) + m * (K / 32));
            else {
                quantize_int16_block32<K>(source_at(m), const_cast<int16_t *>(codes) + m * K,
                                          const_cast<float *>(scales) + m * (K / 32));
                for (int64_t b = 0; b < K / 32; ++b) {
                    int32_t total = 0;
                    for (int i = 0; i < 32; ++i) total += codes[m * K + b * 32 + i];
                    const_cast<float *>(sums)[m * (K / 32) + b] = scales[m * (K / 32) + b] * static_cast<float>(total);
                }
            }
        }
    });
    struct pair_job {
        kq_matmul_job first, second;
    } job{{a, rows_a / 32, K, M, capacity, codes, scales, sums, out_a, vtcm},
          {b, rows_b / 32, K, M, capacity, codes, scales, sums, out_b, vtcm}};
    parallel_parts([](void *opaque, unsigned part, unsigned parts) {
        auto &pair = *static_cast<pair_job *>(opaque);
        kq_matmul_part<F>(&pair.first, part, parts);
        kq_matmul_part<F>(&pair.second, part, parts);
    }, &job);
    return true;
}

// ---- FP16 HMX weight tiles (the prefill producers) --------------------------------
// Zero-spill vlut16:nomatch Q4_K -> FP16 tile pair dequantizer (~715 pcyc/unit, bit-exact FP16!).
template <bool VrmpyLayout>
__attribute__((noinline)) inline void kq_dequant_q4k_pair_hmx(
    const HVX_UVector *__restrict src, HVX_Vector *__restrict a, HVX_Vector *__restrict h,
    HVX_Vector sa, HVX_Vector oa, HVX_Vector sh, HVX_Vector oh, HVX_Vector lut) {
    HVX_Vector n_cur = Q6_Vb_vshuff_Vb(VrmpyLayout ? Q6_Vh_vdeal_Vh(src[0]) : src[0]);
    HVX_VectorPair l_cur = Q6_Wh_vlut16_VbVhR_nomatch(n_cur, lut, 0);
    HVX_VectorPair w_cur = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(n_cur, 4), lut, 0);
    for (int v = 0; v < 7; ++v) {
        const HVX_Vector f0 = Q6_V_lo_W(l_cur);
        const HVX_Vector f1 = Q6_V_hi_W(l_cur);
        const HVX_Vector f2 = Q6_V_lo_W(w_cur);
        const HVX_Vector f3 = Q6_V_hi_W(w_cur);
        n_cur = Q6_Vb_vshuff_Vb(VrmpyLayout ? Q6_Vh_vdeal_Vh(src[v + 1]) : src[v + 1]);
        l_cur = Q6_Wh_vlut16_VbVhR_nomatch(n_cur, lut, 0);
        w_cur = Q6_Wh_vlut16_VbVhR_nomatch(Q6_Vub_vlsr_VubR(n_cur, 4), lut, 0);
        const HVX_Vector p0 = Q6_Vqf16_vmpy_VhfVhf(f0, sa);
        const HVX_Vector p1 = Q6_Vqf16_vmpy_VhfVhf(f1, sa);
        const HVX_Vector p2 = Q6_Vqf16_vmpy_VhfVhf(f2, sh);
        const HVX_Vector p3 = Q6_Vqf16_vmpy_VhfVhf(f3, sh);
        a[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p0, oa));
        a[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p1, oa));
        h[2 * v]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p2, oh));
        h[2 * v + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(p3, oh));
    }
    const HVX_Vector f0 = Q6_V_lo_W(l_cur);
    const HVX_Vector f1 = Q6_V_hi_W(l_cur);
    const HVX_Vector f2 = Q6_V_lo_W(w_cur);
    const HVX_Vector f3 = Q6_V_hi_W(w_cur);
    a[14] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, sa), oa));
    a[15] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, sa), oa));
    h[14] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, sh), oh));
    h[15] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, sh), oh));
}

// Zero-spill Q6_K half-pair (4 nibbles, 2 qh vectors -> 8+8 FP16 vectors) with halved qh loads & native qf16.
// always_inline avoids Hexagon ABI HVX-param stack spills (was 24 vmem(r29) spills/unit!); caller keeps t-loop rolled.
template <bool I8Layout = false, bool Aligned = false>
__attribute__((always_inline)) inline void kq_dequant_q6k_half_hmx(
    const unsigned char *__restrict ql_b, const unsigned char *__restrict qh_b,
    HVX_Vector *__restrict a, HVX_Vector *__restrict h, HVX_Vector sa, HVX_Vector sb) {
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15);
    const HVX_Vector m48 = Q6_Vb_vsplat_R(48);
    const HVX_Vector c32 = Q6_Vb_vsplat_R(32);
    auto ld = [](const unsigned char *p, int idx) __attribute__((always_inline)) -> HVX_Vector {
        if constexpr (Aligned) return reinterpret_cast<const HVX_Vector *>(p)[idx];
        else return reinterpret_cast<const HVX_UVector *>(p)[idx];
    };
    #pragma clang loop unroll(disable)
    for (int k = 0; k < 2; ++k) {
        const HVX_Vector x = I8Layout ? Q6_Vh_vdeal_Vh(ld(qh_b, k)) : ld(qh_b, k);
        const HVX_Vector n0 = I8Layout ? Q6_Vh_vdeal_Vh(ld(ql_b, 2 * k)) : ld(ql_b, 2 * k);
        const HVX_Vector lo0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(n0, m15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 4), m48)), c32);
        const HVX_Vector hi0 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n0, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 2), m48)), c32);
        const HVX_VectorPair l0 = Q6_Wh_vunpack_Vb(lo0), w0 = Q6_Wh_vunpack_Vb(hi0);
        const HVX_Vector p00 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l0)), sa);
        const HVX_Vector p01 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l0)), sa);
        const HVX_Vector p02 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w0)), sb);
        const HVX_Vector p03 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w0)), sb);
        const HVX_Vector n1 = I8Layout ? Q6_Vh_vdeal_Vh(ld(ql_b, 2 * k + 1)) : ld(ql_b, 2 * k + 1);
        const HVX_Vector lo1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_V_vand_VV(n1, m15), Q6_V_vand_VV(x, m48)), c32);
        const HVX_Vector hi1 = Q6_Vb_vsub_VbVb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n1, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(x, 2), m48)), c32);
        a[4 * k + 0] = Q6_Vhf_equals_Vqf16(p00);
        a[4 * k + 1] = Q6_Vhf_equals_Vqf16(p01);
        h[4 * k + 0] = Q6_Vhf_equals_Vqf16(p02);
        h[4 * k + 1] = Q6_Vhf_equals_Vqf16(p03);
        const HVX_VectorPair l1 = Q6_Wh_vunpack_Vb(lo1), w1 = Q6_Wh_vunpack_Vb(hi1);
        const HVX_Vector p10 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l1)), sa);
        const HVX_Vector p11 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l1)), sa);
        const HVX_Vector p12 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w1)), sb);
        const HVX_Vector p13 = Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w1)), sb);
        a[4 * k + 2] = Q6_Vhf_equals_Vqf16(p10);
        a[4 * k + 3] = Q6_Vhf_equals_Vqf16(p11);
        h[4 * k + 2] = Q6_Vhf_equals_Vqf16(p12);
        h[4 * k + 3] = Q6_Vhf_equals_Vqf16(p13);
    }
}

// Zero-spill software-pipelined Q5_K half-pair (4 nibbles, 1 qh vector -> 8+8 FP16 vectors).
__attribute__((noinline)) inline void kq_dequant_q5k_half_hmx(
    const HVX_UVector *__restrict ql, HVX_Vector x,
    HVX_Vector *__restrict a, HVX_Vector *__restrict h,
    HVX_Vector sa, HVX_Vector oa, HVX_Vector sh, HVX_Vector oh) {
    const HVX_Vector m15 = Q6_Vb_vsplat_R(15);
    const HVX_Vector bit = Q6_Vb_vsplat_R(16);
    const HVX_Vector n0 = ql[0];
    HVX_VectorPair l_cur = Q6_Wh_vunpack_Vb(Q6_V_vor_VV(Q6_V_vand_VV(n0, m15), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 4), bit)));
    HVX_VectorPair w_cur = Q6_Wh_vunpack_Vb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n0, 4), Q6_V_vand_VV(Q6_Vh_vasl_VhR(x, 3), bit)));
    auto step = [&](int u, HVX_Vector n_next, HVX_Vector lo_b, HVX_Vector hi_b) __attribute__((always_inline)) {
        const HVX_Vector f0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l_cur));
        const HVX_Vector f1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l_cur));
        const HVX_Vector f2 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w_cur));
        const HVX_Vector f3 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w_cur));
        l_cur = Q6_Wh_vunpack_Vb(Q6_V_vor_VV(Q6_V_vand_VV(n_next, m15), Q6_V_vand_VV(lo_b, bit)));
        w_cur = Q6_Wh_vunpack_Vb(Q6_V_vor_VV(Q6_Vub_vlsr_VubR(n_next, 4), Q6_V_vand_VV(hi_b, bit)));
        a[2 * u]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, sa), oa));
        a[2 * u + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, sa), oa));
        h[2 * u]     = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, sh), oh));
        h[2 * u + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, sh), oh));
    };
    step(0, ql[1], Q6_Vh_vasl_VhR(x, 2), Q6_Vh_vasl_VhR(x, 1));
    step(1, ql[2], x,                     Q6_Vub_vlsr_VubR(x, 1));
    step(2, ql[3], Q6_Vub_vlsr_VubR(x, 2), Q6_Vub_vlsr_VubR(x, 3));
    const HVX_Vector f0 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(l_cur));
    const HVX_Vector f1 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(l_cur));
    const HVX_Vector f2 = Q6_Vhf_vcvt_Vh(Q6_V_lo_W(w_cur));
    const HVX_Vector f3 = Q6_Vhf_vcvt_Vh(Q6_V_hi_W(w_cur));
    a[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f0, sa), oa));
    a[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f1, sa), oa));
    h[6] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f2, sh), oh));
    h[7] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vsub_Vqf16Vhf(Q6_Vqf16_vmpy_VhfVhf(f3, sh), oh));
}

template <bool I8Layout, bool Aligned>
__attribute__((noinline)) inline void kq_dequant_q6k_units_impl(
    const unsigned char *__restrict units, int64_t count, HVX_Vector *__restrict dst, unsigned bank_stagger) {
    using fmt = kq_format<kq_encoding::q6_k>;
    for (int64_t u = 0; u < count; ++u) {
        const int64_t su = count > 0 ? int64_t((unsigned(u) + bank_stagger) % unsigned(count)) : u;
        const unsigned char *__restrict q6_unit = units + su * fmt::unit_bytes;
        HVX_Vector *const __restrict q6_tiles = dst + su * fmt::unit_tiles * 16;
        const HVX_Vector dv = Aligned ? *reinterpret_cast<const HVX_Vector *>(q6_unit + 13312) : kq_load(q6_unit + 13312);
        #pragma clang loop unroll(disable)
        for (int b = 0; b < 2; ++b) {
            const unsigned char *__restrict block = q6_unit + b * 6656;
            const HVX_Vector d = b ? Q6_Vh_vshuffo_VhVh(dv, dv) : Q6_Vh_vshuffe_VhVh(dv, dv);
            #pragma clang loop unroll(disable)
            for (int ti = 0; ti < 4; ++ti) {
                const int t = (ti + int(bank_stagger)) & 3;
                HVX_Vector s[4];
                const HVX_Vector sb = Aligned
                    ? *reinterpret_cast<const HVX_Vector *>(block + 6144 + t * 128)
                    : kq_load(block + 6144 + t * 128);
                kq_bytes_to_hf_dup<true>(sb, s);
                for (int j = 0; j < 4; ++j) s[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s[j], d));
                HVX_Vector *a = q6_tiles + (b * 8 + 2 * t) * 16, *h = a + 16;
                const unsigned char *ql = block + t * 1024;
                const unsigned char *qh = block + 4096 + t * 512;
                kq_dequant_q6k_half_hmx<I8Layout, Aligned>(ql + 0, qh + 0, a + 0, h + 0, s[0], s[2]);
                kq_dequant_q6k_half_hmx<I8Layout, Aligned>(ql + 512, qh + 256, a + 8, h + 8, s[1], s[3]);
            }
        }
    }
}

// `count` units at `units` -> count * unit_tiles FP16 weight tiles (K order) at `target`.
template <kq_encoding F, bool I8Layout = false>
__attribute__((noinline)) inline void kq_dequantize_units(const unsigned char *__restrict units, int64_t count, unsigned char *__restrict target, unsigned bank_stagger = 0) {
    using fmt = kq_format<F>;
    auto *__restrict dst = reinterpret_cast<HVX_Vector *>(target);
    if constexpr (F == kq_encoding::q6_k) {
        if ((reinterpret_cast<uintptr_t>(units) & 127u) == 0u) {
            kq_dequant_q6k_units_impl<I8Layout, true>(units, count, dst, bank_stagger);
        } else {
            kq_dequant_q6k_units_impl<I8Layout, false>(units, count, dst, bank_stagger);
        }
        return;
    }
    if constexpr (F == kq_encoding::q4_k) {
        alignas(128) static constexpr uint16_t k_q4_fp16_lut[64] = {
            0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
            0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
            0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
            0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
            0x0000,0x0000, 0x3c00,0x3c00, 0x4000,0x4000, 0x4200,0x4200,
            0x4400,0x4400, 0x4500,0x4500, 0x4600,0x4600, 0x4700,0x4700,
            0x4800,0x4800, 0x4880,0x4880, 0x4900,0x4900, 0x4980,0x4980,
            0x4a00,0x4a00, 0x4a80,0x4a80, 0x4b00,0x4b00, 0x4b80,0x4b80,
        };
        const HVX_Vector lut = *reinterpret_cast<const HVX_Vector *>(k_q4_fp16_lut);
#if defined(FTT_HEXAGON_Q4K_VRMPY)
        constexpr bool vrmpy_layout = true;
#else
        constexpr bool vrmpy_layout = false;
#endif
        for (int64_t u = 0; u < count; ++u) {
            const unsigned char *__restrict unit = units + u * fmt::unit_bytes;
            HVX_Vector *__restrict tiles = dst + u * fmt::unit_tiles * 16;
            const HVX_UVector *__restrict hdr = reinterpret_cast<const HVX_UVector *>(unit + fmt::header);
            {
                const HVX_Vector six = Q6_Vb_vsplat_R(63);
                const HVX_Vector h0 = hdr[0], ha = hdr[1], hb = hdr[2];
                const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
                HVX_Vector s0[4], o0[4];
                kq_bytes_to_hf_dup<false>(Q6_V_vand_VV(ha, six), s0);
                kq_bytes_to_hf_dup<false>(Q6_V_vand_VV(hb, six), o0);
                for (int g = 0; g < 4; ++g) {
                    s0[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s0[g], d));
                    o0[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(o0[g], dmin));
                }
                kq_dequant_q4k_pair_hmx<vrmpy_layout>(reinterpret_cast<const HVX_UVector *>(unit + 0 * 1024), tiles + 0 * 16, tiles + 1 * 16, s0[0], o0[0], s0[1], o0[1], lut);
                kq_dequant_q4k_pair_hmx<vrmpy_layout>(reinterpret_cast<const HVX_UVector *>(unit + 1 * 1024), tiles + 2 * 16, tiles + 3 * 16, s0[2], o0[2], s0[3], o0[3], lut);
            }
            {
                const HVX_Vector four = Q6_Vb_vsplat_R(15), top = Q6_Vb_vsplat_R(48);
                const HVX_Vector h0 = hdr[0], ha = hdr[1], hb = hdr[2], hc = hdr[3];
                const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
                const HVX_Vector sc_hi = Q6_V_vor_VV(Q6_V_vand_VV(hc, four), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(ha, 2), top));
                const HVX_Vector m_hi  = Q6_V_vor_VV(Q6_Vub_vlsr_VubR(hc, 4), Q6_V_vand_VV(Q6_Vub_vlsr_VubR(hb, 2), top));
                HVX_Vector s1[4], o1[4];
                kq_bytes_to_hf_dup<false>(sc_hi, s1);
                kq_bytes_to_hf_dup<false>(m_hi, o1);
                for (int g = 0; g < 4; ++g) {
                    s1[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s1[g], d));
                    o1[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(o1[g], dmin));
                }
                kq_dequant_q4k_pair_hmx<vrmpy_layout>(reinterpret_cast<const HVX_UVector *>(unit + 2 * 1024), tiles + 4 * 16, tiles + 5 * 16, s1[0], o1[0], s1[1], o1[1], lut);
                kq_dequant_q4k_pair_hmx<vrmpy_layout>(reinterpret_cast<const HVX_UVector *>(unit + 3 * 1024), tiles + 6 * 16, tiles + 7 * 16, s1[2], o1[2], s1[3], o1[3], lut);
            }
        }
        return;
    }
    for (int64_t u = 0; u < count; ++u) {
        const unsigned char *unit = units + u * fmt::unit_bytes;
        HVX_Vector *const tiles = dst + u * fmt::unit_tiles * 16;
        if constexpr (F == kq_encoding::q8_0) {
            for (int pair = 0; pair < 4; ++pair) {
                const auto *vectors = reinterpret_cast<const HVX_UVector *>(unit + pair * q8_0_pair_bytes);
                const HVX_Vector scales = vectors[16];
                const HVX_Vector s0 = Q6_Vh_vshuffe_VhVh(scales, scales);
                const HVX_Vector s1 = Q6_Vh_vshuffo_VhVh(scales, scales);
                for (int j = 0; j < 2; ++j) {
                    const HVX_UVector *src = vectors + j * 8;
                    HVX_Vector *out = tiles + (2 * pair + j) * 16;
                    const HVX_Vector sc = j ? s1 : s0;
                    for (int i = 0; i < 8; ++i) {
                        const HVX_VectorPair h = Q6_Wh_vunpack_Vb(src[i]);
                        out[2 * i + 0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_lo_W(h)), sc));
                        out[2 * i + 1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(Q6_Vhf_vcvt_Vh(Q6_V_hi_W(h)), sc));
                    }
                }
            }
        } else if constexpr (F == kq_encoding::q6_k) {
            // Stagger unit order by worker id + use aligned 128B VTCM loads + rolled t-loop -> 0 spills & 0 VTCM bank conflicts!
            const int64_t su = count > 0 ? int64_t((unsigned(u) + bank_stagger) % unsigned(count)) : u;
            const unsigned char *__restrict q6_unit = units + su * fmt::unit_bytes;
            HVX_Vector *const __restrict q6_tiles = dst + su * fmt::unit_tiles * 16;
            const bool is_aligned = (reinterpret_cast<uintptr_t>(q6_unit) & 127u) == 0u;
            const HVX_Vector dv = is_aligned ? *reinterpret_cast<const HVX_Vector *>(q6_unit + 13312) : kq_load(q6_unit + 13312);
            #pragma clang loop unroll(disable)
            for (int b = 0; b < 2; ++b) {
                const unsigned char *__restrict block = q6_unit + b * 6656;
                const HVX_Vector d = b ? Q6_Vh_vshuffo_VhVh(dv, dv) : Q6_Vh_vshuffe_VhVh(dv, dv);
                #pragma clang loop unroll(disable)
                for (int ti = 0; ti < 4; ++ti) {
                    const int t = (ti + int(bank_stagger)) & 3;
                    HVX_Vector s[4];
                    const HVX_Vector sb = is_aligned
                        ? *reinterpret_cast<const HVX_Vector *>(block + 6144 + t * 128)
                        : kq_load(block + 6144 + t * 128);
                    kq_bytes_to_hf_dup<true>(sb, s);
                    for (int j = 0; j < 4; ++j) s[j] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s[j], d));
                    HVX_Vector *a = q6_tiles + (b * 8 + 2 * t) * 16, *h = a + 16;
                    const unsigned char *ql = block + t * 1024;
                    const unsigned char *qh = block + 4096 + t * 512;
                    if (is_aligned) {
                        kq_dequant_q6k_half_hmx<I8Layout, true>(ql + 0, qh + 0, a + 0, h + 0, s[0], s[2]);
                        kq_dequant_q6k_half_hmx<I8Layout, true>(ql + 512, qh + 256, a + 8, h + 8, s[1], s[3]);
                    } else {
                        kq_dequant_q6k_half_hmx<I8Layout, false>(ql + 0, qh + 0, a + 0, h + 0, s[0], s[2]);
                        kq_dequant_q6k_half_hmx<I8Layout, false>(ql + 512, qh + 256, a + 8, h + 8, s[1], s[3]);
                    }
                }
            }
        } else {
            const unsigned char *header = unit + fmt::header;
            const HVX_Vector h0 = kq_load(header);
            const HVX_Vector d = Q6_Vh_vshuffe_VhVh(h0, h0), dmin = Q6_Vh_vshuffo_VhVh(h0, h0);
            const kq_scale_bytes sb = kq_scales(header);
            for (int half = 0; half < 2; ++half) {
                HVX_Vector s[4], o[4];
                kq_bytes_to_hf_dup<false>(half == 0 ? sb.sc_lo : sb.sc_hi, s);
                kq_bytes_to_hf_dup<false>(half == 0 ? sb.m_lo : sb.m_hi, o);
                for (int g = 0; g < 4; ++g) {
                    s[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(s[g], d));
                    o[g] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(o[g], dmin));
                }
                for (int lt = 0; lt < 2; ++lt) {
                    const int t = half * 2 + lt;
                    HVX_Vector *a = tiles + (2 * t) * 16, *h = a + 16;
                    const HVX_Vector sa = s[2 * lt], oa = o[2 * lt];
                    const HVX_Vector sh = s[2 * lt + 1], oh = o[2 * lt + 1];
                    const auto *ql = reinterpret_cast<const HVX_UVector *>(unit + t * 1024);
                    const auto *qh = reinterpret_cast<const HVX_UVector *>(unit + 4096 + t * 256);
                    kq_dequant_q5k_half_hmx(ql + 0, qh[0], a + 0, h + 0, sa, oa, sh, oh);
                    kq_dequant_q5k_half_hmx(ql + 4, qh[1], a + 8, h + 8, sa, oa, sh, oh);
                }
            }
        }
    }
}

// Per-format dequantizer of hmx_call (units -> FP16 tiles).
template <kq_encoding F> inline void kq_dequantize_entry(const unsigned char *units, int64_t count, unsigned char *target) {
    kq_dequantize_units<F>(units, count, target);
}

// Vectorized HVX GGUF-layout row dequantizer for K-quant embeddings (Q4_K / Q5_K / Q6_K):
// decodes 256 elements per superblock in HVX, bit-matching ftt::quantized::decode<F>.
template <kq_encoding F>
inline void kq_gguf_row(const unsigned char *row, int64_t hidden, float *out) {
    constexpr int64_t blk_bytes = kq_format<F>::block_bytes;
    const int64_t n_blocks = hidden / 256;
    const HVX_Vector v15 = Q6_V_vsplat_R(15);
    const HVX_Vector v3 = Q6_V_vsplat_R(3);
    const HVX_Vector v1 = Q6_V_vsplat_R(1);
    const HVX_Vector v32 = Q6_V_vsplat_R(32);
    const HVX_VectorPred q_lo16 = Q6_Q_vsetq_R(64);
    (void)v3; (void)v1; (void)v32; (void)q_lo16;
    for (int64_t b = 0; b < n_blocks; ++b) {
        const unsigned char *blk = row + b * blk_bytes;
        float *dst = out + b * 256;
        if constexpr (F == kq_encoding::q6_k) {
            HVX_Vector ql_w[4], qh_w[4];
            kq_bytes_to_words(kq_load(blk), ql_w);
            alignas(128) unsigned char qhb[128];
            memcpy(qhb, blk + 128, 64);
            kq_bytes_to_words(*reinterpret_cast<const HVX_Vector *>(qhb), qh_w);
            const signed char *sc = reinterpret_cast<const signed char *>(blk + 192);
            const float d = ::ftt::quantized::load_f16(blk + 208);
            for (int half = 0; half < 2; ++half) {
                const HVX_Vector qh_v = qh_w[half];
                const signed char *sc_h = sc + half * 8;
                for (int g = 0; g < 4; ++g) {
                    const HVX_Vector ql_v = ql_w[half * 2 + (g & 1)];
                    const HVX_Vector low = (g < 2) ? Q6_V_vand_VV(ql_v, v15) : Q6_Vuw_vlsr_VuwR(ql_v, 4);
                    const HVX_Vector high = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(qh_v, 2 * g), v3);
                    const HVX_Vector code = Q6_Vw_vsub_VwVw(Q6_V_vor_VV(low, Q6_Vw_vasl_VwR(high, 4)), v32);
                    const HVX_Vector sv = Q6_V_vmux_QVV(
                        q_lo16, hvx_f32(d * float(sc_h[2 * g])), hvx_f32(d * float(sc_h[2 * g + 1])));
                    *reinterpret_cast<HVX_UVector *>(dst + (half * 4 + g) * 32) =
                        Q6_Vsf_vmpy_VsfVsf(sv, Q6_Vsf_equals_Vw(code));
                }
            }
        } else {
            const float d = ::ftt::quantized::load_f16(blk);
            const float dmin = ::ftt::quantized::load_f16(blk + 2);
            const unsigned char *scales = blk + 4;
            HVX_Vector qs_w[4], qh_w[4];
            constexpr int nibbles_off = (F == kq_encoding::q5_k) ? 48 : 16;
            kq_bytes_to_words(kq_load(blk + nibbles_off), qs_w);
            if constexpr (F == kq_encoding::q5_k) {
                alignas(128) unsigned char qhb[128];
                memcpy(qhb, blk + 16, 32);
                kq_bytes_to_words(*reinterpret_cast<const HVX_Vector *>(qhb), qh_w);
            }
            for (int t = 0; t < 4; ++t) {
                for (int hi = 0; hi < 2; ++hi) {
                    const int g = 2 * t + hi;
                    const unsigned int a = scales[g % 4];
                    const unsigned int bv = scales[4 + g % 4];
                    const unsigned int c = scales[8 + g % 4];
                    const unsigned int sc_u = g < 4 ? (a & 63u) : ((c & 15u) | ((a >> 2) & 48u));
                    const unsigned int mn_u = g < 4 ? (bv & 63u) : ((c >> 4) | ((bv >> 2) & 48u));
                    HVX_Vector code = hi ? Q6_Vuw_vlsr_VuwR(qs_w[t], 4) : Q6_V_vand_VV(qs_w[t], v15);
                    if constexpr (F == kq_encoding::q5_k) {
                        const HVX_Vector hb = Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(qh_w[0], g), v1);
                        code = Q6_V_vor_VV(code, Q6_Vw_vasl_VwR(hb, 4));
                    }
                    const HVX_Vector sv = hvx_f32(d * float(sc_u));
                    const HVX_Vector mv = hvx_f32(dmin * float(mn_u));
                    *reinterpret_cast<HVX_UVector *>(dst + g * 32) =
                        Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(sv, Q6_Vsf_equals_Vw(code)), mv);
                }
            }
        }
    }
}

// embedding-panels/v1 (launch flag bit 2): the host's word that an embedding's matrix is the LM head of another
// session on this DSP (a tied token_embd that one host buffer holds for both), which keeps it in its HVX panel
// layout. A session's layout table only knows its own conversions, so the embedding then reads the panels and
// neither pins nor converts the matrix.
constexpr int FTT_EMBEDDING_PANELS_FLAG = (1 << 2);
inline bool embedding_panels_shared() { return (ftt_hexagon_launch_flags & FTT_EMBEDDING_PANELS_FLAG) != 0; }

// One row of a panel-layout K-quant matrix (kq_repack_unit's inverse), decoded as decode<F> decodes it. Q6_K: units
// of 512 columns (two blocks per row) of 13440 bytes per panel of 32 rows; per block b at b * 6656:
// [4 x 1024 B nibbles][4 x 512 B high pairs][512 B int8 scales], the unit's FP16 d per (row, block) at 13312.
template <kq_encoding F> inline bool kq_panel_row(const unsigned char *base, int64_t k, int64_t row, float *out) {
    if constexpr (F != kq_encoding::q6_k) {
        (void)base; (void)k; (void)row; (void)out;
        return false;
    } else {
        using fmt = kq_format<F>;
        const unsigned char *panel = base + (row / 32) * kq_row_bytes<F>(k) * 32;
        const int c = static_cast<int>(row % 32);
        for (int64_t u = 0; u < k / kq_unit_k<F>(); ++u) {
            const unsigned char *unit = panel + u * fmt::unit_bytes;
            for (int b = 0; b < 2; ++b) {
                const unsigned char *blk = unit + b * 6656;
                _Float16 h;
                memcpy(&h, unit + 13312 + (2 * c + b) * 2, 2);
                const float d = static_cast<float>(h);
                // d times each 16-column group's int8 scale (the product decode<F> forms per value)
                float ds[16];
                for (int g = 0; g < 16; ++g)
                    ds[g] = d * static_cast<float>(static_cast<signed char>(blk[6144 + g * 32 + c]));
                float *dst = out + (2 * u + b) * 256;
                for (int t = 0; t < 4; ++t) {
                    for (int v = 0; v < 8; ++v) {
                        // columns j = 4v..4v+3 of this 64-column quarter: lanes 2c, 2c+1, 64+2c, 64+2c+1
                        const unsigned char *nb = blk + t * 1024 + v * 128 + 2 * c;
                        const unsigned char *hb = blk + 4096 + t * 512 + (v / 2) * 128 + 2 * c;
                        const int shift = 4 * (v % 2);
                        static constexpr int lane[4] = {0, 1, 64, 65};
                        for (int q = 0; q < 4; ++q) {
                            const unsigned nib = nb[lane[q]];
                            const unsigned hi = (hb[lane[q]] >> shift) & 15;
                            const int col_a = 64 * t + 4 * v + q, col_h = col_a + 32;
                            dst[col_a] = ds[col_a / 16] * static_cast<float>(static_cast<int>((nib & 15) | ((hi & 3) << 4)) - 32);
                            dst[col_h] = ds[col_h / 16] * static_cast<float>(static_cast<int>((nib >> 4) | ((hi >> 2) << 4)) - 32);
                        }
                    }
                }
            }
        }
        return true;
    }
}

} // namespace hexagon
} // namespace ftt
