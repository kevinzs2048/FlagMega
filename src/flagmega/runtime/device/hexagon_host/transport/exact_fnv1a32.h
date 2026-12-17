// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
/* Exact FNV-1a32 byte stream, including every byte of zero regions.
 * For eight zero bytes the recurrence is h <- h * prime^8 mod 2^32.
 * A bounded memcpy verifies the actual bytes before using that identity.
 * Nonzero words and tails retain the original sequential recurrence.
 */
#ifndef QWEN_EXACT_FNV1A32_H
#define QWEN_EXACT_FNV1A32_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static inline uint32_t qwen_scalar_fnv1a32(const unsigned char *bytes,
                                           size_t size, uint32_t hash) {
  for (size_t i = 0; i < size; ++i)
    hash = (hash ^ bytes[i]) * UINT32_C(16777619);
  return hash;
}

static inline uint32_t qwen_exact_fnv1a32(const unsigned char *bytes,
                                         size_t size, uint32_t hash) {
#if defined(HEXAGON_BUFFER_EXACT_ZERO_FNV) || defined(HEXAGON_BUFFER_ADAPTIVE_ZERO_FNV)
  /* Consume the at most seven unaligned prefix bytes with the original
   * recurrence. The remaining word loop is then unconditionally aligned;
   * an alignment branch inside memcpy can be merged away by Hexagon LLVM.
   */
  while (size >= 8 && ((uintptr_t)bytes & 7u) != 0) {
    hash = (hash ^ *bytes++) * UINT32_C(16777619);
    --size;
  }
#if defined(HEXAGON_BUFFER_ADAPTIVE_ZERO_FNV)
  if (size >= 4096) {
    /* This bounded 4 KiB sample selects implementation only. Both paths
     * subsequently checksum EVERY remaining input byte, exactly in order.
     * Neither correctness nor state validation depends on sampled density.
     * Uniform regions avoid depending on a model-specific buffer layout.
     */
    size_t step_words = (size / 8 - 32) / 15;
    unsigned zero_words = 0;
    for (unsigned region = 0; region < 16; ++region) {
      const unsigned char *sample = bytes + region * step_words * 8;
      for (unsigned j = 0; j < 32; ++j) {
        uint64_t word;
        memcpy(&word, __builtin_assume_aligned(sample + j * 8, 8), 8);
        zero_words += word == 0;
      }
    }
    if (zero_words < 128)
      return qwen_scalar_fnv1a32(bytes, size, hash);
  }
#endif
  while (size >= 8) {
    uint64_t word;
    /* memcpy retains the C aliasing and effective-type guarantees. */
    const void *aligned = __builtin_assume_aligned(bytes, 8);
    memcpy(&word, aligned, sizeof(word));
    if (!word) {
      hash *= UINT32_C(1566662433); /* 16777619^8 modulo 2^32 */
    } else {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
      for (unsigned j = 0; j < 8; ++j) {
        hash = (hash ^ (uint32_t)(word & UINT64_C(255))) * UINT32_C(16777619);
        word >>= 8;
      }
#else
      for (unsigned j = 0; j < 8; ++j)
        hash = (hash ^ bytes[j]) * UINT32_C(16777619);
#endif
    }
    bytes += 8;
    size -= 8;
  }
#endif
  return qwen_scalar_fnv1a32(bytes, size, hash);
}
#endif
