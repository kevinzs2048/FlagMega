// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#include "HAP_mem.h"
#include "qurt_memory.h"
#include "qurt_thread.h"

#define FMH_INLINE_SYNC_MAGIC 0x594E4331u /* "1CNS" */
#define FMH_BATCH_RESET_MAGIC 0x52535431u /* "1TSR" */

#define hexagon_buffer_runner_load fmh_orig_hexagon_buffer_runner_load
#define hexagon_buffer_runner_invoke_buffers fmh_orig_hexagon_buffer_runner_invoke_buffers
#include "hexagon_buffer_runner_dsp.c"
#undef hexagon_buffer_runner_load
#undef hexagon_buffer_runner_invoke_buffers

// memcpy with the source fetched into L2 two blocks ahead: without it every line is a cache miss of its own.
static void fmh_copy(unsigned char *dst, const unsigned char *src, size_t len) {
  enum { BLOCK = 16 * 1024 };
  for (size_t at = 0; at < len; at += BLOCK) {
    const size_t ahead = at == 0 ? 0 : at + BLOCK, stop = at + 2 * BLOCK;
    for (size_t f = ahead; f < stop && f < len; f += BLOCK) {
      const size_t n = len - f < BLOCK ? len - f : BLOCK;
      const uint64_t box = ((uint64_t)128 << 32) | (128u << 16) | (uint64_t)((n + 127) / 128);  // stride, width, height
      __asm__ __volatile__("l2fetch(%0,%1)" : : "r"(src + f), "r"(box));
    }
    memcpy(dst + at, src + at, len - at < BLOCK ? len - at : BLOCK);
  }
}

int hexagon_buffer_runner_load(remote_handle64 handle, const char *library,
                               unsigned stack_bytes, int *loader_result) {
  int tid = qurt_thread_get_id();
  int orig_prio = qurt_thread_get_priority(tid);
  int high_prio = orig_prio > 11 ? orig_prio - 10 : 1;
  (void)qurt_thread_set_priority(tid, (unsigned short)high_prio);
  int rc = fmh_orig_hexagon_buffer_runner_load(handle, library, stack_bytes, loader_result);
  (void)qurt_thread_set_priority(tid, (unsigned short)orig_prio);
  return rc;
}

static int fmh_inline_sync_copy(int fd, const unsigned char *in_data, unsigned char *out_data, uint32_t len) {
  if (fd < 0 || len == 0) return AEE_SUCCESS;
  void *base = NULL;
  uint64 phys = 0;
  int rc = HAP_mmap_get(fd, &base, &phys);
  if (rc != 0 || !base) return rc ? rc : AEE_EFAILED;
  unsigned char *p = (unsigned char *)base;
  if (in_data) {
    memcpy(p, in_data, (size_t)len);
    qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)len, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
  }
  if (out_data) {
    qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)len, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    memcpy(out_data, p, (size_t)len);
  }
  HAP_mmap_put(fd);
  return AEE_SUCCESS;
}

static int fmh_batch_reset_one(int fd, uint32_t total_len, const unsigned char *init_data, uint32_t init_len) {
  if (fd < 0 || total_len == 0) return AEE_SUCCESS;
  void *base = NULL;
  uint64 phys = 0;
  int rc = HAP_mmap_get(fd, &base, &phys);
  if (rc != 0 || !base) return rc ? rc : AEE_EFAILED;
  unsigned char *p = (unsigned char *)base;
  if (init_data && init_len > 0) {
    const uint32_t cpy = init_len <= total_len ? init_len : total_len;
    memcpy(p, init_data, (size_t)cpy);
    if (cpy < total_len) memset(p + cpy, 0, (size_t)(total_len - cpy));
  } else {
    memset(p, 0, (size_t)total_len);
  }
  qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)total_len, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
  HAP_mmap_put(fd);
  return AEE_SUCCESS;
}

int hexagon_buffer_runner_invoke_buffers(remote_handle64 handle,
    const unsigned char *input, int input_len, unsigned char *output, int output_len,
    unsigned long long *kernel_us, int *entry_result, unsigned int *input_fnv1a32,
    unsigned int *rpc_input_fnv1a32, unsigned long long *rpc_checksum_us,
    unsigned long long *worker_checksum_us, unsigned long long *entry_total_us) {
  if (input && input_len >= 8) {
    uint32_t magic = 0;
    memcpy(&magic, input, 4);
    if (magic == FMH_BATCH_RESET_MAGIC) {
      /* Batch reset: u32 magic, u32 count, then per entry: i32 fd, u32 total_len, u32 init_len, u8[init_len] */
      uint32_t count = 0;
      memcpy(&count, input + 4, 4);
      uint32_t pos = 8u;
      for (uint32_t i = 0; i < count; ++i) {
        if (pos + 12u > (uint32_t)input_len) return AEE_EBADPARM;
        int32_t fd = -1;
        uint32_t total_len = 0, init_len = 0;
        memcpy(&fd, input + pos, 4);
        memcpy(&total_len, input + pos + 4, 4);
        memcpy(&init_len, input + pos + 8, 4);
        pos += 12u;
        if (pos + init_len > (uint32_t)input_len) return AEE_EBADPARM;
        int src = fmh_batch_reset_one(fd, total_len, init_len ? (input + pos) : NULL, init_len);
        if (src != AEE_SUCCESS) return src;
        pos += init_len;
      }
      if (output && output_len >= 4) memset(output, 0, (size_t)(output_len < 16 ? output_len : 16));
      if (kernel_us) *kernel_us = 0;
      if (entry_result) *entry_result = 0;
      if (input_fnv1a32) *input_fnv1a32 = 0;
      if (rpc_input_fnv1a32) *rpc_input_fnv1a32 = 0;
      if (rpc_checksum_us) *rpc_checksum_us = 0;
      if (worker_checksum_us) *worker_checksum_us = 0;
      if (entry_total_us) *entry_total_us = 0;
      return AEE_SUCCESS;
    }
    if (magic == FMH_INLINE_SYNC_MAGIC && input_len >= 20) {
      uint32_t inner_in_len = 0, inner_out_len = 0, n_in = 0, n_out = 0;
      memcpy(&inner_in_len, input + 4, 4);
      memcpy(&inner_out_len, input + 8, 4);
      memcpy(&n_in, input + 12, 4);
      memcpy(&n_out, input + 16, 4);
      if (20u + inner_in_len > (uint32_t)input_len || inner_out_len > (uint32_t)output_len) {
        return AEE_EBADPARM;
      }
      uint32_t in_pos = 20u + inner_in_len;
      for (uint32_t i = 0; i < n_in; ++i) {
        if (in_pos + 8u > (uint32_t)input_len) return AEE_EBADPARM;
        int32_t fd = -1;
        uint32_t len = 0;
        memcpy(&fd, input + in_pos, 4);
        memcpy(&len, input + in_pos + 4, 4);
        in_pos += 8u;
        if (in_pos + len > (uint32_t)input_len) return AEE_EBADPARM;
        int src = fmh_inline_sync_copy(fd, input + in_pos, NULL, len);
        if (src != AEE_SUCCESS) return src;
        in_pos += len;
      }
      const uint32_t out_desc_pos = in_pos;
      if (out_desc_pos + 8u * n_out > (uint32_t)input_len) return AEE_EBADPARM;

      int rc = fmh_orig_hexagon_buffer_runner_invoke_buffers(
          handle, input + 20, (int)inner_in_len, output, (int)inner_out_len,
          kernel_us, entry_result, input_fnv1a32, rpc_input_fnv1a32,
          rpc_checksum_us, worker_checksum_us, entry_total_us);
      if (rc != AEE_SUCCESS) return rc;

      uint32_t out_pos = inner_out_len;
      uint32_t desc_pos = out_desc_pos;
      for (uint32_t i = 0; i < n_out; ++i) {
        int32_t fd = -1;
        uint32_t len = 0;
        memcpy(&fd, input + desc_pos, 4);
        memcpy(&len, input + desc_pos + 4, 4);
        desc_pos += 8u;
        if (out_pos + len > (uint32_t)output_len) return AEE_EBADPARM;
        int src = fmh_inline_sync_copy(fd, NULL, output + out_pos, len);
        if (src != AEE_SUCCESS) return src;
        out_pos += len;
      }
      return AEE_SUCCESS;
    }
  }
  return fmh_orig_hexagon_buffer_runner_invoke_buffers(
      handle, input, input_len, output, output_len,
      kernel_us, entry_result, input_fnv1a32, rpc_input_fnv1a32,
      rpc_checksum_us, worker_checksum_us, entry_total_us);
}

int hexagon_buffer_runner_sync_buffer(remote_handle64 handle, int fd, uint64 offset,
                                      const uint8 *in_buf, int in_bufLen,
                                      uint8 *out_buf, int out_bufLen) {
  (void)handle;
  if (fd < 0 || (in_bufLen <= 0 && out_bufLen <= 0)) return AEE_SUCCESS;
  void *base = NULL;
  uint64 phys = 0;
  int rc = HAP_mmap_get(fd, &base, &phys);
  if (rc != 0 || !base) return rc ? rc : AEE_EFAILED;
  unsigned char *p = (unsigned char *)base + offset;
  if (in_bufLen > 0) {
    fmh_copy(p, in_buf, (size_t)in_bufLen);
    qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)in_bufLen, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
  }
  if (out_bufLen > 0) {
    qurt_mem_cache_clean((qurt_addr_t)p, (qurt_size_t)out_bufLen, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    fmh_copy(out_buf, p, (size_t)out_bufLen);
  }
  HAP_mmap_put(fd);
  return AEE_SUCCESS;
}
