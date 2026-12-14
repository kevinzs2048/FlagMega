/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * The paged KV cache's position fields (flagmega_rt.h, version 2).
 */
#include "flagmega_rt.h"

#include <stddef.h>

int fmr_kv_set_length(int64_t length, int64_t block_size, const int32_t * block_table, int n_blocks,
                      int32_t * seq_lens, int64_t * slot_mapping) {
    if (length < 0 || block_size <= 0 || n_blocks <= 0 || block_table == NULL || seq_lens == NULL ||
        slot_mapping == NULL || length > (int64_t) n_blocks * block_size || length > INT32_MAX) {
        return -1;
    }
    /* the slot the next token writes; at full capacity there is none (the next launch is refused upstream) */
    const int64_t block = length / block_size;
    int64_t       slot  = length;
    if (block < n_blocks) {
        if (block_table[block] < 0) {
            return -1;
        }
        slot = (int64_t) block_table[block] * block_size + length % block_size;
    }
    *seq_lens     = (int32_t) length;
    *slot_mapping = slot;
    return 0;
}
