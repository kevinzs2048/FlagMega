/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * FlagMega runtime C API (libflagmega_rt): what a host program needs to run FlagMega programs without FlagMega's
 * Python runtime. Pure C, no ggml, no device SDK in this header. FlagMega's own Python backend calls the same
 * functions (ctypes), so there is one implementation of each policy.
 *
 * Version 1: the prefill chunk planner. Version 2: + the KV cache position fields (fmr_kv_set_length).
 */
#ifndef FLAGMEGA_RT_H
#define FLAGMEGA_RT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FMR_API_VERSION 2

/* The API version the library implements (a caller refuses another major version). */
int fmr_api_version(void);

/* A prefill program: tokens per call and its measured warm cost (any unit; ignored unless every program and the
 * decode step are measured). */
typedef struct {
    int    rows;
    double cost;
} fmr_prefill_program;

/* One call of a plan: program = index into the programs given, or -1 for a decode step (one token); valid = the
 * rows that are tokens (a padded chunk: valid < rows; its padding rows change no state). */
typedef struct {
    int     program;
    int64_t valid;
} fmr_chunk;

/* Flags of fmr_plan_prefill. */
#define FMR_PLAN_MEASURED 1u /* the costs (programs and decode_cost) are measured: least estimated cost first */
#define FMR_PLAN_PADDING  2u /* the prefill programs take valid rows (a chunk may be padded) */
#define FMR_PLAN_LOGITS   4u /* the prefill programs end in the next-token logits (no decode step needed after) */

/* The calls that run n tokens, starting with an empty prefix of `room` free KV cells (the context capacity left; a
 * padded chunk must fit it). FlagMega's policy (serving/hexagon_backend.prefill): with padding and logits, of the
 * exact plan (the largest chunks that fit, the rest as decode steps) and, for every program size, whole chunks of
 * that size then the rest in the smallest chunk that holds it (or one decode step), the plan of the least estimated
 * cost, then the fewest calls, then the fewest rows, then the largest chunks. Without both, the exact plan, the last
 * token as a decode step unless the chunks end in logits. Programs may be given in any order.
 * Returns the number of calls written to out, or -1 (max_out too small, or no program and n > 1 is fine: decode). */
int fmr_plan_prefill(int64_t n, int64_t room, const fmr_prefill_program * programs, int n_programs,
                     double decode_cost, unsigned flags, fmr_chunk * out, int max_out);

/* Version 2. Move one sequence's paged KV cache (FlagMega's paged_attention_kv_cache state) to `length` tokens: what
 * the next launch reads as the sequence's position, the way FlagMega's programs leave the fields after `length`
 * tokens. Fields (by the state's roles): seq_lens (int32, one sequence) = length; slot_mapping (int64) = the cache slot
 * of token `length`, block_table[length / block_size] * block_size + length % block_size. block_size = the cache's
 * tokens per block (capacity / n_blocks; one block of capacity tokens is llama.cpp's layout). The KV rows before
 * `length` and every other state (a GDN layer's recurrent state) are the caller's: this sets positions only.
 * Returns 0, or -1 (length past the blocks, a negative block_table entry, a null field). */
int fmr_kv_set_length(int64_t length, int64_t block_size, const int32_t * block_table, int n_blocks,
                      int32_t * seq_lens, int64_t * slot_mapping);

#ifdef __cplusplus
}
#endif

#endif /* FLAGMEGA_RT_H */
