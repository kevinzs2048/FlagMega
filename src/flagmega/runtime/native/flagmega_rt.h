/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * FlagMega runtime C API (libflagmega_rt): what a host program needs to run FlagMega programs without FlagMega's
 * Python runtime. Pure C, no ggml, no device SDK in this header. FlagMega's own Python backend calls the same
 * functions (ctypes), so there is one implementation of each policy.
 *
 * Version 1: the prefill chunk planner. Version 2: + the KV cache position fields (fmr_kv_set_length). Version 3: +
 * the reader of a part's ggml export (fmr_manifest_*), the weight CRC and the library check.
 */
#ifndef FLAGMEGA_RT_H
#define FLAGMEGA_RT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FMR_API_VERSION 3

#if defined(_WIN32)
#    if defined(FMR_BUILDING_DLL)
#        define FMR_EXPORT __declspec(dllexport)
#    else
#        define FMR_EXPORT
#    endif
#else
#    define FMR_EXPORT __attribute__((visibility("default")))
#endif

/* The API version the library implements (a caller refuses another major version). */
FMR_EXPORT int fmr_api_version(void);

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
FMR_EXPORT int fmr_plan_prefill(int64_t n, int64_t room, const fmr_prefill_program * programs, int n_programs,
                     double decode_cost, unsigned flags, fmr_chunk * out, int max_out);

/* Version 2. Move one sequence's paged KV cache (FlagMega's paged_attention_kv_cache state) to `length` tokens: what
 * the next launch reads as the sequence's position, the way FlagMega's programs leave the fields after `length`
 * tokens. Fields (by the state's roles): seq_lens (int32, one sequence) = length; slot_mapping (int64) = the cache slot
 * of token `length`, block_table[length / block_size] * block_size + length % block_size. block_size = the cache's
 * tokens per block (capacity / n_blocks; one block of capacity tokens is llama.cpp's layout). The KV rows before
 * `length` and every other state (a GDN layer's recurrent state) are the caller's: this sets positions only.
 * Returns 0, or -1 (length past the blocks, a negative block_table entry, a null field). */
FMR_EXPORT int fmr_kv_set_length(int64_t length, int64_t block_size, const int32_t * block_table, int n_blocks,
                      int32_t * seq_lens, int64_t * slot_mapping);

/* Version 3. A part's ggml export (python -m flagmega.export.ggml_hexagon): <dir> = <part>/assets/ggml with
 * manifest.txt, init.bin and derived.bin; the export module's docstring specifies the records. Open refuses another
 * format version, an unknown or malformed record, a missing required record, chunks that are not contiguous from 0
 * to the rdata size, a weight outside one chunk or listed twice, a derived constant outside rdata or derived.bin, a
 * program without its flags record, and initial bytes outside init.bin; err (if given) then says why. The strings
 * and blobs it returns live until fmr_manifest_close. Policy on the values (which target, which KV layout) is the
 * caller's. */
typedef struct fmr_manifest fmr_manifest;

typedef struct {
    const char * target;           /* FlagMega's artifact target, e.g. hexagon-v73 */
    const char * kv_layout;        /* llama | paged */
    const char * artifact_version; /* flagmega_artifact_version of the decode artifact */
    const char * semantic_hash;    /* its semantic_hash */
    const char * library_name;     /* the multi-program library's basename */
    uint32_t     library_crc;      /* zlib CRC-32 of the whole library file */
    uint64_t     library_bytes;
    uint64_t     rdata_bytes;      /* the rdata pool; the chunks cover [0, rdata_bytes) */
    int64_t      capacity;         /* the programs' KV capacity in tokens */
    int          block_count;      /* the GGUF's block_count */
    int          n_chunks, n_weights, n_derived, n_programs;
    const void * init_bin;         /* init.bin: initial bytes of states and parameters */
    uint64_t     init_bytes;
    const void * derived_bin;      /* derived.bin: the derived constants' bytes */
    uint64_t     derived_bytes;
} fmr_manifest_info;

typedef struct {
    const char * name;   /* the GGUF tensor */
    uint64_t     offset; /* in rdata */
    uint64_t     nbytes;
    uint32_t     crc;    /* fmr_weight_crc of its bytes */
} fmr_weight;

typedef struct {
    uint64_t offset;      /* in rdata */
    uint64_t nbytes;
    uint64_t blob_offset; /* its bytes in derived.bin */
} fmr_derived;

typedef struct {
    int          id;       /* its index in the library (0 = decode) */
    int          rows;     /* tokens per call */
    const char * artifact; /* the artifact it was built as, e.g. prefill320-s0 */
    const char * flags;    /* the launch-flag features it honors, comma-separated ("" for none) */
    int          n_args;
} fmr_program;

typedef struct {
    const char * name;
    const char * kind;        /* input, state, param, result, pool.<storage> */
    const char * role;        /* a state's <state type>.<field>, "" for none */
    uint64_t     nbytes;
    int64_t      init_offset; /* its initial bytes in init.bin, -1 for none */
} fmr_arg;

FMR_EXPORT fmr_manifest * fmr_manifest_open(const char * dir, char * err, size_t err_size);
FMR_EXPORT void           fmr_manifest_close(fmr_manifest * m);
FMR_EXPORT void           fmr_manifest_get_info(const fmr_manifest * m, fmr_manifest_info * out);
/* chunk i = [lo, hi) of rdata, in launch-argument order; chunk 0 may be empty (a weight starts the image) */
FMR_EXPORT int            fmr_manifest_chunk(const fmr_manifest * m, int i, uint64_t * lo, uint64_t * hi);
FMR_EXPORT int            fmr_manifest_weight(const fmr_manifest * m, int i, fmr_weight * out);
FMR_EXPORT int            fmr_manifest_derived(const fmr_manifest * m, int i, fmr_derived * out);
FMR_EXPORT int            fmr_manifest_program(const fmr_manifest * m, int i, fmr_program * out);
/* 1 if the program honors the launch-flag feature (e.g. "embedding-panels/v1"), 0 if not, -1 on a bad argument */
FMR_EXPORT int            fmr_program_has_flag(const fmr_manifest * m, int program, const char * feature);
/* the program's launch argument j, in signature order */
FMR_EXPORT int            fmr_manifest_arg(const fmr_manifest * m, int program, int j, fmr_arg * out);
/* A weight's sampled CRC: zlib CRC-32 of its first and last 4 KiB, then its size as 8 bytes little endian. */
FMR_EXPORT uint32_t       fmr_weight_crc(const void * bytes, uint64_t nbytes);
/* 0 if the file at path is the library the part was exported with (CRC-32 and size) and, when it carries hexagon_chunks'
 * rdata chunk table, takes the manifest's chunks; else -1 (err says why) */
FMR_EXPORT int            fmr_manifest_check_library(const fmr_manifest * m, const char * path, char * err, size_t err_size);

#ifdef __cplusplus
}
#endif

#endif /* FLAGMEGA_RT_H */
