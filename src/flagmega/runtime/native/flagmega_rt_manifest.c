/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * The ggml export of a FlagMega part (flagmega_rt.h, version 3): <part>/assets/ggml/{manifest.txt, init.bin,
 * derived.bin}, written by python -m flagmega.export.ggml_hexagon. One reader of the format, here; the export module's
 * docstring is its specification.
 */
#define _POSIX_C_SOURCE 200809L
#include "flagmega_rt.h"

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#    define strtok_r strtok_s
#endif

#define FMR_MANIFEST_FORMAT 2
#define FMR_WEIGHT_SAMPLE   4096

typedef struct {
    char *   name;
    char *   kind;
    char *   role;
    uint64_t nbytes;
    int64_t  init_offset;
} arg_rec;

typedef struct {
    int       id;
    int       rows;
    char *    artifact;
    char *    flags; /* comma-separated, "" for none */
    arg_rec * args;
    int       n_args;
    int       cap_args;
    int       has_flags;
} program_rec;

typedef struct {
    char *   name;
    uint64_t offset;
    uint64_t nbytes;
    uint32_t crc;
} weight_rec;

typedef struct {
    uint64_t offset;
    uint64_t nbytes;
    uint64_t blob_offset;
} derived_rec;

struct fmr_manifest {
    char *        target;
    char *        kv_layout;
    char *        artifact_version;
    char *        semantic_hash;
    char *        library_name;
    uint32_t      library_crc;
    uint64_t      library_bytes;
    uint64_t      rdata_bytes;
    int64_t       capacity;
    int           block_count;
    uint64_t *    cuts; /* chunk i = [cuts[i], cuts[i + 1]) */
    int           n_cuts, cap_cuts;
    weight_rec *  weights;
    int           n_weights, cap_weights;
    derived_rec * derived;
    int           n_derived, cap_derived;
    program_rec * programs;
    int           n_programs, cap_programs;
    unsigned char * init_bin;
    uint64_t        init_bytes;
    unsigned char * derived_bin;
    uint64_t        derived_bytes;
};

static void set_err(char * err, size_t err_size, const char * fmt, ...) {
    if (err == NULL || err_size == 0) {
        return;
    }
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, err_size, fmt, ap);
    va_end(ap);
}

/* grow *arr (of *cap elements of size elem) to hold n + 1 */
static int reserve(void ** arr, int * cap, int n, size_t elem) {
    if (n < *cap) {
        return 0;
    }
    const int nc = *cap > 0 ? *cap * 2 : 16;
    void *    p  = realloc(*arr, (size_t) nc * elem);
    if (p == NULL) {
        return -1;
    }
    *arr = p;
    *cap = nc;
    return 0;
}

static char * dup_str(const char * s) {
    const size_t n = strlen(s) + 1;
    char *       p = malloc(n);
    if (p != NULL) {
        memcpy(p, s, n);
    }
    return p;
}

static int read_file(const char * path, unsigned char ** out, uint64_t * size) {
    FILE * f = fopen(path, "rb");
    if (f == NULL) {
        return -1;
    }
    int rc = -1;
    if (fseek(f, 0, SEEK_END) == 0) {
        const long n = ftell(f);
        if (n >= 0 && fseek(f, 0, SEEK_SET) == 0) {
            *out = malloc(n > 0 ? (size_t) n : 1);
            if (*out != NULL && (n == 0 || fread(*out, 1, (size_t) n, f) == (size_t) n)) {
                *size = (uint64_t) n;
                rc    = 0;
            }
        }
    }
    fclose(f);
    return rc;
}

/* strict unsigned decimal / hexadecimal fields (no sign, no trailing characters) */
static int parse_u64(const char * s, int base, uint64_t * out) {
    if (s == NULL || *s == '\0' || *s == '-' || *s == '+') {
        return -1;
    }
    char * end = NULL;
    errno      = 0;
    const unsigned long long v = strtoull(s, &end, base);
    if (errno != 0 || *end != '\0') {
        return -1;
    }
    *out = (uint64_t) v;
    return 0;
}

static int parse_i64(const char * s, int64_t * out) {
    if (s == NULL || *s == '\0') {
        return -1;
    }
    char * end = NULL;
    errno      = 0;
    const long long v = strtoll(s, &end, 10);
    if (errno != 0 || *end != '\0') {
        return -1;
    }
    *out = (int64_t) v;
    return 0;
}

/* the line's fields, split on spaces/tabs, in place */
static int split(char * line, char ** f, int max) {
    int    n = 0;
    char * save = NULL;
    for (char * t = strtok_r(line, " \t\r", &save); t != NULL; t = strtok_r(NULL, " \t\r", &save)) {
        if (n == max) {
            return max + 1;
        }
        f[n++] = t;
    }
    return n;
}

void fmr_manifest_close(fmr_manifest * m) {
    if (m == NULL) {
        return;
    }
    free(m->target);
    free(m->kv_layout);
    free(m->artifact_version);
    free(m->semantic_hash);
    free(m->library_name);
    free(m->cuts);
    for (int i = 0; i < m->n_weights; ++i) {
        free(m->weights[i].name);
    }
    free(m->weights);
    free(m->derived);
    for (int i = 0; i < m->n_programs; ++i) {
        program_rec * p = &m->programs[i];
        free(p->artifact);
        free(p->flags);
        for (int j = 0; j < p->n_args; ++j) {
            free(p->args[j].name);
            free(p->args[j].kind);
            free(p->args[j].role);
        }
        free(p->args);
    }
    free(m->programs);
    free(m->init_bin);
    free(m->derived_bin);
    free(m);
}

/* one record (fields f[0..n)); 0, or -1 with err set */
static int record(fmr_manifest * m, char ** f, int n, char * err, size_t err_size) {
#define NEED(k)                                                                                            \
    do {                                                                                                   \
        if (n != (k)) {                                                                                    \
            set_err(err, err_size, "record '%s' takes %d fields, has %d", f[0], (k) - 1, n - 1);           \
            return -1;                                                                                     \
        }                                                                                                  \
    } while (0)
#define SET_STR(field, s)                                                                                  \
    do {                                                                                                   \
        if (m->field != NULL) {                                                                            \
            set_err(err, err_size, "record '%s' repeated", f[0]);                                          \
            return -1;                                                                                     \
        }                                                                                                  \
        if ((m->field = dup_str(s)) == NULL) {                                                             \
            set_err(err, err_size, "out of memory");                                                       \
            return -1;                                                                                     \
        }                                                                                                  \
    } while (0)
    const char * key = f[0];
    uint64_t     a = 0, b = 0, c = 0;
    int64_t      s = 0;
    if (strcmp(key, "target") == 0) {
        NEED(2);
        SET_STR(target, f[1]);
    } else if (strcmp(key, "artifact") == 0) {
        NEED(3);
        SET_STR(artifact_version, f[1]);
        SET_STR(semantic_hash, f[2]);
    } else if (strcmp(key, "kv_layout") == 0) {
        NEED(2);
        SET_STR(kv_layout, f[1]);
    } else if (strcmp(key, "block_count") == 0) {
        NEED(2);
        if (parse_u64(f[1], 10, &a) != 0 || a == 0 || a > 1000000) {
            set_err(err, err_size, "bad block_count '%s'", f[1]);
            return -1;
        }
        m->block_count = (int) a;
    } else if (strcmp(key, "capacity") == 0) {
        NEED(2);
        if (parse_u64(f[1], 10, &a) != 0 || a == 0 || a > INT64_MAX) {
            set_err(err, err_size, "bad capacity '%s'", f[1]);
            return -1;
        }
        m->capacity = (int64_t) a;
    } else if (strcmp(key, "library") == 0) {
        NEED(4);
        if (parse_u64(f[1], 16, &a) != 0 || a > 0xFFFFFFFFu || parse_u64(f[2], 10, &b) != 0 || b == 0) {
            set_err(err, err_size, "bad library record");
            return -1;
        }
        SET_STR(library_name, f[3]);
        m->library_crc   = (uint32_t) a;
        m->library_bytes = b;
    } else if (strcmp(key, "rdata") == 0) {
        NEED(2);
        if (parse_u64(f[1], 10, &a) != 0 || a == 0 || m->rdata_bytes != 0) {
            set_err(err, err_size, "bad or repeated rdata record");
            return -1;
        }
        m->rdata_bytes = a;
    } else if (strcmp(key, "chunk") == 0) {
        NEED(3);
        if (parse_u64(f[1], 10, &a) != 0 || parse_u64(f[2], 10, &b) != 0) {
            set_err(err, err_size, "bad chunk record");
            return -1;
        }
        /* contiguous from 0; the first may be empty ("chunk 0 0": a weight starts the image) */
        const int first = m->n_cuts == 0;
        if (first ? (a != 0) : (a != m->cuts[m->n_cuts - 1] || b <= a)) {
            set_err(err, err_size, "chunk %" PRIu64 " %" PRIu64 " does not continue the chunks before it", a, b);
            return -1;
        }
        if (reserve((void **) &m->cuts, &m->cap_cuts, m->n_cuts + 1, sizeof(uint64_t)) != 0) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        if (first) {
            m->cuts[m->n_cuts++] = 0;
        }
        m->cuts[m->n_cuts++] = b;
    } else if (strcmp(key, "weight") == 0) {
        NEED(5);
        if (parse_u64(f[2], 10, &a) != 0 || parse_u64(f[3], 10, &b) != 0 || b == 0 || parse_u64(f[4], 16, &c) != 0 ||
            c > 0xFFFFFFFFu) {
            set_err(err, err_size, "bad weight record for %s", f[1]);
            return -1;
        }
        if (reserve((void **) &m->weights, &m->cap_weights, m->n_weights, sizeof(weight_rec)) != 0) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        weight_rec * w = &m->weights[m->n_weights];
        if ((w->name = dup_str(f[1])) == NULL) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        w->offset = a;
        w->nbytes = b;
        w->crc    = (uint32_t) c;
        m->n_weights++;
    } else if (strcmp(key, "derived") == 0) {
        NEED(4);
        if (parse_u64(f[1], 10, &a) != 0 || parse_u64(f[2], 10, &b) != 0 || b == 0 || parse_u64(f[3], 10, &c) != 0) {
            set_err(err, err_size, "bad derived record");
            return -1;
        }
        if (reserve((void **) &m->derived, &m->cap_derived, m->n_derived, sizeof(derived_rec)) != 0) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        m->derived[m->n_derived++] = (derived_rec) { a, b, c };
    } else if (strcmp(key, "program") == 0) {
        NEED(4);
        if (parse_u64(f[1], 10, &a) != 0 || a != (uint64_t) m->n_programs || parse_u64(f[2], 10, &b) != 0 || b == 0 ||
            b > 1000000) {
            set_err(err, err_size, "bad program record (ids count from 0 in order, rows > 0)");
            return -1;
        }
        if (reserve((void **) &m->programs, &m->cap_programs, m->n_programs, sizeof(program_rec)) != 0) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        program_rec * p = &m->programs[m->n_programs];
        memset(p, 0, sizeof(*p));
        p->id   = (int) a;
        p->rows = (int) b;
        if ((p->artifact = dup_str(f[3])) == NULL || (p->flags = dup_str("")) == NULL) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        m->n_programs++;
    } else if (strcmp(key, "flags") == 0) {
        NEED(2);
        if (m->n_programs == 0 || m->programs[m->n_programs - 1].has_flags) {
            set_err(err, err_size, "flags record not right after its program line");
            return -1;
        }
        program_rec * p = &m->programs[m->n_programs - 1];
        if (strcmp(f[1], "-") != 0) {
            free(p->flags);
            if ((p->flags = dup_str(f[1])) == NULL) {
                set_err(err, err_size, "out of memory");
                return -1;
            }
        }
        p->has_flags = 1;
    } else if (strcmp(key, "arg") == 0) {
        NEED(6);
        if (m->n_programs == 0) {
            set_err(err, err_size, "arg record before any program");
            return -1;
        }
        if (parse_u64(f[3], 10, &a) != 0 || parse_i64(f[4], &s) != 0 || s < -1) {
            set_err(err, err_size, "bad arg record for %s", f[1]);
            return -1;
        }
        program_rec * p = &m->programs[m->n_programs - 1];
        if (reserve((void **) &p->args, &p->cap_args, p->n_args, sizeof(arg_rec)) != 0) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
        arg_rec * r = &p->args[p->n_args];
        r->name = dup_str(f[1]);
        r->kind = dup_str(f[2]);
        r->role = dup_str(strcmp(f[5], "-") == 0 ? "" : f[5]);
        r->nbytes      = a;
        r->init_offset = s;
        p->n_args++;
        if (r->name == NULL || r->kind == NULL || r->role == NULL) {
            set_err(err, err_size, "out of memory");
            return -1;
        }
    } else {
        set_err(err, err_size, "unknown record '%s' (a newer manifest format?)", key);
        return -1;
    }
    return 0;
#undef NEED
#undef SET_STR
}

/* the whole-manifest rules, after every record */
static int check(const fmr_manifest * m, char * err, size_t err_size) {
    if (m->target == NULL || m->kv_layout == NULL || m->artifact_version == NULL || m->library_name == NULL ||
        m->rdata_bytes == 0 || m->capacity == 0 || m->block_count == 0 || m->n_cuts < 2 || m->n_programs == 0) {
        set_err(err, err_size, "a required record is missing (target, artifact, kv_layout, block_count, capacity, "
                               "library, rdata, chunk, program)");
        return -1;
    }
    if (m->cuts[m->n_cuts - 1] != m->rdata_bytes) {
        set_err(err, err_size, "the chunks end at %" PRIu64 ", rdata is %" PRIu64 " bytes", m->cuts[m->n_cuts - 1],
                m->rdata_bytes);
        return -1;
    }
    for (int i = 0; i < m->n_weights; ++i) {
        const weight_rec * w = &m->weights[i];
        int                k = 0;
        while (k + 1 < m->n_cuts && m->cuts[k + 1] <= w->offset) {
            ++k;
        }
        if (k + 1 >= m->n_cuts || w->offset + w->nbytes > m->cuts[k + 1] || w->offset + w->nbytes < w->offset) {
            set_err(err, err_size, "weight %s [%" PRIu64 ", +%" PRIu64 ") is not inside one chunk", w->name,
                    w->offset, w->nbytes);
            return -1;
        }
        for (int j = 0; j < i; ++j) {
            if (strcmp(m->weights[j].name, w->name) == 0) {
                set_err(err, err_size, "weight %s listed twice", w->name);
                return -1;
            }
        }
    }
    for (int i = 0; i < m->n_derived; ++i) {
        const derived_rec * d = &m->derived[i];
        if (d->offset + d->nbytes > m->rdata_bytes || d->blob_offset + d->nbytes > m->derived_bytes) {
            set_err(err, err_size, "derived constant %d lies outside rdata or derived.bin", i);
            return -1;
        }
    }
    for (int i = 0; i < m->n_programs; ++i) {
        const program_rec * p = &m->programs[i];
        if (!p->has_flags) {
            set_err(err, err_size, "program %d has no flags record", i);
            return -1;
        }
        for (int j = 0; j < p->n_args; ++j) {
            const arg_rec * r = &p->args[j];
            if (r->init_offset >= 0 && (uint64_t) r->init_offset + r->nbytes > m->init_bytes) {
                set_err(err, err_size, "initial bytes of %s (program %d) lie outside init.bin", r->name, i);
                return -1;
            }
        }
    }
    return 0;
}

fmr_manifest * fmr_manifest_open(const char * dir, char * err, size_t err_size) {
    if (dir == NULL) {
        set_err(err, err_size, "no directory");
        return NULL;
    }
    fmr_manifest * m = calloc(1, sizeof(*m));
    if (m == NULL) {
        set_err(err, err_size, "out of memory");
        return NULL;
    }
    const size_t   plen = strlen(dir) + 32;
    char *         path = malloc(plen);
    unsigned char * text = NULL;
    uint64_t        tlen = 0;
    if (path == NULL) {
        set_err(err, err_size, "out of memory");
        goto fail;
    }
    snprintf(path, plen, "%s/manifest.txt", dir);
    if (read_file(path, &text, &tlen) != 0) {
        set_err(err, err_size, "%s unreadable: export the build with python -m flagmega.export.ggml_hexagon", path);
        goto fail;
    }
    snprintf(path, plen, "%s/init.bin", dir);
    if (read_file(path, &m->init_bin, &m->init_bytes) != 0) {
        set_err(err, err_size, "%s unreadable", path);
        goto fail;
    }
    snprintf(path, plen, "%s/derived.bin", dir);
    if (read_file(path, &m->derived_bin, &m->derived_bytes) != 0) {
        set_err(err, err_size, "%s unreadable", path);
        goto fail;
    }
    {
        char * buf = realloc(text, (size_t) tlen + 1);
        if (buf == NULL) {
            set_err(err, err_size, "out of memory");
            goto fail;
        }
        text       = (unsigned char *) buf;
        buf[tlen]  = '\0';
        char * save = NULL;
        int    line = 0, header = 0;
        char   msg[256];
        for (char * l = strtok_r(buf, "\n", &save); l != NULL; l = strtok_r(NULL, "\n", &save)) {
            ++line;
            char * f[8];
            const int n = split(l, f, 8);
            if (n == 0) {
                continue;
            }
            if (!header) {
                uint64_t v = 0;
                if (n != 2 || strcmp(f[0], "flagmega-ggml-manifest") != 0 || parse_u64(f[1], 10, &v) != 0 ||
                    v != FMR_MANIFEST_FORMAT) {
                    set_err(err, err_size, "%s/manifest.txt: not a version-%d FlagMega ggml manifest", dir,
                            FMR_MANIFEST_FORMAT);
                    goto fail;
                }
                header = 1;
                continue;
            }
            if (n > 7 || record(m, f, n, msg, sizeof(msg)) != 0) {
                set_err(err, err_size, "%s/manifest.txt:%d: %s", dir, line, n > 7 ? "too many fields" : msg);
                goto fail;
            }
        }
        if (!header) {
            set_err(err, err_size, "%s/manifest.txt is empty", dir);
            goto fail;
        }
        if (check(m, msg, sizeof(msg)) != 0) {
            set_err(err, err_size, "%s/manifest.txt: %s", dir, msg);
            goto fail;
        }
    }
    free(text);
    free(path);
    return m;
fail:
    free(text);
    free(path);
    fmr_manifest_close(m);
    return NULL;
}

void fmr_manifest_get_info(const fmr_manifest * m, fmr_manifest_info * out) {
    memset(out, 0, sizeof(*out));
    out->target           = m->target;
    out->kv_layout        = m->kv_layout;
    out->artifact_version = m->artifact_version;
    out->semantic_hash    = m->semantic_hash;
    out->library_name     = m->library_name;
    out->library_crc      = m->library_crc;
    out->library_bytes    = m->library_bytes;
    out->rdata_bytes      = m->rdata_bytes;
    out->capacity         = m->capacity;
    out->block_count      = m->block_count;
    out->n_chunks         = m->n_cuts - 1;
    out->n_weights        = m->n_weights;
    out->n_derived        = m->n_derived;
    out->n_programs       = m->n_programs;
    out->init_bin         = m->init_bin;
    out->init_bytes       = m->init_bytes;
    out->derived_bin      = m->derived_bin;
    out->derived_bytes    = m->derived_bytes;
}

int fmr_manifest_chunk(const fmr_manifest * m, int i, uint64_t * lo, uint64_t * hi) {
    if (i < 0 || i + 1 >= m->n_cuts) {
        return -1;
    }
    *lo = m->cuts[i];
    *hi = m->cuts[i + 1];
    return 0;
}

int fmr_manifest_weight(const fmr_manifest * m, int i, fmr_weight * out) {
    if (i < 0 || i >= m->n_weights) {
        return -1;
    }
    out->name   = m->weights[i].name;
    out->offset = m->weights[i].offset;
    out->nbytes = m->weights[i].nbytes;
    out->crc    = m->weights[i].crc;
    return 0;
}

int fmr_manifest_derived(const fmr_manifest * m, int i, fmr_derived * out) {
    if (i < 0 || i >= m->n_derived) {
        return -1;
    }
    out->offset      = m->derived[i].offset;
    out->nbytes      = m->derived[i].nbytes;
    out->blob_offset = m->derived[i].blob_offset;
    return 0;
}

int fmr_manifest_program(const fmr_manifest * m, int i, fmr_program * out) {
    if (i < 0 || i >= m->n_programs) {
        return -1;
    }
    out->id       = m->programs[i].id;
    out->rows     = m->programs[i].rows;
    out->artifact = m->programs[i].artifact;
    out->flags    = m->programs[i].flags;
    out->n_args   = m->programs[i].n_args;
    return 0;
}

int fmr_program_has_flag(const fmr_manifest * m, int program, const char * feature) {
    if (program < 0 || program >= m->n_programs || feature == NULL || *feature == '\0') {
        return -1;
    }
    const char * s = m->programs[program].flags;
    const size_t n = strlen(feature);
    while (*s != '\0') {
        const char * e   = strchr(s, ',');
        const size_t len = e != NULL ? (size_t) (e - s) : strlen(s);
        if (len == n && strncmp(s, feature, n) == 0) {
            return 1;
        }
        if (e == NULL) {
            break;
        }
        s = e + 1;
    }
    return 0;
}

int fmr_manifest_arg(const fmr_manifest * m, int program, int j, fmr_arg * out) {
    if (program < 0 || program >= m->n_programs || j < 0 || j >= m->programs[program].n_args) {
        return -1;
    }
    const arg_rec * r = &m->programs[program].args[j];
    out->name        = r->name;
    out->kind        = r->kind;
    out->role        = r->role;
    out->nbytes      = r->nbytes;
    out->init_offset = r->init_offset;
    return 0;
}

/* zlib's CRC-32 (the exporter's zlib.crc32) */
static uint32_t crc32_update(uint32_t crc, const void * data, size_t n) {
    static uint32_t table[256];
    static int      ready = 0;
    if (!ready) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            }
            table[i] = c;
        }
        ready = 1;
    }
    const unsigned char * p = data;
    crc                     = ~crc;
    for (size_t i = 0; i < n; ++i) {
        crc = table[(crc ^ p[i]) & 0xFF] ^ (crc >> 8);
    }
    return ~crc;
}

uint32_t fmr_weight_crc(const void * bytes, uint64_t nbytes) {
    const unsigned char * b = bytes;
    const uint64_t        k = nbytes < FMR_WEIGHT_SAMPLE ? nbytes : FMR_WEIGHT_SAMPLE;
    uint32_t              crc = crc32_update(0, b, (size_t) k);
    crc                       = crc32_update(crc, b + (nbytes - k), (size_t) k);
    unsigned char le[8];
    for (int i = 0; i < 8; ++i) {
        le[i] = (unsigned char) (nbytes >> (8 * i));
    }
    return crc32_update(crc, le, 8);
}

/* The rdata chunk table hexagon_chunks compiles into a chunked library (flagmega.export.hexagon_chunks): 64-bit little
 * endian words FMR_CHUNK_TABLE_MAGIC, n, lo_0, hi_0, ..., lo_{n-1}, hi_{n-1}, then ~(the sum of the words before it).
 * The library's code addresses its weights as offsets in these chunks, so a manifest with other chunks would place
 * llama.cpp's tensors where the DSP does not read them. A library without a table (built before it) is not checked. */
#define FMR_CHUNK_TABLE_MAGIC 0x314B4E5548434D46ull /* "FMCHUNK1" */
#define FMR_CHUNK_TABLE_MAX   4096

static uint64_t le64(const unsigned char * p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) {
        v = (v << 8) | p[i];
    }
    return v;
}

/* the number of tables found, each equal to the manifest's chunks; -1 (err says which) for one that is not */
static int check_chunk_tables(const fmr_manifest * m, const char * path, const unsigned char * b, size_t size,
                              char * err, size_t err_size) {
    int found = 0;
    for (size_t at = 0; at + 24 <= size; ++at) {
        if (b[at] != 0x46 || le64(b + at) != FMR_CHUNK_TABLE_MAGIC) {
            continue;
        }
        const uint64_t n = le64(b + at + 8);
        if (n == 0 || n > FMR_CHUNK_TABLE_MAX || (size - at) / 8 < 3 + 2 * n) {
            continue;
        }
        uint64_t sum = 0;
        for (uint64_t w = 0; w < 2 + 2 * n; ++w) {
            sum += le64(b + at + 8 * w);
        }
        if (le64(b + at + 8 * (2 + 2 * n)) != ~sum) {
            continue;  /* the magic's bytes by chance, not a table */
        }
        if ((int) n != m->n_cuts - 1) {
            set_err(err, err_size, "%s was built for %" PRIu64 " rdata chunks, the manifest has %d", path, n,
                    m->n_cuts - 1);
            return -1;
        }
        for (int i = 0; i < (int) n; ++i) {
            const uint64_t lo = le64(b + at + 16 + 16 * (size_t) i), hi = le64(b + at + 24 + 16 * (size_t) i);
            if (lo != m->cuts[i] || hi != m->cuts[i + 1]) {
                set_err(err, err_size, "%s was built for rdata chunk %d = [%" PRIu64 ", %" PRIu64 "), the manifest "
                        "has [%" PRIu64 ", %" PRIu64 ")", path, i, lo, hi, m->cuts[i], m->cuts[i + 1]);
                return -1;
            }
        }
        ++found;
        at += 8 * (2 + 2 * n);
    }
    return found;
}

int fmr_manifest_check_library(const fmr_manifest * m, const char * path, char * err, size_t err_size) {
    FILE * f = fopen(path, "rb");
    if (f == NULL) {
        set_err(err, err_size, "%s unreadable", path);
        return -1;
    }
    unsigned char * data = NULL;
    size_t          size = 0, cap = 0;
    for (;;) {
        if (size == cap) {
            unsigned char * grown = realloc(data, cap = cap ? 2 * cap : (size_t) 8 << 20);
            if (grown == NULL) {
                free(data);
                fclose(f);
                set_err(err, err_size, "out of memory");
                return -1;
            }
            data = grown;
        }
        const size_t n = fread(data + size, 1, cap - size, f);
        if (n == 0) {
            break;
        }
        size += n;
    }
    fclose(f);
    const uint32_t crc = crc32_update(0, data, size);
    if (crc != m->library_crc || (uint64_t) size != m->library_bytes) {
        set_err(err, err_size, "%s (CRC %08" PRIx32 ", %zu bytes) is not the library the part was exported "
                "with (%s, CRC %08" PRIx32 ", %" PRIu64 " bytes)", path, crc, size, m->library_name, m->library_crc,
                m->library_bytes);
        free(data);
        return -1;
    }
    const int tables = check_chunk_tables(m, path, data, size, err, err_size);
    free(data);
    return tables < 0 ? -1 : 0;
}
