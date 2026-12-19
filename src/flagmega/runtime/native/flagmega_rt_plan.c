/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * The prefill chunk planner of the FlagMega runtime C API (flagmega_rt.h). The one implementation of FlagMega's
 * policy: serving/hexagon_backend.HexagonPipelineBackend.prefill calls it, and so does the ggml-flagos Hexagon
 * provider. Costs are computed exactly as the Python policy computed them (the same operations in the same order;
 * the exact plan's cost a compensated sum, as CPython >= 3.12 sums floats), so a plan is the same plan.
 */
#include "flagmega_rt.h"

#include <math.h>
#include <stdlib.h>

#define FMR_MAX_PROGRAMS 64
#define FMR_VALID_ROWS_MAX 0x3ff /* a launch's valid-rows field has 10 bits */

int fmr_api_version(void) { return FMR_API_VERSION; }

typedef struct {
    double  cost;
    int64_t calls, rows, last; /* last: -top for a sized plan, 1 for the exact plan (sized plans win ties) */
} plan_key;

static int key_less(const plan_key * a, const plan_key * b) {
    if (a->cost != b->cost) return a->cost < b->cost;
    if (a->calls != b->calls) return a->calls < b->calls;
    if (a->rows != b->rows) return a->rows < b->rows;
    return a->last < b->last;
}

/* Python's sum() of floats (CPython >= 3.12): Neumaier's compensated summation, the compensation added at the end. */
typedef struct {
    double sum, c;
} fsum;

static void fsum_add(fsum * s, double x) {
    const double t = s->sum + x;
    if (fabs(s->sum) >= fabs(x)) {
        s->c += (s->sum - t) + x;
    } else {
        s->c += (x - t) + s->sum;
    }
    s->sum = t;
}

static double fsum_result(const fsum * s) { return s->c != 0.0 && isfinite(s->c) ? s->sum + s->c : s->sum; }

static int emit(fmr_chunk * out, int max_out, int * count, int program, int64_t valid) {
    if (*count >= max_out) return 0;
    out[*count].program = program;
    out[*count].valid   = valid;
    ++*count;
    return 1;
}

int fmr_plan_prefill(int64_t n, int64_t room, const fmr_prefill_program * programs, int n_programs,
                     double decode_cost, unsigned flags, fmr_chunk * out, int max_out) {
    int order[FMR_MAX_PROGRAMS]; /* program indices, largest rows first (a size given twice: its first program) */
    int n_sizes = 0;
    if (n < 0 || n_programs < 0 || n_programs > FMR_MAX_PROGRAMS || (n_programs > 0 && programs == NULL)) return -1;
    for (int i = 0; i < n_programs; ++i) {
        int dup = 0;
        if (programs[i].rows <= 0) return -1;
        for (int k = 0; k < n_sizes; ++k) dup |= programs[order[k]].rows == programs[i].rows;
        if (dup) continue;
        int k = n_sizes++;
        while (k > 0 && programs[order[k - 1]].rows < programs[i].rows) {
            order[k] = order[k - 1];
            --k;
        }
        order[k] = i;
    }
    const int measured = (flags & FMR_PLAN_MEASURED) != 0, logits = (flags & FMR_PLAN_LOGITS) != 0;
    int64_t   done = 0, keep = logits ? 0 : 1;
    int       count = 0;
    if ((flags & FMR_PLAN_PADDING) && logits) {
        /* The exact plan: the largest chunks that fit, the rest as decode steps. */
        int64_t exact_calls = 0, left = n;
        fsum    exact_cost  = { 0.0, 0.0 };
        for (int k = 0; k < n_sizes; ++k) {
            const fmr_prefill_program * p = &programs[order[k]];
            while (left >= p->rows) {
                fsum_add(&exact_cost, p->cost);
                ++exact_calls;
                left -= p->rows;
            }
        }
        plan_key best = { measured ? fsum_result(&exact_cost) + (double) left * decode_cost : 0.0, exact_calls + left, n,
                          1 };
        int      best_top = -1, best_tail = -1;
        int64_t  best_whole = 0;
        for (int k = 0; k < n_sizes; ++k) {
            const fmr_prefill_program * top = &programs[order[k]];
            const int64_t whole = n / top->rows, rest = n - whole * top->rows;
            int tail = -1; /* the smallest program holding the rest */
            for (int j = 0; j < n_sizes; ++j) {
                const int r = programs[order[j]].rows;
                if (rest <= r && rest <= FMR_VALID_ROWS_MAX && (tail < 0 || r < programs[tail].rows)) tail = order[j];
            }
            if (rest > 1 && (tail < 0 || whole * top->rows + programs[tail].rows > room)) continue;
            const int     use_tail = rest > 1, last = rest == 1;
            const int64_t tail_rows = use_tail ? programs[tail].rows : 0;
            double estimate = 0.0;
            if (measured) {
                estimate = (double) whole * top->cost + (use_tail ? programs[tail].cost : 0.0);
                estimate = estimate + (last ? decode_cost : 0.0);
            }
            const plan_key key = { estimate, whole + use_tail + last, whole * top->rows + tail_rows + last,
                                   -(int64_t) top->rows };
            if (key_less(&key, &best)) {
                best       = key;
                best_top   = order[k];
                best_whole = whole;
                best_tail  = use_tail ? tail : -1;
            }
        }
        if (best_top >= 0) {
            for (int64_t w = 0; w < best_whole; ++w) {
                if (!emit(out, max_out, &count, best_top, programs[best_top].rows)) return -1;
                done += programs[best_top].rows;
            }
            if (best_tail >= 0) {
                if (!emit(out, max_out, &count, best_tail, n - done)) return -1;
                done = n;
            }
            keep = n - done;
        }
    }
    for (int k = 0; k < n_sizes; ++k) {
        const fmr_prefill_program * p = &programs[order[k]];
        while (n - keep - done >= p->rows) {
            if (!emit(out, max_out, &count, order[k], p->rows)) return -1;
            done += p->rows;
        }
    }
    for (; done < n; ++done) {
        if (!emit(out, max_out, &count, -1, 1)) return -1;
    }
    return count;
}
