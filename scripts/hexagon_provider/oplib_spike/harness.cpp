// Simulator check of one FlagMega op program: #include'd generated_kernels.cpp (GEN), main() fills random inputs,
// calls flagmega_launch, compares with a scalar reference. OP_* selects the reference; sizes via -D.
#include GEN
extern "C" { unsigned int ftt_hexagon_panel_tag = 0; uintptr_t ftt_hexagon_panel_base = 0; int ftt_hexagon_chain_flags = 0; }
#ifndef EPS
#define EPS 1e-6
#endif
#ifndef SRC0_MUST_STAY
#define SRC0_MUST_STAY 0
#endif
#ifndef GGML_ORDER
#define GGML_ORDER 0
#endif
#define N H_N
#define K H_K
#define M H_M
#define V H_V
#define D H_D
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
static uint32_t rs = 12345;
static float frand() { rs = rs * 1664525u + 1013904223u; return ((rs >> 8) & 0xffff) / 32768.0f - 1.0f; }
static uint8_t brand() { rs = rs * 1664525u + 1013904223u; return (rs >> 13) & 0xff; }
static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { float v = std::ldexp((float) m, -24); return s ? -v : v; }
    if (e == 31) f = (s << 31) | 0x7f800000 | (m << 13); else f = (s << 31) | ((e + 112) << 23) | (m << 13);
    float r; memcpy(&r, &f, 4); return r;
}
static uint16_t f2h_small(float v) {  // normal-range positive/negative values only
    uint32_t f; memcpy(&f, &v, 4); uint32_t s = f >> 31, e = (f >> 23) & 255, m = (f >> 13) & 1023;
    return (uint16_t) ((s << 15) | ((e - 112) << 10) | m);
}
// ggml Q4_K: d, dmin (fp16), scales[12], qs[128] over 256 values
static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) { *d = q[j] & 63; *m = q[j + 4] & 63; }
    else { *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4); }
}
static void deq_q4k(const uint8_t *b, float *y) {
    uint16_t dh, mh; memcpy(&dh, b, 2); memcpy(&mh, b + 2, 2);
    const float d = h2f(dh), min = h2f(mh); const uint8_t *sc = b + 4, *q = b + 16; int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s, m; get_scale_min_k4(is + 0, sc, &s, &m); float d1 = d * s, m1 = min * m;
        get_scale_min_k4(is + 1, sc, &s, &m); float d2 = d * s, m2 = min * m;
        for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        q += 32; is += 2;
    }
}
static void deq_q80(const uint8_t *b, float *y) {
    uint16_t dh; memcpy(&dh, b, 2); float d = h2f(dh);
    for (int i = 0; i < 32; ++i) y[i] = d * (int8_t) b[2 + i];
}
static void fill_q(uint8_t *w, long blocks, int bb, bool q4k) {
    for (long i = 0; i < blocks; ++i) {
        uint8_t *b = w + i * bb;
        for (int j = 0; j < bb; ++j) b[j] = brand();
        uint16_t d = f2h_small(0.01f + 0.01f * std::fabs(frand())); memcpy(b, &d, 2);
        if (q4k) { uint16_t m = f2h_small(0.005f + 0.005f * std::fabs(frand())); memcpy(b + 2, &m, 2); }
    }
}
static int report(const char *name, const float *got, const float *ref, long n, double tol) {
    double num = 0, den = 0, maxd = 0;
    for (long i = 0; i < n; ++i) { double d = got[i] - ref[i]; num += d * d; den += (double) ref[i] * ref[i]; maxd = std::fmax(maxd, std::fabs(d)); }
    double nmse = num / (den > 0 ? den : 1);
    long worst = 0;
    for (long i = 1; i < n; ++i) if (std::fabs(got[i] - ref[i]) > std::fabs(got[worst] - ref[worst])) worst = i;
    printf("%s: worst i=%ld got=%.9g ref=%.9g\n", name, worst, got[worst], ref[worst]);
    printf("%s: n=%ld nmse=%.3e maxabs=%.3e got[0..2]=%g %g %g ref=%g %g %g -> %s\n", name, n, nmse, maxd,
           got[0], got[1], got[2], ref[0], ref[1], ref[2], nmse <= tol ? "PASS" : "FAIL");
    return nmse <= tol ? 0 : 1;
}
int main() {
#if defined(OP_UNARY) || defined(OP_ADD) || defined(OP_MUL)
    const long n = ROWS * NE0;
    std::vector<float> x(n), z(n), y(n), r(n);
#ifndef UNARY_RANGE
#define UNARY_RANGE 4.0f  // test-backend-ops test_unary draws U(-150, 150)
#endif
    for (auto &v : x) v = UNARY_RANGE * frand();
    for (auto &v : z) v = 4 * frand();
#if defined(OP_UNARY)
    std::vector<unsigned char> local(1 << 20, 0);
    void *args[] = {x.data(), y.data(), local.data()};
    // double exp: a float std::exp is the libc expf the kernel calls, wrong past 88.03 (oplib_libm.cpp)
    for (long i = 0; i < n; ++i) r[i] = (float) (x[i] / (1.0 + std::exp(-(double) x[i])));
#elif defined(OP_ADD)
    void *args[] = {x.data(), z.data(), y.data()};
    for (long i = 0; i < n; ++i) r[i] = x[i] + z[i];
#else
    void *args[] = {x.data(), z.data(), y.data()};
    for (long i = 0; i < n; ++i) r[i] = x[i] * z[i];
#endif
    int st = flagmega_launch(args, nullptr);
    return st | report(OPNAME, y.data(), r.data(), n, 1e-7);
#elif defined(OP_RMS)
    const long n = ROWS * NE0;
    std::vector<float> x(n), g(NE0), y(n), r(n);
    std::vector<unsigned char> rdata(RDATA_BYTES + 256, 0), local(LOCAL_BYTES + 256, 0);  // the bias splat is 0.0
    for (auto &v : x) v = 4 * frand();
    for (auto &v : g) v = frand();
    for (long i = 0; i < ROWS; ++i) {
        double s = 0; for (long j = 0; j < NE0; ++j) s += (double) x[i * NE0 + j] * x[i * NE0 + j];
        float sc = 1.0f / std::sqrt((float) (s / NE0) + (float) EPS);
        for (long j = 0; j < NE0; ++j) r[i * NE0 + j] = x[i * NE0 + j] * sc * g[j];
    }
    void *args[] = {x.data(), g.data(), y.data(), rdata.data(), local.data()};
    int st = flagmega_launch(args, nullptr);
    return st | report(OPNAME, y.data(), r.data(), n, 1e-7);
#elif defined(OP_GEMV)
    const int bb = Q4K ? 144 : 34, bk = Q4K ? 256 : 32;
    const long wbytes = (long) N * (K / bk) * bb;
    std::vector<uint8_t> w(wbytes);
    fill_q(w.data(), wbytes / bb, bb, Q4K);
    std::vector<float> wf((long) N * K), x((long) M * K), y((long) M * N), r((long) M * N);
    for (long i = 0; i < wbytes / bb; ++i) (Q4K ? deq_q4k : deq_q80)(w.data() + i * bb, wf.data() + i * bk);
    for (auto &v : x) v = frand();
    for (long m = 0; m < M; ++m) for (long nn = 0; nn < N; ++nn) {
        double s = 0; for (long k = 0; k < K; ++k) s += (double) wf[nn * K + k] * x[m * K + k]; r[m * N + nn] = (float) s;
    }
    std::vector<float> rdata(RDATA_BYTES / 4 + 64, 1.0f);  // weight_scale splat 1.0
#if GGML_ORDER
    void *args[] = {w.data(), x.data(), y.data(), rdata.data()};
#else
    void *args[] = {x.data(), w.data(), y.data(), rdata.data()};
#endif
    const std::vector<uint8_t> w_before = w;
    int st = flagmega_launch(args, nullptr);
    st |= report(OPNAME, y.data(), r.data(), (long) M * N, 5e-4);
#if defined(SAME_AGAIN)  // the same bytes launched again (test-backend-ops perf mode)
    std::fill(y.begin(), y.end(), 0.0f);
    st |= flagmega_launch(args, nullptr);
    st |= report(OPNAME "_round1b_same_data", y.data(), r.data(), (long) M * N, 5e-4);
#endif
    {
        const bool same = w == w_before;
        printf("%s: src0 bytes after launch %s\n", OPNAME, same ? "UNCHANGED" : "MODIFIED");
        st |= (SRC0_MUST_STAY && !same);
    }
#if defined(SECOND_ROUND)  // new GGUF bytes at the same address (what test-backend-ops does between cases)
    fill_q(w.data(), wbytes / bb, bb, Q4K);
    for (long i = 0; i < wbytes / bb; ++i) (Q4K ? deq_q4k : deq_q80)(w.data() + i * bb, wf.data() + i * bk);
    for (long m = 0; m < M; ++m) for (long nn = 0; nn < N; ++nn) {
        double s = 0; for (long k = 0; k < K; ++k) s += (double) wf[nn * K + k] * x[m * K + k]; r[m * N + nn] = (float) s;
    }
#if defined(RESET_PANELS)
    ftt::hexagon::g_q8_0_range_count = 0;  // the op-library launch would do this: no weight outlives one launch
#endif
    std::fill(y.begin(), y.end(), 0.0f);
    st |= flagmega_launch(args, nullptr);
    st |= report(OPNAME "_round2_same_address", y.data(), r.data(), (long) M * N, 5e-4);
#endif
    return st;
#elif defined(OP_GETROWS)
    std::vector<int> ids(NIDS);
    for (int i = 0; i < NIDS; ++i) ids[i] = (int) (brand() * 7 + brand()) % V;
    std::vector<float> y((long) NIDS * D), r((long) NIDS * D);
#if GR_F32
    std::vector<float> t((long) V * D);
    for (auto &v : t) v = frand();
    for (int i = 0; i < NIDS; ++i) memcpy(&r[(long) i * D], &t[(long) ids[i] * D], D * 4);
#else
    const int bb = Q4K ? 144 : 34, bk = Q4K ? 256 : 32;
    std::vector<uint8_t> t((long) V * (D / bk) * bb);
    fill_q(t.data(), (long) V * (D / bk), bb, Q4K);
    for (int i = 0; i < NIDS; ++i) for (int b = 0; b < D / bk; ++b)
        (Q4K ? deq_q4k : deq_q80)(t.data() + ((long) ids[i] * (D / bk) + b) * bb, &r[(long) i * D + b * bk]);
#endif
#if GGML_ORDER
    void *args[] = {t.data(), ids.data(), y.data()};
#else
    void *args[] = {ids.data(), t.data(), y.data()};
#endif
    int st = flagmega_launch(args, nullptr);
    return st | report(OPNAME, y.data(), r.data(), (long) NIDS * D, 1e-7);
#endif
}
