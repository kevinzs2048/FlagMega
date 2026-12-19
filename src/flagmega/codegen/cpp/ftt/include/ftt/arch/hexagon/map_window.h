// Copyright 2026 FlagOS Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#if defined(FTT_HEXAGON_FASTRPC)
#include <string.h>
#include "HAP_mem.h"
#include "HAP_perf.h"
#include "qurt.h"
// The weights of a chain of programs, in a sliding window of mappings. Mapping and unmapping a part's weights costs
// ~0.3 ms, and the DSP has ~2.75 GB of address space for mappings: two parts do not fit. A helper thread unmaps each
// chunk after the last layer that reads it (ftt_hexagon_chunk_done) and maps the next program's chunks into the room.
// Programs that never report a chunk are unmapped at their end, as before.
extern "C" void *__real_HAP_mmap(void *, int, int, int, int, long);
extern "C" int __real_HAP_munmap(void *, int);
struct ftt_window_chunk { int fd, len; unsigned char *base; unsigned done; };
struct ftt_window_set { int n; ftt_window_chunk c[16]; };
static struct {
    qurt_sem_t work;
    qurt_thread_t thread;
    unsigned posted, finished;  // ticks asked for and completed
    ftt_window_set sets[2];     // [current], [current ^ 1]: the next program's, or what is left of the previous one's
    unsigned current;
    bool active, running, stop;
    bool tail;  // the round after a call: its response leaves first (mapping holds it up)
} g_window;
alignas(8) static unsigned char g_window_stack[16 * 1024];
constexpr long long window_bytes_max = 2500ll << 20;  // the rest of the address space stays for the heap
static long long g_window_bytes;
static bool ftt_window_map(ftt_window_chunk &c) {
    if (g_window_bytes + c.len > window_bytes_max) return false;
    void *p = __real_HAP_mmap(nullptr, c.len, HAP_PROT_READ | HAP_PROT_WRITE, 0, c.fd, 0);
    if (p == nullptr || p == reinterpret_cast<void *>(-1)) return false;
    g_window_bytes += c.len;
    c.done = 0;
    __atomic_store_n(&c.base, static_cast<unsigned char *>(p), __ATOMIC_RELEASE);
    return true;
}
static void ftt_window_unmap(ftt_window_chunk &c) {
    if (!c.base) return;
    __real_HAP_munmap(c.base, c.len);
    g_window_bytes -= c.len;
    c.base = nullptr;
}
static struct { int n; ftt_window_chunk c[48]; } g_window_old;  // chunks of finished programs still to unmap
static void ftt_window_step() {     // one round of the helper
    for (int i = 0; i < g_window_old.n; ++i) ftt_window_unmap(g_window_old.c[i]);
    g_window_old.n = 0;
    ftt_window_set &cur = g_window.sets[g_window.current], &next = g_window.sets[g_window.current ^ 1];
    for (int i = 0; i < cur.n; ++i)
        if (cur.c[i].base && __atomic_load_n(&cur.c[i].done, __ATOMIC_ACQUIRE)) ftt_window_unmap(cur.c[i]);
    for (int i = 0; i < next.n; ++i)
        if (!next.c[i].base && !ftt_window_map(next.c[i])) break;  // no room yet
}
static void ftt_window_worker(void *) {
    for (;;) {
        qurt_sem_down(&g_window.work);
        if (g_window.stop) break;
        if (__atomic_load_n(&g_window.tail, __ATOMIC_ACQUIRE)) {
            g_window.tail = false;
            qurt_timer_sleep(400);
        }
        ftt_window_step();
        __atomic_fetch_add(&g_window.finished, 1u, __ATOMIC_RELEASE);
    }
    qurt_thread_exit(0);
}
static void ftt_window_post() {
    ++g_window.posted;
    qurt_sem_up(&g_window.work);
}
static void ftt_window_wait() {
    while (__atomic_load_n(&g_window.finished, __ATOMIC_ACQUIRE) != g_window.posted)
        __asm__ __volatile__("pause(#8)" ::: "memory");
}
// No later layer of the running program reads the chunk mapped at `base`.
extern "C" void ftt_hexagon_chunk_done(const void *base) {
    if (!g_window.active) return;
    ftt_window_set &cur = g_window.sets[g_window.current];
    for (int i = 0; i < cur.n; ++i)
        if (cur.c[i].base == base && base) {
            // The next program is in place already: the helper unmaps this one after the switch, nothing waits for it.
            const ftt_window_set &next = g_window.sets[g_window.current ^ 1];
            bool ready = true;
            for (int k = 0; k < next.n; ++k) ready = ready && __atomic_load_n(&next.c[k].base, __ATOMIC_ACQUIRE);
            if (ready) return;
            __atomic_store_n(&cur.c[i].done, 1u, __ATOMIC_RELEASE);
            ftt_window_post();
            return;
        }
}
// The programs map and unmap their weights themselves: they get the window's mappings.
extern "C" void *__wrap_HAP_mmap(void *addr, int len, int prot, int flags, int fd, long offset) {
    if (g_window.active) {
        ftt_window_set &cur = g_window.sets[g_window.current];
        for (int i = 0; i < cur.n; ++i)
            if (cur.c[i].fd == fd && cur.c[i].len == len && cur.c[i].base) return cur.c[i].base;
    }
    return __real_HAP_mmap(addr, len, prot, flags, fd, offset);
}
static struct { unsigned char *base[16]; int n; } g_window_lent;  // bases handed to the running program
extern "C" int __wrap_HAP_munmap(void *addr, int len) {
    for (int i = 0; i < g_window_lent.n; ++i)
        if (g_window_lent.base[i] == addr) return 0;
    return __real_HAP_munmap(addr, len);
}
// The programs' other buffers stay looked up until ftt_window_release (a lookup and its return cost ~6 us, 12 per program).
extern "C" int __real_HAP_mmap_get(int, void **, uint64 *);
extern "C" int __real_HAP_mmap_put(int);
static struct { int n; struct { int fd; void *base; uint64 physical; } b[256]; } g_window_buffers;
extern "C" int __wrap_HAP_mmap_get(int fd, void **base, uint64 *physical) {
    if (!g_window.active) return __real_HAP_mmap_get(fd, base, physical);
    for (int i = 0; i < g_window_buffers.n; ++i)
        if (g_window_buffers.b[i].fd == fd) {
            *base = g_window_buffers.b[i].base;
            if (physical) *physical = g_window_buffers.b[i].physical;
            return 0;
        }
    uint64 at = 0;
    const int rc = __real_HAP_mmap_get(fd, base, &at);
    if (physical) *physical = at;
    if (rc == 0 && *base && g_window_buffers.n < 256) g_window_buffers.b[g_window_buffers.n++] = {fd, *base, at};
    return rc;
}
extern "C" int __wrap_HAP_mmap_put(int fd) {
    for (int i = 0; i < g_window_buffers.n; ++i)
        if (g_window_buffers.b[i].fd == fd) return 0;
    return __real_HAP_mmap_put(fd);
}
static bool ftt_window_start() {
    if (g_window.running) return true;
    qurt_sem_init_val(&g_window.work, 0);
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, g_window_stack);
    qurt_thread_attr_set_stack_size(&attr, sizeof(g_window_stack));
    qurt_thread_attr_set_priority(&attr, static_cast<unsigned short>(qurt_thread_get_priority(qurt_thread_get_id())));
    g_window.running = qurt_thread_create(&g_window.thread, &attr, ftt_window_worker, nullptr) == QURT_EOK;
    return g_window.running;
}
static void ftt_window_release();
__attribute__((destructor)) static void ftt_window_unload() {
    if (!g_window.running) return;
    ftt_window_release();
    g_window.stop = true;
    qurt_sem_up(&g_window.work);
    int status = 0;
    qurt_thread_join(g_window.thread, &status);
    g_window.running = false;
}
static ftt_window_set g_window_first;  // what the helper maps between two calls: the first program's chunks
// Every mapping of the window away: other requests need the address space, and the host asks for it (a chain of no
// segments) before it unmaps a buffer, whose fd a later one may get.
static void ftt_window_release() {
    if (!g_window.running || !g_window_first.n) return;
    ftt_window_wait();
    for (auto &s : g_window.sets) { for (int i = 0; i < s.n; ++i) ftt_window_unmap(s.c[i]); s.n = 0; }
    for (int i = 0; i < g_window_old.n; ++i) ftt_window_unmap(g_window_old.c[i]);
    g_window_old.n = g_window_first.n = 0;
    for (int i = 0; i < g_window_buffers.n; ++i) __real_HAP_mmap_put(g_window_buffers.b[i].fd);
    g_window_buffers.n = 0;
}
struct ftt_window_chain {  // the window over one chained request
    const unsigned char *in;
    int in_len, next_at = 8;
    unsigned segments;
    bool on;
    ftt_window_chain(const unsigned char *in_, int len, unsigned n, bool reports) : in(in_), in_len(len), segments(n) {
        // Programs that report their chunks, after the first calls: those still lay the weights out, with heap memory.
        static unsigned warm;
        ftt_window_set first;
        first.n = 0;
        if (n > 1 && reports && ++warm > 2) parse(first);
        on = first.n && ftt_window_start();  // weights the host maps itself need no window
        if (!on) {
            ftt_window_release();
            return;
        }
        bool held = g_window_first.n == first.n;
        for (int i = 0; held && i < first.n; ++i)
            held = first.c[i].fd == g_window_first.c[i].fd && first.c[i].len == g_window_first.c[i].len;
        if (held) {
            ftt_window_wait();
            return;
        }
        ftt_window_release();
        g_window_first = first;
        g_window.current = 1;
        g_window.sets[1].n = 0;
        g_window.sets[0] = first;
    }
    void parse(ftt_window_set &s) {
        s.n = 0;
        unsigned count = 0;
        if (next_at + 8 > in_len) return;
        memcpy(&count, in + next_at + 4, 4);
        const int args = next_at + 8;
        if (count == 0 || count > 64 || args + int(16 * count) > in_len) return;
        next_at = args + int(16 * count);
        for (unsigned i = 1; i < count && s.n < 16; ++i) {
            int fd, len;
            memcpy(&fd, in + args + 16 * i, 4);
            memcpy(&len, in + args + 16 * i + 4, 4);
            if (fd >= 0 && len > 0) s.c[s.n++] = {fd, len, nullptr, 0};
        }
    }
    static bool complete(const ftt_window_set &s) {
        for (int i = 0; i < s.n; ++i) if (!s.c[i].base) return false;
        return true;
    }
    static void move_to_old(ftt_window_set &s) {
        for (int i = 0; i < s.n; ++i) if (s.c[i].base) g_window_old.c[g_window_old.n++] = s.c[i];
        s.n = 0;
    }
    void enter(unsigned k) {  // program k is about to run
        if (!on) return;
        ftt_window_wait();
        g_window.active = false;
        move_to_old(g_window.sets[g_window.current]);
        g_window.current ^= 1;
        ftt_window_set &cur = g_window.sets[g_window.current];
        if (!complete(cur)) {  // not enough room while the previous program ran: one program at a time
            for (int i = 0; i < g_window_old.n; ++i) ftt_window_unmap(g_window_old.c[i]);
            g_window_old.n = 0;
            bool ok = true;
            for (int i = 0; i < cur.n; ++i) ok = (cur.c[i].base || ftt_window_map(cur.c[i])) && ok;
            if (!ok) {  // fragmented: map all of it again
                for (int i = 0; i < cur.n; ++i) ftt_window_unmap(cur.c[i]);
                for (int i = 0; i < cur.n; ++i) ftt_window_map(cur.c[i]);
            }
        }
        g_window_lent.n = 0;
        for (int i = 0; i < cur.n; ++i) if (cur.c[i].base) g_window_lent.base[g_window_lent.n++] = cur.c[i].base;
        if (k + 1 < segments) parse(g_window.sets[g_window.current ^ 1]);
        g_window.active = true;
        ftt_window_post();
    }
    ~ftt_window_chain() {  // the helper puts the last mappings away and maps the first program's for the next call
        if (!on) return;
        ftt_window_wait();
        g_window.active = false;
        g_window_lent.n = 0;
        for (auto &s : g_window.sets) move_to_old(s);
        g_window.current = 1;
        g_window.sets[0] = g_window_first;
        for (int i = 0; i < g_window_first.n; ++i) g_window.sets[0].c[i].base = nullptr;
        __atomic_store_n(&g_window.tail, true, __ATOMIC_RELEASE);
        ftt_window_post();
    }
};
#else  // no FastRPC: the caller's pointers are the weights
inline void ftt_window_release() {}
struct ftt_window_chain {
    ftt_window_chain(const unsigned char *, int, unsigned, bool) {}
    void enter(unsigned) {}
};
#endif
