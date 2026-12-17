/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * AP-side helper for FlagMega's Hexagon device runtime (aarch64 Linux).
 *
 * A session is one cDSP process (unsigned PD) running one generated FlagMega
 * library through the hexagon_buffer_runner transport. Session 0 is the
 * default cDSP session; further sessions are reserved with
 * FASTRPC_RESERVE_NEW_SESSION, because one session can map at most ~3.5 GB.
 *
 * Buffers are dmabuf allocations from the system DMA heap (64-bit length:
 * one buffer may exceed 2 GB, which rpcmem_alloc cannot), CPU-mapped and
 * mapped into their session with fastrpc_mmap; a launch passes each argument as (fd, byte offset) and the
 * DSP entry resolves it with HAP_mmap_get. CPU accesses happen between
 * DMA_BUF_SYNC_START and DMA_BUF_SYNC_END: a host buffer stays CPU-open except
 * during a launch of its session, which closes (flushes) the session's host
 * buffers before the call and reopens (invalidates) them afterwards. A buffer
 * set device-only (fmh_set_host_access) is closed once and skipped by
 * launches: the weights, scratch pools and states, which the CPU does not
 * touch between launches, cost no cache maintenance per token.
 */
#include <errno.h>
#include <fcntl.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "hexagon_buffer_runner.h"
#include "remote.h"

#define FMH_CDSP 3
#define FMH_MAX_SESSIONS 16
#define FMH_MAX_BUFFERS 256
#define FMH_MAX_ARGUMENTS 64

typedef struct {
    void *address;
    int fd;
    size_t bytes;
    int host;     /* CPU-open between launches */
    int imported; /* another session's buffer, mapped here too: unmap only */
} fmh_buffer;

typedef struct {
    int open;
    int domain; /* effective domain id used by fastrpc_mmap */
    remote_handle64 handle;
    fmh_buffer buffers[FMH_MAX_BUFFERS];
    int buffer_count;
} fmh_session;

static fmh_session g_sessions[FMH_MAX_SESSIONS];
static int g_heap = -1;

/* Optional CPU PM QoS request held while any session is open (FLAGMEGA_HEXAGON_CPU_LATENCY_US: the
 * tolerated CPU wake-up latency in microseconds, e.g. 0). A launch sleeps on the DSP for tens of ms; from a
 * deep idle state the CPU wakes ~1 ms late per launch (QCS9075). Unset: no request. */
static int g_qos_fd = -1;
static void qos_hold(void) {
    const char *value = getenv("FLAGMEGA_HEXAGON_CPU_LATENCY_US");
    if (g_qos_fd >= 0 || !value || !*value) return;
    int fd = open("/dev/cpu_dma_latency", O_WRONLY | O_CLOEXEC);
    if (fd < 0) return;
    int32_t us = (int32_t)strtol(value, NULL, 10);
    if (write(fd, &us, sizeof(us)) != (ssize_t)sizeof(us)) { close(fd); return; }
    g_qos_fd = fd;
}
static void qos_release_if_idle(void) {
    for (int i = 0; i < FMH_MAX_SESSIONS; ++i)
        if (g_sessions[i].open) return;
    if (g_qos_fd >= 0) close(g_qos_fd);
    g_qos_fd = -1;
}

static int sync_buffer(int fd, int end) {
    struct dma_buf_sync sync = {.flags = (end ? DMA_BUF_SYNC_END : DMA_BUF_SYNC_START) | DMA_BUF_SYNC_RW};
    for (int attempt = 0; attempt < 8; ++attempt) {
        if (!ioctl(fd, DMA_BUF_IOCTL_SYNC, &sync)) return 0;
        if (errno != EINTR && errno != EAGAIN) break;
    }
    return -errno;
}

static fmh_session *session_at(int index) {
    if (index < 0 || index >= FMH_MAX_SESSIONS || !g_sessions[index].open) return NULL;
    return &g_sessions[index];
}

/* Open session `index` and load `library` into it. */
int fmh_open(int index, const char *library, unsigned int stack_bytes, int *loader_result) {
    if (index < 0 || index >= FMH_MAX_SESSIONS || g_sessions[index].open) return -1;
    fmh_session *s = &g_sessions[index];
    char uri[512];
    int domain = FMH_CDSP;
    /* Sessions from FLAGMEGA_HEXAGON_CDSP1_FROM on run on the second cDSP (cdsp1) of SoCs that have one. */
    const char *cdsp1_from = getenv("FLAGMEGA_HEXAGON_CDSP1_FROM");
    const int on_cdsp1 = cdsp1_from && *cdsp1_from && index >= atoi(cdsp1_from);
    if (index == 0 && !on_cdsp1) {
        snprintf(uri, sizeof(uri), "%s&_dom=cdsp", hexagon_buffer_runner_URI);
    } else {
        char name[8];
        snprintf(name, sizeof(name), "%s", on_cdsp1 ? "cdsp1" : "cdsp");
        char session_name[32];
        snprintf(session_name, sizeof(session_name), "flagmega%d", index);
        remote_rpc_reserve_new_session_t reserve = {0};
        reserve.domain_name = name;
        reserve.domain_name_len = (uint32_t)strlen(name);
        reserve.session_name = session_name;
        reserve.session_name_len = (uint32_t)strlen(session_name);
        int rc = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, &reserve, sizeof(reserve));
        if (rc) return rc;
        domain = (int)reserve.effective_domain_id;
        remote_rpc_get_uri_t get = {0};
        char module_uri[] = hexagon_buffer_runner_URI;
        get.domain_name = name;
        get.domain_name_len = (uint32_t)strlen(name);
        get.session_id = reserve.session_id;
        get.module_uri = module_uri;
        get.module_uri_len = (uint32_t)strlen(module_uri);
        get.uri = uri;
        get.uri_len = sizeof(uri);
        rc = remote_session_control(FASTRPC_GET_URI, &get, sizeof(get));
        if (rc) return rc;
    }
    struct remote_rpc_control_unsigned_module pd = {.domain = domain, .enable = 1};
    int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &pd, sizeof(pd));
    if (rc) return rc;
    rc = hexagon_buffer_runner_open(uri, &s->handle);
    if (rc) return rc;
    int loader = -1;
    rc = hexagon_buffer_runner_load(s->handle, library, stack_bytes, &loader);
    *loader_result = loader;
    if (rc || loader) {
        hexagon_buffer_runner_close(s->handle);
        return rc ? rc : -2;
    }
    s->domain = domain;
    s->buffer_count = 0;
    s->open = 1;
    qos_hold();
    return 0;
}

int fmh_loader_error(int index, char *text, int capacity) {
    if (index < 0 || index >= FMH_MAX_SESSIONS || !g_sessions[index].handle || capacity <= 0) return -1;
    memset(text, 0, (size_t)capacity);
    return hexagon_buffer_runner_get_loader_error(g_sessions[index].handle, (uint8 *)text, capacity - 1);
}

/* Allocate from the system DMA heap, CPU-map, map into the session and open
 * for CPU access. */
int fmh_alloc(int index, size_t bytes, int *fd_out, void **address_out) {
    fmh_session *s = session_at(index);
    if (!s || s->buffer_count >= FMH_MAX_BUFFERS || bytes == 0) return -1;
    if (g_heap < 0) g_heap = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    if (g_heap < 0) return -errno;
    struct dma_heap_allocation_data request = {.len = bytes, .fd_flags = O_RDWR | O_CLOEXEC};
    if (ioctl(g_heap, DMA_HEAP_IOCTL_ALLOC, &request)) return -errno;
    int fd = (int)request.fd;
    void *address = mmap(NULL, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) { int rc = -errno; close(fd); return rc; }
    int rc = fastrpc_mmap(s->domain, fd, address, 0, bytes, FASTRPC_MAP_FD);
    if (!rc) rc = sync_buffer(fd, 0);
    if (rc) {
        fastrpc_munmap(s->domain, fd, address, bytes);
        munmap(address, bytes);
        close(fd);
        return rc;
    }
    s->buffers[s->buffer_count++] = (fmh_buffer){address, fd, bytes, 1, 0};
    *fd_out = fd;
    *address_out = address;
    return 0;
}

int fmh_free(int index, void *address) {
    fmh_session *s = session_at(index);
    if (!s) return -1;
    for (int i = 0; i < s->buffer_count; ++i) {
        if (s->buffers[i].address != address) continue;
        fmh_buffer buffer = s->buffers[i];
        s->buffers[i] = s->buffers[--s->buffer_count];
        if (buffer.host && !buffer.imported) sync_buffer(buffer.fd, 1);
        int rc = fastrpc_munmap(s->domain, buffer.fd, buffer.address, buffer.bytes);
        if (!buffer.imported) {
            munmap(buffer.address, buffer.bytes);
            close(buffer.fd);
        }
        return rc;
    }
    return -1;
}

/* Map a buffer of another session (same process) into session `index` too:
 * both sessions' launches then see one memory (state shared by a decode and
 * a prefill library). It stays device-only here; its owner keeps the CPU
 * view and frees it. */
int fmh_import(int index, int fd, void *address, size_t bytes) {
    fmh_session *s = session_at(index);
    if (!s || s->buffer_count >= FMH_MAX_BUFFERS) return -1;
    int rc = fastrpc_mmap(s->domain, fd, address, 0, bytes, FASTRPC_MAP_FD);
    if (rc) return rc;
    s->buffers[s->buffer_count++] = (fmh_buffer){address, fd, bytes, 0, 1};
    return 0;
}

/* host = 1: CPU-open between launches (synced around each launch);
 * host = 0: device-only (closed now, untouched by launches). */
int fmh_set_host_access(int index, void *address, int host) {
    fmh_session *s = session_at(index);
    if (!s) return -1;
    for (int i = 0; i < s->buffer_count; ++i) {
        fmh_buffer *buffer = &s->buffers[i];
        if (buffer->address != address) continue;
        if (buffer->imported || buffer->host == !!host) return 0;
        int rc = sync_buffer(buffer->fd, host ? 0 : 1);
        if (!rc) buffer->host = !!host;
        return rc;
    }
    return -1;
}

static double now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e6 + t.tv_nsec * 1e-3;
}

/* Launch the library entry of session `index`. Arguments are (fd, offset);
 * fd < 0 passes a null pointer. Request: u32 count, then count x {i32 fd,
 * u32 0, u64 offset}. Reply: i32 entry status, u32 0, u64 entry microseconds. */
int fmh_launch_program(int index, unsigned program, int count, const int *fds, const unsigned long long *offsets,
                       int *entry_status, unsigned long long *dsp_us, double *host_us);

int fmh_launch(int index, int count, const int *fds, const unsigned long long *offsets, int *entry_status,
               unsigned long long *dsp_us, double *host_us) {
    return fmh_launch_program(index, 0, count, fds, offsets, entry_status, dsp_us, host_us);
}

/* `program` selects the program of a multi-program library (the reserved
 * u32 of the first argument descriptor). */
int fmh_launch_program(int index, unsigned program, int count, const int *fds, const unsigned long long *offsets,
                       int *entry_status, unsigned long long *dsp_us, double *host_us) {
    fmh_session *s = session_at(index);
    if (!s || count < 0 || count > FMH_MAX_ARGUMENTS) return -1;
    unsigned char request[4 + FMH_MAX_ARGUMENTS * 16], reply[16];
    uint32_t n = (uint32_t)count;
    memcpy(request, &n, 4);
    for (int i = 0; i < count; ++i) {
        int32_t fd = fds[i];
        uint32_t reserved = i == 0 ? program : 0;
        uint64_t offset = offsets[i];
        memcpy(request + 4 + 16 * i, &fd, 4);
        memcpy(request + 8 + 16 * i, &reserved, 4);
        memcpy(request + 12 + 16 * i, &offset, 8);
    }
    for (int i = 0; i < s->buffer_count; ++i)
        if (s->buffers[i].host) sync_buffer(s->buffers[i].fd, 1);
    double t0 = now_us();
    uint64 kernel_us = 0, a = 0, b = 0, c = 0;
    unsigned int x = 0, y = 0;
    int entry = -1;
    int rc = hexagon_buffer_runner_invoke_buffers(s->handle, request, 4 + 16 * count, reply, sizeof(reply),
                                                  &kernel_us, &entry, &x, &y, &a, &b, &c);
    double t1 = now_us();
    for (int i = 0; i < s->buffer_count; ++i)
        if (s->buffers[i].host) sync_buffer(s->buffers[i].fd, 0);
    if (rc) return rc;
    if (entry) return entry;
    int32_t status;
    uint64_t us;
    memcpy(&status, reply, 4);
    memcpy(&us, reply + 8, 8);
    *entry_status = status;
    *dsp_us = us;
    *host_us = t1 - t0;
    return 0;
}

/* Several programs of a multi-program library in one call (the library's
 * chained request, magic 0xC4A1C4A1): segment i runs programs[i] on counts[i]
 * arguments, taken in order from fds/offsets. One cache sync of the host
 * buffers around the whole chain; the reply is the first failing segment's
 * or the last one's, with the summed entry microseconds. */
int fmh_launch_chain_reply(int index, int segments, const unsigned *programs, const int *counts, const int *fds,
                           const unsigned long long *offsets, int *entry_status, unsigned long long *dsp_us,
                           double *host_us, unsigned char *reply_out, int reply_len);
int fmh_launch_chain(int index, int segments, const unsigned *programs, const int *counts, const int *fds,
                     const unsigned long long *offsets, int *entry_status, unsigned long long *dsp_us,
                     double *host_us) {
    return fmh_launch_chain_reply(index, segments, programs, counts, fds, offsets, entry_status, dsp_us, host_us,
                                  NULL, 0);
}

/* fmh_launch_chain with the whole reply (status, entry microseconds, then what the library appends, e.g. a
 * kernel profile) copied to reply_out when reply_len > 16. */
int fmh_launch_chain_reply(int index, int segments, const unsigned *programs, const int *counts, const int *fds,
                           const unsigned long long *offsets, int *entry_status, unsigned long long *dsp_us,
                           double *host_us, unsigned char *reply_out, int reply_len) {
    fmh_session *s = session_at(index);
    if (!s || segments <= 0 || segments > 16 || reply_len > 16384) return -1;
    unsigned char request[8 + 16 * (8 + FMH_MAX_ARGUMENTS * 16)], reply_buf[16384];
    unsigned char *reply = reply_buf;
    const int reply_size = reply_len > 16 ? reply_len : 16;
    uint32_t magic = 0xC4A1C4A1u, n = (uint32_t)segments;
    memcpy(request, &magic, 4);
    memcpy(request + 4, &n, 4);
    int at = 8, argument = 0;
    for (int segment = 0; segment < segments; ++segment) {
        if (counts[segment] <= 0 || counts[segment] > FMH_MAX_ARGUMENTS) return -1;
        uint32_t word = programs[segment], count = (uint32_t)counts[segment];
        memcpy(request + at, &word, 4);
        memcpy(request + at + 4, &count, 4);
        at += 8;
        for (int i = 0; i < counts[segment]; ++i, ++argument) {
            int32_t fd = fds[argument];
            uint32_t reserved = 0;
            uint64_t offset = offsets[argument];
            memcpy(request + at, &fd, 4);
            memcpy(request + at + 4, &reserved, 4);
            memcpy(request + at + 8, &offset, 8);
            at += 16;
        }
    }
    for (int i = 0; i < s->buffer_count; ++i)
        if (s->buffers[i].host) sync_buffer(s->buffers[i].fd, 1);
    double t0 = now_us();
    uint64 kernel_us = 0, a = 0, b = 0, c = 0;
    unsigned int x = 0, y = 0;
    int entry = -1;
    int rc = hexagon_buffer_runner_invoke_buffers(s->handle, request, at, reply, reply_size,
                                                  &kernel_us, &entry, &x, &y, &a, &b, &c);
    if (reply_out && reply_len > 16) memcpy(reply_out, reply, (size_t)reply_len);
    double t1 = now_us();
    for (int i = 0; i < s->buffer_count; ++i)
        if (s->buffers[i].host) sync_buffer(s->buffers[i].fd, 0);
    if (rc) return rc;
    if (entry) return entry;
    int32_t status;
    uint64_t us;
    memcpy(&status, reply, 4);
    memcpy(&us, reply + 8, 8);
    *entry_status = status;
    *dsp_us = us;
    *host_us = t1 - t0;
    return 0;
}

int fmh_close(int index) {
    fmh_session *s = session_at(index);
    if (!s) return 0;
    while (s->buffer_count) fmh_free(index, s->buffers[s->buffer_count - 1].address);
    int loader = 0;
    hexagon_buffer_runner_unload(s->handle, &loader);
    hexagon_buffer_runner_close(s->handle);
    s->open = 0;
    qos_release_if_idle();
    return 0;
}
