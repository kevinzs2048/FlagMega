/* Copyright 2026 FlagOS Contributors
 * SPDX-License-Identifier: Apache-2.0
 *
 * DSP side of the hexagon_buffer_runner FastRPC transport (libhexagon_buffer_runner_skel.so). FlagMega builds it
 * with -DHEXAGON_BUFFER_RUNNER only (build.sh); the other macros select experimental variants it does not use.
 * load() dlopens a FlagMega DSP library on a dedicated worker thread with its own stack; invoke_buffers() runs
 * the library's hexagon_forward_buffers(in, in_len, out, out_len, &us) on that thread.
 */
/* Experimental owned DSP library lifetime, independent of model generation.
 * Each remote handle owns one worker, stack and dlopen reference. Successful
 * close joins the worker after dlclose, then releases the stack and context.
 * No process-global library handle and no SDK source modification.
 */
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "HAP_perf.h"
#include "exact_fnv1a32.h"
#ifdef HEXAGON_BUFFER_LOADER_DIAGNOSTIC
#include <stdio.h>
#endif
#include "AEEStdErr.h"
#ifdef HEXAGON_BUFFER_RESIDENT_KV
#include "hexagon_resident_kv.h"
#ifndef HEXAGON_BUFFER_RUNNER
#error Resident KV requires the explicit buffer runner
#endif
#endif
#ifdef HEXAGON_BUFFER_DSP_CACHE
#include "qurt_memory.h"
#endif
#ifdef HEXAGON_BUFFER_RUNNER
#include "hexagon_buffer_runner.h"
#define hexagon_persistent_runner_open hexagon_buffer_runner_open
#define hexagon_persistent_runner_close hexagon_buffer_runner_close
#define hexagon_persistent_runner_load hexagon_buffer_runner_load
#define hexagon_persistent_runner_invoke hexagon_buffer_runner_invoke
#define hexagon_persistent_runner_unload hexagon_buffer_runner_unload
#else
#include "hexagon_persistent_runner.h"
#endif

enum { NO_COMMAND, INVOKE, STOP, INVOKE_BUFFERS };
struct runner {
  struct runner *next;
  remote_handle64 id;
  unsigned references;
  pthread_mutex_t mutex;
  pthread_cond_t condition;
  pthread_t thread;
  void *stack;
  int thread_started;
  int busy;
  int ready;
  int command;
  int loader_result;
  int entry_result;
  char library[512];
  char argument[256];
#ifdef HEXAGON_BUFFER_RUNNER
  // Borrowed only until this synchronous RPC completes. No tensor ownership
  // or model/cache state is transferred to this transport object.
  const unsigned char *input;
  unsigned char *output;
  int input_len, output_len;
  uint64_t kernel_us;
  uint64_t worker_checksum_us, entry_total_us;
  uint32_t input_fnv1a32;
  char loader_error[1024];
#ifdef HEXAGON_BUFFER_RESIDENT_KV
  struct resident_kv kv;
#endif
#endif
};

// Registry protects handle validation and close-vs-invoke lifetime. It owns
// metadata only; each context separately owns its library and worker.
static pthread_mutex_t registry_mutex = PTHREAD_MUTEX_INITIALIZER;
static struct runner *registry;
static remote_handle64 next_id = 1;

// This SDK's DSP C library does not declare POSIX strnlen.
static size_t bounded_length(const char *text, size_t limit) {
  size_t size = 0;
  while (size != limit && text[size]) ++size;
  return size;
}

static struct runner *context(remote_handle64 handle) {
  pthread_mutex_lock(&registry_mutex);
  struct runner *r = registry;
  while (r && r->id != handle) r = r->next;
  if (r) ++r->references;
  pthread_mutex_unlock(&registry_mutex);
  return r;
}

static int finish(struct runner *r, int result) {
  pthread_mutex_lock(&registry_mutex);
  --r->references;
  pthread_mutex_unlock(&registry_mutex);
  return result;
}

#ifdef HEXAGON_BUFFER_RUNNER
static void remember_loader_error(struct runner *r) {
  const char *error = dlerror();
  unsigned i = 0;
  if (error) for (; i < sizeof(r->loader_error)-1 && error[i]; ++i)
    r->loader_error[i] = error[i];
  r->loader_error[i] = 0;
}
#endif

static void *worker(void *value) {
  struct runner *r = value;
  pthread_mutex_lock(&r->mutex);
  void *library = dlopen(r->library, RTLD_NOW);
#ifdef HEXAGON_BUFFER_RUNNER
  if (!library) remember_loader_error(r);
#endif
#ifdef HEXAGON_BUFFER_LOADER_DIAGNOSTIC
  // Opt-in load-only diagnosis. Capture dlerror immediately, before any other
  // loader operation can replace it. No model tensors or weights are logged.
  if (!library) {
    const char *error = r->loader_error;
    FILE *diagnostic = fopen(HEXAGON_BUFFER_LOADER_DIAGNOSTIC, "w");
    if (diagnostic) {
      fprintf(diagnostic, "opened=0\nloader_error=%s\n", error ? error : "none");
      fclose(diagnostic);
    }
  }
#endif
  int (*entry)(int, char **) = library ? (int (*)(int, char **))dlsym(library, "main") : NULL;
#ifdef HEXAGON_BUFFER_RUNNER
  if (library && !entry) remember_loader_error(r);
  int (*buffer_entry)(const unsigned char *, int, unsigned char *, int, uint64_t *) = library ?
    (int (*)(const unsigned char *, int, unsigned char *, int, uint64_t *))dlsym(library, "hexagon_forward_buffers") : NULL;
#endif
  r->loader_result = !library ? 1 : (!entry ? 2 : 0);
  r->ready = 1;
  pthread_cond_broadcast(&r->condition);
  for (;;) {
    while (r->command == NO_COMMAND)
      pthread_cond_wait(&r->condition, &r->mutex);
    if (r->command == STOP) break;
#ifdef HEXAGON_BUFFER_RUNNER
    if (r->command == INVOKE_BUFFERS) {
      // Diagnostic checksum of the bytes the worker actually sees, before
      // any compiled model code runs. Not a cryptographic source seal.
      uint64_t checksum_start = HAP_perf_get_time_us();
      uint32_t hash = qwen_exact_fnv1a32(r->input, (size_t)r->input_len, 2166136261u);
      r->input_fnv1a32 = hash;
      r->worker_checksum_us = HAP_perf_get_time_us() - checksum_start;
      uint64_t entry_start = HAP_perf_get_time_us();
#ifdef HEXAGON_BUFFER_RESIDENT_KV
      r->entry_result = resident_kv_invoke(&r->kv,buffer_entry,r->input,r->input_len,
                                          r->output,r->output_len,&r->kernel_us);
#else
      r->entry_result = buffer_entry ? buffer_entry(r->input, r->input_len, r->output,
                                                   r->output_len, &r->kernel_us) : -2;
#endif
      r->entry_total_us = HAP_perf_get_time_us() - entry_start;
#ifdef HEXAGON_BUFFER_DSP_CACHE
      // Operate only on this RPC's separate output buffer, not model weights,
      // arbitrary heap regions or the entire DSP cache.
      if (!r->entry_result && qurt_mem_cache_clean((qurt_addr_t)r->output,
            (qurt_size_t)r->output_len, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE))
        r->entry_result = -8;
#endif
    } else
#endif
    if (entry) {
      char *argv[] = {r->library, r->argument, NULL};
      r->entry_result = entry(r->argument[0] ? 2 : 1, argv);
    } else {
      r->entry_result = -1;
    }
    r->command = NO_COMMAND;
    r->ready = 1;
    pthread_cond_broadcast(&r->condition);
  }
  // dlclose executes on the same worker that loaded and called the library.
#ifdef HEXAGON_BUFFER_RESIDENT_KV
  resident_kv_release(&r->kv);
#endif
  int close_result = library ? dlclose(library) : 0;
  r->loader_result = close_result ? 3 : 0;
  pthread_mutex_unlock(&r->mutex);
  return NULL;
}

int hexagon_persistent_runner_open(const char *uri, remote_handle64 *handle) {
  (void)uri;
  if (!handle) return AEE_EBADPARM;
  struct runner *r = calloc(1, sizeof(*r));
  if (!r) return AEE_ENOMEMORY;
  if (pthread_mutex_init(&r->mutex, NULL)) { free(r); return AEE_EFAILED; }
  if (pthread_cond_init(&r->condition, NULL)) {
    pthread_mutex_destroy(&r->mutex); free(r); return AEE_EFAILED;
  }
  pthread_mutex_lock(&registry_mutex);
  if (!next_id) {
    pthread_mutex_unlock(&registry_mutex);
    pthread_cond_destroy(&r->condition); pthread_mutex_destroy(&r->mutex); free(r);
    return AEE_ENOMEMORY;
  }
  r->id = next_id++;
  r->next = registry; registry = r;
  pthread_mutex_unlock(&registry_mutex);
  *handle = r->id;
  return AEE_SUCCESS;
}

int hexagon_persistent_runner_load(remote_handle64 handle, const char *library,
                                   unsigned stack_bytes, int *loader_result) {
  struct runner *r = context(handle);
  if (!r) return AEE_EBADPARM;
  if (!library || !loader_result || !library[0] ||
      bounded_length(library, sizeof(r->library)) >= sizeof(r->library) ||
      stack_bytes < 0x40000 || stack_bytes > 0x4000000 || (stack_bytes & 15))
    return finish(r, AEE_EBADPARM);
  *loader_result = -1;
  pthread_mutex_lock(&r->mutex);
  if (r->busy || r->thread_started) {
    pthread_mutex_unlock(&r->mutex); return finish(r, AEE_EBADSTATE);
  }
  r->busy = 1;
  strcpy(r->library, library);
  r->ready = 0; r->command = NO_COMMAND; r->loader_result = 0;
  r->stack = malloc(stack_bytes);
  if (!r->stack) {
    r->busy = 0; pthread_mutex_unlock(&r->mutex); return finish(r, AEE_ENOMEMORY);
  }
  pthread_attr_t attr;
  int initialized = pthread_attr_init(&attr) == 0;
  int failed = !initialized;
  // The board firmware does not export pthread_attr_setstack, despite the
  // SDK header declaring it. Use the pair used by the working SDK runner.
#if defined(__hexagon__)
  if (!failed) failed = pthread_attr_setstackaddr(&attr, r->stack) != 0;
  if (!failed) failed = pthread_attr_setstacksize(&attr, stack_bytes) != 0;
#else
  if (!failed) failed = pthread_attr_setstack(&attr, r->stack, stack_bytes) != 0;
#endif
  if (!failed) failed = pthread_create(&r->thread, &attr, worker, r) != 0;
  if (initialized) pthread_attr_destroy(&attr);
  if (failed) {
    free(r->stack); r->stack = NULL; r->busy = 0;
    pthread_mutex_unlock(&r->mutex); return finish(r, AEE_EFAILED);
  }
  r->thread_started = 1;
  while (!r->ready) pthread_cond_wait(&r->condition, &r->mutex);
  *loader_result = r->loader_result;
  r->busy = 0;
  pthread_mutex_unlock(&r->mutex);
  return finish(r, AEE_SUCCESS);
}

int hexagon_persistent_runner_invoke(remote_handle64 handle, const char *argument,
                                     int *entry_result) {
  struct runner *r = context(handle);
  if (!r) return AEE_EBADPARM;
  if (!argument || !entry_result ||
      bounded_length(argument, sizeof(r->argument)) >= sizeof(r->argument)) return finish(r, AEE_EBADPARM);
  *entry_result = -1;
  pthread_mutex_lock(&r->mutex);
  if (r->busy || !r->thread_started || !r->ready || r->loader_result) {
    pthread_mutex_unlock(&r->mutex); return finish(r, AEE_EBADSTATE);
  }
  r->busy = 1;
  strcpy(r->argument, argument);
  r->ready = 0; r->command = INVOKE;
  pthread_cond_broadcast(&r->condition);
  while (!r->ready) pthread_cond_wait(&r->condition, &r->mutex);
  *entry_result = r->entry_result;
  r->busy = 0;
  pthread_mutex_unlock(&r->mutex);
  return finish(r, AEE_SUCCESS);
}

#ifdef HEXAGON_BUFFER_RUNNER
int hexagon_buffer_runner_get_loader_error(remote_handle64 handle, unsigned char *text, int text_len) {
  struct runner *r = context(handle);
  if (!r) return AEE_EBADPARM;
  if (!text || text_len != sizeof(r->loader_error)) return finish(r, AEE_EBADPARM);
  pthread_mutex_lock(&r->mutex);
  if (r->busy || !r->thread_started || !r->ready) {
    pthread_mutex_unlock(&r->mutex); return finish(r, AEE_EBADSTATE);
  }
  memcpy(text, r->loader_error, sizeof(r->loader_error));
  pthread_mutex_unlock(&r->mutex);
  return finish(r, AEE_SUCCESS);
}

int hexagon_buffer_runner_invoke_buffers(remote_handle64 handle,
    const unsigned char *input, int input_len, unsigned char *output, int output_len,
    unsigned long long *kernel_us, int *entry_result, unsigned int *input_fnv1a32,
    unsigned int *rpc_input_fnv1a32, unsigned long long *rpc_checksum_us,
    unsigned long long *worker_checksum_us, unsigned long long *entry_total_us) {
  struct runner *r = context(handle);
  if (!r) return AEE_EBADPARM;
  if (!input || !output || !kernel_us || !entry_result || !input_fnv1a32 || !rpc_input_fnv1a32 ||
      !rpc_checksum_us || !worker_checksum_us || !entry_total_us || input_len <= 0 || output_len <= 0 ||
      input_len > 0x10000000 || output_len > 0x10000000) return finish(r, AEE_EBADPARM);
  *entry_result = -1; *kernel_us = 0; *input_fnv1a32 = 0; *rpc_input_fnv1a32 = 0;
  *rpc_checksum_us = 0; *worker_checksum_us = 0; *entry_total_us = 0;
  uintptr_t ib = (uintptr_t)input, ob = (uintptr_t)output;
  if ((ib <= ob && ob - ib < (uintptr_t)input_len) ||
      (ob < ib && ib - ob < (uintptr_t)output_len)) return finish(r, AEE_EBADPARM);
  pthread_mutex_lock(&r->mutex);
  if (r->busy || !r->thread_started || !r->ready || r->loader_result) {
    pthread_mutex_unlock(&r->mutex); return finish(r, AEE_EBADSTATE);
  }
#ifdef HEXAGON_BUFFER_DSP_CACHE
  if (qurt_mem_cache_clean((qurt_addr_t)input,(qurt_size_t)input_len,
                          QURT_MEM_CACHE_INVALIDATE,QURT_MEM_DCACHE)) {
    pthread_mutex_unlock(&r->mutex); return finish(r,AEE_EFAILED);
  }
#endif
  uint64_t checksum_start = HAP_perf_get_time_us();
  uint32_t rpc_hash = qwen_exact_fnv1a32(input, (size_t)input_len, 2166136261u);
  *rpc_input_fnv1a32 = rpc_hash;
  *rpc_checksum_us = HAP_perf_get_time_us() - checksum_start;
  r->busy = 1; r->ready = 0; r->command = INVOKE_BUFFERS;
  r->input = input; r->input_len = input_len; r->output = output; r->output_len = output_len;
  r->kernel_us = 0;
  pthread_cond_broadcast(&r->condition);
  while (!r->ready) pthread_cond_wait(&r->condition, &r->mutex);
  *entry_result = r->entry_result; *kernel_us = r->kernel_us; *input_fnv1a32 = r->input_fnv1a32;
  *worker_checksum_us = r->worker_checksum_us; *entry_total_us = r->entry_total_us;
  r->input = NULL; r->output = NULL; r->input_len = 0; r->output_len = 0;
  r->busy = 0;
  pthread_mutex_unlock(&r->mutex);
  return finish(r, AEE_SUCCESS);
}
#endif

int hexagon_persistent_runner_unload(remote_handle64 handle, int *loader_result) {
  struct runner *r = context(handle);
  if (!r) return AEE_EBADPARM;
  if (!loader_result) return finish(r, AEE_EBADPARM);
  *loader_result = -1;
  pthread_mutex_lock(&r->mutex);
  if (r->busy || !r->thread_started) {
    pthread_mutex_unlock(&r->mutex); return finish(r, AEE_EBADSTATE);
  }
  r->busy = 1; r->command = STOP;
  pthread_cond_broadcast(&r->condition);
  pthread_mutex_unlock(&r->mutex);
  if (pthread_join(r->thread, NULL)) return finish(r, AEE_EFAILED);
  pthread_mutex_lock(&r->mutex);
  *loader_result = r->loader_result;
  free(r->stack); r->stack = NULL;
  r->thread_started = 0; r->ready = 0; r->command = NO_COMMAND; r->busy = 0;
  pthread_mutex_unlock(&r->mutex);
  return finish(r, AEE_SUCCESS);
}

int hexagon_persistent_runner_close(remote_handle64 handle) {
  pthread_mutex_lock(&registry_mutex);
  struct runner **link = &registry;
  while (*link && (*link)->id != handle) link = &(*link)->next;
  struct runner *r = *link;
  if (!r || r->references) {
    pthread_mutex_unlock(&registry_mutex);
    return r ? AEE_EBADSTATE : AEE_EBADPARM;
  }
  // Remove before releasing the registry lock: new calls cannot acquire it.
  *link = r->next;
  pthread_mutex_unlock(&registry_mutex);
  pthread_mutex_lock(&r->mutex);
  r->busy = 1;
  if (r->thread_started) {
    r->command = STOP;
    pthread_cond_broadcast(&r->condition);
  }
  pthread_mutex_unlock(&r->mutex);
  // Never release a stack while its worker could still be running.
  if (r->thread_started && pthread_join(r->thread, NULL)) return AEE_EFAILED;
  int result = r->loader_result ? AEE_EFAILED : AEE_SUCCESS;
  free(r->stack);
  pthread_cond_destroy(&r->condition);
  pthread_mutex_destroy(&r->mutex);
  free(r);
  return result;
}
