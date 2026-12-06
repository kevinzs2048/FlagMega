# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega's runtime C API (runtime/native/flagmega_rt.h) from Python.

The runtime policies a host program needs (first: the prefill chunk planner) live once, in C, in libflagmega_rt;
FlagMega's own backends call them through this module and the ggml-flagos provider calls them directly, so both run
the same plan. The library: FLAGMEGA_RT_LIBRARY, else runtime/native/libflagmega_rt.so (runtime/native/build.sh).
"""
from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path

API_VERSION = 2
PLAN_MEASURED, PLAN_PADDING, PLAN_LOGITS = 1, 2, 4


class _Program(ctypes.Structure):
    _fields_ = [("rows", ctypes.c_int), ("cost", ctypes.c_double)]


class _Chunk(ctypes.Structure):
    _fields_ = [("program", ctypes.c_int), ("valid", ctypes.c_int64)]


@lru_cache(maxsize=None)
def library():
    path = os.environ.get("FLAGMEGA_RT_LIBRARY") or str(Path(__file__).with_name("native") / "libflagmega_rt.so")
    try:
        lib = ctypes.CDLL(path)
    except OSError as error:
        raise RuntimeError(f"FlagMega runtime library {path} unavailable (build it with runtime/native/build.sh or set "
                           f"FLAGMEGA_RT_LIBRARY): {error}") from None
    lib.fmr_api_version.restype = ctypes.c_int
    if lib.fmr_api_version() != API_VERSION:
        raise RuntimeError(f"{path} implements FlagMega runtime API {lib.fmr_api_version()}, expected {API_VERSION}")
    lib.fmr_plan_prefill.restype = ctypes.c_int
    lib.fmr_plan_prefill.argtypes = (ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int, ctypes.c_double,
                                     ctypes.c_uint, ctypes.c_void_p, ctypes.c_int)
    lib.fmr_kv_set_length.restype = ctypes.c_int
    lib.fmr_kv_set_length.argtypes = (ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                      ctypes.c_void_p)
    return lib


def kv_set_length(length, block_size, block_table):
    """The paged KV cache's position fields after `length` tokens: (seq_lens, slot_mapping) (fmr_kv_set_length)."""
    table = (ctypes.c_int32 * max(1, len(block_table)))(*[int(b) for b in block_table])
    seq_lens, slot = ctypes.c_int32(), ctypes.c_int64()
    if library().fmr_kv_set_length(int(length), int(block_size), table, len(block_table), ctypes.byref(seq_lens),
                                   ctypes.byref(slot)) != 0:
        raise ValueError(f"no KV position {length} in {len(block_table)} blocks of {block_size}")
    return seq_lens.value, slot.value


def plan_prefill(n, room, programs, decode_cost=0.0, *, measured=False, padding=False, logits=False):
    """The calls that run n tokens from an empty prefix with `room` free KV cells: [(program size or None for a
    decode step, valid rows)]. programs: [(rows, cost)]."""
    progs = (_Program * max(1, len(programs)))(*[_Program(int(r), float(c)) for r, c in programs])
    cap = n + 8
    out = (_Chunk * cap)()
    flags = (PLAN_MEASURED if measured else 0) | (PLAN_PADDING if padding else 0) | (PLAN_LOGITS if logits else 0)
    k = library().fmr_plan_prefill(int(n), int(room), progs, len(programs), float(decode_cost), flags, out, cap)
    if k < 0:
        raise ValueError(f"no prefill plan for {n} tokens over {programs}")
    return [(programs[c.program][0] if c.program >= 0 else None, int(c.valid)) for c in out[:k]]
