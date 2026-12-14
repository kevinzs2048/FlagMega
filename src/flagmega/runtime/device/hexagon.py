# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon (cDSP over FastRPC) device family.

A ``HexagonSession`` is one cDSP session running one generated FlagMega
library. Its buffers are rpcmem (dmabuf) allocations mapped into the session;
the host reads and writes them through ordinary CPU tensors over the same
memory, and a launch hands the DSP each argument as (dmabuf fd, offset).
Launches are synchronous, so there are no streams, events or graphs.

The AP side is ``libflagmega_hexagon_host.so`` (FastRPC runner stub plus
rpcmem/dmabuf management, path in ``FLAGMEGA_HEXAGON_HOST_LIBRARY``); the DSP
side is the generated library built with ``HEXAGON_SDK_ROOT`` set, whose
``hexagon_forward_buffers`` entry resolves the descriptors and calls
``flagmega_launch``.
"""

from __future__ import annotations

import ctypes
import os
from pathlib import Path
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ContextManager, Sequence

from flagmega.errors import RuntimeContractError
from flagmega.runtime.device.base import DeviceRuntime

DEFAULT_STACK_BYTES = 0x4000000


@dataclass(frozen=True)
class HexagonBuffer:
    fd: int
    address: int
    nbytes: int

    def tensor(self, dtype=None, shape=None):
        """A CPU tensor over this buffer's memory (no copy)."""
        import torch
        raw = (ctypes.c_ubyte * self.nbytes).from_address(self.address)
        value = torch.frombuffer(raw, dtype=torch.uint8)
        if dtype is not None:
            value = value.view(dtype)
        return value if shape is None else value[:_numel(shape)].reshape(shape)


def _numel(shape) -> int:
    result = 1
    for extent in shape:
        result *= int(extent)
    return result


_HOST = None


def _host_library(path: str | None):
    global _HOST
    if _HOST is None:
        lib_path = path or os.environ.get("FLAGMEGA_HEXAGON_HOST_LIBRARY", "libflagmega_hexagon_host.so")
        host = ctypes.CDLL(lib_path, winmode=0) if os.name == "nt" else ctypes.CDLL(lib_path)
        host.fmh_open.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_int))
        host.fmh_loader_error.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
        host.fmh_alloc.argtypes = (ctypes.c_int, ctypes.c_size_t, ctypes.POINTER(ctypes.c_int),
                                   ctypes.POINTER(ctypes.c_void_p))
        host.fmh_free.argtypes = (ctypes.c_int, ctypes.c_void_p)
        host.fmh_launch.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                                    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_double))
        host.fmh_close.argtypes = (ctypes.c_int,)
        host.fmh_launch_program.argtypes = (ctypes.c_int, ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                            ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                                            ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_double))
        host.fmh_set_host_access.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        host.fmh_import.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t)
        if hasattr(host, "fmh_launch_chain_reply"):
            host.fmh_launch_chain_reply.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint),
                                                    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                                    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                                                    ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_double),
                                                    ctypes.c_char_p, ctypes.c_int)
        if hasattr(host, "fmh_launch_chain"):  # host libraries with chained launches
            host.fmh_launch_chain.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint),
                                              ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                              ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_int),
                                              ctypes.POINTER(ctypes.c_ulonglong), ctypes.POINTER(ctypes.c_double))
        if hasattr(host, "fmh_sync_range"):
            host.fmh_sync_range.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                                            ctypes.c_int)
        if hasattr(host, "fmh_set_delayed"):
            host.fmh_set_delayed.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_int)
        _HOST = host
    return _HOST


class HexagonSession:
    """One cDSP session executing one generated FlagMega library.

    Session 0 is the default cDSP session; sessions 1.. are reserved as
    additional cDSP processes, each with its own ~3.5 GB of mappable memory.
    """

    _open: "dict[int, HexagonSession]" = {}
    _active: "HexagonSession | None" = None

    def __init__(self, library: str, *, session: int = 0, host_library: str | None = None,
                 stack_bytes: int = DEFAULT_STACK_BYTES):
        if session in HexagonSession._open:
            raise RuntimeContractError(f"Hexagon session {session} is already open.")
        self._host = host = _host_library(host_library)
        loader = ctypes.c_int(-1)
        # The DSP loader opens the library through FastRPC with its own working directory: an absolute path.
        library = Path(library).absolute()
        status = host.fmh_open(session, str(library).encode(), stack_bytes, ctypes.byref(loader))
        if status:
            text = ctypes.create_string_buffer(512)
            host.fmh_loader_error(session, text, len(text))
            raise RuntimeContractError(f"Hexagon session {session} could not load {library!r}: status {status}, "
                                       f"loader {loader.value}, {text.value.decode(errors='replace')!r}.")
        self.index = session
        self._buffers: dict[int, HexagonBuffer] = {}
        self._imported: set[int] = set()
        self._w8a8_arenas: list[HexagonBuffer] = []
        self.library = str(library)
        HexagonSession._open[session] = self
        if HexagonSession._active is None:
            HexagonSession._active = self

    def allocate(self, nbytes: int) -> HexagonBuffer:
        fd, address = ctypes.c_int(-1), ctypes.c_void_p()
        status = self._host.fmh_alloc(self.index, int(nbytes), ctypes.byref(fd), ctypes.byref(address))
        if status:
            raise RuntimeContractError(f"Hexagon dmabuf allocation of {nbytes} bytes failed with {status}.")
        buffer = HexagonBuffer(fd.value, int(address.value), int(nbytes))
        self._buffers[buffer.address] = buffer
        return buffer

    def import_buffer(self, buffer: HexagonBuffer) -> HexagonBuffer:
        """Map another session's buffer into this one (one memory, both sessions).
        It is device-only here: its owner session keeps the CPU view and frees it."""
        status = self._host.fmh_import(self.index, buffer.fd, ctypes.c_void_p(buffer.address), buffer.nbytes)
        if status:
            raise RuntimeContractError(f"Hexagon buffer import into session {self.index} failed with {status}.")
        self._imported.add(buffer.address)
        return buffer

    def free(self, buffer: HexagonBuffer) -> None:
        if self._buffers.pop(buffer.address, None) is not None:
            self._host.fmh_free(self.index, ctypes.c_void_p(buffer.address))

    def set_host_access(self, buffer: HexagonBuffer, host: bool | int) -> None:
        """Host buffers are CPU-coherent between launches; device-only ones are
        not synced by launches (the CPU must not touch them until reopened).
        Integer modes (Windows MCDM): 0=none, 1=inout, 2=in-only, 3=out-only."""
        mode = int(host) if isinstance(host, int) and not isinstance(host, bool) else int(bool(host))
        status = self._host.fmh_set_host_access(self.index, ctypes.c_void_p(buffer.address), mode)
        if status:
            raise RuntimeContractError(f"Hexagon buffer access change failed with {status}.")

    def set_delayed(self, buffer: HexagonBuffer, delayed: bool) -> bool:
        """Switch a device-only dmabuf between FASTRPC_MAP_FD (pinned, 0 us/tok Decode)
        and FASTRPC_MAP_FD_DELAYED (on-demand HAP_mmap, frees VA for Prefill W8A8 arenas)."""
        fn = getattr(self._host, "fmh_set_delayed", None)
        if fn is None:
            return False
        status = fn(self.index, ctypes.c_void_p(buffer.address), int(bool(delayed)))
        if status:
            raise RuntimeContractError(f"Hexagon buffer delayed-mmap change failed with {status}.")
        return True

    def sync_range(self, buffer: HexagonBuffer, offset: int, nbytes: int, to_host: bool = False) -> bool:
        """Sync only [offset, offset + nbytes) between host and device when supported by the host library."""
        fn = getattr(self._host, "fmh_sync_range", None)
        if fn is None:
            return False
        status = fn(self.index, ctypes.c_void_p(buffer.address), int(offset), int(nbytes), int(bool(to_host)))
        if status:
            raise RuntimeContractError(f"Hexagon buffer range sync failed with {status}.")
        return True

    def buffer_of(self, address: int) -> tuple[HexagonBuffer, int]:
        """The session buffer containing a host address, and the offset in it."""
        for buffer in self._buffers.values():
            if buffer.address <= address < buffer.address + buffer.nbytes:
                return buffer, address - buffer.address
        raise RuntimeContractError(f"Address {address:#x} is not in a Hexagon session buffer.")

    def launch(self, arguments: Sequence[tuple[HexagonBuffer | None, int]], program: int = 0) -> tuple[int, int, float]:
        """Run the entry (``program`` of a multi-program library) once; returns
        (entry status, DSP microseconds, host microseconds)."""
        count = len(arguments)
        fds = (ctypes.c_int * count)(*(-1 if buffer is None else buffer.fd for buffer, _ in arguments))
        offsets = (ctypes.c_ulonglong * count)(*(int(offset) for _, offset in arguments))
        entry, dsp_us, host_us = ctypes.c_int(-1), ctypes.c_ulonglong(0), ctypes.c_double(0)
        status = self._host.fmh_launch_program(self.index, int(program), count, fds, offsets, ctypes.byref(entry),
                                               ctypes.byref(dsp_us), ctypes.byref(host_us))
        if status:
            raise RuntimeContractError(f"Hexagon launch failed with transport status {status}.")
        return entry.value, int(dsp_us.value), float(host_us.value)

    def launch_chain_reply(self, segments, reply_bytes: int) -> tuple[int, int, float, bytes]:
        """launch_chain returning the whole reply (reply_bytes long, e.g. 16 + a kernel profile table)."""
        segments = list(segments)
        flat = [argument for arguments, _ in segments for argument in arguments]
        programs = (ctypes.c_uint * len(segments))(*(int(word) for _, word in segments))
        counts = (ctypes.c_int * len(segments))(*(len(arguments) for arguments, _ in segments))
        fds = (ctypes.c_int * len(flat))(*(-1 if buffer is None else buffer.fd for buffer, _ in flat))
        offsets = (ctypes.c_ulonglong * len(flat))(*(int(offset) for _, offset in flat))
        entry, dsp_us, host_us = ctypes.c_int(-1), ctypes.c_ulonglong(0), ctypes.c_double(0)
        reply = ctypes.create_string_buffer(reply_bytes)
        status = self._host.fmh_launch_chain_reply(self.index, len(segments), programs, counts, fds, offsets,
                                                   ctypes.byref(entry), ctypes.byref(dsp_us), ctypes.byref(host_us),
                                                   reply, reply_bytes)
        if status:
            raise RuntimeContractError(f"Hexagon chained launch failed with transport status {status}.")
        return entry.value, int(dsp_us.value), float(host_us.value), reply.raw

    def launch_chain(self, segments) -> tuple[int, int, float]:
        """Run several programs of a multi-program library in one call: ``segments``
        is a list of (arguments, program word); returns (entry status, summed DSP
        microseconds, host microseconds)."""
        segments = list(segments)
        n_seg = len(segments)
        cache_key = tuple((int(word), len(args), tuple(((-1 if b is None else b.fd), int(off)) for b, off in args)) for args, word in segments)
        cached = getattr(self, "_chain_cache", None)
        if cached is None:
            cached = {}
            self._chain_cache = cached
        entry_tuple = cached.get(cache_key)
        if entry_tuple is None:
            flat = [argument for arguments, _ in segments for argument in arguments]
            programs = (ctypes.c_uint * n_seg)(*(int(word) for _, word in segments))
            counts = (ctypes.c_int * n_seg)(*(len(arguments) for arguments, _ in segments))
            fds = (ctypes.c_int * len(flat))(*(-1 if buffer is None else buffer.fd for buffer, _ in flat))
            offsets = (ctypes.c_ulonglong * len(flat))(*(int(offset) for _, offset in flat))
            entry_tuple = (programs, counts, fds, offsets)
            if len(cached) >= 16:
                cached.clear()
            cached[cache_key] = entry_tuple
        else:
            programs, counts, fds, offsets = entry_tuple
        entry, dsp_us, host_us = ctypes.c_int(-1), ctypes.c_ulonglong(0), ctypes.c_double(0)
        status = self._host.fmh_launch_chain(self.index, n_seg, programs, counts, fds, offsets,
                                             ctypes.byref(entry), ctypes.byref(dsp_us), ctypes.byref(host_us))
        if status:
            raise RuntimeContractError(f"Hexagon chained launch failed with transport status {status}.")
        return entry.value, int(dsp_us.value), float(host_us.value)

    def register_w8a8_arena(self, total_bytes: int, max_slab_bytes: int = 1536 << 20,
                            bind_program: int | None = None) -> int:
        """Allocate and register up to ``total_bytes`` of device-only dmabuf slabs as the
        session's W8A8 pre-packed weight cache (program 0xFFFE). When ``bind_program`` is set,
        slabs are delayed-mapped only while that DSP program executes so multi-part 1-session
        models can fit 100% packed weights within 32-bit cDSP VA space."""
        remaining = int(total_bytes)
        registered = 0
        prog_word = 0xFFFE | (((int(bind_program) + 1) << 16) if bind_program is not None else 0)
        while remaining > 0 and len(self._w8a8_arenas) < 32:
            slab = min(remaining, int(max_slab_bytes))
            buf = None
            try:
                buf = self.allocate(slab)
                self.set_host_access(buf, False)
                if bind_program is not None:
                    self.set_delayed(buf, True)
                status, _, _ = self.launch([(buf, slab)], prog_word)
                if status != 0:
                    self.free(buf)
                    if status == 92 and max_slab_bytes > (128 << 20):
                        max_slab_bytes = max_slab_bytes // 2
                        continue
                    break
                self._w8a8_arenas.append(buf)
                registered += slab
                remaining -= slab
            except RuntimeContractError:
                if buf is not None:
                    self.free(buf)
                if max_slab_bytes > (128 << 20):
                    max_slab_bytes = max_slab_bytes // 2
                    continue
                break
        return registered

    def close(self) -> None:
        if HexagonSession._open.get(self.index) is self:
            if self._w8a8_arenas:
                try:
                    self.launch([(self._w8a8_arenas[0], 0)], 0xFFFF)
                except Exception:
                    pass
                self._w8a8_arenas.clear()
            self._host.fmh_close(self.index)
            self._buffers.clear()
            del HexagonSession._open[self.index]
            if HexagonSession._active is self:
                HexagonSession._active = next(iter(HexagonSession._open.values()), None)


class HexagonRuntime(DeviceRuntime):
    """Device services for ``hexagon`` device strings; memory comes from the open session."""

    kind = "hexagon"
    supports_graph_capture = False

    def _session(self) -> HexagonSession:
        if HexagonSession._active is None:
            raise RuntimeContractError("No Hexagon session is open.")
        return HexagonSession._active

    def is_available(self) -> bool:
        return HexagonSession._active is not None

    def device_scope(self, device: Any) -> ContextManager:
        return nullcontext()

    def current_device(self) -> Any:
        return "hexagon:0"

    def device_properties(self, device: Any) -> Any:
        raise RuntimeContractError("Hexagon capabilities are declared by the target, not queried.")

    def device_capability(self, device: Any) -> tuple[int, int]:
        raise RuntimeContractError("Hexagon capabilities are declared by the target, not queried.")

    def device_name(self, device: Any = None) -> str:
        return "hexagon-v73"

    def current_stream(self, device: Any = None) -> Any:
        return None

    def default_stream(self, device: Any = None) -> Any:
        return None

    def external_stream(self, handle: int, device: Any = None) -> Any:
        return None

    def new_stream(self, device: Any = None, **kwargs) -> Any:
        return None

    def stream_scope(self, stream: Any) -> ContextManager:
        return nullcontext()

    def stream_handle(self, stream: Any) -> int:
        return 0

    def new_event(self, **kwargs) -> Any:
        raise RuntimeContractError("Hexagon launches are synchronous and have no events.")

    def synchronize(self, device: Any = None) -> None:
        return None

    def is_capturing(self) -> bool:
        return False

    def new_graph(self) -> Any:
        raise RuntimeContractError("Hexagon launches are not captured into graphs.")

    def graph_capture(self, graph: Any, **kwargs) -> ContextManager:
        raise RuntimeContractError("Hexagon launches are not captured into graphs.")

    def empty(self, shape, *, dtype: Any, device: Any) -> Any:
        import torch
        nbytes = max(1, _numel(shape) * torch.empty((), dtype=dtype).element_size())
        return self._session().allocate(nbytes).tensor(dtype, shape)

    def device_address(self, tensor: Any) -> int:
        return tensor.data_ptr()

    def memory_allocated(self, device: Any = None) -> int:
        session = HexagonSession._active
        return 0 if session is None else sum(buffer.nbytes for buffer in session._buffers.values())

    def max_memory_allocated(self, device: Any = None) -> int:
        return self.memory_allocated(device)


__all__ = ["HexagonBuffer", "HexagonRuntime", "HexagonSession"]
