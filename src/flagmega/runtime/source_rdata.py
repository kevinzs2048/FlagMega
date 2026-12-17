# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Load source-composed rdata directly into the unchanged dense device ABI."""
from __future__ import annotations

from bisect import bisect_right
from contextlib import ExitStack
from math import prod
from pathlib import Path
import ctypes
import hashlib
import mmap

from flagmega.errors import ArtifactError
from flagmega.artifacts.source_layout import component_layouts, source_file
from flagmega.runtime.source_rdata_windows import source_transfers


PINNED_SOURCE_LIMIT = 1024 * 1024 * 1024
SOURCE_COPY_CHUNK_BYTES = 8 * 1024 * 1024
CUDA_ERROR_NOT_SUPPORTED = 801


def _contiguous_source_copy(program, layouts, sources, destination_nbytes):
    """Prove a complete byte copy, without inspecting source payloads.

    The normal artifact validator remains responsible for source/program
    integrity. A nonempty map, transform, concat or partial owner needs the
    generic address kernel even if its total size matches a dense tensor.
    """
    shape = tuple(program["shape"])
    concat = tuple(program["concat_shape"])
    axis = program["axis"]
    if (len(layouts) != 1 or not shape
            or any(type(n) is not int or n <= 0 for n in shape)
            or type(axis) is not int or not 0 <= axis < len(concat)
            or any(type(n) is not int or n <= 0 for n in concat)
            or prod(concat) != prod(shape)
            or program["transforms"] not in ([], ())
            or len(program["operands"]) != 1):
        return None
    destination, component_shape, maps = layouts[0]
    if (any(type(n) is not int for n in component_shape)
            or tuple(component_shape) != shape or maps not in ([], ())):
        return None
    count = prod(shape)
    operand = program["operands"][0]
    source, offset = operand["source"], operand["offset"]
    if (any(type(n) is not int for n in
            (destination, destination_nbytes, source, offset, operand["nbytes"], operand["extent"]))
            or not 0 <= source < len(sources)
            or not 0 <= destination <= destination_nbytes - count
            or operand["nbytes"] != count or operand["extent"] != concat[axis]):
        return None
    source_nbytes = sources[source]["nbytes"]
    ranges = program["ranges"]
    if (type(source_nbytes) is not int or not 0 <= offset <= source_nbytes - count
            or len(ranges) != 1 or len(ranges[0]) != 2
            or any(type(n) is not int for n in ranges[0])
            or tuple(ranges[0]) != (destination, count)):
        return None
    # With no maps or transforms, a contiguous reshape preserves the flat
    # index. One full concat operand preserves it in the source as well.
    return source, offset, destination, count


def _copy_source_bytes(pool, source, source_offset, destination, count):
    """Keep the file view alive through each bounded, synchronous H2D copy."""
    for begin in range(0, count, SOURCE_COPY_CHUNK_BYTES):
        size = min(SOURCE_COPY_CHUNK_BYTES, count - begin)
        pool.narrow(0, destination + begin, size).copy_(
            source.narrow(0, source_offset + begin, size), non_blocking=False)


def byte_addresses(program, shape, maps, start, count):
    """Bounded CPU reference for the same byte-address map used on CUDA."""
    import numpy as np
    local = np.arange(start, start + count, dtype=np.int64)
    flat = np.zeros(count, dtype=np.int64)
    valid = np.ones(count, dtype=np.bool_)
    for axis, capacity in enumerate(shape):
        coord = local // prod(shape[axis + 1:]) % capacity
        if axis < len(maps):
            active, stages = maps[axis]
            valid &= coord < active
            for index, block, shards, capacity in stages:
                coord = coord + index * capacity if block == 0 else (coord // block) * (shards * block) + index * block + coord % block
        flat += coord * prod(program["shape"][axis + 1:])
    for transform in program["transforms"]:
        shape = transform["shape"]
        flat = sum((flat // prod(shape[axis + 1:]) % capacity) * transform["source_strides"][axis]
                   for axis, capacity in enumerate(shape))
    concat = program["concat_shape"]
    axis = program["axis"]
    trailing = prod(concat[axis + 1:])
    axis_coord = flat // trailing % concat[axis]
    prefix = np.concatenate(([0], np.cumsum([operand["extent"] for operand in program["operands"]])))
    child = np.searchsorted(prefix, axis_coord, side="right") - 1
    extent = np.diff(prefix)[child]
    address = ((flat // (concat[axis] * trailing)) * extent + axis_coord - prefix[child]) * trailing + flat % trailing
    return child, address, valid


class _ReadonlyRegistrationUnsupported(ArtifactError):
    pass


class _RegisteredFile:
    """Read-only file pages mapped into CUDA, with explicit pin lifetime."""
    def __init__(self, path, offset=0, nbytes=None):
        import numpy as np
        size = Path(path).stat().st_size
        if nbytes is None:
            nbytes = size - offset
        if offset < 0 or offset % mmap.PAGESIZE or nbytes <= 0 or offset + nbytes > size:
            raise ArtifactError("Readonly source registration needs an aligned, nonempty file range.")
        self.offset = offset
        import torch
        # ROCm's torch reports device type "cuda" but ships no libcuda; the HIP
        # host-register API mirrors the CUDA one, so route by build. Mapped
        # (0x02) is required before a device pointer can be taken on either.
        if getattr(torch.version, "hip", None):
            self.driver = ctypes.CDLL("libamdhip64.so")
            register = self.driver.hipHostRegister
            get_pointer = self.driver.hipHostGetDevicePointer
            self._unregister = self.driver.hipHostUnregister
            register_flags = 0x01 | 0x02
        else:
            self.driver = ctypes.CDLL("libcuda.so.1")
            register = self.driver.cuMemHostRegister_v2
            get_pointer = self.driver.cuMemHostGetDevicePointer_v2
            self._unregister = self.driver.cuMemHostUnregister
            register_flags = 0x01 | 0x02 | 0x08
        register.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
        get_pointer.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
        self._unregister.argtypes = (ctypes.c_void_p,)
        self.array = np.memmap(path, dtype=np.uint8, mode="r", offset=offset, shape=(nbytes,))
        self.registered = False
        self.address = int(self.array.ctypes.data)
        result = register(self.address, self.array.nbytes, register_flags)
        if result:
            self.array._mmap.close()
            error = (_ReadonlyRegistrationUnsupported
                     if result == CUDA_ERROR_NOT_SUPPORTED and register_flags & 0x08 else ArtifactError)
            raise error(f"GPU cannot register readonly source pages: driver status {result}.")
        self.registered = True
        pointer = ctypes.c_uint64()
        result = get_pointer(ctypes.byref(pointer), self.address, 0)
        if result or not pointer.value:
            self.close()
            raise ArtifactError(f"GPU cannot map readonly source pages: driver status {result}.")
        self.device_pointer = pointer.value

    def close(self):
        if not self.registered:
            return
        result = self._unregister(self.address)
        self.registered = False
        self.array._mmap.close()
        if result:
            raise ArtifactError(f"GPU cannot unregister readonly source pages: driver status {result}.")


class _MappedBankPointer:
    """Triton pointer protocol for registered host memory's device alias."""

    def __init__(self, owner, dtype):
        self._owner = owner
        self.dtype = dtype

    def data_ptr(self):
        if not self._owner.registered:
            raise ArtifactError("Expert bank mapped pointer has been retired.")
        return self._owner.device_pointer


def _copy_verified_image(path, nbytes, digest, write):
    checksum = hashlib.sha256()
    offset = 0
    chunk = bytearray(min(SOURCE_COPY_CHUNK_BYTES, nbytes))
    with path.open("rb") as source:
        while count := source.readinto(chunk):
            if count > nbytes - offset:
                raise ArtifactError("C3_ASSET_HASH: expert bank image exceeds its verified extent.")
            data = memoryview(chunk)[:count]
            checksum.update(data)
            write(offset, data)
            offset += count
        if offset != nbytes or source.read(1) or checksum.hexdigest() != digest:
            raise ArtifactError("C3_ASSET_HASH: expert bank image size or hash differs from its manifest.")


class _PinnedBankArena:
    """Private CUDA-mapped allocation, published once after a verified fill."""

    def __init__(self, path, nbytes, digest, *, shadow_nbytes=0):
        driver = ctypes.CDLL("libcuda.so.1")
        allocate = driver.cuMemHostAlloc
        allocate.argtypes = (ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint)
        get_pointer = driver.cuMemHostGetDevicePointer_v2
        get_pointer.argtypes = (ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p, ctypes.c_uint)
        self._free = driver.cuMemFreeHost
        self._free.argtypes = (ctypes.c_void_p,)
        host = ctypes.c_void_p()
        # CU_MEMHOSTALLOC_DEVICEMAP. The context retains the allocation until
        # all graph and eager readers have retired.
        result = allocate(ctypes.byref(host), nbytes + shadow_nbytes, 0x02)
        if result:
            raise ArtifactError(f"CUDA cannot allocate the pinned expert arena: driver status {result}.")
        self._host = host
        self.registered = True

        try:
            _copy_verified_image(path, nbytes, digest, self.write)
            pointer = ctypes.c_uint64()
            result = get_pointer(ctypes.byref(pointer), host, 0)
            if result or not pointer.value:
                raise ArtifactError(f"CUDA cannot map the pinned expert arena: driver status {result}.")
            self.device_pointer = pointer.value
        except BaseException:
            self.close()
            raise

    def write(self, offset, data):
        ctypes.memmove(self._host.value + offset, ctypes.addressof(ctypes.c_char.from_buffer(data)), len(data))

    def view(self, offset, count):
        return (ctypes.c_ubyte * count).from_address(self._host.value + offset)

    def close(self):
        if not self.registered:
            return
        result = self._free(self._host)
        if result:
            raise ArtifactError(f"CUDA cannot free the pinned expert arena: driver status {result}.")
        self.registered = False


def _verify_bank_addresses(bank, values):
    from flagmega.ir.bufferization.memory_pool import I64_MAX

    spans = []
    for name, root in bank.roots.items():
        begin = values[name].data_ptr()
        if not 0 < begin <= I64_MAX - root.nbytes or begin % root.alignment:
            raise ArtifactError(f"Expert bank root {name!r} has an unaligned or wrapping device address.")
        spans.append((begin, begin + root.nbytes, name))
    spans.sort()
    for (_, end, left), (begin, _, right) in zip(spans, spans[1:]):
        if begin < end:
            raise ArtifactError(f"Relocated expert bank roots {left!r} and {right!r} overlap.")


def load_expert_bank(artifact, descriptor, bank, *, device, dynamic_cache=False, extra_resident_experts=None,
                     dynamic_slots=None, victim_layers=None):
    """Materialize the verified roots and transfer their mapping owner on success."""
    import torch
    from flagmega.artifacts.source_layout import read_expert_bank_assets

    paths, tables = read_expert_bank_assets(artifact, descriptor, bank)
    values = {}
    mapping = None
    shadows = []
    cache_data = None
    resident_bytes = bank.resident_bytes
    resident_ranges = [(0, 0, resident_bytes)]
    promotions = []
    if extra_resident_experts is not None:
        from flagmega.runtime.expert_cache import extend_resident_experts

        if not dynamic_cache or bank.nvfp4 is None:
            raise ArtifactError("Extra resident experts require the NVFP4 dynamic cache.")
        tables, resident_bytes, resident_ranges, promotions = extend_resident_experts(
            bank.nvfp4, tables, extra_resident_experts,
        )
    with torch.cuda.device(device), ExitStack() as unwind:
        if bank.nvfp4 is not None:
            free, _ = torch.cuda.mem_get_info(device)
            required = resident_bytes - bank.resident_bytes + sum(
                root.nbytes for name, root in bank.roots.items() if name != "cold_mapped_base" or not bank.cold_bytes
            )
            if required > free:
                raise ArtifactError(f"ModelOpt expert bank requires {required} available device bytes, found {free}.")
        if dynamic_cache:
            from flagmega.runtime.expert_cache import cache_tables

            resident = torch.empty(max(resident_bytes, bank.roots["resident_base"].nbytes),
                                   dtype=torch.uint8, device=device)
            values["resident_base"] = resident
            cache_data, shadows = cache_tables(
                bank.nvfp4, tables["expert_offsets"], resident.data_ptr(), bank.cold_bytes,
                extended_descriptors=tables["layer_desc"] if promotions else None,
                dynamic_slots=dynamic_slots, victim_layers=victim_layers,
            )
            slot_bytes = bank.nvfp4.slot_bytes
            shadow_starts = [offset for offset, _ in shadows]
            if shadows or promotions:
                asset = descriptor["roots"]["cold_mapped_base"]
                mapping = _PinnedBankArena(paths["cold_mapped_base"], bank.cold_bytes, asset["sha256"],
                                           shadow_nbytes=len(shadows) * slot_bytes)
                unwind.callback(mapping.close)
        for name, root in bank.roots.items():
            dtype = getattr(torch, root.dtype)
            asset = descriptor["roots"][name]
            if name == "cold_mapped_base":
                if paths[name].stat().st_size != asset["file_nbytes"]:
                    raise ArtifactError("C3_ASSET_HASH: expert bank cold image size differs from its manifest.")
                if bank.cold_bytes:
                    if mapping is not None:
                        values[name] = _MappedBankPointer(mapping, dtype)
                        continue
                    try:
                        mapping = _RegisteredFile(paths[name], nbytes=bank.cold_bytes)
                    except _ReadonlyRegistrationUnsupported:
                        mapping = _PinnedBankArena(paths[name], bank.cold_bytes, asset["sha256"])
                        unwind.callback(mapping.close)
                    else:
                        unwind.callback(mapping.close)
                        if hashlib.sha256(mapping.array).hexdigest() != asset["sha256"]:
                            raise ArtifactError("C3_ASSET_HASH: expert bank cold image hash differs from its manifest.")
                    values[name] = _MappedBankPointer(mapping, dtype)
                    continue
                if asset["sha256"] != hashlib.sha256(b"").hexdigest():
                    raise ArtifactError("C3_ASSET_HASH: empty cold image hash differs from its manifest.")
            value = values.get(name)
            if name == "expert_offsets" and cache_data is not None:
                # Keep the published root shape and append runtime-only cache state.
                storage = torch.frombuffer(bytearray(cache_data), dtype=dtype).to(device=device)
                values[name] = storage[:root.nbytes // 8].reshape(root.shape)
                continue
            if value is None:
                value = torch.empty(root.shape, dtype=dtype, device=device)
            if name == "resident_base":
                def write_resident(offset, data):
                    if shadows:
                        end = offset + len(data)
                        index = bisect_right(shadow_starts, offset - slot_bytes)
                        while index < len(shadows) and shadow_starts[index] < end:
                            start, destination = shadows[index]
                            begin, limit = max(start, offset), min(start + slot_bytes, end)
                            mapping.write(destination + begin - start, data[begin - offset:limit - offset])
                            index += 1
                    value.narrow(0, offset, len(data)).copy_(torch.frombuffer(data, dtype=torch.uint8),
                                                           non_blocking=False)

                starts = [start for start, _, _ in resident_ranges]

                def write(offset, data):
                    index = bisect_right(starts, offset) - 1
                    while data:
                        start, destination, length = resident_ranges[index]
                        size = min(len(data), start + length - offset)
                        write_resident(destination + offset - start, data[:size])
                        offset += size
                        data = data[size:]
                        index += 1

                _copy_verified_image(paths[name], bank.resident_bytes, asset["sha256"], write)
                for source, destination in promotions:
                    data = torch.frombuffer(mapping.view(source, slot_bytes), dtype=torch.uint8)
                    value.narrow(0, destination, slot_bytes).copy_(data, non_blocking=False)
            elif name in tables:
                value.copy_(torch.frombuffer(bytearray(tables[name]), dtype=dtype).reshape(root.shape),
                            non_blocking=False)
            values[name] = value
        _verify_bank_addresses(bank, values)
        unwind.pop_all()
    return values, mapping


def _selected_physical_chunks(chunks, ranges):
    """Intersect verified writer chunks with every selected owner component."""
    merged = []
    for start, count in sorted(ranges):
        end = start + count
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        elif count:
            merged.append((start, end))
    position = 0
    for chunk in chunks:
        begin, end = chunk["offset"], chunk["offset"] + chunk["nbytes"]
        while position < len(merged) and merged[position][1] <= begin:
            position += 1
        current = position
        while current < len(merged) and merged[current][0] < end:
            start, stop = max(begin, merged[current][0]), min(end, merged[current][1])
            if start < stop:
                yield {**chunk, "offset": start, "nbytes": stop - start}
            if merged[current][1] > end:
                break
            current += 1
        position = current


def load_source_rdata(root, index, module, *, chip, device, pool=None, buffer_ids=None):
    """Read only physical chunks; fuse virtual views with the required H2D copy.

    The caller verifies payloads before invoking this loader. CPU is an
    explicitly selected reference target, never a CUDA failure fallback.
    """
    import numpy as np
    import torch
    from flagmega.ir import verify_buffer_plan
    root = Path(root)
    target = torch.device(device)
    size = int(index["segment_nbytes"])
    shared = pool is not None
    if shared:
        if (not isinstance(pool, torch.Tensor) or pool.dtype != torch.uint8
                or tuple(pool.shape) != (size,) or pool.device != target or not pool.is_contiguous()):
            raise ArtifactError("Readonly destination must be a matching contiguous byte pool.")
    else:
        pool = torch.zeros(size, dtype=torch.uint8, device=target)
    entries = {entry["buffer"]: entry for entry in index["entries"]}
    selected = set(entries) if buffer_ids is None else set(buffer_ids)
    if selected - set(entries):
        raise ArtifactError("Readonly selection contains an unknown entry.")
    buffers = verify_buffer_plan(module).buffer_map
    programs = [p for p in index["programs"] if p["buffer"] in selected]
    host = torch.from_file(str(root / index["image"]), shared=False, size=index["nbytes"], dtype=torch.uint8)
    if shared or buffer_ids is not None:
        virtual = {p["buffer"] for p in index["programs"]}
        ranges = ((offset, prod(shape)) for name in selected - virtual
                  for offset, shape, _ in component_layouts(buffers[name], chip))
        chunks = _selected_physical_chunks(index["segment_chunks"][chip], ranges)
    else:
        chunks = index["segment_chunks"][chip]
    for chunk in chunks:
        offset, count = chunk["offset"], chunk["nbytes"]
        if chunk.get("zero"):
            if shared:
                pool.narrow(0, offset, count).zero_()
            continue
        # This view owns no model-sized CPU staging storage. copy_ transfers
        # an already materialized range, bounded by the writer's chunk size.
        pool.narrow(0, offset, count).copy_(host.narrow(0, chip * size + offset, count))
    if target.type == "cpu":
        sources = [np.memmap(source_file(root, source), dtype=np.uint8, mode="r") for source in index["sources"]]
        output = pool.numpy()
        for program in programs:
            for offset, shape, maps in component_layouts(buffers[program["buffer"]], chip):
                for start in range(0, prod(shape), 1024 * 1024):
                    count = min(1024 * 1024, prod(shape) - start)
                    child, addresses, valid = byte_addresses(program, shape, maps, start, count)
                    piece = np.zeros(count, dtype=np.uint8)
                    for i, operand in enumerate(program["operands"]):
                        selected = valid & (child == i)
                        piece[selected] = sources[operand["source"]][operand["offset"] + addresses[selected]]
                    output[offset + start:offset + start + count] = piece
        return pool
    if target.type != "cuda":
        raise ArtifactError(f"Source-composed rdata does not support device {target}.")
    source_views = {}

    def source_view(source):
        if source not in source_views:
            descriptor = index["sources"][source]
            source_views[source] = torch.from_file(
                str(source_file(root, descriptor)), shared=False,
                size=descriptor["nbytes"], dtype=torch.uint8)
        return source_views[source]

    with torch.cuda.device(target):
        for program in programs:
            layouts = list(component_layouts(buffers[program["buffer"]], chip))
            direct = _contiguous_source_copy(program, layouts, index["sources"], size)
            if direct is not None:
                source, offset, destination, count = direct
                _copy_source_bytes(pool, source_view(source), offset, destination, count)
                continue
            from flagmega.runtime.source_rdata_kernel import gather_source_bytes
            shape = tuple(layouts[0][1])
            maps = layouts[0][2]
            stages = tuple(tuple((block, shards, capacity) for _, block, shards, capacity in axis[1]) for axis in maps)
            rows = []
            for _, other_shape, owner_maps in layouts:
                other_stages = tuple(tuple((block, shards, capacity) for _, block, shards, capacity in axis[1]) for axis in owner_maps)
                if tuple(other_shape) != shape or other_stages != stages:
                    raise ArtifactError("Readonly source owner components have incompatible static geometry.")
                rows.append([value for active, stage_list in owner_maps
                             for value in (active, *(stage[0] for stage in stage_list))])
            parameters = torch.tensor(rows or [[]], dtype=torch.int64, device=target)
            offsets = torch.tensor([layout[0] for layout in layouts], dtype=torch.int64, device=target)
            extents = [operand["extent"] for operand in program["operands"]]
            prefix = torch.tensor([0, *np.cumsum(extents).tolist()], dtype=torch.int64, device=target)
            stage_counts = tuple(len(axis) for axis in stages)
            stage_begin = tuple(sum(stage_counts[:axis]) for axis in range(len(stages)))
            flat_stages = tuple(stage for axis in stages for stage in axis)
            transforms = program["transforms"]
            transform_counts = [len(transform["shape"]) for transform in transforms]
            transform_begin = tuple(sum(transform_counts[:i]) for i in range(len(transforms)))
            for transfer in source_transfers(program, layouts, index["sources"], budget=PINNED_SOURCE_LIMIT):
                with ExitStack() as stack:
                    source_bases = []
                    staged_windows = []
                    stack.callback(staged_windows.clear)
                    for window in transfer.windows:
                        length = window.end - window.begin
                        try:
                            mapping = _RegisteredFile(source_file(root, index["sources"][window.source]),
                                                      window.begin, length)
                        except _ReadonlyRegistrationUnsupported:
                            view = source_view(window.source)
                            staged_windows.append(torch.empty(length, dtype=torch.uint8, device=target))
                            _copy_source_bytes(staged_windows[-1], view, window.begin, 0, length)
                            source_bases.append(staged_windows[-1].data_ptr() - window.begin)
                        else:
                            stack.callback(mapping.close)
                            source_bases.append(mapping.device_pointer - mapping.offset)
                    # All transfers finish before registered or staged windows are released,
                    # including when allocation or a later launch raises.
                    stack.callback(torch.cuda.synchronize, target)
                    addresses = torch.tensor([
                        [0 if slot is None else source_bases[slot] + operand["offset"]
                         for operand, slot in zip(program["operands"], row, strict=True)]
                        for row in transfer.window_indices
                    ], dtype=torch.uint64, device=target)
                    gather_source_bytes[((transfer.count + 1023) // 1024, transfer.owner_end - transfer.owner_begin)](
                        pool, addresses, prefix, offsets[transfer.owner_begin:transfer.owner_end],
                        parameters[transfer.owner_begin:transfer.owner_end], transfer.start, transfer.count,
                        SHAPE=shape, GLOBAL_SHAPE=tuple(program["shape"]),
                        LOCAL_STRIDES=tuple(prod(shape[axis + 1:]) for axis in range(len(shape))),
                        GLOBAL_STRIDES=tuple(prod(program["shape"][axis + 1:]) for axis in range(len(shape))),
                        STAGE_COUNTS=stage_counts, STAGE_BEGIN=stage_begin,
                        STAGE_BLOCKS=tuple(stage[0] for stage in flat_stages),
                        STAGE_SHARDS=tuple(stage[1] for stage in flat_stages),
                        STAGE_CAPACITIES=tuple(stage[2] for stage in flat_stages),
                        TRANSFORM_BEGIN=transform_begin,
                        TRANSFORM_END=tuple(begin + count for begin, count in zip(transform_begin, transform_counts)),
                        TRANSFORM_DIMS=tuple(dim for transform in transforms for dim in transform["shape"]),
                        TRANSFORM_OUTPUT_STRIDES=tuple(prod(transform["shape"][axis + 1:])
                                                       for transform in transforms for axis in range(len(transform["shape"]))),
                        TRANSFORM_SOURCE_STRIDES=tuple(stride for transform in transforms for stride in transform["source_strides"]),
                        PARAMS=parameters.shape[1], CONCAT=tuple(program["concat_shape"]), AXIS=program["axis"],
                        OPERANDS=len(extents), UNIFORM=extents[0] if len(set(extents)) == 1 else 0,
                        SEARCH_STEPS=(len(extents) + 1).bit_length(),
                        TRAILING=prod(program["concat_shape"][program["axis"] + 1:]),
                        COMPONENT_NBYTES=prod(shape), BLOCK=1024,
                    )
    return pool
