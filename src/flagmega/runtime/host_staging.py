# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Stateful batch-one decode with artifact-backed host lookup tables."""

from bisect import bisect_right
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import mmap
from math import prod
from operator import is_
import os
from typing import Any

from flagmega.runtime._device_backend import (
    device_graph_cls, device_graph_ctx, device_namespace, is_capturing, make_event, stream_handle,
)
from flagmega.artifacts.host_staging import (
    resolve_legacy_host_staging,
    verify_host_staging_abi,
    verify_host_staging_payload,
)
from flagmega.artifacts.manifest import resolve_artifact_path
from flagmega.errors import ArtifactError, IRSchemaError, RuntimeContractError
from flagmega.ir import logical_type
from flagmega.ir.ops.nn.attention._paged_attention_state import (
    create_paged_attention_state,
    paged_attention_state_config_from_type,
)
from flagmega.runtime.host_fp8 import dequantize_q8_0_rows, dequantize_row
from flagmega.runtime.lifecycle import RuntimeState
from flagmega.runtime.module import (
    GeneratedTirCallGraphModule, GatedDeltaNetState, _allocate_tensor,
    _bind_ref_buffers, _is_host_staged_decode_entry, _paged_state_values, _runtime_tensor_shape, _torch, _torch_dtype,
)


from flagmega.runtime.prepared import PreparedKernel, _BASE_PREPARED_LAUNCH


def ngram_rows(token, context, *, eos, multipliers, sizes, offsets, heads_per_ngram):
    """Return global row numbers using signed int64 hash arithmetic and EOS padding."""
    sign_bit = 1 << 63
    mask = (1 << 64) - 1
    mixed = token * multipliers[0]
    rows = []
    boundary = False
    for position, previous in enumerate(reversed(context), start=1):
        boundary = boundary or previous == eos
        mixed ^= (eos if boundary else previous) * multipliers[position]
        # Truncating after XOR preserves the low 64 bits of each product.
        signed = ((mixed + sign_bit) & mask) - sign_bit
        begin = (position - 1) * heads_per_ngram
        end = begin + heads_per_ngram
        rows.extend([signed % sizes[i] + offsets[i] for i in range(begin, end)])
    return rows


class ArtifactHostLookupTable:
    """Gather packed rows into a reusable CPU tensor."""

    _CACHE_ROWS = 65536

    def __init__(self, sources, descriptor, *, eos, heads_per_ngram):
        torch = _torch()
        self._descriptor = descriptor
        self._eos = eos
        self._heads_per_ngram = heads_per_ngram
        self._sources = sources
        self._shards = shards = descriptor["shards"]
        self._shard_ends = tuple(shard["row_end"] for shard in shards)
        self._row_bytes = descriptor["row_bytes"]
        self._multipliers = tuple(descriptor["multipliers"])
        self._sizes = tuple(descriptor["sizes"])
        self._offsets = tuple(descriptor["offsets"])
        self._host = torch.empty(descriptor["host_shape"], dtype=getattr(torch, descriptor["host_dtype"]), device="cpu")
        self._host_bytes = memoryview(self._host.view(torch.uint8).numpy()).cast("B")
        self._files = {}
        self._q8_0 = descriptor.get("encoding") == "q8_0"
        # The staging ABI can flatten all heads into a single activation row.
        self._out_row_bytes = self._host_bytes.nbytes // len(self._sizes) if self._q8_0 else 0
        self._cache = OrderedDict()
        self._cached_row = lru_cache(maxsize=self._CACHE_ROWS)(self._read_row)
        for path in dict.fromkeys(sources[shard["source"]] for shard in shards):
            try:
                self._map_source(path)
            except (OSError, ValueError):
                # Keep source I/O errors at the gather boundary and retry there.
                pass

    def _map_source(self, path):
        with open(path, "rb") as source:
            mapping = mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ)
        if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_RANDOM") and len(mapping) >= 1 << 20:
            try:
                # A decode step touches hash-selected rows far apart in the file.
                mapping.madvise(mmap.MADV_RANDOM)
            except OSError:
                pass
        view = memoryview(mapping)
        self._files[path] = mapping, view
        return mapping, view

    def gather(self, token, context):
        self.gather_into(token, context, self._host_bytes)
        return self._host

    def gather_into(self, token, context, out_bytes):
        """Copy mapped rows into an existing writable byte buffer."""
        rows = ngram_rows(
            token, context, eos=self._eos, multipliers=self._multipliers, sizes=self._sizes,
            offsets=self._offsets, heads_per_ngram=self._heads_per_ngram,
        )
        if self._q8_0:
            self._gather_q8_rows(rows, out_bytes)
            return
        for head, row in enumerate(rows):
            payload = self._cached_row(row)
            start = head * len(payload)
            out_bytes[start:start + len(payload)] = payload

    def _row_location(self, row):
        index = bisect_right(self._shard_ends, row)
        shard = self._shards[index]
        local_row = row - (self._shard_ends[index - 1] if index else 0)
        return shard, local_row

    def _gather_q8_rows(self, rows, out_bytes):
        cached = self._cache
        payloads = [cached.get(row) for row in rows]
        missing = dict.fromkeys(row for row, payload in zip(rows, payloads) if payload is None)
        stride = self._out_row_bytes
        if missing:
            packed = bytearray(len(missing) * self._row_bytes)
            for i, row in enumerate(missing):
                shard, local = self._row_location(row)
                start = i * self._row_bytes
                with self._read(shard, local * self._row_bytes, self._row_bytes) as payload:
                    packed[start:start + self._row_bytes] = payload
            decoded = dequantize_q8_0_rows(packed, len(missing), self._descriptor["host_dtype"])
            for i, row in enumerate(missing):
                start = i * stride
                missing[row] = decoded[start:start + stride]
            cached.update(missing)
            while len(cached) > self._CACHE_ROWS:
                cached.popitem(last=False)
        for head, (row, payload) in enumerate(zip(rows, payloads)):
            start = head * stride
            out_bytes[start:start + stride] = missing[row] if payload is None else payload

    def _read_row(self, row):
        shard, local_row = self._row_location(row)
        with self._read(shard, local_row * self._row_bytes, self._row_bytes) as payload:
            scale = shard.get("weight_scale")
            if scale is None:
                return bytes(payload)
            with self._read(scale, local_row * 4 if scale["per_row"] else 0, 4) as weight_scale:
                return dequantize_row(payload, weight_scale, self._descriptor["host_dtype"])

    def _read(self, span, relative, nbytes):
        path = self._sources[span["source"]]
        try:
            mapped = self._files.get(path)
            if mapped is None:
                mapped = self._map_source(path)
            _, source = mapped
        except (OSError, ValueError) as error:
            raise RuntimeContractError(f"Cannot read host staging row from {path}: {error}.") from error
        start = span["offset"] + relative
        if start + nbytes > len(source):
            raise RuntimeContractError(f"Short host staging row read from {path}.")
        return source[start:start + nbytes]

    def close(self):
        self._cache.clear()
        self._cached_row.cache_clear()
        self._host_bytes.release()
        for mapping, view in self._files.values():
            view.release()
            mapping.close()
        self._files.clear()


class ArtifactHostTokenEmbedding:
    """Keep the vocabulary in host memory and stage one decoded row per step."""

    def __init__(self, path, descriptor, vocab_size, *, pin_memory):
        torch = _torch()
        width = descriptor["host_shape"][1]
        q8_0 = descriptor.get("encoding") == "q8_0"
        host_dtype = descriptor.get("host_dtype", "bfloat16")
        dtype = getattr(torch, host_dtype)
        self._row_bytes = width * dtype.itemsize
        self._weight = torch.empty((vocab_size, width), dtype=dtype, device="cpu",
                                   pin_memory=pin_memory and not q8_0)
        self._bytes = memoryview(self._weight.view(torch.uint8).numpy()).cast("B")
        self._padding_idx = descriptor["padding_idx"]
        self._zeros = bytes(width * dtype.itemsize)
        try:
            with open(path, "rb") as source:
                source.seek(descriptor["offset"])
                if q8_0:
                    packed_stride = descriptor["row_bytes"]
                    for row in range(0, vocab_size, 2048):
                        count = min(2048, vocab_size - row)
                        payload = source.read(count * packed_stride)
                        if len(payload) != count * packed_stride:
                            raise RuntimeContractError(f"Short host token embedding read from {path}.")
                        start = row * self._row_bytes
                        self._bytes[start:start + count * self._row_bytes] = dequantize_q8_0_rows(
                            payload, count, host_dtype,
                        )
                elif source.readinto(self._bytes) != descriptor["nbytes"]:
                    raise RuntimeContractError(f"Short host token embedding read from {path}.")
        except BaseException:
            self.close()
            raise

    def gather_into(self, token, context, out_bytes):
        start = token * self._row_bytes
        if token == self._padding_idx:
            out_bytes[:] = self._zeros
        else:
            out_bytes[:] = self._bytes[start:start + self._row_bytes]

    def close(self):
        self._bytes.release()
        self._weight = None


@dataclass
class HostStagedDecodeState:
    gdn: GatedDeltaNetState
    paged: object
    index: object
    history: tuple
    next_history: tuple
    context: list[int]
    length: int = 0
    rows: tuple = ()
    pinned_rows: tuple = ()
    pinned_bytes: tuple = ()
    graph_input_ids: object = None
    graph_next_token: object = None
    staging_complete: object = None
    row_slab: object = None
    pinned_row_slab: object = None
    slab_rows: tuple = ()
    slab_row_pointers: tuple = ()
    pinned_next_token: object = None
    staged_token: tuple | None = None
    staged_token_value: int | None = None
    binding_template: dict = field(default_factory=dict, repr=False)
    reference_values: tuple = field(default=(), repr=False)
    alternate_staging: tuple | None = field(default=None, repr=False)
    use_alternate_staging: bool = False


class GeneratedHostStagedDecodeModule(GeneratedTirCallGraphModule):
    result_kind = "host_staged_logits_token_state"

    def __init__(self, artifact, manifest, ir_module, kernel):
        if not _is_host_staged_decode_entry(ir_module):
            raise RuntimeContractError("Host-staged decode has an incompatible entry ABI.")
        super().__init__(artifact, manifest, ir_module, kernel)
        self._tables = ()
        self._staged_rows = ()
        self._cuda_graphs = OrderedDict()
        self._seen_cuda_graph_keys = OrderedDict()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        self._host_step_graphs = OrderedDict()
        self._function = self.buffer_plan.function_map[ir_module.entry]
        self._parameter_types = tuple(ir_module.node_map[node].type for node, _ in self._function.parameters)
        self._output_types = tuple(ir_module.node_map[node].type for node, _ in self._function.outputs)
        try:
            self._paged_config = paged_attention_state_config_from_type(self._parameter_types[2])
            self._index_config = paged_attention_state_config_from_type(self._parameter_types[3])
        except IRSchemaError as error:
            raise RuntimeContractError(f"Host-staged decode has an invalid cache ABI: {error}") from error

    def load(self, device="cuda:0", *, shared_rdata=None):
        if self.runtime_state is not RuntimeState.CREATED:
            raise RuntimeContractError("Host-staged decode load requires a fresh runtime context.")
        descriptor = self.manifest.get("host_staging")
        if "host_staging" not in self.manifest:
            descriptor = resolve_legacy_host_staging(self.ir_module)
            sources = tuple(source["external_path"] for source in descriptor["sources"])
        else:
            if descriptor is None:
                raise ArtifactError("Host-staged decode requires a host staging descriptor.")
            verify_host_staging_payload(self.artifact, descriptor["sources"])
            sources = tuple(resolve_artifact_path(self.artifact, source["path"]) for source in descriptor["sources"])
        verify_host_staging_abi(self.ir_module, descriptor)
        tables = tuple(ArtifactHostLookupTable(
            sources, table, eos=descriptor["eos_token_id"], heads_per_ngram=descriptor["heads_per_ngram"],
        ) for table in descriptor["tables"])
        self._tables = tuple(zip(tables, descriptor["tables"], strict=True))
        self._staged_rows = self._tables
        torch = _torch()
        try:
            super().load(device, shared_rdata=shared_rdata)
            self._staging_cuda = torch.device(self._device).type == "cuda"
            embedding = descriptor.get("token_embedding")
            if embedding is not None:
                table = ArtifactHostTokenEmbedding(sources[embedding["source"]], embedding, descriptor["vocab_size"],
                                                   pin_memory=self._staging_cuda)
                self._staged_rows += ((table, {"host_dtype": "bfloat16", **embedding}),)
        except BaseException:
            self._release_resources()
            raise
        self._config = descriptor
        self._staging_device = device_namespace(torch, self._device) is not None
        self._io_device = torch.device(self._device)
        self._io_contracts = tuple(
            (name, torch.Tensor, _runtime_tensor_shape(value, name), _torch_dtype(torch, value.dtype))
            for name, value in (
                ("input_ids", logical_type(self._parameter_types[0])),
                ("logits", logical_type(self._output_types[0])),
                ("next_token", logical_type(self._output_types[1])),
            )
        )
        self._capacity = min(self._paged_config.max_sequence_length, self._index_config.max_sequence_length)
        return self

    def create_state(self):
        self._require_loaded()
        torch = _torch()
        gdn = GatedDeltaNetState(**{
            name: _allocate_tensor(torch, value, self._device, zero=True)
            for name, value in self._parameter_types[1].fields
        })
        histories = tuple(logical_type(value) for value in self._parameter_types[5:4 + 2 * len(self._tables):2])
        if self._staging_cuda:
            row_specs = []
            extent = 0
            for _, table in self._staged_rows:
                dtype, shape = getattr(torch, table["host_dtype"]), tuple(table["host_shape"])
                extent = -(-extent // 256) * 256
                end = extent + prod(shape) * dtype.itemsize
                row_specs.append((extent, end, dtype, shape))
                extent = end
            pinned_slab = torch.empty(extent, dtype=torch.uint8, device="cpu", pin_memory=True)
            device_slab = torch.empty_like(pinned_slab, device=self._device)
            pinned_rows, rows = (
                tuple(slab[start:end].view(dtype).view(shape) for start, end, dtype, shape in row_specs)
                for slab in (pinned_slab, device_slab)
            )
        else:
            pinned_slab = device_slab = None
            pinned_rows = tuple(torch.empty(
                tuple(table["host_shape"]), dtype=getattr(torch, table["host_dtype"]),
                device="cpu", pin_memory=self._staging_device,
            ) for _, table in self._staged_rows)
            rows = (tuple(torch.empty_like(row, device=self._device) for row in pinned_rows)
                    if self._staging_device else pinned_rows)
        next_token_type = logical_type(self._output_types[1])

        def writable_bytes(cpu_rows):
            return tuple(memoryview(row.view(torch.uint8).numpy()).cast("B") for row in cpu_rows)

        alternate_staging = None
        if self._staging_device and not self._staging_cuda:
            alternate_rows = tuple(torch.empty_like(row, pin_memory=True) for row in pinned_rows)
            alternate_staging = alternate_rows, writable_bytes(alternate_rows), make_event(torch, self._device)
        state = HostStagedDecodeState(
            gdn, create_paged_attention_state(self._paged_config, device=self._device),
            create_paged_attention_state(self._index_config, device=self._device),
            tuple(_allocate_tensor(torch, value, self._device, zero=True) for value in histories),
            tuple(_allocate_tensor(torch, value, self._device) for value in histories),
            [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1),
            rows=rows, pinned_rows=pinned_rows,
            pinned_bytes=writable_bytes(pinned_rows),
            graph_input_ids=_allocate_tensor(torch, logical_type(self._parameter_types[0]), self._device),
            graph_next_token=_allocate_tensor(torch, logical_type(self._output_types[1]), self._device),
            staging_complete=make_event(torch, self._device) if self._staging_device else None,
            row_slab=device_slab, pinned_row_slab=pinned_slab, slab_rows=rows,
            slab_row_pointers=tuple(row.data_ptr() for row in rows),
            pinned_next_token=torch.empty(
                _runtime_tensor_shape(next_token_type, "next_token"), device="cpu", pin_memory=True,
                dtype=_torch_dtype(torch, next_token_type.dtype),
            ) if self._staging_cuda and self._expert_bank is not None else None,
            alternate_staging=alternate_staging,
        )
        return state

    def reset_state(self, state):
        """Restore the initial decode state using the existing device buffers."""
        self._require_loaded()
        self._clear_cuda_graphs()
        self._clear_step_graphs()
        self._synchronize_device(_torch())
        state.gdn.convolution.zero_()
        state.gdn.recurrent.zero_()
        for cache in (state.paged, state.index):
            cache.kv_caches.zero_()
            cache.seq_lens.zero_()
            cache.slot_mapping.zero_()
        for history in state.history:
            history.zero_()
        state.context[:] = [self._config["eos_token_id"]] * (self._config["ngram_size"] - 1)
        state.length = 0
        state.staged_token = None
        state.staged_token_value = None

    def run_cli_steps(self, step_inputs: Sequence[Any]) -> dict[str, Any]:
        state = self.create_state()
        logits, next_token = self.create_outputs()
        self.prepare(step_inputs[0], state, logits=logits, next_token=next_token)
        for step_input in step_inputs:
            self.run_into(logits, next_token, step_input, state)
        self._synchronize_device(_torch())
        return {
            "logits": logits.detach().cpu(),
            "next_token": next_token.detach().cpu(),
            "convolution_state": state.gdn.convolution.detach().cpu(),
            "recurrent_state": state.gdn.recurrent.detach().cpu(),
            "kv_caches": state.paged.kv_caches.detach().cpu(),
            "index_caches": state.index.kv_caches.detach().cpu(),
            "ple_history": tuple(value.detach().cpu() for value in state.history),
            "seq_lens": state.paged.seq_lens.detach().cpu(),
        }

    def create_outputs(self):
        self._require_loaded()
        torch = _torch()
        return tuple(_allocate_tensor(torch, logical_type(value), self._device)
                     for value in self._output_types[:2])

    def _validate_step(self, input_ids, state, logits, next_token):
        if self._io_guard is None or not self._io_guard(input_ids, logits, next_token):
            for (name, tensor, shape, dtype), value in zip(self._io_contracts, (input_ids, logits, next_token)):
                if (not isinstance(value, tensor) or value.shape != shape or value.dtype != dtype
                        or value.device != self._io_device or not value.is_contiguous()):
                    raise RuntimeContractError(
                        f"{name} must be contiguous with shape {shape} and dtype {dtype} on {self._device}."
                    )
        if state.length >= self._capacity:
            raise RuntimeContractError("Host-staged decode exceeds artifact cache capacity.")
        token = self.read_next_token(input_ids, state)
        if (len(state.context) != self._config["ngram_size"] - 1
                or any(type(value) is not int or not 0 <= value < self._config["vocab_size"]
                       for value in (*state.context, token))):
            raise RuntimeContractError("Host-staged decode requires a valid token and complete n-gram context.")
        return token

    @staticmethod
    def _token_version(tensor):
        if tensor.is_inference():
            return None
        return tensor._version

    def read_next_token(self, token, state):
        """Return the completed host-visible token from a decode step."""
        staged = state.staged_token
        if (staged is None or token is not staged[0]
                or token.data_ptr() != staged[1] or self._token_version(token) != staged[2]):
            return int(token.item())
        if state.staged_token_value is None:
            self._bank_stream.synchronize()
            state.staged_token_value = int(state.pinned_next_token.item())
        return state.staged_token_value

    def _prepare_io_guard(self, input_ids, logits, next_token):
        self._io_guard = self._tensor_guard((input_ids, logits, next_token))

    @staticmethod
    def _tensor_guard(values):
        # The optional Torch guard checks all tensor metadata in one native call.
        # The Python ABI check remains authoritative for unsupported tensor kinds.
        try:
            guard = _torch()._C._dynamo.guards.TensorGuards(
                *values, dynamic_dims_sizes=None, dynamic_dims_strides=None,
            )
        except (AttributeError, TypeError, RuntimeError, SystemError):
            return None
        return guard.check

    def _reference_tensors(self, state):
        paged, index = state.paged, state.index
        return (
            state.gdn.convolution, state.gdn.recurrent,
            paged.kv_caches, paged.query_start_loc, paged.seq_lens, paged.slot_mapping, paged.block_table,
            index.kv_caches, index.query_start_loc, index.seq_lens, index.slot_mapping, index.block_table,
            *state.rows,
        )

    def _binding_values(self, input_ids, state, logits, next_token):
        params, outputs = self._function.parameters, self._function.outputs
        reference_values = self._reference_tensors(state)
        if len(reference_values) != len(state.reference_values) or not all(
                map(is_, reference_values, state.reference_values)):
            references = (
                {"convolution": state.gdn.convolution, "recurrent": state.gdn.recurrent},
                _paged_state_values(state.paged), _paged_state_values(state.index),
            )
            template = {}
            for i, values in enumerate(references):
                template.update(_bind_ref_buffers(self._parameter_types[i + 1], params[i + 1][1], values))
                template.update(_bind_ref_buffers(self._output_types[i + 2], outputs[i + 2][1], values))
            for row, (_, descriptor) in zip(state.rows, self._staged_rows, strict=True):
                template[params[descriptor["rows_parameter_index"]][1][0]] = row
            state.binding_template = template
            state.reference_values = reference_values
        bindings = dict(state.binding_template)
        bindings.update({params[0][1][0]: input_ids, outputs[0][1][0]: logits, outputs[1][1][0]: next_token})
        for i, (_, descriptor) in enumerate(self._tables):
            bindings[params[descriptor["history_parameter_index"]][1][0]] = state.history[i]
            bindings[outputs[descriptor["next_history_output_index"]][1][0]] = state.next_history[i]
        return bindings

    def _stage_rows(self, token, state):
        alternate = getattr(state, "alternate_staging", None)
        if alternate is not None and state.use_alternate_staging:
            pinned_rows, pinned_bytes, complete = alternate
        else:
            pinned_rows, pinned_bytes, complete = state.pinned_rows, state.pinned_bytes, state.staging_complete
        if complete is not None:
            # Wait for the DMA using this slot. The previous step has its own slot.
            complete.synchronize()
        for i, (table, _) in enumerate(self._staged_rows):
            table.gather_into(token, state.context, pinned_bytes[i])
        if alternate is not None:
            state.use_alternate_staging = not state.use_alternate_staging
        return pinned_rows, complete

    def _copy_rows(self, state, staging):
        if self._staging_device:
            pinned_rows, complete = staging
            try:
                if (self._staging_cuda and pinned_rows is state.pinned_rows and state.rows is state.slab_rows
                        and all(row.data_ptr() == ptr
                                for row, ptr in zip(state.rows, state.slab_row_pointers, strict=True))):
                    state.row_slab.copy_(state.pinned_row_slab, non_blocking=True)
                else:
                    for row, pinned in zip(state.rows, pinned_rows, strict=True):
                        row.copy_(pinned, non_blocking=True)
            finally:
                complete.record()

    def prepare(self, input_ids, state, *, logits=None, next_token=None):
        self._clear_cuda_graphs()
        if self._expert_bank is not None:
            self._clear_step_graphs()
        self._graph_compatible = False
        if logits is None or next_token is None:
            allocated = self.create_outputs()
            logits, next_token = (logits if logits is not None else allocated[0],
                                  next_token if next_token is not None else allocated[1])
        token = self._validate_step(input_ids, state, logits, next_token)
        self._copy_rows(state, self._stage_rows(token, state))
        values = self._binding_values(input_ids, state, logits, next_token)
        if self._expert_bank is None or self._prepared is None:
            self._prepare_bound(values)
        else:
            self._validate_external_arguments(self._external_values(values))
        self._prepare_io_guard(input_ids, logits, next_token)
        rdna_resident = os.environ.get("FLAGMEGA_RDNA_RESIDENT_LAUNCH") == "1"
        self._graph_compatible = (
            self._staging_device
            and all(
                (not kernel.contract.requires_grid_wide_sync
                 and not getattr(kernel.compiled_kernel.metadata, "launch_cooperative_grid", False)
                 and kernel._global_scratch is None)
                or (rdna_resident
                    and (kernel._launch_admission is not None
                         or not getattr(kernel.compiled_kernel.metadata, "launch_cooperative_grid", False)))
                for kernel in self._prepared
            )
        )
        return self

    def _can_use_cuda_graph(self):
        return (
            self._graph_compatible and os.environ.get("FLAGMEGA_DISABLE_CUDA_GRAPH") != "1"
            and os.environ.get("FLAGMEGA_DISABLE_DEVICE_GRAPH") != "1"
            and PreparedKernel.launch is _BASE_PREPARED_LAUNCH
            and self._program_dag is None and not self._needs_device_dptr
            and getattr(self, "_expert_bank", None) is None
            and device_graph_cls(_torch(), self._device) is not None
            and device_graph_ctx(_torch(), self._device) is not None
            and not is_capturing(_torch(), self._device)
        )

    def _clear_cuda_graphs(self):
        if self._cuda_graphs:
            self._graph_stream.synchronize()
            self._cuda_graphs.clear()
        self._seen_cuda_graph_keys.clear()

    def _clear_step_graphs(self):
        super()._clear_step_graphs()
        self._host_step_graphs.clear()

    def _launch_host_bank_graph(self, input_ids, state, logits, next_token, staging, *, capture_graph):
        if (capture_graph and self._step_graph_compatible and self._step_graph_enabled()
                and type(self)._launch_external is GeneratedTirCallGraphModule._launch_external
                and "_launch_external" not in vars(self)):
            with self._bank_lock:
                slot = (id(state), id(input_ids), id(logits), id(next_token), id(state.history), id(state.next_history))
                cached = self._host_step_graphs.get(slot)
                if cached is not None:
                    key, args, guard, references, histories = cached
                    entry = self._step_graphs.get(key)
                    current = self._reference_tensors(state)
                    if (entry is not None and state.history is histories[0] and state.next_history is histories[1]
                            and len(current) == len(references) and all(map(is_, current, references))
                            and guard(*args)
                            and all(value.data_ptr() == binding[0]
                                    for value, binding in zip(args, key[1], strict=True))):
                        with self._bank_submission(None, skip_idle_wait=True):
                            self._copy_rows(state, staging)
                            self._replay_cached_bank_graph(key, entry.graph)
                            version = self._token_version(next_token)
                            if state.pinned_next_token is not None and version is not None:
                                state.pinned_next_token.copy_(next_token, non_blocking=True)
                                state.staged_token = (next_token, next_token.data_ptr(), version)
                        self._host_step_graphs.move_to_end(slot)
                        return
                args = self._external_values(self._binding_values(input_ids, state, logits, next_token))
                self._copy_rows(state, staging)
                self._launch_external(args, capture_graph=True)
                torch = _torch()
                key = self._step_graph_key(torch, self._bank_stream, args)
                if key in self._step_graphs and all(type(value) is torch.Tensor for value in args):
                    guard = self._tensor_guard(args)
                    if guard is not None:
                        self._host_step_graphs[slot] = (
                            key, args, guard, state.reference_values, (state.history, state.next_history),
                        )
                        self._host_step_graphs.move_to_end(slot)
                        if len(self._host_step_graphs) > 8:
                            self._host_step_graphs.popitem(last=False)
                return
        values = self._binding_values(input_ids, state, logits, next_token)
        self._copy_rows(state, staging)
        self._launch_external(self._external_values(values), capture_graph=capture_graph)

    def _replay_step(self, input_ids, state, logits, next_token, staging) -> bool:
        key = (logits.data_ptr(), tuple(history.data_ptr() for history in state.history))
        cached = self._cuda_graphs.get(key)
        owners = (*self._reference_tensors(state), *state.next_history,
                  state.graph_input_ids, state.graph_next_token)
        pointers = tuple(tensor.data_ptr() for tensor in owners)
        if cached is not None:
            _, _, previous_state, previous_pointers = cached
            if previous_state is not state or previous_pointers != pointers:
                self._graph_stream.synchronize()
                del self._cuda_graphs[key]
                cached = None
        seen_key = (key, pointers)
        if cached is None and seen_key not in self._seen_cuda_graph_keys:
            self._seen_cuda_graph_keys[seen_key] = None
            if len(self._seen_cuda_graph_keys) > 8:
                self._seen_cuda_graph_keys.popitem(last=False)
            return False
        torch = _torch()
        namespace = device_namespace(torch, self._device)
        if self._graph_stream is None:
            self._graph_stream = namespace.Stream(device=self._device)
        stream = self._graph_stream
        caller = namespace.current_stream(device=self._device)
        stream.wait_stream(caller)
        with namespace.stream(stream):
            self._copy_rows(state, staging)
            state.graph_input_ids.copy_(input_ids, non_blocking=True)
        if cached is None:
            stream.synchronize()
            for kernel in getattr(self, "_prepared", ()):
                inner = getattr(kernel, "prepared", kernel)
                if getattr(inner, "_global_scratch", None) is not None:
                    inner._scratch_stream = None
            values = self._binding_values(state.graph_input_ids, state, logits, state.graph_next_token)
            graph_type = device_graph_cls(torch, self._device)
            capture = device_graph_ctx(torch, self._device)
            try:
                # Keep the stream selected even if the capture context raises
                # during entry or cleanup.
                with namespace.stream(stream):
                    graph = graph_type()
                    with capture(graph, stream=stream):
                        self._launch_bound_eager(values, stream=stream_handle(stream))
            except RuntimeError as error:
                if str(self._device).partition(":")[0] != "npu" or "capture" not in str(error).lower():
                    raise
                # A failed capture has not replayed the step. Fall back only
                # after confirming that the capture stream can be used again.
                with namespace.stream(stream):
                    if namespace.is_current_stream_capturing():
                        raise
                    stream.synchronize()
                self._graph_compatible = False
                self._clear_cuda_graphs()
                return False
            self._cuda_graphs[key] = (graph, values, state, pointers)
            del self._seen_cuda_graph_keys[seen_key]
        else:
            graph = cached[0]
        self._cuda_graphs.move_to_end(key)
        if len(self._cuda_graphs) > 8:
            stream.synchronize()
            self._cuda_graphs.popitem(last=False)
        with namespace.stream(stream):
            graph.replay()
            if next_token.data_ptr() != state.graph_next_token.data_ptr():
                next_token.copy_(state.graph_next_token, non_blocking=True)
        caller.wait_stream(stream)
        return True

    def run_into(self, logits, next_token, input_ids, state, *, stream=None):
        self._run_into(logits, next_token, input_ids, state, stream=stream, capture_graph=True)

    def _run_into(self, logits, next_token, input_ids, state, *, stream, capture_graph):
        if stream is not None:
            raise RuntimeContractError("Host staging uses the current PyTorch device stream.")
        self._require_prepared()
        token = self._validate_step(input_ids, state, logits, next_token)
        state.staged_token = None
        state.staged_token_value = None
        staging = self._stage_rows(token, state)
        if getattr(self, "_expert_bank", None) is not None:
            self._launch_host_bank_graph(input_ids, state, logits, next_token, staging, capture_graph=capture_graph)
        elif not (capture_graph and self._can_use_cuda_graph()
                  and self._replay_step(input_ids, state, logits, next_token, staging)):
            if self._graph_stream is not None:
                self._graph_stream.synchronize()
                for kernel in getattr(self, "_prepared", ()):
                    inner = getattr(kernel, "prepared", kernel)
                    if getattr(inner, "_global_scratch", None) is not None:
                        inner._scratch_stream = None
            self._copy_rows(state, staging)
            self._launch_bound_eager(self._binding_values(input_ids, state, logits, next_token))
        state.history, state.next_history = state.next_history, state.history
        state.context[:] = (*state.context[1:], token)
        state.length += 1

    def run(self, input_ids, state):
        logits, token = self.create_outputs()
        self._run_into(logits, token, input_ids, state, stream=None, capture_graph=False)
        return logits, token, state

    def prefill(self, token_ids, state, *, chunk_size: int = 2048):
        """Chunked RDNA3.5 WMMA prefill updating ``state`` for seamless decode-1 handoff."""
        self._require_loaded()
        engine = getattr(self, "_amd_prefill_engine", None)
        if engine is None:
            from flagmega.runtime.amd_chunked_prefill import AmdChunkedPrefillEngine
            engine = AmdChunkedPrefillEngine(self)
            self._amd_prefill_engine = engine
        return engine.prefill(token_ids, state, chunk_size=chunk_size)

    def enable_mtp(self, mtp_gguf_path, *, draft_head_quant: str = "q4_0", max_seq: int = 4096):
        """Load a NextN MTP checkpoint for HIP-Graph speculative decoding."""
        self._require_loaded()
        from flagmega.runtime.amd_mtp_engine import AmdMtpEngine
        engine = AmdMtpEngine(self, mtp_gguf_path, draft_head_quant=draft_head_quant, max_seq=max_seq)
        self._amd_mtp_engine = engine
        return engine

    def generate_mtp(self, prompt_ids, state, *, mtp_gguf_path=None, max_new_tokens: int = 256,
                     num_drafts: int = 2, eos_token_id: int | None = 248046,
                     use_graph: bool = True, kv_sync_mode: str = "missing_only"):
        """End-to-end Prefill + HIP-Graph NextN MTP speculative greedy generation."""
        self._require_loaded()
        engine = getattr(self, "_amd_mtp_engine", None)
        if engine is None:
            if mtp_gguf_path is None:
                raise RuntimeContractError("Call enable_mtp(mtp_gguf_path) or pass mtp_gguf_path.")
            engine = self.enable_mtp(mtp_gguf_path)
        return engine.generate_mtp(
            prompt_ids, state, max_new_tokens=max_new_tokens, num_drafts=num_drafts,
            eos_token_id=eos_token_id, use_graph=use_graph, kv_sync_mode=kv_sync_mode,
        )

    def _release_resources(self):
        self._clear_cuda_graphs()
        self._graph_stream = None
        self._graph_compatible = False
        self._io_guard = None
        for table, _ in self._staged_rows:
            table.close()
        self._staged_rows = ()
        self._tables = ()
        super()._release_resources()
