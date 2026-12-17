# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Gdn call rendering for bufferized Triton."""

from __future__ import annotations

from flagmega.codegen.triton.layout.grouped_coordinates import tiles_stay_within_groups
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS,
    _buffer,
    _checked_native_views,
    _buffers,
    _next_power_of_two,
    _pointer,
    _static_shape,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _distributed_unique_writer_active
from flagmega.errors import CodegenError
from flagmega.ir import DType, type_from_data
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from math import prod


def _gdn_sm120_views(raw, specs):
    return _checked_native_views(
        raw, specs, writable={"result", "state", "normalized_qkv", "beta", "gate", "core_scratch"},
        label="SM120 GDN", alignment=16, layer_slices={"state"})


def _gdn_convolution_call(raw) -> dict[str, object]:
    qkv = _buffer(raw, "inputs", "qkv")
    state = _buffer(raw, "inputs", "state", 0)
    weight = _buffer(raw, "inputs", "conv_weight")
    result = _buffer(raw, "outputs", "result_0")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 2:
        raise CodegenError("TIR GDN convolution requires a rank-two local output.")
    local_channel = "local_channels"
    global_channel = emit_logical_coordinate(
        result_abi, 1, ("0", local_channel)
    )
    attrs = raw.get("semantic_attrs", {})
    kernel = int(attrs["conv_kernel_size"])
    if raw["variant"] == "sm120_conv_l2":
        from flagmega.codegen.triton.candidates.recurrent import gdn_sm120 as contract
        weight_shape = _static_shape(weight["abi"], "logical_shape")
        weight_spec = next((spec for spec in contract.CONV_WEIGHTS if spec[1] == weight_shape), None)
        if kernel != 4 or weight_spec is None:
            raise CodegenError("SM120 GDN convolution requires four weights per channel.")
        return {
            **_gdn_sm120_views(raw, {
                "qkv": (qkv, contract.QKV), "state": (state, contract.HISTORY),
                "weight": (weight, weight_spec), "result": (result, contract.QKV),
            }),
            "round_products": bool(attrs.get("round_products", True)),
            "round_before_activation": bool(attrs.get("round_before_activation", True)),
            "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        }
    return {
        "qkv": _pointer(qkv),
        "state": _pointer(state),
        "weight": _pointer(weight),
        "result": _pointer(result),
        # Logical channel ownership and physical storage are independent:
        # inputs/weights may be owner-local while the result is a canonical
        # shared tensor (or vice versa). Resolve each operand's own ABI.
        "source_offset": emit_local_scalar_offset(qkv["abi"], ("token_index", local_channel)),
        "result_offset": emit_local_scalar_offset(result_abi, ("token_index", local_channel)),
        "weight_offset": emit_local_scalar_offset(
            weight["abi"], (local_channel, *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "source_base_offset": emit_local_scalar_offset(qkv["abi"], ("token_index", "channel_start")),
        "result_base_offset": emit_local_scalar_offset(result_abi, ("token_index", "channel_start")),
        "weight_base_offset": emit_local_scalar_offset(
            weight["abi"], ("channel_start", *("0" for _ in weight["abi"]["logical_shape"][1:]))
        ),
        "source_channel_stride": int(qkv["abi"]["scalar_storage_strides"][1]),
        "result_channel_stride": int(result_abi["scalar_storage_strides"][1]),
        "weight_channel_stride": int(weight["abi"]["scalar_storage_strides"][0]),
        "global_channel_origin": emit_logical_coordinate(result_abi, 1, ("0", "0")),
        "weight_kernel_stride": int(weight["abi"]["scalar_storage_strides"][-1]),
        "round_products": bool(attrs.get("round_products", True)),
        "round_before_activation": bool(attrs.get("round_before_activation", True)),
        "current_first": attrs.get("accumulation_order", "current_first") == "current_first",
        "tokens": local_shape[0],
        "local_capacity": local_shape[-1],
        "active_channels": emit_active_extent(result_abi, 1),
        "global_channel": global_channel,
        "history": kernel - 1,
        "kernel": kernel,
        "tile": int(raw["parameters"]["tile_channels"]),
        # Mutable state is shared across broadcast replicas.  Elect one
        # representative for every distinct result shard so replicas do not
        # apply the recurrence repeatedly to the same state coordinates.
        "writer_active": _distributed_unique_writer_active(result_abi),
    }


def _gdn_recurrent_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.candidates.recurrent import gdn_head_cta

    state = _buffer(raw, "inputs", "state", 1)
    qkv = _buffer(raw, "inputs", "qkv")
    z = _buffer(raw, "inputs", "z")
    projection_input = _buffer(raw, "inputs", "projection_input")
    b_weight = _buffer(raw, "inputs", "b_weight")
    a_weight = _buffer(raw, "inputs", "a_weight")
    a_log = _buffer(raw, "inputs", "a_log")
    dt_bias = _buffer(raw, "inputs", "dt_bias")
    norm_weight = _buffer(raw, "inputs", "norm_weight")
    result = _buffer(raw, "outputs", "result_0")
    if raw["variant"] == "sm120_v4_split":
        scratch = _buffer(raw, "workspaces", "core_scratch")
        from flagmega.ir import DType
        from flagmega.codegen.triton.candidates.recurrent import gdn_sm120 as contract
        views = {name: (_buffer(raw, "inputs", name), spec)
                 for name, spec in contract.RECURRENT_INPUTS.items()}
        views.update(state=(state, contract.STATE), result=(result, contract.Z),
                     core_scratch=(scratch, (DType.FLOAT32, (48, 128))))
        for name, size in (("normalized_qkv", 10240), ("beta", 48), ("gate", 48)):
            views[name] = (_buffer(raw, "workspaces", name), (DType.FLOAT32, (size,)))
        attrs = raw["semantic_attrs"]
        key_tile, value_tile = raw["parameters"]["tile_state"]
        if (key_tile != 128 or value_tile not in (8, 16)
                or not contract.matches_recurrent_attrs(attrs)):
            raise CodegenError("Invalid SM120 split-V GDN arithmetic or tile contract.")
        return {
            **_gdn_sm120_views(raw, views),
            "value_tile": value_tile,
            "epsilon": repr(float(attrs["epsilon"])),
            "qk_norm_add": attrs.get("qk_norm_mode", "clamp") == "add",
            "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
            "round_normalized_qk": bool(attrs.get("round_normalized_qk", False)),
            "round_beta": bool(attrs.get("round_beta", True)),
            "round_core": bool(attrs.get("round_core", False)),
            "sigmoid_only": attrs.get("output_gate", "silu") == "sigmoid",
            "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
        }
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    local_value = "local_values"
    # A bucketed call owns one owner-local row per token and must replay
    # decode-1's recurrence sequentially: token r's state update is token r+1's
    # input. Rows are therefore a kernel loop, never a wider reduction, and the
    # per-row qkv/z/result/projection addresses follow the row loop coordinate.
    local_m = prod(local_shape[:-1], start=1)
    if local_m != 1 and raw.get("variant") not in ("persistent", "contiguous"):
        raise CodegenError(
            f"TIR GDN recurrent {raw.get('variant')!r} variant requires exactly "
            f"one owner-local row; got {local_m}."
        )
    if local_m > _MAX_OWNER_LOCAL_ROWS and raw.get("platform") != "hexagon":
        raise CodegenError(
            "TIR GDN recurrent supports at most "
            f"{_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}."
        )
    row_coordinate = "recurrent_token" if local_m != 1 else None
    rows = (
        tuple("0" for _ in local_shape[:-1]) if row_coordinate is None
        else _unflattened_coordinates(local_shape[:-1], row_coordinate)
    )
    qkv_base = _pointer(qkv)
    projection_base = _pointer(projection_input)
    if local_m != 1:
        qkv_base = f"({qkv_base} + ({emit_local_scalar_offset(qkv['abi'], (*rows, '0'))}))"
        projection_base = (
            f"({projection_base} + "
            f"({emit_local_scalar_offset(projection_input['abi'], (*rows, '0'))}))"
        )
    global_value = emit_logical_coordinate(result_abi, 1, ("0", local_value))
    attrs = raw.get("semantic_attrs", {})
    b_encoding = attrs.get("b_weight_encoding")
    a_encoding = attrs.get("a_weight_encoding")
    preprojected_gates = attrs.get("preprojected_gates", False)
    for encoding in (b_encoding, a_encoding):
        if encoding is not None and encoding not in (
                BLOCK_BYTES if raw.get("platform") == "hexagon" else {"IQ4_XS", "Q4_0", "Q4_K", "Q8_0"}):
            raise CodegenError(f"Unsupported native GGUF recurrent encoding {encoding!r}.")
    distributed_data = result_abi.get("distributed_type")
    uniform_projection_rows = distributed_data is not None and tiles_stay_within_groups(
        type_from_data(distributed_data),
        1,
        int(raw["parameters"]["tile_state"][1]),
        int(attrs["value_head_dim"]),
    )
    if raw.get("platform") == "ascend" and local_shape[-1] == attrs["num_value_heads"] * attrs["value_head_dim"]:
        uniform_projection_rows = (
            int(attrs["value_head_dim"]) % int(raw["parameters"]["tile_state"][1]) == 0
            and (uniform_projection_rows or (
                result_abi.get("owner_count", 1) == 1
                and local_shape == _static_shape(result_abi, "logical_shape")
            ))
        )
    from flagmega.targets.nvidia.ops.recurrent.gdn import (
        SM90_DIRECT32, SM90_PHASED_IMPLEMENTATIONS, SM90_PHASED_SCRATCH, SM90_WHOLE_HEAD_IMPLEMENTATIONS,
    )

    variant = raw.get("variant")
    implementation = next((impl for impl in SM90_WHOLE_HEAD_IMPLEMENTATIONS if impl.variant == variant), None)
    if implementation is not None:
        views = {
            "recurrent": state, "qkv": qkv, "z": z, "projection_input": projection_input,
            "b_weight": b_weight, "a_weight": a_weight, "a_log": a_log, "dt_bias": dt_bias,
            "norm_weight": norm_weight, "result": result,
        }
        if implementation in SM90_PHASED_IMPLEMENTATIONS:
            views.update({name: _buffer(raw, "workspaces", name) for name in SM90_PHASED_SCRATCH})
        elif implementation is not SM90_DIRECT32:
            views.update({name: _buffer(raw, "workspaces", name)
                          for name in ("core_scratch", "partial_ss", "head_arrival_counter")})
        return _bind_gdn_whole_head_sm90(raw, views, implementation)
    contiguous = variant == "contiguous"
    scratch = None if contiguous else _buffer(raw, "workspaces", "core_scratch")
    result_context = {
        "state": _pointer(state),
        "qkv": qkv_base,
        "qkv_raw": _pointer(qkv),
        "z": _pointer(z),
        "projection_input": projection_base,
        "projection_raw": _pointer(projection_input),
        "b_weight": _pointer(b_weight),
        "a_weight": _pointer(a_weight),
        **({
            "b_gate_offset": emit_local_scalar_offset(b_weight["abi"], (*rows, "value_heads")),
            "a_gate_offset": emit_local_scalar_offset(a_weight["abi"], (*rows, "value_heads")),
        } if preprojected_gates else {}),
        "a_log": _pointer(a_log),
        "dt_bias": _pointer(dt_bias),
        "norm_weight": _pointer(norm_weight),
        "result": _pointer(result),
        "core_scratch": "None" if contiguous else _pointer(scratch),
        "local_m": local_m,
        "z_offset": emit_local_scalar_offset(z["abi"], (*rows, local_value)),
        "result_offset": emit_local_scalar_offset(result_abi, (*rows, local_value)),
        "local_capacity": local_shape[-1],
        "active_values": emit_active_extent(result_abi, 1),
        "global_value": global_value,
        "global_projection_value": emit_logical_coordinate(result_abi, 1, ("0", "recurrent_start")),
        "value_heads": int(attrs["num_value_heads"]),
        "key_heads": int(attrs["num_key_heads"]),
        "key_dim": int(attrs["key_head_dim"]),
        "value_dim": int(attrs["value_head_dim"]),
        "projection_dim": _static_shape(projection_input["abi"], "logical_shape")[-1],
        "repeats": int(attrs["num_value_heads"]) // int(attrs["num_key_heads"]),
        "epsilon": repr(float(attrs["epsilon"])),
        "value_tile": int(raw["parameters"]["tile_state"][1]),
        "head_block": int(raw["parameters"]["tile_state"][0]),
        "projection_tile": int(raw["parameters"]["projection_tile"]),
        "uniform_projection_rows": uniform_projection_rows,
        "complete_local_head": local_shape[-1] == int(attrs["value_head_dim"]) and distributed_data is not None
        and tiles_stay_within_groups(type_from_data(distributed_data), 1,
                                    int(attrs["value_head_dim"]), int(attrs["value_head_dim"])),
        "query_scale": repr(1.0 / (int(attrs["key_head_dim"])**0.5)),
        "qk_norm_add": attrs.get("qk_norm_mode", "clamp") == "add",
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "round_normalized_qk": bool(attrs.get("round_normalized_qk", False)),
        "round_beta": bool(attrs.get("round_beta", True)),
        "round_core": bool(attrs.get("round_core", False)),
        "gate_math_mode": attrs.get("gate_math_mode", "accurate"),
        "accurate_norm_silu": attrs.get("norm_math_mode", "fast") == "accurate",
        "output_gate": attrs.get("output_gate", "silu"),
        "writer_active": _distributed_unique_writer_active(result_abi),
        "b_weight_encoding": b_encoding,
        "a_weight_encoding": a_encoding,
        "packed_projection_q8_1": bool(attrs.get("packed_projection_q8_1", False)),
        "projection_activation_quantization": attrs.get("projection_activation_quantization"),
        **{f"{name}_weight_row_bytes": (
            _static_shape(projection_input["abi"], "logical_shape")[-1] // block_elements(encoding)
            * BLOCK_BYTES[encoding]) for name, encoding in (("b", b_encoding), ("a", a_encoding))
           if encoding is not None},
        "tiled_value_heads": attrs.get("value_head_order", "grouped") == "tiled",
        "tokens": local_m,
    }
    if local_m > 1:
        # A prefill chunk: the recurrence runs token by token (gdn_token), each
        # token's rows located through the same local ABIs.
        token = ("gdn_token", "0")
        result_context.update({
            "qkv_token_offset": emit_local_scalar_offset(qkv["abi"], token),
            "projection_token_offset": emit_local_scalar_offset(projection_input["abi"], token),
            "result_token_offset": emit_local_scalar_offset(result_abi, token),
        })
    if contiguous:
        if (raw.get("platform") != "ascend" or result_abi.get("owner_count", 1) != 1
                or local_shape != _static_shape(result_abi, "logical_shape")):
            raise CodegenError("Contiguous GDN requires one owner with complete value heads.")
        key_dim, value_dim = result_context["key_dim"], result_context["value_dim"]
        value_block = _next_power_of_two(value_dim)
        blocks = max(1, result_context["projection_dim"] // 32)
        result_context.update(
            head_block=_next_power_of_two(key_dim),
            head_value_block=value_block,
            value_tile=min(result_context["value_tile"], value_block),
            projection_blocks=max(2, min(64, _next_power_of_two(blocks))),
            num_stages=int(raw["parameters"]["num_stages"]),
            paired_projection=b_encoding == a_encoding and b_encoding in (None, "Q4_0", "Q8_0"),
        )
        params = raw["parameters"]
        if params.get("gdn_q4_gates"):
            if local_m != 1 or b_encoding != "Q4_0" or a_encoding != "Q4_0" or blocks < 16:
                raise CodegenError("Ascend packed GDN gates require one token and complete Q4_0 tiles.")
            result_context["gdn_q4_gates"] = True
        if params.get("gdn_split_v"):
            from flagmega.codegen.triton.implementation import ASCEND_GDN_CORE_ROWS_PER_LINE, ascend_gdn_v_split_geometry

            cores = params["gdn_vector_cores"]
            geometry = ascend_gdn_v_split_geometry(result_context["value_heads"], value_dim, cores)
            if (not result_context.get("gdn_q4_gates") or geometry is None
                    or (params["gdn_v_splits"], params["gdn_split_tile"]) != (geometry[0], geometry[-1])):
                raise CodegenError("Invalid Ascend split-V GDN geometry or projection encoding.")
            splits, base_rows, extra_lines, tile = geometry
            prepare = params["gdn_prepare_heads"]
            result_context.update(
                gdn_split_v=True, gdn_prepare_heads=prepare, gdn_v_splits=splits,
                gdn_split_tile=tile, gdn_vector_cores=cores,
                split_line_rows=base_rows, split_extra_lines=extra_lines,
                split_rows_per_line=ASCEND_GDN_CORE_ROWS_PER_LINE,
                split_core=_pointer(_buffer(raw, "workspaces", "split_core")),
            )
            if prepare:
                result_context.update({
                    name: _pointer(_buffer(raw, "workspaces", name))
                    for name in ("head_gates", "head_qk")
                })
    if raw.get("implementation") == gdn_head_cta.SM120_IMPLEMENTATION.id:
        inputs = dict(zip(gdn_head_cta.INPUT_VIEWS,
                          (qkv, z, projection_input, b_weight, a_weight, a_log, dt_bias, norm_weight), strict=True))
        result_context.update(_bind_gdn_head_cta(raw, result_context, {
            "recurrent": state, **inputs, "result": result, "core_scratch": scratch,
        }))
    if raw.get("implementation") == "tir.gdn_recurrent.persistent_scalar_head_gates_v1":
        from flagmega.codegen.triton.renderers.recurrent.gdn_head_gates import prepare_fields
        result_context.update(prepare_fields(raw, result_context))
        result_context["head_gate_first_value"] = emit_logical_coordinate(result_abi, 1, ("0", "0"))
    if raw.get("variant") == "state_smem_pipeline":
        from flagmega.ir.tir import tir_from_data
        partition = raw["transfer_pipeline"]["channels"][0].get("inplace_partition")
        partition = None if partition is None else tir_from_data(partition)
        if (partition is None or partition.source_field_path != ("recurrent", ) or partition.source_row_rank != 3
                or partition.output_index != 0 or partition.output_axis != 1
                or partition.tile_rows != result_context["value_tile"]):
            raise CodegenError("GDN state pipeline requires the verified recurrent row partition.")
        result_context.update({
            name: raw["parameters"][name]
            for name in ("num_stages", "producer_warps", "producer_registers", "consumer_warps")
        })
    return result_context


def _bind_gdn_whole_head_sm90(raw, views, implementation):
    from flagmega.ir import VectorType
    from flagmega.ir.dim_expr import Dimension, try_div_exactly
    from flagmega.targets.nvidia.ops.recurrent.gdn import (
        SM90_DIRECT_V3, SM90_PHASED_IMPLEMENTATIONS,
        SM90_PHASED_V5, matches_sm90_direct_arithmetic, sm90_direct_views_for,
        sm90_head_geometry, sm90_phased_scratch_for, sm90_value_tile,
    )

    params = raw["parameters"]
    attrs = raw["semantic_attrs"]
    preprojected = attrs.get("preprojected_gates", False)
    geometry = sm90_head_geometry(attrs)
    key_heads, value_heads, key_dim, value_dim = geometry.values()
    _, k = _static_shape(views["projection_input"]["abi"], "logical_shape")
    tile = sm90_value_tile(implementation, value_dim)
    if (key_heads < 1 or value_heads < 1 or value_heads % key_heads or value_dim % tile
            or k < 256 or k % 256 or implementation is SM90_PHASED_V5 and k % 512
            or any(dim < 32 or dim & (dim - 1) for dim in (key_dim, value_dim))):
        raise CodegenError("Invalid SM90 whole-head dimensions.")
    slices = value_dim // tile
    tasks = value_heads * slices
    prep_grid = (1 if preprojected else 2) * value_heads + 2 * key_heads
    partials = slices * params["num_warps"] if implementation is SM90_DIRECT_V3 else slices
    direct_views = sm90_direct_views_for(**geometry, k=k, partials=partials, preprojected=preprojected)
    phased_scratch = sm90_phased_scratch_for(**geometry)
    if (raw["semantic_op"] != "nn.gdn_recurrent_core"
            or raw["implementation"] != implementation.id
            or tuple(params["tile_state"]) != (key_dim, tile)
            or params["num_warps"] != implementation.parameters["num_warps"]
            or not matches_sm90_direct_arithmetic(raw["semantic_attrs"])):
        raise CodegenError("Invalid SM90 direct whole-head recurrence contract.")

    phased = implementation in SM90_PHASED_IMPLEMENTATIONS
    core_v5 = implementation is SM90_PHASED_V5
    q8 = params.get("q8_1_epilogue", False)
    result_spec = {}
    if q8:
        if not core_v5 or value_dim != 128:
            raise CodegenError("GDN Q8_1 output requires the 128-channel phased norm.")
        result_spec["result"] = (DType.UINT8, (1, value_heads * value_dim // 32 * 36))
    if phased and (params["prep_grid"] != prep_grid or any(
            params[key] != expected for key, expected in implementation.parameters.items()
    )):
        raise CodegenError("Invalid SM90 phased recurrence launch parameters.")
    ranges = {}
    for name, binding in views.items():
        dtype, shape = (phased_scratch | direct_views | result_spec)[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        alignment = scalar.itemsize
        if (implementation is SM90_DIRECT_V3 or phased) and name in {"core_scratch", "norm_weight", "z", "result"}:
            alignment = 16
        if core_v5 and name == "recurrent":
            alignment = 16
        if phased and name in phased_scratch:
            alignment = 128
        if phased and name in {"b_weight", "a_weight"}:
            alignment = 4
        if (_static_shape(abi, "local_capacity_shape") != shape or _static_shape(abi, "logical_shape") != shape
                or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != identity
                or abi["coordinate_space"] != "canonical_global"
                or abi["scalar_dtype"] != scalar.value or tuple(abi["scalar_lane_shape"]) != lanes
                or abi["memory_sharing_scope"] != "chip" or abi["owner_count"] != 1
                or abi.get("placement_owner_count", 1) != 1 or abi["component_stride_scalar_elements"]
                or abi.get("pool_scope_stride_bytes", 0) or offset < 0 or offset % alignment):
            raise CodegenError(f"SM90 direct GDN requires a complete contiguous CHIP view for {name!r}.")
        nbytes = prod(shape) * dtype.itemsize
        start, end = offset, offset + nbytes
        if "view_byte_offset" in abi:
            # Decode passes the layer index into the reused function. Prove
            # that the external ref still selects an aligned full-state slab.
            view = Dimension.from_data(abi["view_byte_offset"])
            if (name != "recurrent" or abi["memory_space"] != "external"
                    or view.minimum is None or view.minimum < 0 or view.maximum is None
                    or try_div_exactly(view, nbytes) is None):
                raise CodegenError(f"SM90 direct GDN has an unsupported indexed view for {name!r}.")
            start += view.minimum
            end += view.maximum
        ranges[name] = (binding["runtime_argument"], start, end)

    for src, dst in zip(_buffers(raw, "inputs", "state"), _buffers(raw, "outputs", "result_1"), strict=True):
        if _pointer(src) != _pointer(dst) or src["abi"]["physical_buffer"] != dst["abi"]["physical_buffer"]:
            raise CodegenError("SM90 direct GDN requires the existing convolution and recurrent state aliases.")
    scratch_names = phased_scratch if phased else ("core_scratch", "partial_ss", "head_arrival_counter")
    for name in ("recurrent", "result", *scratch_names):
        if name not in ranges:
            continue
        base, start, end = ranges[name]
        if any(other != name and base == other_base and start < other_end and other_start < end
               for other, (other_base, other_start, other_end) in ranges.items()):
            raise CodegenError(f"SM90 direct GDN writable view {name!r} overlaps another live view.")

    return {
        **{name: _pointer(binding) for name, binding in views.items()},
        "whole_head_cta": True,
        "q8_1_epilogue": q8,
        "preprojected_gates": preprojected,
        "grouped_value_heads": attrs.get("value_head_order", "grouped") == "grouped",
        "direct_grid": tasks,
        **geometry, "projection_k": k,
        "direct_warps": params["num_warps"],
        "qk_norm_epsilon": repr(float(attrs.get("qk_norm_epsilon", 1e-12))),
        "epsilon": repr(float(attrs["epsilon"])),
        **({"phased_whole_head": True,
            "state_eviction_policy": repr(params.get("state_eviction_policy", "")),
            "phase_launches": (
                ("prep", prep_grid, params["prep_warps"]),
                ("core", tasks, params["num_warps"]),
                ("norm", value_heads, 1),
            )} if phased else {}),
        **({"whole_head_core_operands": {
            name: _pointer(views[name])
            for name in ("recurrent", "qkv", "qk_norm_scratch", "gate_scratch", "core_scratch")
        },
            "state_load_modifier": repr(params["state_load_modifier"]),
            "state_store_modifier": repr(params["state_store_modifier"]),
        } if core_v5 else {}),
        "task_partition": {
            "tasks_per_owner": tasks,
            "owner_extent": value_heads * value_dim, "task_extent": params["tile_state"][1],
            "disjoint_writes": True,
        },
    }


def _bind_gdn_head_cta(raw, context, views):
    from flagmega.codegen.triton.candidates.recurrent import gdn_head_cta as contract
    from flagmega.ir import VectorType

    implementation = contract.SM120_IMPLEMENTATION
    if (raw["semantic_op"] != "nn.gdn_recurrent_core" or raw["variant"] != implementation.variant
            or tuple(raw["parameters"]["tile_state"]) != implementation.parameters["tile_state"]
            or any(raw["parameters"].get(key) != implementation.parameters[key]
                   for key in ("projection_tile", "num_warps"))
            or raw["facts"].get("internal_grid_barriers") != 0 or raw["facts"].get("requires")
            or not contract.matches_arithmetic(raw["semantic_attrs"]) or not context["uniform_projection_rows"]):
        raise CodegenError("Invalid SM120 whole-head recurrence call or projection row map.")

    attrs = raw["semantic_attrs"]
    expected_views = contract.views_for(attrs, context["projection_dim"])
    ranges = {}
    for name, binding in views.items():
        dtype, shape = expected_views[name]
        lanes = dtype.lanes if isinstance(dtype, VectorType) else ()
        scalar = dtype.elem_type if lanes else dtype
        strides = tuple(prod((*shape[axis + 1:], *lanes)) for axis in range(len(shape)))
        identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
        abi = binding["abi"]
        offset = abi["pool_byte_offset"]
        if (_static_shape(abi, "local_capacity_shape") != shape or _static_shape(abi, "logical_shape") != shape
                or tuple(map(str, abi["active_shape_expressions"])) != tuple(map(str, shape))
                or tuple(abi["scalar_storage_strides"]) != strides
                or tuple(abi["storage_coordinate_expressions"]) != identity
                or tuple(abi["logical_coordinate_expressions"]) != identity
                or abi["scalar_dtype"] != scalar.value or abi["scalar_itemsize"] != scalar.itemsize
                or tuple(abi["scalar_lane_shape"]) != lanes or abi["scalar_lane_count"] != prod(lanes)
                or abi["memory_sharing_scope"] != "chip" or abi["owner_count"] != 1
                or abi.get("placement_owner_count", 1) != 1 or abi["component_stride_scalar_elements"]
                or abi.get("pool_scope_stride_bytes", 0) or "view_byte_offset" in abi or binding.get("address_arguments")
                or offset < 0 or offset % scalar.itemsize):
            raise CodegenError(f"Whole-head GDN requires a complete contiguous CHIP view for {name!r}.")
        ranges[name] = (binding["runtime_argument"], offset, offset + prod(shape) * dtype.itemsize)

    if any(_pointer(source) != _pointer(destination) or source["abi"]["physical_buffer"] != destination["abi"]["physical_buffer"]
           for source, destination in zip(_buffers(raw, "inputs", "state"), _buffers(raw, "outputs", "result_1"), strict=True)):
        raise CodegenError("Whole-head GDN requires the existing convolution and recurrent state aliases.")
    for name in ("recurrent", "core_scratch", "result"):
        base, start, end = ranges[name]
        if any(other != name and base == other_base and start < other_end and other_start < end
               for other, (other_base, other_start, other_end) in ranges.items()):
            raise CodegenError(f"Whole-head GDN writable view {name!r} overlaps another live view.")

    return {
        "whole_head_cta": True,
        "local_capacity": attrs["value_head_dim"],
        "global_projection_value": "recurrent_head_start + recurrent_start",
        "task_partition": {
            "tasks_per_owner": attrs["num_value_heads"], "owner_extent": attrs["num_value_heads"] * attrs["value_head_dim"],
            "task_extent": attrs["value_head_dim"], "disjoint_writes": True,
        },
    }


def _gdn_fused_q8_call(raw):
    from flagmega.codegen.triton.renderers.recurrent.gdn_fused_q8_metadata import (
        conv_heads_per_cta, convolution_tasks, native_geometry_supported, workspaces_for,
    )
    from flagmega.errors import IRSchemaError
    from flagmega.ir.ops.nn.recurrent.gdn_fused_q8 import BF16_F32, geometry_from_shapes

    def shape(binding):
        return _static_shape(binding["abi"], "logical_shape")

    weight = _buffer(raw, "inputs", "conv_weight")
    conv_state, rec_state = _buffers(raw, "inputs", "state")
    try:
        geometry = geometry_from_shapes(
            *(shape(_buffer(raw, "inputs", name)) for name in ("qkv", "z", "projection_input")),
            shape(conv_state), shape(rec_state),
            conv_state["abi"]["scalar_lane_count"], rec_state["abi"]["scalar_lane_count"],
        )
    except IRSchemaError as error:
        raise CodegenError("Invalid SM120 fused GDN geometry.") from error
    key_tile, value_tile = raw["parameters"]["tile_state"]
    if (not native_geometry_supported(geometry) or shape(weight) not in geometry.conv_weight_shapes
            or key_tile != geometry.key_dim or value_tile not in (8, 16) or geometry.value_dim % value_tile):
        raise CodegenError("Invalid SM120 fused GDN convolution or state tile.")
    rows = geometry.rows
    conv_heads = conv_heads_per_cta(geometry)
    prep_grid = geometry.num_value_heads + convolution_tasks(geometry)
    if raw["parameters"].get("prep_grid", prep_grid) != prep_grid:
        raise CodegenError("Invalid SM120 fused GDN prep grid.")
    workspaces = workspaces_for(rows, geometry.conv_channels, geometry.num_value_heads, geometry.value_dim)
    state_specs = geometry.state_views
    views = {name: (_buffer(raw, "inputs", name), spec) for name, spec in geometry.tensor_views.items()}
    views.update({name: (_buffer(raw, "workspaces", name), spec) for name, spec in workspaces.items()})
    views.update(conv_weight=(weight, (BF16_F32, shape(weight))),
                 conv_state=(conv_state, state_specs["convolution"]),
                 rec_state=(rec_state, state_specs["recurrent"]),
                 result=(_buffer(raw, "outputs", "result_0"), geometry.q8_view))
    state_out = any(parameter["formal"] == "state_out" for parameter in raw["inputs"])
    state_views = {"conv_state", "rec_state"}
    writable = {"result", *workspaces}
    if state_out:
        views.update(conv_state_out=(_buffer(raw, "inputs", "state_out", 0), state_specs["convolution"]),
                     rec_state_out=(_buffer(raw, "inputs", "state_out", 1), state_specs["recurrent"]))
        writable.update(("conv_state_out", "rec_state_out"))
        state_views.update(("conv_state_out", "rec_state_out"))
    else:
        writable.update(state_views)
    pointers = {"conv_state_out": "None", "rec_state_out": "None"}
    pointers.update(_checked_native_views(raw, views, writable=writable,
                                          label="SM120 GDN Fused Q8", alignment=16, layer_slices=state_views,
                                          state_alias_input="state_out" if state_out else "state"))
    attrs = raw["semantic_attrs"]
    return {
        **pointers, "value_tile": value_tile, "rows": rows,
        "prep_conv_heads_per_cta": conv_heads, "prep_grid": prep_grid,
        "conv_channels": geometry.conv_channels, "hidden_k": geometry.hidden_k,
        "num_key_heads": geometry.num_key_heads, "num_value_heads": geometry.num_value_heads,
        "key_dim": geometry.key_dim, "value_dim": geometry.value_dim,
        "conv_kernel_size": geometry.conv_kernel_size,
        "unroll_m": raw["parameters"].get("unroll_m", False),
        "head_contiguous": raw["parameters"].get("head_contiguous", False),
        "round_products": attrs["round_products"],
        "round_before_activation": attrs["round_before_activation"],
        "current_first": attrs["accumulation_order"] == "current_first",
        "qk_norm_add": attrs["qk_norm_mode"] == "add",
        "qk_norm_epsilon": repr(attrs["qk_norm_epsilon"]),
        "epsilon": repr(attrs["epsilon"]),
        "round_beta": attrs["round_beta"],
        "round_core": attrs["round_core"],
        "sigmoid_only": attrs["output_gate"] == "sigmoid",
        "tiled_value_heads": attrs["value_head_order"] == "tiled",
    }
