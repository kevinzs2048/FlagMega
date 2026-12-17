# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Quantized call rendering for bufferized Triton."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence

from flagmega.ir import local_shard_descriptor, type_from_data

from flagmega.codegen.triton.implementation import ascend_inline_f16_projection_geometry, ascend_wide_proj_geometry
from flagmega.codegen.triton.programs.kernel_programs import iq4_v2_geometry_supported
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import (
    _MAX_OWNER_LOCAL_ROWS,
    _buffer,
    _call_runtime_arguments,
    _contiguous_vector_strides,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _semantic_weight_block_shape,
    _static_shape,
    _triton_dtype,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import (
    CodegenError,
    IRSchemaError,
)
from flagmega.ir.ops.math._block_scaled import (
    NATIVE_ACTIVATION_QUANTIZATIONS,
    block_scaled_mma_supports_precision,
    normalize_block_scaled_precision,
    normalize_glu_activation_quantization,
)
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from math import prod


Q8_1_RECORD_BYTES = 36


def _require_native_activation(precision, value_abis, owner: str) -> bool:
    """True for an activation quantization that native GGUF weights define (Hexagon); its activations are scalar."""
    if precision.get("activation_quantization") not in NATIVE_ACTIVATION_QUANTIZATIONS:
        return False
    if any(abi["scalar_dtype"] not in {"float16", "bfloat16", "float32"} or int(abi.get("scalar_lane_count", 1)) != 1
           for abi in value_abis):
        raise CodegenError(f"{owner} native activation quantization requires scalar F16/BF16/F32 activations.")
    return True


def _native_gguf_row_start(
    weight_abi: Mapping[str, object], local_n: str, owner: str, *, bounded_vars=None,
) -> str:
    """Element offset of K = 0 of a native GGUF weight row.

    Native GGUF GEMVs walk a whole packed row from its first block. A
    canonical-global weight is addressed at its global row with K = 0, so an
    owner's K shard of the weight does not move the start of the row. Compact
    and other local storage must hold each owner's complete K row.
    """
    if str(weight_abi.get("coordinate_space")) == "canonical_global":
        row = emit_logical_coordinate(weight_abi, 0, (local_n, "0"))
        return emit_global_scalar_offset(weight_abi, (row, "0"), bounded_vars=bounded_vars)
    if _static_shape(weight_abi, "local_capacity_shape")[-1] != _static_shape(weight_abi, "logical_shape")[-1]:
        raise CodegenError(f"{owner} requires each owner to store complete K rows of its native GGUF weight.")
    _require_complete_active_k_rows(weight_abi, owner)
    return emit_local_scalar_offset(weight_abi, (local_n, "0"), bounded_vars=bounded_vars)


def _require_complete_active_k_rows(weight_abi: Mapping[str, object], owner: str) -> None:
    """Reject a local native GGUF weight unless every executing owner holds whole K rows.

    Capacity alone does not prove this: a block-cyclic K split can give every
    owner a full-row allocation while some owners hold an empty K shard. The
    kernel would still walk the whole row there, so check the active K extent
    of every owner whose shard has active rows.
    """
    data = weight_abi.get("distributed_type")
    if not isinstance(data, Mapping) or data.get("kind") != "distributed":
        return
    distributed = type_from_data(data)
    row_bytes = _static_shape(weight_abi, "logical_shape")[-1]
    for coordinates in itertools.product(*(range(extent) for extent in distributed.placement.hierarchy)):
        active = local_shard_descriptor(distributed, coordinates).active_shape
        rows, k_extent = active[0], active[-1]
        if rows.is_fixed and rows.fixed_value == 0:
            continue
        if not k_extent.is_fixed or k_extent.fixed_value != row_bytes:
            raise CodegenError(
                f"{owner} requires each executing owner to hold a complete active K row of its native GGUF "
                f"weight; owner {coordinates} holds {k_extent} of {row_bytes} bytes.")


def _q6_k_q8_1_prepare_call(raw):
    value = _buffer(raw, "inputs", "value")
    result = _buffer(raw, "outputs", "result")
    k = raw["semantic_attrs"]["k"]
    if type(k) is not int or k <= 0 or k % 512:
        raise CodegenError("Q6_K activation preparation requires complete K512 pairs.")
    for binding, width, dtype, alignment in (
        (value, k, "float32", 4), (result, k // 32 * 36, "uint8", 16),
    ):
        abi = binding["abi"]
        if (_static_shape(abi, "logical_shape") != (1, width)
                or _static_shape(abi, "local_capacity_shape") != (1, width)
                or abi["scalar_dtype"] != dtype or tuple(abi["scalar_storage_strides"]) != (width, 1)
                or abi["alignment_bytes"] < alignment or abi["pool_byte_offset"] % alignment):
            raise CodegenError("Q6_K activation preparation requires dense aligned scalar input and output.")
    return {
        "value": _pointer(value),
        "result": _pointer(result),
        "k": k,
        "task_partition": {
            "tasks_per_owner": k // 128, "disjoint_writes": True,
            "owner_extent": k // 32, "task_extent": 4,
        },
    }


def _block_fp8_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    weight = _buffer(raw, "inputs", "weight")
    scale = _buffer(raw, "inputs", "weight_scale")
    result = _buffer(raw, "outputs", "result")
    value_abi = value["abi"]
    scale_abi = scale["abi"]
    result_abi = result["abi"]
    encoding = raw["semantic_attrs"].get("weight_encoding")
    lanes = tuple(raw["semantic_attrs"].get("output_lanes", ()))
    output_dtype = raw["semantic_attrs"].get("output_data_type") or value_abi["scalar_dtype"]
    if (tuple(result_abi.get("scalar_lane_shape", ())) != lanes
            or int(result_abi.get("scalar_lane_count", 1)) != prod(lanes)
            or result_abi["scalar_dtype"] != output_dtype):
        raise CodegenError("TIR block-FP8 output ABI disagrees with output_lanes or declared output dtype.")
    value_shape = _static_shape(value_abi, "logical_shape")
    value_local = _static_shape(value_abi, "local_capacity_shape")
    result_local = _static_shape(result_abi, "local_capacity_shape")
    if len(value_shape) != 2 or len(result_local) != 2:
        raise CodegenError("TIR block-FP8 renderer requires rank-two GEMV buffers.")
    local_names = _scoped_local_names(raw, _BLOCK_FP8_LOCALS)
    local_n = local_names["local_n_offsets"]
    local_m = prod(result_local[:-1], start=1)
    # The decode GEMV replays one owner-local row at a time: row r reads its own
    # activation row and walks K in the same order a single-row decode call
    # does. The SIMT template owns that row loop, so only it may accept M>1;
    # every other variant keeps the single-row contract.
    multirow_capable = raw.get("family") == "block_fp8" and raw.get("variant") == "simt"
    if local_m != 1 and not multirow_capable:
        raise CodegenError(
            f"TIR block-FP8 {raw.get('variant')!r} variant requires exactly one "
            f"owner-local row; got {local_m}."
        )
    # IQ4_XS SIMT can replay every row when the row-limited Q8 variants are
    # inapplicable. The native one-row schedules check their shape below.
    if local_m > _MAX_OWNER_LOCAL_ROWS and encoding != "IQ4_XS" and raw.get("platform") != "hexagon":
        raise CodegenError(
            "TIR block-FP8 supports at most "
            f"{_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}."
        )
    if local_m != 1 and prod(value_local[:-1], start=1) != local_m:
        raise CodegenError("TIR block-FP8 activation/result owner-local rows must match.")
    row_coordinate = local_names["linear_row"] if local_m != 1 else None
    output_domain = _scalar_last_axis_domain(
        result_abi, local_n, owner="TIR block-FP8 output", row_coordinate=row_coordinate
    )
    value_domain = _scalar_last_axis_domain(
        value_abi, "0", owner="TIR block-FP8 activation", row_coordinate=row_coordinate
    )
    global_n = output_domain["global_scalar"]
    global_k_size = _scalar_logical_axis_extent(value_abi, -1)
    global_n_size = _scalar_logical_axis_extent(result_abi, -1)
    paired_swiglu = raw["semantic_attrs"].get("paired_swiglu", False)
    weight_n_size = global_n_size * (2 if paired_swiglu else 1)
    activation_extent = global_k_size
    prequantized = raw["parameters"].get("prequantize_q8_1", False)
    if prequantized:
        if (value_shape != (1, activation_extent) or value_abi["scalar_dtype"] != "uint8"
                or activation_extent <= 0 or activation_extent % (16 * Q8_1_RECORD_BYTES)
                or tuple(value_abi["scalar_storage_strides"]) != (activation_extent, 1)
                or value_abi["alignment_bytes"] < 16 or value_abi["pool_byte_offset"] % 16
                or tuple(result_abi["scalar_storage_strides"]) != (global_n_size, prod(lanes))
                or output_dtype != "float32"):
            raise CodegenError("Prepared Q6_K requires dense aligned Q8_1 input and float32 output.")
        global_k_size = activation_extent // Q8_1_RECORD_BYTES * 32
    block_n, block_k = _semantic_weight_block_shape(
        raw,
        scales=(scale_abi, ),
        global_n=weight_n_size,
        global_k=global_k_size,
        owner="TIR block-FP8",
    )
    if (encoding not in (None, "NVFP4", "IQ4_XS", "Q4_0", "Q4_K", "Q5_K", "Q8_0", "Q6_K")
            and not (raw.get("platform") == "ascend" and encoding == "IQ4_NL")):
        raise CodegenError(f"Unsupported native GGUF weight encoding {encoding!r}.")
    try:
        precision = normalize_block_scaled_precision(raw["semantic_attrs"], "TIR block-FP8")
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    q8_activations = precision.get("activation_quantization") == "q8_1_rne"
    if q8_activations and (encoding != "IQ4_XS" or value_abi["scalar_dtype"] != "bfloat16"
                           or int(value_abi.get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR block-FP8 q8_1_rne activations require scalar BF16 activations and IQ4_XS weights.")
    _require_native_activation(precision, (value_abi, ), "TIR block-FP8")
    int8_weight_only = (encoding is None and weight["abi"]["scalar_dtype"] in {"int8", "uint8"}
                        and precision == {"activation_quantization": "none"})
    if paired_swiglu and not (encoding == "Q6_K" and prequantized) and (not int8_weight_only or local_m != 1
                         or output_domain["capacity"] != global_n_size
                         or _static_shape(weight["abi"], "local_capacity_shape") != (weight_n_size, global_k_size)
                         or _contiguous_vector_strides(weight) != (global_k_size, 1)
                         or _contiguous_vector_strides(scale) != (global_k_size // 128, 1)):
        raise CodegenError("Paired INT8 SwiGLU requires a single activation row and contiguous gate/up matrices.")
    scale_dtypes = {"float16", "float32"} if int8_weight_only else {"float32"}
    if precision and encoding is None and (value_abi["scalar_dtype"] not in {"float16", "bfloat16", "float32"}
                      or (weight["abi"]["scalar_dtype"] != "float8_e4m3fn" and not int8_weight_only)
                      or scale_abi["scalar_dtype"] not in scale_dtypes
                      or int(value_abi.get("scalar_lane_count", 1)) != 1
                      or int(scale_abi.get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR block-FP8 precision overrides require scalar F16/BF16/F32 activations, "
                           "FP8 codes with FP32 scales or INT8 codes with FP16 or FP32 scales.")
    if precision.get("activation_quantization") == "dynamic_fp8_sm90" and value_abi["scalar_dtype"] != "bfloat16":
        raise CodegenError("SM90 reciprocal activation quantization requires scalar BF16 input.")
    if raw.get("variant") in {"mma", "cooperative_wgmma"} and not block_scaled_mma_supports_precision(
            precision, value_abi["scalar_dtype"], block_k=block_k):
        raise CodegenError("TIR block-FP8 MMA does not support the declared computation precision.")
    dequant_mma_splits = raw["parameters"].get("dequant_mma_splits", 1)
    if (type(dequant_mma_splits) is not int or dequant_mma_splits <= 0
            or dequant_mma_splits & (dequant_mma_splits - 1)):
        raise CodegenError("TIR block-FP8 dequant_mma_splits must be a positive power of two.")
    if dequant_mma_splits != 1 and (
            raw.get("variant") != "mma" or precision.get("activation_quantization") != "none"
            or value_domain["capacity"] % (dequant_mma_splits * block_k)):
        raise CodegenError("TIR block-FP8 dequant_mma_splits requires complete dequantized MMA scale blocks.")
    if encoding is not None and encoding != "NVFP4":
        if value_domain["capacity"] != activation_extent:
            raise CodegenError("Native GGUF quantized GEMV requires an unsharded K axis.")
        block_elements_k = block_elements(encoding)
        weight_abi = weight["abi"]
        block_bytes = BLOCK_BYTES[encoding]
        if (raw["parameters"].get("planar_q4_0_split_k")
                or raw["parameters"].get("planar_q4_layout") == "tiled_transposed_f16_codes"):
            if encoding != "Q4_0":
                raise CodegenError("FP16-code Ascend GEMV requires Q4_0 weights.")
            block_bytes = 2 * (block_bytes - 2) + 2
        row_bytes = global_k_size // block_elements_k * block_bytes
        if (global_k_size % block_elements_k or weight_abi["scalar_dtype"] != "uint8"
                or _static_shape(weight_abi, "logical_shape") != (weight_n_size, row_bytes)
                or tuple(weight_abi["scalar_storage_strides"])[-1] != 1):
            raise CodegenError(f"{encoding} GEMV requires complete K{block_elements_k} blocks in contiguous "
                               "UINT8 rows.")
    # Each UINT8 row of a native GGUF weight holds one output row's packed blocks.
    if encoding is None:
        weight_row = emit_local_scalar_offset(weight["abi"], (local_n, "0"))
    else:
        bounds = {local_n: output_domain["capacity"]} if raw.get("platform") == "ascend" else None
        weight_row = _native_gguf_row_start(
            weight["abi"], local_n, "Native GGUF quantized GEMV", bounded_vars=bounds,
        )
    scale_row = emit_global_scalar_offset(
        scale_abi,
        (f"({global_n}) // {block_n}", f"({value_domain['global_scalar']}) // {block_k}"),
    )
    value_base = f"({_pointer(value)} + ({value_domain['owner_base_offset']}))"
    context = {
        "value": value_base,
        # Row 0 for a single-row call (byte-identical spelling), the loop row's
        # own activation row otherwise.
        "value_row": (
            value_base if local_m == 1
            else f"({_pointer(value)} + ({value_domain['offset']}))"
        ),
        "local_m": local_m,
        "local_names": local_names,
        "weight": _pointer(weight),
        "scale": _pointer(scale),
        "result": _pointer(result),
        "local_n_capacity": output_domain["capacity"],
        "active_n": emit_active_extent(result_abi, 1),
        "n_mask": output_domain["active"],
        "global_n": global_n,
        "weight_row_offset": weight_row,
        "scale_row_offset": scale_row,
        "destination_offset": output_domain["offset"],
        "k": value_domain["capacity"],
        "block_k": block_k,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": encoding,
        "dequant_mma_splits": dequant_mma_splits,
        "scaled_accumulation": _scaled_accumulation_mode(
            raw, precision.get("activation_quantization", "dynamic_fp8"), block_k
        ),
        "activation_quantization": precision.get("activation_quantization", "dynamic_fp8"),
        "weight_dequant_type": _triton_dtype(precision["weight_dequant_dtype"])
        if precision.get("weight_dequant_dtype") is not None else "None",
    }
    if encoding == "NVFP4":
        from flagmega.codegen.triton.programs.kernel_programs import nvfp4_gemv_schedule
        from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import NVFP4_GLOBAL_SCALE

        weight_abi = weight["abi"]
        if (not raw["parameters"].get("nvfp4_gemv") or raw["variant"] != "simt"
                or value_domain["capacity"] != global_k_size or global_k_size % 32
                or block_n != 1 or block_k != 16 or weight_abi["scalar_dtype"] != "uint8"
                or _static_shape(weight_abi, "logical_shape") != (global_n_size, global_k_size // 2)
                or tuple(weight_abi["scalar_storage_strides"])[-1] != 1
                or tuple(weight_abi["scalar_storage_strides"])[-2] % 16
                or scale_abi["scalar_dtype"] != "uint8" or tuple(scale_abi["scalar_storage_strides"])[-1] != 1):
            raise CodegenError("SM120 NVFP4 GEMV requires aligned packed rows, block-16 scales and unsharded K.")
        tile, chunk, vec = nvfp4_gemv_schedule(global_k_size, output_domain["capacity"])
        context.update(nvfp4_weight_only=True, nvfp4_tile_n=tile, nvfp4_chunk_k=chunk, nvfp4_vec=vec,
                       nvfp4_rows_per_warp=4 if global_k_size > 4096 else tile,
                       nvfp4_unroll=4 if global_k_size == 8192 and tile == 2 else None,
                       nvfp4_value_stride=value_abi["scalar_storage_strides"][-1],
                       nvfp4_global_scale=NVFP4_GLOBAL_SCALE)
    if int8_weight_only:
        tile_k = min(block_k, context["k"], 128)
        weight_abi = weight["abi"]
        weight_strides = _contiguous_vector_strides(weight)
        vector_load = (
            block_k in (32, 128) and context["k"] % 128 == 0
            and weight_strides == (context["k"], 1)
            and weight_abi["alignment_bytes"] >= 16
            and weight_abi["pool_byte_offset"] % 16 == 0
            and "view_byte_offset" not in weight_abi
        )
        if vector_load:
            tile_k = 128
        context.update(
            int8_weight_only=True,
            int8_shape_tuning=raw["parameters"].get("int8_shape_tuning", False),
            int8_tile_n=min(context["tile_n"], 1 << (context["local_n_capacity"] - 1).bit_length()),
            int8_tile_k=1 << (tile_k - 1).bit_length(),
            int8_weight_stride=weight_strides[-1],
            int8_scale_stride=scale_abi["scalar_storage_strides"][-1],
            int8_value_stride=value_abi["scalar_storage_strides"][-1],
            int8_vector_load=vector_load,
            int8_narrow_offsets=vector_load and weight_n_size * context["k"] <= (1 << 31),
        )
        if paired_swiglu:
            context.update(int8_swiglu_weight_offset=global_n_size * context["k"],
                           int8_swiglu_scale_offset=global_n_size * (context["k"] // block_k))
        # This dispatch parameter also identifies the existing independent LM head task domain.
        if raw["parameters"].get("int8_chunk_k"):
            context["int8_chunk_k"] = raw["parameters"]["int8_chunk_k"]
    if raw["semantic_attrs"].get("int8_plane_screen"):
        n, k = global_n_size, global_k_size
        if (not int8_weight_only or not context["int8_vector_load"] or local_m != 1
                or (n, k) != (248320, 2048) or output_domain["capacity"] != n or value_domain["capacity"] != k
                or _static_shape(weight["abi"], "local_capacity_shape") != (n, k)
                or _contiguous_vector_strides(value) != (k, 1)
                or _contiguous_vector_strides(scale) != (k // block_k, 1)
                or _contiguous_vector_strides(result) != (n, 1)
                or scale_abi["scalar_dtype"] != "float16" or result_abi["scalar_dtype"] != "float32"):
            raise CodegenError("INT8 head screening requires complete aligned contiguous device buffers.")
        slots = {}
        lower = n // 8
        screen_slots = (
            ("upper", "float32", n), ("lower", "float32", lower),
            ("max", "float32", -(-lower // 1024)), ("threshold", "float32", 1),
            ("candidates", "int32", n), ("count", "int32", 1),
        )
        if any(value["formal"] == "screen_final_count" for value in raw["workspaces"]):
            screen_slots += (("final_candidates", "int32", n), ("final_count", "int32", 1))
        for name, dtype, extent in screen_slots:
            binding = _buffer(raw, "workspaces", f"screen_{name}")
            abi = binding["abi"]
            if (_static_shape(abi, "local_capacity_shape") != (extent,)
                    or abi["scalar_dtype"] != dtype or tuple(abi["scalar_storage_strides"]) != (1,)):
                raise CodegenError(f"Invalid INT8 head screen workspace for {name}.")
            slots[name] = _pointer(binding)
        context.update(int8_plane_screen=slots, screen_lower_size=lower,
                       screen_partial_size=-(-lower // 1024))
    parameters = raw["parameters"]
    if raw.get("platform") == "ascend" and parameters.get("wide_schedule") == "proj":
        context["tile_n"], tasks = ascend_wide_proj_geometry(
            context["local_n_capacity"], parameters, parameters["ascend_vector_cores"],
        )
        context["wide_schedule"] = "proj"
        context["persistent_ascend"] = parameters.get("persistent_ascend", False)
        context["wide_proj_full_tiles"] = (
            context["local_n_capacity"] % context["tile_n"] == 0
            and all(emit_active_extent(result_abi, axis) == str(extent)
                    for axis, extent in enumerate(result_local))
        )
        if parameters.get("planar_q4_0") is True:
            layout = parameters.get("planar_q4_layout", "matrix")
            tile_k = parameters.get("planar_q4_tile_k", min(global_k_size & -global_k_size, 512))
            tile_n = context["tile_n"]
            if (encoding != "Q4_0" or weight_abi["storage"] not in ("rdata", "parameter")
                    or context["local_n_capacity"] != global_n_size
                    or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)
                    or type(tile_k) is not int or tile_k < 32 or tile_k & (tile_k - 1) or global_k_size % tile_k
                    or layout not in ("matrix", "row", "tiled_k_major", "tiled_transposed_f16_codes")
                    or layout in ("tiled_k_major", "tiled_transposed_f16_codes") and global_n_size % tile_n):
                raise CodegenError("Invalid Ascend planar Q4_0 projection ABI.")
            if layout == "tiled_transposed_f16_codes" and (
                not context["wide_proj_full_tiles"] or local_m != 1 or weight_abi["pool_byte_offset"] % 2
                or value_abi["scalar_storage_strides"][-1] != 1
                or result_abi["scalar_storage_strides"][-1] != 1
            ):
                raise CodegenError("FP16-code Ascend projections require aligned, dense GEMV buffers.")
            context.update(
                planar_q4_layout=layout,
                planar_q4_tile_k=tile_k,
                planar_q4_expand_scales=parameters.get("planar_q4_expand_scales", False),
            )
            if splits := parameters.get("planar_q4_inline_splits"):
                from flagmega.codegen.triton.layout.physical_access import simplify_affine_index

                cores = parameters["ascend_vector_cores"]
                geometry = ascend_inline_f16_projection_geometry(global_n_size, global_k_size, cores)
                if (layout != "tiled_transposed_f16_codes" or result_abi["scalar_dtype"] != "float32"
                        or geometry != (tile_n, splits)):
                    raise CodegenError("Invalid geometry for inline Split-K Ascend GEMV.")
                partials = _buffer(raw, "workspaces", "partials")
                abi = partials["abi"]
                tiles = global_n_size // tile_n
                if (abi["scalar_dtype"] != "float32"
                        or _static_shape(abi, "logical_shape") != (tiles, splits, tile_n)
                        or tuple(abi["scalar_storage_strides"]) != (splits * tile_n, tile_n, 1)):
                    raise CodegenError("Inline Split-K Ascend GEMV has an incompatible partials workspace.")
                def bound_pointer(buffer, dtype):
                    binding = buffer["abi"]
                    if "view_byte_offset" in binding or binding.get("pool_scope_stride_bytes", 0):
                        raise CodegenError("Inline Split-K Ascend GEMV requires static, chip-local buffers.")
                    return buffer["runtime_argument"], dtype, binding["pool_byte_offset"]

                if any(simplify_affine_index(domain["owner_base_offset"]) != "0"
                       for domain in (value_domain, output_domain)):
                    raise CodegenError("Inline Split-K Ascend GEMV requires complete owner-local rows.")
                context.update(
                    ascend_split_k_vocab={
                        "prepare": False, "cores": tasks, "tail": tiles, "splits": splits,
                        "gemv_bindings": (
                            bound_pointer(value, value_abi["scalar_dtype"]),
                            bound_pointer(weight, "float16"), bound_pointer(partials, "float32"),
                        ),
                        "reduce_bindings": (
                            bound_pointer(partials, "float32"), bound_pointer(result, "float32"),
                        ),
                    },
                    ascend_vocab_phase="gemv",
                )
    if (raw.get("platform") == "ascend" and raw["variant"] == "simt"
            and encoding in ("Q4_0", "Q8_0") and raw["parameters"].get("wide_schedule") == "vocab"):
        # A single dense owner permits a row-base ABI for the persistent helper.
        if (local_m == 1 and output_domain["capacity"] == global_n_size
                and tuple(value_abi["scalar_storage_strides"])[-1] == value_domain["lane_count"]
                and tuple(result_abi["scalar_storage_strides"])[-1] == output_domain["lane_count"]
                and tuple(weight_abi["scalar_storage_strides"]) == (row_bytes, 1)
                and weight_abi["pool_byte_offset"] % 2 == 0):
            if weight_abi["coordinate_space"] == "canonical_global":
                output_base = emit_logical_coordinate(result_abi, 1, ("0", "0"))
                weight_base = emit_global_scalar_offset(
                    weight_abi, (f"({output_base}) * {output_domain['lane_count']}", "0"),
                )
            else:
                weight_base = emit_local_scalar_offset(weight_abi, ("0", "0"))
            context.update(
                wide_schedule="vocab",
                persistent_ascend=raw["parameters"].get("persistent_ascend", False),
                vocab_weight_base=weight_base,
                vocab_destination_base=output_domain["owner_base_offset"],
            )
    if parameters.get("wide_schedule") == "vocab" and parameters.get("planar_q4_0"):
        layout = raw["parameters"].get("planar_q4_0_layout")
        if context.get("wide_schedule") != "vocab" or layout not in {
            "matrix", "row", "tiled_transposed", "tiled_transposed_f16_codes"
        }:
            raise CodegenError("Planar Q4_0 requires a dense, complete Ascend GEMV weight ABI.")
        if layout.startswith("tiled_transposed") and output_domain["capacity"] % context["tile_n"]:
            raise CodegenError("Tile-transposed Q4_0 requires complete output tiles.")
        context.update(planar_q4_0_layout=layout, planar_q4_0_tile_k=raw["parameters"]["tile_k"])
        tail_n = raw["parameters"].get("planar_q4_0_tail_n", 0)
        if type(tail_n) is not int or (tail_n and (
            layout != "tiled_transposed" or tail_n < 32 or tail_n >= context["tile_n"]
            or tail_n & (tail_n - 1) or context["tile_n"] % tail_n
        )):
            raise CodegenError("Planar Q4_0 tail slices must evenly subdivide a transposed output tile.")
        context["planar_q4_0_tail_n"] = tail_n
        if parameters.get("planar_q4_0_split_k"):
            from flagmega.codegen.triton.implementation import ascend_split_k_vocab_geometry

            tile = context["tile_n"]
            cores = parameters["ascend_vector_cores"]
            k = context["k"]
            if (layout != "tiled_transposed_f16_codes" or result_abi["scalar_dtype"] != "float32"
                    or k < 256 or k & (k - 1) or global_n_size // tile < cores):
                raise CodegenError("Split-K Ascend GEMV requires whole output tiles and power-of-two K.")
            full, tail, splits = ascend_split_k_vocab_geometry(global_n_size, k, tile, cores)
            coeff = _buffer(raw, "workspaces", "activation_coefficients")
            if _static_shape(coeff["abi"], "logical_shape") != (k + k // 32,):
                raise CodegenError("Split-K Ascend GEMV has an incompatible coefficient workspace.")
            partials = "None"
            if tail:
                scratch = _buffer(raw, "workspaces", "tail_partials")
                shape = _static_shape(scratch["abi"], "logical_shape")
                if shape != (tail, splits, tile):
                    raise CodegenError(f"Split-K Ascend GEMV requires partials {(tail, splits, tile)}, got {shape}.")
                partials = _pointer(scratch)
            context["ascend_split_k_vocab"] = {
                "coefficients": _pointer(coeff), "partials": partials,
                "cores": cores, "full": full, "tail": tail, "splits": splits,
            }
            context["ascend_vocab_phase"] = "gemv"
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.block_fp8_cooperative_renderer import cooperative_block_context

        return cooperative_block_context(raw, context, {"value": value, "weight": weight, "weight_scale": scale}, result)
    if raw["parameters"].get("iq4_schedule"):
        context.update(_iq4_row_task_context(raw, context, weight["abi"], global_n_size, global_k_size, local_m))
        if context["dp4a_tile_n"] >= 1:
            if (value_abi["scalar_dtype"] != "float32" or result_abi["scalar_dtype"] != "float32"
                    or value_domain["capacity"] != global_k_size
                    or output_domain["capacity"] != global_n_size
                    or tuple(value_abi["scalar_storage_strides"])[-1] != 1
                    or tuple(result_abi["scalar_storage_strides"])[-1] != prod(lanes)):
                raise CodegenError("IQ4_XS row tasks require dense FP32 activation and output rows.")
            context.update(_iq4_projection_alignment(value_abi, weight["abi"]))
    elif raw["parameters"].get("iq4_xs_dp4a"):
        context.update(_iq4_dp4a_context(raw, context, value_abi, weight["abi"], global_n_size, global_k_size, local_m))
    if raw["parameters"].get("q6_k_dp4a"):
        if (encoding != "Q6_K" or context["activation_quantization"] != "ggml_q8_1"
                or local_m != 1 or global_k_size % 512
                or tuple(weight["abi"]["scalar_storage_strides"]) != (row_bytes, 1)):
            raise CodegenError("Q6_K DP4A requires one Q8_1 activation row and dense pairs of K256 blocks.")
        if prequantized:
            context.update(
                q6_k_dp4a_prequantized=True,
                k=global_k_size,
                active_n=f"({context['active_n']}) * {prod(lanes)}",
                weight_base_offset=emit_local_scalar_offset(weight["abi"], ("0", "0")),
                q6_k_swiglu_up_offset=global_n_size * row_bytes if paired_swiglu else 0,
                destination_base_offset=output_domain["owner_base_offset"],
            )
        else:
            context["q6_k_dp4a"] = True
        weight_abi = weight["abi"]
        context["q6_k_aligned_words"] = (
            weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
        )
    if raw["parameters"].get("q5_k_dp4a"):
        weight_abi = weight["abi"]
        tile = raw["parameters"].get("dp4a_tile_n")
        if (encoding != "Q5_K" or context["activation_quantization"] != "ggml_q8_1_ds4"
                or local_m != 1 or global_k_size % 256 or tile not in (4, 8)
                or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)):
            raise CodegenError("Q5_K DP4A requires one DS4 activation row and dense K256 blocks.")
        context.update(q5_k_dp4a=True, dp4a_tile_n=tile, q5_k_aligned_words=(
            weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
        ))
    q5_v4 = raw["parameters"].get("q5_k_dp4a_v4")
    if q5_v4 or raw["parameters"].get("q5_k_dp4a_v3"):
        weight_abi = weight["abi"]
        from flagmega.codegen.triton.programs.kernel_programs import q5_v4_geometry_supports_k

        supported_k = (q5_v4_geometry_supports_k(raw["parameters"], global_k_size) if q5_v4
                       else global_k_size in (512, 2048))
        if (encoding != "Q5_K" or context["activation_quantization"] != "ggml_q8_1_ds4"
                or local_m != 1 or not supported_k
                or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)):
            raise CodegenError("Direct Q5_K DP4A requires one DS4 activation row and dense weights with supported K geometry.")
        context.update(
            dp4a_tile_n=raw["parameters"]["dp4a_tile_n"],
            dp4a_warps=raw["parameters"]["dp4a_warps"],
            q5_k_aligned_vectors=weight_abi["alignment_bytes"] >= 16 and weight_abi["pool_byte_offset"] % 16 == 0,
        )
        if q5_v4:
            context.update(
                q5_k_dp4a_v4=True,
                q5_v4_cache=raw["parameters"].get("dp4a_cache", ""),
                q5_v4_header=raw["parameters"].get("dp4a_vector_header", True),
                q5_v4_prefetch=raw["parameters"].get("dp4a_prefetch", "none"),
                q5_v4_pipeline=raw["parameters"].get("dp4a_pipeline", False),
                q5_vector_source=(value_abi["scalar_dtype"] == "float32"
                                  and value_abi["alignment_bytes"] >= 16
                                  and value_abi["pool_byte_offset"] % 16 == 0),
            )
        else:
            context["q5_k_dp4a_v3"] = True
    if raw["parameters"].get("q5_k_dp4a_v2"):
        tile = raw["parameters"].get("dp4a_tile_n")
        warps = raw["parameters"].get("dp4a_warps")
        weight_abi = weight["abi"]
        if (encoding != "Q5_K" or context["activation_quantization"] != "ggml_q8_1_ds4"
                or local_m != 1 or global_k_size <= 0 or global_k_size % 512
                or tuple(weight_abi["scalar_storage_strides"]) != (row_bytes, 1)):
            raise CodegenError("Warp Q5_K DP4A requires one DS4 activation row and dense K512 pairs.")
        context.update(q5_k_dp4a_v2=True, dp4a_tile_n=tile, dp4a_warps=warps, q5_k_aligned_words=(
            weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
        ))
    return context


def _iq4_dp4a_context(raw, context, value_abi, weight_abi, n, k, rows, *, gated=False):
    parameters = raw["parameters"]
    tile = parameters.get("dp4a_tile_n")
    v2 = parameters.get("iq4_xs_dp4a_v2", False)
    warps = parameters.get("dp4a_warps")
    valid_geometry = (iq4_v2_geometry_supported(tile, warps, gated=gated) and k == 4096
                      if v2 else tile in (1, 2, 4))
    if (context["weight_encoding"] != "IQ4_XS" or context["activation_quantization"] != "ggml_q8_1_fp32"
            or rows != 1 or not 0 < k <= 4096 or k % 256 or not valid_geometry or n % tile
            or tuple(weight_abi["scalar_storage_strides"]) != (k // 256 * 136, 1)):
        raise CodegenError("IQ4_XS DP4A requires one FP32 Q8_1 activation row and complete row tasks.")
    aligned_words = weight_abi["alignment_bytes"] >= 4 and weight_abi["pool_byte_offset"] % 4 == 0
    result = {"iq4_xs_dp4a": True, "dp4a_tile_n": tile, "iq4_aligned_words": aligned_words}
    if v2:
        if tuple(value_abi["scalar_storage_strides"])[-1] != 1 or context["local_n_capacity"] != n:
            raise CodegenError("Warp IQ4_XS DP4A requires contiguous activations and the full output width.")
        aligned_u64 = weight_abi["alignment_bytes"] >= 8 and weight_abi["pool_byte_offset"] % 8 == 0
        cache = parameters.get("iq4_weight_cache", ".nc")
        if cache not in ("", ".cs", ".nc"):
            raise CodegenError("Unsupported IQ4_XS weight cache modifier.")
        magic_float = parameters.get("iq4_magic_float", False)
        if type(magic_float) is not bool or (magic_float and not gated):
            raise CodegenError("IQ4_XS magic-float decode requires a gated row task.")
        iq4_int8_dp4a = parameters.get("iq4_int8_dp4a", False)
        iq4_exact_div = parameters.get("iq4_exact_div", False)
        iq4_round_to_even = parameters.get("iq4_round_to_even", False)
        if any(type(flag) is not bool for flag in (iq4_int8_dp4a, iq4_exact_div, iq4_round_to_even)):
            raise CodegenError("IQ4_XS integer dot, exact division and rounding flags must be boolean.")
        if iq4_int8_dp4a and (warps > tile or magic_float):
            raise CodegenError("IQ4_XS integer dot requires whole-row tasks without magic-float decode.")
        result.update(iq4_xs_dp4a_v2=True, dp4a_warps=warps,
                      iq4_weight_cache=cache, iq4_magic_float=magic_float,
                      iq4_int8_dp4a=iq4_int8_dp4a, iq4_exact_div=iq4_exact_div,
                      iq4_round_to_even=iq4_round_to_even,
                      iq4_weight_alignment=8 if aligned_u64 else 4 if aligned_words else 1,
                      iq4_wide_source=value_abi["alignment_bytes"] >= 16 and value_abi["pool_byte_offset"] % 16 == 0)
    return result


def _gated_block_fp8_call(raw):
    from flagmega.codegen.triton.renderers.common import dense_row_abi

    value, weight, scale, gate = (_buffer(raw, "inputs", name)
                                  for name in ("value", "weight", "weight_scale", "gate"))
    result = _buffer(raw, "outputs", "result")
    rows, k = dense_row_abi(value["abi"], "float32")
    n, row_bytes = dense_row_abi(weight["abi"], "uint8")
    from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements

    encoding = raw["semantic_attrs"].get("weight_encoding")
    quantization = raw["semantic_attrs"].get("activation_quantization")
    if (encoding, quantization) not in {("IQ4_XS", "ggml_q8_1_fp32"), ("Q4_0", "none"), ("Q8_0", "none")}:
        raise CodegenError("Unsupported gated native weight/activation encoding.")
    elements = block_elements(encoding)
    if (k % elements or row_bytes != k // elements * BLOCK_BYTES[encoding]
            or dense_row_abi(scale["abi"], "float32") != (n, k // elements)
            or dense_row_abi(gate["abi"], "float32") != (rows, 4)
            or dense_row_abi(result["abi"], "float32") != (rows, 4 * n)):
        raise CodegenError("Invalid gated native row or gate ABI.")
    context = {
        "value": _pointer(value), "weight": _pointer(weight), "gate": _pointer(gate), "result": _pointer(result),
        "k": k, "local_m": rows, "local_n_capacity": n, "logical_n": n, "n_gates": 4, "row_bytes": row_bytes,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": raw["semantic_attrs"].get("weight_encoding"),
        "activation_quantization": raw["semantic_attrs"].get("activation_quantization"),
        "writer_active": _canonical_writer_active(result["abi"]),
    }
    if raw["parameters"].get("iq4_xs_dp4a"):
        context.update(_iq4_dp4a_context(raw, context, value["abi"], weight["abi"], n, k, rows, gated=True))
    return context


def _iq4_row_task_context(raw, context, weight_abi, n, k, rows):
    from flagmega.codegen.triton.programs.kernel_programs import iq4_schedule_supports_k

    tile = raw["parameters"].get("dp4a_tile_n")
    if (context["weight_encoding"] != "IQ4_XS" or context["activation_quantization"] != "ggml_q8_1_fp32"
            or rows != 1 or tile < 1 or n % tile or not iq4_schedule_supports_k(raw["parameters"], k)
            or tuple(weight_abi["scalar_storage_strides"]) != (k // 256 * 136, 1)):
        raise CodegenError("IQ4_XS DP4A requires one FP32 Q8_1 activation row and complete row tasks.")
    return _iq4_schedule_context(raw["parameters"])


def _iq4_schedule_context(parameters):
    return {
        "iq4_xs_dp4a": True,
        "dp4a_tile_n": parameters["dp4a_tile_n"],
        "dp4a_warps": parameters.get("dp4a_warps", 4),
        "iq4_schedule": parameters.get("iq4_schedule", "v3"),
        "iq4_exact_div": parameters.get("iq4_exact_div", True),
    }


def _iq4_projection_alignment(value_abi, weight_abi):
    def aligned(abi, width):
        return (abi["alignment_bytes"] >= width and abi["pool_byte_offset"] % width == 0
                and "view_byte_offset" not in abi)

    return {
        "iq4_weight_alignment": next((width for width in (16, 8, 4) if aligned(weight_abi, width)), 1),
        "iq4_wide_source": aligned(value_abi, 16),
    }


def _scaled_accumulation_mode(raw, activation_quantization, block_k):
    """Validate a selected promotion schedule independently of FP8 storage.

    The FMA schedule combines both scales before promoting each raw MMA tile.
    Dequantized BF16 GEMM has no scaled promotion and keeps its own accumulator.
    """
    mode = raw["parameters"].get("scaled_accumulation", "compensated")
    if not isinstance(mode, str) or mode not in {"compensated", "fma"}:
        raise CodegenError("TIR scaled_accumulation must be compensated or fma.")
    cooperative = raw.get("family") in {"block_fp8", "matmul_glu"} and raw.get("variant") == "cooperative_wgmma"
    if mode == "fma" and (
        raw.get("variant") != "mma" and not cooperative
        or activation_quantization not in {"none", "dynamic_fp8_sm90"}
        or activation_quantization == "dynamic_fp8_sm90" and block_k < 32
    ):
        raise CodegenError("TIR scaled FMA requires SM90 MMA quantization and a complete MMA tile.")
    return mode


_BLOCK_FP8_LOCALS = (
    "projected",
    "linear_row", "local_n_tile", "local_n_start", "local_n_offsets", "n_mask", "weight_rows", "scale_rows",
    "destination_offsets",
)

_MATMUL_GLU_LOCALS = (
    "linear_row", "local_n_tile", "local_n_start", "local_n_offsets", "n_mask", "weight_rows", "up_weight_rows",
    "scale_rows", "destination_offsets", "glu_gate", "glu_up",
    # Tile-queue hook locals.
    "queue_counter", "queue_tile", "queue_step", "queue_next", "queue_claim", "queue_rows",
)


def _grid_addressable(abi: Mapping[str, object]) -> bool:
    """Whether every block of the grid can address any element of the buffer.

    The buffer must expose canonical logical coordinates and live in one memory
    instance shared by the whole chip, not in a per-block or per-die copy.
    """
    return (str(abi.get("coordinate_space")) == "canonical_global"
            and str(abi.get("memory_sharing_scope", "chip")) == "chip"
            and str(abi.get("pool_scope", "chip")) != "block"
            and int(abi.get("scalar_lane_count", 1)) == 1)


def _native_glu_global_rows(gate_abi, up_abi, result_abi, row: str, global_n_size: int) -> dict[str, object] | None:
    """Global-row addressing of a native GGUF MatMulGlu, when every block may use it.

    A schedule that hands any output row to any block (the tile-queue hook)
    needs both weights and the result to be grid-addressable. Each buffer is
    addressed through its own ABI, so gate and up keep independent layouts.
    """
    if not all(_grid_addressable(abi) for abi in (gate_abi, up_abi, result_abi)):
        return None
    if len(_static_shape(result_abi, "logical_shape")) != 2 or _static_shape(result_abi, "logical_shape")[0] != 1:
        return None
    return {
        "total": global_n_size,
        "row": row,
        "gate_weight_row_offset": emit_global_scalar_offset(gate_abi, (row, "0")),
        "up_weight_row_offset": emit_global_scalar_offset(up_abi, (row, "0")),
        "destination_offset": emit_global_scalar_offset(result_abi, ("0", row)),
    }


def _scoped_local_names(raw, names: Sequence[str]) -> dict[str, str]:
    """Map each kernel-local name to one that no bound argument of ``raw`` uses.

    A rendered call function binds its parameters to runtime argument names
    taken from editable IR values. A local that reuses one of them would
    rebind that argument, so a clashing local gets the first free ``_<n>``
    suffix instead.
    """
    taken = set(_call_runtime_arguments(raw))
    scoped: dict[str, str] = {}
    for name in names:
        candidate, suffix = name, 0
        while candidate in taken:
            suffix += 1
            candidate = f"{name}_{suffix}"
        taken.add(candidate)
        scoped[name] = candidate
    return scoped


def _matmul_glu_call(raw) -> dict[str, object]:
    value = _buffer(raw, "inputs", "value")
    gate_weight = _buffer(raw, "inputs", "gate_weight")
    up_weight = _buffer(raw, "inputs", "up_weight")
    gate_scale = _buffer(raw, "inputs", "gate_scale")
    up_scale = _buffer(raw, "inputs", "up_scale")
    result = _buffer(raw, "outputs", "result")
    value_shape = _static_shape(value["abi"], "logical_shape")
    value_local = _static_shape(value["abi"], "local_capacity_shape")
    result_abi = result["abi"]
    result_local = _static_shape(result_abi, "local_capacity_shape")
    if len(value_shape) != 2 or len(result_local) != 2:
        raise CodegenError("TIR MatMulGlu renderer requires rank-two GEMV buffers.")
    local_names = _scoped_local_names(raw, _MATMUL_GLU_LOCALS)
    local_n = local_names["local_n_offsets"]
    # Same row contract as block_fp8: the SIMT template replays decode-1's K
    # order once per owner-local row; every other variant stays single-row.
    local_m = prod(result_local[:-1], start=1)
    multirow_capable = raw.get("family") == "matmul_glu" and raw.get("variant") == "simt"
    if local_m != 1 and not multirow_capable:
        raise CodegenError(
            f"TIR MatMulGlu {raw.get('variant')!r} variant requires exactly one "
            f"owner-local row; got {local_m}."
        )
    if local_m > _MAX_OWNER_LOCAL_ROWS and raw.get("platform") != "hexagon":
        raise CodegenError(
            "TIR MatMulGlu supports at most "
            f"{_MAX_OWNER_LOCAL_ROWS} owner-local rows; got {local_m}."
        )
    if local_m != 1 and prod(value_local[:-1], start=1) != local_m:
        raise CodegenError("TIR MatMulGlu activation/result owner-local rows must match.")
    row_coordinate = local_names["linear_row"] if local_m != 1 else None
    output_domain = _scalar_last_axis_domain(
        result_abi, local_n, owner="TIR MatMulGlu output", row_coordinate=row_coordinate
    )
    value_domain = _scalar_last_axis_domain(
        value["abi"], "0", owner="TIR MatMulGlu activation", row_coordinate=row_coordinate
    )
    global_n = emit_logical_coordinate(result_abi, 1, ("0", local_n))
    global_k_size = _scalar_logical_axis_extent(value["abi"], -1)
    global_n_size = _scalar_logical_axis_extent(result_abi, -1)
    block_n, block_k = _semantic_weight_block_shape(
        raw,
        scales=(gate_scale["abi"], up_scale["abi"]),
        global_n=global_n_size,
        global_k=global_k_size,
        owner="TIR MatMulGlu",
    )
    gate_encoding = raw.get("semantic_attrs", {}).get("gate_weight_encoding")
    up_encoding = raw.get("semantic_attrs", {}).get("up_weight_encoding")
    if gate_encoding != up_encoding:
        raise CodegenError("Native GGUF MatMulGlu requires matching gate/up encodings.")
    supported = (None, *BLOCK_BYTES) if raw.get("platform") == "hexagon" else (None, "IQ4_XS", "Q4_K")
    if gate_encoding not in supported:
        raise CodegenError(f"Unsupported native GGUF MatMulGlu encoding {gate_encoding!r}.")
    try:
        precision = normalize_glu_activation_quantization(raw.get("semantic_attrs", {}), "TIR MatMulGlu")
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    q8_activations = precision.get("activation_quantization") == "q8_1_rne"
    if q8_activations and (gate_encoding != "IQ4_XS" or value["abi"]["scalar_dtype"] != "bfloat16"
                           or int(value["abi"].get("scalar_lane_count", 1)) != 1):
        raise CodegenError("TIR MatMulGlu q8_1_rne activations require scalar BF16 activations and IQ4_XS weights.")
    native_activations = _require_native_activation(precision, (value["abi"], ), "TIR MatMulGlu")
    if precision and not (q8_activations or native_activations) and (value["abi"]["scalar_dtype"] != "bfloat16"
                      or int(value["abi"].get("scalar_lane_count", 1)) != 1
                      or any(weight["abi"]["scalar_dtype"] != "float8_e4m3fn"
                             for weight in (gate_weight, up_weight))
                      or any(scale["abi"]["scalar_dtype"] != "float32"
                             or int(scale["abi"].get("scalar_lane_count", 1)) != 1
                             for scale in (gate_scale, up_scale))):
        raise CodegenError("SM90 reciprocal MatMulGlu requires scalar BF16 activations, FP8 weights and FP32 scales.")
    if gate_encoding is not None:
        elements = block_elements(gate_encoding)
        if global_k_size % elements:
            raise CodegenError(f"Native GGUF quantized MatMulGlu requires K divisible by {elements}.")
        if value_domain["capacity"] != global_k_size:
            # The packed kernel walks whole GGUF blocks from K = 0.
            raise CodegenError("Native GGUF quantized MatMulGlu requires an unsharded K axis.")
    # Each UINT8 row of a native GGUF weight holds one output row's packed blocks,
    # and the gate and up weights may be stored in different owner-local layouts.
    if gate_encoding is None:
        weight_row_offset = emit_local_scalar_offset(gate_weight["abi"], (local_n, "0"))
        up_weight_row_offset = emit_local_scalar_offset(up_weight["abi"], (local_n, "0"))
    else:
        weight_row_offset = _native_gguf_row_start(gate_weight["abi"], local_n, "Native GGUF quantized MatMulGlu")
        up_weight_row_offset = _native_gguf_row_start(up_weight["abi"], local_n, "Native GGUF quantized MatMulGlu")
    context = {
        "value": _pointer(value),
        "value_row": (
            _pointer(value) if local_m == 1
            else f"({_pointer(value)} + ({value_domain['offset']}))"
        ),
        "local_m": local_m,
        "local_names": local_names,
        "gate_weight": _pointer(gate_weight),
        "up_weight": _pointer(up_weight),
        "gate_scale": _pointer(gate_scale),
        "up_scale": _pointer(up_scale),
        "result": _pointer(result),
        "local_n_capacity": result_local[-1],
        "active_n": emit_active_extent(result_abi, 1),
        "global_n": global_n,
        "weight_row_offset": weight_row_offset,
        "up_weight_row_offset": up_weight_row_offset,
        "gate_clamp_max": repr(raw.get("semantic_attrs", {}).get("gate_clamp_max")),
        "up_clamp": repr(raw.get("semantic_attrs", {}).get("up_clamp")),
        "scaled_accumulation": _scaled_accumulation_mode(
            raw, precision.get("activation_quantization", "dynamic_fp8"), block_k
        ),
        "activation_quantization": precision.get("activation_quantization", "dynamic_fp8"),
        "scale_row_offset": emit_global_scalar_offset(
            gate_scale["abi"],
            (f"({global_n}) // {block_n}", "0"),
        ),
        "destination_offset": output_domain["offset"],
        "n_mask": (
            f"{local_n} < ({emit_active_extent(result_abi, 1)})"
            if local_m == 1
            else output_domain["active"]
        ),
        "global_rows": (
            _native_glu_global_rows(gate_weight["abi"], up_weight["abi"], result_abi, local_names["queue_rows"],
                                    global_n_size)
            if gate_encoding is not None and local_m == 1 else None
        ),
        "k": global_k_size,
        "block_k": block_k,
        "tile_n": int(raw["parameters"]["tile_n"]),
        "weight_encoding": gate_encoding,
    }
    if local_m > 1:
        context["source_row_offset"] = value_domain["offset"]
    if raw.get("variant") == "cooperative_wgmma":
        from flagmega.codegen.triton.renderers.quantized.matmul_glu_cooperative_renderer import cooperative_glu_context

        return cooperative_glu_context(raw, context, {
            "value": value, "gate_weight": gate_weight, "up_weight": up_weight,
            "gate_scale": gate_scale, "up_scale": up_scale,
        }, result)
    return context
