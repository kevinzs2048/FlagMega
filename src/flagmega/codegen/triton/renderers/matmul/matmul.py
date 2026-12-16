# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Matmul call rendering for bufferized Triton."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from flagmega.codegen.safe_expr import parse_arithmetic_expr
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _bounded_vector_tile,
    _buffer,
    _buffer_from_formals,
    _next_power_of_two,
    _parameter,
    _pointer,
    _scalar_last_axis_domain,
    _scalar_logical_axis_extent,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _partial_group_owner_expression_for_axes,
)
from flagmega.codegen.triton.descriptors.tensor_descriptor_planner import (
    packed_distributed_tensor_map_table_request,
    packed_owner_prefix_tensor_map_table_request,
)
from flagmega.errors import CodegenError
from math import prod


def _dense_matmul_mma_call(raw) -> dict[str, object]:
    """Render a bf16 WMMA GEMM (M>1) dense_matmul: M is a tile, not a row loop,
    so the weight tile is read once and reused across BM rows via tl.dot."""
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    if raw["parameters"].get("packed_layout") is not None:
        raise CodegenError("DenseMatMul mma requires a logical (unpacked) RHS.")
    source_shape = _static_shape(source_abi, "local_capacity_shape")
    result_shape = _static_shape(result_abi, "local_capacity_shape")
    local_m = prod(source_shape[:-1], start=1)
    k_lanes = int(source_abi.get("scalar_lane_count", 1))
    n_lanes = int(result_abi.get("scalar_lane_count", 1))
    local_k = source_shape[-1] * k_lanes
    local_n = result_shape[-1] * n_lanes
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    weight_shape = _static_shape(weight_abi, "logical_shape")
    transpose_b = bool(raw.get("semantic_attrs", {}).get("transpose_b", False))
    weight_lanes = int(weight_abi.get("scalar_lane_count", 1))
    n_axis = 0 if transpose_b else 1
    if weight_lanes != 1 and (raw.get("semantic_op") != "math.vectorized_matmul"
                              or tuple(raw["semantic_attrs"].get("rhs_axes", ())) != (n_axis,)
                              or len(weight_abi.get("scalar_lane_shape", ())) != 1):
        raise CodegenError("TIR DenseMatMul mma can only consume a vector RHS packed along N.")
    expected = (global_n // weight_lanes, global_k) if transpose_b else (global_k, global_n // weight_lanes)
    if len(weight_shape) != 2 or weight_shape != expected or global_n % weight_lanes:
        raise CodegenError("TIR DenseMatMul mma RHS shape disagrees with MxK@KxN contract.")
    # 2D owner-local tile offsets: M as arange rows (dense_m_offsets[:, None]),
    # the contracted/output axis as the last axis (dense_*_offsets[None, :]).
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets[None, :]",
        owner="DenseMatMul mma lhs", row_coordinate="dense_m_offsets[:, None]")
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets[None, :]",
        owner="DenseMatMul mma result", row_coordinate="dense_m_offsets[:, None]")
    # M-independent (1D) global N/K coordinates for the weight tile (row=0).
    global_k_axis = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets", owner="DenseMatMul mma lhs K", row_coordinate="0")
    global_n_axis = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets", owner="DenseMatMul mma result N", row_coordinate="0")
    weight_pointer, weight_offset = _dense_weight_access(
        weight, packed_layout=None, transpose_b=transpose_b,
        local_n="dense_local_n_offsets[:, None]",
        local_k="dense_local_k_offsets[None, :]",
        global_n="dense_global_n[:, None]",
        global_k="dense_global_k[None, :]",
    )
    block_k = max(16, _bounded_vector_tile(raw["parameters"]["block_k"], local_k, name="mma K tile"))
    tile_n = max(16, _bounded_vector_tile(raw["parameters"]["tile_n"], local_n, name="mma N tile"))
    return {
        "source": _pointer(source),
        "weight": weight_pointer,
        "result": _pointer(result),
        "local_m_capacity": local_m,
        # tl.arange / the accumulator shape must be a power of two, but M (prefill
        # token rows, or a standalone matmul's M=3/M=17) need not be. Round the M
        # tile up to the next power of two; m_mask (< m_active_extent) drops the
        # padding rows on load and store, so results are unaffected.
        "local_m_padded": 1 << (local_m - 1).bit_length(),
        "block_m": min(64, max(16, 1 << (local_m - 1).bit_length())),
        "local_k_capacity": local_k,
        "local_n_capacity": local_n,
        "tile_n": tile_n,
        "block_k": block_k,
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "weight_offset": weight_offset,
        "global_n": global_n_axis["global_scalar"],
        "global_k": global_k_axis["global_scalar"],
        "m_active_extent": emit_active_extent(source_abi, 0),
        "k_active_extent": f"({emit_active_extent(source_abi, len(source_shape) - 1)}) * {k_lanes}",
        "n_active_extent": f"({emit_active_extent(result_abi, len(result_shape) - 1)}) * {n_lanes}",
        "writer_active": _canonical_writer_active(result_abi),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _split_n_gemv_call(raw):
    from flagmega.ir.launch_recipe import TaskLaunchRecipe

    glu = raw["family"] == "dense_matmul_glu"
    lhs = _buffer(raw, "inputs", "value" if glu else "lhs")
    rhs = _buffer(raw, "inputs", "gate_weight" if glu else "rhs")
    result = _buffer(raw, "outputs", "result")
    lhs_abi, rhs_abi, result_abi = (value["abi"] for value in (lhs, rhs, result))
    source = _scalar_last_axis_domain(lhs_abi, "_fm_k", owner="Split-N GEMV lhs")
    output = _scalar_last_axis_domain(result_abi, "_fm_n", owner="Split-N GEMV result")
    k, n = source["capacity"], output["capacity"]
    params = raw["parameters"]
    tile_n, block_k = params["tile_n"], params["block_k"]
    recipe = TaskLaunchRecipe.from_data(params.get("task_mapping"))
    attrs = raw["semantic_attrs"]
    transpose_b = glu or attrs.get("transpose_b", False)
    mixed_f32_bf16 = lhs_abi["scalar_dtype"] == "float32" and rhs_abi["scalar_dtype"] == "bfloat16"
    if (attrs.get("transpose_a") or not transpose_b and lhs_abi["scalar_dtype"] == "float32"
            or lhs_abi["scalar_dtype"] not in ("float32", "bfloat16", "float16")
            or (lhs_abi["scalar_dtype"] != rhs_abi["scalar_dtype"] and not mixed_f32_bf16)
            or result_abi["scalar_dtype"] not in (lhs_abi["scalar_dtype"], "float32")
            or any(abi.get("scalar_lane_count", 1) != 1 for abi in (lhs_abi, rhs_abi, result_abi))
            or _static_shape(lhs_abi, "logical_shape") != (1, k)
            or _static_shape(result_abi, "logical_shape") != (1, n)
            or _static_shape(rhs_abi, "logical_shape") != ((n, k) if transpose_b else (k, n))
            or recipe != TaskLaunchRecipe(n, tile_n, "ordinary")):
        raise CodegenError("Split-N GEMV requires complete scalar rows and one CTA per N tile.")
    weight, weight_offset = _dense_weight_access(
        rhs, packed_layout=None, transpose_b=transpose_b, local_n="_fm_n", local_k="_fm_k",
        global_n=output["global_scalar"], global_k=source["global_scalar"],
    )
    local_n, local_k = "_fm_n[:, None]", "_fm_k[None, :]"
    n_axis = _scalar_last_axis_domain(result_abi, local_n, owner="Split-N GEMV result")
    k_axis = _scalar_last_axis_domain(lhs_abi, local_k, owner="Split-N GEMV lhs")
    _, weight_offset_2d = _dense_weight_access(
        rhs, packed_layout=None, transpose_b=transpose_b, local_n=local_n, local_k=local_k,
        global_n=n_axis["global_scalar"], global_k=k_axis["global_scalar"],
    )
    epilogue = {}
    if glu:
        up = _buffer(raw, "inputs", "up_weight")
        if (_static_shape(up["abi"], "logical_shape") != (n, k)
                or up["abi"]["scalar_dtype"] != rhs_abi["scalar_dtype"]):
            raise CodegenError("Split-N GLU requires matching gate and up weights.")
        up_pointer, up_offset = _dense_weight_access(
            up, packed_layout=None, transpose_b=True, local_n="_fm_n", local_k="_fm_k",
            global_n=output["global_scalar"], global_k=source["global_scalar"],
        )
        epilogue = {
            "up_weight": up_pointer, "up_offset": up_offset,
            "round_activation": attrs.get("round_activation", True),
            "gate_clamp_max": attrs.get("gate_clamp_max"),
            "up_clamp": attrs.get("up_clamp"),
        }
    return {
        **epilogue,
        "weight_offset_2d": weight_offset_2d,
        "source": _pointer(lhs), "weight": weight, "result": _pointer(result),
        "source_offset": source["offset"], "weight_offset": weight_offset, "result_offset": output["offset"],
        "source_active": source["active"], "result_active": output["active"],
        "low_precision": lhs_abi["scalar_dtype"] != "float32",
        "writer_active": _canonical_writer_active(result_abi),
        "n": n, "k": k, "tile_n": tile_n, "block_k": block_k,
        "eviction_policy": params.get("eviction_policy"),
        "output_type": _triton_dtype(result_abi["scalar_dtype"]),
    }


def _warp_gemv_call(raw):
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer(raw, "inputs", "rhs")
    result = _buffer(raw, "outputs", "result")
    tile_n = raw["parameters"]["tile_n"]
    n, k = _static_shape(weight["abi"], "logical_shape")
    for binding, shape, strides in ((source, (1, k), (k, 1)), (weight, (n, k), (k, 1)),
                                    (result, (1, n), (n, 1))):
        abi = binding["abi"]
        if (_static_shape(abi, "local_capacity_shape") != shape
                or tuple(abi["scalar_storage_strides"]) != strides or abi.get("scalar_lane_count", 1) != 1):
            raise CodegenError("Warp GEMV requires contiguous, unsharded scalar operand rows.")
    if not raw["semantic_attrs"].get("round_product") or n % tile_n:
        raise CodegenError("Warp GEMV requires rounded products and complete output tiles.")
    return {"source": _pointer(source), "weight": _pointer(weight), "result": _pointer(result),
            "k": k, "local_n_capacity": n, "tile_n": tile_n, "block_k": _next_power_of_two(k),
            "product_dtype": _triton_dtype(str(source["abi"]["scalar_dtype"]))}


def _dense_matmul_call(raw) -> dict[str, object]:
    if raw["variant"] == "warp_gemv":
        return _warp_gemv_call(raw)
    from flagmega.codegen.triton.layout.fusion import producer_post_program
    if str(raw.get("semantic_op", "")) == 'ftt.matmul_norm_stats':
        return _dense_matmul_norm_stats_call(raw)
    # A split carry is a different mathematical order, never an implementation
    # choice for relaxed or complete-K MMA semantics (including direct TIR).
    split_order = "split_k4_k32_mma_k16_pairtree"
    split_mode = raw.get("parameters", {}).get("accumulation_mode") == "split_k4_mma"
    if (split_mode or raw.get("semantic_attrs", {}).get("reduction_order") == split_order
            or raw.get("facts", {}).get("split_k4_ordered_mma_accumulation") is True):
        if (
            not split_mode
            or raw.get("semantic_attrs", {}).get("reduction_order") != split_order
            or raw.get("variant") != "packed_tensor_descriptor_smem_pipeline_gemv"
            or raw.get("semantic_op") != 'ftt.packed_matmul'
            or raw.get("facts", {}).get("split_k4_ordered_mma_accumulation") is not True
            or raw.get("facts", {}).get("ordered_mma_accumulation", False)
        ):
            raise CodegenError("Split-K4 descriptor MMA requires its exact semantic order, variant, and unique fact.")
    variant = str(raw["variant"])
    if variant == "split_n_gemv":
        return _split_n_gemv_call(raw)
    if ("mma_rhs_load" in raw.get("parameters", {})
            and variant != "packed_tensor_descriptor_smem_pipeline_gemv"):
        raise CodegenError("Direct MMA RHS load requires the packed descriptor pipeline.")
    if (raw.get("semantic_attrs", {}).get("post_ops")
            and raw["semantic_attrs"].get("output_data_type") == "bfloat16"
            and variant not in {"packed_k_major_gemv", "packed_tensor_descriptor_smem_pipeline_gemv"}):
        raise CodegenError(f"DenseMatMul variant {variant!r} has no BF16 projection widening epilogue.")
    if str(raw["variant"]) == "mma":
        return _dense_matmul_mma_call(raw)
    source = _buffer(raw, "inputs", "lhs")
    weight = _buffer_from_formals(raw, "inputs", ("rhs", "weight"))
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    result_abi = result["abi"]
    source_rows = _static_shape(source_abi, "local_capacity_shape")[:-1]
    if source_rows != _static_shape(result_abi, "local_capacity_shape")[:-1]:
        raise CodegenError("DenseMatMul lhs/result owner-local row domains must match.")
    local_m = prod(source_rows, start=1)
    row_coordinate = "dense_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_local_k_offsets", owner="DenseMatMul lhs", row_coordinate=row_coordinate
    )
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_local_n_offsets", owner="DenseMatMul result", row_coordinate=row_coordinate
    )
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    packed_layout = raw["parameters"].get("packed_layout")
    if packed_layout is not None:
        if str(packed_layout) != "k_major_n8_k16":
            raise CodegenError(
                f"TIR DenseMatMul has unsupported packed layout {packed_layout!r}."
            )
        _verify_k_major_n8_k16_weight(weight_abi, global_n, global_k)
    else:
        weight_shape = _static_shape(weight_abi, "logical_shape")
        if len(weight_shape) != 2:
            raise CodegenError("TIR DenseMatMul logical RHS must be rank two.")
        attrs = raw.get("semantic_attrs", {})
        transpose_b = bool(attrs.get("transpose_b", False))
        # A VectorizedMatMul RHS is the zero-copy N-major lane view of the
        # logical weight: its ABI keeps the packed extents plus the lane
        # count of the packed axis, which is axis zero under transpose_b and
        # axis one otherwise.
        weight_lanes = int(weight_abi.get("scalar_lane_count", 1))
        if weight_lanes != 1:
            if str(raw.get("semantic_op", "")) != "math.vectorized_matmul":
                raise CodegenError(
                    "A typed-vector DenseMatMul RHS requires the semantic "
                    "math.vectorized_matmul contract."
                )
            rhs_axes = tuple(int(axis) for axis in attrs.get("rhs_axes", ()))
            n_axis = 0 if transpose_b else 1
            if rhs_axes != (n_axis,) or len(weight_abi.get("scalar_lane_shape", ())) != 1:
                raise CodegenError(
                    "TIR DenseMatMul generic vector RHS must pack only its logical N axis."
                )
            packed_n = weight_shape[0] if transpose_b else weight_shape[1]
            if global_n != packed_n * weight_lanes:
                raise CodegenError(
                    "TIR DenseMatMul RHS shape disagrees with its logical MxK @ KxN "
                    f"contract: {weight_shape} (lanes {weight_lanes}) != N {global_n}, K {global_k}."
                )
        else:
            expected = (global_n, global_k) if transpose_b else (global_k, global_n)
            if weight_shape != expected:
                raise CodegenError(
                    "TIR DenseMatMul RHS shape disagrees with its logical MxK @ KxN "
                    f"contract: {weight_shape} != {expected}."
                )
    weight_pointer, weight_offset = _dense_weight_access(
        weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=bool(raw.get("semantic_attrs", {}).get("transpose_b", False)),
        local_n="dense_local_n_offsets[:, None]",
        local_k="dense_local_k_offsets[None, :]",
        global_n="dense_global_n[:, None]",
        global_k="dense_global_k[None, :]",
    )
    helper_by_variant = {
        "gemv": "_flagmega_dense_matmul_gemv_accumulate",
        "tensor_descriptor_gemv": (
            "_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"
        ),
        "tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"
        ),
        "tensor_descriptor_smem_pipeline_aux_gemv": (
            "_flagmega_dense_matmul_tensor_descriptor_gemv_accumulate"
        ),
        "packed_k_major_gemv": (
            "_flagmega_dense_matmul_packed_k_major_gemv_accumulate"
        ),
        "packed_k_major_mma": None,
        "packed_k_major_mma_accumulator": None,
        "packed_k_major_mma_prefetch": None,
        "packed_k_major_threaded_fma": None,
        "packed_tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_packed_tensor_descriptor_smem_pipeline_accumulate"
        ),
        "split_k_gemv": "_flagmega_dense_matmul_split_k_gemv_accumulate",
        "split_k_packed_k_major_gemv": (
            "_flagmega_dense_matmul_split_k_packed_k_major_gemv_accumulate"
        ),
        "split_k_n_packed_k_major_gemv": (
            "_flagmega_dense_matmul_split_k_n_packed_k_major_gemv_accumulate"
        ),
    }
    reduction_tile = raw["parameters"][
        "split_k_block_k" if variant.startswith("split_k") else "block_k"
    ]
    try:
        accumulate_helper = helper_by_variant[variant]
    except KeyError as error:
        raise CodegenError(
            f"TIR DenseMatMul variant {variant!r} has no local-shard template ABI."
        ) from error
    block_k = _bounded_vector_tile(
        reduction_tile,
        source_domain["capacity"],
        name="DenseMatMul reduction tile",
    )
    tile_n = _bounded_vector_tile(
        raw["parameters"]["tile_n"],
        result_domain["capacity"],
        name="DenseMatMul output tile",
    )
    if variant in {"packed_k_major_mma", "packed_k_major_mma_prefetch", "packed_k_major_mma_accumulator"}:
        expected_output = {"float32", "bfloat16"} if variant == "packed_k_major_mma_accumulator" else {"bfloat16"}
        if (source_abi["scalar_dtype"] != "bfloat16" or weight_abi["scalar_dtype"] != "bfloat16"
                or result_abi["scalar_dtype"] not in expected_output):
            raise CodegenError(f"Packed BF16 MMA requires BF16 operands and {expected_output} result.")
        if source_domain["capacity"] != global_k:
            raise CodegenError("Packed BF16 MMA requires the complete logical reduction on each owner.")
        # Tensor Core dimensions stay legal even for smaller owner tails.
        block_k = max(32, block_k)
        tile_n = max(16, tile_n)
    descriptor_requests = ()
    descriptor_variants = {
        "tensor_descriptor_gemv",
        "tensor_descriptor_smem_pipeline_gemv",
        "tensor_descriptor_smem_pipeline_aux_gemv",
        "packed_tensor_descriptor_smem_pipeline_gemv",
    }
    if variant in descriptor_variants:
        descriptor_kind = str(
            raw["parameters"].get("descriptor_kind", "single")
        )
        # A descriptor table names one resident owner component per entry, so it
        # describes the local shape of whatever storage the weight has. A single
        # map spans the canonical tensor and therefore needs canonical storage.
        chip_local_table = (
            descriptor_kind == "table"
            and str(weight_abi.get("storage_kind"))
            in {"compact_per_chip", "compact_per_owner"}
        )
        if (
            not chip_local_table
            and str(weight_abi.get("coordinate_space")) != "canonical_global"
        ):
            raise CodegenError(
                "Tensor-descriptor DenseMatMul requires canonical-global RHS storage."
            )
        weight_shape = _static_shape(
            weight_abi,
            "local_capacity_shape" if chip_local_table else "logical_shape",
        )
        weight_strides = _static_shape(weight_abi, "scalar_storage_strides")
        transpose_b = bool(raw.get("semantic_attrs", {}).get("transpose_b", False))
        packed_descriptor = (
            variant == "packed_tensor_descriptor_smem_pipeline_gemv"
        )
        if packed_descriptor:
            if packed_layout != "k_major_n8_k16":
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires "
                    "k_major_n8_k16 RHS storage."
                )
            if tuple(weight_abi.get("scalar_lane_shape", ())) != (8, 2, 8):
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires typed "
                    "VectorType(N8,KPack2,KVector8) storage."
                )
            expected_strides = (weight_shape[1] * 128, 128)
            if len(weight_shape) != 2 or weight_strides != expected_strides:
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul requires a contiguous "
                    "[K/16,N/8] vector backing."
                )
            if tile_n % 8 or block_k % 16:
                raise CodegenError(
                    "Packed tensor-descriptor DenseMatMul tile does not preserve "
                    "its N8/K16 atoms."
                )
            # Preserve the vector backing byte order while exposing a
            # 128-byte contiguous TMA axis, matching [N, KPack, KVector]
            # flattened as [KPack, N*KVector].
            descriptor_shape = (*weight_shape, 2, 64)
            descriptor_strides = (*weight_strides, 64, 1)
            descriptor_block_shape = (block_k // 16, tile_n // 8, 2, 64)
        else:
            if packed_layout is not None:
                raise CodegenError(
                    "Logical tensor-descriptor DenseMatMul requires an unpacked RHS."
                )
            if int(weight_abi.get("scalar_lane_count", 1)) != 1:
                raise CodegenError(
                    "Logical tensor-descriptor DenseMatMul requires a scalar RHS dtype."
                )
            if weight_strides[-1] != 1:
                raise CodegenError(
                    "Logical tensor-descriptor DenseMatMul requires a contiguous RHS inner axis."
                )
            if (
                variant in {
                    "tensor_descriptor_smem_pipeline_gemv",
                    "tensor_descriptor_smem_pipeline_aux_gemv",
                }
                and not transpose_b
            ):
                raise CodegenError(
                    "Tensor-descriptor Shared pipeline DenseMatMul requires "
                    "transpose_b=True so each TMA tile is contiguous N x K."
                )
            descriptor_shape = weight_shape
            descriptor_strides = weight_strides
            descriptor_block_shape = (
                (tile_n, block_k) if transpose_b else (block_k, tile_n)
            )
        descriptor_offset_bytes = (
            int(weight_abi["pool_byte_offset"])
            if str(weight_abi.get("storage")) in {"rdata", "workspace"}
            else 0
        )
        if descriptor_kind == "table":
            if not packed_descriptor:
                raise CodegenError(
                    "DenseMatMul tensor-map tables currently require packed RHS storage."
                )
            descriptor_requests = (
                packed_distributed_tensor_map_table_request(
                    weight_abi,
                    parameter="weight_descriptor",
                    source=str(weight["runtime_argument"]),
                    offset_bytes=descriptor_offset_bytes,
                    descriptor_shape=descriptor_shape,
                    descriptor_strides=descriptor_strides,
                    block_shape=descriptor_block_shape,
                ),
            )
        elif descriptor_kind == "single":
            descriptor_requests = ({
                "parameter": "weight_descriptor",
                "source": str(weight["runtime_argument"]),
                "kind": "single",
                "offset_bytes": descriptor_offset_bytes,
                "dtype": str(weight_abi["scalar_dtype"]),
                "shape": descriptor_shape,
                "strides": descriptor_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in descriptor_shape),
                "padding": "zero",
            },)
        else:
            raise CodegenError(
                f"DenseMatMul has unsupported descriptor kind {descriptor_kind!r}."
            )
    result = {
        **producer_post_program(raw, "dense_accumulator" if variant == "packed_tensor_descriptor_smem_pipeline_gemv"
                                else "dense_result"),
        "source": _pointer(source),
        "weight": weight_pointer,
        "result": _pointer(result),
        "local_k_capacity": source_domain["capacity"],
        "local_n_capacity": result_domain["capacity"],
        "local_m_capacity": local_m,
        "source_active": source_domain["active"],
        "source_owner_active": source_domain["owner_active"],
        "source_active_extent": source_domain["physical_active_extent"],
        "source_lane_count": source_domain["lane_count"],
        "source_owner_offset": source_domain["owner_base_offset"],
        "source_local_offset": source_domain["local_offset"],
        "result_active": result_domain["active"],
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "global_k": source_domain["global_scalar"],
        "global_n": result_domain["global_scalar"],
        "global_k_size": global_k,
        "global_n_size": global_n,
        "weight_offset": weight_offset,
        "weight_k_contiguity": (
            _k_major_n8_k16_k_contiguity(
                weight_abi, source_abi,
                local_k_capacity=source_domain["capacity"], block_k=block_k,
            )
            if packed_layout == "k_major_n8_k16" else 1
        ),
        "packed_layout": None if packed_layout is None else str(packed_layout),
        # weight_offset counts scalar elements, also for typed-vector storage.
        "weight_itemsize": (
            int(weight_abi["scalar_itemsize"]) if "scalar_itemsize" in weight_abi else None
        ),
        "accumulate_helper": accumulate_helper,
        "block_k": block_k,
        "tile_n": tile_n,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
        "host_tensor_descriptor_requests": descriptor_requests,
    }
    if variant == "packed_k_major_mma_accumulator":
        splits = raw["parameters"].get("accumulation_splits", 1)
        if (type(splits) is not int or splits <= 0 or splits & (splits - 1)
                or (splits > 1 and global_k % (splits * block_k))):
            raise CodegenError("MMA accumulator splits require a positive power of two and complete K tiles.")
        load_layout = raw["parameters"].get("weight_load_layout", "mma")
        if load_layout not in ("mma", "coalesced"):
            raise CodegenError("MMA accumulator weight_load_layout must be 'mma' or 'coalesced'.")
        result.update(accumulation_splits=splits, partition_k=global_k // splits,
                      coalesced_weight_load=load_layout == "coalesced")
    if variant == "packed_k_major_mma_prefetch":
        from flagmega.codegen.triton.renderers.matmul.dense_matmul_renderer import mma_prefetch_context

        result.update(mma_prefetch_context(raw["parameters"], result))
    if variant == "packed_k_major_threaded_fma":
        dot_lanes = int(raw["parameters"]["dot_lanes"])
        values_per_lane = int(raw["parameters"]["values_per_lane"])
        if (source_abi["scalar_dtype"] != "bfloat16" or weight_abi["scalar_dtype"] != "bfloat16"
                or result_abi["scalar_dtype"] != "float32" or source_domain["capacity"] != global_k
                or dot_lanes < 32 or dot_lanes & (dot_lanes - 1)
                or values_per_lane <= 0 or block_k != dot_lanes * values_per_lane
                or global_k % block_k):
            raise CodegenError("Threaded FMA requires BF16 operands, FP32 output and complete reduction chunks.")
        result.update(dot_lanes=dot_lanes, dot_warps=dot_lanes // 32, values_per_lane=values_per_lane)
        load_layout = raw["parameters"].get("weight_load_layout", "scalar")
        if load_layout not in ("scalar", "register8"):
            raise CodegenError("Threaded FMA weight_load_layout must be scalar or register8.")
        if load_layout == "register8" and (dot_lanes != 128 or values_per_lane != 8):
            raise CodegenError("Register8 FMA requires 128 lanes with eight ordered values per lane.")
        result["threaded_register8"] = load_layout == "register8"
        subtile = raw["parameters"].get("scalar_store_subtile_n", tile_n)
        if type(subtile) is not int or subtile <= 0 or subtile > tile_n or tile_n % subtile:
            raise CodegenError("Threaded FMA scalar store subtile must divide the logical vector tile.")
        if subtile != tile_n and load_layout != "register8":
            raise CodegenError("Threaded FMA subvector cooperation requires register8 loads.")
        result.update(threaded_work_n=subtile, threaded_subtasks=tile_n // subtile)


    if descriptor_requests:
        descriptor_n_offset = _scalar_last_axis_domain(
            result_abi,
            "dense_local_n_start",
            owner="DenseMatMul descriptor result",
            row_coordinate=row_coordinate,
        )["global_scalar"]
        descriptor_k_offset = _scalar_last_axis_domain(
            source_abi,
            "dense_local_k_start",
            owner="DenseMatMul descriptor lhs",
            row_coordinate=row_coordinate,
        )["global_scalar"]
        result.update({
            "weight_descriptor": "weight_descriptor",
            "descriptor_kind": descriptor_kind,
            "descriptor_n_offset": (
                "tl.full((), (dense_local_n_start), tl.int32)"
                if descriptor_kind == "table"
                else f"tl.full((), ({descriptor_n_offset}), tl.int32)"
            ),
            "descriptor_k_offset": (
                "tl.full((), (dense_local_k_start), tl.int32)"
                if descriptor_kind == "table"
                else f"tl.full((), ({descriptor_k_offset}), tl.int32)"
            ),
            "transpose_b": bool(
                raw.get("semantic_attrs", {}).get("transpose_b", False)
            ),
        })
        if packed_descriptor:
            packed_k_offset = (
                "dense_local_k_start"
                if descriptor_kind == "table"
                else descriptor_k_offset
            )
            packed_n_offset = (
                "dense_local_n_start"
                if descriptor_kind == "table"
                else descriptor_n_offset
            )
            result.update({
                "descriptor_offsets": (
                    "tl.full((), "
                    f"(({packed_k_offset}) // 16), tl.int32)",
                    "tl.full((), "
                    f"(({packed_n_offset}) // 8), tl.int32)",
                    "tl.full((), 0, tl.int32)",
                    "tl.full((), 0, tl.int32)",
                ),
                "descriptor_block_shape": descriptor_block_shape,
            })
    if variant in {
        "tensor_descriptor_smem_pipeline_gemv",
        "tensor_descriptor_smem_pipeline_aux_gemv",
        "packed_tensor_descriptor_smem_pipeline_gemv",
    }:
        pipeline = raw.get("transfer_pipeline")
        workspaces = raw.get("shared_workspaces")
        if not isinstance(pipeline, Mapping) or not isinstance(
            workspaces, (tuple, list)
        ):
            raise CodegenError(
                "Shared-pipeline DenseMatMul requires typed transfer-pipeline "
                "and Shared workspace ABI metadata."
            )
        result["pipeline_contract"] = dict(pipeline)
        result["shared_workspaces"] = tuple(workspaces)
        result["num_stages"] = int(raw["parameters"]["num_stages"])
        result["producer_warps"] = int(raw["parameters"]["producer_warps"])
        result["producer_registers"] = int(
            raw["parameters"]["producer_registers"]
        )
        if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
            parameters = raw["parameters"]
            accumulation_mode = parameters.get("accumulation_mode", "simt")
            if accumulation_mode not in {"simt", "ordered_mma", "split_k4_mma"}:
                raise CodegenError("Packed descriptor accumulation must be simt, ordered_mma, or split_k4_mma.")
            mma_block_k = parameters.get("mma_block_k", 128)
            if accumulation_mode == "split_k4_mma" and (
                type(mma_block_k) is not int or mma_block_k != 128
                or type(parameters.get("accumulation_splits", 1)) is not int
                or parameters.get("accumulation_splits", 1) != 1
                or block_k != 1024 or tile_n != 16
                or parameters.get("block_k") != 1024 or parameters.get("tile_n") != 16
                or result["local_k_capacity"] != 6144
                or int(parameters["consumer_warps"]) != 8
                or int(parameters["worker_width"]) != 32
                or pipeline.get("capacity") != 4
                or parameters.get("lhs_stage_extent") != 8192
                or parameters.get("lhs_copy_tile") != 1024
                or parameters.get("lhs_copy_kind") != "async"
                or "mma_rhs_load" in parameters
                or source_abi["scalar_dtype"] != "bfloat16"
                or weight_abi["scalar_dtype"] != "bfloat16"
                or int(source_abi.get("scalar_lane_count", 1)) != 1
                or packed_layout != "k_major_n8_k16"
            ):
                raise CodegenError("Split-K4 descriptor MMA requires the fixed BF16 K6144/K128/N16, eight-warp, four-slot staged-LHS contract.")
            if accumulation_mode == "ordered_mma" and (
                type(mma_block_k) is not int or mma_block_k < 16 or mma_block_k % 16
                or block_k % mma_block_k or tile_n % 8
                or source_abi["scalar_dtype"] != "bfloat16"
            ):
                raise CodegenError("Ordered descriptor MMA requires complete BF16 K16/N8 tiles.")
            result.update(accumulation_mode=accumulation_mode, mma_block_k=mma_block_k)
            if "mma_rhs_load" in parameters:
                if (parameters["mma_rhs_load"] != "direct_dot"
                        or accumulation_mode != "ordered_mma"
                        or source_abi["scalar_dtype"] != "bfloat16"
                        or weight_abi["scalar_dtype"] != "bfloat16"
                        or packed_layout != "k_major_n8_k16"):
                    raise CodegenError(
                        "MMA RHS load must be direct_dot with ordered BF16 packed descriptor tiles."
                    )
                result["mma_rhs_load"] = "direct_dot"
            reduction_group = int(parameters["reduction_group"])
            consumer_warps = int(parameters["consumer_warps"])
            worker_width = int(parameters["worker_width"])
            if (
                reduction_group <= 0
                or reduction_group & (reduction_group - 1)
                or block_k % reduction_group
                or consumer_warps <= 0
                or tile_n % consumer_warps
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMul has an invalid reduction/"
                    "consumer partition."
                )
            threads_per_warp_n = tile_n // consumer_warps
            if (
                threads_per_warp_n <= 0
                or worker_width % threads_per_warp_n
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMul cannot partition a warp "
                    "across its output tile."
                )
            threads_per_warp_k = worker_width // threads_per_warp_n
            if reduction_group % threads_per_warp_k:
                raise CodegenError(
                    "Packed descriptor DenseMatMul reduction group cannot be "
                    "partitioned exactly across a warp."
                )
            reduction_groups = block_k // reduction_group
            reduction_unroll = parameters.get("reduction_unroll", reduction_groups)
            if (not isinstance(reduction_unroll, int) or isinstance(reduction_unroll, bool)
                    or reduction_unroll <= 0 or reduction_groups % reduction_unroll):
                raise CodegenError("Packed descriptor DenseMatMul reduction unroll must divide its stage group count.")
            result.update({
                "reduction_group": reduction_group,
                "reduction_groups_per_stage": reduction_groups,
                "reduction_unroll": reduction_unroll,
                "consumer_size_per_thread": (
                    1,
                    reduction_group // threads_per_warp_k,
                ),
                "consumer_threads_per_warp": (
                    threads_per_warp_n,
                    threads_per_warp_k,
                ),
                "consumer_warps_per_cta": (consumer_warps, 1),
                "consumer_warps": consumer_warps,
                "worker_width": worker_width,
            })
    _configure_dense_lhs_staging(raw, result)
    return result


def _configure_dense_lhs_staging(raw, result) -> None:
    """Validate the shared consumer row independently of the dense epilogue."""

    lhs_stage_extent = raw["parameters"].get("lhs_stage_extent")
    lhs_copy_kind = raw["parameters"].get("lhs_copy_kind", "sync")
    if lhs_copy_kind not in ("sync", "async"):
        raise CodegenError("LHS copy kind must be explicitly 'sync' or 'async'.")
    if lhs_copy_kind == "async" and lhs_stage_extent is None:
        raise CodegenError("LHS async copy requires a typed staging workspace.")
    if lhs_stage_extent is not None:
        copy_tile = raw["parameters"].get("lhs_copy_tile")
        if (
            str(raw["variant"]) != "packed_tensor_descriptor_smem_pipeline_gemv"
            or isinstance(lhs_stage_extent, bool)
            or not isinstance(lhs_stage_extent, int)
            or _buffer(raw, "inputs", "lhs")["abi"]["scalar_dtype"] != "bfloat16"
            or lhs_stage_extent < result["local_k_capacity"]
            or lhs_stage_extent <= 0
            or lhs_stage_extent & (lhs_stage_extent - 1)
            or isinstance(copy_tile, bool)
            or not isinstance(copy_tile, int)
            or copy_tile <= 0
            or copy_tile & (copy_tile - 1)
            or lhs_stage_extent % copy_tile
        ):
            raise CodegenError(
                "Packed DenseMatMul LHS staging requires a power-of-two "
                "capacity covering the local input and a dividing copy tile."
            )
        workspaces = result["shared_workspaces"]
        pipeline = result["pipeline_contract"]
        if (
            len(workspaces) != 2
            or tuple(pipeline.get("consumer_shared_workspace_indices", ())) != (1,)
            or workspaces[1].get("name") != "lhs_stage"
            or tuple(workspaces[1].get("shape", ())) != (1, lhs_stage_extent)
            or workspaces[1].get("dtype") != "bfloat16"
            or workspaces[1].get("alignment_bytes", 0) < 128
            or not workspaces[1].get("matrix_compatible", False)
        ):
            raise CodegenError(
                "Packed DenseMatMul LHS staging requires one typed, "
                "128-byte-aligned consumer workspace matching its capacity."
            )
        copy_denominator = result["consumer_warps"] * result["worker_width"] * 2
        if copy_tile % copy_denominator:
            raise CodegenError(
                "Packed DenseMatMul LHS copy cannot partition its consumer warps."
            )
        result.update({
            "lhs_copy_kind": lhs_copy_kind,
            "lhs_stage_extent": lhs_stage_extent,
            "lhs_copy_tile": copy_tile,
            "input_copy_size_per_thread": copy_tile // copy_denominator,
        })
        if lhs_copy_kind == "async":
            from flagmega.codegen.triton.layout.row_transfer import validate_async_row_copy

            lhs = _buffer(raw, "inputs", "lhs")
            validate_async_row_copy(lhs["abi"], copy_tile,
                owned_pool_origin=raw.get("owned_pool_origins", {}).get(lhs.get("runtime_argument")))


def _dense_matmul_norm_stats_call(raw) -> dict[str, object]:
    """Encode the packed projection epilogue as an explicit two-result ABI."""

    variant = str(raw.get("variant", ""))
    base_variants = {
        "packed_k_major_gemv_norm_stats": "packed_k_major_gemv",
        "packed_k_major_mma_norm_stats": "packed_k_major_mma_accumulator",
        "packed_tensor_descriptor_smem_pipeline_gemv_norm_stats": (
            "packed_tensor_descriptor_smem_pipeline_gemv"
        ),
    }
    try:
        base_variant = base_variants[variant]
    except KeyError as error:
        raise CodegenError(
            f"TIR MatMulNormStats has no dense_matmul renderer for {variant!r}."
        ) from error
    attrs = raw.get("semantic_attrs", {})
    if (
        not isinstance(attrs, Mapping)
        or attrs.get("rhs_layout") != "k_major"
        or bool(attrs.get("transpose_a", False))
        or bool(attrs.get("transpose_b", False))
        or bool(attrs.get("use_mean", False))
    ):
        raise CodegenError(
            "Packed MatMulNormStats requires K-major RHS, fixed transpose "
            "semantics, and RMS statistics."
        )
    result_parameter = _parameter(raw, "outputs", "result_0")
    base_raw = {
        **dict(raw),
        "semantic_op": "ftt.packed_matmul",
        "variant": base_variant,
        "outputs": ({**dict(result_parameter), "formal": "result"},),
        "parameters": {
            **dict(raw["parameters"]),
            "variant": base_variant,
        },
    }
    result = _dense_matmul_call(base_raw)
    residual = _buffer(raw, "inputs", "addend")
    value = _buffer(raw, "outputs", "result_0")
    stats = _buffer(raw, "outputs", "result_1")
    residual_abi = residual["abi"]
    value_abi = value["abi"]
    stats_abi = stats["abi"]
    if (
        _static_shape(residual_abi, "logical_shape")
        != _static_shape(value_abi, "logical_shape")
        or tuple(residual_abi.get("scalar_lane_shape", ()))
        != tuple(value_abi.get("scalar_lane_shape", ()))
        or str(residual_abi.get("scalar_dtype")) not in {"bfloat16", "float32"}
        or str(value_abi.get("scalar_dtype")) != str(residual_abi.get("scalar_dtype"))
    ):
        raise CodegenError(
            "Packed MatMulNormStats residual and value must have one identical "
            "BF16 or F32 vector ABI."
        )
    value_shape = _static_shape(value_abi, "logical_shape")
    value_lane_count = int(value_abi.get("scalar_lane_count", 1))
    value_scalar_strides = _static_shape(
        value_abi, "scalar_storage_strides"
    )
    value_rows = prod(value_shape[:-1], start=1)
    if not value_scalar_strides or value_scalar_strides[-1] != value_lane_count:
        raise CodegenError(
            "Packed MatMulNormStats statistics reduction requires a contiguous "
            "result backing."
        )
    # M>1 (prefill) iterates the matmul's own row loop (dense_local_m); each row
    # addresses its residual slice and writes its own statistic. The statistics
    # are one-per-OWNER-LOCAL row, so they must match the matmul's local row
    # count (not the logical M, which can be larger when rows are sharded).
    local_m = int(result.get("local_m_capacity", 1))
    stats_shape = _static_shape(stats_abi, "local_capacity_shape")
    if (
        int(stats_abi.get("scalar_lane_count", 1)) != 1
        or prod(stats_shape, start=1) != local_m
        or str(stats_abi.get("scalar_dtype")) != "float32"
    ):
        raise CodegenError(
            "Packed MatMulNormStats requires one scalar F32 statistic per "
            "owner-local result row."
        )
    row_coordinate = "dense_local_m" if local_m != 1 else None
    residual_domain = _scalar_last_axis_domain(
        residual_abi,
        "dense_local_n_offsets",
        owner="MatMulNormStats residual",
        row_coordinate=row_coordinate,
    )
    stats_coordinates = (
        _unflattened_coordinates(stats_shape, "dense_local_m")
        if local_m != 1
        else ("0",) * len(stats_shape)
    )
    result.update({
        "residual": _pointer(residual),
        # Projection precision belongs to the matmul, not the epilogue ABI.
        # Missing attributes retain the BF16 contract of old checkpoints.
        "projection_type": _triton_dtype(str(attrs.get("output_data_type", "bfloat16"))),
        "addend_cast_types": tuple(_triton_dtype(dtype) for dtype in attrs.get("addend_cast_dtypes", ())),
        "residual_offset": residual_domain["offset"],
        "stats": _pointer(stats),
        "stats_offset": emit_local_scalar_offset(stats_abi, stats_coordinates),
        "result_writer_active": _canonical_writer_active(value_abi),
        "stats_writer_active": _canonical_writer_active(stats_abi),
    })
    if variant == "packed_k_major_mma_norm_stats":
        if len(stats_shape) != len(value_shape) + 1 or stats_shape[0] != 1 or stats_shape[-1] != 1:
            raise CodegenError("Ordered MatMulNormStats requires one RMS component per local row.")
        coordinates = ("0", *_unflattened_coordinates(stats_shape[1:-1], "dense_local_m"), "0")
        result["stats_offset"] = emit_local_scalar_offset(stats_abi, coordinates)
        result["stats_writer_active"] = (result["stats_writer_active"] + " & " + " & ".join(
            f"(({coordinate}) < ({emit_active_extent(stats_abi, axis)}))"
            for axis, coordinate in enumerate(coordinates)))
        return result
    if variant == "packed_k_major_gemv_norm_stats":
        # This fused variant owns a variant-local helper in its template.
        # Do not retain the helper symbol inherited from the unfused base
        # encoder: the package renderer is free to omit that base template.
        result["accumulate_helper"] = (
            "_flagmega_dense_matmul_packed_k_major_gemv_norm_stats_accumulate"
        )
        return result

    if str(value_abi.get("coordinate_space")) not in {
        "canonical_global",
        "local",
        "parent_shard_local",
    }:
        raise CodegenError(
            "Packed descriptor MatMulNormStats has an unsupported result "
            "coordinate space."
        )
    stats_distributed = stats_abi.get("distributed_type")
    stats_partial = (
        stats_distributed.get("partial")
        if isinstance(stats_distributed, Mapping)
        else None
    )
    placement = (
        stats_distributed.get("placement")
        if isinstance(stats_distributed, Mapping)
        else None
    )
    hierarchy = (
        tuple(int(value) for value in placement.get("hierarchy", ()))
        if isinstance(placement, Mapping)
        else ()
    )
    if (
        str(stats_abi.get("storage_kind")) != "compact_per_owner"
        or str(stats_abi.get("coordinate_space")) != "local"
        or not isinstance(stats_partial, Mapping)
        or str(stats_partial.get("reduce_op")) != "sum"
        or tuple(int(value) for value in stats_partial.get("axes", ()))
        != tuple(range(len(hierarchy)))
    ):
        raise CodegenError(
            "Packed MatMulNormStats requires one compact Sum-partial "
            "statistics component per placement owner."
        )
    owner_count = int(raw["parameters"].get("owner_count", 0))
    tile_n = int(result["tile_n"])
    global_n = int(result["global_n_size"])
    if (
        owner_count <= 0
        or global_n % (owner_count * tile_n)
        or owner_count != int(value_abi.get("owner_count", 0))
    ):
        raise CodegenError(
            "Packed MatMulNormStats output cannot be partitioned into equal "
            "full N tiles across its owners."
        )
    result.update({
        "owner_count": owner_count,
        "tiles_per_owner": global_n // (owner_count * tile_n),
    })
    return result


def _dense_matmul_glu_call(raw) -> dict[str, object]:
    variant = str(raw["variant"])
    if variant == "split_n_gemv":
        return _split_n_gemv_call(raw)
    explicit_rms = raw.get("semantic_op") in {'ftt.partial_rms_packed_dense_matmul_glu', 'ftt.rms_packed_dense_matmul_glu'}
    source = _buffer(raw, "inputs", "raw" if explicit_rms else "value")
    gate_weight = _buffer(raw, "inputs", "gate_weight")
    up_weight = _buffer(raw, "inputs", "up_weight")
    result = _buffer(raw, "outputs", "result")
    source_abi = source["abi"]
    result_abi = result["abi"]
    # M==1 is decode; M>1 (prefill) wraps the fused gate/up gemv in a token-row
    # loop (dense_glu_local_m); the gate/up weights are shared across rows.
    source_local_shape = _static_shape(source_abi, "local_capacity_shape")
    local_m = prod(source_local_shape[:-1], start=1)
    row_coordinate = "dense_glu_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "dense_glu_local_k_offsets", owner="DenseMatMulGlu input",
        row_coordinate=row_coordinate,
    )
    result_domain = _scalar_last_axis_domain(
        result_abi, "dense_glu_local_n_offsets", owner="DenseMatMulGlu result",
        row_coordinate=row_coordinate,
    )
    global_k = _scalar_logical_axis_extent(source_abi, -1)
    global_n = _scalar_logical_axis_extent(result_abi, -1)
    packed_layout = raw["parameters"].get("packed_layout")
    if packed_layout is not None:
        if str(packed_layout) != "k_major_n8_k16":
            raise CodegenError(
                f"TIR DenseMatMulGlu has unsupported packed layout {packed_layout!r}."
            )
        for binding in (gate_weight, up_weight):
            _verify_k_major_n8_k16_weight(binding["abi"], global_n, global_k)
    else:
        expected = (global_n, global_k)
        for binding in (gate_weight, up_weight):
            if _static_shape(binding["abi"], "logical_shape") != expected:
                raise CodegenError(
                    "TIR DenseMatMulGlu logical weights must be [N, K]."
                )
    gate_weight_pointer, gate_weight_offset = _dense_weight_access(
        gate_weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=True,
        local_n="dense_glu_local_n_offsets[:, None]",
        local_k="dense_glu_local_k_offsets[None, :]",
        global_n="dense_glu_global_n[:, None]",
        global_k="dense_glu_global_k[None, :]",
    )
    up_weight_pointer, up_weight_offset = _dense_weight_access(
        up_weight,
        packed_layout=None if packed_layout is None else str(packed_layout),
        transpose_b=True,
        local_n="dense_glu_local_n_offsets[:, None]",
        local_k="dense_glu_local_k_offsets[None, :]",
        global_n="dense_glu_global_n[:, None]",
        global_k="dense_glu_global_k[None, :]",
    )
    helper_by_variant = {
        "ordered_mma": "",
        "gemv": "_flagmega_dense_matmul_glu_gemv_accumulate",
        "packed_k_major_gemv": (
            "_flagmega_dense_matmul_glu_packed_k_major_gemv_accumulate"
        ),
        "packed_tensor_descriptor_smem_pipeline_gemv": (
            "_flagmega_dense_matmul_glu_packed_tensor_descriptor_"
            "smem_pipeline_accumulate"
        ),
    }
    variant = str(raw["variant"])
    try:
        accumulate_helper = helper_by_variant[variant]
    except KeyError as error:
        raise CodegenError(
            f"TIR DenseMatMulGlu variant {variant!r} has no local-shard template ABI."
        ) from error
    block_k = _bounded_vector_tile(
        raw["parameters"]["block_k"],
        source_domain["capacity"],
        name="DenseMatMulGlu reduction tile",
    )
    tile_n = _bounded_vector_tile(
        raw["parameters"]["tile_n"],
        result_domain["capacity"],
        name="DenseMatMulGlu output tile",
    )
    if variant == "ordered_mma":
        tile_n = max(8, tile_n)
    if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
        # A TMA tile is a selected physical Shared/descriptor ABI, not just a
        # register-vector bound. Tail owners mask outputs; they must not shrink
        # the tile and silently change the declared Shared allocation shape.
        tile_n = int(raw["parameters"]["tile_n"])
    result = {
        "source": _pointer(source),
        "local_m_capacity": local_m,
        "result_writer_active": _canonical_writer_active(result_abi),
        "round_activation": bool(raw.get("semantic_attrs", {}).get("round_activation", True)),
        "gate_clamp_max": raw.get("semantic_attrs", {}).get("gate_clamp_max"),
        "up_clamp": raw.get("semantic_attrs", {}).get("up_clamp"),
        "gate_weight": gate_weight_pointer,
        "up_weight": up_weight_pointer,
        "result": _pointer(result),
        "local_m": local_m,
        "local_k_capacity": source_domain["capacity"],
        "local_n_capacity": result_domain["capacity"],
        "source_active": source_domain["active"],
        "source_owner_active": source_domain["owner_active"],
        "source_active_extent": source_domain["physical_active_extent"],
        "source_lane_count": source_domain["lane_count"],
        "result_active": result_domain["active"],
        "source_offset": source_domain["offset"],
        "result_offset": result_domain["offset"],
        "global_k": source_domain["global_scalar"],
        "global_n": result_domain["global_scalar"],
        "global_n_size": global_n,
        "gate_weight_offset": gate_weight_offset,
        "up_weight_offset": up_weight_offset,
        "packed_layout": None if packed_layout is None else str(packed_layout),
        "accumulate_helper": accumulate_helper,
        "block_k": block_k,
        "tile_n": tile_n,
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }
    if variant == "packed_tensor_descriptor_smem_pipeline_gemv":
        if packed_layout != "k_major_n8_k16":
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires k_major_n8_k16 weights."
            )
        descriptor_shape = None
        descriptor_strides = None
        descriptor_requests = []
        descriptor_block_shape = (block_k // 16, tile_n // 8, 2, 64)
        descriptor_kind = str(
            raw["parameters"].get("descriptor_kind", "single")
        )
        if descriptor_kind not in {"single", "table"}:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu has unsupported descriptor "
                f"kind {descriptor_kind!r}."
            )
        for parameter, binding in (
            ("gate_weight_descriptor", gate_weight),
            ("up_weight_descriptor", up_weight),
        ):
            abi = binding["abi"]
            device_view = raw.get("readonly_device_views", {}).get(parameter.removesuffix("_descriptor"))
            if device_view is not None:
                from flagmega.codegen.triton.layout.nvidia_readonly_layout import OwnerMajorWeightView
                if not isinstance(device_view, OwnerMajorWeightView):
                    raise CodegenError("Readonly descriptor requires a validated typed device view.")
                abi = device_view.resolve(abi)
                result.setdefault("device_weight_layouts", {})[parameter] = device_view.to_data()
            # Same contract the DenseMatMul descriptor path states: a table
            # names one resident owner component per entry, so it describes the
            # local shape of whatever storage the weight has, while a single map
            # spans the canonical tensor and needs canonical storage.
            chip_local_table = (
                descriptor_kind == "table"
                and str(abi.get("storage_kind"))
                in {"compact_per_chip", "compact_per_owner"}
            )
            if (
                not chip_local_table
                and str(abi.get("coordinate_space")) != "canonical_global"
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu requires canonical-global "
                    "weight storage."
                )
            weight_shape = _static_shape(
                abi,
                "local_capacity_shape" if chip_local_table else "logical_shape",
            )
            weight_strides = _static_shape(abi, "scalar_storage_strides")
            lane_shape = tuple(abi.get("scalar_lane_shape", ()))
            if lane_shape == (8, 2, 8) and len(weight_shape) == 2:
                expected_strides = (weight_shape[1] * 128, 128)
                current_shape = (*weight_shape, 2, 64)
                current_strides = (*weight_strides, 64, 1)
            elif (
                not lane_shape
                and len(weight_shape) == 4
                and weight_shape[-2:] == (2, 64)
            ):
                expected_strides = (weight_shape[1] * 128, 128, 64, 1)
                current_shape = weight_shape
                current_strides = weight_strides
            else:
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu requires either typed "
                    "VectorType(N8,KPack2,KVector8) weights or canonical "
                    "physical [K/16,N/8,2,64] weights."
                )
            if weight_strides != expected_strides:
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu requires contiguous "
                    "[K/16,N/8,2,64] scalar backing."
                )
            if descriptor_shape is not None and (
                current_shape != descriptor_shape
                or current_strides != descriptor_strides
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu gate/up weights must have "
                    "identical physical geometry."
                )
            descriptor_shape = current_shape
            descriptor_strides = current_strides
            offset_bytes = (
                int(abi["pool_byte_offset"])
                if str(abi.get("storage")) in {"rdata", "workspace"}
                else 0
            )
            if descriptor_kind == "table":
                descriptor_requests.append(
                    packed_distributed_tensor_map_table_request(
                        abi,
                        parameter=parameter,
                        source=str(binding["runtime_argument"]),
                        offset_bytes=offset_bytes,
                        descriptor_shape=current_shape,
                        descriptor_strides=current_strides,
                        block_shape=descriptor_block_shape,
                    )
                )
            else:
                descriptor_requests.append({
                    "parameter": parameter,
                    "source": str(binding["runtime_argument"]),
                    "kind": "single",
                    "offset_bytes": offset_bytes,
                    "dtype": str(abi["scalar_dtype"]),
                    "shape": current_shape,
                    "strides": current_strides,
                    "block_shape": descriptor_block_shape,
                    "source_shape_axes": tuple(() for _ in current_shape),
                    "padding": "zero",
                })
        if tile_n % 8 or block_k % 16:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu tile does not preserve N8/K16 atoms."
            )
        if descriptor_kind == "table":
            descriptor_n_offset = "dense_glu_local_n_start"
            descriptor_k_offset = "dense_glu_local_k_start"
        else:
            descriptor_n_offset = _scalar_last_axis_domain(
                result_abi,
                "dense_glu_local_n_start",
                owner="DenseMatMulGlu descriptor result",
            )["global_scalar"]
            descriptor_k_offset = _scalar_last_axis_domain(
                source_abi,
                "dense_glu_local_k_start",
                owner="DenseMatMulGlu descriptor input",
            )["global_scalar"]
        pipeline = raw.get("transfer_pipeline")
        workspaces = raw.get("shared_workspaces")
        if not isinstance(pipeline, Mapping) or not isinstance(
            workspaces, (tuple, list)
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu requires typed transfer-pipeline "
                "and Shared workspace ABI metadata."
            )
        parameters = raw["parameters"]
        reduction_group = int(parameters["reduction_group"])
        consumer_warps = int(parameters["consumer_warps"])
        worker_width = int(parameters["worker_width"])
        if (
            reduction_group <= 0
            or reduction_group & (reduction_group - 1)
            or block_k % reduction_group
            or consumer_warps <= 0
            or tile_n % consumer_warps
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu has an invalid reduction/"
                "consumer partition."
            )
        threads_per_warp_n = tile_n // consumer_warps
        if threads_per_warp_n <= 0 or worker_width % threads_per_warp_n:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu cannot partition its output tile."
            )
        threads_per_warp_k = worker_width // threads_per_warp_n
        if reduction_group % threads_per_warp_k:
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu cannot partition its reduction."
            )
        reduction_groups = block_k // reduction_group
        reduction_unroll = parameters.get("reduction_unroll", reduction_groups)
        if (
            not isinstance(reduction_unroll, int)
            or isinstance(reduction_unroll, bool)
            or reduction_unroll <= 0
            or reduction_groups % reduction_unroll
        ):
            raise CodegenError(
                "Packed descriptor DenseMatMulGlu reduction unroll must be a "
                "positive integer divisor of its reduction groups."
            )
        result.update({
            "host_tensor_descriptor_requests": tuple(descriptor_requests),
            "gate_weight_descriptor": "gate_weight_descriptor",
            "up_weight_descriptor": "up_weight_descriptor",
            "descriptor_offsets": (
                "tl.full((), "
                f"(({descriptor_k_offset}) // 16), tl.int32)",
                "tl.full((), "
                f"(({descriptor_n_offset}) // 8), tl.int32)",
                "tl.full((), 0, tl.int32)",
                "tl.full((), 0, tl.int32)",
            ),
            "descriptor_block_shape": descriptor_block_shape,
            "descriptor_kind": descriptor_kind,
            "pipeline_contract": dict(pipeline),
            "shared_workspaces": tuple(workspaces),
            "num_stages": int(parameters["num_stages"]),
            "producer_warps": int(parameters["producer_warps"]),
            "producer_registers": int(parameters["producer_registers"]),
            "reduction_group": reduction_group,
            "reduction_groups_per_stage": reduction_groups,
            "reduction_unroll": reduction_unroll,
            "consumer_size_per_thread": (
                1,
                reduction_group // threads_per_warp_k,
            ),
            "consumer_threads_per_warp": (
                threads_per_warp_n,
                threads_per_warp_k,
            ),
            "consumer_warps_per_cta": (consumer_warps, 1),
            "consumer_warps": consumer_warps,
            "worker_width": worker_width,
            "paired_weight_fields": bool(
                parameters.get("paired_weight_fields", False)
            ),
        })
        lhs_stage_extent = parameters.get("lhs_stage_extent")
        if result["paired_weight_fields"]:
            capacity = pipeline.get("capacity")
            if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity <= 0:
                raise CodegenError("Packed descriptor DenseMatMulGlu requires a positive integer pipe capacity.")
            expected_stage_shape = (capacity, *descriptor_block_shape)
            channels = pipeline.get("channels", ())
            consumer_indices = tuple(
                pipeline.get("consumer_shared_workspace_indices", ())
            )
            expected_consumer_indices = (
                (2,) if lhs_stage_extent is not None else ()
            )
            expected_workspace_count = 2 + int(lhs_stage_extent is not None)
            if (
                len(workspaces) != expected_workspace_count
                or len(channels) != 1
                or tuple(channels[0].get("shared_workspace_indices", ()))
                != (0, 1)
                or consumer_indices != expected_consumer_indices
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu paired transfer requires "
                    "one two-field channel with the selected capacity and any complete "
                    "LHS workspace owned by the consumer."
                )
            if tuple(
                (value.get("name"), tuple(value.get("shape", ())))
                for value in workspaces[:2]
            ) != (
                ("gate_stage", expected_stage_shape),
                ("up_stage", expected_stage_shape),
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu paired transfer Shared "
                    "workspaces do not match its two descriptor tiles."
                )
            result["pipeline_channel_field_names"] = {
                "weight": ("gate", "up")
            }
        if lhs_stage_extent is not None:
            if (
                isinstance(lhs_stage_extent, bool)
                or not isinstance(lhs_stage_extent, int)
                or lhs_stage_extent != source_domain["capacity"]
                or lhs_stage_extent & (lhs_stage_extent - 1)
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu complete LHS staging "
                    "requires a power-of-two extent equal to the local input "
                    "capacity."
                )
            consumer_indices = tuple(
                pipeline.get("consumer_shared_workspace_indices", ())
            )
            lhs_workspace_index = (
                2 if result["paired_weight_fields"] else 1
            )
            if (
                consumer_indices != (lhs_workspace_index,)
                or len(workspaces) != lhs_workspace_index + 1
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu complete LHS staging "
                    "requires one consumer-owned workspace after the weight stage."
                )
            lhs_workspace = workspaces[lhs_workspace_index]
            if (
                not isinstance(lhs_workspace, Mapping)
                or lhs_workspace.get("name") != "lhs_stage"
                or tuple(lhs_workspace.get("shape", ()))
                != (1, lhs_stage_extent)
            ):
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu LHS workspace does not "
                    "match its selected staging extent."
                )
            copy_denominator = consumer_warps * worker_width * 2
            if lhs_stage_extent % copy_denominator:
                raise CodegenError(
                    "Packed descriptor DenseMatMulGlu LHS copy cannot be evenly "
                    "partitioned across its consumer warps."
                )
            result.update({
                "lhs_stage_extent": lhs_stage_extent,
                "input_copy_size_per_thread": (
                    lhs_stage_extent // copy_denominator
                ),
            })
    if explicit_rms:
        result["norm_stage"] = _explicit_rms_glu_stage(raw, source, result)
    return result


def _explicit_rms_glu_stage(raw, source, call):
    """Serialize explicit normalization from actual planned buffer views."""
    partial_input = raw.get("semantic_op") == 'ftt.partial_rms_packed_dense_matmul_glu'
    formals = ("raw", "scale", "bias", "gate_weight", "up_weight")
    if partial_input:
        formals += ("partial_stats",)
    attrs, parameters = raw.get("semantic_attrs", {}), raw["parameters"]
    pipeline = raw.get("transfer_pipeline", {})
    channels = pipeline.get("channels", ())
    if (str(raw["variant"]) != "packed_tensor_descriptor_smem_pipeline_gemv"
            or tuple(value["formal"] for value in raw["inputs"]) != formals
            or call.get("descriptor_kind") != "table" or not call.get("paired_weight_fields")
            or call.get("lhs_stage_extent") != 2048 or call.get("local_m_capacity") != 1
            or len(channels) != 1 or tuple(channels[0].get("source_argument_indices", ())) != (3, 4)
            or tuple(pipeline.get("consumer_shared_workspace_indices", ())) != (2,)
            or attrs.get("norm_tree_group_size") != 16
            or attrs.get("norm_partial_group_size") != 32
            or attrs.get("norm_math_mode", "fast") != "fast"
            or attrs.get("round_before_scale", False)
            or type(parameters.get("norm_bias_is_zero")) is not bool):
        raise CodegenError("Explicit RMS GLU requires its reviewed explicit-input, full-row three-level staging contract.")
    workspaces = raw.get("shared_workspaces", ())
    if (len(workspaces) != 3 or workspaces[2].get("dtype") != "bfloat16"
            or tuple(workspaces[2].get("shape", ())) != (1, 2048)):
        raise CodegenError("Explicit RMS GLU requires the real 4096-byte BF16 LHS workspace.")
    bindings = {"raw": source, "scale": _buffer(raw, "inputs", "scale"),
                "bias": _buffer(raw, "inputs", "bias")}
    result = {"schema": "flagmega.rms-glu-stage/v1", "extent": 2048,
              "tree_group_size": 16, "tree_groups": 128,
              "partial_group_size": 32, "final_groups": 4,
              "epsilon": float(attrs["epsilon"]), "math_mode": "fast",
              "round_before_scale": False, "input_dtype": "float32",
              "normalized_dtype": "bfloat16", "bias_is_zero": parameters["norm_bias_is_zero"]}
    for role, binding in bindings.items():
        abi = binding["abi"]
        expected_shape = (1, 2048) if role == "raw" else (2048,)
        if (abi.get("scalar_dtype") != ("float32" if role == "raw" else "bfloat16")
                or abi.get("scalar_lane_count", 1) != 1
                or _static_shape(abi, "logical_shape") != expected_shape
                or _static_shape(abi, "local_capacity_shape") != expected_shape
                or tuple(abi.get("scalar_storage_strides", ())) != ((2048, 1) if role == "raw" else (1,))
                or abi.get("coordinate_space") != "canonical_global"
                or abi.get("storage_kind") != "canonical_global"
                or abi.get("memory_sharing_scope") != "chip"
                or abi.get("pool_scope_local", False)):
            raise CodegenError(f"Explicit RMS GLU {role} must expose a scalar, complete canonical row in shared global storage.")
        domain = _scalar_last_axis_domain(abi, "dense_glu_norm_k", owner=f"Explicit RMS GLU {role}")
        result[role] = _pointer(binding)
        result[role + "_offset"] = domain["offset"]
    if partial_input:
        partial = _buffer(raw, "inputs", "partial_stats")
        abi = partial["abi"]
        distributed = abi.get("distributed_type", {})
        placement = distributed.get("placement", {})
        description = distributed.get("partial", {})
        axes = tuple(description.get("axes", ()))
        hierarchy = tuple(placement.get("hierarchy", ()))
        if (abi.get("scalar_dtype") != "float32" or abi.get("scalar_itemsize") != 4
                or abi.get("scalar_lane_count", 1) != 1
                or _static_shape(abi, "logical_shape") != (1, 1, 1)
                or _static_shape(abi, "local_capacity_shape") != (1, 1, 1)
                or abi.get("coordinate_space") != "local"
                or abi.get("storage_kind") != "compact_per_owner"
                or abi.get("component_stride_scalar_elements") != 1
                or abi.get("owner_count") != 128
                or abi.get("placement_owner_count") != 128
                or abi.get("memory_sharing_scope") != "chip"
                or abi.get("pool_scope_local", False)
                or tuple(abi.get("scalar_storage_strides", ())) != (1, 1, 1)
                or description.get("reduce_op") != "sum"
                or axes != (0, 1) or hierarchy != (8, 16)
                or placement.get("hierarchy_levels") != "bb"
                or tuple(p.get("kind") for p in distributed.get("axis_policies", ())) != ("broadcast",) * 3):
            raise CodegenError("Explicit RMS GLU partial statistics require 128 distinct FP32 Sum owners in 512-byte chip-visible compact storage.")
        owner = _partial_group_owner_expression_for_axes(abi, axes, "dense_glu_norm_partial_lane")
        local = emit_local_scalar_offset(abi, ("0", "0", "0"))
        result.update(schema="flagmega.rms-glu-stage/v2", statistics_source="partial_owners",
                      partial_owner_count=128, partial_scalar_dtype="float32",
                      partial_stats=emit_storage_pointer(abi, str(partial["runtime_argument"])),
                      partial_stats_offset=f"({owner}) + ({local})")
    return result


def _qkv_parallel_linear_call(raw) -> dict[str, object]:
    variant = str(raw["variant"])
    source = _buffer(raw, "inputs", "input")
    weight = _buffer(raw, "inputs", "q_weight_qkv_fused")
    outputs = tuple(
        _buffer(raw, "outputs", f"result_{index}") for index in range(3)
    )
    source_abi = source["abi"]
    weight_abi = weight["abi"]
    # M==1 is decode; M>1 (prefill) wraps the fused gemv in a token-row loop
    # (qkv_local_m), each row reading its own input slice and writing its q/k/v.
    source_local_shape = _static_shape(source_abi, "local_capacity_shape")
    local_m = prod(source_local_shape[:-1], start=1)
    row_coordinate = "qkv_local_m" if local_m != 1 else None
    source_domain = _scalar_last_axis_domain(
        source_abi, "qkv_local_k_offsets", owner="PackedQKV input",
        row_coordinate=row_coordinate,
    )
    output_domains = tuple(
        _scalar_last_axis_domain(
            output["abi"], "qkv_local_n_offsets", owner=f"PackedQKV output {index}",
            row_coordinate=row_coordinate,
        )
        for index, output in enumerate(outputs)
    )
    lane_shape = tuple(int(value) for value in weight_abi["scalar_lane_shape"])
    if len(lane_shape) != 3:
        raise CodegenError(
            "Canonical fused PackedQKV weight requires VectorType(N,KPack,KVector)."
        )
    n_lane, k_pack, k_vector = lane_shape
    k_lane = k_pack * k_vector
    weight_shape = _static_shape(weight_abi, "logical_shape")
    weight_strides = tuple(int(value) for value in weight_abi["scalar_storage_strides"])
    if len(weight_shape) != 3 or len(weight_strides) != 3:
        raise CodegenError("Canonical fused PackedQKV weight must be rank three.")
    if source_domain["capacity"] != weight_shape[1] * k_lane:
        raise CodegenError(
            "Canonical fused PackedQKV owner-local K capacity disagrees with its input."
        )
    group_capacities = tuple(
        domain["capacity"] // n_lane for domain in output_domains
    )
    if (
        any(domain["capacity"] % n_lane for domain in output_domains)
        or sum(group_capacities) != weight_shape[2]
    ):
        raise CodegenError(
            "Canonical fused PackedQKV output capacities disagree with its fused RHS."
        )
    projection_capacities = tuple(
        int(value)
        for value in raw.get("semantic_attrs", {}).get(
            "projection_n_capacities", ()
        )
    )
    if projection_capacities and projection_capacities != tuple(
        _scalar_logical_axis_extent(output["abi"], -1) for output in outputs
    ):
        raise CodegenError(
            "Canonical fused PackedQKV projection capacities disagree with its outputs."
        )
    group_start = 0
    output_calls = []
    for output, domain, group_capacity in zip(
        outputs, output_domains, group_capacities, strict=True
    ):
        output_calls.append({
            "result": _pointer(output),
            "local_n_capacity": domain["capacity"],
            "active": domain["active"],
            "result_offset": domain["offset"],
            "weight_group_start": group_start,
            "projection_start": group_start * n_lane,
        })
        group_start += group_capacity
    result = {
        "rows": prod(_static_shape(source_abi, "local_capacity_shape")[:-1]),
        "ordered_mma": raw.get("semantic_attrs", {}).get("reduction_order", "relaxed") == "mma_k16",
        "source": _pointer(source),
        "local_m": local_m,
        "source_offset": source_domain["offset"],
        "source_active": source_domain["active"],
        "local_k_capacity": source_domain["capacity"],
        "weight": emit_storage_pointer(
            weight_abi, str(weight["runtime_argument"])
        ),
        "weight_owner_stride": weight_strides[0],
        "weight_k_group_stride": weight_strides[1],
        "weight_n_group_stride": weight_strides[2],
        "n_lane": n_lane,
        "k_lane": k_lane,
        "k_vector": k_vector,
        "outputs": tuple(output_calls),
        "output_type": _triton_dtype(str(outputs[0]["abi"]["scalar_dtype"])),
    }
    if variant in {"packed_fused_gemv", "packed_ordered_mma"}:
        result.update({
            "block_k": _bounded_vector_tile(
                raw["parameters"]["block_k"],
                source_domain["capacity"],
                name="PackedQKV reduction tile",
            ),
            "tile_n": _bounded_vector_tile(
                raw["parameters"]["tile_n"],
                max(domain["capacity"] for domain in output_domains),
                name="PackedQKV output tile",
            ),
        })
        return result
    # `packed_pointer_smem_pipeline` shares this ABI: it reads a strict subset
    # of the fields computed below, taking the weight as a plain pointer rather
    # than a descriptor, which is what its target registration asks for
    # (`descriptor_kind: "pointer"`). It is registered by the BI-V150 target
    # and has a template, so omitting it here rejected a variant the catalog
    # offers.
    if variant not in {
        "packed_mma_smem_pipeline",
        "packed_gemv_smem_pipeline",
        "packed_pointer_smem_pipeline",
    }:
        raise CodegenError(
            f"PackedQKV variant {variant!r} has no local-shard template ABI."
        )

    parameters = raw.get("parameters", {})
    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces")
    direct_lhs = parameters.get("direct_lhs", False) if isinstance(parameters, Mapping) else False
    if type(direct_lhs) is not bool:
        raise CodegenError("PackedQKV direct_lhs must be boolean.")
    if (
        not isinstance(parameters, Mapping)
        or not isinstance(pipeline, Mapping)
        or not isinstance(workspaces, (tuple, list))
        or len(workspaces) != (1 if direct_lhs else 2)
    ):
        raise CodegenError(
            "PackedQKV requires a typed transfer-pipeline, a weight stage and "
            "an LHS stage unless direct_lhs is declared."
        )
    block_n = int(parameters["block_n"])
    block_k = int(parameters["block_k"])
    num_stages = int(parameters["num_stages"])
    consumer_warps = int(parameters["consumer_warps"])
    worker_width = int(parameters["worker_width"])
    local_n = sum(domain["capacity"] for domain in output_domains)
    masked_n_tail = parameters.get("masked_n_tail", False)
    n_tiling = parameters.get("n_tiling", False)
    if type(masked_n_tail) is not bool or type(n_tiling) is not bool:
        raise CodegenError("PackedQKV masked_n_tail and n_tiling must be boolean.")
    n_tile_matches = block_n == local_n or (masked_n_tail and 0 < local_n < block_n) or (n_tiling and local_n > 0)
    if (
        not n_tile_matches
        or block_n <= 0 or block_n & (block_n - 1)
        or block_k <= 0
        or (not direct_lhs and source_domain["capacity"] % block_k)
        or block_k & (block_k - 1)
        or block_n % 8
        or block_k % 16
        or num_stages <= 0
        or consumer_warps <= 0
        or worker_width <= 0
        # The consumer partition must divide, but its literal width is the
        # target's warp geometry, not a constant: BI-V150 warps are 64 lanes
        # and that target registers 16 consumer warps of width 64 where sm90
        # registers 8 of width 32. Pinning 8x32 here rejected a variant the
        # catalog offers, and the sibling dense paths above validate the same
        # partition by divisibility alone.
        or worker_width & (worker_width - 1)
    ):
        raise CodegenError(
            "PackedQKV pipeline requires a full owner-local N tile, declared masked tail or N tiling, complete K16 "
            "tiles (or declared direct LHS tails), and a consumer partition that divides its payload."
        )
    if variant == "packed_pointer_smem_pipeline":
        if weight_abi["scalar_dtype"] != "bfloat16" or any(
                output["abi"]["scalar_dtype"] not in {"bfloat16", "float32"} for output in outputs):
            raise CodegenError("PackedQKV pointer staging requires BF16 weights and BF16 or FP32 outputs.")
        # Everything below describes the MMA operand path: an (8,2,8) lane
        # shape, an owner-major [owner,K/16,N/8] backing, and a host tensor
        # map whose Shared box reshapes to an MMA [N,K] operand. This variant
        # has no `tl.dot` -- it multiplies elementwise and folds with
        # `tl.sum` -- and takes the weight as a plain pointer, so none of
        # those contracts apply to it. It needs the pipeline fields only.
        result.update({
            "pipeline_contract": dict(pipeline),
            "shared_workspaces": tuple(workspaces),
            "pipeline_channel_field_names": {"weight": ("weight",)},
            "block_n": block_n,
            "block_k": block_k,
            "num_stages": num_stages,
            "direct_lhs": direct_lhs,
            "num_k_tiles": (source_domain["capacity"] + block_k - 1) // block_k,
            "num_n_tiles": (local_n + block_n - 1) // block_n,
            "consumer_warps": consumer_warps,
            "worker_width": worker_width,
            "producer_warps": int(parameters["producer_warps"]),
            "producer_registers": int(parameters["producer_registers"]),
        })
        return result
    if lane_shape != (8, 2, 8):
        raise CodegenError(
            "PackedQKV MMA requires VectorType(N8,KPack2,KVector8) weights."
        )
    expected_weight_shape = (
        int(outputs[0]["abi"].get("owner_count", 0)),
        source_domain["capacity"] // 16,
        local_n // 8,
    )
    # The tensor map describes real storage; only its shared-memory box may
    # extend past N. Inflating these strides to block_n would read other rows.
    expected_weight_strides = (
        expected_weight_shape[1] * expected_weight_shape[2] * 128,
        expected_weight_shape[2] * 128,
        128,
    )
    if (
        weight_shape != expected_weight_shape
        or weight_strides != expected_weight_strides
        or str(weight_abi.get("storage_kind")) != "compact_local"
    ):
        raise CodegenError(
            "PackedQKV MMA requires one contiguous owner-major fused RHS "
            "[owner,K/16,N/8]<8,2,8>."
        )
    if any(
        int(output["abi"].get("owner_count", 0)) != weight_shape[0]
        or str(output["abi"].get("scalar_dtype")) not in {"bfloat16", "float32"}
        or tuple(output["abi"].get("scalar_lane_shape", ())) != (8,)
        for output in outputs
    ):
        raise CodegenError(
            "PackedQKV MMA output owner counts or supported floating-point vector lanes differ."
        )
    # The immutable packed backing is [owner,K/16,N/8]<N8,KPack2,K8>.
    # Present a strided [owner,N/8,K/16,2,64] tensor map so the Shared tile is
    # N-major and can be reshaped directly to the MMA [N,K] operand.
    descriptor_shape = (
        weight_shape[0], weight_shape[2], weight_shape[1], 2, 64
    )
    descriptor_strides = (
        weight_strides[0], weight_strides[2], weight_strides[1], 64, 1
    )
    descriptor_block_shape = (1, block_n // 8, block_k // 16, 2, 64)
    descriptor_kind = str(parameters.get("descriptor_kind", "single"))
    if descriptor_kind == "table":
        rendered_block_shape = descriptor_block_shape[1:]
    elif descriptor_kind == "single":
        rendered_block_shape = descriptor_block_shape
    else:
        raise CodegenError(
            f"PackedQKV MMA has unsupported descriptor kind {descriptor_kind!r}."
        )
    expected_shared_shapes = ((num_stages, *rendered_block_shape),) + (
        () if direct_lhs else ((1, source_domain["capacity"]),)
    )
    if tuple(tuple(value["shape"]) for value in workspaces) != expected_shared_shapes:
        raise CodegenError(
            "PackedQKV MMA Shared workspace shapes disagree with its selected tiles."
        )
    descriptor_offset_bytes = (
        int(weight_abi["pool_byte_offset"])
        if str(weight_abi.get("storage")) in {"rdata", "workspace"}
        else 0
    )
    if descriptor_kind == "table":
        descriptor_request = packed_owner_prefix_tensor_map_table_request(
            weight_abi,
            parameter="weight_descriptor",
            source=str(weight["runtime_argument"]),
            offset_bytes=descriptor_offset_bytes,
            owner_count=weight_shape[0],
            descriptor_shape=descriptor_shape,
            descriptor_strides=descriptor_strides,
            block_shape=descriptor_block_shape,
        )
        descriptor_offsets = (
            f"tl.full((), qkv_n_tile * {block_n // 8}, tl.int32)",
            f"tl.full((), qkv_k_tile * {block_k // 16}, tl.int32)",
            "tl.full((), 0, tl.int32)",
            "tl.full((), 0, tl.int32)",
        )
    elif descriptor_kind == "single":
        descriptor_request = {
            "parameter": "weight_descriptor",
            "source": str(weight["runtime_argument"]),
            "kind": "single",
            "offset_bytes": descriptor_offset_bytes,
            "dtype": str(weight_abi["scalar_dtype"]),
            "shape": descriptor_shape,
            "strides": descriptor_strides,
            "block_shape": descriptor_block_shape,
            "source_shape_axes": tuple(() for _ in descriptor_shape),
            "padding": "zero",
        }
        descriptor_offsets = (
            "tl.full((), shard_index, tl.int32)",
            f"tl.full((), qkv_n_tile * {block_n // 8}, tl.int32)",
            f"tl.full((), qkv_k_tile * {block_k // 16}, tl.int32)",
            "tl.full((), 0, tl.int32)",
            "tl.full((), 0, tl.int32)",
        )
    result.update({
        "host_tensor_descriptor_requests": (descriptor_request,),
        "weight_descriptor": "weight_descriptor",
        "descriptor_kind": descriptor_kind,
        "descriptor_block_shape": rendered_block_shape,
        "descriptor_offsets": descriptor_offsets,
        "pipeline_contract": dict(pipeline),
        "shared_workspaces": tuple(workspaces),
        "pipeline_channel_field_names": {"weight": ("weight",)},
        "block_n": block_n,
        "block_k": block_k,
        "num_stages": num_stages,
        "direct_lhs": direct_lhs,
        "num_k_tiles": (source_domain["capacity"] + block_k - 1) // block_k,
        "num_n_tiles": (local_n + block_n - 1) // block_n,
        "consumer_warps": consumer_warps,
        "worker_width": worker_width,
        "producer_warps": int(parameters["producer_warps"]),
        "producer_registers": int(parameters["producer_registers"]),
    })
    if variant == "packed_gemv_smem_pipeline":
        reduction_group = parameters.get("reduction_group")
        threads_n = block_n // consumer_warps
        if (
            not isinstance(reduction_group, int) or isinstance(reduction_group, bool)
            or reduction_group <= 0 or reduction_group & (reduction_group - 1)
            or block_k % reduction_group or block_n % consumer_warps
            or threads_n <= 0 or worker_width % threads_n
            or reduction_group % (worker_width // threads_n)
        ):
            raise CodegenError("PackedQKV SIMT has an invalid reduction/worker partition.")
        result.update({
            "reduction_group": reduction_group,
            "reduction_groups_per_stage": block_k // reduction_group,
            "consumer_size_per_thread": (1, reduction_group // (worker_width // threads_n)),
            "consumer_threads_per_warp": (threads_n, worker_width // threads_n),
            "consumer_warps_per_cta": (consumer_warps, 1),
        })
    return result


def _dense_weight_access(
    binding: Mapping[str, object],
    *,
    packed_layout: str | None,
    transpose_b: bool,
    local_n: str,
    local_k: str,
    global_n: str,
    global_k: str,
) -> tuple[str, str]:
    """Address a dense RHS in the coordinate space declared by its ABI.

    Canonical-global storage is indexed with logical N/K coordinates. A
    compact owner component is already boxed into a dense local tensor, so
    both the pointer and coordinates must remain owner-local. Mixing these
    conventions aliases K groups with N owners when both dimensions contain
    more than one physical group.
    """

    abi = binding["abi"]
    coordinate_space = str(abi.get("coordinate_space"))
    if coordinate_space == "canonical_global":
        pointer = emit_storage_pointer(abi, str(binding["runtime_argument"]))
        n_coordinate = global_n
        k_coordinate = global_k
        emit_offset = emit_global_scalar_offset
    elif coordinate_space == "local":
        pointer = _pointer(binding)
        n_coordinate = local_n
        k_coordinate = local_k
        emit_offset = emit_local_scalar_offset
    else:
        raise CodegenError(
            "TIR DenseMatMul RHS has an unsupported coordinate space "
            f"{coordinate_space!r}."
        )

    if packed_layout is None:
        lane_shape = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
        if lane_shape:
            if len(lane_shape) != 1:
                raise CodegenError(
                    "TIR DenseMatMul generic vector RHS must have one N-axis lane dimension."
                )
            lane_count = lane_shape[0]
            n_coordinate = f"(({n_coordinate}) // {lane_count})"
            lane_coordinate = f"(({global_n}) % {lane_count})"
        else:
            lane_coordinate = None
        coordinates = (
            (n_coordinate, k_coordinate)
            if transpose_b
            else (k_coordinate, n_coordinate)
        )
        return pointer, emit_offset(abi, coordinates, lane_coordinate=lane_coordinate)

    if packed_layout != "k_major_n8_k16":
        raise CodegenError(
            f"TIR DenseMatMul has unsupported packed layout {packed_layout!r}."
        )
    shape = _static_shape(abi, "logical_shape")
    lanes = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
    if lanes:
        if len(shape) != 2 or lanes != (8, 2, 8):
            raise CodegenError(
                "Typed k_major_n8_k16 RHS must be [K/16,N/8] of "
                "VectorType(N8,KPack2,KVector8)."
            )
        lane_coordinate = (
            f"(({n_coordinate}) % 8) * 16 + (({k_coordinate}) % 16)"
        )
        return pointer, emit_offset(
            abi,
            (f"({k_coordinate}) // 16", f"({n_coordinate}) // 8"),
            lane_coordinate=lane_coordinate,
        )

    if len(shape) != 4:
        raise CodegenError(
            "Scalar-physical k_major_n8_k16 RHS must have rank four."
        )
    payload_width = shape[3]
    payload = f"(({n_coordinate}) % 8) * 16 + (({k_coordinate}) % 16)"
    strides = tuple(int(value) for value in abi["scalar_storage_strides"])
    if len(strides) != 4:
        raise CodegenError(
            "Scalar-physical k_major_n8_k16 RHS stride rank disagrees with its "
            "logical shape."
        )
    if strides[2] == payload_width * strides[3]:
        # The two trailing axes only carry one 128-element payload slot, and
        # here they are contiguous, so splitting the slot across them is the
        # identity: `(p // w) * (w * s) + (p % w) * s == p * s` for
        # `0 <= p < 2 * w`. Emit the collapsed form. The split form is
        # value-identical but not code-identical: Triton cannot fold `//`/`%`
        # back through the stride multiply, so the weight load loses its
        # provable contiguity and stops being treated as a contiguous stream.
        # On BI-V150 the split form costs ~5 ms per token, dominated by the
        # GLU and QKV weight traffic.
        offset = emit_offset(
            abi,
            (
                f"({k_coordinate}) // 16",
                f"({n_coordinate}) // 8",
                "0",
                payload,
            ),
        )
        zero_term = f"(0) * {strides[2]} + "
        if zero_term not in offset:
            raise CodegenError(
                "Collapsed k_major_n8_k16 payload addressing did not emit the "
                "expected zero group term."
            )
        return pointer, offset.replace(zero_term, "", 1)
    return pointer, emit_offset(
        abi,
        (
            f"({k_coordinate}) // 16",
            f"({n_coordinate}) // 8",
            f"({payload}) // {payload_width}",
            f"({payload}) % {payload_width}",
        ),
    )


def _k_major_n8_k16_k_contiguity(
    weight_abi: Mapping[str, object],
    source_abi: Mapping[str, object],
    *,
    local_k_capacity: int,
    block_k: int,
) -> int:
    """Return 16 when every 16-aligned K run of a k_major_n8_k16 weight tile is
    provably one contiguous, 16-element-aligned run of storage, else 1.

    The K coordinate used to address canonical storage is checked by
    evaluating the source's local-to-logical mapping for every owner, so a
    template may only assert this to the compiler when it actually holds.
    """

    run = 16
    if local_k_capacity % run or block_k % run:
        return 1
    lanes = tuple(int(value) for value in weight_abi.get("scalar_lane_shape", ()))
    if lanes:
        if lanes != (8, 2, 8):
            return 1
    else:
        shape = _static_shape(weight_abi, "logical_shape")
        strides = tuple(int(value) for value in weight_abi.get("scalar_storage_strides", ()))
        if (len(shape) != 4 or len(strides) != 4 or strides[3] != 1
                or strides[2] != shape[3] or strides[0] % run or strides[1] % run):
            return 1
    coordinate_space = str(weight_abi.get("coordinate_space"))
    if coordinate_space == "local":
        return run
    if coordinate_space != "canonical_global":
        return 1
    if int(source_abi.get("scalar_lane_count", 1)) != 1:
        return 1
    rank = len(_static_shape(source_abi, "local_capacity_shape"))
    distributed = source_abi.get("distributed_type")
    placement = distributed.get("placement") if isinstance(distributed, Mapping) else None
    hierarchy = (
        tuple(int(value) for value in placement.get("hierarchy", ()))
        if isinstance(placement, Mapping) else ()
    )
    shard_names = tuple(f"__shard{axis}" for axis in range(len(hierarchy)))
    try:
        expression = emit_logical_coordinate(
            source_abi, rank - 1, (*("0",) * (rank - 1), "__k"),
            shard_coordinates=shard_names or None,
        )
        code = parse_arithmetic_expr(expression)
        for shard in itertools.product(*(range(extent) for extent in hierarchy)):
            names = dict(zip(shard_names, shard))
            for start in range(0, local_k_capacity, run):
                first = code.evaluate({**names, "__k": start})
                if first % run:
                    return 1
                for offset in range(1, run):
                    if code.evaluate({**names, "__k": start + offset}) != first + offset:
                        return 1
    except Exception:
        return 1
    return run


def _verify_k_major_n8_k16_weight(
    abi: Mapping[str, object], global_n: int, global_k: int
) -> None:
    shape = _static_shape(abi, "logical_shape")
    lanes = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
    scalar_physical = (
        len(shape) == 4
        and shape[0] * 16 == global_k
        and shape[1] * 8 == global_n
        and shape[2] * shape[3] == 128
        and int(abi.get("scalar_lane_count", 1)) == 1
    )
    typed_vector = (
        len(shape) == 2
        and lanes == (8, 2, 8)
        and shape[0] * 16 == global_k
        and shape[1] * 8 == global_n
        and int(abi.get("scalar_lane_count", 1)) == 128
    )
    if not (scalar_physical or typed_vector):
        raise CodegenError(
            "TIR k_major_n8_k16 weight ABI disagrees with its logical N/K."
        )
