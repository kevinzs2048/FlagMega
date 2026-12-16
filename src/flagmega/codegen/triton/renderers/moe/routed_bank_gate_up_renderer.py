# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the direct-bank kernel's contiguous CHIP buffer contract."""

from math import prod

from flagmega.errors import CodegenError
from flagmega.ir.launch_recipe import TaskLaunchRecipe
from flagmega.passes.tir.canonicalize_planar_routed_q4_weights import (
    F16_CODE_BLOCK_BYTES, Q4_BLOCK_BYTES, routed_planar_tile_n,
)


def routed_bank_schedule(raw, rows, width, routes, buffers, *, gate_up):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    parameters = raw["parameters"]
    splits = parameters.get("routed_k_splits")
    if splits is None:
        return {}
    groups = parameters.get("routed_route_groups", 1)
    fp16 = parameters.get("planar_q4_0_fp16_codes", False)
    weights = buffers[2:4] if gate_up else buffers[2:3]
    expected_bytes = width // 32 * (F16_CODE_BLOCK_BYTES if fp16 else Q4_BLOCK_BYTES)
    if any(_static_shape(weight["abi"], "logical_shape")[-2:] != (rows, expected_bytes) for weight in weights):
        raise CodegenError("Scheduled routed Q4_0 requires a matching packed weight layout.")
    plan = {
        "routed_k_splits": splits, "routed_route_groups": groups,
        "routed_fp16_codes": fp16, "routed_vector_cores": parameters["routed_vector_cores"],
    }
    partial_count = splits * groups
    if partial_count > 1:
        elements = rows * routes if gate_up else rows
        if gate_up:
            shape = (2, splits, routes, rows)
            cores = parameters["routed_vector_cores"]
            extent = (elements + cores - 1) // cores
            tile = max(32, 1 << (extent - 1).bit_length())
        else:
            tile = parameters["tile_n"]
            shape = (rows // tile, groups, tile)
        workspace = _buffer(raw, "workspaces", "routed_partials")
        abi = workspace["abi"]
        if (_static_shape(abi, "logical_shape") != shape or abi["scalar_dtype"] != "float32"
                or abi["owner_count"] != 1 or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError("Scheduled routed Q4_0 requires a single CHIP partial workspace.")
        plan.update(
            routed_partials=_pointer(workspace), routed_reduce_tile=tile, routed_reduce_elements=elements,
            routed_partial_count=partial_count, routed_phase="partials",
        )
    return plan


def routed_bank_gate_up_call(raw):
    from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape

    names = ("value", "router_expert_ids", "gate_weight", "up_weight", "result")
    buffers = tuple(_buffer(raw, "outputs" if name == "result" else "inputs", name) for name in names)
    shapes = tuple(_static_shape(buffer["abi"], "logical_shape") for buffer in buffers)
    parameters = raw["parameters"]
    cooperative = "task_mapping" not in parameters
    for name, shape, buffer in zip(names, shapes, buffers, strict=True):
        abi = buffer["abi"]
        strides = tuple(prod(shape[i + 1:]) for i in range(len(shape)))
        if (tuple(abi["local_capacity_shape"]) != shape or tuple(abi["scalar_storage_strides"]) != strides
                or abi["scalar_lane_count"] != 1 or (not cooperative and abi["owner_count"] != 1)
                or abi["memory_sharing_scope"] != "chip"):
            raise CodegenError(f"Routed gate/up {name!r} requires contiguous chip storage with one owner.")
    value_abi = buffers[0]["abi"]
    mapping = parameters.get("task_mapping")
    return {
        "pointers": [_pointer(buffer) for buffer in buffers],
        **routed_bank_schedule(raw, shapes[-1][1], shapes[0][1], shapes[1][1], buffers, gate_up=True),
        "hidden_size": shapes[0][1],
        "expert_rows": shapes[-1][1],
        "tile_n": parameters["tile_n"],
        "cooperative": cooperative,
        "compute_num_warps": parameters["compute_num_warps"],
        "pair_unroll": parameters.get("pair_unroll"),
        "prefetch": parameters.get("prefetch"),
        "v3": parameters.get("v3", False),
        "v4": parameters.get("v4", False),
        "fp32_simt": parameters.get("fp32_simt", False),
        "cache": parameters.get("cache", ""),
        "pre_load": parameters.get("pre_load", False),
        "pipeline": parameters.get("pipeline", False),
        "vector_source": (value_abi["alignment_bytes"] % 16 == 0
                          and value_abi["pool_byte_offset"] % 16 == 0),
        "gate_aligned": buffers[2]["abi"]["alignment_bytes"] % 8 == 0,
        "up_aligned": buffers[3]["abi"]["alignment_bytes"] % 8 == 0,
        "routes": shapes[1][1],
        "blk_blocks": parameters.get("blk_blocks"),
        "num_stages": parameters.get("num_stages", 1),
        "hoist_x": parameters.get("hoist_x", False),
        "planar_tile_n": routed_planar_tile_n(parameters, shapes[-1][1], shapes[0][1]),
        "grid_ctas": TaskLaunchRecipe.from_data(mapping).task_count if mapping else None,
        "bank_aligned_2b": all(
            buffers[i]["abi"]["alignment_bytes"] % 2 == buffers[i]["abi"]["pool_byte_offset"] % 2 == 0
            for i in (2, 3)
        ),
        "weight_encoding": raw.get("semantic_attrs", {}).get("weight_encoding", "IQ4_XS"),
    }
