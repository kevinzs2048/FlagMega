# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
)
from flagmega.codegen.triton.renderers.common import _buffer, _pointer, _static_shape, _triton_dtype
from flagmega.codegen.triton.renderers.distributed.boxing import _owner_local_operand_offset, _tensor_output_writer_active
from flagmega.errors import CodegenError
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from math import prod


def _embedding_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.layout.fusion import producer_post_program
    from flagmega.codegen.triton.implementation import ASCEND_BYTE_EMBEDDING_TILE
    indices = _buffer(raw, "inputs", "indices")
    weight = _buffer(raw, "inputs", "weight")
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    local_shape = _static_shape(result_abi, "local_capacity_shape")
    if len(local_shape) != 2:
        raise CodegenError("TIR embedding requires token and feature axes.")
    lanes = int(result_abi.get("scalar_lane_count", 1))
    encoding = raw.get("semantic_attrs", {}).get("weight_encoding")
    if encoding is not None:
        declared = tuple(raw.get("semantic_attrs", {}).get("output_lanes", ()))
        supported = BLOCK_BYTES if raw.get("platform") == "hexagon" else {"IQ4_NL", "IQ4_XS", "Q4_0", "Q4_K", "Q8_0"}
        if (encoding not in supported or weight["abi"].get("scalar_dtype") != "uint8"
                or tuple(weight["abi"].get("scalar_lane_shape", ()))
                or (result_abi.get("scalar_dtype") != raw.get("semantic_attrs", {}).get("output_data_type", "bfloat16")
                    and not raw.get("semantic_attrs", {}).get("post_ops"))
                or tuple(result_abi.get("scalar_lane_shape", ())) != declared
                or lanes != prod(declared)):
            raise CodegenError("Native embedding requires scalar UINT8 rows and the declared output lanes and dtype.")
    if encoding is None and (tuple(weight["abi"].get("scalar_lane_shape", ())) != tuple(result_abi.get("scalar_lane_shape", ()))):
        raise CodegenError("Embedding weight and output must have identical vector element lanes.")
    local_feature = "local_offsets" if lanes == 1 else f"(local_offsets // {lanes})"
    lane_coordinate = None if lanes == 1 else f"(local_offsets % {lanes})"
    coordinates = ("embedding_row", local_feature)
    global_token = emit_logical_coordinate(result_abi, 0, coordinates)
    global_feature = emit_logical_coordinate(result_abi, 1, coordinates)
    if encoding is not None and lanes > 1:
        global_feature = f"(({global_feature}) * {lanes} + ({lane_coordinate}))"
    weight_abi = weight["abi"]
    weight_space = str(weight_abi["coordinate_space"])
    if encoding is not None:
        if weight_space != "canonical_global":
            raise CodegenError("Native embedding decoding requires canonical complete byte rows.")
        weight_offset = "0"
    elif weight_space == "canonical_global":
        # The table spans the whole vocabulary, so the row address is global.
        weight_offset = emit_global_scalar_offset(
            weight_abi, ("token_id", global_feature), lane_coordinate=lane_coordinate,
        )
    elif weight_space in {"local", "parent_shard_local"}:
        # A chip-compact table still holds every vocabulary row: the
        # distributed provider keeps that axis broadcast because a token id is a
        # runtime value no single owner can answer for.  Only the feature axis
        # is split, and it is projected exactly onto the output's feature
        # policy, so this owner reads the features it also writes and the local
        # feature coordinate addresses them directly.
        weight_offset = emit_local_scalar_offset(
            weight_abi, ("token_id", local_feature), lane_coordinate=lane_coordinate,
        )
    else:
        raise CodegenError(
            "Embedding lookup requires a canonical or chip-local vocabulary "
            f"table, got coordinate space {weight_space!r}."
        )
    padding_idx = raw.get("semantic_attrs", {}).get("padding_idx")
    if padding_idx is not None and int(padding_idx) < 0:
        padding_idx = int(padding_idx) + _static_shape(weight_abi, "logical_shape")[0]
    hidden = _static_shape(weight_abi, "logical_shape")[1]
    block_bytes = 0
    if encoding is not None:
        block_bytes = BLOCK_BYTES[encoding]
        if hidden % block_bytes:
            raise CodegenError("Native GGUF embedding has an incomplete packed row.")
        if encoding in {"Q4_0", "Q8_0"} and tuple(weight_abi["scalar_storage_strides"])[-1] != 1:
            raise CodegenError(f"{encoding} embedding requires contiguous bytes within each row.")
        hidden = hidden // block_bytes * block_elements(encoding)
    post = producer_post_program(raw, "value")
    local_capacity = local_shape[-1] * lanes
    tile = int(raw["parameters"]["elements_per_program"])
    byte_feature_tile = (
        ASCEND_BYTE_EMBEDDING_TILE
        if encoding is None and local_shape[0] == 1 and lanes == 1
        and result_abi.get("scalar_dtype") == "uint8" and not raw.get("semantic_attrs", {}).get("post_ops")
        else 0
    )
    if encoding == "Q4_0" or encoding == "Q8_0" and raw.get("platform") == "ascend":
        tile = max(32, tile)
    if encoding == "Q8_0" and local_shape[0] == 1 and not post.get("fusion_post_lines"):
        # Decode the selected row in one pass for the usual decode widths.
        tile = max(tile, min(2048, 1 << (local_capacity - 1).bit_length()))
    return {
        **post,
        "indices": _pointer(indices),
        "indices_offset": _owner_local_operand_offset(indices["abi"], (global_token,)),
        "rows": local_shape[0],
        "local_m": local_shape[0],
        "row_active": f"(embedding_row < ({emit_active_extent(result_abi, 0)}))",
        "weight": _pointer(weight),
        "result": _pointer(result),
        "local_capacity": local_capacity,
        "active": f"({emit_active_extent(result_abi, 1)}) * {lanes}",
        "weight_offset": weight_offset,
        "native_weight_row_offset": (
            emit_global_scalar_offset(weight_abi, ("token_id", "0"))
            if encoding is not None else None
        ),
        "global_feature": global_feature,
        "contiguous_native_features": global_feature.strip("()") == "local_offsets",
        "weight_hidden": hidden,
        "result_offset": emit_local_scalar_offset(
            result_abi, coordinates, lane_coordinate=lane_coordinate,
        ),
        "writer_active": _tensor_output_writer_active(result_abi),
        "tile": tile,
        "byte_feature_tile": byte_feature_tile,
        "vocab_size":
        _static_shape(weight_abi, "logical_shape")[0],
        "padding_idx":
        -1 if padding_idx is None else int(padding_idx),
        "weight_encoding":
        encoding,
        "weight_scalar_dtype": _triton_dtype(str(weight_abi["scalar_dtype"])),
        "native_value_type": _triton_dtype(raw.get("semantic_attrs", {}).get("output_data_type", "bfloat16")),
        "weight_block_bytes":
        block_bytes,
        "weight_block_elements":
        256 if encoding is None else block_elements(encoding),
        "weight_hidden":
        hidden,
    }
