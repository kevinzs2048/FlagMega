# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dense one-owner ABI bindings for grouped stream mixing."""

from collections.abc import Mapping
from math import prod

from flagmega.codegen.triton.renderers.common import _buffer, _parameter, _pointer, _static_shape, dense_row_abi
from flagmega.errors import CodegenError


def _is_dynamic_task(raw):
    mapping = raw.get("parameters", {}).get("task_mapping")
    return isinstance(mapping, Mapping) and "work_size" in mapping


def _is_chip_shared(*bindings):
    return all(
        b["abi"].get("memory_sharing_scope") != "block"
        and str(b["abi"].get("storage_kind")) in {"canonical_global", "compact_per_chip"}
        for b in bindings
    )


def hc_pre_norm_call(raw):
    if raw["variant"] == "norm_down_gate":
        return _hc_pre_norm_call(raw)
    attrs = raw["semantic_attrs"]
    streams = _buffer(raw, "inputs", "streams")
    weight = _buffer(raw, "inputs", "norm_weight")
    tokens, packed = dense_row_abi(streams["abi"], "float32")
    width = packed // attrs["hc_count"]
    residual = any(value["formal"] == "result_1" for value in raw["outputs"])
    result = _buffer(raw, "outputs", "result_1" if residual else "result")
    if dense_row_abi(result["abi"], attrs["output_dtype"]) != (tokens, packed):
        raise CodegenError("HcPreNorm requires a full packed stream output.")
    weight_abi = weight["abi"]
    weight_shape = _static_shape(weight_abi, "logical_shape")
    weight_elements = prod(weight_shape)
    strides = tuple(prod(weight_shape[i + 1:]) for i in range(len(weight_shape)))
    if (weight_elements not in (packed, tokens * packed)
            or _static_shape(weight_abi, "local_capacity_shape") != weight_shape
            or tuple(weight_abi["scalar_storage_strides"]) != strides
            or weight_abi["scalar_dtype"] not in ("float32", "bfloat16")):
        raise CodegenError("HcPreNorm requires dense packed normalization weights.")
    optional = {}
    if residual:
        delta = _buffer(raw, "inputs", "residual")
        updated = _buffer(raw, "outputs", "result_0")
        if any(dense_row_abi(binding["abi"], "float32") != (tokens, packed) for binding in (delta, updated)):
            raise CodegenError("HcPreNorm requires full residual and updated stream rows.")
        optional = {"residual": _pointer(delta), "updated": _pointer(updated)}
    chip_shared = _is_chip_shared(result, updated) if residual else _is_chip_shared(result)
    return {
        **attrs, **optional, "streams": _pointer(streams), "weight": _pointer(weight), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width,
        "block_width": 1 << (width - 1).bit_length(), "dynamic_grid": _is_dynamic_task(raw),
        "chip_shared": chip_shared,
        "weight_stride": 0 if weight_elements == packed else packed, "tile": raw["parameters"]["elements_per_program"],
    }


def hc_pre_down_gate_call(raw):
    attrs = raw["semantic_attrs"]
    down = _buffer(raw, "inputs", "down")
    tokens, rank = dense_row_abi(down["abi"], "float32")
    head = attrs["up_rank"]
    has_injection = rank > head
    up = _buffer(raw, "outputs", "result_0" if has_injection else "result")
    if dense_row_abi(up["abi"], "float32") != (tokens, head):
        raise CodegenError("HcPreDownGate requires a dense head output.")
    optional = {}
    if has_injection:
        inject = _buffer(raw, "outputs", "result_1")
        if dense_row_abi(inject["abi"], "float32") != (tokens, rank - head):
            raise CodegenError("HcPreDownGate requires a dense injection output.")
        optional["inject"] = _pointer(inject)
    chip_shared = _is_chip_shared(up, inject) if has_injection else _is_chip_shared(up)
    return {
        **attrs, **optional, "down": _pointer(down), "result": _pointer(up), "tokens": tokens, "rank": rank,
        "chip_shared": chip_shared,
        "tile": raw["parameters"]["elements_per_program"],
    }


def hc_pre_collapse_call(raw):
    if raw["variant"] == "up_collapse":
        return _hc_pre_collapse_call(raw)
    attrs = raw["semantic_attrs"]
    norm = _buffer(raw, "inputs", "norm_x")
    up = _buffer(raw, "inputs", "up")
    q8 = raw["parameters"].get("q8_1_epilogue", False)
    result = _buffer(raw, "outputs", "result_0" if q8 else "result")
    tokens, packed = dense_row_abi(norm["abi"], "float32")
    width = packed // attrs["hc_count"]
    tile = raw["parameters"]["elements_per_program"]
    if (dense_row_abi(up["abi"], "float32") != (tokens, packed)
            or dense_row_abi(result["abi"], "float32") != (tokens, width)):
        raise CodegenError("HcPreCollapse requires matched dense stream and output rows.")
    optional = {}
    if q8:
        quant = _buffer(raw, "outputs", "result_1")
        if (width % tile or tile % 32
                or dense_row_abi(quant["abi"], "uint8") != (tokens, width // 32 * 36)
                or quant["abi"]["alignment_bytes"] % 4):
            raise CodegenError("HcPreCollapse Q8_1 requires whole tiles and a dense aligned packed result.")
        optional["q8_result"] = _pointer(quant)
    return {
        **attrs, **optional, "norm": _pointer(norm), "up": _pointer(up), "result": _pointer(result),
        "tokens": tokens, "packed": packed, "width": width, "tile": tile,
        "chip_shared": _is_chip_shared(result),
        "tiles_per_token": (width + tile - 1) // tile, "dynamic_grid": _is_dynamic_task(raw),
    }


def _hc_pre_norm_call(raw):
    rows, row_bytes = dense_row_abi(_buffer(raw, "inputs", "down_weight")["abi"], "uint8")
    layout = raw["semantic_attrs"].get("weight_layout", "legacy")
    block_bytes = 34 if layout == "tiled_transposed_f16_codes" else 18
    if row_bytes != 8192 // 32 * block_bytes or rows not in (256, 260):
        raise CodegenError("HC down projection requires dense packed rows.")
    packed = 8192
    has_gates = rows > 256
    residual = bool(_parameter(raw, "inputs", "residual")["buffers"])
    result_names = ["norm", "head", *(("gates",) if has_gates else ()), *(("updated",) if residual else ())]
    result_widths = {"norm": packed, "head": 256, "gates": 4, "updated": packed}
    fields = {}
    for index, name in enumerate(result_names):
        binding = _buffer(raw, "outputs", f"result_{index}")
        if dense_row_abi(binding["abi"], "float32") != (1, result_widths[name]):
            raise CodegenError("HC normalization and down projection require dense result rows.")
        fields[name] = _pointer(binding)
    affine = _buffer(raw, "inputs", "norm_weight")["abi"]
    affine_shape = _static_shape(affine, "logical_shape")
    affine_strides = tuple(prod(affine_shape[i + 1:]) for i in range(len(affine_shape)))
    if (prod(affine_shape) != packed or affine["scalar_dtype"] not in ("float32", "bfloat16")
            or tuple(affine["scalar_storage_strides"]) != affine_strides
            or _static_shape(affine, "local_capacity_shape") != affine_shape):
        raise CodegenError("HC normalization requires dense packed affine weights.")
    for name in ("streams", "norm_weight", "down_weight", *(("residual",) if residual else ())):
        binding = _buffer(raw, "inputs", name)
        if name in ("streams", "residual") and dense_row_abi(binding["abi"], "float32") != (1, packed):
            raise CodegenError("HC normalization requires dense input streams.")
        fields[name] = _pointer(binding)
    return {**raw["semantic_attrs"], **fields, "rows": rows, "has_residual": residual,
            "legacy_layout": layout == "legacy", "f16_codes": block_bytes == 34}


def _hc_pre_collapse_call(raw):
    layout = raw["semantic_attrs"].get("weight_layout", "legacy")
    block_bytes = 34 if layout == "tiled_transposed_f16_codes" else 18
    fields = {}
    for group, name, dtype, shape in (
        ("inputs", "norm_x", "float32", (1, 8192)),
        ("inputs", "head", "float32", (1, 256)),
        ("inputs", "up_weight", "uint8", (8192, 256 // 32 * block_bytes)),
        ("outputs", "result", "float32", (1, 2048)),
    ):
        binding = _buffer(raw, group, name)
        if dense_row_abi(binding["abi"], dtype) != shape:
            raise CodegenError("HC up projection and collapse require dense packed rows.")
        fields[name] = _pointer(binding)
    return {**raw["semantic_attrs"], **fields, "tile": raw["parameters"]["elements_per_program"],
            "vector_cores": raw["parameters"].get("vector_cores", 48), "legacy_layout": layout == "legacy",
            "f16_codes": block_bytes == 34}
