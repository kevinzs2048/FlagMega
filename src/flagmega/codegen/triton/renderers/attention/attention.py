# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Attention call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import Mapping
from ctypes import c_float
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_storage_pointer,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _bounded_vector_tile,
    _buffer,
    _checked_native_views,
    _norm_apply_stats_offsets,
    _buffers,
    _contiguous_vector_strides,
    _local_domain,
    _mesh_coordinates,
    _next_power_of_two,
    _pointer,
    _scalar_expression,
    _scalar_local_domain,
    _static_shape,
    _triton_dtype, _tensor_type,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import (
    _canonical_writer_active,
    _chip_local_owner_group,
    _chip_local_unique_writer_active,
    _distributed_unique_writer_active,
    _invert_split_axis,
    _invert_split_policy,
    _linear_owner_expression,
    _mesh_coordinate,
    _mesh_rank,
    _owner_local_operand_offset,
    _single_partial_hierarchy_axis,
    _tensor_output_writer_active,
)
from flagmega.errors import (
    CodegenError,
    IRSchemaError,
)
from flagmega.ir import DistributedType
from math import (
    isfinite,
    log2,
    prod,
)


def _gather_reduce_qkv_statistics_call(raw):
    from flagmega.codegen.triton.renderers.attention.qkv_statistics_renderer import _logical_view_abi
    from flagmega.ir import TupleType, type_from_data

    partials = tuple(_buffer(raw, "inputs", "qkv", index) for index in range(3))
    logical = raw["semantic_attrs"]["logical_qkv_type"]
    if isinstance(logical, Mapping):
        logical = type_from_data(logical)
    if not isinstance(logical, TupleType) or len(logical.fields) != 3:
        raise CodegenError("Fused QKV statistics require three typed logical views.")
    views = tuple({**dict(source), "abi": _logical_view_abi(source["abi"], field)}
                  for source, field in zip(partials, logical.fields, strict=True))
    return _encode_qkv_rope_with_cache(raw, *views, partial_sources=partials)


def _qkv_rope_with_cache_call(raw) -> dict[str, object]:
    """Encode fused Q/K normalization, RoPE, and paged-cache writes.

    The algorithm is expressed entirely in the local-buffer ABI.  Distribution
    affects active bounds and coordinate expressions; it does not select a
    model-, mesh-, or accelerator-specific kernel body. Rotary pairs must be
    owner-local; Q/K statistics are separate, materialized operands.
    """

    q = _buffer(raw, "inputs", "qkv", 0)
    k = _buffer(raw, "inputs", "qkv", 1)
    v = _buffer(raw, "inputs", "qkv", 2)
    return _encode_qkv_rope_with_cache(raw, q, k, v)


def _encode_qkv_rope_with_cache(
    raw,
    q,
    k,
    v,
    *,
    partial_sources=None,
) -> dict[str, object]:
    """Build the apply-only context for materialized QKV and statistics."""

    q_scale = _buffer(raw, "inputs", "q_scale")
    k_scale = _buffer(raw, "inputs", "k_scale")
    q_bias = _buffer(raw, "inputs", "q_bias")
    k_bias = _buffer(raw, "inputs", "k_bias")
    cosine = _buffer(raw, "inputs", "cos")
    sine = _buffer(raw, "inputs", "sin")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    layer_id = _buffer(raw, "inputs", "layer_id")
    advance = _buffer(raw, "inputs", "advance_sequence")
    q_result = _buffer(raw, "outputs", "result_0")

    if raw["variant"] == "decode_local" and any(
            _static_shape(value["abi"], "logical_shape") != _static_shape(value["abi"], "local_capacity_shape")
            or int(value["abi"].get("owner_count", 1)) != 1 for value in (q, k, v, q_result)):
        raise CodegenError("Local QKV RoPE requires complete projections owned by one CTA.")
    attrs = raw.get("semantic_attrs", {})
    qkv_layout = _attention_layout(attrs, "qkv_layout")
    output_layout = _attention_layout(attrs, "attention_layout")
    q_axis = _normalized_axis(attrs, "q_axis", len(qkv_layout))
    k_axis = _normalized_axis(attrs, "k_axis", len(qkv_layout))
    q_context = _qkv_norm_rope_context(
        q,
        _buffer(raw, "inputs", "q_stats") if partial_sources is None else None,
        q_scale,
        q_bias,
        cosine,
        sine,
        q_result,
        input_layout=qkv_layout,
        output_layout=output_layout,
        axis=q_axis,
        epsilon=attrs.get("q_epsilon"),
        use_mean=attrs.get("q_use_mean"),
        round_before_scale=bool(attrs.get("q_round_before_scale", False)),
        rotary_dim=attrs.get("rotary_dim"),
        prefix="qkv_q",
        tile=raw["parameters"]["elements_per_program"],
    )
    k_context = _qkv_norm_rope_context(
        k,
        _buffer(raw, "inputs", "k_stats") if partial_sources is None else None,
        k_scale,
        k_bias,
        cosine,
        sine,
        None,
        input_layout=qkv_layout,
        output_layout=output_layout,
        axis=k_axis,
        epsilon=attrs.get("k_epsilon"),
        use_mean=attrs.get("k_use_mean"),
        round_before_scale=bool(attrs.get("k_round_before_scale", False)),
        rotary_dim=attrs.get("rotary_dim"),
        prefix="qkv_k",
        tile=raw["parameters"]["elements_per_program"],
    )
    v_context = _attention_scalar_domain(v["abi"], qkv_layout, "qkv_v_offsets")

    for head in (q_context, k_context):
        head["intermediate_type"] = (head["input_type"] if attrs.get("round_qk_intermediates", True)
                                     else "tl.float32")

    if partial_sources is not None:
        from flagmega.codegen.triton.renderers.attention.qkv_statistics_renderer import partial_qkv_access
        for source, head, prefix in zip(partial_sources, (q_context, k_context), ("qkv_q", "qkv_k")):
            for name, domain in (("partial_reduce", "reduce_domain"), ("partial_input", "apply_domain"),
                                 ("partial_partner", "partner_domain")):
                head[name] = partial_qkv_access(source, head[domain], qkv_layout, f"{prefix}_partial_member",
                                               materialized_dtype=head["input_type"])
        v_context["partial_input"] = partial_qkv_access(
            partial_sources[2], v_context, qkv_layout, "qkv_v_partial_member",
            materialized_dtype=_triton_dtype(str(v["abi"]["scalar_dtype"])))

    cache_abi = state[0]["abi"]
    cache_shape = _static_shape(cache_abi, "logical_shape")
    if len(cache_shape) != 6:
        raise CodegenError(
            "QKVRoPEWithCache requires paged cache "
            "[block, layer, key/value, block_offset, head, dimension]."
        )
    cache_lanes = int(cache_abi.get("scalar_lane_count", 1))
    if cache_lanes <= 0:
        raise CodegenError("QKVRoPEWithCache cache lanes must be positive.")
    cache_head_dim = cache_shape[-1] * cache_lanes
    if (
        q_context["head_dim"] != cache_head_dim
        or k_context["head_dim"] != cache_head_dim
        or v_context["global_extents"]["dim"] != cache_head_dim
    ):
        raise CodegenError(
            "QKVRoPEWithCache Q/K/V scalar head dimensions disagree with the cache."
        )
    if (
        k_context["apply_domain"]["global_extents"]["head"] != cache_shape[-2]
        or v_context["global_extents"]["head"] != cache_shape[-2]
    ):
        raise CodegenError(
            "QKVRoPEWithCache K/V head counts disagree with the cache."
        )

    layer_expression = _scalar_expression(layer_id)
    # The query chunk may carry more than one token (prefill). Each token writes
    # its K/V to a distinct cache slot (chunk base + its own sequence position),
    # so the physical block and in-block offset are computed per token in the
    # kernel (see cache_seq). Decode (one token, seq coordinate 0) is unchanged.
    q_context["cache_seq"] = q_context["apply_domain"]["global_by_kind"]["seq"]
    k_context["cache_seq"] = k_context["apply_domain"]["global_by_kind"]["seq"]
    v_context["cache_seq"] = v_context["global_by_kind"]["seq"]
    k_context["cache_offset"] = _paged_cache_scalar_offset(
        cache_abi,
        k_context["apply_domain"],
        cache_index=0,
        layer=layer_expression,
        physical_block="qkv_k_cache_physical_block",
        block_offset="qkv_k_cache_block_offset",
    )
    v_context["cache_offset"] = _paged_cache_scalar_offset(
        cache_abi,
        v_context,
        cache_index=1,
        layer=layer_expression,
        physical_block="qkv_v_cache_physical_block",
        block_offset="qkv_v_cache_block_offset",
    )
    v_context.update({
        "input": _pointer(v),
        "input_offset": v_context["offset"],
        "writer_active": _distributed_unique_writer_active(
            v["abi"], writer_ordinal=1
        ),
        "tile": _bounded_vector_tile(
            raw["parameters"]["elements_per_program"],
            v_context["capacity"],
            name="QKVRoPEWithCache V elements_per_program",
        ),
    })
    k_context["writer_active"] = _distributed_unique_writer_active(
        k["abi"], writer_ordinal=0
    )
    q_context["compute_active"] = q_context.get("writer_active", "True")
    k_context["compute_active"] = k_context["writer_active"]
    v_context["compute_active"] = v_context["writer_active"]

    num_tokens = q_context["apply_domain"]["global_extents"]["seq"]
    if (k_context["apply_domain"]["global_extents"]["seq"] != num_tokens
            or v_context["global_extents"]["seq"] != num_tokens):
        raise CodegenError("QKVRoPEWithCache Q/K/V must cover the same query chunk.")
    k_context["cache_token"] = k_context["apply_domain"]["global_by_kind"]["seq"]
    v_context["cache_token"] = v_context["global_by_kind"]["seq"]

    return {
        "headwise_partial": (
            partial_sources is not None and q_axis == k_axis == qkv_layout.index("dim") == 2
            and all(head["tile"] == head["reduction_capacity"] == head["head_dim"]
                    for head in (q_context, k_context))
            and v_context["tile"] == v_context["capacity"]
        ),
        "q": q_context,
        "k": k_context,
        "v": v_context,
        "kv_cache": _pointer(state[0]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "query_start_loc": _pointer(state[1]),
        "block_table": _pointer(state[4]),
        "layer_id": layer_expression,
        "advance_sequence": _scalar_expression(advance),
        "block_size": cache_shape[3],
        "num_layers": cache_shape[1],
        "num_kv_heads": cache_shape[4],
        "k_cache_head": k_context["apply_domain"]["global_by_kind"]["head"],
        "v_cache_head": v_context["global_by_kind"]["head"],
        "v_cache_dim": v_context["global_by_kind"]["dim"],
        "v_head_dim": cache_head_dim,
        "num_tokens": k_context["apply_domain"]["global_extents"]["seq"],
    }


def _attention_layout(attrs, name: str) -> tuple[str, str, str]:
    raw = attrs.get(name) if isinstance(attrs, Mapping) else None
    if not isinstance(raw, (tuple, list)):
        raise CodegenError(f"QKVRoPEWithCache requires {name} metadata.")
    layout = tuple(str(value) for value in raw)
    if len(layout) != 3 or set(layout) != {"seq", "head", "dim"}:
        raise CodegenError(
            f"QKVRoPEWithCache has invalid {name} {layout!r}."
        )
    return layout


def _normalized_axis(attrs, name: str, rank: int) -> int:
    value = attrs.get(name) if isinstance(attrs, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise CodegenError(f"QKVRoPEWithCache {name} must be an integer.")
    result = value + rank if value < 0 else value
    if result < 0 or result >= rank:
        raise CodegenError(
            f"QKVRoPEWithCache {name} {value} is outside rank {rank}."
        )
    return result


def _qkv_norm_rope_context(
    source,
    stats,
    scale,
    bias,
    cosine,
    sine,
    result,
    *,
    input_layout,
    output_layout,
    axis,
    epsilon,
    use_mean,
    prefix,
    tile,
    round_before_scale=False,
    rotary_dim=None,
) -> dict[str, object]:
    source_abi = source["abi"]
    scalar_shape = _attention_scalar_shape(source_abi, input_layout)
    outer_shape = scalar_shape[:axis]
    reduction_shape = scalar_shape[axis:]
    outer_coordinates = _unflattened_coordinates(
        outer_shape, f"{prefix}_outer_index"
    )
    apply_coordinates = _unflattened_coordinates(
        reduction_shape, f"{prefix}_element_offsets"
    )
    apply_domain = _attention_scalar_coordinates(
        source_abi,
        input_layout,
        (*outer_coordinates, *apply_coordinates),
    )
    stats_offsets = None if stats is None else _norm_apply_stats_offsets(
        stats["abi"], source_abi, axis,
        apply_domain["physical_local_coordinates"],
        tuple(apply_domain["global_by_kind"][kind] for kind in input_layout),
        use_mean,
    )
    dimension = apply_domain["global_by_kind"]["dim"]
    head_dim = apply_domain["global_extents"]["dim"]
    rotary_dim = head_dim if rotary_dim is None else rotary_dim
    if isinstance(rotary_dim, bool) or not isinstance(rotary_dim, int) or not 0 < rotary_dim <= head_dim or rotary_dim % 2:
        raise CodegenError("QKVRoPEWithCache rotary_dim must be a positive even scalar extent within the head.")
    partner = (
        f"tl.where(({dimension}) >= {rotary_dim}, ({dimension}), "
        f"tl.where(({dimension}) < {rotary_dim} // 2, "
        f"({dimension}) + {rotary_dim} // 2, "
        f"({dimension}) - {rotary_dim} // 2))"
    )
    partner_coordinates = dict(apply_domain["global_by_kind"])
    partner_coordinates["dim"] = partner
    partner_offset = _owner_local_attention_offset(
        source_abi, input_layout, partner_coordinates,
    )
    partner_domain = {**apply_domain, "global_by_kind": partner_coordinates,
                      "offset": partner_offset}
    scale_offset = _aligned_parameter_offset(
        scale["abi"], apply_domain, input_layout, start_axis=axis,
        owner=f"{prefix} scale",
    )
    bias_offset = _aligned_parameter_offset(
        bias["abi"], apply_domain, input_layout, start_axis=axis,
        owner=f"{prefix} bias",
    )
    cos_offset = _aligned_parameter_offset(
        cosine["abi"], apply_domain, input_layout,
        start_axis=len(input_layout) - len(_static_shape(cosine["abi"], "logical_shape")),
        owner=f"{prefix} cosine",
    )
    sin_offset = _aligned_parameter_offset(
        sine["abi"], apply_domain, input_layout,
        start_axis=len(input_layout) - len(_static_shape(sine["abi"], "logical_shape")),
        owner=f"{prefix} sine",
    )
    partner_scale_offset = _aligned_parameter_offset(
        scale["abi"], partner_domain, input_layout, start_axis=axis,
        owner=f"{prefix} partner scale",
    )
    partner_bias_offset = _aligned_parameter_offset(
        bias["abi"], partner_domain, input_layout, start_axis=axis,
        owner=f"{prefix} partner bias",
    )
    capacity = prod(reduction_shape, start=1)
    try:
        epsilon_value = float(epsilon)
    except (TypeError, ValueError) as error:
        raise CodegenError(f"QKVRoPEWithCache {prefix} epsilon must be numeric.") from error
    if epsilon_value <= 0 or not isinstance(use_mean, bool):
        raise CodegenError(
            f"QKVRoPEWithCache {prefix} requires positive epsilon and boolean use_mean."
        )
    context = {
        "input": _pointer(source),
        **({"stats": _pointer(stats),
            "stats_sum_offset": stats_offsets[0] if use_mean else None,
            "stats_square_sum_offset": stats_offsets[-1]} if stats is not None else {}),
        "stats_active": " & ".join(
            f"(({coordinate}) < ({emit_active_extent(source_abi, index)}))"
            for index, coordinate in enumerate(outer_coordinates)
        ) or "True",
        "scale": _pointer(scale),
        "bias": _pointer(bias),
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "outer_capacity": prod(outer_shape, start=1),
        "apply_capacity": capacity,
        "reduction_capacity": capacity,
        "normalization_size": prod(
            apply_domain["global_extents"][input_layout[index]]
            for index in range(axis, len(input_layout))
        ),
        "apply_active": apply_domain["active"],
        "input_offset": apply_domain["offset"],
        "partner_offset": partner_domain["offset"],
        "scale_offset": scale_offset,
        "bias_offset": bias_offset,
        "partner_scale_offset": partner_scale_offset,
        "partner_bias_offset": partner_bias_offset,
        "cosine_offset": cos_offset,
        "sine_offset": sin_offset,
        "dimension": dimension,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "epsilon": repr(epsilon_value),
        "round_before_scale": round_before_scale,
        "input_type": _triton_dtype(str(source_abi["scalar_dtype"])),
        "use_mean": use_mean,
        "apply_domain": apply_domain,
        "partner_domain": partner_domain,
        "tile": _bounded_vector_tile(
            tile,
            capacity,
            name=f"QKVRoPEWithCache {prefix} apply tile",
        ),
    }
    if stats is None:
        reduce_coordinates = _unflattened_coordinates(reduction_shape, f"{prefix}_reduce_offsets")
        reduce_domain = _attention_scalar_coordinates(
            source_abi, input_layout, (*outer_coordinates, *reduce_coordinates))
        context.update({"reduce_domain": reduce_domain, "reduce_active": reduce_domain["active"],
                        "reduce_input_offset": reduce_domain["offset"]})
    if result is not None:
        output_offset, output_active = _attention_result_access(
            result["abi"], output_layout, apply_domain
        )
        context.update({
            "output": _pointer(result),
            "output_offset": output_offset,
            "output_active": output_active,
            "writer_active": _canonical_writer_active(result["abi"]),
        })
    return context


def _attention_scalar_domain(abi, layout, flat_coordinate):
    scalar_shape = _attention_scalar_shape(abi, layout)
    coordinates = _unflattened_coordinates(scalar_shape, flat_coordinate)
    result = _attention_scalar_coordinates(abi, layout, coordinates)
    return {**result, "capacity": prod(scalar_shape), "scalar_shape": scalar_shape}


def _attention_scalar_shape(abi, layout):
    shape = list(_static_shape(abi, "local_capacity_shape"))
    logical = _static_shape(abi, "logical_shape")
    if len(shape) != len(layout) or len(logical) != len(layout):
        raise CodegenError(
            "QKVRoPEWithCache attention operands must match their rank-three layout."
        )
    lanes = int(abi.get("scalar_lane_count", 1))
    if lanes <= 0:
        raise CodegenError("QKVRoPEWithCache vector lane count must be positive.")
    shape[layout.index("dim")] *= lanes
    return tuple(shape)


def _attention_scalar_coordinates(abi, layout, scalar_coordinates):
    return _attention_scalar_coordinates_from_kinds(
        abi,
        layout,
        {kind: scalar_coordinates[index] for index, kind in enumerate(layout)},
    )


def _attention_scalar_coordinates_from_kinds(abi, layout, local_by_kind):
    lanes = int(abi.get("scalar_lane_count", 1))
    dimension_axis = layout.index("dim")
    physical_local = []
    lane_coordinate = None
    for axis, kind in enumerate(layout):
        coordinate = str(local_by_kind[kind])
        if axis == dimension_axis and lanes != 1:
            physical_local.append(f"(({coordinate}) // {lanes})")
            lane_coordinate = f"(({coordinate}) % {lanes})"
        else:
            physical_local.append(coordinate)
    global_by_kind = {}
    for axis, kind in enumerate(layout):
        coordinate = emit_logical_coordinate(abi, axis, physical_local)
        if axis == dimension_axis and lanes != 1:
            coordinate = f"(({coordinate}) * {lanes} + ({lane_coordinate}))"
        global_by_kind[kind] = coordinate
    local_shape = _static_shape(abi, "local_capacity_shape")
    logical_shape = _static_shape(abi, "logical_shape")
    active_parts = []
    global_extents = {}
    for axis, kind in enumerate(layout):
        lane_factor = lanes if axis == dimension_axis else 1
        active_parts.append(
            f"(({local_by_kind[kind]}) < ({emit_active_extent(abi, axis)}) * {lane_factor})"
        )
        global_extents[kind] = logical_shape[axis] * lane_factor
    return {
        "local_by_kind": dict(local_by_kind),
        "global_by_kind": global_by_kind,
        "global_extents": global_extents,
        "physical_local_coordinates": tuple(physical_local),
        "lane_coordinate": lane_coordinate,
        "active": " & ".join(active_parts) or "True",
        "offset": emit_local_scalar_offset(
            abi, physical_local, lane_coordinate=lane_coordinate
        ),
        "local_capacity_shape": local_shape,
    }


def _owner_local_attention_offset(abi, layout, global_by_kind):
    lanes = int(abi.get("scalar_lane_count", 1))
    coordinates = [str(global_by_kind[kind]) for kind in layout]
    dim_axis = layout.index("dim")
    lane = None
    if lanes != 1:
        lane = f"(({coordinates[dim_axis]}) % {lanes})"
        coordinates[dim_axis] = f"(({coordinates[dim_axis]}) // {lanes})"
    return _owner_local_operand_offset(abi, coordinates, lane)


def _aligned_parameter_offset(
    abi,
    source_domain,
    source_layout,
    *,
    start_axis,
    owner,
):
    shape = _static_shape(abi, "logical_shape")
    if start_axis < 0 or start_axis + len(shape) != len(source_layout):
        raise CodegenError(
            f"QKVRoPEWithCache {owner} rank does not align with its source suffix."
        )
    lanes = int(abi.get("scalar_lane_count", 1))
    dimension_parameter_axis = None
    local_coordinates = []
    global_coordinates = []
    for parameter_axis, extent in enumerate(shape):
        source_kind = source_layout[start_axis + parameter_axis]
        local_coordinate = source_domain["local_by_kind"][source_kind]
        global_coordinate = source_domain["global_by_kind"][source_kind]
        scalar_extent = extent
        if source_kind == "dim" and lanes != 1:
            dimension_parameter_axis = parameter_axis
            scalar_extent *= lanes
        if scalar_extent == 1:
            local_coordinate = global_coordinate = "0"
        if source_kind == "dim" and lanes != 1:
            local_coordinates.append(f"(({local_coordinate}) // {lanes})")
            global_coordinates.append(f"(({global_coordinate}) // {lanes})")
        else:
            local_coordinates.append(str(local_coordinate))
            global_coordinates.append(str(global_coordinate))
    lane_coordinate = None
    if lanes != 1:
        if dimension_parameter_axis is None:
            raise CodegenError(
                f"QKVRoPEWithCache {owner} vector lanes do not map to dimension."
            )
        dimension = source_domain["global_by_kind"]["dim"]
        lane_coordinate = f"(({dimension}) % {lanes})"
    return _owner_local_operand_offset(abi, global_coordinates, lane_coordinate)


def _attention_result_access(abi, layout, source_domain):
    shape = _static_shape(abi, "logical_shape")
    if len(shape) != len(layout):
        raise CodegenError("QKVRoPEWithCache Q output rank/layout mismatch.")
    lanes = int(abi.get("scalar_lane_count", 1))
    local_coordinates = []
    global_coordinates = []
    lane_coordinate = None
    active = []
    for axis, kind in enumerate(layout):
        local = source_domain["local_by_kind"][kind]
        global_value = source_domain["global_by_kind"][kind]
        lane_factor = lanes if kind == "dim" else 1
        expected = shape[axis] * lane_factor
        if expected != source_domain["global_extents"][kind]:
            raise CodegenError(
                "QKVRoPEWithCache Q output logical shape differs from Q input."
            )
        if kind == "dim" and lanes != 1:
            local_coordinates.append(f"(({local}) // {lanes})")
            global_coordinates.append(f"(({global_value}) // {lanes})")
            lane_coordinate = f"(({local}) % {lanes})"
        else:
            local_coordinates.append(str(local))
            global_coordinates.append(str(global_value))
        active.append(
            f"(({local}) < ({emit_active_extent(abi, axis)}) * {lane_factor})"
        )
    offset = (
        emit_global_scalar_offset(
            abi, global_coordinates, lane_coordinate=lane_coordinate
        )
        if str(abi.get("coordinate_space")) == "canonical_global"
        else emit_local_scalar_offset(
            abi, local_coordinates, lane_coordinate=lane_coordinate
        )
    )
    return offset, " & ".join(active) or "True"


def _paged_cache_scalar_offset(
    abi,
    source_domain,
    *,
    cache_index,
    layer,
    physical_block,
    block_offset,
):
    lanes = int(abi.get("scalar_lane_count", 1))
    dimension = source_domain["global_by_kind"]["dim"]
    coordinates = (
        physical_block,
        layer,
        str(cache_index),
        block_offset,
        source_domain["global_by_kind"]["head"],
        dimension if lanes == 1 else f"(({dimension}) // {lanes})",
    )
    lane_coordinate = None if lanes == 1 else f"(({dimension}) % {lanes})"
    return emit_local_scalar_offset(
        abi, coordinates, lane_coordinate=lane_coordinate
    )


def _rotary_embedding_call(raw) -> dict[str, object]:
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    cosine = _buffer(raw, "outputs", "result_0")
    sine = _buffer(raw, "outputs", "result_1")
    cosine_abi = cosine["abi"]
    domain = _scalar_local_domain(cosine_abi, "rotary_offsets")
    lanes = int(cosine_abi.get("scalar_lane_count", 1))
    dimension = domain["logical_coordinates"][-1]
    if lanes != 1:
        dimension = f"(({dimension}) * {lanes} + ({domain['lane_coordinate']}))"
    attrs = raw.get("semantic_attrs", {})
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    frequencies = tuple(float(value) for value in attrs.get("inverse_frequencies", ()))
    # Paged positions are bounded by the typed cache capacity. NVIDIA's
    # accurate finite-angle reduction therefore needs no Payne-Hanek array.
    bounded_accurate = (bool(raw["parameters"].get("bounded_accurate_trig", False))
                        and attrs.get("math_mode") == "accurate" and bool(frequencies)
                        and len(cache_shape) == 6
                        and cache_shape[0] * cache_shape[3] * max(frequencies) < 105615.0)
    cache_parameters = tuple(p for p in raw.get("inputs", ())
                             if isinstance(p, Mapping) and p.get("formal") == "cache")
    cache_bindings = () if not cache_parameters else tuple(cache_parameters[0].get("buffers", ()))
    cache_table = _buffer(raw, "inputs", "cache", 0) if cache_bindings else None
    cache_offsets = ()
    if cache_table is not None:
        abi = cache_table["abi"]
        cache_lanes = int(abi.get("scalar_lane_count", 1))
        cache_dimension = dimension if cache_lanes == 1 else f"(({dimension}) // {cache_lanes})"
        cache_lane = None if cache_lanes == 1 else f"(({dimension}) % {cache_lanes})"
        position = f"(rotary_base_position + ({domain['logical_coordinates'][0]}))"
        cache_offsets = tuple(_owner_local_operand_offset(abi, (position, str(index), cache_dimension), cache_lane)
                              for index in range(2))
    return {
        "sequence_lengths": _pointer(state[2]),
        "bounded_accurate": bounded_accurate,
        "cache_table": None if cache_table is None else _pointer(cache_table),
        "cache_offsets": cache_offsets,
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "cosine_writer_active": _tensor_output_writer_active(cosine_abi),
        "sine_writer_active": _tensor_output_writer_active(sine["abi"]),
        "local_capacity": domain["capacity"],
        "active": domain["active"],
        "local_coordinates": domain["local_coordinates"],
        "logical_coordinates": domain["logical_coordinates"],
        "dimension_coordinate": dimension,
        "cosine_offset": emit_local_scalar_offset(
            cosine_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"],
        ),
        "sine_offset": _access_in_result_domain(
            sine["abi"], cosine_abi, domain, lane_coordinate=domain["lane_coordinate"],
        ),
        "token_coordinate": domain["logical_coordinates"][0],
        "head_dim": int(attrs["head_dim"]),
        "theta": repr(float(attrs["theta"])),
        "attention_scaling": repr(float(attrs["attention_scaling"])),
        "math_mode": attrs.get("math_mode", "fast"),
        "inverse_frequencies": tuple(repr(float(value)) for value in attrs.get("inverse_frequencies", ())),
        "tile": _bounded_vector_tile(
            raw["parameters"]["elements_per_program"],
            domain["capacity"],
            name="rotary_embedding.elements_per_program",
        ),
    }


def _rope_call(raw) -> dict[str, object]:
    source = _buffer(raw, "inputs", "input")
    cosine = _buffer(raw, "inputs", "cos")
    sine = _buffer(raw, "inputs", "sin")
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    # VectorizedRoPE stores one or more VectorType lanes after the physical
    # tensor rank.  Iterate scalar payload coordinates so the same local-shard
    # renderer handles both nn.rope and ftt.vectorized_rope.
    domain = _scalar_local_domain(result_abi, "rope_offsets")
    shape = _static_shape(result_abi, "logical_shape")
    if len(shape) < 3:
        raise CodegenError("RoPE TIR requires [sequence, head, dimension].")
    local_coordinates = domain["local_coordinates"]
    logical_coordinates = domain["logical_coordinates"]
    result_lane_count = int(result_abi.get("scalar_lane_count", 1))
    lane_coordinate = domain.get("lane_coordinate")
    dimension = (
        logical_coordinates[-1]
        if result_lane_count == 1
        else (
            f"(({logical_coordinates[-1]}) * {result_lane_count} "
            f"+ ({lane_coordinate}))"
        )
    )
    head_dim = shape[-1] * result_lane_count
    rotary_dim = raw.get("semantic_attrs", {}).get("rotary_dim")
    if rotary_dim is None:
        rotary_dim = head_dim
    partner_dimension = (
        f"tl.where(({dimension}) < {rotary_dim} // 2, "
        f"({dimension}) + {rotary_dim} // 2, "
        f"({dimension}) - {rotary_dim} // 2)"
    )

    def source_offset(scalar_dimension: str) -> str:
        abi = source["abi"]
        source_lane_count = int(abi.get("scalar_lane_count", 1))
        coordinates = list(logical_coordinates)
        source_lane = None
        if source_lane_count == 1:
            coordinates[-1] = scalar_dimension
        else:
            coordinates[-1] = f"(({scalar_dimension}) // {source_lane_count})"
            source_lane = f"(({scalar_dimension}) % {source_lane_count})"
        return _owner_local_operand_offset(abi, coordinates, source_lane)

    def table_offset(binding: Mapping[str, object]) -> str:
        abi = binding["abi"]
        table_shape = _static_shape(abi, "logical_shape")
        if len(table_shape) > len(shape):
            raise CodegenError("RoPE rotary table rank exceeds the result rank.")
        table_lane_count = int(abi.get("scalar_lane_count", 1))
        result_coordinates = (
            logical_coordinates
            if str(abi["coordinate_space"]) == "canonical_global"
            else local_coordinates
        )
        start = len(shape) - len(table_shape)
        coordinates = [
            "0" if extent == 1 else result_coordinates[start + axis]
            for axis, extent in enumerate(table_shape)
        ]
        table_lane = None
        if table_lane_count == 1:
            coordinates[-1] = dimension
        else:
            coordinates[-1] = f"(({dimension}) // {table_lane_count})"
            table_lane = f"(({dimension}) % {table_lane_count})"
        if str(abi["coordinate_space"]) == "canonical_global":
            return emit_global_scalar_offset(
                abi, coordinates, lane_coordinate=table_lane
            )
        return emit_local_scalar_offset(
            abi, coordinates, lane_coordinate=table_lane
        )

    return {
        "source": _pointer(source),
        "cosine": _pointer(cosine),
        "sine": _pointer(sine),
        "result": _pointer(result),
        "local_capacity": domain["capacity"],
        "active": domain["active"],
        "dimension": dimension,
        "head_dim": head_dim,
        "rotary_dim": rotary_dim,
        "source_offset": source_offset(dimension),
        "input_type": _triton_dtype(str(source["abi"]["scalar_dtype"])),
        "partner_offset": source_offset(partner_dimension),
        "cosine_offset": table_offset(cosine),
        "sine_offset": table_offset(sine),
        "result_offset": emit_local_scalar_offset(
            result_abi,
            local_coordinates,
            lane_coordinate=lane_coordinate,
        ),
        "tile": int(raw["parameters"]["elements_per_program"]),
    }


def _cache_update_call(raw) -> dict[str, object]:
    slots = _buffer(raw, "inputs", "slots")
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    layer_id = _buffer(raw, "inputs", "layer_id")
    advance = _buffer(raw, "inputs", "advance_sequence")
    slots_abi = slots["abi"]
    domain = _scalar_local_domain(slots_abi, "cache_offsets")
    shape = _static_shape(slots_abi, "logical_shape")
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    attrs = raw.get("semantic_attrs", {})
    layout = tuple(attrs["layout"])
    head_axis, dim_axis = layout.index("head"), layout.index("dim")
    lane_count = int(slots_abi.get("scalar_lane_count", 1))
    head_dim = shape[dim_axis] * lane_count
    cache_head_dim = cache_shape[-1] * int(state[0]["abi"].get("scalar_lane_count", 1))
    pair = raw["family"] == "update_paged_attention_kv_cache_pair"
    shared_kv = pair and attrs.get("shared_kv", False)
    local = raw["variant"] == "decode_local"
    if local and _static_shape(slots_abi, "local_capacity_shape") != shape:
        raise CodegenError("Local cache update requires complete slots in one CTA owner.")
    if shape[head_axis] != cache_shape[-2] or head_dim != cache_head_dim * (2 if pair and not shared_kv else 1):
        raise CodegenError("Cache update slots and paged storage have different scalar head geometry.")
    # Both pointers address scalars, even when the IR element is a vector.
    # Lanes belong to the semantic dim axis, which need not be the last axis.
    dimension = domain["logical_coordinates"][dim_axis]
    if lane_count != 1:
        dimension = f"(({dimension}) * {lane_count} + ({domain['lane_coordinate']}))"
    seq_axis = layout.index("seq")
    token_row = {}
    width = shape[head_axis] * cache_head_dim
    identity = tuple(f"local_coord_{axis}" for axis in range(len(shape)))
    if (raw.get("platform") == "ascend" and local and (not pair or shared_kv) and width <= 4096
            and tuple(slots_abi["logical_coordinate_expressions"]) == identity):
        coordinates = [""] * len(shape)
        coordinates[seq_axis] = "cache_token"
        coordinates[head_axis] = f"(cache_offsets // {cache_head_dim})"
        coordinates[dim_axis] = f"((cache_offsets % {cache_head_dim}) // {lane_count})"
        slots_offset = emit_local_scalar_offset(
            slots_abi, coordinates, lane_coordinate=f"(cache_offsets % {lane_count})" if lane_count > 1 else None,
        )
        strides = slots_abi["scalar_storage_strides"]
        if (slots_abi["coordinate_space"] != "parent_shard_local"
                and strides[head_axis] == cache_head_dim and strides[dim_axis] == lane_count):
            slots_offset = f"cache_token * {strides[seq_axis]} + cache_offsets"
        token_row = {"width": width, "slots_offset": slots_offset, "tile": _next_power_of_two(width)}
    cache_dtype = state[0]["abi"]["scalar_dtype"]
    round_cache = (raw.get("platform") == "ascend" and slots_abi["scalar_dtype"] == "float32"
                   and cache_dtype in ("bfloat16", "float16"))
    return {
        "slots": _pointer(slots),
        "kv_cache": _pointer(state[0]),
        "query_start_loc": _pointer(state[1]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "advance_sequence": _scalar_expression(advance),
        "shared_kv": shared_kv,
        "cache_index": 0 if shared_kv else f"(({dimension}) // {cache_head_dim})" if pair else (0 if attrs.get("cache_kind") == "key" else 1),
        "num_layers": cache_shape[1],
        "num_kv_heads": cache_shape[-2],
        "head_dim": cache_head_dim,
        "block_size": cache_shape[3],
        "local_capacity": domain["capacity"],
        "active": domain["active"],
        "writer_active": "True" if local else _chip_local_unique_writer_active(slots_abi),
        "metadata_writer_active": "True" if local else f"({_chip_local_owner_group(slots_abi, 1)[0]} == 0)",
        "num_tokens": shape[seq_axis],
        "token_row": token_row,
        "logical_token": domain["logical_coordinates"][seq_axis],
        "logical_head": domain["logical_coordinates"][head_axis],
        "logical_dimension": f"(({dimension}) % {cache_head_dim})" if pair else dimension,
        "slots_offset": emit_local_scalar_offset(
            slots_abi, domain["local_coordinates"], lane_coordinate=domain["lane_coordinate"]
        ),
        "tile": int(raw["parameters"]["elements_per_program"]),
        "round_cache_dtype": _triton_dtype(cache_dtype) if round_cache else None,
    }


def _gqa_decode_attn_call(raw):
    from flagmega.ir import DType, VectorType
    from flagmega.ir.ops.nn.attention.gqa_decode_attn import operands_for_rows, valid_geometry

    query_shape = _static_shape(_buffer(raw, "inputs", "query")["abi"], "logical_shape")
    state = _buffers(raw, "inputs", "state")
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    if len(query_shape) != 3 or len(cache_shape) != 6:
        raise CodegenError("SM120 GQA requires rank-three queries and a rank-six paged cache.")
    rows, query_heads, head_dim = query_shape
    pages, layers, kv_fields, block_size, kv_heads, groups = cache_shape
    rotary_dim = _static_shape(_buffer(raw, "inputs", "cosine")["abi"], "logical_shape")[-1]
    params = raw["parameters"]
    if (kv_fields != 2 or groups * 8 != head_dim or params["block_n"] < 1
            or block_size % params["block_n"]
            or not valid_geometry(rows, query_heads, kv_heads, head_dim, rotary_dim, block_size)):
        raise CodegenError("Invalid SM120 GQA head, rotary or KV page geometry.")
    if rows > 1:
        heads = params["heads_per_cta"]
        row_tile = params["rows_per_cta"]
        if (heads < 1 or (query_heads // kv_heads) % heads or not 1 <= heads * row_tile <= 6
                or params["block_n"] != params["num_warps"] * params["kv_unroll"]):
            raise CodegenError("Invalid SM120 GQA multirow tile.")
    operands = operands_for_rows(rows, num_q_heads=query_heads, num_kv_heads=kv_heads,
                                 head_dim=head_dim, rotary_dim=rotary_dim)
    from flagmega.ir.ops.nn.attention.gqa_decode_attn import GqaDecodeAttention

    try:
        attrs = GqaDecodeAttention.normalize_attrs(raw["semantic_attrs"])
    except IRSchemaError as error:
        raise CodegenError("Invalid SM120 GQA arithmetic parameters.") from error
    state_views = {
        "cache": (VectorType(DType.BFLOAT16, (8,)), cache_shape),
        "query_start_loc": (DType.INT32, (2,)),
        "seq_lens": (DType.INT32, (1,)),
        "slot_mapping": (DType.INT64, (1,)),
        "block_table": (DType.INT32, (1, pages)),
    }
    views = {name: (_buffer(raw, "inputs", name), spec) for name, spec in operands.items()}
    views.update({name: (binding, spec)
                  for (name, spec), binding in zip(state_views.items(), state, strict=True)})
    views["result"] = (_buffer(raw, "outputs", "result_0"), operands["query"])
    pointers = _checked_native_views(raw, views, writable=("result", *state_views.keys() - {"block_table"}),
                                     label="SM120 GQA", alignment=1)
    return {**pointers, "num_pages": pages, "num_layers": layers, "rows": rows,
            "num_q_heads": query_heads, "num_kv_heads": kv_heads, "head_dim": head_dim,
            "rotary_dim": rotary_dim, "block_size": block_size,
            "scale": attrs.get("scale") or head_dim ** -0.5, "epsilon": attrs.get("epsilon", 1e-6),
            "layer_id": _scalar_expression(_buffer(raw, "inputs", "layer_id")),
            "advance": _scalar_expression(_buffer(raw, "inputs", "advance_sequence"))}


def _ordinary_paged_attention_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "q")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    result = _buffer(raw, "outputs", "result")
    layout = raw["semantic_attrs"]["layout"]
    q_abi, result_abi, cache_abi = query["abi"], result["abi"], state[0]["abi"]
    q_shape = _static_shape(q_abi, "logical_shape")
    cache_shape = _static_shape(cache_abi, "logical_shape")
    head_axis, dim_axis = layout.index("head"), layout.index("dim")
    heads = q_shape[head_axis]
    lanes = q_abi.get("scalar_lane_count", 1)
    dim = q_shape[dim_axis] * lanes
    kv_heads = cache_shape[-2]
    if (q_shape[layout.index("seq")] != 1 or heads % kv_heads or dim != cache_shape[-1] * cache_abi.get("scalar_lane_count", 1)
            or q_abi["scalar_dtype"] not in ("float16", "bfloat16")
            or result_abi["scalar_dtype"] != q_abi["scalar_dtype"]
            or _static_shape(result_abi, "logical_shape") != q_shape
            or any(_static_shape(abi, "local_capacity_shape") != q_shape for abi in (q_abi, result_abi))
            or raw["semantic_attrs"].get("probability_rounding") != "none"):
        raise CodegenError("Ordinary split-KV requires complete single-token low-precision heads and FP32 probabilities.")

    def offset(abi):
        lanes = abi.get("scalar_lane_count", 1)
        coords = {"seq": "0", "head": "_fm_head", "dim": f"(_fm_d // {lanes})"}
        return emit_local_scalar_offset(
            abi, tuple(coords[axis] for axis in layout), lane_coordinate=f"(_fm_d % {lanes})" if lanes != 1 else None,
        )

    scratch = {name: _buffer(raw, "workspaces", name) for name in ("partial_max", "partial_sum", "partial_acc")}
    splits = _static_shape(scratch["partial_max"]["abi"], "logical_shape")[1]
    for name, binding in scratch.items():
        expected = (heads, splits, dim) if name == "partial_acc" else (heads, splits)
        if (_static_shape(binding["abi"], "logical_shape") != expected or binding["abi"]["scalar_dtype"] != "float32"
                or binding["abi"]["memory_sharing_scope"] != "chip"):
            raise CodegenError("Ordinary split-KV requires matching CHIP FP32 partial workspaces.")
    params = raw["parameters"]
    chunks = (dim + params["d_chunk"] - 1) // params["d_chunk"]
    warps = params["num_warps"]
    return {
        "query": _pointer(query), "result": _pointer(result),
        "query_offset": offset(q_abi), "result_offset": offset(result_abi),
        "output_type": _triton_dtype(q_abi["scalar_dtype"]),
        "kv_cache": _pointer(state[0]), "slot_mapping": _pointer(state[3]), "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(_buffer(raw, "inputs", "layer_id")),
        "num_blocks": cache_shape[0], "num_layers": cache_shape[1], "block_size": cache_shape[3],
        "kv_heads": kv_heads, "heads_per_kv": heads // kv_heads,
        "head_dim": dim, "padded_dim": 1 << (dim - 1).bit_length(),
        "splits": splits, "padded_splits": 1 << (splits - 1).bit_length(),
        "d_chunk": params["d_chunk"], "d_chunks": chunks, "token_tile": params["token_tile"],
        "scale": repr(float(raw["semantic_attrs"]["scale"])),
        **{name: _pointer(binding) for name, binding in scratch.items()},
        "phased_whole_head": True,
        "phase_launches": (("partials", heads * splits, warps), ("core", heads * chunks, warps)),
    }


def _paged_attention_partial_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "q")
    state = tuple(
        _buffer(raw, "inputs", "state", index) for index in range(5)
    )
    layer_id = _buffer(raw, "inputs", "layer_id")
    partial_max = _buffer(raw, "outputs", "result_0")
    partial_sum = _buffer(raw, "outputs", "result_1")
    partial_accumulator = _buffer(raw, "outputs", "result_2")
    max_abi = partial_max["abi"]
    max_domain = _local_domain(max_abi, "attention_state_offsets")
    query_abi = query["abi"]
    cache_abi = state[0]["abi"]
    query_shape = _static_shape(query_abi, "logical_shape")
    cache_shape = _static_shape(cache_abi, "logical_shape")
    attrs = raw.get("semantic_attrs", {})
    layout = tuple(str(value) for value in attrs["layout"])
    head_axis = layout.index("head")
    dim_axis = layout.index("dim")
    query_head_dim = query_shape[dim_axis] * int(
        query_abi.get("scalar_lane_count", 1)
    )
    cache_head_dim = cache_shape[-1] * int(
        cache_abi.get("scalar_lane_count", 1)
    )
    if query_head_dim != cache_head_dim:
        raise CodegenError(
            "Paged-attention query and KV-cache scalar head dimensions differ: "
            f"{query_head_dim} != {cache_head_dim}."
        )
    split_axis = int(attrs["split_hierarchy_axis"])
    partial_axis = _single_partial_hierarchy_axis(max_abi)
    if split_axis != partial_axis:
        raise CodegenError(
            "Paged-attention partial-state ABI disagrees with its split axis."
        )
    state_coordinates = list(max_domain["local_coordinates"])
    state_coordinates[layout.index("dim")] = "0"

    def head_pointer(binding: Mapping[str, object]) -> str:
        offset = emit_local_scalar_offset(
            binding["abi"], state_coordinates
        )
        return f"({_pointer(binding)} + ({offset}))"

    result = {
        # The local loop selects one head.  Pass pointers already rebased to
        # that head so the microkernel only iterates its scalar dimension.
        # This is required both for compact head shards and for partial-state
        # components containing more than one local head.
        "query": head_pointer(query),
        "query_token": max_domain["logical_coordinates"][layout.index("seq")],
        "query_dim_stride": int(query_abi["scalar_storage_strides"][dim_axis]),
        "query_lanes": int(query_abi.get("scalar_lane_count", 1)),
        "accumulator_dim_stride": int(partial_accumulator["abi"]["scalar_storage_strides"][dim_axis]),
        "kv_cache": _pointer(state[0]),
        "slot_mapping": _pointer(state[3]),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "partial_max": head_pointer(partial_max),
        "partial_sum": head_pointer(partial_sum),
        "partial_accumulator": head_pointer(partial_accumulator),
        # Physical block count: the kernel clamps block_table entries against
        # it, because the host driver refreshes only the leading columns per
        # step and a stale tail entry would otherwise address outside the
        # cache. The template referenced this field but the encoder never
        # provided it, so this kernel failed to render at all.
        "num_blocks": cache_shape[0],
        "num_layers": cache_shape[1],
        "num_query_heads": query_shape[head_axis],
        "num_kv_heads": cache_shape[-2],
        "head_dim": query_head_dim,
        "block_size": cache_shape[3],
        "scale": repr(float(attrs["scale"])),
        "token_tile": int(raw["parameters"].get("token_tile", 0)),
        "probability_rounding": attrs.get("probability_rounding", "normalized"),
        "softmax_block_size": attrs.get("softmax_block_size", 64),
        "softmax_traversal": attrs.get("softmax_traversal", "forward"),
        "context_shards": int(attrs["split_count"]),
        "local_capacity": max_domain["capacity"],
        "active": max_domain["active"],
        "context_shard": _mesh_coordinate(split_axis, _mesh_rank(max_abi)),
        "head": max_domain["logical_coordinates"][head_axis],
    }
    variant = str(raw.get("variant", ""))
    # Local-shard ABI covers every fixed-token-tile decode variant; the tile
    # value itself comes from the selected implementation parameters and only
    # has to be a valid Triton tile extent.
    if variant.startswith("decode_t") and variant[len("decode_t"):].isdecimal():
        return result
    if variant != "mma_tma_smem_pipeline":
        raise CodegenError(
            f"PagedAttentionPartial variant {variant!r} has no local-shard ABI."
        )

    parameters = raw.get("parameters", {})
    pipeline = raw.get("transfer_pipeline")
    workspaces = raw.get("shared_workspaces")
    if (
        not isinstance(parameters, Mapping)
        or not isinstance(pipeline, Mapping)
        or not isinstance(workspaces, (tuple, list))
        or len(workspaces) != 2
    ):
        raise CodegenError(
            "Paged-attention MMA requires a typed two-channel transfer pipeline."
        )
    block_m = int(parameters["block_m"])
    block_n = int(parameters["block_n"])
    block_k = int(parameters["block_k"])
    num_stages = int(parameters["num_stages"])
    consumer_warps = int(parameters["consumer_warps"])
    worker_width = int(parameters["worker_width"])
    query_lanes = tuple(int(value) for value in query_abi["scalar_lane_shape"])
    cache_lanes = tuple(int(value) for value in cache_abi["scalar_lane_shape"])
    local_query_shape = _static_shape(query_abi, "local_capacity_shape")
    local_query_heads = local_query_shape[head_axis]
    cache_strides = tuple(
        int(value) for value in cache_abi["scalar_storage_strides"]
    )
    if (
        block_m != 1
        or block_k != query_head_dim
        or block_n <= 0
        or cache_shape[3] % block_n
        or num_stages <= 0
        or consumer_warps != 8
        or worker_width != 32
        or query_lanes != (8,)
        or cache_lanes != (8,)
        or str(query_abi["scalar_dtype"]) != "bfloat16"
        or str(cache_abi["scalar_dtype"]) != "bfloat16"
        or local_query_shape[layout.index("seq")] != 1
        or local_query_heads < 1
        or len(cache_strides) != 6
    ):
        raise CodegenError(
            "Paged-attention MMA requires at least one owner-local BF16x8 "
            "decode head, a complete K dimension, eight consumer warps, and a "
            "page-aligned attention tile."
        )
    descriptor_shape = (
        cache_shape[0],
        cache_shape[1],
        cache_shape[3],
        cache_shape[4],
        cache_head_dim,
    )
    descriptor_strides = (
        cache_strides[0],
        cache_strides[1],
        cache_strides[3],
        cache_strides[4],
        1,
    )
    descriptor_block_shape = (1, 1, block_n, 1, cache_head_dim)
    expected_shared_shape = (
        num_stages,
        *descriptor_block_shape,
    )
    if tuple(tuple(value["shape"]) for value in workspaces) != (
        expected_shared_shape,
        expected_shared_shape,
    ):
        raise CodegenError(
            "Paged-attention MMA Shared K/V stages disagree with selected tiles."
        )
    cache_offset_bytes = (
        int(cache_abi["pool_byte_offset"])
        if str(cache_abi.get("storage")) in {"rdata", "workspace"}
        else 0
    )
    value_offset_bytes = (
        cache_offset_bytes
        + cache_strides[2] * int(cache_abi["scalar_itemsize"])
    )
    descriptor_source = str(state[0]["runtime_argument"])
    result.update({
        "host_tensor_descriptor_requests": (
            {
                "parameter": "key_descriptor",
                "source": descriptor_source,
                "kind": "single",
                "offset_bytes": cache_offset_bytes,
                "dtype": str(cache_abi["scalar_dtype"]),
                "shape": descriptor_shape,
                "strides": descriptor_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in descriptor_shape),
                "padding": "zero",
            },
            {
                "parameter": "value_descriptor",
                "source": descriptor_source,
                "kind": "single",
                "offset_bytes": value_offset_bytes,
                "dtype": str(cache_abi["scalar_dtype"]),
                "shape": descriptor_shape,
                "strides": descriptor_strides,
                "block_shape": descriptor_block_shape,
                "source_shape_axes": tuple(() for _ in descriptor_shape),
                "padding": "zero",
            },
        ),
        "key_descriptor": "key_descriptor",
        "value_descriptor": "value_descriptor",
        "descriptor_block_shape": descriptor_block_shape,
        "pipeline_contract": dict(pipeline),
        "shared_workspaces": tuple(workspaces),
        "pipeline_channel_field_names": {
            "key": ("key",),
            "value": ("value",),
        },
        "block_m": block_m,
        "block_n": block_n,
        "block_k": block_k,
        "num_stages": num_stages,
        "q_head_group_size": query_shape[head_axis] // cache_shape[-2],
        "local_query_heads": local_query_heads,
        "query_head_stride": int(query_abi["scalar_storage_strides"][head_axis]),
        "consumer_warps": consumer_warps,
        "worker_width": worker_width,
        "producer_warps": int(parameters["producer_warps"]),
        "producer_registers": int(parameters["producer_registers"]),
    })
    if result["q_head_group_size"] <= 0 or query_shape[head_axis] % cache_shape[-2]:
        raise CodegenError(
            "Paged-attention MMA requires a whole number of query heads per "
            "KV head."
        )
    _verify_paged_attention_mma_head_rows(
        int(result["q_head_group_size"]),
        local_query_heads,
        head_axis,
        query_head_dim,
        {
            "partial_max": max_abi,
            "partial_sum": partial_sum["abi"],
            "partial_accumulator": partial_accumulator["abi"],
        },
    )
    return result


def _verify_paged_attention_mma_head_rows(
    q_head_group_size: int,
    local_query_heads: int,
    head_axis: int,
    query_head_dim: int,
    partial_state: Mapping[str, Mapping[str, object]],
) -> None:
    """Prove the MMA tile's owned head rows stay inside the owner's own span.

    The tile always carries ``q_head_group_size`` rows because ``m16n8k16``
    computes them whether or not they are owned; ``local_query_heads`` of them
    belong to this participant.  Publishing rows ``1..`` therefore depends on
    three facts that the tile shape does not imply, so each is checked against
    the bufferized partial-state ABI rather than assumed by the template:

    1. the owned rows are a whole sub-block of one GQA group, so a single KV
       stream feeds them and ``head // q_head_group_size`` is their one KV head;
    2. the partial-state head strides are exactly the ones the template
       publishes with -- ``1`` scalar for the statistics and ``head_dim`` for
       the accumulator -- so a row step lands on the next row of this owner's
       span and never in the next owner's;
    3. the owner's head-axis capacity is wholly active, because this template
       carries no per-row active predicate, only the owned-row mask.
    """

    if (
        local_query_heads > q_head_group_size
        or q_head_group_size % local_query_heads
    ):
        raise CodegenError(
            "Paged-attention MMA requires the owner-local query heads to be a "
            "whole sub-block of one KV group: "
            f"{local_query_heads} of {q_head_group_size}."
        )
    expected_head_strides = {
        "partial_max": 1,
        "partial_sum": 1,
        "partial_accumulator": query_head_dim,
    }
    for name, abi in partial_state.items():
        strides = tuple(int(value) for value in abi["scalar_storage_strides"])
        expected = expected_head_strides[name]
        if strides[head_axis] != expected:
            raise CodegenError(
                f"Paged-attention MMA publishes {name} head rows with stride "
                f"{expected}, but its owner-local ABI stride is "
                f"{strides[head_axis]}."
            )
        capacity = _static_shape(abi, "local_capacity_shape")[head_axis]
        if capacity < local_query_heads:
            raise CodegenError(
                f"Paged-attention MMA owns {local_query_heads} query heads but "
                f"{name} has room for {capacity}."
            )
        active = str(tuple(abi["active_shape_expressions"])[head_axis])
        if active != str(capacity):
            raise CodegenError(
                f"Paged-attention MMA has no per-row active predicate, so "
                f"{name} must be wholly active on its head axis; capacity "
                f"{capacity} against active extent {active!r}."
            )


def _paged_attention_combine_call(raw) -> dict[str, object]:
    partial_max = _buffer(raw, "inputs", "max_state")
    partial_sum = _buffer(raw, "inputs", "sum_state")
    partial_accumulator = _buffer(raw, "inputs", "acc_state")
    result = _buffer(raw, "outputs", "result")
    max_abi = partial_max["abi"]
    result_abi = result["abi"]
    attrs = raw.get("semantic_attrs", {})
    layout = tuple(str(value) for value in attrs["layout"])
    head_axis = layout.index("head")
    dim_axis = layout.index("dim")
    domain = _attention_scalar_domain(
        result_abi, layout, "attention_output_offsets"
    )
    shape = _static_shape(result_abi, "logical_shape")
    lane_count = int(result_abi.get("scalar_lane_count", 1))
    split_axis = int(attrs["split_hierarchy_axis"])
    partial_axis = _single_partial_hierarchy_axis(max_abi)
    if split_axis != partial_axis:
        raise CodegenError(
            "Paged-attention combine ABI disagrees with its split axis."
        )
    def state_access(abi, statistics):
        # The state may shard heads differently from the result, so derive its
        # owner and local index from the element's logical coordinates.
        hierarchy = tuple(int(v) for v in abi["distributed_type"]["placement"]["hierarchy"])
        owners = list(_mesh_coordinates(len(hierarchy)))
        owners[partial_axis] = "attention_part"
        local = []
        for kind, extent, policy in zip(
            layout, _static_shape(abi, "logical_shape"),
            abi["distributed_type"]["axis_policies"], strict=True,
        ):
            coordinate = "0" if statistics and kind == "dim" else str(domain["global_by_kind"][kind])
            coordinate, axis_owners = _invert_split_axis(coordinate, str(extent), policy, hierarchy)
            local.append(coordinate)
            for axis, value in axis_owners:
                if axis != partial_axis:
                    owners[axis] = value
        return tuple(local), _linear_owner_expression(owners, hierarchy)

    # Each state resolves its own owner: max/sum have a unit dim extent, while a
    # dim-sharded accumulator element can live on a different owner.
    max_coordinates, owner = state_access(max_abi, True)
    sum_coordinates, sum_owner = state_access(partial_sum["abi"], True)
    accumulator_coordinates, accumulator_owner = state_access(partial_accumulator["abi"], False)
    return {
        "partial_max": emit_storage_pointer(
            max_abi, str(partial_max["runtime_argument"])
        ),
        "partial_sum": emit_storage_pointer(
            partial_sum["abi"], str(partial_sum["runtime_argument"])
        ),
        "partial_accumulator": emit_storage_pointer(
            partial_accumulator["abi"],
            str(partial_accumulator["runtime_argument"]),
        ),
        "partial_owner": owner,
        "partial_sum_owner": sum_owner,
        "partial_accumulator_owner": accumulator_owner,
        "partial_max_owner_stride": int(
            max_abi["component_stride_scalar_elements"]
        ),
        "partial_sum_owner_stride": int(
            partial_sum["abi"]["component_stride_scalar_elements"]
        ),
        "partial_accumulator_owner_stride": int(
            partial_accumulator["abi"]["component_stride_scalar_elements"]
        ),
        "partial_max_offset": emit_local_scalar_offset(
            max_abi, max_coordinates
        ),
        "partial_sum_offset": emit_local_scalar_offset(
            partial_sum["abi"], sum_coordinates
        ),
        "partial_accumulator_offset": emit_local_scalar_offset(
            partial_accumulator["abi"], accumulator_coordinates
        ),
        "result": _pointer(result),
        "output_dtype": _triton_dtype(str(result_abi["scalar_dtype"])),
        "num_query_heads": shape[head_axis],
        "head_dim": shape[dim_axis] * lane_count,
        "context_shards": int(attrs["split_count"]),
        "local_capacity": domain["capacity"],
        "active": domain["active"],
        "writer_active": _canonical_writer_active(result_abi),
        "head": domain["global_by_kind"]["head"],
        "dimension": domain["global_by_kind"]["dim"],
        "result_offset": domain["offset"],
        "tile": int(raw["parameters"]["elements_per_program"]),
    }


def _paged_attention_gated_combine_call(raw) -> dict[str, object]:
    result = _paged_attention_combine_call(raw)
    gate = _buffer(raw, "inputs", "gate")
    output = _buffer(raw, "outputs", "result")
    layout = tuple(raw["semantic_attrs"]["layout"])
    domain = _attention_scalar_domain(output["abi"], layout, "attention_output_offsets")
    gate_offset, _ = _attention_result_access(gate["abi"], layout, domain)
    return {**result, "gate": _pointer(gate), "gate_offset": gate_offset,
            "output_dtype": _triton_dtype(str(output["abi"]["scalar_dtype"]))}


def _dsa_indexer_call(raw) -> dict[str, object]:
    q = _buffer(raw, "inputs", "q")
    key = _buffer(raw, "inputs", "key")
    gate = _buffer(raw, "inputs", "gate")
    weights = _buffer(raw, "inputs", "weights")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(2))
    layer_id = _buffer(raw, "inputs", "layer_id")
    advance = _buffer(raw, "inputs", "advance_sequence")
    norm_weight = _buffer(raw, "inputs", "k_norm_weight")
    norm_bias = _buffer(raw, "inputs", "k_norm_bias")
    compress_ape = _buffer(raw, "inputs", "compress_ape")
    result = _buffer(raw, "outputs", "result")
    attrs = raw.get("semantic_attrs", {})
    q_shape = _static_shape(q["abi"], "logical_shape")
    key_shape = _static_shape(key["abi"], "logical_shape")
    state_shape = _static_shape(state[0]["abi"], "logical_shape")
    state_layer_ids = tuple(attrs.get("state_layer_ids", ()))
    if not state_layer_ids or len(state_layer_ids) != state_shape[0]:
        raise CodegenError(
            "DSA indexer codegen requires explicit state_layer_ids matching its cache; "
            "regenerate the imported IR with the state contract."
        )
    pool = int(attrs["index_kpool"])
    topk = int(attrs["index_topk"])
    output_width = topk + (pool - 1 if attrs.get("always_select_tail", False) else 0)
    output_tile = 1
    while output_tile < output_width:
        output_tile *= 2
    return {
        "q": _pointer(q),
        "key": _pointer(key),
        "gate": _pointer(gate),
        "weights": _pointer(weights),
        "state": _pointer(state[0]),
        "sequence_lengths": _pointer(state[1]),
        "layer_id": _scalar_expression(layer_id),
        "state_layer_ids": state_layer_ids,
        "advance_sequence": _scalar_expression(advance),
        "k_norm_weight": _pointer(norm_weight),
        "k_norm_bias": _pointer(norm_bias),
        "compress_ape": _pointer(compress_ape),
        "result": _pointer(result),
        "q_width": q_shape[-1],
        "index_dim": key_shape[-1],
        "index_heads": int(attrs["index_n_heads"]),
        "index_topk": topk,
        "pool": pool,
        "output_width": output_width,
        "output_tile": output_tile,
        "state_layers": state_shape[0],
        "state_capacity": state_shape[1],
        "state_tile": 1 << (state_shape[1] - 1).bit_length(),
        "pool_tile": 1 << (max(1, (state_shape[1] + pool - 1) // pool) - 1).bit_length(),
        "state_width": state_shape[2],
        "q_stride": int(q["abi"]["scalar_storage_strides"][-1]),
        "key_stride": int(key["abi"]["scalar_storage_strides"][-1]),
        "gate_stride": int(gate["abi"]["scalar_storage_strides"][-1]),
        "weights_stride": int(weights["abi"]["scalar_storage_strides"][-1]),
        "state_layer_stride": int(state[0]["abi"]["scalar_storage_strides"][0]),
        "state_token_stride": int(state[0]["abi"]["scalar_storage_strides"][1]),
        "state_value_stride": int(state[0]["abi"]["scalar_storage_strides"][2]),
        "ape_row_stride": int(compress_ape["abi"]["scalar_storage_strides"][0]),
        "ape_dim_stride": int(compress_ape["abi"]["scalar_storage_strides"][1]),
        "norm_stride": int(norm_weight["abi"]["scalar_storage_strides"][-1]),
        "writer_active": _chip_local_unique_writer_active(q["abi"]),
        "value_type": _triton_dtype(str(key["abi"]["scalar_dtype"])),
        "epsilon": repr(float(attrs["epsilon"])),
        "scale": repr(float(key_shape[-1] ** -0.5)),
    }


def _qsa_indexer_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "query")
    state = tuple(_buffer(raw, "inputs", "state", i) for i in range(5))
    norm = _buffer(raw, "inputs", "key_norm")
    layer = _buffer(raw, "inputs", "layer_id")
    result = _buffer(raw, "outputs", "result")
    attrs = raw["semantic_attrs"]
    tokens, heads, dim = _static_shape(query["abi"], "logical_shape")
    strides = tuple(int(x) for x in state[0]["abi"]["scalar_storage_strides"])
    pages, _, _, page_size, _, _ = _static_shape(state[0]["abi"], "logical_shape")
    for value in (query, norm, result):
        abi = value["abi"]
        if _static_shape(abi, "logical_shape") != _static_shape(abi, "local_capacity_shape"):
            raise CodegenError("QSA index selection requires complete owner-local tensors.")
    if tokens != 1:
        raise CodegenError("QSA index selection requires one query token.")
    ratio = int(attrs["compress_ratio"])
    budget = int(attrs["token_budget"])
    width = budget + ratio - 1
    score_tile = int(raw["parameters"]["groups_per_tile"])
    ascend = raw.get("platform") == "ascend"
    rotary_half = int(attrs["rotary_dim"]) // 2
    theta = float(attrs["theta"])
    log2_theta = log2(theta)
    frequencies = []
    if ascend and raw["variant"] == "decode_phased":
        # Apply the same FP32 rounding as the semantic op before multiplying
        # by position. Computing exp2 in the kernel can shift rank near a tie.
        for lane in range(rotary_half):
            exponent = -lane / rotary_half
            value = c_float(theta ** exponent).value if log2_theta * exponent < 128 else float("inf")
            frequencies.append(repr(value) if isfinite(value) else 'float("inf")')
    if ascend:
        # Both the key pool and the head score contraction use FP32 scratch.
        group_bytes = _next_power_of_two(max(ratio, heads)) * _next_power_of_two(dim) * 8
        ub_groups = max(1, (128 << 10) // group_bytes)
        score_tile = min(score_tile, 1 << (ub_groups.bit_length() - 1))
    groups = pages * page_size // ratio
    can_rank = groups * ratio > budget
    rank_keys = None
    if can_rank:
        rank = _buffer(raw, "workspaces", "rank_keys")
        if raw.get("platform") == "ascend":
            key_type = "int32" if raw["variant"] == "decode_phased" else "float32"
            rank = {**rank, "abi": {**rank["abi"], "scalar_dtype": key_type,
                                    "scalar_itemsize": 4, "address_cast": False}}
        rank_keys = _pointer(rank)
    score_tasks = int(raw["parameters"].get("score_tasks", 1))
    index_order = attrs.get("selection_order", "score") == "index"
    phased = raw["variant"] == "decode_phased"
    rank_tile = min(8192, _next_power_of_two(max(1, groups)))
    merge_group_tile = 32
    parallel_rank_tile = min(rank_tile, 1024)
    parallel_merge = (
        ascend and phased and index_order and can_rank
        and merge_group_tile <= parallel_rank_tile <= score_tasks * merge_group_tile
        and budget // ratio < parallel_rank_tile
        and ratio == _next_power_of_two(ratio) and ratio <= 8
    )
    warps = int(raw["parameters"].get("compute_num_warps", 4))
    return {
        "phased_qsa": phased and not parallel_merge,
        "parallel_merge": parallel_merge,
        **({
            "phased_whole_head": True,
            "phase_launches": (("score", score_tasks, warps), ("core", parallel_rank_tile // merge_group_tile, warps)),
            "parallel_rank_tile": parallel_rank_tile,
            "rank_count_bits": (parallel_rank_tile - 1).bit_length(),
            "merge_group_tile": merge_group_tile,
        } if parallel_merge else {}),
        "score_tasks": score_tasks,
        "query": _pointer(query), "cache": _pointer(state[0]), "position": _pointer(state[3]),
        "table": _pointer(state[4]), "layer": _scalar_expression(layer), "norm": _pointer(norm),
        "result": _pointer(result), "writer_active": _tensor_output_writer_active(result["abi"]),
        "page_size": page_size, "cache_strides": strides, "heads": heads, "dim": dim,
        "ratio": ratio, "budget": budget, "width": width, "can_rank": can_rank,
        "rank_keys": rank_keys,
        "qsa_index_order": index_order,
        "ascend_ordered_qsa": ascend and not index_order,
        "rank_tile": rank_tile,
        "score_tile": score_tile,
        "score_page_tile": (page_size % (score_tile * ratio) == 0
                            and ratio == _next_power_of_two(ratio)
                            and strides[-1] == int(state[0]["abi"].get("scalar_lane_count", 1))),
        "winner_tile": _next_power_of_two(budget // ratio),
        "group_tile": _next_power_of_two(max(1, groups)), "output_tile": _next_power_of_two(width),
        "slice_rotary": rotary_half == _next_power_of_two(rotary_half),
        "ratio_tile": _next_power_of_two(ratio), "head_tile": _next_power_of_two(heads),
        "dim_tile": _next_power_of_two(dim), "rotary_half": rotary_half,
        "theta": repr(theta), "log2_theta": repr(log2_theta), "frequencies": tuple(frequencies),
        "epsilon": repr(float(attrs["epsilon"])),
        "scale": repr(dim**-0.5),
    }


def _head_window_pointer(binding, window):
    pointer = _pointer(binding)
    strides = _contiguous_vector_strides(binding)
    if window is None:
        return pointer, strides
    start, _ = window
    if len(strides) == 4 and strides[-2] != strides[-1] * (
            _static_shape(binding["abi"], "logical_shape")[-1] * int(binding["abi"].get("scalar_lane_count", 1))):
        raise CodegenError("An interleaved head window requires contiguous inner projection axes.")
    return f"({pointer} + {start * strides[-1]})", (*strides[:2], strides[-1])


def _rms_norm_rope_call(raw) -> dict[str, object]:
    value, weight, cos, sin = (_buffer(raw, "inputs", name) for name in ("value", "weight", "cos", "sin"))
    bias = next((item["buffers"][0] for item in raw["inputs"] if item["formal"] == "bias"), None)
    result = _buffer(raw, "outputs", "result")
    attrs = raw["semantic_attrs"]

    shape = _static_shape(result["abi"], "logical_shape")
    dim = shape[-1] * int(result["abi"].get("scalar_lane_count", 1))
    value_pointer, value_strides = _head_window_pointer(value, attrs.get("value_window"))
    tasks = min(shape[-2], int(raw["parameters"].get("vector_cores", shape[-2])))
    rope_type = _triton_dtype(attrs.get("norm_dtype") or attrs.get("rope_input_dtype") or result["abi"]["scalar_dtype"])
    cos_shape = _static_shape(cos["abi"], "logical_shape")
    sin_shape = _static_shape(sin["abi"], "logical_shape")
    return {
        "value": value_pointer, "weight": _pointer(weight), "cos": _pointer(cos), "sin": _pointer(sin),
        "bias": _pointer(bias) if bias else None, "result": _pointer(result),
        "whole_head_cta": True, "num_heads": shape[-2], "head_dim": dim, "padded_head_dim": 1 << (dim - 1).bit_length(),
        "task_partition": {"tasks_per_owner": tasks, "owner_extent": shape[-2] * dim,
                           "task_extent": dim, "disjoint_writes": True},
        "rotary_dim": attrs.get("rotary_dim") or dim, "tasks": tasks,
        "rope_type": rope_type, "result_type": _triton_dtype(result["abi"]["scalar_dtype"]),
        "slice_rotary": (attrs.get("rotary_dim") or dim) // 2 == _next_power_of_two((attrs.get("rotary_dim") or dim) // 2),
        "value_strides": value_strides, "weight_stride": _contiguous_vector_strides(weight)[-1],
        "cos_head_stride": _contiguous_vector_strides(cos)[-2] if cos_shape[-2] > 1 else 0,
        "sin_head_stride": _contiguous_vector_strides(sin)[-2] if sin_shape[-2] > 1 else 0,
        "cos_dim_stride": _contiguous_vector_strides(cos)[-1], "sin_dim_stride": _contiguous_vector_strides(sin)[-1],
        "result_strides": _contiguous_vector_strides(result),
        "bias_stride": _contiguous_vector_strides(bias)[-1] if bias else 0,
        "epsilon": repr(attrs["epsilon"]), "weight_bias": repr(attrs.get("weight_bias", 0.0)),
        "input_round_dtype": _triton_dtype(attrs["input_round_dtype"]) if "input_round_dtype" in attrs else None,
        "round_before_scale": attrs.get("round_before_scale", False),
        "compute_profile": attrs.get("compute_profile", "default"),
    }


def _dsa_paged_attention_call(raw) -> dict[str, object]:
    query = _buffer(raw, "inputs", "q")
    topk = _buffer(raw, "inputs", "topk")
    state = tuple(_buffer(raw, "inputs", "state", index) for index in range(5))
    layer_id = _buffer(raw, "inputs", "layer_id")
    result = _buffer(raw, "outputs", "result")
    attrs = raw.get("semantic_attrs", {})
    query_shape = _static_shape(query["abi"], "logical_shape")
    cache_shape = _static_shape(state[0]["abi"], "logical_shape")
    query_lanes = int(query["abi"].get("scalar_lane_count", 1))
    cache_lanes = int(state[0]["abi"].get("scalar_lane_count", 1))
    query_dim = query_shape[-1] * query_lanes
    cache_dim = cache_shape[-1] * cache_lanes
    if query_dim != cache_dim:
        raise CodegenError("DSA paged attention query/cache scalar dimensions disagree.")
    from flagmega.ir.ops.nn.attention.dsa_paged_attention import _validate_head_distribution
    from flagmega.ir.distributed_type import SBPSplit
    query_type, result_type = _tensor_type(query["abi"]), _tensor_type(result["abi"])
    try:
        _validate_head_distribution(query_type, _tensor_type(topk["abi"]), attrs)
    except IRSchemaError as error:
        raise CodegenError(str(error)) from error
    head_sharded = isinstance(query_type, DistributedType) and isinstance(query_type.axis_policies[tuple(attrs['layout']).index('head')], SBPSplit)
    if head_sharded:
        if tuple(attrs['layout']) != ('seq', 'head', 'dim'):
            raise CodegenError("DSA head-sharded decode requires the implemented seq/head/dim layout.")
        if (not isinstance(result_type, DistributedType) or result_type.placement != query_type.placement
                or result_type.axis_policies != query_type.axis_policies
                or result_type.partial is not None or result_type.exclusive is not None):
            raise CodegenError("DSA result must preserve complete query head ownership.")
    owned = {}
    if head_sharded:
        def packed_offset(binding, head, feature):
            lanes = int(binding['abi'].get('scalar_lane_count', 1))
            return emit_local_scalar_offset(binding['abi'], ('0', head, f'({feature} // {lanes})'),
                lane_coordinate=f'({feature} % {lanes})' if lanes > 1 else None)
        owned['mma_query_offset'] = packed_offset(query, '_fm_dsa_head[:, None]', '_fm_dsa_reduction[None, :]')
        owned['mma_result_offset'] = packed_offset(result, '_fm_dsa_head[:, None]', '_fm_dsa_dim[None, :]')
        owned['head_active'] = emit_active_extent(query['abi'], 1)
        owned['simt_query_offset'] = packed_offset(query, 'head', 'query_dim')
        owned['simt_result_offset'] = packed_offset(result, 'head', 'query_dim')
        owned['global_head'] = emit_logical_coordinate(query['abi'], 1, ('0', 'head', '0'))
    schedule = str(raw.get("parameters", {}).get("decode_schedule", "simt"))
    if schedule not in {"simt", "bf16_mma", "gqa_split_kv"}:
        raise CodegenError(f"Unknown DSA decode_schedule {schedule!r}.")
    index_traversal = attrs.get("index_traversal", "slots")
    if not isinstance(index_traversal, str) or index_traversal not in {"slots", "compact"}:
        raise CodegenError("DSA index_traversal must be slots or compact.")
    if index_traversal == "compact" and schedule != "bf16_mma":
        raise CodegenError("DSA compact index_traversal requires the bf16_mma schedule.")
    if schedule == "bf16_mma":
        if (attrs.get("probability_rounding") != "online_bf16"
                or tuple(attrs["layout"]) != ("seq", "head", "dim")
                or query["abi"]["scalar_dtype"] != "bfloat16"
                or state[0]["abi"]["scalar_dtype"] != "bfloat16"
                or result["abi"]["scalar_dtype"] != "bfloat16"
                or len(query_shape) != 3 or query_shape[0] != 1
                or cache_shape[-2] != 1 or query_dim <= 0
                or query_dim > 512 or query_dim % 16
                or float(attrs["scale"]) <= 0):
            raise CodegenError("DSA bf16_mma requires online_bf16, seq/head/dim layout, one query token, one KV head, "
                               "BF16 buffers and head_dim a positive multiple of 16 up to 512.")
        for value in (query, topk, result):
            logical, local = (_static_shape(value["abi"], key) for key in ('logical_shape', 'local_capacity_shape'))
            permitted = (head_sharded and value is not topk and len(local) == 3
                         and local[0] == logical[0] and local[2] == logical[2])
            if logical != local and not permitted:
                raise CodegenError("DSA bf16_mma requires complete local query/top-k/result domains.")
            distributed = value["abi"].get("distributed_type")
            if isinstance(distributed, Mapping) and (distributed.get("partial") is not None
                    or not head_sharded and any(p.get("kind") == "split" for p in distributed.get("axis_policies", ()))):
                raise CodegenError("DSA bf16_mma does not implement partial or split buffers.")
        for value in (query, state[0], result):
            if int(value["abi"]["scalar_storage_strides"][-1]) != int(value["abi"].get("scalar_lane_count", 1)):
                raise CodegenError("DSA bf16_mma requires contiguous final scalar dimensions.")
    split = {}
    if schedule == "gqa_split_kv":
        complete = all(_static_shape(value["abi"], "local_capacity_shape") ==
                       _static_shape(value["abi"], "logical_shape") for value in (query, result))
        if (not complete or (head_sharded and prod(query_type.placement.hierarchy) > 1)
                or query_shape[0] != 1 or tuple(attrs["layout"]) != ("seq", "head", "dim")
                or query["abi"]["scalar_dtype"] != "float32" or result["abi"]["scalar_dtype"] != "float32"):
            raise CodegenError("DSA GQA split-KV requires complete FP32 decode heads.")
        params = raw["parameters"]
        workspaces = {name: _buffer(raw, "workspaces", name)
                      for name in ("partial_max", "partial_sum", "partial_acc")}
        splits = _static_shape(workspaces["partial_max"]["abi"], "logical_shape")[1]
        heads, kv_heads = query_shape[-2], cache_shape[-2]
        group_size = min(params["q_group_max"], heads // kv_heads)
        groups = (heads // kv_heads + group_size - 1) // group_size
        topk_width = _static_shape(topk["abi"], "logical_shape")[-1]
        chunk = params["d_chunk"]
        chunks = (query_dim + chunk - 1) // chunk
        tokens = (topk_width + splits - 1) // splits
        gate = next((item["buffers"][0] for item in raw["inputs"] if item["formal"] == "gate"), None)
        gate_pointer, gate_strides = _head_window_pointer(gate, attrs.get("gate_window")) if gate else (None, ())
        cube_tile = params.get("ascend_cube_tile") if raw.get("platform") == "ascend" else None
        cache_scalar_dtype = state[0]["abi"]["scalar_dtype"]
        if (cache_scalar_dtype not in ("float16", "bfloat16")
                or int(state[0]["abi"]["scalar_storage_strides"][-1]) != cache_lanes
                or query_dim < 16 or query_dim > 256 or query_dim % 16):
            cube_tile = None
        prefix_check_tile = None
        if cube_tile and attrs.get("prefix_topk", False) and cache_shape[3] % cube_tile == 0:
            tokens_per_split = ((topk_width + splits * cube_tile - 1) // (splits * cube_tile)) * cube_tile
            if tokens_per_split <= 512:
                prefix_check_tile = _next_power_of_two(tokens_per_split)
        table_pages = _static_shape(state[4]["abi"], "logical_shape")[-1]
        cache_elements = cache_shape[0] * int(state[0]["abi"]["scalar_storage_strides"][0])
        split = {
            **{name: _pointer(value) for name, value in workspaces.items()},
            "num_splits": splits, "padded_splits": 1 << (splits - 1).bit_length(),
            "tokens_per_split": tokens, "padded_tokens": 1 << (tokens - 1).bit_length(),
            "q_group_size": group_size, "q_groups": groups, "d_chunk": chunk, "d_chunks": chunks,
            "padded_q_group": max(16 if cube_tile else 1, _next_power_of_two(group_size)),
            "cube_tile": cube_tile, "prefix_check_tile": prefix_check_tile, "table_pages": table_pages,
            "sparse_page_tile": 32 if table_pages <= 32 else None,
            "cache_triton_dtype": _triton_dtype(cache_scalar_dtype) if cube_tile else None,
            "gather_offset_type": "tl.int32" if cache_elements < 2**31 else "tl.int64",
            "phase_options": {"partial": params["ascend_attention_options"]} if cube_tile else {},
            "whole_head_cta": True, "phased_whole_head": True,
            # The final feature tile masks its tail in the result buffer.
            "task_partition": {"tasks_per_owner": heads * chunks, "owner_extent": heads * chunks * chunk,
                               "task_extent": chunk, "disjoint_writes": True},
            "phase_launches": (("partial", kv_heads * groups * splits, params["partial_warps"]),
                               ("core", heads * chunks, params["num_warps"])),
            "phase_maxnreg": {"partial": params["partial_maxnreg"]} if "partial_maxnreg" in params else {},
            "gate": gate_pointer, "gate_strides": gate_strides,
            "prefix_topk": attrs.get("prefix_topk", False),
            "query_dim_stride": _contiguous_vector_strides(query)[-1],
            "result_dim_stride": _contiguous_vector_strides(result)[-1],
        }
    return {
        "query": _pointer(query),
        "topk": _pointer(topk),
        "kv_cache": _pointer(state[0]),
        "query_start_loc": _pointer(state[1]),
        "sequence_lengths": _pointer(state[2]),
        "slot_mapping": _pointer(state[3]),
        "block_table": _pointer(state[4]),
        "layer_id": _scalar_expression(layer_id),
        "result": _pointer(result),
        "num_query_heads": _static_shape(query['abi'], 'local_capacity_shape')[1] if head_sharded else query_shape[-2],
        "global_query_heads": query_shape[-2],
        "head_sharded": head_sharded,
        **owned,
        "query_value_type": _triton_dtype(str(query["abi"]["scalar_dtype"])),
        "num_kv_heads": cache_shape[-2],
        "head_dim": query_dim,
        "block_size": cache_shape[3],
        "num_layers": cache_shape[1],
        "topk_width": _static_shape(topk["abi"], "logical_shape")[-1],
        "index_traversal": index_traversal,
        "compact_topk_capacity": 1 << (max(_static_shape(topk["abi"], "logical_shape")[-1], 1) - 1).bit_length(),
        "query_head_stride": int(query["abi"]["scalar_storage_strides"][-2]),
        "query_dim_stride": int(query["abi"]["scalar_storage_strides"][-1]),
        "topk_stride": int(topk["abi"]["scalar_storage_strides"][-1]),
        "result_head_stride": int(result["abi"]["scalar_storage_strides"][-2]),
        "result_dim_stride": int(result["abi"]["scalar_storage_strides"][-1]),
        "cache_strides": tuple(int(value) for value in state[0]["abi"]["scalar_storage_strides"]),
        "scale": repr(float(attrs["scale"])),
        # The Ascend vector path keeps both key and value tiles in unified buffer.
        "token_tile": 8 if raw.get("platform") == "ascend" else 64,
        "decode_schedule": schedule,
        "padded_head_dim": 1 << (query_dim - 1).bit_length(),
        "scale_log2": repr(float(attrs["scale"]) * 1.4426950408889634),
        "probability_rounding": str(attrs.get("probability_rounding", "normalized")),
        "writer_active": _canonical_writer_active(result["abi"]),
        **split,
    }
