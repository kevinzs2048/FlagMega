# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Elementwise call rendering for bufferized Triton."""

from __future__ import annotations

from collections.abc import Mapping
from flagmega.codegen.triton.layout.physical_access import (
    emit_active_extent,
    simplify_active_predicate,
    emit_global_scalar_offset,
    emit_local_scalar_offset,
    emit_logical_coordinate,
    emit_triton_scalar_type,
)
from flagmega.codegen.triton.renderers.common import (
    _access_in_result_domain,
    _buffer,
    _pointer,
    _scalar_expression,
    _scalar_local_domain,
    _static_shape,
    _triton_dtype,
    _unflattened_coordinates,
)
from flagmega.codegen.triton.renderers.distributed.boxing import _canonical_writer_active
from flagmega.errors import CodegenError
from math import prod


def _elementwise_call(raw) -> dict[str, object]:
    from flagmega.codegen.triton.families.fixed_tensor_tiles import fixed_tensor_partition

    variant = str(raw.get("variant", raw.get("parameters", {}).get("variant", "")))
    binary = variant in {"add", "mul", "div"}
    lhs = _buffer(raw, "inputs", "lhs" if binary else "value")
    rhs = _buffer(raw, "inputs", "rhs") if binary else None
    lhs_is_scalar = lhs["abi"].get("storage") == "scalar"
    rhs_is_scalar = rhs is not None and rhs["abi"].get("storage") == "scalar"
    result = _buffer(raw, "outputs", "result")
    result_abi = result["abi"]
    schedule = raw["parameters"]["vector_schedule"]
    physical = schedule.get("physical", {}) if isinstance(schedule, Mapping) else {}
    domain = _elementwise_domain(result_abi, schedule, "local_offsets")
    lhs_offset, lhs_active = _elementwise_operand_access(
        lhs["abi"], result_abi, domain, raw, operand='lhs' if binary else 'value'
    )
    if rhs is None:
        rhs_offset = None
        rhs_active = "True"
    else:
        rhs_offset, rhs_active = _elementwise_operand_access(
            rhs["abi"], result_abi, domain, raw, operand='rhs'
        )
    # Canonical storage is shared across broadcast owners. In-place outputs
    # require a single reader/writer, not redundant read-modify-write kernels.
    attrs = raw.get('semantic_attrs', {})
    lhs_padding = attrs.get('lhs_pack', {}).get('padding', {})
    rhs_padding = attrs.get('rhs_pack', {}).get('padding', {})
    read_predicates = () if lhs_padding or rhs_padding else (lhs_active, rhs_active)
    active = simplify_active_predicate(" & ".join(
        f"({value})" for value in (domain["active"], *read_predicates, _canonical_writer_active(result_abi))
    ), bounded_vars=domain["bounded_vars"], _truncating=True)
    from flagmega.codegen.triton.layout.fusion import elementwise_program
    from flagmega.ir.op_fusion import has_ops
    fusion_lines, fusion_value = elementwise_program(raw) if has_ops(raw.get("semantic_attrs", {})) else ((), "")
    task_mapping = raw['parameters'].get('task_mapping')
    recipe = None
    if task_mapping is not None:
        from flagmega.ir.launch_recipe import TaskLaunchRecipe, TASK_LAUNCH_SCHEMA
        if (not isinstance(task_mapping, Mapping) or set(task_mapping) != {'schema', 'program_kind', 'max_ctas', 'ctas_per_sm'}
                or task_mapping.get('schema') != TASK_LAUNCH_SCHEMA):
            raise CodegenError('Elementwise dynamic task mapping is invalid.')
        recipe = TaskLaunchRecipe(domain['capacity'], int(physical['elements_per_program']),
                                  task_mapping['program_kind'], task_mapping['max_ctas'], task_mapping['ctas_per_sm'])
    fixed_tile = raw["parameters"].get("fixed_tensor_tile")
    return {
        **({"task_partition": fixed_tensor_partition(domain["capacity"], fixed_tile)} if fixed_tile else {}),
        "fusion_lines":
        fusion_lines,
        "fusion_value":
        fusion_value,
        "math_mode":
        raw.get("semantic_attrs", {}).get("math_mode", "fast"),
        "scale":
        float(raw.get("semantic_attrs", {}).get("scale", 1.0)),
        "lhs":
        _scalar_expression(lhs) if lhs_is_scalar else _pointer(lhs),
        "lhs_scalar_type":
        emit_triton_scalar_type(str(lhs["abi"]["scalar_dtype"])) if lhs_is_scalar else None,
        "rhs": (_scalar_expression(rhs) if rhs_is_scalar else _pointer(rhs)) if rhs is not None else None,
        "rhs_scalar_type":
        emit_triton_scalar_type(str(rhs["abi"]["scalar_dtype"])) if rhs_is_scalar else None,
        "result":
        _pointer(result),
        "local_capacity":
        domain["capacity"],
        "logical_capacity":
        domain["logical_capacity"],
        "logical_shape":
        domain["logical_shape"],
        "padded_shape":
        domain["padded_shape"],
        "vector_axes":
        domain["vector_axes"],
        "active":
        active,
        "lhs_offset":
        lhs_offset,
        "rhs_offset":
        rhs_offset,
        'lhs_read_active':
        lhs_active,
        'rhs_read_active':
        rhs_active,
        'lhs_other':
        lhs_padding.get('pad_value', 0.0),
        'rhs_other':
        rhs_padding.get('pad_value', 0.0),
        "result_offset":
        emit_local_scalar_offset(
            result_abi,
            domain["local_coordinates"],
            lane_coordinate=domain.get("lane_coordinate"),
            bounded_vars=domain["bounded_vars"],
        ),
        "tile": fixed_tile or int(physical["elements_per_program"]),
        **({'task_launch_recipe': recipe.to_data()} if recipe is not None else {}),
        "output_type": _triton_dtype(str(result_abi["scalar_dtype"])),
    }


def _elementwise_domain(
    abi: Mapping[str, object],
    schedule: object,
    flat_coordinate: str,
) -> dict[str, object]:
    shape = _static_shape(abi, "local_capacity_shape")
    contract = schedule.get("contract", {}) if isinstance(schedule, Mapping) else {}
    if not isinstance(contract, Mapping):
        raise CodegenError("Elementwise vector schedule has no contract mapping.")
    kind = str(contract.get("kind", "scalar"))
    axes = tuple(int(value) for value in contract.get("axes", ()))
    lanes = tuple(int(value) for value in contract.get("lanes", ()))
    abi_lanes = tuple(int(value) for value in abi.get("scalar_lane_shape", ()))
    abi_lane_count = int(abi.get("scalar_lane_count", 1))
    if kind == "scalar":
        if axes or lanes:
            raise CodegenError("Scalar elementwise schedule cannot carry vector axes.")
    elif kind == "axes":
        if len(axes) != len(lanes):
            raise CodegenError("Elementwise vector axes and lanes are inconsistent.")
        if any(axis < 0 or axis >= len(shape) for axis in axes):
            raise CodegenError("Elementwise vector axis is outside the local rank.")
        if any(lane < (1 if abi_lanes else 2) for lane in lanes):
            raise CodegenError("Elementwise vector lanes must be positive (nontrivial for scalar schedules).")
    elif kind == "typed_elements":
        if axes or not abi_lanes or lanes != abi_lanes or any(lane <= 0 for lane in lanes):
            raise CodegenError("Typed element traversal must match the physical vector element lanes without axes.")
    else:
        raise CodegenError(
            f"Elementwise call cannot consume vector schedule kind {kind!r}."
        )
    if abi_lanes:
        if kind not in {"axes", "typed_elements"} or lanes != abi_lanes:
            raise CodegenError(
                "A typed-vector elementwise result must agree with its selected "
                "vector axes/lanes contract."
            )
        scalar = _scalar_local_domain(abi, flat_coordinate, bounded=True)
        return {
            **scalar,
            "logical_capacity": prod(shape) * abi_lane_count,
            "logical_shape": shape,
            "padded_shape": shape,
            "vector_axes": axes,
        }
    padded = list(shape)
    from flagmega.ir.ops.tensors.pack import axis_lane_products
    for axis, lane in axis_lane_products(lanes, axes).items():
        padded[axis] = ((padded[axis] + lane - 1) // lane) * lane
    padded_shape = tuple(padded)
    local_coordinates = _unflattened_coordinates(
        padded_shape, flat_coordinate
    )
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(abi, axis)}))"
        for axis, coordinate in enumerate(local_coordinates)
    ) or "True"
    logical_coordinates = tuple(
        emit_logical_coordinate(abi, axis, local_coordinates)
        for axis in range(len(shape))
    )
    capacity = prod(padded_shape)
    bounded_vars = {flat_coordinate: capacity}
    return {
        "capacity": capacity,
        "bounded_vars": bounded_vars,
        "logical_capacity": prod(shape),
        "logical_shape": shape,
        "padded_shape": padded_shape,
        "vector_axes": axes,
        "local_coordinates": local_coordinates,
        "logical_coordinates": logical_coordinates,
        "active": simplify_active_predicate(active, bounded_vars=bounded_vars, _truncating=True),
    }


def _elementwise_operand_access(
    operand_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
    domain: Mapping[str, object],
    raw: Mapping[str, object],
    *,
    operand: str = 'value',
) -> tuple[str, str]:
    """Map one scalar element of the result domain to an operand layout."""

    result_lanes = tuple(int(value) for value in result_abi.get("scalar_lane_shape", ()))
    operand_lanes = tuple(int(value) for value in operand_abi.get("scalar_lane_shape", ()))
    packing = raw.get('semantic_attrs', {}).get(f'{operand}_pack')
    output = raw.get('semantic_attrs', {}).get('result_unpack')
    if output is not None:
        return _result_lane_operand_access(operand_abi, result_abi, domain, packing, output)
    if packing is not None:
        return _packed_operand_access(operand_abi, result_abi, domain, packing)
    if result_lanes == operand_lanes:
        return (
            _access_in_result_domain(
                operand_abi,
                result_abi,
                domain,
                lane_coordinate=domain.get("lane_coordinate"),
            ),
            "True",
        )
    variant = str(raw.get("variant", raw.get("parameters", {}).get("variant", "")))
    attrs = raw.get("semantic_attrs", {})
    from flagmega.codegen.triton.layout.fusion import decode_fusion_attrs, vector_axes
    from flagmega.ir.op_fusion import has_ops
    if (variant != "cast" and not has_ops(attrs)) or not isinstance(attrs, Mapping):
        raise CodegenError(
            "Elementwise operands with different VectorType lanes require an "
            "explicit vectorized cast contract."
        )
    axes = vector_axes(decode_fusion_attrs(attrs), len(_static_shape(result_abi, "local_capacity_shape")))
    return _vectorized_cast_operand_access(
        operand_abi,
        result_abi,
        domain,
        axes,
    )


def _result_lane_operand_access(operand_abi, result_abi, domain, packing, output):
    """Invert the arithmetic result's lane expansion for this input read."""
    from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
    from flagmega.ir.ops.tensors.pack import axis_lane_products
    shape = _static_shape(result_abi, 'local_capacity_shape')
    lanes = tuple(output['lanes'])
    axes = operand_pack_axes(output, len(shape))
    products = axis_lane_products(lanes, axes)
    trailing = tuple(result_abi.get('scalar_lane_shape', ()))
    working_lanes = (*lanes, *trailing)
    working_shape = tuple((extent + products.get(axis, 1) - 1) // products.get(axis, 1)
                          for axis, extent in enumerate(shape))

    def contract(coordinates):
        coordinates = list(coordinates)
        components = ['0'] * len(lanes)
        for index in reversed(range(len(lanes))):
            axis, lane = axes[index], lanes[index]
            components[index] = f'(({coordinates[axis]}) % {lane})'
            coordinates[axis] = f'(({coordinates[axis]}) // {lane})'
        return tuple(coordinates), components

    local, components = contract(domain['local_coordinates'])
    logical, _ = contract(domain['logical_coordinates'])
    if trailing:
        components.extend(_lane_components(domain.get('lane_coordinate') or '0', trailing))
    lane_coordinate = _flatten_lane_components(components, working_lanes)
    working_domain = {**domain, 'local_coordinates': local, 'logical_coordinates': logical,
                      'lane_coordinate': lane_coordinate}
    # This is a declared arithmetic coordinate representation, not a physical
    # buffer ABI. Reads below always address the actual operand storage ABI.
    representation = {'local_capacity_shape': working_shape, 'scalar_lane_shape': working_lanes}
    if packing is not None:
        return _packed_operand_access(operand_abi, representation, working_domain, packing)
    if (_static_shape(operand_abi, 'local_capacity_shape') != working_shape
            or tuple(operand_abi.get('scalar_lane_shape', ())) != working_lanes):
        raise CodegenError('Arithmetic result lane access disagrees with the operand representation.')
    active = ' & '.join(f'(({coordinate}) < ({emit_active_extent(operand_abi, axis)}))'
                        for axis, coordinate in enumerate(local)) or 'True'
    bounds = domain.get("bounded_vars")
    offset = (emit_global_scalar_offset(operand_abi, logical, lane_coordinate=lane_coordinate, bounded_vars=bounds)
              if str(operand_abi.get('coordinate_space')) == 'canonical_global' else
              emit_local_scalar_offset(operand_abi, local, lane_coordinate=lane_coordinate, bounded_vars=bounds))
    return offset, simplify_active_predicate(active, bounded_vars=bounds, _truncating=True)


def _packed_operand_access(operand_abi, result_abi, domain, packing):
    """Read a packed arithmetic operand directly from its declared storage."""
    from flagmega.ir.ops.math.vectorized_binary import operand_pack_axes
    from flagmega.ir.ops.tensors.pack import axis_lane_products
    operand_shape = _static_shape(operand_abi, 'local_capacity_shape')
    result_shape = _static_shape(result_abi, 'local_capacity_shape')
    operand_lanes = tuple(operand_abi.get('scalar_lane_shape', ()))
    result_lanes = tuple(result_abi.get('scalar_lane_shape', ()))
    lanes = tuple(packing['lanes'])
    axes = operand_pack_axes(packing, len(result_shape))
    products = axis_lane_products(lanes, axes)
    pads = tuple(packing.get('padding', {}).get('pad_end', (0,) * len(result_shape)))
    if (len(operand_shape) != len(result_shape) or result_lanes != (*lanes, *operand_lanes)
            or len(pads) != len(result_shape)
            or any(not source <= target * products.get(axis, 1) <= source + pads[axis]
                   for axis, (source, target) in enumerate(zip(operand_shape, result_shape)))):
        raise CodegenError('Vectorized binary operand packing disagrees with its physical ABI.')
    flat_lane = domain.get('lane_coordinate')
    if not isinstance(flat_lane, str):
        raise CodegenError('Packed binary result has no scalar lane coordinate.')
    components = _lane_components(flat_lane, result_lanes)

    def expand(coordinates):
        coordinates = list(coordinates)
        for axis, lane, component in zip(axes, lanes, components):
            coordinates[axis] = f'(({coordinates[axis]}) * {lane} + ({component}))'
        return tuple(coordinates)

    local = expand(domain['local_coordinates'])
    operand_lane = (_flatten_lane_components(list(components[len(lanes):]), operand_lanes)
                    if operand_lanes else None)
    active = ' & '.join(f'(({coordinate}) < ({emit_active_extent(operand_abi, axis)}))'
                        for axis, coordinate in enumerate(local)) or 'True'
    bounds = domain.get("bounded_vars")
    if str(operand_abi.get('coordinate_space')) == 'canonical_global':
        offset = emit_global_scalar_offset(operand_abi, expand(domain['logical_coordinates']),
                                          lane_coordinate=operand_lane, bounded_vars=bounds)
    else:
        offset = emit_local_scalar_offset(operand_abi, local, lane_coordinate=operand_lane, bounded_vars=bounds)
    return offset, simplify_active_predicate(active, bounded_vars=bounds, _truncating=True)


def _vectorized_cast_operand_access(
    operand_abi: Mapping[str, object],
    result_abi: Mapping[str, object],
    domain: Mapping[str, object],
    axes: tuple[int, ...],
) -> tuple[str, str]:
    """Repack a scalar coordinate between two VectorType element layouts."""

    operand_shape = _static_shape(operand_abi, "local_capacity_shape")
    result_shape = _static_shape(result_abi, "local_capacity_shape")
    operand_lanes = tuple(int(value) for value in operand_abi.get("scalar_lane_shape", ()))
    result_lanes = tuple(int(value) for value in result_abi.get("scalar_lane_shape", ()))
    if (
        len(operand_shape) != len(result_shape)
        or not axes
        or any(axis < 0 or axis >= len(result_shape) for axis in axes)
    ):
        raise CodegenError("Vectorized cast ABI has inconsistent axes, rank, or lanes.")
    if (
        prod(operand_shape) * prod(operand_lanes)
        != prod(result_shape) * prod(result_lanes)
    ):
        raise CodegenError(
            "Vectorized cast input and result do not cover the same local scalar extent."
        )
    result_lane = domain.get("lane_coordinate")
    if not isinstance(result_lane, str):
        raise CodegenError("Vectorized cast result has no scalar lane coordinate.")
    result_components = _lane_components(result_lane, result_lanes)
    input_coordinates, input_components = _repack_vector_coordinates(
        tuple(domain["local_coordinates"]),
        axes,
        operand_lanes,
        result_lanes,
        result_components,
    )
    input_lane = _flatten_lane_components(input_components, operand_lanes)
    active = " & ".join(
        f"(({coordinate}) < ({emit_active_extent(operand_abi, axis)}))"
        for axis, coordinate in enumerate(input_coordinates)
    ) or "True"
    bounds = domain.get("bounded_vars")
    if str(operand_abi.get("coordinate_space")) == "canonical_global":
        global_coordinates, _ = _repack_vector_coordinates(
            tuple(domain["logical_coordinates"]),
            axes,
            operand_lanes,
            result_lanes,
            result_components,
        )
        offset = emit_global_scalar_offset(
            operand_abi,
            global_coordinates,
            lane_coordinate=input_lane,
            bounded_vars=bounds,
        )
    else:
        offset = emit_local_scalar_offset(
            operand_abi,
            input_coordinates,
            lane_coordinate=input_lane,
            bounded_vars=bounds,
        )
    return offset, simplify_active_predicate(active, bounded_vars=bounds, _truncating=True)


def _repack_vector_coordinates(
    base_coordinates: tuple[str, ...],
    axes: tuple[int, ...],
    input_lanes: tuple[int, ...],
    output_lanes: tuple[int, ...],
    output_components: tuple[str, ...],
) -> tuple[tuple[str, ...], list[str]]:
    coordinates = list(base_coordinates)
    from flagmega.ir.ops.ftt.vectorized_cast import cast_vector_axes
    input_axes, output_axes = cast_vector_axes(input_lanes, output_lanes, axes, len(base_coordinates))
    components: list[str] = [""] * len(input_lanes)
    # Pack permits multiple lane groups on the same logical axis. Recover
    # that scalar coordinate in group order before splitting it into the
    # input groups; independently overwriting coordinates loses outer lanes.
    for axis in dict.fromkeys(input_axes):
        output_groups = [index for index, value in enumerate(output_axes) if value == axis]
        input_groups = [index for index, value in enumerate(input_axes) if value == axis]
        scalar_coordinate = base_coordinates[axis]
        for index in output_groups:
            scalar_coordinate = f"(({scalar_coordinate}) * {output_lanes[index]} + ({output_components[index]}))"
        remainder = scalar_coordinate
        for index in reversed(input_groups):
            components[index] = f"(({remainder}) % {input_lanes[index]})"
            remainder = f"(({remainder}) // {input_lanes[index]})"
        coordinates[axis] = remainder
    return tuple(coordinates), components


def _lane_components(flat: str, lanes: tuple[int, ...]) -> tuple[str, ...]:
    values: list[str] = []
    for index, lane in enumerate(lanes):
        suffix = prod(lanes[index + 1 :], start=1)
        values.append(
            f"(({flat}) % {lane})"
            if suffix == 1
            else f"((({flat}) // {suffix}) % {lane})"
        )
    return tuple(values)


def _flatten_lane_components(
    components: list[str], lanes: tuple[int, ...]
) -> str:
    terms = []
    for index, component in enumerate(components):
        stride = prod(lanes[index + 1 :], start=1)
        terms.append(component if stride == 1 else f"({component}) * {stride}")
    return " + ".join(terms) if terms else "0"
