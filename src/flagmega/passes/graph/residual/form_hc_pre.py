# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Form grouped stream pre-mixing from its FP32 dataflow."""

from collections import defaultdict
from dataclasses import replace
from math import prod

from flagmega.errors import IRSchemaError
from flagmega.ir import DType, ExecutionMesh, NoneType, TensorType, TupleType, logical_type, tensor_type, verify_module
from flagmega.ir.ops.core import OpDefinition, PythonCall, attribute_parameter, input_parameter, op_definition
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, decode_native_rows
from flagmega.ir.op_fusion import has_ops
from flagmega.ir.ops.nn.residual.hc_pre import HcPreDownGate, HcPreNorm, _broadcast_result, _finite
from flagmega.ir.type_pattern import is_none, is_tensor
from flagmega.passes.functions.graph import function_nodes
from flagmega.passes.functions.lift_constant_expressions import lift_constant_parameter_expressions
from flagmega.passes.tir.canonicalize_planar_q4_weights import (
    _claim_id, _make_planar_weights, planar_q4_0_weight_layout,
)
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.rules.neutral._utility import make_node


def _shape(node):
    if isinstance(node.type, TensorType) and all(dim.is_fixed for dim in node.type.shape):
        return tuple(dim.fixed_value for dim in node.type.shape)
    return ()


def _f32(node):
    return isinstance(node.type, TensorType) and node.type.dtype == DType.FLOAT32


def _constant(node):
    if node.op in {"builtin.scalar_const", "builtin.splat_const"}:
        return node.attrs.get("value")
    return None


def _with_constant(node, nodes, op):
    if node.op == op:
        lhs, rhs = (nodes[value] for value in node.inputs)
        for source, coefficient in ((lhs, rhs), (rhs, lhs)):
            value = _constant(coefficient)
            if type(value) in (float, int):
                return source, value
    return None


def _without_f32_cast(node, nodes):
    if node.op == "tensors.cast" and _f32(node):
        source = nodes[node.inputs[0]]
        if _f32(source):
            return source
    return node


def _slice_range(node, nodes):
    if node.op != "tensors.slice":
        return None
    source = nodes[node.inputs[0]]
    if len(_shape(source)) != 2:
        return None
    ranges = Slice.ranges(source.type, node.attrs)
    if len(ranges) == 1 and ranges[0][0] == 1 and ranges[0][1].step == 1:
        return ranges[0][1]
    return None


def _normalization(flat, grouped, nodes):
    if flat.op != "tensors.reshape" or not _f32(flat):
        return None
    product = _without_f32_cast(nodes[flat.inputs[0]], nodes)
    if product.id != grouped.id or product.op != "math.mul":
        return None
    norm, affine = (nodes[value] for value in product.inputs)
    if affine.op == "nn.norm_apply":
        norm, affine = affine, norm
    if norm.op != "nn.norm_apply" or not _f32(norm):
        return None
    view, stats, scale, bias = (nodes[value] for value in norm.inputs)
    if (view.op != "tensors.reshape" or not _f32(view) or len(_shape(view)) != 3
            or stats.op != "nn.norm_stats" or stats.inputs != (view.id,)
            or any(op.attrs["axis"] not in (-1, 2) or op.attrs["use_mean"] for op in (norm, stats))
            or norm.attrs.get("input_dtype", "float32") != "float32"
            or norm.attrs.get("round_before_scale", False)
            or norm.attrs.get("compute_profile", "default") != "default"
            or any(key not in ("axis", "use_mean") for key in stats.attrs)
            or _constant(scale) != 1.0 or _constant(bias) != 0.0):
        return None
    tokens, count, width = _shape(view)
    streams = nodes[view.inputs[0]]
    if not _f32(streams) or _shape(streams) != (tokens, count * width) or _shape(flat) != _shape(streams):
        return None
    bias_pair = _with_constant(affine, nodes, "math.add")
    weight, bias = bias_pair if bias_pair else (affine, 0.0)
    if weight.op == "tensors.cast" and _f32(weight):
        weight = nodes[weight.inputs[0]]
    if _shape(weight) != _shape(view):
        return None
    if weight.op == "tensors.reshape":
        weight = nodes[weight.inputs[0]]
    if (not _shape(weight) or prod(_shape(weight)) != tokens * count * width
            or weight.type.dtype not in (DType.FLOAT32, DType.BFLOAT16)):
        return None
    return streams, weight, count, norm.attrs["epsilon"], bias


def _match_collapse(anchor, nodes):
    if not _f32(anchor):
        return None
    scaled = _with_constant(_without_f32_cast(anchor, nodes), nodes, "math.mul")
    if not scaled:
        return None
    reduction, stream_scale = scaled
    if (reduction.op != "math.reduce_sum" or reduction.attrs["axes"] not in ((1,), (-2,))
            or reduction.attrs["keep_dims"]):
        return None
    product = _without_f32_cast(nodes[reduction.inputs[0]], nodes)
    if product.op != "math.mul" or not _f32(product):
        return None
    norm, gate = (nodes[value] for value in product.inputs)
    for norm, gate in ((norm, gate), (gate, norm)):
        if gate.op != "tensors.reshape":
            continue
        sigmoid = nodes[gate.inputs[0]]
        if sigmoid.op != "math.sigmoid":
            continue
        up = nodes[sigmoid.inputs[0]]
        if up.op not in ("math.block_scaled_matmul", "math.matmul") or not _f32(up):
            continue
        silu = nodes[up.inputs[0]]
        if silu.op != "math.silu" or not _f32(silu):
            continue
        scaled_down = _with_constant(nodes[silu.inputs[0]], nodes, "math.mul")
        if not scaled_down:
            continue
        start, down_scale = scaled_down
        down = nodes[start.inputs[0]] if start.op == "tensors.slice" else start
        if down.op not in ("math.block_scaled_matmul", "math.matmul") or not _f32(down):
            continue
        if len(_shape(down)) != 2 or len(_shape(silu)) != 2:
            continue
        up_rank, rank = _shape(silu)[1], _shape(down)[1]
        if start is not down and _slice_range(start, nodes) != range(up_rank):
            continue
        flat = nodes[down.inputs[0]]
        normalization = _normalization(flat, _without_f32_cast(norm, nodes), nodes)
        if normalization is None or _shape(flat) != _shape(up) or _shape(norm) != _shape(gate):
            continue
        return flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization
    return None


def _injection_outputs(down, up_rank, rank, nodes, uses, returns):
    """Check every consumer of each trailing slice before replacing its output."""
    outputs = []
    for tail in uses[down.id]:
        if _slice_range(tail, nodes) != range(up_rank, rank):
            continue
        if tail.id in returns or not uses[tail.id]:
            return ()
        for scaled in uses[tail.id]:
            if (_with_constant(scaled, nodes, "math.mul") != (tail, 0.25)
                    or scaled.id in returns or not uses[scaled.id]):
                return ()
            for sigmoid in uses[scaled.id]:
                if sigmoid.op != "math.sigmoid" or sigmoid.id in returns or not uses[sigmoid.id]:
                    return ()
                for output in uses[sigmoid.id]:
                    if _with_constant(output, nodes, "math.mul") != (sigmoid, 2.0):
                        return ()
                    outputs.append(output)
    return outputs


def form_hc_pre(module, *, cofusion=False):
    if module.stage not in {
        "decomposed", "dense_routing_formed", "iq4_q8_prepared", "hyper_inject_formed",
        "dsa_attention_formed", "interleaved_projection_formed", "dense_linear_formed",
        "routed_expert_banks_fused",
    }:
        return module
    nodes = module.node_map
    uses = defaultdict(list)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for operand in set(node.inputs):
            uses[operand].append(node)
    parameters = {value for fn in module.functions for value in fn.parameters}
    returns = {value for fn in module.functions for value in fn.outputs}
    replacements, insert_after, updated_from = {}, defaultdict(list), {}
    possibly_dead = set()
    claimed = set(nodes)

    def fresh(base):
        name = base
        index = 1
        while name in claimed:
            name = f"{base}.{index}"
            index += 1
        claimed.add(name)
        return name

    def item(value, index, name, metadata):
        return make_node("builtin.get_item", name, (value,), {"index": index}, metadata)

    for anchor in reversed(module.nodes):
        if anchor.id in replacements:
            continue
        match = _match_collapse(anchor, nodes)
        if match is None:
            continue
        flat, down, silu, up, up_rank, rank, down_scale, stream_scale, normalization = match
        if flat.id in replacements or silu.id in replacements:
            continue
        streams, weight, count, epsilon, bias = normalization
        residual = streams.op == "math.add" and all(nodes[i].type == streams.type for i in streams.inputs)
        attrs = {"hc_count": count, "epsilon": epsilon, "weight_bias": bias}
        if residual:
            operands = tuple(nodes[value] for value in streams.inputs)
            norm = make_node("nn.hc_pre_norm", fresh(flat.id + ".norm"), (*operands, weight), attrs, flat.metadata)
            updated = item(norm, 0, fresh(streams.id + ".updated"), streams.metadata)
            actual_flat = item(norm, 1, flat.id, flat.metadata)
            updated_from[streams.id] = (positions[flat.id], updated.id)
            replacements[flat.id] = (norm, updated, actual_flat)
        else:
            none = make_node("builtin.none", fresh(flat.id + ".none"), (), {}, {})
            actual_flat = make_node("nn.hc_pre_norm", flat.id, (streams, none, weight), attrs, flat.metadata)
            replacements[flat.id] = (none, actual_flat)

        gate_id = fresh(silu.id + ".gate") if rank > up_rank else silu.id
        gate = make_node("nn.hc_pre_down_gate", gate_id, (down,), {
            "up_rank": up_rank, "down_scale": down_scale,
        }, silu.metadata)
        insert_after[down.id].append(gate)
        replacements[silu.id] = ()
        if isinstance(gate.type, TupleType):
            insert_after[down.id].append(item(gate, 0, silu.id, silu.metadata))
            for output in _injection_outputs(down, up_rank, rank, nodes, uses, returns):
                insert_after[down.id].append(item(gate, 1, output.id, output.metadata))
                replacements[output.id] = ()
        replacements[anchor.id] = (make_node("nn.hc_pre_collapse", anchor.id, (actual_flat, up), {
            "hc_count": count, "stream_scale": stream_scale,
        }, anchor.metadata),)

    if not replacements:
        return module
    pending = [value for name in replacements for value in nodes[name].inputs]
    while pending:
        value = pending.pop()
        if value not in possibly_dead and nodes[value].effect.is_pure:
            possibly_dead.add(value)
            pending.extend(nodes[value].inputs)

    rewritten = []
    for i, node in enumerate(module.nodes):
        for current in (*replacements.get(node.id, (node,)), *insert_after[node.id]):
            inputs = tuple(updated_from[value][1] if value in updated_from and updated_from[value][0] < i
                           else value for value in current.inputs)
            rewritten.append(current if current.inputs == inputs else replace(current, inputs=inputs))
    functions = tuple(replace(fn, outputs=tuple(updated_from[value][1] if value in updated_from else value
                                                for value in fn.outputs)) for fn in module.functions)
    live = parameters | {value for fn in functions for value in fn.outputs}
    new_ids = set(replacements) | {n.id for ns in insert_after.values() for n in ns}
    result = []
    for node in reversed(rewritten):
        if node.id in live or node.id in new_ids or node.id not in possibly_dead:
            result.append(node)
            live.update(node.inputs)
    formed = verify_module(replace(module, nodes=tuple(reversed(result)), functions=functions))
    if cofusion is True:
        fused = _cofuse_q4_prologue(formed)
        if fused is not formed:
            return lift_constant_parameter_expressions(fused)
    return formed


# The selected kernels share this decode geometry with their packed weight ABI.
_HC_COUNT = 4
_HC_WIDTH = 2048
_HC_RANK = 256
_HC_DOWN_TILE = 8
_HC_UP_TILE = 16
_HC_PACKED = _HC_COUNT * _HC_WIDTH
_Q4_BYTES = BLOCK_BYTES["Q4_0"]
_TILED_U8 = "tiled_transposed"
_TILED_F16 = "tiled_transposed_f16_codes"
_TILED_LAYOUTS = (_TILED_U8, _TILED_F16)


def _hc_weight_layout(attrs):
    if attrs["weight_layout"] not in ("legacy", *_TILED_LAYOUTS):
        raise IRSchemaError("Unsupported packed HC Q4_0 weight layout.")
    return attrs


def _packed_row_bytes(k, layout):
    return k // 32 * (34 if layout == _TILED_F16 else _Q4_BYTES)


class _HcProjection(OpDefinition):
    @classmethod
    def python_call(cls, node):
        call = super().python_call(node)
        return PythonCall(f"fm.get_definition({cls.op_name!r}).construct", call.positional, call.keywords)


def _decode_planar(weight, context, k, tile=None, layout="legacy"):
    rows = weight.shape[0]
    groups = k // 32
    code_count = rows * groups * 16
    code_bytes = code_count * (2 if layout == _TILED_F16 else 1)
    codes, scales = weight.flatten().split((code_bytes, rows * groups * 2))
    if layout == _TILED_F16:
        codes = (codes.view(context.torch.float16) - 256).to(context.torch.uint8)
    if tile is not None:
        codes = codes.reshape(rows // tile, groups, 16, tile).permute(0, 3, 1, 2)
        scales = scales.reshape(rows // tile, groups, tile, 2).permute(0, 2, 1, 3)
    blocks = context.torch.cat((scales.reshape(rows, groups, 2), codes.reshape(rows, groups, 16)), dim=2)
    return decode_native_rows(blocks.flatten(1), "Q4_0")


@op_definition("nn.hc_norm_down_gate")
class HcNormDownGate(_HcProjection):
    streams = input_parameter(is_tensor())
    residual = input_parameter(is_tensor() | is_none())
    norm_weight = input_parameter(is_tensor())
    down_weight = input_parameter(is_tensor())
    epsilon = attribute_parameter()
    weight_bias = attribute_parameter()
    down_scale = attribute_parameter()
    weight_layout = attribute_parameter(default="legacy")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = _finite(super().normalize_attrs(attributes), ("epsilon", "weight_bias", "down_scale"))
        if attrs["epsilon"] <= 0:
            raise IRSchemaError("HC RMS epsilon must be positive.")
        return _hc_weight_layout(attrs)

    @classmethod
    def infer_type(cls, inputs, attrs):
        streams, residual, weight, down = (logical_type(node.type) for node in inputs)
        packed = tensor_type("float32", (1, _HC_PACKED))
        rows = down.shape[0].value if down.rank == 2 else None
        if (streams != packed or residual not in (packed, NoneType())
                or any(not dim.is_fixed for dim in weight.shape)
                or prod(dim.fixed_value for dim in weight.shape) != _HC_PACKED
                or weight.dtype not in (DType.FLOAT32, DType.BFLOAT16)
                or rows not in (_HC_RANK, _HC_RANK + _HC_COUNT)
                or down != tensor_type("uint8", (rows, _packed_row_bytes(_HC_PACKED, attrs["weight_layout"])))):
            raise IRSchemaError("HC normalization and down projection require the packed single-row decode ABI.")
        fields = [packed, tensor_type("float32", (1, _HC_RANK))]
        if rows > _HC_RANK:
            fields.append(tensor_type("float32", (1, _HC_COUNT)))
        if residual == packed:
            fields.append(packed)
        return _broadcast_result(inputs, TupleType(tuple(fields)))

    @classmethod
    def evaluate(cls, node, arguments, context):
        streams, residual, weight, down_weight = arguments
        attrs = node.attrs
        norm = HcPreNorm.evaluate(replace(node, attrs={
            "hc_count": _HC_COUNT, "output_dtype": "float32",
            "weight_bias": attrs["weight_bias"], "epsilon": attrs["epsilon"],
        }), (streams, residual, weight), context)
        updated, normalized = (None, norm) if residual is None else norm
        layout = attrs["weight_layout"]
        if layout == "legacy":
            matrix = _decode_planar(down_weight, context, _HC_PACKED)
        else:
            head = _decode_planar(down_weight[:_HC_RANK], context, _HC_PACKED, _HC_DOWN_TILE, layout)
            if down_weight.shape[0] > _HC_RANK:
                gates = _decode_planar(down_weight[_HC_RANK:], context, _HC_PACKED, _HC_COUNT, layout)
                head = context.torch.cat((head, gates))
            matrix = head
        down = normalized @ matrix.T
        gate = HcPreDownGate.evaluate(replace(node, attrs={
            "up_rank": _HC_RANK, "down_scale": attrs["down_scale"],
            "inject_in_scale": 0.25, "inject_out_scale": 2.0,
        }), (down,), context)
        fields = (normalized, *(gate if isinstance(gate, tuple) else (gate,)))
        return fields if updated is None else (*fields, updated)


@op_definition("nn.hc_up_collapse")
class HcUpCollapse(_HcProjection):
    norm_x = input_parameter(is_tensor())
    head = input_parameter(is_tensor())
    up_weight = input_parameter(is_tensor())
    stream_scale = attribute_parameter()
    weight_layout = attribute_parameter(default="legacy")

    @classmethod
    def normalize_attrs(cls, attributes):
        return _hc_weight_layout(_finite(super().normalize_attrs(attributes), ("stream_scale",)))

    @classmethod
    def infer_type(cls, inputs, attrs):
        norm, head, weight = (logical_type(node.type) for node in inputs)
        if (norm != tensor_type("float32", (1, _HC_PACKED))
                or head != tensor_type("float32", (1, _HC_RANK))
                or weight != tensor_type("uint8", (_HC_PACKED, _packed_row_bytes(_HC_RANK, attrs["weight_layout"])))):
            raise IRSchemaError("HC up projection and collapse require the packed single-row decode ABI.")
        return _broadcast_result(inputs, tensor_type("float32", (1, _HC_WIDTH)))

    @classmethod
    def evaluate(cls, node, arguments, context):
        norm, head, weight = arguments
        layout = node.attrs["weight_layout"]
        if layout == "legacy":
            half = _HC_WIDTH // 2
            matrices = []
            for packed, cols in zip(weight.split(_HC_COUNT * half), (64, 32), strict=True):
                dense = _decode_planar(packed, context, _HC_RANK, tile=_HC_COUNT * cols)
                matrices.append(dense.reshape(half // cols, _HC_COUNT, cols, _HC_RANK)
                                .permute(1, 0, 2, 3).reshape(_HC_COUNT, half, _HC_RANK))
            matrix = context.torch.cat(matrices, dim=1)
        else:
            cols = _HC_UP_TILE
            dense = _decode_planar(weight, context, _HC_RANK, tile=_HC_COUNT * cols, layout=layout)
            matrix = dense.reshape(_HC_WIDTH // cols, _HC_COUNT, cols, _HC_RANK).permute(1, 0, 2, 3)
        projected = head @ matrix.reshape(_HC_PACKED, _HC_RANK).T
        return (norm * projected.sigmoid()).reshape(1, _HC_COUNT, _HC_WIDTH).sum(1) * node.attrs["stream_scale"]


def _q4_projection(node, shape):
    return (node.op == "math.block_scaled_matmul" and _f32(node) and _shape(node) == shape
            and node.attrs["weight_encoding"] == "Q4_0" and node.attrs["weight_block_k"] == 32
            and node.attrs.get("weight_dequant_dtype") is None and not has_ops(node.attrs))


def _hc_weight_helpers(weight, suffix, occupied):
    helpers = []

    def emit(op, label, inputs, **attrs):
        name = _claim_id(f"{weight.id}.{suffix}.{label}", occupied)
        node = make_node(op, name, inputs, attrs, {})
        helpers.append(node)
        return node

    return helpers, emit


def _pack_down_weight(weight, layout, occupied):
    if layout == "legacy":
        return _make_planar_weights(weight, "matrix", None, occupied)
    rows, _ = _shape(weight)
    if rows == _HC_RANK:
        return _make_planar_weights(weight, layout, _HC_DOWN_TILE, occupied)

    helpers, emit = _hc_weight_helpers(weight, "down_gate", occupied)
    head = emit("tensors.slice", "head", (weight,), starts=(0,), ends=(_HC_RANK,), axes=(0,))
    gates = emit("tensors.slice", "gates", (weight,), starts=(_HC_RANK,), ends=(rows,), axes=(0,))
    packed_head, head_nodes = _make_planar_weights(head, layout, _HC_DOWN_TILE, occupied)
    packed_gates, gate_nodes = _make_planar_weights(gates, layout, _HC_COUNT, occupied)
    helpers.extend((*head_nodes, *gate_nodes))
    return emit("tensors.concat", "packed", (packed_head, packed_gates), axis=0), helpers


def _pack_collapse_weight(weight, layout, occupied):
    """Group corresponding columns across streams in each physical Q4_0 tile."""
    rows, row_bytes = _shape(weight)
    cols = _HC_UP_TILE
    helpers, emit = _hc_weight_helpers(weight, "collapse", occupied)
    tiles = emit("tensors.reshape", "tiles", (weight,),
                 shape=(_HC_COUNT, _HC_WIDTH // cols, cols, row_bytes))
    by_column = emit("tensors.permute", "columns", (tiles,), axes=(1, 0, 2, 3))
    matrix = emit("tensors.reshape", "matrix", (by_column,), shape=(rows, row_bytes))
    packed, packing = _make_planar_weights(matrix, layout, _HC_COUNT * cols, occupied)
    return packed, [*helpers, *packing]


def _cofuse_q4_prologue(module):
    tuned_layout = module.metadata.get("hc_prologue_weight_layout")
    up_layout = _TILED_U8 if tuned_layout is None else tuned_layout
    down_layout = "legacy" if tuned_layout is None else tuned_layout
    if up_layout not in _TILED_LAYOUTS:
        raise IRSchemaError("Unsupported tiled HC Q4_0 weight layout.")
    nodes = module.node_map
    uses = defaultdict(set)
    positions = {node.id: i for i, node in enumerate(module.nodes)}
    for node in module.nodes:
        for value in node.inputs:
            uses[value].add(node.id)
    returns = {value for function in module.functions for value in function.outputs}
    occupied = set(nodes)
    replacements = {}

    for collapse in module.nodes:
        if (collapse.op != "nn.hc_pre_collapse" or collapse.attrs["hc_count"] != _HC_COUNT
                or has_ops(collapse.attrs)):
            continue
        norm, up = (nodes[i] for i in collapse.inputs)
        if (not _q4_projection(up, (1, _HC_PACKED)) or uses[up.id] != {collapse.id}
                or up.id in returns or _shape(norm) != (1, _HC_PACKED)):
            continue
        head = nodes[up.inputs[0]]
        gate = nodes[head.inputs[0]] if head.op == "builtin.get_item" and head.attrs["index"] == 0 else head
        if gate.op != "nn.hc_pre_down_gate" or gate.attrs["up_rank"] != _HC_RANK or has_ops(gate.attrs):
            continue
        down = nodes[gate.inputs[0]]
        down_shape = _shape(down)
        if len(down_shape) != 2:
            continue
        rows = down_shape[1]
        if (rows not in (_HC_RANK, _HC_RANK + _HC_COUNT) or not _q4_projection(down, (1, rows))
                or down.inputs[0] != norm.id or uses[down.id] != {gate.id} or down.id in returns):
            continue
        norm_op = nodes[norm.inputs[0]] if norm.op == "builtin.get_item" and norm.attrs["index"] == 1 else norm
        if norm_op.op != "nn.hc_pre_norm" or norm_op.attrs["hc_count"] != _HC_COUNT or has_ops(norm_op.attrs):
            continue
        residual = not isinstance(nodes[norm_op.inputs[1]].type, NoneType)
        if norm_op.id in replacements or any(positions[use] < positions[down.id] for use in uses[norm.id]):
            continue
        updated = ()
        if residual:
            items = tuple(nodes[use] for use in uses[norm_op.id] - {norm.id})
            if (norm_op.id in returns or any(item.op != "builtin.get_item" or item.attrs["index"] != 0
                    or any(positions[use] < positions[down.id] for use in uses[item.id]) for item in items)):
                continue
            updated = items
        injection = ()
        if rows > _HC_RANK:
            items = tuple(nodes[use] for use in uses[gate.id] - {head.id})
            if (gate.id in returns or head is gate or gate.attrs["inject_in_scale"] != 0.25
                    or gate.attrs["inject_out_scale"] != 2.0
                    or any(item.op != "builtin.get_item" or item.attrs["index"] != 1 for item in items)):
                continue
            injection = items

        down_weight, up_weight = (nodes[projection.inputs[1]] for projection in (down, up))
        if any(planar_q4_0_weight_layout(module, weight.id, "matrix") != "matrix"
               for weight in (down_weight, up_weight)):
            continue
        down_planar, down_nodes = _pack_down_weight(down_weight, down_layout, occupied)
        up_planar, up_nodes = _pack_collapse_weight(up_weight, up_layout, occupied)
        task = {"execution_mesh": ExecutionMesh.dynamic().to_data(), "kernel_program_kind": "ordinary",
                "kernel_num_warps": 4}
        fused = make_node("nn.hc_norm_down_gate", _claim_id(f"{norm_op.id}.down_gate", occupied),
                          (*[nodes[value] for value in norm_op.inputs], down_planar), {
                              "epsilon": norm_op.attrs["epsilon"], "weight_bias": norm_op.attrs["weight_bias"],
                              "down_scale": gate.attrs["down_scale"], "weight_layout": down_layout,
                          }, {**norm_op.metadata, **task})
        replaced = [(norm, 0), (head, 1), *((item, 2) for item in injection),
                    *((item, 2 + (rows > _HC_RANK)) for item in updated)]
        outputs = tuple(make_node("builtin.get_item", item.id, (fused,), {"index": index}, item.metadata)
                        for item, index in sorted(replaced, key=lambda pair: positions[pair[0].id]))
        for item in (norm_op, gate, up, *(item for item, _ in replaced)):
            replacements[item.id] = ()
        replacements[down.id] = (*down_nodes, fused, *outputs)
        replacements[collapse.id] = (*up_nodes, make_node(
            "nn.hc_up_collapse", collapse.id, (norm, head, up_planar),
            {"stream_scale": collapse.attrs["stream_scale"], "weight_layout": up_layout}, {**collapse.metadata, **task},
        ))

    if not replacements:
        return module
    result = replace(module, nodes=tuple(updated for node in module.nodes
                                         for updated in replacements.get(node.id, (node,))))
    live = {node.id for function in result.functions for node in function_nodes(result, function)}
    return verify_module(replace(result, nodes=tuple(node for node in result.nodes if node.id in live)))
