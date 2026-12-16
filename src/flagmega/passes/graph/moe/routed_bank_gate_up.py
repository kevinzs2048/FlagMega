# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Replace complete sets of unrolled native gate and up projections."""

from collections import defaultdict
from dataclasses import replace

from flagmega.ir import DType, IRModule, Node, TensorType
from flagmega.ir.ops.math._quantized import block_elements
from flagmega.ir.ops.nn.moe.routed_bank_gate_up import ACTIVATION_QUANTIZATION as TARGET_QUANTIZATION, RoutedBankGateUp
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.passes.functions.graph import function_nodes
from flagmega.rules.rewriter import DataflowRewriter


_SOURCE_QUANTIZATION = {"IQ4_XS": "ggml_q8_1_fp32", "Q4_0": "dynamic_fp8", "Q4_K": "ggml_q8_1"}


def _unary(node, op, nodes):
    return nodes[node.inputs[0]] if node.op == op and len(node.inputs) == 1 else None


def _projection(node, nodes):
    attrs = node.attrs
    encoding = attrs.get("weight_encoding")
    mode = _SOURCE_QUANTIZATION.get(encoding)
    if (node.op != "math.block_scaled_matmul" or len(node.inputs) != 3 or mode is None
            or attrs.get("activation_quantization", "dynamic_fp8") != mode
            or (attrs.get("weight_block_n"), attrs.get("weight_block_k")) != (1, block_elements(encoding))
            or attrs.get("output_data_type") != "float32"
            or any(attrs.get(key) for key in ("pre_ops", "post_ops", "output_lanes", "weight_dequant_dtype"))):
        return None
    value, matrix, _ = map(nodes.__getitem__, node.inputs)
    selection = _unary(matrix, "tensors.reshape", nodes)
    if (selection is None or selection.op != "nn.embedding" or len(selection.inputs) != 2
            or selection.attrs.get("padding_idx") is not None or selection.attrs.get("weight_encoding")):
        return None
    index, flat = map(nodes.__getitem__, selection.inputs)
    bank = _unary(flat, "tensors.reshape", nodes)
    if (bank is None or not isinstance(bank.type, TensorType) or bank.type.rank != 3 or not all(d.is_fixed for d in bank.type.shape)
            or matrix.type.shape != bank.type.shape[1:]):
        return None
    return value, index, bank, encoding


def _route(node, nodes):
    gate = _unary(nodes[node.inputs[0]], "math.silu", nodes)
    if gate is None or gate.id == node.inputs[1]:
        return None
    left, right = _projection(gate, nodes), _projection(nodes[node.inputs[1]], nodes)
    if left is None or right is None or left[:2] != right[:2] or left[3] != right[3]:
        return None
    value, index, gate_bank, encoding = left
    up_bank = right[2]
    if (not isinstance(value.type, TensorType) or value.type.dtype != DType.FLOAT32 or value.type.rank != 2
            or not all(dim.is_fixed for dim in value.type.shape)
            or value.type.shape[0].fixed_value != 1 or gate_bank.type != up_bank.type):
        return None
    part = _unary(index, "tensors.reshape", nodes)
    if part is None or part.op != "tensors.slice":
        return None
    ids = nodes[part.inputs[0]]
    if (not isinstance(ids.type, TensorType) or ids.type.rank != 2
            or ids.type.dtype not in {DType.INT32, DType.INT64}
            or not all(dim.is_fixed for dim in ids.type.shape) or ids.type.shape[0].fixed_value != 1):
        return None
    ranges = Slice.ranges(ids.type, part.attrs)
    if len(ranges) != 1 or ranges[0][0] != 1 or len(ranges[0][1]) != 1 or ranges[0][1].step != 1:
        return None
    return (value.id, ids.id, gate_bank.id, up_bank.id), encoding, ranges[0][1][0]


def _call(definition, id, operands, attrs, metadata):
    call = definition.prepare(operands, attrs)
    return Node(id, definition.op_name, tuple(node.id for node in call.inputs),
                call.result_type, effect=call.effect, attrs=call.attrs, metadata=metadata)


def fuse_routed_bank_gate_up(module: IRModule, *, admit=None, cooperative: bool = False) -> IRModule:
    """Fuse only complete route groups with the same activation, IDs and banks."""
    nodes = module.node_map
    insertions = {}
    replacements = {}
    removed = set()
    for function in module.functions:
        groups = defaultdict(list)
        body = function_nodes(module, function)
        concats = {}
        for node in body:
            if node.op == "math.mul" and (match := _route(node, nodes)) is not None:
                operands, encoding, route = match
                groups[operands, encoding].append((node, route))
            elif node.op == "tensors.concat" and node.attrs["axis"] == 0:
                concats.setdefault(node.inputs, node)
        for (operand_ids, encoding), group in groups.items():
            if any(node.id in replacements for node, _ in group):
                continue
            operands = tuple(nodes[value] for value in operand_ids)
            count = operands[1].type.shape[1].fixed_value
            if count > operands[2].type.shape[0].fixed_value or sorted(route for _, route in group) != list(range(count)):
                continue
            width = operands[0].type.shape[1].fixed_value
            rows = operands[2].type.shape[1].fixed_value
            if admit is None:
                if encoding == "IQ4_XS" and rows % 8:
                    continue
            elif not admit(encoding, count, width, rows):
                continue
            first = group[0][0]
            route_ids = tuple(node.id for node, _ in sorted(group, key=lambda entry: entry[1]))
            concat = concats.get(route_ids)
            fused_id = concat.id if concat is not None else f"{first.id}.routed_bank_gate_up"
            attrs = {"weight_encoding": encoding, "activation_quantization": TARGET_QUANTIZATION[encoding]}
            metadata = {} if concat is None else dict(concat.metadata)
            if not cooperative:
                metadata = {**metadata, "execution_mesh": "*", "kernel_program_kind": "ordinary"}
            fused = _call(RoutedBankGateUp, fused_id, operands, attrs, metadata)
            insertions[first.id] = fused
            if concat is not None:
                removed.add(concat.id)
            for node, route in group:
                replacement = _call(Slice, node.id, (fused,), {"starts": (route,), "ends": (route + 1,)},
                                    node.metadata)
                replacements[node.id] = replacement
    if not replacements:
        return module
    updated = []
    for node in module.nodes:
        if node.id in removed:
            continue
        if node.id in insertions:
            updated.append(insertions[node.id])
        updated.append(replacements.get(node.id, node))
    return DataflowRewriter(()).rewrite(replace(module, nodes=tuple(updated)))
