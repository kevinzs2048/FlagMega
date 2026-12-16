# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Fuse a complete ordered expert down-projection reduction."""

from dataclasses import replace

from flagmega.ir import DType, IRModule, Node, TensorType, verify_module
from flagmega.ir.ops.math._quantized import block_elements
from flagmega.ir.ops.nn.moe.routed_bank_down import ACTIVATION_QUANTIZATION, RoutedBankDown
from flagmega.ir.ops.tensors.concat import Concat
from flagmega.ir.ops.tensors.slice import Slice
from flagmega.passes.functions.graph import function_nodes
from flagmega.rules.rewriter import DataflowRewriter


_SOURCE_QUANTIZATION = {"IQ4_XS": "ggml_q8_1_fp32", "Q5_K": "ggml_q8_1_ds4", "Q4_0": "dynamic_fp8"}


def _unwrap(node, op, nodes):
    return nodes[node.inputs[0]] if node.op == op and len(node.inputs) == 1 else None


def _slice_source(node, axis, index, nodes):
    source = _unwrap(node, "tensors.slice", nodes)
    if source is None or not isinstance(source.type, TensorType):
        return None
    if Slice.ranges(source.type, node.attrs) == ((axis, range(index, index + 1)),):
        return source
    return None


def _projection(node, nodes):
    attrs = node.attrs
    encoding = attrs.get("weight_encoding")
    mode = _SOURCE_QUANTIZATION.get(encoding)
    if (node.op != "math.block_scaled_matmul" or len(node.inputs) != 3 or mode is None
            or attrs.get("activation_quantization", "dynamic_fp8") != mode or attrs.get("output_data_type") != "float32"
            or (attrs.get("weight_block_n"), attrs.get("weight_block_k")) != (1, block_elements(encoding))
            or any(attrs.get(key) for key in ("pre_ops", "post_ops", "output_lanes", "weight_dequant_dtype"))):
        return None
    value, matrix, _ = map(nodes.__getitem__, node.inputs)
    lookup = _unwrap(matrix, "tensors.reshape", nodes)
    if (lookup is None or lookup.op != "nn.embedding" or lookup.attrs.get("padding_idx") is not None
            or lookup.attrs.get("weight_encoding")):
        return None
    index, flat = map(nodes.__getitem__, lookup.inputs)
    index_slice = _unwrap(index, "tensors.reshape", nodes)
    bank = _unwrap(flat, "tensors.reshape", nodes)
    if (index_slice is None or bank is None or not isinstance(bank.type, TensorType)
            or bank.type.rank != 3 or bank.type.shape[1:] != matrix.type.shape):
        return None
    return value, index_slice, bank, encoding


def _term(node, route, nodes):
    if node.op != "math.mul":
        return None
    lhs, rhs = map(nodes.__getitem__, node.inputs)
    projection, broadcast = (lhs, rhs) if lhs.op == "math.block_scaled_matmul" else (rhs, lhs)
    match = _projection(projection, nodes)
    score_slice = _unwrap(broadcast, "tensors.broadcast_to", nodes)
    if match is None or score_slice is None:
        return None
    value, index, bank, encoding = match
    score_slice = _unwrap(score_slice, "tensors.reshape", nodes) or score_slice
    ids = _slice_source(index, 1, route, nodes)
    scores = _slice_source(score_slice, 1, route, nodes)
    if ids is None or scores is None:
        return None
    return value, ids, bank, scores, encoding


def _match(node, nodes):
    terms = []
    while node.op == "math.add":
        node, term = map(nodes.__getitem__, node.inputs)
        terms.append(term)
    first = _term(node, 0, nodes)
    if first is None:
        return None
    ids_type = first[1].type
    if (ids_type.rank != 2 or ids_type.dtype not in (DType.INT32, DType.INT64)
            or not all(dim.is_fixed for dim in ids_type.shape)):
        return None
    tokens, route_count = (dim.fixed_value for dim in ids_type.shape)
    if tokens != 1 or route_count < 2 or len(terms) + 1 != route_count:
        return None
    routes = [first, *(_term(term, route, nodes) for route, term in enumerate(reversed(terms), 1))]
    if any(route is None for route in routes):
        return None
    values, ids, banks, scores, encodings = zip(*routes, strict=True)
    if any(len(set(items)) != 1 for items in (encodings, *(tuple(node.id for node in item) for item in (ids, banks, scores)))):
        return None
    if (not all(dim.is_fixed for node in (values[0], ids[0], banks[0], scores[0]) for dim in node.type.shape)
            or scores[0].type.shape != ids[0].type.shape or scores[0].type.dtype != DType.FLOAT32
            or values[0].type.dtype != DType.FLOAT32 or values[0].type.rank != 2
            or values[0].type.shape[0].fixed_value != 1
            or values[0].type.shape[1].fixed_value % block_elements(encodings[0])
            or route_count > banks[0].type.shape[0].fixed_value
            or any(value.type != values[0].type for value in values)):
        return None
    return values, ids[0], banks[0], scores[0], encodings[0]


def _call(definition, id, inputs, attrs, metadata):
    call = definition.prepare(inputs, attrs)
    return Node(id, definition.op_name, tuple(node.id for node in call.inputs),
                call.result_type, effect=call.effect, attrs=call.attrs, metadata=metadata)


def fuse_routed_bank_down(module: IRModule, *, admit=None, cooperative: bool = False) -> IRModule:
    """Reuse a common routed activation or concatenate the independent routes."""
    nodes = module.node_map
    replacements = {}
    for function in module.functions:
        for node in function_nodes(module, function):
            if node.op != "math.add" or (match := _match(node, nodes)) is None:
                continue
            values, ids, bank, scores, encoding = match
            if admit is not None and not admit(
                    encoding, len(values), values[0].type.shape[1].fixed_value, bank.type.shape[1].fixed_value):
                continue
            common = _slice_source(values[0], 0, 0, nodes)
            inserted = ()
            if (common is not None and common.type.shape[0].is_fixed
                    and common.type.shape[0].fixed_value == len(values)
                    and all(_slice_source(value, 0, i, nodes) is common for i, value in enumerate(values))):
                value = common
            else:
                value = _call(Concat, f"{node.id}.routed_activations", values, {"axis": 0}, {})
                inserted = (value,)
            meta = dict(node.metadata) if cooperative else {**node.metadata, "execution_mesh": "*", "kernel_program_kind": "ordinary"}
            down = _call(
                RoutedBankDown, node.id, (value, ids, bank, scores),
                {"weight_encoding": encoding, "activation_quantization": ACTIVATION_QUANTIZATION[encoding]},
                meta,
            )
            replacements[node.id] = (*inserted, down)
    if not replacements:
        return module
    updated = tuple(rewritten for node in module.nodes for rewritten in replacements.get(node.id, (node,)))
    return verify_module(DataflowRewriter(()).rewrite(replace(module, nodes=updated)))
