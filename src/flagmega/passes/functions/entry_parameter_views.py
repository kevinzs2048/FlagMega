# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Entry parameters consumed through a byte-preserving pack.

An entry parameter arrives as the caller's contiguous logical tensor. When
AutoPacking packs only its innermost axis, by lanes that divide that extent,
the packed tensor has exactly the parameter's bytes: the pack is a typed view
(``tensors.bitcast``), not a runtime layout adapter. This is the input-side
counterpart of the ``vector_reinterpret`` view an entry result already gets,
and it lets a pipelined model part take the previous part's hidden state as
its input without a copy.
"""

from __future__ import annotations

from dataclasses import replace

from flagmega.ir import IRModule, TensorType, verify_module
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.ops.core import get_definition
from flagmega.ir.types import VectorType, data_type_to_data


def _innermost_pack_view(node, source_type):
    if not isinstance(source_type, TensorType) or isinstance(source_type.dtype, VectorType):
        return None
    rank = len(source_type.shape)
    lanes = node.attrs.get("lanes")
    axes = node.attrs.get("axes")
    axes = (node.attrs.get("axis", -1),) if axes is None else tuple(axes)
    if rank == 0 or lanes is None or len(lanes) != 1 or len(axes) != 1:
        return None
    if int(axes[0]) % rank != rank - 1:
        return None
    extent = source_type.shape[-1]
    if not extent.is_fixed or int(extent.fixed_value) % int(lanes[0]):
        return None
    packed = tensor_of(node.type)
    attrs = {"dtype": data_type_to_data(packed.dtype)}
    bitcast = get_definition("tensors.bitcast")
    if bitcast.infer_type((_Typed(source_type),), bitcast.normalize_attrs(attrs)) != node.type:
        return None
    return attrs


class _Typed:
    """The minimal input shape ``infer_type`` reads: a node's type."""

    def __init__(self, value_type):
        self.type = value_type


def view_entry_parameter_packs(module: IRModule) -> IRModule:
    """Replace byte-preserving packs of entry parameters with bitcast views."""

    entry = module.function_map[module.entry]
    parameters = set(entry.parameters)
    types = {node.id: node.type for node in module.nodes}
    nodes, changed = [], False
    for node in module.nodes:
        if node.op == "tensors.pack" and len(node.inputs) == 1 and node.inputs[0] in parameters:
            attrs = _innermost_pack_view(node, types[node.inputs[0]])
            if attrs is not None:
                node = replace(node, op="tensors.bitcast", attrs=attrs,
                               metadata={**node.metadata, "entry_layout": "packed_parameter_view"})
                changed = True
        nodes.append(node)
    return verify_module(replace(module, nodes=tuple(nodes))) if changed else module


__all__ = ["view_entry_parameter_packs"]
