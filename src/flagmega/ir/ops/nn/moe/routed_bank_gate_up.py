# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One-token SwiGLU over selected native expert rows."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, DistributedType, SBP, tensor_type
from flagmega.ir.ops.core import OpCostFactors, OpDefinition, _local_cost_type, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.math._block_scaled import ggml_q8_1_dequantize
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements, native_linear
from flagmega.ir.ops.nn.moe._sparse_experts import role_axes
from flagmega.ir.type_pattern import has_rank, is_tensor


ACTIVATION_QUANTIZATION = {"IQ4_XS": "ggml_q8_1_fp32", "Q4_0": "none", "Q4_K": "ggml_q8_1"}


@op_definition("nn.routed_bank_gate_up", namespace="nn", functional_name="routed_bank_gate_up")
class RoutedBankGateUp(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    gate_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    up_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    activation = attribute_parameter(default="silu")
    output_dtype = attribute_parameter(default="float32")
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        mode = ACTIVATION_QUANTIZATION.get(attrs["weight_encoding"])
        if (mode is None or attrs["activation_quantization"] != mode
                or attrs["activation"] != "silu" or attrs["output_dtype"] != "float32"):
            raise IRSchemaError("Routed gate/up requires a supported native encoding, its activation mode, SiLU and FP32 output.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value, ids, gate, up = map(tensor_of, types)
        tensors = (value, ids, gate, up)
        if not all(dim.is_fixed and dim.fixed_value > 0 for tensor in tensors for dim in tensor.shape):
            raise IRSchemaError("Routed gate/up requires positive static extents.")
        token, width = (dim.fixed_value for dim in value.shape)
        index_token, routes = (dim.fixed_value for dim in ids.shape)
        experts, rows, row_bytes = (dim.fixed_value for dim in gate.shape)
        encoding = attrs["weight_encoding"]
        block = block_elements(encoding)
        if (token != 1 or index_token != 1 or routes > experts
                or value.dtype != DType.FLOAT32 or ids.dtype not in {DType.INT32, DType.INT64}
                or gate.dtype != DType.UINT8 or gate != up
                or width % block or row_bytes != width // block * BLOCK_BYTES[encoding]):
            raise IRSchemaError("Routed gate/up requires one FP32 token, integer route IDs and matching native banks.")
        result = tensor_type("float32", (routes, rows))
        placement = placement_of(*types)
        if placement is None:
            return result
        value_type, ids_type, gate_type, up_type = types
        if not all(isinstance(value, DistributedType) and value.partial is None and value.exclusive is None
                   for value in types):
            raise IRSchemaError("Routed gate/up requires complete colocated input shards.")
        broad = SBP.broadcast()
        route, feature = ids_type.axis_policies[1], gate_type.axis_policies[1]
        role_axes(route, feature)
        if (not all_broadcast(value_type) or ids_type.axis_policies[0] != broad
                or gate_type.axis_policies != (broad, feature, broad)
                or up_type.axis_policies != gate_type.axis_policies):
            raise IRSchemaError("Routed gate/up requires matching intermediate feature and route owners.")
        return DistributedType(result, (route, feature), placement)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        value, ids, gate, _ = (_local_cost_type(node.type) for node in inputs)
        routes, features = (dim.value for dim in _local_cost_type(return_type).shape)
        k, row_bytes = value.shape[1].value, gate.shape[2].value
        activation, indices = tensor_nbytes(value), tensor_nbytes(ids)
        output = tensor_nbytes(_local_cost_type(return_type))
        if None in (routes, features, k, row_bytes, activation, indices, output):
            return None
        return OpCostFactors(
            dp4a_mac_operations=2 * routes * features * k,
            elementwise_operations=5 * routes * features,
            chip_global_memory_load_bytes=2 * routes * features * row_bytes + activation + indices,
            chip_global_memory_store_bytes=output,
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, ids, gate, up = arguments
        torch = context.torch
        mode = node.attrs["activation_quantization"]
        if mode in ("ggml_q8_1_fp32", "ggml_q8_1"):
            value = ggml_q8_1_dequantize(value, fp32=(mode == "ggml_q8_1_fp32"))
        encoding = node.attrs["weight_encoding"]
        chosen = ids.reshape(-1).long()
        rows = gate.shape[1]
        gate, up = (native_linear(value, bank.index_select(0, chosen).flatten(0, 1), encoding).reshape(-1, rows)
                    for bank in (gate, up))
        return torch.nn.functional.silu(gate) * up
