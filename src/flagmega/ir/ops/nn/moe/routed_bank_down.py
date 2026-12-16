# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Selected native expert down projections followed by ordered weighted reduction."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import placement_of, tensor_of
from flagmega.ir.distributed_type import SBPSplit
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DType, DistributedType, SBP, tensor_type
from flagmega.ir.ops.core import OpCostFactors, OpDefinition, _local_cost_type, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.math._block_scaled import block_scaled_linear
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements
from flagmega.ir.type_pattern import has_rank, is_tensor


ACTIVATION_QUANTIZATION = {
    "IQ4_XS": "ggml_q8_1_fp32",
    "Q5_K": "ggml_q8_1_ds4",
    "Q4_0": "none",
    "Q4_K": "ggml_q8_1",
    "Q6_K": "ggml_q8_1",
}


@op_definition("nn.routed_bank_down", namespace="nn", functional_name="routed_bank_down")
class RoutedBankDown(OpDefinition):
    value = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_ids = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    down_weight = input_parameter(is_tensor() & has_rank(3), memory_effect=MemoryEffect.CHIP_READ)
    router_expert_weights = input_parameter(is_tensor() & has_rank(2), memory_effect=MemoryEffect.CHIP_READ)
    weight_encoding = attribute_parameter(default="IQ4_XS")
    activation_quantization = attribute_parameter(default="ggml_q8_1_fp32")
    output_dtype = attribute_parameter(default="float32")
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)
    supports_broadcast_lifting = False
    const_evaluable = False

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        mode = ACTIVATION_QUANTIZATION.get(attrs["weight_encoding"])
        if mode is None or mode != attrs["activation_quantization"] or attrs["output_dtype"] != "float32":
            raise IRSchemaError("Routed down requires a supported native encoding, its activation mode and FP32 output.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        types = tuple(node.type for node in inputs)
        value, ids, bank, scores = map(tensor_of, types)
        if not all(dim.is_fixed and dim.fixed_value > 0 for tensor in (value, ids, bank, scores) for dim in tensor.shape):
            raise IRSchemaError("Routed down requires positive static extents.")
        routes, width = (dim.fixed_value for dim in value.shape)
        experts, rows, row_bytes = (dim.fixed_value for dim in bank.shape)
        encoding = attrs["weight_encoding"]
        block = block_elements(encoding)
        if (value.dtype != DType.FLOAT32 or ids.dtype not in {DType.INT32, DType.INT64}
                or ids.shape != tensor_type(ids.dtype, (1, routes)).shape
                or scores.dtype != DType.FLOAT32 or scores.shape != ids.shape
                or bank.dtype != DType.UINT8 or routes > experts or width % block
                or row_bytes != width // block * BLOCK_BYTES[encoding]):
            raise IRSchemaError("Routed down requires FP32 activations and scores, integer route IDs, and a matching byte bank.")
        result = tensor_type("float32", (1, rows))
        placement = placement_of(*types)
        if placement is None:
            return result
        value_type, ids_type, bank_type, scores_type = types
        if not all(isinstance(value, DistributedType) and value.partial is None and value.exclusive is None
                   for value in types):
            raise IRSchemaError("Routed down requires complete colocated input shards.")
        broad = SBP.broadcast()
        # Complete each K projection before weighting it, then add routes in order.
        feature = bank_type.axis_policies[1]
        if ((feature != broad and not isinstance(feature, SBPSplit))
                or value_type.axis_policies != (broad, broad) or ids_type.axis_policies != (broad, broad)
                or scores_type.axis_policies != (broad, broad)
                or bank_type.axis_policies != (broad, feature, broad)):
            raise IRSchemaError("Routed down requires replicated routes and K for its ordered weighted reduction.")
        return DistributedType(result, (broad, feature), placement)

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        value, ids, bank, scores = (_local_cost_type(node.type) for node in inputs)
        routes, k = (dim.value for dim in value.shape)
        features, row_bytes = (dim.value for dim in bank.shape[1:])
        reads = tuple(tensor_nbytes(tensor) for tensor in (value, ids, scores))
        output = tensor_nbytes(_local_cost_type(return_type))
        if None in (routes, k, features, row_bytes, *reads, output):
            return None
        return OpCostFactors(
            dp4a_mac_operations=routes * features * k,
            elementwise_operations=(routes + max(routes - 1, 0)) * features,
            chip_global_memory_load_bytes=routes * features * row_bytes + sum(reads),
            chip_global_memory_store_bytes=output,
        )

    @classmethod
    def evaluate(cls, node, arguments, context):
        value, ids, bank, scores = arguments
        torch = context.torch
        selected = bank.index_select(0, ids.reshape(-1).long())
        encoding = node.attrs["weight_encoding"]
        block = block_elements(encoding)
        mode = node.attrs["activation_quantization"]
        scale = value.new_ones((bank.shape[1], value.shape[1] // block))
        result = None
        for activation, weight, score in zip(value.split(1), selected, scores[0], strict=True):
            down = block_scaled_linear(
                activation, weight, scale, block_n=1, block_k=block, output_dtype=torch.float32,
                weight_encoding=encoding, activation_quantization="dynamic_fp8" if mode == "none" else mode,
            )
            weighted = down * score
            result = weighted if result is None else result + weighted
        return result
