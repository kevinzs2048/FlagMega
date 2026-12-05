# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Typed inputs, outputs and memory effects of the r000 native program cuts."""

from flagmega.errors import IRSchemaError
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.distributed_inference import all_broadcast, broadcast_ir_type, tensor_of
from flagmega.ir.model import DType, DistributedType, NoneType, logical_type, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.type_pattern import has_rank, is_none, is_tensor


PACKET_PROFILE = "llama-cuda-q8_1-input-sum/v1"
STAGE_SLOT_BYTES = 1_974_272
ENCODING_IDS = {"IQ3_S": 21, "IQ4_XS": 23, "Q6_K": 14}
BLOCK_BYTES = {"IQ3_S": 110, "IQ4_XS": 136, "Q6_K": 210}
STAGE_SHAPE = (8 * STAGE_SLOT_BYTES,)


def layer_formats(layer_id):
    if type(layer_id) is not int or not 0 <= layer_id < 40:
        raise IRSchemaError("Routed experts require a trunk layer ID in [0, 40).")
    return ("IQ4_XS" if layer_id == 39 else "IQ3_S",
            "Q6_K" if layer_id in (34, 38, 39) else "IQ4_XS")


def expert_extent(layer_id):
    gate_up, down = layer_formats(layer_id)
    return 2 * 512 * 8 * BLOCK_BYTES[gate_up] + 2048 * 2 * BLOCK_BYTES[down]


# An arena shape of None denotes a nonempty flat byte root. Its mapped/device
# ownership and extent relative to the descriptor are verified by the bank loader.
IDS = (DType.INT32, (1, 8), 4)
LAYERS = (DType.INT64, (40, 18), 8)
OFFSETS = (DType.INT64, (40, 256, 2), 8)
ARENA = (DType.UINT8, None, 128)
STAGE = (DType.UINT8, STAGE_SHAPE, 128)
HIDDEN_Q8 = (DType.UINT8, (1, 64, 36), 4)
ROUTE_Q8 = (DType.UINT8, (8, 16, 36), 4)
GATE_UP = (DType.FLOAT32, (2, 8, 512), 4)
PARTS = (DType.FLOAT32, (8, 2048), 4)


class _RoutedStage(OpDefinition):
    supports_broadcast_lifting = False
    const_evaluable = False
    result_memory_effects = (MemoryEffect.CHIP_WRITE,)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        if "layer_id" in attrs:
            gate_up, down = layer_formats(attrs["layer_id"])
            for role, expected in (("gate", gate_up), ("up", gate_up), ("down", down)):
                name = f"{role}_weight_encoding"
                if name in attrs and attrs[name] != expected:
                    raise IRSchemaError(f"{cls.op_name} requires {name}={expected} for this trunk layer.")
        return attrs

    @classmethod
    def infer_type(cls, inputs, attrs):
        placement = None
        types = tuple(node.type for node in inputs)
        if any(isinstance(value, DistributedType) for value in types):
            placement = next(value.placement for value in types if isinstance(value, DistributedType))
            if (any(count != 1 for count in placement.hierarchy)
                    or not all(isinstance(value, DistributedType) and value.placement == placement
                               and all_broadcast(value) for value in types)):
                raise IRSchemaError(f"{cls.op_name} requires one complete buffer owner.")
        for parameter, (dtype, shape, _) in zip(cls.input_parameters, cls.operands, strict=True):
            value = logical_type(parameter.type_of(inputs))
            if shape is None:
                if (getattr(value, "rank", None) != 1 or not value.shape[0].is_fixed
                        or value.shape[0].fixed_value <= 0):
                    raise IRSchemaError(f"{cls.op_name} requires a nonempty static byte arena for {parameter.name}.")
                shape = value.shape
            if value != tensor_type(dtype, shape):
                raise IRSchemaError(f"{cls.op_name} requires contiguous scalar {dtype.value}{shape} for {parameter.name}.")
        result = tensor_type(*cls.result_spec[:2])
        return broadcast_ir_type(result, placement) if placement is not None else result

    @classmethod
    def evaluate(cls, node, arguments, context):
        from flagmega.evaluator.routed_experts import evaluate
        return evaluate(node, arguments, context)


def _read():
    return input_parameter(is_tensor(), memory_effect=MemoryEffect.CHIP_READ)


@op_definition("nn.routed_experts_hidden_q8", namespace="nn", functional_name="routed_experts_hidden_q8")
class RoutedExpertsHiddenQ8(_RoutedStage):
    hidden = _read()
    operands = ((DType.FLOAT32, (1, 2048), 4),)
    result_spec = HIDDEN_Q8


@op_definition("nn.routed_experts_gather", namespace="nn", functional_name="routed_experts_gather")
class RoutedExpertsGather(_RoutedStage):
    cold_mapped_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    layer_id = attribute_parameter()
    operands = (ARENA, LAYERS, OFFSETS, IDS)
    result_spec = STAGE


@op_definition("nn.routed_experts_gate_up", namespace="nn", functional_name="routed_experts_gate_up")
class RoutedExpertsGateUp(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    packets = _read()
    # The loader verifies the 512 little-endian words against the pinned digest.
    iq3s_grid = _read()
    layer_id = attribute_parameter()
    gate_weight_encoding = attribute_parameter()
    up_weight_encoding = attribute_parameter()
    operands = (ARENA, STAGE, LAYERS, OFFSETS, IDS, HIDDEN_Q8, (DType.INT32, (512,), 4))
    result_spec = GATE_UP


@op_definition("nn.routed_experts_swiglu_q8", namespace="nn", functional_name="routed_experts_swiglu_q8")
class RoutedExpertsSwiGLUQ8(_RoutedStage):
    gate_up = _read()
    operands = (GATE_UP,)
    result_spec = ROUTE_Q8


@op_definition("nn.routed_experts_down", namespace="nn", functional_name="routed_experts_down")
class RoutedExpertsDown(_RoutedStage):
    resident_base = _read()
    stage_base = _read()
    layer_desc = _read()
    expert_offsets = _read()
    ids = _read()
    packets = _read()
    layer_id = attribute_parameter()
    down_weight_encoding = attribute_parameter()
    operands = (ARENA, STAGE, LAYERS, OFFSETS, IDS, ROUTE_Q8)
    result_spec = PARTS


@op_definition("nn.routed_experts_combine", namespace="nn", functional_name="routed_experts_combine")
class RoutedExpertsCombine(_RoutedStage):
    parts = _read()
    scores = _read()
    operands = (PARTS, (DType.FLOAT32, (1, 8), 4))
    result_spec = (DType.FLOAT32, (1, 2048), 4)


ROUTED_STAGES = {
    stage.op_name: stage for stage in (
        RoutedExpertsHiddenQ8, RoutedExpertsGather, RoutedExpertsGateUp,
        RoutedExpertsSwiGLUQ8, RoutedExpertsDown, RoutedExpertsCombine,
    )
}

_ROUTED_ENCODINGS = ("Q4_K", "Q5_K", "Q6_K", "Q8_0")


@op_definition("nn.routed_experts", namespace="nn", functional_name="routed_experts", display_name="NN.RoutedExperts")
class RoutedExperts(OpDefinition):
    """Top-k routed experts over native GGUF expert stacks (Qwen3.5/3.6 & MiniCPM5 MoE)."""

    supports_broadcast_lifting = False
    value = input_parameter(is_tensor() & has_rank(2))
    router_weight = input_parameter(is_tensor() & has_rank(2))
    gate_weight = input_parameter(is_tensor() & has_rank(3))
    up_weight = input_parameter(is_tensor() & has_rank(3))
    down_weight = input_parameter(is_tensor() & has_rank(3))
    shared = input_parameter(is_tensor() & has_rank(2))
    shared_gate_weight = input_parameter((is_tensor() & has_rank(1)) | is_none())
    router_bias = input_parameter((is_tensor() & has_rank(1)) | is_none())
    top_k = attribute_parameter()
    intermediate_size = attribute_parameter()
    gate_encoding = attribute_parameter()
    up_encoding = attribute_parameter()
    down_encoding = attribute_parameter()
    activation_quantization = attribute_parameter(default=None)
    normalize = attribute_parameter(default=True)
    scoring = attribute_parameter(default="softmax")
    scaling = attribute_parameter(default=1.0)

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        for name in ("top_k", "intermediate_size"):
            if isinstance(attrs[name], bool) or not isinstance(attrs[name], int) or attrs[name] <= 0:
                raise IRSchemaError(f"RoutedExperts {name} must be a positive integer.")
        for name in ("gate_encoding", "up_encoding", "down_encoding"):
            if attrs[name] not in _ROUTED_ENCODINGS:
                raise IRSchemaError(f"RoutedExperts {name} must be one of {_ROUTED_ENCODINGS}.")
        if attrs["activation_quantization"] not in (None, "int16_block32", "int8_block32"):
            raise IRSchemaError("RoutedExperts activation_quantization must be None, int16_block32 or int8_block32.")
        if attrs["scoring"] not in ("softmax", "sigmoid"):
            raise IRSchemaError("RoutedExperts scoring must be 'softmax' or 'sigmoid'.")
        scaling = attrs["scaling"]
        if isinstance(scaling, bool) or not isinstance(scaling, (int, float)) or not scaling > 0:
            raise IRSchemaError("RoutedExperts scaling must be a positive finite number.")
        attrs["scaling"] = float(scaling)
        attrs["normalize"] = bool(attrs["normalize"])
        return attrs

    @classmethod
    def ir_attrs(cls, attrs):
        return {
            key: value for key, value in attrs.items()
            if not (key == "scoring" and value == "softmax")
            and not (key == "scaling" and value == 1.0)
        }

    @classmethod
    def infer_type(cls, inputs, attrs):
        source = cls.value.type_of(inputs)
        value, router = tensor_of(source), tensor_of(cls.router_weight.type_of(inputs))
        shared = tensor_of(cls.shared.type_of(inputs))
        shared_gate_type = cls.shared_gate_weight.type_of(inputs)
        shared_gate = None if isinstance(shared_gate_type, NoneType) else tensor_of(shared_gate_type)
        router_bias_type = cls.router_bias.type_of(inputs)
        router_bias = None if isinstance(router_bias_type, NoneType) else tensor_of(router_bias_type)
        gate, up, down = (tensor_of(p.type_of(inputs)) for p in (cls.gate_weight, cls.up_weight, cls.down_weight))
        if value.dtype not in {DType.BFLOAT16, DType.FLOAT32} or router.dtype != DType.FLOAT32 \
                or (shared_gate is not None and shared_gate.dtype != DType.FLOAT32) \
                or (router_bias is not None and router_bias.dtype != DType.FLOAT32) \
                or shared.dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("RoutedExperts requires BF16/FP32 values and FP32 router/bias/shared-gate weights.")
        if router.shape[1] != value.shape[1] or shared.shape != value.shape \
                or (shared_gate is not None and shared_gate.shape[0] != value.shape[1]):
            raise IRSchemaError("RoutedExperts router, shared output and shared gate must match the hidden size.")
        if any(w.dtype != DType.UINT8 for w in (gate, up, down)):
            raise IRSchemaError("RoutedExperts expert stacks are native UINT8 GGUF rows.")
        experts = router.shape[0]
        if router_bias is not None and router_bias.shape[0] != experts:
            raise IRSchemaError("RoutedExperts router_bias must match the router's expert count.")
        if not all(w.shape[0] == experts for w in (gate, up, down)) or gate.shape[:2] != up.shape[:2]:
            raise IRSchemaError("RoutedExperts expert stacks must agree with the router's expert count.")
        if not (experts.is_fixed and attrs["top_k"] <= experts.fixed_value):
            raise IRSchemaError("RoutedExperts top_k must not exceed the expert count.")
        if gate.shape[1].fixed_value != attrs["intermediate_size"] or down.shape[1] != value.shape[1]:
            raise IRSchemaError("RoutedExperts gate/up rows are the intermediate size, down rows the hidden size.")
        result = tensor_type(DType.FLOAT32, value.shape)
        if isinstance(source, DistributedType):
            return DistributedType(result, source.axis_policies, source.placement)
        return result

    @classmethod
    def evaluate(cls, node, arguments, context):
        import torch
        from flagmega.ir.ops.math._block_scaled import block_scaled_linear
        attrs = node.attrs
        value = cls.value.read(arguments)
        logits = value.float() @ cls.router_weight.read(arguments).float().T
        shared = cls.shared.read(arguments).float()
        shared_gate_w = cls.shared_gate_weight.read(arguments)
        shared_gate = None if shared_gate_w is None else torch.sigmoid(value.float() @ shared_gate_w.float())
        router_bias_w = cls.router_bias.read(arguments)
        stacks = {name: getattr(cls, name + "_weight").read(arguments) for name in ("gate", "up", "down")}
        hidden, inter, top_k = value.shape[1], attrs["intermediate_size"], attrs["top_k"]
        quant = {} if attrs["activation_quantization"] is None else {"activation_quantization": attrs["activation_quantization"]}
        scoring = attrs.get("scoring", "softmax")
        scaling = float(attrs.get("scaling", 1.0))

        def project(x, name, expert, n, k):
            scale = torch.ones(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32)
            return block_scaled_linear(x[None, :], stacks[name][expert], scale, block_n=128, block_k=128,
                                       output_dtype=torch.float32, weight_encoding=attrs[name + "_encoding"],
                                       **quant)[0]

        result = torch.zeros((value.shape[0], hidden), dtype=torch.float32)
        probabilities = torch.sigmoid(logits) if scoring == "sigmoid" else logits.softmax(dim=-1)
        selection = probabilities + router_bias_w.float() if router_bias_w is not None else probabilities
        for t in range(value.shape[0]):
            _, ids = selection[t].topk(top_k)
            weights = probabilities[t, ids]
            if attrs["normalize"]:
                denom = weights.sum().clamp(min=6.103515625e-5) if scoring == "sigmoid" else weights.sum()
                weights = weights / denom
            if scaling != 1.0:
                weights = weights * scaling
            x = value[t]
            for weight, expert in zip(weights.tolist(), ids.tolist()):
                gate = project(x, "gate", expert, inter, hidden)
                up = project(x, "up", expert, inter, hidden)
                activation = gate * torch.sigmoid(gate) * up
                result[t] += weight * project(activation, "down", expert, hidden, inter)
            result[t] += shared[t] if shared_gate is None else (shared_gate[t] * shared[t])
        return result

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("routed-experts", "top-k"))
