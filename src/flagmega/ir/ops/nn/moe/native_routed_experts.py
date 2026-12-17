# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Top-k routed experts over native GGUF expert stacks, as one operator.

The staged ``nn.routed_experts_*`` operators of ``routed_experts.py`` split this work for a tiered
GPU/host bank. A target that keeps every expert mapped (Hexagon) runs it as one kernel."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DType, DistributedType, NoneType, tensor_type
from flagmega.ir.ops.core import OpCost, OpDefinition, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.type_pattern import has_rank, is_none, is_tensor

_ROUTED_ENCODINGS = ("Q4_K", "Q5_K", "Q6_K", "Q8_0")


@op_definition("nn.routed_experts", namespace="nn", functional_name="routed_experts", display_name="NN.RoutedExperts")
class RoutedExperts(OpDefinition):
    """Top-k routed experts over native GGUF expert stacks, plus the shared expert."""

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
