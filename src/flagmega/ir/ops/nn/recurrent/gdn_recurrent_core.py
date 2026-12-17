# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""State update and gated-value stage of decomposed Gated DeltaNet."""

import math
from typing import Mapping, Sequence

from flagmega.ir.ops.core import OpCostFactors, _local_cost_type, tensor_nbytes
from flagmega.ir.ops.nn.recurrent.gdn_convolution import _has_replicated_physical_blocks, gdn_partial_work
from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.distributed_inference import all_broadcast, placement_of, tensor_of
from flagmega.ir.distributed_type import SBPBroadCast, SBPSplit
from flagmega.ir.memory_effect import MemoryEffect
from flagmega.ir.model import DistributedType, Effect, IRType, Node, SBP, TupleType, effect, tensor_type
from flagmega.ir.ops.core import (
    OpCost,
    OpDefinition,
    attribute_parameter,
    input_parameter,
    op_definition,
    variadic_input_parameter,
)
from flagmega.ir.ops.nn.recurrent._gdn_state import GatedDeltaNetState
from flagmega.ir.type_pattern import has_rank, is_ref, is_tensor
from flagmega.ir.ops.math._quantized import matrix_width


RETIRED_NATIVE_MODEL_REQUEST = "r004_native_model_request"


@op_definition(
    "nn.gdn_recurrent_core",
    namespace="nn",
    functional_name="gated_delta_net_recurrent_core",
    display_name="NN.GatedDeltaNetRecurrentCore",
)
class GatedDeltaNetRecurrentCore(OpDefinition):
    """Update recurrent state and produce the local gated value activation."""

    state = input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(recurrent=MemoryEffect.READ_WRITE))
    qkv = input_parameter(is_tensor() & has_rank(2))
    z = input_parameter(is_tensor() & has_rank(2))
    projection_input = input_parameter(is_tensor() & has_rank(2))
    b_weight = input_parameter(is_tensor() & has_rank(2))
    a_weight = input_parameter(is_tensor() & has_rank(2))
    a_log = input_parameter(is_tensor())
    dt_bias = input_parameter(is_tensor())
    norm_weight = input_parameter(is_tensor())
    state_out = variadic_input_parameter(is_ref(), memory_effect=MemoryEffect.for_fields(
        recurrent=MemoryEffect.WRITE))
    num_key_heads = attribute_parameter()
    num_value_heads = attribute_parameter()
    key_head_dim = attribute_parameter()
    value_head_dim = attribute_parameter()
    epsilon = attribute_parameter()
    qk_norm_mode = attribute_parameter(default="clamp")
    qk_norm_epsilon = attribute_parameter(default=1e-12)
    round_normalized_qk = attribute_parameter(default=False)
    round_beta = attribute_parameter(default=True)
    round_core = attribute_parameter(default=False)
    gate_math_mode = attribute_parameter(default="accurate")
    norm_math_mode = attribute_parameter(default="fast")
    output_gate = attribute_parameter(default="silu")
    b_weight_encoding = attribute_parameter(default=None)
    a_weight_encoding = attribute_parameter(default=None)
    # Native activation quantization of the a/b projection input (see
    # math._block_scaled.NATIVE_ACTIVATION_QUANTIZATIONS); None keeps it.
    projection_activation_quantization = attribute_parameter(default=None)
    value_head_order = attribute_parameter(default="grouped")
    packed_projection_q8_1 = attribute_parameter(default=False)
    preprojected_gates = attribute_parameter(default=False)
    phase_plan = attribute_parameter(default=None)

    @classmethod
    def normalize_attrs(cls, attributes: Mapping[str, object]) -> dict[str, object]:
        attrs = super().normalize_attrs(attributes)
        values = {
            "num_key_heads": int(attrs["num_key_heads"]),
            "num_value_heads": int(attrs["num_value_heads"]),
            "key_head_dim": int(attrs["key_head_dim"]),
            "value_head_dim": int(attrs["value_head_dim"]),
            "epsilon": float(attrs["epsilon"]),
            "qk_norm_mode": attrs["qk_norm_mode"],
            "qk_norm_epsilon": float(attrs["qk_norm_epsilon"]),
            "round_normalized_qk": attrs["round_normalized_qk"],
            "round_beta": attrs["round_beta"],
            "round_core": attrs["round_core"],
        }
        if any(values[name] <= 0 for name in ("num_key_heads", "num_value_heads", "key_head_dim", "value_head_dim")):
            raise IRSchemaError("GatedDeltaNetRecurrentCore dimensions must be positive.")
        if values["num_value_heads"] % values["num_key_heads"]:
            raise IRSchemaError("GatedDeltaNetRecurrentCore value heads must divide by key heads.")
        if values["epsilon"] <= 0:
            raise IRSchemaError("GatedDeltaNetRecurrentCore epsilon must be positive.")
        if values["qk_norm_mode"] not in ("clamp", "add"):
            raise IRSchemaError("GatedDeltaNetRecurrentCore qk_norm_mode must be clamp or add.")
        if not math.isfinite(values["qk_norm_epsilon"]) or values["qk_norm_epsilon"] <= 0:
            raise IRSchemaError("GatedDeltaNetRecurrentCore qk_norm_epsilon must be finite and positive.")
        for name in ("round_normalized_qk", "round_beta", "round_core"):
            if not isinstance(values[name], bool):
                raise IRSchemaError(f"GatedDeltaNetRecurrentCore {name} must be boolean.")
        if attrs["gate_math_mode"] not in ("accurate", "fast"):
            raise IRSchemaError("GatedDeltaNetRecurrentCore gate_math_mode must be accurate or fast.")
        if attrs["gate_math_mode"] != "accurate":
            values["gate_math_mode"] = attrs["gate_math_mode"]
        if attrs["norm_math_mode"] not in ("fast", "accurate"):
            raise IRSchemaError("GatedDeltaNetRecurrentCore norm_math_mode must be fast or accurate.")
        if attrs["norm_math_mode"] != "fast":
            values["norm_math_mode"] = attrs["norm_math_mode"]
        if attrs["output_gate"] not in ("silu", "sigmoid"):
            raise IRSchemaError("GDN output_gate must be silu or sigmoid.")
        if attrs["output_gate"] != "silu":
            values["output_gate"] = attrs["output_gate"]
        for name in ("b_weight_encoding", "a_weight_encoding"):
            value = attrs.get(name)
            if value is not None and not isinstance(value, str):
                raise IRSchemaError(f"GatedDeltaNetRecurrentCore {name} must be a string or None.")
            if value is not None:
                values[name] = value
        quantization = attrs.get("projection_activation_quantization")
        if quantization is not None:
            from flagmega.ir.ops.math._block_scaled import NATIVE_ACTIVATION_QUANTIZATIONS
            if (quantization not in NATIVE_ACTIVATION_QUANTIZATIONS
                    or values.get("b_weight_encoding") is None or values.get("a_weight_encoding") is None):
                raise IRSchemaError("GatedDeltaNetRecurrentCore projection_activation_quantization requires "
                                    "native a/b weights and a native activation quantization.")
            values["projection_activation_quantization"] = quantization
        head_order = attrs.get("value_head_order", "grouped")
        if head_order not in ("grouped", "tiled"):
            raise IRSchemaError("GatedDeltaNetRecurrentCore value_head_order must be grouped or tiled.")
        if head_order != "grouped":
            values["value_head_order"] = head_order
        if type(attrs["packed_projection_q8_1"]) is not bool:
            raise IRSchemaError("GDN packed_projection_q8_1 must be a boolean.")
        if attrs["packed_projection_q8_1"]:
            values["packed_projection_q8_1"] = True
        if type(attrs["preprojected_gates"]) is not bool:
            raise IRSchemaError("GDN preprojected_gates must be a boolean.")
        if attrs["preprojected_gates"]:
            if any(key in values for key in ("b_weight_encoding", "a_weight_encoding", "packed_projection_q8_1")):
                raise IRSchemaError("Preprojected GDN gates require unencoded activations.")
            values["preprojected_gates"] = True
        if attrs.get("phase_plan") is not None:
            raise IRSchemaError("GDN recurrent core requires an ordinary dispatch contract.")
        return values

    @classmethod
    def infer_type(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> IRType:
        qkv_type = cls.qkv.type_of(inputs)
        z_type = cls.z.type_of(inputs)
        state_type = cls.state.type_of(inputs)
        output_types = cls.state_out.type_of(inputs)
        if output_types not in ((), (state_type,)):
            raise IRSchemaError("GDN accepts at most one state_out with the same type as state.")
        z_tensor = tensor_of(z_type)
        projection = tensor_of(cls.projection_input.type_of(inputs))
        for parameter, attribute in ((cls.b_weight, "b_weight_encoding"), (cls.a_weight, "a_weight_encoding")):
            encoding = attrs.get(attribute)
            if attrs.get("preprojected_gates"):
                gate = tensor_of(parameter.type_of(inputs))
                expected = tensor_type(projection.dtype, (projection.shape[0], int(attrs["num_value_heads"])))
                if gate.dtype != expected.dtype or gate.shape != expected.shape:
                    raise IRSchemaError("Preprojected GDN gates must match the token and value-head dimensions.")
            if encoding is not None:
                weight = tensor_of(parameter.type_of(inputs))
                if (matrix_width(weight, encoding) != projection.shape[1]
                        or weight.shape[0] != tensor_type(projection.dtype, (int(attrs["num_value_heads"]),)).shape[0]):
                    raise IRSchemaError("Native recurrent weights must match projection K and value heads.")
        output = tensor_type(
            z_tensor.dtype,
            (z_tensor.shape[0], int(attrs["num_value_heads"]) * int(attrs["value_head_dim"])),
        )
        placement = placement_of(*(parameter.type_of(inputs) for parameter in cls.input_parameters[1:-1]))
        if placement is None:
            return TupleType((output, state_type))
        tensor_inputs = tuple(
            parameter.type_of(inputs)
            for parameter in cls.input_parameters[1:-1]
        )
        if not all(isinstance(value, DistributedType) for value in tensor_inputs):
            raise IRSchemaError(
                "Distributed GatedDeltaNetRecurrentCore requires every tensor input to name its placement."
            )
        assert isinstance(qkv_type, DistributedType) and isinstance(z_type, DistributedType)
        if not all_broadcast(qkv_type):
            raise IRSchemaError("GatedDeltaNetRecurrentCore QKV must be replicated.")
        for parameter in (
            cls.projection_input, cls.b_weight, cls.a_weight,
            cls.a_log, cls.dt_bias, cls.norm_weight,
        ):
            if not all_broadcast(parameter.type_of(inputs)):
                raise IRSchemaError(
                    f"GatedDeltaNetRecurrentCore {parameter.name} must be replicated."
                )
        head_axes = _materialized_or_partial_axes(z_type, 1)
        if z_type.partial is None:
            # State rows and the gated result share Z's existing owner map;
            # neither recurrence nor full-head normalization needs a new map.
            return TupleType((DistributedType(output, z_type.axis_policies, placement), state_type))
        return TupleType((_split_on(output, 1, placement, head_axes), state_type))

    @classmethod
    def infer_effect(cls, inputs: Sequence[Node], attrs: Mapping[str, object]) -> Effect:
        del inputs, attrs
        return effect("read_write", "gated_delta_net_state")

    @classmethod
    def evaluate(cls, node, arguments, context):
        outputs = cls.state_out.read(arguments)
        return gated_delta_net_recurrent_core(
            state=cls.state.read(arguments),
            qkv=cls.qkv.read(arguments),
            z=cls.z.read(arguments),
            projection_input=cls.projection_input.read(arguments),
            b_weight=cls.b_weight.read(arguments),
            a_weight=cls.a_weight.read(arguments),
            a_log=cls.a_log.read(arguments),
            dt_bias=cls.dt_bias.read(arguments),
            norm_weight=cls.norm_weight.read(arguments),
            attrs=node.attrs,
            torch=context.torch,
            state_out=outputs[0] if outputs else None,
        )



    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        output_type = return_type.fields[0]
        output = _local_cost_type(output_type)
        state = dict(inputs[0].type.fields).get("recurrent")
        state_shape = () if state is None else tensor_of(state).shape
        dimensions = tuple(dim.value for dim in state_shape[-3:]) if len(state_shape) >= 3 else (None,) * 3
        heads, key_width, value_width = (
            attrs.get(name, fallback) for name, fallback in
            zip(("num_value_heads", "key_head_dim", "value_head_dim"), dimensions)
        )
        tokens, local_value = (dim.value for dim in output.shape)
        global_value = tensor_of(output_type).shape[1].value
        projection = _local_cost_type(inputs[3].type)
        projection_width = matrix_width(
            tensor_of(inputs[4].type), attrs.get("b_weight_encoding")
        ).value if attrs.get("packed_projection_q8_1") else projection.shape[-1].value
        if attrs.get("preprojected_gates"):
            projection_width = 0
        reads = tuple(tensor_nbytes(_local_cost_type(value.type)) for value in inputs[1:9])
        output_bytes = tensor_nbytes(output)
        if None in (heads, key_width, value_width, tokens, local_value, global_value,
                    projection_width, output_bytes, *reads) or not global_value:
            return None
        local_heads = (heads * local_value + global_value - 1) // global_value
        state_bytes = local_heads * key_width * value_width * 4
        fan_in, remote = gdn_partial_work(inputs[2].type, output_type)
        return OpCostFactors(
            simt_fma_operations=tokens * local_heads * (3 * key_width * value_width + 2 * projection_width),
            elementwise_operations=tokens * local_heads * (6 * value_width + 4 * key_width + (fan_in - 1) * value_width),
            chip_global_memory_load_bytes=state_bytes + sum(reads) + reads[1] * (fan_in - 1),
            chip_global_memory_store_bytes=state_bytes + output_bytes,
            grid_synchronizations=int(fan_in > 1 or _has_replicated_physical_blocks(output_type)),
            **remote,
        )

    @classmethod
    def cost(cls, node: Node) -> OpCost:
        return OpCost(
            flops=None,
            bytes_read=None,
            bytes_written=None,
            notes=("stateful-rank1-update",),
        )


def gated_delta_net_recurrent_core(
    *,
    state,
    qkv,
    z,
    projection_input,
    b_weight,
    a_weight,
    a_log,
    dt_bias,
    norm_weight,
    attrs,
    torch=None,
    state_out=None,
):
    torch = torch or _torch()
    if not isinstance(state, GatedDeltaNetState):
        raise EvaluationError(f"GatedDeltaNet state must be GatedDeltaNetState, got {type(state).__name__}.")
    num_key_heads = int(attrs["num_key_heads"])
    num_value_heads = int(attrs["num_value_heads"])
    key_head_dim = int(attrs["key_head_dim"])
    value_head_dim = int(attrs["value_head_dim"])
    epsilon = float(attrs["epsilon"])
    key_dim = num_key_heads * key_head_dim
    value_dim = num_value_heads * value_head_dim
    conv_dim = (2 * key_dim) + value_dim
    repeats = num_value_heads // num_key_heads
    if int(qkv.shape[-1]) != conv_dim or int(z.shape[-1]) != value_dim:
        raise EvaluationError("GatedDeltaNet recurrent QKV/Z dimensions do not match attributes.")
    recurrent_state = state.recurrent_layer(0).float()
    from flagmega.ir.ops.math._block_scaled import ggml_q8_1_dequantize, quantize_native_activation
    from flagmega.ir.ops.math._quantized import native_linear
    def project(weight, encoding):
        if encoding is not None:
            if attrs.get("packed_projection_q8_1", False):
                return native_linear(ggml_q8_1_dequantize(projection_input), weight, encoding,
                                     output_dtype=torch.float32)
            operand = quantize_native_activation(projection_input, attrs.get("projection_activation_quantization"))
            return native_linear(operand, weight, encoding, output_dtype=projection_input.dtype)
        return torch.matmul(projection_input, weight.to(projection_input.dtype).transpose(0, 1))
    if attrs.get("preprojected_gates"):
        b_projection, a_projection = b_weight, a_weight
    else:
        b_projection = project(b_weight, attrs.get("b_weight_encoding"))
        a_projection = project(a_weight, attrs.get("a_weight_encoding"))
    outputs = []
    for token in range(qkv.shape[0]):
        current = qkv[token]
        query = current[:key_dim].reshape(num_key_heads, key_head_dim)
        key = current[key_dim:2 * key_dim].reshape(num_key_heads, key_head_dim)
        value = current[2 * key_dim:].reshape(num_value_heads, value_head_dim)
        if attrs.get("value_head_order", "grouped") == "tiled":
            query = query.repeat(repeats, 1).float()
            key = key.repeat(repeats, 1).float()
        else:
            query = query.repeat_interleave(repeats, dim=0).float()
            key = key.repeat_interleave(repeats, dim=0).float()
        norm_epsilon = float(attrs.get("qk_norm_epsilon", 1e-12))
        if attrs.get("qk_norm_mode", "clamp") == "add":
            query = query / torch.sqrt(query.square().sum(dim=-1, keepdim=True) + norm_epsilon)
            key = key / torch.sqrt(key.square().sum(dim=-1, keepdim=True) + norm_epsilon)
        else:
            query = query / torch.clamp(torch.linalg.vector_norm(query, dim=-1, keepdim=True), min=norm_epsilon)
            key = key / torch.clamp(torch.linalg.vector_norm(key, dim=-1, keepdim=True), min=norm_epsilon)
        if attrs.get("round_normalized_qk", False):
            query, key = query.to(qkv.dtype).float(), key.to(qkv.dtype).float()
        beta = torch.sigmoid(b_projection[token].float())
        if attrs.get("round_beta", True):
            beta = beta.to(b_projection.dtype).float()
        gate_input = a_projection[token].float() + dt_bias.float()
        if attrs.get("gate_math_mode", "accurate") == "fast":
            softplus = torch.where(gate_input > 20., gate_input, torch.log(1. + torch.exp(gate_input)))
        else:
            softplus = torch.nn.functional.softplus(gate_input)
        decay_log = -torch.exp(a_log.float()) * softplus
        decayed_state = recurrent_state * torch.exp(decay_log).reshape(num_value_heads, 1, 1)
        recalled = (decayed_state * key.unsqueeze(-1)).sum(dim=1)
        delta = (value.float() - recalled) * beta.unsqueeze(-1)
        recurrent_state = decayed_state + key.unsqueeze(-1) * delta.unsqueeze(1)
        scaled_query = query * (1.0 / math.sqrt(key_head_dim))
        core = (recurrent_state * scaled_query.unsqueeze(-1)).sum(dim=1)
        if attrs.get("round_core", False):
            core = core.to(z.dtype).float()
        inverse_rms = torch.rsqrt(core.pow(2).mean(dim=-1, keepdim=True) + epsilon)
        normalized = core * inverse_rms * norm_weight.float()
        gate_input = z[token].float().reshape(num_value_heads, value_head_dim)
        gate = (torch.sigmoid(gate_input) if attrs.get("output_gate", "silu") == "sigmoid"
                else torch.nn.functional.silu(gate_input))
        outputs.append((normalized * gate).reshape(1, value_dim).to(dtype=z.dtype))
    state_out = state if state_out is None else state_out
    state_out.update_recurrent_layer(recurrent_state, 0)
    return torch.cat(outputs, dim=0), state_out


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("Gated DeltaNet evaluation requires PyTorch.") from error
    return torch


def _materialized_or_partial_axes(value: DistributedType, tensor_axis: int) -> tuple[int, ...]:
    placement_axes = set(range(value.placement.rank))
    split = value.axis_policies[tensor_axis]
    split_axes = set(split.hierarchy_axes) if isinstance(split, SBPSplit) else set()
    if any(
        not isinstance(policy, SBPBroadCast)
        for index, policy in enumerate(value.axis_policies)
        if index != tensor_axis
    ):
        raise IRSchemaError("GatedDeltaNetRecurrentCore supports only value distribution.")
    if value.partial is None:
        if not isinstance(split, SBPSplit) or split_axes != placement_axes:
            raise IRSchemaError(
                "GatedDeltaNetRecurrentCore materialized Z values must cover the placement."
            )
        return tuple(sorted(split_axes))
    partial_axes = set(value.partial.axes)
    if split_axes & partial_axes or split_axes | partial_axes != placement_axes:
        raise IRSchemaError(
            "GatedDeltaNetRecurrentCore partial Z must partition all placement axes."
        )
    return tuple(range(value.placement.rank))


def _split_on(tensor, tensor_axis: int, placement, axes: tuple[int, ...]) -> DistributedType:
    policies = [SBP.broadcast() for _ in tensor.shape]
    policies[tensor_axis] = SBP.split_contiguous(axes)
    return DistributedType(tensor, tuple(policies), placement)


__all__ = ["GatedDeltaNetRecurrentCore", "gated_delta_net_recurrent_core"]
