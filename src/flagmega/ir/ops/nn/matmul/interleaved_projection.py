# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""One native row projection with two independently stored interleaved fields."""

from itertools import combinations
from math import prod
from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of, all_broadcast, broadcast_type
from flagmega.ir.distributed_type import SBP, SBPBroadCast, SBPSplit, scale_split_units
from flagmega.ir.model import DistributedType, DType, TupleType, VectorType, tensor_type
from flagmega.ir.ops.core import OpDefinition, OpCost, OpCostFactors, input_parameter, attribute_parameter, op_definition, tensor_elements, tensor_nbytes
from flagmega.ir.ops.math._quantized import matrix_width
from flagmega.ir.ops.math._block_scaled import NATIVE_ACTIVATION_QUANTIZATIONS, normalize_output_lanes, block_scaled_linear
from flagmega.ir.type_pattern import is_tensor, has_rank


def _output(tensor, placement, head):
    return DistributedType(tensor, (SBP.broadcast(), head, SBP.broadcast()), placement)


@op_definition("nn.interleaved_projection", namespace="nn", functional_name="interleaved_projection",
               display_name="NN.InterleavedProjection")
class InterleavedProjection(OpDefinition):
    """Project original rows ``(head*2+field)*D+d`` once, then store each field.

    The projection accumulates in FP32 and stores the requested output dtype.
    IQ4_XS inputs may use FP32 Q8_1 activation quantization. The fields use
    dense D-axis packet lanes and share whole-head owners with complete K.
    """
    const_evaluable = True
    value = input_parameter(is_tensor() & has_rank(2))
    weight = input_parameter(is_tensor() & has_rank(2))
    weight_scale = input_parameter(is_tensor() & has_rank(2))
    weight_block_n = attribute_parameter()
    weight_block_k = attribute_parameter()
    weight_encoding = attribute_parameter()
    feature_shape = attribute_parameter()
    field_count = attribute_parameter(default=2)
    output_lanes = attribute_parameter(default=((), ()))
    activation_quantization = attribute_parameter(default="none")
    output_data_type = attribute_parameter(default="bfloat16")

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        shape = attrs["feature_shape"]
        if not isinstance(shape, (tuple, list)) or len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape):
            raise IRSchemaError("InterleavedProjection feature_shape requires positive (heads, width).")
        if attrs["field_count"] != 2 or type(attrs["field_count"]) is not int:
            raise IRSchemaError("InterleavedProjection currently supports exactly two fields.")
        if attrs["weight_encoding"] not in {"IQ4_XS", "Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"}:
            raise IRSchemaError("InterleavedProjection requires native IQ4_XS, Q4_0, Q4_K, Q5_K, Q6_K or Q8_0 storage.")
        for name in ("weight_block_n", "weight_block_k"):
            if type(attrs[name]) is not int or attrs[name] <= 0:
                raise IRSchemaError(f"InterleavedProjection {name} must be positive.")
        if attrs["output_data_type"] not in {"bfloat16", "float16", "float32"}:
            raise IRSchemaError("InterleavedProjection output_data_type must be bfloat16, float16 or float32.")
        if attrs["activation_quantization"] not in {"none", "ggml_q8_1_fp32", *NATIVE_ACTIVATION_QUANTIZATIONS}:
            raise IRSchemaError("InterleavedProjection activation quantization is unsupported.")
        if attrs["activation_quantization"] == "ggml_q8_1_fp32" and attrs["weight_encoding"] != "IQ4_XS":
            raise IRSchemaError("FP32 Q8_1 InterleavedProjection requires IQ4_XS weights.")
        lanes = attrs["output_lanes"]
        if not isinstance(lanes, (tuple, list)) or len(lanes) != 2:
            raise IRSchemaError("InterleavedProjection output_lanes requires two lane shapes.")
        return {**attrs, "feature_shape": tuple(shape),
                  "output_lanes": tuple(normalize_output_lanes(x, "InterleavedProjection") for x in lanes)}

    @classmethod
    def ir_attrs(cls, attrs):
        return {k: v for k, v in attrs.items() if not (k == "output_lanes" and v == ((), ())) and k != "field_count" and not (k == "activation_quantization" and v == "none") and not (k == "output_data_type" and v == "bfloat16")}

    @classmethod
    def infer_type(cls, inputs, attrs):
        kinds = tuple(p.type_of(inputs) for p in cls.input_parameters)
        value, weight, scale = tuple(tensor_of(t) for t in kinds)
        heads, width = attrs["feature_shape"]
        if any(not d.is_fixed or d.fixed_value <= 0 for d in value.shape):
            raise IRSchemaError("InterleavedProjection currently requires fixed positive activation extents.")
        if value.dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("InterleavedProjection input must use scalar BF16 or FP32.")
        if value.shape[1] != matrix_width(weight, attrs["weight_encoding"]):
            raise IRSchemaError("InterleavedProjection value/weight logical K must match.")
        if not weight.shape[0].is_fixed or weight.shape[0].fixed_value != heads * 2 * width:
            raise IRSchemaError("InterleavedProjection native rows must equal heads*fields*width.")
        bn, bk = attrs["weight_block_n"], attrs["weight_block_k"]
        k = value.shape[1]
        if (scale.dtype != DType.FLOAT32 or not k.is_fixed
                or scale.shape != tensor_type(DType.FLOAT32, ((heads * 2 * width + bn - 1)//bn, (k.fixed_value+bk-1)//bk)).shape):
            raise IRSchemaError("InterleavedProjection requires logical-N/K FP32 placeholder scales.")
        if attrs.get("activation_quantization") == "ggml_q8_1_fp32" and value.dtype != DType.FLOAT32:
            raise IRSchemaError("FP32 Q8_1 InterleavedProjection requires FP32 activations.")
        elem = DType(attrs.get("output_data_type", "bfloat16"))
        fields = []
        for lanes in attrs.get("output_lanes", ((), ())):
            if width % prod(lanes):
                raise IRSchemaError("InterleavedProjection field width must divide output_lanes.")
            fields.append(tensor_type(VectorType(elem, lanes) if lanes else elem,
                                      (value.shape[0], heads, width // prod(lanes))))
        if not any(isinstance(t, DistributedType) for t in kinds):
            return TupleType(tuple(fields))
        if not all(isinstance(t, DistributedType) for t in kinds) or len({t.placement for t in kinds}) != 1:
            raise IRSchemaError("InterleavedProjection operands must share one placement.")
        if any(t.exclusive is not None for t in kinds):
            raise IRSchemaError("InterleavedProjection does not support exclusive distributed operands.")
        if not all_broadcast(kinds[0]) or not all_broadcast(kinds[2]) or kinds[1].partial is not None:
            raise IRSchemaError("InterleavedProjection requires complete K and broadcast activation/scales.")
        rows, reduction = kinds[1].axis_policies
        if not isinstance(reduction, SBPBroadCast):
            raise IRSchemaError("InterleavedProjection byte reduction axis must remain broadcast.")
        if isinstance(rows, SBPBroadCast):
            head = rows
        elif isinstance(rows, SBPSplit):
            # Scaling all split stages rejects a unit boundary inside a head.
            head = scale_split_units(rows, 1, 2 * width)
            if head is None:
                raise IRSchemaError("InterleavedProjection row split must own whole heads.")
        else:
            raise IRSchemaError("InterleavedProjection row owners must be broadcast or whole heads.")
        return TupleType(tuple(_output(field, kinds[0].placement, head) for field in fields))

    @classmethod
    def infer_distributed_input_types(cls, output_type, logical_input_types, attrs):
        if not isinstance(output_type, TupleType) or len(output_type.fields) != 2:
            return ()
        fields = output_type.fields
        if not all(isinstance(f, DistributedType) for f in fields):
            return ()
        placement, head = fields[0].placement, fields[0].axis_policies[1]
        if any(f != _output(f.tensor, placement, head) for f in fields):
            return ()
        rows = scale_split_units(head, 2 * attrs["feature_shape"][1], 1) if isinstance(head, SBPSplit) else head
        if rows is None:
            return ()
        x, w, s = (tensor_of(t) for t in logical_input_types)
        return ((broadcast_type(x, placement), DistributedType(w, (rows, SBP.broadcast()), placement),
                 broadcast_type(s, placement)),)

    @classmethod
    def distributed_output_type_candidates(cls, choices, output_type, attrs):
        del attrs
        results = []
        for placement in dict.fromkeys(t.placement for options in choices for t in options if isinstance(t, DistributedType)):
            axes = tuple(range(placement.rank))
            for count in range(0, len(axes) + 1):
                for selected in combinations(axes, count):
                    head = SBP.split_contiguous(selected) if selected else SBP.broadcast()
                    try:
                        results.append(TupleType(tuple(_output(tensor_of(f), placement, head) for f in output_type.fields)))
                    except IRSchemaError:
                        continue
        return tuple(results)

    @classmethod
    def evaluate(cls, node, arguments, context):
        output = context.torch_dtype(DType(node.attrs.get("output_data_type", "bfloat16")))
        projected = block_scaled_linear(*arguments, block_n=node.attrs["weight_block_n"],
            block_k=node.attrs["weight_block_k"], weight_encoding=node.attrs["weight_encoding"],
            activation_quantization=node.attrs.get("activation_quantization", "none"), output_dtype=output)
        heads, width = node.attrs["feature_shape"]
        projected = projected.reshape(projected.shape[0], heads, 2, width)
        return tuple(projected[:, :, index, :].contiguous().reshape(projected.shape[0], heads,
                    width//prod(lanes), *lanes) for index, lanes in enumerate(node.attrs.get("output_lanes", ((), ()))))

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=sum(tensor_nbytes(tensor_of(t)) for t in node.type.fields),
                      notes=("single-native-interleaved-row-projection",))

    @classmethod
    def cost_factors(cls, inputs, attrs, return_type):
        from flagmega.ir.distributed_type import local_tensor_type
        fields = tuple(local_tensor_type(t) if isinstance(t, DistributedType) else t for t in return_type.fields)
        tensors = tuple(local_tensor_type(n.type) if isinstance(n.type, DistributedType) else tensor_of(n.type) for n in inputs)
        k = tensor_of(inputs[0].type).shape[1]
        if not k.is_fixed or any(not d.is_fixed for t in fields for d in t.shape):
            return None
        outputs = sum(tensor_nbytes(t) for t in fields)
        macs = sum(tensor_elements(t) for t in fields) * k.fixed_value
        dp4a = attrs.get("weight_encoding") == "IQ4_XS"
        decode = tensors[0].shape[0].fixed_value == 1
        return OpCostFactors(dp4a_mac_operations=macs if dp4a else 0,
                             simt_fma_operations=macs if not dp4a and decode else 0,
                             tensor_core_mac_operations=macs if not dp4a and not decode else 0,
                             chip_aggregate_memory_load_bytes=sum(tensor_nbytes(t) for t in tensors),
                             chip_aggregate_memory_store_bytes=outputs)
