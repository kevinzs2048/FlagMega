# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Scalar constant multiplication: y = x * scale (zero rdata)."""

import math

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DistributedType
from flagmega.ir.ops.core import OpCost, attribute_parameter, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import DType


@op_definition("math.scale", namespace="math", functional_name="scale", display_name="Math.Scale")
class Scale(SameTypePointwiseOp):
    const_evaluable = True
    value = input_parameter(is_tensor())
    scale = attribute_parameter()

    @classmethod
    def normalize_attrs(cls, attributes):
        attrs = super().normalize_attrs(attributes)
        scale = float(attrs["scale"])
        if not math.isfinite(scale):
            raise IRSchemaError("Math.Scale requires a finite float scale.")
        return {"scale": scale}

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("Math.Scale requires scalar BF16/FP32 elements.")
        if isinstance(value, DistributedType) and value.partial is not None:
            raise IRSchemaError("Math.Scale requires materialized input.")
        return value

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.value.read(arguments)
        return (value.float() * float(node.attrs["scale"])).to(value.dtype)

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("scale",))
