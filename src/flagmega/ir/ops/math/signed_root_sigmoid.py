# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Sigmoid of the signed square root (the PLE gate): sigmoid(sign(x) * sqrt(max(|x|, 1e-6)))."""

from flagmega.errors import IRSchemaError
from flagmega.ir.distributed_inference import tensor_of
from flagmega.ir.model import DistributedType
from flagmega.ir.ops.core import OpCost, input_parameter, op_definition, tensor_nbytes
from flagmega.ir.ops.pointwise import SameTypePointwiseOp
from flagmega.ir.type_pattern import is_tensor
from flagmega.ir.types import DType


@op_definition("math.signed_root_sigmoid", namespace="math", functional_name="signed_root_sigmoid", display_name="Math.SignedRootSigmoid")
class SignedRootSigmoid(SameTypePointwiseOp):
    const_evaluable = True
    value = input_parameter(is_tensor())

    @classmethod
    def infer_type(cls, inputs, attrs):
        value = cls.value.type_of(inputs)
        if tensor_of(value).dtype not in {DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError("SignedRootSigmoid requires scalar BF16/FP32 elements.")
        if isinstance(value, DistributedType) and value.partial is not None:
            raise IRSchemaError("SignedRootSigmoid requires materialized input.")
        return value

    @classmethod
    def evaluate(cls, node, arguments, context):
        value = cls.value.read(arguments)
        wide = value.float()
        signed_root = wide.sign() * wide.abs().clamp_min(1e-6).sqrt()
        return signed_root.sigmoid().to(value.dtype)

    @classmethod
    def cost(cls, node):
        return OpCost(bytes_written=tensor_nbytes(node.type), notes=("signed_root_sigmoid",))
