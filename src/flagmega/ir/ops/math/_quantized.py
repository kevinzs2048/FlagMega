# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Logical matrix width for native GGUF byte tensors."""

from flagmega.errors import IRSchemaError
from flagmega.ir.types import DType
from flagmega.ir.model import tensor_type

BLOCK_BYTES = {"IQ4_NL": 18, "IQ4_XS": 136, "Q4_0": 18, "Q4_K": 144, "Q5_0": 22, "Q5_K": 176, "Q6_K": 210, "Q8_0": 34}


def block_elements(encoding):
    return 32 if encoding in {"IQ4_NL", "Q4_0", "Q5_0", "Q8_0"} else 256


def matrix_width(weight, encoding):
    if encoding is None:
        return weight.shape[1]
    if encoding == "NVFP4":
        if weight.dtype != DType.UINT8:
            raise IRSchemaError("NVFP4 weights require UINT8 code storage.")
        return weight.shape[1] * 2
    if encoding not in BLOCK_BYTES or weight.dtype != DType.UINT8:
        raise IRSchemaError("Native GGUF weights require supported encoding and UINT8 storage.")
    width = weight.shape[1]
    block = BLOCK_BYTES[encoding]
    elements = block_elements(encoding)
    if not width.is_fixed or width.fixed_value % block:
        raise IRSchemaError(f"Native {encoding} rows must contain whole {elements}-element quantization blocks.")
    return tensor_type(DType.UINT8, (width.fixed_value // block * elements, )).shape[0]




def verify_native_scale_type(value, weight, scale, *, encoding, block_n, block_k, opname):
    """Native scale operands retain the logical FP8 schema, not its arithmetic."""
    if encoding is None:
        return
    k = matrix_width(weight, encoding)
    if not k.is_fixed or not weight.shape[0].is_fixed:
        raise IRSchemaError(f"{opname} native dimensions must be fixed.")
    if encoding == "NVFP4":
        n, width = weight.shape[0].fixed_value, k.fixed_value
        if (block_n != 1 or block_k != 16 or width % 16
                or scale != tensor_type(DType.UINT8, (n, width // 16)) or value.shape[-1] != k):
            raise IRSchemaError(f"{opname} NVFP4 requires UINT8 E4M3FN scales for blocks of 16.")
        return
    expected = tensor_type(DType.FLOAT32, ((weight.shape[0].fixed_value + block_n - 1)//block_n,
                                         (k.fixed_value + block_k - 1)//block_k))
    if scale != expected or value.shape[-1] != k:
        raise IRSchemaError(f"{opname} native placeholder scales require logical-N/K FP32 shape {expected.shape}.")


def decode_native_rows(weight, encoding, *, logical_k=None, return_group_minima=False):
    """Diagnostic Torch decoding of complete native GGML rows into FP32.

    Runtime/checkpoint storage remains native UINT8. Header scales are FP16
    widened to FP32; decoded weights never acquire a BF16 rounding boundary.
    """
    from flagmega.errors import EvaluationError
    from flagmega.ir.ops.math._block_scaled import _torch
    torch = _torch()
    block_bytes = BLOCK_BYTES.get(encoding)
    if (block_bytes is None or weight.dtype != torch.uint8 or weight.ndim != 2
            or weight.shape[1] % block_bytes):
        raise EvaluationError("Native GGUF decoding requires supported encoding and complete UINT8 rows.")
    k = weight.shape[1] // block_bytes * block_elements(encoding)
    if logical_k is not None and k != logical_k:
        raise EvaluationError(f"Native GGUF logical K mismatch: activation {logical_k}, weight {k}.")
    if return_group_minima and encoding not in {"Q4_K", "Q5_K"}:
        raise EvaluationError("Native affine group minima require Q4_K or Q5_K weights.")
    blocks = weight.contiguous().reshape(weight.shape[0], -1, block_bytes)
    if encoding == "Q6_K":
        position = torch.arange(256, device=weight.device)
        half, part, lane = position // 128, position % 128 // 32, position % 32
        low = blocks[..., half * 64 + (part % 2) * 32 + lane].long()
        high = blocks[..., 128 + half * 32 + lane].long()
        codes = ((low >> (4 * (part // 2))) & 15) | (((high >> (2 * part)) & 3) << 4)
        scales = blocks[..., 192 + position // 16].view(torch.int8).float()
        d = blocks[..., 208:210].contiguous().view(torch.float16).float()
        return ((d * scales) * (codes - 32).float()).reshape(weight.shape[0], k)
    d = blocks[..., :2].contiguous().view(torch.float16).float()
    if encoding == "Q8_0":
        return (d * blocks[..., 2:].view(torch.int8).float()).reshape(weight.shape[0], k)
    if encoding == "Q5_0":
        qh = (blocks[..., 2].long() | (blocks[..., 3].long() << 8)
              | (blocks[..., 4].long() << 16) | (blocks[..., 5].long() << 24))
        qs = blocks[..., 6:22].long()
        j = torch.arange(16, device=weight.device)
        lo = (qs & 15) | (((qh[..., None] >> j) & 1) << 4)
        hi = (qs >> 4) | (((qh[..., None] >> (j + 16)) & 1) << 4)
        codes = torch.cat((lo, hi), dim=-1) - 16
        return (d * codes.float()).reshape(weight.shape[0], k)
    if encoding in ("IQ4_NL", "IQ4_XS"):
        values = torch.tensor([-127, -104, -83, -65, -49, -35, -22, -10,
                               1, 13, 25, 38, 53, 69, 89, 113], device=weight.device, dtype=torch.float32)
    if encoding in {"Q4_0", "IQ4_NL"}:
        packed = blocks[..., 2:].long()
        # Low nibbles occupy the first half of each block, high nibbles the second.
        codes = torch.cat((packed & 15, packed >> 4), dim=-1)
        decoded = codes.float() - 8 if encoding == "Q4_0" else values[codes]
        return (d * decoded).reshape(weight.shape[0], k)
    group = torch.arange(8, device=weight.device)
    if encoding == "IQ4_XS":
        low = (blocks[..., 4:8].long()[..., group // 2] >> (4 * (group % 2))) & 15
        high_word = blocks[..., 2].long() | (blocks[..., 3].long() << 8)
        high = (high_word[..., None] >> (2 * group)) & 3
        scales = (low | (high << 4)) - 32
        packed = blocks[..., 8:].long().reshape(*blocks.shape[:2], 8, 16)
        codes = torch.cat((packed & 15, packed >> 4), dim=-1)
        decoded = (d * scales.float())[..., None] * values[codes]
    else:
        scales = blocks[..., 4:16].long()
        a, b, c = (scales[..., offset + group % 4] for offset in (0, 4, 8))
        scale = torch.where(group < 4, a & 63, (c & 15) | ((a >> 2) & 48))
        minimum = torch.where(group < 4, b & 63, (c >> 4) | ((b >> 2) & 48))
        offset = 48 if encoding == "Q5_K" else 16
        packed = blocks[..., offset:].long().reshape(*blocks.shape[:2], 4, 32)[..., group // 2, :]
        codes = (packed >> (4 * (group % 2))[:, None]) & 15
        if encoding == "Q5_K":
            codes |= ((blocks[..., None, 16:48].long() >> group[:, None]) & 1) << 4
        dmin = blocks[..., 2:4].contiguous().view(torch.float16).float()
        group_minima = dmin * minimum.float()
        decoded = (d * scale.float())[..., None] * codes.float() - group_minima[..., None]
        if return_group_minima:
            return decoded.reshape(weight.shape[0], k), group_minima.reshape(weight.shape[0], k // 32)
    return decoded.reshape(weight.shape[0], k)


def native_linear(value, weight, encoding, *, output_dtype=None):
    from flagmega.ir.ops.math._block_scaled import _torch
    torch = _torch()
    decoded = decode_native_rows(weight, encoding, logical_k=value.shape[-1])
    result = torch.matmul(value.float(), decoded.transpose(0, 1))
    return result.to(output_dtype or value.dtype)


def aligned_quantized_split(source, axis, alignment):
    from flagmega.ir.distributed_type import BlockCyclicSplit, SBPSplit
    from flagmega.ir.local_shard import local_shard_descriptor

    policy = source.axis_policies[axis]
    if not isinstance(policy, SBPSplit):
        return True
    coordinates = tuple(f"owner_{index}" for index in range(source.placement.rank))
    for stage in local_shard_descriptor(source, coordinates).axes[axis].stages:
        if stage.shard_count == 1:
            continue
        distribution = stage.stage.distribution
        span = (distribution.block_size if isinstance(distribution, BlockCyclicSplit)
                else stage.local_capacity.value)
        if span is None or span % alignment:
            return False
    return True
