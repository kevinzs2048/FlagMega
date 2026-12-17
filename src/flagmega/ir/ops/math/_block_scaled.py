# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared PyTorch semantics for block-scaled FP8 math ops."""

from __future__ import annotations

from flagmega.errors import EvaluationError, IRSchemaError
from flagmega.ir.types import DType, VectorType
from flagmega.ir.ops._compute_profile import compute_profile_supports_target


# Activation quantizations defined for native GGUF weights. int16_block32:
# per row and 32-element K block, d = FP32(amax / 32767), codes round(x / d)
# clamped to +-32767, operand q * d (W8A16 integer dot products on DSPs).
# fp16_hmx: the FP16 matrix-unit form (Hexagon HMX prefill): the activation
# rounded to FP16, each decoded weight rounded to FP16, products summed in
# FP32 and the sum rounded to FP16.
NATIVE_ACTIVATION_QUANTIZATIONS = frozenset({"int16_block32", "int8_block32", "fp16_hmx"})


def quantize_native_activation(value, quantization):
    """Reference rounding of a projection input for a native activation quantization."""
    if quantization not in NATIVE_ACTIVATION_QUANTIZATIONS:
        return value
    if quantization == "fp16_hmx":
        return value.half().float()
    torch = _torch()
    shape = value.shape
    if shape[-1] % 32:
        raise EvaluationError(f"{quantization} activation quantization requires K divisible by 32.")
    # int16_block32: codes in [-32767, 32767]; int8_block32 (llama.cpp's Hexagon q8 activations): [-127, 127].
    limit = 127.0 if quantization == "int8_block32" else 32767.0
    blocks = value.float().reshape(*shape[:-1], shape[-1] // 32, 32)
    scale = blocks.abs().amax(-1, keepdim=True) / limit
    inverse = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    codes = torch.clamp(torch.round(blocks * inverse), -limit, limit)
    return (codes * scale).reshape(shape)


# Q8_1 activations for native IQ4_XS weights: each group of 32 activations is
# scaled by amax / 127 (stored as FP16) and rounded half-to-even to INT8, the
# llama.cpp MMVQ activation format; the native weights keep their own scales.
Q8_1_RNE = "q8_1_rne"
Q8_1_GROUP = 32
_NATIVE_ACTIVATION_QUANTIZATION = {"IQ4_XS": frozenset({Q8_1_RNE})}
GGML_Q8_1_WEIGHTS = frozenset({"IQ4_XS", "Q4_K", "Q5_K", "Q6_K"})
_GGML_Q8_1_MODES = frozenset({"ggml_q8_1", "ggml_q8_1_fp32", "ggml_q8_1_ds4"})


def normalize_block_scaled_precision(attrs, opname):
    """Normalize optional operand precision independently of packed storage."""
    quantization = attrs.get("activation_quantization", "dynamic_fp8")
    if attrs.get("weight_encoding") == "NVFP4":
        if quantization != "none" or attrs.get("weight_dequant_dtype") is not None:
            raise IRSchemaError(f"{opname} NVFP4 requires unquantized activations.")
        return {"activation_quantization": "none"}
    if quantization == Q8_1_RNE:
        encoding = attrs.get("weight_encoding")
        if quantization not in _NATIVE_ACTIVATION_QUANTIZATION.get(encoding, ()):
            raise IRSchemaError(f"{opname} q8_1_rne activation quantization requires native IQ4_XS weights, "
                                f"got {encoding!r}.")
        if attrs.get("weight_dequant_dtype") is not None:
            raise IRSchemaError(f"{opname} q8_1_rne activations keep the native weight dequantization.")
        return {"activation_quantization": Q8_1_RNE}
    if not isinstance(quantization, str) or quantization not in (
            {"dynamic_fp8", "none", "dynamic_fp8_sm90"} | _GGML_Q8_1_MODES | NATIVE_ACTIVATION_QUANTIZATIONS):
        raise IRSchemaError(f"{opname} has an unsupported activation_quantization.")
    if quantization in NATIVE_ACTIVATION_QUANTIZATIONS:
        if attrs.get("weight_encoding") is None or attrs.get("weight_dequant_dtype") is not None:
            raise IRSchemaError(f"{opname} {quantization} activation quantization requires a native GGUF "
                                "weight encoding and no weight_dequant_dtype.")
        return {"activation_quantization": quantization}
    dtype = attrs.get("weight_dequant_dtype")
    if quantization in _GGML_Q8_1_MODES:
        if attrs.get("weight_encoding") not in GGML_Q8_1_WEIGHTS or dtype is not None:
            raise IRSchemaError(f"{opname} GGML Q8_1 activations require supported packed GGUF weights.")
        if quantization == "ggml_q8_1_ds4" and attrs.get("weight_encoding") not in {"Q4_K", "Q5_K"}:
            raise IRSchemaError(f"{opname} GGML Q8_1 DS4 activations require Q4_K or Q5_K weights.")
        return {"activation_quantization": quantization}
    if dtype is not None:
        try:
            dtype = DType(dtype)
        except (ValueError, TypeError) as error:
            raise IRSchemaError(f"{opname} weight_dequant_dtype must be float16 or bfloat16.") from error
        if dtype not in {DType.FLOAT16, DType.BFLOAT16}:
            raise IRSchemaError(f"{opname} weight_dequant_dtype must be float16 or bfloat16.")
        dtype = dtype.value
    result = {}
    if quantization != "dynamic_fp8":
        result["activation_quantization"] = quantization
    if dtype is not None:
        result["weight_dequant_dtype"] = dtype
    if result and attrs.get("weight_encoding") is not None:
        raise IRSchemaError(f"{opname} precision overrides require FP8 storage, not a native GGUF encoding.")
    return result


def verify_block_scaled_precision_inputs(value, weight, scale, attrs, opname):
    quantization = attrs.get("activation_quantization", "dynamic_fp8")
    if attrs.get("weight_encoding") == "NVFP4":
        if value.dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError(f"{opname} NVFP4 requires floating-point activations.")
        return
    if quantization == Q8_1_RNE:
        if value.dtype != DType.BFLOAT16:
            raise IRSchemaError(f"{opname} q8_1_rne activation quantization requires scalar BF16 activations.")
        return
    if quantization in _GGML_Q8_1_MODES:
        if value.dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}:
            raise IRSchemaError(f"{opname} GGML Q8_1 requires a scalar floating-point activation.")
        return
    if attrs.get("activation_quantization") in NATIVE_ACTIVATION_QUANTIZATIONS:
        k = value.shape[-1]
        if value.dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32} or not k.is_fixed or k.fixed_value % 32:
            raise IRSchemaError(f"{opname} native quantized activations must be scalar F16/BF16/F32 with K "
                                "divisible by 32.")
        return
    scalar_weight = weight.dtype.elem_type if isinstance(weight.dtype, VectorType) else weight.dtype
    if scalar_weight == DType.UINT8 and quantization == "none":
        if (attrs.get("weight_dequant_dtype") is not None
                or value.dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}
                or scale.dtype not in {DType.FLOAT16, DType.FLOAT32}):
            raise IRSchemaError(f"{opname} INT8 weights require unquantized floating-point activations and FP16 or FP32 scales.")
        return
    if quantization == "dynamic_fp8" and attrs.get("weight_dequant_dtype") is None:
        return
    if (value.dtype not in {DType.FLOAT16, DType.BFLOAT16, DType.FLOAT32}
            or scalar_weight != DType.FLOAT8_E4M3FN or scale.dtype != DType.FLOAT32):
        raise IRSchemaError(f"{opname} precision overrides require scalar F16/BF16/F32 activations, "
                            "FP8 E4M3FN weights and FP32 scales.")
    if attrs.get("activation_quantization") == "dynamic_fp8_sm90" and value.dtype != DType.BFLOAT16:
        raise IRSchemaError(f"{opname} SM90 reciprocal activation quantization requires BF16 input.")


def normalize_glu_activation_quantization(attrs, opname):
    """GLU shares activation quantization but retains its own weight contract."""
    result = normalize_block_scaled_precision(
        {"activation_quantization": attrs.get("activation_quantization", "dynamic_fp8"),
         "weight_encoding": attrs.get("gate_weight_encoding") or attrs.get("up_weight_encoding")}, opname)
    if result.get("activation_quantization") in ({"none"} | _GGML_Q8_1_MODES):
        raise IRSchemaError(f"{opname} activation_quantization must be dynamic_fp8 or dynamic_fp8_sm90.")
    return result


def block_scaled_precision_supports_target(attrs, platform, architecture):
    if attrs.get("weight_encoding") == "NVFP4":
        return platform == "nvidia" and architecture == "sm120"
    if not compute_profile_supports_target(attrs, platform, architecture):
        return False
    if attrs.get("activation_quantization") == Q8_1_RNE:
        # Implemented by RDNA native IQ4_XS templates only.
        return platform == "amd"
    return (attrs.get("activation_quantization") != "dynamic_fp8_sm90"
            or (platform == "nvidia" and architecture == "sm90"))


def block_scaled_mma_supports_precision(attrs, value_dtype, *, block_k):
    if (attrs.get("activation_quantization", "dynamic_fp8") in {"dynamic_fp8", "dynamic_fp8_sm90"}
            and attrs.get("weight_dequant_dtype") is None):
        return True
    dtype = attrs.get("weight_dequant_dtype")
    return (attrs.get("activation_quantization") == "none" and dtype in {"float16", "bfloat16"}
            and DType(value_dtype).value == dtype and block_k >= 16)


def normalize_output_lanes(lanes, opname):
    """Validate optional final-N output packing without choosing a width."""
    if not isinstance(lanes, (tuple, list)) or any(
            isinstance(lane, bool) or not isinstance(lane, int) or lane <= 0 for lane in lanes):
        raise IRSchemaError(f"{opname} output_lanes must be a sequence of positive integers.")
    return tuple(lanes)


def dynamic_block_quant_dequant(value, *, block_k: int, mode="dynamic_fp8"):
    torch = _torch()
    if block_k <= 0:
        raise EvaluationError(f"Dynamic FP8 block K must be positive, got {block_k}.")
    original_shape = tuple(value.shape)
    reduction = original_shape[-1]
    groups = (reduction + block_k - 1) // block_k
    padded_reduction = groups * block_k
    fp32 = value.to(dtype=torch.float32)
    if padded_reduction != reduction:
        fp32 = torch.nn.functional.pad(fp32, (0, padded_reduction - reduction))
    grouped = fp32.reshape(*original_shape[:-1], groups, block_k)
    if mode == "dynamic_fp8_ue8m0":
        from flagmega.ir.ops.math._ue8m0_quantization import ue8m0_quantize
        quantized, scale = ue8m0_quantize(grouped)
        return (quantized.float() * scale).reshape(*original_shape[:-1], padded_reduction)[..., :reduction]
    if mode == "dynamic_fp8_sm90":
        from flagmega.ir.ops.math._sm90_quantization import sm90_bf16_quantize
        quantized, scale = sm90_bf16_quantize(grouped.bfloat16() if value.dtype == torch.bfloat16 else grouped)
        return (quantized.float() * scale).reshape(*original_shape[:-1], padded_reduction)[..., :reduction]
    if mode != "dynamic_fp8":
        raise EvaluationError(f"Unsupported activation quantization mode {mode!r}.")
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    amax = grouped.abs().amax(dim=-1, keepdim=True)
    # CUDA tensor/scalar division may multiply by a rounded reciprocal. Keep
    # the divisor on the value's device so exact FP8 ties use the same division
    # as the CPU semantics and the generated kernels' div_rn.
    divisor = amax.new_tensor(fp8_max)
    scale = torch.where(amax == 0, torch.ones_like(amax), amax / divisor)
    quantized = torch.clamp(grouped / scale, -fp8_max, fp8_max).to(dtype=torch.float8_e4m3fn)
    dequantized = quantized.to(dtype=torch.float32) * scale
    return dequantized.reshape(*original_shape[:-1], padded_reduction)[..., :reduction]


def q8_1_rne_quant_dequant(value):
    """FP32 activations after the q8_1_rne round trip (see ``Q8_1_RNE``)."""
    torch = _torch()
    x = value.float()
    reduction = x.shape[-1]
    padded = -(-reduction // Q8_1_GROUP) * Q8_1_GROUP
    grouped = torch.nn.functional.pad(x, (0, padded - reduction)).reshape(*x.shape[:-1], -1, Q8_1_GROUP)
    maximum = grouped.abs().amax(dim=-1, keepdim=True)
    # The contract: inverse = fl32(127 / amax), the correctly rounded quotient
    # (tensor / tensor; torch evaluates a scalar numerator through a
    # reciprocal, one ulp off at ties such as x = amax / 2); the product is
    # rounded to fp32 before the round-half-to-even; scale = fp16(fl32(amax / 127)).
    limit = torch.full_like(maximum, 127.0)
    inverse = torch.where(maximum > 0, limit / maximum, torch.zeros_like(maximum))
    quantized = torch.round(grouped * inverse).clamp(-127, 127)
    scale = (maximum / limit).half().float()
    return (quantized * scale).reshape(*x.shape[:-1], padded)[..., :reduction]


def block_scaled_linear(value, weight, weight_scale_inv, *, block_n: int, block_k: int, output_dtype=None,
                        activation_quantization="dynamic_fp8", weight_dequant_dtype=None, weight_encoding=None):
    torch = _torch()
    if value.ndim < 2 or weight.ndim != 2 or weight_scale_inv.ndim != 2:
        raise EvaluationError("Block-scaled linear requires value rank >=2 and rank-2 weight/scale.")
    if weight_encoding == "NVFP4":
        from flagmega.ir.ops.nn.quantized.nvfp4 import decode_operands
        from flagmega.ir.ops.nn.quantized.pack_nvfp4_weight import NVFP4_GLOBAL_SCALE

        decoded = decode_operands(weight, weight_scale_inv)
        return ((value.float() @ decoded.T) * NVFP4_GLOBAL_SCALE).to(output_dtype or value.dtype)
    if weight_encoding is not None:
        from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements, decode_native_rows, native_linear
        if weight_encoding not in BLOCK_BYTES:
            raise EvaluationError(f"Unsupported native GGUF encoding {weight_encoding!r}.")
        k = weight.shape[1] // BLOCK_BYTES[weight_encoding] * block_elements(weight_encoding)
        expected_scale = ((weight.shape[0] + block_n - 1) // block_n, (k + block_k - 1) // block_k)
        if weight_scale_inv.dtype != torch.float32 or tuple(weight_scale_inv.shape) != expected_scale:
            raise EvaluationError(f"Native projection placeholder scales require FP32 shape {expected_scale}.")
        if activation_quantization == "ggml_q8_1_ds4":
            decoded, minima = decode_native_rows(weight, weight_encoding, logical_k=value.shape[-1],
                                                return_group_minima=True)
            codes, scale = _ggml_q8_1_quantize(value, fp32=True)
            narrow_scale = scale.half().float()
            operand = (codes * narrow_scale).reshape_as(value)
            code_sum = codes.sum(dim=-1)
            header_sum = (code_sum * scale.squeeze(-1)).half().float()
            correction = header_sum - code_sum * narrow_scale.squeeze(-1)
            return (operand @ decoded.T - correction @ minima.T).to(output_dtype or value.dtype)
        if activation_quantization in _GGML_Q8_1_MODES:
            return native_linear(ggml_q8_1_dequantize(value, fp32=activation_quantization == "ggml_q8_1_fp32"),
                                 weight, weight_encoding,
                                 output_dtype=output_dtype or value.dtype)
        # Native header scales own dequantization; placeholder FP8 scales and
        # dynamic FP8 activation quantization do not participate in native
        # math. A native activation quantization rounds the input first.
        output_dtype = output_dtype or value.dtype
        if activation_quantization == Q8_1_RNE:
            value = q8_1_rne_quant_dequant(value)
        value = quantize_native_activation(value, activation_quantization)
        if activation_quantization == "fp16_hmx":
            from flagmega.ir.ops.math._quantized import decode_native_rows_fp16_hmx
            decoded = decode_native_rows_fp16_hmx(weight, weight_encoding, logical_k=value.shape[-1])
            return torch.matmul(value, decoded.transpose(0, 1)).half().float().to(output_dtype)
        return native_linear(value, weight, weight_encoding, output_dtype=output_dtype)
    n, k = weight.shape
    if value.shape[-1] != k:
        raise EvaluationError(f"Block-scaled linear K mismatch: value {value.shape[-1]}, weight {k}.")
    expected_scale = ((n + block_n - 1) // block_n, (k + block_k - 1) // block_k)
    if tuple(weight_scale_inv.shape) != expected_scale:
        raise EvaluationError(
            f"Block-scaled weight scale must have shape {expected_scale}, got {tuple(weight_scale_inv.shape)}.")
    activation = (value.float() if activation_quantization == "none" else
                  dynamic_block_quant_dequant(value, block_k=block_k, mode=activation_quantization))
    expanded_scale = weight_scale_inv.to(dtype=torch.float32).repeat_interleave(block_n, dim=0).repeat_interleave(
        block_k, dim=1)[:n, :k]
    codes = weight.view(torch.int8) if weight.dtype == torch.uint8 and activation_quantization == "none" else weight
    dequantized_weight = codes.to(dtype=torch.float32) * expanded_scale
    if weight_dequant_dtype is not None:
        dequantized_weight = dequantized_weight.to(getattr(torch, weight_dequant_dtype)).float()
    output = torch.matmul(activation, dequantized_weight.transpose(0, 1))
    return output.to(dtype=output_dtype or value.dtype)


def ggml_q8_1_dequantize(value, *, fp32=False):
    """Reconstruct the Q8_1 operand with the requested scale precision."""
    codes, scale = _ggml_q8_1_quantize(value, fp32=fp32)
    return (codes * scale).reshape_as(value)


def _ggml_q8_1_quantize(value, *, fp32):
    torch = _torch()
    lanes = value.float().reshape(*value.shape[:-1], -1, 32)
    maximum = lanes.abs().amax(dim=-1, keepdim=True)
    if fp32:
        inverse = 127.0 / torch.where(maximum > 0, maximum, 1.0)
        scale = torch.where(maximum > 0, 1.0 / inverse, 0.0)
        normalized = lanes * inverse
    else:
        scale = maximum / 127.0
        normalized = lanes / torch.where(scale > 0, scale, 1.0)
        scale = scale.half().float()
    magnitude = normalized.abs()
    integer = magnitude.floor()
    codes = torch.copysign(integer + (magnitude - integer >= 0.5), normalized)
    return codes, scale


def _torch():
    try:
        import torch
    except ImportError as error:
        raise EvaluationError("Block-scaled op evaluation requires PyTorch.") from error
    return torch


__all__ = ["Q8_1_RNE", "block_scaled_linear", "dynamic_block_quant_dequant", "q8_1_rne_quant_dequant"]
