# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Element types of a dense decode graph, chosen per target at import.

FlagMega's GPU decode keeps the residual stream, projection inputs, the KV
cache and the GDN convolution state in BF16. Other hardware computes in
other types: Hexagon v73 HMX takes FP16 or u8/int8 operands and has no BF16,
and its W8A16 projections quantize activations to int16. A profile states
these choices once; the importer emits explicit types and casts from it, so
the reference evaluator computes the target's arithmetic and codegen sees it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from flagmega.ir import DType
from flagmega.ir.ops.math._block_scaled import NATIVE_ACTIVATION_QUANTIZATIONS


@dataclass(frozen=True)
class DenseDecodeNumerics:
    name: str
    #: Residual stream and the hidden value passed between decoder layers.
    hidden: str = "bfloat16"
    #: RMSNorm outputs, i.e. projection inputs.
    normalized: str = "bfloat16"
    #: Projection results; None keeps the input type.
    projection_output: str | None = None
    #: Rounding of native-weight projection inputs; None keeps them.
    activation_quantization: str | None = None
    #: Rounding of the GDN gate (b/a) projection inputs; None: as the projections.
    gate_activation_quantization: str | None = None
    #: Rounding of the logits (head) projection input; None: as the projections.
    head_activation_quantization: str | None = None
    #: Rounding of the routed experts' projection inputs (MoE); None: as the GDN gate projections.
    moe_activation_quantization: str | None = None
    #: KV cache element; K and V round to it when stored (decode Q keeps its type).
    kv_cache: str = "bfloat16"
    #: GDN convolution state and activations.
    convolution_state: str = "bfloat16"
    #: Paged attention's probability rounding (nn.paged_attention probability_rounding).
    attention_probability: str = "normalized"
    #: Keys per online-softmax block when the probabilities are rounded online.
    attention_softmax_block: int = 64

    def __post_init__(self) -> None:
        for field in ("hidden", "normalized", "kv_cache", "convolution_state"):
            DType(getattr(self, field))
        if self.projection_output is not None:
            DType(self.projection_output)
        if DType(self.kv_cache) not in {DType.BFLOAT16, DType.FLOAT16}:
            raise ValueError("The KV cache element must be bfloat16 or float16.")
        if self.attention_probability not in {"normalized", "online_bf16", "online_fp16"}:
            raise ValueError(f"Unknown attention probability rounding {self.attention_probability!r}.")
        for quantization in (self.activation_quantization, self.gate_activation_quantization,
                             self.head_activation_quantization, self.moe_activation_quantization):
            if quantization is not None and quantization not in NATIVE_ACTIVATION_QUANTIZATIONS:
                raise ValueError(f"Unknown activation quantization {quantization!r}.")

    @property
    def gate_quantization(self) -> str | None:
        return self.gate_activation_quantization or self.activation_quantization

    @property
    def moe_quantization(self) -> str | None:
        return self.moe_activation_quantization or self.gate_quantization

    @property
    def head_quantization(self) -> str | None:
        return self.head_activation_quantization or self.activation_quantization


#: FlagMega's existing GPU decode numerics (the default).
FLAGMEGA_BF16 = DenseDecodeNumerics("flagmega-bf16")

#: Hexagon v73 decode: FP32 residual, Q and GDN state, int16 per-32 projection
#: inputs against Q8_0 weights, FP16 KV cache (HVX decode attention reads FP32 Q).
HEXAGON_V73_DECODE = DenseDecodeNumerics(
    "hexagon-v73-decode",
    hidden="float32",
    normalized="float32",
    projection_output="float32",
    activation_quantization="int16_block32",
    moe_activation_quantization="int8_block32",
    kv_cache="float16",
    convolution_state="float32",
)

#: Hexagon v73 prefill chunks: the decode profile with FP16 matrix-unit (HMX)
#: projections; the per-token GDN gate projections and the head of a chunk's
#: last row (last_logits) keep the decode rounding.
HEXAGON_V73_PREFILL = DenseDecodeNumerics(
    "hexagon-v73-prefill",
    hidden="float32",
    normalized="float32",
    projection_output="float32",
    activation_quantization="fp16_hmx",
    gate_activation_quantization="int16_block32",
    head_activation_quantization="int16_block32",
    moe_activation_quantization="int8_block32",
    kv_cache="float16",
    convolution_state="float32",
)

#: The prefill profile with attention's online softmax in FP16 (llama.cpp's
#: ggml-hexagon flash-attention form): scores in base 2 and P in FP16 per
#: 256-key HMX block, row sums and corrections in FP32. Faster, not the same
#: arithmetic as hexagon-v73-prefill.
HEXAGON_V73_PREFILL_FP16_SOFTMAX = replace(
    HEXAGON_V73_PREFILL,
    name="hexagon-v73-prefill-fp16-softmax",
    attention_probability="online_fp16",
    attention_softmax_block=256,
)

PROFILES = {profile.name: profile for profile in (FLAGMEGA_BF16, HEXAGON_V73_DECODE, HEXAGON_V73_PREFILL,
                                                  HEXAGON_V73_PREFILL_FP16_SOFTMAX)}


def dense_decode_numerics(name: str | None) -> DenseDecodeNumerics:
    if name is None:
        return FLAGMEGA_BF16
    try:
        return PROFILES[name]
    except KeyError as error:
        raise ValueError(f"Unknown dense decode numerics {name!r}; known: {sorted(PROFILES)}.") from error


__all__ = ["DenseDecodeNumerics", "FLAGMEGA_BF16", "HEXAGON_V73_DECODE", "HEXAGON_V73_PREFILL",
           "HEXAGON_V73_PREFILL_FP16_SOFTMAX", "PROFILES", "dense_decode_numerics"]
