# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Call rendering of nn.routed_experts: the whole routed MoE block as one kernel."""

from __future__ import annotations

from flagmega.codegen.triton.layout.physical_access import emit_local_scalar_offset
from flagmega.codegen.triton.renderers.common import _buffer, _parameter, _pointer, _static_shape
from flagmega.errors import CodegenError


def routed_experts_call(raw) -> dict[str, object]:
    """Pointers, row offsets and the static geometry of nn.routed_experts (dense local buffers only)."""
    req_names = ("value", "router_weight", "gate_weight", "up_weight", "down_weight", "shared")
    opt_names = ("shared_gate_weight", "router_bias")
    bindings = {name: _buffer(raw, "inputs", name) for name in req_names}
    for name in opt_names:
        if _parameter(raw, "inputs", name).get("buffers"):
            bindings[name] = _buffer(raw, "inputs", name)
    result = _buffer(raw, "outputs", "result")
    for name, binding in (*bindings.items(), ("result", result)):
        abi = binding["abi"]
        if int(abi.get("scalar_lane_count", 1)) != 1 or \
                _static_shape(abi, "local_capacity_shape") != _static_shape(abi, "logical_shape"):
            raise CodegenError(f"routed_experts requires an unsplit scalar {name} buffer.")
    value_abi = bindings["value"]["abi"]
    tokens, hidden = _static_shape(value_abi, "logical_shape")
    experts = _static_shape(bindings["router_weight"]["abi"], "logical_shape")[0]
    attrs = raw["semantic_attrs"]
    return {
        "pointers": {name: _pointer(binding) for name, binding in bindings.items()},
        "has_shared_gate": "shared_gate_weight" in bindings,
        "has_router_bias": "router_bias" in bindings,
        "result": _pointer(result),
        "tokens": tokens,
        "hidden": hidden,
        "experts": experts,
        "top_k": int(attrs["top_k"]),
        "intermediate": int(attrs["intermediate_size"]),
        "encodings": {name: attrs[name + "_encoding"] for name in ("gate", "up", "down")},
        "normalize": bool(attrs["normalize"]),
        "scoring": str(attrs.get("scoring", "softmax")),
        "scaling": float(attrs.get("scaling", 1.0)),
        "int8": attrs.get("activation_quantization") == "int8_block32",
        "value_row": emit_local_scalar_offset(value_abi, ("ftt_token", "0")),
        "shared_row": emit_local_scalar_offset(bindings["shared"]["abi"], ("ftt_token", "0")),
        "result_row": emit_local_scalar_offset(result["abi"], ("ftt_token", "0")),
    }


__all__ = ["routed_experts_call"]
