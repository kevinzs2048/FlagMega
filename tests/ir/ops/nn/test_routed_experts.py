# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""nn.routed_experts (Qwen3.5/3.6 MoE over native GGUF expert stacks): the evaluator against a
direct top-k / SiLU-GLU / shared-gate reference, the schema checks, and the chained
multi-program Hexagon dispatch."""

import pytest
import torch

from flagmega.errors import IRSchemaError
from flagmega.ir.ops.math._quantized import decode_native_rows
from flagmega.ir.ops.nn.moe.native_routed_experts import RoutedExperts

import numpy as np

from flagmega import ir as fm
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.ops.math._quantized import BLOCK_BYTES


def kquant_rows(encoding, rows, k, seed=0):
    """Random rows of a K-quant encoding with finite FP16 scales."""
    generator = np.random.default_rng(seed)
    blocks = rows * (k // 256)
    raw = generator.integers(0, 256, (blocks, BLOCK_BYTES[encoding]), dtype=np.uint8)
    d = generator.uniform(-0.01, 0.01, blocks).astype(np.float16)
    if encoding == "Q6_K":
        raw[:, 208:210] = d.view(np.uint8).reshape(blocks, 2)
    else:
        raw[:, 0:2] = d.view(np.uint8).reshape(blocks, 2)
        raw[:, 2:4] = generator.uniform(0, 0.02, blocks).astype(np.float16).view(np.uint8).reshape(blocks, 2)
    return torch.from_numpy(raw.reshape(rows, (k // 256) * BLOCK_BYTES[encoding]).copy())


def evaluate(definition, values, **attrs):
    types = tuple(fm.tensor_type(str(v.dtype).removeprefix("torch."), v.shape) for v in values)

    class Graph(fm.Module):
        def forward(self):
            inputs = tuple(self.input(p.name, t) for p, t in zip(definition.input_parameters, types))
            # Optional inputs past the given values (router_bias) are absent.
            absent = tuple(fm.F.builtin.none() for _ in definition.input_parameters[len(inputs):])
            self.function("main", inputs, (definition.construct(*inputs, *absent, **attrs, name="output"),))

    module = Graph(dialect="high_level", stage="imported", entry="main").build()
    fm.verify_module(module)
    arguments = {p.name: v for p, v in zip(definition.input_parameters, values)}
    return TorchEvaluator(DictWeightResolver({})).run(module, arguments)[0]


def _stacks(experts, hidden, inter, seed=0):
    gate = torch.stack([kquant_rows("Q4_K", inter, hidden, seed=seed + e) for e in range(experts)])
    up = torch.stack([kquant_rows("Q4_K", inter, hidden, seed=seed + 100 + e) for e in range(experts)])
    down = torch.stack([kquant_rows("Q6_K", hidden, inter, seed=seed + 200 + e) for e in range(experts)])
    return gate, up, down


def _reference(x, router, gate, up, down, shared, shared_gate, top_k):
    result = torch.zeros(x.shape, dtype=torch.float64)
    p = (x.double() @ router.double().T).softmax(-1)
    for t in range(x.shape[0]):
        w, ids = p[t].topk(top_k)
        w = w / w.sum()
        for weight, e in zip(w.tolist(), ids.tolist()):
            g = decode_native_rows(gate[e], "Q4_K").double() @ x[t].double()
            u = decode_native_rows(up[e], "Q4_K").double() @ x[t].double()
            a = g * torch.sigmoid(g) * u
            result[t] += weight * (decode_native_rows(down[e], "Q6_K").double() @ a)
        result[t] += torch.sigmoid(x[t].double() @ shared_gate.double()) * shared[t].double()
    return result


def test_routed_experts_evaluator_matches_reference():
    experts, hidden, inter, top_k = 6, 256, 256, 2
    generator = torch.Generator().manual_seed(3)
    x = torch.randn(3, hidden, generator=generator)
    router = torch.randn(experts, hidden, generator=generator) * 0.2
    shared = torch.randn(3, hidden, generator=generator)
    shared_gate = torch.randn(hidden, generator=generator) * 0.1
    gate, up, down = _stacks(experts, hidden, inter)
    got = evaluate(RoutedExperts, (x, router, gate, up, down, shared, shared_gate), top_k=top_k,
                   intermediate_size=inter, gate_encoding="Q4_K", up_encoding="Q4_K", down_encoding="Q6_K")
    assert got.dtype == torch.float32 and tuple(got.shape) == (3, hidden)
    expected = _reference(x, router, gate, up, down, shared, shared_gate, top_k)
    # FP32 projections against an FP64 reference: errors relative to the output scale.
    torch.testing.assert_close(got.double(), expected, rtol=1e-3, atol=1e-5 * float(expected.abs().max()))


def _int8_block32(v):
    """The evaluator's int8_block32 rounding: per 32 values scale = amax / 127, codes rounded to nearest even."""
    blocks = v.float().reshape(-1, 32)
    scale = blocks.abs().amax(-1, keepdim=True) / 127.0
    inverse = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    return (torch.clamp(torch.round(blocks * inverse), -127, 127) * scale).reshape(v.shape).double()


def test_routed_experts_int8_block32_evaluator():
    # llama.cpp Hexagon style int8 activations per 32: each projection input rounded before its product.
    experts, hidden, inter, top_k = 6, 256, 256, 2
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(2, hidden, generator=generator)
    router = torch.randn(experts, hidden, generator=generator) * 0.2
    shared = torch.randn(2, hidden, generator=generator)
    shared_gate = torch.randn(hidden, generator=generator) * 0.1
    gate, up, down = _stacks(experts, hidden, inter, seed=7)
    common = dict(top_k=top_k, intermediate_size=inter, gate_encoding="Q4_K", up_encoding="Q4_K", down_encoding="Q6_K")
    got = evaluate(RoutedExperts, (x, router, gate, up, down, shared, shared_gate), activation_quantization="int8_block32",
                   **common)
    expected = torch.zeros(x.shape, dtype=torch.float64)
    p = (x.double() @ router.double().T).softmax(-1)
    for t in range(x.shape[0]):
        w, ids = p[t].topk(top_k)
        w = w / w.sum()
        xq = _int8_block32(x[t])
        for weight, e in zip(w.tolist(), ids.tolist()):
            g = decode_native_rows(gate[e], "Q4_K").double() @ xq
            u = decode_native_rows(up[e], "Q4_K").double() @ xq
            a = g * torch.sigmoid(g) * u
            expected[t] += weight * (decode_native_rows(down[e], "Q6_K").double() @ _int8_block32(a))
        expected[t] += torch.sigmoid(x[t].double() @ shared_gate.double()) * shared[t].double()
    torch.testing.assert_close(got.double(), expected, rtol=1e-3, atol=1e-4 * float(expected.abs().max()))
    plain = evaluate(RoutedExperts, (x, router, gate, up, down, shared, shared_gate), **common)
    assert not torch.equal(got, plain)  # the rounding is applied


def test_routed_experts_rejects_bad_attributes():
    experts, hidden, inter = 4, 256, 256
    x, shared = torch.zeros(1, hidden), torch.zeros(1, hidden)
    router, shared_gate = torch.zeros(experts, hidden), torch.zeros(hidden)
    gate, up, down = _stacks(experts, hidden, inter)
    common = dict(intermediate_size=inter, gate_encoding="Q4_K", up_encoding="Q4_K", down_encoding="Q6_K")
    with pytest.raises(IRSchemaError):
        evaluate(RoutedExperts, (x, router, gate, up, down, shared, shared_gate), top_k=experts + 1, **common)
    with pytest.raises(IRSchemaError):
        evaluate(RoutedExperts, (x, router, gate, up, down, shared, shared_gate), top_k=2,
                 **{**common, "down_encoding": "F16"})


def test_multi_program_dispatch_accepts_chained_requests():
    from flagmega.codegen.cpp import build
    source = build._HEXAGON_DISPATCH
    assert "0xC4A1C4A1u" in source and "ftt_dispatch_one" in source
    # A chained request is decoded into one single-program request per segment.
    assert source.count("memcpy(request + 8, &word, 4)") == 1
