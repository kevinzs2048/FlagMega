# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""probability_rounding online_fp16: the FP16 online softmax (llama.cpp's flash-attention form)."""

import pytest
import torch

from flagmega import ir as fm
from flagmega.errors import IRSchemaError
from flagmega.evaluator import (
    DictWeightResolver, PagedAttentionStateConfig, TorchEvaluator, create_paged_attention_state,
)
from flagmega.importer.numerics.dense_decode import (
    HEXAGON_PREFILL, HEXAGON_PREFILL_FP16_SOFTMAX, DenseDecodeNumerics, dense_decode_numerics,
)
from flagmega.ir.ops.nn.attention.paged_attention import PagedAttention, normalize_paged_attention_attrs


def primitive_module(definition, types, **attrs):
    class Graph(fm.Module):
        def forward(self):
            inputs = tuple(self.input(parameter.name, value_type)
                           for parameter, value_type in zip(definition.input_parameters, types))
            self.function("main", inputs, (definition.construct(*inputs, **attrs, name="output"),))

    return Graph(dialect="high_level", stage="imported", entry="main").build()


HEADS, KV_HEADS, DIM, LENGTH, ROWS = 8, 2, 64, 600, 4


def _attend(rounding, block=256, query_dtype="float32"):
    config = PagedAttentionStateConfig(1, KV_HEADS, DIM, block_size=16, num_blocks=64, cache_dtype=fm.DType.FLOAT16)
    generator = torch.Generator().manual_seed(1)
    key = torch.randn(LENGTH, KV_HEADS, DIM, generator=generator) * 2
    value = torch.randn(LENGTH, KV_HEADS, DIM, generator=generator)
    query = torch.randn(ROWS, HEADS, DIM, generator=generator)
    state = create_paged_attention_state(config)
    state.update(key, cache_kind="key", layer_id=0)
    state.update(value, cache_kind="value", layer_id=0, advance_sequence=True)
    state.slot_mapping.fill_(LENGTH - ROWS)
    extra = {} if rounding == "normalized" else {"probability_rounding": rounding, "softmax_block_size": block}
    module = primitive_module(PagedAttention, (fm.tensor_type(query_dtype, (ROWS, HEADS, DIM)), config.ref_type,
                                               fm.tensor_type("int32", ())),
                              scale=DIM**-0.5, layout=("seq", "head", "dim"), hidden_size=HEADS * DIM, **extra)
    output = TorchEvaluator(DictWeightResolver({})).run(
        module, {"q": query, "state": state, "layer_id": torch.tensor(0, dtype=torch.int32)})[0]
    return output, query, key, value


def _manual_row(query, key, value, length, block):
    """The contract written out for one row and one head."""
    half = torch.float16
    scale2 = (torch.tensor(DIM**-0.5, dtype=torch.float32) * torch.tensor(1.4426950408889634, dtype=torch.float32)).to(half).float()
    maximum, denominator, accumulator = torch.tensor(-float("inf")), torch.tensor(0.0), torch.zeros(DIM)
    for start in range(0, length, block):
        keys, values = key[start:min(start + block, length)].half().float(), value[start:min(start + block, length)]
        score = ((keys @ query.half().float()).half().float() * scale2).half().float()
        updated = torch.maximum(maximum, score.max())
        probability = torch.exp2((score - updated).half().float()).half().float()
        correction = torch.exp2(maximum - updated)
        denominator = denominator * correction + probability.sum()
        accumulator = accumulator * correction + (probability @ values.half().float()).half().float()
        maximum = updated
    return accumulator / denominator


def test_online_fp16_follows_its_contract():
    output, query, key, value = _attend("online_fp16")
    groups = HEADS // KV_HEADS
    for row in range(ROWS):
        for head in range(HEADS):
            expected = _manual_row(query[row, head], key[:, head // groups], value[:, head // groups],
                                   LENGTH - ROWS + row + 1, 256)
            torch.testing.assert_close(output[row, head], expected, rtol=0, atol=0)


def test_online_fp16_is_close_to_the_exact_softmax():
    exact = _attend("normalized")[0]
    fp16 = _attend("online_fp16")[0]
    assert not torch.equal(exact, fp16)
    torch.testing.assert_close(fp16, exact, rtol=0, atol=4e-3)


def test_online_fp16_schema():
    attrs = normalize_paged_attention_attrs({"scale": 0.125, "layout": ("seq", "head", "dim"), "hidden_size": 64,
                                             "probability_rounding": "online_fp16", "softmax_block_size": 256})
    assert attrs["probability_rounding"] == "online_fp16" and attrs["softmax_block_size"] == 256
    with pytest.raises(IRSchemaError, match="online_fp16"):
        normalize_paged_attention_attrs({"scale": 0.125, "layout": ("seq", "head", "dim"), "hidden_size": 64,
                                         "probability_rounding": "online_fp8"})
    with pytest.raises(IRSchemaError, match="FP16 or FP32 queries"):
        _attend("online_fp16", query_dtype="bfloat16")


def test_fp16_softmax_profile():
    profile = dense_decode_numerics("hexagon-prefill-fp16-softmax")
    assert profile is HEXAGON_PREFILL_FP16_SOFTMAX
    assert (profile.attention_probability, profile.attention_softmax_block) == ("online_fp16", 256)
    assert (HEXAGON_PREFILL.attention_probability, HEXAGON_PREFILL.attention_softmax_block) == ("normalized", 64)
    for field in ("hidden", "normalized", "projection_output", "activation_quantization",
                  "gate_activation_quantization", "head_activation_quantization", "kv_cache", "convolution_state"):
        assert getattr(profile, field) == getattr(HEXAGON_PREFILL, field)
    with pytest.raises(ValueError, match="attention probability"):
        DenseDecodeNumerics("bad", attention_probability="online_fp8")


def test_only_hexagon_partial_attention_states_online_fp16():
    from flagmega.targets.hexagon import HEXAGON_V73, hexagon_implementation_model
    from flagmega.targets.portable_triton_implementations import portable_triton_implementation_model
    portable = [i for i in portable_triton_implementation_model().implementations if i.family == "paged_attention_partial"]
    hexagon = [i for i in hexagon_implementation_model(HEXAGON_V73).implementations if i.family == "paged_attention_partial"]
    assert portable and hexagon
    assert not any(i.facts.get("online_fp16_probabilities") for i in portable)
    assert all(i.facts.get("online_fp16_probabilities") for i in hexagon)
