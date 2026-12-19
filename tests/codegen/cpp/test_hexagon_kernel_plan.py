# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon: every matrix product gets its one kernel when the program is generated."""

import numpy as np
import pytest

from flagmega.codegen.cpp.hexagon_kernel_plan import (
    _index, plan_hexagon_kernels, plan_interleaved, plan_layout, plan_product)


def _product(tokens, rows, width, activation="int16_block32", **changes):
    return {"family": "block_fp8", "variant": "simt", "symbol": "p", "weight_encoding": "Q8_0", "local_m": tokens,
            "local_n_capacity": rows, "k": width, "activation_quantization": activation,
            "n_mask": f"(linear_row < {tokens}) & (local_n_offsets < {rows})",
            "destination_offset": f"linear_row * {rows} + local_n_offsets",
            "weight_row_offset": f"local_n_offsets * {width // 32 * 34}", **changes}


def _plan(call):
    descriptor = {"render_calls": [call]}
    plan_hexagon_kernels(descriptor)
    return descriptor["render_calls"][0].get("hexagon_kernel"), descriptor["hexagon_scalar_calls"]


@pytest.mark.parametrize("tokens, rows, activation, kernel, entry", [
    (1, 256, "int16_block32", "hvx_row", "q8_0_rows"),
    (1, 4, "int16_block32", "hvx_row_small", "q8_0_rows"),
    (2, 256, "int16_block32", "hvx_rows", "q8_0_rows_m"),
    (2, 4, "int16_block32", "hvx_rows_small", "q8_0_rows_m"),
    (1024, 256, "fp16_hmx", "hmx_rows", "q8_0_hmx_rows"),
    (1024, 4, "fp16_hmx", "hmx_rows_small", "q8_0_hmx_rows"),
])
def test_the_row_count_chooses_the_kernel(tokens, rows, activation, kernel, entry):
    plan, scalar = _plan(_product(tokens, rows, 8192, activation))
    assert (plan["name"], plan["entry"]) == (kernel, entry)
    assert not scalar


@pytest.mark.parametrize("changes", [
    {"n_mask": "local_n_offsets < 255"},                  # a row that is not computed
    {"destination_offset": "local_n_offsets * 2"},        # results with gaps
    {"weight_row_offset": "local_n_offsets * 9000"},      # weight rows apart
    {"weight_encoding": "IQ4_XS"},
    {"k": 8200},
    {"n_mask": "local_n_offsets < somewhere"},
])
def test_a_product_without_a_kernel_is_listed_with_its_reason(changes):
    plan, scalar = _plan(_product(1, 256, 8192, **changes))
    assert plan is None
    assert scalar[0]["call"] == "p" and scalar[0]["reason"]


@pytest.mark.parametrize("tokens, steps", [(1, None), (2, True), (4, True), (512, None)])
@pytest.mark.parametrize("family", ["gdn_convolution", "gdn_recurrent", "routed_experts"])
def test_a_step_of_a_few_rows_runs_stateful_kernels_row_by_row(family, tokens, steps):
    descriptor = {"render_calls": [{"family": family, "tokens": tokens}]}
    plan_hexagon_kernels(descriptor)
    assert descriptor["render_calls"][0].get("row_steps") == steps


@pytest.mark.parametrize("rows, steps", [(1, None), (2, True), (4, True), (512, None)])
def test_a_step_of_a_few_rows_attends_row_by_row(rows, steps):
    call = {"family": "paged_attention_partial", "context_shards": 1, "num_query_heads": 16, "local_capacity": 16 * rows}
    descriptor = {"render_calls": [call]}
    plan_hexagon_kernels(descriptor)
    assert descriptor["render_calls"][0].get("row_steps") == steps


@pytest.mark.parametrize("rows", [1, 2, 4])
def test_each_row_of_an_interleaved_projection_has_its_own_place(rows):
    """Row 1 used to be written over row 0: the template looked the offsets up for row 0 only."""
    call = {"family": "interleaved_projection", "variant": "simt", "weight_encoding": "Q8_0", "local_m": rows,
            "activation_quantization": "int16_block32", "local_n_capacity": 128, "k": 64, "n_mask": "True",
            "field": "interleaved_offsets // 64", "destination_0_offset": "interleaved_m * 64 + interleaved_offsets % 64",
            "destination_1_offset": "interleaved_m * 64 + interleaved_offsets % 64"}
    plan, _ = plan_interleaved(call)
    assert plan["blocks"] == [(0, 0), (0, 32), (1, 0), (1, 32)]
    assert plan["stride"] == (64 if rows > 1 else 0)
    assert plan["entry"] == ("q8_0_rows_m" if rows > 1 else "q8_0_rows")


def _elementwise(**changes):
    return {"family": "elementwise", "variant": "mul", "symbol": "e", "local_capacity": 256, "active": "True",
            "lhs_offset": "local_offsets", "rhs_offset": "local_offsets", "result_offset": "local_offsets", **changes}


@pytest.mark.parametrize("changes", [
    {},
    {"active": "(shard_y == 0) & (shard_x == 0)"},
    {"lhs_offset": "(local_offsets // 32) * 32 + local_offsets % 32 + 64"},
    {"variant": "silu", "rhs_offset": None},
])
def test_an_elementwise_call_over_plain_runs_needs_no_check_when_it_runs(changes):
    descriptor = {"render_calls": [_elementwise(**changes)]}
    plan_hexagon_kernels(descriptor)
    assert descriptor["render_calls"][0]["hexagon_dense"] and not descriptor["hexagon_scalar_calls"]


@pytest.mark.parametrize("changes", [
    {"active": "local_offsets < 255"},
    {"rhs_offset": "local_offsets % 128"},
    {"result_offset": "local_offsets * 2"},
    {"lhs_offset": "somewhere"},
    {"local_capacity": None},
])
def test_an_elementwise_call_with_gaps_is_listed_with_its_reason(changes):
    descriptor = {"render_calls": [_elementwise(**changes)]}
    plan_hexagon_kernels(descriptor)
    assert "hexagon_dense" not in descriptor["render_calls"][0]
    assert descriptor["hexagon_scalar_calls"][0]["call"] == "e"


NORM_STATS = {"family": "norm_stats", "variant": "local", "source": "x", "outer_capacity": 8, "reduction_capacity": 64,
              "outer_active": "norm_outer_index < 8", "writer_active": "True", "source_active": "True",
              "source_offset": "norm_outer_index * 64 + norm_reduction_offsets", "result_offsets": ["norm_outer_index"]}
NORM_APPLY = {"family": "norm_apply", "variant": "local", "source": "x", "local_capacity": 256, "normalization_size": 64,
              "active": "True", "writer_active": "True", "source_offset": "norm_apply_local_offsets",
              "result_offset": "norm_apply_local_offsets", "scale_offset": "norm_apply_local_offsets % 64",
              "bias_offset": "norm_apply_local_offsets % 64", "stats_square_sum_offset": "norm_apply_local_offsets // 64"}
BROADCAST = {"family": "broadcast_to", "variant": "local", "source": "x", "capacity": 512, "active": "True",
             "writer_active": "True", "result_offset": "_fm_offsets", "source_offset": "_fm_offsets % 64"}
REDUCE = {"family": "reduce_sum", "variant": "local", "source": "x", "rows": 128, "capacity": 4, "outer_active": "True",
          "active": "True", "writer_active": "True", "result_offset": "_fm_row",
          "source_offset": "(_fm_row // 64) * 256 + _fm_offsets * 64 + _fm_row % 64"}


@pytest.mark.parametrize("call, changes, expected", [
    (NORM_STATS, {}, {"base": 0, "stride": 64, "results": [(0, 1)]}),
    (NORM_STATS, {"source_offset": "norm_outer_index * 128 + norm_reduction_offsets + 32"}, {"base": 32, "stride": 128}),
    (NORM_APPLY, {}, {"stats_by_row": True}),
    (NORM_APPLY, {"stats_square_sum_offset": "norm_apply_local_offsets // 64 * 2"}, {"stats_by_row": False}),
    (BROADCAST, {}, {"mode": 2, "width": 64, "repeats": 8, "stride": 0}),
    (BROADCAST, {"source_offset": "_fm_offsets // 256 * 64 + _fm_offsets % 64"}, {"mode": 2, "repeats": 4, "stride": 64}),
    (BROADCAST, {"source_offset": "_fm_offsets // 64 + 3"}, {"mode": 1, "source": 3, "width": 64}),
    (REDUCE, {}, {"source": 0, "result": 0, "step": 64, "mode": 1}),
    (REDUCE, {"rows": 4, "capacity": 64, "source_offset": "_fm_row * 96 + _fm_offsets + 5"},
     {"source": 5, "stride": 96, "mode": 2}),
])
def test_a_layout_is_constants_of_the_generated_program(call, changes, expected):
    plan, reason = plan_layout({**call, **changes})
    assert not reason and {key: plan[key] for key in expected} == expected


@pytest.mark.parametrize("call, changes", [
    (NORM_STATS, {"source_active": "norm_reduction_offsets < 63"}),
    (NORM_STATS, {"source_offset": "norm_outer_index * 64 + norm_reduction_offsets * 2"}),
    (NORM_STATS, {"result_offsets": ["norm_outer_index * norm_outer_index"]}),
    (NORM_STATS, {"source": "x + norm_outer_index"}),
    (NORM_APPLY, {"scale_offset": "0"}),
    (NORM_APPLY, {"stats_square_sum_offset": "norm_apply_local_offsets"}),
    (BROADCAST, {"source_offset": "_fm_offsets % 8"}),
    (BROADCAST, {"result_offset": "511 - _fm_offsets"}),
    (REDUCE, {"source_offset": "_fm_row * 4 + _fm_offsets"}),
    (REDUCE, {"capacity": 64, "active": "_fm_offsets < 63", "source_offset": "_fm_row * 64 + _fm_offsets"}),
])
def test_a_layout_without_a_vector_kernel_is_listed(call, changes):
    descriptor = {"render_calls": [{**call, **changes, "symbol": "l"}]}
    plan_hexagon_kernels(descriptor)
    assert "hexagon_layout" not in descriptor["render_calls"][0]
    assert descriptor["hexagon_scalar_calls"][0]["call"] == "l"


COMBINE = {"family": "paged_attention_combine", "variant": "decode", "context_shards": 1, "local_capacity": 1024,
           "head_dim": 64, "active": "True", "writer_active": "True", "result_offset": "attention_output_offsets",
           "partial_sum_owner": "attention_part + shard_x", "partial_sum_owner_stride": 16,
           "partial_sum_offset": "attention_output_offsets // 64", "partial_accumulator_owner": "attention_part + shard_x",
           "partial_accumulator_owner_stride": 1024, "partial_accumulator_offset": "attention_output_offsets"}
ATTENTION = {"family": "paged_attention_partial", "variant": "decode_t16", "context_shards": 1, "local_capacity": 64,
             "num_query_heads": 16, "active": "True", "head": "attention_state_offsets % 16",
             "query_token": "attention_state_offsets // 16"}
ROTARY = {"family": "rotary_embedding", "variant": "decode", "local_capacity": 128, "head_dim": 64, "active": "True",
          "cosine_writer_active": "True", "sine_writer_active": "True", "dimension_coordinate": "rotary_offsets % 64",
          "token_coordinate": "rotary_offsets // 64", "cosine_offset": "rotary_offsets", "sine_offset": "rotary_offsets"}
GDN = {"family": "gdn_recurrent", "variant": "persistent", "tokens": 4, "local_capacity": 64, "value_heads": 2,
       "value_dim": 32, "active_values": "64", "writer_active": "True", "global_value": "local_values",
       "qkv_token_offset": "gdn_token * 128", "result_token_offset": "gdn_token * 64",
       "z_offset": "recurrent_token * 64 + local_values + 8", "result_offset": "recurrent_token * 64 + local_values"}
CONVOLUTION = {"family": "gdn_convolution", "variant": "persistent", "tokens": 4, "history": 3, "local_capacity": 64,
               "active_channels": "64", "writer_active": "True", "global_channel": "local_channels",
               "weight_offset": "local_channels * 4", "source_offset": "token_index * 64 + local_channels",
               "result_offset": "token_index * 64 + local_channels"}
EXPERTS = {"family": "routed_experts", "variant": "hvx", "tokens": 4, "hidden": 64, "value_row": "ftt_token * 64",
           "shared_row": "ftt_token * 64"}


@pytest.mark.parametrize("call, expected", [
    (COMBINE, {"result": 0, "sum": 0, "accumulator": 0}), (ATTENTION, {}), (ROTARY, {}), (GDN, {"stride": 64}),
    ({**GDN, "tokens": 1, "z_offset": "local_values", "result_offset": "local_values"}, {"stride": 64}),
    (CONVOLUTION, {}), (EXPERTS, {}),
])
def test_stateful_layouts_are_planned(call, expected):
    assert plan_layout(call) == (expected, "")


@pytest.mark.parametrize("call, changes", [
    (COMBINE, {"partial_sum_offset": "attention_output_offsets // 32"}),
    (COMBINE, {"context_shards": 2}),
    (ATTENTION, {"head": "attention_state_offsets // 4", "query_token": "attention_state_offsets % 4"}),
    (ROTARY, {"sine_offset": "127 - rotary_offsets"}),
    (GDN, {"active_values": "63"}),
    (GDN, {"z_offset": "recurrent_token * 128 + local_values"}),
    (GDN, {"qkv_token_offset": "gdn_token * gdn_token * 128"}),
    (CONVOLUTION, {"history": 0}),
    (CONVOLUTION, {"source_offset": "token_index + local_channels * 4"}),
    (EXPERTS, {"shared_row": "ftt_token * 96"}),
])
def test_stateful_layouts_that_are_not_dense_have_a_reason(call, changes):
    plan, reason = plan_layout({**call, **changes})
    assert plan is None and reason


def _qkv(**changes):
    """Two tokens, four query and two key heads of 64 values, 32 of them rotated."""
    def head(name, heads, base):
        row, at = f"qkv_{name}_outer_index", f"qkv_{name}_element_offsets"
        partner = f"tl.where({at} >= 32, {at}, tl.where({at} < 32 // 2, {at} + 32 // 2, {at} - 32 // 2))"
        angle = f"{row} // {heads} * 32 + {at}"
        return {"outer_capacity": 2 * heads, "apply_capacity": 64, "head_dim": 64, "rotary_dim": 32, "use_mean": False,
                "round_before_scale": False, "compute_active": "True", "stats_active": "True", "apply_active": "True",
                "writer_active": "True", "input_offset": f"{row} * 64 + {at} + {base}",
                "partner_offset": f"{row} * 64 + {partner} + {base}", "scale_offset": at, "bias_offset": at,
                "partner_scale_offset": partner, "partner_bias_offset": partner, "dimension": at, "cosine_offset": angle,
                "sine_offset": angle, "stats_square_sum_offset": row}
    q = {**head("q", 4, 0), "output_active": "True", "output_offset": "qkv_q_outer_index * 64 + qkv_q_element_offsets"}
    k = {**head("k", 2, 7), "cache_token": "qkv_k_outer_index // 2",
         "cache_offset": "qkv_k_cache_physical_block * 9999 + a_layer_id * 9999 + (qkv_k_outer_index % 2) * 64 + qkv_k_element_offsets"}
    v = {"capacity": 256, "active": "True", "compute_active": "True", "writer_active": "True", "input_offset": "qkv_v_offsets",
         "cache_token": "qkv_v_offsets // 128", "cache_offset": "qkv_v_cache_block_offset * 128 + qkv_v_offsets % 128"}
    call = {"family": "qkv_rope_with_cache", "variant": "decode", "num_tokens": 2, "num_kv_heads": 2, "v_head_dim": 64,
            "k_cache_head": "qkv_k_outer_index % 2", "v_cache_head": "qkv_v_offsets // 64 % 2",
            "v_cache_dim": "qkv_v_offsets % 64", "q": q, "k": k, "v": v}
    for path, value in changes.items():
        name, field = path.split("__")
        call[name] = {**call[name], field: value}
    return call


def test_the_fused_qkv_layout_is_planned():
    plan, reason = plan_layout(_qkv())
    assert not reason
    assert plan["q"] == {"input": 0, "stats": 0, "cosine": 0, "cosine_rows": 4, "cosine_step": 32, "output": 0}
    assert plan["k"]["input"] == 7 and plan["k"]["cosine_rows"] == 2 and plan["v"] == {"input": 0}


@pytest.mark.parametrize("changes", [
    {"q__use_mean": True},
    {"q__partner_offset": "qkv_q_outer_index * 64 + (qkv_q_element_offsets ^ 1)"},
    {"q__output_offset": "qkv_q_outer_index * 65 + qkv_q_element_offsets"},
    {"k__cache_offset": "(qkv_k_outer_index % 2) + qkv_k_element_offsets * 2"},
    {"k__cosine_offset": "qkv_k_element_offsets"},
    {"v__cache_token": "qkv_v_offsets // 64"},
])
def test_an_unusual_qkv_layout_has_a_reason(changes):
    plan, reason = plan_layout(_qkv(**changes))
    assert plan is None and reason


def test_a_build_can_refuse_calls_that_run_scalar_loops(monkeypatch):
    from types import SimpleNamespace

    from flagmega.codegen.cpp.renderer import _require_hexagon_kernels
    from flagmega.errors import CodegenError

    module = SimpleNamespace(stage="codegen")
    descriptor = {"render_calls": [_elementwise(rhs_offset="local_offsets % 128")]}
    plan_hexagon_kernels(descriptor)
    monkeypatch.delenv("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", raising=False)
    _require_hexagon_kernels(descriptor, module)
    monkeypatch.setenv("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", "1")
    with pytest.raises(CodegenError, match="rhs_offset"):
        _require_hexagon_kernels(descriptor, module)
    _require_hexagon_kernels({"hexagon_scalar_calls": []}, module)


@pytest.mark.parametrize("expression, names, value", [
    ("(a + 3) * 4 - a // 2 % 5", {"a": 7}, 37),
    ("(a < 8) & (b >= 2)", {"a": 7, "b": 1}, False),
    ("0 <= a < 8 and not b", {"a": 7, "b": 0}, True),
    ("a if b else -a", {"a": 7, "b": 0}, -7),
    ("b != 0 and a // b > 1", {"a": 7, "b": 0}, False),
    ("a == 0 or a >> 1 == 3 | 0", {"a": 7}, True),
])
def test_index_expressions_have_their_python_value(expression, names, value):
    assert _index(expression)(names) == value


def test_index_expressions_take_arrays():
    at = np.arange(6)
    assert _index("tl.where(i < 3, i, i - 3) * 2 + 1")({"i": at}).tolist() == [1, 3, 5, 1, 3, 5]


@pytest.mark.parametrize("expression", ["__import__('os')", "a.b", "open('x')", "[a]", "tl.where(a, b)", "'text'", "lambda: 1"])
def test_index_expressions_are_arithmetic_only(expression):
    with pytest.raises(SyntaxError):
        _index(expression)


def test_an_unknown_name_is_a_name_error():
    with pytest.raises(NameError):
        _index("a + missing")({"a": 1})
