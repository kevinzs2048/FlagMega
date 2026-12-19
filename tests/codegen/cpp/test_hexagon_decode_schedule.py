# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon decode: hyper-connection mixes run as one job, and products load the weights of the product after them."""

import pytest

from flagmega.codegen.cpp.hexagon_fusion import apply_hexagon_fusions
from flagmega.export.hexagon_chunks import report_finished_chunks


def _at(offset):
    return f"(block_local_data.to(tl.pointer_type(tl.float32)) + {offset})"


def _product(weight, rows, columns, source, result):
    return {"family": "block_fp8", "variant": "simt", "weight_encoding": "Q8_0", "weight": weight, "local_m": 1,
            "local_n_capacity": rows, "k": columns, "value": f"({source} + 0)", "value_row": f"({source} + 0)",
            "activation_quantization": "int16_block32", "result": result}


def _element(variant, lhs, result, capacity, rhs=None, **fields):
    return {"family": "elementwise", "variant": variant, "lhs": lhs, "result": result, "local_capacity": capacity,
            **({"rhs": rhs} if rhs else {}), **fields}


def _spread(source, result):
    return {"family": "broadcast_to", "variant": "local", "source": source, "result": result, "capacity": 8192,
            "active": "True", "writer_active": "True", "result_offset": "_fm_offsets", "source_offset": "_fm_offsets"}


def _mix(prefix, streams, at, mixed):
    """(mix, inject) calls of one block: scratch from offset ``at`` on, the output in ``mixed``."""
    stats, normed, tiled, scaled, gate, summed, gates = (_at(at + 10000 * i) for i in range(7))
    return [
        {"family": "norm_stats", "variant": "local", "source": streams, "result": stats, "outer_capacity": 4,
         "reduction_capacity": 2048},
        {"family": "norm_apply", "variant": "local", "source": streams, "stats": stats, "scale": "scale", "bias": "bias",
         "result": normed, "local_capacity": 8192, "normalization_size": 2048, "epsilon": "1e-06"},
        _spread(f"{prefix}_tile", tiled),
        _element("mul", normed, scaled, 8192, rhs=tiled),
        _product(f"{prefix}_down", 256, 8192, scaled, stats),
        _element("scale", stats, normed, 256, scale=0.25),
        _element("silu", normed, stats, 256),
        _product(f"{prefix}_up", 8192, 256, stats, gate),
        _element("sigmoid", gate, normed, 8192),
        _element("mul", scaled, gate, 8192, rhs=normed),
        {"family": "reduce_sum", "variant": "local", "source": gate, "result": summed, "rows": 2048, "capacity": 4},
        _element("scale", summed, mixed, 2048, scale=0.25),
    ], [
        _product(f"{prefix}_inject", 4, 8192, scaled, stats),
        _element("scale", stats, summed, 4, scale=0.25),
        {"family": "pad", "variant": "local", "source": summed, "result": stats},
        _element("sigmoid", stats, summed, 32),
        _element("scale", summed, stats, 4, scale=2.0),
        _spread(stats, gates),
    ]


def _layer(**changes):
    hidden, block, after = _at(0), _at(200000), _at(210000)
    attention_mix, attention_inject = _mix("attention", "hidden", 1000, hidden)
    ffn_mix, ffn_inject = _mix("ffn", after, 100000, hidden)
    gates = attention_inject[-1]["result"]
    calls = [
        *attention_mix,
        _product("qkv", 8192, 2048, hidden, _at(220000)),
        {"family": "gdn_convolution", "variant": "persistent"},
        _product("z", 4096, 2048, hidden, _at(230000)),
        {"family": "gdn_recurrent", "variant": "persistent", "b_weight": "b", "a_weight": "a", "value_heads": 32,
         "projection_dim": 2048, "result": _at(240000)},
        *attention_inject,
        _product("out", 2048, 4096, _at(240000), block),
        _spread(block, _at(250000)),
        _element("mul", gates, _at(260000), 8192, rhs=_at(250000)),
        _element("add", "hidden", after, 8192, rhs=_at(260000)),
        *ffn_mix[:4], *ffn_inject, *ffn_mix[4:],
        {"family": "matmul_glu", "variant": "simt", "weight_encoding": "Q8_0", "gate_weight": "shared_gate",
         "up_weight": "shared_up", "local_m": 1, "local_n_capacity": 512, "k": 2048, "result": _at(270000)},
        _product("shared_down", 2048, 512, _at(270000), _at(280000)),
        {"family": "routed_experts", "variant": "hvx", "has_shared_gate": True, "experts": 256, "hidden": 2048, "tokens": 1,
         "pointers": {"router_weight": "router"}, "result": _at(290000)},
    ]
    for index, change in changes.items():
        calls[int(index[1:])].update(change)
    calls = [{"symbol": f"_flagmega_layer_call_{i}_kernel", "ordinal": i, **call} for i, call in enumerate(calls)]
    descriptor = {"render_calls": calls}
    apply_hexagon_fusions(descriptor)
    return descriptor


def _blocks(descriptor):
    return [call["hc_decode"] for call in descriptor["render_calls"] if "hc_decode" in call]


def test_both_mixes_of_a_layer_become_jobs():
    descriptor = _layer()
    attention, ffn = _blocks(descriptor)
    assert (attention["streams"], attention["down"], attention["up"], attention["inject"]) == (
        "hidden", "attention_down", "attention_up", "attention_inject")
    assert "previous" not in attention
    # The second takes the residual of the first into its first pass over the rows.
    assert ffn["previous"] == attention["name"]
    assert (ffn["streams"], ffn["block"], ffn["after"]) == ("hidden", _at(200000), _at(210000))
    covered = [call.get("hc_decode_covers") for call in descriptor["render_calls"]]
    assert covered.count(attention["name"]) == 18 and covered.count(ffn["name"]) == 21


def test_an_intermediate_read_outside_the_mix_keeps_the_operators():
    # The convolution reads the normed streams: they must exist.
    descriptor = _layer(i13={"source": _at(1000 + 30000)})
    assert not any(block["down"] == "attention_down" for block in _blocks(descriptor))


def test_products_load_the_weights_after_them():
    loads = {call.get("weight", call.get("gate_weight", call["family"])): call["weights_next"]["weight"]
             for call in _layer()["render_calls"] if "weights_next" in call}
    assert loads == {"qkv": "z", "z": "b", "gdn_recurrent": "out", "shared_gate": "shared_down", "shared_down": "router"}


@pytest.mark.parametrize("change", [{"local_m": 8}, {"weight_encoding": "Q4_K"}])
def test_other_products_neither_take_nor_start_loads(change):
    calls = _layer(i14=change)["render_calls"]
    assert "weights_next" not in calls[12] and "weights_next" not in calls[14]


def test_chunks_are_reported_behind_their_last_reader():
    source = "\n".join(["static unsigned char *ftt_rdata_chunk[2];", "FTT_GLOBAL void flagmega_main(", ") {",
                        "    layer(ftt_rdata_chunk[0]);", "    layer(ftt_rdata_chunk[0], ftt_rdata_chunk[1]);",
                        "    layer(ftt_rdata_chunk[1]);", "}"])
    lines = report_finished_chunks(source).split("\n")
    assert [line for line in lines if "chunk_done(ftt" in line] == [
        "    if (ftt_hexagon_chunk_done) ftt_hexagon_chunk_done(ftt_rdata_chunk[0]);"]
    assert "ftt_hexagon_chunk_done" in lines[lines.index("    layer(ftt_rdata_chunk[0], ftt_rdata_chunk[1]);") + 1]


def test_every_run_of_a_shared_layer_function_has_its_inject_memory():
    layer = _layer()["render_calls"]
    events = [{"kind": "kernel", "symbol": call["symbol"]} for call in layer]
    call = {"kind": "function_call", "callee": "layer"}
    descriptor = {"render_calls": layer, "entry_events": [call, call, call],
                  "device_functions": [{"function": "layer", "schedule": {"consumer_events": events}}]}
    apply_hexagon_fusions(descriptor)
    assert descriptor["hexagon_hc_matrices"] == 6  # two mixes per layer


@pytest.mark.parametrize("rows", [2, 4])
def test_a_step_of_a_few_rows_loads_ahead_like_one_row(rows):
    calls = _layer(i14={"local_m": rows})["render_calls"]
    assert calls[12]["weights_next"]["weight"] == "z"
