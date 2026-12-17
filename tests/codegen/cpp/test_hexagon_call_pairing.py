# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Hexagon call pairing: an injection add may only run late when every call up to its consumer knows about it."""

import pytest

from flagmega.codegen.cpp.hexagon_fusion import _pair_hc_fusions

ROWS, COLUMNS = 64, 2048
SIZE = ROWS * COLUMNS


def _block(slot):
    return f"block_local_data + {slot * SIZE}"


def _calls(gap=0, **stats):
    local = {"variant": "local"}
    calls = [
        {"family": "broadcast_to", **local, "source": "inject", "result": _block(0), "capacity": SIZE},
        {"family": "broadcast_to", **local, "source": "hidden", "result": _block(1), "capacity": SIZE},
        {"family": "elementwise", "variant": "mul", "lhs": _block(0), "rhs": _block(1), "result": _block(2),
         "local_capacity": SIZE},
        {"family": "elementwise", "variant": "add", "lhs": "streams", "rhs": _block(2), "result": _block(3),
         "local_capacity": SIZE},
        {"family": "norm_stats", **local, "source": _block(3), "result": _block(4), "outer_capacity": ROWS,
         "reduction_capacity": COLUMNS, "row_stats_from_add": True, **stats},
        {"family": "norm_apply", **local, "source": _block(3), "stats": _block(4), "result": _block(5),
         "local_capacity": SIZE, "normalization_size": COLUMNS},
        {"family": "broadcast_to", **local, "source": "gate", "result": _block(6), "capacity": SIZE},
        {"family": "elementwise", "variant": "mul", "lhs": _block(5), "rhs": _block(6), "result": _block(7),
         "local_capacity": SIZE},
    ]
    ordinals = [i if i < 4 else i + gap for i in range(len(calls))]
    return [{"symbol": f"_flagmega_decoder_call_{i}_kernel", "ordinal": i, **call} for i, call in zip(ordinals, calls)]


def _pair(calls):
    descriptor = {"render_calls": calls}
    _pair_hc_fusions(descriptor)
    return descriptor["render_calls"]


def test_add_and_stats_are_deferred_together():
    paired = _pair(_calls())
    assert paired[3]["hc_consume_inj_add"] and paired[3]["hc_defer_inj_add"]
    assert paired[4]["hc_defer_pending_stats"]
    assert paired[5]["hc_defer_norm_to_tile_mul"] and paired[7]["hc_consume_tile_mul"]


@pytest.mark.parametrize("stats", [
    {"row_stats_from_add": False},            # computes its own sums, so it reads the add's result
    {"reduction_capacity": COLUMNS // 2},     # other row length than the norm
    {"source": "streams"},                    # not the add's result
])
def test_add_runs_in_place_when_the_stats_do_not_match(stats):
    paired = _pair(_calls(**stats))
    assert paired[3]["hc_consume_inj_add"]
    assert not any(call.get("hc_defer_inj_add") or call.get("hc_defer_pending_stats") for call in paired)


def test_add_runs_in_place_when_a_call_lies_between():
    paired = _pair(_calls(gap=1))
    assert paired[3]["hc_consume_inj_add"]
    assert not any(call.get("hc_defer_inj_add") or call.get("hc_defer_pending_stats") for call in paired)
