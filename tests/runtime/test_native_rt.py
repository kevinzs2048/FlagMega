# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega runtime C API (runtime/native): the prefill planner the Python backend and the ggml-flagos provider share."""

import pytest

native_rt = pytest.importorskip("flagmega.runtime.native_rt")

SIZES = (288, 256, 224, 192, 160, 128, 96, 64, 32, 16, 8, 4, 2)


@pytest.fixture(scope="module")
def plan():
    try:
        native_rt.library()
    except RuntimeError as error:
        pytest.skip(str(error))
    return native_rt.plan_prefill


def test_exact_plan(plan):
    # without logits from the chunks the last token runs on the decode parts
    assert plan(300, 8192, [(s, 0.0) for s in SIZES]) == [(288, 288), (8, 8), (2, 2), (None, 1), (None, 1)]
    assert plan(300, 8192, [(s, 0.0) for s in SIZES], logits=True) == [(288, 288), (8, 8), (4, 4)]


def test_padded_tail(plan):
    assert plan(300, 8192, [(s, 0.0) for s in SIZES], padding=True, logits=True) == [(288, 288), (16, 12)]


def test_padding_stays_inside_the_context(plan):
    assert plan(300, 300, [(s, 0.0) for s in SIZES], padding=True, logits=True) == [(288, 288), (8, 8), (4, 4)]


def test_measured_costs_pick_the_cheaper_plan(plan):
    # 256 rows: one padded 320-row call (100) beats 2 x 128 (120)
    progs = [(320, 100.0), (128, 60.0), (2, 5.0)]
    assert plan(256, 8192, progs, 40.0, measured=True, padding=True, logits=True) == [(320, 256)]
    # and loses when two 128-row calls are cheaper (2 x 45 = 90)
    progs = [(320, 100.0), (128, 45.0), (2, 5.0)]
    assert plan(256, 8192, progs, 40.0, measured=True, padding=True, logits=True) == [(128, 128), (128, 128)]


def test_one_token_is_a_decode_step(plan):
    assert plan(1, 8192, [(s, 0.0) for s in SIZES], padding=True, logits=True) == [(None, 1)]


def test_kv_set_length_llama_layout():
    # one block of the whole capacity (llama.cpp's layout): the slot is the position
    for length in (0, 1, 255, 4096, 18431):
        assert native_rt.kv_set_length(length, 18432, [0]) == (length, length)
    assert native_rt.kv_set_length(18432, 18432, [0]) == (18432, 18432)  # full: no next slot


def test_kv_set_length_paged():
    assert native_rt.kv_set_length(0, 256, [3, 1, 2]) == (0, 768)
    assert native_rt.kv_set_length(257, 256, [3, 1, 2]) == (257, 257)
    assert native_rt.kv_set_length(600, 256, [3, 1, 2]) == (600, 600)
    assert native_rt.kv_set_length(513, 256, [3, 1, 0]) == (513, 1)


def test_kv_set_length_refuses():
    for args in ((-1, 256, [0]), (257, 256, [0]), (0, 256, [-1]), (10, 0, [0])):
        try:
            native_rt.kv_set_length(*args)
        except ValueError:
            continue
        raise AssertionError(f"accepted {args}")
