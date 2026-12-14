# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Native GGUF Q4_K / Q5_K / Q6_K weights: block layout, decoding (bit-identical
to gguf-py) and the fp16_hmx (Hexagon HMX) weight contract."""

import os

import numpy as np
import pytest
import torch

from flagmega.ir import DType, tensor_type
from flagmega.ir.ops.math._quantized import (
    BLOCK_BYTES, BLOCK_ELEMENTS, decode_native_rows, decode_native_rows_fp16_hmx, matrix_width,
)
from flagmega.ir.ops.math._block_scaled import block_scaled_linear

KQUANTS = ("Q4_K", "Q5_K", "Q6_K")


def kquant_rows(encoding, rows, k, seed=0):
    """Random rows of `encoding`: random code bytes, finite FP16 scales (incl. zero)."""
    generator = np.random.default_rng(seed)
    blocks = rows * (k // 256)
    raw = generator.integers(0, 256, (blocks, BLOCK_BYTES[encoding]), dtype=np.uint8)
    d = generator.uniform(-0.01, 0.01, blocks).astype(np.float16)
    d[::7] = 0
    if encoding == "Q6_K":
        raw[:, 208:210] = d.view(np.uint8).reshape(blocks, 2)
    else:
        dmin = generator.uniform(0, 0.02, blocks).astype(np.float16)
        raw[:, 0:2] = d.view(np.uint8).reshape(blocks, 2)
        raw[:, 2:4] = dmin.view(np.uint8).reshape(blocks, 2)
    return torch.from_numpy(raw.reshape(rows, (k // 256) * BLOCK_BYTES[encoding]).copy())


def test_kquant_block_layout():
    assert (BLOCK_BYTES["Q4_K"], BLOCK_BYTES["Q5_K"], BLOCK_BYTES["Q6_K"]) == (144, 176, 210)
    assert all(BLOCK_ELEMENTS[e] == 256 for e in KQUANTS)
    for e in KQUANTS:
        assert matrix_width(tensor_type(DType.UINT8, (4, BLOCK_BYTES[e] * 10)), e).fixed_value == 2560


@pytest.mark.parametrize("encoding", KQUANTS)
def test_kquant_decode_matches_gguf_py_bit_for_bit(encoding):
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize
    weight = kquant_rows(encoding, 8, 512, seed=5)
    expected = dequantize(weight.numpy(), getattr(gguf.GGMLQuantizationType, encoding)).astype(np.float32)
    assert np.array_equal(decode_native_rows(weight, encoding).numpy().view(np.uint32), expected.view(np.uint32))


def test_q4_k_fp16_hmx_rounds_scale_and_offset_first():
    # One Q4_K block: d = 1/3 (FP16), dmin = 0.1 (FP16), group 0 scale 5, min 7, codes 0..15 repeating.
    block = np.zeros(144, np.uint8)
    block[0:2] = np.array([1 / 3], np.float16).view(np.uint8)
    block[2:4] = np.array([0.1], np.float16).view(np.uint8)
    block[4], block[8] = 5, 7
    block[16:48] = np.arange(32, dtype=np.uint8) % 16  # group 0 codes (low nibbles), group 1 codes 0
    got = decode_native_rows_fp16_hmx(torch.from_numpy(block.reshape(1, 144).copy()), "Q4_K").numpy()[0, :32]
    d, dmin = np.float16(1 / 3).astype(np.float64), np.float16(0.1).astype(np.float64)
    s, o = np.float16(d * 5), np.float16(dmin * 7)
    codes = np.arange(32) % 16
    expected = (np.float16(codes * s.astype(np.float64)).astype(np.float64) - o.astype(np.float64)).astype(np.float16)
    assert np.array_equal(got, expected.astype(np.float32))


@pytest.mark.parametrize("encoding", KQUANTS)
def test_kquant_fp16_hmx_is_fp16_and_close_to_exact(encoding):
    weight = kquant_rows(encoding, 4, 512, seed=11)
    exact = decode_native_rows(weight, encoding)
    hmx = decode_native_rows_fp16_hmx(weight, encoding)
    assert torch.equal(hmx, hmx.half().float())  # FP16 values
    # Within a few FP16 roundings of the operands of each 16-column group (scale, product, offset):
    # |code * S| and |B| are at most twice the group's largest weight magnitude plus |w|.
    group = exact.abs().reshape(exact.shape[0], -1, 16).amax(-1, keepdim=True)
    group = group.expand(-1, -1, 16).reshape(exact.shape)
    bound = 2 * torch.finfo(torch.float16).eps * (exact.abs() + 2 * group) + 2 ** -24
    assert bool(((hmx - exact).abs() <= bound).all())


def q8_0_rows(rows, k, seed=0):
    """Random Q8_0 rows: finite FP16 scales (incl. zero and negative) and full int8 codes."""
    generator = np.random.default_rng(seed)
    blocks = rows * (k // 32)
    scales = generator.uniform(-0.05, 0.05, blocks).astype(np.float16)
    scales[::17] = 0
    codes = generator.integers(-128, 128, (blocks, 32), dtype=np.int8)
    packed = np.concatenate((scales.view(np.uint8).reshape(blocks, 2), codes.view(np.uint8)), axis=1)
    return torch.from_numpy(packed.reshape(rows, (k // 32) * 34).copy())


def test_q8_0_fp16_hmx_is_the_rounded_exact_decode():
    weight = q8_0_rows(3, 64)
    assert torch.equal(decode_native_rows_fp16_hmx(weight, "Q8_0"), decode_native_rows(weight, "Q8_0").half().float())


@pytest.mark.parametrize("encoding", KQUANTS)
def test_kquant_projection_fp16_hmx_uses_the_contract(encoding):
    weight = kquant_rows(encoding, 32, 512, seed=2)
    value = torch.randn(3, 512)
    scale = torch.ones(1, 4)
    got = block_scaled_linear(value, weight, scale, block_n=128, block_k=128, output_dtype=torch.float32,
                              activation_quantization="fp16_hmx", weight_encoding=encoding)
    expected = (value.half().float() @ decode_native_rows_fp16_hmx(weight, encoding).T).half().float()
    assert torch.equal(got, expected)


@pytest.mark.skipif(not os.environ.get("FLAGMEGA_TEST_KQUANT_GGUF"), reason="set FLAGMEGA_TEST_KQUANT_GGUF to a K-quant .gguf")
def test_kquant_checkpoint_tensors_match_gguf_py():
    gguf = pytest.importorskip("gguf")
    from gguf.quants import dequantize
    reader = gguf.GGUFReader(os.environ["FLAGMEGA_TEST_KQUANT_GGUF"])
    seen = set()
    for tensor in reader.tensors:
        name = tensor.tensor_type.name
        if name not in KQUANTS or name in seen:
            continue
        rows = np.asarray(tensor.data)[:32]
        expected = dequantize(rows, tensor.tensor_type).astype(np.float32)
        decoded = decode_native_rows(torch.from_numpy(rows.copy()), name).numpy()
        assert np.array_equal(decoded.view(np.uint32), expected.view(np.uint32)), tensor.name
        seen.add(name)
    assert seen
