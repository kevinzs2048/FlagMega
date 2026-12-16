# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Non-GPU unit tests and hygiene gates for AMD RDNA3.5 runtime modules."""

from __future__ import annotations

import pathlib
import re
import struct

import numpy as np
import pytest
import torch

from flagmega.runtime import amd_int4_gs32_engine as engine_mod
from flagmega.runtime.host_staging import ngram_rows

RUNTIME_DIR = pathlib.Path(engine_mod.__file__).resolve().parent
REPO_ROOT = RUNTIME_DIR.parents[2]


def _encode_varint(val: int) -> bytes:
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_len_delim(field_num: int, payload: bytes) -> bytes:
    tag = (field_num << 3) | 2
    return _encode_varint(tag) + _encode_varint(len(payload)) + payload


def _encode_varint_field(field_num: int, val: int) -> bytes:
    tag = (field_num << 3) | 0
    return _encode_varint(tag) + _encode_varint(val)


def test_find_hipcc_respects_env_override_and_rocm_path(tmp_path, monkeypatch):
    fake_rocm = tmp_path / "rocm_custom"
    fake_bin = fake_rocm / "bin"
    fake_bin.mkdir(parents=True)
    fake_hipcc = fake_bin / "hipcc"
    fake_hipcc.write_text("#!/bin/sh\n")

    monkeypatch.delenv("FLAGMEGA_HIPCC", raising=False)
    monkeypatch.delenv("HIPCC", raising=False)
    monkeypatch.delenv("ROCM_PATH", raising=False)

    monkeypatch.setenv("FLAGMEGA_HIPCC", str(fake_hipcc))
    hipcc, rocm = engine_mod._find_hipcc()
    assert hipcc == str(fake_hipcc.resolve())
    assert rocm == str(fake_rocm.resolve())

    monkeypatch.delenv("FLAGMEGA_HIPCC")
    monkeypatch.setenv("ROCM_PATH", str(fake_rocm))
    hipcc, rocm = engine_mod._find_hipcc()
    assert hipcc == str(fake_hipcc)
    assert rocm == str(fake_rocm)


def test_fp8_e4m3fn_lut_special_values_and_symmetry():
    lut = engine_mod._build_fp8_e4m3fn_lut(2.0, torch.device("cpu")).numpy()
    assert lut.shape == (256,)
    assert lut.dtype == np.float32
    assert lut[0x00] == 0.0
    assert lut[0x80] == 0.0
    assert lut[0x38] == pytest.approx(2.0)
    assert lut[0xB8] == pytest.approx(-2.0)
    assert lut[0x7E] == pytest.approx(896.0)
    assert lut[0xFE] == pytest.approx(-896.0)
    # E4M3FN NaN encodings (0x7F, 0xFF) clamp safely to 0.0
    assert lut[0x7F] == 0.0
    assert lut[0xFF] == 0.0
    # Sign symmetry across all 128 magnitudes
    np.testing.assert_allclose(lut[128:], -lut[:128], atol=0.0, rtol=0.0)


def test_dequant_i4_row_fp32_exact_packing():
    # Packed nibble byte (lo=10 -> +2, hi=5 -> -3) repeated across one 32-element group, scale=0.25
    q4 = np.full((1, 1, 16), (5 << 4) | 10, dtype=np.uint8)
    sc = np.array([[0.25]], dtype=np.float16)
    out = engine_mod._dequant_i4_row_fp32(q4, sc)
    assert out.shape == (32,)
    np.testing.assert_allclose(out[0::2], 0.5)
    np.testing.assert_allclose(out[1::2], -0.75)


def test_onnx_protobuf_initializer_parser_raw_and_external(tmp_path):
    # Build a synthetic ONNX ModelProto with one raw FP32 initializer and one external UINT8 initializer.
    raw_bytes = struct.pack("<2f", 1.5, -2.25)
    t_raw = (
        _encode_varint_field(1, 2)            # dims = [2]
        + _encode_varint_field(2, 1)          # data_type = FLOAT (1)
        + _encode_len_delim(8, b"bias.w")     # name
        + _encode_len_delim(9, raw_bytes)     # raw_data
    )

    def _kv(k: str, v: str) -> bytes:
        return _encode_len_delim(1, k.encode()) + _encode_len_delim(2, v.encode())

    t_ext = (
        _encode_varint_field(1, 4)
        + _encode_varint_field(1, 16)
        + _encode_varint_field(2, 2)          # data_type = UINT8 (2)
        + _encode_len_delim(8, b"layer0.q4")
        + _encode_len_delim(13, _kv("location", "weights.data"))
        + _encode_len_delim(13, _kv("offset", "128"))
        + _encode_len_delim(13, _kv("length", "64"))
        + _encode_varint_field(14, 1)         # data_location = EXTERNAL (1)
    )
    graph_proto = _encode_len_delim(5, t_raw) + _encode_len_delim(5, t_ext)
    model_proto = _encode_len_delim(7, graph_proto)
    onnx_path = tmp_path / "synthetic.onnx"
    onnx_path.write_bytes(model_proto)

    parsed = engine_mod._parse_onnx_initializers(onnx_path)
    assert set(parsed.keys()) == {"bias.w", "layer0.q4"}
    dt_raw, dims_raw, raw_payload, ext_raw = parsed["bias.w"]
    assert (dt_raw, dims_raw, raw_payload, ext_raw) == (1, (2,), raw_bytes, {})

    dt_ext, dims_ext, ext_payload, ext_map = parsed["layer0.q4"]
    assert (dt_ext, dims_ext, ext_payload) == (2, (4, 16), None)
    assert ext_map == {"location": "weights.data", "offset": "128", "length": "64"}


def test_engram_ngram_rows_eos_boundary_padding():
    mults = (131, 257, 521)
    sizes = (1000, 1000, 1000, 1000)
    offsets = (0, 1000, 2000, 3000)
    r_normal = ngram_rows(42, (10, 20), eos=2, multipliers=mults, sizes=sizes, offsets=offsets, heads_per_ngram=2)
    r_after_eos = ngram_rows(42, (10, 2), eos=2, multipliers=mults, sizes=sizes, offsets=offsets, heads_per_ngram=2)
    r_eos_mask = ngram_rows(42, (99, 2), eos=2, multipliers=mults, sizes=sizes, offsets=offsets, heads_per_ngram=2)
    assert len(r_normal) == 4
    # Once EOS appears in recent history, older tokens must be masked to EOS.
    assert r_after_eos == r_eos_mask
    assert r_after_eos != r_normal


def test_amd_runtime_hygiene_no_hardcoded_paths_or_model_leaks():
    amd_files = sorted(list(RUNTIME_DIR.glob("amd_*.py")) + list(RUNTIME_DIR.glob("amd_*.cpp")))
    assert len(amd_files) >= 6
    for path in amd_files:
        text = path.read_text()
        assert "/home/" not in text, f"Hardcoded /home/ path found in {path.name}"
        assert "/tmp/" not in text, f"Hardcoded /tmp/ path found in {path.name}"
        assert not re.search(r"qwen", text, re.I), f"Model-specific identifier found in {path.name}"
        assert "flagmega.importer" not in text, f"Importer dependency found in {path.name}"

    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    assert '"runtime/*.cpp"' in pyproject


@pytest.mark.parametrize(
    ("cpp_name", "py_names"),
    [
        ("amd_int4_gs32_hip.cpp", ("amd_int4_gs32_engine.py",)),
        ("amd_wmma_hip.cpp", ("amd_chunked_prefill.py", "amd_int4_gs32_engine.py")),
        ("amd_mtp_hip.cpp", ("amd_mtp_engine.py", "amd_int4_gs32_engine.py")),
    ],
)
def test_amd_hip_sources_have_no_dead_launchers_or_kernels(cpp_name, py_names):
    cpp = (RUNTIME_DIR / cpp_name).read_text()
    py = "\n".join((RUNTIME_DIR / name).read_text() for name in py_names)
    launchers = [m.group(1) for m in re.finditer(r"\b(?:void|int)\s+(launch_\w+)\s*\(", cpp)]
    assert launchers, f"No launchers found in {cpp_name}"
    dead_launchers = [name for name in launchers if not re.search(r"\b" + re.escape(name) + r"\s*\(", py)]
    assert dead_launchers == [], f"Unused launchers in {cpp_name}: {dead_launchers}"

    cpp_no_comments = re.sub(r"//.*", "", cpp)
    globals_ = [
        m.group(1)
        for m in re.finditer(r"__global__\s+(?:__launch_bounds__\([^)]+\)\s+)?void\s+(\w+)\s*\(", cpp)
    ]
    dead_globals = [name for name in globals_ if len(re.findall(r"\b" + re.escape(name) + r"\b", cpp_no_comments)) <= 1]
    assert dead_globals == [], f"Unused __global__ kernels in {cpp_name}: {dead_globals}"
