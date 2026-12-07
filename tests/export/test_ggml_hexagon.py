# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""export.ggml_hexagon: the GGUF read through gguf-py, rdata entries named by their bytes, outputs replaced."""

import os

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from flagmega.export.ggml_hexagon import GgufFile, name_entries, write_outputs  # noqa: E402

SHAPES = {"token_embd.weight": (64, 8), "blk.0.attn_norm.weight": (8, ), "blk.1.ffn_up.weight": (24, 8),
          "output_norm.weight": (3, )}


def _values(name, shape):
    seed = sum(map(ord, name))
    return (np.arange(int(np.prod(shape)), dtype=np.float32) * 0.25 + seed).reshape(shape)


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "tiny.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    writer.add_block_count(2)
    for name, shape in SHAPES.items():
        writer.add_tensor(name, _values(name, shape))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_gguf_ranges_and_values(model):
    g = GgufFile(model)
    assert g.value("general.architecture") == "qwen35"
    assert int(g.value("qwen35.block_count")) == 2
    assert g.value("no.such.key", "x") == "x"
    assert set(g.tensors) == set(SHAPES)
    raw = model.read_bytes()
    for name, shape in SHAPES.items():
        data = _values(name, shape).tobytes()
        off, room = g.tensors[name]
        assert off % g.align == 0
        assert raw[off:off + len(data)] == data
        assert g.read(name, 0, len(data)) == data
        assert g.read(name, 4, 8) == data[4:12]
        assert len(data) <= room  # up to the next tensor (alignment padding) or the file end
        assert room < len(data) + g.align or off + room == len(raw)


def test_entries_named_by_bytes(model, tmp_path):
    g = GgufFile(model)
    embd = _values("token_embd.weight", SHAPES["token_embd.weight"]).tobytes()
    up = _values("blk.1.ffn_up.weight", SHAPES["blk.1.ffn_up.weight"]).tobytes()
    derived = bytes(range(96))
    image = tmp_path / "rdata.bin"
    image.write_bytes(embd + up + derived)
    entries = [(0, len(embd)), (len(embd), len(up)), (len(embd) + len(up), len(derived))]
    assert name_entries(g, entries, image) == ["token_embd.weight", "blk.1.ffn_up.weight", None]
    # same size, other bytes: a derived constant, not the tensor
    image.write_bytes(bytes(len(embd)))
    assert name_entries(g, [(0, len(embd))], image) == [None]


def test_outputs_replaced_not_rewritten(tmp_path):
    orig, copy = tmp_path / "orig", tmp_path / "copy"
    orig.mkdir()
    copy.mkdir()
    write_outputs(orig, {"derived.bin": b"old", "manifest.txt": b"m1\n"})
    for name in ("derived.bin", "manifest.txt"):
        os.link(orig / name, copy / name)  # cp -al
    write_outputs(copy, {"derived.bin": b"new", "manifest.txt": b"m2\n"})
    assert (orig / "derived.bin").read_bytes() == b"old"
    assert (orig / "manifest.txt").read_bytes() == b"m1\n"
    assert (copy / "derived.bin").read_bytes() == b"new"
    assert os.stat(orig / "derived.bin").st_nlink == 1
    assert sorted(p.name for p in copy.iterdir()) == ["derived.bin", "manifest.txt"]
