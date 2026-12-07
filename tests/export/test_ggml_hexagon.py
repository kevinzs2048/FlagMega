# Copyright 2025- FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""export.ggml_hexagon: the GGUF read through gguf-py, rdata entries named by declared ranges or bytes, outputs
replaced."""

import os

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from flagmega.export.ggml_hexagon import (GgufFile, declared_names, library_chunks, name_entries, read_chunks,  # noqa: E402
                                          write_outputs)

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


def _v5_index(g, sha, programs):
    """A v5-shaped index: entry k at offset 4096 * k; programs[k] = (tensor name, byte offset into it, nbytes)."""
    entries, progs = [], []
    for k, (name, skip, n) in enumerate(programs):
        entries.append({"buffer": f"b{k}", "key": f"w{k}", "offset": 4096 * k, "nbytes": n})
        progs.append({"buffer": f"b{k}", "transforms": [], "ranges": [[4096 * k, n]],
                      "operands": [{"source": 0, "offset": g.tensors[name][0] + skip, "nbytes": n}]})
    entries.append({"buffer": "d", "key": "derived", "offset": 4096 * len(programs), "nbytes": 16})
    return {"sources": [{"sha256": sha, "nbytes": g.path.stat().st_size}], "entries": entries, "programs": progs}


def test_entries_named_by_declared_ranges(model):
    import hashlib
    g = GgufFile(model)
    assert g.sha256() == hashlib.sha256(model.read_bytes()).hexdigest()
    whole = [(name, 0, g.nbytes[name]) for name in ("token_embd.weight", "blk.1.ffn_up.weight")]
    assert declared_names(g, _v5_index(g, g.sha256(), whole), "t") == {0: "token_embd.weight",
                                                                       4096: "blk.1.ffn_up.weight"}
    with pytest.raises(SystemExit, match="another GGUF"):
        declared_names(g, _v5_index(g, "0" * 64, whole), "t")
    with pytest.raises(SystemExit, match="not a whole tensor"):
        declared_names(g, _v5_index(g, g.sha256(), [("blk.1.ffn_up.weight", 0, 64)]), "t")
    with pytest.raises(SystemExit, match="not a whole tensor"):
        declared_names(g, _v5_index(g, g.sha256(), [("token_embd.weight", 4, g.nbytes["token_embd.weight"] - 4)]), "t")
    transformed = _v5_index(g, g.sha256(), whole)
    transformed["programs"][0]["transforms"] = [{"shape": [1], "source_strides": [1]}]
    with pytest.raises(SystemExit, match="untransformed"):
        declared_names(g, transformed, "t")
    elsewhere = _v5_index(g, g.sha256(), whole)
    elsewhere["programs"][1]["ranges"] = [[0, g.nbytes["blk.1.ffn_up.weight"]]]  # right size, another entry's offset
    with pytest.raises(SystemExit, match="exactly its entry"):
        declared_names(g, elsewhere, "t")
    with pytest.raises(SystemExit, match="two rdata entries"):
        declared_names(g, _v5_index(g, g.sha256(), whole + [whole[1]]), "t")


def test_recorded_chunks(tmp_path):
    path = tmp_path / "chunks.txt"
    path.write_text("0 0\n0 4096\n4096 12288\n")
    assert read_chunks(path, 12288) == [(0, 0), (0, 4096), (4096, 12288)]
    for text in ("0 4096\n8192 12288\n", "0 4096\n", "4096 12288\n", "0 4096 1\n4096 12288\n", ""):
        path.write_text(text)
        with pytest.raises(SystemExit, match="not contiguous"):
            read_chunks(path, 12288)


def _table(chunks):
    words = [0x314B4E5548434D46, len(chunks)] + [v for c in chunks for v in c]
    words.append(~sum(words) & (1 << 64) - 1)
    return b"".join(w.to_bytes(8, "little") for w in words)


def test_library_chunk_table(tmp_path):
    lib = tmp_path / "libflagmega_programs.so"
    chunks = [(0, 0), (0, 4096), (4096, 12288)]
    lib.write_bytes(b"\x7fELF" + b"x" * 13 + _table(chunks) + b"y" * 5 + _table(chunks))  # unaligned, twice
    assert library_chunks(lib) == chunks
    broken = bytearray(_table(chunks))
    broken[-1] ^= 1  # the magic without a valid table after it: not a table
    lib.write_bytes(b"ELF" + bytes(broken))
    assert library_chunks(lib) is None
    lib.write_bytes(_table(chunks) + _table([(0, 12288)]))
    with pytest.raises(SystemExit, match="different rdata chunk tables"):
        library_chunks(lib)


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
