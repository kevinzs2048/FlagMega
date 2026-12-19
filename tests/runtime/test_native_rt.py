# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""FlagMega runtime C API (runtime/native): the prefill planner the Python backend and the ggml-flagos provider share."""

from pathlib import Path
import shutil
import subprocess

import pytest

native_rt = pytest.importorskip("flagmega.runtime.native_rt")

SIZES = (288, 256, 224, 192, 160, 128, 96, 64, 32, 16, 8, 4, 2)


@pytest.fixture(scope="module", autouse=True)
def runtime_library(tmp_path_factory):
    """The C library of this checkout, built with the host compiler."""
    if not (shutil.which("cc") and shutil.which("bash")):
        pytest.skip("no host C compiler")
    out = tmp_path_factory.mktemp("rt") / "libflagmega_rt.so"
    script = Path(native_rt.__file__).with_name("native") / "build.sh"
    subprocess.run(["bash", str(script), str(out)], check=True, capture_output=True, text=True)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FLAGMEGA_RT_LIBRARY", str(out))
        native_rt.library.cache_clear()
        yield
    native_rt.library.cache_clear()


@pytest.fixture
def plan():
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


def test_valid_rows_not_chunk_size_are_limited_to_ten_bits(plan):
    # a 1024-row chunk may hold a padded rest (at most 1023 valid rows)
    progs = [(1024, 833.0), (512, 438.0)]
    flags = dict(measured=True, padding=True, logits=True)
    assert plan(789, 4096, progs, 31.0, **flags) == [(1024, 789)]
    assert plan(1813, 4096, progs, 31.0, **flags) == [(1024, 1024), (1024, 789)]
    assert plan(500, 4096, progs, 31.0, **flags) == [(512, 500)]
    # a larger chunk cannot say that 1500 of its rows are valid
    assert plan(1500, 4096, [(2048, 1.0), (512, 438.0)], 31.0, **flags) == [(512, 512), (512, 512), (512, 476)]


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


# --- version 3: the reader of a part's ggml export (fmr_manifest_*) ---

import ctypes
import os
import struct
import zlib


class _Info(ctypes.Structure):
    _fields_ = [("target", ctypes.c_char_p), ("kv_layout", ctypes.c_char_p), ("artifact_version", ctypes.c_char_p),
                ("semantic_hash", ctypes.c_char_p), ("library_name", ctypes.c_char_p),
                ("library_crc", ctypes.c_uint32), ("library_bytes", ctypes.c_uint64),
                ("rdata_bytes", ctypes.c_uint64), ("capacity", ctypes.c_int64), ("block_count", ctypes.c_int),
                ("n_chunks", ctypes.c_int), ("n_weights", ctypes.c_int), ("n_derived", ctypes.c_int),
                ("n_programs", ctypes.c_int), ("init_bin", ctypes.c_void_p), ("init_bytes", ctypes.c_uint64),
                ("derived_bin", ctypes.c_void_p), ("derived_bytes", ctypes.c_uint64)]


class _Weight(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("offset", ctypes.c_uint64), ("nbytes", ctypes.c_uint64),
                ("crc", ctypes.c_uint32)]


class _Program(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("rows", ctypes.c_int), ("artifact", ctypes.c_char_p),
                ("flags", ctypes.c_char_p), ("n_args", ctypes.c_int)]


class _Arg(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("kind", ctypes.c_char_p), ("role", ctypes.c_char_p),
                ("nbytes", ctypes.c_uint64), ("init_offset", ctypes.c_int64)]


@pytest.fixture(scope="module")
def rt():
    try:
        lib = native_rt.library()
    except RuntimeError as error:
        pytest.skip(str(error))
    lib.fmr_manifest_open.restype = ctypes.c_void_p
    lib.fmr_manifest_open.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    lib.fmr_manifest_close.argtypes = [ctypes.c_void_p]
    lib.fmr_manifest_get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Info)]
    lib.fmr_manifest_chunk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64),
                                       ctypes.POINTER(ctypes.c_uint64)]
    lib.fmr_manifest_weight.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Weight)]
    lib.fmr_manifest_program.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_Program)]
    lib.fmr_program_has_flag.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p]
    lib.fmr_manifest_arg.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_Arg)]
    lib.fmr_weight_crc.restype = ctypes.c_uint32
    lib.fmr_weight_crc.argtypes = [ctypes.c_char_p, ctypes.c_uint64]
    lib.fmr_manifest_check_library.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
    return lib


def _export(tmp_path, lib_bytes=b"library", lines=None):
    """A small export: a weight at rdata 0 (empty head chunk), one derived constant, two programs."""
    (tmp_path / "libflagmega_programs.so").write_bytes(lib_bytes)
    (tmp_path / "init.bin").write_bytes(bytes(range(16)))
    (tmp_path / "derived.bin").write_bytes(b"\x01" * 64)
    crc = zlib.crc32(lib_bytes)
    if lines is None:
        lines = ["flagmega-ggml-manifest 2", "target hexagon-v73", "artifact 1 abc", "kv_layout llama",
                 "block_count 32", "capacity 18432", f"library {crc:08x} {len(lib_bytes)} libflagmega_programs.so",
                 "rdata 12288", "chunk 0 0", "chunk 0 8192", "chunk 8192 12288",
                 "weight token_embd.weight 0 8192 0000abcd", "derived 8192 64 0",
                 "program 0 1 decode-s0", "flags skip-head/v1,embedding-panels/v1",
                 "arg x input 4 -1 -", "arg kv state 8 0 paged_attention_kv_cache.seq_lens",
                 "program 1 320 prefill320-s0", "flags -", "arg x input 1280 -1 -"]
    (tmp_path / "manifest.txt").write_text("\n".join(lines) + "\n")
    return lines


def _open(rt, path):
    err = ctypes.create_string_buffer(512)
    m = rt.fmr_manifest_open(str(path).encode(), err, 512)
    return m, err.value.decode()


def test_api_version_3(rt):
    assert native_rt.API_VERSION == 3 and rt.fmr_api_version() == 3


def test_manifest_reads_every_record(rt, tmp_path):
    _export(tmp_path)
    m, err = _open(rt, tmp_path)
    assert m, err
    info = _Info()
    rt.fmr_manifest_get_info(m, ctypes.byref(info))
    assert (info.target, info.kv_layout, info.artifact_version, info.semantic_hash) == (b"hexagon-v73", b"llama",
                                                                                         b"1", b"abc")
    assert (info.rdata_bytes, info.capacity, info.block_count) == (12288, 18432, 32)
    assert (info.n_chunks, info.n_weights, info.n_derived, info.n_programs) == (3, 1, 1, 2)
    assert (info.init_bytes, info.derived_bytes) == (16, 64)
    assert ctypes.string_at(info.init_bin, 16) == bytes(range(16))
    lo, hi = ctypes.c_uint64(), ctypes.c_uint64()
    chunks = []
    for i in range(3):
        assert rt.fmr_manifest_chunk(m, i, ctypes.byref(lo), ctypes.byref(hi)) == 0
        chunks.append((lo.value, hi.value))
    assert chunks == [(0, 0), (0, 8192), (8192, 12288)]
    assert rt.fmr_manifest_chunk(m, 3, ctypes.byref(lo), ctypes.byref(hi)) == -1
    w = _Weight()
    assert rt.fmr_manifest_weight(m, 0, ctypes.byref(w)) == 0
    assert (w.name, w.offset, w.nbytes, w.crc) == (b"token_embd.weight", 0, 8192, 0xABCD)
    p = _Program()
    assert rt.fmr_manifest_program(m, 1, ctypes.byref(p)) == 0
    assert (p.id, p.rows, p.artifact, p.flags, p.n_args) == (1, 320, b"prefill320-s0", b"", 1)
    assert rt.fmr_program_has_flag(m, 0, b"embedding-panels/v1") == 1
    assert rt.fmr_program_has_flag(m, 0, b"embedding-panels") == 0
    assert rt.fmr_program_has_flag(m, 1, b"skip-head/v1") == 0
    a = _Arg()
    assert rt.fmr_manifest_arg(m, 0, 1, ctypes.byref(a)) == 0
    assert (a.name, a.kind, a.role, a.nbytes, a.init_offset) == (b"kv", b"state",
                                                                 b"paged_attention_kv_cache.seq_lens", 8, 0)
    assert rt.fmr_manifest_arg(m, 0, 0, ctypes.byref(a)) == 0 and a.role == b"" and a.init_offset == -1
    err = ctypes.create_string_buffer(512)
    assert rt.fmr_manifest_check_library(m, str(tmp_path / "libflagmega_programs.so").encode(), err, 512) == 0
    (tmp_path / "other.so").write_bytes(b"librarz")
    assert rt.fmr_manifest_check_library(m, str(tmp_path / "other.so").encode(), err, 512) == -1
    assert b"not the library" in err.value
    rt.fmr_manifest_close(m)


def _table(chunks):
    words = [0x314B4E5548434D46, len(chunks)] + [v for c in chunks for v in c]
    words.append(~sum(words) & (1 << 64) - 1)
    return b"".join(w.to_bytes(8, "little") for w in words)


@pytest.mark.parametrize("table, ok", [
    (None, True),                                                  # a library without a table: not checked
    ([(0, 0), (0, 8192), (8192, 12288)], True),                    # the manifest's chunks
    ([(0, 8192), (8192, 12288)], False),                           # other count
    ([(0, 0), (0, 4096), (4096, 12288)], False),                   # same count, other cuts
])
def test_library_chunk_table(rt, tmp_path, table, ok):
    lib = b"\x7fELF" + b"z" * 11 + (b"" if table is None else _table(table)) + b"tail"
    _export(tmp_path, lib_bytes=lib)
    m, err = _open(rt, tmp_path)
    assert m, err
    buf = ctypes.create_string_buffer(512)
    assert rt.fmr_manifest_check_library(m, str(tmp_path / "libflagmega_programs.so").encode(), buf, 512) == \
        (0 if ok else -1), buf.value
    if not ok:
        assert b"was built for" in buf.value
    rt.fmr_manifest_close(m)


@pytest.mark.parametrize("edit, why", [
    (lambda l: ["flagmega-ggml-manifest 3"] + l[1:], "version-2"),
    (lambda l: l + ["shiny 1"], "unknown record"),
    (lambda l: [x for x in l if not x.startswith("capacity")], "required record"),
    (lambda l: [x.replace("chunk 8192 12288", "chunk 8200 12288") for x in l], "does not continue"),
    (lambda l: [x.replace("chunk 8192 12288", "chunk 8192 12000") for x in l], "the chunks end"),
    (lambda l: [x.replace("weight token_embd.weight 0 8192", "weight token_embd.weight 4096 8192") for x in l],
     "not inside one chunk"),
    (lambda l: l[:12] + ["weight token_embd.weight 8192 16 1"] + l[12:], "listed twice"),
    (lambda l: [x for x in l if x != "flags -"], "no flags record"),
    (lambda l: [x.replace("arg kv state 8 0", "arg kv state 8 12") for x in l], "outside init.bin"),
    (lambda l: [x.replace("derived 8192 64 0", "derived 8192 64 8") for x in l], "outside rdata or derived.bin"),
    (lambda l: [x.replace("weight token_embd.weight 0 8192 0000abcd", "weight token_embd.weight 0 8192") for x in l],
     "takes 4 fields"),
    (lambda l: [x.replace("block_count 32", "block_count -1") for x in l], "bad block_count"),
])
def test_manifest_refuses(rt, tmp_path, edit, why):
    lines = _export(tmp_path)
    _export(tmp_path, lines=edit(lines))
    m, err = _open(rt, tmp_path)
    assert not m and why in err, err


def test_manifest_refuses_missing_files(rt, tmp_path):
    _export(tmp_path)
    os.unlink(tmp_path / "derived.bin")
    m, err = _open(rt, tmp_path)
    assert not m and "derived.bin unreadable" in err


@pytest.mark.parametrize("n", [1, 100, 4096, 4097, 8192, 10000])
def test_weight_crc_is_the_exporters(rt, n):
    from flagmega.export.ggml_hexagon import sample_crc
    data = bytes((i * 131 + 7) % 251 for i in range(n))
    assert rt.fmr_weight_crc(data, n) == sample_crc(lambda a, k: data[a:a + k], n)
