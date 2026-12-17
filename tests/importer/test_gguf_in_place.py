# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""InPlaceGGUFCheckpoint: an artifact refers to the GGUF's own bytes instead of copying them."""

import os

import numpy as np
import pytest

from flagmega.artifacts import pack_rdata
from flagmega.compiler import Compiler
from flagmega.errors import ArtifactError, ImporterError
from flagmega.importer import InPlaceGGUFCheckpoint
from flagmega.importer.qwen3_5 import Qwen35Layer0Importer
from flagmega.options import CompileOptions
from flagmega.targets import Sm120Capability

gguf = pytest.importorskip("gguf")
torch = pytest.importorskip("torch")


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "qwen-iq4.gguf"
    writer = gguf.GGUFWriter(path, arch="qwen35")
    for key, value in (("embedding_length", 256), ("feed_forward_length", 512), ("block_count", 1),
                       ("ssm.inner_size", 256), ("ssm.group_count", 2), ("ssm.time_step_rank", 2), ("ssm.conv_kernel",
                                                                                                    4)):
        writer.add_uint32("qwen35." + key, value)
    rng = np.random.default_rng(42)

    def packed(name, rows, k, encoding):
        size = 136 if encoding == gguf.GGMLQuantizationType.IQ4_XS else 144
        values = rng.integers(0, 256, (rows, k // 256 * size), dtype=np.uint8)
        writer.add_tensor(name, values, raw_dtype=encoding)

    iq4 = gguf.GGMLQuantizationType.IQ4_XS
    q4 = gguf.GGMLQuantizationType.Q4_K
    packed("token_embd.weight", 256, 256, iq4)
    packed("blk.0.attn_qkv.weight", 768, 256, iq4)
    packed("blk.0.attn_gate.weight", 256, 256, q4)
    packed("blk.0.ssm_beta.weight", 2, 256, iq4)
    packed("blk.0.ssm_alpha.weight", 2, 256, q4)
    packed("blk.0.ssm_out.weight", 256, 256, iq4)
    packed("blk.0.ffn_gate.weight", 512, 256, q4)
    packed("blk.0.ffn_up.weight", 512, 256, q4)
    packed("blk.0.ffn_down.weight", 256, 512, iq4)
    for name, shape, value in (("attn_norm.weight", (256, ), 1.25), ("post_attention_norm.weight", (256, ),
                                                                     1.5), ("ssm_conv1d.weight", (768, 4), 0.25),
                               ("ssm_a", (2, ), -2.0), ("ssm_dt.bias", (2, ), 0.1), ("ssm_norm.weight", (128, ), 0.5)):
        writer.add_tensor("blk.0." + name, np.full(shape, value, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return InPlaceGGUFCheckpoint(path)


def test_compile_references_quantized_ranges_without_materializing(checkpoint, tmp_path, monkeypatch):
    imported = Qwen35Layer0Importer(checkpoint).import_module()
    assert imported.node_map["gated_delta_net"].attrs["value_head_order"] == "tiled"
    module = Compiler(CompileOptions(target="nvidia-sm120")).compile(imported).module
    assets = tmp_path / "assets"
    index = pack_rdata(module, checkpoint, assets)
    # The index records each weight's GGUF byte range (v5) and the runtime
    # fuses those ranges from the GGUF itself, referenced by absolute path and digest (no copy in the artifact).
    assert index["schema"] == "flagmega.rdata-index/v5"
    assert index["sources"] == [{"external": str(checkpoint.path.resolve()), "nbytes": checkpoint.path.stat().st_size,
                                 "sha256": checkpoint.source_file_digest(checkpoint.path)}]
    assert not (assets / "sources").exists()
    from flagmega.runtime.source_rdata import load_source_rdata
    pool = load_source_rdata(assets, index, module, chip=0, device="cpu").numpy().tobytes()
    programs = {program["buffer"]: program for program in index["programs"]}
    copied = 0
    with checkpoint.path.open("rb") as original:
        for recipe in module.constant_recipes:
            weights = [node for node in recipe.nodes if node.op == "builtin.weight"]
            if len(weights) != 1 or checkpoint.quantization_of(weights[0].attrs["key"]) is None:
                continue
            span = checkpoint.tensor_byte_range(weights[0].attrs["key"])
            entry = next(value for value in index["entries"] if value["key"] == recipe.outputs[0])
            operands = programs[entry["buffer"]]["operands"]
            assert [(o["offset"], o["nbytes"]) for o in operands] == [(span.offset, span.nbytes)]
            original.seek(span.offset)
            assert pool[entry["offset"]:entry["offset"] + span.nbytes] == original.read(span.nbytes)
            assert entry["nbytes"] == span.nbytes
            copied += 1
    assert copied == 9
    assert Sm120Capability.from_data(Sm120Capability().to_data()) == Sm120Capability()
    # The reference is checked at load: a changed or moved GGUF is refused, never read.
    from flagmega.artifacts.rdata import verify_rdata
    verify_rdata(assets, module=module)
    data = bytearray(checkpoint.path.read_bytes())
    data[-1] ^= 1
    checkpoint.path.write_bytes(bytes(data))
    with pytest.raises(ArtifactError, match="source hash mismatch"):
        verify_rdata(assets, module=module)
    checkpoint.path.rename(checkpoint.path.with_suffix(".moved"))
    with pytest.raises(ArtifactError, match="missing"):
        verify_rdata(assets, module=module)
    # On another host: FLAGMEGA_SOURCE_PATH finds a file of the same name, still checked by size and digest.
    # A same-name file of another size in an earlier directory is passed over; a symlinked directory resolves.
    elsewhere, decoy = tmp_path / "elsewhere", tmp_path / "decoy"
    elsewhere.mkdir()
    decoy.mkdir()
    (decoy / checkpoint.path.name).write_bytes(b"not the model")
    checkpoint.path.with_suffix(".moved").rename(elsewhere / checkpoint.path.name)
    (tmp_path / "models").symlink_to(elsewhere)
    monkeypatch.setenv("FLAGMEGA_SOURCE_PATH", os.pathsep.join([str(decoy), str(tmp_path / "models")]))
    with pytest.raises(ArtifactError, match="source hash mismatch"):
        verify_rdata(assets, module=module)  # still the changed bytes
    data[-1] ^= 1
    (elsewhere / checkpoint.path.name).write_bytes(bytes(data))
    verify_rdata(assets, module=module)


def test_scalar_ranges_only_for_untransformed_values(checkpoint):
    prefix = "model.language_model.layers.0."
    raw = checkpoint._raw
    # load_tensor returns these GGUF bytes unchanged: their range is the value.
    for key, name in ((prefix + "linear_attn.conv1d.weight", "blk.0.ssm_conv1d.weight"),
                      (prefix + "linear_attn.dt_bias", "blk.0.ssm_dt.bias"),
                      (prefix + "linear_attn.norm.weight", "blk.0.ssm_norm.weight"),
                      ("blk.0.attn_norm.weight", "blk.0.attn_norm.weight"),
                      ("blk.0.ssm_a", "blk.0.ssm_a")):
        span = checkpoint.tensor_byte_range(key)
        assert (span.offset, span.nbytes, span.quant_type) == (int(raw[name].data_offset), int(raw[name].n_bytes), None)
        assert checkpoint.load_tensor(key).numpy().tobytes() == bytes(raw[name].data)
    # A_log = log(-ssm_a), RMS weights = GGUF multiplier - 1: no range, packing evaluates them.
    for key in (prefix + "linear_attn.A_log", prefix + "input_layernorm.weight",
                prefix + "post_attention_layernorm.weight"):
        assert checkpoint.tensor_byte_range(key) is None
    assert checkpoint.tensor_byte_range(prefix + "mlp.gate_proj.weight_scale_inv") is None


def test_source_digest(checkpoint, tmp_path):
    import hashlib
    expected = hashlib.sha256(checkpoint.path.read_bytes()).hexdigest()
    assert checkpoint.source_file_digest(checkpoint.path) == expected
    other = tmp_path / "other.gguf"
    other.write_bytes(b"x")
    with pytest.raises(ImporterError, match="not a resolved checkpoint shard"):
        checkpoint.source_file_digest(other)
