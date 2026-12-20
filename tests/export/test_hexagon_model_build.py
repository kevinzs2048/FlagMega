# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""scripts/hexagon_provider/build_model.py: model files, and tiny GGUFs of each model family up to the sources."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from tests.importer.test_qwen4_exp import qwen4_gguf  # noqa: E402, F401

PROVIDER = Path(__file__).resolve().parents[2] / "scripts" / "hexagon_provider"
MODELS = sorted((PROVIDER / "models").glob("*.json"))


@pytest.fixture(scope="module")
def build_model():
    spec = importlib.util.spec_from_file_location("build_model", PROVIDER / "build_model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_model"] = module
    spec.loader.exec_module(module)
    yield module
    del sys.modules["build_model"]


def _model(**changes):
    data = {"name": "tiny", "library": "libtiny.so", "importer": "qwen4_exp", "layers": 2, "parts": ["0", "1"],
            "host_embedding": True, "host_output": True, "cpu_tensors": ["^token_embd"], "context": 512,
            "prefill_sizes": [32], "numerics": {"decode": "hexagon-decode", "prefill": "hexagon-prefill-fp16-softmax"},
            "max_chunk_mib": 1000}
    return {**data, **changes}


@pytest.mark.parametrize("path", MODELS, ids=lambda p: p.stem)
def test_shipped_model_files_parse(build_model, path):
    from flagmega.importer.numerics.dense_decode import PROFILES

    spec = build_model.ModelSpec.load(path)
    assert spec.max_chunk_mib < 1024
    assert set(spec.numerics.values()) <= set(PROFILES)
    assert spec.role(0) == "prefix"


@pytest.mark.parametrize("changes,message", [
    ({"parts": ["0"]}, "cover layers"), ({"parts": ["1", "0"]}, "cover layers"), ({"importer": "other"}, "importer"),
    ({"context": 500}, "multiple of 256"), ({"prefill_sizes": [32, 64]}, "largest first"), ({"typo": 1}, "unknown"),
    ({"numerics": {"decode": "hexagon-decode"}}, "numerics"),
])
def test_model_file_errors(build_model, changes, message):
    with pytest.raises(ValueError, match=message):
        build_model.ModelSpec.parse(_model(**changes))


def test_roles(build_model):
    assert [build_model.ModelSpec.parse(_model()).role(i) for i in (0, 1)] == ["prefix", "middle"]
    assert [build_model.ModelSpec.parse(_model(host_output=False)).role(i) for i in (0, 1)] == ["prefix", "suffix"]
    assert build_model.ModelSpec.parse(_model(host_output=False, parts=["0-1"])).role(0) is None


@pytest.mark.parametrize("target", ["hexagon-v73", "hexagon-v81"])
def test_tiny_qwen4_renders_and_splits_its_weights(build_model, qwen4_gguf, tmp_path, target):  # noqa: F811
    from flagmega.export.ggml_hexagon import GgufFile
    from flagmega.importer import InPlaceGGUFCheckpoint

    spec = build_model.ModelSpec.parse(_model())
    checkpoint = InPlaceGGUFCheckpoint(qwen4_gguf)
    build_model.render(spec, checkpoint, tmp_path, target=target, context=512, prefill=[32], force=False)
    artifact = json.loads((tmp_path / "decode-s0" / "artifact.json").read_text())
    assert artifact["target"] == target and artifact["codegen"]["library"] is None
    before = (tmp_path / "decode-s0" / "generated_kernels.cpp").stat().st_mtime_ns
    build_model.render(spec, checkpoint, tmp_path, target=target, context=512, prefill=[32], force=False)
    assert (tmp_path / "decode-s0" / "generated_kernels.cpp").stat().st_mtime_ns == before  # reused

    sources, chunk_files = build_model.split_weights(spec, GgufFile(str(qwen4_gguf)), tmp_path, [32])
    assert len(sources) == 4 and len(chunk_files) == 2
    for source, part in zip(sources, (0, 0, 1, 1)):
        text = source.read_text()
        assert "ftt/arch/hexagon/" in text
        declared = int(re.search(r"static unsigned char \*ftt_rdata_chunk\[(\d+)\];", text).group(1))
        assert declared == len(chunk_files[part].read_text().splitlines()) - 1


def test_build_keeps_one_part_of_weights_on_disk(build_model, qwen4_gguf, tmp_path, monkeypatch):  # noqa: F811
    """The manifests do not depend on when the weight images are deleted, and a finished part is not built again."""
    import flagmega.codegen.cpp.build as cpp_build

    images = []
    render = build_model.render

    def counted(spec, checkpoint, out, **kwargs):
        images.append(len({path.stat().st_ino for path in out.glob("*/assets/rdata.bin")}))
        render(spec, checkpoint, out, **kwargs)

    monkeypatch.setattr(build_model, "render", counted)
    monkeypatch.setattr(cpp_build, "build_hexagon_program_library",
                        lambda sources, library, target: library.write_bytes(b"library" * len(sources)))
    spec = build_model.ModelSpec.parse(_model(context=512, prefill_sizes=[32]))
    manifests = {}
    for keep in (True, False):
        out = tmp_path / f"keep{keep}"
        library = build_model.build(spec, qwen4_gguf, out, target="hexagon-v81", keep_weights=keep)
        manifests[keep] = [(out / f"decode-s{i}" / "assets" / "ggml" / name).read_bytes()
                           for i in range(2) for name in ("manifest.txt", "derived.bin", "init.bin")]
        assert f" {library.stat().st_size} {library.name}".encode() in manifests[keep][0]
    assert manifests[True] == manifests[False]
    assert images == [0, 1, 0, 0] and not list(out.glob("*/assets/rdata.bin"))
    build_model.build(spec, qwen4_gguf, out, target="hexagon-v81")
    assert len(images) == 4  # reused


class _TinyGguf:
    """A GGUF with random K-quant and FP32 tensors; ``shape`` is (rows, columns), as numpy has it."""

    def __init__(self, path, arch, **numbers):
        self.arch, self.rng = arch, np.random.default_rng(5)
        self.writer = gguf.GGUFWriter(path, arch=arch)
        for name, value in numbers.items():
            key = f"{arch}.{name.replace('__', '.')}"
            (self.writer.add_float32 if isinstance(value, float) else self.writer.add_uint32)(key, value)

    def k(self, name, shape, quant="Q4_K"):
        kind = gguf.GGMLQuantizationType[quant]
        blocks = shape[-1] // 256 * {"Q4_K": 144, "Q6_K": 210}[quant]
        raw = self.rng.integers(0, 256, size=(*shape[:-1], blocks), dtype=np.uint8)
        self.writer.add_tensor(name, raw, raw_dtype=kind)

    def f(self, name, shape, value=None):
        data = self.rng.normal(0.0, 0.05, size=shape) if value is None else np.full(shape, value)
        self.writer.add_tensor(name, data.astype(np.float32))

    def close(self):
        self.writer.write_header_to_file()
        self.writer.write_kv_data_to_file()
        self.writer.write_tensors_to_file()
        self.writer.close()


@pytest.fixture
def minicpm5_gguf(tmp_path):
    """Full attention without Q/K norms, one dense layer, then experts with a router bias; untied LM head."""
    h, heads, kv, hd, experts, ff = 256, 4, 2, 64, 32, 256
    path = tmp_path / "tiny_minicpm5.gguf"
    t = _TinyGguf(path, "minicpm5_moe", block_count=2, embedding_length=h, context_length=1024, feed_forward_length=512,
                  attention__head_count=heads, attention__head_count_kv=kv, attention__key_length=hd,
                  attention__value_length=hd, attention__layer_norm_rms_epsilon=1e-6, rope__dimension_count=hd,
                  rope__freq_base=5000000.0, expert_count=experts, expert_used_count=4, expert_shared_count=1,
                  expert_feed_forward_length=ff, leading_dense_block_count=1, expert_weights_scale=3.5,
                  expert_gating_func=2)
    t.writer.add_bool("minicpm5_moe.expert_weights_norm", True)
    t.k("token_embd.weight", (256, h))
    t.k("output.weight", (256, h), "Q6_K")
    t.f("output_norm.weight", (h,), 1.0)
    for il in range(2):
        p = f"blk.{il}."
        t.f(p + "attn_norm.weight", (h,), 1.0)
        t.f(p + "ffn_norm.weight", (h,), 1.0)
        t.k(p + "attn_q.weight", (heads * hd, h))
        t.k(p + "attn_gate.weight", (heads * hd, h))
        t.k(p + "attn_k.weight", (kv * hd, h))
        t.k(p + "attn_v.weight", (kv * hd, h), "Q6_K")
        t.k(p + "attn_output.weight", (h, heads * hd))
        if il == 0:
            t.k(p + "ffn_gate.weight", (512, h))
            t.k(p + "ffn_up.weight", (512, h))
            t.k(p + "ffn_down.weight", (h, 512), "Q6_K")
            continue
        t.f(p + "ffn_gate_inp.weight", (experts, h))
        t.f(p + "exp_probs_b.bias", (experts,))
        for part, shape, quant in (("gate", (ff, h), "Q4_K"), ("up", (ff, h), "Q4_K"), ("down", (h, ff), "Q6_K")):
            t.k(p + f"ffn_{part}_exps.weight", (experts, *shape), quant)
            t.k(p + f"ffn_{part}_shexp.weight", shape, quant)
    t.close()
    return path


@pytest.fixture
def qwen35moe_gguf(tmp_path):
    """MiniCPM-V-4.7-35B-A3B: a recurrent and a full-attention layer, experts and a gated shared expert in both."""
    h, heads, kv, hd, kh, vh, sd, experts, ff = 256, 4, 2, 64, 2, 4, 64, 32, 256
    path = tmp_path / "tiny_qwen35moe.gguf"
    t = _TinyGguf(path, "qwen35moe", block_count=2, embedding_length=h, context_length=1024,
                  attention__head_count=heads, attention__head_count_kv=kv, attention__key_length=hd,
                  attention__value_length=hd, attention__layer_norm_rms_epsilon=1e-6, rope__dimension_count=16,
                  rope__freq_base=10000000.0, full_attention_interval=2, ssm__conv_kernel=4, ssm__state_size=sd,
                  ssm__group_count=kh, ssm__time_step_rank=vh, ssm__inner_size=vh * sd, expert_count=experts,
                  expert_used_count=4, expert_feed_forward_length=ff, expert_shared_feed_forward_length=ff)
    t.k("token_embd.weight", (256, h))
    t.k("output.weight", (256, h), "Q6_K")
    t.f("output_norm.weight", (h,), 1.0)
    for il in range(2):
        p = f"blk.{il}."
        t.f(p + "attn_norm.weight", (h,), 1.0)
        t.f(p + "post_attention_norm.weight", (h,), 1.0)
        if il == 0:
            qkv = 2 * kh * sd + vh * sd
            t.k(p + "attn_qkv.weight", (qkv, h), "Q6_K")
            t.k(p + "attn_gate.weight", (vh * sd, h))
            t.k(p + "ssm_alpha.weight", (vh, h))
            t.k(p + "ssm_beta.weight", (vh, h))
            t.f(p + "ssm_conv1d.weight", (qkv, 4), 0.25)
            t.f(p + "ssm_a", (vh,), -1.5)
            t.f(p + "ssm_dt.bias", (vh,), 0.0)
            t.f(p + "ssm_norm.weight", (sd,), 1.0)
            t.k(p + "ssm_out.weight", (h, vh * sd))
        else:
            t.k(p + "attn_q.weight", (2 * heads * hd, h))
            t.k(p + "attn_k.weight", (kv * hd, h), "Q4_K")
            t.k(p + "attn_v.weight", (kv * hd, h), "Q6_K")
            t.f(p + "attn_q_norm.weight", (hd,), 1.0)
            t.f(p + "attn_k_norm.weight", (hd,), 1.0)
            t.k(p + "attn_output.weight", (h, heads * hd))
        t.f(p + "ffn_gate_inp.weight", (experts, h))
        t.f(p + "ffn_gate_inp_shexp.weight", (h,))
        for part, shape, quant in (("gate", (ff, h), "Q4_K"), ("up", (ff, h), "Q4_K"), ("down", (h, ff), "Q6_K")):
            t.k(p + f"ffn_{part}_exps.weight", (experts, *shape), quant)
            t.k(p + f"ffn_{part}_shexp.weight", shape, quant)
    t.close()
    return path


@pytest.mark.parametrize("target", ["hexagon-v73", "hexagon-v81"])
@pytest.mark.parametrize("family,output", [("minicpm5_gguf", False), ("qwen35moe_gguf", True)])
def test_ggml_decoder_models_render(build_model, request, tmp_path, monkeypatch, family, output, target):
    """Every operation of both families has a Hexagon kernel, with the LM head on the NPU and on the CPU."""
    from flagmega.importer import InPlaceGGUFCheckpoint

    monkeypatch.setenv("FLAGMEGA_HEXAGON_REQUIRE_KERNELS", "1")
    path = request.getfixturevalue(family)
    spec = build_model.ModelSpec.parse(_model(importer="ggml_decoder", host_embedding=False, host_output=output,
                                              cpu_tensors=[]))
    build_model.render(spec, InPlaceGGUFCheckpoint(path), tmp_path, target=target, context=512, prefill=[32],
                       force=False)
    for name in ("decode-s0", "decode-s1", "prefill32-s0", "prefill32-s1"):
        assert "ftt/arch/hexagon/" in (tmp_path / name / "generated_kernels.cpp").read_text()
