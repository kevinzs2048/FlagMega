# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""scripts/hexagon_provider/build_model.py: model files, and a tiny Qwen4 GGUF up to the rewritten sources."""

import importlib.util
import json
import re
import sys
from pathlib import Path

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
