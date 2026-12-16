# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-constructible tests for the AMD RDNA3.5 (amd-gfx1151) target and Q4_K/Q6_K/Q5_0 lowering."""

from __future__ import annotations

import pytest
import torch

from flagmega import ir as fm
from flagmega.codegen.triton import render_triton_package
from flagmega.codegen.triton.layout.amd_uniform_parameters import amd_uniform_parameters
from flagmega.compiler import Compiler
from flagmega.evaluator import DictWeightResolver, TorchEvaluator
from flagmega.ir.block_formats import require_block_format_trait
from flagmega.ir.ops.math._quantized import BLOCK_BYTES, block_elements, decode_native_rows
from flagmega.options import CompileOptions
from flagmega.runtime.loader import package_registry
from flagmega.targets import get_target, target_names
from flagmega.targets.amd.capability import Gfx1151Capability
from flagmega.targets.amd.machine import AmdGfx1151Machine
from flagmega.targets.amd_gfx1151 import AmdGfx1151Target

NVIDIA_INSTRUCTIONS = (
    "redux.sync", "shfl.sync", "dp4a", "fma.rn.ftz",
    "tanh.approx", "div.approx.ftz", "rcp.approx.ftz", "prefetch.global.L2", "tl.float8e4nv",
)


def test_amd_gfx1151_target_registration_and_machine_profile():
    assert "amd-gfx1151" in target_names()
    target = get_target("amd-gfx1151")
    assert isinstance(target, AmdGfx1151Target)
    assert target.codegen_platform == "amd"
    assert target.codegen_architecture == "gfx1151"
    assert amd_uniform_parameters("amd", "gfx1151") is True
    assert package_registry.resolve("tir_call_graph/v1", "amd-gfx1151") is not None

    cap = Gfx1151Capability()
    machine = AmdGfx1151Machine(cap)
    topo = machine.roofline_topology
    assert topo.sm_count == 20
    assert topo.l2_cache_bytes == (32 << 20)
    opts = machine.default_ftt_options()
    assert len(opts.placements) == 1
    assert opts.placements[0].hierarchy == (8, 8)

    custom = target.with_placement(fm.Placement((4, 8), "yx", "bb"))
    assert isinstance(custom, AmdGfx1151Target)
    assert custom.options.placements[0].hierarchy == (4, 8)
    with pytest.raises(TypeError, match="Placement"):
        target.with_placement("invalid")  # type: ignore[arg-type]


def test_amd_gfx1151_implementation_model_registers_dp4a_and_caps_warps():
    target = get_target("amd-gfx1151")
    model = target.triton_implementation_model
    ids = {impl.id for impl in model.implementations}
    expected = {
        "tir.block_fp8.amd_q4_k_dp4a_t64",
        "tir.block_fp8.amd_q4_k_dp4a_t8",
        "tir.block_fp8.amd_q6_k_dp4a_t64",
        "tir.block_fp8.amd_q6_k_dp4a_t8",
        "tir.routed_bank_gate_up.amd_dp4a_q4_k",
        "tir.routed_bank_down.amd_dp4a_q4_k",
        "tir.routed_bank_down.amd_dp4a_q6_k",
        "tir.hc_pre_norm.amd_chip_local",
        "tir.hc_pre_down_gate.amd_chip_local",
        "tir.hc_pre_collapse.amd_chip_local",
        "tir.greedy_sample.local_argmax",
    }
    assert expected <= ids
    for impl in model.implementations:
        warps = impl.parameters.get("compute_num_warps")
        if warps is not None:
            assert warps <= 4


@pytest.mark.parametrize("encoding", ["Q4_K", "Q6_K"])
def test_amd_gfx1151_q8_dp4a_projection_renders_clean_rdna(tmp_path, encoding):
    trait = require_block_format_trait(encoding)
    k = 1024
    n = 128

    class Graph(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (1, k)))
            w = self.input("w", fm.tensor_type("uint8", (n, trait.row_bytes(k))))
            s = self.input("s", fm.tensor_type("float32", (n, k // trait.superblock_k)))
            y = fm.F.math.block_scaled_matmul(
                x, w, s,
                weight_encoding=encoding,
                activation_quantization="ggml_q8_1",
                weight_block_n=1,
                weight_block_k=trait.superblock_k,
                output_data_type="float32",
                name="projection",
            )
            self.function("main", (x, w, s), (y,))

    module = Graph(dialect="high_level", stage="imported", entry="main",
                   metadata={"tokens_per_call": 1}).build()
    compiler = Compiler(CompileOptions(target="amd-gfx1151"))
    compiled = compiler.compile(module).module
    package = render_triton_package(compiled, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    compile(source, package["source"], "exec")
    assert "v_dot4_i32_iu8" in source
    assert not {inst for inst in NVIDIA_INSTRUCTIONS if inst in source}


def test_q5_0_native_decode_and_embedding_render(tmp_path):
    assert BLOCK_BYTES["Q5_0"] == 22
    assert block_elements("Q5_0") == 32

    # Construct 1 deterministic Q5_0 block (32 elements): d = 0.5, qh = 0xAAAA5555, qs = 0..15
    block = bytearray(22)
    block[0:2] = torch.tensor([0.5], dtype=torch.float16).view(torch.uint8).numpy().tobytes()
    qh_val = 0xAAAA5555
    block[2:6] = int(qh_val).to_bytes(4, "little")
    for j in range(16):
        block[6 + j] = (j & 0xF) | (((15 - j) & 0xF) << 4)
    weight = torch.tensor([list(block)], dtype=torch.uint8)
    decoded = decode_native_rows(weight, "Q5_0")
    assert decoded.shape == (1, 32)
    for j in range(16):
        lo_code = (j | (((qh_val >> j) & 1) << 4)) - 16
        hi_code = ((15 - j) | (((qh_val >> (j + 16)) & 1) << 4)) - 16
        assert decoded[0, j].item() == pytest.approx(0.5 * lo_code, abs=1e-6)
        assert decoded[0, j + 16].item() == pytest.approx(0.5 * hi_code, abs=1e-6)

    class EmbedGraph(fm.Module):
        def forward(self):
            ids = self.input("ids", fm.tensor_type("int32", (1,)))
            w = self.input("w", fm.tensor_type("uint8", (4, 4 * 22)))
            y = fm.F.nn.embedding(ids, w, weight_encoding="Q5_0", output_data_type="bfloat16", name="embed")
            self.function("main", (ids, w), (y,))

    module = EmbedGraph(dialect="high_level", stage="imported", entry="main",
                        metadata={"tokens_per_call": 1}).build()
    compiled = Compiler(CompileOptions(target="amd-gfx1151")).compile(module).module
    package = render_triton_package(compiled, tmp_path)
    source = (tmp_path / package["source"]).read_text()
    compile(source, package["source"], "exec")
    assert "_flagmega_q5_0_embedding" in source


@pytest.mark.parametrize("down_encoding", ["Q4_K", "Q6_K"])
def test_routed_bank_q4_k_q6_k_schema_and_evaluation(down_encoding):
    routes, experts, k, intermediate, rows = 2, 4, 256, 256, 16
    q4_row_bytes = BLOCK_BYTES["Q4_K"]
    down_row_bytes = BLOCK_BYTES[down_encoding]

    class MoEGraph(fm.Module):
        def forward(self):
            x = self.input("x", fm.tensor_type("float32", (1, k)))
            ids = self.input("ids", fm.tensor_type("int32", (1, routes)))
            scores = self.input("scores", fm.tensor_type("float32", (1, routes)))
            gate = self.input("gate", fm.tensor_type("uint8", (experts, intermediate, q4_row_bytes)))
            up = self.input("up", fm.tensor_type("uint8", (experts, intermediate, q4_row_bytes)))
            down = self.input("down", fm.tensor_type("uint8", (experts, rows, down_row_bytes)))
            mid = fm.F.nn.routed_bank_gate_up(
                x, ids, gate, up,
                weight_encoding="Q4_K",
                activation_quantization="ggml_q8_1",
                name="gate_up",
            )
            out = fm.F.nn.routed_bank_down(
                mid, ids, down, scores,
                weight_encoding=down_encoding,
                activation_quantization="ggml_q8_1",
                name="down",
            )
            self.function("main", (x, ids, scores, gate, up, down), (out,))

    graph = MoEGraph(dialect="high_level", stage="imported", entry="main").build()
    gen = torch.Generator().manual_seed(0)
    values = {
        "x": torch.randn((1, k), generator=gen, dtype=torch.float32) * 0.1,
        "ids": torch.tensor([[1, 3]], dtype=torch.int32),
        "scores": torch.tensor([[0.6, 0.4]], dtype=torch.float32),
        "gate": torch.zeros((experts, intermediate, q4_row_bytes), dtype=torch.uint8),
        "up": torch.zeros((experts, intermediate, q4_row_bytes), dtype=torch.uint8),
        "down": torch.zeros((experts, rows, down_row_bytes), dtype=torch.uint8),
    }
    (out,) = TorchEvaluator(DictWeightResolver({})).run(graph, values)
    assert out.shape == (1, rows)
    assert torch.all(out == 0.0)
