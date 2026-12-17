# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 (qwen4exp) GGUF checkpoint, PLE host table, and importer contracts."""

from __future__ import annotations

import numpy as np
import pytest

from flagmega.importer import InPlaceGGUFCheckpoint, Qwen4ExpImporter
from flagmega.importer.ple_gguf import (
    PleGgufHostTable,
    dequantize_q5_0_bytes,
    dequantize_q8_0_bytes,
    ngram_rows,
)
from flagmega.ir import DType, verify_module

gguf = pytest.importorskip("gguf")
torch = pytest.importorskip("torch")


def _q5_0_quantize(arr: np.ndarray) -> np.ndarray:
    rows, k = arr.shape
    nb = k // 32
    x = arr.reshape(rows * nb, 32).astype(np.float32)
    amax = np.max(np.abs(x), axis=1, keepdims=True)
    d = (amax / 15.0).astype(np.float16)
    df = d.astype(np.float32)
    inv = np.where(df > 0, 1.0 / df, 0.0)
    q = np.clip(np.round(x * inv) + 16, 0, 31).astype(np.uint32)
    qs = ((q[:, :16] & 0x0F) | ((q[:, 16:] & 0x0F) << 4)).astype(np.uint8)
    qh = np.zeros(rows * nb, dtype=np.uint32)
    for j in range(32):
        qh |= ((q[:, j] >> 4) & 1) << j
    out = np.empty((rows * nb, 22), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(rows * nb, 2)
    out[:, 2:6] = qh.view(np.uint8).reshape(rows * nb, 4)
    out[:, 6:22] = qs
    return out.reshape(rows, nb * 22)


@pytest.fixture
def qwen4_gguf(tmp_path):
    path = tmp_path / "tiny_qwen4exp.gguf"
    rng = np.random.default_rng(7)
    w = gguf.GGUFWriter(path, arch="qwen4exp")

    vocab, hidden, hc, hc_lr = 256, 256, 4, 32
    hc_w = hc * hidden
    kh, vh, hd = 2, 4, 64
    conv_dim = 2 * kh * hd + vh * hd
    ah, akv, ahd = 4, 2, 64
    n_exp, top_k, moe_f, sh_f = 8, 2, 256, 256
    ple_hdim = 64
    ple_nheads = 4
    ple_edim = ple_nheads * ple_hdim
    ple_sizes = [31, 37, 41, 43]
    ple_offs = [0, 31, 68, 109]
    ple_rows = sum(ple_sizes)

    w.add_uint32("qwen4exp.block_count", 2)
    w.add_uint32("qwen4exp.embedding_length", hidden)
    w.add_uint32("qwen4exp.context_length", 1024)
    w.add_uint32("qwen4exp.attention.head_count", ah)
    w.add_uint32("qwen4exp.attention.head_count_kv", akv)
    w.add_uint32("qwen4exp.attention.key_length", ahd)
    w.add_uint32("qwen4exp.attention.value_length", ahd)
    w.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    w.add_uint32("qwen4exp.rope.dimension_count", 32)
    w.add_float32("qwen4exp.rope.freq_base", 10000000.0)
    w.add_uint32("qwen4exp.full_attention_interval", 2)
    w.add_uint32("qwen4exp.ssm.conv_kernel", 4)
    w.add_uint32("qwen4exp.ssm.state_size", hd)
    w.add_uint32("qwen4exp.ssm.group_count", kh)
    w.add_uint32("qwen4exp.ssm.time_step_rank", vh)
    w.add_uint32("qwen4exp.ssm.inner_size", vh * hd)
    w.add_uint32("qwen4exp.expert_count", n_exp)
    w.add_uint32("qwen4exp.expert_used_count", top_k)
    w.add_uint32("qwen4exp.expert_feed_forward_length", moe_f)
    w.add_uint32("qwen4exp.expert_shared_feed_forward_length", sh_f)
    w.add_uint32("qwen4exp.hyper_connection.count", hc)
    w.add_uint32("qwen4exp.hyper_connection.low_rank", hc_lr)
    w.add_array("qwen4exp.ple.layers", [1])
    w.add_uint32("qwen4exp.ple.ngram_size", 3)
    w.add_uint32("qwen4exp.ple.heads_per_ngram", 2)
    w.add_uint32("qwen4exp.embedding_length_per_layer_input", ple_hdim)
    w.add_uint32("qwen4exp.ple.conv_kernel", 4)
    w.add_uint32("qwen4exp.ple.eos_token_id", 250)

    def add_u64_array(name, values):
        w.add_key_value(f"qwen4exp.ple.{name}", list(values), gguf.GGUFValueType.ARRAY,
                        sub_type=gguf.GGUFValueType.UINT64)

    add_u64_array("layer_multipliers", [23703573157769, 20109073645365, 8052911324071])
    add_u64_array("head_vocab_sizes", ple_sizes)
    add_u64_array("head_offsets", ple_offs)

    def add_q8(name, shape):
        arr = rng.normal(0.0, 0.05, size=shape).astype(np.float32)
        q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
        w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    def add_k(name, shape, qtype):
        bsize = {gguf.GGMLQuantizationType.Q4_K: 144, gguf.GGMLQuantizationType.Q6_K: 210}[qtype]
        raw = rng.integers(0, 256, size=(*shape[:-1], shape[-1] // 256 * bsize), dtype=np.uint8)
        w.add_tensor(name, raw, raw_dtype=qtype)

    def add_bf16(name, arr):
        u32 = arr.astype(np.float32).view(np.uint32)
        bf16 = (u32 >> 16).astype(np.uint16).view(np.uint8).reshape((*arr.shape[:-1], arr.shape[-1] * 2))
        w.add_tensor(name, bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)

    add_q8("token_embd.weight", (vocab, hidden))
    add_q8("output.weight", (vocab, hidden))
    w.add_tensor("output_hc_norm.weight", np.ones((hc_w,), dtype=np.float32))
    add_bf16("output_hc_down.weight", rng.normal(0.0, 0.05, size=(hc_lr, hc_w)).astype(np.float32))
    add_bf16("output_hc_up.weight", rng.normal(0.0, 0.05, size=(hc_w, hc_lr)).astype(np.float32))
    w.add_tensor(
        "per_layer_token_embd.weight",
        _q5_0_quantize(rng.normal(0.0, 0.1, size=(ple_rows, ple_hdim)).astype(np.float32)),
        raw_dtype=gguf.GGMLQuantizationType.Q5_0,
    )

    for il in range(2):
        p = f"blk.{il}."
        if il == 1:
            add_q8(p + "ple_key.weight", (hc_w, ple_edim))
            add_q8(p + "ple_value.weight", (hidden, ple_edim))
            w.add_tensor(p + "ple_norm_key.weight", np.ones((hc_w,), dtype=np.float32))
            w.add_tensor(p + "ple_norm_query.weight", np.ones((hc_w,), dtype=np.float32))
            w.add_tensor(p + "ple_norm_conv.weight", np.ones((hc_w,), dtype=np.float32))
            w.add_tensor(p + "ple_conv1d.weight", np.full((hc_w, 4), 0.25, dtype=np.float16))
        for tag in ("hc_attn", "hc_ffn"):
            w.add_tensor(p + f"{tag}_norm.weight", np.ones((hc_w,), dtype=np.float32))
            add_q8(p + f"{tag}_down_inject.weight", (hc_lr + hc, hc_w))
            add_q8(p + f"{tag}_up.weight", (hc_w, hc_lr))
        if il == 0:
            add_q8(p + "attn_qkv_gate.weight", (conv_dim + vh * hd, hidden))
            w.add_tensor(p + "ssm_beta_alpha.weight", rng.normal(0.0, 0.05, size=(2 * vh, hidden)).astype(np.float32))
            w.add_tensor(p + "ssm_conv1d.weight", np.full((conv_dim, 4), 0.25, dtype=np.float32))
            w.add_tensor(p + "ssm_a", np.full((vh,), -1.5, dtype=np.float32))
            w.add_tensor(p + "ssm_dt.bias", np.zeros((vh,), dtype=np.float32))
            w.add_tensor(p + "ssm_norm.weight", np.ones((hd,), dtype=np.float32))
            add_q8(p + "ssm_out.weight", (hidden, vh * hd))
        else:
            add_q8(p + "attn_q.weight", (ah * ahd * 2, hidden))
            add_q8(p + "attn_k.weight", (akv * ahd, hidden))
            add_q8(p + "attn_v.weight", (akv * ahd, hidden))
            w.add_tensor(p + "attn_q_norm.weight", np.ones((ahd,), dtype=np.float32))
            w.add_tensor(p + "attn_k_norm.weight", np.ones((ahd,), dtype=np.float32))
            add_q8(p + "attn_output.weight", (hidden, ah * ahd))
        w.add_tensor(p + "ffn_gate_inp.weight", rng.normal(0.0, 0.1, size=(n_exp, hidden)).astype(np.float32))
        if il == 0:
            add_k(p + "ffn_gate_exps.weight", (n_exp, moe_f, hidden), gguf.GGMLQuantizationType.Q4_K)
            add_k(p + "ffn_up_exps.weight", (n_exp, moe_f, hidden), gguf.GGMLQuantizationType.Q6_K)
            add_q8(p + "ffn_down_exps.weight", (n_exp, hidden, moe_f))
        else:
            add_k(p + "ffn_gate_exps.weight", (n_exp, moe_f, hidden), gguf.GGMLQuantizationType.Q4_K)
            add_k(p + "ffn_up_exps.weight", (n_exp, moe_f, hidden), gguf.GGMLQuantizationType.Q4_K)
            add_k(p + "ffn_down_exps.weight", (n_exp, hidden, moe_f), gguf.GGMLQuantizationType.Q6_K)
        add_q8(p + "ffn_gate_shexp.weight", (sh_f, hidden))
        add_q8(p + "ffn_up_shexp.weight", (sh_f, hidden))
        add_q8(p + "ffn_down_shexp.weight", (hidden, sh_f))
        w.add_tensor(p + "ffn_gate_inp_shexp.weight", rng.normal(0.0, 0.1, size=(hidden,)).astype(np.float32))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_ple_dequant_and_ngram_rows(qwen4_gguf):
    rng = np.random.default_rng(11)
    vals = rng.normal(0.0, 1.0, size=(7, 64)).astype(np.float32)

    q5_bytes = _q5_0_quantize(vals)
    np.testing.assert_allclose(
        dequantize_q5_0_bytes(q5_bytes.tobytes(), 7, 64),
        gguf.quants.dequantize(q5_bytes, gguf.GGMLQuantizationType.Q5_0),
        rtol=0.0,
        atol=1e-6,
    )

    q8_bytes = gguf.quants.quantize(vals, gguf.GGMLQuantizationType.Q8_0)
    np.testing.assert_allclose(
        dequantize_q8_0_bytes(q8_bytes.tobytes(), 7, 64),
        gguf.quants.dequantize(q8_bytes, gguf.GGMLQuantizationType.Q8_0),
        rtol=0.0,
        atol=1e-6,
    )

    # EOS boundary resets lookback cleanly
    mult = (23703573157769, 20109073645365, 8052911324071)
    sizes = (31, 37, 41, 43)
    offs = (0, 31, 68, 109)
    rows_fresh = ngram_rows(12, [], eos=250, multipliers=mult, sizes=sizes, offsets=offs, heads_per_ngram=2)
    rows_after_eos = ngram_rows(12, [99, 250], eos=250, multipliers=mult, sizes=sizes, offsets=offs, heads_per_ngram=2)
    assert rows_fresh == rows_after_eos

    ckpt = InPlaceGGUFCheckpoint(qwen4_gguf)
    ple_meta = dict(ckpt.config["text_config"]["ple"])
    ple_meta["gguf_path"] = str(qwen4_gguf)
    with PleGgufHostTable(ple_meta) as tbl:
        r_single = tbl.gather_decode(12, [5, 7])
        r_batch = tbl.gather_tokens([5, 7, 12], [], pad_to=8)
        assert r_single.shape == (1, 256)
        assert r_batch.shape == (8, 256)
        torch.testing.assert_close(r_single[0], r_batch[2])


def test_qwen4exp_checkpoint_virtual_slices_and_bf16(qwen4_gguf):
    ckpt = InPlaceGGUFCheckpoint(qwen4_gguf)
    assert ckpt.config["model_type"] == "qwen4_moe"
    assert ckpt.config["architectures"] == ["Qwen4MoeForCausalLM"]

    # Zero-copy virtual slices on merged Q8_0 and F32 tensors
    qkv = ckpt.tensor_byte_range("model.layers.0.linear_attn.in_proj_qkv.weight")
    z = ckpt.tensor_byte_range("model.layers.0.linear_attn.in_proj_z.weight")
    assert qkv.quant_type == "Q8_0" and z.quant_type == "Q8_0"
    assert z.offset == qkv.offset + qkv.nbytes

    b_t = ckpt.load_tensor("model.layers.0.linear_attn.in_proj_b.weight")
    a_t = ckpt.load_tensor("model.layers.0.linear_attn.in_proj_a.weight")
    assert b_t.shape == (4, 256) and a_t.shape == (4, 256)

    # Dilated PLE conv1d expanded from (1024, 4) F16 -> (1024, 1, 10) F32 with zeros at non-tap positions
    ple_conv = ckpt.load_tensor("model.layers.1.ple.conv1d.weight")
    assert ple_conv.shape == (1024, 1, 10)
    for idx in range(10):
        expected = 0.25 if idx in (0, 3, 6, 9) else 0.0
        assert torch.allclose(ple_conv[:, 0, idx], torch.full((1024,), expected))

    # BF16 weights exposed as F32 without shape mismatch
    assert ckpt.tensor_info("model.output_hc.input_mix_weight_down.weight").dtype == DType.FLOAT32
    assert ckpt.load_tensor("model.output_hc.input_mix_weight_down.weight").shape == (32, 1024)
    # Norms are NOT shifted by -1 for qwen4exp
    assert torch.all(ckpt.load_tensor("model.output_hc.hc_norm.weight") == 1.0)


def test_qwen4exp_importer_phases_and_parts(qwen4_gguf):
    ckpt = InPlaceGGUFCheckpoint(qwen4_gguf)
    verify_module(Qwen4ExpImporter(ckpt).import_module())
    verify_module(Qwen4ExpImporter(ckpt, layers=(0,)).import_module())

    p0_pf = Qwen4ExpImporter(
        ckpt, layers=(0,), part="prefix", execution_phase="prefill", num_tokens=8, last_logits=False
    ).import_module()
    p1_pf = Qwen4ExpImporter(
        ckpt, layers=(1,), part="suffix", execution_phase="prefill", num_tokens=8, last_logits=True
    ).import_module()
    verify_module(p0_pf)
    verify_module(p1_pf)
    assert p1_pf.metadata.get("ple") is not None
