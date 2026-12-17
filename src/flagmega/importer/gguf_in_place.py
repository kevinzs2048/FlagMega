# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""GGUF checkpoints whose bytes stay where ggml loads them.

``GGUFCheckpoint`` packs weights into the artifact. A model that runs under
ggml keeps the GGUF as its only copy of the weights, so the compiler has to
describe every weight as a byte range of that file: fused matrices become row
slices of one tensor, and scalar tensors are referenced too when their value is
exactly their bytes. The Hexagon importers read this class.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

from flagmega.errors import ImporterError
from flagmega.importer.checkpoint import GGUFCheckpoint, TensorByteRange, TensorInfo, _gguf_positive_int
from flagmega.ir.types import DType

# Scalar storage types whose GGUF bytes are load_tensor's bytes (no widening).
_RAW_SCALAR = {"F32": 4, "F16": 2, "I32": 4, "I64": 8}
# These GGUFs store the norm weights their graph uses; the other hybrid models store weight + 1.
_PLAIN_NORM_MODELS = frozenset({"qwen3", "minicpm5_moe", "qwen4_moe"})


class InPlaceGGUFCheckpoint(GGUFCheckpoint):
    """A GGUF referenced by absolute path, byte range and SHA-256 instead of copied."""

    supports_source_layout = True
    references_sources = True
    _HYBRID_ARCHITECTURES = GGUFCheckpoint._HYBRID_ARCHITECTURES | {"qwen35moe"}
    _LAYER_TENSORS = {
        **GGUFCheckpoint._LAYER_TENSORS,
        # qwen4exp: hyper-connections, PLE, and QSA indexer.
        "hc_attn_norm.weight": "hc_attn.hc_norm.weight",
        "hc_attn_down.weight": "hc_attn.input_mix_weight_down.weight",
        "hc_attn_up.weight": "hc_attn.input_mix_weight_up.weight",
        "hc_attn_inject.weight": "hc_attn.block_inject_weight.weight",
        "hc_ffn_norm.weight": "hc_ffn.hc_norm.weight",
        "hc_ffn_down.weight": "hc_ffn.input_mix_weight_down.weight",
        "hc_ffn_up.weight": "hc_ffn.input_mix_weight_up.weight",
        "hc_ffn_inject.weight": "hc_ffn.block_inject_weight.weight",
        "ple_key.weight": "ple.key_proj.weight",
        "ple_value.weight": "ple.value_proj.weight",
        "ple_norm_key.weight": "ple.norm_key.weight",
        "ple_norm_query.weight": "ple.norm_query.weight",
        "ple_norm_conv.weight": "ple.norm_conv.weight",
        "ple_conv1d.weight": "ple.conv1d.weight",
        "indexer.q_proj.weight": "self_attn.indexer.q_proj.weight",
        "indexer.k_proj.weight": "self_attn.indexer.k_proj.weight",
        "indexer.q_norm.weight": "self_attn.indexer.q_layernorm.weight",
        "indexer.k_norm.weight": "self_attn.indexer.k_layernorm.weight",
        # qwen35moe: router, stacked routed experts, shared expert and its gate.
        "ffn_gate_inp.weight": "mlp.gate.weight",
        "exp_probs_b.bias": "mlp.gate.e_score_correction_bias",
        "ffn_gate_exps.weight": "mlp.experts.gate_proj",
        "ffn_up_exps.weight": "mlp.experts.up_proj",
        "ffn_down_exps.weight": "mlp.experts.down_proj",
        "ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
        "ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
        "ffn_gate_inp_shexp.weight": "mlp.shared_expert_gate.weight",
    }

    def __init__(self, path: str | Path) -> None:
        # Alias -> (tensor, first row, rows): one matrix of a fused GGUF tensor.
        self._virtual_slices: dict[str, tuple[str, int, int]] = {}
        super().__init__(path)
        sources = {**self._aliases, **{key: raw for key, (raw, _, _) in self._virtual_slices.items()}}
        self._virtual_scales = {
            key[:-len("weight")] + "weight_scale_inv": key for key, raw in sources.items()
            if key.endswith(".weight") and not key.endswith("embed_tokens.weight")
            and str(self._raw[raw].tensor_type.name) in self._QUANTIZED
        }

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(sorted((*super().keys, *self._virtual_slices)))

    @property
    def _architecture(self) -> str:
        return str(self._metadata("general.architecture", ""))

    def _raw_key(self, key: str) -> str:
        return self._virtual_slices[key][0] if key in self._virtual_slices else self._aliases.get(key, key)

    def tensor_path(self, key: str) -> Path:
        """The file holding a tensor (a split shard or the PLE sidecar)."""
        return self._tensor_files[self._raw_key(key)]

    def _ple_dilation(self) -> int:
        return int(self._metadata("qwen4exp.ple.ngram_size", 3))

    def tensor_info(self, key: str) -> TensorInfo:
        if key in self._infos:
            return self._infos[key]
        raw_key = self._raw_key(key)
        if key in self._virtual_scales or raw_key == key or raw_key not in self._raw:
            return super().tensor_info(key)
        # The stored tensor under its GGUF name carries none of the Hugging Face shape rules.
        info = replace(super().tensor_info(raw_key), key=key)
        if key in self._virtual_slices:
            _, start, rows = self._virtual_slices[key]
            if len(info.shape) != 2 or start < 0 or rows <= 0 or start + rows > info.shape[0]:
                raise ImporterError(f"Invalid GGUF row slice {key!r} of {raw_key!r} with shape {info.shape}.")
            info = replace(info, shape=(rows, info.shape[1]), physical_shape=(rows, *info.physical_shape[1:]))
        if key.endswith("linear_attn.conv1d.weight") and len(info.shape) == 2:
            # GGUF writes [out_channels, kernel]; the importer contract is HF's [out, 1, kernel].
            info = replace(info, shape=(info.shape[0], 1, info.shape[1]))
        elif key.endswith("ple.conv1d.weight") and len(info.shape) == 2:
            # A causal conv1d of K taps and dilation D as a dense kernel of (K - 1) * D + 1.
            shape = (info.shape[0], 1, (info.shape[1] - 1) * self._ple_dilation() + 1)
            info = replace(info, dtype=DType.FLOAT32, shape=shape, physical_shape=shape)
        if self._architecture == "qwen4exp" and info.quant_type is None and info.dtype == DType.BFLOAT16:
            # The kernels that read these small matrices take FP32.
            info = replace(info, dtype=DType.FLOAT32, physical_shape=info.shape)
        self._infos[key] = info
        return info

    def load_tensor(self, key: str, *, device: str = "cpu"):
        info = self.tensor_info(key)
        raw_key = self._raw_key(key)
        if key in self._virtual_scales or info.quant_type is not None or raw_key == key:
            return super().load_tensor(key, device=device)
        import numpy as np
        import torch
        value = super().load_tensor(raw_key)
        dtype = value.dtype
        if key in self._virtual_slices:
            _, start, rows = self._virtual_slices[key]
            value = value[start:start + rows].clone()
        transform = self._semantic_transform(key)
        if transform == "ple_dilate":
            dilation = self._ple_dilation()
            expanded = torch.zeros(info.shape, dtype=torch.float32)
            expanded[:, 0, ::dilation] = value.float()
            value = expanded
        elif transform == "log_neg":
            if not bool((value < 0).all()):
                raise ImporterError(f"GGUF SSM decay {key!r} must be strictly negative.")
            value = torch.from_numpy(np.log(-value.numpy()))
        elif transform == "minus_one":
            value = value - 1.0
        if info.dtype == DType.FLOAT32:
            dtype = torch.float32
        return value.reshape(info.shape).to(device=device, dtype=dtype)

    def _semantic_transform(self, key: str) -> str | None:
        """The value transform load_tensor applies to a scalar tensor, None if it returns the GGUF values.

        GGML stores the actual decay coefficient and RMS multiplier; HF's
        semantic graph expects A_log and a zero-centred norm weight. Only the
        HF-named aliases of hybrid models are transformed.
        """
        if key not in self._aliases:
            return None
        if key.endswith("ple.conv1d.weight") and self._architecture == "qwen4exp":
            return "ple_dilate"
        if key.endswith("linear_attn.A_log"):
            return "log_neg"
        if (self._config["model_type"] not in _PLAIN_NORM_MODELS
                and key.endswith("norm.weight") and not key.endswith("linear_attn.norm.weight")):
            return "minus_one"
        return None

    def tensor_byte_range(self, key: str) -> TensorByteRange | None:
        """The GGUF bytes of a tensor whose value is exactly those bytes.

        Packed quantized blocks, or a scalar tensor load_tensor returns
        unconverted and untransformed. None otherwise (virtual scales,
        widened types, A_log / norm weights), so packing evaluates those.
        """
        if key in self._virtual_scales:
            return None
        info = self.tensor_info(key)
        raw_key = self._raw_key(key)
        tensor = self._raw[raw_key]
        offset, nbytes = int(tensor.data_offset), int(tensor.n_bytes)
        if info.quant_type is None:
            itemsize = _RAW_SCALAR.get(str(tensor.tensor_type.name))
            if (itemsize is None or self._semantic_transform(key) is not None
                    or nbytes != itemsize * int(tensor.n_elements)):
                return None
        if key in self._virtual_slices:
            _, start, rows = self._virtual_slices[key]
            row_bytes, remainder = divmod(nbytes, int(tensor.shape[1]))
            if remainder:
                raise ImporterError(f"GGUF tensor {raw_key!r} does not hold whole rows.")
            offset, nbytes = offset + start * row_bytes, rows * row_bytes
        return TensorByteRange(self._tensor_files[raw_key], offset, nbytes, info.quant_type)

    def _build_config(self) -> dict[str, Any]:
        arch = self._architecture
        if arch == "minicpm5_moe":
            return self._build_minicpm5_moe_config()
        if arch == "qwen4exp":
            return self._build_qwen4exp_config()
        config = super()._build_config()
        if arch == "qwen35moe":
            # Routed experts (stacked [experts, out, in] matrices) and one sigmoid-gated shared expert per layer.
            def positive(name, default=None):
                return _gguf_positive_int(self._metadata(f"{arch}.{name}", default), name)

            intermediate = positive("expert_feed_forward_length")
            config["model_type"] = "qwen3_5_moe"
            config["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
            config["text_config"].update({
                "intermediate_size": intermediate,
                "num_experts": positive("expert_count"),
                "num_experts_per_tok": positive("expert_used_count"),
                "moe_intermediate_size": intermediate,
                "shared_expert_intermediate_size": positive("expert_shared_feed_forward_length", intermediate),
                "norm_topk_prob": True,
            })
        return config

    def _build_minicpm5_moe_config(self) -> dict[str, Any]:
        arch = "minicpm5_moe"

        def positive(name, default=None):
            return _gguf_positive_int(self._metadata(f"{arch}.{name}", default), name)

        hidden = positive("embedding_length")
        heads = positive("attention.head_count")
        kv_heads = positive("attention.head_count_kv", heads)
        head_dim = positive("attention.key_length", hidden // heads)
        if heads % kv_heads:
            raise ImporterError("GGUF MiniCPM5 MoE attention heads must be divisible by KV heads.")
        if positive("attention.value_length", head_dim) != head_dim:
            raise ImporterError("GGUF MiniCPM5 MoE key and value head dimensions must match.")
        embedding = self._raw.get("token_embd.weight")
        if embedding is None or len(embedding.shape) != 2 or int(embedding.shape[0]) != hidden:
            raise ImporterError("GGUF MiniCPM5 MoE token embedding must be a matrix with embedding_length columns.")
        layers = positive("block_count")
        dense_lead = int(self._metadata(f"{arch}.leading_dense_block_count", 0) or 0)
        moe_inter = positive("expert_feed_forward_length")
        shared_count = int(self._metadata(f"{arch}.expert_shared_count", 0) or 0)
        shared_inter = moe_inter * shared_count if shared_count > 0 else 0
        gating_func = int(self._metadata(f"{arch}.expert_gating_func", 2) or 2)
        router_scoring = "sigmoid" if gating_func == 2 else "softmax"
        rotary_dim = positive("rope.dimension_count", head_dim)
        return {
            "model_type": "minicpm5_moe",
            "architectures": ["MiniCPM5MoEForCausalLM"],
            "vocab_size": _gguf_positive_int(embedding.shape[1], "vocab_size"),
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "intermediate_size": positive("feed_forward_length"),
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "partial_rotary_factor": float(rotary_dim) / float(head_dim),
            "rms_norm_eps": float(self._metadata(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            "rope_theta": float(self._metadata(f"{arch}.rope.freq_base", 5000000.0)),
            "max_position_embeddings": positive("context_length"),
            "layer_types": ["full_attention"] * layers,
            "gated_attention": True,
            "separate_attention_gate": True,
            "qk_norm": False,
            "leading_dense_block_count": dense_lead,
            "num_experts": positive("expert_count"),
            "num_experts_per_tok": positive("expert_used_count"),
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "shared_expert_gated": False,
            "router_scoring": router_scoring,
            "router_bias": "blk." + str(dense_lead) + ".exp_probs_b.bias" in self._raw,
            "norm_topk_prob": bool(self._metadata(f"{arch}.expert_weights_norm", True)),
            "routed_scaling_factor": float(self._metadata(f"{arch}.expert_weights_scale", 1.0)),
            "pad_token_id": None,
            "tie_word_embeddings": "output.weight" not in self._raw,
            "hidden_act": "silu",
            "attention_bias": False,
            "mlp_bias": False,
            "quantization_config": {"quant_method": "gguf", "activation_scheme": "native"},
            "gguf": {
                "path": self.path.name,
                "architecture": arch,
                "padding_token_id": self._metadata("tokenizer.ggml.padding_token_id"),
            },
        }

    def _build_qwen4exp_config(self) -> dict[str, Any]:
        arch = "qwen4exp"

        def positive(name, default=None):
            return _gguf_positive_int(self._metadata(f"{arch}.{name}", default), name)

        hidden = positive("embedding_length")
        total_layers = positive("block_count")
        nextn = int(self._metadata(f"{arch}.nextn_predict_layers", 0) or 0)
        layers = total_layers - nextn
        if layers <= 0:
            raise ImporterError("GGUF qwen4exp checkpoint must contain at least one trunk layer.")
        interval = positive("full_attention_interval", 4)
        hc_count = positive("hyper_connection.count", 4)
        hc_low_rank = positive("hyper_connection.low_rank", 256)
        inner = positive("ssm.inner_size")
        key_heads = positive("ssm.group_count")
        value_heads = positive("ssm.time_step_rank")
        key_head_dim = positive("ssm.state_size")
        if inner % value_heads or inner // value_heads != key_head_dim:
            raise ImporterError("GGUF qwen4exp SSM inner_size must equal value_heads * state_size.")
        heads = positive("attention.head_count")
        kv_heads = positive("attention.head_count_kv")
        head_dim = positive("attention.key_length")
        rotary_dim = positive("rope.dimension_count", 64)
        moe_inter = positive("expert_feed_forward_length")
        shared_inter = positive("expert_shared_feed_forward_length", moe_inter)
        embedding = self._raw.get("token_embd.weight")
        if embedding is None or len(embedding.shape) != 2 or int(embedding.shape[0]) != hidden:
            raise ImporterError("GGUF qwen4exp token_embd.weight shape mismatch.")
        vocab_size = _gguf_positive_int(embedding.shape[1], "vocab_size")
        ple_layers = tuple(int(x) for x in (self._metadata(f"{arch}.ple.layers") or ()))
        ple_ngram_size = int(self._metadata(f"{arch}.ple.ngram_size", 0) or 0)
        ple_heads_per_ngram = int(self._metadata(f"{arch}.ple.heads_per_ngram", 0) or 0)
        ple_conv_kernel = int(self._metadata(f"{arch}.ple.conv_kernel", 0) or 0)
        ple_head_dim = int(self._metadata(f"{arch}.embedding_length_per_layer_input", 0) or 0)
        ple_eos = self._metadata(f"{arch}.ple.eos_token_id")
        ple_img = self._metadata(f"{arch}.ple.image_token_id")
        ple_mult = tuple(int(x) for x in (self._metadata(f"{arch}.ple.layer_multipliers") or ()))
        ple_offs = tuple(int(x) for x in (self._metadata(f"{arch}.ple.head_offsets") or ()))
        ple_sizes = tuple(int(x) for x in (self._metadata(f"{arch}.ple.head_vocab_sizes") or ()))
        ple_tensor = self._raw.get("per_layer_token_embd.weight")
        ple_info = None
        if ple_layers and ple_tensor is not None:
            ple_info = {
                "layers": list(ple_layers),
                "ngram_size": ple_ngram_size,
                "heads_per_ngram": ple_heads_per_ngram,
                "n_heads": (ple_ngram_size - 1) * ple_heads_per_ngram,
                "head_dim": ple_head_dim,
                "embed_dim": (ple_ngram_size - 1) * ple_heads_per_ngram * ple_head_dim,
                "conv_kernel": ple_conv_kernel,
                "eos_token_id": int(ple_eos),
                "image_token_id": None if ple_img is None else int(ple_img),
                "layer_multipliers": list(ple_mult),
                "head_offsets": list(ple_offs),
                "head_vocab_sizes": list(ple_sizes),
                "tensor_name": "per_layer_token_embd.weight",
                "quant_type": str(ple_tensor.tensor_type.name),
                "data_offset": int(ple_tensor.data_offset),
                "n_bytes": int(ple_tensor.n_bytes),
                "num_rows": int(ple_tensor.shape[1]),
                "row_dim": int(ple_tensor.shape[0]),
            }
        compress_ratios = self._metadata(f"{arch}.attention.compress_ratios") or ()
        compress_ratio = next((int(x) for x in compress_ratios if int(x) > 0), 4)
        text = {
            "layer_types": ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(layers)],
            "vocab_size": vocab_size,
            "num_hidden_layers": layers,
            "hidden_size": hidden,
            "intermediate_size": moe_inter,
            "hc_count": hc_count,
            "hc_low_rank": hc_low_rank,
            "linear_num_key_heads": key_heads,
            "linear_num_value_heads": value_heads,
            "linear_key_head_dim": key_head_dim,
            "linear_value_head_dim": inner // value_heads,
            "linear_conv_kernel_dim": positive("ssm.conv_kernel"),
            "linear_output_gate": "sigmoid",
            "linear_qk_norm_mode": "add",
            "linear_qk_norm_epsilon": 1e-6,
            "rms_norm_eps": float(self._metadata(f"{arch}.attention.layer_norm_rms_epsilon", 1e-6)),
            "pad_token_id": self._metadata("tokenizer.ggml.padding_token_id"),
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": head_dim,
            "rope_theta": float(self._metadata(f"{arch}.rope.freq_base", 10000000.0)),
            "partial_rotary_factor": float(rotary_dim) / float(head_dim),
            "gated_attention": True,
            "qk_norm": True,
            "num_experts": positive("expert_count"),
            "num_experts_per_tok": positive("expert_used_count"),
            "moe_intermediate_size": moe_inter,
            "shared_expert_intermediate_size": shared_inter,
            "shared_expert_gated": True,
            "router_scoring": "softmax",
            "router_bias": False,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.0,
            "indexer_n_heads": int(self._metadata(f"{arch}.indexer.head_count", 4) or 4),
            "indexer_head_dim": int(self._metadata(f"{arch}.indexer.key_length", 128) or 128),
            "indexer_budget": int(self._metadata(f"{arch}.indexer.top_k", 2048) or 2048),
            "indexer_compress_ratio": compress_ratio,
            "ple": ple_info,
        }
        return {
            "model_type": "qwen4_moe",
            "architectures": ["Qwen4MoeForCausalLM"],
            "text_config": text,
            "quantization_config": {
                "quant_method": "gguf",
                "activation_scheme": "native",
                "fmt": "Q4_K/Q6_K/Q8_0",
                "weight_block_size": [128, 128],
            },
            "gguf": {
                "path": self.path.name,
                "architecture": arch,
                "value_head_order": "tiled",
                "nextn_predict_layers": nextn,
            },
        }

    def _build_aliases(self) -> dict[str, str]:
        arch = self._architecture
        if arch == "dflash":
            return super()._build_aliases()
        prefix = "model." if arch in ("qwen3", "minicpm5_moe", "qwen4exp") else self._QWEN_PREFIX
        aliases = self._layer_aliases(prefix)
        if "token_embd.weight" in self._raw:
            aliases.setdefault("lm_head.weight", "token_embd.weight")
        if arch == "minicpm5_moe":
            # This model has no recurrent layers: its attn_gate is the attention output gate.
            aliases = {key.replace("linear_attn.in_proj_z.weight", "self_attn.gate_proj.weight"): raw
                       for key, raw in aliases.items()}
        elif arch == "qwen4exp":
            aliases.update({alias: raw for raw, alias in (
                ("output_hc_norm.weight", prefix + "output_hc.hc_norm.weight"),
                ("output_hc_down.weight", prefix + "output_hc.input_mix_weight_down.weight"),
                ("output_hc_up.weight", prefix + "output_hc.input_mix_weight_up.weight"),
            ) if raw in self._raw})
            self._slice_fused_qwen4_tensors(prefix)
        return aliases

    def _slice_fused_qwen4_tensors(self, prefix: str) -> None:
        streams = int(self._metadata("qwen4exp.hyper_connection.count", 4) or 4)
        low_rank = int(self._metadata("qwen4exp.hyper_connection.low_rank", 256) or 256)
        value_dim = int(self._metadata("qwen4exp.ssm.inner_size", 4096) or 4096)
        value_heads = int(self._metadata("qwen4exp.ssm.time_step_rank", 32) or 32)
        for raw in self._raw:
            block, _, rest = raw.partition(".")
            layer, _, tail = rest.partition(".")
            if block != "blk" or not layer.isdigit():
                continue
            if tail == "attn_qkv_gate.weight":
                rows = int(self._raw[raw].shape[1]) - value_dim
                parts = (("linear_attn.in_proj_qkv", rows), ("linear_attn.in_proj_z", value_dim))
            elif tail == "ssm_beta_alpha.weight":
                parts = (("linear_attn.in_proj_b", value_heads), ("linear_attn.in_proj_a", value_heads))
            elif tail in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
                name = tail.removesuffix("_down_inject.weight")
                parts = ((f"{name}.input_mix_weight_down", low_rank), (f"{name}.block_inject_weight", streams))
            else:
                continue
            start = 0
            for name, rows in parts:
                self._virtual_slices[f"{prefix}layers.{layer}.{name}.weight"] = (raw, start, rows)
                start += rows


__all__ = ["InPlaceGGUFCheckpoint"]
