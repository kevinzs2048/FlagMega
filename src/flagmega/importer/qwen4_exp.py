# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Qwen4-35B-A3B (`qwen4exp`) text decoder importer with HC, PLE, GDN, QSA-full and MoE."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path

from flagmega.errors import ImporterError
from flagmega.importer.checkpoint import GGUFCheckpoint, checkpoint_from_path
from flagmega.importer.numerics.dense_decode import DenseDecodeNumerics, dense_decode_numerics
from flagmega.importer.qwen3_5 import _positive_int
from flagmega.importer.qwen3_5_dense import rms_norm, token_extent
from flagmega.importer.source import attach_import_source_locations
from flagmega.ir import DType, F, Module, TupleType, effect, tensor_type, verify_module
from flagmega.ir.ops.nn._gdn_state import GatedDeltaNetStateConfig
from flagmega.ir.ops.nn._paged_attention_state import PagedAttentionStateConfig
from flagmega.passes.shape_bucket import DECLARATION_SCHEMA


@dataclass(frozen=True)
class Qwen4ExpConfig:
    vocab_size: int
    num_hidden_layers: int
    hidden_size: int
    hc_count: int
    hc_low_rank: int
    num_key_heads: int
    num_value_heads: int
    key_head_dim: int
    value_head_dim: int
    conv_kernel_size: int
    epsilon: float
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    layer_types: tuple[str, ...]
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    shared_expert_gated: bool = True
    norm_topk_prob: bool = True
    padding_idx: int | None = None
    linear_output_gate: str = "sigmoid"
    linear_qk_norm_mode: str = "add"
    linear_qk_norm_epsilon: float = 1e-6
    ple_layers: tuple[int, ...] = ()
    ple_embed_dim: int = 0
    ple_ngram_size: int = 3
    ple_conv_kernel: int = 4

    @property
    def hc_width(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def key_dim(self) -> int:
        return self.num_key_heads * self.key_head_dim

    @property
    def value_dim(self) -> int:
        return self.num_value_heads * self.value_head_dim

    @property
    def conv_dim(self) -> int:
        return 2 * self.key_dim + self.value_dim

    @property
    def query_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def ple_expanded_kernel(self) -> int:
        return (self.ple_conv_kernel - 1) * self.ple_ngram_size + 1

    @classmethod
    def parse(cls, source) -> "Qwen4ExpConfig":
        text = source.get("text_config", source)
        vocab = _positive_int(text, "vocab_size")
        layers = _positive_int(text, "num_hidden_layers")
        hidden = _positive_int(text, "hidden_size")
        hc_count = _positive_int(text, "hc_count")
        hc_low_rank = _positive_int(text, "hc_low_rank")
        key_heads = _positive_int(text, "linear_num_key_heads")
        value_heads = _positive_int(text, "linear_num_value_heads")
        key_head_dim = _positive_int(text, "linear_key_head_dim")
        value_head_dim = _positive_int(text, "linear_value_head_dim")
        conv_kernel = _positive_int(text, "linear_conv_kernel_dim")
        heads = _positive_int(text, "num_attention_heads")
        kv_heads = _positive_int(text, "num_key_value_heads")
        head_dim = _positive_int(text, "head_dim")
        epsilon = float(text.get("rms_norm_eps", 1e-6))
        rope_theta = float(text.get("rope_theta", 10000000.0))
        rotary_factor = float(text.get("partial_rotary_factor", 0.25))
        rotary_dim = head_dim * rotary_factor
        if not rotary_dim.is_integer() or int(rotary_dim) <= 0 or int(rotary_dim) % 2:
            raise ImporterError("Invalid Qwen4Exp rotary_dim.")
        kinds = tuple(text.get("layer_types") or ())
        if len(kinds) != layers or any(k not in ("linear_attention", "full_attention") for k in kinds):
            raise ImporterError("Qwen4Exp layer_types must describe every trunk layer.")
        if not math.isfinite(epsilon) or epsilon <= 0 or not math.isfinite(rope_theta) or rope_theta <= 0:
            raise ImporterError("Qwen4Exp epsilon and rope_theta must be positive and finite.")
        ple = text.get("ple") or {}
        ple_layers = tuple(int(i) for i in (ple.get("layers") or ()))
        ple_embed_dim = int(ple.get("embed_dim", 0) or 0)
        ple_ngram_size = int(ple.get("ngram_size", 3) or 3)
        ple_conv_kernel = int(ple.get("conv_kernel", 4) or 4)
        return cls(
            vocab_size=vocab,
            num_hidden_layers=layers,
            hidden_size=hidden,
            hc_count=hc_count,
            hc_low_rank=hc_low_rank,
            num_key_heads=key_heads,
            num_value_heads=value_heads,
            key_head_dim=key_head_dim,
            value_head_dim=value_head_dim,
            conv_kernel_size=conv_kernel,
            epsilon=epsilon,
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=head_dim,
            rotary_dim=int(rotary_dim),
            rope_theta=rope_theta,
            layer_types=kinds,
            num_experts=_positive_int(text, "num_experts"),
            num_experts_per_tok=_positive_int(text, "num_experts_per_tok"),
            moe_intermediate_size=_positive_int(text, "moe_intermediate_size"),
            shared_expert_intermediate_size=_positive_int(text, "shared_expert_intermediate_size"),
            shared_expert_gated=bool(text.get("shared_expert_gated", True)),
            norm_topk_prob=bool(text.get("norm_topk_prob", True)),
            padding_idx=None,
            linear_output_gate=str(text.get("linear_output_gate", "sigmoid")),
            linear_qk_norm_mode=str(text.get("linear_qk_norm_mode", "add")),
            linear_qk_norm_epsilon=float(text.get("linear_qk_norm_epsilon", 1e-6)),
            ple_layers=ple_layers,
            ple_embed_dim=ple_embed_dim,
            ple_ngram_size=ple_ngram_size,
            ple_conv_kernel=ple_conv_kernel,
        )

    def weight_shapes(self, kind: str, *, has_ple: bool = False) -> dict[str, tuple[int, ...]]:
        h = self.hidden_size
        hc = self.hc_count
        hcw = self.hc_width
        lr = self.hc_low_rank
        e = self.num_experts
        f = self.moe_intermediate_size
        fs = self.shared_expert_intermediate_size
        result: dict[str, tuple[int, ...]] = {
            "hc_attn.hc_norm.weight": (hcw,),
            "hc_attn.input_mix_weight_down.weight": (lr, hcw),
            "hc_attn.input_mix_weight_up.weight": (hcw, lr),
            "hc_attn.block_inject_weight.weight": (hc, hcw),
            "hc_ffn.hc_norm.weight": (hcw,),
            "hc_ffn.input_mix_weight_down.weight": (lr, hcw),
            "hc_ffn.input_mix_weight_up.weight": (hcw, lr),
            "hc_ffn.block_inject_weight.weight": (hc, hcw),
            "mlp.gate.weight": (e, h),
            "mlp.experts.gate_proj": (e, f, h),
            "mlp.experts.up_proj": (e, f, h),
            "mlp.experts.down_proj": (e, h, f),
            "mlp.shared_expert.gate_proj.weight": (fs, h),
            "mlp.shared_expert.up_proj.weight": (fs, h),
            "mlp.shared_expert.down_proj.weight": (h, fs),
        }
        if self.shared_expert_gated:
            result["mlp.shared_expert_gate.weight"] = (h,)
        if has_ple:
            result.update({
                "ple.key_proj.weight": (hcw, self.ple_embed_dim),
                "ple.value_proj.weight": (h, self.ple_embed_dim),
                "ple.norm_key.weight": (hcw,),
                "ple.norm_query.weight": (hcw,),
                "ple.norm_conv.weight": (hcw,),
                "ple.conv1d.weight": (hcw, 1, self.ple_expanded_kernel),
            })
        if kind == "linear_attention":
            result.update({
                "linear_attn.in_proj_qkv.weight": (self.conv_dim, h),
                "linear_attn.in_proj_z.weight": (self.value_dim, h),
                "linear_attn.in_proj_b.weight": (self.num_value_heads, h),
                "linear_attn.in_proj_a.weight": (self.num_value_heads, h),
                "linear_attn.conv1d.weight": (self.conv_dim, 1, self.conv_kernel_size),
                "linear_attn.A_log": (self.num_value_heads,),
                "linear_attn.dt_bias": (self.num_value_heads,),
                "linear_attn.norm.weight": (self.value_head_dim,),
                "linear_attn.out_proj.weight": (h, self.value_dim),
            })
        else:
            result.update({
                "self_attn.q_proj.weight": (2 * self.query_size, h),
                "self_attn.k_proj.weight": (self.kv_size, h),
                "self_attn.v_proj.weight": (self.kv_size, h),
                "self_attn.q_norm.weight": (self.head_dim,),
                "self_attn.k_norm.weight": (self.head_dim,),
                "self_attn.o_proj.weight": (h, self.query_size),
            })
        return result


class Qwen4ExpImporter:
    """Import Qwen4-35B-A3B (`qwen4exp`) GGUF checkpoints for Hexagon v73/v81 decode & prefill."""

    def __init__(
        self,
        checkpoint,
        *,
        revision: str = "qwen4exp-gguf",
        block_size: int = 16,
        num_blocks: int = 128,
        layers=None,
        part: str | None = None,
        numerics: str | DenseDecodeNumerics = "flagmega-bf16",
        num_tokens: int | tuple[int, int] = 1,
        execution_phase: str | None = None,
        last_logits: bool = False,
        host_embedding: bool = False,
    ) -> None:
        self.checkpoint = checkpoint_from_path(checkpoint) if isinstance(checkpoint, (str, Path)) else checkpoint
        self.revision = revision
        self.config = c = Qwen4ExpConfig.parse(self.checkpoint.config)
        self.numerics = numerics if isinstance(numerics, DenseDecodeNumerics) else dense_decode_numerics(numerics)
        self.num_tokens, self.token_range = token_extent(num_tokens)
        self.token_leading = self.num_tokens if isinstance(self.num_tokens, int) else -1
        self.execution_phase = execution_phase or (
            "decode" if (isinstance(self.num_tokens, int) and self.num_tokens == 1) else "prefill"
        )
        if part not in (None, "prefix", "middle", "suffix"):
            raise ImporterError("Qwen4Exp part must be None, 'prefix', 'middle' or 'suffix'.")
        self.part = part
        self.last_logits = bool(last_logits)
        self.host_embedding = bool(host_embedding)
        self.layers = tuple(range(c.num_hidden_layers)) if layers is None else tuple(layers)
        if (not self.layers and part not in ("prefix", "suffix")) or len(set(self.layers)) != len(self.layers) or any(
            type(i) is not int or not 0 <= i < c.num_hidden_layers for i in self.layers
        ):
            raise ImporterError("Qwen4Exp requested layer indices are invalid.")
        self.model_prefix = "model."
        counts = Counter(c.layer_types[i] for i in self.layers)
        self.gdn_config = GatedDeltaNetStateConfig(
            max(1, counts["linear_attention"]),
            c.num_key_heads,
            c.num_value_heads,
            c.key_head_dim,
            c.value_head_dim,
            c.conv_kernel_size,
            c.hidden_size,
            activation_dtype=self.numerics.convolution_state,
        )
        self.paged_config = PagedAttentionStateConfig(
            max(1, counts["full_attention"]),
            c.num_key_value_heads,
            c.head_dim,
            block_size=block_size,
            num_blocks=num_blocks,
            cache_dtype=self.numerics.kv_cache,
        )
        self.imported_ple_layers = tuple(i for i in self.layers if i in c.ple_layers)
        # Reuses GatedDeltaNetState for the stateful dilated PLE conv1d (conv_dim=hc_width, kernel=10):
        # 2*1*4 + 1*(hc_width - 8) = hc_width, tiny 128 KB unused recurrent + 288 KB conv state.
        self.ple_conv_config = (
            GatedDeltaNetStateConfig(
                len(self.imported_ple_layers),
                1,
                1,
                4,
                c.hc_width - 8,
                c.ple_expanded_kernel,
                c.hidden_size,
                activation_dtype=self.numerics.convolution_state,
            )
            if self.imported_ple_layers
            else None
        )

    def info(self, key: str, shape: tuple[int, ...]):
        info = self.checkpoint.tensor_info(key)
        if info.shape != shape:
            raise ImporterError(f"Tensor {key!r} requires shape {shape}, got {info.shape}.")
        if info.quant_type not in (None, "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"):
            raise ImporterError(f"Unsupported GGUF encoding {info.quant_type!r} for {key!r}.")
        return info

    def import_module(self):
        importer, c, numerics = self, self.config, self.numerics
        tokens, leading = self.num_tokens, self.token_leading
        quantization = (
            {}
            if numerics.activation_quantization is None
            else {"activation_quantization": numerics.activation_quantization}
        )
        add_one_norm = False  # GGUF qwen4exp folds (1 + w) into every norm weight.

        def cast(value, dtype: str, name: str):
            return (
                value
                if value.type.dtype.value == dtype
                else F.tensors.cast(value, dtype, rounding_contract="preserve", name=name)
            )

        def scaled(value, factor: float, *, name: str | None = None):
            return F.math.scale(value, scale=float(factor), name=name)

        def grouped_norm(value, weight, *, name: str):
            grouped = F.tensors.reshape(value, (leading, c.hc_count, c.hidden_size))
            wide = F.tensors.cast(grouped, "float32") if grouped.type.dtype.value != "float32" else grouped
            stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
            ones = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 1.0)
            zeros = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 0.0)
            normed = F.nn.norm_apply(
                wide,
                stats,
                ones,
                zeros,
                axis=-1,
                epsilon=c.epsilon,
                use_mean=False,
                round_before_scale=False,
                output_dtype="float32",
            )
            w3 = F.tensors.reshape(F.tensors.cast(weight, "float32"), (1, c.hc_count, c.hidden_size))
            w3 = F.tensors.broadcast_to(w3, shape=(leading, c.hc_count, c.hidden_size))
            return cast(F.math.mul(normed, w3), numerics.normalized, name=name)

        class Graph(Module):
            def weight_at(self, key: str, shape: tuple[int, ...], *, group=None, node_id=None):
                info = importer.info(key, shape)
                return self.weight(
                    key,
                    info.storage_type,
                    key=key,
                    source=info.source,
                    id=node_id or ("w_" + key.replace(".", "_")),
                    metadata={} if group is None else {"rdata_group": group},
                )

            def project(self, value, weights, infos, key, *, name, output_dtype=None, activation_quantization=None):
                encoding = infos[key].quant_type
                out_dt = output_dtype or numerics.projection_output
                if encoding is None:
                    w = weights[key]
                    x = cast(value, w.type.dtype.value, name + "_in_cast")
                    return F.math.matmul(x, w, transpose_b=True, output_data_type=out_dt, name=name)
                n, k = infos[key].shape
                scale = F.builtin.splat_const(tensor_type("float32", ((n + 127) // 128, (k + 127) // 128)), 1.0)
                act_q = (
                    {"activation_quantization": activation_quantization}
                    if activation_quantization
                    else quantization
                )
                return F.math.block_scaled_matmul(
                    value,
                    weights[key],
                    scale,
                    weight_block_n=128,
                    weight_block_k=128,
                    weight_encoding=encoding,
                    output_data_type=out_dt,
                    **act_q,
                    name=name,
                )

            def hyper_mix(self, streams, weights, infos, *, key_prefix: str, inject: bool, name: str, rows_extent=None):
                r_ext = leading if rows_extent is None else rows_extent
                w = lambda k: weights[f"{key_prefix}.{k}.weight"]
                grouped = F.tensors.reshape(streams, (r_ext, c.hc_count, c.hidden_size))
                wide = F.tensors.cast(grouped, "float32") if grouped.type.dtype.value != "float32" else grouped
                stats = F.nn.norm_stats(wide, axis=-1, use_mean=False)
                ones = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 1.0)
                zeros = F.builtin.splat_const(tensor_type("float32", (c.hidden_size,)), 0.0)
                normed = F.nn.norm_apply(
                    wide,
                    stats,
                    ones,
                    zeros,
                    axis=-1,
                    epsilon=c.epsilon,
                    use_mean=False,
                    round_before_scale=False,
                    output_dtype="float32",
                )
                w3 = F.tensors.reshape(F.tensors.cast(w("hc_norm"), "float32"), (1, c.hc_count, c.hidden_size))
                w3 = F.tensors.broadcast_to(w3, shape=(r_ext, c.hc_count, c.hidden_size))
                norm = cast(F.math.mul(normed, w3), numerics.normalized, name=f"{name}_norm")
                flat = F.tensors.reshape(norm, (r_ext, c.hc_width))
                down = self.project(flat, weights, infos, f"{key_prefix}.input_mix_weight_down.weight", name=f"{name}_down")
                down = F.math.silu(scaled(down, 1.0 / c.hc_count), name=f"{name}_down_silu")
                up = self.project(down, weights, infos, f"{key_prefix}.input_mix_weight_up.weight", name=f"{name}_up")
                gate = F.tensors.reshape(F.math.sigmoid(up, name=f"{name}_gate_sig"), (r_ext, c.hc_count, c.hidden_size))
                weighted = F.math.mul(cast(norm, "float32", f"{name}_norm_f32"), cast(gate, "float32", f"{name}_gate_f32"))
                mixed = F.math.reduce_sum(weighted, axes=(1,), keep_dims=False)
                mixed = cast(scaled(mixed, 1.0 / c.hc_count), numerics.normalized, name=f"{name}_mixed")
                if not inject:
                    return mixed, None
                inj = self.project(flat, weights, infos, f"{key_prefix}.block_inject_weight.weight", name=f"{name}_inject")
                inj = scaled(F.math.sigmoid(scaled(inj, 1.0 / c.hc_count)), 2.0, name=f"{name}_inject_w")
                return mixed, inj

            def hyper_inject(self, streams, block_out, injection, *, name: str):
                shape = (leading, c.hc_count, c.hidden_size)
                inj3 = F.tensors.broadcast_to(F.tensors.reshape(injection, (leading, c.hc_count, 1)), shape=shape)
                out3 = F.tensors.broadcast_to(
                    F.tensors.reshape(cast(block_out, numerics.hidden, name + "_cast"), (leading, 1, c.hidden_size)),
                    shape=shape,
                )
                delta = F.tensors.reshape(F.math.mul(inj3, out3), (leading, c.hc_width))
                return F.math.add(streams, delta, name=name)

            def apply_ple(self, streams, ple_rows, ple_state, ple_layer_idx, weights, infos, *, name: str):
                key_proj = self.project(ple_rows, weights, infos, "ple.key_proj.weight", name=f"{name}_key_proj")
                key = grouped_norm(key_proj, weights["ple.norm_key.weight"], name=f"{name}_key")
                query = grouped_norm(streams, weights["ple.norm_query.weight"], name=f"{name}_query")
                val = self.project(ple_rows, weights, infos, "ple.value_proj.weight", name=f"{name}_value_proj")
                dot = F.math.reduce_sum(F.tensors.cast(F.math.mul(key, query), "float32"), axes=(-1,), keep_dims=False)
                gate = F.math.ple_gate(scaled(dot, c.hidden_size**-0.5), name=f"{name}_gate")
                shape = (leading, c.hc_count, c.hidden_size)
                gate3 = F.tensors.broadcast_to(F.tensors.reshape(gate, (leading, c.hc_count, 1)), shape=shape)
                val3 = F.tensors.broadcast_to(F.tensors.reshape(val, (leading, 1, c.hidden_size)), shape=shape)
                raw = F.tensors.reshape(F.math.mul(gate3, val3), (leading, c.hc_width))
                norm_conv = F.tensors.reshape(
                    grouped_norm(raw, weights["ple.norm_conv.weight"], name=f"{name}_conv_norm"),
                    (leading, c.hc_width),
                )
                view = F.nn.gated_delta_net_state_slice(ple_state, ple_layer_idx, name=f"{name}_state_view")
                conv = F.nn.gated_delta_net_convolution(
                    norm_conv,
                    view,
                    weights["ple.conv1d.weight"],
                    conv_kernel_size=c.ple_expanded_kernel,
                    round_products=False,
                    round_before_activation=False,
                    name=f"{name}_short_conv",
                )
                convolved, _ = F.tensors.get_items(conv, 0, 1, name_prefix=f"{name}_conv")
                added = F.math.add(raw, cast(convolved, raw.type.dtype.value, f"{name}_conv_cast"))
                return F.math.add(streams, cast(added, numerics.hidden, f"{name}_add_cast"), name=f"{name}_injected"), ple_state

            def linear_attention(self, value, state, layer_id, weights, infos, name: str):
                p = lambda key, x=value: self.project(x, weights, infos, "linear_attn." + key + ".weight", name=name + "_" + key)
                view = F.nn.gated_delta_net_state_slice(state, layer_id, name=name + "_state_view")
                conv = F.nn.gated_delta_net_convolution(
                    p("in_proj_qkv"),
                    view,
                    weights["linear_attn.conv1d.weight"],
                    conv_kernel_size=c.conv_kernel_size,
                    round_products=False,
                    round_before_activation=False,
                    name=name + "_convolution",
                )
                convolved, updated = F.tensors.get_items(conv, 0, 1, name_prefix=name + "_conv")
                encodings = {
                    part + "_weight_encoding": infos["linear_attn.in_proj_" + part + ".weight"].quant_type
                    for part in ("b", "a")
                    if infos["linear_attn.in_proj_" + part + ".weight"].quant_type is not None
                }
                if numerics.gate_quantization is not None and len(encodings) == 2:
                    encodings["projection_activation_quantization"] = numerics.gate_quantization
                recurrent = F.nn.gated_delta_net_recurrent_core(
                    updated,
                    convolved,
                    p("in_proj_z"),
                    value,
                    weights["linear_attn.in_proj_b.weight"],
                    weights["linear_attn.in_proj_a.weight"],
                    weights["linear_attn.A_log"],
                    weights["linear_attn.dt_bias"],
                    weights["linear_attn.norm.weight"],
                    num_key_heads=c.num_key_heads,
                    num_value_heads=c.num_value_heads,
                    key_head_dim=c.key_head_dim,
                    value_head_dim=c.value_head_dim,
                    epsilon=c.epsilon,
                    qk_norm_mode=c.linear_qk_norm_mode,
                    qk_norm_epsilon=c.linear_qk_norm_epsilon,
                    norm_math_mode="accurate",
                    output_gate=c.linear_output_gate,
                    value_head_order=importer.checkpoint.config.get("gguf", {}).get("value_head_order", "tiled"),
                    **encodings,
                    name=name + "_recurrent",
                )
                return p("out_proj", F.tensors.get_item(recurrent, 0)), state

            def full_attention(self, value, state, layer_id, advance, cosine, sine, weights, infos, name: str):
                p = lambda key: self.project(value, weights, infos, "self_attn." + key + "_proj.weight", name=name + "_" + key)
                qg = F.tensors.reshape(p("q"), (leading, c.num_attention_heads, 2, c.head_dim))
                query, gate = (
                    F.tensors.reshape(
                        F.tensors.slice(qg, starts=(i,), ends=(i + 1,), axes=(2,)),
                        (leading, c.num_attention_heads, c.head_dim),
                    )
                    for i in (0, 1)
                )
                key, val = (F.tensors.reshape(p(part), (leading, c.num_key_value_heads, c.head_dim)) for part in ("k", "v"))
                query = rms_norm(query, weights["self_attn.q_norm.weight"], c.epsilon, name=name + "_q_norm",
                                 output_dtype=numerics.normalized, add_one=add_one_norm)
                key = rms_norm(key, weights["self_attn.k_norm.weight"], c.epsilon, name=name + "_k_norm",
                               output_dtype=numerics.normalized, add_one=add_one_norm)
                query, key = (
                    F.nn.rope(x, cosine, sine, rotary_dim=c.rotary_dim, name=name + "_" + part + "_rope")
                    for part, x in (("q", query), ("k", key))
                )
                packed_q, packed_k, packed_v = (F.tensors.pack(x, 8, axis=-1) for x in (query, key, val))
                no_advance = F.builtin.scalar_const(tensor_type("bool", ()), False)
                layout = ("seq", "head", "dim")
                state = F.nn.update_paged_attention_kv_cache(packed_k, state, layer_id, no_advance, cache_kind="key", layout=layout)
                state = F.nn.update_paged_attention_kv_cache(packed_v, state, layer_id, advance, cache_kind="value", layout=layout)
                rounding = (
                    {}
                    if numerics.attention_probability == "normalized"
                    else {
                        "probability_rounding": numerics.attention_probability,
                        "softmax_block_size": numerics.attention_softmax_block,
                    }
                )
                attended = F.nn.paged_attention(
                    packed_q, state, layer_id, scale=c.head_dim**-0.5, layout=layout, hidden_size=c.query_size, **rounding
                )
                attended = F.tensors.unpack(attended, axis=-1)
                gate = F.math.sigmoid(gate)
                attended = F.math.mul(cast(attended, gate.type.dtype.value, name + "_attention_result"), gate)
                output = self.project(
                    F.tensors.reshape(attended, (leading, c.query_size)),
                    weights,
                    infos,
                    "self_attn.o_proj.weight",
                    name=name + "_attention_output",
                )
                return output, state

            def moe_block(self, value, weights, infos, name: str):
                gate_key = "mlp.shared_expert.gate_proj.weight"
                up_key = "mlp.shared_expert.up_proj.weight"
                if infos[gate_key].quant_type is not None and infos[up_key].quant_type is not None:
                    n, k = infos[gate_key].shape
                    scale = F.builtin.splat_const(tensor_type("float32", ((n + 127) // 128, (k + 127) // 128)), 1.0)
                    shared_act = F.nn.matmul_glu(
                        value,
                        weights[gate_key],
                        weights[up_key],
                        scale,
                        scale,
                        activation="silu",
                        weight_block_n=128,
                        weight_block_k=128,
                        gate_weight_encoding=infos[gate_key].quant_type,
                        up_weight_encoding=infos[up_key].quant_type,
                        **quantization,
                        name=name + "_shared_gate_up",
                    )
                else:
                    sg = self.project(value, weights, infos, gate_key, name=name + "_shared_gate")
                    su = self.project(value, weights, infos, up_key, name=name + "_shared_up")
                    shared_act = F.math.mul(F.math.silu(sg), su)
                shared = self.project(shared_act, weights, infos, "mlp.shared_expert.down_proj.weight", name=name + "_shared_down")
                return F.nn.routed_experts(
                    value,
                    weights["mlp.gate.weight"],
                    weights["mlp.experts.gate_proj"],
                    weights["mlp.experts.up_proj"],
                    weights["mlp.experts.down_proj"],
                    shared,
                    weights["mlp.shared_expert_gate.weight"] if c.shared_expert_gated else None,
                    None,
                    top_k=c.num_experts_per_tok,
                    intermediate_size=c.moe_intermediate_size,
                    gate_encoding=infos["mlp.experts.gate_proj"].quant_type,
                    up_encoding=infos["mlp.experts.up_proj"].quant_type,
                    down_encoding=infos["mlp.experts.down_proj"].quant_type,
                    activation_quantization=(
                        numerics.moe_quantization or (None if numerics.activation_quantization == "fp16_hmx" else numerics.activation_quantization)
                    ),
                    normalize=c.norm_topk_prob,
                    scoring="softmax",
                    scaling=1.0,
                    name=name + "_routed_experts",
                )

            def decoder(self, kind: str, infos, state_type, cosine_type, variant: int, *, has_ple: bool, ple_state_type=None):
                name = f"{'linear' if kind == 'linear_attention' else 'full'}_moe_{'ple_' if has_ple else ''}decoder_{variant}"
                streams = self.input("hidden", tensor_type(numerics.hidden, (tokens, c.hc_width)), id=f"{name}_hidden")
                state = self.input("state", state_type, id=f"{name}_state")
                layer_id = self.input("layer_id", tensor_type("int32", ()), id=f"{name}_layer_id")
                params = [streams, state, layer_id]
                if kind == "full_attention":
                    advance = self.input("advance", tensor_type("bool", ()), id=f"{name}_advance")
                    cosine = self.input("cosine", cosine_type, id=f"{name}_cosine")
                    sine = self.input("sine", cosine_type, id=f"{name}_sine")
                    params.extend((advance, cosine, sine))
                ple_rows = ple_state = ple_layer_id = None
                if has_ple:
                    ple_rows = self.input("ple_rows", tensor_type("float32", (tokens, c.ple_embed_dim)), id=f"{name}_ple_rows")
                    ple_state = self.input("ple_state", ple_state_type, id=f"{name}_ple_state")
                    ple_layer_id = self.input("ple_layer_id", tensor_type("int32", ()), id=f"{name}_ple_layer_id")
                    params.extend((ple_rows, ple_state, ple_layer_id))
                weights = {
                    key: self.input(key.replace(".", "_"), info.storage_type, id=f"{name}_{key.replace('.', '_')}")
                    for key, info in infos.items()
                }
                params.extend(weights.values())
                updated_ple = ple_state
                if has_ple:
                    streams, updated_ple = self.apply_ple(streams, ple_rows, ple_state, ple_layer_id, weights, infos, name=f"{name}_ple")
                attn_in, attn_inj = self.hyper_mix(streams, weights, infos, key_prefix="hc_attn", inject=True, name=f"{name}_hc_attn")
                if kind == "linear_attention":
                    attn_out, updated = self.linear_attention(attn_in, state, layer_id, weights, infos, name)
                else:
                    attn_out, updated = self.full_attention(attn_in, state, layer_id, advance, cosine, sine, weights, infos, name)
                streams = self.hyper_inject(streams, attn_out, attn_inj, name=f"{name}_after_attn")
                ffn_in, ffn_inj = self.hyper_mix(streams, weights, infos, key_prefix="hc_ffn", inject=True, name=f"{name}_hc_ffn")
                ffn_out = self.moe_block(ffn_in, weights, infos, name)
                streams = self.hyper_inject(streams, ffn_out, ffn_inj, name=f"{name}_output")
                outputs = (streams, updated, updated_ple) if has_ple else (streams, updated)
                self.function(name, params, outputs, attrs={"calling_convention": "device", "noinline": True, "reusable": True})
                return name, tuple(infos)

            def forward(self):
                emb_key = importer.model_prefix + "embed_tokens.weight"
                emb_info = importer.info(emb_key, (c.vocab_size, c.hidden_size))
                if importer.part in ("middle", "suffix"):
                    first_in = streams = self.input("hidden", tensor_type(numerics.hidden, (tokens, c.hc_width)), id="hidden")
                elif importer.host_embedding:
                    first_in = self.input("input_embeds", tensor_type(numerics.hidden, (tokens, c.hidden_size)), id="input_embeds")
                else:
                    first_in = self.input("input_ids", tensor_type("int32", (tokens,)), id="input_ids")
                entry_gdn = gdn = self.input("gated_delta_net_state", importer.gdn_config.ref_type, id="gdn_state")
                entry_paged = paged = self.input("paged_attention_state", importer.paged_config.ref_type, id="paged_state")
                ple_rows = entry_ple = ple_state = None
                if importer.imported_ple_layers:
                    ple_rows = self.input("ple_rows", tensor_type("float32", (tokens, c.ple_embed_dim)), id="ple_rows")
                    entry_ple = ple_state = self.input("ple_conv_state", importer.ple_conv_config.ref_type, id="ple_conv_state")
                last_row = (
                    self.input("last_row", tensor_type("int32", (1,)), id="last_row")
                    if importer.last_logits and isinstance(tokens, int) and tokens > 1
                    else None
                )
                if importer.part in (None, "prefix"):
                    if importer.host_embedding:
                        embed = first_in
                    else:
                        embedding = self.weight_at(emb_key, emb_info.shape)
                        attrs = {} if emb_info.quant_type is None else {"weight_encoding": emb_info.quant_type}
                        if emb_info.quant_type is not None and numerics.hidden != "bfloat16":
                            attrs["output_data_type"] = numerics.hidden
                        embed = F.nn.embedding(first_in, embedding, padding_idx=c.padding_idx, **attrs, name="token_embedding")
                    streams = F.tensors.reshape(
                        F.tensors.broadcast_to(
                            F.tensors.reshape(embed, (leading, 1, c.hidden_size)),
                            shape=(leading, c.hc_count, c.hidden_size),
                        ),
                        (leading, c.hc_width),
                        name="hc_init",
                    )
                counts = Counter(c.layer_types[i] for i in importer.layers)
                cosine = sine = None
                if counts["full_attention"] > 0:
                    positions = F.nn.rotary_embedding(streams, paged, head_dim=c.rotary_dim, theta=c.rope_theta, name="position_embeddings")
                    cosine, sine = F.tensors.get_items(positions, 0, 1, name_prefix="main_rotary")
                indices, decoders = Counter(), {}
                ple_cursor = 0
                for layer in importer.layers:
                    kind = c.layer_types[layer]
                    has_ple = layer in c.ple_layers
                    shapes = c.weight_shapes(kind, has_ple=has_ple)
                    prefix = f"{importer.model_prefix}layers.{layer}."
                    infos = {key: importer.info(prefix + key, shape) for key, shape in shapes.items()}
                    signature = (
                        kind,
                        has_ple,
                        tuple((key, str(info.storage_type), info.quant_type) for key, info in infos.items()),
                    )
                    state = gdn if kind == "linear_attention" else paged
                    if signature not in decoders:
                        decoders[signature] = self.decoder(
                            kind,
                            infos,
                            state.type,
                            None if cosine is None else cosine.type,
                            len(decoders),
                            has_ple=has_ple,
                            ple_state_type=None if not has_ple else ple_state.type,
                        )
                    name, keys = decoders[signature]
                    local_layer = indices[kind]
                    indices[kind] += 1
                    weights = {key: self.weight_at(prefix + key, shapes[key]) for key in keys}
                    args = [streams, state, F.builtin.scalar_const(tensor_type("int32", ()), local_layer)]
                    if kind == "full_attention":
                        advance = F.builtin.scalar_const(tensor_type("bool", ()), indices[kind] == counts[kind])
                        args.extend((advance, cosine, sine))
                    if has_ple:
                        args.extend((ple_rows, ple_state, F.builtin.scalar_const(tensor_type("int32", ()), ple_cursor)))
                        ple_cursor += 1
                    args.extend(weights[key] for key in keys)
                    res_fields = (streams.type, state.type, ple_state.type) if has_ple else (streams.type, state.type)
                    eff = effect(
                        "read_write",
                        "gated_delta_net_state" if (kind == "linear_attention" or has_ple) else "paged_attention_kv_cache",
                    )
                    call = F.builtin.call(
                        *args,
                        callee=name,
                        result_type=TupleType(res_fields),
                        effect=eff,
                        name=f"layer_{layer}_call",
                        metadata={"layer_index": layer, "state_layer_index": local_layer},
                    )
                    if has_ple:
                        streams, updated, ple_state = F.tensors.get_items(call, 0, 1, 2, name_prefix=f"layer_{layer}")
                    else:
                        streams, updated = F.tensors.get_items(call, 0, 1, name_prefix=f"layer_{layer}")
                    if kind == "linear_attention":
                        gdn = updated
                    else:
                        paged = updated

                entry_inputs = [first_in, entry_gdn, entry_paged]
                if entry_ple is not None:
                    entry_inputs.extend((ple_rows, entry_ple))
                if last_row is not None:
                    entry_inputs.append(last_row)
                state_outputs = [gdn, paged] + ([ple_state] if ple_state is not None else [])
                if importer.part in ("prefix", "middle"):
                    self.function("main", tuple(entry_inputs), (streams, *state_outputs))
                    return

                # Final output hyper-connection mixer + LM head.
                out_prefix = importer.model_prefix + "output_hc."
                out_shapes = {
                    "output_hc.hc_norm.weight": (c.hc_width,),
                    "output_hc.input_mix_weight_down.weight": (c.hc_low_rank, c.hc_width),
                    "output_hc.input_mix_weight_up.weight": (c.hc_width, c.hc_low_rank),
                }
                out_infos = {k: importer.info(importer.model_prefix + k, sh) for k, sh in out_shapes.items()}
                out_weights = {k: self.weight_at(importer.model_prefix + k, sh) for k, sh in out_shapes.items()}
                head_streams = streams
                head_rows = leading
                if last_row is not None:
                    head_streams = F.nn.embedding(last_row, streams, name="last_row_streams")
                    head_rows = 1
                final_hidden, _ = self.hyper_mix(
                    head_streams,
                    out_weights,
                    out_infos,
                    key_prefix="output_hc",
                    inject=False,
                    name="output_hc",
                    rows_extent=head_rows,
                )
                lm_key = "lm_head.weight" if "lm_head.weight" in importer.checkpoint.keys else emb_key
                lm_info = importer.info(lm_key, (c.vocab_size, c.hidden_size))
                head = self.weight_at(lm_key, lm_info.shape)
                logits = self.project(
                    final_hidden,
                    {lm_key: head},
                    {lm_key: lm_info},
                    lm_key,
                    name="logits",
                    output_dtype="float32",
                    activation_quantization=numerics.head_quantization,
                )
                token = F.nn.greedy_sample(logits, name="next_token")
                self.function("main", tuple(entry_inputs), (logits, token, *state_outputs))

        tokens_per_call = self.token_range[1] if self.token_range is not None else int(self.num_tokens)
        ple_meta = None
        raw_ple = self.checkpoint.config.get("text_config", {}).get("ple")
        if self.imported_ple_layers and isinstance(raw_ple, dict):
            ple_meta = dict(raw_ple)
            if isinstance(self.checkpoint, GGUFCheckpoint):
                ple_meta["gguf_path"] = str(self.checkpoint.path)
        metadata = {
            "architecture": "Qwen4MoeForCausalLM",
            "model_type": "qwen4_moe",
            "mode": "decode-1" if self.execution_phase == "decode" else "prefill",
            "execution_phase": self.execution_phase,
            "tokens_per_call": tokens_per_call,
            "scope": "text-decoder",
            "revision": self.revision,
            "model_prefix": self.model_prefix,
            "num_hidden_layers": len(self.layers),
            "source_num_hidden_layers": c.num_hidden_layers,
            "imported_layer_indices": self.layers,
            "layer_types": tuple(c.layer_types[i] for i in self.layers),
            "hidden_size": c.hidden_size,
            "hc_count": c.hc_count,
            "hc_width": c.hc_width,
            "vocab_size": c.vocab_size,
            "numerical_contract": "nncase",
        }
        if ple_meta is not None:
            metadata["ple"] = ple_meta
        if self.host_embedding and self.part in (None, "prefix") and isinstance(self.checkpoint, GGUFCheckpoint):
            span = self.checkpoint.tensor_byte_range(self.model_prefix + "embed_tokens.weight")
            metadata["host_embedding"] = {
                "gguf_path": str(self.checkpoint.path),
                "quant_type": span.quant_type or "F32",
                "data_offset": int(span.offset),
                "vocab_size": c.vocab_size,
                "hidden_size": c.hidden_size,
            }
        if self.numerics.name != "flagmega-bf16":
            metadata["numerics_profile"] = self.numerics.name
        if self.part is not None:
            metadata["model_part"] = self.part
        if self.token_range is not None:
            metadata["shape_bucket"] = {
                "schema": DECLARATION_SCHEMA,
                "enable": True,
                "range_info": {"tokens": list(self.token_range)},
                "segments_count": 1,
                "fix_var_map": {},
            }
        graph = Graph(dialect="high_level", stage="imported", entry="main", metadata=metadata).build()
        return verify_module(
            attach_import_source_locations(graph, architecture=metadata["architecture"], revision=self.revision)
        )


__all__ = ["Qwen4ExpConfig", "Qwen4ExpImporter"]
